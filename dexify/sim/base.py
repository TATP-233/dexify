"""Engine-agnostic SimBackend protocol, shared tracking logic, and lazy backend dispatch.

Front-end code (algo, eval, mdp, models, scripts) interacts ONLY with this module and never
imports any concrete simulator (IsaacLab, UniLab, CPU MuJoCo, PhysX).
"""

from __future__ import annotations

import argparse
import importlib
from contextlib import AbstractContextManager, nullcontext
from pathlib import Path
from typing import Any, Protocol

import torch

from ..config import SimConfig
from ..core.rotations import mat_to_quat, mv3
from ..data.motion import MotionDataset
from ..mdp.features import xi_dim
from ..mdp.obs import DexMDP
from ..mdp.rewards import max_step_reward_per_dt
from ..registry import REGISTRY

EPISODE_STEPS = 1200  # 20 s @ 60 Hz
CONTACT_FORCE = 1e-3  # N
DISK_RADII = (0.08, 0.15, 0.25, 0.4)
DISK_HEIGHT = 0.01
DISK_FRICTION = 1.0


class SimBackend(Protocol):
    """Runtime simulation backend interface consumed by DynaBPTTTrainer and evaluate_policy."""

    num_envs: int
    device: torch.device
    f: torch.Tensor
    ep_step: torch.Tensor
    a_prev: torch.Tensor
    xi: torch.Tensor
    outcome_fn: Any

    def state(self) -> tuple[torch.Tensor, ...]: ...
    def reset(self, env_ids: torch.Tensor, frames: torch.Tensor | None = None) -> None: ...
    def refresh(self) -> None: ...
    def step(self, action: torch.Tensor) -> dict[str, Any]: ...
    def randomize_physics(self) -> None: ...
    def reassign_objects(self, obj_slot: torch.Tensor, env_clip_type: torch.Tensor | None = None) -> None: ...
    def close(self) -> None: ...


class SimBackendAdapter(Protocol):
    """Lifecycle + factory interface implemented by each registered backend plugin."""

    @classmethod
    def add_cli_args(cls, parser: argparse.ArgumentParser) -> None: ...

    @classmethod
    def launch(
        cls,
        sim_cfg: SimConfig,
        cli_args: Any = None,
        *,
        use_obj_assets: bool = True,
        device: str = "cuda:0",
    ) -> AbstractContextManager[Any]: ...

    @classmethod
    def create(
        cls,
        launch_ctx: Any,
        sim_cfg: SimConfig,
        num_envs: int,
        motion: MotionDataset,
        mdp: DexMDP,
        obj_slot: int | torch.Tensor,
        *,
        use_obj_assets: bool = True,
        gamma: float = 0.99,
        eval_mode: bool = False,
        env_clip_type: torch.Tensor | None = None,
        data_dir: Path | None = None,
    ) -> SimBackend: ...


def step_outcome(mdp: DexMDP, motion: MotionDataset, S1, f, a_used, first, a_prev, a_prev2, ep_step1):
    """Pure-torch step reward, termination, and timeout (compiled when algo.compile=True)."""
    fm = first.unsqueeze(1)
    ap = torch.where(fm, a_used, a_prev)
    ap2 = torch.where(fm, a_used, a_prev2)
    r, terms = mdp.reward(S1, f, a_used, ap, a_prev2=ap2, ep_step=ep_step1, terms=True)
    term = mdp.termination(S1, f, episode_step=ep_step1)
    pcd_check = (ep_step1 % mdp.rcfg.pcd_early_reset_interval) == 0
    pcd = mdp.obj_pcd_match(S1[2], S1[3], f, topk=0, squared=False)
    term = term | (pcd_check & (pcd < mdp.rcfg.pcd_early_reset))
    clip_end = motion.clip_end[motion.clip_id[f]]
    timeout = (f + 1 >= clip_end - 1) | (ep_step1 >= EPISODE_STEPS)
    done = term | timeout
    return r, terms, term, clip_end, timeout, done


class BaseTrackingBackend:
    """Shared pure-torch tracking buffers, action pipeline, bin sampling, and step finalization.

    Concrete physics backends (IsaacLab MJWarp, UniLab MJWarp, CPU MuJoCo, PhysX) inherit this
    class and implement only physics-engine state reading, reset writing, and substepping.
    """

    # Set by a backend whose reset of selected worlds runs from device tensors without a host read, so
    # ``fast_step.GraphedStepper`` can replay ``prepare_action`` / ``assess`` from CUDA graphs.
    fast_reset = False

    def _init_tracking_state(
        self,
        sim_cfg: SimConfig,
        num_envs: int,
        motion: MotionDataset,
        mdp: DexMDP,
        obj_slot: int | torch.Tensor,
        *,
        device: str | torch.device,
        gamma: float = 0.99,
        eval_mode: bool = False,
        env_clip_type: torch.Tensor | None = None,
    ) -> None:
        self.cfg = sim_cfg
        self.hand = mdp.hand
        self.motion = motion
        self.mdp = mdp
        self.gamma = gamma
        self.eval_mode = eval_mode
        self.num_envs = num_envs
        self.N = num_envs
        self.device = torch.device(device)
        self.hands = motion.hands
        self.H = len(self.hands)
        self.nj_hand = self.hand.num_joints
        self.nj = self.nj_hand * self.H
        self.outcome_fn = step_outcome

        self.env_slot = torch.as_tensor(obj_slot, dtype=torch.long, device=self.device).expand(num_envs).clone()
        alpha = self.hand.lpf_alpha(sim_cfg.finger.lpf_hz, sim_cfg.wrist.lpf_hz)
        self.lpf_alpha = torch.tensor(alpha * self.H, device=self.device)
        self.a_filt = torch.zeros(num_envs, self.nj, device=self.device)
        self.lpf_pending = torch.ones(num_envs, dtype=torch.bool, device=self.device)
        self.xi = torch.zeros(num_envs, xi_dim(self.hand), device=self.device)
        self.f = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.ep_step = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.a_prev = torch.zeros(num_envs, self.nj, device=self.device)
        self.a_prev2 = torch.zeros(num_envs, self.nj, device=self.device)
        self.last_target = torch.zeros(num_envs, self.nj, device=self.device)
        self.start_bin = torch.zeros(num_envs, dtype=torch.long, device=self.device)
        self.ep_disc_ret = torch.zeros(num_envs, device=self.device)
        self.ep_ret = torch.zeros(num_envs, device=self.device)
        self.max_step_reward = max_step_reward_per_dt(mdp.rcfg) * motion.dt
        self.G_max = self.max_step_reward / (1.0 - gamma)
        self.bin_G = torch.zeros(motion.num_bins, device=self.device)
        self.bin_w_avg = torch.full((motion.num_bins,), 1.0 / motion.num_bins, device=self.device)
        self.bin_slot = motion.obj_slot[motion.bin_clip]
        self._set_groups(env_clip_type)

    def _set_groups(self, env_clip_type: torch.Tensor | None) -> None:
        if env_clip_type is None:
            self.bin_group, self.env_group = self.bin_slot, self.env_slot
        else:
            assert self.motion.frame_active is not None
            bin_type = self.motion.frame_active[self.motion.bin_start][:, 1].long()
            ect = torch.as_tensor(env_clip_type, dtype=torch.long, device=self.device)
            self.bin_group = 2 * self.bin_slot + bin_type
            self.env_group = 2 * self.env_slot + ect
        self.slots = torch.unique(self.env_group)

    def sample_frames(self, env_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        m = self.motion
        mask = self.bin_group.unsqueeze(0) == self.env_group[env_ids].unsqueeze(1)
        own = self.bin_group.unsqueeze(0) == self.slots.unsqueeze(1)
        soft = torch.softmax((-25.0 * self.bin_G / self.G_max).masked_fill(~own, -torch.inf), 1).sum(0)
        self.bin_w_avg.mul_(0.999).add_(0.001 * soft)
        trained = own.any(0)
        per_slot = lambda x: trained * x / (own * x).sum(1).matmul(own.float()).clamp_min(1e-30)
        uniform = per_slot(torch.ones_like(soft))
        rest = 0.8 * soft + 0.2 * per_slot(self.bin_w_avg)
        u_draw = torch.rand(len(env_ids), device=self.device) < 0.5
        probs = torch.where(u_draw.unsqueeze(1), uniform.unsqueeze(0), rest.unsqueeze(0))
        bins = torch.multinomial(probs * mask, 1).squeeze(1)
        start = m.bin_start[bins]
        bin_end = torch.cat((m.bin_start[1:], torch.tensor([m.total_frames], device=self.device)))[bins]
        end = torch.minimum(bin_end, m.clip_end[m.bin_clip[bins]] - 1)
        f = start + (torch.rand(len(env_ids), device=self.device) * (end - start).clamp_min(1).float()).long()
        return f, bins

    def _reset_tracking_buffers(self, env_ids: torch.Tensor, frames: torch.Tensor, bins: torch.Tensor) -> None:
        self.f[env_ids] = frames
        self.ep_step[env_ids] = 0
        self.a_prev[env_ids] = 0.0
        self.a_prev2[env_ids] = 0.0
        self.lpf_pending[env_ids] = True
        self.start_bin[env_ids] = bins
        self.ep_disc_ret[env_ids] = 0.0
        self.ep_ret[env_ids] = 0.0

    def _apply_action_filter(
        self, a: torch.Tensor, a_prev: torch.Tensor, a_prev2: torch.Tensor, f: torch.Tensor, ep_step: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        a = a.clamp(-1.0, 1.0)
        first = self.lpf_pending.clone()
        self.a_filt = torch.where(first.unsqueeze(1), a, self.a_filt)
        self.lpf_pending.fill_(False)
        self.a_filt = self.lpf_alpha * a + (1.0 - self.lpf_alpha) * self.a_filt
        self.a_filt = self.mdp.wrist_limit(self.a_filt, a_prev, a_prev2, f, ep_step)
        a_used = self.a_filt.clone()
        target = self.mdp.pd_target(a_used, f)
        self.last_target = target
        return a_used, target, first

    def _finalize_step(
        self,
        S: tuple[torch.Tensor, ...],
        S1: tuple[torch.Tensor, ...],
        a_used: torch.Tensor,
        first: torch.Tensor,
        a_prev: torch.Tensor,
        a_prev2: torch.Tensor,
        f: torch.Tensor,
        xi: torch.Tensor,
        ep_step: torch.Tensor,
        contact: torch.Tensor,
    ) -> dict[str, Any]:
        ep_step1 = ep_step + 1
        r, terms, term, clip_end, timeout, done = self.outcome_fn(
            self.mdp, self.motion, S1, f, a_used, first, a_prev, a_prev2, ep_step1
        )
        out: dict[str, Any] = {
            "s": self._flatten(S),
            "a": a_used,
            "a_prev": a_prev,
            "f": f,
            "s1": self._flatten(S1),
            "r": r,
            "term": term,
            "done": done,
            "ep_step": ep_step,
            "xi": xi,
            "terms": terms,
            "contact": contact,
        }
        self.ep_disc_ret += (self.gamma ** ep_step.float()) * r
        self.ep_ret += r
        self.f = torch.minimum(f + 1, clip_end - 1) if self.eval_mode else f + 1
        self.ep_step = ep_step1
        self.a_prev2 = torch.where(first.unsqueeze(1), a_used, a_prev)
        self.a_prev = a_used
        if self.eval_mode:
            return out

        ids = done.nonzero(as_tuple=False).squeeze(-1)
        if len(ids) > 0:
            T = self.ep_step[ids].float()
            boot = torch.where(term[ids], 0.0, (self.gamma**T) * (self.ep_ret[ids] / T) / (1.0 - self.gamma))
            G = self.ep_disc_ret[ids] + boot
            b = self.start_bin[ids]
            self.bin_G.index_put_((b,), 0.8 * self.bin_G[b] + 0.2 * G)
            out["ep_len"] = T
            out["ep_ret_norm"] = self.ep_ret[ids] / (T * self.max_step_reward)
            self.reset(ids)
        return out

    @staticmethod
    def _flatten(S: tuple[torch.Tensor, ...]) -> torch.Tensor:
        q, qd, p, R, v, w = S
        return torch.cat((q, qd, p, mat_to_quat(R), v, w), dim=-1)

    # ---------------------------------------------------------------------------------------------
    # Fast step: the tracking logic of step() / reset() as fixed-shape passes over all environments,
    # so that a CUDA graph can replay them (dexify.sim.fast_step.GraphedStepper). Nothing here reads the
    # device: episodes end behind a mask, and every environment draws a reset frame it only uses if done.
    # The outcome terms nobody consumes (per-term rewards, hand-object contact, episode statistics)
    # are not computed.
    # ---------------------------------------------------------------------------------------------

    def _init_fast_step(self) -> None:
        """Allocate the fixed-address buffers of the fast step and the tables its reset gathers from."""
        if getattr(self, "_fast_ready", False):
            return
        dev, N = self.device, self.N
        m = self.motion
        # The reset payload of every motion frame: exactly what reset() writes for a frame. The motion
        # tables index by frame (HandCat / FrameTable); the reset gathers from dense copies.
        dense = lambda x: x if torch.is_tensor(x) else x[torch.arange(m.total_frames, device=dev)]  # noqa: E731
        self._tab: dict[str, torch.Tensor] = {
            "q": torch.clamp(dense(m.q), self.mdp.q_lo, self.mdp.q_hi).contiguous(),
            "qd": dense(m.qd).contiguous(),
            "obj_p": m.obj_p.contiguous(),
            "obj_quat": mat_to_quat(m.obj_R).contiguous(),
            "obj_v": m.obj_v.contiguous(),
            "obj_w_body": mv3(m.obj_R.transpose(-1, -2), m.obj_w).contiguous(),
        }
        self.build_reset_tables()
        self._first = torch.zeros(N, dtype=torch.bool, device=dev)
        self._a_used = torch.zeros(N, self.nj, device=dev)
        self._old: dict[str, torch.Tensor] = {
            "s": torch.zeros(N, 2 * self.nj + 13, device=dev),
            "xi": torch.zeros_like(self.xi),
            "a_prev": torch.zeros_like(self.a_prev),
            "a_prev2": torch.zeros_like(self.a_prev2),
            "f": torch.zeros_like(self.f),
            "ep_step": torch.zeros_like(self.ep_step),
        }
        self._build_sampler()
        # The simulator checks its tensor operands for finiteness with a blocking read after every step
        # and reset; from here on it latches the verdicts on the device and ``raise_if_invalid`` reads
        # them once per log period.
        backend = getattr(self, "backend", None)
        if hasattr(backend, "_defer_tensor_validation"):
            backend._defer_tensor_validation = True
        self._fast_ready = True

    def build_reset_tables(self) -> None:
        """Backend hook: per-bin tables of what else a reset writes (at start and after a reassign)."""

    def _build_sampler(self) -> None:
        """Fixed-shape form of ``sample_frames``: per group of environments, the padded list of its bins.

        The baseline passes dense (groups, all bins) masks at every reset. Here the softmax and the
        per-slot normalizers run over (groups, own bins) tables and each environment draws from its
        group's row; one extra scratch row and a scratch bin keep every index in range whatever the
        allocation. The tables are rebuilt in place by ``reassign_objects``; their shapes change with the
        allocation, which the stepper answers by recording its graphs again.
        """
        m, dev = self.motion, self.device
        B, S = m.num_bins, len(self.slots)
        own = self.bin_group.unsqueeze(0) == self.slots.unsqueeze(1)  # (S, B)
        count = own.sum(1)
        L = max(1, int(count.max()))
        si, bi = own.nonzero(as_tuple=True)
        pos = (own.long().cumsum(1) - 1)[si, bi]
        g_bin = torch.full((S + 1, L), B, dtype=torch.long, device=dev)
        g_bin.view(-1)[si * L + pos] = bi
        self._g_bin = g_bin
        self._g_bin_in = g_bin.clamp_max(B - 1)
        self._g_valid = torch.arange(L, device=dev).unsqueeze(0) < torch.cat((count, count.new_zeros(1))).unsqueeze(1)
        self._g_count = torch.cat((count, count.new_full((1,), 1)))
        bin_end = torch.cat((m.bin_start[1:], torch.tensor([m.total_frames], device=dev)))
        pad = lambda t: torch.cat((t, t[:1] * 0), 0)  # noqa: E731  one scratch entry, read by padded rows
        self._g_trained = pad(own.any(0))[g_bin]
        self._g_start = pad(m.bin_start)[g_bin]
        self._g_end = pad(torch.minimum(bin_end, m.clip_end[m.bin_clip] - 1))[g_bin]
        slot_of_bin = torch.searchsorted(self.slots, self.bin_group)
        self._g_slot_bin = torch.where(self.slots[slot_of_bin.clamp_max(S - 1)] == self.bin_group, slot_of_bin, S)
        # Where every bin sits in the table (a group is one row); the bins of no group point at the
        # scratch row, whose weights are zero.
        self._g_bin_row = torch.full((B,), S, dtype=torch.long, device=dev)
        self._g_bin_pos = torch.zeros(B, dtype=torch.long, device=dev)
        self._g_bin_row[bi], self._g_bin_pos[bi] = si, pos
        self._g_idx = torch.searchsorted(self.slots, self.env_group)
        self._fast_revision = getattr(self, "_fast_revision", 0) + 1

    def _sample_frames_all(self, update: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``sample_frames`` for every environment in one fixed-shape pass (see ``_build_sampler``).

        ``update`` (a device bool) gates the ``bin_w_avg`` EMA: the baseline advances it once per step
        that ended at least one episode.
        """
        dev = self.device
        g_bin, valid, s = self._g_bin, self._g_valid, self._g_idx
        score = -25.0 * self.bin_G / self.G_max
        sc = score[self._g_bin_in].masked_fill(~valid, -torch.inf)
        soft = torch.where(valid, (sc - torch.logsumexp(sc, 1, keepdim=True)).exp(), 0.0)
        # The baseline sums the softmax over the groups; gathered from where each bin sits, that is the
        # same number without a scatter whose padded entries all land on one address.
        soft_bin = soft[self._g_bin_row, self._g_bin_pos]
        up = update.float()
        self.bin_w_avg.mul_(1.0 - 0.001 * up).add_(0.001 * up * soft_bin)
        slot_sum = torch.zeros(g_bin.shape[0], device=dev).index_add_(0, self._g_slot_bin, self.bin_w_avg)
        tr = self._g_trained.float()
        rest = 0.8 * soft + 0.2 * (tr * self.bin_w_avg[self._g_bin_in] / slot_sum.clamp_min(1e-30).unsqueeze(1))
        cdf = torch.where(
            (torch.rand(self.N, device=dev) < 0.5).unsqueeze(1), (tr / self._g_count.unsqueeze(1)).cumsum(1)[s], rest.cumsum(1)[s]
        )
        l = torch.searchsorted(cdf, torch.rand(self.N, 1, device=dev) * cdf[:, -1:], right=True)
        l = l.clamp_max(cdf.shape[1] - 1)
        bins = torch.gather(g_bin[s], 1, l).squeeze(1)
        start = torch.gather(self._g_start[s], 1, l).squeeze(1)
        end = torch.gather(self._g_end[s], 1, l).squeeze(1)
        frames = start + (torch.rand(self.N, device=dev) * (end - start).clamp_min(1).float()).long()
        return frames, bins

    def prepare_action(self, a: torch.Tensor, S: tuple[torch.Tensor, ...]) -> None:
        """The state of the step before the physics: what ``step`` snapshots, then ``_apply_action_filter``
        written in place."""
        old, first = self._old, self._first
        old["s"].copy_(self._flatten(S))
        old["xi"].copy_(self.xi)
        old["a_prev"].copy_(self.a_prev)
        old["a_prev2"].copy_(self.a_prev2)
        old["f"].copy_(self.f)
        old["ep_step"].copy_(self.ep_step)
        a = a.clamp(-1.0, 1.0)
        first.copy_(self.lpf_pending)
        self.a_filt.copy_(torch.where(first.unsqueeze(1), a, self.a_filt))
        self.lpf_pending.fill_(False)
        self.a_filt.copy_(self.lpf_alpha * a + (1.0 - self.lpf_alpha) * self.a_filt)
        self.a_filt.copy_(self.mdp.wrist_limit(self.a_filt, old["a_prev"], old["a_prev2"], old["f"], old["ep_step"]))
        self._a_used.copy_(self.a_filt)
        self.last_target.copy_(self.mdp.pd_target(self._a_used, old["f"]))

    def assess(self) -> dict[str, torch.Tensor]:
        """The state of the step after the physics: ``_finalize_step`` for every environment, with the reset
        of the ended episodes behind ``done``. Returns the transition of the step."""
        S1 = self.state()
        old, first, a_used = self._old, self._first, self._a_used
        ep_step1 = old["ep_step"] + 1
        r, _, term, clip_end, timeout, done = self.outcome_fn(
            self.mdp, self.motion, S1, old["f"], a_used, first, old["a_prev"], old["a_prev2"], ep_step1
        )
        tr: dict[str, torch.Tensor] = {
            "s": old["s"],
            "a": a_used,
            "a_prev": old["a_prev"],
            "f": old["f"],
            "s1": self._flatten(S1),
            "r": r,
            "term": term,
            "done": done,
            "ep_step": old["ep_step"],
            "xi": old["xi"],
        }
        disc_ret = self.ep_disc_ret + (self.gamma ** old["ep_step"].float()) * r
        ep_ret = self.ep_ret + r
        T = ep_step1.float()
        boot = torch.where(term, 0.0, (self.gamma**T) * (ep_ret / T) / (1.0 - self.gamma))
        b = self.start_bin
        # Return estimate of each ended episode into the EMA of its start bin; episodes that share a
        # bin all count (the baseline keeps one of them).
        cnt = torch.zeros_like(self.bin_G).scatter_add_(0, b, done.float())
        self.bin_G.index_add_(0, b, torch.where(done, 0.2 * (disc_ret + boot - self.bin_G[b]), 0.0) / cnt[b].clamp_min(1.0))
        frames, bins = self._sample_frames_all(done.any())
        self.reset_worlds(done, frames, bins)
        m = done.unsqueeze(-1)
        f1 = torch.minimum(old["f"] + 1, clip_end - 1) if self.eval_mode else old["f"] + 1
        self.f.copy_(torch.where(done, frames, f1))
        self.ep_step.copy_(torch.where(done, 0, ep_step1))
        self.a_prev2.copy_(torch.where(m, 0.0, torch.where(first.unsqueeze(-1), a_used, old["a_prev"])))
        self.a_prev.copy_(torch.where(m, 0.0, a_used))
        self.lpf_pending.copy_(torch.where(done, True, self.lpf_pending))
        self.start_bin.copy_(torch.where(done, bins, b))
        self.ep_disc_ret.copy_(torch.where(done, 0.0, disc_ret))
        self.ep_ret.copy_(torch.where(done, 0.0, ep_ret))
        # The eager step hands out ``a_used`` itself as the new ``a_prev`` and the reset then zeroes the
        # ended rows, so the transition it stores carries a zero action there; keep that as it is.
        self._a_used.masked_fill_(m, 0.0)
        return tr

    def raise_if_invalid(self) -> None:
        """Raise if a replayed reset carried non-finite state: the simulator latches these verdicts on the
        device and this is the one host read."""
        verdicts = getattr(self.backend, "tensor_validation_verdicts", None)
        if callable(verdicts):
            verdicts = verdicts()
        if verdicts is not None:
            verdicts.flush()

    @classmethod
    def add_cli_args(cls, parser: argparse.ArgumentParser) -> None:
        return None

    @classmethod
    def launch(
        cls,
        sim_cfg: SimConfig,
        cli_args: Any = None,
        *,
        use_obj_assets: bool = True,
        device: str = "cuda:0",
    ) -> AbstractContextManager[Any]:
        return nullcontext(None)

    def close(self) -> None:
        return None


_BUILTIN_BACKENDS: dict[str, str] = {
    "mjwarp": "dexify.sim.isaaclab_mjwarp",
    "isaaclab": "dexify.sim.isaaclab_mjwarp",
    "isaaclab_mjwarp": "dexify.sim.isaaclab_mjwarp",
    "unilab": "dexify.sim.unilab_mjwarp",
    "unilab_mjwarp": "dexify.sim.unilab_mjwarp",
}


def get_sim_backend(name: str) -> type[SimBackendAdapter]:
    """Lazily load and return the registered SimBackend adapter class for `name`."""
    key = name.lower().strip()
    if key in _BUILTIN_BACKENDS:
        importlib.import_module(_BUILTIN_BACKENDS[key])
    return REGISTRY.get("sim", key)
