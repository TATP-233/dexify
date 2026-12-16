"""Dyna-BPTT Trainer: differentiable world-model fitting, imagined BPTT, and real/imagined GAE critic."""

from __future__ import annotations

import csv
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from ..config import TrainConfig
from ..core.buffer import ReplayBuffer
from ..core.cuda_graphs import CapturedUpdate, cumprod_without_host_sync
from ..core.compile import configure_inductor
from ..core.nn import frozen_view
from ..core.rotations import quat_to_mat
from ..data.motion import MotionDataset
from ..data.sampling import EnvSampler
from ..mdp.features import normalize_xi, xi_dim
from ..mdp.obs import DexMDP
from ..sim.base import SimBackend
from ..sim.fast_step import GraphedStepper
from .checkpoint import load_checkpoint, save_checkpoint
from .ema import PolicyEMA

_LOG_KEYS = ("wm_loss", "imag_ret", "v_loss", "pi_gn", "pi_skip")


def _argsort_perm(n: int, device: torch.device) -> torch.Tensor:
    """A uniform random permutation without ``randperm``'s host-side workspace setup."""
    return torch.argsort(torch.rand(n, device=device), stable=False)


class DynaBPTTTrainer:
    """Dexify Dyna-BPTT trainer over any SimBackend, WorldModel, Policy, and Critic."""

    def __init__(
        self,
        cfg: TrainConfig,
        env: SimBackend,
        motion: MotionDataset,
        mdp: DexMDP,
        wm: nn.Module,
        pi: nn.Module,
        critic: nn.Module,
        log_dir: str | Path | None = None,
        sampler: EnvSampler | None = None,
    ) -> None:
        self.cfg = cfg
        self.algo = cfg.algo
        self.env = env
        self.motion = motion
        self.mdp = mdp
        self.wm = wm
        self.pi = pi
        self.critic = critic
        self.sampler = sampler
        self.seen_objects: set[int] = set(
            torch.unique(env.env_slot).tolist() if hasattr(env, "env_slot") else []
        )
        self.device = env.device
        self.log_dir = Path(log_dir or cfg.log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        cfg.save_yaml(self.log_dir / "config.yaml")

        self.nj = mdp.nj
        self.nj_hand = mdp.nj_hand
        self.H_hands = mdp.H
        self.K = cfg.obs.goal_frames
        self.hist = cfg.obs.hist
        self.HZ = cfg.algo.horizon

        state_dim = 2 * self.nj + 13
        self.buf = ReplayBuffer(
            capacity=cfg.algo.buffer_steps,
            num_envs=env.num_envs,
            state_dim=state_dim,
            action_dim=self.nj,
            xi_dim=xi_dim(mdp.hand),
            device=self.device,
        )

        # Frozen views sharing live weights/buffers (avoids toggling requires_grad under CUDA graphs)
        self.wm_f = frozen_view(wm)
        self.critic_f = frozen_view(critic)
        self.ema = PolicyEMA(pi, decay=cfg.algo.ema) if cfg.algo.ema > 0 else None

        # The CUDA-graph path (algo.cuda_graphs) replays the collect step and the three updates from
        # fixed addresses: fused Adam reading a device-resident learning rate, no host read per iteration.
        self.graphs = bool(cfg.algo.cuda_graphs and self.device.type == "cuda")
        self.fast_step = bool(cfg.algo.fast_step and getattr(env, "fast_reset", False))
        lr = cfg.algo.lr
        if self.graphs:
            self.lr_t = torch.tensor(float(lr), device=self.device)
            self.opt_wm = torch.optim.Adam(wm.parameters(), lr=self.lr_t, fused=True, capturable=True)
            self.opt_pi = torch.optim.Adam(pi.parameters(), lr=self.lr_t, betas=(0.9, 0.95), fused=True, capturable=True)
            self.opt_critic = torch.optim.Adam(critic.parameters(), lr=self.lr_t, fused=True, capturable=True)
        else:
            self.opt_wm = torch.optim.Adam(wm.parameters(), lr=lr)
            self.opt_pi = torch.optim.Adam(pi.parameters(), lr=lr, betas=(0.9, 0.95))
            self.opt_critic = torch.optim.Adam(critic.parameters(), lr=lr)
        self._stepper: GraphedStepper | None = None
        self._obs_hist_fast: torch.Tensor | None = None
        self._S_act: tuple[torch.Tensor, ...] | None = None
        self._kc_act: dict[str, Any] | None = None
        self._sim_r = torch.zeros((), device=self.device)
        self._wm_update: CapturedUpdate | None = None
        self._pi_update: CapturedUpdate | None = None
        self._pi_step: CapturedUpdate | None = None
        self._critic_update: CapturedUpdate | None = None
        self._gn = torch.zeros((), device=self.device)
        self._Xf: torch.Tensor | None = None
        self._Yf: torch.Tensor | None = None
        # What the next log line reports: the values of the latest iteration, kept on the device.
        self._last: dict[str, torch.Tensor] = {k: torch.zeros((), device=self.device) for k in _LOG_KEYS}
        self._sdf_gen = getattr(motion, "sdf_gen", 0)

        # World-model error floor (joints rad / rad/s, object m / rad / m/s / rad/s)
        self.err_floor = torch.tensor(
            [1e-3] * self.nj + [1e-2] * self.nj + [1e-3] * 3 + [1e-2] * 3 + [1e-2] * 3 + [5e-2] * 3,
            device=self.device,
        )
        alpha = mdp.hand.lpf_alpha(cfg.sim.finger.lpf_hz, cfg.sim.wrist.lpf_hz)
        self.alpha = torch.tensor(alpha * self.H_hands, device=self.device)

        # Exploration AR(1) block action noise per env (randomly permuted so blocks span all clip types & objects)
        blocks = cfg.algo.noise_blocks or (cfg.algo.action_noise,)
        n_b = len(blocks)
        idx_b = (torch.arange(env.num_envs, device=self.device) * n_b) // max(1, env.num_envs)
        perm_g = torch.Generator(device=self.device).manual_seed(int(cfg.algo.seed) + 1337)
        idx_b = idx_b[torch.randperm(env.num_envs, device=self.device, generator=perm_g)]
        self.env_noise_std = torch.tensor(blocks, device=self.device)[idx_b].unsqueeze(-1)
        f_scale = [1.0] * 6 + [cfg.algo.finger_noise_scale] * mdp.hand.num_finger
        self.joint_noise_scale = torch.tensor(f_scale * self.H_hands, device=self.device)
        self.noise_rho = float(cfg.algo.noise_rho)
        self.noise_state = torch.zeros(env.num_envs, self.nj, device=self.device)
        low_noise = (self.env_noise_std.squeeze(-1) <= cfg.algo.noise_real_max).nonzero(as_tuple=False).squeeze(-1)
        if len(low_noise) > 0:
            self.buf.real_envs = low_noise

        self.obs_hist: torch.Tensor | None = None
        self.gn_hist: list[float] = []
        self.iteration = 0
        self.sim_steps = 0

        # Compile hot functions. torch.compile's own graphs (reduce-overhead) cannot nest in the
        # explicit ones, so that path compiles everything in default mode.
        do_compile = bool(cfg.algo.compile and self.device.type == "cuda")
        if do_compile:
            configure_inductor()
        wm_mode = "default" if self.graphs else cfg.algo.wm_compile_mode
        compiled = lambda fn, mode="default": torch.compile(fn, mode=mode) if do_compile else fn  # noqa: E731
        self._imag_step_fn = compiled(self._imag_step, cfg.algo.imag_compile_mode)
        self._wm_loss_fn = compiled(self._wm_loss, wm_mode)
        self._v_loss_fn = compiled(self._v_loss, wm_mode)
        self._critic_in_fn = compiled(self._critic_input)
        self._collect_fn = compiled(self._collect_features)
        self._wm_norm_io_fn = compiled(self._wm_norm_io)
        if do_compile and hasattr(self.env, "outcome_fn"):
            self.env.outcome_fn = torch.compile(self.env.outcome_fn)

    def _bind_lr(self) -> None:
        """Point the optimizers at the device learning rate again (``load_state_dict`` overwrites the groups)."""
        if self.graphs:
            for opt in (self.opt_wm, self.opt_pi, self.opt_critic):
                for pg in opt.param_groups:
                    pg["lr"], pg["fused"], pg["capturable"] = self.lr_t, True, True

    def _unflatten(self, flat: torch.Tensor) -> tuple[torch.Tensor, ...]:
        nj = self.nj
        q = flat[..., :nj]
        qd = flat[..., nj : 2 * nj]
        op = flat[..., 2 * nj : 2 * nj + 3]
        oq = flat[..., 2 * nj + 3 : 2 * nj + 7]
        ov = flat[..., 2 * nj + 7 : 2 * nj + 10]
        ow = flat[..., 2 * nj + 10 : 2 * nj + 13]
        return (q, qd, op, quat_to_mat(oq), ov, ow)

    def _lr_at(self, it: int) -> float:
        base = self.algo.lr
        if it >= self.algo.lr_decay_iters:
            return base * 0.03
        return base * (0.03 + 0.97 * 0.5 * (1.0 + math.cos(math.pi * it / self.algo.lr_decay_iters)))

    def _collect_features(self, S, a_prev, xi, f):
        kc = self.mdp.kin_cache(S)
        sg = self.mdp.link_sdf(S, f, kc)
        return self.mdp.obs(S, a_prev, xi, f, kc), self.mdp.goal(S, f, self.K, kc), self.mdp.pi_shape(S, f, kc, sg), kc

    def _critic_input(self, S, f, xi, kc=None, sg=None) -> torch.Tensor:
        cf = self.mdp.critic_features(S, f, normalize_xi(xi, self.mdp.hand), kc, sg)
        return torch.cat((cf, self.mdp.goal(S, f, self.K, kc)), -1)

    def _v_loss(self, X: torch.Tensor, Y: torch.Tensor) -> torch.Tensor:
        return ((self.critic(X) - Y) ** 2).mean()

    def _wm_norm_io(self, S, a, f, xi, S1, kc):
        return self.wm.inputs(S, a, f, xi, kc), self.wm.targets(S, S1)

    def _wm_loss(self, s, a, f, xi, s1, mask) -> torch.Tensor:
        S = self._unflatten(s[:, 0])
        std = torch.maximum(self.wm.out_norm.std(), self.err_floor)
        tab = self.wm.prepare_context() if self.cfg.models.world_model.obj_enc_once else None
        total = 0.0
        for j in range(self.algo.wm_window):
            S = self.wm.step(S, a[:, j], f[:, j], xi[:, j], obj_table=tab)
            err = self.wm.state_error(S, self._unflatten(s1[:, j]))
            total = total + ((err / std) ** 2).mean(-1) * mask[:, j]
        return (total / self.algo.wm_window).mean()

    def _imag_step(self, S, o_hist, a_prev, a_prev2, f, xi, pend, ep, kc, sg, tab):
        kc = kc if kc is not None else self.mdp.kin_cache(S)
        sg = sg if sg is not None else self.mdp.link_sdf(S, f, kc)
        g = self.mdp.goal(S, f, self.K, kc)
        sh = self.mdp.pi_shape(S, f, kc, sg)
        a = self.pi(o_hist, g, self.mdp.ref_action(f), sh)
        a_used = torch.where(pend.unsqueeze(-1), a, self.alpha * a + (1.0 - self.alpha) * a_prev)
        a_used = self.mdp.wrist_limit(a_used, a_prev, a_prev if a_prev2 is None else a_prev2, f, ep)
        S1 = self.wm_f.step(S, a_used, f, xi, kc, sg, obj_table=tab)
        kc1 = self.mdp.kin_cache(S1)
        sg1 = self.mdp.link_sdf(S1, f, kc1)
        d = self.mdp.soft_termination(S1, f, kc=kc1)
        ap = torch.where(pend.unsqueeze(-1), a_used, a_prev)
        r = self.mdp.reward(S1, f, a_used, ap, a_prev2=a_prev2, ep_step=ep + 1, kc=kc1, sg=sg1)
        f1 = f + 1
        o1 = self.mdp.add_noise(self.mdp.obs(S1, a_used, xi, f1, kc1), self.cfg.obs.noise_imag)
        o_hist1 = torch.cat((o_hist[:, 1:], o1.unsqueeze(1)), 1)
        return S1, a_used, o_hist1, f1, r, d, ep + 1, kc1, sg1

    # ---- Collection -------------------------------------------------------------------------------------

    @torch.no_grad()
    def _act_body(self) -> torch.Tensor:
        """Collect step up to the control: ``collect_step`` as a fixed-shape pass, every buffer written
        in place (the act graph of ``GraphedStepper``)."""
        env = self.env
        S = env.state()
        o, g, sh, kc = self._collect_fn(S, env.a_prev, env.xi, env.f)
        o_noisy = self.mdp.add_noise(o, self.cfg.obs.noise_collect)
        if self._obs_hist_fast is None:
            self._obs_hist_fast = torch.zeros(env.num_envs, self.hist, o_noisy.shape[-1], device=self.device)
        fresh = (env.ep_step == 0).view(-1, 1, 1)
        shifted = torch.cat((self._obs_hist_fast[:, 1:], o_noisy.unsqueeze(1)), 1)
        # The buffer starts at the first step of a fresh environment set, where every row is fresh.
        self._obs_hist_fast.copy_(torch.where(fresh, o_noisy.unsqueeze(1).expand_as(shifted), shifted))
        self.pi.obs_norm.update(o_noisy)
        self.pi.goal_norm.update(g)
        self.pi.shape_norm.update(sh)
        a_det = self.pi(self._obs_hist_fast, g, self.mdp.ref_action(env.f), sh)
        fresh1 = (env.ep_step == 0).unsqueeze(-1)
        eps = torch.randn_like(a_det) * self.joint_noise_scale
        rho = self.noise_rho
        self.noise_state.copy_(
            torch.where(fresh1, eps, rho * self.noise_state + math.sqrt(max(0.0, 1.0 - rho * rho)) * eps)
        )
        env.prepare_action((a_det + self.env_noise_std * self.noise_state).clamp(-1.0, 1.0), S)
        self._S_act, self._kc_act = S, kc
        return env.control()

    @torch.no_grad()
    def _post_body(self, tr: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Collect step after the physics: the transition into the buffer and the world-model
        normalizers (the post graph of ``GraphedStepper``, around ``env.assess``)."""
        self.buf.add_at(tr, self.buf.ptr_dev)
        S1 = self._unflatten(tr["s1"])
        wm_in, wm_tgt = self._wm_norm_io_fn(self._S_act, tr["a"], tr["f"], tr["xi"], S1, self._kc_act)
        self.wm.in_norm.update(wm_in)
        self.wm.out_norm.update(wm_tgt)
        self._sim_r.add_(tr["r"].mean())
        return tr

    @torch.no_grad()
    def collect_step(self) -> dict[str, Any]:
        if self.fast_step:
            if self._stepper is None:
                self._stepper = GraphedStepper(self.env, self._act_body, self._post_body, graphs=self.graphs)
            tr = self._stepper.step()
            self.buf.advance()
            self.sim_steps += self.env.num_envs
            return tr
        S = self.env.state()
        o, g, sh, kc = self._collect_fn(S, self.env.a_prev, self.env.xi, self.env.f)
        o_noisy = self.mdp.add_noise(o, self.cfg.obs.noise_collect)
        if self.obs_hist is None:
            self.obs_hist = o_noisy.unsqueeze(1).repeat(1, self.hist, 1)
        else:
            fresh = (self.env.ep_step == 0).view(-1, 1, 1)
            self.obs_hist = torch.where(
                fresh,
                o_noisy.unsqueeze(1).expand_as(self.obs_hist),
                torch.cat((self.obs_hist[:, 1:], o_noisy.unsqueeze(1)), 1),
            )
        # Update policy normalizers during collection
        self.pi.obs_norm.update(o_noisy)
        self.pi.goal_norm.update(g)
        self.pi.shape_norm.update(sh)

        a_det = self.pi(self.obs_hist, g, self.mdp.ref_action(self.env.f), sh)
        fresh1 = (self.env.ep_step == 0).unsqueeze(-1)
        eps = torch.randn_like(a_det) * self.joint_noise_scale
        rho = self.noise_rho
        self.noise_state = torch.where(fresh1, eps, rho * self.noise_state + math.sqrt(max(0.0, 1.0 - rho * rho)) * eps)
        a_exp = (a_det + self.env_noise_std * self.noise_state).clamp(-1.0, 1.0)

        tr = self.env.step(a_exp)
        self.buf.add(tr)
        self.sim_steps += self.env.num_envs

        # Update WM input/output normalizers from live transition
        S1 = self._unflatten(tr["s1"])
        wm_in, wm_tgt = self._wm_norm_io_fn(S, tr["a"], tr["f"], tr["xi"], S1, kc)
        self.wm.in_norm.update(wm_in)
        self.wm.out_norm.update(wm_tgt)
        return tr

    # ---- World model ------------------------------------------------------------------------------------

    def _wm_epoch(self, loss_acc: torch.Tensor, set_to_none: bool) -> None:
        mark_cg = self.algo.compile and self.algo.wm_compile_mode != "default" and self.device.type == "cuda"
        for _ in range(self.algo.wm_batches):
            w = self.buf.windows(self.algo.wm_batch_size, self.algo.wm_window)
            self.opt_wm.zero_grad(set_to_none=set_to_none)
            if mark_cg:
                torch.compiler.cudagraph_mark_step_begin()
            loss = self._wm_loss_fn(w["s"], w["a"], w["f"], w["xi"], w["s1"], w["mask"])
            loss.backward()
            nn.utils.clip_grad_norm_(self.wm.parameters(), 1.0)
            self.opt_wm.step()
            loss_acc.add_(loss.detach())

    def wm_update(self) -> float | None:
        """One world-model epoch. Returns the mean loss, or ``None`` when the epoch is replayed from a
        CUDA graph: the mean is then kept on the device for the next log line (``_read_log``)."""
        loss_acc = torch.zeros((), device=self.device)
        if not self.graphs:
            self._wm_epoch(loss_acc, set_to_none=True)
            return float(loss_acc) / max(1, self.algo.wm_batches)
        if self._wm_update is None:

            def body() -> None:
                acc = torch.zeros((), device=self.device)
                self._wm_epoch(acc, set_to_none=False)
                self._last["wm_loss"].copy_(acc / self.algo.wm_batches)

            self._wm_update = CapturedUpdate(body, self.wm, self.opt_wm)
        self._wm_update()
        return None

    # ---- Policy and critic ------------------------------------------------------------------------------

    def _sample_valid_starts(self, batch_size: int):
        """Rejection-sample buffer starts whose clip does not end within the imagination horizon."""
        starts, hists, n = [], [], 0
        for _ in range(32):
            s, h = self.buf.starts(2 * batch_size, self.hist)
            last = self.motion.clip_end[self.motion.clip_id[s["f"]]] - 1
            ok = s["f"] + self.HZ < last
            idx = ok.nonzero(as_tuple=False).flatten()[: batch_size - n]
            if len(idx) > 0:
                starts.append({k: v[idx] for k, v in s.items()})
                hists.append({k: v[idx] for k, v in h.items()})
                n += len(idx)
                if n >= batch_size:
                    break
        if n < batch_size:
            s, h = self.buf.starts(batch_size - n, self.hist)
            starts.append(s)
            hists.append(h)
        return (
            {k: torch.cat([d[k] for d in starts], 0) for k in starts[0]},
            {k: torch.cat([d[k] for d in hists], 0) for k in hists[0]},
        )

    def _valid_starts(self, batch_size: int):
        """``_sample_valid_starts`` without a host read: twice as many candidates as needed, the valid
        ones first. About a tenth of the buffered frames sit this close to a clip end, so a batch never
        falls short; if it did, the last rows would be unfiltered starts, as in the baseline's top-up."""
        s, h = self.buf.starts(2 * batch_size, self.hist)
        last = self.motion.clip_end[self.motion.clip_id[s["f"]]] - 1
        order = torch.argsort((s["f"] + self.HZ < last).to(torch.int8), dim=0, descending=True, stable=True)[:batch_size]
        return {k: v[order] for k, v in s.items()}, {k: v[order] for k, v in h.items()}

    def _policy_core(
        self,
        s: dict[str, torch.Tensor],
        h: dict[str, torch.Tensor],
        alive_fn: Callable[[torch.Tensor], torch.Tensor],
        set_to_none: bool,
        mark_step: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Imagination rollout, policy gradient and its clipping, and the critic targets: the part of the
        policy update before its optimizer step is decided. Returns the gradient norm, the imagined
        return, and the (input, target) rows of the critic fit."""
        S0 = self._unflatten(s["s"])
        xi, f, a_prev, ep = s["xi"], s["f"], s["a_prev"], s["ep_step"]
        pend = ep == 0
        with torch.no_grad():
            o_hist = self.mdp.add_noise(
                self.mdp.obs(self._unflatten(h["s"]), h["a_prev"], h["xi"], h["f"]),
                self.cfg.obs.noise_imag,
            )
            tab = self.wm_f.prepare_context() if self.cfg.models.world_model.obj_enc_once else None
            kc = self.mdp.kin_cache(S0)
            sg = self.mdp.link_sdf(S0, f, kc)

        if mark_step:
            torch.compiler.cudagraph_mark_step_begin()
        self.opt_pi.zero_grad(set_to_none=set_to_none)
        S = S0
        a_prev2 = h["a_prev"][:, -2] if self.hist > 1 else a_prev
        rs, ds, states = [], [], []
        states.append((tuple(x.detach() for x in S), f))
        for _ in range(self.HZ):
            a_in = a_prev
            S, a_prev, o_hist, f, r, d, ep, kc, sg = self._imag_step_fn(
                S, o_hist, a_prev, a_prev2, f, xi, pend, ep, kc, sg, tab
            )
            a_prev2 = torch.where(pend.unsqueeze(-1), a_prev, a_in)
            pend = torch.zeros_like(pend)
            rs.append(r)
            ds.append(d)
            states.append((tuple(x.detach() for x in S), f))

        r_t = torch.stack(rs)
        d_t = torch.stack(ds)
        alive = alive_fn(1.0 - d_t)
        c_t = torch.cat((torch.ones(1, r_t.shape[1], device=self.device), alive[:-1]), 0)
        disc = self.algo.gamma ** torch.arange(self.HZ, device=self.device, dtype=torch.float32).unsqueeze(-1)
        v_end = self.critic_f(self._critic_in_fn(S, f, xi, kc, sg))
        J = (disc * c_t * r_t).sum(0) + (self.algo.gamma**self.HZ) * alive[-1] * v_end
        pi_loss = -J.mean()
        pi_loss.backward()
        gn = nn.utils.clip_grad_norm_(self.pi.parameters(), 1.0)
        nn.utils.clip_grad_value_(self.pi.parameters(), 0.1)

        # Critic targets: imagined GAE + real TD(lambda) windows. The critic inputs are no-grad features,
        # so every state of the rollout (and every row of the real windows) goes through the feature
        # extraction in one batch instead of one call per step: the same work in far fewer launches.
        with torch.no_grad():
            X = self._critic_in_fn(
                tuple(torch.cat([st[0][i] for st in states]) for i in range(6)),
                torch.cat([st[1] for st in states]),
                xi.expand(self.HZ + 1, *xi.shape).flatten(0, 1),
            ).unflatten(0, (self.HZ + 1, -1))  # (HZ + 1, B, crit_dim)
            del states

            use_real = self.algo.critic_real > 0 and self.buf.size >= self.algo.critic_real_len
            if use_real:
                w = self.buf.recent_windows(self.algo.critic_real, self.algo.critic_real_len, self.algo.critic_real_recent)
                kw, nr = w["f"].shape[1], w["f"].shape[0]
                f1w = torch.minimum(w["f"] + 1, self.motion.clip_end[self.motion.clip_id[w["f"]]] - 1)
                Xr = self._critic_in_fn(self._unflatten(w["s"].flatten(0, 1)), w["f"].flatten(0, 1), w["xi"].flatten(0, 1)).unflatten(0, (nr, kw))
                Xr1 = self._critic_in_fn(self._unflatten(w["s1"].flatten(0, 1)), f1w.flatten(0, 1), w["xi"].flatten(0, 1)).unflatten(0, (nr, kw))
                self.critic.norm.update(torch.cat((X.flatten(0, 1), Xr.flatten(0, 1)), 0))
            else:
                self.critic.norm.update(X)

            V = self.critic(X)
            R = V[-1]
            rews, dones = r_t.detach(), d_t.detach()
            targets_list = []
            for t in range(self.HZ - 1, -1, -1):
                R = rews[t] + self.algo.gamma * (1.0 - dones[t]) * ((1.0 - self.algo.lam) * V[t + 1] + self.algo.lam * R)
                targets_list.append(R)
            targets = torch.stack(targets_list[::-1])
            Xf = X[:-1].reshape(-1, X.shape[-1])
            Yf = targets.reshape(-1)

            if use_real:
                V1 = self.critic(Xr1)
                nb = 1.0 - (w["done"] & ~w["trunc"]).float()
                cut = w["done"]
                G = w["r"][:, -1] + self.algo.gamma * nb[:, -1] * V1[:, -1]
                real_t = [G]
                for j in range(kw - 2, -1, -1):
                    G = w["r"][:, j] + self.algo.gamma * nb[:, j] * torch.where(
                        cut[:, j], V1[:, j], (1.0 - self.algo.lam) * V1[:, j] + self.algo.lam * G
                    )
                    real_t.append(G)
                real_t_t = torch.stack(real_t[::-1], 1)
                Xf = torch.cat((Xf, Xr.flatten(0, 1)), 0)
                Yf = torch.cat((Yf, real_t_t.flatten()), 0)
        return gn, J.mean().detach(), Xf, Yf

    def _critic_fit(
        self,
        Xf: torch.Tensor,
        Yf: torch.Tensor,
        randperm: Callable[..., torch.Tensor],
        set_to_none: bool,
    ) -> torch.Tensor:
        n = Xf.shape[0]
        mb = max(1, n // self.algo.critic_minibatches)
        v_loss_acc = torch.zeros((), device=self.device)
        v_steps = 0
        mark_cg = self.algo.compile and self.algo.wm_compile_mode != "default" and self.device.type == "cuda"
        for _ in range(self.algo.critic_epochs):
            perm = randperm(n, device=self.device)
            for i in range(self.algo.critic_minibatches):
                idx = perm[i * mb : (i + 1) * mb]
                self.opt_critic.zero_grad(set_to_none=set_to_none)
                if mark_cg:
                    torch.compiler.cudagraph_mark_step_begin()
                vl = self._v_loss_fn(Xf[idx], Yf[idx])
                vl.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), 1.0)
                self.opt_critic.step()
                v_loss_acc = v_loss_acc + vl.detach()
                v_steps += 1
        return v_loss_acc / max(1, v_steps)

    def _skip_step(self, gn: float) -> bool:
        """Whether the policy step is skipped: a non-finite gradient norm, or a spike far above the
        median of the recent ones."""
        return (not math.isfinite(gn)) or (
            len(self.gn_hist) >= 50 and gn > self.algo.gn_spike * sorted(self.gn_hist)[len(self.gn_hist) // 2]
        )

    def _pi_body(self) -> None:
        """The policy update up to its optimizer step (gradient, clipping, critic targets)."""
        s, h = self._valid_starts(self.algo.pi_batch_size)
        gn, imag_ret, self._Xf, self._Yf = self._policy_core(s, h, cumprod_without_host_sync, set_to_none=False)
        self._gn.copy_(gn)
        self._last["imag_ret"].copy_(imag_ret)

    def _pi_step_body(self) -> None:
        self.opt_pi.step()
        if self.ema is not None:
            self.ema.update()

    def _critic_body(self) -> None:
        self._last["v_loss"].copy_(self._critic_fit(self._Xf, self._Yf, _argsort_perm, set_to_none=False))

    def _graphed_policy_and_critic_update(self) -> dict[str, float]:
        self._pi_update()
        gn = float(self._gn)  # the one host read of an iteration: the gradient norm decides the step
        skip = self._skip_step(gn)
        if not skip:
            self._pi_step()
        if math.isfinite(gn):
            self.gn_hist.append(gn)
            del self.gn_hist[:-500]
        self._critic_update()
        self._last["pi_gn"].fill_(gn)
        self._last["pi_skip"].fill_(float(skip))
        return {"imag_ret": 0.0, "pi_gn": gn, "pi_skip": float(skip), "v_loss": 0.0}

    def policy_and_critic_update(self) -> dict[str, float]:
        if self.graphs:
            if self._pi_update is None:
                ema_state = (self.ema.shadow,) if self.ema is not None else ()
                self._pi_update = CapturedUpdate(self._pi_body, self.pi, self.opt_pi, self.critic)
                self._pi_step = CapturedUpdate(self._pi_step_body, self.pi, self.opt_pi, *ema_state)
                self._critic_update = CapturedUpdate(self._critic_body, self.critic, self.opt_critic)
            return self._graphed_policy_and_critic_update()

        s, h = self._sample_valid_starts(self.algo.pi_batch_size)
        gn_t, J_mean, Xf, Yf = self._policy_core(
            s, h, lambda d: torch.cumprod(d, 0), set_to_none=True,
            mark_step=self.algo.imag_compile_mode != "default" and self.device.type == "cuda",
        )
        gn = float(gn_t)
        skip = self._skip_step(gn)
        if not skip:
            self.opt_pi.step()
            if self.ema is not None:
                self.ema.update()
        if math.isfinite(gn):
            self.gn_hist.append(gn)
            del self.gn_hist[:-500]

        v_loss = self._critic_fit(Xf, Yf, torch.randperm, set_to_none=True)
        return {
            "imag_ret": float(J_mean),
            "pi_gn": gn,
            "pi_skip": float(skip),
            "v_loss": float(v_loss),
        }

    def _read_log(self) -> dict[str, float]:
        """The logged quantities of the latest iteration, which is what the eager path reports. The
        graphed path keeps them on the device, so this is its only host read of the period."""
        v = torch.stack([self._last[k] for k in _LOG_KEYS]).tolist()
        return {"wm_loss": v[0], "imag_ret": v[1], "v_loss": v[2], "pi_gn": v[3], "pi_skip": v[4]}

    def init_weights(self, ckpt_path: str | Path) -> None:
        """Warm-start model weights & EMA from a checkpoint with fresh iteration=0 and optimizers."""
        _, ck = load_checkpoint(ckpt_path, map_location=self.device)
        self.wm.load_state_dict(ck["wm"])
        self.pi.load_state_dict(ck["pi"])
        self.critic.load_state_dict(ck["critic"])
        if self.ema is not None:
            self.ema.shadow.load_state_dict(ck["pi"])
        print(
            f"[init_ckpt] warm-started weights from {ckpt_path} "
            f"(source it={int(ck.get('iteration', 0))}, starting fresh finetune at it=0)",
            flush=True,
        )

    def resume(self, ckpt_path: str | Path) -> int:
        """Restore model weights, EMA, optimizers (if present), iteration, and sim_steps."""
        _, ck = load_checkpoint(ckpt_path, map_location=self.device)
        self.wm.load_state_dict(ck["wm"])
        self.pi.load_state_dict(ck.get("pi_raw", ck["pi"]))
        self.critic.load_state_dict(ck["critic"])
        if self.ema is not None:
            self.ema.shadow.load_state_dict(ck["pi"])
        if "opt_wm" in ck:
            self.opt_wm.load_state_dict(ck["opt_wm"])
        if "opt_pi" in ck:
            self.opt_pi.load_state_dict(ck["opt_pi"])
        if "opt_critic" in ck:
            self.opt_critic.load_state_dict(ck["opt_critic"])
        self._bind_lr()
        self.iteration = int(ck.get("iteration", 0))
        self.sim_steps = int(ck.get("sim_steps", 0))
        print(f"[resume] loaded {ckpt_path} at iteration {self.iteration} ({self.sim_steps/1e6:.2f}M steps)", flush=True)
        return self.iteration

    def _sync_graphs(self) -> None:
        """Record the graphs again when the resident SDF grids moved to a new buffer."""
        if getattr(self.motion, "sdf_gen", 0) != self._sdf_gen:
            self._sdf_gen = self.motion.sdf_gen
            for update in (self._wm_update, self._pi_update, self._pi_step, self._critic_update):
                if update is not None:
                    update.reset()
            if self._stepper is not None:
                self._stepper.reset()

    def _resample_objects(self, it: int) -> None:
        assert self.sampler is not None
        self.buf.mark_truncated_last()
        if self.fast_step:
            self.env.raise_if_invalid()
        new_slots, new_clip_type = self.sampler.sample()
        if getattr(self.motion, "sdf_lazy", 0):
            bf = self.buf.d["f"] if self.buf.size == self.buf.T else self.buf.d["f"][: self.buf.size]
            needed = (
                torch.cat((new_slots.reshape(-1), self.motion.frame_slot[bf.reshape(-1)]))
                if self.buf.size > 0
                else new_slots.reshape(-1)
            )
            self.motion.set_sdf_resident(needed)
        self.env.reassign_objects(new_slots, new_clip_type)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            if hasattr(self.env, "_trim_warp_pool"):
                self.env._trim_warp_pool()
        self.obs_hist = None
        self.seen_objects.update(torch.unique(new_slots).tolist())
        print(
            f"it {it:6d} | resampled objects: {len(torch.unique(new_slots))} active, "
            f"{len(self.seen_objects)}/{len(self.sampler.all_slots)} seen",
            flush=True,
        )

    def train(self, iterations: int | None = None) -> None:
        total_iters = int(iterations or self.algo.iterations)
        start_it = self.iteration
        while self.buf.size < self.algo.warmup_steps:
            self.collect_step()
        self._sim_r.zero_()

        log_csv = self.log_dir / "train_log.csv"
        fieldnames = ["iteration", "sim_steps", "wm_loss", "imag_ret", "v_loss", "pi_gn", "sim_r", "it_s"]
        write_hdr = not log_csv.exists()
        t0 = time.perf_counter()
        collect_acc = 0.0
        # In the fast step the reward mean is accumulated inside the post graph.
        sim_r_sum = self._sim_r if self.fast_step else torch.zeros((), device=self.device)
        sim_r_cnt = 0

        with log_csv.open("a", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=fieldnames)
            if write_hdr:
                writer.writeheader()
            for it in range(start_it + 1, total_iters + 1):
                self.iteration = it
                lr = self._lr_at(it)
                if self.graphs:
                    self.lr_t.fill_(lr)
                else:
                    for opt in (self.opt_wm, self.opt_pi, self.opt_critic):
                        for pg in opt.param_groups:
                            pg["lr"] = lr

                collect_acc += 1.0 / max(self.algo.utd, 1e-6)
                while collect_acc >= 1.0:
                    tr = self.collect_step()
                    if not self.fast_step:
                        sim_r_sum = sim_r_sum + tr["r"].mean()
                    sim_r_cnt += 1
                    collect_acc -= 1.0

                if self.cfg.sim.dr.every_iters > 0 and it > start_it and it % self.cfg.sim.dr.every_iters == 0:
                    self.env.randomize_physics()

                if (
                    self.sampler is not None
                    and self.cfg.data.resample_every > 0
                    and it > start_it
                    and it % self.cfg.data.resample_every == 0
                ):
                    self._resample_objects(it)
                    self._sync_graphs()

                wm_loss = self.wm_update()
                stats = {"imag_ret": 0.0, "v_loss": 0.0, "pi_gn": 0.0}
                if it > self.algo.wm_only_iters:
                    stats = self.policy_and_critic_update()
                    if it == self.algo.wm_only_iters + 1 and self.device.type == "cuda":
                        torch.cuda.empty_cache()

                if it % self.algo.log_every == 0 or it == total_iters:
                    dt = max(time.perf_counter() - t0, 1e-6)
                    it_s = self.algo.log_every / dt
                    if self.graphs:
                        stats = self._read_log()
                        wm_loss = stats["wm_loss"]
                    sim_r = float(sim_r_sum) / max(1, sim_r_cnt)
                    if self.fast_step:
                        self.env.raise_if_invalid()
                    row = {
                        "iteration": it,
                        "sim_steps": self.sim_steps,
                        "wm_loss": round(wm_loss, 5),
                        "imag_ret": round(stats["imag_ret"], 4),
                        "v_loss": round(stats["v_loss"], 5),
                        "pi_gn": round(stats["pi_gn"], 4),
                        "sim_r": round(sim_r, 5),
                        "it_s": round(it_s, 3),
                    }
                    writer.writerow(row)
                    fh.flush()
                    print(
                        f"it {it:6d} | steps {self.sim_steps/1e6:6.2f}M | wm {row['wm_loss']:.4f} | "
                        f"J {row['imag_ret']:.3f} | v {row['v_loss']:.4f} | gn {row['pi_gn']:.2f} | {it_s:.2f} it/s",
                        flush=True,
                    )
                    sim_r_sum.zero_()
                    sim_r_cnt = 0
                    t0 = time.perf_counter()

                if it % self.algo.ckpt_every == 0 or it == total_iters:
                    save_checkpoint(
                        self.log_dir / f"ckpt_{it:06d}.pt",
                        self.cfg,
                        it,
                        self.sim_steps,
                        self.wm,
                        self.pi,
                        self.critic,
                        pi_ema=None if self.ema is None else self.ema.shadow,
                    )
                    save_checkpoint(
                        self.log_dir / "last.pt",
                        self.cfg,
                        it,
                        self.sim_steps,
                        self.wm,
                        self.pi,
                        self.critic,
                        pi_ema=None if self.ema is None else self.ema.shadow,
                        opt_wm=self.opt_wm,
                        opt_pi=self.opt_pi,
                        opt_critic=self.opt_critic,
                    )
