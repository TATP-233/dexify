"""The fast step and its building blocks: the fixed-shape collect step against the eager one, the
fixed-shape reset sampler against ``sample_frames``, the sync-free buffer samplers, and the sync-free
autograd pieces (Cramer solve, cumprod backward, running normalizer)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import torch

from dexify.config import SimConfig, WristConfig, load_config
from dexify.core.buffer import ReplayBuffer
from dexify.core.cuda_graphs import cumprod_without_host_sync
from dexify.core.kinematics import HandKinematics
from dexify.core.nn import RunningNorm
from dexify.data.motion import MotionDataset
from dexify.mdp.actions import ActionProcessor, _solve3, _soft_norm, wrist_rot_axes
from dexify.mdp.obs import DexMDP
from dexify.robots import load_hand_spec
from dexify.sim.base import BaseTrackingBackend, step_outcome
from tests._synthetic import build_synthetic_workspace

TRACK = (
    "f", "ep_step", "a_prev", "a_prev2", "lpf_pending", "a_filt", "last_target", "xi", "start_bin", "ep_disc_ret", "ep_ret",
)


class _ToyBackend(BaseTrackingBackend):
    """The shared tracking logic over a toy plant: the joint buffer follows its control target."""

    fast_reset = True

    def __init__(self, num_envs: int, motion: MotionDataset, mdp: DexMDP) -> None:
        self._init_tracking_state(SimConfig(), num_envs, motion, mdp, 0, device="cpu")
        self._act_joint = torch.arange(self.nj)
        self.x = torch.zeros(num_envs, self.nj)
        self.reset(torch.arange(num_envs))

    def state(self):
        q, f = self.x.clone(), self.f
        return (q, 0.5 * q, self.motion.obj_p[f], self.motion.obj_R[f], self.motion.obj_v[f], self.motion.obj_w[f])

    def _write(self, rows: torch.Tensor, frames: torch.Tensor) -> None:
        q = torch.clamp(self.motion.q[frames], self.mdp.q_lo, self.mdp.q_hi)
        if rows.dtype == torch.bool:
            self.x[rows] = q[rows]
        else:
            self.x[rows] = q

    def reset(self, env_ids: torch.Tensor, frames: torch.Tensor | None = None) -> None:
        if len(env_ids) == 0:
            return
        if frames is None:
            frames, bins = self.sample_frames(env_ids)
        else:
            bins = self.motion.frame_bin[frames]
        self._write(env_ids, frames)
        self._reset_tracking_buffers(env_ids, frames, bins)

    def reset_worlds(self, done: torch.Tensor, frames: torch.Tensor, bins: torch.Tensor) -> None:
        self._write(done, frames)

    def simulate(self, ctrl: torch.Tensor) -> None:
        self.x.mul_(0.9).add_(0.1 * ctrl)

    def control(self) -> torch.Tensor:
        return self.last_target

    def step(self, a: torch.Tensor) -> dict:
        """The eager step as the backends compose it from the shared pieces."""
        S = self.state()
        f, xi, a_prev, a_prev2, ep_step = self.f.clone(), self.xi.clone(), self.a_prev.clone(), self.a_prev2.clone(), self.ep_step.clone()
        a_used, target, first = self._apply_action_filter(a, a_prev, a_prev2, f, ep_step)
        self.simulate(target)
        return self._finalize_step(S, self.state(), a_used, first, a_prev, a_prev2, f, xi, ep_step, None)


def _snapshot(env: _ToyBackend) -> dict:
    s = {k: getattr(env, k).clone() for k in TRACK}
    s.update(bin_G=env.bin_G.clone(), bin_w_avg=env.bin_w_avg.clone(), x=env.x.clone(), rng=torch.get_rng_state())
    return s


def _restore(env: _ToyBackend, s: dict) -> None:
    for k in TRACK:
        getattr(env, k).copy_(s[k])
    env.bin_G.copy_(s["bin_G"])
    env.bin_w_avg.copy_(s["bin_w_avg"])
    env.x.copy_(s["x"])
    torch.set_rng_state(s["rng"])


def _max_diff(a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor | None = None) -> float:
    d = (a.float() - b.float()).abs()
    return float(d[mask].max()) if mask is not None else float(d.max())


def _fast_probs(env: BaseTrackingBackend, e: int, w_avg: torch.Tensor) -> torch.Tensor:
    """Distribution over bins that the fixed-shape sampler builds for env ``e`` (from its tables)."""
    row = slice(int(env._g_idx[e]), int(env._g_idx[e]) + 1)  # a (1, L) slice of the tables
    valid = env._g_valid[row]
    sc = (-25.0 * env.bin_G / env.G_max)[env._g_bin_in[row]].masked_fill(~valid, -torch.inf)
    soft_l = torch.where(valid, (sc - torch.logsumexp(sc, 1, keepdim=True)).exp(), 0.0)
    slot_sum = torch.zeros_like(env._g_count, dtype=torch.float32).index_add_(0, env._g_slot_bin, w_avg)
    tr = env._g_trained[row].float()
    rest = 0.8 * soft_l + 0.2 * (tr * w_avg[env._g_bin_in[row]] / slot_sum[row].clamp_min(1e-30))
    mix = (0.5 * tr / env._g_count[row] + 0.5 * rest)[0]
    return torch.zeros(env.motion.num_bins + 1).index_add_(0, env._g_bin[row].flatten(), mix)


def _base_probs(env: BaseTrackingBackend, e: int, w_avg: torch.Tensor) -> torch.Tensor:
    """The same distribution from the formulas of ``sample_frames`` (its 50/50 mixture)."""
    own = env.bin_group.unsqueeze(0) == env.slots.unsqueeze(1)
    soft = torch.softmax((-25.0 * env.bin_G / env.G_max).masked_fill(~own, -torch.inf), 1).sum(0)
    trained = own.any(0)
    per_slot = lambda x: trained * x / (own * x).sum(1).matmul(own.float()).clamp_min(1e-30)  # noqa: E731
    rest = 0.8 * soft + 0.2 * per_slot(w_avg)
    return (0.5 * per_slot(torch.ones_like(soft)) + 0.5 * rest) * (env.bin_group == env.env_group[e])


def _build(root: Path):
    spec, data_dir, motion_path = build_synthetic_workspace(root)
    cfg = load_config("configs/train/dexify_v1_xhand.yaml")
    kins = [HandKinematics(spec, side=s, device="cpu", data_dir=data_dir) for s in ("right", "left")]
    motion = MotionDataset(motion_path, spec, device="cpu", hands=("right", "left"), sdf_margin=0.1, mano_levels=True)
    return spec, motion, DexMDP(spec, kins, motion, cfg.obs, cfg.rewards, cfg.sim.wrist)


class TestFastStep(unittest.TestCase):
    N = 48

    def test_fast_step_matches_eager_step_from_the_same_state(self) -> None:
        """Per step: environments that did not end track bit for bit; the ended ones restart on a frame of
        their own group with the payload of the eager reset."""
        with tempfile.TemporaryDirectory() as td:
            _, motion, mdp = _build(Path(td))
            env = _ToyBackend(self.N, motion, mdp)
            self.assertIs(env.outcome_fn, step_outcome)
            env.bin_G.copy_(torch.rand_like(env.bin_G) * env.G_max * 0.05)
            env.bin_w_avg.copy_(torch.rand_like(env.bin_w_avg))
            torch.manual_seed(3)
            restarted = 0
            for _ in range(12):
                for _ in range(7):
                    env.step(torch.rand(self.N, env.nj) * 2 - 1)
                before = _snapshot(env)
                a = torch.rand(self.N, env.nj) * 2 - 1
                rng = torch.get_rng_state()
                out = env.step(a.clone())
                out = {k: v.clone() if torch.is_tensor(v) else v for k, v in out.items()}  # a_prev aliases out["a"]
                after = _snapshot(env)
                _restore(env, before)
                torch.set_rng_state(rng)
                env._init_fast_step()
                env.prepare_action(a.clone(), env.state())
                env.simulate(env.control())
                tr = env.assess()
                fast = _snapshot(env)
                keep = ~out["done"]
                restarted += int(out["done"].sum())
                for name in ("a", "a_prev", "f", "r", "term", "done", "ep_step", "xi"):
                    self.assertEqual(_max_diff(torch.as_tensor(out[name]), torch.as_tensor(tr[name])), 0.0, name)
                self.assertEqual(_max_diff(out["s"], tr["s"]), 0.0)
                self.assertEqual(_max_diff(out["s1"], tr["s1"], keep), 0.0)
                for k in ("ep_step", "a_prev", "a_prev2", "ep_disc_ret", "ep_ret", "x"):
                    self.assertEqual(_max_diff(after[k].float(), fast[k].float(), keep), 0.0, k)
                self.assertEqual(_max_diff(after["f"].float(), fast["f"].float(), keep), 0.0)
                self.assertTrue(torch.equal(after["lpf_pending"], fast["lpf_pending"]))
                ids = out["done"].nonzero().flatten()
                if len(ids):
                    fr = fast["f"][ids]
                    self.assertTrue(bool((env.bin_group[motion.frame_bin[fr]] == env.env_group[ids]).all()))
                    self.assertEqual(_max_diff(fast["x"][ids], torch.clamp(motion.q[fr], mdp.q_lo, mdp.q_hi)), 0.0)
                    self.assertEqual(int(fast["ep_step"][ids].abs().sum() + fast["a_prev"][ids].abs().sum()), 0)
                    self.assertTrue(bool((fast["start_bin"][ids] == motion.frame_bin[fr]).all()))
            self.assertGreater(restarted, 0, "no episode ended: the reset path was not exercised")

    def test_fixed_shape_sampler_draws_like_sample_frames(self) -> None:
        """The distribution the fixed-shape sampler builds from its tables is the one ``sample_frames``
        computes from dense masks; its EMA advances only when an episode ended."""
        with tempfile.TemporaryDirectory() as td:
            _, motion, mdp = _build(Path(td))
            env = _ToyBackend(self.N, motion, mdp)
            env._init_fast_step()
            g = torch.Generator().manual_seed(7)
            env.bin_G.copy_(torch.randn(env.bin_G.shape, generator=g).abs() * env.G_max * 0.05)
            env.bin_w_avg.copy_(torch.rand(env.bin_w_avg.shape, generator=g))
            w0 = env.bin_w_avg.clone()
            B = motion.num_bins
            for e in range(self.N):
                pf, p0 = _fast_probs(env, e, w0), _base_probs(env, e, w0)
                self.assertEqual(float(pf[B]), 0.0, "probability mass on the scratch bin")
                self.assertLess(0.5 * float((pf[:B] - p0).abs().sum()), 1e-5)

            # ... and the draws follow it: the empirical mass of every bin is within noise of the table
            hist = torch.zeros(self.N, B)
            draws = 3000
            for _ in range(draws):
                env.bin_w_avg.copy_(w0)  # freeze the EMA: compare the samplers, not their history
                f, b = env._sample_frames_all(torch.zeros((), dtype=torch.bool))
                self.assertTrue(torch.equal(env.bin_w_avg, w0))
                hist.scatter_add_(1, b.clamp_max(B - 1).unsqueeze(1), torch.ones(self.N, 1))
            for e in range(self.N):
                p = _fast_probs(env, e, w0)[:B]
                self.assertTrue(bool(((hist[e] / draws - p).abs() < 6 * (p * (1 - p) / draws) ** 0.5 + 1e-3).all()))

            # ... and the EMA it advances is the one of ``sample_frames``: the softmax weights summed over
            # the groups
            env.bin_w_avg.copy_(w0)
            env._sample_frames_all(torch.ones((), dtype=torch.bool))
            own = env.bin_group.unsqueeze(0) == env.slots.unsqueeze(1)
            soft = torch.softmax((-25.0 * env.bin_G / env.G_max).masked_fill(~own, -torch.inf), 1).sum(0)
            self.assertLess(float((env.bin_w_avg - (w0 * 0.999 + 0.001 * soft)).abs().max()), 1e-6)


class TestSyncFreeBufferSamplers(unittest.TestCase):
    def test_samplers_read_the_ring_from_the_device_mirrors(self) -> None:
        """Same support as the Python-bound form: windows and starts cover the valid rows, the recent
        windows stay in their span, and ``add_at`` / ``advance`` is ``add`` split around a device row."""
        torch.manual_seed(0)
        buf = ReplayBuffer(capacity=16, num_envs=4, state_dim=3, action_dim=2, xi_dim=1, device="cpu")
        for _ in range(10):
            buf.add({k: torch.full(buf.d[k].shape[1:], float(buf.ptr)) for k in buf.fields})
        self.assertEqual((int(buf.ptr_dev), int(buf.size_dev)), (buf.ptr, buf.size))
        w = buf.windows(4000, 4)
        ages = w["f"].long()  # rows 0..9 hold their own index: age == row
        self.assertEqual(w["s"].shape, (4000, 4, 3))
        self.assertTrue(bool(((ages >= 0) & (ages <= 9)).all()))
        self.assertTrue(bool((ages[:, 1:] - ages[:, :-1] == 1).all()))
        self.assertTrue(bool((ages[:, 0] <= 6).all()))  # t0 <= size - k
        s, h = buf.starts(4000, 3)
        self.assertTrue(bool(((s["f"].flatten().long() >= 0) & (s["f"].flatten().long() <= 9)).all()))
        self.assertEqual((h["s"].shape, h["a_prev"].shape), ((4000, 3, 3), (4000, 3, 2)))
        buf.real_envs = torch.tensor([1, 3])
        r = buf.recent_windows(2000, 4, 5)
        r_ages = r["f"].flatten().long().view(2000, 4)
        self.assertTrue(bool(((r_ages[:, 0] >= 1) & (r_ages[:, 0] <= 6)).all()))  # lo = size - recent - k

        row = buf.ptr_dev.clone()
        buf.add_at({k: torch.full(buf.d[k].shape[1:], 7).to(buf.d[k].dtype) for k in buf.fields}, row)
        self.assertTrue(torch.equal(buf.d["s"][int(row)], torch.full((4, 3), 7.0)))
        buf.advance()
        self.assertEqual((buf.ptr, buf.size, int(buf.ptr_dev), int(buf.size_dev)), (11, 11, 11, 11))

    def test_uniform_covers_its_range(self) -> None:
        buf = ReplayBuffer(capacity=4, num_envs=1, state_dim=1, action_dim=1, xi_dim=1, device="cpu")
        counts = torch.bincount(buf._uniform(140000, 7), minlength=7) / 140000
        self.assertLess(float((counts - 1.0 / 7).abs().max()), 0.01)
        self.assertEqual(int(buf._uniform(100, torch.tensor(3)).max()), 2)


class TestSyncFreeAutograd(unittest.TestCase):
    def test_cumprod_without_host_sync_matches_cumprod(self) -> None:
        torch.manual_seed(0)
        for zeros in (0, 1, 3):
            v = torch.rand(9, 200, dtype=torch.float64)
            if zeros:
                v[2, :zeros] = 0.0
                v[5, 100 : 100 + zeros] = 0.0
            g = torch.randn(9, 200, dtype=torch.float64)
            x = v.clone().requires_grad_(True)
            (cumprod_without_host_sync(x) * g).sum().backward()
            y = v.clone().requires_grad_(True)
            (torch.cumprod(y, 0) * g).sum().backward()
            self.assertTrue(torch.equal(x, y))
            self.assertTrue(torch.allclose(x.grad, y.grad, atol=1e-10, rtol=1e-10), f"zeros={zeros}")

    def test_solve3_and_limit_wrist_match_linalg_solve(self) -> None:
        hand = load_hand_spec("xhand")
        nj = hand.num_joints
        ap = ActionProcessor(hand, torch.full((nj,), -5.0), torch.full((nj,), 5.0), wrist_limit=WristConfig().limit)
        torch.manual_seed(0)
        A = torch.randn(4096, 3, 3)
        A = A @ A.transpose(-1, -2) + 1e-4 * torch.eye(3)
        b = torch.randn(4096, 3)
        x64 = torch.linalg.solve(A.double(), b.double())
        self.assertLess(float((_solve3(A, b).double() - x64).abs().max() / x64.abs().max()), 1e-5)

        class _Motion:
            dt = hand.control_dt
            q = torch.randn(400, nj) * 0.2
            qd = torch.randn(400, nj) * 0.1
            clip_start = torch.tensor([0])
            clip_id = torch.zeros(400, dtype=torch.long)

        m = _Motion()
        args = (torch.randn(4096, nj).clamp(-1, 1), torch.randn(4096, nj).clamp(-1, 1), torch.randn(4096, nj).clamp(-1, 1),
                torch.randint(0, 399, (4096,)), torch.randint(0, 50, (4096,)))
        self.assertLess(float((ap.limit_wrist(*args, m) - _v01_limit_wrist(ap, *args, m)).abs().max()), 1e-5)

    def test_running_norm_update_matches_the_early_return_form(self) -> None:
        torch.manual_seed(0)
        new, old = RunningNorm(37), RunningNorm(37)
        for _ in range(6):
            x = torch.randn(123, 37)
            new.update(x)
            mean, var = x.mean(0), x.var(0, unbiased=False)
            nd = torch.full_like(mean, 123.0)
            tot = old.count + nd
            delta = mean - old.mean
            if float(old.count) < old.max_count:  # the v0.1.0 early return
                old.mean.add_(delta * nd / tot)
                old.var.copy_((old.var * old.count + var * nd + delta**2 * old.count * nd / tot) / tot)
                old.count.copy_(old.count + 123)
        self.assertTrue(torch.equal(new.mean, old.mean) and torch.equal(new.var, old.var) and torch.equal(new.count, old.count))
        small = RunningNorm(37, max_count=250.0)
        for _ in range(4):
            small.update(torch.randn(123, 37))
        before = (small.mean.clone(), small.var.clone(), small.count.clone())
        small.update(torch.randn(123, 37))
        self.assertTrue(torch.equal(before[0], small.mean) and torch.equal(before[1], small.var) and torch.equal(before[2], small.count))


def _v01_limit_wrist(ap: ActionProcessor, a, a_prev, a_prev2, f, ep, motion):
    """``ActionProcessor.limit_wrist`` as of v0.1.0 (batched matmul and ``torch.linalg.solve``)."""
    v_max, a_max, w_max, al_max = ap.wrist_lim
    dt = motion.dt
    cs = motion.clip_start[motion.clip_id[f]]
    s = ap.residual_scale[:6]
    zero = torch.zeros_like(a[..., :6])
    r1 = torch.where((ep >= 1).unsqueeze(-1), a_prev[..., :6], zero)
    r2 = torch.where((ep >= 2).unsqueeze(-1), a_prev2[..., :6], zero)
    q0 = motion.q[f][..., :6]

    def ref_at(k):
        q = motion.q[torch.maximum(k, cs)][..., :6]
        return torch.where((k >= cs).unsqueeze(-1), q, q - ((cs - k) * dt).unsqueeze(-1) * motion.qd[cs][..., :6])

    q1 = ref_at(f - 1)
    t1 = q1 + s * r1
    t2 = ref_at(f - 2) + s * r2
    v_ff, v_prev = q0 - q1, t1 - t2
    e = q0 + s * a[..., :6] - t1 - v_ff

    def _step(vff, err, vp, vm, am):
        d = am * dt * dt
        n = _soft_norm(err)
        v = vff + err * (2.0 / ((0.25 + 2.0 * n / d).sqrt() + 0.5)).clamp(max=1.0)
        v = v * (vm * dt / _soft_norm(v)).clamp(max=1.0)
        dv = v - vp
        return vp + dv * (d / _soft_norm(dv)).clamp(max=1.0)

    vt = _step(v_ff[..., :3], e[..., :3], v_prev[..., :3], v_max, a_max)
    J1 = wrist_rot_axes(t1[..., 3], t1[..., 4])
    J2 = wrist_rot_axes(t2[..., 3], t2[..., 4])

    def _mv(J, x):
        return (J @ x.unsqueeze(-1)).squeeze(-1)

    w = _step(_mv(J1, v_ff[..., 3:]), _mv(J1, e[..., 3:]), _mv(J2, v_prev[..., 3:]), w_max, al_max)
    er = v_ff[..., 3:] + e[..., 3:]
    Jt = J1.transpose(-1, -2)
    A = Jt @ J1 + 1e-4 * torch.eye(3)
    for _ in range(3):
        er = er + torch.linalg.solve(A, _mv(Jt, w - _mv(J1, er)))
    aw = ((t1 + torch.cat((vt, er), -1) - q0) / s).clamp(-1.0, 1.0)
    return torch.cat((aw, a[..., 6:]), -1)


if __name__ == "__main__":
    unittest.main()
