"""Standalone verification of HandSpec, HandKinematics vs MuJoCo, mirror symmetry, SimState & Config."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import mujoco
import numpy as np
import torch

from dexify.config import load_config
from dexify.core.kinematics import HandKinematics
from dexify.core.nn import RunningNorm, frozen_view, mlp
from dexify.core.rotations import mm3, mv3, so3_exp, so3_log
from dexify.core.state import SimState
from dexify.robots import load_hand_spec

from tests._synthetic import _write_synthetic_hand_xml


class TestConfigAndCore(unittest.TestCase):
    def test_config_roundtrip_and_overrides(self) -> None:
        for cfg_path in (
            "configs/train/dexify_v1_xhand.yaml",
            "configs/train/dexify_v1_sharpa.yaml",
            "configs/train/dexify_v1_inspire.yaml",
        ):
            cfg = load_config(cfg_path, overrides=["algo.lr=1e-4", "sim.num_envs=512"])
            self.assertAlmostEqual(cfg.algo.lr, 1e-4)
            self.assertEqual(cfg.sim.num_envs, 512)
            with tempfile.TemporaryDirectory() as td:
                p = Path(td) / "cfg.yaml"
                cfg.save_yaml(p)
                cfg2 = load_config(p)
                self.assertEqual(cfg.to_dict(), cfg2.to_dict())

    def test_sim_state_roundtrip(self) -> None:
        torch.manual_seed(0)
        B, H, J, K = 8, 2, 18, 2
        R = so3_exp(torch.randn(B, K, 3) * 0.5)
        st = SimState(
            q=torch.randn(B, H, J),
            qd=torch.randn(B, H, J),
            obj_pos=torch.randn(B, K, 3),
            obj_rot=R,
            obj_vel=torch.randn(B, K, 3),
            obj_angvel=torch.randn(B, K, 3),
            artic_q=torch.randn(B, K, 1),
            artic_qd=torch.randn(B, K, 1),
        )
        flat = st.flatten()
        st2 = SimState.unflatten(flat, H, J, K, num_artic=1)
        self.assertLess((st.q - st2.q).abs().max().item(), 1e-6)
        self.assertLess((st.obj_rot - st2.obj_rot).abs().max().item(), 1e-5)
        self.assertLess((st.artic_q - st2.artic_q).abs().max().item(), 1e-6)

    def test_rotations_and_frozen_view(self) -> None:
        torch.manual_seed(1)
        w = torch.randn(32, 3) * 0.8
        R = so3_exp(w)
        w2 = so3_log(R)
        self.assertLess((w - w2).abs().max().item(), 1e-5)
        A = so3_exp(torch.randn(16, 3))
        B = so3_exp(torch.randn(16, 3))
        v = torch.randn(16, 3)
        self.assertLess((mm3(A, B) - (A @ B)).abs().max().item(), 1e-6)
        self.assertLess((mv3(A, v) - (A @ v.unsqueeze(-1)).squeeze(-1)).abs().max().item(), 1e-6)

        net = mlp(8, [16], 4)
        norm = RunningNorm(8)
        mod = torch.nn.Sequential(norm, net)
        fv = frozen_view(mod)
        for p in fv.parameters():
            self.assertFalse(p.requires_grad)
        norm.update(torch.randn(64, 8) + 3.0)
        self.assertTrue(torch.equal(fv[0].mean, norm.mean))

        # Attached dexify objects (e.g. DexMDP / MotionDataset / HandSpec) must be shared, not deep-copied
        class _DexHolder(torch.nn.Module):
            def __init__(self, spec):
                super().__init__()
                self.spec = spec
                self.lin = torch.nn.Linear(4, 4)

        spec = load_hand_spec("configs/hands/xhand.yaml")
        holder = _DexHolder(spec)
        h_fv = frozen_view(holder)
        self.assertIs(h_fv.spec, holder.spec)

    def test_dual_sim_backend_registration(self) -> None:
        from dexify.sim import get_sim_backend

        il = get_sim_backend("isaaclab")
        ul = get_sim_backend("unilab")
        self.assertEqual(il.__name__, "MJWarpBackend")
        self.assertEqual(ul.__name__, "UniLabMJWarpBackend")
        self.assertIs(get_sim_backend("mjwarp"), il)
        self.assertIs(get_sim_backend("unilab_mjwarp"), ul)


class TestHandSpecsAndKinematics(unittest.TestCase):
    def test_all_builtin_hand_specs_load(self) -> None:
        expected_joints = {"xhand": 18, "sharpa": 28, "inspire": 18}
        for name, nj in expected_joints.items():
            spec = load_hand_spec(name)
            self.assertEqual(spec.name, name)
            self.assertEqual(spec.num_joints, nj)
            self.assertEqual(len(spec.tip_sites("right")), 5)
            self.assertEqual(len(spec.tip_sites("left")), 5)

    def test_kinematics_gradient(self) -> None:
        """The hand kinematics differentiate to its forward values (central differences)."""
        torch.manual_seed(3)
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td) / "data"
            spec = load_hand_spec("xhand")
            _write_synthetic_hand_xml(spec, "right", spec.xml_path("right", data_dir))
            kin = HandKinematics(spec, side="right", device="cpu", data_dir=data_dir)
            q = torch.rand(8, spec.num_joints) * (kin.q_hi - kin.q_lo) + kin.q_lo
            qd = torch.randn(8, spec.num_joints) * 0.5
            weights = [torch.randn(8, 18, 3), torch.randn(8, 18, 3, 3), torch.randn(8, 5, 3), torch.randn(8, 3)]

            def loss(qq: torch.Tensor) -> torch.Tensor:
                kc = kin.compute_cache(qq, qd)
                return (kc.body_p * weights[0]).sum() + (kc.body_R * weights[1]).sum() + (kc.tip_p * weights[2]).sum() + (kc.wrist_v * weights[3]).sum()

            qq = q.clone().requires_grad_(True)
            (grad,) = torch.autograd.grad(loss(qq), qq)
            direction = torch.randn_like(q)
            analytic = (grad * direction).sum().item()
            eps = 1e-3
            numeric = (loss(q + eps * direction) - loss(q - eps * direction)).item() / (2 * eps)
            self.assertLess(abs(analytic - numeric) / max(1.0, abs(numeric)), 2e-3, f"{analytic} vs {numeric}")

    def _check_against_mujoco(self, hand_name: str, side: str, data_dir: Path) -> None:
        spec = load_hand_spec(hand_name)
        xml = spec.xml_path(side, data_dir)
        kin = HandKinematics(spec, side=side, device="cpu", data_dir=data_dir)
        m = mujoco.MjModel.from_xml_path(str(xml))
        d = mujoco.MjData(m)
        names = spec.joint_names(side)
        qpos_adr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in names]
        dof_adr = [m.jnt_dofadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)] for n in names]
        body_ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in kin.body_names]
        palm_sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, spec.palm_site(side))
        tip_sids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, s) for s in spec.tip_sites(side)]

        rng = np.random.default_rng(42)
        N = 16
        lo = kin.q_lo.numpy()
        hi = kin.q_hi.numpy()
        q_np = rng.uniform(lo, hi, size=(N, spec.num_joints)).astype(np.float32)
        qd_np = rng.uniform(-1.0, 1.0, size=(N, spec.num_joints)).astype(np.float32)

        q_t = torch.from_numpy(q_np)
        qd_t = torch.from_numpy(qd_np)
        body_p, body_R, palm_p, tip_p = kin.forward(q_t)
        wp, wR, wv, ww, palm_p2, tip_p2, _ = kin.full(q_t, qd_t, all_vel=True)
        cache = kin.compute_cache(q_t, qd_t)

        self.assertLess((palm_p - palm_p2).abs().max().item(), 1e-6)
        self.assertLess((tip_p - tip_p2).abs().max().item(), 1e-6)
        self.assertLess((cache.body_p - body_p).abs().max().item(), 1e-6)
        self.assertLess((cache.wrist_v - wv).abs().max().item(), 1e-6)

        max_pos_err = 0.0
        max_rot_err = 0.0
        max_vel_err = 0.0
        for i in range(N):
            d.qpos[:] = 0.0
            d.qvel[:] = 0.0
            for j, qa in enumerate(qpos_adr):
                d.qpos[qa] = q_np[i, j]
            for j, da in enumerate(dof_adr):
                d.qvel[da] = qd_np[i, j]
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            mujoco.mj_comVel(m, d)

            mj_bp = np.stack([d.xpos[b] for b in body_ids])
            mj_bR = np.stack([d.xmat[b].reshape(3, 3) for b in body_ids])
            mj_palm_p = d.site_xpos[palm_sid]
            mj_palm_R = d.site_xmat[palm_sid].reshape(3, 3)
            mj_tips = np.stack([d.site_xpos[s] for s in tip_sids])

            vel6 = np.zeros(6)
            mujoco.mj_objectVelocity(m, d, mujoco.mjtObj.mjOBJ_SITE, palm_sid, vel6, 0)
            mj_ww, mj_wv = vel6[:3], vel6[3:]

            max_pos_err = max(
                max_pos_err,
                float(np.abs(body_p[i].numpy() - mj_bp).max()),
                float(np.abs(palm_p[i].numpy() - mj_palm_p).max()),
                float(np.abs(tip_p[i].numpy() - mj_tips).max()),
            )
            max_rot_err = max(
                max_rot_err,
                float(np.abs(body_R[i].numpy() - mj_bR).max()),
                float(np.abs(wR[i].numpy() - mj_palm_R).max()),
            )
            max_vel_err = max(
                max_vel_err,
                float(np.abs(wv[i].numpy() - mj_wv).max()),
                float(np.abs(ww[i].numpy() - mj_ww).max()),
            )

        self.assertLess(max_pos_err, 5e-6, f"{hand_name}/{side} pos err {max_pos_err}")
        self.assertLess(max_rot_err, 5e-6, f"{hand_name}/{side} rot err {max_rot_err}")
        self.assertLess(max_vel_err, 1e-5, f"{hand_name}/{side} vel err {max_vel_err}")

    def test_synthetic_fk_and_mirror_symmetry_all_hands(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            data_dir = Path(td) / "data"
            for hand_name in ("xhand", "sharpa", "inspire"):
                spec = load_hand_spec(hand_name)
                for side in ("right", "left"):
                    _write_synthetic_hand_xml(spec, side, spec.xml_path(side, data_dir))
                    self._check_against_mujoco(hand_name, side, data_dir)

                kr = HandKinematics(spec, side="right", device="cpu", data_dir=data_dir)
                kl = HandKinematics(spec, side="left", device="cpu", data_dir=data_dir)
                sign = torch.ones(spec.num_joints)
                for j in spec.mirror_q_flip:
                    sign[j] = -1.0
                torch.manual_seed(7)
                q = kr.q_lo + (kr.q_hi - kr.q_lo) * torch.rand(16, spec.num_joints)
                bp_r, _, pp_r, tp_r = kr.forward(q)
                bp_l, _, pp_l, tp_l = kl.forward(q * sign)
                mvec = torch.tensor([1.0, -1.0, 1.0])
                self.assertLess((bp_l - bp_r * mvec).abs().max().item(), 5e-6, f"{hand_name} body mirror")
                self.assertLess((pp_l - pp_r * mvec).abs().max().item(), 5e-6, f"{hand_name} palm mirror")
                self.assertLess((tp_l - tp_r * mvec).abs().max().item(), 5e-6, f"{hand_name} tip mirror")


if __name__ == "__main__":
    unittest.main()
