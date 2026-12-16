"""Unified DexMDP supporting 1 or 2 hands, left-hand virtual mirroring, and custom reward hooks."""

from __future__ import annotations

from typing import Any

import torch

from ..config import ObsConfig, RewardConfig, WristConfig
from ..core.kinematics import HandKinematics
from ..core.rotations import mat_to_6d, mat_to_quat, mm3, mv3
from ..data.mirror import MirroredHandView, mirror_angvel, mirror_pos, mirror_q_sign, mirror_rot
from ..data.motion import PCD_POINTS, MotionDataset
from ..data.sdf_cache import query_object_sdf
from ..robots.spec import HandSpec
from .actions import ActionProcessor
from .features import (
    PROBE_N,
    PROBE_SPACING,
    SCENE_FAR,
    SCENE_NEAR,
    SHAPE_LINKS,
    action_jerk,
    assist_features,
    const,
    disk_features,
    invariant_features,
    normalize_xi,
    obs_noise_vector,
    rotation_error,
    scene_sdf,
)
from .rewards import RewardTerm

SHAPE2_DIM = 2 * PCD_POINTS * 3 + SHAPE_LINKS * 4


class SingleHandViewMDP:
    """Single-hand analytic MDP operating on a HandMotionView or MirroredHandView."""

    def __init__(
        self,
        hand: HandSpec,
        kin: HandKinematics,
        motion,
        obs_cfg: ObsConfig,
        reward_cfg: RewardConfig,
        wrist_cfg: WristConfig,
    ) -> None:
        self.hand = hand
        self.kin = kin
        self.motion = motion
        self.obs_cfg = obs_cfg
        self.rcfg = reward_cfg
        dev = kin.q_lo.device
        self.default_q = torch.tensor(hand.default_joint_pos, dtype=torch.float32, device=dev)
        self.actions = ActionProcessor(
            hand,
            kin.q_lo,
            kin.q_hi,
            wrist_limit=wrist_cfg.limit,
            wrist_rot_scale=wrist_cfg.rot_scale,
        )
        self.q_lo, self.q_hi, self.q_range = kin.q_lo, kin.q_hi, kin.q_hi - kin.q_lo
        self.obs_noise = obs_noise_vector(hand, dev)
        self.obs_dim = self.obs_noise.shape[0]
        self.phal_bodies = list(hand.phal_bodies)
        self.distal_bodies = list(hand.distal_bodies)
        # index tensors for the hot path: a Python list would upload at every lookup
        self._phal_idx = torch.tensor(self.phal_bodies, dtype=torch.long, device=dev)
        self._distal_idx = torch.tensor(self.distal_bodies, dtype=torch.long, device=dev)
        self._site_idx = torch.tensor([hand.palm_body] + self.distal_bodies, dtype=torch.long, device=dev)
        self.site_bodies = [hand.palm_body] + self.distal_bodies
        self.phal_points = len(self.phal_bodies) + len(self.distal_bodies)
        self.shape_dim = SHAPE2_DIM + self.phal_points * 4 + SHAPE_LINKS * PROBE_N
        g = torch.tensor([-1.0, 0.0, 1.0], device=dev) * PROBE_SPACING
        self.probe_offs = torch.stack(torch.meshgrid(g, g, g, indexing="ij"), -1).reshape(PROBE_N, 3)

        # Reference wrist & tips (default MANO; optional robot FK)
        if obs_cfg.wrist_target == "robot":
            with torch.no_grad():
                ps, Rs = [], []
                for i in range(0, motion.total_frames, 65536):
                    p_, R_, _, _ = kin.wrist_pose_vel(motion.q[i : i + 65536], motion.qd[i : i + 65536])
                    ps.append(p_)
                    Rs.append(R_)
                self.ref_wrist_p, self.ref_wrist_R = torch.cat(ps), torch.cat(Rs)
        else:
            self.ref_wrist_p, self.ref_wrist_R = motion.mano_wrist_p, motion.mano_wrist_R

        if obs_cfg.tip_target == "robot":
            with torch.no_grad():
                ps, ds = [], []
                for i in range(0, motion.total_frames, 65536):
                    f_ = torch.arange(i, min(i + 65536, motion.total_frames), device=dev)
                    _, _, _, tp = kin.forward(motion.q[f_])
                    ps.append(tp)
                    ds.append(self.object_sdf(tp, motion.obj_p[f_], motion.obj_R[f_], f_).clamp(min=0.0))
                self.ref_tip_p, self.ref_tip_dist = torch.cat(ps), torch.cat(ds)
        else:
            self.ref_tip_p, self.ref_tip_dist = motion.mano_tip_p, motion.mano_tip_dist

    def kin_cache(self, S) -> dict[str, torch.Tensor]:
        c = self.kin.compute_cache(S[0], S[1])
        return {
            "wp": c.wrist_p,
            "wR": c.wrist_R,
            "wv": c.wrist_v,
            "ww": c.wrist_w,
            "palm": c.palm_p,
            "tips": c.tip_p,
            "body_p": c.body_p,
            "body_R": c.body_R,
        }

    def object_sdf(self, pts, obj_p, obj_R, f, channels: int = 1) -> torch.Tensor:
        m = self.motion
        return query_object_sdf(
            pts,
            obj_p,
            obj_R,
            m.frame_slot[f],
            m.obj_sdf_flat,
            m.sdf_lo,
            m.sdf_dim,
            m.sdf_off,
            m.sdf_coff,
            channels=channels,
            mirror_obj=bool(getattr(m, "mirror_obj", False)),
        )

    def link_sdf(self, S, f, kc: dict) -> torch.Tensor:
        links = torch.cat((kc["palm"].unsqueeze(-2), kc["tips"]), -2)
        return self.object_sdf(links, S[2], S[3], f, channels=4)

    def _finger_points(self, q: torch.Tensor, kc: dict | None = None):
        if kc is not None and "body_p" in kc and "body_R" in kc:
            body_p, body_R, palm_p, tip_p = kc["body_p"], kc["body_R"], kc["palm"], kc["tips"]
        else:
            body_p, body_R, palm_p, tip_p = self.kin.forward(q)
        pts = torch.cat((body_p[..., self._phal_idx, :], 0.5 * (body_p[..., self._distal_idx, :] + tip_p)), -2)
        return pts, body_R, torch.cat((palm_p.unsqueeze(-2), tip_p), -2)

    def contact_geom(self, S, f, kc: dict | None = None, sg: torch.Tensor | None = None) -> torch.Tensor:
        kc = kc if kc is not None else self.kin_cache(S)
        sg = sg if sg is not None else self.link_sdf(S, f, kc)
        normal = mv3((mm3(kc["wR"].transpose(-1, -2), S[3])).unsqueeze(-3), sg[..., 1:])
        return torch.cat((sg[..., 0].clamp(-0.05, 0.10), normal.flatten(-2)), -1)

    def contact_geom_links(self, S, f, kc: dict | None = None) -> torch.Tensor:
        pts, _, _ = self._finger_points(S[0], kc)
        sg = self.object_sdf(pts, S[2], S[3], f, channels=4)
        wR = kc["wR"] if kc is not None else self.kin.wrist_pose_vel(S[0], S[1])[1]
        normal = mv3((mm3(wR.transpose(-1, -2), S[3])).unsqueeze(-3), sg[..., 1:])
        return torch.cat((sg[..., 0].clamp(-0.05, 0.10), normal.flatten(-2)), -1)

    def scene_object(self, S, f, wR: torch.Tensor) -> torch.Tensor:
        m = self.motion
        pts = mv3(S[3].unsqueeze(-3), m.obj_shape_pts[m.frame_slot[f]]) + S[2].unsqueeze(-2)
        sg = scene_sdf(pts, m.support_disks[m.clip_id[f]])
        nrm = mv3(wR.transpose(-1, -2).unsqueeze(-3), sg[..., 1:])
        return torch.cat((sg[..., 0].clamp(-SCENE_NEAR, SCENE_FAR), nrm.flatten(-2)), -1)

    def scene_hand(self, S, f, kc: dict) -> torch.Tensor:
        links = torch.cat((kc["palm"].unsqueeze(-2), kc["tips"]), -2)
        return scene_sdf(links, self.motion.support_disks[self.motion.clip_id[f]])[..., 0].clamp(-SCENE_NEAR, SCENE_FAR)

    def _next_ref_points(self, f: torch.Tensor) -> torch.Tensor:
        m = self.motion
        kp = m.obj_shape_pts_full[m.frame_slot[f]]
        f1 = torch.minimum(f + 1, m.clip_end[m.clip_id[f]] - 1)
        return mv3(m.obj_R[f1].unsqueeze(-3), kp) + m.obj_p[f1].unsqueeze(-2)

    def shape_input(self, S, f, kc: dict | None = None, sg: torch.Tensor | None = None) -> torch.Tensor:
        q, qd, obj_p, obj_R, _, _ = S
        m = self.motion
        wp, wR = (kc["wp"], kc["wR"]) if kc is not None else self.kin.wrist_pose_vel(q, qd)[:2]
        Rt = wR.transpose(-1, -2)
        kp = m.obj_shape_pts_full[m.frame_slot[f]]
        cur = mv3(obj_R.unsqueeze(-3), kp) + obj_p.unsqueeze(-2)
        nxt = self._next_ref_points(f)
        to_w = lambda x: mv3(Rt.unsqueeze(-3), x).flatten(-2)
        with torch.no_grad():
            if sg is None:
                if kc is not None:
                    palm_p, tip_p = kc["palm"], kc["tips"]
                else:
                    _, _, palm_p, tip_p = self.kin.forward(q.detach())
                links = torch.cat((palm_p.detach().unsqueeze(-2), tip_p.detach()), -2)
                sg = self.object_sdf(links, obj_p.detach(), obj_R.detach(), f, channels=4)
            sg = sg.detach()
            normal = mv3((mm3(Rt.detach(), obj_R.detach())).unsqueeze(-3), sg[..., 1:])
        return torch.cat((to_w(cur - wp.unsqueeze(-2)), to_w(nxt - cur), sg[..., 0], normal.flatten(-2)), -1)

    def pi_shape(self, S, f, kc: dict | None = None, sg: torch.Tensor | None = None) -> torch.Tensor:
        """PointNet policy shape input: shape_input + finger-link SDF/normals + 6x27 probe grid."""
        x = self.shape_input(S, f, kc, sg)
        with torch.no_grad():
            q, qd, obj_p, obj_R = S[0].detach(), S[1].detach(), S[2].detach(), S[3].detach()
            wR = (kc["wR"] if kc is not None else self.kin.wrist_pose_vel(q, qd)[1]).detach()
            kc_det = {k: v.detach() for k, v in kc.items()} if kc is not None else None
            pts, body_R, sites = self._finger_points(q, kc_det)
            sgp = self.object_sdf(pts, obj_p, obj_R, f, channels=4)
            nrm = mv3((mm3(wR.transpose(-1, -2), obj_R)).unsqueeze(-3), sgp[..., 1:])
            Rb = body_R[..., self._site_idx, :, :]
            grid = sites.unsqueeze(-2) + mv3(Rb.unsqueeze(-3), self.probe_offs)
            probes = self.object_sdf(grid.flatten(-3, -2), obj_p, obj_R, f, channels=1).clamp(-0.03, 0.05)
        return torch.cat((x, sgp[..., 0].clamp(-0.05, 0.10), nrm.flatten(-2), probes), -1)

    def obs(self, S, a_prev, xi, f, kc: dict | None = None) -> torch.Tensor:
        q, qd, obj_p, obj_R, obj_v, obj_w = S
        wrist_p, wrist_R, _, wrist_w = (
            (kc["wp"], kc["wR"], kc["wv"], kc["ww"]) if kc is not None else self.kin.wrist_pose_vel(q, qd)
        )
        nj = self.hand.num_joints
        dq0 = xi[..., 1 : 1 + nj]
        q_rel = q - self.default_q - dq0
        Rt = wrist_R.transpose(-1, -2)
        w_b = mv3(Rt, wrist_w)
        g_b = -wrist_R[..., 2, :] if self.obs_cfg.gravity_fix else -wrist_R[..., :, 2]
        rel_rot = mat_to_6d(mm3(Rt, self.motion.mano_wrist_R[f]))
        obj_p_w = mv3(Rt, obj_p - wrist_p)
        obj_q_w = mat_to_quat(mm3(Rt, obj_R))
        obj_quat_w = torch.cat([obj_q_w[..., 1:4], obj_q_w[..., 0:1]], dim=-1)  # xyzw
        obj_v_w = mv3(Rt, obj_v)
        obj_w_w = mv3(Rt, obj_w)
        return torch.cat([q_rel, qd, w_b, g_b, a_prev, rel_rot, obj_p_w, obj_quat_w, obj_v_w, obj_w_w], dim=-1)

    def goal(self, S, f, K: int, kc: dict | None = None) -> torch.Tensor:
        q, qd = S[0], S[1]
        wp, wR = (kc["wp"], kc["wR"]) if kc is not None else self.kin.wrist_pose_vel(q, qd)[:2]
        Rt = wR.transpose(-1, -2)
        m = self.motion
        last = m.clip_end[m.clip_id[f]] - 1
        fk = torch.minimum(f.unsqueeze(-1) + torch.arange(1, K + 1, device=f.device), last.unsqueeze(-1))
        pts_k = torch.cat((m.mano_wrist_p[fk].unsqueeze(-2), m.mano_tip_p[fk], m.obj_p[fk].unsqueeze(-2)), -2)
        rot_k = torch.stack((m.mano_wrist_R[fk], m.obj_R[fk]), -3)
        Rt_k = Rt.unsqueeze(-3).unsqueeze(-3)
        pts = mv3(Rt_k, pts_k - wp.unsqueeze(-2).unsqueeze(-2))
        rot = mat_to_6d(mm3(Rt_k, rot_k))
        qk = m.q[fk]
        obj_part = torch.cat((pts[..., 6, :], rot[..., 1, :]), -1)
        out = torch.cat((pts[..., 0, :], rot[..., 0, :], pts[..., 1:6, :].flatten(-2), obj_part, qk), -1)
        return out.flatten(-2)

    def obj_pcd_match(self, obj_p, obj_R, f, topk: int | None = None, squared: bool | None = None) -> torch.Tensor:
        c = self.rcfg
        kp = self.motion.obj_keypoints[self.motion.frame_slot[f]]
        disp = (self.motion.obj_p[f] - obj_p).unsqueeze(-2) + mv3((self.motion.obj_R[f] - obj_R).unsqueeze(-3), kp)
        e = disp.norm(dim=-1)
        k = c.pcd_topk if topk is None else topk
        if k > 0:
            e = e.topk(k, dim=-1).values
        if c.squared_err if squared is None else squared:
            return torch.exp(-(e**2).mean(dim=-1) / c.obj_pcd_sigma**2)
        return torch.exp(-c.obj_pcd_scale * e.mean(dim=-1))

    def tip_dist_bound(self, tip_p, obj_p, obj_R, f, tip_sdf: torch.Tensor | None = None) -> torch.Tensor:
        sdf = tip_sdf if tip_sdf is not None else self.object_sdf(tip_p, obj_p, obj_R, f)
        excess = (sdf - self.ref_tip_dist[f]).clamp(min=0.0)
        return torch.exp(-excess / self.rcfg.tip_dist_bound_sigma).mean(dim=-1)

    def reward(self, S, f, a, a_prev, terms: bool = False, kc: dict | None = None, sg: torch.Tensor | None = None):
        c = self.rcfg
        q, qd, obj_p, obj_R, obj_v, obj_w = S
        if kc is not None:
            wrist_p, wrist_R, tip_p = kc["wp"], kc["wR"], kc["tips"]
            wrist_v, wrist_w = kc["wv"], kc["ww"]
        else:
            wrist_p, wrist_R, wrist_v, wrist_w = self.kin.wrist_pose_vel(q, qd)
            _, _, _, tip_p = self.kin.forward(q)

        r_pcd = self.obj_pcd_match(obj_p, obj_R, f)
        r_tdb = self.tip_dist_bound(tip_p, obj_p, obj_R, f, None if sg is None else sg[..., 1:, 0])
        r_wrist_pos = torch.exp(-c.wrist_pos_scale * (wrist_p - self.ref_wrist_p[f]).norm(dim=-1))
        r_wrist_rot = torch.exp(-c.wrist_rot_scale * rotation_error(wrist_R, self.ref_wrist_R[f]))
        e_tip = (tip_p - self.ref_tip_p[f]).norm(dim=-1)
        r_tip = (torch.exp(-(e_tip**2) / c.tip_pos_sigma**2) if c.squared_err else torch.exp(-c.tip_pos_scale * e_tip)).mean(dim=-1)
        err = 0.5 * (self.actions.pd_target(a, self.motion.q[f]) - self.motion.q[f]) ** 2 / self.q_range
        r_bc = torch.exp(-c.joint_bc_scale * err).mean(dim=-1)
        r_vel = (
            torch.exp(-((obj_v - self.motion.obj_v[f]) ** 2).sum(-1) / c.obj_vel_sigma**2)
            + torch.exp(-((obj_w - self.motion.obj_w[f]) ** 2).sum(-1) / c.obj_angvel_sigma**2)
            if c.obj_vel
            else 0.0
        )
        r_rot = torch.exp(-c.obj_rot_scale * rotation_error(obj_R, self.motion.obj_R[f])) if c.obj_rot else 0.0
        r_wvel = (
            torch.exp(-((wrist_v - self.motion.mano_wrist_v[f]) ** 2).sum(-1) / c.wrist_vel_sigma**2)
            + torch.exp(-((wrist_w - self.motion.mano_wrist_w[f]) ** 2).sum(-1) / c.wrist_angvel_sigma**2)
            if c.wrist_vel
            else 0.0
        )
        r_action = (a**2).mean(dim=-1)
        r_rate = ((a - a_prev) ** 2).sum(dim=-1)
        r_wrate = ((a[..., :6] - a_prev[..., :6]) ** 2).sum(dim=-1) if c.wrist_rate else 0.0

        dt = self.motion.dt
        r = (
            c.obj_pcd * r_pcd
            + c.tip_dist_bound * r_tdb
            + c.wrist_pos * r_wrist_pos
            + c.wrist_rot * r_wrist_rot
            + c.tip_pos * r_tip
            + c.joint_bc * r_bc
            + c.action_l2 * r_action
            + c.action_rate * r_rate
            + c.obj_vel * r_vel
            + c.obj_rot * r_rot
            + c.wrist_rate * r_wrate
            + c.wrist_vel * r_wvel
        ) * dt
        if terms:
            return r, {
                "obj_pcd": r_pcd * dt,
                "tip_dist_bound": r_tdb * dt,
                "wrist_pos": r_wrist_pos * dt,
                "wrist_rot": r_wrist_rot * dt,
                "tip": r_tip * dt,
                "joint_bc": r_bc * dt,
                "action": r_action * dt,
                "action_rate": r_rate * dt,
                "wrist_rate": r_wrate * dt,
                "wrist_vel": r_wvel * dt,
                "obj_vel": r_vel * dt,
                "obj_rot": r_rot * dt,
            }
        return r

    def termination(self, S, f, episode_step: torch.Tensor | None = None) -> torch.Tensor:
        q, qd, obj_p, _, obj_v, obj_w = S
        _, _, wrist_v, wrist_w = self.kin.wrist_pose_vel(q, qd)
        c = self.rcfg
        obj_drop = obj_p[..., 2] < self.motion.obj_p[f][..., 2] - c.obj_drop_margin
        _, _, _, tip_p = self.kin.forward(q)
        tip_div = ((tip_p - self.motion.mano_tip_p[f]).norm(dim=-1) > c.tip_diverge_thresh).any(dim=-1)
        if episode_step is not None:
            tip_div = tip_div & (episode_step >= c.tip_grace_steps)
        vel_div = (
            (wrist_v.norm(dim=-1) > c.max_lin_vel)
            | (wrist_w.norm(dim=-1) > c.max_ang_vel)
            | (obj_v.norm(dim=-1) > c.max_lin_vel)
            | (obj_w.norm(dim=-1) > c.max_ang_vel)
            | (qd.abs() > c.max_joint_vel).any(dim=-1)
        )
        return obj_drop | tip_div | vel_div

    def soft_termination(self, S, f, temp: float = 0.02, pcd_on: torch.Tensor | None = None, kc: dict | None = None):
        q, _, obj_p, obj_R, _, _ = S
        c = self.rcfg
        p_drop = torch.sigmoid((self.motion.obj_p[f][..., 2] - obj_p[..., 2] - c.obj_drop_margin) / temp)
        tip_p = kc["tips"] if kc is not None else self.kin.forward(q)[3]
        tip_err = torch.norm(tip_p - self.motion.mano_tip_p[f], dim=-1).max(dim=-1)[0]
        p_tip = torch.sigmoid((tip_err - c.tip_diverge_thresh) / temp)
        p_pcd = torch.sigmoid((c.pcd_early_reset - self.obj_pcd_match(obj_p, obj_R, f, topk=0, squared=False)) / c.soft_pcd_temp)
        if pcd_on is not None:
            p_pcd = p_pcd * pcd_on.float()
        return 1.0 - (1.0 - p_drop) * (1.0 - p_tip) * (1.0 - p_pcd)

    def critic_features(self, S, f, xi_n, kc: dict | None = None, sg: torch.Tensor | None = None, scene_mode: str = "disk"):
        kc = kc if kc is not None else self.kin_cache(S)
        wR = kc["wR"]
        _, _, obj_p, obj_R, _, _ = S
        inv = invariant_features(S, self.kin, self.hand, kc, self.obs_cfg.inv_heading)
        Rt = wR.transpose(-1, -2)
        e_obj_p = mv3(Rt, self.motion.obj_p[f] - obj_p)
        e_obj_R = mat_to_6d(mm3(mm3(Rt, self.motion.obj_R[f]), obj_R.transpose(-1, -2)))
        e_tip = mv3(Rt.unsqueeze(-3), self.motion.mano_tip_p[f] - kc["tips"]).flatten(-2)
        if scene_mode == "sdfd":
            so = self.scene_object(S, f, wR)
            scene = torch.cat((self.scene_hand(S, f, kc), so[..., : so.shape[-1] // 4]), -1)
        else:
            scene = disk_features(S, f, self.motion, self.kin, kc)
        return torch.cat([inv, e_obj_p, e_obj_R, e_tip, xi_n, scene, self.shape_input(S, f, kc, sg)], dim=-1)


class DexMDP:
    """Unified 1-hand or 2-hand analytic MDP with optional virtual-right mirroring and custom reward hooks."""

    def __init__(
        self,
        hand: HandSpec,
        kins: list[HandKinematics],
        motion: MotionDataset,
        obs_cfg: ObsConfig,
        reward_cfg: RewardConfig,
        wrist_cfg: WristConfig,
        wm_geom: bool = True,
        wm_links: bool = True,
        wm_scene: str = "sdfd",
        wm_no_assist: bool = True,
        critic_trim: bool = True,
        critic_scene: str = "disk",
        extra_rewards: list[RewardTerm] | None = None,
    ) -> None:
        self.hand = hand
        self.kins = kins
        self.kin = kins[0]
        self.motion = motion
        self.obs_cfg = obs_cfg
        self.rcfg = reward_cfg
        self.H = len(kins)
        self.nj_hand = hand.num_joints
        self.nj = self.nj_hand * self.H
        self.active = motion.frame_active
        self.wm_geom = wm_geom
        self.wm_links = wm_links
        self.wm_scene = wm_scene
        self.wm_no_assist = wm_no_assist
        self.critic_trim = critic_trim
        self.critic_scene = critic_scene
        self.extra_rewards = list(extra_rewards or [])

        self.hands = [
            SingleHandViewMDP(hand, k, motion.hand_view(h), obs_cfg, reward_cfg, wrist_cfg)
            for h, k in enumerate(kins)
        ]
        dev = self.hands[0].q_lo.device
        self.default_q = torch.cat([m.default_q for m in self.hands])
        self.q_lo = torch.cat([m.q_lo for m in self.hands])
        self.q_hi = torch.cat([m.q_hi for m in self.hands])
        self.q_range = torch.cat([m.q_range for m in self.hands])

        self.hand_flag = bool(obs_cfg.hand_flag and self.H > 1)
        self.obs_noise = torch.cat([m.obs_noise for m in self.hands] + ([torch.zeros(self.H, device=dev)] if self.hand_flag else []))
        self.obs_dim = self.obs_noise.shape[0]
        self.hand_shape_dim = self.hands[0].shape_dim
        self.shape_dim = sum(m.shape_dim for m in self.hands)

        self.hand_m: SingleHandViewMDP | None = None
        self.mirror_sign: torch.Tensor | None = None
        self._mirror_body_exact = False
        if obs_cfg.mirror and self.H == 2:
            self.hand_m = SingleHandViewMDP(
                hand,
                kins[0],
                MirroredHandView(self.hands[1].motion, hand),
                obs_cfg,
                reward_cfg,
                wrist_cfg,
            )
            self.mirror_sign = mirror_q_sign(hand, dev)
            with torch.no_grad():
                q_probe = torch.linspace(-0.2, 0.2, hand.num_joints, device=dev).unsqueeze(0)
                pr, Rr, _, _ = kins[0].forward(q_probe * self.mirror_sign)
                pl, Rl, _, _ = kins[1].forward(q_probe)
                self._mirror_body_exact = bool(
                    (pr - mirror_pos(pl)).abs().max().item() < 1e-4 and (Rr - mirror_rot(Rl)).abs().max().item() < 1e-4
                )

    def _S_h(self, S, h: int):
        q, qd, *rest = S
        j = self.nj_hand
        return (q[..., j * h : j * (h + 1)], qd[..., j * h : j * (h + 1)], *rest)

    def _a_h(self, a: torch.Tensor, h: int) -> torch.Tensor:
        j = self.nj_hand
        return a[..., j * h : j * (h + 1)]

    def _a_real(self, a: torch.Tensor, h: int) -> torch.Tensor:
        ah = self._a_h(a, h)
        if self.hand_m is not None and h == 1:
            assert self.mirror_sign is not None
            return ah * self.mirror_sign
        return ah

    def _mirror_S(self, S_h):
        assert self.mirror_sign is not None
        q, qd, p, R, v, w = S_h
        return q * self.mirror_sign, qd * self.mirror_sign, mirror_pos(p), mirror_rot(R), mirror_pos(v), mirror_angvel(w)

    def _pi_view(self, S, h: int, kc=None, sg=None):
        kc_h = None if kc is None else kc["hands"][h]
        sg_h = None if sg is None else sg[h]
        if self.hand_m is not None and h == 1:
            kc_v = sg_v = None
            if self.obs_cfg.mirror_kc and kc_h is not None:
                kc_v = {
                    "wp": mirror_pos(kc_h["wp"]),
                    "wR": mirror_rot(kc_h["wR"]),
                    "wv": mirror_pos(kc_h["wv"]),
                    "ww": mirror_angvel(kc_h["ww"]),
                    "palm": mirror_pos(kc_h["palm"]),
                    "tips": mirror_pos(kc_h["tips"]),
                }
                if self._mirror_body_exact and "body_p" in kc_h and "body_R" in kc_h:
                    kc_v["body_p"] = mirror_pos(kc_h["body_p"])
                    kc_v["body_R"] = mirror_rot(kc_h["body_R"])
                if sg_h is not None:
                    sg_v = torch.cat((sg_h[..., :1], sg_h[..., 1:4] * const((1.0, -1.0, 1.0), sg_h), sg_h[..., 4:]), -1)
            return self.hand_m, self._mirror_S(self._S_h(S, h)), kc_v, sg_v
        return self.hands[h], self._S_h(S, h), kc_h, sg_h

    def _mask_critic(self, x: torch.Tensor, f: torch.Tensor, h: int) -> torch.Tensor:
        if not self.obs_cfg.idle_mask_critic or self.active is None:
            return x
        return x * self.active[f][..., h : h + 1].to(x.dtype)

    def _hand_flags(self, f: torch.Tensor) -> torch.Tensor:
        if self.active is None:
            return torch.ones(*f.shape, self.H, device=f.device)
        return self.active[f].float()

    def kin_cache(self, S) -> dict[str, Any]:
        kcs = [m.kin_cache(self._S_h(S, h)) for h, m in enumerate(self.hands)]
        out: dict[str, Any] = dict(kcs[0])
        out["hands"] = kcs
        return out

    def link_sdf(self, S, f, kc: dict) -> list[torch.Tensor]:
        return [m.link_sdf(self._S_h(S, h), f, kc["hands"][h]) for h, m in enumerate(self.hands)]

    def pd_target(self, a: torch.Tensor, f: torch.Tensor) -> torch.Tensor:
        out = []
        for h, m in enumerate(self.hands):
            if h == 1 and self.hand_m is not None:
                assert self.mirror_sign is not None
                out.append(self.hand_m.actions.pd_target(self._a_h(a, 1), self.hand_m.motion.q[f]) * self.mirror_sign)
            else:
                out.append(m.actions.pd_target(self._a_h(a, h), m.motion.q[f]))
        if self.active is not None:
            act = self.active[f]
            out = [torch.where(act[..., h : h + 1], t, m.motion.q[f]) for h, (t, m) in enumerate(zip(out, self.hands))]
        return torch.cat(out, -1)

    def wrist_limit(self, a, a_prev, a_prev2, f, ep) -> torch.Tensor:
        if self.hands[0].actions.wrist_lim is None:
            return a
        out = []
        for h, m in enumerate(self.hands):
            view = self.hand_m if (h == 1 and self.hand_m is not None) else m
            out.append(view.actions.limit_wrist(self._a_h(a, h), self._a_h(a_prev, h), self._a_h(a_prev2, h), f, ep, view.motion))
        return torch.cat(out, -1)

    def ref_action(self, f: torch.Tensor) -> torch.Tensor:
        out = []
        for h, m in enumerate(self.hands):
            view = self.hand_m if (h == 1 and self.hand_m is not None) else m
            out.append(view.actions.ref_action(view.motion.q[f]))
        return torch.cat(out, -1)

    def obs(self, S, a_prev, xi, f, kc=None) -> torch.Tensor:
        parts = []
        for h in range(self.H):
            m, S_h, kc_h, _ = self._pi_view(S, h, kc)
            parts.append(m.obs(S_h, self._a_h(a_prev, h), xi, f, kc_h))
        o = torch.cat(parts, -1)
        return torch.cat((o, self._hand_flags(f)), -1) if self.hand_flag else o

    def add_noise(self, o: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
        if scale == 0.0:
            return o
        return o + (2.0 * torch.rand_like(o) - 1.0) * (self.obs_noise * scale)

    def goal(self, S, f, K: int, kc=None) -> torch.Tensor:
        parts = []
        for h in range(self.H):
            m, S_h, kc_h, _ = self._pi_view(S, h, kc)
            parts.append(m.goal(S_h, f, K, kc_h))
        return torch.cat(parts, -1)

    def pi_shape(self, S, f, kc=None, sg=None) -> torch.Tensor:
        parts = []
        for h in range(self.H):
            m, S_h, kc_h, sg_h = self._pi_view(S, h, kc, sg)
            parts.append(m.pi_shape(S_h, f, kc_h, sg_h))
        return torch.cat(parts, -1)

    def critic_features(self, S, f, xi_n, kc=None, sg=None) -> torch.Tensor:
        out = []
        for h, m in enumerate(self.hands):
            kc_h = None if kc is None else kc["hands"][h]
            sg_h = None if sg is None else sg[h]
            x = m.critic_features(self._S_h(S, h), f, xi_n, kc_h, sg_h, scene_mode=self.critic_scene)
            if h > 0 and self.critic_trim:
                o = x.shape[-1] - SHAPE2_DIM
                x = torch.cat((x[..., :o], x[..., o + 2 * PCD_POINTS * 3 :]), -1)
            out.append(self._mask_critic(x, f, h))
        if self.hand_flag:
            out.append(self._hand_flags(f))
        return torch.cat(out, -1)

    def wm_inputs(self, S, a, f, xi, kc=None, sg=None) -> torch.Tensor:
        kc = kc if kc is not None else self.kin_cache(S)
        u = self.pd_target(a, f) - S[0]
        sdf_scene = self.wm_scene in ("sdf", "both", "sdfd")
        x = []
        for h, m in enumerate(self.hands):
            S_h = self._S_h(S, h)
            kc_h = kc["hands"][h]
            x.append(invariant_features(S_h, m.kin, self.hand, kc_h, self.obs_cfg.inv_heading))
            x.append(self._a_h(u, h))
            if self.wm_scene not in ("sdf", "sdfd"):
                x.append(disk_features(S_h, f, m.motion, m.kin, kc_h))
            if sdf_scene:
                x.append(m.scene_hand(S_h, f, kc_h))
            if self.wm_geom:
                x.append(m.contact_geom(S_h, f, kc_h, None if sg is None else sg[h]))
            if self.wm_links:
                x.append(m.contact_geom_links(S_h, f, kc_h))
        if sdf_scene:
            so = self.hands[0].scene_object(self._S_h(S, 0), f, kc["hands"][0]["wR"])
            x.append(so[..., : so.shape[-1] // 4] if self.wm_scene == "sdfd" else so)
        if not self.wm_no_assist:
            x.append(assist_features(self._S_h(S, 0), f, self.motion, self.kin, kc["hands"][0]))
        x.append(normalize_xi(xi, self.hand))
        return torch.cat(x, -1)

    def reward(self, S, f, a, a_prev, a_prev2=None, ep_step=None, terms: bool = False, kc=None, sg=None):
        outs = [
            m.reward(
                self._S_h(S, h),
                f,
                self._a_real(a, h),
                self._a_real(a_prev, h),
                terms=terms,
                kc=None if kc is None else kc["hands"][h],
                sg=None if sg is None else sg[h],
            )
            for h, m in enumerate(self.hands)
        ]
        if self.active is None:
            r = sum(o[0] if terms else o for o in outs) / self.H
            td = {k: sum(o[1][k] for o in outs) / self.H for k in outs[0][1]} if terms else None
        else:
            w = self.active[f].float()
            w = w / w.sum(-1, keepdim=True)
            r = sum(w[..., h] * (o[0] if terms else o) for h, o in enumerate(outs))
            td = (
                {k: sum(w[..., h] * o[1][k] for h, o in enumerate(outs)) for k in outs[0][1]}
                if terms
                else None
            )

        if self.rcfg.action_jerk and a_prev2 is not None:
            jk = action_jerk(a, a_prev, a_prev2, self.H, None if self.active is None else self.active[f])
            if ep_step is not None:
                jk = torch.where(ep_step >= 2, jk, torch.zeros_like(jk))
            r = r + self.rcfg.action_jerk * jk * self.motion.dt
            if td is not None:
                td["action_jerk"] = jk * self.motion.dt

        for extra in self.extra_rewards:
            val = extra(S, f, (a, a_prev, a_prev2, ep_step), kc)
            r = r + extra.weight * val * self.motion.dt
            if td is not None:
                td[extra.name] = val * self.motion.dt

        return (r, td) if terms else r

    def obj_pcd_match(self, obj_p, obj_R, f, topk: int | None = None, squared: bool | None = None) -> torch.Tensor:
        return self.hands[0].obj_pcd_match(obj_p, obj_R, f, topk=topk, squared=squared)

    def termination(self, S, f, episode_step=None) -> torch.Tensor:
        out = self.hands[0].termination(self._S_h(S, 0), f, episode_step)
        for h in range(1, self.H):
            t = self.hands[h].termination(self._S_h(S, h), f, episode_step)
            out = out | (t if self.active is None else (t & self.active[f][..., h]))
        return out

    def soft_termination(self, S, f, temp: float = 0.02, pcd_on=None, kc=None) -> torch.Tensor:
        p = self.hands[0].soft_termination(self._S_h(S, 0), f, temp, pcd_on, None if kc is None else kc["hands"][0])
        keep = 1.0 - p
        for h in range(1, self.H):
            m = self.hands[h]
            kc_h = None if kc is None else kc["hands"][h]
            tip_p = kc_h["tips"] if kc_h is not None else m.kin.forward(self._S_h(S, h)[0])[3]
            p_h = torch.sigmoid(((tip_p - m.motion.mano_tip_p[f]).norm(dim=-1).max(dim=-1)[0] - self.rcfg.tip_diverge_thresh) / temp)
            keep = keep * (1.0 - (p_h if self.active is None else p_h * self.active[f][..., h]))
        return 1.0 - keep
