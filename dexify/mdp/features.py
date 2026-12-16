"""Stateless pure-tensor MDP features shared across simulator, world model, policy, and critic."""

from __future__ import annotations

import torch

from ..core.constants import const
from ..core.kinematics import HandKinematics
from ..core.rotations import mat_to_6d, mm3, mv3, so3_log
from ..robots.spec import HandSpec

SHAPE_LINKS = 6  # palm + 5 fingertips
PROBE_N = 27
PROBE_SPACING = 0.015
DISK_FEAT_PER = 5
SCENE_DISK_RADII = (0.08, 0.15, 0.25, 0.4)
SCENE_DISK_HEIGHT = 0.01
SCENE_FAR = 0.3
SCENE_NEAR = 0.02
ASSIST_FULL = (80.0, 5.0, 80.0 * 96.0, 5.0 * 96.0**0.5)


def xi_dim(hand: HandSpec) -> int:
    """Sim context width: friction(1) + joint_offset(J) + wrist_com(3) + assist(4)."""
    return 8 + hand.num_joints


def obs_noise_vector(hand: HandSpec, device: str | torch.device = "cpu") -> torch.Tensor:
    """Per-hand symmetric uniform observation noise half-widths."""
    nj = hand.num_joints
    return torch.cat(
        [
            torch.full((nj,), 0.01, device=device),
            torch.full((nj,), 0.5, device=device),
            torch.full((3,), 0.2, device=device),
            torch.full((3,), 0.05, device=device),
            torch.zeros(nj, device=device),
            torch.full((6,), 0.05, device=device),
            torch.full((7,), 0.02, device=device),
            torch.full((6,), 0.1, device=device),
        ]
    )


def normalize_xi(xi: torch.Tensor, hand: HandSpec) -> torch.Tensor:
    """Normalize sim context vector xi of width 8 + J."""
    nj = hand.num_joints
    friction_n = (xi[..., :1] - 0.75) / 0.45
    joint_off_n = xi[..., 1 : 1 + nj] / 0.01
    com_n = xi[..., 1 + nj : 4 + nj] / 0.05
    assist_n = xi[..., 4 + nj : 8 + nj] / const(ASSIST_FULL, xi)
    return torch.cat([friction_n, joint_off_n, com_n, assist_n], dim=-1)


def invariant_features(
    S: tuple[torch.Tensor, ...],
    kin: HandKinematics,
    hand: HandSpec,
    kc: dict | None = None,
    heading_inv: bool = True,
) -> torch.Tensor:
    """World-model & critic invariant state features for one hand + object."""
    q, qd, obj_p, obj_R, obj_v, obj_w = S
    wrist_p, wrist_R, wrist_v, wrist_w = (
        (kc["wp"], kc["wR"], kc["wv"], kc["ww"]) if kc is not None else kin.wrist_pose_vel(q, qd)
    )
    h = wrist_p[..., 2:3]
    tilt = -wrist_R[..., 2, :] if heading_inv else mat_to_6d(wrist_R)
    Rt = wrist_R.transpose(-1, -2)
    v_b = mv3(Rt, wrist_v)
    w_b = mv3(Rt, wrist_w)
    obj_p_w = mv3(Rt, obj_p - wrist_p)
    obj_rot_w = mat_to_6d(mm3(Rt, obj_R))
    obj_v_w = mv3(Rt, obj_v)
    obj_w_w = mv3(Rt, obj_w)
    if heading_inv:
        h0, h1 = hand.horiz_slides
        q_in = torch.cat((q[..., :h0], q[..., h1 + 1 :]), -1)
    else:
        q_in = q
    return torch.cat([h, tilt, v_b, w_b, q_in, qd, obj_p_w, obj_rot_w, obj_v_w, obj_w_w], dim=-1)


def assist_features(S, f, motion, kin: HandKinematics, kc: dict | None = None) -> torch.Tensor:
    q, qd, obj_p, obj_R, obj_v, obj_w = S
    wR = kc["wR"] if kc is not None else kin.wrist_pose_vel(q, qd)[1]
    Rt = wR.transpose(-1, -2)
    rot = mv3(Rt, so3_log(mm3(motion.obj_R[f], obj_R.transpose(-1, -2))))
    return torch.cat(
        [
            mv3(Rt, motion.obj_p[f] - obj_p),
            rot,
            mv3(Rt, motion.obj_v[f] - obj_v),
            mv3(Rt, motion.obj_w[f] - obj_w),
        ],
        -1,
    )


def disk_features(S, f, motion, kin: HandKinematics, kc: dict | None = None) -> torch.Tensor:
    q, qd, obj_p = S[0], S[1], S[2]
    wrist_p = kc["wp"] if kc is not None else kin.wrist_pose_vel(q, qd)[0]
    d = motion.support_disks[motion.clip_id[f]]
    act = (d[..., 3] > 0).float()

    def rel(p):
        dz = p[..., None, 2] - d[..., 2]
        out = (p[..., None, :2] - d[..., :2]).norm(dim=-1) - d[..., 3]
        return dz * act, out * act

    oz, orad = rel(obj_p)
    wz, wrad = rel(wrist_p)
    return torch.stack((act, oz, orad, wz, wrad), -1).flatten(-2)


def scene_sdf(pts: torch.Tensor, disks: torch.Tensor) -> torch.Tensor:
    """Signed distance (m) and world outward unit gradient of points (..., K, 3) to support disks."""
    radii = const(SCENE_DISK_RADII, pts)
    r = disks[..., 3]
    rb = radii[(radii < r.unsqueeze(-1) - 1e-6).sum(-1).clamp(max=len(SCENE_DISK_RADII) - 1)]
    c = disks[..., :3] - const((0.0, 0.0, SCENE_DISK_HEIGHT / 2), pts)
    d = pts.unsqueeze(-2) - c.unsqueeze(-3)
    rho = (d[..., 0] ** 2 + d[..., 1] ** 2 + 1e-12).sqrt()
    ex = rho - rb.unsqueeze(-2)
    ez = d[..., 2].abs() - SCENE_DISK_HEIGHT / 2
    exp, ezp = ex.clamp_min(0.0), ez.clamp_min(0.0)
    out = (exp**2 + ezp**2 + 1e-12).sqrt()
    sdf = torch.where((ex > 0) | (ez > 0), out, torch.maximum(ex, ez))
    ux, uy, gz = d[..., 0] / rho, d[..., 1] / rho, torch.sign(d[..., 2])
    zero = torch.zeros_like(ux)
    g_out = torch.stack((exp * ux, exp * uy, ezp * gz), -1) / out.unsqueeze(-1)
    g_in = torch.where((ex > ez).unsqueeze(-1), torch.stack((ux, uy, zero), -1), torch.stack((zero, zero, gz), -1))
    g = torch.where(((ex > 0) | (ez > 0)).unsqueeze(-1), g_out, g_in)
    sdf = torch.where((r > 0).unsqueeze(-2), sdf, torch.full_like(sdf, 1e3))
    k = sdf.argmin(-1, keepdim=True)
    s = sdf.gather(-1, k).squeeze(-1)
    g = g.gather(-2, k.unsqueeze(-1).expand(*k.shape, 3)).squeeze(-2)
    far = s > 1e2
    return torch.cat((torch.where(far, torch.full_like(s, SCENE_FAR), s).unsqueeze(-1), g * (~far).unsqueeze(-1)), -1)


def rotation_error(R1: torch.Tensor, R2: torch.Tensor) -> torch.Tensor:
    """Exact geodesic angle atan2(sin, cos) of R1^T R2 with finite gradient at 0."""
    Rr = mm3(R1.transpose(-1, -2), R2)
    cos = (Rr.diagonal(dim1=-2, dim2=-1).sum(-1) - 1) / 2
    s = torch.stack(
        [Rr[..., 2, 1] - Rr[..., 1, 2], Rr[..., 0, 2] - Rr[..., 2, 0], Rr[..., 1, 0] - Rr[..., 0, 1]], -1
    )
    sin = torch.sqrt((s * s).sum(-1) + 1e-12) / 2
    return torch.atan2(sin, cos)


def action_jerk(
    a: torch.Tensor,
    a_prev: torch.Tensor,
    a_prev2: torch.Tensor,
    num_hands: int,
    active_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Second-difference action jerk averaged over active hands."""
    d = a - 2.0 * a_prev + a_prev2
    j = (d**2).view(*a.shape[:-1], num_hands, -1).sum(-1)
    if active_mask is None:
        return j.mean(-1)
    w = active_mask.float()
    return (j * w).sum(-1) / w.sum(-1).clamp_min(1.0)
