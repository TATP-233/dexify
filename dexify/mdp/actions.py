"""Action processing: residual PD target mapping, wrist kinematic limiter, and EMA low-pass."""

from __future__ import annotations

import torch

from ..robots.spec import HandSpec

_LIM_EPS = 1e-9


def _soft_norm(x: torch.Tensor) -> torch.Tensor:
    return (x.pow(2).sum(-1, keepdim=True) + _LIM_EPS**2).sqrt()


def _cross(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return torch.stack(
        (
            a[..., 1] * b[..., 2] - a[..., 2] * b[..., 1],
            a[..., 2] * b[..., 0] - a[..., 0] * b[..., 2],
            a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0],
        ),
        -1,
    )


def _solve3(A: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """x with A @ x = b for batched 3x3 systems, by Cramer's rule in float64.

    The result of ``torch.linalg.solve`` as plain tensor algebra: no cuSOLVER call and no error check on
    the host, so it fuses under ``torch.compile`` and records into a CUDA graph. The few float64
    operations keep the solution at full float32 accuracy even where the regularized ``J^T J`` of the
    wrist limiter is ill-conditioned (a wrist rotation near +-90 degrees).
    """
    a0, a1, a2 = A.double().unbind(-1)  # columns
    b = b.double()
    c = _cross(a1, a2)
    det = (a0 * c).sum(-1, keepdim=True)
    x = torch.stack(((b * c).sum(-1), (a0 * _cross(b, a2)).sum(-1), (a0 * _cross(a1, b)).sum(-1)), -1) / det
    return x.to(A.dtype)


def wrist_rot_axes(rz: torch.Tensor, rx: torch.Tensor) -> torch.Tensor:
    """(..., 3, 3) columns = world/base axes of forearm rot_z, rot_x, rot_y at angles (rz, rx)."""
    cz, sz, cx, sx = rz.cos(), rz.sin(), rx.cos(), rx.sin()
    z, o = torch.zeros_like(rz), torch.ones_like(rz)
    u1 = torch.stack((z, z, o), -1)
    u2 = torch.stack((cz, sz, z), -1)
    u3 = torch.stack((sz * cx, -cz * cx, -sx), -1)
    return torch.stack((u1, u2, u3), -1)


class ActionProcessor:
    """Single-hand residual PD mapping and second-order braking wrist limiter."""

    def __init__(
        self,
        hand: HandSpec,
        q_lo: torch.Tensor,
        q_hi: torch.Tensor,
        wrist_limit: tuple[float, float, float, float] | None = None,
        wrist_rot_scale: float | None = None,
    ) -> None:
        dev = q_lo.device
        self.hand = hand
        self.q_lo = q_lo
        self.q_hi = q_hi
        self.q_range = q_hi - q_lo
        self.is_residual = torch.tensor([s is not None for s in hand.residual_scale], device=dev)
        res = [float(s or 0.0) for s in hand.residual_scale]
        if wrist_rot_scale is not None:
            res[3:6] = [float(wrist_rot_scale)] * 3
        self.residual_scale = torch.tensor(res, device=dev)
        self.wrist_lim = wrist_limit

    def pd_target(self, a: torch.Tensor, ref_q: torch.Tensor) -> torch.Tensor:
        target = torch.where(
            self.is_residual,
            ref_q + a * self.residual_scale,
            self.q_lo + (a + 1.0) * 0.5 * self.q_range,
        )
        return torch.minimum(torch.maximum(target, self.q_lo), self.q_hi)

    def ref_action(self, ref_q: torch.Tensor) -> torch.Tensor:
        a = 2.0 * (ref_q - self.q_lo) / self.q_range - 1.0
        return torch.where(self.is_residual, torch.zeros_like(a), a).clamp(-1.0, 1.0)

    def limit_wrist(
        self,
        a: torch.Tensor,
        a_prev: torch.Tensor,
        a_prev2: torch.Tensor,
        f: torch.Tensor,
        ep: torch.Tensor,
        motion,
    ) -> torch.Tensor:
        """Differentiable second-order braking limiter on wrist PD targets."""
        if self.wrist_lim is None:
            return a
        v_max, a_max, w_max, al_max = self.wrist_lim
        dt = motion.dt
        cs = motion.clip_start[motion.clip_id[f]]
        s = self.residual_scale[:6]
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
        A = Jt @ J1 + 1e-4 * torch.eye(3, device=J1.device, dtype=J1.dtype)
        for _ in range(3):
            er = er + _solve3(A, _mv(Jt, w - _mv(J1, er)))
        aw = ((t1 + torch.cat((vt, er), -1) - q0) / s).clamp(-1.0, 1.0)
        return torch.cat((aw, a[..., 6:]), -1)
