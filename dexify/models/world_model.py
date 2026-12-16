"""Contact-geometry MLP WorldModel and geometric ObjectEncoder (Dexify v1 & Stage 1 teacher)."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn

from ..core.nn import RunningNorm, mlp, run_mlp
from ..core.rotations import mm3, mv3, so3_exp, so3_log
from ..data.inertial import object_inertial
from ..mdp.features import xi_dim
from ..mdp.obs import DexMDP
from ..registry import REGISTRY

GEO_POINTS = 128
GEO_PHYS_DIM = 10


def object_phys_mesh(motion) -> torch.Tensor:
    """(S, 10) per object slot in mesh frame: log(mass), CoM/5cm, normalized inertia (xx,yy,zz,xy,xz,yz)."""
    out = []
    for d in motion.obj_dirs:
        m, com, inertia = object_inertial(d)
        I = torch.tensor(inertia, dtype=torch.float64) / (m * 0.05**2)
        out.append(
            torch.cat(
                (
                    torch.tensor([m], dtype=torch.float64).log(),
                    torch.tensor(com, dtype=torch.float64) / 0.05,
                    torch.stack((I[0, 0], I[1, 1], I[2, 2], I[0, 1], I[0, 2], I[1, 2])),
                )
            ).float()
        )
    return torch.stack(out).to(motion.obj_shape_pts_full.device)


class ObjectEncoder(nn.Module):
    """Generic per-object embedding from surface points + inertial parameters (mesh frame)."""

    def __init__(self, motion, out_dim: int = 16) -> None:
        super().__init__()
        self.register_buffer("pts", motion.obj_shape_pts_full[:, :GEO_POINTS].float() / 0.1, persistent=False)
        self.register_buffer("phys", object_phys_mesh(motion), persistent=False)
        self.point = nn.Sequential(nn.Linear(3, 64), nn.SiLU(), nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 256))
        self.head = nn.Sequential(
            nn.SiLU(), nn.Linear(256 + GEO_PHYS_DIM, 128), nn.SiLU(), nn.Linear(128, out_dim), nn.Tanh()
        )

    def forward(self, augment: bool = False, rows: torch.Tensor | None = None) -> torch.Tensor:
        with torch.autocast("cuda", enabled=False):
            if rows is None:
                pts = self.pts + 0.02 * torch.randn_like(self.pts) if augment else self.pts
                h = self.point(pts)
                if augment:
                    h = h.masked_fill(torch.rand(h.shape[:2], device=h.device).unsqueeze(-1) < 0.25, float("-inf"))
                return self.head(torch.cat((h.amax(1), self.phys), -1))
            S = self.pts.shape[0]
            g = rows.clamp(max=S - 1)
            pts = self.pts + 0.02 * torch.randn_like(self.pts) if augment else self.pts
            h = self.point(pts[g])
            if augment:
                drop = torch.rand(self.pts.shape[:2], device=h.device)[g]
                h = h.masked_fill(drop.unsqueeze(-1) < 0.25, float("-inf"))
            out = self.head(torch.cat((h.amax(1), self.phys[g]), -1))
            return out.new_zeros(S + 1, out.shape[-1]).index_copy(0, rows, out)[:S]


@REGISTRY.register("world_model", "contact_mlp")
class ContactWorldModel(nn.Module):
    """Differentiable dynamics model predicting joint + object increments in hand-0 wrist frame."""

    def __init__(
        self,
        mdp: DexMDP,
        hidden: Sequence[int] = (2048, 2048, 2048),
        obj_repr: str = "geo",
        obj_dim: int = 16,
        amp_dtype: torch.dtype | None = None,
        ddp_sync: bool = False,
    ) -> None:
        super().__init__()
        self.mdp = mdp
        self.kin = mdp.kin
        self.motion = mdp.motion
        self.hand = mdp.hand
        self.nj = mdp.nj
        self.nj_hand = mdp.nj_hand
        self.out_dim = 2 * self.nj + 12
        self.amp_dtype = amp_dtype
        self.use_geo = obj_repr == "geo"
        self.emb_dim = obj_dim

        dev = self.kin.q_lo.device
        f0 = torch.zeros(1, dtype=torch.long, device=dev)
        S0 = (
            torch.zeros(1, self.nj, device=dev),
            torch.zeros(1, self.nj, device=dev),
            torch.zeros(1, 3, device=dev),
            torch.eye(3, device=dev).unsqueeze(0),
            torch.zeros(1, 3, device=dev),
            torch.zeros(1, 3, device=dev),
        )
        with torch.no_grad():
            self.in_dim = mdp.wm_inputs(S0, mdp.ref_action(f0), f0, torch.zeros(1, xi_dim(self.hand), device=dev)).shape[-1]

        if self.use_geo:
            self.obj_enc = ObjectEncoder(self.motion, out_dim=self.emb_dim)
        elif obj_repr == "embed":
            self.obj_emb = nn.Embedding(len(self.motion.obj_ids), self.emb_dim)
        else:
            raise ValueError(f"Unsupported world model obj_repr: {obj_repr!r}")

        self.net = mlp(self.in_dim + self.emb_dim, list(hidden), self.out_dim, act=nn.SiLU, layer_norm=True)
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.in_norm = RunningNorm(self.in_dim, ddp_sync=ddp_sync)
        self.out_norm = RunningNorm(self.out_dim, eps=1e-4, ddp_sync=ddp_sync)
        self.register_buffer("noise_mask", torch.cat((torch.zeros(2 * self.nj), torch.ones(12))))

    def inputs(self, S, a, f, xi, kc=None, sg=None) -> torch.Tensor:
        return self.mdp.wm_inputs(S, a, f, xi, kc, sg)

    def prepare_context(self) -> torch.Tensor | None:
        """Precompute per-slot object embeddings once per fit/imagination batch (wm_obj_enc_once)."""
        if not self.use_geo:
            return None
        aug = torch.is_grad_enabled() and self.obj_enc.head[-2].weight.requires_grad
        # The resident subset is only worth gathering where the lazy table has fewer rows than there are
        # objects: a larger one pads with one slot, encoded again for every padded row.
        m = self.motion
        rows = m.obj_rows if getattr(m, "sdf_lazy", 0) and m.obj_rows.numel() < self.obj_enc.pts.shape[0] else None
        return self.obj_enc(augment=aug, rows=rows)

    def net_input(self, S, a, f, xi, kc=None, sg=None, obj_table: torch.Tensor | None = None) -> torch.Tensor:
        x = self.in_norm(self.inputs(S, a, f, xi, kc, sg))
        slot = self.motion.frame_slot[f]
        if self.use_geo:
            tab = obj_table if obj_table is not None else self.prepare_context()
            assert tab is not None
            emb = tab[slot].to(x.dtype)
        else:
            emb = self.obj_emb(slot).to(x.dtype)
        return torch.cat((x, emb), -1)

    def _wrist_R0(self, S) -> torch.Tensor:
        return self.kin.wrist_pose_vel(S[0][..., : self.nj_hand], S[1][..., : self.nj_hand])[1]

    def step(self, S, a, f, xi, kc=None, sg=None, obj_table: torch.Tensor | None = None):
        q, qd, p, R, v, w = S
        kc = kc if kc is not None else self.mdp.kin_cache(S)
        x = self.net_input(S, a, f, xi, kc, sg, obj_table)
        y = run_mlp(self.net, x, self.amp_dtype)
        d = y * self.out_norm.std() + self.out_norm.mean
        dq, dqd, dp, dth, dv, dw = d.split((self.nj, self.nj, 3, 3, 3, 3), -1)
        W = kc["wR"]
        return (
            q + dq,
            qd + dqd,
            p + mv3(W, dp),
            mm3(R, so3_exp(dth)),
            v + mv3(W, dv),
            w + mv3(W, dw),
        )

    def state_error(self, S_hat, S) -> torch.Tensor:
        q, qd, p, R, v, w = S
        qh, qdh, ph, Rh, vh, wh = S_hat
        Wt = self._wrist_R0(S).transpose(-1, -2)
        return torch.cat(
            [qh - q, qdh - qd, mv3(Wt, ph - p), so3_log(mm3(R.transpose(-1, -2), Rh)), mv3(Wt, vh - v), mv3(Wt, wh - w)],
            -1,
        )

    def targets(self, S, S1) -> torch.Tensor:
        return self.state_error(S1, S)
