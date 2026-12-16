"""PointNet + Probe-Grid Residual Policy supporting 1-hand and shared-weight bimanual control."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import torch.nn as nn
import torch.utils.checkpoint

from ..core.nn import RunningNorm, mlp, run_mlp
from ..data.motion import PCD_POINTS
from ..mdp.features import PROBE_N, SHAPE_LINKS
from ..registry import REGISTRY

PCD_ENC_POINTS = 64
PROBE_Z = 16
PNET_Z = 128
SHARE_SUMMARY = 64


@REGISTRY.register("policy", "pnet")
class PointNetPolicy(nn.Module):
    """a = tanh(atanh(a_ref) + dec(enc(g), obs_hist, pnet(pcd), probe_enc(probes)))."""

    action_chunk: int = 1

    def __init__(
        self,
        obs_dim: int,
        goal_dim: int,
        shape_dim: int,
        num_joints_per_hand: int,
        hands: int = 2,
        hist: int = 10,
        z_dim: int = 32,
        enc_hidden: Sequence[int] = (2048, 1024, 512, 256),
        dec_hidden: Sequence[int] = (2048, 1024, 512, 256),
        share_hands: bool = True,
        pnet_ckpt: bool = True,
        mlp_ckpt: bool = False,
        amp_dtype: torch.dtype | None = None,
        ddp_sync: bool = False,
    ) -> None:
        super().__init__()
        self.hist = hist
        self.shape_dim = shape_dim
        self.hands = hands
        self.nj_hand = num_joints_per_hand
        self.pnet_ckpt = pnet_ckpt
        self.mlp_ckpt = mlp_ckpt
        self.amp_dtype = amp_dtype
        self.share = bool(share_hands and hands > 1)

        hand_shape_dim = shape_dim // hands
        self.probe_enc = nn.Sequential(
            nn.Linear(PROBE_N + SHAPE_LINKS, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
            nn.Linear(64, PROBE_Z),
        )
        self.register_buffer("site_onehot", torch.eye(SHAPE_LINKS))
        self.pnet = nn.Sequential(
            nn.Linear(6, 64),
            nn.SiLU(),
            nn.Linear(64, 128),
            nn.SiLU(),
            nn.Linear(128, PNET_Z),
        )
        dec_shape_per_hand = hand_shape_dim + SHAPE_LINKS * (PROBE_Z - PROBE_N) + PNET_Z - 2 * PCD_POINTS * 3

        if self.share:
            self.obs_h = (obs_dim - hands) // hands
            self.goal_h = goal_dim // hands
            assert self.obs_h * hands + hands == obs_dim and self.goal_h * hands == goal_dim, (
                "Shared bimanual policy requires hand_flag at the end of obs"
            )
            e_dim = z_dim + self.obs_h * hist + dec_shape_per_hand
            self.enc = mlp(self.goal_h, list(enc_hidden), z_dim)
            self.xsum = mlp(e_dim, [256], SHARE_SUMMARY)
            self.dec = mlp(e_dim + SHARE_SUMMARY + hands, list(dec_hidden), num_joints_per_hand)
            self.register_buffer("hand_onehot", torch.eye(hands))
        else:
            self.enc = mlp(goal_dim, list(enc_hidden), z_dim)
            self.dec = mlp(z_dim + obs_dim * hist + dec_shape_per_hand * hands, list(dec_hidden), num_joints_per_hand * hands)

        with torch.no_grad():
            self.dec[-1].weight.mul_(0.01)
            self.dec[-1].bias.zero_()

        self.obs_norm = RunningNorm(obs_dim, ddp_sync=ddp_sync)
        self.goal_norm = RunningNorm(goal_dim, ddp_sync=ddp_sync)
        self.shape_norm = RunningNorm(shape_dim, ddp_sync=ddp_sync)

    def _pnet_pool(self, x: torch.Tensor) -> torch.Tensor:
        use_amp = self.amp_dtype is not None and x.device.type == "cuda"
        with torch.autocast("cuda", dtype=self.amp_dtype or torch.float32, enabled=use_amp):
            return self.pnet(x).amax(-2)

    def _enc(self, x: torch.Tensor) -> torch.Tensor:
        return run_mlp(self.enc, x, self.amp_dtype)

    def _xsum(self, x: torch.Tensor) -> torch.Tensor:
        return run_mlp(self.xsum, x, self.amp_dtype)

    def _dec(self, x: torch.Tensor) -> torch.Tensor:
        return run_mlp(self.dec, x, self.amp_dtype)

    def _mlp(self, layer, x: torch.Tensor) -> torch.Tensor:
        """One of the policy's MLPs; with ``mlp_ckpt`` the backward recomputes it instead of keeping the
        activations of its hidden layers for every step of an imagined rollout."""
        if self.mlp_ckpt and torch.is_grad_enabled():
            return torch.utils.checkpoint.checkpoint(layer, x, use_reentrant=False)
        return layer(x)

    def forward(
        self,
        obs_hist: torch.Tensor,
        goal: torch.Tensor,
        a_ref: torch.Tensor,
        shape: torch.Tensor,
    ) -> torch.Tensor:
        if self.share:
            gn = self.goal_norm(goal).unflatten(-1, (self.hands, self.goal_h))
            on = self.obs_norm(obs_hist)[..., : self.hands * self.obs_h].unflatten(-1, (self.hands, self.obs_h))
            z = torch.tanh(self._mlp(self._enc, gn))
            o_feat = on.movedim(-2, -3).flatten(-2)
        else:
            z = torch.tanh(self._mlp(self._enc, self.goal_norm(goal)))
            o_feat = self.obs_norm(obs_hist).flatten(-2)

        s = self.shape_norm(shape)
        raw = shape
        if self.hands > 1:
            raw = raw.unflatten(-1, (self.hands, -1))
            s = s.unflatten(-1, (self.hands, -1))

        # Encode 6x27 probe grids
        P = SHAPE_LINKS * PROBE_N
        pr = raw[..., -P:].unflatten(-1, (SHAPE_LINKS, PROBE_N)) / 0.02
        pr = torch.cat((pr, self.site_onehot.expand(*pr.shape[:-1], SHAPE_LINKS).to(pr.dtype)), -1)
        use_amp = self.amp_dtype is not None and pr.device.type == "cuda"
        with torch.autocast("cuda", dtype=self.amp_dtype or torch.float32, enabled=use_amp):
            pe = self.probe_enc(pr).flatten(-2)
        s = torch.cat((s[..., :-P], pe.float()), -1)

        # Encode first 64 FPS object points + next-frame deltas
        n = PCD_POINTS * 3
        cur = raw[..., :n].unflatten(-1, (PCD_POINTS, 3))[..., :PCD_ENC_POINTS, :]
        dl = raw[..., n : 2 * n].unflatten(-1, (PCD_POINTS, 3))[..., :PCD_ENC_POINTS, :]
        x_p = torch.cat((cur / 0.1, dl / 0.01), -1)
        if self.pnet_ckpt and torch.is_grad_enabled():
            h = torch.utils.checkpoint.checkpoint(self._pnet_pool, x_p, use_reentrant=False)
        else:
            h = self._pnet_pool(x_p)
        s = torch.cat((h.float(), s[..., 2 * n :]), -1)

        if self.share:
            e = torch.cat((z, o_feat, s), -1)
            active = (obs_hist[..., -1, -self.hands :] > 0.5).to(e.dtype)
            summ = self._mlp(self._xsum, e) * active.unsqueeze(-1)
            other = summ.flip(-2) if self.hands == 2 else (summ.sum(-2, keepdim=True) - summ)
            onehot = self.hand_onehot.expand(*e.shape[:-2], self.hands, self.hands)
            out = self._mlp(self._dec, torch.cat((e, other, onehot), -1))
            return torch.tanh(torch.atanh(a_ref.clamp(-0.995, 0.995)) + out.flatten(-2))

        if self.hands > 1:
            s = s.flatten(-2)
        out = self._mlp(self._dec, torch.cat((z, o_feat, s), -1))
        return torch.tanh(torch.atanh(a_ref.clamp(-0.995, 0.995)) + out)
