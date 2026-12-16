"""Left-hand mirroring through y -> -y so a single shared right-hand policy controls both hands."""

from __future__ import annotations

import copy
from collections.abc import Callable

import torch

from ..core.constants import const
from ..robots.spec import HandSpec

MIRROR_SIGN = (1.0, -1.0, 1.0)


def mirror_q_sign(hand: HandSpec, device: str | torch.device) -> torch.Tensor:
    s = torch.ones(hand.num_joints, device=device)
    if hand.mirror_q_flip:
        s[list(hand.mirror_q_flip)] = -1.0
    return s


def mirror_pos(x: torch.Tensor) -> torch.Tensor:
    return x * const(MIRROR_SIGN, x)


def mirror_angvel(w: torch.Tensor) -> torch.Tensor:
    return -mirror_pos(w)


def mirror_rot(R: torch.Tensor) -> torch.Tensor:
    s = const(MIRROR_SIGN, R)
    return R * s.unsqueeze(-1) * s.unsqueeze(-2)


class MapTable:
    """Lazy per-frame view applying a pointwise transform on index lookup."""

    def __init__(self, base, fn: Callable[[torch.Tensor], torch.Tensor]):
        self.base = base
        self.fn = fn

    def __getitem__(self, f):
        return self.fn(self.base[f])

    @property
    def shape(self):
        return self.base.shape

    @property
    def device(self):
        return self.base.device

    @property
    def dtype(self):
        return self.base.dtype

    def __len__(self) -> int:
        return len(self.base)


class MirroredHandView:
    """Left HandMotionView reflected through y -> -y to look like a right hand."""

    def __init__(self, view, hand: HandSpec):
        self._v = view
        self._hand = hand
        sq = mirror_q_sign(hand, view.q.device)
        self.q = MapTable(view.q, lambda x: x * sq)
        self.qd = MapTable(view.qd, lambda x: x * sq)
        ref = view.hand_ref[0]
        self.hand_ref = [
            {
                "mano_wrist_p": MapTable(ref["mano_wrist_p"], mirror_pos),
                "mano_wrist_R": MapTable(ref["mano_wrist_R"], mirror_rot),
                "mano_wrist_v": MapTable(ref["mano_wrist_v"], mirror_pos),
                "mano_wrist_w": MapTable(ref["mano_wrist_w"], mirror_angvel),
                "mano_tip_p": MapTable(ref["mano_tip_p"], mirror_pos),
                "mano_tip_dist": ref["mano_tip_dist"],
            }
        ]
        for k, v in self.hand_ref[0].items():
            setattr(self, k, v)
        self.obj_p = MapTable(view.obj_p, mirror_pos)
        self.obj_R = MapTable(view.obj_R, mirror_rot)
        self.obj_v = MapTable(view.obj_v, mirror_pos)
        self.obj_w = MapTable(view.obj_w, mirror_angvel)
        self.obj_shape_pts = mirror_pos(view.obj_shape_pts)
        self.obj_shape_pts_full = mirror_pos(view.obj_shape_pts_full)
        self.obj_keypoints = mirror_pos(view.obj_keypoints)
        d = view.support_disks.clone()
        d[..., 1] = -d[..., 1]
        self.support_disks = d
        self.mirror_obj = True

    def __getattr__(self, name: str):
        v = self.__dict__.get("_v")
        if v is None or name.startswith("__"):
            raise AttributeError(name)
        return getattr(v, name)

    def __deepcopy__(self, memo):
        return MirroredHandView(copy.deepcopy(self._v, memo), self._hand)
