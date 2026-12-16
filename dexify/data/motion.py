"""MotionDataset: HandSpec-aware motion library with compact idle hands and lazy GPU SDFs."""

from __future__ import annotations

import copy
import os
from pathlib import Path

import numpy as np
import torch

from ..robots.spec import HandSpec
from .manifest import load_motion
from .sdf_cache import (
    pack_from_sdf_pack,
    pack_object_sdfs,
    sdf_pack_file,
    sdf_pack_find,
    sdf_pack_from_pool,
)

PCD_POOL = 2048
PCD_POINTS = 128
PCD_NORM_RADIUS = 0.058
SHAPE_POINTS = 16
MAX_DISKS = 4
KP_CACHE = ".kp_cache"

MANO_LEVELS = {
    "l1": tuple(f"{f}_proximal" for f in ("thumb", "index", "middle", "ring", "pinky")),
    "l2": tuple(f"{f}_distal" for f in ("thumb", "index", "middle", "ring", "pinky")),
}


class FrameTable:
    """Compact per-frame table storing one row per idle clip."""

    def __init__(self, data: torch.Tensor, row: torch.Tensor):
        self.data = data
        self.row = row

    def __getitem__(self, f):
        return self.data[self.row[f]]

    @property
    def shape(self):
        return torch.Size((self.row.shape[0], *self.data.shape[1:]))

    @property
    def device(self):
        return self.data.device

    @property
    def dtype(self):
        return self.data.dtype

    def __len__(self) -> int:
        return self.row.shape[0]


class HandCat:
    """Concatenates per-hand FrameTable / Tensor tables along the last dimension on lookup."""

    def __init__(self, tables: list):
        self.tables = tables

    def __getitem__(self, f):
        return torch.cat([t[f] for t in self.tables], -1)

    @property
    def shape(self):
        s = self.tables[0].shape
        return torch.Size((*s[:-1], sum(t.shape[-1] for t in self.tables)))

    @property
    def device(self):
        return self.tables[0].device

    @property
    def dtype(self):
        return self.tables[0].dtype

    def __len__(self) -> int:
        return len(self.tables[0])


def farthest_point_sample(pts: torch.Tensor, n: int) -> torch.Tensor:
    V = pts.shape[0]
    if V <= n:
        return torch.cat([torch.arange(V), torch.full((n - V,), V - 1, dtype=torch.long)])
    idx = torch.empty(n, dtype=torch.long)
    idx[0] = int(torch.argmax((pts - pts.mean(dim=0)).norm(dim=-1)))
    dist = (pts - pts[idx[0]]).norm(dim=-1)
    for i in range(1, n):
        idx[i] = int(torch.argmax(dist))
        dist = torch.minimum(dist, (pts - pts[idx[i]]).norm(dim=-1))
    return idx


def _compute_keypoints(obj_dir: str) -> torch.Tensor:
    import trimesh

    mesh = trimesh.load(os.path.join(obj_dir, "visual.obj"), force="mesh", process=False, skip_materials=True)
    pts, _ = trimesh.sample.sample_surface_even(mesh, PCD_POOL, seed=0)
    if len(pts) < PCD_POOL:
        extra, _ = trimesh.sample.sample_surface(mesh, PCD_POOL - len(pts), seed=1)
        pts = np.vstack([pts, extra])
    pts_t = torch.as_tensor(np.asarray(pts[:PCD_POOL], dtype=np.float32))
    return pts_t[farthest_point_sample(pts_t, PCD_POINTS)]


def object_keypoints(obj_dir: str) -> torch.Tensor:
    """(PCD_POINTS, 3) deterministic FPS points on visual.obj, cached in <obj_dir>/.kp_cache/."""
    mesh_p = os.path.join(obj_dir, "visual.obj")
    cache = os.path.join(obj_dir, KP_CACHE, f"fps_{PCD_POOL}_{PCD_POINTS}.pt")
    try:
        if os.path.getmtime(cache) >= os.path.getmtime(mesh_p):
            return torch.load(cache, map_location="cpu", weights_only=True)
    except (OSError, RuntimeError):
        pass
    kp = _compute_keypoints(obj_dir)
    try:
        os.makedirs(os.path.dirname(cache), exist_ok=True)
        tmp = f"{cache}.{os.getpid()}.{id(kp)}.tmp"
        torch.save(kp.clone(), tmp)
        os.replace(tmp, cache)
    except OSError:
        pass
    return kp


class MotionDataset:
    """HandSpec-aware motion library supporting 1 or 2 hands, lazy GPU SDFs, and aligned bins."""

    def __init__(
        self,
        path: str | Path,
        hand: HandSpec,
        device: str | torch.device = "cpu",
        hands: tuple[str, ...] = ("right", "left"),
        sdf_margin: float | None = 0.1,
        compact_idle: bool = True,
        mano_levels: bool = False,
        sdf_lazy: int = 0,
        sdf_from_pack: bool = True,
    ) -> None:
        self.hand = hand
        self.device = torch.device(device)
        self.hands = tuple(hands)
        packed, root = load_motion(path, hand)
        self.root = root
        self.manifest_assets = packed.get("manifest_assets")
        self.sdf_pack_pool = packed.get("sdf_pack_pool") or []
        self.dt = hand.control_dt
        self.fps = 1.0 / self.dt

        nj = hand.num_joints
        width = packed["joint_pos"].shape[1]
        if width not in (nj, 2 * nj):
            raise ValueError(f"Motion joint_pos width {width} incompatible with hand {hand.name!r} (nj={nj})")

        motion_num_frames = packed["motion_num_frames"].tolist()
        length_starts = packed["length_starts"].tolist()
        self.num_clips = len(motion_num_frames)
        self.total_frames = sum(motion_num_frames)
        self.names = list(packed["motion_filename"])

        self.clip_start = torch.tensor(length_starts, device=self.device, dtype=torch.long)
        self.clip_end = self.clip_start + torch.tensor(motion_num_frames, device=self.device, dtype=torch.long)
        self.clip_id = torch.repeat_interleave(
            torch.arange(self.num_clips, device=self.device, dtype=torch.long),
            torch.tensor(motion_num_frames, device=self.device, dtype=torch.long),
        )

        # Active hand mask (T, H) or None if all hands always active
        self.frame_active: torch.Tensor | None = None
        act_c = None
        if "hand_active" in packed:
            act_c = packed["hand_active"].to(torch.bool)[:, [{"right": 0, "left": 1}[s] for s in self.hands]]
            assert act_c.any(-1).all(), "at least one hand must be active in every clip"
            if not act_c.all():
                self.frame_active = act_c.to(self.device)[self.clip_id]

        cols = {"right": slice(0, nj), "left": slice(nj, 2 * nj)}
        tip_names = [f"{f}_tip" for f in ("thumb", "index", "middle", "ring", "pinky")]
        clip_id_c = self.clip_id.cpu()
        start_c = self.clip_start.cpu()

        self.q_h, self.qd_h, self.hand_ref = [], [], []
        for h, side in enumerate(self.hands):
            tip_cols = [packed[f"mano_{side}_joint_names"].index(n) for n in tip_names]
            arrs = {
                "q": packed["joint_pos"][:, cols[side]],
                "qd": packed["joint_vel"][:, cols[side]],
                "mano_wrist_p": packed[f"mano_{side}_wrist_pos"],
                "mano_wrist_R": packed[f"mano_{side}_wrist_rot"],
                "mano_wrist_v": packed[f"mano_{side}_wrist_vel"],
                "mano_wrist_w": packed[f"mano_{side}_wrist_angvel"],
                "mano_tip_p": packed[f"mano_{side}_joints"][:, tip_cols],
                "mano_tip_dist": packed[f"tips_distance_{side}"],
            }
            if mano_levels:
                for lv, names in MANO_LEVELS.items():
                    lv_cols = [packed[f"mano_{side}_joint_names"].index(n) for n in names]
                    arrs[f"mano_{lv}_p"] = packed[f"mano_{side}_joints"][:, lv_cols]
            row = None
            if compact_idle and act_c is not None and not act_c[:, h].all():
                active = act_c[clip_id_c, h]
                is_start = torch.zeros(self.total_frames, dtype=torch.bool)
                is_start[start_c] = True
                keep = active | is_start
                pos = keep.long().cumsum(0) - 1
                row = torch.where(keep, pos, pos[start_c[clip_id_c]])
                err = max(float((v - v[keep][row]).abs().max()) for v in arrs.values())
                if err > 1e-6:
                    row = None
            if row is None:
                tabs = {k: v.to(self.device) for k, v in arrs.items()}
            else:
                row_d = row.to(self.device)
                tabs = {k: FrameTable(v[keep].to(self.device), row_d) for k, v in arrs.items()}
            self.q_h.append(tabs.pop("q"))
            self.qd_h.append(tabs.pop("qd"))
            self.hand_ref.append(tabs)

        if all(torch.is_tensor(t) for t in self.q_h):
            self.q = torch.cat(self.q_h, -1)
            self.qd = torch.cat(self.qd_h, -1)
            self.q_h = [self.q[:, nj * h : nj * (h + 1)] for h in range(len(self.hands))]
            self.qd_h = [self.qd[:, nj * h : nj * (h + 1)] for h in range(len(self.hands))]
        else:
            self.q = HandCat(self.q_h)
            self.qd = HandCat(self.qd_h)
        for k, v in self.hand_ref[0].items():
            setattr(self, k, v)

        # Object trajectory (K=1 rigid object)
        self.obj_p = packed["obj_right_pos"].to(self.device)
        self.obj_R = packed["obj_right_rotmat"].to(self.device)
        self.obj_v = packed["obj_right_vel"].to(self.device)
        self.obj_w = packed["obj_right_angvel"].to(self.device)
        self.obj_slot = packed["motion_object_slot_right"].to(self.device, dtype=torch.long)
        self.frame_slot = self.obj_slot[self.clip_id]

        self.obj_dirs = [os.path.join(root, d) for d in packed["right_object_mesh_dirs"]]
        self.obj_ids = [os.path.basename(d) for d in self.obj_dirs]
        scales = packed["right_object_mesh_scales"]
        if any(abs(s - 1.0) > 1e-9 for s in scales):
            raise NotImplementedError(f"Non-unit object scales not supported: {scales}")

        kp = torch.stack([object_keypoints(d) for d in self.obj_dirs]).to(self.device)
        self.obj_shape_pts = kp[:, :SHAPE_POINTS].clone()
        self.obj_shape_pts_full = kp
        self.obj_keypoints = kp * (PCD_NORM_RADIUS / kp.norm(dim=-1).amax(-1).clamp_min(1e-6))[:, None, None]

        # SDF tables (resident or lazy)
        self.sdf_lazy = int(sdf_lazy)
        if self.sdf_lazy:
            self._init_lazy_sdf(sdf_margin)
        else:
            pk = None
            if sdf_from_pack:
                pk = sdf_pack_find(self.obj_dirs, sdf_margin, os.path.join(self.root, ".sdf_pack"))
                if pk is None and self.sdf_pack_pool:
                    pk = sdf_pack_from_pool(self.obj_dirs, sdf_margin, self.sdf_pack_pool)
            sdf = pack_from_sdf_pack(pk, sdf_margin) if pk is not None else pack_object_sdfs(self.obj_dirs, sdf_margin)
            self.obj_sdf_flat = sdf["flat"].to(self.device)
            self.sdf_lo = sdf["lo"].to(self.device)
            self.sdf_dim = sdf["dim"].to(self.device)
            self.sdf_off = sdf["off"].to(self.device)
            self.sdf_coff = sdf["coff"].to(self.device)

        disks = packed.get("support_disks", torch.zeros(self.num_clips, 0, 5)).to(self.device, torch.float32)
        if disks.shape[1] > MAX_DISKS:
            raise NotImplementedError(f"{disks.shape[1]} support disks > MAX_DISKS={MAX_DISKS}")
        self.support_disks = torch.cat(
            (disks, torch.zeros(self.num_clips, MAX_DISKS - disks.shape[1], 5, device=self.device)), 1
        )
        self.align_bins(bin_frames=60)

    def _init_lazy_sdf(self, sdf_margin: float | None) -> None:
        own = os.path.join(self.root, ".sdf_pack")
        idx = sdf_pack_find(self.obj_dirs, sdf_margin, own)
        if idx is None and self.sdf_pack_pool:
            idx = sdf_pack_from_pool(self.obj_dirs, sdf_margin, self.sdf_pack_pool)
        if idx is None:
            idx = sdf_pack_file(self.obj_dirs, sdf_margin, own)
        S = len(self.obj_dirs)
        self._sdf_pack = idx
        self._sdf_chunk = idx["nf"] + idx["nc"]
        room = int(self._sdf_chunk.max())
        self.obj_sdf_flat = torch.zeros(4, room, dtype=torch.float16, device=self.device)
        self.sdf_lo = idx["lo"].to(self.device)
        self.sdf_dim = idx["dim"].to(self.device)
        self.sdf_off = torch.zeros(S, dtype=torch.long, device=self.device)
        self.sdf_coff = torch.zeros(S, dtype=torch.long, device=self.device)
        self.sdf_resident = torch.zeros(S, dtype=torch.bool, device=self.device)
        self.obj_rows = torch.full((1,), S, dtype=torch.long, device=self.device)
        self._resident_slots = torch.zeros(0, dtype=torch.long)

    def sdf_need(self, slots: torch.Tensor) -> tuple[int, int]:
        slots_u = torch.unique(slots.detach().long().cpu())
        return len(slots_u), int(self._sdf_chunk[slots_u].sum())

    def resize_lazy_sdf(self, objects: int, voxels: int) -> None:
        """Move the resident SDF grids to a new buffer (``sdf_gen`` counts the moves: whatever recorded
        the address of ``obj_sdf_flat`` in a CUDA graph has to record again). ``voxels`` is a capacity
        with headroom for objects that become resident later; it never has to exceed every object."""
        S = len(self.obj_dirs)
        self.sdf_gen = getattr(self, "sdf_gen", 0) + 1
        if hasattr(self, "obj_sdf_flat"):
            del self.obj_sdf_flat
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        # The headroom is for objects that become resident later; beyond every object it is waste.
        voxels = min(int(voxels), int(self._sdf_chunk.sum()))
        self.obj_sdf_flat = torch.zeros(4, voxels, dtype=torch.float16, device=self.device)
        self.obj_rows = torch.full((int(objects),), S, dtype=torch.long, device=self.device)
        if len(self._resident_slots):
            self.set_sdf_resident(self._resident_slots)

    def set_sdf_resident(self, slots: torch.Tensor) -> None:
        slots_u = torch.unique(slots.detach().long().cpu())
        S, cap = len(self.obj_dirs), self.obj_rows.numel()
        n = self._sdf_chunk[slots_u]
        start = torch.cat((torch.zeros(1, dtype=torch.long), n.cumsum(0)[:-1]))
        need = int(n.sum())
        if len(slots_u) > cap or need > self.obj_sdf_flat.shape[1]:
            self._resident_slots = torch.zeros(0, dtype=torch.long)
            self.resize_lazy_sdf(max(cap, int(1.25 * len(slots_u))), max(self.obj_sdf_flat.shape[1], int(1.25 * need)))
        mm, pos = self._sdf_pack["flat"], self._sdf_pack["pos"]
        host = np.empty((4, need), dtype=np.float16)
        for s, a, k in zip(slots_u.tolist(), start.tolist(), n.tolist()):
            p = int(pos[s])
            host[:, a : a + k] = mm[p : p + 4 * k].reshape(4, k)
        # Copy row-by-row: each row slice [ch, :need] is contiguous, avoiding a 4.4 GiB temp GPU buffer
        for ch in range(4):
            self.obj_sdf_flat[ch, :need].copy_(torch.from_numpy(host[ch]))
        del host
        dev_slots = slots_u.to(self.device)
        self.sdf_off.zero_()
        self.sdf_coff.zero_()
        self.sdf_resident.zero_()
        self.sdf_off[dev_slots] = start.to(self.device)
        self.sdf_coff[dev_slots] = (start + self._sdf_pack["nf"][slots_u]).to(self.device)
        self.sdf_resident[dev_slots] = True
        self.obj_rows.fill_(S)
        self.obj_rows[: len(slots_u)] = dev_slots
        self._resident_slots = slots_u

    def align_bins(self, bin_frames: int = 60) -> None:
        """1-second clip-aligned bins (fixes reset_fix bug by construction)."""
        lens = (self.clip_end - self.clip_start).tolist()
        bin_clip, bin_start = [], []
        for c, n in enumerate(lens):
            for b in range(-(-n // bin_frames)):
                bin_clip.append(c)
                bin_start.append(int(self.clip_start[c]) + b * bin_frames)
        self.bin_clip = torch.tensor(bin_clip, device=self.device)
        self.bin_start = torch.tensor(bin_start, device=self.device)
        self.num_bins = len(bin_start)
        self.frame_bin = torch.repeat_interleave(
            torch.arange(self.num_bins, device=self.device),
            torch.diff(torch.cat((self.bin_start, self.clip_end[-1:]))),
        )

    def object_slots(self, spec: str) -> list[int]:
        if spec == "all":
            return list(range(len(self.obj_ids)))
        return [self.obj_ids.index(o) for o in spec.split(",")]

    def hand_view(self, h: int) -> HandMotionView:
        return HandMotionView(self, h)


class HandMotionView:
    """Single-hand view into a MotionDataset."""

    def __init__(self, lib: MotionDataset, h: int):
        self._lib = lib
        self.h = h
        self.side = lib.hands[h]
        self.q = lib.q_h[h]
        self.qd = lib.qd_h[h]
        self.hands = (self.side,)
        for k, v in lib.hand_ref[h].items():
            setattr(self, k, v)
        self.hand_ref = [lib.hand_ref[h]]

    def __getattr__(self, name: str):
        lib = self.__dict__.get("_lib")
        if lib is None or name.startswith("__"):
            raise AttributeError(name)
        return getattr(lib, name)

    def __deepcopy__(self, memo):
        return HandMotionView(copy.deepcopy(self._lib, memo), self.h)
