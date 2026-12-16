"""Convert the official Dexify release (HuggingFace ``sanbens/Dexify``) into the training data layout.

The release has no ``motion.pt`` in the layout ``MotionDataset`` reads; it publishes, per clip and
aligned frame by frame, the paper's policy *rollout* (``xhand/data/<Dataset>.h5``) and the human
reference that rollout was tracking (``xhand/reference/<Dataset>.h5``). This rebuilds one
``motion.pt`` per dataset in the two-hand layout of ``data.manifest.to_bi``:

- ``joint_pos`` = the rollout's robot joints (the stand-in for the retargeted motion),
- ``obj_*`` and ``mano_*`` = the human reference (object pose, wrist pose, finger joints,
  fingertip distances),
- a one-hand clip parks the other hand in ``IDLE_POSE`` (1 m to its side, fingers open),
- velocities = smoothed finite differences.

Object models and hand MJCFs are linked (not copied) from the release, and the SDF grids / FPS
keypoints that ``MotionDataset`` would otherwise bake lazily on the CPU are prebaked on the GPU.
Usage:

    python tools/convert_hf_rollouts.py --hf-root <downloaded sanbens/Dexify> --out $DEXIFY_DATA_DIR
    python tools/convert_hf_rollouts.py --hf-root ... --out ... --datasets TACO --max-objects 64
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
import sys
import tarfile
import time
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
LEVELS = ("proximal", "distal", "tip")
JOINT_NAMES = [f"{f}_{k}" for f in FINGERS for k in LEVELS]
SIDES = ("right", "left")
# Slides of a parked hand are (world z, world y, -world x) offsets from the root body; fingers open.
IDLE_POSE = {"right": (0.2, -0.85, 0.0), "left": (0.2, 0.85, 0.0)}
MANIFEST = "manifests/xhand_train.json"


def _link(src: Path, dst: Path, directory: bool = False) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    target = src.resolve()
    if os.path.lexists(dst):
        if Path(os.path.realpath(dst)) != target:
            raise RuntimeError(f"{dst} exists but does not point at {target}")
        return
    os.symlink(target, dst, target_is_directory=directory)


def extract_objects(hf_root: Path) -> Path:
    """Extract every ``objects/<Dataset>.tar.gz`` into ``<hf_root>/extracted`` (flat)."""
    out = hf_root / "extracted"
    out.mkdir(parents=True, exist_ok=True)
    for archive in sorted((hf_root / "objects").glob("*.tar.gz")):
        marker = out / f".done_{archive.name}"
        if not marker.exists():
            with tarfile.open(archive, "r:gz") as tar:
                tar.extractall(out, filter="data")
            marker.touch()
    return out


def link_object(src: Path, dst: Path) -> None:
    """Lay one release object out as ``visual.obj`` + ``mjcf/{object.xml, meshes/}`` under ``dst`` (a real dir)."""
    dst.mkdir(parents=True, exist_ok=True)
    _link(src / "meshes" / "visual.obj", dst / "visual.obj")
    _link(src / "object.xml", dst / "mjcf" / "object.xml")
    _link(src / "meshes", dst / "mjcf" / "meshes", directory=True)


def link_hands(hf_root: Path, out: Path) -> None:
    src, dst = hf_root / "xhand" / "robot" / "xhand", out / "xhand_single"
    for side in SIDES:
        _link(src / f"xhand_{side}_env.xml", dst / f"xhand_{side}_env.xml")
        _link(src / f"xhand_{side}_env.xml", dst / f"xhand_{side}.xml")  # model read by HandKinematics
    _link(src / "meshes", dst / "meshes", directory=True)


def select_clips(hf_root: Path, dataset: str, max_objects: int, min_frames: int) -> dict[str, str]:
    """``clip_id -> object_id`` of the clips kept from ``dataset``, in metadata order."""
    with open(hf_root / "xhand" / "metadata.csv", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["dataset"] == dataset and int(r["num_frames"]) >= min_frames]
    if max_objects:
        keep = set(sorted({r["object_id"] for r in rows})[:max_objects])
        rows = [r for r in rows if r["object_id"] in keep]
    return {r["clip_id"]: r["object_id"] for r in rows}


def read_clips(hf_root: Path, dataset: str, objects: dict[str, str]) -> tuple[list[tuple[str, dict]], list[str]]:
    """The kept clips, each with its rollout (robot joints, support disks) and the reference it tracked."""
    import h5py

    def arr(ds, *path):
        return np.asarray(ds["/".join(path)][()], dtype=np.float32)

    clips = []
    with h5py.File(hf_root / "xhand" / "data" / f"{dataset}.h5", "r") as out, h5py.File(
        hf_root / "xhand" / "reference" / f"{dataset}.h5", "r"
    ) as ref:
        names = [n.decode() if isinstance(n, bytes) else str(n) for n in ref.attrs["joint_names"]]
        for clip_id, object_id in objects.items():
            g, r = out[clip_id], ref[clip_id]
            sides = {}
            for side in SIDES:
                if side in g and side in r:
                    sides[side] = {
                        "qpos": arr(g, side, "qpos"),
                        "wrist_pos": arr(r, side, "wrist_pos"),
                        "wrist_quat": arr(r, side, "wrist_quat"),
                        "joints": arr(r, side, "joints"),
                        "tips_distance": arr(r, side, "tips_distance"),
                    }
            clips.append(
                (
                    clip_id,
                    {
                        "object_id": object_id,
                        "object_pos": arr(r, "object_pos"),
                        "object_quat": arr(r, "object_quat"),
                        "support_disks": arr(g, "support_disks").reshape(-1, 5),
                        "sides": sides,
                    },
                )
            )
    return clips, names


def _smooth(x: np.ndarray) -> np.ndarray:
    from scipy.ndimage import gaussian_filter1d

    return gaussian_filter1d(x, sigma=2.0, axis=0, mode="nearest").astype(np.float32)


def _quat_to_mat(quat_wxyz: np.ndarray) -> np.ndarray:
    from scipy.spatial.transform import Rotation

    return Rotation.from_quat(np.roll(quat_wxyz, -1, axis=-1).astype(np.float64)).as_matrix().astype(np.float32)


def _velocity(x: np.ndarray, dt: float) -> np.ndarray:
    return _smooth(np.gradient(x, dt, axis=0))


def _angvel(quat_wxyz: np.ndarray, dt: float) -> np.ndarray:
    """World-frame angular velocity of a wxyz track: smoothed finite difference of relative rotations."""
    from scipy.spatial.transform import Rotation

    rot = Rotation.from_quat(np.roll(quat_wxyz, -1, axis=-1).astype(np.float64))
    w = (rot[1:] * rot[:-1].inv()).as_rotvec() / dt
    return _smooth(np.concatenate([w[:1], w], axis=0))


def idle_reference(hand, kins: dict[str, object]) -> dict[str, dict[str, np.ndarray]]:
    """The pose and constant reference of a parked hand: forward kinematics of ``IDLE_POSE``, at rest."""
    out = {}
    for side in SIDES:
        kin = kins[side]
        q = torch.tensor([IDLE_POSE[side] + (0.0,) * (hand.num_joints - 3)])
        wrist_p, wrist_R, _, _, _, tips = kin.full(q, torch.zeros(1, hand.num_joints))
        body_p = kin.forward(q)[0]
        body = lambda level, fi: body_p[:, kin.body_names.index(f"{side}_{hand.robot_levels[level][fi]}")]  # noqa: E731
        joints = torch.stack([x for fi in range(5) for x in (body("l1", fi), body("l2", fi), tips[:, fi])], 1)
        out[side] = {
            "q": q[0].numpy(),
            "joints": joints[0].numpy(),
            "wrist_pos": wrist_p[0].numpy(),
            "wrist_rot": wrist_R[0].numpy(),
            "wrist_vel": np.zeros(3, dtype=np.float32),
            "wrist_angvel": np.zeros(3, dtype=np.float32),
            "tips_distance": np.ones(5, dtype=np.float32),  # as manifest.to_bi
        }
    return out


def convert_dataset(
    dataset: str, clips: list[tuple[str, dict]], joint_names: list[str], hf_root: Path, out: Path, hand, idle, dt: float
) -> dict:
    """Write ``<out>/<dataset>/motion.pt``; object models are linked under ``<out>/<dataset>/objects``."""
    ext = extract_objects(hf_root)
    objects = sorted({c["object_id"] for _, c in clips})
    for oid in objects:
        link_object(ext / oid, out / dataset / "objects" / oid)
    cols = [joint_names.index(n) for n in JOINT_NAMES]
    nj = hand.num_joints

    frames: dict[str, list[np.ndarray]] = {}

    def put(key: str, value: np.ndarray) -> None:
        frames.setdefault(key, []).append(np.asarray(value, dtype=np.float32))

    lengths, active, disks = [], [], []
    for _, c in clips:
        T = len(c["object_pos"])
        q, qd, on = [], [], []
        for side in SIDES:
            s = c["sides"].get(side)  # a hand the clip does not use is parked, as in manifest.to_bi
            put(f"mano_{side}_joints", s["joints"][:, cols] if s else np.tile(idle[side]["joints"], (T, 1, 1)))
            put(f"mano_{side}_wrist_pos", s["wrist_pos"] if s else np.tile(idle[side]["wrist_pos"], (T, 1)))
            put(f"mano_{side}_wrist_rot", _quat_to_mat(s["wrist_quat"]) if s else np.tile(idle[side]["wrist_rot"], (T, 1, 1)))
            put(f"mano_{side}_wrist_vel", _velocity(s["wrist_pos"], dt) if s else np.zeros((T, 3)))
            put(f"mano_{side}_wrist_angvel", _angvel(s["wrist_quat"], dt) if s else np.zeros((T, 3)))
            put(f"tips_distance_{side}", s["tips_distance"] if s else np.ones((T, 5)))
            q.append(s["qpos"] if s else np.tile(idle[side]["q"], (T, 1)))
            qd.append(_velocity(s["qpos"], dt) if s else np.zeros((T, nj)))
            on.append(s is not None)
        put("joint_pos", np.concatenate(q, -1))
        put("joint_vel", np.concatenate(qd, -1))
        put("obj_right_pos", c["object_pos"])
        put("obj_right_rotmat", _quat_to_mat(c["object_quat"]))
        put("obj_right_vel", _velocity(c["object_pos"], dt))
        put("obj_right_angvel", _angvel(c["object_quat"], dt))
        lengths.append(T)
        active.append(on)
        disks.append(c["support_disks"])

    dirs = [f"objects/{o}" for o in objects]
    disk_table = np.zeros((len(clips), max((len(d) for d in disks), default=0), 5), dtype=np.float32)
    for i, d in enumerate(disks):
        disk_table[i, : len(d)] = d
    packed = {k: torch.from_numpy(np.concatenate(v, 0)) for k, v in frames.items()}
    packed.update(
        motion_num_frames=torch.tensor(lengths, dtype=torch.int64),
        length_starts=torch.tensor(np.concatenate([[0], np.cumsum(lengths)[:-1]]), dtype=torch.int64),
        motion_filename=[cid for cid, _ in clips],
        hand_active=torch.tensor(np.array(active), dtype=torch.bool),
        motion_object_slot_right=torch.tensor([objects.index(c["object_id"]) for _, c in clips], dtype=torch.int64),
        motion_object_slot_left=torch.tensor([objects.index(c["object_id"]) for _, c in clips], dtype=torch.int64),
        right_object_mesh_dirs=dirs,
        left_object_mesh_dirs=list(dirs),
        right_object_mesh_scales=[1.0] * len(objects),
        left_object_mesh_scales=[1.0] * len(objects),
        mano_right_joint_names=list(JOINT_NAMES),
        mano_left_joint_names=list(JOINT_NAMES),
        support_disks=torch.from_numpy(disk_table),
        ik_lag_shift=0,
    )
    torch.save(packed, out / dataset / "motion.pt")
    return {"objects": objects, "clips": len(clips), "frames": int(sum(lengths))}


def _prebake_one(obj_dir: str) -> None:
    """Bake the SDF grid (GPU) and FPS keypoints that MotionDataset would otherwise build lazily on the CPU."""
    from dexify.data.motion import object_keypoints
    from dexify.data.sdf_cache import SDF_EXTENT, SDF_N, _bake_object_sdf_grid

    object_keypoints(obj_dir)
    _bake_object_sdf_grid(os.path.join(obj_dir, "visual.obj"), 1.0, SDF_EXTENT, SDF_N, device="cuda:0")


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert the official Dexify release into the training data layout.")
    ap.add_argument("--hf-root", required=True, help="Downloaded sanbens/Dexify (xhand/, objects/)")
    ap.add_argument("--out", required=True, help="Output directory, used as DEXIFY_DATA_DIR")
    ap.add_argument("--datasets", nargs="*", default=None, help="Datasets to convert (default: every xhand/data/*.h5)")
    ap.add_argument("--max-objects", type=int, default=0, help="Keep only the first N objects of each dataset; 0 = all")
    ap.add_argument("--min-frames", type=int, default=10, help="Drop shorter clips")
    ap.add_argument("--prebake-workers", type=int, default=8, help="GPU SDF / FPS keypoint prebake processes; 0 disables")
    args = ap.parse_args()

    from dexify.core.kinematics import HandKinematics
    from dexify.robots import load_hand_spec

    hf_root, out = Path(args.hf_root).resolve(), Path(args.out).resolve()
    datasets = args.datasets or sorted(p.name[:-3] for p in (hf_root / "xhand" / "data").glob("*.h5"))
    hand = load_hand_spec("xhand")
    link_hands(hf_root, out)
    idle = idle_reference(hand, {s: HandKinematics(hand, side=s, device="cpu", data_dir=out) for s in SIDES})

    t0 = time.perf_counter()
    stats, obj_dirs = {}, []
    for ds in datasets:
        clips, names = read_clips(hf_root, ds, select_clips(hf_root, ds, args.max_objects, args.min_frames))
        missing = [n for n in JOINT_NAMES if n not in names]
        assert not missing, f"{ds}: reference joints lack {missing}"
        stats[ds] = convert_dataset(ds, clips, names, hf_root, out, hand, idle, hand.control_dt)
        obj_dirs += [str(out / ds / "objects" / o) for o in stats[ds]["objects"]]
        print(
            f"{ds}: {stats[ds]['clips']} clips, {stats[ds]['frames']} frames, {len(stats[ds]['objects'])} objects"
            f" ({time.perf_counter() - t0:.0f} s)",
            flush=True,
        )
    man = out / MANIFEST
    man.parent.mkdir(parents=True, exist_ok=True)
    man.write_text(json.dumps({"sources": [{"path": f"{ds}/motion.pt"} for ds in datasets]}, indent=2) + "\n")
    print(f"wrote {man}", flush=True)

    if args.prebake_workers and obj_dirs:
        with mp.get_context("spawn").Pool(min(args.prebake_workers, len(obj_dirs))) as pool:
            for _ in pool.imap_unordered(_prebake_one, obj_dirs):
                pass
        print(f"prebaked SDF grids / keypoints of {len(obj_dirs)} objects ({time.perf_counter() - t0:.0f} s)", flush=True)


if __name__ == "__main__":
    main()
