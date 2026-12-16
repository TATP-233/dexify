"""UniLab (unisim) + MuJoCo-Warp simulation backend adapter (HandSpec-aware, pure MJCF).

No IsaacLab / USD / Newton imports: builds a self-contained MuJoCo XML scene directly from
`HandSpec` MJCFs and `MotionDataset.obj_dirs` convex parts, launches `unilab`'s batched
`mjwarp` backend, and shares all tracking / LPF / reward / bin-sampling logic via
`BaseTrackingBackend`.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import math
import os
import re
import tempfile
import warnings
import xml.etree.ElementTree as ET
from contextlib import AbstractContextManager, contextmanager
from pathlib import Path
from typing import Any, ClassVar

import mujoco
import numpy as np
import torch

from ..config import SimConfig
from ..core.rotations import mat_to_quat, mv3, quat_to_mat
from ..data.inertial import object_inertial
from ..data.motion import MotionDataset
from ..mdp.obs import DexMDP
from ..registry import REGISTRY
from ..robots.spec import HandSpec
from .base import DISK_FRICTION, DISK_HEIGHT, DISK_RADII, BaseTrackingBackend

OBJ_BODY = "object"
OBJ_FREEJOINT = "object_freejoint"
PLACEHOLDER_MESH = "slot_placeholder"
PLACEHOLDER_FILE = "_slot_placeholder.obj"
PLACEHOLDER_PARK_POS = np.array([0.0, 0.0, -50.0], dtype=np.float32)
DISK_PARK_Z = -10.0
DISK_SUFFIXES = "abcdefghijklmnopqrstuvwxyz"
_TILED_FIELDS = ("geom_dataid", "geom_pos", "geom_quat")


def _fmt(values) -> str:
    arr = np.atleast_1d(np.asarray(values, dtype=np.float64))
    return " ".join(f"{float(v):.8g}" for v in arr)


def _placeholder_obj_text(edge: float = 1e-3) -> str:
    s = edge / math.sqrt(2.0)
    return (
        f"v {s:.8g} {s:.8g} {s:.8g}\n"
        f"v {s:.8g} {-s:.8g} {-s:.8g}\n"
        f"v {-s:.8g} {s:.8g} {-s:.8g}\n"
        f"v {-s:.8g} {-s:.8g} {s:.8g}\n"
        "f 1 3 2\nf 1 2 4\nf 1 4 3\nf 2 3 4\n"
    )


def _full_mass_matrix(model, data) -> np.ndarray:
    M = np.zeros((model.nv, model.nv), dtype=np.float64)
    try:
        mujoco.mj_fullM(model, data, M)  # mujoco >= 3.2 / 4
    except TypeError:
        mujoco.mj_fullM(model, M, data.qM)  # mujoco <= 3.1
    return M


def _discover_convex_parts(obj_dir: Path) -> list[Path]:
    """Locate convex decomposition part meshes for one object directory."""
    convex_dir = obj_dir / "convex"
    if convex_dir.is_dir():
        parts = sorted(
            [p for p in convex_dir.iterdir() if p.suffix.lower() in (".obj", ".stl")],
            key=lambda p: (int(m.group(0)) if (m := re.search(r"\d+", p.stem)) else 0, p.name),
        )
        if parts:
            return parts
    mjcf_meshes = obj_dir / "mjcf" / "meshes"
    if mjcf_meshes.is_dir():
        parts = sorted(
            [p for p in mjcf_meshes.iterdir() if p.stem.startswith("convex_") and p.suffix.lower() in (".obj", ".stl")],
            key=lambda p: (int(m.group(0)) if (m := re.search(r"\d+", p.stem)) else 0, p.name),
        )
        if parts:
            return parts
    vis = obj_dir / "visual.obj"
    if vis.is_file():
        return [vis]
    raise FileNotFoundError(f"No convex or visual mesh found in {obj_dir}")


def _object_mass_props(obj_dir: Path) -> tuple[float, np.ndarray, np.ndarray, np.ndarray]:
    """Return MuJoCo principal-frame (mass, ipos (3,), iquat (4,) wxyz, inertia (3,))."""
    xml = obj_dir / "mjcf" / "object.xml"
    if xml.is_file():
        m = mujoco.MjModel.from_xml_path(str(xml))
        return (
            float(m.body_mass[1]),
            np.asarray(m.body_ipos[1], dtype=np.float32).copy(),
            np.asarray(m.body_iquat[1], dtype=np.float32).copy(),
            np.asarray(m.body_inertia[1], dtype=np.float32).copy(),
        )
    mass, com, I3 = object_inertial(str(obj_dir))
    eigvals, eigvecs = np.linalg.eigh(np.asarray(I3, dtype=np.float64))
    if np.linalg.det(eigvecs) < 0:
        eigvecs[:, 0] *= -1.0
    quat = mat_to_quat(torch.as_tensor(eigvecs, dtype=torch.float32).unsqueeze(0))[0].numpy()
    return float(mass), np.asarray(com, dtype=np.float32), quat.astype(np.float32), np.maximum(eigvals, 1e-9).astype(np.float32)


def _materialise_defaults(root: ET.Element, hand_root: ET.Element) -> None:
    top = root.find("default")
    if top is None:
        return
    for kind in ("joint", "geom", "site"):
        default = top.find(kind)
        if default is None:
            continue
        for elem in hand_root.iter(kind):
            for k, v in default.attrib.items():
                elem.attrib.setdefault(k, v)


def _extract_hand_xml(
    hand: HandSpec,
    side: str,
    sim_cfg: SimConfig,
    data_dir: Path | None,
) -> tuple[ET.Element, list[dict[str, str]], list[dict[str, str]], list[str]]:
    """Parse a HandSpec's env MJCF and apply configured wrist/finger physics directly."""
    xml_path = hand.env_xml_path(side, data_dir).resolve()
    tree = ET.parse(xml_path)
    root = tree.getroot()
    compiler = root.find("compiler")
    meshdir_rel = compiler.attrib.get("meshdir", "") if compiler is not None else ""
    mesh_base = (xml_path.parent / meshdir_rel).resolve()

    worldbody = root.find("worldbody")
    assert worldbody is not None
    bodies = worldbody.findall("body")
    if len(bodies) != 1:
        raise ValueError(f"{xml_path}: expected 1 root body, found {len(bodies)}")
    hand_root = bodies[0]
    _materialise_defaults(root, hand_root)
    body_names = [b.attrib["name"] for b in hand_root.iter("body")]

    # Gravity compensation on every hand link
    if sim_cfg.wrist.gravcomp > 0:
        for b in hand_root.iter("body"):
            b.set("gravcomp", _fmt(sim_cfg.wrist.gravcomp))

    # Resolve hand meshes to absolute paths (zero file copies needed)
    asset = root.find("asset")
    meshes: list[dict[str, str]] = []
    if asset is not None:
        for elem in asset.findall("mesh"):
            att = dict(elem.attrib)
            if "file" in att:
                att["file"] = str((mesh_base / att["file"]).resolve())
            meshes.append(att)

    # Compute wrist bandwidth PD gains and finger dynamics/effort from MJCF
    mj = mujoco.MjModel.from_xml_path(str(xml_path))
    dj = mujoco.MjData(mj)
    mujoco.mj_forward(mj, dj)
    M = _full_mass_matrix(mj, dj)
    jnames = hand.joint_names(side)
    wrist_names = set(jnames[:6])

    wrist_kp = wrist_kv = None
    if sim_cfg.wrist.bw_hz > 0:
        zeta = sim_cfg.wrist.zeta
        c = 1.0 - 2.0 * zeta**2
        wn = 2.0 * math.pi * sim_cfg.wrist.bw_hz / math.sqrt(c + math.sqrt(c * c + 1.0))
        dofs = [int(mj.jnt_dofadr[mujoco.mj_name2id(mj, mujoco.mjtObj.mjOBJ_JOINT, n)]) for n in jnames[:6]]
        inert = np.array([M[d, d] for d in dofs], dtype=np.float64)
        passive = np.array([mj.dof_damping[d] for d in dofs], dtype=np.float64)
        wrist_kp = inert * wn**2
        wrist_kv = np.maximum(2.0 * zeta * np.sqrt(wrist_kp * inert) - passive, 0.0)

    finger_eff: dict[str, float] = {}
    if sim_cfg.finger.effort and sim_cfg.finger.effort != "mjcf":
        spec = sim_cfg.finger.effort
        if spec == "real" or spec.startswith("real*"):
            k = float(spec.split("*")[1]) if "*" in spec else 1.0
            lims = [k * x for x in hand.finger_effort_real]
        else:
            lims = [float(spec)] * hand.num_finger
        finger_eff = dict(zip(jnames[6:], lims))

    finger_dyn_kp = finger_dyn_kv = finger_dyn_arm = None
    finger_dyn_damp: dict[str, float] = {}
    if sim_cfg.finger.dyn and sim_cfg.finger.dyn != "mjcf":
        spec = sim_cfg.finger.dyn
        if spec == "spec" or spec.startswith("spec:"):
            finger_dyn_kp = float(spec.split(":")[1]) if ":" in spec else 3.0
            finger_dyn_kv, finger_dyn_arm = 0.01, 0.001
            vmax = [8.63 if e > 1.0 else 14.38 for e in hand.finger_effort_real]
            finger_dyn_damp = dict(zip(jnames[6:], [e / v for e, v in zip(hand.finger_effort_real, vmax)]))
        else:
            kp_f, kv_f, arm_f, d_f = (float(x) for x in spec.split(","))
            finger_dyn_kp, finger_dyn_kv, finger_dyn_arm = kp_f, kv_f, arm_f
            finger_dyn_damp = {n: d_f for n in jnames[6:]}

        for j_elem in hand_root.iter("joint"):
            jn = j_elem.attrib.get("name", "")
            if jn in finger_dyn_damp:
                j_elem.set("armature", _fmt(finger_dyn_arm))
                j_elem.set("damping", _fmt(finger_dyn_damp[jn]))

    # Extract and tune actuators
    default_top = root.find("default")
    default_gen = default_top.find("general") if default_top is not None else None
    actuators: list[dict[str, str]] = []
    act_root = root.find("actuator")
    assert act_root is not None
    for elem in act_root:
        att = dict(elem.attrib)
        if default_gen is not None:
            for k, v in default_gen.attrib.items():
                att.setdefault(k, v)
        jn = att["joint"]
        j_idx = jnames.index(jn) if jn in jnames else -1
        if jn in wrist_names:
            if wrist_kp is not None and wrist_kv is not None:
                att["gainprm"] = _fmt([wrist_kp[j_idx], *([0.0] * 9)])
                att["biasprm"] = _fmt([0.0, -wrist_kp[j_idx], -wrist_kv[j_idx], *([0.0] * 7)])
            lim = sim_cfg.wrist.effort if (j_idx < 3 and sim_cfg.wrist.effort > 0) else (
                sim_cfg.wrist.torque if (j_idx >= 3 and sim_cfg.wrist.torque > 0) else (
                    sim_cfg.wrist.effort if sim_cfg.wrist.effort > 0 else 0.0
                )
            )
            if lim > 0:
                att["forcerange"] = _fmt([-lim, lim])
        else:
            if j_idx in hand.mimic:
                att["gainprm"] = _fmt([0.0] * 10)
                att["biasprm"] = _fmt([0.0] * 10)
            elif finger_dyn_kp is not None and finger_dyn_kv is not None:
                att["gainprm"] = _fmt([finger_dyn_kp, *([0.0] * 9)])
                att["biasprm"] = _fmt([0.0, -finger_dyn_kp, -finger_dyn_kv, *([0.0] * 7)])
            if jn in finger_eff:
                att["forcerange"] = _fmt([-finger_eff[jn], finger_eff[jn]])
        att.setdefault("biastype", "affine")
        att.setdefault("forcelimited", "true")
        att.setdefault("name", jn)
        actuators.append(att)

    return hand_root, meshes, actuators, body_names


@contextmanager
def _ccd_scratch_rows(nccdmax: int):
    """Make the MuJoCo-Warp data unisim creates hold ``nccdmax`` rows of convex-pair scratch per world.

    MuJoCo-Warp sizes the GJK/EPA and multi-CCD scratch of a physics step by ``naccdmax``, the number of
    convex geom pairs over all worlds, and unisim leaves that at the contact capacity (200 per world).
    The Dexify objects have polygons with hundreds of vertices, so a row is 42 KB: 33 GiB at 4096 worlds,
    reserved for good once the step is recorded into its CUDA graph, for about 25 pairs per world in the
    busiest step. unisim's factory has no argument for the budget, so it goes into ``make_data`` for the
    duration of the backend's construction. A step with more pairs than rows drops the rest and sets the
    CCD overflow bit, which ``raise_if_invalid`` reports.
    """
    if nccdmax <= 0:
        yield
        return
    import mujoco_warp

    make_data = mujoco_warp.make_data
    if "nccdmax" not in inspect.signature(make_data).parameters:
        yield
        return

    def make_data_with_budget(*args, **kwargs):
        kwargs["nccdmax"] = nccdmax
        return make_data(*args, **kwargs)

    mujoco_warp.make_data = make_data_with_budget
    try:
        yield
    finally:
        mujoco_warp.make_data = make_data


def _disk_body_names(n_per_radius: int) -> tuple[str, ...]:
    names = []
    for r in DISK_RADII:
        tag = f"r{int(round(r * 100)):02d}"
        names.extend(f"disk_{tag}_{DISK_SUFFIXES[k]}" for k in range(n_per_radius))
    return tuple(names)


def _build_unilab_scene(
    hand: HandSpec,
    hands: tuple[str, ...],
    sim_cfg: SimConfig,
    motion: MotionDataset,
    active_slots: list[int],
    data_dir: Path | None,
) -> tuple[Path, int, dict[int, list[str]], list[str], tuple[str, ...]]:
    """Generate and cache a self-contained MuJoCo XML scene for UniLab mjwarp."""
    slot_parts: dict[int, list[Path]] = {s: _discover_convex_parts(Path(motion.obj_dirs[s])) for s in active_slots}
    max_parts = max(1, max(len(ps) for ps in slot_parts.values()))
    used_disks = (motion.support_disks[..., 3] > 0).any(0)
    n_disks_slot = int(used_disks.nonzero().max()) + 1 if used_disks.any() else 0
    n_per_radius = max(1, min(len(DISK_SUFFIXES), max(2, n_disks_slot)))
    disk_names = _disk_body_names(n_per_radius)

    sig_parts = [
        hand.name,
        ",".join(hands),
        str(sim_cfg),
        str(n_per_radius),
        "|".join(f"{s}:{','.join(str(p) for p in slot_parts[s])}" for s in active_slots),
    ]
    key = hashlib.sha1("\n".join(sig_parts).encode()).hexdigest()[:16]
    scene_dir = Path(tempfile.gettempdir()) / "dexify_unilab_scenes" / key
    scene_dir.mkdir(parents=True, exist_ok=True)
    placeholder_path = scene_dir / PLACEHOLDER_FILE
    if not placeholder_path.is_file():
        placeholder_path.write_text(_placeholder_obj_text(), encoding="utf-8")

    root = ET.Element("mujoco", {"model": f"dexify_{hand.name}"})
    ET.SubElement(root, "compiler", {"angle": "radian"})
    ET.SubElement(
        root,
        "option",
        {
            "timestep": _fmt(sim_cfg.sim_dt),
            "integrator": "implicitfast",
            "cone": sim_cfg.cone,
            "impratio": _fmt(sim_cfg.impratio),
            "iterations": str(int(sim_cfg.solver_iterations)),
            "ls_iterations": str(int(sim_cfg.ls_iterations)),
        },
    )

    asset = ET.SubElement(root, "asset")
    worldbody = ET.SubElement(root, "worldbody")
    actuator = ET.SubElement(root, "actuator")

    hand_body_lists: list[str] = []
    seen_meshes: set[str] = set()
    for side in hands:
        h_root, h_meshes, h_acts, h_bodies = _extract_hand_xml(hand, side, sim_cfg, data_dir)
        hand_body_lists.extend(h_bodies)
        for m_att in h_meshes:
            mn = m_att["name"]
            if mn not in seen_meshes:
                seen_meshes.add(mn)
                ET.SubElement(asset, "mesh", m_att)
        worldbody.append(h_root)
        for a_att in h_acts:
            ET.SubElement(actuator, "general", a_att)

    # Placeholder + object convex part catalog meshes (inertia="convex" builds hulls without authored geoms)
    ET.SubElement(
        asset,
        "mesh",
        {"name": PLACEHOLDER_MESH, "file": str(placeholder_path.resolve()), "inertia": "convex"},
    )
    slot_mesh_names: dict[int, list[str]] = {}
    for s in active_slots:
        mnames = []
        for k, p in enumerate(slot_parts[s]):
            mn = f"obj_s{s}_p{k}"
            ET.SubElement(asset, "mesh", {"name": mn, "file": str(p.resolve()), "inertia": "convex"})
            mnames.append(mn)
        slot_mesh_names[s] = mnames

    # Free-joint object body with `max_parts` collision geom slots
    obj_body = ET.SubElement(worldbody, "body", {"name": OBJ_BODY, "pos": "0 0 1", "simple": "false"})
    ET.SubElement(obj_body, "freejoint", {"name": OBJ_FREEJOINT})
    ET.SubElement(obj_body, "inertial", {"pos": "0 0 0", "mass": "0.1", "diaginertia": "1e-4 1e-4 1e-4"})
    for k in range(max_parts):
        ET.SubElement(
            obj_body,
            "geom",
            {
                "name": f"object_part_{k}",
                "type": "mesh",
                "mesh": PLACEHOLDER_MESH,
                "pos": _fmt(PLACEHOLDER_PARK_POS),
                "contype": "2",
                "conaffinity": "3",
                "condim": str(int(sim_cfg.condim)),
                "friction": "2 0.05 0.05",
            },
        )

    # Mocap support disks
    for r in DISK_RADII:
        tag = f"r{int(round(r * 100)):02d}"
        for k in range(n_per_radius):
            dname = f"disk_{tag}_{DISK_SUFFIXES[k]}"
            db = ET.SubElement(worldbody, "body", {"name": dname, "mocap": "true", "pos": f"0 0 {DISK_PARK_Z}"})
            ET.SubElement(
                db,
                "geom",
                {
                    "name": f"{dname}_geom",
                    "type": "cylinder",
                    "size": f"{r:.4g} {DISK_HEIGHT / 2:.4g}",
                    "contype": "1",
                    "conaffinity": "3",
                    "condim": str(int(sim_cfg.condim)),
                    "friction": f"{DISK_FRICTION} 0.005 0.0001",
                },
            )

    # Keyframe "home" required by UniLab SceneCfg
    nq_hands = hand.num_joints * len(hands)
    home_q = np.concatenate([np.zeros(nq_hands), [0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0]])
    kf = ET.SubElement(root, "keyframe")
    ET.SubElement(kf, "key", {"name": "home", "qpos": _fmt(home_q)})

    scene_xml = scene_dir / "scene.xml"
    ET.indent(root, space="  ")
    scene_xml.write_text(ET.tostring(root, encoding="unicode"), encoding="utf-8")
    return scene_xml, max_parts, slot_mesh_names, hand_body_lists, disk_names


class UniLabMJWarpBackend(BaseTrackingBackend):
    """Batched HandSpec + rigid-object simulator on UniLab (`unisim` + MuJoCo-Warp 4)."""

    fast_reset = True  # set_state_tensor_mask resets selected worlds from device tensors, capturable
    # MuJoCo-Warp overflow bits whose capacity the configuration sets, with what was exceeded. A set bit
    # means the simulator dropped the excess in that world; the iteration limits and the EPA horizon are
    # routine and stay out of this.
    _CAPACITY_OVERFLOW: ClassVar[dict[str, str]] = {
        "CCD": "the number of convex geom pairs a physics step holds (sim.nccdmax, per world)",
        "NEFC": "the number of constraint rows (sim.njmax, per world)",
        "NJMAX_NNZ": "the constraint Jacobian (sim.njmax, per world)",
        "BROADPHASE": "the contact capacity (200 per world)",
        "NARROWPHASE": "the contact capacity (200 per world)",
    }

    @classmethod
    def add_cli_args(cls, parser: argparse.ArgumentParser) -> None:
        if not any("--device" in a.option_strings for a in parser._actions):
            parser.add_argument("--device", default="cuda:0", help="CUDA device for UniLab mjwarp")

    @classmethod
    @contextmanager
    def launch(
        cls,
        sim_cfg: SimConfig,
        cli_args: Any = None,
        *,
        use_obj_assets: bool = True,
        device: str = "cuda:0",
    ) -> AbstractContextManager[Any]:
        import warp as wp

        dev = torch.device(device)
        if dev.type != "cuda":
            raise RuntimeError(f"UniLab mjwarp backend requires CUDA, got {dev}")
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        torch.cuda.set_device(idx)
        wp.init()
        wp.set_device(f"cuda:{idx}")
        yield torch.device("cuda", idx)

    @classmethod
    def create(
        cls,
        launch_ctx: Any,
        sim_cfg: SimConfig,
        num_envs: int,
        motion: MotionDataset,
        mdp: DexMDP,
        obj_slot: int | torch.Tensor,
        *,
        use_obj_assets: bool = True,
        gamma: float = 0.99,
        eval_mode: bool = False,
        env_clip_type: torch.Tensor | None = None,
        data_dir: Path | None = None,
    ) -> UniLabMJWarpBackend:
        dev = launch_ctx if launch_ctx is not None else torch.device("cuda:0")
        return cls(
            sim_cfg,
            num_envs,
            motion,
            mdp,
            obj_slot=obj_slot,
            device=dev,
            gamma=gamma,
            eval_mode=eval_mode,
            env_clip_type=env_clip_type,
            data_dir=data_dir,
        )

    def __init__(
        self,
        sim_cfg: SimConfig,
        num_envs: int,
        motion: MotionDataset,
        mdp: DexMDP,
        obj_slot: int | torch.Tensor,
        *,
        device: str | torch.device = "cuda:0",
        gamma: float = 0.99,
        eval_mode: bool = False,
        env_clip_type: torch.Tensor | None = None,
        data_dir: Path | None = None,
    ) -> None:
        import warp as wp
        from unilab.base.backend_factory import create_backend
        from unilab.base.entity import EntityCfg
        from unilab.base.scene import SceneCfg

        self._init_tracking_state(
            sim_cfg,
            num_envs,
            motion,
            mdp,
            obj_slot,
            device=device,
            gamma=gamma,
            eval_mode=eval_mode,
            env_clip_type=env_clip_type,
        )
        self._data_dir = data_dir

        # Determine which object slots to compile into the catalog
        if eval_mode:
            active_slots = sorted(set(self.env_slot.tolist()))
        else:
            active_slots = list(range(len(motion.obj_dirs)))
        self._active_slots = active_slots

        scene_xml, K, slot_mesh_names, _, disk_names = _build_unilab_scene(
            self.hand, self.hands, sim_cfg, motion, active_slots, data_dir
        )
        self._scene_xml = scene_xml
        self._K = K
        self._disk_body_names = disk_names

        # Build UniLab SceneCfg entities from HandSpec
        entities: dict[str, Any] = {}
        first_root_body = None
        for side in self.hands:
            hm = mujoco.MjModel.from_xml_path(str(self.hand.env_xml_path(side, data_dir)))
            bnames = tuple(mujoco.mj_id2name(hm, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(1, hm.nbody))
            if first_root_body is None:
                first_root_body = bnames[0]
            jnames = tuple(self.hand.joint_names(side))
            entities[f"{side}_hand"] = EntityCfg(
                root_body_name=bnames[0],
                joint_names=jnames,
                actuator_names=jnames,
                body_names=bnames,
                site_names=(self.hand.palm_site(side), *self.hand.tip_sites(side)),
            )
        entities["object"] = EntityCfg(root_body_name=OBJ_BODY, body_names=(OBJ_BODY,))
        scene_cfg = SceneCfg(model_file=str(scene_xml), entities=entities, default_keyframe_name="home")

        with _ccd_scratch_rows(int(sim_cfg.nccdmax)):
            self.backend = create_backend(
                "mjwarp",
                scene_cfg,
                int(num_envs),
                float(sim_cfg.sim_dt),
                body_state_required=True,
                base_name=first_root_body,
                mjwarp_nconmax=200,
                mjwarp_njmax=int(sim_cfg.njmax),
                mjwarp_overflow_check_interval=0,
            )
        self._cpu_model = self.backend._cpu_model
        self._mjw_model = self.backend.model

        # Tile shared geom/actuator/dof arrays for per-world objects and full physics DR
        self._tile_model_fields(
            (
                "geom_dataid",
                "geom_pos",
                "geom_quat",
                "geom_friction",
                "geom_solref",
                "actuator_gainprm",
                "actuator_biasprm",
                "dof_damping",
            )
        )

        # Resolve joint/actuator/geom layout from compiled CPU model
        self._resolve_layout(slot_mesh_names)
        self._mass_mult = torch.ones(self.N, 1, device=self.device)

        # Device state views and packed reset transaction
        views = self.backend.get_state_views(("qpos", "qvel", "ctrl"))
        self._qpos, self._qvel, self._ctrl = views["qpos"], views["qvel"], views["ctrl"]
        self._all_rows = torch.arange(self.N, dtype=torch.int64, device=self.device)
        self._reset_tx = self.backend.bind_packed_reset(device=self.device)
        home_q = torch.zeros(self._cpu_model.nq, dtype=torch.float32, device=self.device)
        home_q[-5] = 1.0  # obj_z = 1.0
        home_q[-4] = 1.0  # obj_qw = 1.0
        self._reset_tx.set_state_default(home_q.contiguous(), torch.zeros(self._cpu_model.nv, dtype=torch.float32, device=self.device))

        self._disk_park = torch.tensor([0.0, 0.0, DISK_PARK_Z, 1.0, 0.0, 0.0, 0.0], device=self.device)
        self._disk_poses = self._disk_park.view(1, 1, 7).repeat(self.N, len(self._disk_body_names), 1)
        self._disk_radii = torch.tensor(DISK_RADII, device=self.device)
        self._disk_bucket = torch.tensor(
            [DISK_RADII.index(int(n.split("_")[1][1:]) / 100.0) for n in self._disk_body_names],
            dtype=torch.long,
            device=self.device,
        )
        self._overflow = wp.to_torch(self.backend._device_data.overflow).view(self.N)
        from mujoco_warp._src.types import OverflowType

        self._capacity_overflow = {int(getattr(OverflowType, name)): what for name, what in self._CAPACITY_OVERFLOW.items()}
        self._capacity_overflow_reported: set[int] = set()

        # Configure nominal / randomized friction & DR
        self._configure_physics()
        self.reset(torch.arange(self.N, device=self.device))
        self.refresh()

    def _tile_model_fields(self, fields: tuple[str, ...]) -> None:
        import warp as wp

        changed = False
        for field in fields:
            arr = getattr(self._mjw_model, field, None)
            if arr is None or arr.shape[0] == self.N:
                continue
            if arr.shape[0] != 1:
                continue
            host = np.asarray(arr.numpy())
            tiled = np.ascontiguousarray(np.broadcast_to(host, (self.N, *host.shape[1:])))
            repl = wp.array(shape=(self.N, *arr.shape[1:]), dtype=arr.dtype, device=arr.device)
            repl.assign(tiled)
            setattr(self._mjw_model, field, repl)
            changed = True
        if changed and self.N > 1:
            self.backend._initialize_cuda_graphs(self._mjw_model.geom_rbound.device)

    def _resolve_layout(self, slot_mesh_names: dict[int, list[str]]) -> None:
        m = self._cpu_model
        # Joint qpos / dof indices in canonical [right_0..J-1, left_0..J-1] order
        all_jnames = [n for side in self.hands for n in self.hand.joint_names(side)]
        qadr, dadr = [], []
        for n in all_jnames:
            jid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n)
            assert jid >= 0, f"Joint {n!r} missing from UniLab scene"
            qadr.append(int(m.jnt_qposadr[jid]))
            dadr.append(int(m.jnt_dofadr[jid]))
        self._qadr = torch.tensor(qadr, dtype=torch.long, device=self.device)
        self._dadr = torch.tensor(dadr, dtype=torch.long, device=self.device)

        fj_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, OBJ_FREEJOINT)
        self._obj_qadr = int(m.jnt_qposadr[fj_id])
        self._obj_dadr = int(m.jnt_dofadr[fj_id])
        self._obj_body = int(mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, OBJ_BODY))

        # Actuator -> canonical joint index map & finger actuator/dof indices for dr_finger
        jmap = {n: i for i, n in enumerate(all_jnames)}
        act_j = [jmap[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, int(m.actuator_trnid[a, 0]))] for a in range(m.nu)]
        self._act_joint = torch.tensor(act_j, dtype=torch.long, device=self.device)
        finger_act = [a for a, j in enumerate(act_j) if (j % self.nj_hand) >= 6 and (j % self.nj_hand) not in self.hand.mimic]
        finger_dof = [int(self._dadr[j].item()) for j in range(self.nj) if (j % self.nj_hand) >= 6]
        self._finger_act_ids = torch.tensor(finger_act, dtype=torch.long, device=self.device)
        self._finger_dof_ids = torch.tensor(finger_dof, dtype=torch.long, device=self.device)
        self._finger_kp0 = self._mjw_view("actuator_gainprm")[0, self._finger_act_ids, 0].clone()
        self._finger_damp0 = self._mjw_view("dof_damping")[0, self._finger_dof_ids].clone()

        # Active part geom ids
        self._part_geoms = torch.tensor(
            [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"object_part_{k}") for k in range(self._K)],
            dtype=torch.long,
            device=self.device,
        )

        # Extract mesh bounds & pose constants directly from compiled CPU model
        n_slots = len(self.motion.obj_dirs)
        ph_id = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MESH, PLACEHOLDER_MESH)
        T_did = np.full((n_slots, self._K), ph_id, dtype=np.int32)
        T_rb = np.zeros((n_slots, self._K), dtype=np.float32)
        T_aabb = np.zeros((n_slots, self._K, 2, 3), dtype=np.float32)
        T_pos = np.broadcast_to(PLACEHOLDER_PARK_POS, (n_slots, self._K, 3)).copy()
        T_quat = np.zeros((n_slots, self._K, 4), dtype=np.float32)
        T_quat[..., 0] = 1.0

        def _mesh_const(mid: int):
            v = np.asarray(m.mesh_vert[int(m.mesh_vertadr[mid]) : int(m.mesh_vertadr[mid]) + int(m.mesh_vertnum[mid])], dtype=np.float64)
            rb = float(np.sqrt((np.abs(v).max(axis=0) ** 2).sum()))
            aabb = np.stack([(v.min(0) + v.max(0)) / 2.0, (v.max(0) - v.min(0)) / 2.0], axis=0).astype(np.float32)
            return rb, aabb, np.asarray(m.mesh_pos[mid], dtype=np.float32), np.asarray(m.mesh_quat[mid], dtype=np.float32)

        ph_rb, ph_aabb, _, _ = _mesh_const(ph_id)
        T_rb[:] = ph_rb
        T_aabb[:] = ph_aabb

        mass = np.full((n_slots, 1), 0.1, dtype=np.float32)
        ipos = np.zeros((n_slots, 1, 3), dtype=np.float32)
        iquat = np.zeros((n_slots, 1, 4), dtype=np.float32)
        iquat[..., 0] = 1.0
        inertia = np.full((n_slots, 1, 3), 1e-4, dtype=np.float32)

        for s, mnames in slot_mesh_names.items():
            for k, mn in enumerate(mnames):
                mid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_MESH, mn)
                rb, aabb, pos, quat = _mesh_const(mid)
                T_did[s, k], T_rb[s, k], T_aabb[s, k], T_pos[s, k], T_quat[s, k] = mid, rb, aabb, pos, quat
            ms, cp, iq, ine = _object_mass_props(Path(self.motion.obj_dirs[s]))
            mass[s, 0], ipos[s, 0], iquat[s, 0], inertia[s, 0] = ms, cp, iq, ine

        self._T_did = torch.as_tensor(T_did, device=self.device)
        self._T_rb = torch.as_tensor(T_rb, device=self.device)
        self._T_aabb = torch.as_tensor(T_aabb, device=self.device)
        self._T_pos = torch.as_tensor(T_pos, device=self.device)
        self._T_quat = torch.as_tensor(T_quat, device=self.device)
        self._mass_fields = {
            "body_mass": torch.as_tensor(mass, device=self.device),
            "body_ipos": torch.as_tensor(ipos, device=self.device),
            "body_iquat": torch.as_tensor(iquat, device=self.device),
            "body_inertia": torch.as_tensor(inertia, device=self.device),
        }

        # Geom classification for contact detection and friction DR
        g_flags = np.zeros(m.ngeom, dtype=np.int64)  # 0=hand, 1=disk, 2=object
        disk_b = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, dn) for dn in self._disk_body_names}
        pad_mask, link_mask, disk_mask, obj_mask = [], [], [], []
        for gi in range(m.ngeom):
            gname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, gi) or ""
            bid = int(m.geom_bodyid[gi])
            bname = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, bid) or ""
            is_obj = bid == self._obj_body
            is_disk = bid in disk_b
            is_hand = (not is_obj) and (not is_disk) and bid > 0
            is_pad = is_hand and (bool(re.search(r"tip", gname)) or bool(re.search(r"tip", bname)))
            g_flags[gi] = 2 if is_obj else (1 if is_disk else 0)
            pad_mask.append(is_pad)
            link_mask.append(is_hand and not is_pad)
            disk_mask.append(is_disk)
            obj_mask.append(is_obj)
        self._geom_flags = torch.as_tensor(g_flags, device=self.device)
        self._pad_geoms = torch.tensor(pad_mask, dtype=torch.bool, device=self.device)
        self._link_geoms = torch.tensor(link_mask, dtype=torch.bool, device=self.device)
        self._disk_geoms = torch.tensor(disk_mask, dtype=torch.bool, device=self.device)
        self._obj_geoms = torch.tensor(obj_mask, dtype=torch.bool, device=self.device)

    def _mjw_view(self, field: str) -> torch.Tensor:
        import warp as wp

        return wp.to_torch(getattr(self._mjw_model, field))

    def _write_friction(self, f_pad: torch.Tensor, f_link: torch.Tensor, f_disk: torch.Tensor, f_obj: float) -> None:
        fric = self._mjw_view("geom_friction")  # (N, ngeom, 3)
        if self._pad_geoms.any():
            fric[:, self._pad_geoms, 0] = f_pad.unsqueeze(-1)
        if self._link_geoms.any():
            fric[:, self._link_geoms, 0] = f_link.unsqueeze(-1)
        if self._disk_geoms.any():
            fric[:, self._disk_geoms, 0] = f_disk.unsqueeze(-1)
        if self._obj_geoms.any():
            fric[:, self._obj_geoms, 0] = f_obj
        self.xi[:, 0] = f_pad

    def _configure_physics(self) -> None:
        dr = self.cfg.dr
        if self.eval_mode:
            if dr.fric_abs is not None:
                a = dr.fric_abs
                one = torch.ones(self.N, device=self.device)
                self._write_friction(0.5 * (a[0] + a[1]) * one, 0.5 * (a[2] + a[3]) * one, 0.5 * (a[4] + a[5]) * one, a[6])
        else:
            self.randomize_physics()

    def _scaled_mass_fields(self) -> dict[str, torch.Tensor]:
        out = {}
        for field, tab in self._mass_fields.items():
            val = tab[self.env_slot]
            if field == "body_mass":
                val = val * self._mass_mult
            elif field == "body_inertia":
                val = val * self._mass_mult.unsqueeze(-1)
            out[field] = val.contiguous()
        return out

    def randomize_physics(self) -> None:
        if self.eval_mode:
            return
        dr = self.cfg.dr
        nj = self.nj_hand
        if self.cfg.finger.dr_scale > 1.0 and len(self._finger_act_ids) > 0:
            u_kp = torch.rand(self.N, device=self.device) * 2.0 - 1.0
            u_d = torch.rand(self.N, device=self.device) * 2.0 - 1.0
            lk = math.log(self.cfg.finger.dr_scale)
            kp = self._finger_kp0.unsqueeze(0) * (u_kp * lk).exp().unsqueeze(-1)
            damp = self._finger_damp0.unsqueeze(0) * (u_d * lk).exp().unsqueeze(-1)
            self._mjw_view("actuator_gainprm")[:, self._finger_act_ids, 0] = kp
            self._mjw_view("actuator_biasprm")[:, self._finger_act_ids, 1] = -kp
            self._mjw_view("dof_damping")[:, self._finger_dof_ids] = damp
            self.xi[:, 2 + nj] = 0.05 * u_kp
        if dr.fric_abs is not None:
            a = dr.fric_abs
            U = lambda lo, hi: lo + (hi - lo) * torch.rand(self.N, device=self.device)
            self._write_friction(U(a[0], a[1]), U(a[2], a[3]), U(a[4], a[5]), a[6])
        if dr.solref_range is not None:
            l0, l1 = math.log(dr.solref_range[0]), math.log(dr.solref_range[1])
            u = torch.rand(self.N, device=self.device)
            tc = (l0 + (l1 - l0) * u).exp()
            self._mjw_view("geom_solref")[..., 0] = tc.view(-1, 1)
            self.xi[:, 3 + nj] = 0.05 * (2.0 * u - 1.0)
        if dr.mass_scale > 1.0:
            lm = (torch.rand(self.N, device=self.device) * 2.0 - 1.0) * math.log(dr.mass_scale)
            self._mass_mult = lm.exp().unsqueeze(-1)
            self.xi[:, 1 + nj] = lm
            # Commit updated object mass/inertia rows while preserving current state & mocap disks
            if getattr(self, "_initialized", False):
                mask = torch.ones(self.N, dtype=torch.bool, device=self.device)
                tx = self._reset_tx
                tx.discard()
                tx.begin_state_mask(mask)
                tx.write_state_mask(mask, qpos_values=self._qpos.clone().contiguous(), qvel_values=self._qvel.clone().contiguous())
                for field, val in self._scaled_mass_fields().items():
                    tx.write_model_field_mask(field, mask, val, columns=[self._obj_body])
                for i, dname in enumerate(self._disk_body_names):
                    tx.write_mocap_pose(dname, self._all_rows, self._disk_poses[:, i].contiguous())
                tx.commit_mask(mask)
                tx.raise_for_verdict()

    def _assign_object_geoms(self, env_ids: torch.Tensor) -> None:
        slots = self.env_slot[env_ids]
        w = env_ids.unsqueeze(1)
        p = self._part_geoms.unsqueeze(0)
        self._mjw_view("geom_dataid")[w, p] = self._T_did[slots]
        self._mjw_view("geom_rbound")[w, p] = self._T_rb[slots]
        self._mjw_view("geom_aabb")[w, p] = self._T_aabb[slots]
        self._mjw_view("geom_pos")[w, p] = self._T_pos[slots]
        self._mjw_view("geom_quat")[w, p] = self._T_quat[slots]

    def _compute_disk_poses(self, clip_ids: torch.Tensor) -> torch.Tensor:
        disks = self.motion.support_disks[clip_ids]  # (B, n_slots, 4): x, y, z_top, r
        B = len(clip_ids)
        count = len(self._disk_body_names)
        bodies = torch.arange(count, device=self.device)
        poses = self._disk_park.view(1, 1, 7).expand(B, count, 7).clone()
        free = torch.ones(B, count, dtype=torch.bool, device=self.device)
        used = disks[..., 3] > 0
        placed = torch.zeros_like(used)
        bucket = (disks[..., 3].unsqueeze(2) > self._disk_radii - 1e-6).sum(2).clamp(max=len(DISK_RADII) - 1)
        for exact in (True, False):
            for s in range(disks.shape[1]):
                d = disks[:, s]
                same = free & (self._disk_bucket.unsqueeze(0) == bucket[:, s].unsqueeze(1))
                pick = same.long().argmax(1)
                cost = (self._disk_bucket.unsqueeze(0) - bucket[:, s].unsqueeze(1)).abs() + (~free).long() * (count + 1)
                body = torch.where(same.any(1), pick, cost.argmin(1))
                take = used[:, s] & ~placed[:, s] & free.any(1)
                if exact:
                    take = take & same.any(1)
                pose = torch.stack(
                    [
                        d[:, 0],
                        d[:, 1],
                        d[:, 2] - DISK_HEIGHT / 2.0,
                        torch.ones(B, device=self.device),
                        torch.zeros(B, device=self.device),
                        torch.zeros(B, device=self.device),
                        torch.zeros(B, device=self.device),
                    ],
                    dim=1,
                )
                hit = take.unsqueeze(1) & (body.unsqueeze(1) == bodies.unsqueeze(0))
                poses = torch.where(hit.unsqueeze(2), pose.unsqueeze(1), poses)
                free = free & ~hit
                placed[:, s] = placed[:, s] | take
        return poses

    def state(self) -> tuple[torch.Tensor, ...]:
        q = self._qpos[:, self._qadr].clone()
        qd = self._qvel[:, self._dadr].clone()
        oqa, oda = self._obj_qadr, self._obj_dadr
        obj_p = self._qpos[:, oqa : oqa + 3].clone()
        obj_quat = self._qpos[:, oqa + 3 : oqa + 7]
        obj_R = quat_to_mat(obj_quat)
        obj_v = self._qvel[:, oda : oda + 3].clone()
        # MuJoCo free joint angular velocity is in the body frame -> world frame
        obj_w = mv3(obj_R, self._qvel[:, oda + 3 : oda + 6])
        return (q, qd, obj_p, obj_R, obj_v, obj_w)

    def reset(self, env_ids: torch.Tensor, frames: torch.Tensor | None = None) -> None:
        if len(env_ids) == 0:
            return
        m = self.motion
        if frames is None:
            frames, bins = self.sample_frames(env_ids)
        else:
            bins = m.frame_bin[frames]
        q = torch.clamp(m.q[frames].clone(), self.mdp.q_lo, self.mdp.q_hi)
        qd = m.qd[frames].clone()
        obj_p = m.obj_p[frames]
        obj_R = m.obj_R[frames]
        obj_quat = mat_to_quat(obj_R)
        obj_v = m.obj_v[frames]
        obj_w_body = mv3(obj_R.transpose(-1, -2), m.obj_w[frames])

        mask = torch.zeros(self.N, dtype=torch.bool, device=self.device)
        mask[env_ids] = True
        qpos = self._qpos.clone()
        qvel = self._qvel.clone()
        qpos[env_ids.unsqueeze(1), self._qadr.unsqueeze(0)] = q
        qvel[env_ids.unsqueeze(1), self._dadr.unsqueeze(0)] = qd
        oqa, oda = self._obj_qadr, self._obj_dadr
        qpos[env_ids, oqa : oqa + 3] = obj_p
        qpos[env_ids, oqa + 3 : oqa + 7] = obj_quat
        qvel[env_ids, oda : oda + 3] = obj_v
        qvel[env_ids, oda + 3 : oda + 6] = obj_w_body

        self._assign_object_geoms(env_ids)
        new_disks = self._compute_disk_poses(m.clip_id[frames])
        self._disk_poses[env_ids] = new_disks

        tx = self._reset_tx
        tx.discard()
        tx.begin_state_mask(mask)
        tx.write_state_mask(mask, qpos_values=qpos.contiguous(), qvel_values=qvel.contiguous())
        for field, val in self._scaled_mass_fields().items():
            tx.write_model_field_mask(field, mask, val, columns=[self._obj_body])
        for i, dname in enumerate(self._disk_body_names):
            tx.write_mocap_pose(dname, self._all_rows, self._disk_poses[:, i].contiguous())
        tx.commit_mask(mask)
        tx.raise_for_verdict()
        self._initialized = True

        # Hold reset joint positions as PD target
        ctrl_reset = q.index_select(1, self._act_joint)
        self._ctrl[env_ids] = ctrl_reset
        self._overflow.masked_fill_(mask, False)
        self._reset_tracking_buffers(env_ids, frames, bins)

    # ---- Fast step (dexify.sim.fast_step): masked reset of the ended worlds, nothing read on the host ----

    def build_reset_tables(self) -> None:
        """Support-disk poses of every motion bin: one ``_compute_disk_poses`` over all clips instead
        of one per reset, gathered by the masked reset (one parked scratch row for padded draws)."""
        import warp as wp

        poses = self._compute_disk_poses(self.motion.bin_clip)
        self._bin_disk_poses = torch.cat((poses, self._disk_park.view(1, 1, 7).expand(1, poses.shape[1], 7)), 0)
        self._mocap_pos = wp.to_torch(self.backend._device_data.mocap_pos)
        self._mocap_quat = wp.to_torch(self.backend._device_data.mocap_quat)
        self._disk_mocap = torch.tensor(
            [int(self._cpu_model.body_mocapid[mujoco.mj_name2id(self._cpu_model, mujoco.mjtObj.mjOBJ_BODY, n)]) for n in self._disk_body_names],
            dtype=torch.long,
            device=self.device,
        )

    def reset_worlds(self, done: torch.Tensor, frames: torch.Tensor, bins: torch.Tensor) -> None:
        """Assemble the reset payload of ``frames`` for every environment and commit it behind ``done``."""
        t = self._tab
        qpos, qvel = self._qpos.clone(), self._qvel.clone()
        qpos[:, self._qadr] = t["q"][frames]
        qvel[:, self._dadr] = t["qd"][frames]
        oqa, oda = self._obj_qadr, self._obj_dadr
        qpos[:, oqa : oqa + 3] = t["obj_p"][frames]
        qpos[:, oqa + 3 : oqa + 7] = t["obj_quat"][frames]
        qvel[:, oda : oda + 3] = t["obj_v"][frames]
        qvel[:, oda + 3 : oda + 6] = t["obj_w_body"][frames]
        ctrl = t["q"][frames].index_select(1, self._act_joint)  # hold the reset joint positions
        self.commit_reset(done, qpos, qvel, ctrl, self._bin_disk_poses[bins])

    def commit_reset(self, mask, qpos, qvel, ctrl, disk_poses) -> None:
        """Reset the worlds selected by ``mask`` without a host read, so a CUDA graph can replay it.

        The packed transaction of ``reset`` restages the object mass of every world, recomputes the
        derived constants, replays a full forward and mirrors the mocap poses to the host on each call.
        None of that is needed when an episode restarts on the same object: the state write keeps the
        other worlds, the next step reads the new disk poses, and the slow path rereads ``_disk_poses``.
        """
        self.backend.set_state_tensor_mask(mask, qpos, qvel, None, full_refresh=False)
        keep = ~mask.reshape(self.N, 1, 1)
        self._mocap_pos[:, self._disk_mocap] = torch.where(keep, self._mocap_pos[:, self._disk_mocap], disk_poses[..., :3])
        self._mocap_quat[:, self._disk_mocap] = torch.where(keep, self._mocap_quat[:, self._disk_mocap], disk_poses[..., 3:])
        self._disk_poses.copy_(torch.where(keep, self._disk_poses, disk_poses))
        self._ctrl.copy_(torch.where(mask.unsqueeze(1), ctrl, self._ctrl))
        self._overflow.masked_fill_(mask, False)

    def simulate(self, ctrl: torch.Tensor) -> None:
        """Advance one control step from ``ctrl`` (the uncaptured middle of the fast step)."""
        res = self.backend.step_tensor(ctrl, int(self.cfg.decimation))
        comp = res.get("completion") if isinstance(res, dict) else None
        if comp is not None:
            comp.wait_before_read(torch.cuda.current_stream(self.device))

    def control(self) -> torch.Tensor:
        """Actuator order of the PD targets of ``prepare_action``."""
        return self.last_target.index_select(1, self._act_joint).contiguous()

    def raise_if_invalid(self) -> None:
        """The base check, then the capacity overflows of the simulator: contacts, constraint rows or
        convex pairs beyond what their arrays hold are dropped, and only a bit per world records it."""
        super().raise_if_invalid()
        self._report_capacity_overflow()

    def _report_capacity_overflow(self) -> None:
        seen = int(torch.bitwise_and(self._overflow, sum(self._capacity_overflow)).amax().item())
        for bit, what in self._capacity_overflow.items():
            if seen & bit and bit not in self._capacity_overflow_reported:
                self._capacity_overflow_reported.add(bit)
                warnings.warn(
                    f"MuJoCo-Warp overflow: some world exceeded {what} and the excess was dropped.", RuntimeWarning, stacklevel=3
                )

    def reassign_objects(self, obj_slot: torch.Tensor, env_clip_type: torch.Tensor | None = None) -> None:
        self.env_slot = torch.as_tensor(obj_slot, dtype=torch.long, device=self.device).expand(self.N).clone()
        self._set_groups(env_clip_type)
        self.reset(torch.arange(self.N, device=self.device))
        self.refresh()
        if getattr(self, "_fast_ready", False):
            self._build_sampler()

    def refresh(self) -> None:
        return None

    def _hand_object_contact(self) -> torch.Tensor:
        import warp as wp

        data = self.backend._device_data
        c = data.contact
        nacon = int(wp.to_torch(data.nacon).reshape(-1)[0].item())
        out = torch.zeros(self.N, dtype=torch.bool, device=self.device)
        if nacon <= 0:
            return out
        w = wp.to_torch(c.worldid)[:nacon].long()
        g = wp.to_torch(c.geom)[:nacon].long()
        valid = (w >= 0) & (w < self.N) & (g >= 0).all(1)
        if not bool(valid.any()):
            return out
        fl = self._geom_flags[g[valid]]
        ho = ((fl[:, 0] == 2) & (fl[:, 1] == 0)) | ((fl[:, 0] == 0) & (fl[:, 1] == 2))
        if bool(ho.any()):
            out[w[valid][ho]] = True
        return out

    def step(self, a: torch.Tensor) -> dict[str, Any]:
        S = self.state()
        f, xi, a_prev, a_prev2, ep_step = (
            self.f.clone(),
            self.xi.clone(),
            self.a_prev.clone(),
            self.a_prev2.clone(),
            self.ep_step.clone(),
        )
        a_used, target, first = self._apply_action_filter(a, a_prev, a_prev2, f, ep_step)
        self.simulate(target.index_select(1, self._act_joint).contiguous())
        contact = self._hand_object_contact()
        S1 = self.state()
        return self._finalize_step(S, S1, a_used, first, a_prev, a_prev2, f, xi, ep_step, contact)

    def close(self) -> None:
        if hasattr(self, "backend") and self.backend is not None:
            self.backend.close()


for _alias in ("unilab", "unilab_mjwarp"):
    REGISTRY.register("sim", _alias)(UniLabMJWarpBackend)

__all__ = ["UniLabMJWarpBackend"]
