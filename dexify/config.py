"""Strongly-typed YAML configuration system for Dexify.

All runtime hyperparameters live in nested dataclasses serialized to/from YAML and stored
verbatim inside every checkpoint so evaluation stays consistent with training.
"""

from __future__ import annotations

import copy
import os
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def resolve_data_dir() -> Path:
    """Resolve the dataset root: DEXIFY_DATA_DIR > ./data."""
    env = os.environ.get("DEXIFY_DATA_DIR")
    if env:
        return Path(env)
    return REPO_ROOT / "data"


def resolve_log_dir() -> Path:
    env = os.environ.get("DEXIFY_LOG_DIR")
    return Path(env) if env else REPO_ROOT / "logs"


def resolve_path(path: str | Path, base: Path | None = None) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    if base is not None and (base / p).exists():
        return base / p
    if p.exists():
        return p
    if (REPO_ROOT / p).exists():
        return REPO_ROOT / p
    data_dir = resolve_data_dir()
    if (data_dir / p).exists():
        return data_dir / p
    if p.parts and p.parts[0] == "data" and (data_dir / Path(*p.parts[1:])).exists():
        return data_dir / Path(*p.parts[1:])
    return (base or REPO_ROOT) / p


@dataclass
class DataConfig:
    manifest: str = ""
    objects: str = "all"
    hands: str = "both"  # "right" | "both"
    bi_env_frac: float | None = 0.5
    single_alloc: str = "sqrt"  # "uniform" | "sqrt" | "frames"
    bi_alloc: str = "sqrt"
    min_envs_per_object: int = 16
    src_share: dict[str, float] = field(default_factory=dict)
    sdf_margin: float = 0.1
    lazy_sdf_objects: int = 4000
    resample_every: int = 1000
    use_obj_assets: bool = True


@dataclass
class WristConfig:
    gravcomp: float = 1.0
    bw_hz: float = 5.0
    zeta: float = 1.0
    effort: float = 100.0
    torque: float = 12.0
    limit: tuple[float, float, float, float] | None = (3.0, 20.0, 6.0, 50.0)  # v, a, w, alpha
    lpf_hz: float | None = None
    rot_scale: float | None = None


@dataclass
class FingerConfig:
    effort: str = "real*1.5"  # "mjcf" | "real" | "real*<k>"
    lpf_hz: float | None = 8.0
    dyn: str = ""  # e.g. "spec:5"
    dr_scale: float = 0.0  # per-world gain/damping randomization factor


@dataclass
class PhysicsDRConfig:
    mass_scale: float = 1.0
    fric_abs: tuple[float, ...] | None = None  # (h_lo, h_hi, o_lo, o_hi, d_lo, d_hi, roll)
    solref_range: tuple[float, float] | None = None
    every_iters: int = 100


@dataclass
class SimConfig:
    backend: str = "mjwarp"
    num_envs: int = 4096
    sim_dt: float = 1.0 / 240.0
    decimation: int = 4
    condim: int = 3
    cone: str = "elliptic"  # "pyramidal" | "elliptic"
    impratio: float = 10.0
    solver_iterations: int = 100
    ls_iterations: int = 50
    njmax: int = 800
    # Convex geom pairs per world that MuJoCo-Warp's GJK/EPA and multi-CCD scratch holds for one physics
    # step (UniLab backend). unisim sizes it like the contact capacity, 200 per world, which reserves
    # 33 GiB at 4096 worlds for these objects; the busiest step has about 25.
    nccdmax: int = 64
    solref: tuple[float, float] | None = None  # optional MuJoCo (timeconst, dampratio) override
    disk_static: bool = True
    wrist: WristConfig = field(default_factory=WristConfig)
    finger: FingerConfig = field(default_factory=FingerConfig)
    dr: PhysicsDRConfig = field(default_factory=PhysicsDRConfig)


@dataclass
class ObsConfig:
    hist: int = 10
    goal_frames: int = 10
    hand_flag: bool = True
    mirror: bool = True
    mirror_kc: bool = True
    gravity_fix: bool = True
    inv_heading: bool = True
    idle_mask_critic: bool = True
    noise_collect: float = 1.0
    noise_imag: float = 1.0
    wrist_target: str = "mano"  # "mano" | "robot"
    tip_target: str = "mano"


@dataclass
class PolicyConfig:
    type: str = "pnet"
    share_hands: bool = True
    pnet_ckpt: bool = True
    # The same for the goal encoder and the decoders: the policy update's CUDA graph pool shrinks by about
    # 5 GiB at 4 096 environments, for about 5 % more time per iteration (the backward recomputes them).
    mlp_ckpt: bool = False
    enc_hidden: tuple[int, ...] = (2048, 1024, 512, 256)
    dec_hidden: tuple[int, ...] = (2048, 1024, 512, 256)
    z_dim: int = 32
    action_chunk: int = 1


@dataclass
class WorldModelConfig:
    type: str = "contact_mlp"
    hidden: tuple[int, ...] = (2048, 2048, 2048)
    obj_repr: str = "geo"  # "geo" | "embed"
    obj_dim: int = 16
    obj_enc_once: bool = True
    geom: bool = True
    links: bool = True
    scene: str = "sdfd"  # "disk" | "sdfd"
    no_assist: bool = True


@dataclass
class CriticConfig:
    hidden: tuple[int, ...] = (256, 128)
    trim: bool = True
    scene: str = "disk"


@dataclass
class ModelConfig:
    policy: PolicyConfig = field(default_factory=PolicyConfig)
    world_model: WorldModelConfig = field(default_factory=WorldModelConfig)
    critic: CriticConfig = field(default_factory=CriticConfig)


@dataclass
class RewardConfig:
    obj_pcd: float = 1.0
    obj_pcd_scale: float = 10.0
    obj_pcd_sigma: float = 0.0548
    pcd_topk: int = 3
    squared_err: bool = True
    obj_rot: float = 2.0
    obj_rot_scale: float = 1.0
    obj_vel: float = 1.0
    obj_vel_sigma: float = 0.2
    obj_angvel_sigma: float = 1.5
    wrist_pos: float = 0.15
    wrist_rot: float = 0.15
    wrist_pos_scale: float = 10.0
    wrist_rot_scale: float = 3.0
    wrist_vel: float = 1.0
    wrist_vel_sigma: float = 0.15
    wrist_angvel_sigma: float = 1.0
    tip_pos: float = 0.3
    tip_pos_scale: float = 20.0
    tip_pos_sigma: float = 0.0387
    tip_dist_bound: float = 0.3
    tip_dist_bound_sigma: float = 0.01
    joint_bc: float = 0.3
    joint_bc_scale: float = 500.0
    action_l2: float = -0.01
    action_rate: float = -0.1
    wrist_rate: float = -10.0
    action_jerk: float = -3.0
    # Termination thresholds
    obj_drop_margin: float = 0.10
    tip_diverge_thresh: float = 0.20
    tip_grace_steps: int = 15
    pcd_early_reset: float = 0.6
    pcd_early_reset_interval: int = 5
    soft_pcd_temp: float = 0.02
    max_lin_vel: float = 100.0
    max_ang_vel: float = 200.0
    max_joint_vel: float = 200.0


@dataclass
class AlgoConfig:
    iterations: int = 40000
    buffer_steps: int = 1000
    utd: float = 0.6
    horizon: int = 24
    wm_window: int = 8
    wm_batches: int = 16
    wm_batch_size: int = 2048
    pi_batch_size: int = 4096
    critic_real: int = 2048
    critic_real_len: int = 16
    critic_real_recent: int = 200
    critic_epochs: int = 5
    critic_minibatches: int = 4
    warmup_steps: int = 64
    wm_only_iters: int = 200
    lr: float = 2.0e-4
    lr_decay_iters: int = 250000
    gamma: float = 0.99
    lam: float = 0.95
    ema: float = 0.9995
    gn_spike: float = 10.0
    action_noise: float = 0.1
    noise_blocks: tuple[float, ...] = (0.0, 0.2, 0.4, 0.6)
    noise_rho: float = 0.8
    noise_real_max: float = 0.2
    finger_noise_scale: float = 2.2
    amp: str = "bf16"  # "bf16" | "fp32"
    compile: bool = True
    wm_compile_mode: str = "reduce-overhead"
    # torch.compile mode of the imagination step (the policy gradient through the world model)
    imag_compile_mode: str = "default"
    # Fixed-shape collect step on backends that support it (masked reset, no host read per step).
    fast_step: bool = True
    # Explicit CUDA graphs for the collect step and the WM / policy / critic updates: torch.compile in
    # default mode, fused capturable Adam with a device learning rate, no host read per iteration.
    cuda_graphs: bool = True
    ckpt_every: int = 2000
    log_every: int = 50
    seed: int = 0


@dataclass
class TrainConfig:
    hand: str = "configs/hands/xhand.yaml"
    data: DataConfig = field(default_factory=DataConfig)
    sim: SimConfig = field(default_factory=SimConfig)
    obs: ObsConfig = field(default_factory=ObsConfig)
    models: ModelConfig = field(default_factory=ModelConfig)
    rewards: RewardConfig = field(default_factory=RewardConfig)
    algo: AlgoConfig = field(default_factory=AlgoConfig)
    log_dir: str = "logs/default"
    extras: dict[str, Any] = field(default_factory=dict)  # extension-specific config payload

    def to_dict(self) -> dict[str, Any]:
        return _tuples_to_lists(asdict(self))

    def save_yaml(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("w", encoding="utf-8") as f:
            yaml.safe_dump(self.to_dict(), f, sort_keys=False)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> TrainConfig:
        return _from_dict(cls, raw)


def _tuples_to_lists(obj: Any) -> Any:
    if isinstance(obj, tuple):
        return [_tuples_to_lists(x) for x in obj]
    if isinstance(obj, list):
        return [_tuples_to_lists(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _tuples_to_lists(v) for k, v in obj.items()}
    return obj


def _coerce_value(val: Any, default_val: Any, type_str: str = "") -> Any:
    if val is None:
        return None
    if isinstance(default_val, bool):
        return bool(val)
    if (isinstance(default_val, float) or "float" in type_str and "tuple" not in type_str and "dict" not in type_str) and isinstance(val, (int, str)):
        return float(val)
    if isinstance(default_val, int) and isinstance(val, str):
        return int(val)
    if (isinstance(default_val, tuple) or "tuple[" in type_str) and isinstance(val, list):
        return tuple(val)
    if is_dataclass(default_val) and isinstance(val, dict):
        return _from_dict(type(default_val), val)
    return val


def _from_dict(cls: type, raw: dict[str, Any]) -> Any:
    defaults = cls()
    known = {f.name for f in fields(cls)}
    unknown = set(raw.keys()) - known
    if unknown:
        raise KeyError(f"Unknown config fields for {cls.__name__}: {sorted(unknown)}")
    kwargs: dict[str, Any] = {}
    for f in fields(cls):
        if f.name not in raw:
            continue
        default_val = getattr(defaults, f.name)
        val = raw[f.name]
        if is_dataclass(default_val) and isinstance(val, dict):
            kwargs[f.name] = _from_dict(type(default_val), val)
        else:
            kwargs[f.name] = _coerce_value(val, default_val, str(f.type))
    return cls(**kwargs)


def apply_overrides(cfg: TrainConfig, overrides: list[str]) -> TrainConfig:
    """Apply dot-notation overrides like 'algo.lr=1e-4' or 'sim.num_envs=1024'."""
    raw = cfg.to_dict()
    for item in overrides:
        if "=" not in item:
            raise ValueError(f"Override must be key=value, got {item!r}")
        key, val_s = item.split("=", 1)
        val = yaml.safe_load(val_s)
        parts = key.split(".")
        cur = raw
        for p in parts[:-1]:
            if p not in cur or not isinstance(cur[p], dict):
                raise KeyError(f"Invalid override path {key!r} at {p!r}")
            cur = cur[p]
        if parts[-1] not in cur:
            raise KeyError(f"Unknown override key {key!r}")
        cur[parts[-1]] = val
    return TrainConfig.from_dict(raw)


def load_config(path: str | Path, overrides: list[str] | None = None) -> TrainConfig:
    p = resolve_path(path)
    with p.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f) or {}
    cfg = TrainConfig.from_dict(copy.deepcopy(raw))
    if overrides:
        cfg = apply_overrides(cfg, overrides)
    return cfg
