# Dexify: Dexterous Hand–Object Retargeting Made Easy with a Differentiable World Model

[![Dexify project website](static/project-badge.svg)](https://sanbens.github.io/dexify/) [![Paper on arXiv: 2611.41056](static/arxiv-badge.svg)](https://arxiv.org/abs/2611.41056) [![Dexify dataset on Hugging Face](static/dataset-badge.svg)](https://huggingface.co/datasets/sanbens/Dexify)

Dexify converts human hand–object interactions into physically feasible robot-hand trajectories with a differentiable world model.

![Dexify retargets recorded human hand–object interactions to robot hands.](static/web/paper-teaser.png)

## Overview

- **Differentiable Contact World Model & Dyna-BPTT (`dexify/algo/dyna_bptt.py`, `dexify/models/`)**: learns a contact-aware rigid-body + hand dynamics model over compact object SDF features and trains a PointNet-conditioned policy via imagined backpropagation through time (BPTT) with real + imagined GAE critic targets.
- **Data-Driven Multi-Hand Support (`configs/hands/`)**: supports **XHAND** (18 DoF), **Sharpa Wave** (28 DoF), and **Inspire** (18 DoF with mimic coupling) under a single unified codebase via `HandSpec` YAML files, including virtual left-hand mirroring for shared bimanual policies.
- **Self-Contained Checkpoints & Typed Configs (`dexify/config.py`)**: every run is configured via strongly-typed YAML dataclasses and saved verbatim inside each checkpoint so evaluation reproduces training settings without manual flags.
- **Pluggable Dual Simulation Backends (`dexify/sim/`)**: core training, MDP, models, and evaluation have zero simulator imports and communicate through the `SimBackend` protocol. Ships with both **Isaac Lab 3 + Newton / MuJoCo-Warp** (`--backend isaaclab`) and **UniLab + MuJoCo-Warp** (`--backend unilab`, pure MJCF with no IsaacLab/USD dependency), plus custom backends via `REGISTRY["sim"]`.

## Repository Layout

```text
dexify/
├── configs/
│   ├── hands/              # HandSpec YAMLs (xhand, sharpa, inspire)
│   └── train/              # Paper training recipes (dexify_v1_*.yaml)
├── dexify/
│   ├── algo/               # Dyna-BPTT trainer, EMA, checkpoint I/O
│   ├── core/               # Kinematics, rotations, replay buffer, SimState, NN ops
│   ├── data/               # Manifest & MotionDataset loader, lazy SDF cache, EnvSampler
│   ├── eval/               # Closed-loop evaluator (SR_MT, SR@1.0 obj, SPIDER)
│   ├── mdp/                # Unified 1-/2-hand observations, features, actions, rewards
│   ├── models/             # ContactWorldModel, PointNetPolicy, PrivilegedCritic
│   ├── robots/             # Data-driven HandSpec loader
│   └── sim/                # SimBackend protocol & IsaacLab / UniLab MJWarp adapters
├── scripts/
│   ├── train.py            # Training entry point
│   └── eval.py             # Evaluation & rollout recording entry point
└── tests/                  # Standalone unit & end-to-end smoke tests
```

## Installation

1. **Install a supported GPU simulation backend**: either **Isaac Lab 3 (with Newton / MuJoCo-Warp)** per the [Isaac Lab documentation](https://isaac-sim.github.io/IsaacLab/) or **UniLab (`unisim` + MuJoCo-Warp)** for pure-MJCF simulation without USD/IsaacLab. For UniLab install the pinned release (unilab 1.7.0 with unisim-core 2.11 and MuJoCo-Warp 4.1; the same versions are declared as the project extra `[unilab]`) into an environment whose CUDA build of torch is from 2.9 to 2.14:

```bash
pip install "unilab[mjwarp,mujoco]==1.7.0"
```

2. **Install `dexify`** in editable mode inside your environment:

```bash
pip install --no-deps --no-build-isolation -e .
```

> **Note:** Core CPU/PyTorch modules and all unit tests run without Isaac Lab or UniLab installed (`torch`, `numpy`, `pyyaml`, `mujoco`, `trimesh`, `scipy`, and `warp-lang` for on-the-fly SDF baking). Either Isaac Lab 3 or UniLab is required for GPU physics rollouts in `scripts/train.py` and `scripts/eval.py`.

## Data & Asset Directory Layout

Download the dataset from [Hugging Face (`sanbens/Dexify`)](https://huggingface.co/datasets/sanbens/Dexify) and set `DEXIFY_DATA_DIR=/path/to/data` (defaults to `./data`). Expected structure:

```text
$DEXIFY_DATA_DIR/
├── xhand_single/           # xhand_{right,left}[_env].xml & xhand_env_usd/
├── sharpa_single/          # sharpa_{right,left}[_env].xml & sharpa_env_usd/
├── inspire_single/         # inspire_{right,left}[_env].xml & inspire_env_usd/
├── manifests/
│   ├── xhand_train.json    # Multi-source training manifest (or direct motion.pt)
│   └── sharpa_train.json
└── <dataset_name>/
    ├── <hand>/motion.pt    # Retargeted hand-object reference trajectories
    └── object_union/
        └── <object_id>/
            ├── visual.obj          # Surface mesh (used for FPS keypoints & SDF baking)
            └── mjcf/
                ├── object.xml      # Rigid-body inertial & collision XML
                └── meshes/         # Convex decomposition parts
```

The Hugging Face release stores, per clip, the policy rollout and the human reference it tracked; the
`motion.pt` files above are built from them:

```bash
python tools/convert_hf_rollouts.py --hf-root /path/to/sanbens/Dexify --out $DEXIFY_DATA_DIR
```

Object signed-distance grids (`.sdf_cache/` / `.sdf_pack/`) and FPS surface keypoints (`.kp_cache/`) are computed and cached automatically on first load.

## Training

```bash
export DEXIFY_DATA_DIR=/path/to/data

# Train Dexify v1 on XHAND with IsaacLab or UniLab (same code & config, switch via --backend)
python scripts/train.py --config configs/train/dexify_v1_xhand.yaml --backend isaaclab
python scripts/train.py --config configs/train/dexify_v1_xhand.yaml --backend unilab

# Train on Sharpa Wave or Inspire
python scripts/train.py --config configs/train/dexify_v1_sharpa.yaml
python scripts/train.py --config configs/train/dexify_v1_inspire.yaml

# Override any config field from the command line
python scripts/train.py --config configs/train/dexify_v1_xhand.yaml \
    --override data.manifest=/path/to/motion.pt sim.num_envs=2048 algo.lr=1e-4

# Resume from the latest checkpoint in log_dir
python scripts/train.py --config configs/train/dexify_v1_xhand.yaml --resume auto

# Warm-start finetuning from an existing checkpoint (fresh iteration=0 & optimizers)
python scripts/train.py --config configs/train/dexify_v1_xhand.yaml --init_ckpt /path/to/ckpt.pt
```

### Fast training path

Two switches, on by default, remove the host from the training loop:

- `algo.fast_step` — the collector of the UniLab backend (`--backend unilab`) runs as one fixed-shape pass
  over all environments: the outcome of every world, the reset of the ended ones and the buffer write,
  with no host read per step. Ended worlds restart through the simulator's `set_state_tensor_mask`
  instead of a packed reset (no mass restaging, no `forward` replay, no host mirror refresh), drawing
  their start frame from per-object tables instead of dense masks. The step is two CUDA graphs around
  the physics step, which the simulator keeps on its own graphs (`dexify/sim/fast_step.py`).
- `algo.cuda_graphs` — the world-model epoch, the policy gradient and the critic fit each record into
  a CUDA graph after a few eager iterations, with fused capturable Adam reading a device-resident
  learning rate; the log lines read the values of the latest iteration from the device once per period,
  as the eager path reports them, and the only host read of an iteration is the gradient norm that
  decides the policy step (`dexify/core/cuda_graphs.py`).
  This path runs `torch.compile` in default mode.

Smaller pieces are shared by both paths: the wrist limiter solves its 3x3 systems by Cramer's rule
instead of `torch.linalg.solve` (no cuSOLVER call, no error check on the host), the cumprod backward
of the imagination rollout no longer synchronizes, the running normalizers never read their count on
the host, and the reset-frame sampler is rejection-free. Set either switch to `false` for the previous
eager path; checkpoints are interchangeable, and a capture that fails keeps running eagerly with a
warning.

`torch.compile` is back on the default configuration (`algo.compile: true`), which is what makes
these paths GPU-bound: with the Triton 3.8 of torch 2.14 its LLVM backend used to abort the process on
some fused pointwise kernel of the hand kinematics whenever it contracted multiply-adds (`Cannot
BITCAST between types of different sizes`), so the trainer has inductor generate its Triton kernels
without the contraction (`dexify/core/compile.py`); each operation then rounds on its own, as the
eager ops do.

On that path the iteration is GPU-bound, so the remaining gains came from GPU work that repeated:

- the object encoder of the world model embeds every object slot once per batch; with a lazy SDF
  table larger than the object set (`lazy_sdf_objects: 4000` for the 1,280 objects of Dexify) it used
  to embed the padded rows of that table too, three quarters of them one slot again;
- the critic inputs of an imagination rollout and of the real windows are extracted in one batch
  each instead of one call per step: the same features in far fewer launches;
- the reset-frame sampler gathers the softmax weight of every bin from where it sits in its table
  instead of scattering the padded table, whose padding all landed on one address.

### Device memory

The paper recipe (4 096 environments) holds about 46 GiB on one card with the UniLab backend, in three
parts:

- **Simulator scratch, 11.5 GiB.** For every convex geom pair a physics step may check, MuJoCo-Warp keeps
  a row of GJK/EPA and multi-CCD scratch; the convex parts of the Dexify objects have polygons with up to
  354 vertices, which makes a row 42 KB. unisim sizes it like the contact capacity, 200 pairs per world
  (33 GiB here, kept for good once the step is recorded into its CUDA graph), while the busiest step has
  about 25 pairs per world. `sim.nccdmax` sets the budget (64 per world; `0` keeps unisim's). A step
  with more pairs drops the extra ones, and the next log line warns (`MuJoCo-Warp overflow`).
- **The policy update's CUDA graph pool, 17 GiB:** the saved activations of the 24-step imagined rollout
  at `algo.pi_batch_size` 4096; it scales with that batch size and with `algo.horizon`. With
  `models.policy.mlp_ckpt` the backward recomputes the policy's MLPs instead of keeping their activations
  for every step: 5 GiB less, 5 % more time per iteration.
- **Resident data, 11.5 GiB:** the SDF grids of the resident objects (3.5 GiB for the 1 280 Dexify
  objects, which is also the most the lazy table ever grows to), the replay buffer (4.3 GiB at
  `algo.buffer_steps` 1000), the batched critic inputs (1 GiB) and the reset tables (0.9 GiB).

## Evaluation

Checkpoints store their full `TrainConfig`, so evaluation automatically restores hand specs, observation normalization, and physics settings:

```bash
python scripts/eval.py \
    --ckpt logs/dexify_v1_xhand/ckpt_040000.pt \
    --motion /path/to/eval_manifest.json \
    --backend isaaclab  # or --backend unilab

# Record closed-loop trajectories to .npz
python scripts/eval.py \
    --ckpt logs/dexify_v1_xhand/ckpt_040000.pt \
    --motion /path/to/eval_manifest.json \
    --record rollout.npz
```

## Verification & Unit Tests

All unit and end-to-end trainer/evaluator smoke tests are completely self-contained (synthetic MJCF hand, object mesh, and trajectories) and require no external dataset:

```bash
python -m unittest discover -s tests -v
```

## Citation

If you use Dexify in your research, please cite our paper:

```bibtex
@misc{wang2026dexify,
  title   = {Dexify: Dexterous Hand--Object Retargeting Made Easy with a Differentiable World Model},
  author  = {Wang, Tenghui and Song, Kaiwen and Ren, Kerui and Yang, Xijie and Wang, Xinzhe and
             Miao, Xingyu and Xiangli, Yuanbo and Lu, Tao and Yu, Mulin and Gao, Feng},
  year    = {2026},
  eprint  = {2611.41056},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url     = {https://arxiv.org/abs/2611.41056}
}
```

## Acknowledgements

Dexify builds on the following projects. We thank their authors for sharing their work.

- [Holiday-Robot/FlashDexRetarget](https://github.com/Holiday-Robot/FlashDexRetarget)
- [zita-ch/supermimic_vibed](https://github.com/zita-ch/supermimic_vibed)
- [HybridRobotics/supermimic](https://github.com/HybridRobotics/supermimic)

## License

Dexify's original code is licensed under the [MIT License](LICENSE). Third-party code remains subject to its original license terms.
