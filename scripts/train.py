"""Engine-agnostic Dexify training entry point (supports IsaacLab, UniLab, and custom backends)."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from dexify.algo import DynaBPTTTrainer
from dexify.config import load_config
from dexify.core.compile import configure_inductor
from dexify.core.kinematics import HandKinematics
from dexify.data.motion import MotionDataset
from dexify.data.sampling import EnvSampler
from dexify.mdp.features import normalize_xi, xi_dim
from dexify.mdp.obs import DexMDP
from dexify.models import ContactWorldModel, PointNetPolicy, PrivilegedCritic
from dexify.robots import load_hand_spec
from dexify.sim import get_sim_backend


def main() -> None:
    ap = argparse.ArgumentParser(description="Train a Dexify dexterous manipulation policy")
    ap.add_argument("--config", required=True, help="Path to YAML training config")
    ap.add_argument("--override", action="extend", nargs="+", default=[], help="Dot-notation overrides, e.g. algo.lr=1e-4")
    ap.add_argument("--backend", default=None, help="Sim backend override ('isaaclab' | 'unilab' | registered name)")
    ap.add_argument(
        "--resume",
        default=None,
        help="Resume from checkpoint path, or 'auto' to resume from <log_dir>/last.pt if it exists",
    )
    ap.add_argument(
        "--init_ckpt",
        default=None,
        help="Warm-start model weights from checkpoint (fresh iteration=0, fresh optimizers; ignored if --resume loads)",
    )
    pre, _ = ap.parse_known_args()

    overrides = list(pre.override)
    if pre.backend:
        overrides.append(f"sim.backend={pre.backend}")
    cfg = load_config(pre.config, overrides=overrides)
    backend_cls = get_sim_backend(cfg.sim.backend)
    backend_cls.add_cli_args(ap)
    cli = ap.parse_args()

    dev = getattr(cli, "device", None) or "cuda:0"
    torch.manual_seed(cfg.algo.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    if cfg.algo.compile:
        try:
            configure_inductor()
        except Exception:
            pass
    amp_dtype = torch.bfloat16 if cfg.algo.amp == "bf16" else None

    hand = load_hand_spec(cfg.hand)
    hands = ("right",) if cfg.data.hands == "right" else ("right", "left")
    kins = [HandKinematics(hand, side=s, device=dev) for s in hands]
    motion = MotionDataset(
        cfg.data.manifest,
        hand,
        device=dev,
        hands=hands,
        sdf_margin=cfg.data.sdf_margin,
        sdf_lazy=cfg.data.lazy_sdf_objects,
    )
    mdp = DexMDP(
        hand,
        kins,
        motion,
        obs_cfg=cfg.obs,
        reward_cfg=cfg.rewards,
        wrist_cfg=cfg.sim.wrist,
        wm_geom=cfg.models.world_model.geom,
        wm_links=cfg.models.world_model.links,
        wm_scene=cfg.models.world_model.scene,
        wm_no_assist=cfg.models.world_model.no_assist,
        critic_trim=cfg.models.critic.trim,
        critic_scene=cfg.models.critic.scene,
    )

    f0 = torch.zeros(1, dtype=torch.long, device=dev)
    S0 = (motion.q[f0], motion.qd[f0], motion.obj_p[f0], motion.obj_R[f0], motion.obj_v[f0], motion.obj_w[f0])
    xi0 = torch.zeros(1, xi_dim(hand), device=dev)
    goal_dim = mdp.goal(S0, f0, cfg.obs.goal_frames).shape[-1]
    crit_dim = mdp.critic_features(S0, f0, normalize_xi(xi0, hand)).shape[-1] + goal_dim

    wm = ContactWorldModel(
        mdp,
        hidden=cfg.models.world_model.hidden,
        obj_repr=cfg.models.world_model.obj_repr,
        obj_dim=cfg.models.world_model.obj_dim,
        amp_dtype=amp_dtype,
    ).to(dev)
    pi = PointNetPolicy(
        obs_dim=mdp.obs_dim,
        goal_dim=goal_dim,
        shape_dim=mdp.shape_dim,
        num_joints_per_hand=hand.num_joints,
        hands=mdp.H,
        hist=cfg.obs.hist,
        z_dim=cfg.models.policy.z_dim,
        enc_hidden=cfg.models.policy.enc_hidden,
        dec_hidden=cfg.models.policy.dec_hidden,
        share_hands=cfg.models.policy.share_hands,
        pnet_ckpt=cfg.models.policy.pnet_ckpt,
        mlp_ckpt=cfg.models.policy.mlp_ckpt,
        amp_dtype=amp_dtype,
    ).to(dev)
    critic = PrivilegedCritic(crit_dim, hidden=cfg.models.critic.hidden, amp_dtype=amp_dtype).to(dev)

    sampler = EnvSampler(motion, cfg.data, cfg.sim.num_envs, dev)
    with backend_cls.launch(cfg.sim, cli, use_obj_assets=cfg.data.use_obj_assets, device=dev) as launch_ctx:
        env_slots, env_clip_type = sampler.sample()
        if motion.sdf_lazy:
            n_obj, n_vox = motion.sdf_need(env_slots)
            motion.resize_lazy_sdf(max(cfg.data.lazy_sdf_objects, n_obj), int(1.25 * n_vox))
            motion.set_sdf_resident(env_slots)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        env = backend_cls.create(
            launch_ctx,
            cfg.sim,
            cfg.sim.num_envs,
            motion,
            mdp,
            obj_slot=env_slots,
            use_obj_assets=cfg.data.use_obj_assets,
            gamma=cfg.algo.gamma,
            env_clip_type=env_clip_type,
        )
        try:
            trainer = DynaBPTTTrainer(cfg, env, motion, mdp, wm, pi, critic, sampler=sampler)
            resumed = False
            if cli.resume:
                ckpt_p = Path(cfg.log_dir) / "last.pt" if cli.resume == "auto" else Path(cli.resume)
                if ckpt_p.is_file():
                    trainer.resume(ckpt_p)
                    resumed = True
                elif cli.resume != "auto":
                    raise FileNotFoundError(f"Resume checkpoint not found: {ckpt_p}")
            if not resumed and cli.init_ckpt:
                trainer.init_weights(cli.init_ckpt)
            trainer.train()
        finally:
            env.close()


if __name__ == "__main__":
    main()
