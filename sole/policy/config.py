"""Configuration of the policy trainer: the settings shared by every run, the presets (the paper's three
and a one-run smooth gait) and the command line (scripts/train_policy.py).

Every run's arguments are saved with its checkpoints under these names, which evaluation and export read.
"""

import argparse
import os

from isaaclab.app import add_launcher_args

from sole.paths import REPO

# Settings shared by every configuration. Each checkpoint saves them under these names, which evaluation and export read.
FIXED = {
    # policy inputs: 8 lookups (the first 4 regress the next two touchdowns of each foot), a 17 x 11 coarse map for the
    # query head, no affordance at the lookups, encoder maps read where they were scanned (no position estimate) plus
    # their age; the encoder's affordance depends on the sole's yaw
    "variant": "query_ab",
    "k_queries": 8,
    "q_map": "full",
    "map_back": 0.6,
    "q_back": 0.4,
    "q_no_safety": True,
    "q_orient": True,
    "q_coverage": True,
    "no_reg": True,
    "q_grad_blur": "0.05,0.15,0.4",
    "hist": 10,
    "perception": "none",
    "perception_period": 5,
    "perc_latency": "1,8",
    # terrain: 21 kinds x 10 levels in 32 columns, success-guided sampling, uncrossable tiles redrawn
    "terrain_set": "complex",
    "terrain_rows": 10,
    "terrain_cols": 32,
    "terrain_sampler": "sgs",
    "hscale": 0.025,
    "tile_mix": 1.0,
    "terrain_interp": "tri",
    "crossable": True,
    "stairs_max": 0.26,
    "max_init_level": 0,
    # commands: forward 0 to 1 m/s and a target heading
    "vx_min": 0.0,
    "vy_max": 0.0,
    # rewards
    "w_lin_vel": 2.0,
    "w_yaw_rate": 1.0,
    "yaw_gate": True,
    "track_cmd_heading": True,
    "feet_close_2d": True,
    "feet_min_dist": 0.14,
    "w_posture_hip": -0.1,
    "w_posture_upper": -0.2,
    "w_lead_sym": -0.3,
    "lead_sigma": 0.08,
    "lead_back": 75,
    "lead_vmin": 0.2,
    "lead_wmax": 0.3,
    "lead_kinds": "flat,rough,slopes,rubble,stairs_up,stairs_down",
    # simulation and domain randomization (gains, masses, actuator delay, pushes)
    "sim2real": True,
    "s2r_mode": "full",
    "s2r_parts": "kp,kd,mass,delay,push",
    "s2r_scale": 1.0,
    "delay_mode": "blend",
    "cone": "elliptic",
    "mujoco_contacts": False,
    "nconmax": 384,
    "collision": "capsules_sole7",
    "amp": "bf16",
}
PRESETS = {
    "sole": {
        "perception_model": "data/models/encoder_sole.pt",
        "q_patch": True,
        "q_sigma": True,
        "term_unsafe": 0.5,
        "term_unsafe_ramp": "2000,10000",
        "term_unsafe_skip": "stairs_up,stairs_down,stairs_irregular,stairs_rand",
        "w_hazard": -1.0,
    },
    "heights_only": {
        "perception_model": "data/models/encoder_heights_only.pt",
        "q_patch": False,
        "q_sigma": False,
        "term_unsafe": 0.0,
        "term_unsafe_ramp": "",
        "term_unsafe_skip": "",
        "w_hazard": 0.0,
    },
}
PRESETS["natural_gait"] = {
    **PRESETS["sole"],
    "term_unsafe_ramp": "",
    "mirror_starts": True,
    "w_joint_reg": -3e-4,
    "w_body_acc": -3e-4,
    "w_contact_force": -3e-6,
    "w_torso_sway": -0.2,
    "w_waist_l1": -1.0,
    "w_arm_l1": -0.1,
    "lr": 5e-5,
    "critic_warmup": 200,
    "iterations": 3000,
    "gait_window": 200,
    "muon": False,  # as the released fine-tune, which continues the optimizers of an Adam run
}
# a smooth walk from scratch in one run: soft landings, a steady upper body. The simulator ends episodes on falls only
# (the touchdown rule acts in imagination), and the terms that shape the gait come in once the robot walks
PRESETS["smooth"] = {
    **PRESETS["sole"],
    "horizon": 48,
    "unsafe_imag_only": True,
    "w_foot_force": -2.0,
    "foot_force_ramp": "10000,16000",
    "w_torso_sway": -0.2,
    "w_waist_l1": -1.0,
    "w_arm_l1": -0.1,
    "upper_ramp": "10000,16000",
}


def build_parser(description: str = "") -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", choices=list(PRESETS), default="sole", help="the configuration whose defaults apply")
    run = p.add_argument_group("run")
    run.add_argument("--num_envs", type=int, default=8192)
    run.add_argument("--iterations", type=int, default=26000)
    run.add_argument("--seed", type=int, default=0)
    run.add_argument("--log_dir", type=str, default=os.path.join(REPO, "runs", "sole"))
    run.add_argument("--resume", type=str, default=None, help="continue a run from one of its checkpoints")
    run.add_argument(
        "--init",
        type=str,
        default=None,
        help="start a new run from another run's checkpoint (networks, optimizers, terrain sampler); "
        "iterations, schedule and logs start afresh, without the world-model-only phase",
    )
    run.add_argument("--ckpt_every", type=int, default=1000, help="every checkpoint holds the full training state")
    run.add_argument("--log_every", type=int, default=50)
    run.add_argument("--terrain_rows", type=int, help="terrain difficulty levels (fewer for quick tests)")
    run.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True, help="torch.compile (3x faster)")
    run.add_argument(
        "--cuda_graphs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="replay the world-model fit and the policy update as CUDA graphs (with --compile)",
    )
    mod = p.add_argument_group("models")
    mod.add_argument("--encoder", dest="perception_model", help="the frozen SOLE encoder (scripts/train_encoder.py)")
    mod.add_argument(
        "--label_model",
        dest="stability",
        default="data/models/label_model.pt",
        help="the affordance label model (scripts/train_label_model.py)",
    )
    met = p.add_argument_group("method")
    met.add_argument(
        "--touchdown_patch",
        dest="q_patch",
        action=argparse.BooleanOptionalAction,
        help="the touchdown patch at each foot's predicted next touchdown",
    )
    met.add_argument(
        "--sigma",
        dest="q_sigma",
        action=argparse.BooleanOptionalAction,
        help="the map's height uncertainty in the glimpses and patches",
    )
    met.add_argument(
        "--term_unsafe", type=float, help="end an episode at a touchdown whose affordance label is below this"
    )
    met.add_argument(
        "--term_unsafe_ramp",
        type=str,
        help="A,B: the threshold is 0.2 until iteration A, then rises linearly to --term_unsafe at B",
    )
    met.add_argument("--term_unsafe_skip", type=str, help="terrain kinds whose touchdowns never end an episode")
    met.add_argument(
        "--unsafe_imag_only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="with --term_unsafe: its touchdown rule ends imagined rollouts only (softly); the simulator ends episodes on "
        "falls alone and counts the rule's touchdowns (curve unsafe_td)",
    )
    met.add_argument("--w_hazard", type=float, help="per standing foot and second on low-affordance ground")
    gait = p.add_argument_group("natural gait")
    gait.add_argument(
        "--mirror_starts",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="imagine every other replay start in the world mirrored across y = 0",
    )
    for name, what in (
        ("w_joint_reg", "joint velocities, torques and accelerations"),
        ("w_body_acc", "link accelerations"),
        ("w_contact_force", "total contact force above the robot's weight"),
        ("w_torso_sway", "torso roll and pitch rates and waist twist"),
        ("w_waist_l1", "waist joints away from the default pose"),
        ("w_arm_l1", "arm joints away from the default pose"),
    ):
        gait.add_argument(f"--{name}", type=float, default=0.0, help=f"per second: {what}")
    gait.add_argument(
        "--upper_ramp",
        type=str,
        default="",
        help="A,B: --w_torso_sway, --w_waist_l1 and --w_arm_l1 rise linearly from 0 at iteration A to their values at B "
        "(empty: at their values from the start)",
    )
    gait.add_argument(
        "--w_foot_force",
        type=float,
        default=0.0,
        help="per second, imagination only: each foot's peak contact force above 1.2 robot weights, as an estimator "
        "learned from the simulator's contact forces predicts it (sole.policy.forces)",
    )
    gait.add_argument(
        "--foot_force_ramp",
        type=str,
        default="0,0",
        help="A,B: --w_foot_force rises linearly from 0 at iteration A to its value at B",
    )
    hp = p.add_argument_group("training")
    hp.add_argument("--buffer_steps", type=int, default=1000, help="replay buffer length per robot")
    hp.add_argument("--utd", type=float, default=0.4, help="updates per collected step")
    hp.add_argument("--horizon", type=int, default=32, help="imagined steps per policy update")
    hp.add_argument("--wm_window", type=int, default=8, help="world-model training window")
    hp.add_argument("--wm_batches", type=int, default=10, help="world-model fits per iteration")
    hp.add_argument("--wm_batch", type=int, default=2048)
    hp.add_argument("--pi_batch", type=int, default=4096, help="imagined rollouts per policy update")
    hp.add_argument("--pi_updates", type=int, default=2, help="policy updates per iteration")
    hp.add_argument("--lr", type=float, default=2e-4)
    opt = hp.add_mutually_exclusive_group()
    opt.add_argument(
        "--muon",
        action="store_true",
        default=True,
        help="Muon trains the hidden matrices of the policy and the dynamics model, Adam the rest (default)",
    )
    opt.add_argument("--adam", dest="muon", action="store_false", help="Adam trains everything, as in the paper")
    hp.add_argument("--q_lr", type=float, default=1e-3, help="query head")
    hp.add_argument("--lr_decay_iters", type=int, default=0, help="cosine schedule length (0: --iterations)")
    hp.add_argument("--gamma", type=float, default=0.99)
    hp.add_argument("--lam", type=float, default=0.95)
    hp.add_argument("--action_noise", type=float, default=0.1, help="exploration noise while collecting")
    hp.add_argument("--imag_push_prob", type=float, default=0.3, help="share of imagined rollouts with a push")
    hp.add_argument("--critic_epochs", type=int, default=5)
    hp.add_argument("--critic_minibatches", type=int, default=4)
    hp.add_argument("--v_clip", type=float, default=5.0, help="|V| clip of the critic (0: the return's upper bound)")
    hp.add_argument("--warmup_steps", type=int, default=64, help="steps collected before the first update")
    hp.add_argument("--wm_only_iters", type=int, default=500, help="first iterations fit only the world model")
    hp.add_argument("--critic_warmup", type=int, default=0, help="first policy iterations fit only the critic")
    hp.add_argument("--dec_hidden", type=str, default="1024,512,256")
    hp.add_argument("--gait_window", type=int, default=500, help="iterations each gait curve accumulates")
    add_launcher_args(p)
    return p


def parse_args(argv=None, description: str = "") -> argparse.Namespace:
    """The command line, over the preset's defaults, over FIXED. All of it is saved with every checkpoint."""
    parser = build_parser(description)
    pre, _ = parser.parse_known_args(argv)
    parser.set_defaults(**FIXED, **PRESETS[pre.preset])
    return parser.parse_args(argv)
