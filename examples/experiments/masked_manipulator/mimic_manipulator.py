# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
MimicManipulator (stage 1 of MaskedManipulator, Tessler et al. SIGGRAPH Asia 2025)
==================================================================================

Full-information PPO tracker for whole-body human-object interaction.

* Observation: proprioception, object pose/velocity, hand-to-object-surface
  vectors, object BPS, scene (object + table) pose, and the dense goal
  ``g_track`` = future human pose and future object pose at K=1 and K=30 frames,
  plus future hand-object contact indicators.
* Reward: multiplicative ``r_pose * r_contact * r_energy * r_interaction`` with
  the phased contact guidance (approach / engagement / release).
* Early termination: any body >25 cm, object >10 cm, >10 frames unintended
  contact loss, or contact lingering >0.4 s after the reference releases.

Example::

    python protomotions/train_agent.py --robot-name smplx --simulator isaaclab \
        --experiment-path examples/experiments/masked_manipulator/mimic_manipulator.py \
        --motion-file output/masked_manipulator/data/motions/s1_teapot_pour_1_contacts.motion \
        --scenes-file output/masked_manipulator/data/scenes/teapot_scene.pt \
        --num-envs 1024 --batch-size 8192 --experiment-name mimic_manipulator_teapot
"""
import argparse
import os
import sys

from protomotions.robot_configs.base import RobotConfig
from protomotions.simulator.base_simulator.config import SimulatorConfig
from protomotions.envs.base_env.config import EnvConfig
from protomotions.agents.ppo.config import PPOAgentConfig

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

terrain_config = common.terrain_config
scene_lib_config = common.scene_lib_config
motion_lib_config = common.motion_lib_config

ACTOR_KEYS = [
    "max_coords_obs",
    "previous_actions",
    "mimic_target_poses",
    "manip_object_state",
    "manip_hand_object_vectors",
    "manip_object_bps",
    "manip_scene_objects",
    "manip_object_future",
    "manip_future_contacts",
]


def additional_experiment_arguments(parser: argparse.ArgumentParser):
    parser.add_argument(
        "--no-contact-guidance",
        action="store_true",
        default=False,
        help="Ablation: drop the phased contact reward (paper Table 1).",
    )
    parser.add_argument(
        "--loose-termination",
        action="store_true",
        default=False,
        help="Ablation: 50cm body / 25cm object termination, no contact terminations.",
    )
    parser.add_argument(
        "--no-prioritized",
        action="store_true",
        default=False,
        help="Ablation: uniform reference-state initialization (no failure prioritization).",
    )


def env_config(robot_cfg: RobotConfig, args: argparse.Namespace) -> EnvConfig:
    from protomotions.envs.motion_manager.prioritized_mimic_motion_manager import (
        PrioritizedMimicMotionManagerConfig,
    )
    from protomotions.envs.control.manipulation_control import (
        MimicManipulatorControlConfig,
    )
    from protomotions.envs.component_factories import (
        max_coords_obs_factory,
        previous_actions_factory,
        mimic_target_poses_max_coords_factory,
        tracking_error_term_factory,
    )
    from protomotions.envs.manipulation import (
        object_obs_factories,
        object_future_obs_factories,
        mimic_manipulator_rewards_factory,
        object_error_term_factory,
    )
    from protomotions.envs.action import make_pd_action_config

    loose = getattr(args, "loose_termination", False)
    control_components = {
        "mimic": MimicManipulatorControlConfig(
            bootstrap_on_episode_end=True,
            future_steps=list(common.TRACKER_FUTURE_STEPS),
            enable_contact_terminations=not loose,
        )
    }

    observation_components = {
        "max_coords_obs": max_coords_obs_factory(),
        "previous_actions": previous_actions_factory(history_steps=1),
        "mimic_target_poses": mimic_target_poses_max_coords_factory(
            with_velocities=True
        ),
        **object_obs_factories(),
        **object_future_obs_factories(),
    }

    termination_components = {
        "tracking_error": tracking_error_term_factory(threshold=0.5 if loose else 0.25),
        "object_error": object_error_term_factory(threshold=0.25 if loose else 0.10),
    }

    reward_components = mimic_manipulator_rewards_factory(
        use_contact_guidance=not getattr(args, "no_contact_guidance", False)
    )

    return EnvConfig(
        max_episode_length=1000,
        num_state_history_steps=2,
        control_components=control_components,
        observation_components=observation_components,
        termination_components=termination_components,
        reward_components=reward_components,
        action_config=make_pd_action_config(robot_cfg),
        # Prioritized training (paper Sec. 4.1.1): over-sample failure times.
        motion_manager=PrioritizedMimicMotionManagerConfig(
            init_start_prob=0.2,
            resample_on_reset=True,
            prioritized_prob=0.0 if getattr(args, "no_prioritized", False) else 0.5,
        ),
    )


def agent_config(
    robot_config: RobotConfig, env_config: EnvConfig, args: argparse.Namespace
) -> PPOAgentConfig:
    from protomotions.agents.common.config import MLPWithConcatConfig, MLPLayerConfig
    from protomotions.agents.ppo.config import (
        PPOActorConfig,
        PPOModelConfig,
        AdvantageNormalizationConfig,
    )
    from protomotions.agents.base_agent.config import OptimizerConfig
    from protomotions.agents.evaluators.config import (
        MimicEvaluatorConfig,
        MotionWeightsRulesConfig,
    )
    from protomotions.envs.manipulation import manipulation_evaluation_factories

    actor_config = PPOActorConfig(
        num_out=robot_config.kinematic_info.num_dofs,
        actor_logstd=-2.9,
        in_keys=ACTOR_KEYS,
        mu_key="actor_trunk_out",
        mu_model=MLPWithConcatConfig(
            in_keys=ACTOR_KEYS,
            normalize_obs=True,
            norm_clamp_value=5,
            out_keys=["actor_trunk_out"],
            num_out=robot_config.number_of_actions,
            layers=[MLPLayerConfig(units=1024, activation="relu") for _ in range(6)],
        ),
    )
    critic_config = MLPWithConcatConfig(
        in_keys=ACTOR_KEYS,
        out_keys=["value"],
        normalize_obs=True,
        norm_clamp_value=5,
        num_out=1,
        layers=[MLPLayerConfig(units=1024, activation="relu") for _ in range(4)],
    )
    return PPOAgentConfig(
        model=PPOModelConfig(
            in_keys=ACTOR_KEYS,
            out_keys=["action", "mean_action", "neglogp", "value"],
            actor=actor_config,
            critic=critic_config,
            actor_optimizer=OptimizerConfig(_target_="torch.optim.Adam", lr=5e-5),
            critic_optimizer=OptimizerConfig(_target_="torch.optim.Adam", lr=1e-4),
        ),
        batch_size=args.batch_size,
        training_max_steps=args.training_max_steps,
        gradient_clip_val=50.0,
        clip_critic_loss=True,
        evaluator=MimicEvaluatorConfig(
            evaluation_components=manipulation_evaluation_factories(),
            motion_weights_rules=MotionWeightsRulesConfig(
                motion_weights_update_success_discount=0.999,
                motion_weights_update_failure_discount=0,
            ),
        ),
        advantage_normalization=AdvantageNormalizationConfig(
            enabled=True, shift_mean=True, use_ema=True
        ),
    )


def configure_robot_and_simulator(
    robot_cfg: RobotConfig, simulator_cfg: SimulatorConfig, args: argparse.Namespace
):
    common.configure_physics(robot_cfg, simulator_cfg)


def apply_inference_overrides(
    robot_cfg, simulator_cfg, env_cfg, agent_cfg, terrain_cfg, motion_lib_cfg,
    scene_lib_cfg, args,
):
    if getattr(env_cfg, "termination_components", None):
        env_cfg.termination_components = {}
    for ctrl in env_cfg.control_components.values():
        if hasattr(ctrl, "enable_contact_terminations"):
            ctrl.enable_contact_terminations = False
    env_cfg.max_episode_length = 1000000
    env_cfg.motion_manager.resample_on_reset = True
    env_cfg.motion_manager.init_start_prob = 1.0
