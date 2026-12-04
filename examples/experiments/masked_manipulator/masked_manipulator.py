# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""
MaskedManipulator (stage 2, Tessler et al. SIGGRAPH Asia 2025)
==============================================================

Distills a MimicManipulator teacher into a sparse-goal-conditioned transformer
policy using online DAgger (student acts, teacher labels). Goals are randomly
masked future human-body targets *and* future object pose targets.

Architectures (``--student-arch``):
  * ``deterministic`` - transformer -> action (L2 to teacher action)
  * ``cvae``          - learned-prior C-VAE; residual encoder sees the prior output
  * ``diffusion``     - DDPM denoiser with noisy-action + timestep tokens (DDIM sampling)
``--offline`` collects data with the teacher (behavior cloning) instead of DAgger.

Example::

    python protomotions/train_agent.py --robot-name smplx --simulator isaaclab \
        --experiment-path examples/experiments/masked_manipulator/masked_manipulator.py \
        --motion-file output/masked_manipulator/data/motions/s1_teapot_pour_1_contacts.motion \
        --scenes-file output/masked_manipulator/data/scenes/teapot_scene.pt \
        --num-envs 512 --batch-size 4096 --experiment-name masked_manipulator_cvae \
        --expert-model-path results/mimic_manipulator_teapot/last.ckpt --student-arch cvae
"""
import argparse
import os
import sys

from protomotions.robot_configs.base import RobotConfig
from protomotions.simulator.base_simulator.config import SimulatorConfig
from protomotions.envs.base_env.config import EnvConfig

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common  # noqa: E402

terrain_config = common.terrain_config
scene_lib_config = common.scene_lib_config
motion_lib_config = common.motion_lib_config

NUM_FUTURE_STEPS = 5
NUM_HISTORY_STEPS = 5
OBJECT_TARGET_DIM = 18
TOKEN = 512
WIDTH = 256
VAE_LATENT = 64

STATE_KEYS = [
    "max_coords_obs",
    "manip_object_state",
    "manip_hand_object_vectors",
    "manip_object_bps",
    "manip_scene_objects",
]


def additional_experiment_arguments(parser: argparse.ArgumentParser):
    parser.add_argument("--expert-model-path", type=str, default=None)
    parser.add_argument(
        "--student-arch",
        type=str,
        default="cvae",
        choices=["deterministic", "cvae", "diffusion"],
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        default=False,
        help="Collect rollouts with the teacher (no DAgger).",
    )


def env_config(robot_cfg: RobotConfig, args: argparse.Namespace) -> EnvConfig:
    import torch
    from protomotions.envs.motion_manager.config import MimicMotionManagerConfig
    from protomotions.envs.context_views import EnvContext
    from protomotions.envs.mdp_component import MdpComponent
    from protomotions.envs.control.manipulation_control import (
        MaskedManipulatorControlConfig,
    )
    from protomotions.envs.component_factories import (
        max_coords_obs_factory,
        previous_actions_factory,
        mimic_target_poses_max_coords_factory,
        tracking_error_term_factory,
    )
    from protomotions.envs.obs import (
        compute_historical_poses_with_time,
        compute_target_poses_only,
        compute_target_masks_only,
        compute_target_time_offsets,
        to_float,
    )
    from protomotions.envs.manipulation import (
        object_obs_factories,
        object_future_obs_factories,
        masked_object_target_factories,
        object_error_term_factory,
        mimic_manipulator_rewards_factory,
    )
    from protomotions.envs.action import make_pd_action_config

    control_components = {
        "masked_mimic": MaskedManipulatorControlConfig(
            num_masked_future_steps=NUM_FUTURE_STEPS,
            future_steps=list(common.TRACKER_FUTURE_STEPS),
            bootstrap_on_episode_end=True,
            time_alpha=2.0,
            time_beta=5.0,
            repeat_mask_probability=0.8,
            force_max_conditioned_bodies_prob=0.1,
            force_small_num_conditioned_bodies_prob=0.1,
            visible_target_pose_prob=0.8,
        ),
    }

    conditionable_body_ids = torch.tensor(
        [robot_cfg.kinematic_info.body_names.index(n) for n in robot_cfg.trackable_bodies_subset],
        dtype=torch.long,
    )
    observation_components = {
        "max_coords_obs": max_coords_obs_factory(
            local_obs=True, root_height_obs=True, observe_contacts=False
        ),
        "previous_actions": previous_actions_factory(history_steps=1),
        # Privileged dense goal (C-VAE encoder only)
        "mimic_target_poses": mimic_target_poses_max_coords_factory(
            with_velocities=True, with_relative=True
        ),
        "masked_mimic_target_poses": MdpComponent(
            compute_func=compute_target_poses_only,
            dynamic_vars={
                "current_state_body_pos": EnvContext.current.rigid_body_pos,
                "current_state_body_rot": EnvContext.current.rigid_body_rot,
                "masked_mimic_ref_pos": EnvContext.masked_mimic.ref_pos,
                "masked_mimic_ref_rot": EnvContext.masked_mimic.ref_rot,
                "masked_mimic_target_bodies_masks": EnvContext.masked_mimic.target_bodies_masks,
            },
            static_params={
                "conditionable_body_ids": conditionable_body_ids,
                "include_root_relative": True,
            },
        ),
        "masked_mimic_target_masks": MdpComponent(
            compute_func=compute_target_masks_only,
            dynamic_vars={
                "masked_mimic_target_bodies_masks": EnvContext.masked_mimic.target_bodies_masks
            },
            static_params={"conditionable_body_ids": conditionable_body_ids},
        ),
        "masked_mimic_target_times": MdpComponent(
            compute_func=compute_target_time_offsets,
            dynamic_vars={"masked_mimic_time_offsets": EnvContext.masked_mimic.time_offsets},
        ),
        "masked_mimic_target_poses_masks": MdpComponent(
            compute_func=to_float,
            dynamic_vars={"x": EnvContext.masked_mimic.target_poses_masks},
        ),
        "historical_pose_obs": MdpComponent(
            compute_func=compute_historical_poses_with_time,
            dynamic_vars={
                "historical_rigid_body_pos": EnvContext.historical.rigid_body_pos,
                "historical_rigid_body_rot": EnvContext.historical.rigid_body_rot,
                "historical_rigid_body_vel": EnvContext.historical.rigid_body_vel,
                "historical_rigid_body_ang_vel": EnvContext.historical.rigid_body_ang_vel,
                "historical_ground_heights": EnvContext.historical.ground_heights,
                "historical_body_contacts": EnvContext.historical.body_contacts,
                "dt": EnvContext.dt,
            },
            static_params={
                "history_steps": NUM_HISTORY_STEPS,
                "local_obs": True,
                "root_height_obs": True,
                "w_last": True,
            },
        ),
        **object_obs_factories(),
        **object_future_obs_factories(),  # privileged (encoder only)
        **masked_object_target_factories(),
    }

    expert_model_path = getattr(args, "expert_model_path", None)
    if expert_model_path:
        from protomotions.agents.supervised.expert_utils import (
            get_expert_observation_components,
        )
        from protomotions.utils.config_utils import load_resolved_configs_from_checkpoint

        expert_configs = load_resolved_configs_from_checkpoint(expert_model_path)
        assert NUM_HISTORY_STEPS >= getattr(expert_configs["env"], "num_state_history_steps", 0)
        observation_components.update(
            get_expert_observation_components(
                expert_configs["env"],
                expert_configs["agent"],
                existing_obs_keys=list(observation_components.keys()),
            )
        )

    termination_components = {
        "tracking_error": tracking_error_term_factory(threshold=0.25),
        "object_error": object_error_term_factory(threshold=0.10),
    }

    return EnvConfig(
        max_episode_length=1000,
        num_state_history_steps=NUM_HISTORY_STEPS,
        control_components=control_components,
        observation_components=observation_components,
        termination_components=termination_components,
        # Rewards are only logged (supervised training), useful as a diagnostic.
        reward_components=mimic_manipulator_rewards_factory(),
        action_config=make_pd_action_config(robot_cfg),
        motion_manager=MimicMotionManagerConfig(init_start_prob=0.2, resample_on_reset=True),
    )


# =============================================================================
# Networks
# =============================================================================


def _token_modules(extra_tokens=()):
    """Normalizers + token encoders + transformer shared by all students."""
    from protomotions.agents.common.config import (
        ObsProcessorConfig,
        MLPLayerConfig,
        MLPWithConcatConfig,
        TransformerConfig,
        ModuleOperationReshapeConfig,
        ModuleOperationForwardConfig,
    )

    def seq(key, out, normalize=True):
        ops = [ModuleOperationReshapeConfig(new_shape=["batch_size", NUM_FUTURE_STEPS, -1])]
        if normalize:
            ops.append(ModuleOperationForwardConfig())
        return ObsProcessorConfig(
            in_keys=[key], out_keys=[out], normalize_obs=normalize,
            norm_clamp_value=5, module_operations=ops,
        )

    def token_mlp(in_keys, out, n_tok, normalize=False):
        return MLPWithConcatConfig(
            in_keys=in_keys, out_keys=[out], normalize_obs=normalize, norm_clamp_value=5,
            num_out=TOKEN,
            layers=[MLPLayerConfig(units=WIDTH, activation="relu") for _ in range(2)],
            module_operations=[
                ModuleOperationReshapeConfig(new_shape=["batch_size", n_tok, -1]),
                ModuleOperationForwardConfig(),
            ],
        )

    modules = [
        seq("masked_mimic_target_poses", "target_poses_seq"),
        seq("masked_mimic_target_masks", "target_masks_seq", normalize=False),
        seq("masked_mimic_target_times", "target_times_seq"),
        seq("manip_masked_object_targets", "object_targets_seq"),
        seq("manip_masked_object_masks", "object_masks_seq", normalize=False),
        ObsProcessorConfig(
            in_keys=["historical_pose_obs"], out_keys=["historical_pose_obs_seq"],
            normalize_obs=True, norm_clamp_value=5,
            module_operations=[
                ModuleOperationReshapeConfig(new_shape=["batch_size", NUM_HISTORY_STEPS, -1]),
                ModuleOperationForwardConfig(),
            ],
        ),
        # Fixed-information inputs -> one shared token (paper Sec. 4.2).
        token_mlp(STATE_KEYS, "state_token", 1, normalize=True),
        # One token per sparse future goal (bodies + object at time t+k).
        token_mlp(
            ["target_poses_seq", "target_masks_seq", "target_times_seq",
             "object_targets_seq", "object_masks_seq"],
            "goal_tokens", NUM_FUTURE_STEPS,
        ),
        token_mlp(["historical_pose_obs_seq"], "history_tokens", NUM_HISTORY_STEPS),
    ]
    extra_in, extra_token_keys = [], []
    for key, out in extra_tokens:
        modules.append(token_mlp([key], out, 1))
        extra_in.append(key)
        extra_token_keys.append(out)
    modules.append(
        TransformerConfig(
            in_keys=["state_token", "goal_tokens", "history_tokens", *extra_token_keys,
                     "masked_mimic_target_poses_masks"],
            out_keys=["transformer_out"],
            transformer_token_size=TOKEN, latent_dim=TOKEN,
            input_and_mask_mapping={"goal_tokens": "masked_mimic_target_poses_masks"},
            output_activation="relu",
        )
    )
    in_keys = STATE_KEYS + [
        "masked_mimic_target_poses", "masked_mimic_target_masks", "masked_mimic_target_times",
        "manip_masked_object_targets", "manip_masked_object_masks",
        "masked_mimic_target_poses_masks", "historical_pose_obs",
    ] + extra_in
    return modules, in_keys


def _head(in_keys, out_key, num_out, layers=3, units=1024, normalize_keys=()):
    from protomotions.agents.common.config import MLPLayerConfig, MLPWithConcatConfig

    return MLPWithConcatConfig(
        in_keys=list(in_keys), out_keys=[out_key], num_out=num_out,
        normalize_obs=False,
        layers=[MLPLayerConfig(units=units, activation="relu") for _ in range(layers)],
    )


def _normalizer(key, out):
    from protomotions.agents.common.config import ObsProcessorConfig, ModuleOperationForwardConfig

    return ObsProcessorConfig(
        in_keys=[key], out_keys=[out], normalize_obs=True, norm_clamp_value=5,
        module_operations=[ModuleOperationForwardConfig()],
    )


def agent_config(robot_config: RobotConfig, env_config: EnvConfig, args: argparse.Namespace):
    from protomotions.agents.common.config import ModuleContainerConfig, MLPLayerConfig, MLPWithConcatConfig
    from protomotions.agents.base_agent.config import OptimizerConfig
    from protomotions.agents.common.supervision import SupervisionLossConfig
    from protomotions.agents.evaluators.config import MimicEvaluatorConfig
    from protomotions.agents.supervised.config import SupervisedAgentConfig, RolloutActor
    from protomotions.envs.manipulation import manipulation_evaluation_factories

    arch = getattr(args, "student_arch", "cvae")
    num_actions = robot_config.number_of_actions
    optimizer = OptimizerConfig(_target_="torch.optim.Adam", lr=2e-5)

    if arch == "deterministic":
        from protomotions.agents.supervised.masked_manipulator_model import DeterministicStudentConfig

        mods, in_keys = _token_modules()
        mods += [
            _normalizer("previous_actions", "previous_actions_norm"),
            _head(["transformer_out", "previous_actions_norm"], "student_action", num_actions),
        ]
        model = DeterministicStudentConfig(
            network=ModuleContainerConfig(
                in_keys=in_keys + ["previous_actions"], out_keys=["student_action"], models=mods
            ),
            optimizer=optimizer,
        )
        loss = SupervisionLossConfig(prediction_key="action", target_key="expert_actions",
                                     log_prefix="masked_manipulator")
    elif arch == "diffusion":
        from protomotions.agents.supervised.masked_manipulator_model import (
            DiffusionStudentConfig, NOISY_ACTION_KEY, TIMESTEP_KEY,
        )

        mods, in_keys = _token_modules(
            extra_tokens=[(NOISY_ACTION_KEY, "noisy_action_token"), (TIMESTEP_KEY, "timestep_token")]
        )
        mods += [
            _normalizer("previous_actions", "previous_actions_norm"),
            _head(["transformer_out", "previous_actions_norm", NOISY_ACTION_KEY],
                  "eps_out", num_actions),
        ]
        model = DiffusionStudentConfig(
            network=ModuleContainerConfig(
                in_keys=in_keys + ["previous_actions"], out_keys=["eps_out"], models=mods
            ),
            num_actions=num_actions,
            optimizer=optimizer,
        )
        loss = SupervisionLossConfig(prediction_key="diffusion_eps_pred",
                                     target_key="expert_actions", enabled=False,
                                     log_prefix="masked_manipulator")
    else:
        from protomotions.agents.supervised.masked_mimic_config import (
            MaskedMimicModelConfig, MaskedMimicVAEConfig, VAENoiseType, KLDScheduleConfig,
        )

        prior_mods, prior_in = _token_modules()
        prior_mods += [
            _head(["transformer_out"], "prior_mu", VAE_LATENT, layers=2, units=256),
            _head(["transformer_out"], "prior_logvar", VAE_LATENT, layers=2, units=256),
        ]
        prior = ModuleContainerConfig(in_keys=prior_in, out_keys=["prior_mu", "prior_logvar"],
                                      models=prior_mods)
        enc_obs = ["max_coords_obs", "mimic_target_poses", "manip_object_state",
                   "manip_object_future", "manip_future_contacts", "manip_hand_object_vectors"]
        enc_mods = [_normalizer(k, f"enc_{k}") for k in enc_obs]
        enc_mods += [
            MLPWithConcatConfig(
                in_keys=[f"enc_{k}" for k in enc_obs] + ["prior_mu", "prior_logvar"],
                out_keys=["encoder_trunk_out"], num_out=512, output_activation="relu",
                layers=[MLPLayerConfig(units=1024, activation="relu") for _ in range(4)],
            ),
            _head(["encoder_trunk_out"], "encoder_mu", VAE_LATENT, layers=2, units=256),
            _head(["encoder_trunk_out"], "encoder_logvar", VAE_LATENT, layers=2, units=256),
        ]
        encoder = ModuleContainerConfig(in_keys=enc_obs + ["prior_mu", "prior_logvar"],
                                        out_keys=["encoder_mu", "encoder_logvar"], models=enc_mods)
        trunk = ModuleContainerConfig(
            in_keys=["max_coords_obs", "previous_actions", "vae_latent"],
            out_keys=["actor_trunk_out"],
            models=[
                _normalizer("max_coords_obs", "trunk_max_coords_obs"),
                _normalizer("previous_actions", "trunk_previous_actions"),
                _head(["trunk_max_coords_obs", "trunk_previous_actions", "vae_latent"],
                      "actor_trunk_out", num_actions),
            ],
        )
        model = MaskedMimicModelConfig(
            _target_="protomotions.agents.supervised.masked_manipulator_model.MaskedManipulatorCVAEModel",
            encoder=encoder, prior=prior, trunk=trunk,
            vae=MaskedMimicVAEConfig(
                vae_latent_dim=VAE_LATENT, vae_noise_type=VAENoiseType.NORMAL,
                kld_schedule=KLDScheduleConfig(start_epoch=200, end_epoch=800),
            ),
            optimizer=optimizer,
        )
        loss = SupervisionLossConfig(prediction_key="privileged_action",
                                     target_key="expert_actions", log_prefix="masked_manipulator")

    return SupervisedAgentConfig(
        model=model,
        loss=loss,
        batch_size=args.batch_size,
        training_max_steps=args.training_max_steps,
        gradient_clip_val=50.0,
        num_mini_epochs=6,
        evaluator=MimicEvaluatorConfig(evaluation_components=manipulation_evaluation_factories()),
        expert_model_path=getattr(args, "expert_model_path", None),
        rollout_actor=RolloutActor.EXPERT if getattr(args, "offline", False) else RolloutActor.STUDENT,
    )


def configure_robot_and_simulator(
    robot_cfg: RobotConfig, simulator_cfg: SimulatorConfig, args: argparse.Namespace
):
    common.configure_physics(robot_cfg, simulator_cfg)
    robot_cfg.update_fields(trackable_bodies_subset=list(common.CONDITIONABLE_BODIES))


def apply_inference_overrides(
    robot_cfg, simulator_cfg, env_cfg, agent_cfg, terrain_cfg, motion_lib_cfg,
    scene_lib_cfg, args,
):
    from protomotions.utils.config_utils import import_experiment_relative_eval_overrides

    import_experiment_relative_eval_overrides("mimic_manipulator.py")(
        robot_cfg, simulator_cfg, env_cfg, agent_cfg, terrain_cfg, motion_lib_cfg,
        scene_lib_cfg, args,
    )
    if agent_cfg is not None and getattr(agent_cfg, "expert_model_path", None):
        from protomotions.agents.supervised.expert_utils import get_expert_observation_keys
        from protomotions.utils.config_utils import load_resolved_configs_from_checkpoint

        expert = load_resolved_configs_from_checkpoint(agent_cfg.expert_model_path)
        for key in get_expert_observation_keys(expert["env"], expert["agent"]):
            env_cfg.observation_components.pop(key, None)
        agent_cfg.expert_model_path = None
    if hasattr(agent_cfg, "rollout_actor"):
        from protomotions.agents.supervised.config import RolloutActor

        agent_cfg.rollout_actor = RolloutActor.STUDENT
