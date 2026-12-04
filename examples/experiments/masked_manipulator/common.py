# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Shared settings for MimicManipulator / MaskedManipulator experiments."""

import argparse

# Paper Sec. 5 / App. A physics: friction 1.5, depenetration velocity 100.
GLOBAL_FRICTION = 1.5
DEPENETRATION_VELOCITY = 100.0
POINTCLOUD_SAMPLES = 768

# Dense goal steps for the tracker: next frame and 1 s ahead (30 Hz control).
TRACKER_FUTURE_STEPS = [1, 30]

# Bodies MaskedManipulator can be conditioned on (head/wrists for teleop).
CONDITIONABLE_BODIES = [
    "Pelvis",
    "L_Knee",
    "R_Knee",
    "L_Ankle",
    "R_Ankle",
    "Chest",
    "Head",
    "L_Elbow",
    "R_Elbow",
    "L_Wrist",
    "R_Wrist",
]


def terrain_config(args: argparse.Namespace):
    from protomotions.components.terrains.config import TerrainConfig, TerrainSimConfig

    cfg = TerrainConfig()
    sim = getattr(cfg, "sim_config", None)
    if sim is not None:
        sim.static_friction = GLOBAL_FRICTION
        sim.dynamic_friction = GLOBAL_FRICTION
    return cfg


def scene_lib_config(args: argparse.Namespace):
    from protomotions.components.scene_lib import SceneLibConfig

    scene_file = getattr(args, "scenes_file", None)
    return SceneLibConfig(
        scene_file=scene_file, pointcloud_samples_per_object=POINTCLOUD_SAMPLES
    )


def motion_lib_config(args: argparse.Namespace):
    from protomotions.components.motion_lib import MotionLibConfig

    return MotionLibConfig(motion_file=args.motion_file)


# The stock smplx_humanoid.xml carries a worldbody floor plane; IsaacLab's
# MJCF->USD converter bakes it into the robot asset, putting a second "ground"
# at ~1 m that ejects the character on reset. Use a floor-less copy.
SMPLX_ASSET = "mjcf/smplx_humanoid_nofloor.xml"


def configure_physics(robot_cfg, simulator_cfg):
    """Floor-less SMPL-X asset, hand contact sensors, paper physics settings."""
    if robot_cfg.asset.asset_file_name == "mjcf/smplx_humanoid.xml":
        robot_cfg.asset.asset_file_name = SMPLX_ASSET
    robot_cfg.update_fields(
        contact_bodies=["all_left_hand_bodies", "all_right_hand_bodies"]
    )
    if hasattr(simulator_cfg, "default_robot_friction"):
        simulator_cfg.default_robot_friction = GLOBAL_FRICTION
    physx = getattr(getattr(simulator_cfg, "sim", None), "physx", None)
    if physx is not None and hasattr(physx, "max_depenetration_velocity"):
        physx.max_depenetration_velocity = DEPENETRATION_VELOCITY
