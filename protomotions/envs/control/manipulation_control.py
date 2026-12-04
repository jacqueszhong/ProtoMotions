# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Control components for whole-body object manipulation.

Implements the task side of "MaskedManipulator: Versatile Whole-Body
Manipulation" (Tessler et al., SIGGRAPH Asia 2025):

* :class:`MimicManipulatorControl` - dense tracking of a human-object reference
  (stage 1, the PPO teacher). Provides the reference object trajectory,
  reference hand-object contact labels, the three contact phases used by the
  phased contact reward (approach / contact / release), hand-to-object surface
  geometry, an object Basis-Point-Set descriptor, and the contact-based early
  terminations ("prolonged unintended loss of contact for >10 frames" and
  "maintains contact >0.4s after the reference has released").
* :class:`MaskedManipulatorControl` - MaskedMimic-style sparse goals (stage 2,
  the distilled student) extended with sparse *object* goals, plus the two
  evaluation protocols of the paper: ``teleop`` (head + wrists + object, near
  future) and ``object_goal`` (object pose 2 s ahead, re-issued when reached).

Both populate ``ctx.manip`` (:class:`ManipulationContext`).
"""

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, TYPE_CHECKING

import torch
from torch import Tensor

from protomotions.envs.context_views import EnvContext, ManipulationContext
from protomotions.envs.control.mimic_control import MimicControl, MimicControlConfig
from protomotions.envs.control.masked_mimic_control import (
    MaskedMimicControl,
    MaskedMimicControlConfig,
)
from protomotions.simulator.base_simulator.config import (
    MarkerConfig,
    MarkerState,
    VisualizationMarkerConfig,
)
from protomotions.utils import rotations

if TYPE_CHECKING:
    from protomotions.envs.base_env.env import BaseEnv


DEFAULT_HAND_GROUPS = ("all_left_hand_bodies", "all_right_hand_bodies")


@dataclass
class ManipulationFields:
    """Shared manipulation options (mixed into both control configs)."""

    object_index: int = 0  # index of the manipulated object inside each scene
    hand_body_names: Optional[List[str]] = None  # None -> left+right hand groups
    sim_contact_threshold: float = 0.03  # surface distance treated as contact [m]
    approach_window: float = 1.0  # approach phase starts 1 s before contact
    approach_overlap: float = 0.2  # ... and ends 0.2 s after contact starts
    release_window: float = 1.0  # release phase lasts 1 s after contact ends
    num_bps_points: int = 64
    bps_radius: float = 0.3
    bps_seed: int = 0
    enable_contact_terminations: bool = True
    contact_loss_max_steps: int = 10  # paper: >10 consecutive frames
    contact_linger_max_time: float = 0.4  # paper: >0.4 s after release


@dataclass
class MimicManipulatorControlConfig(MimicControlConfig, ManipulationFields):
    _target_: str = (
        "protomotions.envs.control.manipulation_control.MimicManipulatorControl"
    )


@dataclass
class MaskedManipulatorControlConfig(MaskedMimicControlConfig, ManipulationFields):
    _target_: str = (
        "protomotions.envs.control.manipulation_control.MaskedManipulatorControl"
    )
    # Object goal masking (training)
    object_visible_prob: float = 0.6
    object_only_prob: float = 0.15
    # Evaluation protocol: "none" (training-time random masks), "teleop",
    # "object_goal", or "object_only_random"
    eval_mode: str = "none"
    teleop_body_names: Tuple[str, ...] = ("Head", "L_Wrist", "R_Wrist")
    object_goal_horizon: float = 2.0


class ManipulationState:
    """Object reference, contact phases and hand-object geometry bookkeeping."""

    def __init__(self, config: ManipulationFields, env: "BaseEnv"):
        self.config = config
        self.env = env
        device = env.device
        robot_config = env.robot_config
        body_names = robot_config.kinematic_info.body_names

        if config.hand_body_names is not None:
            hand_names = list(config.hand_body_names)
        else:
            hand_names = []
            for group in DEFAULT_HAND_GROUPS:
                hand_names += robot_config.common_naming_to_robot_body_names[group]
        self.hand_body_names = hand_names
        self.hand_body_ids = torch.tensor(
            [body_names.index(n) for n in hand_names], device=device, dtype=torch.long
        )
        self.num_hand_bodies = len(hand_names)
        left = robot_config.common_naming_to_robot_body_names[DEFAULT_HAND_GROUPS[0]]
        self.hand_side = torch.tensor(
            [0 if n in left else 1 for n in hand_names], device=device
        )

        scene_lib = env.scene_lib
        assert scene_lib.num_scenes() > 0, "Manipulation control requires a scene"
        assert getattr(scene_lib, "_object_pointclouds", None) is not None, (
            "Set SceneLibConfig.pointcloud_samples_per_object for manipulation"
        )
        all_envs = torch.arange(env.num_envs, device=device)
        k = config.object_index
        self.pointcloud = scene_lib.get_scene_neutral_pointcloud(all_envs)[:, k].to(
            device
        )  # [N, P, 3] object-local
        self.pointcloud_normals = scene_lib.get_scene_neutral_pointcloud_normals(
            all_envs
        )[:, k].to(device)

        # Basis Point Set: fixed random points in a ball, distance to surface.
        gen = torch.Generator().manual_seed(config.bps_seed)
        dirs = torch.randn(config.num_bps_points, 3, generator=gen)
        dirs = dirs / dirs.norm(dim=-1, keepdim=True)
        radii = torch.rand(config.num_bps_points, 1, generator=gen) ** (1.0 / 3.0)
        self.bps_basis = (dirs * radii * config.bps_radius).to(device)
        self.obj_bps = torch.cdist(
            self.bps_basis.unsqueeze(0).expand(env.num_envs, -1, -1), self.pointcloud
        ).min(dim=-1)[0]

        self._build_contact_phases()

        n = env.num_envs
        self.contact_loss_steps = torch.zeros(n, 2, device=device, dtype=torch.long)
        self.contact_linger_steps = torch.zeros(n, 2, device=device, dtype=torch.long)
        self._last_ctx: Optional[ManipulationContext] = None

    # ------------------------------------------------------------------
    # Reference contact phases (precomputed per motion-lib frame)
    # ------------------------------------------------------------------
    def _build_contact_phases(self):
        motion_lib = self.env.motion_lib
        contacts = getattr(motion_lib, "contacts", None)
        assert contacts is not None, (
            "Motion file needs hand-object contact labels in rigid_body_contacts; "
            "see data/scripts/prepare_masked_manipulator_teapot.py"
        )
        c = (contacts[:, self.hand_body_ids] > 0.5).to(self.env.device)  # [F, H]
        num_frames_total = c.shape[0]
        device = c.device
        starts = motion_lib.length_starts.to(device)
        nframes = motion_lib.motion_num_frames.to(device)
        dts = motion_lib.motion_dt.to(device)
        frame_motion = torch.repeat_interleave(
            torch.arange(len(starts), device=device), nframes
        )
        f = torch.arange(num_frames_total, device=device)
        seg_start = starts[frame_motion]
        seg_end = seg_start + nframes[frame_motion] - 1  # inclusive
        fps = 1.0 / dts[frame_motion]

        cs = torch.cat([torch.zeros(1, c.shape[1], device=device), c.float().cumsum(0)])

        def count(lo, hi):  # inclusive range, per-frame bounds, empty if hi < lo
            lo_c = lo.clamp(min=0)
            hi_c = hi.clamp(max=num_frames_total - 1)
            res = cs[(hi_c + 1).clamp(min=0)] - cs[lo_c]
            return torch.where((hi_c >= lo_c).unsqueeze(-1), res, torch.zeros_like(res))

        w_app = (self.config.approach_window * fps).round().long()
        w_ovl = (self.config.approach_overlap * fps).round().long()
        w_rel = (self.config.release_window * fps).round().long()

        future_any = count(f + 1, torch.minimum(f + w_app, seg_end)) > 0
        lo = torch.maximum(f - w_ovl, seg_start)
        recent_len = (f - lo + 1).unsqueeze(-1).float()
        started_recently = c & (count(lo, f) < recent_len)
        past_any = count(torch.maximum(f - w_rel, seg_start), f - 1) > 0

        self.ref_contact_frames = c
        self.approach_frames = (~c & future_any) | started_recently
        self.release_frames = ~c & past_any & ~self.approach_frames
        self._frame_starts = starts
        self._frame_counts = nframes
        self._frame_dts = dts

    def _frame_index(self, motion_ids: Tensor, times: Tensor) -> Tensor:
        dt = self._frame_dts[motion_ids]
        idx = torch.round(times / dt).long()
        idx = torch.minimum(idx.clamp(min=0), self._frame_counts[motion_ids] - 1)
        return self._frame_starts[motion_ids] + idx

    # ------------------------------------------------------------------
    # Geometry
    # ------------------------------------------------------------------
    def closest_surface(self, pos, obj_pos, obj_rot, env_ids):
        """Closest sampled object-surface point per body.

        Args:
            pos: [n, H, 3] body positions (world).
            obj_pos/obj_rot: [n, 3] / [n, 4] object pose (w-last).
        Returns: closest points [n, H, 3], normals [n, H, 3], distances [n, H].
        """
        pc = self.pointcloud[env_ids]
        pcn = self.pointcloud_normals[env_ids]
        num_bodies = pos.shape[1]
        rot_e = obj_rot.unsqueeze(1).expand(-1, num_bodies, -1)
        local = rotations.quat_rotate_inverse(
            rot_e.reshape(-1, 4), (pos - obj_pos.unsqueeze(1)).reshape(-1, 3), True
        ).view(-1, num_bodies, 3)
        dist, idx = torch.cdist(local, pc).min(dim=-1)
        gather_idx = idx.unsqueeze(-1).expand(-1, -1, 3)
        cl = torch.gather(pc, 1, gather_idx)
        cn = torch.gather(pcn, 1, gather_idx)
        world = rotations.quat_rotate(rot_e.reshape(-1, 4), cl.reshape(-1, 3), True)
        world = world.view(-1, num_bodies, 3) + obj_pos.unsqueeze(1)
        normal = rotations.quat_rotate(rot_e.reshape(-1, 4), cn.reshape(-1, 3), True)
        return world, normal.view(-1, num_bodies, 3), dist

    def ref_object_pose(self, env_ids: Tensor, times: Tensor) -> Tuple[Tensor, Tensor]:
        """Reference pose of the manipulated object at ``times`` [n] or [n, S]."""
        flat_times = times.reshape(-1)
        reps = flat_times.shape[0] // env_ids.shape[0]
        flat_envs = env_ids.repeat_interleave(reps)
        state = self.env.scene_lib.get_scene_pose(flat_envs, flat_times)
        k = self.config.object_index
        pos = state.root_pos[:, k] + self.env.respawn_root_offset[flat_envs]
        pos = pos + self.env.config.ref_object_respawn_offset * torch.tensor(
            [0.0, 0.0, 1.0], device=pos.device
        )
        rot = state.root_rot[:, k]
        shape = times.shape
        return pos.view(*shape, 3), rot.view(*shape, 4)

    # ------------------------------------------------------------------
    # Context
    # ------------------------------------------------------------------
    def build(
        self,
        ctx: EnvContext,
        env_ids: Optional[Tensor],
        motion_ids: Tensor,
        motion_times: Tensor,
        future_times: Tensor,
        extra: Optional[Dict[str, Tensor]] = None,
    ) -> ManipulationContext:
        env = self.env
        all_ids = (
            torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
        )
        k = self.config.object_index
        obj_state = env.simulator.get_object_root_state(env_ids)
        obj_pos = obj_state.root_pos[:, k]
        obj_rot = obj_state.root_rot[:, k]
        obj_vel = obj_state.root_vel[:, k]
        obj_ang_vel = obj_state.root_ang_vel[:, k]

        ref_obj_pos, ref_obj_rot = self.ref_object_pose(all_ids, motion_times)
        future_obj_pos, future_obj_rot = self.ref_object_pose(all_ids, future_times)

        frame = self._frame_index(motion_ids, motion_times)
        num_future = future_times.shape[1]
        future_frames = self._frame_index(
            motion_ids.unsqueeze(-1).expand(-1, num_future).reshape(-1),
            future_times.reshape(-1),
        )
        ref_contacts = self.ref_contact_frames[frame]
        future_contacts = self.ref_contact_frames[future_frames].view(
            -1, num_future, self.num_hand_bodies
        )

        robot_state = ctx.current
        hand_pos = robot_state.rigid_body_pos[:, self.hand_body_ids]
        sim_pts, sim_n, sim_d = self.closest_surface(hand_pos, obj_pos, obj_rot, all_ids)
        ref_hand_pos = ctx.mimic.ref_state.rigid_body_pos[:, self.hand_body_ids]
        _, ref_n, ref_d = self.closest_surface(
            ref_hand_pos, ref_obj_pos, ref_obj_rot, all_ids
        )
        forces = getattr(ctx, "current_contact_force_magnitudes", None)
        if forces is not None:
            hand_forces = forces[:, self.hand_body_ids]
        else:
            hand_forces = torch.zeros_like(sim_d)

        fields = dict(
            obj_pos=obj_pos,
            obj_rot=obj_rot,
            obj_vel=obj_vel,
            obj_ang_vel=obj_ang_vel,
            ref_obj_pos=ref_obj_pos,
            ref_obj_rot=ref_obj_rot,
            future_obj_pos=future_obj_pos,
            future_obj_rot=future_obj_rot,
            ref_contacts=ref_contacts,
            future_contacts=future_contacts,
            phase_approach=self.approach_frames[frame],
            phase_contact=ref_contacts,
            phase_release=self.release_frames[frame],
            hand_pos=hand_pos,
            sim_closest_pts=sim_pts,
            sim_closest_normals=sim_n,
            sim_surface_dist=sim_d,
            ref_hand_pos=ref_hand_pos,
            ref_closest_normals=ref_n,
            ref_surface_dist=ref_d,
            hand_contact_forces=hand_forces,
            obj_bps=self.obj_bps[all_ids],
        )
        if extra:
            fields.update(extra)
        manip = ManipulationContext(**fields)
        if env_ids is None:
            self._last_ctx = manip
        return manip

    # ------------------------------------------------------------------
    # Terminations
    # ------------------------------------------------------------------
    def reset(self, env_ids: Tensor):
        self.contact_loss_steps[env_ids] = 0
        self.contact_linger_steps[env_ids] = 0

    def _per_hand_any(self, x: Tensor) -> Tensor:
        out = torch.zeros(x.shape[0], 2, dtype=torch.bool, device=x.device)
        for side in (0, 1):
            out[:, side] = x[:, self.hand_side == side].any(dim=-1)
        return out

    def contact_terminations(self) -> Tensor:
        num_envs = self.env.num_envs
        if not self.config.enable_contact_terminations or self._last_ctx is None:
            return torch.zeros(num_envs, dtype=torch.bool, device=self.env.device)
        m = self._last_ctx
        ref_hand = self._per_hand_any(m.ref_contacts)
        released = self._per_hand_any(m.phase_release) & ~ref_hand
        sim_hand = self._per_hand_any(
            m.sim_surface_dist < self.config.sim_contact_threshold
        )
        lost = ref_hand & ~sim_hand
        linger = released & sim_hand
        self.contact_loss_steps = torch.where(lost, self.contact_loss_steps + 1, 0)
        self.contact_linger_steps = torch.where(linger, self.contact_linger_steps + 1, 0)
        max_linger = int(round(self.config.contact_linger_max_time / self.env.dt))
        term = (self.contact_loss_steps > self.config.contact_loss_max_steps).any(-1)
        term |= (self.contact_linger_steps > max_linger).any(-1)
        self.env.extras["manip/contact_loss_term"] = (
            (self.contact_loss_steps > self.config.contact_loss_max_steps).any(-1).float()
        )
        self.env.extras["manip/contact_linger_term"] = (
            (self.contact_linger_steps > max_linger).any(-1).float()
        )
        return term


def _motion_ids_times(env, ctx):
    env_ids = getattr(ctx, "env_ids", None)
    if env_ids is None:
        return env_ids, env.motion_manager.motion_ids, env.motion_manager.motion_times
    return (
        env_ids,
        env.motion_manager.motion_ids[env_ids],
        env.motion_manager.motion_times[env_ids],
    )


def _object_marker_cfgs(headless: bool):
    if headless:
        return {}
    return {
        "object_target_marker": VisualizationMarkerConfig(
            type="sphere", color=(0.6, 0.0, 0.8), markers=[MarkerConfig(size="regular")]
        )
    }


class MimicManipulatorControl(MimicControl):
    """Dense human+object tracking control (MimicManipulator teacher)."""

    config: MimicManipulatorControlConfig

    def __init__(self, config: MimicManipulatorControlConfig, env: "BaseEnv"):
        super().__init__(config, env)
        self.manip = ManipulationState(config, env)

    def reset(self, env_ids: Tensor):
        super().reset(env_ids)
        self.manip.reset(env_ids)

    def check_resets_and_terminations(self) -> Tuple[Tensor, Tensor]:
        reset_buf, terminate_buf = super().check_resets_and_terminations()
        contact_term = self.manip.contact_terminations()
        return reset_buf | contact_term, terminate_buf | contact_term

    def populate_context(self, ctx: EnvContext) -> None:
        super().populate_context(ctx)
        env_ids, motion_ids, motion_times = _motion_ids_times(self.env, ctx)
        future_times = motion_times.unsqueeze(-1) + self._future_time_offsets()
        lengths = self.env.motion_lib.get_motion_length(motion_ids).unsqueeze(-1)
        future_times = torch.minimum(future_times, lengths)
        ctx.manip = self.manip.build(ctx, env_ids, motion_ids, motion_times, future_times)

    def create_visualization_markers(self, headless: bool):
        markers = super().create_visualization_markers(headless)
        markers.update(_object_marker_cfgs(headless))
        return markers

    def get_markers_state(self) -> Dict[str, MarkerState]:
        markers = super().get_markers_state()
        if self.env.simulator.headless:
            return markers
        ids = torch.arange(self.env.num_envs, device=self.env.device)
        pos, _ = self.manip.ref_object_pose(ids, self.env.motion_manager.motion_times)
        markers["object_target_marker"] = MarkerState(
            translation=pos.view(-1, 1, 3),
            orientation=torch.zeros(self.env.num_envs, 1, 4, device=self.env.device),
        )
        return markers


class MaskedManipulatorControl(MaskedMimicControl):
    """Sparse human + object goal conditioning (MaskedManipulator student)."""

    config: MaskedManipulatorControlConfig

    def __init__(self, config: MaskedManipulatorControlConfig, env: "BaseEnv"):
        super().__init__(config, env)
        self.manip = ManipulationState(config, env)
        k = config.num_masked_future_steps
        self.object_masks = torch.zeros(
            env.num_envs, k, 2, dtype=torch.bool, device=env.device
        )
        self.goal_times = torch.zeros(env.num_envs, device=env.device)
        body_list = self.conditionable_body_ids.tolist()
        names = self._all_body_names
        if config.eval_mode == "teleop":
            missing = [n for n in config.teleop_body_names if n not in names]
            assert not missing, f"Unknown teleop bodies {missing}"
            self.teleop_slots = torch.tensor(
                [body_list.index(names.index(n)) for n in config.teleop_body_names],
                device=env.device,
            )

    # ------------------------------ training masks ------------------------------
    def _shift_and_sample_body_masks(self, env_ids: Tensor):
        super()._shift_and_sample_body_masks(env_ids)
        n = len(env_ids)
        if n == 0:
            return
        device = self.env.device
        k = self.config.num_masked_future_steps
        body_masks = self.masked_mimic_target_bodies_masks[env_ids].view(n, k, -1)
        pose_hidden = ~body_masks[:, -1].any(-1)

        obj = self.object_masks[env_ids].roll(shifts=-1, dims=1)
        visible = torch.rand(n, device=device) < self.config.object_visible_prob
        state = torch.randint(0, 3, (n,), device=device)
        new = torch.stack([(state <= 1) & visible, (state >= 1) & visible], dim=-1)
        new[pose_hidden] = False

        only = torch.rand(n, device=device) < self.config.object_only_prob
        body_masks[only, -1] = False
        new[only] = True
        obj[:, -1] = new
        self.object_masks[env_ids] = obj
        self.masked_mimic_target_bodies_masks[env_ids] = body_masks.reshape(n, -1)
        self.masked_mimic_target_poses_masks[env_ids] = body_masks.any(-1) | obj.any(-1)

    # ------------------------------ eval protocols ------------------------------
    def _apply_eval_conditioning(self, env_ids: Tensor, new_episode: bool):
        mode = self.config.eval_mode
        if mode == "none" or len(env_ids) == 0:
            return
        n = len(env_ids)
        k = self.config.num_masked_future_steps
        device = self.env.device
        t = self.env.motion_manager.motion_times[env_ids]
        lengths = self.env.motion_lib.motion_lengths[
            self.env.motion_manager.motion_ids[env_ids]
        ]
        body_masks = torch.zeros(
            n, k, self.num_conditionable_bodies, 2, dtype=torch.bool, device=device
        )
        obj_masks = torch.zeros(n, k, 2, dtype=torch.bool, device=device)
        if mode == "teleop":
            steps = torch.arange(1, k + 1, device=device, dtype=torch.float)
            times = torch.minimum(t.unsqueeze(-1) + steps * self.env.dt, lengths.unsqueeze(-1))
            body_masks[:, :, self.teleop_slots, :] = True
            obj_masks[:] = True
            pose_masks = torch.ones(n, k, dtype=torch.bool, device=device)
        elif mode == "object_goal":
            if new_episode:
                self.goal_times[env_ids] = torch.minimum(
                    t + self.config.object_goal_horizon, lengths
                )
            reached = t >= self.goal_times[env_ids] - 1e-6
            new_goal = torch.minimum(
                self.goal_times[env_ids] + self.config.object_goal_horizon, lengths
            )
            self.goal_times[env_ids] = torch.where(
                reached, new_goal, self.goal_times[env_ids]
            )
            goal = torch.maximum(self.goal_times[env_ids], t + self.env.dt)
            times = goal.unsqueeze(-1).expand(-1, k).clone()
            obj_masks[:, 0] = True
            pose_masks = torch.zeros(n, k, dtype=torch.bool, device=device)
            pose_masks[:, 0] = True
        else:
            raise ValueError(f"Unknown eval_mode {mode}")
        self.target_times[env_ids] = times
        self.masked_mimic_target_bodies_masks[env_ids] = body_masks.view(n, -1)
        self.object_masks[env_ids] = obj_masks
        self.masked_mimic_target_poses_masks[env_ids] = pose_masks

    def reset(self, env_ids: Tensor):
        if len(env_ids) > 0:
            self.object_masks[env_ids] = False
        super().reset(env_ids)
        self.manip.reset(env_ids)
        self._apply_eval_conditioning(env_ids, new_episode=True)

    def step(self):
        if self.config.eval_mode == "none":
            super().step()
            return
        ids = torch.arange(self.env.num_envs, device=self.env.device)
        self._apply_eval_conditioning(ids, new_episode=False)

    def check_resets_and_terminations(self) -> Tuple[Tensor, Tensor]:
        reset_buf, terminate_buf = super().check_resets_and_terminations()
        contact_term = self.manip.contact_terminations()
        return reset_buf | contact_term, terminate_buf | contact_term

    def populate_context(self, ctx: EnvContext) -> None:
        super().populate_context(ctx)  # ctx.mimic + ctx.masked_mimic
        env_ids, motion_ids, motion_times = _motion_ids_times(self.env, ctx)
        future_times = motion_times.unsqueeze(-1) + self._future_time_offsets()
        lengths = self.env.motion_lib.get_motion_length(motion_ids).unsqueeze(-1)
        future_times = torch.minimum(future_times, lengths)
        target_times = torch.minimum(ctx.masked_mimic.target_times, lengths)
        all_ids = (
            torch.arange(self.env.num_envs, device=self.env.device)
            if env_ids is None
            else env_ids
        )
        target_obj_pos, target_obj_rot = self.manip.ref_object_pose(all_ids, target_times)
        obj_masks = self.object_masks if env_ids is None else self.object_masks[env_ids]
        ctx.manip = self.manip.build(
            ctx,
            env_ids,
            motion_ids,
            motion_times,
            future_times,
            extra=dict(
                target_obj_pos=target_obj_pos,
                target_obj_rot=target_obj_rot,
                target_obj_masks=obj_masks,
            ),
        )

    def create_visualization_markers(self, headless: bool):
        markers = super().create_visualization_markers(headless)
        markers.update(_object_marker_cfgs(headless))
        return markers

    def get_markers_state(self) -> Dict[str, MarkerState]:
        markers = super().get_markers_state()
        if self.env.simulator.headless or not self._initialized:
            return markers
        n = self.env.num_envs
        ids = torch.arange(n, device=self.env.device)
        visible = self.object_masks[..., 0]
        first = torch.argmax(visible.float(), dim=1)
        times = self.target_times[ids, first]
        pos, _ = self.manip.ref_object_pose(ids, times)
        pos = torch.where(visible.any(1, keepdim=True), pos, pos + 100.0)
        markers["object_target_marker"] = MarkerState(
            translation=pos.view(n, 1, 3),
            orientation=torch.zeros(n, 1, 4, device=self.env.device),
        )
        return markers
