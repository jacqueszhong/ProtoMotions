# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Kernels and component factories for whole-body object manipulation.

Observation, reward, termination and evaluation kernels for
MimicManipulator / MaskedManipulator (Tessler et al., SIGGRAPH Asia 2025).
All kernels are pure tensor functions; the ``*_factory`` helpers bind them to
``EnvContext.manip`` (populated by
:mod:`protomotions.envs.control.manipulation_control`).

Reward design (paper Eq. 1 and App. C) is multiplicative:
``R = r_pose * r_contact * r_energy * r_interaction`` where every term is
``exp(-w * cost)``. See :func:`mimic_manipulator_rewards_factory`.
"""

from typing import Dict

import torch
from torch import Tensor

from protomotions.envs.context_views import EnvContext
from protomotions.envs.mdp_component import MdpComponent
from protomotions.utils.rotations import (
    calc_heading_quat_inv,
    quat_conjugate,
    quat_diff_norm,
    quat_mul,
    quat_rotate,
    quat_to_tan_norm,
)


# =============================================================================
# Helpers
# =============================================================================


def _heading_rotate(heading_inv: Tensor, v: Tensor) -> Tensor:
    """Rotate vectors [N, ..., 3] by per-env heading quaternion [N, 4]."""
    shape = v.shape
    q = heading_inv.view(shape[0], *([1] * (v.dim() - 2)), 4).expand(*shape[:-1], 4)
    return quat_rotate(q.reshape(-1, 4), v.reshape(-1, 3), True).view(shape)


def _heading_quat(heading_inv: Tensor, q: Tensor) -> Tensor:
    shape = q.shape
    h = heading_inv.view(shape[0], *([1] * (q.dim() - 2)), 4).expand(*shape)
    return quat_mul(h.reshape(-1, 4), q.reshape(-1, 4), True).view(shape)


def _tan_norm(q: Tensor) -> Tensor:
    return quat_to_tan_norm(q.reshape(-1, 4), True).view(*q.shape[:-1], 6)


def _object_target_features(
    root_pos: Tensor,
    root_rot: Tensor,
    obj_pos: Tensor,
    obj_rot: Tensor,
    target_pos: Tensor,
    target_rot: Tensor,
):
    """Per-target translation (6) and rotation (12) features [N, S, *]."""
    h = calc_heading_quat_inv(root_rot, True)
    num_steps = target_pos.shape[1]
    d_obj = _heading_rotate(h, target_pos - obj_pos.unsqueeze(1))
    d_root = _heading_rotate(h, target_pos - root_pos.unsqueeze(1))
    obj_rot_e = obj_rot.unsqueeze(1).expand(-1, num_steps, -1)
    rel = quat_mul(
        quat_conjugate(obj_rot_e.reshape(-1, 4), True), target_rot.reshape(-1, 4), True
    ).view(-1, num_steps, 4)
    trans = torch.cat([d_obj, d_root], dim=-1)
    rot = torch.cat([_tan_norm(rel), _tan_norm(_heading_quat(h, target_rot))], dim=-1)
    return trans, rot


# =============================================================================
# Observation kernels
# =============================================================================


def compute_object_state_obs(
    root_pos: Tensor,
    root_rot: Tensor,
    obj_pos: Tensor,
    obj_rot: Tensor,
    obj_vel: Tensor,
    obj_ang_vel: Tensor,
) -> Tensor:
    """Object pose (3+6) and velocities (3+3) in the root heading frame [N, 15]."""
    h = calc_heading_quat_inv(root_rot, True)
    p = quat_rotate(h, obj_pos - root_pos, True)
    r = quat_to_tan_norm(quat_mul(h, obj_rot, True), True)
    v = quat_rotate(h, obj_vel, True)
    w = quat_rotate(h, obj_ang_vel, True)
    return torch.cat([p, r, v, w], dim=-1)


def compute_scene_objects_obs(
    root_pos: Tensor, root_rot: Tensor, object_pos: Tensor, object_rot: Tensor
) -> Tensor:
    """All scene objects (object + table) pose in the root heading frame [N, M*9]."""
    h = calc_heading_quat_inv(root_rot, True)
    p = _heading_rotate(h, object_pos - root_pos.unsqueeze(1))
    r = _tan_norm(_heading_quat(h, object_rot))
    return torch.cat([p, r], dim=-1).reshape(root_pos.shape[0], -1)


def compute_object_future_obs(
    root_pos: Tensor,
    root_rot: Tensor,
    obj_pos: Tensor,
    obj_rot: Tensor,
    future_obj_pos: Tensor,
    future_obj_rot: Tensor,
) -> Tensor:
    """Dense future object targets relative to current object and root [N, S*18]."""
    trans, rot = _object_target_features(
        root_pos, root_rot, obj_pos, obj_rot, future_obj_pos, future_obj_rot
    )
    return torch.cat([trans, rot], dim=-1).reshape(root_pos.shape[0], -1)


def compute_masked_object_targets(
    root_pos: Tensor,
    root_rot: Tensor,
    obj_pos: Tensor,
    obj_rot: Tensor,
    target_obj_pos: Tensor,
    target_obj_rot: Tensor,
    target_obj_masks: Tensor,
) -> Tensor:
    """Sparse object goals, hidden components zeroed [N, K*18]."""
    trans, rot = _object_target_features(
        root_pos, root_rot, obj_pos, obj_rot, target_obj_pos, target_obj_rot
    )
    m = target_obj_masks.float()
    feats = torch.cat([trans * m[..., :1], rot * m[..., 1:]], dim=-1)
    return feats.reshape(root_pos.shape[0], -1)


def compute_hand_object_vectors(
    root_rot: Tensor, hand_pos: Tensor, closest_pts: Tensor
) -> Tensor:
    """Vector from each hand body to the closest object surface point [N, H*3]."""
    h = calc_heading_quat_inv(root_rot, True)
    return _heading_rotate(h, closest_pts - hand_pos).reshape(root_rot.shape[0], -1)


def flatten_float(x: Tensor) -> Tensor:
    return x.reshape(x.shape[0], -1).float()


# =============================================================================
# Reward kernels (each returns exp(-w * cost) in (0, 1])
# =============================================================================


def compute_obj_pos_rew(
    obj_pos: Tensor, ref_obj_pos: Tensor, coefficient: float = -100.0
) -> Tensor:
    return torch.exp(coefficient * (obj_pos - ref_obj_pos).pow(2).sum(-1))


def compute_obj_rot_rew(
    obj_rot: Tensor, ref_obj_rot: Tensor, coefficient: float = -1.0
) -> Tensor:
    return torch.exp(coefficient * quat_diff_norm(obj_rot, ref_obj_rot, True))


def compute_pow_exp_rew(
    dof_forces: Tensor, dof_vel: Tensor, coefficient: float = -2e-5
) -> Tensor:
    return torch.exp(coefficient * (dof_forces * dof_vel).abs().sum(-1))


def compute_hand_force_rew(
    hand_contact_forces: Tensor, coefficient: float = -1e-5
) -> Tensor:
    """Interaction term: discourage large finger contact forces (penetration)."""
    return torch.exp(coefficient * hand_contact_forces.sum(-1))


def compute_contact_guidance_rew(
    phase_mask: Tensor,
    hand_pos: Tensor,
    ref_hand_pos: Tensor,
    sim_surface_dist: Tensor,
    ref_surface_dist: Tensor,
    sim_closest_normals: Tensor,
    ref_closest_normals: Tensor,
    coefficient: float = -10.0,
    normal_coefficient: float = -1.0,
) -> Tensor:
    """Approach / release guidance (paper Fig. 2a,c and App. C).

    For the bodies active in the phase: position error to the reference plus the
    mismatch of the body-to-surface distance, and surface-normal alignment
    ``(1 - cos)/2``. Uses the mean over active bodies; 1 when none is active.
    """
    m = phase_mask.float()
    cnt = m.sum(-1).clamp(min=1.0)
    cost = (ref_hand_pos - hand_pos).norm(dim=-1) + (
        ref_surface_dist - sim_surface_dist
    ).abs()
    cos = (sim_closest_normals * ref_closest_normals).sum(-1)
    ncost = (1.0 - cos) * 0.5
    return torch.exp(
        coefficient * (cost * m).sum(-1) / cnt
        + normal_coefficient * (ncost * m).sum(-1) / cnt
    )


def compute_contact_engagement_rew(
    phase_contact: Tensor,
    sim_surface_dist: Tensor,
    contact_threshold: float = 0.03,
    coefficient: float = -2.0,
) -> Tensor:
    """During contact: ``prod_j exp(-2 d_j)``, d=0 for bodies already in contact."""
    d = torch.where(
        sim_surface_dist < contact_threshold,
        torch.zeros_like(sim_surface_dist),
        sim_surface_dist,
    )
    return torch.exp(coefficient * (d * phase_contact.float()).sum(-1))


# =============================================================================
# Termination / evaluation kernels
# =============================================================================


def object_pos_error(obj_pos: Tensor, ref_obj_pos: Tensor) -> Tensor:
    return (obj_pos - ref_obj_pos).norm(dim=-1)


def compute_object_pos_error_term(
    obj_pos: Tensor, ref_obj_pos: Tensor, threshold: float = 0.1
) -> Tensor:
    return object_pos_error(obj_pos, ref_obj_pos) > threshold


def object_rot_error(obj_rot: Tensor, ref_obj_rot: Tensor) -> Tensor:
    return quat_diff_norm(obj_rot, ref_obj_rot, True)


def object_height_above_ref_start(obj_pos: Tensor, ref_obj_pos: Tensor) -> Tensor:
    return obj_pos[:, 2] - ref_obj_pos[:, 2]


# =============================================================================
# Factories
# =============================================================================

M = EnvContext.manip


def object_obs_factories(include_scene: bool = True) -> Dict[str, MdpComponent]:
    """Object-centric observations shared by teacher and student."""
    comps = {
        "manip_object_state": MdpComponent(
            compute_func=compute_object_state_obs,
            dynamic_vars={
                "root_pos": EnvContext.current.root_pos,
                "root_rot": EnvContext.current.root_rot,
                "obj_pos": M.obj_pos,
                "obj_rot": M.obj_rot,
                "obj_vel": M.obj_vel,
                "obj_ang_vel": M.obj_ang_vel,
            },
        ),
        "manip_hand_object_vectors": MdpComponent(
            compute_func=compute_hand_object_vectors,
            dynamic_vars={
                "root_rot": EnvContext.current.root_rot,
                "hand_pos": M.hand_pos,
                "closest_pts": M.sim_closest_pts,
            },
        ),
        "manip_object_bps": MdpComponent(
            compute_func=flatten_float, dynamic_vars={"x": M.obj_bps}
        ),
    }
    if include_scene:
        comps["manip_scene_objects"] = MdpComponent(
            compute_func=compute_scene_objects_obs,
            dynamic_vars={
                "root_pos": EnvContext.current.root_pos,
                "root_rot": EnvContext.current.root_rot,
                "object_pos": EnvContext.scene.object_pos,
                "object_rot": EnvContext.scene.object_rot,
            },
        )
    return comps


def object_future_obs_factories() -> Dict[str, MdpComponent]:
    """Dense future object targets + contact indicators (teacher goal g_track)."""
    return {
        "manip_object_future": MdpComponent(
            compute_func=compute_object_future_obs,
            dynamic_vars={
                "root_pos": EnvContext.current.root_pos,
                "root_rot": EnvContext.current.root_rot,
                "obj_pos": M.obj_pos,
                "obj_rot": M.obj_rot,
                "future_obj_pos": M.future_obj_pos,
                "future_obj_rot": M.future_obj_rot,
            },
        ),
        "manip_future_contacts": MdpComponent(
            compute_func=flatten_float, dynamic_vars={"x": M.future_contacts}
        ),
    }


def masked_object_target_factories() -> Dict[str, MdpComponent]:
    """Sparse object goals for the MaskedManipulator student."""
    return {
        "manip_masked_object_targets": MdpComponent(
            compute_func=compute_masked_object_targets,
            dynamic_vars={
                "root_pos": EnvContext.current.root_pos,
                "root_rot": EnvContext.current.root_rot,
                "obj_pos": M.obj_pos,
                "obj_rot": M.obj_rot,
                "target_obj_pos": M.target_obj_pos,
                "target_obj_rot": M.target_obj_rot,
                "target_obj_masks": M.target_obj_masks,
            },
        ),
        "manip_masked_object_masks": MdpComponent(
            compute_func=flatten_float, dynamic_vars={"x": M.target_obj_masks}
        ),
    }


def mimic_manipulator_rewards_factory(
    gt_coef: float = -100.0,
    gr_coef: float = -2.0,
    gv_coef: float = -0.2,
    gav_coef: float = -0.02,
    pow_coef: float = -2e-5,
    force_coef: float = -1e-5,
    obj_pos_coef: float = -100.0,
    obj_rot_coef: float = -1.0,
    guidance_coef: float = -10.0,
    normal_coef: float = -1.0,
    engagement_coef: float = -2.0,
    contact_threshold: float = 0.03,
    use_contact_guidance: bool = True,
) -> Dict[str, MdpComponent]:
    """Multiplicative MimicManipulator reward (paper Eq. 1, App. C)."""
    from protomotions.envs.rewards import (
        compute_gt_rew,
        compute_gr_rew,
        compute_gv_rew,
        compute_gav_rew,
    )

    mult = {"multiplicative": True}
    ref = EnvContext.mimic.ref_state
    cur = EnvContext.current
    rewards = {
        "r_ht": MdpComponent(
            compute_func=compute_gt_rew,
            dynamic_vars={
                "current_rigid_body_pos": cur.rigid_body_pos,
                "ref_rigid_body_pos": ref.rigid_body_pos,
            },
            static_params={"coefficient": gt_coef, **mult},
        ),
        "r_hr": MdpComponent(
            compute_func=compute_gr_rew,
            dynamic_vars={
                "current_rigid_body_rot": cur.rigid_body_rot,
                "ref_rigid_body_rot": ref.rigid_body_rot,
            },
            static_params={"coefficient": gr_coef, **mult},
        ),
        "r_hv": MdpComponent(
            compute_func=compute_gv_rew,
            dynamic_vars={
                "current_rigid_body_vel": cur.rigid_body_vel,
                "ref_rigid_body_vel": ref.rigid_body_vel,
            },
            static_params={"coefficient": gv_coef, **mult},
        ),
        "r_hw": MdpComponent(
            compute_func=compute_gav_rew,
            dynamic_vars={
                "current_rigid_body_ang_vel": cur.rigid_body_ang_vel,
                "ref_rigid_body_ang_vel": ref.rigid_body_ang_vel,
            },
            static_params={"coefficient": gav_coef, **mult},
        ),
        "r_pow": MdpComponent(
            compute_func=compute_pow_exp_rew,
            dynamic_vars={"dof_forces": cur.dof_forces, "dof_vel": cur.dof_vel},
            static_params={"coefficient": pow_coef, **mult},
        ),
        "r_penetration": MdpComponent(
            compute_func=compute_hand_force_rew,
            dynamic_vars={"hand_contact_forces": M.hand_contact_forces},
            static_params={"coefficient": force_coef, **mult},
        ),
        "r_ot": MdpComponent(
            compute_func=compute_obj_pos_rew,
            dynamic_vars={"obj_pos": M.obj_pos, "ref_obj_pos": M.ref_obj_pos},
            static_params={"coefficient": obj_pos_coef, **mult},
        ),
        "r_or": MdpComponent(
            compute_func=compute_obj_rot_rew,
            dynamic_vars={"obj_rot": M.obj_rot, "ref_obj_rot": M.ref_obj_rot},
            static_params={"coefficient": obj_rot_coef, **mult},
        ),
    }
    if use_contact_guidance:
        geom = {
            "hand_pos": M.hand_pos,
            "ref_hand_pos": M.ref_hand_pos,
            "sim_surface_dist": M.sim_surface_dist,
            "ref_surface_dist": M.ref_surface_dist,
            "sim_closest_normals": M.sim_closest_normals,
            "ref_closest_normals": M.ref_closest_normals,
        }
        gparams = {"coefficient": guidance_coef, "normal_coefficient": normal_coef, **mult}
        rewards["r_contact_approach"] = MdpComponent(
            compute_func=compute_contact_guidance_rew,
            dynamic_vars={"phase_mask": M.phase_approach, **geom},
            static_params=gparams,
        )
        rewards["r_contact_release"] = MdpComponent(
            compute_func=compute_contact_guidance_rew,
            dynamic_vars={"phase_mask": M.phase_release, **geom},
            static_params=gparams,
        )
        rewards["r_contact_engage"] = MdpComponent(
            compute_func=compute_contact_engagement_rew,
            dynamic_vars={
                "phase_contact": M.phase_contact,
                "sim_surface_dist": M.sim_surface_dist,
            },
            static_params={
                "contact_threshold": contact_threshold,
                "coefficient": engagement_coef,
                **mult,
            },
        )
    return rewards


def object_error_term_factory(threshold: float = 0.1) -> MdpComponent:
    return MdpComponent(
        compute_func=compute_object_pos_error_term,
        dynamic_vars={"obj_pos": M.obj_pos, "ref_obj_pos": M.ref_obj_pos},
        static_params={"threshold": threshold},
    )


def manipulation_evaluation_factories(
    joint_threshold: float = 0.5, object_threshold: float = 0.25
) -> Dict[str, MdpComponent]:
    """Paper Sec. 5 failure: any joint > 50 cm or object > 25 cm from reference."""
    from protomotions.envs.component_factories import (
        gt_error_factory,
        gr_error_factory,
        max_joint_error_factory,
    )

    return {
        "gt_error": gt_error_factory(),
        "gr_error": gr_error_factory(),
        "max_joint_error": max_joint_error_factory(threshold=joint_threshold),
        "object_pos_error": MdpComponent(
            compute_func=object_pos_error,
            dynamic_vars={"obj_pos": M.obj_pos, "ref_obj_pos": M.ref_obj_pos},
            static_params={"threshold": object_threshold},
        ),
        "object_rot_error": MdpComponent(
            compute_func=object_rot_error,
            dynamic_vars={"obj_rot": M.obj_rot, "ref_obj_rot": M.ref_obj_rot},
        ),
    }
