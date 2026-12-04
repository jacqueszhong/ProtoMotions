# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Benchmark MimicManipulator / MaskedManipulator policies (paper Sec. 5 metrics).

Tasks
-----
``track``        dense full-body + object tracking (MimicManipulator; Table 1)
``teleop``       head + wrists + object pose goals in the near future (Table 2)
``object_goal``  object pose goal 2 s ahead, re-issued when reached (Table 3)

Metrics (all episodes start at t=0 of the clip, one episode per env)
-------
* success          - full sequence without failure
* first_interaction- no failure until the reference object reaches its peak
                     height (grasp + lift: first interaction of this clip)
* mpjpe_mm         - mean per-joint position error while not failed
* length_s         - time until first failure (or clip end)
Failure (paper): any joint > 0.5 m or object > 0.25 m from the reference. For
``object_goal`` the body is unconstrained, so failure is object > 0.25 m at a
goal time, or a fall (pelvis below 0.4 m).

Usage::

    python examples/masked_manipulator_benchmark.py --simulator isaaclab \
        --checkpoint results/masked_manipulator_cvae/last.ckpt --task teleop \
        --num-envs 128 --out output/masked_manipulator/bench/cvae_teleop.json
"""
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--simulator", default="isaaclab")
parser.add_argument("--task", choices=["track", "teleop", "object_goal"], default="track")
parser.add_argument("--num-envs", type=int, default=128)
parser.add_argument("--motion-file", default=None)
parser.add_argument("--scenes-file", default=None)
parser.add_argument("--joint-threshold", type=float, default=0.5)
parser.add_argument("--object-threshold", type=float, default=0.25)
parser.add_argument("--seed", type=int, default=0)
parser.add_argument("--out", default=None)
parser.add_argument("--max-depenetration-velocity", type=float, default=None)
parser.add_argument("--headless", action="store_true", default=True)
args = parser.parse_args()

from protomotions.utils.simulator_imports import import_simulator_before_torch  # noqa: E402

AppLauncher = import_simulator_before_torch(args.simulator)

import json  # noqa: E402
import os  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
from lightning.fabric import Fabric  # noqa: E402

from protomotions.utils.fabric_config import FabricConfig  # noqa: E402
from protomotions.utils.hydra_replacement import get_class  # noqa: E402


def build(args):
    ckpt = Path(args.checkpoint)
    cfgs = torch.load(ckpt.parent / "resolved_configs_inference.pt", map_location="cpu",
                      weights_only=False)
    robot_cfg, sim_cfg = cfgs["robot"], cfgs["simulator"]
    terrain_cfg, scene_cfg = cfgs.get("terrain"), cfgs["scene_lib"]
    motion_cfg, env_cfg, agent_cfg = cfgs["motion_lib"], cfgs["env"], cfgs["agent"]

    sim_cfg.num_envs = args.num_envs
    if args.max_depenetration_velocity is not None:
        sim_cfg.sim.physx.max_depenetration_velocity = args.max_depenetration_velocity
    sim_cfg.headless = True
    if args.motion_file:
        motion_cfg.motion_file = args.motion_file
    if args.scenes_file:
        scene_cfg.scene_file = args.scenes_file
    env_cfg.motion_manager.init_start_prob = 1.0
    env_cfg.termination_components = {}

    student = False
    for ctrl in env_cfg.control_components.values():
        if hasattr(ctrl, "enable_contact_terminations"):
            ctrl.enable_contact_terminations = False
        if hasattr(ctrl, "eval_mode"):
            student = True
            ctrl.eval_mode = "none" if args.task == "track" else args.task
    if not student and args.task != "track":
        raise SystemExit("The MimicManipulator teacher only supports --task track")

    fabric = Fabric(**FabricConfig(accelerator="gpu", devices=1, num_nodes=1,
                                   loggers=[], callbacks=[]).as_kwargs())
    fabric.launch()
    fabric.seed_everything(args.seed)
    extra = {}
    if args.simulator == "isaaclab":
        sim_cfg.w_last = True
        app = AppLauncher({"headless": True, "device": str(fabric.device)})
        extra["simulation_app"] = app.app

    from protomotions.simulator.base_simulator.utils import convert_friction_for_simulator
    from protomotions.utils.component_builder import build_all_components

    terrain_cfg, sim_cfg = convert_friction_for_simulator(terrain_cfg, sim_cfg)
    comps = build_all_components(
        terrain_config=terrain_cfg, scene_lib_config=scene_cfg, motion_lib_config=motion_cfg,
        simulator_config=sim_cfg, robot_config=robot_cfg, device=fabric.device, **extra,
    )
    env = get_class(env_cfg._target_)(
        config=env_cfg, robot_config=robot_cfg, device=fabric.device,
        terrain=comps["terrain"], scene_lib=comps["scene_lib"],
        motion_lib=comps["motion_lib"], simulator=comps["simulator"],
    )
    agent = get_class(agent_cfg._target_)(config=agent_cfg, env=env, fabric=fabric,
                                          root_dir=ckpt.parent)
    agent.setup()
    agent.load(str(ckpt), load_env=False, load_training_state=False)
    return env, agent


@torch.no_grad()
def run(env, agent, args):
    device = env.device
    n = env.num_envs
    agent.eval()
    ids = torch.arange(n, device=device)
    obs, _ = env.reset(ids)
    motion_len = float(env.motion_lib.get_motion_length(env.motion_manager.motion_ids[:1]).item())
    num_steps = int(motion_len / env.dt) - 1

    # Reference object peak height -> end of the first (grasp + lift) interaction.
    ctrl = next(iter(env.control_manager.components.values()))
    grid = torch.arange(0, num_steps, device=device, dtype=torch.float) * env.dt
    ref_obj, _ = ctrl.manip.ref_object_pose(ids[:1].repeat(len(grid)), grid)
    t_first = float(grid[ref_obj[:, 2].argmax()].item())

    goal_times = []
    if args.task == "object_goal":
        h = ctrl.config.object_goal_horizon
        t = h
        while t < motion_len:
            goal_times.append(t)
            t += h
        goal_times.append(motion_len - env.dt)

    failed = torch.zeros(n, dtype=torch.bool, device=device)
    fail_time = torch.full((n,), motion_len, device=device)
    err_sum = torch.zeros(n, device=device)
    err_cnt = torch.zeros(n, device=device)
    obj_err_sum = torch.zeros(n, device=device)
    goal_errs = []
    per_step = []
    next_goal = 0
    for step in range(num_steps):
        agent.pre_collect_step(step)
        obs_td = agent.obs_dict_to_tensordict(agent.add_agent_info_to_obs(obs))
        action = agent.evaluator._policy_action(obs_td)
        obs, _, _, _, _ = env.step(action)
        ctx = env.context
        t = float(env.motion_manager.motion_times[0].item())
        cur = ctx.current.rigid_body_pos
        ref = ctx.mimic.ref_state.rigid_body_pos
        jerr = (cur - ref).norm(dim=-1)
        oerr = (ctx.manip.obj_pos - ctx.manip.ref_obj_pos).norm(dim=-1)
        if args.task == "object_goal":
            new_fail = cur[:, 0, 2] < 0.4
            if next_goal < len(goal_times) and t >= goal_times[next_goal] - 1e-4:
                goal_errs.append(oerr.clone())
                new_fail |= oerr > args.object_threshold
                next_goal += 1
        else:
            new_fail = (jerr.max(-1)[0] > args.joint_threshold) | (oerr > args.object_threshold)
        newly = new_fail & ~failed
        fail_time[newly] = t
        failed |= new_fail
        alive = (~failed).float()
        err_sum += jerr.mean(-1) * alive
        obj_err_sum += oerr * alive
        err_cnt += alive
        per_step.append([t, jerr.mean().item(), oerr.mean().item(), alive.mean().item()])

    res = {
        "checkpoint": args.checkpoint,
        "task": args.task,
        "num_episodes": n,
        "motion_length_s": motion_len,
        "first_interaction_end_s": t_first,
        "success": (~failed).float().mean().item(),
        "first_interaction_success": (fail_time > t_first).float().mean().item(),
        "mpjpe_mm": (err_sum.sum() / err_cnt.sum().clamp(min=1)).item() * 1000,
        "object_err_mm": (obj_err_sum.sum() / err_cnt.sum().clamp(min=1)).item() * 1000,
        "length_s": fail_time.mean().item(),
    }
    if goal_errs:
        g = torch.stack(goal_errs, 1)
        res["goal_times_s"] = goal_times
        res["goal_object_err_mm"] = (g.mean(0) * 1000).tolist()
        res["goals_reached_frac"] = (g < args.object_threshold).float().mean().item()
    return res, per_step


def main():
    env, agent = build(args)
    res, per_step = run(env, agent, args)
    print(json.dumps(res, indent=2))
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w") as fh:
            json.dump({**res, "per_step": per_step}, fh, indent=1)
    env.simulator.close() if hasattr(env.simulator, "close") else None


if __name__ == "__main__":
    main()
