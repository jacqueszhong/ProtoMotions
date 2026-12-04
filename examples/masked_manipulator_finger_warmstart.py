# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Finger-prior warm start for the MimicManipulator teacher (compute workaround).

On a single GPU the PPO tracker learns to reach and track the body long before
it discovers a stable finger closure on the object, and the reference grasp is
physically holdable (open-loop reference finger targets keep the object in
hand). This script rolls out the current teacher closed-loop with reference
state initialization, relabels *only the finger DoFs* with the reference PD
targets (other DoFs keep the policy's own mean action), regresses the actor
mean onto those labels, and writes a checkpoint for ``train_agent.py
--checkpoint`` (warm start). Action/observation spaces are unchanged, so the
MaskedManipulator students are unaffected.

Usage::

    python examples/masked_manipulator_finger_warmstart.py \
        --checkpoint results/mimic_manipulator_teapot_prio/last.ckpt \
        --out output/masked_manipulator/ckpt_snapshots/teacher_fingerinit.ckpt
"""
import argparse
import sys

parser = argparse.ArgumentParser()
parser.add_argument("--checkpoint", required=True)
parser.add_argument("--out", required=True)
parser.add_argument("--scenes-file", default=None)
parser.add_argument("--num-envs", type=int, default=256)
parser.add_argument("--collect-steps", type=int, default=400)
parser.add_argument("--reset-every", type=int, default=20)
parser.add_argument("--train-steps", type=int, default=2000)
parser.add_argument("--lr", type=float, default=1e-4)
cli = parser.parse_args()

sys.argv = [sys.argv[0], "--checkpoint", cli.checkpoint, "--task", "track",
            "--num-envs", str(cli.num_envs)]
if cli.scenes_file:
    sys.argv += ["--scenes-file", cli.scenes_file]
sys.path.insert(0, __file__.rsplit("/", 1)[0])
import masked_manipulator_benchmark as B  # noqa: E402  (imports the simulator first)
import torch  # noqa: E402
from tensordict import TensorDict  # noqa: E402

env, agent = B.build(B.args)
device = env.device
mm = env.motion_manager
mm.config.init_start_prob = 0.2
mm.init_start_probs[:] = 0.2

dof_names = env.robot_config.kinematic_info.dof_names
finger = torch.tensor(
    [any(k in n for k in ("Index", "Middle", "Ring", "Pinky", "Thumb")) for n in dof_names],
    device=device,
)
ac = env.config.action_config
off, sc = ac["pd_action_offset"].to(device), ac["pd_action_scale"].to(device)
print(f"finger dofs: {int(finger.sum())}/{len(dof_names)}")

# ---------------------------------------------------------------- collect
obs_buf, lab_buf = [], []
ids = torch.arange(env.num_envs, device=device)
agent.eval()
obs, _ = env.reset(ids)
with torch.no_grad():
    for step in range(cli.collect_steps):
        if step > 0 and step % cli.reset_every == 0:
            obs, _ = env.reset(ids)
        obs_td = agent.obs_dict_to_tensordict(agent.add_agent_info_to_obs(obs))
        out = agent.model(obs_td.clone())
        mean = out["mean_action"]
        ref = env.context.mimic.ref_state.dof_pos
        ref_action = torch.atanh(((ref - off) / sc).clamp(-0.995, 0.995))
        label = torch.where(finger, ref_action, mean)
        obs_buf.append(obs_td.select(*agent.model.in_keys).clone())
        lab_buf.append(label.clone())
        obs, _, _, _, _ = env.step(out["action"])
data = torch.cat(obs_buf, 0)
labels = torch.cat(lab_buf, 0)
print(f"collected {labels.shape[0]} samples")

# ---------------------------------------------------------------- regress
model = agent.model
actor_params = [p for n, p in model.named_parameters() if n.startswith("_actor.") and p.requires_grad]
opt = torch.optim.Adam(actor_params, lr=cli.lr)
model.eval()  # freeze observation normalizers
n = labels.shape[0]
for it in range(cli.train_steps):
    idx = torch.randint(0, n, (4096,), device=device)
    td = data[idx].clone()
    pred = model(td)["mean_action"]
    err = (pred - labels[idx]) ** 2
    loss = err.mean()
    opt.zero_grad()
    loss.backward()
    opt.step()
    if it % 250 == 0 or it == cli.train_steps - 1:
        print(f"it {it} loss {loss.item():.5f} finger {err[:, finger].mean().item():.5f} "
              f"body {err[:, ~finger].mean().item():.5f}")

ck = torch.load(cli.checkpoint, map_location="cpu", weights_only=False)
ck["model"] = {k: v.detach().cpu() for k, v in model.state_dict().items()}
torch.save(ck, cli.out)
print(f"saved {cli.out}")
