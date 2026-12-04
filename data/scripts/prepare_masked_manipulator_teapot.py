# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Prepare the GRAB teapot-pour clip for MimicManipulator / MaskedManipulator.

MaskedManipulator (Tessler et al., SIGGRAPH Asia 2025) needs, per reference
frame, which bodies are in contact with the manipulated object ("c_hat").  The
packaged clip in ``examples/data/grab_teapot_pour`` ships without such labels,
so we extract them geometrically (paper Sec. 4.1.2 / App. B: "We extract
contacts from the human-object aligned source motion"): a body is in contact
when its reference position is within ``--contact-threshold`` of the object
surface.  Labels are cleaned with a small temporal closing/opening filter.

Outputs (default ``output/masked_manipulator/data``)::

    motions/s1_teapot_pour_1_contacts.motion   # rigid_body_contacts = hand-object contacts
    scenes/teapot_scene.pt                     # teapot (dynamic, 1kg) + table (static)
    objects/teapot.{usda,ply,urdf}             # symlinks to the example assets
    contact_summary.txt

Usage::

    python data/scripts/prepare_masked_manipulator_teapot.py
"""

import argparse
import os
import re
import sys

import numpy as np
import torch
import trimesh
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation as R

sys.path.insert(
    0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
)

from protomotions.components.scene_lib import (  # noqa: E402
    BoxSceneObject,
    MeshSceneObject,
    ObjectOptions,
    Scene,
    SceneLib,
)

# Paper App. A: "we model all objects with a fixed mass of 1[KG] and set the
# restitution at 0.7"; Sec. 5: global friction coefficient 1.5.
OBJECT_MASS = 1.0
OBJECT_FRICTION = 1.5
OBJECT_RESTITUTION = 0.7


def _clean_labels(labels: np.ndarray, min_len: int) -> np.ndarray:
    """Close interior gaps shorter than min_len, then drop segments shorter than min_len."""
    out = labels.copy()
    num_frames = out.shape[0]
    for value in (False, True):
        for j in range(out.shape[1]):
            col = out[:, j]
            start = None
            for f in range(num_frames + 1):
                cur = col[f] if f < num_frames else (not value)
                if cur == value and start is None:
                    start = f
                elif cur != value and start is not None:
                    interior = start > 0 and f < num_frames
                    if f - start < min_len and (interior or value):
                        col[start:f] = not value
                    start = None
            out[:, j] = col
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--src-dir", default="examples/data/grab_teapot_pour")
    parser.add_argument("--clip", default="s1_teapot_pour_1")
    parser.add_argument("--out-dir", default="output/masked_manipulator/data")
    parser.add_argument("--scene-name", default="teapot_scene")
    parser.add_argument("--contact-threshold", type=float, default=0.025)
    parser.add_argument("--min-segment-frames", type=int, default=6)
    parser.add_argument(
        "--collision",
        choices=["sdf", "asset"],
        default="sdf",
        help="sdf: write teapot_sdf.usda with SDF mesh collision. The shipped USD's "
        "default convexDecomposition fills the handle loop, making the GRAB "
        "handle grasp physically impossible.",
    )
    parser.add_argument("--sdf-resolution", type=int, default=256)
    parser.add_argument(
        "--object-max-depenetration",
        type=float,
        default=1.0,
        help="PhysX max depenetration velocity for the teapot [m/s]. The IsaacLab "
        "default is unbounded, so finger penetration ejects a held object.",
    )
    parser.add_argument("--restitution", type=float, default=OBJECT_RESTITUTION)
    parser.add_argument(
        "--mjcf", default="protomotions/data/assets/mjcf/smplx_humanoid.xml"
    )
    args = parser.parse_args()

    src = os.path.abspath(args.src_dir)
    out = os.path.abspath(args.out_dir)
    for sub in ("motions", "scenes", "objects"):
        os.makedirs(os.path.join(out, sub), exist_ok=True)

    body_names = re.findall(r'<body name="([^"]+)"', open(args.mjcf).read())

    motion = torch.load(os.path.join(src, f"{args.clip}.motion"), weights_only=False)
    teapot = np.load(
        os.path.join(src, f"{args.clip}_teapot.npy"), allow_pickle=True
    ).item()
    table = np.load(os.path.join(src, f"{args.clip}_table.npy"), allow_pickle=True).item()

    mesh = trimesh.load(os.path.join(src, "teapot.ply"), force="mesh")
    surface, _ = trimesh.sample.sample_surface(mesh, 50000, seed=0)
    tree = cKDTree(surface)

    pos = motion["rigid_body_pos"].numpy()  # [F, B, 3]
    num_frames, num_bodies = pos.shape[:2]
    assert num_bodies == len(body_names), (num_bodies, len(body_names))
    obj_t = teapot["translation"]
    obj_r = R.from_quat(teapot["rotation"])  # xyzw

    hand_keys = ("Wrist", "Index", "Middle", "Ring", "Pinky", "Thumb")
    hand_ids = [
        i
        for i, n in enumerate(body_names)
        if n[:2] in ("L_", "R_") and any(k in n for k in hand_keys)
    ]

    dist = np.full((num_frames, num_bodies), np.inf, dtype=np.float32)
    for f in range(num_frames):
        local = obj_r[f].inv().apply(pos[f, hand_ids] - obj_t[f])
        d, _ = tree.query(local)
        dist[f, hand_ids] = d

    labels = _clean_labels(dist < args.contact_threshold, args.min_segment_frames)

    motion = dict(motion)
    motion["rigid_body_contacts"] = torch.from_numpy(labels)
    motion_path = os.path.join(out, "motions", f"{args.clip}_contacts.motion")
    torch.save(motion, motion_path)

    # Link object assets into <out>/objects; the scene loader resolves relative
    # mesh paths against the parent of the scenes/ directory (= out).
    for ext in ("usda", "ply", "urdf"):
        dst = os.path.join(out, "objects", f"teapot.{ext}")
        if not os.path.lexists(dst):
            os.symlink(os.path.join(src, f"teapot.{ext}"), dst)

    teapot_usd = os.path.join(out, "objects", "teapot.usda")
    if args.collision == "sdf":
        text = open(os.path.join(src, "teapot.usda")).read()
        old_api = '"PhysicsMeshCollisionAPI", "PhysicsCollisionAPI", "PhysxCollisionAPI"'
        old_approx = 'uniform token physics:approximation = "convexDecomposition"'
        assert old_api in text and old_approx in text, "unexpected teapot.usda layout"
        text = text.replace(old_api, old_api + ', "PhysxSDFMeshCollisionAPI"')
        text = text.replace(
            old_approx,
            'uniform token physics:approximation = "sdf"\n'
            f"            int physxSDFMeshCollision:sdfResolution = {args.sdf_resolution}",
        )
        teapot_usd = os.path.join(out, "objects", "teapot_sdf.usda")
        with open(teapot_usd, "w") as fh:
            fh.write(text)
        # MeshSceneObject samples its pointcloud from a sibling mesh file.
        sdf_ply = os.path.join(out, "objects", "teapot_sdf.ply")
        if not os.path.lexists(sdf_ply):
            os.symlink(os.path.join(src, "teapot.ply"), sdf_ply)

    teapot_obj = MeshSceneObject(
        object_path=teapot_usd,
        options=ObjectOptions(
            fix_base_link=False,
            mass=OBJECT_MASS,
            static_friction=OBJECT_FRICTION,
            dynamic_friction=OBJECT_FRICTION,
            restitution=args.restitution,
            max_depenetration_velocity=args.object_max_depenetration,
            angular_damping=0.01,
            linear_damping=0.01,
            max_angular_velocity=100.0,
        ),
        translation=torch.from_numpy(obj_t).float(),
        rotation=torch.from_numpy(teapot["rotation"]).float(),
        fps=float(teapot["fps"]),
    )
    table_obj = BoxSceneObject(
        width=float(table["width"]),
        depth=float(table["depth"]),
        height=float(table["height"]),
        options=ObjectOptions(
            fix_base_link=True,
            density=1000,
            static_friction=OBJECT_FRICTION,
            dynamic_friction=OBJECT_FRICTION,
        ),
        translation=torch.from_numpy(table["translation"]).float(),
        rotation=torch.from_numpy(table["rotation"]).float(),
        fps=1.0,
    )
    scene = Scene(objects=[teapot_obj, table_obj], humanoid_motion_id=0)
    scene_path = os.path.join(out, "scenes", f"{args.scene_name}.pt")
    SceneLib.save_scenes_to_file([scene], scene_path, asset_root=out)

    fps = float(motion["fps"])
    lines = [
        f"clip={args.clip} frames={num_frames} fps={fps}",
        f"threshold={args.contact_threshold}m",
    ]
    for j in hand_ids:
        on = np.nonzero(labels[:, j])[0]
        if len(on):
            lines.append(
                f"{body_names[j]:>10s}: {len(on):4d} frames, first={on[0]}, "
                f"last={on[-1]}, min_dist={dist[:, j].min():.3f}"
            )
    on = np.nonzero(labels.any(1))[0]
    lines.append(
        f"any-contact frames {len(on)} [{on[0]}..{on[-1]}] = "
        f"[{on[0] / fps:.2f}s..{on[-1] / fps:.2f}s]"
    )
    summary = "\n".join(lines)
    print(summary)
    with open(os.path.join(out, "contact_summary.txt"), "w") as fh:
        fh.write(summary + "\n")
    print(f"motion -> {motion_path}\nscene  -> {scene_path}")


if __name__ == "__main__":
    main()
