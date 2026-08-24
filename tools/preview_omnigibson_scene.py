#!/usr/bin/env python3
"""Open an OmniGibson scene for visual inspection without running DREAM."""

from __future__ import annotations

import argparse
import time
from collections import Counter

import numpy as np
import torch as th

import omnigibson as og
from omnigibson.macros import gm

from export_omnigibson_scene_for_dream import look_at_quat_opengl, make_cfg


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene", default="house_single_floor")
    parser.add_argument(
        "--structures-only",
        action="store_true",
        help="Load only structural categories for a faster layout preview.",
    )
    parser.add_argument("--settle-steps", type=int, default=20)
    parser.add_argument("--viewer-width", type=int, default=1280)
    parser.add_argument("--viewer-height", type=int, default=720)
    parser.add_argument(
        "--profile-only",
        action="store_true",
        help="Load headlessly, print map size and object-category counts, then exit.",
    )
    args = parser.parse_args()

    gm.HEADLESS = bool(args.profile_only)
    gm.USE_GPU_DYNAMICS = False
    gm.ENABLE_OBJECT_STATES = False
    gm.ENABLE_TRANSITION_RULES = False

    config = make_cfg(
        scene=args.scene,
        image_height=args.viewer_height,
        image_width=args.viewer_width,
        quick_load=args.structures_only,
        trajectory_mode="floating_random",
        robot_model="fetch",
        modalities=["rgb", "depth_linear"],
    )
    env = og.Environment(configs=config)
    for _ in range(max(0, args.settle_steps)):
        env.step([])

    map_size = int(env.scene.trav_map.map_size)
    resolution = float(env.scene.trav_map.map_resolution)
    span_m = map_size * resolution
    center = np.array([0.0, 0.0, 0.8], dtype=np.float32)
    camera_position = np.array(
        [0.0, -max(8.0, span_m * 0.62), max(7.0, span_m * 0.58)],
        dtype=np.float32,
    )
    camera_orientation = look_at_quat_opengl(camera_position, center)
    if og.sim.viewer_camera is not None:
        og.sim.viewer_camera.set_position_orientation(
            position=th.tensor(camera_position),
            orientation=th.tensor(camera_orientation),
            frame="world",
        )

    print(f"[scene-preview] scene={args.scene}")
    print(f"[scene-preview] map_bounds≈{span_m:.1f}m x {span_m:.1f}m")
    print(f"[scene-preview] loaded_objects={len(getattr(env.scene, 'objects', []))}")
    if args.profile_only:
        categories = Counter(
            str(getattr(obj, "category", "unknown"))
            for obj in getattr(env.scene, "objects", [])
        )
        print(f"[scene-preview] categories={dict(sorted(categories.items()))}")
        og.shutdown()
        return
    print("[scene-preview] use the viewer mouse controls to orbit and zoom")
    print("[scene-preview] press Ctrl+C in this terminal to close")
    try:
        while True:
            og.sim.render()
            time.sleep(0.02)
    except KeyboardInterrupt:
        print("[scene-preview] closing")
    finally:
        og.shutdown()


if __name__ == "__main__":
    main()
