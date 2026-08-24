#!/usr/bin/env python3
"""Render candidate S2 RGB-to-camera-cloud projection overlays."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sample-dir", required=True)
    parser.add_argument("--fx", type=float, default=393.21017456)
    parser.add_argument("--fy", type=float, default=392.78759766)
    parser.add_argument("--cx", type=float, default=318.47058105)
    parser.add_argument("--cy", type=float, default=196.82644653)
    parser.add_argument(
        "--axis-mode",
        choices=("optical", "camera_link"),
        default="optical",
        help="optical: (right,down,forward); camera_link: (forward,left,up)",
    )
    parser.add_argument("--max-depth-m", type=float, default=5.0)
    parser.add_argument("--output", default="")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    sample = Path(args.sample_dir).expanduser().resolve()
    rgb = cv2.imread(str(sample / "rgb.png"), cv2.IMREAD_COLOR)
    if rgb is None:
        raise SystemExit(f"failed to read {sample / 'rgb.png'}")
    xyz = np.load(sample / "camera_points.npz")["xyz"].astype(np.float64)
    finite = np.isfinite(xyz).all(axis=1)
    xyz = xyz[finite]
    if args.axis_mode == "optical":
        x_opt, y_opt, z_opt = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    else:
        x_opt, y_opt, z_opt = -xyz[:, 1], -xyz[:, 2], xyz[:, 0]
    valid = (z_opt > 0.05) & (z_opt <= float(args.max_depth_m))
    x_opt, y_opt, z_opt = x_opt[valid], y_opt[valid], z_opt[valid]
    u = np.rint(float(args.fx) * x_opt / z_opt + float(args.cx)).astype(np.int32)
    v = np.rint(float(args.fy) * y_opt / z_opt + float(args.cy)).astype(np.int32)
    inside = (u >= 0) & (u < rgb.shape[1]) & (v >= 0) & (v < rgb.shape[0])
    u, v, z_opt = u[inside], v[inside], z_opt[inside]

    overlay = rgb.copy()
    if z_opt.size:
        normalized = np.clip(z_opt / max(float(args.max_depth_m), 1e-6), 0.0, 1.0)
        colors = cv2.applyColorMap(
            np.rint(normalized * 255.0).astype(np.uint8).reshape(-1, 1),
            cv2.COLORMAP_TURBO,
        ).reshape(-1, 3)
        order = np.argsort(z_opt)[::-1]
        for index in order:
            cv2.circle(
                overlay,
                (int(u[index]), int(v[index])),
                2,
                tuple(int(channel) for channel in colors[index]),
                -1,
                lineType=cv2.LINE_AA,
            )
    blended = cv2.addWeighted(rgb, 0.55, overlay, 0.45, 0.0)
    label = (
        f"mode={args.axis_mode} projected={z_opt.size}/{xyz.shape[0]} "
        f"({100.0 * z_opt.size / max(1, xyz.shape[0]):.1f}%)"
    )
    cv2.rectangle(blended, (0, 0), (min(rgb.shape[1], 470), 30), (255, 255, 255), -1)
    cv2.putText(
        blended,
        label,
        (8, 21),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (20, 20, 20),
        1,
        cv2.LINE_AA,
    )
    output = (
        Path(args.output).expanduser().resolve()
        if args.output
        else sample / f"rgb_cloud_overlay_{args.axis_mode}.png"
    )
    if not cv2.imwrite(str(output), blended):
        raise SystemExit(f"failed to write {output}")
    audit = {
        "axis_mode": args.axis_mode,
        "intrinsics": {
            "fx": args.fx,
            "fy": args.fy,
            "cx": args.cx,
            "cy": args.cy,
        },
        "input_point_count": int(xyz.shape[0]),
        "projected_point_count": int(z_opt.size),
        "in_bounds_ratio": float(z_opt.size / max(1, xyz.shape[0])),
        "output": str(output),
    }
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
