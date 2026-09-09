#!/usr/bin/env python3
"""Read-only liveness probe for the VLA dual-camera ZMQ stream."""

from __future__ import annotations

import os
import time

from gear_sonic.camera.composed_camera import ComposedCameraClientSensor


def main() -> None:
    client = ComposedCameraClientSensor(
        server_ip=os.environ.get("NX_HOST", "192.168.5.240"),
        port=int(os.environ.get("G1_CAMERA_PORT", "5555")),
    )
    deadline = time.monotonic() + 10.0
    consecutive = 0
    required = {"ego_view", "left_wrist"}
    try:
        while time.monotonic() < deadline:
            message = client.read(blocking=False)
            if message is None:
                consecutive = 0
                time.sleep(0.05)
                continue
            images = set((message.get("images") or {}).keys())
            timestamps = message.get("timestamps") or {}
            now = time.time()
            fresh = all(
                key in timestamps and -0.10 <= now - float(timestamps[key]) <= 0.50
                for key in required
            )
            if required.issubset(images) and fresh:
                consecutive += 1
                if consecutive >= 3:
                    print(
                        "CAMERA_FRAME_STREAM_READY "
                        f"keys={sorted(images)} consecutive={consecutive}"
                    )
                    return
            else:
                consecutive = 0
            time.sleep(0.05)
    finally:
        client.close()
    raise SystemExit(
        "camera stream did not deliver three fresh ego_view+left_wrist frames"
    )


if __name__ == "__main__":
    main()
