#!/usr/bin/env python3
"""Continuously publish and serve DREAM world state for FQPlanner."""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.integration.fqplanner import (  # noqa: E402
    FQPlannerPublisher,
    create_compatibility_server,
    publish_pose,
)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--run-dir", required=True)
    result.add_argument("--export-dir", default="")
    result.add_argument("--scene-graph", default="")
    result.add_argument("--map-yaml", default="", help="Optional external navigation map YAML, for example a lidar map.")
    result.add_argument("--map-pgm", default="", help="Optional external navigation map PGM.")
    result.add_argument("--pose-json", default="", help="Optional robot pose JSON in the external map frame.")
    result.add_argument("--map-session-id", default="")
    result.add_argument("--host", default="0.0.0.0")
    result.add_argument("--port", type=int, default=8000)
    result.add_argument("--lease-sec", type=float, default=5.0)
    result.add_argument("--http-access-log", action="store_true")
    result.add_argument("--publish-poll-sec", type=float, default=2.0)
    result.add_argument("--disable-auto-publish", action="store_true")
    result.add_argument(
        "--disable-source-pose-mirror",
        action="store_true",
        help="Use when live_g1_dream_mapping.py writes the export pose directly.",
    )
    result.add_argument("--pose-refresh-hz", type=float, default=1.0)
    result.add_argument("--pose-stale-sec", type=float, default=2.0)
    result.add_argument("--support-classes", default="table,fridge")
    result.add_argument("--validation-spacing-m", type=float, default=0.20)
    result.add_argument("--validation-clearance-m", type=float, default=0.25)
    result.add_argument("--validation-min-distance-m", type=float, default=0.10)
    result.add_argument("--validation-max-reach-m", type=float, default=0.90)
    result.add_argument("--map-crop-padding-m", type=float, default=2.0)
    result.add_argument("--base-url", default="http://<DREAM_HOST_IP>:8000")
    result.add_argument("--nav-url", default="http://<NAVIGATION_HOST_IP>:5102")
    return result


def load_json(path: Path) -> dict:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        return payload if isinstance(payload, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def main() -> None:
    args = parser().parse_args()
    run_dir = Path(args.run_dir).expanduser().resolve()
    export_dir = Path(args.export_dir).expanduser().resolve() if args.export_dir else run_dir / "fqplanner_export"
    scene_graph = Path(args.scene_graph).expanduser().resolve() if args.scene_graph else None
    session_id = args.map_session_id or run_dir.name
    publisher = FQPlannerPublisher(
        run_dir=run_dir,
        export_dir=export_dir,
        scene_graph_path=scene_graph,
        map_yaml_path=Path(args.map_yaml).expanduser().resolve() if args.map_yaml else None,
        map_pgm_path=Path(args.map_pgm).expanduser().resolve() if args.map_pgm else None,
        pose_json_path=Path(args.pose_json).expanduser().resolve() if args.pose_json else None,
        map_session_id=session_id,
        support_classes=tuple(item.strip() for item in args.support_classes.split(",") if item.strip()),
        validation_spacing_m=args.validation_spacing_m,
        validation_clearance_m=args.validation_clearance_m,
        validation_min_distance_m=args.validation_min_distance_m,
        validation_max_reach_m=args.validation_max_reach_m,
        map_crop_padding_m=args.map_crop_padding_m,
        pose_stale_after_sec=args.pose_stale_sec,
        advertised_base_url=args.base_url,
        advertised_nav_url=args.nav_url,
    )
    stop = threading.Event()

    def publish_loop() -> None:
        previous_signature = None
        pose_seq = 0
        pose_period = 1.0 / max(0.1, float(args.pose_refresh_hz))
        next_pose = 0.0
        while not stop.is_set():
            if not args.disable_auto_publish:
                try:
                    signature = publisher.source_signature()
                    if signature != previous_signature:
                        manifest = publisher.publish()
                        previous_signature = signature
                        print(
                            f"[fqplanner] world revision={manifest['world_revision']} "
                            f"ready={manifest['ready_for_workpoint_generation']}",
                            flush=True,
                        )
                except FileNotFoundError as exc:
                    print(f"[fqplanner] waiting for source file: {exc}", flush=True)
                except Exception as exc:
                    print(f"[fqplanner] publish failed; keeping last good snapshot: {exc!r}", flush=True)

            now = time.monotonic()
            if not args.disable_source_pose_mirror and now >= next_pose:
                source_path = Path(args.pose_json).expanduser().resolve() if args.pose_json else run_dir / "nav_map_latest.json"
                source = load_json(source_path)
                xyt = source.get("robot_xyt")
                try:
                    source_age = max(0.0, time.time() - source_path.stat().st_mtime)
                except OSError:
                    source_age = float("inf")
                valid = isinstance(xyt, list) and len(xyt) >= 3 and source_age <= float(args.pose_stale_sec)
                pose_seq += 1
                publish_pose(
                    export_dir,
                    xyt if valid else None,
                    map_session_id=session_id,
                    source_stamp=source.get("source_stamp"),
                    source="run_dir/nav_map_latest.json",
                    pose_seq=pose_seq,
                    pose_valid=valid,
                )
                next_pose = now + pose_period
            wait_sec = float(args.publish_poll_sec)
            if not args.disable_source_pose_mirror:
                wait_sec = min(wait_sec, max(0.05, next_pose - time.monotonic()))
            stop.wait(wait_sec)

    thread = threading.Thread(target=publish_loop, name="fqplanner_publish_loop", daemon=True)
    thread.start()
    server = create_compatibility_server(
        export_dir,
        host=args.host,
        port=args.port,
        lease_seconds=args.lease_sec,
        access_log=args.http_access_log,
    )
    print(f"[fqplanner] serving {export_dir} at http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever(poll_interval=0.2)
    except KeyboardInterrupt:
        print("[fqplanner] stopping", flush=True)
    finally:
        stop.set()
        server.shutdown()
        server.server_close()
        thread.join(timeout=2.0)


if __name__ == "__main__":
    main()
