#!/usr/bin/env python3
"""Publish an explicit phase transition into the shared G1 mission Rerun recording."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import rerun as rr
import rerun.blueprint as rrb


PHASE_SEQUENCE = {
    "mapping_start": 1,
    "mapping_complete": 1,
    "bootstrap_start": 2,
    "bootstrap_complete": 2,
    "operation_start": 3,
    "complete": 4,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--connect-url", required=True)
    parser.add_argument("--application-id", required=True)
    parser.add_argument("--recording-id", required=True)
    parser.add_argument("--phase", choices=tuple(PHASE_SEQUENCE), required=True)
    parser.add_argument("--bootstrap-dir", type=Path)
    parser.add_argument("--semantic-episode", type=Path)
    parser.add_argument("--acceptance-report", type=Path)
    return parser.parse_args()


def load_json(path: Path | None) -> dict:
    if path is None or not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def phase_markdown(args: argparse.Namespace) -> str:
    if args.phase == "mapping_start":
        return (
            "# Phase 1/3: active perception and mapping\n"
            "RGB-D + camera pose + 2D LiDAR -> semantic map, navigation map, "
            "coarse objects and relation graph.\n\n"
            "Offline simulation run: pose and identity GT are not exposed to algorithms."
        )
    if args.phase == "mapping_complete":
        return (
            "# Phase 1/3 complete\n"
            f"Semantic episode: `{args.semantic_episode or 'unknown'}`\n\n"
            "Switching to fine-object initialization in the operation area."
        )
    if args.phase == "bootstrap_start":
        return (
            "# Phase 2/3: fine-object initialization\n"
            "GroundingDINO + SAM2 extracts 2-3 instance masks from the current "
            "640x360 RGB-D frame. Persistent IDs are assigned once; the 6D tracker "
            "owns identity afterward."
        )
    if args.phase == "bootstrap_complete":
        report = load_json(
            None if args.bootstrap_dir is None else args.bootstrap_dir / "bootstrap_report.json"
        )
        return (
            "# Phase 2/3 complete\n"
            f"- status: {report.get('status', 'UNKNOWN')}\n"
            f"- valid instances: {report.get('candidate_count', 'unknown')}\n"
            f"- persistent IDs: {', '.join(report.get('persistent_ids', [])) or 'unknown'}\n"
            f"- simulator GT consumed: {report.get('ground_truth_consumed', 'unknown')}\n\n"
            "Starting FoundationPose, G1/FK, nvblox and the OmniGibson object pool."
        )
    if args.phase == "operation_start":
        return (
            "# Phase 3/3: operation-time object digital twin\n"
            "The same RGB-D stream feeds FoundationPose and NVIDIA nvblox. 6D object "
            "states, incremental scene Mesh and G1 root/joints/FK are synchronized to "
            "both Rerun and OmniGibson."
        )
    report = load_json(args.acceptance_report)
    checks = report.get("checks") if isinstance(report.get("checks"), dict) else {}
    passed = sum(bool(value) for value in checks.values())
    return (
        "# Offline system integration complete\n"
        f"- acceptance status: {report.get('status', 'UNKNOWN')}\n"
        f"- checks: {passed}/{len(checks)}\n"
        "- This validates the simulation chain only; live-G1 calibration, pose "
        "accuracy and end-to-end rate still require measurement on hardware."
    )


def bootstrap_blueprint() -> rrb.Blueprint:
    return rrb.Blueprint(
        rrb.Vertical(
            rrb.Horizontal(
                rrb.Spatial2DView(name="bootstrap RGB", origin="/mission/bootstrap/rgb"),
                rrb.Spatial2DView(name="instance segmentation", origin="/mission/bootstrap/overlay"),
                rrb.Spatial2DView(name="bootstrap depth", origin="/mission/bootstrap/depth"),
                rrb.TextDocumentView(name="phase and data contract", origin="/mission/status"),
                column_shares=[2, 2, 2, 2],
            ),
            rrb.TimePanel(state=True),
        ),
        collapse_panels=False,
    )


def log_image(stream: rr.RecordingStream, entity: str, path: Path, *, depth: bool = False) -> None:
    flag = cv2.IMREAD_UNCHANGED if depth else cv2.IMREAD_COLOR
    image = cv2.imread(str(path), flag)
    if image is None:
        return
    if depth:
        stream.log(entity, rr.DepthImage(image, meter=1000.0))
    else:
        stream.log(entity, rr.Image(image[:, :, ::-1]).compress(jpeg_quality=92))


def main() -> int:
    args = parse_args()
    stream = rr.RecordingStream(
        args.application_id,
        recording_id=args.recording_id,
    )
    stream.connect_grpc(args.connect_url)
    stream.set_time("mission_phase", sequence=PHASE_SEQUENCE[args.phase])
    stream.log(
        "/mission/status",
        rr.TextDocument(phase_markdown(args), media_type=rr.MediaType.MARKDOWN),
    )
    stream.log("/mission/phase_index", rr.Scalars(PHASE_SEQUENCE[args.phase]))

    if args.phase == "bootstrap_complete" and args.bootstrap_dir is not None:
        bootstrap_dir = args.bootstrap_dir.expanduser().resolve()
        rgb = bootstrap_dir / "initialization_frame/rgb.png"
        depth = bootstrap_dir / "initialization_frame/depth_mm.png"
        overlay = bootstrap_dir / "bootstrap_overlay.png"
        if rgb.is_file():
            log_image(stream, "/mission/bootstrap/rgb", rgb)
        if depth.is_file():
            log_image(stream, "/mission/bootstrap/depth", depth, depth=True)
        if overlay.is_file():
            log_image(stream, "/mission/bootstrap/overlay", overlay)
        stream.send_blueprint(bootstrap_blueprint())

    stream.disconnect()
    print(
        json.dumps(
            {
                "phase": args.phase,
                "mission_phase": PHASE_SEQUENCE[args.phase],
                "application_id": args.application_id,
                "recording_id": args.recording_id,
                "connect_url": args.connect_url,
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
