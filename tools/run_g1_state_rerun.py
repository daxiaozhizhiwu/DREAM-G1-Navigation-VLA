#!/usr/bin/env python3
"""Display the G1 mirror root, simulator FK, and synchronized joints in Rerun."""

from __future__ import annotations

import argparse
import json
import signal
import sys
import time
from pathlib import Path
from collections import Counter
from typing import Any

import numpy as np
import rerun as rr
import zmq


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.g1_state import (  # noqa: E402
    DISPLAY_JOINT_NAMES,
    G1_29_BODY_JOINT_NAMES,
    G1_FK_SCHEMA_VERSION,
    G1State,
)
from dream.twin.coke_can_validation_demo import COKE_CAN_EXTENTS_M  # noqa: E402
from dream.twin.g1_object_sync import object_estimate_in_sim  # noqa: E402
from dream.twin.sim_map_calibration import SimMapCalibration  # noqa: E402
from dream.twin.scene_evidence import (  # noqa: E402
    decode_scene_evidence,
    load_point_cloud_evidence,
    transform_cloud,
)
from dream.twin.live_source_gate import require_live_source  # noqa: E402
from dream.twin.nvblox_mesh import (  # noqa: E402
    block_prim_name,
    decode_mesh_update,
    transform_normals,
    transform_vertices,
)


RERUN_JOINT_NAMES = tuple(dict.fromkeys(G1_29_BODY_JOINT_NAMES + DISPLAY_JOINT_NAMES))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state-subscribe-endpoint", default="tcp://192.168.0.240:56030")
    parser.add_argument("--fk-subscribe-endpoint", default="tcp://127.0.0.1:56031")
    parser.add_argument("--recording", type=Path)
    parser.add_argument("--spawn", action="store_true")
    parser.add_argument("--rerun-connect-url", default="")
    parser.add_argument(
        "--rerun-application-id",
        default="DREAM_G1_realtime_mirror",
        help="Application ID; set it equal to the mapping process for one mission recording.",
    )
    parser.add_argument(
        "--rerun-recording-id",
        default="",
        help="Stable recording ID shared by all mission processes.",
    )
    parser.add_argument(
        "--rerun-entity-prefix",
        default="",
        help="Optional namespace such as mission/operation to isolate scene coordinates.",
    )
    parser.add_argument(
        "--send-operation-blueprint",
        action="store_true",
        help="Switch a shared viewer to the object-operation layout after mapping.",
    )
    parser.add_argument("--duration-sec", type=float, default=0.0)
    parser.add_argument("--idle-timeout-sec", type=float, default=30.0)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--object-estimate-subscribe-endpoint", default="")
    parser.add_argument("--object-max-updates-per-loop", type=int, default=3)
    parser.add_argument(
        "--sim-map-calibration",
        type=Path,
        default=ROOT / "configs/twin/sim_map_calibration.diagnostic_identity.json",
    )
    parser.add_argument("--accept-diagnostic-world-frame-as-sim", action="store_true")
    parser.add_argument("--map-pointcloud", type=Path)
    parser.add_argument("--map-pointcloud-voxel-m", type=float, default=0.08)
    parser.add_argument("--map-pointcloud-max-points", type=int, default=250_000)
    parser.add_argument("--map-pointcloud-min-xyz-m", type=float, nargs=3)
    parser.add_argument("--map-pointcloud-max-xyz-m", type=float, nargs=3)
    parser.add_argument("--map-pointcloud-point-size-m", type=float, default=0.035)
    parser.add_argument("--map-pointcloud-z-offset-m", type=float, default=0.0)
    parser.add_argument("--scene-evidence-subscribe-endpoint", default="")
    parser.add_argument(
        "--nvblox-mesh-subscribe-endpoint",
        default="",
        help="Optional incremental nvblox Mesh stream rendered as triangle blocks.",
    )
    parser.add_argument(
        "--require-live-g1",
        action="store_true",
        help="Fail closed if a state is not from the read-only Unitree SDK relay.",
    )
    parser.add_argument("--show-table", action="store_true")
    parser.add_argument("--table-center-x-m", type=float, default=0.8)
    parser.add_argument("--table-center-y-m", type=float, default=0.0)
    parser.add_argument("--table-top-z-m", type=float, default=0.74)
    parser.add_argument("--table-size-m", type=float, nargs=3, default=(1.20, 0.76, 0.74))
    args = parser.parse_args()
    if args.object_max_updates_per_loop < 1:
        parser.error("--object-max-updates-per-loop must be positive")
    return args


def main() -> int:
    args = parse_args()
    calibration = (
        SimMapCalibration.load(args.sim_map_calibration)
        if (
            args.object_estimate_subscribe_endpoint
            or args.map_pointcloud is not None
            or args.scene_evidence_subscribe_endpoint
            or args.nvblox_mesh_subscribe_endpoint
        )
        else None
    )
    static_map_evidence = None
    if args.map_pointcloud is not None:
        assert calibration is not None
        static_map_evidence = load_point_cloud_evidence(
            args.map_pointcloud,
            voxel_size_m=args.map_pointcloud_voxel_m,
            maximum_points=args.map_pointcloud_max_points,
            minimum_xyz_m=args.map_pointcloud_min_xyz_m,
            maximum_xyz_m=args.map_pointcloud_max_xyz_m,
            transform=calibration.sim_T_map,
            z_offset_m=args.map_pointcloud_z_offset_m,
        )
    recording_streams: list[rr.RecordingStream] = []
    if args.recording is not None:
        args.recording.parent.mkdir(parents=True, exist_ok=True)
        if args.recording.exists():
            raise FileExistsError(f"refusing to overwrite Rerun recording: {args.recording}")
        file_stream = rr.RecordingStream(
            args.rerun_application_id,
            recording_id=args.rerun_recording_id or None,
        )
        file_stream.save(str(args.recording))
        recording_streams.append(file_stream)
    if args.spawn:
        viewer_stream = rr.RecordingStream(
            args.rerun_application_id,
            recording_id=args.rerun_recording_id or None,
        )
        viewer_stream.spawn()
        recording_streams.append(viewer_stream)
    if args.rerun_connect_url:
        remote_stream = rr.RecordingStream(
            args.rerun_application_id,
            recording_id=args.rerun_recording_id or None,
        )
        remote_stream.connect_grpc(args.rerun_connect_url)
        recording_streams.append(remote_stream)
    if not recording_streams:
        recording_streams.append(
            rr.RecordingStream(
                args.rerun_application_id,
                recording_id=args.rerun_recording_id or None,
            )
        )

    entity_prefix = args.rerun_entity_prefix.strip("/")

    def qualified_entity_path(entity_path: str) -> str:
        if entity_path.startswith("/") or not entity_prefix:
            return entity_path
        return f"{entity_prefix}/{entity_path.strip('/')}"

    def log_all(entity_path: str, entity: Any, *, static: bool = False) -> None:
        entity_path = qualified_entity_path(entity_path)
        for recording_stream in recording_streams:
            recording_stream.log(entity_path, entity, static=static)

    def set_sequence_all(timeline: str, sequence: int) -> None:
        for recording_stream in recording_streams:
            recording_stream.set_time(timeline, sequence=sequence)

    if args.send_operation_blueprint:
        import rerun.blueprint as rrb

        world_origin = "/" + qualified_entity_path("world").strip("/")
        joints_origin = "/" + qualified_entity_path("joints").strip("/")
        summary_origin = "/" + qualified_entity_path("summary").strip("/")
        blueprint = rrb.Blueprint(
            rrb.Vertical(
                rrb.Horizontal(
                    rrb.Spatial3DView(
                        name="Object-level twin (6D / G1 / nvblox)",
                        origin=world_origin,
                    ),
                    rrb.Vertical(
                        rrb.TimeSeriesView(name="G1 joint states", origin=joints_origin),
                        rrb.TextDocumentView(name="mission phase", origin="/mission/status"),
                        rrb.TextDocumentView(name="synchronization status", origin=summary_origin),
                        row_shares=[3, 1, 1],
                    ),
                    column_shares=[3, 2],
                ),
                rrb.TimePanel(state=True),
            ),
            collapse_panels=False,
        )
        for recording_stream in recording_streams:
            recording_stream.send_blueprint(blueprint)

    set_sequence_all("mission_phase", 3)
    log_all(
        "/mission/status",
        rr.TextDocument(
            "# Phase 3/3: operation-time object digital twin\n"
            "- G1: state stream -> FK -> OmniGibson / Rerun\n"
            "- Environment: same-source RGB-D -> NVIDIA nvblox incremental triangle Mesh\n"
            "- Objects: RGB-D -> FoundationPose 6D -> object pool -> OmniGibson / Rerun\n"
            "- Offline run uses explicitly labelled mock G1; no pose or identity GT is consumed",
            media_type=rr.MediaType.MARKDOWN,
        ),
    )

    log_all("world", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    log_all(
        "world/reference_grid",
        rr.Boxes3D(centers=[[0.0, 0.0, -0.01]], half_sizes=[[3.0, 3.0, 0.01]], colors=[[70, 70, 70, 40]]),
        static=True,
    )
    if static_map_evidence is not None:
        log_all(
            "world/map_evidence/points",
            rr.Points3D(
                positions=static_map_evidence.points_m,
                colors=static_map_evidence.colors_rgb,
                radii=args.map_pointcloud_point_size_m * 0.5,
            ),
            static=True,
        )
    if args.show_table:
        table_size = np.asarray(args.table_size_m, dtype=np.float32)
        log_all(
            "world/semantic_assets/table",
            rr.Boxes3D(
                centers=[[
                    args.table_center_x_m,
                    args.table_center_y_m,
                    args.table_top_z_m - float(table_size[2]) * 0.5,
                ]],
                sizes=[table_size],
                colors=[[120, 76, 44, 100]],
                labels=["breakfast_table:nvoqyl"],
                show_labels=True,
            ),
            static=True,
        )
    context = zmq.Context()
    state_socket = context.socket(zmq.SUB)
    state_socket.setsockopt(zmq.SUBSCRIBE, b"")
    state_socket.setsockopt(zmq.CONFLATE, 1)
    state_socket.setsockopt(zmq.LINGER, 0)
    state_socket.connect(args.state_subscribe_endpoint)
    fk_socket = context.socket(zmq.SUB)
    fk_socket.setsockopt(zmq.SUBSCRIBE, b"")
    fk_socket.setsockopt(zmq.CONFLATE, 1)
    fk_socket.setsockopt(zmq.LINGER, 0)
    fk_socket.connect(args.fk_subscribe_endpoint)
    poller = zmq.Poller()
    poller.register(state_socket, zmq.POLLIN)
    poller.register(fk_socket, zmq.POLLIN)
    scene_evidence_socket = None
    if args.scene_evidence_subscribe_endpoint:
        scene_evidence_socket = context.socket(zmq.SUB)
        scene_evidence_socket.setsockopt(zmq.SUBSCRIBE, b"")
        scene_evidence_socket.setsockopt(zmq.CONFLATE, 1)
        scene_evidence_socket.setsockopt(zmq.LINGER, 0)
        scene_evidence_socket.connect(args.scene_evidence_subscribe_endpoint)
        poller.register(scene_evidence_socket, zmq.POLLIN)
    nvblox_mesh_socket = None
    if args.nvblox_mesh_subscribe_endpoint:
        nvblox_mesh_socket = context.socket(zmq.SUB)
        nvblox_mesh_socket.setsockopt(zmq.SUBSCRIBE, b"")
        nvblox_mesh_socket.setsockopt(zmq.RCVHWM, 4)
        nvblox_mesh_socket.setsockopt(zmq.LINGER, 0)
        nvblox_mesh_socket.connect(args.nvblox_mesh_subscribe_endpoint)
        poller.register(nvblox_mesh_socket, zmq.POLLIN)
    object_socket = None
    if args.object_estimate_subscribe_endpoint:
        object_socket = context.socket(zmq.SUB)
        object_socket.setsockopt(zmq.SUBSCRIBE, b"")
        object_socket.setsockopt(zmq.RCVHWM, 100)
        object_socket.setsockopt(zmq.LINGER, 0)
        object_socket.connect(args.object_estimate_subscribe_endpoint)
        poller.register(object_socket, zmq.POLLIN)
    stopped = {"value": False}

    def stop(_signum: int, _frame: Any) -> None:
        stopped["value"] = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    latest_states: dict[int, G1State] = {}
    states = 0
    live_states = 0
    mock_states = 0
    rejected_states = 0
    fk_count = 0
    matched = 0
    object_received = 0
    object_visualized = 0
    object_rejected = 0
    object_deferred_cycles = 0
    object_tracking_states: Counter[str] = Counter()
    object_parent_transitions: list[dict[str, Any]] = []
    latest_object_parent: dict[str, tuple[str | None, str | None]] = {}
    scene_evidence_received = 0
    scene_evidence_visualized = 0
    scene_evidence_rejected = 0
    nvblox_mesh_received = 0
    nvblox_mesh_visualized = 0
    nvblox_mesh_rejected = 0
    nvblox_mesh_blocks: set[str] = set()
    started = time.monotonic()
    last_data = started
    try:
        while not stopped["value"]:
            now = time.monotonic()
            if args.duration_sec > 0 and now - started >= args.duration_sec:
                break
            if fk_count > 0 and now - last_data >= args.idle_timeout_sec:
                break
            ready = dict(poller.poll(100))
            if nvblox_mesh_socket is not None and nvblox_mesh_socket in ready:
                nvblox_mesh_received += 1
                try:
                    update = decode_mesh_update(
                        nvblox_mesh_socket.recv_multipart(),
                        maximum_blocks=100_000,
                        maximum_vertices=10_000_000,
                    )
                    if update.frame_id != "map":
                        raise ValueError("incremental nvblox Mesh frame_id must be 'map'")
                    assert calibration is not None
                    set_sequence_all("nvblox_mesh_seq", update.seq)
                    if update.clear:
                        log_all("world/nvblox_mesh", rr.Clear(recursive=True))
                        nvblox_mesh_blocks.clear()
                    for block in update.blocks:
                        name = block_prim_name(block.index)
                        entity = f"world/nvblox_mesh/{name}"
                        if block.deleted:
                            log_all(entity, rr.Clear(recursive=True))
                            nvblox_mesh_blocks.discard(name)
                            continue
                        vertices = transform_vertices(
                            block.vertices_m, calibration.sim_T_map
                        )
                        normals = transform_normals(
                            block.normals, calibration.sim_T_map
                        )
                        colors = None
                        if len(block.colors_rgba):
                            colors = np.rint(
                                np.clip(block.colors_rgba, 0.0, 1.0) * 255.0
                            ).astype(np.uint8)
                        log_all(
                            entity,
                            rr.Mesh3D(
                                vertex_positions=vertices,
                                triangle_indices=block.triangles.astype(np.uint32),
                                vertex_normals=normals if len(normals) else None,
                                vertex_colors=colors,
                            ),
                        )
                        nvblox_mesh_blocks.add(name)
                    nvblox_mesh_visualized += 1
                    last_data = time.monotonic()
                except Exception:
                    nvblox_mesh_rejected += 1
            if scene_evidence_socket is not None and scene_evidence_socket in ready:
                scene_evidence_received += 1
                try:
                    header, points_map, colors = decode_scene_evidence(
                        scene_evidence_socket.recv()
                    )
                    if header.get("frame_id") != "map":
                        raise ValueError("incremental scene evidence frame_id must be 'map'")
                    if len(points_map) > args.map_pointcloud_max_points:
                        raise ValueError("incremental scene evidence exceeds configured point limit")
                    assert calibration is not None
                    points_sim = transform_cloud(points_map, calibration.sim_T_map)
                    if args.map_pointcloud_z_offset_m:
                        points_sim[:, 2] += args.map_pointcloud_z_offset_m
                    if header.get("seq") is not None:
                        set_sequence_all("scene_evidence_seq", int(header["seq"]))
                    log_all(
                        "world/map_evidence/points",
                        rr.Points3D(
                            positions=points_sim,
                            colors=colors,
                            radii=args.map_pointcloud_point_size_m * 0.5,
                        ),
                    )
                    scene_evidence_visualized += 1
                    last_data = time.monotonic()
                except Exception:
                    scene_evidence_rejected += 1
            if object_socket is not None and object_socket in ready:
                for _object_number in range(args.object_max_updates_per_loop):
                    try:
                        payload = object_socket.recv_json(flags=zmq.NOBLOCK)
                    except zmq.Again:
                        break
                    if payload.get("message_type") == "EOS":
                        continue
                    object_received += 1
                    try:
                        assert calibration is not None
                        object_id, sim_T_object, metadata = object_estimate_in_sim(
                            payload,
                            calibration,
                            allow_diagnostic_world_frame_as_sim=(
                                args.accept_diagnostic_world_frame_as_sim
                            ),
                        )
                        from scipy.spatial.transform import Rotation

                        position = sim_T_object[:3, 3].astype(float).tolist()
                        quaternion = Rotation.from_matrix(
                            sim_T_object[:3, :3]
                        ).as_quat().astype(float).tolist()
                        source_frame_seq = payload.get("source_frame_seq")
                        if source_frame_seq is not None:
                            set_sequence_all(
                                "object_source_frame", int(source_frame_seq)
                            )
                        entity = f"world/objects/{object_id}"
                        log_all(
                            entity,
                            rr.Transform3D(
                                translation=position,
                                quaternion=rr.Quaternion(xyzw=quaternion),
                                axis_length=0.10,
                            ),
                        )
                        log_all(
                            f"{entity}/coke_can_bbox",
                            rr.Boxes3D(
                                centers=[[0.0, 0.0, COKE_CAN_EXTENTS_M[2] * 0.5]],
                                sizes=[COKE_CAN_EXTENTS_M],
                                colors=[[194, 36, 42]],
                                labels=[object_id],
                                show_labels=True,
                            ),
                        )
                        object_visualized += 1
                        object_tracking_states[str(metadata.get("tracking_state"))] += 1
                        parent_value = (
                            metadata.get("parent_id"),
                            metadata.get("attachment_link"),
                        )
                        if latest_object_parent.get(object_id) != parent_value:
                            object_parent_transitions.append(
                                {
                                    "object_id": object_id,
                                    "parent_id": parent_value[0],
                                    "attachment_link": parent_value[1],
                                    "tracking_state": metadata.get("tracking_state"),
                                }
                            )
                            latest_object_parent[object_id] = parent_value
                        last_data = time.monotonic()
                    except Exception:
                        object_rejected += 1
                if object_socket.getsockopt(zmq.EVENTS) & zmq.POLLIN:
                    object_deferred_cycles += 1
            if state_socket in ready:
                try:
                    state = G1State.from_dict(state_socket.recv_json())
                    if args.require_live_g1:
                        require_live_source(
                            state.source,
                            allowed={"unitree_sdk2py_read_only"},
                        )
                    latest_states[state.seq] = state
                    states += 1
                    live_states += int(state.source == "unitree_sdk2py_read_only")
                    mock_states += int(state.source != "unitree_sdk2py_read_only")
                    last_data = time.monotonic()
                    if len(latest_states) > 100:
                        for stale in sorted(latest_states)[:-50]:
                            latest_states.pop(stale, None)
                except Exception:
                    rejected_states += 1
            if fk_socket in ready:
                fk = fk_socket.recv_json()
                if fk.get("schema_version") != G1_FK_SCHEMA_VERSION:
                    continue
                fk_count += 1
                last_data = time.monotonic()
                seq = int(fk["state_seq"])
                set_sequence_all("g1_state_seq", seq)
                root = np.asarray(fk["root"]["position_m"], dtype=np.float32)
                left = np.asarray(fk["left_hand"]["position_m"], dtype=np.float32)
                right = np.asarray(fk["right_hand"]["position_m"], dtype=np.float32)
                left_foot = np.asarray(fk["left_foot"]["position_m"], dtype=np.float32)
                right_foot = np.asarray(fk["right_foot"]["position_m"], dtype=np.float32)
                log_all(
                    "world/g1/root_hands",
                    rr.Points3D(
                        positions=np.stack((root, left, right)),
                        colors=[[255, 220, 50], [40, 170, 255], [255, 80, 90]],
                        radii=[0.06, 0.045, 0.045],
                        labels=["root", "left FK", "right FK"],
                    ),
                )
                log_all(
                    "world/g1/fk_connections",
                    rr.LineStrips3D(
                        strips=[
                            np.stack((root, left)),
                            np.stack((root, right)),
                            np.stack((root, left_foot)),
                            np.stack((root, right_foot)),
                        ],
                        colors=[[40, 170, 255], [255, 80, 90], [40, 170, 255], [255, 80, 90]],
                        radii=0.01,
                    ),
                )
                log_all(
                    "world/g1/feet",
                    rr.Points3D(
                        positions=np.stack((left_foot, right_foot)),
                        colors=[[40, 170, 255], [255, 80, 90]],
                        radii=[0.045, 0.045],
                        labels=["left foot FK", "right foot FK"],
                    ),
                )
                log_all("world/g1/readback_error_rad", rr.Scalars(float(fk["joint_readback_max_error_rad"])))
                state = latest_states.pop(seq, None)
                if state is not None:
                    matched += 1
                    positions = state.named_positions()
                    for joint_name in RERUN_JOINT_NAMES:
                        if joint_name in positions:
                            log_all(f"joints/{joint_name}", rr.Scalars(float(positions[joint_name])))
                    log_all(
                        "summary",
                        rr.TextDocument(
                            f"G1 state seq {seq}\n"
                            f"source={state.source}\n"
                            f"root={fk['root_source']}\n"
                            f"left Dex3={'available' if state.left_hand else 'missing'}\n"
                            f"right Dex3={'available' if state.right_hand else 'missing'}",
                            media_type=rr.MediaType.MARKDOWN,
                        ),
                    )
    finally:
        state_socket.close(linger=0)
        fk_socket.close(linger=0)
        if object_socket is not None:
            object_socket.close(linger=0)
        if scene_evidence_socket is not None:
            scene_evidence_socket.close(linger=0)
        if nvblox_mesh_socket is not None:
            nvblox_mesh_socket.close(linger=0)
        context.term()
        for recording_stream in recording_streams:
            recording_stream.disconnect()
    report = {
        "schema_version": "dream/g1-rerun-mirror-report/v1",
        "status": (
            "PASS"
            if fk_count > 0 and (
                not args.require_live_g1
                or (live_states > 0 and mock_states == 0 and rejected_states == 0)
            )
            else "FAIL"
        ),
        "states_received": states,
        "fk_received": fk_count,
        "state_fk_exact_seq_matches": matched,
        "elapsed_wall_sec": time.monotonic() - started,
        "live_g1_state_consumed": live_states > 0,
        "mock_state_consumed": mock_states > 0,
        "rejected_states": rejected_states,
        "require_live_g1": args.require_live_g1,
        "live_g1_verified": (
            not args.require_live_g1
            or (live_states > 0 and mock_states == 0 and rejected_states == 0)
        ),
        "viewer_spawn_requested": args.spawn,
        "rerun_connect_url": args.rerun_connect_url or None,
        "rerun_application_id": args.rerun_application_id,
        "rerun_recording_id": args.rerun_recording_id or None,
        "rerun_entity_prefix": entity_prefix or None,
        "rrd_recording_enabled": args.recording is not None,
        "object_sync_enabled": bool(args.object_estimate_subscribe_endpoint),
        "object_estimates_received": object_received,
        "object_estimates_visualized": object_visualized,
        "object_estimates_rejected": object_rejected,
        "object_max_updates_per_loop": args.object_max_updates_per_loop,
        "object_deferred_cycles": object_deferred_cycles,
        "object_tracking_states": dict(object_tracking_states),
        "object_parent_transitions": object_parent_transitions,
        "static_map_evidence": (
            None if static_map_evidence is None else static_map_evidence.summary()
        ),
        "map_evidence_collision_enabled": False,
        "scene_evidence_endpoint": args.scene_evidence_subscribe_endpoint or None,
        "scene_evidence_received": scene_evidence_received,
        "scene_evidence_visualized": scene_evidence_visualized,
        "scene_evidence_rejected": scene_evidence_rejected,
        "nvblox_mesh_endpoint": args.nvblox_mesh_subscribe_endpoint or None,
        "nvblox_mesh_received": nvblox_mesh_received,
        "nvblox_mesh_visualized": nvblox_mesh_visualized,
        "nvblox_mesh_rejected": nvblox_mesh_rejected,
        "nvblox_mesh_current_blocks": len(nvblox_mesh_blocks),
        "nvblox_mesh_collision_enabled": False,
        "table_visualized": args.show_table,
    }
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        if args.report.exists():
            raise FileExistsError(f"refusing to overwrite report: {args.report}")
        args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
