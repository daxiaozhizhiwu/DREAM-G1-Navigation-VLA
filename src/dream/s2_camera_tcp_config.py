"""Frozen configuration loader shared by S2 camera TCP sender and receiver."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import yaml

from dream.s2_camera_standardization import calibration_sha256


@dataclass(frozen=True)
class S2CameraTcpConfig:
    source_path: Path
    raw_rgb_topic: str
    raw_cloud_topic: str
    source_frame_id: str
    frame_id: str
    width: int
    height: int
    rgb_encoding: str
    K: np.ndarray
    distortion_model: str
    distortion: tuple[float, ...]
    point_axes: str
    min_depth_m: float
    max_depth_m: float
    max_pair_delta_ns: int
    queue_size: int
    calibration_sha256: str
    target_host: str
    bind_host: str
    allowed_peer_ip: str
    port: int
    send_fps: float
    subscription_mode: str
    subscription_period_sec: float
    subscription_timeout_sec: float
    keyframe_gate_enabled: bool
    keyframe_min_translation_m: float
    keyframe_min_yaw_deg: float
    keyframe_force_interval_sec: float
    jpeg_quality: int
    depth_png_compression: int
    max_header_bytes: int
    max_payload_bytes: int
    max_packet_bytes: int
    connect_timeout_sec: float
    send_timeout_sec: float
    reconnect_delay_sec: float
    idle_timeout_sec: float
    partial_frame_timeout_sec: float
    keepalive_idle_sec: int
    keepalive_interval_sec: int
    keepalive_count: int
    nav_source_session_state_file: Path
    nav_receiver_session_state_topic: str
    nav_global_frame: str
    nav_base_frame: str
    max_pose_capture_delta_sec: float
    require_nav_context: bool
    output_topics: dict[str, str]


def frozen_camera_info(config: S2CameraTcpConfig) -> dict[str, Any]:
    """Return the exact CameraInfo payload covered by the calibration hash."""

    return {
        "width": config.width,
        "height": config.height,
        "distortion_model": config.distortion_model,
        "d": list(config.distortion),
        "k": config.K.reshape(-1).astype(float).tolist(),
        "r": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        "p": [
            float(config.K[0, 0]),
            0.0,
            float(config.K[0, 2]),
            0.0,
            0.0,
            float(config.K[1, 1]),
            float(config.K[1, 2]),
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
        ],
    }


def _mapping(value: Any, name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"{name} must be a mapping")
    return value


def _topic(value: Any, name: str) -> str:
    topic = str(value or "").strip()
    if not topic.startswith("/") or topic == "/":
        raise ValueError(f"{name} must be an absolute ROS topic")
    return topic


def _positive_float(value: Any, name: str) -> float:
    result = float(value)
    if not np.isfinite(result) or result <= 0.0:
        raise ValueError(f"{name} must be finite and positive")
    return result


def _positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer")
    result = int(value)
    if result <= 0:
        raise ValueError(f"{name} must be a positive integer")
    return result


def _exact_keys(
    value: Mapping[str, Any],
    expected: set[str],
    name: str,
) -> None:
    """Reject incomplete or silently misspelled safety-critical mappings."""

    actual = {str(key) for key in value}
    missing = sorted(expected - actual)
    unknown = sorted(actual - expected)
    if missing or unknown:
        raise ValueError(
            f"{name} keys differ: missing={missing}, unknown={unknown}"
        )


def load_s2_camera_tcp_config(path: Path) -> S2CameraTcpConfig:
    source = Path(path).expanduser().resolve()
    payload = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    root = _mapping(payload, "root config")
    if root.get("motion_authorized") is not False:
        raise ValueError("camera TCP relay requires explicit motion_authorized: false")

    hosts = _mapping(root.get("hosts"), "hosts")
    authority = _mapping(root.get("authority"), "authority")
    camera = _mapping(root.get("camera"), "camera")
    if camera.get("mount_fixed") is not True:
        raise ValueError("S2 camera contract requires camera.mount_fixed: true")
    if camera.get("pan_tilt_available") is not False:
        raise ValueError(
            "S2 camera contract requires camera.pan_tilt_available: false"
        )
    if camera.get("inspection_base_yaw_only") is not True:
        raise ValueError(
            "S2 camera contract requires camera.inspection_base_yaw_only: true"
        )
    standardization = _mapping(
        camera.get("standardization"),
        "camera.standardization",
    )
    timestamp_policy = _mapping(
        camera.get("timestamp_policy"),
        "camera.timestamp_policy",
    )
    relay = _mapping(root.get("relay"), "relay")
    transport = _mapping(relay.get("camera_tcp"), "relay.camera_tcp")
    if transport.get("enabled") is not True:
        raise ValueError("relay.camera_tcp is not enabled")
    if relay.get("raw_rgb_dds_over_wifi") is not False:
        raise ValueError("raw RGB DDS over Wi-Fi must remain disabled")
    if timestamp_policy.get("pair_in_controller_time_first") is not True:
        raise ValueError("camera TCP sender must pair in controller time first")
    if timestamp_policy.get("restamp_after_pairing") is not True:
        raise ValueError("camera TCP sender must restamp only after pairing")
    if standardization.get("depth_completion") is not False:
        raise ValueError("camera TCP relay forbids depth completion")
    if str(transport.get("output_depth_encoding")) != "32FC1":
        raise ValueError("GPU depth output must be 32FC1")
    if str(transport.get("output_depth_unit")) != "meter":
        raise ValueError("GPU depth output must be metric")
    if str(transport.get("output_invalid_depth")).lower() != "nan":
        raise ValueError("GPU depth output must restore transport zero to NaN")

    width = _positive_int(camera.get("image_width"), "camera.image_width")
    height = _positive_int(camera.get("image_height"), "camera.image_height")
    K = np.asarray(camera.get("K"), dtype=np.float64)
    if K.shape != (3, 3) or not np.isfinite(K).all():
        raise ValueError("camera.K must be a finite 3x3 matrix")
    distortion = tuple(float(value) for value in camera.get("distortion", []))
    if not distortion or not np.isfinite(np.asarray(distortion)).all():
        raise ValueError("camera.distortion must contain finite values")
    axes = str(camera.get("point_axes", "")).strip()
    if axes not in {
        "optical_right_down_forward",
        "camera_link_forward_left_up",
    }:
        raise ValueError(f"unsupported camera point axes: {axes}")
    projection = _mapping(
        camera.get("rgb_cloud_projection"),
        "camera.rgb_cloud_projection",
    )
    calibration = calibration_sha256(
        intrinsics_source=str(camera.get("intrinsics_source", "")),
        width=width,
        height=height,
        K=K,
        distortion_model=str(camera.get("distortion_model", "")),
        distortion=distortion,
        point_axes=axes,
        projection_status=str(projection.get("status", "")),
    )

    target_host = str(transport.get("sender_target_host", "")).strip()
    bind_host = str(transport.get("receiver_bind_host", "")).strip()
    allowed_peer = str(transport.get("receiver_allowed_peer_ip", "")).strip()
    if target_host != str(hosts.get("dream_gpu", "")).strip():
        raise ValueError("camera target host differs from hosts.dream_gpu")
    if allowed_peer != str(hosts.get("bridge_laptop", "")).strip():
        raise ValueError("camera allowed peer differs from hosts.bridge_laptop")
    if not bind_host:
        raise ValueError("camera receiver bind host is empty")

    port = _positive_int(transport.get("port"), "relay.camera_tcp.port")
    if port != _positive_int(relay.get("camera_tcp_port"), "relay.camera_tcp_port"):
        raise ValueError("camera TCP port declarations disagree")
    send_fps = _positive_float(transport.get("send_fps"), "camera send_fps")
    if abs(send_fps - float(relay.get("regular_camera_fps"))) > 1.0e-9:
        raise ValueError("camera send FPS declarations disagree")
    subscription_mode = str(
        transport.get("subscription_mode", "")
    ).strip()
    if subscription_mode not in {"on_demand", "continuous"}:
        raise ValueError(
            "camera subscription_mode must be on_demand or continuous"
        )
    subscription_period_sec = _positive_float(
        transport.get("subscription_period_sec"),
        "camera subscription_period_sec",
    )
    if abs(subscription_period_sec - 1.0 / send_fps) > 1.0e-6:
        raise ValueError(
            "camera subscription period must equal the frozen send period"
        )
    subscription_timeout_sec = _positive_float(
        transport.get("subscription_timeout_sec"),
        "camera subscription_timeout_sec",
    )
    if subscription_timeout_sec >= subscription_period_sec:
        raise ValueError(
            "camera subscription timeout must be shorter than its period"
        )
    keyframe_gate = _mapping(
        transport.get("keyframe_gate"),
        "relay.camera_tcp.keyframe_gate",
    )
    _exact_keys(
        keyframe_gate,
        {
            "enabled",
            "min_translation_m",
            "min_yaw_deg",
            "force_interval_sec",
        },
        "relay.camera_tcp.keyframe_gate",
    )
    if keyframe_gate.get("enabled") is not True:
        raise ValueError("camera on-demand keyframe gate must be enabled")
    keyframe_min_translation_m = _positive_float(
        keyframe_gate.get("min_translation_m"),
        "camera keyframe min_translation_m",
    )
    keyframe_min_yaw_deg = _positive_float(
        keyframe_gate.get("min_yaw_deg"),
        "camera keyframe min_yaw_deg",
    )
    if keyframe_min_yaw_deg > 180.0:
        raise ValueError("camera keyframe min_yaw_deg must be at most 180")
    keyframe_force_interval_sec = _positive_float(
        keyframe_gate.get("force_interval_sec"),
        "camera keyframe force_interval_sec",
    )
    if keyframe_force_interval_sec < subscription_period_sec:
        raise ValueError(
            "camera keyframe force interval must not be shorter than "
            "the subscription period"
        )

    output_config = _mapping(
        transport.get("output_topics"),
        "relay.camera_tcp.output_topics",
    )
    output_topics = {
        name: _topic(output_config.get(name), f"camera output {name}")
        for name in ("rgb", "depth", "camera_info", "pair_audit", "capture_odom")
    }
    if len(set(output_topics.values())) != 5:
        raise ValueError("camera output topics must be unique")
    forbidden = {
        str(value) for value in authority.get("forbidden_dream_publishers", [])
    }
    collision = sorted(forbidden.intersection(output_topics.values()))
    if collision:
        raise ValueError(f"camera output collides with motion topic: {collision}")

    min_depth = _positive_float(
        standardization.get("min_depth_m"),
        "camera min_depth_m",
    )
    max_depth = _positive_float(
        standardization.get("max_depth_m"),
        "camera max_depth_m",
    )
    if max_depth <= min_depth or max_depth > 65.535:
        raise ValueError("camera depth range is invalid for uint16-mm transport")
    max_pair_delta_sec = float(standardization.get("max_source_pair_delta_sec"))
    if not np.isfinite(max_pair_delta_sec) or max_pair_delta_sec < 0.0:
        raise ValueError("max source pair delta must be finite and non-negative")

    max_header = _positive_int(
        transport.get("max_header_bytes"),
        "camera max_header_bytes",
    )
    max_payload = _positive_int(
        transport.get("max_payload_bytes"),
        "camera max_payload_bytes",
    )
    max_packet = _positive_int(
        transport.get("max_packet_bytes"),
        "camera max_packet_bytes",
    )
    if max_packet >= max_payload:
        raise ValueError("sender packet budget must be below receiver payload limit")
    bandwidth_budget = _positive_float(
        relay.get("max_regular_bandwidth_mbps"),
        "camera bandwidth budget",
    )
    allowed_packet_bytes = bandwidth_budget * 1_000_000.0 / 8.0 / send_fps
    if max_packet > allowed_packet_bytes:
        raise ValueError("camera max_packet_bytes exceeds frozen bandwidth budget")
    depth_png_compression = int(transport.get("depth_png_compression"))
    if not 0 <= depth_png_compression <= 9:
        raise ValueError("camera depth_png_compression must be in [0,9]")
    source_frame_id = str(camera.get("frame_id", "")).strip()
    frame_id = str(standardization.get("standardized_frame_id", "")).strip()
    if not source_frame_id or not frame_id:
        raise ValueError("camera source and standardized frame IDs must be non-empty")
    nav_binding = _mapping(
        transport.get("nav_binding"),
        "relay.camera_tcp.nav_binding",
    )
    if nav_binding.get("required") is not True:
        raise ValueError("real S2 camera packets must require a nav binding")
    nav_state_file = Path(
        str(nav_binding.get("source_session_state_file", "")).strip()
    )
    if not nav_state_file.is_absolute():
        raise ValueError("camera nav source session-state file must be absolute")
    nav_global_frame = str(nav_binding.get("global_frame", "")).strip()
    nav_base_frame = str(nav_binding.get("base_frame", "")).strip()
    if not nav_global_frame or not nav_base_frame:
        raise ValueError("camera nav global/base frames must not be empty")

    return S2CameraTcpConfig(
        source_path=source,
        raw_rgb_topic=_topic(camera.get("rgb_topic"), "camera.rgb_topic"),
        raw_cloud_topic=_topic(
            camera.get("point_cloud_topic"),
            "camera.point_cloud_topic",
        ),
        source_frame_id=source_frame_id,
        frame_id=frame_id,
        width=width,
        height=height,
        rgb_encoding=str(camera.get("rgb_encoding", "")).strip(),
        K=K,
        distortion_model=str(camera.get("distortion_model", "")).strip(),
        distortion=distortion,
        point_axes=axes,
        min_depth_m=min_depth,
        max_depth_m=max_depth,
        max_pair_delta_ns=int(round(max_pair_delta_sec * 1_000_000_000)),
        queue_size=_positive_int(
            standardization.get("source_queue_size"),
            "camera source_queue_size",
        ),
        calibration_sha256=calibration,
        target_host=target_host,
        bind_host=bind_host,
        allowed_peer_ip=allowed_peer,
        port=port,
        send_fps=send_fps,
        subscription_mode=subscription_mode,
        subscription_period_sec=subscription_period_sec,
        subscription_timeout_sec=subscription_timeout_sec,
        keyframe_gate_enabled=True,
        keyframe_min_translation_m=keyframe_min_translation_m,
        keyframe_min_yaw_deg=keyframe_min_yaw_deg,
        keyframe_force_interval_sec=keyframe_force_interval_sec,
        jpeg_quality=min(
            100,
            _positive_int(transport.get("jpeg_quality"), "camera jpeg_quality"),
        ),
        depth_png_compression=depth_png_compression,
        max_header_bytes=max_header,
        max_payload_bytes=max_payload,
        max_packet_bytes=max_packet,
        connect_timeout_sec=_positive_float(
            transport.get("connect_timeout_sec"),
            "camera connect_timeout_sec",
        ),
        send_timeout_sec=_positive_float(
            transport.get("send_timeout_sec"),
            "camera send_timeout_sec",
        ),
        reconnect_delay_sec=_positive_float(
            transport.get("reconnect_delay_sec"),
            "camera reconnect_delay_sec",
        ),
        idle_timeout_sec=_positive_float(
            transport.get("idle_timeout_sec"),
            "camera idle_timeout_sec",
        ),
        partial_frame_timeout_sec=_positive_float(
            transport.get("partial_frame_timeout_sec"),
            "camera partial_frame_timeout_sec",
        ),
        keepalive_idle_sec=_positive_int(
            transport.get("keepalive_idle_sec"),
            "camera keepalive_idle_sec",
        ),
        keepalive_interval_sec=_positive_int(
            transport.get("keepalive_interval_sec"),
            "camera keepalive_interval_sec",
        ),
        keepalive_count=_positive_int(
            transport.get("keepalive_count"),
            "camera keepalive_count",
        ),
        nav_source_session_state_file=nav_state_file,
        nav_receiver_session_state_topic=_topic(
            nav_binding.get("receiver_session_state_topic"),
            "camera nav receiver_session_state_topic",
        ),
        nav_global_frame=nav_global_frame,
        nav_base_frame=nav_base_frame,
        max_pose_capture_delta_sec=_positive_float(
            nav_binding.get("max_pose_capture_delta_sec"),
            "camera max_pose_capture_delta_sec",
        ),
        require_nav_context=True,
        output_topics=output_topics,
    )
