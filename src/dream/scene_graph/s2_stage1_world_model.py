from __future__ import annotations

import json
import math
import os
import re
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Protocol, Sequence

import numpy as np
from PIL import Image

from dream.s2_relay_protocol import decode_session_state
from dream.scene_graph.instance_extractor import bbox_iou_3d, canonical_class_name
from dream.scene_graph.online_fixture_verifier import (
    OnlineFixtureVerificationConfig,
    authoritative_online_fixture_candidates,
    verify_online_fixture_tracks,
)
from dream.scene_graph.online_memory import (
    OnlineMemoryConfig,
    memory_candidates,
    online_memory_summary,
    update_online_memory,
)


@dataclass(frozen=True)
class S2Stage1InputContract:
    """Read-only inputs accepted by the S2 Stage-1 world-model adapter.

    The class is deliberately descriptive: the core below does not create ROS
    publishers or clients.  A live adapter may subscribe to these topics and
    translate synchronized messages into :class:`S2Stage1Observation`.
    """

    rgb_topic: str = "/s2_relay/color/image_raw"
    depth_topic: str = "/s2_relay/depth/image_rect_raw"
    camera_info_topic: str = "/s2_relay/color/camera_info"
    camera_points_topic: str = ""
    camera_pair_audit_topic: str = "/s2_relay/camera_audit"
    global_odom_topic: str = "/s2_relay/global_odom"
    capture_odom_topic: str = "/s2_relay/capture_odom"
    map_topic: str = "/s2_relay/map"
    session_state_topic: str = "/s2_relay/session_state"
    global_frame: str = "map"
    base_frame: str = "base_link"
    camera_frame: str = "camera_front_optical"
    published_ros_topics: tuple[str, ...] = ()
    forbidden_topics: tuple[str, ...] = (
        "/cmd_vel",
        "/s2_nav2/cmd_vel_raw",
        "/s2_nav2/cmd_vel_smoothed",
        "/s2_nav2/cmd_vel",
        "/move/ManualMoveCmd",
        "/move/AutoMoveCmd",
        "/navigate_to_pose",
        "/tf",
        "/tf_static",
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def validate_read_only(self) -> None:
        if self.published_ros_topics:
            raise ValueError(
                "S2 Stage-1 is filesystem-output-only and may not publish ROS topics"
            )
        inputs = {
            topic
            for topic in (
                self.rgb_topic,
                self.depth_topic,
                self.camera_info_topic,
                self.camera_points_topic,
                self.camera_pair_audit_topic,
                self.global_odom_topic,
                self.capture_odom_topic,
                self.map_topic,
                self.session_state_topic,
            )
            if topic
        }
        forbidden = set(self.forbidden_topics)
        overlap = sorted(inputs & forbidden)
        if overlap:
            raise ValueError(f"read-only input contract contains forbidden topics: {overlap}")
        if any(not topic.startswith("/") for topic in inputs):
            raise ValueError("all configured S2 Stage-1 input topics must be absolute")
        if self.global_frame != "map":
            raise ValueError("S2 Stage-1 must consume poses in the authoritative map frame")


@dataclass(frozen=True)
class S2Stage1WorldModelConfig:
    """Frozen positive-only policy for the first S2 real-robot stage."""

    fixture_labels: tuple[str, ...]
    inspection_labels: tuple[str, ...] = ()
    min_confirmations: int = 3
    association_distance_m: float = 0.80
    association_min_iou_3d: float = 0.04
    center_update_alpha: float = 0.35
    max_position_history: int = 32
    max_source_observation_history: int = 64
    positive_only: bool = True
    motion_authorized: bool = False
    input_contract: S2Stage1InputContract = field(
        default_factory=S2Stage1InputContract
    )
    memory: OnlineMemoryConfig = field(default_factory=OnlineMemoryConfig)
    verification: OnlineFixtureVerificationConfig = field(
        default_factory=lambda: OnlineFixtureVerificationConfig(
            enabled=True,
            selective=True,
            direct_accept_min_confirmations=3,
            max_calls_per_check=0,
            max_total_attempts_per_track=2,
        )
    )

    def __post_init__(self) -> None:
        labels = tuple(
            dict.fromkeys(
                canonical_class_name(str(value))
                for value in self.fixture_labels
                if canonical_class_name(str(value))
            )
        )
        inspections = tuple(
            dict.fromkeys(
                canonical_class_name(str(value))
                for value in (self.inspection_labels or labels)
                if canonical_class_name(str(value))
            )
        )
        if not labels:
            raise ValueError("fixture_labels must contain at least one coarse class")
        if not set(inspections).issubset(set(labels)):
            raise ValueError("inspection_labels must be a subset of fixture_labels")
        if int(self.min_confirmations) < 3:
            raise ValueError("S2 Stage-1 requires at least three cross-frame confirmations")
        if not self.positive_only:
            raise ValueError("S2 Stage-1 sparse depth is positive-only by design")
        if self.motion_authorized:
            raise ValueError("S2 Stage-1 must not authorize chassis motion")
        if not self.verification.enabled:
            raise ValueError("authoritative fixture verification may not be disabled")
        self.input_contract.validate_read_only()
        object.__setattr__(self, "fixture_labels", labels)
        object.__setattr__(self, "inspection_labels", inspections)

    def effective_memory_config(self) -> OnlineMemoryConfig:
        """Return the existing memory policy with all negative paths disabled."""

        return replace(
            self.memory,
            enabled=True,
            visible_miss_log_odds=0.0,
            vlm_negative_log_odds=0.0,
            removal_probability=0.0,
            min_visible_misses_for_removal=2**31 - 1,
        )

    def effective_verification_config(self) -> OnlineFixtureVerificationConfig:
        labels = tuple(dict.fromkeys([*self.fixture_labels, "none"]))
        return replace(
            self.verification,
            enabled=True,
            classification_labels=labels,
            authoritative_labels=self.fixture_labels,
            direct_accept_min_confirmations=max(
                int(self.min_confirmations),
                int(self.verification.direct_accept_min_confirmations),
            ),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "fixture_labels": list(self.fixture_labels),
            "inspection_labels": list(self.inspection_labels),
            "min_confirmations": int(self.min_confirmations),
            "association_distance_m": float(self.association_distance_m),
            "association_min_iou_3d": float(self.association_min_iou_3d),
            "center_update_alpha": float(self.center_update_alpha),
            "max_position_history": int(self.max_position_history),
            "max_source_observation_history": int(
                self.max_source_observation_history
            ),
            "positive_only": True,
            "motion_authorized": False,
            "input_contract": self.input_contract.to_dict(),
            "memory": self.effective_memory_config().to_dict(),
            "verification": asdict(self.effective_verification_config()),
        }


@dataclass
class S2Stage1Observation:
    """One synchronized, map-frame observation delivered by an input adapter.

    ``sparse_depth_m`` uses NaN (zero is also tolerated) for unobserved pixels.
    ``camera_pose`` is
    ``T_map_camera``.  Coarse proposals must already be expressed in ``map``;
    they may be supplied directly for replay or produced by a semantic adapter
    from the RGB-D fields.
    """

    frame: int
    capture_stamp: float
    map_session_id: str
    map_revision: int
    map_available: bool
    rgb: np.ndarray | None
    sparse_depth_m: np.ndarray | None
    intrinsics: np.ndarray | None
    camera_pose: np.ndarray | None
    proposals: list[dict[str, Any]] = field(default_factory=list)
    source: dict[str, Any] = field(default_factory=dict)
    map_metadata: dict[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if int(self.frame) < 0:
            raise ValueError("frame must be non-negative")
        if not np.isfinite(float(self.capture_stamp)):
            raise ValueError("capture_stamp must be finite")
        if not re.fullmatch(r"[A-Za-z0-9_.:-]{1,128}", str(self.map_session_id)):
            raise ValueError("map_session_id is missing or unsafe")
        if int(self.map_revision) < 0:
            raise ValueError("map_revision must be non-negative")
        if not self.map_available:
            raise ValueError("authoritative /s2_relay/map is not available")
        if bool(self.source.get("ground_truth_used", False)):
            raise ValueError("S2 real-robot Stage-1 forbids ground-truth inputs")
        relay_state_source = self.map_metadata.get("relay_session_state")
        if not isinstance(relay_state_source, dict):
            raise ValueError(
                "map_metadata.relay_session_state is required and must originate "
                "from /s2_relay/session_state"
            )
        relay_state = decode_session_state(
            json.dumps(
                relay_state_source,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
                allow_nan=False,
            )
        )
        if relay_state["session_id"] != str(self.map_session_id):
            raise ValueError("observation session differs from relay session state")
        if int(relay_state["map_revision"]) != int(self.map_revision):
            raise ValueError("observation map revision differs from relay session state")
        if int(relay_state["map_revision"]) < 1:
            raise ValueError("relay session state has no published map yet")
        if not str(relay_state["map_content_sha256"]):
            raise ValueError("relay session state lacks the published map checksum")
        if (
            relay_state["global_frame"] != "map"
            or relay_state["base_frame"] != "base_link"
        ):
            raise ValueError("relay session state is not map -> base_link")
        observed_checksum = str(
            self.map_metadata.get("map_content_sha256") or ""
        ).lower()
        if not observed_checksum:
            raise ValueError("cached OccupancyGrid checksum metadata is required")
        if observed_checksum != relay_state["map_content_sha256"]:
            raise ValueError("cached OccupancyGrid checksum differs from session state")
        if self.rgb is not None:
            rgb = np.asarray(self.rgb)
            if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
                raise ValueError("rgb must be an HxWx3 uint8 RGB array")
        if self.sparse_depth_m is not None:
            depth = np.asarray(self.sparse_depth_m)
            if depth.ndim != 2:
                raise ValueError("sparse_depth_m must be HxW")
            if self.rgb is not None and depth.shape != np.asarray(self.rgb).shape[:2]:
                raise ValueError("RGB and sparse depth image shapes differ")
            finite = depth[np.isfinite(depth)]
            if finite.size and float(finite.min()) < 0.0:
                raise ValueError(
                    "sparse depth may use NaN/zero for missing pixels, not negatives"
                )
        if self.intrinsics is not None:
            intrinsics = np.asarray(self.intrinsics, dtype=np.float64)
            if intrinsics.shape != (3, 3) or not np.all(np.isfinite(intrinsics)):
                raise ValueError("intrinsics must be a finite 3x3 matrix")
        if self.camera_pose is not None:
            pose = np.asarray(self.camera_pose, dtype=np.float64)
            if pose.shape != (4, 4) or not np.all(np.isfinite(pose)):
                raise ValueError("camera_pose must be a finite 4x4 T_map_camera")
            if not np.allclose(pose[3], [0.0, 0.0, 0.0, 1.0], atol=1e-5):
                raise ValueError("camera_pose has an invalid homogeneous last row")

    def input_health(self) -> dict[str, Any]:
        depth = (
            np.asarray(self.sparse_depth_m)
            if self.sparse_depth_m is not None
            else None
        )
        valid_depth = (
            np.isfinite(depth) & (depth > 0.0) if depth is not None else None
        )
        total_pixels = int(depth.size) if depth is not None else 0
        valid_pixels = int(np.count_nonzero(valid_depth)) if valid_depth is not None else 0
        return {
            "rgb_available": self.rgb is not None,
            "sparse_depth_available": depth is not None,
            "camera_info_available": self.intrinsics is not None,
            "camera_pose_available": self.camera_pose is not None,
            "map_available": bool(self.map_available),
            "relay_session_state_validated": True,
            "valid_sparse_depth_pixels": valid_pixels,
            "depth_pixel_coverage": (
                float(valid_pixels / total_pixels) if total_pixels else 0.0
            ),
            "negative_visibility_admissible": False,
            "negative_visibility_reason": (
                "S2 Stage-1 sparse depth cannot prove full remembered-extent "
                "visibility; observable_track_ids is intentionally not invoked"
            ),
        }


def normalize_standardized_rgb(
    image: np.ndarray,
    *,
    encoding: str,
) -> np.ndarray:
    """Convert a standard ROS RGB/BGR image into DREAM's RGB uint8 order."""

    array = np.asarray(image)
    if array.ndim != 3 or array.shape[2] != 3 or array.dtype != np.uint8:
        raise ValueError("standardized RGB input must be HxWx3 uint8")
    normalized_encoding = str(encoding or "").strip().lower()
    if normalized_encoding == "rgb8":
        return np.ascontiguousarray(array)
    if normalized_encoding == "bgr8":
        return np.ascontiguousarray(array[:, :, ::-1])
    raise ValueError(f"unsupported standardized RGB encoding: {encoding!r}")


def normalize_standardized_sparse_depth(
    depth: np.ndarray,
    *,
    encoding: str,
) -> np.ndarray:
    """Convert 16UC1-mm or 32FC1-m sparse depth to metres with NaN holes."""

    array = np.asarray(depth)
    if array.ndim != 2:
        raise ValueError("standardized sparse depth must be HxW")
    normalized_encoding = str(encoding or "").strip().lower()
    if normalized_encoding == "16uc1":
        if not np.issubdtype(array.dtype, np.integer):
            raise ValueError("16UC1 sparse depth must use an integer dtype")
        result = array.astype(np.float32) * 0.001
    elif normalized_encoding == "32fc1":
        if not np.issubdtype(array.dtype, np.floating):
            raise ValueError("32FC1 sparse depth must use a floating dtype")
        result = array.astype(np.float32)
    else:
        raise ValueError(
            f"unsupported standardized sparse-depth encoding: {encoding!r}"
        )
    invalid = ~np.isfinite(result) | (result <= 0.0)
    result[invalid] = np.nan
    return np.ascontiguousarray(result)


def compose_map_camera_pose(
    map_from_base: np.ndarray,
    base_from_camera: np.ndarray,
) -> np.ndarray:
    """Compose the authoritative global pose with the frozen camera extrinsic."""

    left = np.asarray(map_from_base, dtype=np.float64)
    right = np.asarray(base_from_camera, dtype=np.float64)
    for name, matrix in (
        ("map_from_base", left),
        ("base_from_camera", right),
    ):
        if matrix.shape != (4, 4) or not np.all(np.isfinite(matrix)):
            raise ValueError(f"{name} must be a finite 4x4 transform")
        if not np.allclose(matrix[3], [0.0, 0.0, 0.0, 1.0], atol=1e-5):
            raise ValueError(f"{name} has an invalid homogeneous last row")
    return (left @ right).astype(np.float32)


def observation_from_standardized_inputs(
    *,
    frame: int,
    capture_stamp: float,
    relay_session_state: str | bytes,
    cached_map_content_sha256: str,
    rgb: np.ndarray,
    rgb_encoding: str,
    sparse_depth: np.ndarray,
    depth_encoding: str,
    intrinsics: np.ndarray,
    map_from_base: np.ndarray,
    base_from_camera: np.ndarray,
    proposals: Sequence[dict[str, Any]] = (),
    source: dict[str, Any] | None = None,
    map_metadata: dict[str, Any] | None = None,
) -> S2Stage1Observation:
    """Build the core input from the frozen camera/nav relay surfaces.

    The map session and revision are derived only from the strict nav-relay
    manifest.  Neither OccupancyGrid/Odometry timestamps nor caller-provided
    aliases are accepted as session identifiers.
    """

    session_state = decode_session_state(relay_session_state)
    metadata = dict(map_metadata or {})
    metadata.update(
        {
            "relay_session_state": session_state,
            "map_content_sha256": str(cached_map_content_sha256).lower(),
        }
    )
    observation = S2Stage1Observation(
        frame=int(frame),
        capture_stamp=float(capture_stamp),
        map_session_id=str(session_state["session_id"]),
        map_revision=int(session_state["map_revision"]),
        map_available=bool(
            int(session_state["map_revision"]) > 0
            and session_state["map_content_sha256"]
        ),
        rgb=normalize_standardized_rgb(rgb, encoding=rgb_encoding),
        sparse_depth_m=normalize_standardized_sparse_depth(
            sparse_depth,
            encoding=depth_encoding,
        ),
        intrinsics=np.asarray(intrinsics, dtype=np.float32),
        camera_pose=compose_map_camera_pose(
            map_from_base,
            base_from_camera,
        ),
        proposals=[dict(item) for item in proposals],
        source=dict(source or {}),
        map_metadata=metadata,
    )
    observation.validate()
    return observation


class S2CoarseFixtureProposalAdapter(Protocol):
    """Adapter boundary between standardized RGB-D and coarse proposals."""

    def propose(self, observation: S2Stage1Observation) -> Sequence[dict[str, Any]]:
        """Return map-frame coarse proposals for one synchronized observation."""


def _jsonable(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _atomic_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(_jsonable(payload), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", canonical_class_name(text)).strip("_") or "fixture"


class S2Stage1WorldModel:
    """Positive-only, filesystem-output PBD-AG world model for S2 Stage-1."""

    def __init__(
        self,
        *,
        config: S2Stage1WorldModelConfig,
        output_dir: Path | str | None = None,
        verification_client: Callable[[list[Any]], str] | None = None,
    ) -> None:
        self.config = config
        self.memory_config = config.effective_memory_config()
        self.verification_config = config.effective_verification_config()
        self.output_dir = (
            Path(output_dir).expanduser().resolve() if output_dir is not None else None
        )
        self.verification_client = verification_client
        if self.verification_client is not None and self.output_dir is None:
            raise ValueError(
                "verification_client requires output_dir so projected RGB evidence "
                "remains auditable"
            )
        self.tracks: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self.persistent_track_ids: set[str] = set()
        self.authoritative_track_ids: set[str] = set()
        self.class_counters: dict[str, int] = {}
        self.map_session_id: str | None = None
        self.last_map_revision = -1
        self.last_map_checksum = ""
        self.last_session_status_sequence = -1
        self.last_frame = -1
        self._written_event_count = 0
        if self.output_dir is not None:
            self.output_dir.mkdir(parents=True, exist_ok=True)
            for name in ("rgb", "depth", "intrinsics", "camera_pose", "frames"):
                (self.output_dir / name).mkdir(parents=True, exist_ok=True)
            _atomic_json(
                self.output_dir / "input_contract.json",
                {
                    "schema_version": "dream/s2-stage1-input-contract/v1",
                    "config": self.config.to_dict(),
                    "safety": {
                        "read_only": True,
                        "motion_authorized": False,
                        "ros_publishers": [],
                        "negative_evidence_enabled": False,
                    },
                },
            )

    def ingest_with_adapter(
        self,
        observation: S2Stage1Observation,
        adapter: S2CoarseFixtureProposalAdapter,
    ) -> dict[str, Any]:
        proposals = list(adapter.propose(observation))
        return self.ingest(observation, proposals=proposals)

    def ingest(
        self,
        observation: S2Stage1Observation,
        *,
        proposals: Sequence[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        observation.validate()
        self._validate_sequence(observation)
        self._save_sensor_evidence(observation)
        normalized, rejected_inputs = self._normalise_proposals(
            list(observation.proposals if proposals is None else proposals),
            frame=int(observation.frame),
        )
        observed_ids, association_audit = self._associate(
            normalized,
            frame=int(observation.frame),
        )

        client = self.verification_client or self._disabled_vlm_client
        verification_reports = verify_online_fixture_tracks(
            self.tracks,
            runtime_dirs=self._runtime_dirs(),
            config=self.verification_config,
            client=client,
            frame_count=int(observation.frame),
            min_confirmations=int(self.config.min_confirmations),
        )

        events_before = len(self.events)
        # Fail closed: S2's ~0.8% sparse depth coverage is useful positive
        # geometry, but it cannot establish that an entire remembered extent
        # was visible.  Therefore observable_track_ids_set is always empty.
        update_online_memory(
            self.tracks,
            frame_count=int(observation.frame),
            observed_track_ids=observed_ids,
            observable_track_ids_set=set(),
            persistent_track_ids=set(self.persistent_track_ids),
            min_confirmations=int(self.config.min_confirmations),
            config=self.memory_config,
            events=self.events,
            scope="coarse_fixture",
        )
        new_memory_events = self.events[events_before:]
        forbidden_events = [
            event
            for event in new_memory_events
            if event.get("event") in {"negative_observation", "remove"}
        ]
        if forbidden_events or any(
            str(track.get("memory_state")) == "removed" for track in self.tracks
        ):
            raise RuntimeError(
                "positive-only invariant violated: negative evidence or removal occurred"
            )

        authoritative = self._materialize_authoritative()
        current_authoritative_ids = {
            str(candidate.get("object_id") or "") for candidate in authoritative
        } - {""}
        newly_authoritative = (
            current_authoritative_ids - self.authoritative_track_ids
        )
        for track_id in sorted(newly_authoritative):
            track = next(
                item
                for item in authoritative
                if str(item.get("object_id") or "") == track_id
            )
            self._append_event(
                frame=int(observation.frame),
                event="publish_authoritative",
                track=track,
                details={
                    "gate": "online_fixture_verifier_and_online_memory",
                    "graph_scope": "coarse_fixture",
                },
            )
        self.authoritative_track_ids.update(current_authoritative_ids)
        self.persistent_track_ids.update(current_authoritative_ids)

        graph = self._relation_graph(
            authoritative,
            frame=int(observation.frame),
            map_session_id=observation.map_session_id,
            map_revision=int(observation.map_revision),
            map_content_sha256=str(
                observation.map_metadata["relay_session_state"][
                    "map_content_sha256"
                ]
            ),
        )
        queue = self._suggested_inspection_queue(
            authoritative_ids=current_authoritative_ids,
            frame=int(observation.frame),
            map_session_id=observation.map_session_id,
        )
        visibility_audit = {
            str(track.get("object_id") or ""): {
                "observable": False,
                "negative_evidence_admissible": False,
                "reason": "sparse_depth_fail_closed_positive_only",
            }
            for track in self.tracks
            if str(track.get("object_id") or "")
        }
        memory = online_memory_summary(
            frame_count=int(observation.frame),
            fixture_tracks=self.tracks,
            dynamic_tracks=[],
            events=self.events,
            visibility_audit=visibility_audit,
            config=self.memory_config,
        )
        state = {
            "schema_version": "dream/s2-stage1-world-model/v1",
            "frame": int(observation.frame),
            "capture_stamp": float(observation.capture_stamp),
            "map_session_id": observation.map_session_id,
            "map_revision": int(observation.map_revision),
            "mode": "coarse_mapping_no_motion",
            "read_only": True,
            "motion_authorized": False,
            "negative_evidence_enabled": False,
            "input_health": observation.input_health(),
            "source": _jsonable(observation.source),
            "map_metadata": _jsonable(observation.map_metadata),
            "proposal_count": len(normalized),
            "rejected_input_proposals": rejected_inputs,
            "association_audit": association_audit,
            "verification_reports": verification_reports,
            "track_count": len(self.tracks),
            "authoritative_fixture_count": len(authoritative),
            "suggested_inspection_count": len(queue["items"]),
            "authoritative_track_ids": sorted(current_authoritative_ids),
            "tracks": self.tracks,
            "relation_graph": graph,
            "suggested_inspection_queue": queue,
            "event_count": len(self.events),
            "ground_truth_used": False,
        }
        self.last_frame = int(observation.frame)
        self.last_map_revision = int(observation.map_revision)
        relay_state = observation.map_metadata["relay_session_state"]
        self.last_map_checksum = str(relay_state["map_content_sha256"])
        self.last_session_status_sequence = int(relay_state["status_sequence"])
        self._write_outputs(state=state, memory=memory, graph=graph, queue=queue)
        return _jsonable(state)

    def _validate_sequence(self, observation: S2Stage1Observation) -> None:
        if int(observation.frame) <= self.last_frame:
            raise ValueError(
                f"non-monotonic observation frame {observation.frame}; "
                f"last={self.last_frame}"
            )
        if self.map_session_id is None:
            self.map_session_id = str(observation.map_session_id)
        elif str(observation.map_session_id) != self.map_session_id:
            raise ValueError(
                "map session changed; start a new S2Stage1WorldModel instead of "
                "silently mixing coordinate frames"
            )
        if int(observation.map_revision) < self.last_map_revision:
            raise ValueError(
                f"map revision regressed from {self.last_map_revision} "
                f"to {observation.map_revision}"
            )
        relay_state = observation.map_metadata["relay_session_state"]
        status_sequence = int(relay_state["status_sequence"])
        checksum = str(relay_state["map_content_sha256"])
        if status_sequence < self.last_session_status_sequence:
            raise ValueError(
                "relay session status sequence regressed; cached map/state order "
                "is not trustworthy"
            )
        if (
            int(observation.map_revision) > self.last_map_revision >= 0
            and status_sequence <= self.last_session_status_sequence
        ):
            raise ValueError(
                "map revision advanced without a newer relay session status"
            )
        if (
            int(observation.map_revision) == self.last_map_revision
            and self.last_map_checksum
            and checksum != self.last_map_checksum
        ):
            raise ValueError(
                "same map revision arrived with a different content checksum"
            )

    def _runtime_dirs(self) -> dict[str, Path]:
        if self.output_dir is None:
            # No online VLM calls are possible without an evidence directory.
            # Sensor-consensus acceptance still runs before the client branch.
            return {}
        return {
            "rgb": self.output_dir / "rgb",
            "intrinsics": self.output_dir / "intrinsics",
            "camera_pose": self.output_dir / "camera_pose",
        }

    @staticmethod
    def _disabled_vlm_client(_message: list[Any]) -> str:
        raise RuntimeError("S2 Stage-1 VLM client is not configured")

    def _save_sensor_evidence(self, observation: S2Stage1Observation) -> None:
        if self.output_dir is None:
            return
        stem = f"{int(observation.frame):06d}"
        if observation.rgb is not None:
            Image.fromarray(np.asarray(observation.rgb), mode="RGB").save(
                self.output_dir / "rgb" / f"{stem}.png"
            )
        if observation.sparse_depth_m is not None:
            np.save(
                self.output_dir / "depth" / f"{stem}.npy",
                np.asarray(observation.sparse_depth_m, dtype=np.float32),
            )
        if observation.intrinsics is not None:
            np.save(
                self.output_dir / "intrinsics" / f"{stem}.npy",
                np.asarray(observation.intrinsics, dtype=np.float32),
            )
        if observation.camera_pose is not None:
            np.save(
                self.output_dir / "camera_pose" / f"{stem}.npy",
                np.asarray(observation.camera_pose, dtype=np.float32),
            )

    def _normalise_proposals(
        self,
        proposals: list[dict[str, Any]],
        *,
        frame: int,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        accepted: list[dict[str, Any]] = []
        rejected: list[dict[str, Any]] = []
        allowed = set(self.config.fixture_labels)
        for index, source in enumerate(proposals):
            reason = ""
            try:
                class_name = canonical_class_name(str(source.get("class_name") or ""))
                center = np.asarray(source.get("center"), dtype=np.float64).reshape(3)
                bbox_min = np.asarray(source.get("bbox_min"), dtype=np.float64).reshape(3)
                bbox_max = np.asarray(source.get("bbox_max"), dtype=np.float64).reshape(3)
                confidence = float(source.get("confidence", 0.0))
                mean_similarity = float(
                    source.get("mean_similarity", confidence)
                )
                margin = float(source.get("mean_score_margin", 0.0))
                num_points = max(0, int(source.get("num_points", 0)))
                if bool(source.get("ground_truth_used", False)):
                    reason = "ground_truth_proposal_forbidden"
                elif class_name not in allowed:
                    reason = "class_not_in_frozen_fixture_taxonomy"
                elif not (
                    np.all(np.isfinite(center))
                    and np.all(np.isfinite(bbox_min))
                    and np.all(np.isfinite(bbox_max))
                    and np.isfinite(confidence)
                    and np.isfinite(mean_similarity)
                    and np.isfinite(margin)
                ):
                    reason = "non_finite_geometry_or_score"
                elif np.any(bbox_max <= bbox_min):
                    reason = "degenerate_bbox"
                elif np.any(center < bbox_min - 0.25) or np.any(center > bbox_max + 0.25):
                    reason = "center_outside_bbox"
            except (AttributeError, TypeError, ValueError):
                class_name = canonical_class_name(
                    str(source.get("class_name") or "")
                    if isinstance(source, dict)
                    else ""
                )
                reason = "malformed_proposal"
            if reason:
                rejected.append(
                    {
                        "input_index": int(index),
                        "class_name": class_name,
                        "reason": reason,
                        "ground_truth_used": False,
                    }
                )
                continue
            item = {
                "class_name": class_name,
                "center": center.astype(float).tolist(),
                "bbox_min": bbox_min.astype(float).tolist(),
                "bbox_max": bbox_max.astype(float).tolist(),
                "confidence": float(np.clip(confidence, 0.0, 1.0)),
                "mean_similarity": float(np.clip(mean_similarity, 0.0, 1.0)),
                "mean_score_margin": float(max(0.0, margin)),
                "num_points": num_points,
                "parent_id": "floor_0",
                "parent_relation": "on",
                "source_obs_ids": [int(frame)],
                "latest_source_obs_id": int(frame),
                "source_proposal_id": str(
                    source.get("source_proposal_id")
                    or source.get("object_id")
                    or f"frame_{frame}_proposal_{index}"
                ),
                "ground_truth_used": False,
            }
            accepted.append(item)
        return accepted, rejected

    def _associate(
        self,
        proposals: list[dict[str, Any]],
        *,
        frame: int,
    ) -> tuple[set[str], list[dict[str, Any]]]:
        used_tracks: set[str] = set()
        observed_ids: set[str] = set()
        audit: list[dict[str, Any]] = []
        ordered = sorted(
            proposals,
            key=lambda item: (
                -float(item.get("confidence", 0.0)),
                str(item.get("source_proposal_id") or ""),
            ),
        )
        for proposal in ordered:
            candidates: list[tuple[float, float, float, dict[str, Any]]] = []
            p_center = np.asarray(proposal["center"], dtype=np.float64)
            p_min = np.asarray(proposal["bbox_min"], dtype=np.float64)
            p_max = np.asarray(proposal["bbox_max"], dtype=np.float64)
            for track in self.tracks:
                track_id = str(track.get("object_id") or "")
                if (
                    not track_id
                    or track_id in used_tracks
                    or canonical_class_name(str(track.get("class_name") or ""))
                    != proposal["class_name"]
                ):
                    continue
                t_center = np.asarray(track["center"], dtype=np.float64)
                distance = float(np.linalg.norm(p_center - t_center))
                iou = bbox_iou_3d(
                    p_min,
                    p_max,
                    np.asarray(track["bbox_min"], dtype=np.float64),
                    np.asarray(track["bbox_max"], dtype=np.float64),
                )
                admissible = bool(
                    distance <= float(self.config.association_distance_m)
                    or (
                        iou >= float(self.config.association_min_iou_3d)
                        and distance <= 2.0 * float(self.config.association_distance_m)
                    )
                )
                if admissible:
                    candidates.append((distance - 0.5 * iou, distance, -iou, track))
            if candidates:
                _cost, distance, negative_iou, track = min(
                    candidates,
                    key=lambda item: (item[0], item[1], item[2], item[3]["object_id"]),
                )
                self._update_track(track, proposal, frame=frame)
                association = "matched"
                iou = -negative_iou
            else:
                track = self._new_track(proposal, frame=frame)
                distance = 0.0
                iou = 1.0
                association = "new_track"
            track_id = str(track["object_id"])
            used_tracks.add(track_id)
            observed_ids.add(track_id)
            audit.append(
                {
                    "source_proposal_id": proposal["source_proposal_id"],
                    "track_id": track_id,
                    "association": association,
                    "center_distance_m": float(distance),
                    "bbox_iou_3d": float(iou),
                    "ground_truth_used": False,
                }
            )
        return observed_ids, audit

    def _new_track(
        self,
        proposal: dict[str, Any],
        *,
        frame: int,
    ) -> dict[str, Any]:
        class_name = str(proposal["class_name"])
        self.class_counters[class_name] = self.class_counters.get(class_name, 0) + 1
        track = {
            **proposal,
            "object_id": f"{_slug(class_name)}_{self.class_counters[class_name]}",
            "seen_checks": 1,
            "first_seen_frame": int(frame),
            "last_seen_frame": int(frame),
            "position_history": [
                {
                    "frame": int(frame),
                    "center": list(proposal["center"]),
                    "bbox_min": list(proposal["bbox_min"]),
                    "bbox_max": list(proposal["bbox_max"]),
                }
            ],
        }
        self.tracks.append(track)
        return track

    def _update_track(
        self,
        track: dict[str, Any],
        proposal: dict[str, Any],
        *,
        frame: int,
    ) -> None:
        if int(track.get("last_seen_frame", -1)) == int(frame):
            return
        alpha = float(np.clip(self.config.center_update_alpha, 0.0, 1.0))
        for key in ("center", "bbox_min", "bbox_max"):
            previous = np.asarray(track[key], dtype=np.float64)
            current = np.asarray(proposal[key], dtype=np.float64)
            track[key] = ((1.0 - alpha) * previous + alpha * current).tolist()
        for key in ("confidence", "mean_similarity", "mean_score_margin"):
            previous = float(track.get(key, proposal[key]))
            current = float(proposal[key])
            track[key] = float((1.0 - alpha) * previous + alpha * current)
        track["num_points"] = int(proposal.get("num_points", 0))
        track["seen_checks"] = int(track.get("seen_checks", 1)) + 1
        track["last_seen_frame"] = int(frame)
        source_ids = sorted(
            {
                *(int(value) for value in track.get("source_obs_ids", [])),
                int(frame),
            }
        )[-max(1, int(self.config.max_source_observation_history)) :]
        track["source_obs_ids"] = source_ids
        track["latest_source_obs_id"] = int(frame)
        track["source_proposal_id"] = proposal["source_proposal_id"]
        history = list(track.get("position_history") or [])
        history.append(
            {
                "frame": int(frame),
                "center": list(proposal["center"]),
                "bbox_min": list(proposal["bbox_min"]),
                "bbox_max": list(proposal["bbox_max"]),
            }
        )
        track["position_history"] = history[
            -max(1, int(self.config.max_position_history)) :
        ]

    def _materialize_authoritative(self) -> list[dict[str, Any]]:
        verified = authoritative_online_fixture_candidates(
            self.tracks,
            verification_enabled=True,
        )
        memory = memory_candidates(
            self.tracks,
            min_confirmations=int(self.config.min_confirmations),
            persistent_track_ids=set(self.persistent_track_ids),
        )
        memory_by_id = {
            str(candidate.get("object_id") or ""): candidate for candidate in memory
        }
        authoritative: list[dict[str, Any]] = []
        for verified_candidate in verified:
            track_id = str(verified_candidate.get("object_id") or "")
            memory_candidate = memory_by_id.get(track_id)
            if memory_candidate is None:
                continue
            authoritative.append({**memory_candidate, **verified_candidate})
        return sorted(
            authoritative,
            key=lambda item: (
                str(item.get("class_name") or ""),
                str(item.get("object_id") or ""),
            ),
        )

    def _relation_graph(
        self,
        authoritative: list[dict[str, Any]],
        *,
        frame: int,
        map_session_id: str,
        map_revision: int,
        map_content_sha256: str,
    ) -> dict[str, Any]:
        nodes: dict[str, dict[str, Any]] = {
            "floor_0": {
                "node_id": "floor_0",
                "object_id": "floor_0",
                "class_name": "floor",
                "parent_id": None,
                "parent_relation": None,
                "children": [],
                "authoritative": True,
                "source": "canonical_root",
            }
        }
        edges: list[dict[str, Any]] = []
        for candidate in authoritative:
            track_id = str(candidate["object_id"])
            node = {
                **candidate,
                "node_id": track_id,
                "parent_id": "floor_0",
                "parent_relation": "on",
                "children": [],
                "authoritative": True,
                "source": "positive_only_verified_coarse_fixture",
            }
            nodes[track_id] = node
            nodes["floor_0"]["children"].append(track_id)
            edges.append(
                {
                    "child_id": track_id,
                    "parent_id": "floor_0",
                    "relation": "on",
                    "confidence": float(candidate.get("confidence", 0.0)),
                    "authoritative": True,
                }
            )
        return {
            "schema_version": "dream/s2-stage1-coarse-relation-graph/v1",
            "graph_id": f"{map_session_id}:coarse:{frame:06d}",
            "map_session_id": map_session_id,
            "map_revision": int(map_revision),
            "map_content_sha256": str(map_content_sha256),
            "frame": int(frame),
            "root_id": "floor_0",
            "authoritative_only": True,
            "negative_evidence_enabled": False,
            "ground_truth_used": False,
            "nodes": nodes,
            "edges": edges,
        }

    def _suggested_inspection_queue(
        self,
        *,
        authoritative_ids: set[str],
        frame: int,
        map_session_id: str,
    ) -> dict[str, Any]:
        items: list[dict[str, Any]] = []
        allowed = set(self.config.inspection_labels)
        for track in self.tracks:
            track_id = str(track.get("object_id") or "")
            if (
                not track_id
                or track_id in authoritative_ids
                or canonical_class_name(str(track.get("class_name") or "")) not in allowed
            ):
                continue
            verification = (
                dict(track.get("online_vlm_verification") or {})
                if isinstance(track.get("online_vlm_verification"), dict)
                else {}
            )
            status = str(verification.get("status") or "pending")
            if status == "rejected":
                continue
            confirmations = int(track.get("seen_checks", 0))
            confirmation_deficit = max(
                0, int(self.config.min_confirmations) - confirmations
            )
            reasons: list[str] = []
            if confirmation_deficit:
                reasons.append("cross_frame_confirmation_deficit")
            if status in {"pending", "in_flight", "exhausted"}:
                reasons.append(f"semantic_verification_{status}")
            if not reasons:
                reasons.append("not_yet_authoritative")
            confidence = float(track.get("confidence", 0.0))
            priority = float(
                confirmation_deficit
                + (1.0 - np.clip(confidence, 0.0, 1.0))
                + (1.0 if status == "exhausted" else 0.0)
            )
            items.append(
                {
                    "track_id": track_id,
                    "class_name": str(track.get("class_name") or ""),
                    "center": list(track.get("center") or []),
                    "seen_checks": confirmations,
                    "required_confirmations": int(self.config.min_confirmations),
                    "verification_status": status,
                    "reasons": reasons,
                    "priority": priority,
                    "advisory_only": True,
                    "navigation_goal": None,
                    "motion_authorized": False,
                    "ground_truth_used": False,
                }
            )
        items.sort(key=lambda item: (-float(item["priority"]), item["track_id"]))
        return {
            "schema_version": "dream/s2-stage1-suggested-inspection-queue/v1",
            "map_session_id": map_session_id,
            "frame": int(frame),
            "queue_kind": "coarse_confirmation_suggestions",
            "advisory_only": True,
            "motion_authorized": False,
            "contains_navigation_commands": False,
            "items": items,
            "ground_truth_used": False,
        }

    def _append_event(
        self,
        *,
        frame: int,
        event: str,
        track: dict[str, Any],
        details: dict[str, Any],
    ) -> None:
        self.events.append(
            {
                "sequence": len(self.events) + 1,
                "frame": int(frame),
                "event": event,
                "scope": "coarse_fixture",
                "track_id": str(track.get("object_id") or ""),
                "class_name": str(track.get("class_name") or ""),
                "existence_probability": float(
                    track.get("existence_probability", 0.0)
                ),
                "memory_state": str(track.get("memory_state") or "hypothesis"),
                "details": details,
                "ground_truth_used": False,
            }
        )

    def _write_outputs(
        self,
        *,
        state: dict[str, Any],
        memory: dict[str, Any],
        graph: dict[str, Any],
        queue: dict[str, Any],
    ) -> None:
        if self.output_dir is None:
            return
        _atomic_json(self.output_dir / "state_latest.json", state)
        _atomic_json(self.output_dir / "online_memory_latest.json", memory)
        _atomic_json(self.output_dir / "relation_graph_latest.json", graph)
        _atomic_json(
            self.output_dir / "suggested_inspection_queue_latest.json",
            queue,
        )
        _atomic_json(
            self.output_dir / "frames" / f"frame_{int(state['frame']):06d}.json",
            state,
        )
        new_events = self.events[self._written_event_count :]
        if new_events:
            with (self.output_dir / "events.jsonl").open(
                "a", encoding="utf-8"
            ) as handle:
                for event in new_events:
                    handle.write(
                        json.dumps(_jsonable(event), ensure_ascii=False) + "\n"
                    )
            self._written_event_count = len(self.events)
