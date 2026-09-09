"""ROS-independent validation primitives for external navigation inputs."""

from dataclasses import dataclass
import math
from typing import Optional, Sequence, Tuple


LIVE_MAPPING = 'live_mapping'
ANCHOR_ALIGNMENT = 'anchor_alignment'
FIXED_RELOCALIZATION = 'fixed_relocalization'
SUPPORTED_LOCALIZATION_MODES = (
    LIVE_MAPPING,
    ANCHOR_ALIGNMENT,
    FIXED_RELOCALIZATION,
)


def normalize_localization_mode(mode: str) -> str:
    """Validate and normalize the mutually exclusive map/localization mode."""

    normalized = str(mode).strip().lower()
    if normalized not in SUPPORTED_LOCALIZATION_MODES:
        raise ValueError(
            f'unsupported localization mode {mode!r}; expected one of '
            f'{SUPPORTED_LOCALIZATION_MODES}'
        )
    return normalized


def mode_uses_global_relocalization(mode: str) -> bool:
    return normalize_localization_mode(mode) == FIXED_RELOCALIZATION


@dataclass(frozen=True)
class GridGeometry:
    """Geometry and cells required to validate poses and goals."""

    frame_id: str
    resolution: float
    width: int
    height: int
    origin_x: float
    origin_y: float
    origin_yaw: float
    cells: Tuple[int, ...]


def normalize_angle(angle: float) -> float:
    """Wrap an angle to [-pi, pi)."""

    return (float(angle) + math.pi) % (2.0 * math.pi) - math.pi


def quaternion_norm(quaternion: Sequence[float]) -> float:
    return math.sqrt(sum(float(value) ** 2 for value in quaternion))


def planar_yaw(quaternion: Sequence[float]) -> float:
    x, y, z, w = (float(value) for value in quaternion)
    return math.atan2(
        2.0 * (w * z + x * y),
        1.0 - 2.0 * (y * y + z * z),
    )


def quaternion_is_valid(
    quaternion: Sequence[float],
    *,
    allow_unset: bool = False,
    norm_tolerance: float = 0.05,
) -> bool:
    """Return whether a quaternion is finite and approximately normalized."""

    values = tuple(float(value) for value in quaternion)
    if len(values) != 4 or not all(math.isfinite(value) for value in values):
        return False
    norm = quaternion_norm(values)
    if allow_unset and norm <= 1.0e-9:
        return True
    return abs(norm - 1.0) <= float(norm_tolerance)


def validate_grid(
    *,
    frame_id: str,
    resolution: float,
    width: int,
    height: int,
    origin: Sequence[float],
    cells: Sequence[int],
    expected_frame: str,
    maximum_cells: int,
) -> Tuple[Optional[GridGeometry], str]:
    """Validate an OccupancyGrid-like payload without importing ROS."""

    if str(frame_id) != str(expected_frame):
        return None, f'map frame {frame_id!r} != {expected_frame!r}'
    if not math.isfinite(float(resolution)) or float(resolution) <= 0.0:
        return None, 'map resolution must be finite and positive'
    width, height = int(width), int(height)
    if width <= 0 or height <= 0:
        return None, 'map width and height must be positive'
    count = width * height
    if count > int(maximum_cells):
        return None, f'map has {count} cells; limit is {maximum_cells}'
    if len(cells) != count:
        return None, f'map data has {len(cells)} cells; expected {count}'
    if any(int(value) < -1 or int(value) > 100 for value in cells):
        return None, 'map cells must be in [-1, 100]'
    if len(origin) != 7 or not all(math.isfinite(float(v)) for v in origin):
        return None, 'map origin must contain seven finite values'
    quaternion = origin[3:7]
    if not quaternion_is_valid(quaternion):
        return None, 'map origin quaternion is not normalized'
    geometry = GridGeometry(
        frame_id=str(frame_id),
        resolution=float(resolution),
        width=width,
        height=height,
        origin_x=float(origin[0]),
        origin_y=float(origin[1]),
        origin_yaw=planar_yaw(quaternion),
        cells=tuple(int(value) for value in cells),
    )
    return geometry, ''


def world_to_grid(
    geometry: GridGeometry, x: float, y: float
) -> Optional[Tuple[int, int]]:
    """Convert map coordinates into an oriented occupancy-grid cell."""

    if not math.isfinite(float(x)) or not math.isfinite(float(y)):
        return None
    dx = float(x) - geometry.origin_x
    dy = float(y) - geometry.origin_y
    cosine = math.cos(geometry.origin_yaw)
    sine = math.sin(geometry.origin_yaw)
    local_x = cosine * dx + sine * dy
    local_y = -sine * dx + cosine * dy
    column = int(math.floor(local_x / geometry.resolution))
    row = int(math.floor(local_y / geometry.resolution))
    if not (0 <= column < geometry.width and 0 <= row < geometry.height):
        return None
    return column, row


def validate_map_position(
    geometry: GridGeometry,
    x: float,
    y: float,
    *,
    occupancy_threshold: int,
    allow_unknown: bool,
) -> str:
    """Return an empty string when a position lies in an admissible cell."""

    cell = world_to_grid(geometry, x, y)
    if cell is None:
        return 'position is outside the current map'
    column, row = cell
    value = geometry.cells[row * geometry.width + column]
    if value < 0 and not allow_unknown:
        return 'position is in an unknown map cell'
    if value >= int(occupancy_threshold):
        return f'position is in an occupied map cell ({value})'
    return ''


def pose_covariance_is_valid(
    covariance: Sequence[float],
    *,
    maximum_xy_variance: float,
    maximum_yaw_variance: float,
) -> Tuple[bool, str]:
    """Validate x/y/yaw covariance entries used by the planar navigator."""

    if len(covariance) != 36:
        return False, 'pose covariance must contain 36 entries'
    selected = (
        float(covariance[0]),
        float(covariance[7]),
        float(covariance[35]),
    )
    if not all(math.isfinite(value) and value >= 0.0 for value in selected):
        return False, 'x/y/yaw covariance must be finite and non-negative'
    if max(selected[:2]) > float(maximum_xy_variance):
        return False, 'x/y localization variance exceeds the configured limit'
    if selected[2] > float(maximum_yaw_variance):
        return False, 'yaw localization variance exceeds the configured limit'
    return True, ''


def pose_jump_is_valid(
    previous: Optional[Tuple[float, float, float]],
    current: Tuple[float, float, float],
    *,
    maximum_distance: float,
    maximum_yaw: float,
) -> Tuple[bool, str]:
    """Reject discontinuous corrections while a navigation session is live."""

    if previous is None:
        return True, ''
    distance = math.hypot(current[0] - previous[0], current[1] - previous[1])
    yaw_delta = abs(normalize_angle(current[2] - previous[2]))
    if distance > float(maximum_distance):
        return False, f'localization jumped {distance:.3f} m'
    if yaw_delta > float(maximum_yaw):
        return False, f'localization yaw jumped {math.degrees(yaw_delta):.1f} deg'
    return True, ''


def source_stamp_is_valid(
    stamp_seconds: float,
    now_seconds: float,
    *,
    maximum_age: float,
    maximum_future_offset: float,
) -> Tuple[bool, str]:
    """Validate a cross-host source timestamp against the local ROS clock."""

    stamp_seconds = float(stamp_seconds)
    now_seconds = float(now_seconds)
    if not math.isfinite(stamp_seconds) or stamp_seconds <= 0.0:
        return False, 'source timestamp is missing or invalid'
    if not math.isfinite(now_seconds):
        return False, 'local clock is invalid'
    age = now_seconds - stamp_seconds
    if age > float(maximum_age):
        return False, f'source timestamp is stale ({age:.3f}s)'
    if age < -float(maximum_future_offset):
        return False, f'source timestamp is {abs(age):.3f}s in the future'
    return True, ''
