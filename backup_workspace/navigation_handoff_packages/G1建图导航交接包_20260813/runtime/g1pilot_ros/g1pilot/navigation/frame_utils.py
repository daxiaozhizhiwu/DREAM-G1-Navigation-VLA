"""Small planar-frame helpers shared by the G1 navigation nodes."""

import math


def resolve_output_frame(configured_frame, source_frame, fallback='odom'):
    """Return an explicit frame or preserve the source message frame.

    Relabeling a pose without transforming it is invalid.  An empty configured
    frame therefore means "preserve the source frame", with a final fallback
    only for malformed messages that have no frame id.
    """
    configured = str(configured_frame or '').strip()
    source = str(source_frame or '').strip()
    return configured or source or str(fallback)


def wrap_angle(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def rotate_planar_xy(x, y, angle):
    """Rotate a planar vector by ``angle`` radians."""

    cosine = math.cos(angle)
    sine = math.sin(angle)
    return cosine * x - sine * y, sine * x + cosine * y


def yaw_from_quaternion(x, y, z, w):
    sin_yaw = 2.0 * (w * z + x * y)
    cos_yaw = 1.0 - 2.0 * (y * y + z * z)
    return math.atan2(sin_yaw, cos_yaw)


def quaternion_orientation_is_set(x, y, z, w, minimum_norm=0.5):
    """Return whether a pose carries an intentional finite orientation.

    Point-only goals use a zero quaternion. Normal ROS orientations have norm
    one, so the two contracts remain unambiguous.
    """

    values = tuple(float(value) for value in (x, y, z, w))
    return (
        all(math.isfinite(value) for value in values)
        and math.sqrt(sum(value * value for value in values)) >= minimum_norm
    )


def transform_planar_pose(x, y, yaw, tx, ty, transform_yaw):
    """Apply a target<-source planar transform to a pose in source."""

    rotated_x, rotated_y = rotate_planar_xy(x, y, transform_yaw)
    return (
        tx + rotated_x,
        ty + rotated_y,
        wrap_angle(transform_yaw + yaw),
    )
