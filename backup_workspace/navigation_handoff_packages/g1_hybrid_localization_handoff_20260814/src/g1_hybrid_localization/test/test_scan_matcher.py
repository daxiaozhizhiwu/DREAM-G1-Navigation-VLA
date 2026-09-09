import math

import numpy as np

from g1_hybrid_localization.scan_matcher import (
    CorrelativeScanMatcher,
    DistanceFieldMap,
    SearchWindow,
    compose,
    inverse,
    interpolate_stamped_pose,
    wrap_angle,
)


def test_se2_inverse_and_composition():
    pose = (1.2, -0.7, math.radians(35.0))
    identity = compose(pose, inverse(pose))
    assert np.allclose(identity[:2], (0.0, 0.0), atol=1.0e-9)
    assert abs(wrap_angle(identity[2])) < 1.0e-9


def test_timestamped_pose_interpolation_avoids_motion_smear():
    samples = [
        (10.0, (0.0, 0.0, math.radians(170.0))),
        (10.2, (0.4, 0.2, math.radians(-170.0))),
    ]
    pose, skew = interpolate_stamped_pose(samples, 10.1)
    assert np.allclose(pose[:2], (0.2, 0.1))
    assert abs(abs(math.degrees(pose[2])) - 180.0) < 1.0e-6
    assert np.isclose(skew, 0.1)

    pose, skew = interpolate_stamped_pose(samples, 10.5)
    assert pose == samples[-1][1]
    assert np.isclose(skew, 0.3)


def test_correlative_matcher_recovers_pose_from_static_walls():
    resolution = 0.10
    width = height = 100
    cells = np.zeros((height, width), dtype=np.int16)
    # Asymmetric L shape avoids the rotational ambiguity of a square room.
    cells[20, 20:81] = 100
    cells[20:76, 80] = 100
    cells[55, 45:81] = 100
    field = DistanceFieldMap(
        cells.ravel(), width, height, resolution, (0.0, 0.0, 0.0))
    matcher = CorrelativeScanMatcher(
        field, hit_sigma=0.12, inlier_distance=0.20,
        minimum_coverage=0.8)

    expected = (5.0, 4.0, 0.0)
    world_hits = np.asarray([
        (2.0, 2.0), (3.0, 2.0), (4.0, 2.0), (5.0, 2.0),
        (6.0, 2.0), (7.0, 2.0), (8.0, 2.0), (8.0, 3.0),
        (8.0, 4.0), (8.0, 5.0), (4.5, 5.5), (5.5, 5.5),
        (6.5, 5.5), (7.5, 5.5),
    ])
    points = world_hits - np.asarray(expected[:2])
    result = matcher.search(
        points, (5.25, 3.80, math.radians(4.0)),
        SearchWindow(0.4, math.radians(8), 0.1, math.radians(2)),
        SearchWindow(0.1, math.radians(2), 0.025, math.radians(0.5)),
    )
    assert np.linalg.norm(np.asarray(result.pose[:2]) - expected[:2]) < 0.08
    assert abs(wrap_angle(result.pose[2] - expected[2])) < math.radians(1.0)
    assert result.score > 0.90


def test_tracking_prior_rejects_small_gain_far_from_prediction():
    resolution = 0.10
    cells = np.zeros((60, 60), dtype=np.int16)
    cells[20, 5:56] = 100
    field = DistanceFieldMap(
        cells.ravel(), 60, 60, resolution, (0.0, 0.0, 0.0))
    matcher = CorrelativeScanMatcher(field)
    points = np.asarray([
        (-1.0, 2.0), (0.0, 2.0), (1.0, 2.0), (2.0, 2.0)])
    prediction = (3.0, 0.10, 0.0)
    result = matcher.search(
        points, prediction,
        SearchWindow(0.4, 0.0, 0.1, math.radians(1.0)),
        SearchWindow(0.1, 0.0, 0.025, math.radians(1.0)),
        translation_prior_weight=2.0,
    )
    assert abs(result.pose[1] - prediction[1]) < 0.05


def test_free_space_score_rejects_rays_crossing_a_near_wall():
    resolution = 0.10
    cells = np.zeros((80, 80), dtype=np.int16)
    cells[:, 23] = 100
    cells[:, 40] = 100
    field = DistanceFieldMap(
        cells.ravel(), 80, 80, resolution, (0.0, 0.0, 0.0))
    matcher = CorrelativeScanMatcher(field, free_space_weight=0.75)
    points = np.asarray([
        (4.0, -1.0), (4.0, -0.5), (4.0, 0.0),
        (4.0, 0.5), (4.0, 1.0)])

    clear_score = matcher._score(points, (-1.7, 4.0, 0.0))
    crossing_score = matcher._score(points, (0.0, 4.0, 0.0))

    assert clear_score[3] < 0.05
    assert crossing_score[3] > 0.05
    assert clear_score[0] > crossing_score[0]


def test_hierarchical_initial_search_recovers_large_seed_error():
    resolution = 0.10
    cells = np.zeros((180, 220), dtype=np.int16)
    cells[35, 30:150] = 100
    cells[35:140, 150] = 100
    cells[95, 90:151] = 100
    field = DistanceFieldMap(
        cells.ravel(), 220, 180, resolution, (0.0, 0.0, 0.0))
    matcher = CorrelativeScanMatcher(
        field, hit_sigma=0.12, inlier_distance=0.20,
        minimum_coverage=0.8)

    expected = (10.0, 7.5, math.radians(24.0))
    world_hits = np.asarray([
        (3.0, 3.5), (5.0, 3.5), (7.0, 3.5), (9.0, 3.5),
        (11.0, 3.5), (13.0, 3.5), (15.0, 3.5),
        (15.0, 5.0), (15.0, 7.0), (15.0, 9.0),
        (15.0, 11.0), (15.0, 13.0),
        (9.0, 9.5), (11.0, 9.5), (13.0, 9.5),
    ])
    delta = world_hits - np.asarray(expected[:2])
    cosine = math.cos(expected[2])
    sine = math.sin(expected[2])
    points = np.column_stack((
        cosine * delta[:, 0] + sine * delta[:, 1],
        -sine * delta[:, 0] + cosine * delta[:, 1],
    ))
    prediction = (7.8, 9.1, math.radians(-16.0))
    result = matcher.search(
        points, prediction,
        SearchWindow(3.0, math.radians(60), 0.20, math.radians(4)),
        SearchWindow(0.15, math.radians(3), 0.025, math.radians(0.5)),
        translation_prior_weight=0.01,
        yaw_prior_weight=0.01,
    )
    assert np.linalg.norm(
        np.asarray(result.pose[:2]) - np.asarray(expected[:2])) < 0.12
    assert abs(wrap_angle(result.pose[2] - expected[2])) < math.radians(1.0)


def test_repeated_geometry_reports_small_distinct_hypothesis_margin():
    resolution = 0.10
    cells = np.zeros((120, 180), dtype=np.int16)
    for x0 in (30, 110):
        cells[30, x0:x0 + 31] = 100
        cells[30:61, x0 + 30] = 100
    field = DistanceFieldMap(
        cells.ravel(), 180, 120, resolution, (0.0, 0.0, 0.0))
    matcher = CorrelativeScanMatcher(field, free_space_weight=0.25)
    points = np.asarray([
        (-1.5, -1.5), (-0.5, -1.5), (0.5, -1.5), (1.5, -1.5),
        (1.5, -0.5), (1.5, 0.5), (1.5, 1.5),
    ])
    result = matcher.search(
        points, (8.5, 4.5, 0.0),
        SearchWindow(5.0, 0.0, 0.20, math.radians(2)),
        SearchWindow(0.10, 0.0, 0.025, math.radians(1)),
    )
    assert result.score > 0.8
    assert result.objective_margin < 0.025


def test_pose_validator_searches_best_admissible_repeated_structure():
    resolution = 0.10
    cells = np.zeros((120, 180), dtype=np.int16)
    for x0 in (30, 110):
        cells[30, x0:x0 + 31] = 100
        cells[30:61, x0 + 30] = 100
    field = DistanceFieldMap(
        cells.ravel(), 180, 120, resolution, (0.0, 0.0, 0.0))
    matcher = CorrelativeScanMatcher(field, free_space_weight=0.25)
    points = np.asarray([
        (-1.5, -1.5), (-0.5, -1.5), (0.5, -1.5), (1.5, -1.5),
        (1.5, -0.5), (1.5, 0.5), (1.5, 1.5),
    ])
    result = matcher.search(
        points, (8.5, 4.5, 0.0),
        SearchWindow(5.0, 0.0, 0.20, math.radians(2)),
        SearchWindow(0.10, 0.0, 0.025, math.radians(1)),
        pose_validator=lambda pose: pose[0] < 7.0,
    )
    assert abs(result.pose[0] - 4.5) < 0.15
    assert abs(result.pose[1] - 4.5) < 0.15
    assert result.score > 0.8
