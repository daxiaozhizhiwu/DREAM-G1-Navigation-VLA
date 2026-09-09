"""Regression: fresh delivery of old sensor samples must never renew motion."""
import importlib.util
import json
import sys
import threading
from pathlib import Path
from types import SimpleNamespace as NS

import pytest
from nav_msgs.msg import Odometry
from sensor_msgs.msg import LaserScan
from std_msgs.msg import String

ROOT = Path(__file__).resolve().parents[1]
HAND = ROOT.parent / 'navigation_handoff_packages/G1建图导航交接包_20260813'
HYB = ROOT.parent / 'navigation_handoff_packages/g1_hybrid_localization_handoff_20260814/src/g1_hybrid_localization'
sys.path[:0] = [str(ROOT/"tools"), str(HAND/'runtime/g1pilot_ros'), str(HAND/'supplements/external_navigation_interface_from_194_20260813'), str(HYB)]
from g1_external_navigation.gateway import MapLocalizationGateway
from g1pilot.navigation.nav2point import Nav2Point
from g1_hybrid_localization.hybrid_localizer import Hybrid2DLocalizer


def timing(age=.1, stamp=100.):
    return {'contract': 'g1/source-timing/v2', 'ok': True, 'source_wall_time': stamp, 'odom_source_age_sec': age, 'cloud_source_age_sec': age, 'probe_sent_monotonic': 10., 'validated_monotonic': 10., 'valid_until_monotonic': 10.5-age}


def test_nx_relay_rejects_45_second_backlog_even_when_callback_just_arrived():
    source = (HAND/'runtime/g1pilot_ros/scripts/run_nx_perception.sh').read_text()
    code = source.split('class OdomRelay(Node):', 1)[1].split('\n\nrclpy.init()', 1)[0]
    scope = {'Node': object}
    exec('class OdomRelay(Node):'+code, scope)
    relay = object.__new__(scope['OdomRelay'])
    published = []
    relay.publisher = NS(publish=published.append)
    relay.source_stamps = {}
    relay.get_clock = lambda: NS(now=lambda: NS(nanoseconds=100_000_000_000))
    msg = Odometry();msg.header.stamp.sec = 55
    relay.on_odom(msg)
    assert published == []
    msg.header.stamp.sec = 99;msg.header.stamp.nanosec = 900_000_000
    relay.on_odom(msg)
    assert published == [msg]
    msg.header.stamp.sec = 101
    relay.on_odom(msg)
    assert len(published) == 1


@pytest.mark.parametrize('age,elapsed,ok', [(45.,.01,False),(.1,.1,True),(.4,.2,False),(float('nan'),0.,False),(-.2,0.,False),(.01,.6,False)])
def test_gateway_source_gate_uses_acquisition_age_and_report_expiry(age,elapsed,ok):
    g = object.__new__(MapLocalizationGateway)
    g.require_source_freshness = True;g.source_status=timing(age);g.source_status_received=10.
    assert g._source_freshness_valid(10.+elapsed)[0] is ok


def test_duplicate_source_report_does_not_renew_watchdog(monkeypatch):
    g=object.__new__(MapLocalizationGateway)
    g.source_status_stamp=100.;g.source_status_received=5.;g.source_status=timing()
    g._on_source_status(String(data=json.dumps(timing(stamp=100.))))
    assert g.source_status_received==5.
    g._on_source_status(String(data=json.dumps(timing(stamp=99.))))
    assert g.source_status_received==5.


def test_gateway_source_failure_bypasses_confidence_debounce():
    g=object.__new__(MapLocalizationGateway)
    g.require_source_freshness=True;g.source_status=timing(45.);g.source_status_received=10.
    valid,reason=g._localization_inputs_valid(10.01)
    assert not valid and reason.startswith('NX source timing')
    assert not reason.startswith('localization confidence ')


def test_localizer_stale_source_suppresses_pose_even_with_recent_match():
    n=object.__new__(Hybrid2DLocalizer)
    n._odom_lock=threading.RLock()
    n.map_to_odom=(0.,0.,0.);n.local_odom=(1.,2.,0.)
    n._p=lambda key: True
    n.source_status=timing(45.);n.source_status_received=1.
    n.pose_pub=NS(publish=lambda m: pytest.fail('stale pose published'))
    n._publish_pose_if_valid(NS(sec=10,nanosec=0))


def test_gateway_republish_of_same_stamp_does_not_refresh_navigator():
    n=object.__new__(Nav2Point)
    n.last_odom_source_stamp=100_000_000_000;n.last_odom_time=1.
    msg=Odometry();msg.header.stamp.sec=100
    n.cb_odom(msg)
    assert n.last_odom_time==1.
    msg.header.stamp.sec=99;n.cb_odom(msg)
    assert n.last_odom_time==1.


def test_repeated_scan_does_not_refresh_obstacle_watchdog():
    n=object.__new__(Nav2Point)
    n.last_scan_source_stamp=100_000_000_000;n.last_scan_time=1.
    msg=LaserScan();msg.header.stamp.sec=100
    n.cb_scan(msg)
    assert n.last_scan_time==1.


def test_token_adapter_repeated_pose_cannot_extend_deadline(monkeypatch):
    sys.path.insert(0, str(HAND/'runtime'))
    from gear_sonic.scripts.sonic_token_navigation_controller import RosNavigationInput
    monkeypatch.delenv('G1_SOURCE_TIMING_REQUIRED',raising=False)
    adapter=RosNavigationInput(cmd_vel_topic='unused',odom_topic='unused',
        emergency_stop_topic='unused',turn_error_topic='unused',command_timeout_s=.35,
        odom_timeout_s=.5,require_odom=True,forward_mode='normal',
        slow_turn_threshold_deg=30.,turn_speed_hysteresis_deg=5.)
    msg=Odometry();msg.header.stamp.sec=100
    adapter._on_odom(msg)
    original=adapter._last_odom
    adapter._on_odom(msg)
    assert adapter._last_odom==original
    msg.header.stamp.sec=99;adapter._on_odom(msg)
    assert adapter._last_odom==original
    adapter._emergency_stop=False;adapter._last_command=original+1.
    assert adapter.intent(now=original+1.)[1]=='odometry-stale'


def test_token_adapter_expires_source_even_if_callbacks_are_current():
    sys.path.insert(0, str(HAND/'runtime'))
    from gear_sonic.scripts.sonic_token_navigation_controller import RosNavigationInput
    from g1_source_timing import sample_is_fresh
    adapter=object.__new__(RosNavigationInput)
    adapter._lock=threading.Lock();adapter.require_source_timing=True
    adapter._source_sample_check=sample_is_fresh
    adapter._source_timing=timing(stamp=100.);adapter._last_odom_stamp=99_900_000_000
    assert adapter._source_pose_fresh(10.1)
    assert not adapter._source_pose_fresh(10.6)


def test_scan_interpolation_respects_yaw_wrap_and_detects_missing_span():
    spec=importlib.util.spec_from_file_location('scan_test',ROOT/'tools/g1_world_cloud_scan_bridge.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    from collections import deque
    import math
    node=object.__new__(module.WorldCloudScanBridge)
    node.odom_history=deque([(10.,(0.,0.,math.radians(179.))), (10.2,(2.,0.,math.radians(-179.)))])
    pose,skew=node.nearest_odom(10.1)
    assert pose[0]==pytest.approx(1.)
    assert abs(pose[2])==pytest.approx(math.pi)
    assert skew==pytest.approx(.1)
    node.odom_history=deque([(10.,(0.,0.,0.)),(12.,(2.,0.,0.))])
    _,skew=node.nearest_odom(10.01)
    assert skew>1.9


def test_localizer_interpolation_rejects_large_support_gap():
    from g1_hybrid_localization.scan_matcher import interpolate_stamped_pose
    history=[(10.,(0.,0.,0.)),(12.,(2.,0.,0.))]
    assert interpolate_stamped_pose(history,10.01)[1]>1.9
    assert interpolate_stamped_pose(history,10.)[1]==0.


def test_localizer_search_uses_frozen_odom_reference(monkeypatch):
    import numpy as np
    import rclpy
    from g1_hybrid_localization.scan_matcher import MatchResult
    monkeypatch.setenv('ROS_DOMAIN_ID','227');monkeypatch.setenv('ROS_LOCALHOST_ONLY','1')
    rclpy.init()
    node=Hybrid2DLocalizer()
    try:
        node.local_odom=(1.,0.,0.);node.map_to_odom=(0.,0.,0.)
        node.publish_matching_cloud_in_map=False
        node._publish_pose_if_valid=lambda stamp: None
        def search(*args,**kwargs):
            node.local_odom=(100.,0.,0.)
            return MatchResult((1.,0.,0.),.9,.9,.9,objective_margin=.2)
        node.matcher=NS(search=search)
        node._process_points(np.zeros((50,2)),NS(sec=100,nanosec=0),reference_odom=(1.,0.,0.))
        assert node.map_to_odom==pytest.approx((0.,0.,0.))
        assert node.local_odom==(100.,0.,0.)
    finally:
        node.destroy_node();rclpy.shutdown()


def test_pose_jump_invalidates_review_once_and_requires_new_approval():
    spec=importlib.util.spec_from_file_location('web_jump_test',ROOT/'tools/g1_hybrid_localization_web_view.py')
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    view=object.__new__(module.LocalizationView)
    view.lock=threading.RLock();view.last_pose_jump_event=0.
    calls=[];view.lock_navigation=lambda: calls.append('lock')
    view.on_gateway_status(String(data=json.dumps({'pose_jump_wall_time':100.})))
    assert calls==['lock']
    assert view.navigation_task_state=='localization_jump_review_required'
    view.on_gateway_status(String(data=json.dumps({'pose_jump_wall_time':100.})))
    assert calls==['lock']
    view.on_gateway_status(String(data=json.dumps({'pose_jump_wall_time':101.})))
    assert calls==['lock','lock']
