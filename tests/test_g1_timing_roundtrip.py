import importlib.util
import json
import math
from pathlib import Path
import sys

import pytest
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
from g1_source_timing import TimingExchange, status_is_fresh, sample_is_fresh
from g1_lio_latest_input import LatestLioInput


def response(request, *, age=.1, source_clock=1_000_000.):
    return dict(request, ok=True, source_wall_time=source_clock,
                odom_source_age_sec=age, cloud_source_age_sec=age)


def test_clock_offset_does_not_affect_conservative_age_bound():
    for source_clock in (100., 1_000_000., 1_788_930_000.):
        e=TimingExchange();q=e.request(10.)
        assert e.receive(response(q,source_clock=source_clock),10.1)
        s=e.snapshot(10.1)
        assert status_is_fresh(s,10.1)
        assert sample_is_fresh(s,source_clock-.1,10.1)
        assert not sample_is_fresh(s,source_clock-45.,10.1)
        assert not sample_is_fresh(s,source_clock-.1,10.51)


def test_entire_network_pipeline_delayed_cannot_look_fresh():
    e=TimingExchange();q=e.request(10.)
    assert not e.receive(response(q),55.)
    assert not e.snapshot(55.)['ok']


def test_old_nonce_cannot_refresh_current_deadline():
    e=TimingExchange();q=e.request(10.)
    assert e.receive(response(q),10.1)
    deadline=e.status['valid_until_monotonic']
    assert not e.receive(response(q),10.2)
    assert e.status['valid_until_monotonic']==deadline


def test_out_of_order_replies_never_roll_clock_back():
    e=TimingExchange();q1=e.request(10.);q2=e.request(10.1)
    assert e.receive(response(q2,source_clock=101.),10.2)
    assert not e.receive(response(q1,source_clock=100.),10.21)
    assert e.status['source_wall_time']==101.


@pytest.mark.parametrize('age',[45.,math.nan,math.inf,-2.,None,'0.1',True])
def test_invalid_report_fails_closed_and_remains_json_serializable(age):
    e=TimingExchange();q=e.request(10.)
    assert e.receive(response(q,age=age),10.1)
    assert not e.snapshot(10.1)['ok']
    json.dumps(e.status,allow_nan=False)


def test_stalled_consumer_cannot_rejuvenate_validated_report():
    e=TimingExchange();q=e.request(10.);e.receive(response(q),10.1)
    assert not status_is_fresh(e.status,10.6)
    assert not status_is_fresh(e.status,9.)


def test_lio_feeder_keeps_only_latest_and_preserves_message():
    f=LatestLioInput();a=object();b=object()
    assert f.offer(100.,a,100.1);assert f.offer(100.1,b,100.2)
    assert f.take(100.2,10.) is b
    assert f.dropped==1
    f.acknowledge(100.2,100.21)
    c=object();f.offer(100.3,c,100.4)
    assert f.take(100.4,10.2) is c
    f.offer(100.4,object(),100.5)
    assert f.take(100.5,10.3) is None
    assert f.take(101.0,10.8) is None
    assert f.fault


def test_old_input_or_stalled_publication_never_enters_lio():
    f=LatestLioInput()
    assert not f.offer(50.,object(),100.)
    assert f.offer(100.,object(),100.1)
    assert f.take(101.,10.) is None
    assert f.sent==0


def test_lio_bootstrap_is_bounded_then_latches_timeout():
    f=LatestLioInput(bootstrap_frames=3)
    for i in range(8):
        now=100.+i
        f.offer(now-.1,object(),now)
        f.take(now,10.+i)
    assert f.sent==3
    assert f.fault


def test_lio_old_output_cannot_acknowledge_current_frame():
    f=LatestLioInput();f.initialized=True
    f.offer(100.,object(),100.1);f.take(100.1,10.)
    f.acknowledge(99.,100.2)
    assert f.inflight is not None


def test_fresh_report_about_another_frame_does_not_validate_old_pose():
    e=TimingExchange();q=e.request(10.);e.receive(response(q,source_clock=100.),10.05)
    assert status_is_fresh(e.status,10.1)
    assert not sample_is_fresh(e.status,99.,10.1)
    assert not sample_is_fresh(e.status,101.,10.1)


def test_monitor_restart_rejects_reply_for_previous_process():
    old=TimingExchange();q=old.request(10.)
    new=TimingExchange();new.request(10.1)
    assert not new.receive(response(q),10.15)
    assert not new.snapshot(10.15)['ok']


def test_source_clock_reset_can_recover_only_via_new_roundtrip():
    e=TimingExchange();q=e.request(10.);e.receive(response(q,source_clock=10000.),10.02)
    q=e.request(11.);e.receive(response(q,source_clock=100.),11.02)
    assert sample_is_fresh(e.status,99.9,11.03)
    assert not sample_is_fresh(e.status,9999.9,11.03)


def test_timing_trace_is_bounded_and_keeps_previous_file(tmp_path):
    from g1_source_timing import TimingTrace
    log=TimingTrace(tmp_path,max_bytes=100)
    for i in range(20):log.append({'sequence': i, 'state': 'stale'})
    files=list(tmp_path.iterdir())
    assert len(files)==2
    assert all(p.stat().st_size <= 100 for p in files)
    assert json.loads(log.path.read_text().splitlines()[-1])['sequence']==19
