#!/usr/bin/env python3
"""Read-only Unitree SDK2 G1/Dex3 state relay over ZeroMQ.

This process creates DDS subscribers only.  It never creates a robot command
publisher and therefore cannot move the robot.  Run it on the G1 NX computer.
"""

from __future__ import annotations

import argparse
import json
import math
import threading
import time
from typing import Any

import zmq


SCHEMA_VERSION = "dream/g1-state/v1"
BODY_MOTOR_COUNT = 29
HAND_MOTOR_COUNT = 7


def motor_block(message: Any, count: int, sample_wall_ns: int) -> dict[str, Any]:
    motors = message.motor_state
    if len(motors) < count:
        raise ValueError(f"motor_state has {len(motors)} items, expected at least {count}")
    return {
        "positions_rad": [float(motors[index].q) for index in range(count)],
        "velocities_rad_s": [float(motors[index].dq) for index in range(count)],
        "sample_wall_ns": int(sample_wall_ns),
    }


def normalized_xyzw_from_unitree_wxyz(values: Any) -> list[float]:
    w, x, y, z = (float(item) for item in values)
    norm = math.sqrt(x * x + y * y + z * z + w * w)
    if norm <= 1.0e-9:
        return [0.0, 0.0, 0.0, 1.0]
    return [x / norm, y / norm, z / norm, w / norm]


class StateCache:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.lowstate: tuple[Any, int] | None = None
        self.left_hand: tuple[Any, int] | None = None
        self.right_hand: tuple[Any, int] | None = None
        self.sport_state: tuple[Any, int] | None = None
        self.counts = {"lowstate": 0, "left_hand": 0, "right_hand": 0, "sport_state": 0}

    def update(self, key: str, message: Any) -> None:
        with self.lock:
            setattr(self, key, (message, time.time_ns()))
            self.counts[key] += 1


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--network-interface", default="eth10", help="Interface connected to Unitree internal DDS.")
    parser.add_argument("--bind-endpoint", default="tcp://0.0.0.0:56030")
    parser.add_argument("--publish-hz", type=float, default=50.0)
    parser.add_argument("--hand-max-age-sec", type=float, default=0.5)
    parser.add_argument("--sport-root-max-age-sec", type=float, default=0.5)
    parser.add_argument("--use-sport-root", action="store_true", help="Use SportModeState position as root translation when available.")
    parser.add_argument("--fixed-root-position", type=float, nargs=3, default=(0.0, 0.0, 0.80))
    parser.add_argument("--log-every-sec", type=float, default=5.0)
    args = parser.parse_args()
    if not 0.0 < args.publish_hz <= 500.0:
        parser.error("--publish-hz must be within (0, 500]")
    return args


def main() -> int:
    args = parse_args()
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelSubscriber
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import HandState_, LowState_
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_

    ChannelFactoryInitialize(0, args.network_interface)
    cache = StateCache()
    subscribers: list[Any] = []

    def subscribe(topic: str, message_type: Any, key: str) -> None:
        subscriber = ChannelSubscriber(topic, message_type)
        subscriber.Init(lambda message, state_key=key: cache.update(state_key, message), 10)
        subscribers.append(subscriber)

    subscribe("rt/lowstate", LowState_, "lowstate")
    # Firmware variants expose either the filtered (lf) or direct hand topics.
    for topic in ("rt/dex3/left/state", "rt/lf/dex3/left/state"):
        subscribe(topic, HandState_, "left_hand")
    for topic in ("rt/dex3/right/state", "rt/lf/dex3/right/state"):
        subscribe(topic, HandState_, "right_hand")
    if args.use_sport_root:
        for topic in ("rt/sportmodestate", "rt/lf/sportmodestate"):
            subscribe(topic, SportModeState_, "sport_state")

    context = zmq.Context()
    publisher = context.socket(zmq.PUB)
    publisher.setsockopt(zmq.SNDHWM, 2)
    publisher.setsockopt(zmq.LINGER, 0)
    publisher.bind(args.bind_endpoint)
    print(
        json.dumps(
            {
                "event": "g1_read_only_state_relay_started",
                "bind_endpoint": args.bind_endpoint,
                "publish_hz": args.publish_hz,
                "network_interface": args.network_interface,
                "creates_command_publishers": False,
            }
        ),
        flush=True,
    )

    seq = 0
    sent = 0
    last_tick: int | None = None
    last_log = time.monotonic()
    last_log_sent = 0
    interval = 1.0 / args.publish_hz
    next_publish = time.monotonic()
    try:
        while True:
            now = time.monotonic()
            if now < next_publish:
                time.sleep(min(0.005, next_publish - now))
                continue
            next_publish += interval
            if next_publish < now - interval:
                next_publish = now + interval
            with cache.lock:
                low = cache.lowstate
                left = cache.left_hand
                right = cache.right_hand
                sport = cache.sport_state
                counts = dict(cache.counts)
            if low is None:
                continue
            low_message, low_wall_ns = low
            tick = int(low_message.tick)
            if tick == last_tick:
                continue
            last_tick = tick
            wall_ns = time.time_ns()
            imu_xyzw = normalized_xyzw_from_unitree_wxyz(low_message.imu_state.quaternion)

            def fresh_hand(sample: tuple[Any, int] | None) -> dict[str, Any] | None:
                if sample is None or wall_ns - sample[1] > int(args.hand_max_age_sec * 1.0e9):
                    return None
                return motor_block(sample[0], HAND_MOTOR_COUNT, sample[1])

            root_pose: dict[str, Any]
            if (
                args.use_sport_root
                and sport is not None
                and wall_ns - sport[1] <= int(args.sport_root_max_age_sec * 1.0e9)
            ):
                root_pose = {
                    "frame_id": "sport_odom",
                    "position_m": [float(item) for item in sport[0].position],
                    "quaternion_xyzw": normalized_xyzw_from_unitree_wxyz(sport[0].imu_state.quaternion),
                    "source": "sport_mode_state",
                    "stamp_ns": sport[1],
                }
            else:
                root_pose = {
                    "frame_id": "fixed_translation_imu_orientation",
                    "position_m": [float(item) for item in args.fixed_root_position],
                    "quaternion_xyzw": imu_xyzw,
                    "source": "imu_fixed_translation",
                    "stamp_ns": low_wall_ns,
                }
            payload = {
                "schema_version": SCHEMA_VERSION,
                "message_type": "G1_STATE",
                "seq": seq,
                "source_wall_ns": low_wall_ns,
                "sent_wall_ns": wall_ns,
                "body": motor_block(low_message, BODY_MOTOR_COUNT, low_wall_ns),
                "left_hand": fresh_hand(left),
                "right_hand": fresh_hand(right),
                "root_pose": root_pose,
                "imu_quaternion_xyzw": imu_xyzw,
                "source": "unitree_sdk2py_read_only",
                "lowstate_tick": tick,
            }
            publisher.send_json(payload)
            seq += 1
            sent += 1
            if time.monotonic() - last_log >= args.log_every_sec:
                elapsed = time.monotonic() - last_log
                print(
                    json.dumps(
                        {
                            "event": "g1_read_only_state_relay_status",
                            "sent": sent,
                            "recent_publish_hz": (sent - last_log_sent) / max(elapsed, 1.0e-9),
                            "dds_callback_counts": counts,
                            "left_hand_available": payload["left_hand"] is not None,
                            "right_hand_available": payload["right_hand"] is not None,
                            "root_source": root_pose["source"],
                        }
                    ),
                    flush=True,
                )
                last_log = time.monotonic()
                last_log_sent = sent
    except KeyboardInterrupt:
        return 0
    finally:
        publisher.close(linger=0)
        context.term()


if __name__ == "__main__":
    raise SystemExit(main())
