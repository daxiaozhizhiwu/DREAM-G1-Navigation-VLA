#!/usr/bin/env python3
"""Inject labelled packet-loss/occlusion/delay into ObjectTwinState diagnostics."""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
import signal
import sys
import time
from pathlib import Path
from typing import Any

import zmq


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.resilience import ObjectStreamFaultConfig  # noqa: E402
from dream.twin.schemas import ObjectTwinState  # noqa: E402


def object_id_from_payload(payload: dict[str, Any]) -> str:
    value = payload.get("state") if isinstance(payload.get("state"), dict) else payload
    return ObjectTwinState.from_dict(value).object_id


def source_sequence_from_payload(payload: dict[str, Any]) -> int:
    value = payload.get("state") if isinstance(payload.get("state"), dict) else payload
    state = ObjectTwinState.from_dict(value)
    return int(payload.get("source_frame_seq", state.seq))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-endpoint", required=True)
    parser.add_argument("--output-endpoint", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--diagnostic-only", action="store_true")
    parser.add_argument("--drop-every-n", type=int, default=0)
    parser.add_argument("--blackout-start-sec", type=float, default=0.0)
    parser.add_argument("--blackout-duration-sec", type=float, default=0.0)
    parser.add_argument("--blackout-object-id", default="")
    parser.add_argument("--fixed-delay-ms", type=float, default=0.0)
    parser.add_argument("--duration-sec", type=float, default=0.0)
    parser.add_argument("--idle-timeout-sec", type=float, default=5.0)
    parser.add_argument("--maximum-messages", type=int, default=0)
    args = parser.parse_args()
    if not args.diagnostic_only:
        parser.error("fault injection requires the explicit --diagnostic-only flag")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"output directory is not empty: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = ObjectStreamFaultConfig(
        drop_every_n=args.drop_every_n,
        blackout_start_sec=args.blackout_start_sec,
        blackout_duration_sec=args.blackout_duration_sec,
        blackout_object_id=args.blackout_object_id,
        fixed_delay_ms=args.fixed_delay_ms,
    )
    if not config.faults_enabled:
        parser.error("at least one diagnostic fault must be configured")

    context = zmq.Context()
    subscriber = context.socket(zmq.SUB)
    subscriber.setsockopt(zmq.SUBSCRIBE, b"")
    subscriber.setsockopt(zmq.RCVHWM, 100)
    subscriber.setsockopt(zmq.LINGER, 0)
    subscriber.connect(args.input_endpoint)
    publisher = context.socket(zmq.PUB)
    publisher.setsockopt(zmq.SNDHWM, 100)
    publisher.setsockopt(zmq.LINGER, 0)
    publisher.bind(args.output_endpoint)

    stopped = {"value": False}

    def stop(_signum: int, _frame: Any) -> None:
        stopped["value"] = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    started = time.monotonic()
    last_data = started
    received = 0
    forwarded = 0
    rejected = 0
    decisions: Counter[str] = Counter()
    ids_in: set[str] = set()
    ids_out: set[str] = set()
    recovered_after_blackout: set[str] = set()
    blackout_ended_at = config.blackout_start_sec + config.blackout_duration_sec
    with (args.output_dir / "events.jsonl").open("x", encoding="utf-8") as stream:
        try:
            while not stopped["value"]:
                elapsed = time.monotonic() - started
                if args.duration_sec > 0.0 and elapsed >= args.duration_sec:
                    break
                if args.maximum_messages > 0 and received >= args.maximum_messages:
                    break
                if received > 0 and elapsed - (last_data - started) >= args.idle_timeout_sec:
                    break
                if subscriber.poll(100) == 0:
                    continue
                payload = subscriber.recv_json()
                received += 1
                last_data = time.monotonic()
                elapsed = last_data - started
                try:
                    object_id = object_id_from_payload(payload)
                    source_sequence = source_sequence_from_payload(payload)
                    ids_in.add(object_id)
                    decision = config.decision(
                        message_index=received,
                        elapsed_sec=elapsed,
                        object_id=object_id,
                    )
                    decisions[decision] += 1
                    if decision.startswith("FORWARD"):
                        if config.fixed_delay_ms > 0.0:
                            time.sleep(config.fixed_delay_ms * 1.0e-3)
                        publisher.send_json(payload)
                        forwarded_ns = time.time_ns()
                        ids_out.add(object_id)
                        forwarded += 1
                        if (
                            config.blackout_duration_sec > 0.0
                            and elapsed >= blackout_ended_at
                            and (
                                not config.blackout_object_id
                                or object_id == config.blackout_object_id
                            )
                        ):
                            recovered_after_blackout.add(object_id)
                    encoded = json.dumps(
                        payload, sort_keys=True, separators=(",", ":")
                    ).encode("utf-8")
                    record = {
                        "message_index": received,
                        "object_id": object_id,
                        "source_frame_seq": source_sequence,
                        "decision": decision,
                        "elapsed_sec": elapsed,
                        "forwarded_ns": (
                            forwarded_ns if decision.startswith("FORWARD") else None
                        ),
                        "payload_sha256": hashlib.sha256(encoded).hexdigest(),
                    }
                except Exception as exc:
                    rejected += 1
                    record = {
                        "message_index": received,
                        "decision": "REJECT_INVALID",
                        "error_type": type(exc).__name__,
                        "error": str(exc),
                    }
                stream.write(json.dumps(record, sort_keys=True) + "\n")
                stream.flush()
        finally:
            subscriber.close(linger=0)
            publisher.close(linger=0)
            context.term()
    dropped = decisions["DROP_BLACKOUT"] + decisions["DROP_PERIODIC"]
    recovery_required = config.blackout_duration_sec > 0.0
    transport_resumption_observed = (
        not recovery_required or bool(recovered_after_blackout)
    )
    report = {
        "schema_version": "dream/object-state-fault-injection-report/v1",
        "status": (
            "PASS"
            if received > 0
            and forwarded > 0
            and dropped > 0
            and rejected == 0
            and transport_resumption_observed
            else "FAIL"
        ),
        "diagnostic_only": True,
        "config": config.__dict__,
        "received_messages": received,
        "forwarded_messages": forwarded,
        "dropped_messages": dropped,
        "rejected_messages": rejected,
        "decisions": dict(decisions),
        "input_object_ids": sorted(ids_in),
        "output_object_ids": sorted(ids_out),
        "id_mutations": len(ids_out - ids_in),
        "recovered_after_blackout": sorted(recovered_after_blackout),
        "transport_resumption_observed": transport_resumption_observed,
        "downstream_twin_recovery_verified": False,
        "downstream_twin_recovery_status": "NOT_MEASURED",
        "downstream_twin_recovery_note": (
            "Run evaluate_object_fault_recovery.py against this events.jsonl and "
            "the OmniGibson object_states.jsonl; proxy resumption alone is not "
            "accepted as downstream recovery."
        ),
        "physical_measurement_claim": False,
    }
    (args.output_dir / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
