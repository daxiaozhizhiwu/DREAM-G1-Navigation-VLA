#!/usr/bin/env python3
"""Time-trim and merge ROS 2 bags while preserving serialized messages.

The tool performs a k-way merge on rosbag record timestamps.  It never
deserializes or rewrites sensor payloads, so image and PointCloud2 headers are
preserved exactly.  Existing output paths are refused.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import heapq
import json
from collections import Counter
from pathlib import Path
from typing import Any

import rosbag2_py
import yaml


def storage_id(bag: Path) -> str:
    metadata = yaml.safe_load((bag / "metadata.yaml").read_text(encoding="utf-8"))
    info = metadata.get("rosbag2_bagfile_information") or {}
    value = str(info.get("storage_identifier") or "")
    if not value:
        raise ValueError(f"missing storage_identifier in {bag}/metadata.yaml")
    return value


def metadata_sha256(bag: Path) -> str:
    return hashlib.sha256((bag / "metadata.yaml").read_bytes()).hexdigest()


def open_reader(bag: Path) -> rosbag2_py.SequentialReader:
    reader = rosbag2_py.SequentialReader()
    reader.open(
        rosbag2_py.StorageOptions(uri=str(bag), storage_id=storage_id(bag)),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    return reader


def next_selected(
    reader: rosbag2_py.SequentialReader,
    *,
    start_ns: int,
    end_ns: int,
    selected_topics: set[str] | None,
) -> tuple[str, bytes, int] | None:
    while reader.has_next():
        topic, serialized, timestamp_ns = reader.read_next()
        timestamp_ns = int(timestamp_ns)
        if timestamp_ns < start_ns:
            continue
        if timestamp_ns > end_ns:
            return None
        if selected_topics is not None and topic not in selected_topics:
            continue
        return topic, serialized, timestamp_ns
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", action="append", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--storage-id", default="mcap")
    parser.add_argument("--start-ns", type=int, required=True)
    parser.add_argument("--end-ns", type=int, required=True)
    parser.add_argument("--topic", action="append", default=[])
    parser.add_argument(
        "--latched-topic",
        action="append",
        default=[],
        help=(
            "Preserve messages recorded before the trim window and inject them "
            "at the output start time (intended for /tf_static)."
        ),
    )
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    if args.start_ns > args.end_ns:
        parser.error("--start-ns must not exceed --end-ns")
    if args.output.exists():
        raise FileExistsError(f"refusing existing output: {args.output}")
    if args.report.exists():
        raise FileExistsError(f"refusing existing report: {args.report}")
    for bag in args.input:
        if not (bag / "metadata.yaml").is_file():
            raise FileNotFoundError(f"missing rosbag metadata: {bag}")

    readers = [open_reader(bag) for bag in args.input]
    selected_topics = set(args.topic) if args.topic else None
    latched_topics = set(args.latched_topic)
    if selected_topics is not None and not latched_topics.issubset(selected_topics):
        parser.error("every --latched-topic must also be selected by --topic")
    topics: dict[str, Any] = {}
    for reader in readers:
        for topic in reader.get_all_topics_and_types():
            if selected_topics is not None and topic.name not in selected_topics:
                continue
            previous = topics.get(topic.name)
            if previous is not None and previous.type != topic.type:
                raise ValueError(
                    f"topic type conflict for {topic.name}: {previous.type} vs {topic.type}"
                )
            topics[topic.name] = topic
    if not topics:
        raise ValueError("no selected topics are present in the input bags")

    writer = rosbag2_py.SequentialWriter()
    writer.open(
        rosbag2_py.StorageOptions(uri=str(args.output), storage_id=args.storage_id),
        rosbag2_py.ConverterOptions("cdr", "cdr"),
    )
    for name in sorted(topics):
        topic = topics[name]
        writer.create_topic(
            rosbag2_py.TopicMetadata(
                name=topic.name,
                type=topic.type,
                serialization_format=topic.serialization_format or "cdr",
                offered_qos_profiles=topic.offered_qos_profiles or "",
            )
        )

    topic_counts: Counter[str] = Counter()
    input_counts = [0 for _ in readers]
    latched_retimestamped = 0
    # Static transforms are normally published before the requested sensor
    # window. Preserve their exact serialized payloads but inject them at the
    # beginning of the trimmed bag so transient-local replay remains useful.
    for index, bag in enumerate(args.input):
        if not latched_topics:
            break
        latched_reader = open_reader(bag)
        while latched_reader.has_next():
            topic, serialized, timestamp_ns = latched_reader.read_next()
            if int(timestamp_ns) >= args.start_ns:
                break
            if topic not in latched_topics:
                continue
            writer.write(topic, serialized, args.start_ns)
            topic_counts[topic] += 1
            input_counts[index] += 1
            latched_retimestamped += 1

    heap: list[tuple[int, int, str, bytes]] = []
    for index, reader in enumerate(readers):
        value = next_selected(
            reader,
            start_ns=args.start_ns,
            end_ns=args.end_ns,
            selected_topics=selected_topics,
        )
        if value is not None:
            topic, serialized, timestamp_ns = value
            heapq.heappush(heap, (timestamp_ns, index, topic, serialized))

    first_ns: int | None = args.start_ns if latched_retimestamped else None
    last_ns: int | None = None
    while heap:
        timestamp_ns, index, topic, serialized = heapq.heappop(heap)
        writer.write(topic, serialized, timestamp_ns)
        topic_counts[topic] += 1
        input_counts[index] += 1
        first_ns = timestamp_ns if first_ns is None else first_ns
        last_ns = timestamp_ns
        value = next_selected(
            readers[index],
            start_ns=args.start_ns,
            end_ns=args.end_ns,
            selected_topics=selected_topics,
        )
        if value is not None:
            next_topic, next_serialized, next_timestamp_ns = value
            heapq.heappush(
                heap, (next_timestamp_ns, index, next_topic, next_serialized)
            )

    # rosbag2 writes metadata when the writer is destroyed.
    del writer
    gc.collect()
    reasons = []
    if not topic_counts:
        reasons.append("no_messages_in_requested_window")
    if any(count == 0 for count in input_counts):
        reasons.append("one_or_more_inputs_contributed_zero_messages")
    report = {
        "schema_version": "dream/rosbag-time-merge-report/v1",
        "status": "PASS" if not reasons else "FAIL",
        "failure_reasons": reasons,
        "inputs": [
            {
                "path": str(bag.resolve()),
                "storage_id": storage_id(bag),
                "metadata_sha256": metadata_sha256(bag),
                "selected_message_count": input_counts[index],
            }
            for index, bag in enumerate(args.input)
        ],
        "output": str(args.output.resolve()),
        "output_storage_id": args.storage_id,
        "requested_start_ns": args.start_ns,
        "requested_end_ns": args.end_ns,
        "actual_first_record_ns": first_ns,
        "actual_last_record_ns": last_ns,
        "actual_duration_sec": (
            None
            if first_ns is None or last_ns is None
            else (last_ns - first_ns) * 1.0e-9
        ),
        "topic_message_counts": dict(sorted(topic_counts.items())),
        "message_count": sum(topic_counts.values()),
        "serialized_payloads_preserved": True,
        "latched_messages_record_timestamp_adjusted": latched_retimestamped,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2, sort_keys=True))
    return 0 if report["status"] == "PASS" else 2


if __name__ == "__main__":
    raise SystemExit(main())
