#!/usr/bin/env python3
"""Verify the reviewed latency runtime; never update hashes at startup."""
import hashlib
import json
from pathlib import Path


def main():
    root=Path(__file__).resolve().parents[1]
    workspace=root.parent
    manifest=root/'configs/navigation/g1_localization_latency_runtime_manifest.json'
    payload=json.loads(manifest.read_text())
    for entry in payload['files']:
        path=(workspace/entry['path']).resolve()
        if not path.is_relative_to(workspace):
            raise SystemExit('latency manifest path escapes workspace')
        actual=hashlib.sha256(path.read_bytes()).hexdigest()
        if actual!=entry['sha256']:
            raise SystemExit('latency runtime hash mismatch: '+entry['path'])
    print('LOCALIZATION_LATENCY_RUNTIME_INTEGRITY_PASS')


if __name__=='__main__':
    main()
