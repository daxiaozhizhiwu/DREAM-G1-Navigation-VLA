#!/usr/bin/env python3
"""Create an ephemeral terminal-1 copy that preserves existing NX mapping."""

from __future__ import annotations

import argparse
import shutil
import stat
import subprocess
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-script", required=True)
    parser.add_argument("--cleanup-script", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--nx-wrapper-bin", required=True)
    args = parser.parse_args()

    source = Path(args.source_script).resolve()
    cleanup = Path(args.cleanup_script).resolve()
    output = Path(args.output_dir).resolve()
    output.mkdir(parents=True, exist_ok=True)
    destination = output / "run_nx_perception.sh"
    cleanup_destination = output / "cleanup_navigation_runtime.sh"
    text = source.read_text(encoding="utf-8")
    # The exported global occupancy grid is intentionally slower than odom and
    # the local registered cloud.  In the field it is healthy at roughly
    # 0.55--0.65 Hz, so requiring eight samples in a twelve-second window can
    # reject a fresh map merely because the window straddles one publication.
    # Relax only the ephemeral reuse copy; the navigation team's source file is
    # never edited.  Freshness/max-gap remains the authoritative liveness gate.
    map_gate = '"cloud": (60, 1.05),\n            "map": (8, 2.00),'
    relaxed_map_gate = '"cloud": (60, 1.05),\n            "map": (6, 2.50),'
    map_gate_count = text.count(map_gate)
    if map_gate_count != 1:
        raise SystemExit(
            "refusing to patch an unknown terminal-1 source: expected exactly "
            f"one navigation-mode map liveness gate, found {map_gate_count}"
        )
    text = text.replace(map_gate, relaxed_map_gate, 1)
    ssh_offset = text.index("ssh -tt")
    needle = "\nset -Eeo pipefail\n"
    insertion = text.index(needle, ssh_offset)
    replacement = (
        "\nexport PATH=" + args.nx_wrapper_bin + ":$PATH"
        "\nexport DREAM_REUSE_EXISTING_NX_MAPPING=1"
        "\nset -Eeo pipefail\n"
    )
    text = text[:insertion] + replacement + text[insertion + len(needle) :]
    destination.write_text(text, encoding="utf-8")
    shutil.copy2(cleanup, cleanup_destination)
    destination.chmod(destination.stat().st_mode | stat.S_IXUSR)
    cleanup_destination.chmod(cleanup_destination.stat().st_mode | stat.S_IXUSR)
    for item in (destination, cleanup_destination):
        result = subprocess.run(
            ["bash", "-n", str(item)], text=True, capture_output=True, check=False
        )
        if result.returncode:
            raise SystemExit(result.stderr)
    print(destination)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
