#!/usr/bin/env python3
"""Clone and pin official baseline sources outside the DREAM repository."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.paper_baselines.registry import BASELINES  # noqa: E402


def run(command: list[str], cwd: Path | None = None) -> str:
    result = subprocess.run(command, cwd=cwd, check=True, text=True, capture_output=True)
    return result.stdout.strip()


def checkout(name: str, destination: Path) -> dict[str, str]:
    spec = BASELINES[name]
    assert spec.official_url and spec.pinned_commit
    if not (destination / ".git").is_dir():
        destination.parent.mkdir(parents=True, exist_ok=True)
        run(["git", "clone", "--filter=blob:none", spec.official_url, str(destination)])
    try:
        run(["git", "cat-file", "-e", f"{spec.pinned_commit}^{{commit}}"], destination)
    except subprocess.CalledProcessError:
        run(["git", "fetch", "origin", spec.pinned_commit], destination)
    run(["git", "checkout", "--detach", spec.pinned_commit], destination)
    actual = run(["git", "rev-parse", "HEAD"], destination)
    if actual != spec.pinned_commit:
        raise RuntimeError(f"commit mismatch for {name}: {actual}")
    return {"name": name, "url": spec.official_url, "commit": actual, "path": str(destination)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.home() / "pbd_ag_official_baselines")
    parser.add_argument("--methods", default="dynamem,conceptgraphs,vlfm")
    args = parser.parse_args()
    names = [item.strip() for item in args.methods.split(",") if item.strip()]
    aliases = {"dynamem": "stretch_ai", "conceptgraphs": "concept-graphs", "vlfm": "vlfm"}
    records = [checkout(name, args.root.expanduser().resolve() / aliases[name]) for name in names]
    manifest = args.root.expanduser().resolve() / "official_baselines_manifest.json"
    manifest.write_text(json.dumps({"sources": records}, indent=2) + "\n", encoding="utf-8")
    print(manifest)


if __name__ == "__main__":
    main()
