#!/usr/bin/env python3
"""Record immutable source, environment, and model-asset evidence for a baseline."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def command(*values: str) -> str:
    result = subprocess.run(values, check=True, text=True, capture_output=True)
    return result.stdout.strip()


def parse_asset(value: str) -> tuple[str, Path]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("asset must use NAME=/absolute/path")
    name, raw_path = value.split("=", 1)
    path = Path(raw_path).expanduser().resolve()
    if not name.strip() or not path.is_file():
        raise argparse.ArgumentTypeError(f"invalid asset: {value}")
    return name.strip(), path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--conda-env", required=True)
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--asset", action="append", default=[], type=parse_asset)
    parser.add_argument("--compatibility-note", action="append", default=[])
    args = parser.parse_args()

    source = args.source_dir.expanduser().resolve()
    if not (source / ".git").exists():
        raise ValueError(f"not a git checkout: {source}")
    packages = json.loads(command("conda", "list", "-n", args.conda_env, "--json"))
    assets = []
    for name, path in args.asset:
        assets.append(
            {
                "name": name,
                "path": str(path),
                "size_bytes": path.stat().st_size,
                "sha256": sha256(path),
            }
        )
    probe_code = (
        "import json,platform; result={'python':platform.python_version()}; "
        "\ntry:\n import torch; result.update(torch=torch.__version__, cuda_runtime=torch.version.cuda, "
        "cuda_available=torch.cuda.is_available(), gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)"
        "\nexcept Exception as exc:\n result['torch_probe_error']=repr(exc)"
        "\nprint(json.dumps(result))"
    )
    runtime = json.loads(command("conda", "run", "-n", args.conda_env, "python", "-c", probe_code))
    payload = {
        "schema_version": "pbd-ag/official-baseline-assets/v1",
        "baseline": args.name,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
        "source": {
            "path": str(source),
            "commit": command("git", "-C", str(source), "rev-parse", "HEAD"),
            "remote": command("git", "-C", str(source), "remote", "get-url", "origin"),
            "dirty": bool(command("git", "-C", str(source), "status", "--porcelain")),
        },
        "environment": {
            "name": args.conda_env,
            "runtime": runtime,
            "packages": packages,
        },
        "assets": assets,
        "compatibility_notes": args.compatibility_note,
    }
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, output)
    print(output)


if __name__ == "__main__":
    main()
