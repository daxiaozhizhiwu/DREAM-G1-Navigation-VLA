from __future__ import annotations

from copy import deepcopy
from pathlib import Path
from typing import Any

import yaml


def merge_config(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    result = deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = merge_config(result[key], value)
        else:
            result[key] = deepcopy(value)
    return result


def load_experiment_config(
    path: str | Path,
    *,
    _stack: tuple[Path, ...] = (),
) -> dict[str, Any]:
    source = Path(path).expanduser().resolve()
    if source in _stack:
        chain = " -> ".join(str(item) for item in (*_stack, source))
        raise ValueError(f"cyclic simulation config inheritance: {chain}")
    payload = yaml.safe_load(source.read_text(encoding="utf-8")) or {}
    if not isinstance(payload, dict):
        raise ValueError(f"configuration root must be a mapping: {source}")
    parents = payload.pop("extends", [])
    if isinstance(parents, (str, Path)):
        parents = [parents]
    if not isinstance(parents, list):
        raise ValueError(f"extends must be a path or path list: {source}")
    merged: dict[str, Any] = {}
    for parent_value in parents:
        parent = Path(str(parent_value)).expanduser()
        if not parent.is_absolute():
            parent = source.parent / parent
        merged = merge_config(
            merged,
            load_experiment_config(parent, _stack=(*_stack, source)),
        )
    return merge_config(merged, payload)

