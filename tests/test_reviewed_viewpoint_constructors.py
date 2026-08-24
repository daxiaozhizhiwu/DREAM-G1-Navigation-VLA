from __future__ import annotations

import json
from pathlib import Path

from dream.navigation.reviewed_viewpoints import SCHEMA_VERSION, new_document


def test_v1_constructor_returns_document(tmp_path: Path) -> None:
    bundle = tmp_path / "bundle.json"
    bundle.write_text(json.dumps({"bundle_id": "frozen-scene"}), encoding="utf-8")
    document = new_document(bundle)
    assert document["schema_version"] == SCHEMA_VERSION
    assert document["frame_id"] == "reviewed_map"
    assert document["requirements"] == {"table_1": 1, "table_2": 1}
    assert document["viewpoints"] == {"table_1": [], "table_2": []}
