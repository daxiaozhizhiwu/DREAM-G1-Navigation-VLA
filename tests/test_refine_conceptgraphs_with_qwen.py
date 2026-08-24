from __future__ import annotations

import importlib.util
from pathlib import Path


MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "tools"
    / "refine_conceptgraphs_with_qwen.py"
)
SPEC = importlib.util.spec_from_file_location("refine_conceptgraphs_with_qwen", MODULE_PATH)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def test_open_tag_mapping_uses_current_vocabulary() -> None:
    allowed = {
        "cabinet",
        "fridge",
        "shelf",
        "table",
        "coffee cup",
        "notebook",
        "tissue box",
        "pen",
        "other",
    }
    assert MODULE.open_tag_to_label("upper kitchen cabinet", allowed) == "cabinet"
    assert MODULE.open_tag_to_label("refrigerator", allowed) == "fridge"
    assert MODULE.open_tag_to_label("wooden dining table", allowed) == "table"
    assert MODULE.open_tag_to_label("ceramic mug", allowed) == "coffee cup"
    assert MODULE.open_tag_to_label("box of facial tissues", allowed) == "tissue box"


def test_open_tag_mapping_cannot_emit_class_outside_vocabulary() -> None:
    allowed = {"shelf", "other"}
    assert MODULE.open_tag_to_label("kitchen cabinet", allowed) == "other"
    assert MODULE.open_tag_to_label("bookcase", allowed) == "shelf"
