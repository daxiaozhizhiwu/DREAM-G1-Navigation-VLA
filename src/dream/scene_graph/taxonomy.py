"""Shared loaders for the scene-graph taxonomy schema."""

from __future__ import annotations

from pathlib import Path

import yaml

from .instance_extractor import canonical_class_name


SUPPORT_SELF_ALIASES: dict[str, set[str]] = {
    "bed": {"bed frame", "bedframe", "bedstead"},
    "nightstand": {
        "bedside cabinet",
        "bedside table",
        "night stand",
    },
    "shelf": {
        "book shelf",
        "bookcase",
        "bookshelf",
        "shelving",
        "shelving unit",
    },
    "fridge": {"refrigerator"},
    "refrigerator": {"fridge"},
}

# These head nouns safely distinguish a fixture description (``wooden shelf``)
# from an object located on it (``shelf bracket`` or ``desk lamp``).
SUPPORT_SELF_HEAD_NOUNS: dict[str, set[str]] = {
    "bed": {"bed", "bedframe", "bedstead"},
    "cabinet": {"cabinet"},
    "chair": {"chair"},
    "counter": {"counter"},
    "countertop": {"countertop"},
    "desk": {"desk"},
    "fridge": {"fridge", "refrigerator"},
    "nightstand": {"nightstand"},
    "refrigerator": {"fridge", "refrigerator"},
    "shelf": {"shelf", "shelves", "shelving"},
    "sofa": {"couch", "sofa"},
    "table": {"table"},
}


def is_support_self_alias(
    label: str,
    parent_class: str,
    class_aliases: dict[str, str] | None = None,
) -> bool:
    """Return whether a fine label is merely another name for its parent.

    The comparison is intentionally head-noun based instead of substring
    based: ``wooden shelf`` is the shelf itself, while ``shelf bracket`` and
    ``bed sheet`` remain legitimate child objects.
    """

    child = canonical_class_name(label).replace("-", " ")
    parent = canonical_class_name(parent_class).replace("-", " ")
    aliases = class_aliases or {}
    child = canonical_class_name(aliases.get(child, child)).replace("-", " ")
    parent = canonical_class_name(aliases.get(parent, parent)).replace("-", " ")
    if not child or not parent:
        return False
    explicit_aliases = SUPPORT_SELF_ALIASES.get(parent, set())
    if child == parent or any(
        child == alias or child.endswith(f" {alias}")
        for alias in explicit_aliases
    ):
        return True
    head = child.split()[-1]
    return head in SUPPORT_SELF_HEAD_NOUNS.get(parent, set())


def load_taxonomy_aliases(path: str | Path | None) -> dict[str, str]:
    """Map taxonomy prompts and aliases to each entry's primary detector prompt.

    Both online fine-grained recognition and final simulator evaluation use this
    mapping so that an OmniGibson source label and a paper taxonomy label are
    compared in the same canonical vocabulary.
    """

    if not path:
        return {}
    taxonomy_path = Path(path).expanduser().resolve()
    payload = yaml.safe_load(taxonomy_path.read_text(encoding="utf-8")) or {}
    aliases: dict[str, str] = {}
    entries = list(payload.get("scene_anchors") or []) + list(
        payload.get("fine_grained_objects") or []
    )
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        prompts = [
            canonical_class_name(str(value))
            for value in entry.get("detector_prompts") or []
            if str(value).strip()
        ]
        if not prompts:
            continue
        for prompt in prompts:
            aliases[prompt] = prompt
        for raw_alias in entry.get("aliases") or []:
            alias = canonical_class_name(str(raw_alias))
            if not alias:
                continue
            alias_tokens = set(alias.split())
            target = max(prompts, key=lambda prompt: len(alias_tokens & set(prompt.split())))
            aliases[alias] = target
    # Explicit schema-level aliases are applied last so the protocol can merge
    # labels that are valid detector prompts in different task-role entries.
    # For example, "plastic bottle" describes material / disposal state while
    # "drink bottle" is the geometry-level detection category.  This keeps the
    # node metric semantic rather than making packaging state a separate class.
    for raw_alias, raw_target in (payload.get("class_aliases") or {}).items():
        alias = canonical_class_name(str(raw_alias))
        target = canonical_class_name(str(raw_target))
        if alias and target:
            aliases[alias] = target
    # Resolve explicit alias chains once at load time. This keeps every caller
    # on the same terminal geometry label (for example, ``used drink bottle``
    # -> ``plastic bottle`` -> ``drink bottle``) without requiring recursive
    # normalization in each evaluator and online consumer.
    for alias, initial_target in list(aliases.items()):
        target = initial_target
        visited = {alias}
        while target in aliases and target not in visited:
            visited.add(target)
            next_target = aliases[target]
            if next_target == target:
                break
            target = next_target
        aliases[alias] = target
    return aliases
