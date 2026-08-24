from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class BaselineSpec:
    name: str
    family: str
    official_url: str | None
    pinned_commit: str | None
    paper_grade_modes: tuple[str, ...]
    description: str

    def to_dict(self) -> dict[str, object]:
        payload = asdict(self)
        payload["paper_grade_modes"] = list(self.paper_grade_modes)
        return payload


BASELINES: dict[str, BaselineSpec] = {
    "dynamem": BaselineSpec(
        name="dynamem",
        family="dynamic_memory",
        official_url="https://github.com/hello-robot/stretch_ai.git",
        pinned_commit="6272b28e3ff7be482af3b427a4551d1772ebf7d7",
        paper_grade_modes=("official", "adapted_core"),
        description="Visibility-aware clear-and-add dynamic semantic memory.",
    ),
    "conceptgraphs": BaselineSpec(
        name="conceptgraphs",
        family="static_scene_graph",
        official_url="https://github.com/concept-graphs/concept-graphs.git",
        pinned_commit="93277a02bd89171f8121e84203121cf7af9ebb5d",
        paper_grade_modes=("official", "adapted_core"),
        description="Open-vocabulary multi-view object association and 3D scene graph.",
    ),
    "vlfm": BaselineSpec(
        name="vlfm",
        family="active_exploration",
        official_url="https://github.com/rai-opensource/vlfm.git",
        pinned_commit="584ed56008754fde7997d904983607def8328322",
        paper_grade_modes=("official", "vlfm_style"),
        description="Language-value frontier exploration under a shared occupancy map.",
    ),
    "static_only": BaselineSpec(
        "static_only", "ablation", None, None, ("native",), "Frozen first non-empty map.",
    ),
    "online_remap": BaselineSpec(
        "online_remap", "ablation", None, None, ("native",), "Rebuild from the latest observation batch.",
    ),
    "append_only": BaselineSpec(
        "append_only", "ablation", None, None, ("native",), "Associate and add evidence without deletion.",
    ),
    "last_observation": BaselineSpec(
        "last_observation", "ablation", None, None, ("native",), "Latest observation overwrites track state.",
    ),
    "no_calibration": BaselineSpec(
        "no_calibration", "ablation", None, None, ("native",), "Persistent memory with uncalibrated confidence averaging.",
    ),
    "no_persistent_id": BaselineSpec(
        "no_persistent_id",
        "ablation",
        None,
        None,
        ("native",),
        "Dynamic geometry and state updates with identity reassigned at every observation batch.",
    ),
    "pbd_ag": BaselineSpec(
        "pbd_ag", "proposed", None, None, ("native",), "DREAM/PBD-AG episode output.",
    ),
}


def registry_payload() -> dict[str, dict[str, object]]:
    return {name: spec.to_dict() for name, spec in BASELINES.items()}
