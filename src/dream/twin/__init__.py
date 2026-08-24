"""Object-level digital-shadow contracts and offline replay helpers.

The package deliberately keeps perception authoritative.  Isaac/OmniGibson
adapters consume validated states; they do not infer or overwrite them.
"""

from .schemas import (
    OBJECT_TWIN_SCHEMA_VERSION,
    ObjectStateSequenceGate,
    ObjectTwinState,
    TrackingState,
    TwinEvent,
    TwinEventType,
)
from .scene_snapshot import (
    ProxyGeometry,
    SceneTwinObject,
    SceneTwinSnapshot,
    scene_graph_to_snapshot,
)

__all__ = [
    "OBJECT_TWIN_SCHEMA_VERSION",
    "ObjectStateSequenceGate",
    "ObjectTwinState",
    "TrackingState",
    "TwinEvent",
    "TwinEventType",
    "ProxyGeometry",
    "SceneTwinObject",
    "SceneTwinSnapshot",
    "scene_graph_to_snapshot",
]
