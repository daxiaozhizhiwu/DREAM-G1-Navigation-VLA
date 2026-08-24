"""Reproducible adapters for paper baselines and controlled ablations."""

from .active import FrontierCandidate, rank_frontiers
from .evaluation import evaluate_prediction
from .memory import run_memory_baseline, run_memory_baseline_timeline
from .protocol import EpisodeProtocol, prepare_episode_protocol
from .registry import BASELINES, BaselineSpec

__all__ = [
    "BASELINES",
    "BaselineSpec",
    "EpisodeProtocol",
    "FrontierCandidate",
    "evaluate_prediction",
    "prepare_episode_protocol",
    "rank_frontiers",
    "run_memory_baseline",
    "run_memory_baseline_timeline",
]
