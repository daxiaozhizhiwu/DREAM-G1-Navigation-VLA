# Frozen graph-uncertainty active-policy protocol (v3)

- Freeze date: `2026-07-28` (Asia/Shanghai)
- Scene: `hotel_suite_large`
- Formal seeds: `7, 17, 27`
- Policies: `full_guai`, `wo_graph_frontier`, `frontier`
- Independent formal rollouts: `9`
- Observation budget: `300` simulator keyframes
- Common safety path cap: `75.0 m`
- Online graph checkpoint interval: `20` frames
- Auto-stop: disabled
- Online fixture VLM: disabled for every policy
- Fine-grained inspection worker: not executed
- Ground truth visible to any policy: no
- Per-seed tuning, post-result exclusion, and overwrite: prohibited

This experiment is a controlled policy ablation. It does not replace or modify
the frozen three-scene main experiment or the frozen controlled dynamic-memory
experiment.

## Policy definitions

- `full_guai`: the complete active policy. Confirmed pending fixtures retain
  P100 priority and are ranked by the existing online graph-state uncertainty
  utility. When the controller falls back to a P10 exploration action, each
  frontier candidate receives

  `S = 0.40 * S_geometry + 0.60 * max_i(U_i * exp(-d_i^2/(2 * 2.5^2)))`.

  The anchors and uncertainty values are derived only from the previous online
  fixture tracks. Removed, rejected, visited, completed, in-progress, active,
  or invalid tracks are excluded.
- `wo_graph_frontier`: retains the same P100 fixture-priority policy and
  fixture uncertainty ranking, but sets the graph-to-frontier term to zero.
  This is the direct ablation of graph-uncertainty-guided exploration.
- `frontier`: disables fixture-priority navigation and sets the
  graph-to-frontier term to zero. It is the pure occupancy/history frontier
  control.

All policies share the same RGB-D/LiDAR observations, initial-pose generator,
semantic mapping, probabilistic memory, thresholds, low-level navigator,
taxonomy, and finalizer. VLM calls are fixed to zero so the comparison isolates
action selection rather than recognition-call count.

## Held-out mechanism gate

Seed `37` was used only before protocol freeze as an 80-frame, 20 m smoke test.
It is excluded from every formal metric. The gate inspected action provenance,
not task F1. Initial weights `0.35` and `0.45` correctly propagated graph
anchors but did not robustly alter issued actions under small online-evidence
variations. The final fixed weight `0.60` produced:

- 12 frontier-decision records;
- 10 decisions with online uncertainty anchors;
- 9 selections different from the strict same-input weight-zero
  counterfactual;
- 9 changed selections actually issued as navigation commands;
- zero records with ground-truth access.

After this gate, `weight=0.60` and `radius=2.5 m` are frozen. Formal results
must not be used to retune them.

## Frozen evaluation

The primary denominator is the same frozen full-scene set of 13 non-floor
coarse nodes for every rollout. Matching is class constrained, one-to-one, and
uses a maximum 3-D center distance of `1.0 m`.

Primary metrics:

- online coarse node `F1@300`;
- normalized trapezoidal online node-F1 AUC over frames 0--300;
- precision and recall at frame 300;
- final path length and navigation-goal transitions;
- number and fraction of graph-guided frontier selections that were actually
  issued and differ from the strict weight-zero counterfactual.

The fixture-class-only 10-node subset may be reported only as a labeled
secondary diagnostic. Fine-grained F1 is outside this policy-only experiment.

The direct claim is evaluated by paired-seed comparison of `full_guai` versus
`wo_graph_frontier`. The comparison with `frontier` measures the complete
active controller against pure frontier exploration. No policy is required to
win every metric, and all three seeds must be retained.

## Frozen evidence

- Matrix and per-run configuration hashes:
  `baseline_matrix.json`
- Frozen GT canonical SHA-256:
  `4a8f16752749ec4a1b113e64025a57e35e32b924beef6d0f09cd0fd338af8170`
- Graph-guidance source/config hashes:
  recorded under `source_snapshot` in `baseline_matrix.json`
- Formal run order:
  paired by seed (`7`, `17`, `27`), then
  `full_guai`, `wo_graph_frontier`, `frontier`

Any later code, budget, taxonomy, perception, policy, or evaluation change
requires a new versioned protocol and new episode IDs.
