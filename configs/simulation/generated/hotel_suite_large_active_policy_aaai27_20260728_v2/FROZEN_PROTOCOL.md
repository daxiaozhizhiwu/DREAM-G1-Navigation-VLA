# Frozen small-scale active-policy protocol

- Freeze date: `2026-07-28`
- Scene: `hotel_suite_large`
- Seeds: `7, 17, 27`
- Policies: `pbd_ag`, `frontier`, `geometry_only`, `random`
- Independent rollouts: `12`
- Observation budget: `300` simulator keyframes
- Safety path cap: `75.0 m`
- Online graph checkpoint interval: `20` frames
- Auto-stop: disabled
- Online fixture VLM: disabled for every policy
- Fine-grained inspection worker: not executed
- Ground truth visible to policy: no
- Per-seed or post-result policy tuning: prohibited

The hotel scene was selected before formal execution because existing pilot
rollouts show useful policy separation, whereas the compact gates scene has a
strong terminal-F1 ceiling. Pilot episodes are excluded from the formal table.

## Policy definitions

- `pbd_ag`: fixture-first, frontier-second. Pending fixture targets are ranked
  by a frozen utility containing 80% online graph-state uncertainty and 20%
  proximity. Uncertainty uses existence probability, class probability/score
  margin, support-parent probability, position variance, observation age, and
  cross-frame confirmation count. The reachable viewpoint planner then uses
  predicted surface coverage, travel distance, clearance/risk, image-margin
  robustness, and failed-view exclusion.
- `geometry_only`: the same fixture-first control and viewpoint feasibility
  checks, but target ranking ignores all belief/semantic uncertainty and uses
  proximity only.
- `frontier`: geometry/history frontier exploration with fixture-priority
  navigation disabled.
- `random`: a seed-stable random ranking of the same frontier candidates, with
  fixture-priority navigation disabled.

All four policies share the same RGB-D/LiDAR inputs, start-pose generator,
navigator, mapping/perception code, probabilistic memory, taxonomy, thresholds,
and finalizer. Only the action-selection fields declared in the matrix differ.
A normalized config audit found one shared configuration hash group across all
12 runs after removing method, seed, and benchmark metadata.

The online `dream_frontier` controller does not enforce a navigation-goal
count, so no goal-count cap is claimed. Goal transitions are reported only as
an outcome. The 75 m cap is a common safety ceiling; the primary fixed budget
is 300 observations.

## Frozen evaluation

Every online `fixture_scene_graph_frame_*.json` is evaluated post hoc against
the same complete 13-node non-floor coarse ground truth. The policy never reads
that ground truth. Matching is class constrained with a frozen maximum 3-D
center distance of `1.0 m`.

Primary metrics:

- coarse fixture-node `F1@300`;
- normalized trapezoidal `F1-frame AUC` over frames 0--300;
- first checkpoint reaching `F1 >= 0.80` (`>300` if never reached);
- path length at that checkpoint and final path length;
- unique navigation-goal transitions, split into inspection/frontier goals;
- coarse-verifier and frontier-language model calls, reported separately.

The final paper must call this metric fixture-node F1, not edge F1. Conditional
time/path-to-threshold means are reported together with the number of seeds
that reached the threshold.

## Frozen artifact hashes (SHA-256)

```text
aa7b744acf2623c288dc7b14f6e79236552ade9710d89ad188e0cf40618af842  baseline_matrix.json
ad15116e24d485147723154677e077d709d71a7aec5c466779a09fb865677673  ../../hotel_suite_large_full_pipeline.yaml
81d53398092ed497e561bac7ad51019adfa08f1dd18095886a7972de18bc4c90  tools/live_simulated_dream_mapping.py
fcb4800231142edccc8be2bd49ce3b4713098e00b3ef137a0377195629a53049  tools/prepare_paper_baseline_matrix.py
d481db7d022e81a67dd903d7e1e5bd5b206d7d7a2741c669d9c1e61fd9e0c215  tools/summarize_active_policy_multiseed.py
4a8f16752749ec4a1b113e64025a57e35e32b924beef6d0f09cd0fd338af8170  canonical scene_graph_gt.json content (graph_id excluded)
```

Each generated YAML hash is recorded in `baseline_matrix.json`. Any change to
the method, budgets, policy weights, taxonomy, perception thresholds, or
evaluation rules requires a new versioned protocol directory. Formal episodes
must not be overwritten.
