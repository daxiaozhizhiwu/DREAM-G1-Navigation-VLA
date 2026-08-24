# Frozen supplementary active-inspection protocol

Freeze date: 2026-07-30

## Question

For fixtures that have already been promoted into the authoritative graph and
still require close-range inspection, does graph-state uncertainty improve the
ordering/efficiency trade-off beyond proximity alone?

This experiment does not reweight unknown-space frontiers. Standard occupancy
frontiers remain responsible for discovering new space.

## Scene, development split, and formal runs

- Scene: `hotel_suite_large`.
- Development smoke: seed `31`, 180 semantic keyframes, 45 m path cap. It is
  excluded from every formal aggregate.
- The capture/policy smoke covers all four policies. A separate combined-policy
  full-pipeline smoke uses its own episode ID and executes online fine
  inspection before the formal matrix is launched.
- Formal paired seeds: `37, 47, 57, 67, 77`.
- Formal budget: each run stops at the first of 300 semantic keyframes or
  75 m of executed navigation.
- The path cap is checked after an executed navigation step, so the terminal
  path may exceed 75 m by no more than the configured 0.30 m step; the exact
  overshoot is retained in the audit.
- All 20 formal runs are retained once started.
- Fine-inspection transaction cap: six per run.
- Coarse online VLM verification and language-conditioned frontier selection:
  disabled for every policy.
- Fine backend: the same `qwen_grounded_sam2` worker, model settings, view
  contract, retry rules, and detector/segmenter settings for every inspection
  policy.

## Policies

1. `combined`: `0.8 * graph uncertainty + 0.2 * proximity`.
2. `uncertainty_only`: graph uncertainty only.
3. `proximity_only`: proximity only.
4. `frontier_only`: standard occupancy-frontier exploration with fixture
   inspection disabled; this is an exploration lower bound, not a target
   ranking method.

The uncertainty term uses only online state: existence probability, class
distribution/score margin, parent distribution, position variance, age, and
cross-frame confirmations. Ground truth and simulator object handles are not
available to any policy.

## Fairness lock

Within each paired seed, perception, memory, authoritative promotion,
occupancy/frontier code, view generation, navigator, initial pose, object
placement, taxonomy, evaluator, frame/path limits, and failure rules are
identical. The only policy-dependent settings are the fixture-priority switch
and fixture target-ranking rule. The generated normalized configuration hash
must form one group per phase.

Fine model calls are measured from the worker audit. The common hard cap is six
fine-inspection transactions rather than a post-hoc, result-dependent extension
of any run.

## Supplementary equal-call-budget audit

The original online rollouts remain unchanged. For a resource-normalized
supplementary analysis, their chronological transaction ledgers are
reconstructed at the complete fixed grid of `15`, `20`, `25`, and `30`
recorded fine-model calls. Failed calls consume budget. A local graph commits
only when its entire transaction fits within the cap; no partial transaction
is treated as a successful graph update.

The audit uses stored local scene graphs and the formal zero-API final
reconciliation path. It removes API credentials, makes no new model call, and
reads ground truth only in the evaluator after graph reconstruction. As an
implementation guard, the full ledger of each of the 15 active-policy runs
must exactly reproduce the archived terminal precision, recall, F1, and node
counts before any call-capped aggregate is released.

## Predeclared metrics

- terminal coarse precision/recall/F1;
- terminal fine precision/recall/F1;
- unique completed fixtures;
- attempted/completed/failed/infeasible inspections;
- redundant revisits;
- inspection and frontier goal transitions;
- final path length;
- coarse-verification and fine-inventory/verification model calls;
- fine-recall gain per completed inspection and per metre;
- paired per-seed differences.

The reviewer-facing plot prioritizes paired terminal fine F1 and a
fine-recall-versus-inspection-cost Pareto view. AUC remains an internal
diagnostic.

## Predeclared interpretation

The combined policy meets the intended efficiency criterion if its terminal
fine F1 is within 0.01 of the best single-term ranking while it reduces failed,
redundant, or total inspection transitions, or improves completed inspections
per transition on a majority of formal seeds. Otherwise all results remain in
the artifact and the conclusion is reported as a ranking trade-off.

The forbidden active-v3 graph-to-frontier experiment is not part of this
protocol.
