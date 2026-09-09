# G1 terminal-control snapshot before position latch tuning

Created offline on 2026-08-19 before changing inspection-pose position entry
from 0.12 m to 0.20 m and before adding bounded final-yaw reversal settling.

This snapshot contains only the terminal-navigation files and their audited
runtime patch manifest. It does not contain maps, relocalization code, VLA
handoff code outside the two workflow/view files, secrets, or runtime logs.

Do not copy only one handoff runtime file back: `nav2point.py`,
`turn_execution_gate.py`, `navigation_sonic.launch.py`, its test, and
`g1_local_navigation_runtime_patch_manifest.json` form one reviewed set.

Checksums are recorded in `manifest.json`. A rollback must be performed while
the local workflow is stopped, followed by the normal offline preflight.

