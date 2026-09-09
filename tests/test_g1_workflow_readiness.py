"""Exercise the readiness helper against real, isolated tmux panes (no ROS)."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import uuid

import pytest


ROOT = Path(__file__).resolve().parents[1]
DEPS = ROOT.parent / "navigation_handoff_packages/local_runtime_deps_20260813/usr"


@pytest.mark.parametrize("width", [40, 80, 180])
def test_wrapped_readiness_and_missing_marker(width):
    binary = shutil.which("tmux") or str(DEPS / "bin/tmux")
    if not Path(binary).is_file():
        pytest.skip("tmux unavailable")
    env = dict(os.environ)
    env["LD_LIBRARY_PATH"] = str(DEPS / "lib/x86_64-linux-gnu") + ":" + env.get("LD_LIBRARY_PATH", "")
    source = (ROOT / "tools/g1_fixed_map_relocalize_navigation_workflow.sh").read_text()
    helper = re.search(r"^wait_for_text\(\) \{\n.*?^\}", source, re.M | re.S).group()
    # A dedicated server cannot access or stop any production workflow pane.
    server = "g1-readiness-test-" + uuid.uuid4().hex
    command = [binary, "-L", server]
    try:
        subprocess.run(command + ["new-session", "-d", "-s", "probe", "-x", str(width),
                                  "-y", "24", "sleep 30"], env=env, check=True)
        subprocess.run(command + ["set-option", "-t", "probe", "remain-on-exit", "on"], env=env, check=True)
        subprocess.run(command + ["respawn-pane", "-k", "-t", "probe:0",
                                  "printf '[INFO] [1234567890.123456789] [g1_perception_udp_receiver]: PERCEPTION_UDP_RECEIVER_READY bind=192.168.5.185\\n'; sleep 20"],
                       env=env, check=True)
        script = '''set -Eeuo pipefail
tmux() { "$TMUX_TEST_BIN" -L "$TMUX_TEST_SERVER" "$@"; }
''' + helper + '''
wait_for_text probe:0 PERCEPTION_UDP_RECEIVER_READY 5
if wait_for_text probe:0 MARKER_NOT_PRESENT 1; then exit 9; fi
'''
        env.update(TMUX_TEST_BIN=binary, TMUX_TEST_SERVER=server)
        subprocess.run(["bash", "-c", script], env=env, check=True, timeout=10)
    finally:
        subprocess.run(command + ["kill-server"], env=env, capture_output=True)
