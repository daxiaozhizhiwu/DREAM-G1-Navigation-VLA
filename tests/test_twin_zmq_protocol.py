from __future__ import annotations

import socket
import sys
import threading
import time
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from dream.twin.object_pool import (  # noqa: E402
    ObjectPoolAction,
    ObjectPoolCommand,
)
from dream.twin.zmq_protocol import (  # noqa: E402
    QueuedTwinCommandServer,
    TwinCommandClient,
)


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def command() -> ObjectPoolCommand:
    return ObjectPoolCommand(
        command_id="cmd_1",
        seq=1,
        stamp_ns=100,
        action=ObjectPoolAction.MARK_LOST,
        object_id="box_1",
        prim_path="/World/TwinObjects/box_1_abc",
        payload={"retain_last_pose": True},
    )


class ZmqProtocolTest(unittest.TestCase):
    def test_command_executes_only_when_main_thread_drains(self) -> None:
        endpoint = f"tcp://127.0.0.1:{free_port()}"
        executed = []

        def executor(item):
            executed.append(item.command_id)
            return {"readback": "ok"}

        server = QueuedTwinCommandServer(endpoint, executor, command_timeout_sec=1.0)
        server.start()
        client = TwinCommandClient(endpoint, timeout_ms=1500)
        result = {}

        def send():
            result["value"] = client.send(command())

        thread = threading.Thread(target=send)
        thread.start()
        deadline = time.monotonic() + 1.0
        while not executed and time.monotonic() < deadline:
            server.drain()
            time.sleep(0.005)
        thread.join(timeout=1.0)
        try:
            ack, round_trip_ns = result["value"]
            self.assertTrue(ack.applied)
            self.assertEqual(["cmd_1"], executed)
            self.assertGreater(round_trip_ns, 0)
        finally:
            client.close()
            server.stop()


if __name__ == "__main__":
    unittest.main()
