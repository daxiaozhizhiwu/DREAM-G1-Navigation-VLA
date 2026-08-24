from __future__ import annotations

import io
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib import error


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dream.llms.qwen_client import QwenClient  # noqa: E402


class _Response:
    def __init__(self, payload: dict) -> None:
        self.body = json.dumps(payload).encode("utf-8")

    def __enter__(self) -> "_Response":
        return self

    def __exit__(self, *_args) -> None:
        return None

    def read(self) -> bytes:
        return self.body


class QwenClientRetryTest(unittest.TestCase):
    def client(self, *, max_retries: int = 3) -> QwenClient:
        return QwenClient(
            prompt="system",
            model="qwen3-vl-flash",
            api_key="unit-test-only",
            max_retries=max_retries,
            retry_backoff_sec=0.0,
        )

    @patch("dream.llms.qwen_client.time.sleep")
    @patch("dream.llms.qwen_client.request.urlopen")
    def test_retries_url_error_then_succeeds(self, urlopen, sleep) -> None:
        urlopen.side_effect = [
            error.URLError("temporary TLS EOF"),
            _Response({"choices": [{"message": {"content": "ok"}}]}),
        ]
        result = self.client()("hello")
        self.assertEqual("ok", result)
        self.assertEqual(2, urlopen.call_count)
        sleep.assert_called_once_with(0.0)

    @patch("dream.llms.qwen_client.time.sleep")
    @patch("dream.llms.qwen_client.request.urlopen")
    def test_does_not_retry_non_transient_http_error(self, urlopen, sleep) -> None:
        urlopen.side_effect = error.HTTPError(
            "https://example.invalid",
            401,
            "unauthorized",
            {},
            io.BytesIO(b"bad key"),
        )
        with self.assertRaisesRegex(RuntimeError, "HTTPError 401 after 1 attempt"):
            self.client()("hello")
        self.assertEqual(1, urlopen.call_count)
        sleep.assert_not_called()

    @patch("dream.llms.qwen_client.time.sleep")
    @patch("dream.llms.qwen_client.request.urlopen")
    def test_retry_budget_is_bounded(self, urlopen, sleep) -> None:
        urlopen.side_effect = error.URLError("offline")
        with self.assertRaisesRegex(RuntimeError, "after 3 attempt"):
            self.client(max_retries=2)("hello")
        self.assertEqual(3, urlopen.call_count)
        self.assertEqual(2, sleep.call_count)

    def test_call_forwards_json_response_format(self) -> None:
        client = QwenClient(
            prompt="Return JSON.",
            model="qwen3-vl-flash",
            api_key="unit-test-only",
            response_format={"type": "json_object"},
        )
        captured = {}

        def fake_post(payload):
            captured.update(payload)
            return {
                "choices": [
                    {"message": {"content": "{\"ok\": true}"}}
                ]
            }

        client._post_chat_completion = fake_post
        self.assertEqual("{\"ok\": true}", client("status"))
        self.assertEqual(
            {"type": "json_object"},
            captured["response_format"],
        )


if __name__ == "__main__":
    unittest.main()
