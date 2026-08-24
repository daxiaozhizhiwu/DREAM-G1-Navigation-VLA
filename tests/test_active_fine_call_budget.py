from __future__ import annotations

import importlib.util
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "evaluate_active_fine_call_budget",
    ROOT / "tools/evaluate_active_fine_call_budget.py",
)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


class ActiveFineCallBudgetTest(unittest.TestCase):
    def test_failed_transaction_consumes_budget_without_graph_commit(self) -> None:
        transactions = [
            {
                "_ledger_id": "capture_001",
                "_calls": 5,
                "status": "completed",
            },
            {
                "_ledger_id": "capture_002",
                "_calls": 7,
                "status": "failed",
            },
            {
                "_ledger_id": "capture_003",
                "_calls": 4,
                "status": "completed",
            },
        ]
        selected = MODULE.select_transaction_prefix(transactions, 12)
        self.assertEqual(12, selected["charged_calls"])
        self.assertEqual(12, selected["committed_calls"])
        self.assertEqual(2, len(selected["records"]))
        self.assertEqual("failed", selected["records"][-1]["status"])

    def test_crossing_transaction_is_charged_but_not_committed(self) -> None:
        transactions = [
            {
                "_ledger_id": "capture_001",
                "_calls": 8,
                "status": "completed",
            },
            {
                "_ledger_id": "capture_002",
                "_calls": 9,
                "status": "completed",
            },
        ]
        selected = MODULE.select_transaction_prefix(transactions, 15)
        self.assertEqual(15, selected["charged_calls"])
        self.assertEqual(8, selected["committed_calls"])
        self.assertEqual(["capture_001"], [
            item["_ledger_id"] for item in selected["records"]
        ])
        self.assertEqual("capture_002", selected["truncated_before"])

    def test_terminal_prefix_keeps_every_transaction(self) -> None:
        transactions = [
            {"_ledger_id": "a", "_calls": 2, "status": "completed"},
            {"_ledger_id": "b", "_calls": 3, "status": "failed"},
        ]
        selected = MODULE.select_transaction_prefix(transactions, None)
        self.assertEqual(5, selected["charged_calls"])
        self.assertEqual(5, selected["committed_calls"])
        self.assertTrue(selected["all_transactions_consumed"])


if __name__ == "__main__":
    unittest.main()
