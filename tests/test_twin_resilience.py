from __future__ import annotations

import pytest

from dream.twin.resilience import ObjectStreamFaultConfig


def test_fault_schedule_is_deterministic_and_blackout_precedes_periodic_drop() -> None:
    config = ObjectStreamFaultConfig(
        drop_every_n=3,
        blackout_start_sec=1.0,
        blackout_duration_sec=2.0,
        blackout_object_id="can_1",
        fixed_delay_ms=10.0,
    )
    assert config.decision(message_index=1, elapsed_sec=0.5, object_id="can_1") == "FORWARD_DELAYED"
    assert config.decision(message_index=3, elapsed_sec=1.5, object_id="can_1") == "DROP_BLACKOUT"
    assert config.decision(message_index=3, elapsed_sec=1.5, object_id="can_2") == "DROP_PERIODIC"
    assert config.decision(message_index=4, elapsed_sec=3.1, object_id="can_1") == "FORWARD_DELAYED"


def test_fault_schedule_rejects_invalid_values() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        ObjectStreamFaultConfig(drop_every_n=-1)
