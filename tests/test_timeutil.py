from __future__ import annotations

import pytest

from mediagist.timeutil import hms_to_ms, ms_to_hms


def test_ms_to_hms() -> None:
    assert ms_to_hms(0) == "00:00:00"
    assert ms_to_hms(3_723_456) == "01:02:03"
    assert ms_to_hms(3_723_456, with_ms=True) == "01:02:03.456"


def test_hms_to_ms() -> None:
    assert hms_to_ms("00:00:00") == 0
    assert hms_to_ms("01:02:03") == 3_723_000
    assert hms_to_ms("01:02:03.456") == 3_723_456
    assert hms_to_ms("12.5") == 12_500


def test_negative_rejected() -> None:
    with pytest.raises(ValueError):
        ms_to_hms(-1)
