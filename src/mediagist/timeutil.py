"""Time helpers. All persisted times are integer milliseconds of playback time."""

from __future__ import annotations


def ms_to_hms(ms: int, *, with_ms: bool = False) -> str:
    """Format milliseconds as HH:MM:SS or HH:MM:SS.mmm."""
    if ms < 0:
        raise ValueError(f"negative time: {ms}")
    total_seconds, millis = divmod(int(ms), 1000)
    hours, remainder = divmod(total_seconds, 3600)
    minutes, seconds = divmod(remainder, 60)
    if with_ms:
        return f"{hours:02d}:{minutes:02d}:{seconds:02d}.{millis:03d}"
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}"


def hms_to_ms(value: str) -> int:
    """Parse HH:MM:SS or HH:MM:SS.mmm into milliseconds."""
    text = value.strip()
    if not text:
        raise ValueError("empty time value")
    parts = text.split(":")
    if len(parts) == 1:
        return int(round(float(parts[0]) * 1000))
    if len(parts) == 2:
        minutes, seconds = parts
        return int(round((int(minutes) * 60 + float(seconds)) * 1000))
    if len(parts) == 3:
        hours, minutes, seconds = parts
        return int(round((int(hours) * 3600 + int(minutes) * 60 + float(seconds)) * 1000))
    raise ValueError(f"unsupported time value: {value!r}")


def seconds_to_ms(seconds: float | int | None) -> int | None:
    if seconds is None:
        return None
    return int(round(float(seconds) * 1000))
