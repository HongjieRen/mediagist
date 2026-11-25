"""Local subtitle files (VTT/SRT) parsed into playback-time transcript segments.

Times stay in media playback milliseconds: no container offset is subtracted
and no cue text is rewritten.  Raw inline WebVTT timestamp tags
(``<MM:SS.mmm>``) are markup, not text, and are removed before parsing; an
escaped ``&lt;...&gt;`` stays literal.  A trailing cue may overshoot the probed
duration by at most 500 ms of container rounding and is clamped; anything
further is an error, as are zero-length, reversed, or ambiguous cues.  Only
cues that are time-adjacent and byte-identical are merged — rolling overlaps
with different text are legitimate repetitions and stay as separate segments
unless the caller explicitly enables rolling-caption deduplication.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Callable, Iterable
from html.parser import HTMLParser
from pathlib import Path

from .models import TranscriptSegment

__all__ = ["SubtitleError", "load_subtitles", "segments_from_cues"]

_TAIL_TOLERANCE_MS = 500

_VTT_TIMESTAMP = re.compile(r"^(?:(\d+):)?(\d{2}):(\d{2})\.(\d{3})$")
_SRT_TIMESTAMP = re.compile(r"^(\d+):(\d{2}):(\d{2})[,.](\d{3})$")
_INLINE_VTT_TIMESTAMP = re.compile(r"<(?:(\d+):)?(\d{2}):(\d{2})\.(\d{3})>")


class SubtitleError(RuntimeError):
    """Raised when a subtitle file or cue list cannot be imported safely."""


def load_subtitles(
    path: Path, duration_ms: int, *, rolling_vtt: bool = False
) -> list[TranscriptSegment]:
    """Parse a VTT or SRT file into validated, numbered transcript segments.

    ``rolling_vtt`` opts into deduplication of YouTube-style rolling auto
    captions (a cue whose first line repeats the previous cue's last line);
    it is only meaningful for WebVTT input.
    """
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise SubtitleError(f"{path.name}: not valid UTF-8") from exc
    lines = text.splitlines()
    first = next((index for index, line in enumerate(lines) if line.strip()), None)
    if first is None:
        raise SubtitleError(f"{path.name}: no cues found")
    if lines[first].strip().startswith("WEBVTT"):
        cues = _parse_vtt(lines, first, rolling=rolling_vtt, duration_ms=duration_ms)
    elif path.suffix.lower() == ".vtt":
        raise SubtitleError(f"{path.name}: VTT file is missing the WEBVTT header")
    else:
        if rolling_vtt:
            raise SubtitleError(
                f"{path.name}: rolling cue handling needs a WebVTT file, not SRT"
            )
        cues = _parse_srt(lines, first)
    if not cues:
        raise SubtitleError(f"{path.name}: no valid cues found")
    return _segments_from_cues(cues, duration_ms, merge_repeats=True)


def segments_from_cues(
    cues: Iterable[tuple[int, int, str]], duration_ms: int
) -> list[TranscriptSegment]:
    """Validate, sort and number ``(start_ms, end_ms, text)`` cues.

    Cue text is stored unchanged.  Exact duplicates are dropped; cues sharing
    one time key with different text are ambiguous and rejected.
    """
    return _segments_from_cues(cues, duration_ms, merge_repeats=False)


def _segments_from_cues(
    cues: Iterable[tuple[int, int, str]], duration_ms: int, *, merge_repeats: bool
) -> list[TranscriptSegment]:
    if duration_ms <= 0:
        raise SubtitleError(f"duration must be positive, got {duration_ms} ms")
    validated: list[tuple[int, int, str, int]] = []
    for order, (start_ms, end_ms, text) in enumerate(cues):
        if start_ms < 0:
            raise SubtitleError(f"cue {order + 1}: negative start {start_ms} ms")
        if not text.strip():
            raise SubtitleError(f"cue {order + 1}: blank text")
        if end_ms <= start_ms:
            raise SubtitleError(
                f"cue {order + 1}: end {end_ms} ms is not after start {start_ms} ms"
            )
        if end_ms > duration_ms + _TAIL_TOLERANCE_MS:
            raise SubtitleError(
                f"cue {order + 1}: end {end_ms} ms is beyond duration {duration_ms} ms"
            )
        if end_ms > duration_ms:
            end_ms = duration_ms
            if end_ms <= start_ms:
                raise SubtitleError(f"cue {order + 1}: clamped to zero length")
        validated.append((start_ms, end_ms, text, order))

    unique: list[tuple[int, int, str, int]] = []
    seen: set[tuple[int, int, str]] = set()
    by_time_key: dict[tuple[int, int], str] = {}
    for start_ms, end_ms, text, order in validated:
        if (start_ms, end_ms, text) in seen:
            continue
        seen.add((start_ms, end_ms, text))
        existing = by_time_key.get((start_ms, end_ms))
        if existing is not None and existing != text:
            raise SubtitleError(
                f"conflicting cues at {start_ms}-{end_ms} ms: "
                f"{existing!r} vs {text!r}"
            )
        by_time_key[(start_ms, end_ms)] = text
        unique.append((start_ms, end_ms, text, order))

    unique.sort(key=lambda item: (item[0], item[1], item[3]))

    merged: list[tuple[int, int, str]] = []
    for start_ms, end_ms, text, _order in unique:
        if merge_repeats and merged and merged[-1][2] == text and start_ms <= merged[-1][1]:
            prev_start, prev_end, prev_text = merged[-1]
            merged[-1] = (prev_start, max(prev_end, end_ms), prev_text)
        else:
            merged.append((start_ms, end_ms, text))

    return [
        TranscriptSegment(id=f"seg_{index:05d}", start_ms=start, end_ms=end, text=text)
        for index, (start, end, text) in enumerate(merged, start=1)
    ]


def _vtt_cue_start(lines: list[str], header: int) -> int:
    """First line after the WEBVTT header that can start cue content.

    yt-dlp writes ``Kind: captions`` / ``Language: en`` header lines between
    the WEBVTT line and the first blank line; they are metadata, not cue
    blocks.  Scan to the first blank line, or to the first timeline line for
    files that start cues without a separating blank line.
    """
    index = header + 1
    while index < len(lines):
        line = lines[index]
        if not line.strip() or "-->" in line:
            break
        index += 1
    return index


def _parse_vtt(
    lines: list[str], header: int, *, rolling: bool, duration_ms: int
) -> list[tuple[int, int, str]]:
    parsed: list[tuple[int, int, list[str]]] = []
    for block in _blocks(lines, _vtt_cue_start(lines, header), keep_placeholders=True):
        first = block[0].strip()
        if first in {"STYLE", "REGION"}:
            continue
        if first == "NOTE" or first.startswith(("NOTE ", "NOTE\t")):
            continue
        if "-->" in block[0]:
            timeline, text_lines = block[0], block[1:]
        elif len(block) > 1 and "-->" in block[1]:
            timeline, text_lines = block[1], block[2:]
        else:
            raise SubtitleError(f"cue block without timeline: {first!r}")
        if not any(line.strip() for line in text_lines):
            raise SubtitleError(f"cue without text at {timeline.strip()!r}")
        start_ms, end_ms = _timeline(timeline, _vtt_timestamp)
        parsed.append((start_ms, end_ms, text_lines))
    if rolling:
        parsed = _dedup_rolling(parsed, duration_ms)
    return [
        (start_ms, end_ms, _cue_text(text_lines, strip_timestamps=True))
        for start_ms, end_ms, text_lines in parsed
    ]


def _parse_srt(lines: list[str], start: int) -> list[tuple[int, int, str]]:
    cues: list[tuple[int, int, str]] = []
    for block in _blocks(lines, start):
        if block[0].strip().isdigit():
            if len(block) < 2:
                raise SubtitleError(f"sequence {block[0].strip()!r} without timeline")
            timeline, text_lines = block[1], block[2:]
        else:
            timeline, text_lines = block[0], block[1:]
        if not text_lines:
            raise SubtitleError(f"cue without text at {timeline.strip()!r}")
        start_ms, end_ms = _timeline(timeline, _srt_timestamp)
        cues.append((start_ms, end_ms, _cue_text(text_lines)))
    return cues


def _blocks(
    lines: list[str], start: int, *, keep_placeholders: bool = False
) -> list[list[str]]:
    blocks: list[list[str]] = []
    current: list[str] = []
    for line in lines[start:]:
        if line.strip():
            current.append(line)
        elif keep_placeholders and current and line and _awaiting_cue_text(current):
            # Auto-caption VTT pads a cue with whitespace-only lines between
            # the timeline and the first text line; keep them in the block.
            # A truly empty line still ends the block.
            current.append(line)
        elif current:
            blocks.append(current)
            current = []
    if current:
        blocks.append(current)
    return blocks


def _awaiting_cue_text(block: list[str]) -> bool:
    """True while a VTT block has its timeline but no visible text line yet."""
    for index, line in enumerate(block):
        if "-->" in line:
            return all(not later.strip() for later in block[index + 1 :])
    return False


def _timeline(line: str, parse: Callable[[str], int]) -> tuple[int, int]:
    start_token, sep, rest = line.partition("-->")
    end_tokens = rest.split()
    if not sep or not start_token.strip() or not end_tokens:
        raise SubtitleError(f"invalid timeline line: {line.strip()!r}")
    # Cue settings after the end timestamp are ignored.
    return parse(start_token.strip()), parse(end_tokens[0])


def _vtt_parts_valid(hours: str | None, minutes: str, seconds: str) -> bool:
    if int(seconds) >= 60:
        return False
    return hours is None or int(minutes) < 60


def _vtt_timestamp(token: str) -> int:
    match = _VTT_TIMESTAMP.match(token)
    if match is None or not _vtt_parts_valid(match.group(1), match.group(2), match.group(3)):
        raise SubtitleError(f"invalid VTT timestamp: {token!r}")
    hours = int(match.group(1)) if match.group(1) is not None else 0
    minutes = int(match.group(2))
    seconds = int(match.group(3))
    return ((hours * 60 + minutes) * 60 + seconds) * 1000 + int(match.group(4))


def _srt_timestamp(token: str) -> int:
    match = _SRT_TIMESTAMP.match(token)
    if match is None:
        raise SubtitleError(f"invalid SRT timestamp: {token!r}")
    hours = int(match.group(1))
    minutes = int(match.group(2))
    seconds = int(match.group(3))
    if minutes >= 60 or seconds >= 60:
        raise SubtitleError(f"invalid SRT timestamp: {token!r}")
    return ((hours * 60 + minutes) * 60 + seconds) * 1000 + int(match.group(4))


class _TextExtractor(HTMLParser):
    """Collect character data only: tags are dropped, entities decoded."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


def _strip_inline_timestamps(text: str) -> tuple[str, bool]:
    """Remove raw inline VTT timestamp tags; report whether a valid one was seen.

    Only strict ``<MM:SS.mmm>``/``<HH:MM:SS.mmm>`` shapes with in-range fields
    are removed (no replacement space); anything else is left untouched.
    """
    had_valid = False

    def repl(match: re.Match[str]) -> str:
        nonlocal had_valid
        if not _vtt_parts_valid(match.group(1), match.group(2), match.group(3)):
            return match.group(0)
        had_valid = True
        return ""

    return _INLINE_VTT_TIMESTAMP.sub(repl, text), had_valid


def _display_lines(lines: list[str]) -> list[tuple[int, str, bool]]:
    """Per visible cue line: ``(raw index, cleaned text, had inline timestamp)``."""
    display: list[tuple[int, str, bool]] = []
    for index, line in enumerate(lines):
        cleaned, had_tag = _strip_inline_timestamps(line)
        extractor = _TextExtractor()
        extractor.feed(cleaned)
        extractor.close()
        text = " ".join("".join(extractor.parts).split())
        if text:
            display.append((index, text, had_tag))
    return display


def _dedup_rolling(
    cues: list[tuple[int, int, list[str]]], duration_ms: int
) -> list[tuple[int, int, list[str]]]:
    """Drop one repeated leading display line from adjacent rolling cues.

    YouTube-style rolling auto captions repeat the previous cue's last line as
    the next cue's first line.  Only that exact, untagged repeat is removed —
    one line per cue, compared case- and punctuation-sensitively against the
    previous input cue's untrimmed lines.  Cues whose clamped ``(start, end)``
    key is shared with another cue are never trimmed; they keep their text and
    are left for the standard merge/conflict handling in
    ``_segments_from_cues``.
    """
    displays = [_display_lines(text_lines) for _start, _end, text_lines in cues]
    keys: list[tuple[int, int]] = []
    for start_ms, end_ms, _text_lines in cues:
        if duration_ms < end_ms <= duration_ms + _TAIL_TOLERANCE_MS:
            end_ms = duration_ms
        keys.append((start_ms, end_ms))
    counts = Counter(keys)
    duplicated = {key for key, count in counts.items() if count > 1}

    deduped: list[tuple[int, int, list[str]]] = []
    for index, (start_ms, end_ms, text_lines) in enumerate(cues):
        display = displays[index]
        if index > 0 and keys[index] not in duplicated and display:
            prev_start, prev_end, _ = cues[index - 1]
            previous = displays[index - 1]
            if (
                prev_start < start_ms <= prev_end
                and previous
                and display[0][1] == previous[-1][1]
                and not display[0][2]
                and any(had_tag for _raw, _text, had_tag in display[1:])
            ):
                raw_index = display[0][0]
                text_lines = [
                    line for raw, line in enumerate(text_lines) if raw != raw_index
                ]
        deduped.append((start_ms, end_ms, text_lines))
    return deduped


def _cue_text(lines: list[str], *, strip_timestamps: bool = False) -> str:
    text = "\n".join(lines)
    if strip_timestamps:
        text, _ = _strip_inline_timestamps(text)
    extractor = _TextExtractor()
    extractor.feed(text)
    extractor.close()
    return " ".join("".join(extractor.parts).split())
