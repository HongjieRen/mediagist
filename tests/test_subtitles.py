from __future__ import annotations

from pathlib import Path

import pytest

from mediagist.subtitles import SubtitleError, load_subtitles, segments_from_cues

DURATION = 60_000


def _write(tmp_path: Path, name: str, content: str | bytes) -> Path:
    path = tmp_path / name
    if isinstance(content, bytes):
        path.write_bytes(content)
    else:
        path.write_text(content, encoding="utf-8")
    return path


def test_vtt_full_structure(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "sample.vtt",
        "WEBVTT - demo\n"
        "\n"
        "NOTE this is a comment\n"
        "spanning two lines\n"
        "\n"
        "STYLE\n"
        "::cue { color: white }\n"
        "\n"
        "REGION\n"
        "id:fred width:40%\n"
        "\n"
        "intro\n"
        "00:01.000 --> 00:02.500 align:left line:90%\n"
        "Hello <i>world</i>\n"
        "\n"
        "00:03.000 --> 00:04.000\n"
        "Second cue\n",
    )
    segments = load_subtitles(path, DURATION)
    assert [(s.id, s.start_ms, s.end_ms, s.text) for s in segments] == [
        ("seg_00001", 1000, 2500, "Hello world"),
        ("seg_00002", 3000, 4000, "Second cue"),
    ]


def test_vtt_long_timestamps(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "long.vtt",
        "\n\nWEBVTT\n\n01:02:03.456 --> 01:02:04.789\nLate\n",
    )
    (segment,) = load_subtitles(path, 4_000_000)
    assert segment.start_ms == 3_723_456
    assert segment.end_ms == 3_724_789


def test_srt_sequence_and_comma_millis(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "sample.srt",
        "1\n"
        "00:00:01,200 --> 00:00:02,400\n"
        "First line\n"
        "second line\n"
        "\n"
        "2\n"
        "00:00:03.000 --> 00:00:04.000\n"
        "Dot millis\n",
    )
    segments = load_subtitles(path, DURATION)
    assert [(s.id, s.start_ms, s.end_ms, s.text) for s in segments] == [
        ("seg_00001", 1200, 2400, "First line second line"),
        ("seg_00002", 3000, 4000, "Dot millis"),
    ]


def test_srt_without_sequence(tmp_path: Path) -> None:
    path = _write(tmp_path, "noseq.srt", "00:00:01,000 --> 00:00:02,000\nHi\n")
    (segment,) = load_subtitles(path, DURATION)
    assert segment.text == "Hi"


def test_utf8_bom(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "bom.srt",
        b"\xef\xbb\xbf1\n00:00:01,000 --> 00:00:02,000\nBommed\n",
    )
    (segment,) = load_subtitles(path, DURATION)
    assert segment.text == "Bommed"


def test_content_detection_overrides_suffix(tmp_path: Path) -> None:
    path = _write(tmp_path, "actually.srt", "WEBVTT\n\n00:01.000 --> 00:02.000\nHi\n")
    (segment,) = load_subtitles(path, DURATION)
    assert segment.text == "Hi"


def test_entities_tags_and_symbols(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "entities.vtt",
        "WEBVTT\n\n"
        "00:01.000 --> 00:02.000\n"
        "<v Speaker>Rate is 3.5% &amp; -5 &#39;quoted&#39; x^2\n",
    )
    (segment,) = load_subtitles(path, DURATION)
    assert segment.text == "Rate is 3.5% & -5 'quoted' x^2"


def test_whitespace_collapsed(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "space.vtt",
        "WEBVTT\n\n00:01.000 --> 00:02.000\nEnglish   words\n\ton  separate lines\n",
    )
    (segment,) = load_subtitles(path, DURATION)
    assert segment.text == "English words on separate lines"


def test_malformed_vtt_time(tmp_path: Path) -> None:
    path = _write(tmp_path, "bad.vtt", "WEBVTT\n\n00:xx.000 --> 00:02.000\nText\n")
    with pytest.raises(SubtitleError):
        load_subtitles(path, DURATION)


def test_srt_malformed_time(tmp_path: Path) -> None:
    path = _write(tmp_path, "bad.srt", "1\n00:00:xx,000 --> 00:00:02,000\nText\n")
    with pytest.raises(SubtitleError):
        load_subtitles(path, DURATION)


def test_cue_block_without_timeline(tmp_path: Path) -> None:
    path = _write(tmp_path, "noline.vtt", "WEBVTT\n\njust text here\n")
    with pytest.raises(SubtitleError):
        load_subtitles(path, DURATION)


def test_cue_without_text(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "notext.vtt",
        "WEBVTT\n\n00:01.000 --> 00:02.000\n\n00:03.000 --> 00:04.000\nReal\n",
    )
    with pytest.raises(SubtitleError):
        load_subtitles(path, DURATION)


def test_blank_text_cue_rejected(tmp_path: Path) -> None:
    path = _write(tmp_path, "blank.vtt", "WEBVTT\n\n00:01.000 --> 00:02.000\n<b></b>\n")
    with pytest.raises(SubtitleError):
        load_subtitles(path, DURATION)


def test_empty_file(tmp_path: Path) -> None:
    path = _write(tmp_path, "empty.srt", "")
    with pytest.raises(SubtitleError):
        load_subtitles(path, DURATION)


def test_vtt_without_cues(tmp_path: Path) -> None:
    path = _write(tmp_path, "only-header.vtt", "WEBVTT\n\nNOTE nothing else\n")
    with pytest.raises(SubtitleError):
        load_subtitles(path, DURATION)


def test_vtt_suffix_without_header(tmp_path: Path) -> None:
    path = _write(tmp_path, "noheader.vtt", "00:01.000 --> 00:02.000\nText\n")
    with pytest.raises(SubtitleError):
        load_subtitles(path, DURATION)


def test_sort_and_numbering_from_shuffled() -> None:
    segments = segments_from_cues(
        [(3000, 4000, "third"), (1000, 5000, "long"), (1000, 2000, "short")],
        DURATION,
    )
    assert [(s.id, s.start_ms, s.end_ms, s.text) for s in segments] == [
        ("seg_00001", 1000, 2000, "short"),
        ("seg_00002", 1000, 5000, "long"),
        ("seg_00003", 3000, 4000, "third"),
    ]


def test_exact_duplicates_removed() -> None:
    segments = segments_from_cues(
        [(1000, 2000, "same"), (1000, 2000, "same")], DURATION
    )
    assert len(segments) == 1
    assert segments[0].id == "seg_00001"


@pytest.mark.parametrize("second_start", [1500, 2000])
def test_local_identical_cues_merge(tmp_path: Path, second_start: int) -> None:
    path = _write(
        tmp_path, "repeat.vtt",
        "WEBVTT\n\n00:01.000 --> 00:02.000\nsame\n\n"
        f"00:{second_start / 1000:06.3f} --> 00:03.000\nsame\n\n"
        "00:03.000 --> 00:04.000\nsame\n",
    )
    (segment,) = load_subtitles(path, DURATION)
    assert (segment.start_ms, segment.end_ms, segment.text) == (1000, 4000, "same")


def test_external_cues_keep_overlapping_and_touching_repetitions() -> None:
    cues = [(1000, 2000, "same"), (1500, 3000, "same"), (3000, 4000, "same")]
    segments = segments_from_cues(cues, DURATION)
    assert [(s.start_ms, s.end_ms, s.text) for s in segments] == cues


def test_rolling_overlap_different_text_kept() -> None:
    segments = segments_from_cues(
        [(1000, 3000, "first"), (2000, 4000, "second")], DURATION
    )
    assert [(s.start_ms, s.end_ms, s.text) for s in segments] == [
        (1000, 3000, "first"),
        (2000, 4000, "second"),
    ]


def test_repeated_text_at_different_times_kept() -> None:
    segments = segments_from_cues(
        [(1000, 2000, "Yes."), (5000, 6000, "Yes.")], DURATION
    )
    assert len(segments) == 2


def test_same_time_key_different_text_rejected() -> None:
    with pytest.raises(SubtitleError):
        segments_from_cues([(1000, 2000, "a"), (1000, 2000, "b")], DURATION)


def test_zero_length_rejected() -> None:
    with pytest.raises(SubtitleError):
        segments_from_cues([(1000, 1000, "x")], DURATION)


def test_reversed_rejected() -> None:
    with pytest.raises(SubtitleError):
        segments_from_cues([(2000, 1000, "x")], DURATION)


def test_negative_start_rejected() -> None:
    with pytest.raises(SubtitleError):
        segments_from_cues([(-1, 1000, "x")], DURATION)


def test_beyond_duration_tolerance_rejected() -> None:
    with pytest.raises(SubtitleError):
        segments_from_cues([(1000, DURATION + 501, "x")], DURATION)


def test_invalid_duration_rejected() -> None:
    with pytest.raises(SubtitleError):
        segments_from_cues([(0, 1000, "x")], 0)


def test_end_clamped_within_tolerance() -> None:
    segments = segments_from_cues([(1000, DURATION + 300, "x")], DURATION)
    assert segments[0].end_ms == DURATION


def test_clamp_consuming_cue_rejected() -> None:
    with pytest.raises(SubtitleError):
        segments_from_cues([(DURATION, DURATION + 300, "x")], DURATION)


def test_numbering_after_merge(tmp_path: Path) -> None:
    path = _write(
        tmp_path, "numbering.vtt",
        "WEBVTT\n\n00:01.000 --> 00:02.000\na\n\n"
        "00:02.000 --> 00:03.000\na\n\n00:05.000 --> 00:06.000\nb\n",
    )
    segments = load_subtitles(path, DURATION)
    assert [s.id for s in segments] == ["seg_00001", "seg_00002"]


def test_text_stored_unchanged() -> None:
    (segment,) = segments_from_cues([(0, 1000, "  padded  ")], DURATION)
    assert segment.text == "  padded  "


def test_blank_text_rejected() -> None:
    with pytest.raises(SubtitleError):
        segments_from_cues([(0, 1000, "   ")], DURATION)


def test_vtt_inline_timestamps_removed(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "inline.vtt",
        "WEBVTT\n\n"
        "00:01.000 --> 00:02.000\n"
        "<00:00:01.200>Hello <00:00:01.600>world 3.5%\n"
        "\n"
        "00:02.000 --> 00:03.000\n"
        "第二行<00:00:02.500>中文\n"
        "\n"
        "00:03.000 --> 00:04.000\n"
        "literal &lt;00:00:01.234&gt; and <00:00:99.000> invalid\n"
        "\n"
        "00:04.000 --> 00:05.000\n"
        "<100:00:01.234>multi hour <99:59.999>long minute <00:99:59.999>kept\n",
    )
    segments = load_subtitles(path, DURATION)
    assert [(s.start_ms, s.end_ms, s.text) for s in segments] == [
        (1000, 2000, "Hello world 3.5%"),
        (2000, 3000, "第二行中文"),
        (3000, 4000, "literal <00:00:01.234> and <00:00:99.000> invalid"),
        (4000, 5000, "multi hour long minute <00:99:59.999>kept"),
    ]


def test_srt_numeric_tags_kept(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "tags.srt",
        "1\n00:00:01,000 --> 00:00:02,000\nkeep <00:00:01.200> as text\n",
    )
    (segment,) = load_subtitles(path, DURATION)
    assert segment.text == "keep <00:00:01.200> as text"


def test_vtt_whitespace_placeholder_lines(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "placeholder.vtt",
        "WEBVTT\n\n"
        "00:01.000 --> 00:02.000\n"
        " \n"
        "padded cue\n"
        "\n"
        "00:02.000 --> 00:03.000\n"
        "next\n",
    )
    segments = load_subtitles(path, DURATION)
    assert [(s.start_ms, s.end_ms, s.text) for s in segments] == [
        (1000, 2000, "padded cue"),
        (2000, 3000, "next"),
    ]


def test_vtt_placeholder_without_text_rejected(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "empty-pad.vtt",
        "WEBVTT\n\n00:01.000 --> 00:02.000\n \n\n00:03.000 --> 00:04.000\nReal\n",
    )
    with pytest.raises(SubtitleError):
        load_subtitles(path, DURATION)


def test_rolling_vtt_dedup_chain(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "rolling.vtt",
        "WEBVTT\n\n"
        "00:01.000 --> 00:02.000\n"
        "one <00:00:01.500>two\n"
        "\n"
        "00:02.000 --> 00:03.000\n"
        "one two\n"
        "<00:00:02.200>three\n"
        "\n"
        "00:03.000 --> 00:04.000\n"
        "three\n"
        "<00:00:03.200>four\n",
    )
    plain = load_subtitles(path, DURATION)
    assert [(s.start_ms, s.end_ms, s.text) for s in plain] == [
        (1000, 2000, "one two"),
        (2000, 3000, "one two three"),
        (3000, 4000, "three four"),
    ]
    rolled = load_subtitles(path, DURATION, rolling_vtt=True)
    assert [(s.start_ms, s.end_ms, s.text) for s in rolled] == [
        (1000, 2000, "one two"),
        (2000, 3000, "three"),
        (3000, 4000, "four"),
    ]


def test_rolling_vtt_single_line_transition_merges(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "transition.vtt",
        "WEBVTT\n\n"
        "00:01.000 --> 00:02.000\n"
        "one <00:00:01.500>two\n"
        "\n"
        "00:02.000 --> 00:03.000\n"
        "one two\n"
        "<00:00:02.200>three\n"
        "\n"
        "00:03.000 --> 00:04.000\n"
        "three\n",
    )
    rolled = load_subtitles(path, DURATION, rolling_vtt=True)
    assert [(s.start_ms, s.end_ms, s.text) for s in rolled] == [
        (1000, 2000, "one two"),
        (2000, 4000, "three"),
    ]


def test_rolling_vtt_compare_is_exact(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "exact.vtt",
        "WEBVTT\n\n"
        "00:01.000 --> 00:02.000\n"
        "Hello world\n"
        "\n"
        "00:02.000 --> 00:03.000\n"
        "hello world\n"
        "<00:00:02.200>next\n"
        "\n"
        "00:03.000 --> 00:04.000\n"
        "next!\n"
        "<00:00:03.200>last\n",
    )
    rolled = load_subtitles(path, DURATION, rolling_vtt=True)
    assert [s.text for s in rolled] == ["Hello world", "hello world next", "next! last"]


def test_rolling_vtt_tagged_first_line_kept(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "tagged.vtt",
        "WEBVTT\n\n"
        "00:01.000 --> 00:02.000\n"
        "repeat\n"
        "\n"
        "00:02.000 --> 00:03.000\n"
        "<00:00:02.100>repeat\n"
        "<00:00:02.500>fresh\n",
    )
    rolled = load_subtitles(path, DURATION, rolling_vtt=True)
    assert [s.text for s in rolled] == ["repeat", "repeat fresh"]


def test_rolling_vtt_requires_tagged_later_line(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "notag.vtt",
        "WEBVTT\n\n"
        "00:01.000 --> 00:02.000\n"
        "repeat\n"
        "\n"
        "00:02.000 --> 00:03.000\n"
        "repeat\n"
        "untagged continuation\n",
    )
    rolled = load_subtitles(path, DURATION, rolling_vtt=True)
    assert [s.text for s in rolled] == ["repeat", "repeat untagged continuation"]


def test_rolling_vtt_requires_time_adjacency(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "gap.vtt",
        "WEBVTT\n\n"
        "00:01.000 --> 00:02.000\n"
        "repeat\n"
        "\n"
        "00:02.500 --> 00:03.500\n"
        "repeat\n"
        "<00:00:02.700>new\n",
    )
    rolled = load_subtitles(path, DURATION, rolling_vtt=True)
    assert [s.text for s in rolled] == ["repeat", "repeat new"]


def test_rolling_vtt_same_time_conflict_kept(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "conflict.vtt",
        "WEBVTT\n\n"
        "00:01.000 --> 00:02.000\n"
        "alpha\n"
        "\n"
        "00:01.000 --> 00:02.000\n"
        "beta\n",
    )
    with pytest.raises(SubtitleError):
        load_subtitles(path, DURATION, rolling_vtt=True)


def test_rolling_vtt_duplicate_tail_key_keeps_text(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "tailkey.vtt",
        "WEBVTT\n\n"
        "00:50.000 --> 00:52.000\n"
        "shared first\n"
        "<00:00:51.000>prev tail\n"
        "\n"
        "00:52.000 --> 01:00.100\n"
        "prev tail\n"
        "<00:00:53.000>new one\n"
        "\n"
        "00:52.000 --> 01:00.200\n"
        "prev tail\n"
        "<00:00:53.000>new one\n",
    )
    segments = load_subtitles(path, DURATION, rolling_vtt=True)
    assert [(s.start_ms, s.end_ms, s.text) for s in segments] == [
        (50000, 52000, "shared first prev tail"),
        (52000, 60000, "prev tail new one"),
    ]


def test_rolling_vtt_duplicate_tail_key_conflict(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "tailconflict.vtt",
        "WEBVTT\n\n"
        "00:50.000 --> 00:52.000\n"
        "shared first\n"
        "<00:00:51.000>prev tail\n"
        "\n"
        "00:52.000 --> 01:00.100\n"
        "prev tail\n"
        "<00:00:53.000>new one\n"
        "\n"
        "00:52.000 --> 01:00.200\n"
        "prev tail\n"
        "<00:00:54.000>new two\n",
    )
    with pytest.raises(SubtitleError):
        load_subtitles(path, DURATION, rolling_vtt=True)


def test_rolling_vtt_rejects_srt(tmp_path: Path) -> None:
    path = _write(tmp_path, "plain.srt", "1\n00:00:01,000 --> 00:00:02,000\nHi\n")
    with pytest.raises(SubtitleError, match="WebVTT"):
        load_subtitles(path, DURATION, rolling_vtt=True)


def test_vtt_yt_dlp_header_lines_skipped(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "ytdlp.vtt",
        "WEBVTT\n"
        "Kind: captions\n"
        "Language: en\n"
        "\n"
        "00:01.000 --> 00:02.000\n"
        "Hello\n"
        "\n"
        "00:02.000 --> 00:03.000\n"
        "world\n",
    )
    segments = load_subtitles(path, DURATION)
    assert [(s.start_ms, s.end_ms, s.text) for s in segments] == [
        (1000, 2000, "Hello"),
        (2000, 3000, "world"),
    ]


def test_vtt_header_without_blank_line_before_cue(tmp_path: Path) -> None:
    path = _write(
        tmp_path,
        "noblank.vtt",
        "WEBVTT\n"
        "Kind: captions\n"
        "Language: en\n"
        "00:01.000 --> 00:02.000\n"
        "Direct cue\n",
    )
    (segment,) = load_subtitles(path, DURATION)
    assert (segment.start_ms, segment.end_ms, segment.text) == (1000, 2000, "Direct cue")


def test_rolling_vtt_yt_dlp_full_shape(tmp_path: Path) -> None:
    """yt-dlp auto-caption shape: header lines, whitespace placeholders,
    <c>-wrapped inline timestamps and a 10ms single-line transition cue."""
    path = _write(
        tmp_path,
        "auto.vtt",
        "WEBVTT\n"
        "Kind: captions\n"
        "Language: en\n"
        "\n"
        "00:00:00.000 --> 00:00:02.000\n"
        " \n"
        "<c>Hello </c><00:00:00.500><c>world</c>\n"
        "\n"
        "00:00:02.000 --> 00:00:04.000\n"
        "Hello world\n"
        "<00:00:02.300><c>this is</c>\n"
        "\n"
        "00:00:03.990 --> 00:00:04.000\n"
        "this is\n"
        "\n"
        "00:00:04.000 --> 00:00:06.000\n"
        "this is\n"
        "<00:00:04.200><c>a test</c>\n",
    )
    plain = load_subtitles(path, DURATION)
    assert [s.text for s in plain] == [
        "Hello world",
        "Hello world this is",
        "this is",
        "this is a test",
    ]
    rolled = load_subtitles(path, DURATION, rolling_vtt=True)
    assert [(s.start_ms, s.end_ms, s.text) for s in rolled] == [
        (0, 2000, "Hello world"),
        (2000, 4000, "this is"),  # 10ms transition cue merged, not trimmed
        (4000, 6000, "a test"),
    ]
