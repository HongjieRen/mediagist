"""Versioned data contracts for evidence, transcripts, knowledge and run state.

The contracts deliberately keep four things separate:

* source facts (``SourceInfo``),
* machine recognition output (``Transcript`` / OCR),
* derived knowledge (``KnowledgePackage``),
* processing state (``RunState``).

A derived object must point back to evidence.  Keeping the layers apart makes it
possible to correct a recognition mistake without silently rewriting history.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

SCHEMA_VERSION = 2

Origin = Literal["source", "model", "user", "structure"]
Severity = Literal["info", "warning", "error"]
StageStatus = Literal["pending", "running", "complete", "failed", "skipped"]
RelationType = Literal[
    "part_of",
    "solves",
    "steps_to",
    "supports",
    "limits",
    "contrasts",
    "example_of",
    "related",
]
UnitType = Literal[
    "question",
    "concept",
    "claim",
    "mechanism",
    "method",
    "example",
    "evidence",
    "condition",
    "source_section",
]


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class Model(BaseModel):
    model_config = ConfigDict(extra="ignore")


class Interval(Model):
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)

    @model_validator(mode="after")
    def _ordered(self) -> "Interval":
        if self.end_ms <= self.start_ms:
            raise ValueError(f"end_ms must be greater than start_ms: {self.start_ms}..{self.end_ms}")
        return self


class SourceInfo(Model):
    path: str
    size_bytes: int = Field(ge=0)
    mtime_ns: int = Field(ge=0)
    content_hash: str = Field(min_length=16)
    duration_ms: int = Field(ge=0)
    video_start_ms: int | None = None
    audio_start_ms: int | None = None
    format_start_ms: int = 0
    has_video: bool = True
    has_audio: bool = True


class QualityIssue(Model):
    code: str
    message: str
    severity: Severity = "warning"
    ref: str | None = None


class AudioInfo(Model):
    file: str
    duration_ms: int = Field(ge=0)
    sample_rate: int = Field(gt=0)
    bitrate: str
    speech_intervals: list[Interval] = Field(default_factory=list)
    silence_intervals: list[Interval] = Field(default_factory=list)
    speech_ratio: float = Field(default=0.0, ge=0.0, le=1.0)
    method: str = "ffmpeg-silencedetect"


class SlideOccurrence(Model):
    ts_ms: int = Field(ge=0)
    thumbnail: str


class SlideInfo(Model):
    slide_id: str
    file: str
    ts_ms: int = Field(ge=0)
    occurrences: list[SlideOccurrence] = Field(default_factory=list)
    ocr_file: str | None = None
    status: Literal["ok", "missing", "filtered"] = "ok"


class EvidenceManifest(Model):
    schema_version: int = SCHEMA_VERSION
    generated_at: str = Field(default_factory=utc_now)
    source: SourceInfo
    audio: AudioInfo | None = None
    slides: list[SlideInfo] = Field(default_factory=list)
    stats: dict[str, int] = Field(default_factory=dict)
    quality: list[QualityIssue] = Field(default_factory=list)
    config: dict = Field(default_factory=dict)

    @property
    def duration_ms(self) -> int:
        return self.source.duration_ms

    def errors(self) -> list[QualityIssue]:
        return [issue for issue in self.quality if issue.severity == "error"]


class OutputArtifact(Model):
    path: str
    size_bytes: int = Field(ge=0)
    mtime_ns: int = Field(ge=0)
    content_hash: str | None = None


class StageState(Model):
    status: StageStatus = "pending"
    fingerprint: str = ""
    started_at: str | None = None
    finished_at: str | None = None
    outputs: list[OutputArtifact] = Field(default_factory=list)
    error: str | None = None
    warnings: list[str] = Field(default_factory=list)


class RunState(Model):
    """``run.json``.  Unknown keys are kept and written back: the desktop app
    stores project metadata here too (``title``, ``profile``, ``created_at``,
    ``author``, ``origin_url``; see docs/dev/PROJECT_FORMAT.md)."""

    model_config = ConfigDict(extra="allow")

    schema_version: int = SCHEMA_VERSION
    source: SourceInfo
    config_hash: str
    stages: dict[str, StageState] = Field(default_factory=dict)
    updated_at: str = Field(default_factory=utc_now)


class Word(Model):
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    text: str


class TranscriptSegment(Model):
    id: str
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    text: str
    words: list[Word] = Field(default_factory=list)
    original_text: str | None = None
    revision_note: str | None = None

    @model_validator(mode="after")
    def _ordered(self) -> "TranscriptSegment":
        if self.end_ms < self.start_ms:
            raise ValueError(f"segment ends before it starts: {self.id}")
        return self


class Transcript(Model):
    schema_version: int = SCHEMA_VERSION
    generated_at: str = Field(default_factory=utc_now)
    source_hash: str
    provider: str
    model: str
    language: str | None = None
    request_config: dict = Field(default_factory=dict)
    segments: list[TranscriptSegment] = Field(default_factory=list)
    quality: list[QualityIssue] = Field(default_factory=list)

    @property
    def text(self) -> str:
        return "".join(segment.text for segment in self.segments)


class EvidenceRef(Model):
    kind: Literal["transcript", "slide", "source_span", "user_note"]
    ref_id: str
    start_ms: int | None = Field(default=None, ge=0)
    end_ms: int | None = Field(default=None, ge=0)
    note: str | None = None
    # Verbatim quote this ref was located from; None for legacy or unquoted refs.
    quote: str | None = None

    @model_validator(mode="after")
    def _range(self) -> "EvidenceRef":
        if self.start_ms is not None and self.end_ms is not None and self.end_ms < self.start_ms:
            raise ValueError(f"evidence range ends before it starts: {self.ref_id}")
        return self


class Overview(Model):
    """Whole-material orientation.  Every claim group must cite evidence."""

    thesis: str
    key_questions: list[str] = Field(default_factory=list)
    takeaways: list[str] = Field(default_factory=list)
    limits: list[str] = Field(default_factory=list)
    evidence: list[EvidenceRef] = Field(default_factory=list)


class ComparisonRow(Model):
    label: str
    values: list[str]


class VisualEdge(Model):
    source: str
    target: str
    label: str | None = None


class Visual(Model):
    """A small, validated diagram.  Text is rendered, never executed."""

    id: str
    chapter_id: str
    kind: Literal["steps", "comparison", "relations"]
    title: str
    steps: list[str] = Field(default_factory=list)
    columns: list[str] = Field(default_factory=list)
    rows: list[ComparisonRow] = Field(default_factory=list)
    nodes: list[str] = Field(default_factory=list)
    edges: list[VisualEdge] = Field(default_factory=list)
    evidence: list[EvidenceRef] = Field(default_factory=list)

    @model_validator(mode="after")
    def _shape(self) -> "Visual":
        if not self.evidence:
            raise ValueError(f"visual {self.id} has no evidence")
        if self.kind == "steps":
            if len(self.steps) < 2 or len(self.steps) > 8:
                raise ValueError(f"visual {self.id} needs 2-8 steps")
            if any(not step.strip() for step in self.steps):
                raise ValueError(f"visual {self.id} steps must not be blank")
        elif self.kind == "comparison":
            if not 2 <= len(self.columns) <= 4:
                raise ValueError(f"visual {self.id} needs 2-4 columns")
            if not 1 <= len(self.rows) <= 12:
                raise ValueError(f"visual {self.id} needs 1-12 rows")
            if any(len(row.values) != len(self.columns) for row in self.rows):
                raise ValueError(f"visual {self.id} row width mismatch")
        else:
            if not 2 <= len(self.nodes) <= 12:
                raise ValueError(f"visual {self.id} needs 2-12 nodes")
            names = set(self.nodes)
            if len(self.edges) > 24:
                raise ValueError(f"visual {self.id} has too many edges")
            if any(
                edge.source not in names or edge.target not in names
                for edge in self.edges
            ):
                raise ValueError(f"visual {self.id} edge points outside nodes")
        return self


class KnowledgeUnit(Model):
    id: str
    key: str = ""
    chapter_id: str
    type: UnitType
    title: str
    summary: str
    detail: str | None = None
    conditions: list[str] = Field(default_factory=list)
    evidence: list[EvidenceRef] = Field(default_factory=list)
    origin: Origin = "source"
    status: Literal["supported", "uncertain", "unsupported"] = "supported"
    user_edited: bool = False
    generated_title: str | None = None
    generated_identity: str | None = None


class Relation(Model):
    id: str
    source_id: str
    target_id: str
    type: RelationType
    evidence: list[EvidenceRef] = Field(default_factory=list)
    origin: Origin = "structure"
    note: str | None = None


class Chapter(Model):
    id: str
    key: str = ""
    title: str
    summary: str | None = None
    start_ms: int = Field(ge=0)
    end_ms: int = Field(ge=0)
    unit_ids: list[str] = Field(default_factory=list)
    title_origin: Literal["source", "slide_ocr", "model", "user", "time_range"] = "time_range"
    generated_title: str | None = None

    @model_validator(mode="after")
    def _ordered(self) -> "Chapter":
        if self.end_ms < self.start_ms:
            raise ValueError(f"chapter ends before it starts: {self.id}")
        return self


class KnowledgePackage(Model):
    schema_version: int = 3
    generated_at: str = Field(default_factory=utc_now)
    source_hash: str
    mode: Literal["skeleton", "enriched"] = "skeleton"
    overview: Overview | None = None
    chapters: list[Chapter] = Field(default_factory=list)
    units: list[KnowledgeUnit] = Field(default_factory=list)
    relations: list[Relation] = Field(default_factory=list)
    visuals: list[Visual] = Field(default_factory=list)
    coverage: dict[str, int] = Field(default_factory=dict)
    usage: dict[str, int] = Field(default_factory=dict)
    generator: dict[str, str] = Field(default_factory=dict)
    quality: list[QualityIssue] = Field(default_factory=list)

    @model_validator(mode="after")
    def _unique_ids(self) -> "KnowledgePackage":
        ids = [chapter.id for chapter in self.chapters]
        ids += [unit.id for unit in self.units]
        ids += [relation.id for relation in self.relations]
        ids += [visual.id for visual in self.visuals]
        if len(ids) != len(set(ids)):
            raise ValueError("duplicate ids in knowledge package")
        return self
