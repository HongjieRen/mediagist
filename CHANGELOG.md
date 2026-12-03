# Changelog

## 3.0.0rc2 (2026-12-03)

### Changed

- **Renamed from `mediagist` to `reelbind`.** Package, CLI (`reelbind`), config file (`~/.reelbind.toml`), user config directory (`~/.config/reelbind/`), environment variables (`REELBIND_API_KEY`, `REELBIND_VISION_BIN`, `REELBIND_SERVER_PY`), workspace jobs directory (`.reelbind/`), API token header (`X-Reelbind-Token`), browser storage key (`reelbind.lang`), and Markdown export tag (`reelbind`) all use the new name without legacy fallbacks.
- **`auto` speech recognition now prefers Whisper turbo for Chinese as well.** Because
  `course2md` (Qwen3-ASR) timestamp accuracy has not been benchmarked, `auto` uses
  Whisper turbo (with Chinese anti-hallucination settings) whenever a local Whisper
  backend is installed, and falls back to `course2md` only when Whisper is absent.
  `--asr course2md` remains available as a manual option.

### Fixes

- **Bookmarks show in the reading view of projects without slides.** Before, a
  project with a transcript but no frames lost its stars and bookmark notes there.
  The reading rules are now `reading-6`, so saved reading views are rebuilt once.

## 3.0.0rc1 (2026-12-02)

First public pre-release. It runs on macOS, Linux and Windows, and its interface is
in Chinese and English. Versions before 3.0 were developed privately and never
published.

### Breaking changes

- **SenseVoice is removed.** This removes the `asr-zh` extra, `mediagist models
  download`, `mediagist transcribe --model-dir` and the `[sensevoice]` config section.
  An old config file that still has `[sensevoice]` is read without error and the
  section is ignored. `provider = "sensevoice"` now stops with a message that points
  to the replacements.
- **New `auto` speech rule.**
  - Chinese uses course2md (Qwen3-ASR) when it is installed, otherwise Whisper turbo
    with settings that reduce hallucination.
  - Other languages use Whisper turbo.
  - With `language = "auto"`, a 30-second sample decides the language first.
  - Projects made by 2.x still open and read as before. Running the pipeline again
    on one redoes every stage, because each stage's fingerprint includes the version.
- **Models are no longer downloaded silently.** This covers the Whisper, course2md
  and PaddleOCR models. The CLI asks before the first download (`--yes` skips the question, and non-interactive runs must pass it). The
  workspace waits for you to click "download and continue".
- **The workspace import defaults to the `slides` profile**, as the CLI already did.
- **Program logos are no longer ignored by default.** OCR lines that are never used
  as titles now come from a short built-in list plus `[ocr].ignore_lines`. The
  program-specific entries were removed; add them to `ignore_lines` if your material
  needs them.

### Speech recognition

- New `course2md` provider: runs the course2md CLI (3.x) once on the whole video and
  keeps its speech timeline.
- Whisper turbo uses MLX on Apple Silicon and faster-whisper (`large-v3-turbo`) on
  Linux and Windows. The `asr` extra installs the right one for your platform.
- faster-whisper gets its audio decoded by ffmpeg rather than PyAV, which broke it
  on PyAV 15 and later.
- Download source setting: Hugging Face or hf-mirror.com. `HF_ENDPOINT` takes
  precedence.
- The detected language is saved with the project, so re-running a finished
  project does not load Whisper again just to detect it.

### One pipeline, two entry points

- **`mediagist run VIDEO`** runs the whole pipeline in one command and resumes
  finished stages: process, transcript (speech, subtitles or none), OCR, notes,
  exports and verify. The workspace import runs the same pipeline.
- `knowledge` inherits the project's saved settings.
- `mediagist revisions add|delete|replace|undo-batch` rebuild evidence notes and
  exports afterwards, as the workspace does. Semantic notes are only reported as
  out of date.
- `transcribe` and `ocr` refresh the reading view.

### Workspace

- **Settings page.** Covers profile, speech engine and language, Whisper model,
  course2md, OCR engine, download source and experimental cloud notes. A pasted API
  key is stored only in `secrets.toml` in your user config folder (mode 0600 on
  macOS/Linux).
- **Re-run on an existing project.** Re-run speech recognition (another engine,
  another language, or a subtitle file) or OCR. Saved revisions are kept.
- **Automatic refresh.** Evidence notes rebuild automatically after an edit.
  Semantic notes are only marked out of date.
- **Semantic notes are kept.** Re-running speech recognition or OCR keeps them,
  marks them out of date and refreshes the reading view. The model is called again
  only when you ask to rebuild. Whenever they are replaced, a copy goes to
  `backups/`.
- **Job warnings.** Warnings such as "no OCR engine installed" now appear on the
  job.
- **First-run checks.** These are the same checks as `mediagist doctor`, with
  install hints.
- **Retry.** Failed and cancelled jobs can be retried.
- **Errors.** Errors appear as notices instead of browser alerts.
- **course2md note list fixed.** The list was always empty.

### Languages

- The workspace and the offline pages are in Chinese or English. They follow the
  browser language, and an EN/中文 button switches between them.
- Exported notes (`notes.md`, `reading.md`, `index.html`, `reading.html`) are
  labelled in the language of the material. Fallback titles for slides without an
  OCR title follow it too (`Frame 00:00:08` for an English lecture). Content is
  never translated.

### Platforms and project

- **PaddleOCR threads.** PaddleOCR never uses more threads than there are CPUs. Its
  default of 10 crashed on a 4-core ARM Linux machine.
- **Python 3.14.** PaddlePaddle has no 3.14 wheels yet, so on 3.14 the `ocr` extra
  installs nothing instead of failing the install, and `doctor` says to use Python
  3.13 for PaddleOCR.
- **Windows portability.** Stored paths use `/` on every platform, and subprocess
  output is decoded as UTF-8.
- **CI.** GitHub Actions runs lint, type checks for every platform and tests on
  macOS, Linux and Windows (Python 3.10 and 3.13), plus the workspace browser
  regression.
- **Documentation.** Adds the English README, the Chinese README (`README.zh-CN.md`),
  CONTRIBUTING, NOTICE, an MIT license and package metadata.
- **Development records.** Development acceptance and evaluation records moved to
  `docs/dev/`.

### Known limitations

- Acceptance for 3.0 has not been done: it covers three kinds of Chinese lecture and
  one English lecture.
- Semantic (model-written) notes are experimental and have not been checked by a
  human.
- The timestamp accuracy of Qwen3-ASR has not been measured yet.
- Clean installs with real speech and OCR models have been tested from a wheel on
  macOS (Apple Silicon) and Linux (ARM); Windows and PyPI installs have not been
  tested yet.
