# reelbind

Turn a long lecture video into a **concise study handbook you can check and correct**.

[中文说明](https://github.com/HongjieRen/reelbind/blob/main/README.zh-CN.md)

reelbind splits a local video by what is on screen and what is said, and builds a
reading view: each section shows its slide, the transcript under it and the text
read from the slide. Every line keeps a timestamp, so one click takes you back to
that moment in the video. When speech or OCR gets a word wrong, you fix it in place;
your corrections are kept when the notes are rebuilt.

It is built for self-learners turning recorded courses (Chinese or English) into
notes they can trust, rather than a general note-taking app.

- **Local first.** Video, audio and transcripts stay on your machine. Nothing is sent
  anywhere unless you turn on the experimental cloud notes (see [Privacy](#privacy-and-network)).
- **Evidence, not guesses.** Notes point at real transcript lines and real frames.
  Model output that cannot be traced back to the source is dropped, not shown.
- **Correctable.** Revisions are stored by stable identity (source + time), so they
  survive re-transcription and rebuilds; stale ones are flagged, never silently applied.

> **Status: 3.0 pre-release.** The reading view is the main product. Blind
> acceptance for 3.0 passed all 3 tested Chinese material types (`slides`,
> `mixed`, and `lecture`); an English slide lecture has not been human-tested yet.
> Semantic (model-written) notes are **experimental** and have not been checked by
> a human. See [Limitations](#limitations).

## What you get

- **Reading view** (`reading.html`, `reading.md`): sections that follow slide changes,
  the slide image, the spoken text and on-screen text, a search box, playback speed,
  follow-along highlighting, and Obsidian-friendly Markdown. Works offline.
- **Workspace** (`reelbind serve`): import videos, watch progress, read, correct
  transcripts and titles, re-run speech or OCR with another engine, review OCR-based
  term suggestions, bookmark, search across projects and export. Chinese or English
  interface, following your browser.
- **CLI** (`reelbind run`): the same pipeline in one command, resumable.
- **Optional semantic notes** (experimental): a model extracts key points per block,
  each with a verbatim quote that must be found in the cited source text.

## Supported platforms

| Platform | Chinese speech | Other languages | Slide text (OCR) |
|---|---|---|---|
| macOS, Apple Silicon | Whisper turbo (MLX) | Whisper turbo (MLX) | Apple Vision or PaddleOCR |
| Linux, Windows | Whisper turbo (faster-whisper) | Whisper turbo (faster-whisper) | PaddleOCR |
| macOS, Intel | should work, untested | | |

Optional: `course2md` (Qwen3-ASR) can be selected manually with `--asr course2md` (on Linux and Windows it also needs `llama-server`, and that setup is not supported by this project). Its timestamp accuracy has not been benchmarked.

How each platform has been tested: macOS on real lectures; Linux with a clean install
and real Whisper and PaddleOCR runs (ARM, Python 3.13); Windows only by the automated
tests in CI, never by hand.

Python 3.10 or newer and [ffmpeg](https://ffmpeg.org) are required.

## Install

```bash
pipx install "reelbind[asr,ocr]"      # or: uv tool install "reelbind[asr,ocr]"
```

Until 3.0.0 is out, add `--pip-args=--pre` to pipx (or `--prerelease=allow` to uv)
to get the release candidate, or install from a clone: `pipx install ".[asr,ocr]"`.

Extras: `asr` installs Whisper turbo (MLX on Apple Silicon, faster-whisper elsewhere),
`ocr` installs PaddleOCR, `terms` adds pinyin-based term suggestions. Without `asr`
you can still import subtitle files; without `ocr` (and off macOS) slides are kept
as images only. PaddleOCR has no Python 3.14 build yet: on 3.14 the `ocr` extra
installs nothing, so use Python 3.13 for it (`pipx install --python python3.13 ...`).

ffmpeg:

```bash
brew install ffmpeg           # macOS
sudo apt install ffmpeg       # Debian/Ubuntu
winget install ffmpeg         # Windows
```

Optional on macOS (only needed if you choose `--asr course2md`):

```bash
brew install mizorewww/tap/course2md
course2md models prepare
```

Then check what is ready:

```bash
reelbind doctor
```

## Quick start

**Workspace** (recommended):

```bash
reelbind serve --root ~/study
```

Your browser opens the workspace. Enter the path of a local video, pick the preset
(`slides` for courses, `talk` for interviews), and start. The first run shows the
same checks as `reelbind doctor`, with install hints.

**Command line:**

```bash
reelbind run lecture.mp4                       # writes lecture_reelbind/
reelbind run lecture.mp4 --subtitles lecture.srt
reelbind run lecture.mp4 --asr whisper --language en
```

Open `lecture_reelbind/knowledge/reading.html` in a browser. Re-running the same
command reuses finished stages.

Only local files are accepted. To process an online course, download it first, for
example with [course2md](https://github.com/mizorewww/course2md) or yt-dlp, and
respect the site's terms.

## Privacy and network

reelbind does not collect usage data and makes no network requests except:

1. **Model downloads, after you agree.** Speech models (Whisper turbo is about 1.6 GB,
   from Hugging Face) and PaddleOCR models (about 200 MB, when the `ocr` extra is
   installed) are downloaded on first use only after you agree. The CLI asks first
   (`--yes` skips the question); the workspace shows the size and source and waits for
   you to click "download and continue". You can choose hf-mirror.com in Settings for
   Hugging Face downloads; the `HF_ENDPOINT` environment variable takes precedence.
2. **Cloud notes, if you turn them on.** With a cloud backend configured and
   `--enrich` (or "Model builds chapters") selected, the transcript and on-screen
   text are sent to the provider you entered; in `multimodal` mode, key-frame
   screenshots are sent too. It is off by default.

An API key pasted in Settings is stored only in `secrets.toml` in your user config
folder (`~/.config/reelbind/` on macOS/Linux, `%APPDATA%\reelbind\` on Windows;
file mode 0600 on macOS/Linux), and never written into projects, exports or logs. You can use
an environment variable (default `REELBIND_API_KEY`) instead.

The workspace listens on 127.0.0.1 only, and every write needs the token printed
when it starts.

## Correcting mistakes

In the workspace, click **Revise** next to any transcript line or note title. From
the command line:

```bash
reelbind revisions list out/
reelbind revisions replace out/ --find "misheard" --replace "correct" --dry-run
reelbind revisions delete out/ --id <id>
```

Edits to evidence notes trigger an automatic rebuild. Semantic notes are only marked
out of date, so the model is never called again without you asking.

`reelbind terms suggest out/` (needs the `terms` extra) proposes corrections where a
word in the transcript sounds the same as a word on the slide. Nothing changes until
you accept a suggestion.

## Command reference

```bash
reelbind run VIDEO [-o OUT] [--asr auto|course2md|whisper|none] [--language zh|en|auto]
                    [--subtitles FILE] [--ocr/--no-ocr] [--profile slides|talk] [--enrich] [--yes]
reelbind serve [--root DIR] [--course2md-root DIR]
reelbind doctor                 # what is installed, what is missing, how to fix it
reelbind models status          # speech engines available (downloads nothing)

# Individual stages, for re-running one of them:
reelbind process VIDEO -o OUT
reelbind transcribe OUT [--provider ...] [--from-subtitles FILE]
reelbind ocr OUT [--reading-hd] [--provider vision|paddleocr]
reelbind knowledge OUT [--enrich]
reelbind export OUT [--reading-only]
reelbind verify OUT
reelbind import course2md NOTE_DIR --media VIDEO -o OUT
```

Settings live in `~/.reelbind.toml` (or the file passed with `-c`); see
[config.example.toml](https://github.com/HongjieRen/reelbind/blob/main/config.example.toml). The workspace Settings page edits the
same file.

## Semantic notes (experimental)

Any OpenAI-compatible endpoint works, local or cloud:

```toml
[enrich]
backend = "cloud"                         # none | local | cloud
base_url = "https://api.example.com/v1"
model = "your-model"
api_key_env = "REELBIND_API_KEY"
input_mode = "text"                       # text | multimodal (adds key frames)
```

The model may only cite the evidence blocks it was given, and each point needs a
verbatim quote that is found in that block's text; points that fail this are dropped
and logged under `enrich/`. A found quote shows the source supports the wording, not
that the summary is right. Only the Kimi preset has been run end to end; local 7B–32B
models did not pass the quality bar.

## Limitations

- **Acceptance is partial.** Blind acceptance for 3.0 passed all 3 tested Chinese
  material types (pure slide course, speaker + slide mixed talk, and dense lecture);
  an English slide lecture and term-closure verification were not tested. A frozen
  replay has 34 known missing images, guarded so it cannot get worse.
- **Slide deduplication edge cases.** Small moving overlays (such as a corner
  lecturer webcam) can cause the same slide to emit multiple thumbnails, and
  progressive bullet-by-bullet slide animations are kept as separate frames rather
  than merged into the final state.
- **Semantic notes are unverified.** No human has checked their content quality yet.
- **Speech recognition defaults to Whisper turbo** on all platforms (using
  anti-hallucination settings for Chinese). `course2md` (Qwen3-ASR) is available as a
  manual option (`--asr course2md`) and as a fallback if Whisper is not installed; its
  timestamp accuracy has not been benchmarked. Language detection samples about 30 seconds;
  set `--language` for videos with long silent intros.
- **Not included:** speaker diarization, fact checking, multi-video knowledge bases,
  collaboration, URL input.

## Credits

- [course2md](https://github.com/mizorewww/course2md) (MIT) runs Qwen3-ASR for Chinese
  speech and produces the timelines `reelbind import course2md` reads.
- [Qwen3-ASR](https://github.com/QwenLM) by the Qwen team, used through course2md.
- [Whisper](https://github.com/openai/whisper), [MLX Whisper](https://github.com/ml-explore/mlx-examples)
  and [faster-whisper](https://github.com/SYSTRAN/faster-whisper).
- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) and Apple Vision for slide text.

reelbind does not redistribute any of their binaries or models; they are installed
from their own sources under their own licenses. Please report install problems with
them upstream. Details are in [NOTICE](https://github.com/HongjieRen/reelbind/blob/main/NOTICE).

## Feedback and discussion

Using reelbind on your own courses? Questions, ideas and stories about what worked
(or didn't) are very welcome, in English or Chinese:

- [Discussions](https://github.com/HongjieRen/reelbind/discussions): questions, usage tips, ideas, showing what you made.
- [Issues](https://github.com/HongjieRen/reelbind/issues): bugs and concrete feature requests. Please include the output
  of `reelbind doctor`.

## Contributing and license

Issues and pull requests are welcome; see [CONTRIBUTING.md](https://github.com/HongjieRen/reelbind/blob/main/CONTRIBUTING.md).
Design notes are in [docs/ARCHITECTURE.md](https://github.com/HongjieRen/reelbind/blob/main/docs/ARCHITECTURE.md).

MIT License, see [LICENSE](https://github.com/HongjieRen/reelbind/blob/main/LICENSE).
