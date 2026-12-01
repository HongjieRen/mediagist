# Contributing

Thanks for your interest in mediagist. Issues and pull requests are welcome, in
English or Chinese (中文也可以).

For questions and open-ended ideas, start a thread in
[Discussions](https://github.com/HongjieRen/mediagist/discussions); keep Issues for bugs
and concrete feature requests.

This is a small project maintained in spare time, so there is no promised response
time. No CLA is needed: by submitting a pull request you agree that your
contribution is licensed under the project's [MIT License](LICENSE).

## Reporting a problem

Please include:

- what you ran (CLI command or workspace steps) and what you expected;
- the output of `mediagist doctor`;
- your OS, Python version and mediagist version;
- for a wrong transcript, OCR result or reading view: the timestamp, and if you can
  share it, a short clip that reproduces it.

Do not attach videos, transcripts or API keys you are not allowed to share. Problems
with installing course2md, Qwen3-ASR, Whisper or PaddleOCR themselves belong with
those projects.

## Development setup

```bash
git clone https://github.com/HongjieRen/mediagist.git
cd mediagist
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -e ".[dev,terms]"
```

ffmpeg must be on `PATH`. No speech or OCR model is needed for the tests.

## Checks

These run in CI on macOS, Linux and Windows; please run them before opening a pull
request:

```bash
ruff check src tests
mypy src/mediagist --ignore-missing-imports
pytest -q --cov=mediagist            # coverage must stay at 80% or above
```

The workspace browser regression needs Playwright:

```bash
python -m pip install playwright
python -m playwright install chromium
python tests/browser_workspace.py --browser chromium
```

## Guidelines

- Keep the evidence contract: anything shown as a note must point at real transcript
  lines or frames, and model output that cannot be traced back is dropped, not shown.
  See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).
- No new network access. Model downloads must ask first; data leaves the machine only
  through the opt-in cloud notes.
- User-facing workspace text goes through `tr()` in `webapp.html`, with an English
  entry in `I18N_EN`. Labels in exported notes and offline pages go through
  `Labels` in `i18n.py`, with an English entry in `EXPORT_EN`; exports are labelled
  in the material's language, and content is never translated. Doctor checks carry
  `label_zh`/`detail_zh`/`hint_zh` for the workspace.
- Add or update tests with each behavior change. Tests must not download models or
  call real model endpoints; use the fakes in `tests/`.
- Keep pull requests focused, and describe what you verified and what you did not.
