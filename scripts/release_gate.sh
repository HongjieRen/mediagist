#!/bin/sh
# Release gate: run from repo root on the clean commit to be tagged:
#   sh scripts/release_gate.sh [tag]
# Env overrides: PY=.venv/bin/python  CHROME_PY=python3
# Runs every step even if one fails; exits non-zero if any step fails.
set -u

PY="${PY:-.venv/bin/python}"
CHROME_PY="${CHROME_PY:-python3}"
VERSION="$("$PY" -c "import tomllib; print(tomllib.load(open('pyproject.toml', 'rb'))['project']['version'])" 2>/dev/null || echo "unknown")"
TAG="${1:-v${VERSION}}"
OUT=".work/release-gate/${TAG}"

rm -rf "$OUT"
mkdir -p "$OUT"
SUM="$OUT/summary.txt"

if [ -n "$(git status --porcelain)" ]; then
  echo "working tree not clean; commit first" | tee "$SUM"
  git status --short >> "$SUM"
  exit 2
fi

HEAD="$(git rev-parse HEAD)"
{
  echo "tag $TAG"
  echo "version $VERSION"
  echo "head $HEAD"
  echo "describe $(git describe --tags --always)"
  echo "python $("$PY" -V 2>&1)"
  echo "chrome_py $("$CHROME_PY" -V 2>&1)"
  date
} > "$SUM"

FAILED=0
step() {
  name="$1"
  shift
  start="$(date +%s)"
  "$@" > "$OUT/$name.log" 2>&1
  code="$?"
  echo "$name exit=$code seconds=$(( $(date +%s) - start ))" | tee -a "$SUM"
  if [ "$code" -ne 0 ]; then
    FAILED=1
  fi
}

step ruff    "$PY" -m ruff check src tests
step mypy    "$PY" -m mypy src/mediagist --ignore-missing-imports
step pytest  "$PY" -m pytest -q --cov=mediagist --cov-report=term
step chrome  "$CHROME_PY" tests/browser_workspace.py --browser chrome
step replay  "$PY" -c "
import json, subprocess, sys
p = subprocess.run([sys.executable, '-B', 'tests/replay_reading_cases.py', '--archive-root', '.work/evidence-reading.zi7dDe/acceptance'], capture_output=True, text=True)
if p.returncode == 2:
    print(p.stdout); print(p.stderr, file=sys.stderr); sys.exit(2)
data = json.loads(p.stdout)
unexpected = sum(len(w.get('unexpected', [])) for proj in data.get('projects', {}).values() for w in proj)
missing = sum(len(w.get('missing', [])) for proj in data.get('projects', {}).values() for w in proj)
errs = data.get('structural_errors', [])
print(f'windows={data.get(\"summary\", {}).get(\"windows\")} unexpected={unexpected} missing={missing} structural_errors={len(errs)}')
if errs or unexpected > 0:
    print(p.stdout); sys.exit(1)
"

WHEEL="dist/mediagist-${VERSION}-py3-none-any.whl"
rm -f "$WHEEL"
step wheel   "$PY" -m pip wheel --no-deps --no-build-isolation -w dist .
if [ -f "$WHEEL" ]; then
  echo "wheel $(shasum -a 256 "$WHEEL")" | tee -a "$SUM"
fi

tail -3 "$OUT/pytest.log" | tee -a "$SUM"
grep -E "^TOTAL" "$OUT/pytest.log" | tee -a "$SUM" || true

if [ "$(git rev-parse HEAD)" != "$HEAD" ] || [ -n "$(git status --porcelain)" ]; then
  echo "WARNING: HEAD or tracked/untracked files changed during the gate" | tee -a "$SUM"
  git status --short >> "$SUM"
  FAILED=1
else
  echo "tree unchanged" | tee -a "$SUM"
fi

echo "summary: $SUM"
exit "$FAILED"
