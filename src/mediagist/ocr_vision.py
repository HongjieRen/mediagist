"""macOS Apple Vision OCR provider using a cached Swift CLI helper.

Uses macOS ``Vision`` (``VNRecognizeTextRequest``) via ``/usr/bin/swiftc`` with
zero Python package dependencies and zero network access.  The compiled helper
runs in a persistent ``--stdin`` worker mode so batch OCR does not pay process
startup overhead per image.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from pathlib import Path

from .ocr import OcrError

_SWIFT_SOURCE = r"""import Foundation
import ImageIO
import Vision

func mappedLanguages(_ raw: String) -> [String] {
    let key = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    switch key {
    case "ch", "zh", "zh-hans", "zh_cn", "chinese", "auto", "":
        return ["zh-Hans", "zh-Hant", "en-US"]
    case "zh-hant", "zh_tw", "cht":
        return ["zh-Hant", "zh-Hans", "en-US"]
    case "en", "english":
        return ["en-US"]
    case "ja", "japanese":
        return ["ja-JP", "en-US"]
    case "ko", "korean":
        return ["ko-KR", "en-US"]
    default:
        return ["zh-Hans", "en-US"]
    }
}

struct OcrLine: Encodable {
    let text: String
    let score: Double
    let box: [[Int]]
}

struct OcrResponse: Encodable {
    let ok: Bool
    let lines: [OcrLine]
    let error: String?
}

func recognize(path: String, languages: [String]) -> OcrResponse {
    let url = URL(fileURLWithPath: path)
    guard let source = CGImageSourceCreateWithURL(url as CFURL, nil),
          let cgImage = CGImageSourceCreateImageAtIndex(source, 0, nil) else {
        return OcrResponse(ok: false, lines: [], error: "failed to load image: \(path)")
    }

    let width = Double(cgImage.width)
    let height = Double(cgImage.height)
    var lines: [OcrLine] = []
    var reqError: Error?

    let request = VNRecognizeTextRequest { request, error in
        if let error = error {
            reqError = error
            return
        }
        guard let observations = request.results as? [VNRecognizedTextObservation] else {
            return
        }
        for obs in observations {
            guard let candidate = obs.topCandidates(1).first else { continue }
            let text = candidate.string.trimmingCharacters(in: .whitespacesAndNewlines)
            if text.isEmpty { continue }
            let bb = obs.boundingBox
            let x1 = Int((bb.origin.x * width).rounded())
            let x2 = Int(((bb.origin.x + bb.size.width) * width).rounded())
            let y1 = Int(((1.0 - (bb.origin.y + bb.size.height)) * height).rounded())
            let y2 = Int(((1.0 - bb.origin.y) * height).rounded())
            let box = [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
            let score = (Double(candidate.confidence) * 10000.0).rounded() / 10000.0
            lines.append(OcrLine(text: text, score: score, box: box))
        }
    }
    request.recognitionLevel = .accurate
    request.usesLanguageCorrection = true
    request.recognitionLanguages = languages

    let handler = VNImageRequestHandler(cgImage: cgImage, orientation: .up, options: [:])
    do {
        try handler.perform([request])
    } catch {
        return OcrResponse(ok: false, lines: [], error: error.localizedDescription)
    }
    if let err = reqError {
        return OcrResponse(ok: false, lines: [], error: err.localizedDescription)
    }

    lines.sort { a, b in
        let ay = a.box[0][1]
        let by = b.box[0][1]
        if abs(ay - by) > 8 {
            return ay < by
        }
        return a.box[0][0] < b.box[0][0]
    }
    return OcrResponse(ok: true, lines: lines, error: nil)
}

func emit(_ response: OcrResponse, encoder: JSONEncoder) {
    if let data = try? encoder.encode(response),
       let text = String(data: data, encoding: .utf8) {
        print(text)
    } else {
        print("{\"ok\":false,\"lines\":[],\"error\":\"json encoding failed\"}")
    }
    fflush(stdout)
}

var lang = "ch"
var useStdin = false
var paths: [String] = []
var idx = 1
let args = CommandLine.arguments
while idx < args.count {
    let arg = args[idx]
    if arg == "--lang", idx + 1 < args.count {
        lang = args[idx + 1]
        idx += 2
    } else if arg == "--stdin" {
        useStdin = true
        idx += 1
    } else {
        paths.append(arg)
        idx += 1
    }
}

let languages = mappedLanguages(lang)
let encoder = JSONEncoder()

if useStdin {
    while let rawLine = readLine(strippingNewline: true) {
        let trimmed = rawLine.trimmingCharacters(in: .whitespacesAndNewlines)
        if trimmed.isEmpty { continue }
        autoreleasepool {
            emit(recognize(path: trimmed, languages: languages), encoder: encoder)
        }
    }
} else {
    for path in paths {
        autoreleasepool {
            emit(recognize(path: path, languages: languages), encoder: encoder)
        }
    }
}
"""

_COMPILE_LOCK = threading.Lock()


def _source_digest() -> str:
    return hashlib.sha256(_SWIFT_SOURCE.encode("utf-8")).hexdigest()[:12]


def _default_cache_dir() -> Path:
    candidates = [
        Path.home() / ".cache" / "mediagist",
        Path(tempfile.gettempdir()) / "mediagist",
    ]
    for directory in candidates:
        try:
            directory.mkdir(parents=True, exist_ok=True)
            if os.access(directory, os.W_OK):
                return directory
        except OSError:
            continue
    return Path(tempfile.gettempdir())


def vision_binary_path() -> Path:
    override = os.environ.get("MEDIAGIST_VISION_BIN", "").strip()
    if override:
        return Path(override).expanduser()
    return _default_cache_dir() / f"vision-ocr-{_source_digest()}"


def vision_available() -> bool:
    if sys.platform != "darwin":
        return False
    override = os.environ.get("MEDIAGIST_VISION_BIN", "").strip()
    if override and os.access(Path(override).expanduser(), os.X_OK):
        return True
    binary = vision_binary_path()
    if os.access(binary, os.X_OK):
        return True
    return shutil.which("swiftc") is not None


def vision_status() -> dict[str, object]:
    binary = vision_binary_path()
    swiftc = shutil.which("swiftc")
    return {
        "platform": sys.platform,
        "swiftc": swiftc,
        "binary": str(binary),
        "binary_cached": os.access(binary, os.X_OK),
        "available": vision_available(),
    }


def ensure_vision_binary() -> Path:
    """Return the compiled Vision OCR helper binary, compiling once if needed."""
    if sys.platform != "darwin":
        raise OcrError("Apple Vision OCR is only supported on macOS")
    target = vision_binary_path()
    if os.access(target, os.X_OK):
        return target
    swiftc = shutil.which("swiftc")
    if swiftc is None:
        raise OcrError("Apple Vision OCR requires Xcode Command Line Tools (swiftc)")

    with _COMPILE_LOCK:
        if os.access(target, os.X_OK):
            return target
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=target.parent) as tmp_dir:
            tmp_root = Path(tmp_dir)
            src_path = tmp_root / "vision_ocr.swift"
            bin_path = tmp_root / "vision_ocr"
            src_path.write_text(_SWIFT_SOURCE, encoding="utf-8")
            proc = subprocess.run(
                [
                    swiftc,
                    "-O",
                    "-framework",
                    "Vision",
                    "-framework",
                    "ImageIO",
                    "-framework",
                    "Foundation",
                    str(src_path),
                    "-o",
                    str(bin_path),
                ],
                capture_output=True,
                text=True, encoding="utf-8", errors="replace",
            )
            if proc.returncode != 0:
                detail = " | ".join((proc.stderr or proc.stdout or "").strip().splitlines()[-5:])
                raise OcrError(f"failed to compile Apple Vision helper: {detail}")
            os.chmod(bin_path, 0o755)
            os.replace(bin_path, target)
    return target


class AppleVisionOcrProvider:
    """macOS Apple Vision OCR provider implementing the ``OcrProvider`` protocol."""

    name = "apple-vision"

    def __init__(self, lang: str = "ch") -> None:
        self._proc: subprocess.Popen[str] | None = None
        self._lock = threading.Lock()
        # Declared before the platform check: off macOS, mypy treats the rest as unreachable.
        self.lang: str = lang
        self.options: dict[str, object] = {}
        self._binary: Path
        if sys.platform != "darwin":
            raise OcrError("Apple Vision OCR is only supported on macOS")
        self._binary = ensure_vision_binary()

    def _ensure_worker(self) -> subprocess.Popen[str]:
        if self._proc is None or self._proc.poll() is not None:
            self._proc = subprocess.Popen(
                [str(self._binary), "--lang", self.lang, "--stdin"],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True, encoding="utf-8", errors="replace",
                bufsize=1,
            )
        return self._proc

    def _query_worker(self, path: Path) -> str:
        proc = self._ensure_worker()
        assert proc.stdin is not None and proc.stdout is not None
        proc.stdin.write(f"{path}\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            stderr = ""
            if proc.stderr is not None and proc.poll() is not None:
                stderr = proc.stderr.read().strip()
            self.close()
            raise OcrError(f"Apple Vision worker exited unexpectedly: {stderr or 'no output'}")
        return line

    def read(self, path: Path) -> list[dict]:
        with self._lock:
            try:
                raw_line = self._query_worker(path)
            except OcrError:
                # Retry once on a fresh worker process in case the helper crashed.
                self.close()
                raw_line = self._query_worker(path)
        try:
            payload = json.loads(raw_line)
        except json.JSONDecodeError as exc:
            raise OcrError(f"invalid Apple Vision output: {exc}") from exc
        if not isinstance(payload, dict) or not payload.get("ok"):
            raise OcrError(str(payload.get("error") if isinstance(payload, dict) else "Vision OCR failed"))
        lines = payload.get("lines") or []
        return [
            {
                "text": str(item.get("text", "")).strip(),
                "score": item.get("score"),
                "box": item.get("box"),
            }
            for item in lines
            if isinstance(item, dict) and str(item.get("text", "")).strip()
        ]

    def close(self) -> None:
        proc = self._proc
        self._proc = None
        if proc is None:
            return
        try:
            if proc.stdin is not None:
                proc.stdin.close()
        except OSError:
            pass
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=2)
        except OSError:
            pass

    def __del__(self) -> None:
        self.close()
