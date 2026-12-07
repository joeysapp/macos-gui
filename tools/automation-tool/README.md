# `automation-tool` (Incubating / Archive Audit)

> **Status**: Unrefactored prototype Python scripts. Not installed by `scripts/install.sh`.

## Current Contents

1. [`ocr-click-repl.py`](ocr-click-repl.py) — General-purpose macOS GUI automation library & interactive REPL (`Screen`, `Mouse`, `Keyboard`, `GUI`) combining `screencapture`, Tesseract OCR (`tesseract --psm 11`), PIL/NumPy template matching, and `cliclick`.
2. [`quartz-form-driver.py`](quartz-form-driver.py) — Prototype web form driver built on PyObjC Quartz (`CGEvent`) with Bezier mouse curves, human-like typing variance, and pause jitter.

## Reusable Primitives & Suggested Refactor

Rather than reviving monolithic site-specific flows, the genuinely useful primitives in these two scripts decompose cleanly into small, composable `macos-gui` tools:

| Primitive in Current Scripts | Proposed Suite Tool | Why It Belongs |
| --- | --- | --- |
| `screencapture` + Tesseract bounding-box OCR (`click_on_text`, `find_text`) | `ocr-tool` (or `vision-tool` using native macOS **Vision.framework** `VNRecognizeTextRequest`) | Native Apple Vision OCR needs zero Homebrew Tesseract dependency, runs on the Apple Neural Engine in ~80 ms, and outputs exact normalized + pixel bounding boxes in `-j` JSON — pairable directly with `screenshot-tool -o - \| ocr-tool`. |
| Quartz `CGEvent` pointer/keyboard driver (`CocoaController`) | `input-tool` | Clean CLI for `mouse pos\|move\|click\|drag`, `key press\|type` with optional `--human` Bezier curve mode, replacing `cliclick`. |
| Browser DOM / CSS ID targeting | Stay in browser automation (Playwright / browser extension / AppleScript JS) | Pixel/OCR clicking is a last resort for native/unscriptable UIs; CSS selector targeting is far more reliable inside the browser engine itself. |
