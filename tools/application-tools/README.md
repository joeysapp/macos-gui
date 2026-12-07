# `application-tools` (Graduated -> `window-tool`)

> **Status**: Graduated to [`tools/window-tool/`](../window-tool/README.md) (installed by `scripts/install.sh`). `raise-target.sh` is retained here as the archived shell prototype.

## Current Contents
- [`raise-target.sh`](raise-target.sh) — Prototype shell helper using System Events (`AXRaise` + `set frontmost to true`) to focus an application window prior to capture.

## Architectural Alignment & Consolidation Roadmap

1. **Relationship to `hot-corner-tool`**:
   - `hot-corner-tool` currently wraps stateless Dock workspace notifications (`desktop`, `mission-control`, `app-windows`, `notification-center`) and publishes a stable [`controls.json`](../hot-corner-tool/controls.json) consumed by `topic-get` voice lines and sketches.
   - Because `AGENT.md` treats published control names and tool identifiers as stable contracts, `hot-corner-tool` remains standalone for Dock workspace actions.
2. **Relationship to `spaces-tool` and `screenshot-tool`**:
   - `spaces-tool` already provides `windows` (listing every window across all Spaces), `move` (cross-display window positioning with `--raise`), and `open` (launching apps into a chosen Space).
   - `screenshot-tool --app <name> --raise` supersedes the inline capture snippet at the bottom of `raise-target.sh`.
3. **Recommended Next Tool: `window-tool` (or `app-tool`)**:
   - When ready to graduate this directory, build a native Swift `window-tool` (with `_window-tool`, `controls.json`, `check.sh`, and `-j` JSON) focused on per-window & per-application Accessibility levers that don't belong in `spaces-tool`:
     - `raise <app|wid>` — Bring an app/window to front (`NSRunningApplication.activate` + `AXRaise`)
     - `focus <wid>` — Focus a specific window
     - `minimize` / `unminimize` / `close` / `hide` / `quit`
     - `resize <window> <WxH>` / `tile <left|right|top|bottom|maximize|center>`
     - `running` — List running GUI apps (PID, bundle ID, frontmost, hidden, window count)
