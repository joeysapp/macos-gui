# `app-to-space` — Stateful Multi-Tool Space & Window Choreography Workflow

Composed workflow executable bridging [`spaces-tool`](../../tools/spaces-tool/README.md) and [`window-tool`](../../tools/window-tool/README.md) into a single shell-agnostic, pipeable, undoable command.

Moves all windows of the current app — or arbitrary multi-app, window-ID, `--from-space`, or **piped stdin** selections — to a destination Space, follows to that Space, preserves focus on the active window (without yanking back if the active window stayed behind), optionally tiles the moved windows in any `window-tool tile` layout, and saves a full pre-move snapshot to `~/.local/state/macos-gui/app_to_space_state.json` so `app-to-space --undo` can cleanly restore Spaces, pre-tile bounds, and focus.

---

## Commands

| Command | Does |
| --- | --- |
| `app-to-space <space> [layout]` | Shorthand for `move`: move windows to `<space>`, follow, keep focus, and optionally tile |
| `app-to-space move <space> [layout]` | Explicit move command with full selector, layout, piping, and focus options |
| `app-to-space undo` / `--undo` | Revert the latest active (or `--id <tx>`) transaction: Spaces, pre-tile bounds, and focus |
| `app-to-space history` | Inspect (`--limit <N>`) or clear (`--clear`) saved undo snapshots |
| `app-to-space version` | Workflow + `macos-gui` suite provenance (`-V`, `-V -j`) |
| `app-to-space help [cmd]` | Global or per-command help (`-h`, `--help`) |

## Selectors & Options

- **Targets** *(defaults to `--app current` when no selector and stdin is a TTY)*:
  - `-a, --app <pat[,pat...]>` — repeatable & comma-separated (e.g. `-a Terminal,TextEdit,Finder`, `-a "/Safari|Firefox/"`, `-a current`)
  - `-w, --window <wid|front|pat>` — repeatable window ID or pattern
  - `--from-space <space>` — move all eligible windows currently on `<space>`
  - `--all` — move all eligible desktop windows
  - `--title <pattern>`, `--regex` — title filtering and regex mode
  - `--stdin` / `--no-stdin` — force or disable reading JSON/NDJSON/plain `wid` or app targets from stdin
- **Tiling & Layout**:
  - `[layout]` or `-l, --tile, --layout <layout>` — any `window-tool tile` dynamic layout (`grid`, `grid:RxC`, `columns`, `cols:N`, `tri-column`, `rows`, `rows:N`, `main-left`, `main-right`) or single-window preset (`maximize`, `left`, `right`, `center`, …)
  - `--limit, --max <N>` — cap windows passed to `window-tool tile`
  - `--gap <points>` — outer & split padding in points (default `8`)
  - `--focused-first`, `--raise` (default) / `--no-raise`
- **Movement, Focus & Undo**:
  - `--follow` (default) / `--no-follow` — switch to target Space after moving
  - `--keep-focus` (default) / `--no-focus` — keep originally focused window focused (when it resides on the destination Space)
  - `--id <tx_id>`, `--no-bounds`, `--no-record`
  - `-d, --display <target>`, `-t, --timeout <sec>` (default `3.0`)
- **Suite Global Flags**:
  - `-n, --dry-run`, `-j, --json`, `-v, --verbose`, `-q, --quiet`, `-V, --version`, `-h, --help`

## Stdin Piping

When stdin is piped (or `--stdin` is passed), `app-to-space` automatically accepts:
- `spaces-tool windows -j` or `window-tool list -j` (`{"windows": [{"wid": ...}]}`)
- `spaces-tool list -j` (`{"displays": [{"spaces": [{"windows": [...]}]}]}`)
- `spaces-tool current -j` or `window-tool front -j`
- JSON arrays or NDJSON streams containing `wid`
- Plain-text lines of numeric `wid`s or app names

## Exit Codes

| Code | Meaning |
| --- | --- |
| `0` | Success / verified |
| `1` | Failed (no matching windows, missing tool/permission, no transaction to undo) |
| `2` | Usage error (missing space, unknown flag, invalid layout/number) |
| `3` | Refused (propagated from `spaces-tool` / `window-tool`, e.g. fullscreen window or Space) |
| `4` | Unconfirmed / timed out (read-back timed out) |

## Examples

```zsh
# Move current app's windows to Space 3, follow, and keep active window focused
app-to-space 3

# Move current app to Space 3 and arrange in a balanced grid (default gap 8pt)
app-to-space 3 grid

# Move current app to Space 3 and arrange first 3 windows in tri-column
app-to-space 3 tri-column --limit 3

# Move Terminal, TextEdit, and Finder to Space 1 and tile in a 1x5 grid
app-to-space 1 grid:1x5 -a Terminal,TextEdit,Finder

# Vacate Space 1 into Space 3 and auto-grid everything with 8pt gap
app-to-space 3 --from-space 1 --tile grid --gap 8

# Pipe filtered windows straight from spaces-tool or window-tool
spaces-tool windows --app "/Safari|Firefox/" -j | app-to-space 3 --tile columns
window-tool list --onscreen -j | jq '.windows[] | select(.bounds.width > 1000) | .wid' | app-to-space 2 --tile grid

# Preview without mutating state (JSON output)
app-to-space 3 grid --dry-run -j

# Undo the last move + tile (restores Spaces, pre-tile bounds, and focus)
app-to-space --undo
app-to-space history
```
