# `screenshot-tool` — scriptable macOS screenshot CLI

Native Swift CLI wrapping CoreGraphics, SkyLight, ImageIO, and `/usr/sbin/screencapture`. Surpasses stock `screencapture` with app/window/display/Space targeting, rich filename templating, burst/timelapse capture, stdout binary piping, clipboard export, `-l` hang protection, and ImageIO read-back verification.

## Commands

| Command | Does |
| --- | --- |
| `capture <target> [options]` | Capture an app, window, display (`0`, UUID, name, or `all`), Space, region, main screen, or interactive selection (`capture` may be omitted when passing flags directly) |
| `list [--displays\|--windows]` | List online displays and onscreen windows with `CGWindowID` and bounds |
| `help [cmd]` | Global or subcommand help |
| `version` | Tool and suite version provenance |

## Targets

| Flag | Meaning |
| --- | --- |
| `-a, --app <name>` | Frontmost/largest onscreen window of `<name>` (app name or bundle ID); combine with `--raise` and `--title <substr>` |
| `-w, --window <id\|title>` | Specific `CGWindowID` (from `list` or `spaces-tool windows`) or window title substring |
| `-D, --display <target>` | Display 0-based index, ID, UUID/prefix, name substring, `main`, or **`all`** (captures every connected display) |
| `-S, --space [target]` | Current Space, or switch to `<target>` via `spaces-tool` first (add `--return` to switch right back!) |
| `-s, --screen` | Entire main display |
| `-R, --region <x,y,w,h>` | Exact screen rectangle |
| `-i, --interactive` | Interactive macOS window/region picker |

## Output, Templating & Multi-Capture

| Flag | Meaning |
| --- | --- |
| `-o, --output <path\|->` | Explicit file path (supports template tokens!), or **`-`** to write raw image bytes directly to stdout |
| `-d, --dir <dir>` | Output directory (default: `~/Desktop`) |
| `--template <pattern>` | Filename template (default: `screenshot_{target}_{datetime}`, or `..._{nnn}` when `--count != 1`) |
| `-f, --format <fmt>` | `png` (default), `jpg`, `tiff`, `pdf`, `gif`, `bmp` |
| `-c, --clipboard` | Copy capture to macOS clipboard (can be combined with `-o` to save AND copy) |
| `-p, --print-path` | Print only the resulting file path(s) to stdout (ideal for `$(screenshot-tool ...)`) |
| `-n, --no-shadow` | Omit window drop shadow |
| `--cursor` | Include mouse pointer |
| `--delay <dur>` | Delay before first capture (`500ms`, `2s`, `1.5`) |
| `--count <N>` | Take `N` captures (`0` = continuous timelapse until Ctrl-C) |
| `--interval <dur>` | Delay between captures when `--count != 1` (default `1s`, e.g. `500ms`, `5s`, `1m`) |
| `--force` | Overwrite an existing explicit `--output` file (otherwise exit `3`) |
| `--dry-run` | Resolve targets and template paths without capturing |
| `-j, --json` | Single-line JSON with `path`, `bytes`, `width`, `height`, `format`, `ms` (NDJSON per frame when `--count != 1`) |

### Filename Template Tokens

| Token | Example |
| --- | --- |
| `{date}` / `{time}` / `{datetime}` | `2026-12-06` / `18-30-05` / `2026-12-06_18-30-05` |
| `{iso}` / `{unix}` / `{ms}` | `20261207T003005Z` / `1796603405` / `1796603405123` |
| `{target}` | Sanitized target slug (e.g. `safari`, `display-0-built-in-retina-display`) |
| `{app}` / `{title}` / `{wid}` | App slug / window title slug / `CGWindowID` |
| `{display}` / `{space}` | Display index / active Space index |
| `{n}` / `{nn}` / `{nnn}` | Capture sequence number (`1`, `01`, `001`) |
| `{ext}` | Image format extension (`png`, `jpg`, …) |

## Exit Codes

| Code | Meaning |
| --- | --- |
| `0` | Success / verified |
| `1` | Failed (target not found, missing Screen Recording permission) |
| `2` | Usage error (missing/invalid option or conflicting targets) |
| `3` | Refused (explicit `--output` already exists without `--force`) |
| `4` | Unconfirmed / timed out (`screencapture` timed out or produced no image) |

## Use Cases & Gotchas

- **Built-in `screencapture -l` hang protection**: macOS's `screencapture -l <wid>` intermittently hangs after flushing the image to disk. `screenshot-tool` monitors the output file and cleanly terminates the stuck child once the file stabilizes, then reads dimensions back via ImageIO (`CGImageSource`) to guarantee a valid image.
- **Hidden gem — pipe straight into OCR or terminal viewers**: Use `-o -` to stream raw PNG bytes to stdout with zero temp files left behind:
  ```zsh
  # Instant OCR of whatever is in Safari
  screenshot-tool -a Safari --no-shadow -o - | tesseract stdin stdout 2>/dev/null

  # Capture a Space across the workspace and jump straight back
  screenshot-tool -S 3 --return -d ~/Shots --template 'space{space}_{datetime}' -j
  ```
- **Hidden gem — cron / timelapse captures with structured logs**:
  ```zsh
  # Capture every display every 30s into dated folders (10 rounds), streaming NDJSON metadata
  screenshot-tool -D all --count 10 --interval 30s -d ~/Timelapse \
    --template '{date}/{display}_{time}_{nnn}' -j >> ~/Timelapse/index.ndjson

  # One-liner cron job (capture main screen silently, print path only on failure)
  */15 * * * * ~/.local/bin/screenshot-tool -s -d ~/Shots --template '{date}/snap_{time}' -q
  ```
- **Permissions**: Requires **Screen Recording** permission for the terminal/cron host (*System Settings > Privacy & Security > Screen & System Audio Recording*). `--space <N>` with a target Space also relies on `spaces-tool` (Accessibility permission).

## Examples

```zsh
screenshot-tool list -j
screenshot-tool -a Safari --raise --no-shadow
screenshot-tool -a "Google Chrome" --title "Docs" -o ~/Desktop/docs.png --force
screenshot-tool -w 151088 -n -c -j
screenshot-tool -D all -d ~/Desktop/multi
screenshot-tool -R 0,0,1280,720 -f jpg -p
screenshot-tool -s --delay 3s --open

# Symbiotic combos: raise & tile first (window-tool), or capture an external monitor by UUID (display-tool)
window-tool tile --app current grid --limit 4 --gap 8 --raise && screenshot-tool -s -o ~/Desktop/grid.png --force
screenshot-tool -D "$(display-tool list --external -j | jq -r '.[0].uuid')" -o ~/Desktop/ext.png --force
```
