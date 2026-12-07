# `display-tool` — native macOS display arrangement, geometry & resolution CLI

Native Swift CLI on Quartz CoreGraphics and AppKit (<10 ms queries). Inspects online displays (IDs, hardware UUIDs, logical/backing pixel dimensions, HiDPI scale, CG `frame` & `visible_frame`, rotation, refresh rates), performs mirror/extend/toggle and resolution transactions with read-back verification, supports shared wildcard/regex batch targeting, and streams zero-CPU hot-plug/reconfiguration events via `watch`.

## Commands

| Command | Aliases | Does |
| --- | --- | --- |
| `list [pattern]` | `status` | List online displays (filterable by wildcard/regex or `--builtin`, `--external`, `--mirrored`) |
| `mirror [target] [master]` | — | Mirror `target` (default: secondary, or `*`/`all`/`--all`) onto `master` (default: main) |
| `extend [target]` | `unmirror` | Set `target` (or `*`/`all`/`--all`) to independent Extended Desktop |
| `toggle [target]` | `toggle-mirror` | Toggle `target` between Mirrored and Extended Desktop |
| `resolutions [target]` | `modes` | List supported logical/pixel modes with HiDPI scale, refresh rates, and active `*` marker |
| `resolution [target] <WxH>[@Hz] [Hz]` | `mode`, `res` | Apply resolution & refresh rate (`--hidpi` / `--lodpi`) with read-back verification |
| `watch` | — | Zero-CPU CoreGraphics stream of display plug, unplug, AirPlay, mirror, and mode events (NDJSON with `-j`) |
| `help [cmd]` | `-h`, `--help` | Global or subcommand help |
| `version` | `-V`, `--version` | Tool and suite version provenance |

## Selectors & Pattern Matching

Matches the shared `macos-gui` selector contract (`spaces-tool`, `window-tool`):
- **Keywords**: `main` / `primary` / `active`, `secondary` / `other`, `external`, `builtin` / `built-in`.
- **Identifiers**: 0-based index (`0`, `1`), `CGDirectDisplayID`, persistent hardware UUID or unique UUID prefix, or localized name substring.
- **Wildcards & Regex**: `*` / `{*}` / `all` (or `--all`), globs (`"Built*"`, `"LG?"`), and case-insensitive regex (`re:^LG`, `"/LG|Studio/"`, or `--regex`; invalid regex exits `2`).

## Options

| Option | Commands | Meaning |
| --- | --- | --- |
| `-j, --json` | all | Single-line JSON on stdout (`jq`-ready; NDJSON for `watch`) |
| `-v, --verbose` | all | Diagnostics on stderr |
| `-q, --quiet` | all | Suppress non-essential stdout text |
| `-n, --dry-run` | mirror, extend, toggle, resolution | Preview configuration changes without applying |
| `-t, --timeout <sec>` | mirror, extend, toggle, resolution | Read-back verification timeout (default: `3.0`) |
| `--all` | mirror, extend | Apply across all matching displays in batch (`batch: true` JSON) |
| `--regex` | list, mirror, extend, toggle, resolutions, resolution | Treat target pattern as regular expression |
| `--builtin` / `--external` / `--mirrored` | list | Filter listed displays by hardware type or mirror state |
| `--hidpi` / `--lodpi` / `--current` | resolutions, resolution | Filter or require HiDPI/LoDPI modes, or show active mode only |
| `--initial` | watch | Emit current display snapshot immediately on startup |
| `-V, --version` | top level | Show tool and suite version provenance (`-V -j` for JSON) |
| `-h, --help` | all | Show help |

## Exit Codes

| Code | Meaning |
| --- | --- |
| `0` | Success / verified |
| `1` | Failed (display or mode not found, CoreGraphics error) |
| `2` | Usage error (invalid option, bad regex, missing or ambiguous argument) |
| `3` | Refused (e.g. `mirror` / `toggle` with only 1 display connected) |
| `4` | Unconfirmed / timed out (change never read back) |

## Cross-Tool Symbiosis & Use Cases

`display-tool` emits the exact same hardware `uuid`, `index`, `id`, `frame`, and `visible_frame` coordinates used by `spaces-tool`, `window-tool`, `background-tool`, `screenshot-tool`, and `airplay-tool`:

```zsh
# 1. Instant monitor inspection (runs in <10ms vs slow system_profiler)
display-tool list --external -j | jq '.[] | {index, name, uuid, logicalWidth, logicalHeight, hidpi, isMirrored}'

# 2. Hot-plug desk automation: auto-extend, apply wallpaper, and switch audio when a monitor connects
display-tool watch -j | jq -r --unbuffered 'select(.event=="display_added") | .display.uuid' | \
  while read -r uuid; do
    display-tool extend "$uuid" -q
    background-tool set ~/Pictures/desk.heic -d "$uuid" -q
    audio-tool default output "Scarlett" -q 2>/dev/null || true
  done

# 3. AirPlay + display-tool + spaces-tool: connect TV as extended desktop and send a browser window there
airplay-tool start tv --mode extend && spaces-tool move Safari external --position maximize --raise

# 4. Pin screenshots or wallpapers to an external display's persistent UUID
EXT_UUID="$(display-tool list --external -j | jq -r '.[0].uuid')"
screenshot-tool -D "$EXT_UUID" -o ~/Desktop/external.png --force

# 5. Switch external monitor resolution cleanly with inline @Hz and HiDPI preference
display-tool resolutions external --hidpi
display-tool resolution external 2560x1440@60 --hidpi --dry-run -j

# 6. Unmirror every mirrored display in one batch call
display-tool extend all -j
```
