# `display-tool` — native macOS display arrangement & resolution CLI

Native Swift CLI on Quartz CoreGraphics and AppKit (<10 ms queries). Manages display mirroring, extended desktop mode, display inspection (IDs, hardware UUIDs, logical/backing pixel dimensions, refresh rates), and display resolution switching with read-back verification.

## Commands

| Command | Aliases | Does |
| --- | --- | --- |
| `list` | `status` | List all online displays with index, ID, UUID, resolution, refresh rate, and mirror state |
| `mirror [target] [master]` | — | Mirror `target` (default: secondary display) onto `master` (default: main display) |
| `extend [target]` | `unmirror` | Set `target` display to independent Extended Desktop |
| `toggle [target]` | `toggle-mirror` | Toggle `target` between Mirrored and Extended Desktop |
| `resolutions [target]` | `modes` | List all supported logical/physical modes and refresh rates |
| `resolution [target] <WxH> [Hz]` | `mode`, `res` | Apply resolution (and optional refresh rate) with read-back verification |
| `help [cmd]` | `-h`, `--help` | Global or subcommand help |
| `version` | `-V`, `--version` | Tool and suite version provenance |

## Options

| Option | Meaning |
| --- | --- |
| `-j, --json` | Single-line JSON on stdout across every command |
| `-v, --verbose` | Diagnostics on stderr |
| `-q, --quiet` | Suppress non-essential stdout text |
| `-n, --dry-run` | Preview configuration changes without applying |
| `-t, --timeout <sec>` | Read-back verification timeout (default: `3.0`) |
| `-V, --version` | Show tool and suite version provenance (`-V -j` for JSON) |
| `-h, --help` | Show help |

## Exit Codes

| Code | Meaning |
| --- | --- |
| `0` | Success / verified |
| `1` | Failed (display or mode not found, CoreGraphics error) |
| `2` | Usage error (invalid option, missing or ambiguous argument) |
| `3` | Refused (e.g. `mirror` / `toggle` with only 1 display connected) |
| `4` | Unconfirmed / timed out (change never read back) |

## Use Cases & Gotchas

- **Integration with `airplay-tool`**: `airplay-tool start <target> --mode extend` automatically calls `display-tool` after the AirPlay virtual display comes online so your TV switches cleanly to Extended or Mirror mode without touching System Settings.
- **Target by persistent UUID**: Display indices (`0`, `1`) and `CGDirectDisplayID` can change across reboots or USB-C reconnects; script against hardware UUID (or a unique prefix from `display-tool list -j`) for deterministic multi-monitor setups.
- **Logical vs physical resolution**: On Retina/HiDPI panels, `resolution 1920x1080` selects the logical resolution with the highest matching refresh rate unless an explicit Hz value is given. Inspect both logical and backing pixel dimensions with `display-tool resolutions 0 -j`.
- **Hidden gem — instant mode detection in scripts**: `display-tool list -j | jq -r '.[] | select(.isBuiltin==false) | "\(.name): mirrored=\(.isMirrored)"'` runs in under 10 ms (far faster than `system_profiler SPDisplaysDataType`).

## Examples

```zsh
display-tool list
display-tool list -j | jq '.[] | {index, name, uuid, logicalWidth, logicalHeight, isMirrored}'
display-tool mirror
display-tool mirror "LG" 0
display-tool extend
display-tool toggle -j
display-tool resolutions "LG"
display-tool resolution "LG" 1920x1080 60
```
