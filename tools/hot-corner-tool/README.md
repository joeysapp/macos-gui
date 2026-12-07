# hot-corner-tool

A high-performance, native Swift CLI for triggering macOS system workspace actions traditionally mapped to Hot Corners.

## Actions

- **`desktop`** (`show-desktop`, `desk`): Show Desktop (moves windows aside to expose desktop icons and files).
- **`mission-control`** (`mc`): Mission Control (overview of all open application windows and Desktop Spaces).
- **`app-windows`** (`windows`, `expose`): Application Windows (App Exposé for the frontmost application).
- **`notification-center`** (`notifications`, `nc`): Notification Center (toggles macOS notification feed and widget panel).

## Usage

```bash
hot-corner-tool <command> [options]
```

### Commands

```bash
hot-corner-tool desktop
hot-corner-tool mission-control
hot-corner-tool app-windows
hot-corner-tool notification-center
```

### Options

| Option | Shorthand | Description |
| --- | --- | --- |
| `--json` | `-j` | Machine-readable structured JSON format |
| `--verbose` | `-v` | Diagnostic logs and internal framework details on stderr |
| `--quiet` | `-q` | Suppress non-essential output for terse scripting |
| `--version` | `-V` | Print tool version string |
| `--help` | `-h` | Display help text and subcommand options |

### JSON Output

```json
{
  "action" : "desktop",
  "success" : true,
  "timestamp" : 1794550918.7276869
}
```

On error:
```json
{
  "code" : 2,
  "error" : "unknown command 'xyz'",
  "success" : false
}
```

### Exit Codes

| Code | Meaning |
| --- | --- |
| `0` | Success / action triggered |
| `1` | Runtime failure (e.g. permission error) |
| `2` | Usage error (unknown command or option) |

## Use Cases & Gotchas

- **Zero-latency Dock IPC**: `desktop`, `mission-control`, and `app-windows` call `CoreDockSendNotification` directly inside `HIServices` — no AppleScript or Accessibility permission needed, executing in ~5 ms.
- **`notification-center` requires Accessibility**: Unlike the other three verbs, `notification-center` clicks the ControlCenter menu bar item via System Events and requires Accessibility permission for the calling terminal/app.
- **Hidden gem — clean desktop screenshots**: Pair `hot-corner-tool desktop` with `screenshot-tool -s` (and call `hot-corner-tool desktop` again afterward) to capture your wallpaper/desktop icons cleanly without minimizing windows.
- **Voice / Topic control**: Ships [`controls.json`](controls.json) with stable control names (`desktop`, `mission-control`, `app-windows`, `notification-center`) so `topic-get` voice lines work automatically.

## Cross-Tool Symbiosis

```zsh
# 1. Capture a clean wallpaper/desktop screenshot without minimizing windows (hot-corner-tool + screenshot-tool)
hot-corner-tool desktop -q && sleep 0.5 && screenshot-tool -s -o ~/Desktop/desk.png --force && hot-corner-tool desktop -q

# 2. Focus an app first, then pop open App Exposé for all of its windows (window-tool + hot-corner-tool)
window-tool raise Safari -q && hot-corner-tool app-windows -q
```
