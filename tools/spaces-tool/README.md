# `spaces-tool` — native macOS Spaces & multi-display window CLI

Native Swift CLI using SkyLight + CoreGraphics + Accessibility. Works on stock macOS with **SIP enabled**.

Lists displays, every Space on each display (including inactive Spaces), and every Space's windows; switches Spaces via Dock-synchronized Mission Control hotkeys with read-back verification; moves windows across displays, and between the Spaces of a display; opens apps in a chosen Space; and streams live Space switch events.

## Commands

| Command | Aliases | Does |
| --- | --- | --- |
| `list` | `ls` | Displays, ordered Spaces (global & display-local index, ID, UUID, type), and each Space's windows |
| `current` | `status` | Active display, active Space, and frontmost window |
| `windows` | `win`, `wins` | Flat, filterable window list with `wid`, `app`, `bundle_id`, `title`, `bounds`, display, and Space |
| `switch <space>` | `go`, `focus` | Switch to a Space (index, `next`/`prev`, `back`, `first`/`last-space`, `id:<n>`, UUID) with read-back |
| `move <window> <display>` | `move-window` | Move a window (`wid`, `focused`, or app name) to another display (`fit`, `center`, `keep`, `maximize`) |
| `move <window> --space <space>` | `move-window` | Move a window to another Space on its display (number, `next`/`prev`, `current`, `id:<n>`, UUID) without switching; `--follow` switches after. Fragile: see below |
| `open <target>` | `launch` | Switch to `--space` (verified via read-back) and launch an app, file, or URL there |
| `watch` | — | Stream live Space changes (line-buffered stdout; NDJSON with `-j`) until Ctrl-C (exit 0) |
| `help [cmd]` | `-h`, `--help` | Global or per-command help |
| `version` | `-V`, `--version` | Tool and `macos-gui` suite version provenance |

## Global Options

| Option | Meaning |
| --- | --- |
| `-j, --json` | Single-line machine-readable JSON on stdout (`jq`-ready; NDJSON for `watch`) |
| `-v, --verbose` | SkyLight/AX calls, hotkey selection, and timings on stderr |
| `-q, --quiet` | Suppress non-essential human output |
| `-V, --version` | Print tool version + suite commit/UTC build metadata (`-V -j` for JSON) |
| `-h, --help` | Contextual help (e.g. `spaces-tool move --help`) |

## Subcommand Options

- **`list`**: `-d, --display <target>`, `-s, --space <target>`, `--no-windows`, `--all-windows`
- **`current`**: `-d, --display <target>`
- **`windows`**: `-d, --display <target>`, `-s, --space <target>`, `-a, --app <pattern|current>`, `--title <pattern>`, `--regex`, `--onscreen`, `--all-windows`
- **`switch`**: `-d, --display <target>`, `-t, --timeout <sec>` (default `3.0`), `-n, --dry-run`
- **`move`**: `-a, --app <pattern|current>` (batch all windows of matching app, or `current` for the frontmost app), `--title <pattern>`, `--all`, `--regex`, `--from-space <space>`, `-d, --display <target>`, `-p, --position <fit|center|keep|maximize>`, `--raise`, `-s, --space <space>` (then no positional `<display>`, `--position`, or `--raise`), `--follow` (with `--space`), `-t, --timeout <sec>`, `-n, --dry-run`
  - **Pattern & group selectors**: `*`, `all`, globs (`Term*`, `*Chrome*`, `?`), regex (`re:^Term`, `/Safari|Firefox/`, or `--regex`), `--app <pattern>`, `--all`, and `--from-space <space>` trigger batch mode (ineligible fullscreen/All-Desktops windows are skipped and reported in `skipped[]`).
- **`open`**: `-s, --space <target>`, `-d, --display <target>`, `-b, --bundle <id>`, `--new`, `-g, --background`, `-w, --wait`, `-e, --env KEY=VAL`, `--args ...` / `-- <args...>`, `-t, --timeout <sec>`, `-n, --dry-run`
- **`watch`**: `-d, --display <target>`

## Exit Codes

| Code | Meaning |
| --- | --- |
| `0` | Success / verified |
| `1` | Failed (missing Accessibility permission, target not found, launch error) |
| `2` | Usage error (missing/invalid arguments or ambiguous target) |
| `3` | Refused (e.g. `switch prev` on the first Space or `switch next` on the last Space; `move --space` of a fullscreen window, into a fullscreen Space, or of a window on every Space) |
| `4` | Unconfirmed / timed out (WindowServer never read back target Space or window display) |

## JSON Contract (`-j`)

All JSON output is compact single-line JSON (one object per line for `watch`), ready for `jq` and command substitution:

| Command | Shape |
| --- | --- |
| `list` | `{"active_space_id":3,"active_display_uuid":"...","displays":[{"index":0,"id":1,"uuid":"...","name":"...","main":true,"builtin":true,"active_menubar":true,"current_space_id":3,"space_count":6,"frame":{...},"visible_frame":{...},"spaces":[{"index":1,"display_index":1,"id":3,"uuid":"...","type":"desktop","active":true,"focused":true,"window_count":4,"windows":[...]}]}]}` |
| `current` | `{"display":DisplayStub,"space":Space,"frontmost_window":Window\|null}` |
| `windows` | `{"windows":[{"wid":105127,"pid":54972,"app":"Firefox","bundle_id":"org.mozilla.firefox","title":"...","onscreen":true,"frontmost_app":true,"display_index":0,"display_uuid":"...","space_index":1,"space_display_index":1,"space_id":3,"bounds":{"x":0,"y":40,"width":1453,"height":1069}}]}` |
| `switch` | `{"success":true,"changed":true,"dry_run":false,"method":"hotkey-direct"\|"hotkey-step","display":DisplayStub,"was":SpaceStub,"now":SpaceStub,"ms":142}` |
| `move` | `{"success":true,"changed":true,"position":"fit","window":Window,"was_display":DisplayStub,"now_display":DisplayStub,"bounds":{...},"ms":48}` |
| `move --space` | `{"success":true,"changed":true,"dry_run":false,"method":"bridged"\|"noop","window":Window,"display":DisplayStub,"was_space":SpaceStub,"now_space":SpaceStub,"space_ids":[4],"follow":false,"visible_space":SpaceStub,"onscreen":false,"timings":{"call_ms":2,"confirm_ms":76,"follow_ms":0},"ms":94}` (`space_ids` is the window's Space read back from SkyLight; `visible_space` is what the display shows afterwards) |
| `open` | `{"success":true,"target":"Safari","switched":true,"space":SpaceStub,"ms":265}` |
| `watch` | NDJSON: `{"at":"2026-12-06T23:45:00.123Z","event":"space_changed","display":DisplayStub,"was":SpaceStub,"now":SpaceStub}` |
| error | `{"success":false,"code":2,"error":"..."}` |

## Use Cases & Gotchas

- **Why SIP stays ON**: Querying all Spaces and inactive-Space windows via `SLSCopyManagedDisplaySpaces` + `SLSCopyWindowsWithOptionsAndTags`, switching Spaces via Dock hotkeys, moving windows across displays via Accessibility, and moving windows between Spaces (next) all work on stock SIP-enabled macOS (verified on macOS 26.3 Tahoe). By contrast, `SLSMoveWindowsToManagedSpace` and `SLSHideSpaces` are gated by WindowServer under SIP; calling `SLSManagedDisplaySetCurrentSpace` directly without Dock leaves the old Space's windows frozen onscreen. `spaces-tool switch` deliberately routes through Dock's own Symbolic Hotkeys so animations, menu bar focus, and window layering stay completely consistent.
- **Moving a window to another Space (`move --space`), and why it's fragile**: yabai's macOS 14.5 workaround (a temporary compat ID on the Space, then `SLSSetWindowListWorkspace`) is dead on macOS 26.3: `SLSSetWindowListWorkspace` answers `kCGErrorNotImplemented` (1006) and the window stays where it was. What still works with SIP on is SkyLight's bridged window-management operation, `SLSBridgedMoveWindowsToManagedSpaceOperation` handed to `SLSPerformAsynchronousBridgedWindowManagementOperation`, the path yabai took in 7.1.25. It moves the window without switching the Space you see and without synthetic mouse or keys, and needs no Accessibility; the window's Space is read back from `SLSCopySpacesForWindows`. Measured on macOS 26.3 (SIP on, a TextEdit window, from a shell without Accessibility): the call takes 0–2 ms and the window reads back on its new Space after 74–76 ms, 93–94 ms end to end. It's fragile:
  - Both halves are private: the perform function isn't even exported, so `spaces-tool` finds it in SkyLight's symbol table by its mangled C++ name, and the operation class by its name. A macOS update can rename, remove, or gate either. Then `move --space` fails with exit 1 (`can't move windows between Spaces with SIP on: ...`), or with exit 4 if WindowServer takes the operation and leaves the window where it was.
  - `front` is whatever window is frontmost when the command runs: said by voice while you click into another window, it moves that one.
  - The window leaves the Space you're on. `--follow` then switches Spaces with Dock hotkeys like `switch`, which needs Accessibility for the app running `spaces-tool` (checked before anything moves; exit 1 without it). Topic's `move-to-space` control leaves `--follow` off: you stay where you are, and `space N` follows when you want to.
  - Refused (exit 3): a window on every Space (*Assign To: All Desktops*), a fullscreen window, a fullscreen app's Space. A Space on another display isn't a target: `move <window> <display>` first.
  - No drag fallback ships (hold the title bar, switch Spaces, let go, as Amethyst's "throw window" does): it switches the Space you see, synthesizes mouse input, and misfires if the mouse is touched mid-drag.
- **Instant jump vs stepping**: `spaces-tool switch` reads live WindowServer hotkey bindings via `CGSGetSymbolicHotKeyValue` / `CGSIsSymbolicHotKeyEnabled` (with `com.apple.symbolichotkeys` plist fallback), preserving hardware modifier flags like `maskSecondaryFn` (`0x800000`) required by macOS arrow hotkeys so chords are intercepted cleanly by Dock instead of leaking escape sequences (`^[[1;5C`) into the terminal. If you enable macOS's built-in "Switch to Desktop 1..N" shortcuts (*System Settings > Keyboard > Keyboard Shortcuts > Mission Control*), `spaces-tool switch N` fires the direct 1-hop shortcut automatically (`method: "hotkey-direct"`). Otherwise it steps cleanly via Move Left / Move Right (`Ctrl+Left` / `Ctrl+Right`), confirming each hop via SkyLight read-back before sending the next.
- **Hidden gem — `switch back`**: Every switch records the previous Space per display in `~/.local/state/macos-gui/spaces_state.json`. Bind `spaces-tool switch back` to a hotkey or shell alias to bounce between two working Spaces like `cd -` or `tmux last-window`.
- **Hidden gem — multi-display pointer routing**: On multi-monitor setups, macOS routes `Ctrl+Left/Right` to whichever display holds the cursor. `spaces-tool switch 2 -d "LG"` temporarily warps the pointer onto the LG display for the switch and restores it right back.
- **Hidden gem — pipe into `screenshot-tool` or `jq`**: Find a window on any Space (even an inactive one) and act on it:
  ```zsh
  # Find which Space Firefox is on and jump right to it
  spaces-tool switch "$(spaces-tool windows --app Firefox -j | jq -r '.windows[0].space_index')"

  # Move the frontmost window to your external monitor and center it
  spaces-tool move focused next --position center --raise

  # Bring a window from whatever Space it's on to the one you're looking at
  spaces-tool move "$(spaces-tool windows --app Firefox -j | jq -r '.windows[0].wid')" --space current

  # Launch an app with custom env vars into Space 4
  spaces-tool open Terminal --space 4 --new --env MY_PROFILE=prod

  # Watch Space changes and update a status bar or log
  spaces-tool watch -j | jq --unbuffered -r '"\(.at) -> Space \(.now.index)"'
  ```
- **Permissions**: `list`, `current`, `windows`, `watch`, and `move --space` (without `--follow`) work without extra permissions (window titles of other apps may require Screen Recording if redacted by macOS). `switch`, `move` between displays, and `move --space --follow` require **Accessibility** permission for the terminal/parent app (*System Settings > Privacy & Security > Accessibility*).

## Examples

```zsh
spaces-tool list
spaces-tool list --no-windows
spaces-tool list -j | jq '.displays[].spaces[] | {index, id, active, window_count}'
spaces-tool current -j
spaces-tool windows --app Terminal
spaces-tool switch 2
spaces-tool switch next
spaces-tool switch back
spaces-tool move Safari "LG" --position maximize --raise
spaces-tool move front --space 3
spaces-tool move front --space next --follow
spaces-tool move --app current --space 3 --follow    # move all windows of frontmost app & follow
spaces-tool move "*" --space current                 # gather ALL desktop windows onto current Space
spaces-tool move --app Terminal --space 2
spaces-tool move --from-space 1 --space 3
spaces-tool open "https://github.com" --space 3
spaces-tool watch -j

# Cross-tool choreography (spaces-tool + window-tool):
# Move all windows of the currently focused app to Space 3, follow, preserve focus, and tile!
WID="$(window-tool front -j | jq -r '.window.wid')" && \
  spaces-tool move --app current --space 3 --follow && window-tool focus "$WID"

# Same + arrange first 4 windows in a 2x2 grid (or swap 'grid --limit 4' for 'tri-column --limit 3')
WID="$(window-tool front -j | jq -r '.window.wid')" && \
  spaces-tool move --app current --space 3 --follow && \
  window-tool focus "$WID" && window-tool tile --app current grid --limit 4 --gap 8 --raise --keep-focus

# Switch to Space 3, pull everything from Space 1, and auto-grid Safari + Firefox + a specific wid
spaces-tool switch 3 && spaces-tool move --from-space 1 --space 3 && \
  window-tool tile --app Safari --app Firefox --window 123 --gap 0
```
