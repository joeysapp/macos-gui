# `window-tool` — native macOS per-window & per-application Accessibility CLI

Native Swift CLI for per-window and per-application Accessibility levers (`raise`, `focus`, `minimize`, `unminimize`, `close`, `hide`, `unhide`, `quit`, `resize`, `tile`, `running`, `list`, `front`, `watch`). Works on stock macOS with **SIP enabled**.

Owns per-window and per-application focus, visibility, lifecycle, and geometry — complementing `spaces-tool` (Spaces & cross-display/cross-Space routing), `hot-corner-tool` (Dock workspace triggers), `screenshot-tool` (capture), and `display-tool` (hardware display layout).

---

## Commands

| Command | Aliases | Does |
| --- | --- | --- |
| `running` | `apps`, `ps` | List running GUI apps (`pid`, `name`, `bundle_id`, `frontmost`, `hidden`, `window_count`, `onscreen_window_count`) |
| `list` | `ls`, `windows` | List windows with `wid`, `pid`, `app`, `bundle_id`, `title`, `bounds`, `onscreen`, `minimized`, `fullscreen`, display |
| `front` | `current`, `focused` | Show the currently frontmost application and focused window |
| `raise <app\|wid>` | `activate` | Bring an app or window to front (`NSRunningApplication.activate` + `AXRaise`), unminimizing by default |
| `focus <window>` | — | Focus a specific window (`wid`, `front`, or app name) via Accessibility (`AXMain` + `AXFocused` + `AXRaise`) |
| `minimize <window>` | `min` | Minimize a window via Accessibility with read-back (refuses fullscreen windows with exit 3) |
| `unminimize <window>` | `unmin`, `restore` | Restore a minimized window (`--raise` optional) with read-back |
| `close <window>` | — | Close a window cleanly via its Accessibility close button (`--all` requires `--force`) |
| `hide <app>` | — | Hide a running application (`NSRunningApplication.hide`) with read-back |
| `unhide <app>` | `show` | Unhide a hidden application (`--raise` optional) with read-back |
| `quit <app>` | — | Cleanly quit a running application (`terminate()`; protected system apps, ancestor processes, and `--kill` require `--force`) |
| `resize <window> <WxH>` | — | Resize a window to points (`1280x800`), display % (`80%x80%`), or partial (`1200x`, `x800`), with optional `--at X,Y` or `--center` |
| `tile [window] <preset>` | — | Snap a window (defaults to `front`) to a layout preset on the display's `visibleFrame` (respecting menu bar & Dock) |
| `watch` | — | Zero-CPU `NSWorkspace` live stream of app focus & lifecycle events (`--initial`, `-a/--app`, NDJSON with `-j`) |
| `version` | `-V`, `--version` | Tool and `macos-gui` suite SemVer + commit + UTC build provenance |
| `help [cmd]` | `-h`, `--help` | Global or per-command help |

## Global Options

| Option | Meaning |
| --- | --- |
| `-j, --json` | Single-line machine-readable JSON on stdout (`jq`-ready; NDJSON for `watch`) |
| `-v, --verbose` | Accessibility/CoreGraphics calls and timings on stderr |
| `-q, --quiet` | Suppress non-essential stdout text |
| `-V, --version` | Print tool version + suite commit/UTC build provenance (`-V -j` for JSON) |
| `-h, --help` | Contextual help (e.g. `window-tool tile --help`) |

## Pattern Matching & Group Operations

Shared across `window-tool` and `spaces-tool`:
- **All-target selectors**: `"*"` (quote in zsh), `all`, or `--all` operate on all matching windows/apps.
- **Wildcards / globs**: `*` and `?` match case-insensitively (`"Term*"`, `"*Chrome*"`, `"Space ?"`).
- **Regex**: `re:<expr>`, `/<expr>/` (case-insensitive), or `--regex` (invalid regex exits `2`).
- **App group ops (`-a, --app <pattern>`)**: Targets **all** windows/apps matching the pattern (e.g. `window-tool minimize --app Safari`, `window-tool tile --app Terminal left`, `window-tool resize --app "Term*" 1200x800`, `window-tool hide --app "/Slack|Discord/"`).
- **Safety guards**: Any batch/wildcard/regex `close` or `quit` refuses with exit `3` unless `--force` is passed (and batch `quit` still skips protected system apps and ancestor processes).

## Subcommand Options

- **`running`**: `--all` (include accessory/menu-bar apps), `--hidden`, `-a, --app <filter>`
- **`list`**: `-a, --app <filter>`, `--title <substr>`, `-d, --display <target>`, `--onscreen`, `--minimized`, `--all-windows`
- **`raise`**: `--title <substr>`, `--no-unminimize`, `-t, --timeout <sec>` (default `3.0`), `-n, --dry-run`
- **`focus`**: `--title <substr>`, `-t, --timeout <sec>`, `-n, --dry-run`
- **`minimize`**: `--title <substr>`, `-t, --timeout <sec>`, `-n, --dry-run`
- **`unminimize`**: `--title <substr>`, `--raise`, `-t, --timeout <sec>`, `-n, --dry-run`
- **`close`**: `--title <substr>`, `--all` (requires `--force`), `-f, --force`, `-t, --timeout <sec>`, `-n, --dry-run`
- **`hide`**: `-t, --timeout <sec>`, `-n, --dry-run`
- **`unhide`**: `--raise`, `-t, --timeout <sec>`, `-n, --dry-run`
- **`quit`**: `--kill` (requires `--force`), `-f, --force`, `-t, --timeout <sec>` (default `5.0`), `-n, --dry-run`
- **`resize`**: `--title <substr>`, `--at <X,Y>`, `--center`, `-d, --display <target>`, `--raise`, `-t, --timeout <sec>`, `-n, --dry-run`
- **`tile`**: `--title <substr>`, `-d, --display <target>`, `--gap <points>`, `--raise`, `-t, --timeout <sec>`, `-n, --dry-run`
  - Presets: `left`, `right`, `top`, `bottom`, `maximize` (`max`, `full`), `center`, `top-left` (`tl`), `top-right` (`tr`), `bottom-left` (`bl`), `bottom-right` (`br`), `left-third`, `center-third`, `right-third`, `left-two-thirds`, `right-two-thirds`
- **`watch`**: `-a, --app <filter>`, `--initial`

## Exit Codes

| Code | Meaning |
| --- | --- |
| `0` | Success / verified via read-back |
| `1` | Failed (missing Accessibility permission, app/window not found, runtime error) |
| `2` | Usage error (missing arguments, invalid size/preset/flag, ambiguous app match) |
| `3` | Refused (safety guard tripped without `--force`: quitting protected system app or ancestor terminal, `--kill` or `close --all` without `--force`; or fullscreen/non-resizable window) |
| `4` | Unconfirmed / timed out (state never read back within `--timeout`, e.g. unsaved-changes dialog on `close`/`quit` or app min-size clamp on `resize`) |
| `128+N` | Terminated by signal `N` |

## JSON Contract (`-j`)

| Command | Shape |
| --- | --- |
| `running` | `{"frontmost_app":"Terminal","count":8,"apps":[{"pid":1234,"name":"Terminal","bundle_id":"com.apple.Terminal","frontmost":true,"hidden":false,"activation_policy":"regular","window_count":2,"onscreen_window_count":2}]}` |
| `list` | `{"count":12,"windows":[{"wid":105127,"pid":54972,"app":"Safari","bundle_id":"com.apple.Safari","title":"...","onscreen":true,"minimized":false,"fullscreen":false,"frontmost_app":true,"display_index":0,"display_uuid":"...","bounds":{"x":0,"y":38,"width":960,"height":1042}}]}` |
| `front` | `{"app":App\|null,"window":Window\|null}` |
| `raise` | `{"success":true,"changed":true,"dry_run":false,"app":"Spotify","pid":4210,"bundle_id":"com.spotify.client","ax_raised":true,"window":Window\|null,"ms":38}` |
| `focus` | `{"success":true,"changed":true,"dry_run":false,"window":Window,"ms":42}` |
| `minimize` / `unminimize` | `{"success":true,"changed":true,"dry_run":false,"minimized":true,"window":Window,"ms":64}` |
| `close` | `{"success":true,"changed":true,"dry_run":false,"closed_count":1,"windows":[Window],"ms":51}` |
| `hide` / `unhide` | `{"success":true,"changed":true,"dry_run":false,"app":"Slack","pid":8812,"bundle_id":"com.tinyspeck.slackmacgap","hidden":true,"ms":29}` |
| `quit` | `{"success":true,"changed":true,"dry_run":false,"method":"terminate","app":"TextEdit","pid":9102,"bundle_id":"com.apple.TextEdit","terminated":true,"ms":112}` |
| `resize` | `{"success":true,"changed":true,"dry_run":false,"window":Window,"display":DisplayStub,"was_bounds":Rect,"now_bounds":Rect,"ms":45}` |
| `tile` | `{"success":true,"changed":true,"dry_run":false,"preset":"left","window":Window,"display":DisplayStub,"was_bounds":Rect,"now_bounds":Rect,"ms":48}` |
| `watch` | NDJSON: `{"at":"2026-12-07T18:50:00.123Z","event":"app_activated","pid":4210,"app":"Spotify","bundle_id":"com.spotify.client","hidden":false,"frontmost":true,"wid":105127}` |
| error | `{"success":false,"code":3,"error":"..."}` |

---

## Cross-Tool Symbiosis

`window-tool` emits and accepts the same `wid`, `pid`, `app`, `bundle_id`, `display_index`, `display_uuid`, and `bounds` identifiers as the rest of `macos-gui`:

```zsh
# 1. Jump to a window on another Space (spaces-tool) and focus + tile it (window-tool)
WIN_JSON="$(spaces-tool windows --app Firefox -j | jq '.windows[0]')"
spaces-tool switch "$(jq -r '.space_index' <<< "$WIN_JSON")" && \
  window-tool tile "$(jq -r '.wid' <<< "$WIN_JSON")" left --raise

# 2. Side-by-side coding split (Terminal left, Safari right, 8pt gap)
window-tool tile Terminal left --gap 8
window-tool tile Safari right --gap 8 --raise

# 3. Raise a specific window and capture it cleanly (window-tool + screenshot-tool)
WID="$(window-tool list -a Spotify -j | jq -r '.windows[0].wid')"
window-tool focus "$WID" && screenshot-tool -w "$WID" -o ~/Desktop/spotify.png --force

# 4. Auto-pause Spotify whenever Zoom or FaceTime launches (window-tool watch + spotify-tool)
window-tool watch -j | jq -r --unbuffered 'select(.event=="app_launched" and (.app=="zoom.us" or .app=="FaceTime")) | .app' | \
  while read -r _; do spotify-tool pause -q; done

# 5. Hide distracting apps in one group command, then restore all later
window-tool hide "/Slack|Messages|Mail/"
window-tool unhide all

# 6. Tile all Terminal windows left or resize all Safari windows together
window-tool tile --app Terminal left --gap 8
window-tool resize --app "Safari*" 1280x800 --center
```

## Permissions & Safety

- **No extra permission needed**: `running`, `list` (CG metadata), `front`, `hide`, `unhide`, `quit`, `watch`, and `raise <app>` (app activation) work without Accessibility permission.
- **Accessibility required**: `focus`, `minimize`, `unminimize`, `close`, `resize`, `tile`, `list --minimized`, and per-window `AXRaise` require **Accessibility** permission for the terminal/host (*System Settings > Privacy & Security > Accessibility*).
- **Safety guards**: `quit` refuses (exit `3`) to terminate critical system apps (`Finder`, `Dock`, `WindowServer`, `loginwindow`, `SystemUIServer`, `ControlCenter`), ancestor processes of `window-tool`, or `--kill` without `--force`. `close --all` also requires `--force`. Neither `close` nor `quit` is exposed in `controls.json`.
