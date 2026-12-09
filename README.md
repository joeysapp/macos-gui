# macos-gui

Lightweight, native, scriptable CLI utilities bridging shell workflows and macOS's GUI layer (Spaces, windows, displays, wallpapers, screenshots, workspace triggers, system defaults, AirPlay, Bluetooth, CoreAudio, and local Spotify playback).

Every tool is an independent, single-purpose executable adhering to a shared CLI contract — and intentionally engineered for **symbiotic cross-tool composition** via stable JSON/NDJSON schemas, shared wildcard/regex selectors, exit codes, and `controls.json` manifests:
- **Universal flags**: `-h/--help` (global & per-subcommand), `-j/--json` (`jq`-ready single-line JSON / NDJSON streams), `-v/--verbose` (stderr diagnostics), `-q/--quiet`, and `-V/--version` (suite SemVer + commit + UTC build timestamp).
- **Shared pattern, group & `tree` views**: `spaces-tool`, `window-tool`, `display-tool`, and `defaults-tool` share identical wildcard (`*`, `?`), `all`/`--all`, regex (`re:<expr>`, `/<expr>/`, `--regex`), and `current` app selectors; hierarchical tools (`defaults-tool`, `window-tool`, `macos-gui`) share a bounded, pager-friendly `tree` subcommand (`-L/--depth`, `-n/--limit`, `--max-nodes`, `--group`, `--ascii`, `-q`, and a uniform recursive `-j` JSON tree schema).
- **Read-back transactions**: Mutating verbs read current state, act only when needed (`changed: false` otherwise), verify from the OS, and exit `4` if unconfirmed.
- **Standard exit codes**: `0` ok, `1` failed, `2` usage/ambiguous, `3` refused (safety guard), `4` unconfirmed/timed out, `128+N` signal.
- **Zsh completions**: Every tool ships a dynamic `_<tool>` completion installed to `~/.zsh/completions`.

---

## Tools

### Workspace, Windows & Visuals

Symbiotic controls for macOS Spaces, window geometry/focus, multi-display arrangement, wallpapers, captures, and Dock workspace actions:

- [`spaces-tool`](tools/spaces-tool/README.md): List displays/Spaces/windows (including inactive Spaces), switch Spaces (`1..N`, `next`, `prev`, `back`), move single or batch windows across displays or Spaces (`--app current`, `--from-space`, `*`/`all`, regex, `--follow`), open apps in a chosen Space, and stream Space changes — SIP-safe.
- [`window-tool`](tools/window-tool/README.md): Per-window & per-application Accessibility levers (`running`, `list`, `tree`, `front`, `raise`, `focus`, `minimize`, `unminimize`, `close`, `hide`, `unhide`, `quit`, `resize`, `tile`, `watch`) with dynamic multi-window layouts (`grid`, `grid:RxC`, `columns`, `tri-column`, `rows`, `main-left`), ordered repeatable `--app`/`--window` selectors, `--limit`, `--keep-focus`, and safety guards.
- [`display-tool`](tools/display-tool/README.md): Instant CoreGraphics display inspection (IDs, persistent UUIDs, logical/pixel dimensions, HiDPI scale, `frame`/`visible_frame`), mirror/extend/toggle transactions (incl. batch `all`), resolution/refresh-rate switching (`WxH@Hz`, `--hidpi`/`--lodpi`), and zero-CPU `watch` hot-plug events.
- [`background-tool`](tools/background-tool/README.md): Display-UUID-targeted wallpapers, solid colors, rotation, and dynamic HEIC wallpaper generation (`solar`, `time`, `appearance`).
- [`screenshot-tool`](tools/screenshot-tool/README.md): Target apps, windows, displays (`all`), Spaces (`--return`), or regions with filename templating, burst/timelapse capture, stdout piping (`-o -`), clipboard export, and hang-guarded window capture.
- [`hot-corner-tool`](tools/hot-corner-tool/README.md): Stateless Dock triggers for Show Desktop, Mission Control, Application Windows (App Exposé), and Notification Center.

### Audio, Wireless & Media

Wireless screen/audio routing, CoreAudio hardware I/O, and local media playback *(composes closely with `display-tool`)*:

- [`airplay-tool`](tools/airplay-tool/README.md): Fast concurrent Bonjour discovery, smart AirPlay screen mirroring toggle, auto-reconnect watchdog, state waiter, Unified Log viewer, and `display-tool` mirror/extend integration.
- [`bluetooth-tool`](tools/bluetooth-tool/README.md): IOBluetooth device listing, keyboard-guarded power control, connect/disconnect/toggle read-back transactions, wait/watch streams, and Unified Log queries.
- [`audio-tool`](tools/audio-tool/README.md): CoreAudio device listing (incl. USB interfaces), default/volume/mute read-back transactions, direct IOProc playback, crash-safe WAV recording, dBFS metering, and device watching.
- [`spotify-tool`](tools/spotify-tool/README.md): Local Apple Events Spotify controller with full `Spotify.sdef` coverage, zero-CPU `DistributedNotificationCenter` `watch`/`wait`, URL↔URI normalization (preserving collaborative `?s=`/`?pt=` share params), `<track-id|1..N> in <playlist|album>` targeted playback, HD artwork URLs, smooth `--fade` volume ducking, and complete `controls.json`.

### System & Preferences

Structured, diffable macOS preference management with exact CoreFoundation type fidelity and automatic rollback:

- [`defaults-tool`](tools/defaults-tool/README.md): Read-back-verified `CFPreferences` & `.plist` CLI (`domains`, `tree`, `get`, `set`, `toggle`, `delete`, `search`, `export`, `diff`, `audit`/`check`, `apply`/`sync`, `snapshot`, `rollback`, `watch`/`tail`, `logs`, `alias`, `reload`) with lossless typed JSON manifests, stdin piping, automatic pre-apply snapshots, live key-level change streaming, and `cfprefsd` Unified Log queries.

### Composed Multi-Tool Workflows (`workflows/`)

First-class, shell-agnostic executables in `workflows/<name>/` that chain multiple primitive `*-tool` utilities with state tracking, stdin piping, structured `-j` JSON, dynamic Zsh completions, and regression tests — installed into `~/.local/bin` alongside the core tools via `scripts/install.sh`:

- [`app-to-space`](workflows/app-to-space/README.md) *(composes `spaces-tool` + `window-tool`)*: Move the current app, comma-separated/repeatable `--app` / `--window` / `--from-space` selections, or **piped stdin** (`spaces-tool windows -j`, `window-tool list -j`, or bare `wid`s) to a target Space, follow, preserve active-window focus, optionally tile in any `window-tool tile` layout (`grid`, `grid:RxC`, `columns`, `tri-column`, `main-left`, …), and revert Spaces, bounds, and focus via stateful `--undo`.

### Suite Index (`macos-gui`)

- [`macos-gui`](scripts/macos-gui/README.md): Read-only suite directory & provenance CLI (`macos-gui`, `macos-gui tree [--running]`, `macos-gui tools`, `macos-gui workflows`, `macos-gui scripts`, `macos-gui info <name>`, `-j`) showing installed status, versions, build timestamps, controls, live running processes, composed dependencies, and `scripts/install.sh`. Never wraps or replaces individual tool executables.

### Partials, Archive & Roadmap

- [`application-tools`](tools/application-tools/README.md): Post-graduation roadmap for macOS app-layer tooling (Launch Services default handlers `app-tool`, TCC privacy diagnostics); runtime window levers graduated to [`window-tool`](tools/window-tool/README.md) and preference management graduated to [`defaults-tool`](tools/defaults-tool/README.md).
- [`automation-tool`](tools/automation-tool/README.md): Archived Python OCR/Quartz prototypes and decomposition notes (`ocr-tool` / `input-tool`).
- [`osascript-tools`](tools/osascript-tools/README.md): Archived Spotify AppleScript reference (`Spotify-sdef-tool.osascript`); graduated to [`spotify-tool`](tools/spotify-tool/README.md).

---

## Symbiotic One-Liners & Multi-Tool Workflows

Each utility stays small and single-purpose while composing into high-leverage pipelines (many drop straight into `~/.zshrc` aliases or keybindings):

### Workspace & Window Choreography

```zsh
# 1. Move all windows of the currently focused app to Space 3, follow, and keep the focused window focused
WID="$(window-tool front -j | jq -r '.window.wid')" && \
  spaces-tool move --app current --space 3 --follow && \
  window-tool focus "$WID"

# 2. Same — AND arrange its first 4 windows in a 2x2 grid with focus respected
WID="$(window-tool front -j | jq -r '.window.wid')" && \
  spaces-tool move --app current --space 3 --follow && \
  window-tool focus "$WID" && \
  window-tool tile --app current grid --limit 4 --gap 8 --raise --keep-focus

# 3. Same — OR display its first 3 windows in a tri-column view with focus respected
WID="$(window-tool front -j | jq -r '.window.wid')" && \
  spaces-tool move --app current --space 3 --follow && \
  window-tool focus "$WID" && \
  window-tool tile --app current tri-column --limit 3 --gap 8 --raise --keep-focus

# 4. Switch to Space 3, vacate Space 1 into Space 3, and dynamically tile ordered multi-selections (defaults to auto-grid)
spaces-tool switch 3 && spaces-tool move --from-space 1 --space 3 && \
  window-tool tile --app Safari --app Firefox --window 123 --gap 0

# 5. Gather EVERY desktop window across all Spaces onto the current Space and arrange in a balanced grid
spaces-tool move "*" --space current && window-tool tile --all grid --gap 8 --raise --keep-focus

# 6. Focus-first master/stack coding layout on current Space, or bounce between two Spaces like `cd -`
window-tool tile --all main-left --focused-first --gap 8 --raise --keep-focus
spaces-tool switch back
```

### Displays, Wallpapers & Captures

```zsh
# 7. Monitor hot-plug daemon: auto-extend new displays, apply UUID-pinned wallpaper, and route audio
display-tool watch -j | jq -r --unbuffered 'select(.event=="display_added") | .display.uuid' | \
  while read -r uuid; do
    display-tool extend "$uuid" -q
    background-tool set ~/Pictures/desk.heic -d "$uuid" -q
    audio-tool default output "Scarlett" -q 2>/dev/null || true
  done

# 8. Distraction-free screenshot / demo prep: hide chat apps, switch to clean matte backdrop, capture, restore
window-tool hide "/Slack|Discord|Messages|Mail/"
background-tool color "#0d1117" -q
screenshot-tool -S 3 --return -d ~/Shots --template 'space{space}_{datetime}' -j
window-tool unhide all

# 9. Clean desktop/wallpaper capture without minimizing windows (hot-corner-tool + screenshot-tool)
hot-corner-tool desktop -q && sleep 0.5 && screenshot-tool -s -o ~/Desktop/clean_desk.png --force && hot-corner-tool desktop -q

# 10. Clean demo prep & macOS defaults audit/sync with automatic rollback (defaults-tool + screenshot-tool)
defaults-tool snapshot save dock finder --name pre-demo && \
  defaults-tool set dock autohide true --restart -q && \
  screenshot-tool -S 1 -o ~/Desktop/demo.png --force && \
  defaults-tool rollback latest --restart -q
defaults-tool export dock finder -k autohide -k orientation -k AppleShowAllFiles -o ~/dotfiles/macos.json
defaults-tool audit ~/dotfiles/macos.json && defaults-tool watch --once -j
```

### Audio, Wireless & Media

```zsh
# 11. Auto-pause Spotify when Bluetooth headphones disconnect (bluetooth-tool + spotify-tool)
bluetooth-tool watch -j | jq -r --unbuffered 'select(.event=="disconnected") | .device.name' | \
  while read -r _; do spotify-tool pause -q; done

# 12. Auto-pause Spotify whenever Zoom or FaceTime launches (window-tool watch + spotify-tool)
window-tool watch -j | jq -r --unbuffered 'select(.event=="app_launched" and (.app=="zoom.us" or .app=="FaceTime")) | .app' | \
  while read -r _; do spotify-tool pause -q; done

# 13. Smoothly duck Spotify while recording with audio-tool, then restore exact prior volume
OLD_VOL="$(spotify-tool volume -j | jq -r '.player.volume')"
spotify-tool volume 12 --fade 1s && audio-tool record --from "MacBook" -s 15 -o take.wav && spotify-tool volume "$OLD_VOL" --fade 1s

# 14. Cinema / AirPlay mode: pause music, connect TV in extended mode, throw Safari fullscreen onto external display
spotify-tool pause -q && airplay-tool start tv --mode extend && \
  spaces-tool move Safari external --position maximize --raise

# 15. Jump to Spotify's Space, play track #3 of a saved playlist, or set current HD album cover as wallpaper
spaces-tool switch "$(spaces-tool windows --app Spotify -j | jq -r '.windows[0].space_index')"
spotify-tool play "3 in focus"
curl -sL "$(spotify-tool track -j | jq -r '.track.artwork_url_hd')" -o /tmp/cover.jpg && background-tool set /tmp/cover.jpg
```

### Composed Workflows (Installed Binaries)

High-leverage multi-step chains graduate from ad-hoc shell functions into standalone, auto-completed executables under `workflows/`:

```zsh
# Move current app to Space 3, follow, keep focus, and tile (saves undo snapshot)
app-to-space 3
app-to-space 3 grid --limit 4
app-to-space 3 tri-column --limit 3
app-to-space 1 grid:1x5 -a Terminal,TextEdit,Finder

# Pipe filtered windows directly from spaces-tool / window-tool
spaces-tool windows --app "/Safari|Firefox/" -j | app-to-space 3 --tile columns

# Revert the last move + tile (restores Spaces, pre-tile bounds, and focus)
app-to-space --undo

# Inspect all installed tools, workflows, versions, build dates, and scripts
macos-gui
```

---

## Installation

Compile native Swift tools and symlink all binaries + Zsh completions via [`scripts/install.sh`](scripts/install.sh):

```zsh
./scripts/install.sh            # compile changed Swift tools and install symlinks
./scripts/install.sh --dry-run  # preview without modifying disk
./scripts/install.sh --rebuild  # force rebuild all Swift tools with fresh build provenance
./scripts/install.sh --uninstall
```

`install.sh` refuses (`exit 3`) if any suite tool is currently running (e.g. a `watch` daemon or wallpaper rotation) so in-place rebuilds never kill live processes. Pass `--force` to override.

Ensure your `~/.zshrc` includes:

```zsh
export PATH="$HOME/.local/bin:$PATH"
fpath=(~/.zsh/completions $fpath)
autoload -Uz compinit && compinit
```

## Versioning & Verification

- **Suite version**: Tracked in [`VERSION`](VERSION) (SemVer 2.0.0). `scripts/install.sh` embeds suite version, git commit SHA, dirty state, and UTC build timestamp into compiled binaries (`<tool> -V` or `<tool> -V -j`).
- **Controls manifests**: Tools expose a `controls.json` beside their source for `topic-get` / voice control integration (see [`AGENT.md`](AGENT.md)).
- **Regression suites**: Run any tool's contract tests directly:
  ```zsh
  ./tools/spaces-tool/check.sh
  ./tools/window-tool/check.sh
  ./tools/display-tool/check.sh
  ./tools/background-tool/check.sh
  ./tools/screenshot-tool/check.sh
  ./tools/hot-corner-tool/check.sh
  ./tools/airplay-tool/check.sh
  ./tools/audio-tool/check.sh
  ./tools/defaults-tool/check.sh
  ./tools/spotify-tool/check.sh
  ./workflows/app-to-space/check.sh
  ./scripts/macos-gui/check.sh
  ```
