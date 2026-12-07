# macos-gui

Lightweight, native, scriptable CLI utilities bridging shell workflows and macOS's GUI layer (Spaces, displays, screenshots, wallpapers, AirPlay, CoreAudio, Bluetooth, workspace actions, and local Spotify playback).

Every tool is an independent, single-purpose executable adhering to a shared CLI contract — and intentionally engineered for **symbiotic cross-tool composition** via stable JSON/NDJSON schemas, exit codes, and `controls.json` manifests:
- **Universal flags**: `-h/--help` (global & per-subcommand), `-j/--json` (`jq`-ready single-line JSON / NDJSON streams), `-v/--verbose` (stderr diagnostics), `-q/--quiet`, and `-V/--version` (suite SemVer + commit + UTC build timestamp).
- **Read-back transactions**: Mutating verbs read current state, act only when needed (`changed: false` otherwise), verify from the OS, and exit `4` if unconfirmed.
- **Standard exit codes**: `0` ok, `1` failed, `2` usage/ambiguous, `3` refused (safety guard), `4` unconfirmed/timed out, `128+N` signal.
- **Zsh completions**: Every tool ships a dynamic `_<tool>` completion installed to `~/.zsh/completions`.

## Tools

- [`spaces-tool`](tools/spaces-tool/README.md): List displays/Spaces/windows (including inactive Spaces), switch Spaces, move windows across displays, open apps in a chosen Space, and watch Space changes — SIP-safe.
- [`screenshot-tool`](tools/screenshot-tool/README.md): Target apps, windows, displays (`all`), Spaces, or regions with filename templating, burst/timelapse capture, stdout piping (`-o -`), clipboard export, and hang-guarded window capture.
- [`display-tool`](tools/display-tool/README.md): Instant CoreGraphics display inspection (IDs, UUIDs, resolutions), mirror/extend/toggle transactions, and resolution/refresh-rate switching.
- [`airplay-tool`](tools/airplay-tool/README.md): Fast concurrent Bonjour discovery, smart AirPlay screen mirroring toggle, auto-reconnect watchdog, state waiter, Unified Log viewer, and `display-tool` mode integration.
- [`audio-tool`](tools/audio-tool/README.md): CoreAudio device listing (incl. USB interfaces), default/volume/mute read-back transactions, direct IOProc playback, crash-safe WAV recording, dBFS metering, and device watching.
- [`bluetooth-tool`](tools/bluetooth-tool/README.md): IOBluetooth device listing, keyboard-guarded power control, connect/disconnect/toggle read-back transactions, wait/watch streams, and Unified Log queries.
- [`background-tool`](tools/background-tool/README.md): Display-UUID-targeted wallpapers, solid colors, rotation, and dynamic HEIC wallpaper generation (`solar`, `time`, `appearance`).
- [`hot-corner-tool`](tools/hot-corner-tool/README.md): Stateless Dock triggers for Show Desktop, Mission Control, Application Windows (App Exposé), and Notification Center.
- [`spotify-tool`](tools/spotify-tool/README.md): Local Apple Events Spotify controller with full `Spotify.sdef` coverage, zero-CPU `DistributedNotificationCenter` `watch`/`wait`, URL↔URI normalization, aliases, smooth `--fade` volume ducking, and complete `controls.json`.
- [`window-tool`](tools/window-tool/README.md): Per-window & per-application Accessibility levers (`running`, `list`, `front`, `raise`, `focus`, `minimize`, `unminimize`, `close`, `hide`, `unhide`, `quit`, `resize`, `tile`, `watch`) with read-back transactions and safety guards.

### Design Specs & Incubating

- [`application-tools`](tools/application-tools/README.md): Archived window-focus shell prototype (`raise-target.sh`); graduated to [`window-tool`](tools/window-tool/README.md).
- [`automation-tool`](tools/automation-tool/README.md): Archived Python OCR/Quartz prototypes and decomposition notes (`ocr-tool` / `input-tool`).

## Cross-Tool Symbiosis

Tools stay modular and single-purpose while composing cleanly over JSON/NDJSON pipelines:

```zsh
# Auto-pause Spotify when Bluetooth headphones disconnect
bluetooth-tool watch -j | jq -r --unbuffered 'select(.event=="disconnected") | .device.name' | while read _; do spotify-tool pause -q; done

# Smoothly duck Spotify while recording with audio-tool, then restore
OLD_VOL="$(spotify-tool volume -j | jq -r '.player.volume')"
spotify-tool volume 12 --fade 1s && audio-tool record -d 15 -o take.wav && spotify-tool volume "$OLD_VOL" --fade 1s

# Jump to Spotify's Space or capture a window across Spaces and return
spaces-tool switch "$(spaces-tool windows --app Spotify -j | jq -r '.windows[0].space_index')"
screenshot-tool -S 3 --return -d ~/Shots --template 'space{space}_{datetime}' -j
```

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
  ./tools/screenshot-tool/check.sh
  ./tools/display-tool/check.sh
  ./tools/airplay-tool/check.sh
  ./tools/audio-tool/check.sh
  ./tools/background-tool/check.sh
  ./tools/hot-corner-tool/check.sh
  ./tools/spotify-tool/check.sh
  ./tools/window-tool/check.sh
  ```
