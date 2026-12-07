# `spotify-tool` — native macOS Spotify playback CLI

Native Swift CLI controlling local **Spotify.app** directly via single-round-trip Apple Events (`NSAppleScript`) and zero-CPU `DistributedNotificationCenter` push events. Strictly honors the `macos-gui` **Local-IPC Boundary**: zero OAuth tokens, zero cloud API keys, zero external network calls, and zero accidental launches of Spotify on read commands.

---

## Commands

| Command | Aliases | Does |
| --- | --- | --- |
| `status` | — | Live synchronized snapshot: state, progress bar, volume, shuffle/repeat, version, and current track (`--format <tpl>` supported) |
| `track` | `now` | Full `Spotify.sdef` track metadata, canonical HTTPS URL, `artwork_url` + upgraded `artwork_url_hd`, `--copy [url\|uri\|title\|artwork\|artwork-hd]`, `--open`, `--format` |
| `play [uri\|url\|alias]` | — | Resume playback, play any URI/URL/alias (including schemeless `open.spotify.com/...` & `?s=`/`?pt=` params), play `<track-id\|uri> in <context>`, or jump to 1-based `<N> in <playlist\|album>` (`--in`, `--index`, `--launch`) |
| `pause` | — | Pause playback with read-back verification (`changed:false` if already paused) |
| `toggle` | `playpause` | Toggle play/pause and verify the new state (`--launch` optional) |
| `state [playing\|paused\|toggle]` | — | Explicit 1:1 player state read/write (exact `"playing"` / `"paused"` contract for `controls.json` and automation hooks) |
| `next` | — | Skip forward (`next track`) and read back the new track |
| `prev` | `previous` | Previous track / restart (`--restart` always seeks to `0:00`; `--force-prev` double-taps if `position > 3s`) |
| `seek [pos]` | `pos`, `position` | Read or scrub `player position`: seconds (`90`), `mm:ss` (`1:30`), `hh:mm:ss`, percent (`50%`), relative (`+15`, `-10`, `-10%`), `start`, `half` |
| `volume [level]` | `vol` | Read or set Spotify's internal `sound volume` (`0..100`, `+N`, `-N`, `mute`, `unmute`, `toggle-mute`, `--fade <dur>`) |
| `shuffle [on\|off\|toggle]` | — | Read or set `shuffling` (exits `3` Refused if `shuffling_enabled` is `false` unless `--force`) |
| `repeat [on\|off\|toggle]` | — | Read or set `repeating` (exits `3` Refused if `repeating_enabled` is `false` unless `--force`) |
| `watch` | — | Zero-CPU live event stream via `com.spotify.client.PlaybackStateChanged` + app lifecycle notifications (`--initial`, `--format`, `--record-history`, NDJSON with `-j`) |
| `wait <condition>` | — | Block via push notifications until `playing`, `paused`, `stopped`, `running`, `quit`, `track-change`, or `track-end` (`-t <dur>`, exit `4` on timeout) |
| `alias <list\|get\|set\|rm>` | `aliases` | Save/resolve friendly shorthand URIs & URLs in `~/.config/macos-gui/spotify_aliases.json` (preserves `?s=`/`?pt=` share URLs via `get --share-url`) |
| `history` | — | Local capped NDJSON ring log (max 500 entries) in `~/.local/state/macos-gui/spotify_history.ndjson` (`--limit`, `--record`, `--clear`) |
| `launch` | `open` | Launch `Spotify.app` (`-g`/`--background`) and confirm Apple Event readiness |
| `quit` | — | Cleanly quit `Spotify.app` (Standard Suite `quit`) and confirm process exit |
| `help [cmd]` | `-h`, `--help` | Global or per-command help |
| `version` | `-V`, `--version` | Tool and `macos-gui` suite SemVer + commit + UTC build provenance |

## Global Options & Exit Codes

- **`-j, --json`**: Compact single-line JSON on stdout (`jq`-ready; NDJSON for `watch`).
- **`-v, --verbose`**: Apple Event timings, notification payloads, and diagnostics on stderr.
- **`-q, --quiet`**: Suppress non-essential human output.
- **`-V, --version`**: Suite and tool version provenance (`-V -j` for JSON).
- **`-h, --help`**: Global or subcommand help.

| Code | Meaning |
| --- | --- |
| `0` | Success / read-back confirmed |
| `1` | Failed (Spotify not running/installed, Automation TCC denied, alias not found) |
| `2` | Usage error (bad URI/URL, invalid seek/volume syntax, unknown flag) |
| `3` | Refused (`shuffle` / `repeat` disabled in current context without `--force`) |
| `4` | Unconfirmed / timed out (state never read back or `wait` timed out) |
| `128+N` | Terminated by signal `N` (e.g. `wait` interrupted by Ctrl-C = `130`) |

---

## Complete `Spotify.sdef` Coverage & `controls.json`

Every property and command in `/Applications/Spotify.app/Contents/Resources/Spotify.sdef` (both `Spotify Suite` and `Standard Suite`) is mapped 1:1 in both `spotify-tool -j` output and [`controls.json`](controls.json) so external orchestrators (like `topic-get`, voice commands, dashboards, or scripts) can read and drive the entire surface without glue code:

- **Application (`player.*` + `running`)**: `app_name` (`name`), `version`, `frontmost`, `state` (`player state`), `position_s` (`player position`), `volume` (`sound volume`), `shuffling`, `shuffling_enabled` (`shuffling enabled`), `repeating`, `repeating_enabled` (`repeating enabled`), `current track` (`track`).
- **Track (`track.*`)**: `id`, `uri`, `spotify_url` (`spotify url`), `url` (derived canonical `https://open.spotify.com/...`), `name`, `artist`, `album`, `album_artist`, `duration_ms` & `duration_s` (normalized from Spotify's ms), `track_number`, `disc_number`, `played_count`, `starred` (safely `null` when Spotify throws), `popularity` (legacy, safely `null`), `artwork_url`.
- **Commands**: `play`, `pause`, `playpause` (`toggle`), `next track` (`next`), `previous track` (`prev`, `prev --force-prev`, `prev --restart`), `play track <uri> [in context <ctx>]` (`play` / `spotify-play-uri`), `launch`, `quit`, plus `volume toggle-mute`, `alias list`, and `history`.
- **`spotify-play-uri` is a `do` that takes a value**, not a `get`/`set`: Spotify can't be asked which playlist, album, or artist it's playing, so a context URI or an alias never reads back as `track.uri`. `play`'s own read-back is the answer (playing, and for a track URI that track; exit 4 unconfirmed). `spotify-track` and `spotify-track-id` still read what's playing.

### Verified `Spotify.sdef` Quirks Handled Automatically
- **Duration units**: `Spotify.sdef` labels `duration` as seconds, but Spotify.app returns **milliseconds** — `spotify-tool` exposes both `duration_ms` and `duration_s` plus `duration_fmt`.
- **Deprecated / removed properties**: `starred` throws an AppleEvent handler error on Spotify 1.3.x and `popularity` was removed from modern `.sdef`; both are wrapped in `try` blocks and emit clean JSON `null` when unavailable.
- **Volume ±1 rounding**: Setting Spotify's internal `sound volume` occasionally reads back ±1 integer off; read-back verification tolerates ±1 while always reporting the exact read-back integer.
- **`pReE` sdef collision**: Spotify's `.sdef` assigns the same four-char code (`pReE`) to both `shuffling enabled` and `repeating enabled`, which can cause both to report `false` in some contexts — pass `--force` on `shuffle`/`repeat` to attempt anyway and rely on read-back confirmation.
- **No accidental app launches**: Read-only commands (`status`, `track`, `seek`, `volume`, `shuffle`, `repeat`, `watch`) inspect `NSRunningApplication` for `com.spotify.client` first and never wake a closed Spotify.app.
- **URL query parameter preservation (`?s=` / `?pt=` collaborative playlist links)**: `open.spotify.com/...`, `play.spotify.com/...` (with or without `https://`), and `spotify:...` targets with query strings (`?si=...`, `?s=...`, `?pt=...`) are parsed cleanly for AppleScript playback while preserving the original share URL in `share_url` / `query_params`. `alias set` preserves query-bearing URLs so collaborative playlist edit links (which silently degrade to view-only if `?s=`/`?pt=` is stripped) are retrievable anytime via `spotify-tool alias get <name> --share-url` (pass `--strip-query` to opt out).
- **Targeted context playback (`<track-id> in <context>` & `1..N in <context>`)**: Works in both unquoted CLI (`spotify-tool play 7IjFVDzHNxAAWoMwl2XRm5 in focus`, `spotify-tool play 3 in focus`) and single-string voice/control calls (`"3 in focus"`, `"track 3 in focus"`, `"<track> in <playlist>"`). Because `Spotify.sdef` does not expose playlist track listings, index playback (`1..N`) temporarily disables shuffle (unless `--keep-shuffle`), starts the context at track 1, and steps `N - 1` times via read-back-verified `next track` hops, restoring shuffle afterward.
- **High-res album artwork (`artwork_url_hd`) & music-video thumbnail gotcha**: Spotify desktop's `artwork url of current track` usually returns an `i.scdn.co/image/<prefix><hash>` URL where `ab67616d00004851` is 64×64, `ab67616d00001e02` is 300×300, and `ab67616d0000b273` is 640×640. `spotify-tool` exposes `track.artwork_url_hd` (and `--copy artwork-hd` / `--open artwork-hd` / `{artwork_url_hd}`) purely locally by upgrading known 64px/300px prefixes to `b273`. For tracks with an attached music video, Spotify desktop occasionally returns a low-res video frame URL directly instead of the album cover — in that case, fetch the album cover via Spotify's public, zero-auth oEmbed endpoint from your shell (keeping networking outside `spotify-tool`):
  ```zsh
  curl -s "https://open.spotify.com/oembed?url=$(spotify-tool track -f '{url}')" | jq -r '.thumbnail_url' | sed 's/ab67616d00001e02/ab67616d0000b273/'
  ```
- **Outside Local-IPC scope**: Repeat-one vs repeat-context, Spotify Connect device switching, queue mutation, and library search are not exposed in `Spotify.sdef` and intentionally remain out of scope (zero cloud APIs).

---

## Cross-Tool Symbiosis & Unique Examples

`spotify-tool` is designed to compose seamlessly with the rest of `macos-gui` via single-line JSON, NDJSON streams, exit codes, and shared XDG conventions:

```zsh
# 1. "Stop after this song" (zero-CPU push wait!)
spotify-tool wait track-end && spotify-tool pause

# 2. Auto-pause Spotify when Bluetooth headphones disconnect (bluetooth-tool + spotify-tool)
bluetooth-tool watch -j | jq -r --unbuffered 'select(.event=="disconnected") | .device.name' | \
  while read -r dev; do spotify-tool pause -q; done

# 3. Smoothly duck Spotify while recording a voice memo via audio-tool, then fade back up
OLD_VOL="$(spotify-tool volume -j | jq -r '.player.volume')"
spotify-tool volume 12 --fade 1.2s
audio-tool record --duration 15 -o ~/Desktop/memo.wav
spotify-tool volume "$OLD_VOL" --fade 1.2s

# 4. Jump straight to whichever Space Spotify is living on (spaces-tool + spotify-tool)
spaces-tool switch "$(spaces-tool windows --app Spotify -j | jq -r '.windows[0].space_index')"

# 5. Pair workspace mood playlists with Space switches (spaces-tool watch + spotify-tool aliases)
spotify-tool alias set deep-work "https://open.spotify.com/playlist/3pCz4zMeSm7yIU7fslKih1"
spaces-tool watch -j | jq -r --unbuffered '.now.index' | while read -r idx; do
  [[ "$idx" == "3" ]] && spotify-tool play deep-work -q
done

# 6. Movie / AirPlay mode: pause Spotify when mirroring starts (airplay-tool + spotify-tool)
spotify-tool pause -q && airplay-tool connect tv --mode extend

# 7. Live status-bar / tmux / OBS ticker with zero polling CPU
spotify-tool watch --initial -f '{state_icon} {artist} — {name} [{duration_fmt}]'

# 8. Capture Spotify + track metadata side-by-side (screenshot-tool + spotify-tool)
SLUG="$(spotify-tool track -f '{artist}_{name}' | tr ' /' '__')"
screenshot-tool -a Spotify --no-shadow -o ~/Desktop/"spotify_${SLUG}.png" --force

# 9. Download 640x640 HD album art (or use as desktop wallpaper with background-tool!)
curl -sL "$(spotify-tool track -j | jq -r '.track.artwork_url_hd')" -o /tmp/cover.jpg

# 10. Targeted track/index playback & collaborative playlist share URL preservation
spotify-tool alias set collab "https://open.spotify.com/playlist/3pCz4zMeSm7yIU7fslKih1?s=editToken"
spotify-tool alias get collab --share-url          # preserves ?s= edit permissions
spotify-tool play 7IjFVDzHNxAAWoMwl2XRm5 in collab
spotify-tool play "3 in collab"                    # also works via voice (spotify-play-uri)
spotify-tool track --copy artwork-hd
spotify-tool seek -15
spotify-tool seek 50%
spotify-tool watch --record-history -j >> ~/.local/state/macos-gui/spotify_events.ndjson
```

## Permissions

Requires **Automation -> Spotify** permission (*System Settings > Privacy & Security > Automation*) for the terminal/host running `spotify-tool`. `Info.plist` embeds `NSAppleEventsUsageDescription` directly inside the compiled binary.
