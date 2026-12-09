# AGENT.md - Architecture, Conventions, and Contributor Guidelines

This document serves as the primary operational manual, design philosophy, and ruleset for agents and contributors working on the `macos-gui` repository. It consolidates the foundational rules originally established in `BUILD.md` along with subsequent architectural standards and tool additions.

---

## 1. Core Philosophy & Design Tenets

The suite provides lightweight, native, scriptable CLI utilities for macOS system management, screen mirroring, audio/display hardware routing, and workspace automation.

- **Modular Unix Philosophy**: Every tool is an independent, single-purpose executable (e.g. `airplay-tool`, `audio-tool`, `background-tool`, `bluetooth-tool`, `defaults-tool`, `display-tool`, `hot-corner-tool`, `screenshot-tool`, `spaces-tool`, `spotify-tool`, `window-tool`). Never create a monolithic wrapper that forces tools into an all-in-one executable. The read-only [`macos-gui`](scripts/macos-gui/README.md) CLI serves strictly as a suite discovery/provenance index (`list`, `tools`, `workflows`, `scripts`, `info`), never as a command dispatcher.
- **Composed Multi-Tool Workflows (`workflows/<name>/`)**: When a recurring multi-step, stateful, or multi-tool pipeline benefits from real flag parsing, stdin piping, structured JSON output, undo/state tracking, Zsh completions, and regression tests, promote it from an ad-hoc shell snippet into a first-class standalone executable under `workflows/<name>/` (peer to `tools/`):
  - Directory layout: `workflows/<name>/<name>` (executable, typically stdlib Python 3 so it is shell-agnostic with zero external `jq` dependency), `_<name>` (dynamic Zsh completion), `README.md`, `check.sh`, and optional `controls.json`.
  - Must obey the full suite CLI contract (`-h/--help`, `-j/--json`, `-v/--verbose`, `-q/--quiet`, `-V/--version` with `"kind":"workflow"` and `"composes":[...]`, `-n/--dry-run`, exit codes `0..4`, and XDG state under `~/.local/state/macos-gui/`).
  - Auto-discovered by both `scripts/install.sh` (symlinked into `~/.local/bin` and `~/.zsh/completions`) and `macos-gui workflows`.
  - First flagship instance: [`workflows/app-to-space`](workflows/app-to-space/README.md) (`spaces-tool` + `window-tool` with multi-app/stdin piping and stateful `--undo`).
- **Symbiotic Composition & Cross-Tool Interoperability (applies to `*`)**: Independence does not mean isolation. Every tool in `macos-gui` MUST be designed, implemented, and documented with an explicit eye toward **complementary and symbiotic behaviors** across the suite—recognizing where one tool's events, coordinates, or state transitions naturally drive another:
  - *Design for handoffs*: Emit stable identifiers (`wid`, `space_index`, `uuid`, `uri`, `device.name`, `event`) in single-line JSON / NDJSON streams and accept them cleanly on input so tools compose without fragile text parsing.
  - *Respect ownership boundaries*: Rather than duplicating another tool's domain (e.g. `spotify-tool` controls Spotify's internal volume while `audio-tool` owns macOS/DAC hardware routing; `screenshot-tool --space` delegates switching to `spaces-tool`; `airplay-tool --mode` delegates layout to `display-tool`), compose via clean subprocess calls, shell pipelines, or `controls.json`.
  - *Document high-leverage pairings*: Every tool's `--help` and `README.md` should highlight real-world symbiotic workflows (e.g., `bluetooth-tool watch` auto-pausing `spotify-tool`; `spotify-tool volume --fade` ducking around `audio-tool record`; `spaces-tool windows` feeding `screenshot-tool -w` or `spaces-tool switch`; `spaces-tool watch` triggering `spotify-tool` playlist aliases or `background-tool` themes).
- **Read-Back Transactions**: Any command modifying system hardware or preferences must follow a read-back transaction: read current state, apply changes only when they differ, read the state back, and report what was actually read from the system—never blindly echo what was requested. If the state never reads back within the timeout, exit with code 4.
- **Shell-Hardened & Stream-Ready**: All tools must handle redirection, subshell execution, and UNIX piping cleanly. Streaming commands (`watch`, `logs --follow`, `level --watch`) must configure stdout to be line-buffered so downstream consumers receive live events without buffering delay.
- **Pattern Matching & Group Operations (applies to window/space/display/defaults tools)**:
  - Selectors across `spaces-tool`, `window-tool`, `display-tool`, and `defaults-tool` share identical pattern syntax: `*` / `{*}` / `all` (or `--all`) for all eligible targets, globs (`*`, `?`), explicit regex (`re:<expr>`, `/<expr>/`, or `--regex`; invalid regex exits `2`), and `-a`/`--app <pattern|current>` for group operations across all windows of matching app(s) or the frontmost app (`current`).
  - `window-tool tile` additionally supports ordered, repeatable `-a/--app` & `-w/--window` selectors, `--limit`, `--keep-focus`, and dynamic multi-window layouts (`grid`, `grid:RxC`, `columns`, `tri-column`, `rows`, `main-left`, `main-right`).
  - Batch operations deduplicate targets, skip ineligible items gracefully in `skipped[]` (instead of aborting the whole batch), emit `"batch": true` with summary counts in `-j` JSON, and enforce `--force` (exit `3`) on any batch destructive verb (`close`, `quit`).
- **Hierarchical `tree` Subcommand Contract (applies to hierarchical tools: `defaults-tool`, `window-tool`, `macos-gui`, and future `spaces-tool` / `display-tool` / `audio-tool`)**:
  - Shared bounded flags: `-L/--depth <n>` (`0` = unlimited), `-n/--limit <n>` (per-node child cap, `0` = unlimited), `--max-nodes <n>` (total node budget cap, `0` = unlimited), `--group <mode>`, `--ascii` (plain `|--`/`--` fallback), `-q/--quiet` (flat `/`-delimited path lines for `grep`/`fzf`/`awk`), and `-j/--json`.
  - Pager-friendly (`$LESS`-ready): never auto-spawn a pager, keep output deterministic (sorted), emit zero forced ANSI codes when stdout is piped, and display `… (+N more)` on truncated branches.
  - Uniform, testably-true recursive JSON schema: `{"success":true,"tool":...,"depth":N,"limit":N,"max_nodes":N,"group":...,"node_count":N,"truncated":bool,"root":{"kind":...,"name":...,"meta":{...},"truncated":bool,"omitted":N,"children":[...]}}` where `count_nodes(root) == node_count` and every leaf matches its corresponding `get`/`list` query 1:1.
- **Local-IPC Boundary for Third-Party Apps**: Third-party macOS desktop app tools (like `spotify-tool`) belong in `tools/<app>-tool/` when they communicate strictly over local macOS IPC (Apple Events, Accessibility, `DistributedNotificationCenter`, local sockets/plists) with zero cloud API keys, zero OAuth flows, and zero external network calls.

---

## 2. CLI Command & Option Standards

Every tool and subcommand must strictly adhere to the following contract:

### Required Standard Flags
- **Help (`-h`, `--help`, `help`)**:
  - Global help must display an overview, available subcommands, options, exit codes, and examples.
  - Subcommands must support contextual help (e.g. `airplay-tool watch --help` or `airplay-tool help watch`).
  - Descriptions must be terse, direct, and explain the exact expected arguments.
- **JSON Output (`-j`, `--json`)**:
  - Full machine-readable structured JSON format on stdout across every command.
  - On error with `-j`: output a JSON error object (`{"error": "<msg>", "code": <code>, "success": false}`) and exit with `<code>`.
  - For streaming commands (`watch`, `logs --follow`): emit line-delimited JSON Lines (NDJSON).
- **Diagnostics (`-v`, `--verbose`)**:
  - Emits API timings, internal system queries, and detailed debug messages on stderr (leaving stdout clean for piping).
- **Quiet Mode (`-q`, `--quiet`)**:
  - Suppresses non-essential status messages for terse scripting.
- **Version (`-V`, `--version`, `version`)**:
  - Suite SemVer is tracked in the repo-root `VERSION` file.
  - `scripts/install.sh` embeds suite version, git commit SHA, dirty flag, and UTC build timestamp into every compiled Swift binary via a `__TEXT,__build_info` Mach-O JSON section (`-Xlinker -sectcreate`).
  - Human output: `<tool-name> <tool-version> (macos-gui <suite-version>+<commit>[-dirty] built <UTC>)` (or `<tool-name> <version>` for script tools).
  - JSON output (`-V -j`): `{"name":...,"version":...,"suite":"macos-gui","suite_version":...,"commit":...,"dirty":...,"built_at":...}`.

### Standard Exit Codes
All tools across the repository standardize on these exit codes:

| Code | Meaning | Example |
| --- | --- | --- |
| `0` | **Success / OK** | Command executed and verified |
| `1` | **Failed** | Runtime failure, device not found, system error |
| `2` | **Usage Error** | Missing required arguments, invalid flag, bad format |
| `3` | **Refused** | Safety guard tripped without `--force` (e.g. powering off BT with keyboard connected) |
| `4` | **Unconfirmed / Timed Out** | State never read back, wait condition timed out, toggle host discovery timed out |
| `128+N` | **Signal Termination** | Process terminated by signal `N` (SIGINT = 130) |

---

### Controls Manifest (`controls.json`)

Every tool that reads or changes the Mac's state keeps a `controls.json` beside its source (`tools/<tool>/controls.json`), naming its read-back transactions and actions as **controls**. Topic (topic-get) finds it next to the binary that `~/.local/bin/<tool>` links to, and offers each control on every Mac that has the tool: `topic devices foxy background <path>`, the Devices window, the Device Control node, and a voice line (a Voice Commands `controls` line). Adding a tool or a verb, or renaming one, needs no change outside this repo.

```json
{
  "tool": "background-tool",
  "controls": [
    {"name": "background", "says": "the picture on its displays (every display)", "value": "path",
     "get": ["get", "-j"], "read": "*.wallpaper", "set": ["set", "{value}", "-j"]},
    {"name": "displays", "says": "its displays: name, size and UUID",
     "get": ["list", "-j"], "read": "*", "show": "{name} {resolution} {uuid}"}
  ]
}
```

- `tool`: the binary's name as installed (`install.sh`'s link). A renamed tool renames it here in the same commit.
- Each control: `name` (lowercase letters, digits, hyphens; once published it never changes, since voice lines and sketches name it), `says` (one line: what it is), `phrases` (how it's said aloud; default: the name with spaces), then one of:
  - **`get`**, and optionally **`set`**: arguments after the tool's name. `get` prints `-j` JSON; `read` is a dotted path into it (`*` is every item: several items are read back together), and `show` words each item from its fields (`{name} {resolution}`). `set` puts the value at `{value}`; `value` is its kind (`on-off`, `percent`, `number` for a whole number in digits, `path` for a whole path, `text`, or `enum:a|b|c`), checked before anything runs, and `values` is how a person reads it. A voice line says a `number` as `{n: number}`. The tool's own read-back stands (exit 4 unconfirmed), and Topic asks `get` again until the value shows.
  - **`do`**: an action with nothing to read back (`hot-corner-tool desktop -j`); its `-j` answer's `success` is the result. Topic runs it only when it's named, never when it reads a device's controls. A `do` may take a value as `set` does: `{value}` in its arguments, `value` its kind, `values` how a person reads it, checked by kind before it runs (`spaces-tool move front --space {value} -j`, a `number`). That's for an action whose state can't be asked back afterwards (the window moved to another Space; a playlist has no readable context): `success` is the result, and the tool's own read-back stands (exit 4 unconfirmed).
- `fragile` (any control): one line saying why it can misfire. A control that drives the GUI (synthetic mouse or keys) or a private API can misfire while someone uses the Mac, on unusual windows, or after a macOS update. Topic shows the reason and still offers the control, voice included.
- `settle`: seconds a read-back may take (default 3).
- List only what is safe to trigger from a voice line: never a verb that destroys data or needs `--force`.

---

## 3. Zsh Autocompletions

- Every command must ship with a corresponding Zsh completion file prefixed with an underscore (e.g. `tools/airplay-tool/_airplay-tool`).
- Completions must support all subcommands, global flags, and command-specific options.
- Dynamic completion should be implemented wherever possible:
  - Aliases dynamically read from `~/.config/macos-gui/*_aliases.json`.
  - Discovered / cached devices dynamically read from `~/.cache/macos-gui/` or `tool list -j`.
- Symlinks to completions are installed into `~/.zsh/completions` via `scripts/install.sh`.

---

## 4. State & Configuration Paths

Persistent data follows XDG specifications and macOS conventions, honoring environment variables:

- **State Directory (`$XDG_STATE_HOME/macos-gui` or `~/.local/state/macos-gui`)**:
  - Tracks last-connected hosts, active modes, workflow undo snapshots, and preference snapshots (e.g. `airplay_state.json`, `defaults_snapshots/`).
- **Config Directory (`$XDG_CONFIG_HOME/macos-gui` or `~/.config/macos-gui`)**:
  - User-defined shorthand aliases (e.g. `airplay_aliases.json`, `bluetooth_aliases.json`, `audio_aliases.json`, `defaults_aliases.json`).
- **Cache Directory (`$XDG_CACHE_HOME/macos-gui` or `~/.cache/macos-gui`)**:
  - Transient discovery cache (e.g. `airplay_cache.json`).

---

## 5. Installation & Safety Rules

- The 11 standardized suite tools (`airplay-tool`, `audio-tool`, `background-tool`, `bluetooth-tool`, `defaults-tool`, `display-tool`, `hot-corner-tool`, `screenshot-tool`, `spaces-tool`, `spotify-tool`, `window-tool`), all composed workflows in `workflows/*` (e.g. `app-to-space`), the read-only `macos-gui` suite index CLI (`scripts/macos-gui`), and their completions are installed via [`scripts/install.sh`](scripts/install.sh).
- **Clean Installation**: `install.sh` automatically cleans up obsolete legacy symlinks (`airplay`, `airplay_connect`, `audio`, `bluetooth`, `background_set`, `background-set`, `display_ctl`, `clipboard-network`).
- **In-Use Guard**: `install.sh` refuses (exit 3) if any tool in the suite is actively running (e.g. background watch daemon or audio stream) to prevent in-place binary overwrite corruption during Swift compilation. Use `--force` to bypass when intended.
- **Dry Run**: `scripts/install.sh --dry-run` previews all symlink, cleanup, and compilation actions without modifying disk.

---

## 6. Git & Development Rules

- **Commit Messages**:
  - Must be **single-line** and **strictly under 120 characters**.
  - Must serve as clear, concise at-a-glance headers.
  - Detailed design rationales and rules belong in the documentation (`README.md`, `AGENT.md`), not multiline commit messages.
- **Author Identity**:
  - Commits must use the repository's configured local git `user.name` and `user.email` (never override or hardcode author credentials in scripts or docs).
- **Branching & Worktrees**:
  - Builds and feature work should take place in dedicated working branches or worktrees to prevent workspace distraction and conflicts.
- **Testing & Verification**:
  - Never commit regressions without verifying against existing test suites (`tools/*/check.sh`, `workflows/*/check.sh`, and `scripts/macos-gui/check.sh`).

---

## 7. Future Roadmap

- **Launch Services & Bundles (`app-tool`)**: Inspect `.app` bundles (bundle ID, version, architecture, signing) and read/set default file-type and URL-scheme handlers with read-back verification.
- **TCC / Privacy Diagnostics**: Read-only preflight check showing which macOS privacy grants (`Accessibility`, `Screen Recording`, `Microphone`, `Bluetooth`, `Automation`) the active terminal holds, with deep links to System Settings.
