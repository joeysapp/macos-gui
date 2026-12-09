# `defaults-tool` — Native Read-Back-Verified macOS Preferences & Plist CLI

Type-safe, diffable, pipeable CLI over CoreFoundation `CFPreferences` and `.plist` files with read-back verification, declarative JSON manifests, automatic pre-apply snapshots & rollback, live key-level change watching (`watch` / `tail`), and `cfprefsd` Unified Log streaming (`logs`).

Part of the [`macos-gui`](../../README.md) suite — installed to `~/.local/bin/defaults-tool` with dynamic Zsh completion `_defaults-tool` via [`scripts/install.sh`](../../scripts/install.sh).

---

## Why `defaults-tool` Instead of Raw `/usr/bin/defaults`

| Pain point with `/usr/bin/defaults` | How `defaults-tool` solves it |
| --- | --- |
| Outputs non-JSON NeXTSTEP plist syntax; `plutil` fails on `Date`/`Data` | Lossless canonical JSON (`-j`) with `$type` wrappers for `date`/`data` and exact `CFBoolean` vs `Int` vs `Float` fidelity |
| Writing `"true"` can silently clobber a `bool` key into a `string` | Preserves existing key types automatically unless `--type` overrides |
| No read-back verification or idempotency | Every mutation reads before, skips no-ops (`changed: false`), synchronizes `cfprefsd`, verifies read-back, and exits `4` if unconfirmed |
| No dry-run, drift audit, or dotfile sync | `export`, `diff`, `audit`/`check` (exit `1` on drift), and `apply`/`sync` with stdin piping (`-`) and `{"$delete": true}` |
| No undo when experimenting with Dock/Finder/GlobalDomain | `apply` automatically saves a pre-apply snapshot (recording absent keys too!) so `rollback latest` restores exact prior state |
| Hard to discover which plist key System Settings just changed | `watch` / `tail` streams exact key-level `added` / `changed` / `deleted` diffs (NDJSON with `-j`) |

---

## Commands

| Command | Aliases | What it does |
| --- | --- | --- |
| `domains [pattern]` | `list` | List preference domains (`--apple`, `--third-party`, `--with-counts`, globs, `/regex/`) |
| `tree [domains...]` | — | Bounded, pager-friendly visual or JSON tree (`-L/--depth`, `-n/--limit`, `--max-nodes`, `--group`, `--diff`, `--keys-only`, `--ascii`, `-q`) |
| `get <domain> [key]` | `read` | Read one key or an entire domain (`-p/--path`, `--default`, `--effective`, `--keys`, `--match`, `--types`, `--raw`) |
| `set <domain> <key> <val>` | `write` | Type-safe read-back write (`-T/--type`, `-p/--path`, `--stdin`, `--restart`, `-n/--dry-run`) |
| `toggle <domain> <key>` | — | Flip a boolean key with read-back verification (`--strict`, `--restart`, `-n`) |
| `delete <domain> [key]` | `rm`, `unset` | Delete a key (or nested `--path`); deleting an entire domain requires `--force` (exit `3`) |
| `search <pattern>` | `find` | Search keys and/or values across domains (`-d`, `--keys-only`, `--values-only`, `--regex`, `-n/--limit`) |
| `export <domain...>` | `dump` | Export canonical diffable JSON manifest to stdout or `-o <file>` (`-k`, `--keys-from`, `--exclude`) |
| `diff <manifest\|-> [other]` | — | Diff a manifest against live macOS (or compare two manifests) |
| `audit <manifest\|->` | `check` | Same as `diff --exit-code` — exits `0` when compliant, `1` if any drift/missing/delete exists |
| `apply <manifest\|->` | `sync`, `import` | Declaratively apply manifest with auto-snapshot, read-back verification, `--restart`, and `--strict --force` |
| `snapshot <action>` | `snapshots` | `list`, `save`, `show`, `diff`, `rollback`, `delete` persistent snapshots in XDG state |
| `rollback [id\|latest]` | `restore` | Shorthand for `snapshot rollback` (restores values and deletes keys newly created since snapshot) |
| `watch [domains...]` | `tail` | Live key-level change stream (`--initial`, `--once`, `-k/--key`, `--interval`, NDJSON with `-j`) |
| `logs` | — | Query or stream (`-f`) macOS Unified Logs for `cfprefsd` / `CFPreferences` (`--last`, `-d`, `--grep`, `-n`) |
| `alias [list\|set\|remove]` | `aliases` | Inspect or manage user domain shorthand aliases in `~/.config/macos-gui/defaults_aliases.json` |
| `reload <domain...>` | `restart` | Safely restart GUI processes mapped to domains (`Dock`, `Finder`, `SystemUIServer`, `ControlCenter`, …) |
| `version` / `help [cmd]` | `-V`, `-h` | Show version provenance or global/per-subcommand help |

---

## Domain Shortcuts & Direct `.plist` Files

Built-in aliases resolve automatically (and can be extended via `defaults-tool alias set <name> <domain>`):

- `global` / `-g` → `NSGlobalDomain`
- `dock` → `com.apple.dock`
- `finder` → `com.apple.finder`
- `spaces` → `com.apple.spaces`
- `wm` / `windowmanager` → `com.apple.WindowManager`
- `screencapture` / `screenshot` → `com.apple.screencapture`
- `trackpad` → `com.apple.AppleMultitouchTrackpad`
- `controlcenter` → `com.apple.controlcenter`
- `systemuiserver` → `com.apple.systemuiserver`
- `spotlight` → `com.apple.Spotlight`
- `accessibility` → `com.apple.universalaccess`
- Any path starting with `/`, `./`, `../`, `~/` or ending in `.plist` edits that `.plist` file directly with atomic writes.

Pass `-c` / `--current-host` to target `~/Library/Preferences/ByHost` (`kCFPreferencesCurrentHost`).

---

## Manifest Schema & Machine-to-Machine Sync

`defaults-tool export` emits deterministic, git-friendly JSON (and `apply`/`diff`/`audit` also accept minimal hand-written `{"dock": {"autohide": true}}` objects):

```json
{
  "schema_version": 1,
  "tool": "defaults-tool",
  "host": "any",
  "exported_at": "2026-12-09T07:45:00.000Z",
  "macos_version": "26.5.2",
  "domains": {
    "com.apple.dock": {
      "autohide": true,
      "orientation": "left",
      "tilesize": 48,
      "show-recents": false
    },
    "com.apple.finder": {
      "AppleShowAllFiles": true,
      "OldUnusedKey": { "$delete": true }
    }
  }
}
```

Special plist types not native to JSON round-trip losslessly via `$type` wrappers:
- `{"$type": "date", "iso8601": "2026-12-09T07:45:00.000Z"}`
- `{"$type": "data", "base64": "AQID"}`
- `{"$delete": true}` (asserts the key must be removed)

---

## Examples & Symbiotic Suite Workflows

```zsh
# 1. Inspect and toggle Dock/Finder settings safely with read-back + auto-reload
defaults-tool get dock autohide --default false -j
defaults-tool toggle dock autohide --restart
defaults-tool set finder AppleShowAllFiles true --restart

# 2. Browse domains/keys/nested dicts visually (pager-ready) or as uniform JSON tree
defaults-tool tree dock finder -L 3 --limit 20 | less
defaults-tool tree --apple --group vendor -L 2
defaults-tool tree --diff ~/dotfiles/macos.json
defaults-tool tree dock -L 3 -j | jq '.root.children[0].children[] | {name, type, value}'

# 3. Discover which plist key a System Settings toggle actually modifies
defaults-tool watch --once -j

# 4. Record a curated macOS dotfile manifest, refresh its keys from live state, and audit drift
defaults-tool export dock finder -k autohide -k orientation -k AppleShowAllFiles -o ~/dotfiles/macos.json
defaults-tool export --keys-from ~/dotfiles/macos.json -o ~/dotfiles/macos.json
defaults-tool audit ~/dotfiles/macos.json

# 5. Preview, apply with automatic rollback snapshot, and undo if desired
defaults-tool apply ~/dotfiles/macos.json --dry-run
defaults-tool apply ~/dotfiles/macos.json --restart
defaults-tool rollback latest --restart

# 6. Pipe inline JSON directly from stdin
echo '{"dock":{"autohide":true,"tilesize":44}}' | defaults-tool apply - --restart

# 7. Symbiotic demo/screenshot prep (defaults-tool + window-tool + screenshot-tool)
defaults-tool snapshot save dock finder --name pre-demo
defaults-tool set dock autohide true --restart -q
defaults-tool set finder CreateDesktop false --restart -q
screenshot-tool -S 1 -o ~/Desktop/clean_demo.png --force
defaults-tool rollback latest --restart -q

# 8. Watch cfprefsd Unified Logs filtered by domain
defaults-tool logs --last 15m --domain dock
defaults-tool logs -f --domain com.apple.dock -j | jq -r '.message'
```

---

## Exit Codes & State Paths

- **Exit codes**: `0` ok/compliant, `1` failed/missing/drift (`audit`/`check`), `2` usage/bad JSON/bad regex, `3` refused (safety guard without `--force`), `4` unconfirmed read-back timeout, `128+N` signal.
- **Aliases config**: `$XDG_CONFIG_HOME/macos-gui/defaults_aliases.json` (default `~/.config/macos-gui/defaults_aliases.json`).
- **Snapshots state**: `$XDG_STATE_HOME/macos-gui/defaults_snapshots/` (default `~/.local/state/macos-gui/defaults_snapshots/`).
- **Regression suite**: `./tools/defaults-tool/check.sh`.
