# `macos-gui` — Read-Only Suite Index & Provenance CLI

Lightweight inventory and discovery command for the `macos-gui` suite. Installed into `~/.local/bin/macos-gui` with Zsh completion `_macos-gui` via [`scripts/install.sh`](../install.sh).

Strictly read-only: never wraps or dispatches other tools (every primitive tool and composed workflow remains a standalone executable in `PATH`).

## Commands

| Command | Does |
| --- | --- |
| `macos-gui` / `list` / `status` | Show suite version, git provenance, all primitive tools, composed workflows, and maintenance scripts |
| `macos-gui tree [pattern]` | Bounded, pager-friendly visual or JSON tree of tools, workflows, controls, dependencies, and live `--running` processes (`--group kind\|domain`, `-L/--depth`, `-n/--limit`, `--ascii`) |
| `macos-gui tools` | Show primitive `tools/*-tool` binaries with install status, version, and build date |
| `macos-gui workflows` | Show composed `workflows/*` binaries with install status, version, and composed dependencies |
| `macos-gui scripts` | Show maintenance scripts (such as `scripts/install.sh`) |
| `macos-gui info <name>` | Detailed metadata for a specific tool or workflow (paths, provenance, completions, `controls.json`, tests, docs) |
| `macos-gui version` (`-V`) | Suite SemVer and git provenance (`-V -j` for JSON) |
| `macos-gui help [cmd]` (`-h`) | Global or per-command help |

## Examples

```zsh
macos-gui
macos-gui tree -L 3
macos-gui tree --running
macos-gui tree --group domain -j | jq '.root.children[] | {name, count: .meta.count}'
macos-gui -j | jq '.workflows[] | {name, status, version, composes}'
macos-gui tools -q
macos-gui info app-to-space
macos-gui info spaces-tool -j
```
