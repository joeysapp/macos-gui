# `application-tools` (Roadmap — Window Controls Graduated to `window-tool`)

> **Status**: Design & roadmap notes. Not installed by `scripts/install.sh`.

All runtime window and running-application controls originally drafted here (including the archived `raise-target.sh` prototype) have graduated into native, tested suite tools:
- **Per-window & running-app levers**: [`window-tool`](../window-tool/README.md) (`running`, `list`, `front`, `raise`, `focus`, `minimize`, `unminimize`, `close`, `hide`, `unhide`, `quit`, `resize`, `tile`, `watch`).
- **Space-targeted launching**: [`spaces-tool open`](../spaces-tool/README.md) (`--space`, `--bundle`, `--new`, `--background`, `--env`).
- **Raise-and-capture**: [`screenshot-tool -a <app> --raise`](../screenshot-tool/README.md).
- **Dock workspace triggers**: [`hot-corner-tool`](../hot-corner-tool/README.md) (`desktop`, `mission-control`, `app-windows`, `notification-center`).

---

## What Genuinely Belongs Here Next (Outside `window-tool` / `spaces-tool`)

Rather than duplicating runtime window/process controls, future macOS application-layer utilities belong in three crisp, high-leverage domains:

| Proposed Tool | Domain & macOS APIs | Why It Belongs |
| --- | --- | --- |
| **`defaults-tool`** | Structured, diffable `CFPreferences` / `NSUserDefaults` wrapper for per-app `.plist` domains (`NSGlobalDomain`, `com.apple.dock`, `com.apple.finder`, third-party app domains) | Safe read-back transactions, typed JSON export/import, `--dry-run`, backup snapshots, and machine-to-machine dotfile sync — far cleaner than ad-hoc `defaults write` scripts. |
| **`app-tool` (Launch Services & Bundles)** | `NSWorkspace`, `Bundle`, `UTType`, Launch Services (`LSCopyDefaultRoleHandlerForContentType`, `LSCopyDefaultHandlerForURLScheme`) | Inspect installed `.app` bundles (bundle ID, version, arm64/x86_64/universal arch, sandbox/signing info) and read/set default file-type & URL-scheme handlers (like a native, read-back-verified `duti`). |
| **TCC / Privacy Diagnostics** | Read-only preflight APIs (`AXIsProcessTrusted`, `CGPreflightScreenCaptureAccess`, `AVCaptureDevice.authorizationStatus`, `CBCentralManager.authorization`) | Single command showing which macOS permissions the current terminal/host holds for the `macos-gui` suite, with deep links (`x-apple.systempreferences:com.apple.preference.security?Privacy_*`) to jump straight to missing grants. |

### Deliberately Avoided
- **GUI Login Items mutation via `launchctl`**: Since macOS 13+, GUI Login Items & Background Activity are managed by `SMAppService` / Background Task Management (`btm` / `sfltool dumpbtm`), which frequently drifts out of sync with direct `launchctl` edits and triggers out-of-band approval prompts. Read-only inspection is viable, but mutating GUI Login Items from CLI is intentionally avoided.
