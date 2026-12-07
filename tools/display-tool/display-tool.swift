// display-tool - native macOS display arrangement and resolution CLI via CoreGraphics & AppKit.
//
// Commands: list, status, mirror, extend, toggle, resolutions, resolution, help, version.
// Supports -j/--json across every command, read-back verification on mutations, and UUID targeting.

import Foundation
import CoreGraphics
import AppKit
import MachO

let TOOL_NAME = "display-tool"
let TOOL_VERSION = "0.2.0"
let SUITE_NAME = "macos-gui"

struct BuildMeta {
    let suiteVersion: String
    let commit: String
    let dirty: Bool
    let builtAt: String
}

let buildMeta: BuildMeta = {
    var size: UInt = 0
    if let hdr = _dyld_get_image_header(0)?.withMemoryRebound(to: mach_header_64.self, capacity: 1, { $0 }),
       let ptr = getsectiondata(hdr, "__TEXT", "__build_info", &size), size > 0 {
        let data = Data(bytes: ptr, count: Int(size))
        if let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] {
            return BuildMeta(
                suiteVersion: obj["suite_version"] as? String ?? "0.2.0-dev",
                commit: obj["commit"] as? String ?? "dev",
                dirty: obj["dirty"] as? Bool ?? false,
                builtAt: obj["built_at"] as? String ?? "unknown"
            )
        }
    }
    return BuildMeta(suiteVersion: "0.2.0-dev", commit: "dev", dirty: false, builtAt: "unknown")
}()

let BUILD_SUITE_VERSION = buildMeta.suiteVersion
let BUILD_COMMIT = buildMeta.commit
let BUILD_DIRTY = buildMeta.dirty
let BUILD_UTC = buildMeta.builtAt

enum ExitCode {
    static let ok: Int32 = 0
    static let failed: Int32 = 1
    static let usage: Int32 = 2
    static let refused: Int32 = 3
    static let unconfirmed: Int32 = 4
}

var jsonMode = false
var verboseMode = false
var quietMode = false
var dryRunMode = false
var timeoutSec: Double = 3.0
var helpTopic = ""

// MARK: - Output Helpers

func warn(_ msg: String) { fputs(msg + "\n", stderr) }
func vlog(_ msg: String) { if verboseMode { warn("\(TOOL_NAME): \(msg)") } }
func say(_ msg: String) { if !quietMode { print(msg) } }

func emitJSON(_ obj: Any) {
    if let data = try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys]),
       let str = String(data: data, encoding: .utf8) {
        print(str)
    }
}

func versionString() -> String {
    let dirty = BUILD_DIRTY ? "-dirty" : ""
    if BUILD_COMMIT == "dev" {
        return "\(TOOL_NAME) \(TOOL_VERSION) (\(SUITE_NAME) \(BUILD_SUITE_VERSION))"
    }
    return "\(TOOL_NAME) \(TOOL_VERSION) (\(SUITE_NAME) \(BUILD_SUITE_VERSION)+\(BUILD_COMMIT)\(dirty) built \(BUILD_UTC))"
}

func fail(_ message: String, code: Int32 = ExitCode.failed) -> Never {
    if jsonMode {
        emitJSON([
            "success": false,
            "code": Int(code),
            "error": message
        ])
    } else {
        warn("error: \(message)")
        if code == ExitCode.usage {
            let hint = helpTopic.isEmpty ? "\(TOOL_NAME) --help" : "\(TOOL_NAME) \(helpTopic) --help"
            warn("Run '\(hint)' for usage.")
        }
    }
    exit(code)
}

// MARK: - Display Discovery & Resolution

struct DisplayInfo {
    let index: Int
    let id: CGDirectDisplayID
    let uuid: String
    let name: String
    let isMain: Bool
    let isBuiltin: Bool
    let logicalWidth: Int
    let logicalHeight: Int
    let pixelWidth: Int
    let pixelHeight: Int
    let refreshRate: Double
    let mirrorMaster: CGDirectDisplayID

    var isMirrored: Bool { mirrorMaster != 0 }

    var jsonDict: [String: Any] {
        [
            "index": index,
            "id": Int(id),
            "uuid": uuid,
            "name": name,
            "isMain": isMain,
            "isBuiltin": isBuiltin,
            "isMirrored": isMirrored,
            "mirrorMaster": Int(mirrorMaster),
            "logicalWidth": logicalWidth,
            "logicalHeight": logicalHeight,
            "pixelWidth": pixelWidth,
            "pixelHeight": pixelHeight,
            "refreshRate": refreshRate
        ]
    }
}

func displayUUID(_ id: CGDirectDisplayID) -> String {
    if let cf = CGDisplayCreateUUIDFromDisplayID(id)?.takeRetainedValue(),
       let s = CFUUIDCreateString(nil, cf) as String? {
        return s.uppercased()
    }
    return "DISPLAY-\(id)"
}

func getOnlineDisplays() -> [DisplayInfo] {
    var count: UInt32 = 0
    CGGetOnlineDisplayList(0, nil, &count)
    guard count > 0 else { return [] }

    var displayIDs = [CGDirectDisplayID](repeating: 0, count: Int(count))
    CGGetOnlineDisplayList(count, &displayIDs, &count)

    var screensByNumber: [CGDirectDisplayID: NSScreen] = [:]
    for s in NSScreen.screens {
        let num = (s.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber)?.uint32Value ?? 0
        if num != 0 { screensByNumber[num] = s }
    }

    var result: [DisplayInfo] = []
    for (idx, id) in displayIDs.enumerated() {
        let isMain = CGDisplayIsMain(id) != 0
        let isBuiltin = CGDisplayIsBuiltin(id) != 0
        let mirrorMaster = CGDisplayMirrorsDisplay(id)
        let uuid = displayUUID(id)

        let screen = screensByNumber[id]
        let name = screen?.localizedName ?? (isBuiltin ? "Built-in Display" : "Display \(id)")

        let logicalW = Int(screen?.frame.width ?? CGFloat(CGDisplayPixelsWide(id)))
        let logicalH = Int(screen?.frame.height ?? CGFloat(CGDisplayPixelsHigh(id)))

        var pixW = CGDisplayPixelsWide(id)
        var pixH = CGDisplayPixelsHigh(id)
        var hz: Double = 60.0

        if let mode = CGDisplayCopyDisplayMode(id) {
            pixW = mode.pixelWidth
            pixH = mode.pixelHeight
            hz = mode.refreshRate
        }

        result.append(DisplayInfo(
            index: idx,
            id: id,
            uuid: uuid,
            name: name,
            isMain: isMain,
            isBuiltin: isBuiltin,
            logicalWidth: logicalW,
            logicalHeight: logicalH,
            pixelWidth: pixW,
            pixelHeight: pixH,
            refreshRate: hz,
            mirrorMaster: mirrorMaster
        ))
    }
    vlog("queried \(result.count) online display(s)")
    return result
}

func resolveTargetDisplay(query: String?, displays: [DisplayInfo], allowDefaultSecondary: Bool = false) -> DisplayInfo {
    guard !displays.isEmpty else { fail("no online displays found", code: ExitCode.failed) }

    if let q = query?.trimmingCharacters(in: .whitespacesAndNewlines), !q.isEmpty {
        let lower = q.lowercased()
        if lower == "main" || lower == "primary" {
            return displays.first(where: { $0.isMain }) ?? displays[0]
        }
        if let num = UInt32(q) {
            if let match = displays.first(where: { UInt32($0.index) == num }) { return match }
            if let match = displays.first(where: { $0.id == num }) { return match }
        }
        let upper = q.uppercased()
        let uuidMatches = displays.filter { $0.uuid == upper || $0.uuid.hasPrefix(upper) }
        if uuidMatches.count == 1 { return uuidMatches[0] }
        if uuidMatches.count > 1 {
            fail("display UUID prefix '\(q)' is ambiguous", code: ExitCode.usage)
        }
        if let exact = displays.first(where: { $0.name.lowercased() == lower }) { return exact }
        let subMatches = displays.filter { $0.name.lowercased().contains(lower) }
        if subMatches.count == 1 { return subMatches[0] }
        if subMatches.count > 1 {
            fail("display '\(q)' is ambiguous (\(subMatches.map(\.name).joined(separator: ", ")))", code: ExitCode.usage)
        }
        fail("display matching '\(q)' not found", code: ExitCode.failed)
    }

    if allowDefaultSecondary, let secondary = displays.first(where: { !$0.isMain }) {
        return secondary
    }
    return displays.first(where: { $0.isMain }) ?? displays[0]
}

// MARK: - Read-Back Display Transactions

func waitForCondition(_ check: () -> Bool) -> Bool {
    let deadline = Date().addingTimeInterval(timeoutSec)
    while true {
        if check() { return true }
        if Date() >= deadline { return false }
        usleep(40_000)
    }
}

func cmdMirror(targetArg: String?, masterArg: String?) {
    helpTopic = "mirror"
    let displays = getOnlineDisplays()
    guard displays.count > 1 else {
        fail("only 1 display connected; mirroring requires at least 2 displays", code: ExitCode.refused)
    }

    let target = resolveTargetDisplay(query: targetArg, displays: displays, allowDefaultSecondary: true)
    let master: DisplayInfo
    if let mArg = masterArg {
        master = resolveTargetDisplay(query: mArg, displays: displays)
    } else {
        master = displays.first(where: { $0.isMain && $0.id != target.id }) ?? displays[0]
    }

    if target.id == master.id {
        fail("target display and master display cannot be the same display", code: ExitCode.usage)
    }

    let t0 = DispatchTime.now().uptimeNanoseconds

    if target.mirrorMaster == master.id {
        let ms = Int((DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000)
        if jsonMode {
            emitJSON([
                "success": true, "action": "mirror", "changed": false, "dry_run": dryRunMode,
                "target": target.jsonDict, "master": master.jsonDict, "ms": ms
            ])
        } else {
            say("Display [\(target.index)] \"\(target.name)\" is already mirroring [\(master.index)] \"\(master.name)\"")
        }
        return
    }

    if dryRunMode {
        if jsonMode {
            emitJSON([
                "success": true, "action": "mirror", "changed": true, "dry_run": true,
                "target": target.jsonDict, "master": master.jsonDict
            ])
        } else {
            say("[dry-run] Would mirror [\(target.index)] \"\(target.name)\" -> [\(master.index)] \"\(master.name)\"")
        }
        return
    }

    var config: CGDisplayConfigRef?
    var err = CGBeginDisplayConfiguration(&config)
    guard err == .success, let cfg = config else {
        fail("failed to begin display configuration (\(err.rawValue))", code: ExitCode.failed)
    }

    err = CGConfigureDisplayMirrorOfDisplay(cfg, target.id, master.id)
    if err != .success {
        CGCancelDisplayConfiguration(cfg)
        fail("failed to configure mirroring (\(err.rawValue))", code: ExitCode.failed)
    }

    err = CGCompleteDisplayConfiguration(cfg, .permanently)
    if err != .success {
        fail("failed to apply display configuration (\(err.rawValue))", code: ExitCode.failed)
    }

    let confirmed = waitForCondition { CGDisplayMirrorsDisplay(target.id) == master.id }
    let ms = Int((DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000)
    guard confirmed else {
        fail("mirroring state did not read back within \(timeoutSec)s", code: ExitCode.unconfirmed)
    }

    let updated = getOnlineDisplays().first(where: { $0.id == target.id }) ?? target
    if jsonMode {
        emitJSON([
            "success": true, "action": "mirror", "changed": true,
            "target": updated.jsonDict, "master": master.jsonDict, "ms": ms
        ])
    } else {
        say("Display [\(target.index)] \"\(target.name)\" is now mirroring [\(master.index)] \"\(master.name)\" (ID: \(master.id))")
    }
}

func cmdExtend(targetArg: String?) {
    helpTopic = "extend"
    let t0 = DispatchTime.now().uptimeNanoseconds
    let displays = getOnlineDisplays()
    guard displays.count > 1 else {
        let single = displays.first
        if jsonMode {
            emitJSON([
                "success": true, "action": "extend", "changed": false,
                "target": single?.jsonDict ?? [:]
            ])
        } else {
            say("Only 1 display connected (already independent).")
        }
        return
    }

    let target = resolveTargetDisplay(query: targetArg, displays: displays, allowDefaultSecondary: true)

    if !target.isMirrored {
        let ms = Int((DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000)
        if jsonMode {
            emitJSON([
                "success": true, "action": "extend", "changed": false, "dry_run": dryRunMode,
                "target": target.jsonDict, "ms": ms
            ])
        } else {
            say("Display [\(target.index)] \"\(target.name)\" is already set to Extended Desktop")
        }
        return
    }

    if dryRunMode {
        if jsonMode {
            emitJSON([
                "success": true, "action": "extend", "changed": true, "dry_run": true,
                "target": target.jsonDict
            ])
        } else {
            say("[dry-run] Would extend [\(target.index)] \"\(target.name)\"")
        }
        return
    }

    var config: CGDisplayConfigRef?
    var err = CGBeginDisplayConfiguration(&config)
    guard err == .success, let cfg = config else {
        fail("failed to begin display configuration (\(err.rawValue))", code: ExitCode.failed)
    }

    err = CGConfigureDisplayMirrorOfDisplay(cfg, target.id, kCGNullDirectDisplay)
    if err != .success {
        CGCancelDisplayConfiguration(cfg)
        fail("failed to configure extended mode (\(err.rawValue))", code: ExitCode.failed)
    }

    err = CGCompleteDisplayConfiguration(cfg, .permanently)
    if err != .success {
        fail("failed to apply display configuration (\(err.rawValue))", code: ExitCode.failed)
    }

    let confirmed = waitForCondition { CGDisplayMirrorsDisplay(target.id) == 0 }
    let ms = Int((DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000)
    guard confirmed else {
        fail("extended mode did not read back within \(timeoutSec)s", code: ExitCode.unconfirmed)
    }

    let updated = getOnlineDisplays().first(where: { $0.id == target.id }) ?? target
    if jsonMode {
        emitJSON([
            "success": true, "action": "extend", "changed": true,
            "target": updated.jsonDict, "ms": ms
        ])
    } else {
        say("Display [\(target.index)] \"\(target.name)\" is now set to Extended Desktop (independent)")
    }
}

func cmdResolutions(targetArg: String?) {
    helpTopic = "resolutions"
    let displays = getOnlineDisplays()
    let target = resolveTargetDisplay(query: targetArg, displays: displays, allowDefaultSecondary: true)

    guard let modes = CGDisplayCopyAllDisplayModes(target.id, nil) as? [CGDisplayMode] else {
        fail("could not query display modes for [\(target.index)] \"\(target.name)\"", code: ExitCode.failed)
    }

    var seen: Set<String> = []
    var entries: [[String: Any]] = []
    var lines: [String] = []
    for mode in modes {
        let hz = Int(round(mode.refreshRate))
        let key = "\(mode.width)x\(mode.height)@\(hz)Hz (pixel: \(mode.pixelWidth)x\(mode.pixelHeight))"
        if !seen.contains(key) {
            seen.insert(key)
            lines.append(key)
            entries.append([
                "width": mode.width,
                "height": mode.height,
                "pixelWidth": mode.pixelWidth,
                "pixelHeight": mode.pixelHeight,
                "refreshRate": mode.refreshRate
            ])
        }
    }

    if jsonMode {
        emitJSON([
            "display": target.jsonDict,
            "modes": entries
        ])
        return
    }

    say("Available resolutions for [\(target.index)] \"\(target.name)\" (ID: \(target.id)):")
    for l in lines { say("  \(l)") }
}

func cmdResolution(positional: [String]) {
    helpTopic = "resolution"
    guard !positional.isEmpty else {
        fail("resolution requires [target-display] <width>x<height> [refreshRate]", code: ExitCode.usage)
    }

    var targetArg: String? = nil
    var resArg = ""
    var hzArg: Double? = nil

    if positional[0].lowercased().contains("x") && positional[0].split(separator: "x").count == 2 &&
       Int(positional[0].lowercased().split(separator: "x")[0]) != nil {
        resArg = positional[0]
        if positional.count > 1 {
            hzArg = Double(positional[1].replacingOccurrences(of: "hz", with: "", options: .caseInsensitive))
            if hzArg == nil { fail("invalid refresh rate '\(positional[1])'", code: ExitCode.usage) }
        }
    } else {
        targetArg = positional[0]
        guard positional.count >= 2 else {
            fail("missing <width>x<height> argument", code: ExitCode.usage)
        }
        resArg = positional[1]
        if positional.count > 2 {
            hzArg = Double(positional[2].replacingOccurrences(of: "hz", with: "", options: .caseInsensitive))
            if hzArg == nil { fail("invalid refresh rate '\(positional[2])'", code: ExitCode.usage) }
        }
    }

    let parts = resArg.lowercased().split(separator: "x")
    guard parts.count == 2, let w = Int(parts[0]), let h = Int(parts[1]), w > 0, h > 0 else {
        fail("invalid resolution '\(resArg)' (expected e.g. 1920x1080)", code: ExitCode.usage)
    }

    let displays = getOnlineDisplays()
    let target = resolveTargetDisplay(query: targetArg, displays: displays, allowDefaultSecondary: true)

    guard let modes = CGDisplayCopyAllDisplayModes(target.id, nil) as? [CGDisplayMode] else {
        fail("could not query display modes for display \(target.id)", code: ExitCode.failed)
    }

    var bestMode: CGDisplayMode? = nil
    for mode in modes {
        if mode.width == w && mode.height == h {
            if let targetHz = hzArg {
                if abs(mode.refreshRate - targetHz) < 1.0 {
                    bestMode = mode
                    break
                }
            } else if bestMode == nil || mode.refreshRate > bestMode!.refreshRate {
                bestMode = mode
            }
        }
    }

    guard let selected = bestMode else {
        fail("mode \(w)x\(h) not found for [\(target.index)] \"\(target.name)\". Run '\(TOOL_NAME) resolutions \(target.index)' to see available modes.", code: ExitCode.failed)
    }

    let t0 = DispatchTime.now().uptimeNanoseconds

    if target.logicalWidth == w && target.logicalHeight == h &&
       (hzArg == nil || abs(target.refreshRate - hzArg!) < 1.0) {
        let ms = Int((DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000)
        if jsonMode {
            emitJSON([
                "success": true, "action": "resolution", "changed": false, "dry_run": dryRunMode,
                "target": target.jsonDict, "ms": ms
            ])
        } else {
            say("Display [\(target.index)] \"\(target.name)\" is already at \(w)x\(h)")
        }
        return
    }

    if dryRunMode {
        if jsonMode {
            emitJSON([
                "success": true, "action": "resolution", "changed": true, "dry_run": true,
                "target": target.jsonDict,
                "requested": ["width": w, "height": h, "refreshRate": selected.refreshRate]
            ])
        } else {
            let hzStr = selected.refreshRate > 0 ? " @ \(Int(round(selected.refreshRate)))Hz" : ""
            say("[dry-run] Would set [\(target.index)] \"\(target.name)\" resolution to \(w)x\(h)\(hzStr)")
        }
        return
    }

    var config: CGDisplayConfigRef?
    var err = CGBeginDisplayConfiguration(&config)
    guard err == .success, let cfg = config else {
        fail("failed to begin display configuration (\(err.rawValue))", code: ExitCode.failed)
    }

    err = CGConfigureDisplayWithDisplayMode(cfg, target.id, selected, nil)
    guard err == .success else {
        CGCancelDisplayConfiguration(cfg)
        fail("failed to configure display mode (\(err.rawValue))", code: ExitCode.failed)
    }

    err = CGCompleteDisplayConfiguration(cfg, .permanently)
    guard err == .success else {
        fail("failed to apply display mode (\(err.rawValue))", code: ExitCode.failed)
    }

    let confirmed = waitForCondition {
        guard let cur = CGDisplayCopyDisplayMode(target.id) else { return false }
        return cur.width == w && cur.height == h
    }
    let ms = Int((DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000)
    guard confirmed else {
        fail("resolution \(w)x\(h) did not read back within \(timeoutSec)s", code: ExitCode.unconfirmed)
    }

    let updated = getOnlineDisplays().first(where: { $0.id == target.id }) ?? target
    if jsonMode {
        emitJSON([
            "success": true, "action": "resolution", "changed": true,
            "target": updated.jsonDict, "ms": ms
        ])
    } else {
        let hzStr = selected.refreshRate > 0 ? " @ \(Int(round(selected.refreshRate)))Hz" : ""
        say("Changed [\(target.index)] \"\(target.name)\" resolution to \(w)x\(h)\(hzStr)")
    }
}

func cmdList() {
    let displays = getOnlineDisplays()
    if jsonMode {
        emitJSON(displays.map(\.jsonDict))
        return
    }

    say("Found \(displays.count) online display(s):\n")
    for d in displays {
        let typeStr = d.isBuiltin ? "Built-in" : "External / AirPlay"
        let roleStr = d.isMain ? "Main Display" : "Secondary Display"
        let mirrorStr = d.isMirrored ? "Mirroring Display ID \(d.mirrorMaster)" : "Extended Desktop (Independent)"
        let hzStr = d.refreshRate > 0 ? " @ \(Int(round(d.refreshRate)))Hz" : ""

        say("  Display [\(d.index)]")
        say("    ID:          \(d.id)")
        say("    UUID:        \(d.uuid)")
        say("    Name:        \(d.name)")
        say("    Type:        \(typeStr) (\(roleStr))")
        say("    Resolution:  \(d.logicalWidth)x\(d.logicalHeight) (Physical: \(d.pixelWidth)x\(d.pixelHeight))\(hzStr)")
        say("    Mode:        \(mirrorStr)")
        say("")
    }
}

// MARK: - Help

func printUsage() {
    print("""
\(TOOL_NAME) - native macOS display arrangement and resolution CLI

Usage:
  \(TOOL_NAME) <command> [options]

Commands:
  list                                            List online displays, IDs, UUIDs, resolutions, and modes
  status                                          Alias for list
  mirror [target] [master]                        Mirror secondary/AirPlay display to master display
  extend [target]                                 Set target display to Extended Desktop (unmirror)
  toggle [target]                                 Toggle mirroring on target display
  resolutions [target]                            List supported resolutions and refresh rates (alias: modes)
  resolution [target] <WxH> [refreshRate]         Set display resolution and refresh rate (aliases: mode, res)
  help [command]                                  Show help for a command
  version                                         Show version provenance

Options:
  -j, --json            Output machine-readable JSON on stdout
  -v, --verbose         Emit diagnostics to stderr
  -q, --quiet           Suppress non-essential stdout output
  -n, --dry-run         Preview changes without modifying displays
  -t, --timeout <sec>   Read-back verification timeout (default: 3.0)
  -V, --version         Show tool and suite version provenance
  -h, --help            Show help

Exit Codes:
  0  Success / verified
  1  Failed (display/mode not found, CoreGraphics error)
  2  Usage error (invalid flag, missing or ambiguous argument)
  3  Refused (e.g. mirroring with only 1 display connected)
  4  Unconfirmed / timed out (state never read back)

Examples:
  \(TOOL_NAME) list
  \(TOOL_NAME) list -j | jq '.[] | {index, name, uuid, isMirrored}'
  \(TOOL_NAME) mirror
  \(TOOL_NAME) mirror 1 0
  \(TOOL_NAME) extend
  \(TOOL_NAME) toggle
  \(TOOL_NAME) resolutions "LG" -j
  \(TOOL_NAME) resolution "LG" 1920x1080 60
""")
}

func printCommandHelp(_ cmd: String) {
    switch cmd {
    case "list", "status":
        print("""
Usage: \(TOOL_NAME) list [options]

Lists every online display with 0-based index, CGDirectDisplayID, hardware UUID,
localized name, logical/physical resolution, refresh rate, and mirror state.

Options:
  -j, --json     Output JSON array of display objects
  -v, --verbose  Diagnostics on stderr
  -q, --quiet    Suppress stdout text
""")
    case "mirror":
        print("""
Usage: \(TOOL_NAME) mirror [target-display] [master-display] [options]

Mirrors target-display (defaults to first non-main display) onto master-display
(defaults to main display), with read-back verification.

Options:
  -n, --dry-run        Preview without applying
  -t, --timeout <sec>  Read-back timeout (default: 3.0)
  -j, --json           Output JSON transaction result
  -v, --verbose        Diagnostics on stderr
  -q, --quiet          Suppress stdout text
""")
    case "extend", "unmirror":
        print("""
Usage: \(TOOL_NAME) extend [target-display] [options]

Unmirrors target-display (defaults to first non-main display) into an independent
Extended Desktop, with read-back verification.

Options:
  -n, --dry-run        Preview without applying
  -t, --timeout <sec>  Read-back timeout (default: 3.0)
  -j, --json           Output JSON transaction result
  -v, --verbose        Diagnostics on stderr
  -q, --quiet          Suppress stdout text
""")
    case "toggle", "toggle-mirror":
        print("""
Usage: \(TOOL_NAME) toggle [target-display] [options]

Toggles target-display between Mirrored and Extended Desktop, with read-back.

Options:
  -n, --dry-run        Preview without applying
  -t, --timeout <sec>  Read-back timeout (default: 3.0)
  -j, --json           Output JSON transaction result
  -v, --verbose        Diagnostics on stderr
  -q, --quiet          Suppress stdout text
""")
    case "resolutions", "modes":
        print("""
Usage: \(TOOL_NAME) resolutions [target-display] [options]

Lists supported logical/pixel resolutions and refresh rates for target-display.

Options:
  -j, --json     Output JSON object {"display":..., "modes":[...]}
  -v, --verbose  Diagnostics on stderr
  -q, --quiet    Suppress stdout text
""")
    case "resolution", "mode", "res":
        print("""
Usage: \(TOOL_NAME) resolution [target-display] <width>x<height> [refreshRate] [options]

Sets display resolution (and optional refresh rate in Hz) with read-back verification.

Options:
  -n, --dry-run        Preview without applying
  -t, --timeout <sec>  Read-back timeout (default: 3.0)
  -j, --json           Output JSON transaction result
  -v, --verbose        Diagnostics on stderr
  -q, --quiet          Suppress stdout text
""")
    default:
        printUsage()
    }
}

// MARK: - Main CLI Entrypoint

func main() {
    let rawArgs = Array(CommandLine.arguments.dropFirst())
    if rawArgs.isEmpty {
        printUsage()
        exit(ExitCode.usage)
    }

    var positional: [String] = []
    var wantHelp = false
    var wantVersion = false

    var i = 0
    while i < rawArgs.count {
        let a = rawArgs[i]
        switch a {
        case "-j", "--json":
            jsonMode = true
        case "-v", "--verbose":
            verboseMode = true
        case "-q", "--quiet":
            quietMode = true
        case "-n", "--dry-run":
            dryRunMode = true
        case "-h", "--help":
            wantHelp = true
        case "-V", "--version":
            wantVersion = true
        case "-jv", "-vj":
            jsonMode = true; verboseMode = true
        case "-jq", "-qj":
            jsonMode = true; quietMode = true
        case "-t", "--timeout":
            i += 1
            guard i < rawArgs.count, let t = Double(rawArgs[i]), t > 0 else {
                fail("--timeout requires a positive number of seconds", code: ExitCode.usage)
            }
            timeoutSec = t
        default:
            if a.hasPrefix("-") {
                fail("unknown option '\(a)'", code: ExitCode.usage)
            }
            positional.append(a)
        }
        i += 1
    }

    if wantVersion {
        if jsonMode {
            emitJSON([
                "name": TOOL_NAME,
                "version": TOOL_VERSION,
                "suite": SUITE_NAME,
                "suite_version": BUILD_SUITE_VERSION,
                "commit": BUILD_COMMIT,
                "dirty": BUILD_DIRTY,
                "built_at": BUILD_UTC
            ])
        } else {
            print(versionString())
        }
        exit(ExitCode.ok)
    }

    if wantHelp {
        if let first = positional.first {
            printCommandHelp(first.lowercased())
        } else {
            printUsage()
        }
        exit(ExitCode.ok)
    }

    guard let cmd = positional.first?.lowercased() else {
        printUsage()
        exit(ExitCode.usage)
    }
    let rest = Array(positional.dropFirst())

    switch cmd {
    case "version":
        if jsonMode {
            emitJSON([
                "name": TOOL_NAME,
                "version": TOOL_VERSION,
                "suite": SUITE_NAME,
                "suite_version": BUILD_SUITE_VERSION,
                "commit": BUILD_COMMIT,
                "dirty": BUILD_DIRTY,
                "built_at": BUILD_UTC
            ])
        } else {
            print(versionString())
        }
        exit(ExitCode.ok)

    case "help":
        if let sub = rest.first {
            printCommandHelp(sub.lowercased())
        } else {
            printUsage()
        }
        exit(ExitCode.ok)

    case "list", "status":
        cmdList()

    case "mirror":
        let targetArg = rest.count > 0 ? rest[0] : nil
        let masterArg = rest.count > 1 ? rest[1] : nil
        cmdMirror(targetArg: targetArg, masterArg: masterArg)

    case "extend", "unmirror":
        let targetArg = rest.count > 0 ? rest[0] : nil
        cmdExtend(targetArg: targetArg)

    case "toggle", "toggle-mirror":
        helpTopic = "toggle"
        let displays = getOnlineDisplays()
        guard displays.count > 1 else {
            fail("only 1 display connected; toggle requires at least 2 displays", code: ExitCode.refused)
        }
        let targetArg = rest.count > 0 ? rest[0] : nil
        let target = resolveTargetDisplay(query: targetArg, displays: displays, allowDefaultSecondary: true)
        if target.isMirrored {
            cmdExtend(targetArg: targetArg)
        } else {
            cmdMirror(targetArg: targetArg, masterArg: nil)
        }

    case "resolutions", "modes":
        let targetArg = rest.count > 0 ? rest[0] : nil
        cmdResolutions(targetArg: targetArg)

    case "resolution", "mode", "res":
        cmdResolution(positional: rest)

    default:
        fail("unknown command '\(cmd)'. Available: list, status, mirror, extend, toggle, resolutions, resolution, help, version", code: ExitCode.usage)
    }
}

main()
