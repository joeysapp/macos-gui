// display-tool - native macOS display arrangement, geometry, resolution, and hot-plug watch CLI.
//
// Commands: list, status, mirror, extend, toggle, resolutions, resolution, watch, help, version.
// Supports -j/--json across every command, read-back verification on mutations, wildcard/regex
// matching, persistent UUID targeting, and zero-CPU CoreGraphics reconfiguration watching.

import Foundation
import CoreGraphics
import AppKit
import MachO
import Darwin

let TOOL_NAME = "display-tool"
let TOOL_VERSION = "0.3.0"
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
                suiteVersion: obj["suite_version"] as? String ?? "0.4.0-dev",
                commit: obj["commit"] as? String ?? "dev",
                dirty: obj["dirty"] as? Bool ?? false,
                builtAt: obj["built_at"] as? String ?? "unknown"
            )
        }
    }
    return BuildMeta(suiteVersion: "0.4.0-dev", commit: "dev", dirty: false, builtAt: "unknown")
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

func nowISO8601() -> String {
    let f = ISO8601DateFormatter()
    f.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
    return f.string(from: Date())
}

func emitJSON(_ obj: Any) {
    if let data = try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys]),
       let str = String(data: data, encoding: .utf8) {
        print(str)
        fflush(stdout)
    }
}

func versionString() -> String {
    let dirty = BUILD_DIRTY ? "-dirty" : ""
    if BUILD_COMMIT == "dev" {
        return "\(TOOL_NAME) \(TOOL_VERSION) (\(SUITE_NAME) \(BUILD_SUITE_VERSION))"
    }
    return "\(TOOL_NAME) \(TOOL_VERSION) (\(SUITE_NAME) \(BUILD_SUITE_VERSION)+\(BUILD_COMMIT)\(dirty) built \(BUILD_UTC))"
}

func fail(_ message: String, code: Int32 = ExitCode.failed, extra: [String: Any] = [:]) -> Never {
    if jsonMode {
        var obj: [String: Any] = [
            "success": false,
            "code": Int(code),
            "error": message
        ]
        for (k, v) in extra { obj[k] = v }
        emitJSON(obj)
    } else {
        warn("error: \(message)")
        if code == ExitCode.usage {
            let hint = helpTopic.isEmpty ? "\(TOOL_NAME) --help" : "\(TOOL_NAME) \(helpTopic) --help"
            warn("Run '\(hint)' for usage.")
        }
    }
    exit(code)
}

// MARK: - Wildcard / Glob / Regex Pattern Matching (Shared Suite Contract)

struct StringMatcher {
    enum Mode {
        case all
        case substring(String)
        case glob(NSRegularExpression)
        case regex(NSRegularExpression)
    }
    let raw: String
    let mode: Mode
    var isExplicitPattern: Bool {
        switch mode {
        case .all, .glob, .regex: return true
        case .substring: return false
        }
    }

    static func compile(_ raw: String, forceRegex: Bool = false) -> StringMatcher {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if !forceRegex && isAllKeyword(trimmed) {
            return StringMatcher(raw: trimmed, mode: .all)
        }
        if forceRegex {
            return compileRegex(trimmed, raw: trimmed)
        }
        if trimmed.lowercased().hasPrefix("re:") {
            let expr = String(trimmed.dropFirst(3))
            guard !expr.isEmpty else { fail("empty regex pattern '\(trimmed)'", code: ExitCode.usage) }
            return compileRegex(expr, raw: trimmed)
        }
        if trimmed.count >= 2 && trimmed.hasPrefix("/") && trimmed.hasSuffix("/") {
            let expr = String(trimmed.dropFirst().dropLast())
            guard !expr.isEmpty else { fail("empty regex pattern '\(trimmed)'", code: ExitCode.usage) }
            return compileRegex(expr, raw: trimmed)
        }
        if trimmed.contains("*") || trimmed.contains("?") {
            var pattern = "^"
            for ch in trimmed {
                switch ch {
                case "*": pattern += ".*"
                case "?": pattern += "."
                default: pattern += NSRegularExpression.escapedPattern(for: String(ch))
                }
            }
            pattern += "$"
            do {
                let re = try NSRegularExpression(pattern: pattern, options: [.caseInsensitive])
                return StringMatcher(raw: trimmed, mode: .glob(re))
            } catch {
                fail("invalid wildcard pattern '\(trimmed)': \(error.localizedDescription)", code: ExitCode.usage)
            }
        }
        return StringMatcher(raw: trimmed, mode: .substring(trimmed.lowercased()))
    }

    private static func compileRegex(_ expr: String, raw: String) -> StringMatcher {
        do {
            let re = try NSRegularExpression(pattern: expr, options: [.caseInsensitive])
            return StringMatcher(raw: raw, mode: .regex(re))
        } catch {
            fail("invalid regex '\(raw)': \(error.localizedDescription)", code: ExitCode.usage)
        }
    }

    func matches(_ candidate: String) -> Bool {
        switch mode {
        case .all:
            return true
        case .substring(let needle):
            return candidate.lowercased().contains(needle)
        case .glob(let re), .regex(let re):
            let range = NSRange(candidate.startIndex..<candidate.endIndex, in: candidate)
            return re.firstMatch(in: candidate, options: [], range: range) != nil
        }
    }

    func matchesExact(_ candidate: String) -> Bool {
        switch mode {
        case .substring(let needle): return candidate.lowercased() == needle
        default: return matches(candidate)
        }
    }
}

func isAllKeyword(_ s: String) -> Bool {
    let l = s.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    return l == "*" || l == "{*}" || l == "all"
}

func isBatchQuery(_ query: String?, forceRegex: Bool) -> Bool {
    guard let q = query, !q.isEmpty else { return false }
    if forceRegex { return true }
    if isAllKeyword(q) { return true }
    let t = q.trimmingCharacters(in: .whitespacesAndNewlines)
    if t.lowercased().hasPrefix("re:") || (t.count >= 2 && t.hasPrefix("/") && t.hasSuffix("/")) { return true }
    return t.contains("*") || t.contains("?")
}

// MARK: - Display Discovery & Geometry

struct RectBox {
    let x: Double
    let y: Double
    let width: Double
    let height: Double

    var jsonDict: [String: Any] {
        ["x": Int(round(x)), "y": Int(round(y)), "width": Int(round(width)), "height": Int(round(height))]
    }
}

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
    let scale: Double
    let hidpi: Bool
    let rotation: Double
    let frame: RectBox
    let visibleFrame: RectBox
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
            "refreshRate": refreshRate,
            "scale": scale,
            "hidpi": hidpi,
            "rotation": rotation,
            "frame": frame.jsonDict,
            "visible_frame": visibleFrame.jsonDict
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
    let screens = NSScreen.screens
    for s in screens {
        let num = (s.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber)?.uint32Value ?? 0
        if num != 0 { screensByNumber[num] = s }
    }
    // Primary display height in Cocoa coords for flipping NSScreen.visibleFrame -> CG top-left coords
    let mainCGHeight: Double = {
        if let mainID = displayIDs.first(where: { CGDisplayIsMain($0) != 0 }) {
            return Double(CGDisplayBounds(mainID).height)
        }
        return Double(screens.first?.frame.height ?? 0)
    }()

    var result: [DisplayInfo] = []
    for (idx, id) in displayIDs.enumerated() {
        let isMain = CGDisplayIsMain(id) != 0
        let isBuiltin = CGDisplayIsBuiltin(id) != 0
        let mirrorMaster = CGDisplayMirrorsDisplay(id)
        let uuid = displayUUID(id)
        let cgBounds = CGDisplayBounds(id)
        let rotation = CGDisplayRotation(id)

        let screen = screensByNumber[id]
        let name = screen?.localizedName ?? (isBuiltin ? "Built-in Display" : "Display \(id)")

        let logicalW = Int(round(screen?.frame.width ?? cgBounds.width))
        let logicalH = Int(round(screen?.frame.height ?? cgBounds.height))

        var pixW = CGDisplayPixelsWide(id)
        var pixH = CGDisplayPixelsHigh(id)
        var hz: Double = 60.0

        if let mode = CGDisplayCopyDisplayMode(id) {
            pixW = mode.pixelWidth
            pixH = mode.pixelHeight
            hz = mode.refreshRate
        }

        let scale: Double = {
            if let sf = screen?.backingScaleFactor, sf > 0 { return Double(sf) }
            if logicalW > 0 { return Double(pixW) / Double(logicalW) }
            return 1.0
        }()
        let hidpi = (pixW > logicalW) || (scale > 1.01)

        let frame = RectBox(
            x: Double(cgBounds.origin.x),
            y: Double(cgBounds.origin.y),
            width: Double(cgBounds.size.width),
            height: Double(cgBounds.size.height)
        )
        let visFrame: RectBox = {
            if let vf = screen?.visibleFrame, mainCGHeight > 0 {
                let topY = mainCGHeight - Double(vf.origin.y + vf.size.height)
                return RectBox(x: Double(vf.origin.x), y: topY, width: Double(vf.size.width), height: Double(vf.size.height))
            }
            return frame
        }()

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
            scale: scale,
            hidpi: hidpi,
            rotation: rotation,
            frame: frame,
            visibleFrame: visFrame,
            mirrorMaster: mirrorMaster
        ))
    }
    vlog("queried \(result.count) online display(s)")
    return result
}

func resolveDisplaysMatching(query: String?, displays: [DisplayInfo], forceRegex: Bool = false) -> [DisplayInfo] {
    guard !displays.isEmpty else { return [] }
    guard let raw = query?.trimmingCharacters(in: .whitespacesAndNewlines), !raw.isEmpty else {
        return displays
    }
    let lower = raw.lowercased()
    if !forceRegex {
        if isAllKeyword(raw) { return displays }
        if lower == "main" || lower == "primary" || lower == "active" {
            return displays.filter { $0.isMain }
        }
        if lower == "secondary" || lower == "other" {
            return displays.filter { !$0.isMain }
        }
        if lower == "external" {
            return displays.filter { !$0.isBuiltin }
        }
        if lower == "builtin" || lower == "built-in" {
            return displays.filter { $0.isBuiltin }
        }
        if let num = UInt32(raw) {
            if let match = displays.first(where: { UInt32($0.index) == num }) { return [match] }
            if let match = displays.first(where: { $0.id == num }) { return [match] }
            return []
        }
        let upper = raw.uppercased()
        let uuidMatches = displays.filter { $0.uuid == upper || $0.uuid.hasPrefix(upper) }
        if !uuidMatches.isEmpty { return uuidMatches }
    }

    let matcher = StringMatcher.compile(raw, forceRegex: forceRegex)
    if !matcher.isExplicitPattern {
        let exact = displays.filter { matcher.matchesExact($0.name) }
        if !exact.isEmpty { return exact }
    }
    return displays.filter { matcher.matches($0.name) || matcher.matches($0.uuid) }
}

func resolveTargetDisplay(query: String?, displays: [DisplayInfo], allowDefaultSecondary: Bool = false, forceRegex: Bool = false) -> DisplayInfo {
    guard !displays.isEmpty else { fail("no online displays found", code: ExitCode.failed) }

    if let q = query?.trimmingCharacters(in: .whitespacesAndNewlines), !q.isEmpty {
        let matches = resolveDisplaysMatching(query: q, displays: displays, forceRegex: forceRegex)
        if matches.count == 1 { return matches[0] }
        if matches.count > 1 {
            let names = matches.map { "[\($0.index)] \($0.name)" }.joined(separator: ", ")
            fail("display '\(q)' is ambiguous (\(names))", code: ExitCode.usage)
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

func applyMirror(target: DisplayInfo, master: DisplayInfo) -> (changed: Bool, updated: DisplayInfo, error: (String, Int32)?) {
    if target.mirrorMaster == master.id {
        return (false, target, nil)
    }
    if dryRunMode {
        return (true, target, nil)
    }
    var config: CGDisplayConfigRef?
    var err = CGBeginDisplayConfiguration(&config)
    guard err == .success, let cfg = config else {
        return (false, target, ("failed to begin display configuration (\(err.rawValue))", ExitCode.failed))
    }
    err = CGConfigureDisplayMirrorOfDisplay(cfg, target.id, master.id)
    if err != .success {
        CGCancelDisplayConfiguration(cfg)
        return (false, target, ("failed to configure mirroring (\(err.rawValue))", ExitCode.failed))
    }
    err = CGCompleteDisplayConfiguration(cfg, .permanently)
    if err != .success {
        return (false, target, ("failed to apply display configuration (\(err.rawValue))", ExitCode.failed))
    }
    let confirmed = waitForCondition { CGDisplayMirrorsDisplay(target.id) == master.id }
    guard confirmed else {
        return (false, target, ("mirroring state did not read back within \(timeoutSec)s", ExitCode.unconfirmed))
    }
    let updated = getOnlineDisplays().first(where: { $0.id == target.id }) ?? target
    return (true, updated, nil)
}

func applyExtend(target: DisplayInfo) -> (changed: Bool, updated: DisplayInfo, error: (String, Int32)?) {
    if !target.isMirrored {
        return (false, target, nil)
    }
    if dryRunMode {
        return (true, target, nil)
    }
    var config: CGDisplayConfigRef?
    var err = CGBeginDisplayConfiguration(&config)
    guard err == .success, let cfg = config else {
        return (false, target, ("failed to begin display configuration (\(err.rawValue))", ExitCode.failed))
    }
    err = CGConfigureDisplayMirrorOfDisplay(cfg, target.id, kCGNullDirectDisplay)
    if err != .success {
        CGCancelDisplayConfiguration(cfg)
        return (false, target, ("failed to configure extended mode (\(err.rawValue))", ExitCode.failed))
    }
    err = CGCompleteDisplayConfiguration(cfg, .permanently)
    if err != .success {
        return (false, target, ("failed to apply display configuration (\(err.rawValue))", ExitCode.failed))
    }
    let confirmed = waitForCondition { CGDisplayMirrorsDisplay(target.id) == 0 }
    guard confirmed else {
        return (false, target, ("extended mode did not read back within \(timeoutSec)s", ExitCode.unconfirmed))
    }
    let updated = getOnlineDisplays().first(where: { $0.id == target.id }) ?? target
    return (true, updated, nil)
}

func cmdMirror(targetArg: String?, masterArg: String?, selectAll: Bool, forceRegex: Bool) {
    helpTopic = "mirror"
    let displays = getOnlineDisplays()
    guard displays.count > 1 else {
        fail("only 1 display connected; mirroring requires at least 2 displays", code: ExitCode.refused)
    }

    let t0 = DispatchTime.now().uptimeNanoseconds
    let batch = selectAll || isBatchQuery(targetArg, forceRegex: forceRegex)
    if batch {
        let master: DisplayInfo
        if let mArg = masterArg {
            master = resolveTargetDisplay(query: mArg, displays: displays)
        } else {
            master = displays.first(where: { $0.isMain }) ?? displays[0]
        }
        let matched = resolveDisplaysMatching(query: selectAll ? "*" : targetArg, displays: displays, forceRegex: forceRegex)
        guard !matched.isEmpty else {
            fail("no displays matched '\(targetArg ?? "*")'", code: ExitCode.failed)
        }
        var changedList: [[String: Any]] = []
        var unchangedCount = 0
        var skipped: [[String: Any]] = []
        for d in matched {
            if d.id == master.id {
                skipped.append(["index": d.index, "id": Int(d.id), "name": d.name, "reason": "is_master"])
                continue
            }
            let res = applyMirror(target: d, master: master)
            if let (msg, code) = res.error { fail(msg, code: code) }
            if res.changed { changedList.append(res.updated.jsonDict) } else { unchangedCount += 1 }
        }
        let ms = Int((DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000)
        if jsonMode {
            emitJSON([
                "success": true, "batch": true, "action": "mirror",
                "changed": !changedList.isEmpty, "dry_run": dryRunMode,
                "master": master.jsonDict,
                "matched": matched.count, "changed_count": changedList.count,
                "unchanged_count": unchangedCount, "skipped_count": skipped.count,
                "displays": changedList, "skipped": skipped, "ms": ms
            ])
        } else if dryRunMode {
            say("[dry-run] Would mirror \(changedList.count) display(s) -> [\(master.index)] \"\(master.name)\" (unchanged: \(unchangedCount), skipped: \(skipped.count))")
        } else {
            say("Mirrored \(changedList.count) display(s) -> [\(master.index)] \"\(master.name)\" (unchanged: \(unchangedCount), skipped: \(skipped.count), \(ms)ms)")
        }
        return
    }

    let target = resolveTargetDisplay(query: targetArg, displays: displays, allowDefaultSecondary: true, forceRegex: forceRegex)
    let master: DisplayInfo
    if let mArg = masterArg {
        master = resolveTargetDisplay(query: mArg, displays: displays)
    } else {
        master = displays.first(where: { $0.isMain && $0.id != target.id }) ?? displays[0]
    }
    if target.id == master.id {
        fail("target display and master display cannot be the same display", code: ExitCode.usage)
    }

    let res = applyMirror(target: target, master: master)
    if let (msg, code) = res.error { fail(msg, code: code) }
    let ms = Int((DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000)

    if !res.changed {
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
                "target": target.jsonDict, "master": master.jsonDict, "ms": ms
            ])
        } else {
            say("[dry-run] Would mirror [\(target.index)] \"\(target.name)\" -> [\(master.index)] \"\(master.name)\"")
        }
        return
    }

    if jsonMode {
        emitJSON([
            "success": true, "action": "mirror", "changed": true, "dry_run": false,
            "target": res.updated.jsonDict, "master": master.jsonDict, "ms": ms
        ])
    } else {
        say("Display [\(target.index)] \"\(target.name)\" is now mirroring [\(master.index)] \"\(master.name)\" (ID: \(master.id))")
    }
}

func cmdExtend(targetArg: String?, selectAll: Bool, forceRegex: Bool) {
    helpTopic = "extend"
    let t0 = DispatchTime.now().uptimeNanoseconds
    let displays = getOnlineDisplays()
    guard displays.count > 1 else {
        let single = displays.first
        let ms = Int((DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000)
        if jsonMode {
            var payload: [String: Any] = [
                "success": true, "action": "extend", "changed": false, "dry_run": dryRunMode,
                "target": single?.jsonDict ?? [:], "ms": ms
            ]
            if selectAll || isBatchQuery(targetArg, forceRegex: forceRegex) {
                payload["batch"] = true
                payload["matched"] = displays.count
                payload["changed_count"] = 0
                payload["unchanged_count"] = displays.count
                payload["skipped_count"] = 0
                payload["displays"] = []
                payload["skipped"] = []
            }
            emitJSON(payload)
        } else {
            say("Only 1 display connected (already independent).")
        }
        return
    }

    let batch = selectAll || isBatchQuery(targetArg, forceRegex: forceRegex)
    if batch {
        let matched = resolveDisplaysMatching(query: selectAll ? "*" : targetArg, displays: displays, forceRegex: forceRegex)
        guard !matched.isEmpty else {
            fail("no displays matched '\(targetArg ?? "*")'", code: ExitCode.failed)
        }
        var changedList: [[String: Any]] = []
        var unchangedCount = 0
        for d in matched {
            let res = applyExtend(target: d)
            if let (msg, code) = res.error { fail(msg, code: code) }
            if res.changed { changedList.append(res.updated.jsonDict) } else { unchangedCount += 1 }
        }
        let ms = Int((DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000)
        if jsonMode {
            emitJSON([
                "success": true, "batch": true, "action": "extend",
                "changed": !changedList.isEmpty, "dry_run": dryRunMode,
                "matched": matched.count, "changed_count": changedList.count,
                "unchanged_count": unchangedCount, "skipped_count": 0,
                "displays": changedList, "skipped": [], "ms": ms
            ])
        } else if dryRunMode {
            say("[dry-run] Would extend \(changedList.count) display(s) (unchanged: \(unchangedCount))")
        } else {
            say("Extended \(changedList.count) display(s) (unchanged: \(unchangedCount), \(ms)ms)")
        }
        return
    }

    let target = resolveTargetDisplay(query: targetArg, displays: displays, allowDefaultSecondary: true, forceRegex: forceRegex)
    let res = applyExtend(target: target)
    if let (msg, code) = res.error { fail(msg, code: code) }
    let ms = Int((DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000)

    if !res.changed {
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
                "target": target.jsonDict, "ms": ms
            ])
        } else {
            say("[dry-run] Would extend [\(target.index)] \"\(target.name)\"")
        }
        return
    }

    if jsonMode {
        emitJSON([
            "success": true, "action": "extend", "changed": true, "dry_run": false,
            "target": res.updated.jsonDict, "ms": ms
        ])
    } else {
        say("Display [\(target.index)] \"\(target.name)\" is now set to Extended Desktop (independent)")
    }
}

func cmdResolutions(targetArg: String?, hidpiOnly: Bool, currentOnly: Bool, forceRegex: Bool) {
    helpTopic = "resolutions"
    let displays = getOnlineDisplays()
    let target = resolveTargetDisplay(query: targetArg, displays: displays, allowDefaultSecondary: true, forceRegex: forceRegex)

    let opts = [kCGDisplayShowDuplicateLowResolutionModes as String: kCFBooleanTrue as Any] as CFDictionary
    guard let modes = CGDisplayCopyAllDisplayModes(target.id, opts) as? [CGDisplayMode] else {
        fail("could not query display modes for [\(target.index)] \"\(target.name)\"", code: ExitCode.failed)
    }

    let curMode = CGDisplayCopyDisplayMode(target.id)
    let curW = curMode?.width ?? target.logicalWidth
    let curH = curMode?.height ?? target.logicalHeight
    let curPW = curMode?.pixelWidth ?? target.pixelWidth
    let curPH = curMode?.pixelHeight ?? target.pixelHeight
    let curHz = Int(round(curMode?.refreshRate ?? target.refreshRate))

    struct ModeEntry {
        let width: Int
        let height: Int
        let pixelWidth: Int
        let pixelHeight: Int
        let refreshRate: Double
        let hidpi: Bool
        let scale: Double
        let isCurrent: Bool
    }

    var seen: Set<String> = []
    var list: [ModeEntry] = []
    for mode in modes {
        let hz = Int(round(mode.refreshRate))
        let key = "\(mode.width)x\(mode.height)@\(hz):\(mode.pixelWidth)x\(mode.pixelHeight)"
        guard seen.insert(key).inserted else { continue }
        let hidpi = mode.pixelWidth > mode.width
        let scale = mode.width > 0 ? Double(mode.pixelWidth) / Double(mode.width) : 1.0
        let isCur = (mode.width == curW && mode.height == curH && mode.pixelWidth == curPW && mode.pixelHeight == curPH && hz == curHz)
        if hidpiOnly && !hidpi { continue }
        if currentOnly && !isCur { continue }
        list.append(ModeEntry(
            width: mode.width, height: mode.height,
            pixelWidth: mode.pixelWidth, pixelHeight: mode.pixelHeight,
            refreshRate: mode.refreshRate, hidpi: hidpi, scale: scale, isCurrent: isCur
        ))
    }

    list.sort { a, b in
        if a.width != b.width { return a.width > b.width }
        if a.height != b.height { return a.height > b.height }
        if a.hidpi != b.hidpi { return a.hidpi && !b.hidpi }
        return a.refreshRate > b.refreshRate
    }

    if jsonMode {
        let entries: [[String: Any]] = list.map { m in
            [
                "width": m.width,
                "height": m.height,
                "pixelWidth": m.pixelWidth,
                "pixelHeight": m.pixelHeight,
                "refreshRate": m.refreshRate,
                "hidpi": m.hidpi,
                "scale": m.scale,
                "current": m.isCurrent
            ]
        }
        emitJSON([
            "display": target.jsonDict,
            "count": entries.count,
            "modes": entries
        ])
        return
    }

    say("Available resolutions for [\(target.index)] \"\(target.name)\" (ID: \(target.id)):")
    for m in list {
        let mark = m.isCurrent ? "*" : " "
        let hz = Int(round(m.refreshRate))
        let hzStr = hz > 0 ? "@\(hz)Hz" : ""
        let hiStr = m.hidpi ? " [HiDPI]" : ""
        say(" \(mark) \(m.width)x\(m.height)\(hzStr) (pixel: \(m.pixelWidth)x\(m.pixelHeight))\(hiStr)")
    }
}

func parseResolutionSpec(_ raw: String) -> (w: Int, h: Int, inlineHz: Double?)? {
    let lower = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    var resPart = lower
    var inlineHz: Double? = nil
    if let atIdx = lower.firstIndex(of: "@") {
        resPart = String(lower[..<atIdx])
        let hzRaw = String(lower[lower.index(after: atIdx)...]).replacingOccurrences(of: "hz", with: "")
        guard let hz = Double(hzRaw), hz > 0 else { return nil }
        inlineHz = hz
    }
    let parts = resPart.split(separator: "x")
    guard parts.count == 2, let w = Int(parts[0]), let h = Int(parts[1]), w > 0, h > 0 else {
        return nil
    }
    return (w, h, inlineHz)
}

func cmdResolution(positional: [String], preferHiDPI: Bool?, forceRegex: Bool) {
    helpTopic = "resolution"
    guard !positional.isEmpty else {
        fail("resolution requires [target-display] <width>x<height>[@Hz] [refreshRate]", code: ExitCode.usage)
    }

    var targetArg: String? = nil
    var resArg = ""
    var hzArg: Double? = nil

    if parseResolutionSpec(positional[0]) != nil {
        resArg = positional[0]
        if positional.count > 1 {
            hzArg = Double(positional[1].replacingOccurrences(of: "hz", with: "", options: .caseInsensitive))
            if hzArg == nil || hzArg! <= 0 { fail("invalid refresh rate '\(positional[1])'", code: ExitCode.usage) }
        }
    } else {
        targetArg = positional[0]
        guard positional.count >= 2 else {
            fail("missing <width>x<height> argument", code: ExitCode.usage)
        }
        resArg = positional[1]
        if positional.count > 2 {
            hzArg = Double(positional[2].replacingOccurrences(of: "hz", with: "", options: .caseInsensitive))
            if hzArg == nil || hzArg! <= 0 { fail("invalid refresh rate '\(positional[2])'", code: ExitCode.usage) }
        }
    }

    guard let parsed = parseResolutionSpec(resArg) else {
        fail("invalid resolution '\(resArg)' (expected e.g. 1920x1080 or 1920x1080@60)", code: ExitCode.usage)
    }
    let w = parsed.w
    let h = parsed.h
    if let ihz = parsed.inlineHz {
        if hzArg != nil { fail("refresh rate specified both inline (@Hz) and as separate argument", code: ExitCode.usage) }
        hzArg = ihz
    }

    let displays = getOnlineDisplays()
    let target = resolveTargetDisplay(query: targetArg, displays: displays, allowDefaultSecondary: true, forceRegex: forceRegex)

    let opts = [kCGDisplayShowDuplicateLowResolutionModes as String: kCFBooleanTrue as Any] as CFDictionary
    guard let modes = CGDisplayCopyAllDisplayModes(target.id, opts) as? [CGDisplayMode] else {
        fail("could not query display modes for display \(target.id)", code: ExitCode.failed)
    }

    let matching = modes.filter { mode in
        guard mode.width == w && mode.height == h else { return false }
        if let targetHz = hzArg, abs(mode.refreshRate - targetHz) >= 1.0 { return false }
        if let wantHi = preferHiDPI {
            let isHi = mode.pixelWidth > mode.width
            if isHi != wantHi { return false }
        }
        return true
    }

    // Prefer HiDPI by default when preferHiDPI is nil, then highest refresh rate
    let selected = matching.sorted { a, b in
        let aHi = a.pixelWidth > a.width
        let bHi = b.pixelWidth > b.width
        if aHi != bHi { return aHi && !bHi }
        return a.refreshRate > b.refreshRate
    }.first

    guard let chosen = selected else {
        let hzDesc = hzArg.map { "@\(Int(round($0)))Hz" } ?? ""
        fail("mode \(w)x\(h)\(hzDesc) not found for [\(target.index)] \"\(target.name)\". Run '\(TOOL_NAME) resolutions \(target.index)' to see available modes.", code: ExitCode.failed)
    }

    let t0 = DispatchTime.now().uptimeNanoseconds
    let chosenHiDPI = chosen.pixelWidth > chosen.width

    if target.logicalWidth == w && target.logicalHeight == h &&
       target.pixelWidth == chosen.pixelWidth && target.pixelHeight == chosen.pixelHeight &&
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
        let ms = Int((DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000)
        if jsonMode {
            emitJSON([
                "success": true, "action": "resolution", "changed": true, "dry_run": true,
                "target": target.jsonDict,
                "requested": [
                    "width": w, "height": h,
                    "pixelWidth": chosen.pixelWidth, "pixelHeight": chosen.pixelHeight,
                    "refreshRate": chosen.refreshRate, "hidpi": chosenHiDPI
                ],
                "ms": ms
            ])
        } else {
            let hzStr = chosen.refreshRate > 0 ? " @ \(Int(round(chosen.refreshRate)))Hz" : ""
            let hiStr = chosenHiDPI ? " [HiDPI]" : ""
            say("[dry-run] Would set [\(target.index)] \"\(target.name)\" resolution to \(w)x\(h)\(hzStr)\(hiStr)")
        }
        return
    }

    var config: CGDisplayConfigRef?
    var err = CGBeginDisplayConfiguration(&config)
    guard err == .success, let cfg = config else {
        fail("failed to begin display configuration (\(err.rawValue))", code: ExitCode.failed)
    }

    err = CGConfigureDisplayWithDisplayMode(cfg, target.id, chosen, nil)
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
        let hzOK = hzArg == nil || abs(cur.refreshRate - hzArg!) < 1.0
        return cur.width == w && cur.height == h && cur.pixelWidth == chosen.pixelWidth && hzOK
    }
    let ms = Int((DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000)
    guard confirmed else {
        fail("resolution \(w)x\(h) did not read back within \(timeoutSec)s", code: ExitCode.unconfirmed)
    }

    let updated = getOnlineDisplays().first(where: { $0.id == target.id }) ?? target
    if jsonMode {
        emitJSON([
            "success": true, "action": "resolution", "changed": true, "dry_run": false,
            "target": updated.jsonDict, "ms": ms
        ])
    } else {
        let hzStr = chosen.refreshRate > 0 ? " @ \(Int(round(chosen.refreshRate)))Hz" : ""
        let hiStr = chosenHiDPI ? " [HiDPI]" : ""
        say("Changed [\(target.index)] \"\(target.name)\" resolution to \(w)x\(h)\(hzStr)\(hiStr)")
    }
}

func cmdList(filterQuery: String?, builtinOnly: Bool, externalOnly: Bool, mirroredOnly: Bool, forceRegex: Bool) {
    helpTopic = "list"
    var displays = getOnlineDisplays()
    if let q = filterQuery {
        displays = resolveDisplaysMatching(query: q, displays: displays, forceRegex: forceRegex)
    }
    if builtinOnly { displays = displays.filter { $0.isBuiltin } }
    if externalOnly { displays = displays.filter { !$0.isBuiltin } }
    if mirroredOnly { displays = displays.filter { $0.isMirrored } }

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
        let hiStr = d.hidpi ? " [HiDPI \(String(format: "%.0f", d.scale))x]" : ""

        say("  Display [\(d.index)]")
        say("    ID:          \(d.id)")
        say("    UUID:        \(d.uuid)")
        say("    Name:        \(d.name)")
        say("    Type:        \(typeStr) (\(roleStr))")
        say("    Resolution:  \(d.logicalWidth)x\(d.logicalHeight) (Physical: \(d.pixelWidth)x\(d.pixelHeight))\(hzStr)\(hiStr)")
        say("    Frame:       \(Int(d.frame.x)),\(Int(d.frame.y)) \(Int(d.frame.width))x\(Int(d.frame.height)) (Visible: \(Int(d.visibleFrame.x)),\(Int(d.visibleFrame.y)) \(Int(d.visibleFrame.width))x\(Int(d.visibleFrame.height)))")
        say("    Mode:        \(mirrorStr)")
        say("")
    }
}

// MARK: - Live Display Watch (Zero-CPU CoreGraphics Reconfiguration Stream)

func decodeChangeFlags(_ flags: CGDisplayChangeSummaryFlags) -> [String] {
    var out: [String] = []
    if flags.contains(.addFlag) { out.append("added") }
    if flags.contains(.removeFlag) { out.append("removed") }
    if flags.contains(.setMainFlag) { out.append("set_main") }
    if flags.contains(.setModeFlag) { out.append("set_mode") }
    if flags.contains(.movedFlag) { out.append("moved") }
    if flags.contains(.enabledFlag) { out.append("enabled") }
    if flags.contains(.disabledFlag) { out.append("disabled") }
    if flags.contains(.mirrorFlag) { out.append("mirrored") }
    if flags.contains(.unMirrorFlag) { out.append("unmirrored") }
    if flags.contains(.desktopShapeChangedFlag) { out.append("desktop_shape_changed") }
    return out
}

func primaryEventName(_ flags: CGDisplayChangeSummaryFlags) -> String {
    if flags.contains(.addFlag) { return "display_added" }
    if flags.contains(.removeFlag) { return "display_removed" }
    if flags.contains(.mirrorFlag) { return "display_mirrored" }
    if flags.contains(.unMirrorFlag) { return "display_unmirrored" }
    if flags.contains(.setModeFlag) { return "mode_changed" }
    if flags.contains(.setMainFlag) { return "main_changed" }
    return "display_reconfigured"
}

func emitWatchEvent(event: String, displayID: CGDirectDisplayID?, flags: [String]) {
    let displays = getOnlineDisplays()
    let matchedDisp = displayID.flatMap { id in displays.first(where: { $0.id == id }) }
    if jsonMode {
        var obj: [String: Any] = [
            "at": nowISO8601(),
            "event": event,
            "flags": flags,
            "count": displays.count,
            "displays": displays.map(\.jsonDict)
        ]
        if let did = displayID { obj["display_id"] = Int(did) }
        if let d = matchedDisp { obj["display"] = d.jsonDict }
        emitJSON(obj)
    } else {
        let flagStr = flags.isEmpty ? "" : " [\(flags.joined(separator: ","))]"
        if let d = matchedDisp {
            say("\(nowISO8601()) \(event): [\(d.index)] \"\(d.name)\" (\(d.logicalWidth)x\(d.logicalHeight))\(flagStr)")
        } else if let did = displayID {
            say("\(nowISO8601()) \(event): display_id=\(did)\(flagStr) (online: \(displays.count))")
        } else {
            let names = displays.map { "[\($0.index)] \($0.name)" }.joined(separator: ", ")
            say("\(nowISO8601()) \(event): \(displays.count) display(s): \(names)")
        }
        fflush(stdout)
    }
}

let displayReconfigCallback: CGDisplayReconfigurationCallBack = { displayID, flags, _ in
    // Ignore beginConfiguration notifications; emit once reconfiguration completes
    if flags.contains(.beginConfigurationFlag) { return }
    let flagNames = decodeChangeFlags(flags)
    let ev = primaryEventName(flags)
    vlog("reconfig display=\(displayID) flags=\(flagNames.joined(separator: ","))")
    emitWatchEvent(event: ev, displayID: displayID, flags: flagNames)
}

func cmdWatch(initial: Bool) {
    helpTopic = "watch"
    setvbuf(stdout, nil, _IOLBF, 0)

    // Clean exit 0 on Ctrl-C / SIGTERM
    signal(SIGINT, SIG_IGN)
    signal(SIGTERM, SIG_IGN)
    let sigInt = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
    sigInt.setEventHandler { exit(ExitCode.ok) }
    sigInt.resume()
    let sigTerm = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .main)
    sigTerm.setEventHandler { exit(ExitCode.ok) }
    sigTerm.resume()

    let err = CGDisplayRegisterReconfigurationCallback(displayReconfigCallback, nil)
    guard err == .success else {
        fail("failed to register display reconfiguration callback (\(err.rawValue))", code: ExitCode.failed)
    }

    if initial {
        emitWatchEvent(event: "initial", displayID: nil, flags: [])
    }

    // Run CFRunLoop so CoreGraphics reconfiguration callbacks fire with zero polling CPU
    _ = NSApplication.shared
    RunLoop.main.run()
}

// MARK: - Help

func printUsage() {
    print("""
\(TOOL_NAME) - native macOS display arrangement, geometry, resolution, and watch CLI

Usage:
  \(TOOL_NAME) <command> [options]

Commands:
  list [pattern]                                  List online displays, UUIDs, frames, HiDPI, modes (alias: status)
  mirror [target] [master]                        Mirror secondary/AirPlay display(s) onto master
  extend [target]                                 Set target display(s) to Extended Desktop (alias: unmirror)
  toggle [target]                                 Toggle mirroring on target display (alias: toggle-mirror)
  resolutions [target]                            List supported modes with HiDPI & active markers (alias: modes)
  resolution [target] <WxH>[@Hz] [Hz]             Set resolution & refresh rate with read-back (aliases: mode, res)
  watch                                           Stream live display plug/unplug/mirror/mode events (NDJSON with -j)
  help [command]                                  Show help for a command
  version                                         Show tool and suite version provenance

Selectors & Key Subcommand Flags:
  target           index (0, 1), CGDirectDisplayID, UUID/prefix, name, main, secondary, external, builtin
  wildcards/regex  '*' | all | --all, globs ('Built*', 'LG?'), regex ('re:^LG', '/LG|Dell/', --regex)
  list filters     --builtin, --external, --mirrored, --regex
  mode options     --hidpi, --lodpi, --current (for resolutions/resolution)
  watch options    --initial (emit current display snapshot on startup)

Global Options:
  -j, --json            Output machine-readable JSON on stdout (NDJSON for watch)
  -v, --verbose         Emit diagnostics to stderr
  -q, --quiet           Suppress non-essential stdout output
  -n, --dry-run         Preview changes without modifying displays
  -t, --timeout <sec>   Read-back verification timeout (default: 3.0)
  -V, --version         Show tool and suite version provenance
  -h, --help            Show help (use '<command> --help' for subcommand details)

Exit Codes:
  0  Success / verified
  1  Failed (display/mode not found, CoreGraphics error)
  2  Usage error (invalid flag, bad regex, missing or ambiguous argument)
  3  Refused (e.g. mirroring with only 1 display connected)
  4  Unconfirmed / timed out (state never read back)

Examples:
  \(TOOL_NAME) list
  \(TOOL_NAME) list --external -j | jq '.[] | {index, name, uuid, isMirrored, frame}'
  \(TOOL_NAME) mirror "LG*" main
  \(TOOL_NAME) extend all
  \(TOOL_NAME) toggle -j
  \(TOOL_NAME) resolutions external --hidpi
  \(TOOL_NAME) resolution "LG" 2560x1440@60 --hidpi
  \(TOOL_NAME) watch --initial -j
""")
}

func printCommandHelp(_ cmd: String) {
    switch cmd {
    case "list", "status":
        print("""
Usage: \(TOOL_NAME) list [pattern] [options]

Lists online displays with 0-based index, CGDirectDisplayID, hardware UUID,
localized name, logical/pixel resolution, refresh rate, HiDPI scale, frame,
visible_frame, rotation, and mirror state.

Options:
  --builtin      Only built-in displays
  --external     Only external / AirPlay displays
  --mirrored     Only mirrored displays
  --regex        Treat [pattern] as a regular expression
  -j, --json     Output JSON array of display objects
  -v, --verbose  Diagnostics on stderr
  -q, --quiet    Suppress stdout text

Examples:
  \(TOOL_NAME) list
  \(TOOL_NAME) list --external -j
  \(TOOL_NAME) list "/LG|Studio/" -j
""")
    case "mirror":
        print("""
Usage: \(TOOL_NAME) mirror [target-display] [master-display] [options]

Mirrors target-display (defaults to first non-main display) onto master-display
(defaults to main display), with read-back verification. Supports '*', 'all',
'--all', globs, and regex to mirror multiple displays in batch.

Options:
  --all                Mirror all non-master displays onto master
  --regex              Treat target-display as a regular expression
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
Extended Desktop, with read-back verification. Pass '*', 'all', or '--all' to
unmirror every mirrored display.

Options:
  --all                Unmirror all mirrored displays
  --regex              Treat target-display as a regular expression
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
  --regex              Treat target-display as a regular expression
  -n, --dry-run        Preview without applying
  -t, --timeout <sec>  Read-back timeout (default: 3.0)
  -j, --json           Output JSON transaction result
  -v, --verbose        Diagnostics on stderr
  -q, --quiet          Suppress stdout text
""")
    case "resolutions", "modes":
        print("""
Usage: \(TOOL_NAME) resolutions [target-display] [options]

Lists supported logical/pixel resolutions, refresh rates, HiDPI scale, and
marks the currently active mode with '*'.

Options:
  --hidpi        Show only HiDPI / Retina scaled modes
  --current      Show only the currently active mode
  --regex        Treat target-display as a regular expression
  -j, --json     Output JSON object {"display":..., "count":..., "modes":[...]}
  -v, --verbose  Diagnostics on stderr
  -q, --quiet    Suppress stdout text
""")
    case "resolution", "mode", "res":
        print("""
Usage: \(TOOL_NAME) resolution [target-display] <width>x<height>[@Hz] [refreshRate] [options]

Sets display resolution (and optional refresh rate in Hz) with read-back verification.
Prefers HiDPI modes by default unless --lodpi is given.

Options:
  --hidpi              Require a HiDPI / Retina scaled mode
  --lodpi              Require a non-HiDPI (1x) mode
  --regex              Treat target-display as a regular expression
  -n, --dry-run        Preview without applying
  -t, --timeout <sec>  Read-back timeout (default: 3.0)
  -j, --json           Output JSON transaction result
  -v, --verbose        Diagnostics on stderr
  -q, --quiet          Suppress stdout text

Examples:
  \(TOOL_NAME) resolution external 2560x1440@60
  \(TOOL_NAME) resolution "LG" 1920x1080 60 --hidpi --dry-run -j
""")
    case "watch":
        print("""
Usage: \(TOOL_NAME) watch [options]

Streams live CoreGraphics display reconfiguration events (plug, unplug, AirPlay,
mirror/extend, resolution changes) with zero polling CPU. Exits 0 on Ctrl-C.

Options:
  --initial      Emit current display snapshot immediately on startup
  -j, --json     Emit line-delimited JSON (NDJSON)
  -v, --verbose  Diagnostics on stderr
  -q, --quiet    Suppress stdout text

Examples:
  \(TOOL_NAME) watch --initial
  \(TOOL_NAME) watch -j | jq -r --unbuffered 'select(.event=="display_added") | .display.name'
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
    var selectAll = false
    var forceRegex = false
    var builtinOnly = false
    var externalOnly = false
    var mirroredOnly = false
    var hidpiFlag = false
    var lodpiFlag = false
    var currentOnly = false
    var watchInitial = false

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
        case "--all":
            selectAll = true
        case "--regex":
            forceRegex = true
        case "--builtin", "--built-in":
            builtinOnly = true
        case "--external":
            externalOnly = true
        case "--mirrored":
            mirroredOnly = true
        case "--hidpi":
            hidpiFlag = true
        case "--lodpi":
            lodpiFlag = true
        case "--current":
            currentOnly = true
        case "--initial":
            watchInitial = true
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

    if hidpiFlag && lodpiFlag {
        fail("cannot combine --hidpi and --lodpi", code: ExitCode.usage)
    }
    if builtinOnly && externalOnly {
        fail("cannot combine --builtin and --external", code: ExitCode.usage)
    }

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
        let filterArg = rest.first
        cmdList(filterQuery: filterArg, builtinOnly: builtinOnly, externalOnly: externalOnly,
                mirroredOnly: mirroredOnly, forceRegex: forceRegex)

    case "mirror":
        let targetArg = rest.count > 0 ? rest[0] : nil
        let masterArg = rest.count > 1 ? rest[1] : nil
        cmdMirror(targetArg: targetArg, masterArg: masterArg, selectAll: selectAll, forceRegex: forceRegex)

    case "extend", "unmirror":
        let targetArg = rest.count > 0 ? rest[0] : nil
        cmdExtend(targetArg: targetArg, selectAll: selectAll, forceRegex: forceRegex)

    case "toggle", "toggle-mirror":
        helpTopic = "toggle"
        let displays = getOnlineDisplays()
        guard displays.count > 1 else {
            fail("only 1 display connected; toggle requires at least 2 displays", code: ExitCode.refused)
        }
        let targetArg = rest.count > 0 ? rest[0] : nil
        let target = resolveTargetDisplay(query: targetArg, displays: displays, allowDefaultSecondary: true, forceRegex: forceRegex)
        if target.isMirrored {
            cmdExtend(targetArg: targetArg, selectAll: false, forceRegex: forceRegex)
        } else {
            cmdMirror(targetArg: targetArg, masterArg: nil, selectAll: false, forceRegex: forceRegex)
        }

    case "resolutions", "modes":
        let targetArg = rest.count > 0 ? rest[0] : nil
        cmdResolutions(targetArg: targetArg, hidpiOnly: hidpiFlag, currentOnly: currentOnly, forceRegex: forceRegex)

    case "resolution", "mode", "res":
        let pref: Bool? = hidpiFlag ? true : (lodpiFlag ? false : nil)
        cmdResolution(positional: rest, preferHiDPI: pref, forceRegex: forceRegex)

    case "watch":
        cmdWatch(initial: watchInitial)

    default:
        fail("unknown command '\(cmd)'. Available: list, status, mirror, extend, toggle, resolutions, resolution, watch, help, version", code: ExitCode.usage)
    }
}

main()
