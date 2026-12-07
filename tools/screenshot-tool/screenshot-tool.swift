// screenshot-tool - native macOS screenshot CLI surpassing builtin screencapture.
//
// Targets: --app, --window, --display (incl. all), --space, --screen, --region, --interactive.
// Features: custom filename templating, multi-capture/timelapse (--count/--interval/--delay),
// stdout binary piping (-o -), clipboard (-c), hang-guarded window capture, ImageIO read-back,
// and strict -j/--json + exit-code contracts.

import Foundation
import CoreGraphics
import AppKit
import ImageIO
import ApplicationServices
import MachO

let TOOL_NAME = "screenshot-tool"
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
var helpTopic = ""

// MARK: - Helpers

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

func sanitizeSlug(_ raw: String, fallback: String = "capture") -> String {
    let allowed = CharacterSet.alphanumerics.union(CharacterSet(charactersIn: "-_"))
    var out = ""
    var lastDash = false
    for scalar in raw.unicodeScalars {
        if allowed.contains(scalar) {
            out.unicodeScalars.append(scalar)
            lastDash = false
        } else if !lastDash && !out.isEmpty {
            out.append("-")
            lastDash = true
        }
        if out.count >= 40 { break }
    }
    let trimmed = out.trimmingCharacters(in: CharacterSet(charactersIn: "-_"))
    return trimmed.isEmpty ? fallback : trimmed.lowercased()
}

func parseDuration(_ raw: String) -> Double? {
    let s = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    if s.hasSuffix("ms"), let v = Double(s.dropLast(2)), v >= 0 { return v / 1000.0 }
    if s.hasSuffix("s"), let v = Double(s.dropLast(1)), v >= 0 { return v }
    if s.hasSuffix("m"), let v = Double(s.dropLast(1)), v >= 0 { return v * 60.0 }
    if s.hasSuffix("h"), let v = Double(s.dropLast(1)), v >= 0 { return v * 3600.0 }
    if let v = Double(s), v >= 0 { return v }
    return nil
}

// MARK: - Display & Window Discovery

struct DisplayItem {
    let index: Int          // 0-based CoreGraphics index
    let scIndex: Int        // 1-based screencapture -D index
    let id: CGDirectDisplayID
    let uuid: String
    let name: String
    let isMain: Bool
    let width: Int
    let height: Int

    var jsonDict: [String: Any] {
        [
            "index": index,
            "screencapture_index": scIndex,
            "id": Int(id),
            "uuid": uuid,
            "name": name,
            "main": isMain,
            "width": width,
            "height": height
        ]
    }
}

struct WindowItem {
    let wid: UInt32
    let pid: Int32
    let app: String
    let bundleId: String
    let title: String
    let x: Int
    let y: Int
    let width: Int
    let height: Int
    let onscreen: Bool

    var area: Int { width * height }

    var jsonDict: [String: Any] {
        [
            "wid": Int(wid),
            "pid": Int(pid),
            "app": app,
            "bundle_id": bundleId,
            "title": title,
            "onscreen": onscreen,
            "bounds": ["x": x, "y": y, "width": width, "height": height]
        ]
    }
}

func getDisplays() -> [DisplayItem] {
    var count: UInt32 = 0
    CGGetOnlineDisplayList(0, nil, &count)
    guard count > 0 else { return [] }
    var ids = [CGDirectDisplayID](repeating: 0, count: Int(count))
    CGGetOnlineDisplayList(count, &ids, &count)

    var screensByID: [CGDirectDisplayID: NSScreen] = [:]
    for s in NSScreen.screens {
        if let n = (s.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber)?.uint32Value {
            screensByID[n] = s
        }
    }

    var out: [DisplayItem] = []
    for (i, id) in ids.enumerated() {
        let isMain = CGDisplayIsMain(id) != 0
        let uuid: String
        if let cf = CGDisplayCreateUUIDFromDisplayID(id)?.takeRetainedValue(),
           let s = CFUUIDCreateString(nil, cf) as String? {
            uuid = s.uppercased()
        } else {
            uuid = "DISPLAY-\(id)"
        }
        let scr = screensByID[id]
        let name = scr?.localizedName ?? (CGDisplayIsBuiltin(id) != 0 ? "Built-in Display" : "Display \(id)")
        let w = Int(scr?.frame.width ?? CGFloat(CGDisplayPixelsWide(id)))
        let h = Int(scr?.frame.height ?? CGFloat(CGDisplayPixelsHigh(id)))
        out.append(DisplayItem(index: i, scIndex: i + 1, id: id, uuid: uuid, name: name, isMain: isMain, width: w, height: h))
    }
    return out
}

func getWindows(onscreenOnly: Bool = true) -> [WindowItem] {
    var opts: CGWindowListOption = [.excludeDesktopElements]
    if onscreenOnly { opts.insert(.optionOnScreenOnly) }
    let list = CGWindowListCopyWindowInfo(opts, kCGNullWindowID) as? [[String: Any]] ?? []
    var bundleCache: [Int32: String] = [:]
    var out: [WindowItem] = []

    for w in list {
        let layer = (w[kCGWindowLayer as String] as? Int) ?? -1
        let alpha = (w[kCGWindowAlpha as String] as? Double) ?? 0
        guard layer == 0, alpha > 0.01 else { continue }
        let b = w[kCGWindowBounds as String] as? [String: Any]
        let bw = Int((b?["Width"] as? Double) ?? 0)
        let bh = Int((b?["Height"] as? Double) ?? 0)
        guard bw > 20, bh > 20 else { continue }

        let wid = (w[kCGWindowNumber as String] as? UInt32) ?? 0
        let pid = (w[kCGWindowOwnerPID as String] as? Int32) ?? 0
        let owner = (w[kCGWindowOwnerName as String] as? String) ?? ""
        let title = (w[kCGWindowName as String] as? String) ?? ""
        let bx = Int((b?["X"] as? Double) ?? 0)
        let by = Int((b?["Y"] as? Double) ?? 0)
        let onscreen = (w[kCGWindowIsOnscreen as String] as? Bool) ?? onscreenOnly

        if ["Window Server", "Dock", "Control Center", "Notification Center", "CursorUIViewService", "Wallpaper"].contains(owner) {
            continue
        }

        let bid: String
        if let c = bundleCache[pid] {
            bid = c
        } else {
            bid = NSRunningApplication(processIdentifier: pid)?.bundleIdentifier ?? ""
            bundleCache[pid] = bid
        }

        out.append(WindowItem(wid: wid, pid: pid, app: owner, bundleId: bid, title: title,
                              x: bx, y: by, width: bw, height: bh, onscreen: onscreen))
    }
    return out
}

func currentSpaceIndexString() -> String {
    guard let sl = dlopen("/System/Library/PrivateFrameworks/SkyLight.framework/SkyLight", RTLD_LAZY),
          let pConn = dlsym(sl, "SLSMainConnectionID"),
          let pSpaces = dlsym(sl, "SLSCopyManagedDisplaySpaces"),
          let pActive = dlsym(sl, "SLSGetActiveSpace") else {
        return "0"
    }
    typealias MainConnFn = @convention(c) () -> Int32
    typealias CopySpacesFn = @convention(c) (Int32) -> CFArray?
    typealias GetActiveFn = @convention(c) (Int32) -> UInt64
    let cid = unsafeBitCast(pConn, to: MainConnFn.self)()
    let active = unsafeBitCast(pActive, to: GetActiveFn.self)(cid)
    guard let arr = unsafeBitCast(pSpaces, to: CopySpacesFn.self)(cid) as? [[String: Any]] else { return "0" }
    var idx = 0
    for d in arr {
        for s in (d["Spaces"] as? [[String: Any]] ?? []) {
            idx += 1
            if (s["ManagedSpaceID"] as? NSNumber)?.uint64Value == active {
                return String(idx)
            }
        }
    }
    return "0"
}

func resolveDisplay(_ query: String, displays: [DisplayItem]) -> DisplayItem {
    let q = query.trimmingCharacters(in: .whitespacesAndNewlines)
    let lower = q.lowercased()
    if lower == "main" || lower == "primary" {
        if let d = displays.first(where: { $0.isMain }) ?? displays.first { return d }
    }
    if let num = UInt32(q) {
        if let byIdx = displays.first(where: { UInt32($0.index) == num }) { return byIdx }
        if let byID = displays.first(where: { $0.id == num }) { return byID }
    }
    let upper = q.uppercased()
    let uuidMatches = displays.filter { $0.uuid == upper || $0.uuid.hasPrefix(upper) }
    if uuidMatches.count == 1 { return uuidMatches[0] }
    if let exact = displays.first(where: { $0.name.lowercased() == lower }) { return exact }
    let sub = displays.filter { $0.name.lowercased().contains(lower) }
    if sub.count == 1 { return sub[0] }
    if sub.count > 1 { fail("display '\(q)' is ambiguous", code: ExitCode.usage) }
    fail("display '\(q)' not found", code: ExitCode.failed)
}

func resolveAppWindow(_ appQuery: String, titleFilter: String?, raiseFirst: Bool) -> WindowItem {
    let cleaned = appQuery.lowercased().hasSuffix(".app") ? String(appQuery.dropLast(4)) : appQuery
    let lower = cleaned.lowercased()

    if raiseFirst {
        if let running = NSWorkspace.shared.runningApplications.first(where: {
            ($0.localizedName?.lowercased() == lower) ||
            ($0.bundleIdentifier?.lowercased() == lower) ||
            ($0.localizedName?.lowercased().contains(lower) ?? false)
        }) {
            vlog("raising application '\(running.localizedName ?? appQuery)' (pid \(running.processIdentifier))")
            running.activate()
            usleep(180_000)
        }
    }

    var wins = getWindows(onscreenOnly: true)
    if let tf = titleFilter?.lowercased(), !tf.isEmpty {
        wins = wins.filter { $0.title.lowercased().contains(tf) }
    }

    let exact = wins.filter { $0.app.lowercased() == lower || $0.bundleId.lowercased() == lower }
    let matches = !exact.isEmpty ? exact : wins.filter {
        $0.app.lowercased().contains(lower) || $0.bundleId.lowercased().contains(lower)
    }

    guard let best = matches.max(by: { $0.area < $1.area }) else {
        fail("no onscreen window found for application '\(appQuery)'", code: ExitCode.failed)
    }
    return best
}

func resolveWindowTarget(_ query: String) -> WindowItem {
    let q = query.trimmingCharacters(in: .whitespacesAndNewlines)
    if let wid = UInt32(q) {
        let all = getWindows(onscreenOnly: false)
        if let hit = all.first(where: { $0.wid == wid }) { return hit }
        // Even if not in filtered list, allow explicit CGWindowID
        return WindowItem(wid: wid, pid: 0, app: "window", bundleId: "", title: "", x: 0, y: 0, width: 0, height: 0, onscreen: true)
    }
    let lower = q.lowercased()
    let wins = getWindows(onscreenOnly: true)
    if let hit = wins.first(where: { $0.title.lowercased().contains(lower) }) {
        return hit
    }
    fail("no onscreen window matching title '\(query)' found", code: ExitCode.failed)
}

// MARK: - Template Engine

struct TemplateContext {
    let targetSlug: String
    let app: String
    let title: String
    let wid: String
    let display: String
    let space: String
    let seq: Int
    let ext: String
    let date: Date
}

func expandTemplate(_ template: String, ctx: TemplateContext) -> String {
    let dfDate = DateFormatter()
    dfDate.dateFormat = "yyyy-MM-dd"
    let dfTime = DateFormatter()
    dfTime.dateFormat = "HH-mm-ss"
    let dfISO = DateFormatter()
    dfISO.timeZone = TimeZone(secondsFromGMT: 0)
    dfISO.dateFormat = "yyyyMMdd'T'HHmmss'Z'"

    let dateStr = dfDate.string(from: ctx.date)
    let timeStr = dfTime.string(from: ctx.date)
    let unixStr = String(Int(ctx.date.timeIntervalSince1970))
    let msStr = String(Int(ctx.date.timeIntervalSince1970 * 1000))

    var result = template
    let replacements: [(String, String)] = [
        ("{datetime}", "\(dateStr)_\(timeStr)"),
        ("{date}", dateStr),
        ("{time}", timeStr),
        ("{iso}", dfISO.string(from: ctx.date)),
        ("{unix}", unixStr),
        ("{ms}", msStr),
        ("{target}", ctx.targetSlug),
        ("{app}", sanitizeSlug(ctx.app, fallback: "app")),
        ("{title}", sanitizeSlug(ctx.title, fallback: "window")),
        ("{wid}", ctx.wid),
        ("{display}", sanitizeSlug(ctx.display, fallback: "display")),
        ("{space}", ctx.space),
        ("{nnn}", String(format: "%03d", ctx.seq)),
        ("{nn}", String(format: "%02d", ctx.seq)),
        ("{n}", String(ctx.seq)),
        ("{ext}", ctx.ext)
    ]
    for (k, v) in replacements {
        result = result.replacingOccurrences(of: k, with: v)
    }
    return result
}

// MARK: - screencapture Runner (with -l hang guard & ImageIO read-back)

struct CaptureResult {
    let path: String?
    let toStdout: Bool
    let toClipboard: Bool
    let bytes: Int
    let width: Int?
    let height: Int?
    let format: String
    let targetDesc: String
    let capturedAt: String
    let ms: Int

    var jsonDict: [String: Any] {
        var d: [String: Any] = [
            "path": path ?? NSNull(),
            "stdout": toStdout,
            "clipboard": toClipboard,
            "bytes": bytes,
            "format": format,
            "target": targetDesc,
            "captured_at": capturedAt,
            "ms": ms
        ]
        if let w = width { d["width"] = w }
        if let h = height { d["height"] = h }
        return d
    }
}

func readImageDimensions(path: String) -> (Int, Int)? {
    let url = URL(fileURLWithPath: path) as CFURL
    guard let src = CGImageSourceCreateWithURL(url, nil),
          let props = CGImageSourceCopyPropertiesAtIndex(src, 0, nil) as? [CFString: Any],
          let w = props[kCGImagePropertyPixelWidth] as? Int,
          let h = props[kCGImagePropertyPixelHeight] as? Int else {
        return nil
    }
    return (w, h)
}

func runScreencapture(scArgs: [String], destPath: String?, hasWindowFlag: Bool, timeoutSec: Double) -> (ok: Bool, stderr: String) {
    let proc = Process()
    proc.executableURL = URL(fileURLWithPath: "/usr/sbin/screencapture")
    proc.arguments = scArgs
    let errPipe = Pipe()
    proc.standardError = errPipe
    proc.standardOutput = Pipe()

    vlog("exec: /usr/sbin/screencapture \(scArgs.joined(separator: " "))")

    do {
        try proc.run()
    } catch {
        return (false, "failed to execute /usr/sbin/screencapture: \(error.localizedDescription)")
    }

    let deadline = Date().addingTimeInterval(timeoutSec)
    var lastSize: Int64 = 0
    var stableTicks = 0

    while proc.isRunning {
        if hasWindowFlag, let p = destPath, FileManager.default.fileExists(atPath: p) {
            let sz = (try? FileManager.default.attributesOfItem(atPath: p)[.size] as? Int64) ?? 0
            if sz > 0 && sz == lastSize {
                stableTicks += 1
                if stableTicks >= 3 {
                    vlog("screencapture -l hang guard: file stabilized at \(sz) bytes; terminating")
                    proc.terminate()
                    usleep(100_000)
                    if proc.isRunning { kill(proc.processIdentifier, SIGKILL) }
                    break
                }
            } else {
                lastSize = sz
                stableTicks = 0
            }
        }
        if Date() >= deadline {
            proc.terminate()
            usleep(100_000)
            if proc.isRunning { kill(proc.processIdentifier, SIGKILL) }
            return (false, "screencapture timed out after \(timeoutSec)s")
        }
        usleep(100_000)
    }

    proc.waitUntilExit()
    let errText = String(data: errPipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8)?
        .trimmingCharacters(in: .whitespacesAndNewlines) ?? ""

    if let p = destPath {
        if FileManager.default.fileExists(atPath: p) {
            let sz = (try? FileManager.default.attributesOfItem(atPath: p)[.size] as? Int64) ?? 0
            if sz > 0 { return (true, errText) }
        }
        return (false, errText.isEmpty ? "screencapture produced no output (check Screen Recording permission)" : errText)
    }
    return (proc.terminationStatus == 0, errText)
}

func findSpacesTool() -> String? {
    let exeURL = URL(fileURLWithPath: CommandLine.arguments[0]).resolvingSymlinksInPath()
    let candidates = [
        exeURL.deletingLastPathComponent().deletingLastPathComponent().appendingPathComponent("spaces-tool/spaces-tool").path,
        FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".local/bin/spaces-tool").path,
        "/usr/local/bin/spaces-tool"
    ]
    for c in candidates where FileManager.default.isExecutableFile(atPath: c) {
        return c
    }
    return nil
}

func switchSpaceViaTool(_ spaceArg: String) -> Bool {
    guard let bin = findSpacesTool() else {
        fail("spaces-tool not found; install it or omit target argument on --space to capture the current Space", code: ExitCode.failed)
    }
    let proc = Process()
    proc.executableURL = URL(fileURLWithPath: bin)
    proc.arguments = ["switch", spaceArg, "-q"]
    let errPipe = Pipe()
    proc.standardError = errPipe
    proc.standardOutput = Pipe()
    do {
        try proc.run()
        proc.waitUntilExit()
    } catch {
        fail("failed to invoke spaces-tool: \(error.localizedDescription)", code: ExitCode.failed)
    }
    if proc.terminationStatus != 0 {
        let e = String(data: errPipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8)?.trimmingCharacters(in: .whitespacesAndNewlines) ?? ""
        fail("spaces-tool switch \(spaceArg) failed: \(e)", code: proc.terminationStatus)
    }
    usleep(180_000)
    return true
}

// MARK: - Subcommands

func cmdList(_ args: [String]) {
    helpTopic = "list"
    var displaysOnly = false
    var windowsOnly = false

    for a in args {
        switch a {
        case "--displays": displaysOnly = true
        case "--windows": windowsOnly = true
        default:
            if a.hasPrefix("-") { fail("unknown option '\(a)'", code: ExitCode.usage) }
            fail("unexpected argument '\(a)'", code: ExitCode.usage)
        }
    }

    let displays = displaysOnly || !windowsOnly ? getDisplays() : []
    let windows = windowsOnly || !displaysOnly ? getWindows(onscreenOnly: true) : []

    if jsonMode {
        var obj: [String: Any] = ["active_space_index": Int(currentSpaceIndexString()) ?? 0]
        if !windowsOnly { obj["displays"] = displays.map(\.jsonDict) }
        if !displaysOnly { obj["windows"] = windows.map(\.jsonDict) }
        emitJSON(obj)
        return
    }

    if !windowsOnly {
        say("Displays (\(displays.count)):")
        for d in displays {
            let mainTag = d.isMain ? " [main]" : ""
            say("  [\(d.index)] \(d.name)\(mainTag)  \(d.width)x\(d.height)  uuid:\(d.uuid)")
        }
    }
    if !displaysOnly {
        if !windowsOnly { say("") }
        say("Onscreen Windows (\(windows.count)):")
        for w in windows {
            let t = w.title.isEmpty ? "(untitled)" : w.title
            say("  [\(w.wid)] \(w.app) — \(t)  (\(w.width)x\(w.height))")
        }
    }
}

enum CaptureTarget {
    case app(String)
    case window(String)
    case display(String)
    case space(String?)
    case screen
    case region(String)
    case interactive
}

func cmdCapture(_ args: [String]) {
    helpTopic = "capture"

    var target: CaptureTarget? = nil
    var titleFilter: String? = nil
    var raiseApp = false
    var returnSpace = false
    var outputArg: String? = nil
    var dirArg = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Desktop").path
    var templateArg: String? = nil
    var format = "png"
    var noShadow = false
    var includeCursor = false
    var toClipboard = false
    var openAfter = false
    var printPath = false
    var forceOverwrite = false
    var dryRun = false
    var delaySec: Double = 0
    var count = 1
    var intervalSec: Double = 1.0
    var timeoutSec: Double = 10.0

    func setTarget(_ t: CaptureTarget) {
        if target != nil {
            fail("multiple capture targets specified; choose one of --app, --window, --display, --space, --screen, --region, or --interactive", code: ExitCode.usage)
        }
        target = t
    }

    var i = 0
    while i < args.count {
        let a = args[i]
        switch a {
        case "-a", "--app":
            i += 1
            guard i < args.count else { fail("--app requires an application name", code: ExitCode.usage) }
            setTarget(.app(args[i]))
        case "-w", "--window":
            i += 1
            guard i < args.count else { fail("--window requires a window ID or title", code: ExitCode.usage) }
            setTarget(.window(args[i]))
        case "-D", "--display":
            i += 1
            guard i < args.count else { fail("--display requires a display index, UUID, name, or 'all'", code: ExitCode.usage) }
            setTarget(.display(args[i]))
        case "-S", "--space":
            if i + 1 < args.count && !args[i + 1].hasPrefix("-") {
                i += 1
                setTarget(.space(args[i]))
            } else {
                setTarget(.space(nil))
            }
        case "-s", "--screen":
            setTarget(.screen)
        case "-R", "--region":
            i += 1
            guard i < args.count else { fail("--region requires x,y,w,h", code: ExitCode.usage) }
            let parts = args[i].split(separator: ",").compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
            guard parts.count == 4, parts[2] > 0, parts[3] > 0 else {
                fail("invalid --region '\(args[i])' (expected x,y,w,h with w>0 and h>0)", code: ExitCode.usage)
            }
            setTarget(.region("\(parts[0]),\(parts[1]),\(parts[2]),\(parts[3])"))
        case "-i", "--interactive":
            setTarget(.interactive)
        case "--title":
            i += 1
            guard i < args.count else { fail("--title requires a substring", code: ExitCode.usage) }
            titleFilter = args[i]
        case "--raise":
            raiseApp = true
        case "--return":
            returnSpace = true
        case "-o", "--output":
            i += 1
            guard i < args.count else { fail("--output requires a path or '-'", code: ExitCode.usage) }
            outputArg = args[i]
        case "-d", "--dir", "--directory":
            i += 1
            guard i < args.count else { fail("--dir requires a directory path", code: ExitCode.usage) }
            dirArg = (args[i] as NSString).expandingTildeInPath
        case "--template":
            i += 1
            guard i < args.count else { fail("--template requires a filename template", code: ExitCode.usage) }
            templateArg = args[i]
        case "-f", "--format":
            i += 1
            guard i < args.count else { fail("--format requires png|jpg|tiff|pdf|gif|bmp", code: ExitCode.usage) }
            let fmt = args[i].lowercased() == "jpeg" ? "jpg" : args[i].lowercased()
            guard ["png", "jpg", "tiff", "pdf", "gif", "bmp"].contains(fmt) else {
                fail("unsupported format '\(args[i])' (supported: png, jpg, tiff, pdf, gif, bmp)", code: ExitCode.usage)
            }
            format = fmt
        case "-n", "--no-shadow":
            noShadow = true
        case "--cursor":
            includeCursor = true
        case "-c", "--clipboard":
            toClipboard = true
        case "--open":
            openAfter = true
        case "-p", "--print-path":
            printPath = true
        case "--force":
            forceOverwrite = true
        case "--dry-run":
            dryRun = true
        case "--delay":
            i += 1
            guard i < args.count, let d = parseDuration(args[i]) else {
                fail("--delay requires a duration (e.g. 2, 1.5s, 500ms)", code: ExitCode.usage)
            }
            delaySec = d
        case "--count":
            i += 1
            guard i < args.count, let c = Int(args[i]), c >= 0 else {
                fail("--count requires a non-negative integer (0 = until Ctrl-C)", code: ExitCode.usage)
            }
            count = c
        case "--interval":
            i += 1
            guard i < args.count, let iv = parseDuration(args[i]), iv > 0 else {
                fail("--interval requires a positive duration (e.g. 500ms, 2s, 1m)", code: ExitCode.usage)
            }
            intervalSec = iv
        case "-t", "--timeout":
            i += 1
            guard i < args.count, let t = Double(args[i]), t > 0 else {
                fail("--timeout requires a positive number of seconds", code: ExitCode.usage)
            }
            timeoutSec = t
        default:
            if a.hasPrefix("-") { fail("unknown option '\(a)'", code: ExitCode.usage) }
            fail("unexpected argument '\(a)'", code: ExitCode.usage)
        }
        i += 1
    }

    guard let chosenTarget = target else {
        fail("capture requires a target (--app, --window, --display, --space, --screen, --region, or --interactive)", code: ExitCode.usage)
    }

    let toStdout = (outputArg == "-")
    if toStdout && jsonMode {
        fail("cannot combine '--output -' (binary stdout) with --json", code: ExitCode.usage)
    }
    if toStdout && count != 1 {
        fail("cannot combine '--output -' with --count \(count)", code: ExitCode.usage)
    }

    // Check explicit output overwrite guard
    if let out = outputArg, !toStdout, !forceOverwrite {
        let expanded = (out as NSString).expandingTildeInPath
        if FileManager.default.fileExists(atPath: expanded) && !expanded.contains("{") {
            fail("output file '\(expanded)' already exists (pass --force to overwrite)", code: ExitCode.refused)
        }
    }

    // Handle optional Space switching for --space <N>
    var switchedSpace = false
    if case .space(let maybeSpace) = chosenTarget, let targetSpace = maybeSpace {
        if dryRun {
            vlog("[dry-run] would switch to space '\(targetSpace)' via spaces-tool")
        } else {
            switchedSpace = switchSpaceViaTool(targetSpace)
        }
    }
    defer {
        if switchedSpace && returnSpace && !dryRun {
            _ = switchSpaceViaTool("back")
        }
    }

    // Handle initial delay
    if delaySec > 0 && !dryRun {
        vlog("sleeping \(delaySec)s before capture")
        Thread.sleep(forTimeInterval: delaySec)
    }

    // Line-buffer stdout for multi-capture streaming
    if count != 1 {
        setvbuf(stdout, nil, _IOLBF, 0)
    }

    // Signal handling for clean Ctrl-C stop on --count 0 / timelapse
    var stopRequested = false
    signal(SIGINT, SIG_IGN)
    let sigInt = DispatchSource.makeSignalSource(signal: SIGINT, queue: DispatchQueue.global())
    sigInt.setEventHandler { stopRequested = true }
    sigInt.resume()

    let defaultTpl = (count == 1) ? "screenshot_{target}_{datetime}" : "screenshot_{target}_{datetime}_{nnn}"
    let activeTemplate = templateArg ?? defaultTpl

    var allResults: [CaptureResult] = []
    var seq = 0

    while !stopRequested && (count == 0 || seq < count) {
        seq += 1
        let capDate = Date()
        let spaceIdx = currentSpaceIndexString()

        // Expand target into one or more capture jobs (only `--display all` produces multiple per tick)
        struct Job {
            let scFlags: [String]
            let hasWindow: Bool
            let slug: String
            let app: String
            let title: String
            let wid: String
            let display: String
            let desc: String
        }

        var jobs: [Job] = []
        switch chosenTarget {
        case .app(let name):
            let w = resolveAppWindow(name, titleFilter: titleFilter, raiseFirst: raiseApp && !dryRun)
            jobs.append(Job(scFlags: ["-l", String(w.wid)], hasWindow: true,
                            slug: sanitizeSlug(w.app, fallback: "app"),
                            app: w.app, title: w.title, wid: String(w.wid), display: "0",
                            desc: "app:\(w.app)#\(w.wid)"))
        case .window(let q):
            let w = resolveWindowTarget(q)
            jobs.append(Job(scFlags: ["-l", String(w.wid)], hasWindow: true,
                            slug: sanitizeSlug(w.title.isEmpty ? w.app : w.title, fallback: "window"),
                            app: w.app, title: w.title, wid: String(w.wid), display: "0",
                            desc: "window:\(w.wid)"))
        case .display(let dq):
            let displays = getDisplays()
            if dq.lowercased() == "all" {
                for d in displays {
                    jobs.append(Job(scFlags: ["-D", String(d.scIndex)], hasWindow: false,
                                    slug: "display-\(d.index)-\(sanitizeSlug(d.name, fallback: "screen"))",
                                    app: "", title: "", wid: "", display: String(d.index),
                                    desc: "display:\(d.index):\(d.name)"))
                }
            } else {
                let d = resolveDisplay(dq, displays: displays)
                jobs.append(Job(scFlags: ["-D", String(d.scIndex)], hasWindow: false,
                                slug: "display-\(d.index)-\(sanitizeSlug(d.name, fallback: "screen"))",
                                app: "", title: "", wid: "", display: String(d.index),
                                desc: "display:\(d.index):\(d.name)"))
            }
        case .space(let sq):
            let label = sq ?? spaceIdx
            jobs.append(Job(scFlags: ["-m"], hasWindow: false,
                            slug: "space-\(sanitizeSlug(label, fallback: "current"))",
                            app: "", title: "", wid: "", display: "main",
                            desc: "space:\(label)"))
        case .screen:
            jobs.append(Job(scFlags: ["-m"], hasWindow: false,
                            slug: "screen", app: "", title: "", wid: "", display: "main",
                            desc: "screen:main"))
        case .region(let r):
            jobs.append(Job(scFlags: ["-R", r], hasWindow: false,
                            slug: "region", app: "", title: "", wid: "", display: "region",
                            desc: "region:\(r)"))
        case .interactive:
            jobs.append(Job(scFlags: ["-i", "-W"], hasWindow: false,
                            slug: "interactive", app: "", title: "", wid: "", display: "interactive",
                            desc: "interactive"))
        }

        for job in jobs {
            let t0 = DispatchTime.now().uptimeNanoseconds
            let ctx = TemplateContext(
                targetSlug: job.slug, app: job.app, title: job.title,
                wid: job.wid, display: job.display, space: spaceIdx,
                seq: seq, ext: format, date: capDate
            )

            let finalPath: String?
            let tempPipePath: String?

            if toClipboard && outputArg == nil && templateArg == nil {
                finalPath = nil
                tempPipePath = nil
            } else if toStdout {
                finalPath = nil
                tempPipePath = NSTemporaryDirectory() + "screenshot-tool-\(ProcessInfo.processInfo.processIdentifier)-\(seq).\(format)"
            } else if let out = outputArg {
                let expanded = expandTemplate((out as NSString).expandingTildeInPath, ctx: ctx)
                finalPath = expanded
                tempPipePath = nil
            } else {
                var fname = expandTemplate(activeTemplate, ctx: ctx)
                if !fname.lowercased().hasSuffix(".\(format)") {
                    fname += ".\(format)"
                }
                finalPath = (dirArg as NSString).appendingPathComponent(fname)
                tempPipePath = nil
            }

            let writeTarget = tempPipePath ?? finalPath

            if dryRun {
                let res = CaptureResult(
                    path: finalPath, toStdout: toStdout, toClipboard: toClipboard,
                    bytes: 0, width: nil, height: nil, format: format,
                    targetDesc: job.desc, capturedAt: nowISO8601(), ms: 0
                )
                allResults.append(res)
                if count != 1 && jsonMode {
                    emitJSON(["success": true, "dry_run": true, "seq": seq, "capture": res.jsonDict])
                } else if !jsonMode {
                    let dest = toStdout ? "<stdout>" : (finalPath ?? "<clipboard>")
                    say("[dry-run] Would capture \(job.desc) -> \(dest) (\(format))")
                }
                continue
            }

            if let p = writeTarget {
                let parent = (p as NSString).deletingLastPathComponent
                try? FileManager.default.createDirectory(atPath: parent, withIntermediateDirectories: true)
            }

            var scArgs = ["-x", "-t", format]
            if noShadow { scArgs.append("-o") }
            if includeCursor { scArgs.append("-C") }
            if toClipboard && writeTarget == nil { scArgs.append("-c") }
            scArgs.append(contentsOf: job.scFlags)
            if let p = writeTarget { scArgs.append(p) }

            let runRes = runScreencapture(scArgs: scArgs, destPath: writeTarget,
                                          hasWindowFlag: job.hasWindow, timeoutSec: timeoutSec)
            guard runRes.ok else {
                if let tmp = tempPipePath { try? FileManager.default.removeItem(atPath: tmp) }
                let code: Int32 = runRes.stderr.contains("timed out") ? ExitCode.unconfirmed : ExitCode.failed
                fail(runRes.stderr.isEmpty ? "screenshot capture failed" : runRes.stderr, code: code)
            }

            // If user asked for BOTH file AND clipboard, copy file to clipboard
            if toClipboard, let p = writeTarget, let img = NSImage(contentsOfFile: p) {
                let pb = NSPasteboard.general
                pb.clearContents()
                pb.writeObjects([img])
            }

            var byteCount = 0
            var dims: (Int, Int)? = nil
            if let p = writeTarget {
                byteCount = Int((try? FileManager.default.attributesOfItem(atPath: p)[.size] as? Int64) ?? 0)
                dims = readImageDimensions(path: p)
                if toStdout {
                    if let data = try? Data(contentsOf: URL(fileURLWithPath: p)) {
                        FileHandle.standardOutput.write(data)
                    }
                    try? FileManager.default.removeItem(atPath: p)
                }
            }

            let ms = Int((DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000)
            let res = CaptureResult(
                path: finalPath, toStdout: toStdout, toClipboard: toClipboard,
                bytes: byteCount, width: dims?.0, height: dims?.1, format: format,
                targetDesc: job.desc, capturedAt: nowISO8601(), ms: ms
            )
            allResults.append(res)

            if openAfter, let p = finalPath {
                let opener = Process()
                opener.executableURL = URL(fileURLWithPath: "/usr/bin/open")
                opener.arguments = [p]
                try? opener.run()
            }

            if !toStdout {
                if count != 1 && jsonMode {
                    emitJSON(["success": true, "seq": seq, "capture": res.jsonDict])
                } else if !jsonMode {
                    if printPath {
                        if let p = finalPath { print(p) }
                    } else if let p = finalPath {
                        let dimStr = dims.map { "\($0.0)x\($0.1)" } ?? ""
                        say("Captured \(job.desc) -> \(p) (\(dimStr), \(byteCount) bytes, \(ms)ms)")
                    } else {
                        say("Captured \(job.desc) -> clipboard (\(ms)ms)")
                    }
                }
            }
        }

        if !stopRequested && (count == 0 || seq < count) && !dryRun {
            Thread.sleep(forTimeInterval: intervalSec)
        }
    }

    if count == 1 && jsonMode && !toStdout {
        if allResults.count == 1 {
            var payload = allResults[0].jsonDict
            payload["success"] = true
            payload["dry_run"] = dryRun
            emitJSON(payload)
        } else {
            emitJSON([
                "success": true,
                "dry_run": dryRun,
                "captures": allResults.map(\.jsonDict)
            ])
        }
    }
}

// MARK: - Help

func printGlobalHelp() {
    print("""
\(TOOL_NAME) - scriptable macOS screenshot CLI with templating, burst capture, and piping

Usage:
  \(TOOL_NAME) capture <target> [options]
  \(TOOL_NAME) <target> [options]          (shorthand for 'capture')
  \(TOOL_NAME) list [--displays|--windows] [options]

Targets (pick one):
  -a, --app <name>          Frontmost/largest onscreen window of application
  -w, --window <id|title>   Specific CGWindowID or window title substring
  -D, --display <target>    Display index, ID, UUID, name, 'main', or 'all'
  -S, --space [target]      Current Space, or switch to Space via spaces-tool first
  -s, --screen              Entire main screen
  -R, --region <x,y,w,h>    Exact screen rectangle
  -i, --interactive         Interactive macOS window/region picker

Output & Templating:
  -o, --output <path|->     Explicit output path, or '-' to pipe raw image bytes to stdout
  -d, --dir <dir>           Output directory (default: ~/Desktop)
  --template <pattern>      Filename template (tokens: {date},{time},{datetime},{iso},{unix},
                            {target},{app},{title},{wid},{display},{space},{n},{nn},{nnn},{ext})
  -f, --format <fmt>        png (default), jpg, tiff, pdf, gif, bmp
  -c, --clipboard           Copy capture to macOS clipboard
  -p, --print-path          Print only the output file path(s) to stdout
  --open                    Open captured image in Preview
  --force                   Overwrite existing explicit --output file (else exit 3)

Capture Controls:
  -n, --no-shadow           Omit window drop shadow
  --cursor                  Include mouse pointer
  --raise                   Activate/raise --app before capturing
  --title <substr>          Disambiguate --app window by title substring
  --return                  Switch back to previous Space after --space <target>
  --delay <dur>             Wait before capturing (e.g. 2s, 500ms)
  --count <N>               Number of captures (default: 1; 0 = timelapse until Ctrl-C)
  --interval <dur>          Interval between multi-captures (default: 1s)
  -t, --timeout <sec>       Hang-guard timeout per capture (default: 10)
  --dry-run                 Resolve targets and filenames without capturing

Global Options:
  -j, --json                Structured JSON on stdout (NDJSON for --count != 1)
  -v, --verbose             Emit screencapture command and timings to stderr
  -q, --quiet               Suppress non-essential stdout text
  -V, --version             Show tool and suite version provenance
  -h, --help                Show help

Exit Codes:
  0  Success / verified
  1  Failed (target not found, missing Screen Recording permission)
  2  Usage error (missing/invalid arguments)
  3  Refused (explicit --output already exists without --force)
  4  Unconfirmed / timed out (screencapture hung or produced no file)

Examples:
  \(TOOL_NAME) list -j
  \(TOOL_NAME) -a Safari --raise --no-shadow -j
  \(TOOL_NAME) -a "Terminal" -o - | tesseract stdin stdout
  \(TOOL_NAME) -D all -d ~/Shots --template '{date}/{display}_{time}'
  \(TOOL_NAME) -s --count 10 --interval 5s -d /tmp/timelapse --template 'frame_{nnn}' -j
  \(TOOL_NAME) -S 3 --return -p
""")
}

func printCommandHelp(_ cmd: String) {
    switch cmd {
    case "list", "ls":
        print("""
Usage: \(TOOL_NAME) list [options]

Lists online displays and onscreen windows with their CGWindowIDs and bounds.

Options:
  --displays     Show displays only
  --windows      Show onscreen windows only
  -j, --json     Output JSON
  -v, --verbose  Diagnostics on stderr
  -q, --quiet    Suppress stdout text
""")
    case "capture":
        printGlobalHelp()
    default:
        printGlobalHelp()
    }
}

// MARK: - Main

func main() {
    let rawArgs = Array(CommandLine.arguments.dropFirst())
    if rawArgs.isEmpty {
        printGlobalHelp()
        exit(ExitCode.usage)
    }

    var rest: [String] = []
    var wantHelp = false
    var wantVersion = false

    for arg in rawArgs {
        switch arg {
        case "-j", "--json": jsonMode = true
        case "-v", "--verbose": verboseMode = true
        case "-q", "--quiet": quietMode = true
        case "-h", "--help": wantHelp = true
        case "-V", "--version": wantVersion = true
        case "-jv", "-vj": jsonMode = true; verboseMode = true
        case "-jq", "-qj": jsonMode = true; quietMode = true
        default: rest.append(arg)
        }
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
        if let first = rest.first, !first.hasPrefix("-") {
            printCommandHelp(first.lowercased())
        } else {
            printGlobalHelp()
        }
        exit(ExitCode.ok)
    }

    guard let first = rest.first else {
        printGlobalHelp()
        exit(ExitCode.usage)
    }

    switch first.lowercased() {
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
        if rest.count > 1 {
            printCommandHelp(rest[1].lowercased())
        } else {
            printGlobalHelp()
        }
        exit(ExitCode.ok)
    case "list", "ls":
        cmdList(Array(rest.dropFirst()))
    case "capture":
        cmdCapture(Array(rest.dropFirst()))
    default:
        if first.hasPrefix("-") {
            cmdCapture(rest)
        } else {
            fail("unknown command '\(first)'. Available: capture, list, help, version (or pass capture flags like --app / --screen directly)", code: ExitCode.usage)
        }
    }
}

main()
