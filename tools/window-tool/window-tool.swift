// window-tool - native macOS per-window & per-application Accessibility CLI.
//
// Commands: running, list, front, raise, focus, minimize, unminimize, close,
//           hide, unhide, quit, resize, tile, watch, version, help.
// -j/--json output is a strict machine-readable contract (single-line JSON, NDJSON for watch).
// Every mutating verb performs a read-back transaction: reads current state first,
// acts only when needed (changed:false otherwise), verifies from macOS, and exits 4 if unconfirmed.

import Foundation
import CoreGraphics
import AppKit
import ApplicationServices
import MachO
import Darwin

let TOOL_NAME = "window-tool"
let TOOL_VERSION = "0.1.0"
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
    static func signal(_ s: Int32) -> Int32 { 128 + s }
}

// MARK: - Global Output State & Ordered JSON

var jsonMode = false
var verboseMode = false
var quietMode = false
var helpTopic = ""

let procEnv = ProcessInfo.processInfo.environment
let colorOK = isatty(STDOUT_FILENO) == 1 && procEnv["NO_COLOR"] == nil && procEnv["TERM"] != "dumb"

enum JSON {
    case str(String), int(Int), uint64(UInt64), num(Double), bool(Bool), null, arr([JSON]), obj([(String, JSON)])

    var text: String {
        switch self {
        case .str(let s): return JSON.quote(s)
        case .int(let i): return String(i)
        case .uint64(let u): return String(u)
        case .num(let d): return JSON.number(d)
        case .bool(let b): return b ? "true" : "false"
        case .null: return "null"
        case .arr(let a): return "[" + a.map(\.text).joined(separator: ",") + "]"
        case .obj(let o): return "{" + o.map { JSON.quote($0.0) + ":" + $0.1.text }.joined(separator: ",") + "}"
        }
    }

    static func number(_ d: Double) -> String {
        guard d.isFinite else { return "null" }
        if d == d.rounded() && abs(d) < 1e15 { return String(Int(d)) }
        return String(format: "%.2f", d)
    }

    static func quote(_ s: String) -> String {
        var out = "\""
        for u in s.unicodeScalars {
            switch u {
            case "\"": out += "\\\""
            case "\\": out += "\\\\"
            case "\n": out += "\\n"
            case "\r": out += "\\r"
            case "\t": out += "\\t"
            default:
                if u.value < 0x20 || u.value == 0x7F || u.value == 0x2028 || u.value == 0x2029 {
                    out += String(format: "\\u%04x", u.value)
                } else {
                    out.unicodeScalars.append(u)
                }
            }
        }
        return out + "\""
    }
}

func emit(_ j: JSON) { print(j.text) }
func say(_ s: String) { if !quietMode { print(s) } }
func warn(_ s: String) { fputs(s + "\n", stderr) }
func vlog(_ s: String) { if verboseMode { warn("\(TOOL_NAME): \(s)") } }
func paint(_ s: String, _ sgr: String) -> String { colorOK ? "\u{1B}[\(sgr)m\(s)\u{1B}[0m" : s }

func nowISO8601() -> String {
    let f = ISO8601DateFormatter()
    f.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
    return f.string(from: Date())
}

func versionString() -> String {
    let dirtySuffix = BUILD_DIRTY ? "-dirty" : ""
    if BUILD_COMMIT == "dev" {
        return "\(TOOL_NAME) \(TOOL_VERSION) (\(SUITE_NAME) \(BUILD_SUITE_VERSION))"
    }
    return "\(TOOL_NAME) \(TOOL_VERSION) (\(SUITE_NAME) \(BUILD_SUITE_VERSION)+\(BUILD_COMMIT)\(dirtySuffix) built \(BUILD_UTC))"
}

func fail(_ message: String, code: Int32 = ExitCode.failed, extra: [(String, JSON)] = []) -> Never {
    if jsonMode {
        var fields: [(String, JSON)] = [
            ("success", .bool(false)),
            ("code", .int(Int(code))),
            ("error", .str(message))
        ]
        fields.append(contentsOf: extra)
        emit(.obj(fields))
    } else {
        warn("error: \(message)")
        if code == ExitCode.usage {
            let hint = helpTopic.isEmpty ? "\(TOOL_NAME) --help" : "\(TOOL_NAME) \(helpTopic) --help"
            warn("Run '\(hint)' for usage.")
        }
    }
    exit(code)
}

func msSince(_ t0: UInt64) -> Int {
    Int((DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000)
}

// MARK: - Accessibility Bridge (SIP-safe)

final class AXBridge {
    static let shared = AXBridge()

    typealias AXUIElementGetWindowFn = @convention(c) (AXUIElement, UnsafeMutablePointer<CGWindowID>) -> AXError
    typealias MainConnectionIDFn = @convention(c) () -> Int32
    typealias CopySpacesForWindowsFn = @convention(c) (Int32, Int32, CFArray) -> CFArray?

    private let axGetWindowFn: AXUIElementGetWindowFn?
    private let cid: Int32
    private let copySpacesForWindowsFn: CopySpacesForWindowsFn?

    private init() {
        let appSrv = dlopen("/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices", RTLD_LAZY)
        if let h = appSrv, let sym = dlsym(h, "_AXUIElementGetWindow") {
            self.axGetWindowFn = unsafeBitCast(sym, to: AXUIElementGetWindowFn.self)
        } else {
            self.axGetWindowFn = nil
        }

        let sl = dlopen("/System/Library/PrivateFrameworks/SkyLight.framework/SkyLight", RTLD_LAZY)
        if let sl = sl, let pConn = dlsym(sl, "SLSMainConnectionID") {
            self.cid = unsafeBitCast(pConn, to: MainConnectionIDFn.self)()
        } else {
            self.cid = 0
        }
        if let sl = sl, let pSpaces = dlsym(sl, "SLSCopySpacesForWindows") {
            self.copySpacesForWindowsFn = unsafeBitCast(pSpaces, to: CopySpacesForWindowsFn.self)
        } else {
            self.copySpacesForWindowsFn = nil
        }
    }

    func windowID(for element: AXUIElement) -> CGWindowID? {
        guard let fn = axGetWindowFn else { return nil }
        var wid: CGWindowID = 0
        let err = fn(element, &wid)
        return err == .success ? wid : nil
    }

    func hasAnySpace(wid: UInt32) -> Bool? {
        guard cid != 0, let fn = copySpacesForWindowsFn else { return nil }
        let sids = fn(cid, 0x7, [NSNumber(value: wid)] as CFArray) as? [UInt64] ?? []
        return !sids.isEmpty
    }
}

func axTrusted() -> Bool {
    AXIsProcessTrusted()
}

func requireAX(_ purpose: String) {
    if !axTrusted() {
        fail("Accessibility permission required to \(purpose). Grant access to your terminal in System Settings > Privacy & Security > Accessibility.", code: ExitCode.failed)
    }
}

func axBool(_ element: AXUIElement, _ attr: String) -> Bool? {
    var ref: CFTypeRef?
    guard AXUIElementCopyAttributeValue(element, attr as CFString, &ref) == .success else { return nil }
    if let b = ref as? Bool { return b }
    if let n = ref as? NSNumber { return n.boolValue }
    return nil
}

func axString(_ element: AXUIElement, _ attr: String) -> String? {
    var ref: CFTypeRef?
    guard AXUIElementCopyAttributeValue(element, attr as CFString, &ref) == .success else { return nil }
    return ref as? String
}

func axPoint(_ element: AXUIElement) -> CGPoint? {
    var ref: CFTypeRef?
    guard AXUIElementCopyAttributeValue(element, kAXPositionAttribute as CFString, &ref) == .success,
          let val = ref, CFGetTypeID(val) == AXValueGetTypeID() else { return nil }
    var pt = CGPoint.zero
    return AXValueGetValue(val as! AXValue, .cgPoint, &pt) ? pt : nil
}

func axSize(_ element: AXUIElement) -> CGSize? {
    var ref: CFTypeRef?
    guard AXUIElementCopyAttributeValue(element, kAXSizeAttribute as CFString, &ref) == .success,
          let val = ref, CFGetTypeID(val) == AXValueGetTypeID() else { return nil }
    var sz = CGSize.zero
    return AXValueGetValue(val as! AXValue, .cgSize, &sz) ? sz : nil
}

func axBounds(_ element: AXUIElement) -> RectBox? {
    guard let pt = axPoint(element), let sz = axSize(element) else { return nil }
    return RectBox(x: Double(pt.x), y: Double(pt.y), width: Double(sz.width), height: Double(sz.height))
}

func setAXPoint(_ element: AXUIElement, _ point: CGPoint) -> AXError {
    var pt = point
    guard let val = AXValueCreate(.cgPoint, &pt) else { return .failure }
    return AXUIElementSetAttributeValue(element, kAXPositionAttribute as CFString, val)
}

func setAXSize(_ element: AXUIElement, _ size: CGSize) -> AXError {
    var sz = size
    guard let val = AXValueCreate(.cgSize, &sz) else { return .failure }
    return AXUIElementSetAttributeValue(element, kAXSizeAttribute as CFString, val)
}

func axIsSettable(_ element: AXUIElement, _ attr: String) -> Bool {
    var settable: DarwinBoolean = false
    let err = AXUIElementIsAttributeSettable(element, attr as CFString, &settable)
    return err == .success && settable.boolValue
}

func axWindowsForPID(_ pid: Int32) -> [AXUIElement] {
    let appEl = AXUIElementCreateApplication(pid)
    var ref: CFTypeRef?
    let err = AXUIElementCopyAttributeValue(appEl, kAXWindowsAttribute as CFString, &ref)
    guard err == .success, let wins = ref as? [AXUIElement] else {
        vlog("AXUIElementCopyAttributeValue(kAXWindowsAttribute) pid=\(pid) returned \(err.rawValue)")
        return []
    }
    return wins
}

func axFocusedWindowForPID(_ pid: Int32) -> AXUIElement? {
    let appEl = AXUIElementCreateApplication(pid)
    var ref: CFTypeRef?
    if AXUIElementCopyAttributeValue(appEl, kAXFocusedWindowAttribute as CFString, &ref) == .success,
       let el = ref {
        return (el as! AXUIElement)
    }
    if AXUIElementCopyAttributeValue(appEl, kAXMainWindowAttribute as CFString, &ref) == .success,
       let el = ref {
        return (el as! AXUIElement)
    }
    return nil
}

func findAXWindow(pid: Int32, wid: UInt32, title: String) -> AXUIElement? {
    let axWindows = axWindowsForPID(pid)
    if axWindows.isEmpty { return nil }
    // Primary match: exact CGWindowID via _AXUIElementGetWindow
    for win in axWindows {
        if let axWid = AXBridge.shared.windowID(for: win), axWid == wid {
            return win
        }
    }
    // Fallback: exact non-empty title match
    if !title.isEmpty {
        for win in axWindows {
            if let t = axString(win, kAXTitleAttribute), t == title {
                return win
            }
        }
    }
    return nil
}

func axCloseButton(_ win: AXUIElement) -> AXUIElement? {
    var ref: CFTypeRef?
    guard AXUIElementCopyAttributeValue(win, kAXCloseButtonAttribute as CFString, &ref) == .success,
          let el = ref else { return nil }
    return (el as! AXUIElement)
}

func axMinimizeButton(_ win: AXUIElement) -> AXUIElement? {
    var ref: CFTypeRef?
    guard AXUIElementCopyAttributeValue(win, kAXMinimizeButtonAttribute as CFString, &ref) == .success,
          let el = ref else { return nil }
    return (el as! AXUIElement)
}

// MARK: - Core Data Models

struct RectBox: Equatable {
    let x: Double
    let y: Double
    let width: Double
    let height: Double

    var center: CGPoint { CGPoint(x: x + width / 2.0, y: y + height / 2.0) }

    func contains(_ pt: CGPoint) -> Bool {
        Double(pt.x) >= x && Double(pt.x) < x + width && Double(pt.y) >= y && Double(pt.y) < y + height
    }

    func roughlyEquals(_ other: RectBox, tolerance: Double) -> Bool {
        abs(x - other.x) <= tolerance &&
        abs(y - other.y) <= tolerance &&
        abs(width - other.width) <= tolerance &&
        abs(height - other.height) <= tolerance
    }

    func sizeRoughlyEquals(_ other: RectBox, tolerance: Double) -> Bool {
        abs(width - other.width) <= tolerance && abs(height - other.height) <= tolerance
    }

    var json: JSON {
        .obj([
            ("x", .num(x)),
            ("y", .num(y)),
            ("width", .num(width)),
            ("height", .num(height))
        ])
    }

    var shortDesc: String {
        "\(Int(round(width)))x\(Int(round(height)))@(\(Int(round(x))),\(Int(round(y))))"
    }
}

struct DisplayInfo {
    let index: Int
    let id: CGDirectDisplayID
    let uuid: String
    let name: String
    let isMain: Bool
    let frame: RectBox
    let visibleFrame: RectBox

    var stubJSON: JSON {
        .obj([
            ("index", .int(index)),
            ("id", .int(Int(id))),
            ("uuid", .str(uuid)),
            ("name", .str(name)),
            ("main", .bool(isMain))
        ])
    }
}

struct AppEntry {
    let pid: Int32
    let name: String
    let bundleId: String?
    let bundlePath: String?
    let frontmost: Bool
    let hidden: Bool
    let policy: String
    let windowCount: Int
    let onscreenWindowCount: Int

    var json: JSON {
        .obj([
            ("pid", .int(Int(pid))),
            ("name", .str(name)),
            ("bundle_id", bundleId.map { .str($0) } ?? .null),
            ("frontmost", .bool(frontmost)),
            ("hidden", .bool(hidden)),
            ("activation_policy", .str(policy)),
            ("window_count", .int(windowCount)),
            ("onscreen_window_count", .int(onscreenWindowCount))
        ])
    }
}

struct WindowEntry {
    let wid: UInt32
    let pid: Int32
    let app: String
    let bundleId: String?
    let title: String
    let layer: Int
    let alpha: Double
    let onscreen: Bool
    let minimized: Bool?
    let fullscreen: Bool?
    let bounds: RectBox
    let displayIndex: Int
    let displayUUID: String
    let isFrontmostApp: Bool
    let cgOrder: Int

    var label: String {
        let t = title.isEmpty ? "" : " — \(title)"
        return "[\(wid)] \(app)\(t)"
    }

    var json: JSON {
        .obj([
            ("wid", .int(Int(wid))),
            ("pid", .int(Int(pid))),
            ("app", .str(app)),
            ("bundle_id", bundleId.map { .str($0) } ?? .null),
            ("title", .str(title)),
            ("onscreen", .bool(onscreen)),
            ("minimized", minimized.map { .bool($0) } ?? .null),
            ("fullscreen", fullscreen.map { .bool($0) } ?? .null),
            ("frontmost_app", .bool(isFrontmostApp)),
            ("display_index", .int(displayIndex)),
            ("display_uuid", .str(displayUUID)),
            ("bounds", bounds.json)
        ])
    }
}

// MARK: - System Inspection Helpers

let ignoredHelperOwners: Set<String> = [
    "Window Server",
    "Dock",
    "Control Center",
    "Notification Center",
    "CursorUIViewService",
    "Wallpaper",
    "SystemUIServer",
    "TextInputMenuAgent",
    "AutoFill",
    "Open and Save Panel Service",
    "universalAccessAuthWarn",
    "CoreServicesUIAgent"
]

let protectedSystemApps: Set<String> = [
    "finder",
    "dock",
    "windowserver",
    "window server",
    "loginwindow",
    "systemuiserver",
    "controlcenter",
    "control center"
]

let protectedSystemBundles: Set<String> = [
    "com.apple.finder",
    "com.apple.dock",
    "com.apple.loginwindow",
    "com.apple.systemuiserver",
    "com.apple.controlcenter"
]

func displayUUIDString(for id: CGDirectDisplayID) -> String {
    if let cf = CGDisplayCreateUUIDFromDisplayID(id)?.takeRetainedValue(),
       let str = CFUUIDCreateString(nil, cf) as String? {
        return str.uppercased()
    }
    return "DISPLAY-\(id)"
}

func listDisplays() -> [DisplayInfo] {
    var dCount: UInt32 = 0
    CGGetOnlineDisplayList(0, nil, &dCount)
    var dIDs = [CGDirectDisplayID](repeating: 0, count: Int(dCount))
    if dCount > 0 {
        CGGetOnlineDisplayList(dCount, &dIDs, &dCount)
    }

    let primaryHeight: Double = Double(NSScreen.screens.first(where: {
        (($0.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber)?.uint32Value ?? 0) == CGMainDisplayID()
    })?.frame.height ?? CGFloat(CGDisplayPixelsHigh(CGMainDisplayID())))

    var screensByID: [CGDirectDisplayID: NSScreen] = [:]
    for s in NSScreen.screens {
        if let num = (s.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber)?.uint32Value {
            screensByID[num] = s
        }
    }

    var out: [DisplayInfo] = []
    for (idx, id) in dIDs.enumerated() {
        let uuid = displayUUIDString(for: id)
        let isMain = CGDisplayIsMain(id) != 0
        let isBuiltin = CGDisplayIsBuiltin(id) != 0
        let screen = screensByID[id]
        let name = screen?.localizedName ?? (isBuiltin ? "Built-in Display" : "Display \(id)")
        let cgBounds = CGDisplayBounds(id)
        let frame = RectBox(x: Double(cgBounds.origin.x), y: Double(cgBounds.origin.y),
                            width: Double(cgBounds.size.width), height: Double(cgBounds.size.height))
        let visFrame: RectBox
        if let vf = screen?.visibleFrame {
            let cgY = primaryHeight - Double(vf.origin.y + vf.height)
            visFrame = RectBox(x: Double(vf.origin.x), y: cgY, width: Double(vf.width), height: Double(vf.height))
        } else {
            visFrame = frame
        }
        out.append(DisplayInfo(index: idx, id: id, uuid: uuid, name: name, isMain: isMain,
                               frame: frame, visibleFrame: visFrame))
    }
    return out
}

func displayContaining(bounds: RectBox, in displays: [DisplayInfo]) -> DisplayInfo? {
    let c = bounds.center
    if let hit = displays.first(where: { $0.frame.contains(c) }) { return hit }
    var best: (DisplayInfo, Double)? = nil
    for d in displays {
        let ix = max(0, min(bounds.x + bounds.width, d.frame.x + d.frame.width) - max(bounds.x, d.frame.x))
        let iy = max(0, min(bounds.y + bounds.height, d.frame.y + d.frame.height) - max(bounds.y, d.frame.y))
        let area = ix * iy
        if best == nil || area > best!.1 { best = (d, area) }
    }
    return best?.0 ?? displays.first
}

func resolveDisplay(_ query: String, in displays: [DisplayInfo]) -> DisplayInfo {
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
    if uuidMatches.count > 1 {
        fail("display UUID prefix '\(query)' is ambiguous", code: ExitCode.usage)
    }
    if let exact = displays.first(where: { $0.name.lowercased() == lower }) { return exact }
    let subMatches = displays.filter { $0.name.lowercased().contains(lower) }
    if subMatches.count == 1 { return subMatches[0] }
    if subMatches.count > 1 {
        fail("display '\(query)' is ambiguous (\(subMatches.map(\.name).joined(separator: ", ")))", code: ExitCode.usage)
    }
    let available = displays.map { "[\($0.index)] \($0.name) (\($0.uuid))" }.joined(separator: ", ")
    fail("display '\(query)' not found. Online: \(available)", code: ExitCode.failed)
}

func policyName(_ p: NSApplication.ActivationPolicy) -> String {
    switch p {
    case .regular: return "regular"
    case .accessory: return "accessory"
    case .prohibited: return "prohibited"
    @unknown default: return "unknown"
    }
}

func collectWindows(includeAll: Bool = false, inspectAXForPIDs: Set<Int32>? = nil) -> ([WindowEntry], [DisplayInfo]) {
    let t0 = DispatchTime.now().uptimeNanoseconds
    let displays = listDisplays()
    let rawCG = CGWindowListCopyWindowInfo([.excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] ?? []
    let frontPID = NSWorkspace.shared.frontmostApplication?.processIdentifier ?? -1

    var bundleCache: [Int32: String?] = [:]
    func bundleID(for pid: Int32) -> String? {
        if let cached = bundleCache[pid] { return cached }
        let bid = NSRunningApplication(processIdentifier: pid)?.bundleIdentifier
        bundleCache[pid] = bid
        return bid
    }

    // Optional AX metadata lookup (minimized / fullscreen) if AX is trusted
    var axStateByWid: [UInt32: (minimized: Bool?, fullscreen: Bool?, title: String?)] = [:]
    if axTrusted() {
        var pidsToQuery: Set<Int32> = []
        if let specific = inspectAXForPIDs {
            pidsToQuery = specific
        } else {
            for w in rawCG {
                let layer = (w[kCGWindowLayer as String] as? Int) ?? -1
                guard layer == 0 else { continue }
                let owner = (w[kCGWindowOwnerName as String] as? String) ?? ""
                if !includeAll && ignoredHelperOwners.contains(owner) { continue }
                if let pid = w[kCGWindowOwnerPID as String] as? Int32 {
                    pidsToQuery.insert(pid)
                }
            }
        }
        for pid in pidsToQuery {
            for axWin in axWindowsForPID(pid) {
                if let wid = AXBridge.shared.windowID(for: axWin) {
                    let minVal = axBool(axWin, kAXMinimizedAttribute)
                    let fsVal = axBool(axWin, "AXFullScreen")
                    let tVal = axString(axWin, kAXTitleAttribute)
                    axStateByWid[wid] = (minVal, fsVal, tVal)
                }
            }
        }
    }

    var wins: [WindowEntry] = []
    for (ord, info) in rawCG.enumerated() {
        guard let wid = info[kCGWindowNumber as String] as? UInt32 else { continue }
        let layer = (info[kCGWindowLayer as String] as? Int) ?? -1
        if !includeAll && layer != 0 { continue }

        let owner = (info[kCGWindowOwnerName as String] as? String) ?? ""
        var title = (info[kCGWindowName as String] as? String) ?? ""
        let pid = (info[kCGWindowOwnerPID as String] as? Int32) ?? 0
        let alpha = (info[kCGWindowAlpha as String] as? Double) ?? 1.0
        let onscreen = (info[kCGWindowIsOnscreen as String] as? Bool) ?? false

        let bDict = info[kCGWindowBounds as String] as? [String: Any]
        let bx = (bDict?["X"] as? Double) ?? 0
        let by = (bDict?["Y"] as? Double) ?? 0
        let bw = (bDict?["Width"] as? Double) ?? 0
        let bh = (bDict?["Height"] as? Double) ?? 0
        let bounds = RectBox(x: bx, y: by, width: bw, height: bh)

        let axMeta = axStateByWid[wid]
        if title.isEmpty, let axT = axMeta?.title, !axT.isEmpty {
            title = axT
        }

        if !includeAll {
            if alpha <= 0.01 { continue }
            if bw <= 1 || bh <= 1 { continue }
            if ignoredHelperOwners.contains(owner) { continue }
            if title.isEmpty && bw < 50 && bh < 50 { continue }
            // Skip offscreen untitled AppKit/menu-bar backing windows that belong to no Space and no AX window
            if !onscreen && title.isEmpty && axMeta == nil {
                if AXBridge.shared.hasAnySpace(wid: wid) == false { continue }
            }
        }

        let disp = displayContaining(bounds: bounds, in: displays)
        wins.append(WindowEntry(
            wid: wid,
            pid: pid,
            app: owner,
            bundleId: bundleID(for: pid),
            title: title,
            layer: layer,
            alpha: alpha,
            onscreen: onscreen,
            minimized: axMeta?.minimized,
            fullscreen: axMeta?.fullscreen,
            bounds: bounds,
            displayIndex: disp?.index ?? 0,
            displayUUID: disp?.uuid ?? "",
            isFrontmostApp: pid == frontPID,
            cgOrder: ord
        ))
    }

    vlog("collected \(wins.count) window(s) across \(displays.count) display(s) in \(msSince(t0))ms (axTrusted=\(axTrusted()))")
    return (wins, displays)
}

func collectRunningApps(includeAll: Bool = false) -> [AppEntry] {
    let (wins, _) = collectWindows(includeAll: false, inspectAXForPIDs: [])
    var totalByPID: [Int32: Int] = [:]
    var onscreenByPID: [Int32: Int] = [:]
    for w in wins {
        totalByPID[w.pid, default: 0] += 1
        if w.onscreen { onscreenByPID[w.pid, default: 0] += 1 }
    }

    let running = NSWorkspace.shared.runningApplications
    var out: [AppEntry] = []
    for app in running {
        if !includeAll && app.activationPolicy != .regular { continue }
        let name = app.localizedName ?? app.bundleURL?.deletingPathExtension().lastPathComponent ?? "pid:\(app.processIdentifier)"
        out.append(AppEntry(
            pid: app.processIdentifier,
            name: name,
            bundleId: app.bundleIdentifier,
            bundlePath: app.bundleURL?.path,
            frontmost: app.isActive,
            hidden: app.isHidden,
            policy: policyName(app.activationPolicy),
            windowCount: totalByPID[app.processIdentifier, default: 0],
            onscreenWindowCount: onscreenByPID[app.processIdentifier, default: 0]
        ))
    }
    out.sort { a, b in
        if a.frontmost != b.frontmost { return a.frontmost }
        return a.name.localizedCaseInsensitiveCompare(b.name) == .orderedAscending
    }
    return out
}

func currentWindowInfo(wid: UInt32) -> (exists: Bool, onscreen: Bool, bounds: RectBox?) {
    let list = CGWindowListCopyWindowInfo([.optionIncludingWindow], wid) as? [[String: Any]] ?? []
    guard let info = list.first else { return (false, false, nil) }
    let on = (info[kCGWindowIsOnscreen as String] as? Bool) ?? false
    let bDict = info[kCGWindowBounds as String] as? [String: Any]
    let bounds = bDict.map {
        RectBox(
            x: ($0["X"] as? Double) ?? 0,
            y: ($0["Y"] as? Double) ?? 0,
            width: ($0["Width"] as? Double) ?? 0,
            height: ($0["Height"] as? Double) ?? 0
        )
    }
    return (true, on, bounds)
}

func topOnscreenWindowID(forPID pid: Int32? = nil) -> UInt32? {
    let list = CGWindowListCopyWindowInfo([.optionOnScreenOnly, .excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] ?? []
    for info in list {
        let layer = (info[kCGWindowLayer as String] as? Int) ?? -1
        guard layer == 0 else { continue }
        let owner = (info[kCGWindowOwnerName as String] as? String) ?? ""
        if ignoredHelperOwners.contains(owner) { continue }
        let wPid = (info[kCGWindowOwnerPID as String] as? Int32) ?? 0
        if let filter = pid, wPid != filter { continue }
        let alpha = (info[kCGWindowAlpha as String] as? Double) ?? 1.0
        if alpha <= 0.01 { continue }
        if let wid = info[kCGWindowNumber as String] as? UInt32 {
            return wid
        }
    }
    return nil
}

func ancestorPIDs() -> Set<Int32> {
    var result: Set<Int32> = []
    var cur = getpid()
    for _ in 0..<32 {
        if cur <= 1 || result.contains(cur) { break }
        result.insert(cur)
        var info = kinfo_proc()
        var size = MemoryLayout<kinfo_proc>.size
        var mib: [Int32] = [CTL_KERN, KERN_PROC, KERN_PROC_PID, cur]
        let ok = sysctl(&mib, UInt32(mib.count), &info, &size, nil, 0)
        if ok != 0 || size == 0 { break }
        cur = info.kp_eproc.e_ppid
    }
    return result
}

func activateApp(_ app: NSRunningApplication) -> Bool {
    if #available(macOS 14.0, *) {
        return app.activate()
    } else {
        return app.activate(options: [.activateIgnoringOtherApps])
    }
}

// MARK: - Wildcard / Glob / Regex Pattern Matching

struct StringMatcher {
    enum Kind {
        case matchAll
        case regex(NSRegularExpression)
        case plain(String)
    }

    let raw: String
    let kind: Kind
    let isExplicitPattern: Bool

    static func compile(_ raw: String, forceRegex: Bool = false, stripAppSuffix: Bool = false) -> StringMatcher {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if !forceRegex && (trimmed == "*" || trimmed == "{*}") {
            return StringMatcher(raw: trimmed, kind: .matchAll, isExplicitPattern: true)
        }
        var regexBody: String? = nil
        if forceRegex {
            regexBody = trimmed
        } else if trimmed.lowercased().hasPrefix("re:") {
            regexBody = String(trimmed.dropFirst(3))
        } else if trimmed.count >= 2 && trimmed.hasPrefix("/") {
            if trimmed.hasSuffix("/i") && trimmed.count >= 3 {
                regexBody = String(trimmed.dropFirst().dropLast(2))
            } else if trimmed.hasSuffix("/") {
                regexBody = String(trimmed.dropFirst().dropLast())
            }
        }
        if let body = regexBody {
            guard !body.isEmpty else { fail("empty regex pattern '\(raw)'", code: ExitCode.usage) }
            guard let re = try? NSRegularExpression(pattern: body, options: [.caseInsensitive]) else {
                fail("invalid regex pattern '\(raw)'", code: ExitCode.usage)
            }
            return StringMatcher(raw: trimmed, kind: .regex(re), isExplicitPattern: true)
        }
        if trimmed.contains("*") || trimmed.contains("?") {
            var escaped = "^"
            for ch in trimmed {
                switch ch {
                case "*": escaped += ".*"
                case "?": escaped += "."
                default: escaped += NSRegularExpression.escapedPattern(for: String(ch))
                }
            }
            escaped += "$"
            guard let re = try? NSRegularExpression(pattern: escaped, options: [.caseInsensitive, .dotMatchesLineSeparators]) else {
                fail("invalid wildcard pattern '\(raw)'", code: ExitCode.usage)
            }
            return StringMatcher(raw: trimmed, kind: .regex(re), isExplicitPattern: true)
        }
        var lower = trimmed.lowercased()
        if stripAppSuffix && lower.hasSuffix(".app") {
            lower = String(lower.dropLast(4))
        }
        return StringMatcher(raw: trimmed, kind: .plain(lower), isExplicitPattern: false)
    }

    func matches(_ candidate: String) -> Bool {
        switch kind {
        case .matchAll:
            return true
        case .regex(let re):
            let range = NSRange(candidate.startIndex..., in: candidate)
            return re.firstMatch(in: candidate, options: [], range: range) != nil
        case .plain(let needle):
            return candidate.lowercased().contains(needle)
        }
    }

    func matchesExact(_ candidate: String) -> Bool {
        switch kind {
        case .matchAll: return true
        case .regex: return matches(candidate)
        case .plain(let needle): return candidate.lowercased() == needle
        }
    }
}

func isAllKeyword(_ s: String) -> Bool {
    let t = s.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    return t == "*" || t == "{*}" || t == "all"
}

func isCurrentAppKeyword(_ s: String) -> Bool {
    let t = s.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    return t == "current" || t == "front" || t == "focused" || t == "frontmost"
}

func isBatchQuery(_ query: String?, forceRegex: Bool) -> Bool {
    guard let q = query else { return false }
    if isAllKeyword(q) { return true }
    return StringMatcher.compile(q, forceRegex: forceRegex, stripAppSuffix: true).isExplicitPattern
}

// MARK: - Target Resolvers

func resolveRunningApp(_ query: String) -> NSRunningApplication {
    let q = query.trimmingCharacters(in: .whitespacesAndNewlines)
    let lower = q.lowercased()

    if lower == "current" || lower == "front" || lower == "focused" || lower == "frontmost" {
        guard let front = NSWorkspace.shared.frontmostApplication else {
            fail("no frontmost application found", code: ExitCode.failed)
        }
        return front
    }

    let all = NSWorkspace.shared.runningApplications
    if let pid = Int32(q) {
        if let byPID = all.first(where: { $0.processIdentifier == pid }) {
            return byPID
        }
        fail("no running application with PID \(pid)", code: ExitCode.failed)
    }

    let stripped = lower.hasSuffix(".app") ? String(lower.dropLast(4)) : lower

    // Exact bundle ID
    if let exactBundle = all.first(where: { $0.bundleIdentifier?.lowercased() == stripped }) {
        return exactBundle
    }
    // Exact name (prefer .regular)
    let exactName = all.filter { ($0.localizedName ?? "").lowercased() == stripped }
    if let reg = exactName.first(where: { $0.activationPolicy == .regular }) { return reg }
    if let any = exactName.first { return any }

    // Substring match (prefer .regular)
    let regSub = all.filter {
        $0.activationPolicy == .regular && (
            ($0.localizedName ?? "").lowercased().contains(stripped) ||
            ($0.bundleIdentifier?.lowercased().contains(stripped) ?? false)
        )
    }
    if regSub.count == 1 { return regSub[0] }
    if regSub.count > 1 {
        let names = regSub.compactMap(\.localizedName).joined(separator: ", ")
        fail("application '\(query)' is ambiguous (matches: \(names))", code: ExitCode.usage)
    }

    let anySub = all.filter {
        ($0.localizedName ?? "").lowercased().contains(stripped) ||
        ($0.bundleIdentifier?.lowercased().contains(stripped) ?? false)
    }
    if anySub.count == 1 { return anySub[0] }
    if anySub.count > 1 {
        let names = anySub.compactMap(\.localizedName).joined(separator: ", ")
        fail("application '\(query)' is ambiguous (matches: \(names))", code: ExitCode.usage)
    }

    fail("running application '\(query)' not found. Run '\(TOOL_NAME) running' to list running apps.", code: ExitCode.failed)
}

func resolveAppsBatch(query: String?, appFilter: String?, forceRegex: Bool) -> [NSRunningApplication] {
    let allRegular = NSWorkspace.shared.runningApplications.filter { $0.activationPolicy == .regular }
    var candidates = allRegular

    func applyAppMatcher(_ raw: String, to list: [NSRunningApplication]) -> [NSRunningApplication] {
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if !forceRegex && isAllKeyword(trimmed) { return list }
        let lower = trimmed.lowercased()
        if !forceRegex && isCurrentAppKeyword(lower) {
            return NSWorkspace.shared.frontmostApplication.map { [$0] } ?? []
        }
        if !forceRegex, let pid = Int32(trimmed) {
            return NSWorkspace.shared.runningApplications.filter { $0.processIdentifier == pid }
        }
        let m = StringMatcher.compile(trimmed, forceRegex: forceRegex, stripAppSuffix: true)
        if !m.isExplicitPattern {
            let exact = list.filter {
                m.matchesExact($0.localizedName ?? "") || ($0.bundleIdentifier.map { m.matchesExact($0) } ?? false)
            }
            if !exact.isEmpty { return exact }
        }
        let regHits = list.filter {
            m.matches($0.localizedName ?? "") || ($0.bundleIdentifier.map { m.matches($0) } ?? false)
        }
        if !regHits.isEmpty { return regHits }
        // Fallback to all running apps if an exact non-regular bundle/name was requested
        return NSWorkspace.shared.runningApplications.filter {
            m.matches($0.localizedName ?? "") || ($0.bundleIdentifier.map { m.matches($0) } ?? false)
        }
    }

    if let af = appFilter, !af.isEmpty {
        candidates = applyAppMatcher(af, to: candidates)
    }
    if let q = query, !q.isEmpty {
        candidates = applyAppMatcher(q, to: candidates)
    }
    var seen: Set<Int32> = []
    return candidates.filter { seen.insert($0.processIdentifier).inserted }
}

func resolveWindow(_ query: String, titleFilter: String?, forceRegex: Bool = false, preferMinimized: Bool = false) -> (WindowEntry, [DisplayInfo]) {
    let q = query.trimmingCharacters(in: .whitespacesAndNewlines)
    let lower = q.lowercased()
    let (allWins, displays) = collectWindows(includeAll: false)
    var candidates = allWins

    if let tf = titleFilter, !tf.isEmpty {
        let tm = StringMatcher.compile(tf, forceRegex: forceRegex)
        candidates = candidates.filter { tm.matches($0.title) }
    }

    if !forceRegex && isCurrentAppKeyword(lower) {
        if axTrusted(), let frontApp = NSWorkspace.shared.frontmostApplication,
           let axFocused = axFocusedWindowForPID(frontApp.processIdentifier),
           let axWid = AXBridge.shared.windowID(for: axFocused),
           let match = candidates.first(where: { $0.wid == axWid }) {
            return (match, displays)
        }
        if let front = candidates.first(where: { $0.onscreen && $0.isFrontmostApp })
            ?? candidates.first(where: { $0.onscreen }) {
            return (front, displays)
        }
        fail("no onscreen frontmost window found", code: ExitCode.failed)
    }

    if !forceRegex, let wid = UInt32(q) {
        if let w = candidates.first(where: { $0.wid == wid }) { return (w, displays) }
        let (fullWins, fullDisps) = collectWindows(includeAll: true)
        if let w = fullWins.first(where: { $0.wid == wid }) { return (w, fullDisps) }
        fail("window id \(wid) not found", code: ExitCode.failed)
    }

    let qm = StringMatcher.compile(q, forceRegex: forceRegex, stripAppSuffix: true)
    let exactApp = !qm.isExplicitPattern ? candidates.filter { qm.matchesExact($0.app) } : []
    let subApp = exactApp.isEmpty ? candidates.filter {
        qm.matches($0.app) ||
        ($0.bundleId.map { qm.matches($0) } ?? false) ||
        qm.matches($0.title)
    } : exactApp

    if !subApp.isEmpty {
        if preferMinimized {
            if let m = subApp.first(where: { $0.minimized == true }) { return (m, displays) }
            if let off = subApp.first(where: { !$0.onscreen }) { return (off, displays) }
        } else {
            if let on = subApp.first(where: { $0.onscreen && $0.minimized != true }) { return (on, displays) }
            if let on = subApp.first(where: { $0.onscreen }) { return (on, displays) }
        }
        return (subApp[0], displays)
    }

    fail("no window matching '\(query)' found. Run '\(TOOL_NAME) list' to list available windows.", code: ExitCode.failed)
}

func filterWindowsByApp(_ af: String, in list: [WindowEntry], forceRegex: Bool) -> [WindowEntry] {
    if !forceRegex && isCurrentAppKeyword(af) {
        if let frontPID = NSWorkspace.shared.frontmostApplication?.processIdentifier {
            let byPID = list.filter { $0.pid == frontPID }
            if !byPID.isEmpty { return byPID }
        }
        return list.filter { $0.isFrontmostApp }
    }
    let am = StringMatcher.compile(af, forceRegex: forceRegex, stripAppSuffix: true)
    if !am.isExplicitPattern {
        let exact = list.filter { am.matchesExact($0.app) }
        if !exact.isEmpty { return exact }
    }
    return list.filter { am.matches($0.app) || ($0.bundleId.map { am.matches($0) } ?? false) }
}

func resolveWindowsBatch(query: String?, appFilter: String?, titleFilter: String?,
                         forceRegex: Bool) -> ([WindowEntry], [DisplayInfo]) {
    let (allWins, displays) = collectWindows(includeAll: false)
    var candidates = allWins

    if let af = appFilter, !af.isEmpty {
        candidates = filterWindowsByApp(af, in: candidates, forceRegex: forceRegex)
    }
    if let tf = titleFilter, !tf.isEmpty {
        let tm = StringMatcher.compile(tf, forceRegex: forceRegex)
        candidates = candidates.filter { tm.matches($0.title) }
    }
    if let q = query, !q.isEmpty, !(!forceRegex && isAllKeyword(q)) {
        let trimmed = q.trimmingCharacters(in: .whitespacesAndNewlines)
        let lower = trimmed.lowercased()
        if !forceRegex && isCurrentAppKeyword(lower) {
            if let front = candidates.first(where: { $0.onscreen && $0.isFrontmostApp })
                ?? candidates.first(where: { $0.onscreen }) {
                return ([front], displays)
            }
            return ([], displays)
        }
        if !forceRegex, let wid = UInt32(trimmed) {
            if let w = candidates.first(where: { $0.wid == wid }) { return ([w], displays) }
            let (fullWins, fullDisps) = collectWindows(includeAll: true)
            if let w = fullWins.first(where: { $0.wid == wid }) { return ([w], fullDisps) }
            return ([], displays)
        }
        let qm = StringMatcher.compile(trimmed, forceRegex: forceRegex, stripAppSuffix: true)
        if !qm.isExplicitPattern {
            let exact = candidates.filter { qm.matchesExact($0.app) }
            if !exact.isEmpty {
                candidates = exact
            } else {
                candidates = candidates.filter {
                    qm.matches($0.app) || ($0.bundleId.map { qm.matches($0) } ?? false) || qm.matches($0.title)
                }
            }
        } else {
            candidates = candidates.filter {
                qm.matches($0.app) || ($0.bundleId.map { qm.matches($0) } ?? false) || qm.matches($0.title)
            }
        }
    }
    var seen: Set<UInt32> = []
    return (candidates.filter { seen.insert($0.wid).inserted }, displays)
}

// MARK: - Tile Presets & Dimension Parsing

let tilePresetAliases: [String: String] = [
    "left": "left",
    "right": "right",
    "top": "top",
    "bottom": "bottom",
    "maximize": "maximize",
    "max": "maximize",
    "full": "maximize",
    "center": "center",
    "top-left": "top-left",
    "tl": "top-left",
    "top-right": "top-right",
    "tr": "top-right",
    "bottom-left": "bottom-left",
    "bl": "bottom-left",
    "bottom-right": "bottom-right",
    "br": "bottom-right",
    "left-third": "left-third",
    "center-third": "center-third",
    "right-third": "right-third",
    "left-two-thirds": "left-two-thirds",
    "right-two-thirds": "right-two-thirds"
]

func canonicalTilePreset(_ raw: String) -> String? {
    tilePresetAliases[raw.trimmingCharacters(in: .whitespaces).lowercased()]
}

enum DynamicTileLayout {
    case gridAuto
    case gridFixed(rows: Int, cols: Int)
    case columnsAuto
    case columnsFixed(Int)
    case rowsAuto
    case rowsFixed(Int)
    case mainLeft
    case mainRight

    var canonicalName: String {
        switch self {
        case .gridAuto: return "grid"
        case .gridFixed(let r, let c): return "grid:\(r)x\(c)"
        case .columnsAuto: return "columns"
        case .columnsFixed(let c): return c == 3 ? "tri-column" : "cols:\(c)"
        case .rowsAuto: return "rows"
        case .rowsFixed(let r): return "rows:\(r)"
        case .mainLeft: return "main-left"
        case .mainRight: return "main-right"
        }
    }
}

func parseDynamicTileLayout(_ raw: String) -> DynamicTileLayout? {
    let s = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    switch s {
    case "grid", "auto":
        return .gridAuto
    case "columns", "cols", "hsplit":
        return .columnsAuto
    case "tri-column", "tricolumn", "3col", "3-col", "thirds":
        return .columnsFixed(3)
    case "rows", "vsplit":
        return .rowsAuto
    case "main-left", "master-left":
        return .mainLeft
    case "main-right", "master-right":
        return .mainRight
    default:
        break
    }
    if s.hasPrefix("grid:") {
        let dims = s.dropFirst(5).split(separator: "x")
        if dims.count == 2, let r = Int(dims[0]), let c = Int(dims[1]), r >= 1, r <= 16, c >= 1, c <= 16 {
            return .gridFixed(rows: r, cols: c)
        }
    }
    if s.hasPrefix("cols:") || s.hasPrefix("columns:") {
        let val = s.hasPrefix("cols:") ? s.dropFirst(5) : s.dropFirst(8)
        if let c = Int(val), c >= 1, c <= 16 { return .columnsFixed(c) }
    }
    if s.hasPrefix("rows:") {
        if let r = Int(s.dropFirst(5)), r >= 1, r <= 16 { return .rowsFixed(r) }
    }
    return nil
}

func computeDynamicTileRects(layout: DynamicTileLayout, count n: Int, visibleFrame vf: RectBox, gap: Double) -> (rects: [RectBox], rows: Int, cols: Int) {
    guard n > 0 else { return ([], 0, 0) }
    let g = max(0.0, gap)
    let innerX = vf.x + g
    let innerY = vf.y + g
    let innerW = max(100.0, vf.width - 2.0 * g)
    let innerH = max(100.0, vf.height - 2.0 * g)

    func gridRects(rows: Int, cols: Int, stretchLastRow: Bool) -> [RectBox] {
        let r = max(1, rows)
        let c = max(1, cols)
        let cellH = floor((innerH - Double(r - 1) * g) / Double(r))
        var out: [RectBox] = []
        out.reserveCapacity(n)
        for idx in 0..<n {
            let slot = idx % (r * c)
            let row = slot / c
            let col = slot % c
            let isLastRow = (row == r - 1)
            let itemsInRow: Int
            if stretchLastRow && isLastRow && n <= r * c {
                let rem = n - row * c
                itemsInRow = max(1, min(c, rem))
            } else {
                itemsInRow = c
            }
            let rowCellW = floor((innerW - Double(itemsInRow - 1) * g) / Double(itemsInRow))
            let x = innerX + Double(col) * (rowCellW + g)
            let y = innerY + Double(row) * (cellH + g)
            let w = (col == itemsInRow - 1) ? max(100.0, innerX + innerW - x) : rowCellW
            let h = (row == r - 1) ? max(100.0, innerY + innerH - y) : cellH
            out.append(RectBox(x: round(x), y: round(y), width: round(w), height: round(h)))
        }
        return out
    }

    switch layout {
    case .gridAuto:
        let cols = max(1, Int(ceil(sqrt(Double(n)))))
        let rows = max(1, Int(ceil(Double(n) / Double(cols))))
        return (gridRects(rows: rows, cols: cols, stretchLastRow: true), rows, cols)
    case .gridFixed(let r, let c):
        return (gridRects(rows: r, cols: c, stretchLastRow: false), r, c)
    case .columnsAuto:
        return (gridRects(rows: 1, cols: n, stretchLastRow: false), 1, n)
    case .columnsFixed(let c):
        let rows = max(1, Int(ceil(Double(n) / Double(c))))
        return (gridRects(rows: rows, cols: c, stretchLastRow: true), rows, c)
    case .rowsAuto:
        return (gridRects(rows: n, cols: 1, stretchLastRow: false), n, 1)
    case .rowsFixed(let r):
        let cols = max(1, Int(ceil(Double(n) / Double(r))))
        return (gridRects(rows: r, cols: cols, stretchLastRow: false), r, cols)
    case .mainLeft, .mainRight:
        if n == 1 {
            return ([RectBox(x: round(innerX), y: round(innerY), width: round(innerW), height: round(innerH))], 1, 1)
        }
        let mainW = floor((innerW - g) * 0.5)
        let sideW = max(100.0, innerW - mainW - g)
        let stackCount = n - 1
        let stackH = floor((innerH - Double(stackCount - 1) * g) / Double(stackCount))
        let isLeft = { if case .mainLeft = layout { return true }; return false }()
        let mainX = isLeft ? innerX : (innerX + sideW + g)
        let sideX = isLeft ? (innerX + mainW + g) : innerX
        var out: [RectBox] = [RectBox(x: round(mainX), y: round(innerY), width: round(mainW), height: round(innerH))]
        for k in 0..<stackCount {
            let y = innerY + Double(k) * (stackH + g)
            let h = (k == stackCount - 1) ? max(100.0, innerY + innerH - y) : stackH
            out.append(RectBox(x: round(sideX), y: round(y), width: round(sideW), height: round(h)))
        }
        return (out, stackCount, 2)
    }
}

func computeTileBounds(preset: String, visibleFrame vf: RectBox, current: RectBox, gap: Double) -> RectBox {
    let g = max(0.0, gap)
    let innerX = vf.x + g
    let innerY = vf.y + g
    let innerW = max(100.0, vf.width - 2.0 * g)
    let innerH = max(100.0, vf.height - 2.0 * g)
    let halfW = floor((innerW - g) / 2.0)
    let halfH = floor((innerH - g) / 2.0)
    let thirdW = floor((innerW - 2.0 * g) / 3.0)
    let twoThirdW = floor(innerW - thirdW - g)

    switch preset {
    case "left":
        return RectBox(x: round(innerX), y: round(innerY), width: round(halfW), height: round(innerH))
    case "right":
        return RectBox(x: round(innerX + innerW - halfW), y: round(innerY), width: round(halfW), height: round(innerH))
    case "top":
        return RectBox(x: round(innerX), y: round(innerY), width: round(innerW), height: round(halfH))
    case "bottom":
        return RectBox(x: round(innerX), y: round(innerY + innerH - halfH), width: round(innerW), height: round(halfH))
    case "maximize":
        return RectBox(x: round(innerX), y: round(innerY), width: round(innerW), height: round(innerH))
    case "center":
        let w = min(current.width, innerW)
        let h = min(current.height, innerH)
        let x = innerX + (innerW - w) / 2.0
        let y = innerY + (innerH - h) / 2.0
        return RectBox(x: round(x), y: round(y), width: round(w), height: round(h))
    case "top-left":
        return RectBox(x: round(innerX), y: round(innerY), width: round(halfW), height: round(halfH))
    case "top-right":
        return RectBox(x: round(innerX + innerW - halfW), y: round(innerY), width: round(halfW), height: round(halfH))
    case "bottom-left":
        return RectBox(x: round(innerX), y: round(innerY + innerH - halfH), width: round(halfW), height: round(halfH))
    case "bottom-right":
        return RectBox(x: round(innerX + innerW - halfW), y: round(innerY + innerH - halfH), width: round(halfW), height: round(halfH))
    case "left-third":
        return RectBox(x: round(innerX), y: round(innerY), width: round(thirdW), height: round(innerH))
    case "center-third":
        return RectBox(x: round(innerX + thirdW + g), y: round(innerY), width: round(thirdW), height: round(innerH))
    case "right-third":
        return RectBox(x: round(innerX + innerW - thirdW), y: round(innerY), width: round(thirdW), height: round(innerH))
    case "left-two-thirds":
        return RectBox(x: round(innerX), y: round(innerY), width: round(twoThirdW), height: round(innerH))
    case "right-two-thirds":
        return RectBox(x: round(innerX + innerW - twoThirdW), y: round(innerY), width: round(twoThirdW), height: round(innerH))
    default:
        fail("invalid tile preset '\(preset)'", code: ExitCode.usage)
    }
}

func parseDimComponent(_ raw: String, reference: Double, current: Double) -> Double? {
    let s = raw.trimmingCharacters(in: .whitespaces)
    if s.isEmpty { return current }
    if s.hasSuffix("%") {
        guard let pct = Double(s.dropLast()), pct > 0, pct <= 100 else { return nil }
        return round(reference * (pct / 100.0))
    }
    guard let px = Double(s), px > 0 else { return nil }
    return round(px)
}

func parseSizeSpec(_ spec: String, visibleFrame: RectBox, current: RectBox) -> (width: Double, height: Double)? {
    let normalized = spec.trimmingCharacters(in: .whitespaces).lowercased()
    let sep: Character
    if normalized.contains("x") {
        sep = "x"
    } else if normalized.contains(",") {
        sep = ","
    } else {
        return nil
    }
    let parts = normalized.split(separator: sep, omittingEmptySubsequences: false).map(String.init)
    guard parts.count == 2 else { return nil }
    if parts[0].trimmingCharacters(in: .whitespaces).isEmpty &&
       parts[1].trimmingCharacters(in: .whitespaces).isEmpty {
        return nil
    }
    guard let w = parseDimComponent(parts[0], reference: visibleFrame.width, current: current.width),
          let h = parseDimComponent(parts[1], reference: visibleFrame.height, current: current.height) else {
        return nil
    }
    return (w, h)
}

func parsePointSpec(_ spec: String) -> (x: Double, y: Double)? {
    let parts = spec.trimmingCharacters(in: .whitespaces).split(separator: ",", omittingEmptySubsequences: false).map {
        $0.trimmingCharacters(in: .whitespaces)
    }
    guard parts.count == 2, let x = Double(parts[0]), let y = Double(parts[1]) else { return nil }
    return (round(x), round(y))
}

// MARK: - Subcommands: Inspection

func cmdRunning(_ args: [String]) {
    helpTopic = "running"
    var includeAll = false
    var hiddenOnly = false
    var appFilter: String? = nil
    var forceRegex = false

    var i = 0
    while i < args.count {
        let a = args[i]
        switch a {
        case "--all":
            includeAll = true
        case "--hidden":
            hiddenOnly = true
        case "--regex":
            forceRegex = true
        case "-a", "--app":
            i += 1
            guard i < args.count else { fail("--app requires a value", code: ExitCode.usage) }
            appFilter = args[i]
        default:
            if a.hasPrefix("-") { fail("unknown option '\(a)'", code: ExitCode.usage) }
            fail("unexpected argument '\(a)'", code: ExitCode.usage)
        }
        i += 1
    }

    var apps = collectRunningApps(includeAll: includeAll)
    if hiddenOnly {
        apps = apps.filter(\.hidden)
    }
    if let af = appFilter {
        if !forceRegex && isCurrentAppKeyword(af) {
            apps = apps.filter(\.frontmost)
        } else {
            let am = StringMatcher.compile(af, forceRegex: forceRegex, stripAppSuffix: true)
            apps = apps.filter {
                am.matches($0.name) || ($0.bundleId.map { am.matches($0) } ?? false)
            }
        }
    }

    let frontName = NSWorkspace.shared.frontmostApplication?.localizedName

    if jsonMode {
        emit(.obj([
            ("frontmost_app", frontName.map { .str($0) } ?? .null),
            ("count", .int(apps.count)),
            ("apps", .arr(apps.map(\.json)))
        ]))
        return
    }

    if apps.isEmpty {
        say("No matching running applications.")
        return
    }

    for app in apps {
        let mark = app.frontmost ? paint("*", "32;1") : (app.hidden ? paint("H", "33") : " ")
        let bid = app.bundleId ?? "(no bundle id)"
        let winLabel = app.windowCount == 1 ? "1 win" : "\(app.windowCount) wins"
        let hiddenTag = app.hidden ? paint(" [hidden]", "33") : ""
        let frontTag = app.frontmost ? paint(" [front]", "36") : ""
        say("\(mark) [\(app.pid)]  \(app.name)  \(paint(bid, "2"))  (\(winLabel))\(frontTag)\(hiddenTag)")
    }
}

func cmdList(_ args: [String]) {
    helpTopic = "list"
    var appFilter: String? = nil
    var titleFilter: String? = nil
    var displayQuery: String? = nil
    var onscreenOnly = false
    var minimizedOnly = false
    var allWindows = false
    var forceRegex = false

    var i = 0
    while i < args.count {
        let a = args[i]
        switch a {
        case "-a", "--app":
            i += 1
            guard i < args.count else { fail("--app requires a value", code: ExitCode.usage) }
            appFilter = args[i]
        case "--title":
            i += 1
            guard i < args.count else { fail("--title requires a value", code: ExitCode.usage) }
            titleFilter = args[i]
        case "--regex":
            forceRegex = true
        case "-d", "--display":
            i += 1
            guard i < args.count else { fail("--display requires a value", code: ExitCode.usage) }
            displayQuery = args[i]
        case "--onscreen":
            onscreenOnly = true
        case "--minimized":
            minimizedOnly = true
        case "--all-windows":
            allWindows = true
        default:
            if a.hasPrefix("-") { fail("unknown option '\(a)'", code: ExitCode.usage) }
            fail("unexpected argument '\(a)'", code: ExitCode.usage)
        }
        i += 1
    }

    var (wins, displays) = collectWindows(includeAll: allWindows)
    if let dq = displayQuery {
        let d = resolveDisplay(dq, in: displays)
        wins = wins.filter { $0.displayUUID == d.uuid }
    }
    if let af = appFilter {
        wins = filterWindowsByApp(af, in: wins, forceRegex: forceRegex)
    }
    if let tf = titleFilter {
        let tm = StringMatcher.compile(tf, forceRegex: forceRegex)
        wins = wins.filter { tm.matches($0.title) }
    }
    if onscreenOnly {
        wins = wins.filter(\.onscreen)
    }
    if minimizedOnly {
        if !axTrusted() {
            fail("Accessibility permission required for --minimized filtering. Grant access in System Settings > Privacy & Security > Accessibility.", code: ExitCode.failed)
        }
        wins = wins.filter { $0.minimized == true }
    }

    if jsonMode {
        emit(.obj([
            ("count", .int(wins.count)),
            ("windows", .arr(wins.map(\.json)))
        ]))
        return
    }

    if wins.isEmpty {
        say("No matching windows.")
        return
    }

    for w in wins {
        let mark = w.onscreen ? (w.isFrontmostApp ? paint("*", "32;1") : "*") : (w.minimized == true ? paint("m", "33") : " ")
        let titlePart = w.title.isEmpty ? "(untitled)" : w.title
        say("\(mark) [\(w.wid)]  D\(w.displayIndex)  \(w.bounds.shortDesc)  \(w.app) — \(titlePart)")
    }
}

func cmdFront(_ args: [String]) {
    helpTopic = "front"
    for a in args {
        if a.hasPrefix("-") { fail("unknown option '\(a)'", code: ExitCode.usage) }
        fail("unexpected argument '\(a)'", code: ExitCode.usage)
    }

    let frontApp = NSWorkspace.shared.frontmostApplication
    let apps = collectRunningApps(includeAll: true)
    let appEntry = frontApp.flatMap { fa in apps.first(where: { $0.pid == fa.processIdentifier }) }
    let (wins, _) = collectWindows(includeAll: false, inspectAXForPIDs: frontApp.map { [$0.processIdentifier] } ?? [])

    var frontWin: WindowEntry? = nil
    if let fa = frontApp {
        if axTrusted(), let axFocused = axFocusedWindowForPID(fa.processIdentifier),
           let axWid = AXBridge.shared.windowID(for: axFocused) {
            frontWin = wins.first(where: { $0.wid == axWid })
        }
        if frontWin == nil {
            frontWin = wins.first(where: { $0.pid == fa.processIdentifier && $0.onscreen })
                ?? wins.first(where: { $0.onscreen })
        }
    } else {
        frontWin = wins.first(where: { $0.onscreen })
    }

    if jsonMode {
        emit(.obj([
            ("app", appEntry?.json ?? .null),
            ("window", frontWin?.json ?? .null)
        ]))
        return
    }

    if let a = appEntry {
        say("App:    [\(a.pid)] \(a.name) (\(a.bundleId ?? "no bundle id"))")
    } else {
        say("App:    (none)")
    }
    if let w = frontWin {
        let titlePart = w.title.isEmpty ? "(untitled)" : w.title
        say("Window: [\(w.wid)] \(w.app) — \(titlePart)  (\(w.bounds.shortDesc), Display \(w.displayIndex))")
    } else {
        say("Window: (none)")
    }
}

// MARK: - Subcommand: Tree (Shared Suite Tree Contract)

final class WinTreeNode {
    let kind: String          // "root", "display", "app", "window", "attr"
    let name: String
    var value: JSON? = nil
    var meta: [(String, JSON)] = []
    var children: [WinTreeNode]? = nil
    var truncated: Bool = false
    var omitted: Int = 0
    var humanLabel: String = ""

    init(kind: String, name: String, humanLabel: String = "") {
        self.kind = kind
        self.name = name
        self.humanLabel = humanLabel.isEmpty ? name : humanLabel
    }

    var anyTruncated: Bool {
        if truncated { return true }
        return children?.contains(where: { $0.anyTruncated }) ?? false
    }

    var json: JSON {
        var fields: [(String, JSON)] = [
            ("kind", .str(kind)),
            ("name", .str(name))
        ]
        if let v = value { fields.append(("value", v)) }
        if !meta.isEmpty { fields.append(("meta", .obj(meta))) }
        if truncated {
            fields.append(("truncated", .bool(true)))
            fields.append(("omitted", .int(omitted)))
        }
        if let ch = children {
            fields.append(("children", .arr(ch.map(\.json))))
        }
        return .obj(fields)
    }
}

final class WinTreeBudget {
    let maxDepth: Int
    let limit: Int
    let maxNodes: Int
    var nodeCount: Int = 1 // includes root
    var hitMaxNodes: Bool = false

    init(maxDepth: Int, limit: Int, maxNodes: Int) {
        self.maxDepth = maxDepth
        self.limit = limit
        self.maxNodes = maxNodes
    }

    func canExpand(atDepth depth: Int) -> Bool {
        maxDepth == 0 || depth < maxDepth
    }

    func takeSlot() -> Bool {
        if maxNodes > 0 && nodeCount >= maxNodes {
            hitMaxNodes = true
            return false
        }
        nodeCount += 1
        return true
    }
}

func cmdTree(_ args: [String]) {
    helpTopic = "tree"
    var appFilter: String? = nil
    var titleFilter: String? = nil
    var displayQuery: String? = nil
    var onscreenOnly = false
    var minimizedOnly = false
    var allApps = false
    var allWindows = false
    var forceRegex = false
    var ascii = false
    var groupMode = "app"
    var explicitDepth: Int? = nil
    var limit = 25
    var maxNodes = 500

    var i = 0
    while i < args.count {
        let a = args[i]
        switch a {
        case "-a", "--app":
            i += 1
            guard i < args.count else { fail("--app requires a value", code: ExitCode.usage) }
            appFilter = args[i]
        case "--title":
            i += 1
            guard i < args.count else { fail("--title requires a value", code: ExitCode.usage) }
            titleFilter = args[i]
        case "-d", "--display":
            i += 1
            guard i < args.count else { fail("--display requires a value", code: ExitCode.usage) }
            displayQuery = args[i]
        case "-L", "--depth":
            i += 1
            guard i < args.count, let n = Int(args[i]), n >= 0 else {
                fail("--depth requires a whole number >= 0", code: ExitCode.usage)
            }
            explicitDepth = n
        case "-n", "--limit":
            i += 1
            guard i < args.count, let n = Int(args[i]), n >= 0 else {
                fail("--limit requires a whole number >= 0", code: ExitCode.usage)
            }
            limit = n
        case "--max-nodes":
            i += 1
            guard i < args.count, let n = Int(args[i]), n >= 0 else {
                fail("--max-nodes requires a whole number >= 0", code: ExitCode.usage)
            }
            maxNodes = n
        case "--group":
            i += 1
            guard i < args.count else { fail("--group requires 'app' or 'display'", code: ExitCode.usage) }
            let g = args[i].lowercased()
            guard g == "app" || g == "display" else {
                fail("invalid --group '\(args[i])' (expected app|display)", code: ExitCode.usage)
            }
            groupMode = g
        case "--onscreen":
            onscreenOnly = true
        case "--minimized":
            minimizedOnly = true
        case "--all-apps":
            allApps = true
        case "--all-windows":
            allWindows = true
        case "--ascii":
            ascii = true
        case "--regex":
            forceRegex = true
        default:
            if a.hasPrefix("-") { fail("unknown option '\(a)'", code: ExitCode.usage) }
            if appFilter == nil {
                appFilter = a
            } else {
                fail("unexpected argument '\(a)'", code: ExitCode.usage)
            }
        }
        i += 1
    }

    let maxDepth = explicitDepth ?? (groupMode == "display" ? 3 : 2)
    var (wins, displays) = collectWindows(includeAll: allWindows)
    var apps = collectRunningApps(includeAll: false)

    if let dq = displayQuery {
        let d = resolveDisplay(dq, in: displays)
        displays = displays.filter { $0.uuid == d.uuid }
        wins = wins.filter { $0.displayUUID == d.uuid }
    }
    if let af = appFilter {
        wins = filterWindowsByApp(af, in: wins, forceRegex: forceRegex)
        if !forceRegex && isCurrentAppKeyword(af) {
            apps = apps.filter(\.frontmost)
        } else {
            let am = StringMatcher.compile(af, forceRegex: forceRegex, stripAppSuffix: true)
            apps = apps.filter { am.matches($0.name) || ($0.bundleId.map { am.matches($0) } ?? false) }
        }
    }
    if let tf = titleFilter {
        let tm = StringMatcher.compile(tf, forceRegex: forceRegex)
        wins = wins.filter { tm.matches($0.title) }
    }
    if onscreenOnly {
        wins = wins.filter(\.onscreen)
    }
    if minimizedOnly {
        if !axTrusted() {
            fail("Accessibility permission required for --minimized filtering. Grant access in System Settings > Privacy & Security > Accessibility.", code: ExitCode.failed)
        }
        wins = wins.filter { $0.minimized == true }
    }

    let appByPid: [Int32: AppEntry] = Dictionary(uniqueKeysWithValues: apps.map { ($0.pid, $0) })
    let budget = WinTreeBudget(maxDepth: maxDepth, limit: limit, maxNodes: maxNodes)

    func makeWindowNode(_ w: WindowEntry, atDepth depth: Int) -> WinTreeNode {
        let titlePart = w.title.isEmpty ? "(untitled)" : w.title
        var tags: [String] = []
        if w.onscreen { tags.append("onscreen") }
        if w.minimized == true { tags.append("minimized") }
        if w.fullscreen == true { tags.append("fullscreen") }
        let tagStr = tags.isEmpty ? "" : "  [\(tags.joined(separator: ", "))]"
        let label = "[\(w.wid)] \(titlePart)  \(paint(w.bounds.shortDesc, "2"))  D\(w.displayIndex)\(tagStr)"
        let node = WinTreeNode(kind: "window", name: "[\(w.wid)] \(titlePart)", humanLabel: label)
        node.meta = [
            ("wid", .int(Int(w.wid))),
            ("pid", .int(Int(w.pid))),
            ("app", .str(w.app)),
            ("title", .str(w.title)),
            ("onscreen", .bool(w.onscreen)),
            ("minimized", w.minimized.map { .bool($0) } ?? .null),
            ("fullscreen", w.fullscreen.map { .bool($0) } ?? .null),
            ("display_index", .int(w.displayIndex)),
            ("display_uuid", .str(w.displayUUID)),
            ("bounds", w.bounds.json)
        ]

        if budget.canExpand(atDepth: depth) {
            let stateStr = tags.isEmpty ? "offscreen" : tags.joined(separator: ", ")
            let attrs: [(String, JSON, String)] = [
                ("bounds", w.bounds.json, "bounds = \(w.bounds.shortDesc)"),
                ("display", .str("D\(w.displayIndex) (\(w.displayUUID))"), "display = D\(w.displayIndex)"),
                ("state", .str(stateStr), "state = \(stateStr)")
            ]
            var kids: [WinTreeNode] = []
            let cap = budget.limit > 0 ? min(budget.limit, attrs.count) : attrs.count
            for (k, v, h) in attrs.prefix(cap) {
                guard budget.takeSlot() else { break }
                let an = WinTreeNode(kind: "attr", name: k, humanLabel: h)
                an.value = v
                kids.append(an)
            }
            node.children = kids
            if kids.count < attrs.count {
                node.truncated = true
                node.omitted = attrs.count - kids.count
            }
        }
        return node
    }

    func makeAppNode(pid: Int32, name: String, appInfo: AppEntry?, appWins: [WindowEntry], atDepth depth: Int) -> WinTreeNode {
        let front = appInfo?.frontmost ?? (appWins.first?.isFrontmostApp ?? false)
        let hidden = appInfo?.hidden ?? false
        let bid = appInfo?.bundleId ?? appWins.first?.bundleId
        var badges: [String] = ["pid \(pid)", "\(appWins.count) win\(appWins.count == 1 ? "" : "s")"]
        if front { badges.append("front") }
        if hidden { badges.append("hidden") }
        let label = "\(front ? paint(name, "32;1") : name)  (\(badges.joined(separator: ", ")))"
        let node = WinTreeNode(kind: "app", name: name, humanLabel: label)
        node.meta = [
            ("pid", .int(Int(pid))),
            ("bundle_id", bid.map { .str($0) } ?? .null),
            ("frontmost", .bool(front)),
            ("hidden", .bool(hidden)),
            ("window_count", .int(appWins.count))
        ]
        if budget.canExpand(atDepth: depth) && !appWins.isEmpty {
            var kids: [WinTreeNode] = []
            let cap = budget.limit > 0 ? min(budget.limit, appWins.count) : appWins.count
            for w in appWins.prefix(cap) {
                guard budget.takeSlot() else { break }
                kids.append(makeWindowNode(w, atDepth: depth + 1))
            }
            node.children = kids
            if kids.count < appWins.count {
                node.truncated = true
                node.omitted = appWins.count - kids.count
            }
        }
        return node
    }

    func groupWindowsByApp(_ subset: [WindowEntry], includeEmptyApps: Bool) -> [(Int32, String, AppEntry?, [WindowEntry])] {
        var winsByPid: [Int32: [WindowEntry]] = [:]
        for w in subset { winsByPid[w.pid, default: []].append(w) }

        var pids = Set(winsByPid.keys)
        if includeEmptyApps {
            for a in apps { pids.insert(a.pid) }
        }
        var groups: [(Int32, String, AppEntry?, [WindowEntry])] = pids.map { pid in
            let info = appByPid[pid]
            let wList = winsByPid[pid] ?? []
            let name = info?.name ?? wList.first?.app ?? "pid:\(pid)"
            return (pid, name, info, wList)
        }
        groups.sort { a, b in
            let af = a.2?.frontmost ?? false
            let bf = b.2?.frontmost ?? false
            if af != bf { return af }
            return a.1.localizedCaseInsensitiveCompare(b.1) == .orderedAscending
        }
        return groups
    }

    let appGroupsAll = groupWindowsByApp(wins, includeEmptyApps: allApps)
    let root = WinTreeNode(
        kind: "root",
        name: "windows",
        humanLabel: "windows  [\(appGroupsAll.count) app\(appGroupsAll.count == 1 ? "" : "s"), \(wins.count) window\(wins.count == 1 ? "" : "s")]"
    )
    root.meta = [
        ("app_count", .int(appGroupsAll.count)),
        ("window_count", .int(wins.count)),
        ("display_count", .int(displays.count)),
        ("group", .str(groupMode))
    ]

    if budget.canExpand(atDepth: 0) {
        if groupMode == "display" {
            var dispKids: [WinTreeNode] = []
            let dCap = budget.limit > 0 ? min(budget.limit, displays.count) : displays.count
            for d in displays.prefix(dCap) {
                guard budget.takeSlot() else { break }
                let dWins = wins.filter { $0.displayUUID == d.uuid }
                let mainTag = d.isMain ? ", main" : ""
                let dLabel = "D\(d.index) \(d.name)  (\(Int(round(d.frame.width)))x\(Int(round(d.frame.height)))\(mainTag), \(dWins.count) win\(dWins.count == 1 ? "" : "s"))"
                let dNode = WinTreeNode(kind: "display", name: "D\(d.index) \(d.name)", humanLabel: dLabel)
                dNode.meta = [
                    ("index", .int(d.index)),
                    ("uuid", .str(d.uuid)),
                    ("main", .bool(d.isMain)),
                    ("window_count", .int(dWins.count))
                ]
                if budget.canExpand(atDepth: 1) {
                    let subApps = groupWindowsByApp(dWins, includeEmptyApps: false)
                    var appKids: [WinTreeNode] = []
                    let aCap = budget.limit > 0 ? min(budget.limit, subApps.count) : subApps.count
                    for (pid, name, info, wList) in subApps.prefix(aCap) {
                        guard budget.takeSlot() else { break }
                        appKids.append(makeAppNode(pid: pid, name: name, appInfo: info, appWins: wList, atDepth: 2))
                    }
                    dNode.children = appKids
                    if appKids.count < subApps.count {
                        dNode.truncated = true
                        dNode.omitted = subApps.count - appKids.count
                    }
                }
                dispKids.append(dNode)
            }
            root.children = dispKids
            if dispKids.count < displays.count {
                root.truncated = true
                root.omitted = displays.count - dispKids.count
            }
        } else {
            var appKids: [WinTreeNode] = []
            let aCap = budget.limit > 0 ? min(budget.limit, appGroupsAll.count) : appGroupsAll.count
            for (pid, name, info, wList) in appGroupsAll.prefix(aCap) {
                guard budget.takeSlot() else { break }
                appKids.append(makeAppNode(pid: pid, name: name, appInfo: info, appWins: wList, atDepth: 1))
            }
            root.children = appKids
            if appKids.count < appGroupsAll.count {
                root.truncated = true
                root.omitted = appGroupsAll.count - appKids.count
            }
        }
    }

    if jsonMode {
        emit(.obj([
            ("success", .bool(true)),
            ("tool", .str(TOOL_NAME)),
            ("depth", .int(maxDepth)),
            ("limit", .int(limit)),
            ("max_nodes", .int(maxNodes)),
            ("group", .str(groupMode)),
            ("node_count", .int(budget.nodeCount)),
            ("truncated", .bool(root.anyTruncated || budget.hitMaxNodes)),
            ("root", root.json)
        ]))
        return
    }

    if quietMode {
        func walkQuiet(_ node: WinTreeNode, prefix: [String]) {
            let kids = node.children ?? []
            if node.kind == "root" {
                for c in kids { walkQuiet(c, prefix: []) }
                return
            }
            let next = prefix + [node.name]
            if node.kind == "window" || kids.isEmpty {
                print(next.joined(separator: "/"))
            } else {
                for c in kids { walkQuiet(c, prefix: next) }
            }
        }
        walkQuiet(root, prefix: [])
        return
    }

    let branch = ascii ? "|-- " : "├── "
    let lastBranch = ascii ? "`-- " : "└── "
    let pipe = ascii ? "|   " : "│   "
    let space = "    "
    let ellipsis = ascii ? "..." : "…"

    say(root.humanLabel)
    func walkHuman(_ node: WinTreeNode, prefix: String) {
        let kids = node.children ?? []
        let hasMore = node.truncated && node.omitted > 0
        let total = kids.count + (hasMore ? 1 : 0)
        for (idx, child) in kids.enumerated() {
            let isLast = (idx == total - 1)
            say("\(prefix)\(isLast ? lastBranch : branch)\(child.humanLabel)")
            if !(child.children ?? []).isEmpty || (child.truncated && child.omitted > 0) {
                walkHuman(child, prefix: prefix + (isLast ? space : pipe))
            }
        }
        if hasMore {
            say("\(prefix)\(lastBranch)\(ellipsis) (+\(node.omitted) more)")
        }
    }
    walkHuman(root, prefix: "")
}

// MARK: - Subcommands: Raise & Focus

func cmdRaise(_ args: [String]) {
    helpTopic = "raise"
    var appFilter: String? = nil
    var titleFilter: String? = nil
    var selectAll = false
    var forceRegex = false
    var unminimize = true
    var timeout = 3.0
    var dryRun = false
    var targetQuery: String? = nil

    var i = 0
    while i < args.count {
        let a = args[i]
        switch a {
        case "-a", "--app":
            i += 1
            guard i < args.count else { fail("--app requires a value", code: ExitCode.usage) }
            appFilter = args[i]
        case "--title":
            i += 1
            guard i < args.count else { fail("--title requires a value", code: ExitCode.usage) }
            titleFilter = args[i]
        case "--all":
            selectAll = true
        case "--regex":
            forceRegex = true
        case "--no-unminimize":
            unminimize = false
        case "-t", "--timeout":
            i += 1
            guard i < args.count, let t = Double(args[i]), t > 0 else {
                fail("--timeout requires a positive number of seconds", code: ExitCode.usage)
            }
            timeout = t
        case "-n", "--dry-run":
            dryRun = true
        default:
            if a.hasPrefix("-") { fail("unknown option '\(a)'", code: ExitCode.usage) }
            if targetQuery == nil { targetQuery = a }
            else { fail("unexpected argument '\(a)'", code: ExitCode.usage) }
        }
        i += 1
    }

    guard targetQuery != nil || appFilter != nil || selectAll else {
        fail("raise requires an application name, bundle ID, PID, window ID, '*', --app, or --all", code: ExitCode.usage)
    }

    let t0 = DispatchTime.now().uptimeNanoseconds
    let isBatch = selectAll || appFilter != nil || forceRegex || isBatchQuery(targetQuery, forceRegex: forceRegex)
    if isBatch {
        let (wins, _) = resolveWindowsBatch(query: targetQuery, appFilter: appFilter, titleFilter: titleFilter, forceRegex: forceRegex)
        let apps = wins.isEmpty ? resolveAppsBatch(query: targetQuery, appFilter: appFilter, forceRegex: forceRegex) : []
        if wins.isEmpty && apps.isEmpty {
            fail("no windows or applications matched selector", code: ExitCode.failed)
        }
        if dryRun {
            let ms = msSince(t0)
            if jsonMode {
                emit(.obj([
                    ("success", .bool(true)),
                    ("batch", .bool(true)),
                    ("changed", .bool(true)),
                    ("dry_run", .bool(true)),
                    ("matched", .int(wins.isEmpty ? apps.count : wins.count)),
                    ("windows", .arr(wins.map(\.json))),
                    ("ms", .int(ms))
                ]))
            } else {
                say("[dry-run] Would raise \(wins.isEmpty ? "\(apps.count) app(s)" : "\(wins.count) window(s)")")
            }
            return
        }
        var raisedCount = 0
        var lastApp: NSRunningApplication? = nil
        if !wins.isEmpty {
            for w in wins {
                if let app = NSRunningApplication(processIdentifier: w.pid) {
                    if app.isHidden { _ = app.unhide() }
                    _ = activateApp(app)
                    lastApp = app
                }
                if axTrusted(), let axWin = findAXWindow(pid: w.pid, wid: w.wid, title: w.title) {
                    if unminimize, axBool(axWin, kAXMinimizedAttribute) == true {
                        _ = AXUIElementSetAttributeValue(axWin, kAXMinimizedAttribute as CFString, kCFBooleanFalse)
                    }
                    _ = AXUIElementSetAttributeValue(axWin, kAXMainAttribute as CFString, kCFBooleanTrue)
                    _ = AXUIElementPerformAction(axWin, kAXRaiseAction as CFString)
                }
                raisedCount += 1
            }
        } else {
            for app in apps {
                if app.isHidden { _ = app.unhide() }
                _ = activateApp(app)
                lastApp = app
                raisedCount += 1
            }
        }
        if let app = lastApp {
            let deadline = Date().addingTimeInterval(timeout)
            while NSWorkspace.shared.frontmostApplication?.processIdentifier != app.processIdentifier && Date() < deadline {
                usleep(30_000)
            }
        }
        let ms = msSince(t0)
        if jsonMode {
            emit(.obj([
                ("success", .bool(true)),
                ("batch", .bool(true)),
                ("changed", .bool(raisedCount > 0)),
                ("dry_run", .bool(false)),
                ("matched", .int(raisedCount)),
                ("raised_count", .int(raisedCount)),
                ("windows", .arr(wins.map(\.json))),
                ("ms", .int(ms))
            ]))
        } else {
            say("Raised \(raisedCount) target(s) (\(ms)ms)")
        }
        return
    }

    let query = targetQuery!

    // Decide whether target is a specific wid or an application
    var targetWin: WindowEntry? = nil
    let targetApp: NSRunningApplication
    if let wid = UInt32(query) {
        let (allWins, _) = collectWindows(includeAll: true)
        if let w = allWins.first(where: { $0.wid == wid }) {
            targetWin = w
            guard let app = NSRunningApplication(processIdentifier: w.pid) else {
                fail("owning application (pid \(w.pid)) for window \(wid) is no longer running", code: ExitCode.failed)
            }
            targetApp = app
        } else {
            targetApp = resolveRunningApp(query)
        }
    } else {
        targetApp = resolveRunningApp(query)
        let (wins, _) = collectWindows(includeAll: false, inspectAXForPIDs: [targetApp.processIdentifier])
        var appWins = wins.filter { $0.pid == targetApp.processIdentifier }
        if let tf = titleFilter, !tf.isEmpty {
            let tm = StringMatcher.compile(tf, forceRegex: forceRegex)
            appWins = appWins.filter { tm.matches($0.title) }
            if appWins.isEmpty {
                fail("no window for '\(targetApp.localizedName ?? query)' matching title '\(tf)'", code: ExitCode.failed)
            }
        }
        targetWin = appWins.first(where: { $0.onscreen && $0.minimized != true }) ?? appWins.first
    }

    let appName = targetApp.localizedName ?? query
    let wasFront = targetApp.isActive
    let wasHidden = targetApp.isHidden
    let wasTopWid = topOnscreenWindowID()
    let winAlreadyFront = targetWin.map { $0.wid == wasTopWid && $0.minimized != true } ?? true
    let alreadyRaised = wasFront && !wasHidden && winAlreadyFront

    if alreadyRaised {
        let ms = msSince(t0)
        if jsonMode {
            emit(.obj([
                ("success", .bool(true)),
                ("changed", .bool(false)),
                ("dry_run", .bool(dryRun)),
                ("app", .str(appName)),
                ("pid", .int(Int(targetApp.processIdentifier))),
                ("bundle_id", targetApp.bundleIdentifier.map { .str($0) } ?? .null),
                ("window", targetWin?.json ?? .null),
                ("ms", .int(ms))
            ]))
        } else {
            let desc = targetWin.map { " (\($0.label))" } ?? ""
            say("\(appName)\(desc) is already frontmost")
        }
        return
    }

    if dryRun {
        let ms = msSince(t0)
        if jsonMode {
            emit(.obj([
                ("success", .bool(true)),
                ("changed", .bool(true)),
                ("dry_run", .bool(true)),
                ("app", .str(appName)),
                ("pid", .int(Int(targetApp.processIdentifier))),
                ("bundle_id", targetApp.bundleIdentifier.map { .str($0) } ?? .null),
                ("window", targetWin?.json ?? .null),
                ("ms", .int(ms))
            ]))
        } else {
            let desc = targetWin.map { " (\($0.label))" } ?? ""
            say("[dry-run] Would raise \(appName)\(desc)")
        }
        return
    }

    if targetApp.isHidden {
        _ = targetApp.unhide()
    }
    _ = activateApp(targetApp)

    var raisedViaAX = false
    if let w = targetWin, axTrusted(), let axWin = findAXWindow(pid: w.pid, wid: w.wid, title: w.title) {
        if unminimize, axBool(axWin, kAXMinimizedAttribute) == true {
            _ = AXUIElementSetAttributeValue(axWin, kAXMinimizedAttribute as CFString, kCFBooleanFalse)
        }
        _ = AXUIElementSetAttributeValue(axWin, kAXMainAttribute as CFString, kCFBooleanTrue)
        let rErr = AXUIElementPerformAction(axWin, kAXRaiseAction as CFString)
        vlog("AXRaise wid=\(w.wid) returned \(rErr.rawValue)")
        raisedViaAX = (rErr == .success)
    } else if targetWin != nil && !axTrusted() {
        vlog("Accessibility not trusted; activated app via NSRunningApplication without AXRaise")
    }

    // Read-back: confirm app is active and not hidden
    let deadline = Date().addingTimeInterval(timeout)
    var confirmed = false
    while true {
        let frontPID = NSWorkspace.shared.frontmostApplication?.processIdentifier
        let hiddenNow = targetApp.isHidden
        if frontPID == targetApp.processIdentifier && !hiddenNow {
            if let w = targetWin, unminimize, axTrusted(),
               let axWin = findAXWindow(pid: w.pid, wid: w.wid, title: w.title),
               axBool(axWin, kAXMinimizedAttribute) == true {
                // still unminimizing
            } else {
                confirmed = true
                break
            }
        }
        if Date() >= deadline { break }
        usleep(30_000)
    }

    let ms = msSince(t0)
    if !confirmed {
        fail("application '\(appName)' did not confirm frontmost within \(String(format: "%.1f", timeout))s",
             code: ExitCode.unconfirmed,
             extra: [
                ("frontmost_app", NSWorkspace.shared.frontmostApplication?.localizedName.map { .str($0) } ?? .null),
                ("ms", .int(ms))
             ])
    }

    if jsonMode {
        emit(.obj([
            ("success", .bool(true)),
            ("changed", .bool(true)),
            ("dry_run", .bool(false)),
            ("app", .str(appName)),
            ("pid", .int(Int(targetApp.processIdentifier))),
            ("bundle_id", targetApp.bundleIdentifier.map { .str($0) } ?? .null),
            ("ax_raised", .bool(raisedViaAX)),
            ("window", targetWin?.json ?? .null),
            ("ms", .int(ms))
        ]))
    } else {
        let desc = targetWin.map { " (\($0.label))" } ?? ""
        say("Raised \(appName)\(desc) (\(ms)ms)")
    }
}

func cmdFocus(_ args: [String]) {
    helpTopic = "focus"
    var titleFilter: String? = nil
    var forceRegex = false
    var timeout = 3.0
    var dryRun = false
    var targetQuery: String? = nil

    var i = 0
    while i < args.count {
        let a = args[i]
        switch a {
        case "--title":
            i += 1
            guard i < args.count else { fail("--title requires a value", code: ExitCode.usage) }
            titleFilter = args[i]
        case "--regex":
            forceRegex = true
        case "-t", "--timeout":
            i += 1
            guard i < args.count, let t = Double(args[i]), t > 0 else {
                fail("--timeout requires a positive number of seconds", code: ExitCode.usage)
            }
            timeout = t
        case "-n", "--dry-run":
            dryRun = true
        default:
            if a.hasPrefix("-") { fail("unknown option '\(a)'", code: ExitCode.usage) }
            if targetQuery == nil { targetQuery = a }
            else { fail("unexpected argument '\(a)'", code: ExitCode.usage) }
        }
        i += 1
    }

    guard let query = targetQuery else {
        fail("focus requires a window ID, 'front', or application name", code: ExitCode.usage)
    }

    let t0 = DispatchTime.now().uptimeNanoseconds
    let (win, _) = resolveWindow(query, titleFilter: titleFilter, forceRegex: forceRegex)
    guard let app = NSRunningApplication(processIdentifier: win.pid) else {
        fail("owning application (pid \(win.pid)) is no longer running", code: ExitCode.failed)
    }

    let wasTop = topOnscreenWindowID() == win.wid && app.isActive && !app.isHidden && win.minimized != true
    if wasTop {
        let ms = msSince(t0)
        if jsonMode {
            emit(.obj([
                ("success", .bool(true)),
                ("changed", .bool(false)),
                ("dry_run", .bool(dryRun)),
                ("window", win.json),
                ("ms", .int(ms))
            ]))
        } else {
            say("\(win.label) is already focused")
        }
        return
    }

    if dryRun {
        let ms = msSince(t0)
        if jsonMode {
            emit(.obj([
                ("success", .bool(true)),
                ("changed", .bool(true)),
                ("dry_run", .bool(true)),
                ("window", win.json),
                ("ms", .int(ms))
            ]))
        } else {
            say("[dry-run] Would focus \(win.label)")
        }
        return
    }

    requireAX("focus a specific window")
    if app.isHidden { _ = app.unhide() }
    guard let axWin = findAXWindow(pid: win.pid, wid: win.wid, title: win.title) else {
        fail("could not obtain Accessibility handle for \(win.label) (it may be on an inactive Space)", code: ExitCode.failed)
    }

    if axBool(axWin, kAXMinimizedAttribute) == true {
        _ = AXUIElementSetAttributeValue(axWin, kAXMinimizedAttribute as CFString, kCFBooleanFalse)
    }
    _ = activateApp(app)
    _ = AXUIElementSetAttributeValue(axWin, kAXMainAttribute as CFString, kCFBooleanTrue)
    _ = AXUIElementSetAttributeValue(axWin, kAXFocusedAttribute as CFString, kCFBooleanTrue)
    _ = AXUIElementPerformAction(axWin, kAXRaiseAction as CFString)

    let deadline = Date().addingTimeInterval(timeout)
    var confirmed = false
    while true {
        let frontPID = NSWorkspace.shared.frontmostApplication?.processIdentifier
        if frontPID == win.pid && !app.isHidden {
            let axFoc = axFocusedWindowForPID(win.pid).flatMap { AXBridge.shared.windowID(for: $0) }
            let cgTop = topOnscreenWindowID(forPID: win.pid)
            if axFoc == win.wid || cgTop == win.wid {
                confirmed = true
                break
            }
        }
        if Date() >= deadline { break }
        usleep(30_000)
    }

    let ms = msSince(t0)
    if !confirmed {
        fail("window \(win.label) did not confirm focus within \(String(format: "%.1f", timeout))s",
             code: ExitCode.unconfirmed,
             extra: [("ms", .int(ms))])
    }

    if jsonMode {
        emit(.obj([
            ("success", .bool(true)),
            ("changed", .bool(true)),
            ("dry_run", .bool(false)),
            ("window", win.json),
            ("ms", .int(ms))
        ]))
    } else {
        say("Focused \(win.label) (\(ms)ms)")
    }
}

// MARK: - Subcommands: Minimize / Unminimize / Close

func cmdMinimize(_ args: [String], unminimize: Bool) {
    helpTopic = unminimize ? "unminimize" : "minimize"
    var appFilter: String? = nil
    var titleFilter: String? = nil
    var selectAll = false
    var forceRegex = false
    var raiseAfter = false
    var timeout = 3.0
    var dryRun = false
    var targetQuery: String? = nil

    var i = 0
    while i < args.count {
        let a = args[i]
        switch a {
        case "-a", "--app":
            i += 1
            guard i < args.count else { fail("--app requires a value", code: ExitCode.usage) }
            appFilter = args[i]
        case "--title":
            i += 1
            guard i < args.count else { fail("--title requires a value", code: ExitCode.usage) }
            titleFilter = args[i]
        case "--all":
            selectAll = true
        case "--regex":
            forceRegex = true
        case "--raise":
            if !unminimize { fail("--raise is only valid with unminimize", code: ExitCode.usage) }
            raiseAfter = true
        case "-t", "--timeout":
            i += 1
            guard i < args.count, let t = Double(args[i]), t > 0 else {
                fail("--timeout requires a positive number of seconds", code: ExitCode.usage)
            }
            timeout = t
        case "-n", "--dry-run":
            dryRun = true
        default:
            if a.hasPrefix("-") { fail("unknown option '\(a)'", code: ExitCode.usage) }
            if targetQuery == nil { targetQuery = a }
            else { fail("unexpected argument '\(a)'", code: ExitCode.usage) }
        }
        i += 1
    }

    let verb = unminimize ? "unminimize" : "minimize"
    guard targetQuery != nil || appFilter != nil || selectAll else {
        fail("\(verb) requires a window ID, 'front', application name, '*', --app, or --all", code: ExitCode.usage)
    }

    let t0 = DispatchTime.now().uptimeNanoseconds
    let wantMinimized = !unminimize
    let isBatch = selectAll || appFilter != nil || forceRegex || isBatchQuery(targetQuery, forceRegex: forceRegex)

    if isBatch {
        let (matched, _) = resolveWindowsBatch(query: targetQuery, appFilter: appFilter, titleFilter: titleFilter, forceRegex: forceRegex)
        guard !matched.isEmpty else {
            fail("no windows matched selector", code: ExitCode.failed)
        }
        var eligible: [WindowEntry] = []
        var unchanged: [WindowEntry] = []
        var skipped: [(WindowEntry, String)] = []
        for w in matched {
            if !unminimize && w.fullscreen == true {
                skipped.append((w, "fullscreen"))
            } else if let m = w.minimized, m == wantMinimized {
                unchanged.append(w)
            } else {
                eligible.append(w)
            }
        }
        if eligible.isEmpty && unchanged.isEmpty {
            fail("all \(skipped.count) matched window(s) were ineligible to \(verb)", code: ExitCode.refused)
        }
        func skipJSON() -> JSON {
            .arr(skipped.map { (w, r) in .obj([("wid", .int(Int(w.wid))), ("app", .str(w.app)), ("reason", .str(r))]) })
        }
        if dryRun || eligible.isEmpty {
            let ms = msSince(t0)
            if jsonMode {
                emit(.obj([
                    ("success", .bool(true)),
                    ("batch", .bool(true)),
                    ("changed", .bool(!eligible.isEmpty)),
                    ("dry_run", .bool(dryRun)),
                    ("minimized", .bool(wantMinimized)),
                    ("matched", .int(matched.count)),
                    ("changed_count", .int(eligible.count)),
                    ("unchanged_count", .int(unchanged.count)),
                    ("skipped_count", .int(skipped.count)),
                    ("windows", .arr(eligible.map(\.json))),
                    ("skipped", skipJSON()),
                    ("ms", .int(ms))
                ]))
            } else if dryRun {
                say("[dry-run] Matched \(matched.count) window(s): would \(verb) \(eligible.count), unchanged \(unchanged.count), skipped \(skipped.count)")
            } else {
                say("All \(unchanged.count) matched window(s) are already \(wantMinimized ? "minimized" : "unminimized")")
            }
            return
        }
        requireAX("\(verb) windows")
        var changedWins: [WindowEntry] = []
        var unconfirmedWins: [WindowEntry] = []
        for w in eligible {
            guard let axWin = findAXWindow(pid: w.pid, wid: w.wid, title: w.title) else {
                skipped.append((w, "no_ax_handle"))
                continue
            }
            if !unminimize && axBool(axWin, "AXFullScreen") == true {
                skipped.append((w, "fullscreen"))
                continue
            }
            if let cur = axBool(axWin, kAXMinimizedAttribute), cur == wantMinimized {
                unchanged.append(w)
                continue
            }
            let err = AXUIElementSetAttributeValue(axWin, kAXMinimizedAttribute as CFString, wantMinimized ? kCFBooleanTrue : kCFBooleanFalse)
            if err != .success && wantMinimized, let btn = axMinimizeButton(axWin) {
                _ = AXUIElementPerformAction(btn, kAXPressAction as CFString)
            }
            let deadline = Date().addingTimeInterval(timeout)
            var ok = false
            while true {
                if axBool(axWin, kAXMinimizedAttribute) == wantMinimized { ok = true; break }
                if Date() >= deadline { break }
                usleep(35_000)
            }
            if ok {
                if unminimize && raiseAfter {
                    if let app = NSRunningApplication(processIdentifier: w.pid) {
                        if app.isHidden { _ = app.unhide() }
                        _ = activateApp(app)
                    }
                    _ = AXUIElementSetAttributeValue(axWin, kAXMainAttribute as CFString, kCFBooleanTrue)
                    _ = AXUIElementPerformAction(axWin, kAXRaiseAction as CFString)
                }
                changedWins.append(w)
            } else {
                unconfirmedWins.append(w)
            }
        }
        let ms = msSince(t0)
        if !unconfirmedWins.isEmpty {
            fail("\(unconfirmedWins.count) window(s) did not confirm \(wantMinimized ? "minimized" : "unminimized") within \(String(format: "%.1f", timeout))s",
                 code: ExitCode.unconfirmed,
                 extra: [("batch", .bool(true)), ("unconfirmed", .arr(unconfirmedWins.map(\.json))), ("ms", .int(ms))])
        }
        if jsonMode {
            emit(.obj([
                ("success", .bool(true)),
                ("batch", .bool(true)),
                ("changed", .bool(!changedWins.isEmpty)),
                ("dry_run", .bool(false)),
                ("minimized", .bool(wantMinimized)),
                ("matched", .int(matched.count)),
                ("changed_count", .int(changedWins.count)),
                ("unchanged_count", .int(unchanged.count)),
                ("skipped_count", .int(skipped.count)),
                ("windows", .arr(changedWins.map(\.json))),
                ("skipped", skipJSON()),
                ("ms", .int(ms))
            ]))
        } else {
            say("\(unminimize ? "Unminimized" : "Minimized") \(changedWins.count) window(s) (unchanged: \(unchanged.count), skipped: \(skipped.count), \(ms)ms)")
        }
        return
    }

    let query = targetQuery!
    let (win, _) = resolveWindow(query, titleFilter: titleFilter, forceRegex: forceRegex, preferMinimized: unminimize)

    if !unminimize && win.fullscreen == true {
        fail("cannot minimize fullscreen window \(win.label)", code: ExitCode.refused)
    }
    if let curMin = win.minimized, curMin == wantMinimized {
        let ms = msSince(t0)
        if jsonMode {
            emit(.obj([
                ("success", .bool(true)),
                ("changed", .bool(false)),
                ("dry_run", .bool(dryRun)),
                ("minimized", .bool(curMin)),
                ("window", win.json),
                ("ms", .int(ms))
            ]))
        } else {
            say("\(win.label) is already \(wantMinimized ? "minimized" : "unminimized")")
        }
        return
    }

    if dryRun {
        let ms = msSince(t0)
        if jsonMode {
            emit(.obj([
                ("success", .bool(true)),
                ("changed", .bool(true)),
                ("dry_run", .bool(true)),
                ("minimized", .bool(wantMinimized)),
                ("window", win.json),
                ("ms", .int(ms))
            ]))
        } else {
            say("[dry-run] Would \(verb) \(win.label)")
        }
        return
    }

    requireAX("\(verb) windows")
    guard let axWin = findAXWindow(pid: win.pid, wid: win.wid, title: win.title) else {
        fail("could not obtain Accessibility handle for \(win.label)", code: ExitCode.failed)
    }
    if !unminimize && axBool(axWin, "AXFullScreen") == true {
        fail("cannot minimize fullscreen window \(win.label)", code: ExitCode.refused)
    }
    if let cur = axBool(axWin, kAXMinimizedAttribute), cur == wantMinimized {
        let ms = msSince(t0)
        if jsonMode {
            emit(.obj([
                ("success", .bool(true)),
                ("changed", .bool(false)),
                ("dry_run", .bool(false)),
                ("minimized", .bool(cur)),
                ("window", win.json),
                ("ms", .int(ms))
            ]))
        } else {
            say("\(win.label) is already \(wantMinimized ? "minimized" : "unminimized")")
        }
        return
    }

    let err = AXUIElementSetAttributeValue(axWin, kAXMinimizedAttribute as CFString, wantMinimized ? kCFBooleanTrue : kCFBooleanFalse)
    vlog("AX set kAXMinimizedAttribute=\(wantMinimized) returned \(err.rawValue)")
    if err != .success && wantMinimized {
        if let btn = axMinimizeButton(axWin) {
            let pErr = AXUIElementPerformAction(btn, kAXPressAction as CFString)
            vlog("fallback AXPress minimize button returned \(pErr.rawValue)")
        }
    }

    let deadline = Date().addingTimeInterval(timeout)
    var confirmed = false
    var readBack: Bool? = nil
    while true {
        readBack = axBool(axWin, kAXMinimizedAttribute)
        if readBack == wantMinimized {
            confirmed = true
            break
        }
        if Date() >= deadline { break }
        usleep(40_000)
    }

    if confirmed && unminimize && raiseAfter {
        if let app = NSRunningApplication(processIdentifier: win.pid) {
            if app.isHidden { _ = app.unhide() }
            _ = activateApp(app)
        }
        _ = AXUIElementSetAttributeValue(axWin, kAXMainAttribute as CFString, kCFBooleanTrue)
        _ = AXUIElementPerformAction(axWin, kAXRaiseAction as CFString)
    }

    let ms = msSince(t0)
    if !confirmed {
        fail("window \(win.label) did not confirm \(wantMinimized ? "minimized" : "unminimized") within \(String(format: "%.1f", timeout))s",
             code: ExitCode.unconfirmed,
             extra: [
                ("minimized", readBack.map { .bool($0) } ?? .null),
                ("ms", .int(ms))
             ])
    }

    if jsonMode {
        emit(.obj([
            ("success", .bool(true)),
            ("changed", .bool(true)),
            ("dry_run", .bool(false)),
            ("minimized", .bool(wantMinimized)),
            ("window", win.json),
            ("ms", .int(ms))
        ]))
    } else {
        say("\(unminimize ? "Unminimized" : "Minimized") \(win.label) (\(ms)ms)")
    }
}

func cmdClose(_ args: [String]) {
    helpTopic = "close"
    var appFilter: String? = nil
    var titleFilter: String? = nil
    var closeAll = false
    var forceRegex = false
    var force = false
    var timeout = 3.0
    var dryRun = false
    var targetQuery: String? = nil

    var i = 0
    while i < args.count {
        let a = args[i]
        switch a {
        case "-a", "--app":
            i += 1
            guard i < args.count else { fail("--app requires a value", code: ExitCode.usage) }
            appFilter = args[i]
        case "--title":
            i += 1
            guard i < args.count else { fail("--title requires a value", code: ExitCode.usage) }
            titleFilter = args[i]
        case "--all":
            closeAll = true
        case "--regex":
            forceRegex = true
        case "--force", "-f":
            force = true
        case "-t", "--timeout":
            i += 1
            guard i < args.count, let t = Double(args[i]), t > 0 else {
                fail("--timeout requires a positive number of seconds", code: ExitCode.usage)
            }
            timeout = t
        case "-n", "--dry-run":
            dryRun = true
        default:
            if a.hasPrefix("-") { fail("unknown option '\(a)'", code: ExitCode.usage) }
            if targetQuery == nil { targetQuery = a }
            else { fail("unexpected argument '\(a)'", code: ExitCode.usage) }
        }
        i += 1
    }

    guard targetQuery != nil || appFilter != nil || closeAll else {
        fail("close requires a window ID, 'front', application name, '*', --app, or --all", code: ExitCode.usage)
    }

    let isBatch = closeAll || appFilter != nil || forceRegex || isBatchQuery(targetQuery, forceRegex: forceRegex)
    if isBatch && !force {
        fail("refusing to close multiple/wildcard windows without --force", code: ExitCode.refused)
    }

    let t0 = DispatchTime.now().uptimeNanoseconds

    var targets: [WindowEntry] = []
    if isBatch {
        let (matched, _) = resolveWindowsBatch(query: targetQuery, appFilter: appFilter, titleFilter: titleFilter, forceRegex: forceRegex)
        if matched.isEmpty {
            fail("no open windows matched selector", code: ExitCode.failed)
        }
        targets = matched
    } else {
        let (win, _) = resolveWindow(targetQuery!, titleFilter: titleFilter, forceRegex: forceRegex)
        targets = [win]
    }

    if dryRun {
        let ms = msSince(t0)
        if jsonMode {
            emit(.obj([
                ("success", .bool(true)),
                ("changed", .bool(true)),
                ("dry_run", .bool(true)),
                ("closed_count", .int(targets.count)),
                ("windows", .arr(targets.map(\.json))),
                ("ms", .int(ms))
            ]))
        } else {
            for w in targets { say("[dry-run] Would close \(w.label)") }
        }
        return
    }

    requireAX("close windows")

    var axTargets: [(WindowEntry, AXUIElement)] = []
    for w in targets {
        guard let axWin = findAXWindow(pid: w.pid, wid: w.wid, title: w.title) else {
            fail("could not obtain Accessibility handle for \(w.label)", code: ExitCode.failed)
        }
        guard let btn = axCloseButton(axWin) else {
            fail("window \(w.label) has no close button", code: ExitCode.refused)
        }
        if axBool(btn, kAXEnabledAttribute) == false {
            fail("close button is disabled on window \(w.label)", code: ExitCode.refused)
        }
        axTargets.append((w, btn))
    }

    for (w, btn) in axTargets {
        let err = AXUIElementPerformAction(btn, kAXPressAction as CFString)
        vlog("AXPress close button for wid=\(w.wid) returned \(err.rawValue)")
    }

    // Read-back: wait until all targeted wids disappear from CGWindowList
    let deadline = Date().addingTimeInterval(timeout)
    var remaining: [WindowEntry] = targets
    while true {
        remaining = targets.filter { currentWindowInfo(wid: $0.wid).exists }
        if remaining.isEmpty { break }
        if Date() >= deadline { break }
        usleep(40_000)
    }

    let ms = msSince(t0)
    if !remaining.isEmpty {
        let labels = remaining.map(\.label).joined(separator: ", ")
        fail("window(s) did not close within \(String(format: "%.1f", timeout))s (an unsaved-changes prompt may be open): \(labels)",
             code: ExitCode.unconfirmed,
             extra: [
                ("remaining", .arr(remaining.map(\.json))),
                ("ms", .int(ms))
             ])
    }

    if jsonMode {
        emit(.obj([
            ("success", .bool(true)),
            ("changed", .bool(true)),
            ("dry_run", .bool(false)),
            ("closed_count", .int(targets.count)),
            ("windows", .arr(targets.map(\.json))),
            ("ms", .int(ms))
        ]))
    } else {
        if targets.count == 1 {
            say("Closed \(targets[0].label) (\(ms)ms)")
        } else {
            say("Closed \(targets.count) windows (\(ms)ms)")
        }
    }
}

// MARK: - Subcommands: Hide / Unhide / Quit

func cmdHide(_ args: [String], unhide: Bool) {
    helpTopic = unhide ? "unhide" : "hide"
    var appFilter: String? = nil
    var selectAll = false
    var forceRegex = false
    var raiseAfter = false
    var timeout = 3.0
    var dryRun = false
    var targetQuery: String? = nil

    var i = 0
    while i < args.count {
        let a = args[i]
        switch a {
        case "-a", "--app":
            i += 1
            guard i < args.count else { fail("--app requires a value", code: ExitCode.usage) }
            appFilter = args[i]
        case "--all":
            selectAll = true
        case "--regex":
            forceRegex = true
        case "--raise":
            if !unhide { fail("--raise is only valid with unhide", code: ExitCode.usage) }
            raiseAfter = true
        case "-t", "--timeout":
            i += 1
            guard i < args.count, let t = Double(args[i]), t > 0 else {
                fail("--timeout requires a positive number of seconds", code: ExitCode.usage)
            }
            timeout = t
        case "-n", "--dry-run":
            dryRun = true
        default:
            if a.hasPrefix("-") { fail("unknown option '\(a)'", code: ExitCode.usage) }
            if targetQuery == nil { targetQuery = a }
            else { fail("unexpected argument '\(a)'", code: ExitCode.usage) }
        }
        i += 1
    }

    let verb = unhide ? "unhide" : "hide"
    guard targetQuery != nil || appFilter != nil || selectAll else {
        fail("\(verb) requires an application name, bundle ID, PID, 'front', '*', --app, or --all", code: ExitCode.usage)
    }

    let t0 = DispatchTime.now().uptimeNanoseconds
    let wantHidden = !unhide
    let isBatch = selectAll || appFilter != nil || forceRegex || isBatchQuery(targetQuery, forceRegex: forceRegex)

    if isBatch {
        let matched = resolveAppsBatch(query: targetQuery, appFilter: appFilter, forceRegex: forceRegex)
        guard !matched.isEmpty else {
            fail("no running applications matched selector", code: ExitCode.failed)
        }
        let toChange = matched.filter { $0.isHidden != wantHidden }
        let unchanged = matched.filter { $0.isHidden == wantHidden }
        func appStub(_ a: NSRunningApplication) -> JSON {
            .obj([
                ("pid", .int(Int(a.processIdentifier))),
                ("app", .str(a.localizedName ?? "pid:\(a.processIdentifier)")),
                ("bundle_id", a.bundleIdentifier.map { .str($0) } ?? .null),
                ("hidden", .bool(a.isHidden))
            ])
        }
        if dryRun || toChange.isEmpty {
            let ms = msSince(t0)
            if jsonMode {
                emit(.obj([
                    ("success", .bool(true)),
                    ("batch", .bool(true)),
                    ("changed", .bool(!toChange.isEmpty)),
                    ("dry_run", .bool(dryRun)),
                    ("hidden", .bool(wantHidden)),
                    ("matched", .int(matched.count)),
                    ("changed_count", .int(toChange.count)),
                    ("unchanged_count", .int(unchanged.count)),
                    ("apps", .arr(toChange.map(appStub))),
                    ("ms", .int(ms))
                ]))
            } else if dryRun {
                say("[dry-run] Matched \(matched.count) app(s): would \(verb) \(toChange.count), unchanged \(unchanged.count)")
            } else {
                say("All \(unchanged.count) matched app(s) are already \(wantHidden ? "hidden" : "visible")")
            }
            return
        }
        for app in toChange {
            _ = wantHidden ? app.hide() : app.unhide()
            if unhide && raiseAfter { _ = activateApp(app) }
        }
        let deadline = Date().addingTimeInterval(timeout)
        var pending = toChange
        while !pending.isEmpty {
            pending = pending.filter { $0.isHidden != wantHidden }
            if pending.isEmpty || Date() >= deadline { break }
            usleep(30_000)
        }
        let ms = msSince(t0)
        if !pending.isEmpty {
            fail("\(pending.count) app(s) did not confirm \(wantHidden ? "hidden" : "visible") within \(String(format: "%.1f", timeout))s",
                 code: ExitCode.unconfirmed,
                 extra: [("batch", .bool(true)), ("unconfirmed", .arr(pending.map(appStub))), ("ms", .int(ms))])
        }
        if jsonMode {
            emit(.obj([
                ("success", .bool(true)),
                ("batch", .bool(true)),
                ("changed", .bool(true)),
                ("dry_run", .bool(false)),
                ("hidden", .bool(wantHidden)),
                ("matched", .int(matched.count)),
                ("changed_count", .int(toChange.count)),
                ("unchanged_count", .int(unchanged.count)),
                ("apps", .arr(toChange.map(appStub))),
                ("ms", .int(ms))
            ]))
        } else {
            say("\(unhide ? "Unhid" : "Hid") \(toChange.count) app(s) (unchanged: \(unchanged.count), \(ms)ms)")
        }
        return
    }

    let query = targetQuery!
    let app = resolveRunningApp(query)
    let appName = app.localizedName ?? query

    if app.isHidden == wantHidden {
        let ms = msSince(t0)
        if jsonMode {
            emit(.obj([
                ("success", .bool(true)),
                ("changed", .bool(false)),
                ("dry_run", .bool(dryRun)),
                ("app", .str(appName)),
                ("pid", .int(Int(app.processIdentifier))),
                ("bundle_id", app.bundleIdentifier.map { .str($0) } ?? .null),
                ("hidden", .bool(app.isHidden)),
                ("ms", .int(ms))
            ]))
        } else {
            say("\(appName) is already \(wantHidden ? "hidden" : "visible")")
        }
        return
    }

    if dryRun {
        let ms = msSince(t0)
        if jsonMode {
            emit(.obj([
                ("success", .bool(true)),
                ("changed", .bool(true)),
                ("dry_run", .bool(true)),
                ("app", .str(appName)),
                ("pid", .int(Int(app.processIdentifier))),
                ("bundle_id", app.bundleIdentifier.map { .str($0) } ?? .null),
                ("hidden", .bool(wantHidden)),
                ("ms", .int(ms))
            ]))
        } else {
            say("[dry-run] Would \(verb) \(appName) (pid \(app.processIdentifier))")
        }
        return
    }

    let ok = wantHidden ? app.hide() : app.unhide()
    vlog("NSRunningApplication.\(verb)() pid=\(app.processIdentifier) returned \(ok)")
    if unhide && raiseAfter {
        _ = activateApp(app)
    }

    let deadline = Date().addingTimeInterval(timeout)
    var confirmed = false
    while true {
        if app.isHidden == wantHidden {
            confirmed = true
            break
        }
        if Date() >= deadline { break }
        usleep(30_000)
    }

    let ms = msSince(t0)
    if !confirmed {
        fail("application '\(appName)' did not confirm \(wantHidden ? "hidden" : "visible") within \(String(format: "%.1f", timeout))s",
             code: ExitCode.unconfirmed,
             extra: [("hidden", .bool(app.isHidden)), ("ms", .int(ms))])
    }

    if jsonMode {
        emit(.obj([
            ("success", .bool(true)),
            ("changed", .bool(true)),
            ("dry_run", .bool(false)),
            ("app", .str(appName)),
            ("pid", .int(Int(app.processIdentifier))),
            ("bundle_id", app.bundleIdentifier.map { .str($0) } ?? .null),
            ("hidden", .bool(app.isHidden)),
            ("ms", .int(ms))
        ]))
    } else {
        say("\(unhide ? "Unhid" : "Hid") \(appName) (pid \(app.processIdentifier), \(ms)ms)")
    }
}

func cmdQuit(_ args: [String]) {
    helpTopic = "quit"
    var appFilter: String? = nil
    var selectAll = false
    var forceRegex = false
    var forceKill = false
    var force = false
    var timeout = 5.0
    var dryRun = false
    var targetQuery: String? = nil

    var i = 0
    while i < args.count {
        let a = args[i]
        switch a {
        case "-a", "--app":
            i += 1
            guard i < args.count else { fail("--app requires a value", code: ExitCode.usage) }
            appFilter = args[i]
        case "--all":
            selectAll = true
        case "--regex":
            forceRegex = true
        case "--kill":
            forceKill = true
        case "--force", "-f":
            force = true
        case "-t", "--timeout":
            i += 1
            guard i < args.count, let t = Double(args[i]), t > 0 else {
                fail("--timeout requires a positive number of seconds", code: ExitCode.usage)
            }
            timeout = t
        case "-n", "--dry-run":
            dryRun = true
        default:
            if a.hasPrefix("-") { fail("unknown option '\(a)'", code: ExitCode.usage) }
            if targetQuery == nil { targetQuery = a }
            else { fail("unexpected argument '\(a)'", code: ExitCode.usage) }
        }
        i += 1
    }

    guard targetQuery != nil || appFilter != nil || selectAll else {
        fail("quit requires an application name, bundle ID, PID, 'front', '*', --app, or --all", code: ExitCode.usage)
    }

    if forceKill && !force {
        fail("refusing to force-kill (--kill) without --force", code: ExitCode.refused)
    }

    let t0 = DispatchTime.now().uptimeNanoseconds
    let isBatch = selectAll || appFilter != nil || forceRegex || isBatchQuery(targetQuery, forceRegex: forceRegex)

    if isBatch {
        if !force {
            fail("refusing to quit multiple/wildcard applications without --force", code: ExitCode.refused)
        }
        let matched = resolveAppsBatch(query: targetQuery, appFilter: appFilter, forceRegex: forceRegex)
        guard !matched.isEmpty else {
            fail("no running applications matched selector", code: ExitCode.failed)
        }
        let ancestors = ancestorPIDs()
        var targets: [NSRunningApplication] = []
        var skipped: [(NSRunningApplication, String)] = []
        for app in matched {
            let name = (app.localizedName ?? "").lowercased()
            let bid = app.bundleIdentifier?.lowercased() ?? ""
            if protectedSystemApps.contains(name) || protectedSystemBundles.contains(bid) {
                skipped.append((app, "protected_system_app"))
            } else if ancestors.contains(app.processIdentifier) {
                skipped.append((app, "ancestor_process"))
            } else {
                targets.append(app)
            }
        }
        func appStub(_ a: NSRunningApplication) -> JSON {
            .obj([
                ("pid", .int(Int(a.processIdentifier))),
                ("app", .str(a.localizedName ?? "pid:\(a.processIdentifier)")),
                ("bundle_id", a.bundleIdentifier.map { .str($0) } ?? .null)
            ])
        }
        let skippedJSON = JSON.arr(skipped.map { (a, r) in
            .obj([("pid", .int(Int(a.processIdentifier))), ("app", .str(a.localizedName ?? "pid:\(a.processIdentifier)")), ("reason", .str(r))])
        })
        if targets.isEmpty {
            fail("all \(skipped.count) matched application(s) are protected system/ancestor apps",
                 code: ExitCode.refused, extra: [("skipped", skippedJSON)])
        }
        if dryRun {
            let ms = msSince(t0)
            if jsonMode {
                emit(.obj([
                    ("success", .bool(true)),
                    ("batch", .bool(true)),
                    ("changed", .bool(true)),
                    ("dry_run", .bool(true)),
                    ("method", .str(forceKill ? "force_terminate" : "terminate")),
                    ("matched", .int(matched.count)),
                    ("quit_count", .int(targets.count)),
                    ("skipped_count", .int(skipped.count)),
                    ("apps", .arr(targets.map(appStub))),
                    ("skipped", skippedJSON),
                    ("ms", .int(ms))
                ]))
            } else {
                say("[dry-run] Would \(forceKill ? "force-kill" : "quit") \(targets.count) app(s) (skipped \(skipped.count) protected/ancestor)")
            }
            return
        }
        for app in targets {
            _ = forceKill ? app.forceTerminate() : app.terminate()
        }
        let deadline = Date().addingTimeInterval(timeout)
        var pending = targets
        while !pending.isEmpty {
            pending = pending.filter { !($0.isTerminated || (kill($0.processIdentifier, 0) != 0 && errno == ESRCH)) }
            if pending.isEmpty || Date() >= deadline { break }
            usleep(50_000)
        }
        let ms = msSince(t0)
        if !pending.isEmpty {
            fail("\(pending.count) app(s) did not terminate within \(String(format: "%.1f", timeout))s",
                 code: ExitCode.unconfirmed,
                 extra: [("batch", .bool(true)), ("remaining", .arr(pending.map(appStub))), ("ms", .int(ms))])
        }
        if jsonMode {
            emit(.obj([
                ("success", .bool(true)),
                ("batch", .bool(true)),
                ("changed", .bool(true)),
                ("dry_run", .bool(false)),
                ("method", .str(forceKill ? "force_terminate" : "terminate")),
                ("matched", .int(matched.count)),
                ("quit_count", .int(targets.count)),
                ("skipped_count", .int(skipped.count)),
                ("apps", .arr(targets.map(appStub))),
                ("skipped", skippedJSON),
                ("ms", .int(ms))
            ]))
        } else {
            say("\(forceKill ? "Force-killed" : "Quit") \(targets.count) app(s) (skipped \(skipped.count), \(ms)ms)")
        }
        return
    }

    let query = targetQuery!
    let app = resolveRunningApp(query)
    let appName = app.localizedName ?? query
    let bid = app.bundleIdentifier?.lowercased() ?? ""

    // Safety guards
    if !force {
        if protectedSystemApps.contains(appName.lowercased()) || protectedSystemBundles.contains(bid) {
            fail("refusing to quit protected system application '\(appName)' without --force", code: ExitCode.refused)
        }
        let ancestors = ancestorPIDs()
        if ancestors.contains(app.processIdentifier) {
            fail("refusing to quit '\(appName)' (pid \(app.processIdentifier)) because it is an ancestor of \(TOOL_NAME); pass --force to override", code: ExitCode.refused)
        }
    }

    if dryRun {
        let ms = msSince(t0)
        if jsonMode {
            emit(.obj([
                ("success", .bool(true)),
                ("changed", .bool(true)),
                ("dry_run", .bool(true)),
                ("method", .str(forceKill ? "force_terminate" : "terminate")),
                ("app", .str(appName)),
                ("pid", .int(Int(app.processIdentifier))),
                ("bundle_id", app.bundleIdentifier.map { .str($0) } ?? .null),
                ("ms", .int(ms))
            ]))
        } else {
            say("[dry-run] Would \(forceKill ? "force-kill" : "quit") \(appName) (pid \(app.processIdentifier))")
        }
        return
    }

    let ok = forceKill ? app.forceTerminate() : app.terminate()
    vlog("NSRunningApplication.\(forceKill ? "forceTerminate" : "terminate")() pid=\(app.processIdentifier) returned \(ok)")

    let deadline = Date().addingTimeInterval(timeout)
    var confirmed = false
    while true {
        if app.isTerminated || (kill(app.processIdentifier, 0) != 0 && errno == ESRCH) {
            confirmed = true
            break
        }
        if Date() >= deadline { break }
        usleep(50_000)
    }

    let ms = msSince(t0)
    if !confirmed {
        fail("application '\(appName)' (pid \(app.processIdentifier)) did not terminate within \(String(format: "%.1f", timeout))s (it may have an unsaved-changes dialog open)",
             code: ExitCode.unconfirmed,
             extra: [("terminated", .bool(false)), ("ms", .int(ms))])
    }

    if jsonMode {
        emit(.obj([
            ("success", .bool(true)),
            ("changed", .bool(true)),
            ("dry_run", .bool(false)),
            ("method", .str(forceKill ? "force_terminate" : "terminate")),
            ("app", .str(appName)),
            ("pid", .int(Int(app.processIdentifier))),
            ("bundle_id", app.bundleIdentifier.map { .str($0) } ?? .null),
            ("terminated", .bool(true)),
            ("ms", .int(ms))
        ]))
    } else {
        say("\(forceKill ? "Force-killed" : "Quit") \(appName) (pid \(app.processIdentifier), \(ms)ms)")
    }
}

// MARK: - Subcommands: Resize & Tile

func applyWindowGeometry(win: WindowEntry, targetBounds: RectBox, movePosition: Bool,
                         raiseWindow: Bool, timeout: Double, tolerance: Double = 20.0) -> (changed: Bool, confirmedBounds: RectBox, ms: Int) {
    let t0 = DispatchTime.now().uptimeNanoseconds
    requireAX("resize or tile windows")

    guard let axWin = findAXWindow(pid: win.pid, wid: win.wid, title: win.title) else {
        fail("could not obtain Accessibility handle for \(win.label) (it may be on an inactive Space or minimized)", code: ExitCode.failed)
    }
    if axBool(axWin, "AXFullScreen") == true {
        fail("cannot resize or tile fullscreen window \(win.label)", code: ExitCode.refused)
    }
    if !axIsSettable(axWin, kAXSizeAttribute) {
        fail("window \(win.label) is not resizable", code: ExitCode.refused)
    }
    if movePosition && !axIsSettable(axWin, kAXPositionAttribute) {
        fail("window \(win.label) is not movable", code: ExitCode.refused)
    }

    let wasBounds = axBounds(axWin) ?? win.bounds

    let pt = CGPoint(x: targetBounds.x, y: targetBounds.y)
    let sz = CGSize(width: targetBounds.width, height: targetBounds.height)

    if movePosition {
        let e1 = setAXPoint(axWin, pt)
        let e2 = setAXSize(axWin, sz)
        let e3 = setAXPoint(axWin, pt)
        let e4 = setAXSize(axWin, sz)
        vlog("AX tile/move-resize errors: pos1=\(e1.rawValue) size1=\(e2.rawValue) pos2=\(e3.rawValue) size2=\(e4.rawValue)")
    } else {
        let e1 = setAXSize(axWin, sz)
        vlog("AX resize error: size=\(e1.rawValue)")
    }

    if raiseWindow {
        if let app = NSRunningApplication(processIdentifier: win.pid) {
            if app.isHidden { _ = app.unhide() }
            _ = activateApp(app)
        }
        _ = AXUIElementSetAttributeValue(axWin, kAXMainAttribute as CFString, kCFBooleanTrue)
        _ = AXUIElementPerformAction(axWin, kAXRaiseAction as CFString)
    }

    let deadline = Date().addingTimeInterval(timeout)
    var actual = wasBounds
    var confirmed = false
    while true {
        if let b = currentWindowInfo(wid: win.wid).bounds ?? axBounds(axWin) {
            actual = b
            let ok = movePosition
                ? b.roughlyEquals(targetBounds, tolerance: tolerance)
                : b.sizeRoughlyEquals(targetBounds, tolerance: tolerance)
            if ok {
                confirmed = true
                break
            }
        }
        if Date() >= deadline { break }
        usleep(35_000)
    }

    let ms = msSince(t0)
    if !confirmed {
        fail("window \(win.label) did not confirm target bounds \(targetBounds.shortDesc) within \(String(format: "%.1f", timeout))s (actual: \(actual.shortDesc))",
             code: ExitCode.unconfirmed,
             extra: [
                ("target_bounds", targetBounds.json),
                ("actual_bounds", actual.json),
                ("ms", .int(ms))
             ])
    }

    let actuallyChanged = !actual.roughlyEquals(wasBounds, tolerance: 1.0)
    return (actuallyChanged, actual, ms)
}

func cmdResize(_ args: [String]) {
    helpTopic = "resize"
    var appFilter: String? = nil
    var titleFilter: String? = nil
    var selectAll = false
    var forceRegex = false
    var displayQuery: String? = nil
    var atSpec: String? = nil
    var centerWin = false
    var raiseWin = false
    var timeout = 3.0
    var dryRun = false
    var positional: [String] = []

    var i = 0
    while i < args.count {
        let a = args[i]
        switch a {
        case "-a", "--app":
            i += 1
            guard i < args.count else { fail("--app requires a value", code: ExitCode.usage) }
            appFilter = args[i]
        case "--title":
            i += 1
            guard i < args.count else { fail("--title requires a value", code: ExitCode.usage) }
            titleFilter = args[i]
        case "--all":
            selectAll = true
        case "--regex":
            forceRegex = true
        case "-d", "--display":
            i += 1
            guard i < args.count else { fail("--display requires a value", code: ExitCode.usage) }
            displayQuery = args[i]
        case "--at":
            i += 1
            guard i < args.count else { fail("--at requires X,Y", code: ExitCode.usage) }
            atSpec = args[i]
        case "--center":
            centerWin = true
        case "--raise":
            raiseWin = true
        case "-t", "--timeout":
            i += 1
            guard i < args.count, let t = Double(args[i]), t > 0 else {
                fail("--timeout requires a positive number of seconds", code: ExitCode.usage)
            }
            timeout = t
        case "-n", "--dry-run":
            dryRun = true
        default:
            if a.hasPrefix("-") { fail("unknown option '\(a)'", code: ExitCode.usage) }
            positional.append(a)
        }
        i += 1
    }

    if atSpec != nil && centerWin {
        fail("--at and --center cannot be used together", code: ExitCode.usage)
    }

    let hasBatchFlags = selectAll || appFilter != nil
    let winQuery: String?
    let sizeQuery: String
    if hasBatchFlags {
        if positional.count == 1 {
            winQuery = nil
            sizeQuery = positional[0]
        } else if positional.count == 2 {
            winQuery = positional[0]
            sizeQuery = positional[1]
        } else {
            fail("resize requires <WxH> (e.g. 'window-tool resize --app Terminal 1200x800')", code: ExitCode.usage)
        }
    } else {
        guard positional.count == 2 else {
            fail("resize requires <window> and <WxH> (e.g. 'window-tool resize front 1200x800')", code: ExitCode.usage)
        }
        winQuery = positional[0]
        sizeQuery = positional[1]
    }

    var explicitOrigin: (x: Double, y: Double)? = nil
    if let at = atSpec {
        guard let pt = parsePointSpec(at) else {
            fail("invalid --at '\(at)' (expected X,Y)", code: ExitCode.usage)
        }
        explicitOrigin = pt
    }

    let t0 = DispatchTime.now().uptimeNanoseconds
    let isBatch = hasBatchFlags || forceRegex || isBatchQuery(winQuery, forceRegex: forceRegex)
    if isBatch {
        let (matched, displays) = resolveWindowsBatch(query: winQuery, appFilter: appFilter, titleFilter: titleFilter, forceRegex: forceRegex)
        guard !matched.isEmpty else {
            fail("no windows matched selector", code: ExitCode.failed)
        }
        struct Plan {
            let win: WindowEntry
            let disp: DisplayInfo
            let targetBounds: RectBox
            let movePos: Bool
            let alreadyThere: Bool
        }
        var plans: [Plan] = []
        var skipped: [(WindowEntry, String)] = []
        for win in matched {
            if win.fullscreen == true {
                skipped.append((win, "fullscreen"))
                continue
            }
            let disp: DisplayInfo
            if let dq = displayQuery {
                disp = resolveDisplay(dq, in: displays)
            } else if let cur = displays.first(where: { $0.uuid == win.displayUUID }) ?? displays.first {
                disp = cur
            } else {
                fail("no online displays found", code: ExitCode.failed)
            }
            guard let parsedSize = parseSizeSpec(sizeQuery, visibleFrame: disp.visibleFrame, current: win.bounds) else {
                fail("invalid size '\(sizeQuery)' (expected WxH, e.g. 1200x800, 80%x80%, 1200x, or x800)", code: ExitCode.usage)
            }
            let vf = disp.visibleFrame
            var tx = win.bounds.x
            var ty = win.bounds.y
            let movePos: Bool
            if let origin = explicitOrigin {
                tx = origin.x; ty = origin.y; movePos = true
            } else if centerWin {
                tx = round(vf.x + (vf.width - parsedSize.width) / 2.0)
                ty = round(vf.y + (vf.height - parsedSize.height) / 2.0)
                movePos = true
            } else {
                movePos = false
            }
            let tb = RectBox(x: tx, y: ty, width: parsedSize.width, height: parsedSize.height)
            let already = movePos ? win.bounds.roughlyEquals(tb, tolerance: 2.0) : win.bounds.sizeRoughlyEquals(tb, tolerance: 2.0)
            plans.append(Plan(win: win, disp: disp, targetBounds: tb, movePos: movePos, alreadyThere: already))
        }
        let toChange = plans.filter { !$0.alreadyThere }
        let unchanged = plans.filter { $0.alreadyThere }
        func skipJSON() -> JSON {
            .arr(skipped.map { (w, r) in .obj([("wid", .int(Int(w.wid))), ("app", .str(w.app)), ("reason", .str(r))]) })
        }
        if toChange.isEmpty && unchanged.isEmpty {
            fail("all \(skipped.count) matched window(s) were ineligible to resize", code: ExitCode.refused, extra: [("skipped", skipJSON())])
        }
        if dryRun || toChange.isEmpty {
            let ms = msSince(t0)
            if jsonMode {
                emit(.obj([
                    ("success", .bool(true)),
                    ("batch", .bool(true)),
                    ("changed", .bool(!toChange.isEmpty)),
                    ("dry_run", .bool(dryRun)),
                    ("matched", .int(matched.count)),
                    ("changed_count", .int(toChange.count)),
                    ("unchanged_count", .int(unchanged.count)),
                    ("skipped_count", .int(skipped.count)),
                    ("windows", .arr(toChange.map { .obj([("wid", .int(Int($0.win.wid))), ("app", .str($0.win.app)), ("was_bounds", $0.win.bounds.json), ("target_bounds", $0.targetBounds.json)]) })),
                    ("skipped", skipJSON()),
                    ("ms", .int(ms))
                ]))
            } else if dryRun {
                say("[dry-run] Matched \(matched.count) window(s): would resize \(toChange.count), unchanged \(unchanged.count), skipped \(skipped.count)")
            } else {
                say("All \(unchanged.count) matched window(s) are already at target size")
            }
            return
        }
        requireAX("resize windows")
        var resizedJSON: [JSON] = []
        var unconfirmed: [WindowEntry] = []
        for p in toChange {
            guard let axWin = findAXWindow(pid: p.win.pid, wid: p.win.wid, title: p.win.title) else {
                skipped.append((p.win, "no_ax_handle")); continue
            }
            if axBool(axWin, "AXFullScreen") == true { skipped.append((p.win, "fullscreen")); continue }
            if !axIsSettable(axWin, kAXSizeAttribute) { skipped.append((p.win, "not_resizable")); continue }
            let pt = CGPoint(x: p.targetBounds.x, y: p.targetBounds.y)
            let sz = CGSize(width: p.targetBounds.width, height: p.targetBounds.height)
            if p.movePos {
                _ = setAXPoint(axWin, pt); _ = setAXSize(axWin, sz); _ = setAXPoint(axWin, pt); _ = setAXSize(axWin, sz)
            } else {
                _ = setAXSize(axWin, sz)
            }
            if raiseWin {
                if let app = NSRunningApplication(processIdentifier: p.win.pid) {
                    if app.isHidden { _ = app.unhide() }
                    _ = activateApp(app)
                }
                _ = AXUIElementSetAttributeValue(axWin, kAXMainAttribute as CFString, kCFBooleanTrue)
                _ = AXUIElementPerformAction(axWin, kAXRaiseAction as CFString)
            }
            let deadline = Date().addingTimeInterval(timeout)
            var actual = p.win.bounds
            var ok = false
            while true {
                if let b = currentWindowInfo(wid: p.win.wid).bounds ?? axBounds(axWin) {
                    actual = b
                    if p.movePos ? b.roughlyEquals(p.targetBounds, tolerance: 20.0) : b.sizeRoughlyEquals(p.targetBounds, tolerance: 20.0) {
                        ok = true; break
                    }
                }
                if Date() >= deadline { break }
                usleep(35_000)
            }
            if ok {
                resizedJSON.append(.obj([("wid", .int(Int(p.win.wid))), ("app", .str(p.win.app)), ("was_bounds", p.win.bounds.json), ("now_bounds", actual.json)]))
            } else {
                unconfirmed.append(p.win)
            }
        }
        let ms = msSince(t0)
        if !unconfirmed.isEmpty {
            fail("\(unconfirmed.count) window(s) did not confirm resize within \(String(format: "%.1f", timeout))s",
                 code: ExitCode.unconfirmed, extra: [("batch", .bool(true)), ("unconfirmed", .arr(unconfirmed.map(\.json))), ("ms", .int(ms))])
        }
        if jsonMode {
            emit(.obj([
                ("success", .bool(true)),
                ("batch", .bool(true)),
                ("changed", .bool(!resizedJSON.isEmpty)),
                ("dry_run", .bool(false)),
                ("matched", .int(matched.count)),
                ("changed_count", .int(resizedJSON.count)),
                ("unchanged_count", .int(unchanged.count)),
                ("skipped_count", .int(skipped.count)),
                ("windows", .arr(resizedJSON)),
                ("skipped", skipJSON()),
                ("ms", .int(ms))
            ]))
        } else {
            say("Resized \(resizedJSON.count) window(s) (unchanged: \(unchanged.count), skipped: \(skipped.count), \(ms)ms)")
        }
        return
    }

    let (win, displays) = resolveWindow(winQuery!, titleFilter: titleFilter, forceRegex: forceRegex)
    let disp: DisplayInfo
    if let dq = displayQuery {
        disp = resolveDisplay(dq, in: displays)
    } else if let cur = displays.first(where: { $0.uuid == win.displayUUID }) ?? displays.first {
        disp = cur
    } else {
        fail("no online displays found", code: ExitCode.failed)
    }

    guard let parsedSize = parseSizeSpec(sizeQuery, visibleFrame: disp.visibleFrame, current: win.bounds) else {
        fail("invalid size '\(sizeQuery)' (expected WxH, e.g. 1200x800, 80%x80%, 1200x, or x800)", code: ExitCode.usage)
    }

    let vf = disp.visibleFrame
    var targetX = win.bounds.x
    var targetY = win.bounds.y
    let movePos: Bool
    if let origin = explicitOrigin {
        targetX = origin.x
        targetY = origin.y
        movePos = true
    } else if centerWin {
        targetX = round(vf.x + (vf.width - parsedSize.width) / 2.0)
        targetY = round(vf.y + (vf.height - parsedSize.height) / 2.0)
        movePos = true
    } else {
        movePos = false
    }

    let targetBounds = RectBox(x: targetX, y: targetY, width: parsedSize.width, height: parsedSize.height)
    let alreadyThere = movePos
        ? win.bounds.roughlyEquals(targetBounds, tolerance: 2.0)
        : win.bounds.sizeRoughlyEquals(targetBounds, tolerance: 2.0)

    if alreadyThere {
        let ms = msSince(t0)
        if jsonMode {
            emit(.obj([
                ("success", .bool(true)),
                ("changed", .bool(false)),
                ("dry_run", .bool(dryRun)),
                ("window", win.json),
                ("display", disp.stubJSON),
                ("was_bounds", win.bounds.json),
                ("now_bounds", win.bounds.json),
                ("ms", .int(ms))
            ]))
        } else {
            say("\(win.label) is already \(win.bounds.shortDesc)")
        }
        return
    }

    if dryRun {
        let ms = msSince(t0)
        if jsonMode {
            emit(.obj([
                ("success", .bool(true)),
                ("changed", .bool(true)),
                ("dry_run", .bool(true)),
                ("window", win.json),
                ("display", disp.stubJSON),
                ("was_bounds", win.bounds.json),
                ("target_bounds", targetBounds.json),
                ("ms", .int(ms))
            ]))
        } else {
            say("[dry-run] Would resize \(win.label): \(win.bounds.shortDesc) -> \(targetBounds.shortDesc)")
        }
        return
    }

    let res = applyWindowGeometry(win: win, targetBounds: targetBounds, movePosition: movePos,
                                  raiseWindow: raiseWin, timeout: timeout)

    if jsonMode {
        emit(.obj([
            ("success", .bool(true)),
            ("changed", .bool(res.changed)),
            ("dry_run", .bool(false)),
            ("window", win.json),
            ("display", disp.stubJSON),
            ("was_bounds", win.bounds.json),
            ("now_bounds", res.confirmedBounds.json),
            ("ms", .int(res.ms))
        ]))
    } else if !res.changed {
        say("\(win.label) remained at \(res.confirmedBounds.shortDesc)")
    } else {
        say("Resized \(win.label): \(win.bounds.shortDesc) -> \(res.confirmedBounds.shortDesc) (\(res.ms)ms)")
    }
}

enum TileSelector {
    case app(String)
    case window(String)
}

func resolveOrderedTileWindows(selectors: [TileSelector], positionalQuery: String?, titleFilter: String?,
                               selectAll: Bool, forceRegex: Bool,
                               onscreenOnly: Bool) -> ([WindowEntry], [DisplayInfo]) {
    let (allWins, displays) = collectWindows(includeAll: false)
    var base = allWins
    if let tf = titleFilter, !tf.isEmpty {
        let tm = StringMatcher.compile(tf, forceRegex: forceRegex)
        base = base.filter { tm.matches($0.title) }
    }

    var collected: [WindowEntry] = []
    var seen: Set<UInt32> = []
    func appendUnique(_ list: [WindowEntry], respectOnscreen: Bool) {
        for w in list {
            if respectOnscreen && onscreenOnly && (!w.onscreen || w.minimized == true) { continue }
            if seen.insert(w.wid).inserted { collected.append(w) }
        }
    }

    if !selectors.isEmpty {
        for sel in selectors {
            switch sel {
            case .app(let af):
                let hits = filterWindowsByApp(af, in: base, forceRegex: forceRegex)
                appendUnique(hits, respectOnscreen: true)
            case .window(let wq):
                let trimmed = wq.trimmingCharacters(in: .whitespacesAndNewlines)
                let lower = trimmed.lowercased()
                if !forceRegex && isCurrentAppKeyword(lower) {
                    if let front = base.first(where: { $0.onscreen && $0.isFrontmostApp }) ?? base.first(where: { $0.onscreen }) {
                        appendUnique([front], respectOnscreen: false)
                    }
                } else if !forceRegex, let wid = UInt32(trimmed) {
                    if let w = base.first(where: { $0.wid == wid }) {
                        appendUnique([w], respectOnscreen: false)
                    } else {
                        let (fullWins, _) = collectWindows(includeAll: true)
                        if let w = fullWins.first(where: { $0.wid == wid }) {
                            appendUnique([w], respectOnscreen: false)
                        }
                    }
                } else {
                    let qm = StringMatcher.compile(trimmed, forceRegex: forceRegex, stripAppSuffix: true)
                    let hits = base.filter {
                        qm.matches($0.app) || ($0.bundleId.map { qm.matches($0) } ?? false) || qm.matches($0.title)
                    }
                    appendUnique(hits, respectOnscreen: true)
                }
            }
        }
    }

    if selectAll || (selectors.isEmpty && positionalQuery == nil) {
        appendUnique(base, respectOnscreen: true)
    } else if let pq = positionalQuery, !pq.isEmpty {
        if !forceRegex && isAllKeyword(pq) {
            appendUnique(base, respectOnscreen: true)
        } else {
            let (batch, _) = resolveWindowsBatch(query: pq, appFilter: nil, titleFilter: titleFilter, forceRegex: forceRegex)
            appendUnique(batch, respectOnscreen: true)
        }
    }

    return (collected, displays)
}

func currentFocusedWindowEntry(in wins: [WindowEntry]) -> WindowEntry? {
    if axTrusted(), let frontApp = NSWorkspace.shared.frontmostApplication,
       let axFocused = axFocusedWindowForPID(frontApp.processIdentifier),
       let axWid = AXBridge.shared.windowID(for: axFocused),
       let match = wins.first(where: { $0.wid == axWid }) {
        return match
    }
    return wins.first(where: { $0.onscreen && $0.isFrontmostApp })
}

func cmdTile(_ args: [String]) {
    helpTopic = "tile"
    var selectors: [TileSelector] = []
    var titleFilter: String? = nil
    var selectAll = false
    var forceRegex = false
    var displayQuery: String? = nil
    var gap = 0.0
    var limitCount: Int? = nil
    var explicitOnscreen = false
    var includeOffscreen = false
    var raiseWin = false
    var keepFocus = false
    var focusedFirst = false
    var timeout = 3.0
    var dryRun = false
    var positional: [String] = []

    var i = 0
    while i < args.count {
        let a = args[i]
        switch a {
        case "-a", "--app":
            i += 1
            guard i < args.count else { fail("--app requires a value", code: ExitCode.usage) }
            selectors.append(.app(args[i]))
        case "-w", "--window":
            i += 1
            guard i < args.count else { fail("--window requires a window ID, 'front', or pattern", code: ExitCode.usage) }
            selectors.append(.window(args[i]))
        case "--title":
            i += 1
            guard i < args.count else { fail("--title requires a value", code: ExitCode.usage) }
            titleFilter = args[i]
        case "--all":
            selectAll = true
        case "--regex":
            forceRegex = true
        case "-d", "--display":
            i += 1
            guard i < args.count else { fail("--display requires a value", code: ExitCode.usage) }
            displayQuery = args[i]
        case "--gap":
            i += 1
            guard i < args.count, let g = Double(args[i]), g >= 0 else {
                fail("--gap requires a non-negative number of points", code: ExitCode.usage)
            }
            gap = g
        case "--limit", "--max":
            i += 1
            guard i < args.count, let lim = Int(args[i]), lim >= 1 else {
                fail("--limit requires a positive integer", code: ExitCode.usage)
            }
            limitCount = lim
        case "--onscreen":
            explicitOnscreen = true
        case "--include-offscreen":
            includeOffscreen = true
        case "--raise":
            raiseWin = true
        case "--keep-focus":
            keepFocus = true
        case "--focused-first":
            focusedFirst = true
        case "-t", "--timeout":
            i += 1
            guard i < args.count, let t = Double(args[i]), t > 0 else {
                fail("--timeout requires a positive number of seconds", code: ExitCode.usage)
            }
            timeout = t
        case "-n", "--dry-run":
            dryRun = true
        default:
            if a.hasPrefix("-") { fail("unknown option '\(a)'", code: ExitCode.usage) }
            positional.append(a)
        }
        i += 1
    }

    if explicitOnscreen && includeOffscreen {
        fail("cannot combine --onscreen and --include-offscreen", code: ExitCode.usage)
    }

    let hasSelectorFlags = selectAll || !selectors.isEmpty
    var winQuery: String? = nil
    var staticPreset: String? = nil
    var dynamicLayout: DynamicTileLayout? = nil

    func parseLayoutToken(_ tok: String) -> (staticPreset: String?, dynamicLayout: DynamicTileLayout?) {
        if let d = parseDynamicTileLayout(tok) { return (nil, d) }
        if let p = canonicalTilePreset(tok) { return (p, nil) }
        return (nil, nil)
    }

    let validLayoutHint = "left, right, top, bottom, maximize, center, top-left, top-right, bottom-left, bottom-right, left-third, center-third, right-third, left-two-thirds, right-two-thirds, grid, grid:RxC, columns, cols:N, tri-column, rows, rows:N, main-left, main-right"

    if positional.isEmpty {
        if hasSelectorFlags {
            // Default to dynamic auto-grid when multi-window selectors (--app / --window / --all) are passed without a preset!
            dynamicLayout = .gridAuto
        } else {
            fail("tile requires a layout/preset (\(validLayoutHint))", code: ExitCode.usage)
        }
    } else if positional.count == 1 {
        let parsed = parseLayoutToken(positional[0])
        guard parsed.staticPreset != nil || parsed.dynamicLayout != nil else {
            fail("unknown tile preset/layout '\(positional[0])'. Valid: \(validLayoutHint)", code: ExitCode.usage)
        }
        staticPreset = parsed.staticPreset
        dynamicLayout = parsed.dynamicLayout
        winQuery = hasSelectorFlags ? nil : (dynamicLayout != nil ? nil : "front")
    } else if positional.count == 2 {
        let p2 = parseLayoutToken(positional[1])
        let p1 = parseLayoutToken(positional[0])
        if p2.staticPreset != nil || p2.dynamicLayout != nil {
            winQuery = positional[0]
            staticPreset = p2.staticPreset
            dynamicLayout = p2.dynamicLayout
        } else if p1.staticPreset != nil || p1.dynamicLayout != nil {
            staticPreset = p1.staticPreset
            dynamicLayout = p1.dynamicLayout
            winQuery = positional[1]
        } else {
            fail("unknown tile preset/layout '\(positional[1])'. Valid: \(validLayoutHint)", code: ExitCode.usage)
        }
    } else {
        fail("too many arguments for tile (expected [window] <preset|layout>)", code: ExitCode.usage)
    }

    let t0 = DispatchTime.now().uptimeNanoseconds

    // Dynamic multi-window layout mode (grid, grid:RxC, columns, cols:N, tri-column, rows, rows:N, main-left, main-right)
    if let dyn = dynamicLayout {
        let onscreenScope = includeOffscreen ? false : true
        let (allWinsNow, _) = collectWindows(includeAll: false)
        let origFocused = currentFocusedWindowEntry(in: allWinsNow)

        let (rawMatched, displays) = resolveOrderedTileWindows(
            selectors: selectors, positionalQuery: winQuery, titleFilter: titleFilter,
            selectAll: selectAll || (!hasSelectorFlags && winQuery == nil),
            forceRegex: forceRegex, onscreenOnly: onscreenScope
        )
        guard !rawMatched.isEmpty else {
            fail("no windows matched selector", code: ExitCode.failed)
        }

        // Determine target display (explicit -d, else display of origFocused if in set, else first window's display)
        let targetDisp: DisplayInfo
        if let dq = displayQuery {
            targetDisp = resolveDisplay(dq, in: displays)
        } else if let of = origFocused, rawMatched.contains(where: { $0.wid == of.wid }),
                  let d = displays.first(where: { $0.uuid == of.displayUUID }) {
            targetDisp = d
        } else if let firstUUID = rawMatched.first?.displayUUID,
                  let d = displays.first(where: { $0.uuid == firstUUID }) {
            targetDisp = d
        } else if let firstDisp = displays.first {
            targetDisp = firstDisp
        } else {
            fail("no online displays found", code: ExitCode.failed)
        }

        // Scope to target display if user didn't pass explicit --display or explicit -w IDs across displays
        var ordered = rawMatched
        if displayQuery == nil {
            let explicitWIDs = Set(selectors.compactMap { s -> UInt32? in
                if case .window(let q) = s { return UInt32(q.trimmingCharacters(in: .whitespaces)) }
                return nil
            })
            let onDisp = ordered.filter { $0.displayUUID == targetDisp.uuid || explicitWIDs.contains($0.wid) }
            if !onDisp.isEmpty { ordered = onDisp }
        }

        if focusedFirst, let of = origFocused, let idx = ordered.firstIndex(where: { $0.wid == of.wid }), idx > 0 {
            let item = ordered.remove(at: idx)
            ordered.insert(item, at: 0)
        }

        var eligible: [WindowEntry] = []
        var skipped: [(WindowEntry, String)] = []
        for w in ordered {
            if w.fullscreen == true {
                skipped.append((w, "fullscreen")); continue
            }
            eligible.append(w)
        }
        if let lim = limitCount, eligible.count > lim {
            eligible = Array(eligible.prefix(lim))
        }

        func skipJSON() -> JSON {
            .arr(skipped.map { (w, r) in .obj([("wid", .int(Int(w.wid))), ("app", .str(w.app)), ("reason", .str(r))]) })
        }
        if eligible.isEmpty {
            fail("all \(skipped.count) matched window(s) were ineligible to tile", code: ExitCode.refused, extra: [("skipped", skipJSON())])
        }

        let (rects, gridRows, gridCols) = computeDynamicTileRects(layout: dyn, count: eligible.count, visibleFrame: targetDisp.visibleFrame, gap: gap)
        let layoutName = dyn.canonicalName

        struct DynPlan {
            let slot: Int
            let win: WindowEntry
            let targetBounds: RectBox
            let alreadyThere: Bool
        }
        var plans: [DynPlan] = []
        for (idx, w) in eligible.enumerated() {
            let tb = rects[idx]
            plans.append(DynPlan(slot: idx, win: w, targetBounds: tb, alreadyThere: w.bounds.roughlyEquals(tb, tolerance: 2.0)))
        }
        let toChange = plans.filter { !$0.alreadyThere }
        let unchanged = plans.filter { $0.alreadyThere }

        if dryRun || toChange.isEmpty {
            let ms = msSince(t0)
            if jsonMode {
                var fields: [(String, JSON)] = [
                    ("success", .bool(true)),
                    ("batch", .bool(true)),
                    ("layout_kind", .str("dynamic")),
                    ("changed", .bool(!toChange.isEmpty)),
                    ("dry_run", .bool(dryRun)),
                    ("preset", .str(layoutName)),
                    ("grid", .obj([("rows", .int(gridRows)), ("cols", .int(gridCols))])),
                    ("display", targetDisp.stubJSON),
                    ("matched", .int(eligible.count)),
                    ("changed_count", .int(toChange.count)),
                    ("unchanged_count", .int(unchanged.count)),
                    ("skipped_count", .int(skipped.count)),
                    ("windows", .arr(plans.map {
                        .obj([
                            ("slot", .int($0.slot)),
                            ("wid", .int(Int($0.win.wid))),
                            ("app", .str($0.win.app)),
                            ("changed", .bool(!$0.alreadyThere)),
                            ("was_bounds", $0.win.bounds.json),
                            ("target_bounds", $0.targetBounds.json)
                        ])
                    })),
                    ("skipped", skipJSON()),
                    ("ms", .int(ms))
                ]
                if keepFocus, let of = origFocused { fields.append(("kept_focus_wid", .int(Int(of.wid)))) }
                emit(.obj(fields))
            } else if dryRun {
                say("[dry-run] Dynamic tile '\(layoutName)' (\(gridRows)x\(gridCols)) for \(eligible.count) window(s) on Display [\(targetDisp.index)] \(targetDisp.name): would move \(toChange.count), unchanged \(unchanged.count), skipped \(skipped.count)")
            } else {
                say("All \(unchanged.count) matched window(s) are already tiled '\(layoutName)' (\(gridRows)x\(gridCols))")
            }
            return
        }

        requireAX("tile windows")
        var tiledJSON: [JSON] = []
        var unconfirmed: [WindowEntry] = []
        for p in plans {
            guard let axWin = findAXWindow(pid: p.win.pid, wid: p.win.wid, title: p.win.title) else {
                skipped.append((p.win, "no_ax_handle")); continue
            }
            if axBool(axWin, "AXFullScreen") == true { skipped.append((p.win, "fullscreen")); continue }
            if !p.alreadyThere {
                if !axIsSettable(axWin, kAXSizeAttribute) || !axIsSettable(axWin, kAXPositionAttribute) {
                    skipped.append((p.win, "not_resizable")); continue
                }
                let pt = CGPoint(x: p.targetBounds.x, y: p.targetBounds.y)
                let sz = CGSize(width: p.targetBounds.width, height: p.targetBounds.height)
                _ = setAXPoint(axWin, pt); _ = setAXSize(axWin, sz); _ = setAXPoint(axWin, pt); _ = setAXSize(axWin, sz)
            }
            if raiseWin {
                if let app = NSRunningApplication(processIdentifier: p.win.pid) {
                    if app.isHidden { _ = app.unhide() }
                    _ = activateApp(app)
                }
                _ = AXUIElementSetAttributeValue(axWin, kAXMainAttribute as CFString, kCFBooleanTrue)
                _ = AXUIElementPerformAction(axWin, kAXRaiseAction as CFString)
            }
            if p.alreadyThere { continue }

            let deadline = Date().addingTimeInterval(timeout)
            var actual = p.win.bounds
            var ok = false
            while true {
                if let b = currentWindowInfo(wid: p.win.wid).bounds ?? axBounds(axWin) {
                    actual = b
                    if b.roughlyEquals(p.targetBounds, tolerance: 20.0) { ok = true; break }
                }
                if Date() >= deadline { break }
                usleep(35_000)
            }
            if ok {
                tiledJSON.append(.obj([
                    ("slot", .int(p.slot)),
                    ("wid", .int(Int(p.win.wid))),
                    ("app", .str(p.win.app)),
                    ("was_bounds", p.win.bounds.json),
                    ("now_bounds", actual.json)
                ]))
            } else {
                unconfirmed.append(p.win)
            }
        }

        // Restore original focused window if --keep-focus was requested
        if keepFocus, let of = origFocused {
            if let axOrig = findAXWindow(pid: of.pid, wid: of.wid, title: of.title) {
                if let app = NSRunningApplication(processIdentifier: of.pid) {
                    if app.isHidden { _ = app.unhide() }
                    _ = activateApp(app)
                }
                _ = AXUIElementSetAttributeValue(axOrig, kAXMainAttribute as CFString, kCFBooleanTrue)
                _ = AXUIElementSetAttributeValue(axOrig, kAXFocusedAttribute as CFString, kCFBooleanTrue)
                _ = AXUIElementPerformAction(axOrig, kAXRaiseAction as CFString)
            }
        }

        let ms = msSince(t0)
        if !unconfirmed.isEmpty {
            fail("\(unconfirmed.count) window(s) did not confirm dynamic tile '\(layoutName)' within \(String(format: "%.1f", timeout))s",
                 code: ExitCode.unconfirmed, extra: [("batch", .bool(true)), ("unconfirmed", .arr(unconfirmed.map(\.json))), ("ms", .int(ms))])
        }
        if jsonMode {
            var fields: [(String, JSON)] = [
                ("success", .bool(true)),
                ("batch", .bool(true)),
                ("layout_kind", .str("dynamic")),
                ("changed", .bool(!tiledJSON.isEmpty)),
                ("dry_run", .bool(false)),
                ("preset", .str(layoutName)),
                ("grid", .obj([("rows", .int(gridRows)), ("cols", .int(gridCols))])),
                ("display", targetDisp.stubJSON),
                ("matched", .int(eligible.count)),
                ("changed_count", .int(tiledJSON.count)),
                ("unchanged_count", .int(unchanged.count)),
                ("skipped_count", .int(skipped.count)),
                ("windows", .arr(tiledJSON)),
                ("skipped", skipJSON()),
                ("ms", .int(ms))
            ]
            if keepFocus, let of = origFocused { fields.append(("kept_focus_wid", .int(Int(of.wid)))) }
            emit(.obj(fields))
        } else {
            say("Tiled \(tiledJSON.count) window(s) -> \(layoutName) (\(gridRows)x\(gridCols), unchanged: \(unchanged.count), skipped: \(skipped.count), \(ms)ms)")
        }
        return
    }

    let preset = staticPreset!
    let isBatch = hasSelectorFlags || forceRegex || isBatchQuery(winQuery, forceRegex: forceRegex)
    if isBatch {
        let (allWinsNow, _) = collectWindows(includeAll: false)
        let origFocused = keepFocus ? currentFocusedWindowEntry(in: allWinsNow) : nil
        var (matched, displays) = resolveOrderedTileWindows(
            selectors: selectors, positionalQuery: winQuery, titleFilter: titleFilter,
            selectAll: selectAll, forceRegex: forceRegex, onscreenOnly: explicitOnscreen
        )
        if let lim = limitCount, matched.count > lim {
            matched = Array(matched.prefix(lim))
        }
        guard !matched.isEmpty else {
            fail("no windows matched selector", code: ExitCode.failed)
        }
        struct Plan {
            let win: WindowEntry
            let disp: DisplayInfo
            let targetBounds: RectBox
            let alreadyThere: Bool
        }
        var plans: [Plan] = []
        var skipped: [(WindowEntry, String)] = []
        for win in matched {
            if win.fullscreen == true {
                skipped.append((win, "fullscreen")); continue
            }
            let disp: DisplayInfo
            if let dq = displayQuery {
                disp = resolveDisplay(dq, in: displays)
            } else if let cur = displays.first(where: { $0.uuid == win.displayUUID }) ?? displays.first {
                disp = cur
            } else {
                fail("no online displays found", code: ExitCode.failed)
            }
            let tb = computeTileBounds(preset: preset, visibleFrame: disp.visibleFrame, current: win.bounds, gap: gap)
            plans.append(Plan(win: win, disp: disp, targetBounds: tb, alreadyThere: win.bounds.roughlyEquals(tb, tolerance: 2.0)))
        }
        let toChange = plans.filter { !$0.alreadyThere }
        let unchanged = plans.filter { $0.alreadyThere }
        func skipJSON() -> JSON {
            .arr(skipped.map { (w, r) in .obj([("wid", .int(Int(w.wid))), ("app", .str(w.app)), ("reason", .str(r))]) })
        }
        if toChange.isEmpty && unchanged.isEmpty {
            fail("all \(skipped.count) matched window(s) were ineligible to tile", code: ExitCode.refused, extra: [("skipped", skipJSON())])
        }
        if dryRun || toChange.isEmpty {
            let ms = msSince(t0)
            if jsonMode {
                emit(.obj([
                    ("success", .bool(true)),
                    ("batch", .bool(true)),
                    ("changed", .bool(!toChange.isEmpty)),
                    ("dry_run", .bool(dryRun)),
                    ("preset", .str(preset)),
                    ("matched", .int(matched.count)),
                    ("changed_count", .int(toChange.count)),
                    ("unchanged_count", .int(unchanged.count)),
                    ("skipped_count", .int(skipped.count)),
                    ("windows", .arr(toChange.map { .obj([("wid", .int(Int($0.win.wid))), ("app", .str($0.win.app)), ("was_bounds", $0.win.bounds.json), ("target_bounds", $0.targetBounds.json)]) })),
                    ("skipped", skipJSON()),
                    ("ms", .int(ms))
                ]))
            } else if dryRun {
                say("[dry-run] Matched \(matched.count) window(s): would tile \(toChange.count) -> \(preset), unchanged \(unchanged.count), skipped \(skipped.count)")
            } else {
                say("All \(unchanged.count) matched window(s) are already tiled '\(preset)'")
            }
            return
        }
        requireAX("tile windows")
        var tiledJSON: [JSON] = []
        var unconfirmed: [WindowEntry] = []
        for p in toChange {
            guard let axWin = findAXWindow(pid: p.win.pid, wid: p.win.wid, title: p.win.title) else {
                skipped.append((p.win, "no_ax_handle")); continue
            }
            if axBool(axWin, "AXFullScreen") == true { skipped.append((p.win, "fullscreen")); continue }
            if !axIsSettable(axWin, kAXSizeAttribute) || !axIsSettable(axWin, kAXPositionAttribute) {
                skipped.append((p.win, "not_resizable")); continue
            }
            let pt = CGPoint(x: p.targetBounds.x, y: p.targetBounds.y)
            let sz = CGSize(width: p.targetBounds.width, height: p.targetBounds.height)
            _ = setAXPoint(axWin, pt); _ = setAXSize(axWin, sz); _ = setAXPoint(axWin, pt); _ = setAXSize(axWin, sz)
            if raiseWin {
                if let app = NSRunningApplication(processIdentifier: p.win.pid) {
                    if app.isHidden { _ = app.unhide() }
                    _ = activateApp(app)
                }
                _ = AXUIElementSetAttributeValue(axWin, kAXMainAttribute as CFString, kCFBooleanTrue)
                _ = AXUIElementPerformAction(axWin, kAXRaiseAction as CFString)
            }
            let deadline = Date().addingTimeInterval(timeout)
            var actual = p.win.bounds
            var ok = false
            while true {
                if let b = currentWindowInfo(wid: p.win.wid).bounds ?? axBounds(axWin) {
                    actual = b
                    if b.roughlyEquals(p.targetBounds, tolerance: 20.0) { ok = true; break }
                }
                if Date() >= deadline { break }
                usleep(35_000)
            }
            if ok {
                tiledJSON.append(.obj([("wid", .int(Int(p.win.wid))), ("app", .str(p.win.app)), ("was_bounds", p.win.bounds.json), ("now_bounds", actual.json)]))
            } else {
                unconfirmed.append(p.win)
            }
        }
        if keepFocus, let of = origFocused, let axOrig = findAXWindow(pid: of.pid, wid: of.wid, title: of.title) {
            if let app = NSRunningApplication(processIdentifier: of.pid) { _ = activateApp(app) }
            _ = AXUIElementSetAttributeValue(axOrig, kAXMainAttribute as CFString, kCFBooleanTrue)
            _ = AXUIElementSetAttributeValue(axOrig, kAXFocusedAttribute as CFString, kCFBooleanTrue)
            _ = AXUIElementPerformAction(axOrig, kAXRaiseAction as CFString)
        }
        let ms = msSince(t0)
        if !unconfirmed.isEmpty {
            fail("\(unconfirmed.count) window(s) did not confirm tile '\(preset)' within \(String(format: "%.1f", timeout))s",
                 code: ExitCode.unconfirmed, extra: [("batch", .bool(true)), ("unconfirmed", .arr(unconfirmed.map(\.json))), ("ms", .int(ms))])
        }
        if jsonMode {
            emit(.obj([
                ("success", .bool(true)),
                ("batch", .bool(true)),
                ("changed", .bool(!tiledJSON.isEmpty)),
                ("dry_run", .bool(false)),
                ("preset", .str(preset)),
                ("matched", .int(matched.count)),
                ("changed_count", .int(tiledJSON.count)),
                ("unchanged_count", .int(unchanged.count)),
                ("skipped_count", .int(skipped.count)),
                ("windows", .arr(tiledJSON)),
                ("skipped", skipJSON()),
                ("ms", .int(ms))
            ]))
        } else {
            say("Tiled \(tiledJSON.count) window(s) -> \(preset) (unchanged: \(unchanged.count), skipped: \(skipped.count), \(ms)ms)")
        }
        return
    }

    let (win, displays) = resolveWindow(winQuery!, titleFilter: titleFilter, forceRegex: forceRegex)
    let disp: DisplayInfo
    if let dq = displayQuery {
        disp = resolveDisplay(dq, in: displays)
    } else if let cur = displays.first(where: { $0.uuid == win.displayUUID }) ?? displays.first {
        disp = cur
    } else {
        fail("no online displays found", code: ExitCode.failed)
    }

    let targetBounds = computeTileBounds(preset: preset, visibleFrame: disp.visibleFrame, current: win.bounds, gap: gap)

    if win.bounds.roughlyEquals(targetBounds, tolerance: 2.0) {
        let ms = msSince(t0)
        if jsonMode {
            emit(.obj([
                ("success", .bool(true)),
                ("changed", .bool(false)),
                ("dry_run", .bool(dryRun)),
                ("preset", .str(preset)),
                ("window", win.json),
                ("display", disp.stubJSON),
                ("was_bounds", win.bounds.json),
                ("now_bounds", win.bounds.json),
                ("ms", .int(ms))
            ]))
        } else {
            say("\(win.label) is already tiled '\(preset)' (\(win.bounds.shortDesc))")
        }
        return
    }

    if dryRun {
        let ms = msSince(t0)
        if jsonMode {
            emit(.obj([
                ("success", .bool(true)),
                ("changed", .bool(true)),
                ("dry_run", .bool(true)),
                ("preset", .str(preset)),
                ("window", win.json),
                ("display", disp.stubJSON),
                ("was_bounds", win.bounds.json),
                ("target_bounds", targetBounds.json),
                ("ms", .int(ms))
            ]))
        } else {
            say("[dry-run] Would tile \(win.label) -> \(preset) on Display [\(disp.index)] \(disp.name) (\(targetBounds.shortDesc))")
        }
        return
    }

    let res = applyWindowGeometry(win: win, targetBounds: targetBounds, movePosition: true,
                                  raiseWindow: raiseWin, timeout: timeout)

    if jsonMode {
        emit(.obj([
            ("success", .bool(true)),
            ("changed", .bool(res.changed)),
            ("dry_run", .bool(false)),
            ("preset", .str(preset)),
            ("window", win.json),
            ("display", disp.stubJSON),
            ("was_bounds", win.bounds.json),
            ("now_bounds", res.confirmedBounds.json),
            ("ms", .int(res.ms))
        ]))
    } else if !res.changed {
        say("\(win.label) remained at \(res.confirmedBounds.shortDesc)")
    } else {
        say("Tiled \(win.label) -> \(preset) on Display [\(disp.index)] \(disp.name) (\(res.confirmedBounds.shortDesc), \(res.ms)ms)")
    }
}

// MARK: - Subcommand: Watch

func cmdWatch(_ args: [String]) {
    helpTopic = "watch"
    var appFilter: String? = nil
    var forceRegex = false
    var emitInitial = false

    var i = 0
    while i < args.count {
        let a = args[i]
        switch a {
        case "-a", "--app":
            i += 1
            guard i < args.count else { fail("--app requires a value", code: ExitCode.usage) }
            appFilter = args[i]
        case "--regex":
            forceRegex = true
        case "--initial":
            emitInitial = true
        default:
            if a.hasPrefix("-") { fail("unknown option '\(a)'", code: ExitCode.usage) }
            fail("unexpected argument '\(a)'", code: ExitCode.usage)
        }
        i += 1
    }

    // Line-buffer stdout for live piping
    setvbuf(stdout, nil, _IOLBF, 0)

    let appMatcher = appFilter.map { StringMatcher.compile($0, forceRegex: forceRegex, stripAppSuffix: true) }

    func matches(_ app: NSRunningApplication) -> Bool {
        guard let m = appMatcher else { return true }
        return m.matches(app.localizedName ?? "") || (app.bundleIdentifier.map { m.matches($0) } ?? false)
    }

    func emitEvent(_ event: String, app: NSRunningApplication) {
        guard matches(app) else { return }
        let ts = nowISO8601()
        let name = app.localizedName ?? "pid:\(app.processIdentifier)"
        let wid = (event == "app_activated") ? topOnscreenWindowID(forPID: app.processIdentifier) : nil
        if jsonMode {
            emit(.obj([
                ("at", .str(ts)),
                ("event", .str(event)),
                ("pid", .int(Int(app.processIdentifier))),
                ("app", .str(name)),
                ("bundle_id", app.bundleIdentifier.map { .str($0) } ?? .null),
                ("hidden", .bool(app.isHidden)),
                ("frontmost", .bool(app.isActive)),
                ("wid", wid.map { .int(Int($0)) } ?? .null)
            ]))
        } else {
            let widPart = wid.map { " [\($0)]" } ?? ""
            say("\(ts)  \(event)  \(name) (pid \(app.processIdentifier))\(widPart)")
        }
    }

    if emitInitial, let front = NSWorkspace.shared.frontmostApplication {
        emitEvent("initial", app: front)
    }

    signal(SIGINT, SIG_IGN)
    signal(SIGTERM, SIG_IGN)
    let sigInt = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
    let sigTerm = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .main)
    sigInt.setEventHandler { exit(ExitCode.ok) }
    sigTerm.setEventHandler { exit(ExitCode.ok) }
    sigInt.resume()
    sigTerm.resume()

    let nc = NSWorkspace.shared.notificationCenter
    let bindings: [(NSNotification.Name, String)] = [
        (NSWorkspace.didActivateApplicationNotification, "app_activated"),
        (NSWorkspace.didLaunchApplicationNotification, "app_launched"),
        (NSWorkspace.didTerminateApplicationNotification, "app_terminated"),
        (NSWorkspace.didHideApplicationNotification, "app_hidden"),
        (NSWorkspace.didUnhideApplicationNotification, "app_unhidden")
    ]
    var tokens: [NSObjectProtocol] = []
    for (notifName, eventName) in bindings {
        let tok = nc.addObserver(forName: notifName, object: nil, queue: .main) { note in
            if let app = note.userInfo?[NSWorkspace.applicationUserInfoKey] as? NSRunningApplication {
                emitEvent(eventName, app: app)
            }
        }
        tokens.append(tok)
    }
    _ = tokens

    vlog("watching NSWorkspace app lifecycle & focus events (Ctrl-C to stop)")
    RunLoop.main.run()
}

// MARK: - Help Documentation

func printGlobalHelp() {
    print("""
\(TOOL_NAME) - native macOS per-window & per-application Accessibility CLI

Usage:
  \(TOOL_NAME) <command> [options]

Commands:
  running      List running GUI apps with PID, bundle ID, hidden/frontmost, and window count (aliases: apps, ps)
  list         List windows with wid, app, title, bounds, and display (aliases: ls, windows)
  tree         Hierarchical visual/JSON tree of apps, displays, and windows (-L, --limit, --group)
  front        Show the frontmost application and focused window (aliases: current, focused)
  raise        Bring an application or window to front (alias: activate)
  focus        Focus a specific window via Accessibility
  minimize     Minimize a window (alias: min)
  unminimize   Restore a minimized window (aliases: unmin, restore)
  close        Close a window cleanly via its close button
  hide         Hide a running application
  unhide       Unhide a hidden application (alias: show)
  quit         Quit a running application cleanly (with safety guards)
  resize       Resize a window to <WxH> (points or display %)
  tile         Snap window(s) to presets or dynamically tile (grid, grid:RxC, columns, tri-column, rows, main-left)
  watch        Stream live app focus and lifecycle events (NDJSON with -j)
  version      Show tool and suite version provenance
  help         Show help for a command

Global Options:
  -j, --json      Machine-readable single-line JSON on stdout (NDJSON for watch)
  -v, --verbose   Emit Accessibility/CoreGraphics timings and diagnostics to stderr
  -q, --quiet     Suppress non-essential stdout text
  -V, --version   Show tool and suite version provenance
  -h, --help      Show help (use '<command> --help' for subcommand details)

Key Selectors & Subcommand Flags:
  batch / group   '*' | all | --all, globs ('Term*'), regex ('/A|B/', re:<expr>, --regex), -a/--app <pat|current>
  tile dynamic    repeatable -a/--app & -w/--window, --limit <N>, --gap <pt>, --keep-focus, --focused-first
  safety guards   batch close/quit, protected system apps, and quit --kill require --force (exit 3)

Exit Codes:
  0  Success / verified
  1  Failed (missing Accessibility permission, target not found, runtime error)
  2  Usage error (missing arguments, invalid option, ambiguous target)
  3  Refused (safety guard tripped without --force, or fullscreen/unresizable window)
  4  Unconfirmed / timed out (state never read back within --timeout)
  128+N  Terminated by signal N

Examples:
  \(TOOL_NAME) running -j
  \(TOOL_NAME) front
  \(TOOL_NAME) raise Spotify
  \(TOOL_NAME) focus 12345
  \(TOOL_NAME) tile left
  \(TOOL_NAME) tile --app current grid --limit 4 --gap 8 --raise --keep-focus
  \(TOOL_NAME) tile --app Safari --app Firefox --window 123 --gap 0
  \(TOOL_NAME) tile --app current tri-column --limit 3 --raise --keep-focus
  \(TOOL_NAME) resize front 1280x800 --center
  \(TOOL_NAME) minimize --app current
  \(TOOL_NAME) hide "/Slack|Messages/"
  \(TOOL_NAME) watch -j | jq --unbuffered -r '.app'
""")
}

func printCommandHelp(_ cmd: String) {
    switch cmd {
    case "running", "apps", "ps":
        print("""
Usage: \(TOOL_NAME) running [options]

List running GUI applications with PID, bundle ID, frontmost/hidden state, and window counts.

Options:
  --all                Include accessory/menu-bar and background apps
  --hidden             Show only hidden applications
  -a, --app <filter>   Filter by application name or bundle ID substring
  -j, --json           Single-line JSON output
  -v, --verbose        Diagnostics on stderr
  -q, --quiet          Suppress stdout text

Examples:
  \(TOOL_NAME) running
  \(TOOL_NAME) running --hidden -j
  \(TOOL_NAME) running -a Safari -j
""")
    case "tree":
        print("""
Usage: \(TOOL_NAME) tree [app-pattern] [options]

Render a bounded, pager-friendly visual or JSON tree of running apps and their windows
(or displays -> apps -> windows with --group display).

Options:
  -a, --app <pattern>   Filter apps/windows (supports current, globs, /regex/)
  --title <pattern>     Filter windows by title (globs, /regex/)
  -d, --display <q>     Filter by display index, name, or UUID
  --group <app|display> Group by app (default) or display
  -L, --depth <n>       Max tree depth (0 = unlimited; default: 2 app / 3 display)
  -n, --limit <n>       Max children per node (default: 25, 0 = unlimited)
  --max-nodes <n>       Total node budget cap (default: 500, 0 = unlimited)
  --onscreen            Only onscreen windows
  --minimized           Only minimized windows (requires Accessibility)
  --all-apps            Include running GUI apps with 0 windows
  --all-windows         Include offscreen/system utility windows
  --ascii               Use plain ASCII connectors instead of UTF-8 box drawing
  --regex               Treat pattern filters as regular expressions
  -q, --quiet           Flat path lines (App/[wid] Title) for grep/fzf/awk
  -j, --json            Uniform recursive JSON tree schema
""")
    case "list", "ls", "windows":
        print("""
Usage: \(TOOL_NAME) list [options]

List windows visible to CoreGraphics (enriched with minimized/fullscreen state when Accessibility is granted).
For cross-Space window coordinates and inactive Spaces, compose with 'spaces-tool windows -j'.

Options:
  -a, --app <filter>     Filter by app name or bundle ID substring
  --title <substr>       Filter by window title substring
  -d, --display <target> Filter by display (index, main, name, UUID)
  --onscreen             Only currently onscreen windows
  --minimized            Only minimized windows (requires Accessibility)
  --all-windows          Include helper/non-layer-0 windows
  -j, --json             Single-line JSON output
  -v, --verbose          Diagnostics on stderr

Examples:
  \(TOOL_NAME) list --onscreen
  \(TOOL_NAME) list -a Firefox -j | jq -r '.windows[0].wid'
""")
    case "front", "current", "focused":
        print("""
Usage: \(TOOL_NAME) front [options]

Show the currently frontmost application and its focused/frontmost window.

Options:
  -j, --json       Single-line JSON output
  -v, --verbose    Diagnostics on stderr
  -q, --quiet      Suppress stdout text

Examples:
  \(TOOL_NAME) front
  \(TOOL_NAME) front -j
""")
    case "raise", "activate":
        print("""
Usage: \(TOOL_NAME) raise <app|wid|pattern> [options]
       \(TOOL_NAME) raise --app <pattern>|--all [options]

Bring one or more applications/windows to the front using NSRunningApplication.activate + AXRaise.
Supports '*', 'all', globs (*, ?), regex (re:<expr>, /<expr>/, --regex), --app, and --all for group operations.

Options:
  -a, --app <pattern>    Batch: raise all windows matching app/bundle ID
  --title <pattern>      Narrow window match by title (string, glob, or regex)
  --all                  Batch: raise all matching targets
  --regex                Treat patterns as regular expressions
  --no-unminimize        Do not deminiaturize if the matched window is minimized
  -t, --timeout <sec>    Read-back timeout in seconds (default 3.0)
  -n, --dry-run          Preview without changing focus
  -j, --json             Single-line JSON output
  -v, --verbose          Diagnostics on stderr
  -q, --quiet            Suppress stdout text

Examples:
  \(TOOL_NAME) raise Spotify
  \(TOOL_NAME) raise 12345
  \(TOOL_NAME) raise --app Terminal
  \(TOOL_NAME) raise Safari --title "*GitHub*" -j
""")
    case "focus":
        print("""
Usage: \(TOOL_NAME) focus <window> [options]

Focus a specific window (<wid>, 'front', or app/title pattern) via Accessibility (AXMain + AXFocused + AXRaise)
and verify focus via read-back.

Options:
  --title <pattern>      Narrow window match by title (string, glob, or regex)
  --regex                Treat window/--title patterns as regular expressions
  -t, --timeout <sec>    Read-back timeout in seconds (default 3.0)
  -n, --dry-run          Preview without changing focus
  -j, --json             Single-line JSON output
  -v, --verbose          Diagnostics on stderr
  -q, --quiet            Suppress stdout text

Examples:
  \(TOOL_NAME) focus 12345
  \(TOOL_NAME) focus Firefox --title "*Docs*"
  \(TOOL_NAME) focus "$(spaces-tool windows --app Terminal -j | jq -r '.windows[0].wid')"
""")
    case "minimize", "min":
        print("""
Usage: \(TOOL_NAME) minimize <window|pattern> [options]
       \(TOOL_NAME) minimize --app <pattern>|--all [options]

Minimize one or more windows via Accessibility and confirm via read-back.
Supports '*', 'all', globs (*, ?), regex (re:<expr>, /<expr>/, --regex), --app, and --all for group ops.
Refuses (exit 3) fullscreen windows in single mode (skips them in batch mode).

Options:
  -a, --app <pattern>    Batch: minimize all windows of matching app(s)
  --title <pattern>      Narrow window match by title (string, glob, or regex)
  --all                  Batch: minimize all matching windows
  --regex                Treat patterns as regular expressions
  -t, --timeout <sec>    Read-back timeout in seconds (default 3.0)
  -n, --dry-run          Preview without minimizing
  -j, --json             Single-line JSON output
  -v, --verbose          Diagnostics on stderr
  -q, --quiet            Suppress stdout text

Examples:
  \(TOOL_NAME) minimize front
  \(TOOL_NAME) minimize --app Safari
  \(TOOL_NAME) minimize "*" --dry-run
""")
    case "unminimize", "unmin", "restore":
        print("""
Usage: \(TOOL_NAME) unminimize <window|pattern> [options]
       \(TOOL_NAME) unminimize --app <pattern>|--all [options]

Restore one or more minimized windows via Accessibility and confirm via read-back.
Supports '*', 'all', globs (*, ?), regex (re:<expr>, /<expr>/, --regex), --app, and --all for group ops.

Options:
  -a, --app <pattern>    Batch: restore all minimized windows of matching app(s)
  --title <pattern>      Narrow window match by title (string, glob, or regex)
  --all                  Batch: restore all matching minimized windows
  --regex                Treat patterns as regular expressions
  --raise                Also raise and activate restored window(s)
  -t, --timeout <sec>    Read-back timeout in seconds (default 3.0)
  -n, --dry-run          Preview without restoring
  -j, --json             Single-line JSON output
  -v, --verbose          Diagnostics on stderr
  -q, --quiet            Suppress stdout text

Examples:
  \(TOOL_NAME) unminimize Safari --raise
  \(TOOL_NAME) unminimize --app Terminal
  \(TOOL_NAME) unminimize all
""")
    case "close":
        print("""
Usage: \(TOOL_NAME) close <window|pattern> [options]
       \(TOOL_NAME) close --app <pattern>|--all --force [options]

Close one or more windows cleanly via their Accessibility close button and verify they disappear.
Any batch/wildcard/regex/--app/--all close requires --force (exit 3 otherwise).
Exits 4 (unconfirmed) if a window stays open (e.g. unsaved changes prompt).

Options:
  -a, --app <pattern>    Batch: close all windows of matching app(s) (requires --force)
  --title <pattern>      Narrow window match by title (string, glob, or regex)
  --all                  Batch: close all matching windows (requires --force)
  --regex                Treat patterns as regular expressions (requires --force)
  -f, --force            Allow closing multiple/wildcard windows
  -t, --timeout <sec>    Read-back timeout in seconds (default 3.0)
  -n, --dry-run          Preview without closing
  -j, --json             Single-line JSON output
  -v, --verbose          Diagnostics on stderr
  -q, --quiet            Suppress stdout text

Examples:
  \(TOOL_NAME) close front
  \(TOOL_NAME) close 12345 -j
  \(TOOL_NAME) close --app TextEdit --force
""")
    case "hide":
        print("""
Usage: \(TOOL_NAME) hide <app|pattern> [options]
       \(TOOL_NAME) hide --app <pattern>|--all [options]

Hide one or more running applications and confirm via read-back.
Supports '*', 'all', globs (*, ?), regex (re:<expr>, /<expr>/, --regex), --app, and --all for group ops.

Options:
  -a, --app <pattern>    Batch: hide all matching applications
  --all                  Batch: hide all regular GUI applications
  --regex                Treat patterns as regular expressions
  -t, --timeout <sec>    Read-back timeout in seconds (default 3.0)
  -n, --dry-run          Preview without hiding
  -j, --json             Single-line JSON output
  -v, --verbose          Diagnostics on stderr
  -q, --quiet            Suppress stdout text

Examples:
  \(TOOL_NAME) hide Slack
  \(TOOL_NAME) hide "/Slack|Discord|Messages/"
  \(TOOL_NAME) hide all
""")
    case "unhide", "show":
        print("""
Usage: \(TOOL_NAME) unhide <app|pattern> [options]
       \(TOOL_NAME) unhide --app <pattern>|--all [options]

Unhide one or more hidden applications and confirm via read-back.
Supports '*', 'all', globs (*, ?), regex (re:<expr>, /<expr>/, --regex), --app, and --all for group ops.

Options:
  -a, --app <pattern>    Batch: unhide all matching applications
  --all                  Batch: unhide all hidden applications
  --regex                Treat patterns as regular expressions
  --raise                Also activate and bring app(s) to front
  -t, --timeout <sec>    Read-back timeout in seconds (default 3.0)
  -n, --dry-run          Preview without unhiding
  -j, --json             Single-line JSON output
  -v, --verbose          Diagnostics on stderr
  -q, --quiet            Suppress stdout text

Examples:
  \(TOOL_NAME) unhide Slack
  \(TOOL_NAME) unhide "*"
  \(TOOL_NAME) unhide all --raise -j
""")
    case "quit":
        print("""
Usage: \(TOOL_NAME) quit <app|pattern> [options]
       \(TOOL_NAME) quit --app <pattern>|--all --force [options]

Cleanly quit one or more running applications via NSRunningApplication.terminate() and verify exit.
Refuses (exit 3) protected system apps (Finder, Dock, etc.), ancestor processes, --kill, or any
batch/wildcard/regex/--app/--all quit without --force.

Options:
  -a, --app <pattern>    Batch: quit all matching applications (requires --force)
  --all                  Batch: quit all non-system/non-ancestor apps (requires --force)
  --regex                Treat patterns as regular expressions (requires --force)
  --kill                 Use forceTerminate() instead of graceful quit (requires --force)
  -f, --force            Override safety guards (system app, ancestor, batch, or --kill)
  -t, --timeout <sec>    Read-back timeout in seconds (default 5.0)
  -n, --dry-run          Preview without quitting
  -j, --json             Single-line JSON output
  -v, --verbose          Diagnostics on stderr
  -q, --quiet            Suppress stdout text

Examples:
  \(TOOL_NAME) quit TextEdit
  \(TOOL_NAME) quit com.apple.Preview -j
  \(TOOL_NAME) quit --app "Text*" --force
""")
    case "resize":
        print("""
Usage: \(TOOL_NAME) resize <window|pattern> <WxH> [options]
       \(TOOL_NAME) resize --app <pattern>|--all <WxH> [options]

Resize one or more windows via Accessibility and verify bounds via read-back.
Size accepts points ('1200x800'), display percentages ('80%x80%'), or partial ('1200x', 'x800').
Supports '*', 'all', globs (*, ?), regex (re:<expr>, /<expr>/, --regex), --app, and --all for group ops.

Options:
  -a, --app <pattern>    Batch: resize all windows of matching app(s)
  --title <pattern>      Narrow window match by title (string, glob, or regex)
  --all                  Batch: resize all matching windows
  --regex                Treat patterns as regular expressions
  --at <X,Y>             Also move window top-left origin to (X, Y)
  --center               Center window on its display after resizing
  -d, --display <target> Reference display for % sizing or --center
  --raise                Raise window(s) after resizing
  -t, --timeout <sec>    Read-back timeout in seconds (default 3.0)
  -n, --dry-run          Preview target bounds without resizing
  -j, --json             Single-line JSON output
  -v, --verbose          Diagnostics on stderr
  -q, --quiet            Suppress stdout text

Examples:
  \(TOOL_NAME) resize front 1280x800 --center
  \(TOOL_NAME) resize --app Terminal 1200x800 --center
  \(TOOL_NAME) resize "*" 80%x80% --center --dry-run
""")
    case "tile":
        print("""
Usage: \(TOOL_NAME) tile [window|pattern] <preset|layout> [options]
       \(TOOL_NAME) tile --app <pattern> [--app <pat>...] [--window <wid>...] [layout] [options]

Snap one or more windows (defaults to 'front') to a layout preset, OR dynamically arrange
an arbitrary/ordered selection of onscreen windows across the display's visible frame
(respecting menu bar and Dock) with read-back verification.

When repeatable --app / --window / --all selectors are passed without a layout argument,
'grid' is used automatically.

Single-Window Presets:
  Halves:    left, right, top, bottom
  Full:      maximize (max, full), center
  Quarters:  top-left (tl), top-right (tr), bottom-left (bl), bottom-right (br)
  Thirds:    left-third, center-third, right-third, left-two-thirds, right-two-thirds

Dynamic Multi-Window Layouts:
  grid                 Auto balanced grid for any N windows (e.g. 4 -> 2x2, 6 -> 3x2)
  grid:<R>x<C>         Explicit R rows by C columns (e.g. grid:2x2, grid:2x3)
  columns (cols)       Side-by-side equal vertical columns for all N windows
  cols:<N>             Fixed N columns (auto rows as needed)
  tri-column (3col)    3 equal vertical columns (shorthand for cols:3)
  rows                 Stacked equal horizontal rows for all N windows
  rows:<N>             Fixed N rows (auto columns as needed)
  main-left / main-right  Master window on half, remaining windows stacked on the other half

Options:
  -a, --app <pattern>    Repeatable (ordered): tile windows of matching app(s) or 'current'
  -w, --window <target>  Repeatable (ordered): include specific wid, 'front', or pattern
  --title <pattern>      Narrow window match by title (string, glob, or regex)
  --all                  Tile all matching windows
  --regex                Treat patterns as regular expressions
  --limit, --max <N>     Tile only the first N matched windows (e.g. --limit 4 grid)
  --onscreen             Restrict static batch presets to onscreen windows only
  --include-offscreen    Include offscreen windows in dynamic multi-window layouts
  -d, --display <target> Tile onto a specific display (index, main, name, UUID)
  --gap <points>         Outer and split padding in points (default 0)
  --raise                Raise tiled window(s) after tiling
  --keep-focus           Restore focus to the originally focused window after tiling
  --focused-first        Place the currently focused window in slot 0 (top-left / main)
  -t, --timeout <sec>    Read-back timeout in seconds (default 3.0)
  -n, --dry-run          Preview target bounds without moving/resizing
  -j, --json             Single-line JSON output
  -v, --verbose          Diagnostics on stderr
  -q, --quiet            Suppress stdout text

Examples:
  \(TOOL_NAME) tile left
  \(TOOL_NAME) tile --app current grid --limit 4 --gap 8 --raise --keep-focus
  \(TOOL_NAME) tile --app current tri-column --limit 3 --gap 8 --raise --keep-focus
  \(TOOL_NAME) tile --app Safari --app Firefox --window 123 --gap 0
  \(TOOL_NAME) tile --all grid:2x3 --gap 8 --dry-run -j
  \(TOOL_NAME) tile "/Safari|Firefox/" columns --gap 6
""")
    case "watch":
        print("""
Usage: \(TOOL_NAME) watch [options]

Zero-CPU live stream of NSWorkspace application focus and lifecycle events
(app_activated, app_launched, app_terminated, app_hidden, app_unhidden).
Stdout is line-buffered; exits 0 on Ctrl-C.

Options:
  -a, --app <pattern>  Filter events by app name/bundle ID (string, glob, or regex)
  --regex              Treat --app pattern as a regular expression
  --initial            Emit an initial event for the current frontmost app on startup
  -j, --json           Emit line-delimited JSON (NDJSON)
  -v, --verbose        Diagnostics on stderr
  -q, --quiet          Suppress stdout text

Examples:
  \(TOOL_NAME) watch
  \(TOOL_NAME) watch -a "/Zoom|FaceTime/" -j
""")
    default:
        printGlobalHelp()
    }
}

// MARK: - Argument Parsing & Entrypoint

func emitVersion() -> Never {
    if jsonMode {
        emit(.obj([
            ("name", .str(TOOL_NAME)),
            ("version", .str(TOOL_VERSION)),
            ("suite", .str(SUITE_NAME)),
            ("suite_version", .str(BUILD_SUITE_VERSION)),
            ("commit", .str(BUILD_COMMIT)),
            ("dirty", .bool(BUILD_DIRTY)),
            ("built_at", .str(BUILD_UTC))
        ]))
    } else {
        print(versionString())
    }
    exit(ExitCode.ok)
}

func main() {
    let rawArgs = Array(CommandLine.arguments.dropFirst())
    if rawArgs.isEmpty {
        printGlobalHelp()
        exit(ExitCode.usage)
    }

    var cleaned: [String] = []
    var wantHelp = false
    var wantVersion = false
    var afterDoubleDash = false

    for arg in rawArgs {
        if afterDoubleDash {
            cleaned.append(arg)
            continue
        }
        if arg == "--" {
            afterDoubleDash = true
            cleaned.append(arg)
            continue
        }
        switch arg {
        case "-j", "--json":
            jsonMode = true
        case "-v", "--verbose":
            verboseMode = true
        case "-q", "--quiet":
            quietMode = true
        case "-h", "--help":
            wantHelp = true
        case "-V", "--version":
            wantVersion = true
        case "-jv", "-vj":
            jsonMode = true; verboseMode = true
        case "-jq", "-qj":
            jsonMode = true; quietMode = true
        default:
            cleaned.append(arg)
        }
    }

    if wantVersion { emitVersion() }

    if wantHelp {
        if let first = cleaned.first, !first.hasPrefix("-") {
            printCommandHelp(first.lowercased())
        } else {
            printGlobalHelp()
        }
        exit(ExitCode.ok)
    }

    guard let cmd = cleaned.first?.lowercased() else {
        printGlobalHelp()
        exit(ExitCode.usage)
    }

    let rest = Array(cleaned.dropFirst())

    switch cmd {
    case "version":
        emitVersion()
    case "help":
        if let sub = rest.first {
            printCommandHelp(sub.lowercased())
        } else {
            printGlobalHelp()
        }
        exit(ExitCode.ok)
    case "running", "apps", "ps":
        cmdRunning(rest)
    case "list", "ls", "windows":
        cmdList(rest)
    case "tree":
        cmdTree(rest)
    case "front", "current", "focused":
        cmdFront(rest)
    case "raise", "activate":
        cmdRaise(rest)
    case "focus":
        cmdFocus(rest)
    case "minimize", "min":
        cmdMinimize(rest, unminimize: false)
    case "unminimize", "unmin", "restore":
        cmdMinimize(rest, unminimize: true)
    case "close":
        cmdClose(rest)
    case "hide":
        cmdHide(rest, unhide: false)
    case "unhide", "show":
        cmdHide(rest, unhide: true)
    case "quit":
        cmdQuit(rest)
    case "resize":
        cmdResize(rest)
    case "tile":
        cmdTile(rest)
    case "watch":
        cmdWatch(rest)
    default:
        if cmd.hasPrefix("-") {
            fail("unknown option '\(cmd)'", code: ExitCode.usage)
        }
        fail("unknown command '\(cmd)'. Available: running, list, front, raise, focus, minimize, unminimize, close, hide, unhide, quit, resize, tile, watch, version, help", code: ExitCode.usage)
    }
}

main()
