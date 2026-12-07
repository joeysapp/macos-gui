// spaces-tool - native macOS Spaces & multi-display window CLI (SIP-safe).
//
// Commands: list, current, windows, switch, move, open, watch, help.
// -j/--json output is a strict machine-readable contract (single-line JSON, NDJSON for watch).
// Every mutating verb (switch, move, open) performs a read-back transaction: reads state first,
// acts only when needed, reads back from WindowServer/CoreGraphics, and exits 4 if unconfirmed.
// `move --space` moves a window between the Spaces of its display through SkyLight's bridged
// window-management operation (SIP stays on) and reads the window's Space back from SkyLight.

import Foundation
import CoreGraphics
import AppKit
import ApplicationServices
import MachO
import ObjectiveC

let TOOL_NAME = "spaces-tool"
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

// MARK: - Private SkyLight & AX SPI Loader (SIP-safe)

final class SkyLight {
    static let shared = SkyLight()

    typealias MainConnectionIDFn = @convention(c) () -> Int32
    typealias CopyManagedDisplaySpacesFn = @convention(c) (Int32) -> CFArray?
    typealias GetActiveSpaceFn = @convention(c) (Int32) -> UInt64
    typealias ManagedDisplayGetCurrentSpaceFn = @convention(c) (Int32, CFString) -> UInt64
    typealias CopyActiveMenuBarDisplayIdentifierFn = @convention(c) (Int32) -> CFString?
    typealias CopyWindowsWithOptionsAndTagsFn = @convention(c) (Int32, UInt32, CFArray, UInt32, UnsafeMutablePointer<UInt64>, UnsafeMutablePointer<UInt64>) -> CFArray?
    typealias CopySpacesForWindowsFn = @convention(c) (Int32, Int32, CFArray) -> CFArray?
    typealias AXUIElementGetWindowFn = @convention(c) (AXUIElement, UnsafeMutablePointer<CGWindowID>) -> AXError
    typealias GetSymbolicHotKeyValueFn = @convention(c) (Int32, UnsafeMutablePointer<UInt16>, UnsafeMutablePointer<UInt16>, UnsafeMutablePointer<UInt32>) -> Int32
    typealias IsSymbolicHotKeyEnabledFn = @convention(c) (Int32) -> Bool

    let cid: Int32
    private let copyManagedDisplaySpacesFn: CopyManagedDisplaySpacesFn?
    private let getActiveSpaceFn: GetActiveSpaceFn?
    private let managedDisplayGetCurrentSpaceFn: ManagedDisplayGetCurrentSpaceFn?
    private let copyActiveMenuBarDisplayFn: CopyActiveMenuBarDisplayIdentifierFn?
    private let copyWindowsWithOptionsAndTagsFn: CopyWindowsWithOptionsAndTagsFn?
    private let copySpacesForWindowsFn: CopySpacesForWindowsFn?
    private let axGetWindowFn: AXUIElementGetWindowFn?
    private let getSymbolicHotKeyValueFn: GetSymbolicHotKeyValueFn?
    private let isSymbolicHotKeyEnabledFn: IsSymbolicHotKeyEnabledFn?

    private init() {
        let sl = dlopen("/System/Library/PrivateFrameworks/SkyLight.framework/SkyLight", RTLD_LAZY)
        let cg = dlopen("/System/Library/Frameworks/CoreGraphics.framework/CoreGraphics", RTLD_LAZY)
        let appSrv = dlopen("/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices", RTLD_LAZY)

        if let sl = sl, let pConn = dlsym(sl, "SLSMainConnectionID") {
            let fn = unsafeBitCast(pConn, to: MainConnectionIDFn.self)
            self.cid = fn()
        } else {
            self.cid = 0
        }

        func load<T>(_ handle: UnsafeMutableRawPointer?, _ name: String, as type: T.Type) -> T? {
            guard let h = handle, let sym = dlsym(h, name) else { return nil }
            return unsafeBitCast(sym, to: type)
        }

        self.copyManagedDisplaySpacesFn = load(sl, "SLSCopyManagedDisplaySpaces", as: CopyManagedDisplaySpacesFn.self)
        self.getActiveSpaceFn = load(sl, "SLSGetActiveSpace", as: GetActiveSpaceFn.self)
        self.managedDisplayGetCurrentSpaceFn = load(sl, "SLSManagedDisplayGetCurrentSpace", as: ManagedDisplayGetCurrentSpaceFn.self)
        self.copyActiveMenuBarDisplayFn = load(sl, "SLSCopyActiveMenuBarDisplayIdentifier", as: CopyActiveMenuBarDisplayIdentifierFn.self)
        self.copyWindowsWithOptionsAndTagsFn = load(sl, "SLSCopyWindowsWithOptionsAndTags", as: CopyWindowsWithOptionsAndTagsFn.self)
        self.copySpacesForWindowsFn = load(sl, "SLSCopySpacesForWindows", as: CopySpacesForWindowsFn.self)
        self.axGetWindowFn = load(appSrv, "_AXUIElementGetWindow", as: AXUIElementGetWindowFn.self)
        self.getSymbolicHotKeyValueFn = load(cg, "CGSGetSymbolicHotKeyValue", as: GetSymbolicHotKeyValueFn.self)
            ?? load(sl, "SLSGetSymbolicHotKeyValue", as: GetSymbolicHotKeyValueFn.self)
        self.isSymbolicHotKeyEnabledFn = load(cg, "CGSIsSymbolicHotKeyEnabled", as: IsSymbolicHotKeyEnabledFn.self)
            ?? load(sl, "SLSIsSymbolicHotKeyEnabled", as: IsSymbolicHotKeyEnabledFn.self)
    }

    var available: Bool {
        cid != 0 && copyManagedDisplaySpacesFn != nil && getActiveSpaceFn != nil
    }

    func managedDisplaySpaces() -> [[String: Any]] {
        guard let fn = copyManagedDisplaySpacesFn, let arr = fn(cid) as? [[String: Any]] else { return [] }
        return arr
    }

    func activeSpaceID() -> UInt64 {
        getActiveSpaceFn?(cid) ?? 0
    }

    func currentSpaceID(forDisplayUUID uuid: String) -> UInt64 {
        managedDisplayGetCurrentSpaceFn?(cid, uuid as CFString) ?? 0
    }

    func activeMenuBarDisplayUUID() -> String? {
        copyActiveMenuBarDisplayFn?(cid) as String?
    }

    func windowIDs(inSpace spaceID: UInt64) -> [UInt32] {
        guard let fn = copyWindowsWithOptionsAndTagsFn else { return [] }
        var setTags: UInt64 = 0
        var clearTags: UInt64 = 0
        let arr = [NSNumber(value: spaceID)] as CFArray
        return fn(cid, 0, arr, 0x2, &setTags, &clearTags) as? [UInt32] ?? []
    }

    func spaceIDs(forWindow wid: UInt32) -> [UInt64] {
        guard let fn = copySpacesForWindowsFn else { return [] }
        let arr = [NSNumber(value: wid)] as CFArray
        return fn(cid, 0x7, arr) as? [UInt64] ?? []
    }

    func windowID(for element: AXUIElement) -> CGWindowID? {
        guard let fn = axGetWindowFn else { return nil }
        var wid: CGWindowID = 0
        let err = fn(element, &wid)
        return err == .success ? wid : nil
    }

    func symbolicHotKey(id: Int) -> (keyCode: CGKeyCode, modifiers: UInt64, enabled: Bool)? {
        guard let getVal = getSymbolicHotKeyValueFn, let isEn = isSymbolicHotKeyEnabledFn else { return nil }
        var keyEq: UInt16 = 0
        var vk: UInt16 = 0
        var mod: UInt32 = 0
        let err = getVal(Int32(id), &keyEq, &vk, &mod)
        guard err == 0 else { return nil }
        return (keyCode: CGKeyCode(vk), modifiers: UInt64(mod), enabled: isEn(Int32(id)))
    }

    // MARK: Window -> Space (SIP-safe)
    //
    // SLSMoveWindowsToManagedSpace is gated under SIP, and yabai's macOS 14.5 compat-ID workaround
    // is dead on macOS 26.3 (SLSSetWindowListWorkspace answers kCGErrorNotImplemented; measured).
    // SkyLight's bridged window-management operations still move any window with SIP on:
    // SLSBridgedMoveWindowsToManagedSpaceOperation, handed to SLSPerformAsynchronousBridged-
    // WindowManagementOperation, a C++ function SkyLight doesn't export (yabai 7.1.25 does the same).

    static let bridgedMoveClass = "SLSBridgedMoveWindowsToManagedSpaceOperation"
    static let bridgedPerformSymbol =
        "__ZL54SLSPerformAsynchronousBridgedWindowManagementOperationP47SLSAsynchronousBridgedWindowManagementOperation"

    typealias BridgedPerformFn = @convention(c) (UnsafeMutableRawPointer) -> Int64

    /// The bridged perform function, found in SkyLight's symbol table on first use (about 10 ms).
    lazy var bridgedPerformFn: BridgedPerformFn? = {
        let t0 = DispatchTime.now().uptimeNanoseconds
        let sym = machoSymbol(image: "/System/Library/PrivateFrameworks/SkyLight.framework/Versions/A/SkyLight",
                              named: SkyLight.bridgedPerformSymbol)
        vlog(String(format: "symbol table lookup for the bridged perform function: %@ in %.1f ms",
                    sym == nil ? "not found" : "found", Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000.0))
        return sym.map { unsafeBitCast($0, to: BridgedPerformFn.self) }
    }()

    /// Why this macOS can't move a window to another Space, or nil when it can.
    var bridgedMoveMissing: String? {
        guard let cls = NSClassFromString(SkyLight.bridgedMoveClass),
              class_getInstanceMethod(cls, NSSelectorFromString("initWithWindows:spaceID:")) != nil else {
            return "SkyLight on this macOS has no \(SkyLight.bridgedMoveClass) (macOS 26.3 has it)"
        }
        guard bridgedPerformFn != nil else {
            return "SkyLight has no SLSPerformAsynchronousBridgedWindowManagementOperation"
        }
        return nil
    }

    /// Hands WindowServer one bridged move of `wids` to `spaceID`; false if the operation couldn't be
    /// built. Nothing answers whether it moved: the caller reads the window's Space back.
    func performBridgedMove(windows wids: [UInt32], toSpace spaceID: UInt64) -> Bool {
        guard bridgedMoveMissing == nil, let perform = bridgedPerformFn,
              let cls = NSClassFromString(SkyLight.bridgedMoveClass), let meta = object_getClass(cls) else { return false }
        typealias AllocFn = @convention(c) (UnsafeRawPointer, Selector) -> UnsafeMutableRawPointer?
        typealias InitFn = @convention(c) (UnsafeMutableRawPointer, Selector, UnsafeRawPointer, UInt64) -> UnsafeMutableRawPointer?
        let allocSel = NSSelectorFromString("alloc")
        let initSel = NSSelectorFromString("initWithWindows:spaceID:")
        guard let allocIMP = class_getMethodImplementation(meta, allocSel),
              let initIMP = class_getMethodImplementation(cls, initSel) else { return false }
        let alloc = unsafeBitCast(allocIMP, to: AllocFn.self)
        let initOp = unsafeBitCast(initIMP, to: InitFn.self)

        // An array of 32-bit CFNumbers, as WindowServer's own callers build it.
        let numbers: [CFNumber] = wids.map { wid in
            var v = Int32(bitPattern: wid)
            return CFNumberCreate(nil, .sInt32Type, &v)
        }
        let list = numbers as CFArray
        let clsPtr = UnsafeRawPointer(Unmanaged.passUnretained(cls as AnyObject).toOpaque())
        guard let raw = alloc(clsPtr, allocSel) else { return false }
        let op: UnsafeMutableRawPointer? = withExtendedLifetime(list) {
            initOp(raw, initSel, UnsafeRawPointer(Unmanaged.passUnretained(list).toOpaque()), spaceID)
        }
        guard let operation = op else { return false }
        _ = perform(operation)
        Unmanaged<AnyObject>.fromOpaque(operation).release()
        return true
    }
}

/// The address of `named` in the loaded image `image`, read from its LC_SYMTAB: unlike dlsym, this
/// finds symbols the image doesn't export (yabai's macho_find_symbol, in Swift).
func machoSymbol(image: String, named target: String) -> UnsafeMutableRawPointer? {
    for i in 0..<_dyld_image_count() {
        guard let name = _dyld_get_image_name(i), String(cString: name) == image,
              let hdrPtr = _dyld_get_image_header(i) else { continue }
        let slide = _dyld_get_image_vmaddr_slide(i)
        let hdr = UnsafeRawPointer(hdrPtr)
        let mh = hdr.loadUnaligned(as: mach_header_64.self)
        guard mh.magic == MH_MAGIC_64 else { return nil }
        var offset = MemoryLayout<mach_header_64>.size
        var linkedit: segment_command_64? = nil
        var symtab: symtab_command? = nil
        for _ in 0..<mh.ncmds {
            let cmd = hdr.loadUnaligned(fromByteOffset: offset, as: load_command.self)
            if cmd.cmd == UInt32(LC_SEGMENT_64) {
                let seg = hdr.loadUnaligned(fromByteOffset: offset, as: segment_command_64.self)
                let segName = withUnsafeBytes(of: seg.segname) { String(decoding: $0.prefix(while: { $0 != 0 }), as: UTF8.self) }
                if segName == SEG_LINKEDIT { linkedit = seg }
            } else if cmd.cmd == UInt32(LC_SYMTAB) {
                symtab = hdr.loadUnaligned(fromByteOffset: offset, as: symtab_command.self)
            }
            offset += Int(cmd.cmdsize)
        }
        guard let le = linkedit, let st = symtab else { return nil }
        let base = Int(le.vmaddr) - Int(le.fileoff) + slide
        guard let strings = UnsafeRawPointer(bitPattern: base + Int(st.stroff)),
              let symbols = UnsafeRawPointer(bitPattern: base + Int(st.symoff)) else { return nil }
        for j in 0..<Int(st.nsyms) {
            let nl = symbols.loadUnaligned(fromByteOffset: j * MemoryLayout<nlist_64>.size, as: nlist_64.self)
            let symName = strings.advanced(by: Int(nl.n_un.n_strx)).assumingMemoryBound(to: CChar.self)
            if strcmp(symName, target) == 0 {
                return UnsafeMutableRawPointer(bitPattern: Int(nl.n_value) + slide)
            }
        }
        return nil
    }
    return nil
}

// MARK: - Data Models

struct RectBox {
    let x: Double
    let y: Double
    let width: Double
    let height: Double

    var center: CGPoint { CGPoint(x: x + width / 2.0, y: y + height / 2.0) }

    func contains(_ p: CGPoint) -> Bool {
        p.x >= x && p.x <= x + width && p.y >= y && p.y <= y + height
    }

    var json: JSON {
        .obj([
            ("x", .num(x)),
            ("y", .num(y)),
            ("width", .num(width)),
            ("height", .num(height))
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
    let bounds: RectBox
    let displayIndex: Int
    let displayUUID: String
    let spaceID: UInt64
    let spaceGlobalIndex: Int
    let spaceDisplayIndex: Int
    let isFrontmostApp: Bool

    var json: JSON {
        .obj([
            ("wid", .int(Int(wid))),
            ("pid", .int(Int(pid))),
            ("app", .str(app)),
            ("bundle_id", bundleId.map { .str($0) } ?? .null),
            ("title", .str(title)),
            ("onscreen", .bool(onscreen)),
            ("frontmost_app", .bool(isFrontmostApp)),
            ("display_index", .int(displayIndex)),
            ("display_uuid", .str(displayUUID)),
            ("space_index", .int(spaceGlobalIndex)),
            ("space_display_index", .int(spaceDisplayIndex)),
            ("space_id", .uint64(spaceID)),
            ("bounds", bounds.json)
        ])
    }
}

struct SpaceEntry {
    let globalIndex: Int       // 1-based across all displays (Mission Control numbering)
    let displayLocalIndex: Int // 1-based within its display
    let id: UInt64
    let uuid: String
    let type: String           // "desktop", "fullscreen", "other"
    let rawType: Int
    let isActive: Bool         // active on its display
    let isFocused: Bool        // globally active space
    let displayIndex: Int
    let displayUUID: String
    let windows: [WindowEntry]

    var stubJSON: JSON {
        .obj([
            ("index", .int(globalIndex)),
            ("display_index", .int(displayLocalIndex)),
            ("id", .uint64(id)),
            ("uuid", .str(uuid)),
            ("type", .str(type)),
            ("display_uuid", .str(displayUUID))
        ])
    }

    func json(includeWindows: Bool) -> JSON {
        var fields: [(String, JSON)] = [
            ("index", .int(globalIndex)),
            ("display_index", .int(displayLocalIndex)),
            ("id", .uint64(id)),
            ("uuid", .str(uuid)),
            ("type", .str(type)),
            ("active", .bool(isActive)),
            ("focused", .bool(isFocused)),
            ("window_count", .int(windows.count))
        ]
        if includeWindows {
            fields.append(("windows", .arr(windows.map(\.json))))
        }
        return .obj(fields)
    }
}

struct DisplayEntry {
    let index: Int
    let id: CGDirectDisplayID
    let uuid: String
    let name: String
    let isMain: Bool
    let isBuiltin: Bool
    let isActiveMenuBar: Bool
    let frame: RectBox        // CG top-left coordinates
    let visibleFrame: RectBox // CG top-left coordinates excluding menu bar & Dock
    let currentSpaceID: UInt64
    let spaces: [SpaceEntry]

    var stubJSON: JSON {
        .obj([
            ("index", .int(index)),
            ("id", .int(Int(id))),
            ("uuid", .str(uuid)),
            ("name", .str(name)),
            ("main", .bool(isMain))
        ])
    }

    func json(includeWindows: Bool) -> JSON {
        .obj([
            ("index", .int(index)),
            ("id", .int(Int(id))),
            ("uuid", .str(uuid)),
            ("name", .str(name)),
            ("main", .bool(isMain)),
            ("builtin", .bool(isBuiltin)),
            ("active_menubar", .bool(isActiveMenuBar)),
            ("current_space_id", .uint64(currentSpaceID)),
            ("space_count", .int(spaces.count)),
            ("frame", frame.json),
            ("visible_frame", visibleFrame.json),
            ("spaces", .arr(spaces.map { $0.json(includeWindows: includeWindows) }))
        ])
    }
}

struct Snapshot {
    let activeSpaceID: UInt64
    let activeDisplayUUID: String?
    let displays: [DisplayEntry]

    var allSpaces: [SpaceEntry] { displays.flatMap(\.spaces) }
    var allWindows: [WindowEntry] { allSpaces.flatMap(\.windows) }
}

// MARK: - Snapshot Builder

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

func displayUUIDString(for id: CGDirectDisplayID) -> String {
    if let cf = CGDisplayCreateUUIDFromDisplayID(id)?.takeRetainedValue(),
       let str = CFUUIDCreateString(nil, cf) as String? {
        return str.uppercased()
    }
    return "DISPLAY-\(id)"
}

func takeSnapshot(includeAllWindows: Bool = false) -> Snapshot {
    let t0 = DispatchTime.now().uptimeNanoseconds
    let sl = SkyLight.shared
    guard sl.available else {
        fail("SkyLight Spaces API unavailable on this macOS version", code: ExitCode.failed)
    }

    // 1. Hardware displays via CoreGraphics + AppKit
    var dCount: UInt32 = 0
    CGGetOnlineDisplayList(0, nil, &dCount)
    var dIDs = [CGDirectDisplayID](repeating: 0, count: Int(dCount))
    if dCount > 0 {
        CGGetOnlineDisplayList(dCount, &dIDs, &dCount)
    }

    // Primary screen height for AppKit bottom-left -> CG top-left conversion
    let primaryHeight: Double = Double(NSScreen.screens.first(where: {
        (($0.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber)?.uint32Value ?? 0) == CGMainDisplayID()
    })?.frame.height ?? CGFloat(CGDisplayPixelsHigh(CGMainDisplayID())))

    var screensByID: [CGDirectDisplayID: NSScreen] = [:]
    for s in NSScreen.screens {
        if let num = (s.deviceDescription[NSDeviceDescriptionKey("NSScreenNumber")] as? NSNumber)?.uint32Value {
            screensByID[num] = s
        }
    }

    struct HWDisplay {
        let index: Int
        let id: CGDirectDisplayID
        let uuid: String
        let name: String
        let isMain: Bool
        let isBuiltin: Bool
        let frame: RectBox
        let visibleFrame: RectBox
    }

    var hwByUUID: [String: HWDisplay] = [:]
    var hwOrdered: [HWDisplay] = []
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
            // Convert AppKit bottom-left origin to CG top-left origin
            let cgY = primaryHeight - Double(vf.origin.y + vf.height)
            visFrame = RectBox(x: Double(vf.origin.x), y: cgY, width: Double(vf.width), height: Double(vf.height))
        } else {
            visFrame = frame
        }
        let hw = HWDisplay(index: idx, id: id, uuid: uuid, name: name, isMain: isMain, isBuiltin: isBuiltin,
                           frame: frame, visibleFrame: visFrame)
        hwByUUID[uuid] = hw
        hwOrdered.append(hw)
    }

    // 2. CGWindowList lookup table (fast metadata for every window)
    let rawCG = CGWindowListCopyWindowInfo([.excludeDesktopElements], kCGNullWindowID) as? [[String: Any]] ?? []
    var cgByWid: [UInt32: [String: Any]] = [:]
    cgByWid.reserveCapacity(rawCG.count)
    for w in rawCG {
        if let wid = w[kCGWindowNumber as String] as? UInt32 {
            cgByWid[wid] = w
        }
    }

    let frontPID = NSWorkspace.shared.frontmostApplication?.processIdentifier ?? -1
    var bundleCache: [Int32: String?] = [:]
    func bundleID(for pid: Int32) -> String? {
        if let cached = bundleCache[pid] { return cached }
        let bid = NSRunningApplication(processIdentifier: pid)?.bundleIdentifier
        bundleCache[pid] = bid
        return bid
    }

    // 3. SkyLight Managed Display Spaces
    let activeSpace = sl.activeSpaceID()
    let activeMenuBarUUID = sl.activeMenuBarDisplayUUID()?.uppercased()
    let rawManaged = sl.managedDisplaySpaces()

    var displays: [DisplayEntry] = []
    var globalSpaceIndex = 0

    for (mIdx, mDisp) in rawManaged.enumerated() {
        let rawUUID = (mDisp["Display Identifier"] as? String ?? "Main").uppercased()
        // When "Main" is returned (older single-display mode), map to main display
        let hw: HWDisplay? = (rawUUID == "MAIN")
            ? hwOrdered.first(where: { $0.isMain }) ?? hwOrdered.first
            : hwByUUID[rawUUID]

        let dispUUID = hw?.uuid ?? rawUUID
        let dispIdx = hw?.index ?? mIdx
        let dispID = hw?.id ?? 0
        let dispName = hw?.name ?? "Display \(dispIdx)"
        let dispIsMain = hw?.isMain ?? (mIdx == 0)
        let dispIsBuiltin = hw?.isBuiltin ?? false
        let dispFrame = hw?.frame ?? RectBox(x: 0, y: 0, width: 0, height: 0)
        let dispVisFrame = hw?.visibleFrame ?? dispFrame

        let curDict = mDisp["Current Space"] as? [String: Any]
        let curSpaceID = (curDict?["ManagedSpaceID"] as? NSNumber)?.uint64Value
            ?? sl.currentSpaceID(forDisplayUUID: dispUUID)

        let rawSpaces = mDisp["Spaces"] as? [[String: Any]] ?? []
        var spaceEntries: [SpaceEntry] = []

        for (localIdx, rs) in rawSpaces.enumerated() {
            globalSpaceIndex += 1
            let sid = (rs["ManagedSpaceID"] as? NSNumber)?.uint64Value ?? 0
            let suuid = (rs["uuid"] as? String) ?? ""
            let rawType = (rs["type"] as? NSNumber)?.intValue ?? 0
            let typeName: String = (rawType == 0) ? "desktop" : (rawType == 4 ? "fullscreen" : "other(\(rawType))")

            let wids = sl.windowIDs(inSpace: sid)
            var wins: [WindowEntry] = []
            var seenWids: Set<UInt32> = []

            for wid in wids {
                guard !seenWids.contains(wid) else { continue }
                seenWids.insert(wid)
                guard let info = cgByWid[wid] else { continue }

                let layer = (info[kCGWindowLayer as String] as? Int) ?? -1
                guard layer == 0 else { continue }

                let owner = (info[kCGWindowOwnerName as String] as? String) ?? ""
                let title = (info[kCGWindowName as String] as? String) ?? ""
                let pid = (info[kCGWindowOwnerPID as String] as? Int32) ?? 0
                let alpha = (info[kCGWindowAlpha as String] as? Double) ?? 1.0
                let onscreen = (info[kCGWindowIsOnscreen as String] as? Bool) ?? false

                let bDict = info[kCGWindowBounds as String] as? [String: Any]
                let bx = (bDict?["X"] as? Double) ?? 0
                let by = (bDict?["Y"] as? Double) ?? 0
                let bw = (bDict?["Width"] as? Double) ?? 0
                let bh = (bDict?["Height"] as? Double) ?? 0

                if !includeAllWindows {
                    if alpha <= 0.01 { continue }
                    if bw <= 1 || bh <= 1 { continue }
                    if ignoredHelperOwners.contains(owner) { continue }
                    // Filter tiny 1-line/empty utility windows with no title from background daemons
                    if title.isEmpty && bw < 50 && bh < 50 { continue }
                }

                wins.append(WindowEntry(
                    wid: wid,
                    pid: pid,
                    app: owner,
                    bundleId: bundleID(for: pid),
                    title: title,
                    layer: layer,
                    alpha: alpha,
                    onscreen: onscreen,
                    bounds: RectBox(x: bx, y: by, width: bw, height: bh),
                    displayIndex: dispIdx,
                    displayUUID: dispUUID,
                    spaceID: sid,
                    spaceGlobalIndex: globalSpaceIndex,
                    spaceDisplayIndex: localIdx + 1,
                    isFrontmostApp: pid == frontPID
                ))
            }

            spaceEntries.append(SpaceEntry(
                globalIndex: globalSpaceIndex,
                displayLocalIndex: localIdx + 1,
                id: sid,
                uuid: suuid,
                type: typeName,
                rawType: rawType,
                isActive: sid == curSpaceID,
                isFocused: sid == activeSpace,
                displayIndex: dispIdx,
                displayUUID: dispUUID,
                windows: wins
            ))
        }

        displays.append(DisplayEntry(
            index: dispIdx,
            id: dispID,
            uuid: dispUUID,
            name: dispName,
            isMain: dispIsMain,
            isBuiltin: dispIsBuiltin,
            isActiveMenuBar: activeMenuBarUUID == nil ? dispIsMain : (dispUUID == activeMenuBarUUID),
            frame: dispFrame,
            visibleFrame: dispVisFrame,
            currentSpaceID: curSpaceID,
            spaces: spaceEntries
        ))
    }

    let elapsedMs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000.0
    vlog(String(format: "snapshot: %d display(s), %d space(s), %d window(s) in %.1f ms",
                displays.count, displays.flatMap(\.spaces).count, displays.flatMap(\.spaces).flatMap(\.windows).count, elapsedMs))

    return Snapshot(activeSpaceID: activeSpace, activeDisplayUUID: activeMenuBarUUID, displays: displays)
}

// MARK: - Persistent State (last space per display)

func stateFilePath() -> URL {
    let base: URL
    if let xdg = procEnv["XDG_STATE_HOME"], !xdg.isEmpty {
        base = URL(fileURLWithPath: xdg)
    } else {
        base = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".local/state")
    }
    return base.appendingPathComponent("macos-gui/spaces_state.json")
}

func loadLastSpaces() -> [String: UInt64] {
    let url = stateFilePath()
    guard let data = try? Data(contentsOf: url),
          let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
          let last = obj["last_space_by_display"] as? [String: NSNumber] else {
        return [:]
    }
    var out: [String: UInt64] = [:]
    for (k, v) in last { out[k] = v.uint64Value }
    return out
}

func saveLastSpace(displayUUID: String, spaceID: UInt64) {
    let url = stateFilePath()
    var map = loadLastSpaces()
    map[displayUUID] = spaceID
    let payload: [String: Any] = [
        "last_space_by_display": map.mapValues { NSNumber(value: $0) },
        "updated_at": nowISO8601()
    ]
    do {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let data = try JSONSerialization.data(withJSONObject: payload, options: [.prettyPrinted, .sortedKeys])
        try data.write(to: url, options: .atomic)
    } catch {
        vlog("could not persist state to \(url.path): \(error.localizedDescription)")
    }
}

// MARK: - Target Resolvers

func resolveDisplay(_ query: String, in snap: Snapshot) -> DisplayEntry {
    let q = query.trimmingCharacters(in: .whitespacesAndNewlines)
    let lower = q.lowercased()

    if lower == "main" || lower == "primary" {
        if let d = snap.displays.first(where: { $0.isMain }) ?? snap.displays.first { return d }
    }
    if lower == "active" || lower == "current" {
        if let d = snap.displays.first(where: { $0.isActiveMenuBar }) ?? snap.displays.first { return d }
    }

    // Exact index or CGDirectDisplayID
    if let num = UInt32(q) {
        if let byIdx = snap.displays.first(where: { UInt32($0.index) == num }) { return byIdx }
        if let byID = snap.displays.first(where: { $0.id == num }) { return byID }
    }

    // UUID exact or prefix
    let upper = q.uppercased()
    let uuidMatches = snap.displays.filter { $0.uuid == upper || $0.uuid.hasPrefix(upper) }
    if uuidMatches.count == 1 { return uuidMatches[0] }

    // Name exact then substring
    if let exact = snap.displays.first(where: { $0.name.lowercased() == lower }) { return exact }
    let subMatches = snap.displays.filter { $0.name.lowercased().contains(lower) }
    if subMatches.count == 1 { return subMatches[0] }
    if subMatches.count > 1 {
        fail("display '\(query)' is ambiguous (\(subMatches.map(\.name).joined(separator: ", ")))", code: ExitCode.usage)
    }

    let available = snap.displays.map { "[\($0.index)] \($0.name) (\($0.uuid))" }.joined(separator: ", ")
    fail("display '\(query)' not found. Online: \(available)", code: ExitCode.failed)
}

func resolveRelativeDisplay(_ query: String, currentDisplayIndex: Int, in snap: Snapshot) -> DisplayEntry {
    let lower = query.lowercased()
    if lower == "next" || lower == "other" {
        guard snap.displays.count > 1 else {
            fail("only 1 display is online; cannot resolve '\(query)'", code: ExitCode.failed)
        }
        let pos = snap.displays.firstIndex(where: { $0.index == currentDisplayIndex }) ?? 0
        return snap.displays[(pos + 1) % snap.displays.count]
    }
    if lower == "prev" || lower == "previous" {
        guard snap.displays.count > 1 else {
            fail("only 1 display is online; cannot resolve '\(query)'", code: ExitCode.failed)
        }
        let pos = snap.displays.firstIndex(where: { $0.index == currentDisplayIndex }) ?? 0
        return snap.displays[(pos - 1 + snap.displays.count) % snap.displays.count]
    }
    return resolveDisplay(query, in: snap)
}

func resolveSpace(_ query: String, displayFilter: DisplayEntry?, in snap: Snapshot) -> (DisplayEntry, SpaceEntry) {
    let q = query.trimmingCharacters(in: .whitespacesAndNewlines)
    let lower = q.lowercased()

    let targetDisp = displayFilter
        ?? snap.displays.first(where: { $0.isActiveMenuBar })
        ?? snap.displays.first(where: { $0.isMain })
        ?? snap.displays.first

    guard let activeDisp = targetDisp else {
        fail("no managed displays found", code: ExitCode.failed)
    }

    // Relative keywords scoped to target display
    if ["next", "right", "prev", "previous", "left", "first", "last-space", "back", "last", "current"].contains(lower) {
        let spaces = activeDisp.spaces
        guard !spaces.isEmpty else { fail("display '\(activeDisp.name)' has no spaces", code: ExitCode.failed) }
        let curIdx = spaces.firstIndex(where: { $0.isActive }) ?? 0

        switch lower {
        case "current":
            return (activeDisp, spaces[curIdx])
        case "first":
            return (activeDisp, spaces[0])
        case "last-space":
            return (activeDisp, spaces[spaces.count - 1])
        case "next", "right":
            guard curIdx + 1 < spaces.count else {
                fail("already on the last space (\(spaces[curIdx].globalIndex)) of '\(activeDisp.name)'", code: ExitCode.refused)
            }
            return (activeDisp, spaces[curIdx + 1])
        case "prev", "previous", "left":
            guard curIdx > 0 else {
                fail("already on the first space (\(spaces[curIdx].globalIndex)) of '\(activeDisp.name)'", code: ExitCode.refused)
            }
            return (activeDisp, spaces[curIdx - 1])
        case "back", "last":
            let saved = loadLastSpaces()
            guard let prevID = saved[activeDisp.uuid],
                  let sp = spaces.first(where: { $0.id == prevID }) else {
                fail("no previous space recorded for display '\(activeDisp.name)'", code: ExitCode.failed)
            }
            return (activeDisp, sp)
        default:
            break
        }
    }

    // Explicit space ID prefix: id:<N>
    if lower.hasPrefix("id:"), let sid = UInt64(q.dropFirst(3)) {
        for d in snap.displays {
            if let sp = d.spaces.first(where: { $0.id == sid }) { return (d, sp) }
        }
        fail("space id \(sid) not found", code: ExitCode.failed)
    }

    // Numeric: 1-based index (per-display if --display specified, else global), or raw Space ID if larger than count
    if let num = UInt64(q) {
        if let d = displayFilter {
            if num >= 1 && Int(num) <= d.spaces.count {
                return (d, d.spaces[Int(num) - 1])
            }
            if let sp = d.spaces.first(where: { $0.id == num }) { return (d, sp) }
            fail("space '\(q)' out of range for '\(d.name)' (1..\(d.spaces.count))", code: ExitCode.failed)
        } else {
            let all = snap.allSpaces
            if num >= 1 && Int(num) <= all.count {
                let sp = all[Int(num) - 1]
                let disp = snap.displays.first(where: { $0.uuid == sp.displayUUID })!
                return (disp, sp)
            }
            for d in snap.displays {
                if let sp = d.spaces.first(where: { $0.id == num }) { return (d, sp) }
            }
            fail("space '\(q)' not found (valid indices: 1..\(all.count))", code: ExitCode.failed)
        }
    }

    // UUID exact or prefix
    let upper = q.uppercased()
    var uuidMatches: [(DisplayEntry, SpaceEntry)] = []
    let searchDisplays = displayFilter.map { [$0] } ?? snap.displays
    for d in searchDisplays {
        for sp in d.spaces {
            if sp.uuid.uppercased() == upper || sp.uuid.uppercased().hasPrefix(upper) {
                uuidMatches.append((d, sp))
            }
        }
    }
    if uuidMatches.count == 1 { return uuidMatches[0] }
    if uuidMatches.count > 1 {
        fail("space UUID prefix '\(q)' matches multiple spaces", code: ExitCode.usage)
    }

    fail("space '\(query)' not found. Use 1-based index, 'next', 'prev', 'back', 'id:<space_id>', or UUID.", code: ExitCode.failed)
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

func deduplicateWindows(_ wins: [WindowEntry]) -> [WindowEntry] {
    var seen: Set<UInt32> = []
    var out: [WindowEntry] = []
    out.reserveCapacity(wins.count)
    for w in wins {
        if seen.insert(w.wid).inserted {
            out.append(w)
        }
    }
    return out
}

func resolveWindow(_ query: String, titleFilter: String?, forceRegex: Bool = false, in snap: Snapshot) -> WindowEntry {
    let q = query.trimmingCharacters(in: .whitespacesAndNewlines)
    let lower = q.lowercased()
    var candidates = snap.allWindows

    if let tf = titleFilter, !tf.isEmpty {
        let tm = StringMatcher.compile(tf, forceRegex: forceRegex)
        candidates = candidates.filter { tm.matches($0.title) }
    }

    if lower == "focused" || lower == "front" || lower == "frontmost" || lower == "current" {
        if let front = candidates.first(where: { $0.onscreen && $0.isFrontmostApp })
            ?? candidates.first(where: { $0.onscreen }) {
            return front
        }
        fail("no onscreen focused window found", code: ExitCode.failed)
    }

    // Numeric window ID
    if !forceRegex, let wid = UInt32(q) {
        if let w = candidates.first(where: { $0.wid == wid }) { return w }
        let fullSnap = takeSnapshot(includeAllWindows: true)
        if let w = fullSnap.allWindows.first(where: { $0.wid == wid }) { return w }
        fail("window id \(wid) not found", code: ExitCode.failed)
    }

    let matcher = StringMatcher.compile(q, forceRegex: forceRegex, stripAppSuffix: true)
    if !matcher.isExplicitPattern {
        let exactApp = candidates.filter { matcher.matchesExact($0.app) }
        if !exactApp.isEmpty {
            if let on = exactApp.first(where: { $0.onscreen }) { return on }
            return exactApp[0]
        }
    }

    let subApp = candidates.filter {
        matcher.matches($0.app) ||
        ($0.bundleId.map { matcher.matches($0) } ?? false) ||
        matcher.matches($0.title)
    }
    if !subApp.isEmpty {
        if let on = subApp.first(where: { $0.onscreen }) { return on }
        return subApp[0]
    }

    fail("no window matching '\(query)' found. Run '\(TOOL_NAME) windows' to list available windows.", code: ExitCode.failed)
}

func resolveWindowsBatch(query: String?, appFilter: String?, titleFilter: String?,
                         displayFilter: DisplayEntry?, fromSpaceID: UInt64?,
                         forceRegex: Bool, in snap: Snapshot) -> [WindowEntry] {
    var candidates = snap.allWindows
    if let d = displayFilter {
        candidates = candidates.filter { $0.displayUUID == d.uuid }
    }
    if let sid = fromSpaceID {
        candidates = candidates.filter { $0.spaceID == sid }
    }
    if let af = appFilter, !af.isEmpty {
        candidates = filterWindowsByApp(af, in: candidates, forceRegex: forceRegex)
    }
    if let tf = titleFilter, !tf.isEmpty {
        let tm = StringMatcher.compile(tf, forceRegex: forceRegex)
        candidates = candidates.filter { tm.matches($0.title) }
    }
    if let q = query, !q.isEmpty, !isAllKeyword(q) {
        let lower = q.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
        if lower == "focused" || lower == "front" || lower == "frontmost" || lower == "current" {
            if let front = candidates.first(where: { $0.onscreen && $0.isFrontmostApp })
                ?? candidates.first(where: { $0.onscreen }) {
                return [front]
            }
            return []
        }
        if !forceRegex, let wid = UInt32(lower) {
            if let w = candidates.first(where: { $0.wid == wid }) { return [w] }
            let fullSnap = takeSnapshot(includeAllWindows: true)
            if let w = fullSnap.allWindows.first(where: { $0.wid == wid }) { return [w] }
            return []
        }
        let qm = StringMatcher.compile(q, forceRegex: forceRegex, stripAppSuffix: true)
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
    return deduplicateWindows(candidates)
}

// MARK: - Symbolic Hotkeys & Dock-Synchronized Space Switching

struct SymbolicHotkey {
    let keyCode: CGKeyCode
    let flags: CGEventFlags
    let enabled: Bool
    let source: String
}

func decodeSymbolicModifiers(_ rawMod: UInt64, keyCode: CGKeyCode) -> CGEventFlags {
    var flags: CGEventFlags = []
    if (rawMod & (1 << 17)) != 0 { flags.insert(.maskShift) }
    if (rawMod & (1 << 18)) != 0 { flags.insert(.maskControl) }
    if (rawMod & (1 << 19)) != 0 { flags.insert(.maskAlternate) }
    if (rawMod & (1 << 20)) != 0 { flags.insert(.maskCommand) }
    if (rawMod & (1 << 21)) != 0 { flags.insert(.maskNumericPad) }
    if (rawMod & (1 << 23)) != 0 { flags.insert(.maskSecondaryFn) }
    // Arrow/navigation keys on macOS hardware always carry maskSecondaryFn (0x800000);
    // WindowServer requires it to match symbolic hotkeys 79/81 (Ctrl+Left/Right) instead of
    // passing the raw escape sequence (^[[1;5C / ^[[1;5D) through to the focused terminal.
    if (123...126).contains(keyCode) && !flags.contains(.maskSecondaryFn) {
        flags.insert(.maskSecondaryFn)
    }
    return flags
}

func readSymbolicHotkey(id: Int) -> SymbolicHotkey? {
    // Primary: live WindowServer table via CGSGetSymbolicHotKeyValue (includes OS defaults
    // even when com.apple.symbolichotkeys.plist omits the "value" dictionary).
    if let live = SkyLight.shared.symbolicHotKey(id: id) {
        let validKey = live.keyCode != 0 && live.keyCode != 0xFFFF
        let flags = decodeSymbolicModifiers(live.modifiers, keyCode: live.keyCode)
        return SymbolicHotkey(keyCode: validKey ? live.keyCode : 0, flags: flags, enabled: live.enabled && validKey, source: "CGS")
    }

    // Fallback: preferences plist
    guard let raw = CFPreferencesCopyAppValue("AppleSymbolicHotKeys" as CFString, "com.apple.symbolichotkeys" as CFString) as? [String: Any],
          let entry = raw[String(id)] as? [String: Any] else {
        return nil
    }
    let enabled = (entry["enabled"] as? Bool) ?? false
    guard let val = entry["value"] as? [String: Any],
          let params = val["parameters"] as? [Int],
          params.count >= 3 else {
        return SymbolicHotkey(keyCode: 0, flags: [], enabled: false, source: "plist-default")
    }
    let keyCode = CGKeyCode(params[1])
    let flags = decodeSymbolicModifiers(UInt64(params[2]), keyCode: keyCode)
    return SymbolicHotkey(keyCode: keyCode, flags: flags, enabled: enabled, source: "plist")
}

func postKeyChord(keyCode: CGKeyCode, flags: CGEventFlags) -> Bool {
    guard let src = CGEventSource(stateID: .privateState) ?? CGEventSource(stateID: .hidSystemState),
          let down = CGEvent(keyboardEventSource: src, virtualKey: keyCode, keyDown: true),
          let up = CGEvent(keyboardEventSource: src, virtualKey: keyCode, keyDown: false) else {
        return false
    }

    // Build explicit modifier key sequence so WindowServer sees a hardware-authentic chord
    var modKeys: [(CGKeyCode, CGEventFlags)] = []
    if flags.contains(.maskControl) { modKeys.append((0x3B, .maskControl)) }
    if flags.contains(.maskShift) { modKeys.append((0x38, .maskShift)) }
    if flags.contains(.maskAlternate) { modKeys.append((0x3A, .maskAlternate)) }
    if flags.contains(.maskCommand) { modKeys.append((0x37, .maskCommand)) }

    var activeMods: CGEventFlags = []
    for (mk, mf) in modKeys {
        activeMods.insert(mf)
        if let mDown = CGEvent(keyboardEventSource: src, virtualKey: mk, keyDown: true) {
            mDown.flags = activeMods
            mDown.post(tap: .cghidEventTap)
        }
    }
    if !modKeys.isEmpty { usleep(8_000) }

    down.flags = flags
    up.flags = flags
    down.post(tap: .cghidEventTap)
    usleep(25_000)
    up.post(tap: .cghidEventTap)

    if !modKeys.isEmpty {
        usleep(8_000)
        for (mk, mf) in modKeys.reversed() {
            activeMods.remove(mf)
            if let mUp = CGEvent(keyboardEventSource: src, virtualKey: mk, keyDown: false) {
                mUp.flags = activeMods
                mUp.post(tap: .cghidEventTap)
            }
        }
    }
    return true
}

func waitForSpace(displayUUID: String, targetID: UInt64, timeoutSec: Double) -> (confirmed: Bool, currentID: UInt64) {
    let sl = SkyLight.shared
    let deadline = Date().addingTimeInterval(timeoutSec)
    while true {
        let cur = sl.currentSpaceID(forDisplayUUID: displayUUID)
        if cur == targetID { return (true, cur) }
        if Date() >= deadline { return (false, cur) }
        usleep(30_000)
    }
}

func waitForSpaceChange(displayUUID: String, fromID: UInt64, timeoutSec: Double) -> UInt64 {
    let sl = SkyLight.shared
    let deadline = Date().addingTimeInterval(timeoutSec)
    while true {
        let cur = sl.currentSpaceID(forDisplayUUID: displayUUID)
        if cur != fromID { return cur }
        if Date() >= deadline { return cur }
        usleep(25_000)
    }
}

struct SwitchResult {
    let changed: Bool
    let method: String
    let display: DisplayEntry
    let was: SpaceEntry
    let now: SpaceEntry
    let ms: Int
}

/// `context` prefixes an unconfirmed switch's error and adds its fields (a move that went through
/// before its --follow switch says so).
func performSwitch(to targetSpace: SpaceEntry, on targetDisplay: DisplayEntry,
                   timeout: Double, dryRun: Bool,
                   context: (message: String, fields: [(String, JSON)]) = ("", [])) -> SwitchResult {
    let t0 = DispatchTime.now().uptimeNanoseconds
    let currentSpace = targetDisplay.spaces.first(where: { $0.isActive }) ?? targetDisplay.spaces[0]

    if currentSpace.id == targetSpace.id {
        let ms = Int((DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000)
        return SwitchResult(changed: false, method: "noop", display: targetDisplay, was: currentSpace, now: currentSpace, ms: ms)
    }

    if dryRun {
        let ms = Int((DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000)
        return SwitchResult(changed: true, method: "dry-run", display: targetDisplay, was: currentSpace, now: targetSpace, ms: ms)
    }

    // Verify Accessibility / PostEvent permission before posting synthetic key events
    let axTrusted = AXIsProcessTrusted()
    let postTrusted = CGPreflightPostEventAccess()
    vlog("permissions: AXIsProcessTrusted=\(axTrusted), CGPreflightPostEventAccess=\(postTrusted)")
    if !axTrusted && !postTrusted {
        fail("Accessibility permission required to switch Spaces via macOS Dock. Grant access to your terminal in System Settings > Privacy & Security > Accessibility.", code: ExitCode.failed)
    }

    saveLastSpace(displayUUID: targetDisplay.uuid, spaceID: currentSpace.id)

    var methodUsed = "hotkey-step"
    var switched = false

    // Strategy 1: Direct "Switch to Desktop N" Symbolic Hotkey (IDs 118..133 for Desktops 1..16)
    if targetSpace.rawType == 0 && targetSpace.globalIndex >= 1 && targetSpace.globalIndex <= 16 {
        let hkID = 117 + targetSpace.globalIndex
        if let hk = readSymbolicHotkey(id: hkID), hk.enabled {
            vlog(String(format: "using direct symbolic hotkey %d via %@ (keyCode=%d, flags=0x%llx)", hkID, hk.source, hk.keyCode, hk.flags.rawValue))
            if postKeyChord(keyCode: hk.keyCode, flags: hk.flags) {
                let res = waitForSpace(displayUUID: targetDisplay.uuid, targetID: targetSpace.id, timeoutSec: min(timeout, 1.5))
                if res.confirmed {
                    methodUsed = "hotkey-direct"
                    switched = true
                } else {
                    vlog("direct hotkey \(hkID) did not confirm target space (current=\(res.currentID)); falling back to step")
                }
            }
        }
    }

    // Strategy 2: Relative Move Left / Move Right (hotkeys 79 / 81, default Ctrl+Left / Ctrl+Right)
    if !switched {
        let curPos = targetDisplay.spaces.firstIndex(where: { $0.id == currentSpace.id }) ?? 0
        let dstPos = targetDisplay.spaces.firstIndex(where: { $0.id == targetSpace.id }) ?? 0
        let delta = dstPos - curPos

        // Multi-display: ensure cursor is inside targetDisplay so Dock moves that display's Space
        var savedCursor: CGPoint? = nil
        if let curEvent = CGEvent(source: nil) {
            let loc = curEvent.location
            if !targetDisplay.frame.contains(loc) {
                savedCursor = loc
                let center = targetDisplay.frame.center
                vlog("warping pointer to display '\(targetDisplay.name)' at (\(Int(center.x)), \(Int(center.y)))")
                CGWarpMouseCursorPosition(center)
                usleep(40_000)
            }
        }
        defer {
            if let orig = savedCursor {
                CGWarpMouseCursorPosition(orig)
            }
        }

        let goingRight = delta > 0
        let steps = abs(delta)
        let hkID = goingRight ? 81 : 79
        let defaultKey: CGKeyCode = goingRight ? 124 : 123
        let defaultFlags: CGEventFlags = [.maskControl, .maskSecondaryFn]
        let hk = readSymbolicHotkey(id: hkID)
        let keyCode = (hk != nil && hk!.enabled && hk!.keyCode != 0) ? hk!.keyCode : defaultKey
        let flags: CGEventFlags = (hk != nil && hk!.enabled && hk!.keyCode != 0) ? hk!.flags : defaultFlags

        vlog(String(format: "stepping %d space(s) %@ using hotkey %d via %@ (keyCode=%d, flags=0x%llx)",
                    steps, goingRight ? "right" : "left", hkID, hk?.source ?? "default", keyCode, flags.rawValue))

        var prevID = SkyLight.shared.currentSpaceID(forDisplayUUID: targetDisplay.uuid)
        for step in 1...steps {
            guard postKeyChord(keyCode: keyCode, flags: flags) else {
                fail("failed to create CGEvent for Space switch", code: ExitCode.failed)
            }
            let perStepBudget = max(0.6, timeout / Double(steps))
            let newID = waitForSpaceChange(displayUUID: targetDisplay.uuid, fromID: prevID, timeoutSec: perStepBudget)
            vlog("step \(step)/\(steps): \(prevID) -> \(newID)")
            if newID == targetSpace.id {
                switched = true
                break
            }
            if newID == prevID {
                // Step didn't register; abort loop and report unconfirmed
                break
            }
            prevID = newID
            usleep(60_000)
        }
    }

    // Final read-back verification
    let finalCheck = waitForSpace(displayUUID: targetDisplay.uuid, targetID: targetSpace.id, timeoutSec: switched ? 0.2 : 0.8)
    let ms = Int((DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000)

    if !finalCheck.confirmed {
        fail(context.message + "space switch to \(targetSpace.globalIndex) (id:\(targetSpace.id)) was not confirmed within \(String(format: "%.1f", timeout))s (current space id: \(finalCheck.currentID)). Ensure Mission Control shortcuts (Ctrl+Left/Right) and Accessibility access are enabled.",
             code: ExitCode.unconfirmed,
             extra: context.fields + [
                ("expected_space_id", .uint64(targetSpace.id)),
                ("actual_space_id", .uint64(finalCheck.currentID)),
                ("ms", .int(ms))
             ])
    }

    let postSnap = takeSnapshot()
    let updatedDisp = postSnap.displays.first(where: { $0.uuid == targetDisplay.uuid }) ?? targetDisplay
    let updatedNow = updatedDisp.spaces.first(where: { $0.id == finalCheck.currentID }) ?? targetSpace

    return SwitchResult(changed: true, method: methodUsed, display: updatedDisp, was: currentSpace, now: updatedNow, ms: ms)
}

// MARK: - Accessibility Window Move

func findAXWindow(pid: Int32, wid: UInt32, title: String) -> AXUIElement? {
    let appElem = AXUIElementCreateApplication(pid)
    var ref: CFTypeRef?
    let err = AXUIElementCopyAttributeValue(appElem, kAXWindowsAttribute as CFString, &ref)
    guard err == .success, let axWindows = ref as? [AXUIElement] else {
        vlog("AXUIElementCopyAttributeValue(kAXWindowsAttribute) for pid \(pid) returned \(err.rawValue)")
        return nil
    }
    // Primary match: exact CGWindowID via _AXUIElementGetWindow
    for win in axWindows {
        if let axWid = SkyLight.shared.windowID(for: win), axWid == wid {
            return win
        }
    }
    // Fallback match: exact title
    if !title.isEmpty {
        for win in axWindows {
            var tRef: CFTypeRef?
            if AXUIElementCopyAttributeValue(win, kAXTitleAttribute as CFString, &tRef) == .success,
               let axTitle = tRef as? String, axTitle == title {
                return win
            }
        }
    }
    return axWindows.first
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

func currentWindowBounds(wid: UInt32) -> RectBox? {
    let list = CGWindowListCopyWindowInfo([.optionIncludingWindow], wid) as? [[String: Any]] ?? []
    guard let info = list.first, let b = info[kCGWindowBounds as String] as? [String: Any] else { return nil }
    return RectBox(
        x: (b["X"] as? Double) ?? 0,
        y: (b["Y"] as? Double) ?? 0,
        width: (b["Width"] as? Double) ?? 0,
        height: (b["Height"] as? Double) ?? 0
    )
}

func displayContaining(bounds: RectBox, in displays: [DisplayEntry]) -> DisplayEntry? {
    let c = bounds.center
    if let hit = displays.first(where: { $0.frame.contains(c) }) { return hit }
    // Fallback: largest intersection area
    var best: (DisplayEntry, Double)? = nil
    for d in displays {
        let ix = max(0, min(bounds.x + bounds.width, d.frame.x + d.frame.width) - max(bounds.x, d.frame.x))
        let iy = max(0, min(bounds.y + bounds.height, d.frame.y + d.frame.height) - max(bounds.y, d.frame.y))
        let area = ix * iy
        if best == nil || area > best!.1 { best = (d, area) }
    }
    return best?.0
}

// MARK: - Subcommands

func cmdList(_ args: [String]) {
    helpTopic = "list"
    var displayQuery: String? = nil
    var spaceQuery: String? = nil
    var allWindows = false
    var noWindows = false

    var i = 0
    while i < args.count {
        let a = args[i]
        switch a {
        case "-d", "--display":
            i += 1
            guard i < args.count else { fail("--display requires a value", code: ExitCode.usage) }
            displayQuery = args[i]
        case "-s", "--space":
            i += 1
            guard i < args.count else { fail("--space requires a value", code: ExitCode.usage) }
            spaceQuery = args[i]
        case "--all-windows":
            allWindows = true
        case "--no-windows":
            noWindows = true
        default:
            if a.hasPrefix("-") { fail("unknown option '\(a)'", code: ExitCode.usage) }
            fail("unexpected argument '\(a)'", code: ExitCode.usage)
        }
        i += 1
    }

    let snap = takeSnapshot(includeAllWindows: allWindows)
    var displays = snap.displays

    if let dq = displayQuery {
        displays = [resolveDisplay(dq, in: snap)]
    }

    if let sq = spaceQuery {
        let dispFilter = displays.count == 1 ? displays[0] : nil
        let (d, sp) = resolveSpace(sq, displayFilter: dispFilter, in: snap)
        let filteredDisp = DisplayEntry(
            index: d.index, id: d.id, uuid: d.uuid, name: d.name,
            isMain: d.isMain, isBuiltin: d.isBuiltin, isActiveMenuBar: d.isActiveMenuBar,
            frame: d.frame, visibleFrame: d.visibleFrame, currentSpaceID: d.currentSpaceID,
            spaces: [sp]
        )
        displays = [filteredDisp]
    }

    if jsonMode {
        emit(.obj([
            ("active_space_id", .uint64(snap.activeSpaceID)),
            ("active_display_uuid", snap.activeDisplayUUID.map { .str($0) } ?? .null),
            ("displays", .arr(displays.map { $0.json(includeWindows: !noWindows) }))
        ]))
        return
    }

    for (dIdx, d) in displays.enumerated() {
        if dIdx > 0 { say("") }
        let mainTag = d.isMain ? " main" : ""
        let header = "Display [\(d.index)] \(d.name)\(mainTag) (\(Int(d.frame.width))x\(Int(d.frame.height))) \(paint(d.uuid, "2"))"
        say(paint(header, "1"))
        for sp in d.spaces {
            let mark = sp.isActive ? paint("*", "32;1") : " "
            let typeTag = sp.type == "desktop" ? "desktop" : paint(sp.type, "33")
            let winLabel = sp.windows.count == 1 ? "1 window" : "\(sp.windows.count) windows"
            say("  \(mark) Space \(sp.globalIndex)  id:\(sp.id)  \(typeTag)  (\(winLabel))")
            if !noWindows {
                for w in sp.windows {
                    let titlePart = w.title.isEmpty ? "" : " — \(w.title)"
                    let frontTag = (w.isFrontmostApp && w.onscreen) ? paint(" [front]", "36") : ""
                    say("      [\(w.wid)] \(w.app)\(titlePart)\(frontTag)")
                }
            }
        }
    }
}

func cmdCurrent(_ args: [String]) {
    helpTopic = "current"
    var displayQuery: String? = nil

    var i = 0
    while i < args.count {
        let a = args[i]
        switch a {
        case "-d", "--display":
            i += 1
            guard i < args.count else { fail("--display requires a value", code: ExitCode.usage) }
            displayQuery = args[i]
        default:
            if a.hasPrefix("-") { fail("unknown option '\(a)'", code: ExitCode.usage) }
            fail("unexpected argument '\(a)'", code: ExitCode.usage)
        }
        i += 1
    }

    let snap = takeSnapshot()
    let disp: DisplayEntry
    if let dq = displayQuery {
        disp = resolveDisplay(dq, in: snap)
    } else {
        guard let d = snap.displays.first(where: { $0.isActiveMenuBar })
            ?? snap.displays.first(where: { $0.isMain })
            ?? snap.displays.first else {
            fail("no managed displays found", code: ExitCode.failed)
        }
        disp = d
    }

    guard let curSpace = disp.spaces.first(where: { $0.isActive }) ?? disp.spaces.first else {
        fail("no active space found on display '\(disp.name)'", code: ExitCode.failed)
    }

    let frontWin = curSpace.windows.first(where: { $0.isFrontmostApp && $0.onscreen })
        ?? curSpace.windows.first(where: { $0.onscreen })

    if jsonMode {
        emit(.obj([
            ("display", disp.stubJSON),
            ("space", curSpace.json(includeWindows: true)),
            ("frontmost_window", frontWin?.json ?? .null)
        ]))
        return
    }

    say("Space \(curSpace.globalIndex) (id:\(curSpace.id), \(curSpace.type)) on Display [\(disp.index)] \(disp.name) — \(curSpace.windows.count) window(s)")
    if let fw = frontWin {
        let t = fw.title.isEmpty ? "" : " — \(fw.title)"
        say("Front: [\(fw.wid)] \(fw.app)\(t)")
    }
}

func cmdWindows(_ args: [String]) {
    helpTopic = "windows"
    var displayQuery: String? = nil
    var spaceQuery: String? = nil
    var appFilter: String? = nil
    var titleFilter: String? = nil
    var onscreenOnly = false
    var allWindows = false
    var forceRegex = false

    var i = 0
    while i < args.count {
        let a = args[i]
        switch a {
        case "-d", "--display":
            i += 1
            guard i < args.count else { fail("--display requires a value", code: ExitCode.usage) }
            displayQuery = args[i]
        case "-s", "--space":
            i += 1
            guard i < args.count else { fail("--space requires a value", code: ExitCode.usage) }
            spaceQuery = args[i]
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
        case "--onscreen":
            onscreenOnly = true
        case "--all-windows":
            allWindows = true
        default:
            if a.hasPrefix("-") { fail("unknown option '\(a)'", code: ExitCode.usage) }
            fail("unexpected argument '\(a)'", code: ExitCode.usage)
        }
        i += 1
    }

    let snap = takeSnapshot(includeAllWindows: allWindows)
    var dispFilter: DisplayEntry? = nil
    if let dq = displayQuery { dispFilter = resolveDisplay(dq, in: snap) }

    var spaceIDFilter: UInt64? = nil
    if let sq = spaceQuery {
        let (_, sp) = resolveSpace(sq, displayFilter: dispFilter, in: snap)
        spaceIDFilter = sp.id
    }

    var wins = snap.allWindows
    if let d = dispFilter { wins = wins.filter { $0.displayUUID == d.uuid } }
    if let sid = spaceIDFilter { wins = wins.filter { $0.spaceID == sid } }
    if let af = appFilter {
        wins = filterWindowsByApp(af, in: wins, forceRegex: forceRegex)
    }
    if let tf = titleFilter {
        let tm = StringMatcher.compile(tf, forceRegex: forceRegex)
        wins = wins.filter { tm.matches($0.title) }
    }
    if onscreenOnly {
        wins = wins.filter { $0.onscreen }
    }

    if jsonMode {
        emit(.obj([("windows", .arr(wins.map(\.json)))]))
        return
    }

    if wins.isEmpty {
        say("No matching windows.")
        return
    }

    for w in wins {
        let onMark = w.onscreen ? "*" : " "
        let titlePart = w.title.isEmpty ? "(untitled)" : w.title
        say("\(onMark) [\(w.wid)]  D\(w.displayIndex):S\(w.spaceGlobalIndex)  \(w.app) — \(titlePart)")
    }
}

func cmdSwitch(_ args: [String]) {
    helpTopic = "switch"
    var displayQuery: String? = nil
    var timeout = 3.0
    var dryRun = false
    var targetQuery: String? = nil

    var i = 0
    while i < args.count {
        let a = args[i]
        switch a {
        case "-d", "--display":
            i += 1
            guard i < args.count else { fail("--display requires a value", code: ExitCode.usage) }
            displayQuery = args[i]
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
            if targetQuery == nil {
                targetQuery = a
            } else {
                fail("unexpected argument '\(a)'", code: ExitCode.usage)
            }
        }
        i += 1
    }

    guard let query = targetQuery else {
        fail("switch requires a target space (index, next, prev, back, id:<n>, or UUID)", code: ExitCode.usage)
    }

    let snap = takeSnapshot()
    let dispFilter = displayQuery.map { resolveDisplay($0, in: snap) }
    let (disp, targetSpace) = resolveSpace(query, displayFilter: dispFilter, in: snap)

    let res = performSwitch(to: targetSpace, on: disp, timeout: timeout, dryRun: dryRun)

    if jsonMode {
        emit(.obj([
            ("success", .bool(true)),
            ("changed", .bool(res.changed)),
            ("dry_run", .bool(dryRun)),
            ("method", .str(res.method)),
            ("display", res.display.stubJSON),
            ("was", res.was.stubJSON),
            ("now", res.now.stubJSON),
            ("ms", .int(res.ms))
        ]))
        return
    }

    if dryRun {
        say("[dry-run] Would switch Display [\(res.display.index)] \(res.display.name): Space \(res.was.globalIndex) -> Space \(res.now.globalIndex) (id:\(res.now.id))")
    } else if !res.changed {
        say("Already on Space \(res.now.globalIndex) (id:\(res.now.id)) on Display [\(res.display.index)] \(res.display.name)")
    } else {
        say("Switched Display [\(res.display.index)] \(res.display.name): Space \(res.was.globalIndex) -> Space \(res.now.globalIndex) (id:\(res.now.id), \(res.ms)ms)")
    }
}

func computeDisplayMoveBounds(win: WindowEntry, srcDisp: DisplayEntry, dstDisp: DisplayEntry, effectivePos: String) -> RectBox {
    let vf = dstDisp.visibleFrame
    var newW = win.bounds.width
    var newH = win.bounds.height
    var newX = vf.x
    var newY = vf.y

    switch effectivePos {
    case "maximize":
        newX = vf.x
        newY = vf.y
        newW = vf.width
        newH = vf.height
    case "center":
        newW = min(newW, vf.width)
        newH = min(newH, vf.height)
        newX = vf.x + (vf.width - newW) / 2.0
        newY = vf.y + (vf.height - newH) / 2.0
    case "keep":
        let relX = win.bounds.x - srcDisp.visibleFrame.x
        let relY = win.bounds.y - srcDisp.visibleFrame.y
        newX = vf.x + relX
        newY = vf.y + relY
    default: // "fit"
        newW = min(newW, vf.width)
        newH = min(newH, vf.height)
        let srcSpanX = max(1.0, srcDisp.visibleFrame.width - win.bounds.width)
        let srcSpanY = max(1.0, srcDisp.visibleFrame.height - win.bounds.height)
        let fracX = min(1.0, max(0.0, (win.bounds.x - srcDisp.visibleFrame.x) / srcSpanX))
        let fracY = min(1.0, max(0.0, (win.bounds.y - srcDisp.visibleFrame.y) / srcSpanY))
        newX = vf.x + fracX * max(0.0, vf.width - newW)
        newY = vf.y + fracY * max(0.0, vf.height - newH)
    }
    return RectBox(x: round(newX), y: round(newY), width: round(newW), height: round(newH))
}

func cmdMove(_ args: [String]) {
    helpTopic = "move"
    var appFilter: String? = nil
    var titleFilter: String? = nil
    var displayFilterQuery: String? = nil
    var fromSpaceQuery: String? = nil
    var selectAll = false
    var forceRegex = false
    var positionMode: String? = nil
    var raiseWindow = false
    var timeout = 3.0
    var dryRun = false
    var spaceQuery: String? = nil
    var follow = false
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
        case "-d", "--display":
            i += 1
            guard i < args.count else { fail("--display requires a value", code: ExitCode.usage) }
            displayFilterQuery = args[i]
        case "--from-space":
            i += 1
            guard i < args.count else { fail("--from-space requires a Space", code: ExitCode.usage) }
            fromSpaceQuery = args[i]
        case "--all":
            selectAll = true
        case "--regex":
            forceRegex = true
        case "-s", "--space":
            i += 1
            guard i < args.count, !args[i].trimmingCharacters(in: .whitespaces).isEmpty else {
                fail("--space requires a Space: its number on the window's display, next, prev, current, id:<n>, or a UUID", code: ExitCode.usage)
            }
            spaceQuery = args[i]
        case "--follow":
            follow = true
        case "-p", "--position":
            i += 1
            guard i < args.count else { fail("--position requires fit|center|keep|maximize", code: ExitCode.usage) }
            let m = args[i].lowercased()
            guard ["fit", "center", "keep", "maximize"].contains(m) else {
                fail("invalid --position '\(args[i])' (expected fit, center, keep, or maximize)", code: ExitCode.usage)
            }
            positionMode = m
        case "--raise":
            raiseWindow = true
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

    if let sq = spaceQuery {
        let hasSelector = !positional.isEmpty || appFilter != nil || selectAll || fromSpaceQuery != nil
        guard hasSelector else {
            fail("move requires a <window> (or '*', 'all', --all, --app <pattern>, or --from-space <space>)", code: ExitCode.usage)
        }
        guard positional.count <= 1 else {
            fail("move --space takes a <window> and no <display>: it moves the window between the Spaces of its own display (run 'move <window> <display>' first to change display)", code: ExitCode.usage)
        }
        if positionMode != nil { fail("--position places a window on another display; it doesn't apply with --space", code: ExitCode.usage) }
        if raiseWindow { fail("--raise applies to moves between displays; with --space use --follow", code: ExitCode.usage) }

        let posQuery = positional.first
        let posIsBatch = posQuery.map { isAllKeyword($0) || StringMatcher.compile($0, forceRegex: forceRegex, stripAppSuffix: true).isExplicitPattern } ?? false
        let isBatch = selectAll || appFilter != nil || fromSpaceQuery != nil || forceRegex || posIsBatch

        if isBatch {
            cmdMoveToSpaceBatch(query: posQuery, appFilter: appFilter, titleFilter: titleFilter,
                                displayFilterQuery: displayFilterQuery, fromSpaceQuery: fromSpaceQuery,
                                forceRegex: forceRegex, spaceQuery: sq, follow: follow,
                                timeout: timeout, dryRun: dryRun)
        } else {
            cmdMoveToSpace(windowQuery: posQuery!, titleFilter: titleFilter, spaceQuery: sq, follow: follow,
                           timeout: timeout, dryRun: dryRun)
        }
        return
    }
    if follow { fail("--follow needs --space", code: ExitCode.usage) }

    let hasBatchFlags = selectAll || appFilter != nil || fromSpaceQuery != nil
    let winQuery: String?
    let dstDisplayQuery: String
    if hasBatchFlags {
        if positional.count == 1 {
            winQuery = nil
            dstDisplayQuery = positional[0]
        } else if positional.count == 2 {
            winQuery = positional[0]
            dstDisplayQuery = positional[1]
        } else {
            fail("move requires <display> (e.g. 'move --app Terminal next' or 'move <window> <display>')", code: ExitCode.usage)
        }
    } else {
        guard positional.count == 2 else {
            fail("move requires <window> and <display>, or <window> --space <space>", code: ExitCode.usage)
        }
        winQuery = positional[0]
        dstDisplayQuery = positional[1]
    }

    let posIsBatch = winQuery.map { isAllKeyword($0) || StringMatcher.compile($0, forceRegex: forceRegex, stripAppSuffix: true).isExplicitPattern } ?? false
    if hasBatchFlags || forceRegex || posIsBatch {
        cmdMoveToDisplayBatch(query: winQuery, appFilter: appFilter, titleFilter: titleFilter,
                              displayFilterQuery: displayFilterQuery, fromSpaceQuery: fromSpaceQuery,
                              forceRegex: forceRegex, dstDisplayQuery: dstDisplayQuery,
                              positionMode: positionMode, raiseWindow: raiseWindow,
                              timeout: timeout, dryRun: dryRun)
        return
    }

    let t0 = DispatchTime.now().uptimeNanoseconds
    let snap = takeSnapshot()
    let win = resolveWindow(winQuery!, titleFilter: titleFilter, in: snap)
    let srcDisp = displayContaining(bounds: win.bounds, in: snap.displays)
        ?? snap.displays.first(where: { $0.index == win.displayIndex })
        ?? snap.displays[0]
    let dstDisp = resolveRelativeDisplay(dstDisplayQuery, currentDisplayIndex: srcDisp.index, in: snap)

    let effectivePos = positionMode ?? "fit"
    let alreadyThere = (srcDisp.uuid == dstDisp.uuid) && (positionMode == nil)

    if alreadyThere {
        let ms = Int((DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000)
        if jsonMode {
            emit(.obj([
                ("success", .bool(true)),
                ("changed", .bool(false)),
                ("dry_run", .bool(dryRun)),
                ("window", win.json),
                ("was_display", srcDisp.stubJSON),
                ("now_display", dstDisp.stubJSON),
                ("bounds", win.bounds.json),
                ("ms", .int(ms))
            ]))
        } else {
            say("Window [\(win.wid)] \(win.app) is already on Display [\(dstDisp.index)] \(dstDisp.name)")
        }
        return
    }

    let targetBounds = computeDisplayMoveBounds(win: win, srcDisp: srcDisp, dstDisp: dstDisp, effectivePos: effectivePos)

    if dryRun {
        let ms = Int((DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000)
        if jsonMode {
            emit(.obj([
                ("success", .bool(true)),
                ("changed", .bool(true)),
                ("dry_run", .bool(true)),
                ("position", .str(effectivePos)),
                ("window", win.json),
                ("was_display", srcDisp.stubJSON),
                ("now_display", dstDisp.stubJSON),
                ("target_bounds", targetBounds.json),
                ("ms", .int(ms))
            ]))
        } else {
            say("[dry-run] Would move [\(win.wid)] \(win.app) from Display [\(srcDisp.index)] \(srcDisp.name) -> Display [\(dstDisp.index)] \(dstDisp.name) (\(Int(targetBounds.x)),\(Int(targetBounds.y)) \(Int(targetBounds.width))x\(Int(targetBounds.height)))")
        }
        return
    }

    if !AXIsProcessTrusted() {
        fail("Accessibility permission required to move windows. Grant access to your terminal in System Settings > Privacy & Security > Accessibility.", code: ExitCode.failed)
    }

    guard let axWin = findAXWindow(pid: win.pid, wid: win.wid, title: win.title) else {
        fail("could not obtain Accessibility handle for window [\(win.wid)] \(win.app) (it may be on an inactive Space or minimized)", code: ExitCode.failed)
    }

    // Triple-step move: position -> size -> position avoids cross-display clamping
    let pt = CGPoint(x: targetBounds.x, y: targetBounds.y)
    let sz = CGSize(width: targetBounds.width, height: targetBounds.height)
    let e1 = setAXPoint(axWin, pt)
    let e2 = setAXSize(axWin, sz)
    let e3 = setAXPoint(axWin, pt)
    vlog("AX move errors: pos1=\(e1.rawValue) size=\(e2.rawValue) pos2=\(e3.rawValue)")

    if raiseWindow {
        AXUIElementPerformAction(axWin, kAXRaiseAction as CFString)
        NSRunningApplication(processIdentifier: win.pid)?.activate()
    }

    // Read-back verification via CoreGraphics window bounds
    let deadline = Date().addingTimeInterval(timeout)
    var confirmedBounds: RectBox = win.bounds
    var confirmedDisp: DisplayEntry = srcDisp
    var confirmed = false

    while true {
        if let b = currentWindowBounds(wid: win.wid) {
            confirmedBounds = b
            if let d = displayContaining(bounds: b, in: snap.displays) {
                confirmedDisp = d
                if d.uuid == dstDisp.uuid {
                    confirmed = true
                    break
                }
            }
        }
        if Date() >= deadline { break }
        usleep(40_000)
    }

    let ms = Int((DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000)
    if !confirmed {
        fail("window [\(win.wid)] \(win.app) did not confirm on Display [\(dstDisp.index)] \(dstDisp.name) within \(String(format: "%.1f", timeout))s",
             code: ExitCode.unconfirmed,
             extra: [
                ("bounds", confirmedBounds.json),
                ("actual_display", confirmedDisp.stubJSON),
                ("ms", .int(ms))
             ])
    }

    if jsonMode {
        emit(.obj([
            ("success", .bool(true)),
            ("changed", .bool(true)),
            ("position", .str(effectivePos)),
            ("window", win.json),
            ("was_display", srcDisp.stubJSON),
            ("now_display", confirmedDisp.stubJSON),
            ("bounds", confirmedBounds.json),
            ("ms", .int(ms))
        ]))
    } else {
        say("Moved [\(win.wid)] \(win.app) from Display [\(srcDisp.index)] \(srcDisp.name) -> Display [\(confirmedDisp.index)] \(confirmedDisp.name) (\(ms)ms)")
    }
}

// MARK: - Move a Window to another Space (SIP-safe)

/// The Space `query` names on `disp`, for a window now on `home`. A plain number is the Space's place
/// on the display (1 is the leftmost), never a raw Space ID; next and prev step from the window's Space.
func resolveTargetSpace(_ query: String, from home: SpaceEntry, on disp: DisplayEntry, in snap: Snapshot) -> SpaceEntry {
    let q = query.trimmingCharacters(in: .whitespacesAndNewlines)
    let spaces = disp.spaces
    let homePos = spaces.firstIndex(where: { $0.id == home.id }) ?? 0
    switch q.lowercased() {
    case "next", "right":
        guard homePos + 1 < spaces.count else {
            fail("the window is already on the last Space (\(home.displayLocalIndex)) of '\(disp.name)'", code: ExitCode.refused)
        }
        return spaces[homePos + 1]
    case "prev", "previous", "left":
        guard homePos > 0 else {
            fail("the window is already on the first Space of '\(disp.name)'", code: ExitCode.refused)
        }
        return spaces[homePos - 1]
    default:
        break
    }
    if let n = Int(q) {
        guard n >= 1 && n <= spaces.count else {
            fail("Space \(q) is out of range for '\(disp.name)' (1..\(spaces.count))", code: ExitCode.failed)
        }
        return spaces[n - 1]
    }
    // current, first, last-space, back, id:<n>, UUID prefix
    let (d, sp) = resolveSpace(q, displayFilter: disp, in: snap)
    guard d.uuid == disp.uuid else {
        fail("Space '\(query)' is on display '\(d.name)', not on the window's display '\(disp.name)'", code: ExitCode.usage)
    }
    return sp
}

func windowIsOnscreen(_ wid: UInt32) -> Bool? {
    let list = CGWindowListCopyWindowInfo([.optionIncludingWindow], wid) as? [[String: Any]] ?? []
    guard let info = list.first else { return nil }
    return (info[kCGWindowIsOnscreen as String] as? Bool) ?? false
}

func cmdMoveToSpace(windowQuery: String, titleFilter: String?, spaceQuery: String, follow: Bool,
                    timeout: Double, dryRun: Bool) {
    let t0 = DispatchTime.now().uptimeNanoseconds
    func msSince(_ t: UInt64) -> Int { Int((DispatchTime.now().uptimeNanoseconds - t) / 1_000_000) }

    let sl = SkyLight.shared
    let snap = takeSnapshot()
    let win = resolveWindow(windowQuery, titleFilter: titleFilter, in: snap)
    guard let disp = snap.displays.first(where: { $0.uuid == win.displayUUID }) else {
        fail("window [\(win.wid)] \(win.app) is on no online display", code: ExitCode.failed)
    }
    let label = "[\(win.wid)] \(win.app)" + (win.title.isEmpty ? "" : " — \(win.title)")

    // The window's Space as SkyLight has it (the listing shows a window that is on every Space under each).
    let homeIDs = sl.spaceIDs(forWindow: win.wid)
    if homeIDs.count > 1 {
        fail("window \(label) is on every Space (Options > Assign To > All Desktops): there is no other Space to move it to", code: ExitCode.refused)
    }
    guard let homeID = homeIDs.first, let home = disp.spaces.first(where: { $0.id == homeID }) else {
        fail("window \(label) is on no Space of '\(disp.name)' (minimized, hidden, or mid-transition)", code: ExitCode.failed)
    }
    if home.type != "desktop" {
        fail("window \(label) is fullscreen: it has a Space of its own", code: ExitCode.refused)
    }
    let target = resolveTargetSpace(spaceQuery, from: home, on: disp, in: snap)
    if target.type != "desktop" {
        fail("Space \(target.displayLocalIndex) on '\(disp.name)' belongs to a fullscreen app; windows move only between desktops", code: ExitCode.refused)
    }
    let visibleBefore = disp.spaces.first(where: { $0.isActive }) ?? home
    let changed = target.id != home.id
    let switching = follow && target.id != visibleBefore.id

    // The one method: the bridged operation (no Space switch, no synthetic input). Reported so a
    // caller can tell it from a later fallback, and "noop" when the window is already there.
    if changed, let why = sl.bridgedMoveMissing {
        fail("can't move windows between Spaces with SIP on: \(why)", code: ExitCode.failed)
    }
    let chosen = changed ? "bridged" : "noop"
    vlog("window \(label): Space \(home.displayLocalIndex) (id:\(home.id)) -> Space \(target.displayLocalIndex) (id:\(target.id)) on '\(disp.name)', method \(chosen), visible Space \(visibleBefore.displayLocalIndex)")

    func report(dry: Bool, readIDs: [UInt64], visible: SpaceEntry, timings: [(String, JSON)]) {
        let ms = msSince(t0)
        if jsonMode {
            var fields: [(String, JSON)] = [
                ("success", .bool(true)),
                ("changed", .bool(changed)),
                ("dry_run", .bool(dry)),
                ("method", .str(chosen)),
                ("window", win.json),
                ("display", disp.stubJSON),
                ("was_space", home.stubJSON),
                ("now_space", target.stubJSON),
                ("space_ids", .arr(readIDs.map { .uint64($0) })),
                ("follow", .bool(follow)),
                ("visible_space", visible.stubJSON)
            ]
            if !dry {
                fields.append(("onscreen", windowIsOnscreen(win.wid).map { .bool($0) } ?? .null))
                fields.append(("timings", .obj(timings)))
            }
            fields.append(("ms", .int(ms)))
            emit(.obj(fields))
            return
        }
        let on = "on Display [\(disp.index)] \(disp.name)"
        let then = switching ? ", then switch to it" : ""
        if dry {
            say(changed
                ? "[dry-run] Would move \(label): Space \(home.displayLocalIndex) -> Space \(target.displayLocalIndex) \(on) (\(chosen))\(then)"
                : "[dry-run] \(label) is already on Space \(target.displayLocalIndex) \(on)\(switching ? "; would switch to it" : "")")
        } else if changed {
            say("Moved \(label): Space \(home.displayLocalIndex) -> Space \(target.displayLocalIndex) \(on) (\(chosen), \(ms)ms)"
                + (switching ? "; now showing Space \(visible.displayLocalIndex)" : ""))
        } else {
            say("\(label) is already on Space \(target.displayLocalIndex) \(on)" + (switching ? "; now showing it" : ""))
        }
    }

    if dryRun {
        report(dry: true, readIDs: homeIDs, visible: visibleBefore, timings: [])
        return
    }

    // --follow switches with the Dock's hotkeys: refuse before moving anything if they can't be sent.
    if switching && !AXIsProcessTrusted() && !CGPreflightPostEventAccess() {
        fail("--follow switches Spaces with the Dock's hotkeys, which needs Accessibility permission for the app running \(TOOL_NAME) (System Settings > Privacy & Security > Accessibility); nothing was moved", code: ExitCode.failed)
    }

    var readIDs = homeIDs
    var callMs = 0
    var confirmMs = 0
    if changed {
        let tCall = DispatchTime.now().uptimeNanoseconds
        guard sl.performBridgedMove(windows: [win.wid], toSpace: target.id) else {
            fail("could not build SkyLight's bridged move operation", code: ExitCode.failed)
        }
        callMs = msSince(tCall)
        vlog("bridged move handed to WindowServer in \(callMs) ms")

        // Read-back: the window's Space from SkyLight, until it is the target alone.
        let deadline = Date().addingTimeInterval(timeout)
        var reads = 0
        var confirmed = false
        while true {
            readIDs = sl.spaceIDs(forWindow: win.wid)
            reads += 1
            if readIDs == [target.id] { confirmed = true; break }
            if Date() >= deadline { break }
            // Lets main-queue work the asynchronous operation may schedule run between reads.
            if CFRunLoopRunInMode(.defaultMode, 0.015, false) == .finished { usleep(15_000) }
        }
        confirmMs = msSince(tCall)
        vlog("read-back: window's Space id(s) \(readIDs) after \(reads) read(s), \(confirmMs) ms")
        if !confirmed {
            fail("window \(label) did not show on Space \(target.displayLocalIndex) (id:\(target.id)) within \(String(format: "%.1f", timeout))s (SkyLight has it on Space id(s) \(readIDs.map(String.init).joined(separator: ", ")))",
                 code: ExitCode.unconfirmed,
                 extra: [
                    ("method", .str(chosen)),
                    ("expected_space_id", .uint64(target.id)),
                    ("actual_space_ids", .arr(readIDs.map { .uint64($0) })),
                    ("ms", .int(msSince(t0)))
                 ])
        }
    }

    var visibleAfter = visibleBefore
    var followMs = 0
    if switching {
        let tf = DispatchTime.now().uptimeNanoseconds
        let movedNote = changed ? "window \(label) moved to Space \(target.displayLocalIndex), but the " : ""
        let sw = performSwitch(to: target, on: disp, timeout: timeout, dryRun: false,
                               context: (movedNote, [("moved", .bool(changed)), ("method", .str(chosen))]))
        visibleAfter = sw.now
        followMs = msSince(tf)
    }

    report(dry: false, readIDs: readIDs, visible: visibleAfter,
           timings: [("call_ms", .int(callMs)), ("confirm_ms", .int(confirmMs)), ("follow_ms", .int(followMs))])
}

func cmdMoveToSpaceBatch(query: String?, appFilter: String?, titleFilter: String?,
                         displayFilterQuery: String?, fromSpaceQuery: String?,
                         forceRegex: Bool, spaceQuery: String, follow: Bool,
                         timeout: Double, dryRun: Bool) {
    let t0 = DispatchTime.now().uptimeNanoseconds
    func msSince(_ t: UInt64) -> Int { Int((DispatchTime.now().uptimeNanoseconds - t) / 1_000_000) }

    let sl = SkyLight.shared
    let snap = takeSnapshot()
    let dispFilter = displayFilterQuery.map { resolveDisplay($0, in: snap) }

    var fromSpaceID: UInt64? = nil
    if let fsq = fromSpaceQuery {
        let (_, sp) = resolveSpace(fsq, displayFilter: dispFilter, in: snap)
        fromSpaceID = sp.id
    }

    let matched = resolveWindowsBatch(query: query, appFilter: appFilter, titleFilter: titleFilter,
                                      displayFilter: dispFilter, fromSpaceID: fromSpaceID,
                                      forceRegex: forceRegex, in: snap)
    guard !matched.isEmpty else {
        fail("no windows matched selector", code: ExitCode.failed)
    }

    // Validate explicit global Space queries (id:<N> / UUID) up front so typos still exit 1 cleanly.
    let sqTrim = spaceQuery.trimmingCharacters(in: .whitespacesAndNewlines)
    let sqLower = sqTrim.lowercased()
    var explicitSpaceFilter: (DisplayEntry, SpaceEntry)? = nil
    if sqLower.hasPrefix("id:") {
        explicitSpaceFilter = resolveSpace(sqTrim, displayFilter: dispFilter, in: snap)
    }

    struct PlannedMove {
        let win: WindowEntry
        let disp: DisplayEntry
        let home: SpaceEntry
        let target: SpaceEntry
    }

    var toMove: [PlannedMove] = []
    var unchanged: [PlannedMove] = []
    var skipped: [(WindowEntry, String)] = []

    for win in matched {
        guard let disp = snap.displays.first(where: { $0.uuid == win.displayUUID }) else {
            skipped.append((win, "no_display"))
            continue
        }
        let homeIDs = sl.spaceIDs(forWindow: win.wid)
        if homeIDs.count > 1 {
            skipped.append((win, "all_desktops"))
            continue
        }
        guard let homeID = homeIDs.first, let home = disp.spaces.first(where: { $0.id == homeID }) else {
            skipped.append((win, "no_space"))
            continue
        }
        if home.type != "desktop" {
            skipped.append((win, "fullscreen"))
            continue
        }

        let target: SpaceEntry
        if let (ed, esp) = explicitSpaceFilter {
            if ed.uuid != disp.uuid {
                skipped.append((win, "other_display"))
                continue
            }
            target = esp
        } else {
            let spaces = disp.spaces
            let homePos = spaces.firstIndex(where: { $0.id == home.id }) ?? 0
            if sqLower == "next" || sqLower == "right" {
                if homePos + 1 >= spaces.count {
                    skipped.append((win, "already_last_space"))
                    continue
                }
                target = spaces[homePos + 1]
            } else if sqLower == "prev" || sqLower == "previous" || sqLower == "left" {
                if homePos <= 0 {
                    skipped.append((win, "already_first_space"))
                    continue
                }
                target = spaces[homePos - 1]
            } else if let n = Int(sqTrim) {
                guard n >= 1 && n <= spaces.count else {
                    // Fail immediately if out of range on the only/filtered display
                    if snap.displays.count == 1 || dispFilter != nil {
                        fail("Space \(sqTrim) is out of range for '\(disp.name)' (1..\(spaces.count))", code: ExitCode.failed)
                    }
                    skipped.append((win, "space_out_of_range"))
                    continue
                }
                target = spaces[n - 1]
            } else {
                let (d, sp) = resolveSpace(sqTrim, displayFilter: disp, in: snap)
                if d.uuid != disp.uuid {
                    skipped.append((win, "other_display"))
                    continue
                }
                target = sp
            }
        }

        if target.type != "desktop" {
            skipped.append((win, "target_fullscreen"))
            continue
        }

        let plan = PlannedMove(win: win, disp: disp, home: home, target: target)
        if target.id == home.id {
            unchanged.append(plan)
        } else {
            toMove.append(plan)
        }
    }

    if toMove.isEmpty && unchanged.isEmpty {
        let skippedJSON = skipped.map { (w, r) in
            JSON.obj([("wid", .int(Int(w.wid))), ("app", .str(w.app)), ("title", .str(w.title)), ("reason", .str(r))])
        }
        fail("all \(skipped.count) matched window(s) were ineligible to move between Spaces",
             code: ExitCode.refused,
             extra: [("skipped", .arr(skippedJSON))])
    }

    let changed = !toMove.isEmpty
    if changed, let why = sl.bridgedMoveMissing {
        fail("can't move windows between Spaces with SIP on: \(why)", code: ExitCode.failed)
    }

    let chosen = changed ? "bridged" : "noop"

    func skippedJSON() -> JSON {
        .arr(skipped.map { (w, r) in
            .obj([("wid", .int(Int(w.wid))), ("app", .str(w.app)), ("title", .str(w.title)), ("reason", .str(r))])
        })
    }

    func planJSON(_ p: PlannedMove, moved: Bool) -> JSON {
        .obj([
            ("wid", .int(Int(p.win.wid))),
            ("app", .str(p.win.app)),
            ("title", .str(p.win.title)),
            ("changed", .bool(moved)),
            ("display", p.disp.stubJSON),
            ("was_space", p.home.stubJSON),
            ("now_space", p.target.stubJSON)
        ])
    }

    if dryRun {
        let ms = msSince(t0)
        if jsonMode {
            emit(.obj([
                ("success", .bool(true)),
                ("batch", .bool(true)),
                ("changed", .bool(changed)),
                ("dry_run", .bool(true)),
                ("method", .str(chosen)),
                ("matched", .int(matched.count)),
                ("moved_count", .int(toMove.count)),
                ("unchanged_count", .int(unchanged.count)),
                ("skipped_count", .int(skipped.count)),
                ("follow", .bool(follow)),
                ("moved", .arr(toMove.map { planJSON($0, moved: true) })),
                ("unchanged", .arr(unchanged.map { planJSON($0, moved: false) })),
                ("skipped", skippedJSON()),
                ("ms", .int(ms))
            ]))
        } else {
            say("[dry-run] Matched \(matched.count) window(s): would move \(toMove.count), unchanged \(unchanged.count), skipped \(skipped.count)")
            for p in toMove {
                say("  -> [\(p.win.wid)] \(p.win.app): Space \(p.home.displayLocalIndex) -> Space \(p.target.displayLocalIndex) on Display [\(p.disp.index)] \(p.disp.name)")
            }
        }
        return
    }

    // Determine follow target if requested
    let followTarget: (DisplayEntry, SpaceEntry)? = {
        guard follow else { return nil }
        if let first = toMove.first { return (first.disp, first.target) }
        if let first = unchanged.first { return (first.disp, first.target) }
        return nil
    }()
    let needSwitch: Bool = {
        guard let (d, sp) = followTarget else { return false }
        let vis = d.spaces.first(where: { $0.isActive })
        return vis?.id != sp.id
    }()
    if needSwitch && !AXIsProcessTrusted() && !CGPreflightPostEventAccess() {
        fail("--follow switches Spaces with the Dock's hotkeys, which needs Accessibility permission for the app running \(TOOL_NAME); nothing was moved", code: ExitCode.failed)
    }

    var callMs = 0
    var confirmMs = 0
    if changed {
        let tCall = DispatchTime.now().uptimeNanoseconds
        // Group windows by target Space ID so SkyLight moves each batch in one bridged call
        var groupsBySpace: [UInt64: [PlannedMove]] = [:]
        var orderedSpaceIDs: [UInt64] = []
        for p in toMove {
            if groupsBySpace[p.target.id] == nil { orderedSpaceIDs.append(p.target.id) }
            groupsBySpace[p.target.id, default: []].append(p)
        }
        for sid in orderedSpaceIDs {
            let group = groupsBySpace[sid]!
            let wids = group.map { $0.win.wid }
            guard sl.performBridgedMove(windows: wids, toSpace: sid) else {
                fail("could not build SkyLight's bridged move operation for Space id:\(sid)", code: ExitCode.failed)
            }
        }
        callMs = msSince(tCall)
        vlog("batch bridged move handed \(toMove.count) window(s) across \(orderedSpaceIDs.count) Space(s) in \(callMs) ms")

        let deadline = Date().addingTimeInterval(timeout)
        var pending = toMove
        while !pending.isEmpty {
            pending = pending.filter { sl.spaceIDs(forWindow: $0.win.wid) != [$0.target.id] }
            if pending.isEmpty || Date() >= deadline { break }
            if CFRunLoopRunInMode(.defaultMode, 0.015, false) == .finished { usleep(15_000) }
        }
        confirmMs = msSince(tCall)
        if !pending.isEmpty {
            let unconfJSON = pending.map { planJSON($0, moved: false) }
            fail("\(pending.count) of \(toMove.count) window(s) did not confirm on target Space within \(String(format: "%.1f", timeout))s",
                 code: ExitCode.unconfirmed,
                 extra: [
                    ("batch", .bool(true)),
                    ("method", .str(chosen)),
                    ("unconfirmed", .arr(unconfJSON)),
                    ("ms", .int(msSince(t0)))
                 ])
        }
    }

    var followMs = 0
    if needSwitch, let (fd, fsp) = followTarget {
        let tf = DispatchTime.now().uptimeNanoseconds
        _ = performSwitch(to: fsp, on: fd, timeout: timeout, dryRun: false,
                          context: ("moved \(toMove.count) window(s), but the ", [("moved", .bool(changed)), ("method", .str(chosen))]))
        followMs = msSince(tf)
    }

    let ms = msSince(t0)
    if jsonMode {
        emit(.obj([
            ("success", .bool(true)),
            ("batch", .bool(true)),
            ("changed", .bool(changed)),
            ("dry_run", .bool(false)),
            ("method", .str(chosen)),
            ("matched", .int(matched.count)),
            ("moved_count", .int(toMove.count)),
            ("unchanged_count", .int(unchanged.count)),
            ("skipped_count", .int(skipped.count)),
            ("follow", .bool(follow)),
            ("moved", .arr(toMove.map { planJSON($0, moved: true) })),
            ("unchanged", .arr(unchanged.map { planJSON($0, moved: false) })),
            ("skipped", skippedJSON()),
            ("timings", .obj([("call_ms", .int(callMs)), ("confirm_ms", .int(confirmMs)), ("follow_ms", .int(followMs))])),
            ("ms", .int(ms))
        ]))
    } else {
        say("Moved \(toMove.count) window(s) (unchanged: \(unchanged.count), skipped: \(skipped.count), \(chosen), \(ms)ms)")
    }
}

func cmdMoveToDisplayBatch(query: String?, appFilter: String?, titleFilter: String?,
                           displayFilterQuery: String?, fromSpaceQuery: String?,
                           forceRegex: Bool, dstDisplayQuery: String,
                           positionMode: String?, raiseWindow: Bool,
                           timeout: Double, dryRun: Bool) {
    let t0 = DispatchTime.now().uptimeNanoseconds
    func msSince(_ t: UInt64) -> Int { Int((DispatchTime.now().uptimeNanoseconds - t) / 1_000_000) }

    let snap = takeSnapshot()
    let dispFilter = displayFilterQuery.map { resolveDisplay($0, in: snap) }
    var fromSpaceID: UInt64? = nil
    if let fsq = fromSpaceQuery {
        let (_, sp) = resolveSpace(fsq, displayFilter: dispFilter, in: snap)
        fromSpaceID = sp.id
    }

    let matched = resolveWindowsBatch(query: query, appFilter: appFilter, titleFilter: titleFilter,
                                      displayFilter: dispFilter, fromSpaceID: fromSpaceID,
                                      forceRegex: forceRegex, in: snap)
    guard !matched.isEmpty else {
        fail("no windows matched selector", code: ExitCode.failed)
    }

    let effectivePos = positionMode ?? "fit"

    struct Plan {
        let win: WindowEntry
        let srcDisp: DisplayEntry
        let dstDisp: DisplayEntry
        let targetBounds: RectBox
        let alreadyThere: Bool
    }

    var plans: [Plan] = []
    for win in matched {
        let srcDisp = displayContaining(bounds: win.bounds, in: snap.displays)
            ?? snap.displays.first(where: { $0.index == win.displayIndex })
            ?? snap.displays[0]
        let dstDisp = resolveRelativeDisplay(dstDisplayQuery, currentDisplayIndex: srcDisp.index, in: snap)
        let alreadyThere = (srcDisp.uuid == dstDisp.uuid) && (positionMode == nil)
        let tb = computeDisplayMoveBounds(win: win, srcDisp: srcDisp, dstDisp: dstDisp, effectivePos: effectivePos)
        plans.append(Plan(win: win, srcDisp: srcDisp, dstDisp: dstDisp, targetBounds: tb, alreadyThere: alreadyThere))
    }

    let toMove = plans.filter { !$0.alreadyThere }
    let unchanged = plans.filter { $0.alreadyThere }
    let changed = !toMove.isEmpty

    func planJSON(_ p: Plan, moved: Bool, bounds: RectBox) -> JSON {
        .obj([
            ("wid", .int(Int(p.win.wid))),
            ("app", .str(p.win.app)),
            ("title", .str(p.win.title)),
            ("changed", .bool(moved)),
            ("was_display", p.srcDisp.stubJSON),
            ("now_display", p.dstDisp.stubJSON),
            ("bounds", bounds.json)
        ])
    }

    if dryRun || !changed {
        let ms = msSince(t0)
        if jsonMode {
            emit(.obj([
                ("success", .bool(true)),
                ("batch", .bool(true)),
                ("changed", .bool(changed)),
                ("dry_run", .bool(dryRun)),
                ("position", .str(effectivePos)),
                ("matched", .int(matched.count)),
                ("moved_count", .int(toMove.count)),
                ("unchanged_count", .int(unchanged.count)),
                ("skipped_count", .int(0)),
                ("moved", .arr(toMove.map { planJSON($0, moved: true, bounds: $0.targetBounds) })),
                ("unchanged", .arr(unchanged.map { planJSON($0, moved: false, bounds: $0.win.bounds) })),
                ("skipped", .arr([])),
                ("ms", .int(ms))
            ]))
        } else if dryRun {
            say("[dry-run] Matched \(matched.count) window(s): would move \(toMove.count), unchanged \(unchanged.count)")
        } else {
            say("All \(unchanged.count) matched window(s) are already on target display")
        }
        return
    }

    if !AXIsProcessTrusted() {
        fail("Accessibility permission required to move windows. Grant access to your terminal in System Settings > Privacy & Security > Accessibility.", code: ExitCode.failed)
    }

    var movedItems: [(Plan, RectBox)] = []
    var skipped: [(WindowEntry, String)] = []
    var unconfirmed: [Plan] = []

    for p in toMove {
        guard let axWin = findAXWindow(pid: p.win.pid, wid: p.win.wid, title: p.win.title) else {
            skipped.append((p.win, "no_ax_handle"))
            continue
        }
        let pt = CGPoint(x: p.targetBounds.x, y: p.targetBounds.y)
        let sz = CGSize(width: p.targetBounds.width, height: p.targetBounds.height)
        _ = setAXPoint(axWin, pt)
        _ = setAXSize(axWin, sz)
        _ = setAXPoint(axWin, pt)
        if raiseWindow {
            AXUIElementPerformAction(axWin, kAXRaiseAction as CFString)
            NSRunningApplication(processIdentifier: p.win.pid)?.activate()
        }

        let deadline = Date().addingTimeInterval(timeout)
        var confirmedBounds = p.win.bounds
        var ok = false
        while true {
            if let b = currentWindowBounds(wid: p.win.wid) {
                confirmedBounds = b
                if let d = displayContaining(bounds: b, in: snap.displays), d.uuid == p.dstDisp.uuid {
                    ok = true
                    break
                }
            }
            if Date() >= deadline { break }
            usleep(35_000)
        }
        if ok {
            movedItems.append((p, confirmedBounds))
        } else {
            unconfirmed.append(p)
        }
    }

    let ms = msSince(t0)
    if !unconfirmed.isEmpty {
        fail("\(unconfirmed.count) window(s) did not confirm on target display within \(String(format: "%.1f", timeout))s",
             code: ExitCode.unconfirmed,
             extra: [
                ("batch", .bool(true)),
                ("moved_count", .int(movedItems.count)),
                ("unconfirmed_count", .int(unconfirmed.count)),
                ("ms", .int(ms))
             ])
    }

    let skippedJSON = JSON.arr(skipped.map { (w, r) in
        .obj([("wid", .int(Int(w.wid))), ("app", .str(w.app)), ("title", .str(w.title)), ("reason", .str(r))])
    })
    if jsonMode {
        emit(.obj([
            ("success", .bool(true)),
            ("batch", .bool(true)),
            ("changed", .bool(!movedItems.isEmpty)),
            ("dry_run", .bool(false)),
            ("position", .str(effectivePos)),
            ("matched", .int(matched.count)),
            ("moved_count", .int(movedItems.count)),
            ("unchanged_count", .int(unchanged.count)),
            ("skipped_count", .int(skipped.count)),
            ("moved", .arr(movedItems.map { planJSON($0.0, moved: true, bounds: $0.1) })),
            ("unchanged", .arr(unchanged.map { planJSON($0, moved: false, bounds: $0.win.bounds) })),
            ("skipped", skippedJSON),
            ("ms", .int(ms))
        ]))
    } else {
        say("Moved \(movedItems.count) window(s) (unchanged: \(unchanged.count), skipped: \(skipped.count), \(ms)ms)")
    }
}

func cmdOpen(_ args: [String]) {
    helpTopic = "open"
    var spaceQuery: String? = nil
    var displayQuery: String? = nil
    var bundleID: String? = nil
    var newInstance = false
    var background = false
    var waitExit = false
    var dryRun = false
    var timeout = 3.0
    var envOverrides: [String: String] = [:]
    var target: String? = nil
    var passthroughArgs: [String] = []

    var i = 0
    while i < args.count {
        let a = args[i]
        if a == "--" {
            passthroughArgs.append(contentsOf: args[(i + 1)...])
            break
        }
        switch a {
        case "-s", "--space":
            i += 1
            guard i < args.count else { fail("--space requires a value", code: ExitCode.usage) }
            spaceQuery = args[i]
        case "-d", "--display":
            i += 1
            guard i < args.count else { fail("--display requires a value", code: ExitCode.usage) }
            displayQuery = args[i]
        case "-b", "--bundle":
            i += 1
            guard i < args.count else { fail("--bundle requires a bundle identifier", code: ExitCode.usage) }
            bundleID = args[i]
        case "--new":
            newInstance = true
        case "-g", "--background":
            background = true
        case "-w", "--wait":
            waitExit = true
        case "-e", "--env":
            i += 1
            guard i < args.count, let eq = args[i].firstIndex(of: "=") else {
                fail("--env requires KEY=VALUE", code: ExitCode.usage)
            }
            let k = String(args[i][..<eq])
            let v = String(args[i][args[i].index(after: eq)...])
            guard !k.isEmpty else { fail("--env key cannot be empty", code: ExitCode.usage) }
            envOverrides[k] = v
        case "--args":
            passthroughArgs.append(contentsOf: args[(i + 1)...])
            i = args.count
            continue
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
            if target == nil {
                target = a
            } else {
                passthroughArgs.append(a)
            }
        }
        i += 1
    }

    guard target != nil || bundleID != nil else {
        fail("open requires an application name, path, URL, or --bundle <id>", code: ExitCode.usage)
    }

    let t0 = DispatchTime.now().uptimeNanoseconds
    let snap = takeSnapshot()

    var chosenSpace: SpaceEntry? = nil
    var switched = false

    if let sq = spaceQuery {
        let dispFilter = displayQuery.map { resolveDisplay($0, in: snap) }
        let (disp, sp) = resolveSpace(sq, displayFilter: dispFilter, in: snap)
        let swRes = performSwitch(to: sp, on: disp, timeout: timeout, dryRun: dryRun)
        chosenSpace = swRes.now
        switched = swRes.changed
        if !dryRun && switched {
            // Brief settle so Dock registers the new active space before app launch
            usleep(120_000)
        }
    } else {
        let disp = displayQuery.map { resolveDisplay($0, in: snap) }
            ?? snap.displays.first(where: { $0.isActiveMenuBar })
            ?? snap.displays.first
        chosenSpace = disp?.spaces.first(where: { $0.isActive }) ?? disp?.spaces.first
    }

    // Build /usr/bin/open invocation
    var openArgs: [String] = []
    if newInstance { openArgs.append("-n") }
    if background { openArgs.append("-g") }
    if waitExit { openArgs.append("-W") }

    if let bid = bundleID {
        openArgs.append(contentsOf: ["-b", bid])
        if let t = target { openArgs.append(t) }
    } else if let t = target {
        let isURL = t.contains("://")
        let isPath = FileManager.default.fileExists(atPath: (t as NSString).expandingTildeInPath)
        if isURL || (isPath && !t.hasSuffix(".app")) {
            openArgs.append(isPath ? (t as NSString).expandingTildeInPath : t)
        } else {
            openArgs.append(contentsOf: ["-a", t])
        }
    }

    if !passthroughArgs.isEmpty {
        openArgs.append("--args")
        openArgs.append(contentsOf: passthroughArgs)
    }

    let displayTarget = target ?? bundleID ?? ""
    vlog("open command: /usr/bin/open \(openArgs.joined(separator: " "))")

    if dryRun {
        let ms = Int((DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000)
        if jsonMode {
            emit(.obj([
                ("success", .bool(true)),
                ("dry_run", .bool(true)),
                ("target", .str(displayTarget)),
                ("switched", .bool(switched)),
                ("space", chosenSpace?.stubJSON ?? .null),
                ("command", .arr([.str("/usr/bin/open")] + openArgs.map { .str($0) })),
                ("ms", .int(ms))
            ]))
        } else {
            let spDesc = chosenSpace.map { "Space \($0.globalIndex) (id:\($0.id))" } ?? "current Space"
            say("[dry-run] Would open '\(displayTarget)' in \(spDesc): /usr/bin/open \(openArgs.joined(separator: " "))")
        }
        return
    }

    let proc = Process()
    proc.executableURL = URL(fileURLWithPath: "/usr/bin/open")
    proc.arguments = openArgs
    if !envOverrides.isEmpty {
        var merged = procEnv
        for (k, v) in envOverrides { merged[k] = v }
        proc.environment = merged
    }
    let errPipe = Pipe()
    proc.standardError = errPipe
    proc.standardOutput = Pipe()

    do {
        try proc.run()
        proc.waitUntilExit()
    } catch {
        fail("failed to launch /usr/bin/open: \(error.localizedDescription)", code: ExitCode.failed)
    }

    let ms = Int((DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000)
    if proc.terminationStatus != 0 {
        let errText = String(data: errPipe.fileHandleForReading.readDataToEndOfFile(), encoding: .utf8)?
            .trimmingCharacters(in: .whitespacesAndNewlines) ?? "exit \(proc.terminationStatus)"
        fail("open '\(displayTarget)' failed: \(errText)", code: ExitCode.failed)
    }

    if jsonMode {
        emit(.obj([
            ("success", .bool(true)),
            ("target", .str(displayTarget)),
            ("switched", .bool(switched)),
            ("space", chosenSpace?.stubJSON ?? .null),
            ("ms", .int(ms))
        ]))
    } else {
        let spDesc = chosenSpace.map { "Space \($0.globalIndex) (id:\($0.id))" } ?? "current Space"
        say("Opened '\(displayTarget)' in \(spDesc) (\(ms)ms)")
    }
}

func cmdWatch(_ args: [String]) {
    helpTopic = "watch"
    var displayQuery: String? = nil

    var i = 0
    while i < args.count {
        let a = args[i]
        switch a {
        case "-d", "--display":
            i += 1
            guard i < args.count else { fail("--display requires a value", code: ExitCode.usage) }
            displayQuery = args[i]
        default:
            if a.hasPrefix("-") { fail("unknown option '\(a)'", code: ExitCode.usage) }
            fail("unexpected argument '\(a)'", code: ExitCode.usage)
        }
        i += 1
    }

    // Line-buffer stdout for live piping
    setvbuf(stdout, nil, _IOLBF, 0)

    let initSnap = takeSnapshot()
    let filterUUID: String? = displayQuery.map { resolveDisplay($0, in: initSnap).uuid }

    var lastByDisplay: [String: SpaceEntry] = [:]
    for d in initSnap.displays {
        if let cur = d.spaces.first(where: { $0.isActive }) {
            lastByDisplay[d.uuid] = cur
        }
    }

    func checkForChanges() {
        let snap = takeSnapshot()
        for d in snap.displays {
            if let f = filterUUID, d.uuid != f { continue }
            guard let cur = d.spaces.first(where: { $0.isActive }) else { continue }
            if let prev = lastByDisplay[d.uuid], prev.id != cur.id {
                lastByDisplay[d.uuid] = cur
                let ts = nowISO8601()
                if jsonMode {
                    emit(.obj([
                        ("at", .str(ts)),
                        ("event", .str("space_changed")),
                        ("display", d.stubJSON),
                        ("was", prev.stubJSON),
                        ("now", cur.stubJSON)
                    ]))
                } else {
                    say("\(ts)  Display [\(d.index)] \(d.name): Space \(prev.globalIndex) -> Space \(cur.globalIndex) (id:\(cur.id))")
                }
            } else if lastByDisplay[d.uuid] == nil {
                lastByDisplay[d.uuid] = cur
            }
        }
    }

    signal(SIGINT, SIG_IGN)
    signal(SIGTERM, SIG_IGN)
    let sigInt = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
    let sigTerm = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .main)
    sigInt.setEventHandler { exit(ExitCode.ok) }
    sigTerm.setEventHandler { exit(ExitCode.ok) }
    sigInt.resume()
    sigTerm.resume()

    let obs = NSWorkspace.shared.notificationCenter.addObserver(
        forName: NSWorkspace.activeSpaceDidChangeNotification,
        object: nil,
        queue: .main
    ) { _ in
        checkForChanges()
    }
    _ = obs

    let timer = DispatchSource.makeTimerSource(queue: .main)
    timer.schedule(deadline: .now() + 0.5, repeating: 0.5)
    timer.setEventHandler { checkForChanges() }
    timer.resume()

    vlog("watching Space changes (Ctrl-C to stop)")
    RunLoop.main.run()
}

// MARK: - Help Documentation

func printGlobalHelp() {
    print("""
\(TOOL_NAME) - native macOS Spaces and multi-display window CLI (SIP-safe)

Usage:
  \(TOOL_NAME) <command> [options]

Commands:
  list       List displays, their Spaces, and each Space's windows (alias: ls)
  current    Show the active display, active Space, and frontmost window (alias: status)
  windows    Flat, filterable list of windows with display/Space coordinates (alias: wins)
  switch     Switch to a Space by index, relative direction, ID, or UUID (aliases: go, focus)
  move       Move a window to another display, or with --space to another Space on its display (alias: move-window)
  open       Switch to a Space (optional) and open an app, file, or URL (alias: launch)
  watch      Stream live Space change events (JSON Lines with -j)
  help       Show help for a command

Global Options:
  -j, --json      Machine-readable single-line JSON on stdout (NDJSON for watch)
  -v, --verbose   Emit API calls, timings, and diagnostics to stderr
  -q, --quiet     Suppress non-essential stdout text
  -V, --version   Show tool and suite version provenance
  -h, --help      Show help (use '<command> --help' for subcommand details)

Key Selectors & Subcommand Flags:
  windows / move  -a/--app <pattern|current>, --title <pattern>, --regex, -d/--display <target>
  move batch      '*' | all | --all, --from-space <space>, -s/--space <space>, --follow
  move display    -p/--position <fit|center|keep|maximize>, --raise
  open            -s/--space <target>, -b/--bundle <id>, --new, -g/--background, -e KEY=VAL

Exit Codes:
  0  Success / verified
  1  Failed (missing permission, target not found, runtime error)
  2  Usage error (missing arguments, invalid option, ambiguous target)
  3  Refused (e.g. already at first/last Space on relative move)
  4  Unconfirmed / timed out (state never read back within --timeout)

Examples:
  \(TOOL_NAME) list
  \(TOOL_NAME) list -j | jq '.displays[].spaces[] | {index, id, active, window_count}'
  \(TOOL_NAME) current -j
  \(TOOL_NAME) windows --app current -j
  \(TOOL_NAME) switch 2
  \(TOOL_NAME) switch next
  \(TOOL_NAME) switch back
  \(TOOL_NAME) move Safari next --position center
  \(TOOL_NAME) move front --space 3
  \(TOOL_NAME) move --app current --space 3 --follow
  \(TOOL_NAME) move --from-space 1 --space 3
  \(TOOL_NAME) move "*" --space current
  \(TOOL_NAME) open Firefox --space 3
  \(TOOL_NAME) watch -j
""")
}

func printCommandHelp(_ cmd: String) {
    switch cmd {
    case "list", "ls":
        print("""
Usage: \(TOOL_NAME) list [options]

Lists every online display, its ordered Spaces (1-based Mission Control index,
Space ID, UUID, desktop/fullscreen type, active flag), and each Space's windows
(including windows on inactive Spaces).

Options:
  -d, --display <target>   Filter to one display (index, ID, UUID/prefix, name, main, active)
  -s, --space <target>     Filter to one Space (1-based index, current, id:<n>, UUID)
  --no-windows             Omit window listings (Space overview only)
  --all-windows            Include background/system helper layer-0 windows
  -j, --json               Output structured JSON
  -v, --verbose            Diagnostics on stderr
  -q, --quiet              Suppress stdout text

Examples:
  \(TOOL_NAME) list
  \(TOOL_NAME) list --no-windows
  \(TOOL_NAME) list -d 0 -j | jq '.displays[0].spaces'
""")
    case "current", "status":
        print("""
Usage: \(TOOL_NAME) current [options]

Prints the currently active display, active Space, and frontmost window.

Options:
  -d, --display <target>   Query active Space on a specific display
  -j, --json               Output structured JSON
  -v, --verbose            Diagnostics on stderr
  -q, --quiet              Suppress stdout text

Examples:
  \(TOOL_NAME) current
  \(TOOL_NAME) current -j | jq '.space.index'
""")
    case "windows", "win", "wins":
        print("""
Usage: \(TOOL_NAME) windows [options]

Outputs a flat, pipe-friendly list of windows annotated with their display
and Space coordinates.

Options:
  -d, --display <target>   Filter by display
  -s, --space <target>     Filter by Space
  -a, --app <pattern>      Filter by app name, bundle ID, or 'current' (string, glob *, ?, or re:/.../)
  --title <pattern>        Filter by window title (string, glob *, ?, or re:/.../)
  --regex                  Treat --app and --title patterns as regular expressions
  --onscreen               Only currently onscreen windows
  --all-windows            Include background/system helper layer-0 windows
  -j, --json               Output JSON ({"windows":[...]})
  -v, --verbose            Diagnostics on stderr
  -q, --quiet              Suppress stdout text

Examples:
  \(TOOL_NAME) windows
  \(TOOL_NAME) windows --space 1 --app "Term*" -j
  \(TOOL_NAME) windows --app "/Safari|Firefox/" -j
  \(TOOL_NAME) windows --onscreen -j | jq -r '.windows[].wid'
""")
    case "switch", "go", "focus":
        print("""
Usage: \(TOOL_NAME) switch <space> [options]

Switches to the target Space via Dock-synchronized Mission Control hotkeys
and verifies the transition via SkyLight read-back (exit 4 if unconfirmed).

Target forms:
  <N>                      1-based Space index (global, or per-display with -d)
  next | right             Adjacent Space to the right
  prev | left              Adjacent Space to the left
  first | last-space       First or last Space on the display
  back | last              Previously active Space on this display
  id:<space_id>            Explicit SkyLight ManagedSpaceID
  <uuid-prefix>            Space UUID or unique prefix

Options:
  -d, --display <target>   Scope index or relative switch to a specific display
  -t, --timeout <sec>      Read-back timeout in seconds (default: 3.0)
  -n, --dry-run            Resolve target and preview without switching
  -j, --json               Output transaction result as JSON
  -v, --verbose            Show hotkey selection and read-back timings on stderr
  -q, --quiet              Suppress stdout text

Examples:
  \(TOOL_NAME) switch 3
  \(TOOL_NAME) switch next
  \(TOOL_NAME) switch back
  \(TOOL_NAME) switch 2 -d "LG" -j
""")
    case "move", "move-window":
        print("""
Usage: \(TOOL_NAME) move <window> <display> [options]
       \(TOOL_NAME) move <window> --space <space> [--follow] [options]
       \(TOOL_NAME) move --app <pattern>|--all|--from-space <space> --space <space> [options]

Moves one or more windows to another display via Accessibility (SIP-safe) and verifies
the window's new bounds via CoreGraphics read-back.

With --space, moves the window(s) to another Space on their own display through
SkyLight's bridged window-management operation: SIP stays on, the Space you
see doesn't change, no mouse or keys are synthesized. Each window's Space is
read back from SkyLight (exit 4 if it never shows within --timeout). Fragile:
a private macOS API that an update can change or remove (see the README).

Window & group forms:
  <wid>                    Numeric CGWindowID (from 'windows' or 'list')
  focused | front          Frontmost onscreen window
  <app-name>               Single window by app name, bundle ID, or title substring
  '*' | all                Batch: ALL eligible windows (quote '*' in zsh)
  <glob>                   Batch: wildcard match with * or ? (e.g. 'Term*', '*Chrome*')
  re:<expr> | /<expr>/     Batch: case-insensitive regex match (e.g. '/Safari|Firefox/')
  -a, --app <pattern>      Batch: ALL windows of matching app(s) or 'current' (frontmost app)
  --all                    Batch: ALL windows matching filters
  --from-space <space>     Batch: ALL windows currently on <space>

Display forms:
  <index> | <id>           0-based display index or CGDirectDisplayID
  <name> | <uuid-prefix>   Display name substring or UUID prefix
  next | prev | other      Cycle to another online display
  main | active            Main or active menu-bar display

Space forms (--space; always on the window's display):
  <N>                      The Space's number on the display (1 is the leftmost)
  next | prev              The Space right or left of the window's Space
  first | last-space       First or last Space on the display
  current                  The Space the display shows now (brings the window here)
  back                     The Space the display showed before the last switch
  id:<space_id> | <uuid>   SkyLight ManagedSpaceID, or Space UUID / unique prefix

Options:
  -a, --app <pattern>      Move ALL windows matching app name or bundle ID
  --title <pattern>        Narrow selection by window title (string, glob, or regex)
  --all                    Move ALL matching windows
  --regex                  Treat window/--app/--title patterns as regular expressions
  --from-space <space>     Select source windows currently on <space>
  -d, --display <target>   Scope batch selection to one display
  -p, --position <mode>    Display moves: fit (default), center, keep, maximize
  --raise                  Display moves: raise and focus the window after moving
  -s, --space <space>      Move to this Space of the window's display instead
  --follow                 With --space: then switch to that Space (Dock hotkeys,
                           read back; needs Accessibility, checked before moving)
  -t, --timeout <sec>      Read-back timeout in seconds (default: 3.0)
  -n, --dry-run            Resolve window(s) and target without moving
  -j, --json               Output transaction result as JSON
  -v, --verbose            Diagnostics on stderr
  -q, --quiet              Suppress stdout text

Exit codes (--space): 0 moved and read back (or already there), 1 not found /
no SIP-safe method / no Accessibility for --follow, 2 usage, 3 refused (fullscreen
window or Space, window on every Space, next/prev past the edge), 4 unconfirmed.

Examples:
  \(TOOL_NAME) move focused next
  \(TOOL_NAME) move Safari "LG" --position maximize --raise
  \(TOOL_NAME) move 151088 0 --position center -j
  \(TOOL_NAME) move front --space 3
  \(TOOL_NAME) move front --space next --follow
  \(TOOL_NAME) move 151088 --space current -j          # bring it to the Space you're on
  \(TOOL_NAME) move "*" --space current                # bring ALL desktop windows to current Space
  \(TOOL_NAME) move all --space 1                      # consolidate ALL desktop windows to Space 1
  \(TOOL_NAME) move --app Terminal --space 2           # move ALL Terminal windows to Space 2
  \(TOOL_NAME) move --from-space 2 --space 1           # vacate Space 2 into Space 1
  \(TOOL_NAME) move --app "/Safari|Firefox/" --space 3 # move all browsers via regex
""")
    case "open", "launch":
        print("""
Usage: \(TOOL_NAME) open <target> [options] [-- <args...>]

Switches to a chosen Space (if --space is given, verified via read-back) and
opens an application, file, or URL there.

Options:
  -s, --space <target>     Switch to this Space before opening
  -d, --display <target>   Display for --space
  -b, --bundle <id>        Open application by bundle identifier
  --new                    Launch a new application instance (open -n)
  -g, --background         Do not bring the application to foreground (open -g)
  -w, --wait               Wait for the application to exit (open -W)
  -e, --env KEY=VAL        Pass environment variable (repeatable)
  --args ...               Pass remaining arguments to the app (or use --)
  -t, --timeout <sec>      Space switch read-back timeout (default: 3.0)
  -n, --dry-run            Preview switch and open command without running
  -j, --json               Output result as JSON
  -v, --verbose            Diagnostics on stderr
  -q, --quiet              Suppress stdout text

Examples:
  \(TOOL_NAME) open Safari --space 3
  \(TOOL_NAME) open "https://example.com" --space 2
  \(TOOL_NAME) open Terminal --space 4 --new --env FOO=bar
""")
    case "watch":
        print("""
Usage: \(TOOL_NAME) watch [options]

Streams live Space switches (line-buffered stdout). Exits 0 on Ctrl-C.

Options:
  -d, --display <target>   Watch only one display
  -j, --json               Emit line-delimited JSON (NDJSON)
  -v, --verbose            Diagnostics on stderr
  -q, --quiet              Suppress stdout text

Examples:
  \(TOOL_NAME) watch
  \(TOOL_NAME) watch -j | jq -r '.now.index'
""")
    default:
        printGlobalHelp()
    }
}

// MARK: - Argument Parsing & Entrypoint

func main() {
    let rawArgs = Array(CommandLine.arguments.dropFirst())
    if rawArgs.isEmpty {
        printGlobalHelp()
        exit(ExitCode.usage)
    }

    // Extract global flags while respecting `--` separator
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

    if wantVersion {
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

    case "help":
        if let sub = rest.first {
            printCommandHelp(sub.lowercased())
        } else {
            printGlobalHelp()
        }
        exit(ExitCode.ok)

    case "list", "ls":
        cmdList(rest)

    case "current", "status":
        cmdCurrent(rest)

    case "windows", "win", "wins":
        cmdWindows(rest)

    case "switch", "go", "focus":
        cmdSwitch(rest)

    case "move", "move-window":
        cmdMove(rest)

    case "open", "launch":
        cmdOpen(rest)

    case "watch":
        cmdWatch(rest)

    default:
        if cmd.hasPrefix("-") {
            fail("unknown option '\(cmd)'", code: ExitCode.usage)
        }
        fail("unknown command '\(cmd)'. Available: list, current, windows, switch, move, open, watch, help", code: ExitCode.usage)
    }
}

main()
