// defaults-tool - native, read-back-verified macOS CFPreferences / plist CLI.
//
// Commands: domains, get, set, toggle, delete, search, export, diff, audit, check,
//           apply, snapshot, rollback, watch, logs, alias, reload, version, help.
//
// Features:
//   - Exact CoreFoundation type fidelity (CFBoolean vs Int vs Float vs Date vs Data)
//   - Full read-back verification on mutations (idempotent changed:false, exit 4 unconfirmed)
//   - Canonical, diffable, pipeable JSON manifests (stdin `-`, $type wrappers, $delete directives)
//   - Automatic pre-apply snapshots and exact rollback (including deleting newly added keys)
//   - Live key-level change watcher (`watch` / `tail`) and `cfprefsd` Unified Log streaming (`logs`)
//   - Shared macos-gui wildcard/regex matching, domain aliases, nested `--path`, and safe GUI reloads

import Foundation
import CoreFoundation
import MachO
import Darwin

let TOOL_NAME = "defaults-tool"
let TOOL_VERSION = "0.1.0"
let SUITE_NAME = "macos-gui"
let MANIFEST_SCHEMA_VERSION = 1

// MARK: - Build Provenance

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

// MARK: - Standard Exit Codes & Global Flags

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
var forceMode = false
var currentHostMode = false
var timeoutSec: Double = 2.0
var helpTopic = ""

// MARK: - Output Helpers

func warn(_ msg: String) { fputs(msg + "\n", stderr) }
func vlog(_ msg: String) { if verboseMode { warn("\(TOOL_NAME): \(msg)") } }
func say(_ msg: String) { if !quietMode { print(msg); fflush(stdout) } }

let isoFormatterFrac: ISO8601DateFormatter = {
    let f = ISO8601DateFormatter()
    f.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
    return f
}()

let isoFormatterBasic: ISO8601DateFormatter = {
    let f = ISO8601DateFormatter()
    f.formatOptions = [.withInternetDateTime]
    return f
}()

func nowISO8601() -> String { isoFormatterFrac.string(from: Date()) }

func parseISO8601(_ str: String) -> Date? {
    if let d = isoFormatterFrac.date(from: str) { return d }
    if let d = isoFormatterBasic.date(from: str) { return d }
    return nil
}

func emitJSON(_ obj: Any) {
    guard JSONSerialization.isValidJSONObject(obj),
          let data = try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys, .withoutEscapingSlashes]),
          let str = String(data: data, encoding: .utf8) else {
        fputs("{\"code\":1,\"error\":\"failed to serialize JSON\",\"success\":false}\n", stdout)
        fflush(stdout)
        return
    }
    print(str)
    fflush(stdout)
}

func prettyJSONString(_ obj: Any) -> String? {
    guard JSONSerialization.isValidJSONObject(obj),
          let data = try? JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys, .prettyPrinted, .withoutEscapingSlashes]) else {
        return nil
    }
    return String(data: data, encoding: .utf8)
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

func macOSVersionString() -> String {
    let v = ProcessInfo.processInfo.operatingSystemVersion
    return "\(v.majorVersion).\(v.minorVersion).\(v.patchVersion)"
}

func ms(since start: Date) -> Int { Int((Date().timeIntervalSince(start) * 1000.0).rounded()) }

// MARK: - Wildcard / Glob / Regex Pattern Matching (Shared Suite Contract)

func isAllKeyword(_ raw: String) -> Bool {
    let s = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    return s == "*" || s == "{*}" || s == "all"
}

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
}

// MARK: - XDG Paths & Domain Aliases

func expandTilde(_ path: String) -> String {
    (path as NSString).expandingTildeInPath
}

func xdgConfigDir() -> URL {
    if let env = ProcessInfo.processInfo.environment["XDG_CONFIG_HOME"], !env.isEmpty {
        return URL(fileURLWithPath: expandTilde(env), isDirectory: true).appendingPathComponent("macos-gui", isDirectory: true)
    }
    return FileManager.default.homeDirectoryForCurrentUser
        .appendingPathComponent(".config/macos-gui", isDirectory: true)
}

func xdgStateDir() -> URL {
    if let env = ProcessInfo.processInfo.environment["XDG_STATE_HOME"], !env.isEmpty {
        return URL(fileURLWithPath: expandTilde(env), isDirectory: true).appendingPathComponent("macos-gui", isDirectory: true)
    }
    return FileManager.default.homeDirectoryForCurrentUser
        .appendingPathComponent(".local/state/macos-gui", isDirectory: true)
}

func aliasesFileURL() -> URL {
    xdgConfigDir().appendingPathComponent("defaults_aliases.json")
}

func snapshotsDirURL() -> URL {
    xdgStateDir().appendingPathComponent("defaults_snapshots", isDirectory: true)
}

let BUILTIN_DOMAIN_ALIASES: [String: String] = [
    "global": "NSGlobalDomain",
    "keyboard": "NSGlobalDomain",
    "dock": "com.apple.dock",
    "finder": "com.apple.finder",
    "spaces": "com.apple.spaces",
    "wm": "com.apple.WindowManager",
    "windowmanager": "com.apple.WindowManager",
    "screencapture": "com.apple.screencapture",
    "screenshot": "com.apple.screencapture",
    "trackpad": "com.apple.AppleMultitouchTrackpad",
    "mouse": "com.apple.driver.AppleHIDMouse",
    "controlcenter": "com.apple.controlcenter",
    "systemuiserver": "com.apple.systemuiserver",
    "spotlight": "com.apple.Spotlight",
    "clock": "com.apple.menuextra.clock",
    "loginwindow": "com.apple.loginwindow",
    "accessibility": "com.apple.universalaccess",
    "terminal": "com.apple.Terminal",
    "safari": "com.apple.Safari",
    "activitymonitor": "com.apple.ActivityMonitor",
    "desktopservices": "com.apple.desktopservices",
    "launchservices": "com.apple.LaunchServices",
    "hitoolbox": "com.apple.HIToolbox",
    "notifications": "com.apple.ncprefs",
]

let DOMAIN_RELOAD_SERVICES: [String: [String]] = [
    "com.apple.dock": ["Dock"],
    "com.apple.spaces": ["Dock"],
    "com.apple.finder": ["Finder"],
    "com.apple.systemuiserver": ["SystemUIServer"],
    "com.apple.screencapture": ["SystemUIServer"],
    "com.apple.controlcenter": ["ControlCenter"],
    "com.apple.menuextra.clock": ["ControlCenter", "SystemUIServer"],
    "com.apple.WindowManager": ["WindowManager"],
    "com.apple.Spotlight": ["Spotlight"],
    "com.apple.ncprefs": ["NotificationCenter"],
    "com.apple.notificationcenterui": ["NotificationCenter"],
]

func loadUserAliases() -> [String: String] {
    let url = aliasesFileURL()
    guard let data = try? Data(contentsOf: url),
          let obj = try? JSONSerialization.jsonObject(with: data) as? [String: String] else {
        return [:]
    }
    return obj
}

func saveUserAliases(_ aliases: [String: String]) throws {
    let url = aliasesFileURL()
    try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
    let data = try JSONSerialization.data(withJSONObject: aliases, options: [.sortedKeys, .prettyPrinted, .withoutEscapingSlashes])
    try data.write(to: url, options: .atomic)
}

func effectiveAliases() -> [String: String] {
    var merged = BUILTIN_DOMAIN_ALIASES
    for (k, v) in loadUserAliases() {
        merged[k.lowercased()] = v
    }
    return merged
}

func reverseAliasMap() -> [String: String] {
    var rev: [String: String] = [:]
    // Prefer built-in primary names first, then user aliases override
    for (alias, domain) in BUILTIN_DOMAIN_ALIASES.sorted(by: { $0.key < $1.key }) {
        if rev[domain] == nil { rev[domain] = alias }
    }
    for (alias, domain) in loadUserAliases().sorted(by: { $0.key < $1.key }) {
        rev[domain] = alias
    }
    return rev
}

// MARK: - Exact Typed Plist Value Model

enum DefaultsError: Error, CustomStringConvertible {
    case message(String, Int32)

    var description: String {
        switch self { case .message(let m, _): return m }
    }

    var code: Int32 {
        switch self { case .message(_, let c): return c }
    }
}

indirect enum PlistValue: Equatable {
    case bool(Bool)
    case int(Int64)
    case float(Double)
    case string(String)
    case date(Date)
    case data(Data)
    case array([PlistValue])
    case dict([String: PlistValue])

    var typeName: String {
        switch self {
        case .bool: return "bool"
        case .int: return "int"
        case .float: return "float"
        case .string: return "string"
        case .date: return "date"
        case .data: return "data"
        case .array: return "array"
        case .dict: return "dict"
        }
    }

    static func == (lhs: PlistValue, rhs: PlistValue) -> Bool {
        switch (lhs, rhs) {
        case (.bool(let a), .bool(let b)): return a == b
        case (.int(let a), .int(let b)): return a == b
        case (.float(let a), .float(let b)):
            if a.isNaN && b.isNaN { return true }
            return abs(a - b) <= 1e-9 * max(1.0, max(abs(a), abs(b)))
        case (.string(let a), .string(let b)): return a == b
        case (.date(let a), .date(let b)): return abs(a.timeIntervalSince(b)) < 0.001
        case (.data(let a), .data(let b)): return a == b
        case (.array(let a), .array(let b)): return a == b
        case (.dict(let a), .dict(let b)): return a == b
        default: return false
        }
    }

    /// Convert any CoreFoundation / Foundation plist object with exact CFBoolean vs CFNumber fidelity.
    static func fromPlistObject(_ obj: Any) -> PlistValue {
        let cf = obj as CFTypeRef
        let tid = CFGetTypeID(cf)
        if tid == CFBooleanGetTypeID() {
            return .bool(CFBooleanGetValue((cf as! CFBoolean)))
        }
        if tid == CFNumberGetTypeID() {
            let num = cf as! CFNumber
            if CFNumberIsFloatType(num) {
                return .float((obj as! NSNumber).doubleValue)
            } else {
                return .int((obj as! NSNumber).int64Value)
            }
        }
        if let s = obj as? String { return .string(s) }
        if let d = obj as? Date { return .date(d) }
        if let d = obj as? Data { return .data(d) }
        if let a = obj as? [Any] { return .array(a.map(PlistValue.fromPlistObject)) }
        if let dict = obj as? [String: Any] {
            var out: [String: PlistValue] = [:]
            out.reserveCapacity(dict.count)
            for (k, v) in dict { out[k] = PlistValue.fromPlistObject(v) }
            return .dict(out)
        }
        return .string(String(describing: obj))
    }

    /// Convert back to CoreFoundation/PropertyList object preserving exact CFBoolean/CFNumber types.
    func toPlistObject() -> Any {
        switch self {
        case .bool(let b):
            return (b ? kCFBooleanTrue : kCFBooleanFalse)!
        case .int(let i):
            return NSNumber(value: i)
        case .float(let f):
            return NSNumber(value: f)
        case .string(let s):
            return s
        case .date(let d):
            return d
        case .data(let d):
            return d
        case .array(let a):
            return a.map { $0.toPlistObject() }
        case .dict(let d):
            var out: [String: Any] = [:]
            out.reserveCapacity(d.count)
            for (k, v) in d { out[k] = v.toPlistObject() }
            return out
        }
    }

    /// Canonical, lossless JSON representation (uses `$type` wrapper only for non-JSON plist types).
    func toJSON() -> Any {
        switch self {
        case .bool(let b):
            return (b ? kCFBooleanTrue : kCFBooleanFalse)!
        case .int(let i):
            return NSNumber(value: i)
        case .float(let f):
            if f.isFinite {
                return NSNumber(value: f)
            }
            return ["$type": "float", "value": String(f)]
        case .string(let s):
            return s
        case .date(let d):
            return ["$type": "date", "iso8601": isoFormatterFrac.string(from: d)]
        case .data(let d):
            return ["$type": "data", "base64": d.base64EncodedString()]
        case .array(let a):
            return a.map { $0.toJSON() }
        case .dict(let d):
            var out: [String: Any] = [:]
            out.reserveCapacity(d.count)
            for (k, v) in d { out[k] = v.toJSON() }
            return out
        }
    }

    /// Parse canonical JSON representation (including explicit `$type` wrappers).
    static func fromJSON(_ obj: Any) throws -> PlistValue {
        if let dict = obj as? [String: Any], let explicitType = dict["$type"] as? String {
            switch explicitType.lowercased() {
            case "data":
                guard let b64 = dict["base64"] as? String, let d = Data(base64Encoded: b64) else {
                    throw DefaultsError.message("invalid $type:data object (expected base64 string)", ExitCode.usage)
                }
                return .data(d)
            case "date":
                guard let iso = dict["iso8601"] as? String, let dt = parseISO8601(iso) else {
                    throw DefaultsError.message("invalid $type:date object (expected ISO-8601 string)", ExitCode.usage)
                }
                return .date(dt)
            case "bool", "boolean":
                if let b = dict["value"] as? Bool { return .bool(b) }
                if let s = dict["value"] as? String { return try parseBoolString(s) }
                throw DefaultsError.message("invalid $type:bool value", ExitCode.usage)
            case "int", "integer":
                if let n = dict["value"] as? NSNumber { return .int(n.int64Value) }
                if let s = dict["value"] as? String, let i = Int64(s) { return .int(i) }
                throw DefaultsError.message("invalid $type:int value", ExitCode.usage)
            case "float", "double", "real":
                if let n = dict["value"] as? NSNumber { return .float(n.doubleValue) }
                if let s = dict["value"] as? String, let f = Double(s) { return .float(f) }
                throw DefaultsError.message("invalid $type:float value", ExitCode.usage)
            case "string":
                if let s = dict["value"] as? String { return .string(s) }
                throw DefaultsError.message("invalid $type:string value", ExitCode.usage)
            default:
                throw DefaultsError.message("unknown $type '\(explicitType)'", ExitCode.usage)
            }
        }
        let cf = obj as CFTypeRef
        let tid = CFGetTypeID(cf)
        if tid == CFBooleanGetTypeID() {
            return .bool(CFBooleanGetValue((cf as! CFBoolean)))
        }
        if tid == CFNumberGetTypeID() {
            let num = cf as! CFNumber
            if CFNumberIsFloatType(num) {
                return .float((obj as! NSNumber).doubleValue)
            } else {
                return .int((obj as! NSNumber).int64Value)
            }
        }
        if let s = obj as? String { return .string(s) }
        if let a = obj as? [Any] { return .array(try a.map(PlistValue.fromJSON)) }
        if let dict = obj as? [String: Any] {
            var out: [String: PlistValue] = [:]
            for (k, v) in dict {
                if v is NSNull {
                    throw DefaultsError.message("null is not a valid plist value for key '\(k)' (use {\"$delete\":true} to delete)", ExitCode.usage)
                }
                out[k] = try PlistValue.fromJSON(v)
            }
            return .dict(out)
        }
        if obj is NSNull {
            throw DefaultsError.message("null is not a valid plist value", ExitCode.usage)
        }
        throw DefaultsError.message("unsupported JSON value: \(obj)", ExitCode.usage)
    }

    static func parseBoolString(_ raw: String) throws -> PlistValue {
        switch raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased() {
        case "true", "yes", "on", "1": return .bool(true)
        case "false", "no", "off", "0": return .bool(false)
        default:
            throw DefaultsError.message("invalid boolean '\(raw)' (expected true|false|yes|no|on|off|1|0)", ExitCode.usage)
        }
    }

    static func parseDataString(_ raw: String) throws -> PlistValue {
        let s = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if s.lowercased().hasPrefix("hex:") {
            let hex = String(s.dropFirst(4)).replacingOccurrences(of: " ", with: "")
            guard hex.count % 2 == 0 else {
                throw DefaultsError.message("invalid hex data '\(raw)' (odd length)", ExitCode.usage)
            }
            var data = Data(capacity: hex.count / 2)
            var idx = hex.startIndex
            while idx < hex.endIndex {
                let next = hex.index(idx, offsetBy: 2)
                guard let byte = UInt8(hex[idx..<next], radix: 16) else {
                    throw DefaultsError.message("invalid hex byte in '\(raw)'", ExitCode.usage)
                }
                data.append(byte)
                idx = next
            }
            return .data(data)
        }
        let b64 = s.lowercased().hasPrefix("base64:") ? String(s.dropFirst(7)) : s
        guard let d = Data(base64Encoded: b64) else {
            throw DefaultsError.message("invalid base64 data '\(raw)'", ExitCode.usage)
        }
        return .data(d)
    }

    static func parseJSONString(_ raw: String) throws -> PlistValue {
        guard let data = raw.data(using: .utf8) else {
            throw DefaultsError.message("invalid UTF-8 JSON input", ExitCode.usage)
        }
        do {
            let obj = try JSONSerialization.jsonObject(with: data, options: [.fragmentsAllowed])
            return try PlistValue.fromJSON(obj)
        } catch let e as DefaultsError {
            throw e
        } catch {
            throw DefaultsError.message("invalid JSON value: \(error.localizedDescription)", ExitCode.usage)
        }
    }

    /// Parse CLI string value with explicit `--type`, existing-key type preservation, or smart inference.
    static func parseCLIValue(_ raw: String, explicitType: String?, existingType: String?) throws -> PlistValue {
        if let t = explicitType?.lowercased() {
            switch t {
            case "bool", "boolean":
                return try parseBoolString(raw)
            case "int", "integer":
                guard let i = Int64(raw.trimmingCharacters(in: .whitespacesAndNewlines)) else {
                    throw DefaultsError.message("invalid integer '\(raw)'", ExitCode.usage)
                }
                return .int(i)
            case "float", "double", "real":
                guard let f = Double(raw.trimmingCharacters(in: .whitespacesAndNewlines)) else {
                    throw DefaultsError.message("invalid float '\(raw)'", ExitCode.usage)
                }
                return .float(f)
            case "string", "str":
                return .string(raw)
            case "date":
                guard let dt = parseISO8601(raw.trimmingCharacters(in: .whitespacesAndNewlines)) else {
                    throw DefaultsError.message("invalid ISO-8601 date '\(raw)' (e.g. 2026-12-09T00:00:00Z)", ExitCode.usage)
                }
                return .date(dt)
            case "data":
                return try parseDataString(raw)
            case "json":
                return try parseJSONString(raw)
            case "array":
                let v = try parseJSONString(raw)
                guard case .array = v else {
                    throw DefaultsError.message("expected JSON array for --type array", ExitCode.usage)
                }
                return v
            case "dict", "object":
                let v = try parseJSONString(raw)
                guard case .dict = v else {
                    throw DefaultsError.message("expected JSON object for --type dict", ExitCode.usage)
                }
                return v
            default:
                throw DefaultsError.message("unknown --type '\(t)' (expected bool|int|float|string|date|data|array|dict|json)", ExitCode.usage)
            }
        }

        // Preserve existing key type if compatible (prevents classic `defaults write` type-clobber bug!)
        if let existing = existingType {
            switch existing {
            case "bool":
                if let b = try? parseBoolString(raw) { return b }
            case "int":
                if let i = Int64(raw.trimmingCharacters(in: .whitespacesAndNewlines)) { return .int(i) }
            case "float":
                if let f = Double(raw.trimmingCharacters(in: .whitespacesAndNewlines)) { return .float(f) }
            case "string":
                return .string(raw)
            case "date":
                if let dt = parseISO8601(raw.trimmingCharacters(in: .whitespacesAndNewlines)) { return .date(dt) }
            default:
                break
            }
        }

        // Smart inference for brand-new keys
        let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        switch trimmed.lowercased() {
        case "true": return .bool(true)
        case "false": return .bool(false)
        default: break
        }
        if let i = Int64(trimmed), String(i) == trimmed {
            return .int(i)
        }
        if trimmed.contains("."), let f = Double(trimmed), f.isFinite {
            return .float(f)
        }
        return .string(raw)
    }

    func rawString() -> String {
        switch self {
        case .bool(let b): return b ? "true" : "false"
        case .int(let i): return String(i)
        case .float(let f): return String(f)
        case .string(let s): return s
        case .date(let d): return isoFormatterFrac.string(from: d)
        case .data(let d): return d.base64EncodedString()
        case .array, .dict:
            if let data = try? JSONSerialization.data(withJSONObject: self.toJSON(), options: [.sortedKeys, .withoutEscapingSlashes]),
               let str = String(data: data, encoding: .utf8) {
                return str
            }
            return ""
        }
    }

    func humanSummary(maxLen: Int = 100) -> String {
        let s: String
        switch self {
        case .bool(let b): s = b ? "true" : "false"
        case .int(let i): s = String(i)
        case .float(let f): s = String(f)
        case .string(let str): s = "\"\(str)\""
        case .date(let d): s = isoFormatterFrac.string(from: d)
        case .data(let d): s = "<data \(d.count)B>"
        case .array(let a):
            if a.isEmpty { s = "[]" }
            else { s = "[\(a.count) items] " + rawString() }
        case .dict(let d):
            if d.isEmpty { s = "{}" }
            else { s = "{\(d.count) keys} " + rawString() }
        }
        if s.count > maxLen {
            return String(s.prefix(maxLen - 1)) + "…"
        }
        return s
    }
}

// MARK: - Nested Path Traversal (--path a.b.0.c)

func splitKeyPath(_ path: String) -> [String] {
    var parts: [String] = []
    var cur = ""
    var escaping = false
    for ch in path {
        if escaping {
            cur.append(ch)
            escaping = false
        } else if ch == "\\" {
            escaping = true
        } else if ch == "." {
            parts.append(cur)
            cur = ""
        } else {
            cur.append(ch)
        }
    }
    if escaping { cur.append("\\") }
    parts.append(cur)
    return parts.filter { !$0.isEmpty }
}

func getNestedValue(_ root: PlistValue, path: [String]) -> PlistValue? {
    var cur = root
    for seg in path {
        switch cur {
        case .dict(let d):
            guard let next = d[seg] else { return nil }
            cur = next
        case .array(let a):
            guard let idx = Int(seg), idx >= 0, idx < a.count else { return nil }
            cur = a[idx]
        default:
            return nil
        }
    }
    return cur
}

func setNestedValue(_ root: PlistValue?, path: [String], newValue: PlistValue) throws -> PlistValue {
    guard let first = path.first else { return newValue }
    let rest = Array(path.dropFirst())
    if let cur = root {
        switch cur {
        case .dict(var d):
            d[first] = try setNestedValue(d[first], path: rest, newValue: newValue)
            return .dict(d)
        case .array(var a):
            guard let idx = Int(first), idx >= 0, idx < a.count else {
                throw DefaultsError.message("array index '\(first)' out of bounds (count \(a.count))", ExitCode.usage)
            }
            a[idx] = try setNestedValue(a[idx], path: rest, newValue: newValue)
            return .array(a)
        default:
            throw DefaultsError.message("cannot traverse path segment '\(first)' through non-container (\(cur.typeName))", ExitCode.usage)
        }
    } else {
        // Create intermediate dictionary
        var d: [String: PlistValue] = [:]
        d[first] = try setNestedValue(nil, path: rest, newValue: newValue)
        return .dict(d)
    }
}

func deleteNestedValue(_ root: PlistValue, path: [String]) throws -> (PlistValue, Bool) {
    guard let first = path.first else {
        return (root, false)
    }
    let rest = Array(path.dropFirst())
    switch root {
    case .dict(var d):
        if rest.isEmpty {
            let existed = d.removeValue(forKey: first) != nil
            return (.dict(d), existed)
        }
        guard let child = d[first] else { return (.dict(d), false) }
        let (updated, existed) = try deleteNestedValue(child, path: rest)
        d[first] = updated
        return (.dict(d), existed)
    case .array(var a):
        guard let idx = Int(first), idx >= 0, idx < a.count else {
            return (.array(a), false)
        }
        if rest.isEmpty {
            a.remove(at: idx)
            return (.array(a), true)
        }
        let (updated, existed) = try deleteNestedValue(a[idx], path: rest)
        a[idx] = updated
        return (.array(a), existed)
    default:
        return (root, false)
    }
}

// MARK: - Domain Target & CFPreferences / Plist Storage Engine

enum DomainTarget: Equatable {
    case global
    case named(String)
    case file(String)

    var displayName: String {
        switch self {
        case .global: return "NSGlobalDomain"
        case .named(let s): return s
        case .file(let p): return p
        }
    }

    var cfAppID: CFString? {
        switch self {
        case .global: return kCFPreferencesAnyApplication
        case .named(let s): return s as CFString
        case .file: return nil
        }
    }

    var isFile: Bool {
        if case .file = self { return true }
        return false
    }

    func backingPlistPath(currentHost: Bool) -> String? {
        switch self {
        case .file(let p): return p
        case .global:
            let base = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Preferences")
            if currentHost { return nil }
            return base.appendingPathComponent(".GlobalPreferences.plist").path
        case .named(let s):
            let base = FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent("Library/Preferences")
            if currentHost { return nil }
            return base.appendingPathComponent("\(s).plist").path
        }
    }
}

func resolveDomain(_ raw: String) -> DomainTarget {
    let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
    if trimmed.isEmpty {
        fail("domain name cannot be empty", code: ExitCode.usage)
    }
    if trimmed == "-g" || trimmed == "NSGlobalDomain" || trimmed == "Apple Global Domain" || trimmed == ".GlobalPreferences" {
        return .global
    }
    // Check user & built-in aliases first (unless it explicitly looks like a file path)
    let looksLikePath = trimmed.hasPrefix("/") || trimmed.hasPrefix("./") || trimmed.hasPrefix("../") || trimmed.hasPrefix("~/") || trimmed.hasSuffix(".plist")
    if looksLikePath {
        let expanded = expandTilde(trimmed)
        let absPath = URL(fileURLWithPath: expanded).standardizedFileURL.path
        return .file(absPath)
    }
    let aliases = effectiveAliases()
    if let mapped = aliases[trimmed.lowercased()] {
        if mapped == "NSGlobalDomain" { return .global }
        return .named(mapped)
    }
    return .named(trimmed)
}

func cfHost(_ currentHost: Bool) -> CFString {
    currentHost ? kCFPreferencesCurrentHost : kCFPreferencesAnyHost
}

struct DomainInfo {
    let domain: String
    let alias: String?
    let plistPath: String?
    let existsOnDisk: Bool
    let keyCount: Int?
}

enum PrefsStore {
    static func listDomains(currentHost: Bool, withCounts: Bool) -> [DomainInfo] {
        var names = Set<String>()
        names.insert("NSGlobalDomain")

        // 1. Supplement from `/usr/bin/defaults domains` (catches cfprefsd-registered domains)
        let proc = Process()
        proc.executableURL = URL(fileURLWithPath: "/usr/bin/defaults")
        proc.arguments = currentHost ? ["-currentHost", "domains"] : ["domains"]
        let pipe = Pipe()
        proc.standardOutput = pipe
        proc.standardError = FileHandle.nullDevice
        proc.standardInput = FileHandle.nullDevice
        if (try? proc.run()) != nil {
            let data = pipe.fileHandleForReading.readDataToEndOfFile()
            proc.waitUntilExit()
            if proc.terminationStatus == 0, let text = String(data: data, encoding: .utf8) {
                for raw in text.split(separator: ",") {
                    let dom = raw.trimmingCharacters(in: .whitespacesAndNewlines)
                    if dom == "kCFPreferencesAnyApplication" || dom == ".GlobalPreferences" {
                        names.insert("NSGlobalDomain")
                    } else if !dom.isEmpty {
                        names.insert(dom)
                    }
                }
            }
        }

        // 2. Supplement by scanning ~/Library/Preferences (or ByHost)
        let prefsDir = FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent(currentHost ? "Library/Preferences/ByHost" : "Library/Preferences")
        if let files = try? FileManager.default.contentsOfDirectory(atPath: prefsDir.path) {
            for f in files where f.hasSuffix(".plist") {
                if f.hasPrefix(".GlobalPreferences") {
                    names.insert("NSGlobalDomain")
                    continue
                }
                if currentHost {
                    // Strip .<UUID>.plist suffix in ByHost
                    let base = String(f.dropLast(6))
                    if let lastDot = base.lastIndex(of: ".") {
                        let dom = String(base[..<lastDot])
                        if !dom.isEmpty { names.insert(dom) }
                    }
                } else {
                    let dom = String(f.dropLast(6))
                    if !dom.isEmpty && !dom.hasPrefix(".") { names.insert(dom) }
                }
            }
        }

        let revAliases = reverseAliasMap()
        let fm = FileManager.default
        return names.sorted().map { name in
            let target = name == "NSGlobalDomain" ? DomainTarget.global : DomainTarget.named(name)
            let pPath = target.backingPlistPath(currentHost: currentHost)
            let exists = pPath.map { fm.fileExists(atPath: $0) } ?? false
            var count: Int? = nil
            if withCounts {
                if let d = try? readDomain(target, currentHost: currentHost) {
                    count = d.count
                }
            }
            return DomainInfo(
                domain: name,
                alias: revAliases[name],
                plistPath: pPath,
                existsOnDisk: exists,
                keyCount: count
            )
        }
    }

    static func readPlistFile(_ path: String) throws -> [String: PlistValue] {
        let fm = FileManager.default
        guard fm.fileExists(atPath: path) else {
            return [:]
        }
        let data: Data
        do {
            data = try Data(contentsOf: URL(fileURLWithPath: path))
        } catch {
            throw DefaultsError.message("cannot read plist '\(path)': \(error.localizedDescription)", ExitCode.failed)
        }
        if data.isEmpty { return [:] }
        do {
            var fmt: PropertyListSerialization.PropertyListFormat = .binary
            let obj = try PropertyListSerialization.propertyList(from: data, options: [], format: &fmt)
            guard let dict = obj as? [String: Any] else {
                throw DefaultsError.message("plist '\(path)' root is not a dictionary", ExitCode.failed)
            }
            var out: [String: PlistValue] = [:]
            out.reserveCapacity(dict.count)
            for (k, v) in dict { out[k] = PlistValue.fromPlistObject(v) }
            return out
        } catch let e as DefaultsError {
            throw e
        } catch {
            throw DefaultsError.message("failed to parse plist '\(path)': \(error.localizedDescription)", ExitCode.failed)
        }
    }

    static func writePlistFile(_ path: String, dict: [String: PlistValue]) throws {
        let url = URL(fileURLWithPath: path)
        var format: PropertyListSerialization.PropertyListFormat = .binary
        if let existing = try? Data(contentsOf: url), !existing.isEmpty {
            _ = try? PropertyListSerialization.propertyList(from: existing, options: [], format: &format)
        }
        var rawDict: [String: Any] = [:]
        rawDict.reserveCapacity(dict.count)
        for (k, v) in dict { rawDict[k] = v.toPlistObject() }
        do {
            try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
            let data = try PropertyListSerialization.data(fromPropertyList: rawDict, format: format, options: 0)
            try data.write(to: url, options: .atomic)
        } catch {
            throw DefaultsError.message("failed to write plist '\(path)': \(error.localizedDescription)", ExitCode.failed)
        }
    }

    static func readDomain(_ target: DomainTarget, currentHost: Bool) throws -> [String: PlistValue] {
        switch target {
        case .file(let path):
            return try readPlistFile(path)
        case .global, .named:
            guard let appID = target.cfAppID else { return [:] }
            let host = cfHost(currentHost)
            CFPreferencesSynchronize(appID, kCFPreferencesCurrentUser, host)
            guard let cfDict = CFPreferencesCopyMultiple(nil, appID, kCFPreferencesCurrentUser, host) as? [String: Any] else {
                return [:]
            }
            var out: [String: PlistValue] = [:]
            out.reserveCapacity(cfDict.count)
            for (k, v) in cfDict { out[k] = PlistValue.fromPlistObject(v) }
            return out
        }
    }

    static func readKey(_ target: DomainTarget, key: String, currentHost: Bool, effective: Bool = false) throws -> PlistValue? {
        switch target {
        case .file(let path):
            let dict = try readPlistFile(path)
            return dict[key]
        case .global, .named:
            guard let appID = target.cfAppID else { return nil }
            let host = cfHost(currentHost)
            CFPreferencesSynchronize(appID, kCFPreferencesCurrentUser, host)
            let raw: CFPropertyList?
            if effective {
                raw = CFPreferencesCopyAppValue(key as CFString, appID)
            } else {
                raw = CFPreferencesCopyValue(key as CFString, appID, kCFPreferencesCurrentUser, host)
            }
            guard let val = raw else { return nil }
            return PlistValue.fromPlistObject(val)
        }
    }

    static func writeKey(_ target: DomainTarget, key: String, value: PlistValue, currentHost: Bool) throws {
        switch target {
        case .file(let path):
            var dict = try readPlistFile(path)
            dict[key] = value
            try writePlistFile(path, dict: dict)
        case .global, .named:
            guard let appID = target.cfAppID else { return }
            let host = cfHost(currentHost)
            let cfVal = value.toPlistObject() as CFPropertyList
            CFPreferencesSetValue(key as CFString, cfVal, appID, kCFPreferencesCurrentUser, host)
            if !CFPreferencesSynchronize(appID, kCFPreferencesCurrentUser, host) {
                vlog("CFPreferencesSynchronize returned false for \(target.displayName)")
            }
        }
    }

    static func deleteKey(_ target: DomainTarget, key: String, currentHost: Bool) throws {
        switch target {
        case .file(let path):
            var dict = try readPlistFile(path)
            dict.removeValue(forKey: key)
            try writePlistFile(path, dict: dict)
        case .global, .named:
            guard let appID = target.cfAppID else { return }
            let host = cfHost(currentHost)
            CFPreferencesSetValue(key as CFString, nil, appID, kCFPreferencesCurrentUser, host)
            _ = CFPreferencesSynchronize(appID, kCFPreferencesCurrentUser, host)
        }
    }

    static func deleteDomain(_ target: DomainTarget, currentHost: Bool) throws -> Int {
        switch target {
        case .file(let path):
            let existing = try readPlistFile(path)
            if FileManager.default.fileExists(atPath: path) {
                try FileManager.default.removeItem(atPath: path)
            }
            return existing.count
        case .global, .named:
            guard let appID = target.cfAppID else { return 0 }
            let host = cfHost(currentHost)
            let existing = try readDomain(target, currentHost: currentHost)
            if !existing.isEmpty {
                let keys = Array(existing.keys) as CFArray
                CFPreferencesSetMultiple(nil, keys, appID, kCFPreferencesCurrentUser, host)
                _ = CFPreferencesSynchronize(appID, kCFPreferencesCurrentUser, host)
            }
            if case .named = target, let plistPath = target.backingPlistPath(currentHost: currentHost),
               FileManager.default.fileExists(atPath: plistPath) {
                try? FileManager.default.removeItem(atPath: plistPath)
                _ = CFPreferencesSynchronize(appID, kCFPreferencesCurrentUser, host)
            }
            return existing.count
        }
    }
}

// MARK: - Read-Back Transactions

struct TransactionResult {
    let domain: String
    let key: String
    let path: String?
    let action: String
    let changed: Bool
    let confirmed: Bool
    let before: PlistValue?
    let after: PlistValue?

    func toJSON(dryRun: Bool = false) -> [String: Any] {
        var obj: [String: Any] = [
            "success": confirmed,
            "action": action,
            "domain": domain,
            "key": key,
            "changed": changed,
            "confirmed": confirmed,
            "host": currentHostMode ? "current" : "any",
        ]
        if dryRun { obj["dry_run"] = true }
        if let p = path { obj["path"] = p }
        if let b = before {
            obj["before"] = b.toJSON()
            obj["before_type"] = b.typeName
        } else {
            obj["before"] = NSNull()
        }
        if let a = after {
            obj["after"] = a.toJSON()
            obj["after_type"] = a.typeName
        } else {
            obj["after"] = NSNull()
        }
        return obj
    }
}

func transactSet(
    target: DomainTarget,
    key: String,
    nestedPath: String?,
    value: PlistValue,
    currentHost: Bool,
    dryRun: Bool,
    timeout: Double
) throws -> TransactionResult {
    let beforeTop = try PrefsStore.readKey(target, key: key, currentHost: currentHost)
    let beforeLeaf: PlistValue?
    let newTop: PlistValue

    if let p = nestedPath, !p.isEmpty {
        let segs = splitKeyPath(p)
        beforeLeaf = beforeTop.flatMap { getNestedValue($0, path: segs) }
        newTop = try setNestedValue(beforeTop, path: segs, newValue: value)
    } else {
        beforeLeaf = beforeTop
        newTop = value
    }

    // Idempotency check
    if let b = beforeLeaf, b == value {
        vlog("no-op: \(target.displayName) \(key) already equals target (\(value.typeName))")
        return TransactionResult(
            domain: target.displayName, key: key, path: nestedPath,
            action: "set", changed: false, confirmed: true,
            before: beforeLeaf, after: value
        )
    }

    if dryRun {
        return TransactionResult(
            domain: target.displayName, key: key, path: nestedPath,
            action: "set", changed: true, confirmed: true,
            before: beforeLeaf, after: value
        )
    }

    try PrefsStore.writeKey(target, key: key, value: newTop, currentHost: currentHost)

    // Read-back verification loop
    let deadline = Date().addingTimeInterval(max(0.1, timeout))
    var verified: PlistValue? = nil
    repeat {
        let readTop = try PrefsStore.readKey(target, key: key, currentHost: currentHost)
        if let p = nestedPath, !p.isEmpty {
            verified = readTop.flatMap { getNestedValue($0, path: splitKeyPath(p)) }
        } else {
            verified = readTop
        }
        if verified == value {
            return TransactionResult(
                domain: target.displayName, key: key, path: nestedPath,
                action: "set", changed: true, confirmed: true,
                before: beforeLeaf, after: verified
            )
        }
        usleep(40_000)
    } while Date() < deadline

    return TransactionResult(
        domain: target.displayName, key: key, path: nestedPath,
        action: "set", changed: true, confirmed: false,
        before: beforeLeaf, after: verified
    )
}

func transactDelete(
    target: DomainTarget,
    key: String,
    nestedPath: String?,
    currentHost: Bool,
    dryRun: Bool,
    timeout: Double
) throws -> TransactionResult {
    let beforeTop = try PrefsStore.readKey(target, key: key, currentHost: currentHost)
    let beforeLeaf: PlistValue?

    if let p = nestedPath, !p.isEmpty {
        let segs = splitKeyPath(p)
        beforeLeaf = beforeTop.flatMap { getNestedValue($0, path: segs) }
    } else {
        beforeLeaf = beforeTop
    }

    if beforeLeaf == nil {
        vlog("no-op: \(target.displayName) \(key) already absent")
        return TransactionResult(
            domain: target.displayName, key: key, path: nestedPath,
            action: "delete", changed: false, confirmed: true,
            before: nil, after: nil
        )
    }

    if dryRun {
        return TransactionResult(
            domain: target.displayName, key: key, path: nestedPath,
            action: "delete", changed: true, confirmed: true,
            before: beforeLeaf, after: nil
        )
    }

    if let p = nestedPath, !p.isEmpty, let top = beforeTop {
        let segs = splitKeyPath(p)
        let (updatedTop, _) = try deleteNestedValue(top, path: segs)
        try PrefsStore.writeKey(target, key: key, value: updatedTop, currentHost: currentHost)
    } else {
        try PrefsStore.deleteKey(target, key: key, currentHost: currentHost)
    }

    // Read-back verification loop
    let deadline = Date().addingTimeInterval(max(0.1, timeout))
    var observed: PlistValue? = nil
    repeat {
        let readTop = try PrefsStore.readKey(target, key: key, currentHost: currentHost)
        if let p = nestedPath, !p.isEmpty {
            observed = readTop.flatMap { getNestedValue($0, path: splitKeyPath(p)) }
        } else {
            observed = readTop
        }
        if observed == nil {
            return TransactionResult(
                domain: target.displayName, key: key, path: nestedPath,
                action: "delete", changed: true, confirmed: true,
                before: beforeLeaf, after: nil
            )
        }
        usleep(40_000)
    } while Date() < deadline

    return TransactionResult(
        domain: target.displayName, key: key, path: nestedPath,
        action: "delete", changed: true, confirmed: false,
        before: beforeLeaf, after: observed
    )
}

// MARK: - Service Reload Helpers

func isProcessRunning(_ name: String) -> Bool {
    let p = Process()
    p.executableURL = URL(fileURLWithPath: "/usr/bin/pgrep")
    p.arguments = ["-x", name]
    p.standardOutput = FileHandle.nullDevice
    p.standardError = FileHandle.nullDevice
    do {
        try p.run()
        p.waitUntilExit()
        return p.terminationStatus == 0
    } catch {
        return false
    }
}

func reloadServices(forDomains domains: [String], dryRun: Bool) -> [String] {
    var services: [String] = []
    var seen = Set<String>()
    for dom in domains {
        if let list = DOMAIN_RELOAD_SERVICES[dom] {
            for svc in list where !seen.contains(svc) {
                seen.insert(svc)
                services.append(svc)
            }
        }
    }
    var restarted: [String] = []
    for svc in services {
        if !isProcessRunning(svc) {
            vlog("reload: process '\(svc)' not running, skipping")
            continue
        }
        if dryRun {
            vlog("reload: [dry-run] would killall \(svc)")
            restarted.append(svc)
            continue
        }
        let p = Process()
        p.executableURL = URL(fileURLWithPath: "/usr/bin/killall")
        p.arguments = [svc]
        p.standardOutput = FileHandle.nullDevice
        p.standardError = FileHandle.nullDevice
        do {
            try p.run()
            p.waitUntilExit()
            if p.terminationStatus == 0 {
                restarted.append(svc)
                vlog("reload: restarted \(svc)")
            }
        } catch {
            vlog("reload: failed to restart \(svc): \(error.localizedDescription)")
        }
    }
    return restarted
}

// MARK: - Manifest & Snapshot Serialization

enum ManifestEntry: Equatable {
    case set(PlistValue)
    case delete

    func toJSON() -> Any {
        switch self {
        case .set(let v): return v.toJSON()
        case .delete: return ["$delete": true]
        }
    }

    static func fromJSON(_ obj: Any) throws -> ManifestEntry {
        if let d = obj as? [String: Any], let del = d["$delete"] as? Bool, del == true, d.count == 1 {
            return .delete
        }
        return .set(try PlistValue.fromJSON(obj))
    }
}

struct Manifest {
    var schemaVersion: Int
    var host: String
    var exportedAt: String
    var macosVersion: String
    var label: String?
    var domains: [String: [String: ManifestEntry]]

    func toJSONObject() -> [String: Any] {
        var domObj: [String: Any] = [:]
        for (dom, entries) in domains {
            var kObj: [String: Any] = [:]
            for (k, entry) in entries {
                kObj[k] = entry.toJSON()
            }
            domObj[dom] = kObj
        }
        var out: [String: Any] = [
            "schema_version": schemaVersion,
            "tool": TOOL_NAME,
            "host": host,
            "exported_at": exportedAt,
            "macos_version": macosVersion,
            "domains": domObj,
        ]
        if let l = label, !l.isEmpty { out["label"] = l }
        return out
    }

    static func parse(data: Data) throws -> Manifest {
        let rawObj: Any
        do {
            rawObj = try JSONSerialization.jsonObject(with: data, options: [])
        } catch {
            throw DefaultsError.message("invalid manifest JSON: \(error.localizedDescription)", ExitCode.usage)
        }
        guard let root = rawObj as? [String: Any] else {
            throw DefaultsError.message("manifest root must be a JSON object", ExitCode.usage)
        }

        let schemaVer = (root["schema_version"] as? Int) ?? MANIFEST_SCHEMA_VERSION
        let host = (root["host"] as? String) ?? (currentHostMode ? "current" : "any")
        let exportedAt = (root["exported_at"] as? String) ?? ""
        let macosVer = (root["macos_version"] as? String) ?? ""
        let label = root["label"] as? String

        let rawDomains: [String: Any]
        if let d = root["domains"] as? [String: Any] {
            rawDomains = d
        } else {
            // Ergonomic shorthand: bare {"com.apple.dock": {"autohide": true}}
            rawDomains = root
        }

        var parsedDomains: [String: [String: ManifestEntry]] = [:]
        for (domKey, domVal) in rawDomains {
            guard let kv = domVal as? [String: Any] else {
                throw DefaultsError.message("domain '\(domKey)' in manifest must map to a JSON object of key/value pairs", ExitCode.usage)
            }
            let resolvedDom = resolveDomain(domKey).displayName
            var entries = parsedDomains[resolvedDom] ?? [:]
            for (k, v) in kv {
                entries[k] = try ManifestEntry.fromJSON(v)
            }
            parsedDomains[resolvedDom] = entries
        }

        return Manifest(
            schemaVersion: schemaVer,
            host: host,
            exportedAt: exportedAt,
            macosVersion: macosVer,
            label: label,
            domains: parsedDomains
        )
    }
}

func readInputData(source: String) throws -> Data {
    if source == "-" {
        let data = FileHandle.standardInput.readDataToEndOfFile()
        if data.isEmpty {
            throw DefaultsError.message("empty input on stdin", ExitCode.usage)
        }
        return data
    }
    let path = expandTilde(source)
    do {
        return try Data(contentsOf: URL(fileURLWithPath: path))
    } catch {
        throw DefaultsError.message("cannot read '\(source)': \(error.localizedDescription)", ExitCode.failed)
    }
}

// MARK: - Snapshot Storage

struct SnapshotMeta {
    let id: String
    let path: URL
    let createdAt: String
    let label: String?
    let host: String
    let domainCount: Int
    let keyCount: Int
}

func makeSnapshotID(label: String?) -> String {
    let f = DateFormatter()
    f.locale = Locale(identifier: "en_US_POSIX")
    f.timeZone = TimeZone(secondsFromGMT: 0)
    f.dateFormat = "yyyyMMdd-HHmmss"
    var base = f.string(from: Date())
    if let raw = label, !raw.isEmpty {
        let clean = raw.lowercased().map { ch -> Character in
            (ch.isLetter || ch.isNumber || ch == "-" || ch == "_") ? ch : "-"
        }
        let trimmed = String(clean).trimmingCharacters(in: CharacterSet(charactersIn: "-"))
        if !trimmed.isEmpty {
            base += "-\(trimmed.prefix(32))"
        }
    }
    let dir = snapshotsDirURL()
    var candidate = base
    var suffix = 2
    while FileManager.default.fileExists(atPath: dir.appendingPathComponent("\(candidate).json").path) {
        candidate = "\(base)-\(suffix)"
        suffix += 1
    }
    return candidate
}

func saveSnapshot(manifest: Manifest, label: String?) throws -> SnapshotMeta {
    let dir = snapshotsDirURL()
    try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
    let id = makeSnapshotID(label: label)
    let url = dir.appendingPathComponent("\(id).json")
    var m = manifest
    m.label = label ?? m.label
    m.exportedAt = nowISO8601()
    var obj = m.toJSONObject()
    obj["snapshot_id"] = id
    let data = try JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys, .prettyPrinted, .withoutEscapingSlashes])
    try data.write(to: url, options: .atomic)
    let keyCount = m.domains.values.reduce(0) { $0 + $1.count }
    return SnapshotMeta(
        id: id, path: url, createdAt: m.exportedAt, label: m.label,
        host: m.host, domainCount: m.domains.count, keyCount: keyCount
    )
}

func listSnapshots() -> [SnapshotMeta] {
    let dir = snapshotsDirURL()
    guard let files = try? FileManager.default.contentsOfDirectory(at: dir, includingPropertiesForKeys: nil) else {
        return []
    }
    var out: [SnapshotMeta] = []
    for url in files where url.pathExtension == "json" {
        guard let data = try? Data(contentsOf: url),
              let m = try? Manifest.parse(data: data) else { continue }
        let id = url.deletingPathExtension().lastPathComponent
        let keyCount = m.domains.values.reduce(0) { $0 + $1.count }
        out.append(SnapshotMeta(
            id: id, path: url, createdAt: m.exportedAt, label: m.label,
            host: m.host, domainCount: m.domains.count, keyCount: keyCount
        ))
    }
    return out.sorted { $0.id > $1.id }
}

func resolveSnapshotURL(_ idOrLatest: String) throws -> (String, URL) {
    let all = listSnapshots()
    if idOrLatest == "latest" || idOrLatest == "last" {
        guard let first = all.first else {
            throw DefaultsError.message("no snapshots found in \(snapshotsDirURL().path)", ExitCode.failed)
        }
        return (first.id, first.path)
    }
    let exact = snapshotsDirURL().appendingPathComponent("\(idOrLatest).json")
    if FileManager.default.fileExists(atPath: exact.path) {
        return (idOrLatest, exact)
    }
    let matches = all.filter { $0.id.hasPrefix(idOrLatest) || $0.id.contains(idOrLatest) }
    if matches.count == 1 {
        return (matches[0].id, matches[0].path)
    }
    if matches.count > 1 {
        throw DefaultsError.message("ambiguous snapshot '\(idOrLatest)' (matches: \(matches.map(\.id).joined(separator: ", ")))", ExitCode.usage)
    }
    throw DefaultsError.message("snapshot '\(idOrLatest)' not found", ExitCode.failed)
}

// MARK: - Diff Computation

struct DiffItem {
    let status: String // "match", "drift", "missing", "delete_pending", "extra"
    let domain: String
    let key: String
    let desired: ManifestEntry?
    let actual: PlistValue?

    func toJSON() -> [String: Any] {
        var obj: [String: Any] = [
            "status": status,
            "domain": domain,
            "key": key,
        ]
        if let d = desired {
            switch d {
            case .set(let v):
                obj["desired"] = v.toJSON()
                obj["desired_type"] = v.typeName
            case .delete:
                obj["desired"] = ["$delete": true]
                obj["desired_type"] = "delete"
            }
        }
        if let a = actual {
            obj["actual"] = a.toJSON()
            obj["actual_type"] = a.typeName
        } else {
            obj["actual"] = NSNull()
        }
        return obj
    }
}

func computeManifestDiff(
    desired: Manifest,
    actualByDomain: [String: [String: PlistValue]],
    domainFilter: StringMatcher?,
    strict: Bool
) -> [DiffItem] {
    var items: [DiffItem] = []
    for dom in desired.domains.keys.sorted() {
        if let f = domainFilter, !f.matches(dom) { continue }
        let desiredEntries = desired.domains[dom] ?? [:]
        let actualEntries = actualByDomain[dom] ?? [:]

        for key in desiredEntries.keys.sorted() {
            let want = desiredEntries[key]!
            let have = actualEntries[key]
            switch want {
            case .delete:
                if let h = have {
                    items.append(DiffItem(status: "delete_pending", domain: dom, key: key, desired: want, actual: h))
                } else {
                    items.append(DiffItem(status: "match", domain: dom, key: key, desired: want, actual: nil))
                }
            case .set(let wantVal):
                if let h = have {
                    if h == wantVal {
                        items.append(DiffItem(status: "match", domain: dom, key: key, desired: want, actual: h))
                    } else {
                        items.append(DiffItem(status: "drift", domain: dom, key: key, desired: want, actual: h))
                    }
                } else {
                    items.append(DiffItem(status: "missing", domain: dom, key: key, desired: want, actual: nil))
                }
            }
        }

        if strict {
            for key in actualEntries.keys.sorted() where desiredEntries[key] == nil {
                items.append(DiffItem(status: "extra", domain: dom, key: key, desired: nil, actual: actualEntries[key]))
            }
        }
    }
    return items
}

// MARK: - CLI Argument Tokenizer

struct ParsedCommand {
    var pos: [String] = []
    var flags: Set<String> = []
    var values: [String: String] = [:]
    var multiValues: [String: [String]] = [:]

    func has(_ name: String) -> Bool { flags.contains(name) }
    func val(_ name: String) -> String? { values[name] }
    func vals(_ name: String) -> [String] { multiValues[name] ?? [] }
}

let VALUE_OPTIONS: Set<String> = [
    "type", "T", "timeout", "t", "path", "p", "default", "match", "domain", "d",
    "limit", "n", "output", "o", "keys-from", "exclude", "key", "k", "name",
    "interval", "last", "grep", "depth", "L", "max-nodes", "group", "diff",
]

func normalizeOptName(_ opt: String) -> String {
    switch opt {
    case "T": return "type"
    case "t": return "timeout"
    case "p": return "path"
    case "d": return "domain"
    case "o": return "output"
    case "k": return "key"
    case "L": return "depth"
    case "f": return "follow"
    case "c": return "current-host"
    case "g": return "global"
    default: return opt
    }
}

func parseSubArgs(_ rawArgs: [String], allowShortNAsLimit: Bool = false) -> ParsedCommand {
    var cmd = ParsedCommand()
    var i = 0
    var endOfOpts = false

    while i < rawArgs.count {
        let arg = rawArgs[i]
        if endOfOpts {
            cmd.pos.append(arg)
            i += 1
            continue
        }
        if arg == "--" {
            endOfOpts = true
            i += 1
            continue
        }
        if arg == "-" {
            cmd.pos.append("-")
            i += 1
            continue
        }
        if arg == "-g" || arg == "--global" {
            cmd.pos.append("NSGlobalDomain")
            i += 1
            continue
        }
        if arg.hasPrefix("--") {
            let body = String(arg.dropFirst(2))
            if let eq = body.firstIndex(of: "=") {
                let k = String(body[..<eq])
                let v = String(body[body.index(after: eq)...])
                applyOption(&cmd, name: k, value: v, rawArg: arg)
            } else {
                switch body {
                case "json": jsonMode = true
                case "verbose": verboseMode = true
                case "quiet": quietMode = true
                case "dry-run": dryRunMode = true
                case "force": forceMode = true
                case "current-host": currentHostMode = true
                case "help": cmd.flags.insert("help")
                case "version": cmd.flags.insert("version")
                case "regex", "apple", "third-party", "with-counts", "raw", "keys", "effective",
                     "restart", "apply", "strict", "stdin", "keys-only", "values-only", "exit-code",
                     "no-snapshot", "initial", "once", "follow", "all", "changed-only", "types",
                     "no-values", "ascii":
                    cmd.flags.insert(body)
                case "type", "timeout", "path", "default", "match", "domain", "limit", "output",
                     "keys-from", "exclude", "key", "name", "interval", "last", "grep",
                     "depth", "max-nodes", "group", "diff":
                    guard i + 1 < rawArgs.count else {
                        fail("option '--\(body)' requires a value", code: ExitCode.usage)
                    }
                    i += 1
                    applyOption(&cmd, name: body, value: rawArgs[i], rawArg: arg)
                default:
                    fail("unknown option '\(arg)'", code: ExitCode.usage)
                }
            }
            i += 1
            continue
        }
        if arg.hasPrefix("-") && arg.count > 1 {
            // Check negative numbers (e.g. -5, -1.5) so `defaults-tool set dom key -5` works naturally!
            if Double(arg) != nil {
                cmd.pos.append(arg)
                i += 1
                continue
            }
            let chars = Array(arg.dropFirst())
            var j = 0
            while j < chars.count {
                let ch = chars[j]
                switch ch {
                case "j": jsonMode = true
                case "v": verboseMode = true
                case "q": quietMode = true
                case "h": cmd.flags.insert("help")
                case "V": cmd.flags.insert("version")
                case "c": currentHostMode = true
                case "f": cmd.flags.insert("follow")
                case "n":
                    if allowShortNAsLimit {
                        let rest = String(chars[(j + 1)...])
                        if !rest.isEmpty {
                            applyOption(&cmd, name: "limit", value: rest, rawArg: arg)
                            j = chars.count
                            continue
                        }
                        guard i + 1 < rawArgs.count else { fail("option '-n' requires a limit", code: ExitCode.usage) }
                        i += 1
                        applyOption(&cmd, name: "limit", value: rawArgs[i], rawArg: arg)
                    } else {
                        dryRunMode = true
                    }
                case "T", "t", "p", "d", "o", "k", "L":
                    let optName = normalizeOptName(String(ch))
                    let rest = String(chars[(j + 1)...])
                    if !rest.isEmpty {
                        applyOption(&cmd, name: optName, value: rest, rawArg: arg)
                        j = chars.count
                        continue
                    }
                    guard i + 1 < rawArgs.count else {
                        fail("option '-\(ch)' requires a value", code: ExitCode.usage)
                    }
                    i += 1
                    applyOption(&cmd, name: optName, value: rawArgs[i], rawArg: arg)
                default:
                    fail("unknown option '-\(ch)' in '\(arg)'", code: ExitCode.usage)
                }
                j += 1
            }
            i += 1
            continue
        }
        cmd.pos.append(arg)
        i += 1
    }
    return cmd
}

func applyOption(_ cmd: inout ParsedCommand, name: String, value: String, rawArg: String) {
    switch name {
    case "timeout":
        guard let d = Double(value), d > 0 else {
            fail("invalid --timeout '\(value)' (expected positive seconds)", code: ExitCode.usage)
        }
        timeoutSec = d
    case "key", "exclude", "domain":
        cmd.values[name] = value
        cmd.multiValues[name, default: []].append(value)
    case "type", "path", "default", "match", "limit", "output", "keys-from", "name", "interval", "last", "grep",
         "depth", "max-nodes", "group", "diff":
        cmd.values[name] = value
    default:
        fail("unknown option '\(rawArg)'", code: ExitCode.usage)
    }
}

// MARK: - Subcommands

func cmdDomains(_ args: [String]) {
    let a = parseSubArgs(args)
    if a.has("help") { printSubcommandHelp("domains"); exit(ExitCode.ok) }
    if a.has("apple") && a.has("third-party") {
        fail("--apple and --third-party cannot be combined", code: ExitCode.usage)
    }
    if a.pos.count > 1 {
        fail("unexpected argument '\(a.pos[1])'", code: ExitCode.usage)
    }

    let matcher = a.pos.first.map { StringMatcher.compile($0, forceRegex: a.has("regex")) }
    let t0 = Date()
    var list = PrefsStore.listDomains(currentHost: currentHostMode, withCounts: a.has("with-counts"))

    if a.has("apple") {
        list = list.filter { $0.domain == "NSGlobalDomain" || $0.domain.hasPrefix("com.apple.") }
    } else if a.has("third-party") {
        list = list.filter { $0.domain != "NSGlobalDomain" && !$0.domain.hasPrefix("com.apple.") }
    }
    if let m = matcher {
        list = list.filter { item in
            m.matches(item.domain) || (item.alias.map { m.matches($0) } ?? false)
        }
    }
    vlog("domains: \(list.count) matched in \(ms(since: t0)) ms")

    if jsonMode {
        let arr: [[String: Any]] = list.map { d in
            var obj: [String: Any] = [
                "domain": d.domain,
                "exists_on_disk": d.existsOnDisk,
            ]
            if let al = d.alias { obj["alias"] = al }
            if let p = d.plistPath { obj["plist_path"] = p }
            if let c = d.keyCount { obj["key_count"] = c }
            return obj
        }
        emitJSON([
            "success": true,
            "host": currentHostMode ? "current" : "any",
            "count": list.count,
            "domains": arr,
        ])
        return
    }

    if quietMode {
        for d in list { print(d.domain) }
        return
    }
    if list.isEmpty {
        say("No matching preference domains.")
        return
    }
    for d in list {
        let aliasTag = d.alias.map { "  (alias: \($0))" } ?? ""
        let countTag = d.keyCount.map { "  [\($0) keys]" } ?? ""
        say("\(d.domain)\(aliasTag)\(countTag)")
    }
}

func cmdGet(_ args: [String]) {
    let a = parseSubArgs(args)
    if a.has("help") { printSubcommandHelp("get"); exit(ExitCode.ok) }
    guard let domArg = a.pos.first else {
        fail("missing <domain> (e.g. `defaults-tool get dock autohide`)", code: ExitCode.usage)
    }
    if a.pos.count > 2 {
        fail("unexpected argument '\(a.pos[2])'", code: ExitCode.usage)
    }
    let target = resolveDomain(domArg)
    let keyArg = a.pos.count >= 2 ? a.pos[1] : nil

    do {
        if let key = keyArg {
            let topVal = try PrefsStore.readKey(target, key: key, currentHost: currentHostMode, effective: a.has("effective"))
            let leafVal: PlistValue?
            if let p = a.val("path"), !p.isEmpty {
                leafVal = topVal.flatMap { getNestedValue($0, path: splitKeyPath(p)) }
            } else {
                leafVal = topVal
            }

            if let val = leafVal {
                if a.has("types") {
                    if jsonMode {
                        emitJSON(["success": true, "domain": target.displayName, "key": key, "found": true, "type": val.typeName])
                    } else {
                        print(val.typeName)
                    }
                    return
                }
                if jsonMode {
                    var obj: [String: Any] = [
                        "success": true,
                        "domain": target.displayName,
                        "key": key,
                        "found": true,
                        "defaulted": false,
                        "type": val.typeName,
                        "value": val.toJSON(),
                        "host": currentHostMode ? "current" : "any",
                    ]
                    if let p = a.val("path") { obj["path"] = p }
                    emitJSON(obj)
                    return
                }
                if quietMode || a.has("raw") {
                    print(val.rawString())
                } else {
                    let pathSuffix = a.val("path").map { " [\($0)]" } ?? ""
                    say("\(target.displayName) \(key)\(pathSuffix) (\(val.typeName)) = \(val.humanSummary(maxLen: 240))")
                }
                return
            }

            // Key not found: check --default fallback
            if let defRaw = a.val("default") {
                let defVal = try PlistValue.parseCLIValue(defRaw, explicitType: a.val("type"), existingType: nil)
                if jsonMode {
                    var obj: [String: Any] = [
                        "success": true,
                        "domain": target.displayName,
                        "key": key,
                        "found": false,
                        "defaulted": true,
                        "type": defVal.typeName,
                        "value": defVal.toJSON(),
                        "host": currentHostMode ? "current" : "any",
                    ]
                    if let p = a.val("path") { obj["path"] = p }
                    emitJSON(obj)
                    return
                }
                if quietMode || a.has("raw") {
                    print(defVal.rawString())
                } else {
                    say("\(target.displayName) \(key) (\(defVal.typeName), default) = \(defVal.humanSummary(maxLen: 240))")
                }
                return
            }

            fail("key '\(key)' not found in domain '\(target.displayName)'", code: ExitCode.failed, extra: [
                "domain": target.displayName, "key": key, "found": false
            ])
        }

        // Whole-domain read
        var dict = try PrefsStore.readDomain(target, currentHost: currentHostMode)
        if let pat = a.val("match") {
            let m = StringMatcher.compile(pat, forceRegex: a.has("regex"))
            dict = dict.filter { m.matches($0.key) }
        }
        let sortedKeys = dict.keys.sorted()

        if a.has("keys") {
            if jsonMode {
                emitJSON(["success": true, "domain": target.displayName, "count": sortedKeys.count, "keys": sortedKeys])
            } else {
                for k in sortedKeys { print(k) }
            }
            return
        }

        if jsonMode {
            var valuesObj: [String: Any] = [:]
            var typesObj: [String: String] = [:]
            for k in sortedKeys {
                let v = dict[k]!
                valuesObj[k] = v.toJSON()
                typesObj[k] = v.typeName
            }
            emitJSON([
                "success": true,
                "domain": target.displayName,
                "host": currentHostMode ? "current" : "any",
                "count": sortedKeys.count,
                "values": valuesObj,
                "types": typesObj,
            ])
            return
        }

        if quietMode {
            for k in sortedKeys {
                print("\(k)=\(dict[k]!.rawString())")
            }
            return
        }

        if sortedKeys.isEmpty {
            say("\(target.displayName): (no keys)")
            return
        }
        let maxW = min(44, sortedKeys.map(\.count).max() ?? 10)
        for k in sortedKeys {
            let v = dict[k]!
            let pad = String(repeating: " ", count: max(1, maxW - k.count + 2))
            say("\(k)\(pad)[\(v.typeName)] \(v.humanSummary(maxLen: 100))")
        }
    } catch let e as DefaultsError {
        fail(e.description, code: e.code)
    } catch {
        fail(error.localizedDescription, code: ExitCode.failed)
    }
}

func cmdSet(_ args: [String]) {
    let a = parseSubArgs(args)
    if a.has("help") { printSubcommandHelp("set"); exit(ExitCode.ok) }
    guard a.pos.count >= 2 else {
        fail("usage: defaults-tool set <domain> <key> <value> [--type <t>]", code: ExitCode.usage)
    }
    let target = resolveDomain(a.pos[0])
    let key = a.pos[1]
    let rawValue: String
    if a.has("stdin") || (a.pos.count == 3 && a.pos[2] == "-" && a.val("type")?.lowercased() == "json") {
        let data = FileHandle.standardInput.readDataToEndOfFile()
        rawValue = String(decoding: data, as: UTF8.self).trimmingCharacters(in: .newlines)
    } else if a.pos.count == 3 {
        rawValue = a.pos[2]
    } else if a.pos.count > 3 {
        fail("unexpected argument '\(a.pos[3])'", code: ExitCode.usage)
    } else {
        fail("missing <value> (pass value argument or --stdin)", code: ExitCode.usage)
    }

    do {
        let existingTop = try PrefsStore.readKey(target, key: key, currentHost: currentHostMode)
        let existingLeaf: PlistValue?
        if let p = a.val("path"), !p.isEmpty {
            existingLeaf = existingTop.flatMap { getNestedValue($0, path: splitKeyPath(p)) }
        } else {
            existingLeaf = existingTop
        }
        let parsed = try PlistValue.parseCLIValue(rawValue, explicitType: a.val("type"), existingType: existingLeaf?.typeName)
        let res = try transactSet(
            target: target, key: key, nestedPath: a.val("path"), value: parsed,
            currentHost: currentHostMode, dryRun: dryRunMode, timeout: timeoutSec
        )

        var restarted: [String] = []
        if res.confirmed && res.changed && (a.has("restart") || a.has("apply")) {
            restarted = reloadServices(forDomains: [target.displayName], dryRun: dryRunMode)
        }

        if !res.confirmed {
            fail("set did not read back for \(target.displayName) \(key) within \(timeoutSec)s", code: ExitCode.unconfirmed, extra: res.toJSON(dryRun: dryRunMode))
        }

        if jsonMode {
            var obj = res.toJSON(dryRun: dryRunMode)
            if !restarted.isEmpty { obj["restarted"] = restarted }
            emitJSON(obj)
            return
        }

        let prefix = dryRunMode ? "[dry-run] " : ""
        let pathSuffix = a.val("path").map { " [\($0)]" } ?? ""
        if !res.changed {
            say("\(prefix)unchanged: \(target.displayName) \(key)\(pathSuffix) = \(parsed.humanSummary()) (\(parsed.typeName))")
        } else {
            let beforeDesc = res.before.map { $0.humanSummary() } ?? "<unset>"
            let restartDesc = restarted.isEmpty ? "" : " (restarted: \(restarted.joined(separator: ", ")))"
            say("\(prefix)set: \(target.displayName) \(key)\(pathSuffix): \(beforeDesc) -> \(parsed.humanSummary()) (\(parsed.typeName))\(restartDesc)")
        }
    } catch let e as DefaultsError {
        fail(e.description, code: e.code)
    } catch {
        fail(error.localizedDescription, code: ExitCode.failed)
    }
}

func cmdToggle(_ args: [String]) {
    let a = parseSubArgs(args)
    if a.has("help") { printSubcommandHelp("toggle"); exit(ExitCode.ok) }
    guard a.pos.count == 2 else {
        fail("usage: defaults-tool toggle <domain> <key>", code: ExitCode.usage)
    }
    let target = resolveDomain(a.pos[0])
    let key = a.pos[1]

    do {
        let existingTop = try PrefsStore.readKey(target, key: key, currentHost: currentHostMode)
        let existingLeaf: PlistValue?
        if let p = a.val("path"), !p.isEmpty {
            existingLeaf = existingTop.flatMap { getNestedValue($0, path: splitKeyPath(p)) }
        } else {
            existingLeaf = existingTop
        }

        let nextBool: Bool
        if let cur = existingLeaf {
            switch cur {
            case .bool(let b): nextBool = !b
            default:
                fail("key '\(key)' in '\(target.displayName)' has type '\(cur.typeName)', not bool", code: ExitCode.usage)
            }
        } else {
            if a.has("strict") {
                fail("key '\(key)' not found in '\(target.displayName)' (--strict)", code: ExitCode.failed)
            }
            nextBool = true
        }

        let res = try transactSet(
            target: target, key: key, nestedPath: a.val("path"), value: .bool(nextBool),
            currentHost: currentHostMode, dryRun: dryRunMode, timeout: timeoutSec
        )
        var restarted: [String] = []
        if res.confirmed && res.changed && (a.has("restart") || a.has("apply")) {
            restarted = reloadServices(forDomains: [target.displayName], dryRun: dryRunMode)
        }
        if !res.confirmed {
            fail("toggle did not read back for \(target.displayName) \(key) within \(timeoutSec)s", code: ExitCode.unconfirmed, extra: res.toJSON(dryRun: dryRunMode))
        }

        if jsonMode {
            var obj = res.toJSON(dryRun: dryRunMode)
            obj["action"] = "toggle"
            obj["value"] = nextBool
            if !restarted.isEmpty { obj["restarted"] = restarted }
            emitJSON(obj)
            return
        }
        let prefix = dryRunMode ? "[dry-run] " : ""
        let beforeStr = res.before?.rawString() ?? "false(unset)"
        let restartDesc = restarted.isEmpty ? "" : " (restarted: \(restarted.joined(separator: ", ")))"
        say("\(prefix)toggled: \(target.displayName) \(key): \(beforeStr) -> \(nextBool)\(restartDesc)")
    } catch let e as DefaultsError {
        fail(e.description, code: e.code)
    } catch {
        fail(error.localizedDescription, code: ExitCode.failed)
    }
}

func cmdDelete(_ args: [String]) {
    let a = parseSubArgs(args)
    if a.has("help") { printSubcommandHelp("delete"); exit(ExitCode.ok) }
    guard let domArg = a.pos.first else {
        fail("usage: defaults-tool delete <domain> [key]", code: ExitCode.usage)
    }
    if a.pos.count > 2 {
        fail("unexpected argument '\(a.pos[2])'", code: ExitCode.usage)
    }
    let target = resolveDomain(domArg)

    do {
        if a.pos.count == 1 {
            // Whole-domain deletion requires --force (exit 3)
            if target == .global && !forceMode {
                fail("refusing to delete entire NSGlobalDomain without --force", code: ExitCode.refused)
            }
            if !forceMode {
                fail("refusing to delete entire domain '\(target.displayName)' without --force", code: ExitCode.refused)
            }
            let before = try PrefsStore.readDomain(target, currentHost: currentHostMode)
            if dryRunMode {
                if jsonMode {
                    emitJSON([
                        "success": true, "action": "delete_domain", "domain": target.displayName,
                        "dry_run": true, "changed": !before.isEmpty, "deleted_keys": before.count
                    ])
                } else {
                    say("[dry-run] would delete domain \(target.displayName) (\(before.count) keys)")
                }
                return
            }
            let count = try PrefsStore.deleteDomain(target, currentHost: currentHostMode)
            let after = try PrefsStore.readDomain(target, currentHost: currentHostMode)
            let confirmed = after.isEmpty
            var restarted: [String] = []
            if confirmed && count > 0 && (a.has("restart") || a.has("apply")) {
                restarted = reloadServices(forDomains: [target.displayName], dryRun: false)
            }
            if !confirmed {
                fail("domain '\(target.displayName)' still has \(after.count) key(s) after delete", code: ExitCode.unconfirmed)
            }
            if jsonMode {
                var obj: [String: Any] = [
                    "success": true, "action": "delete_domain", "domain": target.displayName,
                    "changed": count > 0, "confirmed": true, "deleted_keys": count
                ]
                if !restarted.isEmpty { obj["restarted"] = restarted }
                emitJSON(obj)
            } else {
                say("deleted domain \(target.displayName) (\(count) keys removed)")
            }
            return
        }

        let key = a.pos[1]
        let res = try transactDelete(
            target: target, key: key, nestedPath: a.val("path"),
            currentHost: currentHostMode, dryRun: dryRunMode, timeout: timeoutSec
        )
        var restarted: [String] = []
        if res.confirmed && res.changed && (a.has("restart") || a.has("apply")) {
            restarted = reloadServices(forDomains: [target.displayName], dryRun: dryRunMode)
        }
        if !res.confirmed {
            fail("delete did not read back for \(target.displayName) \(key) within \(timeoutSec)s", code: ExitCode.unconfirmed, extra: res.toJSON(dryRun: dryRunMode))
        }
        if jsonMode {
            var obj = res.toJSON(dryRun: dryRunMode)
            if !restarted.isEmpty { obj["restarted"] = restarted }
            emitJSON(obj)
            return
        }
        let prefix = dryRunMode ? "[dry-run] " : ""
        let pathSuffix = a.val("path").map { " [\($0)]" } ?? ""
        if !res.changed {
            say("\(prefix)unchanged: \(target.displayName) \(key)\(pathSuffix) already absent")
        } else {
            say("\(prefix)deleted: \(target.displayName) \(key)\(pathSuffix) (was: \(res.before?.humanSummary() ?? "?"))")
        }
    } catch let e as DefaultsError {
        fail(e.description, code: e.code)
    } catch {
        fail(error.localizedDescription, code: ExitCode.failed)
    }
}

func cmdSearch(_ args: [String]) {
    let a = parseSubArgs(args, allowShortNAsLimit: true)
    if a.has("help") { printSubcommandHelp("search"); exit(ExitCode.ok) }
    guard let pat = a.pos.first else {
        fail("usage: defaults-tool search <pattern> [--domain <pat>] [--keys-only|--values-only]", code: ExitCode.usage)
    }
    if a.has("keys-only") && a.has("values-only") {
        fail("--keys-only and --values-only cannot be combined", code: ExitCode.usage)
    }
    var limit = 100
    if let l = a.val("limit") {
        guard let n = Int(l), n >= 0 else { fail("invalid --limit '\(l)'", code: ExitCode.usage) }
        limit = n
    }

    let matcher = StringMatcher.compile(pat, forceRegex: a.has("regex"))
    let searchKeys = !a.has("values-only")
    let searchValues = !a.has("keys-only")

    // Resolve target domains: explicit --domain (may be file path, alias, or wildcard pattern) or all domains
    var targets: [DomainTarget] = []
    let domFilters = a.vals("domain")
    if !domFilters.isEmpty {
        let allDomains = PrefsStore.listDomains(currentHost: currentHostMode, withCounts: false)
        var seen = Set<String>()
        for df in domFilters {
            let direct = resolveDomain(df)
            if direct.isFile {
                if !seen.contains(direct.displayName) {
                    seen.insert(direct.displayName)
                    targets.append(direct)
                }
                continue
            }
            let dm = StringMatcher.compile(df, forceRegex: a.has("regex"))
            if dm.isExplicitPattern {
                for item in allDomains where dm.matches(item.domain) || (item.alias.map { dm.matches($0) } ?? false) {
                    if !seen.contains(item.domain) {
                        seen.insert(item.domain)
                        targets.append(item.domain == "NSGlobalDomain" ? .global : .named(item.domain))
                    }
                }
            } else {
                if !seen.contains(direct.displayName) {
                    seen.insert(direct.displayName)
                    targets.append(direct)
                }
            }
        }
    } else {
        targets = PrefsStore.listDomains(currentHost: currentHostMode, withCounts: false).map {
            $0.domain == "NSGlobalDomain" ? .global : .named($0.domain)
        }
    }

    struct MatchHit {
        let domain: String
        let key: String
        let value: PlistValue
        let matchedOn: String
    }
    var hits: [MatchHit] = []
    var totalScanned = 0
    var truncated = false
    let t0 = Date()

    outer: for target in targets {
        guard let dict = try? PrefsStore.readDomain(target, currentHost: currentHostMode) else { continue }
        totalScanned += 1
        for k in dict.keys.sorted() {
            let v = dict[k]!
            let keyHit = searchKeys && matcher.matches(k)
            let valHit = searchValues && matcher.matches(v.rawString())
            if keyHit || valHit {
                let on = (keyHit && valHit) ? "both" : (keyHit ? "key" : "value")
                hits.append(MatchHit(domain: target.displayName, key: k, value: v, matchedOn: on))
                if limit > 0 && hits.count >= limit {
                    truncated = true
                    break outer
                }
            }
        }
    }
    vlog("search: scanned \(totalScanned) domains, \(hits.count) hits in \(ms(since: t0)) ms")

    if jsonMode {
        emitJSON([
            "success": true,
            "pattern": pat,
            "count": hits.count,
            "truncated": truncated,
            "domains_scanned": totalScanned,
            "matches": hits.map { h -> [String: Any] in
                [
                    "domain": h.domain,
                    "key": h.key,
                    "type": h.value.typeName,
                    "value": h.value.toJSON(),
                    "matched_on": h.matchedOn,
                ]
            },
        ])
        return
    }
    if quietMode {
        for h in hits { print("\(h.domain)\t\(h.key)\t\(h.value.rawString())") }
        return
    }
    if hits.isEmpty {
        say("No matches for '\(pat)' across \(totalScanned) domain(s).")
        return
    }
    for h in hits {
        say("\(h.domain)  \(h.key)  [\(h.value.typeName)] = \(h.value.humanSummary(maxLen: 90))")
    }
    if truncated {
        say("(truncated at \(limit) matches; pass --limit 0 for all)")
    }
}

func cmdExport(_ args: [String]) {
    let a = parseSubArgs(args)
    if a.has("help") { printSubcommandHelp("export"); exit(ExitCode.ok) }

    do {
        var domainsMap: [String: [String: ManifestEntry]] = [:]
        let excludeMatchers = a.vals("exclude").map { StringMatcher.compile($0, forceRegex: a.has("regex")) }
        let keyFilter = Set(a.vals("key"))

        if let templatePath = a.val("keys-from") {
            let tplData = try readInputData(source: templatePath)
            let tpl = try Manifest.parse(data: tplData)
            for dom in tpl.domains.keys.sorted() {
                let target = resolveDomain(dom)
                let live = try PrefsStore.readDomain(target, currentHost: currentHostMode)
                var out: [String: ManifestEntry] = [:]
                for key in (tpl.domains[dom] ?? [:]).keys.sorted() {
                    if excludeMatchers.contains(where: { $0.matches(key) }) { continue }
                    if let val = live[key] {
                        out[key] = .set(val)
                    } else {
                        out[key] = .delete
                    }
                }
                domainsMap[target.displayName] = out
            }
        } else {
            guard !a.pos.isEmpty else {
                fail("usage: defaults-tool export <domain...> [--key <k>] [--keys-from <manifest>] [-o <file>]", code: ExitCode.usage)
            }
            var targets: [DomainTarget] = []
            var seen = Set<String>()
            let allDomains = PrefsStore.listDomains(currentHost: currentHostMode, withCounts: false)
            for raw in a.pos {
                let direct = resolveDomain(raw)
                if direct.isFile {
                    if !seen.contains(direct.displayName) {
                        seen.insert(direct.displayName)
                        targets.append(direct)
                    }
                    continue
                }
                let m = StringMatcher.compile(raw, forceRegex: a.has("regex"))
                if m.isExplicitPattern {
                    for d in allDomains where m.matches(d.domain) || (d.alias.map { m.matches($0) } ?? false) {
                        if !seen.contains(d.domain) {
                            seen.insert(d.domain)
                            targets.append(d.domain == "NSGlobalDomain" ? .global : .named(d.domain))
                        }
                    }
                } else {
                    if !seen.contains(direct.displayName) {
                        seen.insert(direct.displayName)
                        targets.append(direct)
                    }
                }
            }

            for target in targets {
                let live = try PrefsStore.readDomain(target, currentHost: currentHostMode)
                var out: [String: ManifestEntry] = [:]
                for key in live.keys.sorted() {
                    if !keyFilter.isEmpty && !keyFilter.contains(key) { continue }
                    if excludeMatchers.contains(where: { $0.matches(key) }) { continue }
                    out[key] = .set(live[key]!)
                }
                domainsMap[target.displayName] = out
            }
        }

        let manifest = Manifest(
            schemaVersion: MANIFEST_SCHEMA_VERSION,
            host: currentHostMode ? "current" : "any",
            exportedAt: nowISO8601(),
            macosVersion: macOSVersionString(),
            label: a.val("name"),
            domains: domainsMap
        )
        let obj = manifest.toJSONObject()

        if let outPath = a.val("output"), outPath != "-" {
            let expanded = expandTilde(outPath)
            let url = URL(fileURLWithPath: expanded)
            let data = try JSONSerialization.data(withJSONObject: obj, options: [.sortedKeys, .prettyPrinted, .withoutEscapingSlashes])
            if !dryRunMode {
                try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
                try data.write(to: url, options: .atomic)
            }
            let keyCount = domainsMap.values.reduce(0) { $0 + $1.count }
            if jsonMode {
                emitJSON([
                    "success": true, "action": "export", "output": url.path,
                    "dry_run": dryRunMode, "domain_count": domainsMap.count, "key_count": keyCount
                ])
            } else {
                let pre = dryRunMode ? "[dry-run] " : ""
                say("\(pre)exported \(domainsMap.count) domain(s), \(keyCount) key(s) -> \(url.path)")
            }
            return
        }

        // Write manifest JSON directly to stdout (compact if -j, pretty otherwise for easy reading/piping)
        if jsonMode {
            emitJSON(obj)
        } else if let pretty = prettyJSONString(obj) {
            print(pretty)
            fflush(stdout)
        }
    } catch let e as DefaultsError {
        fail(e.description, code: e.code)
    } catch {
        fail(error.localizedDescription, code: ExitCode.failed)
    }
}

func cmdDiff(_ args: [String], forceExitCode: Bool) {
    let a = parseSubArgs(args)
    if a.has("help") { printSubcommandHelp(forceExitCode ? "audit" : "diff"); exit(ExitCode.ok) }
    guard !a.pos.isEmpty && a.pos.count <= 2 else {
        fail("usage: defaults-tool \(forceExitCode ? "audit" : "diff") <manifest|-> [other-manifest] [--domain <pat>] [--strict]", code: ExitCode.usage)
    }
    let exitOnDrift = forceExitCode || a.has("exit-code")
    let domainFilter = a.val("domain").map { StringMatcher.compile($0, forceRegex: a.has("regex")) }

    do {
        let desiredData = try readInputData(source: a.pos[0])
        let desired = try Manifest.parse(data: desiredData)
        var actualByDomain: [String: [String: PlistValue]] = [:]

        if a.pos.count == 2 {
            let otherData = try readInputData(source: a.pos[1])
            let other = try Manifest.parse(data: otherData)
            for (dom, entries) in other.domains {
                var map: [String: PlistValue] = [:]
                for (k, entry) in entries {
                    if case .set(let v) = entry { map[k] = v }
                }
                actualByDomain[dom] = map
            }
        } else {
            for dom in desired.domains.keys {
                if let f = domainFilter, !f.matches(dom) { continue }
                let target = resolveDomain(dom)
                actualByDomain[dom] = try PrefsStore.readDomain(target, currentHost: currentHostMode)
            }
        }

        let items = computeManifestDiff(
            desired: desired, actualByDomain: actualByDomain,
            domainFilter: domainFilter, strict: a.has("strict")
        )
        let matches = items.filter { $0.status == "match" }.count
        let drifts = items.filter { $0.status == "drift" }.count
        let missing = items.filter { $0.status == "missing" }.count
        let delPending = items.filter { $0.status == "delete_pending" }.count
        let extra = items.filter { $0.status == "extra" }.count
        let totalChanges = drifts + missing + delPending + extra
        let compliant = (totalChanges == 0)

        let displayItems = a.has("changed-only") ? items.filter { $0.status != "match" } : items

        if jsonMode {
            emitJSON([
                "success": true,
                "compliant": compliant,
                "summary": [
                    "total": items.count,
                    "match": matches,
                    "drift": drifts,
                    "missing": missing,
                    "delete_pending": delPending,
                    "extra": extra,
                    "changes": totalChanges,
                ],
                "items": displayItems.map { $0.toJSON() },
            ])
        } else if !quietMode {
            if compliant {
                say("OK: all \(matches) key(s) match.")
            } else {
                for item in items where item.status != "match" {
                    switch item.status {
                    case "drift":
                        let want = item.desired.map { entrySummary($0) } ?? "?"
                        let have = item.actual?.humanSummary() ?? "<unset>"
                        say("~ \(item.domain) \(item.key): actual=\(have)  desired=\(want)")
                    case "missing":
                        let want = item.desired.map { entrySummary($0) } ?? "?"
                        say("+ \(item.domain) \(item.key): <unset> -> \(want)")
                    case "delete_pending":
                        say("- \(item.domain) \(item.key): \(item.actual?.humanSummary() ?? "?") -> <delete>")
                    case "extra":
                        say("! \(item.domain) \(item.key): extra key (\(item.actual?.humanSummary() ?? "?"))")
                    default:
                        break
                    }
                }
                say("Summary: \(matches) match, \(drifts) drift, \(missing) missing, \(delPending) delete, \(extra) extra.")
            }
        }

        if exitOnDrift && !compliant {
            exit(ExitCode.failed)
        }
    } catch let e as DefaultsError {
        fail(e.description, code: e.code)
    } catch {
        fail(error.localizedDescription, code: ExitCode.failed)
    }
}

func entrySummary(_ e: ManifestEntry) -> String {
    switch e {
    case .set(let v): return "\(v.humanSummary()) (\(v.typeName))"
    case .delete: return "<delete>"
    }
}

func cmdApply(_ args: [String]) {
    let a = parseSubArgs(args)
    if a.has("help") { printSubcommandHelp("apply"); exit(ExitCode.ok) }
    guard a.pos.count == 1 else {
        fail("usage: defaults-tool apply <manifest|-> [--dry-run] [--restart] [--strict --force]", code: ExitCode.usage)
    }
    if a.has("strict") && !forceMode {
        fail("--strict deletes unmanaged keys and requires --force", code: ExitCode.refused)
    }
    let domainFilter = a.val("domain").map { StringMatcher.compile($0, forceRegex: a.has("regex")) }

    do {
        let data = try readInputData(source: a.pos[0])
        let manifest = try Manifest.parse(data: data)

        // Read pre-apply state for diffing and automatic rollback snapshot
        var preState: [String: [String: PlistValue]] = [:]
        var snapshotDomains: [String: [String: ManifestEntry]] = [:]

        let sortedDomains = manifest.domains.keys.sorted().filter { dom in
            domainFilter.map { $0.matches(dom) } ?? true
        }

        for dom in sortedDomains {
            let target = resolveDomain(dom)
            let live = try PrefsStore.readDomain(target, currentHost: currentHostMode)
            preState[dom] = live

            var snapEntries: [String: ManifestEntry] = [:]
            let desiredKeys = manifest.domains[dom] ?? [:]
            for k in desiredKeys.keys {
                if let existing = live[k] {
                    snapEntries[k] = .set(existing)
                } else {
                    // Record absence so rollback removes newly created keys!
                    snapEntries[k] = .delete
                }
            }
            if a.has("strict") {
                for (k, existing) in live where desiredKeys[k] == nil {
                    snapEntries[k] = .set(existing)
                }
            }
            if !snapEntries.isEmpty {
                snapshotDomains[dom] = snapEntries
            }
        }

        let diffItems = computeManifestDiff(
            desired: manifest, actualByDomain: preState,
            domainFilter: domainFilter, strict: a.has("strict")
        )
        let pendingCount = diffItems.filter { $0.status != "match" }.count

        var savedSnapshotID: String? = nil
        if pendingCount > 0 && !dryRunMode && !a.has("no-snapshot") && !snapshotDomains.isEmpty {
            let snapManifest = Manifest(
                schemaVersion: MANIFEST_SCHEMA_VERSION,
                host: currentHostMode ? "current" : "any",
                exportedAt: nowISO8601(),
                macosVersion: macOSVersionString(),
                label: "pre-apply",
                domains: snapshotDomains
            )
            let meta = try saveSnapshot(manifest: snapManifest, label: "pre-apply")
            savedSnapshotID = meta.id
            vlog("saved pre-apply snapshot: \(meta.id)")
        }

        var results: [TransactionResult] = []
        var changedDomains = Set<String>()
        var unconfirmedCount = 0

        for item in diffItems {
            let target = resolveDomain(item.domain)
            switch item.status {
            case "match":
                let v = item.actual
                results.append(TransactionResult(
                    domain: item.domain, key: item.key, path: nil,
                    action: "noop", changed: false, confirmed: true, before: v, after: v
                ))
            case "drift", "missing":
                if case .set(let wantVal) = item.desired! {
                    let res = try transactSet(
                        target: target, key: item.key, nestedPath: nil, value: wantVal,
                        currentHost: currentHostMode, dryRun: dryRunMode, timeout: timeoutSec
                    )
                    results.append(res)
                    if res.changed { changedDomains.insert(item.domain) }
                    if !res.confirmed { unconfirmedCount += 1 }
                }
            case "delete_pending", "extra":
                let res = try transactDelete(
                    target: target, key: item.key, nestedPath: nil,
                    currentHost: currentHostMode, dryRun: dryRunMode, timeout: timeoutSec
                )
                results.append(res)
                if res.changed { changedDomains.insert(item.domain) }
                if !res.confirmed { unconfirmedCount += 1 }
            default:
                break
            }
        }

        var restarted: [String] = []
        if !changedDomains.isEmpty && (a.has("restart") || a.has("apply")) {
            restarted = reloadServices(forDomains: Array(changedDomains).sorted(), dryRun: dryRunMode)
        }

        let appliedCount = results.filter { $0.changed && $0.confirmed }.count
        let unchangedCount = results.filter { !$0.changed }.count
        let ok = (unconfirmedCount == 0)

        if jsonMode {
            var obj: [String: Any] = [
                "success": ok,
                "action": "apply",
                "dry_run": dryRunMode,
                "host": currentHostMode ? "current" : "any",
                "changed": appliedCount > 0,
                "summary": [
                    "total": results.count,
                    "applied": appliedCount,
                    "unchanged": unchangedCount,
                    "unconfirmed": unconfirmedCount,
                ],
                "results": results.map { $0.toJSON(dryRun: dryRunMode) },
            ]
            if let sid = savedSnapshotID { obj["snapshot_id"] = sid }
            if !restarted.isEmpty { obj["restarted"] = restarted }
            if !ok {
                obj["code"] = Int(ExitCode.unconfirmed)
                obj["error"] = "\(unconfirmedCount) key(s) failed read-back verification"
            }
            emitJSON(obj)
        } else {
            let prefix = dryRunMode ? "[dry-run] " : ""
            for r in results where r.changed {
                let mark = r.confirmed ? "✓" : "✗"
                if r.action == "delete" {
                    say("\(prefix)\(mark) delete \(r.domain) \(r.key)")
                } else {
                    say("\(prefix)\(mark) set    \(r.domain) \(r.key) = \(r.after?.humanSummary() ?? "?")")
                }
            }
            let snapNote = savedSnapshotID.map { " (snapshot: \($0))" } ?? ""
            let restartNote = restarted.isEmpty ? "" : " (restarted: \(restarted.joined(separator: ", ")))"
            say("\(prefix)apply complete: \(appliedCount) applied, \(unchangedCount) unchanged, \(unconfirmedCount) unconfirmed\(snapNote)\(restartNote)")
        }

        if !ok { exit(ExitCode.unconfirmed) }
    } catch let e as DefaultsError {
        fail(e.description, code: e.code)
    } catch {
        fail(error.localizedDescription, code: ExitCode.failed)
    }
}

func cmdSnapshot(_ args: [String]) {
    let a = parseSubArgs(args)
    if a.has("help") { printSubcommandHelp("snapshot"); exit(ExitCode.ok) }
    let sub = a.pos.first ?? "list"
    let rest = Array(a.pos.dropFirst())

    do {
        switch sub {
        case "list", "ls":
            let snaps = listSnapshots()
            if jsonMode {
                emitJSON([
                    "success": true,
                    "count": snaps.count,
                    "directory": snapshotsDirURL().path,
                    "snapshots": snaps.map { s -> [String: Any] in
                        var o: [String: Any] = [
                            "id": s.id,
                            "created_at": s.createdAt,
                            "host": s.host,
                            "domain_count": s.domainCount,
                            "key_count": s.keyCount,
                            "path": s.path.path,
                        ]
                        if let l = s.label { o["label"] = l }
                        return o
                    },
                ])
                return
            }
            if quietMode {
                for s in snaps { print(s.id) }
                return
            }
            if snaps.isEmpty {
                say("No snapshots saved in \(snapshotsDirURL().path).")
                return
            }
            for s in snaps {
                let lbl = s.label.map { " (\($0))" } ?? ""
                say("\(s.id)\(lbl)  [\(s.domainCount) domain(s), \(s.keyCount) key(s)]  \(s.createdAt)")
            }

        case "save", "create":
            guard !rest.isEmpty else {
                fail("usage: defaults-tool snapshot save <domain...> [--name <label>]", code: ExitCode.usage)
            }
            var domainsMap: [String: [String: ManifestEntry]] = [:]
            for raw in rest {
                let target = resolveDomain(raw)
                let live = try PrefsStore.readDomain(target, currentHost: currentHostMode)
                var entries: [String: ManifestEntry] = [:]
                for (k, v) in live { entries[k] = .set(v) }
                domainsMap[target.displayName] = entries
            }
            let manifest = Manifest(
                schemaVersion: MANIFEST_SCHEMA_VERSION,
                host: currentHostMode ? "current" : "any",
                exportedAt: nowISO8601(),
                macosVersion: macOSVersionString(),
                label: a.val("name"),
                domains: domainsMap
            )
            if dryRunMode {
                let keyCount = domainsMap.values.reduce(0) { $0 + $1.count }
                if jsonMode {
                    emitJSON(["success": true, "action": "snapshot_save", "dry_run": true, "domain_count": domainsMap.count, "key_count": keyCount])
                } else {
                    say("[dry-run] would save snapshot of \(domainsMap.count) domain(s), \(keyCount) key(s)")
                }
                return
            }
            let meta = try saveSnapshot(manifest: manifest, label: a.val("name"))
            if jsonMode {
                emitJSON([
                    "success": true, "action": "snapshot_save", "id": meta.id,
                    "path": meta.path.path, "domain_count": meta.domainCount, "key_count": meta.keyCount
                ])
            } else {
                say("saved snapshot: \(meta.id) (\(meta.domainCount) domain(s), \(meta.keyCount) key(s))")
            }

        case "show":
            let idArg = rest.first ?? "latest"
            let (id, url) = try resolveSnapshotURL(idArg)
            let data = try Data(contentsOf: url)
            if jsonMode {
                if let obj = try? JSONSerialization.jsonObject(with: data) {
                    emitJSON(obj)
                }
            } else {
                let text = String(decoding: data, as: UTF8.self)
                print(text, terminator: text.hasSuffix("\n") ? "" : "\n")
                vlog("snapshot \(id) at \(url.path)")
            }

        case "diff":
            let idArg = rest.first ?? "latest"
            let (_, url) = try resolveSnapshotURL(idArg)
            var forwardArgs = [url.path]
            if let d = a.val("domain") { forwardArgs += ["--domain", d] }
            if a.has("strict") { forwardArgs.append("--strict") }
            if a.has("exit-code") { forwardArgs.append("--exit-code") }
            if a.has("regex") { forwardArgs.append("--regex") }
            cmdDiff(forwardArgs, forceExitCode: false)

        case "rollback", "restore":
            let idArg = rest.first ?? "latest"
            let (_, url) = try resolveSnapshotURL(idArg)
            var forwardArgs = [url.path, "--no-snapshot"]
            if let d = a.val("domain") { forwardArgs += ["--domain", d] }
            if a.has("restart") || a.has("apply") { forwardArgs.append("--restart") }
            if a.has("strict") { forwardArgs.append("--strict") }
            if a.has("regex") { forwardArgs.append("--regex") }
            cmdApply(forwardArgs)

        case "delete", "rm":
            guard let targetID = rest.first else {
                fail("usage: defaults-tool snapshot delete <id|all>", code: ExitCode.usage)
            }
            if targetID == "all" {
                if !forceMode {
                    fail("refusing to delete all snapshots without --force", code: ExitCode.refused)
                }
                let snaps = listSnapshots()
                if !dryRunMode {
                    for s in snaps { try FileManager.default.removeItem(at: s.path) }
                }
                if jsonMode {
                    emitJSON(["success": true, "action": "snapshot_delete_all", "dry_run": dryRunMode, "deleted": snaps.count])
                } else {
                    say("\(dryRunMode ? "[dry-run] " : "")deleted \(snaps.count) snapshot(s)")
                }
                return
            }
            let (id, url) = try resolveSnapshotURL(targetID)
            if !dryRunMode {
                try FileManager.default.removeItem(at: url)
            }
            if jsonMode {
                emitJSON(["success": true, "action": "snapshot_delete", "dry_run": dryRunMode, "id": id])
            } else {
                say("\(dryRunMode ? "[dry-run] " : "")deleted snapshot: \(id)")
            }

        default:
            fail("unknown snapshot action '\(sub)' (expected list|save|show|diff|rollback|delete)", code: ExitCode.usage)
        }
    } catch let e as DefaultsError {
        fail(e.description, code: e.code)
    } catch {
        fail(error.localizedDescription, code: ExitCode.failed)
    }
}

func cmdRollback(_ args: [String]) {
    let a = parseSubArgs(args)
    if a.has("help") { printSubcommandHelp("rollback"); exit(ExitCode.ok) }
    var forwarded = ["rollback"]
    if let first = a.pos.first { forwarded.append(first) } else { forwarded.append("latest") }
    if let d = a.val("domain") { forwarded += ["--domain", d] }
    if a.has("restart") || a.has("apply") { forwarded.append("--restart") }
    if a.has("strict") { forwarded.append("--strict") }
    if a.has("regex") { forwarded.append("--regex") }
    cmdSnapshot(forwarded)
}

func cmdAlias(_ args: [String]) {
    let a = parseSubArgs(args)
    if a.has("help") { printSubcommandHelp("alias"); exit(ExitCode.ok) }
    let sub = a.pos.first ?? "list"
    let rest = Array(a.pos.dropFirst())

    do {
        switch sub {
        case "list", "ls":
            let user = loadUserAliases()
            let merged = effectiveAliases()
            if jsonMode {
                emitJSON([
                    "success": true,
                    "config_file": aliasesFileURL().path,
                    "builtin": BUILTIN_DOMAIN_ALIASES,
                    "user": user,
                    "effective": merged,
                ])
                return
            }
            for k in merged.keys.sorted() {
                let src = user[k] != nil ? "user" : "builtin"
                if quietMode {
                    print("\(k)=\(merged[k]!)")
                } else {
                    let pad = String(repeating: " ", count: max(1, 18 - k.count))
                    say("\(k)\(pad)-> \(merged[k]!)  (\(src))")
                }
            }

        case "set", "add":
            guard rest.count == 2 else {
                fail("usage: defaults-tool alias set <name> <domain>", code: ExitCode.usage)
            }
            let name = rest[0].lowercased()
            let domain = rest[1]
            var user = loadUserAliases()
            let changed = user[name] != domain
            user[name] = domain
            if !dryRunMode && changed {
                try saveUserAliases(user)
            }
            if jsonMode {
                emitJSON(["success": true, "action": "alias_set", "name": name, "domain": domain, "changed": changed, "dry_run": dryRunMode])
            } else {
                say("\(dryRunMode ? "[dry-run] " : "")alias \(name) -> \(domain)")
            }

        case "remove", "rm", "delete":
            guard rest.count == 1 else {
                fail("usage: defaults-tool alias remove <name>", code: ExitCode.usage)
            }
            let name = rest[0].lowercased()
            var user = loadUserAliases()
            let existed = user.removeValue(forKey: name) != nil
            if !dryRunMode && existed {
                try saveUserAliases(user)
            }
            if jsonMode {
                emitJSON(["success": true, "action": "alias_remove", "name": name, "changed": existed, "dry_run": dryRunMode])
            } else {
                say(existed ? "\(dryRunMode ? "[dry-run] " : "")removed alias '\(name)'" : "alias '\(name)' not defined in user config")
            }

        default:
            fail("unknown alias action '\(sub)' (expected list|set|remove)", code: ExitCode.usage)
        }
    } catch {
        fail(error.localizedDescription, code: ExitCode.failed)
    }
}

func cmdReload(_ args: [String]) {
    let a = parseSubArgs(args)
    if a.has("help") { printSubcommandHelp("reload"); exit(ExitCode.ok) }
    guard !a.pos.isEmpty else {
        fail("usage: defaults-tool reload <domain...> (e.g. `defaults-tool reload dock finder`)", code: ExitCode.usage)
    }
    let resolved = a.pos.map { resolveDomain($0).displayName }
    let restarted = reloadServices(forDomains: resolved, dryRun: dryRunMode)
    if jsonMode {
        emitJSON([
            "success": true,
            "action": "reload",
            "dry_run": dryRunMode,
            "domains": resolved,
            "restarted": restarted,
        ])
    } else if restarted.isEmpty {
        say("No running GUI services mapped to: \(resolved.joined(separator: ", "))")
    } else {
        say("\(dryRunMode ? "[dry-run] would restart" : "restarted"): \(restarted.joined(separator: ", "))")
    }
}

// MARK: - Hierarchical Tree View (`tree`)

final class TreeNode {
    let kind: String
    let name: String
    var valueType: String? = nil
    var value: PlistValue? = nil
    var diffStatus: String? = nil
    var desired: ManifestEntry? = nil
    var meta: [String: Any] = [:]
    var children: [TreeNode]? = nil
    var truncated: Bool = false
    var omitted: Int = 0

    init(kind: String, name: String) {
        self.kind = kind
        self.name = name
    }

    func toJSON(includeValues: Bool) -> [String: Any] {
        var obj: [String: Any] = [
            "kind": kind,
            "name": name,
        ]
        if let vt = valueType { obj["type"] = vt }
        if includeValues, let v = value {
            // Omit redundant full subtree payload on expanded containers; keep scalar/unexpanded values
            switch v {
            case .array, .dict:
                if children == nil { obj["value"] = v.toJSON() }
            default:
                obj["value"] = v.toJSON()
            }
        }
        if let ds = diffStatus { obj["diff_status"] = ds }
        if let des = desired { obj["desired"] = des.toJSON() }
        if !meta.isEmpty { obj["meta"] = meta }
        if truncated {
            obj["truncated"] = true
            obj["omitted"] = omitted
        }
        if let ch = children {
            obj["children"] = ch.map { $0.toJSON(includeValues: includeValues) }
        }
        return obj
    }

    var anyTruncated: Bool {
        if truncated { return true }
        return children?.contains(where: { $0.anyTruncated }) ?? false
    }
}

final class TreeBudget {
    let maxDepth: Int     // 0 = unlimited
    let limit: Int        // per-node child cap, 0 = unlimited
    let maxNodes: Int     // total node cap, 0 = unlimited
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

func vendorGroup(for domain: String) -> String {
    if domain == "NSGlobalDomain" { return "NSGlobalDomain" }
    if domain.hasPrefix("/") { return "files" }
    let parts = domain.split(separator: ".")
    if parts.count >= 2 {
        return "\(parts[0]).\(parts[1])"
    }
    return "other"
}

func buildValueNode(
    kind: String,
    name: String,
    val: PlistValue,
    depth: Int,
    budget: TreeBudget,
    includeValues: Bool
) -> TreeNode {
    let node = TreeNode(kind: kind, name: name)
    node.valueType = val.typeName
    node.value = val

    switch val {
    case .dict(let d):
        node.meta["count"] = d.count
        if budget.canExpand(atDepth: depth) && !d.isEmpty {
            let keys = d.keys.sorted()
            var kids: [TreeNode] = []
            let cap = budget.limit > 0 ? min(budget.limit, keys.count) : keys.count
            for k in keys.prefix(cap) {
                guard budget.takeSlot() else { break }
                kids.append(buildValueNode(
                    kind: "key", name: k, val: d[k]!, depth: depth + 1,
                    budget: budget, includeValues: includeValues
                ))
            }
            node.children = kids
            if kids.count < keys.count {
                node.truncated = true
                node.omitted = keys.count - kids.count
            }
        }
    case .array(let a):
        node.meta["count"] = a.count
        if budget.canExpand(atDepth: depth) && !a.isEmpty {
            var kids: [TreeNode] = []
            let cap = budget.limit > 0 ? min(budget.limit, a.count) : a.count
            for idx in 0..<cap {
                guard budget.takeSlot() else { break }
                kids.append(buildValueNode(
                    kind: "item", name: String(idx), val: a[idx], depth: depth + 1,
                    budget: budget, includeValues: includeValues
                ))
            }
            node.children = kids
            if kids.count < a.count {
                node.truncated = true
                node.omitted = a.count - kids.count
            }
        }
    case .data(let d):
        node.meta["bytes"] = d.count
    default:
        break
    }
    return node
}

func formatTreeNodeLabel(_ node: TreeNode, includeValues: Bool) -> String {
    switch node.kind {
    case "root":
        let doms = node.meta["domain_count"] as? Int ?? 0
        return "\(node.name)  [\(doms) domain\(doms == 1 ? "" : "s")]"
    case "group":
        let cnt = node.meta["domain_count"] as? Int ?? 0
        return "\(node.name)  (\(cnt) domain\(cnt == 1 ? "" : "s"))"
    case "domain":
        var parts: [String] = []
        if let al = node.meta["alias"] as? String { parts.append("alias: \(al)") }
        if let kc = node.meta["key_count"] as? Int { parts.append("\(kc) key\(kc == 1 ? "" : "s")") }
        let suffix = parts.isEmpty ? "" : "  (\(parts.joined(separator: ", ")))"
        return "\(node.name)\(suffix)"
    case "key", "item":
        let diffPrefix: String
        switch node.diffStatus {
        case "match": diffPrefix = "✓ "
        case "drift": diffPrefix = "~ "
        case "missing": diffPrefix = "+ "
        case "delete_pending": diffPrefix = "- "
        default: diffPrefix = ""
        }
        let typeTag = node.valueType.map { " [\($0)]" } ?? ""
        if node.diffStatus == "missing", let des = node.desired {
            return "\(diffPrefix)\(node.name)  <unset> -> \(entrySummary(des))"
        }
        if node.diffStatus == "delete_pending" {
            return "\(diffPrefix)\(node.name)\(typeTag) = \(node.value?.humanSummary(maxLen: 70) ?? "?") -> <delete>"
        }
        if let v = node.value {
            switch v {
            case .dict(let d):
                let summary = "[\(v.typeName), \(d.count) key\(d.count == 1 ? "" : "s")]"
                if !includeValues || node.children != nil { return "\(diffPrefix)\(node.name) \(summary)" }
                return "\(diffPrefix)\(node.name) \(summary)"
            case .array(let a):
                let summary = "[\(v.typeName), \(a.count) item\(a.count == 1 ? "" : "s")]"
                return "\(diffPrefix)\(node.name) \(summary)"
            default:
                if !includeValues { return "\(diffPrefix)\(node.name)\(typeTag)" }
                if node.diffStatus == "drift", let des = node.desired {
                    return "\(diffPrefix)\(node.name)\(typeTag) = \(v.humanSummary(maxLen: 70))  (desired: \(entrySummary(des)))"
                }
                return "\(diffPrefix)\(node.name)\(typeTag) = \(v.humanSummary(maxLen: 90))"
            }
        }
        return "\(diffPrefix)\(node.name)\(typeTag)"
    default:
        return node.name
    }
}

func renderTreeHuman(_ root: TreeNode, includeValues: Bool, ascii: Bool) {
    let branch = ascii ? "|-- " : "├── "
    let lastBranch = ascii ? "`-- " : "└── "
    let pipe = ascii ? "|   " : "│   "
    let space = "    "
    let ellipsis = ascii ? "..." : "…"

    say(formatTreeNodeLabel(root, includeValues: includeValues))

    func walk(_ node: TreeNode, prefix: String) {
        let kids = node.children ?? []
        let hasMore = node.truncated && node.omitted > 0
        let totalLines = kids.count + (hasMore ? 1 : 0)

        for (i, child) in kids.enumerated() {
            let isLast = (i == totalLines - 1)
            let conn = isLast ? lastBranch : branch
            say("\(prefix)\(conn)\(formatTreeNodeLabel(child, includeValues: includeValues))")
            if (child.children != nil && !(child.children?.isEmpty ?? true)) || (child.truncated && child.omitted > 0) {
                walk(child, prefix: prefix + (isLast ? space : pipe))
            }
        }
        if hasMore {
            say("\(prefix)\(lastBranch)\(ellipsis) (+\(node.omitted) more)")
        }
    }

    walk(root, prefix: "")
}

func renderTreeQuiet(_ root: TreeNode, includeValues: Bool) {
    func walk(_ node: TreeNode, pathParts: [String]) {
        let kids = node.children ?? []
        switch node.kind {
        case "root", "group":
            for c in kids { walk(c, pathParts: pathParts) }
        case "domain":
            if kids.isEmpty {
                print(node.name)
            } else {
                for c in kids { walk(c, pathParts: [node.name]) }
            }
        case "key", "item":
            let nextPath = pathParts + [node.name]
            if !kids.isEmpty {
                for c in kids { walk(c, pathParts: nextPath) }
            } else {
                let p = nextPath.joined(separator: "/")
                if includeValues, let v = node.value {
                    print("\(p)=\(v.rawString())")
                } else {
                    print(p)
                }
            }
        default:
            for c in kids { walk(c, pathParts: pathParts) }
        }
    }
    walk(root, pathParts: [])
    fflush(stdout)
}

func cmdTree(_ args: [String]) {
    let a = parseSubArgs(args, allowShortNAsLimit: true)
    if a.has("help") { printSubcommandHelp("tree"); exit(ExitCode.ok) }
    if a.has("apple") && a.has("third-party") {
        fail("--apple and --third-party cannot be combined", code: ExitCode.usage)
    }

    let hasExplicitTargets = !a.pos.isEmpty
    let defaultDepth = hasExplicitTargets ? 3 : 2
    var maxDepth = defaultDepth
    if let ds = a.val("depth") {
        guard let n = Int(ds), n >= 0 else {
            fail("invalid --depth '\(ds)' (expected whole number >= 0)", code: ExitCode.usage)
        }
        maxDepth = n
    }
    var limit = 25
    if let ls = a.val("limit") {
        guard let n = Int(ls), n >= 0 else {
            fail("invalid --limit '\(ls)' (expected whole number >= 0)", code: ExitCode.usage)
        }
        limit = n
    }
    var maxNodes = 500
    if let msVal = a.val("max-nodes") {
        guard let n = Int(msVal), n >= 0 else {
            fail("invalid --max-nodes '\(msVal)' (expected whole number >= 0)", code: ExitCode.usage)
        }
        maxNodes = n
    }

    let groupMode: String
    if let g = a.val("group")?.lowercased() {
        guard g == "vendor" || g == "none" else {
            fail("invalid --group '\(g)' (expected vendor|none)", code: ExitCode.usage)
        }
        groupMode = g
    } else {
        groupMode = hasExplicitTargets ? "none" : "vendor"
    }

    let includeValues = !(a.has("keys-only") || a.has("no-values"))
    let ascii = a.has("ascii")
    let keyFilterPattern = a.val("key") ?? a.val("match")
    let keyMatcher = keyFilterPattern.map { StringMatcher.compile($0, forceRegex: a.has("regex")) }

    do {
        var diffManifest: Manifest? = nil
        if let diffSrc = a.val("diff") {
            let data = try readInputData(source: diffSrc)
            diffManifest = try Manifest.parse(data: data)
        }

        // Resolve target domains
        var targets: [DomainTarget] = []
        var seen = Set<String>()
        if hasExplicitTargets {
            let allDomains = PrefsStore.listDomains(currentHost: currentHostMode, withCounts: false)
            for raw in a.pos {
                let direct = resolveDomain(raw)
                if direct.isFile {
                    if !seen.contains(direct.displayName) {
                        seen.insert(direct.displayName)
                        targets.append(direct)
                    }
                    continue
                }
                let m = StringMatcher.compile(raw, forceRegex: a.has("regex"))
                if m.isExplicitPattern {
                    for d in allDomains where m.matches(d.domain) || (d.alias.map { m.matches($0) } ?? false) {
                        if !seen.contains(d.domain) {
                            seen.insert(d.domain)
                            targets.append(d.domain == "NSGlobalDomain" ? .global : .named(d.domain))
                        }
                    }
                } else {
                    if !seen.contains(direct.displayName) {
                        seen.insert(direct.displayName)
                        targets.append(direct)
                    }
                }
            }
        } else if let dm = diffManifest {
            for dom in dm.domains.keys.sorted() {
                let t = resolveDomain(dom)
                if !seen.contains(t.displayName) {
                    seen.insert(t.displayName)
                    targets.append(t)
                }
            }
        } else {
            let allDomains = PrefsStore.listDomains(currentHost: currentHostMode, withCounts: false)
            for d in allDomains {
                if !seen.contains(d.domain) {
                    seen.insert(d.domain)
                    targets.append(d.domain == "NSGlobalDomain" ? .global : .named(d.domain))
                }
            }
        }

        if a.has("apple") {
            targets = targets.filter { $0.displayName == "NSGlobalDomain" || $0.displayName.hasPrefix("com.apple.") }
        } else if a.has("third-party") {
            targets = targets.filter { $0.displayName != "NSGlobalDomain" && !$0.displayName.hasPrefix("com.apple.") }
        }

        let revAliases = reverseAliasMap()
        let budget = TreeBudget(maxDepth: maxDepth, limit: limit, maxNodes: maxNodes)
        let root = TreeNode(kind: "root", name: "defaults (\(currentHostMode ? "current" : "any"))")
        root.meta["host"] = currentHostMode ? "current" : "any"
        root.meta["domain_count"] = targets.count
        root.meta["group"] = groupMode

        func buildDomainNode(_ target: DomainTarget, atDepth depth: Int) -> TreeNode {
            let dNode = TreeNode(kind: "domain", name: target.displayName)
            if let al = revAliases[target.displayName] { dNode.meta["alias"] = al }

            let needsKeys = budget.canExpand(atDepth: depth) || diffManifest != nil || keyMatcher != nil
            if needsKeys {
                let live = (try? PrefsStore.readDomain(target, currentHost: currentHostMode)) ?? [:]
                let desiredForDom = diffManifest?.domains[target.displayName] ?? [:]

                var candidateKeys = Set(live.keys).union(desiredForDom.keys)
                if let km = keyMatcher {
                    candidateKeys = candidateKeys.filter { km.matches($0) }
                }
                let sortedKeys = candidateKeys.sorted()
                dNode.meta["key_count"] = sortedKeys.count

                if budget.canExpand(atDepth: depth) && !sortedKeys.isEmpty {
                    var kids: [TreeNode] = []
                    let cap = budget.limit > 0 ? min(budget.limit, sortedKeys.count) : sortedKeys.count
                    for k in sortedKeys.prefix(cap) {
                        guard budget.takeSlot() else { break }
                        let liveVal = live[k]
                        let wantEntry = desiredForDom[k]
                        let kNode: TreeNode
                        if let v = liveVal {
                            kNode = buildValueNode(
                                kind: "key", name: k, val: v, depth: depth + 1,
                                budget: budget, includeValues: includeValues
                            )
                        } else {
                            kNode = TreeNode(kind: "key", name: k)
                        }
                        if let want = wantEntry {
                            kNode.desired = want
                            switch want {
                            case .delete:
                                kNode.diffStatus = (liveVal != nil) ? "delete_pending" : "match"
                            case .set(let wv):
                                if let lv = liveVal {
                                    kNode.diffStatus = (lv == wv) ? "match" : "drift"
                                } else {
                                    kNode.diffStatus = "missing"
                                }
                            }
                        }
                        kids.append(kNode)
                    }
                    dNode.children = kids
                    if kids.count < sortedKeys.count {
                        dNode.truncated = true
                        dNode.omitted = sortedKeys.count - kids.count
                    }
                }
            }
            return dNode
        }

        if budget.canExpand(atDepth: 0) && !targets.isEmpty {
            if groupMode == "vendor" {
                var grouped: [String: [DomainTarget]] = [:]
                for t in targets {
                    grouped[vendorGroup(for: t.displayName), default: []].append(t)
                }
                let groupNames = grouped.keys.sorted()
                var groupKids: [TreeNode] = []
                let gCap = budget.limit > 0 ? min(budget.limit, groupNames.count) : groupNames.count
                for gName in groupNames.prefix(gCap) {
                    guard budget.takeSlot() else { break }
                    let doms = grouped[gName]!.sorted { $0.displayName < $1.displayName }
                    let gNode = TreeNode(kind: "group", name: gName)
                    gNode.meta["domain_count"] = doms.count
                    if budget.canExpand(atDepth: 1) {
                        var domKids: [TreeNode] = []
                        let dCap = budget.limit > 0 ? min(budget.limit, doms.count) : doms.count
                        for t in doms.prefix(dCap) {
                            guard budget.takeSlot() else { break }
                            domKids.append(buildDomainNode(t, atDepth: 2))
                        }
                        gNode.children = domKids
                        if domKids.count < doms.count {
                            gNode.truncated = true
                            gNode.omitted = doms.count - domKids.count
                        }
                    }
                    groupKids.append(gNode)
                }
                root.children = groupKids
                if groupKids.count < groupNames.count {
                    root.truncated = true
                    root.omitted = groupNames.count - groupKids.count
                }
            } else {
                var domKids: [TreeNode] = []
                let dCap = budget.limit > 0 ? min(budget.limit, targets.count) : targets.count
                for t in targets.prefix(dCap) {
                    guard budget.takeSlot() else { break }
                    domKids.append(buildDomainNode(t, atDepth: 1))
                }
                root.children = domKids
                if domKids.count < targets.count {
                    root.truncated = true
                    root.omitted = targets.count - domKids.count
                }
            }
        }

        if jsonMode {
            emitJSON([
                "success": true,
                "tool": TOOL_NAME,
                "depth": maxDepth,
                "limit": limit,
                "max_nodes": maxNodes,
                "group": groupMode,
                "node_count": budget.nodeCount,
                "truncated": root.anyTruncated || budget.hitMaxNodes,
                "root": root.toJSON(includeValues: includeValues),
            ])
            return
        }
        if quietMode {
            renderTreeQuiet(root, includeValues: includeValues)
            return
        }
        renderTreeHuman(root, includeValues: includeValues, ascii: ascii)
    } catch let e as DefaultsError {
        fail(e.description, code: e.code)
    } catch {
        fail(error.localizedDescription, code: ExitCode.failed)
    }
}

// MARK: - Live Watch (`watch` / `tail`)

var watchKeepAlive: [AnyObject] = []

func cmdWatch(_ args: [String]) {
    let a = parseSubArgs(args)
    if a.has("help") { printSubcommandHelp("watch"); exit(ExitCode.ok) }

    var intervalSec = 0.5
    if let iv = a.val("interval") {
        guard let d = Double(iv), d >= 0.05 else {
            fail("invalid --interval '\(iv)' (expected seconds >= 0.05)", code: ExitCode.usage)
        }
        intervalSec = d
    }
    let keyMatcher = a.val("key").map { StringMatcher.compile($0, forceRegex: a.has("regex")) }
    let emitInitial = a.has("initial")
    let once = a.has("once")

    // Resolve explicit watch targets, or watch ~/Library/Preferences if none specified
    let explicitTargets: [DomainTarget] = a.pos.map { resolveDomain($0) }
    var snapshots: [String: [String: PlistValue]] = [:]
    var mtimes: [String: (Date, UInt64)] = [:]

    let prefsDir = FileManager.default.homeDirectoryForCurrentUser
        .appendingPathComponent(currentHostMode ? "Library/Preferences/ByHost" : "Library/Preferences")

    func scanPrefsMtimes() -> [String: (Date, UInt64)] {
        var out: [String: (Date, UInt64)] = [:]
        guard let files = try? FileManager.default.contentsOfDirectory(atPath: prefsDir.path) else { return out }
        let fm = FileManager.default
        for f in files where f.hasSuffix(".plist") {
            let full = prefsDir.appendingPathComponent(f).path
            if let attrs = try? fm.attributesOfItem(atPath: full),
               let mt = attrs[.modificationDate] as? Date,
               let sz = attrs[.size] as? NSNumber {
                out[full] = (mt, sz.uint64Value)
            }
        }
        return out
    }

    func domainNameFromPlistPath(_ path: String) -> DomainTarget {
        let base = URL(fileURLWithPath: path).lastPathComponent
        if base.hasPrefix(".GlobalPreferences") { return .global }
        let stem = String(base.dropLast(6))
        if currentHostMode, let dot = stem.lastIndex(of: ".") {
            return .named(String(stem[..<dot]))
        }
        return .named(stem)
    }

    // Seed initial state
    var initialKeyCount = 0
    if !explicitTargets.isEmpty {
        for t in explicitTargets {
            let d = (try? PrefsStore.readDomain(t, currentHost: currentHostMode)) ?? [:]
            snapshots[t.displayName] = d
            initialKeyCount += d.count
        }
    } else {
        mtimes = scanPrefsMtimes()
        for path in mtimes.keys {
            let t = domainNameFromPlistPath(path)
            if snapshots[t.displayName] == nil, let d = try? PrefsStore.readPlistFile(path) {
                snapshots[t.displayName] = d
                initialKeyCount += d.count
            }
        }
    }

    if emitInitial {
        if jsonMode {
            emitJSON([
                "event": "initial",
                "timestamp": nowISO8601(),
                "host": currentHostMode ? "current" : "any",
                "domains": snapshots.keys.sorted(),
                "domain_count": snapshots.count,
                "key_count": initialKeyCount,
            ])
        } else {
            let scope = explicitTargets.isEmpty ? "all user preferences (\(snapshots.count) domains)" : explicitTargets.map(\.displayName).joined(separator: ", ")
            say("watching \(scope) (interval \(intervalSec)s; Ctrl-C to stop)")
        }
    } else {
        vlog("watching \(explicitTargets.isEmpty ? "all user preferences" : explicitTargets.map(\.displayName).joined(separator: ", "))")
    }

    func emitChange(event: String, domain: String, key: String, before: PlistValue?, after: PlistValue?) {
        if let km = keyMatcher, !km.matches(key) { return }
        let ts = nowISO8601()
        if jsonMode {
            var obj: [String: Any] = [
                "event": event,
                "timestamp": ts,
                "domain": domain,
                "key": key,
                "host": currentHostMode ? "current" : "any",
            ]
            if let b = before {
                obj["before"] = b.toJSON()
                obj["before_type"] = b.typeName
            }
            if let aVal = after {
                obj["after"] = aVal.toJSON()
                obj["type"] = aVal.typeName
            }
            emitJSON(obj)
        } else {
            let shortTs = String(ts.prefix(19)).replacingOccurrences(of: "T", with: " ")
            switch event {
            case "added":
                say("[\(shortTs)] + \(domain) \(key) (\(after?.typeName ?? "?")) = \(after?.humanSummary() ?? "?")")
            case "changed":
                say("[\(shortTs)] ~ \(domain) \(key) (\(after?.typeName ?? "?")): \(before?.humanSummary() ?? "?") -> \(after?.humanSummary() ?? "?")")
            case "deleted":
                say("[\(shortTs)] - \(domain) \(key) (was: \(before?.humanSummary() ?? "?"))")
            default:
                break
            }
        }
    }

    func checkForChanges() {
        var emitted = false
        if !explicitTargets.isEmpty {
            for t in explicitTargets {
                let cur = (try? PrefsStore.readDomain(t, currentHost: currentHostMode)) ?? [:]
                let prev = snapshots[t.displayName] ?? [:]
                let allKeys = Set(prev.keys).union(cur.keys).sorted()
                for k in allKeys {
                    let b = prev[k]
                    let c = cur[k]
                    if b == nil, let c = c {
                        emitChange(event: "added", domain: t.displayName, key: k, before: nil, after: c)
                        emitted = true
                    } else if let b = b, c == nil {
                        emitChange(event: "deleted", domain: t.displayName, key: k, before: b, after: nil)
                        emitted = true
                    } else if let b = b, let c = c, b != c {
                        emitChange(event: "changed", domain: t.displayName, key: k, before: b, after: c)
                        emitted = true
                    }
                }
                snapshots[t.displayName] = cur
            }
        } else {
            let nowMtimes = scanPrefsMtimes()
            for (path, meta) in nowMtimes {
                let prevMeta = mtimes[path]
                if prevMeta == nil || prevMeta!.0 != meta.0 || prevMeta!.1 != meta.1 {
                    let t = domainNameFromPlistPath(path)
                    let cur = (try? PrefsStore.readPlistFile(path)) ?? [:]
                    let prev = snapshots[t.displayName] ?? [:]
                    let allKeys = Set(prev.keys).union(cur.keys).sorted()
                    for k in allKeys {
                        let b = prev[k]
                        let c = cur[k]
                        if b == nil, let c = c {
                            emitChange(event: "added", domain: t.displayName, key: k, before: nil, after: c)
                            emitted = true
                        } else if let b = b, c == nil {
                            emitChange(event: "deleted", domain: t.displayName, key: k, before: b, after: nil)
                            emitted = true
                        } else if let b = b, let c = c, b != c {
                            emitChange(event: "changed", domain: t.displayName, key: k, before: b, after: c)
                            emitted = true
                        }
                    }
                    snapshots[t.displayName] = cur
                }
            }
            mtimes = nowMtimes
        }

        if emitted && once {
            exit(ExitCode.ok)
        }
    }

    let q = DispatchQueue(label: "defaults-tool.watch")

    // Watch directories via kqueue FSEvents for immediate wakeups
    var watchDirs = Set<String>()
    if explicitTargets.isEmpty {
        watchDirs.insert(prefsDir.path)
    } else {
        for t in explicitTargets {
            if case .file(let p) = t {
                watchDirs.insert(URL(fileURLWithPath: p).deletingLastPathComponent().path)
            } else {
                watchDirs.insert(prefsDir.path)
            }
        }
    }
    for dirPath in watchDirs {
        let fd = open(dirPath, O_EVTONLY)
        if fd >= 0 {
            let src = DispatchSource.makeFileSystemObjectSource(
                fileDescriptor: fd, eventMask: [.write, .rename, .extend, .attrib], queue: q
            )
            src.setEventHandler { checkForChanges() }
            src.setCancelHandler { close(fd) }
            src.resume()
            watchKeepAlive.append(src)
        }
    }

    // Periodic timer fallback (catches in-memory cfprefsd updates before disk flush)
    let timer = DispatchSource.makeTimerSource(queue: q)
    let ivMs = max(50, Int((intervalSec * 1000.0).rounded()))
    timer.schedule(deadline: .now() + .milliseconds(ivMs), repeating: .milliseconds(ivMs))
    timer.setEventHandler { checkForChanges() }
    timer.resume()
    watchKeepAlive.append(timer)

    // Clean signal handling
    for sig in [SIGINT, SIGTERM, SIGHUP] {
        signal(sig, SIG_IGN)
        let s = DispatchSource.makeSignalSource(signal: sig, queue: .global())
        s.setEventHandler { exit(ExitCode.ok) }
        s.resume()
        watchKeepAlive.append(s)
    }

    dispatchMain()
}

// MARK: - Unified Logs (`logs`)

final class LockedData: @unchecked Sendable {
    private var d = Data()
    private let lock = NSLock()
    func append(_ x: Data) { lock.lock(); d.append(x); lock.unlock() }
    var text: String { lock.lock(); defer { lock.unlock() }; return String(decoding: d, as: UTF8.self) }
}

let logStampParser: DateFormatter = {
    let f = DateFormatter()
    f.locale = Locale(identifier: "en_US_POSIX")
    f.dateFormat = "yyyy-MM-dd HH:mm:ss.SSSSSSZ"
    return f
}()

struct LogEntry {
    let time: String
    let local: String
    let process: String
    let message: String

    var human: String { "\(local)  \(process): \(message)" }
    var json: [String: Any] { ["time": time, "process": process, "message": message] }
}

func parseLogLine(_ line: Data) -> LogEntry? {
    guard let o = (try? JSONSerialization.jsonObject(with: line)) as? [String: Any],
          let msg = o["eventMessage"] as? String else { return nil }
    if let type = o["eventType"] as? String, type != "logEvent" { return nil }
    let ts = o["timestamp"] as? String ?? ""
    let process = ((o["processImagePath"] as? String) ?? "").split(separator: "/").last.map(String.init) ?? "?"
    let time = logStampParser.date(from: ts).map { isoFormatterFrac.string(from: $0) } ?? ts
    return LogEntry(time: time, local: String(ts.prefix(23)), process: process, message: msg)
}

func cmdLogs(_ args: [String]) {
    let a = parseSubArgs(args, allowShortNAsLimit: true)
    if a.has("help") { printSubcommandHelp("logs"); exit(ExitCode.ok) }
    if let extra = a.pos.first {
        fail("unexpected argument '\(extra)' (filter with --grep or --domain)", code: ExitCode.usage)
    }
    let follow = a.has("follow")
    if follow && a.val("last") != nil {
        fail("--last and --follow cannot be combined", code: ExitCode.usage)
    }
    if follow && a.val("limit") != nil {
        fail("--limit does not apply to --follow", code: ExitCode.usage)
    }
    let last = a.val("last") ?? "30m"
    guard last == "boot" || last.range(of: "^[0-9]+[mhd]?$", options: .regularExpression) != nil else {
        fail("--last takes <number>[m|h|d] or 'boot' (e.g. 30m, 2h, 1d), not '\(last)'", code: ExitCode.usage)
    }
    var limit = 200
    if let l = a.val("limit") {
        guard let n = Int(l), n >= 0 else { fail("--limit takes a whole number >= 0, not '\(l)'", code: ExitCode.usage) }
        limit = n
    }

    var predicate = "(process == \"cfprefsd\" OR subsystem == \"com.apple.defaults\" OR subsystem == \"com.apple.CFPreferences\")"
        + " AND NOT (processImagePath ENDSWITH \"/\(TOOL_NAME)\")"
    if let d = a.val("domain"), !d.isEmpty {
        let resolved = resolveDomain(d).displayName
        let esc = resolved.replacingOccurrences(of: "\\", with: "\\\\").replacingOccurrences(of: "\"", with: "\\\"")
        predicate += " AND eventMessage CONTAINS[c] \"\(esc)\""
    }
    if let g = a.val("grep") {
        if g.isEmpty { fail("--grep requires non-empty text", code: ExitCode.usage) }
        let esc = g.replacingOccurrences(of: "\\", with: "\\\\").replacingOccurrences(of: "\"", with: "\\\"")
        predicate += " AND eventMessage CONTAINS[c] \"\(esc)\""
    }

    let logArgs = follow
        ? ["stream", "--style", "ndjson", "--predicate", predicate]
        : ["show", "--style", "ndjson", "--last", last, "--predicate", predicate]
    vlog("/usr/bin/log " + logArgs.map { $0.contains(" ") ? "'\($0)'" : $0 }.joined(separator: " "))

    let p = Process()
    p.executableURL = URL(fileURLWithPath: "/usr/bin/log")
    p.arguments = logArgs
    let outPipe = Pipe()
    let errPipe = Pipe()
    p.standardOutput = outPipe
    p.standardError = errPipe
    p.standardInput = FileHandle.nullDevice

    let errText = LockedData()
    errPipe.fileHandleForReading.readabilityHandler = { h in
        let d = h.availableData
        if d.isEmpty { h.readabilityHandler = nil } else { errText.append(d) }
    }

    do { try p.run() } catch {
        fail("cannot run /usr/bin/log: \(error.localizedDescription)", code: ExitCode.failed)
    }

    var interrupted = false
    for sig in [SIGINT, SIGTERM, SIGHUP] {
        signal(sig, SIG_IGN)
        let s = DispatchSource.makeSignalSource(signal: sig, queue: .global())
        s.setEventHandler { interrupted = true; if p.isRunning { p.terminate() } }
        s.resume()
        watchKeepAlive.append(s)
    }

    let t0 = Date()
    let marker = Data("\"eventType\":\"logEvent\"".utf8)
    var ring: [Data] = []
    var entries: [LogEntry] = []
    var seen = 0

    func handleLine(_ line: Data) {
        guard line.range(of: marker) != nil else { return }
        if follow {
            guard let e = parseLogLine(line) else { return }
            if jsonMode { emitJSON(e.json) } else { say(e.human) }
        } else if limit == 0 {
            if let e = parseLogLine(line) { entries.append(e) }
        } else {
            seen += 1
            ring.append(Data(line))
            if ring.count > limit { ring.removeFirst(ring.count - limit) }
        }
    }

    let fh = outPipe.fileHandleForReading
    var buf = Data()
    while true {
        let chunk = fh.availableData
        if chunk.isEmpty { break }
        buf.append(chunk)
        var start = buf.startIndex
        while let nl = buf[start...].firstIndex(of: 0x0A) {
            handleLine(buf[start..<nl])
            start = buf.index(after: nl)
        }
        buf = Data(buf[start...])
    }
    if !buf.isEmpty { handleLine(buf) }
    p.waitUntilExit()
    errPipe.fileHandleForReading.readabilityHandler = nil

    if interrupted { exit(follow ? ExitCode.ok : 130) }
    if p.terminationStatus != 0 {
        let why = errText.text.trimmingCharacters(in: .whitespacesAndNewlines)
        fail("/usr/bin/log \(logArgs[0]) exited \(p.terminationStatus)" + (why.isEmpty ? "" : ": \(why)"), code: ExitCode.failed)
    }
    if follow { return }

    if limit > 0 { entries = ring.compactMap(parseLogLine) }
    vlog("log show: \(limit == 0 ? entries.count : seen) entries in \(ms(since: t0)) ms")

    if jsonMode {
        emitJSON(["success": true, "count": entries.count, "entries": entries.map(\.json)])
        return
    }
    if entries.isEmpty {
        say("No cfprefsd / defaults log entries in the last \(last).")
        return
    }
    for e in entries { say(e.human) }
    if limit > 0 && seen > limit {
        say("(newest \(limit) of \(seen); pass --limit 0 for all)")
    }
}

// MARK: - Help & Version

func printVersion() {
    if jsonMode {
        emitJSON([
            "name": TOOL_NAME,
            "version": TOOL_VERSION,
            "suite": SUITE_NAME,
            "suite_version": BUILD_SUITE_VERSION,
            "commit": BUILD_COMMIT,
            "dirty": BUILD_DIRTY,
            "built_at": BUILD_UTC,
        ])
    } else {
        print(versionString())
    }
}

func printGlobalHelp() {
    print("""
\(TOOL_NAME) - native, read-back-verified macOS CFPreferences & plist CLI

Structured, type-safe wrapper over CoreFoundation CFPreferences and `.plist`
files with read-back verification, diff/audit, declarative JSON manifests,
automatic snapshots & rollback, live key-level watching, and cfprefsd logs.

Usage:
  \(TOOL_NAME) <command> [args...] [options]

Commands:
  domains [pattern]              List preference domains (supports globs, /regex/, --apple)
  tree [domains...]              Hierarchical visual/JSON tree of domains, keys & nested values
  get <domain> [key]             Read a key or full domain with exact plist types
  set <domain> <key> <value>     Write a key with type preservation & read-back verification
  toggle <domain> <key>          Flip a boolean preference key with read-back verification
  delete <domain> [key]          Delete a key (or whole domain with --force)
  search <pattern>               Search keys/values across domains (glob/regex)
  export <domain...>             Export canonical, diffable JSON manifest (stdout or -o)
  diff <manifest|-> [other]      Diff manifest against live system (or two manifests)
  audit <manifest|->             Audit live system against manifest (alias: check; exit 1 on drift)
  apply <manifest|->             Apply JSON manifest with auto-snapshot & read-back (alias: sync)
  snapshot [list|save|show|diff|rollback|delete]
                                 Manage persistent preference snapshots in XDG state
  rollback [id|latest]           Restore a saved snapshot (shorthand for `snapshot rollback`)
  watch [domains...]             Stream live key-level preference changes (alias: tail; NDJSON)
  logs                           Query or stream (`-f`) cfprefsd / CFPreferences Unified Logs
  alias [list|set|remove]        Inspect or manage domain shorthand aliases
  reload <domain...>             Safely restart associated GUI services (Dock, Finder, etc.)
  version                        Show tool and suite version provenance
  help [command]                 Show global or per-command help

Global Options:
  -c, --current-host             Target ByHost preferences (kCFPreferencesCurrentHost)
  -n, --dry-run                  Preview mutations without modifying disk/cfprefsd
  -t, --timeout <sec>            Read-back verification timeout (default: 2.0)
  --force                        Required for destructive actions (delete whole domain, --strict)
  -j, --json                     Machine-readable JSON on stdout (NDJSON for watch / logs -f)
  -q, --quiet                    Terse/raw output for shell scripting
  -v, --verbose                  Emit API timings and diagnostics to stderr
  -V, --version                  Show version provenance
  -h, --help                     Show help

Domain Shortcuts (built-in aliases, plus ~/.config/macos-gui/defaults_aliases.json):
  global (-g) -> NSGlobalDomain      dock -> com.apple.dock         finder -> com.apple.finder
  spaces -> com.apple.spaces         wm -> com.apple.WindowManager  trackpad -> AppleMultitouchTrackpad
  screencapture -> com.apple.screencapture   /path/to/file.plist -> direct plist file

Exit Codes:
  0  Success / compliant
  1  Failed / key missing / audit drift detected
  2  Usage error (missing args, invalid flag, bad regex/JSON/type)
  3  Refused (safety guard tripped without --force)
  4  Unconfirmed (state did not read back within --timeout)
  128+N  Terminated by signal N

Examples:
  \(TOOL_NAME) get dock autohide -j
  \(TOOL_NAME) set dock autohide true --restart
  \(TOOL_NAME) toggle finder AppleShowAllFiles --restart
  \(TOOL_NAME) export dock finder global --key autohide -o macos-defaults.json
  \(TOOL_NAME) audit macos-defaults.json -j
  \(TOOL_NAME) apply macos-defaults.json --dry-run
  \(TOOL_NAME) rollback latest --restart
  \(TOOL_NAME) watch dock --once -j
  \(TOOL_NAME) logs --last 15m --domain dock
""")
}

func printSubcommandHelp(_ sub: String) {
    switch sub {
    case "domains", "list":
        print("""
Usage: \(TOOL_NAME) domains [pattern] [--apple|--third-party] [--with-counts] [--regex] [-c] [-j|-q]

List macOS preference domains known to cfprefsd and ~/Library/Preferences.
Pattern accepts globs (`com.apple.*`), regex (`re:...`, `/.../`, `--regex`), or substring.
""")
    case "tree":
        print("""
Usage: \(TOOL_NAME) tree [domain-or-pattern...] [options]

Render a bounded, pager-friendly visual or JSON tree of domains, keys, and nested
dicts/arrays. Defaults to --group vendor -L 2 when browsing all domains, or
--group none -L 3 when targeting explicit domain(s).

Options:
  -L, --depth <n>         Max tree depth (0 = unlimited; default: 2 all / 3 explicit)
  -n, --limit <n>         Max children per node (default: 25, 0 = unlimited)
  --max-nodes <n>         Total node budget cap (default: 500, 0 = unlimited)
  --group <vendor|none>   Group domains by reverse-DNS vendor or keep flat
  -k, --key <pattern>     Filter keys inside domains (glob/regex/substring)
  --keys-only             Structural outline without leaf values (alias: --no-values)
  --diff <manifest|->     Overlay manifest drift (✓ match, ~ drift, + missing, - delete)
  --apple|--third-party   Filter Apple or third-party domains
  --ascii                 Use plain ASCII connectors instead of UTF-8 box drawing
  --regex                 Treat domain/key patterns as regular expressions
  -c, --current-host      Inspect ByHost preferences
  -q, --quiet             Flat path lines (domain/key=value) for grep/fzf/awk
""")
    case "get", "read":
        print("""
Usage: \(TOOL_NAME) get <domain> [key] [options]

Options:
  -p, --path <a.b.0.c>   Read nested dict key or array index inside <key>
  --default <value>      Return fallback value instead of exit 1 when key is unset
  -T, --type <type>      Explicit type for --default value
  --types                Print only the plist type of <key>
  --effective            Use CFPreferencesCopyAppValue (merged search list incl. Global/Managed)
  --keys                 When omitting [key], list key names only
  --match <pattern>      When omitting [key], filter keys by glob/regex/substring
  --raw                  Print bare raw value (same as -q for single key)
  --regex                Treat --match pattern as regular expression
  -c, --current-host     Read ByHost preferences
""")
    case "set", "write":
        print("""
Usage: \(TOOL_NAME) set <domain> <key> <value> [options]

Writes <value> with type preservation (existing key types are kept unless --type is given)
and read-back verification. Exits 4 if the value does not read back within --timeout.

Options:
  -T, --type <type>      bool|int|float|string|date|data|array|dict|json
  -p, --path <a.b.c>     Set nested dict key or array index inside <key>
  --stdin                Read value from stdin
  --restart              Restart associated GUI service (e.g. Dock, Finder) if changed
  -n, --dry-run          Preview without writing
  -t, --timeout <sec>    Read-back timeout (default 2.0)
  -c, --current-host     Write to ByHost preferences
""")
    case "toggle":
        print("""
Usage: \(TOOL_NAME) toggle <domain> <key> [-p <path>] [--strict] [--restart] [-n] [-c] [-j]

Flip a boolean preference key with read-back verification.
Unset keys toggle from false -> true unless --strict is given.
""")
    case "delete", "rm", "unset":
        print("""
Usage: \(TOOL_NAME) delete <domain> [key] [-p <path>] [--force] [--restart] [-n] [-c] [-j]

Delete a single key (or nested --path) with read-back verification.
Omitting [key] deletes the entire domain and requires --force (exits 3 otherwise).
""")
    case "search", "find":
        print("""
Usage: \(TOOL_NAME) search <pattern> [-d <domain-pat>] [--keys-only|--values-only] [--regex] [-n <limit>] [-c] [-j|-q]

Search keys and/or values across preference domains (supports globs and regex).
Pass --limit 0 (or -n 0) for unlimited results (default: 100).
""")
    case "export", "dump":
        print("""
Usage: \(TOOL_NAME) export <domain...> [options]

Export one or more domains to canonical, diffable JSON (stdout by default).

Options:
  -o, --output <file>        Write JSON manifest atomically to file
  -k, --key <name>           Export only specified key(s) (repeatable)
  --keys-from <manifest|->   Re-export exact keys tracked by an existing manifest
  --exclude <pattern>        Exclude keys matching glob/regex/substring (repeatable)
  --name <label>             Attach descriptive label to manifest
  --regex                    Treat domain/exclude patterns as regular expressions
""")
    case "diff", "audit", "check":
        print("""
Usage: \(TOOL_NAME) \(sub) <manifest|-> [other-manifest] [options]

Compare a desired JSON manifest (file or `-` stdin) against live macOS defaults,
or compare two manifest files directly.
`audit` and `check` automatically exit 1 if any drift, missing key, or pending delete exists.

Options:
  -d, --domain <pattern>  Scope diff/audit to matching domain(s)
  --strict                Report extra keys present on live system not in manifest
  --exit-code             Exit 1 when differences exist (default for audit/check)
  --changed-only          In -j JSON, omit matching keys from items[]
  --regex                 Treat --domain pattern as regular expression
""")
    case "apply", "sync", "import":
        print("""
Usage: \(TOOL_NAME) apply <manifest|-> [options]

Declaratively apply a JSON manifest (file or `-` stdin) via read-back transactions.
Automatically saves a pre-apply snapshot (unless --no-snapshot or --dry-run) so you can
revert cleanly via `defaults-tool rollback latest`.

Options:
  -d, --domain <pattern>  Apply only matching domain(s) from manifest
  --restart               Restart affected GUI services (Dock, Finder, etc.) if changed
  --no-snapshot           Skip automatic pre-apply snapshot
  --strict --force        Also delete keys in managed domains not listed in manifest
  -n, --dry-run           Preview planned changes without writing
  -t, --timeout <sec>     Per-key read-back timeout (default 2.0)
""")
    case "snapshot":
        print("""
Usage: \(TOOL_NAME) snapshot <list|save|show|diff|rollback|delete> [args...]

Subcommands:
  list                          List saved snapshots in XDG state
  save <domain...> [--name X]   Save live state of domains as a snapshot
  show [id|latest]              Print snapshot JSON
  diff [id|latest]              Diff snapshot against live system
  rollback [id|latest]          Restore snapshot via read-back transactions
  delete <id|all> [--force]     Remove snapshot (`all` requires --force)
""")
    case "rollback", "restore":
        print("""
Usage: \(TOOL_NAME) rollback [id|latest] [--domain <pat>] [--restart] [-n] [-j]

Shorthand for `defaults-tool snapshot rollback [id|latest]`.
Restores prior values and removes keys that were newly created since the snapshot.
""")
    case "watch", "tail":
        print("""
Usage: \(TOOL_NAME) watch [domains...] [options]

Stream live key-level preference changes (added/changed/deleted) with line-buffered
output (NDJSON with -j). Omit [domains...] to monitor all ~/Library/Preferences changes.

Options:
  --initial               Emit initial startup snapshot event
  --once                  Exit 0 immediately after the first change batch
  -k, --key <pattern>     Only emit changes whose key matches pattern
  --interval <sec>        Poll interval fallback in seconds (default 0.5, min 0.05)
  --regex                 Treat --key pattern as regular expression
  -c, --current-host      Monitor ByHost preferences
""")
    case "logs":
        print("""
Usage: \(TOOL_NAME) logs [options]

Query or stream macOS Unified Logs for cfprefsd / CFPreferences / defaults.

Options:
  --last <window>         Time window: <n>[m|h|d] or 'boot' (default: 30m)
  -f, --follow            Stream live log entries until Ctrl-C (NDJSON with -j)
  -d, --domain <domain>   Filter messages mentioning a domain (resolves aliases)
  --grep <text>           Case-insensitive message substring filter
  -n, --limit <n>         Newest N entries, default 200, 0 = all (not with -f)
""")
    case "alias":
        print("""
Usage: \(TOOL_NAME) alias [list|set <name> <domain>|remove <name>] [-j]

Inspect or manage user-defined domain shorthand aliases stored in:
  ~/.config/macos-gui/defaults_aliases.json
""")
    case "reload", "restart":
        print("""
Usage: \(TOOL_NAME) reload <domain...> [-n] [-j]

Safely restart GUI processes associated with preference domains (e.g. dock -> Dock,
finder -> Finder, screencapture -> SystemUIServer, controlcenter -> ControlCenter).
""")
    default:
        printGlobalHelp()
    }
}

// MARK: - Main Entrypoint

setvbuf(stdout, nil, _IOLBF, 0)

let rawArgv = Array(CommandLine.arguments.dropFirst())

// Pre-scan for -j/--json so early usage errors emit structured JSON
for arg in rawArgv {
    if arg == "--" { break }
    if arg == "-j" || arg == "--json" { jsonMode = true }
    else if arg.hasPrefix("-") && !arg.hasPrefix("--") && Double(arg) == nil && arg.dropFirst().contains("j") {
        jsonMode = true
    }
}

if rawArgv.isEmpty {
    fail("missing command", code: ExitCode.usage)
}

// Handle top-level flags before subcommand
var idx = 0
var topHelp = false
var topVersion = false
while idx < rawArgv.count && rawArgv[idx].hasPrefix("-") && rawArgv[idx] != "-g" {
    let a = rawArgv[idx]
    if a == "-h" || a == "--help" { topHelp = true; idx += 1; continue }
    if a == "-V" || a == "--version" { topVersion = true; idx += 1; continue }
    if a == "-j" || a == "--json" { jsonMode = true; idx += 1; continue }
    if a == "-v" || a == "--verbose" { verboseMode = true; idx += 1; continue }
    if a == "-q" || a == "--quiet" { quietMode = true; idx += 1; continue }
    if a == "-n" || a == "--dry-run" { dryRunMode = true; idx += 1; continue }
    if a == "-c" || a == "--current-host" { currentHostMode = true; idx += 1; continue }
    if a == "--force" { forceMode = true; idx += 1; continue }
    if a.hasPrefix("-") && !a.hasPrefix("--") && a.count > 2 {
        var validCluster = true
        for ch in a.dropFirst() {
            switch ch {
            case "h": topHelp = true
            case "V": topVersion = true
            case "j": jsonMode = true
            case "v": verboseMode = true
            case "q": quietMode = true
            case "n": dryRunMode = true
            case "c": currentHostMode = true
            default: validCluster = false
            }
        }
        if validCluster { idx += 1; continue }
    }
    fail("unknown option '\(a)'", code: ExitCode.usage)
}

if topVersion {
    printVersion()
    exit(ExitCode.ok)
}
if topHelp {
    if idx < rawArgv.count {
        printSubcommandHelp(rawArgv[idx])
    } else {
        printGlobalHelp()
    }
    exit(ExitCode.ok)
}

guard idx < rawArgv.count else {
    fail("missing command", code: ExitCode.usage)
}

let subcmd = rawArgv[idx]
let subArgs = Array(rawArgv.dropFirst(idx + 1))
helpTopic = subcmd

switch subcmd {
case "help":
    if let topic = subArgs.first, !topic.hasPrefix("-") {
        printSubcommandHelp(topic)
    } else {
        printGlobalHelp()
    }
case "version":
    _ = parseSubArgs(subArgs)
    printVersion()
case "domains", "list":
    cmdDomains(subArgs)
case "tree":
    cmdTree(subArgs)
case "get", "read":
    cmdGet(subArgs)
case "set", "write":
    cmdSet(subArgs)
case "toggle":
    cmdToggle(subArgs)
case "delete", "rm", "unset":
    cmdDelete(subArgs)
case "search", "find":
    cmdSearch(subArgs)
case "export", "dump":
    cmdExport(subArgs)
case "diff":
    cmdDiff(subArgs, forceExitCode: false)
case "audit", "check":
    cmdDiff(subArgs, forceExitCode: true)
case "apply", "sync", "import":
    cmdApply(subArgs)
case "snapshot", "snapshots":
    cmdSnapshot(subArgs)
case "rollback", "restore":
    cmdRollback(subArgs)
case "watch", "tail":
    cmdWatch(subArgs)
case "logs":
    cmdLogs(subArgs)
case "alias", "aliases":
    cmdAlias(subArgs)
case "reload", "restart":
    cmdReload(subArgs)
default:
    helpTopic = ""
    fail("unknown command '\(subcmd)'", code: ExitCode.usage)
}
