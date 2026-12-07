// spotify-tool - native macOS Spotify playback controller over local Apple Events.
//
// Strictly honors the macos-gui Local-IPC Boundary: zero OAuth tokens, zero cloud API calls,
// zero external network requests. Talks directly to local Spotify.app via single-round-trip
// NSAppleScript queries and zero-CPU DistributedNotificationCenter push events.
//
// Commands: status, track, play, pause, toggle, state, next, prev, seek, volume,
//           shuffle, repeat, watch, wait, alias, history, launch, quit, help, version.

import Foundation
import AppKit
import MachO

let TOOL_NAME = "spotify-tool"
let TOOL_VERSION = "0.1.0"
let SUITE_NAME = "macos-gui"
let SPOTIFY_BUNDLE_ID = "com.spotify.client"
let SPOTIFY_NOTIFICATION = Notification.Name("com.spotify.client.PlaybackStateChanged")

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
                suiteVersion: obj["suite_version"] as? String ?? "0.3.0-dev",
                commit: obj["commit"] as? String ?? "dev",
                dirty: obj["dirty"] as? Bool ?? false,
                builtAt: obj["built_at"] as? String ?? "unknown"
            )
        }
    }
    return BuildMeta(suiteVersion: "0.3.0-dev", commit: "dev", dirty: false, builtAt: "unknown")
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

// MARK: - Global State & Ordered JSON

var jsonMode = false
var verboseMode = false
var quietMode = false
var helpTopic = ""

let procEnv = ProcessInfo.processInfo.environment
let colorOK = isatty(STDOUT_FILENO) == 1 && procEnv["NO_COLOR"] == nil && procEnv["TERM"] != "dumb"

enum JSON {
    case str(String), int(Int), num(Double), bool(Bool), null, arr([JSON]), obj([(String, JSON)])

    var text: String {
        switch self {
        case .str(let s): return JSON.quote(s)
        case .int(let i): return String(i)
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

func elapsedMs(since t0: UInt64) -> Int {
    Int((DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000)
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

// MARK: - XDG Paths (Aliases, State, History)

func configDir() -> URL {
    if let xdg = procEnv["XDG_CONFIG_HOME"], !xdg.isEmpty {
        return URL(fileURLWithPath: xdg).appendingPathComponent("macos-gui")
    }
    return FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".config/macos-gui")
}

func stateDir() -> URL {
    if let xdg = procEnv["XDG_STATE_HOME"], !xdg.isEmpty {
        return URL(fileURLWithPath: xdg).appendingPathComponent("macos-gui")
    }
    return FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".local/state/macos-gui")
}

func aliasesFileURL() -> URL { configDir().appendingPathComponent("spotify_aliases.json") }
func stateFileURL() -> URL { stateDir().appendingPathComponent("spotify_state.json") }
func historyFileURL() -> URL { stateDir().appendingPathComponent("spotify_history.ndjson") }

// MARK: - Persistent Aliases, Mute State & History

func loadAliases() -> [String: String] {
    guard let data = try? Data(contentsOf: aliasesFileURL()),
          let obj = try? JSONSerialization.jsonObject(with: data) as? [String: String] else {
        return [:]
    }
    return obj
}

func saveAliases(_ map: [String: String]) {
    let url = aliasesFileURL()
    do {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let data = try JSONSerialization.data(withJSONObject: map, options: [.prettyPrinted, .sortedKeys])
        try data.write(to: url, options: .atomic)
    } catch {
        fail("could not save aliases to \(url.path): \(error.localizedDescription)", code: ExitCode.failed)
    }
}

struct SavedState {
    var mutedPreviousVolume: Int?
    var lastURI: String?
}

func loadState() -> SavedState {
    guard let data = try? Data(contentsOf: stateFileURL()),
          let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else {
        return SavedState(mutedPreviousVolume: nil, lastURI: nil)
    }
    return SavedState(
        mutedPreviousVolume: (obj["muted_previous_volume"] as? NSNumber)?.intValue,
        lastURI: obj["last_uri"] as? String
    )
}

func saveState(_ st: SavedState) {
    let url = stateFileURL()
    var dict: [String: Any] = ["updated_at": nowISO8601()]
    if let mv = st.mutedPreviousVolume { dict["muted_previous_volume"] = mv }
    if let lu = st.lastURI { dict["last_uri"] = lu }
    do {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let data = try JSONSerialization.data(withJSONObject: dict, options: [.prettyPrinted, .sortedKeys])
        try data.write(to: url, options: .atomic)
    } catch {
        vlog("could not persist state to \(url.path): \(error.localizedDescription)")
    }
}

struct HistoryEntry {
    let at: String
    let uri: String
    let url: String?
    let name: String
    let artist: String
    let album: String
    let durationMs: Int

    var json: JSON {
        .obj([
            ("at", .str(at)),
            ("uri", .str(uri)),
            ("url", url.map { .str($0) } ?? .null),
            ("name", .str(name)),
            ("artist", .str(artist)),
            ("album", .str(album)),
            ("duration_ms", .int(durationMs))
        ])
    }
}

let HISTORY_CAP = 500

func appendHistory(_ track: TrackInfo) {
    guard !track.uri.isEmpty else { return }
    let url = historyFileURL()
    var lines: [String] = []
    if let existing = try? String(contentsOf: url, encoding: .utf8) {
        lines = existing.split(separator: "\n", omittingEmptySubsequences: true).map(String.init)
    }
    // Deduplicate immediate consecutive repeats of the exact same URI
    if let lastLine = lines.last,
       let data = lastLine.data(using: .utf8),
       let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
       (obj["uri"] as? String) == track.uri {
        return
    }
    let entry = HistoryEntry(
        at: nowISO8601(),
        uri: track.uri,
        url: track.httpsURL,
        name: track.name,
        artist: track.artist,
        album: track.album,
        durationMs: track.durationMs
    )
    lines.append(entry.json.text)
    if lines.count > HISTORY_CAP {
        lines = Array(lines.suffix(HISTORY_CAP))
    }
    do {
        try FileManager.default.createDirectory(at: url.deletingLastPathComponent(), withIntermediateDirectories: true)
        let body = lines.joined(separator: "\n") + "\n"
        try body.write(to: url, atomically: true, encoding: .utf8)
    } catch {
        vlog("could not write history to \(url.path): \(error.localizedDescription)")
    }
}

func loadHistory(limit: Int) -> [HistoryEntry] {
    let url = historyFileURL()
    guard let content = try? String(contentsOf: url, encoding: .utf8) else { return [] }
    let lines = content.split(separator: "\n", omittingEmptySubsequences: true)
    let slice = limit > 0 ? lines.suffix(limit) : lines[...]
    var entries: [HistoryEntry] = []
    for raw in slice {
        guard let data = String(raw).data(using: .utf8),
              let obj = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { continue }
        entries.append(HistoryEntry(
            at: obj["at"] as? String ?? "",
            uri: obj["uri"] as? String ?? "",
            url: obj["url"] as? String,
            name: obj["name"] as? String ?? "",
            artist: obj["artist"] as? String ?? "",
            album: obj["album"] as? String ?? "",
            durationMs: (obj["duration_ms"] as? NSNumber)?.intValue ?? 0
        ))
    }
    return entries
}

// MARK: - URI <-> URL Normalization & Formatting Helpers

let validSpotifyTypes: Set<String> = ["track", "album", "playlist", "artist", "episode", "show", "user", "collection"]

struct SpotifyTarget {
    let uri: String
    let kind: String
    let itemID: String
    let canonicalURL: String?
    let originalURL: String?
    let query: String?
    let queryParams: [String: String]

    var shareURL: String? { originalURL ?? canonicalURL }

    var queryParamsJSON: JSON {
        let pairs: [(String, JSON)] = queryParams.keys.sorted().map { ($0, .str(queryParams[$0] ?? "")) }
        return .obj(pairs)
    }
}

func isBareSpotifyID(_ s: String) -> Bool {
    guard s.count == 22 else { return false }
    return s.unicodeScalars.allSatisfy {
        ($0.value >= 48 && $0.value <= 57) ||
        ($0.value >= 65 && $0.value <= 90) ||
        ($0.value >= 97 && $0.value <= 122)
    }
}

func parseQueryString(_ q: String?) -> [String: String] {
    guard let q = q, !q.isEmpty else { return [:] }
    var comps = URLComponents()
    comps.percentEncodedQuery = q
    var out: [String: String] = [:]
    for item in comps.queryItems ?? [] {
        out[item.name] = item.value ?? ""
    }
    return out
}

func parseSpotifyTarget(_ raw: String, aliases: [String: String]? = nil, defaultBareKind: String? = nil) -> SpotifyTarget? {
    let trimmed = raw.trimmingCharacters(in: .whitespacesAndNewlines)
    guard !trimmed.isEmpty else { return nil }

    // 1. Alias lookup first (aliases may store a canonical spotify: URI or a full URL preserving query params like ?s= / ?pt=)
    let map = aliases ?? loadAliases()
    if let mapped = map[trimmed] ?? map[trimmed.lowercased()] {
        return parseSpotifyTarget(mapped, aliases: [:], defaultBareKind: defaultBareKind)
    }

    // 2. spotify:<type>:<id>[?query][#frag]
    if trimmed.lowercased().hasPrefix("spotify:") {
        var core = trimmed
        var rawQuery: String? = nil
        if let hashIdx = core.firstIndex(of: "#") { core = String(core[..<hashIdx]) }
        if let qIdx = core.firstIndex(of: "?") {
            rawQuery = String(core[core.index(after: qIdx)...])
            core = String(core[..<qIdx])
        }
        let parts = core.split(separator: ":").map(String.init)
        guard parts.count >= 3 else { return nil }
        if parts.count >= 5 && parts[1].lowercased() == "user" && parts[3].lowercased() == "playlist" {
            let pid = parts[4]
            let uri = "spotify:playlist:\(pid)"
            let canon = spotifyURItoHTTPS(uri)
            let orig = (rawQuery != nil && !rawQuery!.isEmpty && canon != nil) ? "\(canon!)?\(rawQuery!)" : nil
            return SpotifyTarget(uri: uri, kind: "playlist", itemID: pid, canonicalURL: canon,
                                 originalURL: orig, query: rawQuery, queryParams: parseQueryString(rawQuery))
        }
        let kind = parts[1].lowercased()
        let ident = parts[2]
        guard (validSpotifyTypes.contains(kind) || kind == "local"), !ident.isEmpty else { return nil }
        let uri = kind == "local" ? core : "spotify:\(kind):\(ident)"
        let canon = spotifyURItoHTTPS(uri)
        let orig = (rawQuery != nil && !rawQuery!.isEmpty && canon != nil) ? "\(canon!)?\(rawQuery!)" : nil
        return SpotifyTarget(uri: uri, kind: kind, itemID: ident, canonicalURL: canon,
                             originalURL: orig, query: rawQuery, queryParams: parseQueryString(rawQuery))
    }

    // 3. Shorthand <type>:<id>[?query] (e.g. track:7IjF..., playlist:3pCz..., album:...)
    if let colon = trimmed.firstIndex(of: ":"), !trimmed.contains("://") {
        let prefix = String(trimmed[..<colon]).lowercased()
        if validSpotifyTypes.contains(prefix) {
            return parseSpotifyTarget("spotify:\(trimmed)", aliases: [:], defaultBareKind: defaultBareKind)
        }
    }

    // 4. open.spotify.com or play.spotify.com URL (with or without https:// scheme, handles /intl-xx/, /embed/, /user/<u>/playlist/<p>, ?si=/?s=/?pt=, #frag)
    var candidateURL = trimmed
    let lowerTrimmed = trimmed.lowercased()
    if lowerTrimmed.hasPrefix("open.spotify.com/") || lowerTrimmed.hasPrefix("play.spotify.com/") {
        candidateURL = "https://\(trimmed)"
    }
    if let urlComps = URLComponents(string: candidateURL),
       let host = urlComps.host?.lowercased(),
       (host == "open.spotify.com" || host == "play.spotify.com" || host.hasSuffix(".spotify.com")) {
        var comps = urlComps.path.split(separator: "/").map(String.init).filter { !$0.isEmpty }
        if let first = comps.first, first.lowercased().hasPrefix("intl-") {
            comps.removeFirst()
        }
        if let first = comps.first, first.lowercased() == "embed" {
            comps.removeFirst()
        }
        let rawQuery = urlComps.percentEncodedQuery
        let qParams = parseQueryString(rawQuery)
        var kind: String? = nil
        var ident: String? = nil
        if comps.count >= 4 && comps[0].lowercased() == "user" && comps[2].lowercased() == "playlist" {
            kind = "playlist"
            ident = comps[3]
        } else if comps.count >= 2 {
            let k = comps[0].lowercased()
            if validSpotifyTypes.contains(k) && !comps[1].isEmpty {
                kind = k
                ident = comps[1]
            }
        }
        if let k = kind, let id = ident {
            let uri = "spotify:\(k):\(id)"
            let canon = spotifyURItoHTTPS(uri)
            let hasQuery = (rawQuery != nil && !rawQuery!.isEmpty)
            let orig = hasQuery ? candidateURL : nil
            return SpotifyTarget(uri: uri, kind: k, itemID: id, canonicalURL: canon,
                                 originalURL: orig, query: hasQuery ? rawQuery : nil, queryParams: qParams)
        }
    }

    // 5. Bare 22-char base62 Spotify ID when a default kind is known (e.g. left side of "<track-id> in <context>")
    if let bareKind = defaultBareKind, validSpotifyTypes.contains(bareKind), isBareSpotifyID(trimmed) {
        let uri = "spotify:\(bareKind):\(trimmed)"
        return SpotifyTarget(uri: uri, kind: bareKind, itemID: trimmed, canonicalURL: spotifyURItoHTTPS(uri),
                             originalURL: nil, query: nil, queryParams: [:])
    }

    return nil
}

func normalizeSpotifyURI(_ raw: String, aliases: [String: String]? = nil, defaultBareKind: String? = nil) -> String? {
    parseSpotifyTarget(raw, aliases: aliases, defaultBareKind: defaultBareKind)?.uri
}

func parseTrackIndexSpec(_ raw: String) -> Int? {
    var s = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    if s.hasPrefix("track ") {
        s = String(s.dropFirst(6)).trimmingCharacters(in: .whitespaces)
    }
    if s.hasPrefix("#") {
        s = String(s.dropFirst())
    }
    guard let n = Int(s), n >= 1 else { return nil }
    return n
}

func upgradeSpotifyArtworkURL(_ raw: String?) -> String? {
    guard let raw = raw, !raw.isEmpty else { return nil }
    // Spotify CDN size prefixes on i.scdn.co/image/:
    //   ab67616d00004851 = 64x64, ab67616d00001e02 = 300x300, ab67616d0000b273 = 640x640 (full cover)
    if raw.contains("scdn.co/image/") {
        if raw.contains("ab67616d00004851") {
            return raw.replacingOccurrences(of: "ab67616d00004851", with: "ab67616d0000b273")
        }
        if raw.contains("ab67616d00001e02") {
            return raw.replacingOccurrences(of: "ab67616d00001e02", with: "ab67616d0000b273")
        }
    }
    return raw
}

func spotifyURItoHTTPS(_ uri: String) -> String? {
    let parts = uri.split(separator: ":").map(String.init)
    guard parts.count >= 3, parts[0].lowercased() == "spotify" else { return nil }
    // Handle spotify:user:<u_id>:playlist:<p_id>
    if parts.count >= 5 && parts[1].lowercased() == "user" && parts[3].lowercased() == "playlist" {
        return "https://open.spotify.com/playlist/\(parts[4])"
    }
    let kind = parts[1].lowercased()
    guard ["track", "album", "playlist", "artist", "episode", "show"].contains(kind) else { return nil }
    return "https://open.spotify.com/\(kind)/\(parts[2])"
}

func formatDuration(_ seconds: Double) -> String {
    guard seconds.isFinite && seconds >= 0 else { return "0:00" }
    let total = Int(seconds.rounded(.down))
    let h = total / 3600
    let m = (total % 3600) / 60
    let s = total % 60
    if h > 0 {
        return String(format: "%d:%02d:%02d", h, m, s)
    }
    return String(format: "%d:%02d", m, s)
}

func progressBar(position: Double, duration: Double, width: Int = 24) -> String {
    guard duration > 0 else { return "[" + String(repeating: "-", count: width) + "]" }
    let ratio = min(1.0, max(0.0, position / duration))
    let filled = Int((ratio * Double(width)).rounded())
    let empty = max(0, width - filled)
    return "[" + String(repeating: "=", count: filled) + (empty > 0 ? ">" + String(repeating: "-", count: max(0, empty - 1)) : "") + "]"
}

func parseSeekTarget(_ raw: String, currentPosition: Double, durationSeconds: Double) -> Double? {
    let s = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    guard !s.isEmpty else { return nil }
    if s == "start" || s == "begin" || s == "beginning" { return 0.0 }
    if s == "half" || s == "middle" { return durationSeconds > 0 ? durationSeconds * 0.5 : 0.0 }

    let isRelative = s.hasPrefix("+") || s.hasPrefix("-")
    let sign: Double = s.hasPrefix("-") ? -1.0 : 1.0
    var body = isRelative ? String(s.dropFirst()) : s

    // Percentage (absolute or relative)
    if body.hasSuffix("%") {
        guard durationSeconds > 0 else { return nil }
        guard let pct = Double(body.dropLast()), pct.isFinite else { return nil }
        let deltaOrAbs = durationSeconds * (pct / 100.0)
        let target = isRelative ? (currentPosition + sign * deltaOrAbs) : deltaOrAbs
        return min(max(0.0, target), max(0.0, durationSeconds - 0.5))
    }

    // Strip optional trailing 's'
    if body.hasSuffix("s") && !body.hasSuffix("ms") {
        body = String(body.dropLast())
    }

    // hh:mm:ss or mm:ss
    var value: Double?
    if body.contains(":") {
        let parts = body.split(separator: ":").compactMap { Double($0) }
        if parts.count == 2 {
            value = parts[0] * 60.0 + parts[1]
        } else if parts.count == 3 {
            value = parts[0] * 3600.0 + parts[1] * 60.0 + parts[2]
        }
    } else if body.hasSuffix("m"), let m = Double(body.dropLast()) {
        value = m * 60.0
    } else if let secs = Double(body), secs.isFinite {
        value = secs
    }

    guard let v = value, v >= 0 else { return nil }
    let target = isRelative ? (currentPosition + sign * v) : v
    if durationSeconds > 0 {
        return min(max(0.0, target), max(0.0, durationSeconds - 0.5))
    }
    return max(0.0, target)
}

func parseDurationArg(_ raw: String) -> Double? {
    let s = raw.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    if s.hasSuffix("ms"), let v = Double(s.dropLast(2)), v >= 0 { return v / 1000.0 }
    if s.hasSuffix("s"), let v = Double(s.dropLast(1)), v >= 0 { return v }
    if s.hasSuffix("m"), let v = Double(s.dropLast(1)), v >= 0 { return v * 60.0 }
    if let v = Double(s), v >= 0 { return v }
    return nil
}

// MARK: - Data Models

struct PlayerInfo {
    let appName: String
    let version: String
    let frontmost: Bool
    let state: String             // "playing", "paused", "stopped"
    let positionS: Double
    let volume: Int
    let shuffling: Bool
    let shufflingEnabled: Bool
    let repeating: Bool
    let repeatingEnabled: Bool
    let durationS: Double

    var positionFmt: String { formatDuration(positionS) }
    var progressPct: Double {
        guard durationS > 0 else { return 0.0 }
        return min(100.0, max(0.0, (positionS / durationS) * 100.0))
    }

    var json: JSON {
        .obj([
            ("app_name", .str(appName)),
            ("version", .str(version)),
            ("frontmost", .bool(frontmost)),
            ("state", .str(state)),
            ("position_s", .num((positionS * 100.0).rounded() / 100.0)),
            ("position_fmt", .str(positionFmt)),
            ("progress_pct", .num((progressPct * 10.0).rounded() / 10.0)),
            ("volume", .int(volume)),
            ("shuffling", .bool(shuffling)),
            ("shuffling_enabled", .bool(shufflingEnabled)),
            ("repeating", .bool(repeating)),
            ("repeating_enabled", .bool(repeatingEnabled))
        ])
    }
}

struct TrackInfo {
    let id: String
    let spotifyURL: String
    let name: String
    let artist: String
    let album: String
    let albumArtist: String
    let durationMs: Int
    let trackNumber: Int
    let discNumber: Int
    let playedCount: Int
    let starred: Bool?
    let popularity: Int?
    let artworkURL: String?

    var uri: String { !id.isEmpty ? id : spotifyURL }
    var httpsURL: String? { spotifyURItoHTTPS(uri) }
    var artworkURLHD: String? { upgradeSpotifyArtworkURL(artworkURL) }
    var durationS: Double { Double(durationMs) / 1000.0 }
    var durationFmt: String { formatDuration(durationS) }

    var json: JSON {
        .obj([
            ("id", .str(id)),
            ("uri", .str(uri)),
            ("spotify_url", .str(spotifyURL)),
            ("url", httpsURL.map { .str($0) } ?? .null),
            ("name", .str(name)),
            ("artist", .str(artist)),
            ("album", .str(album)),
            ("album_artist", .str(albumArtist)),
            ("duration_ms", .int(durationMs)),
            ("duration_s", .num((durationS * 1000.0).rounded() / 1000.0)),
            ("duration_fmt", .str(durationFmt)),
            ("track_number", .int(trackNumber)),
            ("disc_number", .int(discNumber)),
            ("played_count", .int(playedCount)),
            ("starred", starred.map { .bool($0) } ?? .null),
            ("popularity", popularity.map { .int($0) } ?? .null),
            ("artwork_url", artworkURL.map { .str($0) } ?? .null),
            ("artwork_url_hd", artworkURLHD.map { .str($0) } ?? .null)
        ])
    }
}

struct SpotifySnapshot {
    let running: Bool
    let player: PlayerInfo?
    let track: TrackInfo?
}

// MARK: - Local Spotify AppleScript Bridge (Single-Call Batched)

func isSpotifyInstalled() -> Bool {
    NSWorkspace.shared.urlForApplication(withBundleIdentifier: SPOTIFY_BUNDLE_ID) != nil
        || FileManager.default.fileExists(atPath: "/Applications/Spotify.app")
}

func runningSpotifyApp() -> NSRunningApplication? {
    NSRunningApplication.runningApplications(withBundleIdentifier: SPOTIFY_BUNDLE_ID).first
}

func isSpotifyRunning() -> Bool {
    runningSpotifyApp() != nil
}

func escapeAppleScriptString(_ s: String) -> String {
    s.replacingOccurrences(of: "\\", with: "\\\\")
     .replacingOccurrences(of: "\"", with: "\\\"")
}

func runAppleScript(_ source: String) -> (descriptor: NSAppleEventDescriptor?, errorCode: Int?, errorMessage: String?) {
    let t0 = DispatchTime.now().uptimeNanoseconds
    guard let script = NSAppleScript(source: source) else {
        return (nil, -1, "failed to initialize NSAppleScript")
    }
    var errDict: NSDictionary?
    let res = script.executeAndReturnError(&errDict)
    let ms = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000.0
    if let err = errDict {
        let code = (err[NSAppleScript.errorNumber] as? NSNumber)?.intValue
        let msg = (err[NSAppleScript.errorMessage] as? String) ?? "\(err)"
        vlog(String(format: "AppleScript error (%d) in %.1f ms: %@", code ?? -1, ms, msg))
        return (nil, code, msg)
    }
    vlog(String(format: "AppleScript ok in %.1f ms", ms))
    return (res, nil, nil)
}

func isMissingValue(_ desc: NSAppleEventDescriptor?) -> Bool {
    guard let d = desc else { return true }
    // 'msng' == 0x6d736e67 (cMissingValue)
    if d.descriptorType == typeType && d.typeCodeValue == 0x6d736e67 { return true }
    if d.descriptorType == typeNull { return true }
    return false
}

func descString(_ desc: NSAppleEventDescriptor?) -> String {
    guard let d = desc, !isMissingValue(d) else { return "" }
    return d.stringValue ?? ""
}

func descOptString(_ desc: NSAppleEventDescriptor?) -> String? {
    let s = descString(desc)
    return s.isEmpty ? nil : s
}

func descBool(_ desc: NSAppleEventDescriptor?) -> Bool {
    guard let d = desc, !isMissingValue(d) else { return false }
    return d.booleanValue
}

func descOptBool(_ desc: NSAppleEventDescriptor?) -> Bool? {
    guard let d = desc, !isMissingValue(d) else { return nil }
    return d.booleanValue
}

func descInt(_ desc: NSAppleEventDescriptor?) -> Int {
    guard let d = desc, !isMissingValue(d) else { return 0 }
    return Int(d.int32Value)
}

func descOptInt(_ desc: NSAppleEventDescriptor?) -> Int? {
    guard let d = desc, !isMissingValue(d) else { return nil }
    return Int(d.int32Value)
}

func descDouble(_ desc: NSAppleEventDescriptor?) -> Double {
    guard let d = desc, !isMissingValue(d) else { return 0.0 }
    return d.doubleValue
}

let SNAPSHOT_APPLESCRIPT = """
tell application id "com.spotify.client"
    set appName to name
    set appVer to version
    set appFront to frontmost
    set pStateRaw to player state
    set pState to "stopped"
    if pStateRaw is playing then
        set pState to "playing"
    else if pStateRaw is paused then
        set pState to "paused"
    end if
    set pPos to 0.0
    try
        set pPos to player position as real
    end try
    set pVol to sound volume as integer
    set pShuf to false
    try
        set pShuf to shuffling as boolean
    end try
    set pShufEn to false
    try
        set pShufEn to shuffling enabled as boolean
    end try
    set pRep to false
    try
        set pRep to repeating as boolean
    end try
    set pRepEn to false
    try
        set pRepEn to repeating enabled as boolean
    end try
    set hasTrack to false
    set tId to ""
    set tSpUrl to ""
    set tName to ""
    set tArtist to ""
    set tAlbum to ""
    set tAlbumArtist to ""
    set tDur to 0
    set tNum to 0
    set tDisc to 0
    set tPlayed to 0
    set tStarred to missing value
    set tPop to missing value
    set tArt to ""
    try
        set ct to current track
        set tId to id of ct
        if tId is not "" then
            set hasTrack to true
            try
                set tSpUrl to spotify url of ct
            end try
            try
                set tName to name of ct
            end try
            try
                set tArtist to artist of ct
            end try
            try
                set tAlbum to album of ct
            end try
            try
                set tAlbumArtist to album artist of ct
            end try
            try
                set tDur to duration of ct as integer
            end try
            try
                set tNum to track number of ct as integer
            end try
            try
                set tDisc to disc number of ct as integer
            end try
            try
                set tPlayed to played count of ct as integer
            end try
            try
                set tStarred to starred of ct as boolean
            end try
            try
                set tPop to popularity of ct as integer
            end try
            try
                set tArt to artwork url of ct
            end try
        end if
    end try
    return {appName, appVer, appFront, pState, pPos, pVol, pShuf, pShufEn, pRep, pRepEn, hasTrack, tId, tSpUrl, tName, tArtist, tAlbum, tAlbumArtist, tDur, tNum, tDisc, tPlayed, tStarred, tPop, tArt}
end tell
"""

func handleAppleScriptFailure(code: Int?, message: String?) -> Never {
    if code == -1743 {
        fail("Automation permission denied for Spotify. Grant access in System Settings > Privacy & Security > Automation.", code: ExitCode.failed)
    }
    if code == -600 {
        fail("Spotify is not running. Start Spotify or pass --launch.", code: ExitCode.failed)
    }
    fail("Spotify Apple Event failed (\(code ?? -1)): \(message ?? "unknown error")", code: ExitCode.failed)
}

func readSnapshot(allowNotRunning: Bool = true) -> SpotifySnapshot {
    guard isSpotifyRunning() else {
        if allowNotRunning {
            return SpotifySnapshot(running: false, player: nil, track: nil)
        }
        fail("Spotify is not running. Start Spotify or pass --launch.", code: ExitCode.failed)
    }

    let (desc, errCode, errMsg) = runAppleScript(SNAPSHOT_APPLESCRIPT)
    guard let list = desc, list.numberOfItems >= 24 else {
        if errCode == -600 && allowNotRunning {
            return SpotifySnapshot(running: false, player: nil, track: nil)
        }
        handleAppleScriptFailure(code: errCode, message: errMsg)
    }

    let appName = descString(list.atIndex(1))
    let appVer = descString(list.atIndex(2))
    let appFront = descBool(list.atIndex(3))
    let pState = descString(list.atIndex(4))
    let pPos = descDouble(list.atIndex(5))
    let pVol = descInt(list.atIndex(6))
    let pShuf = descBool(list.atIndex(7))
    let pShufEn = descBool(list.atIndex(8))
    let pRep = descBool(list.atIndex(9))
    let pRepEn = descBool(list.atIndex(10))

    let hasTrack = descBool(list.atIndex(11))
    var track: TrackInfo? = nil
    if hasTrack {
        let tId = descString(list.atIndex(12))
        let tSpUrl = descString(list.atIndex(13))
        let tName = descString(list.atIndex(14))
        let tArtist = descString(list.atIndex(15))
        let tAlbum = descString(list.atIndex(16))
        let tAlbumArtist = descString(list.atIndex(17))
        let tDur = descInt(list.atIndex(18))
        let tNum = descInt(list.atIndex(19))
        let tDisc = descInt(list.atIndex(20))
        let tPlayed = descInt(list.atIndex(21))
        let tStarred = descOptBool(list.atIndex(22))
        let tPop = descOptInt(list.atIndex(23))
        let tArt = descOptString(list.atIndex(24))

        track = TrackInfo(
            id: tId,
            spotifyURL: tSpUrl.isEmpty ? tId : tSpUrl,
            name: tName,
            artist: tArtist,
            album: tAlbum,
            albumArtist: tAlbumArtist,
            durationMs: tDur,
            trackNumber: tNum,
            discNumber: tDisc,
            playedCount: tPlayed,
            starred: tStarred,
            popularity: tPop,
            artworkURL: tArt
        )
    }

    let player = PlayerInfo(
        appName: appName.isEmpty ? "Spotify" : appName,
        version: appVer,
        frontmost: appFront,
        state: pState.isEmpty ? "stopped" : pState,
        positionS: pPos,
        volume: pVol,
        shuffling: pShuf,
        shufflingEnabled: pShufEn,
        repeating: pRep,
        repeatingEnabled: pRepEn,
        durationS: track?.durationS ?? 0.0
    )

    return SpotifySnapshot(running: true, player: player, track: track)
}

func launchSpotifyIfNeeded(shouldLaunch: Bool, background: Bool = true, timeout: Double = 8.0) -> Bool {
    if isSpotifyRunning() { return false }
    guard shouldLaunch else {
        if !isSpotifyInstalled() {
            fail("Spotify.app is not installed on this Mac.", code: ExitCode.failed)
        }
        fail("Spotify is not running. Start Spotify or pass --launch.", code: ExitCode.failed)
    }
    guard isSpotifyInstalled() else {
        fail("Spotify.app is not installed on this Mac.", code: ExitCode.failed)
    }

    vlog("launching Spotify (background=\(background))...")
    let proc = Process()
    proc.executableURL = URL(fileURLWithPath: "/usr/bin/open")
    var args = ["-b", SPOTIFY_BUNDLE_ID]
    if background { args.insert("-g", at: 0) }
    proc.arguments = args
    proc.standardOutput = Pipe()
    proc.standardError = Pipe()
    do {
        try proc.run()
        proc.waitUntilExit()
    } catch {
        fail("failed to launch Spotify: \(error.localizedDescription)", code: ExitCode.failed)
    }

    let deadline = Date().addingTimeInterval(timeout)
    while Date() < deadline {
        if isSpotifyRunning() {
            let (desc, _, _) = runAppleScript("tell application id \"com.spotify.client\" to return version")
            if desc != nil {
                usleep(250_000)
                return true
            }
        }
        usleep(150_000)
    }
    fail("Spotify launched but did not respond to Apple Events within \(String(format: "%.1f", timeout))s", code: ExitCode.unconfirmed)
}

func execSpotifyCommand(_ body: String) {
    let script = "tell application id \"com.spotify.client\"\n\(body)\nend tell"
    let (_, code, msg) = runAppleScript(script)
    if code != nil {
        handleAppleScriptFailure(code: code, message: msg)
    }
}

func waitForCondition(timeout: Double, pollUs: UInt32 = 80_000, predicate: (SpotifySnapshot) -> Bool) -> (confirmed: Bool, snap: SpotifySnapshot) {
    let deadline = Date().addingTimeInterval(timeout)
    var lastSnap = readSnapshot(allowNotRunning: true)
    if predicate(lastSnap) { return (true, lastSnap) }
    while Date() < deadline {
        usleep(pollUs)
        lastSnap = readSnapshot(allowNotRunning: true)
        if predicate(lastSnap) { return (true, lastSnap) }
    }
    return (false, lastSnap)
}

// MARK: - Formatting & Envelope Rendering

func applyTemplate(_ template: String, snap: SpotifySnapshot) -> String {
    let p = snap.player
    let t = snap.track
    let stateIcon: String = {
        guard snap.running, let s = p?.state else { return "■" }
        switch s {
        case "playing": return "▶"
        case "paused": return "⏸"
        default: return "■"
        }
    }()

    let tokens: [String: String] = [
        "{running}": snap.running ? "true" : "false",
        "{state}": p?.state ?? "stopped",
        "{state_icon}": stateIcon,
        "{position_s}": p.map { String(format: "%.1f", $0.positionS) } ?? "0.0",
        "{position_fmt}": p?.positionFmt ?? "0:00",
        "{progress_pct}": p.map { String(format: "%.0f", $0.progressPct) } ?? "0",
        "{bar}": p.map { progressBar(position: $0.positionS, duration: $0.durationS) } ?? progressBar(position: 0, duration: 0),
        "{volume}": p.map { String($0.volume) } ?? "0",
        "{shuffling}": (p?.shuffling ?? false) ? "on" : "off",
        "{repeating}": (p?.repeating ?? false) ? "on" : "off",
        "{version}": p?.version ?? "",
        "{app_name}": p?.appName ?? "Spotify",
        "{frontmost}": (p?.frontmost ?? false) ? "true" : "false",
        "{id}": t?.id ?? "",
        "{uri}": t?.uri ?? "",
        "{spotify_url}": t?.spotifyURL ?? "",
        "{url}": t?.httpsURL ?? "",
        "{name}": t?.name ?? "",
        "{title}": t?.name ?? "",
        "{artist}": t?.artist ?? "",
        "{album}": t?.album ?? "",
        "{album_artist}": t?.albumArtist ?? "",
        "{duration_ms}": t.map { String($0.durationMs) } ?? "0",
        "{duration_s}": t.map { String(format: "%.1f", $0.durationS) } ?? "0.0",
        "{duration_fmt}": t?.durationFmt ?? "0:00",
        "{track_number}": t.map { String($0.trackNumber) } ?? "0",
        "{disc_number}": t.map { String($0.discNumber) } ?? "0",
        "{played_count}": t.map { String($0.playedCount) } ?? "0",
        "{starred}": t?.starred.map { $0 ? "true" : "false" } ?? "",
        "{popularity}": t?.popularity.map { String($0) } ?? "",
        "{artwork_url}": t?.artworkURL ?? "",
        "{artwork_url_hd}": t?.artworkURLHD ?? ""
    ]

    var out = template
    for (k, v) in tokens {
        out = out.replacingOccurrences(of: k, with: v)
    }
    return out
}

func emitEnvelope(snap: SpotifySnapshot, changed: Bool? = nil, dryRun: Bool = false, ms: Int, extra: [(String, JSON)] = []) {
    var fields: [(String, JSON)] = [
        ("success", .bool(true)),
        ("running", .bool(snap.running))
    ]
    if let c = changed { fields.append(("changed", .bool(c))) }
    if dryRun { fields.append(("dry_run", .bool(true))) }
    fields.append(("player", snap.player?.json ?? .null))
    fields.append(("track", snap.track?.json ?? .null))
    fields.append(contentsOf: extra)
    fields.append(("ms", .int(ms)))
    emit(.obj(fields))
}

func printHumanStatus(_ snap: SpotifySnapshot) {
    guard snap.running, let p = snap.player else {
        say("Spotify is not running.")
        return
    }
    let icon: String
    let stateLabel: String
    switch p.state {
    case "playing":
        icon = paint("▶", "32;1")
        stateLabel = paint("playing", "32;1")
    case "paused":
        icon = paint("⏸", "33;1")
        stateLabel = paint("paused", "33;1")
    default:
        icon = paint("■", "2")
        stateLabel = paint("stopped", "2")
    }

    if let t = snap.track {
        say("\(icon) \(paint(t.name, "1")) — \(t.artist)")
        let albumSuffix = (!t.albumArtist.isEmpty && t.albumArtist != t.artist) ? " (\(t.albumArtist))" : ""
        say("  Album:  \(t.album)\(albumSuffix)  [Disc \(t.discNumber), Track \(t.trackNumber)]")
        let bar = progressBar(position: p.positionS, duration: t.durationS)
        say("  Time:   \(p.positionFmt) \(bar) \(t.durationFmt) (\(Int(p.progressPct.rounded()))%)")
        say("  URI:    \(paint(t.uri, "2"))")
    } else {
        say("\(icon) No active track (\(stateLabel))")
    }
    let shufBadge = p.shuffling ? paint("shuffle:on", "36") : "shuffle:off"
    let repBadge = p.repeating ? paint("repeat:on", "36") : "repeat:off"
    say("  Player: \(stateLabel)  vol:\(p.volume)%  \(shufBadge)  \(repBadge)  \(paint("v\(p.version)", "2"))")
}

func copyToClipboard(_ text: String) {
    let pb = NSPasteboard.general
    pb.clearContents()
    pb.setString(text, forType: .string)
}

func openWithSystem(_ target: String) -> Bool {
    let proc = Process()
    proc.executableURL = URL(fileURLWithPath: "/usr/bin/open")
    proc.arguments = [target]
    proc.standardOutput = Pipe()
    proc.standardError = Pipe()
    do {
        try proc.run()
        proc.waitUntilExit()
        return proc.terminationStatus == 0
    } catch {
        return false
    }
}

// MARK: - Subcommands

func cmdStatus(_ args: [String]) {
    helpTopic = "status"
    var formatTpl: String? = nil

    var i = 0
    while i < args.count {
        let a = args[i]
        switch a {
        case "-f", "--format":
            i += 1
            guard i < args.count else { fail("--format requires a template string", code: ExitCode.usage) }
            formatTpl = args[i]
        default:
            if a.hasPrefix("-") { fail("unknown option '\(a)'", code: ExitCode.usage) }
            fail("unexpected argument '\(a)'", code: ExitCode.usage)
        }
        i += 1
    }

    let t0 = DispatchTime.now().uptimeNanoseconds
    let snap = readSnapshot(allowNotRunning: true)
    let ms = elapsedMs(since: t0)

    if jsonMode {
        emitEnvelope(snap: snap, ms: ms)
        return
    }
    if let tpl = formatTpl {
        say(applyTemplate(tpl, snap: snap))
        return
    }
    printHumanStatus(snap)
}

func cmdTrack(_ args: [String]) {
    helpTopic = "track"
    var formatTpl: String? = nil
    var copyField: String? = nil
    var openField: String? = nil

    var i = 0
    while i < args.count {
        let a = args[i]
        switch a {
        case "-f", "--format":
            i += 1
            guard i < args.count else { fail("--format requires a template string", code: ExitCode.usage) }
            formatTpl = args[i]
        case "--copy", "-c":
            if i + 1 < args.count && !args[i + 1].hasPrefix("-") {
                i += 1
                let mode = args[i].lowercased()
                guard ["url", "uri", "title", "artwork", "artwork-hd"].contains(mode) else {
                    fail("invalid --copy target '\(args[i])' (expected url, uri, title, artwork, or artwork-hd)", code: ExitCode.usage)
                }
                copyField = mode
            } else {
                copyField = "url"
            }
        case "--open":
            if i + 1 < args.count && !args[i + 1].hasPrefix("-") {
                i += 1
                let mode = args[i].lowercased()
                guard ["url", "uri", "artwork", "artwork-hd"].contains(mode) else {
                    fail("invalid --open target '\(args[i])' (expected url, uri, artwork, or artwork-hd)", code: ExitCode.usage)
                }
                openField = mode
            } else {
                openField = "url"
            }
        default:
            if a.hasPrefix("-") { fail("unknown option '\(a)'", code: ExitCode.usage) }
            fail("unexpected argument '\(a)'", code: ExitCode.usage)
        }
        i += 1
    }

    let t0 = DispatchTime.now().uptimeNanoseconds
    let snap = readSnapshot(allowNotRunning: true)
    let ms = elapsedMs(since: t0)

    var copiedVal: String? = nil
    var openedVal: String? = nil

    if let cf = copyField {
        guard let t = snap.track else { fail("no current track to copy", code: ExitCode.failed) }
        switch cf {
        case "uri": copiedVal = t.uri
        case "url": copiedVal = t.httpsURL ?? t.uri
        case "title": copiedVal = "\(t.artist) - \(t.name)"
        case "artwork":
            guard let art = t.artworkURL else { fail("current track has no artwork URL", code: ExitCode.failed) }
            copiedVal = art
        case "artwork-hd":
            guard let art = t.artworkURLHD else { fail("current track has no artwork URL", code: ExitCode.failed) }
            copiedVal = art
        default: break
        }
        if let v = copiedVal { copyToClipboard(v) }
    }

    if let of = openField {
        guard let t = snap.track else { fail("no current track to open", code: ExitCode.failed) }
        switch of {
        case "uri": openedVal = t.uri
        case "url": openedVal = t.httpsURL ?? t.uri
        case "artwork":
            guard let art = t.artworkURL else { fail("current track has no artwork URL", code: ExitCode.failed) }
            openedVal = art
        case "artwork-hd":
            guard let art = t.artworkURLHD else { fail("current track has no artwork URL", code: ExitCode.failed) }
            openedVal = art
        default: break
        }
        if let v = openedVal { _ = openWithSystem(v) }
    }

    if jsonMode {
        var extra: [(String, JSON)] = []
        if let c = copiedVal { extra.append(("copied", .str(c))) }
        if let o = openedVal { extra.append(("opened", .str(o))) }
        emitEnvelope(snap: snap, ms: ms, extra: extra)
        return
    }

    if let tpl = formatTpl {
        say(applyTemplate(tpl, snap: snap))
        return
    }

    guard snap.running else {
        say("Spotify is not running.")
        return
    }
    guard let t = snap.track else {
        say("No current track.")
        return
    }

    say("Title:        \(paint(t.name, "1"))")
    say("Artist:       \(t.artist)")
    say("Album:        \(t.album)")
    if !t.albumArtist.isEmpty { say("Album Artist: \(t.albumArtist)") }
    say("Track / Disc: \(t.trackNumber) / \(t.discNumber)")
    say("Duration:     \(t.durationFmt) (\(t.durationMs) ms)")
    if let p = snap.player {
        say("Position:     \(p.positionFmt) / \(t.durationFmt) (\(Int(p.progressPct.rounded()))%)")
    }
    say("URI:          \(t.uri)")
    if let u = t.httpsURL { say("URL:          \(u)") }
    if let art = t.artworkURL { say("Artwork URL:  \(art)") }
    if let hd = t.artworkURLHD, hd != t.artworkURL { say("Artwork HD:   \(hd)") }
    say("Played Count: \(t.playedCount)")
    if let st = t.starred { say("Starred:      \(st)") }
    if let pop = t.popularity { say("Popularity:   \(pop)") }
    if let c = copiedVal { say("Copied:       \(c)") }
    if let o = openedVal { say("Opened:       \(o)") }
}

func cmdPlay(_ args: [String]) {
    helpTopic = "play"
    var positional: [String] = []
    var contextArg: String? = nil
    var indexArg: Int? = nil
    var bareTypeArg: String? = nil
    var keepShuffle = false
    var launch = false
    var dryRun = false
    var timeout = 4.0

    var i = 0
    while i < args.count {
        let a = args[i]
        switch a {
        case "--in", "--context":
            i += 1
            guard i < args.count else { fail("--in requires a context URI, URL, or alias", code: ExitCode.usage) }
            contextArg = args[i]
        case "-i", "--index", "--track-index":
            i += 1
            guard i < args.count, let idx = parseTrackIndexSpec(args[i]), idx <= 500 else {
                fail("--index requires a 1-based track index between 1 and 500", code: ExitCode.usage)
            }
            indexArg = idx
        case "--type":
            i += 1
            guard i < args.count, validSpotifyTypes.contains(args[i].lowercased()) else {
                fail("--type requires one of: track, album, playlist, artist, episode, show", code: ExitCode.usage)
            }
            bareTypeArg = args[i].lowercased()
        case "--keep-shuffle":
            keepShuffle = true
        case "--launch":
            launch = true
        case "-n", "--dry-run":
            dryRun = true
        case "-t", "--timeout":
            i += 1
            guard i < args.count, let t = Double(args[i]), t > 0 else {
                fail("--timeout requires a positive number of seconds", code: ExitCode.usage)
            }
            timeout = t
        default:
            if a.hasPrefix("-") { fail("unknown option '\(a)'", code: ExitCode.usage) }
            positional.append(a)
        }
        i += 1
    }

    let t0 = DispatchTime.now().uptimeNanoseconds

    var resolvedTarget: SpotifyTarget? = nil
    var resolvedContext: SpotifyTarget? = nil
    var targetIndex: Int? = indexArg

    // Accept unquoted "<track|N> in <context>" or "track <N> in <context>" as well as quoted single-value forms
    var leftRaw: String? = nil
    var rightRaw: String? = contextArg
    if positional.count == 1 {
        let raw = positional[0]
        if rightRaw == nil, let range = raw.range(of: " in ", options: .caseInsensitive) {
            leftRaw = String(raw[..<range.lowerBound]).trimmingCharacters(in: .whitespacesAndNewlines)
            rightRaw = String(raw[range.upperBound...]).trimmingCharacters(in: .whitespacesAndNewlines)
        } else {
            leftRaw = raw
        }
    } else if positional.count == 3 && positional[1].lowercased() == "in" && rightRaw == nil {
        leftRaw = positional[0]
        rightRaw = positional[2]
    } else if positional.count == 4 && positional[0].lowercased() == "track" && positional[2].lowercased() == "in" && rightRaw == nil {
        leftRaw = "track \(positional[1])"
        rightRaw = positional[3]
    } else if !positional.isEmpty {
        fail("unexpected arguments '\(positional.joined(separator: " "))' (expected [uri|url|alias] or '<track|N> in <context>')", code: ExitCode.usage)
    }

    if let rawCtx = rightRaw {
        guard let ctx = parseSpotifyTarget(rawCtx, defaultBareKind: bareTypeArg) else {
            fail("invalid context Spotify URI, URL, or alias: '\(rawCtx)'", code: ExitCode.usage)
        }
        resolvedContext = ctx
    }

    if let rawLeft = leftRaw {
        if let ctx = resolvedContext {
            // Left side of "<left> in <context>" can be a 1-based index (e.g. "3", "#3", "track 3") OR a track URI/URL/alias/bare-22-char-id
            if targetIndex == nil, let idx = parseTrackIndexSpec(rawLeft) {
                guard idx <= 500 else { fail("track index must be between 1 and 500", code: ExitCode.usage) }
                targetIndex = idx
                _ = ctx
            } else {
                guard let parsed = parseSpotifyTarget(rawLeft, defaultBareKind: bareTypeArg ?? "track") else {
                    fail("invalid Spotify track URI, URL, ID, index, or alias: '\(rawLeft)'", code: ExitCode.usage)
                }
                resolvedTarget = parsed
            }
        } else if targetIndex != nil {
            // Form: `play <context> --index <N>`
            guard let ctx = parseSpotifyTarget(rawLeft, defaultBareKind: bareTypeArg) else {
                fail("invalid context Spotify URI, URL, or alias: '\(rawLeft)'", code: ExitCode.usage)
            }
            resolvedContext = ctx
        } else {
            guard let parsed = parseSpotifyTarget(rawLeft, defaultBareKind: bareTypeArg) else {
                fail("invalid Spotify URI, open.spotify.com URL, or unknown alias: '\(rawLeft)'", code: ExitCode.usage)
            }
            resolvedTarget = parsed
        }
    }

    if resolvedContext != nil && resolvedTarget == nil && targetIndex == nil {
        fail("--in requires a track URI, ID, alias, or 1-based index to play", code: ExitCode.usage)
    }
    if targetIndex != nil && resolvedContext == nil {
        fail("--index requires a playlist or album context URI, URL, or alias", code: ExitCode.usage)
    }

    let resolvedURI = resolvedTarget?.uri
    let resolvedContextURI = resolvedContext?.uri

    func extraTargetFields() -> [(String, JSON)] {
        var extra: [(String, JSON)] = []
        if let u = resolvedURI { extra.append(("target_uri", .str(u))) }
        if let c = resolvedContextURI { extra.append(("context_uri", .str(c))) }
        if let idx = targetIndex {
            extra.append(("target_index", .int(idx)))
            extra.append(("steps_to_skip", .int(max(0, idx - 1))))
        }
        if let orig = resolvedTarget?.originalURL ?? resolvedContext?.originalURL {
            extra.append(("share_url", .str(orig)))
        }
        if let tq = resolvedTarget?.query, !tq.isEmpty {
            extra.append(("query", .str(tq)))
            extra.append(("query_params", resolvedTarget!.queryParamsJSON))
        } else if let cq = resolvedContext?.query, !cq.isEmpty {
            extra.append(("query", .str(cq)))
            extra.append(("query_params", resolvedContext!.queryParamsJSON))
        }
        return extra
    }

    if dryRun {
        let snap = readSnapshot(allowNotRunning: true)
        let ms = elapsedMs(since: t0)
        if jsonMode {
            emitEnvelope(snap: snap, changed: true, dryRun: true, ms: ms, extra: extraTargetFields())
        } else {
            if let idx = targetIndex, let ctx = resolvedContextURI {
                say("[dry-run] Would play track #\(idx) in context \(ctx) (start context + \(max(0, idx - 1)) next-track hop(s))")
            } else if let u = resolvedURI {
                let ctxPart = resolvedContextURI.map { " in context \($0)" } ?? ""
                say("[dry-run] Would play \(u)\(ctxPart)")
            } else {
                say("[dry-run] Would resume Spotify playback")
            }
        }
        return
    }

    _ = launchSpotifyIfNeeded(shouldLaunch: launch, background: true, timeout: max(timeout, 6.0))
    let before = readSnapshot(allowNotRunning: false)

    // Index-based context playback: `<N> in <playlist|album>` or `<context> --index <N>`
    if let idx = targetIndex, let ctxURI = resolvedContextURI {
        let wasShuffling = before.player?.shuffling ?? false
        if wasShuffling && !keepShuffle {
            vlog("temporarily disabling shuffle for deterministic index #\(idx) playback")
            execSpotifyCommand("set shuffling to false")
            _ = waitForCondition(timeout: 1.5) { $0.player?.shuffling == false }
        }
        let escCtx = escapeAppleScriptString(ctxURI)
        vlog("play track \"\(escCtx)\" (index #\(idx))")
        execSpotifyCommand("play track \"\(escCtx)\"")

        var res = waitForCondition(timeout: timeout) { s in
            guard let p = s.player else { return false }
            return p.state == "playing" && s.track != nil
        }
        if !res.confirmed {
            if wasShuffling && !keepShuffle { execSpotifyCommand("set shuffling to true") }
            let ms = elapsedMs(since: t0)
            fail("playback of context '\(ctxURI)' was not confirmed within \(String(format: "%.1f", timeout))s (state: \(res.snap.player?.state ?? "unknown"))",
                 code: ExitCode.unconfirmed, extra: extraTargetFields() + [("ms", .int(ms))])
        }

        var stepsSkipped = 0
        if idx > 1 {
            let hopTimeout = min(max(timeout, 2.0), 4.0)
            for step in 2...idx {
                let prevURI = res.snap.track?.uri
                vlog("index hop \(step)/\(idx): next track")
                execSpotifyCommand("next track")
                let hop = waitForCondition(timeout: hopTimeout, pollUs: 60_000) { s in
                    guard let cur = s.track?.uri else { return false }
                    return cur != prevURI
                }
                res = hop
                if !hop.confirmed {
                    if wasShuffling && !keepShuffle { execSpotifyCommand("set shuffling to true") }
                    let ms = elapsedMs(since: t0)
                    fail("failed to advance to track #\(step) of \(idx) in '\(ctxURI)' (context may have fewer tracks)",
                         code: ExitCode.unconfirmed,
                         extra: extraTargetFields() + [("steps_skipped", .int(stepsSkipped)), ("ms", .int(ms))])
                }
                stepsSkipped += 1
            }
        }

        if wasShuffling && !keepShuffle {
            vlog("restoring previous shuffle=true state")
            execSpotifyCommand("set shuffling to true")
        }

        let ms = elapsedMs(since: t0)
        var st = loadState()
        st.lastURI = ctxURI
        saveState(st)
        if let tr = res.snap.track { appendHistory(tr) }

        if jsonMode {
            emitEnvelope(snap: res.snap, changed: true, ms: ms,
                         extra: extraTargetFields() + [("steps_skipped", .int(stepsSkipped))])
        } else if let tr = res.snap.track {
            say("▶ Playing #\(idx) \(paint(tr.name, "1")) — \(tr.artist) in \(ctxURI) (\(ms)ms)")
        } else {
            say("▶ Playing #\(idx) in \(ctxURI) (\(ms)ms)")
        }
        return
    }

    if let targetURI = resolvedURI {
        let escURI = escapeAppleScriptString(targetURI)
        if let ctxURI = resolvedContextURI {
            let escCtx = escapeAppleScriptString(ctxURI)
            vlog("play track \"\(escURI)\" in context \"\(escCtx)\"")
            execSpotifyCommand("play track \"\(escURI)\" in context \"\(escCtx)\"")
        } else {
            vlog("play track \"\(escURI)\"")
            execSpotifyCommand("play track \"\(escURI)\"")
        }

        let isSpecificTrack = targetURI.hasPrefix("spotify:track:") || targetURI.hasPrefix("spotify:episode:")
        let res = waitForCondition(timeout: timeout) { s in
            guard let p = s.player else { return false }
            if isSpecificTrack {
                return p.state == "playing" && s.track?.uri == targetURI
            }
            // For album/playlist/artist URIs, confirm playing (and ideally track changed or loaded)
            return p.state == "playing" && s.track != nil
        }

        let ms = elapsedMs(since: t0)
        if !res.confirmed {
            fail("playback of '\(targetURI)' was not confirmed within \(String(format: "%.1f", timeout))s (state: \(res.snap.player?.state ?? "unknown"))",
                 code: ExitCode.unconfirmed,
                 extra: extraTargetFields() + [("ms", .int(ms))])
        }

        var st = loadState()
        st.lastURI = targetURI
        saveState(st)
        if let tr = res.snap.track { appendHistory(tr) }

        if jsonMode {
            emitEnvelope(snap: res.snap, changed: true, ms: ms, extra: extraTargetFields())
        } else if let tr = res.snap.track {
            say("▶ Playing \(paint(tr.name, "1")) — \(tr.artist) (\(ms)ms)")
        } else {
            say("▶ Playing \(targetURI) (\(ms)ms)")
        }
        return
    }

    // Resume playback
    if before.player?.state == "playing" {
        let ms = elapsedMs(since: t0)
        if jsonMode {
            emitEnvelope(snap: before, changed: false, ms: ms)
        } else if let tr = before.track {
            say("Already playing \(tr.name) — \(tr.artist)")
        } else {
            say("Already playing.")
        }
        return
    }

    execSpotifyCommand("play")
    let res = waitForCondition(timeout: timeout) { $0.player?.state == "playing" }
    let ms = elapsedMs(since: t0)
    if !res.confirmed {
        fail("play was not confirmed within \(String(format: "%.1f", timeout))s (state: \(res.snap.player?.state ?? "unknown"))",
             code: ExitCode.unconfirmed, extra: [("ms", .int(ms))])
    }

    if let tr = res.snap.track { appendHistory(tr) }
    if jsonMode {
        emitEnvelope(snap: res.snap, changed: true, ms: ms)
    } else if let tr = res.snap.track {
        say("▶ Playing \(paint(tr.name, "1")) — \(tr.artist) (\(ms)ms)")
    } else {
        say("▶ Playing (\(ms)ms)")
    }
}

func cmdPause(_ args: [String]) {
    helpTopic = "pause"
    var dryRun = false
    var timeout = 3.0

    var i = 0
    while i < args.count {
        let a = args[i]
        switch a {
        case "-n", "--dry-run": dryRun = true
        case "-t", "--timeout":
            i += 1
            guard i < args.count, let t = Double(args[i]), t > 0 else {
                fail("--timeout requires a positive number of seconds", code: ExitCode.usage)
            }
            timeout = t
        default:
            if a.hasPrefix("-") { fail("unknown option '\(a)'", code: ExitCode.usage) }
            fail("unexpected argument '\(a)'", code: ExitCode.usage)
        }
        i += 1
    }

    let t0 = DispatchTime.now().uptimeNanoseconds
    let before = readSnapshot(allowNotRunning: false)

    if before.player?.state == "paused" || before.player?.state == "stopped" {
        let ms = elapsedMs(since: t0)
        if jsonMode {
            emitEnvelope(snap: before, changed: false, ms: ms)
        } else {
            say("Already \(before.player?.state ?? "paused").")
        }
        return
    }

    if dryRun {
        let ms = elapsedMs(since: t0)
        if jsonMode {
            emitEnvelope(snap: before, changed: true, dryRun: true, ms: ms)
        } else {
            say("[dry-run] Would pause Spotify")
        }
        return
    }

    execSpotifyCommand("pause")
    let res = waitForCondition(timeout: timeout) {
        let st = $0.player?.state
        return st == "paused" || st == "stopped"
    }
    let ms = elapsedMs(since: t0)
    if !res.confirmed {
        fail("pause was not confirmed within \(String(format: "%.1f", timeout))s (state: \(res.snap.player?.state ?? "unknown"))",
             code: ExitCode.unconfirmed, extra: [("ms", .int(ms))])
    }

    if jsonMode {
        emitEnvelope(snap: res.snap, changed: true, ms: ms)
    } else {
        say("⏸ Paused (\(ms)ms)")
    }
}

func cmdToggle(_ args: [String]) {
    helpTopic = "toggle"
    var launch = false
    var dryRun = false
    var timeout = 3.0

    var i = 0
    while i < args.count {
        let a = args[i]
        switch a {
        case "--launch": launch = true
        case "-n", "--dry-run": dryRun = true
        case "-t", "--timeout":
            i += 1
            guard i < args.count, let t = Double(args[i]), t > 0 else {
                fail("--timeout requires a positive number of seconds", code: ExitCode.usage)
            }
            timeout = t
        default:
            if a.hasPrefix("-") { fail("unknown option '\(a)'", code: ExitCode.usage) }
            fail("unexpected argument '\(a)'", code: ExitCode.usage)
        }
        i += 1
    }

    let t0 = DispatchTime.now().uptimeNanoseconds
    if dryRun {
        let snap = readSnapshot(allowNotRunning: true)
        let ms = elapsedMs(since: t0)
        let target = (snap.player?.state == "playing") ? "paused" : "playing"
        if jsonMode {
            emitEnvelope(snap: snap, changed: true, dryRun: true, ms: ms, extra: [("target_state", .str(target))])
        } else {
            say("[dry-run] Would toggle Spotify -> \(target)")
        }
        return
    }

    _ = launchSpotifyIfNeeded(shouldLaunch: launch, background: true, timeout: max(timeout, 6.0))
    let before = readSnapshot(allowNotRunning: false)
    let wasState = before.player?.state ?? "stopped"
    let expected = (wasState == "playing") ? "paused" : "playing"

    execSpotifyCommand("playpause")
    let res = waitForCondition(timeout: timeout) { s in
        guard let st = s.player?.state else { return false }
        return expected == "playing" ? (st == "playing") : (st == "paused" || st == "stopped")
    }
    let ms = elapsedMs(since: t0)
    if !res.confirmed {
        fail("playpause did not transition from '\(wasState)' within \(String(format: "%.1f", timeout))s (state: \(res.snap.player?.state ?? "unknown"))",
             code: ExitCode.unconfirmed, extra: [("ms", .int(ms))])
    }

    if jsonMode {
        emitEnvelope(snap: res.snap, changed: true, ms: ms, extra: [("was_state", .str(wasState))])
    } else if res.snap.player?.state == "playing" {
        let suffix = res.snap.track.map { " \($0.name) — \($0.artist)" } ?? ""
        say("▶ Playing\(suffix) (\(ms)ms)")
    } else {
        say("⏸ Paused (\(ms)ms)")
    }
}

func cmdState(_ args: [String]) {
    helpTopic = "state"
    var positional: [String] = []
    var passArgs: [String] = []
    var i = 0
    while i < args.count {
        let a = args[i]
        if a == "--launch" || a == "-n" || a == "--dry-run" {
            passArgs.append(a)
        } else if a == "-t" || a == "--timeout" {
            passArgs.append(a)
            i += 1
            if i < args.count { passArgs.append(args[i]) }
        } else if a.hasPrefix("-") {
            fail("unknown option '\(a)'", code: ExitCode.usage)
        } else {
            positional.append(a)
        }
        i += 1
    }

    if positional.isEmpty {
        let t0 = DispatchTime.now().uptimeNanoseconds
        let snap = readSnapshot(allowNotRunning: true)
        let ms = elapsedMs(since: t0)
        if jsonMode {
            emitEnvelope(snap: snap, ms: ms)
        } else {
            say(snap.running ? (snap.player?.state ?? "stopped") : "not running")
        }
        return
    }
    guard positional.count == 1 else {
        fail("state takes at most one argument (playing|paused|play|pause|toggle)", code: ExitCode.usage)
    }
    switch positional[0].lowercased() {
    case "play", "playing":
        cmdPlay(passArgs)
    case "pause", "paused", "stop", "stopped":
        cmdPause(passArgs)
    case "toggle", "playpause":
        cmdToggle(passArgs)
    default:
        fail("invalid state '\(positional[0])' (expected playing, paused, play, pause, or toggle)", code: ExitCode.usage)
    }
}

func cmdNext(_ args: [String]) {
    helpTopic = "next"
    var dryRun = false
    var timeout = 4.0

    var i = 0
    while i < args.count {
        let a = args[i]
        switch a {
        case "-n", "--dry-run": dryRun = true
        case "-t", "--timeout":
            i += 1
            guard i < args.count, let t = Double(args[i]), t > 0 else {
                fail("--timeout requires a positive number of seconds", code: ExitCode.usage)
            }
            timeout = t
        default:
            if a.hasPrefix("-") { fail("unknown option '\(a)'", code: ExitCode.usage) }
            fail("unexpected argument '\(a)'", code: ExitCode.usage)
        }
        i += 1
    }

    let t0 = DispatchTime.now().uptimeNanoseconds
    let before = readSnapshot(allowNotRunning: false)
    if dryRun {
        let ms = elapsedMs(since: t0)
        if jsonMode {
            emitEnvelope(snap: before, changed: true, dryRun: true, ms: ms)
        } else {
            say("[dry-run] Would skip to next track")
        }
        return
    }

    let prevURI = before.track?.uri ?? ""
    let prevPos = before.player?.positionS ?? 0.0
    execSpotifyCommand("next track")

    let res = waitForCondition(timeout: timeout) { s in
        guard let tr = s.track else { return false }
        if tr.uri != prevURI { return true }
        // Single-track repeat or identical track restarted
        if let p = s.player, prevPos > 2.0 && p.positionS < 2.0 { return true }
        return false
    }

    let ms = elapsedMs(since: t0)
    if !res.confirmed {
        fail("next track was not confirmed within \(String(format: "%.1f", timeout))s",
             code: ExitCode.unconfirmed, extra: [("ms", .int(ms))])
    }
    if let tr = res.snap.track { appendHistory(tr) }

    if jsonMode {
        emitEnvelope(snap: res.snap, changed: true, ms: ms, extra: [("was_uri", .str(prevURI))])
    } else if let tr = res.snap.track {
        say("⏭ \(paint(tr.name, "1")) — \(tr.artist) (\(ms)ms)")
    } else {
        say("⏭ Next track (\(ms)ms)")
    }
}

func cmdPrev(_ args: [String]) {
    helpTopic = "prev"
    var restartOnly = false
    var forcePrev = false
    var dryRun = false
    var timeout = 4.0

    var i = 0
    while i < args.count {
        let a = args[i]
        switch a {
        case "--restart": restartOnly = true
        case "--force-prev", "--double", "-f": forcePrev = true
        case "-n", "--dry-run": dryRun = true
        case "-t", "--timeout":
            i += 1
            guard i < args.count, let t = Double(args[i]), t > 0 else {
                fail("--timeout requires a positive number of seconds", code: ExitCode.usage)
            }
            timeout = t
        default:
            if a.hasPrefix("-") { fail("unknown option '\(a)'", code: ExitCode.usage) }
            fail("unexpected argument '\(a)'", code: ExitCode.usage)
        }
        i += 1
    }

    if restartOnly && forcePrev {
        fail("cannot combine --restart and --force-prev", code: ExitCode.usage)
    }

    let t0 = DispatchTime.now().uptimeNanoseconds
    let before = readSnapshot(allowNotRunning: false)
    let prevURI = before.track?.uri ?? ""
    let prevPos = before.player?.positionS ?? 0.0

    if dryRun {
        let ms = elapsedMs(since: t0)
        if jsonMode {
            emitEnvelope(snap: before, changed: true, dryRun: true, ms: ms)
        } else {
            let desc = restartOnly ? "restart current track" : (forcePrev ? "force previous track" : "previous track / restart")
            say("[dry-run] Would \(desc)")
        }
        return
    }

    if restartOnly {
        execSpotifyCommand("set player position to 0")
        let res = waitForCondition(timeout: timeout) { ($0.player?.positionS ?? 99.0) <= 2.5 }
        let ms = elapsedMs(since: t0)
        if !res.confirmed {
            fail("track restart was not confirmed within \(String(format: "%.1f", timeout))s",
                 code: ExitCode.unconfirmed, extra: [("ms", .int(ms))])
        }
        if jsonMode {
            emitEnvelope(snap: res.snap, changed: true, ms: ms, extra: [("action", .str("restart"))])
        } else if let tr = res.snap.track {
            say("⏮ Restarted \(paint(tr.name, "1")) — \(tr.artist) (\(ms)ms)")
        } else {
            say("⏮ Restarted (\(ms)ms)")
        }
        return
    }

    execSpotifyCommand("previous track")
    if forcePrev && prevPos > 3.0 {
        usleep(180_000)
        execSpotifyCommand("previous track")
    }

    let res = waitForCondition(timeout: timeout) { s in
        if let tr = s.track, tr.uri != prevURI { return true }
        if !forcePrev, let p = s.player, prevPos > 2.5 && p.positionS < 2.5 { return true }
        return false
    }

    let ms = elapsedMs(since: t0)
    if !res.confirmed && prevPos <= 2.5 {
        // Already near 0:00 at the start of queue; treat as confirmed with read-back state
        if jsonMode {
            emitEnvelope(snap: res.snap, changed: res.snap.track?.uri != prevURI, ms: ms, extra: [("was_uri", .str(prevURI))])
        } else if let tr = res.snap.track {
            say("⏮ \(paint(tr.name, "1")) — \(tr.artist) (\(ms)ms)")
        }
        return
    }

    if !res.confirmed {
        fail("previous track was not confirmed within \(String(format: "%.1f", timeout))s",
             code: ExitCode.unconfirmed, extra: [("ms", .int(ms))])
    }

    if let tr = res.snap.track, tr.uri != prevURI { appendHistory(tr) }
    if jsonMode {
        emitEnvelope(snap: res.snap, changed: true, ms: ms, extra: [("was_uri", .str(prevURI))])
    } else if let tr = res.snap.track {
        say("⏮ \(paint(tr.name, "1")) — \(tr.artist) (\(ms)ms)")
    } else {
        say("⏮ Previous track (\(ms)ms)")
    }
}

func isNumericDelta(_ s: String) -> Bool {
    guard s.hasPrefix("-"), s.count >= 2 else { return false }
    let second = s[s.index(after: s.startIndex)]
    return second.isNumber || second == "."
}

func cmdSeek(_ args: [String]) {
    helpTopic = "seek"
    var targetArg: String? = nil
    var dryRun = false
    var timeout = 3.0

    var i = 0
    while i < args.count {
        let a = args[i]
        switch a {
        case "-n", "--dry-run": dryRun = true
        case "-t", "--timeout":
            i += 1
            guard i < args.count, let t = Double(args[i]), t > 0 else {
                fail("--timeout requires a positive number of seconds", code: ExitCode.usage)
            }
            timeout = t
        default:
            if a.hasPrefix("-") && !isNumericDelta(a) {
                fail("unknown option '\(a)'", code: ExitCode.usage)
            }
            if targetArg == nil {
                targetArg = a
            } else {
                fail("unexpected argument '\(a)'", code: ExitCode.usage)
            }
        }
        i += 1
    }

    let t0 = DispatchTime.now().uptimeNanoseconds

    guard let rawTarget = targetArg else {
        // Read-only position query
        let snap = readSnapshot(allowNotRunning: true)
        let ms = elapsedMs(since: t0)
        if jsonMode {
            emitEnvelope(snap: snap, ms: ms)
        } else if let p = snap.player {
            let dur = snap.track?.durationFmt ?? "0:00"
            say("\(p.positionFmt) / \(dur) (\(String(format: "%.1f", p.positionS))s, \(Int(p.progressPct.rounded()))%)")
        } else {
            say("Spotify is not running.")
        }
        return
    }

    let before = readSnapshot(allowNotRunning: false)
    guard let p = before.player else {
        fail("Spotify player state unavailable", code: ExitCode.failed)
    }
    let durS = before.track?.durationS ?? 0.0

    guard let targetSec = parseSeekTarget(rawTarget, currentPosition: p.positionS, durationSeconds: durS) else {
        fail("invalid seek target '\(rawTarget)'. Use seconds (90), mm:ss (1:30), percent (50%), or relative (+15, -10).", code: ExitCode.usage)
    }

    if dryRun {
        let ms = elapsedMs(since: t0)
        if jsonMode {
            emitEnvelope(snap: before, changed: true, dryRun: true, ms: ms,
                         extra: [("target_position_s", .num((targetSec * 100.0).rounded() / 100.0))])
        } else {
            say("[dry-run] Would seek from \(p.positionFmt) to \(formatDuration(targetSec)) (\(String(format: "%.1f", targetSec))s)")
        }
        return
    }

    let formatted = String(format: "%.3f", targetSec)
    execSpotifyCommand("set player position to \(formatted)")

    let res = waitForCondition(timeout: timeout) { s in
        guard let pos = s.player?.positionS else { return false }
        return abs(pos - targetSec) <= 3.0
    }
    let ms = elapsedMs(since: t0)
    if !res.confirmed {
        fail("seek to \(formatDuration(targetSec)) was not confirmed within \(String(format: "%.1f", timeout))s (position: \(String(format: "%.1f", res.snap.player?.positionS ?? 0))s)",
             code: ExitCode.unconfirmed, extra: [("ms", .int(ms))])
    }

    if jsonMode {
        emitEnvelope(snap: res.snap, changed: true, ms: ms,
                     extra: [("was_position_s", .num((p.positionS * 100.0).rounded() / 100.0))])
    } else if let np = res.snap.player {
        let dur = res.snap.track?.durationFmt ?? "0:00"
        say("Position: \(np.positionFmt) / \(dur) (\(ms)ms)")
    }
}

func cmdVolume(_ args: [String]) {
    helpTopic = "volume"
    var targetArg: String? = nil
    var fadeSec: Double = 0.0
    var dryRun = false
    var timeout = 3.0

    var i = 0
    while i < args.count {
        let a = args[i]
        switch a {
        case "--fade":
            i += 1
            guard i < args.count, let f = parseDurationArg(args[i]), f >= 0 else {
                fail("--fade requires a duration (e.g. 1.5, 500ms, 2s)", code: ExitCode.usage)
            }
            fadeSec = f
        case "-n", "--dry-run": dryRun = true
        case "-t", "--timeout":
            i += 1
            guard i < args.count, let t = Double(args[i]), t > 0 else {
                fail("--timeout requires a positive number of seconds", code: ExitCode.usage)
            }
            timeout = t
        default:
            if a.hasPrefix("-") && !isNumericDelta(a) {
                fail("unknown option '\(a)'", code: ExitCode.usage)
            }
            if targetArg == nil {
                targetArg = a
            } else {
                fail("unexpected argument '\(a)'", code: ExitCode.usage)
            }
        }
        i += 1
    }

    let t0 = DispatchTime.now().uptimeNanoseconds

    guard let rawArg = targetArg else {
        let snap = readSnapshot(allowNotRunning: true)
        let ms = elapsedMs(since: t0)
        if jsonMode {
            emitEnvelope(snap: snap, ms: ms)
        } else if let p = snap.player {
            say("Spotify volume: \(p.volume)%")
        } else {
            say("Spotify is not running.")
        }
        return
    }

    let before = readSnapshot(allowNotRunning: false)
    guard let p = before.player else {
        fail("Spotify player state unavailable", code: ExitCode.failed)
    }

    let lower = rawArg.trimmingCharacters(in: .whitespacesAndNewlines).lowercased()
    var saved = loadState()
    var targetVol: Int

    switch lower {
    case "mute":
        if p.volume > 0 { saved.mutedPreviousVolume = p.volume }
        targetVol = 0
    case "unmute":
        targetVol = saved.mutedPreviousVolume ?? (p.volume == 0 ? 50 : p.volume)
    case "toggle-mute", "mute-toggle":
        if p.volume > 0 {
            saved.mutedPreviousVolume = p.volume
            targetVol = 0
        } else {
            targetVol = saved.mutedPreviousVolume ?? 50
        }
    default:
        var s = lower
        if s.hasSuffix("%") { s = String(s.dropLast()) }
        if s.hasPrefix("+"), let d = Int(s.dropFirst()) {
            targetVol = min(100, max(0, p.volume + d))
        } else if s.hasPrefix("-"), let d = Int(s.dropFirst()) {
            targetVol = min(100, max(0, p.volume - d))
        } else if let v = Int(s), v >= 0 && v <= 100 {
            targetVol = v
        } else {
            fail("invalid volume '\(rawArg)'. Use 0..100, +N, -N, mute, unmute, or toggle-mute.", code: ExitCode.usage)
        }
    }

    if p.volume == targetVol {
        let ms = elapsedMs(since: t0)
        if jsonMode {
            emitEnvelope(snap: before, changed: false, ms: ms, extra: [("was_volume", .int(p.volume))])
        } else {
            say("Spotify volume is already \(p.volume)%")
        }
        return
    }

    if dryRun {
        let ms = elapsedMs(since: t0)
        if jsonMode {
            emitEnvelope(snap: before, changed: true, dryRun: true, ms: ms, extra: [("target_volume", .int(targetVol))])
        } else {
            let fadePart = fadeSec > 0 ? " over \(String(format: "%.1f", fadeSec))s" : ""
            say("[dry-run] Would set Spotify volume: \(p.volume)% -> \(targetVol)%\(fadePart)")
        }
        return
    }

    if lower == "mute" || (lower == "toggle-mute" && targetVol == 0) || (lower == "mute-toggle" && targetVol == 0) {
        saveState(saved)
    }

    if fadeSec > 0.05 {
        let steps = max(4, min(40, Int((fadeSec / 0.08).rounded())))
        let stepUs = UInt32((fadeSec / Double(steps)) * 1_000_000.0)
        let startVol = Double(p.volume)
        let endVol = Double(targetVol)
        for step in 1...steps {
            let frac = Double(step) / Double(steps)
            let v = Int((startVol + (endVol - startVol) * frac).rounded())
            execSpotifyCommand("set sound volume to \(v)")
            if step < steps { usleep(stepUs) }
        }
    } else {
        execSpotifyCommand("set sound volume to \(targetVol)")
    }

    // Spotify.app sometimes rounds sound volume by ±1 on read-back (known macOS Spotify quirk)
    let res = waitForCondition(timeout: timeout) { s in
        guard let v = s.player?.volume else { return false }
        return abs(v - targetVol) <= 1
    }

    let ms = elapsedMs(since: t0)
    if !res.confirmed {
        fail("volume \(targetVol)% was not confirmed within \(String(format: "%.1f", timeout))s (actual: \(res.snap.player?.volume ?? -1)%)",
             code: ExitCode.unconfirmed, extra: [("ms", .int(ms))])
    }

    if jsonMode {
        emitEnvelope(snap: res.snap, changed: true, ms: ms, extra: [("was_volume", .int(p.volume))])
    } else if let np = res.snap.player {
        say("Spotify volume: \(p.volume)% -> \(np.volume)% (\(ms)ms)")
    }
}

func parseBoolToggleArg(_ raw: String, current: Bool, label: String) -> Bool {
    switch raw.lowercased() {
    case "on", "true", "1", "yes", "enable": return true
    case "off", "false", "0", "no", "disable": return false
    case "toggle": return !current
    default:
        fail("invalid \(label) mode '\(raw)' (expected on, off, or toggle)", code: ExitCode.usage)
    }
}

func cmdShuffle(_ args: [String]) {
    helpTopic = "shuffle"
    var modeArg: String? = nil
    var force = false
    var dryRun = false
    var timeout = 3.0

    var i = 0
    while i < args.count {
        let a = args[i]
        switch a {
        case "--force": force = true
        case "-n", "--dry-run": dryRun = true
        case "-t", "--timeout":
            i += 1
            guard i < args.count, let t = Double(args[i]), t > 0 else {
                fail("--timeout requires a positive number of seconds", code: ExitCode.usage)
            }
            timeout = t
        default:
            if a.hasPrefix("-") { fail("unknown option '\(a)'", code: ExitCode.usage) }
            if modeArg == nil { modeArg = a }
            else { fail("unexpected argument '\(a)'", code: ExitCode.usage) }
        }
        i += 1
    }

    let t0 = DispatchTime.now().uptimeNanoseconds

    guard let raw = modeArg else {
        let snap = readSnapshot(allowNotRunning: true)
        let ms = elapsedMs(since: t0)
        if jsonMode {
            emitEnvelope(snap: snap, ms: ms)
        } else if let p = snap.player {
            say("Shuffle: \(p.shuffling ? "on" : "off") (enabled in context: \(p.shufflingEnabled ? "yes" : "no"))")
        } else {
            say("Spotify is not running.")
        }
        return
    }

    let before = readSnapshot(allowNotRunning: false)
    guard let p = before.player else { fail("Spotify player state unavailable", code: ExitCode.failed) }
    let desired = parseBoolToggleArg(raw, current: p.shuffling, label: "shuffle")

    if p.shuffling == desired {
        let ms = elapsedMs(since: t0)
        if jsonMode {
            emitEnvelope(snap: before, changed: false, ms: ms)
        } else {
            say("Shuffle is already \(desired ? "on" : "off").")
        }
        return
    }

    if !p.shufflingEnabled && !force {
        fail("shuffling is disabled in the current playback context (pass --force to attempt anyway)",
             code: ExitCode.refused,
             extra: [("shuffling_enabled", .bool(false))])
    }

    if dryRun {
        let ms = elapsedMs(since: t0)
        if jsonMode {
            emitEnvelope(snap: before, changed: true, dryRun: true, ms: ms, extra: [("target_shuffling", .bool(desired))])
        } else {
            say("[dry-run] Would set shuffle -> \(desired ? "on" : "off")")
        }
        return
    }

    execSpotifyCommand("set shuffling to \(desired ? "true" : "false")")
    let res = waitForCondition(timeout: timeout) { $0.player?.shuffling == desired }
    let ms = elapsedMs(since: t0)
    if !res.confirmed {
        fail("shuffle \(desired ? "on" : "off") was not confirmed within \(String(format: "%.1f", timeout))s (actual: \(res.snap.player?.shuffling == true ? "on" : "off"))",
             code: ExitCode.unconfirmed, extra: [("ms", .int(ms))])
    }

    if jsonMode {
        emitEnvelope(snap: res.snap, changed: true, ms: ms)
    } else {
        say("Shuffle: \(res.snap.player?.shuffling == true ? "on" : "off") (\(ms)ms)")
    }
}

func cmdRepeat(_ args: [String]) {
    helpTopic = "repeat"
    var modeArg: String? = nil
    var force = false
    var dryRun = false
    var timeout = 3.0

    var i = 0
    while i < args.count {
        let a = args[i]
        switch a {
        case "--force": force = true
        case "-n", "--dry-run": dryRun = true
        case "-t", "--timeout":
            i += 1
            guard i < args.count, let t = Double(args[i]), t > 0 else {
                fail("--timeout requires a positive number of seconds", code: ExitCode.usage)
            }
            timeout = t
        default:
            if a.hasPrefix("-") { fail("unknown option '\(a)'", code: ExitCode.usage) }
            if modeArg == nil { modeArg = a }
            else { fail("unexpected argument '\(a)'", code: ExitCode.usage) }
        }
        i += 1
    }

    let t0 = DispatchTime.now().uptimeNanoseconds

    guard let raw = modeArg else {
        let snap = readSnapshot(allowNotRunning: true)
        let ms = elapsedMs(since: t0)
        if jsonMode {
            emitEnvelope(snap: snap, ms: ms)
        } else if let p = snap.player {
            say("Repeat: \(p.repeating ? "on" : "off") (enabled in context: \(p.repeatingEnabled ? "yes" : "no"))")
        } else {
            say("Spotify is not running.")
        }
        return
    }

    let before = readSnapshot(allowNotRunning: false)
    guard let p = before.player else { fail("Spotify player state unavailable", code: ExitCode.failed) }
    let desired = parseBoolToggleArg(raw, current: p.repeating, label: "repeat")

    if p.repeating == desired {
        let ms = elapsedMs(since: t0)
        if jsonMode {
            emitEnvelope(snap: before, changed: false, ms: ms)
        } else {
            say("Repeat is already \(desired ? "on" : "off").")
        }
        return
    }

    if !p.repeatingEnabled && !force {
        fail("repeating is disabled in the current playback context (pass --force to attempt anyway)",
             code: ExitCode.refused,
             extra: [("repeating_enabled", .bool(false))])
    }

    if dryRun {
        let ms = elapsedMs(since: t0)
        if jsonMode {
            emitEnvelope(snap: before, changed: true, dryRun: true, ms: ms, extra: [("target_repeating", .bool(desired))])
        } else {
            say("[dry-run] Would set repeat -> \(desired ? "on" : "off")")
        }
        return
    }

    execSpotifyCommand("set repeating to \(desired ? "true" : "false")")
    let res = waitForCondition(timeout: timeout) { $0.player?.repeating == desired }
    let ms = elapsedMs(since: t0)
    if !res.confirmed {
        fail("repeat \(desired ? "on" : "off") was not confirmed within \(String(format: "%.1f", timeout))s (actual: \(res.snap.player?.repeating == true ? "on" : "off"))",
             code: ExitCode.unconfirmed, extra: [("ms", .int(ms))])
    }

    if jsonMode {
        emitEnvelope(snap: res.snap, changed: true, ms: ms)
    } else {
        say("Repeat: \(res.snap.player?.repeating == true ? "on" : "off") (\(ms)ms)")
    }
}

func cmdWatch(_ args: [String]) {
    helpTopic = "watch"
    var emitInitial = false
    var recordHistory = false
    var formatTpl: String? = nil

    var i = 0
    while i < args.count {
        let a = args[i]
        switch a {
        case "--initial": emitInitial = true
        case "--record-history": recordHistory = true
        case "-f", "--format":
            i += 1
            guard i < args.count else { fail("--format requires a template string", code: ExitCode.usage) }
            formatTpl = args[i]
        default:
            if a.hasPrefix("-") { fail("unknown option '\(a)'", code: ExitCode.usage) }
            fail("unexpected argument '\(a)'", code: ExitCode.usage)
        }
        i += 1
    }

    // Line-buffer stdout for live piping
    setvbuf(stdout, nil, _IOLBF, 0)

    var lastState: String = ""
    var lastURI: String = ""

    func emitEvent(kind: String, snap: SpotifySnapshot) {
        if recordHistory, let tr = snap.track, (kind == "track_changed" || kind == "initial") {
            appendHistory(tr)
        }
        let ts = nowISO8601()
        if jsonMode {
            emit(.obj([
                ("at", .str(ts)),
                ("event", .str(kind)),
                ("running", .bool(snap.running)),
                ("player", snap.player?.json ?? .null),
                ("track", snap.track?.json ?? .null)
            ]))
            return
        }
        if let tpl = formatTpl {
            say(applyTemplate(tpl, snap: snap))
            return
        }
        if !snap.running {
            say("\(ts)  [\(kind)] Spotify not running")
        } else if let tr = snap.track, let p = snap.player {
            say("\(ts)  [\(kind)] \(p.state)  \(tr.name) — \(tr.artist) (\(tr.album)) [vol:\(p.volume)%]")
        } else if let p = snap.player {
            say("\(ts)  [\(kind)] \(p.state) [vol:\(p.volume)%]")
        }
    }

    let initialSnap = readSnapshot(allowNotRunning: true)
    lastState = initialSnap.player?.state ?? ""
    lastURI = initialSnap.track?.uri ?? ""
    if emitInitial {
        emitEvent(kind: "initial", snap: initialSnap)
    }

    signal(SIGINT, SIG_IGN)
    signal(SIGTERM, SIG_IGN)
    let sigInt = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
    let sigTerm = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .main)
    sigInt.setEventHandler { exit(ExitCode.ok) }
    sigTerm.setEventHandler { exit(ExitCode.ok) }
    sigInt.resume()
    sigTerm.resume()

    let dncObs = DistributedNotificationCenter.default().addObserver(
        forName: SPOTIFY_NOTIFICATION,
        object: nil,
        queue: .main
    ) { note in
        let userInfo = note.userInfo ?? [:]
        vlog("DistributedNotification PlaybackStateChanged: \(userInfo["Player State"] ?? "?") / \(userInfo["Name"] ?? "")")
        let snap = readSnapshot(allowNotRunning: true)
        let newURI = snap.track?.uri ?? (userInfo["Track ID"] as? String ?? "")
        let newState = snap.player?.state ?? ((userInfo["Player State"] as? String)?.lowercased() ?? "")

        let kind: String
        if !newURI.isEmpty && newURI != lastURI {
            kind = "track_changed"
        } else if !newState.isEmpty && newState != lastState {
            kind = "state_changed"
        } else {
            kind = "playback_event"
        }
        lastURI = newURI
        lastState = newState
        emitEvent(kind: kind, snap: snap)
    }

    let wsLaunchObs = NSWorkspace.shared.notificationCenter.addObserver(
        forName: NSWorkspace.didLaunchApplicationNotification,
        object: nil,
        queue: .main
    ) { note in
        guard let app = note.userInfo?[NSWorkspace.applicationUserInfoKey] as? NSRunningApplication,
              app.bundleIdentifier == SPOTIFY_BUNDLE_ID else { return }
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.6) {
            let snap = readSnapshot(allowNotRunning: true)
            lastState = snap.player?.state ?? ""
            lastURI = snap.track?.uri ?? ""
            emitEvent(kind: "app_launched", snap: snap)
        }
    }

    let wsTermObs = NSWorkspace.shared.notificationCenter.addObserver(
        forName: NSWorkspace.didTerminateApplicationNotification,
        object: nil,
        queue: .main
    ) { note in
        guard let app = note.userInfo?[NSWorkspace.applicationUserInfoKey] as? NSRunningApplication,
              app.bundleIdentifier == SPOTIFY_BUNDLE_ID else { return }
        lastState = ""
        lastURI = ""
        emitEvent(kind: "app_terminated", snap: SpotifySnapshot(running: false, player: nil, track: nil))
    }

    _ = (dncObs, wsLaunchObs, wsTermObs)
    vlog("watching Spotify DistributedNotificationCenter push events (0% CPU; Ctrl-C to stop)")
    RunLoop.main.run()
}

func cmdWait(_ args: [String]) {
    helpTopic = "wait"
    var condArg: String? = nil
    var timeout: Double = 0.0 // 0 = wait indefinitely unless -t specified

    var i = 0
    while i < args.count {
        let a = args[i]
        switch a {
        case "-t", "--timeout":
            i += 1
            guard i < args.count, let t = parseDurationArg(args[i]), t > 0 else {
                fail("--timeout requires a positive duration (e.g. 30, 30s, 2m)", code: ExitCode.usage)
            }
            timeout = t
        default:
            if a.hasPrefix("-") { fail("unknown option '\(a)'", code: ExitCode.usage) }
            if condArg == nil { condArg = a }
            else { fail("unexpected argument '\(a)'", code: ExitCode.usage) }
        }
        i += 1
    }

    guard let rawCond = condArg?.lowercased() else {
        fail("wait requires a condition: playing, paused, stopped, running, quit, track-change, or track-end", code: ExitCode.usage)
    }

    let validConds: Set<String> = ["playing", "paused", "stopped", "running", "quit", "track-change", "track-end"]
    guard validConds.contains(rawCond) else {
        fail("unknown wait condition '\(rawCond)' (expected: playing, paused, stopped, running, quit, track-change, track-end)", code: ExitCode.usage)
    }

    let t0 = DispatchTime.now().uptimeNanoseconds
    let startSnap = readSnapshot(allowNotRunning: true)
    let startURI = startSnap.track?.uri ?? ""

    func matches(_ snap: SpotifySnapshot) -> Bool {
        switch rawCond {
        case "running": return snap.running
        case "quit": return !snap.running
        case "playing": return snap.running && snap.player?.state == "playing"
        case "paused": return snap.running && snap.player?.state == "paused"
        case "stopped": return !snap.running || snap.player?.state == "stopped"
        case "track-change", "track-end":
            if !snap.running { return rawCond == "track-end" }
            if let uri = snap.track?.uri, !uri.isEmpty && uri != startURI { return true }
            if rawCond == "track-end", let p = snap.player, p.state == "stopped" { return true }
            return false
        default: return false
        }
    }

    func finish(matched: Bool, snap: SpotifySnapshot) -> Never {
        let ms = elapsedMs(since: t0)
        if !matched {
            fail("timed out waiting for '\(rawCond)' after \(String(format: "%.1f", timeout))s",
                 code: ExitCode.unconfirmed, extra: [("condition", .str(rawCond)), ("ms", .int(ms))])
        }
        if jsonMode {
            emitEnvelope(snap: snap, ms: ms, extra: [("condition", .str(rawCond)), ("matched", .bool(true))])
        } else {
            say("Matched '\(rawCond)' (\(ms)ms)")
        }
        exit(ExitCode.ok)
    }

    if matches(startSnap) {
        finish(matched: true, snap: startSnap)
    }

    signal(SIGINT, SIG_IGN)
    signal(SIGTERM, SIG_IGN)
    let sigInt = DispatchSource.makeSignalSource(signal: SIGINT, queue: .main)
    let sigTerm = DispatchSource.makeSignalSource(signal: SIGTERM, queue: .main)
    sigInt.setEventHandler { exit(ExitCode.signal(SIGINT)) }
    sigTerm.setEventHandler { exit(ExitCode.signal(SIGTERM)) }
    sigInt.resume()
    sigTerm.resume()

    if timeout > 0 {
        let timer = DispatchSource.makeTimerSource(queue: .main)
        timer.schedule(deadline: .now() + timeout)
        timer.setEventHandler {
            finish(matched: false, snap: readSnapshot(allowNotRunning: true))
        }
        timer.resume()
        _ = timer
    }

    func recheck() {
        let snap = readSnapshot(allowNotRunning: true)
        if matches(snap) { finish(matched: true, snap: snap) }
    }

    let obs1 = DistributedNotificationCenter.default().addObserver(
        forName: SPOTIFY_NOTIFICATION, object: nil, queue: .main
    ) { _ in recheck() }
    let obs2 = NSWorkspace.shared.notificationCenter.addObserver(
        forName: NSWorkspace.didLaunchApplicationNotification, object: nil, queue: .main
    ) { _ in recheck() }
    let obs3 = NSWorkspace.shared.notificationCenter.addObserver(
        forName: NSWorkspace.didTerminateApplicationNotification, object: nil, queue: .main
    ) { _ in recheck() }
    _ = (obs1, obs2, obs3)

    vlog("waiting for '\(rawCond)'\(timeout > 0 ? " (timeout \(timeout)s)" : "")...")
    RunLoop.main.run()
}

func aliasEntryJSON(name: String, stored: String) -> JSON {
    let parsed = parseSpotifyTarget(stored, aliases: [:])
    let uri = parsed?.uri ?? stored
    let url = parsed?.canonicalURL ?? spotifyURItoHTTPS(uri)
    var fields: [(String, JSON)] = [
        ("name", .str(name)),
        ("uri", .str(uri)),
        ("url", url.map { .str($0) } ?? .null)
    ]
    if let orig = parsed?.originalURL {
        fields.append(("share_url", .str(orig)))
    }
    if let q = parsed?.query, !q.isEmpty {
        fields.append(("query", .str(q)))
        fields.append(("query_params", parsed!.queryParamsJSON))
    }
    return .obj(fields)
}

func cmdAlias(_ args: [String]) {
    helpTopic = "alias"
    let sub = args.first?.lowercased() ?? "list"
    let rest = args.isEmpty ? [] : Array(args.dropFirst())

    switch sub {
    case "list", "ls":
        guard rest.isEmpty else { fail("alias list takes no arguments", code: ExitCode.usage) }
        let map = loadAliases()
        let sorted = map.keys.sorted()
        if jsonMode {
            let items: [JSON] = sorted.map { aliasEntryJSON(name: $0, stored: map[$0] ?? "") }
            emit(.obj([
                ("success", .bool(true)),
                ("path", .str(aliasesFileURL().path)),
                ("aliases", .arr(items))
            ]))
            return
        }
        if sorted.isEmpty {
            say("No Spotify aliases configured (\(aliasesFileURL().path)).")
            return
        }
        for k in sorted {
            let stored = map[k] ?? ""
            if let parsed = parseSpotifyTarget(stored, aliases: [:]), let q = parsed.query, !q.isEmpty {
                say("\(paint(k, "1")) -> \(parsed.uri)  (share query preserved: ?\(q))")
            } else {
                say("\(paint(k, "1")) -> \(stored)")
            }
        }

    case "get":
        var wantURL = false
        var wantShareURL = false
        var key: String? = nil
        for a in rest {
            switch a {
            case "--url": wantURL = true
            case "--share-url", "--raw-url": wantShareURL = true
            case "--uri": break
            default:
                if a.hasPrefix("-") { fail("unknown option '\(a)' for alias get", code: ExitCode.usage) }
                if key == nil { key = a } else { fail("alias get takes one <name>", code: ExitCode.usage) }
            }
        }
        guard let k = key else { fail("alias get requires <name>", code: ExitCode.usage) }
        let map = loadAliases()
        guard let stored = map[k] ?? map[k.lowercased()] else {
            fail("alias '\(k)' not found", code: ExitCode.failed)
        }
        let parsed = parseSpotifyTarget(stored, aliases: [:])
        let uri = parsed?.uri ?? stored
        let url = parsed?.canonicalURL ?? spotifyURItoHTTPS(uri)
        if jsonMode {
            var fields: [(String, JSON)] = [
                ("success", .bool(true)),
                ("name", .str(k)),
                ("uri", .str(uri)),
                ("url", url.map { .str($0) } ?? .null)
            ]
            if let orig = parsed?.originalURL { fields.append(("share_url", .str(orig))) }
            if let q = parsed?.query, !q.isEmpty {
                fields.append(("query", .str(q)))
                fields.append(("query_params", parsed!.queryParamsJSON))
            }
            emit(.obj(fields))
        } else if wantShareURL {
            say(parsed?.shareURL ?? url ?? uri)
        } else if wantURL {
            say(url ?? uri)
        } else {
            say(uri)
        }

    case "set", "add":
        var stripQuery = false
        var pos: [String] = []
        for a in rest {
            if a == "--strip-query" { stripQuery = true }
            else if a.hasPrefix("-") { fail("unknown option '\(a)' for alias set", code: ExitCode.usage) }
            else { pos.append(a) }
        }
        guard pos.count == 2 else { fail("alias set requires <name> <uri|url>", code: ExitCode.usage) }
        let key = pos[0].trimmingCharacters(in: .whitespacesAndNewlines)
        guard !key.isEmpty, !key.hasPrefix("-") else { fail("invalid alias name '\(key)'", code: ExitCode.usage) }
        guard let parsed = parseSpotifyTarget(pos[1], aliases: [:]) else {
            fail("invalid Spotify URI or open.spotify.com URL: '\(pos[1])'", code: ExitCode.usage)
        }
        // Preserve full share URL when query params (like ?s= / ?pt= collaborative playlist tokens) are present
        let valueToStore: String = (!stripQuery && parsed.originalURL != nil) ? parsed.originalURL! : parsed.uri
        var map = loadAliases()
        map[key] = valueToStore
        saveAliases(map)
        if jsonMode {
            var fields: [(String, JSON)] = [
                ("success", .bool(true)),
                ("changed", .bool(true)),
                ("name", .str(key)),
                ("uri", .str(parsed.uri)),
                ("url", parsed.canonicalURL.map { .str($0) } ?? .null)
            ]
            if !stripQuery, let orig = parsed.originalURL {
                fields.append(("share_url", .str(orig)))
                if let q = parsed.query, !q.isEmpty {
                    fields.append(("query", .str(q)))
                    fields.append(("query_params", parsed.queryParamsJSON))
                }
            }
            emit(.obj(fields))
        } else if !stripQuery, let q = parsed.query, !q.isEmpty {
            say("Saved alias '\(key)' -> \(parsed.uri) (preserved share query ?\(q))")
        } else {
            say("Saved alias '\(key)' -> \(parsed.uri)")
        }

    case "rm", "remove", "del", "delete":
        guard rest.count == 1 else { fail("alias rm requires <name>", code: ExitCode.usage) }
        let key = rest[0]
        var map = loadAliases()
        guard map.removeValue(forKey: key) != nil else {
            fail("alias '\(key)' not found", code: ExitCode.failed)
        }
        saveAliases(map)
        if jsonMode {
            emit(.obj([("success", .bool(true)), ("changed", .bool(true)), ("removed", .str(key))]))
        } else {
            say("Removed alias '\(key)'")
        }

    default:
        fail("unknown alias subcommand '\(sub)' (expected: list, get, set, rm)", code: ExitCode.usage)
    }
}

func cmdHistory(_ args: [String]) {
    helpTopic = "history"
    var limit = 20
    var doRecord = false
    var doClear = false

    var i = 0
    while i < args.count {
        let a = args[i]
        switch a {
        case "-l", "--limit":
            i += 1
            guard i < args.count, let n = Int(args[i]), n >= 0 else {
                fail("--limit requires a non-negative integer", code: ExitCode.usage)
            }
            limit = n
        case "--record": doRecord = true
        case "--clear": doClear = true
        default:
            if a.hasPrefix("-") { fail("unknown option '\(a)'", code: ExitCode.usage) }
            fail("unexpected argument '\(a)'", code: ExitCode.usage)
        }
        i += 1
    }

    if doClear {
        try? FileManager.default.removeItem(at: historyFileURL())
        if jsonMode {
            emit(.obj([("success", .bool(true)), ("cleared", .bool(true)), ("path", .str(historyFileURL().path))]))
        } else {
            say("Cleared Spotify history (\(historyFileURL().path)).")
        }
        return
    }

    if doRecord {
        let snap = readSnapshot(allowNotRunning: false)
        guard let tr = snap.track else { fail("no current track to record", code: ExitCode.failed) }
        appendHistory(tr)
        if jsonMode {
            emit(.obj([("success", .bool(true)), ("recorded", .bool(true)), ("track", tr.json)]))
        } else {
            say("Recorded: \(tr.name) — \(tr.artist)")
        }
        return
    }

    let entries = loadHistory(limit: limit)
    if jsonMode {
        emit(.obj([
            ("success", .bool(true)),
            ("path", .str(historyFileURL().path)),
            ("count", .int(entries.count)),
            ("history", .arr(entries.map(\.json)))
        ]))
        return
    }
    if entries.isEmpty {
        say("No local playback history yet. Run 'spotify-tool watch --record-history' or 'spotify-tool history --record'.")
        return
    }
    for e in entries {
        say("\(paint(e.at, "2"))  \(paint(e.name, "1")) — \(e.artist) (\(e.album))  [\(e.uri)]")
    }
}

func cmdLaunch(_ args: [String]) {
    helpTopic = "launch"
    var background = false
    var timeout = 8.0
    var dryRun = false

    var i = 0
    while i < args.count {
        let a = args[i]
        switch a {
        case "-g", "--background": background = true
        case "-n", "--dry-run": dryRun = true
        case "-t", "--timeout":
            i += 1
            guard i < args.count, let t = Double(args[i]), t > 0 else {
                fail("--timeout requires a positive number of seconds", code: ExitCode.usage)
            }
            timeout = t
        default:
            if a.hasPrefix("-") { fail("unknown option '\(a)'", code: ExitCode.usage) }
            fail("unexpected argument '\(a)'", code: ExitCode.usage)
        }
        i += 1
    }

    let t0 = DispatchTime.now().uptimeNanoseconds
    if dryRun {
        let running = isSpotifyRunning()
        let ms = elapsedMs(since: t0)
        if jsonMode {
            emit(.obj([("success", .bool(true)), ("running", .bool(running)), ("changed", .bool(!running)), ("dry_run", .bool(true)), ("ms", .int(ms))]))
        } else {
            say(running ? "[dry-run] Spotify is already running." : "[dry-run] Would launch Spotify.app")
        }
        return
    }

    let launched = launchSpotifyIfNeeded(shouldLaunch: true, background: background, timeout: timeout)
    let snap = readSnapshot(allowNotRunning: false)
    let ms = elapsedMs(since: t0)
    if jsonMode {
        emitEnvelope(snap: snap, changed: launched, ms: ms)
    } else if launched {
        say("Launched Spotify (\(ms)ms)")
    } else {
        say("Spotify is already running.")
    }
}

func cmdQuit(_ args: [String]) {
    helpTopic = "quit"
    var timeout = 5.0
    var dryRun = false

    var i = 0
    while i < args.count {
        let a = args[i]
        switch a {
        case "-n", "--dry-run": dryRun = true
        case "-t", "--timeout":
            i += 1
            guard i < args.count, let t = Double(args[i]), t > 0 else {
                fail("--timeout requires a positive number of seconds", code: ExitCode.usage)
            }
            timeout = t
        default:
            if a.hasPrefix("-") { fail("unknown option '\(a)'", code: ExitCode.usage) }
            fail("unexpected argument '\(a)'", code: ExitCode.usage)
        }
        i += 1
    }

    let t0 = DispatchTime.now().uptimeNanoseconds
    if !isSpotifyRunning() {
        let ms = elapsedMs(since: t0)
        let snap = SpotifySnapshot(running: false, player: nil, track: nil)
        if jsonMode {
            emitEnvelope(snap: snap, changed: false, ms: ms)
        } else {
            say("Spotify is already not running.")
        }
        return
    }

    if dryRun {
        let snap = readSnapshot(allowNotRunning: true)
        let ms = elapsedMs(since: t0)
        if jsonMode {
            emitEnvelope(snap: snap, changed: true, dryRun: true, ms: ms)
        } else {
            say("[dry-run] Would quit Spotify.app")
        }
        return
    }

    execSpotifyCommand("quit")
    let res = waitForCondition(timeout: timeout) { !$0.running }
    let ms = elapsedMs(since: t0)
    if !res.confirmed {
        fail("Spotify did not quit within \(String(format: "%.1f", timeout))s",
             code: ExitCode.unconfirmed, extra: [("ms", .int(ms))])
    }

    if jsonMode {
        emitEnvelope(snap: res.snap, changed: true, ms: ms)
    } else {
        say("Quit Spotify (\(ms)ms)")
    }
}

// MARK: - Help Documentation

func printGlobalHelp() {
    print("""
\(TOOL_NAME) - native macOS Spotify playback CLI (local Apple Events, zero cloud APIs)

Usage:
  \(TOOL_NAME) <command> [options]

Commands:
  status     Live snapshot of player state, position, volume, modes, and current track
  track      Detailed current track metadata, URL/URI, artwork URL, --copy, --open (alias: now)
  play       Resume playback, or play a Spotify URI, open.spotify.com URL, or saved alias
  pause      Pause playback with read-back confirmation
  toggle     Toggle play/pause (alias: playpause)
  state      Read or set player state explicitly (playing|paused|toggle)
  next       Skip to next track with read-back verification
  prev       Previous track / restart current track (--restart, --force-prev)
  seek       Read or scrub player position (90, 1:30, 50%, +15, -10, start)
  volume     Read or set Spotify internal volume (0-100, +N, -N, mute, unmute, --fade)
  shuffle    Read or set shuffle mode (on|off|toggle)
  repeat     Read or set repeat mode (on|off|toggle)
  watch      Zero-CPU push event stream via DistributedNotificationCenter (NDJSON with -j)
  wait       Block until playing|paused|stopped|running|quit|track-change|track-end
  alias      Manage friendly URI/URL shortcuts in ~/.config/macos-gui/spotify_aliases.json
  history    Local capped NDJSON ring log of played tracks
  launch     Launch Spotify.app and wait until scriptable (alias: open)
  quit       Quit Spotify.app cleanly with exit read-back confirmation
  help       Show help for a command
  version    Show tool and suite version provenance

Global Options:
  -j, --json      Machine-readable single-line JSON on stdout (NDJSON for watch)
  -v, --verbose   Emit Apple Event timings and diagnostics to stderr
  -q, --quiet     Suppress non-essential stdout text
  -V, --version   Show tool and suite version provenance
  -h, --help      Show help (use '<command> --help' for subcommand details)

Exit Codes:
  0  Success / read-back confirmed
  1  Failed (Spotify not running/installed, Automation TCC denied, runtime error)
  2  Usage error (invalid URI, syntax, or unknown option)
  3  Refused (e.g. shuffle/repeat disabled in current playback context without --force)
  4  Unconfirmed / timed out (state never read back or wait timed out)

Examples:
  \(TOOL_NAME) status
  \(TOOL_NAME) status -f '{state_icon} {artist} - {name} [{position_fmt}/{duration_fmt}]'
  \(TOOL_NAME) track --copy artwork-hd
  \(TOOL_NAME) play "open.spotify.com/track/7IjFVDzHNxAAWoMwl2XRm5?si=abc" --launch
  \(TOOL_NAME) play 7IjFVDzHNxAAWoMwl2XRm5 in focus
  \(TOOL_NAME) play "3 in focus"
  \(TOOL_NAME) alias set collab "https://open.spotify.com/playlist/3pCz4zMeSm7yIU7fslKih1?s=token"
  \(TOOL_NAME) alias get collab --share-url
  \(TOOL_NAME) seek +15
  \(TOOL_NAME) volume 25 --fade 1.5
  \(TOOL_NAME) wait track-end && \(TOOL_NAME) pause   # stop after current song
  \(TOOL_NAME) watch -j --record-history

Cross-Tool Symbiosis (macos-gui):
  # Auto-pause Spotify when Bluetooth headphones disconnect
  bluetooth-tool watch -j | jq -r --unbuffered 'select(.event=="disconnected") | .device.name' | while read _; do \(TOOL_NAME) pause -q; done

  # Duck Spotify smoothly before recording audio with audio-tool, then restore
  \(TOOL_NAME) volume 15 --fade 1s && audio-tool record -d 10 -o take.wav && \(TOOL_NAME) volume 75 --fade 1s

  # Jump straight to the Space holding Spotify
  spaces-tool switch "$(spaces-tool windows --app Spotify -j | jq -r '.windows[0].space_index')"
""")
}

func printCommandHelp(_ cmd: String) {
    switch cmd {
    case "status":
        print("""
Usage: \(TOOL_NAME) status [options]

Displays the live synchronized player state, track metadata, progress bar,
volume, shuffle/repeat state, and Spotify version. Never launches Spotify
if it is not running (returns running:false with exit 0).

Options:
  -f, --format <tpl>   Custom output template using tokens:
                       {state}, {state_icon}, {name}, {artist}, {album}, {album_artist},
                       {position_fmt}, {duration_fmt}, {progress_pct}, {bar}, {volume},
                       {shuffling}, {repeating}, {uri}, {url}, {artwork_url}, {version}
  -j, --json           Output structured JSON
  -v, --verbose        Diagnostics on stderr
  -q, --quiet          Suppress stdout text

Examples:
  \(TOOL_NAME) status
  \(TOOL_NAME) status -j | jq '{state: .player.state, track: .track.name}'
  \(TOOL_NAME) status -f '{state_icon} {artist} — {name} ({position_fmt}/{duration_fmt})'
""")
    case "track", "now":
        print("""
Usage: \(TOOL_NAME) track [options]

Shows every track property exposed by Spotify.sdef (title, artist, album,
album artist, disc/track number, duration, URI, canonical open.spotify.com URL,
artwork URL, played count, starred, popularity).

Options:
  -f, --format <tpl>      Custom output template (same tokens as 'status', plus {artwork_url_hd})
  -c, --copy [field]      Copy to clipboard: url (default), uri, title, artwork, or artwork-hd
  --open [field]          Open in macOS default handler: url (default), uri, artwork, or artwork-hd
  -j, --json              Output structured JSON
  -v, --verbose           Diagnostics on stderr
  -q, --quiet             Suppress stdout text

Examples:
  \(TOOL_NAME) track
  \(TOOL_NAME) track --copy url
  \(TOOL_NAME) track --open artwork-hd
  \(TOOL_NAME) track -j | jq -r '.track.artwork_url_hd'
""")
    case "play":
        print("""
Usage: \(TOOL_NAME) play [uri|url|alias] [options]
       \(TOOL_NAME) play <track|N> in <playlist|album|alias> [options]
       \(TOOL_NAME) play "<track|N> in <playlist|album|alias>" [options]

Resumes playback when called with no target, or plays any track, album,
playlist, artist, episode, or show URI, open.spotify.com URL (with or without
https:// and query params like ?si=/?s=/?pt=), <type>:<id> shorthand, or alias.

Supports targeted context playback by track URI/URL/bare-22-char-ID OR by
1-based track index (e.g. '3 in focus', 'track 3 in <album>', or '--index 3').

Options:
  --in, --context <uri>   Play the track or index inside a playlist/album URI, URL, or alias
  -i, --index <N>         Play 1-based track #N inside the context (1..500)
  --type <kind>           Interpret a bare 22-char Spotify ID as track|album|playlist|artist|episode|show
  --keep-shuffle          Do not temporarily disable shuffle during --index stepping
  --launch                Launch Spotify.app in background if not currently running
  -t, --timeout <sec>     Read-back timeout in seconds (default: 4.0)
  -n, --dry-run           Validate URI/alias/index and preview without sending Apple Events
  -j, --json              Output transaction result as JSON

Examples:
  \(TOOL_NAME) play
  \(TOOL_NAME) play "open.spotify.com/playlist/3pCz4zMeSm7yIU7fslKih1?s=abc123"
  \(TOOL_NAME) play 7IjFVDzHNxAAWoMwl2XRm5 in focus
  \(TOOL_NAME) play "3 in focus"
  \(TOOL_NAME) play focus --index 3 --dry-run -j
  \(TOOL_NAME) play spotify:track:7IjFVDzHNxAAWoMwl2XRm5 --in spotify:playlist:3pCz4zMeSm7yIU7fslKih1
""")
    case "pause":
        print("""
Usage: \(TOOL_NAME) pause [options]

Pauses playback and verifies via read-back (changed:false if already paused).

Options:
  -t, --timeout <sec>     Read-back timeout in seconds (default: 3.0)
  -n, --dry-run           Preview without pausing
  -j, --json              Output transaction result as JSON
""")
    case "toggle", "playpause":
        print("""
Usage: \(TOOL_NAME) toggle [options]

Toggles between playing and paused (sdef: playpause) and verifies the new state.

Options:
  --launch                Launch Spotify.app if not running
  -t, --timeout <sec>     Read-back timeout in seconds (default: 3.0)
  -n, --dry-run           Preview without toggling
  -j, --json              Output transaction result as JSON
""")
    case "state":
        print("""
Usage: \(TOOL_NAME) state [playing|paused|play|pause|toggle] [options]

Reads or sets the player state with exact 1:1 state names ('playing' / 'paused'),
ideal for automation hooks and controls.json read-back loops.

Options:
  --launch                Launch Spotify.app if not running (when setting to playing)
  -t, --timeout <sec>     Read-back timeout in seconds
  -n, --dry-run           Preview without modifying state
  -j, --json              Output structured JSON
""")
    case "next":
        print("""
Usage: \(TOOL_NAME) next [options]

Skips to the next track (sdef: next track) and reads back the new track metadata.

Options:
  -t, --timeout <sec>     Read-back timeout in seconds (default: 4.0)
  -n, --dry-run           Preview without skipping
  -j, --json              Output transaction result as JSON
""")
    case "prev", "previous":
        print("""
Usage: \(TOOL_NAME) prev [options]

Skips to the previous track or restarts the current track (sdef: previous track).

Options:
  --restart               Always restart the current track from 0:00 (never skips back)
  -f, --force-prev        Always skip to the previous track (double-taps if position > 3s)
  -t, --timeout <sec>     Read-back timeout in seconds (default: 4.0)
  -n, --dry-run           Preview without acting
  -j, --json              Output transaction result as JSON
""")
    case "seek":
        print("""
Usage: \(TOOL_NAME) seek [position] [options]

Reads or sets Spotify's player position (sdef: player position).

Position forms:
  <seconds>               Absolute seconds (e.g. 90, 42.5)
  mm:ss | hh:mm:ss        Timestamp (e.g. 1:30, 0:45, 1:05:00)
  <N>%                    Percentage of track duration (e.g. 50%, 75%)
  +<delta> | -<delta>     Relative jump in seconds, mm:ss, or % (e.g. +15, -10, +1:00, -10%)
  start | half            Jump to 0:00 or 50%

Options:
  -t, --timeout <sec>     Read-back timeout in seconds (default: 3.0)
  -n, --dry-run           Preview computed target position without seeking
  -j, --json              Output structured JSON

Examples:
  \(TOOL_NAME) seek
  \(TOOL_NAME) seek 1:30
  \(TOOL_NAME) seek +15
  \(TOOL_NAME) seek -10
  \(TOOL_NAME) seek 50%
""")
    case "volume", "vol":
        print("""
Usage: \(TOOL_NAME) volume [level] [options]

Reads or sets Spotify's internal sound volume (0..100), completely independent
of macOS's system output volume (use audio-tool for hardware/system volume).

Level forms:
  0..100                  Absolute percentage
  +N | -N                 Relative adjustment (e.g. +10, -15)
  mute                    Set to 0 and save prior volume in state file
  unmute                  Restore previously saved pre-mute volume
  toggle-mute             Toggle between 0 and saved volume

Options:
  --fade <dur>            Smoothly ramp volume over duration (e.g. 1.5, 500ms, 2s)
  -t, --timeout <sec>     Read-back timeout in seconds (default: 3.0)
  -n, --dry-run           Preview without changing volume
  -j, --json              Output structured JSON

Examples:
  \(TOOL_NAME) volume
  \(TOOL_NAME) volume 65
  \(TOOL_NAME) volume -10
  \(TOOL_NAME) volume 15 --fade 1.5
  \(TOOL_NAME) volume toggle-mute
""")
    case "shuffle":
        print("""
Usage: \(TOOL_NAME) shuffle [on|off|toggle] [options]

Reads or sets Spotify's shuffling state (sdef: shuffling / shuffling enabled).
Exits 3 (Refused) when shuffling is disabled in the current playback context
unless --force is supplied.

Options:
  --force                 Attempt change even if shuffling_enabled reports false
  -t, --timeout <sec>     Read-back timeout in seconds (default: 3.0)
  -n, --dry-run           Preview without modifying
  -j, --json              Output structured JSON
""")
    case "repeat":
        print("""
Usage: \(TOOL_NAME) repeat [on|off|toggle] [options]

Reads or sets Spotify's repeating state (sdef: repeating / repeating enabled).
Note: Spotify.sdef only exposes boolean repeating (not repeat-one vs repeat-all).
Exits 3 (Refused) when repeating is disabled in the current context unless --force.

Options:
  --force                 Attempt change even if repeating_enabled reports false
  -t, --timeout <sec>     Read-back timeout in seconds (default: 3.0)
  -n, --dry-run           Preview without modifying
  -j, --json              Output structured JSON
""")
    case "watch":
        print("""
Usage: \(TOOL_NAME) watch [options]

Zero-CPU live stream of Spotify playback events using DistributedNotificationCenter
(com.spotify.client.PlaybackStateChanged) plus app launch/quit notifications.
Line-buffered stdout; exits 0 cleanly on Ctrl-C.

Options:
  --initial               Emit the current state immediately on startup
  --record-history        Append each new track to ~/.local/state/macos-gui/spotify_history.ndjson
  -f, --format <tpl>      Format each event with a template string (ideal for status bars/OBS)
  -j, --json              Emit line-delimited JSON (NDJSON)
  -v, --verbose           Diagnostics on stderr

Examples:
  \(TOOL_NAME) watch -j --initial
  \(TOOL_NAME) watch --initial -f '{state_icon} {artist} - {name}'
  \(TOOL_NAME) watch --record-history -j
""")
    case "wait":
        print("""
Usage: \(TOOL_NAME) wait <condition> [options]

Blocks using push notifications until a playback condition becomes true.
Exits 0 on match, 4 on timeout.

Conditions:
  playing | paused | stopped   Wait for player state
  running | quit               Wait for Spotify app lifecycle
  track-change                 Wait until the current track URI changes
  track-end                    Wait until the current track changes or stops

Options:
  -t, --timeout <dur>          Maximum time to wait (e.g. 30s, 5m); default waits indefinitely
  -j, --json                   Output matched snapshot as JSON

Examples:
  \(TOOL_NAME) wait track-end && \(TOOL_NAME) pause
  \(TOOL_NAME) wait playing -t 60s -j
""")
    case "alias":
        print("""
Usage: \(TOOL_NAME) alias <list|get|set|rm> [args]

Manages friendly shorthand names for Spotify URIs and open.spotify.com URLs
in ~/.config/macos-gui/spotify_aliases.json. When a URL contains query params
(such as collaborative playlist ?s= or ?pt= invite tokens), the full share URL
is preserved alongside the normalized spotify: URI unless --strip-query is passed.

Subcommands:
  list                                  List all saved aliases
  get <name> [--uri|--url|--share-url]  Print URI, canonical URL, or preserved share URL
  set <name> <uri|url> [--strip-query]  Save or update an alias (preserves query params)
  rm <name>                             Delete an alias

Examples:
  \(TOOL_NAME) alias set collab "https://open.spotify.com/playlist/3pCz4zMeSm7yIU7fslKih1?s=editToken"
  \(TOOL_NAME) alias get collab --share-url
  \(TOOL_NAME) alias list -j
  \(TOOL_NAME) play collab
""")
    case "history":
        print("""
Usage: \(TOOL_NAME) history [options]

Reads or manages the local capped ring log of played tracks in
~/.local/state/macos-gui/spotify_history.ndjson (max 500 entries, strictly local).

Options:
  -l, --limit <N>         Show last N entries (default: 20; 0 = all)
  --record                Record the currently playing track into history now
  --clear                 Clear local history file
  -j, --json              Output structured JSON
""")
    case "launch", "open":
        print("""
Usage: \(TOOL_NAME) launch [options]

Launches Spotify.app if not running and confirms it responds to Apple Events.

Options:
  -g, --background        Launch without bringing Spotify to the foreground
  -t, --timeout <sec>     Startup read-back timeout in seconds (default: 8.0)
  -n, --dry-run           Preview without launching
  -j, --json              Output structured JSON
""")
    case "quit":
        print("""
Usage: \(TOOL_NAME) quit [options]

Cleanly quits Spotify.app via Apple Events (Standard Suite 'quit') and verifies
the process exits (changed:false if already not running).

Options:
  -t, --timeout <sec>     Exit confirmation timeout in seconds (default: 5.0)
  -n, --dry-run           Preview without quitting
  -j, --json              Output structured JSON
""")
    default:
        printGlobalHelp()
    }
}

// MARK: - Main Entrypoint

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

    case "status":
        cmdStatus(rest)
    case "track", "now":
        cmdTrack(rest)
    case "play":
        cmdPlay(rest)
    case "pause":
        cmdPause(rest)
    case "toggle", "playpause":
        cmdToggle(rest)
    case "state":
        cmdState(rest)
    case "next":
        cmdNext(rest)
    case "prev", "previous":
        cmdPrev(rest)
    case "seek", "pos", "position":
        cmdSeek(rest)
    case "volume", "vol":
        cmdVolume(rest)
    case "shuffle":
        cmdShuffle(rest)
    case "repeat":
        cmdRepeat(rest)
    case "watch":
        cmdWatch(rest)
    case "wait":
        cmdWait(rest)
    case "alias", "aliases":
        cmdAlias(rest)
    case "history":
        cmdHistory(rest)
    case "launch", "open":
        cmdLaunch(rest)
    case "quit":
        cmdQuit(rest)

    default:
        if cmd.hasPrefix("-") {
            fail("unknown option '\(cmd)'", code: ExitCode.usage)
        }
        fail("unknown command '\(cmd)'. Available: status, track, play, pause, toggle, state, next, prev, seek, volume, shuffle, repeat, watch, wait, alias, history, launch, quit, help", code: ExitCode.usage)
    }
}

main()
