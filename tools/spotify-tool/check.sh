#!/bin/zsh -f
# check.sh - regression & contract suite for spotify-tool.
# Exercises CLI flags, exit codes, strict JSON/jq contracts, URI/URL normalization,
# alias & history persistence in isolated XDG temp dirs, controls.json schema validation,
# and non-destructive read-only / dry-run transactions without disturbing live playback.

set -u

HERE=${0:A:h}
REPO_DIR="${HERE:h:h}"
BIN="$HERE/spotify-tool"
SRC="$HERE/spotify-tool.swift"
PLIST="$HERE/Info.plist"
CONTROLS="$HERE/controls.json"

if [[ ! -x "$BIN" || "$SRC" -nt "$BIN" || "$PLIST" -nt "$BIN" ]]; then
    print "Compiling spotify-tool..."
    SUITE_VER="$(tr -d '[:space:]' < "$REPO_DIR/VERSION" 2>/dev/null || print 0.0.0-dev)"
    GIT_SHA="$(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || print unknown)"
    BUILD_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    BI="/tmp/spotify-check-build-info.$$.json"
    printf '{"suite_version":"%s","commit":"%s","dirty":true,"built_at":"%s"}\n' "$SUITE_VER" "$GIT_SHA" "$BUILD_UTC" > "$BI"
    swiftc -module-cache-path /tmp/mcache -O "$SRC" -o "$BIN" \
        -Xlinker -sectcreate -Xlinker __TEXT -Xlinker __info_plist -Xlinker "$PLIST" \
        -Xlinker -sectcreate -Xlinker __TEXT -Xlinker __build_info -Xlinker "$BI" || { rm -f "$BI"; exit 1; }
    rm -f "$BI"
fi

TMP_DIR=$(mktemp -d "${${TMPDIR:-/tmp}%/}/spotify-check.XXXXXX") || exit 1
cleanup() { rm -rf "$TMP_DIR" 2>/dev/null; }
trap cleanup EXIT INT TERM

export XDG_CONFIG_HOME="$TMP_DIR/config"
export XDG_STATE_HOME="$TMP_DIR/state"
mkdir -p "$XDG_CONFIG_HOME" "$XDG_STATE_HOME"

print "Running regression suite for spotify-tool..."

PASSED=0
FAILED=0

assert_exit() {
    local expected="$1"
    local desc="$2"
    shift 2
    local code=0
    "$@" >/dev/null 2>&1 || code=$?
    if [[ $code -eq $expected ]]; then
        print "  ✅ $desc (exit $code)"
        PASSED=$(( PASSED + 1 ))
    else
        print "  ❌ $desc (expected $expected, got $code)"
        FAILED=$(( FAILED + 1 ))
    fi
}

assert_json_expr() {
    local expected_exit="$1"
    local py_check="$2"
    local desc="$3"
    shift 3
    local out code=0
    out="$("$@" 2>/dev/null)" || code=$?
    if [[ $code -ne $expected_exit ]]; then
        print "  ❌ $desc (exit: expected $expected_exit, got $code; output: ${out[1,180]})"
        FAILED=$(( FAILED + 1 ))
        return
    fi
    if python3 -c "import json,sys; d=json.loads(sys.stdin.read()); assert ($py_check), f'failed assertion on {d}'" <<< "$out" 2>/dev/null; then
        print "  ✅ $desc"
        PASSED=$(( PASSED + 1 ))
    else
        print "  ❌ $desc (JSON check failed; output: ${out[1,180]})"
        FAILED=$(( FAILED + 1 ))
    fi
}

# 1. Version & Help
assert_exit 0 "Version (-V)" "$BIN" -V
assert_exit 0 "Version (--version)" "$BIN" --version
assert_exit 0 "Version (version)" "$BIN" version
assert_json_expr 0 "d['name']=='spotify-tool' and 'version' in d and d['suite']=='macos-gui' and 'suite_version' in d and 'commit' in d" "Version JSON (-V -j)" "$BIN" -V -j
assert_exit 0 "Help (-h)" "$BIN" -h
assert_exit 0 "Help (--help)" "$BIN" --help
assert_exit 0 "Help command" "$BIN" help
for sub in status track play pause toggle state next prev seek volume shuffle repeat watch wait alias history launch quit; do
    assert_exit 0 "Subcommand help ($sub --help)" "$BIN" "$sub" --help
    assert_exit 0 "Subcommand help (help $sub)" "$BIN" help "$sub"
done

# 2. Usage errors & JSON error contract
assert_exit 2 "No arguments" "$BIN"
assert_exit 2 "Unknown command" "$BIN" bogus-cmd
assert_exit 2 "Unknown option" "$BIN" --no-such-flag
assert_json_expr 2 "d['success'] is False and d['code']==2 and 'error' in d" "JSON error on unknown command" "$BIN" bogus-cmd -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on invalid URI" "$BIN" play "not-a-uri" -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on --in without URI" "$BIN" play --in spotify:playlist:3pCz4zMeSm7yIU7fslKih1 -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on invalid state" "$BIN" state bogus -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on prev --restart --force-prev conflict" "$BIN" prev --restart --force-prev -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on wait missing condition" "$BIN" wait -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on wait bad condition" "$BIN" wait bogus -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on bad --timeout" "$BIN" play --timeout -2 -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on alias set bad URL" "$BIN" alias set bad "https://example.com/nope" -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on track bad --copy field" "$BIN" track --copy bogus -j

# 3. Alias CRUD & URL -> URI normalization (isolated XDG_CONFIG_HOME)
assert_json_expr 0 "d['success'] is True and d['aliases']==[]" "alias list empty initially" "$BIN" alias list -j
assert_json_expr 0 "d['success'] is True and d['uri']=='spotify:track:7IjFVDzHNxAAWoMwl2XRm5' and d['url']=='https://open.spotify.com/track/7IjFVDzHNxAAWoMwl2XRm5'" \
    "alias set normalizes open.spotify.com URL with query params" \
    "$BIN" alias set redeyes "https://open.spotify.com/track/7IjFVDzHNxAAWoMwl2XRm5?si=abc123" -j
assert_json_expr 0 "d['success'] is True and d['uri']=='spotify:playlist:3pCz4zMeSm7yIU7fslKih1'" \
    "alias set normalizes intl-prefixed playlist URL" \
    "$BIN" alias set focus "https://open.spotify.com/intl-es/playlist/3pCz4zMeSm7yIU7fslKih1?si=xyz" -j
assert_json_expr 0 "d['success'] is True and len(d['aliases'])==2" "alias list returns 2 entries" "$BIN" alias list -j
assert_json_expr 0 "d['success'] is True and d['uri']=='spotify:track:7IjFVDzHNxAAWoMwl2XRm5'" "alias get resolves saved alias" "$BIN" alias get redeyes -j
assert_json_expr 1 "d['success'] is False and d['code']==1" "alias get nonexistent fails (exit 1)" "$BIN" alias get nope -j

# 4. Dry-run URI, context, bare ID, index & query-param preservation (non-destructive)
assert_json_expr 0 "d['success'] is True and d['dry_run'] is True and d['target_uri']=='spotify:track:7IjFVDzHNxAAWoMwl2XRm5'" \
    "play alias --dry-run resolves alias" "$BIN" play redeyes --dry-run -j
assert_json_expr 0 "d['success'] is True and d['dry_run'] is True and d['target_uri']=='spotify:track:7IjFVDzHNxAAWoMwl2XRm5' and d['context_uri']=='spotify:playlist:3pCz4zMeSm7yIU7fslKih1'" \
    "play track --in context --dry-run resolves both" "$BIN" play redeyes --in focus --dry-run -j
assert_json_expr 0 "d['success'] is True and d['dry_run'] is True and d['target_uri']=='spotify:track:7IjFVDzHNxAAWoMwl2XRm5' and d['context_uri']=='spotify:playlist:3pCz4zMeSm7yIU7fslKih1'" \
    "play '<track> in <context>' --dry-run single-value form" "$BIN" play "redeyes in focus" --dry-run -j
assert_json_expr 0 "d['success'] is True and d['dry_run'] is True and d['target_uri']=='spotify:track:7IjFVDzHNxAAWoMwl2XRm5' and d['context_uri']=='spotify:playlist:3pCz4zMeSm7yIU7fslKih1'" \
    "play unquoted <bare-track-id> in <context> --dry-run" "$BIN" play 7IjFVDzHNxAAWoMwl2XRm5 in focus --dry-run -j
assert_json_expr 0 "d['success'] is True and d['dry_run'] is True and d['target_index']==3 and d['steps_to_skip']==2 and d['context_uri']=='spotify:playlist:3pCz4zMeSm7yIU7fslKih1'" \
    "play '<N> in <context>' --dry-run (voice/single-value index)" "$BIN" play "3 in focus" --dry-run -j
assert_json_expr 0 "d['success'] is True and d['dry_run'] is True and d['target_index']==4 and d['steps_to_skip']==3 and d['context_uri']=='spotify:playlist:3pCz4zMeSm7yIU7fslKih1'" \
    "play unquoted <N> in <context> --dry-run" "$BIN" play 4 in focus --dry-run -j
assert_json_expr 0 "d['success'] is True and d['dry_run'] is True and d['target_index']==2 and d['context_uri']=='spotify:playlist:3pCz4zMeSm7yIU7fslKih1'" \
    "play 'track <N> in <context>' --dry-run" "$BIN" play "track 2 in focus" --dry-run -j
assert_json_expr 0 "d['success'] is True and d['dry_run'] is True and d['target_index']==5 and d['context_uri']=='spotify:playlist:3pCz4zMeSm7yIU7fslKih1'" \
    "play <context> --index <N> --dry-run" "$BIN" play focus --index 5 --dry-run -j
assert_json_expr 0 "d['success'] is True and d['dry_run'] is True and d['target_uri']=='spotify:playlist:3pCz4zMeSm7yIU7fslKih1' and d['query_params'].get('s')=='collabToken' and d['query_params'].get('pt')=='abc'" \
    "play schemeless open.spotify.com URL preserves ?s= & ?pt= params" \
    "$BIN" play "open.spotify.com/playlist/3pCz4zMeSm7yIU7fslKih1?s=collabToken&pt=abc" --dry-run -j
assert_json_expr 0 "d['success'] is True and d['dry_run'] is True and d['target_uri']=='spotify:track:7IjFVDzHNxAAWoMwl2XRm5' and d['query_params'].get('si')=='q99'" \
    "play spotify: URI with trailing ?si= query parses cleanly" \
    "$BIN" play "spotify:track:7IjFVDzHNxAAWoMwl2XRm5?si=q99" --dry-run -j
assert_json_expr 0 "d['success'] is True and d['uri']=='spotify:playlist:3pCz4zMeSm7yIU7fslKih1' and d['share_url'].endswith('?s=editPerm') and d['query_params']['s']=='editPerm'" \
    "alias set preserves collaborative ?s= share_url alongside normalized uri" \
    "$BIN" alias set collab "https://open.spotify.com/playlist/3pCz4zMeSm7yIU7fslKih1?s=editPerm" -j
assert_json_expr 0 "d['success'] is True and d['share_url'].endswith('?s=editPerm')" \
    "alias get returns preserved share_url" "$BIN" alias get collab -j
assert_exit 0 "alias get --share-url prints preserved URL" "$BIN" alias get collab --share-url
assert_json_expr 0 "d['success'] is True and d['removed']=='collab'" "alias rm deletes collab" "$BIN" alias rm collab -j
assert_json_expr 0 "d['success'] is True and d['removed']=='focus'" "alias rm deletes entry" "$BIN" alias rm focus -j

# 5. History empty & clear (isolated XDG_STATE_HOME)
assert_json_expr 0 "d['success'] is True and d['count']==0 and d['history']==[]" "history empty initially" "$BIN" history -j
assert_json_expr 0 "d['success'] is True and d['cleared'] is True" "history --clear works" "$BIN" history --clear -j

# 6. Read-only live status/track checks (never launches Spotify; gracefully handles sandbox or stopped Spotify)
STATUS_OUT=""
STATUS_CODE=0
STATUS_OUT="$("$BIN" status -j 2>/dev/null)" || STATUS_CODE=$?
if [[ $STATUS_CODE -eq 0 ]]; then
    if python3 -c "import json,sys; d=json.loads(sys.stdin.read()); assert d['success'] is True and isinstance(d['running'], bool) and 'player' in d and 'track' in d" <<< "$STATUS_OUT" 2>/dev/null; then
        print "  ✅ status -j live envelope valid"
        PASSED=$(( PASSED + 1 ))
    else
        print "  ❌ status -j envelope invalid: ${STATUS_OUT[1,180]}"
        FAILED=$(( FAILED + 1 ))
    fi
else
    # Inside restricted sandbox Apple Events may be denied with exit 1 JSON error
    if python3 -c "import json,sys; d=json.loads(sys.stdin.read()); assert d['success'] is False and d['code']==1 and 'error' in d" <<< "$STATUS_OUT" 2>/dev/null; then
        print "  ✅ status -j structured error when Apple Events restricted"
        PASSED=$(( PASSED + 1 ))
    else
        print "  ❌ status -j unexpected failure (exit $STATUS_CODE): ${STATUS_OUT[1,180]}"
        FAILED=$(( FAILED + 1 ))
    fi
fi

# 7. controls.json schema & complete Spotify.sdef coverage validation
if python3 - "$CONTROLS" <<'PY'
import json, re, sys
with open(sys.argv[1]) as f:
    manifest = json.load(f)
assert manifest.get("tool") == "spotify-tool", "tool must be spotify-tool"
ctrls = manifest.get("controls", [])
assert len(ctrls) >= 35, f"expected full sdef control coverage, got {len(ctrls)}"
names = set()
valid_val_re = re.compile(r"^(on-off|percent|number|path|text|enum:[a-z0-9|_-]+)$")
name_re = re.compile(r"^[a-z0-9-]+$")
for c in ctrls:
    n = c["name"]
    assert name_re.match(n), f"invalid control name: {n}"
    assert n not in names, f"duplicate control name: {n}"
    names.add(n)
    assert isinstance(c.get("says"), str) and c["says"].strip(), f"missing says on {n}"
    has_do = "do" in c
    has_get = "get" in c
    assert has_do ^ has_get, f"{n} must define either 'do' or 'get'"
    if has_do:
        assert isinstance(c["do"], list) and "-j" in c["do"], f"{n} do must include -j"
        if any("{value}" in x for x in c["do"]):
            assert valid_val_re.match(c.get("value", "")), f"{n} invalid value kind: {c.get('value')}"
            assert isinstance(c.get("values"), str) and c["values"].strip(), f"{n} value-taking do needs values"
    if "fragile" in c:
        assert isinstance(c["fragile"], str) and c["fragile"].strip() and "\n" not in c["fragile"], f"{n} fragile must be one line"
    if has_get:
        assert isinstance(c["get"], list) and "-j" in c["get"], f"{n} get must include -j"
        assert isinstance(c.get("read"), str) and c["read"], f"{n} missing read path"
    if "set" in c:
        assert has_get, f"{n} set requires get"
        assert any("{value}" in x for x in c["set"]), f"{n} set must include {{value}}"
        assert valid_val_re.match(c.get("value", "")), f"{n} invalid value kind: {c.get('value')}"

# Verify every Spotify.sdef property & command is explicitly represented
required = {
    "spotify-state", "spotify-volume", "spotify-position",
    "spotify-shuffle", "spotify-shuffling-enabled",
    "spotify-repeat", "spotify-repeating-enabled",
    "spotify-play-uri", "spotify-play", "spotify-pause", "spotify-toggle",
    "spotify-next", "spotify-prev", "spotify-restart", "spotify-quit", "spotify-launch",
    "spotify-app-name", "spotify-app-version", "spotify-frontmost", "spotify-running",
    "spotify-track", "spotify-track-id", "spotify-track-spotify-url", "spotify-track-url",
    "spotify-track-name", "spotify-track-artist", "spotify-track-album", "spotify-track-album-artist",
    "spotify-track-duration-ms", "spotify-track-duration", "spotify-track-number",
    "spotify-disc-number", "spotify-played-count", "spotify-starred", "spotify-popularity",
    "spotify-artwork-url", "spotify-aliases", "spotify-history"
}
missing = required - names
assert not missing, f"missing controls for sdef surface: {sorted(missing)}"

# A context or alias never reads back as track.uri: play-uri is a value-taking do, play's read-back stands.
play_uri = next(c for c in ctrls if c["name"] == "spotify-play-uri")
assert play_uri.get("do") == ["play", "{value}", "-j"] and play_uri.get("value") == "text", "spotify-play-uri must be do: play {value} -j"
assert not {"get", "read", "set", "settle"} & set(play_uri), "spotify-play-uri must not read back track.uri"
PY
then
    print "  ✅ controls.json schema & 100% Spotify.sdef coverage valid"
    PASSED=$(( PASSED + 1 ))
else
    print "  ❌ controls.json schema/coverage check failed"
    FAILED=$(( FAILED + 1 ))
fi

# 8. jq compatibility check (if jq is installed)
if (( $+commands[jq] )); then
    if "$BIN" -V -j | jq -e '.name == "spotify-tool" and .suite == "macos-gui"' >/dev/null 2>&1; then
        print "  ✅ jq pipeline compatibility (-V -j | jq)"
        PASSED=$(( PASSED + 1 ))
    else
        print "  ❌ jq pipeline compatibility failed"
        FAILED=$(( FAILED + 1 ))
    fi
fi

print "\nSuite finished: $PASSED passed, $FAILED failed."
[[ $FAILED -eq 0 ]]
