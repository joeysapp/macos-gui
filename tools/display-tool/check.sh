#!/bin/zsh -f
# check.sh - regression & contract suite for display-tool.

set -u

HERE=${0:A:h}
REPO_DIR="${HERE:h:h}"
BIN="$HERE/display-tool"
SRC="$HERE/display-tool.swift"
CONTROLS="$HERE/controls.json"

if [[ ! -x "$BIN" || "$SRC" -nt "$BIN" ]]; then
    print "Compiling display-tool..."
    SUITE_VER="$(tr -d '[:space:]' < "$REPO_DIR/VERSION" 2>/dev/null || print 0.0.0-dev)"
    GIT_SHA="$(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || print unknown)"
    BUILD_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    BI="/tmp/display-check-build-info.$$.json"
    printf '{"suite_version":"%s","commit":"%s","dirty":true,"built_at":"%s"}\n' "$SUITE_VER" "$GIT_SHA" "$BUILD_UTC" > "$BI"
    swiftc -module-cache-path /tmp/mcache -O "$SRC" -o "$BIN" \
        -Xlinker -sectcreate -Xlinker __TEXT -Xlinker __build_info -Xlinker "$BI" || { rm -f "$BI"; exit 1; }
    rm -f "$BI"
fi

print "Running regression suite for display-tool..."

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
    if python3 -c "import json,sys; d=json.loads(sys.stdin.read()); assert ($py_check)" <<< "$out" 2>/dev/null; then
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
assert_json_expr 0 "d['name']=='display-tool' and 'suite_version' in d and d['suite']=='macos-gui'" "Version JSON (-V -j)" "$BIN" -V -j
assert_exit 0 "Help (-h)" "$BIN" -h
assert_exit 0 "Help (--help)" "$BIN" --help
for sub in list mirror extend toggle resolutions resolution watch; do
    assert_exit 0 "Subcommand help ($sub --help)" "$BIN" "$sub" --help
    assert_exit 0 "Subcommand help (help $sub)" "$BIN" help "$sub"
done

# 2. Usage Errors & Conflicts
assert_exit 2 "No arguments" "$BIN"
assert_exit 2 "Unknown command" "$BIN" bogus
assert_exit 2 "Unknown option" "$BIN" --invalid
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on unknown command" "$BIN" bogus -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on bad resolution" "$BIN" resolution 0 notares -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on missing resolution arg" "$BIN" resolution -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on --hidpi + --lodpi conflict" "$BIN" resolutions 0 --hidpi --lodpi -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on --builtin + --external conflict" "$BIN" list --builtin --external -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on invalid regex" "$BIN" list "[unclosed" --regex -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on invalid /regex/" "$BIN" list "/[unclosed/" -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on bad inline @Hz" "$BIN" resolution 0 1920x1080@abc -j

# 3. Live read-only queries & geometry interop fields
assert_exit 0 "list (human)" "$BIN" list
assert_json_expr 0 "isinstance(d, list) and len(d)>=1 and all(k in d[0] for k in ('uuid','isMirrored','frame','visible_frame','scale','hidpi','rotation'))" "list -j geometry & interop fields" "$BIN" list -j
assert_json_expr 0 "isinstance(d, list) and len(d)>=1 and d[0]['isMain'] is True" "list main keyword filter" "$BIN" list main -j
assert_json_expr 0 "isinstance(d, list) and len(d)>=1" "list '*' wildcard filter" "$BIN" list "*" -j
assert_json_expr 0 "isinstance(d, list) and len(d)>=1" "list regex (/.*/) filter" "$BIN" list "/.*/" -j
assert_json_expr 0 "isinstance(d, list)" "list --external filter" "$BIN" list --external -j
assert_json_expr 0 "isinstance(d, list)" "list --mirrored filter" "$BIN" list --mirrored -j

# 4. Resolutions & dry-run resolution parsing
assert_json_expr 0 "'display' in d and 'count' in d and isinstance(d['modes'], list) and len(d['modes'])>=1 and all(k in d['modes'][0] for k in ('hidpi','scale','current'))" "resolutions 0 -j structure" "$BIN" resolutions 0 -j
assert_json_expr 0 "len(d['modes'])>=1 and all(m['current'] is True for m in d['modes'])" "resolutions 0 --current -j" "$BIN" resolutions 0 --current -j
assert_json_expr 1 "d['success'] is False and d['code']==1" "Nonexistent display error" "$BIN" resolutions "NO_SUCH_DISPLAY_XYZ" -j

CUR_RES="$(python3 -c 'import json,sys; d=json.loads(sys.stdin.read())[0]; print(str(d["logicalWidth"])+"x"+str(d["logicalHeight"]))' <<< "$("$BIN" list -j 2>/dev/null)" 2>/dev/null)"
CUR_HZ="$(python3 -c 'import json,sys; d=json.loads(sys.stdin.read())[0]; print(int(round(d["refreshRate"])))' <<< "$("$BIN" list -j 2>/dev/null)" 2>/dev/null)"
if [[ -n "$CUR_RES" ]]; then
    assert_json_expr 0 "d['success'] is True and d['action']=='resolution' and d['dry_run'] is True" "resolution main <current> --dry-run -j" "$BIN" resolution main "$CUR_RES" --dry-run -j
    if [[ -n "$CUR_HZ" && "$CUR_HZ" -gt 0 ]]; then
        assert_json_expr 0 "d['success'] is True and d['action']=='resolution' and d['dry_run'] is True" "resolution main <WxH>@<Hz> --dry-run -j" "$BIN" resolution main "${CUR_RES}@${CUR_HZ}" --dry-run -j
    fi
fi

# 5. Extend batch dry-run (safe with 1 or more displays)
assert_json_expr 0 "d['success'] is True and d['action']=='extend' and d['dry_run'] is True and d.get('batch') is True" "extend all --dry-run -j" "$BIN" extend all --dry-run -j

# 6. Watch --initial NDJSON & clean SIGINT exit
WATCH_OUT="$("$BIN" watch --initial -j 2>/dev/null & pid=$!; sleep 0.35; kill -INT "$pid" 2>/dev/null; wait "$pid" 2>/dev/null)"
if python3 -c "import json,sys; line=sys.stdin.read().strip().splitlines()[0]; d=json.loads(line); assert d['event']=='initial' and d['count']>=1 and isinstance(d['displays'], list)" <<< "$WATCH_OUT" 2>/dev/null; then
    print "  ✅ watch --initial -j emits valid NDJSON and exits cleanly on SIGINT"
    PASSED=$(( PASSED + 1 ))
else
    print "  ❌ watch --initial -j failed (output: ${WATCH_OUT[1,180]})"
    FAILED=$(( FAILED + 1 ))
fi

# 7. controls.json schema validation
if python3 - "$CONTROLS" <<'PY'
import json, re, sys
with open(sys.argv[1]) as f:
    m = json.load(f)
assert m.get("tool") == "display-tool"
ctrls = m.get("controls", [])
names = {c["name"] for c in ctrls}
assert {"display-mode", "display-toggle", "display-list"} <= names
for c in ctrls:
    assert re.match(r"^[a-z0-9-]+$", c["name"])
    assert isinstance(c.get("says"), str) and c["says"].strip()
    assert ("do" in c) ^ ("get" in c)
PY
then
    print "  ✅ controls.json schema valid"
    PASSED=$(( PASSED + 1 ))
else
    print "  ❌ controls.json schema validation failed"
    FAILED=$(( FAILED + 1 ))
fi

# 8. jq pipeline compatibility
if (( $+commands[jq] )); then
    if "$BIN" list -j | jq -e 'length >= 1 and .[0].uuid != "" and .[0].visible_frame.width > 0' >/dev/null 2>&1; then
        print "  ✅ jq pipeline compatibility (list -j | jq)"
        PASSED=$(( PASSED + 1 ))
    else
        print "  ❌ jq pipeline compatibility failed"
        FAILED=$(( FAILED + 1 ))
    fi
fi

print "\nSuite finished: $PASSED passed, $FAILED failed."
[[ $FAILED -eq 0 ]]
