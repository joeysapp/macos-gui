#!/bin/zsh -f
# check.sh - regression & contract suite for spaces-tool.
# Exercises CLI flags, exit codes, strict JSON/jq contracts, read-only live SkyLight queries,
# and dry-run transactions without disturbing active Spaces or windows.

set -u

HERE=${0:A:h}
BIN="$HERE/spaces-tool"
SRC="$HERE/spaces-tool.swift"

if [[ ! -x "$BIN" || "$SRC" -nt "$BIN" ]]; then
    print "Compiling spaces-tool..."
    REPO_DIR="${HERE:h:h}"
    SUITE_VER="$(tr -d '[:space:]' < "$REPO_DIR/VERSION" 2>/dev/null || print 0.0.0-dev)"
    GIT_SHA="$(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || print unknown)"
    BUILD_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    BI="/tmp/spaces-check-build-info.$$.json"
    printf '{"suite_version":"%s","commit":"%s","dirty":true,"built_at":"%s"}\n' "$SUITE_VER" "$GIT_SHA" "$BUILD_UTC" > "$BI"
    swiftc -module-cache-path /tmp/mcache -O "$SRC" -o "$BIN" \
        -Xlinker -sectcreate -Xlinker __TEXT -Xlinker __build_info -Xlinker "$BI" || { rm -f "$BI"; exit 1; }
    rm -f "$BI"
fi

TMP_DIR=$(mktemp -d "${${TMPDIR:-/tmp}%/}/spaces-check.XXXXXX") || exit 1
cleanup() { rm -rf "$TMP_DIR" 2>/dev/null; }
trap cleanup EXIT INT TERM

export XDG_STATE_HOME="$TMP_DIR/state"
mkdir -p "$XDG_STATE_HOME"

print "Running regression suite for spaces-tool..."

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
        print "  ❌ $desc (exit: expected $expected_exit, got $code)"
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
assert_json_expr 0 "d['name']=='spaces-tool' and 'version' in d and 'suite' in d and 'commit' in d" "Version JSON (-V -j)" "$BIN" -V -j
assert_exit 0 "Help (-h)" "$BIN" -h
assert_exit 0 "Help (--help)" "$BIN" --help
assert_exit 0 "Help command" "$BIN" help
for sub in list current windows switch move open watch; do
    assert_exit 0 "Subcommand help ($sub --help)" "$BIN" "$sub" --help
    assert_exit 0 "Subcommand help (help $sub)" "$BIN" help "$sub"
done

# 2. Usage errors & JSON error contract
assert_exit 2 "No arguments" "$BIN"
assert_exit 2 "Unknown command" "$BIN" bogus-cmd
assert_exit 2 "Unknown option" "$BIN" --no-such-flag
assert_json_expr 2 "d['success'] is False and d['code']==2 and 'error' in d" "JSON error on unknown command" "$BIN" bogus-cmd -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on switch missing arg" "$BIN" switch -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on move missing display" "$BIN" move focused -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on open missing target" "$BIN" open -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on bad --position" "$BIN" move focused 0 --position invalid -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on bad --timeout" "$BIN" switch 1 --timeout -5 -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on bad --env" "$BIN" open Safari --env NOEQUALS -j

# 3. Live read-only SkyLight queries
assert_exit 0 "list (human)" "$BIN" list
assert_exit 0 "list --no-windows" "$BIN" list --no-windows
assert_json_expr 0 "isinstance(d['displays'], list) and len(d['displays'])>=1 and len(d['displays'][0]['spaces'])>=1" "list -j structure" "$BIN" list -j
assert_json_expr 0 "'windows' not in d['displays'][0]['spaces'][0]" "list --no-windows -j omits windows" "$BIN" list --no-windows -j
assert_json_expr 0 "d['display']['index']==0 and d['space']['active'] is True" "current -j structure" "$BIN" current -j
assert_json_expr 0 "isinstance(d['windows'], list)" "windows -j structure" "$BIN" windows -j
assert_json_expr 0 "all(w['onscreen'] for w in d['windows'])" "windows --onscreen -j filter" "$BIN" windows --onscreen -j

# 4. Target errors & Refusals
assert_json_expr 1 "d['success'] is False and d['code']==1" "Nonexistent display error" "$BIN" list -d "NO_SUCH_DISPLAY_XYZ" -j
assert_json_expr 1 "d['success'] is False and d['code']==1" "Out-of-range space error" "$BIN" switch 9999 -j
assert_json_expr 1 "d['success'] is False and d['code']==1" "Nonexistent window error" "$BIN" move "NO_SUCH_APP_XYZ" 0 -j
assert_json_expr 1 "d['success'] is False and d['code']==1" "switch back with empty state" "$BIN" switch back -j

# 5. Dry-run & no-op transactions (non-destructive)
assert_json_expr 0 "d['success'] is True and d['changed'] is False" "switch current is no-op (changed:false)" "$BIN" switch current -j
assert_json_expr 0 "d['success'] is True and d['dry_run'] is True" "switch 1 --dry-run -j" "$BIN" switch 1 --dry-run -j
assert_json_expr 0 "d['success'] is True and d['dry_run'] is True and d['target']=='Safari'" "open Safari --space 1 --dry-run -j" "$BIN" open Safari --space 1 --dry-run -j

# 6. jq compatibility check (if jq is installed)
if (( $+commands[jq] )); then
    if "$BIN" list -j | jq -e '.displays[0].spaces | length >= 1' >/dev/null 2>&1; then
        print "  ✅ jq pipeline compatibility (list -j | jq)"
        PASSED=$(( PASSED + 1 ))
    else
        print "  ❌ jq pipeline compatibility failed"
        FAILED=$(( FAILED + 1 ))
    fi
fi

print "\nSuite finished: $PASSED passed, $FAILED failed."
[[ $FAILED -eq 0 ]]
