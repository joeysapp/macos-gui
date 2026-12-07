#!/bin/zsh -f
# check.sh - regression & contract suite for display-tool.

set -u

HERE=${0:A:h}
BIN="$HERE/display-tool"
SRC="$HERE/display-tool.swift"

if [[ ! -x "$BIN" || "$SRC" -nt "$BIN" ]]; then
    print "Compiling display-tool..."
    swiftc -module-cache-path /tmp/mcache -O "$SRC" -o "$BIN" || exit 1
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
        print "  ❌ $desc (exit: expected $expected_exit, got $code)"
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
assert_json_expr 0 "d['name']=='display-tool' and 'suite_version' in d" "Version JSON (-V -j)" "$BIN" -V -j
assert_exit 0 "Help (-h)" "$BIN" -h
assert_exit 0 "Help (--help)" "$BIN" --help
for sub in list mirror extend toggle resolutions resolution; do
    assert_exit 0 "Subcommand help ($sub --help)" "$BIN" "$sub" --help
done

# 2. Usage Errors
assert_exit 2 "No arguments" "$BIN"
assert_exit 2 "Unknown command" "$BIN" bogus
assert_exit 2 "Unknown option" "$BIN" --invalid
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on unknown command" "$BIN" bogus -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on bad resolution" "$BIN" resolution 0 notares -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on missing resolution arg" "$BIN" resolution -j

# 3. Live read-only queries
assert_exit 0 "list (human)" "$BIN" list
assert_json_expr 0 "isinstance(d, list) and len(d)>=1 and 'uuid' in d[0] and 'isMirrored' in d[0]" "list -j structure" "$BIN" list -j
assert_json_expr 0 "'display' in d and isinstance(d['modes'], list) and len(d['modes'])>=1" "resolutions 0 -j structure" "$BIN" resolutions 0 -j
assert_json_expr 1 "d['success'] is False and d['code']==1" "Nonexistent display error" "$BIN" resolutions "NO_SUCH_DISPLAY_XYZ" -j

print "\nSuite finished: $PASSED passed, $FAILED failed."
[[ $FAILED -eq 0 ]]
