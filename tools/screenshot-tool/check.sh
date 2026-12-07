#!/bin/zsh -f
# check.sh - regression & contract suite for screenshot-tool.
# Exercises CLI flags, template expansion, exit codes, overwrite guard, and dry-run paths
# without requiring Screen Recording TCC grants.

set -u

HERE=${0:A:h}
BIN="$HERE/screenshot-tool"
SRC="$HERE/screenshot-tool.swift"

if [[ ! -x "$BIN" || "$SRC" -nt "$BIN" ]]; then
    print "Compiling screenshot-tool..."
    swiftc -module-cache-path /tmp/mcache -O "$SRC" -o "$BIN" || exit 1
fi

TMP_DIR=$(mktemp -d "${${TMPDIR:-/tmp}%/}/screenshot-check.XXXXXX") || exit 1
cleanup() { rm -rf "$TMP_DIR" 2>/dev/null; }
trap cleanup EXIT INT TERM

print "Running regression suite for screenshot-tool..."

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
assert_json_expr 0 "d['name']=='screenshot-tool' and 'suite_version' in d" "Version JSON (-V -j)" "$BIN" -V -j
assert_exit 0 "Help (-h)" "$BIN" -h
assert_exit 0 "Help (list --help)" "$BIN" list --help
assert_exit 0 "Help (capture --help)" "$BIN" capture --help

# 2. Usage errors
assert_exit 2 "No arguments" "$BIN"
assert_exit 2 "Unknown command" "$BIN" bogus
assert_exit 2 "Unknown option" "$BIN" --bad-opt
assert_json_expr 2 "d['success'] is False and d['code']==2" "Conflicting targets (-s -i)" "$BIN" -s -i -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "Bad format (-f bmp2)" "$BIN" -s -f bmp2 -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "Bad region (-R 1,2)" "$BIN" -R 1,2 -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "Stdout with -j conflict" "$BIN" -s -o - -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "Bad --delay" "$BIN" -s --delay nope -j

# 3. Overwrite safety guard (exit 3)
touch "$TMP_DIR/existing.png"
assert_json_expr 3 "d['success'] is False and d['code']==3" "Refuse clobbering existing --output without --force" "$BIN" -s -o "$TMP_DIR/existing.png" --dry-run -j
assert_json_expr 0 "d['success'] is True and d['dry_run'] is True" "Allow overwrite with --force" "$BIN" -s -o "$TMP_DIR/existing.png" --force --dry-run -j

# 4. List & Dry-run template expansion
assert_json_expr 0 "len(d['displays'])>=1 and 'windows' in d" "list -j structure" "$BIN" list -j
assert_json_expr 0 "d['success'] is True and d['dry_run'] is True and d['path'].endswith('_001.jpg')" "Template token expansion ({target}_{nnn})" "$BIN" -s -d "$TMP_DIR" --template 'shot_{target}_{nnn}' -f jpg --dry-run -j
assert_json_expr 0 "d['success'] is True and d['dry_run'] is True and d['clipboard'] is True and d['path'] is None" "Clipboard-only dry-run" "$BIN" -s -c --dry-run -j
assert_json_expr 0 "d['success'] is True and d['dry_run'] is True" "Display 'all' dry-run" "$BIN" -D all -d "$TMP_DIR" --dry-run -j
assert_json_expr 1 "d['success'] is False and d['code']==1" "Nonexistent app error" "$BIN" -a "NO_SUCH_APP_XYZ_123" --dry-run -j

# 5. Multi-capture NDJSON dry-run
local ndjson_lines
ndjson_lines="$("$BIN" -s -d "$TMP_DIR" --count 3 --template 'f_{nnn}' --dry-run -j | wc -l | tr -d ' ')"
if [[ "$ndjson_lines" == "3" ]]; then
    print "  ✅ Multi-capture NDJSON emits 3 lines for --count 3"
    PASSED=$(( PASSED + 1 ))
else
    print "  ❌ Multi-capture NDJSON expected 3 lines, got $ndjson_lines"
    FAILED=$(( FAILED + 1 ))
fi

print "\nSuite finished: $PASSED passed, $FAILED failed."
[[ $FAILED -eq 0 ]]
