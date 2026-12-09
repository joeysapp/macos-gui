#!/bin/zsh -f
# check.sh - regression & contract suite for scripts/macos-gui.

set -u

HERE=${0:A:h}
BIN="$HERE/macos-gui"

if [[ ! -x "$BIN" ]]; then
    print -u2 "error: $BIN is not executable"
    exit 1
fi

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
        print "  ❌ $desc (exit: expected $expected_exit, got $code; out=${out[1,180]})"
        FAILED=$(( FAILED + 1 ))
        return
    fi
    if python3 -c "import json,sys; d=json.loads(sys.stdin.read()); assert ($py_check), f'failed assertion on {d}'" <<< "$out" 2>/dev/null; then
        print "  ✅ $desc"
        PASSED=$(( PASSED + 1 ))
    else
        print "  ❌ $desc (JSON check failed; output: ${out[1,200]})"
        FAILED=$(( FAILED + 1 ))
    fi
}

print "Running regression suite for macos-gui..."

# 1. Version & Help
assert_exit 0 "Version (-V)" "$BIN" -V
assert_exit 0 "Version (version)" "$BIN" version
assert_json_expr 0 "d['name']=='macos-gui' and d['suite']=='macos-gui' and 'suite_version' in d and 'commit' in d" \
    "Version JSON (-V -j)" "$BIN" -V -j
assert_exit 0 "Help (-h)" "$BIN" -h
assert_exit 0 "Help (help info)" "$BIN" help info
assert_exit 0 "Help (tree --help)" "$BIN" tree --help
assert_exit 0 "Help (help tree)" "$BIN" help tree

# 2. Usage errors
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on unknown command" "$BIN" bogus -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on unknown flag" "$BIN" --bogus -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on info missing name" "$BIN" info -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on tree invalid --group" "$BIN" tree --group bogus -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on tree negative --depth" "$BIN" tree --depth -1 -j
assert_json_expr 1 "d['success'] is False and d['code']==1" "JSON error on info unknown name" "$BIN" info no-such-tool -j

# 3. Inventory & subcommands
assert_exit 0 "Default overview (human)" "$BIN"
assert_exit 0 "tree (human)" "$BIN" tree --no-probe
assert_exit 0 "tree --ascii (human)" "$BIN" tree --no-probe --ascii
assert_exit 0 "tree --running (human)" "$BIN" tree --no-probe --running
assert_exit 0 "tree -q (flat paths)" "$BIN" tree --no-probe -q
assert_json_expr 0 "d['success'] is True and d['tool']=='macos-gui' and d['depth']==1 and all('children' not in c for c in d['root'].get('children', []))" \
    "tree -L 1 stops at section level" "$BIN" tree --no-probe -L 1 -j
assert_json_expr 0 "d['success'] is True and d['group']=='domain' and any(c['name']=='system' for c in d['root']['children'])" \
    "tree --group domain -j groups by domain" "$BIN" tree --no-probe --group domain -L 2 -j
assert_json_expr 0 "d['success'] is True and d['running_only'] is True and isinstance(d['running_count'], int)" \
    "tree --running -j structure" "$BIN" tree --no-probe --running -j
assert_json_expr 0 "d['success'] is True and d['node_count']<=4 and d['truncated'] is True" \
    "tree --max-nodes 4 enforces node budget" "$BIN" tree --no-probe -L 3 --max-nodes 4 -j
if python3 - "$BIN" <<'PY'
import json, subprocess, sys
d = json.loads(subprocess.check_output([sys.argv[1], "tree", "--no-probe", "-L", "3", "-j"]))
def count_nodes(n):
    return 1 + sum(count_nodes(c) for c in n.get("children", []))
assert count_nodes(d["root"]) == d["node_count"], f"node_count mismatch: {count_nodes(d['root'])} != {d['node_count']}"
PY
then
    print "  ✅ tree -j satisfies recursive node_count invariant"
    PASSED=$(( PASSED + 1 ))
else
    print "  ❌ tree -j node_count invariant failed"
    FAILED=$(( FAILED + 1 ))
fi
assert_json_expr 0 "len(d['tools'])>=11 and any(t['name']=='defaults-tool' for t in d['tools']) and any(w['name']=='app-to-space' for w in d['workflows']) and any(s['path']=='scripts/install.sh' for s in d['scripts'])" \
    "Default overview JSON (-j)" "$BIN" -j
assert_json_expr 0 "len(d['tools'])>=11" "tools -j" "$BIN" tools -j
assert_json_expr 0 "any(w['name']=='app-to-space' and 'spaces-tool' in w['composes'] for w in d['workflows'])" \
    "workflows -j includes app-to-space with composes" "$BIN" workflows -j
assert_json_expr 0 "any(s['path']=='scripts/install.sh' for s in d['scripts'])" "scripts -j" "$BIN" scripts -j
assert_json_expr 0 "d['name']=='app-to-space' and d['kind']=='workflow' and 'move-app-to-space' in d['controls']" \
    "info app-to-space -j" "$BIN" info app-to-space -j
assert_json_expr 0 "d['name']=='defaults-tool' and d['kind']=='tool' and 'dock-autohide' in d['controls']" \
    "info defaults-tool -j" "$BIN" info defaults-tool -j
assert_json_expr 0 "d['name']=='spaces-tool' and d['kind']=='tool'" "info spaces-tool -j" "$BIN" info spaces-tool -j
assert_exit 0 "Quiet listing (-q --no-probe)" "$BIN" -q --no-probe

print "\nResults: $PASSED passed, $FAILED failed."
[[ $FAILED -eq 0 ]]
