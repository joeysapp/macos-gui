#!/bin/zsh -f
# check.sh - regression & contract test suite for workflows/app-to-space.
# Exercises CLI flags, exit codes, strict JSON contracts, stdin piping,
# multi-app composition, and stateful --undo using isolated XDG state and
# deterministic mock spaces-tool/window-tool stubs (plus live read-only dry-run),
# without disturbing live macOS windows or Spaces.

set -u

HERE=${0:A:h}
BIN="$HERE/app-to-space"

if [[ ! -x "$BIN" ]]; then
    print -u2 "error: $BIN is not executable"
    exit 1
fi

TMP_DIR=$(mktemp -d "${${TMPDIR:-/tmp}%/}/app-to-space-check.XXXXXX") || exit 1
cleanup() {
    rm -rf "$TMP_DIR" 2>/dev/null
}
trap cleanup EXIT INT TERM

export XDG_STATE_HOME="$TMP_DIR/state"
export XDG_CONFIG_HOME="$TMP_DIR/config"
export XDG_CACHE_HOME="$TMP_DIR/cache"
mkdir -p "$XDG_STATE_HOME" "$XDG_CONFIG_HOME" "$XDG_CACHE_HOME"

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

print "Running regression suite for app-to-space..."

# 1. Version & Help
assert_exit 0 "Version (-V)" "$BIN" -V
assert_exit 0 "Version (--version)" "$BIN" --version
assert_exit 0 "Version (version)" "$BIN" version
assert_json_expr 0 "d['name']=='app-to-space' and d['kind']=='workflow' and d['suite']=='macos-gui' and 'spaces-tool' in d['composes'] and 'window-tool' in d['composes']" \
    "Version JSON (-V -j)" "$BIN" -V -j
assert_exit 0 "Help (-h)" "$BIN" -h
assert_exit 0 "Help (--help)" "$BIN" --help
assert_exit 0 "Help command" "$BIN" help
for sub in move undo history; do
    assert_exit 0 "Subcommand help ($sub --help)" "$BIN" "$sub" --help
    assert_exit 0 "Subcommand help (help $sub)" "$BIN" help "$sub"
done

# 2. Usage errors & JSON error contract
assert_exit 2 "No arguments" "$BIN"
assert_json_expr 2 "d['success'] is False and d['code']==2 and 'error' in d" "JSON error on no arguments" "$BIN" -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on unknown flag" "$BIN" --no-such-flag -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on invalid layout" "$BIN" 3 bogus-layout -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on negative --gap" "$BIN" 3 grid --gap -4 -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on zero --limit" "$BIN" 3 grid --limit 0 -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on invalid --timeout" "$BIN" 3 --timeout -1 -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on extra positional arg" "$BIN" 3 grid extra-arg -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on missing value for --app" "$BIN" 3 --app -j

# 3. Empty history & undo failure on fresh state
assert_json_expr 0 "d['success'] is True and d['count']==0 and d['transactions']==[]" "Empty history -j" "$BIN" history -j
assert_json_expr 1 "d['success'] is False and d['code']==1" "Undo fails cleanly when history is empty" "$BIN" --undo -j

# 4. End-to-end deterministic workflow tests with mock spaces-tool & window-tool
MOCK_LOG="$TMP_DIR/mock_calls.log"
MOCK_SPACES="$TMP_DIR/mock-spaces-tool"
MOCK_WINDOW="$TMP_DIR/mock-window-tool"

cat > "$MOCK_SPACES" <<'PYEOF'
#!/usr/bin/env python3
import json, os, sys

log = os.environ.get("MOCK_LOG")
if log:
    with open(log, "a") as f:
        f.write("spaces-tool " + " ".join(sys.argv[1:]) + "\n")

args = sys.argv[1:]
cmd = args[0] if args else ""

DISP = {"index": 0, "id": 1, "uuid": "DISP-UUID-1", "name": "Built-in", "main": True}
SP1 = {"index": 1, "display_index": 1, "id": 101, "uuid": "SP-UUID-1", "type": "desktop", "active": False, "focused": False, "window_count": 2}
SP2 = {"index": 2, "display_index": 2, "id": 102, "uuid": "SP-UUID-2", "type": "desktop", "active": True, "focused": True, "window_count": 3}
SP3 = {"index": 3, "display_index": 3, "id": 103, "uuid": "SP-UUID-3", "type": "desktop", "active": False, "focused": False, "window_count": 0}
SPACES = {101: SP1, 102: SP2, 103: SP3}

WINS = [
    {"wid": 1001, "pid": 10, "app": "Terminal", "bundle_id": "com.apple.Terminal", "title": "t1", "onscreen": True, "frontmost_app": True, "display_index": 0, "display_uuid": "DISP-UUID-1", "space_index": 2, "space_display_index": 2, "space_id": 102, "bounds": {"x": 10, "y": 40, "width": 800, "height": 600}},
    {"wid": 1002, "pid": 10, "app": "Terminal", "bundle_id": "com.apple.Terminal", "title": "t2", "onscreen": True, "frontmost_app": True, "display_index": 0, "display_uuid": "DISP-UUID-1", "space_index": 2, "space_display_index": 2, "space_id": 102, "bounds": {"x": 50, "y": 80, "width": 700, "height": 500}},
    {"wid": 2001, "pid": 20, "app": "TextEdit", "bundle_id": "com.apple.TextEdit", "title": "doc", "onscreen": True, "frontmost_app": False, "display_index": 0, "display_uuid": "DISP-UUID-1", "space_index": 2, "space_display_index": 2, "space_id": 102, "bounds": {"x": 120, "y": 120, "width": 640, "height": 480}},
    {"wid": 3001, "pid": 30, "app": "Finder", "bundle_id": "com.apple.finder", "title": "home", "onscreen": False, "frontmost_app": False, "display_index": 0, "display_uuid": "DISP-UUID-1", "space_index": 1, "space_display_index": 1, "space_id": 101, "bounds": {"x": 200, "y": 200, "width": 900, "height": 500}},
]

def resolve_space(s):
    if s.startswith("id:"):
        return SPACES.get(int(s[3:]), SP3)
    if s.isdigit():
        idx = int(s)
        for sp in SPACES.values():
            if sp["display_index"] == idx:
                return sp
    return SP3

if cmd == "current":
    print(json.dumps({"display": DISP, "space": SP2, "frontmost_window": WINS[0]}))
elif cmd == "list":
    print(json.dumps({"active_space_id": 102, "active_display_uuid": "DISP-UUID-1", "displays": [{**DISP, "spaces": [SP1, SP2, SP3]}]}))
elif cmd == "windows":
    print(json.dumps({"windows": WINS}))
elif cmd == "switch":
    sp = resolve_space(args[1])
    st_file = os.environ.get("MOCK_SPACE_STATE")
    cur_id = 102
    if st_file and os.path.exists(st_file):
        cur_id = int(open(st_file).read().strip() or "102")
    changed = sp["id"] != cur_id
    if st_file and "--dry-run" not in args:
        with open(st_file, "w") as f:
            f.write(str(sp["id"]))
    print(json.dumps({"success": True, "changed": changed, "dry_run": "--dry-run" in args, "method": "hotkey-direct", "display": DISP, "was": SPACES.get(cur_id, SP2), "now": sp, "ms": 5}))
elif cmd == "move":
    sp_idx = args.index("--space") + 1
    target_sp = resolve_space(args[sp_idx])
    dry = "--dry-run" in args
    if "--app" in args:
        app = args[args.index("--app") + 1]
        if app == "current":
            app = "Terminal"
        matched = [w for w in WINS if w["app"].lower() == app.lower()]
        if not matched:
            print(json.dumps({"success": False, "code": 1, "error": f"no windows for app {app}"}))
            sys.exit(1)
        moved = []
        unchanged = []
        for w in matched:
            ws = SPACES[w["space_id"]]
            entry = {"wid": w["wid"], "app": w["app"], "title": w["title"], "changed": ws["id"] != target_sp["id"], "display": DISP, "was_space": ws, "now_space": target_sp}
            (moved if entry["changed"] else unchanged).append(entry)
        print(json.dumps({"success": True, "batch": True, "changed": bool(moved), "dry_run": dry, "matched": len(matched), "moved_count": len(moved), "unchanged_count": len(unchanged), "skipped_count": 0, "moved": moved, "unchanged": unchanged, "skipped": [], "ms": 4}))
    elif "--all" in args:
        moved = [{"wid": w["wid"], "app": w["app"], "title": w["title"], "changed": True, "display": DISP, "was_space": SPACES[w["space_id"]], "now_space": target_sp} for w in WINS]
        print(json.dumps({"success": True, "batch": True, "changed": True, "dry_run": dry, "matched": len(moved), "moved_count": len(moved), "unchanged_count": 0, "skipped_count": 0, "moved": moved, "unchanged": [], "skipped": [], "ms": 4}))
    else:
        wid = int(args[1])
        w = next((x for x in WINS if x["wid"] == wid), None)
        if not w:
            print(json.dumps({"success": False, "code": 1, "error": f"window {wid} not found"}))
            sys.exit(1)
        ws = SPACES[w["space_id"]]
        changed = ws["id"] != target_sp["id"]
        print(json.dumps({"success": True, "changed": changed, "dry_run": dry, "window": w, "display": DISP, "was_space": ws, "now_space": target_sp, "ms": 3}))
else:
    sys.exit(2)
PYEOF

cat > "$MOCK_WINDOW" <<'PYEOF'
#!/usr/bin/env python3
import json, os, sys

log = os.environ.get("MOCK_LOG")
if log:
    with open(log, "a") as f:
        f.write("window-tool " + " ".join(sys.argv[1:]) + "\n")

args = sys.argv[1:]
cmd = args[0] if args else ""

WINS = {
    1001: {"wid": 1001, "pid": 10, "app": "Terminal", "title": "t1", "bounds": {"x": 10, "y": 40, "width": 800, "height": 600}},
    1002: {"wid": 1002, "pid": 10, "app": "Terminal", "title": "t2", "bounds": {"x": 50, "y": 80, "width": 700, "height": 500}},
    2001: {"wid": 2001, "pid": 20, "app": "TextEdit", "title": "doc", "bounds": {"x": 120, "y": 120, "width": 640, "height": 480}},
    3001: {"wid": 3001, "pid": 30, "app": "Finder", "title": "home", "bounds": {"x": 200, "y": 200, "width": 900, "height": 500}},
}

if cmd == "front":
    print(json.dumps({"app": {"pid": 10, "name": "Terminal"}, "window": WINS[1001]}))
elif cmd == "focus":
    wid = int(args[1])
    print(json.dumps({"success": True, "changed": True, "window": WINS.get(wid, {"wid": wid}), "ms": 2}))
elif cmd == "tile":
    wids = []
    i = 1
    while i < len(args):
        if args[i] == "-w":
            wids.append(int(args[i + 1]))
            i += 2
        else:
            i += 1
    wins_out = []
    for slot, wid in enumerate(wids):
        w = WINS.get(wid, {"wid": wid, "app": "App", "bounds": {"x": 0, "y": 0, "width": 400, "height": 400}})
        wins_out.append({"slot": slot, "wid": wid, "app": w["app"], "changed": True, "was_bounds": w["bounds"], "target_bounds": {"x": slot * 300, "y": 40, "width": 300, "height": 600}})
    print(json.dumps({"success": True, "batch": True, "changed": True, "dry_run": "--dry-run" in args, "matched": len(wids), "changed_count": len(wids), "windows": wins_out, "skipped": [], "ms": 4}))
elif cmd == "resize":
    wid = int(args[1])
    print(json.dumps({"success": True, "changed": True, "dry_run": "--dry-run" in args, "window": WINS.get(wid, {"wid": wid}), "ms": 3}))
else:
    sys.exit(2)
PYEOF

chmod +x "$MOCK_SPACES" "$MOCK_WINDOW"

export MACOS_GUI_SPACES_TOOL="$MOCK_SPACES"
export MACOS_GUI_WINDOW_TOOL="$MOCK_WINDOW"
export MOCK_LOG="$MOCK_LOG"
export MOCK_SPACE_STATE="$TMP_DIR/mock_active_space"
print "102" > "$MOCK_SPACE_STATE"

# 4a. Dry-run move + grid tile does NOT write state
assert_json_expr 0 "d['success'] is True and d['dry_run'] is True and d['transaction_id'] is None and d['moved_count']==2 and d['layout']=='grid'" \
    "Dry-run move + grid (no state recorded)" "$BIN" 3 grid --dry-run -j
assert_json_expr 0 "d['count']==0" "History remains empty after dry-run" "$BIN" history -j

# 4b. Multi-app comma-separated move + grid:1x5 + follow + keep-focus + records state
: > "$MOCK_LOG"
assert_json_expr 0 "d['success'] is True and d['moved_count']==4 and d['switched'] is True and d['focus_preserved'] is True and d['focused_wid']==1001 and d['layout']=='grid:1x5' and d['transaction_id'].startswith('tx-')" \
    "Multi-app comma-separated move + grid:1x5 + focus + state" "$BIN" 3 grid:1x5 -a Terminal,TextEdit,Finder -j

# Verify history recorded the transaction
assert_json_expr 0 "d['count']==1 and d['transactions'][0]['undone'] is False and len(d['transactions'][0]['windows'])==4" \
    "History contains recorded multi-app transaction" "$BIN" history -j

# 4c. Undo restores Spaces, switches back, restores bounds, refocuses wid 1001, marks undone
: > "$MOCK_LOG"
assert_json_expr 0 "d['success'] is True and d['action']=='undo' and d['restored_spaces_count']==4 and d['restored_bounds_count']==4 and d['switched_back'] is True and d['focus_restored'] is True" \
    "Undo restores Spaces, bounds, switch-back, and focus" "$BIN" --undo -j
assert_json_expr 0 "d['count']==1 and d['transactions'][0]['undone'] is True" \
    "History marks transaction as undone" "$BIN" history -j

# 4d. Non-front app move does NOT yank focus back to origin Space
: > "$MOCK_LOG"
assert_json_expr 0 "d['success'] is True and d['moved_count']==1 and d['switched'] is True and d['focus_preserved'] is False and d['focused_wid'] is None" \
    "Moving another app (--app TextEdit) does not yank focus to Terminal" "$BIN" 3 -a TextEdit -j

# 4e. Stdin piping: spaces-tool windows -j JSON -> app-to-space
PIPED_OUT=$(printf '{"windows":[{"wid":1001},{"wid":2001}]}\n' | "$BIN" 3 columns --no-record -j 2>/dev/null)
if python3 -c "import json,sys; d=json.loads(sys.stdin.read()); assert d['success'] and d['moved_count']==2 and d['layout']=='columns' and [w['wid'] for w in d['tile']['windows']]==[1001,2001]" <<< "$PIPED_OUT" 2>/dev/null; then
    print "  ✅ Stdin piping (spaces-tool windows -j -> columns)"
    PASSED=$(( PASSED + 1 ))
else
    print "  ❌ Stdin piping (JSON windows) failed: ${PIPED_OUT[1,200]}"
    FAILED=$(( FAILED + 1 ))
fi

# 4f. Stdin piping: plain newline wid list
PIPED_PLAIN=$(printf "# comment\n1002\n3001\n" | "$BIN" 3 tri-column --limit 2 --no-record -j 2>/dev/null)
if python3 -c "import json,sys; d=json.loads(sys.stdin.read()); assert d['success'] and d['moved_count']==2 and d['layout']=='tri-column'" <<< "$PIPED_PLAIN" 2>/dev/null; then
    print "  ✅ Stdin piping (plain wid lines -> tri-column)"
    PASSED=$(( PASSED + 1 ))
else
    print "  ❌ Stdin piping (plain wid lines) failed: ${PIPED_PLAIN[1,200]}"
    FAILED=$(( FAILED + 1 ))
fi

# 4g. Clear history
assert_json_expr 0 "d['success'] is True and d['cleared'] is True" "History --clear -j" "$BIN" history --clear -j
assert_json_expr 0 "d['count']==0" "History is empty after --clear" "$BIN" history -j

# 5. controls.json schema validation
if python3 -c "import json; d=json.load(open('$HERE/controls.json')); assert d['tool']=='app-to-space' and len(d['controls'])>=1 and all('name' in c and 'says' in c and 'do' in c for c in d['controls'])" 2>/dev/null; then
    print "  ✅ controls.json schema valid"
    PASSED=$(( PASSED + 1 ))
else
    print "  ❌ controls.json schema invalid"
    FAILED=$(( FAILED + 1 ))
fi

# 6. Live read-only dry-run against real suite binaries (no mutations!)
unset MACOS_GUI_SPACES_TOOL MACOS_GUI_WINDOW_TOOL MOCK_LOG
assert_json_expr 0 "d['success'] is True and d['dry_run'] is True and d['matched_count']>=1" \
    "Live read-only dry-run against real spaces-tool & window-tool" "$BIN" current grid --dry-run --no-stdin -j

print "\nResults: $PASSED passed, $FAILED failed."
[[ $FAILED -eq 0 ]]
