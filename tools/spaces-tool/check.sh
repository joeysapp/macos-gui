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
# move --space usage (every move --space here also carries --dry-run: nothing can move even if parsing broke)
assert_json_expr 2 "d['success'] is False and d['code']==2" "move --space without a value" "$BIN" move focused --dry-run -j --space
assert_json_expr 2 "d['success'] is False and d['code']==2" "move --space with a <display> too" "$BIN" move focused 0 --space 2 --dry-run -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "move --space with --position" "$BIN" move focused --space 2 --position center --dry-run -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "move --space with --raise" "$BIN" move focused --space 2 --raise --dry-run -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "move --follow without --space" "$BIN" move focused --follow --dry-run -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "move --space without a <window>" "$BIN" move --space 2 --dry-run -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "move --space with bad --timeout" "$BIN" move focused --space 2 --timeout 0 --dry-run -j
if "$BIN" help move 2>/dev/null | grep -q -- '--space <space>'; then
    print "  ✅ help move documents --space"
    PASSED=$(( PASSED + 1 ))
else
    print "  ❌ help move does not document --space"
    FAILED=$(( FAILED + 1 ))
fi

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
assert_json_expr 1 "d['success'] is False and d['code']==1" "Nonexistent window error (move --space)" "$BIN" move "NO_SUCH_APP_XYZ" --space 1 --dry-run -j
assert_json_expr 1 "d['success'] is False and d['code']==1" "switch back with empty state" "$BIN" switch back -j

# 5. Dry-run & no-op transactions (non-destructive)
assert_json_expr 0 "d['success'] is True and d['changed'] is False" "switch current is no-op (changed:false)" "$BIN" switch current -j
assert_json_expr 0 "d['success'] is True and d['dry_run'] is True" "switch 1 --dry-run -j" "$BIN" switch 1 --dry-run -j
assert_json_expr 0 "d['success'] is True and d['dry_run'] is True and d['target']=='Safari'" "open Safari --space 1 --dry-run -j" "$BIN" open Safari --space 1 --dry-run -j

# move --space dry runs on a real window: onscreen, on exactly one Space (a window on every Space is refused).
PICK=$(python3 - "$("$BIN" windows -j 2>/dev/null)" "$("$BIN" list --no-windows -j 2>/dev/null)" <<'PY' 2>/dev/null
import json, sys, collections
wins = json.loads(sys.argv[1])["windows"]
disps = json.loads(sys.argv[2])["displays"]
seen = collections.Counter(w["wid"] for w in wins)
for w in wins:
    d = next((d for d in disps if d["uuid"] == w["display_uuid"]), None)
    if not w["onscreen"] or seen[w["wid"]] != 1 or d is None:
        continue
    others = [s["display_index"] for s in d["spaces"] if s["type"] == "desktop" and s["display_index"] != w["space_display_index"]]
    print(w["wid"], others[0] if others else 0)
    break
PY
)
PICK_WID=${PICK%% *}
PICK_OTHER=${PICK##* }
if [[ -n "$PICK" ]]; then
    assert_json_expr 0 "d['success'] is True and d['changed'] is False and d['method']=='noop' and d['dry_run'] is True" \
        "move <wid> --space current --dry-run is a no-op" "$BIN" move "$PICK_WID" --space current --dry-run -j
    if [[ "$PICK_OTHER" != 0 ]]; then
        assert_json_expr 0 "d['success'] is True and d['changed'] is True and d['dry_run'] is True and d['method']=='bridged' and d['now_space']['display_index']==$PICK_OTHER and d['space_ids']==[d['was_space']['id']]" \
            "move <wid> --space $PICK_OTHER --dry-run (bridged move available)" "$BIN" move "$PICK_WID" --space "$PICK_OTHER" --dry-run -j
        assert_json_expr 0 "d['success'] is True and d['dry_run'] is True and d['follow'] is True" \
            "move <wid> --space $PICK_OTHER --follow --dry-run" "$BIN" move "$PICK_WID" --space "$PICK_OTHER" --follow --dry-run -j
    fi
    assert_json_expr 1 "d['success'] is False and d['code']==1" "move --space out of range" "$BIN" move "$PICK_WID" --space 999 --dry-run -j
    assert_json_expr 1 "d['success'] is False and d['code']==1" "move --space unknown Space id" "$BIN" move "$PICK_WID" --space id:999999999 --dry-run -j
else
    print "  ⏭  move --space dry runs skipped (no onscreen window on a single Space)"
fi

# 5b. Wildcard / regex / batch group-op checks (all dry-run / read-only)
assert_json_expr 0 "isinstance(d['windows'], list)" "windows --app glob (*)" "$BIN" windows --app "*" -j
assert_json_expr 0 "isinstance(d['windows'], list)" "windows --app regex (/.../)" "$BIN" windows --app "/Terminal|Finder/" -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "windows invalid regex exits 2" "$BIN" windows --app "re:[unclosed" -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "move invalid regex exits 2" "$BIN" move "re:[unclosed" --space current --dry-run -j
assert_json_expr 0 "d['success'] is True and d['batch'] is True and d['dry_run'] is True and d['matched']>=1" \
    "move '*' --space current --dry-run (wildcard batch)" "$BIN" move "*" --space current --dry-run -j
assert_json_expr 0 "d['success'] is True and d['batch'] is True and d['dry_run'] is True and d['matched']>=1" \
    "move all --space current --dry-run (all keyword batch)" "$BIN" move all --space current --dry-run -j
assert_json_expr 0 "d['success'] is True and d['batch'] is True and d['dry_run'] is True and d['matched']>=1" \
    "move --all --space current --dry-run (--all flag batch)" "$BIN" move --all --space current --dry-run -j
assert_json_expr 0 "d['success'] is True and d['batch'] is True and d['dry_run'] is True and d['matched']>=1" \
    "move --from-space current --space current --dry-run (--from-space batch)" "$BIN" move --from-space current --space current --dry-run -j
PICK_APP=$(python3 -c 'import json,sys; ws=json.loads(sys.stdin.read())["windows"]; print(ws[0]["app"] if ws else "")' <<< "$("$BIN" windows -j 2>/dev/null)" 2>/dev/null)
if [[ -n "$PICK_APP" ]]; then
    assert_json_expr 0 "d['success'] is True and d['batch'] is True and d['dry_run'] is True and d['matched']>=1" \
        "move --app <app> --space current --dry-run (app group move)" "$BIN" move --app "$PICK_APP" --space current --dry-run -j
    assert_json_expr 0 "d['success'] is True and d['batch'] is True and d['dry_run'] is True and d['matched']>=1" \
        "move --app <app> main --dry-run (app group display move)" "$BIN" move --app "$PICK_APP" main --dry-run -j
fi
assert_json_expr 0 "isinstance(d['windows'], list)" "windows --app current -j" "$BIN" windows --app current -j
if python3 -c 'import json,sys; ws=json.loads(sys.stdin.read())["windows"]; exit(0 if ws else 1)' <<< "$("$BIN" windows --app current -j 2>/dev/null)" 2>/dev/null; then
    assert_json_expr 0 "d['success'] is True and d['batch'] is True and d['dry_run'] is True and d['matched']>=1" \
        "move --app current --space current --dry-run" "$BIN" move --app current --space current --dry-run -j
fi

# 6. controls.json: schema (value kinds incl. number, value-taking do, one-line fragile), and move-to-space's
#    own arguments parse (run as a dry run with a Space number filled in).
if python3 - "$HERE/controls.json" <<'PY'
import json, re, sys
m = json.load(open(sys.argv[1]))
assert m.get("tool") == "spaces-tool", "tool must be spaces-tool"
kinds = re.compile(r"^(on-off|percent|number|path|text|enum:[a-z0-9|_-]+)$")
names = set()
for c in m["controls"]:
    n = c["name"]
    assert re.match(r"^[a-z0-9-]+$", n) and n not in names, f"bad or duplicate name {n}"
    names.add(n)
    assert isinstance(c.get("says"), str) and c["says"].strip(), f"{n}: says"
    assert ("do" in c) != ("get" in c), f"{n}: one of do or get"
    args = c.get("do") or c.get("set") or []
    assert "-j" in (c.get("do") or c.get("get")), f"{n}: -j"
    if any("{value}" in a for a in args):
        assert kinds.match(c.get("value", "")), f"{n}: value kind {c.get('value')}"
        assert isinstance(c.get("values"), str) and c["values"].strip(), f"{n}: values"
    if "fragile" in c:
        assert isinstance(c["fragile"], str) and c["fragile"].strip() and "\n" not in c["fragile"], f"{n}: fragile is one line"
mts = next(c for c in m["controls"] if c["name"] == "move-to-space")
assert mts["value"] == "number" and mts["do"][:2] == ["move", "front"] and "{value}" in mts["do"] and mts.get("fragile")
PY
then
    print "  ✅ controls.json schema (number kind, value-taking do, fragile)"
    PASSED=$(( PASSED + 1 ))
else
    print "  ❌ controls.json schema check failed"
    FAILED=$(( FAILED + 1 ))
fi
MTS_ARGS=("${(@f)$(python3 -c 'import json,sys; c=[c for c in json.load(open(sys.argv[1]))["controls"] if c["name"]=="move-to-space"][0]; print("\n".join(a.replace("{value}", "1") for a in c["do"]))' "$HERE/controls.json")}")
MTS_CODE=0
MTS_OUT="$("$BIN" "${MTS_ARGS[@]}" --dry-run 2>/dev/null)" || MTS_CODE=$?
# 0 is the dry run; 1 or 3 with a JSON error (no front window, a fullscreen one) still answers the contract.
# 2 would mean the manifest's own arguments don't parse.
if [[ $MTS_CODE -ne 2 ]] && python3 -c "import json,sys; d=json.loads(sys.stdin.read()); assert d['success'] is (d.get('code') is None) and (d['success'] is False or d['dry_run'] is True)" <<< "$MTS_OUT" 2>/dev/null; then
    print "  ✅ move-to-space arguments parse (dry run, exit $MTS_CODE)"
    PASSED=$(( PASSED + 1 ))
else
    print "  ❌ move-to-space arguments (exit $MTS_CODE): ${MTS_OUT[1,180]}"
    FAILED=$(( FAILED + 1 ))
fi

# 7. jq compatibility check (if jq is installed)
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
