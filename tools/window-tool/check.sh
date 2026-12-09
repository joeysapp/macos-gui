#!/bin/zsh -f
# check.sh - regression & contract suite for window-tool.
# Exercises CLI flags, exit codes, strict JSON/jq contracts, read-only live queries,
# safety guards (exit 3), dry-run transactions, watch NDJSON, and controls.json schema
# without disturbing live windows or applications.

set -u

HERE=${0:A:h}
BIN="$HERE/window-tool"
SRC="$HERE/window-tool.swift"

if [[ ! -x "$BIN" || "$SRC" -nt "$BIN" ]]; then
    print "Compiling window-tool..."
    REPO_DIR="${HERE:h:h}"
    SUITE_VER="$(tr -d '[:space:]' < "$REPO_DIR/VERSION" 2>/dev/null || print 0.4.0-dev)"
    GIT_SHA="$(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || print unknown)"
    BUILD_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    BI="/tmp/window-check-build-info.$$.json"
    printf '{"suite_version":"%s","commit":"%s","dirty":true,"built_at":"%s"}\n' "$SUITE_VER" "$GIT_SHA" "$BUILD_UTC" > "$BI"
    swiftc -module-cache-path /tmp/mcache -O "$SRC" -o "$BIN" \
        -Xlinker -sectcreate -Xlinker __TEXT -Xlinker __build_info -Xlinker "$BI" || { rm -f "$BI"; exit 1; }
    rm -f "$BI"
fi

print "Running regression suite for window-tool..."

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
assert_json_expr 0 "d['name']=='window-tool' and 'version' in d and d['suite']=='macos-gui' and 'suite_version' in d and 'commit' in d and 'built_at' in d" \
    "Version JSON (-V -j)" "$BIN" -V -j
assert_exit 0 "Help (-h)" "$BIN" -h
assert_exit 0 "Help (--help)" "$BIN" --help
assert_exit 0 "Help command" "$BIN" help
for sub in running list tree front raise focus minimize unminimize close hide unhide quit resize tile watch; do
    assert_exit 0 "Subcommand help ($sub --help)" "$BIN" "$sub" --help
    assert_exit 0 "Subcommand help (help $sub)" "$BIN" help "$sub"
done

# 2. Usage errors & JSON error contract
assert_exit 2 "No arguments" "$BIN"
assert_exit 2 "Unknown command" "$BIN" bogus-cmd
assert_exit 2 "Unknown option" "$BIN" --no-such-flag
assert_json_expr 2 "d['success'] is False and d['code']==2 and 'error' in d" "JSON error on unknown command" "$BIN" bogus-cmd -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on raise missing arg" "$BIN" raise -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on focus missing arg" "$BIN" focus -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on minimize missing arg" "$BIN" minimize -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on unminimize missing arg" "$BIN" unminimize -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on close missing arg" "$BIN" close -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on hide missing arg" "$BIN" hide -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on unhide missing arg" "$BIN" unhide -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on quit missing arg" "$BIN" quit -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on resize missing size" "$BIN" resize front -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on resize --at + --center conflict" "$BIN" resize front 800x600 --at 0,0 --center --dry-run -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on tile missing preset" "$BIN" tile -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on tile invalid preset" "$BIN" tile bogus-preset --dry-run -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on tile bad --gap" "$BIN" tile left --gap -5 --dry-run -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on bad --timeout" "$BIN" raise front --timeout -1 --dry-run -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on hide with --raise" "$BIN" hide front --raise --dry-run -j

# 3. Live read-only queries
assert_exit 0 "running (human)" "$BIN" running
assert_json_expr 0 "isinstance(d['apps'], list) and d['count']==len(d['apps'])" "running -j structure" "$BIN" running -j
assert_json_expr 0 "isinstance(d['apps'], list) and d['count']>=1" "running --all -j structure" "$BIN" running --all -j
assert_exit 0 "list (human)" "$BIN" list
assert_json_expr 0 "isinstance(d['windows'], list) and d['count']==len(d['windows'])" "list -j structure" "$BIN" list -j
assert_json_expr 0 "all(w['onscreen'] for w in d['windows'])" "list --onscreen -j filter" "$BIN" list --onscreen -j
assert_exit 0 "front (human)" "$BIN" front
assert_json_expr 0 "'app' in d and 'window' in d" "front -j structure" "$BIN" front -j
assert_exit 0 "tree (human)" "$BIN" tree
assert_exit 0 "tree --ascii (human)" "$BIN" tree --ascii
assert_exit 0 "tree -q (flat paths)" "$BIN" tree -q
assert_json_expr 2 "d['success'] is False and d['code']==2" "tree rejects invalid --group" "$BIN" tree --group bogus -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "tree rejects negative --depth" "$BIN" tree --depth -1 -j
assert_json_expr 0 "d['success'] is True and d['tool']=='window-tool' and d['depth']==1 and d['root']['kind']=='root' and all('children' not in c for c in d['root'].get('children', []))" \
    "tree -L 1 stops at app level (no grandchildren)" "$BIN" tree --all-apps -L 1 -j
assert_json_expr 0 "d['success'] is True and d['group']=='display' and d['root']['kind']=='root'" \
    "tree --group display -j structure" "$BIN" tree --group display -L 2 -j
assert_json_expr 0 "d['success'] is True and d['node_count']<=3" \
    "tree --max-nodes 3 enforces total node cap" "$BIN" tree --all-apps --max-nodes 3 -j
if python3 - "$BIN" <<'PY'
import json, subprocess, sys
d = json.loads(subprocess.check_output([sys.argv[1], "tree", "--all-apps", "-L", "3", "-j"]))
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

# 4. Target errors (exit 1)
assert_json_expr 1 "d['success'] is False and d['code']==1" "Nonexistent app on raise" "$BIN" raise "NO_SUCH_APP_XYZ_999" -j
assert_json_expr 1 "d['success'] is False and d['code']==1" "Nonexistent app on hide" "$BIN" hide "NO_SUCH_APP_XYZ_999" -j
assert_json_expr 1 "d['success'] is False and d['code']==1" "Nonexistent app on quit" "$BIN" quit "NO_SUCH_APP_XYZ_999" -j
assert_json_expr 1 "d['success'] is False and d['code']==1" "Nonexistent window on focus" "$BIN" focus "NO_SUCH_WIN_XYZ_999" -j
assert_json_expr 1 "d['success'] is False and d['code']==1" "Nonexistent wid on focus" "$BIN" focus 999999999 -j
assert_json_expr 1 "d['success'] is False and d['code']==1" "Nonexistent display on list" "$BIN" list -d "NO_SUCH_DISPLAY_XYZ" -j

# 5. Safety guards / Refusals (exit 3)
assert_json_expr 3 "d['success'] is False and d['code']==3" "Refuse quit Finder without --force" "$BIN" quit Finder --dry-run -j
assert_json_expr 3 "d['success'] is False and d['code']==3" "Refuse quit --kill without --force" "$BIN" quit Finder --kill --dry-run -j
assert_json_expr 3 "d['success'] is False and d['code']==3" "Refuse close --all without --force" "$BIN" close Finder --all --dry-run -j

# 6. Dry-run & no-op transactions (non-destructive)
assert_json_expr 0 "d['success'] is True and d['dry_run'] is True and d['method']=='terminate'" "quit Finder --force --dry-run -j" "$BIN" quit Finder --force --dry-run -j
assert_json_expr 0 "d['success'] is True and d['dry_run'] is True and d['method']=='force_terminate'" "quit Finder --kill --force --dry-run -j" "$BIN" quit Finder --kill --force --dry-run -j

FRONT_APP=$(python3 -c 'import json,sys; d=json.loads(sys.stdin.read()); print(d["app"]["name"] if d.get("app") else "")' <<< "$("$BIN" front -j 2>/dev/null)" 2>/dev/null)
if [[ -n "$FRONT_APP" ]]; then
    assert_json_expr 0 "d['success'] is True and d['dry_run'] is True" "hide front --dry-run -j" "$BIN" hide front --dry-run -j
    assert_json_expr 0 "d['success'] is True and d['changed'] is False and d['hidden'] is False" "unhide front is no-op (changed:false)" "$BIN" unhide front -j
    assert_json_expr 0 "d['success'] is True and d['dry_run'] is True" "raise front --dry-run -j" "$BIN" raise front --dry-run -j
else
    print "  ⏭  front app dry-run checks skipped (no frontmost app)"
fi

PICK_WID=$(python3 -c 'import json,sys; ws=json.loads(sys.stdin.read()).get("windows",[]); on=[w for w in ws if w.get("onscreen")]; print((on or ws)[0]["wid"] if (on or ws) else "")' <<< "$("$BIN" list -j 2>/dev/null)" 2>/dev/null)
if [[ -n "$PICK_WID" ]]; then
    assert_json_expr 0 "d['success'] is True and d['dry_run'] is True" "focus <wid> --dry-run -j" "$BIN" focus "$PICK_WID" --dry-run -j
    assert_json_expr 0 "d['success'] is True and d['dry_run'] is True" "minimize <wid> --dry-run -j" "$BIN" minimize "$PICK_WID" --dry-run -j
    assert_json_expr 0 "d['success'] is True and d['dry_run'] is True" "unminimize <wid> --dry-run -j" "$BIN" unminimize "$PICK_WID" --dry-run -j
    assert_json_expr 0 "d['success'] is True and d['dry_run'] is True and d['closed_count']==1" "close <wid> --dry-run -j" "$BIN" close "$PICK_WID" --dry-run -j
    assert_json_expr 0 "d['success'] is True and d['dry_run'] is True" "resize <wid> 900x700 --dry-run -j" "$BIN" resize "$PICK_WID" 900x700 --dry-run -j
    assert_json_expr 0 "d['success'] is True and d['dry_run'] is True" "resize <wid> 80%x80% --center --dry-run -j" "$BIN" resize "$PICK_WID" 80%x80% --center --dry-run -j
    assert_json_expr 2 "d['success'] is False and d['code']==2" "resize <wid> invalid size" "$BIN" resize "$PICK_WID" not-a-size --dry-run -j
    assert_json_expr 0 "d['success'] is True and d['dry_run'] is True and d['preset']=='left'" "tile <wid> left --dry-run -j" "$BIN" tile "$PICK_WID" left --dry-run -j
    assert_json_expr 0 "d['success'] is True and d['dry_run'] is True and d['preset']=='right'" "tile right <wid> --dry-run -j (reversed arg order)" "$BIN" tile right "$PICK_WID" --dry-run -j
    assert_json_expr 0 "d['success'] is True and d['dry_run'] is True and d['preset']=='top-left'" "tile <wid> tl --gap 8 --dry-run -j" "$BIN" tile "$PICK_WID" tl --gap 8 --dry-run -j
    assert_json_expr 0 "d['success'] is True and d['dry_run'] is True and d['preset']=='center'" "tile center --dry-run -j (defaults to front)" "$BIN" tile center --dry-run -j
else
    print "  ⏭  window dry-run checks skipped (no visible windows)"
fi

# 6b. Wildcard, regex, and group-op contracts (non-destructive)
assert_json_expr 0 "isinstance(d['apps'], list)" "running -a glob (*)" "$BIN" running -a "*" -j
assert_json_expr 0 "isinstance(d['apps'], list)" "running -a regex (/.../)" "$BIN" running -a "/Terminal|Finder/" -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "running invalid regex exits 2" "$BIN" running -a "re:[unclosed" -j
assert_json_expr 0 "isinstance(d['windows'], list)" "list -a glob (*)" "$BIN" list -a "*" -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "list invalid regex exits 2" "$BIN" list --title "re:[unclosed" -j
assert_json_expr 3 "d['success'] is False and d['code']==3" "Refuse batch close '*' without --force" "$BIN" close "*" --dry-run -j
assert_json_expr 3 "d['success'] is False and d['code']==3" "Refuse batch close --app without --force" "$BIN" close --app Finder --dry-run -j
assert_json_expr 3 "d['success'] is False and d['code']==3" "Refuse batch quit '*' without --force" "$BIN" quit "*" --dry-run -j
assert_json_expr 3 "d['success'] is False and d['code']==3" "Refuse batch quit --app without --force" "$BIN" quit --app "Find*" --dry-run -j
assert_json_expr 0 "d['success'] is True and d['batch'] is True and d['dry_run'] is True and d['matched']>=1" "hide '*' --dry-run (wildcard batch)" "$BIN" hide "*" --dry-run -j
assert_json_expr 0 "d['success'] is True and d['batch'] is True and d['dry_run'] is True and d['matched']>=1" "unhide all --dry-run (all keyword batch)" "$BIN" unhide all --dry-run -j
if [[ -n "$PICK_WID" ]]; then
    assert_json_expr 0 "d['success'] is True and d['batch'] is True and d['dry_run'] is True and d['matched']>=1" "minimize '*' --dry-run (wildcard batch)" "$BIN" minimize "*" --dry-run -j
    assert_json_expr 0 "d['success'] is True and d['batch'] is True and d['dry_run'] is True and d['matched']>=1" "unminimize all --dry-run (all keyword batch)" "$BIN" unminimize all --dry-run -j
    assert_json_expr 0 "d['success'] is True and d['batch'] is True and d['dry_run'] is True and d['matched']>=1" "tile '*' maximize --dry-run (wildcard batch)" "$BIN" tile "*" maximize --dry-run -j
    assert_json_expr 0 "d['success'] is True and d['batch'] is True and d['dry_run'] is True and d['matched']>=1" "tile --all center --dry-run (--all batch)" "$BIN" tile --all center --dry-run -j
    assert_json_expr 0 "d['success'] is True and d['batch'] is True and d['dry_run'] is True and d['matched']>=1" "resize '*' 900x700 --dry-run (wildcard batch)" "$BIN" resize "*" 900x700 --dry-run -j
    assert_json_expr 0 "d['success'] is True and d['batch'] is True and d['dry_run'] is True and d['matched']>=1" "raise --all --dry-run (--all batch)" "$BIN" raise --all --dry-run -j
    PICK_APP=$(python3 -c 'import json,sys; ws=json.loads(sys.stdin.read()).get("windows",[]); print(ws[0]["app"] if ws else "")' <<< "$("$BIN" list -j 2>/dev/null)" 2>/dev/null)
    if [[ -n "$PICK_APP" ]]; then
        assert_json_expr 0 "d['success'] is True and d['batch'] is True and d['dry_run'] is True and d['matched']>=1" "tile --app <app> left --dry-run (app group op)" "$BIN" tile --app "$PICK_APP" left --dry-run -j
        assert_json_expr 0 "d['success'] is True and d['batch'] is True and d['dry_run'] is True and d['matched']>=1" "resize --app <app> 900x700 --dry-run (app group op)" "$BIN" resize --app "$PICK_APP" 900x700 --dry-run -j
        assert_json_expr 0 "d['success'] is True and d['batch'] is True and d['dry_run'] is True and d['matched']>=1" "minimize --app <app> --dry-run (app group op)" "$BIN" minimize --app "$PICK_APP" --dry-run -j
        # Dynamic multi-window layouts, default grid, ordered multi-select, --limit, --keep-focus
        assert_json_expr 0 "d['success'] is True and d['layout_kind']=='dynamic' and d['preset']=='grid' and d['dry_run'] is True and 'grid' in d" \
            "tile --app <app> --window <wid> --gap 0 --dry-run (default auto-grid)" \
            "$BIN" tile --app "$PICK_APP" --window "$PICK_WID" --gap 0 --dry-run -j
        assert_json_expr 0 "d['success'] is True and d['layout_kind']=='dynamic' and d['preset']=='grid' and d['matched']<=4 and d['dry_run'] is True" \
            "tile --all grid --limit 4 --keep-focus --dry-run" \
            "$BIN" tile --all grid --limit 4 --keep-focus --dry-run -j
        assert_json_expr 0 "d['success'] is True and d['layout_kind']=='dynamic' and d['preset']=='tri-column' and d['matched']<=3 and d['dry_run'] is True" \
            "tile --all tri-column --limit 3 --gap 8 --dry-run" \
            "$BIN" tile --all tri-column --limit 3 --gap 8 --dry-run -j
        assert_json_expr 0 "d['success'] is True and d['layout_kind']=='dynamic' and d['preset']=='grid:2x2' and d['grid']=={'rows':2,'cols':2}" \
            "tile --all grid:2x2 --dry-run" \
            "$BIN" tile --all grid:2x2 --dry-run -j
        assert_json_expr 0 "d['success'] is True and d['layout_kind']=='dynamic' and d['preset']=='main-left'" \
            "tile --all main-left --focused-first --dry-run" \
            "$BIN" tile --all main-left --focused-first --dry-run -j
    fi
    assert_json_expr 0 "isinstance(d['windows'], list)" "list --app current -j" "$BIN" list --app current -j
    assert_json_expr 2 "d['success'] is False and d['code']==2" "tile --limit 0 usage error" "$BIN" tile --all grid --limit 0 -j
    assert_json_expr 2 "d['success'] is False and d['code']==2" "tile --onscreen + --include-offscreen conflict" "$BIN" tile --all grid --onscreen --include-offscreen -j
fi

# 7. watch --initial NDJSON smoke test
if [[ -n "$FRONT_APP" ]]; then
    WATCH_LINE=$(python3 - "$BIN" <<'PY' 2>/dev/null
import subprocess, signal, sys
p = subprocess.Popen([sys.argv[1], "watch", "--initial", "-j"], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
try:
    line = p.stdout.readline().strip()
finally:
    p.send_signal(signal.SIGINT)
    try:
        p.wait(timeout=2)
    except Exception:
        p.kill()
print(line)
PY
    )
    if python3 -c "import json,sys; d=json.loads(sys.stdin.read()); assert d['event']=='initial' and 'at' in d and 'pid' in d and 'app' in d" <<< "$WATCH_LINE" 2>/dev/null; then
        print "  ✅ watch --initial -j emits valid NDJSON and exits cleanly on SIGINT"
        PASSED=$(( PASSED + 1 ))
    else
        print "  ❌ watch --initial -j check failed (output: ${WATCH_LINE[1,180]})"
        FAILED=$(( FAILED + 1 ))
    fi
fi

# 8. controls.json schema & safety contract
if python3 - "$HERE/controls.json" <<'PY'
import json, re, sys
m = json.load(open(sys.argv[1]))
assert m.get("tool") == "window-tool", "tool must be window-tool"
kinds = re.compile(r"^(on-off|percent|number|path|text|enum:[a-z0-9|_-]+)$")
names = set()
forbidden = {"close", "quit"}
for c in m["controls"]:
    n = c["name"]
    assert re.match(r"^[a-z0-9-]+$", n) and n not in names, f"bad or duplicate name {n}"
    names.add(n)
    assert isinstance(c.get("says"), str) and c["says"].strip(), f"{n}: says"
    assert ("do" in c) != ("get" in c), f"{n}: one of do or get"
    for key in ("do", "set", "get"):
        if key in c:
            assert c[key][0] not in forbidden, f"{n}: destructive verb {c[key][0]} must not be in controls.json"
    args = c.get("do") or c.get("set") or []
    assert "-j" in (c.get("do") or c.get("get")), f"{n}: -j required"
    if "set" in c:
        assert "-j" in c["set"], f"{n}: set must include -j"
    if any("{value}" in a for a in args):
        assert kinds.match(c.get("value", "")), f"{n}: value kind {c.get('value')}"
        assert isinstance(c.get("values"), str) and c["values"].strip(), f"{n}: values"
    if "fragile" in c:
        assert isinstance(c["fragile"], str) and c["fragile"].strip() and "\n" not in c["fragile"], f"{n}: fragile must be one line"
PY
then
    print "  ✅ controls.json schema & voice-safety contract"
    PASSED=$(( PASSED + 1 ))
else
    print "  ❌ controls.json schema check failed"
    FAILED=$(( FAILED + 1 ))
fi

# Verify every control's arguments parse (exit != 2) via dry-run / get
CTRL_OK=1
while IFS= read -r line; do
    [[ -z "$line" ]] && continue
    local cname="${line%%|*}"
    local rest="${line#*|}"
    local mode="${rest%%|*}"
    local argstr="${rest#*|}"
    local -a cargs
    cargs=(${=argstr})
    local ccode=0
    if [[ "$mode" == "get" ]]; then
        "$BIN" "${cargs[@]}" >/dev/null 2>&1 || ccode=$?
    else
        "$BIN" "${cargs[@]}" --dry-run >/dev/null 2>&1 || ccode=$?
    fi
    if [[ $ccode -eq 2 ]]; then
        print "  ❌ controls.json '$cname' ($mode) failed argument parsing (exit 2)"
        CTRL_OK=0
        FAILED=$(( FAILED + 1 ))
    fi
done < <(python3 - "$HERE/controls.json" <<'PY'
import json, sys
m = json.load(open(sys.argv[1]))
for c in m["controls"]:
    n = c["name"]
    if "get" in c:
        print(f"{n}|get|{' '.join(c['get'])}")
    if "set" in c:
        args = [a.replace("{value}", "Finder") for a in c["set"]]
        print(f"{n}|set|{' '.join(args)}")
    if "do" in c:
        val = "left" if str(c.get("value", "")).startswith("enum:") else "Finder"
        args = [a.replace("{value}", val) for a in c["do"]]
        print(f"{n}|do|{' '.join(args)}")
PY
)
if [[ $CTRL_OK -eq 1 ]]; then
    print "  ✅ all controls.json verbs parse cleanly (get & --dry-run)"
    PASSED=$(( PASSED + 1 ))
fi

# 9. jq compatibility check
if (( $+commands[jq] )); then
    if "$BIN" running -j | jq -e '.apps | type == "array"' >/dev/null 2>&1; then
        print "  ✅ jq pipeline compatibility (running -j | jq)"
        PASSED=$(( PASSED + 1 ))
    else
        print "  ❌ jq pipeline compatibility failed"
        FAILED=$(( FAILED + 1 ))
    fi
fi

print "\nSuite finished: $PASSED passed, $FAILED failed."
[[ $FAILED -eq 0 ]]
