#!/bin/zsh -f
# check.sh - hermetic regression & contract suite for defaults-tool.
# Uses isolated temp plist files and XDG dirs so user preferences are never mutated.

set -u
setopt NO_BG_NICE

HERE=${0:A:h}
REPO_DIR="${HERE:h:h}"
BIN="$HERE/defaults-tool"
SRC="$HERE/defaults-tool.swift"
CONTROLS="$HERE/controls.json"

if [[ ! -x "$BIN" || "$SRC" -nt "$BIN" ]]; then
    print "Compiling defaults-tool..."
    SUITE_VER="$(tr -d '[:space:]' < "$REPO_DIR/VERSION" 2>/dev/null || print 0.0.0-dev)"
    GIT_SHA="$(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || print unknown)"
    BUILD_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"
    BI="/tmp/defaults-check-build-info.$$.json"
    printf '{"suite_version":"%s","commit":"%s","dirty":true,"built_at":"%s"}\n' "$SUITE_VER" "$GIT_SHA" "$BUILD_UTC" > "$BI"
    swiftc -module-cache-path /tmp/mcache -O "$SRC" -o "$BIN" \
        -Xlinker -sectcreate -Xlinker __TEXT -Xlinker __build_info -Xlinker "$BI" || { rm -f "$BI"; exit 1; }
    rm -f "$BI"
fi

TMP_ROOT="$(mktemp -d /tmp/defaults-tool-check.XXXXXX)"
cleanup() { rm -rf "$TMP_ROOT"; }
trap cleanup EXIT INT TERM

export XDG_CONFIG_HOME="$TMP_ROOT/config"
export XDG_STATE_HOME="$TMP_ROOT/state"
PLIST_A="$TMP_ROOT/appA.plist"
PLIST_B="$TMP_ROOT/appB.plist"
MANIFEST="$TMP_ROOT/manifest.json"
MANIFEST_2="$TMP_ROOT/manifest2.json"

print "Running regression suite for defaults-tool..."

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
        print "  ❌ $desc (exit: expected $expected_exit, got $code; output: ${out[1,200]})"
        FAILED=$(( FAILED + 1 ))
        return
    fi
    if python3 -c "import json,sys; d=json.loads(sys.stdin.read()); assert ($py_check)" <<< "$out" 2>/dev/null; then
        print "  ✅ $desc"
        PASSED=$(( PASSED + 1 ))
    else
        print "  ❌ $desc (JSON check failed; output: ${out[1,200]})"
        FAILED=$(( FAILED + 1 ))
    fi
}

# 1. Version & Help Contract
assert_exit 0 "Version (-V)" "$BIN" -V
assert_exit 0 "Version (--version)" "$BIN" --version
assert_exit 0 "Version (version)" "$BIN" version
assert_json_expr 0 "d['name']=='defaults-tool' and d['suite']=='macos-gui' and 'suite_version' in d and 'commit' in d" \
    "Version JSON (-V -j)" "$BIN" -V -j
assert_exit 0 "Help (-h)" "$BIN" -h
assert_exit 0 "Help (--help)" "$BIN" --help
for sub in domains tree get set toggle delete search export diff audit apply snapshot rollback watch logs alias reload; do
    assert_exit 0 "Subcommand help ($sub --help)" "$BIN" "$sub" --help
    assert_exit 0 "Subcommand help (help $sub)" "$BIN" help "$sub"
done

# 2. Usage Errors & Safety Guards (exit 2 & exit 3)
assert_exit 2 "No arguments" "$BIN"
assert_exit 2 "Unknown command" "$BIN" bogus
assert_exit 2 "Unknown option" "$BIN" --invalid
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on unknown command" "$BIN" bogus -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on --apple + --third-party conflict" "$BIN" domains --apple --third-party -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on invalid regex" "$BIN" domains "[unclosed" --regex -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on invalid /regex/" "$BIN" domains "/[unclosed/" -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on invalid bool value" "$BIN" set "$PLIST_A" flag maybe --type bool -j
assert_json_expr 2 "d['success'] is False and d['code']==2" "JSON error on --last + --follow conflict" "$BIN" logs --last 10m --follow -j
assert_json_expr 3 "d['success'] is False and d['code']==3" "Safety guard: refuse delete whole domain without --force" "$BIN" delete "$PLIST_A" -j
assert_json_expr 3 "d['success'] is False and d['code']==3" "Safety guard: refuse apply --strict without --force" "$BIN" apply "$MANIFEST" --strict -j
assert_json_expr 3 "d['success'] is False and d['code']==3" "Safety guard: refuse snapshot delete all without --force" "$BIN" snapshot delete all -j

# 3. Exact Type Fidelity, Read-Back Transactions & Idempotency
assert_json_expr 0 "d['success'] is True and d['changed'] is True and d['confirmed'] is True and d['after'] is True and d['after_type']=='bool'" \
    "set bool (true)" "$BIN" set "$PLIST_A" enabled true -j
assert_json_expr 0 "d['success'] is True and d['changed'] is False and d['after'] is True and d['after_type']=='bool'" \
    "set bool idempotent no-op" "$BIN" set "$PLIST_A" enabled true -j
assert_json_expr 0 "d['success'] is True and d['changed'] is True and d['after'] is False and d['after_type']=='bool'" \
    "set bool preserves bool type with 'off'" "$BIN" set "$PLIST_A" enabled off -j
assert_json_expr 0 "d['success'] is True and d['type']=='bool' and d['value'] is False" \
    "get bool exact type" "$BIN" get "$PLIST_A" enabled -j
assert_json_expr 0 "d['success'] is True and d['after']==42 and d['after_type']=='int'" \
    "set int" "$BIN" set "$PLIST_A" count 42 -j
assert_json_expr 0 "d['success'] is True and d['after']==-7 and d['after_type']=='int'" \
    "set negative int" "$BIN" set "$PLIST_A" offset -7 -j
assert_json_expr 0 "d['success'] is True and abs(d['after']-3.25)<1e-6 and d['after_type']=='float'" \
    "set float" "$BIN" set "$PLIST_A" ratio 3.25 -j
assert_json_expr 0 "d['success'] is True and d['after']=='hello world' and d['after_type']=='string'" \
    "set string" "$BIN" set "$PLIST_A" greeting "hello world" -j
assert_json_expr 0 "d['success'] is True and d['after_type']=='date' and d['after']['\$type']=='date'" \
    "set date (ISO-8601)" "$BIN" set "$PLIST_A" launched "2026-12-09T01:00:00Z" --type date -j
assert_json_expr 0 "d['success'] is True and d['after_type']=='data' and d['after']['\$type']=='data' and d['after']['base64']=='AQID'" \
    "set data (hex)" "$BIN" set "$PLIST_A" blob "hex:010203" --type data -j
assert_json_expr 0 "d['success'] is True and d['after_type']=='dict' and d['after']['theme']=='dark'" \
    "set dict via JSON" "$BIN" set "$PLIST_A" ui '{"theme":"dark","items":["a","b"]}' --type dict -j

# 4. Nested --path Read/Write/Delete & --default Fallback
assert_json_expr 0 "d['success'] is True and d['value']=='dark' and d['path']=='theme'" \
    "get nested --path dict key" "$BIN" get "$PLIST_A" ui --path theme -j
assert_json_expr 0 "d['success'] is True and d['value']=='b'" \
    "get nested --path array index" "$BIN" get "$PLIST_A" ui --path items.1 -j
assert_json_expr 0 "d['success'] is True and d['changed'] is True and d['after']=='light'" \
    "set nested --path dict key" "$BIN" set "$PLIST_A" ui light --path theme -j
assert_json_expr 0 "d['success'] is True and d['value']=='light'" \
    "verify nested --path read-back" "$BIN" get "$PLIST_A" ui --path theme -j
assert_json_expr 0 "d['success'] is True and d['changed'] is True" \
    "delete nested --path dict key" "$BIN" delete "$PLIST_A" ui --path theme -j
assert_json_expr 1 "d['success'] is False and d['found'] is False" \
    "get missing key exits 1" "$BIN" get "$PLIST_A" no_such_key -j
assert_json_expr 0 "d['success'] is True and d['found'] is False and d['defaulted'] is True and d['value'] is False" \
    "get missing key with --default returns fallback" "$BIN" get "$PLIST_A" no_such_key --default false -j

# 5. Toggle & Dry-Run
assert_json_expr 0 "d['success'] is True and d['action']=='toggle' and d['value'] is True and d['changed'] is True" \
    "toggle bool false -> true" "$BIN" toggle "$PLIST_A" enabled -j
assert_json_expr 0 "d['success'] is True and d['dry_run'] is True and d['changed'] is True and d['after']==99" \
    "set --dry-run does not write" "$BIN" set "$PLIST_A" count 99 --dry-run -j
assert_json_expr 0 "d['value']==42" \
    "verify --dry-run left original value intact" "$BIN" get "$PLIST_A" count -j

# 6. Search (wildcard + regex) & Whole-Domain Get
assert_json_expr 0 "d['count']>=1 and any(m['key']=='greeting' for m in d['matches'])" \
    "search --domain file with glob" "$BIN" search "greet*" -d "$PLIST_A" -j
assert_json_expr 0 "d['count']>=1 and any(m['key']=='greeting' for m in d['matches'])" \
    "search --values-only regex" "$BIN" search "/hello/" -d "$PLIST_A" --values-only -j
assert_json_expr 0 "d['count']>=5 and 'enabled' in d['values'] and d['types']['enabled']=='bool'" \
    "get whole domain -j" "$BIN" get "$PLIST_A" -j

# 6b. Hierarchical Tree View (depth, limit, max-nodes, group, keys-only, ascii, diff overlay, quiet, leaf 1:1 fidelity)
assert_json_expr 2 "d['success'] is False and d['code']==2" \
    "tree rejects invalid --group" "$BIN" tree "$PLIST_A" --group bogus -j
assert_json_expr 2 "d['success'] is False and d['code']==2" \
    "tree rejects negative --depth" "$BIN" tree "$PLIST_A" --depth -1 -j
assert_json_expr 0 "d['tool']=='defaults-tool' and d['depth']==1 and all('children' not in c for c in d['root']['children'])" \
    "tree -L 1 stops at domain level (no grandchildren)" "$BIN" tree "$PLIST_A" -L 1 -j
assert_json_expr 0 "d['root']['children'][0]['truncated'] is True and len(d['root']['children'][0]['children'])==2 and d['root']['children'][0]['omitted']>=4" \
    "tree --limit 2 enforces exact child cap & omitted count" "$BIN" tree "$PLIST_A" -L 2 --limit 2 -j
assert_json_expr 0 "d['node_count']<=4 and d['truncated'] is True" \
    "tree --max-nodes 4 enforces total node budget" "$BIN" tree "$PLIST_A" -L 3 --max-nodes 4 -j
assert_json_expr 0 "d['group']=='vendor' and d['root']['children'][0]['kind']=='group' and d['root']['children'][0]['name']=='files'" \
    "tree --group vendor groups file plist under files" "$BIN" tree "$PLIST_A" --group vendor -L 2 -j
assert_json_expr 0 "all('value' not in k for k in d['root']['children'][0]['children'])" \
    "tree --keys-only omits leaf values in JSON" "$BIN" tree "$PLIST_A" -L 2 --keys-only -j
assert_exit 0 "tree --ascii human rendering" "$BIN" tree "$PLIST_A" -L 3 --ascii
if "$BIN" tree "$PLIST_A" -L 4 -q | grep -q "ui/items/1=b"; then
    print "  ✅ tree -q emits flat nested path lines (domain/key/nested=value)"
    PASSED=$(( PASSED + 1 ))
else
    print "  ❌ tree -q missing expected nested path line"
    FAILED=$(( FAILED + 1 ))
fi
# Verify tree leaf node matches get -j 1:1 and node_count invariant holds
if python3 - "$BIN" "$PLIST_A" <<'PY'
import json, subprocess, sys
bin_p, plist = sys.argv[1], sys.argv[2]
tree = json.loads(subprocess.check_output([bin_p, "tree", plist, "-L", "4", "--limit", "0", "--max-nodes", "0", "-j"]))
def count_nodes(n):
    return 1 + sum(count_nodes(c) for c in n.get("children", []))
assert count_nodes(tree["root"]) == tree["node_count"], "node_count invariant failed"
dom_node = tree["root"]["children"][0]
by_key = {c["name"]: c for c in dom_node["children"]}
got = json.loads(subprocess.check_output([bin_p, "get", plist, "count", "-j"]))
assert by_key["count"]["type"] == got["type"] and by_key["count"]["value"] == got["value"]
PY
then
    print "  ✅ tree -j satisfies node_count invariant and 1:1 leaf fidelity with get -j"
    PASSED=$(( PASSED + 1 ))
else
    print "  ❌ tree -j invariant/fidelity check failed"
    FAILED=$(( FAILED + 1 ))
fi

# 7. Export, Diff, Audit/Check, Stdin Piping, Apply + Auto-Snapshot + Exact Rollback
assert_json_expr 0 "d['success'] is True and d['domain_count']==1 and d['key_count']>=6" \
    "export plist to manifest file" "$BIN" export "$PLIST_A" -o "$MANIFEST" -j
assert_json_expr 0 "d['compliant'] is True and d['summary']['changes']==0" \
    "audit matches exported manifest (exit 0)" "$BIN" audit "$MANIFEST" -j

# Mutate live plist & verify audit detects drift + missing + delete_pending
"$BIN" set "$PLIST_A" count 100 -q
"$BIN" set "$PLIST_A" brand_new_key "added" -q
"$BIN" delete "$PLIST_A" greeting -q
assert_json_expr 1 "d['compliant'] is False and d['summary']['drift']==1 and d['summary']['missing']==1" \
    "audit detects drift & missing key (exit 1)" "$BIN" audit "$MANIFEST" -j
assert_json_expr 0 "any(k.get('diff_status')=='drift' for k in d['root']['children'][0]['children']) and any(k.get('diff_status')=='missing' for k in d['root']['children'][0]['children'])" \
    "tree --diff overlays drift and missing statuses onto live tree" "$BIN" tree "$PLIST_A" --diff "$MANIFEST" -L 2 -j
assert_json_expr 0 "d['compliant'] is False and d['summary']['extra']==1" \
    "diff --strict detects extra key (exit 0)" "$BIN" diff "$MANIFEST" --strict -j

# Export --keys-from refreshes exact tracked keys
assert_json_expr 0 "d['success'] is True" \
    "export --keys-from existing manifest" "$BIN" export --keys-from "$MANIFEST" -o "$MANIFEST_2" -j
assert_json_expr 0 "d['compliant'] is False" \
    "diff two manifest files directly" "$BIN" diff "$MANIFEST" "$MANIFEST_2" -j

# Apply via stdin piping with $delete directive + new key, then rollback restores exact pre-apply state!
PIPE_MANIFEST="{\"$PLIST_A\":{\"count\":777,\"ephemeral\":\"temp\",\"offset\":{\"\$delete\":true}}}"
OUT_APPLY="$(print -r -- "$PIPE_MANIFEST" | "$BIN" apply - -j 2>/dev/null)"
if python3 -c "import json,sys; d=json.loads(sys.stdin.read()); assert d['success'] is True and d['summary']['applied']==3 and 'snapshot_id' in d" <<< "$OUT_APPLY" 2>/dev/null; then
    print "  ✅ apply from stdin (-) with \$delete and auto-snapshot"
    PASSED=$(( PASSED + 1 ))
else
    print "  ❌ apply from stdin (-) failed (output: ${OUT_APPLY[1,200]})"
    FAILED=$(( FAILED + 1 ))
fi
assert_json_expr 0 "d['value']==777" "verify apply wrote count=777" "$BIN" get "$PLIST_A" count -j
assert_json_expr 0 "d['value']=='temp'" "verify apply created ephemeral" "$BIN" get "$PLIST_A" ephemeral -j
assert_json_expr 1 "d['found'] is False" "verify apply deleted offset via \$delete" "$BIN" get "$PLIST_A" offset -j

# Snapshot list & exact rollback (restores count=100, offset=-7, AND removes ephemeral!)
assert_json_expr 0 "d['count']>=1" "snapshot list shows pre-apply snapshot" "$BIN" snapshot list -j
assert_json_expr 0 "d['success'] is True and d['summary']['applied']==3" \
    "rollback latest restores prior values and deletes newly created keys" "$BIN" rollback latest -j
assert_json_expr 0 "d['value']==100" "rollback restored count=100" "$BIN" get "$PLIST_A" count -j
assert_json_expr 0 "d['value']==-7" "rollback restored offset=-7" "$BIN" get "$PLIST_A" offset -j
assert_json_expr 1 "d['found'] is False" "rollback removed newly created ephemeral key" "$BIN" get "$PLIST_A" ephemeral -j

# 8. Manual Snapshot Save / Show / Delete & Domain Delete --force
assert_json_expr 0 "d['success'] is True and d['domain_count']==1" \
    "snapshot save with label" "$BIN" snapshot save "$PLIST_A" --name "golden" -j
assert_json_expr 0 "d['schema_version']==1 and '$PLIST_A' in d['domains']" \
    "snapshot show latest" "$BIN" snapshot show latest -j
assert_json_expr 0 "d['success'] is True and d['action']=='delete_domain' and d['deleted_keys']>=1" \
    "delete whole domain with --force" "$BIN" delete "$PLIST_A" --force -j

# 9. Aliases (isolated XDG_CONFIG_HOME)
assert_json_expr 0 "d['success'] is True and d['name']=='mytest'" \
    "alias set user alias" "$BIN" alias set mytest "$PLIST_B" -j
assert_json_expr 0 "d['user']['mytest']=='$PLIST_B'" \
    "alias list includes user alias" "$BIN" alias list -j
assert_json_expr 0 "d['success'] is True and d['changed'] is True" \
    "alias remove user alias" "$BIN" alias remove mytest -j

# 10. Live Watch (--initial and --once NDJSON on plist mutation)
"$BIN" set "$PLIST_B" watch_key 1 -q
WATCH_FILE="$TMP_ROOT/watch.out"
"$BIN" watch "$PLIST_B" --initial --once --interval 0.1 -j > "$WATCH_FILE" 2>/dev/null &
WPID=$!
sleep 0.25
"$BIN" set "$PLIST_B" watch_key 2 -q
# Wait up to 3s for --once to exit cleanly
for _ in {1..30}; do
    kill -0 "$WPID" 2>/dev/null || break
    sleep 0.1
done
if kill -0 "$WPID" 2>/dev/null; then
    kill -INT "$WPID" 2>/dev/null
fi
wait "$WPID" 2>/dev/null
if python3 - "$WATCH_FILE" <<'PY'
import json, sys
lines = [l for l in open(sys.argv[1]).read().splitlines() if l.strip()]
assert len(lines) >= 2, f"expected >=2 lines, got {lines}"
e0 = json.loads(lines[0])
e1 = json.loads(lines[1])
assert e0["event"] == "initial"
assert e1["event"] == "changed" and e1["key"] == "watch_key" and e1["before"] == 1 and e1["after"] == 2
PY
then
    print "  ✅ watch --initial --once -j streams exact key-level NDJSON diff and exits cleanly"
    PASSED=$(( PASSED + 1 ))
else
    print "  ❌ watch --initial --once -j failed (output: $(cat "$WATCH_FILE" 2>/dev/null))"
    FAILED=$(( FAILED + 1 ))
fi

# 11. Domains & Reload dry-run
assert_json_expr 0 "d['success'] is True and isinstance(d['domains'], list) and d['count']>=1" \
    "domains -j returns domain list" "$BIN" domains -j
assert_json_expr 0 "d['success'] is True and d['action']=='reload' and d['dry_run'] is True" \
    "reload dock --dry-run -j" "$BIN" reload dock --dry-run -j

# 12. controls.json Schema Validation (AGENT.md contract)
if python3 - "$CONTROLS" <<'PY'
import json, re, sys
with open(sys.argv[1]) as f:
    m = json.load(f)
assert m.get("tool") == "defaults-tool"
ctrls = m.get("controls", [])
assert len(ctrls) >= 4
valid_kinds = re.compile(r"^(on-off|percent|number|path|text|enum:[a-z0-9|_-]+)$")
for c in ctrls:
    assert re.match(r"^[a-z0-9-]+$", c["name"]), f"bad name {c['name']}"
    assert isinstance(c.get("says"), str) and c["says"].strip()
    assert ("do" in c) ^ ("get" in c)
    if "value" in c:
        assert valid_kinds.match(c["value"]), f"bad value kind {c['value']}"
    # Ensure no --force destructive verb is exposed to voice controls
    for k in ("get", "set", "do"):
        if k in c:
            assert "--force" not in c[k], f"--force must not appear in {c['name']}"
PY
then
    print "  ✅ controls.json schema valid"
    PASSED=$(( PASSED + 1 ))
else
    print "  ❌ controls.json schema validation failed"
    FAILED=$(( FAILED + 1 ))
fi

# 13. jq Pipeline Compatibility
if (( $+commands[jq] )); then
    if "$BIN" get "$PLIST_B" -j | jq -e '.success == true and .values.watch_key == 2' >/dev/null 2>&1; then
        print "  ✅ jq pipeline compatibility (get -j | jq)"
        PASSED=$(( PASSED + 1 ))
    else
        print "  ❌ jq pipeline compatibility failed"
        FAILED=$(( FAILED + 1 ))
    fi
fi

print "\nSuite finished: $PASSED passed, $FAILED failed."
[[ $FAILED -eq 0 ]]
