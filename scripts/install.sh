#!/bin/zsh

set -e

# Default installation paths
DEFAULT_BIN_DIR="$HOME/.local/bin"
DEFAULT_COMPLETION_DIR="$HOME/.zsh/completions"

REPO_DIR="${0:A:h:h}"
BIN_DIR="${INSTALL_BIN_DIR:-$DEFAULT_BIN_DIR}"
COMP_DIR="${INSTALL_COMP_DIR:-$DEFAULT_COMPLETION_DIR}"

DRY_RUN=0
UNINSTALL=0
FORCE=0
REBUILD=0

usage() {
    cat <<EOF
Usage:
  ./scripts/install.sh [options]

Options:
  --bin-dir <dir>        Directory to install executables (default: $DEFAULT_BIN_DIR)
  --comp-dir <dir>       Directory to install completions (default: $DEFAULT_COMPLETION_DIR)
  --uninstall            Remove symlinked tools and completions
  --rebuild              Force recompile all Swift tools with fresh build provenance
  -n, --dry-run          Show what would be installed/removed without doing it
  --force                Install even while one of the tools is running
  -h, --help             Show this help message

Description:
  Installs individual macOS GUI tools, composed multi-tool workflows
  (workflows/*), the read-only macos-gui suite index CLI, and their zsh
  autocompletions. Each tool and workflow remains an independent utility
  (no monolithic wrapper).
  Embeds suite SemVer (from VERSION), git commit SHA, and UTC build timestamp
  into compiled Swift tools that declare build provenance.

  It refuses (exit 3) while any of the tools is running (a watch, a wallpaper
  rotation, a call from topic-get) and lists them: a Swift rebuild rewrites the
  binary in place, which can kill the process running it. --force skips that.
EOF
}

while (( $# )); do
    case "$1" in
        -h|--help)
            usage
            exit 0
            ;;
        -n|--dry-run)
            DRY_RUN=1
            shift
            ;;
        --uninstall)
            UNINSTALL=1
            shift
            ;;
        --rebuild)
            REBUILD=1
            shift
            ;;
        --force)
            FORCE=1
            shift
            ;;
        --bin-dir)
            shift
            BIN_DIR="$1"
            shift
            ;;
        --comp-dir)
            shift
            COMP_DIR="$1"
            shift
            ;;
        *)
            print -u2 "error: unknown argument '$1'"
            usage
            exit 1
            ;;
    esac
done

BUILD_INFO_JSON=""
cleanup_build_info() {
    if [[ -n "$BUILD_INFO_JSON" && -f "$BUILD_INFO_JSON" ]]; then
        rm -f "$BUILD_INFO_JSON"
    fi
}
trap cleanup_build_info EXIT INT TERM

generate_build_info() {
    local suite_ver="0.0.0-dev"
    if [[ -f "$REPO_DIR/VERSION" ]]; then
        suite_ver="$(tr -d '[:space:]' < "$REPO_DIR/VERSION")"
    fi
    local git_sha="unknown"
    local git_dirty="false"
    if command -v git >/dev/null 2>&1 && git -C "$REPO_DIR" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
        git_sha="$(git -C "$REPO_DIR" rev-parse --short HEAD 2>/dev/null || print unknown)"
        if [[ -n "$(git -C "$REPO_DIR" status --porcelain 2>/dev/null)" ]]; then
            git_dirty="true"
        fi
    fi
    local build_utc="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

    BUILD_INFO_JSON="/tmp/macos-gui-build-info.$$.json"
    printf '{"suite_version":"%s","commit":"%s","dirty":%s,"built_at":"%s"}\n' \
        "$suite_ver" "$git_sha" "$git_dirty" "$build_utc" > "$BUILD_INFO_JSON"
}

REPO_GIT_DIRTY="false"
if command -v git >/dev/null 2>&1 && git -C "$REPO_DIR" rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    if [[ -n "$(git -C "$REPO_DIR" status --porcelain 2>/dev/null)" ]]; then
        REPO_GIT_DIRTY="true"
    fi
fi

needs_build() {
    local src="$1"
    local bin="$2"
    local extra="${3:-}"
    local link="$BIN_DIR/${bin:t}"
    if (( REBUILD )); then return 0; fi
    if [[ ! -x "$bin" || "$src" -nt "$bin" ]]; then return 0; fi
    # Any newly added or unlinked tool always builds fresh during install.
    if [[ ! -L "$link" || "$(readlink "$link" 2>/dev/null || true)" != "$bin" ]]; then return 0; fi
    if [[ -f "$REPO_DIR/VERSION" && "$REPO_DIR/VERSION" -nt "$bin" ]]; then return 0; fi
    if [[ -n "$extra" && -f "$extra" && "$extra" -nt "$bin" ]]; then return 0; fi
    # Rebuild dirty test binaries (e.g. from check.sh) once the working tree is clean.
    if [[ "$REPO_GIT_DIRTY" == "false" ]] && LC_ALL=C grep -qa '"dirty":true' "$bin" 2>/dev/null; then return 0; fi
    return 1
}

# Compile Swift tools if needed
compile_tools() {
    local bg_src="$REPO_DIR/tools/background-tool/background-tool.swift"
    local bg_bin="$REPO_DIR/tools/background-tool/background-tool"
    local hc_src="$REPO_DIR/tools/hot-corner-tool/hot-corner-tool.swift"
    local hc_bin="$REPO_DIR/tools/hot-corner-tool/hot-corner-tool"
    local disp_src="$REPO_DIR/tools/display-tool/display-tool.swift"
    local disp_bin="$REPO_DIR/tools/display-tool/display-tool"
    local sp_src="$REPO_DIR/tools/spaces-tool/spaces-tool.swift"
    local sp_bin="$REPO_DIR/tools/spaces-tool/spaces-tool"
    local sc_src="$REPO_DIR/tools/screenshot-tool/screenshot-tool.swift"
    local sc_bin="$REPO_DIR/tools/screenshot-tool/screenshot-tool"
    local bt_src="$REPO_DIR/tools/bluetooth-tool/bluetooth-tool.swift"
    local bt_bin="$REPO_DIR/tools/bluetooth-tool/bluetooth-tool"
    local bt_plist="$REPO_DIR/tools/bluetooth-tool/Info.plist"
    local def_src="$REPO_DIR/tools/defaults-tool/defaults-tool.swift"
    local def_bin="$REPO_DIR/tools/defaults-tool/defaults-tool"
    local au_src="$REPO_DIR/tools/audio-tool/audio-tool.swift"
    local au_bin="$REPO_DIR/tools/audio-tool/audio-tool"
    local au_plist="$REPO_DIR/tools/audio-tool/Info.plist"
    local sf_src="$REPO_DIR/tools/spotify-tool/spotify-tool.swift"
    local sf_bin="$REPO_DIR/tools/spotify-tool/spotify-tool"
    local sf_plist="$REPO_DIR/tools/spotify-tool/Info.plist"
    local win_src="$REPO_DIR/tools/window-tool/window-tool.swift"
    local win_bin="$REPO_DIR/tools/window-tool/window-tool"

    # `if` blocks, not `(( ! DRY_RUN )) && ...`: under `set -e` a false `&&` as a function's
    # last status aborts the script in --dry-run.
    if command -v swiftc >/dev/null 2>&1; then
        if (( ! DRY_RUN )); then generate_build_info; fi

        if [[ -f "$bg_src" ]] && needs_build "$bg_src" "$bg_bin"; then
            print "🔨 Compiling native background-tool..."
            if (( ! DRY_RUN )); then
                swiftc -module-cache-path /tmp/mcache -O "$bg_src" -o "$bg_bin" \
                    -Xlinker -sectcreate -Xlinker __TEXT -Xlinker __build_info -Xlinker "$BUILD_INFO_JSON"
            fi
        fi
        if [[ -f "$hc_src" ]] && needs_build "$hc_src" "$hc_bin"; then
            print "🔨 Compiling native hot-corner-tool..."
            if (( ! DRY_RUN )); then
                swiftc -module-cache-path /tmp/mcache -O "$hc_src" -o "$hc_bin" \
                    -Xlinker -sectcreate -Xlinker __TEXT -Xlinker __build_info -Xlinker "$BUILD_INFO_JSON"
            fi
        fi
        if [[ -f "$def_src" ]] && needs_build "$def_src" "$def_bin"; then
            print "🔨 Compiling native defaults-tool..."
            if (( ! DRY_RUN )); then
                swiftc -module-cache-path /tmp/mcache -O "$def_src" -o "$def_bin" \
                    -Xlinker -sectcreate -Xlinker __TEXT -Xlinker __build_info -Xlinker "$BUILD_INFO_JSON"
            fi
        fi
        if [[ -f "$disp_src" ]] && needs_build "$disp_src" "$disp_bin"; then
            print "🔨 Compiling native display-tool..."
            if (( ! DRY_RUN )); then
                swiftc -module-cache-path /tmp/mcache -O "$disp_src" -o "$disp_bin" \
                    -Xlinker -sectcreate -Xlinker __TEXT -Xlinker __build_info -Xlinker "$BUILD_INFO_JSON"
            fi
        fi
        if [[ -f "$sp_src" ]] && needs_build "$sp_src" "$sp_bin"; then
            print "🔨 Compiling native spaces-tool..."
            if (( ! DRY_RUN )); then
                swiftc -module-cache-path /tmp/mcache -O "$sp_src" -o "$sp_bin" \
                    -Xlinker -sectcreate -Xlinker __TEXT -Xlinker __build_info -Xlinker "$BUILD_INFO_JSON"
            fi
        fi
        if [[ -f "$sc_src" ]] && needs_build "$sc_src" "$sc_bin"; then
            print "🔨 Compiling native screenshot-tool..."
            if (( ! DRY_RUN )); then
                swiftc -module-cache-path /tmp/mcache -O "$sc_src" -o "$sc_bin" \
                    -Xlinker -sectcreate -Xlinker __TEXT -Xlinker __build_info -Xlinker "$BUILD_INFO_JSON"
            fi
        fi
        # Info.plist is embedded (NSBluetoothAlwaysUsageDescription) so the binary can get its own TCC prompt.
        if [[ -f "$bt_src" ]] && needs_build "$bt_src" "$bt_bin" "$bt_plist"; then
            print "🔨 Compiling native bluetooth-tool (embedding Info.plist)..."
            if (( ! DRY_RUN )); then
                swiftc -module-cache-path /tmp/mcache -O "$bt_src" -o "$bt_bin" \
                    -Xlinker -sectcreate -Xlinker __TEXT -Xlinker __info_plist -Xlinker "$bt_plist" \
                    -Xlinker -sectcreate -Xlinker __TEXT -Xlinker __build_info -Xlinker "$BUILD_INFO_JSON"
            fi
        fi
        # Info.plist is embedded (NSMicrophoneUsageDescription) so the binary can get its own TCC prompt.
        if [[ -f "$au_src" ]] && needs_build "$au_src" "$au_bin" "$au_plist"; then
            print "🔨 Compiling native audio-tool (embedding Info.plist)..."
            if (( ! DRY_RUN )); then
                swiftc -module-cache-path /tmp/mcache -O "$au_src" -o "$au_bin" \
                    -Xlinker -sectcreate -Xlinker __TEXT -Xlinker __info_plist -Xlinker "$au_plist" \
                    -Xlinker -sectcreate -Xlinker __TEXT -Xlinker __build_info -Xlinker "$BUILD_INFO_JSON"
            fi
        fi
        # Info.plist is embedded (NSAppleEventsUsageDescription) so the binary can get its own TCC prompt.
        if [[ -f "$sf_src" ]] && needs_build "$sf_src" "$sf_bin" "$sf_plist"; then
            print "🔨 Compiling native spotify-tool (embedding Info.plist)..."
            if (( ! DRY_RUN )); then
                swiftc -module-cache-path /tmp/mcache -O "$sf_src" -o "$sf_bin" \
                    -Xlinker -sectcreate -Xlinker __TEXT -Xlinker __info_plist -Xlinker "$sf_plist" \
                    -Xlinker -sectcreate -Xlinker __TEXT -Xlinker __build_info -Xlinker "$BUILD_INFO_JSON"
            fi
        fi
        if [[ -f "$win_src" ]] && needs_build "$win_src" "$win_bin"; then
            print "🔨 Compiling native window-tool..."
            if (( ! DRY_RUN )); then
                swiftc -module-cache-path /tmp/mcache -O "$win_src" -o "$win_bin" \
                    -Xlinker -sectcreate -Xlinker __TEXT -Xlinker __build_info -Xlinker "$BUILD_INFO_JSON"
            fi
        fi
    else
        print "⚠️  swiftc not found, skipping Swift compilation."
    fi
}

install_symlink() {
    local src="$1"
    local dest="$2"

    if (( UNINSTALL )); then
        if [[ -L "$dest" || -f "$dest" ]]; then
            if (( DRY_RUN )); then
                print "  🗑  [dry-run] Remove $dest"
            else
                print "  🗑  Removing $dest"
                rm -f "$dest"
            fi
        fi
        return 0
    fi

    if (( DRY_RUN )); then
        print "  🔗 [dry-run] Link $src -> $dest"
    else
        mkdir -p "${dest:h}"
        ln -sf "$src" "$dest"
        print "  🔗 Linked $dest -> $src"
    fi
}

# Tools to link: <source_path>:<dest_name>
typeset -a tools
tools=(
    "$REPO_DIR/tools/airplay-tool/airplay-tool:airplay-tool"
    "$REPO_DIR/tools/audio-tool/audio-tool:audio-tool"
    "$REPO_DIR/tools/background-tool/background-tool:background-tool"
    "$REPO_DIR/tools/bluetooth-tool/bluetooth-tool:bluetooth-tool"
    "$REPO_DIR/tools/defaults-tool/defaults-tool:defaults-tool"
    "$REPO_DIR/tools/display-tool/display-tool:display-tool"
    "$REPO_DIR/tools/hot-corner-tool/hot-corner-tool:hot-corner-tool"
    "$REPO_DIR/tools/screenshot-tool/screenshot-tool:screenshot-tool"
    "$REPO_DIR/tools/spaces-tool/spaces-tool:spaces-tool"
    "$REPO_DIR/tools/spotify-tool/spotify-tool:spotify-tool"
    "$REPO_DIR/tools/window-tool/window-tool:window-tool"
)

# Completions to link: <source_path>:<dest_name>
typeset -a completions
completions=(
    "$REPO_DIR/tools/airplay-tool/_airplay-tool:_airplay-tool"
    "$REPO_DIR/tools/audio-tool/_audio-tool:_audio-tool"
    "$REPO_DIR/tools/background-tool/_background-tool:_background-tool"
    "$REPO_DIR/tools/bluetooth-tool/_bluetooth-tool:_bluetooth-tool"
    "$REPO_DIR/tools/defaults-tool/_defaults-tool:_defaults-tool"
    "$REPO_DIR/tools/display-tool/_display-tool:_display-tool"
    "$REPO_DIR/tools/hot-corner-tool/_hot-corner-tool:_hot-corner-tool"
    "$REPO_DIR/tools/screenshot-tool/_screenshot-tool:_screenshot-tool"
    "$REPO_DIR/tools/spaces-tool/_spaces-tool:_spaces-tool"
    "$REPO_DIR/tools/spotify-tool/_spotify-tool:_spotify-tool"
    "$REPO_DIR/tools/window-tool/_window-tool:_window-tool"
)

# Composed workflows auto-discovered from workflows/<name>/<name>
typeset -a workflows
workflows=()
if [[ -d "$REPO_DIR/workflows" ]]; then
    for wf_dir in "$REPO_DIR/workflows/"*(/N); do
        wf_name="${wf_dir:t}"
        if [[ -f "$wf_dir/$wf_name" ]]; then
            workflows+=("$wf_dir/$wf_name:$wf_name")
        fi
        if [[ -f "$wf_dir/_$wf_name" ]]; then
            completions+=("$wf_dir/_$wf_name:_$wf_name")
        fi
    done
fi

# Suite index CLI (read-only discovery & status)
typeset -a suite_bins
suite_bins=()
if [[ -f "$REPO_DIR/scripts/macos-gui/macos-gui" ]]; then
    suite_bins+=("$REPO_DIR/scripts/macos-gui/macos-gui:macos-gui")
fi
if [[ -f "$REPO_DIR/scripts/macos-gui/_macos-gui" ]]; then
    completions+=("$REPO_DIR/scripts/macos-gui/_macos-gui:_macos-gui")
fi

# Obsolete legacy symlinks pointing into this repo to clean up on install
typeset -a legacy_tools
legacy_tools=(
    "$BIN_DIR/background-set"
    "$BIN_DIR/background_set"
    "$BIN_DIR/display_ctl"
    "$BIN_DIR/airplay"
    "$BIN_DIR/airplay_connect"
    "$BIN_DIR/bluetooth"
    "$BIN_DIR/audio"
    "$BIN_DIR/clipboard-network"
)

typeset -a legacy_completions
legacy_completions=(
    "$COMP_DIR/_background-set"
    "$COMP_DIR/_background_set"
    "$COMP_DIR/_display_ctl"
    "$COMP_DIR/_airplay"
    "$COMP_DIR/_airplay_connect"
    "$COMP_DIR/_bluetooth"
    "$COMP_DIR/_audio"
    "$COMP_DIR/_clipboard-network"
)

clean_legacy() {
    local target="$1"
    if [[ -L "$target" ]]; then
        local dest="$(readlink "$target" 2>/dev/null || true)"
        if [[ "$dest" == "$REPO_DIR"* ]]; then
            if (( DRY_RUN )); then
                print "  🧹 [dry-run] Remove legacy $target"
            else
                print "  🧹 Removed legacy $target"
                rm -f "$target"
            fi
        fi
    fi
}

# Processes running any of the tools right now, as "pid command", one per line.
tools_in_use() {
    local -a names
    local entry
    for entry in "${tools[@]}"; do
        names+=("${entry##*:}" "${${entry%%:*}:t}")
    done
    local -a uniq=(${(u)names})
    local interp='([^ ]*/)?(sh|bash|zsh|dash|[Pp]ython[0-9.]*|osascript)( +-[^ ]+)* +'
    local pattern="^ *[0-9]+ (${interp})?([^ ]*/)?(${(j:|:)uniq})( |\$)"
    ps -axo pid=,command= | awk -v me=$$ '$1 != me' | grep -E "$pattern" | grep -v -E "scripts/install.sh" || true
}

if (( UNINSTALL )); then
    print "Uninstalling macOS GUI tools..."
else
    running="$(tools_in_use)"
    if [[ -n "$running" ]] && (( ! FORCE )); then
        if (( DRY_RUN )); then
            print "⚠️  [dry-run] would refuse: these are running one of the tools:"
            print -- "$running" | sed 's/^/    /'
        else
            print -u2 "Not installing while these are running one of the tools:"
            print -- "$running" | sed 's/^/    /' >&2
            print -u2 "Wait for them (or stop them), or rerun with --force."
            exit 3
        fi
    fi
    print "Installing macOS GUI tools..."
    compile_tools
fi

print "\nBinaries (to $BIN_DIR):"
for item in "${legacy_tools[@]}"; do
    clean_legacy "$item"
done
for entry in "${tools[@]}"; do
    src="${entry%%:*}"
    name="${entry##*:}"
    if [[ -f "$src" || -x "$src" ]]; then
        install_symlink "$src" "$BIN_DIR/$name"
    fi
done

if (( ${#workflows[@]} > 0 )); then
    print "\nWorkflows (to $BIN_DIR):"
    for entry in "${workflows[@]}"; do
        src="${entry%%:*}"
        name="${entry##*:}"
        if [[ -f "$src" || -x "$src" ]]; then
            install_symlink "$src" "$BIN_DIR/$name"
        fi
    done
fi

if (( ${#suite_bins[@]} > 0 )); then
    print "\nSuite Index (to $BIN_DIR):"
    for entry in "${suite_bins[@]}"; do
        src="${entry%%:*}"
        name="${entry##*:}"
        if [[ -f "$src" || -x "$src" ]]; then
            install_symlink "$src" "$BIN_DIR/$name"
        fi
    done
fi

print "\nCompletions (to $COMP_DIR):"
for item in "${legacy_completions[@]}"; do
    clean_legacy "$item"
done
for entry in "${completions[@]}"; do
    src="${entry%%:*}"
    name="${entry##*:}"
    if [[ -f "$src" ]]; then
        install_symlink "$src" "$COMP_DIR/$name"
    fi
done

if (( ! UNINSTALL )); then
    print "\n🎉 Installation complete!"
    print "\nEnsure the following is in your ~/.zshrc:"
    print "--------------------------------------------------------"
    print '  # macOS GUI Tools PATH & Completions'
    print '  export PATH="$HOME/.local/bin:$PATH"'
    print '  fpath=(~/.zsh/completions $fpath)'
    print '  autoload -Uz compinit && compinit'
    print "--------------------------------------------------------"
fi
