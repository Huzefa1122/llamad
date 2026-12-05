#!/usr/bin/env bash
set -euo pipefail

# llamad uninstaller
#
# Usage:
#   ./uninstall.sh            # Stop service and remove binaries/service/completions (keeps configs & GGUFs)
#   ./uninstall.sh --system   # Also remove /etc/systemd/system/llamad.service & /usr/local/bin/llamad
#   ./uninstall.sh --purge    # Also remove ~/.config/llamad and ~/.local/state/llamad (never deletes GGUFs)

MODE="user"
PURGE=0
BIN_DIR=""

while [[ $# -gt 0 ]]; do
    case "$1" in
        --system) MODE="system"; shift ;;
        --purge) PURGE=1; shift ;;
        --bin-dir) BIN_DIR="$2"; shift 2 ;;
        -h|--help) sed -n '3,8p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

log() { printf '\033[1;34m==>\033[0m %s\n' "$*"; }

if [[ "$MODE" == "system" ]]; then
    BIN_DIR="${BIN_DIR:-/usr/local/bin}"
    if command -v systemctl >/dev/null 2>&1; then
        log "Stopping and disabling system llamad.service..."
        sudo systemctl disable --now llamad.service 2>/dev/null || true
        sudo rm -f /etc/systemd/system/llamad.service
        sudo systemctl daemon-reload 2>/dev/null || true
    fi
    if [[ -L "$BIN_DIR/ollama" ]] && [[ "$(readlink -f "$BIN_DIR/ollama")" == "$(readlink -f "$BIN_DIR/llamad" 2>/dev/null || true)" ]]; then
        sudo rm -f "$BIN_DIR/ollama"
    fi
    sudo rm -f "$BIN_DIR/llamad"
else
    BIN_DIR="${BIN_DIR:-$HOME/.local/bin}"
    if command -v systemctl >/dev/null 2>&1; then
        log "Stopping and disabling user llamad.service..."
        systemctl --user disable --now llamad.service 2>/dev/null || true
        rm -f "$HOME/.config/systemd/user/llamad.service"
        systemctl --user daemon-reload 2>/dev/null || true
    fi
    if [[ -L "$BIN_DIR/ollama" ]] && [[ "$(readlink -f "$BIN_DIR/ollama")" == "$(readlink -f "$BIN_DIR/llamad" 2>/dev/null || true)" ]]; then
        log "Removing symlink $BIN_DIR/ollama"
        rm -f "$BIN_DIR/ollama"
    fi
    log "Removing $BIN_DIR/llamad"
    rm -f "$BIN_DIR/llamad"
fi

rm -f "$HOME/.config/llamad/completions.zsh" "$HOME/.config/llamad/completions.bash" "$HOME/.config/fish/completions/llamad.fish"

if [[ "$PURGE" -eq 1 ]]; then
    log "Purging ~/.config/llamad and ~/.local/state/llamad (GGUF files on disk are untouched)..."
    rm -rf "$HOME/.config/llamad" "$HOME/.local/state/llamad"
else
    log "Kept ~/.config/llamad (re-run with --purge to remove config/model registry)."
fi

log "Done."
