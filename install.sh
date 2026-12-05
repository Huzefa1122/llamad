#!/usr/bin/env bash
set -euo pipefail

# llamad installer (Ollama-style single-command setup)
#
# Usage:
#   ./install.sh                     # Build release, install ~/.local/bin/llamad (+ ollama symlink),
#                                    # enable userland systemd service, install shell Tab completions
#   ./install.sh --system            # Install system-wide (/usr/local/bin + /etc/systemd/system/llamad.service)
#   ./install.sh --bin-dir DIR       # Custom binary install directory
#   ./install.sh --no-ollama-symlink # Do not create `ollama -> llamad` symlink
#   ./install.sh --no-service        # Skip systemd service setup
#   ./install.sh --no-completions    # Skip shell Tab completion install
#   ./install.sh --no-build          # Reuse existing target/release/llamad
#   ./install.sh --connect           # Also run `llamad connect all` for detected agentic CLIs
#   ./install.sh --host ADDR         # Bind address for service (default: 0.0.0.0:11434)

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

MODE="user"
BIN_DIR=""
OLLAMA_SYMLINK=1
INSTALL_SERVICE=1
INSTALL_COMPLETIONS=1
DO_BUILD=1
DO_CONNECT=0
BIND_HOST=""

usage() {
    sed -n '3,16p' "$0" | sed 's/^# \{0,1\}//'
    exit 0
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --system) MODE="system"; shift ;;
        --user) MODE="user"; shift ;;
        --bin-dir) BIN_DIR="$2"; shift 2 ;;
        --no-ollama-symlink) OLLAMA_SYMLINK=0; shift ;;
        --no-service) INSTALL_SERVICE=0; shift ;;
        --no-completions) INSTALL_COMPLETIONS=0; shift ;;
        --no-build) DO_BUILD=0; shift ;;
        --connect) DO_CONNECT=1; shift ;;
        --host) BIND_HOST="$2"; shift 2 ;;
        -h|--help) usage ;;
        *) echo "Unknown option: $1" >&2; exit 1 ;;
    esac
done

log()  { printf '\033[1;34m==>\033[0m %s\n' "$*"; }
warn() { printf '\033[1;33mWARN:\033[0m %s\n' "$*" >&2; }
die()  { printf '\033[1;31mERROR:\033[0m %s\n' "$*" >&2; exit 1; }

if [[ "$MODE" == "system" ]]; then
    BIN_DIR="${BIN_DIR:-/usr/local/bin}"
    TARGET_USER="${SUDO_USER:-$USER}"
    TARGET_HOME="$(eval echo "~${TARGET_USER}")"
else
    BIN_DIR="${BIN_DIR:-$HOME/.local/bin}"
    TARGET_USER="$USER"
    TARGET_HOME="$HOME"
fi

# 1. Build release binary
BIN_SRC="$SCRIPT_DIR/target/release/llamad"
if [[ "$DO_BUILD" -eq 1 ]]; then
    command -v cargo >/dev/null 2>&1 || die "cargo not found. Install Rust from https://rustup.rs"
    log "Building llamad (release)..."
    (cd "$SCRIPT_DIR" && cargo build --release)
fi
[[ -x "$BIN_SRC" ]] || die "Release binary not found at $BIN_SRC (re-run without --no-build)"

# 2. Install binary (+ optional ollama drop-in symlink)
log "Installing llamad -> $BIN_DIR/llamad"
if [[ "$MODE" == "system" && "$EUID" -ne 0 ]]; then
    sudo install -Dm755 "$BIN_SRC" "$BIN_DIR/llamad"
    if [[ "$OLLAMA_SYMLINK" -eq 1 ]]; then
        sudo ln -sf "$BIN_DIR/llamad" "$BIN_DIR/ollama"
    fi
else
    install -Dm755 "$BIN_SRC" "$BIN_DIR/llamad"
    if [[ "$OLLAMA_SYMLINK" -eq 1 ]]; then
        ln -sf "$BIN_DIR/llamad" "$BIN_DIR/ollama"
    fi
fi

if [[ "$OLLAMA_SYMLINK" -eq 1 ]]; then
    log "Linked $BIN_DIR/ollama -> $BIN_DIR/llamad"
fi

# Check PATH visibility
case ":$PATH:" in
    *":$BIN_DIR:"*) ;;
    *) warn "$BIN_DIR is not in your current PATH. Add: export PATH=\"$BIN_DIR:\$PATH\"" ;;
esac

# 3. Install & enable systemd service
if [[ "$INSTALL_SERVICE" -eq 1 ]]; then
    if ! command -v systemctl >/dev/null 2>&1; then
        warn "systemctl not found; skipping service setup. Run manually with: llamad serve"
    elif [[ "$MODE" == "user" ]]; then
        UNIT_DIR="$TARGET_HOME/.config/systemd/user"
        UNIT_FILE="$UNIT_DIR/llamad.service"
        mkdir -p "$UNIT_DIR"

        log "Installing userland systemd service -> $UNIT_FILE"
        cat > "$UNIT_FILE" <<EOF
[Unit]
Description=llamad - Userland llama.cpp daemon (Ollama + OpenAI + Anthropic compatible)
After=network-online.target

[Service]
Type=simple
ExecStart=${BIN_DIR}/llamad serve${BIND_HOST:+ --bind $BIND_HOST}
Restart=on-failure
RestartSec=2
KillMode=mixed
TimeoutStopSec=15
Environment=RUST_LOG=llamad=info

[Install]
WantedBy=default.target
EOF

        systemctl --user daemon-reload
        systemctl --user enable --now llamad.service
        systemctl --user restart llamad.service

        if command -v loginctl >/dev/null 2>&1; then
            loginctl enable-linger "$TARGET_USER" 2>/dev/null || true
        fi
        log "User service active: systemctl --user status llamad.service"
    else
        UNIT_FILE="/etc/systemd/system/llamad.service"
        log "Installing system systemd service -> $UNIT_FILE (running as user $TARGET_USER)"
        TMP_UNIT="$(mktemp)"
        cat > "$TMP_UNIT" <<EOF
[Unit]
Description=llamad - llama.cpp daemon (Ollama + OpenAI + Anthropic compatible)
After=network-online.target

[Service]
Type=simple
User=${TARGET_USER}
Environment=HOME=${TARGET_HOME}
Environment=RUST_LOG=llamad=info
ExecStart=${BIN_DIR}/llamad serve${BIND_HOST:+ --bind $BIND_HOST}
Restart=on-failure
RestartSec=2
KillMode=mixed
TimeoutStopSec=15

[Install]
WantedBy=multi-user.target
EOF
        if [[ "$EUID" -ne 0 ]]; then
            sudo install -Dm644 "$TMP_UNIT" "$UNIT_FILE"
            sudo systemctl daemon-reload
            sudo systemctl enable --now llamad.service
            sudo systemctl restart llamad.service
        else
            install -Dm644 "$TMP_UNIT" "$UNIT_FILE"
            systemctl daemon-reload
            systemctl enable --now llamad.service
            systemctl restart llamad.service
        fi
        rm -f "$TMP_UNIT"
        log "System service active: systemctl status llamad.service"
    fi
fi

# 4. Install shell Tab completions
if [[ "$INSTALL_COMPLETIONS" -eq 1 ]]; then
    log "Installing shell Tab completions..."
    "$BIN_DIR/llamad" completions install || warn "Could not auto-install shell completions"
fi

# 5. Optional agentic CLI auto-connect
if [[ "$DO_CONNECT" -eq 1 ]]; then
    log "Connecting detected agentic CLIs..."
    "$BIN_DIR/llamad" connect all || warn "Could not connect agentic CLIs (import a model first)"
fi

echo ""
log "llamad installed successfully!"
"$BIN_DIR/llamad" status || true
