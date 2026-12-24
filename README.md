# llamad

A fast, userland **Rust** inference manager and daemon for `llama.cpp` that acts as a drop-in replacement for **Ollama** while giving you full `llama.cpp` control, per-model custom `llama.cpp` build tagging, VRAM-aware automatic offloading, multi-protocol agentic CLI integration, and an interactive terminal chat interface.

## Highlights

- **Zero-copy GGUF imports:** Parses GGUF v2/v3 headers (including multi-shard split GGUFs) in milliseconds and references files in place — no duplicating 15–30 GB blobs.
- **Per-model tagged `llama.cpp` builds:** Register as many `llama-server` binaries as you want (e.g. `latest`, `inkling2`, `vulkan`, custom patched forks) and pin any model to a build tag.
- **Full `llama.cpp` parameters + hot reload:** First-class flags for context, batch/ubatch, threads, KV cache quants, flash attention, MoE cache, tensor overrides, sampling, reasoning, speculative decoding — plus arbitrary passthrough `--arg` and `--env`. Update global defaults (`llamad default ...`) or per-model params (`llamad set ...`) without writing a new Modelfile; the daemon auto-reloads on the next request.
- **Automatic VRAM-aware offloading:** Probes live free VRAM via `nvidia-smi`:
  - `inkling2_loop` models on patched builds automatically compute optimal `--moe-cache-mib` + `LLAMA_MOE_CACHE_ADMIT` + `LLAMA_EXPERT_PREFETCH` for high-speed hybrid GPU+CPU execution.
  - Standard dense and MoE models use `llama-server --fit on` with configurable VRAM headroom (plus `moe-cache`, `gpu`, `cpu`, and `manual` modes).
  - Honest `llamad ps` reporting using real `nvidia-smi` per-PID VRAM and `/proc/<pid>/status` RSS.
- **Multi-protocol server on `:11434`:**
  - **Ollama API:** `/`, `/api/version`, `/api/tags`, `/api/ps`, `/api/show`, `/api/chat`, `/api/generate`, `/api/embed`, `/api/embeddings`, `/api/create`, `/api/copy`, `/api/delete`
  - **OpenAI API:** `/v1/models`, `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`
  - **OpenAI Responses API (Codex CLI):** `/v1/responses`, `/v1/responses/input_tokens`
  - **Anthropic Messages API (Claude Code):** `/v1/messages`, `/v1/messages/count_tokens`
- **Agentic CLI auto-connection:** `llamad connect all` syncs configs for OpenCode, Pi, Codex CLI, Claude Code, and Goose; `llamad launch <cli> <model>` wires up *any* CLI on the spot; `eval "$(llamad env <model>)"` exports every endpoint variable into your shell.
- **Interactive terminal chat + Tab autocomplete:** `llamad run <model>` (or `ollama run <model>`) with dimmed `Thinking...` blocks, multiline `"""` input, `--verbose` tok/s stats, slash commands (`/load`, `/set`, `/save`, `/ps`, `/clear`, `/bye`), and dynamic Tab completion for Zsh, Bash, Fish, and the chat REPL.

---

## Installation

Requires Rust (`cargo`) and at least one compiled `llama-server` binary from `llama.cpp`.

```bash
git clone git@khub.local:admin/llamad/llamad.git
cd llamad
./install.sh
```

What `./install.sh` does:
1. Builds `target/release/llamad` (`cargo build --release`).
2. Installs `~/.local/bin/llamad` and symlinks `~/.local/bin/ollama -> llamad`.
3. Installs and enables the userland systemd service `~/.config/systemd/user/llamad.service` (listening on `0.0.0.0:11434`).
4. Installs dynamic shell Tab completions (`zsh`, `bash`, or `fish`).

### Installer options

```bash
./install.sh --system              # Install system-wide (/usr/local/bin + /etc/systemd/system/llamad.service)
./install.sh --host 127.0.0.1:11434
./install.sh --no-ollama-symlink   # Skip creating `ollama` symlink
./install.sh --no-service          # Skip systemd service setup
./install.sh --connect             # Also run `llamad connect all`
./uninstall.sh                     # Stop service and remove binaries/service (keeps configs & GGUFs)
./uninstall.sh --purge             # Also remove ~/.config/llamad and ~/.local/state/llamad
```

---

## Quick Start

### 1. Register `llama.cpp` builds

```bash
llamad build add latest /path/to/llama.cpp/build/bin/llama-server --set-default
llamad build add inkling2 /path/to/llama.cpp-inkling2/build/bin.prefill/llama-server \
  --lib-dir /path/to/llama.cpp-inkling2/build/bin.prefill
llamad build ls
```

### 2. Import GGUF models (or existing Modelfiles)

```bash
# Single GGUF or directory containing split shards (no copying)
llamad import inkling-2-mini /path/to/Inkling-2-Mini-NVFP4-Q4_K_M.gguf \
  --build inkling2 --ctx 131072 --threads 6 --prefetch auto

llamad import qwen4-35b /path/to/Qwen4-35B-A3B-GGUF/UD-IQ4_XS \
  --build latest --ctx 65536 --threads 6

# Bulk-import all models from an existing Ollama models directory (zero-copy!)
llamad import-ollama /path/to/OllamaData

# Optional (qwen4 models on slow/FUSE mounts): build a fast local sidecar copy of the
# PLE n-gram table in ~/.cache/llamad/ple/ — the auto-offload planner picks it up automatically
llamad ple-cache qwen4-35b

# Or from an existing Modelfile
llamad create mymodel -f ./Modelfile --build latest

# Preview the exact auto-offload llama-server command before loading
llamad show inkling-2-mini --plan
```

### 3. Chat & manage running models

```bash
llamad run inkling-2-mini --verbose    # interactive chat (Tab autocompletes model names!)
ollama run inkling-2-mini "hello"      # works via symlink too
llamad ps                              # honest VRAM / CPU split, build tag, PID
llamad stop                            # unload all running models
llamad logs inkling-2-mini -f          # tail llama-server logs
```

### 4. Update defaults & parameters without Modelfiles

```bash
# Global defaults (~/.config/llamad/config.toml), inherited by all models
llamad default
llamad default num_ctx 65536
llamad default num_thread 6 num_batch 512
llamad default unset num_ctx

# Per-model updates (auto-reloads on next request)
llamad set inkling-2-mini num_ctx 262144 temp 0.8
llamad set inkling-2-mini --build inkling2 --offload auto -- --extra-llama-flag val
llamad unset inkling-2-mini num_ctx
```

### 5. Connect agentic CLIs

```bash
llamad connect all                      # sync OpenCode, Pi, Codex CLI, Claude Code, Goose
llamad launch claude inkling-2-mini     # Claude Code via Anthropic /v1/messages
llamad launch codex qwen4-35b           # Codex CLI via OpenAI /v1/responses
llamad launch opencode inkling-2-mini   # OpenCode
llamad launch pi inkling-2-mini         # Pi
llamad launch aider inkling-2-mini      # Aider
eval "$(llamad env inkling-2-mini)"     # wire up any CLI/SDK in current shell
```

---

## Service & Configuration Paths

- **Config:** `~/.config/llamad/config.toml`
- **Model specs:** `~/.config/llamad/models/*.toml`
- **Server logs:** `~/.local/state/llamad/logs/<model>.log`
- **Chat history:** `~/.local/state/llamad/history`
- **User service:** `llamad service status|start|stop|restart|enable|logs` (or `systemctl --user ... llamad.service`)
