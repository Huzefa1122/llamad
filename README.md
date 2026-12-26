# llamad

A userland **Rust** inference manager, VRAM-aware auto-offloader, and multi-protocol daemon for `llama.cpp` (plus optional custom C++/CUDA engines). It acts as a drop-in replacement for **Ollama** on Linux while giving you direct control over `llama-server` builds, flags, and memory budgets — with zero-copy GGUF imports and no Modelfile loop.

## Features

- **Zero-copy GGUF & Ollama imports:** Reads GGUF v2/v3 headers (including multi-shard splits) directly in place without duplicating 20–50 GB files. Includes `llamad import-ollama` for bulk migration.
- **Per-model tagged builds:** Register multiple `llama-server` binaries (upstream, patched forks, Vulkan builds, or custom engines) and pin any model to a build tag.
- **Live VRAM-aware offloading:** Probes free VRAM via `nvidia-smi` before launch to size MoE caches and offload settings automatically (`auto`, `inkling-cache`, `moe-cache`, `fit`, `gpu`, `cpu`, `manual`), plus honest `llamad ps` reporting using real per-PID `nvidia-smi` VRAM and `/proc/<pid>/status` RSS.
- **Full parameter control + auto-reload:** Update global defaults (`llamad default ...`) or per-model parameters (`llamad set ...`) including raw `--arg` and `--env` passthrough; the daemon reloads automatically on the next request.
- **Multi-protocol server on `:11434`:** Serves Ollama (`/api/*`), OpenAI (`/v1/*`), OpenAI Responses (`/v1/responses`), and Anthropic Messages (`/v1/messages`) together.
- **One-command agentic CLI wiring:** `llamad connect all` syncs configs for OpenCode, Pi, Codex CLI, Claude Code, and Goose; `llamad launch <cli> <model>` and `eval "$(llamad env <model>)"` handle one-offs.
- **Interactive terminal chat:** `llamad run <model>` (or symlinked `ollama run <model>`) with dimmed thinking blocks, multiline input, `--verbose` tok/s stats, slash commands, and Zsh/Bash/Fish completion.
- **Optional custom engine adapters:** Works out of the box with any `llama-server`, and also recognizes `chonk-qwen4` (including lazy `--mmproj`), `chonk-engine`, and `strata-nemochonk` binaries.

## Documentation

- [Configuration & Parameters](docs/configuration.md) — `config.toml`, model specs, environment variables, `ALL_PARAM_NAMES`, Modelfile extensions, and Qwen4 PLE sidecars.
- [Offloading & Custom Backends](docs/offloading-and-backends.md) — `OffloadMode` strategies, TriAttention, VRAM headroom, `llamad show --plan`, and custom engine adapters.
- [HTTP API, Agentic CLIs & Chat REPL](docs/api-and-clients.md) — every HTTP route, `connect` / `launch` / `env`, chat slash commands, and shell completions.

## Installation

Requires Rust (`cargo`), Linux with `systemd` (optional with `--no-service`), and at least one compiled `llama-server` binary (or supported custom engine).

```bash
git clone git@github.com:Huzefa1122/llamad.git
cd llamad
./install.sh
```

`./install.sh` builds `target/release/llamad`, installs `~/.local/bin/llamad` (plus symlink `~/.local/bin/ollama -> llamad`), enables `~/.config/systemd/user/llamad.service` on `0.0.0.0:11434`, and installs shell completions.

### Installer Options

```bash
./install.sh --system              # Install system-wide (/usr/local/bin + /etc/systemd/system/llamad.service)
./install.sh --host 127.0.0.1:11434
./install.sh --no-ollama-symlink   # Skip creating the `ollama` symlink
./install.sh --no-service          # Skip systemd service setup
./install.sh --connect             # Also run `llamad connect all`
./uninstall.sh                     # Remove binaries/service (keeps configs & GGUFs)
./uninstall.sh --purge             # Also remove ~/.config/llamad and ~/.local/state/llamad
```

## Quick Start

### 1. Register builds

```bash
llamad build add latest /path/to/llama.cpp/build/bin/llama-server --set-default
llamad build add triattn /path/to/llama.cpp-triattn/build/bin/llama-server \
  --lib-dir /path/to/llama.cpp-triattn/build/bin
llamad build ls
```

### 2. Import models (zero-copy)

```bash
# Single GGUF file or directory containing split shards
llamad import qwen4-35b /path/to/Qwen4-35B-A3B-GGUF/UD-Q6_K \
  --build triattn --ctx 65536 --threads 6

# Bulk-import from an existing Ollama models directory
llamad import-ollama /path/to/OllamaData
```

### 3. Inspect, preview launch plan, and run

```bash
llamad ls
llamad show qwen4-35b --plan       # Preview exact command line and env vars
llamad run qwen4-35b --verbose
llamad ps                          # Real per-PID VRAM and RSS
llamad logs qwen4-35b -f
```

### 4. Tune defaults and per-model parameters

```bash
llamad default num_ctx 65536
llamad default num_thread 6
llamad set qwen4-35b num_ctx 131072 temp 0.8 -- --dry-allowed-length 3
llamad unset qwen4-35b num_ctx
```

Changes hot-reload automatically on the next request.

### 5. Connect coding CLIs

```bash
llamad connect all
llamad launch claude qwen4-35b
llamad launch codex qwen4-35b
llamad launch opencode qwen4-35b
llamad launch pi qwen4-35b
eval "$(llamad env qwen4-35b)"
```

## CLI Reference

| Command | Purpose |
|---|---|
| `llamad serve [--host ADDR]` | Run daemon (default `0.0.0.0:11434`) |
| `llamad run <model> [PROMPT]` | Interactive chat or one-shot prompt (`--verbose`, `--think`, `--no-think`, `--hide-think`, `--keep-alive`, `--ctx`, `--system`) |
| `llamad import <name> <path>` | Zero-copy import of a `.gguf` file or split-shard directory |
| `llamad import-ollama [dir]` | Bulk zero-copy import from Ollama blobs/manifests (`--overwrite`, `--filter`) |
| `llamad create <name> -f <Modelfile>` | Import from an Ollama-style Modelfile (plus `BUILD`, `OFFLOAD`, `ARGS`, `ENV`) |
| `llamad set <model> ...` | Update build tag, offload mode, params, `--arg`, `--env` (`--clear-args`, `--clear-ot`) |
| `llamad unset <model> <keys...>` | Clear per-model overrides to inherit defaults |
| `llamad default [show\|set\|unset] ...` | View or edit global default parameters |
| `llamad ls` / `llamad ps` / `llamad status` | List models, running VRAM/RSS, or full daemon + GPU status |
| `llamad show <model> [--plan] [--ctx N]` | Show spec or preview exact auto-offload launch command |
| `llamad stop [model]` | Unload one model or all running models |
| `llamad cp <src> <dst>` / `llamad rm <name>` | Alias or unregister a model (never deletes GGUFs on disk) |
| `llamad ple-cache <model> [--force]` | Build a fast local copy of a Qwen4 `per_layer_token_embd.weight` sidecar |
| `llamad build ls\|add\|default\|rm` | Manage tagged inference binaries |
| `llamad logs <model> [-n N] [-f]` | View or tail backend logs |
| `llamad service <action>` | Manage userland systemd unit (`status`, `start`, `stop`, `restart`, `enable`, `disable`, `logs`) |
| `llamad connect <target>` | Sync configs (`all`, `opencode`, `pi`, `codex`, `claude`, `aider`, `goose`, `crush`, `continue`) |
| `llamad launch <cli> <model> [-- ...]` | Launch any agentic CLI pre-wired to `llamad` |
| `llamad env [model]` | Print `export` lines for any OpenAI/Anthropic/Ollama client |
| `llamad completion <target>` | Install or print completions (`install`, `zsh`, `bash`, `fish`) |

Global flag: `--host URL` overrides daemon address (falls back to `LLAMAD_HOST`, `OLLAMA_HOST`, then `config.toml`).

## Paths

- **Config:** `~/.config/llamad/config.toml` (override with `LLAMAD_CONFIG_DIR`)
- **Model specs:** `~/.config/llamad/models/*.toml`
- **Logs:** `~/.local/state/llamad/logs/<model>.log` (override with `LLAMAD_STATE_DIR`)
- **Chat history:** `~/.local/state/llamad/history`
- **Systemd unit:** `~/.config/systemd/user/llamad.service`

## License

[Apache-2.0](LICENSE)
