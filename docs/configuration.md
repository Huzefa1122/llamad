# Configuration & Parameters

## Directories & Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `LLAMAD_CONFIG_DIR` | `$XDG_CONFIG_HOME/llamad` or `~/.config/llamad` | Directory containing `config.toml` and `models/*.toml` |
| `LLAMAD_STATE_DIR` | `$XDG_STATE_HOME/llamad` or `~/.local/state/llamad` | Directory containing `logs/` and chat `history` |
| `LLAMAD_HOST` | `config.toml` `host` (`0.0.0.0:11434`) | Daemon bind/client URL override |
| `OLLAMA_HOST` | — | Fallback daemon URL override when `LLAMAD_HOST` is unset |
| `LLAMAD_VRAM_HEADROOM_MIB` | `500` (or per-model `vram_headroom_mib`) | Overrides VRAM headroom reserved for desktop/CUDA workspace (useful for systemd drop-ins) |
| `OLLAMA_MODELS` | auto-detects `~/Drives/A/OllamaData`, `~/.ollama/models` | Default source directory for `llamad import-ollama` |

## Global Config (`config.toml`)

```toml
host = "0.0.0.0:11434"
default_build = "latest"
max_loaded_models = 1
default_keep_alive = "10m"
default_vram_headroom_mib = 500
# default_offload = "auto"

[defaults]
ctx_size = 65536
threads = 6

[builds.latest]
binary = "/path/to/llama.cpp/build/bin/llama-server"
lib_dir = "/path/to/llama.cpp/build/bin"
# backend_path = "/path/to/backends"
# default_args = ["--no-warmup"]
# notes = "Upstream build"

[builds.latest.env]
# GGML_CUDA_ENABLE_UNIFIED_MEMORY = "0"
```

## Model Specs (`models/*.toml`)

Each imported model gets a standalone TOML file (colons/slashes normalized, e.g. `qwen4-35b:latest` → `qwen4-35b--latest.toml`). Parameter precedence is:

1. Per-model `[params]` (highest)
2. Global `[defaults]` in `config.toml`
3. Auto-offload defaults computed by `src/offload.rs`

Any change to a model spec or referenced global default updates `config_fingerprint`, causing the supervisor to reload the backend cleanly on the next request.

Example model spec:

```toml
name = "qwen4-35b:latest"
model_path = "/path/to/Qwen4-35B-A3B-UD-Q6_K-00001-of-00002.gguf"
mmproj_path = "/path/to/mmproj-Q8_0.gguf"
build = "triattn"
offload = "auto"
vram_headroom_mib = 500

[params]
ctx_size = 65536
threads = 6
cache_type_k = "q8_0"
cache_type_v = "q8_0"
reasoning_effort = "xhigh"
temp = 1.0
top_p = 0.95
top_k = 20
triattn_budget = 32768
extra_args = ["--dry-allowed-length", "3"]

[params.env]
LLAMA_MOE_ACE_TAU = "0"
```

## Supported Parameter Keys (`llamad set` / `llamad default` / `llamad unset`)

Keys accept either `snake_case` or `kebab-case`. Ollama aliases (`num_ctx`, `num_batch`, `num_thread`, `num_gpu`, `num_predict`, `temperature`) map to the underlying `llama.cpp` fields.

| Group | Keys |
|---|---|
| **Context & batch** | `ctx_size` (`num_ctx`), `batch_size` (`num_batch`), `ubatch_size`, `parallel`, `cache_ram`, `context_shift`, `keep`, `num_predict` |
| **CPU & scheduling** | `threads` (`num_thread`), `threads_batch`, `numa`, `prio`, `poll` |
| **GPU & offload** | `offload`, `vram_headroom`, `gpu_layers` (`num_gpu`), `split_mode`, `tensor_split`, `main_gpu`, `device`, `fit`, `fit_target`, `fit_ctx`, `cpu_moe`, `n_cpu_moe`, `moe_cache_mib`, `moe_cache_cpu_share`, `override_tensor`, `no_op_offload`, `no_kv_offload`, `kv_unified` |
| **Attention & RoPE** | `flash_attn`, `cache_type_k`, `cache_type_v`, `swa_full`, `rope_scaling`, `rope_freq_base`, `rope_freq_scale`, `yarn_orig_ctx`, `yarn_ext_factor`, `yarn_attn_factor` |
| **Loading & vision** | `mmap`, `mlock`, `load_mode`, `no_repack`, `no_host`, `no_warmup`, `no_mmproj`, `no_mmproj_offload` |
| **Templates & reasoning** | `jinja`, `chat_template`, `chat_template_file`, `reasoning`, `reasoning_format`, `reasoning_effort`, `reasoning_budget`, `reasoning_preserve` |
| **Sampling** | `temp` (`temperature`), `top_p`, `top_k`, `min_p`, `typical_p`, `repeat_penalty`, `repeat_last_n`, `presence_penalty`, `frequency_penalty`, `dry_multiplier`, `xtc_probability`, `seed`, `stop` |
| **Speculative decoding** | `model_draft`, `draft_max`, `draft_min`, `draft_p_min`, `gpu_layers_draft` |
| **Patched Inkling hooks** | `prefetch` (`0`\|`1`\|`auto`), `f16_max_kv`, `moe_cache_admit` |
| **TriAttention hooks** | `triattn_stats`, `triattn_budget`, `triattn_window`, `triattn_sink`, `triattn_divide` |
| **Lifecycle & passthrough** | `keep_alive`, `extra_args` (via `--arg` or trailing `-- ...`), `env` (via `--env KEY=VALUE`) |

## Modelfile Extensions (`llamad create`)

In addition to standard Ollama directives (`FROM`, `PARAMETER`, `SYSTEM`, `TEMPLATE`), `llamad create <name> -f Modelfile` supports:

- `BUILD <tag>` — pin to a registered build tag
- `OFFLOAD <mode>` — `auto`, `inkling-cache`, `moe-cache`, `fit`, `gpu`, `cpu`, or `manual`
- `ARGS <flags...>` — raw backend flags appended to `extra_args`
- `ENV KEY=VALUE` — environment variables added to `[params.env]`

## Qwen4 PLE Sidecar (`llamad ple-cache`)

When a Qwen4 model's `per_layer_token_embd.weight` lives on a slow or FUSE mount, run:

```bash
llamad ple-cache qwen4-35b
```

This creates a local sidecar copy under `~/.cache/llamad/ple/` that the auto-offload planner picks up automatically. Pass `--force` to rebuild it.
