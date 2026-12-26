# Offloading & Custom Backends

Before launching any backend, `llamad` probes live free/total VRAM with `nvidia-smi`, reads GGUF metadata, resolves the build tag and offload mode, and builds a concrete `LaunchPlan`. You can inspect the exact generated command and environment variables without starting the server:

```bash
llamad show <model> --plan
llamad show <model> --plan --ctx 131072
```

## Offload Modes (`--offload`)

| Mode | Behavior |
|---|---|
| `auto` *(default)* | Uses `cpu` when no GPU is detected; `inkling-cache` for `inkling2_loop` models on patched builds; `moe-cache` for `qwen4` (or `minicpm5` on TriAttention-patched builds); `fit` for everything else. |
| `inkling-cache` | Dynamically sizes `--moe-cache-mib`, `LLAMA_MOE_CACHE_ADMIT`, and `LLAMA_EXPERT_PREFETCH` from live free VRAM for `inkling2_loop` models. |
| `moe-cache` | Hybrid GPU+CPU MoE caching (`--moe-cache-mib`, `--moe-cache-cpu-share`) with architecture-aware defaults for `qwen4`, `minicpm5`, and general MoEs. |
| `fit` | Delegates placement to `llama-server --fit on` using the configured VRAM headroom target. |
| `gpu` | Full GPU offload (`-ngl 99`, `--fit off`). |
| `cpu` | CPU-only execution (`-ngl 0`, `--fit off`). |
| `manual` | Passes through only explicit parameters, `--override-tensor`, `extra_args`, and `env` without auto-sizing. |

## VRAM Headroom

Headroom reserves VRAM for CUDA workspace, desktop compositors, and transient buffers. Precedence:

1. `LLAMAD_VRAM_HEADROOM_MIB` environment variable (useful for a systemd drop-in when switching between desktop and headless/TTY mode)
2. Per-model `vram_headroom_mib`
3. Global `default_vram_headroom_mib` in `config.toml` (default `500` MiB)

## TriAttention Support

When a registered build is detected as TriAttention-patched, `llamad` passes configured TriAttention parameters (`triattn_budget`, `triattn_window`, `triattn_sink`, `triattn_divide`, `triattn_stats`) for supported MoE architectures (e.g. `qwen4`, `minicpm5`). This bounds active KV cache VRAM while keeping long-context sessions alive via sink + sliding window + importance-scored compaction.

## Optional Custom Engine Adapters

`llamad` works with any standard `llama-server` binary. It also detects three custom single-model engines by binary name in `BuildConfig` and maps TOML fields to their native CLI/env flags:

### `chonk-qwen4` (`src/offload.rs` → `is_chonk_qwen4`)
- Triggered when the build binary path contains `chonk-qwen4` or `chonkqwen4`.
- Launches with `--serve`, `--model`, `--triattn-budget` (default `32768`), `--cpu-threads` (default `10`), `--headroom-mib`, `--mtp` (from `draft_max`, default `2`), `--draft-vocab 90112`, sampling flags (`--temp`, `--top-p`, `--top-k`), and `--reasoning-effort` (default `xhigh`).
- **Lazy vision:** when `mmproj_path` is set on the model spec (and `--mmproj` isn't already in `extra_args`), automatically appends `--mmproj <path> --mmproj-lazy`.
- Forwards only compatible `extra_args`: `--ple`, `--eprof`, `--chunk`, `--draft-vocab`, `--mmproj`, `--mmproj-lazy`, `--image-max-tokens`.

### `chonk-engine` (`src/offload.rs` → `is_chonk_engine`)
- Triggered when the build binary path contains `chonk-engine` or `chonkengine`.
- 3-tier MXFP4 engine (VRAM → DDR5 → `io_uring O_DIRECT`).
- Default env vars (overridable via `build.env` or `params.env`): `CHONK_RAM_GIB=24.5`, `CHONK_QD=4`, `CHONK_O_DIRECT=1`, `CHONK_SLICES=16`, `CHONK_SPIN=0`, `CHONK_PREFETCH=0`, `CHONK_GLOBAL_VRAM=1`.
- Maps `ctx_size` (default `65536`), `cache_type_k` (`q8_0`), `threads` (`16`), sampling (`temp`, `top_p`, `min_p`), and computes `--vram-reserve-gb` from headroom (`0.12` GiB when headroom ≤ `400` MiB). Appends `extra_args` verbatim.
- `supervisor.rs` forwards `[ce-http]`, `[mmproj]`, `[TriAttn]`, and `[ChonkEngine]` lines into `tracing` logs in real time alongside the model log file.

### `strata-nemochonk` (`src/offload.rs` → `is_strata_nemochonk`)
- Triggered when the build binary path contains `strata-nemochonk` or `strata_nemochonk`.
- Sets default `STRATA_NC_*` env vars (overridable per build/model) and forwards timestamped backend output through `supervisor.rs`.
