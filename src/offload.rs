use crate::config::{AppConfig, BuildConfig, ModelSpec, OffloadMode, Paths};
use crate::gpu::query_gpus;
use anyhow::Result;
use std::collections::BTreeMap;
use std::path::PathBuf;

/// Fast local sidecar copy of the qwen4 PLE n-gram table (raw tensor bytes), if one was built
/// with `llamad ple-cache <model>`.
pub fn qwen4_ple_cache_path(spec: &ModelSpec) -> Option<PathBuf> {
    let home = std::env::var_os("HOME")?;
    let key = if spec.gguf.digest.is_empty() {
        spec.name.replace([':', '/', '\\'], "_")
    } else {
        spec.gguf.digest.clone()
    };
    Some(
        PathBuf::from(home)
            .join(".cache/llamad/ple")
            .join(format!("{key}.bin")),
    )
}

#[derive(Debug, Clone)]
pub struct LaunchPlan {
    pub binary: PathBuf,
    pub args: Vec<String>,
    pub env: BTreeMap<String, String>,
    pub effective_ctx: u64,
    pub offload_summary: String,
    pub build_tag: String,
}

/// Build the exact llama-server command line and environment with automatic VRAM-aware offloading.
pub fn build_launch_plan(
    cfg: &AppConfig,
    spec: &ModelSpec,
    build_tag: &str,
    build: &BuildConfig,
    port: u16,
    ctx_override: Option<u64>,
) -> Result<LaunchPlan> {
    let gpus = query_gpus();
    let free_vram_mib = gpus.first().map(|g| g.free_mib).unwrap_or(0);
    let total_vram_mib = gpus.first().map(|g| g.total_mib).unwrap_or(0);
    let has_gpu = !gpus.is_empty() && free_vram_mib >= 512;
    let headroom = std::env::var("LLAMAD_VRAM_HEADROOM_MIB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .or(spec.vram_headroom_mib)
        .unwrap_or(cfg.default_vram_headroom_mib);

    let merged_params = spec.params.merge_over(&cfg.defaults);
    let p = &merged_params;
    let is_inkling =
        spec.gguf.architecture == "inkling2_loop" || spec.gguf.architecture == "inkling2";
    let is_qwen4 = spec.gguf.architecture == "qwen4exp";
    let is_minicpm5 = spec.gguf.architecture == "minicpm5_moe";
    let is_patched_inkling_build = build.is_inkling_patched();
    let is_moe = spec.gguf.expert_count.unwrap_or(0) > 1;

    // Resolve effective offload strategy (model offload -> global default_offload -> Auto heuristics)
    let requested_mode = if spec.offload == OffloadMode::Auto {
        cfg.default_offload.unwrap_or(OffloadMode::Auto)
    } else {
        spec.offload
    };
    let effective_mode = match requested_mode {
        OffloadMode::Auto => {
            if !has_gpu {
                OffloadMode::Cpu
            } else if is_inkling && is_patched_inkling_build {
                OffloadMode::InklingCache
            } else if is_qwen4 || (is_minicpm5 && build.is_triattn_patched()) {
                OffloadMode::MoeCache
            } else {
                OffloadMode::Fit
            }
        }
        other => other,
    };

    // Custom ChonkQwen4 (Qwen4-35B-A3B UD-IQ4_XS + Q8_0 PLE + Q8_0 KV + TriAttn + MTP)
    if build.is_chonk_qwen4() {
        let mut args: Vec<String> = Vec::new();
        let mut env: BTreeMap<String, String> = BTreeMap::new();
        for (k, v) in &build.env {
            env.insert(k.clone(), v.clone());
        }
        for (k, v) in &p.env {
            env.insert(k.clone(), v.clone());
        }
        let tri_budget = p.triattn_budget.unwrap_or(32768);
        let effective_ctx = ctx_override.or(p.ctx_size).unwrap_or(524288);
        let threads = p.threads.unwrap_or(10);
        let mtp = p.draft_max.unwrap_or(2);
        let temp = p.temp.unwrap_or(0.0);
        let top_p = p.top_p.unwrap_or(0.95);
        let top_k = p.top_k.unwrap_or(20);
        let hr = if headroom <= 400 { headroom.max(64) } else { 80 };
        let reason = p.reasoning_effort.as_deref().unwrap_or("xhigh");

        args.extend([
            "--serve".into(),
            "--model".into(),
            spec.model_path.to_string_lossy().into_owned(),
            "--host".into(),
            "127.0.0.1".into(),
            "--port".into(),
            port.to_string(),
            "--model-name".into(),
            spec.name.clone(),
            "--triattn-budget".into(),
            tri_budget.to_string(),
            "--cpu-threads".into(),
            threads.to_string(),
            "--headroom-mib".into(),
            hr.to_string(),
            "--mtp".into(),
            mtp.to_string(),
            "--draft-vocab".into(),
            "90112".into(),
            "--temp".into(),
            format!("{temp}"),
            "--top-p".into(),
            format!("{top_p}"),
            "--top-k".into(),
            top_k.to_string(),
            "--reasoning-effort".into(),
            reason.to_string(),
        ]);
        if let Some(ref mm) = spec.mmproj_path {
            if !p.extra_args.iter().any(|a| a == "--mmproj") {
                args.push("--mmproj".into());
                args.push(mm.to_string_lossy().into_owned());
                args.push("--mmproj-lazy".into());
            }
        }
        // Forward only ChonkQwen4-compatible flags (--ple, --eprof, --chunk, --draft-vocab, --mmproj, --mmproj-lazy, --image-max-tokens).
        let mut i = 0;
        while i < p.extra_args.len() {
            let a = &p.extra_args[i];
            if matches!(a.as_str(), "--ple" | "--eprof" | "--chunk" | "--draft-vocab" | "--mmproj" | "--image-max-tokens") && i + 1 < p.extra_args.len() {
                args.push(a.clone());
                args.push(p.extra_args[i + 1].clone());
                i += 2;
                continue;
            }
            if a == "--mmproj-lazy" {
                args.push(a.clone());
                i += 1;
                continue;
            }
            i += 1;
        }
        return Ok(LaunchPlan {
            binary: build.binary.clone(),
            args,
            env,
            effective_ctx,
            offload_summary: format!(
                "ChonkQwen4 IQ4_XS+Q8PLE (VRAM {free_vram_mib}/{total_vram_mib} MiB free, hr={hr} MiB, tri={tri_budget}, mtp={mtp}, thr={threads})"
            ),
            build_tag: build_tag.to_string(),
        });
    }

    // Custom ChonkEngine (3-tier lossless MXFP4: VRAM -> DDR5 SLRU+W2T -> io_uring O_DIRECT)
    if build.is_chonk_engine() {
        let mut args: Vec<String> = Vec::new();
        let mut env: BTreeMap<String, String> = BTreeMap::new();
        for (k, v) in &build.env {
            env.insert(k.clone(), v.clone());
        }
        let defaults_env = [
            ("CHONK_RAM_GIB", "24.5"),
            ("CHONK_QD", "4"),
            ("CHONK_O_DIRECT", "1"),
            ("CHONK_SLICES", "16"),
            ("CHONK_SPIN", "0"),
            ("CHONK_PREFETCH", "0"),
            ("CHONK_GLOBAL_VRAM", "1"),
        ];
        for (k, v) in defaults_env {
            env.entry(k.to_string()).or_insert_with(|| v.to_string());
        }
        for (k, v) in &p.env {
            env.insert(k.clone(), v.clone());
        }

        let effective_ctx = ctx_override.or(p.ctx_size).unwrap_or(65536);
        let kv = p.cache_type_k.as_deref().unwrap_or("q8_0");
        let threads = p.threads.unwrap_or(16);
        let temp = p.temp.unwrap_or(1.0);
        let top_p = p.top_p.unwrap_or(1.0);
        let min_p = p.min_p.unwrap_or(0.005);
        let reserve_gb = if headroom <= 400 {
            0.12f64
        } else {
            (headroom as f64 / 1024.0).max(0.12)
        };

        args.extend([
            "--model".into(),
            spec.model_path.to_string_lossy().into_owned(),
            "--host".into(),
            "127.0.0.1".into(),
            "--port".into(),
            port.to_string(),
            "--served-model-name".into(),
            spec.name.clone(),
            "--ctx".into(),
            effective_ctx.to_string(),
            "--kv".into(),
            kv.to_string(),
            "--cpu-threads".into(),
            threads.to_string(),
            "--promote".into(),
            "0".into(),
            "--cuda-graph".into(),
            "0".into(),
            "--lookup".into(),
            "0".into(),
            "--mtp".into(),
            "0".into(),
            "--temp".into(),
            format!("{temp}"),
            "--top-p".into(),
            format!("{top_p}"),
            "--min-p".into(),
            format!("{min_p}"),
        ]);
        if !p.extra_args.iter().any(|a| a == "--vram-reserve-gb") {
            args.push("--vram-reserve-gb".into());
            args.push(format!("{reserve_gb:.2}"));
        }
        args.extend(p.extra_args.iter().cloned());

        let ram_gib_str = env.get("CHONK_RAM_GIB").cloned().unwrap_or_else(|| "24.0".to_string());
        return Ok(LaunchPlan {
            binary: build.binary.clone(),
            args,
            env,
            effective_ctx,
            offload_summary: format!(
                "ChonkEngine 3-tier MXFP4 (VRAM {free_vram_mib}/{total_vram_mib} MiB free, reserve={reserve_gb:.2} GiB, kv={kv}, ram={ram_gib_str} GiB, thr={threads})"
            ),
            build_tag: build_tag.to_string(),
        });
    }

    // Native strata-nemochonk v7 engine (Mistral 5 NemoChonk IQ2_XXS / MXFP8)
    if build.is_strata_nemochonk() {
        let mut args: Vec<String> = Vec::new();
        let mut env: BTreeMap<String, String> = BTreeMap::new();
        for (k, v) in &build.env {
            env.insert(k.clone(), v.clone());
        }
        let defaults_env = [
            ("STRATA_NC_MIX_CHUNK", "1024"),
            ("STRATA_PCIE_COLD_PREFILL", "1"),
            ("STRATA_NC_PIN_COLD", "1"),
            ("STRATA_NC_TC_PREFILL", "1"),
            ("STRATA_NC_PREFILL_CPU_FRAC", "25"),
            ("STRATA_NC_COLD_STAGE_MIB", "64"),
            ("STRATA_NC_GDP_WY_MIN_T", "8192"),
        ];
        for (k, v) in defaults_env {
            env.entry(k.to_string()).or_insert_with(|| v.to_string());
        }
        for (k, v) in &p.env {
            env.insert(k.clone(), v.clone());
        }

        let effective_ctx = ctx_override.or(p.ctx_size).unwrap_or(524288);
        let kv = p.cache_type_k.as_deref().unwrap_or("q8_0");
        let threads = p.threads.unwrap_or(10);
        let reasoning = p.reasoning_effort.as_deref().unwrap_or("low");
        let temp = p.temp.unwrap_or(1.0);
        let top_p = p.top_p.unwrap_or(1.0);
        let min_p = p.min_p.unwrap_or(0.005);
        // Reserve 0.2 GB on headless AI mode (proven 76/512 slots, 156 MiB free),
        // or proportionally more on workstation desktop sessions.
        let reserve_gb = if headroom <= 400 {
            0.20f64
        } else {
            (headroom as f64 / 1024.0).max(0.20)
        };

        args.extend([
            "--model".into(),
            spec.model_path.to_string_lossy().into_owned(),
            "--host".into(),
            "127.0.0.1".into(),
            "--port".into(),
            port.to_string(),
            "--served-model-name".into(),
            spec.name.clone(),
            "--ctx".into(),
            effective_ctx.to_string(),
            "--kv".into(),
            kv.to_string(),
            "--elastic".into(),
            "1".into(),
            "--kv-init".into(),
            "4096".into(),
            "--chunk".into(),
            p.batch_size.unwrap_or(4096).to_string(),
            "--cpu-threads".into(),
            threads.to_string(),
            "--promote".into(),
            "3".into(),
            "--conversation-cache-mib".into(),
            "1024".into(),
            "--conversation-cache-min-tokens".into(),
            "256".into(),
            "--mtp".into(),
            "0".into(),
            "--lookup".into(),
            "0".into(),
            "--cuda-graph".into(),
            "1".into(),
            "--reasoning".into(),
            reasoning.to_string(),
            "--temp".into(),
            format!("{temp}"),
            "--top-p".into(),
            format!("{top_p}"),
            "--min-p".into(),
            format!("{min_p}"),
        ]);
        if !p.extra_args.iter().any(|a| a == "--vram-reserve-gb") {
            args.push("--vram-reserve-gb".into());
            args.push(format!("{reserve_gb:.2}"));
        }
        if !p.extra_args.iter().any(|a| a == "--expert-profile") {
            if let Some(home) = std::env::var_os("HOME") {
                let eprof = PathBuf::from(home).join(".config/strata/nemochonk-iq2xxs.eprof");
                if eprof.exists() {
                    args.push("--expert-profile".into());
                    args.push(eprof.to_string_lossy().into_owned());
                }
            }
        }
        args.extend(p.extra_args.iter().cloned());

        return Ok(LaunchPlan {
            binary: build.binary.clone(),
            args,
            env,
            effective_ctx,
            offload_summary: format!(
                "strata-nemochonk v7 (VRAM {free_vram_mib}/{total_vram_mib} MiB free, reserve={reserve_gb:.2} GiB, kv={kv}, ch={}, thr={threads})",
                p.batch_size.unwrap_or(4096)
            ),
            build_tag: build_tag.to_string(),
        });
    }

    let mut args: Vec<String> = Vec::new();
    let mut env: BTreeMap<String, String> = BTreeMap::new();

    // Base build env (and auto LD_LIBRARY_PATH for shared-lib builds like llama.cpp-inkling2)
    if let Some(lib_dir) = build.effective_lib_dir() {
        let lib_str = lib_dir.to_string_lossy().to_string();
        let combined = match std::env::var("LD_LIBRARY_PATH") {
            Ok(existing) if !existing.is_empty() => format!("{lib_str}:{existing}"),
            _ => lib_str,
        };
        env.insert("LD_LIBRARY_PATH".to_string(), combined);
    }
    if let Some(bp) = &build.backend_path {
        env.insert(
            "GGML_BACKEND_PATH".to_string(),
            bp.to_string_lossy().to_string(),
        );
    }
    for (k, v) in &build.env {
        env.insert(k.clone(), v.clone());
    }

    // Core server args
    args.push("-m".into());
    args.push(spec.model_path.to_string_lossy().into_owned());
    args.push("--alias".into());
    args.push(spec.name.clone());
    args.push("--host".into());
    args.push("127.0.0.1".into());
    args.push("--port".into());
    args.push(port.to_string());
    args.push("--no-webui".into());
    args.push("--offline".into());

    // Parallel slots (default 1 for single-user speed & lower KV VRAM)
    let parallel = p.parallel.unwrap_or(1);
    args.push("-np".into());
    args.push(parallel.to_string());

    // Determine effective context size
    let default_ctx = if is_inkling && effective_mode == OffloadMode::InklingCache {
        131072
    } else {
        spec.gguf
            .context_length
            .map(|c| c.min(32768))
            .unwrap_or(8192)
    };
    let effective_ctx = ctx_override.or(p.ctx_size).unwrap_or(default_ctx);
    args.push("-c".into());
    args.push(effective_ctx.to_string());

    // Flash attention (default on unless explicitly set)
    let fa = p.flash_attn.as_deref().unwrap_or("on");
    args.push("-fa".into());
    args.push(fa.to_string());

    // Jinja chat templates (default on)
    match p.jinja {
        Some(false) => args.push("--no-jinja".into()),
        _ => args.push("--jinja".into()),
    }

    // Multimodal projector
    if let Some(mm) = &spec.mmproj_path {
        args.push("--mmproj".into());
        args.push(mm.to_string_lossy().into_owned());
        if p.no_mmproj_offload == Some(true) {
            args.push("--no-mmproj-offload".into());
        }
    } else if p.no_mmproj.unwrap_or(true) {
        args.push("--no-mmproj".into());
    }

    // Apply offload strategy
    let offload_summary: String;
    let mut kv_k = p.cache_type_k.clone();
    let mut kv_v = p.cache_type_v.clone();
    let mut batch_size = p.batch_size;
    let mut ubatch_size = p.ubatch_size;
    let mut extra_ot: Vec<String> = Vec::new();

    match effective_mode {
        OffloadMode::InklingCache => {
            // Proven dynamic VRAM budgeting from start-inkling-2-mini.sh for Inkling-2-Mini on 8+ GB GPUs
            let is_q8 = spec.gguf.trunk_is_q8;
            let (mut fixed, floor, stage) = if is_q8 {
                (1501i64, 765i64, 823i64)
            } else {
                (1033i64, 464i64, 466i64)
            };

            let auto_kv = if effective_ctx > 65536 {
                "q4_0"
            } else {
                "q8_0"
            };
            let chosen_kv = kv_k.as_deref().unwrap_or(auto_kv).to_string();
            if kv_k.is_none() {
                kv_k = Some(chosen_kv.clone());
            }
            if kv_v.is_none() {
                kv_v = Some(chosen_kv.clone());
            }

            let kv_mib: i64 = if chosen_kv == "q4_0" {
                (effective_ctx as i64) * 144 / 16384
            } else {
                fixed += 60;
                (effective_ctx as i64) * 272 / 16384
            };

            let ub = ubatch_size.unwrap_or(2048) as i64;
            ubatch_size = Some(ub as u32);
            let b = batch_size.unwrap_or(2048).max(ub as u32);
            batch_size = Some(b);

            let f16max = p.f16_max_kv.unwrap_or(0) as i64;
            let cells = if f16max > 0 && f16max < effective_ctx as i64 {
                f16max
            } else {
                effective_ctx as i64
            };
            if f16max > 0 {
                env.insert("GGML_CUDA_FA_F16_MAX_KV".into(), f16max.to_string());
            }

            let mut compute = 131 + cells * 64 / 16384;
            if ub > 512 {
                compute += (ub - 512) * 28 / 100;
            }
            if compute < floor {
                compute = floor;
            }

            let base = fixed + kv_mib + compute;
            let free = free_vram_mib as i64;
            let hr = headroom as i64;
            let mut cache = (free - base - hr - 150) * 100 / 104;

            let prefetch_mode = p.prefetch.as_deref().unwrap_or("auto");
            let mut prefetch_on = false;
            if prefetch_mode != "0" && prefetch_mode != "off" && ub >= 1024 && free > 0 {
                let cache_pf = (free - base - stage - hr - 150) * 100 / 104;
                if prefetch_mode == "1" || prefetch_mode == "on" {
                    if free - base - stage >= hr {
                        prefetch_on = true;
                        cache = cache_pf;
                    }
                } else if prefetch_mode == "auto" && cache_pf >= 250 {
                    prefetch_on = true;
                    cache = cache_pf;
                }
            }
            if prefetch_on {
                env.insert("LLAMA_EXPERT_PREFETCH".into(), "1".into());
            }

            args.push("-ngl".into());
            args.push(p.gpu_layers.unwrap_or(99).to_string());
            args.push("-fit".into());
            args.push("off".into());
            args.push("-cmoe".into());
            extra_ot.push(r"token_embd\.weight=CPU".into());

            let final_cache = p.moe_cache_mib.map(|v| v as i64).unwrap_or(cache);
            if final_cache >= 250 {
                let admit = p.moe_cache_admit.unwrap_or(1.5);
                env.insert("LLAMA_MOE_CACHE_ADMIT".into(), format!("{admit}"));
                let cpu_share = p.moe_cache_cpu_share.unwrap_or(0.9);
                args.push("--moe-cache-mib".into());
                args.push(final_cache.to_string());
                args.push("--moe-cache-cpu-share".into());
                args.push(format!("{cpu_share}"));
                offload_summary = format!(
                    "inkling-cache (VRAM {free_vram_mib}/{total_vram_mib} MiB free, expert cache {final_cache} MiB, kv={chosen_kv}, ub={ub}, prefetch={prefetch_on})"
                );
            } else {
                offload_summary = format!(
                    "inkling-hybrid (VRAM {free_vram_mib}/{total_vram_mib} MiB free, trunk+KV on GPU, experts on CPU, kv={chosen_kv}, ub={ub})"
                );
            }
        }

        OffloadMode::MoeCache if is_qwen4 => {
            // Qwen4-35B-A3B (qwen4exp) VRAM-aware hybrid/full-GPU planner:
            // - Streams the ~10.8 GiB PLE n-gram table lazily from SSD (--lazy-mode on -ot ple=CPU).
            // - When running on the TriAttention-patched build with calibrated pre-RoPE Q stats,
            //   caps physical KV at budget + slack (~18.9K cells for budget=16384 -> 13.8x KV reduction)
            //   while exposing full logical 256K context: unlocks q8_0 KV, -ub 1024 (~600 t/s prefill),
            //   draft-mtp + blk.40 on GPU, and a 1.4-1.7 GiB MoE expert cache (~50-58 t/s decode)
            //   with ~800-1000 MiB VRAM headroom for desktop/Chromium.
            // - On stock builds without TriAttention, falls back to q4_0 KV + -ub 128 at >=128K context.
            // - Automatically scales up to full-GPU offload on 24+ GB GPUs (e.g. RTX 3090).
            let user_set_triattn = p
                .extra_args
                .iter()
                .any(|a| a == "--triattn-budget" || a == "--triattn-stats");
            let default_qwen4_stats = Paths::resolve()
                .ok()
                .map(|paths| paths.config_dir.join("triattn/qwen4-35b-a3b.triattn"));
            let resolved_triattn_stats = p.triattn_stats.clone().or_else(|| {
                if build.is_triattn_patched() {
                    default_qwen4_stats.filter(|path| path.exists())
                } else {
                    None
                }
            });
            let triattn_budget = p.triattn_budget.unwrap_or(16384);
            let triattn_window = p.triattn_window.unwrap_or(128);
            let triattn_sink = p.triattn_sink.unwrap_or(32);
            let triattn_divide = p.triattn_divide.unwrap_or(128);
            let triattn_active = build.is_triattn_patched()
                && !user_set_triattn
                && triattn_budget > 0
                && effective_ctx > triattn_budget as u64
                && resolved_triattn_stats
                    .as_ref()
                    .is_some_and(|path| path.exists());

            let auto_kv = if triattn_active || effective_ctx <= 65536 {
                "q8_0"
            } else {
                "q4_0"
            };
            let chosen_kv = kv_k.as_deref().unwrap_or(auto_kv).to_string();
            if kv_k.is_none() {
                kv_k = Some(chosen_kv.clone());
            }
            if kv_v.is_none() {
                kv_v = Some(chosen_kv.clone());
            }

            let free = free_vram_mib as i64;
            let hr = headroom as i64;
            let kv_per_32k: i64 = match chosen_kv.as_str() {
                "q4_0" | "q4_1" => 225, // 180 MiB attn + 45 MiB indexer per 32K
                "q8_0" => 425,          // 340 MiB attn + 85 MiB indexer per 32K
                _ => 800,               // f16: 640 MiB attn + 160 MiB indexer per 32K
            };
            let phys_ctx_for = |ub_c: u32, b_c: u32| -> i64 {
                if triattn_active {
                    let slack = triattn_divide + b_c.max(ub_c) + 256;
                    (((triattn_budget + slack + 255) / 256) * 256) as i64
                } else {
                    effective_ctx as i64
                }
            };
            // measured on the RTX 2070: the CUDA compute buffer grows by ~0.313 MiB per ubatch token
            // (334 MiB at -ub 1024, 1302 MiB at -ub 4096)
            let triattn_compute_mib = |ub_c: u32, phys_c: i64| -> i64 {
                let kv_extra = (phys_c * 10) / 16384;
                (14 + (ub_c as i64 * 313) / 1000 + kv_extra).max(240)
            };

            let user_lw = p
                .env
                .get("LLAMA_LAYERWISE_PREFILL")
                .is_some_and(|v| v != "0");
            let b = batch_size.unwrap_or(if triattn_active || effective_ctx < 131072 {
                4096
            } else {
                1024
            });
            let ub_default: u32 = if triattn_active {
                // Bigger ubatches stream the host experts to the GPU once per batch instead of once
                // per 1024 tokens (4K ubatch lifts real 4-6K prefill from ~340 to ~750-900 t/s).
                // Pick the largest ubatch that still leaves room for a useful MoE expert cache.
                let mut chosen = 1024u32;
                for cand in [4096u32, 2048u32, 1024u32] {
                    let phys_c = phys_ctx_for(cand, b);
                    let kv_c = (phys_c * kv_per_32k) / 32768 + 68;
                    let compute_c = triattn_compute_mib(cand, phys_c);
                    let mtp_c = ((phys_c * 80) / 32768 + 30).max(55);
                    let surplus = free - (2122 + kv_c + compute_c + 350) - mtp_c - hr;
                    if surplus >= 384 {
                        chosen = cand;
                        break;
                    }
                }
                chosen
            } else if effective_ctx >= 131072 {
                128
            } else {
                512
            };
            let ub = ubatch_size.unwrap_or(ub_default);
            // layer-wise prefill only when explicitly requested: its pageable uploads currently
            // serialize with the pass compute, while the regular -ub path already streams at PCIe speed
            let lw_want = build.is_triattn_patched() && triattn_active && user_lw && ub < 2048;

            let phys_ctx = phys_ctx_for(ub, b);
            let kv_mib = (phys_ctx * kv_per_32k) / 32768 + 68;
            let model_mib = (spec.gguf.total_size_bytes / (1024 * 1024)) as i64;
            let non_ple_mib = (model_mib - 11000).max(4000);

            let user_set_spec =
                p.model_draft.is_some() || p.extra_args.iter().any(|a| a == "--spec-type");
            let user_set_lazy = p
                .extra_args
                .iter()
                .any(|a| a == "--lazy-mode" || a == "-lzm");
            if !user_set_lazy {
                args.push("--lazy-mode".into());
                args.push("on".into());
            }
            // use the fast local PLE sidecar when present (the model files may be on a slow FUSE mount)
            if let Some(ple_cache) = qwen4_ple_cache_path(spec) {
                if ple_cache.exists() {
                    env.insert(
                        "LLAMA_QWEN4_PLE_FILE".into(),
                        ple_cache.to_string_lossy().into_owned(),
                    );
                }
            }

            if triattn_active {
                if let Some(stats_path) = &resolved_triattn_stats {
                    args.push("--triattn-stats".into());
                    args.push(stats_path.to_string_lossy().into_owned());
                    args.push("--triattn-budget".into());
                    args.push(triattn_budget.to_string());
                    args.push("--triattn-window".into());
                    args.push(triattn_window.to_string());
                    args.push("--triattn-sink".into());
                    args.push(triattn_sink.to_string());
                    args.push("--triattn-divide".into());
                    args.push(triattn_divide.to_string());
                }
            }

            // Full-GPU fast path (e.g. RTX 3090 / 4090 / 24-32 GB GPU)
            let full_gpu_need = non_ple_mib + kv_mib + 1400 + hr;
            if free >= full_gpu_need && p.cpu_moe != Some(true) && p.moe_cache_mib.is_none() {
                args.push("-ngl".into());
                args.push(p.gpu_layers.unwrap_or(99).to_string());
                args.push("-fit".into());
                args.push("off".into());
                let mut mtp_on = false;
                if !user_set_spec {
                    let mtp_need = (phys_ctx * 80) / 32768 + 250;
                    if free >= full_gpu_need + mtp_need {
                        args.push("--spec-type".into());
                        args.push("draft-mtp".into());
                        args.push("--spec-draft-n-max".into());
                        args.push(p.draft_max.unwrap_or(2).to_string());
                        args.push("--spec-draft-n-ubatch".into());
                        args.push("64".into());
                        args.push("-ctkd".into());
                        args.push("f16".into());
                        args.push("-ctvd".into());
                        args.push("f16".into());
                        mtp_on = true;
                    }
                }
                extra_ot.push("ple=CPU".into());
                offload_summary = format!(
                    "qwen4-gpu (VRAM {free_vram_mib}/{total_vram_mib} MiB free, kv={chosen_kv}, triattn={}, mtp={mtp_on}, ple=lazy-ssd)",
                    if triattn_active { format!("{triattn_budget}") } else { "off".into() }
                );
            } else {
                // Hybrid GPU+CPU path tuned for 8-16 GB GPUs
                ubatch_size = Some(ub);
                batch_size = Some(b);

                // Measured RTX 2070 target footprint: trunk ~2122 + kv + compute + ~350 CUDA ctx+transient
                let compute_mib: i64 = if triattn_active {
                    triattn_compute_mib(ub, phys_ctx)
                } else if chosen_kv.starts_with("q4") {
                    // Q4 KV dequantizes 1 layer into a 512 MiB f16 scratch at 256K (scales with ctx)
                    let dequant = (phys_ctx * 512) / 262144;
                    let qsa = (phys_ctx * ub as i64 * 185) / (262144 * 128);
                    (dequant + qsa).max(240)
                } else {
                    ((phys_ctx * ub as i64 * 220) / (262144 * 128)).max(240)
                };
                let target_mib = 2122 + kv_mib + compute_mib + 350;

                // Measured MTP delta with -ctkd f16 -ctvd f16 --spec-draft-n-ubatch 64:
                // ~66 MiB at phys_ctx=18.9K (TriAttention), ~660 MiB at phys_ctx=256K
                let mtp_delta_mib = if triattn_active {
                    ((phys_ctx * 80) / 32768 + 30).max(55)
                } else {
                    ((phys_ctx * 660) / 262144).max(260)
                };

                args.push("-ngl".into());
                args.push(p.gpu_layers.unwrap_or(99).to_string());
                args.push("-fit".into());
                args.push("off".into());

                let mut used = target_mib;
                let mut mtp_on = false;
                if !user_set_spec && free >= used + mtp_delta_mib + hr {
                    if build.is_triattn_patched() {
                        args.push("--spec-type".into());
                        args.push("ngram-mod,draft-mtp".into());
                        args.push("--spec-ngram-mod-n-match".into());
                        args.push("16".into());
                        args.push("--spec-ngram-mod-n-max".into());
                        args.push("24".into());
                        args.push("--spec-ngram-mod-n-min".into());
                        args.push("3".into());
                    } else {
                        args.push("--spec-type".into());
                        args.push("draft-mtp".into());
                    }
                    args.push("--spec-draft-n-max".into());
                    args.push(p.draft_max.unwrap_or(2).to_string());
                    args.push("--spec-draft-n-ubatch".into());
                    args.push("64".into());
                    args.push("-ctkd".into());
                    args.push("f16".into());
                    args.push("-ctvd".into());
                    args.push("f16".into());
                    used += mtp_delta_mib;
                    mtp_on = true;
                }

                // Only enable MoE cache if surplus >= 1024 MiB (below ~1 GiB, PCIe upload thrash hurts speed).
                // Note: -ot for blk.40 MUST precede -cmoe because tensor_buft_overrides is first-match-wins.
                // Combine into a single comma-separated -ot flag to avoid upstream deprecation warnings.
                let mut blk40_gpu = false;
                let mut surplus = free - used - hr;
                let mut qwen4_ot: Vec<String> = Vec::new();
                if mtp_on && surplus >= 1450 {
                    qwen4_ot.push(r"blk\.40\.ffn_.*_exps=CUDA0".into());
                    surplus -= 420;
                    blk40_gpu = true;
                }
                // Layer-wise prefill (PR #33946): uploads each layer's host experts once per batch (-b 4096)
                // instead of once per ubatch (-ub 1024), doubling 4K-8K prefill (~700-805 t/s on RTX 2070).
                // Reserves 2x416 MiB staging + F32 residual (32 MiB/1K batch) + extra h_nextn_dev if b > 2048.
                let mut lw_on = false;
                if lw_want && b > ub {
                    let resid_mib = (b as i64 * 32) / 1024;
                    let mtp_extra = if mtp_on && b > 2048 {
                        ((b as i64 - 2048) * 32) / 1024
                    } else {
                        0
                    };
                    let lw_vram_mib = 832 + resid_mib + mtp_extra;
                    if surplus >= lw_vram_mib + 700 {
                        surplus -= lw_vram_mib;
                        env.insert("LLAMA_LAYERWISE_PREFILL".into(), "1".into());
                        lw_on = true;
                    }
                }
                qwen4_ot.push("ple=CPU".into());
                qwen4_ot.push(r"token_embd\.weight=CPU".into());
                for ot in &p.override_tensor {
                    if !qwen4_ot.iter().any(|x| x == ot) {
                        qwen4_ot.push(ot.clone());
                    }
                }
                args.push("-ot".into());
                args.push(qwen4_ot.join(","));
                args.push("-cmoe".into());

                let min_cache = if lw_on { 640 } else { 384 };
                let final_cache = p.moe_cache_mib.map(|v| v as i64).unwrap_or_else(|| {
                    if surplus >= min_cache {
                        surplus
                    } else {
                        0
                    }
                });
                let mut ace_on = false;
                if final_cache >= 256 {
                    let cpu_share = p.moe_cache_cpu_share.unwrap_or(0.95);
                    args.push("--moe-cache-mib".into());
                    args.push(final_cache.to_string());
                    args.push("--moe-cache-cpu-share".into());
                    args.push(format!("{cpu_share}"));
                    if build.is_triattn_patched() {
                        let admit = p.moe_cache_admit.unwrap_or(0.8);
                        env.insert("LLAMA_MOE_CACHE_BG".into(), "1".into());
                        env.insert("LLAMA_MOE_CACHE_ADMIT".into(), format!("{admit}"));
                        env.insert("LLAMA_MOE_CACHE_BG_MAX".into(), "48".into());
                        // Cache-Aware ACE dynamic expert skipping (ace_safe: tau=0.10, renorm=0, m_min=4, L4-37)
                        if let Some(ace_path) = Paths::resolve()
                            .ok()
                            .map(|paths| paths.config_dir.join("ace/qwen4-35b-a3b.ace"))
                            .filter(|path| path.exists())
                        {
                            let disabled = p
                                .env
                                .get("LLAMA_MOE_ACE_TAU")
                                .and_then(|v| v.parse::<f32>().ok())
                                .map(|v| v <= 0.0)
                                .unwrap_or(false);
                            if !disabled {
                                env.insert(
                                    "LLAMA_MOE_ACE_FILE".into(),
                                    ace_path.to_string_lossy().into_owned(),
                                );
                                env.insert("LLAMA_MOE_ACE_MODE".into(), "cache_aware".into());
                                env.insert("LLAMA_MOE_ACE_TAU".into(), "0.10".into());
                                env.insert("LLAMA_MOE_ACE_RENORM".into(), "0".into());
                                env.insert("LLAMA_MOE_ACE_MIN".into(), "4".into());
                                env.insert("LLAMA_MOE_ACE_MIN_LAYER".into(), "4".into());
                                env.insert("LLAMA_MOE_ACE_MAX_LAYER".into(), "37".into());
                                ace_on = true;
                            }
                        }
                    }
                }

                offload_summary = if triattn_active {
                    format!(
                        "qwen4-triattn (VRAM {free_vram_mib}/{total_vram_mib} MiB free, margin {hr} MiB, budget={triattn_budget}/{effective_ctx}, kv={chosen_kv}, b={b}, ub={ub}, lw={lw_on}, mtp={mtp_on}, blk40_gpu={blk40_gpu}, moe_cache={final_cache} MiB, ace={ace_on})"
                    )
                } else {
                    format!(
                        "qwen4-hybrid (VRAM {free_vram_mib}/{total_vram_mib} MiB free, margin {hr} MiB, kv={chosen_kv}, ub={ub}, mtp={mtp_on}, blk40_gpu={blk40_gpu}, moe_cache={final_cache} MiB, ace={ace_on})"
                    )
                };
            }
        }

        OffloadMode::MoeCache if is_minicpm5 => {
            // MiniCPM5-15B-A2.5B (minicpm5_moe) VRAM-aware TriAttention + Async BG MoE Cache planner:
            // - Dense trunk is only ~719 MiB; TriAttention shrinks 256K q8_0 KV from 3.75 GiB -> ~275 MiB.
            // - Feeds all freed VRAM into the async background MoE cache (~4.0 GB = ~51% of all experts -> ~87% hit rate)
            //   plus lossless ngram-mod(16,24) drafting (82 t/s pure reasoning, 87-207 t/s coding/file edits).
            // - Auto-scales to full GPU offload on 12-24 GB GPUs.
            let user_set_triattn = p
                .extra_args
                .iter()
                .any(|a| a == "--triattn-budget" || a == "--triattn-stats");
            let default_cpm_stats = Paths::resolve()
                .ok()
                .map(|paths| paths.config_dir.join("triattn/minicpm5-15b-a2.5b.triattn"));
            let resolved_triattn_stats = p.triattn_stats.clone().or_else(|| {
                if build.is_triattn_patched() {
                    default_cpm_stats.filter(|path| path.exists())
                } else {
                    None
                }
            });
            let triattn_budget = p.triattn_budget.unwrap_or(16384);
            let triattn_window = p.triattn_window.unwrap_or(128);
            let triattn_sink = p.triattn_sink.unwrap_or(32);
            let triattn_divide = p.triattn_divide.unwrap_or(128);
            let triattn_active = build.is_triattn_patched()
                && !user_set_triattn
                && triattn_budget > 0
                && effective_ctx > triattn_budget as u64
                && resolved_triattn_stats
                    .as_ref()
                    .is_some_and(|path| path.exists());

            let auto_kv = if triattn_active || effective_ctx <= 65536 {
                "q8_0"
            } else {
                "q4_0"
            };
            let chosen_kv = kv_k.as_deref().unwrap_or(auto_kv).to_string();
            if kv_k.is_none() {
                kv_k = Some(chosen_kv.clone());
            }
            if kv_v.is_none() {
                kv_v = Some(chosen_kv.clone());
            }

            let ub = ubatch_size.unwrap_or(1024);
            let b = batch_size.unwrap_or(2048).max(ub);
            ubatch_size = Some(ub);
            batch_size = Some(b);

            let phys_ctx: i64 = if triattn_active {
                let slack = triattn_divide + b.max(ub) + 256;
                (((triattn_budget + slack + 255) / 256) * 256) as i64
            } else {
                effective_ctx as i64
            };

            // 28 full-attention layers x 2 (K+V) x 2 KV heads x 128 dims
            let kv_per_32k: i64 = match chosen_kv.as_str() {
                "q4_0" | "q4_1" => 260,
                "q8_0" => 480,
                _ => 896,
            };
            let kv_mib = (phys_ctx * kv_per_32k) / 32768;
            let model_mib = (spec.gguf.total_size_bytes / (1024 * 1024)) as i64;
            let free = free_vram_mib as i64;
            let hr = headroom as i64;

            let user_set_spec =
                p.model_draft.is_some() || p.extra_args.iter().any(|a| a == "--spec-type");

            if triattn_active {
                if let Some(stats_path) = &resolved_triattn_stats {
                    args.push("--triattn-stats".into());
                    args.push(stats_path.to_string_lossy().into_owned());
                    args.push("--triattn-budget".into());
                    args.push(triattn_budget.to_string());
                    args.push("--triattn-window".into());
                    args.push(triattn_window.to_string());
                    args.push("--triattn-sink".into());
                    args.push(triattn_sink.to_string());
                    args.push("--triattn-divide".into());
                    args.push(triattn_divide.to_string());
                }
            }

            if !user_set_spec && build.is_triattn_patched() {
                args.push("--spec-type".into());
                args.push("ngram-mod".into());
                args.push("--spec-ngram-mod-n-match".into());
                args.push("16".into());
                args.push("--spec-ngram-mod-n-max".into());
                args.push("24".into());
                args.push("--spec-ngram-mod-n-min".into());
                args.push("3".into());
            }

            // Full-GPU fast path (e.g. 12-24 GB GPU)
            let full_gpu_need = model_mib + kv_mib + 600 + hr;
            if free >= full_gpu_need && p.cpu_moe != Some(true) && p.moe_cache_mib.is_none() {
                args.push("-ngl".into());
                args.push(p.gpu_layers.unwrap_or(99).to_string());
                args.push("-fit".into());
                args.push("off".into());
                offload_summary = format!(
                    "minicpm5-gpu (VRAM {free_vram_mib}/{total_vram_mib} MiB free, kv={chosen_kv}, triattn={})",
                    if triattn_active { format!("{triattn_budget}") } else { "off".into() }
                );
            } else {
                // Measured RTX 2070 base: ~719 dense trunk + kv_mib + ~370 compute (-ub 1024) + ~230 CUDA ctx+transient
                let compute_mib: i64 = 370 + ((ub as i64 - 1024).max(0) * 180) / 1024;
                let base_mib = 719 + kv_mib + compute_mib + 230;
                let host_experts_mib = (model_mib - 850).max(1024);
                let surplus = (free - base_mib - hr).clamp(0, host_experts_mib);

                args.push("-ngl".into());
                args.push(p.gpu_layers.unwrap_or(99).to_string());
                args.push("-fit".into());
                args.push("off".into());
                args.push("-cmoe".into());
                extra_ot.push(r"token_embd\.weight=CPU".into());

                let final_cache = p.moe_cache_mib.map(|v| v as i64).unwrap_or_else(|| {
                    if surplus >= 512 {
                        surplus
                    } else {
                        0
                    }
                });
                if final_cache >= 256 {
                    let cpu_share = p.moe_cache_cpu_share.unwrap_or(0.9);
                    args.push("--moe-cache-mib".into());
                    args.push(final_cache.to_string());
                    args.push("--moe-cache-cpu-share".into());
                    args.push(format!("{cpu_share}"));
                    if build.is_triattn_patched() {
                        let admit = p.moe_cache_admit.unwrap_or(0.8);
                        env.insert("LLAMA_MOE_CACHE_BG".into(), "1".into());
                        env.insert("LLAMA_MOE_CACHE_ADMIT".into(), format!("{admit}"));
                        env.insert("LLAMA_MOE_CACHE_BG_MAX".into(), "48".into());
                    }
                }

                offload_summary = if triattn_active {
                    format!(
                        "minicpm5-triattn (VRAM {free_vram_mib}/{total_vram_mib} MiB free, margin {hr} MiB, budget={triattn_budget}/{effective_ctx}, kv={chosen_kv}, ub={ub}, moe_cache={final_cache} MiB)"
                    )
                } else {
                    format!(
                        "minicpm5-hybrid (VRAM {free_vram_mib}/{total_vram_mib} MiB free, margin {hr} MiB, kv={chosen_kv}, ub={ub}, moe_cache={final_cache} MiB)"
                    )
                };
            }
        }

        OffloadMode::MoeCache => {
            // General MoE expert cache mode
            let chosen_kv = kv_k.as_deref().unwrap_or("q8_0").to_string();
            if kv_k.is_none() {
                kv_k = Some(chosen_kv.clone());
            }
            if kv_v.is_none() {
                kv_v = Some(chosen_kv.clone());
            }
            args.push("-ngl".into());
            args.push(p.gpu_layers.unwrap_or(99).to_string());
            args.push("-fit".into());
            args.push("off".into());
            args.push("-cmoe".into());
            extra_ot.push(r"token_embd\.weight=CPU".into());

            let model_mib = (spec.gguf.total_size_bytes / (1024 * 1024)) as i64;
            // Conservative dense+KV+compute estimate (~15% of MoE model + KV)
            let est_base = (model_mib / 8).clamp(800, 2200) + (effective_ctx as i64 * 200 / 16384);
            let auto_cache = (free_vram_mib as i64 - est_base - headroom as i64 - 250).max(0);
            let final_cache = p.moe_cache_mib.map(|v| v as i64).unwrap_or(auto_cache);
            if final_cache >= 256 {
                let cpu_share = p.moe_cache_cpu_share.unwrap_or(0.9);
                args.push("--moe-cache-mib".into());
                args.push(final_cache.to_string());
                args.push("--moe-cache-cpu-share".into());
                args.push(format!("{cpu_share}"));
                offload_summary = format!(
                    "moe-cache (VRAM {free_vram_mib} MiB free, expert cache {final_cache} MiB, cpu_share={cpu_share})"
                );
            } else {
                offload_summary = format!(
                    "moe-cache (VRAM {free_vram_mib} MiB free, trunk+KV on GPU, experts on CPU)"
                );
            }
        }

        OffloadMode::Fit | OffloadMode::Auto => {
            if kv_k.is_none() {
                kv_k = Some("q8_0".into());
            }
            if kv_v.is_none() {
                kv_v = Some("q8_0".into());
            }
            // Safety guard if inkling2_loop is ever launched with an UNPATCHED llama.cpp build
            if is_inkling && !is_patched_inkling_build {
                if batch_size.is_none() && ubatch_size.is_none() {
                    batch_size = Some(31);
                    ubatch_size = Some(31);
                    tracing::warn!(
                        "Model '{}' is inkling2_loop on unpatched build '{}': clamping batch/ubatch=31 to prevent CUDA OOM. Tag --build inkling2 for 30+ tok/s!",
                        spec.name,
                        build_tag
                    );
                }
            }
            args.push("-fit".into());
            args.push(p.fit.as_deref().unwrap_or("on").to_string());
            args.push("-fitt".into());
            args.push(p.fit_target.clone().unwrap_or_else(|| headroom.to_string()));
            if let Some(fc) = p.fit_ctx {
                args.push("-fitc".into());
                args.push(fc.to_string());
            }
            if let Some(ngl) = p.gpu_layers {
                args.push("-ngl".into());
                args.push(ngl.to_string());
            }
            if p.cpu_moe == Some(true) {
                args.push("-cmoe".into());
            }
            if let Some(nc) = p.n_cpu_moe {
                args.push("-ncmoe".into());
                args.push(nc.to_string());
            }
            if let Some(mc) = p.moe_cache_mib {
                args.push("--moe-cache-mib".into());
                args.push(mc.to_string());
            }
            if let Some(cs) = p.moe_cache_cpu_share {
                args.push("--moe-cache-cpu-share".into());
                args.push(format!("{cs}"));
            }
            let kind = if is_moe { "MoE" } else { "dense" };
            offload_summary = format!(
                "fit ({kind}, VRAM {free_vram_mib}/{total_vram_mib} MiB free, target margin {headroom} MiB)"
            );
        }

        OffloadMode::Gpu => {
            if kv_k.is_none() {
                kv_k = Some("q8_0".into());
            }
            if kv_v.is_none() {
                kv_v = Some("q8_0".into());
            }
            args.push("-ngl".into());
            args.push(p.gpu_layers.unwrap_or(999).to_string());
            args.push("-fit".into());
            args.push("off".into());
            offload_summary =
                format!("gpu (all layers, VRAM {free_vram_mib}/{total_vram_mib} MiB free)");
        }

        OffloadMode::Cpu => {
            args.push("-ngl".into());
            args.push("0".into());
            args.push("-fit".into());
            args.push("off".into());
            env.insert("CUDA_VISIBLE_DEVICES".into(), String::new());
            offload_summary = "cpu (100% CPU)".into();
        }

        OffloadMode::Manual => {
            if let Some(ngl) = p.gpu_layers {
                args.push("-ngl".into());
                args.push(ngl.to_string());
            }
            if let Some(fit) = &p.fit {
                args.push("-fit".into());
                args.push(fit.clone());
            }
            if let Some(ft) = &p.fit_target {
                args.push("-fitt".into());
                args.push(ft.clone());
            }
            if let Some(fc) = p.fit_ctx {
                args.push("-fitc".into());
                args.push(fc.to_string());
            }
            if p.cpu_moe == Some(true) {
                args.push("-cmoe".into());
            }
            if let Some(nc) = p.n_cpu_moe {
                args.push("-ncmoe".into());
                args.push(nc.to_string());
            }
            if let Some(mc) = p.moe_cache_mib {
                args.push("--moe-cache-mib".into());
                args.push(mc.to_string());
            }
            if let Some(cs) = p.moe_cache_cpu_share {
                args.push("--moe-cache-cpu-share".into());
                args.push(format!("{cs}"));
            }
            offload_summary = "manual".into();
        }
    }

    // KV cache types
    if let Some(k) = kv_k {
        args.push("-ctk".into());
        args.push(k);
    }
    if let Some(v) = kv_v {
        args.push("-ctv".into());
        args.push(v);
    }

    // Batching
    if let Some(b) = batch_size {
        args.push("-b".into());
        args.push(b.to_string());
    }
    if let Some(ub) = ubatch_size {
        args.push("-ub".into());
        args.push(ub.to_string());
    }
    if let Some(cram) = p.cache_ram {
        args.push("--cache-ram".into());
        args.push(cram.to_string());
    }
    if p.context_shift == Some(true) {
        args.push("--context-shift".into());
    }
    if let Some(keep) = p.keep {
        args.push("--keep".into());
        args.push(keep.to_string());
    }

    // Threads & CPU tuning
    if let Some(t) = p.threads {
        args.push("-t".into());
        args.push(t.to_string());
    }
    if let Some(tb) = p.threads_batch {
        args.push("-tb".into());
        args.push(tb.to_string());
    }
    if let Some(numa) = &p.numa {
        args.push("--numa".into());
        args.push(numa.clone());
    }
    if let Some(prio) = p.prio {
        args.push("--prio".into());
        args.push(prio.to_string());
    }
    if let Some(poll) = p.poll {
        args.push("--poll".into());
        args.push(poll.to_string());
    }

    // Multi-GPU / device / tensor overrides
    if let Some(sm) = &p.split_mode {
        args.push("-sm".into());
        args.push(sm.clone());
    }
    if let Some(ts) = &p.tensor_split {
        args.push("-ts".into());
        args.push(ts.clone());
    }
    if let Some(mg) = p.main_gpu {
        args.push("-mg".into());
        args.push(mg.to_string());
    }
    if let Some(dev) = &p.device {
        args.push("-dev".into());
        args.push(dev.clone());
    }
    let mut merged_ot: Vec<String> = Vec::new();
    let already_emitted_ot = args.iter().any(|a| a == "-ot");
    if !already_emitted_ot {
        for ot in extra_ot {
            if !p.override_tensor.iter().any(|x| x == &ot) {
                merged_ot.push(ot);
            }
        }
        for ot in &p.override_tensor {
            merged_ot.push(ot.clone());
        }
        if !merged_ot.is_empty() {
            args.push("-ot".into());
            args.push(merged_ot.join(","));
        }
    }
    if p.no_op_offload == Some(true) {
        args.push("--no-op-offload".into());
    }
    if p.no_kv_offload == Some(true) {
        args.push("--no-kv-offload".into());
    }
    if p.kv_unified == Some(true) {
        args.push("--kv-unified".into());
    }

    // Attention / RoPE / YaRN
    if p.swa_full == Some(true) {
        args.push("--swa-full".into());
    }
    if let Some(rs) = &p.rope_scaling {
        args.push("--rope-scaling".into());
        args.push(rs.clone());
    }
    if let Some(rfb) = p.rope_freq_base {
        args.push("--rope-freq-base".into());
        args.push(format!("{rfb}"));
    }
    if let Some(rfs) = p.rope_freq_scale {
        args.push("--rope-freq-scale".into());
        args.push(format!("{rfs}"));
    }
    if let Some(yoc) = p.yarn_orig_ctx {
        args.push("--yarn-orig-ctx".into());
        args.push(yoc.to_string());
    }
    if let Some(yef) = p.yarn_ext_factor {
        args.push("--yarn-ext-factor".into());
        args.push(format!("{yef}"));
    }
    if let Some(yaf) = p.yarn_attn_factor {
        args.push("--yarn-attn-factor".into());
        args.push(format!("{yaf}"));
    }

    // Loading flags
    if let Some(lm) = &p.load_mode {
        args.push("--load-mode".into());
        args.push(lm.clone());
    } else if p.mmap == Some(false) {
        args.push("--no-mmap".into());
    }
    if p.mlock == Some(true) {
        args.push("--mlock".into());
    }
    if p.no_repack == Some(true) {
        args.push("--no-repack".into());
    }
    if p.no_host == Some(true) {
        args.push("--no-host".into());
    }
    if p.no_warmup == Some(true) {
        args.push("--no-warmup".into());
    }

    // Chat template & reasoning
    if let Some(ct) = &p.chat_template {
        args.push("--chat-template".into());
        args.push(ct.clone());
    }
    if let Some(ctf) = &p.chat_template_file {
        args.push("--chat-template-file".into());
        args.push(ctf.to_string_lossy().into_owned());
    }
    if let Some(r) = &p.reasoning {
        args.push("--reasoning".into());
        args.push(r.clone());
    }
    if let Some(rf) = &p.reasoning_format {
        args.push("--reasoning-format".into());
        args.push(rf.clone());
    }
    if let Some(re) = &p.reasoning_effort {
        args.push("--reasoning-effort".into());
        args.push(re.clone());
    }
    if let Some(rb) = p.reasoning_budget {
        args.push("--reasoning-budget".into());
        args.push(rb.to_string());
    }
    if p.reasoning_preserve == Some(false) {
        args.push("--no-reasoning-preserve".into());
    }

    // Sampling defaults
    if let Some(v) = p.temp {
        args.push("--temp".into());
        args.push(format!("{v}"));
    }
    if let Some(v) = p.top_p {
        args.push("--top-p".into());
        args.push(format!("{v}"));
    }
    if let Some(v) = p.top_k {
        args.push("--top-k".into());
        args.push(v.to_string());
    }
    if let Some(v) = p.min_p {
        args.push("--min-p".into());
        args.push(format!("{v}"));
    }
    if let Some(v) = p.typical_p {
        args.push("--typical".into());
        args.push(format!("{v}"));
    }
    if let Some(v) = p.repeat_penalty {
        args.push("--repeat-penalty".into());
        args.push(format!("{v}"));
    }
    if let Some(v) = p.repeat_last_n {
        args.push("--repeat-last-n".into());
        args.push(v.to_string());
    }
    if let Some(v) = p.presence_penalty {
        args.push("--presence-penalty".into());
        args.push(format!("{v}"));
    }
    if let Some(v) = p.frequency_penalty {
        args.push("--frequency-penalty".into());
        args.push(format!("{v}"));
    }
    if let Some(v) = p.dry_multiplier {
        args.push("--dry-multiplier".into());
        args.push(format!("{v}"));
    }
    if let Some(v) = p.xtc_probability {
        args.push("--xtc-probability".into());
        args.push(format!("{v}"));
    }
    if let Some(v) = p.seed {
        args.push("--seed".into());
        args.push(v.to_string());
    }

    // Speculative decoding (skip --spec-draft-n-max if qwen4-auto already emitted it)
    let has_spec_n_max = args.iter().any(|a| a == "--spec-draft-n-max");
    if let Some(md) = &p.model_draft {
        args.push("-md".into());
        args.push(md.to_string_lossy().into_owned());
    }
    if let Some(v) = p.draft_max {
        if !has_spec_n_max {
            args.push("--spec-draft-n-max".into());
            args.push(v.to_string());
        }
    }
    if let Some(v) = p.draft_min {
        args.push("--spec-draft-n-min".into());
        args.push(v.to_string());
    }
    if let Some(v) = p.draft_p_min {
        args.push("--spec-draft-p-min".into());
        args.push(format!("{v}"));
    }
    if let Some(v) = p.gpu_layers_draft {
        args.push("-ngld".into());
        args.push(v.to_string());
    }

    // Build default extra args, then model-specific raw extra args (last flag wins in llama-server!)
    args.extend(build.default_args.iter().cloned());
    args.extend(p.extra_args.iter().cloned());

    // Model-specific env vars win over auto-computed env
    for (k, v) in &p.env {
        env.insert(k.clone(), v.clone());
    }

    Ok(LaunchPlan {
        binary: build.binary.clone(),
        args,
        env,
        effective_ctx,
        offload_summary,
        build_tag: build_tag.to_string(),
    })
}
