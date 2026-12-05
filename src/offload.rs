use crate::config::{AppConfig, BuildConfig, ModelSpec, OffloadMode};
use crate::gpu::query_gpus;
use anyhow::Result;
use std::collections::BTreeMap;
use std::path::PathBuf;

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
    let headroom = spec
        .vram_headroom_mib
        .unwrap_or(cfg.default_vram_headroom_mib);

    let merged_params = spec.params.merge_over(&cfg.defaults);
    let p = &merged_params;
    let is_inkling = spec.gguf.architecture == "inkling2_loop" || spec.gguf.architecture == "inkling2";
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
            } else {
                OffloadMode::Fit
            }
        }
        other => other,
    };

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

            let auto_kv = if effective_ctx > 65536 { "q4_0" } else { "q8_0" };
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
            args.push(
                p.fit_target
                    .clone()
                    .unwrap_or_else(|| headroom.to_string()),
            );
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
            offload_summary = format!("gpu (all layers, VRAM {free_vram_mib}/{total_vram_mib} MiB free)");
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
    for ot in extra_ot {
        if !p.override_tensor.iter().any(|x| x == &ot) {
            args.push("-ot".into());
            args.push(ot);
        }
    }
    for ot in &p.override_tensor {
        args.push("-ot".into());
        args.push(ot.clone());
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

    // Speculative decoding
    if let Some(md) = &p.model_draft {
        args.push("-md".into());
        args.push(md.to_string_lossy().into_owned());
    }
    if let Some(v) = p.draft_max {
        args.push("--draft-max".into());
        args.push(v.to_string());
    }
    if let Some(v) = p.draft_min {
        args.push("--draft-min".into());
        args.push(v.to_string());
    }
    if let Some(v) = p.draft_p_min {
        args.push("--draft-p-min".into());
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
