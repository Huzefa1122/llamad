use crate::gguf::{GgufSummary, inspect_gguf};
use anyhow::{Context, Result, bail};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AppConfig {
    #[serde(default = "default_host")]
    pub host: String,
    #[serde(default = "default_build_name")]
    pub default_build: String,
    #[serde(default = "default_max_loaded")]
    pub max_loaded_models: usize,
    #[serde(default = "default_keep_alive")]
    pub default_keep_alive: String,
    #[serde(default = "default_vram_headroom")]
    pub default_vram_headroom_mib: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_offload: Option<OffloadMode>,
    #[serde(default)]
    pub defaults: LlamaParams,
    #[serde(default)]
    pub builds: BTreeMap<String, BuildConfig>,
}

fn default_host() -> String {
    "0.0.0.0:11434".to_string()
}
fn default_build_name() -> String {
    "latest".to_string()
}
fn default_max_loaded() -> usize {
    1
}
fn default_keep_alive() -> String {
    "10m".to_string()
}
fn default_vram_headroom() -> u64 {
    500
}

impl Default for AppConfig {
    fn default() -> Self {
        Self {
            host: default_host(),
            default_build: default_build_name(),
            max_loaded_models: default_max_loaded(),
            default_keep_alive: default_keep_alive(),
            default_vram_headroom_mib: default_vram_headroom(),
            default_offload: None,
            defaults: LlamaParams::default(),
            builds: BTreeMap::new(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BuildConfig {
    pub binary: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lib_dir: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub env: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub default_args: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub notes: Option<String>,
}

impl BuildConfig {
    /// Detect if this build directory contains shared libs like libllama.so / libggml.so.
    pub fn effective_lib_dir(&self) -> Option<PathBuf> {
        if let Some(d) = &self.lib_dir {
            return Some(d.clone());
        }
        let parent = self.binary.parent()?;
        if parent.join("libllama.so").exists() || parent.join("libggml.so").exists() {
            Some(parent.to_path_buf())
        } else {
            None
        }
    }

    /// Detect if this build is the patched Inkling2 build (has fused ggml_ink_* / per-split host copy).
    pub fn is_inkling_patched(&self) -> bool {
        let s = self.binary.to_string_lossy().to_ascii_lowercase();
        if s.contains("inkling") {
            return true;
        }
        if let Some(lib_dir) = self.effective_lib_dir() {
            let lib_str = lib_dir.to_string_lossy().to_ascii_lowercase();
            if lib_str.contains("inkling") {
                return true;
            }
        }
        false
    }

    /// Detect if this build has the TriAttention KV compression patch.
    pub fn is_triattn_patched(&self) -> bool {
        let s = self.binary.to_string_lossy().to_ascii_lowercase();
        if s.contains("triattn") {
            return true;
        }
        if let Some(lib_dir) = self.effective_lib_dir() {
            let lib_str = lib_dir.to_string_lossy().to_ascii_lowercase();
            if lib_str.contains("triattn") {
                return true;
            }
        }
        false
    }

    /// Detect if this build is the native strata-nemochonk server binary.
    pub fn is_strata_nemochonk(&self) -> bool {
        let s = self.binary.to_string_lossy().to_ascii_lowercase();
        s.contains("strata-nemochonk") || s.contains("strata_nemochonk")
    }

    /// Detect if this build is the custom ChonkEngine binary (3-tier MXFP4 VRAM->DDR5->io_uring).
    pub fn is_chonk_engine(&self) -> bool {
        let s = self.binary.to_string_lossy().to_ascii_lowercase();
        s.contains("chonk-engine") || s.contains("chonkengine")
    }

    /// Detect if this build is the custom ChonkQwen4 binary (Qwen4-35B-A3B IQ4_XS + Q8_0 PLE + TriAttn + MTP).
    pub fn is_chonk_qwen4(&self) -> bool {
        let s = self.binary.to_string_lossy().to_ascii_lowercase();
        s.contains("chonk-qwen4") || s.contains("chonkqwen4")
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "kebab-case")]
pub enum OffloadMode {
    /// Automatic: uses Inkling MoE cache formula for inkling2_loop on patched builds,
    /// --fit on for standard models, or safety-guarded hybrid on unpatched builds.
    #[default]
    Auto,
    /// Dynamic Inkling-2 expert cache sizing from live free VRAM (start-inkling-2-mini.sh strategy).
    InklingCache,
    /// General MoE expert cache (-ngl 99 -cmoe --moe-cache-mib <auto> --moe-cache-cpu-share 0.9).
    MoeCache,
    /// Delegate to llama-server's built-in --fit on with headroom target.
    Fit,
    /// Offload everything to GPU (-ngl 99 -fit off).
    Gpu,
    /// CPU-only (-ngl 0 -fit off).
    Cpu,
    /// Pass user params verbatim without auto-offload heuristics.
    Manual,
}

impl std::fmt::Display for OffloadMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            OffloadMode::Auto => write!(f, "auto"),
            OffloadMode::InklingCache => write!(f, "inkling-cache"),
            OffloadMode::MoeCache => write!(f, "moe-cache"),
            OffloadMode::Fit => write!(f, "fit"),
            OffloadMode::Gpu => write!(f, "gpu"),
            OffloadMode::Cpu => write!(f, "cpu"),
            OffloadMode::Manual => write!(f, "manual"),
        }
    }
}

impl std::str::FromStr for OffloadMode {
    type Err = anyhow::Error;
    fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(OffloadMode::Auto),
            "inkling-cache" | "inkling" => Ok(OffloadMode::InklingCache),
            "moe-cache" | "moecache" => Ok(OffloadMode::MoeCache),
            "fit" => Ok(OffloadMode::Fit),
            "gpu" | "all-gpu" => Ok(OffloadMode::Gpu),
            "cpu" | "cpu-only" => Ok(OffloadMode::Cpu),
            "manual" | "none" => Ok(OffloadMode::Manual),
            other => bail!(
                "Invalid offload mode '{other}'. Expected one of: auto, inkling-cache, moe-cache, fit, gpu, cpu, manual"
            ),
        }
    }
}

/// Full llama.cpp server parameter set. Every unset field falls back to smart defaults or llama-server defaults.
/// Any additional llama-server CLI flag can also be passed via `extra_args` and env vars via `env`.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct LlamaParams {
    // Context & batching
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ctx_size: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub batch_size: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ubatch_size: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parallel: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_ram: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub context_shift: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keep: Option<i32>,

    // CPU & threads
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threads: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub threads_batch: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub numa: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prio: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub poll: Option<u32>,

    // GPU & MoE offloading
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_layers: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub split_mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tensor_split: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub main_gpu: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub device: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit: Option<String>, // "on" | "off"
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit_target: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fit_ctx: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cpu_moe: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub n_cpu_moe: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moe_cache_mib: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moe_cache_cpu_share: Option<f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub override_tensor: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub no_op_offload: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub no_kv_offload: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_unified: Option<bool>,

    // Attention, KV cache & RoPE/YaRN
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub flash_attn: Option<String>, // "on" | "off" | "auto"
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_type_k: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cache_type_v: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub swa_full: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_scaling: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_freq_base: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rope_freq_scale: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub yarn_orig_ctx: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub yarn_ext_factor: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub yarn_attn_factor: Option<f32>,

    // Loading & multimodal
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mmap: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mlock: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub load_mode: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub no_repack: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub no_host: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub no_warmup: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub no_mmproj: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub no_mmproj_offload: Option<bool>,

    // Chat template & reasoning
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub jinja: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat_template: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chat_template_file: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_format: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_effort: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_budget: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_preserve: Option<bool>,

    // Sampling defaults
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temp: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub typical_p: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repeat_penalty: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub repeat_last_n: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub presence_penalty: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub frequency_penalty: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub dry_multiplier: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub xtc_probability: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub seed: Option<i64>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stop: Vec<String>,

    // Speculative decoding
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_draft: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_max: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_min: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub draft_p_min: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_layers_draft: Option<i32>,

    // Inkling2 / patched-engine tuning
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prefetch: Option<String>, // "0" | "1" | "auto"
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub f16_max_kv: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub moe_cache_admit: Option<f32>,

    // TriAttention KV compression (arXiv:2604.04921 + arXiv:2607.13051)
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub triattn_stats: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub triattn_budget: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub triattn_window: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub triattn_sink: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub triattn_divide: Option<u32>,

    // Arbitrary passthrough to llama-server
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub extra_args: Vec<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub env: BTreeMap<String, String>,
}

impl LlamaParams {
    /// Merge `self` (model-specific overrides) on top of `base` (global `[defaults]`).
    pub fn merge_over(&self, base: &LlamaParams) -> LlamaParams {
        let mut env = base.env.clone();
        for (k, v) in &self.env {
            env.insert(k.clone(), v.clone());
        }
        let mut extra_args = base.extra_args.clone();
        extra_args.extend(self.extra_args.iter().cloned());
        let mut override_tensor = base.override_tensor.clone();
        override_tensor.extend(self.override_tensor.iter().cloned());
        let stop = if self.stop.is_empty() {
            base.stop.clone()
        } else {
            self.stop.clone()
        };

        LlamaParams {
            ctx_size: self.ctx_size.or(base.ctx_size),
            batch_size: self.batch_size.or(base.batch_size),
            ubatch_size: self.ubatch_size.or(base.ubatch_size),
            parallel: self.parallel.or(base.parallel),
            cache_ram: self.cache_ram.or(base.cache_ram),
            context_shift: self.context_shift.or(base.context_shift),
            keep: self.keep.or(base.keep),
            threads: self.threads.or(base.threads),
            threads_batch: self.threads_batch.or(base.threads_batch),
            numa: self.numa.clone().or_else(|| base.numa.clone()),
            prio: self.prio.or(base.prio),
            poll: self.poll.or(base.poll),
            gpu_layers: self.gpu_layers.or(base.gpu_layers),
            split_mode: self.split_mode.clone().or_else(|| base.split_mode.clone()),
            tensor_split: self.tensor_split.clone().or_else(|| base.tensor_split.clone()),
            main_gpu: self.main_gpu.or(base.main_gpu),
            device: self.device.clone().or_else(|| base.device.clone()),
            fit: self.fit.clone().or_else(|| base.fit.clone()),
            fit_target: self.fit_target.clone().or_else(|| base.fit_target.clone()),
            fit_ctx: self.fit_ctx.or(base.fit_ctx),
            cpu_moe: self.cpu_moe.or(base.cpu_moe),
            n_cpu_moe: self.n_cpu_moe.or(base.n_cpu_moe),
            moe_cache_mib: self.moe_cache_mib.or(base.moe_cache_mib),
            moe_cache_cpu_share: self.moe_cache_cpu_share.or(base.moe_cache_cpu_share),
            override_tensor,
            no_op_offload: self.no_op_offload.or(base.no_op_offload),
            no_kv_offload: self.no_kv_offload.or(base.no_kv_offload),
            kv_unified: self.kv_unified.or(base.kv_unified),
            flash_attn: self.flash_attn.clone().or_else(|| base.flash_attn.clone()),
            cache_type_k: self.cache_type_k.clone().or_else(|| base.cache_type_k.clone()),
            cache_type_v: self.cache_type_v.clone().or_else(|| base.cache_type_v.clone()),
            swa_full: self.swa_full.or(base.swa_full),
            rope_scaling: self.rope_scaling.clone().or_else(|| base.rope_scaling.clone()),
            rope_freq_base: self.rope_freq_base.or(base.rope_freq_base),
            rope_freq_scale: self.rope_freq_scale.or(base.rope_freq_scale),
            yarn_orig_ctx: self.yarn_orig_ctx.or(base.yarn_orig_ctx),
            yarn_ext_factor: self.yarn_ext_factor.or(base.yarn_ext_factor),
            yarn_attn_factor: self.yarn_attn_factor.or(base.yarn_attn_factor),
            mmap: self.mmap.or(base.mmap),
            mlock: self.mlock.or(base.mlock),
            load_mode: self.load_mode.clone().or_else(|| base.load_mode.clone()),
            no_repack: self.no_repack.or(base.no_repack),
            no_host: self.no_host.or(base.no_host),
            no_warmup: self.no_warmup.or(base.no_warmup),
            no_mmproj: self.no_mmproj.or(base.no_mmproj),
            no_mmproj_offload: self.no_mmproj_offload.or(base.no_mmproj_offload),
            jinja: self.jinja.or(base.jinja),
            chat_template: self.chat_template.clone().or_else(|| base.chat_template.clone()),
            chat_template_file: self.chat_template_file.clone().or_else(|| base.chat_template_file.clone()),
            reasoning: self.reasoning.clone().or_else(|| base.reasoning.clone()),
            reasoning_format: self.reasoning_format.clone().or_else(|| base.reasoning_format.clone()),
            reasoning_effort: self.reasoning_effort.clone().or_else(|| base.reasoning_effort.clone()),
            reasoning_budget: self.reasoning_budget.or(base.reasoning_budget),
            reasoning_preserve: self.reasoning_preserve.or(base.reasoning_preserve),
            temp: self.temp.or(base.temp),
            top_p: self.top_p.or(base.top_p),
            top_k: self.top_k.or(base.top_k),
            min_p: self.min_p.or(base.min_p),
            typical_p: self.typical_p.or(base.typical_p),
            repeat_penalty: self.repeat_penalty.or(base.repeat_penalty),
            repeat_last_n: self.repeat_last_n.or(base.repeat_last_n),
            presence_penalty: self.presence_penalty.or(base.presence_penalty),
            frequency_penalty: self.frequency_penalty.or(base.frequency_penalty),
            dry_multiplier: self.dry_multiplier.or(base.dry_multiplier),
            xtc_probability: self.xtc_probability.or(base.xtc_probability),
            seed: self.seed.or(base.seed),
            stop,
            model_draft: self.model_draft.clone().or_else(|| base.model_draft.clone()),
            draft_max: self.draft_max.or(base.draft_max),
            draft_min: self.draft_min.or(base.draft_min),
            draft_p_min: self.draft_p_min.or(base.draft_p_min),
            gpu_layers_draft: self.gpu_layers_draft.or(base.gpu_layers_draft),
            prefetch: self.prefetch.clone().or_else(|| base.prefetch.clone()),
            f16_max_kv: self.f16_max_kv.or(base.f16_max_kv),
            moe_cache_admit: self.moe_cache_admit.or(base.moe_cache_admit),
            triattn_stats: self.triattn_stats.clone().or_else(|| base.triattn_stats.clone()),
            triattn_budget: self.triattn_budget.or(base.triattn_budget),
            triattn_window: self.triattn_window.or(base.triattn_window),
            triattn_sink: self.triattn_sink.or(base.triattn_sink),
            triattn_divide: self.triattn_divide.or(base.triattn_divide),
            extra_args,
            env,
        }
    }
}

pub const ALL_PARAM_NAMES: &[&str] = &[
    "num_ctx",
    "num_batch",
    "num_thread",
    "num_gpu",
    "num_predict",
    "ctx_size",
    "batch_size",
    "ubatch_size",
    "parallel",
    "threads",
    "threads_batch",
    "gpu_layers",
    "flash_attn",
    "cache_type_k",
    "cache_type_v",
    "cache_ram",
    "cpu_moe",
    "n_cpu_moe",
    "moe_cache_mib",
    "moe_cache_cpu_share",
    "override_tensor",
    "fit",
    "fit_target",
    "fit_ctx",
    "load_mode",
    "mmap",
    "mlock",
    "reasoning",
    "reasoning_format",
    "reasoning_effort",
    "reasoning_budget",
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "repeat_penalty",
    "repeat_last_n",
    "presence_penalty",
    "frequency_penalty",
    "seed",
    "prefetch",
    "f16_max_kv",
    "moe_cache_admit",
    "triattn_stats",
    "triattn_budget",
    "triattn_window",
    "triattn_sink",
    "triattn_divide",
    "offload",
    "keep_alive",
    "vram_headroom",
];

pub fn unset_param_key(params: &mut LlamaParams, key: &str) -> Result<()> {
    match key.to_ascii_lowercase().replace('-', "_").as_str() {
        "num_ctx" | "ctx_size" | "ctx" | "c" => params.ctx_size = None,
        "num_batch" | "batch_size" | "b" => params.batch_size = None,
        "ubatch_size" | "ubatch" | "ub" => params.ubatch_size = None,
        "parallel" | "np" => params.parallel = None,
        "cache_ram" | "cram" => params.cache_ram = None,
        "context_shift" => params.context_shift = None,
        "keep" => params.keep = None,
        "num_thread" | "threads" | "t" => params.threads = None,
        "threads_batch" | "tb" => params.threads_batch = None,
        "numa" => params.numa = None,
        "prio" => params.prio = None,
        "poll" => params.poll = None,
        "num_gpu" | "gpu_layers" | "ngl" => params.gpu_layers = None,
        "split_mode" | "sm" => params.split_mode = None,
        "tensor_split" | "ts" => params.tensor_split = None,
        "main_gpu" | "mg" => params.main_gpu = None,
        "device" | "dev" => params.device = None,
        "fit" => params.fit = None,
        "fit_target" | "fitt" => params.fit_target = None,
        "fit_ctx" | "fitc" => params.fit_ctx = None,
        "cpu_moe" | "cmoe" => params.cpu_moe = None,
        "n_cpu_moe" | "ncmoe" => params.n_cpu_moe = None,
        "moe_cache_mib" => params.moe_cache_mib = None,
        "moe_cache_cpu_share" => params.moe_cache_cpu_share = None,
        "override_tensor" | "ot" => params.override_tensor.clear(),
        "no_op_offload" => params.no_op_offload = None,
        "no_kv_offload" => params.no_kv_offload = None,
        "kv_unified" => params.kv_unified = None,
        "flash_attn" | "fa" => params.flash_attn = None,
        "cache_type_k" | "ctk" => params.cache_type_k = None,
        "cache_type_v" | "ctv" => params.cache_type_v = None,
        "swa_full" => params.swa_full = None,
        "rope_scaling" => params.rope_scaling = None,
        "rope_freq_base" => params.rope_freq_base = None,
        "rope_freq_scale" => params.rope_freq_scale = None,
        "yarn_orig_ctx" => params.yarn_orig_ctx = None,
        "yarn_ext_factor" => params.yarn_ext_factor = None,
        "yarn_attn_factor" => params.yarn_attn_factor = None,
        "use_mmap" | "mmap" => params.mmap = None,
        "use_mlock" | "mlock" => params.mlock = None,
        "load_mode" | "lm" => params.load_mode = None,
        "no_repack" => params.no_repack = None,
        "no_host" => params.no_host = None,
        "no_warmup" => params.no_warmup = None,
        "no_mmproj" => params.no_mmproj = None,
        "no_mmproj_offload" => params.no_mmproj_offload = None,
        "jinja" => params.jinja = None,
        "chat_template" => params.chat_template = None,
        "chat_template_file" => params.chat_template_file = None,
        "reasoning" => params.reasoning = None,
        "reasoning_format" => params.reasoning_format = None,
        "reasoning_effort" => params.reasoning_effort = None,
        "reasoning_budget" => params.reasoning_budget = None,
        "reasoning_preserve" => params.reasoning_preserve = None,
        "temperature" | "temp" => params.temp = None,
        "top_p" => params.top_p = None,
        "top_k" => params.top_k = None,
        "min_p" => params.min_p = None,
        "typical_p" => params.typical_p = None,
        "repeat_penalty" => params.repeat_penalty = None,
        "repeat_last_n" => params.repeat_last_n = None,
        "presence_penalty" => params.presence_penalty = None,
        "frequency_penalty" => params.frequency_penalty = None,
        "dry_multiplier" => params.dry_multiplier = None,
        "xtc_probability" => params.xtc_probability = None,
        "seed" => params.seed = None,
        "stop" => params.stop.clear(),
        "model_draft" | "draft" => params.model_draft = None,
        "draft_max" => params.draft_max = None,
        "draft_min" => params.draft_min = None,
        "draft_p_min" => params.draft_p_min = None,
        "gpu_layers_draft" | "ngld" => params.gpu_layers_draft = None,
        "prefetch" => params.prefetch = None,
        "f16_max_kv" => params.f16_max_kv = None,
        "moe_cache_admit" => params.moe_cache_admit = None,
        "triattn_stats" => params.triattn_stats = None,
        "triattn_budget" => params.triattn_budget = None,
        "triattn_window" => params.triattn_window = None,
        "triattn_sink" => params.triattn_sink = None,
        "triattn_divide" => params.triattn_divide = None,
        other => bail!("Unknown parameter '{other}'"),
    }
    Ok(())
}

/// Deterministic fingerprint of model spec + global config (for hot-reloading when params change).
pub fn config_fingerprint(spec: &ModelSpec, cfg: &AppConfig) -> String {
    use sha2::{Digest, Sha256};
    let mut h = Sha256::new();
    if let Ok(s) = toml::to_string(spec) {
        h.update(s.as_bytes());
    }
    h.update(b"\n---CFG---\n");
    if let Ok(c) = toml::to_string(cfg) {
        h.update(c.as_bytes());
    }
    hex::encode(h.finalize())
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelSpec {
    pub name: String,
    pub model_path: PathBuf,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mmproj_path: Option<PathBuf>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub build: Option<String>,
    #[serde(default)]
    pub offload: OffloadMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub vram_headroom_mib: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system_prompt: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keep_alive: Option<String>,
    #[serde(default)]
    pub params: LlamaParams,
    #[serde(default)]
    pub gguf: GgufSummary,
    #[serde(default = "Utc::now")]
    pub imported_at: DateTime<Utc>,
}

/// XDG directories for llamad.
#[allow(dead_code)]
pub struct Paths {
    pub config_dir: PathBuf,
    pub config_file: PathBuf,
    pub models_dir: PathBuf,
    pub state_dir: PathBuf,
    pub logs_dir: PathBuf,
    pub history_file: PathBuf,
}

impl Paths {
    pub fn resolve() -> Result<Self> {
        let home = std::env::var("HOME").context("HOME env var not set")?;
        let home = PathBuf::from(home);
        let config_dir = std::env::var("LLAMAD_CONFIG_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                std::env::var("XDG_CONFIG_HOME")
                    .map(PathBuf::from)
                    .unwrap_or_else(|_| home.join(".config"))
                    .join("llamad")
            });
        let state_dir = std::env::var("LLAMAD_STATE_DIR")
            .map(PathBuf::from)
            .unwrap_or_else(|_| {
                std::env::var("XDG_STATE_HOME")
                    .map(PathBuf::from)
                    .unwrap_or_else(|_| home.join(".local/state"))
                    .join("llamad")
            });
        let models_dir = config_dir.join("models");
        let logs_dir = state_dir.join("logs");
        fs::create_dir_all(&models_dir)?;
        fs::create_dir_all(&logs_dir)?;
        Ok(Self {
            config_file: config_dir.join("config.toml"),
            config_dir,
            models_dir,
            history_file: state_dir.join("history"),
            state_dir,
            logs_dir,
        })
    }
}

pub fn normalize_model_name(name: &str) -> String {
    let trimmed = name.trim();
    if trimmed.contains(':') {
        trimmed.to_string()
    } else {
        format!("{trimmed}:latest")
    }
}

pub fn model_filename(canonical_name: &str) -> String {
    let safe = canonical_name
        .replace('/', "__")
        .replace(':', "--");
    format!("{safe}.toml")
}

pub fn load_or_init_config(paths: &Paths) -> Result<AppConfig> {
    if paths.config_file.exists() {
        let txt = fs::read_to_string(&paths.config_file)
            .with_context(|| format!("Failed to read {}", paths.config_file.display()))?;
        let cfg: AppConfig = toml::from_str(&txt)
            .with_context(|| format!("Failed to parse {}", paths.config_file.display()))?;
        return Ok(cfg);
    }

    let mut cfg = AppConfig::default();
    // Auto-discover common llama.cpp builds on this machine if present
    let home = std::env::var("HOME").unwrap_or_default();
    let candidates = [
        (
            "latest",
            format!("{home}/Tools/llama.cpp-latest/build/bin/llama-server"),
            None,
            "Upstream llama.cpp latest build",
        ),
        (
            "inkling2",
            format!("{home}/Tools/llama.cpp-inkling2/build/bin.prefill/llama-server"),
            Some(format!("{home}/Tools/llama.cpp-inkling2/build/bin.prefill")),
            "Patched Inkling-2 engine (fused kernels + per-split staging + expert prefetch)",
        ),
        (
            "inkling2-stable",
            format!("{home}/Tools/llama.cpp-inkling2/build/bin.stable/llama-server"),
            Some(format!("{home}/Tools/llama.cpp-inkling2/build/bin.stable")),
            "Patched Inkling-2 stable build",
        ),
        (
            "b11707",
            format!("{home}/Tools/llama.cpp-b11707/llama-server"),
            None,
            "llama.cpp b11707 build",
        ),
    ];

    for (tag, bin, lib, note) in candidates {
        let bin_path = PathBuf::from(&bin);
        if bin_path.exists() {
            cfg.builds.insert(
                tag.to_string(),
                BuildConfig {
                    binary: bin_path,
                    lib_dir: lib.map(PathBuf::from),
                    backend_path: None,
                    env: BTreeMap::new(),
                    default_args: Vec::new(),
                    notes: Some(note.to_string()),
                },
            );
        }
    }

    if !cfg.builds.contains_key(&cfg.default_build) {
        if let Some(first) = cfg.builds.keys().next().cloned() {
            cfg.default_build = first;
        }
    }

    save_config(paths, &cfg)?;
    Ok(cfg)
}

pub fn save_config(paths: &Paths, cfg: &AppConfig) -> Result<()> {
    let txt = toml::to_string_pretty(cfg)?;
    fs::write(&paths.config_file, txt)?;
    Ok(())
}

pub fn list_models(paths: &Paths) -> Result<Vec<ModelSpec>> {
    let mut out = Vec::new();
    for entry in fs::read_dir(&paths.models_dir)? {
        let entry = entry?;
        let p = entry.path();
        if p.extension().and_then(|s| s.to_str()) == Some("toml") {
            let txt = fs::read_to_string(&p)?;
            match toml::from_str::<ModelSpec>(&txt) {
                Ok(m) => out.push(m),
                Err(e) => tracing::warn!("Skipping malformed model file {}: {e}", p.display()),
            }
        }
    }
    out.sort_by(|a, b| b.imported_at.cmp(&a.imported_at));
    Ok(out)
}

pub fn load_model(paths: &Paths, name: &str) -> Result<ModelSpec> {
    let canonical = normalize_model_name(name);
    let path = paths.models_dir.join(model_filename(&canonical));
    if path.exists() {
        let txt = fs::read_to_string(&path)?;
        return Ok(toml::from_str(&txt)?);
    }
    // Fallback: match case-insensitively or without tag
    for m in list_models(paths)? {
        if m.name.eq_ignore_ascii_case(&canonical)
            || m.name
                .strip_suffix(":latest")
                .map(|s| s.eq_ignore_ascii_case(name.trim()))
                .unwrap_or(false)
        {
            return Ok(m);
        }
    }
    bail!("Model '{}' not found", name)
}

pub fn save_model(paths: &Paths, spec: &ModelSpec) -> Result<PathBuf> {
    let canonical = normalize_model_name(&spec.name);
    let mut spec = spec.clone();
    spec.name = canonical.clone();
    let path = paths.models_dir.join(model_filename(&canonical));
    let txt = toml::to_string_pretty(&spec)?;
    fs::write(&path, txt)?;
    Ok(path)
}

pub fn delete_model(paths: &Paths, name: &str) -> Result<String> {
    let spec = load_model(paths, name)?;
    let path = paths.models_dir.join(model_filename(&spec.name));
    if path.exists() {
        fs::remove_file(&path)?;
    }
    Ok(spec.name)
}

pub fn resolve_build<'a>(cfg: &'a AppConfig, spec: &ModelSpec) -> Result<(String, &'a BuildConfig)> {
    let tag = spec
        .build
        .as_deref()
        .unwrap_or(&cfg.default_build)
        .to_string();
    let build = cfg.builds.get(&tag).with_context(|| {
        format!(
            "Build tag '{}' for model '{}' is not registered. Available builds: {:?}",
            tag,
            spec.name,
            cfg.builds.keys().collect::<Vec<_>>()
        )
    })?;
    if !build.binary.exists() {
        bail!(
            "llama-server binary for build '{}' does not exist: {}",
            tag,
            build.binary.display()
        );
    }
    Ok((tag, build))
}

/// Parse an Ollama-style Modelfile (with optional llamad extensions: BUILD, OFFLOAD, ARGS, ENV, MMPROJ).
pub fn parse_modelfile(name: &str, content: &str, base_dir: Option<&Path>) -> Result<ModelSpec> {
    let mut from_path: Option<PathBuf> = None;
    let mut mmproj_path: Option<PathBuf> = None;
    let mut build: Option<String> = None;
    let mut offload = OffloadMode::Auto;
    let mut system_prompt: Option<String> = None;
    let mut params = LlamaParams::default();

    for raw_line in content.lines() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.splitn(2, char::is_whitespace);
        let cmd = parts.next().unwrap_or("").to_ascii_uppercase();
        let rest = parts.next().unwrap_or("").trim();
        match cmd.as_str() {
            "FROM" => {
                let p = PathBuf::from(strip_quotes(rest));
                let p = if p.is_relative() {
                    if let Some(bd) = base_dir {
                        bd.join(p)
                    } else {
                        p
                    }
                } else {
                    p
                };
                from_path = Some(p);
            }
            "MMPROJ" => {
                let p = PathBuf::from(strip_quotes(rest));
                mmproj_path = Some(p);
            }
            "BUILD" => {
                build = Some(strip_quotes(rest).to_string());
            }
            "OFFLOAD" => {
                offload = strip_quotes(rest).parse()?;
            }
            "SYSTEM" => {
                system_prompt = Some(strip_quotes(rest).to_string());
            }
            "ARGS" => {
                for tok in shell_split(rest) {
                    params.extra_args.push(tok);
                }
            }
            "ENV" => {
                if let Some((k, v)) = rest.split_once('=') {
                    params
                        .env
                        .insert(k.trim().to_string(), strip_quotes(v.trim()).to_string());
                }
            }
            "PARAMETER" => {
                let mut kv = rest.splitn(2, char::is_whitespace);
                let key = kv.next().unwrap_or("").trim();
                let val = kv.next().unwrap_or("").trim();
                apply_param_kv(&mut params, &mut offload, key, strip_quotes(val))?;
            }
            _ => {}
        }
    }

    let raw_from = from_path.context("Modelfile is missing a FROM <path-to-gguf> directive")?;
    let (resolved_path, gguf) = inspect_gguf(&raw_from)?;

    Ok(ModelSpec {
        name: normalize_model_name(name),
        model_path: resolved_path,
        mmproj_path,
        build,
        offload,
        vram_headroom_mib: None,
        system_prompt,
        keep_alive: None,
        params,
        gguf,
        imported_at: Utc::now(),
    })
}

/// Apply either an Ollama parameter name (num_ctx, num_gpu, temperature...) or a llama.cpp parameter name.
pub fn apply_param_kv(
    params: &mut LlamaParams,
    offload: &mut OffloadMode,
    key: &str,
    val: &str,
) -> Result<()> {
    match key.to_ascii_lowercase().replace('-', "_").as_str() {
        "num_ctx" | "ctx_size" | "ctx" | "c" => params.ctx_size = Some(val.parse()?),
        "num_batch" | "batch_size" | "b" => params.batch_size = Some(val.parse()?),
        "ubatch_size" | "ubatch" | "ub" => params.ubatch_size = Some(val.parse()?),
        "parallel" | "np" => params.parallel = Some(val.parse()?),
        "cache_ram" | "cram" => params.cache_ram = Some(val.parse()?),
        "context_shift" => params.context_shift = Some(parse_bool(val)?),
        "keep" => params.keep = Some(val.parse()?),
        "num_thread" | "threads" | "t" => params.threads = Some(val.parse()?),
        "threads_batch" | "tb" => params.threads_batch = Some(val.parse()?),
        "numa" => params.numa = Some(val.to_string()),
        "prio" => params.prio = Some(val.parse()?),
        "poll" => params.poll = Some(val.parse()?),
        "num_gpu" | "gpu_layers" | "ngl" => {
            let n: i32 = val.parse()?;
            params.gpu_layers = Some(n);
            if n == 0 {
                *offload = OffloadMode::Cpu;
            }
        }
        "split_mode" | "sm" => params.split_mode = Some(val.to_string()),
        "tensor_split" | "ts" => params.tensor_split = Some(val.to_string()),
        "main_gpu" | "mg" => params.main_gpu = Some(val.parse()?),
        "device" | "dev" => params.device = Some(val.to_string()),
        "fit" => params.fit = Some(val.to_string()),
        "fit_target" | "fitt" => params.fit_target = Some(val.to_string()),
        "fit_ctx" | "fitc" => params.fit_ctx = Some(val.parse()?),
        "cpu_moe" | "cmoe" => params.cpu_moe = Some(parse_bool(val)?),
        "n_cpu_moe" | "ncmoe" => params.n_cpu_moe = Some(val.parse()?),
        "moe_cache_mib" => params.moe_cache_mib = Some(val.parse()?),
        "moe_cache_cpu_share" => params.moe_cache_cpu_share = Some(val.parse()?),
        "override_tensor" | "ot" => params.override_tensor.push(val.to_string()),
        "no_op_offload" => params.no_op_offload = Some(parse_bool(val)?),
        "no_kv_offload" => params.no_kv_offload = Some(parse_bool(val)?),
        "kv_unified" => params.kv_unified = Some(parse_bool(val)?),
        "flash_attn" | "fa" => params.flash_attn = Some(val.to_string()),
        "cache_type_k" | "ctk" => params.cache_type_k = Some(val.to_string()),
        "cache_type_v" | "ctv" => params.cache_type_v = Some(val.to_string()),
        "swa_full" => params.swa_full = Some(parse_bool(val)?),
        "rope_scaling" => params.rope_scaling = Some(val.to_string()),
        "rope_freq_base" => params.rope_freq_base = Some(val.parse()?),
        "rope_freq_scale" => params.rope_freq_scale = Some(val.parse()?),
        "yarn_orig_ctx" => params.yarn_orig_ctx = Some(val.parse()?),
        "yarn_ext_factor" => params.yarn_ext_factor = Some(val.parse()?),
        "yarn_attn_factor" => params.yarn_attn_factor = Some(val.parse()?),
        "use_mmap" | "mmap" => params.mmap = Some(parse_bool(val)?),
        "use_mlock" | "mlock" => params.mlock = Some(parse_bool(val)?),
        "load_mode" | "lm" => params.load_mode = Some(val.to_string()),
        "no_repack" => params.no_repack = Some(parse_bool(val)?),
        "no_host" => params.no_host = Some(parse_bool(val)?),
        "no_warmup" => params.no_warmup = Some(parse_bool(val)?),
        "no_mmproj" => params.no_mmproj = Some(parse_bool(val)?),
        "no_mmproj_offload" => params.no_mmproj_offload = Some(parse_bool(val)?),
        "jinja" => params.jinja = Some(parse_bool(val)?),
        "chat_template" => params.chat_template = Some(val.to_string()),
        "chat_template_file" => params.chat_template_file = Some(PathBuf::from(val)),
        "reasoning" => params.reasoning = Some(val.to_string()),
        "reasoning_format" => params.reasoning_format = Some(val.to_string()),
        "reasoning_effort" => params.reasoning_effort = Some(val.to_string()),
        "reasoning_budget" => params.reasoning_budget = Some(val.parse()?),
        "reasoning_preserve" => params.reasoning_preserve = Some(parse_bool(val)?),
        "temperature" | "temp" => params.temp = Some(val.parse()?),
        "top_p" => params.top_p = Some(val.parse()?),
        "top_k" => params.top_k = Some(val.parse()?),
        "min_p" => params.min_p = Some(val.parse()?),
        "typical_p" => params.typical_p = Some(val.parse()?),
        "repeat_penalty" => params.repeat_penalty = Some(val.parse()?),
        "repeat_last_n" => params.repeat_last_n = Some(val.parse()?),
        "presence_penalty" => params.presence_penalty = Some(val.parse()?),
        "frequency_penalty" => params.frequency_penalty = Some(val.parse()?),
        "dry_multiplier" => params.dry_multiplier = Some(val.parse()?),
        "xtc_probability" => params.xtc_probability = Some(val.parse()?),
        "seed" => params.seed = Some(val.parse()?),
        "stop" => params.stop.push(val.to_string()),
        "model_draft" | "draft" => params.model_draft = Some(PathBuf::from(val)),
        "draft_max" => params.draft_max = Some(val.parse()?),
        "draft_min" => params.draft_min = Some(val.parse()?),
        "draft_p_min" => params.draft_p_min = Some(val.parse()?),
        "gpu_layers_draft" | "ngld" => params.gpu_layers_draft = Some(val.parse()?),
        "prefetch" => params.prefetch = Some(val.to_string()),
        "f16_max_kv" => params.f16_max_kv = Some(val.parse()?),
        "moe_cache_admit" => params.moe_cache_admit = Some(val.parse()?),
        "triattn_stats" => params.triattn_stats = Some(PathBuf::from(val)),
        "triattn_budget" => params.triattn_budget = Some(val.parse()?),
        "triattn_window" => params.triattn_window = Some(val.parse()?),
        "triattn_sink" => params.triattn_sink = Some(val.parse()?),
        "triattn_divide" => params.triattn_divide = Some(val.parse()?),
        "offload" => *offload = val.parse()?,
        other => bail!("Unknown parameter '{other}' (use --arg to pass raw llama-server flags)"),
    }
    Ok(())
}

pub fn parse_bool(s: &str) -> Result<bool> {
    match s.trim().to_ascii_lowercase().as_str() {
        "1" | "true" | "yes" | "on" => Ok(true),
        "0" | "false" | "no" | "off" => Ok(false),
        other => bail!("Invalid boolean value: '{other}'"),
    }
}

/// Parse Ollama-style keep_alive duration ("5m", "1h30m", "30s", "0", "-1", or JSON number in seconds).
/// Returns None for infinite (-1 / negative), Some(Duration::ZERO) for immediate unload.
pub fn parse_keep_alive(val: &serde_json::Value) -> Option<Duration> {
    if let Some(n) = val.as_i64() {
        return if n < 0 {
            None
        } else {
            Some(Duration::from_secs(n as u64))
        };
    }
    if let Some(f) = val.as_f64() {
        return if f < 0.0 {
            None
        } else {
            Some(Duration::from_secs_f64(f))
        };
    }
    if let Some(s) = val.as_str() {
        return parse_duration_str(s);
    }
    Some(Duration::from_secs(600))
}

pub fn parse_duration_str(s: &str) -> Option<Duration> {
    let s = s.trim();
    if s.is_empty() {
        return Some(Duration::from_secs(600));
    }
    if let Ok(n) = s.parse::<i64>() {
        return if n < 0 {
            None
        } else {
            Some(Duration::from_secs(n as u64))
        };
    }
    if s.starts_with('-') {
        return None;
    }
    let mut total_ms: u64 = 0;
    let mut num = String::new();
    let mut chars = s.chars().peekable();
    while let Some(c) = chars.next() {
        if c.is_ascii_digit() || c == '.' {
            num.push(c);
        } else {
            let mut unit = String::new();
            unit.push(c);
            while let Some(&nc) = chars.peek() {
                if nc.is_ascii_alphabetic() {
                    unit.push(chars.next().unwrap());
                } else {
                    break;
                }
            }
            let v: f64 = num.parse().unwrap_or(0.0);
            num.clear();
            let mult = match unit.as_str() {
                "ms" => 1.0,
                "s" => 1000.0,
                "m" => 60_000.0,
                "h" => 3_600_000.0,
                "d" => 86_400_000.0,
                _ => 1000.0,
            };
            total_ms = total_ms.saturating_add((v * mult) as u64);
        }
    }
    if !num.is_empty() {
        if let Ok(v) = num.parse::<f64>() {
            total_ms = total_ms.saturating_add((v * 1000.0) as u64);
        }
    }
    Some(Duration::from_millis(total_ms))
}

fn strip_quotes(s: &str) -> &str {
    let s = s.trim();
    if (s.starts_with('"') && s.ends_with('"') && s.len() >= 2)
        || (s.starts_with('\'') && s.ends_with('\'') && s.len() >= 2)
    {
        &s[1..s.len() - 1]
    } else {
        s
    }
}

pub fn shell_split(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quote: Option<char> = None;
    let mut escape = false;
    for c in s.chars() {
        if escape {
            cur.push(c);
            escape = false;
            continue;
        }
        if c == '\\' && quote != Some('\'') {
            escape = true;
            continue;
        }
        if let Some(q) = quote {
            if c == q {
                quote = None;
            } else {
                cur.push(c);
            }
        } else if c == '\'' || c == '"' {
            quote = Some(c);
        } else if c.is_whitespace() {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
        } else {
            cur.push(c);
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

pub fn daemon_base_url(host_override: Option<&str>, cfg: &AppConfig) -> String {
    let raw = host_override
        .map(|s| s.to_string())
        .or_else(|| std::env::var("LLAMAD_HOST").ok())
        .or_else(|| std::env::var("OLLAMA_HOST").ok())
        .unwrap_or_else(|| cfg.host.clone());
    let s = raw.trim().trim_end_matches('/');
    let with_scheme = if s.starts_with("http://") || s.starts_with("https://") {
        s.to_string()
    } else {
        format!("http://{s}")
    };
    with_scheme
        .replace("://0.0.0.0", "://127.0.0.1")
        .replace("://[::]", "://127.0.0.1")
}
