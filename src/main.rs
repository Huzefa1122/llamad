mod chat;
mod completions;
mod config;
mod connect;
mod gguf;
mod gpu;
mod offload;
mod ollama_import;
mod server;
mod supervisor;
mod translate;

use anyhow::{Context, Result, bail};
use chrono::{DateTime, Utc};
use clap::{Args, Parser, Subcommand};
use config::{
    BuildConfig, LlamaParams, ModelSpec, OffloadMode, Paths, apply_param_kv, daemon_base_url,
    delete_model, list_models, load_model, load_or_init_config, model_filename,
    normalize_model_name, parse_modelfile, resolve_build, save_config, save_model, unset_param_key,
};
use gguf::{format_bytes, inspect_gguf};
use gpu::query_gpus;
use offload::build_launch_plan;
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::process::Command as StdCommand;
use supervisor::Supervisor;

#[derive(Parser)]
#[command(
    name = "llamad",
    version,
    about = "Userland llama.cpp engine with Ollama + OpenAI APIs, build tagging, auto-offload, and terminal chat"
)]
struct Cli {
    /// Override daemon URL/host (defaults to LLAMAD_HOST / OLLAMA_HOST / config host)
    #[arg(long, global = true)]
    host: Option<String>,

    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Run the userland daemon (Ollama /api/* + OpenAI /v1/* compatible)
    Serve {
        /// Bind address (e.g. 0.0.0.0:11434 or 127.0.0.1:11435)
        #[arg(long)]
        bind: Option<String>,
    },

    /// Interactive terminal chat (or single-shot prompt) like `ollama run`
    Run {
        /// Model name (e.g. inkling-2-mini)
        model: String,
        /// Optional one-shot prompt
        prompt: Vec<String>,
        /// Show timing / tok/s statistics
        #[arg(long, short = 'v')]
        verbose: bool,
        /// Disable thinking/reasoning
        #[arg(long)]
        nothink: bool,
        /// Force thinking/reasoning on
        #[arg(long)]
        think: bool,
        /// Hide thinking text while streaming
        #[arg(long)]
        hide_thinking: bool,
        /// Keep-alive duration (e.g. 10m, 1h, 0, -1)
        #[arg(long)]
        keep_alive: Option<String>,
        /// Override context size for this session
        #[arg(long)]
        ctx: Option<u64>,
        /// Optional system prompt
        #[arg(long)]
        system: Option<String>,
    },

    /// Import a GGUF file (or split GGUF directory) directly by reference with full llama.cpp params
    Import {
        /// Model name/tag (e.g. inkling-2-mini or inkling-2-mini:256k)
        name: String,
        /// Path to .gguf file or directory containing split .gguf shards
        path: PathBuf,
        #[command(flatten)]
        opts: ModelParamArgs,
    },

    /// Bulk-import models directly from an Ollama models directory (zero-copy via blobs + manifests)
    #[command(name = "import-ollama")]
    ImportOllama {
        /// Path to Ollama models dir (auto-detects $OLLAMA_MODELS, ~/Drives/A/OllamaData, ~/.ollama/models)
        dir: Option<PathBuf>,
        /// Overwrite models already imported in llamad
        #[arg(long)]
        overwrite: bool,
        /// Only import models whose name contains this substring
        #[arg(long)]
        filter: Option<String>,
    },

    /// Manage the userland systemd service (status, start, stop, restart, enable, disable, logs)
    Service {
        /// Action: status (default), start, stop, restart, enable, disable, logs
        #[arg(default_value = "status")]
        action: String,
    },

    /// Build a fast local sidecar copy of a qwen4 model's PLE n-gram table (for slow/FUSE model mounts)
    #[command(name = "ple-cache")]
    PleCache {
        /// Model name/tag
        model: String,
        /// Rebuild the sidecar even if it already exists
        #[arg(long)]
        force: bool,
    },

    /// Create/import a model from an Ollama-style Modelfile (supports BUILD, OFFLOAD, ARGS, ENV too)
    Create {
        /// Model name/tag
        name: String,
        /// Path to Modelfile
        #[arg(short = 'f', long = "file")]
        file: PathBuf,
        /// Override build tag
        #[arg(long)]
        build: Option<String>,
        /// Override offload mode
        #[arg(long)]
        offload: Option<String>,
    },

    /// Modify build tag, offload mode, or llama.cpp parameters of an imported model (hot-reloads automatically)
    /// Examples:
    ///   llamad set inkling-2-mini num_ctx 262144
    ///   llamad set inkling-2-mini num_ctx=131072 num_thread=6
    ///   llamad set qwen4-35b --build latest --offload auto
    Set {
        /// Existing model name
        model: String,
        /// Quick positional parameter updates: `num_ctx 65536` or `num_ctx=65536`
        kv: Vec<String>,
        /// Clear existing raw extra_args before applying new ones
        #[arg(long)]
        clear_args: bool,
        /// Clear existing override_tensor (-ot) rules before applying new ones
        #[arg(long)]
        clear_ot: bool,
        #[command(flatten)]
        opts: ModelParamArgs,
    },

    /// Remove per-model parameter override(s) so the model inherits global defaults / auto
    Unset {
        /// Existing model name
        model: String,
        /// Parameter name(s) to clear (e.g. num_ctx num_batch temp)
        keys: Vec<String>,
    },

    /// View or update global default parameters (num_ctx, num_thread, num_batch, num_gpu, offload, ...)
    /// Examples:
    ///   llamad default                     # show global defaults
    ///   llamad default num_ctx 65536       # set global default num_ctx
    ///   llamad default set num_thread 6    # set global default num_thread
    ///   llamad default unset num_ctx       # remove global default
    Default {
        /// Optional action & key/value pairs
        args: Vec<String>,
    },

    /// List imported models
    #[command(alias = "ls")]
    List,

    /// Show currently loaded models with honest GPU VRAM / CPU RAM usage
    Ps,

    /// Show detailed info for a model (add --plan to preview exact auto-offload llama-server command)
    Show {
        model: String,
        /// Preview the exact llama-server command line & env that auto-offload will launch right now
        #[arg(long)]
        plan: bool,
        /// Preview with a specific context override
        #[arg(long)]
        ctx: Option<u64>,
    },

    /// Unload a running model (or all models if no name given)
    Stop {
        model: Option<String>,
    },

    /// Remove a model from the registry (never deletes the GGUF file on disk)
    Rm {
        model: String,
    },

    /// Copy/alias a model spec under a new name (zero extra disk space)
    Cp {
        source: String,
        destination: String,
    },

    /// Manage tagged llama.cpp builds
    Build {
        #[command(subcommand)]
        action: BuildAction,
    },

    /// Show llama-server logs for a model
    Logs {
        model: String,
        /// Number of lines to show
        #[arg(short = 'n', long, default_value_t = 60)]
        lines: usize,
        /// Follow log output (tail -f)
        #[arg(short = 'f', long)]
        follow: bool,
    },

    /// Show daemon status, GPU VRAM, registered builds, and running models
    Status,

    /// Auto-connect and sync imported models into agentic CLIs (opencode, pi, codex, claude, ...)
    #[command(alias = "sync")]
    Connect {
        /// Target CLI: all (default), opencode, pi, codex, claude, aider, goose, crush, continue
        #[arg(default_value = "all")]
        target: String,
        /// Optional default model to select in client config
        #[arg(long)]
        model: Option<String>,
        /// Also set llamad as the default provider/model in that CLI's config
        #[arg(long)]
        set_default: bool,
    },

    /// Launch ANY agentic CLI pre-wired to llamad + a model (claude, codex, opencode, pi, aider, goose, ...)
    Launch {
        /// Agentic CLI command to launch (e.g. claude, codex, opencode, pi, aider, goose)
        cli: String,
        /// Model to use (Tab-autocompleted)
        model: String,
        /// Extra arguments forwarded to the CLI after `--`
        #[arg(last = true)]
        args: Vec<String>,
    },

    /// Print shell export lines so any CLI or SDK connects to llamad (`eval "$(llamad env <model>)"`)
    Env {
        /// Optional default model name
        model: Option<String>,
    },

    /// Generate or install shell Tab completions (zsh, bash, fish, install)
    Completions {
        /// Target: install (auto-detects shell), zsh, bash, or fish
        #[arg(default_value = "install")]
        target: String,
    },

    /// Internal fast dynamic completion helper
    #[command(name = "_complete", hide = true)]
    Complete {
        kind: String,
        #[arg(long)]
        desc: bool,
    },
}

#[derive(Args, Default)]
struct ModelParamArgs {
    /// Tagged llama.cpp build to use (e.g. inkling2, latest)
    #[arg(long)]
    build: Option<String>,
    /// Offload strategy: auto, inkling-cache, moe-cache, fit, gpu, cpu, manual
    #[arg(long)]
    offload: Option<String>,
    /// VRAM headroom target in MiB (default 500)
    #[arg(long)]
    vram_headroom: Option<u64>,
    /// Multimodal projector (.gguf) path
    #[arg(long)]
    mmproj: Option<PathBuf>,
    /// Default system prompt
    #[arg(long)]
    system: Option<String>,
    /// Idle keep-alive (e.g. 10m, 20m, 1h, -1)
    #[arg(long)]
    keep_alive: Option<String>,

    // Common llama.cpp flags
    #[arg(long, alias = "ctx-size")]
    ctx: Option<u64>,
    #[arg(long, alias = "batch-size")]
    batch: Option<u32>,
    #[arg(long, alias = "ubatch-size")]
    ubatch: Option<u32>,
    #[arg(long)]
    parallel: Option<u32>,
    #[arg(long)]
    threads: Option<u32>,
    #[arg(long)]
    threads_batch: Option<u32>,
    #[arg(long, alias = "ngl")]
    gpu_layers: Option<i32>,
    #[arg(long, alias = "fa")]
    flash_attn: Option<String>,
    #[arg(long, alias = "cache-type-k")]
    ctk: Option<String>,
    #[arg(long, alias = "cache-type-v")]
    ctv: Option<String>,
    #[arg(long)]
    cache_ram: Option<i64>,
    #[arg(long)]
    cpu_moe: Option<bool>,
    #[arg(long)]
    n_cpu_moe: Option<u32>,
    #[arg(long)]
    moe_cache_mib: Option<u64>,
    #[arg(long)]
    moe_cache_cpu_share: Option<f32>,
    #[arg(long = "ot", alias = "override-tensor")]
    override_tensor: Vec<String>,
    #[arg(long)]
    fit: Option<String>,
    #[arg(long)]
    fit_target: Option<String>,
    #[arg(long)]
    load_mode: Option<String>,
    #[arg(long)]
    reasoning: Option<String>,
    #[arg(long)]
    reasoning_budget: Option<i32>,
    #[arg(long)]
    temp: Option<f32>,
    #[arg(long)]
    top_p: Option<f32>,
    #[arg(long)]
    top_k: Option<i32>,
    #[arg(long)]
    min_p: Option<f32>,
    #[arg(long)]
    repeat_penalty: Option<f32>,
    /// Inkling expert prefetch mode: 0, 1, or auto
    #[arg(long)]
    prefetch: Option<String>,
    /// Inkling GGML_CUDA_FA_F16_MAX_KV limit
    #[arg(long)]
    f16_max_kv: Option<u64>,
    /// Inkling LLAMA_MOE_CACHE_ADMIT threshold
    #[arg(long)]
    moe_cache_admit: Option<f32>,

    /// Set any llama.cpp parameter via KEY=VALUE (repeatable)
    #[arg(short = 'p', long = "param")]
    params: Vec<String>,
    /// Pass any raw flag/value verbatim to llama-server (repeatable)
    #[arg(long = "arg", allow_hyphen_values = true)]
    extra_args: Vec<String>,
    /// Set environment variable KEY=VALUE for llama-server (repeatable)
    #[arg(short = 'e', long = "env")]
    envs: Vec<String>,
    /// Trailing raw llama-server arguments after `--`
    #[arg(last = true)]
    trailing_args: Vec<String>,
}

#[derive(Subcommand)]
enum BuildAction {
    /// List registered llama.cpp builds
    #[command(alias = "list")]
    Ls,
    /// Register or update a tagged llama.cpp build
    Add {
        /// Short tag name (e.g. inkling2, latest, vulkan)
        tag: String,
        /// Path to llama-server binary
        binary: PathBuf,
        /// Directory for LD_LIBRARY_PATH (auto-detected if libllama.so sits next to binary)
        #[arg(long)]
        lib_dir: Option<PathBuf>,
        /// Optional GGML_BACKEND_PATH
        #[arg(long)]
        backend_path: Option<PathBuf>,
        /// Default env vars KEY=VALUE for this build
        #[arg(short = 'e', long = "env")]
        envs: Vec<String>,
        /// Default extra flags for this build
        #[arg(long = "arg", allow_hyphen_values = true)]
        args: Vec<String>,
        /// Optional human notes
        #[arg(long)]
        notes: Option<String>,
        /// Make this the default build
        #[arg(long)]
        set_default: bool,
    },
    /// Set the default llama.cpp build tag
    Default { tag: String },
    /// Remove a build tag from config
    Rm { tag: String },
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| tracing_subscriber::EnvFilter::new("llamad=info")),
        )
        .with_target(false)
        .init();

    let cli = Cli::parse();
    let paths = Paths::resolve()?;
    let cfg = load_or_init_config(&paths)?;

    match cli.command {
        Commands::Serve { bind } => {
            let addr = bind
                .or(cli.host)
                .or_else(|| std::env::var("LLAMAD_HOST").ok())
                .or_else(|| std::env::var("OLLAMA_HOST").ok())
                .unwrap_or_else(|| cfg.host.clone());
            let clean = addr
                .trim_start_matches("http://")
                .trim_start_matches("https://")
                .trim_end_matches('/');
            let sup = Supervisor::new(paths)?;
            server::run_server(sup, clean).await?;
        }

        Commands::Run {
            model,
            prompt,
            verbose,
            nothink,
            think,
            hide_thinking,
            keep_alive,
            ctx,
            system,
        } => {
            let base_url = daemon_base_url(cli.host.as_deref(), &cfg);
            let initial_prompt = if prompt.is_empty() {
                None
            } else {
                Some(prompt.join(" "))
            };
            let think_opt = if nothink {
                Some(false)
            } else if think {
                Some(true)
            } else {
                None
            };
            chat::run_chat(
                &paths,
                chat::ChatOptions {
                    base_url,
                    model,
                    initial_prompt,
                    verbose,
                    think: think_opt,
                    hide_thinking,
                    keep_alive,
                    ctx_override: ctx,
                    system_prompt: system,
                },
            )
            .await?;
        }

        Commands::Import { name, path, opts } => {
            let (resolved_path, gguf) = inspect_gguf(&path)?;
            let mut spec = ModelSpec {
                name: normalize_model_name(&name),
                model_path: resolved_path,
                mmproj_path: None,
                build: None,
                offload: OffloadMode::Auto,
                vram_headroom_mib: None,
                system_prompt: None,
                keep_alive: None,
                params: LlamaParams::default(),
                gguf,
                imported_at: Utc::now(),
            };
            // Auto-tag `inkling2` build if importing an inkling2_loop model and `inkling2` build is registered!
            if opts.build.is_none()
                && (spec.gguf.architecture == "inkling2_loop" || spec.gguf.architecture == "inkling2")
                && cfg.builds.contains_key("inkling2")
            {
                spec.build = Some("inkling2".to_string());
            }
            apply_cli_opts(&mut spec, opts, false, false)?;
            if let Some(tag) = &spec.build {
                if !cfg.builds.contains_key(tag) {
                    bail!(
                        "Build tag '{tag}' is not registered. Register it with `llamad build add {tag} <path>`."
                    );
                }
            }
            let saved = save_model(&paths, &spec)?;
            let build_tag = spec.build.as_deref().unwrap_or(&cfg.default_build);
            println!(
                "Imported {} ({}, {}, {}, {})",
                spec.name,
                spec.gguf.architecture,
                spec.gguf.parameter_size,
                spec.gguf.quantization,
                format_bytes(spec.gguf.total_size_bytes)
            );
            println!("  gguf:    {}", spec.model_path.display());
            println!("  build:   {build_tag}");
            println!("  offload: {}", spec.offload);
            println!("  config:  {}", saved.display());
        }

        Commands::ImportOllama {
            dir,
            overwrite,
            filter,
        } => {
            let target_dir = if let Some(d) = dir {
                d
            } else {
                ollama_import::default_ollama_dirs()
                    .into_iter()
                    .find(|d| d.join("blobs").is_dir())
                    .context("Could not auto-detect an Ollama models directory. Pass the path explicitly: `llamad import-ollama /path/to/OllamaData`")?
            };
            println!("Importing Ollama models from {} ...", target_dir.display());
            let report = ollama_import::import_from_ollama_dir(
                &paths,
                &cfg,
                &target_dir,
                overwrite,
                filter.as_deref(),
            )?;
            println!(
                "\nDone: {} imported, {} skipped (already present), {} failed.",
                report.imported,
                report.skipped_existing,
                report.failed.len()
            );
            if !report.failed.is_empty() {
                println!("Failed models:");
                for (name, err) in &report.failed {
                    println!("  - {name}: {err}");
                }
            }
        }

        Commands::Service { action } => {
            let mut cmd = match action.to_ascii_lowercase().as_str() {
                "status" => {
                    let mut c = StdCommand::new("systemctl");
                    c.args(["--user", "status", "llamad.service", "--no-pager"]);
                    c
                }
                "start" => {
                    let mut c = StdCommand::new("systemctl");
                    c.args(["--user", "start", "llamad.service"]);
                    c
                }
                "stop" => {
                    let mut c = StdCommand::new("systemctl");
                    c.args(["--user", "stop", "llamad.service"]);
                    c
                }
                "restart" => {
                    let mut c = StdCommand::new("systemctl");
                    c.args(["--user", "restart", "llamad.service"]);
                    c
                }
                "enable" => {
                    let mut c = StdCommand::new("systemctl");
                    c.args(["--user", "enable", "--now", "llamad.service"]);
                    c
                }
                "disable" => {
                    let mut c = StdCommand::new("systemctl");
                    c.args(["--user", "disable", "--now", "llamad.service"]);
                    c
                }
                "logs" => {
                    let mut c = StdCommand::new("journalctl");
                    c.args(["--user", "-u", "llamad.service", "-n", "60", "-f"]);
                    c
                }
                other => bail!(
                    "Unknown service action '{other}'. Expected: status, start, stop, restart, enable, disable, logs"
                ),
            };
            let status = cmd.status()?;
            if !status.success() && action != "status" {
                bail!("service {action} exited with {status}");
            }
        }

        Commands::Create {
            name,
            file,
            build,
            offload,
        } => {
            let content = fs::read_to_string(&file)
                .with_context(|| format!("Failed to read {}", file.display()))?;
            let mut spec = parse_modelfile(&name, &content, file.parent())?;
            if let Some(b) = build {
                spec.build = Some(b);
            } else if spec.build.is_none()
                && (spec.gguf.architecture == "inkling2_loop" || spec.gguf.architecture == "inkling2")
                && cfg.builds.contains_key("inkling2")
            {
                spec.build = Some("inkling2".to_string());
                spec.offload = OffloadMode::Auto;
            }
            if let Some(o) = offload {
                spec.offload = o.parse()?;
            }
            let saved = save_model(&paths, &spec)?;
            println!(
                "Created {} ({}, {}, {}) -> {}",
                spec.name,
                spec.gguf.architecture,
                spec.gguf.parameter_size,
                spec.gguf.quantization,
                saved.display()
            );
        }

        Commands::Set {
            model,
            kv,
            clear_args,
            clear_ot,
            opts,
        } => {
            let mut spec = load_model(&paths, &model)?;
            apply_positional_kvs(&mut spec.params, &mut spec.offload, &mut spec.keep_alive, &mut spec.vram_headroom_mib, &mut spec.build, &kv)?;
            apply_cli_opts(&mut spec, opts, clear_args, clear_ot)?;
            if let Some(tag) = &spec.build {
                if !cfg.builds.contains_key(tag) {
                    bail!("Build tag '{tag}' is not registered.");
                }
            }
            let saved = save_model(&paths, &spec)?;
            println!(
                "Updated {} -> {} (daemon auto-reloads on next request)",
                spec.name,
                saved.display()
            );
        }

        Commands::Unset { model, keys } => {
            if keys.is_empty() {
                bail!("Specify one or more parameter keys to unset, e.g. `llamad unset {model} num_ctx`");
            }
            let mut spec = load_model(&paths, &model)?;
            for k in &keys {
                match k.to_ascii_lowercase().replace('-', "_").as_str() {
                    "build" => spec.build = None,
                    "offload" => spec.offload = OffloadMode::Auto,
                    "keep_alive" => spec.keep_alive = None,
                    "vram_headroom" | "vram_headroom_mib" => spec.vram_headroom_mib = None,
                    "system" | "system_prompt" => spec.system_prompt = None,
                    "mmproj" => spec.mmproj_path = None,
                    _ => unset_param_key(&mut spec.params, k)?,
                }
            }
            save_model(&paths, &spec)?;
            println!(
                "Unset {} on {} (now inherits global defaults / auto)",
                keys.join(", "),
                spec.name
            );
        }

        Commands::Default { args } => {
            let mut cfg = cfg;
            if args.is_empty() || args[0] == "list" || args[0] == "ls" || args[0] == "show" {
                println!("Global defaults ({}):", paths.config_file.display());
                println!("  default_build:            {}", cfg.default_build);
                println!("  default_keep_alive:       {}", cfg.default_keep_alive);
                println!("  default_vram_headroom_mib: {}", cfg.default_vram_headroom_mib);
                if let Some(o) = cfg.default_offload {
                    println!("  default_offload:          {o}");
                }
                let toml_defaults = toml::to_string_pretty(&cfg.defaults)?;
                if toml_defaults.trim().is_empty() {
                    println!("  [defaults]:               (none — auto per model)");
                } else {
                    println!("\n[defaults]");
                    print!("{toml_defaults}");
                }
            } else if args[0] == "unset" || args[0] == "rm" || args[0] == "clear" {
                if args.len() < 2 {
                    bail!("Usage: llamad default unset <param>...");
                }
                for k in &args[1..] {
                    match k.to_ascii_lowercase().replace('-', "_").as_str() {
                        "offload" | "default_offload" => cfg.default_offload = None,
                        _ => unset_param_key(&mut cfg.defaults, k)?,
                    }
                }
                save_config(&paths, &cfg)?;
                println!("Unset global default(s): {}", args[1..].join(", "));
            } else {
                let slice = if args[0] == "set" {
                    &args[1..]
                } else {
                    &args[..]
                };
                if slice.is_empty() {
                    bail!("Usage: llamad default [set] <param> <value>  (e.g. llamad default num_ctx 65536)");
                }
                let mut dummy_offload = cfg.default_offload.unwrap_or(OffloadMode::Auto);
                let mut ka: Option<String> = None;
                let mut hr: Option<u64> = None;
                let mut bld: Option<String> = None;
                let offload_before = dummy_offload;
                apply_positional_kvs(&mut cfg.defaults, &mut dummy_offload, &mut ka, &mut hr, &mut bld, slice)?;
                if dummy_offload != offload_before || slice.iter().any(|s| s.starts_with("offload")) {
                    cfg.default_offload = Some(dummy_offload);
                }
                if let Some(k) = ka {
                    cfg.default_keep_alive = k;
                }
                if let Some(h) = hr {
                    cfg.default_vram_headroom_mib = h;
                }
                if let Some(b) = bld {
                    if !cfg.builds.contains_key(&b) {
                        bail!("Build tag '{b}' is not registered.");
                    }
                    cfg.default_build = b;
                }
                save_config(&paths, &cfg)?;
                println!("Updated global defaults -> {} (applies automatically on next load)", paths.config_file.display());
            }
        }

        Commands::List => {
            let models = list_models(&paths)?;
            if models.is_empty() {
                println!("No models imported yet. Use `llamad import <name> <path/to/model.gguf>`");
                return Ok(());
            }
            println!(
                "{:<28} {:<12} {:<14} {:<10} {:<14} {:<8} {}",
                "NAME", "BUILD", "OFFLOAD", "SIZE", "QUANT", "PARAMS", "ARCH"
            );
            for m in models {
                let b = m.build.as_deref().unwrap_or(&cfg.default_build);
                println!(
                    "{:<28} {:<12} {:<14} {:<10} {:<14} {:<8} {}",
                    m.name,
                    b,
                    m.offload.to_string(),
                    format_bytes(m.gguf.total_size_bytes),
                    m.gguf.quantization,
                    m.gguf.parameter_size,
                    m.gguf.architecture
                );
            }
        }

        Commands::Ps => {
            let base_url = daemon_base_url(cli.host.as_deref(), &cfg);
            let client = reqwest::Client::new();
            let resp = client
                .get(format!("{base_url}/api/ps"))
                .send()
                .await
                .with_context(|| format!("Cannot reach llamad at {base_url}"))?;
            let body: Value = resp.json().await?;
            let models = body["models"].as_array().cloned().unwrap_or_default();
            println!(
                "{:<26} {:<10} {:<10} {:<10} {:<16} {:<8} {:<7} {}",
                "NAME", "BUILD", "VRAM", "TOTAL", "PROCESSOR", "CONTEXT", "PID", "UNTIL"
            );
            for m in models {
                let name = m["name"].as_str().unwrap_or("-");
                let build = m["llamad"]["build"].as_str().unwrap_or("-");
                let vram = format_bytes(m["size_vram"].as_u64().unwrap_or(0));
                let total = format_bytes(m["size"].as_u64().unwrap_or(0));
                let gpu_pct = m["llamad"]["gpu_percent"].as_u64().unwrap_or(0);
                let proc_str = if gpu_pct == 0 {
                    "100% CPU".to_string()
                } else if gpu_pct >= 99 {
                    "100% GPU".to_string()
                } else {
                    format!("{}%/{}% CPU/GPU", 100 - gpu_pct, gpu_pct)
                };
                let ctx = m["context_length"].as_u64().unwrap_or(0);
                let pid = m["llamad"]["pid"].as_u64().unwrap_or(0);
                let until = m["expires_at"]
                    .as_str()
                    .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
                    .map(|dt| format_until(dt.with_timezone(&Utc)))
                    .unwrap_or_else(|| "-".into());
                println!(
                    "{:<26} {:<10} {:<10} {:<10} {:<16} {:<8} {:<7} {}",
                    name, build, vram, total, proc_str, ctx, pid, until
                );
            }
        }

        Commands::PleCache { model, force } => {
            use std::io::{Read, Seek, SeekFrom, Write};
            let spec = load_model(&paths, &model)?;
            let dest = offload::qwen4_ple_cache_path(&spec)
                .context("Cannot determine cache directory (HOME not set)")?;
            if dest.exists() && !force {
                println!("PLE sidecar already exists: {}", dest.display());
                return Ok(());
            }
            let (_primary, shards, _total) = gguf::resolve_gguf_path(&spec.model_path)?;
            let (shard, offset, n_bytes) =
                gguf::find_tensor(&shards, "per_layer_token_embd.weight")?
                    .context("Model has no per_layer_token_embd.weight tensor (not a qwen4exp model?)")?;
            if let Some(parent) = dest.parent() {
                fs::create_dir_all(parent)?;
            }
            let tmp = dest.with_extension("bin.tmp");
            println!(
                "Copying {:.2} MiB from {} (offset {}) to {}",
                n_bytes as f64 / 1048576.0,
                shard.display(),
                offset,
                dest.display()
            );
            let mut src = fs::File::open(&shard)?;
            src.seek(SeekFrom::Start(offset))?;
            let mut dst = fs::File::create(&tmp)?;
            let mut left = n_bytes;
            let mut buf = vec![0u8; 16 * 1024 * 1024];
            let t0 = std::time::Instant::now();
            while left > 0 {
                let want = buf.len().min(left as usize);
                src.read_exact(&mut buf[..want])?;
                dst.write_all(&buf[..want])?;
                left -= want as u64;
            }
            drop(dst);
            fs::rename(&tmp, &dest)?;
            println!(
                "PLE sidecar ready in {:.1}s: {}",
                t0.elapsed().as_secs_f64(),
                dest.display()
            );
        }

        Commands::Show { model, plan, ctx } => {
            let spec = load_model(&paths, &model)?;
            let (tag, build) = resolve_build(&cfg, &spec)?;
            println!("Model:         {}", spec.name);
            println!("GGUF:          {}", spec.model_path.display());
            if let Some(mm) = &spec.mmproj_path {
                println!("mmproj:        {}", mm.display());
            }
            println!("Architecture:  {}", spec.gguf.architecture);
            println!(
                "Parameters:    {} ({}, {})",
                spec.gguf.parameter_size,
                spec.gguf.quantization,
                format_bytes(spec.gguf.total_size_bytes)
            );
            if let Some(ec) = spec.gguf.expert_count {
                println!(
                    "MoE:           {} experts x {} active",
                    ec,
                    spec.gguf.expert_used_count.unwrap_or(0)
                );
            }
            if let Some(lc) = spec.gguf.loop_count {
                println!(
                    "Loop core:     layers {}..{} x {} passes",
                    spec.gguf.loop_start.unwrap_or(0),
                    spec.gguf.loop_end.unwrap_or(0),
                    lc
                );
            }
            println!(
                "Context train: {:?}",
                spec.gguf.context_length.unwrap_or(0)
            );
            println!("Build tag:     {} ({})", tag, build.binary.display());
            println!("Offload mode:  {}", spec.offload);
            println!(
                "Config file:   {}",
                paths.models_dir.join(model_filename(&spec.name)).display()
            );

            if plan {
                let p = build_launch_plan(&cfg, &spec, &tag, build, 18080, ctx)?;
                println!("\nLaunch plan (live VRAM auto-offload):");
                println!("  Strategy: {}", p.offload_summary);
                println!("  Context:  {}", p.effective_ctx);
                if !p.env.is_empty() {
                    println!("  Env:");
                    for (k, v) in &p.env {
                        println!("    {k}={v}");
                    }
                }
                println!("  Command:\n    {} {}", p.binary.display(), p.args.join(" "));
            }
        }

        Commands::Stop { model } => {
            let base_url = daemon_base_url(cli.host.as_deref(), &cfg);
            let client = reqwest::Client::new();
            let body = if let Some(m) = &model {
                json!({ "model": m })
            } else {
                json!({})
            };
            let resp = client
                .post(format!("{base_url}/llamad/stop"))
                .json(&body)
                .send()
                .await
                .with_context(|| format!("Cannot reach llamad at {base_url}"))?;
            let v: Value = resp.json().await.unwrap_or(json!({}));
            if let Some(m) = model {
                println!("Stopped {m}: {v}");
            } else {
                println!("Stopped all running models.");
            }
        }

        Commands::Rm { model } => {
            // Best-effort unload if daemon is running
            let base_url = daemon_base_url(cli.host.as_deref(), &cfg);
            let _ = reqwest::Client::new()
                .post(format!("{base_url}/llamad/stop"))
                .json(&json!({ "model": model }))
                .send()
                .await;
            let removed = delete_model(&paths, &model)?;
            println!("Removed '{removed}' from registry (GGUF file on disk untouched).");
        }

        Commands::Cp {
            source,
            destination,
        } => {
            let mut spec = load_model(&paths, &source)?;
            spec.name = normalize_model_name(&destination);
            spec.imported_at = Utc::now();
            save_model(&paths, &spec)?;
            println!("Copied '{}' -> '{}'", source, spec.name);
        }

        Commands::Build { action } => {
            let mut cfg = cfg;
            match action {
                BuildAction::Ls => {
                    if cfg.builds.is_empty() {
                        println!("No builds registered. Use `llamad build add <tag> <path/to/llama-server>`.");
                    } else {
                        println!(
                            "{:<18} {:<8} {:<10} {}",
                            "TAG", "DEFAULT", "STATUS", "BINARY"
                        );
                        for (tag, b) in &cfg.builds {
                            let def = if tag == &cfg.default_build { "*" } else { "" };
                            let st = if b.binary.exists() { "ok" } else { "MISSING" };
                            println!(
                                "{:<18} {:<8} {:<10} {}",
                                tag,
                                def,
                                st,
                                b.binary.display()
                            );
                            if let Some(n) = &b.notes {
                                println!("  {n}");
                            }
                        }
                    }
                }
                BuildAction::Add {
                    tag,
                    binary,
                    lib_dir,
                    backend_path,
                    envs,
                    args,
                    notes,
                    set_default,
                } => {
                    let bin = fs::canonicalize(&binary)
                        .with_context(|| format!("Binary not found: {}", binary.display()))?;
                    let mut env_map = BTreeMap::new();
                    for e in envs {
                        let (k, v) = e
                            .split_once('=')
                            .with_context(|| format!("Invalid --env '{e}', expected KEY=VALUE"))?;
                        env_map.insert(k.to_string(), v.to_string());
                    }
                    cfg.builds.insert(
                        tag.clone(),
                        BuildConfig {
                            binary: bin.clone(),
                            lib_dir,
                            backend_path,
                            env: env_map,
                            default_args: args,
                            notes,
                        },
                    );
                    if set_default || cfg.builds.len() == 1 {
                        cfg.default_build = tag.clone();
                    }
                    save_config(&paths, &cfg)?;
                    println!("Registered build '{tag}' -> {}", bin.display());
                }
                BuildAction::Default { tag } => {
                    if !cfg.builds.contains_key(&tag) {
                        bail!("Build tag '{tag}' is not registered.");
                    }
                    cfg.default_build = tag.clone();
                    save_config(&paths, &cfg)?;
                    println!("Default build set to '{tag}'.");
                }
                BuildAction::Rm { tag } => {
                    if cfg.builds.remove(&tag).is_none() {
                        bail!("Build tag '{tag}' not found.");
                    }
                    save_config(&paths, &cfg)?;
                    println!("Removed build '{tag}'.");
                }
            }
        }

        Commands::Logs {
            model,
            lines,
            follow,
        } => {
            let spec = load_model(&paths, &model)?;
            let stem = model_filename(&spec.name)
                .trim_end_matches(".toml")
                .to_string();
            let log_path = paths.logs_dir.join(format!("{stem}.log"));
            if !log_path.exists() {
                bail!("No log file yet at {}", log_path.display());
            }
            if follow {
                let status = StdCommand::new("tail")
                    .args(["-n", &lines.to_string(), "-f"])
                    .arg(&log_path)
                    .status()?;
                if !status.success() {
                    bail!("tail exited with {status}");
                }
            } else {
                let txt = fs::read_to_string(&log_path)?;
                let all: Vec<&str> = txt.lines().collect();
                let start = all.len().saturating_sub(lines);
                for l in &all[start..] {
                    println!("{l}");
                }
            }
        }

        Commands::Status => {
            let base_url = daemon_base_url(cli.host.as_deref(), &cfg);
            let gpus = query_gpus();
            println!("Config:   {}", paths.config_file.display());
            println!("Daemon:   {base_url}");
            match reqwest::Client::new().get(format!("{base_url}/health")).send().await {
                Ok(r) if r.status().is_success() => println!("Status:   running"),
                _ => println!("Status:   stopped"),
            }
            println!("\nGPUs:");
            if gpus.is_empty() {
                println!("  (none detected via nvidia-smi)");
            } else {
                for g in gpus {
                    println!(
                        "  [{}] {} — {} MiB free / {} MiB total ({} MiB used)",
                        g.index, g.name, g.free_mib, g.total_mib, g.used_mib
                    );
                }
            }
            println!("\nBuilds (default: {}):", cfg.default_build);
            for (tag, b) in &cfg.builds {
                println!("  {:<16} {}", tag, b.binary.display());
            }
        }

        Commands::Connect {
            target,
            model,
            set_default,
        } => {
            let base_url = daemon_base_url(cli.host.as_deref(), &cfg);
            connect::connect_target(
                &paths,
                &cfg,
                &base_url,
                &target,
                model.as_deref(),
                set_default,
            )?;
        }

        Commands::Launch { cli: target_cli, model, args } => {
            let base_url = daemon_base_url(cli.host.as_deref(), &cfg);
            connect::launch_cli(&paths, &cfg, &base_url, &target_cli, &model, &args)?;
        }

        Commands::Env { model } => {
            let base_url = daemon_base_url(cli.host.as_deref(), &cfg);
            connect::print_env(&paths, &base_url, model.as_deref())?;
        }

        Commands::Completions { target } => match target.to_ascii_lowercase().as_str() {
            "install" => completions::install_completions(&paths, None)?,
            "zsh" => print!("{}", completions::zsh_completion_script()),
            "bash" => print!("{}", completions::bash_completion_script()),
            "fish" => print!("{}", completions::fish_completion_script()),
            other => bail!("Unknown completions target '{other}'. Expected: install, zsh, bash, or fish."),
        },

        Commands::Complete { kind, desc } => {
            completions::emit_completions(&paths, &kind, desc).await?;
        }
    }

    Ok(())
}

fn apply_positional_kvs(
    params: &mut LlamaParams,
    offload: &mut OffloadMode,
    keep_alive: &mut Option<String>,
    vram_headroom: &mut Option<u64>,
    build: &mut Option<String>,
    tokens: &[String],
) -> Result<()> {
    let mut i = 0;
    while i < tokens.len() {
        let (k, v) = if let Some((left, right)) = tokens[i].split_once('=') {
            i += 1;
            (left.trim(), right.trim())
        } else if i + 1 < tokens.len() {
            let k = tokens[i].trim();
            let v = tokens[i + 1].trim();
            i += 2;
            (k, v)
        } else {
            bail!(
                "Missing value for parameter '{}'. Use `{} <value>` or `{}=<value>`.",
                tokens[i],
                tokens[i],
                tokens[i]
            );
        };

        match k.to_ascii_lowercase().replace('-', "_").as_str() {
            "keep_alive" => *keep_alive = Some(v.to_string()),
            "vram_headroom" | "vram_headroom_mib" => *vram_headroom = Some(v.parse()?),
            "build" => *build = Some(v.to_string()),
            _ => apply_param_kv(params, offload, k, v)?,
        }
    }
    Ok(())
}

fn apply_cli_opts(
    spec: &mut ModelSpec,
    opts: ModelParamArgs,
    clear_args: bool,
    clear_ot: bool,
) -> Result<()> {
    if let Some(b) = opts.build {
        spec.build = Some(b);
    }
    if let Some(o) = opts.offload {
        spec.offload = o.parse()?;
    }
    if let Some(h) = opts.vram_headroom {
        spec.vram_headroom_mib = Some(h);
    }
    if let Some(mm) = opts.mmproj {
        spec.mmproj_path = Some(fs::canonicalize(&mm).unwrap_or(mm));
    }
    if let Some(s) = opts.system {
        spec.system_prompt = if s.is_empty() { None } else { Some(s) };
    }
    if let Some(ka) = opts.keep_alive {
        spec.keep_alive = Some(ka);
    }

    let p = &mut spec.params;
    if let Some(v) = opts.ctx {
        p.ctx_size = Some(v);
    }
    if let Some(v) = opts.batch {
        p.batch_size = Some(v);
    }
    if let Some(v) = opts.ubatch {
        p.ubatch_size = Some(v);
    }
    if let Some(v) = opts.parallel {
        p.parallel = Some(v);
    }
    if let Some(v) = opts.threads {
        p.threads = Some(v);
    }
    if let Some(v) = opts.threads_batch {
        p.threads_batch = Some(v);
    }
    if let Some(v) = opts.gpu_layers {
        p.gpu_layers = Some(v);
    }
    if let Some(v) = opts.flash_attn {
        p.flash_attn = Some(v);
    }
    if let Some(v) = opts.ctk {
        p.cache_type_k = Some(v);
    }
    if let Some(v) = opts.ctv {
        p.cache_type_v = Some(v);
    }
    if let Some(v) = opts.cache_ram {
        p.cache_ram = Some(v);
    }
    if let Some(v) = opts.cpu_moe {
        p.cpu_moe = Some(v);
    }
    if let Some(v) = opts.n_cpu_moe {
        p.n_cpu_moe = Some(v);
    }
    if let Some(v) = opts.moe_cache_mib {
        p.moe_cache_mib = Some(v);
    }
    if let Some(v) = opts.moe_cache_cpu_share {
        p.moe_cache_cpu_share = Some(v);
    }
    if clear_ot {
        p.override_tensor.clear();
    }
    p.override_tensor.extend(opts.override_tensor);
    if let Some(v) = opts.fit {
        p.fit = Some(v);
    }
    if let Some(v) = opts.fit_target {
        p.fit_target = Some(v);
    }
    if let Some(v) = opts.load_mode {
        p.load_mode = Some(v);
    }
    if let Some(v) = opts.reasoning {
        p.reasoning = Some(v);
    }
    if let Some(v) = opts.reasoning_budget {
        p.reasoning_budget = Some(v);
    }
    if let Some(v) = opts.temp {
        p.temp = Some(v);
    }
    if let Some(v) = opts.top_p {
        p.top_p = Some(v);
    }
    if let Some(v) = opts.top_k {
        p.top_k = Some(v);
    }
    if let Some(v) = opts.min_p {
        p.min_p = Some(v);
    }
    if let Some(v) = opts.repeat_penalty {
        p.repeat_penalty = Some(v);
    }
    if let Some(v) = opts.prefetch {
        p.prefetch = Some(v);
    }
    if let Some(v) = opts.f16_max_kv {
        p.f16_max_kv = Some(v);
    }
    if let Some(v) = opts.moe_cache_admit {
        p.moe_cache_admit = Some(v);
    }

    for kv in opts.params {
        let (k, v) = kv
            .split_once('=')
            .with_context(|| format!("Invalid --param '{kv}', expected KEY=VALUE"))?;
        apply_param_kv(&mut spec.params, &mut spec.offload, k.trim(), v.trim())?;
    }

    if clear_args {
        spec.params.extra_args.clear();
    }
    spec.params.extra_args.extend(opts.extra_args);
    spec.params.extra_args.extend(opts.trailing_args);

    for kv in opts.envs {
        let (k, v) = kv
            .split_once('=')
            .with_context(|| format!("Invalid --env '{kv}', expected KEY=VALUE"))?;
        spec.params.env.insert(k.trim().to_string(), v.trim().to_string());
    }

    Ok(())
}

fn format_until(exp: DateTime<Utc>) -> String {
    let diff = exp.signed_duration_since(Utc::now()).num_seconds();
    if diff > 86400 * 30 {
        "Forever".to_string()
    } else if diff <= 0 {
        "expiring".to_string()
    } else if diff < 60 {
        format!("{diff}s from now")
    } else if diff < 3600 {
        format!("{}m from now", diff / 60)
    } else {
        format!("{}h from now", diff / 3600)
    }
}
