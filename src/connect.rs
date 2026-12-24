use crate::config::{AppConfig, ModelSpec, Paths, list_models, load_model};
use anyhow::{Context, Result, bail};
use serde_json::{Map, Value, json};
use std::fs;
use std::os::unix::process::CommandExt;
use std::path::{Path, PathBuf};
use std::process::Command;

pub const KNOWN_CLIENTS: &[&str] = &[
    "all", "opencode", "pi", "codex", "claude", "aider", "goose", "crush", "continue",
];

fn home_dir() -> Result<PathBuf> {
    Ok(PathBuf::from(
        std::env::var("HOME").context("HOME not set")?,
    ))
}

fn backup_once(path: &Path) {
    if path.exists() {
        let bak = path.with_extension(format!(
            "{}.bak-llamad",
            path.extension()
                .and_then(|s| s.to_str())
                .unwrap_or("orig")
        ));
        if !bak.exists() {
            let _ = fs::copy(path, bak);
        }
    }
}

fn effective_ctx(spec: &ModelSpec, cfg: &AppConfig) -> u64 {
    spec.params
        .ctx_size
        .or(cfg.defaults.ctx_size)
        .or(spec.gguf.context_length.map(|c| c.min(131072)))
        .unwrap_or(32768)
}

fn model_display_name(spec: &ModelSpec, ctx: u64) -> String {
    let base = spec
        .name
        .strip_suffix(":latest")
        .unwrap_or(&spec.name);
    let ctx_k = ctx / 1024;
    format!(
        "{base} ({}, {}, {ctx_k}k, llamad)",
        spec.gguf.parameter_size, spec.gguf.quantization
    )
}

pub fn connect_target(
    paths: &Paths,
    cfg: &AppConfig,
    base_url: &str,
    target: &str,
    default_model: Option<&str>,
    set_default: bool,
) -> Result<()> {
    let models = list_models(paths)?;
    if models.is_empty() {
        bail!("No models imported in llamad yet. Import one first with `llamad import <name> <gguf>`.");
    }
    let chosen_default = if let Some(m) = default_model {
        Some(load_model(paths, m)?.name)
    } else {
        None
    };

    match target.to_ascii_lowercase().as_str() {
        "all" => {
            let home = home_dir()?;
            let mut synced = Vec::new();
            if home.join(".config/opencode").exists() || which_exists("opencode") {
                connect_opencode(&home, cfg, base_url, &models, chosen_default.as_deref(), set_default)?;
                synced.push("opencode");
            }
            if home.join(".pi/agent").exists() || which_exists("pi") {
                connect_pi(&home, cfg, base_url, &models, chosen_default.as_deref(), set_default)?;
                synced.push("pi");
            }
            if home.join(".codex").exists() || which_exists("codex") {
                connect_codex(&home, base_url, chosen_default.as_deref(), set_default)?;
                synced.push("codex");
            }
            if home.join(".claude").exists() || which_exists("claude") {
                connect_claude(&home, base_url, chosen_default.as_deref(), set_default)?;
                synced.push("claude");
            }
            if home.join(".config/goose").exists() || which_exists("goose") {
                connect_goose(&home, base_url, chosen_default.as_deref(), &models)?;
                synced.push("goose");
            }
            if synced.is_empty() {
                println!("No known agentic CLIs detected. Use `llamad launch <cli> <model>` or `eval \"$(llamad env <model>)\"` for any CLI.");
            } else {
                println!("\nConnected {} client(s): {}", synced.len(), synced.join(", "));
            }
        }
        "opencode" => {
            connect_opencode(&home_dir()?, cfg, base_url, &models, chosen_default.as_deref(), set_default)?;
        }
        "pi" => {
            connect_pi(&home_dir()?, cfg, base_url, &models, chosen_default.as_deref(), set_default)?;
        }
        "codex" => {
            connect_codex(&home_dir()?, base_url, chosen_default.as_deref(), set_default)?;
        }
        "claude" => {
            connect_claude(&home_dir()?, base_url, chosen_default.as_deref(), set_default)?;
        }
        "goose" => {
            connect_goose(&home_dir()?, base_url, chosen_default.as_deref(), &models)?;
        }
        "aider" => {
            let m = chosen_default
                .as_deref()
                .unwrap_or_else(|| models[0].name.as_str());
            println!("aider: run directly via:");
            println!("  llamad launch aider {m}");
        }
        "crush" | "continue" => {
            let m = chosen_default
                .as_deref()
                .unwrap_or_else(|| models[0].name.as_str());
            println!("{target}: point its OpenAI-compatible base URL to {base_url}/v1 (apiKey: llamad), or run:");
            println!("  llamad launch {target} {m}");
        }
        other => {
            let m = chosen_default
                .as_deref()
                .unwrap_or_else(|| models[0].name.as_str());
            println!("'{other}' is not a built-in config target, so use universal launch or env:");
            println!("  llamad launch {other} {m}");
            println!("  eval \"$(llamad env {m})\"");
        }
    }
    Ok(())
}

fn connect_opencode(
    home: &Path,
    cfg: &AppConfig,
    base_url: &str,
    models: &[ModelSpec],
    default_model: Option<&str>,
    set_default: bool,
) -> Result<()> {
    let dir = home.join(".config/opencode");
    fs::create_dir_all(&dir)?;
    let path = dir.join("opencode.json");
    backup_once(&path);

    let mut root: Value = if path.exists() {
        let txt = fs::read_to_string(&path)?;
        serde_json::from_str(&txt).context("Failed to parse ~/.config/opencode/opencode.json")?
    } else {
        json!({ "$schema": "https://opencode.ai/config.json", "provider": {} })
    };

    if root.get("provider").and_then(|v| v.as_object()).is_none() {
        root["provider"] = json!({});
    }

    let mut model_map = Map::new();
    for m in models {
        let ctx = effective_ctx(m, cfg);
        let out_limit = (ctx / 4).clamp(8192, 65536);
        let mut entry = json!({
            "name": model_display_name(m, ctx),
            "tools": true,
            "reasoning": m.gguf.has_thinking_template,
            "limit": {
                "context": ctx,
                "output": out_limit,
            }
        });
        if m.gguf.has_thinking_template {
            entry["interleaved"] = json!({ "field": "reasoning_content" });
        }
        if m.mmproj_path.is_some() {
            entry["attachment"] = json!(true);
        }
        model_map.insert(m.name.clone(), entry);
    }

    let provider_obj = json!({
        "npm": "@ai-sdk/openai-compatible",
        "name": "llamad (local)",
        "options": {
            "baseURL": format!("{base_url}/v1"),
            "apiKey": "llamad",
            "timeout": false,
            "headerTimeout": false,
            "chunkTimeout": 3600000
        },
        "models": Value::Object(model_map.clone())
    });

    root["provider"]["llamad"] = provider_obj;

    // Also keep the `ollama` provider in sync with llamad models since llamad replaces Ollama on 11434
    if let Some(ollama_prov) = root["provider"].get_mut("ollama") {
        ollama_prov["options"]["baseURL"] = json!(format!("{base_url}/v1"));
        ollama_prov["models"] = Value::Object(model_map);
    }

    if let Some(dm) = default_model {
        if set_default {
            root["model"] = json!(format!("llamad/{dm}"));
        }
    }

    fs::write(&path, serde_json::to_string_pretty(&root)? + "\n")?;
    println!(
        "opencode: synced {} model(s) -> {} (provider: llamad)",
        models.len(),
        path.display()
    );
    Ok(())
}

fn connect_pi(
    home: &Path,
    cfg: &AppConfig,
    base_url: &str,
    models: &[ModelSpec],
    default_model: Option<&str>,
    set_default: bool,
) -> Result<()> {
    let dir = home.join(".pi/agent");
    fs::create_dir_all(&dir)?;
    let path = dir.join("models.json");
    backup_once(&path);

    let mut root: Value = if path.exists() {
        let txt = fs::read_to_string(&path)?;
        serde_json::from_str(&txt).context("Failed to parse ~/.pi/agent/models.json")?
    } else {
        json!({ "providers": {} })
    };

    if root.get("providers").and_then(|v| v.as_object()).is_none() {
        root["providers"] = json!({});
    }

    let mut model_list = Vec::new();
    for m in models {
        let ctx = effective_ctx(m, cfg);
        let max_tok = (ctx / 4).clamp(8192, 65536);
        let input = if m.mmproj_path.is_some() {
            json!(["text", "image"])
        } else {
            json!(["text"])
        };
        let arch_lc = m.gguf.architecture.to_ascii_lowercase();
        let is_qwen4 = m.gguf.has_thinking_template && arch_lc == "qwen4exp";
        let is_minicpm5 = m.gguf.has_thinking_template && arch_lc.starts_with("minicpm5");
        let is_qwen_legacy_thinking =
            m.gguf.has_thinking_template && arch_lc.starts_with("qwen") && !is_qwen4;
        let compat = if is_qwen_legacy_thinking {
            json!({
                "supportsStore": false,
                "supportsDeveloperRole": false,
                "supportsReasoningEffort": false,
                "thinkingFormat": "qwen-chat-template",
                "maxTokensField": "max_tokens"
            })
        } else {
            json!({
                "supportsStore": false,
                "supportsDeveloperRole": false,
                "supportsReasoningEffort": true,
                "maxTokensField": "max_tokens"
            })
        };
        let mut entry = json!({
            "id": m.name,
            "name": model_display_name(m, ctx),
            "reasoning": m.gguf.has_thinking_template,
            "input": input,
            "contextWindow": ctx,
            "maxTokens": max_tok,
            "compat": compat
        });
        if is_qwen4 {
            entry["thinkingLevelMap"] = json!({
                "off": "off",
                "minimal": "low",
                "low": "low",
                "medium": "low",
                "high": "high",
                "xhigh": "xhigh"
            });
        } else if is_minicpm5 {
            entry["thinkingLevelMap"] = json!({
                "off": "none",
                "minimal": "minimal",
                "low": "low",
                "medium": "medium",
                "high": "high",
                "xhigh": "high"
            });
        }
        model_list.push(entry);
    }

    root["providers"]["llamad"] = json!({
        "baseUrl": format!("{base_url}/v1"),
        "api": "openai-completions",
        "apiKey": "llamad",
        "models": model_list
    });

    fs::write(&path, serde_json::to_string_pretty(&root)? + "\n")?;
    println!(
        "pi:       synced {} model(s) -> {} (provider: llamad)",
        models.len(),
        path.display()
    );

    if set_default {
        if let Some(dm) = default_model {
            let settings_path = dir.join("settings.json");
            backup_once(&settings_path);
            let mut settings: Value = if settings_path.exists() {
                let txt = fs::read_to_string(&settings_path)?;
                serde_json::from_str(&txt).context("Failed to parse ~/.pi/agent/settings.json")?
            } else {
                json!({})
            };
            settings["defaultProvider"] = json!("llamad");
            settings["defaultModel"] = json!(dm);
            if settings.get("defaultThinkingLevel").is_none() {
                settings["defaultThinkingLevel"] = json!("medium");
            }
            fs::write(&settings_path, serde_json::to_string_pretty(&settings)? + "\n")?;
            println!(
                "pi:       set default model -> llamad/{dm} ({})",
                settings_path.display()
            );
        }
    }
    Ok(())
}

fn connect_codex(
    home: &Path,
    base_url: &str,
    default_model: Option<&str>,
    set_default: bool,
) -> Result<()> {
    let dir = home.join(".codex");
    fs::create_dir_all(&dir)?;
    let path = dir.join("config.toml");
    backup_once(&path);

    let mut doc: toml::Table = if path.exists() {
        let txt = fs::read_to_string(&path)?;
        toml::from_str(&txt).context("Failed to parse ~/.codex/config.toml")?
    } else {
        toml::Table::new()
    };

    let providers = doc
        .entry("model_providers".to_string())
        .or_insert_with(|| toml::Value::Table(toml::Table::new()));
    if let toml::Value::Table(pt) = providers {
        let mut llamad_tbl = toml::Table::new();
        llamad_tbl.insert("name".into(), toml::Value::String("llamad".into()));
        llamad_tbl.insert(
            "base_url".into(),
            toml::Value::String(format!("{base_url}/v1")),
        );
        llamad_tbl.insert("wire_api".into(), toml::Value::String("responses".into()));
        pt.insert("llamad".into(), toml::Value::Table(llamad_tbl));
    }

    if set_default {
        doc.insert("model_provider".into(), toml::Value::String("llamad".into()));
        if let Some(m) = default_model {
            doc.insert("model".into(), toml::Value::String(m.to_string()));
        }
    }

    fs::write(&path, toml::to_string_pretty(&doc)?)?;
    println!(
        "codex:    registered [model_providers.llamad] -> {} (use `llamad launch codex <model>`)",
        path.display()
    );
    Ok(())
}

fn connect_claude(
    home: &Path,
    base_url: &str,
    default_model: Option<&str>,
    set_default: bool,
) -> Result<()> {
    if set_default {
        let dir = home.join(".claude");
        fs::create_dir_all(&dir)?;
        let path = dir.join("settings.json");
        backup_once(&path);
        let mut root: Value = if path.exists() {
            serde_json::from_str(&fs::read_to_string(&path)?)?
        } else {
            json!({})
        };
        let mut env_obj = root
            .get("env")
            .and_then(|v| v.as_object())
            .cloned()
            .unwrap_or_default();
        env_obj.insert("ANTHROPIC_BASE_URL".into(), json!(base_url));
        env_obj.insert("ANTHROPIC_AUTH_TOKEN".into(), json!("llamad"));
        env_obj.insert(
            "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC".into(),
            json!("1"),
        );
        if let Some(m) = default_model {
            env_obj.insert("ANTHROPIC_MODEL".into(), json!(m));
            env_obj.insert("ANTHROPIC_DEFAULT_SONNET_MODEL".into(), json!(m));
            env_obj.insert("ANTHROPIC_DEFAULT_OPUS_MODEL".into(), json!(m));
            env_obj.insert("ANTHROPIC_DEFAULT_HAIKU_MODEL".into(), json!(m));
        }
        root["env"] = Value::Object(env_obj);
        fs::write(&path, serde_json::to_string_pretty(&root)? + "\n")?;
        println!("claude:   updated default env -> {}", path.display());
    } else {
        println!(
            "claude:   ready via Anthropic /v1/messages on {base_url} (left ~/.claude/settings.json untouched; run `llamad launch claude <model>` or pass --set-default)"
        );
    }
    Ok(())
}

fn connect_goose(
    home: &Path,
    base_url: &str,
    default_model: Option<&str>,
    models: &[ModelSpec],
) -> Result<()> {
    let m = default_model
        .unwrap_or_else(|| models[0].name.as_str());
    let dir = home.join(".config/goose");
    if dir.exists() {
        println!(
            "goose:    ready via `llamad launch goose {m}` (OPENAI_HOST={base_url}, GOOSE_PROVIDER=openai)"
        );
    }
    Ok(())
}

/// Launch ANY agentic CLI pre-wired to llamad + the chosen model.
pub fn launch_cli(
    paths: &Paths,
    cfg: &AppConfig,
    base_url: &str,
    cli_name: &str,
    model_name: &str,
    extra_args: &[String],
) -> Result<()> {
    let spec = load_model(paths, model_name)?;
    let model = &spec.name;
    let openai_base = format!("{base_url}/v1");

    let mut cmd = Command::new(cli_name);
    // Universal local LLM env vars so virtually ANY agentic CLI or SDK picks up llamad
    cmd.env("OLLAMA_HOST", base_url)
        .env("LLAMAD_HOST", base_url)
        .env("OPENAI_BASE_URL", &openai_base)
        .env("OPENAI_API_BASE", &openai_base)
        .env("OPENAI_API_KEY", "llamad")
        .env("OPENAI_MODEL", model)
        .env("ANTHROPIC_BASE_URL", base_url)
        .env("ANTHROPIC_AUTH_TOKEN", "llamad")
        .env("ANTHROPIC_MODEL", model);

    match cli_name {
        "claude" => {
            cmd.env("ANTHROPIC_API_KEY", "")
                .env("ANTHROPIC_DEFAULT_SONNET_MODEL", model)
                .env("ANTHROPIC_DEFAULT_OPUS_MODEL", model)
                .env("ANTHROPIC_DEFAULT_HAIKU_MODEL", model)
                .env("CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC", "1");
            cmd.args(["--model", model]);
        }
        "codex" => {
            let _ = connect_codex(&home_dir()?, base_url, Some(model), false);
            cmd.args(["-c", "model_provider=llamad", "-m", model]);
        }
        "opencode" => {
            let models = list_models(paths)?;
            let _ = connect_opencode(&home_dir()?, cfg, base_url, &models, None, false);
            cmd.args(["-m", &format!("llamad/{model}")]);
        }
        "pi" => {
            let models = list_models(paths)?;
            let _ = connect_pi(&home_dir()?, cfg, base_url, &models, None, false);
            cmd.args(["--provider", "llamad", "--model", model]);
        }
        "aider" => {
            cmd.args(["--model", &format!("openai/{model}")]);
        }
        "goose" => {
            cmd.env("GOOSE_PROVIDER", "openai")
                .env("OPENAI_HOST", base_url)
                .env("OPENAI_BASE_PATH", "v1/chat/completions")
                .env("GOOSE_MODEL", model);
        }
        _ => {}
    }

    cmd.args(extra_args);
    eprintln!(
        "\x1b[2mlocking {cli_name} -> {model} ({base_url})\x1b[0m"
    );
    let err = cmd.exec();
    bail!("Failed to exec '{cli_name}': {err}");
}

/// Print shell export lines for connecting any CLI/script via `eval "$(llamad env <model>)"`.
pub fn print_env(paths: &Paths, base_url: &str, model_opt: Option<&str>) -> Result<()> {
    let model = if let Some(m) = model_opt {
        load_model(paths, m)?.name
    } else {
        list_models(paths)?
            .first()
            .map(|m| m.name.clone())
            .unwrap_or_else(|| "inkling-2-mini:latest".into())
    };
    println!("export OLLAMA_HOST='{base_url}'");
    println!("export LLAMAD_HOST='{base_url}'");
    println!("export OPENAI_BASE_URL='{base_url}/v1'");
    println!("export OPENAI_API_BASE='{base_url}/v1'");
    println!("export OPENAI_API_KEY='llamad'");
    println!("export OPENAI_MODEL='{model}'");
    println!("export ANTHROPIC_BASE_URL='{base_url}'");
    println!("export ANTHROPIC_AUTH_TOKEN='llamad'");
    println!("export ANTHROPIC_API_KEY=''");
    println!("export ANTHROPIC_MODEL='{model}'");
    println!("export ANTHROPIC_DEFAULT_SONNET_MODEL='{model}'");
    println!("export ANTHROPIC_DEFAULT_OPUS_MODEL='{model}'");
    println!("export ANTHROPIC_DEFAULT_HAIKU_MODEL='{model}'");
    println!("export CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC='1'");
    Ok(())
}

fn which_exists(bin: &str) -> bool {
    let Ok(path_var) = std::env::var("PATH") else {
        return false;
    };
    path_var
        .split(':')
        .any(|dir| Path::new(dir).join(bin).is_file())
}
