use crate::config::{
    ALL_PARAM_NAMES, OffloadMode, Paths, apply_param_kv, load_model,
    load_or_init_config, save_config, save_model,
};
use crate::gguf::format_bytes;
use anyhow::{Context, Result, bail};
use futures_util::StreamExt;
use rustyline::completion::{Completer, Pair};
use rustyline::error::ReadlineError;
use rustyline::highlight::Highlighter;
use rustyline::hint::Hinter;
use rustyline::history::DefaultHistory;
use rustyline::validate::Validator;
use rustyline::{Context as RlContext, Editor, Helper};
use serde_json::{Map, Value, json};
use std::io::{self, IsTerminal, Read, Write};
use std::path::PathBuf;
use std::time::Duration;

struct ChatHelper {
    models_dir: PathBuf,
}

impl Helper for ChatHelper {}
impl Hinter for ChatHelper {
    type Hint = String;
}
impl Highlighter for ChatHelper {}
impl Validator for ChatHelper {}

impl Completer for ChatHelper {
    type Candidate = Pair;

    fn complete(
        &self,
        line: &str,
        pos: usize,
        _ctx: &RlContext<'_>,
    ) -> rustyline::Result<(usize, Vec<Pair>)> {
        let prefix = &line[..pos];
        if !prefix.starts_with('/') {
            return Ok((pos, Vec::new()));
        }

        let slash_cmds = [
            "/set", "/show", "/load", "/ps", "/save", "/clear", "/bye", "/help",
        ];

        // Completing top-level slash command
        if !prefix.contains(' ') {
            let matches: Vec<Pair> = slash_cmds
                .iter()
                .filter(|c| c.starts_with(prefix))
                .map(|c| Pair {
                    display: (*c).to_string(),
                    replacement: format!("{c} "),
                })
                .collect();
            return Ok((0, matches));
        }

        let word_start = prefix.rfind(' ').map(|i| i + 1).unwrap_or(0);
        let cur_word = &prefix[word_start..];
        let tokens: Vec<&str> = prefix[..word_start].split_whitespace().collect();

        let candidates: Vec<String> = match tokens.as_slice() {
            ["/load"] => list_model_names_from_dir(&self.models_dir),
            ["/show"] => vec!["info".into(), "parameters".into()],
            ["/set"] => vec![
                "verbose".into(),
                "quiet".into(),
                "think".into(),
                "nothink".into(),
                "hidethink".into(),
                "system".into(),
                "parameter".into(),
                "default".into(),
            ],
            ["/set", "parameter"] | ["/set", "default"] => {
                ALL_PARAM_NAMES.iter().map(|s| (*s).to_string()).collect()
            }
            _ => Vec::new(),
        };

        let pairs: Vec<Pair> = candidates
            .into_iter()
            .filter(|c| c.starts_with(cur_word))
            .map(|c| Pair {
                display: c.clone(),
                replacement: c,
            })
            .collect();
        Ok((word_start, pairs))
    }
}

fn list_model_names_from_dir(models_dir: &PathBuf) -> Vec<String> {
    let mut out = Vec::new();
    if let Ok(entries) = std::fs::read_dir(models_dir) {
        for e in entries.flatten() {
            let p = e.path();
            if p.extension().and_then(|s| s.to_str()) == Some("toml") {
                if let Ok(txt) = std::fs::read_to_string(&p) {
                    if let Ok(spec) = toml::from_str::<crate::config::ModelSpec>(&txt) {
                        let short = spec
                            .name
                            .strip_suffix(":latest")
                            .unwrap_or(&spec.name)
                            .to_string();
                        out.push(short);
                        if !spec.name.ends_with(":latest") {
                            out.push(spec.name);
                        }
                    }
                }
            }
        }
    }
    out.sort();
    out.dedup();
    out
}

pub struct ChatOptions {
    pub base_url: String,
    pub model: String,
    pub initial_prompt: Option<String>,
    pub verbose: bool,
    pub think: Option<bool>,
    pub hide_thinking: bool,
    pub keep_alive: Option<String>,
    pub ctx_override: Option<u64>,
    pub system_prompt: Option<String>,
}

pub async fn run_chat(paths: &Paths, opts: ChatOptions) -> Result<()> {
    let client = reqwest::Client::builder()
        .connect_timeout(Duration::from_secs(5))
        .build()?;

    // Verify daemon is reachable
    if client.get(&opts.base_url).send().await.is_err() {
        bail!(
            "Cannot reach llamad daemon at {}.\nStart it with:\n  systemctl --user start llamad\n  # or in foreground:\n  llamad serve",
            opts.base_url
        );
    }

    let mut model = opts.model.clone();
    let mut verbose = opts.verbose;
    let mut think_opt = opts.think;
    let mut hide_thinking = opts.hide_thinking;
    let mut runtime_options: Map<String, Value> = Map::new();
    if let Some(c) = opts.ctx_override {
        runtime_options.insert("num_ctx".into(), json!(c));
    }

    let mut messages: Vec<Value> = Vec::new();
    if let Some(sys) = &opts.system_prompt {
        messages.push(json!({ "role": "system", "content": sys }));
    }

    // Collect piped stdin if present
    let mut piped_input = String::new();
    if !io::stdin().is_terminal() {
        io::stdin().read_to_string(&mut piped_input)?;
    }

    // Single-shot mode if prompt arg or piped stdin was provided
    if opts.initial_prompt.is_some() || !piped_input.trim().is_empty() {
        let combined = match (&opts.initial_prompt, piped_input.trim().is_empty()) {
            (Some(p), true) => p.clone(),
            (Some(p), false) => format!("{p}\n\n{piped_input}"),
            (None, false) => piped_input,
            (None, true) => unreachable!(),
        };
        messages.push(json!({ "role": "user", "content": combined }));
        send_chat_turn(
            &client,
            &opts.base_url,
            &model,
            &mut messages,
            &runtime_options,
            think_opt,
            hide_thinking,
            opts.keep_alive.as_deref(),
            verbose,
        )
        .await?;
        return Ok(());
    }

    // Interactive REPL mode: warm up model first
    preload_model(
        &client,
        &opts.base_url,
        &model,
        &runtime_options,
        opts.keep_alive.as_deref(),
    )
    .await?;

    eprintln!(
        "\x1b[2mConnected to {} ({}). Type /help for commands, /bye to exit.\x1b[0m",
        model, opts.base_url
    );

    let mut rl = Editor::<ChatHelper, DefaultHistory>::new()?;
    rl.set_helper(Some(ChatHelper {
        models_dir: paths.models_dir.clone(),
    }));
    let _ = rl.load_history(&paths.history_file);

    loop {
        let line = match rl.readline(">>> ") {
            Ok(l) => l,
            Err(ReadlineError::Interrupted) => {
                eprintln!("\x1b[2mUse /bye or Ctrl-D to exit.\x1b[0m");
                continue;
            }
            Err(ReadlineError::Eof) => break,
            Err(e) => return Err(e.into()),
        };

        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let _ = rl.add_history_entry(&line);

        // Handle multiline """ blocks
        let input = if trimmed.starts_with("\"\"\"") {
            let mut block = trimmed.trim_start_matches("\"\"\"").to_string();
            if let Some(end) = block.strip_suffix("\"\"\"") {
                end.to_string()
            } else {
                loop {
                    match rl.readline("... ") {
                        Ok(ml) => {
                            if ml.trim_end().ends_with("\"\"\"") {
                                let part = ml.trim_end().trim_end_matches("\"\"\"");
                                if !block.is_empty() {
                                    block.push('\n');
                                }
                                block.push_str(part);
                                break;
                            }
                            if !block.is_empty() {
                                block.push('\n');
                            }
                            block.push_str(&ml);
                        }
                        Err(_) => break,
                    }
                }
                block
            }
        } else {
            line.clone()
        };

        // Handle slash commands
        if let Some(cmd_str) = input.trim().strip_prefix('/') {
            let parts: Vec<&str> = cmd_str.split_whitespace().collect();
            match parts.first().copied().unwrap_or("") {
                "bye" | "exit" | "quit" => break,
                "clear" => {
                    messages.retain(|m| m["role"] == "system");
                    eprintln!("\x1b[2mCleared session context.\x1b[0m");
                }
                "help" | "?" => print_chat_help(),
                "ps" => {
                    print_ps_inline(&client, &opts.base_url).await;
                }
                "load" => {
                    if let Some(new_model) = parts.get(1) {
                        model = new_model.to_string();
                        messages.retain(|m| m["role"] == "system");
                        if let Err(e) = preload_model(
                            &client,
                            &opts.base_url,
                            &model,
                            &runtime_options,
                            opts.keep_alive.as_deref(),
                        )
                        .await
                        {
                            eprintln!("\x1b[31mError loading {model}: {e}\x1b[0m");
                        }
                    } else {
                        eprintln!("Usage: /load <model>");
                    }
                }
                "show" => {
                    let sub = parts.get(1).copied().unwrap_or("info");
                    show_inline(&client, &opts.base_url, &model, sub, &runtime_options).await;
                }
                "set" => {
                    match parts.get(1).copied().unwrap_or("") {
                        "verbose" => {
                            verbose = true;
                            eprintln!("\x1b[2mSet 'verbose' mode.\x1b[0m");
                        }
                        "quiet" => {
                            verbose = false;
                            eprintln!("\x1b[2mSet 'quiet' mode.\x1b[0m");
                        }
                        "think" => {
                            think_opt = Some(true);
                            hide_thinking = false;
                            eprintln!("\x1b[2mThinking enabled.\x1b[0m");
                        }
                        "nothink" => {
                            think_opt = Some(false);
                            eprintln!("\x1b[2mThinking disabled.\x1b[0m");
                        }
                        "hidethink" => {
                            hide_thinking = !hide_thinking;
                            eprintln!("\x1b[2mHide thinking: {hide_thinking}.\x1b[0m");
                        }
                        "system" => {
                            let rest = cmd_str
                                .trim_start_matches("set")
                                .trim()
                                .trim_start_matches("system")
                                .trim();
                            messages.retain(|m| m["role"] != "system");
                            if !rest.is_empty() {
                                messages.insert(0, json!({ "role": "system", "content": rest }));
                                eprintln!("\x1b[2mSet system prompt.\x1b[0m");
                            } else {
                                eprintln!("\x1b[2mCleared system prompt.\x1b[0m");
                            }
                        }
                        "parameter" => {
                            if parts.len() >= 4 {
                                let k = parts[2];
                                let v_str = parts[3];
                                let val = if let Ok(i) = v_str.parse::<i64>() {
                                    json!(i)
                                } else if let Ok(f) = v_str.parse::<f64>() {
                                    json!(f)
                                } else if let Ok(b) = v_str.parse::<bool>() {
                                    json!(b)
                                } else {
                                    json!(v_str)
                                };
                                runtime_options.insert(k.to_string(), val);
                                eprintln!("\x1b[2mSet session parameter {k} = {v_str} (use /save to persist to {model})\x1b[0m");
                            } else {
                                eprintln!("Usage: /set parameter <name> <value>");
                            }
                        }
                        "default" => {
                            if parts.len() >= 4 {
                                let k = parts[2];
                                let v_str = parts[3];
                                match load_or_init_config(paths) {
                                    Ok(mut cfg) => {
                                        let mut dummy_offload = cfg.default_offload.unwrap_or(OffloadMode::Auto);
                                        if k.eq_ignore_ascii_case("offload") {
                                            match v_str.parse::<OffloadMode>() {
                                                Ok(m) => {
                                                    cfg.default_offload = Some(m);
                                                    let _ = save_config(paths, &cfg);
                                                    eprintln!("\x1b[2mUpdated global default offload = {m}\x1b[0m");
                                                }
                                                Err(e) => eprintln!("\x1b[31m{e}\x1b[0m"),
                                            }
                                        } else if let Err(e) = apply_param_kv(&mut cfg.defaults, &mut dummy_offload, k, v_str) {
                                            eprintln!("\x1b[31m{e}\x1b[0m");
                                        } else if let Err(e) = save_config(paths, &cfg) {
                                            eprintln!("\x1b[31m{e}\x1b[0m");
                                        } else {
                                            eprintln!("\x1b[2mUpdated global default {k} = {v_str} (auto-reloads on next turn)\x1b[0m");
                                        }
                                    }
                                    Err(e) => eprintln!("\x1b[31m{e}\x1b[0m"),
                                }
                            } else {
                                eprintln!("Usage: /set default <param> <value> (e.g. /set default num_ctx 65536)");
                            }
                        }
                        _ => eprintln!(
                            "Usage: /set [verbose|quiet|think|nothink|hidethink|system <msg>|parameter <k> <v>|default <k> <v>]"
                        ),
                    }
                }
                "save" => {
                    if runtime_options.is_empty() {
                        eprintln!("\x1b[2mNo session parameter overrides to save. Set one first with /set parameter <k> <v>.\x1b[0m");
                    } else {
                        match load_model(paths, &model) {
                            Ok(mut spec) => {
                                let mut ok = true;
                                for (k, v) in &runtime_options {
                                    let v_str = v.as_str().map(|s| s.to_string()).unwrap_or_else(|| v.to_string());
                                    if let Err(e) = apply_param_kv(&mut spec.params, &mut spec.offload, k, &v_str) {
                                        eprintln!("\x1b[31mCould not save {k}={v_str}: {e}\x1b[0m");
                                        ok = false;
                                    }
                                }
                                if ok {
                                    if let Err(e) = save_model(paths, &spec) {
                                        eprintln!("\x1b[31mSave failed: {e}\x1b[0m");
                                    } else {
                                        eprintln!("\x1b[2mSaved session parameters to {} (auto-reloads on next turn).\x1b[0m", spec.name);
                                    }
                                }
                            }
                            Err(e) => eprintln!("\x1b[31m{e}\x1b[0m"),
                        }
                    }
                }
                other => eprintln!("Unknown command '/{other}'. Type /help for commands."),
            }
            continue;
        }

        messages.push(json!({ "role": "user", "content": input }));
        if let Err(e) = send_chat_turn(
            &client,
            &opts.base_url,
            &model,
            &mut messages,
            &runtime_options,
            think_opt,
            hide_thinking,
            opts.keep_alive.as_deref(),
            verbose,
        )
        .await
        {
            eprintln!("\n\x1b[31mError: {e}\x1b[0m");
            messages.pop();
        }
    }

    let _ = rl.save_history(&paths.history_file);
    Ok(())
}

async fn preload_model(
    client: &reqwest::Client,
    base_url: &str,
    model: &str,
    options: &Map<String, Value>,
    keep_alive: Option<&str>,
) -> Result<()> {
    eprint!("\x1b[2mLoading {model}...\x1b[0m");
    let _ = io::stderr().flush();

    let mut payload = json!({
        "model": model,
        "messages": [],
        "stream": false,
    });
    if !options.is_empty() {
        payload["options"] = Value::Object(options.clone());
    }
    if let Some(ka) = keep_alive {
        payload["keep_alive"] = json!(ka);
    }

    let resp = client
        .post(format!("{base_url}/api/chat"))
        .json(&payload)
        .send()
        .await
        .context("Failed to contact llamad")?;
    if !resp.status().is_success() {
        eprintln!();
        let txt = resp.text().await.unwrap_or_default();
        if let Ok(v) = serde_json::from_str::<Value>(&txt) {
            if let Some(err) = v["error"].as_str() {
                bail!("{err}");
            }
        }
        bail!("Load failed: {txt}");
    }
    let body: Value = resp.json().await.unwrap_or(json!({}));
    let load_ns = body["load_duration"].as_u64().unwrap_or(0);
    if load_ns > 0 {
        eprintln!(
            "\r\x1b[2K\x1b[2mLoaded {model} in {:.2}s\x1b[0m",
            load_ns as f64 / 1e9
        );
    } else {
        eprintln!("\r\x1b[2K\x1b[2mModel {model} ready.\x1b[0m");
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn send_chat_turn(
    client: &reqwest::Client,
    base_url: &str,
    model: &str,
    messages: &mut Vec<Value>,
    options: &Map<String, Value>,
    think: Option<bool>,
    hide_thinking: bool,
    keep_alive: Option<&str>,
    verbose: bool,
) -> Result<()> {
    let mut payload = json!({
        "model": model,
        "messages": messages,
        "stream": true,
    });
    if !options.is_empty() {
        payload["options"] = Value::Object(options.clone());
    }
    if let Some(t) = think {
        payload["think"] = json!(t);
    }
    if let Some(ka) = keep_alive {
        payload["keep_alive"] = json!(ka);
    }

    let resp = client
        .post(format!("{base_url}/api/chat"))
        .json(&payload)
        .send()
        .await
        .context("Failed to send chat request")?;

    if !resp.status().is_success() {
        let status = resp.status();
        let txt = resp.text().await.unwrap_or_default();
        if let Ok(v) = serde_json::from_str::<Value>(&txt) {
            if let Some(err) = v["error"].as_str() {
                bail!("{err}");
            }
        }
        bail!("HTTP {status}: {txt}");
    }

    let mut stream = resp.bytes_stream();
    let mut buf = String::new();
    let mut assistant_content = String::new();
    let mut in_thinking = false;
    let mut final_stats: Option<Value> = None;
    let mut stdout = io::stdout();

    while let Some(chunk) = stream.next().await {
        let bytes = chunk?;
        buf.push_str(&String::from_utf8_lossy(&bytes));
        while let Some(pos) = buf.find('\n') {
            let line = buf[..pos].trim().to_string();
            buf.drain(..=pos);
            if line.is_empty() {
                continue;
            }
            let Ok(v) = serde_json::from_str::<Value>(&line) else {
                continue;
            };
            if let Some(err) = v["error"].as_str() {
                bail!("{err}");
            }
            if let Some(t) = v["message"]["thinking"].as_str() {
                if !t.is_empty() && !hide_thinking {
                    if !in_thinking {
                        in_thinking = true;
                        write!(stdout, "\x1b[2mThinking...\n")?;
                    }
                    write!(stdout, "{t}")?;
                    stdout.flush()?;
                }
            }
            if let Some(c) = v["message"]["content"].as_str() {
                if !c.is_empty() {
                    if in_thinking {
                        in_thinking = false;
                        write!(stdout, "\n...done thinking.\x1b[0m\n\n")?;
                    }
                    write!(stdout, "{c}")?;
                    stdout.flush()?;
                    assistant_content.push_str(c);
                }
            }
            if v["done"].as_bool() == Some(true) {
                if in_thinking {
                    in_thinking = false;
                    write!(stdout, "\n...done thinking.\x1b[0m\n")?;
                }
                final_stats = Some(v);
            }
        }
    }
    writeln!(stdout)?;
    stdout.flush()?;

    if !assistant_content.is_empty() {
        messages.push(json!({ "role": "assistant", "content": assistant_content }));
    }

    if verbose {
        if let Some(s) = final_stats {
            let total_s = s["total_duration"].as_u64().unwrap_or(0) as f64 / 1e9;
            let load_s = s["load_duration"].as_u64().unwrap_or(0) as f64 / 1e9;
            let p_n = s["prompt_eval_count"].as_u64().unwrap_or(0);
            let p_s = s["prompt_eval_duration"].as_u64().unwrap_or(0) as f64 / 1e9;
            let e_n = s["eval_count"].as_u64().unwrap_or(0);
            let e_s = s["eval_duration"].as_u64().unwrap_or(0) as f64 / 1e9;
            let p_rate = if p_s > 0.0 { p_n as f64 / p_s } else { 0.0 };
            let e_rate = if e_s > 0.0 { e_n as f64 / e_s } else { 0.0 };
            eprintln!("\x1b[2m");
            eprintln!("total duration:       {total_s:.2}s");
            eprintln!("load duration:        {load_s:.2}s");
            eprintln!("prompt eval count:    {p_n} token(s)");
            eprintln!("prompt eval duration: {p_s:.2}s");
            eprintln!("prompt eval rate:     {p_rate:.2} tokens/s");
            eprintln!("eval count:           {e_n} token(s)");
            eprintln!("eval duration:        {e_s:.2}s");
            eprintln!("eval rate:            {e_rate:.2} tokens/s\x1b[0m");
        }
    }

    Ok(())
}

async fn print_ps_inline(client: &reqwest::Client, base_url: &str) {
    let Ok(resp) = client.get(format!("{base_url}/api/ps")).send().await else {
        eprintln!("Failed to query /api/ps");
        return;
    };
    let Ok(v) = resp.json::<Value>().await else {
        return;
    };
    let Some(models) = v["models"].as_array() else {
        return;
    };
    if models.is_empty() {
        eprintln!("No models currently loaded.");
        return;
    }
    for m in models {
        let name = m["name"].as_str().unwrap_or("-");
        let size = format_bytes(m["size"].as_u64().unwrap_or(0));
        let vram = format_bytes(m["size_vram"].as_u64().unwrap_or(0));
        let gpu_pct = m["llamad"]["gpu_percent"].as_u64().unwrap_or(0);
        let ctx = m["context_length"].as_u64().unwrap_or(0);
        let build = m["llamad"]["build"].as_str().unwrap_or("-");
        eprintln!("  {name}  build={build}  VRAM={vram}/{size} ({gpu_pct}% GPU)  ctx={ctx}");
    }
}

async fn show_inline(
    client: &reqwest::Client,
    base_url: &str,
    model: &str,
    sub: &str,
    runtime_options: &Map<String, Value>,
) {
    if sub == "parameters" {
        if runtime_options.is_empty() {
            eprintln!("No session parameter overrides set.");
        } else {
            for (k, v) in runtime_options {
                eprintln!("  {k} = {v}");
            }
        }
        return;
    }
    let Ok(resp) = client
        .post(format!("{base_url}/api/show"))
        .json(&json!({ "model": model }))
        .send()
        .await
    else {
        return;
    };
    if let Ok(v) = resp.json::<Value>().await {
        let fam = v["details"]["family"].as_str().unwrap_or("-");
        let params = v["details"]["parameter_size"].as_str().unwrap_or("-");
        let quant = v["details"]["quantization_level"].as_str().unwrap_or("-");
        let build = v["llamad"]["resolved_build"].as_str().unwrap_or("-");
        eprintln!("  Model: {model} ({fam}, {params}, {quant}, build={build})");
    }
}

fn print_chat_help() {
    eprintln!("Available commands (Tab autocompletes commands, models, and parameters):");
    eprintln!("  /set verbose             Show prompt/generation tok/s stats");
    eprintln!("  /set quiet               Hide timing stats");
    eprintln!("  /set think               Enable thinking output");
    eprintln!("  /set nothink             Disable thinking");
    eprintln!("  /set hidethink           Toggle hiding thinking text while streaming");
    eprintln!("  /set system <prompt>     Set or clear system prompt");
    eprintln!("  /set parameter <k> <v>   Set session override (num_ctx, temperature, top_p, ...)");
    eprintln!("  /set default <k> <v>     Update global default parameter in config.toml");
    eprintln!("  /save                    Persist session /set parameter overrides into current model");
    eprintln!("  /show [info|parameters]  Show model info or session overrides");
    eprintln!("  /ps                      Show loaded models and GPU/CPU memory");
    eprintln!("  /load <model>            Switch to another model (Tab autocompletes)");
    eprintln!("  /clear                   Clear conversation history");
    eprintln!("  /bye                     Exit");
    eprintln!("  \"\"\"                      Start/end multiline input");
}
