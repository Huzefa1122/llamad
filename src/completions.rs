use crate::config::{ALL_PARAM_NAMES, Paths, list_models, load_or_init_config};
use crate::connect::KNOWN_CLIENTS;
use anyhow::{Context, Result, bail};
use std::fs;
use std::path::PathBuf;
use std::time::Duration;

const OFFLOAD_MODES: &[&str] = &[
    "auto",
    "inkling-cache",
    "moe-cache",
    "fit",
    "gpu",
    "cpu",
    "manual",
];

/// Fast dynamic completion helper called by shell completion functions (`llamad _complete <kind>`).
pub async fn emit_completions(paths: &Paths, kind: &str, with_desc: bool) -> Result<()> {
    let cfg = load_or_init_config(paths)?;
    match kind {
        "models" => {
            let mut models = list_models(paths)?;
            models.sort_by(|a, b| a.name.cmp(&b.name));
            for m in models {
                let short = m.name.strip_suffix(":latest").unwrap_or(&m.name);
                let build = m.build.as_deref().unwrap_or(&cfg.default_build);
                let desc = format!(
                    "{} {} [{}]",
                    m.gguf.parameter_size, m.gguf.quantization, build
                );
                if with_desc {
                    println!("{short}\t{desc}");
                    if short != m.name {
                        println!("{}\t{desc}", m.name);
                    }
                } else {
                    println!("{short}");
                    if short != m.name {
                        println!("{}", m.name);
                    }
                }
            }
        }
        "running" => {
            let base = crate::config::daemon_base_url(None, &cfg);
            let client = reqwest::Client::builder()
                .timeout(Duration::from_millis(300))
                .build()?;
            let mut emitted = false;
            if let Ok(resp) = client.get(format!("{base}/api/ps")).send().await {
                if let Ok(v) = resp.json::<serde_json::Value>().await {
                    if let Some(arr) = v["models"].as_array() {
                        for item in arr {
                            if let Some(name) = item["name"].as_str() {
                                let short = name.strip_suffix(":latest").unwrap_or(name);
                                if with_desc {
                                    println!("{short}\trunning");
                                } else {
                                    println!("{short}");
                                }
                                emitted = true;
                            }
                        }
                    }
                }
            }
            if !emitted {
                // Fallback to all imported models
                for m in list_models(paths)? {
                    let short = m.name.strip_suffix(":latest").unwrap_or(&m.name);
                    if with_desc {
                        println!("{short}\tmodel");
                    } else {
                        println!("{short}");
                    }
                }
            }
        }
        "builds" => {
            for (tag, b) in &cfg.builds {
                if with_desc {
                    let note = b.notes.as_deref().unwrap_or("llama-server build");
                    println!("{tag}\t{note}");
                } else {
                    println!("{tag}");
                }
            }
        }
        "params" => {
            for p in ALL_PARAM_NAMES {
                if with_desc {
                    println!("{p}\tllama.cpp / ollama parameter");
                } else {
                    println!("{p}");
                }
            }
        }
        "offloads" => {
            for o in OFFLOAD_MODES {
                if with_desc {
                    println!("{o}\toffload strategy");
                } else {
                    println!("{o}");
                }
            }
        }
        "clients" => {
            for c in KNOWN_CLIENTS {
                if with_desc {
                    println!("{c}\tagentic CLI target");
                } else {
                    println!("{c}");
                }
            }
        }
        _ => {}
    }
    Ok(())
}

pub fn zsh_completion_script() -> &'static str {
    r#"#compdef llamad ollama
# Dynamic Zsh completion for llamad (and ollama symlink)

_llamad_models() {
  local -a items
  local line name desc
  while IFS=$'\t' read -r name desc; do
    [[ -n "$name" ]] && items+=("${name//:/\\:}:${desc}")
  done < <(llamad _complete models --desc 2>/dev/null)
  _describe -t models 'model' items
}

_llamad_running() {
  local -a items
  local line name desc
  while IFS=$'\t' read -r name desc; do
    [[ -n "$name" ]] && items+=("${name//:/\\:}:${desc}")
  done < <(llamad _complete running --desc 2>/dev/null)
  _describe -t running 'running model' items
}

_llamad_builds() {
  local -a items
  local line name desc
  while IFS=$'\t' read -r name desc; do
    [[ -n "$name" ]] && items+=("${name}:${desc}")
  done < <(llamad _complete builds --desc 2>/dev/null)
  _describe -t builds 'llama.cpp build' items
}

_llamad_params() {
  local -a items
  local line name desc
  while IFS=$'\t' read -r name desc; do
    [[ -n "$name" ]] && items+=("${name}:${desc}")
  done < <(llamad _complete params --desc 2>/dev/null)
  _describe -t params 'parameter' items
}

_llamad_offloads() {
  local -a items
  items=(
    'auto:Automatic VRAM-aware offloading'
    'inkling-cache:Dynamic Inkling-2 MoE expert cache'
    'moe-cache:General MoE expert cache'
    'fit:llama-server --fit auto offloading'
    'gpu:All layers on GPU'
    'cpu:CPU only'
    'manual:Pass user params verbatim'
  )
  _describe -t offloads 'offload mode' items
}

_llamad_clients() {
  local -a items
  items=(
    'all:Auto-detect and sync all installed agentic CLIs'
    'opencode:OpenCode (~/.config/opencode/opencode.json)'
    'pi:Pi agent (~/.pi/agent/models.json)'
    'codex:OpenAI Codex CLI (~/.codex/config.toml)'
    'claude:Claude Code (Anthropic /v1/messages)'
    'aider:Aider CLI'
    'goose:Goose CLI'
    'crush:Crush CLI'
    'continue:Continue'
  )
  _describe -t clients 'agentic CLI' items
}

_llamad() {
  local -a commands
  commands=(
    'serve:Run userland daemon (Ollama + OpenAI + Anthropic compatible)'
    'run:Interactive terminal chat or one-shot prompt'
    'import:Import a GGUF file/directory with full llama.cpp params'
    'import-ollama:Bulk-import all models from an Ollama models directory'
    'create:Import from an Ollama-style Modelfile'
    'service:Manage userland llamad.service (status, start, stop, restart, logs)'
    'set:Update model params, build tag, or offload mode (hot reloads)'
    'unset:Remove a model param override to fall back to defaults'
    'default:View or update global default parameters (num_ctx, num_thread, ...)'
    'list:List imported models'
    'ls:List imported models'
    'ps:Show running models with honest VRAM/CPU split'
    'show:Show model info or --plan launch command'
    'stop:Unload a running model (or all)'
    'rm:Remove model from registry'
    'cp:Alias/copy a model config'
    'build:Manage tagged llama.cpp builds'
    'connect:Sync models to agentic CLIs (opencode, pi, codex, claude, ...)'
    'sync:Alias for connect all'
    'launch:Launch any agentic CLI wired directly to llamad + model'
    'env:Print shell export lines for connecting any CLI/SDK'
    'logs:View or follow llama-server logs for a model'
    'status:Show daemon status, GPUs, and builds'
    'completions:Generate or install shell tab completions'
  )

  # Check previous word for option-value completions
  local prev="${words[CURRENT-1]}"
  case "$prev" in
    --build)
      _llamad_builds
      return
      ;;
    --offload)
      _llamad_offloads
      return
      ;;
    --model)
      _llamad_models
      return
      ;;
    --param|-p)
      _llamad_params
      return
      ;;
    -f|--file|--mmproj|--lib-dir|--backend-path)
      _files
      return
      ;;
  esac

  if (( CURRENT == 2 )); then
    _describe -t commands 'llamad command' commands
    return
  fi

  local subcmd="${words[2]}"
  case "$subcmd" in
    run)
      if (( CURRENT == 3 )); then
        _llamad_models
      else
        _arguments '--verbose[Show tok/s timings]' '--nothink[Disable thinking]' '--think[Enable thinking]' \
          '--hide-thinking[Hide thinking stream]' '--ctx[Override context]:ctx:' '--keep-alive[Keep-alive]:dur:' \
          '--system[System prompt]:sys:'
      fi
      ;;
    show)
      if (( CURRENT == 3 )); then
        _llamad_models
      else
        _arguments '--plan[Preview exact llama-server launch plan]' '--ctx[Preview context]:ctx:'
      fi
      ;;
    set)
      if (( CURRENT == 3 )); then
        _llamad_models
      else
        _llamad_params
        _arguments '--build[Build tag]:build:_llamad_builds' '--offload[Offload mode]:offload:_llamad_offloads' \
          '--ctx[Context size]:ctx:' '--batch[Batch size]:b:' '--ubatch[Ubatch size]:ub:' '--threads[Threads]:t:' \
          '--temp[Temperature]:f:' '--top-p[Top-p]:f:' '--top-k[Top-k]:n:' '--min-p[Min-p]:f:' \
          '--prefetch[Inkling prefetch]:p:(0 1 auto)' '--keep-alive[Keep-alive]:dur:' '--vram-headroom[VRAM headroom MiB]:mib:' \
          '--param[Set KEY=VALUE]:kv:_llamad_params' '--arg[Raw llama-server arg]:arg:' '--env[Env KEY=VAL]:env:' \
          '--clear-args[Clear extra args]' '--clear-ot[Clear override-tensor rules]'
      fi
      ;;
    unset)
      if (( CURRENT == 3 )); then
        _llamad_models
      else
        _llamad_params
      fi
      ;;
    default)
      if (( CURRENT == 3 )); then
        local -a dcmds
        dcmds=('set:Set a global default parameter' 'unset:Unset a global default parameter' 'list:Show global defaults')
        _describe -t dcmds 'action' dcmds
        _llamad_params
      elif (( CURRENT == 4 )) && [[ "${words[3]}" == "set" || "${words[3]}" == "unset" || "${words[3]}" == "rm" ]]; then
        _llamad_params
      fi
      ;;
    stop)
      (( CURRENT == 3 )) && _llamad_running
      ;;
    rm|logs|env)
      (( CURRENT == 3 )) && _llamad_models
      ;;
    cp)
      (( CURRENT == 3 )) && _llamad_models
      ;;
    import)
      if (( CURRENT == 4 )); then
        _files -g '*.gguf(-.)' -/
      elif (( CURRENT > 4 )); then
        _arguments '--build[Build tag]:build:_llamad_builds' '--offload[Offload mode]:offload:_llamad_offloads' \
          '--ctx[Context size]:ctx:' '--threads[Threads]:t:' '--batch[Batch size]:b:' '--ubatch[Ubatch size]:ub:' \
          '--temp[Temperature]:f:' '--top-p[Top-p]:f:' '--top-k[Top-k]:n:' '--min-p[Min-p]:f:' \
          '--prefetch[Inkling prefetch]:p:(0 1 auto)' '--mmproj[Multimodal projector]:file:_files' \
          '--param[Set KEY=VALUE]:kv:_llamad_params' '--arg[Raw llama-server arg]:arg:' '--env[Env KEY=VAL]:env:'
      fi
      ;;
    create)
      _arguments '-f[Modelfile path]:file:_files' '--file[Modelfile path]:file:_files' \
        '--build[Build tag]:build:_llamad_builds' '--offload[Offload mode]:offload:_llamad_offloads'
      ;;
    build)
      if (( CURRENT == 3 )); then
        local -a bcmds
        bcmds=('ls:List registered builds' 'add:Register a llama.cpp build' 'default:Set default build' 'rm:Remove a build tag')
        _describe -t bcmds 'build action' bcmds
      elif (( CURRENT == 4 )) && [[ "${words[3]}" == "default" || "${words[3]}" == "rm" ]]; then
        _llamad_builds
      elif (( CURRENT == 5 )) && [[ "${words[3]}" == "add" ]]; then
        _files
      fi
      ;;
    connect|sync)
      if (( CURRENT == 3 )); then
        _llamad_clients
      else
        _arguments '--model[Default model]:model:_llamad_models' '--set-default[Set as default provider/model in client config]'
      fi
      ;;
    launch)
      if (( CURRENT == 3 )); then
        _llamad_clients
      elif (( CURRENT == 4 )); then
        _llamad_models
      fi
      ;;
    service)
      if (( CURRENT == 3 )); then
        local -a sacts
        sacts=('status:Show service status' 'start:Start llamad.service' 'stop:Stop llamad.service' 'restart:Restart llamad.service' 'enable:Enable and start service' 'disable:Disable and stop service' 'logs:Follow service logs')
        _describe -t sacts 'service action' sacts
      fi
      ;;
    import-ollama)
      if (( CURRENT == 3 )); then
        _files -/
      else
        _arguments '--overwrite[Overwrite already imported models]' '--filter[Only import models matching substring]:filter:'
      fi
      ;;
    completions)
      if (( CURRENT == 3 )); then
        local -a shells
        shells=('install:Auto-install tab completions for your shell' 'zsh:Print Zsh completion script' 'bash:Print Bash completion script' 'fish:Print Fish completion script')
        _describe -t shells 'shell' shells
      fi
      ;;
  esac
}

compdef _llamad llamad ollama
"#
}

pub fn bash_completion_script() -> &'static str {
    r#"# Dynamic Bash completion for llamad (and ollama symlink)
_llamad_complete() {
    local cur prev subcmd
    cur="${COMP_WORDS[COMP_CWORD]}"
    prev="${COMP_WORDS[COMP_CWORD-1]}"
    subcmd="${COMP_WORDS[1]}"

    case "$prev" in
        --build)
            COMPREPLY=( $(compgen -W "$(llamad _complete builds 2>/dev/null)" -- "$cur") )
            return 0 ;;
        --offload)
            COMPREPLY=( $(compgen -W "$(llamad _complete offloads 2>/dev/null)" -- "$cur") )
            return 0 ;;
        --model)
            COMPREPLY=( $(compgen -W "$(llamad _complete models 2>/dev/null)" -- "$cur") )
            return 0 ;;
        --param|-p)
            COMPREPLY=( $(compgen -W "$(llamad _complete params 2>/dev/null)" -- "$cur") )
            return 0 ;;
    esac

    if [[ ${COMP_CWORD} -eq 1 ]]; then
        COMPREPLY=( $(compgen -W "serve run import create set unset default list ls ps show stop rm cp build connect sync launch env logs status completions" -- "$cur") )
        return 0
    fi

    case "$subcmd" in
        run|show|rm|logs|env|cp)
            if [[ ${COMP_CWORD} -eq 2 ]]; then
                COMPREPLY=( $(compgen -W "$(llamad _complete models 2>/dev/null)" -- "$cur") )
            fi ;;
        stop)
            if [[ ${COMP_CWORD} -eq 2 ]]; then
                COMPREPLY=( $(compgen -W "$(llamad _complete running 2>/dev/null)" -- "$cur") )
            fi ;;
        set|unset)
            if [[ ${COMP_CWORD} -eq 2 ]]; then
                COMPREPLY=( $(compgen -W "$(llamad _complete models 2>/dev/null)" -- "$cur") )
            else
                COMPREPLY=( $(compgen -W "$(llamad _complete params 2>/dev/null)" -- "$cur") )
            fi ;;
        default)
            if [[ ${COMP_CWORD} -eq 2 ]]; then
                COMPREPLY=( $(compgen -W "set unset list $(llamad _complete params 2>/dev/null)" -- "$cur") )
            elif [[ ${COMP_CWORD} -eq 3 ]]; then
                COMPREPLY=( $(compgen -W "$(llamad _complete params 2>/dev/null)" -- "$cur") )
            fi ;;
        connect|sync)
            if [[ ${COMP_CWORD} -eq 2 ]]; then
                COMPREPLY=( $(compgen -W "$(llamad _complete clients 2>/dev/null)" -- "$cur") )
            fi ;;
        launch)
            if [[ ${COMP_CWORD} -eq 2 ]]; then
                COMPREPLY=( $(compgen -W "$(llamad _complete clients 2>/dev/null)" -- "$cur") )
            elif [[ ${COMP_CWORD} -eq 3 ]]; then
                COMPREPLY=( $(compgen -W "$(llamad _complete models 2>/dev/null)" -- "$cur") )
            fi ;;
        build)
            if [[ ${COMP_CWORD} -eq 2 ]]; then
                COMPREPLY=( $(compgen -W "ls add default rm" -- "$cur") )
            elif [[ ${COMP_CWORD} -eq 3 ]]; then
                COMPREPLY=( $(compgen -W "$(llamad _complete builds 2>/dev/null)" -- "$cur") )
            fi ;;
    esac
}
complete -F _llamad_complete llamad ollama
"#
}

pub fn fish_completion_script() -> &'static str {
    r#"# Dynamic Fish completion for llamad (and ollama symlink)
for cmd in llamad ollama
    complete -c $cmd -f -n "__fish_use_subcommand" -a "serve run import create set unset default list ls ps show stop rm cp build connect sync launch env logs status completions"
    complete -c $cmd -f -n "__fish_seen_subcommand_from run show set unset rm logs env cp" -a "(llamad _complete models --desc 2>/dev/null)"
    complete -c $cmd -f -n "__fish_seen_subcommand_from stop" -a "(llamad _complete running --desc 2>/dev/null)"
    complete -c $cmd -f -n "__fish_seen_subcommand_from connect sync launch" -a "(llamad _complete clients --desc 2>/dev/null)"
    complete -c $cmd -f -n "__fish_seen_subcommand_from launch" -a "(llamad _complete models --desc 2>/dev/null)"
    complete -c $cmd -f -n "__fish_seen_subcommand_from default" -a "set unset list (llamad _complete params --desc 2>/dev/null)"
    complete -c $cmd -l build -f -a "(llamad _complete builds --desc 2>/dev/null)"
    complete -c $cmd -l offload -f -a "(llamad _complete offloads --desc 2>/dev/null)"
    complete -c $cmd -l model -f -a "(llamad _complete models --desc 2>/dev/null)"
end
"#
}

pub fn install_completions(paths: &Paths, shell_override: Option<&str>) -> Result<()> {
    let home = PathBuf::from(std::env::var("HOME").context("HOME not set")?);
    let shell_env = std::env::var("SHELL").unwrap_or_default();
    let shell = shell_override
        .map(|s| s.to_ascii_lowercase())
        .unwrap_or_else(|| {
            if shell_env.contains("zsh") {
                "zsh".to_string()
            } else if shell_env.contains("fish") {
                "fish".to_string()
            } else {
                "bash".to_string()
            }
        });

    match shell.as_str() {
        "zsh" => {
            let comp_file = paths.config_dir.join("completions.zsh");
            fs::write(&comp_file, zsh_completion_script())?;
            let zshrc = home.join(".zshrc");
            let marker = "# >>> llamad completions >>>";
            let snippet = format!(
                "\n{marker}\n[[ -r \"{}\" ]] && source \"{}\"\n# <<< llamad completions <<<\n",
                comp_file.display(),
                comp_file.display()
            );
            let existing = if zshrc.exists() {
                fs::read_to_string(&zshrc)?
            } else {
                String::new()
            };
            if !existing.contains(marker) {
                fs::write(&zshrc, format!("{existing}{snippet}"))?;
                println!("Added completion source block to {}", zshrc.display());
            }
            println!("Installed Zsh completions -> {}", comp_file.display());
            println!("Run `source ~/.zshrc` (or open a new terminal) to activate Tab autocomplete for `llamad` and `ollama`.");
        }
        "bash" => {
            let comp_file = paths.config_dir.join("completions.bash");
            fs::write(&comp_file, bash_completion_script())?;
            let bashrc = home.join(".bashrc");
            let marker = "# >>> llamad completions >>>";
            let snippet = format!(
                "\n{marker}\n[ -r \"{}\" ] && source \"{}\"\n# <<< llamad completions <<<\n",
                comp_file.display(),
                comp_file.display()
            );
            let existing = if bashrc.exists() {
                fs::read_to_string(&bashrc)?
            } else {
                String::new()
            };
            if !existing.contains(marker) {
                fs::write(&bashrc, format!("{existing}{snippet}"))?;
                println!("Added completion source block to {}", bashrc.display());
            }
            println!("Installed Bash completions -> {}", comp_file.display());
        }
        "fish" => {
            let fish_dir = home.join(".config/fish/completions");
            fs::create_dir_all(&fish_dir)?;
            let comp_file = fish_dir.join("llamad.fish");
            fs::write(&comp_file, fish_completion_script())?;
            println!("Installed Fish completions -> {}", comp_file.display());
        }
        other => bail!("Unsupported shell '{other}'. Expected zsh, bash, or fish."),
    }
    Ok(())
}
