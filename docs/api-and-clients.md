# HTTP API, Agentic CLIs & Chat REPL

By default `llamad serve` listens on `0.0.0.0:11434`. All routes share the same single supervisor, model registry, and hot-reload lifecycle.

## HTTP Routes (`src/server.rs`)

### Health & Daemon Control
| Method & Path | Purpose |
|---|---|
| `GET /`, `HEAD /` | Ollama-compatible root liveness check |
| `GET /health` | Daemon health check |
| `GET /llamad/status` | Daemon state, active model, and runtime metadata |
| `POST /llamad/stop` | Unload running model(s) |

### Ollama-Compatible API
| Method & Path | Purpose |
|---|---|
| `GET /api/version` | Reported API version |
| `GET /api/tags` | List imported models |
| `GET /api/ps` | Active model(s) with real `nvidia-smi` VRAM and `/proc` RSS |
| `POST /api/show` | Model metadata and parameters |
| `POST /api/chat` | Streaming / non-streaming chat completion |
| `POST /api/generate` | Streaming / non-streaming text generation |
| `POST /api/embed`, `POST /api/embeddings` | Embeddings |
| `POST /api/create` | Create/register model entry |
| `POST /api/copy` | Alias model spec |
| `DELETE /api/delete` | Remove model spec from registry |

### OpenAI-Compatible API
| Method & Path | Purpose |
|---|---|
| `GET /v1/models` | List imported models |
| `POST /v1/chat/completions` | Chat completions (streaming SSE + JSON + tool calls) |
| `POST /v1/completions` | Text completions |
| `POST /v1/embeddings` | Embeddings |

### OpenAI Responses API (Codex CLI)
| Method & Path | Purpose |
|---|---|
| `POST /v1/responses` | Responses API translation layer |
| `POST /v1/responses/input_tokens` | Input token count endpoint |

### Anthropic Messages API (Claude Code)
| Method & Path | Purpose |
|---|---|
| `POST /v1/messages` | Anthropic Messages API translation layer |
| `POST /v1/messages/count_tokens` | Token count endpoint |

## Connecting Agentic CLIs

### Persistent config sync (`llamad connect`)

```bash
llamad connect all
llamad connect opencode
llamad connect pi
llamad connect codex
llamad connect claude
llamad connect goose
llamad connect aider
```

`all` auto-detects installed CLIs (`opencode`, `pi`, `codex`, `claude`, `goose`) and backs up modified config files once before writing. Additional supported target names accepted by the CLI: `crush`, `continue`.

Options: `--model <name>` sets a default model; `--set-default` also switches that CLI's default provider/model to `llamad`.

### Ephemeral launch (`llamad launch`)

Runs a CLI pre-wired to `llamad` without editing its config files:

```bash
llamad launch claude <model> -- <extra-args...>
llamad launch codex <model>
llamad launch opencode <model>
llamad launch pi <model>
llamad launch aider <model>
llamad launch goose <model>
```

### Shell environment (`llamad env`)

```bash
eval "$(llamad env <model>)"
```

Exports `LLAMAD_HOST` and standard OpenAI/Anthropic/Ollama client variables into the current shell.

## Interactive Chat REPL (`llamad run <model>`)

Start an interactive session (or pass a one-shot prompt as the second argument):

```bash
llamad run qwen4-35b --verbose
llamad run qwen4-35b "Explain Raft leader election in two sentences." --no-think
```

Useful flags: `--verbose`, `--think`, `--no-think`, `--hide-think`, `--keep-alive <dur>`, `--ctx <tokens>`, `--system <prompt>`.

Multiline input is supported with `"""` delimiters.

### Slash Commands

| Command | Action |
|---|---|
| `/load <model>` | Switch active model (Tab-completes registered names) |
| `/show info\|parameters` | Display model info or active parameters |
| `/set parameter\|default ...` | Adjust session or default parameters |
| `/save` | Save session changes |
| `/ps` | Show running models and VRAM/RSS |
| `/clear` | Clear conversation history |
| `/help` | Show REPL help |
| `/bye` | Exit chat |

## Shell Tab Completions

```bash
llamad completion install   # auto-detects zsh, bash, or fish
llamad completion zsh
llamad completion bash
llamad completion fish
```

Completions dynamically query registered model names and build tags.
