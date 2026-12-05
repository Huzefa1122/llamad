use crate::config::{
    delete_model, list_models, load_model, normalize_model_name, parse_keep_alive, parse_modelfile,
    save_model,
};
use crate::gpu::query_gpus;
use crate::supervisor::Supervisor;
use crate::translate::{
    apply_ollama_options, apply_think_param, convert_ollama_messages,
    openai_json_to_ollama_response, stream_openai_sse_as_ollama_ndjson,
};
use anyhow::Result;
use axum::body::Body;
use axum::extract::{FromRequest, Request, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, head, post};
use axum::{Json, Router};
use bytes::Bytes;

/// Lenient JSON extractor that parses request bodies even when clients omit `Content-Type: application/json`
/// (matching Ollama's Go HTTP server behavior, e.g. plain `curl -d '{...}'`).
struct LenientJson(Value);

impl<S: Send + Sync> FromRequest<S> for LenientJson {
    type Rejection = Response;

    async fn from_request(req: Request, state: &S) -> Result<Self, Self::Rejection> {
        let bytes = Bytes::from_request(req, state)
            .await
            .map_err(|e| err_resp(StatusCode::BAD_REQUEST, format!("failed to read body: {e}")))?;
        if bytes.is_empty() {
            return Ok(LenientJson(json!({})));
        }
        serde_json::from_slice::<Value>(&bytes)
            .map(LenientJson)
            .map_err(|e| err_resp(StatusCode::BAD_REQUEST, format!("invalid JSON: {e}")))
    }
}
use chrono::Utc;
use futures_util::StreamExt;
use serde_json::{Map, Value, json};
use std::sync::Arc;
use std::time::{Duration, Instant};
use tower_http::cors::{Any, CorsLayer};

const VERSION_STR: &str = "0.40.19-llamad";

#[derive(Clone)]
pub struct AppState {
    pub sup: Arc<Supervisor>,
}

pub async fn run_server(sup: Arc<Supervisor>, bind_addr: &str) -> Result<()> {
    sup.spawn_reaper();
    let state = AppState {
        sup: Arc::clone(&sup),
    };

    let cors = CorsLayer::new()
        .allow_origin(Any)
        .allow_methods(Any)
        .allow_headers(Any);

    let app = Router::new()
        // Ollama root & health
        .route("/", get(root_ok))
        .route("/", head(head_ok))
        .route("/health", get(health_ok))
        // Ollama API
        .route("/api/version", get(api_version))
        .route("/api/tags", get(api_tags))
        .route("/api/ps", get(api_ps))
        .route("/api/show", post(api_show))
        .route("/api/chat", post(api_chat))
        .route("/api/generate", post(api_generate))
        .route("/api/embed", post(api_embed))
        .route("/api/embeddings", post(api_embeddings))
        .route("/api/create", post(api_create))
        .route("/api/copy", post(api_copy))
        .route("/api/delete", delete(api_delete))
        // OpenAI-compatible API
        .route("/v1/models", get(v1_models))
        .route("/v1/chat/completions", post(v1_chat_completions))
        .route("/v1/completions", post(v1_completions))
        .route("/v1/embeddings", post(v1_embeddings))
        // OpenAI Responses API (Codex CLI)
        .route("/v1/responses", post(v1_responses))
        .route("/v1/responses/input_tokens", post(v1_responses_input_tokens))
        // Anthropic Messages API (Claude Code)
        .route("/v1/messages", post(v1_messages))
        .route("/v1/messages/count_tokens", post(v1_messages_count_tokens))
        // llamad native control API
        .route("/llamad/status", get(llamad_status))
        .route("/llamad/stop", post(llamad_stop))
        .layer(cors)
        .with_state(state);

    let listener = tokio::net::TcpListener::bind(bind_addr).await?;
    tracing::info!("llamad listening on http://{bind_addr} (Ollama + OpenAI compatible)");

    let sup_shutdown = Arc::clone(&sup);
    axum::serve(listener, app)
        .with_graceful_shutdown(async move {
            shutdown_signal().await;
            tracing::info!("Received shutdown signal; unloading running models...");
            sup_shutdown.unload_all().await;
        })
        .await?;

    Ok(())
}

async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut sig) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            sig.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();

    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}

fn err_resp(status: StatusCode, msg: impl Into<String>) -> Response {
    (status, Json(json!({ "error": msg.into() }))).into_response()
}

async fn root_ok() -> &'static str {
    "Ollama is running"
}

async fn head_ok() -> StatusCode {
    StatusCode::OK
}

async fn health_ok() -> Json<Value> {
    Json(json!({ "status": "ok", "engine": "llamad", "version": VERSION_STR }))
}

async fn api_version() -> Json<Value> {
    Json(json!({ "version": VERSION_STR }))
}

async fn api_tags(State(st): State<AppState>) -> Response {
    let models = match list_models(&st.sup.paths) {
        Ok(m) => m,
        Err(e) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    let cfg = st.sup.load_config().unwrap_or_default();

    let items: Vec<Value> = models
        .into_iter()
        .map(|m| {
            let build_tag = m
                .build
                .clone()
                .unwrap_or_else(|| cfg.default_build.clone());
            json!({
                "name": m.name,
                "model": m.name,
                "modified_at": m.imported_at.to_rfc3339(),
                "size": m.gguf.total_size_bytes,
                "digest": m.gguf.digest,
                "details": {
                    "parent_model": "",
                    "format": "gguf",
                    "family": m.gguf.architecture,
                    "families": [m.gguf.architecture],
                    "parameter_size": m.gguf.parameter_size,
                    "quantization_level": m.gguf.quantization,
                },
                "llamad": {
                    "build": build_tag,
                    "offload": m.offload.to_string(),
                    "model_path": m.model_path,
                }
            })
        })
        .collect();

    Json(json!({ "models": items })).into_response()
}

async fn api_ps(State(st): State<AppState>) -> Response {
    let running = st.sup.ps().await;
    let items: Vec<Value> = running
        .into_iter()
        .map(|r| {
            json!({
                "name": r.name,
                "model": r.model,
                "size": r.size,
                "digest": r.digest,
                "details": {
                    "parent_model": "",
                    "format": "gguf",
                    "family": r.architecture,
                    "families": [r.architecture],
                    "parameter_size": r.parameter_size,
                    "quantization_level": r.quantization,
                },
                "expires_at": r.expires_at.to_rfc3339(),
                "size_vram": r.size_vram,
                "context_length": r.context_length,
                "llamad": {
                    "build": r.build,
                    "offload": r.offload,
                    "pid": r.pid,
                    "port": r.port,
                    "size_ram": r.size_ram,
                    "gpu_percent": r.gpu_percent,
                    "log_path": r.log_path,
                }
            })
        })
        .collect();

    Json(json!({ "models": items })).into_response()
}

async fn api_show(State(st): State<AppState>, LenientJson(body): LenientJson) -> Response {
    let name = body
        .get("model")
        .or_else(|| body.get("name"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if name.is_empty() {
        return err_resp(StatusCode::BAD_REQUEST, "model is required");
    }
    let spec = match load_model(&st.sup.paths, name) {
        Ok(s) => s,
        Err(e) => return err_resp(StatusCode::NOT_FOUND, e.to_string()),
    };
    let cfg = st.sup.load_config().unwrap_or_default();
    let build_tag = spec
        .build
        .clone()
        .unwrap_or_else(|| cfg.default_build.clone());

    let mut caps = vec!["completion"];
    if spec.gguf.has_tools_template {
        caps.push("tools");
    }
    if spec.gguf.has_thinking_template {
        caps.push("thinking");
    }
    if spec.mmproj_path.is_some() {
        caps.push("vision");
    }

    let arch = &spec.gguf.architecture;
    let mut model_info = Map::new();
    model_info.insert("general.architecture".into(), json!(arch));
    model_info.insert("general.parameter_count".into(), json!(spec.gguf.parameter_count));
    if let Some(n) = &spec.gguf.general_name {
        model_info.insert("general.name".into(), json!(n));
    }
    if let Some(c) = spec.gguf.context_length {
        model_info.insert(format!("{arch}.context_length"), json!(c));
    }
    if let Some(b) = spec.gguf.block_count {
        model_info.insert(format!("{arch}.block_count"), json!(b));
    }
    if let Some(e) = spec.gguf.embedding_length {
        model_info.insert(format!("{arch}.embedding_length"), json!(e));
    }
    if let Some(ec) = spec.gguf.expert_count {
        model_info.insert(format!("{arch}.expert_count"), json!(ec));
    }

    let params_str = format_params_summary(&spec);
    let modelfile = format!(
        "# llamad model {}\nFROM {}\nBUILD {}\nOFFLOAD {}\n{}",
        spec.name,
        spec.model_path.display(),
        build_tag,
        spec.offload,
        params_str
    );

    Json(json!({
        "modelfile": modelfile,
        "parameters": params_str,
        "template": if spec.gguf.has_chat_template { "gguf_chat_template" } else { "{{ .Prompt }}" },
        "system": spec.system_prompt.clone().unwrap_or_default(),
        "details": {
            "parent_model": "",
            "format": "gguf",
            "family": spec.gguf.architecture,
            "families": [spec.gguf.architecture],
            "parameter_size": spec.gguf.parameter_size,
            "quantization_level": spec.gguf.quantization,
        },
        "model_info": Value::Object(model_info),
        "capabilities": caps,
        "modified_at": spec.imported_at.to_rfc3339(),
        "llamad": {
            "spec": spec,
            "resolved_build": build_tag,
        }
    }))
    .into_response()
}

fn format_params_summary(spec: &crate::config::ModelSpec) -> String {
    let mut lines = Vec::new();
    let p = &spec.params;
    if let Some(v) = p.ctx_size {
        lines.push(format!("ctx_size {v}"));
    }
    if let Some(v) = p.batch_size {
        lines.push(format!("batch_size {v}"));
    }
    if let Some(v) = p.ubatch_size {
        lines.push(format!("ubatch_size {v}"));
    }
    if let Some(v) = p.threads {
        lines.push(format!("threads {v}"));
    }
    if let Some(v) = p.gpu_layers {
        lines.push(format!("gpu_layers {v}"));
    }
    if let Some(v) = p.temp {
        lines.push(format!("temperature {v}"));
    }
    if let Some(v) = p.top_p {
        lines.push(format!("top_p {v}"));
    }
    if let Some(v) = p.top_k {
        lines.push(format!("top_k {v}"));
    }
    if let Some(v) = p.min_p {
        lines.push(format!("min_p {v}"));
    }
    if !p.extra_args.is_empty() {
        lines.push(format!("extra_args {}", p.extra_args.join(" ")));
    }
    lines.join("\n")
}

async fn api_chat(State(st): State<AppState>, LenientJson(body): LenientJson) -> Response {
    let started_at = Instant::now();
    let model = body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    if model.is_empty() {
        return err_resp(StatusCode::BAD_REQUEST, "model is required");
    }

    let keep_alive_opt = body.get("keep_alive").map(parse_keep_alive);
    let msgs = body
        .get("messages")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();

    // Unload request: keep_alive == 0 and no messages
    if matches!(keep_alive_opt, Some(Some(d)) if d.is_zero()) && msgs.is_empty() {
        let _ = st.sup.unload(&model).await;
        return Json(json!({
            "model": model,
            "created_at": Utc::now().to_rfc3339(),
            "message": { "role": "assistant", "content": "" },
            "done_reason": "unload",
            "done": true,
        }))
        .into_response();
    }

    let ctx_override = body
        .get("options")
        .and_then(|o| o.get("num_ctx"))
        .and_then(|v| v.as_u64());

    let lease = match st.sup.ensure_loaded(&model, keep_alive_opt, ctx_override).await {
        Ok(l) => l,
        Err(e) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };

    // Preload request: empty messages
    if msgs.is_empty() {
        return Json(json!({
            "model": lease.runner.spec.name,
            "created_at": Utc::now().to_rfc3339(),
            "message": { "role": "assistant", "content": "" },
            "done_reason": "load",
            "done": true,
            "load_duration": lease.load_duration_ns,
        }))
        .into_response();
    }

    let stream = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(true);
    let converted = convert_ollama_messages(&msgs, lease.runner.spec.system_prompt.as_deref());

    let mut payload = Map::new();
    payload.insert("model".into(), json!(lease.runner.spec.name));
    payload.insert("messages".into(), Value::Array(converted));
    payload.insert("stream".into(), json!(stream));
    if stream {
        payload.insert("stream_options".into(), json!({ "include_usage": true }));
    }
    if let Some(tools) = body.get("tools") {
        payload.insert("tools".into(), tools.clone());
    }
    if let Some(fmt) = body.get("format") {
        if fmt.as_str() == Some("json") {
            payload.insert("response_format".into(), json!({ "type": "json_object" }));
        } else if fmt.is_object() {
            payload.insert(
                "response_format".into(),
                json!({
                    "type": "json_schema",
                    "json_schema": { "name": "schema", "schema": fmt }
                }),
            );
        }
    }
    apply_ollama_options(&mut payload, body.get("options"), &lease.runner.spec);
    apply_think_param(&mut payload, body.get("think"));

    let url = format!("{}/v1/chat/completions", lease.runner.base_url());
    let resp = match st.sup.http.post(&url).json(&Value::Object(payload)).send().await {
        Ok(r) => r,
        Err(e) => return err_resp(StatusCode::BAD_GATEWAY, format!("llama-server error: {e}")),
    };
    if !resp.status().is_success() {
        let code = resp.status();
        let text = resp.text().await.unwrap_or_default();
        return err_resp(
            StatusCode::from_u16(code.as_u16()).unwrap_or(StatusCode::BAD_GATEWAY),
            text,
        );
    }

    let canonical = lease.runner.spec.name.clone();
    if stream {
        stream_openai_sse_as_ollama_ndjson(resp, lease, canonical, true, started_at)
    } else {
        let load_ns = lease.load_duration_ns;
        match resp.json::<Value>().await {
            Ok(v) => openai_json_to_ollama_response(v, &canonical, true, started_at, load_ns),
            Err(e) => err_resp(StatusCode::BAD_GATEWAY, format!("invalid upstream json: {e}")),
        }
    }
}

async fn api_generate(State(st): State<AppState>, LenientJson(body): LenientJson) -> Response {
    let started_at = Instant::now();
    let model = body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    if model.is_empty() {
        return err_resp(StatusCode::BAD_REQUEST, "model is required");
    }

    let keep_alive_opt = body.get("keep_alive").map(parse_keep_alive);
    let prompt = body.get("prompt").and_then(|v| v.as_str()).unwrap_or("");

    // `ollama stop <model>` sends POST /api/generate {"model": "...", "keep_alive": 0}
    if matches!(keep_alive_opt, Some(Some(d)) if d.is_zero()) && prompt.is_empty() {
        let _ = st.sup.unload(&model).await;
        return Json(json!({
            "model": model,
            "created_at": Utc::now().to_rfc3339(),
            "response": "",
            "done": true,
            "done_reason": "unload",
        }))
        .into_response();
    }

    let ctx_override = body
        .get("options")
        .and_then(|o| o.get("num_ctx"))
        .and_then(|v| v.as_u64());

    let lease = match st.sup.ensure_loaded(&model, keep_alive_opt, ctx_override).await {
        Ok(l) => l,
        Err(e) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };

    if prompt.is_empty() {
        return Json(json!({
            "model": lease.runner.spec.name,
            "created_at": Utc::now().to_rfc3339(),
            "response": "",
            "done": true,
            "done_reason": "load",
            "load_duration": lease.load_duration_ns,
        }))
        .into_response();
    }

    let stream = body.get("stream").and_then(|v| v.as_bool()).unwrap_or(true);
    let raw = body.get("raw").and_then(|v| v.as_bool()).unwrap_or(false);
    let canonical = lease.runner.spec.name.clone();

    if raw {
        // Direct raw completion via llama-server /v1/completions
        let mut payload = Map::new();
        payload.insert("model".into(), json!(canonical));
        payload.insert("prompt".into(), json!(prompt));
        payload.insert("stream".into(), json!(stream));
        apply_ollama_options(&mut payload, body.get("options"), &lease.runner.spec);

        let url = format!("{}/v1/completions", lease.runner.base_url());
        let resp = match st.sup.http.post(&url).json(&Value::Object(payload)).send().await {
            Ok(r) => r,
            Err(e) => return err_resp(StatusCode::BAD_GATEWAY, format!("llama-server error: {e}")),
        };
        if !resp.status().is_success() {
            let text = resp.text().await.unwrap_or_default();
            return err_resp(StatusCode::BAD_GATEWAY, text);
        }
        if !stream {
            let load_ns = lease.load_duration_ns;
            let v: Value = resp.json().await.unwrap_or(json!({}));
            let text = v["choices"][0]["text"].as_str().unwrap_or("");
            return Json(json!({
                "model": canonical,
                "created_at": Utc::now().to_rfc3339(),
                "response": text,
                "done": true,
                "done_reason": "stop",
                "load_duration": load_ns,
                "total_duration": started_at.elapsed().as_nanos() as u64,
            }))
            .into_response();
        }
        // Stream raw completions
        let load_ns = lease.load_duration_ns;
        let byte_stream = resp.bytes_stream();
        let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(64);
        tokio::spawn(async move {
            let _lease = lease;
            let mut upstream = byte_stream;
            let mut buf = String::new();
            while let Some(Ok(bytes)) = upstream.next().await {
                buf.push_str(&String::from_utf8_lossy(&bytes));
                while let Some(pos) = buf.find('\n') {
                    let line = buf[..pos].trim_end_matches('\r').to_string();
                    buf.drain(..=pos);
                    let Some(data) = line.strip_prefix("data:") else {
                        continue;
                    };
                    let data = data.trim();
                    if data == "[DONE]" {
                        let fin = json!({
                            "model": canonical,
                            "created_at": Utc::now().to_rfc3339(),
                            "response": "",
                            "done": true,
                            "done_reason": "stop",
                            "load_duration": load_ns,
                            "total_duration": started_at.elapsed().as_nanos() as u64,
                        });
                        let _ = tx.send(Ok(Bytes::from(fin.to_string() + "\n"))).await;
                        return;
                    }
                    if let Ok(v) = serde_json::from_str::<Value>(data) {
                        if let Some(text) = v["choices"][0]["text"].as_str() {
                            if !text.is_empty() {
                                let c = json!({
                                    "model": canonical,
                                    "created_at": Utc::now().to_rfc3339(),
                                    "response": text,
                                    "done": false,
                                });
                                if tx.send(Ok(Bytes::from(c.to_string() + "\n"))).await.is_err() {
                                    return;
                                }
                            }
                        }
                    }
                }
            }
        });
        let mut r = Response::new(Body::from_stream(
            tokio_stream::wrappers::ReceiverStream::new(rx),
        ));
        r.headers_mut().insert(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/x-ndjson"),
        );
        return r;
    }

    // Normal templated generate -> wrap as chat message so Jinja chat templates apply cleanly
    let mut msgs = Vec::new();
    let sys = body
        .get("system")
        .and_then(|v| v.as_str())
        .or(lease.runner.spec.system_prompt.as_deref());
    if let Some(s) = sys {
        if !s.is_empty() {
            msgs.push(json!({ "role": "system", "content": s }));
        }
    }
    let mut user_msg = json!({ "role": "user", "content": prompt });
    if let Some(imgs) = body.get("images") {
        user_msg["images"] = imgs.clone();
    }
    msgs.push(user_msg);
    let converted = convert_ollama_messages(&msgs, None);

    let mut payload = Map::new();
    payload.insert("model".into(), json!(canonical));
    payload.insert("messages".into(), Value::Array(converted));
    payload.insert("stream".into(), json!(stream));
    if stream {
        payload.insert("stream_options".into(), json!({ "include_usage": true }));
    }
    apply_ollama_options(&mut payload, body.get("options"), &lease.runner.spec);
    apply_think_param(&mut payload, body.get("think"));

    let url = format!("{}/v1/chat/completions", lease.runner.base_url());
    let resp = match st.sup.http.post(&url).json(&Value::Object(payload)).send().await {
        Ok(r) => r,
        Err(e) => return err_resp(StatusCode::BAD_GATEWAY, format!("llama-server error: {e}")),
    };
    if !resp.status().is_success() {
        let text = resp.text().await.unwrap_or_default();
        return err_resp(StatusCode::BAD_GATEWAY, text);
    }

    if stream {
        stream_openai_sse_as_ollama_ndjson(resp, lease, canonical, false, started_at)
    } else {
        let load_ns = lease.load_duration_ns;
        match resp.json::<Value>().await {
            Ok(v) => openai_json_to_ollama_response(v, &canonical, false, started_at, load_ns),
            Err(e) => err_resp(StatusCode::BAD_GATEWAY, format!("invalid upstream json: {e}")),
        }
    }
}

async fn api_embed(State(st): State<AppState>, LenientJson(body): LenientJson) -> Response {
    let model = body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let Some(input) = body.get("input") else {
        return err_resp(StatusCode::BAD_REQUEST, "input is required");
    };
    let lease = match st.sup.ensure_loaded(&model, None, None).await {
        Ok(l) => l,
        Err(e) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    let url = format!("{}/v1/embeddings", lease.runner.base_url());
    let resp = match st
        .sup
        .http
        .post(&url)
        .json(&json!({ "model": lease.runner.spec.name, "input": input }))
        .send()
        .await
    {
        Ok(r) => r,
        Err(e) => return err_resp(StatusCode::BAD_GATEWAY, e.to_string()),
    };
    let v: Value = resp.json().await.unwrap_or(json!({}));
    let embeddings: Vec<Value> = v["data"]
        .as_array()
        .map(|arr| arr.iter().filter_map(|d| d.get("embedding").cloned()).collect())
        .unwrap_or_default();
    Json(json!({
        "model": lease.runner.spec.name,
        "embeddings": embeddings,
    }))
    .into_response()
}

async fn api_embeddings(State(st): State<AppState>, LenientJson(body): LenientJson) -> Response {
    let model = body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let prompt = body.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
    let lease = match st.sup.ensure_loaded(&model, None, None).await {
        Ok(l) => l,
        Err(e) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    let url = format!("{}/v1/embeddings", lease.runner.base_url());
    let resp = match st
        .sup
        .http
        .post(&url)
        .json(&json!({ "model": lease.runner.spec.name, "input": prompt }))
        .send()
        .await
    {
        Ok(r) => r,
        Err(e) => return err_resp(StatusCode::BAD_GATEWAY, e.to_string()),
    };
    let v: Value = resp.json().await.unwrap_or(json!({}));
    let emb = v["data"][0]["embedding"].clone();
    Json(json!({ "embedding": emb })).into_response()
}

async fn api_create(State(st): State<AppState>, LenientJson(body): LenientJson) -> Response {
    let name = body
        .get("model")
        .or_else(|| body.get("name"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if name.is_empty() {
        return err_resp(StatusCode::BAD_REQUEST, "model name is required");
    }
    let modelfile = if let Some(mf) = body.get("modelfile").and_then(|v| v.as_str()) {
        mf.to_string()
    } else if let Some(from) = body.get("from").and_then(|v| v.as_str()) {
        format!("FROM {from}\n")
    } else {
        return err_resp(StatusCode::BAD_REQUEST, "modelfile or from is required");
    };

    match parse_modelfile(name, &modelfile, None).and_then(|spec| save_model(&st.sup.paths, &spec)) {
        Ok(_) => Json(json!({ "status": "success" })).into_response(),
        Err(e) => err_resp(StatusCode::BAD_REQUEST, e.to_string()),
    }
}

async fn api_copy(State(st): State<AppState>, LenientJson(body): LenientJson) -> Response {
    let src = body.get("source").and_then(|v| v.as_str()).unwrap_or("");
    let dst = body
        .get("destination")
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if src.is_empty() || dst.is_empty() {
        return err_resp(StatusCode::BAD_REQUEST, "source and destination required");
    }
    let mut spec = match load_model(&st.sup.paths, src) {
        Ok(s) => s,
        Err(e) => return err_resp(StatusCode::NOT_FOUND, e.to_string()),
    };
    spec.name = normalize_model_name(dst);
    spec.imported_at = Utc::now();
    match save_model(&st.sup.paths, &spec) {
        Ok(_) => StatusCode::OK.into_response(),
        Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    }
}

async fn api_delete(State(st): State<AppState>, LenientJson(body): LenientJson) -> Response {
    let name = body
        .get("model")
        .or_else(|| body.get("name"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    if name.is_empty() {
        return err_resp(StatusCode::BAD_REQUEST, "model is required");
    }
    let _ = st.sup.unload(name).await;
    match delete_model(&st.sup.paths, name) {
        Ok(_) => StatusCode::OK.into_response(),
        Err(e) => err_resp(StatusCode::NOT_FOUND, e.to_string()),
    }
}

// ----- OpenAI-compatible /v1/* endpoints -----

async fn v1_models(State(st): State<AppState>) -> Response {
    let models = match list_models(&st.sup.paths) {
        Ok(m) => m,
        Err(e) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    let data: Vec<Value> = models
        .into_iter()
        .map(|m| {
            json!({
                "id": m.name,
                "object": "model",
                "created": m.imported_at.timestamp(),
                "owned_by": "llamad",
            })
        })
        .collect();
    Json(json!({ "object": "list", "data": data })).into_response()
}

async fn v1_chat_completions(State(st): State<AppState>, LenientJson(body): LenientJson) -> Response {
    proxy_openai_endpoint(st, body, "/v1/chat/completions", false).await
}

async fn v1_completions(State(st): State<AppState>, LenientJson(body): LenientJson) -> Response {
    proxy_openai_endpoint(st, body, "/v1/completions", false).await
}

async fn v1_embeddings(State(st): State<AppState>, LenientJson(body): LenientJson) -> Response {
    proxy_openai_endpoint(st, body, "/v1/embeddings", false).await
}

async fn v1_responses(State(st): State<AppState>, LenientJson(body): LenientJson) -> Response {
    proxy_openai_endpoint(st, body, "/v1/responses", true).await
}

async fn v1_responses_input_tokens(State(st): State<AppState>, LenientJson(body): LenientJson) -> Response {
    proxy_openai_endpoint(st, body, "/v1/responses/input_tokens", true).await
}

async fn v1_messages(State(st): State<AppState>, LenientJson(body): LenientJson) -> Response {
    proxy_openai_endpoint(st, body, "/v1/messages", true).await
}

async fn v1_messages_count_tokens(State(st): State<AppState>, LenientJson(body): LenientJson) -> Response {
    proxy_openai_endpoint(st, body, "/v1/messages/count_tokens", true).await
}

async fn proxy_openai_endpoint(
    st: AppState,
    mut body: Value,
    path: &str,
    fallback_to_loaded: bool,
) -> Response {
    let raw_model = body
        .get("model")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    // Strip optional provider prefix like "llamad/inkling-2-mini" or "openai/inkling-2-mini"
    let stripped = raw_model
        .strip_prefix("llamad/")
        .or_else(|| raw_model.strip_prefix("ollama/"))
        .or_else(|| raw_model.strip_prefix("openai/"))
        .unwrap_or(&raw_model);

    let model = if !stripped.is_empty() && load_model(&st.sup.paths, stripped).is_ok() {
        stripped.to_string()
    } else if fallback_to_loaded {
        // Agentic CLIs (like Claude Code's background Haiku title/compaction calls) may pass
        // a hardcoded cloud model name; route seamlessly to the currently active local model.
        let running = st.sup.ps().await;
        if let Some(active) = running.first() {
            active.name.clone()
        } else if let Ok(all) = list_models(&st.sup.paths) {
            if let Some(first) = all.first() {
                first.name.clone()
            } else {
                return err_resp(StatusCode::NOT_FOUND, "No models imported in llamad");
            }
        } else {
            return err_resp(StatusCode::BAD_REQUEST, "model is required");
        }
    } else if stripped.is_empty() {
        return err_resp(StatusCode::BAD_REQUEST, "model is required");
    } else {
        stripped.to_string()
    };

    let lease = match st.sup.ensure_loaded(&model, None, None).await {
        Ok(l) => l,
        Err(e) => return err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
    };
    body["model"] = json!(lease.runner.spec.name);

    let url = format!("{}{path}", lease.runner.base_url());
    let resp = match st.sup.http.post(&url).json(&body).send().await {
        Ok(r) => r,
        Err(e) => return err_resp(StatusCode::BAD_GATEWAY, format!("llama-server error: {e}")),
    };

    let status = StatusCode::from_u16(resp.status().as_u16()).unwrap_or(StatusCode::OK);
    let content_type = resp
        .headers()
        .get(header::CONTENT_TYPE)
        .cloned()
        .unwrap_or_else(|| HeaderValue::from_static("application/json"));

    let mut upstream = resp.bytes_stream();
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(64);
    tokio::spawn(async move {
        let _lease = lease;
        while let Some(item) = upstream.next().await {
            match item {
                Ok(b) => {
                    if tx.send(Ok(b)).await.is_err() {
                        break;
                    }
                }
                Err(e) => {
                    let _ = tx.send(Err(std::io::Error::other(e.to_string()))).await;
                    break;
                }
            }
        }
    });

    let mut out = Response::new(Body::from_stream(
        tokio_stream::wrappers::ReceiverStream::new(rx),
    ));
    *out.status_mut() = status;
    out.headers_mut().insert(header::CONTENT_TYPE, content_type);
    out
}

// ----- llamad native status/stop -----

async fn llamad_status(State(st): State<AppState>) -> Response {
    let cfg = st.sup.load_config().unwrap_or_default();
    let gpus = query_gpus();
    let running = st.sup.ps().await;
    let models_count = list_models(&st.sup.paths).map(|m| m.len()).unwrap_or(0);
    Json(json!({
        "version": VERSION_STR,
        "host": cfg.host,
        "default_build": cfg.default_build,
        "max_loaded_models": cfg.max_loaded_models,
        "models_count": models_count,
        "gpus": gpus,
        "builds": cfg.builds,
        "running": running,
    }))
    .into_response()
}

async fn llamad_stop(State(st): State<AppState>, LenientJson(body): LenientJson) -> Response {
    if let Some(model) = body.get("model").and_then(|v| v.as_str()) {
        match st.sup.unload(model).await {
            Ok(stopped) => Json(json!({ "stopped": stopped, "model": model })).into_response(),
            Err(e) => err_resp(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()),
        }
    } else {
        st.sup.unload_all().await;
        Json(json!({ "stopped": "all" })).into_response()
    }
}

pub fn _keep_alive_zero() -> Duration {
    Duration::ZERO
}
