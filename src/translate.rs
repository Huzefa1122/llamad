use crate::config::ModelSpec;
use crate::supervisor::ModelLease;
use axum::body::Body;
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use bytes::Bytes;
use chrono::Utc;
use futures_util::StreamExt;
use serde_json::{Map, Value, json};
use std::time::Instant;

/// Convert Ollama `options` JSON object into llama-server /v1/chat/completions payload fields.
pub fn apply_ollama_options(dst: &mut Map<String, Value>, options: Option<&Value>, spec: &ModelSpec) {
    // Seed defaults from model spec if not already set in options
    let opt = options.and_then(|v| v.as_object());

    let get_f = |k: &str| opt.and_then(|o| o.get(k)).and_then(|v| v.as_f64());
    let get_i = |k: &str| opt.and_then(|o| o.get(k)).and_then(|v| v.as_i64());

    if let Some(v) = get_f("temperature").or_else(|| spec.params.temp.map(|x| x as f64)) {
        dst.insert("temperature".into(), json!(v));
    }
    if let Some(v) = get_f("top_p").or_else(|| spec.params.top_p.map(|x| x as f64)) {
        dst.insert("top_p".into(), json!(v));
    }
    if let Some(v) = get_i("top_k").or_else(|| spec.params.top_k.map(|x| x as i64)) {
        dst.insert("top_k".into(), json!(v));
    }
    if let Some(v) = get_f("min_p").or_else(|| spec.params.min_p.map(|x| x as f64)) {
        dst.insert("min_p".into(), json!(v));
    }
    if let Some(v) = get_f("typical_p").or_else(|| spec.params.typical_p.map(|x| x as f64)) {
        dst.insert("typical_p".into(), json!(v));
    }
    if let Some(v) = get_f("repeat_penalty").or_else(|| spec.params.repeat_penalty.map(|x| x as f64)) {
        dst.insert("repeat_penalty".into(), json!(v));
    }
    if let Some(v) = get_i("repeat_last_n").or_else(|| spec.params.repeat_last_n.map(|x| x as i64)) {
        dst.insert("repeat_last_n".into(), json!(v));
    }
    if let Some(v) = get_f("presence_penalty").or_else(|| spec.params.presence_penalty.map(|x| x as f64)) {
        dst.insert("presence_penalty".into(), json!(v));
    }
    if let Some(v) = get_f("frequency_penalty").or_else(|| spec.params.frequency_penalty.map(|x| x as f64)) {
        dst.insert("frequency_penalty".into(), json!(v));
    }
    if let Some(v) = get_i("seed").or(spec.params.seed) {
        dst.insert("seed".into(), json!(v));
    }
    if let Some(v) = get_i("num_predict") {
        if v >= 0 {
            dst.insert("max_tokens".into(), json!(v));
        }
    }
    if let Some(stop) = opt.and_then(|o| o.get("stop")) {
        dst.insert("stop".into(), stop.clone());
    } else if !spec.params.stop.is_empty() {
        dst.insert("stop".into(), json!(spec.params.stop));
    }
}

/// Apply Ollama `think` parameter (bool or string effort level) to llama-server payload.
pub fn apply_think_param(dst: &mut Map<String, Value>, think: Option<&Value>) {
    let Some(t) = think else {
        return;
    };
    if let Some(b) = t.as_bool() {
        if !b {
            dst.insert("reasoning_budget".into(), json!(0));
            dst.insert(
                "chat_template_kwargs".into(),
                json!({ "enable_thinking": false }),
            );
        }
    } else if let Some(s) = t.as_str() {
        match s.to_ascii_lowercase().as_str() {
            "false" | "off" | "none" => {
                dst.insert("reasoning_budget".into(), json!(0));
                dst.insert(
                    "chat_template_kwargs".into(),
                    json!({ "enable_thinking": false }),
                );
            }
            level => {
                dst.insert("reasoning_effort".into(), json!(level));
            }
        }
    }
}

/// Convert Ollama `messages` array into OpenAI `messages` array (preserving system, tools, tool_calls, images).
pub fn convert_ollama_messages(msgs: &[Value], default_system: Option<&str>) -> Vec<Value> {
    let mut out = Vec::new();
    let has_system = msgs
        .first()
        .and_then(|m| m.get("role"))
        .and_then(|r| r.as_str())
        == Some("system");
    if !has_system {
        if let Some(sys) = default_system {
            if !sys.is_empty() {
                out.push(json!({ "role": "system", "content": sys }));
            }
        }
    }

    for m in msgs {
        let Some(obj) = m.as_object() else {
            continue;
        };
        let role = obj
            .get("role")
            .and_then(|r| r.as_str())
            .unwrap_or("user");
        let content_str = obj
            .get("content")
            .and_then(|c| c.as_str())
            .unwrap_or("");

        let mut new_msg = Map::new();
        new_msg.insert("role".into(), json!(role));

        // Handle multimodal images attached to an Ollama message
        if let Some(images) = obj.get("images").and_then(|v| v.as_array()) {
            if !images.is_empty() {
                let mut parts = Vec::new();
                if !content_str.is_empty() {
                    parts.push(json!({ "type": "text", "text": content_str }));
                }
                for img in images {
                    if let Some(b64) = img.as_str() {
                        let url = if b64.starts_with("data:") {
                            b64.to_string()
                        } else {
                            format!("data:image/jpeg;base64,{b64}")
                        };
                        parts.push(json!({
                            "type": "image_url",
                            "image_url": { "url": url }
                        }));
                    }
                }
                new_msg.insert("content".into(), Value::Array(parts));
            } else {
                new_msg.insert("content".into(), json!(content_str));
            }
        } else {
            new_msg.insert("content".into(), json!(content_str));
        }

        if let Some(tc) = obj.get("tool_calls") {
            new_msg.insert("tool_calls".into(), convert_ollama_tool_calls_to_openai(tc));
        }
        if let Some(name) = obj.get("tool_name").or_else(|| obj.get("name")) {
            new_msg.insert("name".into(), name.clone());
        }
        if let Some(id) = obj.get("tool_call_id") {
            new_msg.insert("tool_call_id".into(), id.clone());
        }
        out.push(Value::Object(new_msg));
    }
    out
}

fn convert_ollama_tool_calls_to_openai(tc: &Value) -> Value {
    let Some(arr) = tc.as_array() else {
        return tc.clone();
    };
    let mapped: Vec<Value> = arr
        .iter()
        .enumerate()
        .map(|(i, item)| {
            let func = item.get("function").cloned().unwrap_or(json!({}));
            let mut fobj = func.as_object().cloned().unwrap_or_default();
            if let Some(args) = fobj.get("arguments") {
                if !args.is_string() {
                    fobj.insert("arguments".into(), json!(args.to_string()));
                }
            }
            let id = item
                .get("id")
                .and_then(|v| v.as_str())
                .map(|s| s.to_string())
                .unwrap_or_else(|| format!("call_{i}"));
            json!({
                "id": id,
                "type": "function",
                "function": Value::Object(fobj),
            })
        })
        .collect();
    Value::Array(mapped)
}

fn convert_openai_tool_calls_to_ollama(tc: &Value) -> Value {
    let Some(arr) = tc.as_array() else {
        return tc.clone();
    };
    let mapped: Vec<Value> = arr
        .iter()
        .map(|item| {
            let func = item.get("function").and_then(|v| v.as_object());
            let name = func
                .and_then(|f| f.get("name"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let args_val = func
                .and_then(|f| f.get("arguments"))
                .map(|a| {
                    if let Some(s) = a.as_str() {
                        serde_json::from_str::<Value>(s).unwrap_or_else(|_| json!({ "raw": s }))
                    } else {
                        a.clone()
                    }
                })
                .unwrap_or_else(|| json!({}));
            json!({
                "function": {
                    "name": name,
                    "arguments": args_val
                }
            })
        })
        .collect();
    Value::Array(mapped)
}

#[derive(Default)]
struct Timings {
    prompt_eval_count: u64,
    prompt_eval_duration_ns: u64,
    eval_count: u64,
    eval_duration_ns: u64,
}

fn extract_timings(v: &Value, dst: &mut Timings) {
    if let Some(t) = v.get("timings").and_then(|x| x.as_object()) {
        if let Some(n) = t.get("prompt_n").and_then(|x| x.as_u64()) {
            dst.prompt_eval_count = n;
        }
        if let Some(ms) = t.get("prompt_ms").and_then(|x| x.as_f64()) {
            dst.prompt_eval_duration_ns = (ms * 1_000_000.0) as u64;
        }
        if let Some(n) = t.get("predicted_n").and_then(|x| x.as_u64()) {
            dst.eval_count = n;
        }
        if let Some(ms) = t.get("predicted_ms").and_then(|x| x.as_f64()) {
            dst.eval_duration_ns = (ms * 1_000_000.0) as u64;
        }
    }
    if let Some(u) = v.get("usage").and_then(|x| x.as_object()) {
        if dst.prompt_eval_count == 0 {
            if let Some(n) = u.get("prompt_tokens").and_then(|x| x.as_u64()) {
                dst.prompt_eval_count = n;
            }
        }
        if dst.eval_count == 0 {
            if let Some(n) = u.get("completion_tokens").and_then(|x| x.as_u64()) {
                dst.eval_count = n;
            }
        }
    }
}

/// Stream a llama-server OpenAI SSE response as Ollama NDJSON (works for both /api/chat and /api/generate).
pub fn stream_openai_sse_as_ollama_ndjson(
    resp: reqwest::Response,
    lease: ModelLease,
    model_name: String,
    is_chat: bool,
    started_at: Instant,
) -> Response {
    let load_ns = lease.load_duration_ns;
    let byte_stream = resp.bytes_stream();

    let ndjson_stream = async_stream(byte_stream, lease, model_name, is_chat, started_at, load_ns);
    let mut response = Response::new(Body::from_stream(ndjson_stream));
    *response.status_mut() = StatusCode::OK;
    response.headers_mut().insert(
        header::CONTENT_TYPE,
        HeaderValue::from_static("application/x-ndjson"),
    );
    response
}

fn async_stream(
    mut upstream: impl futures_util::Stream<Item = Result<Bytes, reqwest::Error>> + Unpin + Send + 'static,
    lease: ModelLease,
    model_name: String,
    is_chat: bool,
    started_at: Instant,
    load_ns: u64,
) -> impl futures_util::Stream<Item = Result<Bytes, std::io::Error>> + Send + 'static {
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Bytes, std::io::Error>>(64);

    tokio::spawn(async move {
        // Keep lease alive for the full lifetime of the stream!
        let _lease = lease;
        let mut buf = String::new();
        let mut timings = Timings::default();
        let mut done_reason = "stop".to_string();
        let mut tool_acc: Map<String, Value> = Map::new();
        let mut emitted_done = false;

        while let Some(chunk) = upstream.next().await {
            let bytes = match chunk {
                Ok(b) => b,
                Err(e) => {
                    let err_line = json!({ "error": format!("upstream stream error: {e}") }).to_string() + "\n";
                    let _ = tx.send(Ok(Bytes::from(err_line))).await;
                    return;
                }
            };
            buf.push_str(&String::from_utf8_lossy(&bytes));

            while let Some(pos) = buf.find('\n') {
                let line = buf[..pos].trim_end_matches('\r').to_string();
                buf.drain(..=pos);

                let Some(data) = line.strip_prefix("data:") else {
                    continue;
                };
                let data = data.trim();
                if data.is_empty() {
                    continue;
                }
                if data == "[DONE]" {
                    if !emitted_done {
                        emitted_done = true;
                        let final_obj = build_final_chunk(
                            &model_name,
                            is_chat,
                            &done_reason,
                            &timings,
                            started_at,
                            load_ns,
                            &tool_acc,
                        );
                        let _ = tx
                            .send(Ok(Bytes::from(final_obj.to_string() + "\n")))
                            .await;
                    }
                    continue;
                }

                let Ok(val) = serde_json::from_str::<Value>(data) else {
                    continue;
                };
                extract_timings(&val, &mut timings);

                if let Some(choice) = val
                    .get("choices")
                    .and_then(|c| c.as_array())
                    .and_then(|a| a.first())
                {
                    if let Some(fr) = choice.get("finish_reason").and_then(|v| v.as_str()) {
                        done_reason = fr.to_string();
                    }
                    if let Some(delta) = choice.get("delta").and_then(|d| d.as_object()) {
                        let content = delta
                            .get("content")
                            .and_then(|v| v.as_str())
                            .unwrap_or("");
                        let thinking = delta
                            .get("reasoning_content")
                            .or_else(|| delta.get("reasoning"))
                            .and_then(|v| v.as_str())
                            .unwrap_or("");

                        // Accumulate streamed tool_calls deltas
                        if let Some(tcs) = delta.get("tool_calls").and_then(|v| v.as_array()) {
                            for tc in tcs {
                                let idx = tc
                                    .get("index")
                                    .and_then(|v| v.as_u64())
                                    .unwrap_or(0)
                                    .to_string();
                                let entry = tool_acc.entry(idx).or_insert_with(|| {
                                    json!({
                                        "id": "",
                                        "type": "function",
                                        "function": { "name": "", "arguments": "" }
                                    })
                                });
                                if let Some(id) = tc.get("id").and_then(|v| v.as_str()) {
                                    entry["id"] = json!(id);
                                }
                                if let Some(f) = tc.get("function").and_then(|v| v.as_object()) {
                                    if let Some(n) = f.get("name").and_then(|v| v.as_str()) {
                                        let cur = entry["function"]["name"]
                                            .as_str()
                                            .unwrap_or("")
                                            .to_string();
                                        entry["function"]["name"] = json!(format!("{cur}{n}"));
                                    }
                                    if let Some(a) = f.get("arguments").and_then(|v| v.as_str()) {
                                        let cur = entry["function"]["arguments"]
                                            .as_str()
                                            .unwrap_or("")
                                            .to_string();
                                        entry["function"]["arguments"] = json!(format!("{cur}{a}"));
                                    }
                                }
                            }
                        }

                        if !content.is_empty() || !thinking.is_empty() {
                            let now = Utc::now().to_rfc3339();
                            let chunk_json = if is_chat {
                                let mut msg = Map::new();
                                msg.insert("role".into(), json!("assistant"));
                                msg.insert("content".into(), json!(content));
                                if !thinking.is_empty() {
                                    msg.insert("thinking".into(), json!(thinking));
                                }
                                json!({
                                    "model": model_name,
                                    "created_at": now,
                                    "message": Value::Object(msg),
                                    "done": false,
                                })
                            } else {
                                let mut obj = Map::new();
                                obj.insert("model".into(), json!(model_name));
                                obj.insert("created_at".into(), json!(now));
                                obj.insert("response".into(), json!(content));
                                if !thinking.is_empty() {
                                    obj.insert("thinking".into(), json!(thinking));
                                }
                                obj.insert("done".into(), json!(false));
                                Value::Object(obj)
                            };
                            if tx
                                .send(Ok(Bytes::from(chunk_json.to_string() + "\n")))
                                .await
                                .is_err()
                            {
                                return;
                            }
                        }
                    }
                }
            }
        }

        if !emitted_done {
            let final_obj = build_final_chunk(
                &model_name,
                is_chat,
                &done_reason,
                &timings,
                started_at,
                load_ns,
                &tool_acc,
            );
            let _ = tx
                .send(Ok(Bytes::from(final_obj.to_string() + "\n")))
                .await;
        }
    });

    tokio_stream::wrappers::ReceiverStream::new(rx)
}

fn build_final_chunk(
    model_name: &str,
    is_chat: bool,
    done_reason: &str,
    timings: &Timings,
    started_at: Instant,
    load_ns: u64,
    tool_acc: &Map<String, Value>,
) -> Value {
    let total_ns = started_at.elapsed().as_nanos() as u64;
    let now = Utc::now().to_rfc3339();

    let mut obj = Map::new();
    obj.insert("model".into(), json!(model_name));
    obj.insert("created_at".into(), json!(now));

    if is_chat {
        let mut msg = Map::new();
        msg.insert("role".into(), json!("assistant"));
        msg.insert("content".into(), json!(""));
        if !tool_acc.is_empty() {
            let raw_tcs: Vec<Value> = tool_acc.values().cloned().collect();
            msg.insert(
                "tool_calls".into(),
                convert_openai_tool_calls_to_ollama(&Value::Array(raw_tcs)),
            );
        }
        obj.insert("message".into(), Value::Object(msg));
    } else {
        obj.insert("response".into(), json!(""));
    }

    obj.insert("done".into(), json!(true));
    obj.insert("done_reason".into(), json!(done_reason));
    obj.insert("total_duration".into(), json!(total_ns));
    obj.insert("load_duration".into(), json!(load_ns));
    obj.insert("prompt_eval_count".into(), json!(timings.prompt_eval_count));
    obj.insert(
        "prompt_eval_duration".into(),
        json!(timings.prompt_eval_duration_ns),
    );
    obj.insert("eval_count".into(), json!(timings.eval_count));
    obj.insert("eval_duration".into(), json!(timings.eval_duration_ns));

    Value::Object(obj)
}

/// Convert a non-streaming llama-server OpenAI JSON response into an Ollama JSON response.
pub fn openai_json_to_ollama_response(
    val: Value,
    model_name: &str,
    is_chat: bool,
    started_at: Instant,
    load_ns: u64,
) -> Response {
    let mut timings = Timings::default();
    extract_timings(&val, &mut timings);

    let choice = val
        .get("choices")
        .and_then(|c| c.as_array())
        .and_then(|a| a.first());
    let done_reason = choice
        .and_then(|c| c.get("finish_reason"))
        .and_then(|v| v.as_str())
        .unwrap_or("stop");
    let msg = choice.and_then(|c| c.get("message"));
    let content = msg
        .and_then(|m| m.get("content"))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let thinking = msg
        .and_then(|m| m.get("reasoning_content").or_else(|| m.get("reasoning")))
        .and_then(|v| v.as_str())
        .unwrap_or("");
    let tool_calls = msg.and_then(|m| m.get("tool_calls"));

    let total_ns = started_at.elapsed().as_nanos() as u64;
    let now = Utc::now().to_rfc3339();

    let mut obj = Map::new();
    obj.insert("model".into(), json!(model_name));
    obj.insert("created_at".into(), json!(now));

    if is_chat {
        let mut m = Map::new();
        m.insert("role".into(), json!("assistant"));
        m.insert("content".into(), json!(content));
        if !thinking.is_empty() {
            m.insert("thinking".into(), json!(thinking));
        }
        if let Some(tc) = tool_calls {
            if tc.as_array().map(|a| !a.is_empty()).unwrap_or(false) {
                m.insert("tool_calls".into(), convert_openai_tool_calls_to_ollama(tc));
            }
        }
        obj.insert("message".into(), Value::Object(m));
    } else {
        obj.insert("response".into(), json!(content));
        if !thinking.is_empty() {
            obj.insert("thinking".into(), json!(thinking));
        }
    }

    obj.insert("done".into(), json!(true));
    obj.insert("done_reason".into(), json!(done_reason));
    obj.insert("total_duration".into(), json!(total_ns));
    obj.insert("load_duration".into(), json!(load_ns));
    obj.insert("prompt_eval_count".into(), json!(timings.prompt_eval_count));
    obj.insert(
        "prompt_eval_duration".into(),
        json!(timings.prompt_eval_duration_ns),
    );
    obj.insert("eval_count".into(), json!(timings.eval_count));
    obj.insert("eval_duration".into(), json!(timings.eval_duration_ns));

    axum::Json(Value::Object(obj)).into_response()
}
