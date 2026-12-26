use crate::config::{
    AppConfig, ModelSpec, Paths, config_fingerprint, load_model, load_or_init_config,
    model_filename, normalize_model_name, parse_duration_str, resolve_build,
};
use crate::gpu::query_process_memory;
use crate::offload::{LaunchPlan, build_launch_plan};
use anyhow::{Context, Result, bail};
use chrono::{DateTime, Local, Utc};
use serde::Serialize;
use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Write;
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};
use tokio::io::{AsyncBufReadExt, BufReader};
use tokio::process::{Child, Command};
use tokio::sync::{Mutex, RwLock};

pub struct LoadedRunner {
    pub spec: ModelSpec,
    pub plan: LaunchPlan,
    pub port: u16,
    pub pid: u32,
    child: Mutex<Child>,
    pub in_flight: AtomicUsize,
    last_used: std::sync::Mutex<Instant>,
    keep_alive: std::sync::Mutex<Option<Duration>>,
    expires_at: std::sync::Mutex<Option<DateTime<Utc>>>,
    pub loaded_at: DateTime<Utc>,
    #[allow(dead_code)]
    pub load_duration_ns: u64,
    pub log_path: PathBuf,
    pub fingerprint: String,
}

impl LoadedRunner {
    pub fn base_url(&self) -> String {
        format!("http://127.0.0.1:{}", self.port)
    }

    pub fn touch(&self, keep_alive_override: Option<Option<Duration>>) {
        let now = Instant::now();
        *self.last_used.lock().unwrap() = now;
        let ka = if let Some(ov) = keep_alive_override {
            *self.keep_alive.lock().unwrap() = ov;
            ov
        } else {
            *self.keep_alive.lock().unwrap()
        };
        let exp = ka.map(|d| Utc::now() + chrono::Duration::from_std(d).unwrap_or_default());
        *self.expires_at.lock().unwrap() = exp;
    }

    pub fn is_expired(&self) -> bool {
        if self.in_flight.load(Ordering::SeqCst) > 0 {
            return false;
        }
        let ka = *self.keep_alive.lock().unwrap();
        let Some(dur) = ka else {
            return false; // infinite
        };
        self.last_used.lock().unwrap().elapsed() >= dur
    }

    pub fn expires_at(&self) -> Option<DateTime<Utc>> {
        *self.expires_at.lock().unwrap()
    }

    pub async fn is_alive(&self) -> bool {
        let mut child = self.child.lock().await;
        matches!(child.try_wait(), Ok(None))
    }

    pub async fn terminate(&self) {
        let pgid = self.pid as i32;
        if pgid > 0 {
            unsafe {
                libc::kill(-pgid, libc::SIGTERM);
            }
        }
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            {
                let mut child = self.child.lock().await;
                if matches!(child.try_wait(), Ok(Some(_))) {
                    return;
                }
            }
            if Instant::now() >= deadline {
                break;
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
        if pgid > 0 {
            unsafe {
                libc::kill(-pgid, libc::SIGKILL);
            }
        }
        let mut child = self.child.lock().await;
        let _ = child.wait().await;
    }
}

pub struct ModelLease {
    pub runner: Arc<LoadedRunner>,
    pub load_duration_ns: u64,
    keep_alive: Option<Option<Duration>>,
}

impl Drop for ModelLease {
    fn drop(&mut self) {
        self.runner.in_flight.fetch_sub(1, Ordering::SeqCst);
        self.runner.touch(self.keep_alive);
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct RunningModelInfo {
    pub name: String,
    pub model: String,
    pub build: String,
    pub offload: String,
    pub pid: u32,
    pub port: u16,
    pub size: u64,
    pub size_vram: u64,
    pub size_ram: u64,
    pub gpu_percent: u8,
    pub context_length: u64,
    pub digest: String,
    pub expires_at: DateTime<Utc>,
    pub loaded_at: DateTime<Utc>,
    pub architecture: String,
    pub parameter_size: String,
    pub quantization: String,
    pub log_path: String,
}

pub struct Supervisor {
    pub paths: Paths,
    pub http: reqwest::Client,
    load_lock: Mutex<()>,
    runners: RwLock<HashMap<String, Arc<LoadedRunner>>>,
}

impl Supervisor {
    pub fn new(paths: Paths) -> Result<Arc<Self>> {
        let http = reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(5))
            .build()?;
        Ok(Arc::new(Self {
            paths,
            http,
            load_lock: Mutex::new(()),
            runners: RwLock::new(HashMap::new()),
        }))
    }

    pub fn load_config(&self) -> Result<AppConfig> {
        load_or_init_config(&self.paths)
    }

    /// Background reaper that unloads models after their keep_alive expires or if they crashed.
    pub fn spawn_reaper(self: &Arc<Self>) {
        let sup = Arc::clone(self);
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(Duration::from_secs(5));
            loop {
                interval.tick().await;
                let snapshot: Vec<(String, Arc<LoadedRunner>)> = {
                    let map = sup.runners.read().await;
                    map.iter().map(|(k, v)| (k.clone(), Arc::clone(v))).collect()
                };
                for (name, runner) in snapshot {
                    let alive = runner.is_alive().await;
                    if !alive {
                        tracing::warn!("Runner for '{}' (pid {}) exited unexpectedly; cleaning up", name, runner.pid);
                        sup.runners.write().await.remove(&name);
                    } else if runner.is_expired() {
                        tracing::info!("Unloading idle model '{}' (pid {})", name, runner.pid);
                        let removed = sup.runners.write().await.remove(&name);
                        if let Some(r) = removed {
                            r.terminate().await;
                        }
                    }
                }
            }
        });
    }

    /// Ensure a model is loaded and return an active lease.
    /// keep_alive_override:
    ///   - None => keep existing or model/config default
    ///   - Some(None) => infinite
    ///   - Some(Some(Duration::ZERO)) => caller should call unload() instead
    pub async fn ensure_loaded(
        &self,
        model_name: &str,
        keep_alive_override: Option<Option<Duration>>,
        ctx_override: Option<u64>,
    ) -> Result<ModelLease> {
        let spec = load_model(&self.paths, model_name)?;
        let cfg = self.load_config()?;
        let desired_fp = config_fingerprint(&spec, &cfg);
        let canonical = spec.name.clone();

        // Fast path: already loaded, alive, ctx matches, and config hasn't changed on disk
        {
            let map = self.runners.read().await;
            if let Some(runner) = map.get(&canonical) {
                let ctx_ok = ctx_override
                    .map(|c| c == runner.plan.effective_ctx)
                    .unwrap_or(true);
                let fp_ok = runner.fingerprint == desired_fp;
                if ctx_ok && fp_ok && runner.is_alive().await {
                    runner.in_flight.fetch_add(1, Ordering::SeqCst);
                    runner.touch(keep_alive_override);
                    return Ok(ModelLease {
                        runner: Arc::clone(runner),
                        load_duration_ns: 0,
                        keep_alive: keep_alive_override,
                    });
                }
            }
        }

        // Slow path: serialize model switches/loads
        let _guard = self.load_lock.lock().await;

        // Re-check after acquiring lock
        let spec = load_model(&self.paths, model_name)?;
        let cfg = self.load_config()?;
        let desired_fp = config_fingerprint(&spec, &cfg);
        {
            let map = self.runners.read().await;
            if let Some(runner) = map.get(&canonical) {
                let ctx_ok = ctx_override
                    .map(|c| c == runner.plan.effective_ctx)
                    .unwrap_or(true);
                let fp_ok = runner.fingerprint == desired_fp;
                if ctx_ok && fp_ok && runner.is_alive().await {
                    runner.in_flight.fetch_add(1, Ordering::SeqCst);
                    runner.touch(keep_alive_override);
                    return Ok(ModelLease {
                        runner: Arc::clone(runner),
                        load_duration_ns: 0,
                        keep_alive: keep_alive_override,
                    });
                }
            }
        }

        // Evict existing runner for same model (if ctx changed or dead), or oldest if at max_loaded_models
        let mut evicted_any = false;
        if let Some(old) = self.runners.write().await.remove(&canonical) {
            tracing::info!("Stopping previous instance of '{}' (pid {})", canonical, old.pid);
            old.terminate().await;
            evicted_any = true;
        }

        while self.runners.read().await.len() >= cfg.max_loaded_models.max(1) {
            let victim = {
                let map = self.runners.read().await;
                map.iter()
                    .filter(|(_, r)| r.in_flight.load(Ordering::SeqCst) == 0)
                    .min_by_key(|(_, r)| *r.last_used.lock().unwrap())
                    .map(|(k, _)| k.clone())
            };
            let Some(victim_name) = victim else {
                // Wait briefly for in-flight request on another model to finish
                tokio::time::sleep(Duration::from_millis(200)).await;
                continue;
            };
            if let Some(old) = self.runners.write().await.remove(&victim_name) {
                tracing::info!(
                    "Evicting '{}' (pid {}) to make room for '{}'",
                    victim_name,
                    old.pid,
                    canonical
                );
                old.terminate().await;
                evicted_any = true;
            }
        }

        if evicted_any {
            // Give NVIDIA driver a moment to reclaim freed VRAM before nvidia-smi probe
            tokio::time::sleep(Duration::from_millis(300)).await;
        }

        let (build_tag, build) = resolve_build(&cfg, &spec)?;
        let port = pick_free_port()?;
        let plan = build_launch_plan(&cfg, &spec, &build_tag, build, port, ctx_override)?;

        let log_stem = model_filename(&canonical)
            .trim_end_matches(".toml")
            .to_string();
        let log_path = self.paths.logs_dir.join(format!("{log_stem}.log"));
        if log_path.exists() {
            let prev = self.paths.logs_dir.join(format!("{log_stem}.log.prev"));
            let _ = fs::rename(&log_path, prev);
        }

        let mut log_file = Some(
            File::create(&log_path)
                .with_context(|| format!("Failed to create log file {}", log_path.display()))?,
        );
        let bin_lc = plan.binary.to_string_lossy().to_ascii_lowercase();
        let is_strata = bin_lc.contains("strata-nemochonk")
            || bin_lc.contains("chonk-engine")
            || bin_lc.contains("chonkengine")
            || bin_lc.contains("chonk-qwen4")
            || bin_lc.contains("chonkqwen4");

        tracing::info!(
            "Starting '{}' [build={}, {}] on 127.0.0.1:{} -> {} {}",
            canonical,
            plan.build_tag,
            plan.offload_summary,
            port,
            plan.binary.display(),
            plan.args.join(" ")
        );

        let t0 = Instant::now();
        let mut cmd = Command::new(&plan.binary);
        cmd.args(&plan.args).stdin(Stdio::null());
        if is_strata {
            cmd.stdout(Stdio::piped()).stderr(Stdio::piped());
        } else {
            let f = log_file.take().expect("log file initialized");
            let log_err = f.try_clone()?;
            cmd.stdout(Stdio::from(f))
                .stderr(Stdio::from(log_err));
        }

        for (k, v) in &plan.env {
            cmd.env(k, v);
        }

        // Put llama-server in its own process group so termination cleans up cleanly
        unsafe {
            cmd.pre_exec(|| {
                libc::setpgid(0, 0);
                Ok(())
            });
        }

        let mut child = cmd
            .spawn()
            .with_context(|| format!("Failed to spawn {}", plan.binary.display()))?;
        let pid = child.id().unwrap_or(0);

        if is_strata {
            let shared_log = Arc::new(std::sync::Mutex::new(
                log_file.take().expect("log file initialized"),
            ));
            if let Some(stdout) = child.stdout.take() {
                spawn_strata_log_forwarder(stdout, Arc::clone(&shared_log), canonical.clone());
            }
            if let Some(stderr) = child.stderr.take() {
                spawn_strata_log_forwarder(stderr, shared_log, canonical.clone());
            }
        }

        // Poll /health (or /v1/health for strata-nemochonk) until ready or child exits
        let health_url = if is_strata {
            format!("http://127.0.0.1:{port}/v1/health")
        } else {
            format!("http://127.0.0.1:{port}/health")
        };
        let start_timeout = Duration::from_secs(300);
        loop {
            if let Ok(Some(status)) = child.try_wait() {
                let tail = read_log_tail(&log_path, 25);
                bail!(
                    "llama-server for '{}' exited during startup with {status}.\nLog ({}):\n{}",
                    canonical,
                    log_path.display(),
                    tail
                );
            }
            if let Ok(resp) = self.http.get(&health_url).send().await {
                if resp.status().is_success() {
                    break;
                }
            }
            if t0.elapsed() >= start_timeout {
                let pgid = pid as i32;
                if pgid > 0 {
                    unsafe {
                        libc::kill(-pgid, libc::SIGKILL);
                    }
                }
                let _ = child.wait().await;
                let tail = read_log_tail(&log_path, 25);
                bail!(
                    "Timed out waiting for '{}' to load after {}s.\nLog ({}):\n{}",
                    canonical,
                    start_timeout.as_secs(),
                    log_path.display(),
                    tail
                );
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }

        let load_dur = t0.elapsed();
        let load_duration_ns = load_dur.as_nanos() as u64;
        tracing::info!(
            "Model '{}' ready (pid {}, loaded in {:.2}s)",
            canonical,
            pid,
            load_dur.as_secs_f64()
        );

        let default_ka = spec
            .keep_alive
            .as_deref()
            .or(Some(cfg.default_keep_alive.as_str()))
            .and_then(parse_duration_str);
        let ka = keep_alive_override.unwrap_or(default_ka);
        let exp = ka.map(|d| Utc::now() + chrono::Duration::from_std(d).unwrap_or_default());

        let runner = Arc::new(LoadedRunner {
            spec,
            plan,
            port,
            pid,
            child: Mutex::new(child),
            in_flight: AtomicUsize::new(1),
            last_used: std::sync::Mutex::new(Instant::now()),
            keep_alive: std::sync::Mutex::new(ka),
            expires_at: std::sync::Mutex::new(exp),
            loaded_at: Utc::now(),
            load_duration_ns,
            log_path,
            fingerprint: desired_fp,
        });

        self.runners
            .write()
            .await
            .insert(canonical, Arc::clone(&runner));

        Ok(ModelLease {
            runner,
            load_duration_ns,
            keep_alive: keep_alive_override,
        })
    }

    pub async fn unload(&self, model_name: &str) -> Result<bool> {
        let canonical = load_model(&self.paths, model_name)
            .map(|m| m.name)
            .unwrap_or_else(|_| normalize_model_name(model_name));
        let removed = self.runners.write().await.remove(&canonical);
        if let Some(runner) = removed {
            tracing::info!("Unloading '{}' (pid {})", canonical, runner.pid);
            runner.terminate().await;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    pub async fn unload_all(&self) {
        let all: Vec<(String, Arc<LoadedRunner>)> = {
            let mut map = self.runners.write().await;
            map.drain().collect()
        };
        for (name, runner) in all {
            tracing::info!("Shutting down '{}' (pid {})", name, runner.pid);
            runner.terminate().await;
        }
    }

    pub async fn ps(&self) -> Vec<RunningModelInfo> {
        let snapshot: Vec<Arc<LoadedRunner>> = {
            let map = self.runners.read().await;
            map.values().cloned().collect()
        };
        let mut out = Vec::new();
        for r in snapshot {
            if !r.is_alive().await {
                continue;
            }
            let mem = query_process_memory(r.pid);
            let vram = mem.vram_bytes;
            let rss = mem.rss_bytes;
            let file_bytes = r.spec.gguf.total_size_bytes;

            // Honest total size: if all weights fit on GPU (vram >= file_bytes), size = vram;
            // otherwise account for the full model footprint (including mmap'd CPU experts) so GPU% isn't inflated.
            let size = if vram == 0 {
                rss.max(file_bytes)
            } else if vram >= file_bytes {
                vram
            } else {
                file_bytes.max(vram.saturating_add(rss))
            };
            let gpu_percent = if size == 0 {
                0
            } else {
                ((vram as f64 / size as f64) * 100.0).round().clamp(0.0, 100.0) as u8
            };
            let expires_at = r
                .expires_at()
                .unwrap_or_else(|| Utc::now() + chrono::Duration::days(365));

            out.push(RunningModelInfo {
                name: r.spec.name.clone(),
                model: r.spec.name.clone(),
                build: r.plan.build_tag.clone(),
                offload: r.plan.offload_summary.clone(),
                pid: r.pid,
                port: r.port,
                size,
                size_vram: vram,
                size_ram: rss,
                gpu_percent,
                context_length: r.plan.effective_ctx,
                digest: r.spec.gguf.digest.clone(),
                expires_at,
                loaded_at: r.loaded_at,
                architecture: r.spec.gguf.architecture.clone(),
                parameter_size: r.spec.gguf.parameter_size.clone(),
                quantization: r.spec.gguf.quantization.clone(),
                log_path: r.log_path.to_string_lossy().into_owned(),
            });
        }
        out
    }
}

fn pick_free_port() -> Result<u16> {
    let listener = TcpListener::bind("127.0.0.1:0")?;
    Ok(listener.local_addr()?.port())
}

fn spawn_strata_log_forwarder<R>(reader: R, log_file: Arc<std::sync::Mutex<File>>, model: String)
where
    R: tokio::io::AsyncRead + Unpin + Send + 'static,
{
    tokio::spawn(async move {
        let mut lines = BufReader::new(reader).lines();
        while let Ok(Some(line)) = lines.next_line().await {
            let ts = Local::now().format("%H:%M:%S%.3f");
            if let Ok(mut f) = log_file.lock() {
                let _ = writeln!(f, "{ts} {line}");
                let _ = f.flush();
            }
            if line.contains("FATAL")
                || line.contains("ERROR:")
                || line.contains("decode error:")
                || line.contains("MTP step error:")
            {
                tracing::error!("[{model}] {line}");
            } else if line.contains("WARNING:") || line.contains("failed (") || line.contains("save failed") {
                tracing::warn!("[{model}] {line}");
            } else if line.starts_with("[nc-http] #")
                || line.starts_with("[ce-http]")
                || line.starts_with("[mmproj]")
                || line.starts_with("[TriAttn]")
                || line.starts_with("[ChonkEngine]")
                || line.starts_with("[nc] Loaded in ")
                || line.starts_with("[nc]   Total VRAM experts:")
                || line.starts_with("[nc] conversation cache:")
            {
                tracing::info!("[{model}] {line}");
            }
        }
    });
}

fn read_log_tail(path: &Path, max_lines: usize) -> String {
    let Ok(txt) = fs::read_to_string(path) else {
        return String::new();
    };
    let lines: Vec<&str> = txt.lines().collect();
    let start = lines.len().saturating_sub(max_lines);
    lines[start..].join("\n")
}
