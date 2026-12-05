use crate::config::{
    AppConfig, LlamaParams, ModelSpec, OffloadMode, Paths, apply_param_kv, load_model,
    model_filename, normalize_model_name, save_model,
};
use crate::gguf::{format_bytes, inspect_gguf};
use anyhow::{Context, Result, bail};
use chrono::Utc;
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs;
use std::os::unix::fs::symlink;
use std::path::{Path, PathBuf};

#[derive(Debug, Default)]
pub struct ImportReport {
    pub imported: usize,
    pub skipped_existing: usize,
    pub failed: Vec<(String, String)>,
}

/// Auto-detect common Ollama model storage directories if the user didn't pass an explicit path.
pub fn default_ollama_dirs() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Ok(env_dir) = std::env::var("OLLAMA_MODELS") {
        if !env_dir.trim().is_empty() {
            dirs.push(PathBuf::from(env_dir));
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        dirs.push(PathBuf::from(format!("{home}/Drives/A/OllamaData")));
        dirs.push(PathBuf::from(format!("{home}/.ollama/models")));
    }
    dirs.push(PathBuf::from("/usr/share/ollama/.ollama/models"));
    dirs.push(PathBuf::from("/var/lib/ollama/models"));
    dirs
}

/// Scan an OllamaData directory (`manifests-v2/` + `manifests/` + `blobs/`) and import every model
/// into llamad by reference (zero copying of huge GGUF blobs).
pub fn import_from_ollama_dir(
    paths: &Paths,
    cfg: &AppConfig,
    ollama_dir: &Path,
    overwrite: bool,
    only_filter: Option<&str>,
) -> Result<ImportReport> {
    let blobs_dir = ollama_dir.join("blobs");
    if !blobs_dir.is_dir() {
        bail!(
            "Not a valid Ollama models directory (missing blobs/ in {})",
            ollama_dir.display()
        );
    }

    // Collect (canonical_name -> manifest_file_path). v2 takes precedence over v1.
    let mut discovered: BTreeMap<String, PathBuf> = BTreeMap::new();
    for (subdir, prefer) in [("manifests", false), ("manifests-v2", true)] {
        let root = ollama_dir.join(subdir);
        if !root.is_dir() {
            continue;
        }
        collect_manifests(&root, &root, &mut discovered, prefer)?;
    }

    if discovered.is_empty() {
        bail!("No Ollama manifests found under {}", ollama_dir.display());
    }

    let mut report = ImportReport::default();

    for (name, manifest_path) in discovered {
        if let Some(filter) = only_filter {
            if !name.to_ascii_lowercase().contains(&filter.to_ascii_lowercase()) {
                continue;
            }
        }

        if !overwrite && load_model(paths, &name).is_ok() {
            println!("  skip   {:<36} (already imported; pass --overwrite to replace)", name);
            report.skipped_existing += 1;
            continue;
        }

        match import_single_manifest(paths, cfg, &blobs_dir, &name, &manifest_path) {
            Ok(spec) => {
                let btag = spec.build.as_deref().unwrap_or(&cfg.default_build);
                let mm = if spec.mmproj_path.is_some() { " +mmproj" } else { "" };
                println!(
                    "  import {:<36} {:<14} {:<7} {:<9} build={}{}",
                    spec.name,
                    spec.gguf.quantization,
                    spec.gguf.parameter_size,
                    format_bytes(spec.gguf.total_size_bytes),
                    btag,
                    mm
                );
                report.imported += 1;
            }
            Err(e) => {
                eprintln!("  FAIL   {:<36} {e}", name);
                report.failed.push((name, e.to_string()));
            }
        }
    }

    Ok(report)
}

fn collect_manifests(
    root: &Path,
    dir: &Path,
    out: &mut BTreeMap<String, PathBuf>,
    prefer: bool,
) -> Result<()> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Ok(());
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let meta = match fs::metadata(&path) {
            Ok(m) => m,
            Err(_) => continue,
        };
        if meta.is_dir() {
            collect_manifests(root, &path, out, prefer)?;
        } else if meta.is_file() {
            let Ok(rel) = path.strip_prefix(root) else {
                continue;
            };
            let comps: Vec<String> = rel
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect();
            // Expected layout: <registry>/<namespace>/<model>/<tag>
            if comps.len() < 4 {
                continue;
            }
            let namespace = &comps[1];
            let model = &comps[2..comps.len() - 1].join("/");
            let tag = &comps[comps.len() - 1];
            let full_name = if namespace == "library" {
                format!("{model}:{tag}")
            } else {
                format!("{namespace}/{model}:{tag}")
            };
            let canonical = normalize_model_name(&full_name);
            if prefer || !out.contains_key(&canonical) {
                out.insert(canonical, path);
            }
        }
    }
    Ok(())
}

fn digest_to_blob(blobs_dir: &Path, digest: &str) -> PathBuf {
    let fname = digest.replace(':', "-");
    blobs_dir.join(fname)
}

fn import_single_manifest(
    paths: &Paths,
    cfg: &AppConfig,
    blobs_dir: &Path,
    canonical_name: &str,
    manifest_path: &Path,
) -> Result<ModelSpec> {
    let raw = fs::read_to_string(manifest_path)
        .with_context(|| format!("Failed to read manifest {}", manifest_path.display()))?;
    let mut v: Value = serde_json::from_str(&raw)
        .with_context(|| format!("Invalid JSON in manifest {}", manifest_path.display()))?;

    // Unwrap Ollama v2 manifest lists (e.g. mlx safetensors + llamacpp gguf) by selecting the gguf entry
    if v.get("layers").is_none() {
        if let Some(manifests) = v.get("manifests").and_then(|m| m.as_array()) {
            let chosen = manifests
                .iter()
                .find(|m| {
                    m.get("format").and_then(|f| f.as_str()) == Some("gguf")
                        || m.get("runner").and_then(|r| r.as_str()) == Some("llamacpp")
                })
                .or_else(|| manifests.first());
            if let Some(digest) = chosen.and_then(|m| m.get("digest")).and_then(|d| d.as_str()) {
                let inner_path = digest_to_blob(blobs_dir, digest);
                let inner_raw = fs::read_to_string(&inner_path).with_context(|| {
                    format!("Failed to read inner manifest {}", inner_path.display())
                })?;
                v = serde_json::from_str(&inner_raw)?;
            }
        }
    }

    let layers = v
        .get("layers")
        .and_then(|l| l.as_array())
        .context("Manifest missing layers array")?;

    let mut model_blobs: Vec<PathBuf> = Vec::new();
    let mut projector_blob: Option<PathBuf> = None;
    let mut params_blobs: Vec<PathBuf> = Vec::new();
    let mut system_blob: Option<PathBuf> = None;

    for layer in layers {
        let mt = layer.get("mediaType").and_then(|x| x.as_str()).unwrap_or("");
        let Some(digest) = layer.get("digest").and_then(|x| x.as_str()) else {
            continue;
        };
        let blob = digest_to_blob(blobs_dir, digest);
        match mt {
            "application/vnd.ollama.image.model" => model_blobs.push(blob),
            "application/vnd.ollama.image.projector" => projector_blob = Some(blob),
            "application/vnd.ollama.image.params" => params_blobs.push(blob),
            "application/vnd.ollama.image.system" => system_blob = Some(blob),
            _ => {}
        }
    }

    if model_blobs.is_empty() {
        bail!("No model weight layer found in manifest");
    }
    for b in &model_blobs {
        if !b.exists() {
            bail!("Missing model blob: {}", b.display());
        }
    }

    // For split GGUF blobs, create zero-copy shard symlinks under ~/.local/state/llamad/splits/<model>/
    let primary_path = if model_blobs.len() == 1 {
        fs::canonicalize(&model_blobs[0])?
    } else {
        let stem = model_filename(canonical_name)
            .trim_end_matches(".toml")
            .to_string();
        let split_dir = paths.state_dir.join("splits").join(&stem);
        fs::create_dir_all(&split_dir)?;
        let total = model_blobs.len();
        let mut first = PathBuf::new();
        for (idx, blob) in model_blobs.iter().enumerate() {
            let shard_link = split_dir.join(format!("model-{:05}-of-{:05}.gguf", idx + 1, total));
            if shard_link.exists() || shard_link.symlink_metadata().is_ok() {
                let _ = fs::remove_file(&shard_link);
            }
            symlink(fs::canonicalize(blob)?, &shard_link)?;
            if idx == 0 {
                first = shard_link;
            }
        }
        first
    };

    let (resolved_path, gguf) = inspect_gguf(&primary_path)?;

    let mmproj_path = match projector_blob {
        Some(p) if p.exists() => Some(fs::canonicalize(p)?),
        _ => None,
    };

    let system_prompt = system_blob
        .and_then(|p| fs::read_to_string(p).ok())
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let mut params = LlamaParams::default();
    let mut offload = OffloadMode::Auto;

    for pb in params_blobs {
        let Ok(txt) = fs::read_to_string(&pb) else {
            continue;
        };
        let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&txt) else {
            continue;
        };
        for (k, val) in map {
            match val {
                Value::Array(arr) => {
                    for item in arr {
                        let s = item
                            .as_str()
                            .map(|x| x.to_string())
                            .unwrap_or_else(|| item.to_string());
                        let _ = apply_param_kv(&mut params, &mut offload, &k, &s);
                    }
                }
                other => {
                    let s = other
                        .as_str()
                        .map(|x| x.to_string())
                        .unwrap_or_else(|| other.to_string());
                    let _ = apply_param_kv(&mut params, &mut offload, &k, &s);
                }
            }
        }
    }

    // Auto-select patched inkling2 build for inkling2_loop models if available
    let mut build: Option<String> = None;
    if (gguf.architecture == "inkling2_loop" || gguf.architecture == "inkling2")
        && cfg.builds.contains_key("inkling2")
    {
        build = Some("inkling2".to_string());
        // Drop old stock-Ollama workarounds (num_gpu=0 / num_batch=31) when using patched inkling2 build
        if params.gpu_layers == Some(0) {
            params.gpu_layers = None;
            offload = OffloadMode::Auto;
        }
        if params.batch_size == Some(31) {
            params.batch_size = None;
        }
    }

    let spec = ModelSpec {
        name: canonical_name.to_string(),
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
    };

    save_model(paths, &spec)?;
    Ok(spec)
}
