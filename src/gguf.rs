use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufReader, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

const GGUF_MAGIC: &[u8; 4] = b"GGUF";

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct GgufSummary {
    pub architecture: String,
    pub general_name: Option<String>,
    pub size_label: Option<String>,
    pub quantization: String,
    pub file_type: Option<u32>,
    pub parameter_count: u64,
    pub parameter_size: String,
    pub context_length: Option<u64>,
    pub block_count: Option<u32>,
    pub embedding_length: Option<u32>,
    pub head_count: Option<u32>,
    pub head_count_kv: Option<u32>,
    pub expert_count: Option<u32>,
    pub expert_used_count: Option<u32>,
    pub loop_count: Option<u32>,
    pub loop_start: Option<u32>,
    pub loop_end: Option<u32>,
    pub has_chat_template: bool,
    pub has_thinking_template: bool,
    pub has_tools_template: bool,
    pub has_nvfp4_tensors: bool,
    pub trunk_is_q8: bool,
    pub split_count: u32,
    pub total_size_bytes: u64,
    pub digest: String,
    pub tensor_count: u64,
    #[serde(default)]
    pub tensor_type_counts: BTreeMap<String, u64>,
}

/// Resolve a path that may be a single .gguf file, a split shard, or a directory containing .gguf shard(s).
/// Returns (primary_gguf_path, all_shard_paths, total_bytes).
pub fn resolve_gguf_path(input: &Path) -> Result<(PathBuf, Vec<PathBuf>, u64)> {
    // Preserve shard symlink names like `model-00001-of-00002.gguf` so llama.cpp can locate sibling shards.
    let fname = input.file_name().and_then(|s| s.to_str()).unwrap_or("");
    let canonical = if fname.contains("-00001-of-") && input.exists() {
        let abs_parent = input
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(fs::canonicalize)
            .transpose()?
            .unwrap_or_else(|| std::env::current_dir().unwrap_or_default());
        abs_parent.join(fname)
    } else {
        fs::canonicalize(input)
            .with_context(|| format!("GGUF path not found: {}", input.display()))?
    };

    if canonical.is_dir() {
        let mut ggufs: Vec<PathBuf> = fs::read_dir(&canonical)?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.extension()
                    .and_then(|s| s.to_str())
                    .map(|s| s.eq_ignore_ascii_case("gguf"))
                    .unwrap_or(false)
            })
            .filter(|p| {
                let name = p
                    .file_name()
                    .and_then(|s| s.to_str())
                    .unwrap_or("")
                    .to_ascii_lowercase();
                !name.contains("mmproj") && !name.contains("imatrix")
            })
            .collect();
        ggufs.sort();
        if ggufs.is_empty() {
            bail!(
                "No .gguf model files found in directory {}",
                canonical.display()
            );
        }
        // Prefer shard 00001-of-... if present
        let primary = ggufs
            .iter()
            .find(|p| {
                p.file_name()
                    .and_then(|s| s.to_str())
                    .map(|s| s.contains("-00001-of-"))
                    .unwrap_or(false)
            })
            .cloned()
            .unwrap_or_else(|| ggufs[0].clone());
        return resolve_shards(&primary);
    }

    resolve_shards(&canonical)
}

fn resolve_shards(primary: &Path) -> Result<(PathBuf, Vec<PathBuf>, u64)> {
    let fname = primary.file_name().and_then(|s| s.to_str()).unwrap_or("");
    let mut shards = vec![primary.to_path_buf()];

    if let Some(idx) = fname.find("-00001-of-") {
        let prefix = &fname[..idx];
        let suffix_part = &fname[idx + "-00001-of-".len()..];
        if let Some(dot) = suffix_part.find('.') {
            if let Ok(total) = suffix_part[..dot].parse::<u32>() {
                let ext = &suffix_part[dot..];
                if let Some(parent) = primary.parent() {
                    shards.clear();
                    for i in 1..=total {
                        let candidate = parent.join(format!("{prefix}-{i:05}-of-{total:05}{ext}"));
                        if candidate.exists() {
                            shards.push(candidate);
                        }
                    }
                    if shards.is_empty() {
                        shards.push(primary.to_path_buf());
                    }
                }
            }
        }
    }

    let mut total_bytes = 0u64;
    for s in &shards {
        total_bytes += fs::metadata(s)
            .with_context(|| format!("Failed to stat {}", s.display()))?
            .len();
    }
    Ok((primary.to_path_buf(), shards, total_bytes))
}

/// Parse a GGUF file header + tensor descriptors (instant even for 30+ GB models).
pub fn inspect_gguf(input: &Path) -> Result<(PathBuf, GgufSummary)> {
    let (primary, shards, total_size_bytes) = resolve_gguf_path(input)?;
    let mut file = File::open(&primary)
        .with_context(|| format!("Failed to open GGUF: {}", primary.display()))?;
    let mut reader = BufReader::with_capacity(256 * 1024, &mut file);

    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic)?;
    if &magic != GGUF_MAGIC {
        bail!("Not a valid GGUF file (bad magic): {}", primary.display());
    }

    let version = read_u32(&mut reader)?;
    if version < 2 || version > 3 {
        bail!(
            "Unsupported GGUF version {version} in {}",
            primary.display()
        );
    }

    let tensor_count = read_u64(&mut reader)?;
    let kv_count = read_u64(&mut reader)?;

    let mut kv_str: BTreeMap<String, String> = BTreeMap::new();
    let mut kv_u64: BTreeMap<String, u64> = BTreeMap::new();

    for _ in 0..kv_count {
        let key = read_string(&mut reader)?;
        let vtype = read_u32(&mut reader)?;
        let keep_str = matches!(
            key.as_str(),
            "general.architecture"
                | "general.name"
                | "general.basename"
                | "general.size_label"
                | "tokenizer.chat_template"
        );
        let keep_num = key == "general.file_type"
            || key == "split.count"
            || key.ends_with(".context_length")
            || key.ends_with(".block_count")
            || key.ends_with(".embedding_length")
            || key.ends_with(".attention.head_count")
            || key.ends_with(".attention.head_count_kv")
            || key.ends_with(".expert_count")
            || key.ends_with(".expert_used_count")
            || key.ends_with(".loop.count")
            || key.ends_with(".loop.start")
            || key.ends_with(".loop.end");

        if keep_str && vtype == 8 {
            let val = read_string(&mut reader)?;
            kv_str.insert(key, val);
        } else if keep_num {
            if let Some(n) = read_numeric_or_first_elem(&mut reader, vtype)? {
                kv_u64.insert(key, n);
            }
        } else {
            skip_value(&mut reader, vtype)?;
        }
    }

    // Parse tensor descriptors for accurate parameter count and quant detection
    let mut total_params = 0u64;
    let mut tensor_type_counts: BTreeMap<String, u64> = BTreeMap::new();
    let mut has_nvfp4_tensors = false;
    let mut attn_q8_count = 0u64;
    let mut attn_q4_count = 0u64;

    for _ in 0..tensor_count {
        let tname = read_string(&mut reader)?;
        let n_dims = read_u32(&mut reader)?;
        let mut elems = 1u64;
        for _ in 0..n_dims {
            let d = read_u64(&mut reader)?;
            elems = elems.saturating_mul(d);
        }
        let dtype = read_u32(&mut reader)?;
        let _offset = read_u64(&mut reader)?;

        total_params = total_params.saturating_add(elems);
        let dname = ggml_type_name(dtype).to_string();
        if dname == "nvfp4" {
            has_nvfp4_tensors = true;
        }
        if tname.contains(".attn_q.weight") || tname.contains(".attn_output.weight") {
            if dname == "q8_0" {
                attn_q8_count += 1;
            } else if dname.starts_with("q4_") || dname.starts_with("iq4_") {
                attn_q4_count += 1;
            }
        }
        *tensor_type_counts.entry(dname).or_insert(0) += 1;
    }

    // For split GGUFs, also count parameters in remaining shards by inspecting their tensor headers
    if shards.len() > 1 {
        for shard in &shards[1..] {
            if let Ok(extra) = count_shard_params(shard) {
                total_params = total_params.saturating_add(extra);
            }
        }
    }

    let arch = kv_str
        .get("general.architecture")
        .cloned()
        .unwrap_or_else(|| "unknown".to_string());
    let file_type = kv_u64.get("general.file_type").map(|&v| v as u32);
    let quantization = infer_quantization(file_type, &primary, &tensor_type_counts);

    let chat_tpl = kv_str
        .get("tokenizer.chat_template")
        .map(|s| s.as_str())
        .unwrap_or("");
    let has_chat_template = !chat_tpl.is_empty();
    let has_thinking_template = chat_tpl.contains("think")
        || chat_tpl.contains("Thinking")
        || chat_tpl.contains("reasoning")
        || arch == "inkling2_loop";
    let has_tools_template = chat_tpl.contains("tools") || chat_tpl.contains("tool_call");

    let digest = fast_digest(&primary, total_size_bytes)?;

    let summary = GgufSummary {
        general_name: kv_str.get("general.name").cloned(),
        size_label: kv_str.get("general.size_label").cloned(),
        quantization,
        file_type,
        parameter_count: total_params,
        parameter_size: format_params(total_params),
        context_length: kv_u64.get(&format!("{arch}.context_length")).copied(),
        block_count: kv_u64
            .get(&format!("{arch}.block_count"))
            .map(|&v| v as u32),
        embedding_length: kv_u64
            .get(&format!("{arch}.embedding_length"))
            .map(|&v| v as u32),
        head_count: kv_u64
            .get(&format!("{arch}.attention.head_count"))
            .map(|&v| v as u32),
        head_count_kv: kv_u64
            .get(&format!("{arch}.attention.head_count_kv"))
            .map(|&v| v as u32),
        expert_count: kv_u64
            .get(&format!("{arch}.expert_count"))
            .map(|&v| v as u32),
        expert_used_count: kv_u64
            .get(&format!("{arch}.expert_used_count"))
            .map(|&v| v as u32),
        loop_count: kv_u64.get(&format!("{arch}.loop.count")).map(|&v| v as u32),
        loop_start: kv_u64.get(&format!("{arch}.loop.start")).map(|&v| v as u32),
        loop_end: kv_u64.get(&format!("{arch}.loop.end")).map(|&v| v as u32),
        architecture: arch,
        has_chat_template,
        has_thinking_template,
        has_tools_template,
        has_nvfp4_tensors,
        trunk_is_q8: attn_q8_count > attn_q4_count,
        split_count: shards.len() as u32,
        total_size_bytes,
        digest,
        tensor_count,
        tensor_type_counts,
    };

    Ok((primary, summary))
}

/// GGML tensor type layout: (elements per block, bytes per block).
fn ggml_type_layout(t: u32) -> Option<(u64, u64)> {
    Some(match t {
        0 => (1, 4),      // f32
        1 => (1, 2),      // f16
        2 => (32, 18),    // q4_0
        3 => (32, 20),    // q4_1
        6 => (32, 22),    // q5_0
        7 => (32, 24),    // q5_1
        8 => (32, 34),    // q8_0
        9 => (32, 36),    // q8_1
        10 => (256, 84),  // q2_K
        11 => (256, 110), // q3_K
        12 => (256, 144), // q4_K
        13 => (256, 176), // q5_K
        14 => (256, 210), // q6_K
        15 => (256, 292), // q8_K
        16 => (256, 66),  // iq2_xxs
        17 => (256, 74),  // iq2_xs
        18 => (256, 98),  // iq3_xxs
        19 => (256, 50),  // iq1_s
        20 => (32, 18),   // iq4_nl
        21 => (256, 110), // iq3_s
        22 => (256, 82),  // iq2_s
        23 => (256, 136), // iq4_xs
        24 => (1, 1),     // i8
        25 => (1, 2),     // i16
        26 => (1, 4),     // i32
        27 => (1, 8),     // i64
        28 => (1, 8),     // f64
        29 => (256, 56),  // iq1_m
        30 => (1, 2),     // bf16
        34 => (256, 54),  // tq1_0
        35 => (256, 66),  // tq2_0
        39 => (32, 17),   // mxfp4
        _ => return None,
    })
}

/// Locate a tensor across the model's GGUF shards.
/// Returns (shard path, absolute byte offset in that shard, byte size of the tensor data).
pub fn find_tensor(shards: &[PathBuf], want: &str) -> Result<Option<(PathBuf, u64, u64)>> {
    for shard in shards {
        let mut file = File::open(shard)
            .with_context(|| format!("Failed to open GGUF shard: {}", shard.display()))?;
        let mut reader = BufReader::with_capacity(64 * 1024, &mut file);
        let mut magic = [0u8; 4];
        reader.read_exact(&mut magic)?;
        if &magic != GGUF_MAGIC {
            continue;
        }
        let _ver = read_u32(&mut reader)?;
        let tensor_count = read_u64(&mut reader)?;
        let kv_count = read_u64(&mut reader)?;
        let mut alignment = 32u64;
        for _ in 0..kv_count {
            let key = read_string(&mut reader)?;
            let vt = read_u32(&mut reader)?;
            if key == "general.alignment" && vt == 4 {
                alignment = read_u32(&mut reader)? as u64;
            } else {
                skip_value(&mut reader, vt)?;
            }
        }
        if alignment == 0 || !alignment.is_power_of_two() {
            alignment = 32;
        }
        let mut found: Option<(u64, u64)> = None;
        for _ in 0..tensor_count {
            let name = read_string(&mut reader)?;
            let n_dims = read_u32(&mut reader)?;
            let mut dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                dims.push(read_u64(&mut reader)?);
            }
            let dtype = read_u32(&mut reader)?;
            let offset = read_u64(&mut reader)?;
            if name == want {
                let (blck, tsz) = ggml_type_layout(dtype).with_context(|| {
                    format!("Unsupported ggml tensor type {dtype} for '{name}'")
                })?;
                if dims.is_empty() || dims[0] % blck != 0 {
                    bail!("Unexpected shape {dims:?} for '{name}'");
                }
                let mut nelems = 1u64;
                for d in &dims {
                    nelems = nelems.saturating_mul(*d);
                }
                found = Some((offset, nelems / blck * tsz));
            }
        }
        if let Some((rel, n_bytes)) = found {
            let header_end = reader.stream_position()?;
            let data_start = (header_end + alignment - 1) / alignment * alignment;
            let file_len = fs::metadata(shard)?.len();
            let abs = data_start + rel;
            if abs + n_bytes > file_len {
                bail!(
                    "Tensor '{want}' extends past the end of {}",
                    shard.display()
                );
            }
            return Ok(Some((shard.clone(), abs, n_bytes)));
        }
    }
    Ok(None)
}

fn count_shard_params(path: &Path) -> Result<u64> {
    let mut file = File::open(path)?;
    let mut reader = BufReader::with_capacity(64 * 1024, &mut file);
    let mut magic = [0u8; 4];
    reader.read_exact(&mut magic)?;
    if &magic != GGUF_MAGIC {
        return Ok(0);
    }
    let _ver = read_u32(&mut reader)?;
    let tensor_count = read_u64(&mut reader)?;
    let kv_count = read_u64(&mut reader)?;
    for _ in 0..kv_count {
        let _k = read_string(&mut reader)?;
        let vt = read_u32(&mut reader)?;
        skip_value(&mut reader, vt)?;
    }
    let mut params = 0u64;
    for _ in 0..tensor_count {
        let _name = read_string(&mut reader)?;
        let n_dims = read_u32(&mut reader)?;
        let mut elems = 1u64;
        for _ in 0..n_dims {
            elems = elems.saturating_mul(read_u64(&mut reader)?);
        }
        let _dtype = read_u32(&mut reader)?;
        let _offset = read_u64(&mut reader)?;
        params = params.saturating_add(elems);
    }
    Ok(params)
}

fn fast_digest(path: &Path, total_size: u64) -> Result<String> {
    let mut f = File::open(path)?;
    let mut hasher = Sha256::new();
    hasher.update(total_size.to_le_bytes());
    let mut buf = vec![0u8; 1024 * 1024];
    let n = f.read(&mut buf)?;
    hasher.update(&buf[..n]);
    let file_len = f.metadata()?.len();
    if file_len > 2 * 1024 * 1024 {
        f.seek(SeekFrom::End(-(64 * 1024)))?;
        let mut tail = vec![0u8; 64 * 1024];
        let m = f.read(&mut tail)?;
        hasher.update(&tail[..m]);
    }
    Ok(hex::encode(hasher.finalize()))
}

fn read_u32<R: Read>(r: &mut R) -> Result<u32> {
    let mut b = [0u8; 4];
    r.read_exact(&mut b)?;
    Ok(u32::from_le_bytes(b))
}

fn read_u64<R: Read>(r: &mut R) -> Result<u64> {
    let mut b = [0u8; 8];
    r.read_exact(&mut b)?;
    Ok(u64::from_le_bytes(b))
}

fn read_string<R: Read>(r: &mut R) -> Result<String> {
    let len = read_u64(r)? as usize;
    if len > 64 * 1024 * 1024 {
        bail!("GGUF string length unreasonably large: {len}");
    }
    let mut buf = vec![0u8; len];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn read_numeric_or_first_elem<R: Read + Seek>(r: &mut R, vtype: u32) -> Result<Option<u64>> {
    match vtype {
        0 => {
            let mut b = [0u8; 1];
            r.read_exact(&mut b)?;
            Ok(Some(b[0] as u64))
        }
        1 => {
            let mut b = [0u8; 1];
            r.read_exact(&mut b)?;
            Ok(Some((b[0] as i8).max(0) as u64))
        }
        2 => {
            let mut b = [0u8; 2];
            r.read_exact(&mut b)?;
            Ok(Some(u16::from_le_bytes(b) as u64))
        }
        3 => {
            let mut b = [0u8; 2];
            r.read_exact(&mut b)?;
            Ok(Some(i16::from_le_bytes(b).max(0) as u64))
        }
        4 => Ok(Some(read_u32(r)? as u64)),
        5 => Ok(Some((read_u32(r)? as i32).max(0) as u64)),
        10 => Ok(Some(read_u64(r)?)),
        11 => Ok(Some((read_u64(r)? as i64).max(0) as u64)),
        9 => {
            // Array: read first element if numeric, skip the rest
            let elem_type = read_u32(r)?;
            let count = read_u64(r)?;
            let mut first = None;
            if count > 0 {
                first = read_numeric_or_first_elem(r, elem_type)?;
                if count > 1 {
                    skip_array_elems(r, elem_type, count - 1)?;
                }
            }
            Ok(first)
        }
        other => {
            skip_value(r, other)?;
            Ok(None)
        }
    }
}

fn scalar_size(vtype: u32) -> Option<u64> {
    match vtype {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4 | 5 | 6 => Some(4),
        10 | 11 | 12 => Some(8),
        _ => None,
    }
}

fn skip_bytes<R: Read + Seek>(r: &mut R, n: u64) -> Result<()> {
    r.seek(SeekFrom::Current(n as i64))?;
    Ok(())
}

fn skip_array_elems<R: Read + Seek>(r: &mut R, elem_type: u32, count: u64) -> Result<()> {
    if let Some(sz) = scalar_size(elem_type) {
        return skip_bytes(r, sz.saturating_mul(count));
    }
    for _ in 0..count {
        skip_value(r, elem_type)?;
    }
    Ok(())
}

fn skip_value<R: Read + Seek>(r: &mut R, vtype: u32) -> Result<()> {
    if let Some(sz) = scalar_size(vtype) {
        return skip_bytes(r, sz);
    }
    match vtype {
        8 => {
            let len = read_u64(r)?;
            skip_bytes(r, len)
        }
        9 => {
            let elem_type = read_u32(r)?;
            let count = read_u64(r)?;
            skip_array_elems(r, elem_type, count)
        }
        _ => bail!("Unknown GGUF metadata value type: {vtype}"),
    }
}

pub fn format_params(n: u64) -> String {
    if n >= 1_000_000_000 {
        format!("{:.1}B", n as f64 / 1e9)
    } else if n >= 1_000_000 {
        format!("{:.0}M", n as f64 / 1e6)
    } else if n > 0 {
        format!("{n}")
    } else {
        "unknown".to_string()
    }
}

pub fn format_bytes(bytes: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    const MIB: f64 = 1024.0 * 1024.0;
    if bytes as f64 >= GIB {
        format!("{:.1} GB", bytes as f64 / GIB)
    } else {
        format!("{:.0} MB", bytes as f64 / MIB)
    }
}

fn ggml_type_name(t: u32) -> &'static str {
    match t {
        0 => "f32",
        1 => "f16",
        2 => "q4_0",
        3 => "q4_1",
        6 => "q5_0",
        7 => "q5_1",
        8 => "q8_0",
        9 => "q8_1",
        10 => "q2_K",
        11 => "q3_K",
        12 => "q4_K",
        13 => "q5_K",
        14 => "q6_K",
        15 => "q8_K",
        16 => "iq2_xxs",
        17 => "iq2_xs",
        18 => "iq3_xxs",
        19 => "iq1_s",
        20 => "iq4_nl",
        21 => "iq3_s",
        22 => "iq2_s",
        23 => "iq4_xs",
        24 => "i8",
        25 => "i16",
        26 => "i32",
        27 => "i64",
        28 => "f64",
        29 => "iq1_m",
        30 => "bf16",
        34 => "tq1_0",
        35 => "tq2_0",
        39 => "mxfp4",
        40 => "nvfp4",
        _ => "other",
    }
}

fn infer_quantization(
    file_type: Option<u32>,
    path: &Path,
    counts: &BTreeMap<String, u64>,
) -> String {
    if let Some(ft) = file_type {
        let s = match ft {
            0 => Some("F32"),
            1 => Some("F16"),
            2 => Some("Q4_0"),
            3 => Some("Q4_1"),
            7 => Some("Q8_0"),
            8 => Some("Q5_0"),
            9 => Some("Q5_1"),
            10 => Some("Q2_K"),
            11 => Some("Q3_K_S"),
            12 => Some("Q3_K_M"),
            13 => Some("Q3_K_L"),
            14 => Some("Q4_K_S"),
            15 => Some("Q4_K_M"),
            16 => Some("Q5_K_S"),
            17 => Some("Q5_K_M"),
            18 => Some("Q6_K"),
            19 => Some("IQ2_XXS"),
            20 => Some("IQ2_XS"),
            21 => Some("Q2_K_S"),
            22 => Some("IQ3_XS"),
            23 => Some("IQ3_XXS"),
            24 => Some("IQ1_S"),
            25 => Some("IQ4_NL"),
            26 => Some("IQ3_S"),
            27 => Some("IQ3_M"),
            28 => Some("IQ2_S"),
            29 => Some("IQ2_M"),
            30 => Some("IQ4_XS"),
            31 => Some("IQ1_M"),
            32 => Some("BF16"),
            36 => Some("TQ1_0"),
            37 => Some("TQ2_0"),
            38 => Some("MXFP4_MOE"),
            39 => Some("NVFP4"),
            _ => None,
        };
        if let Some(label) = s {
            if counts.contains_key("nvfp4") && label != "NVFP4" {
                return format!("NVFP4-{label}");
            }
            return label.to_string();
        }
    }

    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_uppercase();
    for pat in [
        "NVFP4-Q8_0",
        "NVFP4-Q4_K_M",
        "NVFP4",
        "UD-Q8_K_XL",
        "UD-Q4_K_XL",
        "UD-IQ4_XS",
        "Q4_K_M",
        "Q5_K_M",
        "Q6_K",
        "Q8_0",
        "IQ4_XS",
        "IQ3_S",
        "Q2_K",
        "BF16",
        "F16",
    ] {
        if fname.contains(pat) {
            return pat.to_string();
        }
    }
    "unknown".to_string()
}
