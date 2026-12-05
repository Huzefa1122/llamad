use serde::{Deserialize, Serialize};
use std::fs;
use std::process::Command;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuInfo {
    pub index: u32,
    pub name: String,
    pub total_mib: u64,
    pub free_mib: u64,
    pub used_mib: u64,
}

#[derive(Debug, Clone, Copy, Default, Serialize, Deserialize)]
pub struct ProcessMemory {
    pub vram_bytes: u64,
    pub rss_bytes: u64,
}

/// Query NVIDIA GPUs via nvidia-smi. Returns empty Vec if no NVIDIA GPU or nvidia-smi unavailable.
pub fn query_gpus() -> Vec<GpuInfo> {
    let out = match Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,name,memory.total,memory.free,memory.used",
            "--format=csv,noheader,nounits",
        ])
        .output()
    {
        Ok(o) if o.status.success() => o,
        _ => return Vec::new(),
    };

    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut gpus = Vec::new();
    for line in stdout.lines() {
        let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if parts.len() >= 5 {
            let index = parts[0].parse().unwrap_or(0);
            let name = parts[1].to_string();
            let total_mib = parts[2].parse().unwrap_or(0);
            let free_mib = parts[3].parse().unwrap_or(0);
            let used_mib = parts[4].parse().unwrap_or(0);
            gpus.push(GpuInfo {
                index,
                name,
                total_mib,
                free_mib,
                used_mib,
            });
        }
    }
    gpus
}

/// Query actual GPU VRAM used by a specific PID via nvidia-smi (in bytes).
pub fn query_pid_vram_bytes(pid: u32) -> u64 {
    let out = match Command::new("nvidia-smi")
        .args([
            "--query-compute-apps=pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ])
        .output()
    {
        Ok(o) if o.status.success() => o,
        _ => return 0,
    };

    let stdout = String::from_utf8_lossy(&out.stdout);
    let mut total_mib = 0u64;
    for line in stdout.lines() {
        let parts: Vec<&str> = line.split(',').map(|s| s.trim()).collect();
        if parts.len() >= 2 {
            if let Ok(p) = parts[0].parse::<u32>() {
                if p == pid {
                    if let Ok(mib) = parts[1].parse::<u64>() {
                        total_mib = total_mib.saturating_add(mib);
                    }
                }
            }
        }
    }
    total_mib.saturating_mul(1024 * 1024)
}

/// Query actual Linux process RSS from /proc/<pid>/status (in bytes).
pub fn query_pid_rss_bytes(pid: u32) -> u64 {
    let Ok(txt) = fs::read_to_string(format!("/proc/{pid}/status")) else {
        return 0;
    };
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kb: u64 = rest
                .split_whitespace()
                .next()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            return kb.saturating_mul(1024);
        }
    }
    0
}

pub fn query_process_memory(pid: u32) -> ProcessMemory {
    ProcessMemory {
        vram_bytes: query_pid_vram_bytes(pid),
        rss_bytes: query_pid_rss_bytes(pid),
    }
}
