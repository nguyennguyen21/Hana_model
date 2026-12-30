//! Hardware detection and deterministic auto-tuning for training parameters.
//!
//! The training backends in this workspace are pure Rust, CPU-only and currently
//! single-threaded. Auto mode therefore does not promise multi-core or GPU
//! speedups: it detects logical CPU cores and available RAM, then picks
//! conservative, validated parameters from those limits and the size of the
//! user's dataset. Every computed parameter is still validated by the existing
//! training APIs, and explicit request fields override the auto values.

use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::OnceLock;
use std::time::{SystemTime, UNIX_EPOCH};

use serde::Serialize;
use serde_json::{json, Value};
use hana::language::Tokenizer;

pub const WORKLOAD_IMAGE_DATASET: &str = "image_dataset";
pub const WORKLOAD_IMAGE_CLASSIFIER: &str = "image_classifier";
pub const WORKLOAD_IMAGE_VAE: &str = "image_vae";
pub const WORKLOAD_IMAGE_GENERATE: &str = "image_generate";
pub const WORKLOAD_TABULAR: &str = "tabular_training";
pub const WORKLOAD_LANGUAGE_BIGRAM: &str = "language_bigram";
pub const WORKLOAD_LANGUAGE_TRANSFORMER: &str = "language_transformer";
pub const WORKLOAD_INSTRUCTION_SFT: &str = "instruction_sft";
pub const WORKLOAD_SFT_EXPORT: &str = "instruction_sft_export";

const FALLBACK_MEMORY_BUDGET_MB: u64 = 512;
const MIN_MEMORY_BUDGET_MB: u64 = 64;
const MAX_MEMORY_BUDGET_MB: u64 = 8192;

#[derive(Debug, Clone, Serialize)]
pub struct HardwareProfile {
    pub os: String,
    pub arch: String,
    pub cpu_model: Option<String>,
    /// Physical/logical CPUs visible to the host before container quotas.
    pub host_logical_cores: usize,
    /// Effective CPU capacity after affinity and container quota limits.
    pub cpu_limit_cores: Option<f64>,
    pub logical_cores: usize,
    pub total_memory_mb: Option<u64>,
    pub available_memory_mb: Option<u64>,
    /// The only backend that currently exists in this repository.
    pub accelerator: String,
    pub gpu_available: bool,
    /// Detected display/compute devices. Detection does not imply this build can train on them.
    pub gpu_devices: Vec<GpuDevice>,
    pub gpu_memory_total_mb: Option<u64>,
    /// Conservative VRAM budget after reserving memory for the display and other applications.
    pub gpu_memory_budget_mb: Option<u64>,
    pub gpu_backend_supported: bool,
    pub containerized: bool,
    /// Honest description of how training loops currently execute.
    pub training_parallelism: String,
    /// Conservative RAM budget used by the auto tuner (MB, clamped).
    pub memory_budget_mb: u64,
    /// RAM intentionally left for Windows, desktop applications and transient spikes.
    pub memory_reserve_mb: u64,
    pub notes: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct GpuDevice {
    pub name: String,
    pub vendor: String,
    pub memory_total_mb: Option<u64>,
    pub detection_source: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct RuntimeSafetySnapshot {
    pub sampled_at_unix: u64,
    pub total_memory_mb: Option<u64>,
    pub available_memory_mb: Option<u64>,
    pub memory_pressure: String,
    pub gpu_utilization_percent: Option<u32>,
    pub gpu_memory_used_mb: Option<u64>,
    pub gpu_memory_total_mb: Option<u64>,
    pub gpu_temperature_c: Option<u32>,
    pub gpu_power_watts: Option<f64>,
    pub gpu_telemetry_available: bool,
    pub training_action: String,
    pub recommended_cpu_workers: usize,
    pub recommended_accelerator: String,
    pub reasons: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct AutoReport {
    pub enabled: bool,
    pub workload: String,
    pub hardware: HardwareProfile,
    pub hint: Value,
    pub computed: Value,
    pub selected: Value,
    pub overrides: Vec<String>,
    pub rationale: Vec<String>,
    pub limitations: Vec<String>,
}

impl AutoReport {
    pub fn new(
        workload: &str,
        hardware: &HardwareProfile,
        hint: Value,
        computed: Value,
        selected: Value,
        overrides: Vec<String>,
        rationale: Vec<String>,
    ) -> Self {
        Self {
            enabled: true,
            workload: workload.to_string(),
            hardware: hardware.clone(),
            hint,
            computed,
            selected,
            overrides,
            rationale,
            limitations: auto_limitations(),
        }
    }

    pub fn to_value(&self) -> Value {
        serde_json::to_value(self).unwrap_or(Value::Null)
    }
}

pub fn auto_limitations() -> Vec<String> {
    vec![
        "Backend hiá»‡n chá»‰ huáº¥n luyá»‡n trÃªn CPU báº±ng Rust thuáº§n; chÆ°a cÃ³ GPU/CUDA nÃªn khÃ´ng thá»ƒ tÄƒng tá»‘c báº±ng GPU."
            .to_string(),
        "CÃ¡c vÃ²ng huáº¥n luyá»‡n hiá»‡n cháº¡y Ä‘Æ¡n luá»“ng; sá»‘ lÃµi logic Ä‘Æ°á»£c dÃ¹ng Ä‘á»ƒ Æ°á»›c lÆ°á»£ng ngÃ¢n sÃ¡ch an toÃ n, khÃ´ng há»©a tÄƒng tá»‘c Ä‘a lÃµi."
            .to_string(),
        "Tham sá»‘ tá»± Ä‘á»™ng lÃ  cáº¥u hÃ¬nh tháº­n trá»ng theo pháº§n cá»©ng vÃ  kÃ­ch thÆ°á»›c dá»¯ liá»‡u, khÃ´ng pháº£i báº±ng chá»©ng Ä‘áº¡t tá»‘i Æ°u toÃ n cá»¥c; hÃ£y kiá»ƒm tra validation/test."
            .to_string(),
    ]
}

/// Attach an optional auto report to a JSON response object.
pub fn attach_auto_report(mut value: Value, report: Option<AutoReport>) -> Value {
    if let (Some(object), Some(report)) = (value.as_object_mut(), report) {
        object.insert("auto_config".to_string(), report.to_value());
    }
    value
}

pub fn hardware_profile() -> HardwareProfile {
    let detected_visible_cores = std::thread::available_parallelism()
        .map(|value| value.get())
        .unwrap_or(1)
        .max(1);
    let host_logical_cores = host_cpu_count().unwrap_or(detected_visible_cores).max(1);
    let visible_logical_cores = detected_visible_cores.min(host_logical_cores).max(1);
    let (detected_cpu_limit, containerized) = container_cpu_limit();
    let cpu_limit_cores = detected_cpu_limit.map(|limit| limit.min(visible_logical_cores as f64));
    let effective_cores = cpu_limit_cores
        .map(|limit| limit.floor().max(1.0) as usize)
        .unwrap_or(visible_logical_cores)
        .min(visible_logical_cores)
        .max(1);
    let logical_cores = effective_cores;
    let (host_total_memory_mb, host_available_memory_mb) = memory_info_mb();
    let (total_memory_mb, available_memory_mb) =
        container_memory_limits(host_total_memory_mb, host_available_memory_mb);
    let memory_reserve_mb = total_memory_mb
        .map(|total| (total / 12).max(1024))
        .unwrap_or(1024);
    let memory_budget_mb = safe_training_memory_budget(available_memory_mb, memory_reserve_mb);
    let gpu_devices = gpu_inventory().clone();
    let gpu_memory_total_mb = gpu_devices
        .iter()
        .filter_map(|device| device.memory_total_mb)
        .max();
    let gpu_memory_budget_mb =
        gpu_memory_total_mb.map(|total| total.saturating_sub(1024).saturating_mul(60) / 100);
    let mut notes = vec![
        if gpu_devices.is_empty() {
            "KhÃ´ng phÃ¡t hiá»‡n GPU rá»i/tÄƒng tá»‘c; huáº¥n luyá»‡n dÃ¹ng CPU.".to_string()
        } else {
            format!(
                "PhÃ¡t hiá»‡n {} GPU nhÆ°ng báº£n build hiá»‡n táº¡i chÆ°a cÃ³ backend train GPU; huáº¥n luyá»‡n váº«n dÃ¹ng CPU.",
                gpu_devices.len()
            )
        },
        format!(
            "PhÃ¡t hiá»‡n {host_logical_cores} luá»“ng host; giá»›i háº¡n hiá»‡u lá»±c cho tiáº¿n trÃ¬nh lÃ  {logical_cores} luá»“ng. CÃ¡c vÃ²ng train hiá»‡n váº«n Ä‘Æ¡n luá»“ng."
        ),
    ];
    if total_memory_mb.is_none() {
        notes.push(format!(
            "KhÃ´ng Ä‘á»c Ä‘Æ°á»£c tá»•ng RAM cá»§a há»‡ Ä‘iá»u hÃ nh; dÃ¹ng ngÃ¢n sÃ¡ch tháº­n trá»ng {FALLBACK_MEMORY_BUDGET_MB} MB."
        ));
    }
    if containerized {
        notes.push(
            "Äang cháº¡y trong container/cgroup; RAM vÃ  CPU Ä‘Æ°á»£c giá»›i háº¡n theo quota cá»§a container."
                .to_string(),
        );
    }
    HardwareProfile {
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        cpu_model: cpu_model(),
        host_logical_cores,
        cpu_limit_cores,
        logical_cores,
        total_memory_mb,
        available_memory_mb,
        // GPU inventory is reported separately; no training backend in this build can use it.
        accelerator: "cpu".to_string(),
        gpu_available: !gpu_devices.is_empty(),
        gpu_devices,
        gpu_memory_total_mb,
        gpu_memory_budget_mb,
        gpu_backend_supported: false,
        containerized,
        training_parallelism: "single_threaded".to_string(),
        memory_budget_mb,
        memory_reserve_mb,
        notes,
    }
}

pub fn hardware_json() -> Value {
    serde_json::to_value(hardware_profile()).unwrap_or(Value::Null)
}

/// Read current resource telemetry and produce a conservative runtime decision.
/// Unknown GPU telemetry never implies that the GPU is safe or usable.
/// Refuse to start a new training run when available telemetry reports a critical
/// RAM condition or an overheated GPU. This is a start-time guard, not live cancellation.
pub fn training_preflight() -> Result<RuntimeSafetySnapshot, String> {
    let snapshot = runtime_safety_snapshot();
    if snapshot.training_action == "pause_and_checkpoint" {
        return Err(format!(
            "Training refused by resource safety guard: {}; available RAM: {:?} MB; GPU temperature: {:?}?C",
            snapshot.reasons.join(" "),
            snapshot.available_memory_mb,
            snapshot.gpu_temperature_c
        ));
    }
    Ok(snapshot)
}

pub fn runtime_safety_snapshot() -> RuntimeSafetySnapshot {
    let (total_memory_mb, available_memory_mb) = memory_info_mb();
    let gpu = gpu_runtime_telemetry();
    let profile = hardware_profile();
    let (memory_pressure, memory_critical, memory_constrained) =
        memory_pressure(total_memory_mb, available_memory_mb);
    let mut reasons = Vec::new();
    let gpu_hot = gpu
        .temperature_c
        .is_some_and(|temperature| temperature >= 85);
    let gpu_warm = gpu
        .temperature_c
        .is_some_and(|temperature| temperature >= 80);
    let gpu_memory_high = matches!((gpu.memory_used_mb, gpu.memory_total_mb), (Some(used), Some(total)) if total > 0 && used.saturating_mul(100) / total >= 90);

    let training_action = if memory_critical || gpu_hot {
        reasons.push(if memory_critical {
            "RAM kh? d?ng ? m?c nguy hi?m; c?n t?m d?ng v? l?u checkpoint.".to_string()
        } else {
            "GPU ??t t? 85?C; c?n t?m d?ng t?c v? GPU v? ch? nhi?t ?? gi?m.".to_string()
        });
        "pause_and_checkpoint"
    } else if memory_constrained || gpu_warm || gpu_memory_high {
        if memory_constrained {
            reasons.push("RAM kh? d?ng th?p; gi?m batch size v? s? worker.".to_string());
        }
        if gpu_warm {
            reasons.push("GPU ??t t? 80?C; gi?m t?i GPU v? theo d?i nhi?t ??.".to_string());
        }
        if gpu_memory_high {
            reasons.push(
                "VRAM ?? s? d?ng ?t nh?t 90%; gi?m batch ho?c chuy?n workload sang CPU."
                    .to_string(),
            );
        }
        "throttle"
    } else {
        reasons.push("Ch?a ph?t hi?n ng??ng c?nh b?o t? c?c c?m bi?n hi?n c?.".to_string());
        "proceed_with_limits"
    };

    let recommended_accelerator = if profile.gpu_backend_supported
        && gpu.telemetry_available
        && !gpu_hot
        && !gpu_memory_high
        && !memory_critical
    {
        "gpu_or_hybrid"
    } else {
        "cpu_fallback"
    };
    if !gpu.telemetry_available {
        reasons.push("Kh?ng ??c ???c telemetry GPU; kh?ng c?p GPU cho job t? ??ng.".to_string());
    } else if !profile.gpu_backend_supported {
        reasons
            .push("GPU ?? nh?n di?n nh?ng backend hu?n luy?n GPU ch?a ???c t?ch h?p.".to_string());
    }

    RuntimeSafetySnapshot {
        sampled_at_unix: SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_secs(),
        total_memory_mb,
        available_memory_mb,
        memory_pressure,
        gpu_utilization_percent: gpu.utilization_percent,
        gpu_memory_used_mb: gpu.memory_used_mb,
        gpu_memory_total_mb: gpu.memory_total_mb,
        gpu_temperature_c: gpu.temperature_c,
        gpu_power_watts: gpu.power_watts,
        gpu_telemetry_available: gpu.telemetry_available,
        training_action: training_action.to_string(),
        // Current kernels are single-threaded; do not advertise unused CPU workers.
        recommended_cpu_workers: usize::from(training_action != "pause_and_checkpoint"),
        recommended_accelerator: recommended_accelerator.to_string(),
        reasons,
    }
}

#[derive(Default)]
struct GpuRuntimeTelemetry {
    utilization_percent: Option<u32>,
    memory_used_mb: Option<u64>,
    memory_total_mb: Option<u64>,
    temperature_c: Option<u32>,
    power_watts: Option<f64>,
    telemetry_available: bool,
}

fn gpu_runtime_telemetry() -> GpuRuntimeTelemetry {
    let Some(output) = command_output(
        "nvidia-smi",
        &[
            "--query-gpu=utilization.gpu,memory.used,memory.total,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ],
    ) else {
        return GpuRuntimeTelemetry::default();
    };
    let Some(line) = output.lines().next() else {
        return GpuRuntimeTelemetry::default();
    };
    let fields = line.split(',').map(str::trim).collect::<Vec<_>>();
    if fields.len() < 5 {
        return GpuRuntimeTelemetry::default();
    }
    let parse_u32 = |index: usize| fields.get(index)?.parse::<u32>().ok();
    let parse_u64 = |index: usize| fields.get(index)?.parse::<u64>().ok();
    GpuRuntimeTelemetry {
        utilization_percent: parse_u32(0),
        memory_used_mb: parse_u64(1),
        memory_total_mb: parse_u64(2),
        temperature_c: parse_u32(3),
        power_watts: fields.get(4).and_then(|value| value.parse::<f64>().ok()),
        telemetry_available: true,
    }
}

fn memory_pressure(total: Option<u64>, available: Option<u64>) -> (String, bool, bool) {
    let Some(available) = available else {
        return ("unknown".to_string(), false, true);
    };
    let critical_threshold = total.map(|value| (value / 50).max(512)).unwrap_or(512);
    let constrained_threshold = total.map(|value| (value / 12).max(1024)).unwrap_or(1024);
    if available <= critical_threshold {
        ("critical".to_string(), true, true)
    } else if available <= constrained_threshold {
        ("constrained".to_string(), false, true)
    } else {
        ("normal".to_string(), false, false)
    }
}

#[cfg(test)]
fn memory_budget_mb(total_mb: Option<u64>, available_mb: Option<u64>) -> u64 {
    let usable = available_mb
        .filter(|value| *value > 0)
        .or_else(|| total_mb.filter(|value| *value > 0))
        .unwrap_or(FALLBACK_MEMORY_BUDGET_MB);
    usable.clamp(MIN_MEMORY_BUDGET_MB, MAX_MEMORY_BUDGET_MB)
}

pub fn memory_budget_mb_for(hardware: &HardwareProfile) -> u64 {
    hardware.memory_budget_mb
}

/// Keep a fixed and proportional reserve for the operating system, desktop apps,
/// filesystem cache and sudden memory spikes. Only 60% of the remainder is
/// exposed to a training job; unknown measurements fall back conservatively.
fn safe_training_memory_budget(available_mb: Option<u64>, reserve_mb: u64) -> u64 {
    let available = available_mb
        .filter(|value| *value > 0)
        .unwrap_or(FALLBACK_MEMORY_BUDGET_MB);
    let after_reserve = available.saturating_sub(reserve_mb);
    let budget =
        (after_reserve.saturating_mul(60) / 100).clamp(MIN_MEMORY_BUDGET_MB, MAX_MEMORY_BUDGET_MB);
    budget.min(available)
}

fn cpu_model() -> Option<String> {
    #[cfg(windows)]
    if let Ok(identifier) = std::env::var("PROCESSOR_IDENTIFIER") {
        let trimmed = identifier.trim();
        if !trimmed.is_empty() {
            return Some(trimmed.to_string());
        }
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    if let Ok(text) = fs::read_to_string("/proc/cpuinfo") {
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("model name") {
                if let Some((_, value)) = rest.split_once(':') {
                    let value = value.trim();
                    if !value.is_empty() {
                        return Some(value.to_string());
                    }
                }
            }
        }
    }
    #[cfg(target_os = "macos")]
    if let Some(value) = command_output("sysctl", &["-n", "machdep.cpu.brand_string"]) {
        if !value.trim().is_empty() {
            return Some(value.trim().to_string());
        }
    }
    None
}

fn command_output(program: &str, args: &[&str]) -> Option<String> {
    let output = Command::new(program).args(args).output().ok()?;
    output
        .status
        .success()
        .then(|| String::from_utf8_lossy(&output.stdout).trim().to_string())
}

fn host_cpu_count() -> Option<usize> {
    #[cfg(windows)]
    if let Some(value) = std::env::var("NUMBER_OF_PROCESSORS")
        .ok()
        .and_then(|raw| raw.parse::<usize>().ok())
    {
        if value > 0 {
            return Some(value);
        }
    }
    #[cfg(any(target_os = "linux", target_os = "android"))]
    if let Ok(text) = fs::read_to_string("/proc/cpuinfo") {
        let count = text
            .lines()
            .filter(|line| line.starts_with("processor") && line.split_once(':').is_some())
            .count();
        if count > 0 {
            return Some(count);
        }
    }
    #[cfg(target_os = "macos")]
    if let Some(value) =
        command_output("sysctl", &["-n", "hw.logicalcpu"]).and_then(|raw| raw.parse::<usize>().ok())
    {
        if value > 0 {
            return Some(value);
        }
    }
    None
}

fn container_cpu_limit() -> (Option<f64>, bool) {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        if let Ok(value) = fs::read_to_string("/sys/fs/cgroup/cpu.max") {
            let mut parts = value.split_whitespace();
            if let (Some(quota), Some(period)) = (parts.next(), parts.next()) {
                if quota != "max" {
                    if let (Ok(quota), Ok(period)) = (quota.parse::<f64>(), period.parse::<f64>()) {
                        if quota > 0.0 && period > 0.0 {
                            return (Some(quota / period), true);
                        }
                    }
                }
            }
        }
        let quota = fs::read_to_string("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").ok();
        let period = fs::read_to_string("/sys/fs/cgroup/cpu/cpu.cfs_period_us").ok();
        if let (Some(quota), Some(period)) = (quota, period) {
            if let (Ok(quota), Ok(period)) =
                (quota.trim().parse::<f64>(), period.trim().parse::<f64>())
            {
                if quota > 0.0 && period > 0.0 {
                    return (Some(quota / period), true);
                }
            }
        }
        let containerized =
            Path::new("/.dockerenv").exists() || std::env::var_os("container").is_some();
        (None, containerized)
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    {
        (None, false)
    }
}

fn container_memory_limits(
    host_total_mb: Option<u64>,
    host_available_mb: Option<u64>,
) -> (Option<u64>, Option<u64>) {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        let read_limit = |path: &str| -> Option<u64> {
            let raw = fs::read_to_string(path).ok()?;
            let value = raw.trim();
            if value == "max" {
                return None;
            }
            value
                .parse::<u64>()
                .ok()
                .filter(|number| *number > 0)
                .map(|bytes| bytes / (1024 * 1024))
        };
        let limit = read_limit("/sys/fs/cgroup/memory.max")
            .or_else(|| read_limit("/sys/fs/cgroup/memory/memory.limit_in_bytes"));
        let current = fs::read_to_string("/sys/fs/cgroup/memory.current")
            .or_else(|_| fs::read_to_string("/sys/fs/cgroup/memory/memory.usage_in_bytes"))
            .ok()
            .and_then(|raw| raw.trim().parse::<u64>().ok())
            .map(|bytes| bytes / (1024 * 1024));
        if let Some(limit) = limit {
            let total = Some(host_total_mb.map(|host| host.min(limit)).unwrap_or(limit));
            let remaining = limit.saturating_sub(current.unwrap_or(0));
            let available = Some(
                host_available_mb
                    .map(|host| host.min(remaining))
                    .unwrap_or(remaining),
            );
            return (total, available);
        }
    }
    (host_total_mb, host_available_mb)
}

fn gpu_inventory() -> &'static Vec<GpuDevice> {
    static INVENTORY: OnceLock<Vec<GpuDevice>> = OnceLock::new();
    INVENTORY.get_or_init(detect_gpu_devices)
}

fn detect_gpu_devices() -> Vec<GpuDevice> {
    let mut devices = Vec::new();
    if let Some(output) = command_output(
        "nvidia-smi",
        &[
            "--query-gpu=name,memory.total",
            "--format=csv,noheader,nounits",
        ],
    ) {
        for line in output.lines() {
            let mut fields = line.splitn(2, ',');
            let name = fields.next().unwrap_or("").trim();
            if name.is_empty() {
                continue;
            }
            let memory_total_mb = fields
                .next()
                .and_then(|value| value.trim().parse::<u64>().ok());
            devices.push(GpuDevice {
                name: name.to_string(),
                vendor: "nvidia".to_string(),
                memory_total_mb,
                detection_source: "nvidia-smi".to_string(),
            });
        }
    }
    #[cfg(target_os = "linux")]
    if devices.is_empty() {
        if let Ok(entries) = fs::read_dir("/sys/class/drm") {
            for entry in entries.flatten() {
                let name = entry.file_name().to_string_lossy().to_string();
                if !name.starts_with("card") || name.contains('-') {
                    continue;
                }
                let device = entry.path().join("device");
                let vendor_id = fs::read_to_string(device.join("vendor")).unwrap_or_default();
                let vendor = match vendor_id.trim() {
                    "0x10de" => "nvidia",
                    "0x1002" => "amd",
                    "0x8086" => "intel",
                    _ => "unknown",
                };
                let product = fs::read_to_string(device.join("device")).unwrap_or_default();
                if vendor == "unknown" || product.trim().is_empty() {
                    continue;
                }
                let memory_total_mb = fs::read_to_string(device.join("mem_info_vram_total"))
                    .ok()
                    .and_then(|raw| raw.trim().parse::<u64>().ok())
                    .map(|bytes| bytes / (1024 * 1024));
                devices.push(GpuDevice {
                    name: format!("{} GPU ({})", vendor.to_uppercase(), product.trim()),
                    vendor: vendor.to_string(),
                    memory_total_mb,
                    detection_source: "linux-drm-sysfs".to_string(),
                });
            }
        }
    }
    #[cfg(windows)]
    if devices.is_empty() {
        let script = "Get-CimInstance Win32_VideoController | Select-Object Name,@{Name='MemoryMB';Expression={if ($_.AdapterRAM) {[math]::Round($_.AdapterRAM/1MB)} else {$null}}} | ConvertTo-Json -Compress";
        if let Some(output) = command_output(
            "powershell.exe",
            &["-NoProfile", "-NonInteractive", "-Command", script],
        ) {
            let value: Value = serde_json::from_str(&output).unwrap_or(Value::Null);
            let rows = value.as_array().cloned().unwrap_or_else(|| {
                if value.is_object() {
                    vec![value]
                } else {
                    Vec::new()
                }
            });
            for row in rows {
                let name = row.get("Name").and_then(Value::as_str).unwrap_or("").trim();
                if name.is_empty() {
                    continue;
                }
                let lower = name.to_ascii_lowercase();
                let vendor = if lower.contains("nvidia") {
                    "nvidia"
                } else if lower.contains("amd") || lower.contains("radeon") {
                    "amd"
                } else if lower.contains("intel") {
                    "intel"
                } else {
                    "unknown"
                };
                let memory_total_mb = row
                    .get("MemoryMB")
                    .and_then(|value| {
                        value
                            .as_u64()
                            .or_else(|| value.as_f64().map(|number| number.max(0.0) as u64))
                    })
                    .filter(|value| *value > 0);
                devices.push(GpuDevice {
                    name: name.to_string(),
                    vendor: vendor.to_string(),
                    memory_total_mb,
                    detection_source: "windows-cim".to_string(),
                });
            }
        }
    }
    #[cfg(target_os = "macos")]
    if devices.is_empty() {
        if let Some(output) = command_output("system_profiler", &["SPDisplaysDataType", "-json"]) {
            let value: Value = serde_json::from_str(&output).unwrap_or(Value::Null);
            if let Some(rows) = value.get("SPDisplaysDataType").and_then(Value::as_array) {
                for row in rows {
                    let name = row
                        .get("sppci_model")
                        .and_then(Value::as_str)
                        .unwrap_or("GPU");
                    let vendor = if name.to_ascii_lowercase().contains("apple") {
                        "apple"
                    } else if name.to_ascii_lowercase().contains("amd") {
                        "amd"
                    } else {
                        "unknown"
                    };
                    devices.push(GpuDevice {
                        name: name.to_string(),
                        vendor: vendor.to_string(),
                        memory_total_mb: None,
                        detection_source: "macos-system-profiler".to_string(),
                    });
                }
            }
        }
    }
    devices
}

#[cfg(windows)]
fn memory_info_mb() -> (Option<u64>, Option<u64>) {
    #[repr(C)]
    #[allow(non_snake_case)]
    struct MemoryStatusEx {
        dwLength: u32,
        dwMemoryLoad: u32,
        ullTotalPhys: u64,
        ullAvailPhys: u64,
        ullTotalPageFile: u64,
        ullAvailPageFile: u64,
        ullTotalVirtual: u64,
        ullAvailVirtual: u64,
        ullAvailExtendedVirtual: u64,
    }

    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(buffer: *mut MemoryStatusEx) -> i32;
    }

    let mut status = MemoryStatusEx {
        dwLength: std::mem::size_of::<MemoryStatusEx>() as u32,
        dwMemoryLoad: 0,
        ullTotalPhys: 0,
        ullAvailPhys: 0,
        ullTotalPageFile: 0,
        ullAvailPageFile: 0,
        ullTotalVirtual: 0,
        ullAvailVirtual: 0,
        ullAvailExtendedVirtual: 0,
    };
    let ok = unsafe { GlobalMemoryStatusEx(&mut status) };
    if ok == 0 {
        return (None, None);
    }
    let to_mb = |bytes: u64| bytes / (1024 * 1024);
    (
        (status.ullTotalPhys > 0).then(|| to_mb(status.ullTotalPhys)),
        (status.ullAvailPhys > 0).then(|| to_mb(status.ullAvailPhys)),
    )
}

#[cfg(any(target_os = "linux", target_os = "android"))]
fn memory_info_mb() -> (Option<u64>, Option<u64>) {
    let Ok(text) = fs::read_to_string("/proc/meminfo") else {
        return (None, None);
    };
    let mut total_kb = None;
    let mut available_kb = None;
    let mut free_kb = None;
    for line in text.lines() {
        let mut parts = line.split_whitespace();
        let Some(key) = parts.next() else { continue };
        let Some(value) = parts.next().and_then(|raw| raw.parse::<u64>().ok()) else {
            continue;
        };
        match key.trim_end_matches(':') {
            "MemTotal" => total_kb = Some(value),
            "MemAvailable" => available_kb = Some(value),
            "MemFree" => free_kb = Some(value),
            _ => {}
        }
    }
    let to_mb = |kb: u64| kb / 1024;
    (total_kb.map(to_mb), available_kb.or(free_kb).map(to_mb))
}

#[cfg(not(any(windows, target_os = "linux", target_os = "android")))]
fn memory_info_mb() -> (Option<u64>, Option<u64>) {
    #[cfg(target_os = "macos")]
    {
        let total = command_output("sysctl", &["-n", "hw.memsize"])
            .and_then(|value| value.parse::<u64>().ok())
            .map(|bytes| bytes / (1024 * 1024));
        let available = command_output("vm_stat", &[]).and_then(|output| {
            let page_size = output
                .lines()
                .next()?
                .split("page size of ")
                .nth(1)?
                .split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()?;
            let pages = output
                .lines()
                .filter_map(|line| {
                    let (key, value) = line.split_once(':')?;
                    if ![
                        "Pages free",
                        "Pages inactive",
                        "Pages speculative",
                        "Pages purgeable",
                    ]
                    .contains(&key.trim())
                    {
                        return None;
                    }
                    value.trim().trim_end_matches('.').parse::<u64>().ok()
                })
                .sum::<u64>();
            Some(pages.saturating_mul(page_size) / (1024 * 1024))
        });
        return (total, available);
    }
    #[allow(unreachable_code)]
    (None, None)
}

fn clamp_usize(value: usize, min: usize, max: usize) -> usize {
    value.clamp(min, max)
}

// ---------------------------------------------------------------------------
// Image Lab
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Serialize)]
pub struct ImageDatasetHint {
    pub classes: usize,
    pub images: usize,
}

impl ImageDatasetHint {
    pub fn synthetic_default() -> Self {
        Self {
            classes: 3,
            images: 72,
        }
    }

    pub fn from_dir(dir: &Path) -> Self {
        let Ok(entries) = fs::read_dir(dir) else {
            return Self::default();
        };
        let mut classes = 0usize;
        let mut images = 0usize;
        for entry in entries.flatten() {
            let Ok(file_type) = entry.file_type() else {
                continue;
            };
            if !file_type.is_dir() {
                continue;
            }
            let Ok(files) = fs::read_dir(entry.path()) else {
                continue;
            };
            let count = files
                .flatten()
                .filter(|file| file.file_type().map(|kind| kind.is_file()).unwrap_or(false))
                .filter(|file| {
                    file.path()
                        .extension()
                        .and_then(|ext| ext.to_str())
                        .is_some_and(|ext| {
                            matches!(
                                ext.to_ascii_lowercase().as_str(),
                                "png" | "jpg" | "jpeg" | "bmp"
                            )
                        })
                })
                .count();
            if count > 0 {
                classes += 1;
                images += count;
            }
        }
        Self { classes, images }
    }

    pub fn to_value(&self) -> Value {
        json!({
            "classes": self.classes,
            "images": self.images,
            "images_per_class": if self.classes > 0 { self.images as f64 / self.classes as f64 } else { 0.0 },
        })
    }

    pub fn normalized(&self) -> Self {
        if self.classes == 0 || self.images == 0 {
            Self::synthetic_default()
        } else {
            self.clone()
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ImageDatasetAuto {
    pub per_class: usize,
    pub image_size: usize,
    pub seed: u64,
}

pub fn tune_image_dataset(hardware: &HardwareProfile) -> (ImageDatasetAuto, Vec<String>) {
    let budget = memory_budget_mb_for(hardware);
    let per_class = if budget < 128 { 16 } else { 24 };
    let image_size = if budget < 128 { 24 } else { 32 };
    let auto = ImageDatasetAuto {
        per_class,
        image_size,
        seed: 42,
    };
    let rationale = vec![
        format!(
            "PhÃ¡t hiá»‡n {} lÃµi logic, ngÃ¢n sÃ¡ch RAM {} MB: táº¡o {} áº£nh/class á»Ÿ {} px lÃ  Ä‘á»§ Ä‘á»ƒ huáº¥n luyá»‡n classifier/VAE nhá» mÃ  khÃ´ng tá»‘n nhiá»u thá»i gian CPU.",
            hardware.logical_cores, budget, per_class, image_size
        ),
        "Sinh áº£nh tá»•ng há»£p lÃ  thao tÃ¡c ghi tá»‡p nháº¹, khÃ´ng dÃ¹ng GPU; giá»¯ seed 42 Ä‘á»ƒ tÃ¡i láº­p káº¿t quáº£.".to_string(),
        "Má»—i class cáº§n Ã­t nháº¥t 2 áº£nh Ä‘á»ƒ chia train/validation; áº£nh táº£i lÃªn cá»§a ngÆ°á»i dÃ¹ng váº«n Ä‘Æ°á»£c giá»¯ nguyÃªn.".to_string(),
    ];
    (auto, rationale)
}

#[derive(Debug, Clone, Serialize)]
pub struct ImageClassifierAuto {
    pub epochs: usize,
    pub image_size: usize,
    pub hidden_size: usize,
    pub learning_rate: f64,
    pub batch_size: usize,
    pub l2: f64,
    pub val_fraction: f64,
    pub seed: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ImageVaeAuto {
    pub epochs: usize,
    pub image_size: usize,
    pub hidden_size: usize,
    pub latent_dim: usize,
    pub learning_rate: f64,
    pub beta: f64,
    pub batch_size: usize,
    pub val_fraction: f64,
    pub seed: u64,
}

fn image_size_for(hardware: &HardwareProfile, hint: &ImageDatasetHint) -> usize {
    let budget = memory_budget_mb_for(hardware);
    let images = hint.images;
    if budget < 256 {
        16
    } else if images >= 3000 {
        24
    } else if images >= 1200 {
        20
    } else {
        16
    }
}

fn image_batch_for(
    hardware: &HardwareProfile,
    train_count: usize,
    image_size: usize,
    hidden_size: usize,
) -> usize {
    let base = if train_count < 256 {
        16
    } else if train_count < 1024 {
        32
    } else if train_count < 8192 {
        64
    } else {
        128
    };
    // One hidden activation matrix per sample (16 bytes per unit accounts for
    // activations/gradients in f64) inside a small slice of the RAM budget.
    let bytes_per_sample = (image_size * image_size * hidden_size * 16).max(1) as u128;
    let working_budget = (memory_budget_mb_for(hardware) as u128) * 1024 * 1024 / 32;
    let memory_cap = (working_budget / bytes_per_sample).max(1) as usize;
    let capped = base.min(memory_cap).min(4096);
    capped.max(1).min(train_count.max(1))
}

fn image_train_estimate(hint: &ImageDatasetHint) -> usize {
    ((hint.images as f64) * 0.8).round().max(1.0) as usize
}

pub fn tune_image_classifier(
    hardware: &HardwareProfile,
    hint: &ImageDatasetHint,
) -> (ImageClassifierAuto, Vec<String>) {
    let hint = hint.normalized();
    let images = hint.images.max(1);
    let classes = hint.classes.max(1);
    let per_class = images / classes;
    let image_size = image_size_for(hardware, &hint);
    let train_count = image_train_estimate(&hint);
    let hidden_size = if memory_budget_mb_for(hardware) < 256 {
        24
    } else if per_class >= 400 || images >= 2500 {
        64
    } else if per_class >= 100 || images >= 600 {
        48
    } else {
        32
    };
    let batch_size = image_batch_for(hardware, train_count, image_size, hidden_size);
    let batches_per_epoch = train_count.div_ceil(batch_size).max(1);
    let target_updates = 120usize;
    let max_epochs = if images < 16 { 40 } else { 80 };
    let epochs = clamp_usize(
        (target_updates as f64 / batches_per_epoch as f64).round() as usize,
        10,
        max_epochs,
    );
    let learning_rate = if hidden_size <= 32 {
        0.01
    } else if hidden_size <= 48 {
        0.007
    } else {
        0.005
    };
    let l2 = if images < 40 {
        0.0003
    } else if images >= 2000 {
        0.00005
    } else {
        0.0001
    };
    let auto = ImageClassifierAuto {
        epochs,
        image_size,
        hidden_size,
        learning_rate,
        batch_size,
        l2,
        val_fraction: 0.2,
        seed: 42,
    };
    let rationale = vec![
        format!(
            "Dá»¯ liá»‡u quÃ©t Ä‘Æ°á»£c: {} áº£nh / {} class (~{:.0} áº£nh/class), Æ°á»›c tÃ­nh {} áº£nh train; chá»n áº£nh xÃ¡m {} px vÃ  MLP hidden {}.",
            images, classes, hint.images as f64 / classes as f64, train_count, image_size, hidden_size
        ),
        format!(
            "Batch {} ({} batch/epoch) â†’ {} epoch Ä‘á»ƒ Ä‘áº¡t khoáº£ng {} cáº­p nháº­t Adam; giá»›i háº¡n theo ngÃ¢n sÃ¡ch RAM {} MB vÃ  bá»™ nhá»› Ä‘á»‡m activation.",
            batch_size, batches_per_epoch, epochs, batches_per_epoch * epochs, memory_budget_mb_for(hardware)
        ),
        format!(
            "Learning rate {} vÃ  L2 {} Ä‘Æ°á»£c chá»n theo kÃ­ch thÆ°á»›c máº¡ng/dá»¯ liá»‡u Ä‘á»ƒ á»•n Ä‘á»‹nh vá»›i Adam; validation fraction 0.2 vÃ  seed 42 giá»¯ tÃ¡i láº­p.",
            learning_rate, l2
        ),
        "Backend huáº¥n luyá»‡n Ä‘Æ¡n luá»“ng trÃªn CPU; khÃ´ng cÃ³ GPU hay CNN/pretrained weights Ä‘á»ƒ táº­n dá»¥ng thÃªm.".to_string(),
    ];
    (auto, rationale)
}

pub fn tune_image_vae(
    hardware: &HardwareProfile,
    hint: &ImageDatasetHint,
) -> (ImageVaeAuto, Vec<String>) {
    let hint = hint.normalized();
    let images = hint.images.max(1);
    let classes = hint.classes.max(1);
    let per_class = images / classes;
    let image_size = image_size_for(hardware, &hint);
    let train_count = image_train_estimate(&hint);
    let hidden_size = if memory_budget_mb_for(hardware) < 256 {
        32
    } else if per_class >= 400 || images >= 2500 {
        64
    } else if per_class >= 150 || images >= 1000 {
        56
    } else {
        48
    };
    let latent_dim = clamp_usize(classes + 3, 4, 16).min((image_size * image_size / 8).max(1));
    let batch_size = image_batch_for(hardware, train_count, image_size, hidden_size);
    let batches_per_epoch = train_count.div_ceil(batch_size).max(1);
    let target_updates = 100usize;
    let max_epochs = if images < 16 { 36 } else { 60 };
    let epochs = clamp_usize(
        (target_updates as f64 / batches_per_epoch as f64).round() as usize,
        8,
        max_epochs,
    );
    let learning_rate = if hidden_size <= 48 { 0.01 } else { 0.006 };
    let auto = ImageVaeAuto {
        epochs,
        image_size,
        hidden_size,
        latent_dim,
        learning_rate,
        beta: 0.02,
        batch_size,
        val_fraction: 0.2,
        seed: 42,
    };
    let rationale = vec![
        format!(
            "Dá»¯ liá»‡u quÃ©t Ä‘Æ°á»£c: {} áº£nh / {} class (~{:.0} áº£nh/class); chá»n áº£nh {} px, encoder/decoder hidden {}, latent {} chiá»u.",
            images, classes, hint.images as f64 / classes as f64, image_size, hidden_size, latent_dim
        ),
        format!(
            "Batch {} ({} batch/epoch) â†’ {} epoch Ä‘á»ƒ Ä‘áº¡t khoáº£ng {} cáº­p nháº­t Adam trong ngÃ¢n sÃ¡ch RAM {} MB.",
            batch_size, batches_per_epoch, epochs, batches_per_epoch * epochs, memory_budget_mb_for(hardware)
        ),
        format!(
            "Learning rate {} vÃ  beta KL 0.02 lÃ  má»©c á»•n Ä‘á»‹nh cho VAE nhá»; seed 42 giá»¯ tÃ¡i láº­p.",
            learning_rate
        ),
        "VAE hiá»‡n cháº¡y Ä‘Æ¡n luá»“ng trÃªn CPU; sá»‘ lÃµi logic chá»‰ dÃ¹ng Ä‘á»ƒ Æ°á»›c lÆ°á»£ng ngÃ¢n sÃ¡ch, khÃ´ng tÄƒng tá»‘c song song.".to_string(),
    ];
    (auto, rationale)
}

#[derive(Debug, Clone, Serialize)]
pub struct ImageGenerateAuto {
    pub samples_per_class: usize,
    pub scale: u32,
    pub seed: u64,
}

pub fn tune_image_generate(hardware: &HardwareProfile) -> (ImageGenerateAuto, Vec<String>) {
    let auto = ImageGenerateAuto {
        samples_per_class: 2,
        scale: 4,
        seed: 42,
    };
    let rationale = vec![
        "Sinh áº£nh chá»‰ lÃ  forward pass VAE nhá» trÃªn CPU; giá»¯ 2 máº«u/class, scale 4 (áº£nh 64Ã—64) vÃ  seed 42 Ä‘á»ƒ Ä‘á»§ xem máº«u mÃ  khÃ´ng tá»‘n RAM.".to_string(),
        format!(
            "PhÃ¡t hiá»‡n {} lÃµi logic, ngÃ¢n sÃ¡ch RAM {} MB; khÃ´ng cÃ³ GPU nÃªn khÃ´ng tÄƒng batch sinh áº£nh.",
            hardware.logical_cores,
            memory_budget_mb_for(hardware)
        ),
    ];
    (auto, rationale)
}

// ---------------------------------------------------------------------------
// Tabular training
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct TabularHint {
    pub rows: usize,
    pub features: usize,
    pub classes: usize,
}

impl TabularHint {
    pub fn to_value(&self) -> Value {
        json!({
            "rows": self.rows,
            "features": self.features,
            "classes": self.classes,
        })
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct TabularAuto {
    pub epochs: usize,
    pub learning_rate: f64,
    pub batch_size: usize,
    pub l2: f64,
    pub seed: u64,
}

pub fn tune_tabular(
    hardware: &HardwareProfile,
    model_kind: &str,
    hint: &TabularHint,
) -> (TabularAuto, Vec<String>) {
    let rows = hint.rows.max(1);
    let one_shot = matches!(model_kind, "decision_tree" | "random_forest" | "knn");
    if one_shot {
        let batch_size = clamp_usize(rows, 1, 4096);
        let auto = TabularAuto {
            epochs: 1,
            learning_rate: 0.01,
            batch_size,
            l2: 0.001,
            seed: 42,
        };
        let rationale = vec![
            format!(
                "Model '{model_kind}' lÃ  one-shot (fit má»™t láº§n, khÃ´ng láº·p epoch); Ä‘áº·t epochs=1, batch={} (báº±ng sá»‘ dÃ²ng) vÃ  learning_rate tháº¥p Ä‘á»ƒ cáº¥u hÃ¬nh pháº£n Ã¡nh Ä‘Ãºng cÃ¡ch cháº¡y.",
                batch_size
            ),
            format!(
                "Sá»‘ dÃ²ng {}, {} Ä‘áº·c trÆ°ng, {} class; L2 0.001 chá»‰ lÃ  giÃ¡ trá»‹ máº·c Ä‘á»‹nh an toÃ n (cÃ¢y/KNN khÃ´ng dÃ¹ng gradient).",
                rows, hint.features, hint.classes
            ),
            format!(
                "PhÃ¡t hiá»‡n {} lÃµi logic, ngÃ¢n sÃ¡ch RAM {} MB; model one-shot khÃ´ng cÃ³ tham sá»‘ epoch Ä‘á»ƒ tá»‘i Æ°u thÃªm.",
                hardware.logical_cores,
                memory_budget_mb_for(hardware)
            ),
        ];
        return (auto, rationale);
    }

    let train_rows = ((rows as f64) * 0.6).round().max(1.0) as usize;
    let base_batch = if rows < 400 {
        32
    } else if rows < 4000 {
        64
    } else if rows < 40000 {
        128
    } else {
        256
    };
    let features = hint.features.max(1);
    let working_budget = (memory_budget_mb_for(hardware) as u128) * 1024 * 1024 / 8;
    let bytes_per_sample = (features as u128 * 64 * 8).max(1);
    let memory_cap = (working_budget / bytes_per_sample).max(1) as usize;
    let batch_size = clamp_usize(base_batch.min(memory_cap), 1, 4096).min(train_rows.max(1));
    let batches_per_epoch = train_rows.div_ceil(batch_size).max(1);
    let epochs = clamp_usize(
        (1200.0 / batches_per_epoch as f64).round() as usize,
        20,
        300,
    );
    let learning_rate = match model_kind {
        "neural_network" => 0.05,
        "svm" => 0.1,
        _ => 0.2,
    };
    let l2 = if rows < 2000 { 0.001 } else { 0.0005 };
    let auto = TabularAuto {
        epochs,
        learning_rate,
        batch_size,
        l2,
        seed: 42,
    };
    let rationale = vec![
        format!(
            "Dá»¯ liá»‡u: {} dÃ²ng, {} Ä‘áº·c trÆ°ng, {} class â†’ Æ°á»›c tÃ­nh {} dÃ²ng train (val/test 0.2/0.2).",
            rows, hint.features, hint.classes, train_rows
        ),
        format!(
            "Model '{}' lÃ  gradient: batch {} ({} batch/epoch) â†’ {} epoch Ä‘á»ƒ Ä‘áº¡t khoáº£ng {} cáº­p nháº­t, giá»›i háº¡n theo RAM kháº£ dá»¥ng {} MB.",
            model_kind, batch_size, batches_per_epoch, epochs, batches_per_epoch * epochs, memory_budget_mb_for(hardware)
        ),
        format!(
            "Learning rate {} vÃ  L2 {} chá»n theo model family vÃ  kÃ­ch thÆ°á»›c dá»¯ liá»‡u; seed 42 giá»¯ tÃ¡i láº­p.",
            learning_rate, l2
        ),
        "Huáº¥n luyá»‡n tabular hiá»‡n Ä‘Æ¡n luá»“ng trÃªn CPU; sá»‘ lÃµi logic chá»‰ Ä‘Æ°á»£c dÃ¹ng Ä‘á»ƒ Æ°á»›c lÆ°á»£ng ngÃ¢n sÃ¡ch an toÃ n.".to_string(),
    ];
    (auto, rationale)
}

// ---------------------------------------------------------------------------
// Language training
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct TextHint {
    pub documents: usize,
    pub chars: usize,
}

impl TextHint {
    pub fn from_documents<'a>(documents: impl IntoIterator<Item = &'a str>) -> Self {
        let mut count = 0usize;
        let mut chars = 0usize;
        for text in documents {
            count += 1;
            chars = chars.saturating_add(text.chars().count());
        }
        Self {
            documents: count,
            chars,
        }
    }

    pub fn from_instruction_records<'a>(
        records: impl IntoIterator<Item = (&'a str, &'a str, &'a str)>,
    ) -> Self {
        let mut count = 0usize;
        let mut chars = 0usize;
        for (instruction, input, response) in records {
            count += 1;
            chars = chars
                .saturating_add(instruction.chars().count())
                .saturating_add(input.chars().count())
                .saturating_add(response.chars().count());
        }
        Self {
            documents: count,
            chars,
        }
    }

    pub fn to_value(&self) -> Value {
        json!({
            "documents": self.documents,
            "chars": self.chars,
        })
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct LanguageBigramAuto {
    pub epochs: usize,
    pub learning_rate: f64,
    pub hidden_size: usize,
    pub max_vocab: usize,
    pub seed: u64,
}

pub fn tune_language_bigram(
    hardware: &HardwareProfile,
    hint: &TextHint,
) -> (LanguageBigramAuto, Vec<String>) {
    let chars = hint.chars.max(1);
    let vocab_cap = clamp_usize(chars / 4, 128, 4000);
    let hidden_size = if chars < 2000 {
        16
    } else if chars < 50_000 {
        32
    } else if memory_budget_mb_for(hardware) >= 512 {
        48
    } else {
        32
    };
    let max_vocab = vocab_cap
        .min((1_000_000 / hidden_size).max(8))
        .clamp(8, 50_000);
    // Every epoch touches roughly this many token pairs; keep total work bounded.
    let estimated_tokens = (chars / 3).max(1);
    let epochs = clamp_usize(
        (40_000.0 / estimated_tokens as f64).round() as usize,
        5,
        120,
    );
    let learning_rate = if hidden_size <= 32 { 0.05 } else { 0.03 };
    let auto = LanguageBigramAuto {
        epochs,
        learning_rate,
        hidden_size,
        max_vocab,
        seed: 42,
    };
    let rationale = vec![
        format!(
            "Corpus: {} tÃ i liá»‡u, {} kÃ½ tá»± â†’ Æ°á»›c tÃ­nh {} token; vocabulary cap {} vÃ  embedding {} chiá»u (giá»›i háº¡n vocabÃ—hidden â‰¤ 1.000.000).",
            hint.documents, hint.chars, estimated_tokens, max_vocab, hidden_size
        ),
        format!(
            "Khoáº£ng 40.000 lÆ°á»£t cáº­p nháº­t token/epoch Ä‘Æ°á»£c chia Ä‘á»u: {} epoch (5â€“120), learning rate {}.",
            epochs, learning_rate
        ),
        format!(
            "PhÃ¡t hiá»‡n {} lÃµi logic, ngÃ¢n sÃ¡ch RAM {} MB; bigram neural cháº¡y Ä‘Æ¡n luá»“ng trÃªn CPU nÃªn epochs bá»‹ giá»›i háº¡n Ä‘á»ƒ trÃ¡nh chá» lÃ¢u.",
            hardware.logical_cores,
            memory_budget_mb_for(hardware)
        ),
    ];
    (auto, rationale)
}

#[derive(Debug, Clone, Serialize)]
pub struct TransformerAuto {
    pub epochs: usize,
    pub learning_rate: f64,
    pub d_model: usize,
    pub n_heads: usize,
    pub n_layers: usize,
    pub max_seq_len: usize,
    pub ff_hidden_size: usize,
    pub max_vocab: usize,
    pub seed: u64,
}

fn tune_transformer_core(
    hardware: &HardwareProfile,
    hint: &TextHint,
    instruction: bool,
) -> (TransformerAuto, Vec<String>) {
    let budget = memory_budget_mb_for(hardware);
    let chars = hint.chars.max(1);
    let d_model = if budget < 128 && chars < 10_000 {
        16
    } else if chars < 600 {
        16
    } else if chars >= 200_000 && budget >= 1024 {
        48
    } else {
        32
    };
    let n_heads = if d_model >= 16 { 4 } else { 2 };
    let n_layers = if chars >= 100_000 && budget >= 1024 {
        2
    } else if chars >= 20_000 && budget >= 2048 {
        2
    } else {
        1
    };
    let avg_doc_chars = (chars / hint.documents.max(1)).max(1);
    // Roughly three characters per Vietnamese/ASCII BPE token; round up to 16.
    let approx_doc_tokens = (avg_doc_chars / 3).max(4);
    let max_seq_len = (((approx_doc_tokens + 15) / 16) * 16).clamp(16, 128);
    let ff_hidden_size = clamp_usize(d_model * 2, 32, 512);
    let minimum_vocab = Tokenizer::minimum_bpe_vocab_size();
    let max_vocab = clamp_usize(chars / 4, minimum_vocab, 4000)
        .min((1_000_000 / d_model).max(minimum_vocab))
        .clamp(minimum_vocab, 50_000);
    let approx_tokens = ((chars + 2) / 3).max(hint.documents.max(1));
    let sequences_per_epoch = (approx_tokens / max_seq_len).max(1);
    let target_updates = if instruction { 80usize } else { 60usize };
    let epochs = clamp_usize(
        (target_updates as f64 / sequences_per_epoch as f64).round() as usize,
        2,
        12,
    );
    let learning_rate = match d_model {
        0..=16 => 0.0015,
        17..=32 => 0.001,
        _ => 0.0007,
    };
    let auto = TransformerAuto {
        epochs,
        learning_rate,
        d_model,
        n_heads,
        n_layers,
        max_seq_len,
        ff_hidden_size,
        max_vocab,
        seed: 42,
    };
    let kind = if instruction {
        "Instruction SFT"
    } else {
        "Transformer pretraining"
    };
    let rationale = vec![
        format!(
            "Dá»¯ liá»‡u: {} má»¥c, {} kÃ½ tá»± (~{} token, Ä‘á»™ dÃ i tÃ i liá»‡u trung bÃ¬nh {} kÃ½ tá»±).",
            hint.documents, hint.chars, approx_tokens, avg_doc_chars
        ),
        format!(
            "{kind}: d_model={}, {} head, {} block, context {}, FFN {}, vocab cap {} â€” Ä‘á»u trong giá»›i háº¡n API vÃ  chia háº¿t head.",
            d_model, n_heads, n_layers, max_seq_len, ff_hidden_size, max_vocab
        ),
        format!(
            "~{} sequence/epoch â†’ {} epoch (2â€“12) vá»›i learning rate {}; tá»•ng cÃ´ng viá»‡c Ä‘Æ°á»£c giá»¯ vá»«a sá»©c CPU Ä‘Æ¡n luá»“ng, ngÃ¢n sÃ¡ch RAM {} MB vÃ  {} lÃµi logic.",
            sequences_per_epoch, epochs, learning_rate, budget, hardware.logical_cores
        ),
        "KhÃ´ng cÃ³ GPU/CUDA trong workspace nÃªn auto khÃ´ng chá»n kiáº¿n trÃºc lá»›n hÆ¡n kháº£ nÄƒng CPU; Ä‘Ã¢y lÃ  cáº¥u hÃ¬nh nhá» Ä‘á»ƒ thá»­ nghiá»‡m, khÃ´ng pháº£i LLM quy mÃ´ lá»›n.".to_string(),
    ];
    (auto, rationale)
}

pub fn tune_language_transformer(
    hardware: &HardwareProfile,
    hint: &TextHint,
) -> (TransformerAuto, Vec<String>) {
    tune_transformer_core(hardware, hint, false)
}

pub fn tune_instruction_sft(
    hardware: &HardwareProfile,
    hint: &TextHint,
) -> (TransformerAuto, Vec<String>) {
    tune_transformer_core(hardware, hint, true)
}

#[derive(Debug, Clone, Serialize)]
pub struct SftExportAuto {
    pub epochs: usize,
    pub learning_rate: f64,
    pub seed: u64,
}

/// `train-from-export` keeps the base checkpoint architecture; only epochs,
/// learning rate and seed are chosen from the verified export size and hardware.
pub fn tune_sft_export(
    hardware: &HardwareProfile,
    hint: &TextHint,
) -> (SftExportAuto, Vec<String>) {
    let chars = hint.chars.max(1);
    let avg_record_chars = (chars / hint.documents.max(1)).max(1);
    let sequences = ((chars / 3) / avg_record_chars.max(16))
        .max(hint.documents / 32)
        .max(1);
    // Tiny SFT exports overfit quickly; keep them to two epochs even when the
    // token-count heuristic would otherwise choose the upper bound.
    let epochs = if hint.documents < 16 {
        2
    } else {
        clamp_usize((60.0 / sequences as f64).round() as usize, 2, 8)
    };
    let learning_rate = if hint.documents < 64 { 0.0003 } else { 0.0002 };
    let auto = SftExportAuto {
        epochs,
        learning_rate,
        seed: 42,
    };
    let rationale = vec![
        format!(
            "Export SFT: {} báº£n ghi train, {} kÃ½ tá»± (~{} sequence/epoch); kiáº¿n trÃºc giá»¯ nguyÃªn theo checkpoint base Ä‘Ã£ xÃ¡c minh provenance.",
            hint.documents, hint.chars, sequences
        ),
        format!(
            "Chá»n {} epoch (2â€“8) vÃ  learning rate {} Ä‘á»ƒ fine-tune nháº¹, trÃ¡nh phÃ¡ vá»¡ trá»ng sá»‘ pretraining; seed 42.",
            epochs, learning_rate
        ),
        format!(
            "PhÃ¡t hiá»‡n {} lÃµi logic, ngÃ¢n sÃ¡ch RAM {} MB; SFT cháº¡y Ä‘Æ¡n luá»“ng trÃªn CPU, khÃ´ng cÃ³ GPU.",
            hardware.logical_cores,
            memory_budget_mb_for(hardware)
        ),
    ];
    (auto, rationale)
}

/// Suggested auto values for status/dashboard previews without running a job.
pub fn preview_value(
    workload: &str,
    hardware: &HardwareProfile,
    hint: Option<&ImageDatasetHint>,
) -> Value {
    match workload {
        WORKLOAD_IMAGE_DATASET => {
            let (auto, _) = tune_image_dataset(hardware);
            json!({ "workload": workload, "selected": auto })
        }
        WORKLOAD_IMAGE_CLASSIFIER => {
            let hint = hint
                .cloned()
                .unwrap_or_else(ImageDatasetHint::synthetic_default)
                .normalized();
            let (auto, _) = tune_image_classifier(hardware, &hint);
            json!({ "workload": workload, "hint": hint.to_value(), "selected": auto })
        }
        WORKLOAD_IMAGE_VAE => {
            let hint = hint
                .cloned()
                .unwrap_or_else(ImageDatasetHint::synthetic_default)
                .normalized();
            let (auto, _) = tune_image_vae(hardware, &hint);
            json!({ "workload": workload, "hint": hint.to_value(), "selected": auto })
        }
        WORKLOAD_IMAGE_GENERATE => {
            let (auto, _) = tune_image_generate(hardware);
            json!({ "workload": workload, "selected": auto })
        }
        _ => json!({ "workload": workload, "selected": Value::Null }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hw(cores: usize, total: Option<u64>, available: Option<u64>) -> HardwareProfile {
        HardwareProfile {
            os: "test".to_string(),
            arch: "x86_64".to_string(),
            cpu_model: Some("Test CPU".to_string()),
            host_logical_cores: cores,
            cpu_limit_cores: None,
            logical_cores: cores,
            total_memory_mb: total,
            available_memory_mb: available,
            accelerator: "cpu".to_string(),
            gpu_available: false,
            gpu_devices: Vec::new(),
            gpu_memory_total_mb: None,
            gpu_memory_budget_mb: None,
            gpu_backend_supported: false,
            containerized: false,
            training_parallelism: "single_threaded".to_string(),
            memory_budget_mb: safe_training_memory_budget(
                available,
                total.map(|value| (value / 12).max(1024)).unwrap_or(1024),
            ),
            memory_reserve_mb: total.map(|value| (value / 12).max(1024)).unwrap_or(1024),
            notes: vec!["cpu only".to_string()],
        }
    }

    #[test]
    fn hardware_profile_is_honest_and_serializable() {
        let profile = hardware_profile();
        assert!(profile.logical_cores >= 1);
        assert!(profile.host_logical_cores >= profile.logical_cores);
        assert_eq!(profile.accelerator, "cpu");
        assert_eq!(profile.gpu_available, !profile.gpu_devices.is_empty());
        assert!(profile.memory_budget_mb <= profile.available_memory_mb.unwrap_or(0));
        assert!(profile.memory_reserve_mb >= 1024);
        assert_eq!(
            profile.gpu_memory_budget_mb,
            profile
                .gpu_memory_total_mb
                .map(|total| total.saturating_sub(1024).saturating_mul(60) / 100)
        );
        assert!(!profile.gpu_backend_supported);
        assert_eq!(
            profile.gpu_memory_total_mb,
            profile
                .gpu_devices
                .iter()
                .filter_map(|gpu| gpu.memory_total_mb)
                .max()
        );
        assert_eq!(profile.training_parallelism, "single_threaded");
        assert!(profile.memory_budget_mb >= MIN_MEMORY_BUDGET_MB);
        assert!(profile.memory_budget_mb <= MAX_MEMORY_BUDGET_MB);
        assert!(profile.notes.iter().any(|note| note.contains("GPU")));
        assert!(profile
            .notes
            .iter()
            .any(|note| note.contains("Ä‘Æ¡n luá»“ng")));
        let value = serde_json::to_value(&profile).unwrap();
        assert_eq!(value["accelerator"], "cpu");
        assert_eq!(value["gpu_available"], !profile.gpu_devices.is_empty());
    }

    #[test]
    fn runtime_memory_pressure_selects_safe_actions() {
        assert_eq!(memory_pressure(Some(16_000), Some(300)).1, true);
        assert_eq!(memory_pressure(Some(16_000), Some(900)).0, "constrained");
        assert_eq!(memory_pressure(Some(16_000), Some(8_000)).0, "normal");
        assert_eq!(safe_training_memory_budget(Some(20), 1024), 20);
    }

    #[test]
    fn memory_budget_uses_available_then_total_then_fallback_and_clamps() {
        assert_eq!(memory_budget_mb(Some(16384), Some(4096)), 4096);
        assert_eq!(memory_budget_mb(Some(16384), None), 8192);
        assert_eq!(memory_budget_mb(Some(32), Some(16)), 64);
        assert_eq!(memory_budget_mb(None, None), FALLBACK_MEMORY_BUDGET_MB);
        assert_eq!(memory_budget_mb_for(&hw(8, Some(1000), Some(0))), 64);
        assert_eq!(safe_training_memory_budget(Some(8192), 1024), 4300);
        assert_eq!(safe_training_memory_budget(Some(512), 1024), 64);
    }

    #[test]
    fn image_dataset_and_generate_defaults_are_stable() {
        let (dataset, rationale) = tune_image_dataset(&hw(8, Some(16384), Some(8192)));
        assert_eq!(dataset.per_class, 24);
        assert_eq!(dataset.image_size, 32);
        assert_eq!(dataset.seed, 42);
        assert!(!rationale.is_empty());
        let low = tune_image_dataset(&hw(2, Some(128), Some(96))).0;
        assert_eq!(low.per_class, 16);
        assert_eq!(low.image_size, 24);
        let (generate, _) = tune_image_generate(&hw(4, Some(8192), Some(4096)));
        assert_eq!(
            (generate.samples_per_class, generate.scale, generate.seed),
            (2, 4, 42)
        );
    }

    #[test]
    fn classifier_auto_respects_limits_and_scales_with_dataset_and_ram() {
        let strong = hw(16, Some(32768), Some(16384));
        let small = tune_image_classifier(
            &strong,
            &ImageDatasetHint {
                classes: 3,
                images: 72,
            },
        )
        .0;
        assert_eq!(small.image_size, 16);
        assert_eq!(small.batch_size, 16);
        assert_eq!(small.epochs, 30);
        assert_eq!(small.hidden_size, 32);
        assert_eq!(small.learning_rate, 0.01);
        assert_eq!(small.l2, 0.0001);
        assert_eq!(small.val_fraction, 0.2);
        // Tiny fixture dataset from the UI smoke test.
        let tiny = tune_image_classifier(
            &strong,
            &ImageDatasetHint {
                classes: 3,
                images: 7,
            },
        )
        .0;
        assert!(tiny.epochs >= 10 && tiny.epochs <= 40);
        // Larger dataset grows capacity, batch and resolution while lowering l2.
        let large = tune_image_classifier(
            &strong,
            &ImageDatasetHint {
                classes: 4,
                images: 4000,
            },
        )
        .0;
        assert_eq!(large.image_size, 24);
        assert_eq!(large.hidden_size, 64);
        assert!(large.batch_size > small.batch_size);
        assert!(large.l2 < small.l2);
        assert!(large.learning_rate < small.learning_rate);
        // Tight RAM caps capacity and batch.
        let low = tune_image_classifier(
            &hw(2, Some(128), Some(96)),
            &ImageDatasetHint {
                classes: 4,
                images: 4000,
            },
        )
        .0;
        assert_eq!(low.hidden_size, 24);
        assert_eq!(low.image_size, 16);
        assert!(low.batch_size < large.batch_size);
        for auto in [&small, &large, &low] {
            let config = hana::image::ImageClassifierConfig {
                epochs: auto.epochs,
                hidden_size: auto.hidden_size,
                learning_rate: auto.learning_rate,
                batch_size: auto.batch_size,
                l2: auto.l2,
                seed: auto.seed,
                augment: false,
            };
            config.validate().unwrap();
            assert!((8..=64).contains(&auto.image_size));
            assert!(auto.val_fraction > 0.0 && auto.val_fraction <= 0.5);
        }
    }

    #[test]
    fn vae_auto_respects_limits_and_scales_with_dataset() {
        let strong = hw(16, Some(32768), Some(16384));
        let small = tune_image_vae(
            &strong,
            &ImageDatasetHint {
                classes: 3,
                images: 72,
            },
        )
        .0;
        assert_eq!(small.image_size, 16);
        assert_eq!(small.hidden_size, 48);
        assert_eq!(small.latent_dim, 6);
        assert_eq!(small.epochs, 25);
        assert_eq!(small.batch_size, 16);
        assert_eq!(small.beta, 0.02);
        let large = tune_image_vae(
            &strong,
            &ImageDatasetHint {
                classes: 6,
                images: 5000,
            },
        )
        .0;
        assert_eq!(large.image_size, 24);
        assert_eq!(large.hidden_size, 64);
        assert_eq!(large.latent_dim, 9);
        assert!(large.learning_rate < small.learning_rate);
        let low = tune_image_vae(
            &hw(2, Some(128), Some(96)),
            &ImageDatasetHint {
                classes: 6,
                images: 5000,
            },
        )
        .0;
        assert_eq!(low.hidden_size, 32);
        for auto in [&small, &large, &low] {
            let config = hana::image::VaeTrainConfig {
                epochs: auto.epochs,
                hidden_size: auto.hidden_size,
                latent_dim: auto.latent_dim,
                learning_rate: auto.learning_rate,
                beta: auto.beta,
                batch_size: auto.batch_size,
                seed: auto.seed,
            };
            config.validate().unwrap();
            assert!((8..=64).contains(&auto.image_size));
            assert!((1..=16).contains(&auto.latent_dim));
        }
    }

    #[test]
    fn tabular_auto_handles_one_shot_and_gradient_models() {
        let strong = hw(12, Some(32768), Some(16384));
        let hint = TabularHint {
            rows: 1500,
            features: 4,
            classes: 3,
        };
        let (softmax, rationale) = tune_tabular(&strong, "softmax_regression", &hint);
        assert_eq!(softmax.batch_size, 64);
        assert_eq!(softmax.epochs, 80);
        assert_eq!(softmax.learning_rate, 0.2);
        assert_eq!(softmax.l2, 0.001);
        assert!(!rationale.is_empty());
        let (nn, _) = tune_tabular(&strong, "neural_network", &hint);
        assert_eq!(nn.learning_rate, 0.05);
        let (tree, _) = tune_tabular(&strong, "random_forest", &hint);
        assert_eq!(tree.epochs, 1);
        assert_eq!(tree.batch_size, 1500);
        let (small, _) = tune_tabular(
            &strong,
            "softmax_regression",
            &TabularHint {
                rows: 80,
                features: 2,
                classes: 2,
            },
        );
        assert_eq!(small.batch_size, 32);
        assert!(small.epochs <= 300 && small.epochs >= 20);
        let (wide, _) = tune_tabular(
            &hw(4, Some(256), Some(128)),
            "neural_network",
            &TabularHint {
                rows: 50_000,
                features: 2000,
                classes: 5,
            },
        );
        assert!(wide.batch_size < 256);
        assert!(wide.batch_size >= 1);
        assert!(wide.l2 > 0.0);
    }

    #[test]
    fn bigram_and_transformer_auto_respect_validated_limits() {
        let strong = hw(16, Some(32768), Some(16384));
        let low = hw(2, Some(128), Some(96));
        let small_hint = TextHint {
            documents: 2,
            chars: 400,
        };
        let large_hint = TextHint {
            documents: 400,
            chars: 500_000,
        };

        let (bigram, _) = tune_language_bigram(&strong, &small_hint);
        assert_eq!(bigram.hidden_size, 16);
        assert_eq!(bigram.max_vocab, 128);
        assert!((5..=120).contains(&bigram.epochs));
        assert!(bigram.max_vocab * bigram.hidden_size <= 1_000_000);
        let (bigram_large, _) = tune_language_bigram(&low, &large_hint);
        assert_eq!(bigram_large.hidden_size, 32);
        assert_eq!(bigram_large.learning_rate, 0.05);
        assert!(bigram_large.max_vocab * bigram_large.hidden_size <= 1_000_000);
        assert!(bigram_large.epochs >= 5);

        for hint in [&small_hint, &large_hint] {
            for profile in [&strong, &low] {
                let (tf, _) = tune_language_transformer(profile, hint);
                assert!(tf.d_model % tf.n_heads == 0);
                assert!((4..=128).contains(&tf.d_model));
                assert!((1..=16).contains(&tf.n_heads));
                assert!((1..=8).contains(&tf.n_layers));
                assert!((2..=256).contains(&tf.max_seq_len));
                assert!((1..=512).contains(&tf.ff_hidden_size));
                assert!((Tokenizer::minimum_bpe_vocab_size()..=50_000).contains(&tf.max_vocab));
                assert!(tf.max_vocab * tf.d_model <= 1_000_000);
                assert!(tf.learning_rate >= 0.00001 && tf.learning_rate <= 0.1);
                assert!((1..=100).contains(&tf.epochs));
            }
        }
        let (tf_small, _) = tune_language_transformer(&strong, &small_hint);
        let (tf_large, _) = tune_language_transformer(&strong, &large_hint);
        assert_eq!(tf_small.d_model, 16);
        assert_eq!(tf_large.d_model, 48);
        assert_eq!(tf_large.n_layers, 2);
        assert!(tf_small.max_seq_len >= 16 && tf_small.max_seq_len < tf_large.max_seq_len);
    }

    #[test]
    fn sft_auto_and_report_shape() {
        let strong = hw(8, Some(16384), Some(8192));
        let hint = TextHint {
            documents: 12,
            chars: 2400,
        };
        let (tf, _) = tune_instruction_sft(&strong, &hint);
        assert!((2..=12).contains(&tf.epochs));
        assert!(tf.d_model % tf.n_heads == 0);
        let (export, rationale) = tune_sft_export(&strong, &hint);
        assert!((2..=8).contains(&export.epochs));
        assert!(export.learning_rate >= 0.000001 && export.learning_rate <= 0.1);
        assert!(!rationale.is_empty());
        let report = AutoReport::new(
            WORKLOAD_INSTRUCTION_SFT,
            &strong,
            hint.to_value(),
            json!({ "epochs": tf.epochs }),
            json!({ "epochs": tf.epochs }),
            vec![],
            rationale,
        );
        let value = report.to_value();
        assert_eq!(value["enabled"], true);
        assert_eq!(value["workload"], WORKLOAD_INSTRUCTION_SFT);
        assert_eq!(value["hardware"]["accelerator"], "cpu");
        assert_eq!(value["hardware"]["gpu_available"], false);
        assert!(value["limitations"].as_array().unwrap().len() >= 2);
    }

    #[test]
    fn image_hint_scan_ignores_other_files_and_missing_directory() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(
            ImageDatasetHint::from_dir(&dir.path().join("missing")).classes,
            0
        );
        fs::create_dir_all(dir.path().join("circle")).unwrap();
        fs::create_dir_all(dir.path().join("square")).unwrap();
        fs::write(dir.path().join("circle/a.PNG"), b"x").unwrap();
        fs::write(dir.path().join("circle/b.jpg"), b"x").unwrap();
        fs::write(dir.path().join("circle/readme.txt"), b"x").unwrap();
        fs::write(dir.path().join("square/c.png"), b"x").unwrap();
        fs::write(dir.path().join("manifest.json"), b"{}").unwrap();
        let hint = ImageDatasetHint::from_dir(dir.path());
        assert_eq!(hint.classes, 2);
        assert_eq!(hint.images, 3);
        let normalized = ImageDatasetHint::default().normalized();
        assert_eq!(normalized.classes, 3);
        assert_eq!(normalized.images, 72);
        let preview = preview_value(
            WORKLOAD_IMAGE_CLASSIFIER,
            &hw(8, Some(16384), Some(8192)),
            Some(&hint),
        );
        assert_eq!(preview["workload"], WORKLOAD_IMAGE_CLASSIFIER);
        assert_eq!(preview["selected"]["epochs"], 40);
        assert_eq!(preview["hint"]["images"], 3);
    }
}
