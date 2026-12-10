//! Native Rust streaming runtime for `fast-dpdfnet` (https://github.com/suyash-singh101/fast-dpdfnet)
//! and upstream `Ceva-IP/DPDFNet` ONNX speech enhancement models.
//!
//! Automatically detects the ONNX model format from custom metadata:
//! - `seq_bt_v1`: chunked/batched streaming models exported by `fast-dpdfnet` (`batched_export.py`)
//! - `t1`: drop-in T=1 optimized models (`graph_opt.py`) and upstream 8/16/48 kHz DPDFNet models

use base64::Engine as _;
use ort::session::builder::GraphOptimizationLevel;
use ort::session::Session;
use ort::value::TensorRef;
use realfft::num_complex::Complex;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};
use serde::Serialize;
use std::collections::{HashSet, VecDeque};
use std::f32::consts::PI;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use crate::dsp::{FRAME, SAMPLE_RATE};

const HF_ONNX_BASE: &str = "https://huggingface.co/Ceva-IP/DPDFNet/resolve/main/onnx";
const ENV_MODEL_OVERRIDE: &str = "CLEAN_MIC_DPDFNET_MODEL";
const DEFAULT_DYNAMIC_CHUNK_T: usize = 4; // 40 ms chunks for seq_bt_v1 dynamic-T models

// ---------------------------------------------------------------- process-wide ORT environment

static ORT_ENV: OnceLock<Result<ort::environment::Environment, String>> = OnceLock::new();

fn ort_env() -> Result<&'static ort::environment::Environment, String> {
    ORT_ENV
        .get_or_init(|| {
            ort::init()
                .with_name("clean-mic")
                .build()
                .map_err(|e| format!("Failed to initialize ONNX Runtime: {e}"))
        })
        .as_ref()
        .map_err(|e| e.clone())
}

// ---------------------------------------------------------------- model registry & discovery

#[derive(Clone, Debug, Serialize)]
pub struct ModelInfo {
    pub format: String,
    pub sample_rate: u32,
    pub chunk_ms: u32,
    pub path: String,
    pub name: String,
}

#[derive(Clone, Debug, Serialize)]
pub struct AvailableModel {
    pub id: String,
    pub name: String,
    pub description: String,
    pub sample_rate: u32,
    pub size_mb: f32,
    pub installed: bool,
    pub optimized: bool,
    pub path: Option<String>,
    pub downloadable: bool,
}

struct ModelPreset {
    id: &'static str,
    name: &'static str,
    description: &'static str,
    sample_rate: u32,
    size_mb: f32,
    upstream_filename: &'static str,
    preferred_filenames: &'static [&'static str],
}

const PRESETS: &[ModelPreset] = &[
    ModelPreset {
        id: "baseline",
        name: "Baseline (16 kHz, fastest)",
        description: "Lowest CPU usage; supports fast-dpdfnet seq_bt_v1 and QInt8 models.",
        sample_rate: 16_000,
        size_mb: 8.7,
        upstream_filename: "dpdfnet_baseline.onnx",
        preferred_filenames: &[
            "dpdfnet_baseline_bt_t4_qint8.onnx",
            "dpdfnet_baseline_bt_t10_qint8.onnx",
            "dpdfnet_baseline_bt_fp32.onnx",
            "dpdfnet_baseline_t1_qint8.onnx",
            "dpdfnet_baseline_t1_fp32.onnx",
            "baseline_bt_t4_qint8.onnx",
            "baseline_bt_fp32.onnx",
            "baseline_t1_qint8.onnx",
            "baseline_t1_fp32.onnx",
            "baseline.onnx",
            "dpdfnet_baseline.onnx",
        ],
    },
    ModelPreset {
        id: "dpdfnet2_48khz_hr",
        name: "DPDFNet-2 HR (48 kHz, fullband)",
        description: "Full 48 kHz voice bandwidth with zero resampling.",
        sample_rate: 48_000,
        size_mb: 10.5,
        upstream_filename: "dpdfnet2_48khz_hr.onnx",
        preferred_filenames: &[
            "dpdfnet2_48khz_hr_t1_qint8.onnx",
            "dpdfnet2_48khz_hr_t1_fp32.onnx",
            "dpdfnet2_48khz_hr.onnx",
        ],
    },
    ModelPreset {
        id: "dpdfnet2",
        name: "DPDFNet-2 (16 kHz, balanced)",
        description: "Dual-path RNN denoiser with balanced quality and CPU usage.",
        sample_rate: 16_000,
        size_mb: 10.2,
        upstream_filename: "dpdfnet2.onnx",
        preferred_filenames: &[
            "dpdfnet2_t1_qint8.onnx",
            "dpdfnet2_t1_fp32.onnx",
            "dpdfnet2.onnx",
        ],
    },
    ModelPreset {
        id: "dpdfnet4",
        name: "DPDFNet-4 (16 kHz, high quality)",
        description: "Stronger voice separation in very noisy rooms.",
        sample_rate: 16_000,
        size_mb: 11.6,
        upstream_filename: "dpdfnet4.onnx",
        preferred_filenames: &[
            "dpdfnet4_t1_qint8.onnx",
            "dpdfnet4_t1_fp32.onnx",
            "dpdfnet4.onnx",
        ],
    },
];

fn strip_wrapping_quotes(s: &str) -> &str {
    let s = s.trim();
    if s.len() >= 2
        && ((s.starts_with('"') && s.ends_with('"')) || (s.starts_with('\'') && s.ends_with('\'')))
    {
        s[1..s.len() - 1].trim()
    } else {
        s
    }
}

/// Returns a valid local `.onnx` file pointed to by `CLEAN_MIC_DPDFNET_MODEL`, if set.
pub fn env_model_override() -> Option<PathBuf> {
    let raw = std::env::var(ENV_MODEL_OVERRIDE).ok()?;
    let trimmed = strip_wrapping_quotes(&raw);
    if trimmed.is_empty() {
        return None;
    }
    let p = PathBuf::from(trimmed);
    p.is_file().then_some(p)
}

fn is_optimized_filename(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    lower.contains("_bt_") || lower.contains("_t1_") || lower.contains("qint8")
}

fn is_dynamic_baseline_bt_qint8(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    (lower.starts_with("dpdfnet_baseline_bt_t") || lower.starts_with("baseline_bt_t"))
        && lower.ends_with("_qint8.onnx")
}

fn find_preset_file(preset: &ModelPreset, search_dirs: &[PathBuf]) -> Option<PathBuf> {
    for filename in preset.preferred_filenames {
        for dir in search_dirs {
            let candidate = dir.join(filename);
            if candidate.is_file() {
                return Some(candidate);
            }
        }
    }
    if preset.id == "baseline" {
        for dir in search_dirs {
            let Ok(entries) = std::fs::read_dir(dir) else { continue };
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_file()
                    && path
                        .file_name()
                        .and_then(|n| n.to_str())
                        .is_some_and(is_dynamic_baseline_bt_qint8)
                {
                    return Some(path);
                }
            }
        }
    }
    None
}

/// Lists all known downloadable presets plus any extra `.onnx` files found in `search_dirs`.
pub fn discover_models(search_dirs: &[PathBuf]) -> Vec<AvailableModel> {
    let mut out = Vec::new();
    let mut claimed: Vec<PathBuf> = Vec::new();

    for p in PRESETS {
        let found = find_preset_file(p, search_dirs);
        let optimized = found
            .as_ref()
            .and_then(|f| f.file_name().and_then(|n| n.to_str()))
            .is_some_and(is_optimized_filename);
        let size_mb = found
            .as_ref()
            .and_then(|f| std::fs::metadata(f).ok())
            .map(|m| (m.len() as f32) / (1024.0 * 1024.0))
            .unwrap_or(p.size_mb);
        if let Some(ref path) = found {
            claimed.push(path.clone());
        }
        out.push(AvailableModel {
            id: p.id.to_string(),
            name: p.name.to_string(),
            description: p.description.to_string(),
            sample_rate: p.sample_rate,
            size_mb: (size_mb * 10.0).round() / 10.0,
            installed: found.is_some(),
            optimized,
            path: found.map(|f| f.display().to_string()),
            downloadable: true,
        });
    }

    // Also surface any custom `.onnx` files dropped into the models directory.
    let mut seen_custom_names: HashSet<String> = HashSet::new();
    for (dir_idx, dir) in search_dirs.iter().enumerate() {
        let Ok(entries) = std::fs::read_dir(dir) else { continue };
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            if !path.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("onnx")) {
                continue;
            }
            if claimed.iter().any(|c| c == &path) {
                continue;
            }
            let file_name = path
                .file_name()
                .and_then(|n| n.to_str())
                .unwrap_or("custom.onnx")
                .to_string();
            let display_name = if seen_custom_names.insert(file_name.to_ascii_lowercase()) {
                file_name.clone()
            } else {
                let tag = if dir_idx == 0 { "local" } else { "bundled" };
                format!("{file_name} ({tag})")
            };
            let size_mb = std::fs::metadata(&path)
                .map(|m| (m.len() as f32) / (1024.0 * 1024.0))
                .unwrap_or(0.0);
            let sample_rate = if file_name.to_ascii_lowercase().contains("48khz") {
                48_000
            } else if file_name.to_ascii_lowercase().contains("8khz") {
                8_000
            } else {
                16_000
            };
            claimed.push(path.clone());
            out.push(AvailableModel {
                id: path.display().to_string(),
                name: display_name,
                description: "Local ONNX model".to_string(),
                sample_rate,
                size_mb: (size_mb * 10.0).round() / 10.0,
                installed: true,
                optimized: is_optimized_filename(&file_name),
                path: Some(path.display().to_string()),
                downloadable: false,
            });
        }
    }

    out
}

/// Resolves a preset ID, filename, or explicit file path to a local `.onnx` file.
pub fn resolve_model(spec: Option<&str>, search_dirs: &[PathBuf]) -> Result<PathBuf, String> {
    let trimmed = spec.map(strip_wrapping_quotes).filter(|s| !s.is_empty());

    if trimmed.is_none() {
        if let Some(p) = env_model_override() {
            return Ok(p);
        }
    }

    if let Some(s) = trimmed {
        let direct = PathBuf::from(s);
        if direct.is_file() {
            return Ok(direct);
        }
        if let Some(preset) = PRESETS.iter().find(|p| p.id.eq_ignore_ascii_case(s)) {
            if let Some(found) = find_preset_file(preset, search_dirs) {
                return Ok(found);
            }
            return Err(format!(
                "Model '{}' is not downloaded yet. Click Download model to fetch it.",
                preset.name
            ));
        }
        for dir in search_dirs {
            let candidate = dir.join(s);
            if candidate.is_file() {
                return Ok(candidate);
            }
        }
        return Err(format!("Fast-DPDFNet model not found: {s}"));
    }

    for preset in PRESETS {
        if let Some(found) = find_preset_file(preset, search_dirs) {
            return Ok(found);
        }
    }

    for dir in search_dirs {
        if let Ok(entries) = std::fs::read_dir(dir) {
            for entry in entries.flatten() {
                let p = entry.path();
                if p.is_file() && p.extension().and_then(|e| e.to_str()).is_some_and(|e| e.eq_ignore_ascii_case("onnx")) {
                    return Ok(p);
                }
            }
        }
    }

    Err("No Fast-DPDFNet model is installed yet. Click Download model to get started.".into())
}

/// Downloads a preset `.onnx` checkpoint from Hugging Face into `dest_dir`.
pub async fn download_preset<F>(model_id: &str, dest_dir: &Path, on_progress: F) -> Result<PathBuf, String>
where
    F: Fn(u64, Option<u64>),
{
    let preset = PRESETS
        .iter()
        .find(|p| p.id.eq_ignore_ascii_case(model_id))
        .ok_or_else(|| format!("Unknown Fast-DPDFNet model preset: {model_id}"))?;

    std::fs::create_dir_all(dest_dir).map_err(|e| format!("Failed to create models folder: {e}"))?;
    let dest = dest_dir.join(preset.upstream_filename);
    let tmp = dest_dir.join(format!("{}.part", preset.upstream_filename));

    let url = format!("{HF_ONNX_BASE}/{}", preset.upstream_filename);
    let client = reqwest::Client::builder()
        .user_agent("simple-clean-mic")
        .connect_timeout(Duration::from_secs(20))
        .read_timeout(Duration::from_secs(60))
        .build()
        .map_err(|e| format!("HTTP client error: {e}"))?;

    let mut resp = client
        .get(&url)
        .send()
        .await
        .map_err(|e| format!("Download failed: {e}"))?;

    if !resp.status().is_success() {
        return Err(format!("Download failed: HTTP {}", resp.status()));
    }

    let total = resp.content_length();
    let download_result: Result<u64, String> = async {
        let mut file = std::fs::File::create(&tmp).map_err(|e| format!("Failed to create temp file: {e}"))?;
        let mut downloaded: u64 = 0;
        let mut last_emitted_bytes: u64 = 0;
        let mut last_emitted_pct: u64 = 0;
        let mut last_emitted_at = Instant::now();

        while let Some(chunk) = resp.chunk().await.map_err(|e| format!("Download interrupted: {e}"))? {
            file.write_all(&chunk).map_err(|e| format!("Failed to write model file: {e}"))?;
            downloaded += chunk.len() as u64;

            let should_emit = match total {
                Some(t) if t > 0 => {
                    let pct = (downloaded.saturating_mul(100) / t).min(100);
                    if pct > last_emitted_pct || downloaded >= t {
                        last_emitted_pct = pct;
                        true
                    } else {
                        false
                    }
                }
                _ => {
                    downloaded.saturating_sub(last_emitted_bytes) >= 64 * 1024
                        || last_emitted_at.elapsed() >= Duration::from_millis(80)
                }
            };
            if should_emit {
                last_emitted_bytes = downloaded;
                last_emitted_at = Instant::now();
                on_progress(downloaded, total);
            }
        }
        if downloaded > last_emitted_bytes {
            on_progress(downloaded, total);
        }
        file.flush().map_err(|e| format!("Failed to flush model file: {e}"))?;
        Ok(downloaded)
    }
    .await;

    let downloaded = match download_result {
        Ok(n) => n,
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
    };

    if downloaded < 100_000 {
        let _ = std::fs::remove_file(&tmp);
        return Err("Downloaded model file was unexpectedly small; please retry.".into());
    }

    if dest.exists() {
        let _ = std::fs::remove_file(&dest);
    }
    if let Err(e) = std::fs::rename(&tmp, &dest) {
        let _ = std::fs::remove_file(&tmp);
        return Err(format!("Failed to finalize model file: {e}"));
    }
    Ok(dest)
}

// ---------------------------------------------------------------- DSP helpers

/// Exact Vorbis analysis/synthesis window used by DPDFNet (COLA at 50% overlap).
pub fn vorbis_window(n_fft: usize) -> Vec<f32> {
    (0..n_fft)
        .map(|i| {
            let s = (PI * (i as f32 + 0.5) / n_fft as f32).sin();
            (0.5 * PI * s * s).sin()
        })
        .collect()
}

/// Zeroth-order modified Bessel function of the first kind (for Kaiser window design).
fn bessel_i0(x: f64) -> f64 {
    let mut sum = 1.0f64;
    let mut term = 1.0f64;
    let half_x = 0.5 * x;
    for k in 1..25 {
        let r = half_x / k as f64;
        term *= r * r;
        sum += term;
        if term < 1e-12 * sum {
            break;
        }
    }
    sum
}

/// Anti-aliased integer-factor FIR resampler (48 kHz <-> 16 kHz [factor 3], 48 kHz <-> 8 kHz [factor 6], or passthrough [factor 1]).
pub struct FirResampler {
    factor: usize,
    taps: Vec<f32>,
    dec_hist: Vec<f32>,
    poly_taps: Vec<Vec<f32>>, // [phase][tap]
    interp_hist: Vec<f32>,
}

impl FirResampler {
    pub fn new(factor: usize) -> Self {
        let factor = factor.max(1);
        if factor == 1 {
            return Self {
                factor: 1,
                taps: Vec::new(),
                dec_hist: Vec::new(),
                poly_taps: Vec::new(),
                interp_hist: Vec::new(),
            };
        }

        let num_taps = 10 * factor + 1;
        let mid = (num_taps - 1) as f64 / 2.0;
        let fc = 0.45 / factor as f64; // cutoff slightly below Nyquist/factor
        let beta = 7.5;
        let inv_i0 = 1.0 / bessel_i0(beta);

        let mut taps = vec![0.0f32; num_taps];
        let mut sum = 0.0f64;
        for (i, tap) in taps.iter_mut().enumerate() {
            let n = i as f64 - mid;
            let sinc = if n.abs() < 1e-12 {
                2.0 * fc
            } else {
                (2.0 * std::f64::consts::PI * fc * n).sin() / (std::f64::consts::PI * n)
            };
            let ratio = (2.0 * i as f64 / (num_taps - 1) as f64) - 1.0;
            let win = bessel_i0(beta * (1.0 - ratio * ratio).max(0.0).sqrt()) * inv_i0;
            let h = sinc * win;
            *tap = h as f32;
            sum += h;
        }
        for tap in &mut taps {
            *tap /= sum as f32;
        }

        // Polyphase decomposition for zero-allocation integer upsampling (scaled by `factor` for unity gain).
        let poly_len = (num_taps + factor - 1) / factor;
        let mut poly_taps = vec![vec![0.0f32; poly_len]; factor];
        for (i, &h) in taps.iter().enumerate() {
            let phase = i % factor;
            let idx = i / factor;
            poly_taps[phase][idx] = h * factor as f32;
        }

        Self {
            factor,
            taps,
            dec_hist: vec![0.0f32; num_taps - 1],
            poly_taps,
            interp_hist: vec![0.0f32; poly_len],
        }
    }

    /// Downsample `input` (length must be a multiple of `factor`) into `out` (length `input.len() / factor`).
    pub fn downsample(&mut self, input: &[f32], out: &mut [f32]) {
        if self.factor == 1 {
            out.copy_from_slice(input);
            return;
        }
        let f = self.factor;
        let hist_len = self.dec_hist.len();
        let num_taps = self.taps.len();
        debug_assert_eq!(input.len(), out.len() * f);

        for (out_idx, out_sample) in out.iter_mut().enumerate() {
            let base = out_idx * f;
            // Push `f` new samples through the delay line conceptually by indexing across `dec_hist` + `input`.
            let end = base + f; // number of input samples consumed so far (1..=input.len())
            let mut acc = 0.0f32;
            for (k, &h) in self.taps.iter().enumerate() {
                // Sample index in virtual concatenated stream [dec_hist | input]:
                // newest sample for this output is at virtual index `hist_len + end - 1`.
                let virt = hist_len + end - 1 - k;
                let s = if virt < hist_len {
                    self.dec_hist[virt]
                } else {
                    input[virt - hist_len]
                };
                acc += s * h;
            }
            *out_sample = acc;
        }

        // Update delay line with the last `hist_len` samples of [dec_hist | input].
        if input.len() >= hist_len {
            self.dec_hist.copy_from_slice(&input[input.len() - hist_len..]);
        } else {
            let keep = hist_len - input.len();
            self.dec_hist.copy_within(input.len().., 0);
            self.dec_hist[keep..].copy_from_slice(input);
        }
        let _ = num_taps;
    }

    /// Upsample `input` into `out` (length `input.len() * factor`).
    pub fn upsample(&mut self, input: &[f32], out: &mut [f32]) {
        if self.factor == 1 {
            out.copy_from_slice(input);
            return;
        }
        let f = self.factor;
        let poly_len = self.interp_hist.len();
        debug_assert_eq!(out.len(), input.len() * f);

        for (i, &x) in input.iter().enumerate() {
            // Shift history right by 1, newest sample at index 0.
            self.interp_hist.copy_within(0..poly_len - 1, 1);
            self.interp_hist[0] = x;

            for phase in 0..f {
                let mut acc = 0.0f32;
                let pt = &self.poly_taps[phase];
                for k in 0..poly_len {
                    acc += self.interp_hist[k] * pt[k];
                }
                out[i * f + phase] = acc;
            }
        }
    }
}

/// Adaptive speech-activity estimator derived from the denoised audio energy.
pub struct VadEstimator {
    floor: f32,
}

impl VadEstimator {
    pub fn new() -> Self {
        Self { floor: 10f32.powf(-65.0 / 20.0) }
    }

    /// Returns an estimated voice probability in `0.0..=1.0` for one 10 ms denoised frame.
    pub fn update(&mut self, denoised_frame: &[f32]) -> f32 {
        let energy: f32 = denoised_frame.iter().map(|x| x * x).sum();
        let rms = (energy / denoised_frame.len().max(1) as f32).sqrt().max(1e-7);

        let min_floor = 10f32.powf(-65.0 / 20.0);
        let max_floor = 10f32.powf(-44.0 / 20.0);
        let snr_linear = rms / self.floor;

        if rms < self.floor {
            self.floor = (self.floor * 0.85 + rms * 0.15).max(min_floor);
        } else if snr_linear < 3.162_277_7 {
            // Within +10 dB of floor: likely steady residual background noise; adapt gently (~3.5 dB/s).
            self.floor = (self.floor * 1.004).clamp(min_floor, max_floor);
        } else {
            // Active speech (>= +10 dB): hold floor nearly steady (~0.35 dB/s) so long sentences never cut off.
            self.floor = (self.floor * 1.0004).clamp(min_floor, max_floor);
        }

        let level_db = 20.0 * rms.log10();
        let snr_db = 20.0 * (rms / self.floor).log10();

        let level_score = ((level_db + 60.0) / 14.0).clamp(0.0, 1.0);
        let snr_score = ((snr_db - 6.0) / 10.0).clamp(0.0, 1.0);
        level_score.min(snr_score)
    }
}

fn copy_exact(dst: &mut [f32], src: &[f32], label: &str) -> Result<(), String> {
    if dst.len() != src.len() {
        return Err(format!(
            "ONNX output '{label}' length mismatch: expected {}, got {}",
            dst.len(),
            src.len()
        ));
    }
    dst.copy_from_slice(src);
    Ok(())
}

// ---------------------------------------------------------------- metadata parsing helpers

fn parse_csv_f32(raw: &str, expected: usize, key: &str) -> Result<Vec<f32>, String> {
    let vals: Result<Vec<f32>, _> = raw
        .split(',')
        .map(|s| s.trim().parse::<f32>())
        .collect();
    let vals = vals.map_err(|e| format!("Invalid float in metadata '{key}': {e}"))?;
    if expected > 0 && vals.len() != expected {
        return Err(format!(
            "Metadata '{key}' expected {expected} values, got {}",
            vals.len()
        ));
    }
    Ok(vals)
}

// ---------------------------------------------------------------- SeqBtBackend (fast-dpdfnet seq_bt_v1)

struct SeqBtBackend {
    session: Session,
    chunk_t: usize,
    erb_fb: Vec<f32>, // [161 * 32]
    vorbis_win: Vec<f32>,
    r2c: Arc<dyn RealToComplex<f32>>,
    c2r: Arc<dyn ComplexToReal<f32>>,
    r2c_scratch: Vec<Complex<f32>>,
    c2r_scratch: Vec<Complex<f32>>,
    fft_time: Vec<f32>,
    fft_spec: Vec<Complex<f32>>,

    // Per-stream recurrent & STFT state
    erb_init: [f32; 32],
    spec_init: [f32; 96],
    erb_st: [f32; 32],
    spec_st: [f32; 96],
    stft_tail: [f32; 160],
    ola_tail: [f32; 160],
    erb_c0_buf: Vec<f32>,
    df_c0_buf: Vec<f32>,
    h_enc: Vec<f32>,
    h_erb: Vec<f32>,
    h_df: Vec<f32>,
    df_convp_buf: Vec<f32>,
    mask_spec_buf: Vec<f32>,
    coefs_buf: Vec<f32>,
    df_spec_buf: Vec<f32>,

    // Reusable per-chunk buffers
    stft_buf: Vec<f32>,
    erb_feat: Vec<f32>,
    spec_feat: Vec<f32>,
    spec_scaled: Vec<f32>,
    ola_pcm: Vec<f32>,

    // Smooth 10 ms frame pacing over chunk_t * 10 ms inference
    in_acc: Vec<f32>,
    out_queue: VecDeque<f32>,
}

impl SeqBtBackend {
    fn from_session(session: Session) -> Result<Self, String> {
        const REQUIRED_INPUTS: [&str; 12] = [
            "erb_feat",
            "spec_feat",
            "spec_scaled",
            "erb_c0_buf",
            "df_c0_buf",
            "h_enc",
            "h_erb",
            "h_df",
            "df_convp_buf",
            "mask_spec_buf",
            "coefs_buf",
            "df_spec_buf",
        ];
        if session.inputs().len() != REQUIRED_INPUTS.len() || session.outputs().len() < 10 {
            return Err(format!(
                "Expected seq_bt_v1 ONNX model with 12 inputs and at least 10 outputs (got {} inputs, {} outputs).",
                session.inputs().len(),
                session.outputs().len()
            ));
        }
        for name in REQUIRED_INPUTS {
            if !session.inputs().iter().any(|i| i.name() == name) {
                return Err(format!("seq_bt_v1 ONNX model missing required input '{name}'."));
            }
        }

        let meta = session.metadata().map_err(|e| e.to_string())?;
        let erb_b64 = meta
            .custom("erb_fb_f32_b64")
            .ok_or("seq_bt_v1 model missing 'erb_fb_f32_b64' metadata")?;
        let erb_bytes = base64::engine::general_purpose::STANDARD
            .decode(erb_b64.trim())
            .map_err(|e| format!("Invalid base64 in 'erb_fb_f32_b64': {e}"))?;
        if erb_bytes.len() != 161 * 32 * 4 {
            return Err(format!(
                "Unexpected 'erb_fb_f32_b64' byte length: {} (expected {})",
                erb_bytes.len(),
                161 * 32 * 4
            ));
        }
        let erb_fb: Vec<f32> = erb_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        let erb_init_vec = parse_csv_f32(
            &meta.custom("erb_norm_init").ok_or("Missing 'erb_norm_init' metadata")?,
            32,
            "erb_norm_init",
        )?;
        let spec_init_vec = parse_csv_f32(
            &meta.custom("spec_norm_init").ok_or("Missing 'spec_norm_init' metadata")?,
            96,
            "spec_norm_init",
        )?;

        let fixed_t = meta
            .custom("fast_dpdfnet_fixed_t")
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&t| t > 0);
        drop(meta);
        let chunk_t = fixed_t.unwrap_or(DEFAULT_DYNAMIC_CHUNK_T);

        let mut erb_st = [0.0f32; 32];
        erb_st.copy_from_slice(&erb_init_vec);
        let mut spec_st = [0.0f32; 96];
        spec_st.copy_from_slice(&spec_init_vec);

        let mut planner = RealFftPlanner::<f32>::new();
        let r2c = planner.plan_fft_forward(320);
        let c2r = planner.plan_fft_inverse(320);
        let r2c_scratch = r2c.make_scratch_vec();
        let c2r_scratch = c2r.make_scratch_vec();

        // Pre-seed output queue with (chunk_t - 1) frames of silence so every 10 ms call
        // returns 160 samples smoothly without adding an unnecessary extra frame of latency.
        let mut out_queue = VecDeque::with_capacity(chunk_t * 160 * 2);
        out_queue.resize((chunk_t - 1) * 160, 0.0);

        let mut backend = Self {
            session,
            chunk_t,
            erb_fb,
            vorbis_win: vorbis_window(320),
            r2c,
            c2r,
            r2c_scratch,
            c2r_scratch,
            fft_time: vec![0.0; 320],
            fft_spec: vec![Complex::new(0.0, 0.0); 161],
            erb_init: erb_st,
            spec_init: spec_st,
            erb_st,
            spec_st,
            stft_tail: [0.0; 160],
            ola_tail: [0.0; 160],
            erb_c0_buf: vec![0.0; 1 * 2 * 32],
            df_c0_buf: vec![0.0; 2 * 2 * 96],
            h_enc: vec![0.0; 1 * 256],
            h_erb: vec![0.0; 2 * 256],
            h_df: vec![0.0; 2 * 256],
            df_convp_buf: vec![0.0; 64 * 4 * 96],
            mask_spec_buf: vec![0.0; 2 * 161 * 2],
            coefs_buf: vec![0.0; 2 * 96 * 5 * 2],
            df_spec_buf: vec![0.0; 4 * 161 * 2],
            stft_buf: vec![0.0; (chunk_t + 1) * 160],
            erb_feat: vec![0.0; chunk_t * 32],
            spec_feat: vec![0.0; 2 * chunk_t * 96],
            spec_scaled: vec![0.0; chunk_t * 161 * 2],
            ola_pcm: vec![0.0; (chunk_t + 1) * 160],
            in_acc: Vec::with_capacity(chunk_t * 160),
            out_queue,
        };

        // Dry-run one silent chunk off the audio thread to validate tensor shapes and warm up ORT.
        backend.in_acc.resize(chunk_t * 160, 0.0);
        backend.run_chunk()?;
        backend.reset_state();
        Ok(backend)
    }

    fn reset_state(&mut self) {
        self.erb_st = self.erb_init;
        self.spec_st = self.spec_init;
        self.stft_tail.fill(0.0);
        self.ola_tail.fill(0.0);
        self.erb_c0_buf.fill(0.0);
        self.df_c0_buf.fill(0.0);
        self.h_enc.fill(0.0);
        self.h_erb.fill(0.0);
        self.h_df.fill(0.0);
        self.df_convp_buf.fill(0.0);
        self.mask_spec_buf.fill(0.0);
        self.coefs_buf.fill(0.0);
        self.df_spec_buf.fill(0.0);
        self.in_acc.clear();
        self.out_queue.clear();
        self.out_queue.resize((self.chunk_t - 1) * 160, 0.0);
    }

    fn process_hop(&mut self, in_160: &[f32], out_160: &mut [f32]) -> Result<(), String> {
        let mut run_err = None;
        self.in_acc.extend_from_slice(in_160);
        if self.in_acc.len() >= self.chunk_t * 160 {
            if let Err(e) = self.run_chunk() {
                // On unexpected runtime error, fall back to passthrough for this chunk and surface the error.
                for &s in &self.in_acc {
                    self.out_queue.push_back(s);
                }
                run_err = Some(e);
            }
            self.in_acc.clear();
        }
        for dst in out_160.iter_mut() {
            *dst = self.out_queue.pop_front().unwrap_or(0.0);
        }
        match run_err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    fn run_chunk(&mut self) -> Result<(), String> {
        let t_len = self.chunk_t;
        let hop = 160usize;
        let n_fft = 320usize;
        let freq_bins = 161usize;

        self.stft_buf[..hop].copy_from_slice(&self.stft_tail);
        self.stft_buf[hop..].copy_from_slice(&self.in_acc[..t_len * hop]);
        self.stft_tail.copy_from_slice(&self.in_acc[(t_len - 1) * hop..t_len * hop]);

        const SCALE: f32 = 0.003125; // 1 / 320
        const LN_TO_DB: f32 = 10.0 / 2.3025851249694824;
        const A: f32 = 0.9800000190734863;
        const ONE_MINUS_A: f32 = 0.019999999552965164;

        let mut pwr = [0.0f32; 161];

        for t in 0..t_len {
            let start = t * hop;
            for i in 0..n_fft {
                self.fft_time[i] = self.stft_buf[start + i] * self.vorbis_win[i];
            }
            self.r2c
                .process_with_scratch(&mut self.fft_time, &mut self.fft_spec, &mut self.r2c_scratch)
                .map_err(|e| e.to_string())?;

            let spec_base = t * freq_bins * 2;
            for f in 0..freq_bins {
                let re = self.fft_spec[f].re * SCALE;
                let im = self.fft_spec[f].im * SCALE;
                self.spec_scaled[spec_base + f * 2] = re;
                self.spec_scaled[spec_base + f * 2 + 1] = im;
                pwr[f] = re * re + im * im;
            }

            for b in 0..32 {
                let mut acc = 0.0f32;
                for f in 0..freq_bins {
                    acc += pwr[f] * self.erb_fb[f * 32 + b];
                }
                let erb_raw = (acc + 1e-10f32).ln() * LN_TO_DB;
                self.erb_st[b] = self.erb_st[b] * A + erb_raw * ONE_MINUS_A;
                self.erb_feat[t * 32 + b] = (erb_raw - self.erb_st[b]) * 0.025f32;
            }

            for f in 0..96 {
                let mag = pwr[f].sqrt();
                self.spec_st[f] = self.spec_st[f] * A + mag * ONE_MINUS_A;
                let div = 1.0f32 / (self.spec_st[f] + 1e-12f32).sqrt();
                let re = self.spec_scaled[spec_base + f * 2];
                let im = self.spec_scaled[spec_base + f * 2 + 1];
                self.spec_feat[t * 96 + f] = re * div;
                self.spec_feat[t_len * 96 + t * 96 + f] = im * div;
            }
        }

        let outputs = self
            .session
            .run(ort::inputs![
                "erb_feat" => TensorRef::from_array_view(([1usize, 1, t_len, 32], self.erb_feat.as_slice())).map_err(|e| e.to_string())?,
                "spec_feat" => TensorRef::from_array_view(([1usize, 2, t_len, 96], self.spec_feat.as_slice())).map_err(|e| e.to_string())?,
                "spec_scaled" => TensorRef::from_array_view(([1usize, t_len, freq_bins, 2], self.spec_scaled.as_slice())).map_err(|e| e.to_string())?,
                "erb_c0_buf" => TensorRef::from_array_view(([1usize, 1, 2, 32], self.erb_c0_buf.as_slice())).map_err(|e| e.to_string())?,
                "df_c0_buf" => TensorRef::from_array_view(([1usize, 2, 2, 96], self.df_c0_buf.as_slice())).map_err(|e| e.to_string())?,
                "h_enc" => TensorRef::from_array_view(([1usize, 1, 256], self.h_enc.as_slice())).map_err(|e| e.to_string())?,
                "h_erb" => TensorRef::from_array_view(([2usize, 1, 256], self.h_erb.as_slice())).map_err(|e| e.to_string())?,
                "h_df" => TensorRef::from_array_view(([2usize, 1, 256], self.h_df.as_slice())).map_err(|e| e.to_string())?,
                "df_convp_buf" => TensorRef::from_array_view(([1usize, 64, 4, 96], self.df_convp_buf.as_slice())).map_err(|e| e.to_string())?,
                "mask_spec_buf" => TensorRef::from_array_view(([1usize, 2, freq_bins, 2], self.mask_spec_buf.as_slice())).map_err(|e| e.to_string())?,
                "coefs_buf" => TensorRef::from_array_view(([1usize, 2, 96, 5, 2], self.coefs_buf.as_slice())).map_err(|e| e.to_string())?,
                "df_spec_buf" => TensorRef::from_array_view(([1usize, 4, freq_bins, 2], self.df_spec_buf.as_slice())).map_err(|e| e.to_string())?,
            ])
            .map_err(|e| e.to_string())?;

        if outputs.len() < 10 {
            return Err(format!("Expected at least 10 ONNX outputs, got {}", outputs.len()));
        }

        copy_exact(&mut self.erb_c0_buf, outputs[1].try_extract_tensor::<f32>().map_err(|e| e.to_string())?.1, "erb_c0_buf")?;
        copy_exact(&mut self.df_c0_buf, outputs[2].try_extract_tensor::<f32>().map_err(|e| e.to_string())?.1, "df_c0_buf")?;
        copy_exact(&mut self.h_enc, outputs[3].try_extract_tensor::<f32>().map_err(|e| e.to_string())?.1, "h_enc")?;
        copy_exact(&mut self.h_erb, outputs[4].try_extract_tensor::<f32>().map_err(|e| e.to_string())?.1, "h_erb")?;
        copy_exact(&mut self.h_df, outputs[5].try_extract_tensor::<f32>().map_err(|e| e.to_string())?.1, "h_df")?;
        copy_exact(&mut self.df_convp_buf, outputs[6].try_extract_tensor::<f32>().map_err(|e| e.to_string())?.1, "df_convp_buf")?;
        copy_exact(&mut self.mask_spec_buf, outputs[7].try_extract_tensor::<f32>().map_err(|e| e.to_string())?.1, "mask_spec_buf")?;
        copy_exact(&mut self.coefs_buf, outputs[8].try_extract_tensor::<f32>().map_err(|e| e.to_string())?.1, "coefs_buf")?;
        copy_exact(&mut self.df_spec_buf, outputs[9].try_extract_tensor::<f32>().map_err(|e| e.to_string())?.1, "df_spec_buf")?;

        let (_, spec_e) = outputs[0].try_extract_tensor::<f32>().map_err(|e| e.to_string())?;
        let expected_spec = t_len * freq_bins * 2;
        if spec_e.len() < expected_spec {
            return Err(format!(
                "ONNX output 'spec_e' too short: expected at least {expected_spec}, got {}",
                spec_e.len()
            ));
        }

        self.ola_pcm.fill(0.0);
        self.ola_pcm[..hop].copy_from_slice(&self.ola_tail);

        let inv_n = 1.0f32 / n_fft as f32;
        for t in 0..t_len {
            let base = t * freq_bins * 2;
            for f in 0..freq_bins {
                self.fft_spec[f] = Complex::new(spec_e[base + f * 2], spec_e[base + f * 2 + 1]);
            }
            self.fft_spec[0].im = 0.0;
            self.fft_spec[freq_bins - 1].im = 0.0;

            self.c2r
                .process_with_scratch(&mut self.fft_spec, &mut self.fft_time, &mut self.c2r_scratch)
                .map_err(|e| e.to_string())?;

            let out_base = t * hop;
            for i in 0..n_fft {
                self.ola_pcm[out_base + i] += self.fft_time[i] * inv_n * self.vorbis_win[i];
            }
        }

        self.ola_tail.copy_from_slice(&self.ola_pcm[t_len * hop..]);
        for &s in &self.ola_pcm[..t_len * hop] {
            self.out_queue.push_back(s);
        }
        Ok(())
    }
}

// ---------------------------------------------------------------- T1Backend (drop-in T=1 ONNX)

struct T1Backend {
    session: Session,
    in_spec_name: String,
    in_state_name: String,
    out_spec_name: String,
    out_state_name: String,
    win_len: usize,
    hop: usize,
    freq_bins: usize,
    model_sr: u32,
    vorbis_win: Vec<f32>,
    r2c: Arc<dyn RealToComplex<f32>>,
    c2r: Arc<dyn ComplexToReal<f32>>,
    r2c_scratch: Vec<Complex<f32>>,
    c2r_scratch: Vec<Complex<f32>>,
    fft_time: Vec<f32>,
    fft_spec: Vec<Complex<f32>>,
    spec_in: Vec<f32>,
    init_state: Vec<f32>,
    state: Vec<f32>,
    stft_tail: Vec<f32>,
    ola_tail: Vec<f32>,
}

impl T1Backend {
    fn from_session(session: Session) -> Result<Self, String> {
        if session.inputs().len() < 2 || session.outputs().len() < 2 {
            return Err("Expected DPDFNet ONNX model with at least 2 inputs and 2 outputs.".into());
        }
        let in_spec_name = session.inputs()[0].name().to_string();
        let in_state_name = session.inputs()[1].name().to_string();
        let out_spec_name = session.outputs()[0].name().to_string();
        let out_state_name = session.outputs()[1].name().to_string();

        let freq_bins = session.inputs()[0]
            .dtype()
            .tensor_shape()
            .and_then(|sh| (sh.len() >= 2).then(|| sh[sh.len() - 2]))
            .and_then(|d| usize::try_from(d).ok())
            .filter(|&d| d > 1)
            .ok_or("Could not infer frequency bin count from ONNX spec input shape.")?;

        let win_len = (freq_bins - 1) * 2;
        let hop = win_len / 2;
        let model_sr = (hop * 100) as u32; // 10 ms hop => 80->8k, 160->16k, 480->48k

        let meta = session.metadata().map_err(|e| e.to_string())?;
        let state_size: usize = meta
            .custom("state_size")
            .ok_or("ONNX model missing 'state_size' metadata")?
            .trim()
            .parse()
            .map_err(|e| format!("Invalid 'state_size': {e}"))?;
        let erb_n: usize = meta
            .custom("erb_norm_state_size")
            .ok_or("ONNX model missing 'erb_norm_state_size' metadata")?
            .trim()
            .parse()
            .map_err(|e| format!("Invalid 'erb_norm_state_size': {e}"))?;
        let spec_n: usize = meta
            .custom("spec_norm_state_size")
            .ok_or("ONNX model missing 'spec_norm_state_size' metadata")?
            .trim()
            .parse()
            .map_err(|e| format!("Invalid 'spec_norm_state_size': {e}"))?;

        let erb_init = parse_csv_f32(
            &meta.custom("erb_norm_init").ok_or("Missing 'erb_norm_init' metadata")?,
            erb_n,
            "erb_norm_init",
        )?;
        let spec_init = parse_csv_f32(
            &meta.custom("spec_norm_init").ok_or("Missing 'spec_norm_init' metadata")?,
            spec_n,
            "spec_norm_init",
        )?;
        drop(meta);

        if erb_n + spec_n > state_size {
            return Err("ONNX state_size smaller than norm init sizes.".into());
        }
        let mut state = vec![0.0f32; state_size];
        state[..erb_n].copy_from_slice(&erb_init);
        state[erb_n..erb_n + spec_n].copy_from_slice(&spec_init);

        let mut planner = RealFftPlanner::<f32>::new();
        let r2c = planner.plan_fft_forward(win_len);
        let c2r = planner.plan_fft_inverse(win_len);
        let r2c_scratch = r2c.make_scratch_vec();
        let c2r_scratch = c2r.make_scratch_vec();

        let mut backend = Self {
            session,
            in_spec_name,
            in_state_name,
            out_spec_name,
            out_state_name,
            win_len,
            hop,
            freq_bins,
            model_sr,
            vorbis_win: vorbis_window(win_len),
            r2c,
            c2r,
            r2c_scratch,
            c2r_scratch,
            fft_time: vec![0.0; win_len],
            fft_spec: vec![Complex::new(0.0, 0.0); freq_bins],
            spec_in: vec![0.0; freq_bins * 2],
            init_state: state.clone(),
            state,
            stft_tail: vec![0.0; hop],
            ola_tail: vec![0.0; hop],
        };

        // Dry-run one silent hop off the audio thread to validate tensor shapes and warm up ORT.
        let zeros = vec![0.0f32; hop];
        let mut dummy = vec![0.0f32; hop];
        backend.step(&zeros, &mut dummy)?;
        backend.reset_state();
        Ok(backend)
    }

    fn reset_state(&mut self) {
        self.state.copy_from_slice(&self.init_state);
        self.stft_tail.fill(0.0);
        self.ola_tail.fill(0.0);
    }

    fn process_hop(&mut self, in_hop: &[f32], out_hop: &mut [f32]) -> Result<(), String> {
        if let Err(e) = self.step(in_hop, out_hop) {
            out_hop.copy_from_slice(in_hop);
            return Err(e);
        }
        Ok(())
    }

    fn step(&mut self, in_hop: &[f32], out_hop: &mut [f32]) -> Result<(), String> {
        let hop = self.hop;
        let win_len = self.win_len;
        let freq_bins = self.freq_bins;

        for i in 0..hop {
            self.fft_time[i] = self.stft_tail[i] * self.vorbis_win[i];
            self.fft_time[hop + i] = in_hop[i] * self.vorbis_win[hop + i];
        }
        self.stft_tail.copy_from_slice(in_hop);

        self.r2c
            .process_with_scratch(&mut self.fft_time, &mut self.fft_spec, &mut self.r2c_scratch)
            .map_err(|e| e.to_string())?;

        for f in 0..freq_bins {
            self.spec_in[f * 2] = self.fft_spec[f].re;
            self.spec_in[f * 2 + 1] = self.fft_spec[f].im;
        }

        let outputs = self
            .session
            .run(ort::inputs![
                self.in_spec_name.as_str() => TensorRef::from_array_view(([1usize, 1, freq_bins, 2], self.spec_in.as_slice())).map_err(|e| e.to_string())?,
                self.in_state_name.as_str() => TensorRef::from_array_view(([self.state.len()], self.state.as_slice())).map_err(|e| e.to_string())?,
            ])
            .map_err(|e| e.to_string())?;

        let (_, next_state) = outputs[self.out_state_name.as_str()]
            .try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;
        copy_exact(&mut self.state, next_state, &self.out_state_name)?;

        let (_, spec_e) = outputs[self.out_spec_name.as_str()]
            .try_extract_tensor::<f32>()
            .map_err(|e| e.to_string())?;
        if spec_e.len() < freq_bins * 2 {
            return Err(format!(
                "ONNX output '{}' too short: expected at least {}, got {}",
                self.out_spec_name,
                freq_bins * 2,
                spec_e.len()
            ));
        }

        for f in 0..freq_bins {
            self.fft_spec[f] = Complex::new(spec_e[f * 2], spec_e[f * 2 + 1]);
        }
        self.fft_spec[0].im = 0.0;
        self.fft_spec[freq_bins - 1].im = 0.0;

        self.c2r
            .process_with_scratch(&mut self.fft_spec, &mut self.fft_time, &mut self.c2r_scratch)
            .map_err(|e| e.to_string())?;

        let inv_n = 1.0f32 / win_len as f32;
        for i in 0..hop {
            out_hop[i] = self.ola_tail[i] + self.fft_time[i] * inv_n * self.vorbis_win[i];
            self.ola_tail[i] = self.fft_time[hop + i] * inv_n * self.vorbis_win[hop + i];
        }
        Ok(())
    }
}

// ---------------------------------------------------------------- unified FastDpdfNet denoiser

enum Backend {
    SeqBt(SeqBtBackend),
    T1(T1Backend),
}

pub struct FastDpdfNet {
    backend: Backend,
    resampler: FirResampler,
    hop_in: Vec<f32>,
    hop_out: Vec<f32>,
    vad: VadEstimator,
    info: ModelInfo,
    runtime_failed: bool,
    runtime_error: Option<String>,
}

impl FastDpdfNet {
    /// Loads a `fast-dpdfnet` (`seq_bt_v1`) or drop-in `t1` DPDFNet ONNX model.
    pub fn from_file(path: &Path) -> Result<Self, String> {
        if !path.is_file() {
            return Err(format!("ONNX model file not found: {}", path.display()));
        }
        let env = ort_env()?;
        let session = Session::builder(env)
            .map_err(|e| e.to_string())?
            .with_optimization_level(GraphOptimizationLevel::All)
            .map_err(|e| e.to_string())?
            .with_intra_threads(1)
            .map_err(|e| e.to_string())?
            .with_inter_threads(1)
            .map_err(|e| e.to_string())?
            .commit_from_file(path)
            .map_err(|e| format!("Failed to load ONNX model '{}': {e}", path.display()))?;

        let format_tag = session
            .metadata()
            .ok()
            .and_then(|m| m.custom("fast_dpdfnet_format"));

        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("model.onnx")
            .to_string();

        let (backend, model_sr, hop, format, chunk_ms) = if format_tag.as_deref() == Some("seq_bt_v1") {
            let bt = SeqBtBackend::from_session(session)?;
            let chunk_ms = (bt.chunk_t * 10) as u32;
            (Backend::SeqBt(bt), 16_000u32, 160usize, "seq_bt_v1".to_string(), chunk_ms)
        } else {
            let t1 = T1Backend::from_session(session)?;
            let sr = t1.model_sr;
            let hop = t1.hop;
            (Backend::T1(t1), sr, hop, "t1".to_string(), 10u32)
        };

        let host_sr = SAMPLE_RATE as u32;
        if host_sr % model_sr != 0 {
            return Err(format!(
                "Unsupported DPDFNet sample rate {model_sr} Hz (expected 8000, 16000, or 48000 Hz)."
            ));
        }
        let factor = (host_sr / model_sr) as usize;

        Ok(Self {
            backend,
            resampler: FirResampler::new(factor),
            hop_in: vec![0.0; hop],
            hop_out: vec![0.0; hop],
            vad: VadEstimator::new(),
            info: ModelInfo {
                format,
                sample_rate: model_sr,
                chunk_ms,
                path: path.display().to_string(),
                name: file_name,
            },
            runtime_failed: false,
            runtime_error: None,
        })
    }

    pub fn info(&self) -> ModelInfo {
        self.info.clone()
    }

    pub fn take_error(&mut self) -> Option<String> {
        self.runtime_error.take()
    }

    pub fn reset_state(&mut self) {
        match &mut self.backend {
            Backend::SeqBt(bt) => bt.reset_state(),
            Backend::T1(t1) => t1.reset_state(),
        }
        self.resampler = FirResampler::new(self.resampler.factor);
        self.vad = VadEstimator::new();
        self.runtime_failed = false;
        self.runtime_error = None;
    }

    /// Denoise one 10 ms frame (`FRAME = 480` samples at 48 kHz, in `-1.0..1.0`) in place.
    /// Returns an estimated voice-activity probability in `0.0..=1.0`.
    pub fn process_frame(&mut self, buf: &mut [f32]) -> f32 {
        debug_assert_eq!(buf.len(), FRAME);
        self.resampler.downsample(buf, &mut self.hop_in);
        let res = match &mut self.backend {
            Backend::SeqBt(bt) => bt.process_hop(&self.hop_in, &mut self.hop_out),
            Backend::T1(t1) => t1.process_hop(&self.hop_in, &mut self.hop_out),
        };
        if let Err(e) = res {
            if !self.runtime_failed {
                self.runtime_failed = true;
                self.runtime_error = Some(e);
            }
        }
        self.resampler.upsample(&self.hop_out, buf);
        self.vad.update(buf)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vorbis_window_satisfies_cola() {
        for &n in &[160usize, 320, 960] {
            let w = vorbis_window(n);
            let hop = n / 2;
            for i in 0..hop {
                let sum = w[i] * w[i] + w[i + hop] * w[i + hop];
                assert!(
                    (sum - 1.0).abs() < 1e-5,
                    "COLA violated for n={n} at i={i}: {sum}"
                );
            }
        }
    }

    #[test]
    fn fir_resampler_3x_preserves_passband_and_attenuates_stopband() {
        let mut rs = FirResampler::new(3);
        let mut in_48k = vec![0.0f32; FRAME];
        let mut mid_16k = vec![0.0f32; 160];
        let mut out_48k = vec![0.0f32; FRAME];

        // 1. Silence stays exact 0.0
        rs.downsample(&in_48k, &mut mid_16k);
        rs.upsample(&mid_16k, &mut out_48k);
        assert!(out_48k.iter().all(|&x| x == 0.0));

        // 2. 1 kHz passband sine round-trips near unity gain
        let mut pass_rms = 0.0f32;
        for f in 0..20 {
            for i in 0..FRAME {
                let t = (f * FRAME + i) as f32 / SAMPLE_RATE;
                in_48k[i] = (2.0 * PI * 1000.0 * t).sin();
            }
            rs.downsample(&in_48k, &mut mid_16k);
            rs.upsample(&mid_16k, &mut out_48k);
            if f >= 10 {
                pass_rms += out_48k.iter().map(|x| x * x).sum::<f32>();
            }
        }
        let expected_rms = (10.0 * FRAME as f32 * 0.5).sqrt();
        let ratio = pass_rms.sqrt() / expected_rms;
        assert!(
            (ratio - 1.0).abs() < 0.03,
            "1 kHz passband gain drifted: {ratio}"
        );

        // 3. 14 kHz stopband sine is attenuated > 50 dB when decimated to 16 kHz
        let mut rs_stop = FirResampler::new(3);
        let mut stop_energy = 0.0f32;
        for f in 0..20 {
            for i in 0..FRAME {
                let t = (f * FRAME + i) as f32 / SAMPLE_RATE;
                in_48k[i] = (2.0 * PI * 14_000.0 * t).sin();
            }
            rs_stop.downsample(&in_48k, &mut mid_16k);
            if f >= 10 {
                stop_energy += mid_16k.iter().map(|x| x * x).sum::<f32>();
            }
        }
        let in_energy = 10.0 * 160.0 * 0.5;
        let atten_db = 10.0 * (stop_energy / in_energy).max(1e-12).log10();
        assert!(atten_db < -50.0, "14 kHz stopband attenuation only {atten_db:.1} dB");
    }

    #[test]
    fn vad_estimator_distinguishes_noise_and_speech() {
        let mut vad = VadEstimator::new();
        let quiet = vec![0.0005f32; FRAME];
        let mut v_quiet = 1.0;
        for _ in 0..50 {
            v_quiet = vad.update(&quiet);
        }
        assert!(v_quiet < 0.2, "quiet floor produced vad={v_quiet}");

        let speech: Vec<f32> = (0..FRAME)
            .map(|i| (2.0 * PI * 220.0 * i as f32 / SAMPLE_RATE).sin() * 0.15)
            .collect();
        let v_speech = vad.update(&speech);
        assert!(v_speech > 0.7, "speech produced vad={v_speech}");
    }

    #[test]
    fn vad_estimator_opens_for_quiet_speech() {
        let mut vad = VadEstimator::new();
        let silence = vec![0.0003f32; FRAME];
        for _ in 0..50 {
            vad.update(&silence);
        }
        // -50 dBFS peak-equivalent sine (~0.00316 RMS) typical of unboosted dynamic mics
        let amp = 10f32.powf(-50.0 / 20.0) * std::f32::consts::SQRT_2;
        let quiet_speech: Vec<f32> = (0..FRAME)
            .map(|i| (2.0 * PI * 220.0 * i as f32 / SAMPLE_RATE).sin() * amp)
            .collect();
        let v = vad.update(&quiet_speech);
        assert!(v > 0.5, "quiet speech at -50 dBFS produced vad={v}");
    }

    #[test]
    fn vad_estimator_holds_during_sustained_speech() {
        let mut vad = VadEstimator::new();
        let speech: Vec<f32> = (0..FRAME)
            .map(|i| (2.0 * PI * 220.0 * i as f32 / SAMPLE_RATE).sin() * 0.08)
            .collect();
        let mut last = 0.0;
        for _ in 0..1000 {
            last = vad.update(&speech);
        }
        assert!(last > 0.7, "sustained speech dropped vad to {last}");
    }

    #[test]
    fn vad_estimator_detects_speech_on_first_frame() {
        let mut vad = VadEstimator::new();
        let speech: Vec<f32> = (0..FRAME)
            .map(|i| (2.0 * PI * 220.0 * i as f32 / SAMPLE_RATE).sin() * 0.08)
            .collect();
        let v = vad.update(&speech);
        assert!(v > 0.7, "first-frame speech produced vad={v}");
    }

    #[test]
    fn resolve_model_strips_windows_quotes() {
        let tmp = std::env::temp_dir().join(format!("clean-mic-quote-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let model = tmp.join("custom.onnx");
        std::fs::write(&model, vec![0u8; 16]).unwrap();

        let quoted = format!("\"{}\"", model.display());
        let resolved = resolve_model(Some(&quoted), &[]).unwrap();
        assert_eq!(resolved, model);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    fn discover_models_prefers_optimized_fast_dpdfnet_variants() {
        let tmp = std::env::temp_dir().join(format!("clean-mic-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();

        let raw = tmp.join("baseline.onnx");
        let opt = tmp.join("dpdfnet_baseline_bt_t4_qint8.onnx");
        std::fs::write(&raw, vec![0u8; 16]).unwrap();
        std::fs::write(&opt, vec![0u8; 16]).unwrap();

        let models = discover_models(std::slice::from_ref(&tmp));
        let baseline = models.iter().find(|m| m.id == "baseline").unwrap();
        assert!(baseline.installed);
        assert!(baseline.optimized);
        assert_eq!(baseline.path.as_deref(), Some(opt.to_str().unwrap()));

        let resolved = resolve_model(Some("baseline"), std::slice::from_ref(&tmp)).unwrap();
        assert_eq!(resolved, opt);

        let _ = std::fs::remove_dir_all(&tmp);
    }

    #[test]
    #[ignore = "Set CLEAN_MIC_TEST_DPDFNET_MODEL to a local .onnx file to run"]
    fn fast_dpdfnet_real_model_denoises_noise() {
        let path = std::env::var("CLEAN_MIC_TEST_DPDFNET_MODEL")
            .expect("CLEAN_MIC_TEST_DPDFNET_MODEL must be set");
        let dpdf = FastDpdfNet::from_file(Path::new(&path)).expect("load model");
        let mut chain = crate::dsp::Chain::with_denoiser(crate::dsp::Denoiser::FastDpdfNet(Box::new(dpdf)));
        let s = crate::dsp::Settings { strength: 0.7, loudness: 0.5 };
        let mut seed = 1u32;
        let mut buf = vec![0.0f32; FRAME];
        let mut out = Vec::new();
        for _ in 0..200 {
            for x in &mut buf {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                *x = (seed as f32 / u32::MAX as f32 * 2.0 - 1.0) * 0.03;
            }
            chain.process_frame(&mut buf, &s);
            out.extend_from_slice(&buf);
        }
        let tail = &out[out.len() / 2..];
        assert!(tail.iter().all(|v| v.is_finite()));
        let rms = (tail.iter().map(|v| v * v).sum::<f32>() / tail.len() as f32).sqrt();
        assert!(rms < 0.01, "expected denoised RMS < 0.01, got {rms}");

        // Also verify voice-band harmonic signal passes through (catches broken scaling / all-zero output).
        let mut tone_out = Vec::new();
        for f in 0..150 {
            for (i, x) in buf.iter_mut().enumerate() {
                let t = (f * FRAME + i) as f32 / SAMPLE_RATE;
                *x = 0.10 * (2.0 * PI * 220.0 * t).sin()
                    + 0.06 * (2.0 * PI * 440.0 * t).sin()
                    + 0.04 * (2.0 * PI * 880.0 * t).sin();
            }
            chain.process_frame(&mut buf, &s);
            tone_out.extend_from_slice(&buf);
        }
        let tone_tail = &tone_out[tone_out.len() / 2..];
        assert!(tone_tail.iter().all(|v| v.is_finite()));
        let tone_rms = (tone_tail.iter().map(|v| v * v).sum::<f32>() / tone_tail.len() as f32).sqrt();
        assert!(tone_rms > 0.03, "expected voice-band signal pass-through RMS > 0.03, got {tone_rms}");
    }
}
