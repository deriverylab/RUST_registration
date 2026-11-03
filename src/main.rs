// registration — Translation drift correction for Fiji hyperstacks via 2-D cross-correlation.
const BANNER: &str = concat!("Welcome to Deriverylab RUST Registration  v", "1.01");
// Port of GPU_trans_f_hs2.m  by Emmanuel Derivery, DeriveryLab, MRC LMB 2026.
//
// Algorithm:
//   1. Load the input hyperstack (xyczt page order); parse nC/nZ/nT from ImageDescription.
//   2. Extract the reference channel at every timepoint; max-project along Z when nZ > 1.
//   3. Optionally crop to a centred ROI (--crop / --boxsize) before correlation.
//   4. Mean-subtract each frame.
//   5. For each frame t = 1..nT-1:
//        C = |IFFT2( FFT2(Ref, Ph, Pw) * conj(FFT2(X, Ph, Pw)) )|²
//        where Ph = 2H-1, Pw = 2W-1 (zero-padded linear cross-correlation).
//        Peak at (ip_r, ip_c) → integer shift (sr, sc) = (ip_r-(H-1), ip_c-(W-1)).
//        Sub-pixel refinement: 3-point parabolic fit or upsampled DFT.
//   6. --iter 1: prefix-sum the per-frame incremental shifts.
//   7. Apply shifts to every channel + Z-plane via bilinear interpolation.
//   8. Write the corrected hyperstack and per-frame offsets CSV.

use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{anyhow, Context, Result};
use clap::Parser;
use rayon::prelude::*;
use rustfft::{num_complex::Complex, FftDirection, FftPlanner};
use tiff::decoder::{ifd::Value, Decoder, DecodingResult};
use tiff::tags::Tag;

#[cfg(feature = "gpu")]
use cudarc::driver::{CudaDevice, DevicePtr, LaunchAsync, LaunchConfig};

// On Unix: PTX precompiled at build time for two virtual archs — sm52
// (Maxwell, GTX TITAN X) and sm61 (Pascal, GTX 1080). PTX is only
// forward-JIT-compatible, so anything older than sm52 needs the NVRTC
// runtime-compile fallback in GpuCtx::new instead of either of these.
#[cfg(all(feature = "gpu", unix))]
const XCORR_PTX_SM52: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/xcorr_sm52.ptx"));
#[cfg(all(feature = "gpu", unix))]
const XCORR_PTX_SM61: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/xcorr_sm61.ptx"));

// Kernel source, embedded on both platforms: compiled at runtime via NVRTC on
// Windows always, and on Unix as a fallback for any GPU older than sm52.
#[cfg(feature = "gpu")]
const XCORR_KERNEL_SRC: &str = include_str!("kernels/xcorr.cu");

// ─── Sub-pixel mode ─────────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq)]
enum SubpixelMode { Parabolic, Dft }

// ─── TIFF write options ──────────────────────────────────────────────────────────

struct WriteOpts { save_u16: bool, fiji_mode: bool }

// ─── CLI ─────────────────────────────────────────────────────────────────────────

#[derive(Parser, Debug)]
#[command(about = "Translation drift correction for Fiji hyperstacks via Fourier cross-correlation.\n\
                   Port of GPU_trans_f_hs2.m  Copyright 2026 Emmanuel Derivery")]
struct Args {
    /// Directory containing Fiji hyperstack TIFF files to register
    #[arg(long)]
    dir: String,

    /// Output directory (defaults to --dir when omitted)
    #[arg(long, default_value = "")]
    outputdir: String,

    /// Reference channel for computing shifts (1-based, default 1)
    #[arg(long, default_value_t = 1)]
    channel: usize,

    /// Registration mode: 0 = all frames vs T=1 (default), 1 = each frame vs previous
    #[arg(long, default_value_t = 0)]
    iter: u8,

    /// Restrict shift computation to a centred ROI of --boxsize pixels
    #[arg(long)]
    crop: bool,

    /// Side length (pixels) of the centred ROI used with --crop
    #[arg(long, default_value_t = 512)]
    boxsize: usize,

    /// Sub-pixel method: "parabolic" (fast 3-point fit) or "dft" (upsampled DFT)
    #[arg(long, default_value = "parabolic")]
    subpixel: String,

    /// Upsampling factor for "dft" sub-pixel (accuracy = 1/N pixels, default 20)
    #[arg(long, default_value_t = 20)]
    upsample: usize,

    /// Round shifts to the nearest integer before applying (default: bilinear sub-pixel)
    #[arg(long)]
    integer_shifts: bool,

    /// Use GPU (cuFFT) for cross-correlation. Requires --features gpu at build time
    #[arg(long)]
    gpu: bool,

    /// GPU device index (default 0)
    #[arg(long, default_value_t = 0)]
    gpu_id: u32,

    /// Save output as 16-bit unsigned integer (default: 32-bit float)
    #[arg(long = "u16")]
    save_u16: bool,

    /// Write in Fiji large-file TIFF format. Pass --fiji-mode=false for BigTIFF
    #[arg(long = "fiji-mode", default_value_t = true, action = clap::ArgAction::Set)]
    fiji_mode: bool,

    /// Process multiple files in parallel
    #[arg(long, default_value_t = 1)]
    threads: usize,

    /// Process split stacks ({base}_C{c}_T{t}.tif) instead of merged hyperstacks.
    /// Input files must follow the naming convention produced by metamorph_extract --split.
    /// Output files keep the same naming convention in --outputdir.
    #[arg(long)]
    process_split_stacks: bool,

    /// Measure drift only: write the offsets CSV but skip writing corrected TIFFs.
    /// Useful for quantifying drift without producing output files.
    #[arg(long)]
    offsets_only: bool,
}

// ─── Conditional GPU context type ────────────────────────────────────────────────

#[cfg(feature = "gpu")]
type MaybeGpu = Option<Arc<gpu::GpuCtx>>;
#[cfg(not(feature = "gpu"))]
type MaybeGpu = ();

// ─── ImageDescription parser ─────────────────────────────────────────────────────

fn infer_dims(desc: &str, total_pages: usize) -> (usize, usize, usize) {
    let get = |key: &str| -> Option<usize> {
        desc.lines().find_map(|l| l.strip_prefix(key)?.trim().parse().ok())
    };
    let nc = get("channels=").unwrap_or(1).max(1);
    let nz = get("slices=").unwrap_or(1).max(1);
    let nt = get("frames=").unwrap_or_else(|| {
        if nc * nz > 0 { total_pages / (nc * nz) } else { total_pages }
    }).max(1);
    (nc, nz, nt)
}

// ─── Image helpers ───────────────────────────────────────────────────────────────

fn crop_center(img: &[f32], w: usize, h: usize, bx: usize) -> Vec<f32> {
    let bx = bx.min(w).min(h);
    let x0 = (w - bx) / 2;
    let y0 = (h - bx) / 2;
    let mut out = vec![0.0f32; bx * bx];
    for y in 0..bx {
        out[y * bx..y * bx + bx]
            .copy_from_slice(&img[(y0 + y) * w + x0..(y0 + y) * w + x0 + bx]);
    }
    out
}

fn mean_subtract(img: &mut [f32]) {
    if img.is_empty() { return; }
    let mean = img.iter().sum::<f32>() / img.len() as f32;
    img.iter_mut().for_each(|x| *x -= mean);
}

fn max_project_slices<'a>(slices: impl Iterator<Item = &'a [f32]>) -> Vec<f32> {
    let mut it = slices;
    let first = it.next().map(|s| s.to_vec());
    let mut out = match first { Some(v) => v, None => return vec![] };
    for s in it {
        for (o, &v) in out.iter_mut().zip(s.iter()) {
            if v > *o { *o = v; }
        }
    }
    out
}

// ─── 2-D FFT (via rustfft) ───────────────────────────────────────────────────────

fn fft2_inplace(data: &mut [Complex<f32>], rows: usize, cols: usize, dir: FftDirection) {
    let mut planner = FftPlanner::<f32>::new();
    let fft_c = planner.plan_fft(cols, dir);
    let fft_r = planner.plan_fft(rows, dir);

    // FFT each row
    let mut sc = vec![Complex::new(0.0f32, 0.0); fft_c.get_inplace_scratch_len()];
    for row in 0..rows {
        fft_c.process_with_scratch(&mut data[row * cols..(row + 1) * cols], &mut sc);
    }

    // Transpose, FFT each column (now laid out as rows), transpose back
    let mut tmp = vec![Complex::new(0.0f32, 0.0); rows * cols];
    for r in 0..rows { for c in 0..cols { tmp[c * rows + r] = data[r * cols + c]; } }
    let mut sr = vec![Complex::new(0.0f32, 0.0); fft_r.get_inplace_scratch_len()];
    for col in 0..cols {
        fft_r.process_with_scratch(&mut tmp[col * rows..(col + 1) * rows], &mut sr);
    }
    for r in 0..rows { for c in 0..cols { data[r * cols + c] = tmp[c * rows + r]; } }

    if matches!(dir, FftDirection::Inverse) {
        let s = 1.0 / (rows * cols) as f32;
        data.iter_mut().for_each(|x| *x *= s);
    }
}

// ─── CPU cross-correlation ───────────────────────────────────────────────────────

/// Returns:
///   corr_sq:  |IFFT2(FFT2(Ref,Ph,Pw) * conj(FFT2(X,Ph,Pw)))|²  size Ph×Pw
///   f_cross:  FFT2(Ref,H,W) * conj(FFT2(X,H,W))                 size H×W
///             (the unpadded cross-spectrum, used by the DFT sub-pixel)
fn cross_corr_cpu(
    ref_img: &[f32], cur_img: &[f32],
    rows: usize, cols: usize,
) -> (Vec<f32>, Vec<Complex<f32>>) {
    let ph = 2 * rows - 1;
    let pw = 2 * cols - 1;

    // Padded FFTs
    let mut fref_p = vec![Complex::new(0.0f32, 0.0); ph * pw];
    let mut fcur_p = vec![Complex::new(0.0f32, 0.0); ph * pw];
    for r in 0..rows {
        for c in 0..cols {
            fref_p[r * pw + c] = Complex::new(ref_img[r * cols + c], 0.0);
            fcur_p[r * pw + c] = Complex::new(cur_img[r * cols + c], 0.0);
        }
    }
    fft2_inplace(&mut fref_p, ph, pw, FftDirection::Forward);
    fft2_inplace(&mut fcur_p, ph, pw, FftDirection::Forward);

    // Unpadded cross-spectrum for DFT sub-pixel
    let mut fref_u: Vec<Complex<f32>> = ref_img.iter().map(|&x| Complex::new(x, 0.0)).collect();
    let mut fcur_u: Vec<Complex<f32>> = cur_img.iter().map(|&x| Complex::new(x, 0.0)).collect();
    fft2_inplace(&mut fref_u, rows, cols, FftDirection::Forward);
    fft2_inplace(&mut fcur_u, rows, cols, FftDirection::Forward);
    let f_cross: Vec<Complex<f32>> = fref_u.iter().zip(fcur_u.iter())
        .map(|(&a, &b)| {
            let s = a * b.conj();
            let r = s.norm();
            if r > 0.0 { s / r } else { Complex::new(0.0f32, 0.0) }
        }).collect();

    // Padded cross-spectrum → IFFT → |C|²
    let mut cross_p: Vec<Complex<f32>> = fref_p.iter().zip(fcur_p.iter())
        .map(|(&a, &b)| a * b.conj()).collect();
    fft2_inplace(&mut cross_p, ph, pw, FftDirection::Inverse);
    let corr_sq: Vec<f32> = cross_p.iter().map(|c| c.norm_sqr()).collect();

    (corr_sq, f_cross)
}

// ─── Dispatcher (CPU or GPU) ─────────────────────────────────────────────────────

#[cfg_attr(not(feature = "gpu"), allow(unused_variables))]
fn compute_xcorr(
    ref_img: &[f32], cur_img: &[f32],
    rows: usize, cols: usize,
    subpixel: &SubpixelMode,
    ctx: &MaybeGpu,
) -> Result<(Vec<f32>, Vec<Complex<f32>>)> {
    #[cfg(feature = "gpu")]
    if let Some(ref c) = *ctx {
        let ph = 2 * rows - 1;
        let pw = 2 * cols - 1;
        let csq = gpu::cross_corr_gpu(ref_img, cur_img, rows, cols, ph, pw, c)?;
        // Compute unpadded cross-spectrum for DFT sub-pixel (on CPU; small cost)
        let f_cross = if *subpixel == SubpixelMode::Dft {
            let mut fr: Vec<Complex<f32>> = ref_img.iter().map(|&x| Complex::new(x, 0.0)).collect();
            let mut fc: Vec<Complex<f32>> = cur_img.iter().map(|&x| Complex::new(x, 0.0)).collect();
            fft2_inplace(&mut fr, rows, cols, FftDirection::Forward);
            fft2_inplace(&mut fc, rows, cols, FftDirection::Forward);
            fr.iter().zip(fc.iter()).map(|(&a, &b)| {
                let s = a * b.conj();
                let r = s.norm();
                if r > 0.0 { s / r } else { Complex::new(0.0f32, 0.0) }
            }).collect()
        } else {
            vec![]
        };
        return Ok((csq, f_cross));
    }
    Ok(cross_corr_cpu(ref_img, cur_img, rows, cols))
}

// ─── Peak location ───────────────────────────────────────────────────────────────

fn peak_location(arr: &[f32], cols: usize) -> (usize, usize) {
    let idx = arr.iter().enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
        .map(|(i, _)| i).unwrap_or(0);
    (idx / cols, idx % cols)
}

// ─── Parabolic sub-pixel ────────────────────────────────────────────────────────

/// 3-point parabolic fit along each axis at the integer peak (ip_r, ip_c).
/// Neighbours are accessed with wrap-around because the padded cross-correlation
/// is periodic — this is essential for peaks near index 0 (small or zero shifts).
/// Returns the sub-pixel adjustment (dr, dc) to add to the integer shift.
fn parabolic_subpixel(corr: &[f32], rows: usize, cols: usize, ir: usize, ic: usize) -> (f64, f64) {
    let g = |r: usize, c: usize| corr[r * cols + c] as f64;

    let ir_m = (ir + rows - 1) % rows;
    let ir_p = (ir + 1) % rows;
    let ic_m = (ic + cols - 1) % cols;
    let ic_p = (ic + 1) % cols;

    let dr = {
        let (ym, y0, yp) = (g(ir_m, ic), g(ir, ic), g(ir_p, ic));
        let d = ym - 2.0 * y0 + yp;
        if d.abs() > 1e-12 { 0.5 * (ym - yp) / d } else { 0.0 }
    };

    let dc = {
        let (xm, x0, xp) = (g(ir, ic_m), g(ir, ic), g(ir, ic_p));
        let d = xm - 2.0 * x0 + xp;
        if d.abs() > 1e-12 { 0.5 * (xm - xp) / d } else { 0.0 }
    };

    (dr, dc)
}

// ─── Upsampled-DFT sub-pixel ────────────────────────────────────────────────────

/// Evaluate the cross-correlation at fine positions near the integer shift (sr, sc)
/// using the unpadded H×W cross-spectrum via the matrix-DFT formula:
///
///   C(τr, τc) = (1/HW) Σ_{k,l} S[k,l] exp(2πi·k·τr/H) exp(2πi·l·τc/W)
///
/// Evaluates at a (2·half+1)² grid with spacing 1/upsample around (sr, sc).
/// Returns (dr, dc) — the sub-pixel correction to add to (sr, sc).
fn dft_subpixel(
    f_cross: &[Complex<f32>],
    rows: usize, cols: usize,
    sr: isize, sc: isize,
    upsample: usize,
) -> (f64, f64) {
    let half  = (upsample * 3 / 2) as isize;
    let npts  = (2 * half + 1) as usize;
    let pi2   = 2.0 * std::f64::consts::PI;

    // Step 1: tmp[k, n] = Σ_l  S[k,l] · exp(2πi · freq_l · col_pos[n] / cols)
    //         where col_pos[n] = sc + (n − half) / upsample
    //         and freq_l is the signed frequency index: l if l < cols/2 else l − cols
    //         (standard fftfreq convention; without this, negative-frequency bins
    //          accumulate with the wrong phase sign and destroy the true peak)
    let mut tmp = vec![(0.0f64, 0.0f64); rows * npts];
    for n in 0..npts {
        let cp = sc as f64 + (n as isize - half) as f64 / upsample as f64;
        for k in 0..rows {
            let mut re = 0.0f64;
            let mut im = 0.0f64;
            for l in 0..cols {
                let fl = if l * 2 < cols { l as f64 } else { l as f64 - cols as f64 };
                let ph = pi2 * fl * cp / cols as f64;
                let (sv, cv) = ph.sin_cos();
                let fc = f_cross[k * cols + l];
                re += fc.re as f64 * cv - fc.im as f64 * sv;
                im += fc.re as f64 * sv + fc.im as f64 * cv;
            }
            tmp[k * npts + n] = (re, im);
        }
    }

    // Step 2: cup[m, n] = Σ_k  tmp[k,n] · exp(2πi · freq_k · row_pos[m] / rows)
    //         → find peak of |cup|²
    let mut peak_val = f64::NEG_INFINITY;
    let (mut pm, mut pn) = (half as usize, half as usize);
    for m in 0..npts {
        let rp = sr as f64 + (m as isize - half) as f64 / upsample as f64;
        for n in 0..npts {
            let mut re = 0.0f64;
            let mut im = 0.0f64;
            for k in 0..rows {
                let fk = if k * 2 < rows { k as f64 } else { k as f64 - rows as f64 };
                let ph = pi2 * fk * rp / rows as f64;
                let (sv, cv) = ph.sin_cos();
                let (tr, ti) = tmp[k * npts + n];
                re += tr * cv - ti * sv;
                im += tr * sv + ti * cv;
            }
            let mag2 = re * re + im * im;
            if mag2 > peak_val { peak_val = mag2; pm = m; pn = n; }
        }
    }

    (
        (pm as isize - half) as f64 / upsample as f64,
        (pn as isize - half) as f64 / upsample as f64,
    )
}

// ─── Translation application ─────────────────────────────────────────────────────

#[inline]
fn bilinear(page: &[f32], w: usize, h: usize, x: f64, y: f64) -> f32 {
    if x < 0.0 || y < 0.0 || x > (w - 1) as f64 || y > (h - 1) as f64 {
        return 0.0; // out-of-bounds: fill with black (matches MATLAB imwarp default)
    }
    let x0 = x.floor() as usize;
    let y0 = y.floor() as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = (x - x0 as f64) as f32;
    let fy = (y - y0 as f64) as f32;
    (1.0 - fy) * ((1.0 - fx) * page[y0 * w + x0] + fx * page[y0 * w + x1])
        + fy       * ((1.0 - fx) * page[y1 * w + x0] + fx * page[y1 * w + x1])
}

/// Apply translation (dx, dy): output[y, x] = input[y − dy, x − dx] (bilinear).
fn apply_translation(page: &[f32], w: usize, h: usize, dx: f64, dy: f64) -> Vec<f32> {
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            out[y * w + x] = bilinear(page, w, h, x as f64 - dx, y as f64 - dy);
        }
    }
    out
}

// ─── GPU module ──────────────────────────────────────────────────────────────────

#[cfg(feature = "gpu")]
mod gpu {
    use super::*;

    // ── cuFFT raw FFI ────────────────────────────────────────────────────────────
    mod ffi {
        use std::os::raw::c_int;

        pub type CufftHandle = c_int;
        pub type CufftResult = c_int;

        #[repr(C)]
        pub enum CufftType { R2C = 0x2a, C2R = 0x2c }

        extern "C" {
            pub fn cufftPlan2d(plan: *mut CufftHandle, nx: c_int, ny: c_int, typ: CufftType) -> CufftResult;
            pub fn cufftExecR2C(plan: CufftHandle, idata: *mut f32, odata: *mut f32) -> CufftResult;
            pub fn cufftExecC2R(plan: CufftHandle, idata: *mut f32, odata: *mut f32) -> CufftResult;
            pub fn cufftDestroy(plan: CufftHandle) -> CufftResult;
        }

        pub fn check(r: CufftResult) -> anyhow::Result<()> {
            if r == 0 { Ok(()) } else { Err(anyhow::anyhow!("cuFFT error code {}", r)) }
        }
    }

    /// Query the compute capability of an already-initialised device via the
    /// CUDA driver API directly, rather than NVML: NVML's own
    /// cuda_compute_capability() query has been observed to fail on at least
    /// one lab SLURM node for a GTX TITAN X, silently falling back to the old
    /// default of (7, 5) here — newer than the TITAN X's real (5, 2). Before
    /// the sm52 PTX variant existed, that mismatch was masked by always
    /// loading the single sm61-precompiled kernel regardless of detected cc,
    /// which itself couldn't JIT onto the TITAN X either (CUDA_ERROR_INVALID_PTX,
    /// silently caught by the CPU fallback). The driver-level attribute query
    /// doesn't depend on NVML at all, only on the CudaDevice already having
    /// initialised successfully (true by the time this is called). Falls back
    /// to (5, 2) — Maxwell, the oldest GPU in the lab — only if that query
    /// itself somehow fails; guessing too low is always safe (PTX/JIT is
    /// forward-compatible), unlike guessing too high.
    pub fn compute_capability(dev: &CudaDevice) -> (u32, u32) {
        use cudarc::driver::sys::CUdevice_attribute;
        let major = dev.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR);
        let minor = dev.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR);
        match (major, minor) {
            (Ok(maj), Ok(min)) => (maj as u32, min as u32),
            _ => (5, 2),
        }
    }

    // ── GPU context ──────────────────────────────────────────────────────────────

    pub struct GpuCtx {
        pub dev:      Arc<CudaDevice>,
        pub mul_fn:   cudarc::driver::CudaFunction,
        pub plan_fwd: ffi::CufftHandle,  // R2C plan for (ph × pw)
        pub plan_inv: ffi::CufftHandle,  // C2R plan for (ph × pw)
    }

    impl GpuCtx {
        pub fn new(gpu_id: u32, ph: usize, pw: usize) -> Result<Self> {
            let dev = CudaDevice::new(gpu_id as usize)
                .with_context(|| format!("Cannot init CUDA device {gpu_id}"))?;

            let (maj, min) = compute_capability(&dev);
            #[cfg(unix)]
            let cc = maj * 10 + min;

            // Load xcorr kernel: precompiled PTX on Linux for known archs,
            // NVRTC (exact detected arch) on Windows always, and on Linux too
            // for any GPU older than our oldest precompiled variant (sm52) —
            // PTX is only forward-JIT-compatible, so there is no safe
            // precompiled choice left below that floor.
            #[cfg(unix)]
            {
                let ptx: cudarc::nvrtc::Ptx = if cc >= 61 {
                    println!("  GPU compute_{maj}{min}  (kernel PTX precompiled for SM 6.1+)");
                    let ptx_str = std::str::from_utf8(crate::XCORR_PTX_SM61)
                        .context("xcorr PTX is not valid UTF-8")?;
                    ptx_str.into()
                } else if cc >= 52 {
                    println!("  GPU compute_{maj}{min}  (kernel PTX precompiled for SM 5.2+)");
                    let ptx_str = std::str::from_utf8(crate::XCORR_PTX_SM52)
                        .context("xcorr PTX is not valid UTF-8")?;
                    ptx_str.into()
                } else {
                    println!("  GPU compute_{maj}{min}  (no precompiled PTX for this architecture; compiling via NVRTC)");
                    let opts = cudarc::nvrtc::CompileOptions {
                        options: vec![format!("--gpu-architecture=compute_{maj}{min}")],
                        ..Default::default()
                    };
                    cudarc::nvrtc::compile_ptx_with_opts(crate::XCORR_KERNEL_SRC, opts)?
                };
                dev.load_ptx(ptx, "xcorr", &["cross_conj_mul"])?;
            }
            #[cfg(windows)]
            {
                println!("  GPU compute_{maj}{min}  (compiling xcorr kernel via NVRTC...)");
                let opts = cudarc::nvrtc::CompileOptions {
                    options: vec![format!("--gpu-architecture=compute_{maj}{min}")],
                    ..Default::default()
                };
                let ptx = cudarc::nvrtc::compile_ptx_with_opts(crate::XCORR_KERNEL_SRC, opts)?;
                dev.load_ptx(ptx, "xcorr", &["cross_conj_mul"])?;
            }
            let mul_fn = dev.get_func("xcorr", "cross_conj_mul")
                .ok_or_else(|| anyhow!("CUDA function 'cross_conj_mul' not found after load"))?;

            let (plan_fwd, plan_inv) = unsafe {
                let mut pf: ffi::CufftHandle = 0;
                let mut pi: ffi::CufftHandle = 0;
                ffi::check(ffi::cufftPlan2d(&mut pf, ph as i32, pw as i32, ffi::CufftType::R2C))?;
                ffi::check(ffi::cufftPlan2d(&mut pi, ph as i32, pw as i32, ffi::CufftType::C2R))?;
                (pf, pi)
            };

            Ok(Self { dev, mul_fn, plan_fwd, plan_inv })
        }
    }

    impl Drop for GpuCtx {
        fn drop(&mut self) {
            unsafe {
                ffi::cufftDestroy(self.plan_fwd);
                ffi::cufftDestroy(self.plan_inv);
            }
        }
    }

    // ── GPU cross-correlation ────────────────────────────────────────────────────

    pub fn cross_corr_gpu(
        ref_img: &[f32], cur_img: &[f32],
        rows: usize, cols: usize,
        ph: usize, pw: usize,
        ctx: &GpuCtx,
    ) -> Result<Vec<f32>> {
        let n_real  = ph * pw;
        let n_cplx  = ph * (pw / 2 + 1);     // complex pairs in R2C output
        let n_cf32  = n_cplx * 2;             // f32 values for those pairs

        // Build zero-padded host arrays
        let mut h_ref = vec![0.0f32; n_real];
        let mut h_cur = vec![0.0f32; n_real];
        for r in 0..rows {
            for c in 0..cols {
                h_ref[r * pw + c] = ref_img[r * cols + c];
                h_cur[r * pw + c] = cur_img[r * cols + c];
            }
        }

        // Host → device
        let d_ref  = ctx.dev.htod_sync_copy(&h_ref)?;
        let d_cur  = ctx.dev.htod_sync_copy(&h_cur)?;
        let d_fref  = ctx.dev.alloc_zeros::<f32>(n_cf32)?;
        let d_fcur  = ctx.dev.alloc_zeros::<f32>(n_cf32)?;
        let mut d_crs   = ctx.dev.alloc_zeros::<f32>(n_cf32)?;
        let d_corr  = ctx.dev.alloc_zeros::<f32>(n_real)?;

        // Forward R2C FFTs
        unsafe {
            let rr = *d_ref.device_ptr()  as *mut f32;
            let rc = *d_cur.device_ptr()  as *mut f32;
            let fr = *d_fref.device_ptr() as *mut f32;
            let fc = *d_fcur.device_ptr() as *mut f32;
            ffi::check(ffi::cufftExecR2C(ctx.plan_fwd, rr, fr))?;
            ffi::check(ffi::cufftExecR2C(ctx.plan_fwd, rc, fc))?;
        }
        ctx.dev.synchronize()?;

        // Cross-spectrum: d_crs = d_fref * conj(d_fcur)
        let tpb    = 256u32;
        let blocks = (n_cplx as u32 + tpb - 1) / tpb;
        let cfg    = LaunchConfig { grid_dim: (blocks, 1, 1), block_dim: (tpb, 1, 1), shared_mem_bytes: 0 };
        unsafe {
            ctx.mul_fn.clone().launch(cfg, (&d_fref, &d_fcur, &mut d_crs, n_cplx as i32))?;
        }
        ctx.dev.synchronize()?;

        // Inverse C2R FFT
        unsafe {
            let ci = *d_crs.device_ptr()  as *mut f32;
            let co = *d_corr.device_ptr() as *mut f32;
            ffi::check(ffi::cufftExecC2R(ctx.plan_inv, ci, co))?;
        }
        ctx.dev.synchronize()?;

        // Device → host; square each element (|C|²; cuFFT is unnormalized but
        // peak location is unaffected by the uniform scale factor)
        let h_corr: Vec<f32> = ctx.dev.dtoh_sync_copy(&d_corr)?;
        Ok(h_corr.iter().map(|&x| x * x).collect())
    }
}

// ─── Core registration algorithm ─────────────────────────────────────────────────

/// Register one hyperstack.
/// Returns (corrected_pages, offsets) where offsets[t] = (dx, dy) applied to frame t.
/// offsets[0] is always (0.0, 0.0) (reference frame is unchanged).
fn register(
    pages:          &[Vec<f32>],
    width:          u32,
    height:         u32,
    nc:             usize,
    nz:             usize,
    nt:             usize,
    channel:        usize,   // 1-based reference channel
    iter:          u8,
    crop:           bool,
    boxsize:        usize,
    subpixel:       &SubpixelMode,
    upsample:       usize,
    integer_shifts: bool,
    ctx:            &MaybeGpu,
) -> Result<(Vec<Vec<f32>>, Vec<(f64, f64)>)> {
    let w  = width  as usize;
    let h  = height as usize;
    let rc = channel.saturating_sub(1).min(nc - 1); // 0-based ref channel index

    // ── Step 1: extract reference channel; max-project along Z ──────────────────
    let projs: Vec<Vec<f32>> = (0..nt).map(|t| {
        let z_slices: Vec<&[f32]> = (0..nz)
            .map(|z| pages[t * nz * nc + z * nc + rc].as_slice())
            .collect();
        max_project_slices(z_slices.into_iter())
    }).collect();

    // ── Step 2: crop to centred ROI if requested ─────────────────────────────────
    let (reg_w, reg_h) = if crop {
        let b = boxsize.min(w).min(h);
        (b, b)
    } else {
        (w, h)
    };

    let reg_projs: Vec<Vec<f32>> = if crop {
        let b = boxsize.min(w).min(h);
        projs.iter().map(|p| crop_center(p, w, h, b)).collect()
    } else {
        // Take owned copies (mean-subtract will mutate)
        projs.iter().map(|p| p.clone()).collect()
    };

    // ── Step 3: mean-subtract and compute shifts ─────────────────────────────────
    let mut reg_projs: Vec<Vec<f32>> = reg_projs; // rebind as mutable
    for p in reg_projs.iter_mut() { mean_subtract(p); }

    let mut offsets = vec![(0.0f64, 0.0f64); nt];
    let mut ref_proj = reg_projs[0].clone();

    for t in 1..nt {
        let cur_proj = &reg_projs[t];

        let (corr_sq, f_cross) = compute_xcorr(
            &ref_proj, cur_proj, reg_h, reg_w, subpixel, ctx,
        )?;

        // Integer shift from peak in the padded (2H-1)×(2W-1) cross-correlation.
        // We compute IFFT(FFT(Ref) * conj(FFT(X))), so zero lag is at index (0,0).
        // Positive shifts occupy indices 1..ph/2; negative shifts wrap to ph/2+1..ph-1.
        let ph = 2 * reg_h - 1;
        let pw = 2 * reg_w - 1;
        let (ip_r, ip_c) = peak_location(&corr_sq, pw);
        let sr = if ip_r <= ph / 2 { ip_r as isize } else { ip_r as isize - ph as isize };
        let sc = if ip_c <= pw / 2 { ip_c as isize } else { ip_c as isize - pw as isize };

        // Sub-pixel refinement
        let (dr, dc) = match subpixel {
            SubpixelMode::Parabolic => parabolic_subpixel(&corr_sq, ph, pw, ip_r, ip_c),
            SubpixelMode::Dft       => {
                if f_cross.is_empty() {
                    // f_cross not computed (shouldn't happen), fall back
                    (0.0, 0.0)
                } else {
                    dft_subpixel(&f_cross, reg_h, reg_w, sr, sc, upsample)
                }
            }
        };

        offsets[t] = (sc as f64 + dc, sr as f64 + dr); // (dx, dy)

        if iter == 1 {
            ref_proj = reg_projs[t].clone();
        }
    }

    // ── Step 4: cumulative sum for iterative mode ────────────────────────────────
    if iter == 1 {
        let mut cum_dx = 0.0f64;
        let mut cum_dy = 0.0f64;
        for (dx, dy) in offsets.iter_mut() {
            cum_dx += *dx;
            cum_dy += *dy;
            *dx = cum_dx;
            *dy = cum_dy;
        }
    }

    // ── Step 5: apply translations to all channels + Z-planes ────────────────────
    let mut corrected: Vec<Vec<f32>> = pages.to_vec();
    for t in 1..nt {  // t=0 is the reference; leave unchanged
        let (dx, dy) = offsets[t];
        let (adx, ady) = if integer_shifts {
            (dx.round(), dy.round())
        } else {
            (dx, dy)
        };
        if adx == 0.0 && ady == 0.0 { continue; }
        for z in 0..nz {
            for c in 0..nc {
                let idx = t * nz * nc + z * nc + c;
                corrected[idx] = apply_translation(&pages[idx], w, h, adx, ady);
            }
        }
    }

    Ok((corrected, offsets))
}

// ─── Process one TIFF file ───────────────────────────────────────────────────────

fn process_file(
    in_path:  &Path,
    out_dir:  &Path,
    channel:  usize,
    iter:    u8,
    crop:     bool,
    boxsize:  usize,
    subpixel: &SubpixelMode,
    upsample: usize,
    integer_shifts: bool,
    opts:     &WriteOpts,
    ctx:      &MaybeGpu,
    offsets_only: bool,
    out_path_override: Option<&Path>,
) -> Result<()> {
    let stem = in_path.file_stem().and_then(|s| s.to_str()).unwrap_or("unknown");

    let (pages, width, height, meta, desc) = read_fiji_stack(in_path.to_str().unwrap_or(""))?;
    let total_pages = pages.len();
    let (nc, nz, nt) = infer_dims(&desc, total_pages);

    println!("  nC={nc}  nZ={nz}  nT={nt}  size={}×{}  pages={total_pages}", width, height);

    if nt <= 1 {
        println!("  → only 1 timepoint; nothing to register — skipping");
        return Ok(());
    }
    if channel < 1 || channel > nc {
        return Err(anyhow!("--channel {channel} out of range (nC={nc})"));
    }

    let (corrected, offsets) = register(
        &pages, width, height,
        nc, nz, nt,
        channel, iter,
        crop, boxsize,
        subpixel, upsample, integer_shifts,
        ctx,
    )?;

    // ── Per-channel display ranges from middle-Z plane at T=0 of corrected data ──
    let mid_z = nz / 2;
    let channel_ranges: Vec<(f64, f64)> = (0..nc)
        .map(|c| {
            let idx = mid_z * nc + c;  // t=0, z=mid_z, channel c
            let max = corrected.get(idx).map(|p| p.iter().copied().fold(0.0f32, f32::max)).unwrap_or(1.0);
            (0.0f64, max as f64)
        })
        .collect();
    let max_val = channel_ranges.iter().map(|&(_, m)| m as f32).fold(0.0f32, f32::max);

    // ── Write corrected hyperstack (skipped in --offsets-only mode) ──────────────
    let out_tiff = out_path_override.map(|p| p.to_path_buf())
        .unwrap_or_else(|| out_dir.join(format!("{stem}_registered.tif")));
    if !offsets_only {
        let ij_desc  = ij_desc_minimal(nc, nz, nt, max_val);
        write_tiff_imagej(out_tiff.to_str().unwrap_or(""),
                          &corrected, width, height, &ij_desc, &meta, opts, &channel_ranges)?;
        println!("  → {}", out_tiff.display());
    }

    // ── Write offsets CSV — named after the output TIFF (not the input) ──────────
    let csv_stem = out_tiff.file_stem().and_then(|s| s.to_str()).unwrap_or(stem);
    let out_csv  = out_tiff.parent().unwrap_or(out_dir).join(format!("{csv_stem}_offsets.csv"));
    let mut csv = BufWriter::new(
        File::create(&out_csv)
            .with_context(|| format!("Cannot create CSV: {}", out_csv.display()))?,
    );
    writeln!(csv, "frame,dx,dy")?;
    for (t, &(dx, dy)) in offsets.iter().enumerate() {
        writeln!(csv, "{},{:.6},{:.6}", t + 1, dx, dy)?;
    }
    csv.flush()?;
    println!("  → {}", out_csv.display());

    Ok(())
}

// ─── Split-stack helpers ──────────────────────────────────────────────────────────

/// Parse "{base}_C{c}_T{t}" from a file stem. Returns (base, c, t) with 1-based c and t.
fn parse_split_suffix(stem: &str) -> Option<(String, usize, usize)> {
    let t_pos = stem.rfind("_T")?;
    let t: usize = stem[t_pos + 2..].parse().ok()?;
    let base_c = &stem[..t_pos];
    let c_pos = base_c.rfind("_C")?;
    let c: usize = base_c[c_pos + 2..].parse().ok()?;
    Some((base_c[..c_pos].to_string(), c, t))
}

/// Register a group of split-stack files ({base}_C{c}_T{t}.tif).
/// Assembles them into an xyczt array, runs register(), then writes one corrected file
/// per (c, t) back to out_dir using the same naming convention.
fn process_split_group(
    base:           &str,
    entries:        &[(PathBuf, usize, usize)],   // (path, c_1based, t_1based)
    out_dir:        &Path,
    channel:        usize,
    iter:           u8,
    crop:           bool,
    boxsize:        usize,
    subpixel:       &SubpixelMode,
    upsample:       usize,
    integer_shifts: bool,
    opts:           &WriteOpts,
    ctx:            &MaybeGpu,
    offsets_only:   bool,
) -> Result<()> {
    let nc = entries.iter().map(|(_, c, _)| *c).max().unwrap_or(1);
    let nt = entries.iter().map(|(_, _, t)| *t).max().unwrap_or(1);

    // Read first file to obtain dimensions, nZ, and resolution metadata.
    let (first_pages, width, height, meta, _) =
        read_fiji_stack(entries[0].0.to_str().unwrap_or(""))?;
    let nz = first_pages.len();
    let w  = width  as usize;
    let h  = height as usize;

    println!("  nC={nc}  nZ={nz}  nT={nt}  size={width}×{height}  ({} files)", entries.len());

    if nt <= 1 {
        println!("  → only 1 timepoint; nothing to register — skipping");
        return Ok(());
    }
    if channel < 1 || channel > nc {
        return Err(anyhow!("--channel {channel} out of range (nC={nc})"));
    }

    // Assemble combined pages array in xyczt order: page = t*nZ*nC + z*nC + c (0-based).
    let mut pages: Vec<Vec<f32>> = vec![vec![0.0f32; w * h]; nt * nz * nc];

    // Place first file's pages (already read above).
    let (_, c1, t1) = &entries[0];
    for (z, pg) in first_pages.into_iter().enumerate().take(nz) {
        pages[(t1 - 1) * nz * nc + z * nc + (c1 - 1)] = pg;
    }

    // Load remaining files.
    for (path, c1, t1) in entries.iter().skip(1) {
        let (file_pages, fw, fh, _, _) = read_fiji_stack(path.to_str().unwrap_or(""))?;
        if fw != width || fh != height {
            return Err(anyhow!(
                "{}: dimensions {fw}×{fh} differ from group ({width}×{height})",
                path.display()
            ));
        }
        let c0 = c1 - 1;
        let t0 = t1 - 1;
        for (z, pg) in file_pages.into_iter().enumerate().take(nz) {
            pages[t0 * nz * nc + z * nc + c0] = pg;
        }
    }

    let (corrected, offsets) = register(
        &pages, width, height, nc, nz, nt,
        channel, iter, crop, boxsize, subpixel, upsample, integer_shifts, ctx,
    )?;

    // Per-channel display ranges from middle-Z plane at T=0.
    let mid_z = nz / 2;
    let channel_ranges: Vec<(f64, f64)> = (0..nc)
        .map(|c| {
            let max = corrected.get(mid_z * nc + c)
                .map(|p| p.iter().copied().fold(0.0f32, f32::max))
                .unwrap_or(1.0);
            (0.0f64, max as f64)
        })
        .collect();

    // Write corrected split files (skipped in --offsets-only mode).
    if !offsets_only { for t in 0..nt {
        for c in 0..nc {
            let out_path = out_dir.join(format!("{base}_C{}_T{}.tif", c + 1, t + 1));
            let z_pages: Vec<Vec<f32>> = (0..nz)
                .map(|z| corrected[t * nz * nc + z * nc + c].clone())
                .collect();
            let max_val = channel_ranges[c].1 as f32;
            let ij_desc  = ij_desc_minimal(1, nz, 1, max_val);
            write_tiff_imagej(
                out_path.to_str().unwrap_or(""),
                &z_pages, width, height, &ij_desc, &meta, opts,
                &channel_ranges[c..c + 1],
            )?;
        }
    } }  // end if !offsets_only
    if !offsets_only {
        println!("  → {nt}×{nc} split files written to {}", out_dir.display());
    }

    // Write offsets CSV.
    let out_csv = out_dir.join(format!("{base}_offsets.csv"));
    let mut csv = BufWriter::new(
        File::create(&out_csv)
            .with_context(|| format!("Cannot create CSV: {}", out_csv.display()))?,
    );
    writeln!(csv, "frame,dx,dy")?;
    for (t, &(dx, dy)) in offsets.iter().enumerate() {
        writeln!(csv, "{},{:.6},{:.6}", t + 1, dx, dy)?;
    }
    csv.flush()?;
    println!("  → {}", out_csv.display());

    Ok(())
}

// ─── Sleep prevention (Windows) ─────────────────────────────────────────────────
// RAII guard so every early return / `?` error still restores normal sleep
// behaviour when it drops.

/// Opt this process out of Windows power throttling (EcoQoS). On hybrid
/// Intel CPUs (P- and E-cores) Windows otherwise runs a process it considers
/// to be in the background -- launched from a console not in focus, by the
/// job submitter or Processing_suiteR -- on the efficiency cores: measured
/// 1.9x slower (2026-09-26). This changes only where threads are scheduled,
/// never what they compute. Resolved at run time, so the binary still starts
/// on Windows versions without the API (the call is then skipped).
#[cfg(windows)]
fn disable_power_throttling() {
    #[repr(C)]
    struct PowerThrottlingState {
        version: u32,
        control_mask: u32,
        state_mask: u32,
    }
    extern "system" {
        fn GetModuleHandleA(name: *const u8) -> isize;
        fn GetProcAddress(module: isize, name: *const u8) -> *const std::ffi::c_void;
        fn GetCurrentProcess() -> isize;
    }
    type SetProcessInformationFn = unsafe extern "system" fn(isize, i32, *const std::ffi::c_void, u32) -> i32;
    unsafe {
        let kernel32 = GetModuleHandleA(b"kernel32.dll\0".as_ptr());
        if kernel32 == 0 {
            return;
        }
        let f = GetProcAddress(kernel32, b"SetProcessInformation\0".as_ptr());
        if f.is_null() {
            return;
        }
        let f: SetProcessInformationFn = std::mem::transmute(f);
        // ProcessPowerThrottling = 4; ControlMask EXECUTION_SPEED (1) with
        // StateMask 0 = never throttle.
        let state = PowerThrottlingState { version: 1, control_mask: 1, state_mask: 0 };
        f(
            GetCurrentProcess(),
            4,
            &state as *const PowerThrottlingState as *const std::ffi::c_void,
            std::mem::size_of::<PowerThrottlingState>() as u32,
        );
    }
}

#[cfg(windows)]
struct SleepGuard;

#[cfg(windows)]
impl SleepGuard {
    fn new() -> Self {
        #[cfg(windows)]
        disable_power_throttling();
        use windows::Win32::System::Power::{
            SetThreadExecutionState, ES_AWAYMODE_REQUIRED, ES_CONTINUOUS, ES_SYSTEM_REQUIRED,
        };
        unsafe {
            SetThreadExecutionState(ES_CONTINUOUS | ES_SYSTEM_REQUIRED | ES_AWAYMODE_REQUIRED);
        }
        SleepGuard
    }
}

#[cfg(windows)]
impl Drop for SleepGuard {
    fn drop(&mut self) {
        use windows::Win32::System::Power::{SetThreadExecutionState, ES_CONTINUOUS};
        unsafe {
            SetThreadExecutionState(ES_CONTINUOUS);
        }
    }
}

#[cfg(not(windows))]
struct SleepGuard;

#[cfg(not(windows))]
impl SleepGuard {
    fn new() -> Self {
        SleepGuard
    }
}

// ─── main ────────────────────────────────────────────────────────────────────────

fn main() -> Result<()> {
    let _sleep_guard = SleepGuard::new();

    let t0 = std::time::Instant::now();
    let args = Args::parse();

    // Parse sub-pixel mode. Case-insensitive: job files in the wild use
    // "DFT" (uppercase) for reg_subpixel — confirmed MATLAB's own dispatcher
    // passes that value through unchanged too, so a case-sensitive match
    // here made this tool reject a value MATLAB's side never validated at
    // all, purely a parsing gap in this binary rather than a real
    // MATLAB/RUST behavioral difference.
    let subpixel = match args.subpixel.to_lowercase().as_str() {
        "parabolic" => SubpixelMode::Parabolic,
        "dft"       => SubpixelMode::Dft,
        _ => return Err(anyhow!("Unknown --subpixel '{}': use 'parabolic' or 'dft'", args.subpixel)),
    };
    if args.iter > 1 {
        return Err(anyhow!("--iter must be 0 or 1"));
    }

    let input_path = PathBuf::from(args.dir.trim());
    let (dir, output_file_override): (String, Option<PathBuf>) =
        if input_path.is_file() {
            let parent = input_path.parent()
                .and_then(|p| p.to_str())
                .filter(|s| !s.is_empty())
                .unwrap_or(".")
                .to_string();
            let ov = if !args.outputdir.trim().is_empty()
                && Path::new(args.outputdir.trim())
                    .extension()
                    .map_or(false, |e| e.eq_ignore_ascii_case("tif"))
            {
                Some(PathBuf::from(args.outputdir.trim()))
            } else {
                None
            };
            (parent, ov)
        } else {
            (args.dir.trim().to_string(), None)
        };

    let out_dir = if let Some(ref ov) = output_file_override {
        ov.parent()
            .filter(|p| p.to_str().map_or(false, |s| !s.is_empty()))
            .map(|p| p.to_path_buf())
            .unwrap_or_else(|| PathBuf::from("."))
    } else if args.outputdir.trim().is_empty() {
        PathBuf::from(&dir)
    } else {
        PathBuf::from(args.outputdir.trim())
    };
    fs::create_dir_all(&out_dir)
        .with_context(|| format!("Cannot create output directory: {}", out_dir.display()))?;

    // Discover .tif/.tiff files — single file if input is a file, otherwise scan directory.
    let tif_files: Vec<PathBuf> = if input_path.is_file() {
        vec![input_path.clone()]
    } else {
        let mut v: Vec<PathBuf> = fs::read_dir(Path::new(&dir))
            .with_context(|| format!("Cannot read directory: {dir}"))?
            .filter_map(|e| e.ok())
            .map(|e| e.path())
            .filter(|p| {
                p.extension()
                    .and_then(|s| s.to_str())
                    .map(|s| s.eq_ignore_ascii_case("tif") || s.eq_ignore_ascii_case("tiff"))
                    .unwrap_or(false)
            })
            .collect();
        v.sort();
        v
    };

    let threads = args.threads.max(1)
        .min(std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1));
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .context("Failed to build thread pool")?;

    println!();
    println!("{BANNER}");
    println!("Input directory  : {dir}");
    println!("Output directory : {}", out_dir.display());
    println!("Input mode       : {}", if args.process_split_stacks { "split stacks (*_C{c}_T{t}.tif)" } else { "merged hyperstacks" });
    println!("Reference channel: {}", args.channel);
    println!("Mode (iter)      : {}", args.iter);
    println!("Sub-pixel        : {} (upsample={})", args.subpixel,
             if subpixel == SubpixelMode::Dft { args.upsample } else { 0 });
    println!("Integer shifts   : {}", args.integer_shifts);
    println!("Crop ROI         : {} (boxsize={})", args.crop, args.boxsize);
    println!("GPU              : {}", if args.gpu { "requested" } else { "no" });
    println!("Output format    : {}", if args.save_u16 { "u16" } else { "f32" });
    println!("TIFF mode        : {}", if args.fiji_mode { "Fiji large-file" } else { "BigTIFF" });
    println!("Threads          : {threads}");
    if args.offsets_only {
        println!("Mode             : offsets-only (no corrected TIFFs written)");
    }
    println!();

    let opts = WriteOpts { save_u16: args.save_u16, fiji_mode: args.fiji_mode };

    #[cfg(feature = "gpu")]
    let use_gpu = args.gpu;
    #[cfg(not(feature = "gpu"))]
    let use_gpu = {
        if args.gpu {
            eprintln!("note: --gpu has no effect (tool was not compiled with --features gpu)");
        }
        false
    };
    let _ = use_gpu;

    let opts     = Arc::new(opts);
    let subpixel = Arc::new(subpixel);
    let out_dir  = Arc::new(out_dir);

    if args.process_split_stacks {
        // ── Split-stack mode ─────────────────────────────────────────────────────
        // Group *_C{c}_T{t}.tif files by their common base name.
        let mut groups: std::collections::BTreeMap<String, Vec<(PathBuf, usize, usize)>> =
            std::collections::BTreeMap::new();
        for path in &tif_files {
            if let Some((base, c, t)) = path.file_stem()
                .and_then(|s| s.to_str())
                .and_then(|s| parse_split_suffix(s))
            {
                groups.entry(base).or_default().push((path.clone(), c, t));
            }
        }
        for entries in groups.values_mut() {
            entries.sort_by_key(|(_, c, t)| (*t, *c));
        }
        if groups.is_empty() {
            println!("No split-stack groups (*_C{{c}}_T{{t}}.tif) found in {dir}");
            return Ok(());
        }
        let groups: Vec<(String, Vec<(PathBuf, usize, usize)>)> = groups.into_iter().collect();
        println!("Groups found     : {}", groups.len());
        println!();

        let total   = groups.len();
        let counter = AtomicUsize::new(0);

        pool.install(|| {
            groups.par_iter().try_for_each(|(base, entries)| {
                let n = counter.fetch_add(1, Ordering::Relaxed) + 1;
                println!("[{n}/{total}] {base}  ({} files)", entries.len());

                let ctx: MaybeGpu = {
                    #[cfg(feature = "gpu")]
                    if use_gpu {
                        match read_tiff_dimensions(&entries[0].0) {
                            Ok((w, h)) => {
                                let ph = 2 * h as usize - 1;
                                let pw = 2 * w as usize - 1;
                                match gpu::GpuCtx::new(args.gpu_id, ph, pw) {
                                    Ok(c)  => Some(Arc::new(c)),
                                    Err(e) => {
                                        eprintln!("  GPU init failed ({e}); falling back to CPU");
                                        None
                                    }
                                }
                            }
                            Err(_) => None,
                        }
                    } else { None }
                    #[cfg(not(feature = "gpu"))]
                    ()
                };

                process_split_group(
                    base, entries, &out_dir,
                    args.channel, args.iter,
                    args.crop, args.boxsize,
                    &subpixel, args.upsample,
                    args.integer_shifts,
                    &opts, &ctx, args.offsets_only,
                ).with_context(|| format!("Processing group {base}"))
            })
        })?;
    } else {
        // ── Merged hyperstack mode ───────────────────────────────────────────────
        if tif_files.is_empty() {
            println!("No TIFF files found in {dir}");
            return Ok(());
        }
        println!("TIFF files found : {}", tif_files.len());
        println!();

        let total   = tif_files.len();
        let counter = AtomicUsize::new(0);

        pool.install(|| {
            tif_files.par_iter().try_for_each(|in_path| {
                let n = counter.fetch_add(1, Ordering::Relaxed) + 1;
                println!("[{n}/{total}] {}", in_path.display());

                let ctx: MaybeGpu = {
                    #[cfg(feature = "gpu")]
                    if use_gpu {
                        match read_tiff_dimensions(in_path) {
                            Ok((w, h)) => {
                                let ph = 2 * h as usize - 1;
                                let pw = 2 * w as usize - 1;
                                match gpu::GpuCtx::new(args.gpu_id, ph, pw) {
                                    Ok(c)  => Some(Arc::new(c)),
                                    Err(e) => {
                                        eprintln!("  GPU init failed ({e}); falling back to CPU");
                                        None
                                    }
                                }
                            }
                            Err(_) => None,
                        }
                    } else { None }
                    #[cfg(not(feature = "gpu"))]
                    ()
                };

                process_file(
                    in_path, &out_dir,
                    args.channel, args.iter,
                    args.crop, args.boxsize,
                    &subpixel, args.upsample,
                    args.integer_shifts,
                    &opts, &ctx, args.offsets_only,
                    output_file_override.as_deref(),
                ).with_context(|| format!("Processing {}", in_path.display()))
            })
        })?;
    }

    let elapsed = t0.elapsed();
    println!();
    println!("all files processed  ({:.1} s)", elapsed.as_secs_f64());
    println!("Copyright 2026 Emmanuel Derivery @DeriveryLab");
    Ok(())
}

// ─── TIFF dimensions helper (for GPU context creation) ───────────────────────────

#[cfg(feature = "gpu")]
fn read_tiff_dimensions(path: &Path) -> Result<(u32, u32)> {
    let file = BufReader::new(
        File::open(path).with_context(|| format!("Cannot open: {}", path.display()))?,
    );
    let mut dec = Decoder::new(file).context("TIFF decode init")?;
    let (w, h) = dec.dimensions().context("Cannot read dimensions")?;
    Ok((w, h))
}

// ===========================================================================
// TIFF I/O layer  (adapted from RUST_metamorph_extraction/src/main.rs)
// ===========================================================================

struct TiffMeta {
    xres:     (u32, u32),
    yres:     (u32, u32),
    res_unit: u16,
}

/// Read the first IFD's ImageDescription + resolution tags + all pages as f32.
fn read_fiji_stack(path: &str) -> Result<(Vec<Vec<f32>>, u32, u32, TiffMeta, String)> {
    let little_endian = {
        let mut magic = [0u8; 2];
        File::open(path)
            .with_context(|| format!("Cannot open: {path}"))?
            .read_exact(&mut magic)?;
        magic == *b"II"
    };

    let file = BufReader::new(
        File::open(path).with_context(|| format!("Cannot open TIFF: {path}"))?,
    );
    let mut dec = Decoder::new(file).context("TIFF decoder init")?;
    let (width, height) = dec.dimensions().context("Cannot read TIFF dimensions")?;

    let rational = |v: Value| -> (u32, u32) {
        match v {
            Value::Rational(n, d) => (n, d),
            Value::List(vals) => vals.into_iter()
                .find_map(|x| if let Value::Rational(n, d) = x { Some((n, d)) } else { None })
                .unwrap_or((1, 1)),
            _ => (1, 1),
        }
    };
    let xres     = dec.get_tag(Tag::XResolution).ok().map(rational).unwrap_or((1, 1));
    let yres     = dec.get_tag(Tag::YResolution).ok().map(rational).unwrap_or((1, 1));
    let res_unit = match dec.get_tag(Tag::ResolutionUnit).ok() {
        Some(Value::Short(u))    => u,
        Some(Value::Unsigned(u)) => u as u16,
        _ => 1,
    };
    let meta = TiffMeta { xres, yres, res_unit };

    let desc0 = match dec.get_tag(Tag::ImageDescription).ok() {
        Some(Value::Ascii(s)) => s,
        _ => String::new(),
    };
    let strip_off0: Option<u64> = dec.get_tag(Tag::StripOffsets).ok().and_then(value_to_u64);

    let sample_format: u16 = match dec.get_tag(Tag::SampleFormat).ok() {
        Some(Value::Short(sf))    => sf,
        Some(Value::Unsigned(sf)) => sf as u16,
        Some(Value::List(vs))     => vs.into_iter().find_map(|v| match v {
            Value::Short(sf)    => Some(sf),
            Value::Unsigned(sf) => Some(sf as u16),
            _                   => None,
        }).unwrap_or(1),
        _ => 1,
    };
    let u32_is_float = sample_format == 3;

    let img0 = dec.read_image().context("TIFF read_image failed")?;
    let actual_bps: u64 = match &img0 {
        DecodingResult::U8(_) | DecodingResult::I8(_)   => 1,
        DecodingResult::U16(_) | DecodingResult::I16(_) => 2,
        DecodingResult::U32(_) | DecodingResult::I32(_) | DecodingResult::F32(_) => 4,
        DecodingResult::U64(_) | DecodingResult::I64(_) | DecodingResult::F64(_) => 8,
    };
    let page0 = decode_result_to_f32(img0, u32_is_float);

    if !dec.more_images() {
        if let Some(p0_off) = strip_off0 {
            let bpp = width as u64 * height as u64 * actual_bps;
            let total: usize = if let Some(n) = parse_ij_total_pages(&desc0) {
                n
            } else if bpp > 0 {
                let fsize = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
                let inf = (fsize.saturating_sub(p0_off) / bpp) as usize;
                if inf > 1 { eprintln!("  note: no 'images=' in {path}; inferred {inf} page(s)"); }
                inf
            } else { 1 };

            if total > 1 {
                drop(dec);
                let mut pages = Vec::with_capacity(total);
                pages.push(page0);
                let mut f = File::open(path)?;
                for i in 1..total {
                    f.seek(SeekFrom::Start(p0_off + i as u64 * bpp))?;
                    let mut buf = vec![0u8; bpp as usize];
                    f.read_exact(&mut buf)
                        .with_context(|| format!("Reading page {i} from {path}"))?;
                    pages.push(raw_bytes_to_f32(&buf, (actual_bps * 8) as u16, u32_is_float, little_endian));
                }
                return Ok((pages, width, height, meta, desc0));
            }
        }
        return Ok((vec![page0], width, height, meta, desc0));
    }

    let mut pages = vec![page0];
    loop {
        dec.next_image().context("TIFF next_image")?;
        let img = dec.read_image().context("TIFF read_image")?;
        pages.push(decode_result_to_f32(img, u32_is_float));
        if !dec.more_images() { break; }
    }
    Ok((pages, width, height, meta, desc0))
}

fn ij_desc_minimal(channels: usize, slices: usize, frames: usize, max_val: f32) -> String {
    let total = channels * slices * frames;
    format!(
        "ImageJ=1.53f\nimages={total}\nchannels={channels}\nslices={slices}\n\
         frames={frames}\nmin=0.0\nmax={max_val:.4}\nmode=grayscale"
    )
}

fn parse_ij_total_pages(desc: &str) -> Option<usize> {
    desc.lines()
        .find_map(|l| l.strip_prefix("images=").and_then(|v| v.trim().parse().ok()))
}

fn write_tiff_imagej(
    path:           &str,
    pages:          &[Vec<f32>],
    width:          u32,
    height:         u32,
    ij_desc:        &str,
    meta:           &TiffMeta,
    opts:           &WriteOpts,
    display_ranges: &[(f64, f64)],
) -> Result<()> {
    if opts.fiji_mode {
        write_tiff_fiji(path, pages, width, height, ij_desc, meta, opts.save_u16, display_ranges)
    } else {
        write_tiff_bigtiff(path, pages, width, height, ij_desc, meta, opts.save_u16)
    }
}

fn build_ij_display_ranges_metadata(ranges: &[(f64, f64)]) -> (Vec<u8>, Vec<u8>) {
    let n = ranges.len() as u32;
    let mut counts = Vec::with_capacity(8);
    counts.extend_from_slice(&12u32.to_le_bytes());
    counts.extend_from_slice(&(n * 16).to_le_bytes());
    let mut data = Vec::with_capacity((12 + n * 16) as usize);
    data.extend_from_slice(&0x494A_494Au32.to_le_bytes()); // IJIJ
    data.extend_from_slice(&0x7261_6E67u32.to_le_bytes()); // "rang"
    // Entry count of this type, as ImageJ's TiffEncoder writes it: 1 -- one
    // entry (one byte count in 50838) holding every channel's (min, max).
    // Writing the channel count here is tolerated by ImageJ (nothing follows
    // "rang"), but makes tifffile's ImageJ-metadata parser fail on
    // multi-channel files.
    data.extend_from_slice(&1u32.to_le_bytes());
    for &(min, max) in ranges {
        data.extend_from_slice(&min.to_le_bytes());
        data.extend_from_slice(&max.to_le_bytes());
    }
    (counts, data)
}

fn write_tiff_fiji(
    path: &str, pages: &[Vec<f32>], width: u32, height: u32,
    ij_desc: &str, meta: &TiffMeta, save_u16: bool,
    display_ranges: &[(f64, f64)],
) -> Result<()> {
    let bps: u32 = if save_u16 { 2 } else { 4 };
    let bytes_per_page: u32 = (width as u64 * height as u64 * bps as u64)
        .try_into().context("Page too large")?;
    let sample_fmt:    u16 = if save_u16 { 1 } else { 3 };
    let bits_per_smp:  u16 = if save_u16 { 16 } else { 32 };
    let desc_bytes = ij_desc.as_bytes();
    let desc_stored: u32 = desc_bytes.len() as u32 + 1;

    let (meta_counts, meta_data) = if display_ranges.is_empty() {
        (vec![], vec![])
    } else {
        build_ij_display_ranges_metadata(display_ranges)
    };
    let has_meta   = !meta_counts.is_empty();
    let n_tags: u16 = if has_meta { 18 } else { 16 };
    let ifd_end:      u32 = 8 + 2 + n_tags as u32 * 12 + 4;
    let xres_off:     u32 = ifd_end;
    let yres_off:     u32 = xres_off + 8;
    let desc_off:     u32 = yres_off + 8;
    let meta_cnt_off: u32 = desc_off + desc_stored;
    let meta_dat_off: u32 = meta_cnt_off + meta_counts.len() as u32;
    let data_start:   u32 = if has_meta { meta_dat_off + meta_data.len() as u32 } else { meta_cnt_off };

    let mut w = BufWriter::new(File::create(path).with_context(|| format!("Cannot create: {path}"))?);
    w.write_all(b"II")?;
    w.write_all(&42u16.to_le_bytes())?;
    w.write_all(&8u32.to_le_bytes())?;
    w.write_all(&n_tags.to_le_bytes())?;

    let mut entries: Vec<(u16, u16, u32, u32)> = vec![
        (254, 4, 1, 0),
        (256, 4, 1, width),
        (257, 4, 1, height),
        (258, 3, 1, bits_per_smp as u32),
        (259, 3, 1, 1),
        (262, 3, 1, 1),
        (270, 2, desc_stored, desc_off),
        (273, 4, 1, data_start),
        (277, 3, 1, 1),
        (278, 4, 1, height),
        (279, 4, 1, bytes_per_page),
        (282, 5, 1, xres_off),
        (283, 5, 1, yres_off),
        (284, 3, 1, 1),
        (296, 3, 1, meta.res_unit as u32),
        (339, 3, 1, sample_fmt as u32),
    ];
    if has_meta {
        entries.push((50838, 4, 2,                     meta_cnt_off));
        entries.push((50839, 1, meta_data.len() as u32, meta_dat_off));
    }
    entries.sort_unstable_by_key(|e| e.0);
    for (tag, typ, cnt, val) in &entries {
        w.write_all(&tag.to_le_bytes())?; w.write_all(&typ.to_le_bytes())?;
        w.write_all(&cnt.to_le_bytes())?; w.write_all(&val.to_le_bytes())?;
    }
    w.write_all(&0u32.to_le_bytes())?;
    w.write_all(&meta.xres.0.to_le_bytes())?; w.write_all(&meta.xres.1.to_le_bytes())?;
    w.write_all(&meta.yres.0.to_le_bytes())?; w.write_all(&meta.yres.1.to_le_bytes())?;
    w.write_all(desc_bytes)?; w.write_all(&[0u8])?;
    if has_meta { w.write_all(&meta_counts)?; w.write_all(&meta_data)?; }
    for page in pages {
        if save_u16 {
            for &x in page { w.write_all(&(x.clamp(0.0, 65535.0).round() as u16).to_le_bytes())?; }
        } else {
            for &x in page { w.write_all(&x.to_le_bytes())?; }
        }
    }
    w.flush()?;
    Ok(())
}

fn write_tiff_bigtiff(
    path: &str, pages: &[Vec<f32>], width: u32, height: u32,
    ij_desc: &str, meta: &TiffMeta, save_u16: bool,
) -> Result<()> {
    let n_pages = pages.len();
    if n_pages == 0 { return Ok(()); }
    let bps: u64          = if save_u16 { 2 } else { 4 };
    let bpp: u64          = width as u64 * height as u64 * bps;
    let sample_fmt: u16   = if save_u16 { 1 } else { 3 };
    let bits_smp: u16     = if save_u16 { 16 } else { 32 };
    let desc_bytes        = ij_desc.as_bytes();
    let desc_stored: u64  = desc_bytes.len() as u64 + 1;

    const N_P0: u64 = 16;
    const N_PK: u64 = 15;
    let ifd_p0: u64 = 8 + N_P0 * 20 + 8;
    let ifd_pk: u64 = 8 + N_PK * 20 + 8;

    let mut ifd_offs  = vec![0u64; n_pages];
    let mut data_offs = vec![0u64; n_pages];
    ifd_offs[0]  = 16;
    data_offs[0] = ifd_offs[0] + ifd_p0 + desc_stored;
    for k in 1..n_pages {
        ifd_offs[k]  = data_offs[k - 1] + bpp;
        data_offs[k] = ifd_offs[k] + ifd_pk;
    }

    let mut w = BufWriter::new(File::create(path).with_context(|| format!("Cannot create: {path}"))?);
    w.write_all(b"II")?; w.write_all(&43u16.to_le_bytes())?;
    w.write_all(&8u16.to_le_bytes())?; w.write_all(&0u16.to_le_bytes())?;
    w.write_all(&ifd_offs[0].to_le_bytes())?;

    let xv: u64 = (meta.xres.0 as u64) | ((meta.xres.1 as u64) << 32);
    let yv: u64 = (meta.yres.0 as u64) | ((meta.yres.1 as u64) << 32);

    for (k, page) in pages.iter().enumerate() {
        let is_first = k == 0;
        let n_tags   = if is_first { N_P0 } else { N_PK };
        let next_ifd = if k + 1 < n_pages { ifd_offs[k + 1] } else { 0 };
        let desc_off: u64 = ifd_offs[0] + ifd_p0;

        let mut entries: Vec<(u16, u16, u64, u64)> = vec![
            (254, 4,  1, 0),
            (256, 4,  1, width as u64),
            (257, 4,  1, height as u64),
            (258, 3,  1, bits_smp as u64),
            (259, 3,  1, 1),
            (262, 3,  1, 1),
            (273, 16, 1, data_offs[k]),
            (277, 3,  1, 1),
            (278, 4,  1, height as u64),
            (279, 16, 1, bpp),
            (282, 5,  1, xv),
            (283, 5,  1, yv),
            (284, 3,  1, 1),
            (296, 3,  1, meta.res_unit as u64),
            (339, 3,  1, sample_fmt as u64),
        ];
        if is_first { entries.push((270, 2, desc_stored, desc_off)); }
        entries.sort_unstable_by_key(|e| e.0);

        w.write_all(&n_tags.to_le_bytes())?;
        for (tag, typ, cnt, val) in &entries {
            w.write_all(&tag.to_le_bytes())?; w.write_all(&typ.to_le_bytes())?;
            w.write_all(&cnt.to_le_bytes())?; w.write_all(&val.to_le_bytes())?;
        }
        w.write_all(&next_ifd.to_le_bytes())?;
        if is_first { w.write_all(desc_bytes)?; w.write_all(&[0u8])?; }
        if save_u16 {
            for &x in page { w.write_all(&(x.clamp(0.0, 65535.0).round() as u16).to_le_bytes())?; }
        } else {
            for &x in page { w.write_all(&x.to_le_bytes())?; }
        }
    }
    w.flush()?;
    Ok(())
}

// ─── Low-level decode helpers ────────────────────────────────────────────────────

fn value_to_u64(v: Value) -> Option<u64> {
    match v {
        Value::Byte(n)        => Some(n as u64),
        Value::Short(n)       => Some(n as u64),
        Value::Unsigned(n)    => Some(n as u64),
        Value::UnsignedBig(n) => Some(n),
        Value::Ifd(n)         => Some(n as u64),
        Value::IfdBig(n)      => Some(n),
        Value::List(vs)       => vs.into_iter().find_map(value_to_u64),
        _                     => None,
    }
}

fn decode_result_to_f32(img: DecodingResult, u32_is_float: bool) -> Vec<f32> {
    match img {
        DecodingResult::F32(v) => v,
        DecodingResult::F64(v) => v.into_iter().map(|x| x as f32).collect(),
        DecodingResult::U8(v)  => v.into_iter().map(|x| x as f32).collect(),
        DecodingResult::U16(v) => v.into_iter().map(|x| x as f32).collect(),
        DecodingResult::U32(v) => {
            if u32_is_float { v.into_iter().map(f32::from_bits).collect() }
            else            { v.into_iter().map(|x| x as f32).collect() }
        }
        DecodingResult::U64(v) => v.into_iter().map(|x| x as f32).collect(),
        DecodingResult::I8(v)  => v.into_iter().map(|x| x as f32).collect(),
        DecodingResult::I16(v) => v.into_iter().map(|x| x as f32).collect(),
        DecodingResult::I32(v) => v.into_iter().map(|x| x as f32).collect(),
        DecodingResult::I64(v) => v.into_iter().map(|x| x as f32).collect(),
    }
}

fn raw_bytes_to_f32(buf: &[u8], bps: u16, is_float: bool, le: bool) -> Vec<f32> {
    match bps {
        8  => buf.iter().map(|&b| b as f32).collect(),
        16 => buf.chunks_exact(2).map(|c| {
            let v = if le { u16::from_le_bytes([c[0], c[1]]) } else { u16::from_be_bytes([c[0], c[1]]) };
            v as f32
        }).collect(),
        32 => buf.chunks_exact(4).map(|c| {
            let bits = if le { u32::from_le_bytes([c[0], c[1], c[2], c[3]]) }
                       else  { u32::from_be_bytes([c[0], c[1], c[2], c[3]]) };
            if is_float { f32::from_bits(bits) } else { bits as f32 }
        }).collect(),
        _  => buf.iter().map(|&b| b as f32).collect(),
    }
}
