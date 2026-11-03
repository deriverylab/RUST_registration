# Registration — User Manual

**Version 1.01 — Copyright 2026 Emmanuel Derivery (DeriveryLab)**

Translation-only drift correction for Fiji hyperstacks via Fourier cross-correlation.  
Port of `GPU_trans_f_hs2.m`.

---

## Table of contents

1. [Building](#building)
2. [Quick start](#quick-start)
3. [Input format](#input-format)
4. [All options](#all-options)
5. [Registration modes](#registration-modes)
6. [Sub-pixel methods](#sub-pixel-methods)
7. [Crop ROI](#crop-roi)
8. [GPU acceleration](#gpu-acceleration)
9. [Output files](#output-files)
10. [Split-stack input and output](#split-stack-input-and-output)
11. [Algorithm](#algorithm)
12. [Common workflows](#common-workflows)
13. [Examples](#examples)

---

## Building

### CPU-only (no CUDA required)

```bash
cargo build --release --target x86_64-unknown-linux-musl   # Linux — fully static binary
cargo build --release --target x86_64-pc-windows-msvc      # Windows
```

### With GPU support (requires CUDA toolkit)

```bash
cargo build --release --features gpu   # Linux — uses glibc + dynamic CUDA libs (default target)
cargo build --release --features gpu --target x86_64-pc-windows-msvc   # Windows
```

> **Note:** Do not use `--target x86_64-unknown-linux-musl` for GPU builds.
> musl produces a fully static binary, but CUDA libraries (`libcufft.so`, `libcuda.so`) are
> glibc-based shared libraries and cannot be linked into a musl binary.

The binary is written to `target/release/registration` (Linux) or `target\release\registration.exe` (Windows).

---

## Quick start

```bash
registration --dir /data/experiment1
```

Finds every `.tif` / `.tiff` file in the directory, registers each one against its first timepoint, and writes corrected hyperstacks and per-frame offset CSVs to the same folder.

---

## Input format

The tool accepts **Fiji-compatible TIFF hyperstacks** in **xyczt** page order (channels fastest, time slowest):

```
page index = t × nZ × nC + z × nC + c
```

The number of channels, Z-planes, and timepoints is read from the `ImageDescription` tag in the TIFF header (fields `channels=`, `slices=`, `frames=`).  If the tag is absent or incomplete the tool assumes `nC = 1`, `nZ = 1`, and infers `nT` from the total page count.

Both standard Fiji large-file TIFFs (single IFD) and BigTIFF (one IFD per page) are supported on input.

---

## All options

| Option | Default | Description |
|--------|---------|-------------|
| `--dir PATH` | *(required)* | Folder containing input TIFF files |
| `--outputdir PATH` | same as `--dir` | Where to write output files (created if absent) |
| `--channel N` | `1` | Reference channel used to compute shifts (1-based) |
| `--iter N` | `0` | Registration mode — see [Registration modes](#registration-modes) |
| `--crop` | off | Restrict shift computation to a centred ROI — see [Crop ROI](#crop-roi) |
| `--boxsize N` | `512` | Side length (pixels) of the centred ROI used with `--crop` |
| `--subpixel MODE` | `parabolic` | Sub-pixel method: `parabolic` or `dft` — see [Sub-pixel methods](#sub-pixel-methods) |
| `--upsample N` | `20` | Upsampling factor for `--subpixel dft` (accuracy = 1/N pixels) |
| `--integer-shifts` | off | Round shifts to the nearest integer before applying |
| `--gpu` | off | Use GPU (cuFFT) for cross-correlation — see [GPU acceleration](#gpu-acceleration) |
| `--gpu-id N` | `0` | CUDA device index |
| `--u16` | off | Save output as 16-bit unsigned integer (default: 32-bit float) |
| `--fiji-mode` | `true` | Fiji large-file TIFF output. Pass `--fiji-mode=false` for BigTIFF |
| `--threads N` | `1` | Process multiple files in parallel |
| `--process-split-stacks` | off | Process split stacks (`{base}_C{c}_T{t}.tif`) instead of merged hyperstacks — see [Split-stack input and output](#split-stack-input-and-output) |
| `--offsets-only` | off | Measure drift and write the offsets CSV, but skip writing corrected TIFFs |

---

## Registration modes

### `--iter 0` *(default) — all frames vs T=1*

Every timepoint is registered against the first timepoint (T=1).  
Shifts are independent per frame; no error accumulation.  
Best when drift is slow and the reference frame is reliable.

### `--iter 1` — each frame vs previous (cumulative)*

Each timepoint is registered against the immediately preceding one.  
The per-frame incremental shifts are then prefix-summed to obtain the absolute correction applied to each frame.  
Better when drift is large and no single reference frame covers the full range of motion.

---

## Sub-pixel methods

### `--subpixel parabolic` *(default)*

After locating the integer-pixel peak of the cross-correlation surface, fits a 3-point parabola independently along each axis to estimate the sub-pixel offset.  
Fast (negligible overhead), accurate to roughly ±0.05 px for well-sampled peaks.

### `--subpixel dft`

Evaluates the cross-correlation at a fine grid of positions near the integer peak using the matrix-DFT formula applied to the **unpadded** H×W cross-spectrum.  
The grid has spacing 1/N pixels (controlled by `--upsample N`; default 20 → 0.05 px grid) and spans ±3/2 pixels around the integer peak.

More accurate than parabolic for noisy or undersampled peaks, at the cost of additional computation proportional to `H × W × (3N)²`. Validated on real microscopy data — recommended when accuracy matters.

---

## Crop ROI

`--crop` restricts the cross-correlation to a centred square region of `--boxsize` pixels.  
The full frame is still warped and written — only the shift computation uses the cropped region.

Use this when:
- The field of view contains large static objects (cell boundaries, wells) that would bias the correlation.
- The informative region is smaller than the full frame and a tighter ROI improves signal-to-noise.

If `--boxsize` exceeds the frame width or height it is silently clamped to the smaller dimension.

---

## GPU acceleration

When compiled with `--features gpu` (see [Building](#building)), pass `--gpu` to use cuFFT for the forward and inverse 2-D FFTs in the cross-correlation.  The multiply step (cross-spectrum) is handled by a small NVRTC kernel compiled at runtime.

If `--gpu` is passed but the tool was **not** compiled with GPU support, a warning is printed and the CPU path is used instead.

The GPU context (cuFFT plans + NVRTC kernel) is created once per file.  For multi-threaded runs (`--threads N > 1`) each thread creates its own context.

GPU is most beneficial for large frames (≥ 1024×1024) with many timepoints.  For typical confocal data (512×512, a few hundred frames) the CPU path is usually fast enough.

---

## Output files

For each input file `{stem}.tif` the tool writes two output files to `--outputdir`:

| File | Description |
|------|-------------|
| `{stem}_registered.tif` | Drift-corrected hyperstack in the same format as the input |
| `{stem}_offsets.csv` | Per-frame shifts applied (columns: `frame`, `dx`, `dy`) |

### Pixel type

| Flag | Type | Notes |
|------|------|-------|
| *(none)* | 32-bit float | Exact sub-pixel values after bilinear interpolation |
| `--u16` | 16-bit unsigned int | Clamped to [0, 65535] and rounded; halves file size |

### TIFF format

| Flag | Format | Notes |
|------|--------|-------|
| `--fiji-mode=true` *(default)* | Fiji large-file TIFF | Single IFD, contiguous pages. Per-channel display ranges written (tags 50838/50839) |
| `--fiji-mode=false` | BigTIFF | One IFD per page. No display-range tags. Required for files > 4 GB |

Per-channel display ranges are computed from the middle Z-plane at T=1 of the **corrected** output and are applied automatically when the file is opened in Fiji.

### Offsets CSV

```
frame,dx,dy
1,0.000000,0.000000
2,-1.230000,0.450000
3,-2.100000,1.120000
...
```

`frame` is 1-based.  
`dx` is the horizontal shift (positive = rightward displacement of the sample between T=1 and this frame).  
`dy` is the vertical shift (positive = downward displacement).  
Frame 1 is always `(0, 0)`.

---

## Split-stack input and output

When `--process-split-stacks` is set, the tool reads files in the split naming convention produced by `metamorph_extract --split` (or any tool following the same convention):

```
{base}_C1_T1.tif
{base}_C2_T1.tif
…
{base}_C{nC}_T{nT}.tif
```

Each file contains `nZ` pages (one Z-stack for a single channel and timepoint). All files sharing the same `{base}` are treated as one acquisition and registered together.

### What the tool does in split-stack mode

1. Scans `--dir` for files matching the `*_C{c}_T{t}.tif` pattern.
2. Groups them by `{base}` (everything before `_C{c}_T{t}`).
3. For each group: assembles a combined xyczt array in memory, runs the full registration pipeline, then writes one corrected file per `(c, t)` to `--outputdir`.

### Output naming

Output files follow exactly the same naming convention as the input, written to `--outputdir`:

```
{base}_C1_T1.tif
{base}_C2_T1.tif
…
{base}_C{nC}_T{nT}.tif
{base}_offsets.csv
```

This means the corrected files can be passed directly to `fiji_format --mode reform --noCX` without renaming:

```bash
# Step 1: register split stacks
registration --dir /data/split --outputdir /data/registered --process-split-stacks \
    --channel 1 --iter 1

# Step 2: reassemble into a combined hyperstack
fiji_format --dir /data/registered --mode reform \
    --file_basename {base} --nC {nC} --nZ {nZ} --nT {nT} --noCX
```

### Parallelism

`--threads N` processes multiple groups in parallel (one group = one position).

---

## Algorithm

1. **Load** the hyperstack; parse `nC`, `nZ`, `nT` from the ImageDescription tag.
2. **Extract** the reference channel at every timepoint (1-based index given by `--channel`).
3. **Z-project** each extracted frame with a max-intensity projection when `nZ > 1` to produce a 2-D registration target.
4. **Crop** the projected frames to the centred ROI if `--crop` is set.
5. **Mean-subtract** each frame (removes DC bias that would otherwise dominate the correlation).
6. **For each frame t = 1 … nT−1:**
   - Compute the padded cross-correlation:  
     `C = |IFFT2( FFT2(Ref, 2H−1, 2W−1) × conj(FFT2(X, 2H−1, 2W−1)) )|²`  
     Zero-padding to 2H−1 × 2W−1 gives a linear (wrap-free) cross-correlation.
   - Locate the peak at integer pixel (ip_r, ip_c).
   - Convert to signed shift using FFT wrap-around convention (zero lag is at index 0):  
     `sr = ip_r if ip_r ≤ (2H−2)/2 else ip_r − (2H−1)`, and similarly for `sc`.
   - Refine with the chosen sub-pixel method (parabolic or upsampled DFT).
   - Store offset `(dx, dy) = (sc + Δc, sr + Δr)`.
   - For `--iter 1`: update the reference to the current frame.
7. **Cumulate** offsets for `--iter 1` (prefix sum).
8. **Apply** each offset to every `(channel, Z)` page at that timepoint via bilinear interpolation:  
   `output[y, x] = input[y − dy, x − dx]`  
   Out-of-bounds samples are filled with zero (black border).  
   T=1 is always left unchanged.
9. **Write** the corrected hyperstack and offsets CSV.

---

## Common workflows

### Workflow 1 — Standard registration (all defaults)

```bash
registration --dir /data/exp1
```

---

### Workflow 2 — Iterative mode, reference channel 2

```bash
registration --dir /data/exp1 --iter 1 --channel 2
```

---

### Workflow 3 — Crop to a central 256×256 ROI, DFT sub-pixel at ×50

```bash
registration --dir /data/exp1 --crop --boxsize 256 --subpixel dft --upsample 50
```

---

### Workflow 4 — GPU-accelerated, write to a separate output folder

```bash
registration --dir /data/exp1 --outputdir /data/exp1/registered --gpu
```

*(Requires a build with `--features gpu`.)*

---

### Workflow 5 — Save as 16-bit, process 4 files in parallel

```bash
registration --dir /data/exp1 --u16 --threads 4
```

---

### Workflow 6 — Large file (> 4 GB), BigTIFF output

```bash
registration --dir /data/exp1 --fiji-mode=false
```

---

### Workflow 7 — Integer pixel shifts only (no interpolation artefacts)

```bash
registration --dir /data/exp1 --integer-shifts
```

---

### Workflow 8 — Measure drift only (no output TIFFs)

```bash
registration --dir /data/exp1 --offsets-only
```

Writes only `{stem}_offsets.csv` for each file.  Useful for quantifying drift before committing to a full registration run, or when only the CSV is needed downstream.

---

### Workflow 9 — Register split stacks from metamorph_extract, then reassemble

```bash
# Step 1: extract as split per-channel files
metamorph_extract --dir /data/exp1 --split --outputdir /data/exp1/split --threads 8

# Step 2: register split stacks (channel 1 as reference, iterative mode)
registration --dir /data/exp1/split --outputdir /data/exp1/registered \
    --process-split-stacks --channel 1 --iter 1 --threads 8

# Step 3: reassemble registered channels into a combined hyperstack
fiji_format --dir /data/exp1/registered --mode reform \
    --file_basename {stem}_p1 --nC 4 --nZ 30 --nT 100 --noCX
```

---

## Examples

```bash
# Basic — all defaults
registration --dir /data/exp1

# Iterative mode, second channel as reference
registration --dir /data/exp1 --iter 1 --channel 2

# Crop + high-accuracy sub-pixel
registration --dir /data/exp1 --crop --boxsize 256 --subpixel dft --upsample 50

# GPU, output to separate folder, 16-bit
registration --dir /data/exp1 --gpu --outputdir /data/exp1/registered --u16

# BigTIFF output, no sub-pixel (integer shifts only)
registration --dir /data/exp1 --fiji-mode=false --integer-shifts

# 4 files in parallel, iterative mode
registration --dir /data/exp1 --iter 1 --threads 4

# Register split stacks (from metamorph_extract --split), channel 2 as reference
registration --dir /data/exp1/split --outputdir /data/exp1/registered \
    --process-split-stacks --channel 2 --iter 1 --threads 8

# Measure drift only — write CSVs, skip output TIFFs
registration --dir /data/exp1 --offsets-only
```

---

*registration — © 2026 Emmanuel Derivery, Derivery Lab, MRC Laboratory of Molecular Biology*
