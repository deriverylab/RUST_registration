#!/usr/bin/env python3
"""
Verify the DFT sub-pixel algorithm works for pure Fourier shifts.
Also creates output/stack_fourier.tif for end-to-end testing with the Rust binary.
"""
import numpy as np
import tifffile
import csv
from numpy.fft import fft2, ifft2, fftfreq


def apply_fourier_shift(img, dx, dy):
    """Pure Fourier shift — exact for periodic images, no boundary artefacts."""
    H, W = img.shape
    K = np.outer(fftfreq(H), np.ones(W))
    L = np.outer(np.ones(H), fftfreq(W))
    phase = np.exp(-1j * 2 * np.pi * (K * dy + L * dx))
    F = fft2(img.astype(np.float64))
    shifted = np.real(ifft2(F * phase))
    if np.issubdtype(img.dtype, np.integer):
        info = np.iinfo(img.dtype)
        shifted = np.clip(shifted, info.min, info.max)
    return shifted.astype(img.dtype)


def dft_subpixel_py(f_cross_2d, rows, cols, sr, sc, upsample):
    """Python replica of the Rust dft_subpixel function (positive exponent)."""
    half = upsample * 3 // 2
    npts = 2 * half + 1
    pi2 = 2 * np.pi

    # Step 1: column DFT
    tmp = np.zeros((rows, npts), dtype=complex)
    for n in range(npts):
        cp = sc + (n - half) / upsample
        for k in range(rows):
            for l_idx in range(cols):
                ph = pi2 * l_idx * cp / cols
                tmp[k, n] += f_cross_2d[k, l_idx] * complex(np.cos(ph), np.sin(ph))

    # Step 2: row DFT, find peak
    peak_val = -np.inf
    pm, pn = half, half
    for m in range(npts):
        rp = sr + (m - half) / upsample
        for n in range(npts):
            val = 0.0 + 0.0j
            for k in range(rows):
                ph = pi2 * k * rp / rows
                val += tmp[k, n] * complex(np.cos(ph), np.sin(ph))
            mag2 = abs(val) ** 2
            if mag2 > peak_val:
                peak_val = mag2
                pm, pn = m, n

    dr = (pm - half) / upsample
    dc = (pn - half) / upsample
    return dr, dc


# ── 1. Python simulation on a small synthetic image ─────────────────────────────

print("=== Python simulation (small 32×32 image) ===")
H, W = 32, 32
upsample = 20
np.random.seed(42)
ref_small = np.random.randn(H, W) * 1000 + 5000  # simulate positive pixel values

for dx_true, dy_true in [(0.3, 0.0), (0.0, 0.2), (0.3, 0.2), (0.1, 0.1)]:
    # Fourier-shift the image
    K = np.outer(fftfreq(H), np.ones(W))
    L = np.outer(np.ones(H), fftfreq(W))
    phase = np.exp(-1j * 2 * np.pi * (K * dy_true + L * dx_true))
    F_ref = fft2(ref_small)
    F_cur = F_ref * phase

    # Normalize cross-spectrum (Guizar 2008)
    f_cross_raw = F_ref * np.conj(F_cur)
    mags = np.abs(f_cross_raw)
    f_cross = np.where(mags > 0, f_cross_raw / mags, 0.0 + 0j)

    # Verify phases at [0,1] and [1,0]
    phase_01 = np.angle(f_cross[0, 1]) / (2 * np.pi)
    phase_10 = np.angle(f_cross[1, 0]) / (2 * np.pi)

    dr, dc = dft_subpixel_py(f_cross, H, W, 0, 0, upsample)
    ok = abs(dc + dx_true) < 1/upsample and abs(dr + dy_true) < 1/upsample
    print(f"  shift=({dx_true:+.1f},{dy_true:+.1f})  "
          f"f[0,1]_phase={phase_01:+.5f} (expect {dx_true/W:+.5f})  "
          f"dft -> dc={dc:+.4f} dr={dr:+.4f}  "
          f"{'OK' if ok else 'FAIL'}")

# ── 2. Now test on a real image (first frame of stack2.tif) ─────────────────────

import os
stack2_path = os.path.join("output", "stack2.tif")
if os.path.exists(stack2_path):
    print("\n=== Real image test (stack2[0]) ===")
    stack2 = tifffile.imread(stack2_path)
    ref = stack2[0]
    H, W = ref.shape
    print(f"Image size: {H}×{W} dtype={ref.dtype}")

    for dx_true, dy_true in [(0.1, 0.1), (0.4, 0.4), (0.0, 0.3)]:
        cur = apply_fourier_shift(ref, dx_true, dy_true)

        # Mean subtract (matches Rust code)
        ref_ms = ref.astype(np.float64) - ref.mean()
        cur_ms = cur.astype(np.float64) - cur.mean()

        F_ref = fft2(ref_ms)
        F_cur = fft2(cur_ms)

        f_cross_raw = F_ref * np.conj(F_cur)
        mags = np.abs(f_cross_raw)
        f_cross = np.where(mags > 0, f_cross_raw / mags, 0.0 + 0j)

        # Check f_cross[0,1] — should be exactly exp(+2πi*dx_true/W)
        expected_im = np.sin(2 * np.pi * dx_true / W)
        actual_im = f_cross[0, 1].imag
        print(f"  shift=({dx_true:+.1f},{dy_true:+.1f})  "
              f"f[0,1].im={actual_im:.6f} (expect {expected_im:.6f})  "
              f"ratio={actual_im/expected_im:.4f}")

    # ── 3. Create Fourier-shifted test stack for Rust binary ──────────────────────
    print("\n=== Creating Fourier-shifted TIFF stack ===")
    ref = stack2[0]
    shifts = np.arange(0.0, 1.01, 0.1)
    frames = [apply_fourier_shift(ref, s, s) for s in shifts]
    stack_f = np.stack(frames, axis=0)

    out_tif = os.path.join("output", "stack_fourier.tif")
    tifffile.imwrite(out_tif, stack_f, imagej=True, metadata={"axes": "TYX"})
    print(f"  Saved {out_tif} ({len(frames)} frames)")

    out_csv = os.path.join("output", "stack_fourier_shifts.csv")
    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "dx_applied", "dy_applied"])
        for i, s in enumerate(shifts):
            writer.writerow([i+1, f"{s:.6f}", f"{s:.6f}"])
    print(f"  Saved {out_csv}")
else:
    print(f"stack2.tif not found at {stack2_path}")
