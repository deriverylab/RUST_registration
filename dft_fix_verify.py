#!/usr/bin/env python3
"""Verify the signed-frequency fix for dft_subpixel."""
import numpy as np
from numpy.fft import fft2, fftfreq

def dft_subpixel_fixed(f_cross_2d, rows, cols, sr, sc, upsample):
    """Fixed version: uses signed freq index (freq_l = l if l<W//2 else l-W)."""
    half = upsample * 3 // 2
    npts = 2 * half + 1
    pi2 = 2 * np.pi

    # freq arrays (signed, like fftfreq * N)
    freq_c = np.where(np.arange(cols) < cols // 2,
                      np.arange(cols, dtype=float),
                      np.arange(cols, dtype=float) - cols)  # signed col freqs
    freq_r = np.where(np.arange(rows) < rows // 2,
                      np.arange(rows, dtype=float),
                      np.arange(rows, dtype=float) - rows)  # signed row freqs

    n_arr = np.arange(npts)
    cp_arr = sc + (n_arr - half) / upsample                 # (npts,) col positions
    rp_arr = sr + (n_arr - half) / upsample                 # (npts,) row positions

    # Step 1: tmp[k,n] = sum_l f_cross[k,l] * exp(+2pi*i * freq_c[l] * cp[n] / cols)
    # phase_col[l,n] = 2pi * freq_c[l] * cp_arr[n] / cols
    phase_col = pi2 * np.outer(freq_c, cp_arr) / cols       # (cols, npts)
    col_exp = np.exp(1j * phase_col)                        # (cols, npts)
    tmp = f_cross_2d @ col_exp                              # (rows, npts)

    # Step 2: cup[m,n] = sum_k tmp[k,n] * exp(+2pi*i * freq_r[k] * rp[m] / rows)
    # phase_row[k,m] = 2pi * freq_r[k] * rp_arr[m] / rows
    phase_row = pi2 * np.outer(freq_r, rp_arr) / rows       # (rows, npts)
    row_exp = np.exp(1j * phase_row)                        # (rows, npts)
    cup = row_exp.T @ tmp                                   # (npts, npts)

    cup_mag2 = np.abs(cup) ** 2
    pm, pn = np.unravel_index(np.argmax(cup_mag2), cup_mag2.shape)
    dr = (pm - half) / upsample
    dc = (pn - half) / upsample
    return dr, dc


H, W = 32, 32
upsample = 20
np.random.seed(42)
ref = np.random.randn(H, W) * 1000 + 5000

print("=== Fixed DFT sub-pixel (small 32x32, Fourier-shifted) ===")
for dx_true, dy_true in [(0.3, 0.0), (0.0, 0.2), (0.3, 0.2), (0.1, 0.1), (-0.4, 0.2)]:
    K = np.outer(fftfreq(H), np.ones(W))
    L = np.outer(np.ones(H), fftfreq(W))
    phase = np.exp(-1j * 2 * np.pi * (K * dy_true + L * dx_true))
    F_ref = fft2(ref)
    F_cur = F_ref * phase
    f_cross_raw = F_ref * np.conj(F_cur)
    mags = np.abs(f_cross_raw)
    f_cross = np.where(mags > 0, f_cross_raw / mags, 0.0 + 0j)

    dr, dc = dft_subpixel_fixed(f_cross, H, W, 0, 0, upsample)
    ok_c = abs(dc + dx_true) < 1/upsample
    ok_r = abs(dr + dy_true) < 1/upsample
    print(f"  shift=({dx_true:+.1f},{dy_true:+.1f})  "
          f"dc={dc:+.4f} (expect {-dx_true:+.4f}) {'OK' if ok_c else 'FAIL'}  "
          f"dr={dr:+.4f} (expect {-dy_true:+.4f}) {'OK' if ok_r else 'FAIL'}")

# Also test with the real image (stack2[0])
import os, tifffile
stack2_path = os.path.join("output", "stack2.tif")
if os.path.exists(stack2_path):
    print("\n=== Real image (stack2[0], Fourier-shifted) ===")
    ref_real = tifffile.imread(stack2_path)[0].astype(np.float64)
    ref_ms = ref_real - ref_real.mean()
    H_r, W_r = ref_ms.shape
    upsample_r = 50

    for dx_true, dy_true in [(0.1, 0.1), (0.3, 0.3), (0.4, 0.0)]:
        K = np.outer(fftfreq(H_r), np.ones(W_r))
        L = np.outer(np.ones(H_r), fftfreq(W_r))
        phase = np.exp(-1j * 2 * np.pi * (K * dy_true + L * dx_true))
        F_ref = fft2(ref_ms)
        F_cur = F_ref * phase
        cur_ms = np.real(np.fft.ifft2(F_cur))  # for the record

        f_cross_raw = F_ref * np.conj(F_cur)
        mags = np.abs(f_cross_raw)
        f_cross = np.where(mags > 0, f_cross_raw / mags, 0.0 + 0j)

        dr, dc = dft_subpixel_fixed(f_cross, H_r, W_r, 0, 0, upsample_r)
        print(f"  shift=({dx_true:+.1f},{dy_true:+.1f})  "
              f"dc={dc:+.4f} (expect {-dx_true:+.4f})  dr={dr:+.4f} (expect {-dy_true:+.4f})")
