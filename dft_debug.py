#!/usr/bin/env python3
"""Debug script: trace the DFT sub-pixel computation step-by-step."""
import numpy as np
from numpy.fft import fft2, fftfreq

H, W = 32, 32
upsample = 20
half = upsample * 3 // 2  # = 30
npts = 2 * half + 1       # = 61

np.random.seed(42)
ref = np.random.randn(H, W) * 1000 + 5000

dx, dy = 0.3, 0.0

# Fourier shift
K = np.outer(fftfreq(H), np.ones(W))
L = np.outer(np.ones(H), fftfreq(W))
phase = np.exp(-1j * 2 * np.pi * (K * dy + L * dx))
F_ref = fft2(ref)
F_cur = F_ref * phase

f_cross_raw = F_ref * np.conj(F_cur)
mags = np.abs(f_cross_raw)
f_cross = np.where(mags > 0, f_cross_raw / mags, 0.0 + 0j)

# Verify f_cross structure
print("=== f_cross verification ===")
for l in [0, 1, 2, 8]:
    expected = np.exp(1j * 2 * np.pi * l * dx / W)
    actual = f_cross[0, l]
    print(f"  f_cross[0,{l}]: actual={actual:.6f}  expected={expected:.6f}")

# Step 1: compute tmp at n=24 (cp=-0.3) and n=33 (cp=+0.15)
def compute_tmp_n(n_val, f_cross, rows, cols):
    cp = (n_val - half) / upsample  # sc=0
    t = np.zeros(rows, dtype=complex)
    for k in range(rows):
        for l_idx in range(cols):
            ph = 2 * np.pi * l_idx * cp / cols
            t[k] += f_cross[k, l_idx] * np.exp(1j * ph)
    return t

print("\n=== Step 1: tmp values ===")
for n_val, label in [(24, "n=24 (cp=-0.3)"), (30, "n=30 (cp=0)"), (33, "n=33 (cp=+0.15)")]:
    cp = (n_val - half) / upsample
    tmp_n = compute_tmp_n(n_val, f_cross, H, W)
    print(f"  {label}: tmp[0,n]={tmp_n[0]:.4f}, |tmp[0,n]|={abs(tmp_n[0]):.4f}")
    print(f"          all same? {np.allclose(tmp_n, tmp_n[0])}")

# Vectorized step 1 (faster)
print("\n=== Vectorized step 1 ===")
n_arr = np.arange(npts)
cp_arr = (n_arr - half) / upsample                      # (npts,)
l_arr = np.arange(W).reshape(1, W)                     # (1, W)
cp_grid = cp_arr.reshape(npts, 1)                       # (npts, 1)
exps = np.exp(1j * 2 * np.pi * l_arr * cp_grid / W)   # (npts, W)

# tmp_vec[k, n] = sum over l of f_cross[k, l] * exps[n, l]
tmp_vec = f_cross @ exps.T    # (H, W) @ (W, npts) = (H, npts)
print(f"  |tmp[:,n=24]|: {abs(tmp_vec[0,24]):.4f}  (expect {W:.0f})")
print(f"  |tmp[:,n=33]|: {abs(tmp_vec[0,33]):.4f}")
print(f"  |tmp[:,n=30]|: {abs(tmp_vec[0,30]):.4f}")

# Step 2: cup[m,n] = sum over k of tmp[k,n] * exp(+2pi*i*k*rp/H)
k_arr = np.arange(H).reshape(H, 1)                     # (H, 1)
rp_arr = (n_arr - half) / upsample                      # (npts,)   (reuse n_arr for m index)
row_exps = np.exp(1j * 2 * np.pi * k_arr * rp_arr.reshape(1, npts) / H)  # (H, npts)

# cup[m,n] = (row_exps.T @ tmp_vec)... actually:
# cup[m,n] = sum_k tmp_vec[k,n] * row_exps[k,m]
cup = row_exps.T @ tmp_vec   # (npts, npts): cup[m,n]
cup_mag2 = np.abs(cup) ** 2

pm_v, pn_v = np.unravel_index(np.argmax(cup_mag2), cup_mag2.shape)
dc_v = (pn_v - half) / upsample
dr_v = (pm_v - half) / upsample

print(f"\n=== Vectorized DFT result ===")
print(f"  Peak at (pm={pm_v}, pn={pn_v})  half={half}")
print(f"  dr={dr_v:+.4f} dc={dc_v:+.4f}")
print(f"  Expected: dr=0.0 dc=-0.3")
print(f"  cup[m=30,n=24]={cup_mag2[30,24]:.6e}  (expect max)")
print(f"  cup[m=30,n=33]={cup_mag2[30,33]:.6e}")
print(f"  cup[m=30,n=30]={cup_mag2[30,30]:.6e}")
print(f"  cup[m=30,n_peak={pn_v}]={cup_mag2[30,pn_v]:.6e}")
