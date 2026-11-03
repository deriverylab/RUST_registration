#!/usr/bin/env python3
"""
benchmark_registration.py — characterise sub-pixel accuracy of the registration tool.

Creates a synthetic time-series TIFF:
  frame 0 = reference
  frame k = reference shifted by k * step pixels

Runs the registration binary, parses the offsets CSV, and plots detected vs applied
shift and the residual error.

Requirements: numpy, scipy, tifffile, matplotlib

Usage examples:
  python benchmark_registration.py myimage.tif
  python benchmark_registration.py myimage.tif --mode diagonal --subpixel dft --upsample 100
  python benchmark_registration.py myimage.tif --binary /path/to/registration --outdir results/
"""

import argparse
import csv
import os
import shutil
import subprocess
import sys
import tempfile

# Locate the registration binary: prefer <script_dir>/target/release/registration[.exe]
_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_EXE_SUFFIX = ".exe" if sys.platform == "win32" else ""
_DEFAULT_BINARY = os.path.join(_SCRIPT_DIR, "target", "release", f"registration{_EXE_SUFFIX}")
if not os.path.isfile(_DEFAULT_BINARY):
    _DEFAULT_BINARY = f"registration{_EXE_SUFFIX}"  # fall back to PATH

import matplotlib
matplotlib.use('Agg')   # Qt backend incompatible with this PyQt version; Agg writes PNGs fine
import matplotlib.pyplot as plt
import numpy as np
import tifffile
from scipy.ndimage import shift as ndshift


def apply_shift(img, dx, dy, order=3):
    """Shift img by (dx, dy) pixels using spline interpolation, preserving dtype."""
    shifted = ndshift(img.astype(np.float64), shift=[dy, dx], order=order, mode="reflect")
    if np.issubdtype(img.dtype, np.integer):
        info = np.iinfo(img.dtype)
        shifted = np.clip(shifted, info.min, info.max)
    return shifted.astype(img.dtype)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("image",
                    help="Input 2D TIFF image (single frame)")
    ap.add_argument("--binary", default=_DEFAULT_BINARY,
                    help=f"Path to registration binary (default: {_DEFAULT_BINARY})")
    ap.add_argument("--max-shift", type=float, default=10.0,
                    help="Maximum shift in pixels (default: 10.0)")
    ap.add_argument("--step", type=float, default=0.1,
                    help="Shift increment in pixels (default: 0.1)")
    ap.add_argument("--mode", choices=["x", "diagonal"], default="x",
                    help="Shift axis: 'x' for 1-D along X, 'diagonal' for equal X and Y (default: x)")
    ap.add_argument("--subpixel", default="parabolic", choices=["parabolic", "dft"],
                    help="Sub-pixel method (default: parabolic)")
    ap.add_argument("--upsample", type=int, default=100,
                    help="DFT upsampling factor — accuracy = 1/upsample px (default: 100)")
    ap.add_argument("--outdir", default=None,
                    help="Directory for the output plot (default: same directory as input image)")
    args = ap.parse_args()

    # Default outdir = same directory as input image
    if args.outdir is None:
        args.outdir = os.path.dirname(os.path.abspath(args.image))

    # ── Load image ────────────────────────────────────────────────────────────────
    img = tifffile.imread(args.image)
    if img.ndim != 2:
        sys.exit(f"Expected a 2D image, got shape {img.shape}. "
                 f"Extract a single frame before running this script.")
    print(f"Image  : {os.path.basename(args.image)}  shape={img.shape}  dtype={img.dtype}")

    # ── Build shift list ──────────────────────────────────────────────────────────
    shifts = np.arange(0.0, args.max_shift + args.step / 2, args.step)
    n = len(shifts)
    print(f"Shifts : {n} frames  ({shifts[0]:.2f} … {shifts[-1]:.2f} px, step={args.step} px)")
    print(f"Mode   : {args.mode}    sub-pixel: {args.subpixel}"
          + (f"  upsample={args.upsample}" if args.subpixel == "dft" else ""))

    # ── Build synthetic time-series TIFF ──────────────────────────────────────────
    tmpdir = tempfile.mkdtemp(prefix="reg_benchmark_")
    try:
        frames = []
        for s in shifts:
            dx = s
            dy = s if args.mode == "diagonal" else 0.0
            frames.append(apply_shift(img, dx, dy))

        stack = np.stack(frames, axis=0)          # (T, H, W)
        tiff_path = os.path.join(tmpdir, "benchmark.tif")
        # axes='TYX' is required: without it tifffile defaults the first dim to C,
        # so the registration binary sees nC=101 nT=1 and skips the file.
        tifffile.imwrite(tiff_path, stack, imagej=True, metadata={'axes': 'TYX'})
        print(f"\nStack  : {tiff_path}  {stack.shape}")

        # ── Save synthetic stack to outdir ────────────────────────────────────────
        os.makedirs(args.outdir, exist_ok=True)
        stem = os.path.splitext(os.path.basename(args.image))[0]
        tag  = f"{args.subpixel}" + (f"_up{args.upsample}" if args.subpixel == "dft" else "")
        stack_out = os.path.join(args.outdir, f"benchmark_{stem}_{args.mode}_{tag}.tif")
        tifffile.imwrite(stack_out, stack, imagej=True, metadata={'axes': 'TYX'})
        print(f"Synthetic stack saved: {stack_out}")

        # ── Run registration ──────────────────────────────────────────────────────
        cmd = [args.binary, "--dir", tmpdir, "--subpixel", args.subpixel, "--iter", "0"]
        if args.subpixel == "dft":
            cmd += ["--upsample", str(args.upsample)]
        print(f"Running: {' '.join(cmd)}")

        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode != 0:
            if r.stdout.strip(): print(r.stdout)
            if r.stderr.strip(): print(r.stderr)
            sys.exit(f"Registration failed (exit code {r.returncode})")

        # ── Parse offsets CSV ─────────────────────────────────────────────────────
        csv_path = os.path.join(tmpdir, "benchmark_offsets.csv")
        if not os.path.isfile(csv_path):
            if r.stdout.strip(): print(r.stdout)
            sys.exit(f"Offsets CSV not found: {csv_path}\n"
                     f"Files in tmpdir: {os.listdir(tmpdir)}")

        det_dx, det_dy = [], []
        with open(csv_path) as f:
            for row in csv.DictReader(f):
                det_dx.append(float(row["dx"]))
                det_dy.append(float(row["dy"]))

        det_dx = np.array(det_dx)
        det_dy = np.array(det_dy)

        if len(det_dx) != n:
            sys.exit(f"CSV has {len(det_dx)} rows but expected {n}")

        # ── Compute errors ────────────────────────────────────────────────────────
        app_dx = shifts
        app_dy = shifts if args.mode == "diagonal" else np.zeros(n)

        err_dx = det_dx - app_dx
        err_dy = det_dy - app_dy

        rmse_x = np.sqrt(np.mean(err_dx ** 2))
        mae_x  = np.mean(np.abs(err_dx))
        max_x  = np.max(np.abs(err_dx))

        print(f"\n── X results ──────────────────────────")
        print(f"  RMSE : {rmse_x:.5f} px")
        print(f"  MAE  : {mae_x:.5f} px")
        print(f"  Max  : {max_x:.5f} px")

        if args.mode == "diagonal":
            rmse_y = np.sqrt(np.mean(err_dy ** 2))
            mae_y  = np.mean(np.abs(err_dy))
            max_y  = np.max(np.abs(err_dy))
            print(f"\n── Y results ──────────────────────────")
            print(f"  RMSE : {rmse_y:.5f} px")
            print(f"  MAE  : {mae_y:.5f} px")
            print(f"  Max  : {max_y:.5f} px")

        # ── Plot ──────────────────────────────────────────────────────────────────
        fig, axes = plt.subplots(1, 2, figsize=(13, 5))
        title = (f"Registration benchmark — {args.subpixel}, mode={args.mode}"
                 + (f", upsample={args.upsample}" if args.subpixel == "dft" else ""))
        fig.suptitle(title, fontsize=12)

        # Left: detected vs applied
        ax = axes[0]
        lim = (0, args.max_shift * 1.02)
        ax.plot(lim, lim, "k--", lw=1, label="ideal (y = x)")
        ax.plot(app_dx, det_dx, "o", ms=2.5, alpha=0.7,
                label=f"X  RMSE={rmse_x:.4f} px")
        if args.mode == "diagonal":
            ax.plot(app_dy, det_dy, "s", ms=2.5, alpha=0.7,
                    label=f"Y  RMSE={rmse_y:.4f} px")
        ax.set_xlim(*lim); ax.set_ylim(*lim)
        ax.set_xlabel("Applied shift (px)")
        ax.set_ylabel("Detected shift (px)")
        ax.set_title("Detected vs applied")
        ax.legend(fontsize=8)
        ax.set_aspect("equal")

        # Right: residual error
        ax = axes[1]
        ax.axhline(0, color="k", lw=1, ls="--")
        ax.plot(app_dx, err_dx, "o", ms=2.5, alpha=0.7,
                label=f"X error  RMSE={rmse_x:.4f} px")
        if args.mode == "diagonal":
            ax.plot(app_dy, err_dy, "s", ms=2.5, alpha=0.7,
                    label=f"Y error  RMSE={rmse_y:.4f} px")
        ax.set_xlabel("Applied shift (px)")
        ax.set_ylabel("Error (detected − applied, px)")
        ax.set_title("Residual error")
        ax.legend(fontsize=8)

        plt.tight_layout()
        out  = os.path.join(args.outdir, f"benchmark_{stem}_{args.mode}_{tag}.png")
        plt.savefig(out, dpi=150, bbox_inches="tight")
        print(f"\nPlot saved: {out}")
        plt.show()

    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


if __name__ == "__main__":
    main()
