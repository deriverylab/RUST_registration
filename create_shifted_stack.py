#!/usr/bin/env python3
"""
create_shifted_stack.py -- generate a synthetic time-series TIFF from a single 2D image.

Default mode (stack):
  Frame 0 = original (reference, zero shift).
  Frame k = original shifted by k * step pixels.
  Produces one multi-frame TIFF with axes=TYX and a companion CSV.

Split mode (--split):
  Produces N individual 2-frame TIFFs, one per shift value.
  Frame 1 = original (reference).
  Frame 2 = shifted image.
  Files are named S0001.tif, S0002.tif, ... and a single shifts.csv is saved
  alongside them listing the applied shift for each file.
  Intended for use with beads_registration which consumes 2-channel inputs.

A companion CSV is saved with the ground-truth applied shifts
(useful for validation or as input to benchmark_registration.py).

Requirements: numpy, scipy, tifffile

Usage examples
--------------
  python create_shifted_stack.py beads.tif
  python create_shifted_stack.py beads.tif --mode diagonal --max-shift 5 --step 0.2
  python create_shifted_stack.py beads.tif --output /path/to/output/stack.tif
  python create_shifted_stack.py beads.tif --split
  python create_shifted_stack.py beads.tif --split --mode diagonal --max-shift 5 --step 0.2 --output /path/to/outdir
"""

import argparse
import csv
import os
import sys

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
    ap.add_argument("--max-shift", type=float, default=10.0,
                    help="Maximum shift in pixels (default: 10.0)")
    ap.add_argument("--step", type=float, default=0.1,
                    help="Shift increment in pixels (default: 0.1)")
    ap.add_argument("--mode", choices=["x", "diagonal"], default="x",
                    help="Shift axis: 'x' for 1-D along X, 'diagonal' for equal X and Y "
                         "(default: x)")
    ap.add_argument("--output", default=None,
                    help="Stack mode: output TIFF path (default: <stem>_shifted_<mode>.tif). "
                         "Split mode: output directory (default: <stem>_split_<mode>/ next "
                         "to the input image)")
    ap.add_argument("--interp-order", type=int, default=3,
                    help="Spline interpolation order for shifting (default: 3)")
    ap.add_argument("--split", action="store_true",
                    help="Split mode: write one 2-frame TIFF per shift value "
                         "(frame1=reference, frame2=shifted) instead of a single stack. "
                         "Files are named S0001.tif, S0002.tif, ... for use with "
                         "beads_registration (--nchan 2).")
    args = ap.parse_args()

    # -- Load image ----------------------------------------------------------------
    img = tifffile.imread(args.image)
    if img.ndim != 2:
        sys.exit(f"Expected a 2D image, got shape {img.shape}. "
                 "Extract a single frame before running this script.")
    print(f"Image  : {os.path.basename(args.image)}  shape={img.shape}  dtype={img.dtype}")

    # -- Shift list ----------------------------------------------------------------
    shifts = np.arange(0.0, args.max_shift + args.step / 2, args.step)
    n = len(shifts)
    print(f"Frames : {n}  ({shifts[0]:.3f} ... {shifts[-1]:.3f} px, step={args.step} px)")
    print(f"Mode   : {args.mode}  interp order={args.interp_order}")

    stem = os.path.splitext(os.path.basename(args.image))[0]
    img_dir = os.path.dirname(os.path.abspath(args.image))

    if args.split:
        _run_split(img, shifts, args, stem, img_dir)
    else:
        _run_stack(img, shifts, args, stem, img_dir)


def _run_stack(img, shifts, args, stem, img_dir):
    """Write a single (T, H, W) TIFF with all frames."""
    frames = []
    for s in shifts:
        dx = s
        dy = s if args.mode == "diagonal" else 0.0
        frames.append(apply_shift(img, dx, dy, order=args.interp_order))
    stack = np.stack(frames, axis=0)   # (T, H, W)

    if args.output is None:
        out_tif = os.path.join(img_dir, f"{stem}_shifted_{args.mode}.tif")
    else:
        out_tif = args.output
        parent = os.path.dirname(os.path.abspath(out_tif))
        if parent:
            os.makedirs(parent, exist_ok=True)

    out_csv = os.path.splitext(out_tif)[0] + "_shifts.csv"

    # axes='TYX' is required: without it tifffile defaults the first dim to C,
    # so registration tools see nC=N nT=1 and skip the file.
    tifffile.imwrite(out_tif, stack, imagej=True, metadata={"axes": "TYX"})
    print(f"Stack  : {out_tif}  {stack.shape}  dtype={stack.dtype}")

    with open(out_csv, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["frame", "dx_applied", "dy_applied"])
        for i, s in enumerate(shifts):
            dx = s
            dy = s if args.mode == "diagonal" else 0.0
            writer.writerow([i + 1, f"{dx:.6f}", f"{dy:.6f}"])
    print(f"Shifts : {out_csv}")


def _run_split(img, shifts, args, stem, img_dir):
    """Write one 2-frame TIFF per shift value: S0001.tif, S0002.tif, ..."""
    if args.output is None:
        out_dir = os.path.join(img_dir, f"{stem}_split_{args.mode}")
    else:
        out_dir = args.output
    os.makedirs(out_dir, exist_ok=True)

    n = len(shifts)
    ndigits = len(str(n))
    fmt = "S{:0" + str(ndigits) + "d}"

    csv_path = os.path.join(out_dir, "shifts.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["file", "dx_applied", "dy_applied"])

        for i, s in enumerate(shifts):
            dx = s
            dy = s if args.mode == "diagonal" else 0.0
            shifted = apply_shift(img, dx, dy, order=args.interp_order)
            pair = np.stack([img, shifted], axis=0)   # (2, H, W)

            name = fmt.format(i + 1)
            tif_path = os.path.join(out_dir, f"{name}.tif")
            tifffile.imwrite(tif_path, pair, imagej=True)
            writer.writerow([f"{name}.tif", f"{dx:.6f}", f"{dy:.6f}"])

    print(f"Split  : {n} files in {out_dir}")
    print(f"         naming: {fmt.format(1)}.tif ... {fmt.format(n)}.tif")
    print(f"Shifts : {csv_path}")


if __name__ == "__main__":
    main()