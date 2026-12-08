"""
Create a SYNTHETIC dataset with exactly the format expected in ../dataset/samples.csv.

It is meant only for testing that every script runs end-to-end before the real
field-survey data are placed in the dataset folder. The numbers it produces have
no scientific meaning.

    python make_synthetic_dataset.py                          # -> ../dataset_synthetic/
    python make_synthetic_dataset.py --n 6000 --patches       # with image patches for DenseNet201+Meta
    python make_synthetic_dataset.py --out ../dataset         # write into the real dataset folder (careful!)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

import config as C

# NDVI profile of each class at T1..T8 (15 Oct ... 20 Apr)
PROFILES = {
    "wheat":     [0.18, 0.25, 0.45, 0.70, 0.82, 0.75, 0.50, 0.30],
    "rice":      [0.62, 0.40, 0.22, 0.20, 0.22, 0.24, 0.25, 0.24],
    "maize":     [0.55, 0.45, 0.30, 0.28, 0.40, 0.58, 0.62, 0.55],
    "sugarcane": [0.70, 0.66, 0.60, 0.52, 0.50, 0.55, 0.60, 0.64],
    "cotton":    [0.48, 0.36, 0.26, 0.22, 0.21, 0.23, 0.25, 0.27],
    "fallow":    [0.30, 0.27, 0.24, 0.22, 0.22, 0.24, 0.26, 0.26],
}
SHARES = np.array([22.04, 18.6, 14.2, 15.9, 17.44, 11.82])


def reflectance(ndvi, cls, rng):
    """Very simple vegetation/soil mixing model -> six OLI bands."""
    v = np.clip(ndvi, 0.05, 0.95)
    soil = {"fallow": 0.04, "cotton": 0.02}.get(cls, 0.0)
    nir = 0.17 + 0.30 * v
    red = np.clip(nir * (1 - v) / (1 + v), 0.02, 0.4)
    green = 0.05 + 0.03 * v + 0.5 * red * 0.4 + soil * 0.5
    blue = 0.03 + 0.6 * red * 0.3 + soil * 0.6
    swir1 = 0.30 - 0.12 * v + soil + (0.03 if cls == "cotton" else 0)
    swir2 = 0.25 - 0.14 * v + 1.2 * soil + (0.02 if cls == "cotton" else 0)
    b = np.stack([blue, green, red, nir, swir1, swir2], -1)
    return np.clip(b + rng.normal(0, 0.006, b.shape), 0.001, 0.8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=3000, help="number of GPS sample points")
    ap.add_argument("--out", default=str(C.PROJECT_ROOT / "dataset_synthetic"))
    ap.add_argument("--patches", action="store_true", help="also write 32x32 PNG patches")
    ap.add_argument("--rasters", action="store_true", help="also write two 60 x 60 map subsets (rasters/*.npz)")
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)

    # ten tehsils on a 5 x 2 grid (UTM zone 43N metres, roughly Central Punjab)
    x0, y0, w, h = 380000.0, 3450000.0, 24000.0, 30000.0
    tehsils = [(f"Tehsil_{i * 2 + j + 1:02d}", x0 + i * w, y0 + j * h) for i in range(5) for j in range(2)]
    shares = SHARES / SHARES.sum()
    rows, fid = [], 0
    while len(rows) < a.n:
        fid += 1
        name, tx, ty = tehsils[rng.integers(len(tehsils))]
        cls = rng.choice(C.CLASSES, p=shares)
        cx, cy = tx + rng.uniform(100, w - 100), ty + rng.uniform(100, h - 100)
        shift = rng.integers(-1, 2)                    # sowing date shift (field level)
        amp = rng.normal(1.0, 0.08)
        prof = np.roll(np.array(PROFILES[cls]), shift) * amp
        if rng.random() < 0.06:                         # phenologically atypical field
            prof = prof * rng.uniform(0.6, 0.85)
        regional = 0.02 * (cx - x0) / (5 * w)           # spatial trend (makes blocks differ)
        for _ in range(rng.integers(2, 7)):
            px, py = cx + rng.normal(0, 40), cy + rng.normal(0, 40)
            nd = prof + regional + rng.normal(0, 0.035, C.T_STEPS)
            refl = reflectance(nd, cls, rng)
            qa = (rng.random(C.T_STEPS) < 0.02).astype(int)
            refl[qa == 1, 0] += 0.05                    # residual haze brightens Blue
            r = {"sample_id": f"S{len(rows):06d}", "label": cls, "easting": px, "northing": py,
                 "field_id": f"F{fid:05d}", "tehsil": name,
                 "dist_to_boundary_m": abs(rng.normal(60, 40))}
            for t in range(C.T_STEPS):
                for k, b in enumerate(C.BANDS):
                    r[f"T{t + 1}_{b}"] = round(float(refl[t, k]), 5)
                    r[f"L8_T{t + 1}_{b}"] = round(float(refl[t, k] + rng.normal(0, 0.01)), 5)
                r[f"T{t + 1}_qa"] = int(qa[t])
            r["met_temp_mean_c"] = round(18 + 0.0001 * (py - y0) + rng.normal(0, 0.5), 2)
            r["met_rain_total_mm"] = round(120 + 0.0004 * (px - x0) + rng.normal(0, 5), 1)
            rows.append(r)
            if len(rows) >= a.n:
                break
    df = pd.DataFrame(rows)
    df.to_csv(out / "samples.csv", index=False)
    print(f"wrote {len(df)} points, {df['field_id'].nunique()} fields, {df['tehsil'].nunique()} tehsils "
          f"-> {out / 'samples.csv'}")

    if a.patches:
        from PIL import Image
        pdir = out / "patches"; pdir.mkdir(exist_ok=True)
        for _, r in df.iterrows():
            t = 4  # February composite, false colour NIR-Red-Green
            rgb = np.array([r[f"T{t}_nir"], r[f"T{t}_red"], r[f"T{t}_green"]])
            img = np.clip(rgb[None, None, :] * 2.5 + rng.normal(0, 0.03, (32, 32, 3)), 0, 1)
            Image.fromarray((img * 255).astype(np.uint8)).save(pdir / f"{r['sample_id']}.png")
        print(f"wrote {len(df)} patches -> {pdir}")
    if a.rasters:
        write_rasters(out, rng)


def write_rasters(out: Path, rng, size: int = 60):
    rdir = out / "rasters"; rdir.mkdir(exist_ok=True)
    shares = SHARES / SHARES.sum()
    for name, fold in [("subset_A", 1), ("subset_B", 4)]:
        refl = np.zeros((C.T_STEPS, len(C.BANDS), size, size), np.float32)
        labels = np.zeros((size, size), np.int16)
        i = 0
        while i < size:
            h = int(rng.integers(6, 14)); j = 0
            while j < size:
                w = int(rng.integers(6, 14))
                cls = rng.choice(C.CLASSES, p=shares)
                prof = np.roll(np.array(PROFILES[cls]), rng.integers(-1, 2)) * rng.normal(1, 0.08)
                for a in range(i, min(i + h, size)):
                    for b in range(j, min(j + w, size)):
                        refl[:, :, a, b] = reflectance(prof + rng.normal(0, 0.035, C.T_STEPS), cls, rng)
                # labels only for field interiors (as from survey sketches)
                labels[i + 1:min(i + h, size) - 1, j + 1:min(j + w, size) - 1] = C.CLASSES.index(cls) + 1
                j += w
            i += h
        np.savez_compressed(rdir / f"{name}.npz", refl=refl, labels=labels, fold=fold)
    print(f"wrote 2 map subsets -> {rdir}")


if __name__ == "__main__":
    main()
