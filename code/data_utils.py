"""
Data loading, feature construction, de-duplication and the two evaluation
protocols described in the paper (Methods -> Data Splitting, Spatial
Independence, and Preprocessing).

Expected input: <project_root>/dataset/samples.csv  (see README.md, "Dataset format")

Primary protocol  : five-fold spatially blocked cross-validation
                    (pixel de-duplication -> field grouping -> tehsil blocks + buffer)
Secondary protocol: stratified random point-level split 60 / 20 / 20
"""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

import config as C


# ==========================================================================
# 1. Loading and feature construction
# ==========================================================================
def _band_col(t: int, band: str, prefix: str = "") -> str:
    return f"{prefix}T{t}_{band}"


def check_dataset():
    if not C.SAMPLES_CSV.exists():
        raise SystemExit(
            f"\n[ERROR] Dataset not found: {C.SAMPLES_CSV}\n"
            f"Place 'samples.csv' in the folder '{C.DATASET_DIR}' "
            f"(see README.md, section 'Dataset format').\n"
            f"For a test run, create a synthetic dataset first:\n"
            f"    python make_synthetic_dataset.py\n")


def load_raw() -> pd.DataFrame:
    """Read samples.csv and normalise the column conventions."""
    check_dataset()
    df = pd.read_csv(C.SAMPLES_CSV)
    df.columns = [c.strip() for c in df.columns]
    df = df.copy()

    # ---- labels: names or codes 1..6 ----
    if "label" not in df.columns:
        raise SystemExit("[ERROR] samples.csv needs a 'label' column.")
    lab = df["label"]
    if pd.api.types.is_numeric_dtype(lab):
        df["y"] = lab.astype(int) - 1
    else:
        mapping = {c: i for i, c in enumerate(C.CLASSES)}
        mapping.update({"fallow land": 5, "fallow_land": 5, "fallowland": 5})
        df["y"] = lab.astype(str).str.strip().str.lower().map(mapping)
        if df["y"].isna().any():
            bad = sorted(df.loc[df["y"].isna(), "label"].astype(str).unique())[:10]
            raise SystemExit(f"[ERROR] Unknown class names in 'label': {bad}")
        df["y"] = df["y"].astype(int)

    # ---- identifiers ----
    if "sample_id" not in df.columns:
        df["sample_id"] = np.arange(len(df))
    df["sample_id"] = df["sample_id"].astype(str)

    # ---- coordinates (projected metres preferred) ----
    if {"easting", "northing"}.issubset(df.columns):          # projected metres (e.g. UTM 43N)
        df["x_m"], df["y_m"] = df["easting"].astype(float), df["northing"].astype(float)
    elif {"lon", "lat"}.issubset(df.columns):                 # geographic degrees
        lat0 = np.deg2rad(df["lat"].mean())
        df["x_m"] = np.deg2rad(df["lon"]) * 6371000.0 * np.cos(lat0)
        df["y_m"] = np.deg2rad(df["lat"]) * 6371000.0
    else:
        raise SystemExit("[ERROR] samples.csv needs coordinates: 'easting','northing' "
                         "(metres) or 'lon','lat' (degrees).")

    # ---- reflectance columns ----
    missing = [_band_col(t, b) for t in range(1, C.T_STEPS + 1) for b in C.BANDS
               if _band_col(t, b) not in df.columns]
    if missing:
        raise SystemExit(f"[ERROR] Missing reflectance columns, e.g. {missing[:6]} "
                         f"(expected T1_blue ... T8_swir2).")
    refl_cols = [_band_col(t, b) for t in range(1, C.T_STEPS + 1) for b in C.BANDS]
    if df[refl_cols].max().max() > 2.0:          # Collection-2 Level-2 scaled integers
        warnings.warn("Reflectance > 2 detected: applying Collection-2 scale "
                      "(DN * 0.0000275 - 0.2).")
        df[refl_cols] = df[refl_cols] * 0.0000275 - 0.2
        l8 = [c for c in df.columns if c.startswith("L8_T")]
        if l8:
            df[l8] = df[l8] * 0.0000275 - 0.2
    return df


def compute_indices(refl: np.ndarray) -> np.ndarray:
    """refl: (..., 6) with bands blue, green, red, nir, swir1, swir2.
    Returns (..., 4): NDVI, SAVI, GNDVI, CI_green  (Eqs. 1-4)."""
    eps = 1e-6
    g, r, n = refl[..., 1], refl[..., 2], refl[..., 3]
    ndvi = (n - r) / (n + r + eps)
    savi = (1 + C.SAVI_L) * (n - r) / (n + r + C.SAVI_L + eps)
    gndvi = (n - g) / (n + g + eps)
    cig = n / np.clip(g, 1e-3, None) - 1.0
    cig = np.clip(cig, -1.0, 30.0)
    return np.stack([ndvi, savi, gndvi, cig], axis=-1)


def build_tensor(df: pd.DataFrame, prefix: str = "") -> np.ndarray:
    """Return X with shape (N, T=8, F=10): six bands + four indices per date."""
    refl = np.stack([np.stack([df[_band_col(t, b, prefix)].to_numpy(float) for b in C.BANDS], -1)
                     for t in range(1, C.T_STEPS + 1)], axis=1)          # (N, T, 6)
    refl = np.nan_to_num(refl, nan=0.0)
    idx = compute_indices(refl)
    return np.concatenate([refl, idx], axis=-1).astype(np.float32)


# ==========================================================================
# 2. Pixel-level de-duplication
# ==========================================================================
def deduplicate(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Merge all points that fall into the same 30 m Landsat pixel.
    The merged sample keeps the majority label; numeric columns are averaged."""
    col = np.floor(df["x_m"] / C.PIXEL_SIZE_M).astype(np.int64)
    row = np.floor(df["y_m"] / C.PIXEL_SIZE_M).astype(np.int64)
    df = df.copy()
    df["_pix"] = col.astype(str) + "_" + row.astype(str)
    n_before = len(df)
    if df["_pix"].is_unique:
        out = df.drop(columns="_pix").reset_index(drop=True)
        return out, {"points_before": n_before, "samples_after": n_before, "points_merged": 0}

    majority = (df.groupby("_pix")["y"].agg(lambda s: s.value_counts().idxmax()))
    keep_first = {"y", "block", "label", "sample_id", "field_id", "tehsil", "season"}
    num_cols = [c for c in df.select_dtypes(include=[np.number]).columns if c not in keep_first]
    first_cols = [c for c in df.columns if c not in num_cols + ["_pix", "y"]]
    agg = df.groupby("_pix")[num_cols].mean()
    first = df.groupby("_pix")[first_cols].first()
    out = pd.concat([agg, first], axis=1)
    out["y"] = majority
    out = out.reset_index(drop=True)
    stats = {"points_before": n_before, "samples_after": len(out),
             "points_merged": n_before - len(out)}
    return out, stats


# ==========================================================================
# 3. Field ids, spatial blocks, seasons
# ==========================================================================
def ensure_fields(df: pd.DataFrame) -> pd.DataFrame:
    if "field_id" not in df.columns:
        warnings.warn("No 'field_id' column: each sample is treated as its own field. "
                      "Provide field identifiers to enforce field-level grouping.")
        df["field_id"] = "f" + df["sample_id"].astype(str)
    df["field_id"] = df["field_id"].astype(str)
    return df


def _kmeans_xy(xy: np.ndarray, k: int, seed: int = 0, n_iter: int = 100) -> np.ndarray:
    rng = np.random.default_rng(seed)
    cent = xy[rng.choice(len(xy), k, replace=False)]
    for _ in range(n_iter):
        d = ((xy[:, None, :] - cent[None]) ** 2).sum(-1)
        lab = d.argmin(1)
        new = np.array([xy[lab == j].mean(0) if np.any(lab == j) else cent[j] for j in range(k)])
        if np.allclose(new, cent):
            break
        cent = new
    return lab


def assign_blocks(df: pd.DataFrame) -> pd.DataFrame:
    """Assign every sample to one of the five spatial blocks (1..5).
    Priority: an existing 'block' column > groups of tehsils > k-means on coordinates."""
    if "block" in df.columns:
        vals = sorted(df["block"].unique())
        if len(vals) != C.N_FOLDS:
            raise SystemExit(f"[ERROR] 'block' must have {C.N_FOLDS} distinct values, found {vals}.")
        df["block"] = df["block"].map({v: i + 1 for i, v in enumerate(vals)}).astype(int)
        return df
    if "tehsil" in df.columns:
        # contiguous groups: sort tehsils along their main spatial axis, then cut
        # into five groups with roughly equal numbers of samples
        g = df.groupby("tehsil").agg(x=("x_m", "mean"), y=("y_m", "mean"), n=("y", "size"))
        xy = g[["x", "y"]].to_numpy()
        xy = xy - xy.mean(0)
        _, _, vt = np.linalg.svd(xy, full_matrices=False)
        g["proj"] = xy @ vt[0]
        g = g.sort_values("proj")
        cum = g["n"].cumsum() / g["n"].sum()
        g["block"] = np.minimum((cum * C.N_FOLDS - 1e-9).astype(int) + 1, C.N_FOLDS)
        if g["block"].nunique() < C.N_FOLDS:          # too few tehsils -> fall back
            warnings.warn("Fewer than five tehsil groups possible: using k-means blocks.")
        else:
            df["block"] = df["tehsil"].map(g["block"]).astype(int)
            return df
    warnings.warn("No 'block' or 'tehsil' column: spatial blocks are built by k-means "
                  "clustering of field centroids.")
    fc = df.groupby("field_id")[["x_m", "y_m"]].mean()
    lab = _kmeans_xy(fc.to_numpy(), C.N_FOLDS)
    df["block"] = df["field_id"].map(pd.Series(lab + 1, index=fc.index)).astype(int)
    return df


def assign_season(df: pd.DataFrame) -> pd.DataFrame:
    if "season" in df.columns:
        df["season"] = df["season"].astype(str).str.strip().str.capitalize()
    else:
        rabi = {C.CLASSES.index(c) for c in C.RABI_CLASSES}
        df["season"] = np.where(df["y"].isin(rabi), "Rabi", "Kharif")
    return df


# ==========================================================================
# 4. Dataset object used by every algorithm
# ==========================================================================
@dataclass
class Dataset:
    df: pd.DataFrame
    X: np.ndarray                 # (N, T, F)
    y: np.ndarray                 # (N,)
    stats: dict = field(default_factory=dict)
    X_l8: np.ndarray | None = None   # Landsat-8-only features (ablation), if provided

    @property
    def n(self):
        return len(self.y)


def load_dataset(verbose: bool = True) -> Dataset:
    raw = load_raw()
    df, stats = deduplicate(raw)
    df = ensure_fields(df)
    df = assign_blocks(df)
    df = assign_season(df)
    X = build_tensor(df)
    X_l8 = None
    if all(_band_col(t, b, "L8_") in df.columns for t in range(1, C.T_STEPS + 1) for b in C.BANDS):
        X_l8 = build_tensor(df, prefix="L8_")
    y = df["y"].to_numpy(int)
    stats["class_counts_after_dedup"] = {C.CLASSES[k]: int((y == k).sum()) for k in range(C.N_CLASSES)}
    stats["n_fields"] = int(df["field_id"].nunique())
    stats["samples_per_block"] = {int(b): int((df["block"] == b).sum()) for b in sorted(df["block"].unique())}
    if verbose:
        print(f"[data] {stats['points_before']} points -> {stats['samples_after']} samples "
              f"after pixel de-duplication ({stats['points_merged']} merged); "
              f"{stats['n_fields']} fields; samples per block: {stats['samples_per_block']}")
    return Dataset(df=df, X=X, y=y, stats=stats, X_l8=X_l8)


# ==========================================================================
# 5. Splits
# ==========================================================================
@dataclass
class Split:
    name: str
    train: np.ndarray
    val: np.ndarray
    test: np.ndarray
    fold: int | None = None
    n_buffer_removed: int = 0


def _fields_split(df_idx: np.ndarray, fields: np.ndarray, y: np.ndarray,
                  frac: float, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Split indices by whole fields; stratify by the majority class of each field."""
    f_unique = np.unique(fields[df_idx])
    f_major = pd.Series(y[df_idx]).groupby(fields[df_idx]).agg(lambda s: s.value_counts().idxmax())
    val_fields = []
    for k in range(C.N_CLASSES):
        fk = f_major.index[f_major.values == k].to_numpy()
        rng.shuffle(fk)
        n_val = max(1, int(round(frac * len(fk)))) if len(fk) > 1 else 0
        val_fields.extend(fk[:n_val])
    is_val = np.isin(fields[df_idx], np.array(val_fields))
    return df_idx[~is_val], df_idx[is_val]


def spatial_folds(ds: Dataset, seed: int = 0) -> list[Split]:
    """Five-fold spatially blocked CV: block k = test; validation = whole fields from
    the other blocks; training samples within BUFFER_M of the test block are removed."""
    df = ds.df
    blocks = df["block"].to_numpy()
    fields = df["field_id"].to_numpy()
    xy = df[["x_m", "y_m"]].to_numpy()
    rng = np.random.default_rng(seed)
    splits = []
    for k in range(1, C.N_FOLDS + 1):
        test = np.where(blocks == k)[0]
        rest = np.where(blocks != k)[0]
        # buffer: distance from each candidate training sample to the nearest test sample
        removed = np.zeros(len(rest), bool)
        if C.BUFFER_M > 0 and len(test):
            t_xy = xy[test]
            for s in range(0, len(rest), 2000):
                chunk = xy[rest[s:s + 2000]]
                d2 = ((chunk[:, None, :] - t_xy[None, :, :]) ** 2).sum(-1).min(1)
                removed[s:s + 2000] = d2 < C.BUFFER_M ** 2
        rest = rest[~removed]
        # fields can never be shared between partitions
        rest = rest[~np.isin(fields[rest], np.unique(fields[test]))]
        train, val = _fields_split(rest, fields, ds.y, C.VAL_FRACTION, rng)
        splits.append(Split(f"spatial_fold{k}", train, val, test, fold=k,
                            n_buffer_removed=int(removed.sum())))
    return splits


def random_split(ds: Dataset, seed: int) -> Split:
    """Secondary protocol: stratified random point-level split (60/20/20)."""
    rng = np.random.default_rng(seed)
    tr, va, te = [], [], []
    for k in range(C.N_CLASSES):
        idx = np.where(ds.y == k)[0]
        rng.shuffle(idx)
        n_tr = int(round(C.RANDOM_SPLIT[0] * len(idx)))
        n_va = int(round(C.RANDOM_SPLIT[1] * len(idx)))
        tr.append(idx[:n_tr]); va.append(idx[n_tr:n_tr + n_va]); te.append(idx[n_tr + n_va:])
    return Split(f"random_seed{seed}", np.concatenate(tr), np.concatenate(va), np.concatenate(te))


# ==========================================================================
# 6. Standardisation (fitted on the training partition only)
# ==========================================================================
class Standardiser:
    def fit(self, X):
        flat = X.reshape(-1, X.shape[-1])
        self.mu = flat.mean(0)
        self.sd = flat.std(0) + 1e-6
        return self

    def transform(self, X):
        return ((X - self.mu) / self.sd).astype(np.float32)


def flat_features(X: np.ndarray) -> np.ndarray:
    """(N, T, F) -> (N, T*F) for the classical machine-learning baselines."""
    return X.reshape(len(X), -1)


def save_data_summary(ds: Dataset, out_dir):
    out_dir.mkdir(parents=True, exist_ok=True)
    s = dict(ds.stats)
    sp = spatial_folds(ds, seed=0)
    s["folds"] = [{"fold": f.fold, "train": len(f.train), "val": len(f.val), "test": len(f.test),
                   "buffer_removed": f.n_buffer_removed} for f in sp]
    s["buffer_m"] = C.BUFFER_M
    with open(out_dir / "data_summary.json", "w") as fh:
        json.dump(s, fh, indent=2)
    return s
