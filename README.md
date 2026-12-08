# TSGAN: Temporal-Spectral Graph Attention Network for crop-type classification

Each method runs from a single file, and that one run trains it, tests it and writes all of its tables and figures.

## 1. Folder layout

```
TSGAN_project/
├── code/                       <- all code (run every command from this folder)
│   ├── config.py               paths, classes, dates, hyper-parameters, protocol settings
│   ├── data_utils.py           loading, vegetation indices, de-duplication, fields, blocks, splits
│   ├── train_utils.py          training loop, class weights, oversampling, augmentation, AMP
│   ├── metrics_utils.py        OA, kappa, P/R/F1, AUPRC, McNemar, consistency checks, figures
│   ├── experiment_utils.py     common runner: spatial CV x seeds + random split x seeds
│   ├── tsgan.py                PROPOSED MODEL (architecture + all TSGAN experiments, one file)
│   ├── rf.py                   Random Forest baseline
│   ├── svm.py                  SVM (RBF) baseline
│   ├── densenet_meta.py        DenseNet201 + Meta-learner baseline (Ramzan et al., 2023)
│   ├── asen.py                 ASEN baseline (Ramzan et al., 2025)
│   ├── vanilla_transformer.py  Vanilla Transformer baseline
│   ├── gat_only.py             GAT-only baseline
│   ├── compare_all.py          cross-method tables and figures (needs the runs above)
│   ├── spatial_split_map.py    Figure 2 (samples, spatial blocks, buffer)
│   ├── classification_maps.py  Figure 8 (wall-to-wall maps of selected subsets)
│   ├── make_synthetic_dataset.py  synthetic data in the expected format (for testing only)
│   ├── run_all.py              runs everything in order
│   └── requirements.txt
├── dataset/                    <- PUT THE DATA HERE (see section 3)
│   ├── samples.csv             required
│   ├── patches/                optional: <sample_id>.png image patches (DenseNet201 + Meta)
│   └── rasters/                optional: map subsets for Figure 8
└── results/                    <- created automatically, one sub-folder per script
```

Every path comes from `code/config.py` (`DATASET_DIR = <project>/dataset`, `RESULTS_DIR = <project>/results`). To use other folders, pass `--data-dir PATH` and `--results-dir PATH` to any script, or set the environment variables `TSGAN_DATA_DIR` and `TSGAN_RESULTS_DIR`.

## 2. Installation

```bash
cd TSGAN_project/code
pip install -r requirements.txt
# For GPU training, install the CUDA build of PyTorch first: https://pytorch.org/get-started/locally/
```

## 3. Dataset format: `dataset/samples.csv`

There is one row per field-survey GPS point. Column names are case-sensitive.

| column | required | description |
|---|---|---|
| `label` | yes | crop class: `wheat`, `rice`, `maize`, `sugarcane`, `cotton`, `fallow` (or `fallow land`), or the codes 1–6 in that order |
| `easting`, `northing` | yes* | projected coordinates in metres (e.g. UTM zone 43N) |
| `lon`, `lat` | yes* | geographic coordinates in degrees (used only if easting/northing are absent) |
| `T1_blue` … `T8_swir2` | yes | surface reflectance of the 8 composites (T1 = 15 Oct 2022 … T8 = 20 Apr 2023) and the 6 OLI/OLI-2 bands `blue, green, red, nir, swir1, swir2`; 48 columns, e.g. `T3_nir`. Either reflectance (0–1) or Collection-2 Level-2 integers (scaled automatically) |
| `sample_id` | recommended | unique id (also the file name of the image patch) |
| `field_id` | recommended | field identifier from the survey sketches; all points of a field go to the same partition. If absent, every point is treated as its own field (a warning is printed) |
| `tehsil` | recommended | administrative tehsil; the five spatial blocks are contiguous groups of tehsils |
| `block` | optional | your own block number (5 distinct values); overrides the tehsil grouping |
| `season` | optional | `Rabi` or `Kharif` for the seasonal analysis (default: wheat and fallow = Rabi, the other classes = Kharif) |
| `L8_T1_blue` … `L8_T8_swir2` | optional | Landsat-8-only composites; needed for the ablation "w/o L8–L9 fusion" (skipped if absent) |
| `T1_qa` … `T8_qa` | optional | 1 if the observation is flagged by cloud/haze QA, else 0 (error analysis) |
| `dist_to_boundary_m` | optional | distance of the point to the field boundary in metres (error analysis) |
| `met_*` | optional | meteorological variables, e.g. `met_temp_mean_c`, `met_rain_total_mm` (DenseNet201 + Meta) |

\* Give one of the two coordinate pairs.

The four vegetation indices (NDVI, SAVI with L = 0.5, GNDVI, CI-green; Eqs. 1–4) are computed by the code, so do not add them as columns.

**`dataset/patches/` (optional).** Add one PNG per sample, named `<sample_id>.png`, for the DenseNet201 branch. For consistency with the maps, use a false-colour NIR–Red–Green patch of composite T4 (reflectance × 2.5, clipped to 0–1) around the sample. If the folder is missing or incomplete, the DenseNet201 branch is trained on a "time-series image" built from the sample's 8 × 10 feature matrix, and a warning is printed.

**`dataset/rasters/` (optional, Figure 8).** Add one file per map subset: `<name>.npz` with `refl` (8, 6, H, W), optional `labels` (H, W; 0 = no label, 1–6 = class) and `fold` (the spatial block containing the subset). GeoTIFFs work too, with 48 bands ordered `T1_blue … T8_swir2`, an optional `<name>_labels.tif`, and `fold3` (for example) in the file name. Reading GeoTIFFs requires `rasterio`.

## 4. Running

Run every command from `code/`.

```bash
python tsgan.py                 # proposed model: all experiments, 5 seeds
python rf.py
python svm.py
python densenet_meta.py
python asen.py
python vanilla_transformer.py
python gat_only.py
python compare_all.py           # cross-method tables/figures (after the seven runs)
python spatial_split_map.py     # Figure 2
python classification_maps.py   # Figure 8 (needs dataset/rasters and the saved fold models)

python run_all.py               # all of the above, in order
```

Common options for every script:

| option | meaning |
|---|---|
| `--quick` | smoke test: 1 seed, 3 epochs (checks that the code runs; results are meaningless) |
| `--seeds 0 1 2` | other seeds (default 0 1 2 3 4) |
| `--epochs N` | other maximum number of epochs (default 200; early stopping still applies) |
| `--protocols spatial` | only the spatially blocked CV (default: `spatial random`) |
| `--data-dir`, `--results-dir` | other folders |

`tsgan.py` also accepts `--experiments` with any of `main complexity ablation imbalance temporal sensitivity` (default: all). The ablation, imbalance and temporal experiments reuse the saved main predictions for the full model.

**Test the whole pipeline before using the real data:**

```bash
python make_synthetic_dataset.py --n 3000 --patches --rasters      # -> ../dataset_synthetic/
python run_all.py --quick --data-dir ../dataset_synthetic --results-dir ../results_synthetic
```

## 5. Evaluation protocol (as in the paper)

1. **Pixel-level de-duplication.** Points in the same 30 m Landsat pixel are merged into one sample, which keeps the majority label (numeric columns are averaged).
2. **Field-level grouping.** All samples of a field are always in the same partition.
3. **Primary protocol: five-fold spatially blocked cross-validation.** The area is split into five blocks (contiguous tehsil groups). In fold *k*:
   - block *k* is the test set;
   - training samples within `BUFFER_M = 5000 m` (5 km, as in Fig. 2) of any test sample are removed (as are fields shared with the test block);
   - 15 % of the remaining fields, stratified by class, form the validation set used for early stopping and stacking;
   - the rest is the training set.

   Each sample is therefore predicted exactly once per seed, by a model that never saw its block or field. This is repeated for 5 seeds.
4. **Testing.** All reported metrics are computed from the out-of-fold test predictions:
   - per seed: OA, Cohen's kappa and per-class P/R/F1, all from the confusion matrix of all out-of-fold predictions;
   - macro P/R/F1 are the unweighted means of the six per-class values;
   - each value is reported as mean ± s.d. over seeds;
   - the identities *macro-F1 = mean per-class F1*, *OA = class-frequency-weighted recall* and *diagonal of the row-normalised confusion matrix = recall* are checked automatically (`consistency_report.txt`).
5. **Secondary protocol: stratified random point-level split, 60/20/20 (train/validation/test) × 5 seeds.** It is only used to measure how much random splitting inflates accuracy.
6. **Standardisation.** Each feature is standardised with statistics of the training partition of each fold only.

## 6. Outputs and where they go in the paper

Every algorithm folder `results/<method>/` contains:

| file(s) | content |
|---|---|
| `oof_spatial.npz` | out-of-fold probabilities (seeds × samples × classes), labels, folds, seasons |
| `metrics_spatial.json`, `table_overall_spatial.*` | OA, kappa, macro P/R/F1 (mean ± s.d.), training and inference time |
| `table_perclass_spatial.*` | per-class precision, recall, F1 and AUPRC |
| `fig_confusion_matrix_spatial.png`, `fig_pr_curves_spatial.png` | confusion matrix and PR curves |
| `random_split.npz`, `metrics_random.json` | secondary-protocol results |
| `consistency_report.txt` | the automatic consistency checks |
| `complexity.json`, `log.txt`, `models/` | parameter count and FLOPs, the run log, and the fold models of the first seed (used for the maps) |

Tables are written as `.csv` and `.tex`. Figures are PNG at 600 dpi.

| paper element (LaTeX label) | file |
|---|---|
| Fig. `fig:samples` | `results/data/fig_spatial_split_map.png` |
| Fig. `fig:graphtopology` | `results/tsgan/fig_graph_topology.png` (+ `mean_adjacency.csv`) |
| Fig. `fig:temporalattn` | `results/tsgan/fig_temporal_attention.png` (+ `table_temporal_attention.csv`) |
| Table `tab:complexity` | `results/tsgan/table_complexity.*` |
| Table `tab:hyperparam` | `results/tsgan/table_hyperparameter_sensitivity.*` (+ figure) |
| Table `tab:protocol` | `results/comparison/table_protocol.*` |
| Table `tab:significance` | `results/comparison/table_significance.*` |
| Table `tab:imbalance` | `results/tsgan/table_imbalance.*` |
| Table `tab:main_results` | `results/comparison/table_main_results.*` |
| Table `tab:perclass` | `results/comparison/table_perclass.*` |
| Table `tab:ablation` | `results/tsgan/table_ablation.*` |
| Fig. `fig:abis`, Table `tab:classabis` | `results/tsgan/fig_abis_band_importance.png`, `table_abis_per_class.*` |
| Fig. `fig:confmat` | `results/tsgan/fig_confusion_matrix_spatial.png` |
| Fig. `fig:maps` | `results/maps/fig_classification_maps.png` |
| Fig. `fig:prcurve`, Table `tab:auprc` | `results/comparison/fig_pr_curves_tsgan_vs_asen.png`, `table_auprc.*` |
| Table `tab:compute` | `results/comparison/table_compute.*` |
| Table `tab:erroranalysis` | `results/tsgan/table_error_analysis.*` |
| Table `tab:seasonal` | `results/comparison/table_seasonal.*` |
| Fig. `fig:temporalscaling`, Table `tab:temporalscaling` | `results/tsgan/fig_temporal_scaling.png`, `table_temporal_scaling.*` |
| Table `tab:dataset` (counts after de-duplication) | `results/data/table_class_distribution.*` |

## 7. Implementation notes

- **TSGAN** (`tsgan.py`) follows the Methods section:
  - at every date, the 10 features (6 bands + 4 indices) are the nodes of a graph whose adjacency is learned from node embeddings (Eq. 5);
  - a two-layer, four-head GAT ([64, 128]) encodes the graph, with the learned adjacency entering the attention as the prior log A_ij;
  - ABIS (Eqs. 8–10) re-weights the node representations;
  - these are flattened and projected to d = 256, then sinusoidal positional encodings of the actual dates and a [CLS] token are added;
  - a three-layer, eight-head transformer with pre-norm residual blocks and a GELU feed-forward network (d_ff = 512, dropout 0.1) encodes the sequence, and a two-layer MLP head with GELU produces the output;
  - the loss is CE + 0.01·‖s‖₁;
  - training uses AdamW (lr 1e-3, weight decay 5e-4), batch 512, cosine annealing with warm restarts, at most 200 epochs, early stopping (patience 15) on validation macro-F1, AMP on GPU, the augmentation and imbalance handling of the paper, and Xavier initialisation.
- **GAT implementation.** The GAT is written in plain PyTorch because the graph has only 10 fully connected nodes. PyTorch Geometric is not needed.
- **Best single date** ("w/o multi-temporal" and the 1-observation configuration). The date is selected by mean validation macro-F1 over the five folds with the first seed, then evaluated with all seeds.
- **Error categories** use the optional `T{t}_qa` and `dist_to_boundary_m` columns. Without them, data-driven proxies are used, as documented in `tsgan.error_categories`.
- **Graph topology.** A is a global learned matrix, the same for all samples, so Fig. `fig:graphtopology` averages it over all fold models and seeds.
- **Measured values.** Parameter counts, FLOPs and times are measured by the scripts and depend on the hardware.
- **Runtime.** The full TSGAN run, all experiments with 5 seeds, trains several hundred models. Use `--experiments` to run parts separately, for example on several GPUs.
