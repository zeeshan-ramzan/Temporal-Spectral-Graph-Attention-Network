"""
Central configuration for all experiments of the TSGAN paper.

Folder layout expected by every script (paths are resolved automatically):

    <project_root>/
        code/       <- all .py files (this folder)
        dataset/    <- place samples.csv here (and, optionally, patches/ and rasters/)
        results/    <- created automatically; every script writes its outputs here

The dataset location can be overridden with the environment variable
TSGAN_DATA_DIR, and the results location with TSGAN_RESULTS_DIR.
"""
import os
from pathlib import Path

# --------------------------------------------------------------------------
# Paths
# --------------------------------------------------------------------------
CODE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = CODE_DIR.parent
DATASET_DIR = Path(os.environ.get("TSGAN_DATA_DIR", PROJECT_ROOT / "dataset")).resolve()
RESULTS_DIR = Path(os.environ.get("TSGAN_RESULTS_DIR", PROJECT_ROOT / "results")).resolve()

SAMPLES_CSV = DATASET_DIR / "samples.csv"      # main table (one row per GPS sample point)
PATCHES_DIR = DATASET_DIR / "patches"          # optional: <sample_id>.png image patches (DenseNet201+Meta)
RASTERS_DIR = DATASET_DIR / "rasters"          # optional: GeoTIFF stacks for wall-to-wall maps

# --------------------------------------------------------------------------
# Data definition (Methods: Satellite Data Acquisition, Vegetation Indices)
# --------------------------------------------------------------------------
CLASSES = ["wheat", "rice", "maize", "sugarcane", "cotton", "fallow"]
CLASS_LABELS = ["Wheat", "Rice", "Maize", "Sugarcane", "Cotton", "Fallow land"]
N_CLASSES = len(CLASSES)

T_STEPS = 8                                         # T1 ... T8
T_DATES = ["15 Oct", "1 Nov", "1 Dec", "15 Jan", "15 Feb", "15 Mar", "1 Apr", "20 Apr"]
BANDS = ["blue", "green", "red", "nir", "swir1", "swir2"]   # OLI/OLI-2 bands 2-7
INDICES = ["ndvi", "savi", "gndvi", "cigreen"]              # Eqs. (1)-(4)
FEATURES = BANDS + INDICES                                  # F = 10
FEATURE_LABELS = ["Blue", "Green", "Red", "NIR", "SWIR-1", "SWIR-2",
                  "NDVI", "SAVI", "GNDVI", "CI$_{green}$"]
SAVI_L = 0.5                                                # soil-brightness factor in Eq. (2)

# Seasons used for the season-specific analysis when no 'season' column is given
RABI_CLASSES = ["wheat", "fallow"]
KHARIF_CLASSES = ["rice", "maize", "sugarcane", "cotton"]

# Colour of every class in every figure (Okabe-Ito, colour-blind safe)
CLASS_COLOURS = ["#E69F00", "#56B4E9", "#009E73", "#F0E442", "#CC79A7", "#8C6D46"]

# --------------------------------------------------------------------------
# Evaluation protocol (Methods: Data Splitting, Spatial Independence)
# --------------------------------------------------------------------------
PIXEL_SIZE_M = 30.0          # Landsat pixel; points in the same pixel are merged
N_FOLDS = 5                  # five spatial blocks (groups of tehsils)
BUFFER_M = 5000.0            # 5 km buffer around the test block (Fig. 2); training samples inside are removed
VAL_FRACTION = 0.15          # share of training-block FIELDS used for validation (early stopping)
RANDOM_SPLIT = (0.60, 0.20, 0.20)   # secondary stratified random split (train/val/test)
SEEDS = [0, 1, 2, 3, 4]      # five independent random seeds

# --------------------------------------------------------------------------
# Deep-learning hyper-parameters (Methods: Implementation Details)
# --------------------------------------------------------------------------
BATCH_SIZE = 512
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 5e-4
MAX_EPOCHS = 200
PATIENCE = 15                 # early stopping on validation macro-F1
COSINE_T0 = 10                # CosineAnnealingWarmRestarts
DROPOUT = 0.1

GAT_HIDDEN = [64, 128]        # concatenated output size of GAT layer 1 and 2
GAT_HEADS = 4
NODE_EMB = 32                 # initial node embedding size
ADJ_EMB = 16                  # size of the learnable node vectors w_i in Eq. (5)
ADJ_TAU = 1.0                 # temperature tau in Eq. (5)
D_MODEL = 256
N_LAYERS = 3
N_HEADS = 8
D_FF = 512
ABIS_LAMBDA = 0.01

# Augmentation (Methods: Data Augmentation Strategy)
AUG_NOISE_SIGMA = 0.01
AUG_NOISE_P = 0.3
AUG_TEMPORAL_DROP_P = 0.1
AUG_BAND_DROP_P = 0.05

# Class-imbalance handling (Methods: Class Imbalance Handling)
# sampling share pi_c proportional to p_c ** OVERSAMPLE_ALPHA -> 15-18 % of each batch
OVERSAMPLE_ALPHA = 0.25

# --------------------------------------------------------------------------
# Quick mode: a short smoke test (1 seed, few epochs, small grids).
# Activate with the command-line flag --quick or the variable TSGAN_QUICK=1.
# --------------------------------------------------------------------------
QUICK = os.environ.get("TSGAN_QUICK", "0") == "1"


def apply_quick_mode():
    """Shrink the experiment so that every script finishes in minutes."""
    global QUICK, SEEDS, MAX_EPOCHS, PATIENCE
    QUICK = True
    SEEDS = [0]
    MAX_EPOCHS = 3
    PATIENCE = 2
    os.environ["TSGAN_QUICK"] = "1"


def set_dataset_dir(path):
    """Point every script to another dataset folder (command-line flag --data-dir)."""
    global DATASET_DIR, SAMPLES_CSV, PATCHES_DIR, RASTERS_DIR
    DATASET_DIR = Path(path).resolve()
    SAMPLES_CSV = DATASET_DIR / "samples.csv"
    PATCHES_DIR = DATASET_DIR / "patches"
    RASTERS_DIR = DATASET_DIR / "rasters"


def set_results_dir(path):
    """Write outputs to another folder (command-line flag --results-dir)."""
    global RESULTS_DIR
    RESULTS_DIR = Path(path).resolve()


if QUICK:
    apply_quick_mode()
