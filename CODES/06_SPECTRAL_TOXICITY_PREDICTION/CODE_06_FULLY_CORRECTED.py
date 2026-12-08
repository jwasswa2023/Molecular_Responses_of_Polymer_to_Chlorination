
# =============================================================================
# CODE 6 - FULLY CORRECTED VERSION
# DIRECT MS/MS SPECTRAL FEATURE ENGINEERING
# =============================================================================
#
# STUDY 1: Direct spectral prediction of aquatic toxicity
# STUDY 2: Direct spectral prediction of biological activity
#
# REPRESENTATIONS:
# F1: Precursor m/z and ionization mode
# F2: Binary fragment fingerprints
# F3: Normalized fragment intensity fingerprints
# F4: Binary neutral-loss fingerprints
# F5: Compact spectral descriptors
# F6: Combined spectral representation
# F7: Normalized neutral-loss intensity fingerprints
#
# CORRECTIONS:
# 1. Explicit resolution of overlapping manifest columns.
# 2. Prevention of n_spectra_x / n_spectra_y errors.
# 3. Verified endpoint and partition readiness.
# 4. Final configuration saved before diagnostic plotting.
# 5. Noncritical plotting errors do not invalidate feature generation.
#
# NO NEW DATABASE DOWNLOADS.
# NO NEW DATASET PARTITIONS.
# NO SIRIUS FINGERPRINTS.
# NO MODEL TRAINING.
# NO AUTOMATIC BROWSER DOWNLOADS.
# =============================================================================

from google.colab import drive
from pathlib import Path as _DrivePath
if not _DrivePath("/content/drive/MyDrive").is_dir():
    drive.mount("/content/drive")
import json
import time
import hashlib
import zipfile
import traceback
import warnings
import gc

from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import scipy.sparse as sp
import matplotlib.pyplot as plt

from scipy.stats import entropy

warnings.filterwarnings(
    "ignore",
    category=FutureWarning
)

START_TIME = time.time()
RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")

# =============================================================================
# 1. CONFIGURATION
# =============================================================================

ROOT = Path(
    "/content/drive/MyDrive/Colab Notebooks/"
    "NEW PLASTIC STUDY/TOXICITY_STUDY/"
    "SPECTRAL_TOXICITY_MODEL_DEVELOPMENT"
)

INVENTORY = ROOT / "00_DATA_INVENTORY"

REPORT_DIR = (
    INVENTORY
    / "CODE_06_SPECTRAL_FEATURE_ENGINEERING"
    / RUN_ID
)

FEATURE_DIR = (
    ROOT
    / "03_SPECTRAL_FEATURES"
    / RUN_ID
)

MATRIX_DIR = FEATURE_DIR / "FEATURE_MATRICES"
METADATA_DIR = FEATURE_DIR / "METADATA"
LINKAGE_DIR = FEATURE_DIR / "ENDPOINT_LINKAGE"
MANIFEST_DIR = FEATURE_DIR / "MANIFESTS"
PREPROCESS_DIR = FEATURE_DIR / "PREPROCESSING"

AUDIT_DIR = REPORT_DIR / "AUDITS"
FIGURE_DIR = REPORT_DIR / "FIGURES"

for directory in [
    REPORT_DIR,
    FEATURE_DIR,
    MATRIX_DIR,
    METADATA_DIR,
    LINKAGE_DIR,
    MANIFEST_DIR,
    PREPROCESS_DIR,
    AUDIT_DIR,
    FIGURE_DIR
]:

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

LOG_FILE = REPORT_DIR / "CODE_06_EXECUTION_LOG.txt"

MIN_FRAGMENT_MZ = 0.0
MAX_FRAGMENT_MZ = 1500.0

MIN_LOSS_MZ = 0.0
MAX_LOSS_MZ = 1500.0

FRAGMENT_BIN_WIDTH = 1.0
LOSS_BIN_WIDTH = 1.0

MIN_RELATIVE_INTENSITY = 0.0
MIN_VALID_PEAKS = 5
MIN_NEUTRAL_LOSS = 0.01

SQRT_INTENSITY_TRANSFORMATION = True

ALLOWED_ION_MODES = [
    "positive",
    "negative"
]

N_FRAGMENT_BINS = int(
    np.ceil(
        (MAX_FRAGMENT_MZ - MIN_FRAGMENT_MZ)
        / FRAGMENT_BIN_WIDTH
    )
)

N_LOSS_BINS = int(
    np.ceil(
        (MAX_LOSS_MZ - MIN_LOSS_MZ)
        / LOSS_BIN_WIDTH
    )
)

EXPECTED_SPECTRA = 32192
EXPECTED_STRUCTURES = 2458
EXPECTED_GROUPS = 2434
EXPECTED_ENDPOINTS = 427
EXPECTED_SPLITS = 4270

EXPECTED_REGRESSION = 2
EXPECTED_PRIMARY_CLASSIFICATION = 413
EXPECTED_SECONDARY_CLASSIFICATION = 12

DOWNLOAD_REPORTS = False

# =============================================================================
# 2. GENERAL UTILITIES
# =============================================================================

def log(message=""):

    message = str(message)

    print(message, flush=True)

    with open(
        LOG_FILE,
        "a",
        encoding="utf-8"
    ) as f:

        f.write(message + "\n")


def section(title):

    log("\n" + "=" * 90)
    log(title)
    log("=" * 90)


def save_csv(data, path):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)

    data.to_csv(path, index=False)

    return path


def save_json(data, path):

    path = Path(path)

    path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    with open(
        path,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            data,
            f,
            indent=2,
            default=str
        )

    return path


def load_json(path):

    with open(
        path,
        encoding="utf-8"
    ) as f:

        return json.load(f)


def require_file(path):

    path = Path(path)

    if not path.is_file():

        raise FileNotFoundError(path)

    log(
        f"VERIFIED: {path.name} | "
        f"{path.stat().st_size / 1e6:.3f} MB"
    )

    return path


def require_columns(frame, columns, context):

    missing = set(columns) - set(frame.columns)

    if missing:

        raise RuntimeError(
            f"Missing columns in {context}: {missing}\n"
            f"Available columns: {frame.columns.tolist()}"
        )


def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            h.update(block)

    return h.hexdigest()


def normalize_ion_mode(value):

    if pd.isna(value):
        return "unknown"

    value = str(value).strip().lower()

    if value in [
        "positive", "pos", "+", "p", "1", "+1"
    ]:

        return "positive"

    if value in [
        "negative", "neg", "-", "n", "-1"
    ]:

        return "negative"

    return "unknown"


def safe_divide(a, b):

    if not np.isfinite(b) or b == 0:
        return 0.0

    return float(a / b)


def merge_preserve_right(
    left,
    right,
    keys,
    left_prefix,
    validate="one_to_one"
):

    """
    Preserve authoritative right-hand column names.

    Rename overlapping non-key columns in the left
    DataFrame before merging.

    Prevents automatic _x and _y suffixes.
    """

    overlapping = (
        set(left.columns)
        & set(right.columns)
    ) - set(keys)

    rename_map = {

        column: f"{left_prefix}{column}"

        for column in sorted(overlapping)
    }

    if rename_map:

        log(
            "Resolving overlapping manifest columns: "
            + str(rename_map)
        )

    left = left.rename(columns=rename_map)

    remaining_overlap = (
        set(left.columns)
        & set(right.columns)
    ) - set(keys)

    if remaining_overlap:

        raise RuntimeError(
            "Unresolved overlapping columns: "
            f"{remaining_overlap}"
        )

    result = left.merge(

        right,

        on=keys,

        how="left",

        validate=validate
    )

    assert not result.columns.duplicated().any()

    return result


section("CODE 6: DIRECT MS/MS SPECTRAL FEATURE ENGINEERING")

log(f"Run ID: {RUN_ID}")
log(f"Development root: {ROOT}")
log(f"Feature directory: {FEATURE_DIR}")

# =============================================================================
# 3. LOAD VERIFIED CODE 5 CONFIGURATION
# =============================================================================

section("LOADING VERIFIED CODE 5 OUTPUTS")

cfg05 = load_json(
    require_file(
        INVENTORY
        / "LATEST_CODE_05_CONFIGURATION.json"
    )
)

METADATA_FILE = require_file(
    cfg05["spectral_metadata"]
)

PEAK_FILE = require_file(
    cfg05["spectral_peak_arrays"]
)

SPECTRAL_LINKAGE_FILE = require_file(
    cfg05["spectral_linkage"]
)

TARGET_FILE = require_file(
    cfg05["all_modeling_targets"]
)

ENDPOINT_MANIFEST_FILE = require_file(
    cfg05["endpoint_manifest"]
)

BENCHMARK_MANIFEST_FILE = require_file(
    cfg05["benchmark_manifest"]
)

SPLIT_MANIFEST_FILE = require_file(
    cfg05["split_manifest"]
)

GROUP_SPLIT_FILE = require_file(
    cfg05["all_group_splits"]
)

CODE05_SUMMARY = load_json(
    require_file(
        cfg05["final_summary"]
    )
)

assert CODE05_SUMMARY[
    "dataset_integrity_verified"
]

assert CODE05_SUMMARY[
    "total_datasets_partition_ready"
] == EXPECTED_ENDPOINTS

assert CODE05_SUMMARY[
    "successful_splits"
] == EXPECTED_SPLITS

log(f"Code 5 run: {cfg05['run_id']}")

log(
    f"Code 5 benchmark endpoints: "
    f"{EXPECTED_ENDPOINTS:,}"
)

log(
    f"Code 5 successful partitions: "
    f"{EXPECTED_SPLITS:,}"
)

# =============================================================================
# 4. LOAD SPECTRAL METADATA AND MODELING TARGETS
# =============================================================================

section("LOADING SPECTRAL METADATA")

metadata = pd.read_csv(
    METADATA_FILE,
    low_memory=False
)

linkage = pd.read_csv(
    SPECTRAL_LINKAGE_FILE,
    low_memory=False
)

targets = pd.read_csv(
    TARGET_FILE,
    low_memory=False
)

endpoint_manifest = pd.read_csv(
    ENDPOINT_MANIFEST_FILE,
    low_memory=False
)

benchmark_manifest = pd.read_csv(
    BENCHMARK_MANIFEST_FILE,
    low_memory=False
)

split_manifest = pd.read_csv(
    SPLIT_MANIFEST_FILE,
    low_memory=False
)

require_columns(
    metadata,
    [
        "spectrum_id",
        "inchikey",
        "chemical_group",
        "precursor_mz",
        "ion_mode"
    ],
    "Code 5 spectral metadata"
)

require_columns(
    linkage,
    [
        "spectrum_id",
        "peak_array_index",
        "inchikey",
        "chemical_group"
    ],
    "Code 5 spectral linkage"
)

require_columns(
    targets,
    [
        "dataset_id",
        "task",
        "inchikey",
        "chemical_group",
        "chemical_cluster",
        "target"
    ],
    "Code 5 modeling targets"
)

require_columns(
    benchmark_manifest,
    [
        "dataset_id",
        "task",
        "benchmark_role"
    ],
    "Code 5 benchmark manifest"
)

metadata["spectrum_id"] = (
    metadata["spectrum_id"].astype(str)
)

linkage["spectrum_id"] = (
    linkage["spectrum_id"].astype(str)
)

assert not metadata["spectrum_id"].duplicated().any()
assert not linkage["spectrum_id"].duplicated().any()

assert not targets.duplicated([
    "dataset_id",
    "inchikey"
]).any()

assert not benchmark_manifest[
    "dataset_id"
].duplicated().any()

assert len(benchmark_manifest) == EXPECTED_ENDPOINTS
assert len(split_manifest) == EXPECTED_SPLITS

modeling_ids = set(
    linkage["spectrum_id"]
)

metadata = metadata[
    metadata["spectrum_id"].isin(modeling_ids)
].copy()

assert set(metadata["spectrum_id"]) == modeling_ids

# Verify chemical identities across metadata and linkage.

identity_check = metadata[[
    "spectrum_id",
    "inchikey",
    "chemical_group"
]].merge(

    linkage[[
        "spectrum_id",
        "inchikey",
        "chemical_group"
    ]],

    on="spectrum_id",

    suffixes=("_metadata", "_linkage"),

    validate="one_to_one"
)

assert identity_check[
    "inchikey_metadata"
].eq(
    identity_check["inchikey_linkage"]
).all()

assert identity_check[
    "chemical_group_metadata"
].eq(
    identity_check["chemical_group_linkage"]
).all()

metadata = metadata.merge(

    linkage[[
        "spectrum_id",
        "peak_array_index"
    ]].rename(
        columns={
            "peak_array_index": "verified_peak_index"
        }
    ),

    on="spectrum_id",

    how="inner",

    validate="one_to_one"
)

metadata = metadata.sort_values(
    "verified_peak_index"
).reset_index(drop=True)

metadata["ion_mode_normalized"] = (
    metadata["ion_mode"]
    .map(normalize_ion_mode)
)

metadata["precursor_mz"] = pd.to_numeric(
    metadata["precursor_mz"],
    errors="coerce"
)

assert len(metadata) == EXPECTED_SPECTRA

assert metadata[
    "inchikey"
].nunique() == EXPECTED_STRUCTURES

assert metadata[
    "chemical_group"
].nunique() == EXPECTED_GROUPS

log(f"Modeling spectra: {len(metadata):,}")

log(
    f"Unique structures: "
    f"{metadata['inchikey'].nunique():,}"
)

log(
    f"Independent chemical groups: "
    f"{metadata['chemical_group'].nunique():,}"
)

log("\nIonization mode distribution:")

log(
    metadata["ion_mode_normalized"]
    .value_counts(dropna=False)
    .to_string()
)

# =============================================================================
# 5. VERIFY ORIGINAL EXPERIMENTAL PEAK ARRAYS
# =============================================================================

section("VERIFYING ORIGINAL MS/MS PEAK ARRAYS")

with np.load(
    PEAK_FILE,
    allow_pickle=False
) as npz:

    required_arrays = {
        "mz",
        "intensity",
        "offsets",
        "spectrum_ids"
    }

    assert required_arrays.issubset(
        npz.files
    )

    raw_mz = npz["mz"]

    raw_intensity = npz["intensity"]

    offsets = npz["offsets"]

    original_spectrum_ids = (
        npz["spectrum_ids"].astype(str)
    )

assert len(raw_mz) == len(raw_intensity)

assert len(offsets) == (
    len(original_spectrum_ids) + 1
)

assert offsets[0] == 0
assert offsets[-1] == len(raw_mz)
assert np.all(np.diff(offsets) > 0)

assert len(set(original_spectrum_ids)) == len(
    original_spectrum_ids
)

assert np.isfinite(raw_mz).all()
assert np.isfinite(raw_intensity).all()

peak_indices = metadata[
    "verified_peak_index"
].to_numpy(dtype=int)

assert np.all(peak_indices >= 0)

assert np.all(
    peak_indices < len(original_spectrum_ids)
)

assert np.array_equal(

    original_spectrum_ids[peak_indices],

    metadata["spectrum_id"].to_numpy(dtype=str)
)

log(
    f"Original experimental spectra: "
    f"{len(original_spectrum_ids):,}"
)

log(
    f"Original experimental peaks: "
    f"{len(raw_mz):,}"
)

log("Spectrum-to-peak-array alignment: VERIFIED")

# =============================================================================
# 6. REUSABLE SPECTRAL PREPROCESSING
# =============================================================================

section("DEFINING SPECTRAL PREPROCESSING")


def preprocess_spectrum(
    mz_values,
    intensity_values
):

    mz_values = np.asarray(
        mz_values,
        dtype=np.float64
    )

    intensity_values = np.asarray(
        intensity_values,
        dtype=np.float64
    )

    assert len(mz_values) == len(intensity_values)

    n_original = len(mz_values)

    valid = (

        np.isfinite(mz_values)

        & np.isfinite(intensity_values)

        & (mz_values > 0)

        & (intensity_values > 0)
    )

    mz_values = mz_values[valid]

    intensity_values = intensity_values[valid]

    n_invalid = n_original - len(mz_values)

    if len(mz_values) == 0:

        return (

            mz_values,

            intensity_values,

            intensity_values,

            {
                "n_original_peaks": n_original,
                "n_invalid_peaks": n_invalid,
                "n_retained_peaks": 0,
                "n_low_intensity_removed": 0
            }
        )

    # Merge exactly duplicated m/z entries.

    unique_mz, inverse = np.unique(

        mz_values,

        return_inverse=True
    )

    summed_intensity = np.bincount(

        inverse,

        weights=intensity_values
    )

    mz_values = unique_mz

    intensity_values = summed_intensity

    # Base-peak normalization.

    normalized = (
        intensity_values
        / intensity_values.max()
    )

    keep = (
        normalized >= MIN_RELATIVE_INTENSITY
    )

    n_low_removed = int((~keep).sum())

    mz_values = mz_values[keep]

    normalized = normalized[keep]

    if SQRT_INTENSITY_TRANSFORMATION:

        transformed = np.sqrt(normalized)

    else:

        transformed = normalized.copy()

    return (

        mz_values,

        normalized,

        transformed,

        {
            "n_original_peaks": n_original,
            "n_invalid_peaks": n_invalid,
            "n_retained_peaks": len(mz_values),
            "n_low_intensity_removed": n_low_removed
        }
    )


def bin_spectrum(
    values,
    intensities,
    minimum,
    maximum,
    bin_width,
    n_bins
):

    values = np.asarray(values)

    intensities = np.asarray(intensities)

    valid = (

        np.isfinite(values)

        & np.isfinite(intensities)

        & (values >= minimum)

        & (values < maximum)

        & (intensities > 0)
    )

    values = values[valid]

    intensities = intensities[valid]

    if len(values) == 0:

        return (

            np.array([], dtype=np.int32),

            np.array([], dtype=np.float32)
        )

    bins = np.floor(

        (values - minimum) / bin_width

    ).astype(np.int32)

    assert np.all(bins >= 0)
    assert np.all(bins < n_bins)

    unique_bins, inverse = np.unique(

        bins,

        return_inverse=True
    )

    binned_intensity = np.zeros(

        len(unique_bins),

        dtype=np.float32
    )

    # Maximum intensity within each bin.

    np.maximum.at(

        binned_intensity,

        inverse,

        intensities.astype(np.float32)
    )

    return unique_bins, binned_intensity


def calculate_neutral_losses(
    mz_values,
    intensities,
    precursor_mz
):

    if (
        not np.isfinite(precursor_mz)
        or precursor_mz <= 0
    ):

        return (

            np.array([], dtype=np.float64),

            np.array([], dtype=np.float64)
        )

    losses = precursor_mz - mz_values

    valid = (

        np.isfinite(losses)

        & (losses >= MIN_NEUTRAL_LOSS)
    )

    return losses[valid], intensities[valid]

# =============================================================================
# 7. COMPACT SPECTRAL DESCRIPTORS
# =============================================================================

section("DEFINING COMPACT SPECTRAL DESCRIPTORS")

DESCRIPTOR_NAMES = [

    "log1p_peak_count",
    "normalized_total_intensity",
    "mean_relative_intensity",
    "median_relative_intensity",
    "SD_relative_intensity",
    "spectral_entropy",
    "normalized_spectral_entropy",
    "effective_peak_count",
    "top1_intensity_fraction",
    "top3_intensity_fraction",
    "top5_intensity_fraction",
    "top10_intensity_fraction",
    "fraction_peaks_above_10pct",
    "fraction_peaks_above_50pct",

    "minimum_fragment_mz",
    "maximum_fragment_mz",
    "mean_fragment_mz",
    "median_fragment_mz",
    "SD_fragment_mz",
    "fragment_mz_range",
    "fragment_mz_Q25",
    "fragment_mz_Q75",
    "intensity_weighted_fragment_mz",
    "intensity_weighted_fragment_mz_SD",
    "base_peak_mz",
    "median_adjacent_peak_spacing",

    "base_peak_to_precursor_ratio",
    "weighted_fragment_to_precursor_ratio",
    "fraction_peaks_above_precursor",
    "intensity_fraction_above_precursor",
    "intensity_fraction_below_half_precursor",
    "intensity_fraction_near_precursor",

    "log1p_neutral_loss_count",
    "minimum_neutral_loss",
    "maximum_neutral_loss",
    "mean_neutral_loss",
    "median_neutral_loss",
    "SD_neutral_loss",
    "neutral_loss_Q25",
    "neutral_loss_Q75",
    "intensity_weighted_neutral_loss",
    "neutral_loss_entropy",
    "fraction_peaks_with_positive_loss",
    "neutral_loss_available"
]


def spectral_descriptors(
    mz_values,
    normalized,
    precursor_mz
):

    mz_values = np.asarray(
        mz_values,
        dtype=np.float64
    )

    normalized = np.asarray(
        normalized,
        dtype=np.float64
    )

    n = len(mz_values)

    if n == 0:

        raise ValueError(
            "Cannot describe an empty spectrum."
        )

    total = normalized.sum()

    probabilities = normalized / total

    sorted_intensity = np.sort(
        probabilities
    )[::-1]

    H = float(
        entropy(probabilities)
    )

    weighted_mean = float(
        np.sum(mz_values * probabilities)
    )

    weighted_sd = float(

        np.sqrt(

            np.sum(

                probabilities

                * (mz_values - weighted_mean) ** 2
            )
        )
    )

    base_peak_mz = float(
        mz_values[np.argmax(normalized)]
    )

    above_precursor = (
        mz_values > precursor_mz
    )

    below_half = (
        mz_values < 0.5 * precursor_mz
    )

    near_precursor = (
        np.abs(mz_values - precursor_mz) <= 1.0
    )

    losses, loss_intensity = (
        calculate_neutral_losses(
            mz_values,
            normalized,
            precursor_mz
        )
    )

    n_losses = len(losses)

    if n_losses:

        loss_probabilities = (
            loss_intensity
            / loss_intensity.sum()
        )

        loss_features = [

            np.log1p(n_losses),

            losses.min(),

            losses.max(),

            losses.mean(),

            np.median(losses),

            losses.std(),

            np.quantile(losses, 0.25),

            np.quantile(losses, 0.75),

            np.sum(losses * loss_probabilities),

            entropy(loss_probabilities),

            n_losses / n,

            1.0
        ]

    else:

        loss_features = [0.0] * 12

    features = [

        np.log1p(n),

        total,

        normalized.mean(),

        np.median(normalized),

        normalized.std(),

        H,

        safe_divide(H, np.log(n)),

        np.exp(H),

        sorted_intensity[:1].sum(),

        sorted_intensity[:3].sum(),

        sorted_intensity[:5].sum(),

        sorted_intensity[:10].sum(),

        np.mean(normalized >= 0.10),

        np.mean(normalized >= 0.50),

        mz_values.min(),

        mz_values.max(),

        mz_values.mean(),

        np.median(mz_values),

        mz_values.std(),

        mz_values.max() - mz_values.min(),

        np.quantile(mz_values, 0.25),

        np.quantile(mz_values, 0.75),

        weighted_mean,

        weighted_sd,

        base_peak_mz,

        (
            np.median(np.diff(mz_values))
            if n > 1 else 0.0
        ),

        safe_divide(
            base_peak_mz,
            precursor_mz
        ),

        safe_divide(
            weighted_mean,
            precursor_mz
        ),

        np.mean(above_precursor),

        probabilities[above_precursor].sum(),

        probabilities[below_half].sum(),

        probabilities[near_precursor].sum()

    ] + loss_features

    features = np.asarray(

        features,

        dtype=np.float32
    )

    assert len(features) == len(DESCRIPTOR_NAMES)

    assert np.isfinite(features).all()

    return features


assert len(DESCRIPTOR_NAMES) == 44

log(
    f"Compact spectral descriptors: "
    f"{len(DESCRIPTOR_NAMES)}"
)

# =============================================================================
# 8. SPARSE MATRIX CONSTRUCTION
# =============================================================================

class SparseMatrixBuilder:

    def __init__(self, n_columns):

        self.n_columns = n_columns

        self.indices = []

        self.values = []

        self.indptr = [0]

    def append(self, indices, values):

        indices = np.asarray(

            indices,

            dtype=np.int32
        )

        values = np.asarray(

            values,

            dtype=np.float32
        )

        assert len(indices) == len(values)

        self.indices.extend(
            indices.tolist()
        )

        self.values.extend(
            values.tolist()
        )

        self.indptr.append(
            len(self.indices)
        )

    def build(self):

        matrix = sp.csr_matrix(

            (

                np.asarray(
                    self.values,
                    dtype=np.float32
                ),

                np.asarray(
                    self.indices,
                    dtype=np.int32
                ),

                np.asarray(
                    self.indptr,
                    dtype=np.int64
                )
            ),

            shape=(

                len(self.indptr) - 1,

                self.n_columns
            )
        )

        matrix.sort_indices()

        matrix.eliminate_zeros()

        return matrix


fragment_builder = SparseMatrixBuilder(
    N_FRAGMENT_BINS
)

loss_builder = SparseMatrixBuilder(
    N_LOSS_BINS
)

# =============================================================================
# 9. PROCESS ALL EXPERIMENTAL SPECTRA
# =============================================================================

section("PROCESSING ALL MODELING SPECTRA")

precursor_features = []

descriptor_features = []

quality_records = []

feature_row_records = []

processed_mz = []

processed_intensity = []

processed_offsets = [0]

for i, row in enumerate(
    metadata.itertuples(index=False)
):

    spectrum_id = row.spectrum_id

    peak_index = int(
        row.verified_peak_index
    )

    start = int(offsets[peak_index])

    end = int(offsets[peak_index + 1])

    precursor_mz = float(row.precursor_mz)

    ion_mode = row.ion_mode_normalized

    mz_values, normalized, transformed, stats = (

        preprocess_spectrum(

            raw_mz[start:end],

            raw_intensity[start:end]
        )
    )

    reasons = []

    if len(mz_values) < MIN_VALID_PEAKS:

        reasons.append(
            "INSUFFICIENT_VALID_PEAKS"
        )

    if (
        not np.isfinite(precursor_mz)
        or precursor_mz <= 0
    ):

        reasons.append(
            "INVALID_PRECURSOR_MZ"
        )

    if ion_mode not in ALLOWED_ION_MODES:

        reasons.append(
            "UNKNOWN_ION_MODE"
        )

    if reasons:

        quality_records.append({

            "spectrum_id": spectrum_id,

            "inchikey": row.inchikey,

            "chemical_group": row.chemical_group,

            "precursor_mz": precursor_mz,

            "ion_mode": ion_mode,

            **stats,

            "feature_eligible": False,

            "exclusion_reason": ";".join(reasons)
        })

        continue

    # F1: Precursor baseline.

    precursor_vector = np.array(

        [

            precursor_mz,

            float(ion_mode == "positive"),

            float(ion_mode == "negative")
        ],

        dtype=np.float32
    )

    # F2/F3: Fragment features.

    fragment_bins, fragment_values = (

        bin_spectrum(

            mz_values,

            transformed,

            MIN_FRAGMENT_MZ,

            MAX_FRAGMENT_MZ,

            FRAGMENT_BIN_WIDTH,

            N_FRAGMENT_BINS
        )
    )

    # F4/F7: Neutral-loss features.

    losses, loss_intensities = (

        calculate_neutral_losses(

            mz_values,

            transformed,

            precursor_mz
        )
    )

    loss_bins, loss_values = (

        bin_spectrum(

            losses,

            loss_intensities,

            MIN_LOSS_MZ,

            MAX_LOSS_MZ,

            LOSS_BIN_WIDTH,

            N_LOSS_BINS
        )
    )

    # F5: Compact spectral descriptors.

    descriptors = spectral_descriptors(

        mz_values,

        normalized,

        precursor_mz
    )

    feature_row = len(precursor_features)

    precursor_features.append(
        precursor_vector
    )

    descriptor_features.append(
        descriptors
    )

    fragment_builder.append(

        fragment_bins,

        fragment_values
    )

    loss_builder.append(

        loss_bins,

        loss_values
    )

    processed_mz.append(
        mz_values.astype(np.float64)
    )

    processed_intensity.append(
        normalized.astype(np.float32)
    )

    processed_offsets.append(

        processed_offsets[-1]

        + len(mz_values)
    )

    feature_row_records.append({

        "feature_row": feature_row,

        "spectrum_id": spectrum_id,

        "original_peak_array_index": peak_index,

        "inchikey": row.inchikey,

        "chemical_group": row.chemical_group,

        "precursor_mz": precursor_mz,

        "ion_mode": ion_mode,

        "n_valid_peaks": len(mz_values),

        "n_fragment_bins": len(fragment_bins),

        "n_neutral_loss_bins": len(loss_bins),

        "neutral_loss_available": len(losses) > 0
    })

    quality_records.append({

        "spectrum_id": spectrum_id,

        "inchikey": row.inchikey,

        "chemical_group": row.chemical_group,

        "precursor_mz": precursor_mz,

        "ion_mode": ion_mode,

        **stats,

        "feature_eligible": True,

        "exclusion_reason": "",

        "fragment_peaks_outside_bin_range": int(

            (

                (mz_values < MIN_FRAGMENT_MZ)

                | (mz_values >= MAX_FRAGMENT_MZ)

            ).sum()
        ),

        "neutral_losses_outside_bin_range": int(

            (

                (losses < MIN_LOSS_MZ)

                | (losses >= MAX_LOSS_MZ)

            ).sum()
        ),

        "n_fragment_bins": len(fragment_bins),

        "n_neutral_loss_bins": len(loss_bins)
    })

    if (

        (i + 1) % 2000 == 0

        or i + 1 == len(metadata)
    ):

        log(

            f"Spectra: {i + 1:,}/{len(metadata):,} | "

            f"Eligible: {len(feature_row_records):,} | "

            f"Elapsed: {(time.time() - START_TIME)/60:.2f} min"
        )

feature_rows = pd.DataFrame(
    feature_row_records
)

quality = pd.DataFrame(
    quality_records
)

assert not feature_rows.empty

assert len(quality) == len(metadata)

assert not feature_rows[
    "spectrum_id"
].duplicated().any()

assert np.array_equal(

    feature_rows["feature_row"].to_numpy(),

    np.arange(len(feature_rows))
)

FEATURE_REGISTRY_FILE = save_csv(

    feature_rows,

    METADATA_DIR / "FEATURE_ROW_REGISTRY.csv"
)

save_csv(

    quality,

    AUDIT_DIR / "01_ALL_SPECTRAL_QUALITY_RECORDS.csv"
)

excluded_spectra = quality[
    ~quality["feature_eligible"]
].copy()

save_csv(

    excluded_spectra,

    AUDIT_DIR / "02_EXCLUDED_SPECTRA.csv"
)

log(f"Eligible spectra: {len(feature_rows):,}")

log(f"Excluded spectra: {len(excluded_spectra):,}")

if len(excluded_spectra):

    log(
        excluded_spectra[
            "exclusion_reason"
        ].value_counts().to_string()
    )

# =============================================================================
# 10. CONSTRUCT ALL FEATURE MATRICES
# =============================================================================

section("CONSTRUCTING FEATURE MATRICES")

X_precursor = np.vstack(
    precursor_features
).astype(np.float32)

X_descriptors = np.vstack(
    descriptor_features
).astype(np.float32)

X_fragment_intensity = (
    fragment_builder.build()
)

X_loss_intensity = (
    loss_builder.build()
)

X_fragment_binary = (
    X_fragment_intensity.copy()
)

X_fragment_binary.data[:] = 1.0

X_loss_binary = (
    X_loss_intensity.copy()
)

X_loss_binary.data[:] = 1.0

X_combined = sp.hstack(

    [

        sp.csr_matrix(X_precursor),

        X_fragment_intensity,

        X_loss_intensity,

        sp.csr_matrix(X_descriptors)
    ],

    format="csr",

    dtype=np.float32
)

N_FEATURE_SPECTRA = len(feature_rows)

assert X_precursor.shape == (
    N_FEATURE_SPECTRA, 3
)

assert X_descriptors.shape == (
    N_FEATURE_SPECTRA, 44
)

assert X_fragment_intensity.shape == (
    N_FEATURE_SPECTRA, N_FRAGMENT_BINS
)

assert X_loss_intensity.shape == (
    N_FEATURE_SPECTRA, N_LOSS_BINS
)

assert X_combined.shape == (
    N_FEATURE_SPECTRA, 3047
)

del fragment_builder
del loss_builder
del precursor_features
del descriptor_features

gc.collect()

# =============================================================================
# 11. DEFINE FEATURE NAMES
# =============================================================================

PRECURSOR_NAMES = [

    "precursor_mz",

    "ion_mode_positive",

    "ion_mode_negative"
]

FRAGMENT_BINARY_NAMES = [

    f"fragment_presence_{i:04d}"

    for i in range(N_FRAGMENT_BINS)
]

FRAGMENT_INTENSITY_NAMES = [

    f"fragment_intensity_{i:04d}"

    for i in range(N_FRAGMENT_BINS)
]

LOSS_BINARY_NAMES = [

    f"neutral_loss_presence_{i:04d}"

    for i in range(N_LOSS_BINS)
]

LOSS_INTENSITY_NAMES = [

    f"neutral_loss_intensity_{i:04d}"

    for i in range(N_LOSS_BINS)
]

COMBINED_NAMES = (

    PRECURSOR_NAMES

    + FRAGMENT_INTENSITY_NAMES

    + LOSS_INTENSITY_NAMES

    + DESCRIPTOR_NAMES
)

assert len(COMBINED_NAMES) == 3047

assert len(set(COMBINED_NAMES)) == 3047

# =============================================================================
# 12. SAVE REUSABLE FEATURE MATRICES
# =============================================================================

section("SAVING REUSABLE FEATURE MATRICES")

feature_manifest_records = []


def save_feature_matrix(
    representation_id,
    representation_name,
    matrix,
    feature_names
):

    assert matrix.shape[0] == N_FEATURE_SPECTRA

    assert matrix.shape[1] == len(feature_names)

    if sp.issparse(matrix):

        assert np.isfinite(matrix.data).all()

        matrix_path = (
            MATRIX_DIR
            / f"{representation_id}.npz"
        )

        sp.save_npz(

            matrix_path,

            matrix,

            compressed=True
        )

        nonzero = int(matrix.nnz)

        memory_bytes = (

            matrix.data.nbytes

            + matrix.indices.nbytes

            + matrix.indptr.nbytes
        )

        storage_format = "scipy_csr_npz"

    else:

        assert np.isfinite(matrix).all()

        matrix_path = (
            MATRIX_DIR
            / f"{representation_id}.npy"
        )

        np.save(

            matrix_path,

            matrix.astype(np.float32)
        )

        nonzero = int(
            np.count_nonzero(matrix)
        )

        memory_bytes = matrix.nbytes

        storage_format = "numpy_float32_npy"

    names_path = (

        METADATA_DIR

        / f"{representation_id}_FEATURE_NAMES.csv"
    )

    save_csv(

        pd.DataFrame({

            "feature_index": np.arange(
                len(feature_names)
            ),

            "feature_name": feature_names
        }),

        names_path
    )

    density = nonzero / (

        matrix.shape[0]

        * matrix.shape[1]
    )

    feature_manifest_records.append({

        "representation_id": representation_id,

        "representation_name": representation_name,

        "matrix_file": str(matrix_path),

        "feature_names_file": str(names_path),

        "storage_format": storage_format,

        "n_spectra": matrix.shape[0],

        "n_features": matrix.shape[1],

        "nonzero_values": nonzero,

        "matrix_density": density,

        "memory_MB": memory_bytes / 1e6,

        "file_size_MB": matrix_path.stat().st_size / 1e6,

        "SHA256": sha256(matrix_path),

        "structure_predictive_features": False,

        "target_predictive_features": False,

        "global_feature_selection_performed": False,

        "global_scaling_performed": False
    })

    log(

        f"{representation_id}: {matrix.shape} | "

        f"Density: {density:.5f} | "

        f"File: {matrix_path.stat().st_size/1e6:.2f} MB"
    )


save_feature_matrix(

    "F1_PRECURSOR",

    "Precursor m/z and ionization mode",

    X_precursor,

    PRECURSOR_NAMES
)

save_feature_matrix(

    "F2_FRAGMENT_BINARY",

    "Binary fragment fingerprints",

    X_fragment_binary,

    FRAGMENT_BINARY_NAMES
)

save_feature_matrix(

    "F3_FRAGMENT_INTENSITY",

    "Normalized fragment intensity fingerprints",

    X_fragment_intensity,

    FRAGMENT_INTENSITY_NAMES
)

save_feature_matrix(

    "F4_NEUTRAL_LOSS_BINARY",

    "Binary precursor-fragment difference fingerprints",

    X_loss_binary,

    LOSS_BINARY_NAMES
)

save_feature_matrix(

    "F5_SPECTRAL_DESCRIPTORS",

    "Compact spectral descriptors",

    X_descriptors,

    DESCRIPTOR_NAMES
)

save_feature_matrix(

    "F6_COMBINED",

    "Combined spectral representation",

    X_combined,

    COMBINED_NAMES
)

save_feature_matrix(

    "F7_NEUTRAL_LOSS_INTENSITY",

    "Normalized precursor-fragment difference intensities",

    X_loss_intensity,

    LOSS_INTENSITY_NAMES
)

feature_manifest = pd.DataFrame(
    feature_manifest_records
)

FEATURE_MANIFEST_FILE = save_csv(

    feature_manifest,

    MANIFEST_DIR / "MANIFEST_SPECTRAL_FEATURES.csv"
)

# =============================================================================
# 13. SAVE PREPROCESSED PEAK ARRAYS
# =============================================================================

section("SAVING PREPROCESSED SPECTRAL PEAK ARRAYS")

processed_peak_path = (

    PREPROCESS_DIR

    / "PREPROCESSED_EXPERIMENTAL_MS2_PEAKS.npz"
)

np.savez_compressed(

    processed_peak_path,

    mz=np.concatenate(processed_mz),

    intensity=np.concatenate(processed_intensity),

    offsets=np.asarray(

        processed_offsets,

        dtype=np.int64
    ),

    spectrum_ids=feature_rows[
        "spectrum_id"
    ].to_numpy(dtype=str)
)

with np.load(
    processed_peak_path,
    allow_pickle=False
) as check:

    assert len(check["offsets"]) == (
        N_FEATURE_SPECTRA + 1
    )

    assert check["offsets"][-1] == len(
        check["mz"]
    )

    assert len(check["mz"]) == len(
        check["intensity"]
    )

    assert np.array_equal(

        check["spectrum_ids"].astype(str),

        feature_rows[
            "spectrum_id"
        ].to_numpy(dtype=str)
    )

log(
    f"Preprocessed peaks: "
    f"{processed_offsets[-1]:,}"
)

del processed_mz
del processed_intensity

gc.collect()

# =============================================================================
# 14. SAVE EXACT FEATURE BIN DEFINITIONS
# =============================================================================

section("SAVING EXACT FEATURE BIN DEFINITIONS")

fragment_bin_definitions = pd.DataFrame({

    "bin_index": np.arange(N_FRAGMENT_BINS),

    "lower_mz_inclusive": (

        MIN_FRAGMENT_MZ

        + np.arange(N_FRAGMENT_BINS)

        * FRAGMENT_BIN_WIDTH
    ),

    "upper_mz_exclusive": (

        MIN_FRAGMENT_MZ

        + (np.arange(N_FRAGMENT_BINS) + 1)

        * FRAGMENT_BIN_WIDTH
    )
})

loss_bin_definitions = pd.DataFrame({

    "bin_index": np.arange(N_LOSS_BINS),

    "lower_difference_inclusive": (

        MIN_LOSS_MZ

        + np.arange(N_LOSS_BINS)

        * LOSS_BIN_WIDTH
    ),

    "upper_difference_exclusive": (

        MIN_LOSS_MZ

        + (np.arange(N_LOSS_BINS) + 1)

        * LOSS_BIN_WIDTH
    )
})

save_csv(

    fragment_bin_definitions,

    METADATA_DIR / "FRAGMENT_BIN_DEFINITIONS.csv"
)

save_csv(

    loss_bin_definitions,

    METADATA_DIR / "NEUTRAL_LOSS_BIN_DEFINITIONS.csv"
)

# =============================================================================
# 15. GLOBAL FEATURE DIAGNOSTICS
# =============================================================================

section("ASSESSING SPECTRAL FEATURE CHARACTERISTICS")

fragment_frequency = np.asarray(

    X_fragment_binary.sum(axis=0)

).ravel()

loss_frequency = np.asarray(

    X_loss_binary.sum(axis=0)

).ravel()

fragment_diagnostics = (
    fragment_bin_definitions.copy()
)

fragment_diagnostics[
    "spectra_with_feature"
] = fragment_frequency.astype(int)

fragment_diagnostics[
    "spectral_prevalence"
] = fragment_frequency / N_FEATURE_SPECTRA

loss_diagnostics = (
    loss_bin_definitions.copy()
)

loss_diagnostics[
    "spectra_with_feature"
] = loss_frequency.astype(int)

loss_diagnostics[
    "spectral_prevalence"
] = loss_frequency / N_FEATURE_SPECTRA

save_csv(

    fragment_diagnostics,

    AUDIT_DIR / "03_FRAGMENT_FEATURE_PREVALENCE.csv"
)

save_csv(

    loss_diagnostics,

    AUDIT_DIR / "04_NEUTRAL_LOSS_FEATURE_PREVALENCE.csv"
)

descriptor_diagnostics = pd.DataFrame({

    "descriptor": DESCRIPTOR_NAMES,

    "minimum": X_descriptors.min(axis=0),

    "maximum": X_descriptors.max(axis=0),

    "mean": X_descriptors.mean(axis=0),

    "SD": X_descriptors.std(axis=0),

    "median": np.median(
        X_descriptors,
        axis=0
    ),

    "Q25": np.quantile(
        X_descriptors,
        0.25,
        axis=0
    ),

    "Q75": np.quantile(
        X_descriptors,
        0.75,
        axis=0
    )
})

descriptor_diagnostics[
    "constant_feature"
] = (

    descriptor_diagnostics["minimum"]

    == descriptor_diagnostics["maximum"]
)

save_csv(

    descriptor_diagnostics,

    AUDIT_DIR / "05_SPECTRAL_DESCRIPTOR_DIAGNOSTICS.csv"
)

log(

    "Occupied fragment bins: "

    f"{np.count_nonzero(fragment_frequency):,}"

    f"/{N_FRAGMENT_BINS:,}"
)

log(

    "Occupied neutral-loss bins: "

    f"{np.count_nonzero(loss_frequency):,}"

    f"/{N_LOSS_BINS:,}"
)

log(

    "Constant compact descriptors: "

    f"{descriptor_diagnostics['constant_feature'].sum():,}"
)

log("Global feature diagnostics are descriptive only.")

log("No features removed using full-dataset statistics.")

# =============================================================================
# 16. CHEMICAL-BALANCED SPECTRUM WEIGHTS
# =============================================================================

section("GENERATING CHEMICAL-BALANCED SPECTRUM WEIGHTS")

weights = feature_rows[[

    "feature_row",

    "spectrum_id",

    "inchikey",

    "chemical_group",

    "ion_mode"

]].copy()

weights["spectra_per_structure"] = (

    weights.groupby("inchikey")[

        "spectrum_id"

    ].transform("size")
)

weights["spectra_per_chemical_group"] = (

    weights.groupby("chemical_group")[

        "spectrum_id"

    ].transform("size")
)

weights["structure_balanced_weight"] = (

    1.0 / weights["spectra_per_structure"]
)

weights["chemical_balanced_weight"] = (

    1.0 / weights["spectra_per_chemical_group"]
)

weight_check = (

    weights.groupby("chemical_group")[

        "chemical_balanced_weight"

    ].sum()
)

assert np.allclose(
    weight_check.to_numpy(),
    1.0
)

GLOBAL_WEIGHTS_FILE = save_csv(

    weights,

    METADATA_DIR / "GLOBAL_SPECTRUM_WEIGHTS.csv"
)

chemical_inventory = (

    weights.groupby("chemical_group")

    .agg(

        n_spectra=("spectrum_id", "size"),

        n_structures=("inchikey", "nunique")
    )

    .reset_index()
)

save_csv(

    chemical_inventory,

    AUDIT_DIR / "06_SPECTRA_PER_CHEMICAL_GROUP.csv"
)

log(f"Chemical groups: {len(chemical_inventory):,}")

log(

    "Median spectra per chemical group: "

    f"{chemical_inventory['n_spectra'].median():.1f}"
)

log(

    "Maximum spectra per chemical group: "

    f"{chemical_inventory['n_spectra'].max():,}"
)

# =============================================================================
# 17. CONSTRUCT ALL ENDPOINT-SPECIFIC SPECTRAL LINKAGES
# =============================================================================

section("CONSTRUCTING ALL BENCHMARK ENDPOINT LINKAGES")

benchmark_ids = set(
    benchmark_manifest["dataset_id"]
)

benchmark_targets = targets[

    targets["dataset_id"].isin(benchmark_ids)

].copy()

assert set(
    benchmark_targets["dataset_id"]
) == benchmark_ids

endpoint_linkage_manifest = []

endpoint_group_availability = []

lost_structure_records = []

feature_keys = set(
    feature_rows["inchikey"]
)

for endpoint_index, (
    dataset_id,
    data
) in enumerate(

    benchmark_targets.groupby(
        "dataset_id",
        sort=True
    ),

    1
):

    assert not data[
        "inchikey"
    ].duplicated().any()

    original_groups = set(
        data["chemical_group"]
    )

    missing_structures = data[

        ~data["inchikey"].isin(feature_keys)
    ]

    if len(missing_structures):

        lost_structure_records.extend(

            missing_structures[[

                "dataset_id",

                "inchikey",

                "chemical_group"

            ]].to_dict("records")
        )

    endpoint_data = data[[

        "dataset_id",

        "task",

        "inchikey",

        "chemical_group",

        "chemical_cluster",

        "target"

    ]].merge(

        feature_rows[[

            "feature_row",

            "spectrum_id",

            "inchikey",

            "chemical_group",

            "ion_mode",

            "precursor_mz",

            "n_valid_peaks"
        ]],

        on=[

            "inchikey",

            "chemical_group"
        ],

        how="inner",

        validate="one_to_many"
    )

    assert not endpoint_data.empty

    assert not endpoint_data[
        "spectrum_id"
    ].duplicated().any()

    assert np.isfinite(
        endpoint_data["target"]
    ).all()

    assert endpoint_data[
        "feature_row"
    ].between(
        0,
        N_FEATURE_SPECTRA - 1
    ).all()

    endpoint_data[
        "endpoint_spectra_per_group"
    ] = (

        endpoint_data.groupby("chemical_group")[

            "spectrum_id"

        ].transform("size")
    )

    endpoint_data[
        "chemical_balanced_weight"
    ] = (

        1.0

        / endpoint_data["endpoint_spectra_per_group"]
    )

    endpoint_weight_check = (

        endpoint_data.groupby("chemical_group")[

            "chemical_balanced_weight"

        ].sum()
    )

    assert np.allclose(
        endpoint_weight_check,
        1.0
    )

    endpoint_data = endpoint_data.sort_values(

        [

            "chemical_group",

            "feature_row"
        ]

    ).reset_index(drop=True)

    remaining_groups = set(
        endpoint_data["chemical_group"]
    )

    lost_groups = (
        original_groups - remaining_groups
    )

    endpoint_path = (

        LINKAGE_DIR

        / f"{dataset_id}_SPECTRAL_LINKAGE.parquet"
    )

    endpoint_data.to_parquet(

        endpoint_path,

        index=False,

        compression="zstd"
    )

    group_data = endpoint_data.drop_duplicates(
        "chemical_group"
    )

    task = data["task"].iloc[0]

    if task == "classification":

        assert set(
            endpoint_data["target"].unique()
        ).issubset({0, 1})

        assert (

            endpoint_data.groupby("chemical_group")[

                "target"

            ].nunique().le(1).all()
        )

        active_groups = int(
            group_data["target"].eq(1).sum()
        )

        inactive_groups = int(
            group_data["target"].eq(0).sum()
        )

    else:

        active_groups = None

        inactive_groups = None

    endpoint_linkage_manifest.append({

        "dataset_id": dataset_id,

        "task": task,

        "spectral_linkage_file": str(endpoint_path),

        "original_chemical_groups": len(original_groups),

        "feature_available_chemical_groups": len(
            remaining_groups
        ),

        "lost_chemical_groups": len(lost_groups),

        "original_structures": data[
            "inchikey"
        ].nunique(),

        "feature_available_structures": endpoint_data[
            "inchikey"
        ].nunique(),

        "n_spectra": len(endpoint_data),

        "positive_spectra": int(

            endpoint_data["ion_mode"]

            .eq("positive").sum()
        ),

        "negative_spectra": int(

            endpoint_data["ion_mode"]

            .eq("negative").sum()
        ),

        "active_groups": active_groups,

        "inactive_groups": inactive_groups,

        "all_original_groups_preserved": (
            len(lost_groups) == 0
        ),

        "chemical_balanced_weights_verified": True
    })

    endpoint_group_availability.append(

        endpoint_data[[

            "dataset_id",

            "chemical_group"

        ]].drop_duplicates()
    )

    if (

        endpoint_index % 50 == 0

        or endpoint_index == len(benchmark_ids)
    ):

        log(

            f"Endpoint linkages: "

            f"{endpoint_index:,}/{len(benchmark_ids):,}"
        )

endpoint_linkage_manifest = pd.DataFrame(
    endpoint_linkage_manifest
)

assert len(
    endpoint_linkage_manifest
) == EXPECTED_ENDPOINTS

ENDPOINT_LINKAGE_MANIFEST_FILE = save_csv(

    endpoint_linkage_manifest,

    MANIFEST_DIR / "MANIFEST_ENDPOINT_SPECTRAL_LINKAGE.csv"
)

save_csv(

    pd.DataFrame(

        lost_structure_records,

        columns=[

            "dataset_id",

            "inchikey",

            "chemical_group"
        ]
    ),

    AUDIT_DIR / "07_ENDPOINT_STRUCTURE_LOSSES.csv"
)

available_endpoint_groups = pd.concat(

    endpoint_group_availability,

    ignore_index=True
)

assert not available_endpoint_groups.duplicated([

    "dataset_id",

    "chemical_group"

]).any()

log(

    "Endpoints retaining every original group: "

    f"{endpoint_linkage_manifest['all_original_groups_preserved'].sum():,}"

    f"/{EXPECTED_ENDPOINTS:,}"
)

# =============================================================================
# 18. VERIFY ALL ORIGINAL BENCHMARK PARTITIONS
# =============================================================================

section("VERIFYING ALL CODE 5 BENCHMARK PARTITIONS")

group_splits = pd.read_parquet(
    GROUP_SPLIT_FILE
)

require_columns(

    group_splits,

    [

        "dataset_id",

        "chemical_group",

        "chemical_cluster",

        "split_type",

        "seed",

        "partition"
    ],

    "Code 5 grouped partitions"
)

group_splits = group_splits[

    group_splits["dataset_id"].isin(benchmark_ids)

].copy()

assert not group_splits.duplicated([

    "dataset_id",

    "split_type",

    "seed",

    "chemical_group"

]).any()

assert set(
    group_splits["partition"]
) == {

    "train",

    "validation",

    "test"
}

assert "chemical_cluster" in set(
    group_splits["split_type"]
)

available_endpoint_groups[
    "spectral_features_available"
] = True

partition_audit = group_splits.merge(

    available_endpoint_groups,

    on=[

        "dataset_id",

        "chemical_group"
    ],

    how="left",

    validate="many_to_one"
)

partition_audit[
    "spectral_features_available"
] = (

    partition_audit[
        "spectral_features_available"
    ].eq(True)
)

partition_audit_summary = (

    partition_audit.groupby([

        "dataset_id",

        "split_type",

        "seed",

        "partition"
    ])

    .agg(

        original_groups=(

            "chemical_group",

            "size"
        ),

        feature_available_groups=(

            "spectral_features_available",

            "sum"
        )
    )

    .reset_index()
)

partition_audit_summary["lost_groups"] = (

    partition_audit_summary["original_groups"]

    - partition_audit_summary["feature_available_groups"]
)

save_csv(

    partition_audit_summary,

    AUDIT_DIR / "08_PARTITION_FEATURE_AVAILABILITY.csv"
)

# Chemical group leakage check.

assert (

    group_splits.groupby([

        "dataset_id",

        "split_type",

        "seed",

        "chemical_group"

    ])["partition"].nunique().le(1).all()
)

# Chemical cluster leakage check.

cluster_splits = group_splits[

    group_splits["split_type"] == "chemical_cluster"
]

assert not cluster_splits.empty

assert (

    cluster_splits.groupby([

        "dataset_id",

        "seed",

        "chemical_cluster"

    ])["partition"].nunique().le(1).all()
)

split_feature_status = (

    partition_audit_summary.groupby([

        "dataset_id",

        "split_type",

        "seed"
    ])

    .agg(

        total_lost_groups=(

            "lost_groups",

            "sum"
        ),

        minimum_available_partition_groups=(

            "feature_available_groups",

            "min"
        ),

        n_partitions=(

            "partition",

            "nunique"
        )
    )

    .reset_index()
)

split_feature_status[
    "all_original_groups_preserved"
] = (

    split_feature_status["total_lost_groups"].eq(0)
)

split_feature_status[
    "feature_coverage_ready"
] = (

    split_feature_status[
        "all_original_groups_preserved"
    ]

    & split_feature_status["n_partitions"].eq(3)

    & split_feature_status[
        "minimum_available_partition_groups"
    ].gt(0)
)

assert len(split_feature_status) == EXPECTED_SPLITS

# Verify exact split identities, not only split counts.

split_keys = [

    "dataset_id",

    "split_type",

    "seed"
]

require_columns(

    split_manifest,

    split_keys,

    "Code 5 split manifest"
)

original_split_keys = set(

    split_manifest[split_keys]

    .itertuples(index=False, name=None)
)

generated_split_keys = set(

    split_feature_status[split_keys]

    .itertuples(index=False, name=None)
)

assert original_split_keys == generated_split_keys

SPLIT_READINESS_FILE = save_csv(

    split_feature_status,

    MANIFEST_DIR / "MANIFEST_SPLIT_FEATURE_READINESS.csv"
)

affected_splits = split_feature_status[

    ~split_feature_status["feature_coverage_ready"]

].copy()

save_csv(

    affected_splits,

    AUDIT_DIR / "09_AFFECTED_BENCHMARK_SPLITS.csv"
)

log(f"Original benchmark splits: {EXPECTED_SPLITS:,}")

log(

    "Splits retaining all original groups: "

    f"{split_feature_status['feature_coverage_ready'].sum():,}"
)

log(f"Splits requiring review: {len(affected_splits):,}")

log("Original partition assignments: UNCHANGED")

# =============================================================================
# 19. FINAL BENCHMARK FEATURE READINESS
# =============================================================================
#
# CORRECTED SECTION
#
# Overlapping Code 5 columns are explicitly renamed.
# Code 6 endpoint linkage columns remain authoritative.
#
# In particular:
#
# Code 5 n_spectra -> code05_n_spectra
# Code 6 n_spectra -> n_spectra
#
# This prevents the previous KeyError.
# =============================================================================

section("DETERMINING FINAL BENCHMARK FEATURE READINESS")

endpoint_split_status = (

    split_feature_status.groupby("dataset_id")

    .agg(

        original_splits=(

            "seed",

            "size"
        ),

        feature_ready_splits=(

            "feature_coverage_ready",

            "sum"
        )
    )

    .reset_index()
)

final_benchmark = merge_preserve_right(

    left=benchmark_manifest,

    right=endpoint_linkage_manifest,

    keys=[

        "dataset_id",

        "task"
    ],

    left_prefix="code05_"
)

final_benchmark = merge_preserve_right(

    left=final_benchmark,

    right=endpoint_split_status,

    keys=["dataset_id"],

    left_prefix="pre_split_audit_"
)

require_columns(

    final_benchmark,

    [

        "dataset_id",

        "task",

        "benchmark_role",

        "n_spectra",

        "feature_available_chemical_groups",

        "feature_available_structures",

        "original_splits",

        "feature_ready_splits",

        "all_original_groups_preserved",

        "spectral_linkage_file"
    ],

    "Corrected final benchmark manifest"
)

assert not final_benchmark[
    "n_spectra"
].isna().any()

assert not final_benchmark[
    "spectral_linkage_file"
].isna().any()

assert len(final_benchmark) == EXPECTED_ENDPOINTS

# Check original versus feature-available spectrum counts.

if "code05_n_spectra" in final_benchmark.columns:

    final_benchmark[
        "spectra_difference_from_code05"
    ] = (

        final_benchmark["n_spectra"]

        - final_benchmark["code05_n_spectra"]
    )

    save_csv(

        final_benchmark[[

            "dataset_id",

            "code05_n_spectra",

            "n_spectra",

            "spectra_difference_from_code05"
        ]],

        AUDIT_DIR / "11_CODE05_CODE06_SPECTRUM_COUNT_AUDIT.csv"
    )

final_benchmark[
    "spectral_feature_ready"
] = (

    final_benchmark["original_splits"].eq(10)

    & final_benchmark["feature_ready_splits"].eq(10)

    & final_benchmark[
        "all_original_groups_preserved"
    ].eq(True)
)

final_benchmark[
    "experimental_documentation_verified"
] = False

final_benchmark[
    "model_training_performed"
] = False

feature_ready_benchmark = final_benchmark[

    final_benchmark["spectral_feature_ready"]

].copy()

ALL_BENCHMARK_READY_FILE = save_csv(

    final_benchmark,

    MANIFEST_DIR / "MANIFEST_ALL_BENCHMARK_FEATURE_READINESS.csv"
)

FEATURE_READY_BENCHMARK_FILE = save_csv(

    feature_ready_benchmark,

    MANIFEST_DIR / "MANIFEST_FEATURE_READY_ENDPOINTS.csv"
)

regression_ready = feature_ready_benchmark[

    feature_ready_benchmark["benchmark_role"]

    == "PRIMARY_REGRESSION"

].copy()

primary_classification_ready = feature_ready_benchmark[

    feature_ready_benchmark["benchmark_role"]

    == "PRIMARY_CLASSIFICATION"

].copy()

secondary_classification_ready = feature_ready_benchmark[

    feature_ready_benchmark["benchmark_role"]

    == "SECONDARY_CLASSIFICATION"

].copy()

REGRESSION_READY_FILE = save_csv(

    regression_ready,

    MANIFEST_DIR / "MANIFEST_REGRESSION_FEATURE_READY.csv"
)

PRIMARY_CLASSIFICATION_READY_FILE = save_csv(

    primary_classification_ready,

    MANIFEST_DIR / "MANIFEST_PRIMARY_CLASSIFICATION_FEATURE_READY.csv"
)

SECONDARY_CLASSIFICATION_READY_FILE = save_csv(

    secondary_classification_ready,

    MANIFEST_DIR / "MANIFEST_SECONDARY_CLASSIFICATION_FEATURE_READY.csv"
)

assert (

    len(regression_ready)

    + len(primary_classification_ready)

    + len(secondary_classification_ready)

) == len(feature_ready_benchmark)

log(

    "Regression endpoints feature-ready: "

    f"{len(regression_ready):,}"
)

log(

    "Primary classification assays feature-ready: "

    f"{len(primary_classification_ready):,}"
)

log(

    "Secondary classification assays feature-ready: "

    f"{len(secondary_classification_ready):,}"
)

log(

    "Total feature-ready benchmark endpoints: "

    f"{len(feature_ready_benchmark):,}"
)

log("Manifest column names: VERIFIED")

log("Canonical n_spectra column: VERIFIED")

# =============================================================================
# 20. SAVE REUSABLE MODEL INPUT LOADER
# =============================================================================

section("CREATING REUSABLE MODEL INPUT LOADER")

loader_code = '''
import numpy as np
import pandas as pd
import scipy.sparse as sp


def load_spectral_matrix(
    manifest_file,
    representation_id
):

    manifest = pd.read_csv(manifest_file)

    row = manifest.loc[
        manifest["representation_id"] == representation_id
    ]

    if len(row) != 1:

        raise ValueError(
            f"Invalid representation: {representation_id}"
        )

    row = row.iloc[0]

    if row["storage_format"] == "scipy_csr_npz":

        matrix = sp.load_npz(
            row["matrix_file"]
        )

    else:

        matrix = np.load(

            row["matrix_file"],

            allow_pickle=False,

            mmap_mode="r"
        )

    names = pd.read_csv(

        row["feature_names_file"]

    )["feature_name"].tolist()

    assert matrix.shape[1] == len(names)

    assert matrix.shape[0] == int(
        row["n_spectra"]
    )

    return matrix, names


def load_endpoint_partition(
    feature_matrix,
    endpoint_linkage_file,
    group_splits,
    dataset_id,
    split_type,
    seed,
    partition,
    dense=False
):

    endpoint = pd.read_parquet(
        endpoint_linkage_file
    )

    split = group_splits.loc[

        (group_splits["dataset_id"] == dataset_id)

        & (group_splits["split_type"] == split_type)

        & (group_splits["seed"] == seed)

        & (group_splits["partition"] == partition),

        ["chemical_group"]

    ].drop_duplicates()

    if split.empty:

        raise ValueError(
            f"Empty split: {dataset_id}, "
            f"{split_type}, {seed}, {partition}"
        )

    data = endpoint.merge(

        split,

        on="chemical_group",

        how="inner",

        validate="many_to_one"
    )

    data = data.sort_values(

        "feature_row"

    ).reset_index(drop=True)

    assert set(
        data["chemical_group"]
    ) == set(
        split["chemical_group"]
    )

    rows = data["feature_row"].to_numpy(
        dtype=int
    )

    X = feature_matrix[rows]

    if dense and sp.issparse(X):

        X = X.toarray()

    y = data["target"].to_numpy()

    groups = data["chemical_group"].to_numpy()

    weights = (

        data["chemical_balanced_weight"]

        .to_numpy(dtype=np.float32)
    )

    assert X.shape[0] == len(y)

    assert len(groups) == len(y)

    assert len(weights) == len(y)

    assert np.isfinite(y).all()

    assert np.isfinite(weights).all()

    assert np.all(weights > 0)

    return X, y, groups, weights, data
'''

loader_path = (

    FEATURE_DIR

    / "SPECTRAL_MODEL_INPUT_LOADER.py"
)

loader_path.write_text(

    loader_code,

    encoding="utf-8"
)

compile(

    loader_code,

    str(loader_path),

    "exec"
)

log(f"Reusable loader saved: {loader_path}")

# =============================================================================
# 21. MODEL INPUT TECHNICAL VERIFICATION
# =============================================================================

section("VERIFYING MODEL INPUT LOADING")

loader_namespace = {}

exec(

    compile(

        loader_code,

        str(loader_path),

        "exec"
    ),

    loader_namespace
)

load_spectral_matrix = loader_namespace[
    "load_spectral_matrix"
]

load_endpoint_partition = loader_namespace[
    "load_endpoint_partition"
]

technical_checks = []

example_endpoints = []

if len(regression_ready):

    example_endpoints.append(
        regression_ready.iloc[0]
    )

if len(primary_classification_ready):

    example_endpoints.append(
        primary_classification_ready.iloc[0]
    )

for endpoint in example_endpoints:

    dataset_id = endpoint["dataset_id"]

    endpoint_splits = group_splits[

        group_splits["dataset_id"] == dataset_id
    ]

    for representation in [

        "F1_PRECURSOR",

        "F5_SPECTRAL_DESCRIPTORS",

        "F6_COMBINED"
    ]:

        X_full, names = load_spectral_matrix(

            FEATURE_MANIFEST_FILE,

            representation
        )

        partition_groups = {}

        partition_spectra = {}

        for partition in [

            "train",

            "validation",

            "test"
        ]:

            X, y, groups, w, rows = (

                load_endpoint_partition(

                    X_full,

                    endpoint["spectral_linkage_file"],

                    endpoint_splits,

                    dataset_id,

                    "chemical_cluster",

                    0,

                    partition,

                    dense=False
                )
            )

            assert X.shape[0] == len(y)

            assert X.shape[1] == len(names)

            assert len(groups) == len(y)

            assert len(w) == len(y)

            if sp.issparse(X):

                assert np.isfinite(X.data).all()

            else:

                assert np.isfinite(X).all()

            partition_groups[partition] = set(
                groups
            )

            partition_spectra[partition] = set(
                rows["spectrum_id"]
            )

            technical_checks.append({

                "dataset_id": dataset_id,

                "representation": representation,

                "partition": partition,

                "n_spectra": X.shape[0],

                "n_features": X.shape[1],

                "n_chemical_groups": len(set(groups)),

                "input_integrity_verified": True
            })

        for a, b in [

            ("train", "validation"),

            ("train", "test"),

            ("validation", "test")
        ]:

            assert not (

                partition_groups[a]

                & partition_groups[b]
            )

            assert not (

                partition_spectra[a]

                & partition_spectra[b]
            )

        del X_full, X, y, groups, w, rows

save_csv(

    technical_checks,

    AUDIT_DIR / "10_MODEL_INPUT_TECHNICAL_CHECKS.csv"
)

log(

    f"Model input checks completed: "

    f"{len(technical_checks):,}"
)

# =============================================================================
# 22. FINAL FEATURE MATRIX INTEGRITY VERIFICATION
# =============================================================================
#
# MOVED BEFORE PLOTTING.
# =============================================================================

section("FINAL FEATURE MATRIX INTEGRITY VERIFICATION")

assert len(feature_rows) == N_FEATURE_SPECTRA

assert not feature_rows[
    "spectrum_id"
].duplicated().any()

assert set(
    feature_rows["spectrum_id"]
).issubset(modeling_ids)

assert np.isfinite(X_precursor).all()

assert np.isfinite(X_descriptors).all()

for matrix in [

    X_fragment_binary,

    X_fragment_intensity,

    X_loss_binary,

    X_loss_intensity,

    X_combined
]:

    assert matrix.shape[0] == N_FEATURE_SPECTRA

    assert np.isfinite(matrix.data).all()

assert np.all(
    X_fragment_binary.data == 1
)

assert np.all(
    X_loss_binary.data == 1
)

assert np.all(
    X_fragment_intensity.data > 0
)

assert np.all(
    X_fragment_intensity.data <= 1
)

assert np.all(
    X_loss_intensity.data > 0
)

assert np.all(
    X_loss_intensity.data <= 1
)

# Verify all seven saved feature matrices.

matrix_integrity_records = []

for row in feature_manifest.itertuples(
    index=False
):

    matrix_path = Path(row.matrix_file)

    assert matrix_path.is_file()

    if row.storage_format == "scipy_csr_npz":

        matrix = sp.load_npz(matrix_path)

        finite_values = bool(
            np.isfinite(matrix.data).all()
        )

    else:

        matrix = np.load(

            matrix_path,

            allow_pickle=False,

            mmap_mode="r"
        )

        finite_values = bool(
            np.isfinite(matrix).all()
        )

    assert matrix.shape == (

        row.n_spectra,

        row.n_features
    )

    assert finite_values

    assert sha256(matrix_path) == row.SHA256

    matrix_integrity_records.append({

        "representation_id": row.representation_id,

        "n_spectra": matrix.shape[0],

        "n_features": matrix.shape[1],

        "finite_values": finite_values,

        "SHA256_verified": True,

        "reload_verified": True
    })

    del matrix

save_csv(

    matrix_integrity_records,

    AUDIT_DIR / "12_FINAL_MATRIX_INTEGRITY.csv"
)

# Verify all endpoint linkage files against original targets.

section("VERIFYING ALL SAVED ENDPOINT LINKAGES")

target_groups = benchmark_targets.groupby(
    "dataset_id"
)

endpoint_integrity_records = []

for i, row in enumerate(

    endpoint_linkage_manifest.itertuples(index=False),

    1
):

    endpoint_data = pd.read_parquet(
        row.spectral_linkage_file
    )

    assert len(endpoint_data) == row.n_spectra

    assert not endpoint_data[
        "spectrum_id"
    ].duplicated().any()

    indices = endpoint_data[
        "feature_row"
    ].to_numpy(dtype=int)

    registered = feature_rows.iloc[indices]

    for column in [

        "spectrum_id",

        "inchikey",

        "chemical_group"
    ]:

        assert np.array_equal(

            endpoint_data[column].to_numpy(),

            registered[column].to_numpy()
        )

    original = target_groups.get_group(
        row.dataset_id
    )

    original_lookup = original.set_index(
        "inchikey"
    )["target"]

    expected_targets = endpoint_data[
        "inchikey"
    ].map(original_lookup)

    assert not expected_targets.isna().any()

    assert np.array_equal(

        endpoint_data["target"].to_numpy(),

        expected_targets.to_numpy()
    )

    group_weight_sum = (

        endpoint_data.groupby("chemical_group")[

            "chemical_balanced_weight"

        ].sum()
    )

    assert np.allclose(
        group_weight_sum.to_numpy(),
        1.0
    )

    endpoint_integrity_records.append({

        "dataset_id": row.dataset_id,

        "n_spectra": len(endpoint_data),

        "n_chemical_groups": endpoint_data[
            "chemical_group"
        ].nunique(),

        "feature_row_alignment_verified": True,

        "original_targets_preserved": True,

        "chemical_balanced_weights_verified": True
    })

    if i % 100 == 0 or i == EXPECTED_ENDPOINTS:

        log(

            f"Verified endpoint files: "

            f"{i:,}/{EXPECTED_ENDPOINTS:,}"
        )

save_csv(

    endpoint_integrity_records,

    AUDIT_DIR / "13_FINAL_ENDPOINT_LINKAGE_INTEGRITY.csv"
)

log("All feature matrices reload successfully.")

log("All feature matrices contain finite values.")

log("All endpoint linkages verified.")

log("All original toxicity targets preserved.")

log("No molecular structure predictive features used.")

log("No global feature selection performed.")

log("No global feature scaling performed.")

# =============================================================================
# 23. SAVE PREPROCESSING CONFIGURATION
# =============================================================================

section("SAVING SPECTRAL PREPROCESSING CONFIGURATION")

preprocessing_configuration = {

    "fragment_minimum_mz": MIN_FRAGMENT_MZ,

    "fragment_maximum_mz_exclusive": MAX_FRAGMENT_MZ,

    "fragment_bin_width": FRAGMENT_BIN_WIDTH,

    "neutral_loss_minimum": MIN_LOSS_MZ,

    "neutral_loss_maximum_exclusive": MAX_LOSS_MZ,

    "neutral_loss_bin_width": LOSS_BIN_WIDTH,

    "minimum_positive_precursor_fragment_difference": (
        MIN_NEUTRAL_LOSS
    ),

    "minimum_valid_peaks": MIN_VALID_PEAKS,

    "minimum_relative_intensity": MIN_RELATIVE_INTENSITY,

    "intensity_normalization": "base_peak",

    "square_root_intensity_transformation": (
        SQRT_INTENSITY_TRANSFORMATION
    ),

    "within_bin_intensity_aggregation": "maximum",

    "exact_duplicate_peak_aggregation": "sum",

    "allowed_ion_modes": ALLOWED_ION_MODES,

    "neutral_loss_definition": (
        "precursor_mz_minus_fragment_mz"
    ),

    "neutral_loss_charge_correction_performed": False,

    "fragment_bin_count": N_FRAGMENT_BINS,

    "neutral_loss_bin_count": N_LOSS_BINS,

    "descriptor_names": DESCRIPTOR_NAMES,

    "precursor_feature_names": PRECURSOR_NAMES,

    "molecular_structure_predictive_input": False,

    "global_scaling_performed": False,

    "global_feature_selection_performed": False
}

PREPROCESSING_CONFIG_FILE = save_json(

    preprocessing_configuration,

    PREPROCESS_DIR

    / "SPECTRAL_PREPROCESSING_CONFIGURATION.json"
)

# =============================================================================
# 24. FINAL FEATURE READINESS AND SUMMARY
# =============================================================================

section("CODE 6 FINAL FEATURE READINESS")

all_expected_outputs_preserved = bool(

    N_FEATURE_SPECTRA == EXPECTED_SPECTRA

    and len(excluded_spectra) == 0

    and feature_rows["inchikey"].nunique()
        == EXPECTED_STRUCTURES

    and feature_rows["chemical_group"].nunique()
        == EXPECTED_GROUPS

    and len(feature_ready_benchmark)
        == EXPECTED_ENDPOINTS

    and len(regression_ready)
        == EXPECTED_REGRESSION

    and len(primary_classification_ready)
        == EXPECTED_PRIMARY_CLASSIFICATION

    and len(secondary_classification_ready)
        == EXPECTED_SECONDARY_CLASSIFICATION

    and int(
        split_feature_status[
            "feature_coverage_ready"
        ].sum()
    ) == EXPECTED_SPLITS

    and len(lost_structure_records) == 0
)

summary = {

    "run_id": RUN_ID,

    "code_version": "6_corrected",

    "code05_run_id": cfg05["run_id"],

    "original_shared_spectra": len(
        original_spectrum_ids
    ),

    "original_shared_fragment_peaks": len(raw_mz),

    "code05_modeling_spectra": len(metadata),

    "feature_eligible_spectra": N_FEATURE_SPECTRA,

    "excluded_spectra": len(excluded_spectra),

    "feature_available_structures": (
        feature_rows["inchikey"].nunique()
    ),

    "feature_available_chemical_groups": (
        feature_rows["chemical_group"].nunique()
    ),

    "positive_ionization_spectra": int(

        feature_rows["ion_mode"]

        .eq("positive").sum()
    ),

    "negative_ionization_spectra": int(

        feature_rows["ion_mode"]

        .eq("negative").sum()
    ),

    "preprocessed_fragment_peaks": int(
        processed_offsets[-1]
    ),

    "fragment_bin_width": FRAGMENT_BIN_WIDTH,

    "neutral_loss_bin_width": LOSS_BIN_WIDTH,

    "fragment_bins": N_FRAGMENT_BINS,

    "neutral_loss_bins": N_LOSS_BINS,

    "occupied_fragment_bins": int(
        np.count_nonzero(fragment_frequency)
    ),

    "occupied_neutral_loss_bins": int(
        np.count_nonzero(loss_frequency)
    ),

    "compact_spectral_descriptors": len(
        DESCRIPTOR_NAMES
    ),

    "combined_spectral_features": X_combined.shape[1],

    "feature_representations": len(feature_manifest),

    "total_feature_matrix_storage_MB": float(

        feature_manifest["file_size_MB"].sum()
    ),

    "code05_benchmark_endpoints": len(
        benchmark_manifest
    ),

    "feature_ready_benchmark_endpoints": len(
        feature_ready_benchmark
    ),

    "feature_ready_regression_endpoints": len(
        regression_ready
    ),

    "feature_ready_primary_classification_assays": len(
        primary_classification_ready
    ),

    "feature_ready_secondary_classification_assays": len(
        secondary_classification_ready
    ),

    "original_benchmark_splits": len(
        split_feature_status
    ),

    "feature_ready_benchmark_splits": int(

        split_feature_status[
            "feature_coverage_ready"
        ].sum()
    ),

    "benchmark_splits_requiring_review": len(
        affected_splits
    ),

    "median_spectra_per_chemical_group": float(

        chemical_inventory["n_spectra"].median()
    ),

    "maximum_spectra_per_chemical_group": int(

        chemical_inventory["n_spectra"].max()
    ),

    "chemical_balanced_weights_generated": True,

    "original_partition_assignments_preserved": True,

    "original_experimental_targets_preserved": True,

    "molecular_structure_predictive_features": False,

    "SIRIUS_fingerprints_used": False,

    "global_feature_selection_performed": False,

    "global_feature_scaling_performed": False,

    "new_database_downloads": False,

    "model_training_performed": False,

    "experimental_documentation_review_completed": False,

    "feature_integrity_verified": True,

    "manifest_column_conflicts_resolved": True,

    "all_expected_outputs_preserved": (
        all_expected_outputs_preserved
    ),

    "technical_model_inputs_ready": (
        all_expected_outputs_preserved
    ),

    "diagnostic_figures_completed": False,

    "runtime_minutes": round(

        (time.time() - START_TIME) / 60,

        2
    )
}

SUMMARY_FILE = (

    REPORT_DIR

    / "11_FINAL_CODE_06_SUMMARY.json"
)


def persist_summary():

    save_json(

        summary,

        SUMMARY_FILE
    )

    save_csv(

        [

            {

                "parameter": key,

                "value": value
            }

            for key, value in summary.items()
        ],

        REPORT_DIR

        / "11_FINAL_CODE_06_SUMMARY.csv"
    )


persist_summary()

# =============================================================================
# 25. SAVE CODE 7 INPUT CONFIGURATION
# =============================================================================
#
# SAVED BEFORE DIAGNOSTIC PLOTTING.
# =============================================================================

section("SAVING CODE 7 INPUT CONFIGURATION")

configuration = {

    "run_id": RUN_ID,

    "code_version": "6_corrected",

    "code05_run_id": cfg05["run_id"],

    "development_directory": str(ROOT),

    "feature_directory": str(FEATURE_DIR),

    "report_directory": str(REPORT_DIR),

    "feature_matrix_directory": str(MATRIX_DIR),

    "feature_row_registry": str(
        FEATURE_REGISTRY_FILE
    ),

    "feature_manifest": str(
        FEATURE_MANIFEST_FILE
    ),

    "endpoint_spectral_linkage_manifest": str(
        ENDPOINT_LINKAGE_MANIFEST_FILE
    ),

    "endpoint_spectral_linkage_directory": str(
        LINKAGE_DIR
    ),

    "feature_ready_benchmark_manifest": str(
        FEATURE_READY_BENCHMARK_FILE
    ),

    "regression_feature_ready_manifest": str(
        REGRESSION_READY_FILE
    ),

    "primary_classification_feature_ready_manifest": str(
        PRIMARY_CLASSIFICATION_READY_FILE
    ),

    "secondary_classification_feature_ready_manifest": str(
        SECONDARY_CLASSIFICATION_READY_FILE
    ),

    "split_feature_readiness_manifest": str(
        SPLIT_READINESS_FILE
    ),

    "original_code05_group_splits": str(
        GROUP_SPLIT_FILE
    ),

    "original_code05_split_manifest": str(
        SPLIT_MANIFEST_FILE
    ),

    "original_code05_targets": str(
        TARGET_FILE
    ),

    "chemical_distance_to_training": cfg05.get(
        "chemical_distance_to_training"
    ),

    "global_spectrum_weights": str(
        GLOBAL_WEIGHTS_FILE
    ),

    "preprocessed_peak_arrays": str(
        processed_peak_path
    ),

    "preprocessing_configuration": str(
        PREPROCESSING_CONFIG_FILE
    ),

    "model_input_loader": str(
        loader_path
    ),

    "final_summary": str(
        SUMMARY_FILE
    ),

    "feature_integrity_verified": True,

    "all_expected_outputs_preserved": (
        all_expected_outputs_preserved
    ),

    "technical_model_inputs_ready": (
        all_expected_outputs_preserved
    ),

    "experimental_documentation_review_pending": True,

    "model_training_performed": False
}

RUN_CONFIGURATION_FILE = (

    REPORT_DIR

    / "12_CODE_06_CONFIGURATION.json"
)

save_json(

    configuration,

    RUN_CONFIGURATION_FILE
)

# Only publish the latest configuration when the
# full expected benchmark is successfully preserved.

if all_expected_outputs_preserved:

    save_json(

        configuration,

        INVENTORY

        / "LATEST_CODE_06_CONFIGURATION.json"
    )

    save_json(

        summary,

        INVENTORY

        / "LATEST_CODE_06_SUMMARY.json"
    )

    log("Code 7 input configuration: SAVED")

else:

    log(

        "WARNING: Expected benchmark counts were not "

        "fully preserved. Latest configuration not updated."
    )

# =============================================================================
# 26. PUBLICATION-QUALITY DIAGNOSTIC FIGURES
# =============================================================================
#
# Plotting is now isolated from the core workflow.
# Each figure is generated independently.
# A failed figure cannot prevent configuration saving.
# =============================================================================

section("GENERATING SPECTRAL DIAGNOSTIC FIGURES")

plt.rcParams.update({

    "font.family": "DejaVu Sans",

    "font.size": 11,

    "axes.labelsize": 12,

    "axes.titlesize": 13,

    "xtick.labelsize": 10,

    "ytick.labelsize": 10,

    "pdf.fonttype": 42,

    "ps.fonttype": 42
})

figure_status = []


def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(

        FIGURE_DIR / f"{filename}.pdf",

        bbox_inches="tight"
    )

    fig.savefig(

        FIGURE_DIR / f"{filename}.png",

        dpi=600,

        bbox_inches="tight"
    )

    plt.close(fig)


def run_figure(filename, plotting_function):

    try:

        fig = plotting_function()

        save_figure(fig, filename)

        figure_status.append({

            "figure": filename,

            "status": "SUCCESS",

            "error": ""
        })

        log(f"Figure saved: {filename}")

    except Exception as error:

        plt.close("all")

        figure_status.append({

            "figure": filename,

            "status": "FAILED",

            "error": str(error)
        })

        log(

            f"NONCRITICAL FIGURE ERROR: "

            f"{filename}: {error}"
        )

        with open(

            REPORT_DIR / "FIGURE_ERRORS.txt",

            "a",

            encoding="utf-8"

        ) as f:

            f.write(

                filename

                + "\n"

                + traceback.format_exc()

                + "\n"
            )


def clean_axes(ax):

    ax.spines["top"].set_visible(False)

    ax.spines["right"].set_visible(False)


# -----------------------------------------------------------------------------
# Figure 1: Precursor m/z distribution
# -----------------------------------------------------------------------------

def plot_precursor_distribution():

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    common_bins = np.linspace(

        feature_rows["precursor_mz"].min(),

        feature_rows["precursor_mz"].max(),

        61
    )

    for mode, color in [

        ("positive", "#4477AA"),

        ("negative", "#CC6677")
    ]:

        subset = feature_rows.loc[

            feature_rows["ion_mode"] == mode,

            "precursor_mz"
        ]

        if len(subset):

            ax.hist(

                subset,

                bins=common_bins,

                alpha=0.60,

                color=color,

                label=f"{mode.capitalize()} (n={len(subset):,})"
            )

    ax.set_xlabel("Precursor m/z")

    ax.set_ylabel("Number of spectra")

    ax.legend(frameon=False)

    clean_axes(ax)

    return fig


run_figure(

    "FIGURE_01_PRECURSOR_MZ_DISTRIBUTION",

    plot_precursor_distribution
)

# -----------------------------------------------------------------------------
# Figure 2: Fragment peak counts
# -----------------------------------------------------------------------------

def plot_peak_counts():

    fig, ax = plt.subplots(
        figsize=(7.5, 5)
    )

    ax.hist(

        np.log10(
            feature_rows["n_valid_peaks"]
        ),

        bins=40,

        color="#4477AA",

        edgecolor="white"
    )

    ax.set_xlabel(
        "log10(Number of valid fragment peaks)"
    )

    ax.set_ylabel("Number of spectra")

    clean_axes(ax)

    return fig


run_figure(

    "FIGURE_02_FRAGMENT_PEAK_COUNTS",

    plot_peak_counts
)

# -----------------------------------------------------------------------------
# Figure 3: Spectra per chemical
# -----------------------------------------------------------------------------

def plot_spectra_per_chemical():

    fig, ax = plt.subplots(
        figsize=(7.5, 5)
    )

    ax.hist(

        np.log10(
            chemical_inventory["n_spectra"]
        ),

        bins=35,

        color="#228833",

        edgecolor="white"
    )

    ax.set_xlabel(
        "log10(Number of spectra per chemical group)"
    )

    ax.set_ylabel(
        "Number of independent chemical groups"
    )

    clean_axes(ax)

    return fig


run_figure(

    "FIGURE_03_SPECTRA_PER_CHEMICAL",

    plot_spectra_per_chemical
)

# -----------------------------------------------------------------------------
# Figure 4: Fragment feature prevalence
# -----------------------------------------------------------------------------

def plot_fragment_prevalence():

    fig, ax = plt.subplots(
        figsize=(9, 4.5)
    )

    ax.plot(

        fragment_diagnostics[
            "lower_mz_inclusive"
        ],

        100 * fragment_diagnostics[
            "spectral_prevalence"
        ],

        color="#4477AA",

        linewidth=0.8
    )

    ax.set_xlabel("Fragment m/z bin")

    ax.set_ylabel("Spectral prevalence (%)")

    clean_axes(ax)

    return fig


run_figure(

    "FIGURE_04_FRAGMENT_FEATURE_PREVALENCE",

    plot_fragment_prevalence
)

# -----------------------------------------------------------------------------
# Figure 5: Neutral-loss feature prevalence
# -----------------------------------------------------------------------------

def plot_neutral_loss_prevalence():

    fig, ax = plt.subplots(
        figsize=(9, 4.5)
    )

    ax.plot(

        loss_diagnostics[
            "lower_difference_inclusive"
        ],

        100 * loss_diagnostics[
            "spectral_prevalence"
        ],

        color="#AA3377",

        linewidth=0.8
    )

    ax.set_xlabel(
        "Precursor-fragment m/z difference"
    )

    ax.set_ylabel(
        "Spectral prevalence (%)"
    )

    clean_axes(ax)

    return fig


run_figure(

    "FIGURE_05_NEUTRAL_LOSS_FEATURE_PREVALENCE",

    plot_neutral_loss_prevalence
)

# -----------------------------------------------------------------------------
# Figure 6: Feature matrix dimensionality
# -----------------------------------------------------------------------------

def plot_feature_dimensions():

    fig, ax = plt.subplots(
        figsize=(9, 5.5)
    )

    labels = [

        "Precursor",

        "Fragment binary",

        "Fragment intensity",

        "Neutral-loss binary",

        "Spectral descriptors",

        "Combined",

        "Neutral-loss intensity"
    ]

    bars = ax.barh(

        labels,

        feature_manifest["n_features"],

        color="#4477AA"
    )

    for bar, value in zip(

        bars,

        feature_manifest["n_features"]
    ):

        ax.text(

            value + 25,

            bar.get_y() + bar.get_height()/2,

            f"{int(value):,}",

            va="center"
        )

    ax.set_xlabel(
        "Number of spectral features"
    )

    ax.set_xlim(

        0,

        feature_manifest["n_features"].max()
        * 1.18
    )

    ax.invert_yaxis()

    clean_axes(ax)

    return fig


run_figure(

    "FIGURE_06_FEATURE_REPRESENTATION_DIMENSIONS",

    plot_feature_dimensions
)

# -----------------------------------------------------------------------------
# Figure 7: Endpoint spectral availability
# -----------------------------------------------------------------------------
#
# CORRECTED:
# Use the authoritative endpoint linkage manifest.
# No dependency on overlapping merged columns.
# -----------------------------------------------------------------------------

def plot_endpoint_availability():

    fig, ax = plt.subplots(
        figsize=(8, 5.5)
    )

    classification_inventory = (

        endpoint_linkage_manifest.loc[

            endpoint_linkage_manifest["task"]

            == "classification"

        ].copy()
    )

    require_columns(

        classification_inventory,

        [

            "feature_available_chemical_groups",

            "n_spectra"
        ],

        "Figure 7 endpoint spectral inventory"
    )

    ax.scatter(

        classification_inventory[
            "feature_available_chemical_groups"
        ],

        classification_inventory[
            "n_spectra"
        ],

        s=22,

        alpha=0.60,

        color="#228833",

        edgecolors="none",

        label="Classification"
    )

    regression_inventory = (

        endpoint_linkage_manifest.loc[

            endpoint_linkage_manifest["task"]

            == "regression"

        ]
    )

    if len(regression_inventory):

        ax.scatter(

            regression_inventory[
                "feature_available_chemical_groups"
            ],

            regression_inventory[
                "n_spectra"
            ],

            s=70,

            marker="D",

            color="#CC6677",

            edgecolors="black",

            linewidths=0.5,

            label="Regression"
        )

    ax.set_xlabel(
        "Independent chemical groups"
    )

    ax.set_ylabel(
        "Experimental MS/MS spectra"
    )

    ax.legend(frameon=False)

    clean_axes(ax)

    return fig


run_figure(

    "FIGURE_07_ENDPOINT_SPECTRAL_AVAILABILITY",

    plot_endpoint_availability
)

# =============================================================================
# 27. UPDATE FINAL SUMMARY
# =============================================================================

section("UPDATING FINAL EXECUTION SUMMARY")

figure_status = pd.DataFrame(
    figure_status
)

save_csv(

    figure_status,

    AUDIT_DIR / "14_DIAGNOSTIC_FIGURE_STATUS.csv"
)

n_successful_figures = int(

    figure_status["status"].eq("SUCCESS").sum()
)

n_failed_figures = int(

    figure_status["status"].eq("FAILED").sum()
)

summary["diagnostic_figures_completed"] = (
    n_failed_figures == 0
)

summary["successful_diagnostic_figures"] = (
    n_successful_figures
)

summary["failed_diagnostic_figures"] = (
    n_failed_figures
)

summary["runtime_minutes"] = round(

    (time.time() - START_TIME) / 60,

    2
)

persist_summary()

configuration[
    "diagnostic_figures_completed"
] = summary["diagnostic_figures_completed"]

save_json(

    configuration,

    RUN_CONFIGURATION_FILE
)

if all_expected_outputs_preserved:

    save_json(

        configuration,

        INVENTORY

        / "LATEST_CODE_06_CONFIGURATION.json"
    )

    save_json(

        summary,

        INVENTORY

        / "LATEST_CODE_06_SUMMARY.json"
    )

    # Verify saved latest configuration.

    latest_configuration = load_json(

        INVENTORY

        / "LATEST_CODE_06_CONFIGURATION.json"
    )

    assert latest_configuration["run_id"] == RUN_ID

    assert latest_configuration[
        "feature_integrity_verified"
    ]

    assert latest_configuration[
        "technical_model_inputs_ready"
    ]

    required_code07_paths = [

        "feature_row_registry",

        "feature_manifest",

        "endpoint_spectral_linkage_manifest",

        "feature_ready_benchmark_manifest",

        "regression_feature_ready_manifest",

        "primary_classification_feature_ready_manifest",

        "secondary_classification_feature_ready_manifest",

        "split_feature_readiness_manifest",

        "original_code05_group_splits",

        "original_code05_split_manifest",

        "original_code05_targets",

        "global_spectrum_weights",

        "preprocessed_peak_arrays",

        "preprocessing_configuration",

        "model_input_loader",

        "final_summary"
    ]

    for key in required_code07_paths:

        assert Path(
            latest_configuration[key]
        ).is_file(), key

    log("All required Code 7 input files verified.")

# =============================================================================
# 28. FINAL OUTPUT
# =============================================================================

section("CODE 6 FINAL SUMMARY")

for key, value in summary.items():

    log(f"{key}: {value}")

log("\nFINAL SPECTRAL FEATURE MATRICES:")

log(

    feature_manifest[[

        "representation_id",

        "n_spectra",

        "n_features",

        "matrix_density",

        "file_size_MB"

    ]].to_string(index=False)
)

log("\nREGRESSION FEATURE AVAILABILITY:")

log(

    regression_ready[[

        "dataset_id",

        "feature_available_chemical_groups",

        "n_spectra",

        "feature_ready_splits"

    ]].to_string(index=False)
)

log("\nFINAL BENCHMARK COUNTS:")

log(

    f"Feature-ready regression endpoints: "

    f"{len(regression_ready):,}"
)

log(

    f"Feature-ready primary classification assays: "

    f"{len(primary_classification_ready):,}"
)

log(

    f"Feature-ready secondary classification assays: "

    f"{len(secondary_classification_ready):,}"
)

log(

    f"Total feature-ready endpoints: "

    f"{len(feature_ready_benchmark):,}"
)

log(

    f"Feature-ready benchmark splits: "

    f"{split_feature_status['feature_coverage_ready'].sum():,}"
)

log(

    f"Spectra with generated features: "

    f"{N_FEATURE_SPECTRA:,}"
)

log(

    f"Successful diagnostic figures: "

    f"{n_successful_figures}/7"
)

log(

    f"Failed diagnostic figures: "

    f"{n_failed_figures}"
)

log(

    f"Runtime: "

    f"{(time.time() - START_TIME)/60:.2f} minutes"
)

log("\nOUTPUT LOCATIONS:")

log(f"Feature matrices: {MATRIX_DIR}")

log(f"Endpoint linkages: {LINKAGE_DIR}")

log(f"Reports: {REPORT_DIR}")

log(f"Figures: {FIGURE_DIR}")

log(f"Run configuration: {RUN_CONFIGURATION_FILE}")

# =============================================================================
# 29. PACKAGE REPORTS
# =============================================================================

section("PACKAGING FINAL REPORTS")

PERSISTENT_ZIP = (

    REPORT_DIR.parent

    / f"CODE_06_RESULTS_{RUN_ID}.zip"
)

log(f"Results ZIP: {PERSISTENT_ZIP}")

log("All outputs are saved in Google Drive.")

log("Automatic browser download disabled.")

if all_expected_outputs_preserved:

    log("\nSTATUS: CODE 6 COMPLETED SUCCESSFULLY")

    log("All seven feature representations verified.")

    log("All 32,192 modeling spectra preserved.")

    log("All 427 benchmark endpoints preserved.")

    log("All 4,270 benchmark partitions preserved.")

    log("Original experimental targets preserved.")

    log("Chemical-balanced spectrum weights verified.")

    log("No molecular structures used as predictive inputs.")

    log("No model training performed.")

    log("Code 7 input configuration successfully generated.")

    log(

        "Next step: Code 7 - Full Machine Learning Benchmark."
    )

else:

    log(

        "\nSTATUS: FEATURE GENERATION COMPLETED, "

        "BUT BENCHMARK COVERAGE REQUIRES REVIEW."
    )

if n_failed_figures:

    log(

        "NOTE: Diagnostic figure errors are recorded "

        "separately and do not invalidate verified matrices."
    )

with zipfile.ZipFile(

    PERSISTENT_ZIP,

    "w",

    compression=zipfile.ZIP_DEFLATED

) as archive:

    for path in REPORT_DIR.rglob("*"):

        if path.is_file():

            archive.write(

                path,

                arcname=str(
                    path.relative_to(REPORT_DIR)
                )
            )

with zipfile.ZipFile(

    PERSISTENT_ZIP,

    "r"

) as archive:

    assert archive.testzip() is None

if DOWNLOAD_REPORTS:

    from google.colab import files

    files.download(
        str(PERSISTENT_ZIP)
    )

gc.collect()
