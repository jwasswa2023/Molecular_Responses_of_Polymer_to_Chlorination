
# =============================================================================
# CODE 7 V5
# SIMPLIFIED LIGHTGBM TOXICITY MODEL DEVELOPMENT
# =============================================================================
#
# PURPOSE:
# Develop optimized LightGBM regression and classification models
# for application to polymer-derived experimental MS/MS spectra.
#
# DESIGN:
#   - LightGBM only
#   - F6 combined spectral representation only
#   - One chemical-grouped random split
#   - 70% training / 15% validation / 15% testing
#   - Randomized hyperparameter search
#   - 60 configurations per endpoint
#   - Chemical-balanced spectrum training
#   - Chemical-level performance evaluation
#   - Final deployment model saving
#   - Resumable endpoint-level checkpoints
#
# NO:
#   - Chemical-cluster benchmarking
#   - Multiple random seeds
#   - Multiple spectral representation benchmarking
#   - Multiple machine learning algorithms
#   - Dedicated uncertainty quantification
#
# =============================================================================

import os
import sys

# Limit native library worker pools before numerical imports.
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_var] = "2"
import gc
import json
import time
import hashlib
import warnings
import traceback
import subprocess
import importlib.util
import importlib.metadata

from pathlib import Path
from datetime import datetime

# =============================================================================
# 1. INSTALL REQUIRED PACKAGES
# =============================================================================

PACKAGES = {
    "numpy": "numpy",
    "pandas": "pandas",
    "scipy": "scipy",
    "sklearn": "scikit-learn",
    "lightgbm": "lightgbm",
    "joblib": "joblib",
    "pyarrow": "pyarrow",
    "matplotlib": "matplotlib",
    "psutil": "psutil"
}

for module, package in PACKAGES.items():

    if importlib.util.find_spec(module) is None:

        subprocess.check_call([
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            package
        ])

import numpy as np
import pandas as pd
import scipy.sparse as sp
import joblib
import psutil
import matplotlib.pyplot as plt

from lightgbm import LGBMRegressor, LGBMClassifier, early_stopping, log_evaluation

from sklearn.model_selection import (
    train_test_split,
    ParameterSampler
)

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
    average_precision_score,
    balanced_accuracy_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    brier_score_loss,
    log_loss
)

warnings.filterwarnings(
    "ignore",
    category=FutureWarning
)

warnings.filterwarnings(
    "ignore",
    message="X does not have valid feature names"
)

START_TIME = time.time()

# =============================================================================
# 2. GOOGLE DRIVE AND PROJECT DIRECTORIES
# =============================================================================

from google.colab import drive

from pathlib import Path as _DrivePath
if not _DrivePath("/content/drive/MyDrive").is_dir():
    drive.mount("/content/drive")
STUDY_DIR = Path(
    "/content/drive/MyDrive/Colab Notebooks/NEW PLASTIC STUDY"
)

TOX_DIR = STUDY_DIR / "TOXICITY_STUDY"

ROOT = (
    TOX_DIR
    / "SPECTRAL_TOXICITY_MODEL_DEVELOPMENT"
)

INVENTORY = ROOT / "00_DATA_INVENTORY"

# Separate directory: previous Code 7 results are preserved.

RUN_ID = "LIGHTGBM_TOXICITY_MODELS_V5_COLAB_STANDARD_RAM"

RESULT_DIR = (
    ROOT
    / "04_LIGHTGBM_MODEL_DEVELOPMENT"
    / RUN_ID
)

REPORT_DIR = (
    INVENTORY
    / "CODE_07_LIGHTGBM_MODEL_DEVELOPMENT"
    / RUN_ID
)

MODEL_DIR = RESULT_DIR / "FINAL_MODELS"

REG_MODEL_DIR = MODEL_DIR / "REGRESSION"

CLS_MODEL_DIR = MODEL_DIR / "CLASSIFICATION"

CHECKPOINT_DIR = RESULT_DIR / "CHECKPOINTS"

METRIC_DIR = RESULT_DIR / "METRICS"

TUNING_DIR = RESULT_DIR / "HYPERPARAMETER_TUNING"

PREDICTION_DIR = RESULT_DIR / "TEST_PREDICTIONS"

SPLIT_DIR = RESULT_DIR / "RANDOM_SPLITS"

FIGURE_DIR = REPORT_DIR / "FIGURES"

AUDIT_DIR = REPORT_DIR / "AUDITS"

for directory in [
    RESULT_DIR,
    REPORT_DIR,
    MODEL_DIR,
    REG_MODEL_DIR,
    CLS_MODEL_DIR,
    CHECKPOINT_DIR,
    METRIC_DIR,
    TUNING_DIR,
    PREDICTION_DIR,
    SPLIT_DIR,
    FIGURE_DIR,
    AUDIT_DIR
]:

    directory.mkdir(
        parents=True,
        exist_ok=True
    )

LOG_FILE = REPORT_DIR / "CODE_07_V5_EXECUTION_LOG.txt"

# =============================================================================
# 3. MODEL DEVELOPMENT SETTINGS
# =============================================================================

REPRESENTATION = "F6_COMBINED"

RANDOM_SEED = 42

TRAIN_FRACTION = 0.70

VALIDATION_FRACTION = 0.15

TEST_FRACTION = 0.15

N_ITER = 60
EARLY_STOPPING_ROUNDS = 30

CPU_THREADS = 2  # Fixed across standard-RAM Colab sessions.
HISTOGRAM_POOL_MB = 128
MIN_AVAILABLE_RAM_GB = 1.0

EXPECTED_REGRESSION = 2

EXPECTED_CLASSIFICATION = 413

EXPECTED_TOTAL = (
    EXPECTED_REGRESSION
    + EXPECTED_CLASSIFICATION
)

RESUME = True

SAVE_ALL_MODELS = True

# Default: save the exact independently evaluated model.
# Optional all-data refit is not independently tested.

REFIT_ON_ALL_DATA = False

# Initial exploratory model screening.
# These are operational criteria, not universal toxicity-model standards.

REGRESSION_MIN_R2 = 0.30

REGRESSION_MIN_RMSE_IMPROVEMENT = 0.10

CLASSIFICATION_MIN_AUROC = 0.70

CLASSIFICATION_MIN_AUPRC_SKILL = 0.10

CLASSIFICATION_MIN_BALANCED_ACCURACY = 0.60

MIN_TEST_GROUPS = 10

MIN_CLASS_GROUPS_PER_PARTITION = 2

# =============================================================================
# 4. USER-SPECIFIED HYPERPARAMETER SEARCH SPACE
# =============================================================================

PARAM_GRID = {
    "n_estimators": [
        150, 300, 600, 1000
    ],

    "learning_rate": [
        0.01, 0.03, 0.05, 0.1
    ],

    "num_leaves": [
        7, 15, 31, 63
    ],

    "max_depth": [
        -1, 4, 6, 10
    ],

    "min_child_samples": [
        5, 10, 20, 40
    ],

    "subsample": [
        0.7, 0.9, 1.0
    ],

    "subsample_freq": [
        1
    ],

    "colsample_bytree": [
        0.7, 0.9, 1.0
    ],

    "reg_lambda": [
        0.0, 1.0, 5.0, 20.0
    ],

    "reg_alpha": [
        0.0, 0.1, 1.0
    ]
}

TOTAL_GRID_COMBINATIONS = int(
    np.prod([
        len(values)
        for values in PARAM_GRID.values()
    ])
)

# =============================================================================
# 5. GENERAL UTILITIES
# =============================================================================

def log(message=""):

    message = str(message)

    print(
        message,
        flush=True
    )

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


def json_safe(value):

    if isinstance(value, dict):

        return {
            str(k): json_safe(v)
            for k, v in value.items()
        }

    if isinstance(value, (list, tuple)):

        return [
            json_safe(v)
            for v in value
        ]

    if isinstance(value, np.ndarray):

        return json_safe(
            value.tolist()
        )

    if isinstance(value, np.generic):

        return json_safe(
            value.item()
        )

    if isinstance(value, Path):

        return str(value)

    if isinstance(value, float):

        return (
            value
            if np.isfinite(value)
            else None
        )

    return value


def save_json(data, path):

    path = Path(path)

    temporary = Path(
        str(path) + ".tmp"
    )

    with open(
        temporary,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            json_safe(data),
            f,
            indent=2,
            allow_nan=False
        )

    os.replace(
        temporary,
        path
    )


def load_json(path):

    with open(
        path,
        encoding="utf-8"
    ) as f:

        return json.load(f)


def save_csv(data, path):

    if not isinstance(
        data,
        pd.DataFrame
    ):

        data = pd.DataFrame(data)

    path = Path(path)

    temporary = Path(
        str(path) + ".tmp"
    )

    data.to_csv(
        temporary,
        index=False
    )

    os.replace(
        temporary,
        path
    )


def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def stable_hash(data):

    text = json.dumps(
        json_safe(data),
        sort_keys=True
    )

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def require_columns(
    frame,
    columns,
    context
):

    missing = (
        set(columns)
        - set(frame.columns)
    )

    if missing:

        raise RuntimeError(
            f"Missing columns in {context}: {missing}\n"
            f"Available columns: {frame.columns.tolist()}"
        )


def normalize_bool(value):

    return str(value).strip().lower() in {
        "true",
        "1",
        "yes"
    }


section(
    "CODE 7 V5: SIMPLIFIED LIGHTGBM MODEL DEVELOPMENT"
)

log(f"Run ID: {RUN_ID}")

log(f"Representation: {REPRESENTATION}")

log("Splitting: chemical-grouped random only")

log(f"Random seed: {RANDOM_SEED}")

log(f"CPU threads: {CPU_THREADS}")
log(f"Available RAM: {psutil.virtual_memory().available / 1024**3:.2f} GB")
log("Standard-RAM mode: sparse matrices, sequential trials")

log(f"Hyperparameter trials per endpoint: {N_ITER}")

log(
    f"Total possible parameter combinations: "
    f"{TOTAL_GRID_COMBINATIONS:,}"
)

log("GPU required: NO")

log("Chemical-cluster benchmarking: NO")

log("Multiple-seed benchmarking: NO")

# =============================================================================
# 6. LOAD VERIFIED CODE 6 OUTPUTS
# =============================================================================

section("LOADING VERIFIED CODE 6 OUTPUTS")

CODE06_CONFIG_FILE = (
    INVENTORY
    / "LATEST_CODE_06_CONFIGURATION.json"
)

if not CODE06_CONFIG_FILE.is_file():

    raise FileNotFoundError(
        CODE06_CONFIG_FILE
    )

cfg06 = load_json(
    CODE06_CONFIG_FILE
)

OLD_ROOT = Path(
    cfg06.get(
        "development_directory",
        str(ROOT)
    )
)


def resolve_path(value):

    path = Path(value)

    if path.exists():

        return path

    try:

        relative = path.relative_to(
            OLD_ROOT
        )

        relocated = ROOT / relative

        if relocated.exists():

            return relocated

    except ValueError:

        pass

    raise FileNotFoundError(path)


def cfg_path(key):

    if key not in cfg06:

        raise KeyError(
            f"Missing Code 6 configuration key: {key}"
        )

    return resolve_path(
        cfg06[key]
    )


FEATURE_MANIFEST_FILE = cfg_path(
    "feature_manifest"
)

FEATURE_REGISTRY_FILE = cfg_path(
    "feature_row_registry"
)

BENCHMARK_MANIFEST_FILE = cfg_path(
    "feature_ready_benchmark_manifest"
)

PREPROCESSING_CONFIG_FILE = cfg_path(
    "preprocessing_configuration"
)

PREPROCESSING_CONFIG = load_json(
    PREPROCESSING_CONFIG_FILE
)

feature_manifest = pd.read_csv(
    FEATURE_MANIFEST_FILE
)

feature_registry = pd.read_csv(
    FEATURE_REGISTRY_FILE
)

benchmark_manifest = pd.read_csv(
    BENCHMARK_MANIFEST_FILE
)

require_columns(
    feature_registry,
    [
        "feature_row",
        "spectrum_id",
        "inchikey",
        "chemical_group"
    ],
    "Code 6 feature registry"
)

require_columns(
    benchmark_manifest,
    [
        "dataset_id",
        "task",
        "spectral_linkage_file"
    ],
    "Code 6 benchmark manifest"
)

feature_registry = (
    feature_registry
    .sort_values("feature_row")
    .reset_index(drop=True)
)

assert len(feature_registry) == 32192

assert not feature_registry[
    "spectrum_id"
].duplicated().any()

assert np.array_equal(
    feature_registry["feature_row"].to_numpy(),
    np.arange(len(feature_registry))
)

log(
    f"Verified spectral rows: "
    f"{len(feature_registry):,}"
)

log(
    f"Independent chemical groups: "
    f"{feature_registry['chemical_group'].nunique():,}"
)

# =============================================================================
# 7. SELECT TOXICITY ENDPOINTS
# =============================================================================

section("SELECTING TOXICITY ENDPOINTS")

benchmark_manifest["task"] = (
    benchmark_manifest["task"]
    .astype(str)
    .str.lower()
)

selected_endpoints = (
    benchmark_manifest.loc[
        benchmark_manifest["task"].eq(
            "regression"
        )
        |
        (
            benchmark_manifest["task"].eq(
                "classification"
            )
            &
            benchmark_manifest["dataset_id"]
            .astype(str)
            .str.startswith("CLS_MC_HITC_")
        )
    ].copy()
)

selected_endpoints["priority"] = np.where(
    selected_endpoints["task"].eq("regression"),
    0,
    1
)

selected_endpoints = (
    selected_endpoints
    .sort_values([
        "priority",
        "dataset_id"
    ])
    .reset_index(drop=True)
)

assert not selected_endpoints[
    "dataset_id"
].duplicated().any()

n_regression = int(
    selected_endpoints["task"]
    .eq("regression")
    .sum()
)

n_classification = int(
    selected_endpoints["task"]
    .eq("classification")
    .sum()
)

assert n_regression == EXPECTED_REGRESSION

assert n_classification == EXPECTED_CLASSIFICATION

assert len(selected_endpoints) == EXPECTED_TOTAL

PLANNED_TUNING_TRIALS = (
    len(selected_endpoints)
    * N_ITER
)

save_csv(
    selected_endpoints,
    REPORT_DIR / "01_SELECTED_ENDPOINTS.csv"
)

log(f"Regression endpoints: {n_regression}")

log(
    f"Classification endpoints: "
    f"{n_classification}"
)

log(
    f"Total endpoints: "
    f"{len(selected_endpoints)}"
)

log(
    f"Planned hyperparameter trials: "
    f"{PLANNED_TUNING_TRIALS:,}"
)

# =============================================================================
# 8. LOAD F6 COMBINED SPECTRAL FEATURES ONLY
# =============================================================================

section("LOADING F6 COMBINED SPECTRAL FEATURES")

require_columns(
    feature_manifest,
    [
        "representation_id",
        "matrix_file",
        "feature_names_file",
        "n_features"
    ],
    "Feature manifest"
)

feature_record = feature_manifest.loc[
    feature_manifest["representation_id"]
    .eq(REPRESENTATION)
]

assert len(feature_record) == 1

feature_record = feature_record.iloc[0]

MATRIX_FILE = resolve_path(
    feature_record["matrix_file"]
)

FEATURE_NAMES_FILE = resolve_path(
    feature_record["feature_names_file"]
)

if MATRIX_FILE.suffix.lower() == ".npz":

    FEATURE_MATRIX = (
        sp.load_npz(MATRIX_FILE)
        .tocsr()
        .astype(np.float32, copy=False)
    )

    assert np.isfinite(
        FEATURE_MATRIX.data
    ).all()

elif MATRIX_FILE.suffix.lower() == ".npy":

    FEATURE_MATRIX = np.load(
        MATRIX_FILE,
        allow_pickle=False
    ).astype(np.float32, copy=False)

    assert np.isfinite(
        FEATURE_MATRIX
    ).all()

else:

    raise ValueError(
        f"Unsupported matrix file: {MATRIX_FILE}"
    )

names_table = pd.read_csv(
    FEATURE_NAMES_FILE
)

possible_name_columns = [
    "feature_name",
    "feature",
    "name",
    "Feature",
    "Feature_Name"
]

name_column = next(
    (
        column
        for column in possible_name_columns
        if column in names_table.columns
    ),
    None
)

if name_column is None:

    raise RuntimeError(
        "Could not identify feature-name column. "
        f"Available columns: {names_table.columns.tolist()}"
    )

FEATURE_NAMES = (
    names_table[name_column]
    .astype(str)
    .tolist()
)

assert (
    FEATURE_MATRIX.shape[0]
    == len(feature_registry)
)

assert (
    FEATURE_MATRIX.shape[1]
    == len(FEATURE_NAMES)
)

assert (
    FEATURE_MATRIX.shape[1]
    == int(feature_record["n_features"])
)

assert len(set(FEATURE_NAMES)) == len(FEATURE_NAMES)

MATRIX_HASH = sha256_file(
    MATRIX_FILE
)

if (
    "SHA256" in feature_record.index
    and pd.notna(feature_record["SHA256"])
):

    assert MATRIX_HASH == str(
        feature_record["SHA256"]
    )

log(
    f"F6 matrix shape: "
    f"{FEATURE_MATRIX.shape}"
)

log(
    f"Feature-name column: "
    f"{name_column}"
)

log(
    f"Number of original features: "
    f"{len(FEATURE_NAMES):,}"
)

log("Other representations are not loaded.")

# =============================================================================
# 9. GENERATE RANDOMIZED HYPERPARAMETER CONFIGURATIONS
# =============================================================================

section("GENERATING HYPERPARAMETER CONFIGURATIONS")

PARAMETER_CONFIGURATIONS = list(
    ParameterSampler(
        PARAM_GRID,
        n_iter=N_ITER,
        random_state=RANDOM_SEED
    )
)

PARAMETER_CONFIGURATIONS = [
    json_safe(parameters)
    for parameters in PARAMETER_CONFIGURATIONS
]

assert len(
    PARAMETER_CONFIGURATIONS
) == N_ITER

assert len({
    stable_hash(parameters)
    for parameters in PARAMETER_CONFIGURATIONS
}) == N_ITER

parameter_table = pd.DataFrame(
    PARAMETER_CONFIGURATIONS
)

parameter_table.insert(
    0,
    "trial",
    np.arange(1, N_ITER + 1)
)

save_csv(
    parameter_table,
    TUNING_DIR / "RANDOMIZED_PARAMETER_CONFIGURATIONS.csv"
)

save_json(
    PARAM_GRID,
    TUNING_DIR / "HYPERPARAMETER_SEARCH_SPACE.json"
)

log(
    f"Unique parameter configurations: "
    f"{len(PARAMETER_CONFIGURATIONS)}"
)

# =============================================================================
# 10. REPRODUCIBILITY AND RESUME SETTINGS
# =============================================================================

SOFTWARE_VERSIONS = {
    package: importlib.metadata.version(package)
    for package in [
        "numpy",
        "pandas",
        "scipy",
        "scikit-learn",
        "lightgbm",
        "joblib",
        "pyarrow"
    ]
}

SETTINGS = {
    "code_version": "7_V5_STANDARD_RAM",
    "run_id": RUN_ID,
    "code06_run_id": cfg06.get("run_id"),
    "representation": REPRESENTATION,
    "random_seed": RANDOM_SEED,
    "train_fraction": TRAIN_FRACTION,
    "validation_fraction": VALIDATION_FRACTION,
    "test_fraction": TEST_FRACTION,
    "n_iter": N_ITER,
    "early_stopping_rounds": EARLY_STOPPING_ROUNDS,
    "early_stopping_metric": "chemical_level_RMSE_or_AUPRC",
    "param_grid": PARAM_GRID,
    "sampled_configurations": PARAMETER_CONFIGURATIONS,
    "cpu_threads": CPU_THREADS,
    "histogram_pool_MB": HISTOGRAM_POOL_MB,
    "save_all_models": SAVE_ALL_MODELS,
    "refit_on_all_data": REFIT_ON_ALL_DATA,
    "regression_min_R2": REGRESSION_MIN_R2,
    "regression_min_RMSE_improvement":
        REGRESSION_MIN_RMSE_IMPROVEMENT,
    "classification_min_AUROC":
        CLASSIFICATION_MIN_AUROC,
    "classification_min_AUPRC_skill":
        CLASSIFICATION_MIN_AUPRC_SKILL,
    "classification_min_balanced_accuracy":
        CLASSIFICATION_MIN_BALANCED_ACCURACY,
    "minimum_test_groups": MIN_TEST_GROUPS,
    "minimum_class_groups_per_partition":
        MIN_CLASS_GROUPS_PER_PARTITION,
    "feature_matrix_SHA256": MATRIX_HASH,
    "feature_names_SHA256":
        sha256_file(FEATURE_NAMES_FILE),
    "feature_registry_SHA256":
        sha256_file(FEATURE_REGISTRY_FILE),
    "benchmark_manifest_SHA256":
        sha256_file(BENCHMARK_MANIFEST_FILE),
    "preprocessing_SHA256":
        sha256_file(PREPROCESSING_CONFIG_FILE),
    "software_versions": SOFTWARE_VERSIONS
}

SETTINGS_HASH = stable_hash(
    SETTINGS
)

SETTINGS_FILE = (
    REPORT_DIR
    / "MODEL_DEVELOPMENT_SETTINGS.json"
)

if SETTINGS_FILE.exists():

    previous_settings = load_json(
        SETTINGS_FILE
    )

    if (
        previous_settings["settings_hash"]
        != SETTINGS_HASH
    ):

        old = previous_settings.get("settings", {})
        changed = [k for k in sorted(set(old) | set(SETTINGS)) if old.get(k) != SETTINGS.get(k)]
        log(f"Changed settings: {changed}")
        raise RuntimeError(
            "Existing run settings have changed. "
            "Restore the original settings or use "
            "a new RUN_ID."
        )

else:

    save_json(
        {
            "settings_hash": SETTINGS_HASH,
            "settings": SETTINGS
        },
        SETTINGS_FILE
    )

# =============================================================================
# 11. LOAD AND VERIFY ENDPOINT DATA
# =============================================================================

def load_endpoint_data(endpoint):

    dataset_id = endpoint["dataset_id"]

    path = resolve_path(
        endpoint["spectral_linkage_file"]
    )

    if path.suffix.lower() == ".parquet":

        data = pd.read_parquet(path)

    else:

        data = pd.read_csv(path)

    require_columns(
        data,
        [
            "feature_row",
            "spectrum_id",
            "inchikey",
            "chemical_group",
            "target"
        ],
        dataset_id
    )

    data = (
        data
        .sort_values("feature_row")
        .reset_index(drop=True)
    )

    data["feature_row"] = pd.to_numeric(
        data["feature_row"],
        errors="raise"
    ).astype(int)

    data["target"] = pd.to_numeric(
        data["target"],
        errors="raise"
    )

    assert np.isfinite(
        data["target"]
    ).all()

    assert not data[
        "spectrum_id"
    ].duplicated().any()

    assert data[
        "chemical_group"
    ].notna().all()

    indices = data[
        "feature_row"
    ].to_numpy()

    assert indices.min() >= 0

    assert indices.max() < len(
        feature_registry
    )

    reference = feature_registry.iloc[
        indices
    ]

    for column in [
        "spectrum_id",
        "inchikey",
        "chemical_group"
    ]:

        assert np.array_equal(
            reference[column]
            .astype(str)
            .to_numpy(),

            data[column]
            .astype(str)
            .to_numpy()
        ), f"Feature linkage mismatch: {column}"

    assert (
        data.groupby("chemical_group")["target"]
        .nunique()
        .le(1)
        .all()
    )

    if endpoint["task"] == "classification":

        assert set(
            data["target"].unique()
        ) == {0, 1}

    return data


def get_group_targets(data):

    groups = data.groupby(
        "chemical_group"
    )["target"]

    assert groups.nunique().le(1).all()

    return groups.first().sort_index()

# =============================================================================
# 12. ONE CHEMICAL-GROUPED RANDOM SPLIT
# =============================================================================

def create_random_split(
    data,
    task,
    dataset_id
):

    group_targets = get_group_targets(
        data
    )

    groups = (
        group_targets.index
        .to_numpy()
    )

    targets = (
        group_targets
        .to_numpy()
    )

    stratify = (
        targets
        if task == "classification"
        else None
    )

    # First split:
    # 70% training and 30% temporary holdout.

    train_groups, holdout_groups = (
        train_test_split(
            groups,
            test_size=(
                VALIDATION_FRACTION
                + TEST_FRACTION
            ),
            random_state=RANDOM_SEED,
            shuffle=True,
            stratify=stratify
        )
    )

    holdout_targets = (
        group_targets
        .loc[holdout_groups]
        .to_numpy()
    )

    holdout_stratify = (
        holdout_targets
        if task == "classification"
        else None
    )

    # Second split:
    # Divide holdout into validation and test.

    validation_groups, test_groups = (
        train_test_split(
            holdout_groups,
            test_size=(
                TEST_FRACTION
                /
                (
                    VALIDATION_FRACTION
                    + TEST_FRACTION
                )
            ),
            random_state=RANDOM_SEED,
            shuffle=True,
            stratify=holdout_stratify
        )
    )

    group_sets = {
        "train": set(train_groups),
        "validation": set(validation_groups),
        "test": set(test_groups)
    }

    # Verify that the same chemical cannot occur
    # in different partitions.

    assert not (
        group_sets["train"]
        & group_sets["validation"]
    )

    assert not (
        group_sets["train"]
        & group_sets["test"]
    )

    assert not (
        group_sets["validation"]
        & group_sets["test"]
    )

    assert (
        set.union(*group_sets.values())
        == set(groups)
    )

    partitions = {}

    split_records = []

    for partition, partition_groups in (
        group_sets.items()
    ):

        subset = data.loc[
            data["chemical_group"]
            .isin(partition_groups)
        ].copy()

        subset = subset.reset_index(
            drop=True
        )

        assert len(subset) > 0

        assert (
            set(subset["chemical_group"])
            == partition_groups
        )

        subset_targets = get_group_targets(
            subset
        )

        if task == "classification":

            counts = (
                subset_targets
                .value_counts()
            )

            assert set(counts.index) == {0, 1}

            assert (
                counts.min()
                >= MIN_CLASS_GROUPS_PER_PARTITION
            )

        partitions[partition] = subset

        for chemical_group in sorted(
            partition_groups
        ):

            split_records.append({
                "dataset_id": dataset_id,
                "chemical_group": chemical_group,
                "target": group_targets.loc[
                    chemical_group
                ],
                "partition": partition,
                "split_type": "random_grouped",
                "seed": RANDOM_SEED
            })

    assert len(
        group_sets["test"]
    ) >= MIN_TEST_GROUPS

    assert sum(
        len(frame)
        for frame in partitions.values()
    ) == len(data)

    # Additional spectrum-level leakage verification.

    spectrum_sets = {
        partition: set(frame["spectrum_id"])
        for partition, frame in partitions.items()
    }

    assert not (
        spectrum_sets["train"]
        & spectrum_sets["validation"]
    )

    assert not (
        spectrum_sets["train"]
        & spectrum_sets["test"]
    )

    assert not (
        spectrum_sets["validation"]
        & spectrum_sets["test"]
    )

    split_table = pd.DataFrame(
        split_records
    )

    assert not split_table[
        "chemical_group"
    ].duplicated().any()

    return partitions, split_table

# =============================================================================
# 13. CHEMICAL-BALANCED SAMPLE WEIGHTS
# =============================================================================

def calculate_sample_weights(data):

    spectra_per_group = (
        data.groupby("chemical_group")["spectrum_id"]
        .transform("size")
        .to_numpy(dtype=np.float64)
    )

    weights = (
        1.0 / spectra_per_group
    )

    weight_check = pd.DataFrame({
        "chemical_group":
            data["chemical_group"].to_numpy(),
        "weight": weights
    })

    assert np.allclose(
        weight_check.groupby(
            "chemical_group"
        )["weight"].sum(),
        1.0
    )

    # Normalize mean sample weight to one.

    weights /= weights.mean()

    return weights.astype(
        np.float32
    )

# =============================================================================
# 14. TRAINING-ONLY CONSTANT FEATURE REMOVAL
# =============================================================================

def extract_features(data):

    rows = data[
        "feature_row"
    ].to_numpy(dtype=int)

    return FEATURE_MATRIX[rows]


def select_nonconstant_features(X):

    if sp.issparse(X):

        X64 = X.astype(
            np.float64
        )

        mean = np.asarray(
            X64.mean(axis=0)
        ).ravel()

        mean_squared = np.asarray(
            X64.power(2).mean(axis=0)
        ).ravel()

        variance = np.maximum(
            mean_squared - mean**2,
            0.0
        )

    else:

        variance = np.var(
            X,
            axis=0,
            dtype=np.float64
        )

    selected = np.flatnonzero(
        variance > 1e-12
    )

    if len(selected) == 0:

        raise RuntimeError(
            "No nonconstant spectral features."
        )

    return selected.astype(int)


def prepare_matrix(
    X,
    selected
):

    X = X[:, selected]

    if sp.issparse(X):

        return (
            X.tocsr()
            .astype(np.float32, copy=False)
        )

    return np.asarray(
        X,
        dtype=np.float32
    )

# =============================================================================
# 15. LIGHTGBM MODEL CONSTRUCTION
# =============================================================================

def build_model(
    task,
    parameters
):

    parameters = dict(
        parameters
    )

    # Avoid changing the user-specified search values.
    # LightGBM internally constrains tree growth
    # through max_depth and num_leaves.

    common = {
        **parameters,

        "random_state": RANDOM_SEED,

        "n_jobs": CPU_THREADS,

        "verbosity": -1,

        "deterministic": True,

        "force_col_wise": True,

        "device_type": "cpu",

        "zero_as_missing": False,
        "histogram_pool_size": HISTOGRAM_POOL_MB
    }

    if task == "regression":

        return LGBMRegressor(
            objective="regression",
            **common
        )

    return LGBMClassifier(
        objective="binary",
        **common
    )


def predict_model(
    model,
    X,
    task
):

    if task == "regression":

        prediction = model.predict(X)

    else:

        positive_index = np.flatnonzero(
            np.asarray(model.classes_) == 1
        )

        assert len(
            positive_index
        ) == 1

        prediction = (
            model.predict_proba(X)
            [:, positive_index[0]]
        )

    prediction = np.asarray(
        prediction,
        dtype=np.float64
    ).reshape(-1)

    assert np.isfinite(
        prediction
    ).all()

    return prediction

# =============================================================================
# 16. CHEMICAL-LEVEL PREDICTION AGGREGATION
# =============================================================================

def aggregate_predictions(
    data,
    prediction
):

    frame = data[
        [
            "chemical_group",
            "target",
            "spectrum_id"
        ]
    ].copy()

    frame["prediction"] = prediction

    result = (
        frame.groupby("chemical_group")
        .agg(
            target=("target", "first"),

            prediction=(
                "prediction",
                "mean"
            ),

            prediction_SD=(
                "prediction",
                "std"
            ),

            n_spectra=(
                "spectrum_id",
                "size"
            )
        )
        .reset_index()
    )

    return result

# =============================================================================
# 17. PERFORMANCE METRICS
# =============================================================================

def calculate_metrics(
    results,
    task,
    dummy_prediction,
    threshold=0.50
):

    y = results[
        "target"
    ].to_numpy()

    prediction = results[
        "prediction"
    ].to_numpy()

    dummy = np.full(
        len(y),
        dummy_prediction,
        dtype=np.float64
    )

    if task == "regression":

        rmse = np.sqrt(
            mean_squared_error(
                y,
                prediction
            )
        )

        dummy_rmse = np.sqrt(
            mean_squared_error(
                y,
                dummy
            )
        )

        return {
            "RMSE": float(rmse),

            "MAE": float(
                mean_absolute_error(
                    y,
                    prediction
                )
            ),

            "R2": (
                float(
                    r2_score(
                        y,
                        prediction
                    )
                )
                if np.var(y) > 0
                else np.nan
            ),

            "dummy_RMSE":
                float(dummy_rmse),

            "RMSE_relative_improvement": (
                float(
                    1 - rmse / dummy_rmse
                )
                if dummy_rmse > 0
                else np.nan
            ),

            "n_chemical_groups": len(y)
        }

    y = y.astype(int)

    assert set(
        np.unique(y)
    ) == {0, 1}

    predicted_class = (
        prediction >= threshold
    ).astype(int)

    prevalence = float(
        y.mean()
    )

    auprc = average_precision_score(
        y,
        prediction
    )

    return {
        "AUROC": float(
            roc_auc_score(
                y,
                prediction
            )
        ),

        "AUPRC": float(auprc),

        "positive_prevalence":
            prevalence,

        "AUPRC_skill": float(
            (auprc - prevalence)
            / (1 - prevalence)
        ),

        "AUPRC_fold_over_prevalence":
            float(auprc / prevalence),

        "accuracy": float(
            accuracy_score(
                y,
                predicted_class
            )
        ),

        "balanced_accuracy": float(
            balanced_accuracy_score(
                y,
                predicted_class
            )
        ),

        "precision": float(
            precision_score(
                y,
                predicted_class,
                zero_division=0
            )
        ),

        "recall": float(
            recall_score(
                y,
                predicted_class,
                zero_division=0
            )
        ),

        "F1": float(
            f1_score(
                y,
                predicted_class,
                zero_division=0
            )
        ),

        "Brier_score": float(
            brier_score_loss(
                y,
                prediction
            )
        ),

        "log_loss": float(
            log_loss(
                y,
                prediction,
                labels=[0, 1]
            )
        ),

        "classification_threshold":
            float(threshold),

        "n_positive":
            int(np.sum(y == 1)),

        "n_negative":
            int(np.sum(y == 0)),

        "n_chemical_groups":
            len(y)
    }

# =============================================================================
# 18. CLASSIFICATION THRESHOLD SELECTION
# =============================================================================

def select_classification_threshold(
    validation_results
):

    y = (
        validation_results["target"]
        .to_numpy(dtype=int)
    )

    probability = (
        validation_results["prediction"]
        .to_numpy(dtype=float)
    )

    thresholds = np.unique(
        np.concatenate([
            np.linspace(
                0.05,
                0.95,
                91
            ),
            np.array([0.50])
        ])
    )

    records = []

    for threshold in thresholds:

        predicted = (
            probability >= threshold
        ).astype(int)

        score = balanced_accuracy_score(
            y,
            predicted
        )

        records.append({
            "threshold": float(threshold),
            "balanced_accuracy": float(score),
            "distance_from_0_5":
                abs(threshold - 0.50)
        })

    table = pd.DataFrame(
        records
    ).sort_values(
        [
            "balanced_accuracy",
            "distance_from_0_5"
        ],
        ascending=[
            False,
            True
        ]
    )

    best_threshold = float(
        table.iloc[0]["threshold"]
    )

    return best_threshold, table

# =============================================================================
# 19. RANDOMIZED HYPERPARAMETER SEARCH
# =============================================================================

def optimize_lightgbm(
    dataset_id,
    task,
    partitions
):

    train_data = partitions["train"]

    validation_data = partitions["validation"]

    X_train_original = extract_features(
        train_data
    )

    selected_features = (
        select_nonconstant_features(
            X_train_original
        )
    )

    X_train = prepare_matrix(
        X_train_original,
        selected_features
    )

    del X_train_original

    X_validation = prepare_matrix(
        extract_features(
            validation_data
        ),
        selected_features
    )

    y_train = train_data[
        "target"
    ].to_numpy()

    if task == "classification":

        y_train = y_train.astype(int)

    weights = calculate_sample_weights(
        train_data
    )

    dummy_prediction = float(
        get_group_targets(
            train_data
        ).mean()
    )

    # Evaluate early stopping at the chemical level, not spectrum level.
    group_codes, group_names = pd.factorize(validation_data["chemical_group"], sort=True)
    group_counts = np.bincount(group_codes)
    group_y = get_group_targets(validation_data).loc[group_names].to_numpy()
    y_validation = validation_data["target"].to_numpy()
    if task == "classification":
        y_validation = y_validation.astype(int)

    def chemical_metric(y_true, y_pred):
        means = np.bincount(group_codes, weights=y_pred) / group_counts
        if task == "regression":
            return "chemical_rmse", float(np.sqrt(np.mean((group_y - means)**2))), False
        return "chemical_auprc", float(average_precision_score(group_y, means)), True

    trial_records = []

    best_parameters = None

    best_trial = None

    best_objective = (
        np.inf
        if task == "regression"
        else -np.inf
    )

    for trial_number, parameters in enumerate(
        PARAMETER_CONFIGURATIONS,
        start=1
    ):

        trial_start = time.perf_counter()

        model = build_model(
            task,
            parameters
        )

        model.set_params(metric="None")
        model.fit(
            X_train,
            y_train,
            sample_weight=weights,
            eval_set=[(X_validation, y_validation)],
            eval_metric=chemical_metric,
            callbacks=[early_stopping(EARLY_STOPPING_ROUNDS, first_metric_only=True, verbose=False), log_evaluation(0)]
        )
        best_iteration = int(model.best_iteration_ or model.n_estimators_)

        prediction = predict_model(
            model,
            X_validation,
            task
        )

        validation_results = (
            aggregate_predictions(
                validation_data,
                prediction
            )
        )

        metrics = calculate_metrics(
            validation_results,
            task,
            dummy_prediction
        )

        objective = (
            metrics["RMSE"]
            if task == "regression"
            else metrics["AUPRC"]
        )

        assert np.isfinite(objective)

        improved = (
            objective < best_objective
            if task == "regression"
            else objective > best_objective
        )

        if improved:

            best_objective = float(
                objective
            )

            best_parameters = dict(
                parameters
            )

            best_parameters["n_estimators"] = best_iteration
            best_trial = trial_number

        trial_records.append({
            "dataset_id": dataset_id,

            "task": task,

            "trial": trial_number,

            "validation_objective":
                float(objective),

            "objective_name": (
                "RMSE"
                if task == "regression"
                else "AUPRC"
            ),

            "n_features":
                len(selected_features),

            "elapsed_seconds":
                time.perf_counter() - trial_start,

            **parameters,
            "best_iteration": best_iteration,
            "early_stopping_rounds": EARLY_STOPPING_ROUNDS,

            **{
                f"validation_{key}": value
                for key, value in metrics.items()
            }
        })

        del model, prediction, validation_results
        gc.collect()
        log(f"    Trial {trial_number}/{N_ITER}: {objective:.4f} | best trees {best_iteration} | available RAM {psutil.virtual_memory().available / 1024**3:.2f} GB")

    assert best_parameters is not None

    assert len(trial_records) == N_ITER

    tuning_results = pd.DataFrame(
        trial_records
    )

    tuning_results["selected_trial"] = (
        tuning_results["trial"]
        .eq(best_trial)
    )

    assert (
        tuning_results["selected_trial"].sum()
        == 1
    )

    return {
        "best_parameters":
            best_parameters,

        "best_trial":
            best_trial,

        "best_validation_objective":
            best_objective,

        "selected_features":
            selected_features,

        "tuning_results":
            tuning_results
    }

# =============================================================================
# 20. INDEPENDENT TEST EVALUATION
# =============================================================================

def evaluate_optimized_model(
    dataset_id,
    task,
    partitions,
    optimization
):

    train_data = partitions["train"]

    validation_data = partitions["validation"]

    test_data = partitions["test"]

    selected = optimization[
        "selected_features"
    ]

    parameters = optimization[
        "best_parameters"
    ]

    X_train = prepare_matrix(
        extract_features(train_data),
        selected
    )

    X_validation = prepare_matrix(
        extract_features(validation_data),
        selected
    )

    y_train = train_data[
        "target"
    ].to_numpy()

    if task == "classification":

        y_train = y_train.astype(int)

    weights = calculate_sample_weights(
        train_data
    )

    dummy_prediction = float(
        get_group_targets(
            train_data
        ).mean()
    )

    model = build_model(
        task,
        parameters
    )

    model.fit(
        X_train,
        y_train,
        sample_weight=weights
    )

    # Validation predictions:
    # used to determine the classification threshold.

    validation_prediction = predict_model(
        model,
        X_validation,
        task
    )

    validation_results = (
        aggregate_predictions(
            validation_data,
            validation_prediction
        )
    )

    threshold = 0.50

    threshold_table = pd.DataFrame()

    if task == "classification":

        threshold, threshold_table = (
            select_classification_threshold(
                validation_results
            )
        )

    # Test data are accessed only after parameter
    # and classification-threshold selection.

    X_test = prepare_matrix(
        extract_features(test_data),
        selected
    )

    test_prediction = predict_model(
        model,
        X_test,
        task
    )

    test_results = aggregate_predictions(
        test_data,
        test_prediction
    )

    validation_metrics = calculate_metrics(
        validation_results,
        task,
        dummy_prediction,
        threshold
    )

    test_metrics = calculate_metrics(
        test_results,
        task,
        dummy_prediction,
        threshold
    )

    for frame, partition in [
        (
            validation_results,
            "validation"
        ),
        (
            test_results,
            "test"
        )
    ]:

        frame["dataset_id"] = dataset_id

        frame["task"] = task

        frame["partition"] = partition

        frame["split_type"] = "random_grouped"

        frame["seed"] = RANDOM_SEED

        if task == "classification":

            frame["predicted_class"] = (
                frame["prediction"]
                >= threshold
            ).astype(int)

    return {
        "evaluation_model": model,

        "validation_metrics":
            validation_metrics,

        "test_metrics":
            test_metrics,

        "validation_predictions":
            validation_results,

        "test_predictions":
            test_results,

        "classification_threshold":
            threshold,

        "threshold_search":
            threshold_table
    }

# =============================================================================
# 21. EXPLORATORY MODEL QUALITY SCREENING
# =============================================================================

def screen_model(
    task,
    metrics
):

    reasons = []

    if task == "regression":

        criteria = {
            "R2":
                REGRESSION_MIN_R2,

            "RMSE_relative_improvement":
                REGRESSION_MIN_RMSE_IMPROVEMENT
        }

    else:

        criteria = {
            "AUROC":
                CLASSIFICATION_MIN_AUROC,

            "AUPRC_skill":
                CLASSIFICATION_MIN_AUPRC_SKILL,

            "balanced_accuracy":
                CLASSIFICATION_MIN_BALANCED_ACCURACY
        }

    for metric, minimum in criteria.items():

        value = metrics.get(
            metric,
            np.nan
        )

        if (
            not np.isfinite(value)
            or value < minimum
        ):

            reasons.append(
                f"{metric}={value:.4f} "
                f"below {minimum:.4f}"
            )

    passed = len(reasons) == 0

    return (
        passed,
        "PASSED"
        if passed
        else "; ".join(reasons)
    )

# =============================================================================
# 22. FINAL DEPLOYMENT MODEL
# =============================================================================

def save_final_model(
    endpoint,
    data,
    partitions,
    optimization,
    evaluation,
    quality_pass,
    quality_reason
):

    dataset_id = endpoint["dataset_id"]

    task = endpoint["task"]

    parameters = optimization[
        "best_parameters"
    ]

    threshold = evaluation[
        "classification_threshold"
    ]

    if REFIT_ON_ALL_DATA:

        # Refit after completing independent test evaluation.

        final_data = data

        X_original = extract_features(
            final_data
        )

        selected = select_nonconstant_features(
            X_original
        )

        X_final = prepare_matrix(
            X_original,
            selected
        )

        del X_original
        # Evaluation model is no longer needed after metrics are saved.
        evaluation.pop("evaluation_model", None)
        gc.collect()

        y_final = final_data[
            "target"
        ].to_numpy()

        if task == "classification":

            y_final = y_final.astype(int)

        weights = calculate_sample_weights(
            final_data
        )

        final_model = build_model(
            task,
            parameters
        )

        final_model.fit(
            X_final,
            y_final,
            sample_weight=weights
        )

    else:

        # Save the exact independently evaluated model.

        final_data = partitions[
            "train"
        ].copy()

        selected = optimization[
            "selected_features"
        ]

        X_final = prepare_matrix(
            extract_features(final_data),
            selected
        )

        final_model = evaluation[
            "evaluation_model"
        ]

    selected_names = [
        FEATURE_NAMES[index]
        for index in selected
    ]

    if sp.issparse(X_final):

        feature_min = np.asarray(
            X_final.min(axis=0).toarray()
        ).ravel()

        feature_max = np.asarray(
            X_final.max(axis=0).toarray()
        ).ravel()

    else:

        feature_min = np.min(
            X_final,
            axis=0
        )

        feature_max = np.max(
            X_final,
            axis=0
        )

    targets = get_group_targets(
        final_data
    )

    # Basic reference ranges for subsequent
    # spectral applicability checks.

    reference_registry = feature_registry.iloc[
        final_data["feature_row"].to_numpy()
    ]

    precursor_reference = {}

    if "precursor_mz" in reference_registry.columns:

        precursor_values = pd.to_numeric(
            reference_registry["precursor_mz"],
            errors="coerce"
        ).dropna()

        if len(precursor_values):

            precursor_reference = {
                "minimum":
                    float(precursor_values.min()),

                "maximum":
                    float(precursor_values.max()),

                "q01":
                    float(precursor_values.quantile(0.01)),

                "q99":
                    float(precursor_values.quantile(0.99))
            }

    ion_modes = []

    if "ion_mode" in reference_registry.columns:

        ion_modes = sorted(
            reference_registry["ion_mode"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

    bundle = {
        "dataset_id": dataset_id,

        "endpoint_name": endpoint.get(
            "endpoint_name",
            dataset_id
        ),

        "task": task,

        "model_family": "LightGBM",

        "model": final_model,

        "representation": REPRESENTATION,

        "selected_feature_indices":
            selected,

        "selected_feature_names":
            selected_names,

        "all_feature_names":
            FEATURE_NAMES,

        "n_original_features":
            len(FEATURE_NAMES),

        "n_selected_features":
            len(selected),

        "optimized_hyperparameters":
            parameters,

        "training_feature_min":
            feature_min,

        "training_feature_max":
            feature_max,

        "precursor_reference":
            precursor_reference,

        "training_ion_modes":
            ion_modes,

        "training_target_min":
            float(targets.min()),

        "training_target_max":
            float(targets.max()),

        "training_reference_prediction":
            float(targets.mean()),

        "n_training_groups":
            len(targets),

        "n_training_spectra":
            len(final_data),

        "classification_threshold":
            float(threshold),

        "classification_threshold_source":
            "validation_partition",

        "target_scale": (
            "log10"
            if task == "regression"
            else "binary_activity"
        ),

        "target_unit_candidate": (
            "mmol/L"
            if task == "regression"
            else "not_applicable"
        ),

        "validation_performance":
            evaluation["validation_metrics"],

        "test_performance":
            evaluation["test_metrics"],

        "quality_screening_passed":
            bool(quality_pass),

        "quality_screening_reason":
            quality_reason,

        "recommended_for_exploratory_application":
            bool(quality_pass),

        "split_type":
            "random_grouped",

        "random_seed":
            RANDOM_SEED,

        "final_training_uses_all_available_groups":
            REFIT_ON_ALL_DATA,

        "final_model_independently_tested":
            not REFIT_ON_ALL_DATA,

        "test_metrics_obtained_before_refitting":
            True,

        "calibrated_probabilities":
            False,

        "target_documentation_verified":
            False,

        "preprocessing_configuration":
            PREPROCESSING_CONFIG,

        "preprocessing_configuration_SHA256":
            sha256_file(
                PREPROCESSING_CONFIG_FILE
            ),

        "settings_hash":
            SETTINGS_HASH,

        "software_versions":
            SOFTWARE_VERSIONS,

        "code06_run_id":
            cfg06.get("run_id")
    }

    model_directory = (
        REG_MODEL_DIR
        if task == "regression"
        else CLS_MODEL_DIR
    )

    model_file = (
        model_directory
        / f"{dataset_id}_LIGHTGBM.joblib"
    )

    temporary = Path(
        str(model_file) + ".tmp"
    )

    joblib.dump(
        bundle,
        temporary,
        compress=3
    )

    os.replace(
        temporary,
        model_file
    )

    # Verify that the saved model can be loaded
    # and reproduces its original predictions.

    restored = joblib.load(
        model_file
    )

    X_check = X_final[
        :min(32, X_final.shape[0])
    ]

    original_prediction = predict_model(
        final_model,
        X_check,
        task
    )

    restored_prediction = predict_model(
        restored["model"],
        X_check,
        task
    )

    assert np.allclose(
        original_prediction,
        restored_prediction,
        rtol=1e-10,
        atol=1e-10
    )

    assert (
        restored["selected_feature_names"]
        == selected_names
    )

    del restored, bundle, final_model, X_final, X_check
    gc.collect()

    return {
        "model_file":
            str(model_file),

        "model_SHA256":
            sha256_file(model_file),

        "model_reload_verified":
            True,

        "n_features":
            len(selected),

        "n_training_groups":
            len(targets),

        "n_training_spectra":
            len(final_data),

        "training_target_min":
            float(targets.min()),

        "training_target_max":
            float(targets.max()),

        "training_reference_prediction":
            float(targets.mean())
    }

# =============================================================================
# 23. CHECKPOINT MANAGEMENT
# =============================================================================

def checkpoint_path(dataset_id):

    return (
        CHECKPOINT_DIR
        / f"{dataset_id}_COMPLETE.json"
    )


def checkpoint_valid(
    dataset_id,
    source_hash
):

    path = checkpoint_path(
        dataset_id
    )

    if not path.is_file():

        return False

    try:

        record = load_json(path)

        if record.get("status") != "SUCCESS":

            return False

        if (
            record.get("settings_hash")
            != SETTINGS_HASH
        ):

            return False

        if (
            record.get("endpoint_data_SHA256")
            != source_hash
        ):

            return False

        for key in [
            "metrics_file",
            "tuning_file",
            "split_file",
            "test_predictions_file",
            "validation_predictions_file",
            "best_parameters_file"
        ]:

            if not Path(
                record[key]
            ).is_file():

                return False

        model_file = record.get(
            "model_file"
        )

        if model_file:

            if not Path(model_file).is_file():

                return False

            if (
                sha256_file(model_file)
                != record["model_SHA256"]
            ):

                return False

        elif (
            SAVE_ALL_MODELS
            or record.get(
                "recommended_for_application"
            )
        ):

            return False

        return True

    except Exception:

        return False


def collect_checkpoints():

    records = []

    for endpoint in (
        selected_endpoints.to_dict(
            orient="records"
        )
    ):

        dataset_id = endpoint[
            "dataset_id"
        ]

        path = checkpoint_path(
            dataset_id
        )

        if not path.is_file():

            continue

        try:

            record = load_json(path)

            if (
                record.get("settings_hash")
                != SETTINGS_HASH
            ):

                continue

            if record.get("status") == "SUCCESS":

                source = resolve_path(
                    endpoint["spectral_linkage_file"]
                )

                if not checkpoint_valid(
                    dataset_id,
                    sha256_file(source)
                ):

                    continue

            records.append(record)

        except Exception:

            continue

    if not records:

        return pd.DataFrame(
            columns=[
                "dataset_id",
                "task",
                "status"
            ]
        )

    return pd.DataFrame(records)

# =============================================================================
# 24. DEVELOP ONE ENDPOINT
# =============================================================================

def develop_endpoint(endpoint):

    endpoint_start = time.perf_counter()

    dataset_id = endpoint["dataset_id"]

    task = endpoint["task"]

    endpoint_name = endpoint.get(
        "endpoint_name",
        dataset_id
    )

    source_file = resolve_path(
        endpoint["spectral_linkage_file"]
    )

    source_hash = sha256_file(
        source_file
    )

    data = load_endpoint_data(
        endpoint
    )

    targets = get_group_targets(
        data
    )

    log(
        f"  Chemical groups: {len(targets):,}"
        f" | Spectra: {len(data):,}"
    )

    # -------------------------------------------------------------------------
    # A. Create one random split
    # -------------------------------------------------------------------------

    partitions, split_table = (
        create_random_split(
            data,
            task,
            dataset_id
        )
    )

    partition_counts = {
        partition: int(
            frame["chemical_group"].nunique()
        )
        for partition, frame in partitions.items()
    }

    log(
        f"  Train: {partition_counts['train']} "
        f"| Validation: {partition_counts['validation']} "
        f"| Test: {partition_counts['test']}"
    )

    split_file = (
        SPLIT_DIR
        / f"{dataset_id}_RANDOM_SPLIT.csv"
    )

    save_csv(
        split_table,
        split_file
    )

    # -------------------------------------------------------------------------
    # B. Hyperparameter tuning
    # -------------------------------------------------------------------------

    optimization = optimize_lightgbm(
        dataset_id,
        task,
        partitions
    )

    log(
        f"  Best trial: "
        f"{optimization['best_trial']}/{N_ITER}"
    )

    log(
        f"  Best validation objective: "
        f"{optimization['best_validation_objective']:.4f}"
    )

    tuning_file = (
        TUNING_DIR
        / f"{dataset_id}_TUNING_RESULTS.csv"
    )

    save_csv(
        optimization["tuning_results"],
        tuning_file
    )

    best_parameters_file = (
        TUNING_DIR
        / f"{dataset_id}_BEST_PARAMETERS.json"
    )

    save_json(
        {
            "dataset_id": dataset_id,

            "task": task,

            "best_trial":
                optimization["best_trial"],

            "best_validation_objective":
                optimization["best_validation_objective"],

            "best_parameters":
                optimization["best_parameters"]
        },
        best_parameters_file
    )

    # -------------------------------------------------------------------------
    # C. Independent test evaluation
    # -------------------------------------------------------------------------

    evaluation = evaluate_optimized_model(
        dataset_id,
        task,
        partitions,
        optimization
    )

    validation_metrics = evaluation[
        "validation_metrics"
    ]

    test_metrics = evaluation[
        "test_metrics"
    ]

    quality_pass, quality_reason = (
        screen_model(
            task,
            test_metrics
        )
    )

    metrics = pd.DataFrame([
        {
            "dataset_id": dataset_id,
            "endpoint_name": endpoint_name,
            "task": task,
            "model": "LightGBM",
            "representation": REPRESENTATION,
            "split_type": "random_grouped",
            "seed": RANDOM_SEED,
            "partition": "validation",
            **validation_metrics
        },
        {
            "dataset_id": dataset_id,
            "endpoint_name": endpoint_name,
            "task": task,
            "model": "LightGBM",
            "representation": REPRESENTATION,
            "split_type": "random_grouped",
            "seed": RANDOM_SEED,
            "partition": "test",
            **test_metrics
        }
    ])

    metrics_file = (
        METRIC_DIR
        / f"{dataset_id}_METRICS.csv"
    )

    save_csv(
        metrics,
        metrics_file
    )

    test_predictions_file = (
        PREDICTION_DIR
        / f"{dataset_id}_TEST_PREDICTIONS.csv"
    )

    validation_predictions_file = (
        PREDICTION_DIR
        / f"{dataset_id}_VALIDATION_PREDICTIONS.csv"
    )

    save_csv(
        evaluation["test_predictions"],
        test_predictions_file
    )

    save_csv(
        evaluation["validation_predictions"],
        validation_predictions_file
    )

    if task == "classification":

        save_csv(
            evaluation["threshold_search"],
            TUNING_DIR
            / f"{dataset_id}_THRESHOLD_SEARCH.csv"
        )

    # -------------------------------------------------------------------------
    # D. Save optimized deployment model
    # -------------------------------------------------------------------------

    model_information = {}

    if quality_pass or SAVE_ALL_MODELS:

        model_information = save_final_model(
            endpoint=endpoint,
            data=data,
            partitions=partitions,
            optimization=optimization,
            evaluation=evaluation,
            quality_pass=quality_pass,
            quality_reason=quality_reason
        )

    # -------------------------------------------------------------------------
    # E. Save completed endpoint checkpoint
    # -------------------------------------------------------------------------

    checkpoint = {
        "dataset_id":
            dataset_id,

        "endpoint_name":
            endpoint_name,

        "task":
            task,

        "status":
            "SUCCESS",

        "model_family":
            "LightGBM",

        "representation":
            REPRESENTATION,

        "settings_hash":
            SETTINGS_HASH,

        "endpoint_data_SHA256":
            source_hash,

        "n_chemical_groups":
            len(targets),

        "n_spectra":
            len(data),

        "n_train_groups":
            partition_counts["train"],

        "n_validation_groups":
            partition_counts["validation"],

        "n_test_groups":
            partition_counts["test"],

        "n_completed_tuning_trials":
            len(optimization["tuning_results"]),

        "best_trial":
            optimization["best_trial"],

        "best_validation_objective":
            optimization["best_validation_objective"],

        "optimized_hyperparameters":
            optimization["best_parameters"],

        "classification_threshold":
            evaluation["classification_threshold"],

        "recommended_for_application":
            bool(quality_pass),

        "quality_screening_passed":
            bool(quality_pass),

        "quality_screening_reason":
            quality_reason,

        "split_type":
            "random_grouped",

        "random_seed":
            RANDOM_SEED,

        "chemical_group_leakage":
            False,

        "spectrum_leakage":
            False,

        "target_scale": (
            "log10"
            if task == "regression"
            else "binary_activity"
        ),

        "target_unit_candidate": (
            "mmol/L"
            if task == "regression"
            else "not_applicable"
        ),

        "experimental_documentation_verified":
            False,

        "calibrated_probabilities":
            False,

        "final_model_refitted_on_all_data":
            REFIT_ON_ALL_DATA,

        "final_model_independently_tested":
            not REFIT_ON_ALL_DATA,

        "metrics_file":
            str(metrics_file),

        "tuning_file":
            str(tuning_file),

        "split_file":
            str(split_file),

        "test_predictions_file":
            str(test_predictions_file),

        "validation_predictions_file":
            str(validation_predictions_file),

        "best_parameters_file":
            str(best_parameters_file),

        **{
            f"validation_{key}": value
            for key, value in validation_metrics.items()
        },

        **{
            f"random_{key}": value
            for key, value in test_metrics.items()
        },

        **model_information,

        "elapsed_seconds":
            time.perf_counter() - endpoint_start,

        "completed_at":
            datetime.now().isoformat()
    }

    save_json(
        checkpoint,
        checkpoint_path(dataset_id)
    )

    return checkpoint

# =============================================================================
# 25. INTERMEDIATE PROGRESS REPORT
# =============================================================================

def export_progress():

    checkpoints = collect_checkpoints()

    save_csv(
        checkpoints,
        REPORT_DIR / "02_ENDPOINT_DEVELOPMENT_STATUS.csv"
    )

    successful = checkpoints.loc[
        checkpoints["status"].eq("SUCCESS")
    ].copy()

    failed = checkpoints.loc[
        checkpoints["status"].eq("FAILED")
    ].copy()

    save_csv(
        successful,
        REPORT_DIR / "03_COMPLETED_ENDPOINTS.csv"
    )

    save_csv(
        failed,
        REPORT_DIR / "04_FAILED_ENDPOINTS.csv"
    )

    if len(successful):

        recommended = successful.loc[
            successful["recommended_for_application"]
            .map(normalize_bool)
        ].copy()

        save_csv(
            recommended,
            REPORT_DIR / "05_RECOMMENDED_ENDPOINTS.csv"
        )

    return checkpoints

# =============================================================================
# 26. TRAIN ALL LIGHTGBM ENDPOINTS
# =============================================================================

section("STARTING LIGHTGBM MODEL DEVELOPMENT")

log(
    f"Endpoints: {len(selected_endpoints)}"
)

log(
    f"Trials per endpoint: {N_ITER}"
)

log(
    f"Total planned trials: "
    f"{PLANNED_TUNING_TRIALS:,}"
)

log("Checkpointing: ENABLED")

completed_session = 0

failed_session = 0

skipped_session = 0

consecutive_failures = 0

session_durations = []

interrupted = False

try:

    for index, endpoint in enumerate(
        selected_endpoints.to_dict(
            orient="records"
        ),
        start=1
    ):

        dataset_id = endpoint[
            "dataset_id"
        ]

        task = endpoint["task"]

        source_file = resolve_path(
            endpoint["spectral_linkage_file"]
        )

        source_hash = sha256_file(
            source_file
        )

        if (
            RESUME
            and checkpoint_valid(
                dataset_id,
                source_hash
            )
        ):

            skipped_session += 1

            continue

        if psutil.virtual_memory().available / 1024**3 < MIN_AVAILABLE_RAM_GB:
            gc.collect()
            if psutil.virtual_memory().available / 1024**3 < MIN_AVAILABLE_RAM_GB:
                interrupted = True
                log("Low available RAM: stopping safely before next endpoint. Rerun to resume.")
                break

        log(
            f"\n[{index}/{EXPECTED_TOTAL}] "
            f"{dataset_id} | {task}"
        )

        try:

            result = develop_endpoint(
                endpoint
            )

            completed_session += 1

            consecutive_failures = 0

            session_durations.append(
                result["elapsed_seconds"]
            )

            if task == "regression":

                log(
                    f"  Random test R2: "
                    f"{result['random_R2']:.4f}"
                )

                log(
                    f"  Random test RMSE: "
                    f"{result['random_RMSE']:.4f}"
                )

                log(
                    f"  Random test MAE: "
                    f"{result['random_MAE']:.4f}"
                )

            else:

                log(
                    f"  Random test AUROC: "
                    f"{result['random_AUROC']:.4f}"
                )

                log(
                    f"  Random test AUPRC: "
                    f"{result['random_AUPRC']:.4f}"
                )

                log(
                    f"  Active-class prevalence: "
                    f"{result['random_positive_prevalence']:.4f}"
                )

                log(
                    f"  AUPRC skill: "
                    f"{result['random_AUPRC_skill']:.4f}"
                )

                log(
                    f"  Balanced accuracy: "
                    f"{result['random_balanced_accuracy']:.4f}"
                )

                log(
                    f"  Classification threshold: "
                    f"{result['classification_threshold']:.2f}"
                )

            log(
                f"  Screening: "
                f"{result['quality_screening_reason']}"
            )

            log(
                f"  Model saved: "
                f"{bool(result.get('model_file'))}"
            )

            log(
                f"  Runtime: "
                f"{result['elapsed_seconds'] / 60:.2f} min"
            )

        except Exception as error:

            failed_session += 1

            consecutive_failures += 1

            failure = {
                "dataset_id":
                    dataset_id,

                "task":
                    task,

                "status":
                    "FAILED",

                "settings_hash":
                    SETTINGS_HASH,

                "endpoint_data_SHA256":
                    source_hash,

                "error":
                    f"{type(error).__name__}: {error}"
            }

            save_json(
                failure,
                checkpoint_path(dataset_id)
            )

            log(
                f"  FAILED: {failure['error']}"
            )

            with open(
                REPORT_DIR / "FAILED_ENDPOINT_ERRORS.txt",
                "a",
                encoding="utf-8"
            ) as f:

                f.write(
                    f"\n{dataset_id}\n"
                    + traceback.format_exc()
                    + "\n"
                )

            if consecutive_failures >= 3:

                interrupted = True

                log(
                    "Three consecutive endpoint failures. "
                    "Stopping for inspection."
                )

                break

        finally:

            gc.collect()

        processed = (
            completed_session
            + failed_session
        )

        if (
            processed > 0
            and processed % 10 == 0
        ):

            progress = export_progress()

            successful_count = int(
                progress["status"]
                .eq("SUCCESS")
                .sum()
            )

            remaining = (
                EXPECTED_TOTAL
                - successful_count
            )

            average_seconds = (
                np.mean(session_durations)
                if session_durations
                else np.nan
            )

            section("INTERMEDIATE PROGRESS")

            log(
                f"Completed: "
                f"{successful_count}/{EXPECTED_TOTAL}"
            )

            log(
                f"Estimated remaining runtime: "
                f"{remaining * average_seconds / 3600:.2f} hours"
            )

            log(
                f"Available RAM: "
                f"{psutil.virtual_memory().available / 1024**3:.2f} GB"
            )

            log("Completed models and checkpoints saved.")

except KeyboardInterrupt:

    interrupted = True

    log(
        "Execution interrupted. "
        "Completed models remain saved."
    )

finally:

    checkpoints = export_progress()

# =============================================================================
# 27. CONSOLIDATE RESULTS
# =============================================================================

section("CONSOLIDATING MODEL DEVELOPMENT RESULTS")

checkpoints = collect_checkpoints()

successful = checkpoints.loc[
    checkpoints["status"].eq("SUCCESS")
].copy()

failed = checkpoints.loc[
    checkpoints["status"].eq("FAILED")
].copy()

coverage = selected_endpoints[
    ["dataset_id", "task"]
].merge(
    checkpoints[
        ["dataset_id", "task", "status"]
    ],
    on=[
        "dataset_id",
        "task"
    ],
    how="left",
    validate="one_to_one"
)

coverage["status"] = (
    coverage["status"]
    .fillna("PENDING")
)

save_csv(
    coverage,
    REPORT_DIR / "06_FULL_ENDPOINT_COVERAGE.csv"
)

if len(successful):

    all_metrics = pd.concat(
        [
            pd.read_csv(path)
            for path in successful["metrics_file"]
        ],
        ignore_index=True
    )

    all_tuning = pd.concat(
        [
            pd.read_csv(path)
            for path in successful["tuning_file"]
        ],
        ignore_index=True
    )

    # Stream split tables to Parquet rather than holding all endpoints in RAM.
    import pyarrow as pa
    import pyarrow.parquet as pq
    split_output = SPLIT_DIR / "ALL_RANDOM_GROUP_SPLITS.parquet"
    split_temp = split_output.with_suffix(".parquet.tmp")
    writer = None
    try:
        for path in successful["split_file"]:
            frame = pd.read_csv(path, dtype={"dataset_id": str, "chemical_group": str, "target": float, "partition": str, "split_type": str, "seed": int})
            table = pa.Table.from_pandas(frame, preserve_index=False)
            if writer is None:
                writer = pq.ParquetWriter(split_temp, table.schema, compression="zstd")
            writer.write_table(table)
            del frame, table
    finally:
        if writer is not None:
            writer.close()
    os.replace(split_temp, split_output)

    save_csv(
        all_metrics,
        METRIC_DIR / "ALL_LIGHTGBM_METRICS.csv"
    )

    save_csv(
        all_metrics.loc[
            all_metrics["partition"].eq("test")
        ],
        METRIC_DIR / "ALL_RANDOM_TEST_METRICS.csv"
    )

    save_csv(
        all_tuning,
        TUNING_DIR / "ALL_HYPERPARAMETER_TRIALS.csv"
    )

    del all_metrics, all_tuning
    gc.collect()

else:

    all_metrics = pd.DataFrame()

    all_tuning = pd.DataFrame()

    all_splits = pd.DataFrame()

# =============================================================================
# 28. FINAL MODEL MANIFESTS
# =============================================================================

section("CREATING DEPLOYMENT MODEL MANIFESTS")

deployment_records = []

for record in successful.to_dict(
    orient="records"
):

    model_file = record.get(
        "model_file"
    )

    if not isinstance(
        model_file,
        str
    ):

        continue

    if not Path(model_file).is_file():

        continue

    assert sha256_file(model_file) == record[
        "model_SHA256"
    ]

    deployment_records.append({
        "dataset_id":
            record["dataset_id"],

        "endpoint_name":
            record["endpoint_name"],

        "task":
            record["task"],

        "model_family":
            "LightGBM",

        "representation":
            REPRESENTATION,

        "model_file":
            model_file,

        "model_SHA256":
            record["model_SHA256"],

        "optimized_hyperparameters":
            json.dumps(
                record["optimized_hyperparameters"]
            ),

        "n_training_groups":
            record["n_training_groups"],

        "n_training_spectra":
            record["n_training_spectra"],

        "n_features":
            record["n_features"],

        "n_test_groups":
            record["n_test_groups"],

        "target_scale":
            record["target_scale"],

        "target_unit_candidate":
            record["target_unit_candidate"],

        "training_target_min":
            record["training_target_min"],

        "training_target_max":
            record["training_target_max"],

        "training_reference_prediction":
            record["training_reference_prediction"],

        "random_R2":
            record.get("random_R2"),

        "random_RMSE":
            record.get("random_RMSE"),

        "random_MAE":
            record.get("random_MAE"),

        "random_RMSE_relative_improvement":
            record.get(
                "random_RMSE_relative_improvement"
            ),

        "random_AUROC":
            record.get("random_AUROC"),

        "random_AUPRC":
            record.get("random_AUPRC"),

        "random_positive_prevalence":
            record.get(
                "random_positive_prevalence"
            ),

        "random_AUPRC_skill":
            record.get(
                "random_AUPRC_skill"
            ),

        "random_balanced_accuracy":
            record.get(
                "random_balanced_accuracy"
            ),

        "random_F1":
            record.get("random_F1"),

        "random_precision":
            record.get("random_precision"),

        "random_recall":
            record.get("random_recall"),

        "random_Brier_score":
            record.get("random_Brier_score"),

        "classification_threshold":
            record["classification_threshold"],

        "quality_screening_passed":
            record["quality_screening_passed"],

        "quality_screening_reason":
            record["quality_screening_reason"],

        "recommended_for_application":
            record["recommended_for_application"],

        "final_model_refitted_on_all_data":
            REFIT_ON_ALL_DATA,

        "final_model_independently_tested":
            not REFIT_ON_ALL_DATA,

        "calibrated_probabilities":
            False,

        "experimental_documentation_verified":
            False,

        "model_reload_verified":
            record["model_reload_verified"]
    })

deployment = pd.DataFrame(
    deployment_records
)

if deployment.empty:

    deployment = pd.DataFrame(
        columns=[
            "dataset_id",
            "endpoint_name",
            "task",
            "model_file",
            "representation",
            "recommended_for_application"
        ]
    )

recommended = deployment.loc[
    deployment["recommended_for_application"]
    .map(normalize_bool)
].copy()

regression_models = deployment.loc[
    deployment["task"].eq("regression")
].copy()

classification_models = deployment.loc[
    deployment["task"].eq("classification")
].copy()

recommended_regression = recommended.loc[
    recommended["task"].eq("regression")
].copy()

recommended_classification = recommended.loc[
    recommended["task"].eq("classification")
].copy()

ALL_MODEL_MANIFEST = (
    MODEL_DIR
    / "MANIFEST_ALL_TRAINED_MODELS.csv"
)

RECOMMENDED_MODEL_MANIFEST = (
    MODEL_DIR
    / "MANIFEST_RECOMMENDED_MODELS.csv"
)

REGRESSION_MANIFEST = (
    MODEL_DIR
    / "MANIFEST_REGRESSION_MODELS.csv"
)

CLASSIFICATION_MANIFEST = (
    MODEL_DIR
    / "MANIFEST_CLASSIFICATION_MODELS.csv"
)

RECOMMENDED_REGRESSION_MANIFEST = (
    MODEL_DIR
    / "MANIFEST_RECOMMENDED_REGRESSION_MODELS.csv"
)

RECOMMENDED_CLASSIFICATION_MANIFEST = (
    MODEL_DIR
    / "MANIFEST_RECOMMENDED_CLASSIFICATION_MODELS.csv"
)

for frame, path in [
    (
        deployment,
        ALL_MODEL_MANIFEST
    ),
    (
        recommended,
        RECOMMENDED_MODEL_MANIFEST
    ),
    (
        regression_models,
        REGRESSION_MANIFEST
    ),
    (
        classification_models,
        CLASSIFICATION_MANIFEST
    ),
    (
        recommended_regression,
        RECOMMENDED_REGRESSION_MANIFEST
    ),
    (
        recommended_classification,
        RECOMMENDED_CLASSIFICATION_MANIFEST
    )
]:

    save_csv(
        frame,
        path
    )

log(
    f"Total models saved: "
    f"{len(deployment)}"
)

log(
    f"Regression models saved: "
    f"{len(regression_models)}"
)

log(
    f"Classification models saved: "
    f"{len(classification_models)}"
)

log(
    f"Recommended regression models: "
    f"{len(recommended_regression)}"
)

log(
    f"Recommended classification models: "
    f"{len(recommended_classification)}"
)

# =============================================================================
# 29. SIMPLE MODEL PERFORMANCE FIGURES
# =============================================================================

section("GENERATING MODEL PERFORMANCE FIGURES")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.labelsize": 12,
    "pdf.fonttype": 42,
    "ps.fonttype": 42
})

figure_status = []


def save_figure(
    fig,
    name
):

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / f"{name}.pdf",
        bbox_inches="tight"
    )

    fig.savefig(
        FIGURE_DIR / f"{name}.png",
        dpi=600,
        bbox_inches="tight"
    )

    plt.close(fig)


def generate_figure(
    name,
    function
):

    try:

        fig = function()

        if fig is None:

            figure_status.append({
                "figure": name,
                "status": "INSUFFICIENT_DATA"
            })

            return

        save_figure(
            fig,
            name
        )

        figure_status.append({
            "figure": name,
            "status": "SUCCESS"
        })

    except Exception as error:

        plt.close("all")

        figure_status.append({
            "figure": name,
            "status": "FAILED",
            "error": str(error)
        })


def plot_regression_predictions():

    if regression_models.empty:

        return None

    n_models = len(
        regression_models
    )

    fig, axes = plt.subplots(
        1,
        n_models,
        figsize=(
            5.2 * n_models,
            4.8
        ),
        squeeze=False
    )

    for ax, record in zip(
        axes.ravel(),
        regression_models.to_dict(
            orient="records"
        )
    ):

        dataset_id = record[
            "dataset_id"
        ]

        predictions = pd.read_csv(
            PREDICTION_DIR
            / f"{dataset_id}_TEST_PREDICTIONS.csv"
        )

        observed = predictions[
            "target"
        ].to_numpy()

        predicted = predictions[
            "prediction"
        ].to_numpy()

        lower = min(
            observed.min(),
            predicted.min()
        )

        upper = max(
            observed.max(),
            predicted.max()
        )

        ax.scatter(
            observed,
            predicted,
            s=35,
            alpha=0.8,
            color="#4477AA",
            edgecolor="white",
            linewidth=0.4
        )

        ax.plot(
            [lower, upper],
            [lower, upper],
            "--",
            color="black",
            linewidth=1
        )

        ax.set_xlabel(
            "Observed toxicity (log target)"
        )

        ax.set_ylabel(
            "Predicted toxicity (log target)"
        )

        ax.set_title(
            dataset_id
            .replace("REG_", "")
            .replace("_", " ")
        )

        ax.text(
            0.04,
            0.96,
            (
                f"R² = {record['random_R2']:.3f}\n"
                f"RMSE = {record['random_RMSE']:.3f}\n"
                f"n = {len(predictions)}"
            ),
            transform=ax.transAxes,
            va="top"
        )

        ax.spines[
            ["top", "right"]
        ].set_visible(False)

    return fig


generate_figure(
    "FIGURE_01_REGRESSION_TEST_PREDICTIONS",
    plot_regression_predictions
)


def plot_classification_performance():

    if classification_models.empty:

        return None

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(10, 4.5)
    )

    for ax, metric, label in [
        (
            axes[0],
            "random_AUROC",
            "Random-test AUROC"
        ),
        (
            axes[1],
            "random_AUPRC_skill",
            "Random-test AUPRC skill"
        )
    ]:

        values = pd.to_numeric(
            classification_models[metric],
            errors="coerce"
        ).dropna()

        ax.hist(
            values,
            bins=20,
            color="#4477AA",
            edgecolor="white"
        )

        ax.axvline(
            values.median(),
            color="#CC6677",
            linestyle="--",
            label=(
                f"Median = "
                f"{values.median():.3f}"
            )
        )

        ax.set_xlabel(label)

        ax.set_ylabel(
            "Number of biological endpoints"
        )

        ax.legend(
            frameon=False
        )

        ax.spines[
            ["top", "right"]
        ].set_visible(False)

    return fig


generate_figure(
    "FIGURE_02_CLASSIFICATION_PERFORMANCE",
    plot_classification_performance
)


def plot_model_screening():

    if deployment.empty:

        return None

    fig, ax = plt.subplots(
        figsize=(6.5, 4.5)
    )

    total = np.array([
        len(regression_models),
        len(classification_models)
    ])

    passed = np.array([
        len(recommended_regression),
        len(recommended_classification)
    ])

    labels = [
        "Regression",
        "Classification"
    ]

    ax.bar(
        labels,
        passed,
        color="#228833",
        label="Passed screening"
    )

    ax.bar(
        labels,
        total - passed,
        bottom=passed,
        color="#BBBBBB",
        label="Did not pass"
    )

    ax.set_ylabel(
        "Number of trained models"
    )

    ax.legend(
        frameon=False
    )

    ax.spines[
        ["top", "right"]
    ].set_visible(False)

    return fig


generate_figure(
    "FIGURE_03_MODEL_SCREENING",
    plot_model_screening
)

save_csv(
    figure_status,
    AUDIT_DIR / "FIGURE_GENERATION_STATUS.csv"
)

# =============================================================================
# 30. REUSABLE MODEL PREDICTION SCRIPT FOR CODE 8
# =============================================================================

section("CREATING DEPLOYMENT PREDICTION SCRIPT")

DEPLOYMENT_SCRIPT = (
    MODEL_DIR
    / "PREDICT_SPECTRAL_TOXICITY.py"
)

deployment_source = '''
import numpy as np
import scipy.sparse as sp
import joblib


def predict_spectral_toxicity(
    model_file,
    feature_matrix,
    feature_names,
    allow_unscreened=False
):

    bundle = joblib.load(model_file)

    if (
        not bundle["quality_screening_passed"]
        and not allow_unscreened
    ):

        raise ValueError(
            "Model did not pass exploratory "
            "performance screening."
        )

    if list(feature_names) != list(
        bundle["all_feature_names"]
    ):

        raise ValueError(
            "Spectral feature names or ordering "
            "do not match the trained model."
        )

    if feature_matrix.shape[1] != bundle[
        "n_original_features"
    ]:

        raise ValueError(
            "Incorrect spectral feature dimension."
        )

    selected = np.asarray(
        bundle["selected_feature_indices"],
        dtype=int
    )

    X = feature_matrix[:, selected]

    if sp.issparse(X):

        X = X.tocsr().astype(np.float32, copy=False)

        if not np.isfinite(X.data).all():

            raise ValueError(
                "Non-finite spectral features."
            )

    else:

        X = np.asarray(
            X,
            dtype=np.float32
        )

        if not np.isfinite(X).all():

            raise ValueError(
                "Non-finite spectral features."
            )

    model = bundle["model"]

    if bundle["task"] == "regression":

        prediction = np.asarray(
            model.predict(X),
            dtype=float
        )

        result = {
            "prediction": prediction
        }

    else:

        positive_index = np.flatnonzero(
            np.asarray(model.classes_) == 1
        )

        if len(positive_index) != 1:

            raise ValueError(
                "Positive class unavailable."
            )

        prediction = model.predict_proba(X)[
            :, positive_index[0]
        ]

        threshold = bundle[
            "classification_threshold"
        ]

        result = {
            "prediction":
                prediction,

            "predicted_class":
                (prediction >= threshold).astype(int),

            "classification_threshold":
                threshold
        }

    if not np.isfinite(
        result["prediction"]
    ).all():

        raise ValueError(
            "Non-finite model predictions."
        )

    return result
'''

DEPLOYMENT_SCRIPT.write_text(
    deployment_source,
    encoding="utf-8"
)

# Verify syntax of generated deployment script.

compile(
    deployment_source,
    str(DEPLOYMENT_SCRIPT),
    "exec"
)

# =============================================================================
# 31. FINAL MODEL DEVELOPMENT SUMMARY
# =============================================================================

section("FINAL MODEL DEVELOPMENT SUMMARY")

n_successful = int(
    coverage["status"]
    .eq("SUCCESS")
    .sum()
)

n_failed = int(
    coverage["status"]
    .eq("FAILED")
    .sum()
)

n_pending = int(
    coverage["status"]
    .eq("PENDING")
    .sum()
)

n_completed_trials = (
    int(
        successful["n_completed_tuning_trials"]
        .sum()
    )
    if len(successful)
    else 0
)

all_endpoints_completed = (
    n_successful == EXPECTED_TOTAL
    and n_failed == 0
    and n_pending == 0
    and n_completed_trials == PLANNED_TUNING_TRIALS
)

summary = {
    "run_id":
        RUN_ID,

    "code06_run_id":
        cfg06.get("run_id"),

    "model_family":
        "LightGBM",

    "spectral_representation":
        REPRESENTATION,

    "original_feature_count":
        len(FEATURE_NAMES),

    "splitting_strategy":
        "chemical_grouped_random",

    "random_seed":
        RANDOM_SEED,

    "train_fraction":
        TRAIN_FRACTION,

    "validation_fraction":
        VALIDATION_FRACTION,

    "test_fraction":
        TEST_FRACTION,

    "hyperparameter_search":
        "randomized_search",

    "hyperparameter_grid_combinations":
        TOTAL_GRID_COMBINATIONS,

    "trials_per_endpoint":
        N_ITER,

    "planned_hyperparameter_trials":
        PLANNED_TUNING_TRIALS,

    "completed_hyperparameter_trials":
        n_completed_trials,

    "candidate_regression_endpoints":
        n_regression,

    "candidate_classification_endpoints":
        n_classification,

    "successful_endpoints":
        n_successful,

    "failed_endpoints":
        n_failed,

    "pending_endpoints":
        n_pending,

    "completed_this_session":
        completed_session,

    "skipped_this_session":
        skipped_session,

    "total_saved_models":
        len(deployment),

    "saved_regression_models":
        len(regression_models),

    "saved_classification_models":
        len(classification_models),

    "recommended_regression_models":
        len(recommended_regression),

    "recommended_classification_models":
        len(recommended_classification),

    "recommended_total_models":
        len(recommended),

    "chemical_group_leakage":
        False if n_successful else None,

    "spectrum_leakage":
        False if n_successful else None,

    "training_only_feature_filtering":
        True,

    "chemical_balanced_training":
        True,

    "chemical_level_evaluation":
        True,

    "hyperparameter_tuning_uses_validation_only":
        True,

    "test_data_used_for_hyperparameter_tuning":
        False,

    "classification_threshold_selected_on_validation":
        True,

    "final_models_refitted_on_all_data":
        REFIT_ON_ALL_DATA,

    "test_metrics_obtained_before_refitting":
        True,

    "model_screening_uses_test_performance":
        True,

    "classification_probabilities_calibrated":
        False,

    "experimental_documentation_review_pending":
        True,

    "chemical_cluster_benchmarking":
        False,

    "multiple_seed_benchmarking":
        False,

    "GPU_required":
        False,

    "all_endpoints_completed":
        all_endpoints_completed,

    "technical_code08_ready":
        (
            all_endpoints_completed
            and len(recommended) > 0
        ),

    "interrupted":
        interrupted,

    "session_runtime_minutes":
        round(
            (time.time() - START_TIME) / 60,
            2
        )
}

FINAL_SUMMARY_FILE = (
    REPORT_DIR
    / "07_FINAL_CODE_07_V5_SUMMARY.json"
)

save_json(
    summary,
    FINAL_SUMMARY_FILE
)

save_csv(
    [
        {
            "parameter": key,
            "value": value
        }
        for key, value in summary.items()
    ],
    REPORT_DIR / "07_FINAL_CODE_07_V5_SUMMARY.csv"
)

# =============================================================================
# 32. CONFIGURATION FOR CODE 8
# =============================================================================

configuration = {
    "run_id":
        RUN_ID,

    "code_version":
        "7_V5_STANDARD_RAM",

    "development_directory":
        str(ROOT),

    "result_directory":
        str(RESULT_DIR),

    "report_directory":
        str(REPORT_DIR),

    "model_directory":
        str(MODEL_DIR),

    "regression_model_directory":
        str(REG_MODEL_DIR),

    "classification_model_directory":
        str(CLS_MODEL_DIR),

    "checkpoint_directory":
        str(CHECKPOINT_DIR),

    "metric_directory":
        str(METRIC_DIR),

    "tuning_directory":
        str(TUNING_DIR),

    "prediction_directory":
        str(PREDICTION_DIR),

    "random_split_directory":
        str(SPLIT_DIR),

    "model_family":
        "LightGBM",

    "representation":
        REPRESENTATION,

    "random_seed":
        RANDOM_SEED,

    "settings_hash":
        SETTINGS_HASH,

    "settings_file":
        str(SETTINGS_FILE),

    "code06_configuration":
        str(CODE06_CONFIG_FILE),

    "spectral_preprocessing_configuration":
        str(PREPROCESSING_CONFIG_FILE),

    "feature_manifest":
        str(FEATURE_MANIFEST_FILE),

    "feature_registry":
        str(FEATURE_REGISTRY_FILE),

    "feature_names_file":
        str(FEATURE_NAMES_FILE),

    "all_model_manifest":
        str(ALL_MODEL_MANIFEST),

    "recommended_model_manifest":
        str(RECOMMENDED_MODEL_MANIFEST),

    "regression_model_manifest":
        str(REGRESSION_MANIFEST),

    "classification_model_manifest":
        str(CLASSIFICATION_MANIFEST),

    "recommended_regression_manifest":
        str(RECOMMENDED_REGRESSION_MANIFEST),

    "recommended_classification_manifest":
        str(RECOMMENDED_CLASSIFICATION_MANIFEST),

    "deployment_prediction_script":
        str(DEPLOYMENT_SCRIPT),

    "final_summary":
        str(FINAL_SUMMARY_FILE),

    "all_endpoints_completed":
        all_endpoints_completed,

    "technical_code08_ready":
        summary["technical_code08_ready"],

    "experimental_documentation_review_pending":
        True,

    "application_to_polymer_data_performed":
        False
}

save_json(
    configuration,
    REPORT_DIR / "08_CODE_07_V5_CONFIGURATION.json"
)

save_json(
    configuration,
    INVENTORY / "LATEST_CODE_07_V5_CONFIGURATION.json"
)

save_json(
    summary,
    INVENTORY / "LATEST_CODE_07_V5_SUMMARY.json"
)

# Update the generic Code 7 pointer only when
# the new run is fully completed.

if all_endpoints_completed:

    save_json(
        configuration,
        INVENTORY / "LATEST_CODE_07_CONFIGURATION.json"
    )

    save_json(
        summary,
        INVENTORY / "LATEST_CODE_07_SUMMARY.json"
    )

# =============================================================================
# 33. FINAL EXECUTION REPORT
# =============================================================================

section("CODE 7 V5 FINAL EXECUTION REPORT")

for key, value in summary.items():

    log(f"{key}: {value}")

section("REGRESSION MODEL TEST PERFORMANCE")

if len(regression_models):

    columns = [
        "dataset_id",
        "n_test_groups",
        "random_R2",
        "random_RMSE",
        "random_MAE",
        "recommended_for_application"
    ]

    log(
        regression_models[columns]
        .to_string(index=False)
    )

else:

    log(
        "No completed regression models."
    )

section("TOP CLASSIFICATION MODELS")

if len(classification_models):

    top = classification_models.sort_values(
        [
            "random_AUROC",
            "random_AUPRC_skill"
        ],
        ascending=False
    ).head(20)

    columns = [
        "dataset_id",
        "endpoint_name",
        "random_AUROC",
        "random_AUPRC",
        "random_positive_prevalence",
        "random_AUPRC_skill",
        "random_balanced_accuracy",
        "recommended_for_application"
    ]

    log(
        top[columns]
        .to_string(index=False)
    )

else:

    log(
        "No completed classification models."
    )

section("FINAL OUTPUT LOCATIONS")

log(
    f"Saved models: {MODEL_DIR}"
)

log(
    f"Hyperparameter results: {TUNING_DIR}"
)

log(
    f"Random test metrics: {METRIC_DIR}"
)

log(
    f"Recommended models: "
    f"{RECOMMENDED_MODEL_MANIFEST}"
)

log(
    f"Report directory: {REPORT_DIR}"
)

if summary["technical_code08_ready"]:

    log(
        "\nSTATUS: CODE 7 V5 COMPLETED SUCCESSFULLY"
    )

    log(
        "NEXT: Code 8 - Application to "
        "polymer experimental MS/MS spectra."
    )

elif all_endpoints_completed:

    log(
        "\nSTATUS: TRAINING COMPLETED, "
        "BUT NO MODELS PASSED SCREENING."
    )

else:

    log(
        "\nSTATUS: MODEL DEVELOPMENT INCOMPLETE."
    )

    log(
        "Rerun the same code with the same settings "
        "to resume completed endpoint checkpoints."
    )

log(
    "Previous Code 7 V2, V3 and V4 results have been preserved."
)

log(
    "No automatic browser downloads performed."
)

gc.collect()
