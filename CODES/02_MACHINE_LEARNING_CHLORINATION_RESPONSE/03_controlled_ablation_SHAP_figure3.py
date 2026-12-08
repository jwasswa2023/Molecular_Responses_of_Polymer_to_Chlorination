# ==================================================================================================
# FIGURE 3 — FINAL ML ANALYSIS
#
# 1. PAIRED MS1 vs FULL-INTEGRATED LOPO COMPARISON
# 2. CONTROLLED BLOCK ABLATION
# 3. HELD-OUT SHAP
# 4. REPAIRED APPLICABILITY-DOMAIN ANALYSIS
# 5. FINAL MANUSCRIPT FIGURE 3
# ==================================================================================================
#
# INPUTS
# ------
# Step-3 molecular representations
#
# AND
#
# FIGURE3_FINAL_ML/01_MODEL_VALIDATION_FAST60
#
#
# IMPORTANT
# ---------
# Hyperparameters are NOT retuned here.
#
# We use the 60-iteration globally optimized hyperparameters already selected.
#
# For ablation:
#
#       Full integrated
#       Minus MS1
#       Minus fragments
#       Minus neutral losses
#       Minus signatures
#
# all use the SAME locked Full-integrated Random Forest hyperparameters.
#
#
# SHAP
# ----
# SHAP is calculated only on held-out LOPO observations.
#
# To keep runtime reasonable, a stratified subset of held-out observations
# is explained in each polymer fold.
#
#
# APPLICABILITY DOMAIN
# --------------------
# We now use RAW Euclidean distance in standardized MS1 descriptor space.
#
# We DO NOT transform:
#
#       proximity = 1 / (1 + distance)
#
# because that compressed many observations near 1.
#
# ==================================================================================================


# ==================================================================================================
# 0. INSTALL PACKAGES / MOUNT DRIVE
# ==================================================================================================

import importlib.util
import subprocess
import sys


REQUIRED_PACKAGES = [
    "scikit-learn",
    "shap"
]


for pkg in REQUIRED_PACKAGES:

    module_name = (
        "sklearn"
        if pkg == "scikit-learn"
        else pkg
    )


    if importlib.util.find_spec(
        module_name
    ) is None:

        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                pkg
            ]
        )


from google.colab import drive

drive.mount(
    "/content/drive",
    force_remount=False
)


# ==================================================================================================
# 1. IMPORTS
# ==================================================================================================

from pathlib import Path

import json
import warnings
import time

import numpy as np
import pandas as pd

from scipy import sparse

from scipy.stats import (
    wilcoxon,
    spearmanr
)

from sklearn.impute import SimpleImputer

from sklearn.preprocessing import StandardScaler

from sklearn.feature_selection import (
    SelectKBest,
    chi2
)

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score
)

from sklearn.neighbors import NearestNeighbors


import shap

import matplotlib.pyplot as plt

from matplotlib.gridspec import GridSpec

from matplotlib.colors import LinearSegmentedColormap


warnings.filterwarnings(
    "ignore"
)


# ==================================================================================================
# 2. PATHS
# ==================================================================================================

STUDY_DIR = Path(
    "/content/drive/MyDrive/Colab Notebooks/NEW PLASTIC STUDY"
)


REP_DIR = (
    STUDY_DIR
    / "RESULTS"
    / "MOLECULAR_REPRESENTATION_STEP3"
)


FAST60_DIR = (
    STUDY_DIR
    / "RESULTS"
    / "FIGURE3_FINAL_ML"
    / "01_MODEL_VALIDATION_FAST60"
)


OUTPUT_DIR = (
    STUDY_DIR
    / "RESULTS"
    / "FIGURE3_FINAL_ML"
    / "02_ABLATION_SHAP_FINAL"
)


FIGURE_DIR = (
    STUDY_DIR
    / "RESULTS"
    / "MANUSCRIPT_FINAL_FIGURES"
    / "FIGURE_3_FINAL"
)


OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


FIGURE_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==================================================================================================
# STEP-3 INPUT FILES
# ==================================================================================================

METADATA_FILE = (
    REP_DIR
    / "01_feature_metadata.csv"
)


MS1_FILE = (
    REP_DIR
    / "02_MS1_molecular_descriptors.csv"
)


FRAGMENT_FILE = (
    REP_DIR
    / "05_MS2_fragment_fingerprint.npz"
)


LOSS_FILE = (
    REP_DIR
    / "06_MS2_neutral_loss_fingerprint.npz"
)


SIGNATURE_FILE = (
    REP_DIR
    / "08_interpretable_signature_matrix.csv"
)


TARGET_FILE = (
    REP_DIR
    / "09_model_targets.csv"
)


# ==================================================================================================
# FAST60 FILES
# ==================================================================================================

BEST_PARAMS_FILE = (
    FAST60_DIR
    / "01_GLOBAL_BEST_HYPERPARAMETERS.csv"
)


LOPO_METRICS_FILE = (
    FAST60_DIR
    / "03_LOPO_FIXEDPARAM_FOLD_METRICS.csv"
)


LOPO_PRED_FILE = (
    FAST60_DIR
    / "04_LOPO_FIXEDPARAM_PREDICTIONS.csv"
)


REP_SUMMARY_FILE = (
    FAST60_DIR
    / "05_LOPO_REPRESENTATION_SUMMARY.csv"
)


GENERALIZATION_FILE = (
    FAST60_DIR
    / "08_RANDOM_VS_LOPO_GENERALIZATION.csv"
)


CALIBRATION_FILE = (
    FAST60_DIR
    / "10_LOPO_CALIBRATION_METRICS.csv"
)


FILES_REQUIRED = [

    METADATA_FILE,
    MS1_FILE,
    FRAGMENT_FILE,
    LOSS_FILE,
    SIGNATURE_FILE,
    TARGET_FILE,

    BEST_PARAMS_FILE,
    LOPO_METRICS_FILE,
    LOPO_PRED_FILE,
    REP_SUMMARY_FILE,
    GENERALIZATION_FILE,
    CALIBRATION_FILE
]


for path in FILES_REQUIRED:

    if not path.exists():

        raise FileNotFoundError(
            f"Missing required file:\n{path}"
        )


# ==================================================================================================
# 3. SETTINGS
# ==================================================================================================

RANDOM_SEED = 42


CLASS_ORDER = [

    "Depleted",
    "Persistent",
    "Induced"
]


CLASS_TO_INT = {

    "Depleted": 0,
    "Persistent": 1,
    "Induced": 2
}


INT_TO_CLASS = {

    0: "Depleted",
    1: "Persistent",
    2: "Induced"
}


POLYMER_ORDER = [

    "TPU_Ester",
    "TPU_Ether",
    "TPU_Hard",

    "PET",
    "PCL",
    "PA6",

    "PS",
    "PE",
    "PP",
    "PVC"
]


REPRESENTATION_ORDER = [

    "MS1",
    "MS2 fragments",
    "Neutral losses",
    "Signatures",
    "MS2 integrated",
    "Full integrated"
]


METRIC_COLUMNS = [

    "accuracy",
    "balanced_accuracy",
    "MCC",
    "macro_F1",
    "macro_ROC_AUC",
    "macro_AUPRC"
]


# ==================================================================================================
# SHAP SETTINGS
# ==================================================================================================
#
# Maximum number explained PER CLASS PER held-out polymer.
#
# Maximum total per polymer:
#
#       3 x 100 = 300
#
# Across ten polymers:
#
#       <= 3000 held-out observations.
#
# Increase later if desired.
#
# ==================================================================================================

MAX_SHAP_PER_CLASS_PER_FOLD = 100


MIN_POLYMERS_FOR_MAIN_SHAP = 5


TOP_MS1_FEATURES_FOR_FIGURE = 12


# ==================================================================================================
# APPLICABILITY DOMAIN
# ==================================================================================================

NEAR_ZERO_DISTANCE = 1e-6


# ==================================================================================================
# 4. LOAD EXISTING FAST60 RESULTS
# ==================================================================================================

BEST_PARAMETERS = pd.read_csv(
    BEST_PARAMS_FILE
)


LOPO_METRICS_EXISTING = pd.read_csv(
    LOPO_METRICS_FILE
)


LOPO_PRED_EXISTING = pd.read_csv(
    LOPO_PRED_FILE
)


REPRESENTATION_SUMMARY = pd.read_csv(
    REP_SUMMARY_FILE
)


GENERALIZATION = pd.read_csv(
    GENERALIZATION_FILE
)


CALIBRATION_METRICS = pd.read_csv(
    CALIBRATION_FILE
)


print("=" * 120)
print("FIGURE 3 — ABLATION + SHAP + APPLICABILITY DOMAIN")
print("=" * 120)


# ==================================================================================================
# 5. LOAD REPRESENTATION DATA
# ==================================================================================================

METADATA = pd.read_csv(
    METADATA_FILE
)


MS1_DF = pd.read_csv(
    MS1_FILE
)


SIGNATURE_DF = pd.read_csv(
    SIGNATURE_FILE
)


TARGET = pd.read_csv(
    TARGET_FILE
)


X_FRAGMENT_ALL = sparse.load_npz(
    FRAGMENT_FILE
).tocsr()


X_LOSS_ALL = sparse.load_npz(
    LOSS_FILE
).tocsr()


N = len(
    TARGET
)


if not (

    len(
        METADATA
    )
    ==
    len(
        MS1_DF
    )
    ==
    len(
        SIGNATURE_DF
    )
    ==
    X_FRAGMENT_ALL.shape[
        0
    ]
    ==
    X_LOSS_ALL.shape[
        0
    ]
    ==
    N

):

    raise ValueError(
        "Step-3 matrices are not aligned."
    )


# ==================================================================================================
# 6. COMMON FORMULA-ASSIGNED COHORT
# ==================================================================================================

FORMULA_PRESENT = (

    METADATA[
        "molecularFormula"
    ].notna()

    &

    (
        METADATA[
            "molecularFormula"
        ]
        .astype(str)
        .str.strip()
        !=
        ""
    )
)


COHORT_IDX = np.where(
    FORMULA_PRESENT.to_numpy()
)[
    0
]


METADATA_C = (

    METADATA

    .iloc[
        COHORT_IDX
    ]

    .reset_index(
        drop=True
    )
)


MS1_C = (

    MS1_DF

    .iloc[
        COHORT_IDX
    ]

    .reset_index(
        drop=True
    )
)


SIGNATURE_C = (

    SIGNATURE_DF

    .iloc[
        COHORT_IDX
    ]

    .reset_index(
        drop=True
    )
)


TARGET_C = (

    TARGET

    .iloc[
        COHORT_IDX
    ]

    .reset_index(
        drop=True
    )
)


X_FRAGMENT = (

    X_FRAGMENT_ALL[
        COHORT_IDX,
        :
    ]

    .tocsr()
)


X_LOSS = (

    X_LOSS_ALL[
        COHORT_IDX,
        :
    ]

    .tocsr()
)


print(
    f"Formula-assigned cohort: {len(COHORT_IDX):,}"
)


# ==================================================================================================
# 7. LABELS
# ==================================================================================================

Y_TEXT = (

    TARGET_C[
        "response_class"
    ]

    .astype(str)

    .str.strip()

    .to_numpy()
)


Y = np.asarray(

    [

        CLASS_TO_INT[
            x
        ]

        for x in Y_TEXT
    ],

    dtype=int
)


POLYMERS = (

    TARGET_C[
        "polymer"
    ]

    .astype(str)

    .to_numpy()
)


# ==================================================================================================
# 8. DENSE FEATURE MATRICES
# ==================================================================================================

ID_COLUMNS = {

    "matrix_row",
    "response_feature_id"
}


MS1_FEATURES = [

    c

    for c in MS1_C.columns

    if (

        c not in ID_COLUMNS

        and

        pd.api.types.is_numeric_dtype(
            MS1_C[
                c
            ]
        )
    )
]


for forbidden in [

    "matrix_row",
    "response_feature_id",
    "rt",
    "R"

]:

    if forbidden in MS1_FEATURES:

        MS1_FEATURES.remove(
            forbidden
        )


SIGNATURE_FEATURES = [

    c

    for c in SIGNATURE_C.columns

    if (

        c not in ID_COLUMNS

        and

        pd.api.types.is_numeric_dtype(
            SIGNATURE_C[
                c
            ]
        )
    )
]


for forbidden in [

    "matrix_row",
    "response_feature_id",
    "R"

]:

    if forbidden in SIGNATURE_FEATURES:

        SIGNATURE_FEATURES.remove(
            forbidden
        )


X_MS1_RAW = (

    MS1_C[
        MS1_FEATURES
    ]

    .replace(
        [
            np.inf,
            -np.inf
        ],
        np.nan
    )

    .to_numpy(
        dtype=float
    )
)


X_SIGNATURE_RAW = (

    SIGNATURE_C[
        SIGNATURE_FEATURES
    ]

    .replace(
        [
            np.inf,
            -np.inf
        ],
        np.nan
    )

    .fillna(
        0
    )

    .to_numpy(
        dtype=float
    )
)


print(
    f"MS1 descriptors: {len(MS1_FEATURES)}"
)

print(
    f"Signature features: {len(SIGNATURE_FEATURES)}"
)

print(
    f"Fragment bins: {X_FRAGMENT.shape[1]:,}"
)

print(
    f"Neutral-loss bins: {X_LOSS.shape[1]:,}"
)


# ==================================================================================================
# 9. GENERIC SPARSE FEATURE NAMES
# ==================================================================================================

FRAGMENT_NAMES = np.asarray(

    [

        f"fragment_bin_{i:05d}"

        for i in range(
            X_FRAGMENT.shape[
                1
            ]
        )
    ],

    dtype=object
)


LOSS_NAMES = np.asarray(

    [

        f"neutral_loss_bin_{i:05d}"

        for i in range(
            X_LOSS.shape[
                1
            ]
        )
    ],

    dtype=object
)


# ==================================================================================================
# 10. LOAD LOCKED FULL-INTEGRATED SETTINGS
# ==================================================================================================

FULL_PARAM_ROW = BEST_PARAMETERS[

    BEST_PARAMETERS[
        "representation"
    ]
    ==
    "Full integrated"

].copy()


if len(
    FULL_PARAM_ROW
) != 1:

    raise ValueError(
        "Could not uniquely identify Full integrated hyperparameters."
    )


FULL_PARAM_ROW = FULL_PARAM_ROW.iloc[
    0
]


FULL_PARAMS = json.loads(
    FULL_PARAM_ROW[
        "best_params"
    ]
)


FULL_PRESET = {

    "name":
        FULL_PARAM_ROW[
            "preset"
        ],

    "min_prevalence":
        float(
            FULL_PARAM_ROW[
                "min_prevalence"
            ]
        ),

    "n_fragment_features":
        int(
            FULL_PARAM_ROW[
                "n_fragment_features"
            ]
        ),

    "n_loss_features":
        int(
            FULL_PARAM_ROW[
                "n_loss_features"
            ]
        )
}


print("\nLOCKED FULL-INTEGRATED SETTINGS")
print("--------------------------------")

print(
    FULL_PRESET
)

print(
    FULL_PARAMS
)


# ==================================================================================================
# 11. DENSE PREPROCESSING
# ==================================================================================================

def make_imputer():

    try:

        return SimpleImputer(
            strategy="median",
            keep_empty_features=True
        )

    except TypeError:

        return SimpleImputer(
            strategy="median"
        )


def preprocess_dense_with_names(
    X,
    feature_names,
    train_idx,
    test_idx
):

    X_train = X[
        train_idx
    ]


    X_test = X[
        test_idx
    ]


    imputer = make_imputer()


    X_train = imputer.fit_transform(
        X_train
    )


    X_test = imputer.transform(
        X_test
    )


    scaler = StandardScaler()


    X_train = scaler.fit_transform(
        X_train
    )


    X_test = scaler.transform(
        X_test
    )


    feature_names = np.asarray(
        feature_names,
        dtype=object
    )


    # Fallback for older sklearn versions if empty columns were removed.

    if X_train.shape[
        1
    ] != len(
        feature_names
    ):

        feature_names = np.asarray(

            [

                f"dense_feature_{i}"

                for i in range(
                    X_train.shape[
                        1
                    ]
                )
            ],

            dtype=object
        )


    return (

        sparse.csr_matrix(
            X_train
        ),

        sparse.csr_matrix(
            X_test
        ),

        feature_names
    )


# ==================================================================================================
# 12. SPARSE PREPROCESSING + FEATURE NAMES
# ==================================================================================================

def preprocess_sparse_with_names(
    X,
    raw_feature_names,
    y_train,
    train_idx,
    test_idx,
    min_prevalence,
    max_features
):

    X_train = (

        X[
            train_idx,
            :
        ]

        .tocsr()
    )


    X_test = (

        X[
            test_idx,
            :
        ]

        .tocsr()
    )


    raw_feature_names = np.asarray(
        raw_feature_names,
        dtype=object
    )


    prevalence = (

        np.asarray(

            X_train.getnnz(
                axis=0
            )

        ).ravel()

        /

        X_train.shape[
            0
        ]
    )


    keep = (

        prevalence

        >=

        min_prevalence
    )


    if keep.sum() == 0:

        raise ValueError(
            "No sparse features survived prevalence filtering."
        )


    X_train = X_train[
        :,
        keep
    ]


    X_test = X_test[
        :,
        keep
    ]


    names = raw_feature_names[
        keep
    ]


    k = min(

        int(
            max_features
        ),

        X_train.shape[
            1
        ]
    )


    if X_train.shape[
        1
    ] > k:

        selector = SelectKBest(
            score_func=chi2,
            k=k
        )


        X_train = selector.fit_transform(
            X_train,
            y_train
        )


        X_test = selector.transform(
            X_test
        )


        support = selector.get_support(
            indices=True
        )


        names = names[
            support
        ]


    return (

        X_train.tocsr(),
        X_test.tocsr(),
        names
    )


# ==================================================================================================
# 13. BLOCK BUILDER
# ==================================================================================================

def build_blocks(
    train_idx,
    test_idx,
    y_train,
    blocks_to_include
):

    TRAIN_BLOCKS = []

    TEST_BLOCKS = []

    FEATURE_NAMES = []

    BLOCK_NAMES = []


    # ----------------------------------------------------------------------------------------------
    # MS1
    # ----------------------------------------------------------------------------------------------

    if "MS1" in blocks_to_include:

        Mtr, Mte, names = preprocess_dense_with_names(

            X_MS1_RAW,
            MS1_FEATURES,

            train_idx,
            test_idx
        )


        TRAIN_BLOCKS.append(
            Mtr
        )


        TEST_BLOCKS.append(
            Mte
        )


        FEATURE_NAMES.extend(
            names.tolist()
        )


        BLOCK_NAMES.extend(
            [
                "MS1"
            ]
            *
            len(
                names
            )
        )


    # ----------------------------------------------------------------------------------------------
    # FRAGMENTS
    # ----------------------------------------------------------------------------------------------

    if "Fragments" in blocks_to_include:

        Ftr, Fte, names = preprocess_sparse_with_names(

            X_FRAGMENT,
            FRAGMENT_NAMES,

            y_train,

            train_idx,
            test_idx,

            FULL_PRESET[
                "min_prevalence"
            ],

            FULL_PRESET[
                "n_fragment_features"
            ]
        )


        TRAIN_BLOCKS.append(
            Ftr
        )


        TEST_BLOCKS.append(
            Fte
        )


        FEATURE_NAMES.extend(
            names.tolist()
        )


        BLOCK_NAMES.extend(
            [
                "Fragments"
            ]
            *
            len(
                names
            )
        )


    # ----------------------------------------------------------------------------------------------
    # NEUTRAL LOSSES
    # ----------------------------------------------------------------------------------------------

    if "Neutral losses" in blocks_to_include:

        Ltr, Lte, names = preprocess_sparse_with_names(

            X_LOSS,
            LOSS_NAMES,

            y_train,

            train_idx,
            test_idx,

            FULL_PRESET[
                "min_prevalence"
            ],

            FULL_PRESET[
                "n_loss_features"
            ]
        )


        TRAIN_BLOCKS.append(
            Ltr
        )


        TEST_BLOCKS.append(
            Lte
        )


        FEATURE_NAMES.extend(
            names.tolist()
        )


        BLOCK_NAMES.extend(
            [
                "Neutral losses"
            ]
            *
            len(
                names
            )
        )


    # ----------------------------------------------------------------------------------------------
    # SIGNATURES
    # ----------------------------------------------------------------------------------------------

    if "Signatures" in blocks_to_include:

        Str, Ste, names = preprocess_dense_with_names(

            X_SIGNATURE_RAW,
            SIGNATURE_FEATURES,

            train_idx,
            test_idx
        )


        TRAIN_BLOCKS.append(
            Str
        )


        TEST_BLOCKS.append(
            Ste
        )


        FEATURE_NAMES.extend(
            names.tolist()
        )


        BLOCK_NAMES.extend(
            [
                "Signatures"
            ]
            *
            len(
                names
            )
        )


    if len(
        TRAIN_BLOCKS
    ) == 0:

        raise ValueError(
            "No information blocks selected."
        )


    X_train = sparse.hstack(
        TRAIN_BLOCKS,
        format="csr"
    )


    X_test = sparse.hstack(
        TEST_BLOCKS,
        format="csr"
    )


    return (

        X_train,
        X_test,

        np.asarray(
            FEATURE_NAMES,
            dtype=object
        ),

        np.asarray(
            BLOCK_NAMES,
            dtype=object
        )
    )


# ==================================================================================================
# 14. RANDOM FOREST
# ==================================================================================================

def make_full_rf(
    seed=RANDOM_SEED
):

    return RandomForestClassifier(

        random_state=
            seed,

        n_jobs=
            -1,

        **FULL_PARAMS
    )


# ==================================================================================================
# 15. METRIC FUNCTIONS
# ==================================================================================================

def align_probability_columns(
    model,
    probability,
    n_rows
):

    aligned = np.zeros(

        (
            n_rows,
            len(
                CLASS_ORDER
            )
        ),

        dtype=float
    )


    for model_col, cls in enumerate(
        model.classes_
    ):

        aligned[
            :,
            int(
                cls
            )
        ] = probability[
            :,
            model_col
        ]


    return aligned


def safe_multiclass_auc(
    y_true,
    probability
):

    scores = []


    for class_index in range(
        len(
            CLASS_ORDER
        )
    ):

        y_binary = (

            y_true
            ==
            class_index

        ).astype(int)


        if np.unique(
            y_binary
        ).size < 2:

            continue


        scores.append(

            roc_auc_score(

                y_binary,

                probability[
                    :,
                    class_index
                ]
            )
        )


    return (

        float(
            np.mean(
                scores
            )
        )

        if scores

        else np.nan
    )


def safe_multiclass_auprc(
    y_true,
    probability
):

    scores = []


    for class_index in range(
        len(
            CLASS_ORDER
        )
    ):

        y_binary = (

            y_true
            ==
            class_index

        ).astype(int)


        if y_binary.sum() == 0:

            continue


        scores.append(

            average_precision_score(

                y_binary,

                probability[
                    :,
                    class_index
                ]
            )
        )


    return (

        float(
            np.mean(
                scores
            )
        )

        if scores

        else np.nan
    )


def evaluate_predictions(
    y_true,
    y_pred,
    probability
):

    return {

        "accuracy":
            accuracy_score(
                y_true,
                y_pred
            ),

        "balanced_accuracy":
            balanced_accuracy_score(
                y_true,
                y_pred
            ),

        "MCC":
            matthews_corrcoef(
                y_true,
                y_pred
            ),

        "macro_F1":
            f1_score(

                y_true,
                y_pred,

                average="macro",

                zero_division=0
            ),

        "macro_ROC_AUC":
            safe_multiclass_auc(
                y_true,
                probability
            ),

        "macro_AUPRC":
            safe_multiclass_auprc(
                y_true,
                probability
            )
    }


# ==================================================================================================
# 16. HOLM MULTIPLE-TEST CORRECTION
# ==================================================================================================

def holm_adjust(
    p_values
):

    p_values = np.asarray(
        p_values,
        dtype=float
    )


    n = len(
        p_values
    )


    order = np.argsort(
        p_values
    )


    adjusted_sorted = np.zeros(
        n,
        dtype=float
    )


    running_max = 0.0


    for rank_index, original_index in enumerate(
        order
    ):

        raw_adjusted = (

            (
                n
                -
                rank_index
            )

            *
            p_values[
                original_index
            ]
        )


        running_max = max(
            running_max,
            raw_adjusted
        )


        adjusted_sorted[
            rank_index
        ] = min(
            running_max,
            1.0
        )


    adjusted = np.zeros(
        n,
        dtype=float
    )


    for rank_index, original_index in enumerate(
        order
    ):

        adjusted[
            original_index
        ] = adjusted_sorted[
            rank_index
        ]


    return adjusted


# ==================================================================================================
# 17. PAIRED MS1 vs FULL-INTEGRATED COMPARISON
# ==================================================================================================

print("\n" + "=" * 120)
print("1. PAIRED MS1 vs FULL-INTEGRATED LOPO COMPARISON")
print("=" * 120)


PAIR_BASE = (

    LOPO_METRICS_EXISTING[

        LOPO_METRICS_EXISTING[
            "representation"
        ].isin(
            [
                "MS1",
                "Full integrated"
            ]
        )

    ]

    .copy()
)


PAIR_ROWS = []


for metric in METRIC_COLUMNS:

    pivot = (

        PAIR_BASE

        .pivot(

            index=
                "held_out_polymer",

            columns=
                "representation",

            values=
                metric
        )

        .reindex(
            POLYMER_ORDER
        )

        .dropna()
    )


    ms1 = pivot[
        "MS1"
    ].to_numpy()


    full = pivot[
        "Full integrated"
    ].to_numpy()


    difference = (
        full
        -
        ms1
    )


    if np.allclose(
        difference,
        0
    ):

        stat = 0.0

        p = 1.0


    else:

        stat, p = wilcoxon(

            difference,

            alternative=
                "two-sided",

            zero_method=
                "wilcox"
        )


    PAIR_ROWS.append({

        "metric":
            metric,

        "n_polymers":
            len(
                pivot
            ),

        "MS1_mean":
            np.mean(
                ms1
            ),

        "Full_mean":
            np.mean(
                full
            ),

        "mean_difference_Full_minus_MS1":
            np.mean(
                difference
            ),

        "median_difference_Full_minus_MS1":
            np.median(
                difference
            ),

        "wilcoxon_statistic":
            stat,

        "p_raw":
            p
    })


PAIR_TESTS = pd.DataFrame(
    PAIR_ROWS
)


PAIR_TESTS[
    "p_Holm"
] = holm_adjust(

    PAIR_TESTS[
        "p_raw"
    ].to_numpy()
)


PAIR_TESTS[
    "significant_Holm_0p05"
] = (

    PAIR_TESTS[
        "p_Holm"
    ]
    <
    0.05
)


PAIR_TESTS.to_csv(

    OUTPUT_DIR
    / "01_MS1_vs_FULL_paired_LOPO_tests.csv",

    index=False
)


display(

    PAIR_TESTS.round(
        4
    )
)


# ==================================================================================================
# 18. CONTROLLED ABLATION DEFINITIONS
# ==================================================================================================

ABLATIONS = {

    "Full integrated":
        [
            "MS1",
            "Fragments",
            "Neutral losses",
            "Signatures"
        ],

    "Minus MS1":
        [
            "Fragments",
            "Neutral losses",
            "Signatures"
        ],

    "Minus fragments":
        [
            "MS1",
            "Neutral losses",
            "Signatures"
        ],

    "Minus neutral losses":
        [
            "MS1",
            "Fragments",
            "Signatures"
        ],

    "Minus signatures":
        [
            "MS1",
            "Fragments",
            "Neutral losses"
        ]
}


# ==================================================================================================
# 19. STRATIFIED SHAP SAMPLE
# ==================================================================================================

def choose_shap_rows(
    y_test,
    max_per_class,
    seed
):

    rng = np.random.default_rng(
        seed
    )


    chosen = []


    for class_index in range(
        len(
            CLASS_ORDER
        )
    ):

        idx = np.where(
            y_test
            ==
            class_index
        )[
            0
        ]


        if len(
            idx
        ) == 0:

            continue


        n_take = min(
            max_per_class,
            len(
                idx
            )
        )


        sampled = rng.choice(

            idx,

            size=
                n_take,

            replace=
                False
        )


        chosen.extend(
            sampled.tolist()
        )


    chosen = np.asarray(
        sorted(
            chosen
        ),
        dtype=int
    )


    return chosen


# ==================================================================================================
# 20. NORMALIZE SHAP OUTPUT ACROSS SHAP VERSIONS
# ==================================================================================================

def normalize_multiclass_shap(
    shap_values,
    n_samples,
    n_features,
    n_classes
):

    # ----------------------------------------------------------------------------------------------
    # OLD SHAP:
    #
    # list length = number of classes
    #
    # each:
    #       samples x features
    # ----------------------------------------------------------------------------------------------

    if isinstance(
        shap_values,
        list
    ):

        return [

            np.asarray(
                x
            )

            for x in shap_values
        ]


    arr = np.asarray(
        shap_values
    )


    # ----------------------------------------------------------------------------------------------
    # NEW SHAP:
    #
    # samples x features x classes
    # ----------------------------------------------------------------------------------------------

    if (

        arr.ndim == 3

        and

        arr.shape[
            0
        ]
        ==
        n_samples

        and

        arr.shape[
            1
        ]
        ==
        n_features

        and

        arr.shape[
            2
        ]
        ==
        n_classes

    ):

        return [

            arr[
                :,
                :,
                c
            ]

            for c in range(
                n_classes
            )
        ]


    # ----------------------------------------------------------------------------------------------
    # ALTERNATE:
    #
    # classes x samples x features
    # ----------------------------------------------------------------------------------------------

    if (

        arr.ndim == 3

        and

        arr.shape[
            0
        ]
        ==
        n_classes

        and

        arr.shape[
            1
        ]
        ==
        n_samples

        and

        arr.shape[
            2
        ]
        ==
        n_features

    ):

        return [

            arr[
                c,
                :,
                :
            ]

            for c in range(
                n_classes
            )
        ]


    raise ValueError(

        "Unrecognized SHAP output shape: "
        f"{arr.shape}"
    )


# ==================================================================================================
# 21. RUN CONTROLLED ABLATION + HELD-OUT SHAP
# ==================================================================================================

print("\n" + "=" * 120)
print("2. CONTROLLED ABLATION + HELD-OUT SHAP")
print("=" * 120)


ABLATION_METRIC_ROWS = []

ABLATION_PRED_ROWS = []

SHAP_FEATURE_ROWS = []

SHAP_BLOCK_ROWS = []


for held_out_index, held_out_polymer in enumerate(
    POLYMER_ORDER
):

    print("\n" + "-" * 120)

    print(
        f"HELD OUT: {held_out_polymer}"
    )

    print("-" * 120)


    test_idx = np.where(

        POLYMERS
        ==
        held_out_polymer

    )[
        0
    ]


    train_idx = np.where(

        POLYMERS
        !=
        held_out_polymer

    )[
        0
    ]


    if len(
        test_idx
    ) == 0:

        continue


    y_train = Y[
        train_idx
    ]


    y_test = Y[
        test_idx
    ]


    for ablation_name, blocks in ABLATIONS.items():

        start = time.time()


        X_train, X_test, feature_names, block_names = (

            build_blocks(

                train_idx=
                    train_idx,

                test_idx=
                    test_idx,

                y_train=
                    y_train,

                blocks_to_include=
                    blocks
            )
        )


        model = make_full_rf(

            seed=
                RANDOM_SEED
        )


        model.fit(

            X_train,
            y_train
        )


        pred = model.predict(
            X_test
        )


        probability = model.predict_proba(
            X_test
        )


        probability = align_probability_columns(

            model=
                model,

            probability=
                probability,

            n_rows=
                len(
                    test_idx
                )
        )


        metrics = evaluate_predictions(

            y_true=
                y_test,

            y_pred=
                pred,

            probability=
                probability
        )


        ABLATION_METRIC_ROWS.append({

            "held_out_polymer":
                held_out_polymer,

            "ablation":
                ablation_name,

            "n_features":
                X_train.shape[
                    1
                ],

            **metrics
        })


        for local_i, global_i in enumerate(
            test_idx
        ):

            ABLATION_PRED_ROWS.append({

                "held_out_polymer":
                    held_out_polymer,

                "ablation":
                    ablation_name,

                "matrix_row_cohort":
                    int(
                        global_i
                    ),

                "true_class":
                    INT_TO_CLASS[
                        int(
                            y_test[
                                local_i
                            ]
                        )
                    ],

                "predicted_class":
                    INT_TO_CLASS[
                        int(
                            pred[
                                local_i
                            ]
                        )
                    ],

                "correct":
                    int(

                        y_test[
                            local_i
                        ]

                        ==

                        pred[
                            local_i
                        ]
                    ),

                "confidence":
                    probability[
                        local_i,
                        :
                    ].max()
            })


        print(

            f"{ablation_name:<24s} | "
            f"F1={metrics['macro_F1']:.3f} | "
            f"AUC={metrics['macro_ROC_AUC']:.3f} | "
            f"AUPRC={metrics['macro_AUPRC']:.3f} | "
            f"{X_train.shape[1]:,} features | "
            f"{time.time()-start:.1f}s"
        )


        # ==========================================================================================
        # HELD-OUT SHAP ONLY FOR FULL MODEL
        # ==========================================================================================

        if ablation_name != "Full integrated":

            continue


        shap_local_rows = choose_shap_rows(

            y_test=
                y_test,

            max_per_class=
                MAX_SHAP_PER_CLASS_PER_FOLD,

            seed=
                RANDOM_SEED
                +
                held_out_index
        )


        X_shap = (

            X_test[
                shap_local_rows,
                :
            ]

            .toarray()
        )


        print(
            f"  SHAP held-out sample: {len(shap_local_rows):,}"
        )


        explainer = shap.TreeExplainer(
            model
        )


        try:

            raw_shap = explainer.shap_values(

                X_shap,

                check_additivity=False
            )

        except TypeError:

            raw_shap = explainer.shap_values(
                X_shap
            )


        class_shap = normalize_multiclass_shap(

            shap_values=
                raw_shap,

            n_samples=
                X_shap.shape[
                    0
                ],

            n_features=
                X_shap.shape[
                    1
                ],

            n_classes=
                len(
                    CLASS_ORDER
                )
        )


        # ==========================================================================================
        # FEATURE-LEVEL SHAP
        # ==========================================================================================

        for class_index, class_name in enumerate(
            CLASS_ORDER
        ):

            S = class_shap[
                class_index
            ]


            mean_abs = np.mean(

                np.abs(
                    S
                ),

                axis=0
            )


            mean_signed = np.mean(

                S,

                axis=0
            )


            for feature_index in range(
                len(
                    feature_names
                )
            ):

                SHAP_FEATURE_ROWS.append({

                    "held_out_polymer":
                        held_out_polymer,

                    "response_class":
                        class_name,

                    "feature":
                        feature_names[
                            feature_index
                        ],

                    "information_block":
                        block_names[
                            feature_index
                        ],

                    "mean_abs_SHAP":
                        mean_abs[
                            feature_index
                        ],

                    "mean_signed_SHAP":
                        mean_signed[
                            feature_index
                        ],

                    "n_shap_samples":
                        len(
                            shap_local_rows
                        )
                })


            # ======================================================================================
            # BLOCK SHAP
            #
            # TWO MEASURES:
            #
            # 1. total_abs_contribution:
            #       sum |SHAP| across features within block
            #
            # 2. mean_abs_per_feature:
            #       removes the automatic advantage of larger blocks
            # ======================================================================================

            for block in [

                "MS1",
                "Fragments",
                "Neutral losses",
                "Signatures"
            ]:

                mask = (
                    block_names
                    ==
                    block
                )


                if mask.sum() == 0:

                    continue


                block_abs = np.abs(
                    S[
                        :,
                        mask
                    ]
                )


                total_abs_per_sample = block_abs.sum(
                    axis=1
                )


                SHAP_BLOCK_ROWS.append({

                    "held_out_polymer":
                        held_out_polymer,

                    "response_class":
                        class_name,

                    "information_block":
                        block,

                    "n_features_block":
                        int(
                            mask.sum()
                        ),

                    "mean_total_abs_SHAP":
                        np.mean(
                            total_abs_per_sample
                        ),

                    "mean_abs_SHAP_per_feature":
                        np.mean(
                            block_abs
                        ),

                    "n_shap_samples":
                        len(
                            shap_local_rows
                        )
                })


# ==================================================================================================
# 22. SAVE ABLATION RAW RESULTS
# ==================================================================================================

ABLATION_RESULTS = pd.DataFrame(
    ABLATION_METRIC_ROWS
)


ABLATION_PREDICTIONS = pd.DataFrame(
    ABLATION_PRED_ROWS
)


SHAP_FOLD_FEATURES = pd.DataFrame(
    SHAP_FEATURE_ROWS
)


SHAP_FOLD_BLOCKS = pd.DataFrame(
    SHAP_BLOCK_ROWS
)


ABLATION_RESULTS.to_csv(

    OUTPUT_DIR
    / "02_ablation_LOPO_fold_metrics.csv",

    index=False
)


ABLATION_PREDICTIONS.to_csv(

    OUTPUT_DIR
    / "03_ablation_LOPO_predictions.csv",

    index=False
)


SHAP_FOLD_FEATURES.to_csv(

    OUTPUT_DIR
    / "04_heldout_SHAP_feature_by_fold.csv",

    index=False
)


SHAP_FOLD_BLOCKS.to_csv(

    OUTPUT_DIR
    / "05_heldout_SHAP_block_by_fold.csv",

    index=False
)


# ==================================================================================================
# 23. ABLATION SUMMARY
# ==================================================================================================

ABLATION_SUMMARY_ROWS = []


for ablation_name in ABLATIONS.keys():

    d = ABLATION_RESULTS[

        ABLATION_RESULTS[
            "ablation"
        ]
        ==
        ablation_name

    ]


    row = {

        "ablation":
            ablation_name
    }


    for metric in METRIC_COLUMNS:

        row[
            f"{metric}_mean"
        ] = d[
            metric
        ].mean()


        row[
            f"{metric}_sd"
        ] = d[
            metric
        ].std()


    ABLATION_SUMMARY_ROWS.append(
        row
    )


ABLATION_SUMMARY = pd.DataFrame(
    ABLATION_SUMMARY_ROWS
)


# ==================================================================================================
# 24. PAIRED ABLATION TESTS vs FULL MODEL
# ==================================================================================================

ABLATION_TEST_ROWS = []


for ablation_name in [

    "Minus MS1",
    "Minus fragments",
    "Minus neutral losses",
    "Minus signatures"
]:

    for metric in [

        "balanced_accuracy",
        "MCC",
        "macro_F1",
        "macro_ROC_AUC",
        "macro_AUPRC"
    ]:

        full = (

            ABLATION_RESULTS[

                ABLATION_RESULTS[
                    "ablation"
                ]
                ==
                "Full integrated"

            ][
                [
                    "held_out_polymer",
                    metric
                ]
            ]

            .rename(
                columns={
                    metric:
                        "full"
                }
            )
        )


        reduced = (

            ABLATION_RESULTS[

                ABLATION_RESULTS[
                    "ablation"
                ]
                ==
                ablation_name

            ][
                [
                    "held_out_polymer",
                    metric
                ]
            ]

            .rename(
                columns={
                    metric:
                        "reduced"
                }
            )
        )


        paired = full.merge(

            reduced,

            on=
                "held_out_polymer",

            how=
                "inner"
        )


        loss = (

            paired[
                "full"
            ]

            -

            paired[
                "reduced"
            ]
        ).to_numpy()


        if np.allclose(
            loss,
            0
        ):

            stat = 0

            p = 1.0


        else:

            stat, p = wilcoxon(

                loss,

                alternative=
                    "two-sided",

                zero_method=
                    "wilcox"
            )


        ABLATION_TEST_ROWS.append({

            "ablation":
                ablation_name,

            "metric":
                metric,

            "n_polymers":
                len(
                    paired
                ),

            "mean_performance_loss":
                np.mean(
                    loss
                ),

            "median_performance_loss":
                np.median(
                    loss
                ),

            "wilcoxon_statistic":
                stat,

            "p_raw":
                p
        })


ABLATION_TESTS = pd.DataFrame(
    ABLATION_TEST_ROWS
)


ABLATION_TESTS[
    "p_Holm"
] = holm_adjust(

    ABLATION_TESTS[
        "p_raw"
    ].to_numpy()
)


ABLATION_TESTS[
    "significant_Holm_0p05"
] = (

    ABLATION_TESTS[
        "p_Holm"
    ]
    <
    0.05
)


ABLATION_SUMMARY.to_csv(

    OUTPUT_DIR
    / "06_ablation_summary.csv",

    index=False
)


ABLATION_TESTS.to_csv(

    OUTPUT_DIR
    / "07_ablation_paired_tests_Holm.csv",

    index=False
)


print("\nCONTROLLED ABLATION SUMMARY")

display(

    ABLATION_SUMMARY.round(
        4
    )
)


print("\nPAIRED ABLATION TESTS")

display(

    ABLATION_TESTS.round(
        4
    )
)


# ==================================================================================================
# 25. GLOBAL HELD-OUT SHAP AGGREGATION
# ==================================================================================================

def weighted_mean(
    values,
    weights
):

    values = np.asarray(
        values,
        dtype=float
    )


    weights = np.asarray(
        weights,
        dtype=float
    )


    good = (

        np.isfinite(
            values
        )

        &

        np.isfinite(
            weights
        )

        &

        (
            weights
            >
            0
        )
    )


    if good.sum() == 0:

        return np.nan


    return np.average(

        values[
            good
        ],

        weights=
            weights[
                good
            ]
    )


SHAP_GLOBAL_ROWS = []


for (
    response_class,
    feature,
    information_block

), d in SHAP_FOLD_FEATURES.groupby(

    [
        "response_class",
        "feature",
        "information_block"
    ]
):

    SHAP_GLOBAL_ROWS.append({

        "response_class":
            response_class,

        "feature":
            feature,

        "information_block":
            information_block,

        "mean_abs_SHAP":
            weighted_mean(

                d[
                    "mean_abs_SHAP"
                ],

                d[
                    "n_shap_samples"
                ]
            ),

        "mean_signed_SHAP":
            weighted_mean(

                d[
                    "mean_signed_SHAP"
                ],

                d[
                    "n_shap_samples"
                ]
            ),

        "n_polymers":
            d[
                "held_out_polymer"
            ].nunique(),

        "total_shap_samples":
            d[
                "n_shap_samples"
            ].sum()
    })


SHAP_GLOBAL = pd.DataFrame(
    SHAP_GLOBAL_ROWS
)


SHAP_GLOBAL.to_csv(

    OUTPUT_DIR
    / "08_global_heldout_SHAP_features.csv",

    index=False
)


# ==================================================================================================
# 26. GLOBAL BLOCK SHAP
# ==================================================================================================

SHAP_BLOCK_GLOBAL_ROWS = []


for (
    response_class,
    block

), d in SHAP_FOLD_BLOCKS.groupby(

    [
        "response_class",
        "information_block"
    ]
):

    SHAP_BLOCK_GLOBAL_ROWS.append({

        "response_class":
            response_class,

        "information_block":
            block,

        "mean_total_abs_SHAP":
            weighted_mean(

                d[
                    "mean_total_abs_SHAP"
                ],

                d[
                    "n_shap_samples"
                ]
            ),

        "mean_abs_SHAP_per_feature":
            weighted_mean(

                d[
                    "mean_abs_SHAP_per_feature"
                ],

                d[
                    "n_shap_samples"
                ]
            ),

        "n_polymers":
            d[
                "held_out_polymer"
            ].nunique()
    })


SHAP_BLOCK_GLOBAL = pd.DataFrame(
    SHAP_BLOCK_GLOBAL_ROWS
)


SHAP_BLOCK_GLOBAL.to_csv(

    OUTPUT_DIR
    / "09_global_heldout_SHAP_blocks.csv",

    index=False
)


# ==================================================================================================
# 27. SELECT INTERPRETABLE MS1 SHAP FEATURES FOR FIGURE 3C
# ==================================================================================================

MS1_SHAP = SHAP_GLOBAL[

    (
        SHAP_GLOBAL[
            "information_block"
        ]
        ==
        "MS1"
    )

    &

    (
        SHAP_GLOBAL[
            "n_polymers"
        ]
        >=
        MIN_POLYMERS_FOR_MAIN_SHAP
    )

].copy()


MS1_RANKING = (

    MS1_SHAP

    .groupby(
        "feature"
    )

    .agg(

        overall_mean_abs_SHAP=(
            "mean_abs_SHAP",
            "mean"
        ),

        n_classes=(
            "response_class",
            "nunique"
        ),

        n_polymers_min=(
            "n_polymers",
            "min"
        )
    )

    .reset_index()

    .sort_values(
        "overall_mean_abs_SHAP",
        ascending=False
    )
)


TOP_MS1_FEATURES = (

    MS1_RANKING

    .head(
        TOP_MS1_FEATURES_FOR_FIGURE
    )[
        "feature"
    ]

    .tolist()
)


FIGURE3C_SHAP = MS1_SHAP[

    MS1_SHAP[
        "feature"
    ].isin(
        TOP_MS1_FEATURES
    )

].copy()


MS1_RANKING.to_csv(

    OUTPUT_DIR
    / "10_MS1_SHAP_global_ranking.csv",

    index=False
)


FIGURE3C_SHAP.to_csv(

    OUTPUT_DIR
    / "11_Figure3C_MS1_SHAP.csv",

    index=False
)


print("\nTOP MS1 SHAP FEATURES")

display(

    MS1_RANKING

    .head(
        20
    )

    .round(
        6
    )
)


# ==================================================================================================
# 28. REPAIR APPLICABILITY-DOMAIN ANALYSIS
# ==================================================================================================
#
# Recalculate raw nearest-neighbor distance using each LOPO fold.
#
# Important:
#
#     distance = Euclidean distance in standardized MS1 descriptor space
#
# Smaller = more similar to the training molecular-descriptor space.
#
# ==================================================================================================

print("\n" + "=" * 120)
print("3. REPAIRED APPLICABILITY-DOMAIN ANALYSIS")
print("=" * 120)


FULL_EXISTING_PRED = LOPO_PRED_EXISTING[

    LOPO_PRED_EXISTING[
        "representation"
    ]
    ==
    "Full integrated"

].copy()


AD_ROWS = []


for held_out_polymer in POLYMER_ORDER:

    test_idx = np.where(

        POLYMERS
        ==
        held_out_polymer

    )[
        0
    ]


    train_idx = np.where(

        POLYMERS
        !=
        held_out_polymer

    )[
        0
    ]


    X_train = X_MS1_RAW[
        train_idx
    ]


    X_test = X_MS1_RAW[
        test_idx
    ]


    imputer = make_imputer()


    X_train = imputer.fit_transform(
        X_train
    )


    X_test = imputer.transform(
        X_test
    )


    scaler = StandardScaler()


    X_train = scaler.fit_transform(
        X_train
    )


    X_test = scaler.transform(
        X_test
    )


    NN = NearestNeighbors(

        n_neighbors=
            1,

        metric=
            "euclidean",

        n_jobs=
            -1
    )


    NN.fit(
        X_train
    )


    distance, neighbor_idx = NN.kneighbors(
        X_test
    )


    distance = distance[
        :,
        0
    ]


    neighbor_idx = neighbor_idx[
        :,
        0
    ]


    # Existing predictions for this polymer.

    pred_poly = FULL_EXISTING_PRED[

        FULL_EXISTING_PRED[
            "held_out_polymer"
        ]
        ==
        held_out_polymer

    ].copy()


    pred_poly = pred_poly.sort_values(
        "matrix_row_cohort"
    )


    # Safety alignment check.

    expected_rows = np.sort(
        test_idx
    )


    actual_rows = pred_poly[
        "matrix_row_cohort"
    ].to_numpy(
        dtype=int
    )


    if not np.array_equal(
        expected_rows,
        actual_rows
    ):

        raise ValueError(

            f"Prediction alignment failed for "
            f"{held_out_polymer}"
        )


    order = np.argsort(
        test_idx
    )


    distance = distance[
        order
    ]


    neighbor_idx = neighbor_idx[
        order
    ]


    for local_position in range(
        len(
            pred_poly
        )
    ):

        row = pred_poly.iloc[
            local_position
        ]


        nearest_training_global_index = train_idx[
            neighbor_idx[
                local_position
            ]
        ]


        AD_ROWS.append({

            "held_out_polymer":
                held_out_polymer,

            "matrix_row_cohort":
                int(
                    row[
                        "matrix_row_cohort"
                    ]
                ),

            "true_class":
                row[
                    "true_class"
                ],

            "predicted_class":
                row[
                    "predicted_class"
                ],

            "correct":
                int(
                    row[
                        "correct"
                    ]
                ),

            "confidence":
                float(
                    row[
                        "confidence"
                    ]
                ),

            "nearest_training_MS1_distance":
                float(
                    distance[
                        local_position
                    ]
                ),

            "nearest_training_polymer":
                POLYMERS[
                    nearest_training_global_index
                ],

            "nearest_training_cohort_row":
                int(
                    nearest_training_global_index
                )
        })


AD_RAW = pd.DataFrame(
    AD_ROWS
)


# ==================================================================================================
# 29. DISTANCE GROUPS
# ==================================================================================================
#
# Keep exact / essentially identical descriptor matches together.
#
# Then divide remaining distances into four quantile groups.
#
# ==================================================================================================

AD_RAW[
    "distance_group"
] = pd.Series(

    [
        None
    ]
    *
    len(
        AD_RAW
    ),

    dtype=
        "object"
)


near_zero_mask = (

    AD_RAW[
        "nearest_training_MS1_distance"
    ]
    <=
    NEAR_ZERO_DISTANCE
)


AD_RAW.loc[

    near_zero_mask,

    "distance_group"

] = "Exact/near match"


positive = AD_RAW.loc[

    ~near_zero_mask,

    "nearest_training_MS1_distance"

].copy()


if len(
    positive
) > 0:

    try:

        nonzero_groups = pd.qcut(

            positive,

            q=
                4,

            labels=[
                "Near",
                "Intermediate",
                "Far",
                "Farthest"
            ],

            duplicates=
                "drop"
        )


        AD_RAW.loc[

            positive.index,

            "distance_group"

        ] = nonzero_groups.astype(
            str
        )


    except Exception:

        # Fallback: use percentile ranks.

        ranks = positive.rank(
            method="average",
            pct=True
        )


        def rank_group(
            x
        ):

            if x <= 0.25:

                return "Near"

            elif x <= 0.50:

                return "Intermediate"

            elif x <= 0.75:

                return "Far"

            return "Farthest"


        AD_RAW.loc[

            positive.index,

            "distance_group"

        ] = ranks.apply(
            rank_group
        )


AD_ORDER = [

    "Exact/near match",
    "Near",
    "Intermediate",
    "Far",
    "Farthest"
]


AD_RAW[
    "distance_group"
] = pd.Categorical(

    AD_RAW[
        "distance_group"
    ],

    categories=
        AD_ORDER,

    ordered=
        True
)


# ==================================================================================================
# 30. AD SUMMARY
# ==================================================================================================

AD_SUMMARY = (

    AD_RAW

    .groupby(

        "distance_group",

        observed=
            False
    )

    .agg(

        n=(
            "correct",
            "size"
        ),

        median_distance=(
            "nearest_training_MS1_distance",
            "median"
        ),

        mean_distance=(
            "nearest_training_MS1_distance",
            "mean"
        ),

        empirical_accuracy=(
            "correct",
            "mean"
        ),

        mean_confidence=(
            "confidence",
            "mean"
        )
    )

    .reset_index()
)


AD_SUMMARY = AD_SUMMARY[

    AD_SUMMARY[
        "n"
    ]
    >
    0

].copy()


# ==================================================================================================
# 31. DISTANCE ASSOCIATIONS
# ==================================================================================================

rho_correct, p_correct = spearmanr(

    AD_RAW[
        "nearest_training_MS1_distance"
    ],

    AD_RAW[
        "correct"
    ]
)


rho_confidence, p_confidence = spearmanr(

    AD_RAW[
        "nearest_training_MS1_distance"
    ],

    AD_RAW[
        "confidence"
    ]
)


AD_ASSOCIATION = pd.DataFrame(

    [

        {

            "outcome":
                "prediction_correctness",

            "spearman_rho":
                rho_correct,

            "p":
                p_correct
        },

        {

            "outcome":
                "prediction_confidence",

            "spearman_rho":
                rho_confidence,

            "p":
                p_confidence
        }
    ]
)


AD_RAW.to_csv(

    OUTPUT_DIR
    / "12_repaired_AD_raw_predictions.csv",

    index=False
)


AD_SUMMARY.to_csv(

    OUTPUT_DIR
    / "13_repaired_AD_distance_groups.csv",

    index=False
)


AD_ASSOCIATION.to_csv(

    OUTPUT_DIR
    / "14_repaired_AD_spearman_tests.csv",

    index=False
)


print("\nREPAIRED AD SUMMARY")

display(

    AD_SUMMARY.round(
        4
    )
)


print("\nDISTANCE ASSOCIATIONS")

display(

    AD_ASSOCIATION.round(
        4
    )
)


# ==================================================================================================
# 32. CREATE ABLATION SI FIGURE
# ==================================================================================================

FULL_BASELINE = (

    ABLATION_RESULTS[

        ABLATION_RESULTS[
            "ablation"
        ]
        ==
        "Full integrated"

    ][
        [
            "held_out_polymer",
            "macro_F1"
        ]
    ]

    .rename(
        columns={
            "macro_F1":
                "full_macro_F1"
        }
    )
)


ABLATION_DELTA = (

    ABLATION_RESULTS

    .merge(

        FULL_BASELINE,

        on=
            "held_out_polymer",

        how=
            "left"
    )
)


ABLATION_DELTA[
    "macro_F1_loss"
] = (

    ABLATION_DELTA[
        "full_macro_F1"
    ]

    -

    ABLATION_DELTA[
        "macro_F1"
    ]
)


ABLATION_PLOT = (

    ABLATION_DELTA[

        ABLATION_DELTA[
            "ablation"
        ]
        !=
        "Full integrated"

    ]

    .groupby(
        "ablation"
    )

    .agg(

        mean_loss=(
            "macro_F1_loss",
            "mean"
        ),

        sd_loss=(
            "macro_F1_loss",
            "std"
        )
    )

    .reset_index()

    .sort_values(
        "mean_loss",
        ascending=True
    )
)


fig_ab, ax_ab = plt.subplots(

    figsize=(
        7.2,
        4.8
    )
)


ax_ab.barh(

    np.arange(
        len(
            ABLATION_PLOT
        )
    ),

    ABLATION_PLOT[
        "mean_loss"
    ],

    xerr=
        ABLATION_PLOT[
            "sd_loss"
        ],

    capsize=
        3
)


ax_ab.set_yticks(

    np.arange(
        len(
            ABLATION_PLOT
        )
    )
)


ax_ab.set_yticklabels(

    ABLATION_PLOT[
        "ablation"
    ]
)


ax_ab.axvline(

    0,

    linewidth=
        1
)


ax_ab.set_xlabel(

    "Loss in LOPO macro F1 after block removal"
)


ax_ab.set_ylabel(
    ""
)


ax_ab.spines[
    [
        "top",
        "right"
    ]
].set_visible(
    False
)


fig_ab.tight_layout()


fig_ab.savefig(

    OUTPUT_DIR
    / "FigureS_ablation_macroF1.png",

    dpi=
        600,

    bbox_inches=
        "tight"
)


fig_ab.savefig(

    OUTPUT_DIR
    / "FigureS_ablation_macroF1.pdf",

    bbox_inches=
        "tight"
)


plt.show()


# ==================================================================================================
# 33. FINAL FIGURE 3 — PREPARE PANEL A
# ==================================================================================================

REP_PLOT = (

    REPRESENTATION_SUMMARY

    .set_index(
        "representation"
    )

    .reindex(
        REPRESENTATION_ORDER
    )
)


# ==================================================================================================
# 34. FINAL FIGURE 3 — PREPARE PANEL C
# ==================================================================================================

SHAP_PIVOT = (

    FIGURE3C_SHAP

    .pivot(

        index=
            "feature",

        columns=
            "response_class",

        values=
            "mean_abs_SHAP"
    )

    .reindex(
        columns=
            CLASS_ORDER
    )
)


SHAP_OVERALL_ORDER = (

    MS1_RANKING

    .set_index(
        "feature"
    )

    .loc[
        TOP_MS1_FEATURES
    ]

    .sort_values(
        "overall_mean_abs_SHAP",
        ascending=True
    )

    .index
)


SHAP_PIVOT = SHAP_PIVOT.reindex(
    SHAP_OVERALL_ORDER
)


# ==================================================================================================
# FRIENDLY FEATURE LABELS
# ==================================================================================================

FRIENDLY_NAMES = {

    "H_C":
        "H/C",

    "O_C":
        "O/C",

    "N_C":
        "N/C",

    "S_C":
        "S/C",

    "P_C":
        "P/C",

    "Cl_C":
        "Cl/C",

    "halogen_C":
        "Halogen/C",

    "mz":
        "m/z",

    "mass":
        "m/z",

    "DBE":
        "DBE",

    "NOSC":
        "NOSC",

    "total_halogen":
        "Total halogen",

    "contains_Cl":
        "Contains Cl",

    "carbon_count":
        "C count",

    "hydrogen_count":
        "H count",

    "oxygen_count":
        "O count",

    "nitrogen_count":
        "N count",

    "chlorine_count":
        "Cl count"
}


SHAP_LABELS = [

    FRIENDLY_NAMES.get(
        feature,
        feature
    )

    for feature in SHAP_PIVOT.index
]


# ==================================================================================================
# 35. FIGURE STYLE
# ==================================================================================================

BLUE = "#3C91E6"

GREEN = "#20B94B"

ORANGE = "#FDB515"

WHITE = "#FFFFFF"


SHAP_CMAP = LinearSegmentedColormap.from_list(

    "shap_blue",

    [
        WHITE,
        BLUE
    ]
)


plt.rcParams.update({

    "font.family":
        "DejaVu Sans",

    "font.size":
        12.5,

    "axes.labelsize":
        14,

    "axes.titlesize":
        14,

    "xtick.labelsize":
        11.5,

    "ytick.labelsize":
        11.5,

    "legend.fontsize":
        10.5,

    "axes.linewidth":
        1.0,

    "figure.facecolor":
        "white",

    "axes.facecolor":
        "white"
})


# ==================================================================================================
# 36. CREATE FINAL FOUR-PANEL FIGURE 3
# ==================================================================================================

fig = plt.figure(

    figsize=(
        14.4,
        10.5
    ),

    facecolor=
        "white"
)


GS = GridSpec(

    2,
    2,

    figure=
        fig,

    left=
        0.085,

    right=
        0.965,

    bottom=
        0.09,

    top=
        0.94,

    wspace=
        0.33,

    hspace=
        0.40
)


AX_A = fig.add_subplot(
    GS[
        0,
        0
    ]
)


AX_B = fig.add_subplot(
    GS[
        0,
        1
    ]
)


AX_C = fig.add_subplot(
    GS[
        1,
        0
    ]
)


AX_D = fig.add_subplot(
    GS[
        1,
        1
    ]
)


# ==================================================================================================
# 37. PANEL A — LOPO PERFORMANCE ACROSS REPRESENTATIONS
# ==================================================================================================

Y_A = np.arange(
    len(
        REPRESENTATION_ORDER
    )
)


BAR_H = 0.20


A_METRICS = [

    (
        "macro_F1_mean",
        "macro_F1_sd",
        BLUE,
        "Macro F1"
    ),

    (
        "macro_ROC_AUC_mean",
        "macro_ROC_AUC_sd",
        GREEN,
        "ROC-AUC"
    ),

    (
        "macro_AUPRC_mean",
        "macro_AUPRC_sd",
        ORANGE,
        "AUPRC"
    )
]


A_OFFSETS = [

    -BAR_H,
    0,
    BAR_H
]


for (
    mean_col,
    sd_col,
    color,
    label

), offset in zip(

    A_METRICS,
    A_OFFSETS
):

    AX_A.barh(

        Y_A
        +
        offset,

        REP_PLOT[
            mean_col
        ],

        xerr=
            REP_PLOT[
                sd_col
            ],

        height=
            BAR_H,

        color=
            color,

        alpha=
            0.95,

        capsize=
            2,

        label=
            label
    )


AX_A.set_yticks(
    Y_A
)


AX_A.set_yticklabels(
    REPRESENTATION_ORDER
)


AX_A.invert_yaxis()


AX_A.set_xlim(
    0,
    1
)


AX_A.set_xlabel(

    "LOPO performance"
)


AX_A.legend(

    frameon=
        False,

    ncol=
        3,

    loc=
        "lower center",

    bbox_to_anchor=
        (
            0.53,
            1.02
        )
)


AX_A.grid(

    axis=
        "x",

    alpha=
        0.18
)


# ==================================================================================================
# 38. PANEL B — RANDOM SPLIT vs LOPO
# ==================================================================================================

B_METRICS = [

    (
        "macro_F1_mean",
        "Macro F1"
    ),

    (
        "balanced_accuracy_mean",
        "Balanced\naccuracy"
    ),

    (
        "MCC_mean",
        "MCC"
    ),

    (
        "macro_ROC_AUC_mean",
        "ROC-AUC"
    ),

    (
        "macro_AUPRC_mean",
        "AUPRC"
    )
]


RANDOM_ROW = GENERALIZATION[

    GENERALIZATION[
        "validation"
    ]
    ==
    "Random split"

].iloc[
    0
]


LOPO_ROWS = GENERALIZATION[

    GENERALIZATION[
        "validation"
    ]
    !=
    "Random split"

]


if len(
    LOPO_ROWS
) != 1:

    raise ValueError(
        "Could not uniquely identify LOPO row in generalization table."
    )


LOPO_ROW = LOPO_ROWS.iloc[
    0
]


X_B = np.arange(
    len(
        B_METRICS
    )
)


WIDTH_B = 0.34


RANDOM_VALUES = [

    RANDOM_ROW[
        column
    ]

    for column, _ in B_METRICS
]


LOPO_VALUES = [

    LOPO_ROW[
        column
    ]

    for column, _ in B_METRICS
]


RANDOM_SD = [

    RANDOM_ROW[
        column.replace(
            "_mean",
            "_sd"
        )
    ]

    for column, _ in B_METRICS
]


LOPO_SD = [

    LOPO_ROW[
        column.replace(
            "_mean",
            "_sd"
        )
    ]

    for column, _ in B_METRICS
]


AX_B.bar(

    X_B
    -
    WIDTH_B / 2,

    RANDOM_VALUES,

    yerr=
        RANDOM_SD,

    width=
        WIDTH_B,

    color=
        BLUE,

    capsize=
        2,

    label=
        "Random split"
)


AX_B.bar(

    X_B
    +
    WIDTH_B / 2,

    LOPO_VALUES,

    yerr=
        LOPO_SD,

    width=
        WIDTH_B,

    color=
        GREEN,

    capsize=
        2,

    label=
        "LOPO (unseen polymer)"
)


AX_B.set_xticks(
    X_B
)


AX_B.set_xticklabels(

    [

        label

        for _, label in B_METRICS
    ],

    rotation=
        24,

    ha=
        "right"
)


AX_B.set_ylim(
    0,
    1
)


AX_B.set_ylabel(
    "Performance"
)


AX_B.legend(
    frameon=False
)


AX_B.grid(

    axis=
        "y",

    alpha=
        0.18
)


# ==================================================================================================
# 39. PANEL C — HELD-OUT SHAP
# ==================================================================================================

SHAP_VALUES = SHAP_PIVOT.to_numpy(
    dtype=float
)


IM_C = AX_C.imshow(

    SHAP_VALUES,

    aspect=
        "auto",

    cmap=
        SHAP_CMAP,

    vmin=
        0
)


AX_C.set_xticks(

    np.arange(
        len(
            CLASS_ORDER
        )
    )
)


AX_C.set_xticklabels(
    CLASS_ORDER
)


AX_C.set_yticks(

    np.arange(
        len(
            SHAP_LABELS
        )
    )
)


AX_C.set_yticklabels(
    SHAP_LABELS
)


MAX_SHAP = np.nanmax(
    SHAP_VALUES
)


for i in range(
    SHAP_VALUES.shape[
        0
    ]
):

    for j in range(
        SHAP_VALUES.shape[
            1
        ]
    ):

        value = SHAP_VALUES[
            i,
            j
        ]


        if not np.isfinite(
            value
        ):

            continue


        AX_C.text(

            j,
            i,

            f"{value:.3f}",

            ha=
                "center",

            va=
                "center",

            fontsize=
                9.4,

            color=
                (
                    "white"

                    if (
                        MAX_SHAP > 0
                        and
                        value
                        >
                        0.65
                        *
                        MAX_SHAP
                    )

                    else "black"
                )
        )


CB_C = fig.colorbar(

    IM_C,

    ax=
        AX_C,

    fraction=
        0.040,

    pad=
        0.035
)


CB_C.set_label(

    "Mean |SHAP|",

    fontsize=
        11
)


AX_C.set_xlabel(

    "Predicted response class"
)


AX_C.set_ylabel(

    "Molecular descriptor"
)


# ==================================================================================================
# 40. PANEL D — SIX-REPRESENTATION LOPO UNCERTAINTY / CALIBRATION BAR CHART
# Same held-out predictions as Panel A. Two metrics, no post-hoc calibration.
# ==================================================================================================
UQ_FILE = FAST60_DIR / "13_LOPO_UQ_CALIBRATION_ALL_SIX_POOLED.csv"
if not UQ_FILE.exists():
    raise FileNotFoundError(f"Run the modified ML script first: {UQ_FILE}")
UQ = pd.read_csv(UQ_FILE).set_index("representation").reindex(REPRESENTATION_ORDER)
if UQ[["ECE", "error_detection_AUROC"]].isna().any().any():
    raise ValueError("Missing ECE or error-detection AUROC for a representation")
xd = np.arange(len(REPRESENTATION_ORDER))
width = 0.38
AX_D.bar(xd-width/2, UQ["ECE"].to_numpy(), width, label="ECE (lower better)", color="#5A83AD")
AX_D.bar(xd+width/2, UQ["error_detection_AUROC"].to_numpy(), width,
         label="Error-detection AUROC (higher better)", color="#E2A25C")
AX_D.set_xticks(xd)
AX_D.set_xticklabels(["MS1", "Fragments", "Neutral\nlosses", "Signatures",
                      "MS2\nintegrated", "Full\nintegrated"], rotation=25, ha="right")
AX_D.set_ylabel("LOPO uncertainty / calibration metric")
AX_D.set_ylim(0, max(1.05, float(np.nanmax(UQ[["ECE", "error_detection_AUROC"]].to_numpy()))*1.15))
AX_D.legend(frameon=False, fontsize=8, loc="upper left")
AX_D.grid(axis="y", alpha=0.16)
AX_D.set_axisbelow(True)
UQ.reset_index().to_csv(OUTPUT_DIR / "14_Figure3D_six_representation_UQ_calibration.csv", index=False)

# ==================================================================================================
# 41. PANEL LETTERS
# ==================================================================================================

PANEL_LETTER_SIZE = 20


for ax, letter in [

    (
        AX_A,
        "A"
    ),

    (
        AX_B,
        "B"
    ),

    (
        AX_C,
        "C"
    ),

    (
        AX_D,
        "D"
    )

]:

    ax.text(

        -0.12,
        1.055,

        letter,

        transform=
            ax.transAxes,

        fontsize=
            PANEL_LETTER_SIZE,

        fontweight=
            "bold",

        va=
            "top"
    )


# ==================================================================================================
# 42. CLEAN SPINES
# ==================================================================================================

for ax in [

    AX_A,
    AX_B,
    AX_C,
    AX_D

]:

    ax.spines[
        [
            "top",
            "right"
        ]
    ].set_visible(
        False
    )


# ==================================================================================================
# 43. SAVE FINAL FIGURE 3
# ==================================================================================================

PNG_FILE = (
    FIGURE_DIR
    / "Figure3_FINAL_ML.png"
)


PDF_FILE = (
    FIGURE_DIR
    / "Figure3_FINAL_ML.pdf"
)


SVG_FILE = (
    FIGURE_DIR
    / "Figure3_FINAL_ML.svg"
)


TIFF_FILE = (
    FIGURE_DIR
    / "Figure3_FINAL_ML.tiff"
)


fig.savefig(

    PNG_FILE,

    dpi=
        600,

    bbox_inches=
        "tight",

    facecolor=
        "white"
)


fig.savefig(

    PDF_FILE,

    bbox_inches=
        "tight",

    facecolor=
        "white"
)


fig.savefig(

    SVG_FILE,

    bbox_inches=
        "tight",

    facecolor=
        "white"
)


fig.savefig(

    TIFF_FILE,

    dpi=
        600,

    bbox_inches=
        "tight",

    facecolor=
        "white",

    pil_kwargs={
        "compression":
            "tiff_lzw"
    }
)


plt.show()


# ==================================================================================================
# 44. FINAL SUMMARY
# ==================================================================================================

print("\n" + "=" * 120)
print("FIGURE 3 ANALYSIS COMPLETE")
print("=" * 120)


print(
    f"""
ANALYSIS OUTPUTS
================

{OUTPUT_DIR}


KEY FILES
=========

01_MS1_vs_FULL_paired_LOPO_tests.csv

02_ablation_LOPO_fold_metrics.csv

03_ablation_LOPO_predictions.csv

04_heldout_SHAP_feature_by_fold.csv

05_heldout_SHAP_block_by_fold.csv

06_ablation_summary.csv

07_ablation_paired_tests_Holm.csv

08_global_heldout_SHAP_features.csv

09_global_heldout_SHAP_blocks.csv

10_MS1_SHAP_global_ranking.csv

11_Figure3C_MS1_SHAP.csv

12_repaired_AD_raw_predictions.csv

13_repaired_AD_distance_groups.csv

14_repaired_AD_spearman_tests.csv

FigureS_ablation_macroF1.png
FigureS_ablation_macroF1.pdf


FINAL FIGURE 3
==============

{FIGURE_DIR}

Figure3_FINAL_ML.png
Figure3_FINAL_ML.pdf
Figure3_FINAL_ML.svg
Figure3_FINAL_ML.tiff


FIGURE 3 PANELS
===============

A
LOPO performance across molecular representations.

B
Random-split interpolation versus transfer to an unseen polymer.

C
Held-out SHAP importance of interpretable MS1 molecular descriptors.

D
Model accuracy and confidence as distance from the nearest
training molecule increases.


IMPORTANT TERMINOLOGY
=====================

The current LOPO analysis uses hyperparameters optimized once
using grouped cross-validation and then locked.

Therefore describe it as:

    LOPO evaluation with globally optimized hyperparameters

or:

    cross-polymer LOPO transfer evaluation

Do NOT call this particular run:

    strict nested LOPO


CONTROLLED ABLATION
===================

All ablation models use the SAME locked Full-integrated RF
hyperparameters.

This isolates the effect of removing an information block rather
than retuning a different model for every ablation.


HELD-OUT SHAP
=============

SHAP explanations are calculated only on held-out polymer
observations.

The main Figure 3C uses interpretable MS1 descriptors.

Full feature-level and block-level SHAP results are retained
for Supporting Information.
"""
)