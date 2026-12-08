# ==================================================================================================
# FIGURE 3 — FAST FINAL ML WORKFLOW
# GLOBAL GROUPED HYPERPARAMETER OPTIMIZATION + FIXED-PARAMETER LOPO
# RANDOM-SPLIT COMPARATOR + CALIBRATION + APPLICABILITY DOMAIN
# ==================================================================================================
#
# WHY THIS VERSION IS FASTER
# --------------------------
# OLD APPROACH:
#   For every representation
#       For every held-out polymer
#           Tune hyperparameters again
#           Fit final fold model
#
# NEW APPROACH:
#   For every representation
#       Run ONE grouped hyperparameter search using 60 candidate configurations
#       Save best configuration
#
#   Then:
#       Reuse that locked configuration in every LOPO fold
#
#
# IMPORTANT TERMINOLOGY
# ---------------------
# This is:
#
#   LOPO evaluation using globally optimized hyperparameters
#
# It is NOT:
#
#   strict nested LOPO
#
# because hyperparameter optimization is performed once using the complete
# multi-polymer dataset under GroupKFold.
#
# ==================================================================================================


# ==================================================================================================
# 0. INSTALL / MOUNT
# ==================================================================================================

import importlib.util
import subprocess
import sys


required_packages = [
    "scikit-learn"
]


for pkg in required_packages:

    module_name = pkg.replace(
        "-",
        "_"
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
from scipy.stats import randint

from sklearn.model_selection import (
    GroupKFold,
    ParameterSampler,
    train_test_split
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


OUTPUT_DIR = (
    STUDY_DIR
    / "RESULTS"
    / "FIGURE3_FINAL_ML"
    / "01_MODEL_VALIDATION_FAST60"
)


OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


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


REQUIRED_FILES = [

    METADATA_FILE,
    MS1_FILE,
    FRAGMENT_FILE,
    LOSS_FILE,
    SIGNATURE_FILE,
    TARGET_FILE
]


for path in REQUIRED_FILES:

    if not path.exists():

        raise FileNotFoundError(
            f"Missing required Step-3 file:\n{path}"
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


REPRESENTATIONS = [

    "MS1",
    "MS2 fragments",
    "Neutral losses",
    "Signatures",
    "MS2 integrated",
    "Full integrated"
]


# ==================================================================================================
# HYPERPARAMETER TUNING SETTINGS
# ==================================================================================================
#
# USER-REQUESTED:
#
#       60 random configurations PER representation.
#
# IMPORTANT:
#
# For sparse representations, the 60 trials jointly sample:
#
#       RF hyperparameters
#       +
#       sparse representation preset
#
# We do NOT run:
#
#       60 RF trials x 3 presets
#
# because that would become 180 configurations.
#
# ==================================================================================================

N_TUNING_ITERATIONS = 60


# Five polymer-grouped folds gives more stable global tuning.
# Change to 3 if runtime remains high.

N_GROUP_CV_FOLDS = 5


# ==================================================================================================
# RANDOM-SPLIT BENCHMARK
# ==================================================================================================

N_RANDOM_REPEATS = 5


RANDOM_TEST_SIZE = 0.20


# ==================================================================================================
# SPARSE REPRESENTATION PRESETS
# ==================================================================================================

REPRESENTATION_PRESETS = [

    {

        "name":
            "compact",

        "min_prevalence":
            0.005,

        "n_fragment_features":
            600,

        "n_loss_features":
            350
    },


    {

        "name":
            "standard",

        "min_prevalence":
            0.010,

        "n_fragment_features":
            1200,

        "n_loss_features":
            700
    },


    {

        "name":
            "expanded",

        "min_prevalence":
            0.020,

        "n_fragment_features":
            2000,

        "n_loss_features":
            1200
    }
]


# ==================================================================================================
# RANDOM FOREST SEARCH SPACE
# ==================================================================================================

RF_DISTRIBUTION = {

    "n_estimators":
        randint(
            300,
            1001
        ),

    "max_depth":
        [
            None,
            8,
            10,
            15,
            20,
            30,
            40
        ],

    "min_samples_split":
        randint(
            2,
            16
        ),

    "min_samples_leaf":
        randint(
            1,
            11
        ),

    "max_features":
        [
            "sqrt",
            "log2",
            0.20,
            0.40,
            0.60
        ],

    "class_weight":
        [
            "balanced",
            "balanced_subsample"
        ]
}


# ==================================================================================================
# 4. LOAD REPRESENTATIONS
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
        "Step-3 representations are not aligned."
    )


print(
    "=" * 120
)

print(
    "FIGURE 3 — FAST ML VALIDATION WITH 60-ITERATION GLOBAL TUNING"
)

print(
    "=" * 120
)


print(
    f"\nAll Step-3 rows: {N:,}"
)


# ==================================================================================================
# 5. COMMON FORMULA-ASSIGNED COHORT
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
        .astype(
            str
        )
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


print(
    f"Formula-assigned common cohort: {len(COHORT_IDX):,}"
)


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


# ==================================================================================================
# 6. LABELS
# ==================================================================================================

Y_TEXT = (

    TARGET_C[
        "response_class"
    ]

    .astype(
        str
    )

    .str.strip()

    .to_numpy()
)


unknown = sorted(

    set(
        Y_TEXT
    )

    -

    set(
        CLASS_ORDER
    )
)


if unknown:

    raise ValueError(
        f"Unexpected response classes: {unknown}"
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

    .astype(
        str
    )

    .to_numpy()
)


# ==================================================================================================
# 7. DENSE REPRESENTATIONS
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


# Explicit leakage / shortcut protection.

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
    f"\nMS1 predictors: {X_MS1_RAW.shape[1]}"
)


print(
    f"Signature predictors: {X_SIGNATURE_RAW.shape[1]}"
)


print(
    f"Fragment bins: {X_FRAGMENT.shape[1]:,}"
)


print(
    f"Neutral-loss bins: {X_LOSS.shape[1]:,}"
)


# ==================================================================================================
# 8. DENSE PREPROCESSING
# ==================================================================================================

def preprocess_dense(
    X,
    train_idx,
    test_idx
):

    X_train = X[
        train_idx
    ]


    X_test = X[
        test_idx
    ]


    imputer = SimpleImputer(
        strategy="median"
    )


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


    return (

        sparse.csr_matrix(
            X_train
        ),

        sparse.csr_matrix(
            X_test
        )
    )


# ==================================================================================================
# 9. SPARSE PREPROCESSING
# ==================================================================================================

def preprocess_sparse(
    X,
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


    n_train = X_train.shape[
        0
    ]


    prevalence = (

        np.asarray(

            X_train.getnnz(
                axis=0
            )

        ).ravel()

        /

        n_train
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

            score_func=
                chi2,

            k=
                k
        )


        X_train = selector.fit_transform(

            X_train,
            y_train
        )


        X_test = selector.transform(
            X_test
        )


    return (

        X_train.tocsr(),
        X_test.tocsr()
    )


# ==================================================================================================
# 10. REPRESENTATION BUILDER
# ==================================================================================================

def build_representation(
    representation,
    train_idx,
    test_idx,
    y_train,
    preset
):

    # ----------------------------------------------------------------------------------------------
    # MS1
    # ----------------------------------------------------------------------------------------------

    if representation == "MS1":

        return preprocess_dense(

            X_MS1_RAW,
            train_idx,
            test_idx
        )


    # ----------------------------------------------------------------------------------------------
    # INTERPRETABLE SIGNATURES
    # ----------------------------------------------------------------------------------------------

    if representation == "Signatures":

        return preprocess_dense(

            X_SIGNATURE_RAW,
            train_idx,
            test_idx
        )


    # ----------------------------------------------------------------------------------------------
    # MS2 FRAGMENTS
    # ----------------------------------------------------------------------------------------------

    if representation == "MS2 fragments":

        return preprocess_sparse(

            X_FRAGMENT,
            y_train,

            train_idx,
            test_idx,

            preset[
                "min_prevalence"
            ],

            preset[
                "n_fragment_features"
            ]
        )


    # ----------------------------------------------------------------------------------------------
    # NEUTRAL LOSSES
    # ----------------------------------------------------------------------------------------------

    if representation == "Neutral losses":

        return preprocess_sparse(

            X_LOSS,
            y_train,

            train_idx,
            test_idx,

            preset[
                "min_prevalence"
            ],

            preset[
                "n_loss_features"
            ]
        )


    # ----------------------------------------------------------------------------------------------
    # MS2 INTEGRATED
    # ----------------------------------------------------------------------------------------------

    if representation == "MS2 integrated":

        Ftr, Fte = preprocess_sparse(

            X_FRAGMENT,
            y_train,

            train_idx,
            test_idx,

            preset[
                "min_prevalence"
            ],

            preset[
                "n_fragment_features"
            ]
        )


        Ltr, Lte = preprocess_sparse(

            X_LOSS,
            y_train,

            train_idx,
            test_idx,

            preset[
                "min_prevalence"
            ],

            preset[
                "n_loss_features"
            ]
        )


        return (

            sparse.hstack(
                [
                    Ftr,
                    Ltr
                ],
                format="csr"
            ),

            sparse.hstack(
                [
                    Fte,
                    Lte
                ],
                format="csr"
            )
        )


    # ----------------------------------------------------------------------------------------------
    # FULL INTEGRATED
    # ----------------------------------------------------------------------------------------------

    if representation == "Full integrated":

        Mtr, Mte = preprocess_dense(

            X_MS1_RAW,

            train_idx,
            test_idx
        )


        Ftr, Fte = preprocess_sparse(

            X_FRAGMENT,
            y_train,

            train_idx,
            test_idx,

            preset[
                "min_prevalence"
            ],

            preset[
                "n_fragment_features"
            ]
        )


        Ltr, Lte = preprocess_sparse(

            X_LOSS,
            y_train,

            train_idx,
            test_idx,

            preset[
                "min_prevalence"
            ],

            preset[
                "n_loss_features"
            ]
        )


        Str, Ste = preprocess_dense(

            X_SIGNATURE_RAW,

            train_idx,
            test_idx
        )


        return (

            sparse.hstack(
                [
                    Mtr,
                    Ftr,
                    Ltr,
                    Str
                ],
                format="csr"
            ),

            sparse.hstack(
                [
                    Mte,
                    Fte,
                    Lte,
                    Ste
                ],
                format="csr"
            )
        )


    raise ValueError(
        f"Unknown representation: {representation}"
    )


# ==================================================================================================
# 11. MODEL HELPERS
# ==================================================================================================

def make_rf(
    params,
    seed=RANDOM_SEED
):

    return RandomForestClassifier(

        random_state=
            seed,

        n_jobs=
            -1,

        **params
    )


# ==================================================================================================
# 12. METRIC HELPERS
# ==================================================================================================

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

        ).astype(
            int
        )


        if np.unique(
            y_binary
        ).size < 2:

            continue


        score = roc_auc_score(

            y_binary,

            probability[
                :,
                class_index
            ]
        )


        scores.append(
            score
        )


    if len(
        scores
    ) == 0:

        return np.nan


    return float(
        np.mean(
            scores
        )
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

        ).astype(
            int
        )


        if y_binary.sum() == 0:

            continue


        score = average_precision_score(

            y_binary,

            probability[
                :,
                class_index
            ]
        )


        scores.append(
            score
        )


    if len(
        scores
    ) == 0:

        return np.nan


    return float(
        np.mean(
            scores
        )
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

                average=
                    "macro",

                zero_division=
                    0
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


# ==================================================================================================
# 13. GENERATE THE 60 RF CANDIDATES
# ==================================================================================================
#
# SAME 60 RF candidate sets are used for each representation.
#
# Sparse representations additionally sample one of the three
# representation presets during each trial.
#
# ==================================================================================================

RF_CANDIDATES = list(

    ParameterSampler(

        RF_DISTRIBUTION,

        n_iter=
            N_TUNING_ITERATIONS,

        random_state=
            RANDOM_SEED
    )
)


# ==================================================================================================
# 14. GLOBAL GROUPED HYPERPARAMETER TUNING
# ==================================================================================================

def globally_tune_representation(
    representation
):

    print(
        "\n"
        +
        "=" * 120
    )


    print(
        f"GLOBAL TUNING — {representation}"
    )


    print(
        "=" * 120
    )


    unique_polymers = np.unique(
        POLYMERS
    )


    n_splits = min(

        N_GROUP_CV_FOLDS,

        len(
            unique_polymers
        )
    )


    group_cv = GroupKFold(
        n_splits=
            n_splits
    )


    # ----------------------------------------------------------------------------------------------
    # Dense-only representations:
    #
    # preset does not matter.
    # ----------------------------------------------------------------------------------------------

    dense_only = (

        representation

        in

        [
            "MS1",
            "Signatures"
        ]
    )


    rng = np.random.default_rng(
        RANDOM_SEED
    )


    tuning_rows = []


    for trial_index, params in enumerate(
        RF_CANDIDATES,
        start=1
    ):

        # ------------------------------------------------------------------------------------------
        # Choose ONE sparse preset for this iteration.
        #
        # Therefore:
        #
        #       60 iterations = 60 total tested configurations.
        #
        # NOT:
        #
        #       60 x 3 presets.
        # ------------------------------------------------------------------------------------------

        if dense_only:

            preset = REPRESENTATION_PRESETS[
                1
            ]


        else:

            preset_index = int(

                rng.integers(
                    0,
                    len(
                        REPRESENTATION_PRESETS
                    )
                )
            )


            preset = REPRESENTATION_PRESETS[
                preset_index
            ]


        fold_scores = []


        fold_balanced_accuracy = []


        for fold_number, (
            train_idx,
            val_idx

        ) in enumerate(

            group_cv.split(

                np.zeros(
                    len(
                        Y
                    )
                ),

                Y,

                groups=
                    POLYMERS
            ),

            start=1
        ):

            y_train = Y[
                train_idx
            ]


            y_val = Y[
                val_idx
            ]


            X_train, X_val = build_representation(

                representation,

                train_idx,
                val_idx,

                y_train,

                preset
            )


            model = make_rf(

                params=
                    params,

                seed=
                    RANDOM_SEED
            )


            model.fit(

                X_train,
                y_train
            )


            pred = model.predict(
                X_val
            )


            macro_f1 = f1_score(

                y_val,
                pred,

                average=
                    "macro",

                zero_division=
                    0
            )


            balanced_acc = balanced_accuracy_score(

                y_val,
                pred
            )


            fold_scores.append(
                macro_f1
            )


            fold_balanced_accuracy.append(
                balanced_acc
            )


        mean_macro_f1 = float(

            np.mean(
                fold_scores
            )
        )


        sd_macro_f1 = float(

            np.std(
                fold_scores,
                ddof=1
            )
        )


        mean_balanced_accuracy = float(

            np.mean(
                fold_balanced_accuracy
            )
        )


        tuning_rows.append({

            "representation":
                representation,

            "trial":
                trial_index,

            "preset":
                preset[
                    "name"
                ],

            "min_prevalence":
                preset[
                    "min_prevalence"
                ],

            "n_fragment_features":
                preset[
                    "n_fragment_features"
                ],

            "n_loss_features":
                preset[
                    "n_loss_features"
                ],

            "params_json":
                json.dumps(
                    params
                ),

            "mean_macro_F1":
                mean_macro_f1,

            "sd_macro_F1":
                sd_macro_f1,

            "mean_balanced_accuracy":
                mean_balanced_accuracy
        })


        print(

            f"Trial {trial_index:02d}/{N_TUNING_ITERATIONS} | "
            f"preset={preset['name']:<8s} | "
            f"F1={mean_macro_f1:.4f} | "
            f"BalAcc={mean_balanced_accuracy:.4f}"
        )


    tuning_table = pd.DataFrame(
        tuning_rows
    )


    # ----------------------------------------------------------------------------------------------
    # Primary selection metric:
    #
    #   macro F1
    #
    # Secondary tie-breaker:
    #
    #   balanced accuracy
    #
    # ----------------------------------------------------------------------------------------------

    tuning_table = (

        tuning_table

        .sort_values(

            [
                "mean_macro_F1",
                "mean_balanced_accuracy"
            ],

            ascending=[
                False,
                False
            ]
        )

        .reset_index(
            drop=True
        )
    )


    best = tuning_table.iloc[
        0
    ]


    best_params = json.loads(

        best[
            "params_json"
        ]
    )


    best_preset = {

        "name":
            best[
                "preset"
            ],

        "min_prevalence":
            float(
                best[
                    "min_prevalence"
                ]
            ),

        "n_fragment_features":
            int(
                best[
                    "n_fragment_features"
                ]
            ),

        "n_loss_features":
            int(
                best[
                    "n_loss_features"
                ]
            )
    }


    print(
        "\nBEST CONFIGURATION"
    )


    print(
        "------------------"
    )


    print(
        f"Representation: {representation}"
    )


    print(
        f"Preset: {best_preset['name']}"
    )


    print(
        f"Mean grouped-CV macro F1: {best['mean_macro_F1']:.4f}"
    )


    print(
        f"Mean grouped-CV balanced accuracy: {best['mean_balanced_accuracy']:.4f}"
    )


    print(
        f"RF parameters: {best_params}"
    )


    return (

        best_preset,
        best_params,
        tuning_table
    )


# ==================================================================================================
# 15. RUN GLOBAL TUNING ONCE PER REPRESENTATION
# ==================================================================================================

GLOBAL_BEST = {}


ALL_GLOBAL_TUNING = []


BEST_PARAMETER_ROWS = []


print(
    "\n"
    +
    "#" * 120
)


print(
    "STAGE 1 — GLOBAL GROUPED HYPERPARAMETER OPTIMIZATION"
)


print(
    "#" * 120
)


for representation in REPRESENTATIONS:

    start = time.time()


    best_preset, best_params, tuning_table = (

        globally_tune_representation(
            representation
        )
    )


    GLOBAL_BEST[
        representation
    ] = {

        "preset":
            best_preset,

        "params":
            best_params
    }


    ALL_GLOBAL_TUNING.append(
        tuning_table
    )


    BEST_PARAMETER_ROWS.append({

        "representation":
            representation,

        "preset":
            best_preset[
                "name"
            ],

        "min_prevalence":
            best_preset[
                "min_prevalence"
            ],

        "n_fragment_features":
            best_preset[
                "n_fragment_features"
            ],

        "n_loss_features":
            best_preset[
                "n_loss_features"
            ],

        "best_params":
            json.dumps(
                best_params
            ),

        "best_grouped_CV_macro_F1":
            float(
                tuning_table.iloc[
                    0
                ][
                    "mean_macro_F1"
                ]
            ),

        "best_grouped_CV_balanced_accuracy":
            float(
                tuning_table.iloc[
                    0
                ][
                    "mean_balanced_accuracy"
                ]
            ),

        "tuning_time_seconds":
            time.time()
            -
            start
    })


ALL_GLOBAL_TUNING = pd.concat(

    ALL_GLOBAL_TUNING,

    ignore_index=True
)


BEST_PARAMETERS = pd.DataFrame(
    BEST_PARAMETER_ROWS
)


# ==================================================================================================
# 16. SAVE TUNING RESULTS IMMEDIATELY
# ==================================================================================================

ALL_GLOBAL_TUNING.to_csv(

    OUTPUT_DIR
    / "00_GLOBAL_60ITER_TUNING_ALL_RESULTS.csv",

    index=False
)


BEST_PARAMETERS.to_csv(

    OUTPUT_DIR
    / "01_GLOBAL_BEST_HYPERPARAMETERS.csv",

    index=False
)


print(
    "\n"
    +
    "=" * 120
)


print(
    "BEST HYPERPARAMETERS BY REPRESENTATION"
)


print(
    "=" * 120
)


display(

    BEST_PARAMETERS[
        [
            "representation",
            "preset",
            "best_grouped_CV_macro_F1",
            "best_grouped_CV_balanced_accuracy",
            "best_params"
        ]
    ]

    .round(
        4
    )
)


# ==================================================================================================
# 17. APPLICABILITY-DOMAIN PROXIMITY
# ==================================================================================================

def calculate_ms1_proximity(
    train_idx,
    test_idx
):

    X_train = X_MS1_RAW[
        train_idx
    ]


    X_test = X_MS1_RAW[
        test_idx
    ]


    imputer = SimpleImputer(
        strategy="median"
    )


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


    nn = NearestNeighbors(

        n_neighbors=
            1,

        metric=
            "euclidean",

        n_jobs=
            -1
    )


    nn.fit(
        X_train
    )


    distance, _ = nn.kneighbors(
        X_test
    )


    distance = distance[
        :,
        0
    ]


    proximity = (

        1.0

        /

        (
            1.0
            +
            distance
        )
    )


    return (

        distance,
        proximity
    )


# ==================================================================================================
# 18. LOPO USING LOCKED BEST HYPERPARAMETERS
# ==================================================================================================

LOPO_METRIC_ROWS = []


LOPO_PRED_ROWS = []


print(
    "\n"
    +
    "#" * 120
)


print(
    "STAGE 2 — LOPO WITH LOCKED GLOBAL HYPERPARAMETERS"
)


print(
    "#" * 120
)


for representation in REPRESENTATIONS:

    print(
        "\n"
        +
        "=" * 120
    )


    print(
        f"LOPO — {representation}"
    )


    print(
        "=" * 120
    )


    best_preset = GLOBAL_BEST[
        representation
    ][
        "preset"
    ]


    best_params = GLOBAL_BEST[
        representation
    ][
        "params"
    ]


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


        if len(
            test_idx
        ) == 0:

            continue


        start = time.time()


        y_train = Y[
            train_idx
        ]


        y_test = Y[
            test_idx
        ]


        X_train, X_test = build_representation(

            representation,

            train_idx,
            test_idx,

            y_train,

            best_preset
        )


        model = make_rf(

            params=
                best_params,

            seed=
                RANDOM_SEED
        )


        model.fit(

            X_train,
            y_train
        )


        y_pred = model.predict(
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
                y_pred,

            probability=
                probability
        )


        LOPO_METRIC_ROWS.append({

            "representation":
                representation,

            "held_out_polymer":
                held_out_polymer,

            "n_train":
                len(
                    train_idx
                ),

            "n_test":
                len(
                    test_idx
                ),

            "preset":
                best_preset[
                    "name"
                ],

            **metrics
        })


        # ------------------------------------------------------------------------------------------
        # Applicability-domain calculation only for the final integrated representation.
        # ------------------------------------------------------------------------------------------

        if representation == "Full integrated":

            distance, proximity = calculate_ms1_proximity(

                train_idx,
                test_idx
            )


        else:

            distance = np.full(

                len(
                    test_idx
                ),

                np.nan
            )


            proximity = np.full(

                len(
                    test_idx
                ),

                np.nan
            )


        confidence = probability.max(
            axis=1
        )


        for local_i, global_i in enumerate(
            test_idx
        ):

            LOPO_PRED_ROWS.append({

                "representation":
                    representation,

                "held_out_polymer":
                    held_out_polymer,

                "matrix_row_cohort":
                    int(
                        global_i
                    ),

                "response_feature_id":
                    METADATA_C.iloc[
                        global_i
                    ].get(
                        "response_feature_id",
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
                            y_pred[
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

                        y_pred[
                            local_i
                        ]
                    ),

                "p_Depleted":
                    probability[
                        local_i,
                        0
                    ],

                "p_Persistent":
                    probability[
                        local_i,
                        1
                    ],

                "p_Induced":
                    probability[
                        local_i,
                        2
                    ],

                "confidence":
                    confidence[
                        local_i
                    ],

                "nearest_training_MS1_distance":
                    distance[
                        local_i
                    ],

                "nearest_training_MS1_proximity":
                    proximity[
                        local_i
                    ]
            })


        print(

            f"{held_out_polymer:<12s} | "
            f"F1={metrics['macro_F1']:.3f} | "
            f"BalAcc={metrics['balanced_accuracy']:.3f} | "
            f"MCC={metrics['MCC']:.3f} | "
            f"AUC={metrics['macro_ROC_AUC']:.3f} | "
            f"AUPRC={metrics['macro_AUPRC']:.3f} | "
            f"{time.time()-start:.1f}s"
        )


LOPO_METRICS = pd.DataFrame(
    LOPO_METRIC_ROWS
)


LOPO_PREDICTIONS = pd.DataFrame(
    LOPO_PRED_ROWS
)



# ==================================================================================================
# ALL SIX REPRESENTATIONS: OUT-OF-POLYMER UNCERTAINTY AND CALIBRATION
# Derived exclusively from the same LOPO probability predictions used in Panel A.
# No test-set calibration fitting. Lower ECE/Brier/NLL is better;
# higher error-detection AUROC is better (0.5 = random error ranking).
# ==================================================================================================
from sklearn.metrics import roc_auc_score as _uq_auc

def _uq_metrics(frame, n_bins=10):
    p = frame[["p_Depleted", "p_Persistent", "p_Induced"]].to_numpy(float)
    y = frame["true_class"].map(CLASS_TO_INT).to_numpy(int)
    if not np.isfinite(p).all() or not np.allclose(p.sum(axis=1), 1, atol=1e-5):
        raise ValueError("Invalid saved class probabilities in LOPO predictions")
    p = np.clip(p, 1e-15, 1.0)
    p /= p.sum(axis=1, keepdims=True)
    conf = p.max(axis=1)
    correct = (p.argmax(axis=1) == y).astype(int)
    entropy = -(p * np.log(p)).sum(axis=1) / np.log(p.shape[1])
    # Uncertainty is predictive entropy; target is whether a prediction is wrong.
    error = 1 - correct
    error_auc = (_uq_auc(error, entropy) if np.unique(error).size == 2 else np.nan)
    edges = np.linspace(0, 1, n_bins + 1)
    bucket = np.minimum(np.searchsorted(edges, conf, side="right") - 1, n_bins - 1)
    ece = sum(np.mean(bucket == b) * abs(correct[bucket == b].mean() - conf[bucket == b].mean())
              for b in range(n_bins) if np.any(bucket == b))
    onehot = np.eye(3)[y]
    return dict(n=len(y), ECE=float(ece), multiclass_Brier=float(np.mean(np.sum((p-onehot)**2,axis=1))),
                NLL=float(np.mean(-np.log(p[np.arange(len(y)), y]))),
                normalized_entropy=float(entropy.mean()),
                error_detection_AUROC=float(error_auc),
                accuracy=float(correct.mean()), mean_confidence=float(conf.mean()),
                error_rate=float(error.mean()))

UQ_FOLD_ROWS = []
UQ_POOLED_ROWS = []
for representation in REPRESENTATIONS:
    # The original script defines REPRESENTATIONS as names; accept dictionaries too.
    name = representation["name"] if isinstance(representation, dict) else representation
    d = LOPO_PREDICTIONS.loc[LOPO_PREDICTIONS["representation"] == name]
    if d.empty:
        raise ValueError(f"Missing LOPO predictions for {name}")
    UQ_POOLED_ROWS.append({"representation": name, **_uq_metrics(d)})
    for polymer, fold in d.groupby("held_out_polymer"):
        UQ_FOLD_ROWS.append({"representation": name, "held_out_polymer": polymer, **_uq_metrics(fold)})
UQ_POOLED = pd.DataFrame(UQ_POOLED_ROWS)
UQ_FOLDS = pd.DataFrame(UQ_FOLD_ROWS)
UQ_POOLED.to_csv(OUTPUT_DIR / "13_LOPO_UQ_CALIBRATION_ALL_SIX_POOLED.csv", index=False)
UQ_FOLDS.to_csv(OUTPUT_DIR / "14_LOPO_UQ_CALIBRATION_ALL_SIX_BY_POLYMER.csv", index=False)
print("\nSix-representation LOPO calibration and uncertainty (pooled):")
print(UQ_POOLED.to_string(index=False))

# ==================================================================================================
# 19. LOPO SUMMARY
# ==================================================================================================

METRIC_COLUMNS = [

    "accuracy",
    "balanced_accuracy",
    "MCC",
    "macro_F1",
    "macro_ROC_AUC",
    "macro_AUPRC"
]


LOPO_SUMMARY_ROWS = []


for representation in REPRESENTATIONS:

    d = LOPO_METRICS[

        LOPO_METRICS[
            "representation"
        ]
        ==
        representation

    ].copy()


    row = {

        "representation":
            representation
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


    LOPO_SUMMARY_ROWS.append(
        row
    )


LOPO_SUMMARY = pd.DataFrame(
    LOPO_SUMMARY_ROWS
)


# ==================================================================================================
# 20. RANDOM-SPLIT BENCHMARK
# ==================================================================================================
#
# IMPORTANT:
#
# We DO NOT retune for every random split.
#
# We reuse the globally optimized Full-integrated settings.
#
# ==================================================================================================

RANDOM_METRIC_ROWS = []


RANDOM_PRED_ROWS = []


all_indices = np.arange(
    len(
        Y
    )
)


FULL_PRESET = GLOBAL_BEST[
    "Full integrated"
][
    "preset"
]


FULL_PARAMS = GLOBAL_BEST[
    "Full integrated"
][
    "params"
]


print(
    "\n"
    +
    "#" * 120
)


print(
    "STAGE 3 — RANDOM-SPLIT INTERPOLATION BENCHMARK"
)


print(
    "#" * 120
)


for repeat in range(
    N_RANDOM_REPEATS
):

    seed = (

        RANDOM_SEED
        +
        repeat
    )


    train_idx, test_idx = train_test_split(

        all_indices,

        test_size=
            RANDOM_TEST_SIZE,

        random_state=
            seed,

        stratify=
            Y
    )


    y_train = Y[
        train_idx
    ]


    y_test = Y[
        test_idx
    ]


    X_train, X_test = build_representation(

        "Full integrated",

        train_idx,
        test_idx,

        y_train,

        FULL_PRESET
    )


    model = make_rf(

        params=
            FULL_PARAMS,

        seed=
            seed
    )


    model.fit(

        X_train,
        y_train
    )


    y_pred = model.predict(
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
            y_pred,

        probability=
            probability
    )


    RANDOM_METRIC_ROWS.append({

        "repeat":
            repeat
            +
            1,

        "seed":
            seed,

        **metrics
    })


    confidence = probability.max(
        axis=1
    )


    for local_i, global_i in enumerate(
        test_idx
    ):

        RANDOM_PRED_ROWS.append({

            "repeat":
                repeat
                +
                1,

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
                        y_pred[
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

                    y_pred[
                        local_i
                    ]
                ),

            "confidence":
                confidence[
                    local_i
                ]
        })


    print(

        f"Repeat {repeat+1:<2d} | "
        f"F1={metrics['macro_F1']:.3f} | "
        f"BalAcc={metrics['balanced_accuracy']:.3f} | "
        f"MCC={metrics['MCC']:.3f} | "
        f"AUC={metrics['macro_ROC_AUC']:.3f} | "
        f"AUPRC={metrics['macro_AUPRC']:.3f}"
    )


RANDOM_METRICS = pd.DataFrame(
    RANDOM_METRIC_ROWS
)


RANDOM_PREDICTIONS = pd.DataFrame(
    RANDOM_PRED_ROWS
)


# ==================================================================================================
# 21. RANDOM vs LOPO GENERALIZATION COMPARISON
# ==================================================================================================

FULL_LOPO = LOPO_METRICS[

    LOPO_METRICS[
        "representation"
    ]
    ==
    "Full integrated"

].copy()


GENERALIZATION_ROWS = []


for validation_name, d in [

    (
        "Random split",
        RANDOM_METRICS
    ),

    (
        "LOPO",
        FULL_LOPO
    )
]:

    row = {

        "validation":
            validation_name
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


    GENERALIZATION_ROWS.append(
        row
    )


GENERALIZATION_COMPARISON = pd.DataFrame(
    GENERALIZATION_ROWS
)


# ==================================================================================================
# 22. CALIBRATION / CONFIDENCE
# ==================================================================================================

FULL_PRED = LOPO_PREDICTIONS[

    LOPO_PREDICTIONS[
        "representation"
    ]
    ==
    "Full integrated"

].copy()


CONFIDENCE_BINS = np.linspace(
    0,
    1,
    11
)


FULL_PRED[
    "confidence_bin"
] = pd.cut(

    FULL_PRED[
        "confidence"
    ],

    bins=
        CONFIDENCE_BINS,

    include_lowest=
        True
)


CALIBRATION = (

    FULL_PRED

    .groupby(

        "confidence_bin",

        observed=
            False
    )

    .agg(

        n=(
            "correct",
            "size"
        ),

        mean_confidence=(
            "confidence",
            "mean"
        ),

        empirical_accuracy=(
            "correct",
            "mean"
        )
    )

    .reset_index()
)


CALIBRATION = CALIBRATION[

    CALIBRATION[
        "n"
    ]
    >
    0

].copy()


ECE = (

    (
        CALIBRATION[
            "n"
        ]

        /

        CALIBRATION[
            "n"
        ].sum()
    )

    *

    np.abs(

        CALIBRATION[
            "mean_confidence"
        ]

        -

        CALIBRATION[
            "empirical_accuracy"
        ]
    )

).sum()


Y_ONEHOT = np.eye(
    len(
        CLASS_ORDER
    )
)[

    FULL_PRED[
        "true_class"
    ]

    .map(
        CLASS_TO_INT
    )

    .to_numpy()
]


P_MATRIX = FULL_PRED[

    [
        "p_Depleted",
        "p_Persistent",
        "p_Induced"
    ]

].to_numpy()


BRIER = np.mean(

    np.sum(

        (
            P_MATRIX
            -
            Y_ONEHOT
        )
        **
        2,

        axis=
            1
    )
)


CALIBRATION_METRICS = pd.DataFrame(

    [

        {

            "ECE":
                ECE,

            "multiclass_Brier":
                BRIER,

            "mean_confidence":
                FULL_PRED[
                    "confidence"
                ].mean(),

            "empirical_accuracy":
                FULL_PRED[
                    "correct"
                ].mean()
        }
    ]
)


# ==================================================================================================
# 23. APPLICABILITY DOMAIN
# ==================================================================================================

AD = FULL_PRED.dropna(

    subset=[
        "nearest_training_MS1_proximity"
    ]

).copy()


AD[
    "proximity_group"
] = pd.qcut(

    AD[
        "nearest_training_MS1_proximity"
    ],

    q=
        5,

    duplicates=
        "drop"
)


AD_SUMMARY = (

    AD

    .groupby(

        "proximity_group",

        observed=
            False
    )

    .agg(

        n=(
            "correct",
            "size"
        ),

        mean_proximity=(
            "nearest_training_MS1_proximity",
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


# More readable ordinal labels.

AD_SUMMARY = AD_SUMMARY.sort_values(
    "mean_proximity"
).reset_index(
    drop=True
)


AD_LABELS = [

    "Lowest",
    "Low",
    "Medium",
    "High",
    "Highest"
]


if len(
    AD_SUMMARY
) == len(
    AD_LABELS
):

    AD_SUMMARY[
        "proximity_group_label"
    ] = AD_LABELS


else:

    AD_SUMMARY[
        "proximity_group_label"
    ] = [

        f"Q{i+1}"

        for i in range(
            len(
                AD_SUMMARY
            )
        )
    ]


# ==================================================================================================
# 24. SAVE EVERYTHING
# ==================================================================================================

BEST_PARAMETERS.to_csv(

    OUTPUT_DIR
    / "01_GLOBAL_BEST_HYPERPARAMETERS.csv",

    index=False
)


ALL_GLOBAL_TUNING.to_csv(

    OUTPUT_DIR
    / "02_GLOBAL_60ITER_TUNING_ALL_RESULTS.csv",

    index=False
)


LOPO_METRICS.to_csv(

    OUTPUT_DIR
    / "03_LOPO_FIXEDPARAM_FOLD_METRICS.csv",

    index=False
)


LOPO_PREDICTIONS.to_csv(

    OUTPUT_DIR
    / "04_LOPO_FIXEDPARAM_PREDICTIONS.csv",

    index=False
)


LOPO_SUMMARY.to_csv(

    OUTPUT_DIR
    / "05_LOPO_REPRESENTATION_SUMMARY.csv",

    index=False
)


RANDOM_METRICS.to_csv(

    OUTPUT_DIR
    / "06_RANDOM_SPLIT_METRICS.csv",

    index=False
)


RANDOM_PREDICTIONS.to_csv(

    OUTPUT_DIR
    / "07_RANDOM_SPLIT_PREDICTIONS.csv",

    index=False
)


GENERALIZATION_COMPARISON.to_csv(

    OUTPUT_DIR
    / "08_RANDOM_VS_LOPO_GENERALIZATION.csv",

    index=False
)


CALIBRATION.to_csv(

    OUTPUT_DIR
    / "09_LOPO_CALIBRATION_BINS.csv",

    index=False
)


CALIBRATION_METRICS.to_csv(

    OUTPUT_DIR
    / "10_LOPO_CALIBRATION_METRICS.csv",

    index=False
)


AD.to_csv(

    OUTPUT_DIR
    / "11_LOPO_PREDICTIONS_WITH_APPLICABILITY_DOMAIN.csv",

    index=False
)


AD_SUMMARY.to_csv(

    OUTPUT_DIR
    / "12_APPLICABILITY_DOMAIN_SUMMARY.csv",

    index=False
)


# ==================================================================================================
# 25. PRINT RESULTS
# ==================================================================================================

print(
    "\n"
    +
    "=" * 120
)


print(
    "GLOBAL BEST HYPERPARAMETERS"
)


print(
    "=" * 120
)


display(

    BEST_PARAMETERS[
        [
            "representation",
            "preset",
            "best_grouped_CV_macro_F1",
            "best_grouped_CV_balanced_accuracy",
            "best_params"
        ]
    ]

    .round(
        4
    )
)


print(
    "\n"
    +
    "=" * 120
)


print(
    "LOPO — REPRESENTATION SUMMARY"
)


print(
    "=" * 120
)


display(

    LOPO_SUMMARY

    .sort_values(

        "macro_F1_mean",

        ascending=
            False
    )

    .round(
        3
    )
)


print(
    "\n"
    +
    "=" * 120
)


print(
    "RANDOM SPLIT vs LOPO"
)


print(
    "=" * 120
)


display(

    GENERALIZATION_COMPARISON

    .round(
        3
    )
)


print(
    "\n"
    +
    "=" * 120
)


print(
    "CALIBRATION"
)


print(
    "=" * 120
)


display(

    CALIBRATION_METRICS

    .round(
        4
    )
)


print(
    "\n"
    +
    "=" * 120
)


print(
    "APPLICABILITY DOMAIN"
)


print(
    "=" * 120
)


display(

    AD_SUMMARY

    .round(
        3
    )
)


print(
    "\n"
    +
    "=" * 120
)


print(
    "FAST 60-ITERATION ML WORKFLOW COMPLETE"
)


print(
    "=" * 120
)


print(
    f"""
RESULTS SAVED TO
================

{OUTPUT_DIR}


HYPERPARAMETER TUNING
=====================

Each representation was tuned ONCE.

Number of random configurations per representation:

    {N_TUNING_ITERATIONS}

Representations:

    MS1
    MS2 fragments
    Neutral losses
    Signatures
    MS2 integrated
    Full integrated


IMPORTANT FILES
===============

01_GLOBAL_BEST_HYPERPARAMETERS.csv
    Best preset and RF hyperparameters for each representation.

02_GLOBAL_60ITER_TUNING_ALL_RESULTS.csv
    All 60 tested configurations for every representation.

03_LOPO_FIXEDPARAM_FOLD_METRICS.csv
    Performance for each held-out polymer.

04_LOPO_FIXEDPARAM_PREDICTIONS.csv
    Feature-level held-out predictions.

05_LOPO_REPRESENTATION_SUMMARY.csv
    Mean +/- SD across held-out polymers.
    This drives Figure 3A.

08_RANDOM_VS_LOPO_GENERALIZATION.csv
    Random interpolation versus cross-polymer transfer.
    This drives Figure 3B.

10_LOPO_CALIBRATION_METRICS.csv
    ECE and multiclass Brier score.

12_APPLICABILITY_DOMAIN_SUMMARY.csv
    Accuracy/confidence versus training-space proximity.
    This drives Figure 3D.


NEXT STEP
=========

Use:

    01_GLOBAL_BEST_HYPERPARAMETERS.csv

in the ablation + held-out SHAP code.

That way the ablation and SHAP analyses use the SAME locked,
60-iteration-optimized model settings as the Figure 3 validation.
"""
)