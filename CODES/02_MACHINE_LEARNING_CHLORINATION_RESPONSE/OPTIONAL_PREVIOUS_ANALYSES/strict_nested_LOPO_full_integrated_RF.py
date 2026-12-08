# ======================================================================
# STEP 7 — STRICT NESTED LOPO VALIDATION
# FINAL FULL-INTEGRATED RANDOM FOREST
# ======================================================================
#
# PURPOSE
# ----------------------------------------------------------------------
# Obtain an unbiased estimate of cross-polymer generalization.
#
# OUTER LOOP
# ----------------------------------------------------------------------
# Leave one polymer out completely.
#
# The held-out polymer is NEVER used for:
#
#   - feature prevalence filtering
#   - chi-square feature selection
#   - imputation
#   - scaling
#   - representation-setting selection
#   - hyperparameter tuning
#   - model fitting
#
#
# INNER LOOP
# ----------------------------------------------------------------------
# GroupKFold using ONLY polymers remaining in the outer training set.
#
# Optimization target:
#
#   Macro F1
#
#
# MODEL
# ----------------------------------------------------------------------
# Random Forest
#
#
# REPRESENTATION
# ----------------------------------------------------------------------
# Full integrated:
#
#   MS1 molecular descriptors
#   MS2 fragment fingerprint
#   MS2 neutral-loss fingerprint
#   interpretable signatures
#
#
# IMPORTANT
# ----------------------------------------------------------------------
# Sparse feature filtering and chi-square selection are refit inside
# every inner split AND again on the complete outer-training set.
#
# ======================================================================


# ======================================================================
# 0. MOUNT GOOGLE DRIVE
# ======================================================================

from google.colab import drive

drive.mount(
    "/content/drive",
    force_remount=False
)


# ======================================================================
# 1. IMPORTS
# ======================================================================

from pathlib import Path
import json
import warnings
import time

import numpy as np
import pandas as pd

from scipy import sparse

from scipy.stats import randint

import matplotlib.pyplot as plt

from sklearn.model_selection import (
    GroupKFold,
    ParameterSampler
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
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

from sklearn.preprocessing import label_binarize

from IPython.display import display as ipy_display


warnings.filterwarnings(
    "ignore"
)


# ======================================================================
# 2. PATHS
# ======================================================================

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
    / "STEP7_STRICT_NESTED_LOPO"
)


OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ======================================================================
# 3. INPUT FILES
# ======================================================================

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


# ======================================================================
# 4. SETTINGS
# ======================================================================

RANDOM_SEED = 42


# ----------------------------------------------------------------------
# Inner grouped CV
# ----------------------------------------------------------------------

N_INNER_FOLDS = 3


# ----------------------------------------------------------------------
# Random Forest trials PER representation preset
#
# 20 x 3 representation presets =
# 60 candidate configurations per outer fold.
#
# Across 10 polymers:
# 600 candidate configurations total.
#
# Each is evaluated in 3 inner group folds.
# ----------------------------------------------------------------------

N_RF_TRIALS_PER_REP = 20


# ----------------------------------------------------------------------
# Representation selection
#
# TRUE = representation sparsity settings are selected only inside
#        each outer training set.
#
# Keep TRUE for the strictest manuscript-facing validation.
# ----------------------------------------------------------------------

TUNE_REPRESENTATION_SETTINGS = True


# ======================================================================
# 5. REPRESENTATION PRESETS
# ----------------------------------------------------------------------
# These are the three settings considered in the earlier development
# workflow.
#
# They are NOT selected globally here.
#
# The best preset is selected independently inside each outer fold.
# ======================================================================

REPRESENTATION_PRESETS = [

    {
        "name":
            "low_prevalence_compact",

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
            "higher_prevalence_large",

        "min_prevalence":
            0.020,

        "n_fragment_features":
            2000,

        "n_loss_features":
            1200
    }
]


if not TUNE_REPRESENTATION_SETTINGS:

    REPRESENTATION_PRESETS = [

        {
            "name":
                "fixed_standard",

            "min_prevalence":
                0.010,

            "n_fragment_features":
                1200,

            "n_loss_features":
                700
        }
    ]


# ======================================================================
# 6. RANDOM FOREST SEARCH SPACE
# ======================================================================

RF_DISTRIBUTION = {

    "n_estimators":
        randint(
            300,
            901
        ),

    "max_depth":
        [
            None,
            10,
            15,
            20,
            30,
            40
        ],

    "min_samples_split":
        randint(
            2,
            15
        ),

    "min_samples_leaf":
        randint(
            1,
            10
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


# ======================================================================
# 7. CLASS ORDER
# ======================================================================

CLASS_ORDER = [
    "Depleted",
    "Persistent",
    "Induced"
]


CLASS_TO_INT = {

    "Depleted":
        0,

    "Persistent":
        1,

    "Induced":
        2
}


INT_TO_CLASS = {

    0:
        "Depleted",

    1:
        "Persistent",

    2:
        "Induced"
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


# ======================================================================
# 8. CHECK FILES
# ======================================================================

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
            f"Missing required file:\n{path}"
        )


# ======================================================================
# 9. LOAD STEP-3 DATA
# ======================================================================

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


# ======================================================================
# 10. ALIGNMENT CHECK
# ======================================================================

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


print("=" * 110)
print("STEP 7 — STRICT NESTED LOPO VALIDATION")
print("=" * 110)

print(
    f"All rows: {N:,}"
)


# ======================================================================
# 11. COMMON FORMULA-ASSIGNED COHORT
# ======================================================================

if "molecularFormula" not in METADATA.columns:

    raise KeyError(
        "METADATA does not contain molecularFormula."
    )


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
    f"Formula-assigned cohort: {len(COHORT_IDX):,}"
)


# ======================================================================
# 12. SUBSET ALL MATRICES
# ======================================================================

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


X_FRAGMENT = X_FRAGMENT_ALL[
    COHORT_IDX,
    :
].tocsr()


X_LOSS = X_LOSS_ALL[
    COHORT_IDX,
    :
].tocsr()


# ======================================================================
# 13. DETECT TARGET / POLYMER COLUMNS
# ======================================================================

def find_column(
    dataframe,
    candidates
):

    lookup = {

        str(
            col
        ).lower():
            col

        for col in dataframe.columns
    }


    for candidate in candidates:

        key = str(
            candidate
        ).lower()


        if key in lookup:

            return lookup[
                key
            ]


    raise KeyError(
        f"""
Could not identify one of:

{candidates}

Available columns:

{dataframe.columns.tolist()}
"""
    )


TARGET_CLASS_COL = find_column(

    TARGET_C,

    [
        "response_class",
        "class",
        "target",
        "label",
        "response_state"
    ]
)


TARGET_POLYMER_COL = find_column(

    TARGET_C,

    [
        "polymer",
        "plastic"
    ]
)


print(
    f"Target column:   {TARGET_CLASS_COL}"
)

print(
    f"Polymer column:  {TARGET_POLYMER_COL}"
)


# ======================================================================
# 14. TARGET VECTOR
# ======================================================================

Y_TEXT = (

    TARGET_C[
        TARGET_CLASS_COL
    ]

    .astype(
        str
    )

    .str.strip()

    .to_numpy()
)


unknown_labels = sorted(

    set(
        Y_TEXT
    )

    -
    set(
        CLASS_ORDER
    )
)


if len(
    unknown_labels
) > 0:

    raise ValueError(
        f"Unexpected target labels: {unknown_labels}"
    )


Y = np.asarray(

    [
        CLASS_TO_INT[
            label
        ]

        for label in Y_TEXT
    ],

    dtype=int
)


POLYMERS = (

    TARGET_C[
        TARGET_POLYMER_COL
    ]

    .astype(
        str
    )

    .str.strip()

    .to_numpy()
)


print(
    "\nPolymer counts:"
)


print(

    pd.Series(
        POLYMERS
    )

    .value_counts()

    .reindex(
        POLYMER_ORDER
    )
)


# ======================================================================
# 15. PREPARE DENSE MATRICES
# ----------------------------------------------------------------------
# Use only numeric columns from the Step-3 representation files.
#
# This preserves the molecular descriptors/signatures generated in
# Step 3 while automatically avoiding string identifiers.
# ======================================================================

MS1_NUMERIC_COLUMNS = (

    MS1_C

    .select_dtypes(
        include=[
            np.number
        ]
    )

    .columns

    .tolist()
)


SIGNATURE_NUMERIC_COLUMNS = (

    SIGNATURE_C

    .select_dtypes(
        include=[
            np.number
        ]
    )

    .columns

    .tolist()
)


if len(
    MS1_NUMERIC_COLUMNS
) == 0:

    raise ValueError(
        "No numeric MS1 descriptor columns detected."
    )


if len(
    SIGNATURE_NUMERIC_COLUMNS
) == 0:

    raise ValueError(
        "No numeric signature columns detected."
    )


X_MS1_RAW = (

    MS1_C[
        MS1_NUMERIC_COLUMNS
    ]

    .apply(
        pd.to_numeric,
        errors="coerce"
    )

    .to_numpy(
        dtype=float
    )
)


X_SIGNATURE_RAW = (

    SIGNATURE_C[
        SIGNATURE_NUMERIC_COLUMNS
    ]

    .apply(
        pd.to_numeric,
        errors="coerce"
    )

    .to_numpy(
        dtype=float
    )
)


print(
    f"\nMS1 descriptors:     {X_MS1_RAW.shape[1]}"
)


print(
    f"Signature features:  {X_SIGNATURE_RAW.shape[1]}"
)


print(
    f"Fragment bins:       {X_FRAGMENT.shape[1]:,}"
)


print(
    f"Neutral-loss bins:   {X_LOSS.shape[1]:,}"
)


# ======================================================================
# 16. DENSE PREPROCESSING
# ----------------------------------------------------------------------
# Imputation and scaling fitted ONLY on the supplied training indices.
# ======================================================================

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


# ======================================================================
# 17. SPARSE PREPROCESSING
# ----------------------------------------------------------------------
# IMPORTANT:
#
# Prevalence filtering is calculated ONLY in training data.
#
# Chi-square feature selection is fitted ONLY in training data.
# ======================================================================

def preprocess_sparse(
    X,
    y_train,
    train_idx,
    test_idx,
    min_prevalence,
    max_features
):

    X_train = X[
        train_idx,
        :
    ].tocsr()


    X_test = X[
        test_idx,
        :
    ].tocsr()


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


    keep_mask = (

        prevalence
        >=
        min_prevalence
    )


    if keep_mask.sum() == 0:

        raise ValueError(
            "No sparse features survived prevalence filtering."
        )


    X_train = X_train[
        :,
        keep_mask
    ]


    X_test = X_test[
        :,
        keep_mask
    ]


    n_after_prevalence = X_train.shape[
        1
    ]


    k = min(

        int(
            max_features
        ),

        n_after_prevalence
    )


    if (
        k > 0
        and
        n_after_prevalence > k
    ):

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


    return (

        X_train.tocsr(),

        X_test.tocsr()
    )


# ======================================================================
# 18. BUILD FULL-INTEGRATED REPRESENTATION FOR ONE SPLIT
# ======================================================================

def build_full_integrated(
    train_idx,
    test_idx,
    y_train,
    rep_params
):

    # ------------------------------------------------------------------
    # MS1
    # ------------------------------------------------------------------

    M_train, M_test = preprocess_dense(

        X_MS1_RAW,

        train_idx,

        test_idx
    )


    # ------------------------------------------------------------------
    # MS2 fragments
    # ------------------------------------------------------------------

    F_train, F_test = preprocess_sparse(

        X_FRAGMENT,

        y_train,

        train_idx,

        test_idx,

        rep_params[
            "min_prevalence"
        ],

        rep_params[
            "n_fragment_features"
        ]
    )


    # ------------------------------------------------------------------
    # Neutral losses
    # ------------------------------------------------------------------

    L_train, L_test = preprocess_sparse(

        X_LOSS,

        y_train,

        train_idx,

        test_idx,

        rep_params[
            "min_prevalence"
        ],

        rep_params[
            "n_loss_features"
        ]
    )


    # ------------------------------------------------------------------
    # Signatures
    # ------------------------------------------------------------------

    S_train, S_test = preprocess_dense(

        X_SIGNATURE_RAW,

        train_idx,

        test_idx
    )


    # ------------------------------------------------------------------
    # Combine
    # ------------------------------------------------------------------

    X_train = sparse.hstack(

        [
            M_train,
            F_train,
            L_train,
            S_train
        ],

        format="csr"
    )


    X_test = sparse.hstack(

        [
            M_test,
            F_test,
            L_test,
            S_test
        ],

        format="csr"
    )


    return (

        X_train,

        X_test
    )


# ======================================================================
# 19. RANDOM FOREST FACTORY
# ======================================================================

def build_rf(
    params
):

    return RandomForestClassifier(

        n_estimators=
            int(
                params[
                    "n_estimators"
                ]
            ),

        max_depth=
            params[
                "max_depth"
            ],

        min_samples_split=
            int(
                params[
                    "min_samples_split"
                ]
            ),

        min_samples_leaf=
            int(
                params[
                    "min_samples_leaf"
                ]
            ),

        max_features=
            params[
                "max_features"
            ],

        class_weight=
            params[
                "class_weight"
            ],

        random_state=
            RANDOM_SEED,

        n_jobs=
            -1
    )


# ======================================================================
# 20. ALIGN PROBABILITIES TO ALL THREE CLASSES
# ======================================================================

def align_probabilities(
    model,
    raw_probabilities,
    n_classes=3
):

    aligned = np.zeros(

        (
            raw_probabilities.shape[
                0
            ],
            n_classes
        ),

        dtype=float
    )


    for j, class_value in enumerate(
        model.classes_
    ):

        aligned[
            :,
            int(
                class_value
            )
        ] = raw_probabilities[
            :,
            j
        ]


    return aligned


# ======================================================================
# 21. SAFE MULTICLASS ROC-AUC / AP
# ======================================================================

def safe_multiclass_auc(
    y_true,
    y_prob
):

    try:

        return roc_auc_score(

            y_true,

            y_prob,

            labels=[
                0,
                1,
                2
            ],

            multi_class="ovr",

            average="macro"
        )

    except:

        return np.nan


def safe_multiclass_ap(
    y_true,
    y_prob
):

    try:

        y_bin = label_binarize(

            y_true,

            classes=[
                0,
                1,
                2
            ]
        )


        return average_precision_score(

            y_bin,

            y_prob,

            average="macro"
        )

    except:

        return np.nan


# ======================================================================
# 22. CLASS-SPECIFIC METRICS
# ======================================================================

def class_specific_metrics(
    y_true,
    y_pred,
    y_prob
):

    rows = []


    for class_int, class_name in enumerate(
        CLASS_ORDER
    ):

        y_true_binary = (
            y_true
            ==
            class_int
        ).astype(
            int
        )


        y_pred_binary = (
            y_pred
            ==
            class_int
        ).astype(
            int
        )


        precision = precision_score(

            y_true_binary,

            y_pred_binary,

            zero_division=0
        )


        recall = recall_score(

            y_true_binary,

            y_pred_binary,

            zero_division=0
        )


        f1 = f1_score(

            y_true_binary,

            y_pred_binary,

            zero_division=0
        )


        try:

            auc = roc_auc_score(

                y_true_binary,

                y_prob[
                    :,
                    class_int
                ]
            )

        except:

            auc = np.nan


        try:

            ap = average_precision_score(

                y_true_binary,

                y_prob[
                    :,
                    class_int
                ]
            )

        except:

            ap = np.nan


        rows.append({

            "class":
                class_name,

            "precision":
                precision,

            "recall":
                recall,

            "F1":
                f1,

            "ROC_AUC":
                auc,

            "AP":
                ap
        })


    return pd.DataFrame(
        rows
    )


# ======================================================================
# 23. OVERALL METRICS
# ======================================================================

def calculate_metrics(
    y_true,
    y_pred,
    y_prob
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

        "macro_precision":
            precision_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0
            ),

        "macro_recall":
            recall_score(
                y_true,
                y_pred,
                average="macro",
                zero_division=0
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
                y_prob
            ),

        "macro_AP":
            safe_multiclass_ap(
                y_true,
                y_prob
            )
    }


# ======================================================================
# 24. PRECOMPUTE INNER REPRESENTATIONS
# ----------------------------------------------------------------------
# For a given OUTER fold:
#
# each representation preset is rebuilt separately within each inner
# training split.
#
# This avoids letting the inner validation polymer influence sparse
# feature selection.
# ======================================================================

def build_inner_split_cache(
    outer_train_idx,
    rep_params
):

    groups_outer = POLYMERS[
        outer_train_idx
    ]


    y_outer = Y[
        outer_train_idx
    ]


    unique_groups = np.unique(
        groups_outer
    )


    n_splits = min(

        N_INNER_FOLDS,

        len(
            unique_groups
        )
    )


    inner_cv = GroupKFold(
        n_splits=n_splits
    )


    cache = []


    for inner_fold, (
        inner_train_local,
        inner_val_local
    ) in enumerate(

        inner_cv.split(
            outer_train_idx,
            y_outer,
            groups_outer
        ),

        start=1
    ):

        inner_train_global = outer_train_idx[
            inner_train_local
        ]


        inner_val_global = outer_train_idx[
            inner_val_local
        ]


        y_inner_train = Y[
            inner_train_global
        ]


        X_inner_train, X_inner_val = build_full_integrated(

            inner_train_global,

            inner_val_global,

            y_inner_train,

            rep_params
        )


        cache.append({

            "fold":
                inner_fold,

            "train_global_idx":
                inner_train_global,

            "val_global_idx":
                inner_val_global,

            "X_train":
                X_inner_train,

            "X_val":
                X_inner_val,

            "y_train":
                Y[
                    inner_train_global
                ],

            "y_val":
                Y[
                    inner_val_global
                ],

            "val_polymers":
                sorted(
                    np.unique(
                        POLYMERS[
                            inner_val_global
                        ]
                    ).tolist()
                )
        })


    return cache


# ======================================================================
# 25. GENERATE RF TRIALS
# ======================================================================

def generate_rf_trials(
    seed
):

    sampler = ParameterSampler(

        RF_DISTRIBUTION,

        n_iter=
            N_RF_TRIALS_PER_REP,

        random_state=
            seed
    )


    return list(
        sampler
    )


# ======================================================================
# 26. STRICT NESTED LOPO
# ======================================================================

ALL_PREDICTION_ROWS = []

OUTER_METRIC_ROWS = []

OUTER_CLASS_ROWS = []

BEST_PARAMETER_ROWS = []

INNER_TUNING_ROWS = []

CONFUSION_MATRICES = {}


print("\n" + "=" * 110)
print("STRICT OUTER LOPO")
print("=" * 110)


overall_start = time.time()


for outer_number, held_out_polymer in enumerate(
    POLYMER_ORDER,
    start=1
):

    print("\n" + "=" * 110)

    print(
        f"OUTER FOLD {outer_number}/{len(POLYMER_ORDER)}"
    )

    print(
        f"HELD OUT POLYMER: {held_out_polymer}"
    )

    print("=" * 110)


    outer_test_idx = np.where(

        POLYMERS
        ==
        held_out_polymer

    )[0]


    outer_train_idx = np.where(

        POLYMERS
        !=
        held_out_polymer

    )[0]


    if len(
        outer_test_idx
    ) == 0:

        print(
            "No rows for this polymer — skipped."
        )

        continue


    print(
        f"Outer training rows: {len(outer_train_idx):,}"
    )


    print(
        f"Outer test rows:     {len(outer_test_idx):,}"
    )


    # ==============================================================
    # INNER SEARCH
    # ==============================================================

    best_score = -np.inf

    best_model_params = None

    best_rep_params = None


    for rep_number, rep_params in enumerate(
        REPRESENTATION_PRESETS,
        start=1
    ):

        print(
            f"\nRepresentation preset "
            f"{rep_number}/{len(REPRESENTATION_PRESETS)}:"
        )

        print(
            rep_params
        )


        # --------------------------------------------------------------
        # Build leakage-safe inner split matrices once per preset.
        # --------------------------------------------------------------

        inner_cache = build_inner_split_cache(

            outer_train_idx,

            rep_params
        )


        rf_trials = generate_rf_trials(

            seed=
                RANDOM_SEED
                +
                outer_number
                *
                100
                +
                rep_number
        )


        for trial_number, model_params in enumerate(
            rf_trials,
            start=1
        ):

            fold_scores = []


            for fold_data in inner_cache:

                model = build_rf(
                    model_params
                )


                model.fit(

                    fold_data[
                        "X_train"
                    ],

                    fold_data[
                        "y_train"
                    ]
                )


                pred = model.predict(

                    fold_data[
                        "X_val"
                    ]
                )


                fold_f1 = f1_score(

                    fold_data[
                        "y_val"
                    ],

                    pred,

                    average="macro",

                    zero_division=0
                )


                fold_scores.append(
                    fold_f1
                )


            mean_inner_f1 = float(
                np.mean(
                    fold_scores
                )
            )


            sd_inner_f1 = float(
                np.std(
                    fold_scores
                )
            )


            tuning_row = {

                "held_out_polymer":
                    held_out_polymer,

                "representation_preset":
                    rep_params[
                        "name"
                    ],

                "min_prevalence":
                    rep_params[
                        "min_prevalence"
                    ],

                "n_fragment_features":
                    rep_params[
                        "n_fragment_features"
                    ],

                "n_loss_features":
                    rep_params[
                        "n_loss_features"
                    ],

                "trial":
                    trial_number,

                "inner_macro_F1_mean":
                    mean_inner_f1,

                "inner_macro_F1_sd":
                    sd_inner_f1,

                "model_params":
                    json.dumps(
                        model_params,
                        default=str,
                        sort_keys=True
                    )
            }


            INNER_TUNING_ROWS.append(
                tuning_row
            )


            if mean_inner_f1 > best_score:

                best_score = mean_inner_f1

                best_model_params = model_params.copy()

                best_rep_params = rep_params.copy()


            if (

                trial_number == 1

                or

                trial_number % 5 == 0

                or

                trial_number
                ==
                len(
                    rf_trials
                )
            ):

                print(

                    f"  Trial "
                    f"{trial_number:>2}/"
                    f"{len(rf_trials)}"
                    f" | CV F1 = "
                    f"{mean_inner_f1:.4f}"
                    f" | Current best = "
                    f"{best_score:.4f}"
                )


    # ==============================================================
    # SELECTED INNER-CV CONFIGURATION
    # ==============================================================

    print("\nBEST INNER-CV CONFIGURATION")

    print(
        f"CV Macro F1: {best_score:.4f}"
    )


    print(
        "Representation:"
    )

    print(
        json.dumps(
            best_rep_params,
            indent=2
        )
    )


    print(
        "Random Forest:"
    )

    print(
        json.dumps(
            best_model_params,
            indent=2,
            default=str
        )
    )


    BEST_PARAMETER_ROWS.append({

        "held_out_polymer":
            held_out_polymer,

        "best_inner_macro_F1":
            best_score,

        "representation_preset":
            best_rep_params[
                "name"
            ],

        "min_prevalence":
            best_rep_params[
                "min_prevalence"
            ],

        "n_fragment_features":
            best_rep_params[
                "n_fragment_features"
            ],

        "n_loss_features":
            best_rep_params[
                "n_loss_features"
            ],

        "RF_parameters":
            json.dumps(
                best_model_params,
                default=str,
                sort_keys=True
            )
    })


    # ==============================================================
    # REBUILD REPRESENTATION USING ALL OUTER TRAINING DATA
    #
    # HELD-OUT POLYMER ENTERS ONLY HERE AS TEST DATA.
    # ==============================================================

    X_outer_train, X_outer_test = build_full_integrated(

        outer_train_idx,

        outer_test_idx,

        Y[
            outer_train_idx
        ],

        best_rep_params
    )


    print(
        f"Final outer matrix: "
        f"{X_outer_train.shape}"
    )


    # ==============================================================
    # FIT FINAL OUTER MODEL
    # ==============================================================

    final_model = build_rf(
        best_model_params
    )


    final_model.fit(

        X_outer_train,

        Y[
            outer_train_idx
        ]
    )


    y_test = Y[
        outer_test_idx
    ]


    y_pred = final_model.predict(
        X_outer_test
    )


    raw_prob = final_model.predict_proba(
        X_outer_test
    )


    y_prob = align_probabilities(

        final_model,

        raw_prob,

        n_classes=3
    )


    # ==============================================================
    # OUTER METRICS
    # ==============================================================

    metrics = calculate_metrics(

        y_test,

        y_pred,

        y_prob
    )


    OUTER_METRIC_ROWS.append({

        "held_out_polymer":
            held_out_polymer,

        "n_test":
            len(
                outer_test_idx
            ),

        **metrics
    })


    print("\nOUTER TEST PERFORMANCE")

    print(
        f"Macro F1:          "
        f"{metrics['macro_F1']:.4f}"
    )

    print(
        f"Balanced accuracy: "
        f"{metrics['balanced_accuracy']:.4f}"
    )

    print(
        f"MCC:               "
        f"{metrics['MCC']:.4f}"
    )

    print(
        f"ROC-AUC:           "
        f"{metrics['macro_ROC_AUC']:.4f}"
    )

    print(
        f"Macro AP:          "
        f"{metrics['macro_AP']:.4f}"
    )


    # ==============================================================
    # CLASS-SPECIFIC METRICS
    # ==============================================================

    class_metrics = class_specific_metrics(

        y_test,

        y_pred,

        y_prob
    )


    class_metrics.insert(

        0,

        "held_out_polymer",

        held_out_polymer
    )


    OUTER_CLASS_ROWS.extend(

        class_metrics.to_dict(
            orient="records"
        )
    )


    # ==============================================================
    # CONFUSION MATRIX
    # ==============================================================

    cm = confusion_matrix(

        y_test,

        y_pred,

        labels=[
            0,
            1,
            2
        ]
    )


    CONFUSION_MATRICES[
        held_out_polymer
    ] = cm


    pd.DataFrame(

        cm,

        index=[
            f"True_{x}"
            for x in CLASS_ORDER
        ],

        columns=[
            f"Pred_{x}"
            for x in CLASS_ORDER
        ]

    ).to_csv(

        OUTPUT_DIR
        /
        f"confusion_matrix_{held_out_polymer}.csv"
    )


    # ==============================================================
    # FEATURE-LEVEL PREDICTIONS
    # ==============================================================

    for local_i, global_idx in enumerate(
        outer_test_idx
    ):

        row = {

            "cohort_row":
                int(
                    global_idx
                ),

            "original_row":
                int(
                    COHORT_IDX[
                        global_idx
                    ]
                ),

            "polymer":
                held_out_polymer,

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

            "P_Depleted":
                y_prob[
                    local_i,
                    0
                ],

            "P_Persistent":
                y_prob[
                    local_i,
                    1
                ],

            "P_Induced":
                y_prob[
                    local_i,
                    2
                ],

            "best_inner_macro_F1":
                best_score,

            "representation_preset":
                best_rep_params[
                    "name"
                ]
        }


        # ----------------------------------------------------------
        # Add useful metadata when available
        # ----------------------------------------------------------

        for metadata_col in [

            "consensus_id",
            "molecularFormula",
            "mz",
            "rt",
            "source_file"

        ]:

            if metadata_col in METADATA_C.columns:

                row[
                    metadata_col
                ] = METADATA_C.loc[
                    global_idx,
                    metadata_col
                ]


        ALL_PREDICTION_ROWS.append(
            row
        )


# ======================================================================
# 27. COMBINE RESULTS
# ======================================================================

PREDICTIONS = pd.DataFrame(
    ALL_PREDICTION_ROWS
)


OUTER_METRICS = pd.DataFrame(
    OUTER_METRIC_ROWS
)


OUTER_CLASS_METRICS = pd.DataFrame(
    OUTER_CLASS_ROWS
)


BEST_PARAMS = pd.DataFrame(
    BEST_PARAMETER_ROWS
)


INNER_TUNING = pd.DataFrame(
    INNER_TUNING_ROWS
)


# ======================================================================
# 28. OVERALL STRICT OUT-OF-FOLD PERFORMANCE
# ======================================================================

Y_TRUE_ALL = np.asarray(

    [
        CLASS_TO_INT[
            x
        ]

        for x in PREDICTIONS[
            "true_class"
        ]
    ],

    dtype=int
)


Y_PRED_ALL = np.asarray(

    [
        CLASS_TO_INT[
            x
        ]

        for x in PREDICTIONS[
            "predicted_class"
        ]
    ],

    dtype=int
)


Y_PROB_ALL = PREDICTIONS[

    [
        "P_Depleted",
        "P_Persistent",
        "P_Induced"
    ]

].to_numpy(
    dtype=float
)


OVERALL_METRICS_DICT = calculate_metrics(

    Y_TRUE_ALL,

    Y_PRED_ALL,

    Y_PROB_ALL
)


OVERALL_METRICS = pd.DataFrame(
    [
        OVERALL_METRICS_DICT
    ]
)


# ======================================================================
# 29. OVERALL CLASS-SPECIFIC METRICS
# ======================================================================

OVERALL_CLASS_METRICS = class_specific_metrics(

    Y_TRUE_ALL,

    Y_PRED_ALL,

    Y_PROB_ALL
)


# ======================================================================
# 30. AGGREGATE CONFUSION MATRIX
# ======================================================================

OVERALL_CM = confusion_matrix(

    Y_TRUE_ALL,

    Y_PRED_ALL,

    labels=[
        0,
        1,
        2
    ]
)


OVERALL_CM_DF = pd.DataFrame(

    OVERALL_CM,

    index=[
        f"True_{x}"
        for x in CLASS_ORDER
    ],

    columns=[
        f"Pred_{x}"
        for x in CLASS_ORDER
    ]
)


# ======================================================================
# 31. NORMALIZED CONFUSION MATRIX
# ======================================================================

ROW_SUMS = OVERALL_CM.sum(

    axis=1,

    keepdims=True
)


OVERALL_CM_NORM = np.divide(

    OVERALL_CM,

    ROW_SUMS,

    out=np.zeros_like(
        OVERALL_CM,
        dtype=float
    ),

    where=
        ROW_SUMS
        !=
        0
)


OVERALL_CM_NORM_DF = pd.DataFrame(

    OVERALL_CM_NORM,

    index=[
        f"True_{x}"
        for x in CLASS_ORDER
    ],

    columns=[
        f"Pred_{x}"
        for x in CLASS_ORDER
    ]
)


# ======================================================================
# 32. SAVE RESULTS
# ======================================================================

PREDICTIONS.to_csv(

    OUTPUT_DIR
    / "01_strict_nested_LOPO_predictions.csv",

    index=False
)


OUTER_METRICS.to_csv(

    OUTPUT_DIR
    / "02_per_polymer_metrics.csv",

    index=False
)


OVERALL_METRICS.to_csv(

    OUTPUT_DIR
    / "03_overall_strict_LOPO_metrics.csv",

    index=False
)


OUTER_CLASS_METRICS.to_csv(

    OUTPUT_DIR
    / "04_per_polymer_per_class_metrics.csv",

    index=False
)


OVERALL_CLASS_METRICS.to_csv(

    OUTPUT_DIR
    / "05_overall_per_class_metrics.csv",

    index=False
)


BEST_PARAMS.to_csv(

    OUTPUT_DIR
    / "06_best_parameters_by_outer_polymer.csv",

    index=False
)


INNER_TUNING.to_csv(

    OUTPUT_DIR
    / "07_inner_CV_tuning_history.csv",

    index=False
)


OVERALL_CM_DF.to_csv(

    OUTPUT_DIR
    / "08_overall_confusion_matrix_counts.csv"
)


OVERALL_CM_NORM_DF.to_csv(

    OUTPUT_DIR
    / "09_overall_confusion_matrix_normalized.csv"
)


# ======================================================================
# 33. PARAMETER SELECTION SUMMARY
# ======================================================================

PARAMETER_SELECTION_SUMMARY = (

    BEST_PARAMS[
        [
            "representation_preset"
        ]
    ]

    .value_counts()

    .rename(
        "n_outer_folds"
    )

    .reset_index()
)


PARAMETER_SELECTION_SUMMARY.to_csv(

    OUTPUT_DIR
    / "10_representation_preset_selection_frequency.csv",

    index=False
)


# ======================================================================
# 34. PLOT — VALIDATION SUMMARY
# ======================================================================

plt.rcParams.update({

    "font.family":
        "DejaVu Sans",

    "font.size":
        12,

    "axes.labelsize":
        13,

    "xtick.labelsize":
        10.5,

    "ytick.labelsize":
        10.5,

    "axes.linewidth":
        1.0
})


fig, axes = plt.subplots(

    1,
    2,

    figsize=(
        14,
        5.3
    )
)


# ----------------------------------------------------------------------
# Panel A: Macro F1 by held-out polymer
# ----------------------------------------------------------------------

plot_metrics = (

    OUTER_METRICS

    .set_index(
        "held_out_polymer"
    )

    .reindex(
        POLYMER_ORDER
    )
)


x = np.arange(
    len(
        POLYMER_ORDER
    )
)


axes[
    0
].bar(

    x,

    plot_metrics[
        "macro_F1"
    ]
)


axes[
    0
].axhline(

    OVERALL_METRICS_DICT[
        "macro_F1"
    ],

    linestyle="--",

    linewidth=1.2,

    color="black",

    label=(
        "Overall = "
        f"{OVERALL_METRICS_DICT['macro_F1']:.3f}"
    )
)


axes[
    0
].set_xticks(
    x
)


axes[
    0
].set_xticklabels(

    POLYMER_ORDER,

    rotation=40,

    ha="right"
)


axes[
    0
].set_ylim(
    0,
    1
)


axes[
    0
].set_ylabel(
    "Macro F1"
)


axes[
    0
].set_xlabel(
    "Held-out polymer"
)


axes[
    0
].legend(
    frameon=False
)


axes[
    0
].text(

    -0.12,

    1.04,

    "A",

    transform=
        axes[
            0
        ].transAxes,

    fontsize=18,

    fontweight="bold"
)


# ----------------------------------------------------------------------
# Panel B: normalized confusion matrix
# ----------------------------------------------------------------------

im = axes[
    1
].imshow(

    OVERALL_CM_NORM,

    vmin=0,

    vmax=1,

    cmap="Blues"
)


axes[
    1
].set_xticks(
    np.arange(
        3
    )
)


axes[
    1
].set_xticklabels(
    CLASS_ORDER
)


axes[
    1
].set_yticks(
    np.arange(
        3
    )
)


axes[
    1
].set_yticklabels(
    CLASS_ORDER
)


axes[
    1
].set_xlabel(
    "Predicted class"
)


axes[
    1
].set_ylabel(
    "True class"
)


for i in range(
    3
):

    for j in range(
        3
    ):

        value = OVERALL_CM_NORM[
            i,
            j
        ]


        text_color = (

            "white"

            if value
            >
            0.55

            else
            "black"
        )


        axes[
            1
        ].text(

            j,

            i,

            f"{value:.2f}",

            ha="center",

            va="center",

            color=text_color,

            fontsize=12
        )


axes[
    1
].text(

    -0.12,

    1.04,

    "B",

    transform=
        axes[
            1
        ].transAxes,

    fontsize=18,

    fontweight="bold"
)


fig.colorbar(

    im,

    ax=
        axes[
            1
        ],

    fraction=0.046,

    pad=0.04,

    label="Within-class proportion"
)


for ax in axes:

    ax.spines[
        "top"
    ].set_visible(
        False
    )

    ax.spines[
        "right"
    ].set_visible(
        False
    )


fig.tight_layout()


FIGURE_PNG = (
    OUTPUT_DIR
    / "Strict_Nested_LOPO_validation_summary.png"
)


FIGURE_PDF = (
    OUTPUT_DIR
    / "Strict_Nested_LOPO_validation_summary.pdf"
)


fig.savefig(

    FIGURE_PNG,

    dpi=600,

    bbox_inches="tight",

    facecolor="white"
)


fig.savefig(

    FIGURE_PDF,

    bbox_inches="tight",

    facecolor="white"
)


plt.show()


# ======================================================================
# 35. PRINT RESULTS
# ======================================================================

print("\n" + "=" * 110)
print("STRICT NESTED LOPO — OVERALL PERFORMANCE")
print("=" * 110)


ipy_display(

    OVERALL_METRICS

    .round(
        4
    )
)


print("\n" + "=" * 110)
print("STRICT NESTED LOPO — PER-POLYMER PERFORMANCE")
print("=" * 110)


ipy_display(

    OUTER_METRICS

    .set_index(
        "held_out_polymer"
    )

    .reindex(
        POLYMER_ORDER
    )

    .round(
        4
    )
)


print("\n" + "=" * 110)
print("OVERALL PER-CLASS PERFORMANCE")
print("=" * 110)


ipy_display(

    OVERALL_CLASS_METRICS

    .round(
        4
    )
)


print("\n" + "=" * 110)
print("OUTER-FOLD SELECTED PARAMETERS")
print("=" * 110)


ipy_display(

    BEST_PARAMS

    .drop(
        columns=[
            "RF_parameters"
        ]
    )

    .round(
        4
    )
)


print("\nRepresentation presets selected:")


ipy_display(
    PARAMETER_SELECTION_SUMMARY
)


print("\n" + "=" * 110)
print("OVERALL CONFUSION MATRIX")
print("=" * 110)


ipy_display(
    OVERALL_CM_DF
)


# ======================================================================
# 36. FINAL VALIDATION CHECKS
# ======================================================================

print("\n" + "=" * 110)
print("LEAKAGE-CONTROL CHECK")
print("=" * 110)


all_prediction_counts = (

    PREDICTIONS[
        "polymer"
    ]

    .value_counts()

    .reindex(
        POLYMER_ORDER
    )
)


print(
    "\nOut-of-fold predictions by polymer:"
)


print(
    all_prediction_counts
)


if len(
    PREDICTIONS
) != len(
    TARGET_C
):

    print(
        "\nWARNING:"
        "\nNot every formula-assigned feature received "
        "an outer-fold prediction."
    )


else:

    print(
        "\nPASS:"
        "\nEvery formula-assigned feature received exactly "
        "one outer-fold prediction."
    )


duplicate_original_rows = (

    PREDICTIONS[
        "original_row"
    ]

    .duplicated()

    .sum()
)


if duplicate_original_rows > 0:

    print(
        f"\nWARNING:"
        f"\n{duplicate_original_rows} duplicated "
        f"out-of-fold original-row indices."
    )


else:

    print(
        "\nPASS:"
        "\nNo duplicated out-of-fold prediction rows."
    )


# ======================================================================
# 37. RUNTIME
# ======================================================================

elapsed_minutes = (

    time.time()
    -
    overall_start

) / 60


print("\n" + "=" * 110)
print("STEP 7 COMPLETE")
print("=" * 110)


print(
    f"""
Validation design
=================

Outer validation:
    Leave-one-polymer-out

Inner validation:
    {N_INNER_FOLDS}-fold GroupKFold by polymer

Model:
    Random Forest

Representation:
    Full integrated

    MS1
    + MS2 fragments
    + neutral losses
    + interpretable signatures


Leakage controls
================

For EVERY inner split:

    MS1 imputation fitted on training rows only

    MS1 scaling fitted on training rows only

    fragment prevalence filtering calculated
    on training rows only

    fragment chi-square selection fitted
    on training rows only

    neutral-loss prevalence filtering calculated
    on training rows only

    neutral-loss chi-square selection fitted
    on training rows only

    signature preprocessing fitted
    on training rows only


For EVERY outer fold:

    representation settings selected using
    inner CV only

    RF hyperparameters selected using
    inner CV only

    held-out polymer is untouched until
    final model evaluation


Random-Forest trials per representation preset:
    {N_RF_TRIALS_PER_REP}

Representation presets:
    {len(REPRESENTATION_PRESETS)}

Candidate configurations per outer fold:
    {N_RF_TRIALS_PER_REP * len(REPRESENTATION_PRESETS)}

Outer polymers:
    {len(POLYMER_ORDER)}


Runtime
=======

Approximately:
    {elapsed_minutes:.1f} minutes


Results saved to
================

{OUTPUT_DIR}
"""
)