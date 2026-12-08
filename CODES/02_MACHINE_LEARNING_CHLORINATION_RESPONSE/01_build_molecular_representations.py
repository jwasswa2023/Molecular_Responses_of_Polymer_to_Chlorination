# ======================================================================
# STEP 3 — BUILD MOLECULAR REPRESENTATION MATRICES
# ======================================================================
#
# PURPOSE
# ----------------------------------------------------------------------
# Construct representation blocks for later Figure 5 modeling:
#
#   1. MS1 molecular-composition descriptors
#   2. MS2 fragment-ion fingerprints
#   3. MS2 neutral-loss / delta-m/z fingerprints
#   4. Interpretable molecular / transformation signatures
#
# IMPORTANT:
# ----------------------------------------------------------------------
# Response class and MGF provenance are retained as METADATA ONLY.
#
# They are NOT included as predictors.
#
# This prevents the model from exploiting shortcuts such as:
#
#   Chloro_only -> Induced
#   Hydro_only  -> Depleted
#
# We are NOT training a model in this step.
#
# ======================================================================


# ======================================================================
# 1. MOUNT GOOGLE DRIVE
# ======================================================================

from google.colab import drive

drive.mount(
    "/content/drive",
    force_remount=False
)


# ======================================================================
# 2. IMPORTS
# ======================================================================

from pathlib import Path
import re
import json
import warnings

import numpy as np
import pandas as pd

from scipy import sparse

from IPython.display import display as ipy_display

warnings.filterwarnings("ignore")


# ======================================================================
# 3. PATHS
# ======================================================================

STUDY_DIR = Path(
    "/content/drive/MyDrive/Colab Notebooks/NEW PLASTIC STUDY"
)

LINKAGE_FILE = (
    STUDY_DIR
    / "RESULTS"
    / "MS2_DEFINITIVE_LINKAGE"
    / "01_definitive_feature_MGF_linkage.csv"
)

OUTPUT_DIR = (
    STUDY_DIR
    / "RESULTS"
    / "MOLECULAR_REPRESENTATION_STEP3"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ======================================================================
# 4. MGF FILE MAP
# ======================================================================

MGF_MAP = {

    "TPU_Ester":
        STUDY_DIR / "ESTER_2.mgf",

    "TPU_Ether":
        STUDY_DIR / "Ether_2.mgf",

    "TPU_Hard":
        STUDY_DIR / "Hard_2.mgf",

    "PET":
        STUDY_DIR / "PET_2.mgf",

    "PCL":
        STUDY_DIR / "PCL_2.mgf",

    "PA6":
        STUDY_DIR / "PA6_2.mgf",

    "PS":
        STUDY_DIR / "PS_2.mgf",

    "PE":
        STUDY_DIR / "PE_2.mgf",

    "PP":
        STUDY_DIR / "PP_2.mgf",

    "PVC":
        STUDY_DIR / "PVC_2.mgf"
}


POLYMER_ORDER = list(
    MGF_MAP.keys()
)


# ======================================================================
# 5. SETTINGS
# ======================================================================
#
# Fragment-ion fingerprint:
#
#     50–1000 m/z
#     0.10-Da bins
#
# Neutral-loss fingerprint:
#
#     5–250 Da
#     0.10-Da bins
#
# Intensities are converted to % base peak and square-root transformed.
#
# ======================================================================

FRAGMENT_MIN = 50.0
FRAGMENT_MAX = 1000.0
FRAGMENT_BIN_WIDTH = 0.10


LOSS_MIN = 5.0
LOSS_MAX = 250.0
LOSS_BIN_WIDTH = 0.10


# Ignore extremely tiny peaks relative to the base peak.

MIN_RELATIVE_INTENSITY = 1.0


# ======================================================================
# 6. LOAD DEFINITIVE LINKAGE TABLE
# ======================================================================

if not LINKAGE_FILE.exists():

    raise FileNotFoundError(
        f"Could not find linkage file:\n{LINKAGE_FILE}"
    )


DATA = pd.read_csv(
    LINKAGE_FILE
)


print("=" * 100)
print("LOADED DEFINITIVE LINKAGE TABLE")
print("=" * 100)

print(
    f"Features: {len(DATA):,}"
)


# ======================================================================
# 7. REQUIRED COLUMNS
# ======================================================================

REQUIRED = [

    "response_feature_id",
    "polymer",
    "mz",
    "rt",
    "response_class",
    "R",
    "molecularFormula",

    "best_mgf_entry_number",
    "best_mgf_feature_id",

    "source_condition",
    "spectype",

    "is_unique_match",
    "is_ambiguous_match",

    "fragment_count",
    "merged_across_n_samples"
]


missing = [

    col
    for col in REQUIRED
    if col not in DATA.columns

]


if missing:

    raise KeyError(
        f"Required columns missing:\n{missing}"
    )


# ======================================================================
# 8. SORT ROWS INTO A FIXED MASTER ORDER
# ======================================================================
#
# Every matrix produced below follows EXACTLY this row order.
#
# ======================================================================

DATA = (

    DATA

    .sort_values(
        "response_feature_id"
    )

    .reset_index(
        drop=True
    )
)


DATA["matrix_row"] = np.arange(
    len(DATA)
)


# ======================================================================
# 9. SAVE METADATA
# ======================================================================
#
# These columns describe the feature but are NOT automatically predictors.
#
# ======================================================================

METADATA_COLUMNS = [

    "matrix_row",
    "response_feature_id",

    "polymer",

    "mz",
    "rt",

    "molecularFormula",

    "R",
    "response_class",

    "response_confidence",
    "low_confidence",

    "best_mgf_feature_id",
    "best_mgf_entry_number",

    "source_condition",
    "spectype",

    "merged_across_n_samples",
    "fragment_count",

    "is_unique_match",
    "is_ambiguous_match",

    "mz_error_ppm",
    "rt_error_sec"
]


METADATA_COLUMNS = [

    x
    for x in METADATA_COLUMNS
    if x in DATA.columns

]


METADATA = DATA[
    METADATA_COLUMNS
].copy()


METADATA.to_csv(

    OUTPUT_DIR
    / "01_feature_metadata.csv",

    index=False
)


# ======================================================================
# 10. MOLECULAR-FORMULA PARSER
# ======================================================================

ELEMENT_PATTERN = re.compile(
    r"([A-Z][a-z]?)(\d*)"
)


def parse_formula(formula):

    if pd.isna(
        formula
    ):
        return {}


    text = str(
        formula
    ).strip()


    if text.lower() in {

        "",
        "nan",
        "none",
        "null",
        "na",
        "n/a"

    }:

        return {}


    counts = {}


    for element, number in ELEMENT_PATTERN.findall(
        text
    ):

        count = (

            int(number)
            if number != ""
            else 1

        )


        counts[element] = (
            counts.get(
                element,
                0
            )
            +
            count
        )


    return counts


# ======================================================================
# 11. MS1 DESCRIPTOR FUNCTION
# ======================================================================

def build_ms1_descriptors(
    formula,
    mz
):

    counts = parse_formula(
        formula
    )


    C = counts.get("C", 0)
    H = counts.get("H", 0)
    O = counts.get("O", 0)
    N = counts.get("N", 0)
    S = counts.get("S", 0)
    P = counts.get("P", 0)

    F = counts.get("F", 0)
    Cl = counts.get("Cl", 0)
    Br = counts.get("Br", 0)
    I = counts.get("I", 0)


    X = (
        F
        +
        Cl
        +
        Br
        +
        I
    )


    if C > 0:

        H_C = H / C
        O_C = O / C
        N_C = N / C
        S_C = S / C
        P_C = P / C

        Cl_C = Cl / C
        halogen_C = X / C


        DBE = (

            1
            +
            C
            -
            H / 2
            +
            N / 2
            -
            X / 2
        )


        # Nominal oxidation state of carbon.
        #
        # Approximate formula commonly used for CHONSPX compounds.

        NOSC = (

            4

            -

            (
                4*C
                +
                H
                -
                3*N
                -
                2*O
                -
                2*S
                +
                5*P
                -
                X
            )

            /
            C
        )


    else:

        H_C = np.nan
        O_C = np.nan
        N_C = np.nan
        S_C = np.nan
        P_C = np.nan

        Cl_C = np.nan
        halogen_C = np.nan

        DBE = np.nan
        NOSC = np.nan


    return {

        "mz":
            mz,

        "C":
            C,

        "H":
            H,

        "O":
            O,

        "N":
            N,

        "S":
            S,

        "P":
            P,

        "F":
            F,

        "Cl":
            Cl,

        "Br":
            Br,

        "I":
            I,

        "total_halogen":
            X,

        "contains_Cl":
            int(
                Cl > 0
            ),

        "contains_Br":
            int(
                Br > 0
            ),

        "contains_F":
            int(
                F > 0
            ),

        "H_C":
            H_C,

        "O_C":
            O_C,

        "N_C":
            N_C,

        "S_C":
            S_C,

        "P_C":
            P_C,

        "Cl_C":
            Cl_C,

        "halogen_C":
            halogen_C,

        "DBE":
            DBE,

        "NOSC":
            NOSC
    }


# ======================================================================
# 12. BUILD MS1 MATRIX
# ======================================================================

MS1_ROWS = []


for _, row in DATA.iterrows():

    descriptor = build_ms1_descriptors(

        row[
            "molecularFormula"
        ],

        row[
            "mz"
        ]
    )


    descriptor[
        "matrix_row"
    ] = row[
        "matrix_row"
    ]


    descriptor[
        "response_feature_id"
    ] = row[
        "response_feature_id"
    ]


    MS1_ROWS.append(
        descriptor
    )


MS1 = pd.DataFrame(
    MS1_ROWS
)


# Put identifiers first.

id_cols = [
    "matrix_row",
    "response_feature_id"
]


feature_cols = [

    c
    for c in MS1.columns
    if c not in id_cols

]


MS1 = MS1[
    id_cols
    +
    feature_cols
]


MS1.to_csv(

    OUTPUT_DIR
    / "02_MS1_molecular_descriptors.csv",

    index=False
)


# ======================================================================
# 13. FORMULA AVAILABILITY
# ======================================================================

DATA[
    "has_formula"
] = (

    DATA[
        "molecularFormula"
    ]
    .notna()

    &

    (
        DATA[
            "molecularFormula"
        ]
        .astype(str)
        .str.strip()
        !=
        ""
    )

)


# ======================================================================
# 14. PARSE FULL MGF SPECTRA
# ======================================================================

def safe_float(
    value
):

    try:

        if value is None:
            return np.nan


        text = str(
            value
        ).strip()


        if text == "":
            return np.nan


        return float(
            text.split()[0]
        )


    except:

        return np.nan


def safe_int(
    value
):

    try:

        if value is None:
            return np.nan


        return int(
            float(
                str(
                    value
                ).strip()
            )
        )


    except:

        return np.nan


def parse_full_mgf(
    path,
    polymer
):

    spectra = {}


    metadata = {}

    frag_mz = []

    frag_intensity = []

    inside = False

    entry_number = 0


    with open(

        path,
        "r",
        errors="ignore"

    ) as f:


        for raw_line in f:

            line = raw_line.strip()


            if line.upper() == "BEGIN IONS":

                inside = True

                metadata = {}

                frag_mz = []

                frag_intensity = []

                continue


            if line.upper() == "END IONS":

                if not inside:
                    continue


                entry_number += 1


                precursor_mz = safe_float(
                    metadata.get(
                        "PEPMASS"
                    )
                )


                spectra[
                    entry_number
                ] = {

                    "polymer":
                        polymer,

                    "entry_number":
                        entry_number,

                    "feature_id":
                        safe_int(
                            metadata.get(
                                "FEATURE_ID"
                            )
                        ),

                    "precursor_mz":
                        precursor_mz,

                    "fragment_mz":
                        np.asarray(
                            frag_mz,
                            dtype=np.float32
                        ),

                    "fragment_intensity":
                        np.asarray(
                            frag_intensity,
                            dtype=np.float32
                        )
                }


                inside = False

                continue


            if not inside:

                continue


            if "=" in line:

                key, value = line.split(
                    "=",
                    1
                )


                metadata[
                    key.strip().upper()
                ] = value.strip()


                continue


            parts = line.split()


            if len(parts) >= 2:

                try:

                    m = float(
                        parts[0]
                    )

                    intensity = float(
                        parts[1]
                    )


                    frag_mz.append(
                        m
                    )

                    frag_intensity.append(
                        intensity
                    )


                except:

                    pass


    return spectra


# ======================================================================
# 15. PARSE ALL MGF FILES
# ======================================================================

MGF_SPECTRA = {}


print("\n" + "=" * 100)
print("PARSING FULL MS2 SPECTRA")
print("=" * 100)


for polymer in POLYMER_ORDER:


    path = MGF_MAP[
        polymer
    ]


    spectra = parse_full_mgf(

        path,
        polymer
    )


    MGF_SPECTRA[
        polymer
    ] = spectra


    print(

        f"{polymer:<12s}: "
        f"{len(spectra):,} spectra"

    )


# ======================================================================
# 16. VERIFY LINKED MGF ENTRIES EXIST
# ======================================================================

missing_mgf_entries = []


for _, row in DATA.iterrows():


    polymer = row[
        "polymer"
    ]


    entry = int(
        row[
            "best_mgf_entry_number"
        ]
    )


    if entry not in MGF_SPECTRA[
        polymer
    ]:

        missing_mgf_entries.append(

            (
                row[
                    "response_feature_id"
                ],
                polymer,
                entry
            )

        )


print("\nMissing linked MGF entries:")

print(
    len(
        missing_mgf_entries
    )
)


if missing_mgf_entries:

    raise ValueError(

        "Some linked MGF entries could not be located. "
        "Stop here and inspect the linkage."

    )


# ======================================================================
# 17. DEFINE FRAGMENT BINS
# ======================================================================

FRAGMENT_EDGES = np.arange(

    FRAGMENT_MIN,

    FRAGMENT_MAX
    +
    FRAGMENT_BIN_WIDTH,

    FRAGMENT_BIN_WIDTH

)


N_FRAGMENT_BINS = (

    len(
        FRAGMENT_EDGES
    )
    -
    1
)


# ======================================================================
# 18. DEFINE NEUTRAL-LOSS BINS
# ======================================================================

LOSS_EDGES = np.arange(

    LOSS_MIN,

    LOSS_MAX
    +
    LOSS_BIN_WIDTH,

    LOSS_BIN_WIDTH

)


N_LOSS_BINS = (

    len(
        LOSS_EDGES
    )
    -
    1
)


print("\nFingerprint dimensions:")

print(
    f"Fragment bins: "
    f"{N_FRAGMENT_BINS:,}"
)

print(
    f"Neutral-loss bins: "
    f"{N_LOSS_BINS:,}"
)


# ======================================================================
# 19. SPARSE MATRIX BUILDERS
# ======================================================================

fragment_rows = []
fragment_cols = []
fragment_values = []


loss_rows = []
loss_cols = []
loss_values = []


spectrum_qc_rows = []


# ======================================================================
# 20. LOOP THROUGH LINKED FEATURES
# ======================================================================

print("\n" + "=" * 100)
print("BUILDING MS2 REPRESENTATIONS")
print("=" * 100)


for i, row in DATA.iterrows():


    polymer = row[
        "polymer"
    ]


    entry = int(
        row[
            "best_mgf_entry_number"
        ]
    )


    spectrum = MGF_SPECTRA[
        polymer
    ][
        entry
    ]


    precursor = spectrum[
        "precursor_mz"
    ]


    mz_array = spectrum[
        "fragment_mz"
    ]


    intensity_array = spectrum[
        "fragment_intensity"
    ]


    # ------------------------------------------------------------------
    # Basic spectrum QC
    # ------------------------------------------------------------------

    if len(
        intensity_array
    ) > 0:

        base_peak = np.max(
            intensity_array
        )

    else:

        base_peak = np.nan


    # ------------------------------------------------------------------
    # Relative intensity
    # ------------------------------------------------------------------

    if (
        len(
            intensity_array
        ) > 0

        and

        np.isfinite(
            base_peak
        )

        and

        base_peak > 0
    ):

        relative_intensity = (

            100.0

            *
            intensity_array

            /
            base_peak
        )


    else:

        relative_intensity = np.array(
            [],
            dtype=np.float32
        )


    # ------------------------------------------------------------------
    # Filter weak peaks
    # ------------------------------------------------------------------

    keep = (

        relative_intensity
        >=
        MIN_RELATIVE_INTENSITY
    )


    mz_filtered = mz_array[
        keep
    ]


    rel_filtered = relative_intensity[
        keep
    ]


    # ------------------------------------------------------------------
    # Square-root intensity transform
    # ------------------------------------------------------------------

    transformed_intensity = np.sqrt(

        rel_filtered
        /
        100.0

    )


    # ==================================================================
    # FRAGMENT FINGERPRINT
    # ==================================================================

    valid_frag = (

        (mz_filtered >= FRAGMENT_MIN)

        &

        (mz_filtered < FRAGMENT_MAX)
    )


    frag_mz = mz_filtered[
        valid_frag
    ]


    frag_values = transformed_intensity[
        valid_frag
    ]


    if len(
        frag_mz
    ) > 0:


        frag_bin = np.floor(

            (
                frag_mz
                -
                FRAGMENT_MIN
            )

            /
            FRAGMENT_BIN_WIDTH

        ).astype(
            int
        )


        # Multiple fragment peaks can enter the same bin.
        # Retain the strongest value in each bin.

        temp = {}


        for b, val in zip(

            frag_bin,
            frag_values

        ):

            if (

                b not in temp

                or

                val > temp[b]

            ):

                temp[b] = val


        for b, val in temp.items():

            fragment_rows.append(
                i
            )

            fragment_cols.append(
                b
            )

            fragment_values.append(
                val
            )


    # ==================================================================
    # NEUTRAL-LOSS FINGERPRINT
    # ==================================================================

    if np.isfinite(
        precursor
    ):


        valid_loss_peak = (

            mz_filtered
            <
            precursor
        )


        loss_frag_mz = mz_filtered[
            valid_loss_peak
        ]


        loss_intensity = transformed_intensity[
            valid_loss_peak
        ]


        losses = (

            precursor
            -
            loss_frag_mz
        )


        valid_loss = (

            (losses >= LOSS_MIN)

            &

            (losses < LOSS_MAX)
        )


        losses = losses[
            valid_loss
        ]


        loss_intensity = loss_intensity[
            valid_loss
        ]


        if len(
            losses
        ) > 0:


            loss_bin = np.floor(

                (
                    losses
                    -
                    LOSS_MIN
                )

                /
                LOSS_BIN_WIDTH

            ).astype(
                int
            )


            temp_loss = {}


            for b, val in zip(

                loss_bin,
                loss_intensity

            ):

                if (

                    b not in temp_loss

                    or

                    val > temp_loss[b]

                ):

                    temp_loss[b] = val


            for b, val in temp_loss.items():

                loss_rows.append(
                    i
                )

                loss_cols.append(
                    b
                )

                loss_values.append(
                    val
                )


    # ==================================================================
    # SPECTRUM QC
    # ==================================================================

    spectrum_qc_rows.append({

        "matrix_row":
            i,

        "response_feature_id":
            row[
                "response_feature_id"
            ],

        "polymer":
            polymer,

        "mgf_entry":
            entry,

        "precursor_mz":
            precursor,

        "raw_fragment_count":
            len(
                mz_array
            ),

        "fragment_count_after_1pct_filter":
            len(
                mz_filtered
            ),

        "source_condition":
            row[
                "source_condition"
            ],

        "spectype":
            row[
                "spectype"
            ]
    })


# ======================================================================
# 21. BUILD SPARSE MATRICES
# ======================================================================

N_FEATURES = len(
    DATA
)


X_FRAGMENT = sparse.csr_matrix(

    (

        np.asarray(
            fragment_values,
            dtype=np.float32
        ),

        (

            np.asarray(
                fragment_rows
            ),

            np.asarray(
                fragment_cols
            )
        )
    ),

    shape=(
        N_FEATURES,
        N_FRAGMENT_BINS
    )
)


X_LOSS = sparse.csr_matrix(

    (

        np.asarray(
            loss_values,
            dtype=np.float32
        ),

        (

            np.asarray(
                loss_rows
            ),

            np.asarray(
                loss_cols
            )
        )
    ),

    shape=(
        N_FEATURES,
        N_LOSS_BINS
    )
)


# ======================================================================
# 22. REMOVE COMPLETELY EMPTY BINS
# ======================================================================
#
# We retain every bin occurring in >=1 spectrum.
#
# More stringent feature selection will be performed INSIDE
# each training fold during Step 4 to avoid leakage.
#
# ======================================================================

fragment_nonzero_cols = np.asarray(

    X_FRAGMENT.getnnz(
        axis=0
    )

).ravel() > 0


loss_nonzero_cols = np.asarray(

    X_LOSS.getnnz(
        axis=0
    )

).ravel() > 0


X_FRAGMENT = X_FRAGMENT[
    :,
    fragment_nonzero_cols
]


X_LOSS = X_LOSS[
    :,
    loss_nonzero_cols
]


# ======================================================================
# 23. SAVE BIN DEFINITIONS
# ======================================================================

all_fragment_centers = (

    FRAGMENT_EDGES[:-1]

    +
    FRAGMENT_BIN_WIDTH / 2

)


FRAGMENT_CENTERS = all_fragment_centers[
    fragment_nonzero_cols
]


all_loss_centers = (

    LOSS_EDGES[:-1]

    +
    LOSS_BIN_WIDTH / 2

)


LOSS_CENTERS = all_loss_centers[
    loss_nonzero_cols
]


pd.DataFrame({

    "column_index":
        np.arange(
            len(
                FRAGMENT_CENTERS
            )
        ),

    "fragment_mz_center":
        FRAGMENT_CENTERS

}).to_csv(

    OUTPUT_DIR
    / "03_fragment_bin_definitions.csv",

    index=False
)


pd.DataFrame({

    "column_index":
        np.arange(
            len(
                LOSS_CENTERS
            )
        ),

    "neutral_loss_center":
        LOSS_CENTERS

}).to_csv(

    OUTPUT_DIR
    / "04_neutral_loss_bin_definitions.csv",

    index=False
)


# ======================================================================
# 24. SAVE SPARSE MATRICES
# ======================================================================

sparse.save_npz(

    OUTPUT_DIR
    / "05_MS2_fragment_fingerprint.npz",

    X_FRAGMENT
)


sparse.save_npz(

    OUTPUT_DIR
    / "06_MS2_neutral_loss_fingerprint.npz",

    X_LOSS
)


# ======================================================================
# 25. SPECTRUM QC TABLE
# ======================================================================

SPECTRUM_QC = pd.DataFrame(
    spectrum_qc_rows
)


SPECTRUM_QC.to_csv(

    OUTPUT_DIR
    / "07_MS2_spectrum_QC.csv",

    index=False
)


# ======================================================================
# 26. INTERPRETABLE MS2 NEUTRAL-LOSS SIGNATURES
# ======================================================================
#
# These are MASS-DIFFERENCE SIGNATURES only.
#
# They do NOT prove a reaction mechanism.
#
# ======================================================================

INTERPRETABLE_LOSSES = {

    "loss_H2":
        2.01565,

    "loss_H2O":
        18.01056,

    "loss_NH3":
        17.02655,

    "loss_CO":
        27.99491,

    "loss_CH2O":
        30.01056,

    "loss_CH3OH":
        32.02621,

    "loss_HCl":
        35.97668,

    "loss_CO2":
        43.98983,

    "loss_HCOOH":
        46.00548,

    "loss_CH3COOH":
        60.02113
}


SIGNATURE_TOL_DA = 0.05


signature_rows = []


for i, row in DATA.iterrows():


    polymer = row[
        "polymer"
    ]


    entry = int(
        row[
            "best_mgf_entry_number"
        ]
    )


    spectrum = MGF_SPECTRA[
        polymer
    ][
        entry
    ]


    precursor = spectrum[
        "precursor_mz"
    ]


    fragments = spectrum[
        "fragment_mz"
    ]


    intensities = spectrum[
        "fragment_intensity"
    ]


    result = {

        "matrix_row":
            i,

        "response_feature_id":
            row[
                "response_feature_id"
            ]
    }


    if (

        np.isfinite(
            precursor
        )

        and

        len(
            fragments
        ) > 0
    ):


        max_intensity = np.max(
            intensities
        )


        if max_intensity > 0:

            rel = (

                100
                *
                intensities
                /
                max_intensity
            )


        else:

            rel = np.zeros_like(
                intensities
            )


        valid = (

            (fragments < precursor)

            &

            (rel >= MIN_RELATIVE_INTENSITY)
        )


        losses = (

            precursor
            -
            fragments[
                valid
            ]
        )


        rel_valid = rel[
            valid
        ]


        for name, target in INTERPRETABLE_LOSSES.items():


            hit = (

                np.abs(
                    losses
                    -
                    target
                )

                <=

                SIGNATURE_TOL_DA
            )


            result[
                name
                +
                "_present"
            ] = int(
                np.any(
                    hit
                )
            )


            if np.any(
                hit
            ):

                result[
                    name
                    +
                    "_max_rel_intensity"
                ] = np.max(
                    rel_valid[
                        hit
                    ]
                )


            else:

                result[
                    name
                    +
                    "_max_rel_intensity"
                ] = 0.0


    else:


        for name in INTERPRETABLE_LOSSES:

            result[
                name
                +
                "_present"
            ] = 0


            result[
                name
                +
                "_max_rel_intensity"
            ] = 0.0


    signature_rows.append(
        result
    )


MS2_SIGNATURES = pd.DataFrame(
    signature_rows
)


# ======================================================================
# 27. POTENTIAL FORMULA-CHANGE NEIGHBORHOOD SIGNATURES
# ======================================================================
#
# Important:
#
# These do NOT use response class.
#
# They simply ask whether another observed formula in the SAME
# polymer differs by a specified elemental composition.
#
# Therefore:
#
# +Cl-H present means:
#
# "A formula compatible with this elemental difference occurs
#  in the same polymer dataset."
#
# It does NOT mean the reaction has been proven.
#
# ======================================================================


FORMULA_SIGNATURES = {

    "neighbor_Cl_substitution":
        {
            "C": 0,
            "H": -1,
            "O": 0,
            "N": 0,
            "Cl": 1
        },

    "neighbor_2Cl_substitution":
        {
            "C": 0,
            "H": -2,
            "O": 0,
            "N": 0,
            "Cl": 2
        },

    "neighbor_plus_O":
        {
            "C": 0,
            "H": 0,
            "O": 1,
            "N": 0,
            "Cl": 0
        },

    "neighbor_plus_2O":
        {
            "C": 0,
            "H": 0,
            "O": 2,
            "N": 0,
            "Cl": 0
        },

    "neighbor_minus_H2":
        {
            "C": 0,
            "H": -2,
            "O": 0,
            "N": 0,
            "Cl": 0
        },

    "neighbor_plus_H2O":
        {
            "C": 0,
            "H": 2,
            "O": 1,
            "N": 0,
            "Cl": 0
        },

    "neighbor_minus_H2O":
        {
            "C": 0,
            "H": -2,
            "O": -1,
            "N": 0,
            "Cl": 0
        },

    "neighbor_minus_CO2":
        {
            "C": -1,
            "H": 0,
            "O": -2,
            "N": 0,
            "Cl": 0
        }
}


FORMULA_ELEMENTS = [

    "C",
    "H",
    "O",
    "N",
    "S",
    "P",
    "F",
    "Cl",
    "Br",
    "I"
]


def formula_tuple(
    formula
):

    d = parse_formula(
        formula
    )


    return tuple(

        d.get(
            element,
            0
        )

        for element in FORMULA_ELEMENTS

    )


# ----------------------------------------------------------------------
# Build formula sets by polymer
# ----------------------------------------------------------------------

formula_sets = {}


for polymer in POLYMER_ORDER:


    d = DATA[
        (
            DATA[
                "polymer"
            ]
            ==
            polymer
        )

        &

        (
            DATA[
                "has_formula"
            ]
        )
    ]


    formula_sets[
        polymer
    ] = set(

        formula_tuple(
            formula
        )

        for formula in d[
            "molecularFormula"
        ]

    )


# ----------------------------------------------------------------------
# Signature calculation
# ----------------------------------------------------------------------

formula_signature_rows = []


element_index = {

    element:
        idx

    for idx, element in enumerate(
        FORMULA_ELEMENTS
    )

}


for i, row in DATA.iterrows():


    result = {

        "matrix_row":
            i,

        "response_feature_id":
            row[
                "response_feature_id"
            ]
    }


    if not row[
        "has_formula"
    ]:


        for signature_name in FORMULA_SIGNATURES:

            result[
                signature_name
            ] = 0


        formula_signature_rows.append(
            result
        )

        continue


    polymer = row[
        "polymer"
    ]


    source_tuple = formula_tuple(

        row[
            "molecularFormula"
        ]
    )


    source_array = np.asarray(
        source_tuple,
        dtype=int
    )


    polymer_set = formula_sets[
        polymer
    ]


    for signature_name, delta_dict in FORMULA_SIGNATURES.items():


        target = source_array.copy()


        for element, change in delta_dict.items():

            target[
                element_index[
                    element
                ]
            ] += change


        # impossible negative atom count

        if np.any(
            target < 0
        ):

            present = 0


        else:

            present = int(

                tuple(
                    target.tolist()
                )

                in

                polymer_set
            )


        result[
            signature_name
        ] = present


    formula_signature_rows.append(
        result
    )


FORMULA_SIGNATURE_MATRIX = pd.DataFrame(
    formula_signature_rows
)


# ======================================================================
# 28. COMBINE INTERPRETABLE SIGNATURES
# ======================================================================

SIGNATURES = MS2_SIGNATURES.merge(

    FORMULA_SIGNATURE_MATRIX,

    on=[
        "matrix_row",
        "response_feature_id"
    ],

    how="left"
)


SIGNATURES.to_csv(

    OUTPUT_DIR
    / "08_interpretable_signature_matrix.csv",

    index=False
)


# ======================================================================
# 29. SAVE TARGET VECTOR SEPARATELY
# ======================================================================

TARGET = DATA[

    [
        "matrix_row",
        "response_feature_id",
        "polymer",
        "response_class",
        "R"
    ]

].copy()


TARGET.to_csv(

    OUTPUT_DIR
    / "09_model_targets.csv",

    index=False
)


# ======================================================================
# 30. SAVE REPRESENTATION MANIFEST
# ======================================================================

manifest = {

    "n_features":
        int(
            N_FEATURES
        ),

    "MS1_descriptor_count":
        int(
            len(
                feature_cols
            )
        ),

    "MS2_fragment_bin_count":
        int(
            X_FRAGMENT.shape[
                1
            ]
        ),

    "neutral_loss_bin_count":
        int(
            X_LOSS.shape[
                1
            ]
        ),

    "interpretable_signature_count":
        int(
            len(
                SIGNATURES.columns
            )
            -
            2
        ),

    "fragment_bin_width_Da":
        FRAGMENT_BIN_WIDTH,

    "neutral_loss_bin_width_Da":
        LOSS_BIN_WIDTH,

    "minimum_relative_intensity_percent":
        MIN_RELATIVE_INTENSITY,

    "important_note":
        (
            "source_condition, response_class, RT, spectype, "
            "merged_across_n_samples and linkage information "
            "are metadata and are not included automatically "
            "as predictors."
        )
}


with open(

    OUTPUT_DIR
    / "10_representation_manifest.json",

    "w"

) as f:

    json.dump(

        manifest,
        f,
        indent=2
    )


# ======================================================================
# 31. QC — MATRIX DIMENSIONS
# ======================================================================

print("\n" + "=" * 100)
print("REPRESENTATION MATRIX DIMENSIONS")
print("=" * 100)


print(

    f"Features:                     "
    f"{N_FEATURES:,}"

)


print(

    f"MS1 descriptors:              "
    f"{len(feature_cols):,}"

)


print(

    f"MS2 fragment bins retained:   "
    f"{X_FRAGMENT.shape[1]:,}"

)


print(

    f"Neutral-loss bins retained:   "
    f"{X_LOSS.shape[1]:,}"

)


print(

    f"Interpretable signatures:     "
    f"{len(SIGNATURES.columns)-2:,}"

)


# ======================================================================
# 32. QC — FORMULA COVERAGE
# ======================================================================

print("\n" + "=" * 100)
print("FORMULA COVERAGE")
print("=" * 100)


formula_summary = (

    DATA

    .groupby(
        "polymer"
    )

    .agg(

        total_features=(
            "response_feature_id",
            "size"
        ),

        features_with_formula=(
            "has_formula",
            "sum"
        )
    )

    .reindex(
        POLYMER_ORDER
    )

    .reset_index()
)


formula_summary[
    "formula_pct"
] = (

    100

    *
    formula_summary[
        "features_with_formula"
    ]

    /
    formula_summary[
        "total_features"
    ]
)


ipy_display(

    formula_summary.round(
        2
    )

)


formula_summary.to_csv(

    OUTPUT_DIR
    / "11_formula_coverage.csv",

    index=False
)


# ======================================================================
# 33. QC — MS2 PEAK RETENTION
# ======================================================================

print("\n" + "=" * 100)
print("MS2 SPECTRUM QC")
print("=" * 100)


ms2_qc_summary = (

    SPECTRUM_QC

    .groupby(
        "polymer"
    )

    .agg(

        n_spectra=(
            "response_feature_id",
            "size"
        ),

        median_raw_fragments=(
            "raw_fragment_count",
            "median"
        ),

        median_fragments_after_filter=(
            "fragment_count_after_1pct_filter",
            "median"
        )
    )

    .reindex(
        POLYMER_ORDER
    )

    .reset_index()
)


ipy_display(

    ms2_qc_summary.round(
        2
    )

)


# ======================================================================
# 34. QC — SIGNATURE PREVALENCE
# ======================================================================

print("\n" + "=" * 100)
print("INTERPRETABLE SIGNATURE PREVALENCE")
print("=" * 100)


signature_feature_columns = [

    c
    for c in SIGNATURES.columns
    if c not in {

        "matrix_row",
        "response_feature_id"

    }

]


signature_prevalence = pd.DataFrame({

    "signature":
        signature_feature_columns,

    "n_features":
        [

            (
                SIGNATURES[c]
                >
                0
            ).sum()

            for c in signature_feature_columns

        ],

    "pct_features":
        [

            100

            *
            (
                SIGNATURES[c]
                >
                0
            ).mean()

            for c in signature_feature_columns

        ]
})


signature_prevalence = (

    signature_prevalence

    .sort_values(
        "pct_features",
        ascending=False
    )

    .reset_index(
        drop=True
    )
)


ipy_display(

    signature_prevalence.round(
        2
    )

)


signature_prevalence.to_csv(

    OUTPUT_DIR
    / "12_signature_prevalence.csv",

    index=False
)


# ======================================================================
# 35. DATASET SUMMARY BY RESPONSE CLASS
# ======================================================================

print("\n" + "=" * 100)
print("AVAILABLE FEATURES BY RESPONSE CLASS")
print("=" * 100)


response_summary = (

    DATA

    .groupby(
        [
            "polymer",
            "response_class"
        ]
    )

    .size()

    .reset_index(
        name="n"
    )
)


response_pivot = (

    response_summary

    .pivot(

        index="polymer",
        columns="response_class",
        values="n"
    )

    .reindex(
        POLYMER_ORDER
    )

    .fillna(
        0
    )

    .astype(
        int
    )
)


ipy_display(
    response_pivot
)


# ======================================================================
# 36. FINAL SAFETY CHECK — NO TARGET LEAKAGE IN MS1 TABLE
# ======================================================================

for forbidden in [

    "response_class",
    "R",
    "source_condition",
    "spectype",
    "rt"

]:

    if forbidden in feature_cols:

        raise RuntimeError(

            f"Leakage risk: {forbidden} "
            f"was accidentally included in MS1 predictors."

        )


print("\n" + "=" * 100)
print("STEP 3 COMPLETE")
print("=" * 100)


print(
    """
Created:

01_feature_metadata.csv
    Feature identity, response and provenance metadata.

02_MS1_molecular_descriptors.csv
    Formula/composition-level predictor block.

03_fragment_bin_definitions.csv
    Fragment fingerprint column definitions.

04_neutral_loss_bin_definitions.csv
    Neutral-loss fingerprint column definitions.

05_MS2_fragment_fingerprint.npz
    Sparse fragment-ion representation.

06_MS2_neutral_loss_fingerprint.npz
    Sparse delta-m/z / neutral-loss representation.

07_MS2_spectrum_QC.csv
    Spectrum-level quality information.

08_interpretable_signature_matrix.csv
    Interpretable MS2 mass-loss signatures plus
    potential elemental formula-change neighborhoods.

09_model_targets.csv
    Polymer, R and response class.
    Stored separately from predictors.

10_representation_manifest.json
    Description of the generated matrices.

11_formula_coverage.csv
12_signature_prevalence.csv
"""
)


print(
    "\nSaved to:"
)

print(
    OUTPUT_DIR
)