# ============================================================
# FEATURE-LEVEL MS2 LINKAGE AND COVERAGE AUDIT
# ============================================================
#
# PURPOSE
# ------------------------------------------------------------
# Verify whether MGF entries correspond directly to the
# feature IDs in the original quant / response tables.
#
# OUTPUTS
# ------------------------------------------------------------
# For each polymer:
#
# - response features
# - MGF entries
# - direct FEATURE_ID matches
# - formula + MS2 matches
# - depleted + MS2
# - persistent + MS2
# - induced + MS2
#
# Also records:
# - MGF spectrum type
# - merged across N samples
# - Hydro / Chloro provenance
# - number of fragment peaks
#
# ============================================================


# ============================================================
# 1. MOUNT DRIVE
# ============================================================

from google.colab import drive
drive.mount("/content/drive", force_remount=False)


# ============================================================
# 2. IMPORTS
# ============================================================

from pathlib import Path
import re
import numpy as np
import pandas as pd

from IPython.display import display as ipy_display


# ============================================================
# 3. PATHS
# ============================================================

STUDY_DIR = Path(
    "/content/drive/MyDrive/Colab Notebooks/NEW PLASTIC STUDY"
)

RESPONSE_FILE = (
    STUDY_DIR
    / "RESULTS"
    / "MOLECULAR_RESPONSE_LANDSCAPE"
    / "feature_level_chlorination_response.csv"
)

OUTPUT_DIR = (
    STUDY_DIR
    / "RESULTS"
    / "MS2_FEATURE_LINKAGE_AUDIT"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 4. FILE MAPS
# ============================================================

MGF_MAP = {
    "TPU_Ester": STUDY_DIR / "ESTER_2.mgf",
    "TPU_Ether": STUDY_DIR / "Ether_2.mgf",
    "TPU_Hard":  STUDY_DIR / "Hard_2.mgf",
    "PET":       STUDY_DIR / "PET_2.mgf",
    "PCL":       STUDY_DIR / "PCL_2.mgf",
    "PA6":       STUDY_DIR / "PA6_2.mgf",
    "PS":        STUDY_DIR / "PS_2.mgf",
    "PE":        STUDY_DIR / "PE_2.mgf",
    "PP":        STUDY_DIR / "PP_2.mgf",
    "PVC":       STUDY_DIR / "PVC_2.mgf"
}

POLYMER_ORDER = list(MGF_MAP.keys())


# ============================================================
# 5. LOAD RESPONSE TABLE
# ============================================================

if not RESPONSE_FILE.exists():
    raise FileNotFoundError(
        f"Response file not found:\n{RESPONSE_FILE}"
    )

RESPONSE = pd.read_csv(RESPONSE_FILE)

print("=" * 100)
print("RESPONSE TABLE")
print("=" * 100)
print(f"Rows: {len(RESPONSE):,}")
print(RESPONSE.columns.tolist())


# ============================================================
# 6. IDENTIFY FEATURE-ID COLUMN IN RESPONSE TABLE
# ============================================================
#
# We first look for a direct feature-id column.
#
# ============================================================

candidate_feature_id_cols = [
    "feature_id",
    "FEATURE_ID",
    "Feature ID",
    "row ID",
    "row_id",
    "id",
    "ID"
]

FEATURE_ID_COL = None

for col in candidate_feature_id_cols:
    if col in RESPONSE.columns:
        FEATURE_ID_COL = col
        break


# ============================================================
# 7. FALLBACK FEATURE ID
# ============================================================
#
# If the response table does not retain the original MZmine
# feature ID, use row order as a temporary fallback.
#
# This is NOT assumed to be correct; the audit will clearly
# report when this fallback is being used.
#
# ============================================================

if FEATURE_ID_COL is None:

    print(
        "\nWARNING: No explicit feature-ID column found "
        "in response table."
    )

    print(
        "Using response-table row number + 1 as a provisional "
        "feature ID for linkage testing."
    )

    RESPONSE["_feature_id_for_audit"] = (
        np.arange(len(RESPONSE)) + 1
    )

    FEATURE_ID_COL = "_feature_id_for_audit"

    FEATURE_ID_SOURCE = "row_order_fallback"

else:

    FEATURE_ID_SOURCE = FEATURE_ID_COL


# ============================================================
# 8. CLEAN RESPONSE TABLE
# ============================================================

for col in ["mz", "rt", "R"]:

    if col in RESPONSE.columns:

        RESPONSE[col] = pd.to_numeric(
            RESPONSE[col],
            errors="coerce"
        )


RESPONSE[FEATURE_ID_COL] = pd.to_numeric(
    RESPONSE[FEATURE_ID_COL],
    errors="coerce"
)


RESPONSE = RESPONSE.dropna(
    subset=[
        "polymer",
        FEATURE_ID_COL
    ]
).copy()


RESPONSE[FEATURE_ID_COL] = (
    RESPONSE[FEATURE_ID_COL]
    .astype(int)
)


# ============================================================
# 9. SIMPLE MGF PARSER
# ============================================================

def parse_int(value):

    if value is None:
        return np.nan

    try:
        return int(
            float(
                str(value).strip()
            )
        )
    except:
        return np.nan


def parse_float(value):

    if value is None:
        return np.nan

    try:
        return float(
            str(value).strip()
        )
    except:
        return np.nan


def classify_source_condition(filename_field):

    if filename_field is None:
        return "Unknown"

    text = str(
        filename_field
    ).lower()

    has_chloro = (
        "chloro" in text
        or
        "cholor" in text
    )

    has_hydro = (
        "hydro" in text
    )

    if has_chloro and has_hydro:
        return "Both"

    elif has_chloro:
        return "Chloro_only"

    elif has_hydro:
        return "Hydro_only"

    else:
        return "Unknown"


def parse_mgf_feature_metadata(
    path,
    polymer
):

    rows = []

    inside = False
    metadata = {}
    n_peaks = 0
    spectrum_number = 0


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
                n_peaks = 0

                continue


            if line.upper() == "END IONS":

                if not inside:
                    continue

                spectrum_number += 1

                filename_field = metadata.get(
                    "FILENAME",
                    ""
                )

                rows.append({

                    "polymer":
                        polymer,

                    "mgf_file":
                        path.name,

                    "spectrum_number":
                        spectrum_number,

                    "feature_id":
                        parse_int(
                            metadata.get(
                                "FEATURE_ID"
                            )
                        ),

                    "featurelist_feature_id":
                        metadata.get(
                            "FEATURELIST_FEATURE_ID",
                            ""
                        ),

                    "precursor_mz":
                        (
                            parse_float(
                                str(
                                    metadata.get(
                                        "PEPMASS",
                                        ""
                                    )
                                ).split()[0]
                            )
                        ),

                    "rt_seconds":
                        parse_float(
                            metadata.get(
                                "RTINSECONDS"
                            )
                        ),

                    "spectype":
                        metadata.get(
                            "SPECTYPE",
                            ""
                        ),

                    "merged_across_n_samples":
                        parse_int(
                            metadata.get(
                                "MERGED_ACROSS_N_SAMPLES"
                            )
                        ),

                    "collision_energy":
                        metadata.get(
                            "COLLISION_ENERGY",
                            ""
                        ),

                    "fragmentation_method":
                        metadata.get(
                            "FRAGMENTATION_METHOD",
                            ""
                        ),

                    "isolation_window":
                        parse_float(
                            metadata.get(
                                "ISOLATION_WINDOW"
                            )
                        ),

                    "ionmode":
                        metadata.get(
                            "IONMODE",
                            ""
                        ),

                    "source_filenames":
                        filename_field,

                    "source_condition":
                        classify_source_condition(
                            filename_field
                        ),

                    "source_scan_usi":
                        metadata.get(
                            "SOURCE_SCAN_USI",
                            ""
                        ),

                    "num_peaks":
                        parse_int(
                            metadata.get(
                                "NUM PEAKS"
                            )
                        ),

                    "counted_peaks":
                        n_peaks
                })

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

                    float(parts[0])
                    float(parts[1])

                    n_peaks += 1

                except:
                    pass


    return pd.DataFrame(
        rows
    )


# ============================================================
# 10. PARSE ALL MGF FILES
# ============================================================

mgf_tables = []

print("\n" + "=" * 100)
print("PARSING MGF FEATURE METADATA")
print("=" * 100)


for polymer in POLYMER_ORDER:

    path = MGF_MAP[polymer]

    if not path.exists():

        raise FileNotFoundError(
            f"Missing MGF file:\n{path}"
        )


    df = parse_mgf_feature_metadata(
        path,
        polymer
    )


    print(
        f"{polymer:<12s}: "
        f"{len(df):,} MGF entries"
    )


    mgf_tables.append(
        df
    )


MGF = pd.concat(
    mgf_tables,
    ignore_index=True
)


# ============================================================
# 11. DIRECT FEATURE-ID LINKAGE
# ============================================================

linked_rows = []


for polymer in POLYMER_ORDER:

    response_poly = RESPONSE[
        RESPONSE[
            "polymer"
        ]
        ==
        polymer
    ].copy()


    mgf_poly = MGF[
        MGF[
            "polymer"
        ]
        ==
        polymer
    ].copy()


    response_poly = response_poly.rename(
        columns={
            FEATURE_ID_COL:
                "feature_id"
        }
    )


    linked = response_poly.merge(
        mgf_poly,
        on=[
            "polymer",
            "feature_id"
        ],
        how="left",
        suffixes=(
            "_response",
            "_mgf"
        ),
        indicator=True
    )


    linked_rows.append(
        linked
    )


LINKED = pd.concat(
    linked_rows,
    ignore_index=True
)


LINKED[
    "direct_feature_id_match"
] = (
    LINKED[
        "_merge"
    ]
    ==
    "both"
)


# ============================================================
# 12. FORMULA + MS2 FLAG
# ============================================================

if "molecularFormula" in LINKED.columns:

    LINKED[
        "has_formula"
    ] = (

        LINKED[
            "molecularFormula"
        ]
        .notna()

        &

        (
            LINKED[
                "molecularFormula"
            ]
            .astype(str)
            .str.strip()
            !=
            ""
        )
    )

else:

    LINKED[
        "has_formula"
    ] = False


LINKED[
    "formula_plus_MS2"
] = (

    LINKED[
        "direct_feature_id_match"
    ]

    &

    LINKED[
        "has_formula"
    ]
)


# ============================================================
# 13. CHECK MZ + RT CONSISTENCY FOR DIRECT MATCHES
# ============================================================

if "mz" in LINKED.columns:

    LINKED[
        "mz_difference"
    ] = np.abs(

        LINKED[
            "mz"
        ]

        -

        LINKED[
            "precursor_mz"
        ]
    )


    LINKED[
        "mz_error_ppm"
    ] = (

        1e6

        *
        LINKED[
            "mz_difference"
        ]

        /

        LINKED[
            "mz"
        ]
    )

else:

    LINKED[
        "mz_error_ppm"
    ] = np.nan


if "rt" in LINKED.columns:

    LINKED[
        "mgf_rt_minutes"
    ] = (

        LINKED[
            "rt_seconds"
        ]
        /
        60.0
    )


    LINKED[
        "rt_difference_min"
    ] = np.abs(

        LINKED[
            "rt"
        ]

        -

        LINKED[
            "mgf_rt_minutes"
        ]
    )

else:

    LINKED[
        "rt_difference_min"
    ] = np.nan


# ============================================================
# 14. MAIN POLYMER SUMMARY
# ============================================================

summary_rows = []


for polymer in POLYMER_ORDER:

    d_resp = RESPONSE[
        RESPONSE[
            "polymer"
        ]
        ==
        polymer
    ]


    d_mgf = MGF[
        MGF[
            "polymer"
        ]
        ==
        polymer
    ]


    d_link = LINKED[
        LINKED[
            "polymer"
        ]
        ==
        polymer
    ]


    matched = d_link[
        d_link[
            "direct_feature_id_match"
        ]
    ]


    formula_ms2 = d_link[
        d_link[
            "formula_plus_MS2"
        ]
    ]


    summary_rows.append({

        "polymer":
            polymer,

        "response_features":
            len(
                d_resp
            ),

        "MGF_entries":
            len(
                d_mgf
            ),

        "direct_feature_ID_matches":
            matched[
                "feature_id"
            ].nunique(),

        "direct_match_pct":
            (
                100
                *
                matched[
                    "feature_id"
                ].nunique()
                /
                len(
                    d_resp
                )

                if len(
                    d_resp
                ) > 0

                else np.nan
            ),

        "formula_plus_MS2":
            formula_ms2[
                "feature_id"
            ].nunique(),

        "Depleted_plus_MS2":
            matched.loc[
                matched[
                    "response_class"
                ]
                ==
                "Depleted",

                "feature_id"
            ].nunique(),

        "Persistent_plus_MS2":
            matched.loc[
                matched[
                    "response_class"
                ]
                ==
                "Persistent",

                "feature_id"
            ].nunique(),

        "Induced_plus_MS2":
            matched.loc[
                matched[
                    "response_class"
                ]
                ==
                "Induced",

                "feature_id"
            ].nunique(),

        "median_fragments":
            matched[
                "counted_peaks"
            ].median(),

        "median_merged_samples":
            matched[
                "merged_across_n_samples"
            ].median(),

        "single_scan_entries":
            (
                matched[
                    "spectype"
                ]
                ==
                "SINGLE_SCAN"
            ).sum(),

        "merged_entries":
            (
                matched[
                    "spectype"
                ]
                !=
                "SINGLE_SCAN"
            ).sum(),

        "Hydro_only":
            (
                matched[
                    "source_condition"
                ]
                ==
                "Hydro_only"
            ).sum(),

        "Chloro_only":
            (
                matched[
                    "source_condition"
                ]
                ==
                "Chloro_only"
            ).sum(),

        "Both_Hydro_and_Chloro":
            (
                matched[
                    "source_condition"
                ]
                ==
                "Both"
            ).sum(),

        "median_mz_error_ppm":
            matched[
                "mz_error_ppm"
            ].median(),

        "median_rt_difference_min":
            matched[
                "rt_difference_min"
            ].median()
    })


SUMMARY = pd.DataFrame(
    summary_rows
)


# ============================================================
# 15. RESPONSE-CLASS COVERAGE TABLE
# ============================================================

class_rows = []


for polymer in POLYMER_ORDER:

    d = LINKED[
        LINKED[
            "polymer"
        ]
        ==
        polymer
    ]


    for response_class in [
        "Depleted",
        "Persistent",
        "Induced"
    ]:

        c = d[
            d[
                "response_class"
            ]
            ==
            response_class
        ]


        n_total = len(
            c
        )


        n_ms2 = (
            c[
                "direct_feature_id_match"
            ]
            .sum()
        )


        class_rows.append({

            "polymer":
                polymer,

            "response_class":
                response_class,

            "n_features":
                n_total,

            "n_with_direct_MS2":
                n_ms2,

            "coverage_pct":
                (
                    100
                    *
                    n_ms2
                    /
                    n_total

                    if n_total > 0

                    else np.nan
                )
        })


CLASS_COVERAGE = pd.DataFrame(
    class_rows
)


# ============================================================
# 16. MGF PROVENANCE SUMMARY
# ============================================================

PROVENANCE = (

    MGF

    .groupby(
        [
            "polymer",
            "source_condition"
        ]
    )

    .size()

    .reset_index(
        name="n_entries"
    )
)


# ============================================================
# 17. SPECTRUM TYPE SUMMARY
# ============================================================

SPECTYPE_SUMMARY = (

    MGF

    .groupby(
        [
            "polymer",
            "spectype"
        ]
    )

    .size()

    .reset_index(
        name="n_entries"
    )
)


# ============================================================
# 18. DUPLICATE FEATURE-ID CHECK
# ============================================================

DUPLICATES = (

    MGF

    .groupby(
        [
            "polymer",
            "feature_id"
        ]
    )

    .size()

    .reset_index(
        name="n_mgf_entries"
    )
)


DUPLICATES = DUPLICATES[
    DUPLICATES[
        "n_mgf_entries"
    ]
    >
    1
].copy()


# ============================================================
# 19. UNMATCHED FEATURE IDs
# ============================================================

UNMATCHED_RESPONSE = LINKED[
    LINKED[
        "direct_feature_id_match"
    ]
    ==
    False
].copy()


# ============================================================
# 20. SAVE RESULTS
# ============================================================

SUMMARY.to_csv(
    OUTPUT_DIR
    / "01_feature_level_MS2_linkage_summary.csv",
    index=False
)

CLASS_COVERAGE.to_csv(
    OUTPUT_DIR
    / "02_response_class_MS2_coverage.csv",
    index=False
)

LINKED.to_csv(
    OUTPUT_DIR
    / "03_full_feature_MS2_linkage_table.csv",
    index=False
)

PROVENANCE.to_csv(
    OUTPUT_DIR
    / "04_MGF_source_condition_summary.csv",
    index=False
)

SPECTYPE_SUMMARY.to_csv(
    OUTPUT_DIR
    / "05_MGF_spectrum_type_summary.csv",
    index=False
)

DUPLICATES.to_csv(
    OUTPUT_DIR
    / "06_duplicate_MGF_feature_IDs.csv",
    index=False
)

UNMATCHED_RESPONSE.to_csv(
    OUTPUT_DIR
    / "07_unmatched_response_features.csv",
    index=False
)


# ============================================================
# 21. DISPLAY MAIN SUMMARY
# ============================================================

print("\n" + "=" * 100)
print("FEATURE-LEVEL MS2 LINKAGE SUMMARY")
print("=" * 100)

print(
    f"Feature-ID source used for audit: "
    f"{FEATURE_ID_SOURCE}"
)

ipy_display(
    SUMMARY.round(
        3
    )
)


# ============================================================
# 22. DISPLAY RESPONSE-CLASS COVERAGE
# ============================================================

print("\n" + "=" * 100)
print("MS2 COVERAGE BY RESPONSE CLASS")
print("=" * 100)

ipy_display(
    CLASS_COVERAGE.round(
        2
    )
)


# ============================================================
# 23. DISPLAY PROVENANCE
# ============================================================

print("\n" + "=" * 100)
print("MGF SOURCE CONDITION")
print("=" * 100)

ipy_display(
    PROVENANCE
)


# ============================================================
# 24. DISPLAY SPECTRUM TYPE
# ============================================================

print("\n" + "=" * 100)
print("MGF SPECTRUM TYPE")
print("=" * 100)

ipy_display(
    SPECTYPE_SUMMARY
)


# ============================================================
# 25. DUPLICATE CHECK
# ============================================================

print("\n" + "=" * 100)
print("DUPLICATE FEATURE-ID CHECK")
print("=" * 100)

print(
    f"Feature IDs with >1 MGF entry: "
    f"{len(DUPLICATES):,}"
)

if len(DUPLICATES) > 0:

    ipy_display(
        DUPLICATES.head(
            30
        )
    )


# ============================================================
# 26. UNMATCHED CHECK
# ============================================================

print("\n" + "=" * 100)
print("UNMATCHED RESPONSE FEATURES")
print("=" * 100)

print(
    f"Unmatched response features: "
    f"{len(UNMATCHED_RESPONSE):,}"
)

if len(UNMATCHED_RESPONSE) > 0:

    cols_to_show = [
        x
        for x in [
            "polymer",
            "feature_id",
            "mz",
            "rt",
            "response_class",
            "molecularFormula"
        ]
        if x in UNMATCHED_RESPONSE.columns
    ]

    ipy_display(
        UNMATCHED_RESPONSE[
            cols_to_show
        ]
        .head(
            30
        )
    )


# ============================================================
# 27. GLOBAL SUMMARY
# ============================================================

total_response = SUMMARY[
    "response_features"
].sum()

total_direct = SUMMARY[
    "direct_feature_ID_matches"
].sum()

total_formula_ms2 = SUMMARY[
    "formula_plus_MS2"
].sum()


print("\n" + "=" * 100)
print("GLOBAL LINKAGE SUMMARY")
print("=" * 100)

print(
    f"Total response features: "
    f"{total_response:,}"
)

print(
    f"Direct FEATURE_ID matches: "
    f"{total_direct:,} "
    f"({100*total_direct/total_response:.1f}%)"
)

print(
    f"Formula + MS2 features: "
    f"{total_formula_ms2:,} "
    f"({100*total_formula_ms2/total_response:.1f}%)"
)

print(
    f"Duplicate MGF feature IDs: "
    f"{len(DUPLICATES):,}"
)

print(
    f"Unmatched response features: "
    f"{len(UNMATCHED_RESPONSE):,}"
)


print("\nSaved results to:")

print(
    OUTPUT_DIR
)