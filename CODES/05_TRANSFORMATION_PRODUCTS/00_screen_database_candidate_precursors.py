
# ======================================================================
# CODE 2B: SPECTRAL RECOVERY + EXPANDED CHLORINATION SCREENING
# ======================================================================
#
# PURPOSE
# -------
# 1. Revisit missing spectral assignments from Code 1
# 2. Search for reference spectra across polymers
# 3. Recover original formulas where available
# 4. Screen all 55 compounds against all seven df_cl files
# 5. Identify mono-, di-, and trichlorination mass shifts
# 6. Compare neutral formula changes where formulas are available
# 7. Build an expanded pair table for Code 3
#
# No mzML or MGF rereading is required.
#
# OUTPUT FOLDER:
# NEW PLASTIC STUDY/55_COMPOUNDS_MS2_COMPARISON/CODE2B_EXPANDED
#
# ======================================================================

import os

import re
import json
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

# ======================================================================
# 1. PATHS
# ======================================================================

ROOT = Path(os.environ.get("PLASTIC_STUDY_DIR", str(Path(__file__).resolve().parent.parent / "DATA")))

CODE1 = ROOT / "55_COMPOUNDS_MS2_COMPARISON"
OUT = CODE1 / "CODE2B_EXPANDED"
OUT.mkdir(parents=True, exist_ok=True)

POLYMERS = ["PA6", "PCL", "PE", "PET", "PP", "PS", "PVC"]

print("=" * 78)
print("CODE 2B: EXPANDED PRECURSOR-PRODUCT SCREENING")
print("=" * 78)
print("Output:", OUT)

# ======================================================================
# 2. SETTINGS
# ======================================================================

# Exact neutral mass for substitution of H by Cl
CL_MINUS_H = 34.968852682 - 1.007825032

# Initial screening tolerance for observed precursor differences.
# These are screening thresholds, not identification tolerances.
SHIFT_TOL_DA = 0.025

# Tight and relaxed RT matching windows
RT_TIGHT_SEC = 45
RT_RELAXED_SEC = 120

# Original/candidate precursor matching tolerance
PRECURSOR_PPM = 20
PRECURSOR_DA = 0.015

# Maximum number of rejected alternatives reported per target
MAX_RECOVERY_ALTERNATIVES = 20

# Only the following substitutions are screened explicitly.
CHLORINATION_LEVELS = [1, 2, 3]

# ======================================================================
# 3. UTILITY FUNCTIONS
# ======================================================================

def text(x):
    if x is None:
        return ""
    try:
        if pd.isna(x):
            return ""
    except (TypeError, ValueError):
        pass
    return str(x).strip()

def num(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan

def norm_id(x):
    s = text(x)
    try:
        v = float(s)
        if v.is_integer():
            return str(int(v))
    except (TypeError, ValueError):
        pass
    return s.lower()

def norm_name(x):
    return re.sub(r"[^a-z0-9]", "", text(x).lower())

def find_file(patterns, exclude_output=True):
    matches = []

    for pattern in patterns:
        matches.extend(ROOT.rglob(pattern))

    if exclude_output:
        matches = [
            p for p in matches
            if CODE1 not in p.parents
        ]

    matches = sorted(
        set(p for p in matches if p.is_file()),
        key=lambda p: (len(p.parts), str(p))
    )

    return matches[0] if matches else None

def find_column(df, options):
    lookup = {
        c.lower().strip(): c
        for c in df.columns
    }

    for option in options:
        if option.lower().strip() in lookup:
            return lookup[option.lower().strip()]

    return None

def ppm_error(observed, expected):
    if not np.isfinite(observed) or not np.isfinite(expected):
        return np.nan
    if expected == 0:
        return np.nan
    return (observed - expected) / expected * 1e6

def save_csv(df, name):
    path = OUT / name
    df.to_csv(path, index=False)
    print(f"Saved: {name} ({len(df):,} rows)")

# ======================================================================
# 4. LOAD CODE 1 AND CODE 2 DATA
# ======================================================================

required = {
    "targets": CODE1 / "02_TARGET_FEATURES.csv",
    "all_matches": CODE1 / "05_ALL_SPECTRAL_MATCHES.csv",
    "accepted": CODE1 / "06_ACCEPTED_SPECTRAL_MATCHES.csv",
    "metadata": CODE1 / "09_EXTRACTED_SPECTRA_METADATA.csv"
}

for label, path in required.items():
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {label}: {path}"
        )

targets = pd.read_csv(required["targets"], low_memory=False)
all_matches = pd.read_csv(
    required["all_matches"], low_memory=False
)
accepted = pd.read_csv(required["accepted"], low_memory=False)
metadata = pd.read_csv(required["metadata"], low_memory=False)

summary_path = find_file(["Summary55.csv"])
scan_path = find_file(["ALL_SCAN_IDS.csv"])

if summary_path is None or scan_path is None:
    raise FileNotFoundError(
        "Summary55.csv or ALL_SCAN_IDS.csv not found."
    )

summary55 = pd.read_csv(summary_path, low_memory=False)
scan_table = pd.read_csv(scan_path, low_memory=False)

print("\nInputs:")
print("Original compounds:", len(summary55))
print("Target records:", len(targets))
print("All spectral matches:", len(all_matches))
print("Accepted spectral matches:", len(accepted))

# ======================================================================
# 5. RECOVER FORMULAS FOR ORIGINAL COMPOUNDS
# ======================================================================

ATOMIC_MASSES = {
    "C": 12.000000000,
    "H": 1.007825032,
    "N": 14.003074004,
    "O": 15.994914620,
    "P": 30.973761998,
    "S": 31.972071174,
    "F": 18.998403163,
    "Cl": 34.968852682,
    "Br": 78.918337600,
    "I": 126.904468
}

def parse_formula(formula):

    formula = text(formula).replace(" ", "")

    if not formula:
        return None

    tokens = re.findall(
        r"([A-Z][a-z]?)(\d*)",
        formula
    )

    if not tokens:
        return None

    rebuilt = "".join(
        e + n for e, n in tokens
    )

    if rebuilt != formula:
        return None

    counts = Counter()

    for element, amount in tokens:

        if element not in ATOMIC_MASSES:
            return None

        counts[element] += int(amount) if amount else 1

    return counts

def formula_mass(formula):
    parsed = parse_formula(formula)
    if parsed is None:
        return np.nan
    return sum(
        ATOMIC_MASSES[e] * n
        for e, n in parsed.items()
    )

def formula_difference(a, b):

    fa = parse_formula(a)
    fb = parse_formula(b)

    if fa is None or fb is None:
        return None

    return {
        element: fb.get(element, 0) - fa.get(element, 0)
        for element in sorted(set(fa) | set(fb))
        if fb.get(element, 0) != fa.get(element, 0)
    }

def classify_formula_delta(delta):

    if delta is None:
        return "FORMULA_UNAVAILABLE"

    for n in CHLORINATION_LEVELS:
        if delta == {"Cl": n, "H": -n}:
            return f"DIRECT_{n}CL_SUBSTITUTION"

    if delta.get("Cl", 0) > 0:
        return "CL_ADDITION_WITH_OTHER_CHANGES"

    return "NO_NET_CL_ADDITION"

# Known formulas for specific previously discussed compounds.
# These are neutral formulas and should be verified against
# the identities in Summary55.csv.

KNOWN_FORMULAS = {
    norm_name("Diphenylamine"): "C12H11N",
    norm_name("1-Naphthol"): "C10H8O",
    norm_name("2-Naphthol"): "C10H8O",
    norm_name("Diphenyl phosphate"): "C12H11O4P",
    norm_name("N-Butylbenzenesulfonamide"): "C10H15NO2S"
}

summary_name_col = find_column(
    summary55,
    ["Figure_Compound", "Compound_Name", "Name"]
)

summary_formula_col = find_column(
    summary55,
    [
        "MolecularFormula",
        "molecularFormula",
        "Formula",
        "formula"
    ]
)

if summary_name_col is None:
    raise ValueError(
        "Cannot identify compound name column in Summary55.csv"
    )

formula_rows = []

for _, r in summary55.iterrows():

    name = text(r[summary_name_col])

    supplied_formula = (
        text(r[summary_formula_col])
        if summary_formula_col else ""
    )

    if parse_formula(supplied_formula) is not None:
        formula = supplied_formula
        source = "SUMMARY55"

    elif norm_name(name) in KNOWN_FORMULAS:
        formula = KNOWN_FORMULAS[norm_name(name)]
        source = "KNOWN_REFERENCE_FORMULA"

    else:
        formula = ""
        source = "UNAVAILABLE"

    formula_rows.append({
        "compound": name,
        "name_key": norm_name(name),
        "formula": formula,
        "formula_source": source,
        "neutral_exact_mass": formula_mass(formula)
    })

formula_df = pd.DataFrame(formula_rows)

save_csv(
    formula_df,
    "CODE2B_01_ORIGINAL_FORMULA_AUDIT.csv"
)

formula_lookup = {
    r["name_key"]: r["formula"]
    for _, r in formula_df.iterrows()
    if r["formula"]
}

# ======================================================================
# 6. SPECTRAL RECOVERY AUDIT
# ======================================================================

accepted_ids = set(
    accepted["target_id"].astype(str)
)

recovery_targets = targets[
    ~targets["target_id"].astype(str).isin(accepted_ids)
].copy()

recovery_rows = []

for _, target in recovery_targets.iterrows():

    target_id = text(target["target_id"])

    options = all_matches[
        all_matches["target_id"].astype(str) == target_id
    ].copy()

    if options.empty:

        recovery_rows.append({
            "target_id": target_id,
            "compound": target["compound"],
            "target_polymer": target["polymer"],
            "recovery_status": "NO_MASS_MATCH",
            "alternative_count": 0
        })

        continue

    options["abs_ppm"] = pd.to_numeric(
        options["ppm_error"],
        errors="coerce"
    ).abs()

    options["abs_rt"] = pd.to_numeric(
        options["rt_error_seconds"],
        errors="coerce"
    ).abs()

    options = options.sort_values(
        ["same_polymer", "abs_rt", "abs_ppm"],
        ascending=[False, True, True],
        na_position="last"
    ).head(MAX_RECOVERY_ALTERNATIVES)

    for _, option in options.iterrows():

        same_polymer = (
            text(option["observed_polymer"])
            == text(target["polymer"])
        )

        rt_error = num(option["rt_error_seconds"])

        if same_polymer and np.isfinite(rt_error):

            if rt_error <= RT_TIGHT_SEC:
                status = "TIGHT_RT_REVIEW"

            elif rt_error <= RT_RELAXED_SEC:
                status = "RELAXED_RT_REVIEW"

            else:
                status = "RT_MISMATCH"

        elif same_polymer:
            status = "SAME_POLYMER_RT_UNAVAILABLE"

        else:
            status = "CROSS_POLYMER_REFERENCE"

        recovery_rows.append({
            "target_id": target_id,
            "compound": target["compound"],
            "target_polymer": target["polymer"],
            "observed_polymer":
                option["observed_polymer"],
            "spectrum_file":
                option["spectrum_file"],
            "spectrum_key":
                option["spectrum_key"],
            "observed_scan_id":
                option["observed_scan_id"],
            "target_mz":
                option["target_mz"],
            "observed_mz":
                option["observed_mz"],
            "ppm_error":
                option["ppm_error"],
            "target_rt_seconds":
                option["target_rt_seconds"],
            "observed_rt_seconds":
                option["observed_rt_seconds"],
            "rt_error_seconds":
                option["rt_error_seconds"],
            "recovery_status": status,
            "alternative_count": len(options)
        })

recovery_df = pd.DataFrame(recovery_rows)

save_csv(
    recovery_df,
    "CODE2B_02_UNRESOLVED_SPECTRAL_RECOVERY.csv"
)

# ======================================================================
# 7. CROSS-POLYMER REFERENCE SPECTRA
# ======================================================================

original_targets = targets[
    targets["target_type"] == "Original55"
].copy()

original_targets["name_key"] = (
    original_targets["compound"].map(norm_name)
)

accepted_original = accepted[
    accepted["target_type"] == "Original55"
].copy()

accepted_original["name_key"] = (
    accepted_original["compound"].map(norm_name)
)

cross_reference_rows = []

for name_key, group in original_targets.groupby("name_key"):

    compound = text(group.iloc[0]["compound"])

    available = accepted_original[
        accepted_original["name_key"] == name_key
    ]

    available_polymers = sorted(
        set(available["target_polymer"].dropna())
    )

    for polymer in POLYMERS:

        local = available[
            available["target_polymer"] == polymer
        ]

        other = available[
            available["target_polymer"] != polymer
        ]

        cross_reference_rows.append({
            "compound": compound,
            "polymer": polymer,
            "same_polymer_spectra": len(local),
            "cross_polymer_spectra": len(other),
            "cross_polymer_sources": "; ".join(
                sorted(
                    set(other["target_polymer"].dropna())
                )
            ),
            "available_polymers": "; ".join(
                available_polymers
            ),
            "same_polymer_available": len(local) > 0,
            "cross_polymer_available": len(other) > 0
        })

cross_reference_df = pd.DataFrame(cross_reference_rows)

save_csv(
    cross_reference_df,
    "CODE2B_03_CROSS_POLYMER_REFERENCE_AVAILABILITY.csv"
)

# ======================================================================
# 8. LOAD ALL SEVEN CHLORINATED FEATURE FILES
# ======================================================================

all_cl_rows = []
file_audit = []

for polymer in POLYMERS:

    path = find_file([
        f"df_cl_{polymer}.csv",
        f"df_cl_{polymer}(2).csv",
        f"df_cl_{polymer}*.csv"
    ])

    if path is None:
        print("WARNING: Missing df_cl file for", polymer)
        continue

    df = pd.read_csv(path, low_memory=False)

    mz_col = find_column(
        df,
        ["m/z", "ionMass", "mz"]
    )

    formula_col = find_column(
        df,
        ["molecularFormula", "formula"]
    )

    feature_col = find_column(
        df,
        ["featureId", "feature_id"]
    )

    name_col = find_column(
        df,
        ["name", "candidate"]
    )

    rt_col = find_column(
        df,
        ["retentionTimeInSeconds"]
    )

    score_col = find_column(
        df,
        ["ConfidenceScore", "confidence_score"]
    )

    adduct_col = find_column(
        df,
        ["adduct"]
    )

    if mz_col is None:
        print("WARNING: No precursor mass in", path.name)
        continue

    file_audit.append({
        "polymer": polymer,
        "file": path.name,
        "rows": len(df),
        "mz_column": mz_col,
        "formula_column": formula_col,
        "feature_column": feature_col,
        "rt_column": rt_col,
        "adduct_column": adduct_col
    })

    for idx, row in df.iterrows():

        mz = num(row[mz_col])

        if not np.isfinite(mz):
            continue

        all_cl_rows.append({
            "polymer": polymer,
            "candidate_row": idx,
            "feature_id": (
                norm_id(row[feature_col])
                if feature_col else ""
            ),
            "candidate": (
                text(row[name_col])
                if name_col else ""
            ),
            "candidate_formula": (
                text(row[formula_col])
                if formula_col else ""
            ),
            "candidate_mz": mz,
            "candidate_rt_seconds": (
                num(row[rt_col])
                if rt_col else np.nan
            ),
            "candidate_adduct": (
                text(row[adduct_col])
                if adduct_col else ""
            ),
            "confidence_score": (
                num(row[score_col])
                if score_col else np.nan
            ),
            "source_csv": path.name
        })

cl_df = pd.DataFrame(all_cl_rows)

if cl_df.empty:
    raise RuntimeError(
        "No chlorinated candidates loaded."
    )

save_csv(
    pd.DataFrame(file_audit),
    "CODE2B_04_DF_CL_FILE_AUDIT.csv"
)

print("\nTotal candidate feature rows:", len(cl_df))

# ======================================================================
# 9. BUILD ORIGINAL PRECURSOR REFERENCE TABLE
# ======================================================================

original_reference = original_targets[
    [
        "target_id",
        "compound",
        "polymer",
        "precursor_mz",
        "rt_seconds"
    ]
].copy()

original_reference["precursor_mz"] = pd.to_numeric(
    original_reference["precursor_mz"],
    errors="coerce"
)

original_reference["name_key"] = (
    original_reference["compound"].map(norm_name)
)

original_reference["original_formula"] = (
    original_reference["name_key"].map(formula_lookup)
)

original_reference = original_reference.dropna(
    subset=["precursor_mz"]
)

# ======================================================================
# 10. EXPANDED MASS-SHIFT SCREENING
# ======================================================================

# IMPORTANT:
# This is a precursor-ion screening step.
# It does not assume all candidate ions have identical adducts.
# Adduct verification is handled in the output classification.

expanded_rows = []

for polymer in POLYMERS:

    candidates = cl_df[
        cl_df["polymer"] == polymer
    ].copy()

    originals = original_reference[
        original_reference["polymer"] == polymer
    ].copy()

    if candidates.empty or originals.empty:
        continue

    candidate_masses = candidates["candidate_mz"].to_numpy(
        dtype=float
    )

    for _, original in originals.iterrows():

        original_mz = num(original["precursor_mz"])

        for n_cl in CHLORINATION_LEVELS:

            expected_shift = n_cl * CL_MINUS_H
            expected_candidate_mz = (
                original_mz + expected_shift
            )

            differences = (
                candidate_masses - expected_candidate_mz
            )

            matched_indices = np.where(
                np.abs(differences) <= SHIFT_TOL_DA
            )[0]

            for idx in matched_indices:

                candidate = candidates.iloc[idx]

                candidate_mz = num(
                    candidate["candidate_mz"]
                )

                delta = formula_difference(
                    original["original_formula"],
                    candidate["candidate_formula"]
                )

                formula_class = classify_formula_delta(
                    delta
                )

                observed_shift = (
                    candidate_mz - original_mz
                )

                formula_supported = (
                    formula_class
                    == f"DIRECT_{n_cl}CL_SUBSTITUTION"
                )

                expanded_rows.append({
                    "polymer": polymer,
                    "original": original["compound"],
                    "original_target_id":
                        original["target_id"],
                    "original_formula":
                        original["original_formula"],
                    "original_mz": original_mz,
                    "original_rt_seconds":
                        original["rt_seconds"],
                    "candidate":
                        candidate["candidate"],
                    "candidate_feature_id":
                        candidate["feature_id"],
                    "candidate_formula":
                        candidate["candidate_formula"],
                    "candidate_mz": candidate_mz,
                    "candidate_rt_seconds":
                        candidate["candidate_rt_seconds"],
                    "candidate_adduct":
                        candidate["candidate_adduct"],
                    "confidence_score":
                        candidate["confidence_score"],
                    "n_chlorine_substitutions": n_cl,
                    "expected_shift_da":
                        expected_shift,
                    "observed_shift_da":
                        observed_shift,
                    "shift_error_da":
                        observed_shift - expected_shift,
                    "formula_delta": (
                        json.dumps(delta)
                        if delta is not None else ""
                    ),
                    "formula_class":
                        formula_class,
                    "formula_supported":
                        formula_supported,
                    "source_csv":
                        candidate["source_csv"]
                })

expanded_columns = [
    "polymer", "original", "original_target_id",
    "original_formula", "original_mz",
    "original_rt_seconds", "candidate",
    "candidate_feature_id", "candidate_formula",
    "candidate_mz", "candidate_rt_seconds",
    "candidate_adduct", "confidence_score",
    "n_chlorine_substitutions", "expected_shift_da",
    "observed_shift_da", "shift_error_da",
    "formula_delta", "formula_class",
    "formula_supported", "source_csv"
]

expanded_df = pd.DataFrame(
    expanded_rows,
    columns=expanded_columns
)

save_csv(
    expanded_df,
    "CODE2B_05_EXPANDED_MASS_SHIFT_CANDIDATES.csv"
)

# ======================================================================
# 11. ATTACH SPECTRAL AVAILABILITY
# ======================================================================

accepted["target_id"] = (
    accepted["target_id"].astype(str)
)

spectrum_counts = (
    accepted.groupby("target_id")
    .size()
    .to_dict()
)

scan_supported_counts = (
    accepted[
        accepted["evidence_class"]
        == "MASS_RT_POLYMER_SCAN_SUPPORTED"
    ]
    .groupby("target_id")
    .size()
    .to_dict()
)

# For expanded candidates, associate existing Code 1
# priority targets by polymer + feature ID.
candidate_targets = targets[
    targets["target_type"] == "ChlorinatedCandidate"
].copy()

candidate_target_lookup = {}

for _, r in candidate_targets.iterrows():

    key = (
        text(r["polymer"]),
        norm_id(r["feature_id"])
    )

    candidate_target_lookup[key] = text(r["target_id"])

availability_rows = []

for _, row in expanded_df.iterrows():

    original_id = text(row["original_target_id"])

    candidate_id = candidate_target_lookup.get(
        (
            text(row["polymer"]),
            norm_id(row["candidate_feature_id"])
        ),
        ""
    )

    original_count = spectrum_counts.get(
        original_id, 0
    )

    candidate_count = spectrum_counts.get(
        candidate_id, 0
    )

    same_polymer_pair = (
        original_count > 0
        and candidate_count > 0
    )

    cross_refs = cross_reference_df[
        (
            cross_reference_df["compound"].map(norm_name)
            == norm_name(row["original"])
        )
        &
        (
            cross_reference_df["polymer"]
            == row["polymer"]
        )
    ]

    cross_count = (
        int(cross_refs.iloc[0]["cross_polymer_spectra"])
        if len(cross_refs) else 0
    )

    if same_polymer_pair:
        availability_class = "SAME_POLYMER_PAIR"

    elif candidate_count > 0 and cross_count > 0:
        availability_class = "CROSS_POLYMER_REFERENCE_PAIR"

    elif candidate_count > 0:
        availability_class = "CANDIDATE_ONLY"

    elif original_count > 0:
        availability_class = "ORIGINAL_ONLY"

    else:
        availability_class = "SPECTRAL_RECOVERY_NEEDED"

    availability_rows.append({
        **row.to_dict(),
        "candidate_target_id": candidate_id,
        "original_spectra": original_count,
        "candidate_spectra": candidate_count,
        "original_scan_supported":
            scan_supported_counts.get(original_id, 0),
        "candidate_scan_supported":
            scan_supported_counts.get(candidate_id, 0),
        "cross_polymer_reference_spectra":
            cross_count,
        "spectral_availability_class":
            availability_class
    })

expanded_availability = pd.DataFrame(
    availability_rows
)

save_csv(
    expanded_availability,
    "CODE2B_06_EXPANDED_SPECTRAL_AVAILABILITY.csv"
)

# ======================================================================
# 12. PRIORITY RANKING
# ======================================================================

ranked = expanded_availability.copy()

if not ranked.empty:

    ranked["priority_score"] = 0

    ranked.loc[
        ranked["formula_supported"],
        "priority_score"
    ] += 4

    ranked.loc[
        ranked["spectral_availability_class"]
        == "SAME_POLYMER_PAIR",
        "priority_score"
    ] += 4

    ranked.loc[
        ranked["spectral_availability_class"]
        == "CROSS_POLYMER_REFERENCE_PAIR",
        "priority_score"
    ] += 2

    ranked.loc[
        ranked["original_scan_supported"] > 0,
        "priority_score"
    ] += 1

    ranked.loc[
        ranked["candidate_scan_supported"] > 0,
        "priority_score"
    ] += 1

    ranked["analysis_tier"] = "REVIEW"

    ranked.loc[
        ranked["formula_supported"]
        &
        (
            ranked["spectral_availability_class"]
            == "SAME_POLYMER_PAIR"
        ),
        "analysis_tier"
    ] = "TIER_1"

    ranked.loc[
        ranked["formula_supported"]
        &
        (
            ranked["spectral_availability_class"]
            == "CROSS_POLYMER_REFERENCE_PAIR"
        ),
        "analysis_tier"
    ] = "TIER_2"

    ranked.loc[
        (
            ranked["spectral_availability_class"]
            == "SAME_POLYMER_PAIR"
        )
        &
        (~ranked["formula_supported"]),
        "analysis_tier"
    ] = "TIER_3_EXPLORATORY"

    ranked = ranked.sort_values(
        ["priority_score", "confidence_score"],
        ascending=[False, False]
    )

else:

    ranked["priority_score"] = pd.Series(dtype=int)
    ranked["analysis_tier"] = pd.Series(dtype=str)

save_csv(
    ranked,
    "CODE2B_07_EXPANDED_PAIR_RANKING.csv"
)

# ======================================================================
# 13. PREPARE CODE 3 INPUT
# ======================================================================

code3 = ranked[
    ranked["spectral_availability_class"].isin([
        "SAME_POLYMER_PAIR",
        "CROSS_POLYMER_REFERENCE_PAIR"
    ])
].copy()

save_csv(
    code3,
    "CODE2B_08_CODE3_EXPANDED_INPUT.csv"
)

# ======================================================================
# 14. SUMMARIES
# ======================================================================

summary_rows = [
    {
        "metric": "Original compounds",
        "value": len(formula_df)
    },
    {
        "metric": "Original formulas available",
        "value": int(
            formula_df["formula"].ne("").sum()
        )
    },
    {
        "metric": "Chlorinated feature rows screened",
        "value": len(cl_df)
    },
    {
        "metric": "Expanded mass-shift pair rows",
        "value": len(expanded_df)
    },
    {
        "metric": "Formula-supported substitutions",
        "value": (
            int(expanded_df["formula_supported"].sum())
            if len(expanded_df) else 0
        )
    },
    {
        "metric": "Pairs with spectral references",
        "value": len(code3)
    },
    {
        "metric": "Unresolved target records audited",
        "value": len(recovery_targets)
    }
]

summary_df = pd.DataFrame(summary_rows)

save_csv(
    summary_df,
    "CODE2B_09_SUMMARY.csv"
)

print("\n" + "=" * 78)
print("CODE 2B COMPLETE")
print("=" * 78)

print(summary_df.to_string(index=False))

print("\nFormula change classes:")

if len(expanded_df):
    print(
        expanded_df["formula_class"]
        .value_counts()
        .rename_axis("Class")
        .reset_index(name="Pairs")
    )

print("\nSpectral availability:")

if len(ranked):
    print(
        ranked["spectral_availability_class"]
        .value_counts()
        .rename_axis("Availability")
        .reset_index(name="Pairs")
    )

print("\nTop expanded candidate pairs:")

if len(ranked):
    print(
        ranked[
            [
                "polymer",
                "original",
                "candidate",
                "original_formula",
                "candidate_formula",
                "observed_shift_da",
                "formula_class",
                "original_spectra",
                "candidate_spectra",
                "analysis_tier"
            ]
        ].head(30)
    )

print("\nResults saved to:")
print(OUT)
