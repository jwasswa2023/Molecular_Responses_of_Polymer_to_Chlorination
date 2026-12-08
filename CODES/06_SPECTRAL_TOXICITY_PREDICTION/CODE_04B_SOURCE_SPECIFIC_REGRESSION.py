
# =============================================================================
# CODE 4B
# SOURCE-SPECIFIC REGRESSION TARGET CONSOLIDATION
# AND DATASET OPTIMIZATION
# =============================================================================
#
# PURPOSE
# -------
# Correct the unnecessarily restrictive cross-source
# target consolidation performed in Code 4.
#
# PRIMARY SOURCES
# ---------------
# Fish static LC50:
#     fish_static_results_applicationmodel.csv
#
# Fish flow-through LC50:
#     fish_flow_results_applicationmodel.csv
#
# Remaining endpoints:
#     Original endpoint-specific train/test datasets.
#
# IMPORTANT
# ---------
# No cross-source target averaging.
# No arbitrary toxicity target transformation.
# No predicted toxicity used as experimental targets.
# No automatic merging of external validation targets.
# No additional database downloads.
# No SIRIUS.
# No model training.
# No automatic browser downloads.
# =============================================================================

from google.colab import drive
from pathlib import Path as _DrivePath
if not _DrivePath("/content/drive/MyDrive").is_dir():
    drive.mount("/content/drive")
import os
import re
import json
import time
import shutil
import hashlib
import zipfile
from pathlib import Path
from datetime import datetime
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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

REPO = ROOT / "11_ORIGINAL_REPOSITORIES" / "MS2Tox"

REPORT_DIR = (
    INVENTORY
    / "CODE_04B_SOURCE_SPECIFIC_REGRESSION"
    / RUN_ID
)

TOXICITY_DIR = (
    ROOT
    / "01_EXPERIMENTAL_TOXICITY_DATA"
    / "MS2Tox"
    / "CODE_04B"
    / RUN_ID
)

PAIRED_DIR = (
    ROOT
    / "06_SPECTRAL_VALIDATION"
    / "MS2Tox"
    / "CODE_04B"
    / RUN_ID
)

ENDPOINT_DIR = PAIRED_DIR / "ENDPOINT_DATASETS"

COMPARISON_DIR = PAIRED_DIR / "SOURCE_COMPARISONS"

VALIDATION_DIR = PAIRED_DIR / "VALIDATION_CANDIDATES"

FIGURE_DIR = REPORT_DIR / "DIAGNOSTIC_FIGURES"

LOCAL_DIR = Path("/content/MS2TOX_CODE04B") / RUN_ID

for directory in [
    REPORT_DIR,
    TOXICITY_DIR,
    PAIRED_DIR,
    ENDPOINT_DIR,
    COMPARISON_DIR,
    VALIDATION_DIR,
    FIGURE_DIR,
    LOCAL_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)

LOG_FILE = REPORT_DIR / "CODE_04B_EXECUTION_LOG.txt"

TARGET_TOLERANCE = 1e-6

UNIT_CHECK_TOLERANCE = 0.05

MIN_GROUPS = 100
PREFERRED_GROUPS = 300

DOWNLOAD_REPORTS = False

ENDPOINTS = [
    "fish_static_LC50",
    "fish_flow_LC50",
    "waterflea_LC50",
    "waterflea_EC50",
    "algae_EC50"
]

PRIMARY_ROLES = {
    "fish_static_LC50":
        "FINAL_MODEL_TRAINING_REFERENCE",

    "fish_flow_LC50":
        "FINAL_MODEL_TRAINING_REFERENCE",

    "waterflea_LC50":
        "ORIGINAL_TRAIN_TEST_REFERENCE",

    "waterflea_EC50":
        "ORIGINAL_TRAIN_TEST_REFERENCE",

    "algae_EC50":
        "ORIGINAL_TRAIN_TEST_REFERENCE"
}

EXPECTED_PRIMARY_FILES = {
    "fish_static_LC50":
        "fish_static_results_applicationmodel.csv",

    "fish_flow_LC50":
        "fish_flow_results_applicationmodel.csv",

    "waterflea_LC50":
        "xgbDART_LC50_waterflea_testtrain_results.csv",

    "waterflea_EC50":
        "xgbDART_EC50_waterflea_testtrain_results.csv",

    "algae_EC50":
        "xgbDART_EC50_algae_testtrain_results.csv"
}

# =============================================================================
# 2. UTILITIES
# =============================================================================

def log(message=""):

    message = str(message)

    print(message, flush=True)

    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(message + "\n")


def section(title):

    log("\n" + "=" * 85)
    log(title)
    log("=" * 85)


def save_csv(data, name, directory=REPORT_DIR):

    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)

    path = directory / name

    data.to_csv(path, index=False)

    return path


def save_json(data, name, directory=REPORT_DIR):

    path = directory / name

    with open(path, "w", encoding="utf-8") as f:
        json.dump(
            data,
            f,
            indent=2,
            default=str
        )

    return path


def require_file(path):

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    log(
        f"VERIFIED: {path.name} "
        f"({path.stat().st_size / 1e6:.3f} MB)"
    )

    return path


def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):
            h.update(block)

    return h.hexdigest()


def normalize_column(value):

    return re.sub(
        r"[^a-z0-9]",
        "",
        str(value).lower()
    )


def find_column(columns, aliases):

    lookup = {
        normalize_column(c): c
        for c in columns
    }

    for alias in aliases:

        key = normalize_column(alias)

        if key in lookup:
            return lookup[key]

    return None


def normalize_sid(value):

    text = str(value).strip().upper()

    if re.fullmatch(r"DTXSID\d+", text):
        return text

    return None


def normalize_key(value):

    text = str(value).strip().upper()

    if re.fullmatch(
        r"[A-Z]{14}-[A-Z]{10}-[A-Z]",
        text
    ):
        return text

    return None


def read_table(path):

    with open(
        path,
        encoding="utf-8-sig",
        errors="replace"
    ) as f:

        first_line = f.readline()

    separators = [";", "\t", ","]

    separator = max(
        separators,
        key=lambda x: first_line.count(x)
    )

    return pd.read_csv(
        path,
        sep=separator,
        encoding="utf-8-sig",
        encoding_errors="replace",
        low_memory=False
    )


def numeric_series(series):

    result = pd.to_numeric(
        series,
        errors="coerce"
    )

    return result.where(
        np.isfinite(result)
    )


section("CODE 4B: SOURCE-SPECIFIC REGRESSION CONSOLIDATION")

log(f"Run ID: {RUN_ID}")
log(f"Development directory: {ROOT}")

# =============================================================================
# 3. LOAD PREVIOUS VERIFIED OUTPUTS
# =============================================================================

section("LOCATING CODE 4 AND CODE 3A2 OUTPUTS")

CONFIG04 = require_file(
    INVENTORY / "LATEST_CODE_04_CONFIGURATION.json"
)

CONFIG03A2 = require_file(
    INVENTORY / "LATEST_CODE_03A2_CONFIGURATION.json"
)

with open(CONFIG04, encoding="utf-8") as f:
    config04 = json.load(f)

with open(CONFIG03A2, encoding="utf-8") as f:
    config03a2 = json.load(f)

MAPPED_TARGET_FILE = require_file(
    Path(config04["toxicity_directory"])
    / "IDENTITY_MAPPED_EXPERIMENTAL_TARGET_RECORDS.csv"
)

OLD_PAIRED_FILE = require_file(
    config04["paired_regression_targets"]
)

OLD_AVAILABILITY_FILE = require_file(
    config04["endpoint_availability"]
)

CHEMICAL_POOL_FILE = require_file(
    config03a2["MS2Tox_chemical_pool"]
)

SHARED_METADATA_FILE = require_file(
    config03a2["shared_metadata_csv"]
)

SHARED_PEAK_FILE = require_file(
    config03a2["shared_peak_npz"]
)

MASTER_TOXICITY_FILE = require_file(
    REPO
    / "ModelsData"
    / "FinalModelData"
    / "final_model_toxdata.txt"
)

ORIGINAL_CANDIDATE_FILE = require_file(
    config03a2["MS2Tox_original_toxicity_table"]
)

# =============================================================================
# 4. LOAD VERIFIED CHEMICAL IDENTITIES
# =============================================================================

section("RECOVERING VERIFIED CHEMICAL IDENTITIES")

pool = pd.read_csv(
    CHEMICAL_POOL_FILE,
    low_memory=False
)

sid_col = find_column(
    pool.columns,
    ["dtxsid"]
)

key_col = find_column(
    pool.columns,
    ["inchikey", "full_inchikey"]
)

if sid_col is None or key_col is None:

    raise RuntimeError(
        "Unexpected chemical pool schema."
    )

identity = pd.DataFrame({
    "dtxsid": pool[sid_col].map(normalize_sid),
    "inchikey": pool[key_col].map(normalize_key)
})

identity = (
    identity.dropna()
    .drop_duplicates()
    .reset_index(drop=True)
)

conflicting_ids = (
    identity.groupby("dtxsid")["inchikey"]
    .nunique()
)

conflicting_ids = set(
    conflicting_ids[
        conflicting_ids > 1
    ].index
)

identity_conflicts = identity[
    identity["dtxsid"].isin(conflicting_ids)
]

identity = identity[
    ~identity["dtxsid"].isin(conflicting_ids)
].copy()

identity["chemical_group"] = (
    identity["inchikey"]
    .str.split("-")
    .str[0]
)

assert identity["dtxsid"].nunique() == 1404

assert identity["inchikey"].nunique() == 1340

assert len(conflicting_ids) == 0

save_csv(
    identity,
    "01_VERIFIED_CHEMICAL_IDENTITIES.csv"
)

save_csv(
    identity_conflicts,
    "02_CHEMICAL_IDENTITY_CONFLICTS.csv"
)

log(f"Mapped DTXSIDs: {len(identity):,}")

log(
    f"Unique exact structures: "
    f"{identity['inchikey'].nunique():,}"
)

# =============================================================================
# 5. VERIFY SHARED SPECTRAL DATABASE
# =============================================================================

section("VERIFYING EXISTING EXPERIMENTAL SPECTRA")

spectra = pd.read_csv(
    SHARED_METADATA_FILE,
    low_memory=False
)

spec_id = find_column(
    spectra.columns,
    ["accession", "spectrum_id"]
)

spec_key = find_column(
    spectra.columns,
    ["inchikey", "full_inchikey"]
)

if spec_id is None or spec_key is None:

    raise RuntimeError(
        "Unexpected spectral metadata schema."
    )

spectra["spectrum_id"] = (
    spectra[spec_id].astype(str).str.strip()
)

spectra["inchikey"] = (
    spectra[spec_key].map(normalize_key)
)

assert spectra["inchikey"].notna().all()

assert not spectra["spectrum_id"].duplicated().any()

spectra["chemical_group"] = (
    spectra["inchikey"].str.split("-").str[0]
)

with np.load(
    SHARED_PEAK_FILE,
    allow_pickle=False
) as npz:

    required_arrays = {
        "mz",
        "intensity",
        "offsets",
        "spectrum_ids"
    }

    assert required_arrays.issubset(npz.files)

    mz = npz["mz"]
    intensity = npz["intensity"]
    offsets = npz["offsets"]

    spectrum_ids = npz["spectrum_ids"].astype(str)

    assert len(mz) == len(intensity)

    assert len(offsets) == len(spectrum_ids) + 1

    assert offsets[0] == 0

    assert offsets[-1] == len(mz)

    assert np.all(np.diff(offsets) >= 0)

    assert len(set(spectrum_ids)) == len(spectrum_ids)

    assert set(spectrum_ids) == set(
        spectra["spectrum_id"]
    )

    index_map = {
        sid: index
        for index, sid in enumerate(spectrum_ids)
    }

    log(f"Shared spectra: {len(spectrum_ids):,}")
    log(f"Shared fragment peaks: {len(mz):,}")

spectra["peak_array_index"] = (
    spectra["spectrum_id"]
    .map(index_map)
    .astype(int)
)

target_spectra = spectra[
    spectra["inchikey"].isin(
        identity["inchikey"]
    )
].copy()

assert len(target_spectra) == 7565

assert (
    target_spectra["chemical_group"].nunique()
    == 514
)

spectral_links = target_spectra[[
    "spectrum_id",
    "peak_array_index",
    "inchikey",
    "chemical_group"
]].drop_duplicates()

SPECTRAL_KEYS = set(
    spectral_links["inchikey"]
)

SPECTRUM_COUNTS = (
    spectral_links.groupby("inchikey")["spectrum_id"]
    .nunique()
    .to_dict()
)

save_csv(
    target_spectra,
    "MS2TOX_EXPERIMENTAL_MS2_METADATA.csv",
    PAIRED_DIR
)

save_csv(
    spectral_links,
    "SPECTRUM_CHEMICAL_LINKAGE.csv",
    PAIRED_DIR
)

log(f"MS2Tox spectra: {len(target_spectra):,}")

log(
    f"Available chemical groups: "
    f"{target_spectra['chemical_group'].nunique():,}"
)

# =============================================================================
# 6. LOAD ORIGINAL EXPERIMENTAL TARGET RECORDS
# =============================================================================

section("LOADING ORIGINAL EXPERIMENTAL TARGETS")

raw = pd.read_csv(
    MAPPED_TARGET_FILE,
    low_memory=False
)

required_columns = {
    "endpoint",
    "source_role",
    "source_file",
    "source_SHA256",
    "source_row",
    "dtxsid",
    "inchikey",
    "target_column",
    "target_original"
}

if not required_columns.issubset(raw.columns):

    raise RuntimeError(
        "Missing required original target columns: "
        + str(required_columns - set(raw.columns))
    )

raw["inchikey"] = raw["inchikey"].map(normalize_key)

raw["dtxsid"] = raw["dtxsid"].map(normalize_sid)

raw["target_original"] = numeric_series(
    raw["target_original"]
)

raw = raw.dropna(
    subset=[
        "inchikey",
        "target_original"
    ]
).copy()

raw = raw[
    raw["endpoint"].isin(ENDPOINTS)
].copy()

# Only the exact original experimental target is allowed.

raw = raw[
    raw["target_column"]
    .map(normalize_column)
    .eq("avertoxvalcm")
].copy()

raw["chemical_group"] = (
    raw["inchikey"].str.split("-").str[0]
)

raw["source_basename"] = (
    raw["source_file"]
    .map(lambda x: Path(str(x)).name)
)

raw["has_experimental_spectrum"] = (
    raw["inchikey"].isin(SPECTRAL_KEYS)
)

assert len(raw) == 6381

log(f"Mapped original target records: {len(raw):,}")

log(
    raw.groupby([
        "endpoint",
        "source_role"
    ]).size().to_string()
)

# =============================================================================
# 7. VERIFY PRIMARY ORIGINAL SOURCE FILES
# =============================================================================

section("VERIFYING ORIGINAL PRIMARY TARGET FILES")

primary_source_inventory = []

for endpoint in ENDPOINTS:

    filename = EXPECTED_PRIMARY_FILES[endpoint]

    matches = list(
        REPO.rglob(filename)
    )

    if len(matches) != 1:

        raise RuntimeError(
            f"Expected one original file for {endpoint}; "
            f"found {len(matches)}."
        )

    original_path = matches[0]

    original_hash = sha256(original_path)

    reference = raw[
        (raw["endpoint"] == endpoint)
        & (
            raw["source_role"]
            == PRIMARY_ROLES[endpoint]
        )
        & (
            raw["source_basename"]
            == filename
        )
    ]

    if reference.empty:

        raise RuntimeError(
            f"No mapped original records for {filename}"
        )

    if set(reference["source_SHA256"]) != {
        original_hash
    }:

        raise RuntimeError(
            f"Original file hash mismatch: {filename}"
        )

    primary_source_inventory.append({
        "endpoint": endpoint,
        "source_file": str(original_path),
        "source_role": PRIMARY_ROLES[endpoint],
        "source_SHA256": original_hash,
        "mapped_target_records": len(reference),
        "mapped_unique_structures": (
            reference["inchikey"].nunique()
        )
    })

    log(
        f"{endpoint}: {filename} | "
        f"{len(reference):,} mapped records"
    )

save_csv(
    primary_source_inventory,
    "03_VERIFIED_PRIMARY_SOURCE_FILES.csv"
)

# =============================================================================
# 8. CONSOLIDATE EACH ORIGINAL SOURCE INDEPENDENTLY
# =============================================================================

section("SOURCE-SPECIFIC TARGET CONSOLIDATION")

selected_records = []
conflict_records = []
duplicate_records = []
source_statistics = []

grouping = [
    "endpoint",
    "source_role",
    "source_SHA256"
]

for source_key, source_data in raw.groupby(grouping):

    endpoint, source_role, source_hash = source_key

    retained = 0
    conflicts = 0

    for inchikey, group in source_data.groupby("inchikey"):

        values = group["target_original"].to_numpy(
            dtype=float
        )

        target_min = float(np.min(values))

        target_max = float(np.max(values))

        target_range = target_max - target_min

        audit = {
            "endpoint": endpoint,
            "source_role": source_role,
            "source_SHA256": source_hash,
            "source_file": group["source_file"].iloc[0],
            "source_basename": (
                group["source_basename"].iloc[0]
            ),
            "inchikey": inchikey,
            "chemical_group": inchikey.split("-")[0],
            "n_original_records": len(group),
            "target_minimum": target_min,
            "target_maximum": target_max,
            "target_range": target_range,
            "DTXSIDs": ";".join(
                sorted(
                    set(group["dtxsid"].dropna())
                )
            ),
            "has_experimental_spectrum": (
                inchikey in SPECTRAL_KEYS
            )
        }

        # Exclude only conflicting targets WITHIN
        # the same original source file.

        if target_range > TARGET_TOLERANCE:

            conflict_records.append({
                **audit,
                "status":
                    "WITHIN_SOURCE_TARGET_CONFLICT"
            })

            conflicts += 1

            continue

        # Preserve one actual original target.
        # Do not calculate a new mean or median.

        best = group.sort_values(
            "source_row"
        ).iloc[0]

        selected_records.append({
            **audit,
            "target": float(best["target_original"]),
            "target_column": best["target_column"],
            "selected_source_row": int(
                best["source_row"]
            ),
            "original_split": best.get(
                "original_split", ""
            ),
            "target_averaged_by_code": False,
            "target_transformed_by_code": False,
            "training_ready": False,
            "status": "CONSISTENT_WITHIN_SOURCE"
        })

        retained += 1

        if len(group) > 1:

            duplicate_records.append(audit)

    source_statistics.append({
        "endpoint": endpoint,
        "source_role": source_role,
        "source_file": source_data["source_file"].iloc[0],
        "source_SHA256": source_hash,
        "original_records": len(source_data),
        "original_unique_structures": (
            source_data["inchikey"].nunique()
        ),
        "consistent_structures": retained,
        "within_source_conflicting_structures": conflicts
    })

    log(
        f"{endpoint} | {source_role} | "
        f"Retained: {retained:,} | "
        f"Conflicts: {conflicts:,}"
    )

source_consolidated = pd.DataFrame(
    selected_records
)

conflict_columns = [
    "endpoint",
    "source_role",
    "source_SHA256",
    "source_file",
    "source_basename",
    "inchikey",
    "chemical_group",
    "n_original_records",
    "target_minimum",
    "target_maximum",
    "target_range",
    "DTXSIDs",
    "has_experimental_spectrum",
    "status"
]

within_conflicts = pd.DataFrame(
    conflict_records,
    columns=conflict_columns
)

source_stats = pd.DataFrame(
    source_statistics
)

save_csv(
    source_consolidated,
    "ALL_SOURCE_SPECIFIC_CONSOLIDATED_TARGETS.csv",
    TOXICITY_DIR
)

save_csv(
    source_stats,
    "04_SOURCE_SPECIFIC_CONSOLIDATION_SUMMARY.csv"
)

save_csv(
    within_conflicts,
    "05_WITHIN_SOURCE_TARGET_CONFLICTS.csv"
)

save_csv(
    duplicate_records,
    "06_WITHIN_SOURCE_DUPLICATE_AUDIT.csv"
)

conflict_keys = [
    "endpoint",
    "source_role",
    "source_SHA256",
    "inchikey"
]

full_conflict_records = raw.merge(
    within_conflicts[conflict_keys],
    on=conflict_keys,
    how="inner"
)

save_csv(
    full_conflict_records,
    "07_FULL_WITHIN_SOURCE_CONFLICT_RECORDS.csv"
)

# =============================================================================
# 9. COMPARE ORIGINAL FISH TARGET SOURCES
# =============================================================================

section("COMPARING FISH APPLICATION AND TRAIN-TEST TARGETS")

comparison_frames = []
comparison_summary = []

for endpoint in [
    "fish_static_LC50",
    "fish_flow_LC50"
]:

    application = source_consolidated[
        (source_consolidated["endpoint"] == endpoint)
        & (
            source_consolidated["source_role"]
            == "FINAL_MODEL_TRAINING_REFERENCE"
        )
    ].copy()

    train_test = source_consolidated[
        (source_consolidated["endpoint"] == endpoint)
        & (
            source_consolidated["source_role"]
            == "ORIGINAL_TRAIN_TEST_REFERENCE"
        )
    ].copy()

    assert not application["inchikey"].duplicated().any()

    assert not train_test["inchikey"].duplicated().any()

    comparison = application[[
        "inchikey",
        "chemical_group",
        "target"
    ]].rename(
        columns={"target": "application_target"}
    ).merge(
        train_test[[
            "inchikey",
            "target"
        ]].rename(
            columns={"target": "train_test_target"}
        ),
        on="inchikey",
        how="inner",
        validate="one_to_one"
    )

    comparison["endpoint"] = endpoint

    comparison["target_difference"] = (
        comparison["application_target"]
        - comparison["train_test_target"]
    )

    comparison["absolute_difference"] = (
        comparison["target_difference"].abs()
    )

    comparison["exact_agreement"] = (
        comparison["absolute_difference"]
        <= TARGET_TOLERANCE
    )

    comparison["has_experimental_spectrum"] = (
        comparison["inchikey"].isin(SPECTRAL_KEYS)
    )

    comparison_frames.append(comparison)

    app_keys = set(application["inchikey"])

    train_keys = set(train_test["inchikey"])

    correlation = (
        comparison["application_target"].corr(
            comparison["train_test_target"]
        )
        if len(comparison) > 1
        else np.nan
    )

    comparison_summary.append({
        "endpoint": endpoint,
        "application_unique_structures": len(app_keys),
        "train_test_unique_structures": len(train_keys),
        "shared_structures": len(comparison),
        "application_only_structures": len(
            app_keys - train_keys
        ),
        "train_test_only_structures": len(
            train_keys - app_keys
        ),
        "shared_exact_target_agreement": int(
            comparison["exact_agreement"].sum()
        ),
        "shared_different_targets": int(
            (~comparison["exact_agreement"]).sum()
        ),
        "median_absolute_target_difference": (
            comparison["absolute_difference"].median()
        ),
        "mean_absolute_target_difference": (
            comparison["absolute_difference"].mean()
        ),
        "maximum_absolute_target_difference": (
            comparison["absolute_difference"].max()
        ),
        "Pearson_correlation": correlation,
        "spectrally_supported_shared_structures": int(
            comparison["has_experimental_spectrum"].sum()
        )
    })

    save_csv(
        comparison,
        f"{endpoint}_SOURCE_COMPARISON.csv",
        COMPARISON_DIR
    )

    # Preserve the alternative train-test dataset.

    alternative = train_test[
        train_test["inchikey"].isin(SPECTRAL_KEYS)
    ].copy()

    alternative["n_spectra"] = (
        alternative["inchikey"]
        .map(SPECTRUM_COUNTS)
        .astype(int)
    )

    save_csv(
        alternative,
        f"{endpoint}_ALTERNATIVE_TRAIN_TEST.csv",
        COMPARISON_DIR
    )

    log(
        f"{endpoint}: "
        f"{len(comparison):,} shared structures; "
        f"{int((~comparison['exact_agreement']).sum()):,} "
        f"different targets."
    )

    if len(comparison):

        fig, ax = plt.subplots(
            figsize=(5.5, 5.5)
        )

        ax.scatter(
            comparison["train_test_target"],
            comparison["application_target"],
            s=20,
            alpha=0.5
        )

        lower = min(
            comparison["train_test_target"].min(),
            comparison["application_target"].min()
        )

        upper = max(
            comparison["train_test_target"].max(),
            comparison["application_target"].max()
        )

        ax.plot(
            [lower, upper],
            [lower, upper],
            linestyle="--",
            color="black",
            linewidth=1
        )

        ax.set_xlabel(
            "Original train/test target"
        )

        ax.set_ylabel(
            "Final application-model target"
        )

        ax.set_title(
            endpoint.replace("_", " ")
        )

        fig.tight_layout()

        fig.savefig(
            FIGURE_DIR
            / f"{endpoint}_SOURCE_AGREEMENT.png",
            dpi=200
        )

        plt.close(fig)

all_comparisons = pd.concat(
    comparison_frames,
    ignore_index=True
)

save_csv(
    all_comparisons,
    "08_CROSS_SOURCE_TARGET_DIFFERENCES.csv"
)

save_csv(
    comparison_summary,
    "09_CROSS_SOURCE_COMPARISON_SUMMARY.csv"
)

log(
    pd.DataFrame(comparison_summary)
    .to_string(index=False)
)

# =============================================================================
# 10. SELECT PRIMARY REGRESSION TARGETS
# =============================================================================

section("SELECTING SOURCE-SPECIFIC PRIMARY TARGETS")

primary_frames = []

for endpoint in ENDPOINTS:

    selected = source_consolidated[
        (source_consolidated["endpoint"] == endpoint)
        & (
            source_consolidated["source_role"]
            == PRIMARY_ROLES[endpoint]
        )
        & (
            source_consolidated["source_basename"]
            == EXPECTED_PRIMARY_FILES[endpoint]
        )
    ].copy()

    if selected.empty:

        raise RuntimeError(
            f"No consistent primary targets for {endpoint}"
        )

    assert not selected["inchikey"].duplicated().any()

    selected["selection_policy"] = (
        "PRESERVE_ORIGINAL_SOURCE_SPECIFIC_TARGET"
    )

    primary_frames.append(selected)

primary = pd.concat(
    primary_frames,
    ignore_index=True
)

assert not primary.duplicated(
    ["endpoint", "inchikey"]
).any()

save_csv(
    primary,
    "PRIMARY_SOURCE_SPECIFIC_REGRESSION_TARGETS.csv",
    TOXICITY_DIR
)

log(f"Primary endpoint-structure targets: {len(primary):,}")

# =============================================================================
# 11. INSPECT ORIGINAL MASTER TOXICITY TABLE
# =============================================================================

section("INVESTIGATING ORIGINAL MASTER TOXICITY TABLE")

master = read_table(
    MASTER_TOXICITY_FILE
)

log(f"Master toxicity dimensions: {master.shape}")

log(f"Master toxicity columns: {master.columns.tolist()}")

master_schema = []

for column in master.columns:

    nonmissing = master[column].dropna()

    numeric_values = pd.to_numeric(
        nonmissing,
        errors="coerce"
    ).dropna()

    master_schema.append({
        "column": column,
        "dtype": str(master[column].dtype),
        "nonmissing": len(nonmissing),
        "unique_values": nonmissing.nunique(),
        "numeric_values": len(numeric_values),
        "numeric_minimum": (
            numeric_values.min()
            if len(numeric_values)
            else np.nan
        ),
        "numeric_maximum": (
            numeric_values.max()
            if len(numeric_values)
            else np.nan
        ),
        "example_values": json.dumps(
            nonmissing.astype(str)
            .drop_duplicates()
            .head(10)
            .tolist()
        )
    })

save_csv(
    master_schema,
    "10_MASTER_TOXICITY_TABLE_SCHEMA.csv"
)

save_csv(
    master.head(100),
    "11_MASTER_TOXICITY_TABLE_PREVIEW.csv"
)

master_sid = find_column(
    master.columns,
    ["dtxsid", "DTXSID"]
)

master_cm = find_column(
    master.columns,
    ["aver_toxval_cm"]
)

master_mg = find_column(
    master.columns,
    [
        "aver_toxvalmgL",
        "aver_toxval_mgL"
    ]
)

master_mass = find_column(
    master.columns,
    [
        "molecular_weight",
        "molecularWeight",
        "molweight",
        "exactMass"
    ]
)

master_endpoint_columns = [
    column for column in master.columns
    if any(
        token in normalize_column(column)
        for token in [
            "endpoint",
            "species",
            "duration",
            "exposure",
            "toxvaltype",
            "studytype",
            "unit"
        ]
    )
]

log(f"Master DTXSID column: {master_sid}")
log(f"Master molar target column: {master_cm}")
log(f"Master mass target column: {master_mg}")
log(f"Master molecular mass column: {master_mass}")

log(
    f"Potential endpoint metadata columns: "
    f"{master_endpoint_columns}"
)

save_csv(
    master,
    "ORIGINAL_MASTER_TOXICITY_TABLE.csv",
    TOXICITY_DIR
)

metadata_profiles = []

for column in master_endpoint_columns:

    counts = (
        master[column]
        .astype(str)
        .value_counts(dropna=False)
    )

    for value, count in counts.head(100).items():

        metadata_profiles.append({
            "column": column,
            "value": value,
            "count": int(count)
        })

save_csv(
    metadata_profiles,
    "12_MASTER_ENDPOINT_METADATA_PROFILES.csv"
)

# =============================================================================
# 12. RECOVER MOLECULAR MASS REFERENCES
# =============================================================================

section("RECOVERING ORIGINAL MOLECULAR MASS REFERENCES")

mass_records = []

for endpoint in ENDPOINTS:

    filename = EXPECTED_PRIMARY_FILES[endpoint]

    path = next(REPO.rglob(filename))

    table = read_table(path)

    sid = find_column(
        table.columns,
        ["dtxsid"]
    )

    mass = find_column(
        table.columns,
        [
            "exactMass",
            "molecular_weight",
            "molecularWeight"
        ]
    )

    smiles = find_column(
        table.columns,
        [
            "SMILES_Desalted",
            "SMILES"
        ]
    )

    if sid is None or mass is None:
        continue

    for _, row in table.iterrows():

        identifier = normalize_sid(row[sid])

        value = pd.to_numeric(
            row[mass],
            errors="coerce"
        )

        if (
            identifier is None
            or pd.isna(value)
            or not np.isfinite(value)
            or value <= 0
        ):
            continue

        mass_records.append({
            "dtxsid": identifier,
            "molecular_mass": float(value),
            "mass_column": mass,
            "source_file": filename,
            "SMILES": (
                str(row[smiles])
                if smiles is not None
                else ""
            )
        })

mass_table = pd.DataFrame(
    mass_records,
    columns=[
        "dtxsid",
        "molecular_mass",
        "mass_column",
        "source_file",
        "SMILES"
    ]
)

save_csv(
    mass_table,
    "13_ORIGINAL_MOLECULAR_MASS_REFERENCES.csv"
)

mass_consensus_records = []

if len(mass_table):

    for sid, group in mass_table.groupby("dtxsid"):

        values = group["molecular_mass"].to_numpy(
            dtype=float
        )

        mass_range = np.max(values) - np.min(values)

        # Small numerical differences are allowed,
        # but materially different molecular masses
        # are not automatically reconciled.

        if mass_range > 0.01:
            continue

        mass_consensus_records.append({
            "dtxsid": sid,
            "reference_molecular_mass": float(values[0]),
            "mass_reference_records": len(group),
            "mass_range": float(mass_range)
        })

mass_consensus = pd.DataFrame(
    mass_consensus_records,
    columns=[
        "dtxsid",
        "reference_molecular_mass",
        "mass_reference_records",
        "mass_range"
    ]
)

save_csv(
    mass_consensus,
    "14_CONSISTENT_MOLECULAR_MASS_REFERENCES.csv"
)

log(
    f"Consistent molecular mass references: "
    f"{len(mass_consensus):,}"
)

# =============================================================================
# 13. NUMERICAL TARGET UNIT VERIFICATION
# =============================================================================

section("TESTING ORIGINAL TOXICITY TARGET UNITS")

unit_pairs = pd.DataFrame()

unit_results = []

if (
    master_sid is not None
    and master_cm is not None
    and master_mg is not None
):

    unit_pairs = pd.DataFrame({
        "dtxsid": master[master_sid].map(normalize_sid),
        "original_cm_target": numeric_series(
            master[master_cm]
        ),
        "original_mg_target": numeric_series(
            master[master_mg]
        )
    })

    if master_mass is not None:

        unit_pairs["master_molecular_mass"] = (
            numeric_series(master[master_mass])
        )

    else:

        unit_pairs["master_molecular_mass"] = np.nan

    unit_pairs = unit_pairs.merge(
        mass_consensus,
        on="dtxsid",
        how="left",
        validate="many_to_one"
    )

    unit_pairs["molecular_mass"] = (
        unit_pairs["master_molecular_mass"]
        .fillna(
            unit_pairs["reference_molecular_mass"]
        )
    )

    unit_pairs = unit_pairs.dropna(
        subset=[
            "dtxsid",
            "original_cm_target",
            "original_mg_target",
            "molecular_mass"
        ]
    )

    unit_pairs = unit_pairs[
        unit_pairs["molecular_mass"] > 0
    ].copy()

    unit_pairs = unit_pairs.drop_duplicates(
        subset=[
            "dtxsid",
            "original_cm_target",
            "original_mg_target",
            "molecular_mass"
        ]
    )

if len(unit_pairs):

    x = unit_pairs[
        "original_cm_target"
    ].to_numpy(dtype=float)

    y = unit_pairs[
        "original_mg_target"
    ].to_numpy(dtype=float)

    mw = unit_pairs[
        "molecular_mass"
    ].to_numpy(dtype=float)

    log_mw = np.log10(mw)

    hypotheses = {
        "LOG10_MM_TO_LOG10_MG_L":
            x + log_mw,

        "LOG10_M_TO_LOG10_MG_L":
            x + log_mw + 3,

        "NEG_LOG10_MM_TO_LOG10_MG_L":
            -x + log_mw,

        "NEG_LOG10_M_TO_LOG10_MG_L":
            -x + log_mw + 3,

        "IDENTICAL_LOG_MG_L":
            x
    }

    # Also test interpretations in which the
    # mass-based target is on its original scale.

    positive_y = y > 0

    for hypothesis, prediction in hypotheses.items():

        error = prediction - y

        unit_pairs[f"error_{hypothesis}"] = error

        unit_results.append({
            "hypothesis": hypothesis,
            "n_records": len(error),
            "unique_DTXSIDs": (
                unit_pairs["dtxsid"].nunique()
            ),
            "median_absolute_error": float(
                np.median(np.abs(error))
            ),
            "RMSE": float(
                np.sqrt(np.mean(error**2))
            ),
            "fraction_within_0_05": float(
                np.mean(
                    np.abs(error)
                    <= UNIT_CHECK_TOLERANCE
                )
            )
        })

        if positive_y.any():

            linear_error = (
                prediction[positive_y]
                - np.log10(y[positive_y])
            )

            unit_results.append({
                "hypothesis": (
                    hypothesis
                    + "_MASS_TARGET_ORIGINAL_SCALE"
                ),
                "n_records": len(linear_error),
                "unique_DTXSIDs": (
                    unit_pairs.loc[
                        positive_y,
                        "dtxsid"
                    ].nunique()
                ),
                "median_absolute_error": float(
                    np.median(np.abs(linear_error))
                ),
                "RMSE": float(
                    np.sqrt(
                        np.mean(linear_error**2)
                    )
                ),
                "fraction_within_0_05": float(
                    np.mean(
                        np.abs(linear_error)
                        <= UNIT_CHECK_TOLERANCE
                    )
                )
            })

unit_report = pd.DataFrame(
    unit_results,
    columns=[
        "hypothesis",
        "n_records",
        "unique_DTXSIDs",
        "median_absolute_error",
        "RMSE",
        "fraction_within_0_05"
    ]
)

save_csv(
    unit_pairs,
    "15_MASTER_TOXICITY_UNIT_CHECK_RECORDS.csv"
)

save_csv(
    unit_report,
    "16_MASTER_TOXICITY_UNIT_HYPOTHESIS_TESTS.csv"
)

unit_supported = False
best_unit_hypothesis = None

if len(unit_report):

    unit_report = unit_report.sort_values(
        [
            "fraction_within_0_05",
            "median_absolute_error"
        ],
        ascending=[False, True]
    )

    log(unit_report.to_string(index=False))

    best = unit_report.iloc[0]

    best_unit_hypothesis = best["hypothesis"]

    unit_supported = bool(
        best_unit_hypothesis
        in {
            "LOG10_MM_TO_LOG10_MG_L",
            "LOG10_MM_TO_LOG10_MG_L"
            "_MASS_TARGET_ORIGINAL_SCALE"
        }
        and best["unique_DTXSIDs"] >= 20
        and best["fraction_within_0_05"] >= 0.95
    )

else:

    log(
        "The master table did not provide sufficient "
        "paired target and molecular mass information."
    )

log(f"Best unit hypothesis: {best_unit_hypothesis}")

log(
    f"Numerical support for log10(mM): "
    f"{unit_supported}"
)

# Numerical agreement alone does not establish
# the complete experimental endpoint definition.

# =============================================================================
# 14. COMPARE MASTER TABLE WITH PRIMARY TARGETS
# =============================================================================

section("COMPARING MASTER AND PRIMARY EXPERIMENTAL TARGETS")

master_comparison = pd.DataFrame()

master_match_summary = []

if master_sid is not None and master_cm is not None:

    master_targets = pd.DataFrame({
        "dtxsid": master[master_sid].map(normalize_sid),
        "master_target": numeric_series(
            master[master_cm]
        )
    }).dropna()

    master_targets = master_targets.drop_duplicates()

    primary_sid = primary[[
        "endpoint",
        "inchikey",
        "DTXSIDs",
        "target"
    ]].copy()

    primary_sid["dtxsid"] = (
        primary_sid["DTXSIDs"].str.split(";")
    )

    primary_sid = primary_sid.explode("dtxsid")

    primary_sid["dtxsid"] = (
        primary_sid["dtxsid"].map(normalize_sid)
    )

    primary_sid = primary_sid.dropna(
        subset=["dtxsid"]
    )

    master_comparison = primary_sid.merge(
        master_targets,
        on="dtxsid",
        how="inner"
    )

    master_comparison["target_difference"] = (
        master_comparison["target"]
        - master_comparison["master_target"]
    )

    master_comparison["absolute_difference"] = (
        master_comparison["target_difference"].abs()
    )

    master_comparison["exact_numerical_match"] = (
        master_comparison["absolute_difference"]
        <= TARGET_TOLERANCE
    )

    for endpoint in ENDPOINTS:

        subset = master_comparison[
            master_comparison["endpoint"] == endpoint
        ]

        exact = subset[
            subset["exact_numerical_match"]
        ]

        master_match_summary.append({
            "endpoint": endpoint,
            "primary_structures_with_master_record": (
                subset["inchikey"].nunique()
            ),
            "primary_structures_with_exact_numeric_match": (
                exact["inchikey"].nunique()
            ),
            "candidate_master_comparisons": len(subset),
            "endpoint_specific_master_match_verified": False
        })

save_csv(
    master_comparison,
    "17_MASTER_VS_PRIMARY_TARGET_COMPARISONS.csv"
)

save_csv(
    master_match_summary,
    "18_MASTER_TARGET_MATCH_SUMMARY.csv"
)

# A DTXSID match alone does not establish that two
# toxicity values describe the same experimental endpoint.
#
# Master table targets are not automatically added.

# =============================================================================
# 15. RECOVER ADDITIONAL SOURCE DOCUMENTATION
# =============================================================================

section("RECOVERING ORIGINAL TARGET DOCUMENTATION")

source_evidence = []

pattern = re.compile(
    r"aver_toxval_cm|aver_toxvalmgL|"
    r"log10|log.?mM|mmol|"
    r"geometric.mean|arithmetic.mean|"
    r"toxval_units|"
    r"species_common|"
    r"exposure.duration|"
    r"96.hour|48.hour|"
    r"LC50|EC50",
    re.IGNORECASE
)

for path in REPO.rglob("*"):

    if not path.is_file():
        continue

    if ".git" in path.parts:
        continue

    if path.suffix.lower() not in {
        ".r", ".rmd", ".md", ".rd",
        ".py", ".qmd", ".txt"
    }:
        continue

    if path.stat().st_size > 5 * 1024**2:
        continue

    # Include source scripts within ModelsData,
    # which were omitted by the earlier source scan.

    if (
        path.suffix.lower() == ".txt"
        and path.name != "README.txt"
    ):
        continue

    try:

        lines = path.read_text(
            encoding="utf-8",
            errors="replace"
        ).splitlines()

    except OSError:
        continue

    for index, line in enumerate(lines):

        if not pattern.search(line):
            continue

        lo = max(0, index - 4)

        hi = min(len(lines), index + 5)

        source_evidence.append({
            "source_file": str(
                path.relative_to(REPO)
            ),
            "line_number": index + 1,
            "matching_line": line,
            "context": "\n".join(
                f"{j+1}: {lines[j]}"
                for j in range(lo, hi)
            )
        })

source_evidence = pd.DataFrame(
    source_evidence,
    columns=[
        "source_file",
        "line_number",
        "matching_line",
        "context"
    ]
)

save_csv(
    source_evidence,
    "19_ORIGINAL_TARGET_DOCUMENTATION_EVIDENCE.csv"
)

direct_evidence = source_evidence[
    source_evidence["matching_line"]
    .str.contains(
        "aver_toxval_cm|aver_toxvalmgL",
        case=False,
        regex=True
    )
].copy()

save_csv(
    direct_evidence,
    "20_DIRECT_TARGET_DEFINITION_EVIDENCE.csv"
)

log(
    f"Relevant documentation lines: "
    f"{len(source_evidence):,}"
)

log(
    f"Direct target definition references: "
    f"{len(direct_evidence):,}"
)

# =============================================================================
# 16. PAIR PRIMARY TARGETS WITH EXPERIMENTAL SPECTRA
# =============================================================================

section("PAIRING OPTIMIZED PRIMARY REGRESSION TARGETS")

paired = primary[
    primary["inchikey"].isin(SPECTRAL_KEYS)
].copy()

paired["n_spectra"] = (
    paired["inchikey"]
    .map(SPECTRUM_COUNTS)
    .astype(int)
)

paired["target_unit_candidate"] = (
    "ORIGINAL_SCALE_PENDING_ENDPOINT_VERIFICATION"
)

paired["master_table_log10_mM_support"] = (
    unit_supported
)

paired["final_target_unit_verified"] = False

paired["training_ready"] = False

save_csv(
    paired,
    "PAIRED_PRIMARY_REGRESSION_TARGETS.csv",
    PAIRED_DIR
)

log(
    f"Paired primary endpoint-structure records: "
    f"{len(paired):,}"
)

log(
    f"Paired unique chemical groups: "
    f"{paired['chemical_group'].nunique():,}"
)

# =============================================================================
# 17. CONSOLIDATE ORIGINAL VALIDATION TARGETS
# =============================================================================

section("CONSOLIDATING ORIGINAL VALIDATION CANDIDATES")

validation = source_consolidated[
    source_consolidated["source_role"]
    == "ORIGINAL_EXTERNAL_VALIDATION"
].copy()

validation = validation[
    validation["inchikey"].isin(SPECTRAL_KEYS)
].copy()

# Detect duplicate or conflicting values across
# different validation files for the same endpoint.

validation_clean = []
validation_conflicts = []

for (endpoint, inchikey), group in validation.groupby(
    ["endpoint", "inchikey"]
):

    values = group["target"].to_numpy(dtype=float)

    if np.max(values) - np.min(values) > TARGET_TOLERANCE:

        validation_conflicts.append({
            "endpoint": endpoint,
            "inchikey": inchikey,
            "target_minimum": float(np.min(values)),
            "target_maximum": float(np.max(values)),
            "source_records": len(group)
        })

        continue

    best = group.sort_values(
        [
            "source_SHA256",
            "selected_source_row"
        ]
    ).iloc[0]

    validation_clean.append(best.to_dict())

validation = pd.DataFrame(
    validation_clean,
    columns=source_consolidated.columns
)

save_csv(
    validation_conflicts,
    "21_VALIDATION_CROSS_SOURCE_CONFLICTS.csv"
)

validation["n_spectra"] = (
    validation["inchikey"]
    .map(SPECTRUM_COUNTS)
    .fillna(0)
    .astype(int)
)

primary_groups = {
    endpoint: set(
        group["chemical_group"]
    )
    for endpoint, group in primary.groupby("endpoint")
}

primary_keys = {
    endpoint: set(
        group["inchikey"]
    )
    for endpoint, group in primary.groupby("endpoint")
}

# Compare against the complete selected primary
# source, not merely the spectrally paired subset.

validation["exact_structure_in_primary"] = [
    key in primary_keys.get(endpoint, set())
    for endpoint, key in zip(
        validation["endpoint"],
        validation["inchikey"]
    )
]

validation["connectivity_in_primary"] = [
    group in primary_groups.get(endpoint, set())
    for endpoint, group in zip(
        validation["endpoint"],
        validation["chemical_group"]
    )
]

validation["independent_candidate"] = (
    ~validation["connectivity_in_primary"]
)

validation["external_independence_verified"] = False

validation["training_ready"] = False

validation_only = validation[
    validation["independent_candidate"]
].copy()

save_csv(
    validation,
    "ALL_CONSOLIDATED_VALIDATION_CANDIDATES.csv",
    VALIDATION_DIR
)

save_csv(
    validation_only,
    "CONNECTIVITY_DISJOINT_VALIDATION_CANDIDATES.csv",
    VALIDATION_DIR
)

validation_summary = []

for endpoint in ENDPOINTS:

    subset = validation[
        validation["endpoint"] == endpoint
    ]

    independent = validation_only[
        validation_only["endpoint"] == endpoint
    ]

    validation_summary.append({
        "endpoint": endpoint,
        "validation_unique_structures": (
            subset["inchikey"].nunique()
        ),
        "validation_chemical_groups": (
            subset["chemical_group"].nunique()
        ),
        "validation_groups_overlapping_primary": (
            subset.loc[
                subset["connectivity_in_primary"],
                "chemical_group"
            ].nunique()
        ),
        "connectivity_disjoint_candidate_groups": (
            independent["chemical_group"].nunique()
        ),
        "connectivity_disjoint_candidate_spectra": int(
            independent["n_spectra"].sum()
        ),
        "external_independence_verified": False
    })

    if len(independent):

        save_csv(
            independent,
            f"{endpoint}_VALIDATION_ONLY.csv",
            VALIDATION_DIR
        )

save_csv(
    validation_summary,
    "22_VALIDATION_CANDIDATE_SUMMARY.csv"
)

log(
    pd.DataFrame(validation_summary)
    .to_string(index=False)
)

# =============================================================================
# 18. ASSESS POTENTIAL EXPANDED DATASETS
# =============================================================================

section("ASSESSING POTENTIAL REGRESSION DATASET EXPANSION")

# This is an availability assessment only.
#
# Validation targets are NOT merged into the
# primary regression modeling datasets.
#
# The union is reported to quantify the possible
# benefit of subsequent endpoint verification.

expansion_rows = []

for endpoint in ENDPOINTS:

    p = paired[
        paired["endpoint"] == endpoint
    ]

    v = validation_only[
        validation_only["endpoint"] == endpoint
    ]

    p_groups = set(p["chemical_group"])

    v_groups = set(v["chemical_group"])

    assert not (p_groups & v_groups)

    combined_keys = (
        set(p["inchikey"])
        | set(v["inchikey"])
    )

    combined_spectra = spectral_links[
        spectral_links["inchikey"].isin(combined_keys)
    ]

    expansion_rows.append({
        "endpoint": endpoint,
        "primary_chemical_groups": len(p_groups),
        "additional_validation_candidate_groups": (
            len(v_groups)
        ),
        "potential_combined_chemical_groups": (
            len(p_groups | v_groups)
        ),
        "potential_combined_spectra": (
            combined_spectra["spectrum_id"].nunique()
        ),
        "validation_targets_merged": False,
        "endpoint_compatibility_verified": False
    })

expansion = pd.DataFrame(
    expansion_rows
)

save_csv(
    expansion,
    "23_POTENTIAL_DATASET_EXPANSION.csv"
)

log(expansion.to_string(index=False))

# =============================================================================
# 19. COMPARE CODE 4 WITH CODE 4B
# =============================================================================

section("COMPARING CODE 4 AND CODE 4B DATASET SIZES")

old_paired = pd.read_csv(
    OLD_PAIRED_FILE,
    low_memory=False
)

old_availability = pd.read_csv(
    OLD_AVAILABILITY_FILE,
    low_memory=False
)

availability_rows = []
manifest = []

for endpoint in ENDPOINTS:

    original = primary[
        primary["endpoint"] == endpoint
    ]

    subset = paired[
        paired["endpoint"] == endpoint
    ].copy()

    old = old_paired[
        old_paired["endpoint"] == endpoint
    ]

    selected_conflicts = within_conflicts[
        (within_conflicts["endpoint"] == endpoint)
        & (
            within_conflicts["source_role"]
            == PRIMARY_ROLES[endpoint]
        )
        & (
            within_conflicts["source_basename"]
            == EXPECTED_PRIMARY_FILES[endpoint]
        )
    ]

    old_groups = set(old["chemical_group"])

    new_groups = set(subset["chemical_group"])

    n_groups = len(new_groups)

    n_structures = subset["inchikey"].nunique()

    n_spectra = int(subset["n_spectra"].sum())

    values = subset["target"].to_numpy(dtype=float)

    if n_groups >= PREFERRED_GROUPS:

        feasibility = "PREFERRED_SAMPLE_SIZE"

    elif n_groups >= MIN_GROUPS:

        feasibility = "MINIMUM_SAMPLE_SIZE"

    elif n_groups > 0:

        feasibility = "SMALL_DATASET"

    else:

        feasibility = "NO_PAIRED_TARGETS"

    availability_rows.append({
        "endpoint": endpoint,
        "primary_source": EXPECTED_PRIMARY_FILES[endpoint],
        "primary_consistent_structures": (
            original["inchikey"].nunique()
        ),
        "within_primary_source_conflicts": (
            len(selected_conflicts)
        ),
        "code4_chemical_groups": len(old_groups),
        "code4b_chemical_groups": n_groups,
        "newly_recovered_groups": len(
            new_groups - old_groups
        ),
        "previous_groups_not_retained": len(
            old_groups - new_groups
        ),
        "net_group_change": (
            n_groups - len(old_groups)
        ),
        "percentage_group_change": (
            100 * (n_groups - len(old_groups))
            / len(old_groups)
            if old_groups else np.nan
        ),
        "paired_unique_structures": n_structures,
        "paired_experimental_spectra": n_spectra,
        "target_minimum": (
            float(np.min(values))
            if len(values) else np.nan
        ),
        "target_maximum": (
            float(np.max(values))
            if len(values) else np.nan
        ),
        "target_mean": (
            float(np.mean(values))
            if len(values) else np.nan
        ),
        "target_median": (
            float(np.median(values))
            if len(values) else np.nan
        ),
        "target_SD": (
            float(np.std(values, ddof=1))
            if len(values) > 1 else np.nan
        ),
        "minimum_sample_size_met": (
            n_groups >= MIN_GROUPS
        ),
        "preferred_sample_size_met": (
            n_groups >= PREFERRED_GROUPS
        ),
        "sample_size_feasibility": feasibility,
        "training_ready": False
    })

    if subset.empty:
        continue

    endpoint_path = (
        ENDPOINT_DIR
        / f"{endpoint}_REGRESSION.csv"
    )

    subset.sort_values([
        "chemical_group",
        "inchikey"
    ]).to_csv(
        endpoint_path,
        index=False
    )

    endpoint_links = spectral_links[
        spectral_links["inchikey"].isin(
            subset["inchikey"]
        )
    ]

    linkage_path = (
        ENDPOINT_DIR
        / f"{endpoint}_SPECTRAL_LINKAGE.csv"
    )

    endpoint_links.to_csv(
        linkage_path,
        index=False
    )

    manifest.append({
        "endpoint": endpoint,
        "dataset_path": str(endpoint_path),
        "spectral_linkage_path": str(linkage_path),
        "primary_source": EXPECTED_PRIMARY_FILES[endpoint],
        "unique_structures": n_structures,
        "independent_chemical_groups": n_groups,
        "experimental_spectra": n_spectra,
        "target_column": "target",
        "target_unit_verified": False,
        "training_ready": False
    })

availability = pd.DataFrame(
    availability_rows
)

save_csv(
    availability,
    "24_CODE4_VS_CODE4B_ENDPOINT_AVAILABILITY.csv"
)

save_csv(
    manifest,
    "25_OPTIMIZED_REGRESSION_DATASET_MANIFEST.csv"
)

display_columns = [
    "endpoint",
    "code4_chemical_groups",
    "code4b_chemical_groups",
    "net_group_change",
    "paired_experimental_spectra",
    "sample_size_feasibility"
]

log(
    availability[display_columns]
    .to_string(index=False)
)

# =============================================================================
# 20. AUDIT TARGET CHANGES RELATIVE TO CODE 4
# =============================================================================

section("AUDITING TARGET CHANGES RELATIVE TO CODE 4")

target_comparison = old_paired[[
    "endpoint",
    "inchikey",
    "target"
]].rename(
    columns={"target": "code4_target"}
).merge(
    paired[[
        "endpoint",
        "inchikey",
        "target"
    ]].rename(
        columns={"target": "code4b_target"}
    ),
    on=["endpoint", "inchikey"],
    how="outer",
    indicator=True,
    validate="one_to_one"
)

target_comparison["target_difference"] = (
    target_comparison["code4b_target"]
    - target_comparison["code4_target"]
)

target_comparison["target_changed"] = (
    target_comparison["_merge"].eq("both")
    & (
        target_comparison["target_difference"].abs()
        > TARGET_TOLERANCE
    )
)

save_csv(
    target_comparison,
    "26_CODE4_VS_CODE4B_TARGET_CHANGE_AUDIT.csv"
)

log(
    f"Previously retained targets changed: "
    f"{int(target_comparison['target_changed'].sum()):,}"
)

log(
    f"New endpoint-structure records: "
    f"{int(target_comparison['_merge'].eq('right_only').sum()):,}"
)

# =============================================================================
# 21. ASSESS ION MODE AND ADDUCT COVERAGE
# =============================================================================

section("ASSESSING ION MODE AND ADDUCT COVERAGE")

mode_col = find_column(
    target_spectra.columns,
    ["ion_mode", "ionmode", "polarity"]
)

adduct_col = find_column(
    target_spectra.columns,
    ["adduct", "precursor_type"]
)

mode_rows = []
adduct_rows = []

for endpoint in ENDPOINTS:

    subset = paired[
        paired["endpoint"] == endpoint
    ]

    endpoint_spectra = target_spectra[
        target_spectra["inchikey"].isin(
            subset["inchikey"]
        )
    ].copy()

    if mode_col is not None:

        for mode, group in endpoint_spectra.groupby(
            mode_col,
            dropna=False
        ):

            mode_rows.append({
                "endpoint": endpoint,
                "ion_mode": str(mode),
                "experimental_spectra": len(group),
                "independent_chemical_groups": (
                    group["chemical_group"].nunique()
                )
            })

    if adduct_col is not None:

        for adduct, group in endpoint_spectra.groupby(
            adduct_col,
            dropna=False
        ):

            adduct_rows.append({
                "endpoint": endpoint,
                "adduct": str(adduct),
                "experimental_spectra": len(group),
                "independent_chemical_groups": (
                    group["chemical_group"].nunique()
                )
            })

save_csv(
    mode_rows,
    "27_ENDPOINT_ION_MODE_COVERAGE.csv"
)

save_csv(
    adduct_rows,
    "28_ENDPOINT_ADDUCT_COVERAGE.csv"
)

# =============================================================================
# 22. DIAGNOSTIC FIGURES
# =============================================================================

section("CREATING REGRESSION DATASET DIAGNOSTICS")

plot_data = availability.set_index("endpoint")

fig, ax = plt.subplots(
    figsize=(9, 5.5)
)

positions = np.arange(len(plot_data))

height = 0.35

ax.barh(
    positions - height / 2,
    plot_data["code4_chemical_groups"],
    height=height,
    label="Code 4"
)

ax.barh(
    positions + height / 2,
    plot_data["code4b_chemical_groups"],
    height=height,
    label="Code 4B"
)

ax.set_yticks(positions)

ax.set_yticklabels(
    [
        x.replace("_", " ")
        for x in plot_data.index
    ]
)

ax.axvline(
    MIN_GROUPS,
    linestyle="--",
    color="gray",
    linewidth=1
)

ax.axvline(
    PREFERRED_GROUPS,
    linestyle=":",
    color="gray",
    linewidth=1
)

ax.set_xlabel(
    "Independent chemical groups"
)

ax.legend()

ax.invert_yaxis()

ax.grid(
    axis="x",
    alpha=0.2
)

fig.tight_layout()

fig.savefig(
    FIGURE_DIR / "CODE4_VS_CODE4B_DATASET_SIZES.png",
    dpi=250,
    bbox_inches="tight"
)

plt.close(fig)

for endpoint in ENDPOINTS:

    subset = paired[
        paired["endpoint"] == endpoint
    ]

    if subset.empty:
        continue

    fig, ax = plt.subplots(
        figsize=(7, 4.5)
    )

    ax.hist(
        subset["target"],
        bins=min(
            35,
            max(
                8,
                int(np.sqrt(len(subset)))
            )
        ),
        edgecolor="black",
        alpha=0.8
    )

    ax.set_title(
        endpoint.replace("_", " ")
    )

    ax.set_xlabel(
        "Original experimental target "
        "(unit verification pending)"
    )

    ax.set_ylabel(
        "Number of unique structures"
    )

    ax.grid(
        axis="y",
        alpha=0.2
    )

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR
        / f"{endpoint}_TARGET_DISTRIBUTION.png",
        dpi=250,
        bbox_inches="tight"
    )

    plt.close(fig)

# =============================================================================
# 23. FINAL DATA INTEGRITY VERIFICATION
# =============================================================================

section("VERIFYING OPTIMIZED REGRESSION DATASETS")

assert not paired.empty

assert not paired.duplicated(
    ["endpoint", "inchikey"]
).any()

assert np.isfinite(
    paired["target"]
).all()

assert paired["inchikey"].isin(
    SPECTRAL_KEYS
).all()

assert paired["n_spectra"].gt(0).all()

assert not paired["target_averaged_by_code"].any()

assert not paired["target_transformed_by_code"].any()

assert len(availability) == 5

assert not paired["source_role"].eq(
    "ORIGINAL_EXTERNAL_VALIDATION"
).any()

# Verify each retained target against its original
# experimental source record.

original_lookup = raw[[
    "endpoint",
    "inchikey",
    "source_SHA256",
    "source_row",
    "target_original"
]].drop_duplicates()

verification = paired.merge(
    original_lookup,
    left_on=[
        "endpoint",
        "inchikey",
        "source_SHA256",
        "selected_source_row"
    ],
    right_on=[
        "endpoint",
        "inchikey",
        "source_SHA256",
        "source_row"
    ],
    how="left",
    validate="one_to_one"
)

assert len(verification) == len(paired)

assert verification["target_original"].notna().all()

assert np.allclose(
    verification["target"],
    verification["target_original"],
    atol=TARGET_TOLERANCE,
    rtol=0
)

for endpoint in ENDPOINTS:

    subset = paired[
        paired["endpoint"] == endpoint
    ]

    assert subset["source_basename"].eq(
        EXPECTED_PRIMARY_FILES[endpoint]
    ).all()

    validation_groups = set(
        validation_only.loc[
            validation_only["endpoint"] == endpoint,
            "chemical_group"
        ]
    )

    assert not (
        validation_groups
        & primary_groups.get(endpoint, set())
    )

log("Original experimental target preservation: VERIFIED")

log("Source-specific target selection: VERIFIED")

log("Exact chemical-spectral linkage: VERIFIED")

log("Endpoint-structure uniqueness: VERIFIED")

log("No target averaging: VERIFIED")

log("No target transformation: VERIFIED")

log("No validation targets merged: VERIFIED")

log(
    "Connectivity separation of validation "
    "candidates: VERIFIED"
)

# =============================================================================
# 24. FINAL SUMMARY
# =============================================================================

section("CODE 4B FINAL SUMMARY")

paired_spectra = spectral_links[
    spectral_links["inchikey"].isin(
        paired["inchikey"]
    )
]

old_unique_groups = (
    old_paired["chemical_group"].nunique()
)

new_unique_groups = (
    paired["chemical_group"].nunique()
)

summary = {
    "run_id": RUN_ID,

    "original_mapped_target_records": len(raw),

    "original_source_files_investigated": (
        raw["source_SHA256"].nunique()
    ),

    "source_specific_consistent_targets": len(
        source_consolidated
    ),

    "within_source_conflicting_groups": len(
        within_conflicts
    ),

    "cross_source_fish_target_differences": int(
        (~all_comparisons["exact_agreement"]).sum()
    ),

    "primary_source_specific_targets": len(primary),

    "master_toxicity_rows": len(master),

    "master_toxicity_columns": len(master.columns),

    "master_toxicity_unit_check_records": len(
        unit_pairs
    ),

    "best_unit_hypothesis": best_unit_hypothesis,

    "master_table_log10_mM_numerically_supported": (
        unit_supported
    ),

    "direct_target_definition_source_references": len(
        direct_evidence
    ),

    "available_MS2Tox_spectra": len(target_spectra),

    "available_MS2Tox_chemical_groups": (
        target_spectra["chemical_group"].nunique()
    ),

    "code4_paired_endpoint_structure_records": len(
        old_paired
    ),

    "code4b_paired_endpoint_structure_records": len(
        paired
    ),

    "code4_unique_chemical_groups": old_unique_groups,

    "code4b_unique_chemical_groups": new_unique_groups,

    "net_unique_chemical_group_change": (
        new_unique_groups - old_unique_groups
    ),

    "code4b_unique_paired_spectra": (
        paired_spectra["spectrum_id"].nunique()
    ),

    "endpoints_evaluated": len(availability),

    "endpoints_meeting_minimum_sample_size": int(
        availability["minimum_sample_size_met"].sum()
    ),

    "endpoints_meeting_preferred_sample_size": int(
        availability["preferred_sample_size_met"].sum()
    ),

    "validation_candidate_endpoint_structure_records": (
        len(validation_only)
    ),

    "validation_candidate_unique_chemical_groups": (
        validation_only["chemical_group"].nunique()
    ),

    "final_target_units_verified": False,

    "experimental_endpoint_documentation_review_completed":
        False,

    "external_validation_independence_verified": False,

    "validation_targets_merged_into_primary": False,

    "predicted_toxicity_used_as_target": False,

    "target_averaging_performed": False,

    "target_transformation_performed": False,

    "new_database_downloads": False,

    "SIRIUS_processing_performed": False,

    "model_training_performed": False,

    "paired_dataset_integrity_verified": True,

    "training_ready": False,

    "runtime_minutes": round(
        (time.time() - START_TIME) / 60,
        2
    )
}

summary_file = save_json(
    summary,
    "29_FINAL_CODE_04B_SUMMARY.json"
)

save_csv(
    [
        {
            "parameter": key,
            "value": value
        }
        for key, value in summary.items()
    ],
    "29_FINAL_CODE_04B_SUMMARY.csv"
)

for key, value in summary.items():

    log(f"{key}: {value}")

# =============================================================================
# 25. SAVE CONFIGURATION FOR NEXT CODES
# =============================================================================

configuration = {
    "run_id": RUN_ID,

    "development_directory": str(ROOT),

    "report_directory": str(REPORT_DIR),

    "toxicity_directory": str(TOXICITY_DIR),

    "paired_directory": str(PAIRED_DIR),

    "endpoint_dataset_directory": str(ENDPOINT_DIR),

    "validation_directory": str(VALIDATION_DIR),

    "source_comparison_directory": str(COMPARISON_DIR),

    "original_repository": str(REPO),

    "original_master_toxicity_table": str(
        MASTER_TOXICITY_FILE
    ),

    "original_chemical_pool": str(
        CHEMICAL_POOL_FILE
    ),

    "shared_spectral_metadata": str(
        SHARED_METADATA_FILE
    ),

    "shared_spectral_peak_arrays": str(
        SHARED_PEAK_FILE
    ),

    "source_specific_consolidated_targets": str(
        TOXICITY_DIR
        / "ALL_SOURCE_SPECIFIC_CONSOLIDATED_TARGETS.csv"
    ),

    "primary_regression_targets": str(
        TOXICITY_DIR
        / "PRIMARY_SOURCE_SPECIFIC_REGRESSION_TARGETS.csv"
    ),

    "paired_regression_targets": str(
        PAIRED_DIR
        / "PAIRED_PRIMARY_REGRESSION_TARGETS.csv"
    ),

    "spectrum_chemical_linkage": str(
        PAIRED_DIR
        / "SPECTRUM_CHEMICAL_LINKAGE.csv"
    ),

    "validation_candidates": str(
        VALIDATION_DIR
        / "CONNECTIVITY_DISJOINT_VALIDATION_CANDIDATES.csv"
    ),

    "endpoint_availability": str(
        REPORT_DIR
        / "24_CODE4_VS_CODE4B_ENDPOINT_AVAILABILITY.csv"
    ),

    "potential_expansion": str(
        REPORT_DIR
        / "23_POTENTIAL_DATASET_EXPANSION.csv"
    ),

    "dataset_manifest": str(
        REPORT_DIR
        / "25_OPTIMIZED_REGRESSION_DATASET_MANIFEST.csv"
    ),

    "unit_verification_evidence": str(
        REPORT_DIR
        / "16_MASTER_TOXICITY_UNIT_HYPOTHESIS_TESTS.csv"
    ),

    "target_definition_evidence": str(
        REPORT_DIR
        / "20_DIRECT_TARGET_DEFINITION_EVIDENCE.csv"
    ),

    "final_summary": str(summary_file),

    "training_ready": False
}

save_json(
    configuration,
    "30_CODE_04B_CONFIGURATION.json"
)

save_json(
    configuration,
    "LATEST_CODE_04B_CONFIGURATION.json",
    INVENTORY
)

save_json(
    summary,
    "LATEST_CODE_04B_SUMMARY.json",
    INVENTORY
)

# =============================================================================
# 26. PACKAGE RESULTS
# =============================================================================

section("PACKAGING CODE 4B RESULTS")

RESULTS_ZIP = LOCAL_DIR / "CODE_04B_RESULTS.zip"

with zipfile.ZipFile(
    RESULTS_ZIP,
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

PERSISTENT_ZIP = (
    REPORT_DIR.parent
    / f"CODE_04B_RESULTS_{RUN_ID}.zip"
)

shutil.copy2(
    RESULTS_ZIP,
    PERSISTENT_ZIP
)

assert sha256(RESULTS_ZIP) == sha256(PERSISTENT_ZIP)

# =============================================================================
# 27. FINAL PRINTED RESULTS
# =============================================================================

section("CODE 4B COMPLETED")

log("\nPRIMARY REGRESSION DATASET SIZES:")

log(
    availability[display_columns]
    .to_string(index=False)
)

log("\nPOTENTIAL ADDITIONAL VALIDATION CHEMICALS:")

log(
    expansion.to_string(index=False)
)

log("\nTARGET UNIT INVESTIGATION:")

log(
    f"Master table columns: {master.columns.tolist()}"
)

log(f"Unit check records: {len(unit_pairs):,}")

log(f"Best unit hypothesis: {best_unit_hypothesis}")

log(
    f"Numerical support for log10(mM): "
    f"{unit_supported}"
)

log("\nOUTPUT LOCATIONS:")

log(f"Reports: {REPORT_DIR}")

log(f"Regression targets: {TOXICITY_DIR}")

log(f"Paired datasets: {PAIRED_DIR}")

log(f"Endpoint datasets: {ENDPOINT_DIR}")

log(f"Validation candidates: {VALIDATION_DIR}")

log(f"Results ZIP: {PERSISTENT_ZIP}")

log(
    "\nSTATUS: SOURCE-SPECIFIC REGRESSION "
    "DATASETS CONSTRUCTED"
)

log(
    "Final experimental endpoint and unit "
    "documentation review remains required."
)

if DOWNLOAD_REPORTS:

    from google.colab import files

    files.download(str(RESULTS_ZIP))

else:

    log("\nAutomatic browser download disabled.")

    log(
        "All reports and modeling datasets "
        "are saved in Google Drive."
    )
