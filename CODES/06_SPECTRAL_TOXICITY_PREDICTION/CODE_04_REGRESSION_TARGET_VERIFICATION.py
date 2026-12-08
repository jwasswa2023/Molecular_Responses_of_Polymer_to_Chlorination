
# =============================================================================
# CODE 4
# MS2TOX EXPERIMENTAL REGRESSION TARGET VERIFICATION AND FINAL PAIRING
# =============================================================================
#
# Objectives:
# 1. Recover original experimental regression targets.
# 2. Verify endpoint identities and target transformations.
# 3. Exclude previously predicted toxicity values.
# 4. Investigate repeated and conflicting toxicity measurements.
# 5. Pair experimental targets with verified MassBank MS/MS spectra.
# 6. Export endpoint-specific regression datasets.
#
# No new database downloads.
# No SIRIUS.
# No model training.
# No arbitrary target averaging.
# No automatic logarithmic transformation.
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

START = time.time()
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
    / "CODE_04_MS2TOX_REGRESSION_VERIFICATION"
    / RUN_ID
)

TOXICITY_DIR = (
    ROOT
    / "01_EXPERIMENTAL_TOXICITY_DATA"
    / "MS2Tox"
    / "CODE_04"
    / RUN_ID
)

PAIRED_DIR = (
    ROOT
    / "06_SPECTRAL_VALIDATION"
    / "MS2Tox"
    / "CODE_04"
    / RUN_ID
)

ENDPOINT_DIR = PAIRED_DIR / "ENDPOINT_DATASETS"

LOCAL = Path("/content/MS2TOX_CODE04") / RUN_ID

for directory in [
    REPORT_DIR,
    TOXICITY_DIR,
    PAIRED_DIR,
    ENDPOINT_DIR,
    LOCAL
]:
    directory.mkdir(parents=True, exist_ok=True)

LOG = REPORT_DIR / "CODE_04_EXECUTION_LOG.txt"

# Conservative thresholds for assessing dataset size.
# These do not establish actual predictive performance.

MIN_GROUPS = 100
PREFERRED_GROUPS = 300

# Tolerance for distinguishing duplicate numerical values
# from genuinely different reported toxicity targets.

TARGET_TOLERANCE = 1e-6

# Numerical tolerance for testing mass-to-molar relationships.
UNIT_CHECK_TOLERANCE = 0.05

ENDPOINTS = {
    "fish_static_LC50": {
        "organism": "Fish",
        "effect": "LC50",
        "exposure": "Static"
    },
    "fish_flow_LC50": {
        "organism": "Fish",
        "effect": "LC50",
        "exposure": "Flow-through"
    },
    "waterflea_LC50": {
        "organism": "Water flea",
        "effect": "LC50",
        "exposure": "Original study definition"
    },
    "waterflea_EC50": {
        "organism": "Water flea",
        "effect": "EC50",
        "exposure": "Original study definition"
    },
    "algae_EC50": {
        "organism": "Algae",
        "effect": "EC50",
        "exposure": "Original study definition"
    }
}

# =============================================================================
# 2. UTILITIES
# =============================================================================

def log(message=""):

    message = str(message)

    print(message, flush=True)

    with open(LOG, "a", encoding="utf-8") as f:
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
        json.dump(data, f, indent=2, default=str)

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


def require_file(path):

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    log(
        f"VERIFIED: {path.name} "
        f"({path.stat().st_size / 1e6:.3f} MB)"
    )

    return path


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


def numeric(value):

    try:

        x = float(value)

        return x if np.isfinite(x) else np.nan

    except (TypeError, ValueError, OverflowError):

        return np.nan


def read_table(path):

    # Explicit delimiter detection.
    # Important because original MS2Tox CSV files
    # frequently use semicolons.

    with open(
        path,
        "r",
        encoding="utf-8-sig",
        errors="replace"
    ) as f:

        first_line = f.readline()

    delimiters = [";", "\t", ","]

    separator = max(
        delimiters,
        key=lambda d: first_line.count(d)
    )

    return pd.read_csv(
        path,
        sep=separator,
        encoding="utf-8-sig",
        encoding_errors="replace",
        low_memory=False
    )


def endpoint_from_filename(filename):

    text = normalize_column(filename)

    if "fishstatic" in text or "fishstat" in text:
        return "fish_static_LC50"

    if "fishflow" in text:
        return "fish_flow_LC50"

    if "waterflea" in text:

        if "lc50" in text:
            return "waterflea_LC50"

        if "ec50" in text:
            return "waterflea_EC50"

    if "algae" in text and "ec50" in text:
        return "algae_EC50"

    return None


section("CODE 4: MS2TOX REGRESSION TARGET VERIFICATION")

log(f"Run ID: {RUN_ID}")
log(f"Root: {ROOT}")

# =============================================================================
# 3. LOAD PREVIOUS VERIFIED CONFIGURATIONS
# =============================================================================

section("LOCATING PREVIOUS VERIFIED DATA")

CONFIG02 = require_file(
    INVENTORY / "LATEST_CODE_02_CONFIGURATION.json"
)

CONFIG03A2 = require_file(
    INVENTORY / "LATEST_CODE_03A2_CONFIGURATION.json"
)

with open(CONFIG02, encoding="utf-8") as f:
    config02 = json.load(f)

with open(CONFIG03A2, encoding="utf-8") as f:
    config03a2 = json.load(f)

CANDIDATE_FILE = require_file(
    config03a2["MS2Tox_original_toxicity_table"]
)

CHEMICAL_POOL_FILE = require_file(
    config03a2["MS2Tox_chemical_pool"]
)

METADATA_FILE = require_file(
    config03a2["shared_metadata_csv"]
)

PEAK_FILE = require_file(
    config03a2["shared_peak_npz"]
)

if not REPO.is_dir():

    raise FileNotFoundError(
        f"Original MS2Tox repository missing: {REPO}"
    )

log(f"Original repository: {REPO}")

# =============================================================================
# 4. VERIFY ORIGINAL CHEMICAL IDENTITIES
# =============================================================================

section("RECOVERING VERIFIED MS2TOX CHEMICAL IDENTITIES")

pool = pd.read_csv(
    CHEMICAL_POOL_FILE,
    low_memory=False
)

log(f"Chemical pool columns: {pool.columns.tolist()}")

sid_col = find_column(
    pool.columns,
    ["dtxsid", "DTXSID"]
)

key_col = find_column(
    pool.columns,
    ["inchikey", "full_inchikey"]
)

if sid_col is None or key_col is None:

    raise RuntimeError(
        "Unexpected original chemical pool schema."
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

identity_counts = (
    identity.groupby("dtxsid")["inchikey"]
    .nunique()
)

conflicting_sids = set(
    identity_counts[identity_counts > 1].index
)

identity_conflicts = identity[
    identity["dtxsid"].isin(conflicting_sids)
]

identity = identity[
    ~identity["dtxsid"].isin(conflicting_sids)
].copy()

identity["chemical_group"] = (
    identity["inchikey"].str.split("-").str[0]
)

log(f"Mapped DTXSIDs: {identity['dtxsid'].nunique():,}")
log(f"Unique full InChIKeys: {identity['inchikey'].nunique():,}")
log(f"Conflicting DTXSIDs: {len(conflicting_sids):,}")

save_csv(
    identity,
    "01_VERIFIED_CHEMICAL_IDENTITIES.csv"
)

save_csv(
    identity_conflicts,
    "02_CHEMICAL_IDENTITY_CONFLICTS.csv"
)

# =============================================================================
# 5. VERIFY SHARED EXPERIMENTAL SPECTRAL DATABASE
# =============================================================================

section("VERIFYING SHARED EXPERIMENTAL MS/MS DATABASE")

spectra = pd.read_csv(
    METADATA_FILE,
    low_memory=False
)

spec_key = find_column(
    spectra.columns,
    ["inchikey", "full_inchikey"]
)

spec_id = find_column(
    spectra.columns,
    ["accession", "spectrum_id"]
)

if spec_key is None or spec_id is None:

    raise RuntimeError(
        "Unexpected spectral metadata schema."
    )

spectra["inchikey"] = spectra[spec_key].map(
    normalize_key
)

spectra["spectrum_id"] = (
    spectra[spec_id].astype(str).str.strip()
)

assert spectra["inchikey"].notna().all()
assert not spectra["spectrum_id"].duplicated().any()

spectra["chemical_group"] = (
    spectra["inchikey"].str.split("-").str[0]
)

with np.load(
    PEAK_FILE,
    allow_pickle=False
) as npz:

    required = {
        "mz", "intensity", "offsets", "spectrum_ids"
    }

    assert required.issubset(npz.files)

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

    array_index = {
        sid: i
        for i, sid in enumerate(spectrum_ids)
    }

    log(f"Shared spectra: {len(spectrum_ids):,}")
    log(f"Shared experimental peaks: {len(mz):,}")

spectra["peak_array_index"] = (
    spectra["spectrum_id"]
    .map(array_index)
    .astype(int)
)

target_spectra = spectra[
    spectra["inchikey"].isin(identity["inchikey"])
].copy()

spectral_identity = identity.merge(
    target_spectra[
        ["inchikey", "chemical_group"]
    ].drop_duplicates(),
    on=["inchikey", "chemical_group"],
    how="inner"
)

log(f"MS2Tox spectra: {len(target_spectra):,}")

log(
    f"Independent spectral groups: "
    f"{target_spectra['chemical_group'].nunique():,}"
)

assert len(target_spectra) == 7565

assert (
    target_spectra["chemical_group"].nunique()
    == 514
)

save_csv(
    target_spectra,
    "MS2TOX_EXPERIMENTAL_MS2_METADATA.csv",
    PAIRED_DIR
)

save_csv(
    spectral_identity,
    "03_SPECTRALLY_SUPPORTED_IDENTITIES.csv"
)

# =============================================================================
# 6. INSPECT ORIGINAL SOURCE CODE
# =============================================================================

section("INSPECTING ORIGINAL MS2TOX TRAINING SOURCE CODE")

source_evidence = []

patterns = re.compile(
    r"aver_toxval_cm|aver_toxvalmgL|"
    r"toxval_numeric|toxval_units|"
    r"log10\s*\(|"
    r"log.?mM|mmol|"
    r"LC50|EC50|"
    r"molecular.?weight|"
    r"exactMass|"
    r"toxval_p",
    re.IGNORECASE
)

source_files = []

for path in REPO.rglob("*"):

    if not path.is_file():
        continue

    if ".git" in path.parts:
        continue

    if path.suffix.lower() not in {
        ".r", ".rmd", ".py", ".md", ".txt", ".rd"
    }:
        continue

    if path.stat().st_size > 10 * 1024**2:
        continue

    # Do not scan large tabular datasets as source code.

    if "ModelsData" in path.parts:
        continue

    source_files.append(path)

for path in source_files:

    try:

        lines = path.read_text(
            encoding="utf-8",
            errors="replace"
        ).splitlines()

        for index, line in enumerate(lines):

            if not patterns.search(line):
                continue

            lo = max(0, index - 3)
            hi = min(len(lines), index + 4)

            source_evidence.append({
                "source_file": str(
                    path.relative_to(REPO)
                ),
                "line_number": index + 1,
                "matching_line": line,
                "surrounding_context": "\n".join(
                    f"{j+1}: {lines[j]}"
                    for j in range(lo, hi)
                )
            })

    except Exception as error:

        log(f"Source inspection warning: {path}: {error}")

evidence = pd.DataFrame(source_evidence)

save_csv(
    evidence,
    "04_ORIGINAL_TARGET_DEFINITION_SOURCE_EVIDENCE.csv"
)

log(f"Source files inspected: {len(source_files):,}")
log(f"Relevant source lines recovered: {len(evidence):,}")

# Extract direct references to the experimental target.

if not evidence.empty:

    target_evidence = evidence[
        evidence["matching_line"]
        .str.contains(
            "aver_toxval_cm",
            case=False,
            regex=False
        )
    ].copy()

else:

    target_evidence = pd.DataFrame()

save_csv(
    target_evidence,
    "05_DIRECT_TARGET_COLUMN_SOURCE_EVIDENCE.csv"
)

log(
    f"Direct aver_toxval_cm references: "
    f"{len(target_evidence):,}"
)

if not target_evidence.empty:

    log("\nRepresentative original source references:")

    for _, row in target_evidence.head(20).iterrows():

        log(
            f"{row['source_file']}:"
            f"{row['line_number']} "
            f"{row['matching_line']}"
        )

# =============================================================================
# 7. IDENTIFY AUTHORITATIVE ORIGINAL TARGET TABLES
# =============================================================================

section("IDENTIFYING AUTHORITATIVE ORIGINAL TARGET TABLES")

# The original repository contains:
#
# - Final application-model training datasets
# - Original train/test results
# - External validation results
# - Application predictions
#
# Only explicitly endpoint-specific train/test and
# final-model training tables are accepted as primary
# candidate sources.
#
# External validation records are retained separately.
# Environmental application predictions are excluded.

archive_cache = LOCAL / "EXTRACTED_VALIDATION"
archive_cache.mkdir(exist_ok=True)

original_paths = set()

for path in (REPO / "ModelsData").rglob("*"):

    if path.is_file():

        original_paths.add(path)

# Reuse previously downloaded local archives.
# Extract only tabular validation files.

for archive_path in sorted(original_paths):

    if archive_path.suffix.lower() != ".zip":
        continue

    if "validation" not in archive_path.name.lower():
        continue

    try:

        with zipfile.ZipFile(archive_path) as archive:

            for member in archive.infolist():

                name = Path(member.filename).name

                if not name:
                    continue

                if Path(name).suffix.lower() not in {
                    ".csv", ".txt", ".tsv"
                }:
                    continue

                if member.file_size > 100 * 1024**2:
                    continue

                if endpoint_from_filename(name) is None:
                    continue

                token = hashlib.sha256(
                    member.filename.encode()
                ).hexdigest()[:12]

                dest = archive_cache / f"{token}_{name}"

                with archive.open(member) as src:
                    with open(dest, "wb") as dst:
                        shutil.copyfileobj(src, dst)

                original_paths.add(dest)

    except Exception as error:

        log(f"Archive warning: {archive_path}: {error}")

file_inventory = []
primary_files = []
validation_files = []

for path in sorted(original_paths):

    if path.suffix.lower() not in {
        ".csv", ".txt", ".tsv"
    }:
        continue

    endpoint = endpoint_from_filename(path.name)

    if endpoint is None:
        continue

    name = normalize_column(path.name)

    if (
        "applicationmodel" in name
        and endpoint in {
            "fish_static_LC50",
            "fish_flow_LC50"
        }
    ):

        role = "FINAL_MODEL_TRAINING_REFERENCE"
        priority = 1

        primary_files.append(
            (path, endpoint, role, priority)
        )

    elif "testtrain" in name or "traintest" in name:

        role = "ORIGINAL_TRAIN_TEST_REFERENCE"
        priority = 2

        primary_files.append(
            (path, endpoint, role, priority)
        )

    elif "validresults" in name:

        role = "ORIGINAL_EXTERNAL_VALIDATION"
        priority = 3

        validation_files.append(
            (path, endpoint, role, priority)
        )

    else:

        role = "EXCLUDED_UNVERIFIED_TABLE"
        priority = 99

    file_inventory.append({
        "source_file": str(path),
        "endpoint": endpoint,
        "source_role": role,
        "priority": priority,
        "size_MB": path.stat().st_size / 1e6,
        "SHA256": sha256(path)
    })

save_csv(
    file_inventory,
    "06_ORIGINAL_ENDPOINT_TABLE_INVENTORY.csv"
)

log(f"Primary experimental reference files: {len(primary_files)}")
log(f"External validation reference files: {len(validation_files)}")

if not primary_files:

    raise RuntimeError(
        "No authoritative endpoint-specific files found."
    )

# =============================================================================
# 8. EXTRACT ORIGINAL EXPERIMENTAL TARGET COLUMN
# =============================================================================

section("EXTRACTING ORIGINAL EXPERIMENTAL TARGET RECORDS")

target_records = []
schema_inventory = []
unit_pairs = []
errors = []

seen_file_hashes = set()

all_reference_files = (
    primary_files + validation_files
)

for path, endpoint, role, priority in all_reference_files:

    file_hash = sha256(path)

    # Avoid counting exact copies as additional experiments.

    dedup_key = (
        endpoint,
        role,
        file_hash
    )

    if dedup_key in seen_file_hashes:
        continue

    seen_file_hashes.add(dedup_key)

    try:

        df = read_table(path)

    except Exception as error:

        errors.append({
            "source_file": str(path),
            "error": str(error)
        })

        continue

    log("\n" + "-" * 85)
    log(f"File: {path.name}")
    log(f"Endpoint: {endpoint}")
    log(f"Role: {role}")
    log(f"Dimensions: {df.shape}")
    log(f"Columns: {df.columns.tolist()[:25]}")

    sid = find_column(
        df.columns,
        ["dtxsid", "DTXSID"]
    )

    key = find_column(
        df.columns,
        ["inchikey", "InChIKey"]
    )

    # Do not select any prediction, fitted, residual
    # or generic numeric column as the target.

    target = find_column(
        df.columns,
        ["aver_toxval_cm"]
    )

    mg = find_column(
        df.columns,
        ["aver_toxvalmgL"]
    )

    mass = find_column(
        df.columns,
        [
            "exactMass",
            "molecular_weight",
            "molecularWeight",
            "molweight"
        ]
    )

    split = find_column(
        df.columns,
        [
            "split_first",
            "split",
            "set",
            "partition"
        ]
    )

    duration = find_column(
        df.columns,
        [
            "exposure_duration",
            "duration",
            "duration_hr",
            "study_duration",
            "exposure_time"
        ]
    )

    species = find_column(
        df.columns,
        [
            "species",
            "species_name",
            "scientific_name"
        ]
    )

    schema_inventory.append({
        "source_file": str(path),
        "endpoint": endpoint,
        "source_role": role,
        "rows": len(df),
        "columns": len(df.columns),
        "DTXSID_column": sid,
        "InChIKey_column": key,
        "experimental_target_column": target,
        "mass_based_target_column": mg,
        "molecular_mass_column": mass,
        "split_column": split,
        "duration_column": duration,
        "species_column": species,
        "all_columns": json.dumps(df.columns.tolist())
    })

    if target is None:

        log("SKIPPED: exact experimental target not found.")
        continue

    if sid is None and key is None:

        log("SKIPPED: no chemical identifier.")
        continue

    for index, row in df.iterrows():

        value = numeric(row[target])

        if not np.isfinite(value):
            continue

        dtxsid = (
            normalize_sid(row[sid])
            if sid is not None else None
        )

        reported_key = (
            normalize_key(row[key])
            if key is not None else None
        )

        if dtxsid is None and reported_key is None:
            continue

        mass_value = (
            numeric(row[mass])
            if mass is not None else np.nan
        )

        mg_value = (
            numeric(row[mg])
            if mg is not None else np.nan
        )

        record = {
            "endpoint": endpoint,
            "source_role": role,
            "source_priority": priority,
            "source_file": str(path),
            "source_SHA256": file_hash,
            "source_row": int(index) + 2,
            "dtxsid": dtxsid,
            "reported_inchikey": reported_key,
            "target_column": target,
            "target_original": value,
            "target_transformed_by_code": False,
            "original_mass_based_target": mg_value,
            "original_molecular_mass": mass_value,
            "original_split": (
                str(row[split])
                if split is not None else ""
            ),
            "original_duration": (
                str(row[duration])
                if duration is not None else ""
            ),
            "original_species": (
                str(row[species])
                if species is not None else ""
            )
        }

        target_records.append(record)

        if (
            np.isfinite(mass_value)
            and mass_value > 0
            and np.isfinite(mg_value)
        ):

            unit_pairs.append({
                "endpoint": endpoint,
                "source_file": str(path),
                "dtxsid": dtxsid,
                "target_original": value,
                "target_mass_based": mg_value,
                "molecular_mass": mass_value
            })

save_csv(
    schema_inventory,
    "07_ORIGINAL_TARGET_TABLE_SCHEMAS.csv"
)

save_csv(
    errors,
    "08_TABLE_EXTRACTION_ERRORS.csv"
)

raw = pd.DataFrame(target_records)

if raw.empty:

    raise RuntimeError(
        "No exact experimental target records recovered."
    )

save_csv(
    raw,
    "ORIGINAL_EXPERIMENTAL_TARGET_RECORDS.csv",
    TOXICITY_DIR
)

log(f"\nOriginal target records recovered: {len(raw):,}")

log(
    raw.groupby(
        ["endpoint", "source_role"]
    ).size().to_string()
)

# =============================================================================
# 9. TEST TARGET UNITS AND LOGARITHMIC TRANSFORMATIONS
# =============================================================================

section("NUMERICALLY INVESTIGATING TARGET UNITS")

# If:
#
# target = log10(mmol/L)
# mass_based = log10(mg/L)
#
# then:
#
# log10(mg/L) = log10(mmol/L) + log10(MW)
#
# We test this relationship rather than assuming it.
#
# Additional competing interpretations are tested.
# Numerical agreement is supporting evidence, not
# a replacement for original source documentation.

unit_df = pd.DataFrame(
    unit_pairs,
    columns=[
        "endpoint",
        "source_file",
        "dtxsid",
        "target_original",
        "target_mass_based",
        "molecular_mass"
    ]
)

unit_results = []

if not unit_df.empty:

    # Remove repeated copies from different tables.

    unit_df = unit_df.drop_duplicates(
        subset=[
            "endpoint",
            "dtxsid",
            "target_original",
            "target_mass_based",
            "molecular_mass"
        ]
    ).copy()

    mass_log = np.log10(
        unit_df["molecular_mass"]
        .to_numpy(dtype=float)
    )

    x = unit_df["target_original"].to_numpy(
        dtype=float
    )

    y = unit_df["target_mass_based"].to_numpy(
        dtype=float
    )

    # Competing interpretations assuming the mass-based
    # reference is log10(mg/L).

    hypotheses = {
        "LOG10_MM_TO_LOG10_MG_L": x + mass_log,
        "LOG10_M_TO_LOG10_MG_L": x + mass_log + 3,
        "NEG_LOG10_MM_TO_LOG10_MG_L": -x + mass_log,
        "NEG_LOG10_M_TO_LOG10_MG_L": -x + mass_log + 3,
        "IDENTICAL_LOG_MG_L": x
    }

    for hypothesis, expected in hypotheses.items():

        error = expected - y

        unit_df[f"error_{hypothesis}"] = error

        unit_results.append({
            "endpoint": "ALL",
            "hypothesis": hypothesis,
            "paired_records": len(error),
            "median_absolute_error": float(
                np.median(np.abs(error))
            ),
            "RMSE": float(
                np.sqrt(np.mean(error**2))
            ),
            "fraction_within_0_05": float(
                np.mean(
                    np.abs(error) <= UNIT_CHECK_TOLERANCE
                )
            )
        })

        for endpoint in ENDPOINTS:

            mask = (
                unit_df["endpoint"].to_numpy()
                == endpoint
            )

            if not mask.any():
                continue

            e = error[mask]

            unit_results.append({
                "endpoint": endpoint,
                "hypothesis": hypothesis,
                "paired_records": len(e),
                "median_absolute_error": float(
                    np.median(np.abs(e))
                ),
                "RMSE": float(
                    np.sqrt(np.mean(e**2))
                ),
                "fraction_within_0_05": float(
                    np.mean(
                        np.abs(e) <= UNIT_CHECK_TOLERANCE
                    )
                )
            })

unit_report = pd.DataFrame(
    unit_results,
    columns=[
        "endpoint",
        "hypothesis",
        "paired_records",
        "median_absolute_error",
        "RMSE",
        "fraction_within_0_05"
    ]
)

save_csv(
    unit_df,
    "09_PAIRED_TARGET_UNIT_CHECK_RECORDS.csv"
)

save_csv(
    unit_report,
    "10_TARGET_UNIT_HYPOTHESIS_TESTS.csv"
)

if len(unit_report):

    log(
        unit_report[
            unit_report["endpoint"] == "ALL"
        ].sort_values(
            "median_absolute_error"
        ).to_string(index=False)
    )

else:

    log(
        "No paired original mass-based values and "
        "molecular masses were available in the same tables."
    )

# Do not automatically mark target units as verified
# solely because one numerical hypothesis fits.

unit_verification = []

for endpoint in ENDPOINTS:

    subset = unit_report[
        unit_report["endpoint"] == endpoint
    ]

    if subset.empty:

        best = None
        supported = False
        n = 0
        agreement = None

    else:

        best_row = subset.sort_values(
            "median_absolute_error"
        ).iloc[0]

        best = best_row["hypothesis"]
        n = int(best_row["paired_records"])
        agreement = float(
            best_row["fraction_within_0_05"]
        )

        supported = (
            best == "LOG10_MM_TO_LOG10_MG_L"
            and n >= 20
            and agreement >= 0.95
        )

    unit_verification.append({
        "endpoint": endpoint,
        "best_numerical_hypothesis": best,
        "paired_unit_check_records": n,
        "agreement_fraction": agreement,
        "log10_mM_numerically_supported": supported,
        "source_documentation_review_required": True,
        "final_target_unit_verified": False
    })

unit_verification = pd.DataFrame(
    unit_verification
)

save_csv(
    unit_verification,
    "11_ENDPOINT_UNIT_VERIFICATION_STATUS.csv"
)

# =============================================================================
# 10. MATCH EXPERIMENTAL TARGET CHEMICAL IDENTITIES
# =============================================================================

section("MATCHING ORIGINAL TARGETS TO VERIFIED CHEMICAL IDENTITIES")

mapped = raw.merge(
    identity,
    on="dtxsid",
    how="left",
    validate="many_to_one"
)

# Independently reported full InChIKeys must agree
# with the established DTXSID mapping when both exist.

identifier_conflict = (
    mapped["reported_inchikey"].notna()
    & mapped["inchikey"].notna()
    & (
        mapped["reported_inchikey"]
        != mapped["inchikey"]
    )
)

save_csv(
    mapped[identifier_conflict],
    "12_TOXICITY_RECORD_IDENTIFIER_CONFLICTS.csv"
)

mapped = mapped[
    ~identifier_conflict
].copy()

valid_original_keys = set(identity["inchikey"])

# For records without a mapped DTXSID,
# accept only an exact full InChIKey already
# present in the verified original chemical pool.

direct_key_match = (
    mapped["dtxsid"].isna()
    & mapped["inchikey"].isna()
    & mapped["reported_inchikey"].isin(
        valid_original_keys
    )
)

mapped.loc[
    direct_key_match,
    "inchikey"
] = mapped.loc[
    direct_key_match,
    "reported_inchikey"
]

mapped["chemical_group"] = (
    mapped["inchikey"].str.split("-").str[0]
)

unmapped = mapped[
    mapped["inchikey"].isna()
].copy()

save_csv(
    unmapped,
    "13_UNMAPPED_ORIGINAL_TARGET_RECORDS.csv"
)

mapped = mapped[
    mapped["inchikey"].notna()
].copy()

save_csv(
    mapped,
    "IDENTITY_MAPPED_EXPERIMENTAL_TARGET_RECORDS.csv",
    TOXICITY_DIR
)

log(f"Mapped target records: {len(mapped):,}")
log(f"Unmapped target records: {len(unmapped):,}")

log(
    f"Conflicting target identifiers excluded: "
    f"{int(identifier_conflict.sum()):,}"
)

# =============================================================================
# 11. SEPARATE ORIGINAL TRAINING AND VALIDATION REFERENCES
# =============================================================================

section("SEPARATING ORIGINAL REFERENCE DATASETS")

primary = mapped[
    mapped["source_role"].isin([
        "FINAL_MODEL_TRAINING_REFERENCE",
        "ORIGINAL_TRAIN_TEST_REFERENCE"
    ])
].copy()

validation = mapped[
    mapped["source_role"]
    == "ORIGINAL_EXTERNAL_VALIDATION"
].copy()

save_csv(
    primary,
    "ORIGINAL_PRIMARY_TARGET_REFERENCES.csv",
    TOXICITY_DIR
)

save_csv(
    validation,
    "ORIGINAL_EXTERNAL_VALIDATION_REFERENCES.csv",
    TOXICITY_DIR
)

# External validation targets are not added to the
# primary training target pool.
#
# Their original independence is not automatically valid
# for our newly constructed direct spectral models.

# =============================================================================
# 12. CONSOLIDATE PRIMARY EXPERIMENTAL TARGETS
# =============================================================================

section("CONSOLIDATING EXPERIMENTAL REGRESSION TARGETS")

selected_rows = []
conflicting_rows = []
duplicate_audit = []

for (endpoint, inchikey), group in primary.groupby(
    ["endpoint", "inchikey"]
):

    values = group["target_original"].to_numpy(
        dtype=float
    )

    target_range = float(
        np.max(values) - np.min(values)
    )

    record = {
        "endpoint": endpoint,
        "inchikey": inchikey,
        "chemical_group": inchikey.split("-")[0],
        "total_source_records": len(group),
        "distinct_source_files": (
            group["source_SHA256"].nunique()
        ),
        "minimum_original_target": float(
            np.min(values)
        ),
        "maximum_original_target": float(
            np.max(values)
        ),
        "target_range": target_range,
        "DTXSIDs": ";".join(
            sorted(
                set(
                    group["dtxsid"].dropna()
                )
            )
        )
    }

    if target_range > TARGET_TOLERANCE:

        record["status"] = (
            "CONFLICTING_ORIGINAL_TARGETS_EXCLUDED"
        )

        conflicting_rows.append(record)

        continue

    # All original target records agree within
    # numerical tolerance.
    #
    # Select an original value without averaging.

    best = group.sort_values(
        [
            "source_priority",
            "source_SHA256",
            "source_row"
        ]
    ).iloc[0]

    record.update({
        "target": float(best["target_original"]),
        "target_column": best["target_column"],
        "selected_source_file": best["source_file"],
        "selected_source_SHA256": best["source_SHA256"],
        "selected_source_row": int(best["source_row"]),
        "selected_source_role": best["source_role"],
        "target_transformed_by_code": False,
        "target_averaged_by_code": False,
        "status": "CONSISTENT_ORIGINAL_TARGET",
        "training_ready": False
    })

    selected_rows.append(record)

    if len(group) > 1:

        duplicate_audit.append({
            **record
        })

consolidated = pd.DataFrame(selected_rows)

conflict_table = pd.DataFrame(
    conflicting_rows,
    columns=[
        "endpoint",
        "inchikey",
        "chemical_group",
        "total_source_records",
        "distinct_source_files",
        "minimum_original_target",
        "maximum_original_target",
        "target_range",
        "DTXSIDs",
        "status"
    ]
)

save_csv(
    consolidated,
    "CONSOLIDATED_ORIGINAL_REGRESSION_TARGETS.csv",
    TOXICITY_DIR
)

save_csv(
    conflict_table,
    "14_CONFLICTING_EXACT_STRUCTURE_TARGETS.csv"
)

save_csv(
    duplicate_audit,
    "15_DUPLICATE_SOURCE_RECORD_AUDIT.csv"
)

if consolidated.empty:

    raise RuntimeError(
        "No consistent original regression targets remain."
    )

# Preserve all records underlying the conflicts.

conflict_records = primary.merge(
    conflict_table[
        ["endpoint", "inchikey"]
    ],
    on=["endpoint", "inchikey"],
    how="inner"
)

save_csv(
    conflict_records,
    "16_FULL_CONFLICTING_TARGET_RECORDS.csv"
)

log(f"Consistent endpoint-structure targets: {len(consolidated):,}")

log(f"Conflicting endpoint-structure groups: {len(conflict_table):,}")

# =============================================================================
# 13. PAIR REGRESSION TARGETS WITH EXPERIMENTAL SPECTRA
# =============================================================================

section("PAIRING CONSISTENT TARGETS WITH EXPERIMENTAL MS/MS")

spectral_links = target_spectra[[
    "spectrum_id",
    "peak_array_index",
    "inchikey",
    "chemical_group"
]].drop_duplicates()

spectrum_counts = (
    spectral_links.groupby("inchikey")["spectrum_id"]
    .nunique()
    .to_dict()
)

paired = consolidated[
    consolidated["inchikey"].isin(
        spectral_links["inchikey"]
    )
].copy()

paired["n_spectra"] = (
    paired["inchikey"]
    .map(spectrum_counts)
    .astype(int)
)

paired = paired.merge(
    unit_verification[
        [
            "endpoint",
            "log10_mM_numerically_supported",
            "final_target_unit_verified"
        ]
    ],
    on="endpoint",
    how="left",
    validate="many_to_one"
)

paired["target_unit_candidate"] = np.where(
    paired["log10_mM_numerically_supported"],
    "log10_mmol_per_L_NUMERICALLY_SUPPORTED",
    "ORIGINAL_SCALE_REQUIRES_VERIFICATION"
)

paired["training_ready"] = False

save_csv(
    paired,
    "PAIRED_EXPERIMENTAL_REGRESSION_TARGETS.csv",
    PAIRED_DIR
)

save_csv(
    spectral_links,
    "SPECTRUM_CHEMICAL_LINKAGE.csv",
    PAIRED_DIR
)

log(f"Paired endpoint-structure records: {len(paired):,}")

# =============================================================================
# 14. INVESTIGATE CONNECTIVITY GROUP TARGET VARIATION
# =============================================================================

section("INVESTIGATING CONNECTIVITY GROUP TARGET VARIATION")

# Full InChIKeys distinguish exact structures.
# Connectivity groups are intended for leakage prevention.
#
# Different stereoisomers or related substances may have
# genuinely different measured regression targets.
#
# Do not average or discard these merely because they
# share a connectivity group. Keep them in the same split.

connectivity = (
    paired.groupby(
        ["endpoint", "chemical_group"]
    )
    .agg(
        n_structures=("inchikey", "nunique"),
        min_target=("target", "min"),
        max_target=("target", "max")
    )
    .reset_index()
)

connectivity["target_range"] = (
    connectivity["max_target"]
    - connectivity["min_target"]
)

connectivity_variation = connectivity[
    connectivity["n_structures"] > 1
].copy()

save_csv(
    connectivity_variation,
    "17_CONNECTIVITY_GROUP_TARGET_VARIATION.csv"
)

log(
    f"Multi-structure connectivity groups: "
    f"{len(connectivity_variation):,}"
)

# =============================================================================
# 15. AUDIT ORIGINAL EXTERNAL VALIDATION OVERLAP
# =============================================================================

section("AUDITING ORIGINAL EXTERNAL VALIDATION OVERLAP")

validation_overlap = validation.merge(
    consolidated[
        [
            "endpoint",
            "inchikey",
            "target"
        ]
    ].rename(
        columns={
            "target": "primary_reference_target"
        }
    ),
    on=["endpoint", "inchikey"],
    how="left"
)

validation_overlap["exact_structure_in_primary"] = (
    validation_overlap[
        "primary_reference_target"
    ].notna()
)

primary_group_sets = {
    endpoint: set(group["chemical_group"])
    for endpoint, group in consolidated.groupby(
        "endpoint"
    )
}

validation_overlap["connectivity_in_primary"] = [
    group in primary_group_sets.get(endpoint, set())
    for endpoint, group in zip(
        validation_overlap["endpoint"],
        validation_overlap["chemical_group"]
    )
]

validation_overlap["target_difference"] = (
    validation_overlap["target_original"]
    - validation_overlap["primary_reference_target"]
)

save_csv(
    validation_overlap,
    "18_ORIGINAL_VALIDATION_OVERLAP_AUDIT.csv"
)

# Unique validation-only structures that were not
# present in the primary endpoint reference pool.

validation_only = validation_overlap[
    ~validation_overlap["connectivity_in_primary"]
    & validation_overlap["inchikey"].isin(
        spectral_links["inchikey"]
    )
].copy()

save_csv(
    validation_only,
    "EXTERNAL_VALIDATION_ONLY_CANDIDATES.csv",
    PAIRED_DIR
)

log(
    f"Validation-only spectrally matched source records: "
    f"{len(validation_only):,}"
)

# No claim of independent external validation is made
# before auditing the spectral library and model splits.

# =============================================================================
# 16. ASSESS ALL FIVE REGRESSION ENDPOINTS
# =============================================================================

section("ASSESSING REGRESSION DATASET AVAILABILITY")

availability_rows = []

dataset_manifest = []

for endpoint, definition in ENDPOINTS.items():

    original = primary[
        primary["endpoint"] == endpoint
    ]

    clean = consolidated[
        consolidated["endpoint"] == endpoint
    ]

    subset = paired[
        paired["endpoint"] == endpoint
    ].copy()

    conflicts = conflict_table[
        conflict_table["endpoint"] == endpoint
    ]

    n_structures = subset["inchikey"].nunique()

    n_groups = subset["chemical_group"].nunique()

    n_spectra = int(subset["n_spectra"].sum())

    values = subset["target"].to_numpy(
        dtype=float
    )

    if n_groups >= PREFERRED_GROUPS:

        feasibility = "PREFERRED_SAMPLE_SIZE"

    elif n_groups >= MIN_GROUPS:

        feasibility = "MINIMUM_SAMPLE_SIZE"

    elif n_groups > 0:

        feasibility = "SMALL_DATASET"

    else:

        feasibility = "NO_PAIRED_TARGETS"

    row = {
        "endpoint": endpoint,
        **definition,
        "original_source_records": len(original),
        "original_unique_structures": (
            original["inchikey"].nunique()
        ),
        "consistent_original_structures": (
            clean["inchikey"].nunique()
        ),
        "conflicting_structures_excluded": len(conflicts),
        "paired_unique_structures": n_structures,
        "paired_independent_chemical_groups": n_groups,
        "paired_experimental_spectra": n_spectra,
        "target_minimum": (
            float(np.min(values))
            if len(values) else np.nan
        ),
        "target_maximum": (
            float(np.max(values))
            if len(values) else np.nan
        ),
        "target_median": (
            float(np.median(values))
            if len(values) else np.nan
        ),
        "target_mean": (
            float(np.mean(values))
            if len(values) else np.nan
        ),
        "target_SD": (
            float(np.std(values, ddof=1))
            if len(values) > 1 else np.nan
        ),
        "target_Q05": (
            float(np.quantile(values, 0.05))
            if len(values) else np.nan
        ),
        "target_Q95": (
            float(np.quantile(values, 0.95))
            if len(values) else np.nan
        ),
        "minimum_sample_size_met": (
            n_groups >= MIN_GROUPS
        ),
        "preferred_sample_size_met": (
            n_groups >= PREFERRED_GROUPS
        ),
        "sample_size_feasibility": feasibility,
        "training_ready": False
    }

    availability_rows.append(row)

    if subset.empty:
        continue

    endpoint_path = (
        ENDPOINT_DIR
        / f"{endpoint}_REGRESSION.csv"
    )

    subset = subset.sort_values(
        ["chemical_group", "inchikey"]
    )

    subset.to_csv(
        endpoint_path,
        index=False
    )

    endpoint_links = spectral_links[
        spectral_links["inchikey"].isin(
            subset["inchikey"]
        )
    ]

    link_path = (
        ENDPOINT_DIR
        / f"{endpoint}_SPECTRAL_LINKAGE.csv"
    )

    endpoint_links.to_csv(
        link_path,
        index=False
    )

    dataset_manifest.append({
        "endpoint": endpoint,
        "dataset_path": str(endpoint_path),
        "spectral_linkage_path": str(link_path),
        "independent_groups": n_groups,
        "unique_structures": n_structures,
        "experimental_spectra": n_spectra,
        "training_ready": False
    })

availability = pd.DataFrame(
    availability_rows
)

availability = availability.merge(
    unit_verification,
    on="endpoint",
    how="left",
    validate="one_to_one"
)

save_csv(
    availability,
    "19_ALL_REGRESSION_ENDPOINT_AVAILABILITY.csv"
)

save_csv(
    dataset_manifest,
    "20_REGRESSION_DATASET_MANIFEST.csv"
)

display_columns = [
    "endpoint",
    "paired_unique_structures",
    "paired_independent_chemical_groups",
    "paired_experimental_spectra",
    "conflicting_structures_excluded",
    "target_minimum",
    "target_maximum",
    "sample_size_feasibility"
]

log(
    availability[display_columns]
    .to_string(index=False)
)

# =============================================================================
# 17. AUDIT POSITIVE AND NEGATIVE ION MODE COVERAGE
# =============================================================================

section("ASSESSING ION MODE COVERAGE")

mode_col = find_column(
    target_spectra.columns,
    ["ion_mode", "ionmode", "polarity"]
)

ion_rows = []

if mode_col is not None:

    for endpoint in ENDPOINTS:

        subset = paired[
            paired["endpoint"] == endpoint
        ]

        endpoint_spectra = target_spectra[
            target_spectra["inchikey"].isin(
                subset["inchikey"]
            )
        ].copy()

        endpoint_spectra["normalized_ion_mode"] = (
            endpoint_spectra[mode_col]
            .astype(str)
            .str.strip()
            .str.upper()
        )

        for mode, group in endpoint_spectra.groupby(
            "normalized_ion_mode"
        ):

            ion_rows.append({
                "endpoint": endpoint,
                "ion_mode": mode,
                "experimental_spectra": len(group),
                "independent_chemical_groups": (
                    group["chemical_group"].nunique()
                )
            })

save_csv(
    ion_rows,
    "21_ENDPOINT_ION_MODE_COVERAGE.csv"
)

# =============================================================================
# 18. DIAGNOSTIC FIGURES
# =============================================================================

section("CREATING REGRESSION TARGET DIAGNOSTIC FIGURES")

import matplotlib.pyplot as plt

FIGURE_DIR = REPORT_DIR / "DIAGNOSTIC_FIGURES"
FIGURE_DIR.mkdir(exist_ok=True)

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
        "(scale pending final verification)"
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
        FIGURE_DIR / f"{endpoint}_TARGET_DISTRIBUTION.png",
        dpi=200,
        bbox_inches="tight"
    )

    plt.close(fig)

fig, ax = plt.subplots(
    figsize=(8, 4.8)
)

plot_data = availability.sort_values(
    "paired_independent_chemical_groups"
)

ax.barh(
    plot_data["endpoint"],
    plot_data["paired_independent_chemical_groups"],
    edgecolor="black"
)

ax.axvline(
    MIN_GROUPS,
    linestyle="--",
    label="Minimum sample-size criterion"
)

ax.axvline(
    PREFERRED_GROUPS,
    linestyle=":",
    label="Preferred sample-size criterion"
)

ax.set_xlabel(
    "Independent chemical groups"
)

ax.legend(
    fontsize=8
)

fig.tight_layout()

fig.savefig(
    FIGURE_DIR / "REGRESSION_ENDPOINT_AVAILABILITY.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

# =============================================================================
# 19. FINAL DATA INTEGRITY CHECKS
# =============================================================================

section("VERIFYING FINAL REGRESSION DATA INTEGRITY")

assert not paired.duplicated(
    subset=["endpoint", "inchikey"]
).any()

assert paired["inchikey"].isin(
    spectral_links["inchikey"]
).all()

assert np.isfinite(
    paired["target"]
).all()

assert paired["n_spectra"].gt(0).all()

assert not paired[
    "target_transformed_by_code"
].any()

assert not paired[
    "target_averaged_by_code"
].any()

assert len(availability) == 5

assert set(
    paired["selected_source_role"]
).issubset({
    "FINAL_MODEL_TRAINING_REFERENCE",
    "ORIGINAL_TRAIN_TEST_REFERENCE"
})

# Verify that each retained target is an actual original
# numerical value and not an aggregate introduced here.

original_lookup = primary[[
    "source_SHA256",
    "source_row",
    "endpoint",
    "inchikey",
    "target_original"
]].drop_duplicates()

check = paired.merge(
    original_lookup,
    left_on=[
        "selected_source_SHA256",
        "selected_source_row",
        "endpoint",
        "inchikey"
    ],
    right_on=[
        "source_SHA256",
        "source_row",
        "endpoint",
        "inchikey"
    ],
    how="left"
)

assert check["target_original"].notna().all()

assert np.allclose(
    check["target"],
    check["target_original"],
    atol=TARGET_TOLERANCE,
    rtol=0
)

log("Original numerical target preservation: VERIFIED")
log("Exact chemical-spectral linkage: VERIFIED")
log("Endpoint-structure uniqueness: VERIFIED")
log("Spectral peak-array integrity: VERIFIED")
log("No target averaging: VERIFIED")
log("No additional log transformation: VERIFIED")
log("All five endpoints investigated: VERIFIED")

# =============================================================================
# 20. FINAL SUMMARY
# =============================================================================

section("CODE 4 FINAL SUMMARY")

summary = {
    "run_id": RUN_ID,
    "original_repository": str(REPO),
    "source_files_inspected": len(source_files),
    "original_target_source_evidence_lines": len(evidence),
    "primary_reference_files": len(primary_files),
    "external_validation_reference_files": len(
        validation_files
    ),
    "raw_original_target_records": len(raw),
    "mapped_original_target_records": len(mapped),
    "primary_target_reference_records": len(primary),
    "external_validation_reference_records": len(validation),
    "consistent_original_endpoint_structure_targets": len(
        consolidated
    ),
    "conflicting_exact_structure_targets_excluded": len(
        conflict_table
    ),
    "available_MS2Tox_spectra": len(target_spectra),
    "available_MS2Tox_chemical_groups": int(
        target_spectra["chemical_group"].nunique()
    ),
    "paired_endpoint_structure_records": len(paired),
    "paired_unique_structures": int(
        paired["inchikey"].nunique()
    ),
    "paired_unique_chemical_groups": int(
        paired["chemical_group"].nunique()
    ),
    "paired_unique_experimental_spectra": int(
        spectral_links.loc[
            spectral_links["inchikey"].isin(
                paired["inchikey"]
            ),
            "spectrum_id"
        ].nunique()
    ),
    "endpoints_evaluated": len(availability),
    "endpoints_with_any_paired_targets": int(
        availability[
            "paired_independent_chemical_groups"
        ].gt(0).sum()
    ),
    "endpoints_meeting_minimum_sample_size": int(
        availability[
            "minimum_sample_size_met"
        ].sum()
    ),
    "endpoints_meeting_preferred_sample_size": int(
        availability[
            "preferred_sample_size_met"
        ].sum()
    ),
    "endpoints_with_numerical_log10_mM_support": int(
        unit_verification[
            "log10_mM_numerically_supported"
        ].sum()
    ),
    "final_experimental_target_units_verified": False,
    "experimental_endpoint_documentation_review_completed": False,
    "external_validation_independence_verified": False,
    "predicted_toxicity_used_as_target": False,
    "target_averaging_performed": False,
    "target_log_transformation_performed": False,
    "new_database_downloads": False,
    "SIRIUS_processing_performed": False,
    "model_training_performed": False,
    "paired_dataset_integrity_verified": True,
    "training_ready": False,
    "runtime_minutes": round(
        (time.time() - START) / 60,
        2
    )
}

summary_file = save_json(
    summary,
    "22_FINAL_CODE_04_SUMMARY.json"
)

save_csv(
    [
        {
            "parameter": key,
            "value": value
        }
        for key, value in summary.items()
    ],
    "22_FINAL_CODE_04_SUMMARY.csv"
)

for key, value in summary.items():

    log(f"{key}: {value}")

# =============================================================================
# 21. SAVE CONFIGURATION FOR NEXT CODE
# =============================================================================

configuration = {
    "run_id": RUN_ID,
    "development_directory": str(ROOT),
    "report_directory": str(REPORT_DIR),
    "toxicity_directory": str(TOXICITY_DIR),
    "paired_directory": str(PAIRED_DIR),
    "endpoint_dataset_directory": str(ENDPOINT_DIR),
    "original_repository": str(REPO),
    "original_toxicity_candidate_file": str(
        CANDIDATE_FILE
    ),
    "original_chemical_pool": str(
        CHEMICAL_POOL_FILE
    ),
    "shared_spectral_metadata": str(
        METADATA_FILE
    ),
    "shared_spectral_peak_arrays": str(
        PEAK_FILE
    ),
    "original_experimental_target_records": str(
        TOXICITY_DIR
        / "ORIGINAL_EXPERIMENTAL_TARGET_RECORDS.csv"
    ),
    "consolidated_regression_targets": str(
        TOXICITY_DIR
        / "CONSOLIDATED_ORIGINAL_REGRESSION_TARGETS.csv"
    ),
    "paired_regression_targets": str(
        PAIRED_DIR
        / "PAIRED_EXPERIMENTAL_REGRESSION_TARGETS.csv"
    ),
    "spectrum_chemical_linkage": str(
        PAIRED_DIR
        / "SPECTRUM_CHEMICAL_LINKAGE.csv"
    ),
    "endpoint_availability": str(
        REPORT_DIR
        / "19_ALL_REGRESSION_ENDPOINT_AVAILABILITY.csv"
    ),
    "unit_verification": str(
        REPORT_DIR
        / "11_ENDPOINT_UNIT_VERIFICATION_STATUS.csv"
    ),
    "original_target_definition_evidence": str(
        REPORT_DIR
        / "04_ORIGINAL_TARGET_DEFINITION_SOURCE_EVIDENCE.csv"
    ),
    "dataset_manifest": str(
        REPORT_DIR
        / "20_REGRESSION_DATASET_MANIFEST.csv"
    ),
    "final_summary": str(summary_file),
    "training_ready": False
}

save_json(
    configuration,
    "23_CODE_04_CONFIGURATION.json"
)

save_json(
    configuration,
    "LATEST_CODE_04_CONFIGURATION.json",
    INVENTORY
)

save_json(
    summary,
    "LATEST_CODE_04_SUMMARY.json",
    INVENTORY
)

# =============================================================================
# 22. PACKAGE RESULTS
# =============================================================================

section("PACKAGING CODE 4 RESULTS")

RESULTS_ZIP = LOCAL / "CODE_04_RESULTS.zip"

log(f"Reports: {REPORT_DIR}")
log(f"Experimental targets: {TOXICITY_DIR}")
log(f"Paired datasets: {PAIRED_DIR}")
log(f"Endpoint datasets: {ENDPOINT_DIR}")

if summary[
    "endpoints_meeting_minimum_sample_size"
] > 0:

    log(
        "\nSTATUS: PAIRED REGRESSION DATASETS CONSTRUCTED"
    )

    log(
        "Final experimental unit and endpoint "
        "documentation review remains required."
    )

else:

    log(
        "\nSTATUS: REGRESSION DATASET SIZE "
        "REQUIRES FURTHER ASSESSMENT"
    )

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
    / f"CODE_04_RESULTS_{RUN_ID}.zip"
)

shutil.copy2(
    RESULTS_ZIP,
    PERSISTENT_ZIP
)

assert sha256(RESULTS_ZIP) == sha256(PERSISTENT_ZIP)

print("\n" + "=" * 85)
print("CODE 4 COMPLETED")
print("=" * 85)

print("\nMost important results:")

print(
    availability[display_columns]
    .to_string(index=False)
)

print(f"\nResults ZIP: {RESULTS_ZIP}")
print(f"Google Drive copy: {PERSISTENT_ZIP}")

# =============================================================================
# 23. OPTIONAL REPORT DOWNLOAD
# =============================================================================

# All outputs are already permanently saved in Google Drive.
#
# Set True only if you want to download the report ZIP
# to your computer.

DOWNLOAD_REPORTS = False

if DOWNLOAD_REPORTS:

    from google.colab import files

    files.download(str(RESULTS_ZIP))

else:

    print(
        "\nAutomatic browser download disabled."
    )

    print(
        "All reports and modeling datasets "
        "are saved in Google Drive."
    )
