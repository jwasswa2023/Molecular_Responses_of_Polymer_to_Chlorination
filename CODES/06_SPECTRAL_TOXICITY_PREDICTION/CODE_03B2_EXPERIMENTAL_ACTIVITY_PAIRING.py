
# =============================================================================
# CODE 3B-2
# FULL EXPERIMENTAL ACTIVITY EXTRACTION AND SPECTRAL PAIRING
# =============================================================================
#
# Primary dataset: EPA multi-concentration activity (mc_hitc)
# Secondary dataset: EPA single-concentration activity (sc_hitc)
#
# 1 = Active
# 0 = Inactive
# Missing = Excluded
#
# No new thresholds
# No new database downloads
# No SIRIUS
# No model training
# No modification of previous datasets
#
# EPA labels are NOT assumed to reproduce MLinvitroTox hitcall_c.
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
import openpyxl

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

EPA_DIR = (
    ROOT
    / "01_EXPERIMENTAL_TOXICITY_DATA"
    / "MLinvitroTox"
    / "EPA_INVITRODB_V4_1"
)

REPORT_DIR = (
    INVENTORY
    / "CODE_03B2_EXPERIMENTAL_ACTIVITY_PAIRING"
    / RUN_ID
)

ACTIVITY_DIR = (
    ROOT
    / "01_EXPERIMENTAL_TOXICITY_DATA"
    / "MLinvitroTox"
    / "CODE_03B2"
    / RUN_ID
)

PAIRED_DIR = (
    ROOT
    / "06_SPECTRAL_VALIDATION"
    / "MLinvitroTox"
    / "CODE_03B2"
    / RUN_ID
)

ASSAY_DIR = PAIRED_DIR / "ASSAY_DATASETS"

LOCAL_DIR = Path("/content/EPA_CODE_03B2") / RUN_ID

for directory in [
    REPORT_DIR,
    ACTIVITY_DIR,
    PAIRED_DIR,
    ASSAY_DIR,
    LOCAL_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)

LOG_FILE = REPORT_DIR / "CODE_03B2_EXECUTION_LOG.txt"

EPA_DOI = "10.23645/epacomptox.6062623.v11"

WORKBOOK_NAME = "varmat_invitrodb_v4_1_08APR2024.xlsx"

ACTIVITY_SHEETS = ["mc_hitc", "sc_hitc"]

# Proposed sample-size screening criteria.
# These are not guarantees of model performance.

MIN_GROUPS = 100
MIN_ACTIVE = 20
MIN_INACTIVE = 20

PREFERRED_GROUPS = 300
PREFERRED_ACTIVE = 50
PREFERRED_INACTIVE = 50

# Export all assays with at least one valid paired label.
EXPORT_INDIVIDUAL_ASSAYS = True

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


def save_csv(data, filename, directory=REPORT_DIR):

    path = directory / filename

    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)

    data.to_csv(path, index=False)

    return path


def save_json(data, filename, directory=REPORT_DIR):

    path = directory / filename

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)

    return path


def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024), b""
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


def normalize_aeid(value):

    try:

        x = float(value)

        if np.isfinite(x) and x.is_integer() and x > 0:
            return int(x)

    except (TypeError, ValueError, OverflowError):
        pass

    return None


def normalize_name(value):

    if pd.isna(value):
        return None

    text = str(value).strip()

    return text if text else None


def binary_value(value):

    # Accept only explicit binary numeric values.
    # Do not convert missing or intermediate values.

    if value is None:
        return None

    if isinstance(value, (bool, np.bool_)):
        return None

    try:

        x = float(value)

        if np.isfinite(x) and x in (0.0, 1.0):
            return int(x)

    except (TypeError, ValueError, OverflowError):
        pass

    return None


def require_file(path):

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    log(
        f"VERIFIED: {path.name} "
        f"({path.stat().st_size / 1e6:.3f} MB)"
    )

    return path


section("CODE 3B-2: FULL EXPERIMENTAL ACTIVITY EXTRACTION")

log(f"Run ID: {RUN_ID}")
log(f"Development directory: {ROOT}")
log(f"EPA DOI: {EPA_DOI}")
log(f"Primary activity source: mc_hitc")
log(f"Secondary activity source: sc_hitc")

# =============================================================================
# 3. LOCATE VERIFIED PREVIOUS OUTPUTS
# =============================================================================

section("LOCATING EXISTING DATA")

CONFIG03 = require_file(
    INVENTORY / "LATEST_CODE_03_CONFIGURATION.json"
)

CONFIG03B = require_file(
    INVENTORY / "LATEST_CODE_03B_CONFIGURATION.json"
)

with open(CONFIG03, encoding="utf-8") as f:
    config03 = json.load(f)

with open(CONFIG03B, encoding="utf-8") as f:
    config03b = json.load(f)

MEMBERSHIP_FILE = require_file(
    config03["original_assay_membership"]
)

ASSAY_FILE = require_file(
    config03["original_assay_metadata"]
)

IDENTITY_FILE = require_file(
    Path(config03b["activity_directory"])
    / "RESOLVED_ORIGINAL_CHEMICAL_IDENTITIES.csv"
)

SPECTRAL_METADATA_FILE = require_file(
    config03b["spectral_metadata"]
)

SPECTRAL_PEAK_FILE = require_file(
    config03b["spectral_peak_arrays"]
)

workbook_matches = sorted(
    EPA_DIR.rglob(WORKBOOK_NAME)
)

if not workbook_matches:

    raise FileNotFoundError(
        f"EPA workbook not found: {WORKBOOK_NAME}"
    )

if len(workbook_matches) > 1:

    hashes = {
        sha256(p)
        for p in workbook_matches
    }

    if len(hashes) > 1:

        raise RuntimeError(
            "Multiple nonidentical EPA workbook copies found."
        )

WORKBOOK_SOURCE = workbook_matches[0]

WORKBOOK_LOCAL = LOCAL_DIR / WORKBOOK_NAME

shutil.copy2(
    WORKBOOK_SOURCE,
    WORKBOOK_LOCAL
)

WORKBOOK_HASH = sha256(WORKBOOK_SOURCE)

if sha256(WORKBOOK_LOCAL) != WORKBOOK_HASH:

    raise RuntimeError(
        "EPA workbook copy verification failed."
    )

log(f"EPA workbook: {WORKBOOK_SOURCE}")
log(f"Workbook SHA256: {WORKBOOK_HASH}")
log("Workbook copy: VERIFIED")

# =============================================================================
# 4. RECOVER ORIGINAL ASSAY-CHEMICAL MEMBERSHIP
# =============================================================================

section("RECOVERING ORIGINAL CHEMICAL-ASSAY MEMBERSHIP")

membership_raw = pd.read_csv(
    MEMBERSHIP_FILE,
    low_memory=False
)

sid_col = find_column(
    membership_raw.columns,
    ["DTXSID", "dsstox_substance_id"]
)

aid_col = find_column(
    membership_raw.columns,
    ["aeid", "assay_id", "_source_assay_id"]
)

if sid_col is None or aid_col is None:

    raise RuntimeError(
        f"Unexpected membership schema: "
        f"{membership_raw.columns.tolist()}"
    )

membership = pd.DataFrame({
    "DTXSID": membership_raw[sid_col].map(normalize_sid),
    "aeid": membership_raw[aid_col].map(normalize_aeid)
})

membership = (
    membership
    .dropna()
    .drop_duplicates()
    .reset_index(drop=True)
)

membership["aeid"] = membership["aeid"].astype(int)

TARGET_SIDS = set(membership["DTXSID"])
TARGET_ASSAYS = set(membership["aeid"])

MEMBERSHIP_PAIRS = set(
    zip(
        membership["DTXSID"],
        membership["aeid"]
    )
)

log(f"Original chemicals: {len(TARGET_SIDS):,}")
log(f"Original assays: {len(TARGET_ASSAYS):,}")
log(f"Chemical-assay memberships: {len(membership):,}")

# Fail closed if an unexpected study population is loaded.

assert len(TARGET_SIDS) == 5844, (
    "Unexpected original chemical population."
)

assert len(TARGET_ASSAYS) == 490, (
    "Unexpected original assay population."
)

assert len(membership) == 621027, (
    "Unexpected original membership count."
)

# =============================================================================
# 5. BUILD EXACT ASSAY ENDPOINT NAME MAPPING
# =============================================================================

section("BUILDING EXACT ASSAY ENDPOINT NAME MAPPING")

assay_raw = pd.read_csv(
    ASSAY_FILE,
    low_memory=False
)

log(f"Assay metadata columns: {assay_raw.columns.tolist()}")

# IMPORTANT:
# Use endpoint name (aenm), not the broader assay_name field.

meta_aid = find_column(
    assay_raw.columns,
    ["aeid", "assay_endpoint_id"]
)

meta_name = find_column(
    assay_raw.columns,
    ["aenm", "assay_component_endpoint_name"]
)

if meta_aid is None or meta_name is None:

    raise RuntimeError(
        "Cannot identify exact assay endpoint names."
    )

assay_map = pd.DataFrame({
    "aeid": assay_raw[meta_aid].map(normalize_aeid),
    "aenm": assay_raw[meta_name].map(normalize_name)
})

assay_map = (
    assay_map
    .dropna()
    .drop_duplicates()
)

assay_map["aeid"] = assay_map["aeid"].astype(int)

assay_map = assay_map[
    assay_map["aeid"].isin(TARGET_ASSAYS)
].copy()

# Exclude ambiguous mappings in both directions.

ambiguous_ids = set(
    assay_map.groupby("aeid")["aenm"]
    .nunique()
    .loc[lambda x: x > 1]
    .index
)

ambiguous_names = set(
    assay_map.groupby("aenm")["aeid"]
    .nunique()
    .loc[lambda x: x > 1]
    .index
)

assay_mapping_conflicts = assay_map[
    assay_map["aeid"].isin(ambiguous_ids)
    | assay_map["aenm"].isin(ambiguous_names)
]

assay_map = assay_map[
    ~assay_map["aeid"].isin(ambiguous_ids)
    & ~assay_map["aenm"].isin(ambiguous_names)
].copy()

NAME_TO_AEID = dict(
    zip(assay_map["aenm"], assay_map["aeid"])
)

AEID_TO_NAME = dict(
    zip(assay_map["aeid"], assay_map["aenm"])
)

log(f"Exact assay endpoint mappings: {len(assay_map):,}")
log(f"Ambiguous AEIDs: {len(ambiguous_ids):,}")
log(f"Ambiguous endpoint names: {len(ambiguous_names):,}")

save_csv(
    assay_map,
    "01_EXACT_ASSAY_ENDPOINT_MAPPING.csv"
)

save_csv(
    assay_mapping_conflicts,
    "02_ASSAY_MAPPING_CONFLICTS.csv"
)

# =============================================================================
# 6. RECOVER VERIFIED CHEMICAL IDENTITIES
# =============================================================================

section("RECOVERING VERIFIED CHEMICAL IDENTITIES")

identity_raw = pd.read_csv(
    IDENTITY_FILE,
    low_memory=False
)

id_sid = find_column(
    identity_raw.columns,
    ["DTXSID", "dsstox_substance_id"]
)

id_key = find_column(
    identity_raw.columns,
    ["inchikey", "full_inchikey"]
)

if id_sid is None or id_key is None:

    raise RuntimeError(
        f"Unexpected identity schema: "
        f"{identity_raw.columns.tolist()}"
    )

identity = pd.DataFrame({
    "DTXSID": identity_raw[id_sid].map(normalize_sid),
    "inchikey": identity_raw[id_key].map(normalize_key)
})

identity = (
    identity
    .dropna()
    .drop_duplicates()
)

identity = identity[
    identity["DTXSID"].isin(TARGET_SIDS)
].copy()

identity_counts = (
    identity.groupby("DTXSID")["inchikey"]
    .nunique()
)

identity_conflict_sids = set(
    identity_counts[identity_counts > 1].index
)

identity_conflicts = identity[
    identity["DTXSID"].isin(identity_conflict_sids)
]

identity = identity[
    ~identity["DTXSID"].isin(identity_conflict_sids)
].copy()

identity["chemical_group"] = (
    identity["inchikey"].str.split("-").str[0]
)

log(f"Mapped DTXSIDs: {identity['DTXSID'].nunique():,}")
log(f"Unique structures: {identity['inchikey'].nunique():,}")
log(f"Conflicting DTXSIDs: {len(identity_conflict_sids):,}")

save_csv(
    identity_conflicts,
    "03_CHEMICAL_IDENTITY_CONFLICTS.csv"
)

# =============================================================================
# 7. VERIFY EXISTING SPECTRAL DATABASE
# =============================================================================

section("VERIFYING EXISTING EXPERIMENTAL MS/MS DATABASE")

spectra = pd.read_csv(
    SPECTRAL_METADATA_FILE,
    low_memory=False
)

spec_key = find_column(
    spectra.columns,
    [
        "inchikey",
        "full_inchikey",
        "standard_inchikey",
        "calculated_inchikey"
    ]
)

spec_id = find_column(
    spectra.columns,
    [
        "spectrum_id",
        "spectral_id",
        "accession",
        "record_accession"
    ]
)

if spec_key is None or spec_id is None:

    raise RuntimeError(
        f"Unexpected spectral metadata schema: "
        f"{spectra.columns.tolist()}"
    )

spectra["inchikey"] = spectra[spec_key].map(normalize_key)

spectra["spectrum_id"] = (
    spectra[spec_id].astype(str).str.strip()
)

if spectra["inchikey"].isna().any():

    raise RuntimeError(
        "Invalid chemical identifiers in verified spectral metadata."
    )

if spectra["spectrum_id"].duplicated().any():

    raise RuntimeError(
        "Duplicate spectrum identifiers detected."
    )

spectra["chemical_group"] = (
    spectra["inchikey"].str.split("-").str[0]
)

# Verify spectral arrays and recover their exact indexing.

with np.load(
    SPECTRAL_PEAK_FILE,
    allow_pickle=False
) as npz:

    required_arrays = {
        "mz",
        "intensity",
        "offsets",
        "spectrum_ids"
    }

    if not required_arrays.issubset(npz.files):

        raise RuntimeError(
            f"Missing spectral arrays. Found: {npz.files}"
        )

    mz = npz["mz"]
    intensity = npz["intensity"]
    offsets = npz["offsets"]

    array_ids = npz["spectrum_ids"].astype(str)

    assert len(mz) == len(intensity)

    assert len(offsets) == len(array_ids) + 1

    assert offsets[0] == 0

    assert offsets[-1] == len(mz)

    assert np.all(np.diff(offsets) >= 0)

    assert len(set(array_ids)) == len(array_ids)

    assert set(array_ids) == set(spectra["spectrum_id"])

    array_index = {
        spectrum_id: index
        for index, spectrum_id in enumerate(array_ids)
    }

    log(f"Shared spectral records: {len(array_ids):,}")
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

SPECTRAL_SIDS = set(spectral_identity["DTXSID"])

spectral_membership = membership[
    membership["DTXSID"].isin(SPECTRAL_SIDS)
].copy()

log(f"MLinvitroTox spectra: {len(target_spectra):,}")

log(
    f"Unique spectral structures: "
    f"{target_spectra['inchikey'].nunique():,}"
)

log(
    f"Independent spectral groups: "
    f"{target_spectra['chemical_group'].nunique():,}"
)

log(f"Spectrally supported DTXSIDs: {len(SPECTRAL_SIDS):,}")

log(
    f"Spectrally supported assay memberships: "
    f"{len(spectral_membership):,}"
)

assert len(target_spectra) == 31395

assert target_spectra["inchikey"].nunique() == 2348

assert target_spectra["chemical_group"].nunique() == 2330

assert len(SPECTRAL_SIDS) == 2509

assert len(spectral_membership) == 337746

save_csv(
    spectral_identity,
    "04_SPECTRALLY_SUPPORTED_CHEMICAL_IDENTITIES.csv"
)

save_csv(
    target_spectra,
    "SPECTRAL_METADATA.csv",
    PAIRED_DIR
)

# =============================================================================
# 8. OPEN EPA ACTIVITY WORKBOOK
# =============================================================================

section("OPENING EPA ACTIVITY WORKBOOK")

wb = openpyxl.load_workbook(
    WORKBOOK_LOCAL,
    read_only=True,
    data_only=True,
    keep_links=False
)

for sheet in ACTIVITY_SHEETS:

    if sheet not in wb.sheetnames:

        raise RuntimeError(
            f"Required worksheet missing: {sheet}"
        )

log(f"Workbook sheets: {wb.sheetnames}")

# =============================================================================
# 9. EXTRACT COMPLETE ACTIVITY MATRICES
# =============================================================================

section("EXTRACTING COMPLETE EPA BINARY ACTIVITY MATRICES")

activity_frames = []

sheet_summaries = []

matched_header_rows = []

unmatched_assay_rows = []

unexpected_value_rows = []

for sheet_name in ACTIVITY_SHEETS:

    section(f"PROCESSING WORKSHEET: {sheet_name}")

    ws = wb[sheet_name]

    rows = ws.iter_rows(values_only=True)

    header = list(next(rows))

    sid_index = None

    for index, value in enumerate(header):

        if normalize_column(value) in {
            "dtxsid",
            "dsstoxsubstanceid"
        }:

            sid_index = index
            break

    if sid_index is None:

        raise RuntimeError(
            f"No DTXSID column in {sheet_name}"
        )

    header_counts = Counter(
        normalize_name(v)
        for v in header
        if v is not None
    )

    assay_columns = {}

    for index, value in enumerate(header):

        name = normalize_name(value)

        if name not in NAME_TO_AEID:
            continue

        if header_counts[name] != 1:

            raise RuntimeError(
                f"Duplicate matched assay header: {name}"
            )

        aid = NAME_TO_AEID[name]

        assay_columns[index] = aid

        matched_header_rows.append({
            "activity_source": sheet_name,
            "excel_column": index + 1,
            "aeid": aid,
            "aenm": name
        })

    matched_assays = set(assay_columns.values())

    missing_assays = TARGET_ASSAYS - matched_assays

    for aid in sorted(missing_assays):

        unmatched_assay_rows.append({
            "activity_source": sheet_name,
            "aeid": aid,
            "aenm": AEID_TO_NAME.get(aid, ""),
            "reason": "No unambiguous exact endpoint header"
        })

    log(f"Worksheet dimensions: {ws.max_row} x {ws.max_column}")

    log(f"Exact matched assays: {len(matched_assays):,}")

    log(f"Unmatched original assays: {len(missing_assays):,}")

    # Use the exact observed endpoint names.
    # Never infer assay identities from column positions.

    records = []

    counts = Counter()

    workbook_sids = set()

    target_sids_found = set()

    spectral_sids_found = set()

    sid_occurrences = Counter()

    for row_number, row in enumerate(rows, start=2):

        counts["rows_scanned"] += 1

        if sid_index >= len(row):
            continue

        sid = normalize_sid(row[sid_index])

        if sid is None:

            counts["invalid_DTXSID_rows"] += 1
            continue

        workbook_sids.add(sid)

        sid_occurrences[sid] += 1

        if sid not in TARGET_SIDS:
            continue

        target_sids_found.add(sid)

        counts["target_chemical_rows"] += 1

        if sid in SPECTRAL_SIDS:
            spectral_sids_found.add(sid)

        for column_index, aid in assay_columns.items():

            # Preserve the original MLinvitroTox
            # chemical-assay membership.

            if (sid, aid) not in MEMBERSHIP_PAIRS:
                continue

            counts["original_membership_cells"] += 1

            value = (
                row[column_index]
                if column_index < len(row)
                else None
            )

            if value is None or str(value).strip() == "":

                counts["missing_cells"] += 1
                continue

            label = binary_value(value)

            if label is None:

                counts["unexpected_nonbinary_cells"] += 1

                unexpected_value_rows.append({
                    "activity_source": sheet_name,
                    "DTXSID": sid,
                    "aeid": aid,
                    "excel_row": row_number,
                    "excel_column": column_index + 1,
                    "raw_value": str(value)
                })

                continue

            counts[
                "active_cells"
                if label == 1
                else "inactive_cells"
            ] += 1

            records.append((
                sheet_name,
                sid,
                aid,
                label,
                row_number,
                column_index + 1
            ))

        if counts["rows_scanned"] % 1000 == 0:

            log(
                f"  Rows scanned: "
                f"{counts['rows_scanned']:,} | "
                f"Binary labels: {len(records):,}"
            )

    frame = pd.DataFrame(
        records,
        columns=[
            "activity_source",
            "DTXSID",
            "aeid",
            "binary_label",
            "excel_row",
            "excel_column"
        ]
    )

    frame["aenm"] = frame["aeid"].map(AEID_TO_NAME)

    frame["has_experimental_spectrum"] = (
        frame["DTXSID"].isin(SPECTRAL_SIDS)
    )

    frame["source_workbook"] = WORKBOOK_NAME

    frame["source_DOI"] = EPA_DOI

    activity_frames.append(frame)

    duplicate_sids = {
        sid: count
        for sid, count in sid_occurrences.items()
        if count > 1
    }

    save_csv(
        [
            {"DTXSID": sid, "occurrences": count}
            for sid, count in duplicate_sids.items()
        ],
        f"05_DUPLICATE_DTXSID_ROWS_{sheet_name}.csv"
    )

    summary = {
        "activity_source": sheet_name,
        "matched_assays": len(matched_assays),
        "unmatched_assays": len(missing_assays),
        "workbook_unique_DTXSIDs": len(workbook_sids),
        "original_target_DTXSIDs_found": len(target_sids_found),
        "spectral_DTXSIDs_found": len(spectral_sids_found),
        "duplicate_DTXSIDs": len(duplicate_sids),
        "extracted_binary_records": len(frame),
        **dict(counts)
    }

    sheet_summaries.append(summary)

    log("\nWorksheet extraction summary:")

    for key, value in summary.items():
        log(f"{key}: {value}")

wb.close()

save_csv(
    sheet_summaries,
    "06_ACTIVITY_WORKSHEET_EXTRACTION_SUMMARY.csv"
)

save_csv(
    matched_header_rows,
    "07_MATCHED_ASSAY_HEADERS.csv"
)

save_csv(
    unmatched_assay_rows,
    "08_UNMATCHED_ASSAYS.csv"
)

save_csv(
    unexpected_value_rows,
    "09_UNEXPECTED_NONBINARY_VALUES.csv"
)

# =============================================================================
# 10. CONSOLIDATE EXTRACTED EXPERIMENTAL LABELS
# =============================================================================

section("CONSOLIDATING EXTRACTED EXPERIMENTAL LABELS")

activity = pd.concat(
    activity_frames,
    ignore_index=True
)

if activity.empty:

    raise RuntimeError(
        "No explicit EPA binary activity labels recovered."
    )

activity["aeid"] = activity["aeid"].astype(int)

activity["binary_label"] = (
    activity["binary_label"].astype(np.int8)
)

assert set(activity["binary_label"]).issubset({0, 1})

save_csv(
    activity,
    "ALL_EXTRACTED_EPA_ACTIVITY_RECORDS.csv",
    ACTIVITY_DIR
)

log(f"Total extracted binary records: {len(activity):,}")

log(
    activity.groupby(
        ["activity_source", "binary_label"]
    ).size().to_string()
)

# =============================================================================
# 11. RESOLVE REPEATED CHEMICAL-ASSAY LABELS
# =============================================================================

section("RESOLVING DUPLICATE AND CONFLICTING LABELS")

group_columns = [
    "activity_source",
    "DTXSID",
    "aeid"
]

label_summary = (
    activity.groupby(group_columns)
    .agg(
        unique_labels=("binary_label", "nunique"),
        binary_label=("binary_label", "first"),
        experimental_records=("binary_label", "size")
    )
    .reset_index()
)

label_conflicts = label_summary[
    label_summary["unique_labels"] > 1
].copy()

conflicting_records = activity.merge(
    label_conflicts[group_columns],
    on=group_columns,
    how="inner"
)

# Exclude pairs containing unexpected nonbinary observations,
# even if another duplicate row contains a valid binary call.

unexpected_df = pd.DataFrame(
    unexpected_value_rows,
    columns=[
        "activity_source",
        "DTXSID",
        "aeid",
        "excel_row",
        "excel_column",
        "raw_value"
    ]
)

unexpected_pairs = (
    unexpected_df[group_columns]
    .drop_duplicates()
    .assign(unexpected_observation=True)
)

consensus = label_summary[
    label_summary["unique_labels"] == 1
].copy()

consensus = consensus.merge(
    unexpected_pairs,
    on=group_columns,
    how="left"
)

consensus = consensus[
    consensus["unexpected_observation"].isna()
].drop(columns=["unexpected_observation"])

consensus["aenm"] = consensus["aeid"].map(AEID_TO_NAME)

consensus["label_provenance"] = (
    "EPA_invitroDB_v4.1_binary_summary"
)

consensus["original_MLinvitroTox_curation_reproduced"] = False

save_csv(
    conflicting_records,
    "10_CONFLICTING_DTXSID_ASSAY_LABELS.csv"
)

save_csv(
    consensus,
    "CONSISTENT_EPA_BINARY_ACTIVITY_LABELS.csv",
    ACTIVITY_DIR
)

log(f"Consistent chemical-assay labels: {len(consensus):,}")

log(
    f"Conflicting chemical-assay groups excluded: "
    f"{len(label_conflicts):,}"
)

# =============================================================================
# 12. PAIR ACTIVITY LABELS WITH EXPERIMENTAL SPECTRA
# =============================================================================

section("PAIRING EXPERIMENTAL ACTIVITY WITH MS/MS SPECTRA")

paired = consensus.merge(
    spectral_identity,
    on="DTXSID",
    how="inner",
    validate="many_to_one"
)

log(f"Spectrally paired chemical-assay records: {len(paired):,}")

# Detect different labels within the same connectivity group.
# Keep mc_hitc and sc_hitc entirely separate.

chemical_group_columns = [
    "activity_source",
    "aeid",
    "chemical_group"
]

group_label_counts = (
    paired.groupby(chemical_group_columns)["binary_label"]
    .nunique()
    .reset_index(name="unique_labels")
)

group_conflicts = group_label_counts[
    group_label_counts["unique_labels"] > 1
]

group_conflict_records = paired.merge(
    group_conflicts[chemical_group_columns],
    on=chemical_group_columns,
    how="inner"
)

save_csv(
    group_conflict_records,
    "11_CONFLICTING_CONNECTIVITY_GROUP_LABELS.csv"
)

paired = paired.merge(
    group_conflicts[chemical_group_columns]
    .assign(group_conflict=True),
    on=chemical_group_columns,
    how="left"
)

paired = paired[
    paired["group_conflict"].isna()
].drop(columns=["group_conflict"])

paired = paired.drop_duplicates(
    subset=[
        "activity_source",
        "aeid",
        "DTXSID",
        "inchikey"
    ]
).reset_index(drop=True)

paired["training_ready"] = False

save_csv(
    paired,
    "PAIRED_EXPERIMENTAL_CHEMICAL_ASSAY_LABELS.csv",
    PAIRED_DIR
)

log(
    f"Conflicting connectivity groups excluded: "
    f"{len(group_conflicts):,}"
)

log(f"Retained paired records: {len(paired):,}")

log(
    f"Retained independent chemical groups: "
    f"{paired['chemical_group'].nunique():,}"
)

# =============================================================================
# 13. BUILD REUSABLE SPECTRUM LINKAGE
# =============================================================================

section("BUILDING REUSABLE SPECTRUM LINKAGE")

spectral_links = target_spectra[[
    "spectrum_id",
    "peak_array_index",
    "inchikey",
    "chemical_group"
]].drop_duplicates()

save_csv(
    spectral_links,
    "SPECTRUM_CHEMICAL_LINKAGE.csv",
    PAIRED_DIR
)

spectrum_counts = (
    spectral_links.groupby("inchikey")["spectrum_id"]
    .nunique()
    .to_dict()
)

log(f"Reusable experimental spectra: {len(spectral_links):,}")

# No duplicated peak arrays are created.
#
# Every assay dataset can be joined to SPECTRUM_CHEMICAL_LINKAGE
# using full InChIKey.
#
# peak_array_index identifies the correct spectrum
# in the original shared NPZ file.

# =============================================================================
# 14. CREATE ONE LABEL PER EXACT STRUCTURE AND ASSAY
# =============================================================================

section("CONSTRUCTING STRUCTURE-LEVEL CLASSIFICATION DATA")

structure_columns = [
    "activity_source",
    "aeid",
    "aenm",
    "inchikey",
    "chemical_group"
]

structure_labels = (
    paired.groupby(structure_columns, dropna=False)
    .agg(
        binary_label=("binary_label", "first"),
        unique_labels=("binary_label", "nunique"),
        DTXSID_count=("DTXSID", "nunique"),
        DTXSIDs=(
            "DTXSID",
            lambda x: ";".join(sorted(set(x)))
        )
    )
    .reset_index()
)

assert structure_labels["unique_labels"].eq(1).all()

structure_labels = structure_labels.drop(
    columns=["unique_labels"]
)

structure_labels["n_spectra"] = (
    structure_labels["inchikey"]
    .map(spectrum_counts)
    .fillna(0)
    .astype(int)
)

structure_labels["training_ready"] = False

save_csv(
    structure_labels,
    "STRUCTURE_LEVEL_CLASSIFICATION_DATA.csv",
    PAIRED_DIR
)

log(f"Structure-assay records: {len(structure_labels):,}")

# =============================================================================
# 15. ASSESS ALL 490 ASSAYS
# =============================================================================

section("ASSESSING CLASSIFICATION FEASIBILITY")

potential = spectral_membership.merge(
    spectral_identity,
    on="DTXSID",
    how="inner"
)

potential_group_counts = (
    potential.groupby("aeid")["chemical_group"]
    .nunique()
    .to_dict()
)

original_counts = (
    membership.groupby("aeid")["DTXSID"]
    .nunique()
    .to_dict()
)

header_availability = {
    (
        row["activity_source"],
        row["aeid"]
    )
    for row in matched_header_rows
}

availability_rows = []

for source in ACTIVITY_SHEETS:

    source_data = structure_labels[
        structure_labels["activity_source"] == source
    ]

    for aid in sorted(TARGET_ASSAYS):

        subset = source_data[
            source_data["aeid"] == aid
        ].copy()

        independent_labels = subset[[
            "chemical_group",
            "binary_label"
        ]].drop_duplicates()

        n_groups = (
            independent_labels["chemical_group"].nunique()
        )

        n_active = independent_labels.loc[
            independent_labels["binary_label"] == 1,
            "chemical_group"
        ].nunique()

        n_inactive = independent_labels.loc[
            independent_labels["binary_label"] == 0,
            "chemical_group"
        ].nunique()

        assert n_active + n_inactive == n_groups

        n_structures = subset["inchikey"].nunique()

        n_spectra = int(
            subset["n_spectra"].sum()
        )

        min_feasible = (
            n_groups >= MIN_GROUPS
            and n_active >= MIN_ACTIVE
            and n_inactive >= MIN_INACTIVE
        )

        preferred_feasible = (
            n_groups >= PREFERRED_GROUPS
            and n_active >= PREFERRED_ACTIVE
            and n_inactive >= PREFERRED_INACTIVE
        )

        if preferred_feasible:

            feasibility = "PREFERRED"

        elif min_feasible:

            feasibility = "MINIMUM"

        elif n_active > 0 and n_inactive > 0:

            feasibility = "SMALL_OR_IMBALANCED"

        elif n_groups > 0:

            feasibility = "SINGLE_CLASS"

        else:

            feasibility = "NO_LABELS"

        available_groups = potential_group_counts.get(
            aid, 0
        )

        availability_rows.append({
            "activity_source": source,
            "aeid": aid,
            "aenm": AEID_TO_NAME.get(aid, ""),
            "exact_workbook_header_matched": (
                (source, aid) in header_availability
            ),
            "original_selected_DTXSIDs": (
                original_counts.get(aid, 0)
            ),
            "potential_spectral_chemical_groups": (
                available_groups
            ),
            "labeled_unique_structures": n_structures,
            "independent_chemical_groups": n_groups,
            "active_chemical_groups": n_active,
            "inactive_chemical_groups": n_inactive,
            "active_fraction": (
                n_active / n_groups
                if n_groups else np.nan
            ),
            "minority_class_groups": min(
                n_active,
                n_inactive
            ),
            "eligible_experimental_spectra": n_spectra,
            "label_coverage_fraction": (
                n_groups / available_groups
                if available_groups else np.nan
            ),
            "minimum_feasible": min_feasible,
            "preferred_feasible": preferred_feasible,
            "feasibility": feasibility,
            "training_ready": False
        })

availability = pd.DataFrame(availability_rows)

save_csv(
    availability,
    "12_ALL_ASSAY_CLASSIFICATION_AVAILABILITY.csv"
)

primary = availability[
    availability["activity_source"] == "mc_hitc"
].copy()

secondary = availability[
    availability["activity_source"] == "sc_hitc"
].copy()

save_csv(
    primary,
    "13_PRIMARY_MC_HITC_ASSAY_AVAILABILITY.csv"
)

save_csv(
    secondary,
    "14_SECONDARY_SC_HITC_ASSAY_AVAILABILITY.csv"
)

# =============================================================================
# 16. SELECT PRELIMINARILY FEASIBLE ASSAYS
# =============================================================================

section("IDENTIFYING PRELIMINARILY FEASIBLE ASSAYS")

primary_minimum = primary[
    primary["minimum_feasible"]
].sort_values(
    [
        "minority_class_groups",
        "independent_chemical_groups"
    ],
    ascending=False
)

primary_preferred = primary[
    primary["preferred_feasible"]
].sort_values(
    [
        "minority_class_groups",
        "independent_chemical_groups"
    ],
    ascending=False
)

secondary_minimum = secondary[
    secondary["minimum_feasible"]
].sort_values(
    [
        "minority_class_groups",
        "independent_chemical_groups"
    ],
    ascending=False
)

save_csv(
    primary_minimum,
    "15_PRIMARY_MINIMUM_FEASIBLE_ASSAYS.csv"
)

save_csv(
    primary_preferred,
    "16_PRIMARY_PREFERRED_FEASIBLE_ASSAYS.csv"
)

save_csv(
    secondary_minimum,
    "17_SECONDARY_MINIMUM_FEASIBLE_ASSAYS.csv"
)

log(
    f"Primary assays meeting minimum criteria: "
    f"{len(primary_minimum):,}"
)

log(
    f"Primary assays meeting preferred criteria: "
    f"{len(primary_preferred):,}"
)

log(
    f"Secondary assays meeting minimum criteria: "
    f"{len(secondary_minimum):,}"
)

display_columns = [
    "aeid",
    "aenm",
    "independent_chemical_groups",
    "active_chemical_groups",
    "inactive_chemical_groups",
    "eligible_experimental_spectra"
]

log("\nTOP 20 PRIMARY CLASSIFICATION ASSAYS:")

log(
    primary_minimum[display_columns]
    .head(20)
    .to_string(index=False)
)

# =============================================================================
# 17. EXPORT INDIVIDUAL ASSAY DATASETS
# =============================================================================

section("EXPORTING INDIVIDUAL ASSAY CLASSIFICATION DATASETS")

dataset_manifest = []

if EXPORT_INDIVIDUAL_ASSAYS:

    for source in ACTIVITY_SHEETS:

        source_dir = ASSAY_DIR / source

        source_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        source_data = structure_labels[
            structure_labels["activity_source"] == source
        ]

        for aid, subset in source_data.groupby("aeid"):

            subset = subset.sort_values(
                ["chemical_group", "inchikey"]
            )

            filename = f"AEID_{int(aid)}_CLASSIFICATION.csv"

            path = source_dir / filename

            subset.to_csv(path, index=False)

            stats = availability[
                (availability["activity_source"] == source)
                & (availability["aeid"] == aid)
            ].iloc[0]

            dataset_manifest.append({
                "activity_source": source,
                "aeid": int(aid),
                "aenm": AEID_TO_NAME.get(int(aid), ""),
                "dataset_path": str(path),
                "structure_rows": len(subset),
                "independent_chemical_groups": int(
                    stats["independent_chemical_groups"]
                ),
                "active_chemical_groups": int(
                    stats["active_chemical_groups"]
                ),
                "inactive_chemical_groups": int(
                    stats["inactive_chemical_groups"]
                ),
                "minimum_feasible": bool(
                    stats["minimum_feasible"]
                ),
                "preferred_feasible": bool(
                    stats["preferred_feasible"]
                ),
                "training_ready": False
            })

save_csv(
    dataset_manifest,
    "18_ASSAY_DATASET_MANIFEST.csv"
)

log(f"Individual assay datasets saved: {len(dataset_manifest):,}")

# =============================================================================
# 18. COMPARE MC AND SC ACTIVITY LABELS
# =============================================================================

section("COMPARING MULTI- AND SINGLE-CONCENTRATION LABELS")

mc = consensus[
    consensus["activity_source"] == "mc_hitc"
][[
    "DTXSID",
    "aeid",
    "binary_label"
]].rename(
    columns={"binary_label": "mc_label"}
)

sc = consensus[
    consensus["activity_source"] == "sc_hitc"
][[
    "DTXSID",
    "aeid",
    "binary_label"
]].rename(
    columns={"binary_label": "sc_label"}
)

comparison = mc.merge(
    sc,
    on=["DTXSID", "aeid"],
    how="inner",
    validate="one_to_one"
)

comparison["agreement"] = (
    comparison["mc_label"] == comparison["sc_label"]
)

save_csv(
    comparison,
    "19_MC_VS_SC_ACTIVITY_COMPARISON.csv"
)

comparison_agreement = (
    float(comparison["agreement"].mean())
    if len(comparison)
    else None
)

log(f"Comparable chemical-assay pairs: {len(comparison):,}")

log(f"Observed MC-SC agreement: {comparison_agreement}")

# MC and SC labels are NOT merged or substituted.
# Differences are retained for interpretation.

# =============================================================================
# 19. QUANTIFY MISSING SPECTRAL LABELS
# =============================================================================

section("QUANTIFYING MISSING SPECTRAL ACTIVITY LABELS")

missing_summaries = []

for source in ACTIVITY_SHEETS:

    available_pairs = paired.loc[
        paired["activity_source"] == source,
        ["DTXSID", "aeid"]
    ].drop_duplicates()

    coverage = spectral_membership.merge(
        available_pairs.assign(label_available=True),
        on=["DTXSID", "aeid"],
        how="left"
    )

    missing = coverage[
        coverage["label_available"].isna()
    ].drop(columns=["label_available"])

    save_csv(
        missing,
        f"20_MISSING_SPECTRAL_LABELS_{source}.csv"
    )

    missing_summaries.append({
        "activity_source": source,
        "potential_spectral_memberships": len(
            spectral_membership
        ),
        "paired_memberships": len(available_pairs),
        "missing_or_excluded_memberships": len(missing)
    })

save_csv(
    missing_summaries,
    "21_SPECTRAL_LABEL_COVERAGE_SUMMARY.csv"
)

# =============================================================================
# 20. VERIFY FINAL OUTPUT INTEGRITY
# =============================================================================

section("VERIFYING FINAL PAIRED DATA INTEGRITY")

assert set(
    structure_labels["binary_label"]
).issubset({0, 1})

assert structure_labels["inchikey"].isin(
    spectral_links["inchikey"]
).all()

assert structure_labels["n_spectra"].gt(0).all()

assert not structure_labels.duplicated(
    subset=[
        "activity_source",
        "aeid",
        "inchikey"
    ]
).any()

final_group_check = (
    structure_labels.groupby([
        "activity_source",
        "aeid",
        "chemical_group"
    ])["binary_label"].nunique()
)

assert final_group_check.le(1).all()

assert len(availability) == 980

assert len(primary) == 490

assert len(secondary) == 490

log("Binary activity values: VERIFIED")

log("Exact chemical-spectral linkage: VERIFIED")

log("Structure-level uniqueness: VERIFIED")

log("Chemical-group label consistency: VERIFIED")

log("All 490 original assays evaluated separately: VERIFIED")

# =============================================================================
# 21. FINAL SUMMARY
# =============================================================================

section("CODE 3B-2 FINAL SUMMARY")

source_summaries = {}

for source in ACTIVITY_SHEETS:

    a = activity[
        activity["activity_source"] == source
    ]

    c = consensus[
        consensus["activity_source"] == source
    ]

    p = paired[
        paired["activity_source"] == source
    ]

    s = structure_labels[
        structure_labels["activity_source"] == source
    ]

    v = availability[
        availability["activity_source"] == source
    ]

    source_summaries[source] = {
        "matched_original_assays": int(
            v["exact_workbook_header_matched"].sum()
        ),
        "extracted_binary_records": len(a),
        "consistent_chemical_assay_labels": len(c),
        "spectrally_paired_chemical_assay_labels": len(p),
        "structure_assay_records": len(s),
        "paired_unique_DTXSIDs": int(
            p["DTXSID"].nunique()
        ),
        "paired_unique_structures": int(
            s["inchikey"].nunique()
        ),
        "paired_independent_chemical_groups": int(
            s["chemical_group"].nunique()
        ),
        "paired_unique_experimental_spectra": int(
            spectral_links.loc[
                spectral_links["inchikey"].isin(
                    s["inchikey"]
                ),
                "spectrum_id"
            ].nunique()
        ),
        "assays_with_any_labels": int(
            v["independent_chemical_groups"].gt(0).sum()
        ),
        "assays_with_both_classes": int(
            (
                v["active_chemical_groups"].gt(0)
                & v["inactive_chemical_groups"].gt(0)
            ).sum()
        ),
        "assays_with_at_least_100_groups": int(
            v["independent_chemical_groups"].ge(100).sum()
        ),
        "assays_with_at_least_300_groups": int(
            v["independent_chemical_groups"].ge(300).sum()
        ),
        "assays_with_at_least_500_groups": int(
            v["independent_chemical_groups"].ge(500).sum()
        ),
        "minimum_feasible_assays": int(
            v["minimum_feasible"].sum()
        ),
        "preferred_feasible_assays": int(
            v["preferred_feasible"].sum()
        )
    }

    log(f"\nACTIVITY SOURCE: {source}")

    for key, value in source_summaries[source].items():

        log(f"  {key}: {value}")

summary = {
    "run_id": RUN_ID,
    "EPA_database_version": "4.1",
    "EPA_database_DOI": EPA_DOI,
    "source_workbook": WORKBOOK_NAME,
    "source_workbook_SHA256": WORKBOOK_HASH,
    "original_selected_DTXSIDs": len(TARGET_SIDS),
    "original_assays": len(TARGET_ASSAYS),
    "original_membership_records": len(membership),
    "available_experimental_spectra": len(target_spectra),
    "available_unique_structures": int(
        target_spectra["inchikey"].nunique()
    ),
    "available_independent_chemical_groups": int(
        target_spectra["chemical_group"].nunique()
    ),
    "total_extracted_binary_records": len(activity),
    "total_consistent_activity_labels": len(consensus),
    "total_paired_chemical_assay_labels": len(paired),
    "total_structure_assay_records": len(structure_labels),
    "conflicting_DTXSID_assay_groups": len(label_conflicts),
    "conflicting_connectivity_groups": len(group_conflicts),
    "unexpected_nonbinary_observations": len(
        unexpected_value_rows
    ),
    "individual_assay_datasets_saved": len(dataset_manifest),
    "MC_SC_comparable_pairs": len(comparison),
    "MC_SC_agreement": comparison_agreement,
    "primary_activity_source": "mc_hitc",
    "activity_source_summaries": source_summaries,
    "missing_values_assigned_inactive": False,
    "new_activity_thresholds_applied": False,
    "original_MLinvitroTox_hitcall_c_reproduced": False,
    "EPA_label_documentation_review_completed": False,
    "model_training_performed": False,
    "new_database_downloads": False,
    "SIRIUS_processing_performed": False,
    "paired_dataset_integrity_verified": True,
    "training_ready": False,
    "runtime_minutes": round(
        (time.time() - START_TIME) / 60,
        2
    )
}

summary_file = save_json(
    summary,
    "22_FINAL_CODE_03B2_SUMMARY.json"
)

flat_summary = []

for key, value in summary.items():

    if key == "activity_source_summaries":

        for source, values in value.items():

            for subkey, subvalue in values.items():

                flat_summary.append({
                    "parameter": f"{source}_{subkey}",
                    "value": subvalue
                })

    else:

        flat_summary.append({
            "parameter": key,
            "value": value
        })

save_csv(
    flat_summary,
    "22_FINAL_CODE_03B2_SUMMARY.csv"
)

log("\nOVERALL SUMMARY:")

for row in flat_summary:

    log(f"{row['parameter']}: {row['value']}")

# =============================================================================
# 22. SAVE CONFIGURATION FOR NEXT CODES
# =============================================================================

configuration = {
    "run_id": RUN_ID,
    "development_directory": str(ROOT),
    "report_directory": str(REPORT_DIR),
    "activity_directory": str(ACTIVITY_DIR),
    "paired_directory": str(PAIRED_DIR),
    "assay_dataset_directory": str(ASSAY_DIR),
    "source_workbook": str(WORKBOOK_SOURCE),
    "source_workbook_SHA256": WORKBOOK_HASH,
    "EPA_database_DOI": EPA_DOI,
    "original_assay_membership": str(MEMBERSHIP_FILE),
    "original_assay_metadata": str(ASSAY_FILE),
    "chemical_identity_file": str(IDENTITY_FILE),
    "original_shared_spectral_metadata": str(
        SPECTRAL_METADATA_FILE
    ),
    "shared_spectral_peak_arrays": str(
        SPECTRAL_PEAK_FILE
    ),
    "extracted_activity_records": str(
        ACTIVITY_DIR
        / "ALL_EXTRACTED_EPA_ACTIVITY_RECORDS.csv"
    ),
    "consistent_binary_labels": str(
        ACTIVITY_DIR
        / "CONSISTENT_EPA_BINARY_ACTIVITY_LABELS.csv"
    ),
    "paired_chemical_assay_labels": str(
        PAIRED_DIR
        / "PAIRED_EXPERIMENTAL_CHEMICAL_ASSAY_LABELS.csv"
    ),
    "structure_level_classification_data": str(
        PAIRED_DIR
        / "STRUCTURE_LEVEL_CLASSIFICATION_DATA.csv"
    ),
    "spectrum_chemical_linkage": str(
        PAIRED_DIR
        / "SPECTRUM_CHEMICAL_LINKAGE.csv"
    ),
    "assay_availability": str(
        REPORT_DIR
        / "12_ALL_ASSAY_CLASSIFICATION_AVAILABILITY.csv"
    ),
    "primary_preferred_assays": str(
        REPORT_DIR
        / "16_PRIMARY_PREFERRED_FEASIBLE_ASSAYS.csv"
    ),
    "assay_dataset_manifest": str(
        REPORT_DIR
        / "18_ASSAY_DATASET_MANIFEST.csv"
    ),
    "final_summary": str(summary_file),
    "training_ready": False
}

save_json(
    configuration,
    "23_CODE_03B2_CONFIGURATION.json"
)

save_json(
    configuration,
    "LATEST_CODE_03B2_CONFIGURATION.json",
    INVENTORY
)

save_json(
    summary,
    "LATEST_CODE_03B2_SUMMARY.json",
    INVENTORY
)

# =============================================================================
# 23. CREATE COMPACT RESULTS ZIP
# =============================================================================

section("PREPARING RESULTS PACKAGE")

RESULTS_ZIP = LOCAL_DIR / "CODE_03B2_RESULTS.zip"

log(f"Reports: {REPORT_DIR}")
log(f"Experimental labels: {ACTIVITY_DIR}")
log(f"Paired datasets: {PAIRED_DIR}")
log(f"Individual assay datasets: {ASSAY_DIR}")

if source_summaries["mc_hitc"]["minimum_feasible_assays"] > 0:

    log(
        "\nSTATUS: EXPERIMENTAL CLASSIFICATION "
        "DATASETS SUCCESSFULLY CONSTRUCTED"
    )

    log(
        "Sample-size feasibility established for "
        "at least one primary assay."
    )

else:

    log(
        "\nSTATUS: LABELS RECOVERED, BUT NO PRIMARY "
        "ASSAY MEETS MINIMUM SAMPLE CRITERIA"
    )

log("\nNo missing values assigned inactive.")
log("No new activity thresholds applied.")
log("No additional database downloads.")
log("No model training performed.")

log(f"\nResults ZIP: {RESULTS_ZIP}")

with zipfile.ZipFile(
    RESULTS_ZIP,
    "w",
    compression=zipfile.ZIP_DEFLATED
) as archive:

    for path in REPORT_DIR.iterdir():

        if path.is_file():

            archive.write(
                path,
                arcname=f"REPORTS/{path.name}"
            )

PERSISTENT_ZIP = (
    REPORT_DIR.parent
    / f"CODE_03B2_RESULTS_{RUN_ID}.zip"
)

shutil.copy2(
    RESULTS_ZIP,
    PERSISTENT_ZIP
)

assert sha256(RESULTS_ZIP) == sha256(PERSISTENT_ZIP)

print("\n" + "=" * 85)
print("CODE 3B-2 COMPLETED")
print("=" * 85)

print(f"Results ZIP: {RESULTS_ZIP}")
print(f"Google Drive copy: {PERSISTENT_ZIP}")

# Download the reports automatically.
# The larger modeling datasets remain in Google Drive.

from google.colab import files

files.download(str(RESULTS_ZIP))
