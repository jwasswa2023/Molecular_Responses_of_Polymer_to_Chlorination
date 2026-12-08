
# =============================================================================
# CODE 3B: EPA TOXCAST EXPERIMENTAL BIOACTIVITY LABEL RECOVERY
# =============================================================================
#
# PURPOSE
# -------
# 1. Recover original MLinvitroTox chemical-assay membership.
# 2. Reuse experimental spectra recovered in Code 3A-2.
# 3. Retrieve official EPA invitroDB v4.1 data.
# 4. Search for original curated hitcall_c labels.
# 5. Recover EPA experimental hitcalls separately.
# 6. Resolve chemical and assay identifiers.
# 7. Match experimental activity records to MS/MS spectra.
# 8. Assess assay-specific classification feasibility.
#
# IMPORTANT
# ---------
# Original curated labels and EPA hitcalls are kept separate.
# Missing measurements are NEVER assigned inactive labels.
# Conflicting chemical-assay labels are excluded.
# Multiple spectra do not count as independent chemicals.
# No MassBank downloads, SIRIUS processing or model training.
# =============================================================================

from google.colab import drive
from pathlib import Path as _DrivePath
if not _DrivePath("/content/drive/MyDrive").is_dir():
    drive.mount("/content/drive")
import os
import re
import sys
import json
import time
import hashlib
import shutil
import zipfile
import tarfile
import warnings
import traceback
from pathlib import Path
from datetime import datetime
from collections import defaultdict

import numpy as np
import pandas as pd
import requests

warnings.filterwarnings("ignore", category=FutureWarning)

START_TIME = time.time()
RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")

# =============================================================================
# 1. CONFIGURATION
# =============================================================================

STUDY_DIR = Path(
    "/content/drive/MyDrive/Colab Notebooks/NEW PLASTIC STUDY"
)

TOX_DIR = STUDY_DIR / "TOXICITY_STUDY"

ROOT = TOX_DIR / "SPECTRAL_TOXICITY_MODEL_DEVELOPMENT"

OLD_ML_DIR = TOX_DIR / "MLINVITROTOX_STUDY"

INVENTORY_DIR = ROOT / "00_DATA_INVENTORY"

CODE_DIR = (
    INVENTORY_DIR
    / "CODE_03B_EPA_ACTIVITY_LABELS"
    / RUN_ID
)

EPA_DIR = (
    ROOT
    / "01_EXPERIMENTAL_TOXICITY_DATA"
    / "MLinvitroTox"
    / "EPA_INVITRODB_V4_1"
)

ACTIVITY_DIR = (
    ROOT
    / "01_EXPERIMENTAL_TOXICITY_DATA"
    / "MLinvitroTox"
    / "CODE_03B"
    / RUN_ID
)

PAIRED_DIR = (
    ROOT
    / "06_SPECTRAL_VALIDATION"
    / "MLinvitroTox"
    / "CODE_03B"
    / RUN_ID
)

LOCAL_DIR = Path("/content/MLINVITROTOX_CODE03B") / RUN_ID

EXTRACT_DIR = LOCAL_DIR / "EXTRACTED"

DOWNLOAD_DIR = EPA_DIR / "OFFICIAL_DOWNLOADS"

MANUAL_DIR = EPA_DIR / "MANUAL_OFFICIAL_FILES"

SOURCE_DIR = LOCAL_DIR / "ORIGINAL_SOURCE"

LOG_DIR = ROOT / "LOGS"

for directory in [
    CODE_DIR,
    EPA_DIR,
    ACTIVITY_DIR,
    PAIRED_DIR,
    LOCAL_DIR,
    EXTRACT_DIR,
    DOWNLOAD_DIR,
    MANUAL_DIR,
    SOURCE_DIR,
    LOG_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)

LOG_FILE = LOG_DIR / f"CODE_03B_{RUN_ID}.txt"

EPA_DOI = "10.23645/epacomptox.6062623.v11"

EPA_API = (
    "https://api.figshare.com/v2/articles/"
    "6062623/versions/11"
)

EPA_SUMMARY_DATASET_ID = "64b81ac2e4b08a6b5a3c2528"

EPA_CLOWDER = "https://clowder.edap-cluster.com"

EPA_SUMMARY_URL = (
    EPA_CLOWDER
    + "/datasets/"
    + EPA_SUMMARY_DATASET_ID
)

CHUNK_SIZE = 100_000

# Download safety limits.
# Increase only if a required official file exceeds these limits.

MAX_DOWNLOAD_GB = 5
MAX_EXTRACT_GB = 12

# Independent, conservative EPA-derived classification rule.
# NOT claimed to reproduce MLinvitroTox's pytcpl labels.
#
# Evidently active: hitcall >= 0.9
# Evidently inactive: hitcall == 0
# Intermediate values: excluded from binary classification.
#
# The original continuous values are always preserved.

EPA_ACTIVE_THRESHOLD = 0.90
EPA_INACTIVE_THRESHOLD = 0.00

MIN_CHEMICALS = 100
MIN_ACTIVE = 20
MIN_INACTIVE = 20

PREFERRED_CHEMICALS = 300
PREFERRED_ACTIVE = 50
PREFERRED_INACTIVE = 50

SESSION = requests.Session()

SESSION.headers.update({
    "User-Agent": "Academic-ToxCast-Data-Recovery/1.0"
})

ERRORS = []
DOWNLOAD_MANIFEST = []
FILE_INVENTORY = []
SCHEMA_INVENTORY = []
SOURCE_EVIDENCE = []
SKIPPED_FILES = []

# =============================================================================
# 2. GENERAL UTILITIES
# =============================================================================

def log(message=""):
    message = str(message)
    print(message, flush=True)

    with open(LOG_FILE, "a", encoding="utf-8") as handle:
        handle.write(message + "\n")


def section(title):
    log("\n" + "=" * 85)
    log(title)
    log("=" * 85)


def warn(stage, message):
    ERRORS.append({
        "stage": stage,
        "severity": "WARNING",
        "message": str(message)
    })

    log(f"WARNING | {stage} | {message}")


def save_csv(data, filename, directory=CODE_DIR):
    path = directory / filename

    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)

    data.to_csv(path, index=False)

    return path


def save_json(data, filename, directory=CODE_DIR):
    path = directory / filename

    with open(path, "w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2, default=str)

    return path


def digest_file(path, algorithm="sha256"):
    h = hashlib.new(algorithm)

    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)

    return h.hexdigest()


def normalize_column(value):
    return re.sub(r"[^a-z0-9]", "", str(value).lower())


def find_column(columns, aliases):
    normalized = {
        normalize_column(c): c for c in columns
    }

    for alias in aliases:
        key = normalize_column(alias)

        if key in normalized:
            return normalized[key]

    return None


def normalize_sid(value):
    value = str(value).strip().upper()

    if re.fullmatch(r"DTXSID\d+", value):
        return value

    return None


def normalize_key(value):
    value = str(value).strip().upper()

    if re.fullmatch(r"[A-Z]{14}-[A-Z]{10}-[A-Z]", value):
        return value

    return None


def normalize_assay(value):
    try:
        x = float(value)

        if np.isfinite(x) and x.is_integer() and x > 0:
            return int(x)

    except Exception:
        pass

    return None


SID_ALIASES = [
    "DTXSID",
    "dsstox_substance_id",
    "dsstox_sid",
    "dsstoxsubstanceid",
    "substance_id"
]

KEY_ALIASES = [
    "inchikey",
    "inchi_key",
    "full_inchikey",
    "standard_inchikey",
    "calculated_inchikey",
    "reported_inchikey"
]

ASSAY_ALIASES = [
    "aeid",
    "assay_id",
    "_source_assay_id",
    "assay_endpoint_id",
    "assayendpointid"
]

SPID_ALIASES = [
    "spid",
    "sample_id",
    "sampleid"
]

CHID_ALIASES = [
    "chid",
    "chemical_id",
    "chemicalid"
]

ASSAY_NAME_ALIASES = [
    "aenm",
    "assay_endpoint_name",
    "assay_name",
    "assayendpointname"
]

CURATED_ALIASES = [
    "hitcall_c",
    "hitcall_corrected",
    "curated_hitcall"
]

EPA_HITCALL_ALIASES = [
    "hitcall",
    "hitc"
]


def read_header(path):
    suffix = path.suffix.lower()

    if suffix == ".parquet":
        import pyarrow.parquet as pq
        return list(pq.ParquetFile(path).schema.names), None

    if suffix in {".csv", ".tsv", ".txt", ".gz"}:
        candidates = ["\t", ",", ";", "|"]

        if suffix == ".csv":
            candidates = [",", ";", "\t", "|"]

        for sep in candidates:
            try:
                df = pd.read_csv(
                    path,
                    sep=sep,
                    nrows=0,
                    encoding="utf-8-sig"
                )

                if len(df.columns) > 1:
                    return list(df.columns), sep

            except Exception:
                continue

    return [], None


def iter_table(path, columns=None):
    header, sep = read_header(path)

    if not header:
        return

    if columns is not None:
        columns = list(dict.fromkeys(
            c for c in columns if c is not None
        ))

    if path.suffix.lower() == ".parquet":
        import pyarrow.parquet as pq

        parquet = pq.ParquetFile(path)

        for batch in parquet.iter_batches(
            batch_size=CHUNK_SIZE,
            columns=columns
        ):
            yield batch.to_pandas()

    else:
        yield from pd.read_csv(
            path,
            sep=sep,
            usecols=columns,
            chunksize=CHUNK_SIZE,
            dtype=str,
            low_memory=False,
            encoding="utf-8-sig"
        )


def read_table(path):
    chunks = list(iter_table(path))

    if not chunks:
        raise ValueError(f"Unable to read table: {path}")

    return pd.concat(chunks, ignore_index=True)


def latest_run(parent):
    candidates = sorted(
        p for p in parent.iterdir()
        if p.is_dir() and re.fullmatch(r"\d{8}_\d{6}", p.name)
    )

    if not candidates:
        raise FileNotFoundError(parent)

    return candidates[-1]


def locate_unique(filename, search_roots):
    matches = []

    for root in search_roots:
        if root.exists():
            matches.extend(root.rglob(filename))

    matches = sorted(set(matches))

    if not matches:
        raise FileNotFoundError(filename)

    if len(matches) == 1:
        return matches[0]

    hashes = {digest_file(p) for p in matches}

    if len(hashes) == 1:
        return matches[0]

    raise RuntimeError(
        f"Multiple nonidentical files found for {filename}: "
        f"{matches}"
    )


section("CODE 3B: EPA EXPERIMENTAL BIOACTIVITY LABEL RECOVERY")

log(f"Run ID: {RUN_ID}")
log(f"Development directory: {ROOT}")
log(f"Report directory: {CODE_DIR}")
log(f"EPA database DOI: {EPA_DOI}")

log(
    f"Available local disk: "
    f"{shutil.disk_usage(LOCAL_DIR).free / 1e9:.2f} GB"
)

# =============================================================================
# 3. LOCATE EXISTING DATA
# =============================================================================

section("LOCATING CODE 3 AND CODE 3A-2 OUTPUTS")

CODE03_DIR = latest_run(
    INVENTORY_DIR / "CODE_03_MLINVITROTOX_PAIRED_DATA"
)

CODE03A2_DIR = latest_run(
    INVENTORY_DIR / "CODE_03A2_COMPLETE_SPECTRAL_RECOVERY"
)

CODE03_RUN = CODE03_DIR.name
CODE03A2_RUN = CODE03A2_DIR.name

ORIGINAL_ACTIVITY_DIR = (
    ROOT
    / "01_EXPERIMENTAL_TOXICITY_DATA"
    / "MLinvitroTox"
    / "CODE_03"
    / CODE03_RUN
)

SHARED_SPECTRAL_DIR = (
    ROOT
    / "02_MASSBANK_SPECTRA"
    / "SHARED_BULK_LIBRARY"
    / "COMPLETE_PROCESSED_LIBRARY"
    / CODE03A2_RUN
)

MEMBERSHIP_FILE = (
    ORIGINAL_ACTIVITY_DIR
    / "ORIGINAL_ASSAY_CHEMICAL_MEMBERSHIP.csv"
)

CHEMICAL_FILE = (
    ORIGINAL_ACTIVITY_DIR
    / "ORIGINAL_CHEMICAL_IDENTIFIERS.csv"
)

ASSAY_FILE = (
    ORIGINAL_ACTIVITY_DIR
    / "ORIGINAL_ASSAY_METADATA.csv"
)

SPECTRAL_METADATA_FILE = (
    SHARED_SPECTRAL_DIR
    / "SHARED_EXPERIMENTAL_MS2_METADATA.csv"
)

SPECTRAL_PEAK_FILE = (
    SHARED_SPECTRAL_DIR
    / "SHARED_EXPERIMENTAL_MS2_PEAKS.npz"
)

SPECTRAL_MGF_FILE = (
    SHARED_SPECTRAL_DIR
    / "SHARED_EXPERIMENTAL_MS2_SPECTRA.mgf"
)

REQUIRED_FILES = [
    MEMBERSHIP_FILE,
    CHEMICAL_FILE,
    ASSAY_FILE,
    SPECTRAL_METADATA_FILE,
    SPECTRAL_PEAK_FILE
]

for path in REQUIRED_FILES:

    if not path.is_file():
        raise FileNotFoundError(path)

    log(
        f"VERIFIED: {path.name} "
        f"({path.stat().st_size / 1e6:.3f} MB)"
    )

log(f"Code 3 run: {CODE03_RUN}")
log(f"Code 3A-2 run: {CODE03A2_RUN}")

# =============================================================================
# 4. RECOVER ORIGINAL ASSAY MEMBERSHIP
# =============================================================================

section("RECOVERING ORIGINAL ASSAY-CHEMICAL MEMBERSHIP")

membership_raw = read_table(MEMBERSHIP_FILE)

sid_col = find_column(
    membership_raw.columns, SID_ALIASES
)

assay_col = find_column(
    membership_raw.columns, ASSAY_ALIASES
)

if sid_col is None or assay_col is None:
    raise RuntimeError(
        f"Unrecognized membership schema: "
        f"{membership_raw.columns.tolist()}"
    )

membership = pd.DataFrame({
    "DTXSID": membership_raw[sid_col].map(normalize_sid),
    "assay_id": membership_raw[assay_col].map(normalize_assay)
})

membership = (
    membership
    .dropna()
    .drop_duplicates()
    .reset_index(drop=True)
)

membership["assay_id"] = membership["assay_id"].astype(int)

TARGET_SIDS = set(membership["DTXSID"])
TARGET_ASSAYS = set(membership["assay_id"])

MEMBERSHIP_PAIRS = set(
    zip(membership["DTXSID"], membership["assay_id"])
)

log(f"Original selected chemicals: {len(TARGET_SIDS):,}")
log(f"Original assays: {len(TARGET_ASSAYS):,}")
log(f"Unique chemical-assay memberships: {len(membership):,}")

if len(TARGET_ASSAYS) != 490:
    warn(
        "membership",
        f"Expected 490 assays; recovered {len(TARGET_ASSAYS)}"
    )

save_csv(
    membership,
    "01_ORIGINAL_MEMBERSHIP.csv",
    ACTIVITY_DIR
)

# =============================================================================
# 5. RESOLVE CHEMICAL IDENTITIES
# =============================================================================

section("RESOLVING ORIGINAL CHEMICAL IDENTITIES")

identity_rows = []

identity_sources = [
    CHEMICAL_FILE
]

# Include verified identity tables from Code 3A-2.
# Do not search unrelated toxicity datasets.

for p in CODE03A2_DIR.rglob("*.csv"):

    name = p.name.lower()

    if any(x in name for x in [
        "crosswalk",
        "chemical_identity",
        "chemical_mapping",
        "target_structure"
    ]):
        identity_sources.append(p)

for path in sorted(set(identity_sources)):

    try:
        header, _ = read_header(path)

        sid = find_column(header, SID_ALIASES)
        key = find_column(header, KEY_ALIASES)

        if sid is None or key is None:
            continue

        for chunk in iter_table(path, [sid, key]):

            temp = pd.DataFrame({
                "DTXSID": chunk[sid].map(normalize_sid),
                "inchikey": chunk[key].map(normalize_key)
            })

            temp = temp.dropna()

            temp = temp[
                temp["DTXSID"].isin(TARGET_SIDS)
            ]

            temp["source_file"] = str(path)

            identity_rows.extend(
                temp.drop_duplicates().to_dict("records")
            )

    except Exception as exc:
        warn("chemical_identity", f"{path.name}: {exc}")

identity_all = pd.DataFrame(
    identity_rows,
    columns=["DTXSID", "inchikey", "source_file"]
).drop_duplicates()

if identity_all.empty:
    raise RuntimeError("No valid original chemical identities.")

identity_counts = (
    identity_all.groupby("DTXSID")["inchikey"]
    .nunique()
)

conflicting_sids = set(
    identity_counts[identity_counts > 1].index
)

identity_conflicts = identity_all[
    identity_all["DTXSID"].isin(conflicting_sids)
]

identity = (
    identity_all[
        ~identity_all["DTXSID"].isin(conflicting_sids)
    ][["DTXSID", "inchikey"]]
    .drop_duplicates()
)

identity["chemical_group"] = (
    identity["inchikey"].str.split("-").str[0]
)

log(f"Resolved DTXSIDs: {identity['DTXSID'].nunique():,}")
log(f"Resolved full InChIKeys: {identity['inchikey'].nunique():,}")
log(f"Conflicting DTXSIDs excluded: {len(conflicting_sids):,}")

save_csv(identity_all, "02_ALL_IDENTITY_EVIDENCE.csv")
save_csv(identity_conflicts, "03_IDENTITY_CONFLICTS.csv")

save_csv(
    identity,
    "RESOLVED_ORIGINAL_CHEMICAL_IDENTITIES.csv",
    ACTIVITY_DIR
)

# =============================================================================
# 6. VERIFY EXISTING EXPERIMENTAL SPECTRA
# =============================================================================

section("VERIFYING RECOVERED EXPERIMENTAL MS/MS SPECTRA")

spectra = read_table(SPECTRAL_METADATA_FILE)

spec_key = find_column(spectra.columns, KEY_ALIASES)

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
        f"Unrecognized spectral schema: "
        f"{spectra.columns.tolist()}"
    )

spectra["inchikey"] = spectra[spec_key].map(normalize_key)

spectra["spectrum_id"] = (
    spectra[spec_id].astype(str).str.strip()
)

spectra = spectra.dropna(subset=["inchikey"])

if spectra["spectrum_id"].duplicated().any():
    raise RuntimeError("Duplicate spectrum identifiers found.")

spectra["chemical_group"] = (
    spectra["inchikey"].str.split("-").str[0]
)

with np.load(SPECTRAL_PEAK_FILE, allow_pickle=False) as npz:

    log(f"Peak archive arrays: {npz.files}")

    if "offsets" in npz.files and "mz" in npz.files:

        offsets = npz["offsets"]
        mz = npz["mz"]

        if (
            offsets[0] != 0
            or offsets[-1] != len(mz)
            or np.any(np.diff(offsets) < 0)
        ):
            raise RuntimeError("Invalid spectral peak offsets.")

        if len(offsets) - 1 != len(spectra):
            raise RuntimeError(
                "Peak array and metadata counts differ."
            )

        log("Spectral peak offsets: VERIFIED")

    if "spectrum_ids" in npz.files:

        array_ids = set(
            npz["spectrum_ids"].astype(str)
        )

        metadata_ids = set(spectra["spectrum_id"])

        if array_ids != metadata_ids:
            raise RuntimeError(
                "Peak array and metadata identifiers differ."
            )

        log("Spectral identifier linkage: VERIFIED")

target_spectra = spectra[
    spectra["inchikey"].isin(identity["inchikey"])
].copy()

spectral_identity = identity.merge(
    target_spectra[["inchikey", "chemical_group"]]
    .drop_duplicates(),
    on=["inchikey", "chemical_group"],
    how="inner"
)

SPECTRAL_SIDS = set(spectral_identity["DTXSID"])

spectral_membership = membership[
    membership["DTXSID"].isin(SPECTRAL_SIDS)
].copy()

SPECTRAL_MEMBERSHIP_PAIRS = set(
    zip(
        spectral_membership["DTXSID"],
        spectral_membership["assay_id"]
    )
)

log(f"Matched spectra: {len(target_spectra):,}")

log(
    f"Matched full InChIKeys: "
    f"{target_spectra['inchikey'].nunique():,}"
)

log(
    f"Independent chemical groups: "
    f"{target_spectra['chemical_group'].nunique():,}"
)

log(f"Matched original DTXSIDs: {len(SPECTRAL_SIDS):,}")

log(
    f"Spectrally supported chemical-assay associations: "
    f"{len(spectral_membership):,}"
)

save_csv(
    spectral_membership,
    "04_SPECTRAL_ASSAY_MEMBERSHIP.csv"
)

# =============================================================================
# 7. RECOVER ASSAY METADATA
# =============================================================================

section("RECOVERING ORIGINAL ASSAY DEFINITIONS")

assay_raw = read_table(ASSAY_FILE)

original_assay_id = find_column(
    assay_raw.columns, ASSAY_ALIASES
)

original_assay_name = find_column(
    assay_raw.columns, ASSAY_NAME_ALIASES
)

assay_lookup = {}

if original_assay_id is not None:

    assay_raw["assay_id"] = (
        assay_raw[original_assay_id].map(normalize_assay)
    )

    assay_raw = assay_raw[
        assay_raw["assay_id"].isin(TARGET_ASSAYS)
    ]

    if original_assay_name is not None:

        for assay_id, group in assay_raw.groupby("assay_id"):

            names = set(
                group[original_assay_name]
                .dropna()
                .astype(str)
                .str.strip()
            )

            if len(names) == 1:
                assay_lookup[int(assay_id)] = next(iter(names))

save_csv(
    assay_raw,
    "05_ORIGINAL_ASSAY_METADATA.csv"
)

log(f"Original assay definitions: {len(assay_raw):,}")
log(f"Unambiguous assay names: {len(assay_lookup):,}")

# =============================================================================
# 8. INVENTORY EXISTING ORIGINAL MLINVITROTOX RESOURCES
# =============================================================================

section("SEARCHING ORIGINAL MLINVITROTOX LABEL RESOURCES")

original_roots = [
    ORIGINAL_ACTIVITY_DIR,
    CODE03_DIR,
    OLD_ML_DIR / "02_MODELS",
    ROOT / "11_ORIGINAL_REPOSITORIES",
    Path(
        "/content/MLINVITROTOX_WORKSPACE/PACKAGE_SOURCE"
    )
]

original_files = set()

for root in original_roots:

    if root.exists():

        for path in root.rglob("*"):

            if path.is_file():

                if "ms2tox" in str(path).lower():
                    continue

                original_files.add(path)

original_files = sorted(original_files)

log(f"Original resource files located: {len(original_files):,}")

# Inspect published source code for label-processing evidence.

source_pattern = re.compile(
    r"hitcall_c|pytcpl|hitcall|hit_call|"
    r"selected_chemicals|active_threshold|"
    r"invitrodb",
    re.IGNORECASE
)

for path in original_files:

    if path.suffix.lower() not in {
        ".py", ".r", ".md", ".yaml", ".yml", ".toml"
    }:
        continue

    if path.stat().st_size > 5_000_000:
        continue

    try:

        lines = path.read_text(
            encoding="utf-8",
            errors="replace"
        ).splitlines()

        for i, line in enumerate(lines):

            if source_pattern.search(line):

                SOURCE_EVIDENCE.append({
                    "source_file": str(path),
                    "line_number": i + 1,
                    "source_line": line.strip()
                })

    except Exception as exc:
        warn("original_source", f"{path.name}: {exc}")

save_csv(
    SOURCE_EVIDENCE,
    "06_ORIGINAL_LABEL_PROCESSING_EVIDENCE.csv"
)

log(f"Relevant original source lines: {len(SOURCE_EVIDENCE):,}")

# =============================================================================
# 9. DOWNLOAD HELPERS
# =============================================================================

def safe_filename(name):
    return Path(str(name).replace("\\", "/")).name


def download_verified(
    url,
    filename,
    expected_size=None,
    expected_md5=None,
    provenance=None
):
    filename = safe_filename(filename)

    if not filename:
        raise ValueError("Empty download filename.")

    destination = DOWNLOAD_DIR / filename

    expected_size = (
        int(expected_size)
        if expected_size is not None
        else None
    )

    if expected_size is not None:

        if expected_size > MAX_DOWNLOAD_GB * 1024**3:
            raise RuntimeError(
                f"File exceeds configured download limit: {filename}"
            )

    entry = {
        "filename": filename,
        "url": url,
        "expected_size": expected_size,
        "published_md5": expected_md5,
        "provenance": provenance,
        "path": str(destination)
    }

    try:

        if destination.exists():

            size_ok = (
                expected_size is None
                or destination.stat().st_size == expected_size
            )

            checksum_ok = (
                expected_md5 is not None
                and digest_file(destination, "md5")
                == expected_md5.lower()
            )

            # Reuse only when the published checksum matches.

            if size_ok and checksum_ok:

                entry.update({
                    "status": "VERIFIED_EXISTING",
                    "actual_size": destination.stat().st_size,
                    "sha256": digest_file(destination),
                    "published_checksum_verified": True
                })

                DOWNLOAD_MANIFEST.append(entry)

                log(f"Reusing verified file: {filename}")

                return destination

        temporary = LOCAL_DIR / (filename + ".part")

        if temporary.exists():
            temporary.unlink()

        log(f"Downloading: {filename}")

        with SESSION.get(
            url,
            stream=True,
            timeout=(30, 180)
        ) as response:

            response.raise_for_status()

            content_type = response.headers.get(
                "Content-Type", ""
            ).lower()

            if "text/html" in content_type:
                raise RuntimeError(
                    "Server returned HTML instead of a data file."
                )

            total = 0
            next_report = 100 * 1024**2

            with open(temporary, "wb") as handle:

                for chunk in response.iter_content(
                    chunk_size=1024**2
                ):

                    if not chunk:
                        continue

                    total += len(chunk)

                    if total > MAX_DOWNLOAD_GB * 1024**3:
                        raise RuntimeError(
                            "Download exceeded configured size limit."
                        )

                    handle.write(chunk)

                    if total >= next_report:

                        log(f"  Downloaded {total / 1e6:.1f} MB")

                        next_report += 100 * 1024**2

        if expected_size is not None:

            if temporary.stat().st_size != expected_size:
                raise RuntimeError("Downloaded file size mismatch.")

        actual_md5 = digest_file(temporary, "md5")

        if expected_md5 is not None:

            if actual_md5 != expected_md5.lower():
                raise RuntimeError("Published MD5 checksum mismatch.")

        if filename.lower().endswith(".zip"):

            if not zipfile.is_zipfile(temporary):
                raise RuntimeError("Downloaded archive is not a ZIP.")

        shutil.copy2(temporary, destination)

        if digest_file(destination) != digest_file(temporary):
            raise RuntimeError("Persistent copy verification failed.")

        entry.update({
            "status": "DOWNLOADED",
            "actual_size": destination.stat().st_size,
            "actual_md5": actual_md5,
            "sha256": digest_file(destination),
            "published_checksum_verified": (
                expected_md5 is not None
                and actual_md5 == expected_md5.lower()
            )
        })

        DOWNLOAD_MANIFEST.append(entry)

        temporary.unlink(missing_ok=True)

        log(f"Saved: {destination}")

        return destination

    except Exception as exc:

        entry["status"] = "FAILED"
        entry["error"] = str(exc)

        DOWNLOAD_MANIFEST.append(entry)

        warn("download", f"{filename}: {exc}")

        return None


# =============================================================================
# 10. RETRIEVE OFFICIAL EPA DATASET METADATA
# =============================================================================

section("RETRIEVING OFFICIAL EPA INVITRODB V4.1")

epa_files = []

try:

    response = SESSION.get(EPA_API, timeout=90)
    response.raise_for_status()

    epa_metadata = response.json()

    save_json(
        epa_metadata,
        "07_EPA_FIGSHARE_RELEASE_METADATA.json"
    )

    reported_doi = str(
        epa_metadata.get("doi", "")
    ).lower()

    if reported_doi != EPA_DOI.lower():

        raise RuntimeError(
            f"Unexpected EPA DOI: {reported_doi}"
        )

    log(f"Official title: {epa_metadata.get('title')}")
    log(f"Official DOI: {reported_doi}")

    for file in epa_metadata.get("files", []):

        epa_files.append({
            "source": "EPA_FIGSHARE_V4_1",
            "filename": file.get("name"),
            "size": file.get("size"),
            "md5": (
                file.get("supplied_md5")
                or file.get("computed_md5")
            ),
            "url": file.get("downloadUrl")
        })

except Exception as exc:
    warn("epa_figshare_metadata", exc)

# Discover EPA summary files using the actual dataset API.
# Do not invent filenames or download URLs.

try:

    clowder_api = (
        EPA_CLOWDER
        + "/api/datasets/"
        + EPA_SUMMARY_DATASET_ID
        + "/files"
    )

    response = SESSION.get(clowder_api, timeout=90)
    response.raise_for_status()

    clowder_metadata = response.json()

    save_json(
        clowder_metadata,
        "08_EPA_CLOWDER_FILE_METADATA.json"
    )

    if isinstance(clowder_metadata, list):
        file_items = clowder_metadata

    elif isinstance(clowder_metadata, dict):
        file_items = clowder_metadata.get("files", [])

    else:
        file_items = []

    for file in file_items:

        file_id = file.get("id") or file.get("_id")

        filename = (
            file.get("filename")
            or file.get("name")
        )

        if isinstance(file_id, dict):
            file_id = file_id.get("$oid")

        if not file_id or not filename:
            continue

        size = file.get("length") or file.get("size")

        try:
            size = int(size)

        except Exception:
            size = None

        md5 = file.get("md5")

        if md5 and not re.fullmatch(
            r"[0-9a-fA-F]{32}", str(md5)
        ):
            md5 = None

        epa_files.append({
            "source": "EPA_CLOWDER_V4_1_SUMMARY",
            "filename": filename,
            "size": size,
            "md5": md5,
            "url": (
                EPA_CLOWDER
                + "/api/files/"
                + str(file_id)
            )
        })

except Exception as exc:
    warn("epa_clowder_metadata", exc)

save_csv(
    epa_files,
    "09_OFFICIAL_EPA_AVAILABLE_FILES.csv"
)

log(f"Official EPA file records discovered: {len(epa_files):,}")

for file in epa_files:
    log(f"  {file['filename']} | {file['size']} bytes")

# =============================================================================
# 11. SELECT RELEVANT EPA FILES
# =============================================================================

section("SELECTING EPA ACTIVITY AND IDENTIFIER FILES")

download_plan = []

for file in epa_files:

    filename = str(file.get("filename", ""))
    lower = filename.lower()

    relevant = any(
        token in lower for token in [
            "summary",
            "varmat",
            "hitcall",
            "hitc",
            "mc5",
            "mc6",
            "chemical",
            "annotation",
            "assay",
            "sample",
            "readme"
        ]
    )

    database_dump = any(
        token in lower for token in [
            ".sql",
            "mysql"
        ]
    )

    supported = lower.endswith((
        ".csv",
        ".tsv",
        ".txt",
        ".zip",
        ".gz",
        ".tar",
        ".parquet",
        ".pdf",
        ".xlsx"
    ))

    size = file.get("size")

    within_limit = (
        size is None
        or size <= MAX_DOWNLOAD_GB * 1024**3
    )

    selected = (
        relevant
        and supported
        and within_limit
        and not database_dump
        and bool(file.get("url"))
    )

    row = dict(file)

    row["selected"] = selected

    download_plan.append(row)

save_csv(
    download_plan,
    "10_EPA_DOWNLOAD_SELECTION.csv"
)

downloaded_files = []

downloaded_names = set()

for item in download_plan:

    if not item["selected"]:
        continue

    name = safe_filename(item["filename"])

    if name in downloaded_names:
        continue

    path = download_verified(
        item["url"],
        item["filename"],
        item["size"],
        item["md5"],
        item["source"]
    )

    if path is not None:

        downloaded_files.append(path)
        downloaded_names.add(name)

save_csv(
    DOWNLOAD_MANIFEST,
    "11_EPA_DOWNLOAD_MANIFEST.csv"
)

log(f"Official files retrieved: {len(downloaded_files):,}")

# =============================================================================
# 12. EXTRACT RELEVANT ARCHIVE MEMBERS
# =============================================================================

section("INSPECTING EPA AND ORIGINAL DATA ARCHIVES")

TABLE_SUFFIXES = {
    ".csv", ".tsv", ".txt", ".parquet", ".gz", ".xlsx"
}

total_extracted = 0

archive_inventory = []

original_extracted = []
epa_extracted = []


def relevant_member(name):

    lower = name.lower()

    return (
        Path(lower).suffix in TABLE_SUFFIXES
        or lower.endswith((".py", ".r", ".md", ".zip", ".tar.gz"))
    ) and not any(
        text in lower
        for text in [
            "fingerprint",
            "selected_features",
            "modeltraining_metrics",
            "spectrum.",
            "massbank",
            "plot/"
        ]
    )


def extract_stream(stream, target, expected_size):

    global total_extracted

    if (
        total_extracted + expected_size
        > MAX_EXTRACT_GB * 1024**3
    ):
        raise RuntimeError("Total extraction limit reached.")

    target.parent.mkdir(parents=True, exist_ok=True)

    with open(target, "wb") as handle:

        shutil.copyfileobj(
            stream,
            handle,
            length=1024**2
        )

    if target.stat().st_size != expected_size:
        raise RuntimeError("Extracted member size mismatch.")

    total_extracted += expected_size

    return target


def extract_archive(path, provenance, depth=0):

    if depth > 3:
        return []

    results = []

    prefix = digest_file(path)[:16]

    destination = EXTRACT_DIR / provenance / prefix

    destination.mkdir(parents=True, exist_ok=True)

    try:

        if zipfile.is_zipfile(path):

            with zipfile.ZipFile(path) as archive:

                for member in archive.infolist():

                    if member.is_dir():
                        continue

                    selected = relevant_member(member.filename)

                    archive_inventory.append({
                        "archive": str(path),
                        "member": member.filename,
                        "size": member.file_size,
                        "selected": selected
                    })

                    if not selected:
                        continue

                    # Flatten names with a unique path hash.
                    # Avoid unsafe archive paths.

                    member_hash = hashlib.sha256(
                        member.filename.encode()
                    ).hexdigest()[:12]

                    target = (
                        destination
                        / (
                            member_hash
                            + "_"
                            + safe_filename(member.filename)
                        )
                    )

                    try:

                        with archive.open(member) as stream:

                            extract_stream(
                                stream,
                                target,
                                member.file_size
                            )

                        results.append(target)

                    except Exception as exc:

                        warn(
                            "archive_extraction",
                            f"{member.filename}: {exc}"
                        )

        elif tarfile.is_tarfile(path):

            with tarfile.open(path, "r:*") as archive:

                for member in archive:

                    if not member.isfile():
                        continue

                    selected = relevant_member(member.name)

                    archive_inventory.append({
                        "archive": str(path),
                        "member": member.name,
                        "size": member.size,
                        "selected": selected
                    })

                    if not selected:
                        continue

                    member_hash = hashlib.sha256(
                        member.name.encode()
                    ).hexdigest()[:12]

                    target = (
                        destination
                        / (
                            member_hash
                            + "_"
                            + safe_filename(member.name)
                        )
                    )

                    try:

                        stream = archive.extractfile(member)

                        if stream is None:
                            continue

                        with stream:

                            extract_stream(
                                stream,
                                target,
                                member.size
                            )

                        results.append(target)

                    except Exception as exc:

                        warn(
                            "archive_extraction",
                            f"{member.name}: {exc}"
                        )

    except Exception as exc:
        warn("archive_inspection", f"{path.name}: {exc}")

    nested = []

    for p in results:

        if p.name.lower().endswith((".zip", ".tar.gz", ".tar")):

            nested.extend(
                extract_archive(p, provenance, depth + 1)
            )

    return results + nested


# Previously acquired source archives are reused.

for path in original_files:

    lower = path.name.lower()

    if not lower.endswith((".zip", ".tar.gz", ".itox")):
        continue

    if not any(x in lower for x in [
        "mlinvitrotox",
        "pytcpl"
    ]):
        continue

    original_extracted.extend(
        extract_archive(path, "ORIGINAL")
    )

# Include original Code 3 EPA downloads and manually supplied
# official files, but keep their provenance explicitly recorded.

existing_epa_files = set(downloaded_files)

for root in [DOWNLOAD_DIR, MANUAL_DIR]:

    for path in root.rglob("*"):

        if path.is_file():
            existing_epa_files.add(path)

for path in sorted(existing_epa_files):

    if path.name.lower().endswith((".zip", ".tar", ".tar.gz")):

        epa_extracted.extend(
            extract_archive(path, "EPA_V4_1")
        )

    else:
        epa_extracted.append(path)

save_csv(
    archive_inventory,
    "12_ARCHIVE_MEMBER_INVENTORY.csv"
)

log(f"Original archive members recovered: {len(original_extracted):,}")
log(f"EPA files recovered: {len(epa_extracted):,}")
log(f"Total extracted data: {total_extracted / 1e9:.3f} GB")

# =============================================================================
# 13. INSPECT ALL RELEVANT TABLE SCHEMAS
# =============================================================================

section("INSPECTING EXPERIMENTAL LABEL TABLE SCHEMAS")

table_registry = {}

for path in original_files + original_extracted:

    if path.suffix.lower() in TABLE_SUFFIXES:

        table_registry[path] = "ORIGINAL_RESOURCE"

for path in epa_extracted:

    if path.suffix.lower() in TABLE_SUFFIXES:

        table_registry[path] = "EPA_V4_1_RESOURCE"

recognized_tables = []

for path, source in table_registry.items():

    if any(x in path.name.lower() for x in [
        "fingerprint",
        "selected_features",
        "spectrum",
        "massbank",
        "prediction",
        "paired_ms2",
        "candidate"
    ]):
        continue

    try:

        columns, separator = read_header(path)

        if not columns:

            SKIPPED_FILES.append({
                "file": str(path),
                "source": source,
                "reason": "Unsupported or unrecognized schema"
            })

            continue

        info = {
            "file": str(path),
            "source": source,
            "columns": columns,
            "n_columns": len(columns),
            "separator": separator,
            "sid_col": find_column(columns, SID_ALIASES),
            "assay_col": find_column(columns, ASSAY_ALIASES),
            "assay_name_col": find_column(
                columns, ASSAY_NAME_ALIASES
            ),
            "spid_col": find_column(columns, SPID_ALIASES),
            "chid_col": find_column(columns, CHID_ALIASES),
            "curated_col": find_column(columns, CURATED_ALIASES),
            "hitcall_col": find_column(columns, EPA_HITCALL_ALIASES)
        }

        recognized_tables.append(info)

        SCHEMA_INVENTORY.append(info)

    except Exception as exc:
        warn("table_schema", f"{path.name}: {exc}")

save_csv(
    SCHEMA_INVENTORY,
    "13_EXPERIMENTAL_TABLE_SCHEMA_INVENTORY.csv"
)

log(f"Recognized tabular resources: {len(recognized_tables):,}")

# =============================================================================
# 14. RECOVER EPA INTERNAL IDENTIFIER CROSSWALKS
# =============================================================================

section("RECOVERING EPA SAMPLE AND CHEMICAL IDENTIFIERS")

spid_sid_sets = defaultdict(set)
chid_sid_sets = defaultdict(set)
spid_chid_sets = defaultdict(set)
assay_name_sets = defaultdict(set)

for aid, name in assay_lookup.items():
    assay_name_sets[name].add(aid)

for info in recognized_tables:

    if info["source"] != "EPA_V4_1_RESOURCE":
        continue

    path = Path(info["file"])

    sid = info["sid_col"]
    spid = info["spid_col"]
    chid = info["chid_col"]

    aeid = info["assay_col"]
    aenm = info["assay_name_col"]

    columns = []

    if sid and spid:
        columns += [sid, spid]

    if sid and chid:
        columns += [sid, chid]

    if spid and chid:
        columns += [spid, chid]

    if aeid and aenm:
        columns += [aeid, aenm]

    if not columns:
        continue

    try:

        for chunk in iter_table(path, columns):

            if sid and sid in chunk:

                chunk["_sid"] = chunk[sid].map(normalize_sid)

            if sid and spid and spid in chunk:

                pairs = (
                    chunk[[spid, "_sid"]]
                    .dropna()
                    .drop_duplicates()
                )

                for sp, ds in pairs.itertuples(index=False):

                    spid_sid_sets[str(sp).strip()].add(ds)

            if sid and chid and chid in chunk:

                pairs = (
                    chunk[[chid, "_sid"]]
                    .dropna()
                    .drop_duplicates()
                )

                for ch, ds in pairs.itertuples(index=False):

                    chid_sid_sets[str(ch).strip()].add(ds)

            if spid and chid and spid in chunk and chid in chunk:

                pairs = (
                    chunk[[spid, chid]]
                    .dropna()
                    .drop_duplicates()
                )

                for sp, ch in pairs.itertuples(index=False):

                    spid_chid_sets[str(sp).strip()].add(
                        str(ch).strip()
                    )

            if aeid and aenm and aeid in chunk and aenm in chunk:

                pairs = (
                    chunk[[aeid, aenm]]
                    .dropna()
                    .drop_duplicates()
                )

                for a, name in pairs.itertuples(index=False):

                    aid = normalize_assay(a)

                    if aid is not None:

                        assay_name_sets[str(name).strip()].add(aid)

    except Exception as exc:

        warn(
            "epa_identifier_crosswalk",
            f"{path.name}: {exc}"
        )

# Resolve sample -> chemical -> DTXSID when direct sample
# mapping is unavailable. Preserve any contradictory mappings.

for spid, chids in spid_chid_sets.items():

    for chid in chids:

        spid_sid_sets[spid].update(
            chid_sid_sets.get(chid, set())
        )

spid_map = {
    key: next(iter(values))
    for key, values in spid_sid_sets.items()
    if len(values) == 1
}

chid_map = {
    key: next(iter(values))
    for key, values in chid_sid_sets.items()
    if len(values) == 1
}

assay_name_map = {
    key: next(iter(values))
    for key, values in assay_name_sets.items()
    if len(values) == 1
}

crosswalk_rows = []

for value, sid in spid_map.items():

    crosswalk_rows.append({
        "identifier_type": "SPID",
        "identifier": value,
        "DTXSID": sid
    })

for value, sid in chid_map.items():

    crosswalk_rows.append({
        "identifier_type": "CHID",
        "identifier": value,
        "DTXSID": sid
    })

save_csv(
    crosswalk_rows,
    "14_EPA_INTERNAL_IDENTIFIER_CROSSWALK.csv"
)

identifier_conflicts = []

for kind, mapping in [
    ("SPID", spid_sid_sets),
    ("CHID", chid_sid_sets)
]:

    for identifier, values in mapping.items():

        if len(values) > 1:

            identifier_conflicts.append({
                "identifier_type": kind,
                "identifier": identifier,
                "conflicting_DTXSIDs": ";".join(sorted(values))
            })

save_csv(
    identifier_conflicts,
    "15_EPA_IDENTIFIER_CONFLICTS.csv"
)

log(f"Unambiguous SPID mappings: {len(spid_map):,}")
log(f"Unambiguous CHID mappings: {len(chid_map):,}")
log(f"Unambiguous assay name mappings: {len(assay_name_map):,}")
log(f"Identifier conflicts: {len(identifier_conflicts):,}")

# =============================================================================
# 15. RECOVER LONG-FORM EXPERIMENTAL ACTIVITY RECORDS
# =============================================================================

section("RECOVERING EXPERIMENTAL ACTIVITY VALUES")

activity_frames = []

label_source_inventory = []


def activity_number(series):

    text = series.astype(str).str.strip().str.lower()

    text = text.replace({
        "active": "1",
        "inactive": "0"
    })

    return pd.to_numeric(text, errors="coerce")


def append_activity(frame, source_path, label_type, column):

    if frame.empty:
        return

    frame = frame.copy()

    frame["source_file"] = str(source_path)

    frame["label_source"] = label_type

    frame["source_label_column"] = column

    frame["raw_activity_value"] = (
        frame["raw_activity_value"].astype(str)
    )

    frame["activity_value"] = activity_number(
        frame["raw_activity_value"]
    )

    frame = frame.dropna(
        subset=["DTXSID", "assay_id"]
    )

    frame["assay_id"] = frame["assay_id"].astype(int)

    frame = frame[
        frame["DTXSID"].isin(TARGET_SIDS)
        & frame["assay_id"].isin(TARGET_ASSAYS)
    ]

    if frame.empty:
        return

    pairs = list(zip(frame["DTXSID"], frame["assay_id"]))

    frame = frame.loc[
        [pair in MEMBERSHIP_PAIRS for pair in pairs]
    ].copy()

    if frame.empty:
        return

    frame["has_experimental_spectrum"] = (
        frame["DTXSID"].isin(SPECTRAL_SIDS)
    )

    activity_frames.append(frame)


for info in recognized_tables:

    path = Path(info["file"])
    source = info["source"]

    sid = info["sid_col"]
    spid = info["spid_col"]
    chid = info["chid_col"]

    aeid = info["assay_col"]
    aenm = info["assay_name_col"]

    curated = info["curated_col"]
    raw_hit = info["hitcall_col"]

    if not (sid or spid or chid):
        continue

    # An assay ID may appear explicitly or be encoded in a
    # clearly named per-assay source file.

    inferred_assay = None

    if aeid is None and aenm is None:

        match = re.search(
            r"(?:aeid|assay)[_-]?(\d+)",
            path.stem,
            re.IGNORECASE
        )

        if match:
            inferred_assay = normalize_assay(match.group(1))

    if (
        aeid is None
        and aenm is None
        and inferred_assay is None
    ):
        continue

    label_columns = []

    if curated and source == "ORIGINAL_RESOURCE":

        label_columns.append((
            curated,
            "ORIGINAL_CURATED_CANDIDATE"
        ))

    if raw_hit and source == "EPA_V4_1_RESOURCE":

        label_columns.append((
            raw_hit,
            "EPA_OFFICIAL_HITCALL"
        ))

    if not label_columns:
        continue

    columns = [
        sid, spid, chid, aeid, aenm
    ] + [item[0] for item in label_columns]

    rows_seen = 0
    frames_before = len(activity_frames)

    try:

        for chunk in iter_table(path, columns):

            rows_seen += len(chunk)

            direct_sid = pd.Series(
                None, index=chunk.index, dtype=object
            )

            mapped_spid = direct_sid.copy()
            mapped_chid = direct_sid.copy()

            if sid is not None:
                direct_sid = chunk[sid].map(normalize_sid)

            if spid is not None:

                mapped_spid = (
                    chunk[spid]
                    .astype(str)
                    .str.strip()
                    .map(spid_map)
                )

            if chid is not None:

                mapped_chid = (
                    chunk[chid]
                    .astype(str)
                    .str.strip()
                    .map(chid_map)
                )

            mapping_conflict = (
                (
                    direct_sid.notna()
                    & mapped_spid.notna()
                    & (direct_sid != mapped_spid)
                )
                | (
                    direct_sid.notna()
                    & mapped_chid.notna()
                    & (direct_sid != mapped_chid)
                )
                | (
                    mapped_spid.notna()
                    & mapped_chid.notna()
                    & (mapped_spid != mapped_chid)
                )
            )

            resolved_sid = (
                direct_sid
                .combine_first(mapped_spid)
                .combine_first(mapped_chid)
            )

            resolved_sid.loc[mapping_conflict] = None

            if aeid is not None:

                resolved_assay = chunk[aeid].map(
                    normalize_assay
                )

            elif aenm is not None:

                resolved_assay = (
                    chunk[aenm]
                    .astype(str)
                    .str.strip()
                    .map(assay_name_map)
                )

            else:

                resolved_assay = pd.Series(
                    inferred_assay,
                    index=chunk.index
                )

            if aeid is not None and aenm is not None:

                name_assay = (
                    chunk[aenm]
                    .astype(str)
                    .str.strip()
                    .map(assay_name_map)
                )

                mismatch = (
                    resolved_assay.notna()
                    & name_assay.notna()
                    & (resolved_assay != name_assay)
                )

                resolved_assay.loc[mismatch] = None

            for column, label_type in label_columns:

                frame = pd.DataFrame({
                    "DTXSID": resolved_sid,
                    "assay_id": resolved_assay,
                    "raw_activity_value": chunk[column],
                    "sample_id": (
                        chunk[spid]
                        if spid is not None
                        else None
                    )
                })

                append_activity(
                    frame,
                    path,
                    label_type,
                    column
                )

        label_source_inventory.append({
            "source_file": str(path),
            "source": source,
            "rows_inspected": rows_seen,
            "label_columns": str(label_columns),
            "retained_chunks": (
                len(activity_frames) - frames_before
            )
        })

        log(f"Inspected activity table: {path.name}")
        log(f"  Records inspected: {rows_seen:,}")

    except Exception as exc:

        warn("long_activity_recovery", f"{path.name}: {exc}")

# =============================================================================
# 16. RECOVER WIDE EPA HITCALL MATRICES
# =============================================================================

section("RECOVERING EPA CHEMICAL-BY-ASSAY HITCALL MATRICES")

for info in recognized_tables:

    if info["source"] != "EPA_V4_1_RESOURCE":
        continue

    path = Path(info["file"])

    lower = path.name.lower()

    if not any(token in lower for token in [
        "hitcall", "hitc"
    ]):
        continue

    if info["assay_col"] is not None:
        continue

    if info["hitcall_col"] is not None:
        continue

    sid = info["sid_col"]

    if sid is None:
        continue

    matrix_columns = {}

    for col in info["columns"]:

        if col == sid:
            continue

        text = str(col).strip()

        aid = assay_name_map.get(text)

        if aid in TARGET_ASSAYS:

            matrix_columns[col] = aid

    # Require multiple mapped endpoint names to avoid
    # treating unrelated numeric tables as activity matrices.

    if len(matrix_columns) < 2:
        continue

    try:

        log(
            f"Wide activity matrix: {path.name} "
            f"| mapped assays: {len(matrix_columns)}"
        )

        for chunk in iter_table(
            path,
            [sid] + list(matrix_columns)
        ):

            chunk["DTXSID"] = chunk[sid].map(normalize_sid)

            chunk = chunk[
                chunk["DTXSID"].isin(TARGET_SIDS)
            ]

            if chunk.empty:
                continue

            long = chunk.melt(
                id_vars=["DTXSID"],
                value_vars=list(matrix_columns),
                var_name="assay_name",
                value_name="raw_activity_value"
            )

            long["assay_id"] = long["assay_name"].map(
                matrix_columns
            )

            long["sample_id"] = None

            # Preserve numeric measurements only here.
            # Missing cells and special sentinel values
            # remain unclassified.

            append_activity(
                long[[
                    "DTXSID",
                    "assay_id",
                    "raw_activity_value",
                    "sample_id"
                ]],
                path,
                "EPA_OFFICIAL_HITCALL",
                "wide_hitcall_matrix"
            )

    except Exception as exc:

        warn("wide_activity_recovery", f"{path.name}: {exc}")

save_csv(
    label_source_inventory,
    "16_ACTIVITY_SOURCE_INVENTORY.csv"
)

# =============================================================================
# 17. CONSOLIDATE ORIGINAL EXPERIMENTAL VALUES
# =============================================================================

section("CONSOLIDATING RECOVERED EXPERIMENTAL ACTIVITY RECORDS")

activity_columns = [
    "DTXSID",
    "assay_id",
    "raw_activity_value",
    "sample_id",
    "source_file",
    "label_source",
    "source_label_column",
    "activity_value",
    "has_experimental_spectrum"
]

if activity_frames:

    activity = pd.concat(
        activity_frames,
        ignore_index=True
    ).drop_duplicates()

else:

    activity = pd.DataFrame(columns=activity_columns)

save_csv(
    activity,
    "ALL_RECOVERED_EXPERIMENTAL_ACTIVITY.csv",
    ACTIVITY_DIR
)

log(f"Recovered activity records: {len(activity):,}")

if not activity.empty:

    log(
        activity.groupby("label_source")
        .size()
        .to_string()
    )

else:

    warn(
        "activity_recovery",
        "No recognized experimental label records were recovered."
    )

# =============================================================================
# 18. GENERATE SEPARATE BINARY LABEL CANDIDATES
# =============================================================================

section("DERIVING EXPLICIT BINARY ACTIVITY LABEL CANDIDATES")

activity["binary_label"] = np.nan

activity["label_status"] = "UNRESOLVED"

curated_mask = (
    activity["label_source"]
    == "ORIGINAL_CURATED_CANDIDATE"
)

epa_mask = (
    activity["label_source"]
    == "EPA_OFFICIAL_HITCALL"
)

values = pd.to_numeric(
    activity["activity_value"],
    errors="coerce"
)

# Existing curated labels must be explicitly binary.
# Their original processing provenance still requires review.

activity.loc[
    curated_mask & values.eq(1),
    "binary_label"
] = 1

activity.loc[
    curated_mask & values.eq(0),
    "binary_label"
] = 0

# EPA-derived candidate labels use the explicitly documented
# conservative rule configured above.

valid_epa = epa_mask & values.between(0, 1)

activity.loc[
    valid_epa & values.ge(EPA_ACTIVE_THRESHOLD),
    "binary_label"
] = 1

activity.loc[
    valid_epa & values.le(EPA_INACTIVE_THRESHOLD),
    "binary_label"
] = 0

activity.loc[
    activity["binary_label"].notna(),
    "label_status"
] = "BINARY_CANDIDATE"

activity.loc[
    valid_epa
    & values.gt(EPA_INACTIVE_THRESHOLD)
    & values.lt(EPA_ACTIVE_THRESHOLD),
    "label_status"
] = "INTERMEDIATE_EPA_HITCALL"

activity.loc[
    values.isna(),
    "label_status"
] = "MISSING_OR_NONNUMERIC"

activity.loc[
    values.notna() & ~values.between(0, 1),
    "label_status"
] = "OUT_OF_RANGE_OR_SENTINEL"

save_csv(
    activity,
    "EXPERIMENTAL_ACTIVITY_WITH_BINARY_CANDIDATES.csv",
    ACTIVITY_DIR
)

status_summary = (
    activity.groupby(
        ["label_source", "label_status"],
        dropna=False
    )
    .size()
    .reset_index(name="records")
)

save_csv(
    status_summary,
    "17_ACTIVITY_LABEL_STATUS_SUMMARY.csv"
)

log(status_summary.to_string(index=False))

# =============================================================================
# 19. RESOLVE REPEATED AND CONFLICTING ASSAY LABELS
# =============================================================================

section("RESOLVING CHEMICAL-ASSAY LABEL CONFLICTS")

consensus_rows = []
conflict_rows = []
ambiguous_rows = []

for (
    source, sid, aid
), group in activity.groupby(
    ["label_source", "DTXSID", "assay_id"]
):

    labels = sorted(
        set(group["binary_label"].dropna().astype(int))
    )

    statuses = set(group["label_status"])

    base = {
        "label_source": source,
        "DTXSID": sid,
        "assay_id": int(aid),
        "experimental_records": len(group),
        "source_files": ";".join(
            sorted(set(group["source_file"]))
        )
    }

    if len(labels) > 1:

        conflict_rows.append({
            **base,
            "conflicting_labels": str(labels)
        })

        continue

    # An intermediate measured response is not silently
    # ignored when other observations are binary.

    if "INTERMEDIATE_EPA_HITCALL" in statuses:

        ambiguous_rows.append({
            **base,
            "reason": "Intermediate EPA activity observation"
        })

        continue

    if len(labels) != 1:
        continue

    consensus_rows.append({
        **base,
        "binary_label": labels[0],
        "original_curation_verified": False,
        "ready_for_training": False
    })

consensus = pd.DataFrame(
    consensus_rows,
    columns=[
        "label_source",
        "DTXSID",
        "assay_id",
        "experimental_records",
        "source_files",
        "binary_label",
        "original_curation_verified",
        "ready_for_training"
    ]
)

save_csv(
    conflict_rows,
    "18_CONFLICTING_CHEMICAL_ASSAY_LABELS.csv"
)

save_csv(
    ambiguous_rows,
    "19_AMBIGUOUS_CHEMICAL_ASSAY_LABELS.csv"
)

save_csv(
    consensus,
    "CONSISTENT_BINARY_ACTIVITY_CANDIDATES.csv",
    ACTIVITY_DIR
)

log(f"Consistent chemical-assay candidates: {len(consensus):,}")
log(f"Conflicting chemical-assay groups: {len(conflict_rows):,}")
log(f"Ambiguous chemical-assay groups: {len(ambiguous_rows):,}")

# =============================================================================
# 20. MATCH EXPERIMENTAL LABELS TO CHEMICAL STRUCTURES
# =============================================================================

section("MATCHING EXPERIMENTAL LABELS TO RECOVERED MS/MS")

matched = consensus.merge(
    spectral_identity,
    on="DTXSID",
    how="inner"
)

matched = matched.merge(
    membership,
    on=["DTXSID", "assay_id"],
    how="inner"
)

# Exclude contradictory responses associated with different
# DTXSIDs belonging to the same connectivity group.

group_conflicts = []

for (
    source, aid, chemical_group
), group in matched.groupby([
    "label_source",
    "assay_id",
    "chemical_group"
]):

    labels = set(group["binary_label"])

    if len(labels) > 1:

        group_conflicts.append({
            "label_source": source,
            "assay_id": aid,
            "chemical_group": chemical_group,
            "DTXSIDs": ";".join(
                sorted(group["DTXSID"].unique())
            ),
            "labels": str(sorted(labels))
        })

conflict_keys = {
    (
        row["label_source"],
        row["assay_id"],
        row["chemical_group"]
    )
    for row in group_conflicts
}

if not matched.empty:

    keys = list(zip(
        matched["label_source"],
        matched["assay_id"],
        matched["chemical_group"]
    ))

    matched = matched.loc[
        [key not in conflict_keys for key in keys]
    ].copy()

save_csv(
    group_conflicts,
    "20_CONNECTIVITY_GROUP_ACTIVITY_CONFLICTS.csv"
)

matched = matched.drop_duplicates(
    subset=[
        "label_source",
        "assay_id",
        "DTXSID",
        "inchikey"
    ]
)

save_csv(
    matched,
    "PAIRED_CHEMICAL_ASSAY_ACTIVITY_CANDIDATES.csv",
    PAIRED_DIR
)

log(f"Matched chemical-assay labels: {len(matched):,}")

log(
    f"Matched independent chemical groups: "
    f"{matched['chemical_group'].nunique():,}"
)

log(
    f"Conflicting connectivity groups excluded: "
    f"{len(group_conflicts):,}"
)

# =============================================================================
# 21. CREATE NORMALIZED SPECTRAL LINKS
# =============================================================================

section("CREATING SPECTRUM-CHEMICAL LINKAGE TABLE")

# Avoid creating millions of duplicated MS/MS peak records.
# Store spectral data once and link by full InChIKey.

spectral_links = target_spectra[[
    "spectrum_id",
    "inchikey",
    "chemical_group"
]].drop_duplicates()

save_csv(
    spectral_links,
    "SPECTRUM_CHEMICAL_LINKAGE.csv",
    PAIRED_DIR
)

spectral_counts = (
    spectral_links.groupby("inchikey")["spectrum_id"]
    .nunique()
    .to_dict()
)

log(f"Reusable spectral links: {len(spectral_links):,}")

# The following two tables together constitute the
# normalized paired-data representation:
#
# PAIRED_CHEMICAL_ASSAY_ACTIVITY_CANDIDATES.csv
# SPECTRUM_CHEMICAL_LINKAGE.csv
#
# Join on full InChIKey when constructing each assay dataset.

# =============================================================================
# 22. ASSESS ALL 490 ASSAYS
# =============================================================================

section("ASSAY-SPECIFIC CLASSIFICATION DATA AVAILABILITY")

availability_rows = []

LABEL_SOURCES = [
    "ORIGINAL_CURATED_CANDIDATE",
    "EPA_OFFICIAL_HITCALL"
]

original_counts = (
    membership.groupby("assay_id")["DTXSID"]
    .nunique()
    .to_dict()
)

potential_groups = (
    spectral_membership.merge(
        spectral_identity,
        on="DTXSID",
        how="inner"
    )
    .groupby("assay_id")["chemical_group"]
    .nunique()
    .to_dict()
)

for label_source in LABEL_SOURCES:

    source_data = matched[
        matched["label_source"] == label_source
    ]

    for aid in sorted(TARGET_ASSAYS):

        assay_data = source_data[
            source_data["assay_id"] == aid
        ]

        group_data = assay_data[[
            "chemical_group",
            "binary_label"
        ]].drop_duplicates()

        n_groups = group_data["chemical_group"].nunique()

        n_active = group_data.loc[
            group_data["binary_label"] == 1,
            "chemical_group"
        ].nunique()

        n_inactive = group_data.loc[
            group_data["binary_label"] == 0,
            "chemical_group"
        ].nunique()

        n_spectra = sum(
            spectral_counts.get(key, 0)
            for key in assay_data["inchikey"].unique()
        )

        minimum_feasible = (
            n_groups >= MIN_CHEMICALS
            and n_active >= MIN_ACTIVE
            and n_inactive >= MIN_INACTIVE
        )

        preferred_feasible = (
            n_groups >= PREFERRED_CHEMICALS
            and n_active >= PREFERRED_ACTIVE
            and n_inactive >= PREFERRED_INACTIVE
        )

        availability_rows.append({
            "label_source": label_source,
            "assay_id": aid,
            "assay_name": assay_lookup.get(aid, ""),
            "original_selected_DTXSIDs": (
                original_counts.get(aid, 0)
            ),
            "potential_spectral_chemical_groups": (
                potential_groups.get(aid, 0)
            ),
            "labeled_DTXSIDs": (
                assay_data["DTXSID"].nunique()
            ),
            "labeled_unique_structures": (
                assay_data["inchikey"].nunique()
            ),
            "independent_chemical_groups": n_groups,
            "active_chemical_groups": n_active,
            "inactive_chemical_groups": n_inactive,
            "active_fraction": (
                n_active / n_groups
                if n_groups else np.nan
            ),
            "eligible_spectra": n_spectra,
            "minimum_sample_size_feasible": minimum_feasible,
            "preferred_sample_size_feasible": preferred_feasible,
            "training_ready": False
        })

availability = pd.DataFrame(availability_rows)

save_csv(
    availability,
    "21_ALL_ASSAY_CLASSIFICATION_AVAILABILITY.csv"
)

# =============================================================================
# 23. PRELIMINARY FEASIBILITY SUMMARY
# =============================================================================

section("PRELIMINARY CLASSIFICATION MODELING FEASIBILITY")

feasibility_rows = []

for label_source in LABEL_SOURCES:

    subset = availability[
        availability["label_source"] == label_source
    ]

    result = {
        "label_source": label_source,
        "assays_evaluated": len(subset),
        "assays_with_any_labels": int(
            subset["independent_chemical_groups"].gt(0).sum()
        ),
        "assays_with_both_classes": int(
            (
                subset["active_chemical_groups"].gt(0)
                & subset["inactive_chemical_groups"].gt(0)
            ).sum()
        ),
        "assays_with_at_least_100_groups": int(
            subset["independent_chemical_groups"].ge(100).sum()
        ),
        "assays_with_at_least_300_groups": int(
            subset["independent_chemical_groups"].ge(300).sum()
        ),
        "assays_with_at_least_500_groups": int(
            subset["independent_chemical_groups"].ge(500).sum()
        ),
        "assays_meeting_minimum_class_counts": int(
            subset["minimum_sample_size_feasible"].sum()
        ),
        "assays_meeting_preferred_class_counts": int(
            subset["preferred_sample_size_feasible"].sum()
        ),
        "median_activity_fraction": (
            subset["active_fraction"].median()
        )
    }

    feasibility_rows.append(result)

    log(f"\n{label_source}")

    for key, value in result.items():
        log(f"  {key}: {value}")

feasibility = pd.DataFrame(feasibility_rows)

save_csv(
    feasibility,
    "22_CLASSIFICATION_FEASIBILITY_SUMMARY.csv"
)

minimum_assays = availability[
    availability["minimum_sample_size_feasible"]
].sort_values(
    ["label_source", "independent_chemical_groups"],
    ascending=[True, False]
)

preferred_assays = availability[
    availability["preferred_sample_size_feasible"]
].sort_values(
    ["label_source", "independent_chemical_groups"],
    ascending=[True, False]
)

save_csv(
    minimum_assays,
    "23_MINIMUM_FEASIBLE_ASSAYS.csv"
)

save_csv(
    preferred_assays,
    "24_PREFERRED_FEASIBLE_ASSAYS.csv"
)

log("\nTop 20 candidate assays:")

display_columns = [
    "label_source",
    "assay_id",
    "assay_name",
    "independent_chemical_groups",
    "active_chemical_groups",
    "inactive_chemical_groups",
    "eligible_spectra"
]

log(
    availability.sort_values(
        "independent_chemical_groups",
        ascending=False
    )[display_columns]
    .head(20)
    .to_string(index=False)
)

# =============================================================================
# 24. COMPARE ORIGINAL AND EPA-DERIVED LABELS
# =============================================================================

section("COMPARING ORIGINAL AND EPA-DERIVED ACTIVITY LABELS")

original_labels = consensus[
    consensus["label_source"] == "ORIGINAL_CURATED_CANDIDATE"
][["DTXSID", "assay_id", "binary_label"]].rename(
    columns={"binary_label": "original_curated_label"}
)

epa_labels = consensus[
    consensus["label_source"] == "EPA_OFFICIAL_HITCALL"
][["DTXSID", "assay_id", "binary_label"]].rename(
    columns={"binary_label": "epa_derived_label"}
)

comparison = original_labels.merge(
    epa_labels,
    on=["DTXSID", "assay_id"],
    how="inner"
)

comparison["labels_agree"] = (
    comparison["original_curated_label"]
    == comparison["epa_derived_label"]
)

save_csv(
    comparison,
    "25_ORIGINAL_VS_EPA_LABEL_COMPARISON.csv"
)

if len(comparison):

    agreement = float(comparison["labels_agree"].mean())

else:
    agreement = None

log(f"Comparable chemical-assay pairs: {len(comparison):,}")
log(f"Observed label agreement: {agreement}")

# =============================================================================
# 25. MISSING LABELS AND REMAINING GAPS
# =============================================================================

section("IDENTIFYING REMAINING LABEL RECOVERY GAPS")

labeled_pairs = consensus[[
    "DTXSID",
    "assay_id"
]].drop_duplicates()

coverage = spectral_membership.merge(
    labeled_pairs.assign(label_available=True),
    on=["DTXSID", "assay_id"],
    how="left"
)

missing_labels = coverage[
    coverage["label_available"].isna()
].drop(columns=["label_available"])

save_csv(
    missing_labels,
    "26_MISSING_SPECTRAL_ASSAY_LABELS.csv"
)

gaps = [
    {
        "issue": "Original pytcpl curation",
        "resolved": False,
        "action": (
            "Verify provenance of recovered hitcall_c tables "
            "or reproduce published pytcpl processing."
        )
    },
    {
        "issue": "EPA-derived labels",
        "resolved": bool(
            len(consensus[
                consensus["label_source"]
                == "EPA_OFFICIAL_HITCALL"
            ])
        ),
        "action": (
            "Review EPA data schemas, flags, thresholds "
            "and replicate aggregation."
        )
    },
    {
        "issue": "Missing spectrally supported assay labels",
        "resolved": missing_labels.empty,
        "action": (
            "Recover remaining processed activity records "
            "without assigning untested chemicals inactive."
        )
    },
    {
        "issue": "Model training readiness",
        "resolved": False,
        "action": (
            "Verify experimental label provenance, "
            "finalize inclusion rules and grouped splits."
        )
    }
]

save_csv(gaps, "27_REMAINING_RECOVERY_GAPS.csv")

save_csv(
    SKIPPED_FILES,
    "28_SKIPPED_OR_UNSUPPORTED_FILES.csv"
)

save_csv(
    ERRORS,
    "29_CODE_03B_ERRORS_AND_WARNINGS.csv"
)

# =============================================================================
# 26. FINAL SUMMARY
# =============================================================================

section("CODE 3B FINAL SUMMARY")

original_consensus = consensus[
    consensus["label_source"] == "ORIGINAL_CURATED_CANDIDATE"
]

epa_consensus = consensus[
    consensus["label_source"] == "EPA_OFFICIAL_HITCALL"
]

original_matched = matched[
    matched["label_source"] == "ORIGINAL_CURATED_CANDIDATE"
]

epa_matched = matched[
    matched["label_source"] == "EPA_OFFICIAL_HITCALL"
]

summary = {
    "run_id": RUN_ID,
    "epa_database_version": "4.1",
    "epa_database_doi": EPA_DOI,

    "original_selected_DTXSIDs": len(TARGET_SIDS),
    "original_assays": len(TARGET_ASSAYS),
    "original_chemical_assay_memberships": len(membership),

    "resolved_DTXSIDs": identity["DTXSID"].nunique(),
    "identity_conflicts_excluded": len(conflicting_sids),

    "available_experimental_spectra": len(target_spectra),

    "available_unique_structures": (
        target_spectra["inchikey"].nunique()
    ),

    "available_independent_chemical_groups": (
        target_spectra["chemical_group"].nunique()
    ),

    "spectrally_supported_memberships": len(spectral_membership),

    "official_epa_files_discovered": len(epa_files),
    "official_epa_files_retrieved": len(downloaded_files),

    "recognized_tables": len(recognized_tables),

    "original_label_processing_source_lines": (
        len(SOURCE_EVIDENCE)
    ),

    "epa_spid_mappings": len(spid_map),
    "epa_chid_mappings": len(chid_map),

    "all_recovered_activity_records": len(activity),

    "original_curated_binary_candidates": len(original_consensus),

    "epa_binary_candidates": len(epa_consensus),

    "chemical_assay_conflicts_excluded": len(conflict_rows),

    "ambiguous_chemical_assays_excluded": len(ambiguous_rows),

    "connectivity_group_conflicts_excluded": len(group_conflicts),

    "original_curated_matched_records": len(original_matched),

    "epa_matched_records": len(epa_matched),

    "original_curated_matched_chemical_groups": (
        original_matched["chemical_group"].nunique()
    ),

    "epa_matched_chemical_groups": (
        epa_matched["chemical_group"].nunique()
    ),

    "assays_meeting_minimum_sample_criteria": {
        source: int(
            availability.loc[
                availability["label_source"] == source,
                "minimum_sample_size_feasible"
            ].sum()
        )
        for source in LABEL_SOURCES
    },

    "assays_meeting_preferred_sample_criteria": {
        source: int(
            availability.loc[
                availability["label_source"] == source,
                "preferred_sample_size_feasible"
            ].sum()
        )
        for source in LABEL_SOURCES
    },

    "missing_spectral_assay_labels": len(missing_labels),

    "original_vs_epa_comparison_pairs": len(comparison),
    "original_vs_epa_agreement": agreement,

    "epa_active_threshold": EPA_ACTIVE_THRESHOLD,

    "epa_inactive_threshold": EPA_INACTIVE_THRESHOLD,

    "original_curated_label_candidates_recovered": (
        len(original_consensus) > 0
    ),

    "epa_activity_labels_recovered": len(epa_consensus) > 0,

    "original_pytcpl_curation_reproduced": False,

    "experimental_label_provenance_fully_verified": False,

    "classification_ready": False,

    "model_training_performed": False,

    "massbank_download_performed": False,

    "sirius_processing_performed": False,

    "warnings": len(ERRORS),

    "runtime_minutes": round(
        (time.time() - START_TIME) / 60, 2
    )
}

summary_path = save_json(
    summary,
    "30_FINAL_CODE_03B_SUMMARY.json"
)

save_csv(
    [{"parameter": key, "value": value}
     for key, value in summary.items()],
    "30_FINAL_CODE_03B_SUMMARY.csv"
)

save_json(
    summary,
    "LATEST_CODE_03B_SUMMARY.json",
    INVENTORY_DIR
)

for key, value in summary.items():
    log(f"{key}: {value}")

# =============================================================================
# 27. SAVE CONFIGURATION FOR SUBSEQUENT CODES
# =============================================================================

configuration = {
    "run_id": RUN_ID,
    "development_directory": str(ROOT),
    "code_03_directory": str(CODE03_DIR),
    "code_03a2_directory": str(CODE03A2_DIR),
    "code_03b_directory": str(CODE_DIR),

    "epa_database_doi": EPA_DOI,
    "epa_directory": str(EPA_DIR),

    "activity_directory": str(ACTIVITY_DIR),
    "paired_directory": str(PAIRED_DIR),

    "original_membership": str(MEMBERSHIP_FILE),
    "original_assay_metadata": str(ASSAY_FILE),

    "spectral_metadata": str(SPECTRAL_METADATA_FILE),
    "spectral_peak_arrays": str(SPECTRAL_PEAK_FILE),
    "spectral_mgf": str(SPECTRAL_MGF_FILE),

    "all_experimental_activity": str(
        ACTIVITY_DIR
        / "ALL_RECOVERED_EXPERIMENTAL_ACTIVITY.csv"
    ),

    "binary_activity_candidates": str(
        ACTIVITY_DIR
        / "CONSISTENT_BINARY_ACTIVITY_CANDIDATES.csv"
    ),

    "paired_chemical_assay_data": str(
        PAIRED_DIR
        / "PAIRED_CHEMICAL_ASSAY_ACTIVITY_CANDIDATES.csv"
    ),

    "spectral_linkage": str(
        PAIRED_DIR
        / "SPECTRUM_CHEMICAL_LINKAGE.csv"
    ),

    "assay_availability": str(
        CODE_DIR
        / "21_ALL_ASSAY_CLASSIFICATION_AVAILABILITY.csv"
    ),

    "final_summary": str(summary_path),

    "classification_ready": False
}

save_json(
    configuration,
    "31_CODE_03B_CONFIGURATION.json"
)

save_json(
    configuration,
    "LATEST_CODE_03B_CONFIGURATION.json",
    INVENTORY_DIR
)

# =============================================================================
# 28. CREATE COMPACT RESULTS PACKAGE
# =============================================================================

section("PREPARING RESULTS PACKAGE")

RESULTS_ZIP = LOCAL_DIR / "CODE_03B_RESULTS.zip"

with zipfile.ZipFile(
    RESULTS_ZIP,
    "w",
    compression=zipfile.ZIP_DEFLATED
) as archive:

    for path in CODE_DIR.rglob("*"):

        if path.is_file():

            archive.write(
                path,
                arcname=(
                    "REPORTS/"
                    + str(path.relative_to(CODE_DIR))
                )
            )

    archive.write(
        LOG_FILE,
        arcname=f"LOGS/{LOG_FILE.name}"
    )

PERSISTENT_ZIP = (
    CODE_DIR.parent
    / f"CODE_03B_RESULTS_{RUN_ID}.zip"
)

shutil.copy2(RESULTS_ZIP, PERSISTENT_ZIP)

if digest_file(RESULTS_ZIP) != digest_file(PERSISTENT_ZIP):

    raise RuntimeError(
        "Persistent results ZIP verification failed."
    )

section("CODE 3B COMPLETED")

log(f"Full report directory: {CODE_DIR}")
log(f"Experimental activity data: {ACTIVITY_DIR}")
log(f"Paired-data directory: {PAIRED_DIR}")

log("\nIMPORTANT RESULTS:")

for filename in [
    "06_ORIGINAL_LABEL_PROCESSING_EVIDENCE.csv",
    "09_OFFICIAL_EPA_AVAILABLE_FILES.csv",
    "11_EPA_DOWNLOAD_MANIFEST.csv",
    "13_EXPERIMENTAL_TABLE_SCHEMA_INVENTORY.csv",
    "16_ACTIVITY_SOURCE_INVENTORY.csv",
    "17_ACTIVITY_LABEL_STATUS_SUMMARY.csv",
    "21_ALL_ASSAY_CLASSIFICATION_AVAILABILITY.csv",
    "22_CLASSIFICATION_FEASIBILITY_SUMMARY.csv",
    "23_MINIMUM_FEASIBLE_ASSAYS.csv",
    "24_PREFERRED_FEASIBLE_ASSAYS.csv",
    "25_ORIGINAL_VS_EPA_LABEL_COMPARISON.csv",
    "29_CODE_03B_ERRORS_AND_WARNINGS.csv",
    "30_FINAL_CODE_03B_SUMMARY.csv"
]:
    log(filename)

if len(consensus) == 0:

    log("\nSTATUS: LABEL RECOVERY INCOMPLETE")

    log(
        "No experimental binary labels could be established "
        "from the recognized available tables."
    )

    log(
        "The existing spectral database remains intact."
    )

    log("\nOfficial EPA summary-file location:")
    log(EPA_SUMMARY_URL)

    log("\nIf automatic download failed, download the official")
    log("invitroDB v4.1 summary files and place them in:")
    log(MANUAL_DIR)

else:

    log("\nSTATUS: EXPERIMENTAL LABEL CANDIDATES RECOVERED")

    log(
        "Review label provenance and assay class counts "
        "before training."
    )

log("\nNo toxicity labels invented.")
log("No missing measurements classified as inactive.")
log("No MassBank downloads.")
log("No SIRIUS processing.")
log("No model training.")

log("\nRESULTS ZIP CREATED:")

log(RESULTS_ZIP)

log("\nPersistent Google Drive copy:")

log(PERSISTENT_ZIP)

log("\nDownload results using:")

log("from google.colab import files")

log(f"files.download({str(RESULTS_ZIP)!r})")
