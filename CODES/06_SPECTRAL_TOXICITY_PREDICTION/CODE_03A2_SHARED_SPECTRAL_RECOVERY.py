
# ================================================================
# CODE 3A-2
# COMPLETE EXPERIMENTAL MS/MS SPECTRAL RECOVERY
#
# MS2Tox       : Regression
# MLinvitroTox : Classification
#
# Uses verified MassBank 2026.11 bulk archive
#
# CORRECTIONS:
# 1. Separate study-specific chemical populations
# 2. No unrestricted repository-wide chemical search
# 3. No cross-study chemical identity conflicts
# 4. No additional MassBank downloads
# 5. Consolidation of previous experimental spectra
# 6. Strict chemical identity and spectral quality screening
#
# NO SIRIUS
# NO MODEL TRAINING
# NO TOXICITY PREDICTION
# ================================================================

from pathlib import Path
from datetime import datetime
from collections import Counter, defaultdict
from functools import lru_cache

import os
import re
import sys
import json
import time
import shutil
import hashlib
import zipfile
import subprocess
import importlib.util

import numpy as np
import pandas as pd

from google.colab import drive

# ================================================================
# 0. INITIALIZATION
# ================================================================

START = time.time()
RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")

if not Path("/content/drive/MyDrive").exists():
    drive.mount("/content/drive")

STUDY_DIR = Path(
    "/content/drive/MyDrive/Colab Notebooks/"
    "NEW PLASTIC STUDY"
)

TOX_DIR = STUDY_DIR / "TOXICITY_STUDY"

DEV_DIR = (
    TOX_DIR /
    "SPECTRAL_TOXICITY_MODEL_DEVELOPMENT"
)

assert DEV_DIR.is_dir(), (
    "Spectral toxicity development directory not found."
)

INVENTORY_DIR = DEV_DIR / "00_DATA_INVENTORY"

EXPERIMENTAL_DIR = (
    DEV_DIR / "01_EXPERIMENTAL_TOXICITY_DATA"
)

SPECTRAL_DIR = DEV_DIR / "02_MASSBANK_SPECTRA"

SHARED_DIR = (
    SPECTRAL_DIR / "SHARED_BULK_LIBRARY"
)

ARCHIVE_DIR = SHARED_DIR / "OFFICIAL_RELEASES"

REPORT_DIR = (
    INVENTORY_DIR /
    "CODE_03A2_COMPLETE_SPECTRAL_RECOVERY" /
    RUN_ID
)

OUTPUT_DIR = (
    SHARED_DIR /
    "COMPLETE_PROCESSED_LIBRARY" /
    RUN_ID
)

MS_OUTPUT = (
    SPECTRAL_DIR /
    "MS2Tox" /
    "CODE_03A2" /
    RUN_ID
)

ML_OUTPUT = (
    SPECTRAL_DIR /
    "MLinvitroTox" /
    "CODE_03A2" /
    RUN_ID
)

LOCAL_DIR = Path(
    "/content/MASSBANK_CODE_03A2"
)

LOCAL_RUN = LOCAL_DIR / RUN_ID

for p in [
    REPORT_DIR,
    OUTPUT_DIR,
    MS_OUTPUT,
    ML_OUTPUT,
    LOCAL_DIR,
    LOCAL_RUN
]:
    p.mkdir(parents=True, exist_ok=True)

LOG_PATH = (
    REPORT_DIR /
    "CODE_03A2_EXECUTION_LOG.txt"
)

ERRORS = []

def log(message=""):

    message = str(message)

    print(message, flush=True)

    with open(
        LOG_PATH, "a", encoding="utf-8"
    ) as f:

        f.write(message + "\n")


def section(title):

    log()
    log("=" * 85)
    log(title)
    log("=" * 85)


def warn(stage, message):

    ERRORS.append({
        "stage": stage,
        "message": str(message)
    })

    log(f"WARNING | {stage} | {message}")


def save_csv(data, filename, directory=REPORT_DIR):

    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)

    path = directory / filename

    data.to_csv(path, index=False)

    return path


def save_json(data, path):

    with open(
        path, "w", encoding="utf-8"
    ) as f:

        json.dump(
            data, f,
            indent=2,
            default=str
        )


def file_hash(path, algorithm="sha256"):

    h = hashlib.new(algorithm)

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(8 * 1024 * 1024),
            b""
        ):

            h.update(block)

    return h.hexdigest()


def latest_run(parent):

    parent = Path(parent)

    if not parent.exists():
        return None

    runs = sorted([
        p for p in parent.iterdir()
        if p.is_dir()
        and re.fullmatch(
            r"\d{8}_\d{6}", p.name
        )
    ])

    return runs[-1] if runs else None


section("CODE 3A-2: COMPLETE SPECTRAL RECOVERY")

log(f"Run ID: {RUN_ID}")
log(f"Development directory: {DEV_DIR}")
log(f"Report directory: {REPORT_DIR}")
log(f"Shared output directory: {OUTPUT_DIR}")

log(
    f"Available local disk: "
    f"{shutil.disk_usage('/content').free / 1e9:.2f} GB"
)

# ================================================================
# 1. CONFIGURATION
# ================================================================

EXPECTED_MS_DTXSID = 2259
EXPECTED_ML_DTXSID = 5844

EXPECTED_PREVIOUS_ML_MAPPED = 5843

MIN_FRAGMENT_PEAKS = 5

ALLOWED_MODES = {
    "POSITIVE",
    "NEGATIVE"
}

# Conservative identity matching.
# Connectivity-only matches will be reported separately.
ALLOW_CONNECTIVITY_ONLY = False

# Both positive and negative spectra are recovered.
# Acquisition-specific filtering will occur later.

CONFIG = {
    "run_id": RUN_ID,
    "expected_MS2Tox_candidate_DTXSIDs": (
        EXPECTED_MS_DTXSID
    ),
    "expected_MLinvitroTox_selected_DTXSIDs": (
        EXPECTED_ML_DTXSID
    ),
    "minimum_fragment_peaks": MIN_FRAGMENT_PEAKS,
    "allowed_ion_modes": sorted(ALLOWED_MODES),
    "allow_connectivity_only": (
        ALLOW_CONNECTIVITY_ONLY
    ),
    "separate_study_crosswalks": True,
    "massbank_download_required": False,
    "model_training": False
}

save_json(
    CONFIG,
    REPORT_DIR /
    "01_CODE_03A2_CONFIGURATION.json"
)

# ================================================================
# 2. VERIFY EXISTING MASSBANK ARCHIVE
# ================================================================

section("VERIFYING EXISTING MASSBANK BULK ARCHIVE")

ARCHIVE_CONFIG = (
    ARCHIVE_DIR /
    "VERIFIED_MASSBANK_ARCHIVE.json"
)

assert ARCHIVE_CONFIG.exists(), (
    "Code 3A-1 verification file not found."
)

with open(ARCHIVE_CONFIG) as f:

    ARCHIVE_INFO = json.load(f)

PERSISTENT_ARCHIVE = Path(
    ARCHIVE_INFO["persistent_archive"]
)

EXPECTED_MD5 = ARCHIVE_INFO["published_md5"]

EXPECTED_BYTES = int(
    ARCHIVE_INFO["archive_bytes"]
)

MASSBANK_VERSION = str(
    ARCHIVE_INFO["version"]
)

assert PERSISTENT_ARCHIVE.exists()

assert (
    PERSISTENT_ARCHIVE.stat().st_size
    == EXPECTED_BYTES
)

assert (
    file_hash(
        PERSISTENT_ARCHIVE, "md5"
    )
    == EXPECTED_MD5
)

LOCAL_ARCHIVE = (
    Path("/content/MASSBANK_CODE_03A") /
    PERSISTENT_ARCHIVE.name
)

LOCAL_ARCHIVE.parent.mkdir(
    parents=True, exist_ok=True
)

if (
    not LOCAL_ARCHIVE.exists()
    or LOCAL_ARCHIVE.stat().st_size
       != EXPECTED_BYTES
    or file_hash(
        LOCAL_ARCHIVE, "md5"
    ) != EXPECTED_MD5
):

    shutil.copy2(
        PERSISTENT_ARCHIVE,
        LOCAL_ARCHIVE
    )

assert zipfile.is_zipfile(LOCAL_ARCHIVE)

assert (
    file_hash(LOCAL_ARCHIVE, "md5")
    == EXPECTED_MD5
)

log(f"MassBank release: {MASSBANK_VERSION}")
log(f"Archive: {LOCAL_ARCHIVE}")
log(f"Archive size: {EXPECTED_BYTES / 1e6:.3f} MB")
log("Official archive checksum: VERIFIED")
log("No new download required.")

# ================================================================
# 3. CHEMICAL IDENTIFIER UTILITIES
# ================================================================

section("VERIFYING CHEMICAL IDENTIFIER SOFTWARE")

if importlib.util.find_spec("rdkit") is None:

    subprocess.run(
        [
            sys.executable,
            "-m", "pip",
            "install", "-q", "rdkit"
        ],
        check=True
    )

from rdkit import Chem, RDLogger, rdBase

RDLogger.DisableLog("rdApp.*")

log(f"RDKit version: {rdBase.rdkitVersion}")

KEY_PATTERN = re.compile(
    r"^[A-Z]{14}-[A-Z]{10}-[A-Z]$"
)

SID_PATTERN = re.compile(
    r"^DTXSID\d+$"
)

def clean_key(value):

    value = str(value).strip().upper()

    return (
        value
        if KEY_PATTERN.fullmatch(value)
        else ""
    )


def clean_sid(value):

    value = str(value).strip().upper()

    return (
        value
        if SID_PATTERN.fullmatch(value)
        else ""
    )


@lru_cache(maxsize=100000)
def smiles_to_key(smiles):

    try:

        mol = Chem.MolFromSmiles(
            str(smiles).strip()
        )

        if mol is None:
            return ""

        return clean_key(
            Chem.MolToInchiKey(mol)
        )

    except Exception:

        return ""


@lru_cache(maxsize=100000)
def inchi_to_key(inchi):

    try:

        if str(inchi).startswith("InChI="):

            return clean_key(
                Chem.InchiToInchiKey(inchi)
            )

    except Exception:

        pass

    return ""


def norm_col(value):

    return re.sub(
        r"[^a-z0-9]",
        "",
        str(value).lower()
    )


def find_col(columns, candidates):

    lookup = {
        norm_col(c): c
        for c in columns
    }

    for candidate in candidates:

        if candidate in lookup:
            return lookup[candidate]

    return None


SID_ALIASES = [
    "dtxsid",
    "chemicaldtxsid",
    "dtxsidchemical",
    "dsstoxsubstanceid",
    "originaldtxsid",
    "matched_dtxsid".replace("_", ""),
    "targetdtxsid",
    "toxicitydtxsid"
]

KEY_ALIASES = [
    "inchikey",
    "fullinchikey",
    "standardinchikey",
    "chemicalinchikey",
    "inchikeyfull",
    "originalinchikey",
    "matchedinchikey",
    "targetinchikey",
    "toxicityinchikey",
    "computedinchikey"
]

SMILES_ALIASES = [
    "smiles",
    "smilesdesalted",
    "canonicalsmiles",
    "cleansmiles",
    "smilesclean",
    "isomericsmiles",
    "chemicalsmiles"
]

INCHI_ALIASES = [
    "inchi",
    "inchistring",
    "standardinchi"
]


def read_table(path):

    path = Path(path)

    if path.suffix.lower() == ".parquet":

        return pd.read_parquet(path)

    return pd.read_csv(
        path,
        sep=None,
        engine="python",
        dtype=str,
        keep_default_na=False,
        encoding="utf-8-sig"
    )


def get_schema(df):

    return {
        "sid": find_col(
            df.columns, SID_ALIASES
        ),
        "key": find_col(
            df.columns, KEY_ALIASES
        ),
        "smiles": find_col(
            df.columns, SMILES_ALIASES
        ),
        "inchi": find_col(
            df.columns, INCHI_ALIASES
        )
    }


def extract_identity_rows(
    df,
    source,
    allowed_sids=None
):

    schema = get_schema(df)

    sid_col = schema["sid"]
    key_col = schema["key"]
    smiles_col = schema["smiles"]
    inchi_col = schema["inchi"]

    columns = list(dict.fromkeys(
        c for c in schema.values()
        if c is not None
    ))

    if not columns:
        return []

    records = []

    for row in (
        df[columns]
        .drop_duplicates()
        .to_dict("records")
    ):

        sid = clean_sid(
            row.get(sid_col, "")
        )

        if (
            allowed_sids is not None
            and sid not in allowed_sids
        ):
            continue

        key = clean_key(
            row.get(key_col, "")
        )

        smiles = str(
            row.get(smiles_col, "")
        ).strip()

        inchi = str(
            row.get(inchi_col, "")
        ).strip()

        identity_method = "reported_inchikey"

        if not key and inchi:

            key = inchi_to_key(inchi)

            identity_method = "computed_from_inchi"

        if not key and smiles:

            key = smiles_to_key(smiles)

            identity_method = "computed_from_smiles"

        if not sid and not key:
            continue

        records.append({
            "dtxsid": sid,
            "inchikey": key,
            "smiles": smiles,
            "identity_method": identity_method,
            "source": str(source)
        })

    return records

# ================================================================
# 4. LOCATE PREVIOUS SUCCESSFUL CODE OUTPUTS
# ================================================================

section("LOCATING ORIGINAL CODE 2 AND CODE 3 OUTPUTS")

CODE02_REPORT = latest_run(
    INVENTORY_DIR /
    "CODE_02_PAIRED_SPECTRAL_TOXICITY"
)

CODE03_REPORT = latest_run(
    INVENTORY_DIR /
    "CODE_03_MLINVITROTOX_PAIRED_DATA"
)

assert CODE02_REPORT is not None

assert CODE03_REPORT is not None

CODE02_ID = CODE02_REPORT.name

CODE03_ID = CODE03_REPORT.name

CODE02_EXP = (
    EXPERIMENTAL_DIR /
    "MS2Tox" /
    "CODE_02" /
    CODE02_ID
)

CODE02_SPEC = (
    SPECTRAL_DIR /
    "MS2Tox" /
    "CODE_02" /
    CODE02_ID
)

CODE02_VALID = (
    DEV_DIR /
    "06_SPECTRAL_VALIDATION" /
    "MS2Tox" /
    "CODE_02" /
    CODE02_ID
)

CODE03_EXP = (
    EXPERIMENTAL_DIR /
    "MLinvitroTox" /
    "CODE_03" /
    CODE03_ID
)

CODE03_SPEC = (
    SPECTRAL_DIR /
    "MLinvitroTox" /
    "CODE_03" /
    CODE03_ID
)

CODE03_VALID = (
    DEV_DIR /
    "06_SPECTRAL_VALIDATION" /
    "MLinvitroTox" /
    "CODE_03" /
    CODE03_ID
)

MS_ROOTS = [
    p for p in [
        CODE02_REPORT,
        CODE02_EXP,
        CODE02_SPEC,
        CODE02_VALID
    ]
    if p.exists()
]

ML_ROOTS = [
    p for p in [
        CODE03_REPORT,
        CODE03_EXP,
        CODE03_SPEC,
        CODE03_VALID
    ]
    if p.exists()
]

# Include exact Code 3 directories if the earlier code
# used a different parent folder.

for root in [
    EXPERIMENTAL_DIR / "MLinvitroTox",
    SPECTRAL_DIR / "MLinvitroTox"
]:

    if root.exists():

        for p in root.rglob(CODE03_ID):

            if p.is_dir():

                ML_ROOTS.append(p)

ML_ROOTS = list(dict.fromkeys(ML_ROOTS))

for study, roots in [
    ("MS2Tox", MS_ROOTS),
    ("MLinvitroTox", ML_ROOTS)
]:

    log(f"\n{study} verified previous output roots:")

    for root in roots:
        log(root)

# Only search the outputs from the successful
# Code 2 and Code 3 runs.

def inventory_tables(roots):

    files = set()

    for root in roots:

        for path in root.rglob("*"):

            if (
                path.is_file()
                and path.suffix.lower()
                in {".csv", ".tsv", ".parquet"}
            ):

                files.add(path)

    return sorted(files)


MS_FILES = inventory_tables(MS_ROOTS)

ML_FILES = inventory_tables(ML_ROOTS)

log(f"Code 2 tables located: {len(MS_FILES)}")

log(f"Code 3 tables located: {len(ML_FILES)}")

save_csv(
    [
        {
            "study": study,
            "path": str(path),
            "bytes": path.stat().st_size
        }
        for study, files in [
            ("MS2Tox", MS_FILES),
            ("MLinvitroTox", ML_FILES)
        ]
        for path in files
    ],
    "02_PREVIOUS_OUTPUT_INVENTORY.csv"
)

# ================================================================
# 5. RECOVER ORIGINAL MS2TOX CHEMICAL POPULATION
# ================================================================

section("RECOVERING ORIGINAL MS2TOX CHEMICAL POPULATION")

MS_TARGET_FILES = [
    p for p in MS_FILES
    if p.name.upper()
    == "ALL_ORIGINAL_TOXICITY_CANDIDATES.CSV"
]

assert MS_TARGET_FILES, (
    "Original Code 2 toxicity candidate table not found. "
    "Do not substitute unrelated repository tables."
)

MS_TARGET_FILE = MS_TARGET_FILES[0]

MS_TARGET_DF = read_table(
    MS_TARGET_FILE
)

MS_TARGET_SCHEMA = get_schema(
    MS_TARGET_DF
)

log(f"Original toxicity table: {MS_TARGET_FILE}")

log(f"Original candidate rows: {len(MS_TARGET_DF):,}")

log(f"Columns: {list(MS_TARGET_DF.columns)}")

log(f"Detected identity schema: {MS_TARGET_SCHEMA}")

MS_TARGET_IDENTITIES = extract_identity_rows(
    MS_TARGET_DF,
    MS_TARGET_FILE
)

MS_SIDS = {
    row["dtxsid"]
    for row in MS_TARGET_IDENTITIES
    if row["dtxsid"]
}

MS_DIRECT_KEYS = {
    row["inchikey"]
    for row in MS_TARGET_IDENTITIES
    if row["inchikey"]
}

log(
    f"Original MS2Tox candidate DTXSIDs: "
    f"{len(MS_SIDS):,}"
)

log(
    f"Direct toxicity-associated full InChIKeys: "
    f"{len(MS_DIRECT_KEYS):,}"
)

if len(MS_SIDS) != EXPECTED_MS_DTXSID:

    warn(
        "MS2Tox_population",
        f"Expected {EXPECTED_MS_DTXSID} DTXSIDs, "
        f"recovered {len(MS_SIDS)}. "
        "Inspect the original toxicity table."
    )

    raise RuntimeError(
        "MS2Tox population count does not match "
        "the previously reported Code 2 population."
    )

MS_CROSSWALK_FILES = [
    p for p in MS_FILES
    if (
        "CHEMICAL_IDENTIFIER" in p.name.upper()
        or "CHEMICAL_CROSSWALK" in p.name.upper()
    )
    and "UNMATCHED" not in p.name.upper()
    and "CONNECTIVITY_ONLY" not in p.name.upper()
]

MS_CROSSWALK_ROWS = list(
    MS_TARGET_IDENTITIES
)

for path in MS_CROSSWALK_FILES:

    try:

        df = read_table(path)

        rows = extract_identity_rows(
            df,
            path,
            allowed_sids=MS_SIDS
        )

        MS_CROSSWALK_ROWS.extend(rows)

        log(
            f"MS2Tox crosswalk: {path.name} | "
            f"restricted identity rows: {len(rows):,}"
        )

    except Exception as e:

        warn(
            "MS2Tox_crosswalk",
            f"{path.name}: {e}"
        )

# ================================================================
# 6. RECOVER ORIGINAL MLINVITROTOX POPULATION
# ================================================================

section("RECOVERING ORIGINAL MLINVITROTOX CHEMICAL POPULATION")

# Inspect Code 3 output tables for the original
# chemical-assay associations.
#
# The original selected population is 5,844 DTXSIDs.
# Tables representing only recovered spectra must not
# be used to redefine this population.

ML_ASSOC_CANDIDATES = []

ML_SCHEMA_REPORT = []

for path in ML_FILES:

    name = path.name.lower()

    if not any(
        word in name
        for word in [
            "chemical",
            "assay",
            "selected",
            "crosswalk",
            "association"
        ]
    ):

        continue

    if any(
        word in name
        for word in [
            "unmatched",
            "error",
            "warning",
            "spectral_metadata",
            "spectra_metadata"
        ]
    ):

        continue

    try:

        df = read_table(path)

        schema = get_schema(df)

        sid_col = schema["sid"]

        assay_col = find_col(
            df.columns,
            [
                "assayid",
                "aeid",
                "sourceassayid",
                "sourceassaykey",
                "assayendpointid"
            ]
        )

        sids = set()

        if sid_col:

            sids = {
                x for x in
                df[sid_col].map(clean_sid)
                if x
            }

        assay_count = (
            df[assay_col].nunique()
            if assay_col
            else 0
        )

        report = {
            "file": str(path),
            "rows": len(df),
            "unique_DTXSIDs": len(sids),
            "assay_count": assay_count,
            "sid_column": sid_col,
            "key_column": schema["key"],
            "assay_column": assay_col
        }

        ML_SCHEMA_REPORT.append(report)

        if (
            len(sids) == EXPECTED_ML_DTXSID
            and assay_count == 490
        ):

            ML_ASSOC_CANDIDATES.append({
                "path": path,
                "sids": sids,
                "rows": len(df),
                "assay_count": assay_count
            })

    except Exception as e:

        warn(
            "MLinvitroTox_table_inspection",
            f"{path.name}: {e}"
        )

save_csv(
    ML_SCHEMA_REPORT,
    "03_MLINVITROTOX_TABLE_SCHEMA_INVENTORY.csv"
)

assert ML_ASSOC_CANDIDATES, (
    "Could not identify the original Code 3 table "
    "containing 5,844 selected DTXSIDs and 490 assays. "
    "Inspect 03_MLINVITROTOX_TABLE_SCHEMA_INVENTORY.csv."
)

# If multiple matching tables exist, require that
# they describe the same chemical population.

ML_ASSOC_CANDIDATES.sort(
    key=lambda x: abs(
        x["rows"] - 621027
    )
)

ML_SELECTED = ML_ASSOC_CANDIDATES[0]

ML_SIDS = ML_SELECTED["sids"]

for candidate in ML_ASSOC_CANDIDATES:

    assert candidate["sids"] == ML_SIDS, (
        "Conflicting Code 3 selected chemical populations."
    )

ML_ASSOC_FILE = ML_SELECTED["path"]

log(
    f"Original association table: "
    f"{ML_ASSOC_FILE}"
)

log(
    f"Original selected DTXSIDs: "
    f"{len(ML_SIDS):,}"
)

log(
    f"Chemical-assay association rows: "
    f"{ML_SELECTED['rows']:,}"
)

log(
    f"Original assay count: "
    f"{ML_SELECTED['assay_count']}"
)

# Recover identities exclusively for the selected
# 5,844 MLinvitroTox DTXSIDs.

ML_CROSSWALK_ROWS = []

ML_IDENTITY_SOURCES = []

for path in ML_FILES:

    name = path.name.lower()

    if not any(
        word in name
        for word in [
            "chemical",
            "crosswalk",
            "identifier",
            "association",
            "selected"
        ]
    ):

        continue

    if any(
        word in name
        for word in [
            "unmatched",
            "conflict",
            "error",
            "warning",
            "connectivity_only"
        ]
    ):

        continue

    try:

        df = read_table(path)

        schema = get_schema(df)

        if (
            schema["sid"] is None
            or not any([
                schema["key"],
                schema["smiles"],
                schema["inchi"]
            ])
        ):

            continue

        rows = extract_identity_rows(
            df,
            path,
            allowed_sids=ML_SIDS
        )

        if not rows:
            continue

        ML_CROSSWALK_ROWS.extend(rows)

        ML_IDENTITY_SOURCES.append({
            "file": str(path),
            "restricted_rows": len(rows),
            "mapped_DTXSIDs": len({
                row["dtxsid"]
                for row in rows
                if row["inchikey"]
            })
        })

    except Exception as e:

        warn(
            "MLinvitroTox_crosswalk",
            f"{path.name}: {e}"
        )

save_csv(
    ML_IDENTITY_SOURCES,
    "04_MLINVITROTOX_IDENTITY_SOURCE_INVENTORY.csv"
)

assert ML_CROSSWALK_ROWS, (
    "No original MLinvitroTox identity crosswalk recovered."
)

# ================================================================
# 7. RESOLVE CHEMICAL IDENTITIES SEPARATELY
# ================================================================

section("RESOLVING STUDY-SPECIFIC CHEMICAL IDENTITIES")

def resolve_study_crosswalk(
    study,
    selected_sids,
    identity_rows,
    direct_keys=None
):

    mapping = defaultdict(set)

    for row in identity_rows:

        sid = row["dtxsid"]

        key = row["inchikey"]

        if (
            sid in selected_sids
            and key
        ):

            mapping[sid].add(key)

    resolved = []

    conflicts = []

    missing = []

    for sid in sorted(selected_sids):

        keys = mapping.get(sid, set())

        if len(keys) == 1:

            resolved.append({
                "study": study,
                "dtxsid": sid,
                "inchikey": next(iter(keys)),
                "identity_status": (
                    "unambiguous_study_mapping"
                )
            })

        elif len(keys) > 1:

            conflicts.append({
                "study": study,
                "dtxsid": sid,
                "number_of_keys": len(keys),
                "candidate_keys": ";".join(
                    sorted(keys)
                )
            })

        else:

            missing.append({
                "study": study,
                "dtxsid": sid,
                "reason": "no_full_inchikey"
            })

    # MS2Tox also has candidate experimental labels
    # explicitly associated with full InChIKeys.
    # Preserve these as structure-only identities,
    # without assigning an uncertain DTXSID.

    if direct_keys:

        resolved_keys = {
            row["inchikey"]
            for row in resolved
        }

        for key in sorted(
            direct_keys - resolved_keys
        ):

            resolved.append({
                "study": study,
                "dtxsid": "",
                "inchikey": key,
                "identity_status": (
                    "direct_toxicity_associated_structure"
                )
            })

    return (
        pd.DataFrame(resolved),
        pd.DataFrame(
            conflicts,
            columns=[
                "study",
                "dtxsid",
                "number_of_keys",
                "candidate_keys"
            ]
        ),
        pd.DataFrame(
            missing,
            columns=[
                "study",
                "dtxsid",
                "reason"
            ]
        )
    )


MS_POOL, MS_CONFLICTS, MS_MISSING = (
    resolve_study_crosswalk(
        "MS2Tox",
        MS_SIDS,
        MS_CROSSWALK_ROWS,
        direct_keys=MS_DIRECT_KEYS
    )
)

ML_POOL, ML_CONFLICTS, ML_MISSING = (
    resolve_study_crosswalk(
        "MLinvitroTox",
        ML_SIDS,
        ML_CROSSWALK_ROWS
    )
)

assert not MS_POOL.empty

assert not ML_POOL.empty

MS_KEYS = set(
    MS_POOL["inchikey"]
)

ML_KEYS = set(
    ML_POOL["inchikey"]
)

ALL_KEYS = MS_KEYS | ML_KEYS

BOTH_KEYS = MS_KEYS & ML_KEYS

POOL = pd.concat(
    [MS_POOL, ML_POOL],
    ignore_index=True
).drop_duplicates()

IDENTITY_SUMMARY = []

for study, sids, pool, conflicts, missing in [
    (
        "MS2Tox",
        MS_SIDS,
        MS_POOL,
        MS_CONFLICTS,
        MS_MISSING
    ),
    (
        "MLinvitroTox",
        ML_SIDS,
        ML_POOL,
        ML_CONFLICTS,
        ML_MISSING
    )
]:

    mapped_sids = {
        sid for sid in pool["dtxsid"]
        if sid
    }

    result = {
        "study": study,
        "original_selected_DTXSIDs": len(sids),
        "unambiguously_mapped_DTXSIDs": len(
            mapped_sids
        ),
        "unique_full_inchikeys": (
            pool["inchikey"].nunique()
        ),
        "conflicting_DTXSIDs": len(conflicts),
        "unmapped_DTXSIDs": len(missing)
    }

    IDENTITY_SUMMARY.append(result)

    log()
    log(study)

    for key, value in result.items():

        log(f"  {key}: {value}")

save_csv(
    IDENTITY_SUMMARY,
    "05_STUDY_CHEMICAL_IDENTITY_SUMMARY.csv"
)

save_csv(
    MS_POOL,
    "06_MS2TOX_VERIFIED_CHEMICAL_POOL.csv"
)

save_csv(
    ML_POOL,
    "07_MLINVITROTOX_VERIFIED_CHEMICAL_POOL.csv"
)

save_csv(
    pd.concat(
        [MS_CONFLICTS, ML_CONFLICTS],
        ignore_index=True
    ),
    "08_STUDY_SPECIFIC_IDENTITY_CONFLICTS.csv"
)

save_csv(
    pd.concat(
        [MS_MISSING, ML_MISSING],
        ignore_index=True
    ),
    "09_UNMAPPED_ORIGINAL_CHEMICALS.csv"
)

save_csv(
    POOL,
    "10_SHARED_TARGET_CHEMICAL_POOL.csv"
)

save_csv(
    POOL,
    "SHARED_TARGET_CHEMICAL_POOL.csv",
    OUTPUT_DIR
)

log()
log(f"MS2Tox unique target structures: {len(MS_KEYS):,}")
log(f"MLinvitroTox unique target structures: {len(ML_KEYS):,}")
log(f"Shared target structures: {len(BOTH_KEYS):,}")
log(f"Combined unique structures: {len(ALL_KEYS):,}")

ML_MAPPED_SIDS = len({
    sid for sid in ML_POOL["dtxsid"]
    if sid
})

if ML_MAPPED_SIDS < EXPECTED_PREVIOUS_ML_MAPPED:

    warn(
        "MLinvitroTox_identity_coverage",
        f"Previous mapped DTXSIDs: "
        f"{EXPECTED_PREVIOUS_ML_MAPPED}; "
        f"currently unambiguous: {ML_MAPPED_SIDS}. "
        "Conflicting identities are excluded, not guessed."
    )

# Distinguish genuine structure counts from DTXSID
# counts. Several DTXSIDs can represent one structure.

# Safety check against the inflated original Code 3A pool.

assert len(MS_KEYS) <= (
    len(MS_SIDS) + len(MS_DIRECT_KEYS)
), "Unexpectedly expanded MS2Tox structure pool."

CONNECTIVITY_MAP = defaultdict(set)

for key in ALL_KEYS:

    CONNECTIVITY_MAP[
        key.split("-")[0]
    ].add(key)

# ================================================================
# 8. MASSBANK RECORD PARSER
# ================================================================

section("INITIALIZING EXPERIMENTAL MASSBANK RECORD PARSER")

def first_tag(text, prefix):

    match = re.search(
        rf"^{re.escape(prefix)}[ \t]*(.*)$",
        text,
        flags=re.MULTILINE
    )

    return (
        match.group(1).strip()
        if match else ""
    )


def subtag(text, prefix, name):

    match = re.search(
        rf"^{re.escape(prefix)}[ \t]*"
        rf"{re.escape(name)}[ \t]+(.*)$",
        text,
        flags=(
            re.MULTILINE |
            re.IGNORECASE
        )
    )

    return (
        match.group(1).strip()
        if match else ""
    )


def safe_float(value):

    try:

        result = float(
            str(value).split()[0]
        )

        return (
            result
            if np.isfinite(result)
            else None
        )

    except Exception:

        return None


def get_record_identity(text):

    reported = set(
        re.findall(
            r"^CH\$LINK:[ \t]*INCHIKEY[ \t]+"
            r"([A-Z]{14}-[A-Z]{10}-[A-Z])",
            text,
            flags=re.MULTILINE
        )
    )

    if len(reported) > 1:

        return "", "multiple_reported_keys"

    reported_key = (
        next(iter(reported))
        if reported else ""
    )

    inchi = first_tag(
        text, "CH$IUPAC:"
    )

    # Fast screening of records with a reported key.
    # Compute additional identity evidence for matches.

    if (
        reported_key
        and reported_key not in ALL_KEYS
        and reported_key.split("-")[0]
            not in CONNECTIVITY_MAP
    ):

        return (
            reported_key,
            "reported_non_target"
        )

    computed = (
        inchi_to_key(inchi)
        if inchi else ""
    )

    if (
        reported_key
        and computed
        and reported_key != computed
    ):

        return (
            "",
            "reported_computed_key_conflict"
        )

    if reported_key:

        return (
            reported_key,
            "reported_full_inchikey"
        )

    if computed:

        return (
            computed,
            "computed_from_inchi"
        )

    smiles = first_tag(
        text, "CH$SMILES:"
    )

    if smiles:

        computed = smiles_to_key(smiles)

        if computed:

            return (
                computed,
                "computed_from_smiles"
            )

    return "", "no_valid_structure"


def extract_peaks(text):

    active = False

    rows = []

    invalid = 0

    declared = safe_float(
        first_tag(text, "PK$NUM_PEAK:")
    )

    for line in text.splitlines():

        if line.startswith("PK$PEAK:"):

            active = True

            continue

        if not active:
            continue

        if line.startswith("//"):
            break

        if not line.strip():
            continue

        if not line[0].isspace():
            break

        fields = line.split()

        if len(fields) < 2:

            invalid += 1

            continue

        mz = safe_float(fields[0])

        intensity = safe_float(fields[1])

        if (
            mz is None
            or intensity is None
            or mz <= 0
            or intensity < 0
        ):

            invalid += 1

            continue

        rows.append((mz, intensity))

    parsed_count = len(rows)

    if not rows:

        return (
            np.empty(
                (0, 2), dtype=np.float64
            ),
            declared,
            parsed_count,
            invalid
        )

    arr = np.asarray(
        rows,
        dtype=np.float64
    )

    arr = arr[arr[:, 1] > 0]

    # Deterministic sorting by m/z and intensity.

    order = np.lexsort(
        (arr[:, 1], arr[:, 0])
    )

    arr = arr[order]

    return (
        arr,
        declared,
        parsed_count,
        invalid
    )


def normalize_mode(value):

    value = str(value).strip().upper()

    aliases = {
        "POSITIVE": "POSITIVE",
        "POS": "POSITIVE",
        "+": "POSITIVE",
        "NEGATIVE": "NEGATIVE",
        "NEG": "NEGATIVE",
        "-": "NEGATIVE"
    }

    return aliases.get(value, "")


def normalized_adduct(value):

    return re.sub(
        r"\s+",
        "",
        str(value)
    ).replace("−", "-")


def spectral_hash(
    key,
    precursor,
    mode,
    adduct,
    peaks
):

    normalized = peaks.copy()

    normalized[:, 1] /= (
        normalized[:, 1].max()
    )

    normalized = np.round(
        normalized, 6
    ).astype("<f8")

    h = hashlib.sha256()

    identity = (
        f"{key}|"
        f"{precursor:.6f}|"
        f"{mode}|"
        f"{normalized_adduct(adduct)}"
    )

    h.update(
        identity.encode("utf-8")
    )

    h.update(
        normalized.tobytes()
    )

    return h.hexdigest()


def parse_massbank_record(
    text,
    source,
    archive_member=""
):

    accession = first_tag(
        text, "ACCESSION:"
    )

    if not accession:

        return None, None, "not_massbank_record"

    if first_tag(text, "DEPRECATED:"):

        return None, None, "deprecated_record"

    ms_type = subtag(
        text,
        "AC$MASS_SPECTROMETRY:",
        "MS_TYPE"
    ).upper()

    if ms_type != "MS2":

        return None, None, "not_explicit_ms2"

    key, identity_method = (
        get_record_identity(text)
    )

    if not key:

        return None, None, identity_method

    if key not in ALL_KEYS:

        connectivity = key.split("-")[0]

        if connectivity in CONNECTIVITY_MAP:

            return {
                "accession": accession,
                "inchikey": key,
                "candidate_keys": ";".join(
                    sorted(
                        CONNECTIVITY_MAP[
                            connectivity
                        ]
                    )
                ),
                "source": source,
                "archive_member": archive_member
            }, None, "connectivity_only"

        return None, None, "not_target_chemical"

    mode = normalize_mode(
        subtag(
            text,
            "AC$MASS_SPECTROMETRY:",
            "ION_MODE"
        )
    )

    precursor = safe_float(
        subtag(
            text,
            "MS$FOCUSED_ION:",
            "PRECURSOR_M/Z"
        )
    )

    adduct = normalized_adduct(
        subtag(
            text,
            "MS$FOCUSED_ION:",
            "PRECURSOR_TYPE"
        )
    )

    row = {
        "accession": accession,
        "inchikey": key,
        "chemical_group": key.split("-")[0],
        "identity_method": identity_method,
        "chemical_name": first_tag(
            text, "CH$NAME:"
        ),
        "smiles": first_tag(
            text, "CH$SMILES:"
        ),
        "formula": first_tag(
            text, "CH$FORMULA:"
        ),
        "exact_mass": safe_float(
            first_tag(
                text, "CH$EXACT_MASS:"
            )
        ),
        "precursor_mz": precursor,
        "ion_mode": mode,
        "adduct": adduct,
        "ms_type": ms_type,
        "instrument": first_tag(
            text, "AC$INSTRUMENT:"
        ),
        "instrument_type": first_tag(
            text, "AC$INSTRUMENT_TYPE:"
        ),
        "collision_energy": subtag(
            text,
            "AC$MASS_SPECTROMETRY:",
            "COLLISION_ENERGY"
        ),
        "retention_time": subtag(
            text,
            "AC$CHROMATOGRAPHY:",
            "RETENTION_TIME"
        ),
        "splash": first_tag(
            text, "PK$SPLASH:"
        ),
        "authors": first_tag(
            text, "AUTHORS:"
        ),
        "license": first_tag(
            text, "LICENSE:"
        ),
        "publication": first_tag(
            text, "PUBLICATION:"
        ),
        "source": source,
        "archive_member": archive_member,
        "MS2Tox": key in MS_KEYS,
        "MLinvitroTox": key in ML_KEYS
    }

    if mode not in ALLOWED_MODES:

        return row, None, "invalid_ion_mode"

    if (
        precursor is None
        or precursor <= 0
    ):

        return row, None, "invalid_precursor"

    peaks, declared, parsed, invalid = (
        extract_peaks(text)
    )

    row["declared_peaks"] = declared

    row["parsed_peaks"] = parsed

    row["invalid_peak_rows"] = invalid

    row["positive_fragment_peaks"] = len(peaks)

    if invalid:

        return row, None, "invalid_peak_rows"

    if (
        declared is not None
        and declared != parsed
    ):

        return row, None, "peak_count_mismatch"

    if len(peaks) < MIN_FRAGMENT_PEAKS:

        return row, None, "insufficient_fragments"

    row["spectrum_hash"] = spectral_hash(
        key,
        precursor,
        mode,
        adduct,
        peaks
    )

    return row, peaks, "eligible"

# ================================================================
# 9. SHARED SPECTRAL COLLECTION
# ================================================================

COUNTS = Counter()

ALL_MATCHES = []

CONNECTIVITY_ONLY = []

DUPLICATE_REPORT = []

PARSING_ERRORS = []

RECORDS = []

PEAKS = []

ACCESSION_HASHES = defaultdict(set)

def collect_record(
    row,
    peaks,
    status,
    raw_text=None,
    raw_zip=None,
    raw_member=""
):

    COUNTS[status] += 1

    if status == "connectivity_only":

        CONNECTIVITY_ONLY.append(row)

        return

    if row is None:
        return

    row = row.copy()

    row["quality_status"] = status

    ALL_MATCHES.append(row.copy())

    if (
        raw_zip is not None
        and raw_text is not None
        and raw_member
    ):

        raw_zip.writestr(
            raw_member,
            raw_text
        )

    if status != "eligible":
        return

    accession = row["accession"]

    ACCESSION_HASHES[accession].add(
        row["spectrum_hash"]
    )

    RECORDS.append(row)

    PEAKS.append(peaks)

# ================================================================
# 10. SCAN COMPLETE MASSBANK ARCHIVE
# ================================================================

section("SCANNING COMPLETE MASSBANK BULK ARCHIVE")

RAW_ZIP = (
    OUTPUT_DIR /
    "MATCHED_ORIGINAL_MASSBANK_RECORDS.zip"
)

with zipfile.ZipFile(
    LOCAL_ARCHIVE, "r"
) as source_zip, zipfile.ZipFile(
    RAW_ZIP,
    "w",
    compression=zipfile.ZIP_DEFLATED
) as matched_zip:

    members = [
        m for m in source_zip.infolist()
        if not m.is_dir()
        and m.filename.lower().endswith(".txt")
    ]

    TOTAL_MEMBERS = len(members)

    log(
        f"MassBank text files to scan: "
        f"{TOTAL_MEMBERS:,}"
    )

    for i, member in enumerate(
        members, 1
    ):

        COUNTS["bulk_members_scanned"] += 1

        try:

            text = source_zip.read(
                member
            ).decode(
                "utf-8",
                errors="replace"
            )

            row, peaks, status = (
                parse_massbank_record(
                    text,
                    source=(
                        f"MassBank_{MASSBANK_VERSION}"
                    ),
                    archive_member=member.filename
                )
            )

            collect_record(
                row,
                peaks,
                status,
                raw_text=text,
                raw_zip=matched_zip,
                raw_member=(
                    "BULK/" + member.filename
                )
            )

        except Exception as e:

            COUNTS["bulk_parsing_errors"] += 1

            PARSING_ERRORS.append({
                "source": "bulk_archive",
                "record": member.filename,
                "error": str(e)
            })

        if (
            i % 5000 == 0
            or i == TOTAL_MEMBERS
        ):

            log(
                f"Scanned {i:,}/{TOTAL_MEMBERS:,} "
                f"({100*i/TOTAL_MEMBERS:.1f}%) | "
                f"Exact matches: {len(ALL_MATCHES):,} | "
                f"Eligible spectra before deduplication: "
                f"{len(RECORDS):,}"
            )

BULK_ELIGIBLE = len(RECORDS)

BULK_KEYS = {
    row["inchikey"]
    for row in RECORDS
}

log()
log(
    f"Bulk eligible spectra before deduplication: "
    f"{BULK_ELIGIBLE:,}"
)

log(
    f"Bulk matched unique structures: "
    f"{len(BULK_KEYS):,}"
)

# ================================================================
# 11. RECOVER PREVIOUS MASSBANK CACHE RECORDS
# ================================================================

section("CONSOLIDATING PREVIOUSLY RECOVERED MASSBANK RECORDS")

# Code 2 and Code 3 recovered actual MassBank records.
# Reparse those original records using the same quality
# criteria as the bulk library.
#
# Do not treat previously generated fingerprint vectors
# as experimental spectra.

CACHE_ROOTS = []

for study in [
    "MS2Tox",
    "MLinvitroTox"
]:

    root = SPECTRAL_DIR / study

    if not root.exists():
        continue

    for path in root.rglob("*"):

        if not path.is_dir():
            continue

        name = path.name.lower()

        if (
            "cache" in name
            and (
                "massbank" in name
                or "record" in name
            )
        ):

            CACHE_ROOTS.append(path)

CACHE_ROOTS = sorted(
    set(CACHE_ROOTS)
)

CACHE_FILES = set()

for root in CACHE_ROOTS:

    log(f"Previous cache: {root}")

    for path in root.rglob("*"):

        if (
            path.is_file()
            and path.suffix.lower()
            in {".txt", ".mb", ".massbank"}
        ):

            CACHE_FILES.add(path)

CACHE_FILES = sorted(CACHE_FILES)

log(
    f"Previous cached record files: "
    f"{len(CACHE_FILES):,}"
)

CACHE_START_COUNT = len(RECORDS)

with zipfile.ZipFile(
    RAW_ZIP,
    "a",
    compression=zipfile.ZIP_DEFLATED
) as matched_zip:

    for i, path in enumerate(
        CACHE_FILES, 1
    ):

        try:

            text = path.read_text(
                encoding="utf-8",
                errors="replace"
            )

            row, peaks, status = (
                parse_massbank_record(
                    text,
                    source="previous_massbank_cache",
                    archive_member=str(path)
                )
            )

            collect_record(
                row,
                peaks,
                status,
                raw_text=text,
                raw_zip=matched_zip,
                raw_member=(
                    f"PREVIOUS_CACHE/"
                    f"{i:06d}_{path.name}"
                )
            )

        except Exception as e:

            PARSING_ERRORS.append({
                "source": "previous_cache",
                "record": str(path),
                "error": str(e)
            })

CACHE_ELIGIBLE = (
    len(RECORDS) - CACHE_START_COUNT
)

log(
    f"Eligible previous cache records: "
    f"{CACHE_ELIGIBLE:,}"
)

# ================================================================
# 12. RECOVER PREVIOUSLY SAVED EXPERIMENTAL PEAK ARRAYS
# ================================================================

section("VERIFYING PREVIOUS EXPERIMENTAL PEAK ARRAYS")

# Some Code 2 or Code 3 spectra may exist only in the
# previously verified NPZ and metadata outputs.
#
# Recover only records with explicit metadata,
# full InChIKey, valid precursor, valid ionization mode
# and unambiguous spectrum-ID linkage.

PREVIOUS_ARRAY_REPORT = []

PREVIOUS_ARRAY_START = len(RECORDS)

PREVIOUS_ROOTS = list(
    dict.fromkeys(
        MS_ROOTS + ML_ROOTS
    )
)

NPZ_FILES = set()

for root in PREVIOUS_ROOTS:

    for path in root.rglob("*.npz"):

        if (
            "peak" in path.name.lower()
            or "spectr" in path.name.lower()
        ):

            NPZ_FILES.add(path)

NPZ_FILES = sorted(NPZ_FILES)

log(
    f"Previous spectral NPZ files found: "
    f"{len(NPZ_FILES)}"
)

for npz_path in NPZ_FILES:

    try:

        with np.load(
            npz_path,
            allow_pickle=False
        ) as data:

            required = {
                "mz",
                "intensity",
                "offsets",
                "spectrum_ids"
            }

            if not required.issubset(
                data.files
            ):

                raise ValueError(
                    f"Unexpected NPZ schema: "
                    f"{data.files}"
                )

            mz = data["mz"]

            intensity = data["intensity"]

            offsets = data["offsets"]

            spectrum_ids = (
                data["spectrum_ids"]
                .astype(str)
            )

        assert len(mz) == len(intensity)

        assert len(offsets) == (
            len(spectrum_ids) + 1
        )

        assert offsets[0] == 0

        assert offsets[-1] == len(mz)

        assert np.all(
            np.diff(offsets) >= 0
        )

        assert len(set(spectrum_ids)) == (
            len(spectrum_ids)
        )

        metadata_candidates = [
            p for p in
            npz_path.parent.glob("*.csv")
            if "metadata" in p.name.lower()
        ]

        # Require exact ID linkage rather than
        # assuming that row order matches the NPZ.

        best_metadata = None

        best_id_col = None

        best_overlap = 0

        best_path = None

        for path in metadata_candidates:

            df = read_table(path)

            id_col = find_col(
                df.columns,
                [
                    "spectrumid",
                    "accession",
                    "massbankaccession",
                    "featureid",
                    "id"
                ]
            )

            if id_col is None:
                continue

            overlap = len(
                set(
                    df[id_col].astype(str)
                )
                & set(spectrum_ids)
            )

            if overlap > best_overlap:

                best_overlap = overlap

                best_metadata = df

                best_id_col = id_col

                best_path = path

        if (
            best_metadata is None
            or best_overlap == 0
        ):

            raise ValueError(
                "No explicitly linked metadata table."
            )

        schema = get_schema(best_metadata)

        key_col = schema["key"]

        precursor_col = find_col(
            best_metadata.columns,
            [
                "precursormz",
                "pepmass",
                "precursormass",
                "parentmz"
            ]
        )

        mode_col = find_col(
            best_metadata.columns,
            [
                "ionmode",
                "ionizationmode",
                "polarity"
            ]
        )

        adduct_col = find_col(
            best_metadata.columns,
            [
                "adduct",
                "precursortype"
            ]
        )

        accession_col = find_col(
            best_metadata.columns,
            [
                "accession",
                "massbankaccession"
            ]
        )

        ms_type_col = find_col(
            best_metadata.columns,
            [
                "mstype",
                "mslevel",
                "spectraltype"
            ]
        )

        if not all([
            key_col,
            precursor_col,
            mode_col,
            ms_type_col
        ]):

            raise ValueError(
                "Required chemical identity or "
                "MS2 acquisition metadata missing."
            )

        best_metadata[best_id_col] = (
            best_metadata[best_id_col]
            .astype(str)
        )

        relevant_columns = list(
            dict.fromkeys(
                c for c in [
                    best_id_col,
                    key_col,
                    precursor_col,
                    mode_col,
                    adduct_col,
                    accession_col,
                    ms_type_col
                ]
                if c is not None
            )
        )

        best_metadata = (
            best_metadata[relevant_columns]
            .drop_duplicates()
        )

        ambiguous_ids = set(
            best_metadata.loc[
                best_metadata[
                    best_id_col
                ].duplicated(keep=False),
                best_id_col
            ]
        )

        lookup = (
            best_metadata[
                ~best_metadata[
                    best_id_col
                ].isin(ambiguous_ids)
            ]
            .set_index(best_id_col)
            .to_dict("index")
        )

        recovered = 0

        for i, spectrum_id in enumerate(
            spectrum_ids
        ):

            meta = lookup.get(
                spectrum_id
            )

            if meta is None:
                continue

            key = clean_key(
                meta.get(key_col, "")
            )

            if key not in ALL_KEYS:
                continue

            ms_type = str(
                meta.get(ms_type_col, "")
            ).strip().upper()

            if ms_type not in {
                "2", "2.0", "MS2", "MS/MS"
            }:

                continue

            precursor = safe_float(
                meta.get(precursor_col)
            )

            mode = normalize_mode(
                meta.get(mode_col, "")
            )

            adduct = normalized_adduct(
                meta.get(adduct_col, "")
            )

            if (
                precursor is None
                or precursor <= 0
                or mode not in ALLOWED_MODES
            ):

                continue

            start = int(offsets[i])

            end = int(offsets[i + 1])

            peaks = np.column_stack([
                mz[start:end],
                intensity[start:end]
            ]).astype(np.float64)

            if not np.isfinite(peaks).all():
                continue

            if (
                (peaks[:, 0] <= 0).any()
                or (peaks[:, 1] < 0).any()
            ):

                continue

            peaks = peaks[
                peaks[:, 1] > 0
            ]

            if len(peaks) < MIN_FRAGMENT_PEAKS:
                continue

            peaks = peaks[
                np.lexsort(
                    (
                        peaks[:, 1],
                        peaks[:, 0]
                    )
                )
            ]

            accession = str(
                meta.get(
                    accession_col,
                    ""
                )
            ).strip()

            if not accession:

                accession = (
                    "PREVIOUS_" +
                    hashlib.sha256(
                        (
                            str(npz_path)
                            + "|"
                            + spectrum_id
                        ).encode()
                    ).hexdigest()[:20]
                )

            row = {
                "accession": accession,
                "inchikey": key,
                "chemical_group": key.split("-")[0],
                "identity_method": (
                    "previous_verified_metadata"
                ),
                "precursor_mz": precursor,
                "ion_mode": mode,
                "adduct": adduct,
                "ms_type": "MS2",
                "positive_fragment_peaks": len(peaks),
                "source": "previous_verified_peak_array",
                "archive_member": (
                    f"{npz_path}::{spectrum_id}"
                ),
                "MS2Tox": key in MS_KEYS,
                "MLinvitroTox": key in ML_KEYS,
                "spectrum_hash": spectral_hash(
                    key,
                    precursor,
                    mode,
                    adduct,
                    peaks
                )
            }

            collect_record(
                row,
                peaks,
                "eligible"
            )

            recovered += 1

        PREVIOUS_ARRAY_REPORT.append({
            "npz_file": str(npz_path),
            "metadata_file": str(best_path),
            "spectra_in_array": len(spectrum_ids),
            "explicit_metadata_matches": best_overlap,
            "ambiguous_metadata_ids": len(
                ambiguous_ids
            ),
            "eligible_spectra_recovered": recovered,
            "status": "processed"
        })

        log(
            f"{npz_path.name}: "
            f"{recovered:,} eligible spectra"
        )

    except Exception as e:

        PREVIOUS_ARRAY_REPORT.append({
            "npz_file": str(npz_path),
            "status": "not_consolidated",
            "reason": str(e)
        })

        warn(
            "previous_peak_array",
            f"{npz_path.name}: {e}"
        )

PREVIOUS_ARRAY_ELIGIBLE = (
    len(RECORDS) - PREVIOUS_ARRAY_START
)

save_csv(
    PREVIOUS_ARRAY_REPORT,
    "11_PREVIOUS_PEAK_ARRAY_RECOVERY.csv"
)

# ================================================================
# 13. DEDUPLICATION AND ACCESSION CONFLICTS
# ================================================================

section("REMOVING DUPLICATE AND CONFLICTING SPECTRA")

assert RECORDS, (
    "No eligible experimental spectra recovered."
)

assert len(RECORDS) == len(PEAKS)

CONFLICT_ACCESSIONS = {
    accession
    for accession, hashes in
    ACCESSION_HASHES.items()
    if len(hashes) > 1
}

ACCESSION_CONFLICT_REPORT = []

for accession in sorted(
    CONFLICT_ACCESSIONS
):

    ACCESSION_CONFLICT_REPORT.append({
        "accession": accession,
        "distinct_spectral_payloads": len(
            ACCESSION_HASHES[accession]
        ),
        "resolution": (
            "all_conflicting_versions_excluded"
        )
    })

# Prefer complete original MassBank records over
# previously exported arrays when spectra are identical.

SOURCE_PRIORITY = {
    f"MassBank_{MASSBANK_VERSION}": 0,
    "previous_massbank_cache": 1,
    "previous_verified_peak_array": 2
}

ORDER = sorted(
    range(len(RECORDS)),
    key=lambda i: (
        SOURCE_PRIORITY.get(
            RECORDS[i]["source"], 9
        ),
        RECORDS[i]["accession"]
    )
)

FINAL_RECORDS = []

FINAL_PEAKS = []

SEEN_HASHES = {}

SEEN_ACCESSIONS = set()

for i in ORDER:

    row = RECORDS[i].copy()

    peaks = PEAKS[i]

    accession = row["accession"]

    fingerprint = row["spectrum_hash"]

    if accession in CONFLICT_ACCESSIONS:

        continue

    if fingerprint in SEEN_HASHES:

        DUPLICATE_REPORT.append({
            "accession": accession,
            "retained_accession": (
                SEEN_HASHES[fingerprint]
            ),
            "inchikey": row["inchikey"],
            "source": row["source"],
            "reason": (
                "identical_normalized_spectral_payload"
            )
        })

        continue

    if accession in SEEN_ACCESSIONS:

        DUPLICATE_REPORT.append({
            "accession": accession,
            "retained_accession": accession,
            "inchikey": row["inchikey"],
            "source": row["source"],
            "reason": "repeated_accession"
        })

        continue

    SEEN_HASHES[fingerprint] = accession

    SEEN_ACCESSIONS.add(accession)

    row["spectrum_index"] = len(
        FINAL_RECORDS
    )

    FINAL_RECORDS.append(row)

    FINAL_PEAKS.append(peaks)

META = pd.DataFrame(
    FINAL_RECORDS
)

assert not META.empty

assert META["accession"].is_unique

assert META["spectrum_hash"].is_unique

assert set(
    META["inchikey"]
).issubset(ALL_KEYS)

log(
    f"Eligible spectra before deduplication: "
    f"{len(RECORDS):,}"
)

log(
    f"Duplicate spectra removed: "
    f"{len(DUPLICATE_REPORT):,}"
)

log(
    f"Conflicting accessions excluded: "
    f"{len(CONFLICT_ACCESSIONS):,}"
)

log(
    f"Final unique experimental spectra: "
    f"{len(META):,}"
)

save_csv(
    ALL_MATCHES,
    "12_ALL_EXACT_CHEMICAL_MATCHES.csv"
)

save_csv(
    CONNECTIVITY_ONLY,
    "13_CONNECTIVITY_ONLY_MATCHES_EXCLUDED.csv"
)

save_csv(
    DUPLICATE_REPORT,
    "14_DUPLICATE_SPECTRA.csv"
)

save_csv(
    ACCESSION_CONFLICT_REPORT,
    "15_CONFLICTING_ACCESSIONS.csv"
)

save_csv(
    PARSING_ERRORS,
    "16_SPECTRAL_PARSING_ERRORS.csv"
)

save_csv(
    [
        {
            "status": key,
            "count": value
        }
        for key, value in sorted(
            COUNTS.items()
        )
    ],
    "17_MASSBANK_SCAN_STATISTICS.csv"
)

# ================================================================
# 14. SAVE SHARED EXPERIMENTAL SPECTRAL DATABASE
# ================================================================

section("SAVING SHARED EXPERIMENTAL SPECTRAL DATABASE")

MZ_ARRAY = np.concatenate([
    peaks[:, 0]
    for peaks in FINAL_PEAKS
])

INTENSITY_ARRAY = np.concatenate([
    peaks[:, 1]
    for peaks in FINAL_PEAKS
])

OFFSETS = np.concatenate([
    np.array([0], dtype=np.int64),
    np.cumsum(
        [
            len(peaks)
            for peaks in FINAL_PEAKS
        ],
        dtype=np.int64
    )
])

SPECTRUM_IDS = META[
    "accession"
].astype(str).to_numpy(
    dtype=str
)

assert len(MZ_ARRAY) == len(
    INTENSITY_ARRAY
)

assert OFFSETS[-1] == len(
    MZ_ARRAY
)

assert np.isfinite(MZ_ARRAY).all()

assert np.isfinite(INTENSITY_ARRAY).all()

assert (MZ_ARRAY > 0).all()

assert (INTENSITY_ARRAY > 0).all()

NPZ_PATH = (
    OUTPUT_DIR /
    "SHARED_EXPERIMENTAL_MS2_PEAKS.npz"
)

np.savez_compressed(
    NPZ_PATH,
    mz=MZ_ARRAY,
    intensity=INTENSITY_ARRAY,
    offsets=OFFSETS,
    spectrum_ids=SPECTRUM_IDS
)

META_PATH = save_csv(
    META,
    "SHARED_EXPERIMENTAL_MS2_METADATA.csv",
    OUTPUT_DIR
)


def write_mgf(path, metadata):

    with open(
        path, "w", encoding="utf-8"
    ) as f:

        for row in metadata.itertuples(
            index=False
        ):

            index = int(
                row.spectrum_index
            )

            start = int(OFFSETS[index])

            end = int(OFFSETS[index + 1])

            f.write("BEGIN IONS\n")

            f.write(
                f"TITLE={row.accession}\n"
            )

            f.write(
                f"FEATURE_ID={row.accession}\n"
            )

            f.write(
                f"PEPMASS={row.precursor_mz:.8f}\n"
            )

            f.write(
                f"INCHIKEY={row.inchikey}\n"
            )

            f.write(
                f"IONMODE={row.ion_mode}\n"
            )

            f.write("MSLEVEL=2\n")

            adduct = str(
                row.adduct
            ).strip()

            if adduct and adduct != "nan":

                f.write(
                    f"ADDUCT={adduct}\n"
                )

                charge = re.search(
                    r"\](\d*)([+-])$",
                    adduct
                )

                if charge:

                    magnitude = (
                        charge.group(1) or "1"
                    )

                    sign = charge.group(2)

                    f.write(
                        f"CHARGE={magnitude}{sign}\n"
                    )

            for mz, intensity in zip(
                MZ_ARRAY[start:end],
                INTENSITY_ARRAY[start:end]
            ):

                f.write(
                    f"{mz:.8f} "
                    f"{intensity:.12g}\n"
                )

            f.write("END IONS\n\n")


MGF_PATH = (
    OUTPUT_DIR /
    "SHARED_EXPERIMENTAL_MS2_SPECTRA.mgf"
)

write_mgf(
    MGF_PATH,
    META
)

log(
    f"Total saved experimental spectra: "
    f"{len(META):,}"
)

log(
    f"Total experimental fragment peaks: "
    f"{len(MZ_ARRAY):,}"
)

log(f"Metadata: {META_PATH}")

log(f"Peak arrays: {NPZ_PATH}")

log(f"MGF spectra: {MGF_PATH}")

# ================================================================
# 15. CREATE STUDY-SPECIFIC DATASETS
# ================================================================

section("CREATING STUDY-SPECIFIC SPECTRAL DATASETS")

MS_META = META[
    META["MS2Tox"]
].copy()

ML_META = META[
    META["MLinvitroTox"]
].copy()

BOTH_META = META[
    META["MS2Tox"]
    & META["MLinvitroTox"]
].copy()

COVERAGE = []

CHEMICAL_COVERAGE = []

for study, pool, meta, destination in [
    (
        "MS2Tox",
        MS_POOL,
        MS_META,
        MS_OUTPUT
    ),
    (
        "MLinvitroTox",
        ML_POOL,
        ML_META,
        ML_OUTPUT
    ),
    (
        "Shared",
        POOL,
        META,
        OUTPUT_DIR
    )
]:

    target_keys = set(
        pool["inchikey"]
    )

    matched_keys = set(
        meta["inchikey"]
    )

    matched_sids = {
        sid
        for sid in pool.loc[
            pool["inchikey"].isin(
                matched_keys
            ),
            "dtxsid"
        ]
        if sid
    }

    all_mapped_sids = {
        sid
        for sid in pool["dtxsid"]
        if sid
    }

    groups = set(
        meta["chemical_group"]
    )

    positive = meta[
        meta["ion_mode"] == "POSITIVE"
    ]

    negative = meta[
        meta["ion_mode"] == "NEGATIVE"
    ]

    summary = {
        "study": study,
        "target_full_inchikeys": len(
            target_keys
        ),
        "target_mapped_DTXSIDs": len(
            all_mapped_sids
        ),
        "matched_full_inchikeys": len(
            matched_keys
        ),
        "matched_DTXSIDs": len(
            matched_sids
        ),
        "independent_connectivity_groups": len(
            groups
        ),
        "eligible_spectra": len(meta),
        "positive_spectra": len(positive),
        "negative_spectra": len(negative),
        "positive_mode_chemical_groups": (
            positive["chemical_group"].nunique()
        ),
        "negative_mode_chemical_groups": (
            negative["chemical_group"].nunique()
        ),
        "unmatched_full_inchikeys": len(
            target_keys - matched_keys
        ),
        "structure_coverage_percent": (
            100 * len(matched_keys)
            / len(target_keys)
            if target_keys else 0
        )
    }

    COVERAGE.append(summary)

    log()
    log(study)

    for key, value in summary.items():

        log(f"  {key}: {value}")

    counts = (
        meta.groupby("inchikey")
        .size()
        .to_dict()
    )

    for key in sorted(target_keys):

        CHEMICAL_COVERAGE.append({
            "study": study,
            "inchikey": key,
            "has_experimental_spectrum": (
                key in matched_keys
            ),
            "eligible_spectra": counts.get(
                key, 0
            )
        })

    save_csv(
        meta,
        f"{study}_EXPERIMENTAL_MS2_METADATA.csv",
        destination
    )

    if study != "Shared":

        write_mgf(
            destination /
            f"{study}_EXPERIMENTAL_MS2_SPECTRA.mgf",
            meta
        )

    save_csv(
        [
            {"inchikey": key}
            for key in sorted(
                target_keys - matched_keys
            )
        ],
        f"{study}_CHEMICALS_WITHOUT_SPECTRA.csv",
        destination
    )

    save_json(
        {
            "shared_peak_array": str(NPZ_PATH),
            "spectrum_index_column": (
                "spectrum_index"
            ),
            "study": study
        },
        destination /
        "SHARED_PEAK_ARRAY_REFERENCE.json"
    )

COVERAGE_DF = pd.DataFrame(
    COVERAGE
)

save_csv(
    COVERAGE_DF,
    "18_STUDY_SPECTRAL_COVERAGE.csv"
)

save_csv(
    CHEMICAL_COVERAGE,
    "19_CHEMICAL_LEVEL_SPECTRAL_COVERAGE.csv"
)

save_csv(
    BOTH_META,
    "20_SPECTRA_SHARED_BY_BOTH_STUDIES.csv"
)

# ================================================================
# 16. LINK SPECTRA TO ORIGINAL CHEMICAL IDENTIFIERS
# ================================================================

section("LINKING SPECTRA TO ORIGINAL CHEMICAL IDENTIFIERS")

LINKAGE = META[
    [
        "accession",
        "inchikey",
        "chemical_group",
        "spectrum_index",
        "ion_mode",
        "precursor_mz",
        "adduct"
    ]
].merge(
    POOL,
    on="inchikey",
    how="inner"
).drop_duplicates()

save_csv(
    LINKAGE,
    "21_SPECTRUM_CHEMICAL_STUDY_LINKAGE.csv"
)

LINKAGE_PATH = save_csv(
    LINKAGE,
    "SHARED_SPECTRUM_CHEMICAL_LINKAGE.csv",
    OUTPUT_DIR
)

log(
    f"Spectrum-chemical-study associations: "
    f"{len(LINKAGE):,}"
)

# ================================================================
# 17. PRELIMINARY MS2TOX ENDPOINT AVAILABILITY
# ================================================================

section("PRELIMINARY MS2TOX ENDPOINT SPECTRAL AVAILABILITY")

# These are candidate experimental toxicity records.
# Target units and label conflicts will be resolved
# in the subsequent toxicity-label verification code.

ENDPOINT_ALIASES = [
    "endpoint",
    "toxicityendpoint",
    "endpointname",
    "endpointtype",
    "toxicitytype",
    "inferredendpoint",
    "candidateendpoint",
    "endpointcandidate"
]

ENDPOINT_COL = find_col(
    MS_TARGET_DF.columns,
    ENDPOINT_ALIASES
)

MS_ENDPOINT_REPORT = []

if ENDPOINT_COL:

    schema = get_schema(
        MS_TARGET_DF
    )

    endpoint_links = []

    for row in (
        MS_TARGET_DF
        .to_dict("records")
    ):

        sid = clean_sid(
            row.get(
                schema["sid"], ""
            )
        )

        key = clean_key(
            row.get(
                schema["key"], ""
            )
        )

        if not key and schema["smiles"]:

            key = smiles_to_key(
                str(
                    row.get(
                        schema["smiles"], ""
                    )
                )
            )

        endpoint_links.append({
            "endpoint": str(
                row.get(ENDPOINT_COL, "")
            ),
            "dtxsid": sid,
            "direct_inchikey": key
        })

    endpoint_links = pd.DataFrame(
        endpoint_links
    ).drop_duplicates()

    # Resolve DTXSID mappings within MS2Tox only.

    sid_map = (
        MS_POOL[
            MS_POOL["dtxsid"] != ""
        ][
            ["dtxsid", "inchikey"]
        ]
        .drop_duplicates()
    )

    endpoint_links = endpoint_links.merge(
        sid_map,
        on="dtxsid",
        how="left"
    )

    endpoint_links["inchikey"] = (
        endpoint_links["inchikey"]
        .fillna("")
    )

    endpoint_links["identity_disagreement"] = (
        endpoint_links["direct_inchikey"].ne("")
        & endpoint_links["inchikey"].ne("")
        & endpoint_links["direct_inchikey"].ne(
            endpoint_links["inchikey"]
        )
    )

    endpoint_links = endpoint_links[
        ~endpoint_links[
            "identity_disagreement"
        ]
    ].copy()

    endpoint_links["resolved_key"] = (
        endpoint_links["direct_inchikey"]
        .where(
            endpoint_links[
                "direct_inchikey"
            ].ne(""),
            endpoint_links["inchikey"]
        )
    )

    for endpoint, df in (
        endpoint_links.groupby(
            "endpoint",
            dropna=False
        )
    ):

        keys = {
            key
            for key in df["resolved_key"]
            if key
        }

        matched = MS_META[
            MS_META["inchikey"].isin(keys)
        ]

        MS_ENDPOINT_REPORT.append({
            "candidate_endpoint": endpoint,
            "candidate_target_structures": len(keys),
            "structures_with_spectra": (
                matched["inchikey"].nunique()
            ),
            "independent_chemical_groups": (
                matched["chemical_group"].nunique()
            ),
            "eligible_spectra": len(matched),
            "positive_spectra": int(
                (
                    matched["ion_mode"]
                    == "POSITIVE"
                ).sum()
            ),
            "negative_spectra": int(
                (
                    matched["ion_mode"]
                    == "NEGATIVE"
                ).sum()
            ),
            "experimental_target_verified": False
        })

else:

    warn(
        "MS2Tox_endpoint_availability",
        "Endpoint column not identified automatically. "
        "Endpoint-specific counts deferred to Code 4."
    )

save_csv(
    MS_ENDPOINT_REPORT,
    "22_PRELIMINARY_MS2TOX_ENDPOINT_AVAILABILITY.csv"
)

if MS_ENDPOINT_REPORT:

    log(
        pd.DataFrame(
            MS_ENDPOINT_REPORT
        ).to_string(index=False)
    )

# ================================================================
# 18. PRELIMINARY MLINVITROTOX ASSAY AVAILABILITY
# ================================================================

section("PRELIMINARY MLINVITROTOX ASSAY SPECTRAL AVAILABILITY")

ML_ASSOC = read_table(
    ML_ASSOC_FILE
)

ML_SID_COL = get_schema(
    ML_ASSOC
)["sid"]

ML_ASSAY_COL = find_col(
    ML_ASSOC.columns,
    [
        "assayid",
        "aeid",
        "sourceassayid",
        "sourceassaykey",
        "assayendpointid"
    ]
)

assert ML_SID_COL is not None

assert ML_ASSAY_COL is not None

ASSOC = ML_ASSOC[
    [
        ML_SID_COL,
        ML_ASSAY_COL
    ]
].copy()

ASSOC.columns = [
    "dtxsid",
    "assay_id"
]

ASSOC["dtxsid"] = ASSOC[
    "dtxsid"
].map(clean_sid)

ASSOC = ASSOC[
    ASSOC["dtxsid"].isin(
        ML_SIDS
    )
].drop_duplicates()

ML_MAPPING = ML_POOL[
    [
        "dtxsid",
        "inchikey"
    ]
].drop_duplicates()

ASSOC = ASSOC.merge(
    ML_MAPPING,
    on="dtxsid",
    how="left"
)

ML_COUNTS = (
    ML_META.groupby("inchikey")
    .agg(
        eligible_spectra=(
            "accession", "size"
        ),
        positive_spectra=(
            "ion_mode",
            lambda x: int(
                (x == "POSITIVE").sum()
            )
        ),
        negative_spectra=(
            "ion_mode",
            lambda x: int(
                (x == "NEGATIVE").sum()
            )
        )
    )
    .reset_index()
)

ASSOC = ASSOC.merge(
    ML_COUNTS,
    on="inchikey",
    how="left"
)

for col in [
    "eligible_spectra",
    "positive_spectra",
    "negative_spectra"
]:

    ASSOC[col] = (
        ASSOC[col]
        .fillna(0)
        .astype(int)
    )

ASSAY_REPORT = []

for assay, df in ASSOC.groupby(
    "assay_id"
):

    matched = df[
        df["eligible_spectra"] > 0
    ]

    unique_structures = (
        matched.drop_duplicates(
            "inchikey"
        )
    )

    groups = (
        unique_structures["inchikey"]
        .str.split("-")
        .str[0]
        .nunique()
    )

    ASSAY_REPORT.append({
        "assay_id": assay,
        "original_selected_DTXSIDs": (
            df["dtxsid"].nunique()
        ),
        "mapped_full_inchikeys": (
            df["inchikey"].nunique()
        ),
        "DTXSIDs_with_spectra": (
            matched["dtxsid"].nunique()
        ),
        "structures_with_spectra": (
            unique_structures["inchikey"].nunique()
        ),
        "independent_chemical_groups": groups,
        "eligible_spectra": int(
            unique_structures[
                "eligible_spectra"
            ].sum()
        ),
        "positive_spectra": int(
            unique_structures[
                "positive_spectra"
            ].sum()
        ),
        "negative_spectra": int(
            unique_structures[
                "negative_spectra"
            ].sum()
        ),
        "experimental_active_labels": None,
        "experimental_inactive_labels": None,
        "classification_ready": False
    })

ASSAY_REPORT = pd.DataFrame(
    ASSAY_REPORT
).sort_values(
    "independent_chemical_groups",
    ascending=False
)

save_csv(
    ASSAY_REPORT,
    "23_ALL_490_ASSAY_SPECTRAL_AVAILABILITY.csv"
)

log(
    f"Assays evaluated: "
    f"{len(ASSAY_REPORT)}"
)

for threshold in [
    50, 100, 200, 300, 500
]:

    count = int(
        (
            ASSAY_REPORT[
                "independent_chemical_groups"
            ] >= threshold
        ).sum()
    )

    log(
        f"Assays with >= {threshold} "
        f"independent chemical groups: {count}"
    )

log("\nTop 20 assays by chemical availability:")

log(
    ASSAY_REPORT[
        [
            "assay_id",
            "original_selected_DTXSIDs",
            "structures_with_spectra",
            "independent_chemical_groups",
            "eligible_spectra"
        ]
    ].head(20).to_string(
        index=False
    )
)

# These thresholds measure spectral availability only.
# Active/inactive class balance is not yet known.

# ================================================================
# 19. SPECTRAL QUALITY AND ACQUISITION DISTRIBUTIONS
# ================================================================

section("ASSESSING SPECTRAL QUALITY AND ACQUISITION")

QUALITY = []

for study, meta in [
    ("MS2Tox", MS_META),
    ("MLinvitroTox", ML_META),
    ("Shared", META)
]:

    for mode in sorted(
        ALLOWED_MODES
    ):

        df = meta[
            meta["ion_mode"] == mode
        ]

        if df.empty:
            continue

        QUALITY.append({
            "study": study,
            "ion_mode": mode,
            "spectra": len(df),
            "unique_structures": (
                df["inchikey"].nunique()
            ),
            "chemical_groups": (
                df["chemical_group"].nunique()
            ),
            "median_fragment_peaks": (
                df["positive_fragment_peaks"]
                .median()
            ),
            "minimum_fragment_peaks": (
                df["positive_fragment_peaks"]
                .min()
            ),
            "maximum_fragment_peaks": (
                df["positive_fragment_peaks"]
                .max()
            ),
            "median_precursor_mz": (
                df["precursor_mz"].median()
            ),
            "minimum_precursor_mz": (
                df["precursor_mz"].min()
            ),
            "maximum_precursor_mz": (
                df["precursor_mz"].max()
            )
        })

save_csv(
    QUALITY,
    "24_SPECTRAL_QUALITY_SUMMARY.csv"
)

ADDUCT_REPORT = (
    META.groupby(
        [
            "ion_mode",
            "adduct"
        ],
        dropna=False
    )
    .agg(
        spectra=("accession", "size"),
        unique_structures=(
            "inchikey", "nunique"
        ),
        chemical_groups=(
            "chemical_group", "nunique"
        )
    )
    .reset_index()
    .sort_values(
        "spectra",
        ascending=False
    )
)

save_csv(
    ADDUCT_REPORT,
    "25_ADDUCT_DISTRIBUTION.csv"
)

if "instrument_type" in META.columns:

    INSTRUMENT_REPORT = (
        META.groupby(
            [
                "instrument_type",
                "ion_mode"
            ],
            dropna=False
        )
        .agg(
            spectra=("accession", "size"),
            unique_structures=(
                "inchikey", "nunique"
            )
        )
        .reset_index()
        .sort_values(
            "spectra",
            ascending=False
        )
    )

    save_csv(
        INSTRUMENT_REPORT,
        "26_INSTRUMENT_DISTRIBUTION.csv"
    )

SOURCE_REPORT = (
    META.groupby("source")
    .agg(
        spectra=("accession", "size"),
        unique_structures=(
            "inchikey", "nunique"
        ),
        independent_chemical_groups=(
            "chemical_group", "nunique"
        )
    )
    .reset_index()
)

save_csv(
    SOURCE_REPORT,
    "27_FINAL_SPECTRAL_SOURCE_DISTRIBUTION.csv"
)

log(
    SOURCE_REPORT.to_string(
        index=False
    )
)

# ================================================================
# 20. VERIFY SAVED DATABASE
# ================================================================

section("VERIFYING SAVED SPECTRAL DATABASE")

with np.load(
    NPZ_PATH,
    allow_pickle=False
) as data:

    assert len(data["mz"]) == len(
        data["intensity"]
    )

    assert len(
        data["spectrum_ids"]
    ) == len(META)

    assert len(
        data["offsets"]
    ) == len(META) + 1

    assert data["offsets"][-1] == len(
        data["mz"]
    )

    assert np.array_equal(
        data["spectrum_ids"],
        SPECTRUM_IDS
    )

    assert np.array_equal(
        np.diff(data["offsets"]),
        META[
            "positive_fragment_peaks"
        ].to_numpy()
    )

    assert np.all(
        np.diff(
            data["offsets"]
        ) >= MIN_FRAGMENT_PEAKS
    )

CHECK_META = pd.read_csv(
    META_PATH
)

assert len(CHECK_META) == len(META)

assert CHECK_META[
    "accession"
].is_unique

with open(
    MGF_PATH,
    encoding="utf-8"
) as f:

    mgf_count = sum(
        line.strip() == "BEGIN IONS"
        for line in f
    )

assert mgf_count == len(META)

log("NPZ peak array integrity: VERIFIED")

log("Metadata linkage: VERIFIED")

log("MGF spectrum count: VERIFIED")

FILE_MANIFEST = []

for path in [
    NPZ_PATH,
    META_PATH,
    MGF_PATH,
    RAW_ZIP,
    LINKAGE_PATH
]:

    FILE_MANIFEST.append({
        "path": str(path),
        "bytes": path.stat().st_size,
        "sha256": file_hash(path),
        "verified": True
    })

save_csv(
    FILE_MANIFEST,
    "28_SHARED_DATABASE_FILE_MANIFEST.csv"
)

# ================================================================
# 21. COMPARE PREVIOUS AND CURRENT RECOVERY
# ================================================================

section("COMPARING PREVIOUS AND CURRENT SPECTRAL RECOVERY")

COMPARISON = []

for study, previous, meta in [
    (
        "MS2Tox",
        323,
        MS_META
    ),
    (
        "MLinvitroTox",
        226,
        ML_META
    )
]:

    current = len(meta)

    COMPARISON.append({
        "study": study,
        "previous_eligible_spectra": previous,
        "current_eligible_spectra": current,
        "difference": current - previous,
        "descriptive_expansion_ratio": (
            current / previous
        ),
        "current_unique_structures": (
            meta["inchikey"].nunique()
        ),
        "current_independent_chemical_groups": (
            meta["chemical_group"].nunique()
        )
    })

save_csv(
    COMPARISON,
    "29_PREVIOUS_VS_CURRENT_RECOVERY.csv"
)

log(
    pd.DataFrame(
        COMPARISON
    ).to_string(index=False)
)

# ================================================================
# 22. FINAL SUMMARY
# ================================================================

section("CODE 3A-2 FINAL SUMMARY")

SUMMARY = {
    "run_id": RUN_ID,
    "massbank_version": MASSBANK_VERSION,
    "massbank_doi": ARCHIVE_INFO.get("doi"),
    "official_archive_checksum_verified": True,

    "bulk_text_files_scanned": int(
        COUNTS["bulk_members_scanned"]
    ),

    "MS2Tox_original_candidate_DTXSIDs": len(
        MS_SIDS
    ),

    "MLinvitroTox_original_selected_DTXSIDs": len(
        ML_SIDS
    ),

    "MS2Tox_target_full_inchikeys": len(
        MS_KEYS
    ),

    "MLinvitroTox_target_full_inchikeys": len(
        ML_KEYS
    ),

    "MLinvitroTox_unambiguous_mapped_DTXSIDs": (
        ML_MAPPED_SIDS
    ),

    "MS2Tox_identity_conflicts": len(
        MS_CONFLICTS
    ),

    "MLinvitroTox_identity_conflicts": len(
        ML_CONFLICTS
    ),

    "shared_target_structures": len(
        BOTH_KEYS
    ),

    "combined_target_structures": len(
        ALL_KEYS
    ),

    "bulk_eligible_before_deduplication": (
        BULK_ELIGIBLE
    ),

    "previous_cache_eligible_records": (
        CACHE_ELIGIBLE
    ),

    "previous_peak_array_eligible_records": (
        PREVIOUS_ARRAY_ELIGIBLE
    ),

    "connectivity_only_records_excluded": len(
        CONNECTIVITY_ONLY
    ),

    "duplicate_spectra_removed": len(
        DUPLICATE_REPORT
    ),

    "conflicting_accessions_excluded": len(
        CONFLICT_ACCESSIONS
    ),

    "shared_final_eligible_spectra": len(
        META
    ),

    "shared_unique_full_inchikeys": int(
        META["inchikey"].nunique()
    ),

    "shared_independent_chemical_groups": int(
        META["chemical_group"].nunique()
    ),

    "MS2Tox_eligible_spectra": len(
        MS_META
    ),

    "MS2Tox_unique_full_inchikeys": int(
        MS_META["inchikey"].nunique()
    ),

    "MS2Tox_independent_chemical_groups": int(
        MS_META["chemical_group"].nunique()
    ),

    "MLinvitroTox_eligible_spectra": len(
        ML_META
    ),

    "MLinvitroTox_unique_full_inchikeys": int(
        ML_META["inchikey"].nunique()
    ),

    "MLinvitroTox_independent_chemical_groups": int(
        ML_META["chemical_group"].nunique()
    ),

    "spectra_shared_by_both_studies": len(
        BOTH_META
    ),

    "MLinvitroTox_assays_evaluated": len(
        ASSAY_REPORT
    ),

    "assays_with_at_least_100_chemical_groups": int(
        (
            ASSAY_REPORT[
                "independent_chemical_groups"
            ] >= 100
        ).sum()
    ),

    "assays_with_at_least_300_chemical_groups": int(
        (
            ASSAY_REPORT[
                "independent_chemical_groups"
            ] >= 300
        ).sum()
    ),

    "assays_with_at_least_500_chemical_groups": int(
        (
            ASSAY_REPORT[
                "independent_chemical_groups"
            ] >= 500
        ).sum()
    ),

    "total_experimental_fragment_peaks": len(
        MZ_ARRAY
    ),

    "spectral_parsing_errors": len(
        PARSING_ERRORS
    ),

    "warnings": len(ERRORS),

    "peak_data_integrity_verified": True,

    "experimental_toxicity_labels_verified": False,

    "EPA_activity_labels_recovered": False,

    "classification_ready": False,

    "regression_ready": False,

    "model_training_performed": False,

    "sirius_processing_performed": False,

    "runtime_minutes": round(
        (time.time() - START) / 60,
        2
    )
}

for key, value in SUMMARY.items():

    log(f"{key}: {value}")

save_csv(
    [SUMMARY],
    "30_FINAL_CODE_03A2_SUMMARY.csv"
)

save_json(
    SUMMARY,
    REPORT_DIR /
    "30_FINAL_CODE_03A2_SUMMARY.json"
)

save_csv(
    pd.DataFrame(
        ERRORS,
        columns=["stage", "message"]
    ),
    "31_CODE_03A2_ERRORS_AND_WARNINGS.csv"
)

# ================================================================
# 23. SAVE CONFIGURATION FOR SUBSEQUENT CODES
# ================================================================

FINAL_CONFIG = {
    **CONFIG,

    "report_directory": str(
        REPORT_DIR
    ),

    "shared_output_directory": str(
        OUTPUT_DIR
    ),

    "verified_massbank_archive": str(
        PERSISTENT_ARCHIVE
    ),

    "MS2Tox_original_toxicity_table": str(
        MS_TARGET_FILE
    ),

    "MLinvitroTox_original_association_table": str(
        ML_ASSOC_FILE
    ),

    "MS2Tox_chemical_pool": str(
        REPORT_DIR /
        "06_MS2TOX_VERIFIED_CHEMICAL_POOL.csv"
    ),

    "MLinvitroTox_chemical_pool": str(
        REPORT_DIR /
        "07_MLINVITROTOX_VERIFIED_CHEMICAL_POOL.csv"
    ),

    "shared_peak_npz": str(
        NPZ_PATH
    ),

    "shared_metadata_csv": str(
        META_PATH
    ),

    "shared_mgf": str(
        MGF_PATH
    ),

    "shared_chemical_linkage": str(
        LINKAGE_PATH
    ),

    "original_matched_records_zip": str(
        RAW_ZIP
    ),

    "MS2Tox_spectral_directory": str(
        MS_OUTPUT
    ),

    "MLinvitroTox_spectral_directory": str(
        ML_OUTPUT
    ),

    "assay_spectral_availability": str(
        REPORT_DIR /
        "23_ALL_490_ASSAY_SPECTRAL_AVAILABILITY.csv"
    ),

    "summary": SUMMARY
}

save_json(
    FINAL_CONFIG,
    REPORT_DIR /
    "32_CODE_03A2_FINAL_CONFIGURATION.json"
)

save_json(
    FINAL_CONFIG,
    INVENTORY_DIR /
    "LATEST_CODE_03A2_CONFIGURATION.json"
)

save_json(
    SUMMARY,
    INVENTORY_DIR /
    "LATEST_CODE_03A2_SUMMARY.json"
)

# ================================================================
# 24. PREPARE RESULTS PACKAGE
# ================================================================

section("PREPARING RESULTS PACKAGE")

log(
    f"Full report directory: "
    f"{REPORT_DIR}"
)

log(
    f"Shared spectral database: "
    f"{OUTPUT_DIR}"
)

log("Important results:")

for filename in [
    "05_STUDY_CHEMICAL_IDENTITY_SUMMARY.csv",
    "08_STUDY_SPECIFIC_IDENTITY_CONFLICTS.csv",
    "18_STUDY_SPECTRAL_COVERAGE.csv",
    "22_PRELIMINARY_MS2TOX_ENDPOINT_AVAILABILITY.csv",
    "23_ALL_490_ASSAY_SPECTRAL_AVAILABILITY.csv",
    "24_SPECTRAL_QUALITY_SUMMARY.csv",
    "25_ADDUCT_DISTRIBUTION.csv",
    "26_INSTRUMENT_DISTRIBUTION.csv",
    "29_PREVIOUS_VS_CURRENT_RECOVERY.csv",
    "30_FINAL_CODE_03A2_SUMMARY.csv",
    "31_CODE_03A2_ERRORS_AND_WARNINGS.csv"
]:

    log(filename)

section("CODE 3A-2 COMPLETED")

log("No additional MassBank downloads.")
log("No SIRIUS processing.")
log("No toxicity labels invented.")
log("No model training performed.")
log("Next step: Code 3B — EPA activity labels.")

RESULTS_ZIP = shutil.make_archive(
    str(
        LOCAL_RUN /
        "CODE_03A2_RESULTS"
    ),
    "zip",
    root_dir=str(REPORT_DIR)
)

PERSISTENT_RESULTS_ZIP = (
    REPORT_DIR.parent /
    f"CODE_03A2_RESULTS_{RUN_ID}.zip"
)

shutil.copy2(
    RESULTS_ZIP,
    PERSISTENT_RESULTS_ZIP
)

print()
print("RESULTS ZIP CREATED:")
print(RESULTS_ZIP)
print()
print("Persistent Google Drive copy:")
print(PERSISTENT_RESULTS_ZIP)
print()
print("Download using:")
print("from google.colab import files")
print(
    f"files.download({RESULTS_ZIP!r})"
)
