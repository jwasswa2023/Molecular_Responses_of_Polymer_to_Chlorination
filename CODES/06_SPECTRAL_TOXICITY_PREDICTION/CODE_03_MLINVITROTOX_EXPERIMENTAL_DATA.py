
# ======================================================================
# SPECTRAL TOXICITY MODEL DEVELOPMENT
#
# CODE 3:
# RECOVERY OF MLINVITROTOX EXPERIMENTAL BIOACTIVITY
# LABELS AND PAIRED EXPERIMENTAL MS/MS SPECTRA
#
# Original study:
# MLinvitroTox reloaded (2025)
#
# Experimental data:
# EPA ToxCast invitroDB v4.1
# MassBank
#
# Objectives:
#   1. Recover all 490 original assay definitions
#   2. Recover original chemical-assay associations
#   3. Search for existing experimental activity labels
#   4. Retrieve EPA invitroDB v4.1 data
#   5. Recover actual MassBank MS/MS spectra
#   6. Match spectra to experimental activity labels
#   7. Quantify active/inactive chemical availability
#
# IMPORTANT:
#   - No model training
#   - No SIRIUS processing
#   - No predicted labels used as experimental labels
#   - No untested chemicals treated as inactive
#   - No arbitrary conversion of continuous hitcalls
#   - No automatic resolution of conflicting labels
# ======================================================================

from google.colab import drive
from pathlib import Path as _DrivePath
if not _DrivePath("/content/drive/MyDrive").is_dir():
    drive.mount("/content/drive")
from pathlib import Path
from datetime import datetime
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from IPython.display import display

import pandas as pd
import numpy as np

import os
import re
import io
import csv
import json
import time
import shutil
import hashlib
import zipfile
import tarfile
import requests
import threading
import subprocess
import sys

START_TIME = time.time()

# ======================================================================
# 1. CONFIGURATION
# ======================================================================

STUDY_DIR = Path(
    "/content/drive/MyDrive/Colab Notebooks/"
    "NEW PLASTIC STUDY"
)

TOX_DIR = STUDY_DIR / "TOXICITY_STUDY"

ROOT = (
    TOX_DIR
    / "SPECTRAL_TOXICITY_MODEL_DEVELOPMENT"
)

OLD_ML_DIR = (
    TOX_DIR / "MLINVITROTOX_STUDY"
)

RUN_ID = datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

CODE_DIR = (
    ROOT / "00_DATA_INVENTORY"
    / "CODE_03_MLINVITROTOX_PAIRED_DATA"
    / RUN_ID
)

LOCAL_DIR = Path(
    "/content/MLINVITROTOX_CODE03"
)

SOURCE_LOCAL = (
    LOCAL_DIR / "ORIGINAL_SOURCE"
)

MODEL_LOCAL = (
    LOCAL_DIR / "ORIGINAL_MODELS"
)

EPA_DIR = (
    ROOT / "01_EXPERIMENTAL_TOXICITY_DATA"
    / "MLinvitroTox" / "EPA_INVITRODB_V4_1"
)

ACTIVITY_DIR = (
    ROOT / "01_EXPERIMENTAL_TOXICITY_DATA"
    / "MLinvitroTox" / "CODE_03" / RUN_ID
)

SPECTRAL_DIR = (
    ROOT / "02_MASSBANK_SPECTRA"
    / "MLinvitroTox" / "CODE_03" / RUN_ID
)

PAIRED_DIR = (
    ROOT / "06_SPECTRAL_VALIDATION"
    / "MLinvitroTox" / "CODE_03" / RUN_ID
)

# Shared persistent cache for future studies.

MASSBANK_CACHE = (
    ROOT / "02_MASSBANK_SPECTRA"
    / "SHARED_MASSBANK_CACHE"
)

CODE02_CACHE = (
    ROOT / "02_MASSBANK_SPECTRA"
    / "MS2Tox" / "MASSBANK_RECORD_CACHE"
)

for folder in [
    CODE_DIR,
    LOCAL_DIR,
    SOURCE_LOCAL,
    MODEL_LOCAL,
    EPA_DIR,
    ACTIVITY_DIR,
    SPECTRAL_DIR,
    PAIRED_DIR,
    MASSBANK_CACHE
]:

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

LOG_FILE = (
    CODE_DIR / "CODE_03_EXECUTION_LOG.txt"
)

EXPECTED_ASSAYS = 490

EPA_ARTICLE_ID = 6062623
EPA_VERSION = 11

EPA_API = (
    "https://api.figshare.com/v2/articles/"
    f"{EPA_ARTICLE_ID}/versions/{EPA_VERSION}"
)

EPA_DOI = (
    "10.23645/epacomptox.6062623.v11"
)

DOWNLOAD_EPA_DATA = True
DOWNLOAD_MASSBANK_SPECTRA = True

# Use a conservative number of workers.
MAX_DOWNLOAD_WORKERS = 6

REQUEST_TIMEOUT = 45

MIN_VALID_FRAGMENTS = 5

# Download size protection for Colab.
# Large SQL dumps are inventoried but not
# automatically downloaded.

MAX_SINGLE_EPA_DOWNLOAD_GB = 3

# The code recovers all reference accessions
# associated with eligible original chemicals.
# There is no arbitrary spectrum-count limit.

# Continuous hitcalls will NOT automatically
# be converted to binary labels.

ALLOW_UNVERIFIED_HITCALL_THRESHOLD = False

# ======================================================================
# 2. GENERAL HELPERS
# ======================================================================

ERRORS = []

def log(message):

    message = str(message)

    print(message, flush=True)

    with open(
        LOG_FILE,
        "a",
        encoding="utf-8"
    ) as f:

        f.write(message + "\n")


def section(title):

    log("\n" + "=" * 90)
    log(title)
    log("=" * 90)


def record_error(stage, source, message):

    ERRORS.append({
        "stage": stage,
        "source": str(source),
        "error": str(message)
    })

    log(
        f"WARNING | {stage} | {message}"
    )


def save_json(data, path):

    Path(path).write_text(
        json.dumps(
            data,
            indent=2,
            default=str
        ),
        encoding="utf-8"
    )


def save_table(records, filename):

    df = (
        records
        if isinstance(records, pd.DataFrame)
        else pd.DataFrame(records)
    )

    df.to_csv(
        CODE_DIR / filename,
        index=False
    )

    return df


def clean(value):

    if value is None:

        return ""

    try:

        if pd.isna(value):

            return ""

    except Exception:

        pass

    value = str(value).strip()

    if value.lower() in {
        "", "nan", "none", "null", "na"
    }:

        return ""

    return value


def normalize(value):

    return re.sub(
        r"[^a-z0-9]+",
        "",
        str(value).lower()
    )


def find_column(columns, aliases):

    lookup = {
        normalize(column): column
        for column in columns
    }

    for alias in aliases:

        key = normalize(alias)

        if key in lookup:

            return lookup[key]

    return None


def file_hash(path, algorithm="sha256"):

    digest = hashlib.new(algorithm)

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def read_text(path):

    return Path(path).read_text(
        encoding="utf-8",
        errors="replace"
    )


def read_table(path, nrows=None):

    path = Path(path)

    suffix = path.suffix.lower()

    if suffix == ".parquet":

        if nrows is not None:

            import pyarrow.parquet as pq

            pf = pq.ParquetFile(path)

            batch = next(
                pf.iter_batches(
                    batch_size=nrows
                ),
                None
            )

            if batch is None:

                return pd.DataFrame(
                    columns=pf.schema.names
                )

            return batch.to_pandas()

        return pd.read_parquet(path)

    if suffix in {".xlsx", ".xls"}:

        return pd.read_excel(
            path,
            nrows=nrows
        )

    with open(
        path,
        "r",
        encoding="utf-8-sig",
        errors="replace"
    ) as f:

        sample = f.read(65536)

    try:

        delimiter = csv.Sniffer().sniff(
            sample,
            delimiters=",;\t|"
        ).delimiter

    except csv.Error:

        first = sample.splitlines()[0]

        delimiter = max(
            [",", ";", "\t", "|"],
            key=first.count
        )

    return pd.read_csv(
        path,
        sep=delimiter,
        nrows=nrows,
        low_memory=False,
        encoding="utf-8-sig",
        encoding_errors="replace"
    )


def safe_extract(archive, destination):

    archive = Path(archive)
    destination = Path(destination)

    destination.mkdir(
        parents=True,
        exist_ok=True
    )

    base = destination.resolve()

    if zipfile.is_zipfile(archive):

        with zipfile.ZipFile(archive) as z:

            for member in z.infolist():

                target = (
                    destination
                    / member.filename
                ).resolve()

                if not target.is_relative_to(base):

                    raise ValueError(
                        "Unsafe ZIP archive path."
                    )

                mode = (
                    member.external_attr >> 16
                )

                if (mode & 0o170000) == 0o120000:

                    raise ValueError(
                        "Symbolic link in ZIP."
                    )

            z.extractall(destination)

    elif tarfile.is_tarfile(archive):

        with tarfile.open(
            archive,
            "r:*"
        ) as t:

            members = t.getmembers()

            for member in members:

                target = (
                    destination / member.name
                ).resolve()

                if not target.is_relative_to(base):

                    raise ValueError(
                        "Unsafe TAR archive path."
                    )

                if not (
                    member.isfile()
                    or member.isdir()
                ):

                    raise ValueError(
                        "Unsupported TAR member."
                    )

            t.extractall(destination)

    else:

        raise ValueError(
            "Unsupported archive format."
        )


def download_file(
    url,
    destination,
    expected_md5=None
):

    destination = Path(destination)

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if destination.is_file():

        if (
            expected_md5 is None
            or file_hash(
                destination,
                "md5"
            ) == expected_md5
        ):

            return destination

    temporary = destination.with_suffix(
        destination.suffix + ".partial"
    )

    with requests.get(
        url,
        stream=True,
        timeout=(30, 120)
    ) as response:

        response.raise_for_status()

        with open(
            temporary,
            "wb"
        ) as f:

            for block in response.iter_content(
                chunk_size=1024 * 1024
            ):

                if block:

                    f.write(block)

    if expected_md5:

        actual_md5 = file_hash(
            temporary,
            "md5"
        )

        if actual_md5 != expected_md5:

            raise ValueError(
                "Downloaded file MD5 mismatch."
            )

    temporary.replace(destination)

    return destination


section("CODE 3: MLINVITROTOX PAIRED DATA RECOVERY")

log(f"Study root: {ROOT}")
log(f"Output directory: {CODE_DIR}")
log(f"EPA database DOI: {EPA_DOI}")

# ======================================================================
# 3. VERIFY CHEMICAL STRUCTURE TOOLS
# ======================================================================

try:

    from rdkit import Chem
    from rdkit.Chem import inchi

except ImportError:

    subprocess.check_call([
        sys.executable,
        "-m",
        "pip",
        "install",
        "-q",
        "rdkit"
    ])

    from rdkit import Chem
    from rdkit.Chem import inchi

from rdkit import RDLogger

RDLogger.DisableLog("rdApp.warning")
RDLogger.DisableLog("rdApp.error")

STRUCTURE_CACHE = {}


def valid_key(value):

    value = clean(value).upper()

    if re.fullmatch(
        r"[A-Z]{14}-[A-Z]{10}-[A-Z]",
        value
    ):

        return value

    return ""


def valid_dtxsid(value):

    value = clean(value).upper()

    if re.fullmatch(
        r"DTXSID\d+",
        value
    ):

        return value

    return ""


def structure_key(
    smiles="",
    inchi_string=""
):

    smiles = clean(smiles)
    inchi_string = clean(inchi_string)

    cache_key = (
        smiles,
        inchi_string
    )

    if cache_key in STRUCTURE_CACHE:

        return STRUCTURE_CACHE[cache_key]

    result = ""

    try:

        mol = None

        if inchi_string.startswith("InChI="):

            mol = Chem.MolFromInchi(
                inchi_string
            )

        if mol is None and smiles:

            mol = Chem.MolFromSmiles(
                smiles
            )

        if mol is not None:

            result = inchi.MolToInchiKey(
                mol
            )

    except Exception:

        pass

    STRUCTURE_CACHE[
        cache_key
    ] = result

    return result


# ======================================================================
# 4. RECOVER ORIGINAL MLINVITROTOX RESOURCES
# ======================================================================

section("RECOVERING ORIGINAL MLINVITROTOX RESOURCES")

SOURCE_ROOTS = []

MODEL_ROOTS = []

possible_source_roots = [
    Path(
        "/content/MLINVITROTOX_WORKSPACE/"
        "PACKAGE_SOURCE/mlinvitrotox-0.3.5"
    ),

    ROOT / "11_ORIGINAL_REPOSITORIES"
    / "MLinvitroTox",

    SOURCE_LOCAL
]

possible_model_roots = [
    Path(
        "/content/MLINVITROTOX_WORKSPACE/"
        "EXTRACTED_MODELS"
    ),

    MODEL_LOCAL
]

old_config = (
    OLD_ML_DIR / "00_INVENTORY"
    / "LATEST_CODE_01_CONFIGURATION.json"
)

if old_config.is_file():

    config = json.loads(
        old_config.read_text()
    )

    for key in [
        "package_source_directory",
        "tutorial_local_directory"
    ]:

        value = config.get(key)

        if value:

            possible_source_roots.append(
                Path(value)
            )

    value = config.get(
        "extracted_model_directory"
    )

    if value:

        possible_model_roots.append(
            Path(value)
        )

# Recover package source if Colab was restarted.

source_available = any(
    root.is_dir()
    and any(root.rglob(
        "training_true-fps.parquet"
    ))
    for root in possible_source_roots
)

if not source_available:

    source_archives = []

    package_dir = (
        OLD_ML_DIR / "02_MODELS"
        / "OFFICIAL_PACKAGE"
    )

    if package_dir.is_dir():

        source_archives.extend(
            package_dir.rglob("*.tar.gz")
        )

        source_archives.extend(
            package_dir.rglob("*.zip")
        )

    for archive in source_archives:

        try:

            log(
                f"Extracting source: "
                f"{archive.name}"
            )

            safe_extract(
                archive,
                SOURCE_LOCAL
            )

        except Exception as e:

            record_error(
                "source_extraction",
                archive,
                e
            )

# Recover pretrained model archive if needed.

model_available = any(
    root.is_dir()
    and any(
        root.rglob(
            "selected_chemicals.csv"
        )
    )
    for root in possible_model_roots
)

if not model_available:

    model_archives = []

    pretrained_dir = (
        OLD_ML_DIR / "02_MODELS"
        / "PRETRAINED_MODELS"
    )

    if pretrained_dir.is_dir():

        model_archives.extend(
            pretrained_dir.rglob("*.itox")
        )

        model_archives.extend(
            pretrained_dir.rglob("*.zip")
        )

    for archive in model_archives:

        try:

            log(
                f"Extracting models: "
                f"{archive.name}"
            )

            safe_extract(
                archive,
                MODEL_LOCAL
            )

        except Exception as e:

            record_error(
                "model_extraction",
                archive,
                e
            )

SOURCE_ROOTS = list(dict.fromkeys(
    root.resolve()
    for root in possible_source_roots
    if root.is_dir()
))

MODEL_ROOTS = list(dict.fromkeys(
    root.resolve()
    for root in possible_model_roots
    if root.is_dir()
))

ALL_ROOTS = list(dict.fromkeys(
    SOURCE_ROOTS
    + MODEL_ROOTS
    + [
        ROOT / "01_EXPERIMENTAL_TOXICITY_DATA"
        / "MLinvitroTox",

        ROOT / "11_ORIGINAL_REPOSITORIES"
    ]
))

for root in ALL_ROOTS:

    if root.is_dir():

        log(f"Available resource: {root}")

# ======================================================================
# 5. INVENTORY ORIGINAL DATA FILES
# ======================================================================

section("INVENTORYING ORIGINAL DATA FILES")

FILE_RECORDS = []
SEEN_HASHES = set()

SUPPORTED_TABLES = {
    ".csv",
    ".tsv",
    ".txt",
    ".parquet",
    ".xlsx",
    ".xls"
}

for root in ALL_ROOTS:

    if not root.is_dir():

        continue

    for path in root.rglob("*"):

        if not path.is_file():

            continue

        if ".git" in path.parts:

            continue

        if path.suffix.lower() not in (
            SUPPORTED_TABLES
            | {".py", ".r", ".rmd"}
        ):

            continue

        # Exclude outputs generated by Code 3
        # and unrelated previous analyses.

        if any(
            part == "CODE_03"
            for part in path.parts
        ):

            continue

        if path.is_relative_to(EPA_DIR):

            continue

        try:

            digest = file_hash(path)

            if digest in SEEN_HASHES:

                continue

            SEEN_HASHES.add(digest)

            FILE_RECORDS.append({
                "path": str(path),
                "filename": path.name,
                "size_bytes":
                    path.stat().st_size,
                "sha256": digest,
                "extension":
                    path.suffix.lower()
            })

        except Exception as e:

            record_error(
                "file_inventory",
                path,
                e
            )

inventory_df = save_table(
    FILE_RECORDS,
    "01_ORIGINAL_FILE_INVENTORY.csv"
)

log(
    f"Unique source files: "
    f"{len(inventory_df):,}"
)

ALL_FILES = [
    Path(record["path"])
    for record in FILE_RECORDS
]


def find_original_files(filename):

    return [
        path
        for path in ALL_FILES
        if path.name.lower()
        == filename.lower()
    ]


# ======================================================================
# 6. RECOVER ORIGINAL ASSAY MEMBERSHIP
# ======================================================================

section("RECOVERING ORIGINAL ASSAY DEFINITIONS")

ASSAY_MEMBERSHIP = []
ASSAY_RECORDS = []

selected_chemical_files = (
    find_original_files(
        "selected_chemicals.csv"
    )
)

for path in selected_chemical_files:

    try:

        # Expected original layout:
        # hitcall_c/classification/<aeid>/
        # selected_chemicals.csv

        numeric_parents = [
            part
            for part in reversed(
                path.parent.parts
            )
            if part.isdigit()
        ]

        if not numeric_parents:

            continue

        assay_id = int(
            numeric_parents[0]
        )

        df = read_table(path)

        dtxsid_col = find_column(
            df.columns,
            [
                "DTXSID",
                "dsstox_substance_id"
            ]
        )

        if dtxsid_col is None:

            continue

        chemicals = sorted({
            valid_dtxsid(value)
            for value in df[dtxsid_col]
            if valid_dtxsid(value)
        })

        ASSAY_RECORDS.append({
            "aeid": assay_id,
            "selected_chemicals":
                len(chemicals),
            "source_file": str(path)
        })

        for dtxsid in chemicals:

            ASSAY_MEMBERSHIP.append({
                "aeid": assay_id,
                "dtxsid": dtxsid
            })

    except Exception as e:

        record_error(
            "assay_membership",
            path,
            e
        )

membership_df = pd.DataFrame(
    ASSAY_MEMBERSHIP,
    columns=["aeid", "dtxsid"]
).drop_duplicates()

assay_df = pd.DataFrame(
    ASSAY_RECORDS,
    columns=[
        "aeid",
        "selected_chemicals",
        "source_file"
    ]
)

ASSAY_IDS = set(
    membership_df["aeid"]
)

ORIGINAL_CHEMICALS = set(
    membership_df["dtxsid"]
)

membership_df.to_csv(
    ACTIVITY_DIR
    / "ORIGINAL_ASSAY_CHEMICAL_MEMBERSHIP.csv",
    index=False
)

save_table(
    assay_df,
    "02_ORIGINAL_ASSAY_INVENTORY.csv"
)

log(
    f"Original assay endpoints: "
    f"{len(ASSAY_IDS):,}"
)

log(
    f"Unique original selected chemicals: "
    f"{len(ORIGINAL_CHEMICALS):,}"
)

log(
    f"Unique chemical-assay associations: "
    f"{len(membership_df):,}"
)

assert ASSAY_IDS, (
    "Original assay membership not recovered. "
    "Check the pretrained model archive."
)

if len(ASSAY_IDS) != EXPECTED_ASSAYS:

    record_error(
        "assay_count",
        "original_models",
        f"Expected {EXPECTED_ASSAYS}; "
        f"recovered {len(ASSAY_IDS)}."
    )

display(
    assay_df.head(20)
)

# ======================================================================
# 7. RECOVER ORIGINAL CHEMICAL IDENTIFIERS
# ======================================================================

section("RECOVERING ORIGINAL CHEMICAL IDENTIFIERS")

CHEMICAL_RECORDS = []

chemical_files = [
    path
    for path in ALL_FILES
    if (
        "chemical_list_toxcast"
        in path.name.lower()
        or path.name.lower()
        == "massbank_guid-dtxsid.csv"
    )
]

for path in chemical_files:

    try:

        df = read_table(path)

        dtxsid_col = find_column(
            df.columns,
            ["DTXSID"]
        )

        if dtxsid_col is None:

            continue

        smiles_col = find_column(
            df.columns,
            [
                "standardized_smiles",
                "SMILES",
                "canonical_smiles"
            ]
        )

        key_col = find_column(
            df.columns,
            ["INCHIKEY", "INCHI_KEY"]
        )

        inchi_col = find_column(
            df.columns,
            ["INCHI STRING", "INCHI"]
        )

        cas_col = find_column(
            df.columns,
            ["CASRN", "CAS"]
        )

        for _, row in df.iterrows():

            dtxsid = valid_dtxsid(
                row[dtxsid_col]
            )

            if dtxsid not in ORIGINAL_CHEMICALS:

                continue

            smiles = (
                clean(row[smiles_col])
                if smiles_col is not None
                else ""
            )

            inchi_string = (
                clean(row[inchi_col])
                if inchi_col is not None
                else ""
            )

            reported_key = (
                valid_key(row[key_col])
                if key_col is not None
                else ""
            )

            calculated_key = structure_key(
                smiles,
                inchi_string
            )

            conflict = bool(
                reported_key
                and calculated_key
                and reported_key
                != calculated_key
            )

            CHEMICAL_RECORDS.append({
                "dtxsid": dtxsid,
                "smiles": smiles,
                "reported_inchikey":
                    reported_key,
                "calculated_inchikey":
                    calculated_key,
                "inchikey": (
                    ""
                    if conflict
                    else reported_key
                    or calculated_key
                ),
                "identifier_conflict":
                    conflict,
                "cas": (
                    clean(row[cas_col])
                    if cas_col is not None
                    else ""
                ),
                "source_file": str(path)
            })

    except Exception as e:

        record_error(
            "chemical_identifiers",
            path,
            e
        )

chem_df = pd.DataFrame(
    CHEMICAL_RECORDS,
    columns=[
        "dtxsid",
        "smiles",
        "reported_inchikey",
        "calculated_inchikey",
        "inchikey",
        "identifier_conflict",
        "cas",
        "source_file"
    ]
).drop_duplicates()

chem_df.to_csv(
    ACTIVITY_DIR
    / "ORIGINAL_CHEMICAL_IDENTIFIERS.csv",
    index=False
)

KEY_TO_DTXSID = defaultdict(set)
DTXSID_TO_KEY = defaultdict(set)

for row in chem_df.itertuples():

    if (
        row.identifier_conflict
        or not row.inchikey
    ):

        continue

    KEY_TO_DTXSID[
        row.inchikey
    ].add(row.dtxsid)

    DTXSID_TO_KEY[
        row.dtxsid
    ].add(row.inchikey)

log(
    f"Original chemicals with full InChIKeys: "
    f"{len(DTXSID_TO_KEY):,}"
)

log(
    f"Unique full InChIKeys: "
    f"{len(KEY_TO_DTXSID):,}"
)

# ======================================================================
# 8. RECOVER ASSAY METADATA
# ======================================================================

section("RECOVERING BIOLOGICAL ASSAY METADATA")

assay_metadata_files = [
    path
    for path in ALL_FILES
    if path.name.lower() in {
        "assay_overview_selected.csv",
        "selected_aeids.csv",
        "ice_reference_file_mechtargets_aeid.csv"
    }
]

ASSAY_METADATA = []

for path in assay_metadata_files:

    try:

        df = read_table(path)

        assay_col = find_column(
            df.columns,
            [
                "aeid",
                "assay_endpoint_id"
            ]
        )

        if assay_col is None:

            continue

        df["aeid"] = pd.to_numeric(
            df[assay_col],
            errors="coerce"
        )

        df = df[
            df["aeid"].isin(
                ASSAY_IDS
            )
        ].copy()

        df["_source_file"] = str(path)

        ASSAY_METADATA.append(df)

    except Exception as e:

        record_error(
            "assay_metadata",
            path,
            e
        )

assay_metadata_df = (
    pd.concat(
        ASSAY_METADATA,
        ignore_index=True,
        sort=False
    )
    if ASSAY_METADATA
    else pd.DataFrame()
)

assay_metadata_df.to_csv(
    ACTIVITY_DIR
    / "ORIGINAL_ASSAY_METADATA.csv",
    index=False
)

log(
    f"Assay metadata records: "
    f"{len(assay_metadata_df):,}"
)

# ======================================================================
# 9. RECOVER ORIGINAL LABEL PROCESSING EVIDENCE
# ======================================================================

section("INSPECTING ORIGINAL LABEL PROCESSING")

SOURCE_EVIDENCE = []

pattern = re.compile(
    r"hitcall_c|hitcall|pytcpl|"
    r"invitrodb|mc5|mc6|"
    r"activity_label|"
    r"active.*inactive|"
    r"cutoff|threshold|"
    r"selected_chemicals|"
    r"selected_aeids",
    re.IGNORECASE
)

for path in ALL_FILES:

    if path.suffix.lower() not in {
        ".py", ".r", ".rmd"
    }:

        continue

    try:

        lines = read_text(path).splitlines()

        selected = set()

        for index, line in enumerate(lines):

            if pattern.search(line):

                selected.update(
                    range(
                        max(0, index - 3),
                        min(
                            len(lines),
                            index + 4
                        )
                    )
                )

        for index in sorted(selected):

            SOURCE_EVIDENCE.append({
                "source_file": str(path),
                "line_number": index + 1,
                "source_line": lines[index]
            })

    except Exception as e:

        record_error(
            "label_source_evidence",
            path,
            e
        )

source_evidence_df = save_table(
    SOURCE_EVIDENCE,
    "03_ORIGINAL_LABEL_PROCESSING_EVIDENCE.csv"
)

log(
    f"Original label-processing evidence lines: "
    f"{len(source_evidence_df):,}"
)

if len(source_evidence_df):

    display(
        source_evidence_df[
            source_evidence_df[
                "source_line"
            ].str.contains(
                "hitcall_c|pytcpl|threshold",
                case=False,
                regex=True,
                na=False
            )
        ].head(40)
    )

# ======================================================================
# 10. SEARCH EXISTING DATA FOR EXPERIMENTAL LABELS
# ======================================================================

section("SEARCHING EXISTING EXPERIMENTAL LABEL TABLES")

LABEL_TABLES = []
TABLE_SCHEMAS = []

LABEL_ALIASES = [
    "hitcall_c",
    "hitcall",
    "hitc",
    "activity_label",
    "experimental_activity",
    "binary_activity",
    "activity",
    "active",
    "label",
    "target",
    "y"
]

for path in ALL_FILES:

    if path.suffix.lower() not in (
        SUPPORTED_TABLES
    ):

        continue

    if path.name.lower() in {
        "selected_features.csv",
        "selected_chemicals.csv"
    }:

        continue

    try:

        preview = read_table(
            path,
            nrows=20
        )

        columns = list(preview.columns)

        dtxsid_col = find_column(
            columns,
            ["DTXSID"]
        )

        assay_col = find_column(
            columns,
            [
                "aeid",
                "assay_endpoint_id"
            ]
        )

        label_cols = [
            column
            for column in columns
            if normalize(column) in {
                normalize(alias)
                for alias in LABEL_ALIASES
            }
        ]

        wide_assay_cols = []

        for column in columns:

            match = re.fullmatch(
                r"(?:aeid[_ .-]?)?(\d+)",
                str(column),
                flags=re.IGNORECASE
            )

            if match:

                assay_id = int(
                    match.group(1)
                )

                if assay_id in ASSAY_IDS:

                    wide_assay_cols.append(
                        str(column)
                    )

        # Avoid mistaking numeric molecular
        # fingerprint columns for assay IDs.

        fingerprint_context = bool(
            re.search(
                r"fingerprint|true-fps|"
                r"pred-fps|selected_features",
                str(path),
                re.IGNORECASE
            )
        )

        TABLE_SCHEMAS.append({
            "source_file": str(path),
            "columns": len(columns),
            "column_names": json.dumps(
                list(map(str, columns))
            ),
            "dtxsid_column": dtxsid_col,
            "assay_column": assay_col,
            "label_columns":
                ";".join(
                    map(str, label_cols)
                ),
            "possible_wide_assay_columns":
                len(wide_assay_cols),
            "fingerprint_context":
                fingerprint_context
        })

        if fingerprint_context:

            continue

        # Only accept explicit chemical,
        # assay and activity columns as
        # candidate long-format labels.

        if (
            dtxsid_col is not None
            and assay_col is not None
            and label_cols
        ):

            LABEL_TABLES.append({
                "path": str(path),
                "source_type":
                    "ORIGINAL_PACKAGE",
                "format": "LONG",
                "chemical_column":
                    str(dtxsid_col),
                "assay_column":
                    str(assay_col),
                "label_columns":
                    list(map(str, label_cols))
            })

            log(
                f"Candidate original label table: "
                f"{path.name}"
            )

        elif (
            dtxsid_col is not None
            and len(wide_assay_cols) >= 5
            and re.search(
                r"hitcall|activity|bioactivity",
                path.name,
                re.IGNORECASE
            )
        ):

            LABEL_TABLES.append({
                "path": str(path),
                "source_type":
                    "ORIGINAL_PACKAGE",
                "format": "WIDE",
                "chemical_column":
                    str(dtxsid_col),
                "assay_columns":
                    wide_assay_cols
            })

    except Exception as e:

        record_error(
            "existing_label_inventory",
            path,
            e
        )

save_table(
    TABLE_SCHEMAS,
    "04_ORIGINAL_TABLE_SCHEMA_INVENTORY.csv"
)

save_json(
    LABEL_TABLES,
    CODE_DIR
    / "05_EXISTING_LABEL_TABLE_CANDIDATES.json"
)

log(
    f"Existing candidate activity tables: "
    f"{len(LABEL_TABLES):,}"
)

# ======================================================================
# 11. RETRIEVE OFFICIAL EPA INVITRODB V4.1 METADATA
# ======================================================================

section("RETRIEVING OFFICIAL EPA INVITRODB V4.1")

EPA_FILES = []

EPA_METADATA = {}

try:

    response = requests.get(
        EPA_API,
        timeout=REQUEST_TIMEOUT
    )

    response.raise_for_status()

    EPA_METADATA = response.json()

    save_json(
        EPA_METADATA,
        EPA_DIR
        / "EPA_INVITRODB_V4_1_METADATA.json"
    )

    log(
        "EPA dataset title: "
        + str(
            EPA_METADATA.get("title")
        )
    )

    log(
        "EPA dataset DOI: "
        + str(
            EPA_METADATA.get("doi")
        )
    )

    returned_doi = str(
        EPA_METADATA.get("doi", "")
    ).lower()

    if returned_doi != EPA_DOI.lower():

        raise ValueError(
            "EPA DOI/version mismatch."
        )

    for file in EPA_METADATA.get(
        "files",
        []
    ):

        EPA_FILES.append({
            "file_id": file.get("id"),
            "filename": file.get("name"),
            "size_bytes":
                file.get("size", 0),
            "size_MB":
                file.get("size", 0) / 1e6,
            "download_url":
                file.get("downloadUrl"),
            "md5":
                file.get("computed_md5")
                or file.get("supplied_md5")
        })

except Exception as e:

    record_error(
        "EPA_metadata",
        EPA_API,
        e
    )

epa_files_df = save_table(
    EPA_FILES,
    "06_EPA_OFFICIAL_FILE_INVENTORY.csv"
)

display(epa_files_df)

# ======================================================================
# 12. SELECT RELEVANT EPA DATA FILES
# ======================================================================

section("SELECTING EPA ACTIVITY DATA FILES")

EPA_SELECTION = []

for record in EPA_FILES:

    name = str(
        record["filename"]
    ).lower()

    size = record["size_bytes"]

    explicit_activity = bool(
        re.search(
            r"hitcall|hitc|"
            r"activity|bioactivity|"
            r"summary|"
            r"mc5|mc6|"
            r"assay|chemical|"
            r"export",
            name
        )
    )

    database_dump = bool(
        re.search(
            r"\.sql(?:\.gz)?$|"
            r"mysql|database.dump",
            name
        )
    )

    archive_candidate = (
        name.endswith(
            (".zip", ".tar.gz", ".tgz")
        )
        and "invitrodb" in name
    )

    tabular_candidate = name.endswith(
        (
            ".csv",
            ".tsv",
            ".txt",
            ".xlsx",
            ".xls",
            ".parquet",
            ".zip",
            ".tar.gz",
            ".tgz"
        )
    )

    within_size_limit = (
        size <=
        MAX_SINGLE_EPA_DOWNLOAD_GB
        * 1024**3
    )

    selected = bool(
        DOWNLOAD_EPA_DATA
        and (
            explicit_activity
            or archive_candidate
        )
        and tabular_candidate
        and within_size_limit
        and not database_dump
    )

    EPA_SELECTION.append({
        **record,
        "selected_for_download":
            selected,
        "database_dump":
            database_dump,
        "within_size_limit":
            within_size_limit,
        "reason": (
            "RELEVANT_TABULAR_OR_ARCHIVE"
            if selected
            else "DEFERRED_REVIEW"
        )
    })

epa_selection_df = save_table(
    EPA_SELECTION,
    "07_EPA_DOWNLOAD_SELECTION.csv"
)

display(epa_selection_df)

# ======================================================================
# 13. DOWNLOAD SELECTED EPA FILES
# ======================================================================

section("DOWNLOADING SELECTED EPA FILES")

EPA_DOWNLOADS = []

for record in EPA_SELECTION:

    if not record["selected_for_download"]:

        continue

    try:

        destination = (
            EPA_DIR / "DOWNLOADS"
            / Path(
                record["filename"]
            ).name
        )

        log(
            f"Downloading: "
            f"{record['filename']} "
            f"({record['size_MB']:.2f} MB)"
        )

        path = download_file(
            record["download_url"],
            destination,
            record["md5"]
        )

        EPA_DOWNLOADS.append({
            "filename": path.name,
            "path": str(path),
            "status": "RECOVERED",
            "size_bytes":
                path.stat().st_size,
            "sha256": file_hash(path),
            "md5_verified":
                bool(record["md5"])
        })

    except Exception as e:

        record_error(
            "EPA_download",
            record["filename"],
            e
        )

save_table(
    EPA_DOWNLOADS,
    "08_EPA_DOWNLOAD_MANIFEST.csv"
)

# ======================================================================
# 14. EXTRACT RELEVANT EPA ARCHIVE MEMBERS
# ======================================================================

section("INSPECTING EPA ARCHIVE CONTENTS")

EPA_EXTRACTED = (
    EPA_DIR / "EXTRACTED"
)

EPA_EXTRACTED.mkdir(
    parents=True,
    exist_ok=True
)

EPA_ARCHIVE_MEMBERS = []

download_dir = (
    EPA_DIR / "DOWNLOADS"
)

if download_dir.is_dir():

    for archive in download_dir.iterdir():

        if not archive.is_file():

            continue

        if not zipfile.is_zipfile(archive):

            if archive.name.endswith(
                (".tar.gz", ".tgz")
            ):

                record_error(
                    "EPA_archive",
                    archive,
                    "TAR archive requires "
                    "member-specific review."
                )

            continue

        try:

            with zipfile.ZipFile(
                archive
            ) as z:

                for member in z.infolist():

                    name = member.filename

                    if member.is_dir():

                        continue

                    selected = bool(
                        Path(name).suffix.lower()
                        in SUPPORTED_TABLES
                        and re.search(
                            r"hitcall|hitc|"
                            r"activity|"
                            r"mc5|mc6|"
                            r"summary|"
                            r"chemical|assay|"
                            r"sample|"
                            r"spid|chid",
                            name,
                            re.IGNORECASE
                        )
                    )

                    # Avoid extracting very large
                    # individual members blindly.

                    if (
                        member.file_size
                        > 5 * 1024**3
                    ):

                        selected = False

                    destination = (
                        EPA_EXTRACTED
                        / archive.stem
                        / name
                    )

                    if not destination.resolve().is_relative_to(
                        EPA_EXTRACTED.resolve()
                    ):

                        selected = False

                    EPA_ARCHIVE_MEMBERS.append({
                        "archive": str(archive),
                        "member": name,
                        "size_MB":
                            member.file_size / 1e6,
                        "selected": selected
                    })

                    if not selected:

                        continue

                    if destination.is_file():

                        if (
                            destination.stat().st_size
                            == member.file_size
                        ):

                            continue

                    destination.parent.mkdir(
                        parents=True,
                        exist_ok=True
                    )

                    log(
                        f"Extracting EPA member: "
                        f"{name}"
                    )

                    with z.open(member) as src:

                        with open(
                            destination,
                            "wb"
                        ) as dst:

                            shutil.copyfileobj(
                                src,
                                dst
                            )

        except Exception as e:

            record_error(
                "EPA_archive_extraction",
                archive,
                e
            )

save_table(
    EPA_ARCHIVE_MEMBERS,
    "09_EPA_ARCHIVE_MEMBER_INVENTORY.csv"
)

# ======================================================================
# 15. INSPECT EPA TABLE SCHEMAS
# ======================================================================

section("INSPECTING EPA EXPERIMENTAL DATA TABLES")

EPA_TABLES = []

for root in [
    download_dir,
    EPA_EXTRACTED
]:

    if not root.is_dir():

        continue

    for path in root.rglob("*"):

        if (
            not path.is_file()
            or path.suffix.lower()
            not in SUPPORTED_TABLES
        ):

            continue

        try:

            preview = read_table(
                path,
                nrows=20
            )

            EPA_TABLES.append({
                "path": str(path),
                "filename": path.name,
                "columns": list(
                    map(str, preview.columns)
                ),
                "preview":
                    preview.head(5).to_dict(
                        orient="records"
                    )
            })

            log(
                f"{path.name} | "
                f"{len(preview.columns)} columns"
            )

        except Exception as e:

            record_error(
                "EPA_table_schema",
                path,
                e
            )

save_json(
    EPA_TABLES,
    CODE_DIR
    / "10_EPA_TABLE_SCHEMA_AND_PREVIEWS.json"
)

save_table(
    [
        {
            "path": record["path"],
            "filename": record["filename"],
            "columns": ";".join(
                record["columns"]
            )
        }
        for record in EPA_TABLES
    ],
    "11_EPA_TABLE_SCHEMA_INVENTORY.csv"
)

# ======================================================================
# 16. RECOVER EPA CHEMICAL IDENTIFIER CROSSWALKS
# ======================================================================

section("BUILDING EPA CHEMICAL IDENTIFIER CROSSWALKS")

EPA_INTERNAL_TO_DTXSID = defaultdict(set)

INTERNAL_ID_ALIASES = [
    "spid",
    "chid",
    "dsstox_chemical_id",
    "chemical_id",
    "sample_id"
]

for record in EPA_TABLES:

    columns = record["columns"]

    dtxsid_col = find_column(
        columns,
        [
            "DTXSID",
            "dsstox_substance_id"
        ]
    )

    internal_cols = [
        column
        for column in columns
        if normalize(column) in {
            normalize(alias)
            for alias in INTERNAL_ID_ALIASES
        }
    ]

    if (
        dtxsid_col is None
        or not internal_cols
    ):

        continue

    try:

        df = read_table(
            record["path"]
        )

        for _, row in df.iterrows():

            dtxsid = valid_dtxsid(
                row[dtxsid_col]
            )

            if not dtxsid:

                continue

            for column in internal_cols:

                value = clean(
                    row[column]
                )

                if not value:

                    continue

                if re.fullmatch(
                    r"\d+\.0",
                    value
                ):

                    value = value[:-2]

                EPA_INTERNAL_TO_DTXSID[
                    (
                        normalize(column),
                        value
                    )
                ].add(dtxsid)

    except Exception as e:

        record_error(
            "EPA_identifier_crosswalk",
            record["path"],
            e
        )

crosswalk_df = save_table(
    [
        {
            "identifier_type": key[0],
            "identifier_value": key[1],
            "dtxsids": ";".join(
                sorted(values)
            ),
            "unique_dtxsids": len(values),
            "unambiguous":
                len(values) == 1
        }
        for key, values
        in EPA_INTERNAL_TO_DTXSID.items()
    ],
    "12_EPA_INTERNAL_IDENTIFIER_CROSSWALK.csv"
)

log(
    f"EPA internal identifier mappings: "
    f"{len(crosswalk_df):,}"
)

# ======================================================================
# 17. IDENTIFY EPA EXPERIMENTAL ACTIVITY TABLES
# ======================================================================

section("IDENTIFYING EPA ACTIVITY LABEL TABLES")

for record in EPA_TABLES:

    columns = record["columns"]

    dtxsid_col = find_column(
        columns,
        [
            "DTXSID",
            "dsstox_substance_id"
        ]
    )

    assay_col = find_column(
        columns,
        [
            "aeid",
            "assay_endpoint_id"
        ]
    )

    label_cols = [
        column
        for column in columns
        if normalize(column) in {
            normalize(alias)
            for alias in LABEL_ALIASES
        }
    ]

    internal_col = find_column(
        columns,
        INTERNAL_ID_ALIASES
    )

    if (
        assay_col is not None
        and label_cols
        and (
            dtxsid_col is not None
            or internal_col is not None
        )
    ):

        LABEL_TABLES.append({
            "path": record["path"],
            "source_type":
                "EPA_INVITRODB_V4_1",
            "format": "LONG",
            "chemical_column":
                dtxsid_col,
            "internal_chemical_column":
                internal_col,
            "assay_column":
                assay_col,
            "label_columns":
                label_cols
        })

        log(
            f"EPA long-format activity table: "
            f"{record['filename']}"
        )

    elif dtxsid_col is not None:

        wide_assay_cols = []

        for column in columns:

            match = re.fullmatch(
                r"(?:aeid[_ .-]?)?(\d+)",
                str(column),
                re.IGNORECASE
            )

            if match:

                assay_id = int(
                    match.group(1)
                )

                if assay_id in ASSAY_IDS:

                    wide_assay_cols.append(
                        column
                    )

        if (
            len(wide_assay_cols) >= 5
            and re.search(
                r"hitcall|hitc|activity",
                record["filename"],
                re.IGNORECASE
            )
        ):

            LABEL_TABLES.append({
                "path": record["path"],
                "source_type":
                    "EPA_INVITRODB_V4_1",
                "format": "WIDE",
                "chemical_column":
                    dtxsid_col,
                "assay_columns":
                    wide_assay_cols
            })

            log(
                f"EPA wide-format activity table: "
                f"{record['filename']}"
            )

save_json(
    LABEL_TABLES,
    CODE_DIR
    / "13_ALL_ACTIVITY_TABLE_CANDIDATES.json"
)

log(
    f"Total candidate activity tables: "
    f"{len(LABEL_TABLES):,}"
)

# ======================================================================
# 18. RECOVER EXPERIMENTAL ACTIVITY VALUES
# ======================================================================

section("RECOVERING EXPERIMENTAL ACTIVITY VALUES")

ACTIVITY_RECORDS = []

MEMBERSHIP_SET = set(
    membership_df[
        ["aeid", "dtxsid"]
    ].itertuples(
        index=False,
        name=None
    )
)


def binary_label(value):

    value = clean(value).lower()

    if value in {
        "1", "1.0",
        "active", "true"
    }:

        return 1

    if value in {
        "0", "0.0",
        "inactive", "false"
    }:

        return 0

    # No thresholding of intermediate
    # continuous hitcall values.

    return None


def append_activity(
    dtxsid,
    assay_id,
    value,
    label_column,
    source
):

    if not dtxsid:

        return

    try:

        assay_id = int(
            float(assay_id)
        )

    except Exception:

        return

    if assay_id not in ASSAY_IDS:

        return

    if (
        assay_id,
        dtxsid
    ) not in MEMBERSHIP_SET:

        return

    raw = clean(value)

    if not raw:

        return

    label = binary_label(raw)

    explicit_hitcall = bool(
        normalize(label_column)
        in {
            "hitcallc",
            "hitcall",
            "hitc"
        }
    )

    ACTIVITY_RECORDS.append({
        "dtxsid": dtxsid,
        "aeid": assay_id,
        "activity_raw": raw,
        "binary_label_candidate":
            label,
        "label_column":
            str(label_column),
        "explicit_hitcall_column":
            explicit_hitcall,
        "source_type":
            source["source_type"],
        "source_file":
            source["path"],
        "original_assay_member": True,
        "label_threshold_applied": False,
        "original_curation_verified": False,
        "ready_for_training": False
    })


for source in LABEL_TABLES:

    try:

        df = read_table(
            source["path"]
        )

        log(
            f"Recovering activity values: "
            f"{Path(source['path']).name} | "
            f"{len(df):,} rows"
        )

        if source["format"] == "LONG":

            chemical_col = source.get(
                "chemical_column"
            )

            internal_col = source.get(
                "internal_chemical_column"
            )

            assay_col = source[
                "assay_column"
            ]

            df = df[
                pd.to_numeric(
                    df[assay_col],
                    errors="coerce"
                ).isin(ASSAY_IDS)
            ]

            for _, row in df.iterrows():

                dtxsid = (
                    valid_dtxsid(
                        row[chemical_col]
                    )
                    if chemical_col
                    else ""
                )

                if (
                    not dtxsid
                    and internal_col
                ):

                    internal_value = clean(
                        row[internal_col]
                    )

                    if re.fullmatch(
                        r"\d+\.0",
                        internal_value
                    ):

                        internal_value = (
                            internal_value[:-2]
                        )

                    matches = (
                        EPA_INTERNAL_TO_DTXSID.get(
                            (
                                normalize(
                                    internal_col
                                ),
                                internal_value
                            ),
                            set()
                        )
                    )

                    if len(matches) == 1:

                        dtxsid = next(
                            iter(matches)
                        )

                if (
                    dtxsid
                    not in ORIGINAL_CHEMICALS
                ):

                    continue

                for label_col in source[
                    "label_columns"
                ]:

                    append_activity(
                        dtxsid,
                        row[assay_col],
                        row[label_col],
                        label_col,
                        source
                    )

        elif source["format"] == "WIDE":

            chemical_col = source[
                "chemical_column"
            ]

            for _, row in df.iterrows():

                dtxsid = valid_dtxsid(
                    row[chemical_col]
                )

                if (
                    dtxsid
                    not in ORIGINAL_CHEMICALS
                ):

                    continue

                for column in source[
                    "assay_columns"
                ]:

                    assay_id = re.search(
                        r"(\d+)$",
                        str(column)
                    ).group(1)

                    append_activity(
                        dtxsid,
                        assay_id,
                        row[column],
                        "wide_matrix_hitcall",
                        source
                    )

    except Exception as e:

        record_error(
            "activity_recovery",
            source["path"],
            e
        )

ACTIVITY_COLUMNS = [
    "dtxsid",
    "aeid",
    "activity_raw",
    "binary_label_candidate",
    "label_column",
    "explicit_hitcall_column",
    "source_type",
    "source_file",
    "original_assay_member",
    "label_threshold_applied",
    "original_curation_verified",
    "ready_for_training"
]

activity_df = pd.DataFrame(
    ACTIVITY_RECORDS,
    columns=ACTIVITY_COLUMNS
).drop_duplicates()

activity_df.to_csv(
    ACTIVITY_DIR
    / "ALL_EXPERIMENTAL_ACTIVITY_CANDIDATES.csv",
    index=False
)

log(
    f"Recovered activity candidate records: "
    f"{len(activity_df):,}"
)

log(
    f"Records with explicit binary values: "
    f"{activity_df['binary_label_candidate'].notna().sum():,}"
)

if len(activity_df):

    display(
        activity_df.groupby(
            [
                "source_type",
                "label_column",
                "activity_raw"
            ],
            dropna=False
        )
        .size()
        .reset_index(
            name="records"
        )
        .head(40)
    )

# ======================================================================
# 19. IDENTIFY CONFLICTING CLASSIFICATION LABELS
# ======================================================================

section("CHECKING ACTIVITY LABEL CONSISTENCY")

CONSENSUS_LABELS = []
LABEL_CONFLICTS = []

# Do not mix generic y/target columns with
# official experimental hitcall columns.

binary_candidates = activity_df[
    activity_df[
        "binary_label_candidate"
    ].notna()
    & (
        activity_df[
            "explicit_hitcall_column"
        ]
        | activity_df[
            "label_column"
        ].eq(
            "wide_matrix_hitcall"
        )
    )
].copy()

for (
    aeid,
    dtxsid
), subset in binary_candidates.groupby(
    ["aeid", "dtxsid"]
):

    values = sorted(
        subset[
            "binary_label_candidate"
        ].astype(int).unique()
    )

    if len(values) != 1:

        LABEL_CONFLICTS.append({
            "aeid": aeid,
            "dtxsid": dtxsid,
            "candidate_labels":
                ";".join(
                    map(str, values)
                ),
            "source_records":
                len(subset),
            "resolution":
                "REVIEW_REQUIRED"
        })

        continue

    CONSENSUS_LABELS.append({
        "aeid": aeid,
        "dtxsid": dtxsid,
        "binary_label_candidate":
            values[0],
        "source_records":
            len(subset),
        "source_types":
            ";".join(
                sorted(
                    subset[
                        "source_type"
                    ].unique()
                )
            ),
        "label_columns":
            ";".join(
                sorted(
                    subset[
                        "label_column"
                    ].unique()
                )
            ),
        "original_curation_verified":
            False,
        "ready_for_training":
            False
    })

consensus_df = pd.DataFrame(
    CONSENSUS_LABELS,
    columns=[
        "aeid",
        "dtxsid",
        "binary_label_candidate",
        "source_records",
        "source_types",
        "label_columns",
        "original_curation_verified",
        "ready_for_training"
    ]
)

conflict_df = save_table(
    LABEL_CONFLICTS,
    "14_CONFLICTING_ACTIVITY_LABELS.csv"
)

consensus_df.to_csv(
    ACTIVITY_DIR
    / "CONSISTENT_BINARY_LABEL_CANDIDATES.csv",
    index=False
)

log(
    f"Consistent binary chemical-assay pairs: "
    f"{len(consensus_df):,}"
)

log(
    f"Conflicting chemical-assay pairs: "
    f"{len(conflict_df):,}"
)

# ======================================================================
# 20. RECOVER ORIGINAL MASSBANK REFERENCE DATA
# ======================================================================

section("RECOVERING ORIGINAL MASSBANK REFERENCE DATA")

massbank_files = [
    path
    for path in ALL_FILES
    if path.name.lower() in {
        "massbank_published-data_complete.csv",
        "massbank_published-data_smiles.csv",
        "massbank_guid-dtxsid.csv",
        "massbank_unique_guids.csv",
        "massbank_published-data_smiles_clean.csv"
    }
]

REFERENCE_TABLES = []

GUID_TO_DTXSID = defaultdict(set)
GUID_TO_KEY = defaultdict(set)

for path in massbank_files:

    try:

        df = read_table(path)

        REFERENCE_TABLES.append(
            (path, df)
        )

        guid_col = find_column(
            df.columns,
            ["GUID"]
        )

        dtxsid_col = find_column(
            df.columns,
            ["DTXSID"]
        )

        key_col = find_column(
            df.columns,
            ["INCHIKEY"]
        )

        smiles_col = find_column(
            df.columns,
            [
                "standardized_smiles",
                "SMILES"
            ]
        )

        if guid_col is None:

            continue

        for _, row in df.iterrows():

            guid = clean(
                row[guid_col]
            )

            if not guid:

                continue

            if dtxsid_col is not None:

                dtxsid = valid_dtxsid(
                    row[dtxsid_col]
                )

                if dtxsid:

                    GUID_TO_DTXSID[
                        guid
                    ].add(dtxsid)

            key = (
                valid_key(
                    row[key_col]
                )
                if key_col is not None
                else ""
            )

            if (
                not key
                and smiles_col is not None
            ):

                key = structure_key(
                    row[smiles_col]
                )

            if key:

                GUID_TO_KEY[
                    guid
                ].add(key)

        log(
            f"{path.name}: "
            f"{len(df):,} records"
        )

    except Exception as e:

        record_error(
            "MassBank_reference_table",
            path,
            e
        )

# ======================================================================
# 21. IDENTIFY MASSBANK ACCESSIONS
# ======================================================================

section("IDENTIFYING RELEVANT MASSBANK ACCESSIONS")

ACCESSION_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(?:"
    r"MSBNK-[A-Za-z0-9_.-]+"
    r"|[A-Z]{2,4}\d{5,8}"
    r")"
    r"(?![A-Za-z0-9])"
)


def extract_accessions(value):

    return sorted({
        match.rstrip("._-")
        for match in ACCESSION_PATTERN.findall(
            clean(value)
        )
    })


REFERENCE_RECORDS = []

for path, df in REFERENCE_TABLES:

    accession_col = find_column(
        df.columns,
        [
            "ACCESSION",
            "ACCESSION_LIST",
            "MASSBANK_ACCESSION"
        ]
    )

    if accession_col is None:

        continue

    guid_col = find_column(
        df.columns,
        ["GUID"]
    )

    dtxsid_col = find_column(
        df.columns,
        ["DTXSID"]
    )

    key_col = find_column(
        df.columns,
        ["INCHIKEY"]
    )

    smiles_col = find_column(
        df.columns,
        ["SMILES"]
    )

    for _, row in df.iterrows():

        guid = (
            clean(row[guid_col])
            if guid_col is not None
            else ""
        )

        dtxsid = (
            valid_dtxsid(
                row[dtxsid_col]
            )
            if dtxsid_col is not None
            else ""
        )

        key = (
            valid_key(
                row[key_col]
            )
            if key_col is not None
            else ""
        )

        calculated_key = (
            structure_key(
                row[smiles_col]
            )
            if smiles_col is not None
            else ""
        )

        if (
            key
            and calculated_key
            and key != calculated_key
        ):

            continue

        key = key or calculated_key

        if not key and guid:

            guid_keys = GUID_TO_KEY.get(
                guid,
                set()
            )

            if len(guid_keys) == 1:

                key = next(
                    iter(guid_keys)
                )

        if not dtxsid and guid:

            matches = GUID_TO_DTXSID.get(
                guid,
                set()
            )

            if len(matches) == 1:

                dtxsid = next(
                    iter(matches)
                )

        if not dtxsid and key:

            matches = KEY_TO_DTXSID.get(
                key,
                set()
            )

            if len(matches) == 1:

                dtxsid = next(
                    iter(matches)
                )

        if dtxsid not in ORIGINAL_CHEMICALS:

            continue

        known_keys = DTXSID_TO_KEY.get(
            dtxsid,
            set()
        )

        if len(known_keys) > 1:

            continue

        if (
            key
            and known_keys
            and key not in known_keys
        ):

            continue

        if not key and len(known_keys) == 1:

            key = next(
                iter(known_keys)
            )

        for accession in extract_accessions(
            row[accession_col]
        ):

            REFERENCE_RECORDS.append({
                "accession": accession,
                "guid": guid,
                "dtxsid": dtxsid,
                "inchikey": key,
                "source_file": str(path)
            })

reference_df = pd.DataFrame(
    REFERENCE_RECORDS,
    columns=[
        "accession",
        "guid",
        "dtxsid",
        "inchikey",
        "source_file"
    ]
).drop_duplicates()

reference_df.to_csv(
    SPECTRAL_DIR
    / "ORIGINAL_MASSBANK_REFERENCE_CROSSWALK.csv",
    index=False
)

ACCESSION_REFERENCE = defaultdict(set)

for row in reference_df.itertuples():

    ACCESSION_REFERENCE[
        row.accession
    ].add(row.dtxsid)

eligible_accessions = sorted([
    accession
    for accession, chemicals
    in ACCESSION_REFERENCE.items()
    if len(chemicals) == 1
])

log(
    f"Relevant original reference records: "
    f"{len(reference_df):,}"
)

log(
    f"Unique chemicals with reference accessions: "
    f"{reference_df['dtxsid'].nunique():,}"
)

log(
    f"Unambiguous reference accessions: "
    f"{len(eligible_accessions):,}"
)

# ======================================================================
# 22. BUILD COMPLETE MASSBANK FILE INDEX
# ======================================================================

section("BUILDING MASSBANK REPOSITORY INDEX")

GITHUB_REPO = "MassBank/MassBank-data"

GITHUB_API = (
    "https://api.github.com/repos/"
    + GITHUB_REPO
)

INDEX_FILE = (
    MASSBANK_CACHE
    / "MASSBANK_GITHUB_FILE_INDEX.csv"
)

INDEX_METADATA_FILE = (
    MASSBANK_CACHE
    / "MASSBANK_GITHUB_INDEX_METADATA.json"
)

GITHUB_INDEX = defaultdict(list)

INDEX_COMPLETE = False

INDEX_RECORDS = []

GITHUB_SESSION = requests.Session()

GITHUB_SESSION.headers.update({
    "User-Agent":
        "Academic-spectral-toxicity-recovery"
})


def github_json(url, params=None):

    response = GITHUB_SESSION.get(
        url,
        params=params,
        timeout=90
    )

    response.raise_for_status()

    return response.json()


def register_tree(
    tree_items,
    commit,
    prefix=""
):

    for item in tree_items:

        if item.get("type") != "blob":

            continue

        path = (
            prefix + item["path"]
        )

        if not path.lower().endswith(
            ".txt"
        ):

            continue

        stem = Path(path).stem

        INDEX_RECORDS.append({
            "accession": stem,
            "legacy_accession": (
                stem.rsplit("-", 1)[-1]
                if stem.startswith("MSBNK-")
                else stem
            ),
            "path": path,
            "url": (
                "https://raw.githubusercontent.com/"
                + GITHUB_REPO
                + "/"
                + commit
                + "/"
                + path
            )
        })


if (
    INDEX_FILE.is_file()
    and INDEX_METADATA_FILE.is_file()
):

    index_df = pd.read_csv(
        INDEX_FILE,
        dtype=str
    )

    metadata = json.loads(
        INDEX_METADATA_FILE.read_text()
    )

    INDEX_COMPLETE = bool(
        metadata.get(
            "index_complete",
            False
        )
    )

    if not INDEX_COMPLETE:

        log(
            "Existing index is incomplete. "
            "Attempting reconstruction."
        )

else:

    index_df = pd.DataFrame()

if not INDEX_COMPLETE:

    try:

        repo = github_json(
            GITHUB_API
        )

        branch = repo[
            "default_branch"
        ]

        commit = github_json(
            GITHUB_API
            + "/commits/"
            + branch
        )["sha"]

        tree = github_json(
            GITHUB_API
            + "/git/trees/"
            + commit,
            params={"recursive": "1"}
        )

        if not tree.get(
            "truncated",
            False
        ):

            register_tree(
                tree["tree"],
                commit
            )

            INDEX_COMPLETE = True

        else:

            log(
                "Recursive tree truncated. "
                "Retrieving repository subtrees."
            )

            root_tree = github_json(
                GITHUB_API
                + "/git/trees/"
                + commit
            )

            queue = [
                (
                    item["path"] + "/",
                    item["sha"]
                )
                for item in root_tree["tree"]
                if item["type"] == "tree"
            ]

            register_tree(
                root_tree["tree"],
                commit
            )

            subtree_errors = 0

            while queue:

                prefix, sha = queue.pop(0)

                try:

                    subtree = github_json(
                        GITHUB_API
                        + "/git/trees/"
                        + sha,
                        params={
                            "recursive": "1"
                        }
                    )

                    if subtree.get(
                        "truncated",
                        False
                    ):

                        direct_tree = github_json(
                            GITHUB_API
                            + "/git/trees/"
                            + sha
                        )

                        register_tree(
                            direct_tree["tree"],
                            commit,
                            prefix
                        )

                        for item in direct_tree[
                            "tree"
                        ]:

                            if (
                                item["type"]
                                == "tree"
                            ):

                                queue.append((
                                    prefix
                                    + item["path"]
                                    + "/",
                                    item["sha"]
                                ))

                    else:

                        register_tree(
                            subtree["tree"],
                            commit,
                            prefix
                        )

                except Exception as e:

                    subtree_errors += 1

                    record_error(
                        "MassBank_subtree",
                        prefix,
                        e
                    )

                    # Stop if API quota or access
                    # problems prevent continuation.

                    if (
                        "403" in str(e)
                        or "429" in str(e)
                    ):

                        break

            INDEX_COMPLETE = bool(
                subtree_errors == 0
                and not queue
            )

        new_index = pd.DataFrame(
            INDEX_RECORDS
        )

        if len(new_index):

            if INDEX_COMPLETE:

                index_df = new_index

            else:

                index_df = pd.concat(
                    [index_df, new_index],
                    ignore_index=True
                )

            index_df = (
                index_df.drop_duplicates()
            )

            index_df.to_csv(
                INDEX_FILE,
                index=False
            )

        save_json(
            {
                "repository":
                    GITHUB_REPO,
                "commit": commit,
                "index_complete":
                    INDEX_COMPLETE,
                "indexed_files":
                    len(index_df)
            },
            INDEX_METADATA_FILE
        )

    except Exception as e:

        record_error(
            "MassBank_repository_index",
            GITHUB_API,
            e
        )

if len(index_df):

    for row in index_df.itertuples():

        GITHUB_INDEX[
            row.accession
        ].append(row.url)

        GITHUB_INDEX[
            row.legacy_accession
        ].append(row.url)

log(
    f"Indexed MassBank files: "
    f"{len(index_df):,}"
)

log(
    f"Complete repository index: "
    f"{INDEX_COMPLETE}"
)

# ======================================================================
# 23. RECOVER PREVIOUSLY DOWNLOADED MASSBANK RECORDS
# ======================================================================

section("REUSING CODE 2 MASSBANK CACHE")

CACHE_RECORDS = defaultdict(list)

for cache in [
    CODE02_CACHE,
    MASSBANK_CACHE
]:

    if not cache.is_dir():

        continue

    for path in cache.glob("*.txt"):

        try:

            text = read_text(path)

            match = re.search(
                r"^ACCESSION:\s*(\S+)",
                text,
                re.MULTILINE
            )

            if match is None:

                continue

            accession = match.group(1)

            CACHE_RECORDS[
                accession
            ].append(path)

            if accession.startswith(
                "MSBNK-"
            ):

                CACHE_RECORDS[
                    accession.rsplit(
                        "-", 1
                    )[-1]
                ].append(path)

        except Exception:

            continue

log(
    f"Cached accession identifiers: "
    f"{len(CACHE_RECORDS):,}"
)

# ======================================================================
# 24. MASSBANK DOWNLOAD HELPERS
# ======================================================================

THREAD_LOCAL = threading.local()


def session():

    if not hasattr(
        THREAD_LOCAL,
        "session"
    ):

        THREAD_LOCAL.session = (
            requests.Session()
        )

        THREAD_LOCAL.session.headers.update({
            "User-Agent":
                "Academic-MS2-toxicity-study"
        })

    return THREAD_LOCAL.session


def accession_matches(
    requested,
    returned
):

    if requested == returned:

        return True

    if returned.startswith("MSBNK-"):

        return (
            returned.rsplit("-", 1)[-1]
            == requested
        )

    return False


def validate_record(
    text,
    requested
):

    match = re.search(
        r"^ACCESSION:\s*(\S+)",
        text,
        re.MULTILINE
    )

    if match is None:

        return False, ""

    accession = match.group(1)

    valid = bool(
        accession_matches(
            requested,
            accession
        )
        and "PK$PEAK:" in text
        and "PK$NUM_PEAK:" in text
    )

    return valid, accession


def retrieve_massbank(accession):

    # Reuse cached records only when the
    # accession resolves unambiguously.

    cached_paths = list(dict.fromkeys(
        CACHE_RECORDS.get(
            accession,
            []
        )
    ))

    valid_cached = {}

    for path in cached_paths:

        text = read_text(path)

        valid, returned = validate_record(
            text,
            accession
        )

        if valid:

            valid_cached[
                returned
            ] = path

    if len(valid_cached) == 1:

        returned, path = next(
            iter(valid_cached.items())
        )

        return {
            "requested_accession":
                accession,
            "returned_accession":
                returned,
            "status": "CACHED",
            "path": str(path),
            "url": ""
        }

    if len(valid_cached) > 1:

        return {
            "requested_accession":
                accession,
            "returned_accession": "",
            "status":
                "AMBIGUOUS_CACHE_ACCESSION",
            "path": "",
            "url": ""
        }

    urls = list(dict.fromkeys(
        GITHUB_INDEX.get(
            accession,
            []
        )
    ))

    # A legacy accession can occasionally
    # resolve to more than one record.
    # Do not choose one arbitrarily.

    if len(urls) > 1:

        return {
            "requested_accession":
                accession,
            "returned_accession": "",
            "status":
                "AMBIGUOUS_REPOSITORY_ACCESSION",
            "path": "",
            "url": ""
        }

    if not urls:

        urls = [
            (
                "https://massbank.eu/MassBank/"
                "RecordDisplay?id="
                + accession
                + "&format=txt"
            )
        ]

    errors = []

    for url in urls:

        try:

            response = session().get(
                url,
                timeout=REQUEST_TIMEOUT
            )

            if response.status_code != 200:

                errors.append(
                    f"HTTP {response.status_code}"
                )

                continue

            text = response.text

            valid, returned = (
                validate_record(
                    text,
                    accession
                )
            )

            if not valid:

                errors.append(
                    "Invalid MassBank record"
                )

                continue

            safe_name = re.sub(
                r"[^A-Za-z0-9_.-]",
                "_",
                returned
            )

            destination = (
                MASSBANK_CACHE
                / f"{safe_name}.txt"
            )

            temporary = (
                MASSBANK_CACHE
                / (
                    safe_name
                    + "_"
                    + str(
                        threading.get_ident()
                    )
                    + ".partial"
                )
            )

            temporary.write_text(
                text,
                encoding="utf-8"
            )

            temporary.replace(
                destination
            )

            return {
                "requested_accession":
                    accession,
                "returned_accession":
                    returned,
                "status": "DOWNLOADED",
                "path": str(destination),
                "url": url
            }

        except Exception as e:

            errors.append(str(e))

    return {
        "requested_accession":
            accession,
        "returned_accession": "",
        "status": "NOT_RECOVERED",
        "path": "",
        "url": "",
        "error": "; ".join(errors)
    }


# ======================================================================
# 25. DOWNLOAD RELEVANT EXPERIMENTAL SPECTRA
# ======================================================================

section("RECOVERING EXPERIMENTAL MASSBANK SPECTRA")

DOWNLOAD_RESULTS = []

DOWNLOAD_CHECKPOINT = (
    SPECTRAL_DIR
    / "MASSBANK_DOWNLOAD_CHECKPOINT.jsonl"
)

# All original reference accessions associated
# with selected chemicals are investigated,
# even if EPA label recovery is incomplete.

if DOWNLOAD_MASSBANK_SPECTRA:

    with ThreadPoolExecutor(
        max_workers=MAX_DOWNLOAD_WORKERS
    ) as executor:

        futures = {
            executor.submit(
                retrieve_massbank,
                accession
            ): accession
            for accession
            in eligible_accessions
        }

        for index, future in enumerate(
            as_completed(futures),
            start=1
        ):

            try:

                result = future.result()

                DOWNLOAD_RESULTS.append(
                    result
                )

                with open(
                    DOWNLOAD_CHECKPOINT,
                    "a",
                    encoding="utf-8"
                ) as f:

                    f.write(
                        json.dumps(result)
                        + "\n"
                    )

            except Exception as e:

                record_error(
                    "MassBank_download",
                    futures[future],
                    e
                )

            if (
                index % 100 == 0
                or index == len(futures)
            ):

                recovered = sum(
                    record["status"] in {
                        "CACHED",
                        "DOWNLOADED"
                    }
                    for record
                    in DOWNLOAD_RESULTS
                )

                log(
                    f"Spectral recovery: "
                    f"{index:,}/{len(futures):,} | "
                    f"Recovered: {recovered:,}"
                )

download_df = save_table(
    DOWNLOAD_RESULTS,
    "15_MASSBANK_DOWNLOAD_RESULTS.csv"
)

if len(download_df):

    display(
        download_df["status"]
        .value_counts()
        .reset_index(
            name="records"
        )
    )

# ======================================================================
# 26. PARSE ACTUAL MASSBANK MS/MS PEAK LISTS
# ======================================================================

section("PARSING ACTUAL EXPERIMENTAL MS/MS PEAKS")

SPECTRAL_RECORDS = []
PEAK_ARRAYS = {}

PEAK_PATTERN = re.compile(
    r"^\s*"
    r"([+-]?\d+(?:\.\d+)?"
    r"(?:[eE][+-]?\d+)?)"
    r"\s+"
    r"([+-]?\d+(?:\.\d+)?"
    r"(?:[eE][+-]?\d+)?)"
)


def parse_massbank(path):

    text = read_text(path)

    metadata = {}
    peaks = []

    reading_peaks = False

    for line in text.splitlines():

        line = line.strip()

        if line == "//":

            break

        if line.startswith(
            "PK$PEAK:"
        ):

            reading_peaks = True

            continue

        if reading_peaks:

            match = PEAK_PATTERN.match(
                line
            )

            if match:

                mz = float(
                    match.group(1)
                )

                intensity = float(
                    match.group(2)
                )

                if (
                    np.isfinite(mz)
                    and np.isfinite(intensity)
                    and mz > 0
                    and intensity > 0
                ):

                    peaks.append(
                        (mz, intensity)
                    )

            continue

        if ":" not in line:

            continue

        key, value = line.split(
            ":",
            1
        )

        value = value.strip()

        if key == "CH$LINK":

            parts = value.split(
                maxsplit=1
            )

            if len(parts) == 2:

                metadata[
                    parts[0].upper()
                ] = parts[1]

        elif key in {
            "AC$MASS_SPECTROMETRY",
            "MS$FOCUSED_ION"
        }:

            parts = value.split(
                maxsplit=1
            )

            if len(parts) == 2:

                metadata[
                    parts[0].upper()
                ] = parts[1]

        else:

            metadata.setdefault(
                key,
                value
            )

    accession = metadata.get(
        "ACCESSION",
        ""
    )

    ms_type = metadata.get(
        "MS_TYPE",
        ""
    ).upper()

    ms2_verified = ms_type in {
        "MS2",
        "MS/MS",
        "MSMS"
    }

    key = valid_key(
        metadata.get(
            "INCHIKEY",
            ""
        )
    )

    calculated_key = structure_key(
        metadata.get(
            "CH$SMILES",
            ""
        ),
        metadata.get(
            "CH$IUPAC",
            ""
        )
    )

    identifier_conflict = bool(
        key
        and calculated_key
        and key != calculated_key
    )

    key = (
        ""
        if identifier_conflict
        else key or calculated_key
    )

    precursor = metadata.get(
        "PRECURSOR_M/Z",
        ""
    )

    try:

        precursor_mz = float(
            precursor.split()[0]
        )

    except Exception:

        precursor_mz = np.nan

    peaks = np.asarray(
        sorted(peaks),
        dtype=np.float64
    ).reshape(-1, 2)

    peak_hash = hashlib.sha256(
        peaks.tobytes()
    ).hexdigest()

    spectrum_id = hashlib.sha256(
        (
            accession
            + "|"
            + peak_hash
        ).encode()
    ).hexdigest()[:24]

    record = {
        "spectrum_id": spectrum_id,
        "massbank_accession": accession,
        "source_file": str(path),
        "inchikey": key,
        "reported_dtxsid": valid_dtxsid(
            metadata.get(
                "DTXSID",
                ""
            )
        ),
        "identifier_conflict":
            identifier_conflict,
        "smiles": metadata.get(
            "CH$SMILES",
            ""
        ),
        "chemical_name": metadata.get(
            "CH$NAME",
            ""
        ),
        "precursor_mz": precursor_mz,
        "adduct": metadata.get(
            "PRECURSOR_TYPE",
            ""
        ),
        "ion_mode": metadata.get(
            "ION_MODE",
            "UNKNOWN"
        ).upper(),
        "collision_energy": metadata.get(
            "COLLISION_ENERGY",
            ""
        ),
        "instrument": metadata.get(
            "AC$INSTRUMENT",
            ""
        ),
        "instrument_type": metadata.get(
            "AC$INSTRUMENT_TYPE",
            ""
        ),
        "ms_type": ms_type,
        "ms2_verified": ms2_verified,
        "valid_fragments": len(peaks),
        "peak_sha256": peak_hash,
        "metadata_json": json.dumps(
            metadata
        )
    }

    return record, peaks


SEEN_SPECTRA = set()

if len(download_df):

    recovered_downloads = download_df[
        download_df["status"].isin(
            ["CACHED", "DOWNLOADED"]
        )
    ]

else:

    recovered_downloads = pd.DataFrame()

for row in recovered_downloads.itertuples():

    try:

        record, peaks = parse_massbank(
            row.path
        )

        requested = (
            row.requested_accession
        )

        expected_chemicals = (
            ACCESSION_REFERENCE.get(
                requested,
                set()
            )
        )

        if len(expected_chemicals) != 1:

            continue

        dtxsid = next(
            iter(expected_chemicals)
        )

        known_keys = DTXSID_TO_KEY.get(
            dtxsid,
            set()
        )

        reference_keys = set(
            reference_df.loc[
                reference_df[
                    "accession"
                ].eq(requested)
                & reference_df[
                    "inchikey"
                ].ne(""),
                "inchikey"
            ]
        )

        all_expected_keys = (
            known_keys
            | reference_keys
        )

        strict_identity = bool(
            not record[
                "identifier_conflict"
            ]
            and record["inchikey"]
            and len(all_expected_keys) == 1
            and record["inchikey"]
            in all_expected_keys
        )

        if (
            record["reported_dtxsid"]
            and record["reported_dtxsid"]
            != dtxsid
        ):

            strict_identity = False

        record["dtxsid"] = dtxsid

        record[
            "strict_structure_match"
        ] = strict_identity

        record[
            "reference_accession"
        ] = requested

        record[
            "spectral_quality_pass"
        ] = bool(
            record["ms2_verified"]
            and record[
                "valid_fragments"
            ] >= MIN_VALID_FRAGMENTS
            and strict_identity
            and np.isfinite(
                record["precursor_mz"]
            )
            and record[
                "precursor_mz"
            ] > 0
        )

        spectrum_id = record[
            "spectrum_id"
        ]

        if spectrum_id in SEEN_SPECTRA:

            continue

        SEEN_SPECTRA.add(
            spectrum_id
        )

        SPECTRAL_RECORDS.append(
            record
        )

        PEAK_ARRAYS[
            spectrum_id
        ] = peaks

    except Exception as e:

        record_error(
            "MassBank_spectral_parsing",
            row.path,
            e
        )

SPECTRAL_COLUMNS = [
    "spectrum_id",
    "massbank_accession",
    "source_file",
    "inchikey",
    "dtxsid",
    "reported_dtxsid",
    "identifier_conflict",
    "smiles",
    "chemical_name",
    "precursor_mz",
    "adduct",
    "ion_mode",
    "collision_energy",
    "instrument",
    "instrument_type",
    "ms_type",
    "ms2_verified",
    "valid_fragments",
    "peak_sha256",
    "metadata_json",
    "strict_structure_match",
    "reference_accession",
    "spectral_quality_pass"
]

spectra_df = pd.DataFrame(
    SPECTRAL_RECORDS,
    columns=SPECTRAL_COLUMNS
)

spectra_df[
    "duplicate_peak_record"
] = spectra_df.duplicated(
    subset=[
        "inchikey",
        "peak_sha256",
        "precursor_mz",
        "adduct",
        "ion_mode"
    ],
    keep="first"
)

eligible_spectra_df = spectra_df[
    spectra_df[
        "spectral_quality_pass"
    ]
    & ~spectra_df[
        "duplicate_peak_record"
    ]
].copy()

spectra_df.to_csv(
    SPECTRAL_DIR
    / "ALL_RECOVERED_SPECTRAL_METADATA.csv",
    index=False
)

eligible_spectra_df.to_csv(
    SPECTRAL_DIR
    / "ELIGIBLE_EXPERIMENTAL_MS2_METADATA.csv",
    index=False
)

log(
    f"Actual spectral records recovered: "
    f"{len(spectra_df):,}"
)

log(
    f"Verified MS/MS spectra: "
    f"{spectra_df['ms2_verified'].sum():,}"
)

log(
    f"Strict structure-matched spectra: "
    f"{spectra_df['strict_structure_match'].sum():,}"
)

log(
    f"Eligible experimental MS/MS spectra: "
    f"{len(eligible_spectra_df):,}"
)

log(
    f"Unique chemicals with eligible spectra: "
    f"{eligible_spectra_df['dtxsid'].nunique():,}"
)

# ======================================================================
# 27. SAVE ACTUAL EXPERIMENTAL SPECTRA
# ======================================================================

section("SAVING ACTUAL EXPERIMENTAL MS/MS SPECTRA")

spectrum_ids = []
offsets = [0]

mz_values = []
intensity_values = []

mgf_path = (
    SPECTRAL_DIR
    / "ELIGIBLE_EXPERIMENTAL_MS2_SPECTRA.mgf"
)

with open(
    mgf_path,
    "w",
    encoding="utf-8"
) as f:

    for row in eligible_spectra_df.itertuples():

        peaks = PEAK_ARRAYS[
            row.spectrum_id
        ]

        spectrum_ids.append(
            row.spectrum_id
        )

        mz_values.extend(
            peaks[:, 0]
        )

        intensity_values.extend(
            peaks[:, 1]
        )

        offsets.append(
            len(mz_values)
        )

        f.write("BEGIN IONS\n")

        f.write(
            f"TITLE={row.spectrum_id}\n"
        )

        f.write(
            f"FEATURE_ID={row.spectrum_id}\n"
        )

        f.write("MSLEVEL=2\n")

        f.write(
            f"PEPMASS={row.precursor_mz}\n"
        )

        f.write(
            f"DTXSID={row.dtxsid}\n"
        )

        f.write(
            f"INCHIKEY={row.inchikey}\n"
        )

        f.write(
            f"MASSBANK_ACCESSION="
            f"{row.massbank_accession}\n"
        )

        if row.adduct:

            f.write(
                f"ADDUCT={row.adduct}\n"
            )

        f.write(
            f"IONMODE={row.ion_mode}\n"
        )

        for mz, intensity in peaks:

            f.write(
                f"{mz:.10g} "
                f"{intensity:.10g}\n"
            )

        f.write("END IONS\n\n")

npz_path = (
    SPECTRAL_DIR
    / "ELIGIBLE_EXPERIMENTAL_MS2_PEAKS.npz"
)

np.savez_compressed(
    npz_path,
    spectrum_ids=np.asarray(
        spectrum_ids,
        dtype="U24"
    ),
    offsets=np.asarray(
        offsets,
        dtype=np.int64
    ),
    mz=np.asarray(
        mz_values,
        dtype=np.float64
    ),
    intensity=np.asarray(
        intensity_values,
        dtype=np.float64
    )
)

with np.load(
    npz_path,
    allow_pickle=False
) as data:

    assert len(data["offsets"]) == (
        len(data["spectrum_ids"]) + 1
    )

    assert data["offsets"][-1] == (
        len(data["mz"])
    )

    assert len(data["mz"]) == (
        len(data["intensity"])
    )

log(
    f"Saved experimental spectra: "
    f"{len(spectrum_ids):,}"
)

log(
    f"Saved fragment peaks: "
    f"{len(mz_values):,}"
)

# ======================================================================
# 28. LINK EXPERIMENTAL SPECTRA TO ACTIVITY LABELS
# ======================================================================

section("LINKING EXPERIMENTAL SPECTRA TO BIOACTIVITY")

spectral_chemical_df = (
    eligible_spectra_df[[
        "spectrum_id",
        "dtxsid",
        "inchikey",
        "massbank_accession",
        "precursor_mz",
        "ion_mode",
        "adduct",
        "valid_fragments"
    ]].copy()
)

# Chemical connectivity grouping is used
# for conservative independent sample counts.

spectral_chemical_df[
    "chemical_group_id"
] = spectral_chemical_df[
    "inchikey"
].str.split("-").str[0]

paired_df = spectral_chemical_df.merge(
    consensus_df,
    on="dtxsid",
    how="inner",
    validate="many_to_many"
)

paired_df[
    "ready_for_training"
] = False

paired_df.to_csv(
    PAIRED_DIR
    / "PAIRED_MS2_BIOACTIVITY_CANDIDATES.csv",
    index=False
)

# Recover potential assay membership even
# when experimental labels are unavailable.

potential_df = (
    spectral_chemical_df.merge(
        membership_df,
        on="dtxsid",
        how="inner"
    )
)

potential_df.to_csv(
    PAIRED_DIR
    / "POTENTIAL_SPECTRAL_ASSAY_MEMBERSHIP.csv",
    index=False
)

log(
    f"Potential spectral-assay associations: "
    f"{len(potential_df):,}"
)

log(
    f"Spectral-assay pairs with binary candidates: "
    f"{len(paired_df):,}"
)

log(
    f"Unique paired spectra: "
    f"{paired_df['spectrum_id'].nunique():,}"
)

log(
    f"Unique paired chemicals: "
    f"{paired_df['dtxsid'].nunique():,}"
)

# ======================================================================
# 29. CHECK CHEMICAL GROUP LABEL CONFLICTS
# ======================================================================

section("CHECKING CHEMICAL GROUP ACTIVITY CONFLICTS")

GROUP_CONFLICTS = []

if len(paired_df):

    group_labels = (
        paired_df.groupby(
            [
                "aeid",
                "chemical_group_id"
            ]
        )[
            "binary_label_candidate"
        ].nunique()
    )

    conflicting_groups = (
        group_labels[
            group_labels > 1
        ].reset_index()
    )

    for row in conflicting_groups.itertuples():

        GROUP_CONFLICTS.append({
            "aeid": row.aeid,
            "chemical_group_id":
                row.chemical_group_id,
            "resolution":
                "REVIEW_REQUIRED"
        })

group_conflict_df = save_table(
    GROUP_CONFLICTS,
    "16_CHEMICAL_GROUP_ACTIVITY_CONFLICTS.csv"
)

conflicting_group_keys = {
    (
        record["aeid"],
        record["chemical_group_id"]
    )
    for record in GROUP_CONFLICTS
}

paired_df[
    "chemical_group_label_conflict"
] = [
    (aeid, group)
    in conflicting_group_keys
    for aeid, group in zip(
        paired_df["aeid"],
        paired_df["chemical_group_id"]
    )
]

paired_df.to_csv(
    PAIRED_DIR
    / "PAIRED_MS2_BIOACTIVITY_CANDIDATES.csv",
    index=False
)

# ======================================================================
# 30. QUANTIFY DATA AVAILABILITY FOR ALL 490 ASSAYS
# ======================================================================

section("ASSAY-SPECIFIC CLASSIFICATION DATA AVAILABILITY")

ASSAY_SUMMARY = []

for aeid in sorted(ASSAY_IDS):

    original = membership_df[
        membership_df[
            "aeid"
        ].eq(aeid)
    ]

    potential = potential_df[
        potential_df[
            "aeid"
        ].eq(aeid)
    ]

    labels = consensus_df[
        consensus_df[
            "aeid"
        ].eq(aeid)
    ]

    paired = paired_df[
        paired_df[
            "aeid"
        ].eq(aeid)
        & ~paired_df[
            "chemical_group_label_conflict"
        ]
    ]

    active = paired[
        paired[
            "binary_label_candidate"
        ].eq(1)
    ]

    inactive = paired[
        paired[
            "binary_label_candidate"
        ].eq(0)
    ]

    n_chemicals = paired[
        "chemical_group_id"
    ].nunique()

    n_active = active[
        "chemical_group_id"
    ].nunique()

    n_inactive = inactive[
        "chemical_group_id"
    ].nunique()

    n_spectra = paired[
        "spectrum_id"
    ].nunique()

    if n_chemicals:

        active_fraction = (
            n_active / n_chemicals
        )

    else:

        active_fraction = np.nan

    # Descriptive screening criteria only.
    # These do not establish model readiness.

    minimum_screen = bool(
        n_chemicals >= 100
        and n_active >= 20
        and n_inactive >= 20
    )

    preferred_screen = bool(
        n_chemicals >= 300
        and n_active >= 50
        and n_inactive >= 50
    )

    ASSAY_SUMMARY.append({
        "aeid": aeid,

        "original_selected_chemicals":
            original[
                "dtxsid"
            ].nunique(),

        "chemicals_with_binary_candidates":
            labels[
                "dtxsid"
            ].nunique(),

        "potential_spectral_chemicals":
            potential[
                "chemical_group_id"
            ].nunique(),

        "potential_spectra":
            potential[
                "spectrum_id"
            ].nunique(),

        "paired_unique_chemical_groups":
            n_chemicals,

        "paired_unique_spectra":
            n_spectra,

        "active_chemical_groups":
            n_active,

        "inactive_chemical_groups":
            n_inactive,

        "active_fraction":
            active_fraction,

        "minimum_sample_size_screen":
            minimum_screen,

        "preferred_sample_size_screen":
            preferred_screen,

        "original_label_curation_verified":
            False,

        "ready_for_training":
            False
    })

assay_summary_df = pd.DataFrame(
    ASSAY_SUMMARY
).sort_values(
    [
        "paired_unique_chemical_groups",
        "potential_spectral_chemicals"
    ],
    ascending=False
)

# Add assay names where an unambiguous
# name mapping is available.

if len(assay_metadata_df):

    name_col = find_column(
        assay_metadata_df.columns,
        [
            "assay_endpoint_name",
            "aenm",
            "assay_name"
        ]
    )

    if name_col is not None:

        name_records = (
            assay_metadata_df[
                ["aeid", name_col]
            ].dropna()
            .drop_duplicates()
        )

        name_counts = (
            name_records.groupby(
                "aeid"
            )[name_col].nunique()
        )

        valid_name_ids = set(
            name_counts[
                name_counts == 1
            ].index
        )

        name_records = name_records[
            name_records[
                "aeid"
            ].isin(valid_name_ids)
        ]

        assay_summary_df = (
            assay_summary_df.merge(
                name_records.rename(
                    columns={
                        name_col:
                            "assay_name"
                    }
                ),
                on="aeid",
                how="left"
            )
        )

save_table(
    assay_summary_df,
    "17_ALL_ASSAY_DATA_AVAILABILITY.csv"
)

display(
    assay_summary_df.head(30)
)

# ======================================================================
# 31. SUMMARIZE POTENTIAL MODELING ENDPOINTS
# ======================================================================

section("PRELIMINARY CLASSIFICATION MODELING FEASIBILITY")

threshold_records = []

for minimum in [
    25,
    50,
    100,
    200,
    300,
    500,
    1000
]:

    threshold_records.append({
        "minimum_unique_chemicals":
            minimum,

        "assays_with_potential_spectra":
            int(
                assay_summary_df[
                    "potential_spectral_chemicals"
                ].ge(minimum).sum()
            ),

        "assays_with_binary_candidates":
            int(
                assay_summary_df[
                    "paired_unique_chemical_groups"
                ].ge(minimum).sum()
            ),

        "assays_with_at_least_20_per_class":
            int((
                assay_summary_df[
                    "paired_unique_chemical_groups"
                ].ge(minimum)
                & assay_summary_df[
                    "active_chemical_groups"
                ].ge(20)
                & assay_summary_df[
                    "inactive_chemical_groups"
                ].ge(20)
            ).sum())
    })

threshold_df = save_table(
    threshold_records,
    "18_ASSAY_SAMPLE_SIZE_THRESHOLDS.csv"
)

display(threshold_df)

# ======================================================================
# 32. SAVE ERRORS AND RECOVERY GAPS
# ======================================================================

error_df = pd.DataFrame(
    ERRORS,
    columns=[
        "stage",
        "source",
        "error"
    ]
)

save_table(
    error_df,
    "19_CODE_03_ERRORS_AND_WARNINGS.csv"
)

RECOVERY_GAPS = []

if len(consensus_df) == 0:

    RECOVERY_GAPS.append({
        "component":
            "Experimental binary activity labels",
        "status":
            "NOT_RECOVERED",
        "next_action":
            "Inspect EPA database export or SQL "
            "tables and reproduce original "
            "pytcpl curation."
    })

if not INDEX_COMPLETE:

    RECOVERY_GAPS.append({
        "component":
            "MassBank repository index",
        "status":
            "INCOMPLETE",
        "next_action":
            "Complete repository indexing or "
            "use official bulk spectral release."
    })

RECOVERY_GAPS.append({
    "component":
        "Original activity label curation",
    "status":
        "REQUIRES_VERIFICATION",
    "next_action":
        "Inspect hitcall_c definition and "
        "original pytcpl preprocessing."
})

RECOVERY_GAPS.append({
    "component":
        "Original validation membership",
    "status":
        "REQUIRES_VERIFICATION",
    "next_action":
        "Compare recovered chemical and "
        "spectral identifiers against the "
        "authors' validation tables."
})

save_table(
    RECOVERY_GAPS,
    "20_REMAINING_RECOVERY_GAPS.csv"
)

# ======================================================================
# 33. FINAL CODE 3 SUMMARY
# ======================================================================

section("CODE 3 FINAL SUMMARY")

summary = {
    "run_id": RUN_ID,

    "original_assays_recovered":
        len(ASSAY_IDS),

    "expected_original_assays":
        EXPECTED_ASSAYS,

    "original_unique_selected_chemicals":
        len(ORIGINAL_CHEMICALS),

    "original_chemical_assay_associations":
        len(membership_df),

    "chemicals_with_full_inchikeys":
        len(DTXSID_TO_KEY),

    "original_label_processing_evidence_lines":
        len(source_evidence_df),

    "EPA_database_DOI":
        EPA_DOI,

    "EPA_official_files_identified":
        len(EPA_FILES),

    "EPA_files_recovered":
        len(EPA_DOWNLOADS),

    "EPA_tables_inspected":
        len(EPA_TABLES),

    "EPA_internal_identifier_mappings":
        len(EPA_INTERNAL_TO_DTXSID),

    "candidate_activity_tables":
        len(LABEL_TABLES),

    "raw_activity_candidate_records":
        len(activity_df),

    "consistent_binary_chemical_assay_candidates":
        len(consensus_df),

    "chemicals_with_binary_label_candidates":
        consensus_df[
            "dtxsid"
        ].nunique(),

    "assays_with_binary_label_candidates":
        consensus_df[
            "aeid"
        ].nunique(),

    "conflicting_chemical_assay_labels":
        len(conflict_df),

    "original_MassBank_reference_records":
        len(reference_df),

    "original_chemicals_with_reference_accessions":
        reference_df[
            "dtxsid"
        ].nunique(),

    "unambiguous_reference_accessions":
        len(eligible_accessions),

    "MassBank_index_complete":
        INDEX_COMPLETE,

    "MassBank_indexed_files":
        len(index_df),

    "MassBank_records_downloaded":
        int(
            download_df["status"].eq(
                "DOWNLOADED"
            ).sum()
        )
        if len(download_df)
        else 0,

    "MassBank_records_reused_from_cache":
        int(
            download_df["status"].eq(
                "CACHED"
            ).sum()
        )
        if len(download_df)
        else 0,

    "MassBank_records_not_recovered":
        int(
            download_df["status"].eq(
                "NOT_RECOVERED"
            ).sum()
        )
        if len(download_df)
        else 0,

    "actual_spectral_records_recovered":
        len(spectra_df),

    "verified_MS2_spectra":
        int(
            spectra_df[
                "ms2_verified"
            ].sum()
        ),

    "strict_structure_matched_spectra":
        int(
            spectra_df[
                "strict_structure_match"
            ].sum()
        ),

    "eligible_experimental_MS2_spectra":
        len(eligible_spectra_df),

    "unique_chemicals_with_eligible_spectra":
        eligible_spectra_df[
            "dtxsid"
        ].nunique(),

    "total_fragment_peaks_saved":
        len(mz_values),

    "potential_spectral_assay_associations":
        len(potential_df),

    "paired_spectral_activity_candidates":
        len(paired_df),

    "unique_paired_spectra":
        paired_df[
            "spectrum_id"
        ].nunique(),

    "unique_paired_chemicals":
        paired_df[
            "dtxsid"
        ].nunique(),

    "assays_with_paired_binary_candidates":
        int(
            assay_summary_df[
                "paired_unique_chemical_groups"
            ].gt(0).sum()
        ),

    "assays_passing_minimum_sample_screen":
        int(
            assay_summary_df[
                "minimum_sample_size_screen"
            ].sum()
        ),

    "assays_passing_preferred_sample_screen":
        int(
            assay_summary_df[
                "preferred_sample_size_screen"
            ].sum()
        ),

    "chemical_group_label_conflicts":
        len(group_conflict_df),

    "original_label_curation_verified":
        False,

    "untested_chemicals_assigned_inactive":
        False,

    "continuous_hitcalls_thresholded":
        False,

    "predicted_labels_used_as_ground_truth":
        False,

    "models_trained":
        False,

    "SIRIUS_processing_performed":
        False,

    "ready_for_training":
        False,

    "warnings_or_errors":
        len(ERRORS),

    "elapsed_minutes":
        round(
            (time.time() - START_TIME)
            / 60,
            2
        ),

    "final_status": (
        "PAIRED_ACTIVITY_CANDIDATES_RECOVERED"
        if len(paired_df)
        else
        "SPECTRAL_OR_LABEL_RECOVERY_INCOMPLETE"
    )
}

summary_df = pd.DataFrame(
    summary.items(),
    columns=[
        "parameter",
        "value"
    ]
)

display(summary_df)

save_table(
    summary_df,
    "21_FINAL_CODE_03_SUMMARY.csv"
)

save_json(
    summary,
    CODE_DIR
    / "21_FINAL_CODE_03_SUMMARY.json"
)

# ======================================================================
# 34. SAVE CONFIGURATION FOR CODE 4
# ======================================================================

configuration = {
    "run_id": RUN_ID,

    "study_directory":
        str(STUDY_DIR),

    "development_directory":
        str(ROOT),

    "code_03_directory":
        str(CODE_DIR),

    "EPA_directory":
        str(EPA_DIR),

    "EPA_database_DOI":
        EPA_DOI,

    "activity_directory":
        str(ACTIVITY_DIR),

    "spectral_directory":
        str(SPECTRAL_DIR),

    "paired_directory":
        str(PAIRED_DIR),

    "original_assay_membership": str(
        ACTIVITY_DIR
        / "ORIGINAL_ASSAY_CHEMICAL_MEMBERSHIP.csv"
    ),

    "original_chemical_identifiers": str(
        ACTIVITY_DIR
        / "ORIGINAL_CHEMICAL_IDENTIFIERS.csv"
    ),

    "original_assay_metadata": str(
        ACTIVITY_DIR
        / "ORIGINAL_ASSAY_METADATA.csv"
    ),

    "experimental_activity_candidates": str(
        ACTIVITY_DIR
        / "ALL_EXPERIMENTAL_ACTIVITY_CANDIDATES.csv"
    ),

    "consistent_binary_candidates": str(
        ACTIVITY_DIR
        / "CONSISTENT_BINARY_LABEL_CANDIDATES.csv"
    ),

    "original_MassBank_crosswalk": str(
        SPECTRAL_DIR
        / "ORIGINAL_MASSBANK_REFERENCE_CROSSWALK.csv"
    ),

    "eligible_spectral_metadata": str(
        SPECTRAL_DIR
        / "ELIGIBLE_EXPERIMENTAL_MS2_METADATA.csv"
    ),

    "spectral_peak_arrays":
        str(npz_path),

    "spectral_MGF":
        str(mgf_path),

    "paired_activity_candidates": str(
        PAIRED_DIR
        / "PAIRED_MS2_BIOACTIVITY_CANDIDATES.csv"
    ),

    "potential_spectral_assay_membership": str(
        PAIRED_DIR
        / "POTENTIAL_SPECTRAL_ASSAY_MEMBERSHIP.csv"
    ),

    "assay_availability": str(
        CODE_DIR
        / "17_ALL_ASSAY_DATA_AVAILABILITY.csv"
    ),

    "original_label_processing_evidence": str(
        CODE_DIR
        / "03_ORIGINAL_LABEL_PROCESSING_EVIDENCE.csv"
    ),

    "shared_MassBank_cache":
        str(MASSBANK_CACHE),

    "final_summary": str(
        CODE_DIR
        / "21_FINAL_CODE_03_SUMMARY.json"
    )
}

save_json(
    configuration,
    ROOT / "00_DATA_INVENTORY"
    / "LATEST_CODE_03_CONFIGURATION.json"
)

save_json(
    summary,
    ROOT / "00_DATA_INVENTORY"
    / "LATEST_CODE_03_SUMMARY.json"
)

# ======================================================================
# 35. COMPLETION
# ======================================================================

section("CODE 3 COMPLETED")

log("Main output directory:")
log(CODE_DIR)

log("\nMost important output files:")

for filename in [
    "02_ORIGINAL_ASSAY_INVENTORY.csv",
    "03_ORIGINAL_LABEL_PROCESSING_EVIDENCE.csv",
    "06_EPA_OFFICIAL_FILE_INVENTORY.csv",
    "07_EPA_DOWNLOAD_SELECTION.csv",
    "09_EPA_ARCHIVE_MEMBER_INVENTORY.csv",
    "11_EPA_TABLE_SCHEMA_INVENTORY.csv",
    "14_CONFLICTING_ACTIVITY_LABELS.csv",
    "15_MASSBANK_DOWNLOAD_RESULTS.csv",
    "17_ALL_ASSAY_DATA_AVAILABILITY.csv",
    "18_ASSAY_SAMPLE_SIZE_THRESHOLDS.csv",
    "20_REMAINING_RECOVERY_GAPS.csv",
    "21_FINAL_CODE_03_SUMMARY.csv"
]:

    log(filename)

log("\nActual experimental MS/MS spectra:")
log(npz_path)
log(mgf_path)

log("\nPaired experimental activity candidates:")
log(
    PAIRED_DIR
    / "PAIRED_MS2_BIOACTIVITY_CANDIDATES.csv"
)

log("\nNo model training performed.")
log("No SIRIUS processing performed.")
log("No untested chemicals assigned inactive.")
log("No continuous hitcalls thresholded.")

log(
    "\nNEXT STEP: VERIFY EXPERIMENTAL LABELS "
    "AND EXPAND THE SHARED SPECTRAL DATASET."
)
