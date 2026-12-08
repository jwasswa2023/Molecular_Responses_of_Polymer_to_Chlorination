
# ======================================================================
# SPECTRAL TOXICITY MODEL DEVELOPMENT
#
# CODE 2:
# RECOVERY OF PAIRED EXPERIMENTAL MS/MS SPECTRA
# AND EXPERIMENTAL TOXICITY MEASUREMENTS
#
# Primary source: Original MS2Tox study
#
# Objectives:
#   1. Recover original toxicity tables
#   2. Correct delimiter detection
#   3. Extract original validation archives
#   4. Recover experimental MS/MS spectra
#   5. Identify MassBank accessions
#   6. Retrieve missing MassBank records
#   7. Link spectra to toxicity measurements
#   8. Assess direct spectral modeling feasibility
#
# No model training
# No SIRIUS processing
# No toxicity prediction
# No averaging or transformation of toxicity labels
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
import csv
import io
import json
import time
import shutil
import hashlib
import zipfile
import tarfile
import requests
import threading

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

CONFIG_FILE = (
    ROOT / "00_DATA_INVENTORY"
    / "LATEST_CODE_01_CONFIGURATION.json"
)

assert CONFIG_FILE.is_file(), (
    "Code 1 configuration not found. "
    "Run Code 1 before running Code 2."
)

CONFIG = json.loads(
    CONFIG_FILE.read_text()
)

RUN_ID = datetime.now().strftime(
    "%Y%m%d_%H%M%S"
)

CODE_DIR = (
    ROOT / "00_DATA_INVENTORY"
    / "CODE_02_PAIRED_SPECTRAL_TOXICITY"
    / RUN_ID
)

LOCAL_DIR = (
    Path("/content/MS2TOX_PAIRED_DATA")
    / RUN_ID
)

ARCHIVE_DIR = (
    LOCAL_DIR / "EXTRACTED_ARCHIVES"
)

TOXICITY_OUTPUT = (
    ROOT / "01_EXPERIMENTAL_TOXICITY_DATA"
    / "MS2Tox" / "CODE_02" / RUN_ID
)

SPECTRAL_OUTPUT = (
    ROOT / "02_MASSBANK_SPECTRA"
    / "MS2Tox" / "CODE_02" / RUN_ID
)

PAIRED_OUTPUT = (
    ROOT / "06_SPECTRAL_VALIDATION"
    / "MS2Tox" / "CODE_02" / RUN_ID
)

DOWNLOAD_CACHE = (
    ROOT / "02_MASSBANK_SPECTRA"
    / "MS2Tox" / "MASSBANK_RECORD_CACHE"
)

for folder in [
    CODE_DIR,
    LOCAL_DIR,
    ARCHIVE_DIR,
    TOXICITY_OUTPUT,
    SPECTRAL_OUTPUT,
    PAIRED_OUTPUT,
    DOWNLOAD_CACHE
]:

    folder.mkdir(
        parents=True,
        exist_ok=True
    )

LOG_FILE = (
    CODE_DIR / "CODE_02_EXECUTION_LOG.txt"
)

# Attempt to recover missing MassBank records.
# No arbitrary restriction on the number of
# verified accession candidates.

DOWNLOAD_MISSING_MASSBANK = True

MAX_DOWNLOAD_WORKERS = 4

REQUEST_TIMEOUT = 30

MIN_VALID_FRAGMENTS = 5

# A spectrum can be retained in the inventory
# even when it has fewer than five fragments.
# Such spectra are flagged as ineligible for
# the preliminary modeling dataset.

# Protect the Colab environment from unusually
# large or malformed archives.

MAX_ARCHIVE_EXPANDED_GB = 10

MAX_ARCHIVE_DEPTH = 5

# ======================================================================
# 2. HELPER FUNCTIONS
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


def error(stage, source, message):

    ERRORS.append({
        "stage": stage,
        "source": str(source),
        "error": str(message)
    })

    log(
        f"WARNING | {stage} | {message}"
    )


def save_json(data, destination):

    Path(destination).write_text(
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


def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def clean_value(value):

    if value is None:

        return ""

    if isinstance(value, (list, dict)):

        return json.dumps(value)

    try:

        if pd.isna(value):

            return ""

    except Exception:

        pass

    value = str(value).strip()

    if value.lower() in {
        "", "nan", "none", "null", "na", "n/a"
    }:

        return ""

    return value


def normalize_column(value):

    return re.sub(
        r"[^a-z0-9]+",
        "",
        str(value).lower()
    )


def numeric_value(value):

    try:

        value = float(
            str(value).strip()
        )

        if np.isfinite(value):

            return value

    except Exception:

        pass

    return None


def read_text(path):

    for encoding in [
        "utf-8-sig",
        "utf-8",
        "latin-1"
    ]:

        try:

            return Path(path).read_text(
                encoding=encoding
            )

        except UnicodeDecodeError:

            continue

    return Path(path).read_text(
        errors="replace"
    )


section("CODE 2: PAIRED SPECTRAL TOXICITY DATA")

log(f"Study root: {ROOT}")
log(f"Output directory: {CODE_DIR}")

# ======================================================================
# 3. OPTIONAL CHEMICAL IDENTIFIER VALIDATION
# ======================================================================

try:

    from rdkit import Chem
    from rdkit.Chem import inchi

    RDKIT_AVAILABLE = True

except ImportError:

    log("RDKit not available. Installing RDKit.")

    import subprocess
    import sys

    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-q",
            "rdkit"
        ],
        capture_output=True,
        text=True,
        timeout=600
    )

    try:

        from rdkit import Chem
        from rdkit.Chem import inchi

        RDKIT_AVAILABLE = True

    except ImportError:

        RDKIT_AVAILABLE = False

        error(
            "RDKit_installation",
            "rdkit",
            result.stderr
        )

log(f"RDKit available: {RDKIT_AVAILABLE}")

# No salt removal, tautomer standardization
# or stereochemistry removal is performed here.
# Full InChIKeys are preferred for matching.

CHEMICAL_CACHE = {}

def structure_to_inchikey(
    smiles="",
    inchi_string=""
):

    smiles = clean_value(smiles)
    inchi_string = clean_value(inchi_string)

    cache_key = (
        smiles,
        inchi_string
    )

    if cache_key in CHEMICAL_CACHE:

        return CHEMICAL_CACHE[cache_key]

    result = ""

    if RDKIT_AVAILABLE:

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

    CHEMICAL_CACHE[cache_key] = result

    return result


INCHIKEY_PATTERN = re.compile(
    r"^[A-Z]{14}-[A-Z]{10}-[A-Z]$"
)

DTXSID_PATTERN = re.compile(
    r"^DTXSID\d+$",
    re.IGNORECASE
)

MASSBANK_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(?:"
    r"MSBNK-[A-Za-z0-9_.-]+"
    r"|[A-Z]{2,4}\d{5,8}"
    r")"
    r"(?![A-Za-z0-9])"
)


def extract_accessions(value):

    value = clean_value(value)

    if not value:

        return []

    return sorted({
        match.rstrip("._-")
        for match in MASSBANK_PATTERN.findall(
            value
        )
    })


def validated_inchikey(value):

    value = clean_value(value).upper()

    return (
        value
        if INCHIKEY_PATTERN.fullmatch(value)
        else ""
    )


def validated_dtxsid(value):

    value = clean_value(value).upper()

    return (
        value
        if DTXSID_PATTERN.fullmatch(value)
        else ""
    )


# ======================================================================
# 4. RECOVER ORIGINAL MS2TOX SOURCE DIRECTORIES
# ======================================================================

section("RECOVERING ORIGINAL MS2TOX RESOURCES")

SOURCE_ROOTS = []

possible_roots = [
    TOX_DIR / "02_MODELS"
    / "MS2Tox"
    / "ORIGINAL_MS2TOX_REPOSITORY",

    ROOT / "11_ORIGINAL_REPOSITORIES"
    / "MS2Tox",

    ROOT / "01_EXPERIMENTAL_TOXICITY_DATA"
    / "MS2Tox" / "ORIGINAL_CANDIDATE_DATA"
]

for source in CONFIG.get(
    "registered_sources",
    []
):

    if source.get("tool") == "MS2Tox":

        possible_roots.append(
            Path(source["path"])
        )

seen_roots = set()

for path in possible_roots:

    path = Path(path)

    if not path.is_dir():

        continue

    resolved = str(path.resolve())

    if resolved in seen_roots:

        continue

    seen_roots.add(resolved)

    SOURCE_ROOTS.append(path)

    log(f"Found: {path}")

assert SOURCE_ROOTS, (
    "No original MS2Tox resources found."
)

# ======================================================================
# 5. INVENTORY ORIGINAL FILES
# ======================================================================

section("INVENTORYING ORIGINAL MS2TOX FILES")

FILE_RECORDS = []
SEEN_FILE_HASHES = set()

INTERESTING_EXTENSIONS = {
    ".csv",
    ".tsv",
    ".txt",
    ".parquet",
    ".xlsx",
    ".xls",
    ".zip",
    ".gz",
    ".tar",
    ".tgz",
    ".ms",
    ".mgf",
    ".msp",
    ".json",
    ".info",
    ".fpt",
    ".r",
    ".rmd",
    ".rds",
    ".rdata",
    ".sdf",
    ".mzml",
    ".mzxml"
}


def register_file(path, origin):

    path = Path(path)

    if not path.is_file():

        return

    if ".git" in path.parts:

        return

    # SIRIUS project archives can have no suffix.

    if (
        path.suffix.lower()
        not in INTERESTING_EXTENSIONS
    ):

        try:

            if not zipfile.is_zipfile(path):

                return

        except Exception:

            return

    try:

        digest = sha256_file(path)

        if digest in SEEN_FILE_HASHES:

            return

        SEEN_FILE_HASHES.add(digest)

        FILE_RECORDS.append({
            "path": str(path),
            "filename": path.name,
            "extension": path.suffix.lower(),
            "origin": str(origin),
            "size_bytes": path.stat().st_size,
            "sha256": digest
        })

    except Exception as e:

        error(
            "file_inventory",
            path,
            e
        )


for root in SOURCE_ROOTS:

    for path in root.rglob("*"):

        register_file(
            path,
            root
        )

log(
    f"Unique original files: {len(FILE_RECORDS)}"
)

save_table(
    FILE_RECORDS,
    "01_ORIGINAL_MS2TOX_FILE_INVENTORY.csv"
)

# ======================================================================
# 6. EXTRACT ORIGINAL VALIDATION ARCHIVES
# ======================================================================

section("EXTRACTING ORIGINAL VALIDATION ARCHIVES")

ARCHIVE_RECORDS = []
EXTRACTED_ARCHIVE_HASHES = set()


def safe_extract_zip(
    archive,
    destination
):

    destination.mkdir(
        parents=True,
        exist_ok=True
    )

    base = destination.resolve()

    with zipfile.ZipFile(archive) as z:

        total_size = sum(
            member.file_size
            for member in z.infolist()
        )

        if total_size > (
            MAX_ARCHIVE_EXPANDED_GB
            * 1024**3
        ):

            raise ValueError(
                "Archive exceeds extraction limit."
            )

        for member in z.infolist():

            target = (
                destination / member.filename
            ).resolve()

            if not target.is_relative_to(base):

                raise ValueError(
                    "Unsafe archive path."
                )

            mode = member.external_attr >> 16

            if (mode & 0o170000) == 0o120000:

                raise ValueError(
                    "Symbolic link in archive."
                )

        z.extractall(destination)

    return total_size


def safe_extract_tar(
    archive,
    destination
):

    destination.mkdir(
        parents=True,
        exist_ok=True
    )

    base = destination.resolve()

    with tarfile.open(
        archive,
        "r:*"
    ) as t:

        members = t.getmembers()

        total_size = sum(
            member.size
            for member in members
        )

        if total_size > (
            MAX_ARCHIVE_EXPANDED_GB
            * 1024**3
        ):

            raise ValueError(
                "Archive exceeds extraction limit."
            )

        for member in members:

            target = (
                destination / member.name
            ).resolve()

            if not target.is_relative_to(base):

                raise ValueError(
                    "Unsafe archive path."
                )

            if not (
                member.isfile()
                or member.isdir()
            ):

                raise ValueError(
                    "Unsupported archive member."
                )

        t.extractall(destination)

    return total_size


for depth in range(MAX_ARCHIVE_DEPTH):

    new_archives = 0

    for record in list(FILE_RECORDS):

        path = Path(record["path"])

        digest = record["sha256"]

        if digest in EXTRACTED_ARCHIVE_HASHES:

            continue

        try:

            is_zip = zipfile.is_zipfile(path)

            is_tar = False

            if not is_zip and (
                path.name.lower().endswith(
                    (".tar", ".tar.gz", ".tgz")
                )
            ):

                is_tar = tarfile.is_tarfile(path)

            if not (is_zip or is_tar):

                continue

            EXTRACTED_ARCHIVE_HASHES.add(
                digest
            )

            destination = (
                ARCHIVE_DIR
                / (
                    path.stem
                    + "_"
                    + digest[:12]
                )
            )

            log(
                f"Extracting archive: {path.name}"
            )

            if is_zip:

                expanded_size = safe_extract_zip(
                    path,
                    destination
                )

            else:

                expanded_size = safe_extract_tar(
                    path,
                    destination
                )

            members = [
                item
                for item in destination.rglob("*")
                if item.is_file()
            ]

            ARCHIVE_RECORDS.append({
                "archive": str(path),
                "archive_sha256": digest,
                "extraction_directory":
                    str(destination),
                "depth": depth,
                "files_extracted": len(members),
                "expanded_MB":
                    expanded_size / 1e6,
                "status": "SUCCESS"
            })

            for member in members:

                register_file(
                    member,
                    path
                )

            new_archives += 1

        except Exception as e:

            error(
                "archive_extraction",
                path,
                e
            )

    if new_archives == 0:

        break

archive_df = save_table(
    ARCHIVE_RECORDS,
    "02_ARCHIVE_EXTRACTION_SUMMARY.csv"
)

display(archive_df)

file_df = save_table(
    FILE_RECORDS,
    "03_COMPLETE_EXTRACTED_FILE_INVENTORY.csv"
)

extension_summary = (
    file_df.groupby("extension")
    .agg(
        files=("filename", "size"),
        total_bytes=("size_bytes", "sum")
    )
    .reset_index()
)

display(extension_summary)

save_table(
    extension_summary,
    "04_EXTRACTED_FILE_EXTENSION_SUMMARY.csv"
)

# ======================================================================
# 7. ROBUST DELIMITER DETECTION
# ======================================================================

section("INSPECTING ORIGINAL TOXICITY TABLES")


def detect_delimiter(path):

    with open(
        path,
        "r",
        encoding="utf-8-sig",
        errors="replace"
    ) as f:

        sample = f.read(65536)

    try:

        dialect = csv.Sniffer().sniff(
            sample,
            delimiters=",;\t|"
        )

        return dialect.delimiter

    except csv.Error:

        first_lines = [
            line
            for line in sample.splitlines()[:10]
            if line.strip()
        ]

        if not first_lines:

            return ","

        scores = {}

        for delimiter in [",", ";", "\t", "|"]:

            counts = [
                len(next(csv.reader(
                    [line],
                    delimiter=delimiter
                )))
                for line in first_lines
            ]

            scores[delimiter] = (
                np.median(counts)
            )

        return max(
            scores,
            key=scores.get
        )


def read_table(path):

    path = Path(path)

    suffix = path.suffix.lower()

    if suffix == ".parquet":

        return pd.read_parquet(path), "parquet"

    if suffix in {".xlsx", ".xls"}:

        return pd.read_excel(path), "excel"

    delimiter = detect_delimiter(path)

    try:

        df = pd.read_csv(
            path,
            sep=delimiter,
            low_memory=False,
            encoding="utf-8-sig"
        )

    except UnicodeDecodeError:

        df = pd.read_csv(
            path,
            sep=delimiter,
            low_memory=False,
            encoding="latin-1"
        )

    return df, delimiter


# ======================================================================
# 8. IDENTIFY TOXICITY AND CHEMICAL COLUMNS
# ======================================================================

TARGET_PATTERN = re.compile(
    r"aver.?toxval|toxval|"
    r"lc.?50|ec.?50|"
    r"toxicity|"
    r"effect.?conc|"
    r"^experimental$|"
    r"^measured$|"
    r"^observed$|"
    r"^obs$|"
    r"^target$",
    re.IGNORECASE
)

PREDICTION_PATTERN = re.compile(
    r"pred|fitted|residual|error|"
    r"rmse|mae|probability|"
    r"confidence|lower|upper",
    re.IGNORECASE
)

UNIT_PATTERN = re.compile(
    r"unit|scale|transform",
    re.IGNORECASE
)

ENDPOINT_PATTERN = re.compile(
    r"endpoint|species|organism|"
    r"test.?type|exposure|"
    r"duration|effect|"
    r"tox.?type|"
    r"test.?condition",
    re.IGNORECASE
)

ACCESSION_COLUMN_PATTERN = re.compile(
    r"accession|massbank|"
    r"spectrum.?id|spectra.?id|"
    r"record.?id|^id$|"
    r"filename|file.?name",
    re.IGNORECASE
)


def find_column(columns, aliases):

    normalized = {
        normalize_column(column): column
        for column in columns
    }

    for alias in aliases:

        if alias in normalized:

            return normalized[alias]

    return None


def identify_columns(df):

    columns = list(df.columns)

    return {
        "smiles": find_column(
            columns,
            [
                "smilesdesalted",
                "canonicalsmiles",
                "smiles",
                "standardizedsmiles",
                "isomericsmiles"
            ]
        ),

        "inchi": find_column(
            columns,
            [
                "inchi",
                "standardinchi"
            ]
        ),

        "inchikey": find_column(
            columns,
            [
                "inchikey",
                "inchikey2d",
                "standardinchikey"
            ]
        ),

        "dtxsid": find_column(
            columns,
            [
                "dtxsid",
                "dsstoxsubstanceid"
            ]
        ),

        "name": find_column(
            columns,
            [
                "preferredname",
                "chemicalname",
                "compoundname",
                "name"
            ]
        ),

        "cas": find_column(
            columns,
            [
                "casrn",
                "cas",
                "casnumber"
            ]
        ),

        "targets": [
            column
            for column in columns
            if TARGET_PATTERN.search(str(column))
            and not PREDICTION_PATTERN.search(
                str(column)
            )
        ],

        "predictions": [
            column
            for column in columns
            if PREDICTION_PATTERN.search(
                str(column)
            )
        ],

        "units": [
            column
            for column in columns
            if UNIT_PATTERN.search(str(column))
        ],

        "endpoint_metadata": [
            column
            for column in columns
            if ENDPOINT_PATTERN.search(
                str(column)
            )
        ],

        "accessions": [
            column
            for column in columns
            if ACCESSION_COLUMN_PATTERN.search(
                str(column)
            )
        ],

        "splits": [
            column
            for column in columns
            if re.search(
                r"split|partition|fold|"
                r"train.?test",
                str(column),
                re.IGNORECASE
            )
        ]
    }


def infer_endpoint(text):

    text = str(text).lower()

    text = re.sub(
        r"[_-]+",
        " ",
        text
    )

    if "fish" in text:

        if (
            "flow" in text
            or "through" in text
        ):

            return "FISH_FLOW_THROUGH_LC50"

        if "static" in text:

            return "FISH_STATIC_LC50"

    if any(
        term in text
        for term in [
            "water flea",
            "waterflea",
            "daphnia"
        ]
    ):

        if re.search(r"lc\s*50", text):

            return "WATER_FLEA_LC50"

        if re.search(r"ec\s*50", text):

            return "WATER_FLEA_EC50"

    if "alga" in text:

        if re.search(r"ec\s*50", text):

            return "ALGAE_EC50"

    return "UNRESOLVED_ENDPOINT"


# ======================================================================
# 9. RECOVER ORIGINAL EXPERIMENTAL TOXICITY CANDIDATES
# ======================================================================

TABLE_INVENTORY = []
TOXICITY_RECORDS = []
CHEMICAL_RECORDS = []
ACCESSION_EVIDENCE = []

TABLE_PREVIEWS = []

for record in FILE_RECORDS:

    path = Path(record["path"])

    if path.suffix.lower() not in {
        ".csv",
        ".tsv",
        ".txt",
        ".parquet",
        ".xlsx",
        ".xls"
    }:

        continue

    # Avoid interpreting individual MassBank
    # text records as delimited toxicity tables.

    if path.suffix.lower() == ".txt":

        with open(
            path,
            "r",
            errors="replace"
        ) as f:

            first_line = f.readline()

        if first_line.startswith("ACCESSION:"):

            continue

        if not any(
            delimiter in first_line
            for delimiter in [",", ";", "\t", "|"]
        ):

            continue

    try:

        df, delimiter = read_table(path)

        columns = identify_columns(df)

        inventory_record = {
            "source_file": str(path),
            "filename": path.name,
            "sha256": record["sha256"],
            "delimiter": repr(delimiter),
            "rows": len(df),
            "columns": len(df.columns),
            "column_names": json.dumps(
                list(map(str, df.columns))
            ),
            "target_columns": ";".join(
                map(str, columns["targets"])
            ),
            "prediction_columns": ";".join(
                map(str, columns["predictions"])
            ),
            "unit_columns": ";".join(
                map(str, columns["units"])
            ),
            "endpoint_columns": ";".join(
                map(str, columns["endpoint_metadata"])
            ),
            "split_columns": ";".join(
                map(str, columns["splits"])
            ),
            "smiles_column": columns["smiles"],
            "inchi_column": columns["inchi"],
            "inchikey_column": columns["inchikey"],
            "dtxsid_column": columns["dtxsid"]
        }

        TABLE_INVENTORY.append(
            inventory_record
        )

        has_identifiers = any(
            columns[key] is not None
            for key in [
                "smiles",
                "inchi",
                "inchikey",
                "dtxsid"
            ]
        )

        has_targets = bool(
            columns["targets"]
        )

        if has_identifiers or has_targets:

            log(
                f"{path.name} | "
                f"{len(df):,} rows | "
                f"{len(df.columns):,} columns | "
                f"delimiter={repr(delimiter)}"
            )

            TABLE_PREVIEWS.append({
                "source_file": str(path),
                "columns": list(
                    map(str, df.columns)
                ),
                "preview": df.iloc[
                    :5, :30
                ].to_dict(orient="records")
            })

        if not (
            has_identifiers
            or has_targets
            or columns["accessions"]
        ):

            continue

        for row_index, row in df.iterrows():

            def get_field(key):

                column = columns.get(key)

                if column is None:

                    return ""

                return clean_value(
                    row[column]
                )

            smiles = get_field("smiles")
            inchi_string = get_field("inchi")

            reported_key = validated_inchikey(
                get_field("inchikey")
            )

            calculated_key = structure_to_inchikey(
                smiles,
                inchi_string
            )

            identifier_conflict = bool(
                reported_key
                and calculated_key
                and reported_key != calculated_key
            )

            full_key = (
                reported_key or calculated_key
            )

            if identifier_conflict:

                full_key = ""

            dtxsid = validated_dtxsid(
                get_field("dtxsid")
            )

            chemical = {
                "source_file": str(path),
                "source_sha256": record["sha256"],
                "source_row": int(row_index),
                "dtxsid": dtxsid,
                "smiles": smiles,
                "inchi": inchi_string,
                "reported_inchikey": reported_key,
                "calculated_inchikey": calculated_key,
                "inchikey": full_key,
                "identifier_conflict":
                    identifier_conflict,
                "chemical_name": get_field("name"),
                "cas": get_field("cas")
            }

            if has_identifiers:

                CHEMICAL_RECORDS.append(
                    chemical.copy()
                )

            endpoint_metadata = {
                str(column): clean_value(
                    row[column]
                )
                for column in columns[
                    "endpoint_metadata"
                ]
            }

            unit_metadata = {
                str(column): clean_value(
                    row[column]
                )
                for column in columns["units"]
            }

            split_metadata = {
                str(column): clean_value(
                    row[column]
                )
                for column in columns["splits"]
            }

            for target_column in columns[
                "targets"
            ]:

                raw_target = clean_value(
                    row[target_column]
                )

                target_value = numeric_value(
                    raw_target
                )

                if target_value is None:

                    continue

                endpoint_text = " ".join([
                    path.name,
                    str(target_column),
                    " ".join(
                        endpoint_metadata.values()
                    )
                ])

                endpoint = infer_endpoint(
                    endpoint_text
                )

                toxicity_record = chemical.copy()

                toxicity_record.update({
                    "toxicity_record_id":
                        record["sha256"][:16]
                        + "_"
                        + str(row_index)
                        + "_"
                        + normalize_column(
                            target_column
                        ),

                    "target_column":
                        str(target_column),

                    "target_value_raw":
                        raw_target,

                    "target_value_numeric":
                        target_value,

                    "endpoint_candidate":
                        endpoint,

                    "endpoint_metadata":
                        json.dumps(
                            endpoint_metadata
                        ),

                    "unit_metadata":
                        json.dumps(
                            unit_metadata
                        ),

                    "split_metadata":
                        json.dumps(
                            split_metadata
                        ),

                    "experimental_semantics_verified":
                        False,

                    "target_transformed_by_code":
                        False
                })

                TOXICITY_RECORDS.append(
                    toxicity_record
                )

            for accession_column in columns[
                "accessions"
            ]:

                for accession in extract_accessions(
                    row[accession_column]
                ):

                    ACCESSION_EVIDENCE.append({
                        "accession": accession,
                        "source_file": str(path),
                        "source_row": int(row_index),
                        "source_column":
                            str(accession_column),
                        "inchikey": full_key,
                        "dtxsid": dtxsid,
                        "identifier_conflict":
                            identifier_conflict,
                        "evidence_type":
                            "ORIGINAL_TABLE"
                    })

    except Exception as e:

        error(
            "toxicity_table_inspection",
            path,
            e
        )

table_df = save_table(
    TABLE_INVENTORY,
    "05_CORRECTED_TABLE_SCHEMA_INVENTORY.csv"
)

save_json(
    TABLE_PREVIEWS,
    CODE_DIR / "06_ORIGINAL_TABLE_PREVIEWS.json"
)

tox_df = pd.DataFrame(
    TOXICITY_RECORDS
)

chem_df = pd.DataFrame(
    CHEMICAL_RECORDS
)

tox_df.to_csv(
    TOXICITY_OUTPUT
    / "ALL_ORIGINAL_TOXICITY_CANDIDATES.csv",
    index=False
)

chem_df.to_csv(
    TOXICITY_OUTPUT
    / "ALL_ORIGINAL_CHEMICAL_IDENTIFIERS.csv",
    index=False
)

log(
    f"Candidate toxicity records: {len(tox_df):,}"
)

log(
    f"Chemical identifier records: {len(chem_df):,}"
)

if len(tox_df):

    toxicity_summary = (
        tox_df.groupby(
            [
                "endpoint_candidate",
                "target_column"
            ],
            dropna=False
        )
        .agg(
            records=(
                "toxicity_record_id",
                "size"
            ),
            unique_dtxsid=(
                "dtxsid",
                lambda x: x[x.ne("")].nunique()
            ),
            unique_inchikey=(
                "inchikey",
                lambda x: x[x.ne("")].nunique()
            ),
            target_min=(
                "target_value_numeric",
                "min"
            ),
            target_max=(
                "target_value_numeric",
                "max"
            )
        )
        .reset_index()
    )

else:

    toxicity_summary = pd.DataFrame()

save_table(
    toxicity_summary,
    "07_ORIGINAL_TOXICITY_TARGET_SUMMARY.csv"
)

display(toxicity_summary)

# ======================================================================
# 10. BUILD CHEMICAL IDENTIFIER CROSSWALKS
# ======================================================================

section("BUILDING CHEMICAL IDENTIFIER CROSSWALKS")

DTXSID_TO_KEYS = defaultdict(set)

KEY_TO_DTXSIDS = defaultdict(set)

if len(chem_df):

    for row in chem_df.itertuples():

        if row.identifier_conflict:

            continue

        if row.dtxsid and row.inchikey:

            DTXSID_TO_KEYS[
                row.dtxsid
            ].add(row.inchikey)

            KEY_TO_DTXSIDS[
                row.inchikey
            ].add(row.dtxsid)

crosswalk_records = []

for dtxsid, keys in DTXSID_TO_KEYS.items():

    crosswalk_records.append({
        "dtxsid": dtxsid,
        "inchikeys": ";".join(sorted(keys)),
        "unique_inchikeys": len(keys),
        "unambiguous": len(keys) == 1
    })

crosswalk_df = save_table(
    crosswalk_records,
    "08_CHEMICAL_IDENTIFIER_CROSSWALK.csv"
)

log(
    f"DTXSID-to-InChIKey mappings: "
    f"{len(crosswalk_df):,}"
)

# ======================================================================
# 11. SPECTRAL PARSING HELPERS
# ======================================================================

section("RECOVERING EXPERIMENTAL MS/MS SPECTRA")

SPECTRA = []
SPECTRUM_PEAKS = {}

SPECTRAL_PARSE_RECORDS = []

PEAK_PATTERN = re.compile(
    r"^\s*"
    r"([+-]?\d+(?:\.\d+)?"
    r"(?:[eE][+-]?\d+)?)"
    r"[\s,;]+"
    r"([+-]?\d+(?:\.\d+)?"
    r"(?:[eE][+-]?\d+)?)"
)


def parse_peak(line):

    match = PEAK_PATTERN.match(line)

    if match is None:

        return None

    mz = numeric_value(
        match.group(1)
    )

    intensity = numeric_value(
        match.group(2)
    )

    if (
        mz is None
        or intensity is None
        or mz <= 0
        or intensity <= 0
    ):

        return None

    return (
        mz,
        intensity
    )


def metadata_value(metadata, aliases):

    normalized = {
        normalize_column(key): value
        for key, value in metadata.items()
    }

    for alias in aliases:

        value = normalized.get(
            normalize_column(alias)
        )

        if value is not None:

            return clean_value(value)

    return ""


def normalize_ion_mode(value):

    value = str(value).lower()

    if (
        "positive" in value
        or value in {"+", "pos", "1", "1+"}
    ):

        return "POSITIVE"

    if (
        "negative" in value
        or value in {"-", "neg", "-1", "1-"}
    ):

        return "NEGATIVE"

    return "UNKNOWN"


def register_spectrum(
    source_file,
    source_format,
    spectrum_index,
    metadata,
    peaks,
    explicit_ms2=False
):

    if not peaks:

        return

    peaks = sorted([
        (float(mz), float(intensity))
        for mz, intensity in peaks
        if (
            np.isfinite(mz)
            and np.isfinite(intensity)
            and mz > 0
            and intensity > 0
        )
    ])

    if not peaks:

        return

    accession_raw = metadata_value(
        metadata,
        [
            "accession",
            "massbankaccession",
            "massbankid"
        ]
    )

    accession_candidates = extract_accessions(
        accession_raw
    )

    if not accession_candidates:

        for field in [
            "title",
            "compound",
            "name",
            "spectrumid"
        ]:

            accession_candidates.extend(
                extract_accessions(
                    metadata_value(
                        metadata,
                        [field]
                    )
                )
            )

    accession_candidates = sorted(
        set(accession_candidates)
    )

    accession = (
        accession_candidates[0]
        if len(accession_candidates) == 1
        else ""
    )

    smiles = metadata_value(
        metadata,
        [
            "smiles",
            "chsmiles"
        ]
    )

    inchi_string = metadata_value(
        metadata,
        [
            "inchi",
            "chinci",
            "chinchi",
            "iupac"
        ]
    )

    reported_key = validated_inchikey(
        metadata_value(
            metadata,
            [
                "inchikey",
                "inchikey2d",
                "chlinkinchikey"
            ]
        )
    )

    calculated_key = structure_to_inchikey(
        smiles,
        inchi_string
    )

    identifier_conflict = bool(
        reported_key
        and calculated_key
        and reported_key != calculated_key
    )

    full_key = (
        reported_key or calculated_key
    )

    if identifier_conflict:

        full_key = ""

    precursor_raw = metadata_value(
        metadata,
        [
            "precursormz",
            "pepmass",
            "parentmass",
            "precursormass"
        ]
    )

    precursor_mz = None

    if precursor_raw:

        precursor_mz = numeric_value(
            precursor_raw.split()[0]
        )

    ion_mode = normalize_ion_mode(
        metadata_value(
            metadata,
            [
                "ionmode",
                "ionizationmode",
                "polarity"
            ]
        )
    )

    adduct = metadata_value(
        metadata,
        [
            "precursortype",
            "adduct",
            "ionization",
            "iontype"
        ]
    )

    if ion_mode == "UNKNOWN":

        if adduct.endswith("+"):

            ion_mode = "POSITIVE"

        elif adduct.endswith("-"):

            ion_mode = "NEGATIVE"

    ms_level = metadata_value(
        metadata,
        [
            "mslevel",
            "mstype"
        ]
    ).upper()

    verified_ms2 = bool(
        explicit_ms2
        or ms_level in {
            "2", "MS2", "MS/MS", "MSMS"
        }
    )

    # Explicit MS1 metadata takes precedence.

    if ms_level in {"1", "MS1"}:

        verified_ms2 = False

    peak_array = np.asarray(
        peaks,
        dtype=np.float64
    )

    peak_hash = hashlib.sha256(
        peak_array.tobytes()
    ).hexdigest()

    spectrum_id = hashlib.sha256(
        (
            str(source_file)
            + "|"
            + str(spectrum_index)
            + "|"
            + peak_hash
        ).encode()
    ).hexdigest()[:24]

    SPECTRA.append({
        "spectrum_id": spectrum_id,
        "source_file": str(source_file),
        "source_format": source_format,
        "spectrum_index": spectrum_index,
        "massbank_accession": accession,
        "accession_candidates": ";".join(
            accession_candidates
        ),
        "reported_inchikey": reported_key,
        "calculated_inchikey": calculated_key,
        "inchikey": full_key,
        "identifier_conflict":
            identifier_conflict,
        "dtxsid": validated_dtxsid(
            metadata_value(
                metadata,
                ["dtxsid"]
            )
        ),
        "smiles": smiles,
        "inchi": inchi_string,
        "chemical_name": metadata_value(
            metadata,
            [
                "name",
                "compound",
                "title"
            ]
        ),
        "precursor_mz": precursor_mz,
        "adduct": adduct,
        "ion_mode": ion_mode,
        "ms_level_reported": ms_level,
        "ms2_verified": verified_ms2,
        "valid_fragments": len(peaks),
        "minimum_fragment_mz":
            float(peak_array[:, 0].min()),
        "maximum_fragment_mz":
            float(peak_array[:, 0].max()),
        "collision_energy": metadata_value(
            metadata,
            [
                "collisionenergy",
                "ce"
            ]
        ),
        "peak_sha256": peak_hash,
        "metadata_json": json.dumps(
            metadata,
            default=str
        )
    })

    SPECTRUM_PEAKS[
        spectrum_id
    ] = peak_array


# ======================================================================
# 12. PARSE SIRIUS .MS FILES
# ======================================================================

def parse_sirius_ms(path):

    metadata = {}
    block_metadata = {}
    peaks = []

    active_section = None
    spectrum_index = 0

    def flush():

        nonlocal peaks
        nonlocal spectrum_index

        if (
            active_section == "MS2"
            and peaks
        ):

            spectrum_index += 1

            register_spectrum(
                path,
                "SIRIUS_MS",
                spectrum_index,
                {
                    **metadata,
                    **block_metadata
                },
                peaks,
                explicit_ms2=True
            )

        peaks = []

    for line in read_text(path).splitlines():

        line = line.strip()

        if not line:

            continue

        if line.startswith(">"):

            command = line[1:].strip()

            parts = command.split(
                maxsplit=1
            )

            key = parts[0].lower()

            value = (
                parts[1]
                if len(parts) > 1
                else ""
            )

            if key in {
                "ms1",
                "ms1peaks",
                "ms2",
                "ms2peaks",
                "collision",
                "collisionenergy"
            }:

                flush()

                block_metadata = {}

                if key in {
                    "ms1",
                    "ms1peaks"
                }:

                    active_section = "MS1"

                else:

                    active_section = "MS2"

                    if key in {
                        "collision",
                        "collisionenergy"
                    }:

                        block_metadata[
                            "collisionenergy"
                        ] = value

            elif key == "compound":

                flush()

                metadata = {
                    "compound": value
                }

                block_metadata = {}

                active_section = None

            else:

                metadata[key] = value

            continue

        if line.startswith("#"):

            match = re.match(
                r"#\s*"
                r"(inchikey|inchi|smiles|"
                r"accession|dtxsid)"
                r"[\s:=]+(.+)",
                line,
                re.IGNORECASE
            )

            if match:

                metadata[
                    match.group(1)
                ] = match.group(2)

            continue

        if active_section == "MS2":

            peak = parse_peak(line)

            if peak is not None:

                peaks.append(peak)

    flush()


# ======================================================================
# 13. PARSE MGF FILES
# ======================================================================

def parse_mgf(path):

    metadata = {}
    peaks = []

    active = False
    spectrum_index = 0

    for line in read_text(path).splitlines():

        line = line.strip()

        if line.upper() == "BEGIN IONS":

            metadata = {}
            peaks = []

            active = True

            continue

        if line.upper() == "END IONS":

            if active and peaks:

                spectrum_index += 1

                register_spectrum(
                    path,
                    "MGF",
                    spectrum_index,
                    metadata,
                    peaks,
                    explicit_ms2=False
                )

            active = False

            continue

        if not active:

            continue

        if "=" in line:

            key, value = line.split(
                "=",
                1
            )

            metadata[
                key.strip()
            ] = value.strip()

        else:

            peak = parse_peak(line)

            if peak is not None:

                peaks.append(peak)


# ======================================================================
# 14. PARSE MSP FILES
# ======================================================================

def parse_msp(path):

    metadata = {}
    peaks = []

    spectrum_index = 0
    reading_peaks = False

    def flush():

        nonlocal metadata
        nonlocal peaks
        nonlocal reading_peaks
        nonlocal spectrum_index

        if peaks:

            spectrum_index += 1

            register_spectrum(
                path,
                "MSP",
                spectrum_index,
                metadata,
                peaks,
                explicit_ms2=False
            )

        metadata = {}
        peaks = []

        reading_peaks = False

    for line in read_text(path).splitlines():

        line = line.strip()

        if not line:

            if reading_peaks and peaks:

                flush()

            continue

        if line.lower().startswith("name:"):

            if peaks:

                flush()

        if ":" in line and not (
            PEAK_PATTERN.match(line)
        ):

            key, value = line.split(
                ":",
                1
            )

            metadata[
                key.strip()
            ] = value.strip()

            if normalize_column(key) in {
                "numpeaks",
                "numberofpeaks"
            }:

                reading_peaks = True

            continue

        if reading_peaks:

            peak = parse_peak(line)

            if peak is not None:

                peaks.append(peak)

    flush()


# ======================================================================
# 15. PARSE ORIGINAL MASSBANK RECORDS
# ======================================================================

def parse_massbank_text(
    text,
    source_file
):

    metadata = {}
    peaks = []

    reading_peaks = False

    for line in text.splitlines():

        stripped = line.strip()

        if stripped == "//":

            break

        if stripped.startswith("PK$PEAK:"):

            reading_peaks = True

            continue

        if reading_peaks:

            peak = parse_peak(stripped)

            if peak is not None:

                peaks.append(peak)

            continue

        if ":" not in stripped:

            continue

        key, value = stripped.split(
            ":",
            1
        )

        value = value.strip()

        if key == "ACCESSION":

            metadata["accession"] = value

        elif key == "CH$SMILES":

            metadata["smiles"] = value

        elif key == "CH$IUPAC":

            metadata["inchi"] = value

        elif key == "CH$NAME":

            metadata.setdefault(
                "name",
                value
            )

        elif key == "CH$LINK":

            if value.startswith("INCHIKEY "):

                metadata["inchikey"] = (
                    value.split(maxsplit=1)[1]
                )

            elif value.startswith("DTXSID "):

                metadata["dtxsid"] = (
                    value.split(maxsplit=1)[1]
                )

        elif key in {
            "AC$MASS_SPECTROMETRY",
            "MS$FOCUSED_ION"
        }:

            parts = value.split(
                maxsplit=1
            )

            if len(parts) == 2:

                metadata[
                    parts[0]
                ] = parts[1]

        else:

            metadata[key] = value

    if peaks:

        register_spectrum(
            source_file,
            "MASSBANK",
            1,
            metadata,
            peaks,
            explicit_ms2=False
        )


# ======================================================================
# 16. PARSE ALL RECOVERED SPECTRAL FILES
# ======================================================================

for record in FILE_RECORDS:

    path = Path(record["path"])

    suffix = path.suffix.lower()

    before = len(SPECTRA)

    try:

        if suffix == ".ms":

            parse_sirius_ms(path)

        elif suffix == ".mgf":

            parse_mgf(path)

        elif suffix == ".msp":

            parse_msp(path)

        elif suffix == ".txt":

            with open(
                path,
                "r",
                errors="replace"
            ) as f:

                first_line = f.readline()

            if first_line.startswith(
                "ACCESSION:"
            ):

                parse_massbank_text(
                    read_text(path),
                    path
                )

        else:

            continue

        recovered = len(SPECTRA) - before

        if recovered:

            SPECTRAL_PARSE_RECORDS.append({
                "source_file": str(path),
                "source_format": suffix,
                "spectra_recovered": recovered
            })

    except Exception as e:

        error(
            "spectral_parsing",
            path,
            e
        )

local_spectrum_count = len(SPECTRA)

log(
    "Spectra recovered from original files: "
    + str(local_spectrum_count)
)

save_table(
    SPECTRAL_PARSE_RECORDS,
    "09_LOCAL_SPECTRAL_PARSING_SUMMARY.csv"
)

if SPECTRA:

    display(
        pd.DataFrame(SPECTRA)[[
            "source_format",
            "massbank_accession",
            "precursor_mz",
            "ion_mode",
            "valid_fragments",
            "ms2_verified"
        ]].head(20)
    )

# ======================================================================
# 17. SEARCH ORIGINAL VALIDATION METADATA
# ======================================================================

section("RECOVERING MASSBANK ACCESSION EVIDENCE")

# Recover accessions from validation metadata,
# original compound configuration files,
# source tables and original spectrum names.
#
# These are candidate identifiers until verified
# against an actual MassBank record.

for record in FILE_RECORDS:

    path = Path(record["path"])

    suffix = path.suffix.lower()

    if suffix not in {
        ".info",
        ".json",
        ".txt",
        ".ms",
        ".mgf",
        ".msp",
        ".csv",
        ".tsv"
    }:

        continue

    if path.stat().st_size > 100 * 1024**2:

        continue

    context = (
        str(path)
        + " "
        + record["origin"]
    ).lower()

    if not any(
        word in context
        for word in [
            "valid",
            "massbank",
            "spectra",
            "exampledata"
        ]
    ):

        continue

    # Scan only lines with relevant metadata
    # or lines containing an accession pattern.

    try:

        found = set(
            extract_accessions(path.name)
        )

        with open(
            path,
            "r",
            errors="replace"
        ) as f:

            for line in f:

                if not re.search(
                    r"accession|massbank|"
                    r"MSBNK-|"
                    r"\b[A-Z]{2,4}\d{5,8}\b",
                    line
                ):

                    continue

                found.update(
                    extract_accessions(line)
                )

        for accession in found:

            # Exclude common non-MassBank
            # chemical and database identifiers.

            if accession.startswith(
                (
                    "DTXSID",
                    "DTXCID",
                    "CHEBI",
                    "PUBCHEM"
                )
            ):

                continue

            ACCESSION_EVIDENCE.append({
                "accession": accession,
                "source_file": str(path),
                "source_row": None,
                "source_column": "",
                "inchikey": "",
                "dtxsid": "",
                "identifier_conflict": False,
                "evidence_type":
                    "VALIDATION_METADATA"
            })

    except Exception as e:

        error(
            "accession_search",
            path,
            e
        )

for spectrum in SPECTRA:

    if spectrum["massbank_accession"]:

        ACCESSION_EVIDENCE.append({
            "accession":
                spectrum["massbank_accession"],
            "source_file":
                spectrum["source_file"],
            "source_row":
                spectrum["spectrum_index"],
            "source_column":
                "spectral_metadata",
            "inchikey":
                spectrum["inchikey"],
            "dtxsid":
                spectrum["dtxsid"],
            "identifier_conflict":
                spectrum["identifier_conflict"],
            "evidence_type":
                "LOCAL_SPECTRUM"
        })

accession_df = pd.DataFrame(
    ACCESSION_EVIDENCE,
    columns=[
        "accession",
        "source_file",
        "source_row",
        "source_column",
        "inchikey",
        "dtxsid",
        "identifier_conflict",
        "evidence_type"
    ]
).drop_duplicates()

accession_df.to_csv(
    CODE_DIR
    / "10_ORIGINAL_MASSBANK_ACCESSION_EVIDENCE.csv",
    index=False
)

all_accessions = sorted(
    accession_df["accession"]
    .dropna()
    .unique()
)

log(
    "Unique candidate MassBank accessions: "
    + str(len(all_accessions))
)

# ======================================================================
# 18. RETRIEVE MISSING MASSBANK RECORDS
# ======================================================================

section("RETRIEVING MISSING MASSBANK RECORDS")

# First attempt the public MassBank record
# service. If it fails, attempt to locate the
# corresponding record in the official GitHub
# repository using its recursive file index.
#
# Downloaded content must be a valid MassBank
# text record containing the requested accession.

GITHUB_REPO = "MassBank/MassBank-data"

GITHUB_API = (
    "https://api.github.com/repos/"
    + GITHUB_REPO
)

THREAD_LOCAL = threading.local()

GITHUB_FILE_INDEX = defaultdict(list)

DOWNLOAD_RECORDS = []


def get_session():

    if not hasattr(
        THREAD_LOCAL,
        "session"
    ):

        THREAD_LOCAL.session = requests.Session()

        THREAD_LOCAL.session.headers.update({
            "User-Agent":
                "Academic-MS2Tox-data-recovery"
        })

    return THREAD_LOCAL.session


def load_github_file_index():

    try:

        response = requests.get(
            GITHUB_API,
            timeout=REQUEST_TIMEOUT
        )

        response.raise_for_status()

        branch = response.json()[
            "default_branch"
        ]

        response = requests.get(
            GITHUB_API
            + "/git/trees/"
            + branch,
            params={"recursive": "1"},
            timeout=90
        )

        response.raise_for_status()

        tree = response.json()

        save_json(
            {
                "branch": branch,
                "truncated":
                    tree.get("truncated"),
                "tree_sha":
                    tree.get("sha")
            },
            CODE_DIR
            / "11_MASSBANK_GITHUB_INDEX_METADATA.json"
        )

        for item in tree.get(
            "tree",
            []
        ):

            if item.get("type") != "blob":

                continue

            path = item["path"]

            if not path.lower().endswith(
                ".txt"
            ):

                continue

            stem = Path(path).stem

            url = (
                "https://raw.githubusercontent.com/"
                + GITHUB_REPO
                + "/"
                + branch
                + "/"
                + path
            )

            GITHUB_FILE_INDEX[
                stem
            ].append(url)

            # Support historical accessions
            # contained in newer MSBNK names.

            if stem.startswith("MSBNK-"):

                legacy = stem.rsplit(
                    "-",
                    1
                )[-1]

                GITHUB_FILE_INDEX[
                    legacy
                ].append(url)

        log(
            "MassBank GitHub index keys: "
            + str(len(GITHUB_FILE_INDEX))
        )

        if tree.get("truncated"):

            log(
                "WARNING: GitHub tree index "
                "is truncated."
            )

    except Exception as e:

        error(
            "MassBank_GitHub_index",
            GITHUB_API,
            e
        )


def accession_equivalent(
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


def validate_massbank_record(
    text,
    requested
):

    accession_match = re.search(
        r"^ACCESSION:\s*(\S+)",
        text,
        flags=re.MULTILINE
    )

    if accession_match is None:

        return False, ""

    returned = accession_match.group(1)

    if not accession_equivalent(
        requested,
        returned
    ):

        return False, returned

    if "PK$PEAK:" not in text:

        return False, returned

    if "PK$NUM_PEAK:" not in text:

        return False, returned

    return True, returned


def download_massbank_record(accession):

    safe_name = re.sub(
        r"[^A-Za-z0-9_.-]",
        "_",
        accession
    )

    destination = (
        DOWNLOAD_CACHE
        / f"{safe_name}.txt"
    )

    if destination.is_file():

        text = read_text(destination)

        valid, returned = (
            validate_massbank_record(
                text,
                accession
            )
        )

        if valid:

            return {
                "requested_accession": accession,
                "returned_accession": returned,
                "status": "CACHED_VERIFIED",
                "file": str(destination),
                "url": "",
                "sha256": sha256_file(
                    destination
                )
            }

    urls = list(dict.fromkeys(
        GITHUB_FILE_INDEX.get(
            accession,
            []
        )
        + [
            (
                "https://massbank.eu/MassBank/"
                "RecordDisplay?id="
                + accession
                + "&format=txt"
            )
        ]
    ))

    messages = []

    for url in urls:

        try:

            response = get_session().get(
                url,
                timeout=REQUEST_TIMEOUT
            )

            if response.status_code != 200:

                messages.append(
                    f"HTTP {response.status_code}"
                )

                continue

            text = response.text

            valid, returned = (
                validate_massbank_record(
                    text,
                    accession
                )
            )

            if not valid:

                messages.append(
                    "Invalid record or "
                    "accession mismatch"
                )

                continue

            temporary = destination.with_suffix(
                ".partial"
            )

            temporary.write_text(
                text,
                encoding="utf-8"
            )

            temporary.replace(destination)

            return {
                "requested_accession": accession,
                "returned_accession": returned,
                "status": "DOWNLOADED_VERIFIED",
                "file": str(destination),
                "url": url,
                "sha256": sha256_file(
                    destination
                )
            }

        except Exception as e:

            messages.append(str(e))

    return {
        "requested_accession": accession,
        "returned_accession": "",
        "status": "NOT_RECOVERED",
        "file": "",
        "url": "",
        "error": "; ".join(messages)
    }


local_accessions = {
    spectrum["massbank_accession"]
    for spectrum in SPECTRA
    if spectrum["massbank_accession"]
    and spectrum["ms2_verified"]
}

missing_accessions = [
    accession
    for accession in all_accessions
    if not any(
        accession_equivalent(
            accession,
            local
        )
        for local in local_accessions
    )
]

log(
    f"Accessions with local MS2 spectra: "
    f"{len(local_accessions):,}"
)

log(
    f"Candidate accessions requiring retrieval: "
    f"{len(missing_accessions):,}"
)

if (
    DOWNLOAD_MISSING_MASSBANK
    and missing_accessions
):

    load_github_file_index()

    # Only attempt accessions that appear in
    # the official index or have explicit
    # MassBank-style metadata evidence.

    strong_accessions = set(
        accession_df.loc[
            accession_df[
                "evidence_type"
            ].isin([
                "ORIGINAL_TABLE",
                "LOCAL_SPECTRUM"
            ]),
            "accession"
        ]
    )

    retrieval_candidates = [
        accession
        for accession in missing_accessions
        if (
            accession in GITHUB_FILE_INDEX
            or accession.startswith("MSBNK-")
            or accession in strong_accessions
        )
    ]

    deferred_accessions = sorted(
        set(missing_accessions)
        - set(retrieval_candidates)
    )

    save_table(
        [
            {"accession": accession}
            for accession in deferred_accessions
        ],
        "12_UNVERIFIED_ACCESSIONS_DEFERRED.csv"
    )

    log(
        f"Retrieval candidates: "
        f"{len(retrieval_candidates):,}"
    )

    log(
        f"Weak accession candidates deferred: "
        f"{len(deferred_accessions):,}"
    )

    with ThreadPoolExecutor(
        max_workers=MAX_DOWNLOAD_WORKERS
    ) as executor:

        futures = {
            executor.submit(
                download_massbank_record,
                accession
            ): accession
            for accession in retrieval_candidates
        }

        for index, future in enumerate(
            as_completed(futures),
            start=1
        ):

            accession = futures[future]

            try:

                result = future.result()

                DOWNLOAD_RECORDS.append(
                    result
                )

                if result["status"] in {
                    "DOWNLOADED_VERIFIED",
                    "CACHED_VERIFIED"
                }:

                    path = Path(
                        result["file"]
                    )

                    parse_massbank_text(
                        read_text(path),
                        path
                    )

            except Exception as e:

                error(
                    "MassBank_download",
                    accession,
                    e
                )

            if (
                index % 25 == 0
                or index == len(futures)
            ):

                log(
                    f"MassBank retrieval: "
                    f"{index}/{len(futures)}"
                )

download_df = save_table(
    DOWNLOAD_RECORDS,
    "13_MASSBANK_DOWNLOAD_RESULTS.csv"
)

if len(download_df):

    display(
        download_df["status"]
        .value_counts()
        .rename_axis("status")
        .reset_index(name="records")
    )

# ======================================================================
# 19. VERIFY AND DEDUPLICATE SPECTRAL RECORDS
# ======================================================================

section("VERIFYING RECOVERED SPECTRAL RECORDS")

spectra_df = pd.DataFrame(
    SPECTRA
)

if not len(spectra_df):

    spectra_df = pd.DataFrame(
        columns=[
            "spectrum_id",
            "source_file",
            "source_format",
            "massbank_accession",
            "inchikey",
            "dtxsid",
            "identifier_conflict",
            "precursor_mz",
            "adduct",
            "ion_mode",
            "ms2_verified",
            "valid_fragments",
            "peak_sha256"
        ]
    )

# Do not deduplicate different spectra merely
# because they correspond to the same chemical.
#
# Exact peak duplicates with consistent chemical
# identity and precursor metadata are flagged.

spectra_df["duplicate_peak_record"] = (
    spectra_df.duplicated(
        subset=[
            "peak_sha256",
            "inchikey",
            "precursor_mz",
            "ion_mode",
            "adduct"
        ],
        keep="first"
    )
)

spectra_df["spectral_quality_pass"] = (
    spectra_df["ms2_verified"].eq(True)
    & spectra_df[
        "valid_fragments"
    ].ge(MIN_VALID_FRAGMENTS)
    & ~spectra_df[
        "duplicate_peak_record"
    ]
)

spectra_df.to_csv(
    SPECTRAL_OUTPUT
    / "ALL_RECOVERED_SPECTRAL_METADATA.csv",
    index=False
)

eligible_spectra = spectra_df[
    spectra_df["spectral_quality_pass"]
].copy()

log(
    f"Total recovered spectra: "
    f"{len(spectra_df):,}"
)

log(
    f"Explicitly verified MS/MS spectra: "
    f"{spectra_df['ms2_verified'].sum():,}"
)

log(
    f"Exact duplicate peak records: "
    f"{spectra_df['duplicate_peak_record'].sum():,}"
)

log(
    f"Preliminarily eligible spectra: "
    f"{len(eligible_spectra):,}"
)

# ======================================================================
# 20. BUILD ACCESSION-TO-CHEMICAL CROSSWALK
# ======================================================================

section("LINKING MASSBANK ACCESSIONS TO CHEMICALS")

ACCESSION_TO_KEYS = defaultdict(set)

ACCESSION_TO_DTXSIDS = defaultdict(set)

for row in accession_df.itertuples():

    if row.identifier_conflict:

        continue

    if row.inchikey:

        ACCESSION_TO_KEYS[
            row.accession
        ].add(row.inchikey)

    if row.dtxsid:

        ACCESSION_TO_DTXSIDS[
            row.accession
        ].add(row.dtxsid)

for row in spectra_df.itertuples():

    if row.identifier_conflict:

        continue

    accession = row.massbank_accession

    if not accession:

        continue

    aliases = [accession]

    if accession.startswith("MSBNK-"):

        aliases.append(
            accession.rsplit("-", 1)[-1]
        )

    for alias in aliases:

        if row.inchikey:

            ACCESSION_TO_KEYS[
                alias
            ].add(row.inchikey)

        if row.dtxsid:

            ACCESSION_TO_DTXSIDS[
                alias
            ].add(row.dtxsid)

accession_crosswalk = []

for accession in sorted(
    set(ACCESSION_TO_KEYS)
    | set(ACCESSION_TO_DTXSIDS)
):

    keys = ACCESSION_TO_KEYS[accession]

    dtxsids = ACCESSION_TO_DTXSIDS[accession]

    accession_crosswalk.append({
        "accession": accession,
        "inchikeys": ";".join(sorted(keys)),
        "dtxsids": ";".join(sorted(dtxsids)),
        "unique_inchikeys": len(keys),
        "unique_dtxsids": len(dtxsids),
        "unambiguous":
            len(keys) <= 1
            and len(dtxsids) <= 1
    })

save_table(
    accession_crosswalk,
    "14_ACCESSION_CHEMICAL_CROSSWALK.csv"
)

# ======================================================================
# 21. PREPARE TOXICITY MATCHING INDEX
# ======================================================================

section("PREPARING TOXICITY MATCHING INDEX")

TOX_BY_KEY = defaultdict(list)

TOX_BY_DTXSID = defaultdict(list)

TOX_BY_CONNECTIVITY = defaultdict(list)

if len(tox_df):

    for index, row in tox_df.iterrows():

        if row["identifier_conflict"]:

            continue

        key = row["inchikey"]

        dtxsid = row["dtxsid"]

        # Resolve missing full InChIKey only
        # when the original DTXSID crosswalk
        # has exactly one possible structure.

        if not key and dtxsid:

            keys = DTXSID_TO_KEYS.get(
                dtxsid,
                set()
            )

            if len(keys) == 1:

                key = next(iter(keys))

                tox_df.at[
                    index,
                    "inchikey"
                ] = key

        if key:

            TOX_BY_KEY[key].append(index)

            TOX_BY_CONNECTIVITY[
                key.split("-")[0]
            ].append(index)

        if dtxsid:

            TOX_BY_DTXSID[
                dtxsid
            ].append(index)

log(
    f"Unique full InChIKeys with candidate "
    f"toxicity labels: {len(TOX_BY_KEY):,}"
)

log(
    f"Unique DTXSIDs with candidate "
    f"toxicity labels: {len(TOX_BY_DTXSID):,}"
)

# ======================================================================
# 22. MATCH SPECTRA TO TOXICITY LABELS
# ======================================================================

section("MATCHING EXPERIMENTAL SPECTRA TO TOXICITY")

MATCH_RECORDS = []

UNMATCHED_RECORDS = []

CONNECTIVITY_CANDIDATES = []

for spectrum in eligible_spectra.itertuples():

    spectrum_id = spectrum.spectrum_id

    key = clean_value(
        spectrum.inchikey
    )

    dtxsid = clean_value(
        spectrum.dtxsid
    )

    accession = clean_value(
        spectrum.massbank_accession
    )

    identity_sources = []

    if spectrum.identifier_conflict:

        UNMATCHED_RECORDS.append({
            "spectrum_id": spectrum_id,
            "accession": accession,
            "reason":
                "CONFLICTING_STRUCTURE_IDENTIFIERS"
        })

        continue

    if key:

        identity_sources.append(
            "SPECTRUM_FULL_INCHIKEY"
        )

    if dtxsid:

        identity_sources.append(
            "SPECTRUM_DTXSID"
        )

    # Recover missing chemical identity from
    # an unambiguous accession crosswalk.

    if accession:

        aliases = [accession]

        if accession.startswith("MSBNK-"):

            aliases.append(
                accession.rsplit("-", 1)[-1]
            )

        accession_keys = set()

        accession_dtxsids = set()

        for alias in aliases:

            accession_keys.update(
                ACCESSION_TO_KEYS.get(
                    alias,
                    set()
                )
            )

            accession_dtxsids.update(
                ACCESSION_TO_DTXSIDS.get(
                    alias,
                    set()
                )
            )

        if (
            len(accession_keys) > 1
            or len(accession_dtxsids) > 1
        ):

            UNMATCHED_RECORDS.append({
                "spectrum_id": spectrum_id,
                "accession": accession,
                "reason":
                    "AMBIGUOUS_ACCESSION_CROSSWALK"
            })

            continue

        if (
            key
            and accession_keys
            and key not in accession_keys
        ):

            UNMATCHED_RECORDS.append({
                "spectrum_id": spectrum_id,
                "accession": accession,
                "reason":
                    "ACCESSION_STRUCTURE_CONFLICT"
            })

            continue

        if (
            dtxsid
            and accession_dtxsids
            and dtxsid not in accession_dtxsids
        ):

            UNMATCHED_RECORDS.append({
                "spectrum_id": spectrum_id,
                "accession": accession,
                "reason":
                    "ACCESSION_DTXSID_CONFLICT"
            })

            continue

        if not key and len(accession_keys) == 1:

            key = next(iter(accession_keys))

            identity_sources.append(
                "ACCESSION_CROSSWALK"
            )

        if (
            not dtxsid
            and len(accession_dtxsids) == 1
        ):

            dtxsid = next(
                iter(accession_dtxsids)
            )

            identity_sources.append(
                "ACCESSION_DTXSID_CROSSWALK"
            )

    # Verify consistency between the two
    # available chemical identifier systems.

    if dtxsid:

        known_keys = DTXSID_TO_KEYS.get(
            dtxsid,
            set()
        )

        if len(known_keys) > 1:

            UNMATCHED_RECORDS.append({
                "spectrum_id": spectrum_id,
                "accession": accession,
                "reason":
                    "AMBIGUOUS_DTXSID_STRUCTURE"
            })

            continue

        if (
            key
            and known_keys
            and key not in known_keys
        ):

            UNMATCHED_RECORDS.append({
                "spectrum_id": spectrum_id,
                "accession": accession,
                "reason":
                    "DTXSID_INCHIKEY_CONFLICT"
            })

            continue

        if not key and len(known_keys) == 1:

            key = next(iter(known_keys))

            identity_sources.append(
                "DTXSID_STRUCTURE_CROSSWALK"
            )

    key_matches = set(
        TOX_BY_KEY.get(
            key,
            []
        )
    ) if key else set()

    dtxsid_matches = set(
        TOX_BY_DTXSID.get(
            dtxsid,
            []
        )
    ) if dtxsid else set()

    matched_indices = set()

    match_method = ""

    if key_matches and dtxsid_matches:

        matched_indices = (
            key_matches
            & dtxsid_matches
        )

        match_method = (
            "FULL_INCHIKEY_AND_DTXSID"
        )

        if not matched_indices:

            UNMATCHED_RECORDS.append({
                "spectrum_id": spectrum_id,
                "accession": accession,
                "reason":
                    "TOXICITY_IDENTIFIER_DISAGREEMENT"
            })

            continue

    elif key_matches:

        matched_indices = key_matches

        match_method = "FULL_INCHIKEY"

    elif dtxsid_matches:

        matched_indices = dtxsid_matches

        match_method = "DTXSID"

    # Connectivity-only matches are reported
    # separately and not accepted automatically.

    if not matched_indices:

        if key:

            connectivity = key.split("-")[0]

            weak_matches = (
                TOX_BY_CONNECTIVITY.get(
                    connectivity,
                    []
                )
            )

            for index in weak_matches:

                candidate = tox_df.loc[index]

                CONNECTIVITY_CANDIDATES.append({
                    "spectrum_id": spectrum_id,
                    "massbank_accession": accession,
                    "spectral_inchikey": key,
                    "toxicity_inchikey":
                        candidate["inchikey"],
                    "toxicity_record_id":
                        candidate[
                            "toxicity_record_id"
                        ],
                    "endpoint_candidate":
                        candidate[
                            "endpoint_candidate"
                        ],
                    "status":
                        "CONNECTIVITY_ONLY_REVIEW"
                })

        UNMATCHED_RECORDS.append({
            "spectrum_id": spectrum_id,
            "accession": accession,
            "inchikey": key,
            "dtxsid": dtxsid,
            "reason":
                "NO_STRICT_TOXICITY_MATCH"
        })

        continue

    accepted = 0

    for index in sorted(matched_indices):

        target = tox_df.loc[index]

        # Reject conflicting full structures
        # even if another identifier agrees.

        if (
            key
            and target["inchikey"]
            and key != target["inchikey"]
        ):

            continue

        if (
            dtxsid
            and target["dtxsid"]
            and dtxsid != target["dtxsid"]
        ):

            continue

        resolved_key = (
            key or target["inchikey"]
        )

        resolved_dtxsid = (
            dtxsid or target["dtxsid"]
        )

        chemical_group = (
            resolved_key
            or resolved_dtxsid
        )

        MATCH_RECORDS.append({
            "spectrum_id": spectrum_id,
            "massbank_accession": accession,
            "chemical_group_id":
                chemical_group,
            "inchikey": resolved_key,
            "dtxsid": resolved_dtxsid,
            "smiles": target["smiles"],
            "chemical_name":
                target["chemical_name"],
            "endpoint_candidate":
                target["endpoint_candidate"],
            "target_column":
                target["target_column"],
            "target_value_raw":
                target["target_value_raw"],
            "target_value_numeric":
                target["target_value_numeric"],
            "unit_metadata":
                target["unit_metadata"],
            "endpoint_metadata":
                target["endpoint_metadata"],
            "original_split_metadata":
                target["split_metadata"],
            "toxicity_record_id":
                target["toxicity_record_id"],
            "toxicity_source_file":
                target["source_file"],
            "toxicity_source_row":
                target["source_row"],
            "spectral_source_file":
                spectrum.source_file,
            "precursor_mz":
                spectrum.precursor_mz,
            "ion_mode":
                spectrum.ion_mode,
            "adduct":
                spectrum.adduct,
            "valid_fragments":
                spectrum.valid_fragments,
            "match_method": match_method,
            "identity_sources":
                ";".join(identity_sources),
            "identifier_match_accepted": True,
            "experimental_target_verified":
                False,
            "endpoint_verified": False,
            "target_units_verified": False,
            "ready_for_training": False
        })

        accepted += 1

    if accepted == 0:

        UNMATCHED_RECORDS.append({
            "spectrum_id": spectrum_id,
            "accession": accession,
            "reason":
                "ALL_CANDIDATE_MATCHES_CONFLICT"
        })

matched_df = pd.DataFrame(
    MATCH_RECORDS
)

unmatched_df = pd.DataFrame(
    UNMATCHED_RECORDS
)

connectivity_df = pd.DataFrame(
    CONNECTIVITY_CANDIDATES
)

matched_df.to_csv(
    PAIRED_OUTPUT
    / "PAIRED_MS2_TOXICITY_CANDIDATES.csv",
    index=False
)

save_table(
    unmatched_df,
    "15_UNMATCHED_SPECTRA.csv"
)

save_table(
    connectivity_df,
    "16_CONNECTIVITY_ONLY_MATCH_CANDIDATES.csv"
)

log(
    f"Strict identifier-matched "
    f"spectrum-toxicity records: "
    f"{len(matched_df):,}"
)

log(
    f"Unmatched eligible spectra: "
    f"{len(unmatched_df):,}"
)

log(
    f"Connectivity-only candidate matches: "
    f"{len(connectivity_df):,}"
)

# ======================================================================
# 23. INSPECT MATCHED TOXICITY LABEL CONFLICTS
# ======================================================================

section("CHECKING MATCHED TOXICITY LABEL CONSISTENCY")

LABEL_CONFLICT_RECORDS = []

if len(matched_df):

    for group, subset in matched_df.groupby(
        [
            "chemical_group_id",
            "endpoint_candidate"
        ],
        dropna=False
    ):

        unique_values = sorted(
            subset[
                "target_value_numeric"
            ].dropna().unique()
        )

        if len(unique_values) > 1:

            LABEL_CONFLICT_RECORDS.append({
                "chemical_group_id": group[0],
                "endpoint_candidate": group[1],
                "unique_numeric_values":
                    len(unique_values),
                "minimum_value":
                    min(unique_values),
                "maximum_value":
                    max(unique_values),
                "original_values":
                    json.dumps(
                        [
                            float(value)
                            for value in unique_values
                        ]
                    ),
                "target_columns":
                    ";".join(
                        sorted(
                            subset[
                                "target_column"
                            ].unique()
                        )
                    ),
                "source_files":
                    ";".join(
                        sorted(
                            subset[
                                "toxicity_source_file"
                            ].unique()
                        )
                    ),
                "resolution":
                    "REVIEW_REQUIRED"
            })

conflict_df = save_table(
    LABEL_CONFLICT_RECORDS,
    "17_TOXICITY_LABEL_CONFLICTS.csv"
)

log(
    f"Chemical-endpoint groups with multiple "
    f"numeric target values: {len(conflict_df):,}"
)

# Multiple values may represent different
# experimental conditions or transformations.
# They are not automatically averaged.

# ======================================================================
# 24. CALCULATE ENDPOINT-SPECIFIC DATA AVAILABILITY
# ======================================================================

section("ENDPOINT-SPECIFIC PAIRED DATA AVAILABILITY")

EXPECTED_ENDPOINTS = [
    "FISH_STATIC_LC50",
    "FISH_FLOW_THROUGH_LC50",
    "WATER_FLEA_LC50",
    "WATER_FLEA_EC50",
    "ALGAE_EC50",
    "UNRESOLVED_ENDPOINT"
]

endpoint_records = []

for endpoint in EXPECTED_ENDPOINTS:

    if len(matched_df):

        subset = matched_df[
            matched_df[
                "endpoint_candidate"
            ].eq(endpoint)
        ]

    else:

        subset = pd.DataFrame()

    if len(subset):

        unique_spectra = subset[
            "spectrum_id"
        ].nunique()

        unique_chemicals = subset[
            "chemical_group_id"
        ].nunique()

        unique_toxicity_records = subset[
            "toxicity_record_id"
        ].nunique()

        positive_spectra = subset.loc[
            subset["ion_mode"].eq(
                "POSITIVE"
            ),
            "spectrum_id"
        ].nunique()

        negative_spectra = subset.loc[
            subset["ion_mode"].eq(
                "NEGATIVE"
            ),
            "spectrum_id"
        ].nunique()

        unknown_mode_spectra = subset.loc[
            subset["ion_mode"].eq(
                "UNKNOWN"
            ),
            "spectrum_id"
        ].nunique()

        median_fragments = (
            subset.drop_duplicates(
                "spectrum_id"
            )["valid_fragments"].median()
        )

        # Count conservative chemical groups
        # by connectivity to avoid overstating
        # independent structural diversity.

        connectivity_groups = set()

        for row in subset.itertuples():

            if row.inchikey:

                connectivity_groups.add(
                    row.inchikey.split("-")[0]
                )

            else:

                connectivity_groups.add(
                    row.chemical_group_id
                )

        unique_connectivity = len(
            connectivity_groups
        )

    else:

        unique_spectra = 0
        unique_chemicals = 0
        unique_toxicity_records = 0
        positive_spectra = 0
        negative_spectra = 0
        unknown_mode_spectra = 0
        median_fragments = None
        unique_connectivity = 0

    endpoint_records.append({
        "endpoint_candidate": endpoint,
        "paired_records": len(subset),
        "unique_spectra": unique_spectra,
        "unique_chemical_identifiers":
            unique_chemicals,
        "unique_connectivity_groups":
            unique_connectivity,
        "unique_original_toxicity_records":
            unique_toxicity_records,
        "positive_mode_spectra":
            positive_spectra,
        "negative_mode_spectra":
            negative_spectra,
        "unknown_mode_spectra":
            unknown_mode_spectra,
        "median_valid_fragments":
            median_fragments,
        "target_semantics_verified": False,
        "ready_for_training": False
    })

endpoint_df = save_table(
    endpoint_records,
    "18_ENDPOINT_PAIRED_DATA_AVAILABILITY.csv"
)

display(endpoint_df)

# ======================================================================
# 25. SAVE ACTUAL EXPERIMENTAL PEAK LISTS
# ======================================================================

section("SAVING EXPERIMENTAL MS/MS PEAK LISTS")

# Store variable-length spectra using a flat
# peak array and offsets.
#
# No peak binning, intensity normalization
# or spectral embeddings are generated.

spectrum_ids = []

offsets = [0]

all_mz = []
all_intensity = []

for row in eligible_spectra.itertuples():

    spectrum_id = row.spectrum_id

    peaks = SPECTRUM_PEAKS.get(
        spectrum_id
    )

    if peaks is None:

        continue

    spectrum_ids.append(
        spectrum_id
    )

    all_mz.extend(
        peaks[:, 0]
    )

    all_intensity.extend(
        peaks[:, 1]
    )

    offsets.append(
        len(all_mz)
    )

npz_path = (
    SPECTRAL_OUTPUT
    / "RECOVERED_EXPERIMENTAL_MS2_PEAKS.npz"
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
        all_mz,
        dtype=np.float64
    ),

    intensity=np.asarray(
        all_intensity,
        dtype=np.float64
    )
)

# Verify saved peak arrays.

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
    f"Spectra saved to NPZ: "
    f"{len(spectrum_ids):,}"
)

log(
    f"Total fragment peaks saved: "
    f"{len(all_mz):,}"
)

# ======================================================================
# 26. EXPORT PAIRED SPECTRA AS MGF
# ======================================================================

section("EXPORTING PAIRED EXPERIMENTAL SPECTRA")

paired_spectrum_ids = (
    set(matched_df["spectrum_id"])
    if len(matched_df)
    else set()
)

paired_metadata = eligible_spectra[
    eligible_spectra["spectrum_id"].isin(
        paired_spectrum_ids
    )
].copy()

paired_mgf = (
    PAIRED_OUTPUT
    / "PAIRED_EXPERIMENTAL_MS2_SPECTRA.mgf"
)

with open(
    paired_mgf,
    "w",
    encoding="utf-8"
) as f:

    for row in paired_metadata.itertuples():

        peaks = SPECTRUM_PEAKS[
            row.spectrum_id
        ]

        f.write("BEGIN IONS\n")

        f.write(
            f"TITLE={row.spectrum_id}\n"
        )

        f.write(
            f"FEATURE_ID={row.spectrum_id}\n"
        )

        f.write("MSLEVEL=2\n")

        if pd.notna(row.precursor_mz):

            f.write(
                f"PEPMASS={row.precursor_mz}\n"
            )

        if row.massbank_accession:

            f.write(
                "MASSBANK_ACCESSION="
                + row.massbank_accession
                + "\n"
            )

        if row.inchikey:

            f.write(
                f"INCHIKEY={row.inchikey}\n"
            )

        if row.adduct:

            f.write(
                f"ADDUCT={row.adduct}\n"
            )

        if row.ion_mode != "UNKNOWN":

            f.write(
                f"IONMODE={row.ion_mode}\n"
            )

        for mz, intensity in peaks:

            f.write(
                f"{mz:.10g} "
                f"{intensity:.10g}\n"
            )

        f.write("END IONS\n\n")

paired_metadata.to_csv(
    PAIRED_OUTPUT
    / "PAIRED_SPECTRAL_METADATA.csv",
    index=False
)

log(
    f"Unique paired spectra exported: "
    f"{len(paired_metadata):,}"
)

# ======================================================================
# 27. RECOVER ORIGINAL TARGET DEFINITION EVIDENCE
# ======================================================================

section("RECOVERING ORIGINAL TARGET DEFINITIONS")

# The experimental target units and original
# transformations must be verified from the
# authors' source code before model training.

SOURCE_EVIDENCE = []

SOURCE_PATTERN = re.compile(
    r"aver_toxval|toxval|"
    r"LC50|EC50|"
    r"log10|log2|"
    r"molar|millimol|"
    r"mg/L|mmol|"
    r"split_first|"
    r"validation|MassBank|"
    r"SMILES_Desalted",
    re.IGNORECASE
)

for record in FILE_RECORDS:

    path = Path(record["path"])

    if path.suffix.lower() not in {
        ".r",
        ".rmd"
    }:

        continue

    try:

        lines = read_text(path).splitlines()

        selected_lines = set()

        for index, line in enumerate(lines):

            if SOURCE_PATTERN.search(line):

                selected_lines.update(
                    range(
                        max(0, index - 3),
                        min(
                            len(lines),
                            index + 4
                        )
                    )
                )

        for index in sorted(selected_lines):

            SOURCE_EVIDENCE.append({
                "source_file": str(path),
                "line_number": index + 1,
                "source_line": lines[index]
            })

    except Exception as e:

        error(
            "target_definition_source",
            path,
            e
        )

source_df = save_table(
    SOURCE_EVIDENCE,
    "19_ORIGINAL_TARGET_DEFINITION_EVIDENCE.csv"
)

log(
    f"Original source-code evidence lines: "
    f"{len(source_df):,}"
)

# ======================================================================
# 28. SAVE COMPACT DATASET FOR REVIEW
# ======================================================================

section("PREPARING MATCHED DATASET REVIEW")

if len(matched_df):

    review_columns = [
        "chemical_group_id",
        "massbank_accession",
        "endpoint_candidate",
        "target_column",
        "target_value_numeric",
        "unit_metadata",
        "ion_mode",
        "valid_fragments",
        "match_method",
        "toxicity_source_file"
    ]

    display(
        matched_df[
            review_columns
        ].head(30)
    )

    source_summary = (
        matched_df.groupby(
            [
                "endpoint_candidate",
                "target_column",
                "toxicity_source_file"
            ],
            dropna=False
        )
        .agg(
            paired_records=(
                "spectrum_id",
                "size"
            ),
            unique_spectra=(
                "spectrum_id",
                "nunique"
            ),
            unique_chemicals=(
                "chemical_group_id",
                "nunique"
            )
        )
        .reset_index()
    )

else:

    source_summary = pd.DataFrame()

save_table(
    source_summary,
    "20_MATCHED_TOXICITY_SOURCE_SUMMARY.csv"
)

display(source_summary)

# ======================================================================
# 29. PRELIMINARY DIRECT SPECTRAL MODELING ASSESSMENT
# ======================================================================

section("DIRECT SPECTRAL MODELING FEASIBILITY")

# These categories are descriptive screening
# heuristics, not validated sample-size rules.

feasibility_records = []

for row in endpoint_df.itertuples():

    n = row.unique_connectivity_groups

    if n == 0:

        category = "NO_PAIRED_DATA"

    elif n < 100:

        category = "VERY_LIMITED_DATA"

    elif n < 300:

        category = "SMALL_DATASET"

    elif n < 1000:

        category = "MODERATE_DATASET"

    else:

        category = "LARGER_DATASET"

    feasibility_records.append({
        "endpoint_candidate":
            row.endpoint_candidate,
        "unique_chemical_groups": n,
        "unique_spectra":
            row.unique_spectra,
        "preliminary_size_category":
            category,
        "requires_target_verification": True,
        "requires_grouped_data_splits": True,
        "requires_independent_validation": True,
        "direct_spectral_model_validated": False
    })

feasibility_df = save_table(
    feasibility_records,
    "21_DIRECT_SPECTRAL_MODELING_FEASIBILITY.csv"
)

display(feasibility_df)

# ======================================================================
# 30. SAVE ERRORS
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
    "22_CODE_02_ERRORS_AND_WARNINGS.csv"
)

# ======================================================================
# 31. FINAL SUMMARY
# ======================================================================

section("CODE 2 FINAL SUMMARY")

summary = {
    "run_id": RUN_ID,

    "original_source_directories":
        len(SOURCE_ROOTS),

    "unique_original_and_extracted_files":
        len(FILE_RECORDS),

    "archives_successfully_extracted":
        len(ARCHIVE_RECORDS),

    "original_tables_inspected":
        len(table_df),

    "candidate_toxicity_records":
        len(tox_df),

    "unique_toxicity_full_inchikeys":
        len(TOX_BY_KEY),

    "unique_toxicity_dtxsids":
        len(TOX_BY_DTXSID),

    "local_spectra_recovered":
        local_spectrum_count,

    "candidate_massbank_accessions":
        len(all_accessions),

    "massbank_records_downloaded":
        int(
            download_df["status"].eq(
                "DOWNLOADED_VERIFIED"
            ).sum()
        )
        if len(download_df)
        else 0,

    "massbank_records_recovered_from_cache":
        int(
            download_df["status"].eq(
                "CACHED_VERIFIED"
            ).sum()
        )
        if len(download_df)
        else 0,

    "massbank_records_not_recovered":
        int(
            download_df["status"].eq(
                "NOT_RECOVERED"
            ).sum()
        )
        if len(download_df)
        else 0,

    "total_spectral_records":
        len(spectra_df),

    "explicit_ms2_spectra":
        int(
            spectra_df["ms2_verified"].sum()
        ),

    "duplicate_peak_records":
        int(
            spectra_df[
                "duplicate_peak_record"
            ].sum()
        ),

    "eligible_ms2_spectra":
        len(eligible_spectra),

    "strict_identifier_matched_records":
        len(matched_df),

    "unique_paired_spectra":
        len(paired_spectrum_ids),

    "unique_paired_chemical_identifiers":
        int(
            matched_df[
                "chemical_group_id"
            ].nunique()
        )
        if len(matched_df)
        else 0,

    "unmatched_eligible_spectra":
        len(unmatched_df),

    "connectivity_only_candidate_matches":
        len(connectivity_df),

    "chemical_endpoint_label_conflicts":
        len(conflict_df),

    "total_fragment_peaks_saved":
        len(all_mz),

    "original_target_definition_evidence_lines":
        len(source_df),

    "experimental_target_semantics_verified":
        False,

    "target_units_verified":
        False,

    "original_validation_membership_verified":
        False,

    "toxicity_values_transformed":
        False,

    "toxicity_values_averaged":
        False,

    "models_trained":
        False,

    "sirius_fingerprints_generated":
        False,

    "ready_for_model_training":
        False,

    "warnings_or_errors":
        len(ERRORS),

    "elapsed_minutes":
        round(
            (time.time() - START_TIME) / 60,
            2
        ),

    "final_status": (
        "PAIRED_CANDIDATES_RECOVERED_REVIEW_REQUIRED"
        if len(matched_df)
        else
        "NO_STRICT_PAIRED_DATA_RECOVERED"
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
    "23_FINAL_CODE_02_SUMMARY.csv"
)

save_json(
    summary,
    CODE_DIR
    / "23_FINAL_CODE_02_SUMMARY.json"
)

# ======================================================================
# 32. SAVE CONFIGURATION FOR THE NEXT CODE
# ======================================================================

configuration = {
    "run_id": RUN_ID,

    "study_directory": str(STUDY_DIR),

    "development_directory": str(ROOT),

    "code_02_output_directory": str(CODE_DIR),

    "toxicity_output_directory":
        str(TOXICITY_OUTPUT),

    "spectral_output_directory":
        str(SPECTRAL_OUTPUT),

    "paired_output_directory":
        str(PAIRED_OUTPUT),

    "original_toxicity_candidates": str(
        TOXICITY_OUTPUT
        / "ALL_ORIGINAL_TOXICITY_CANDIDATES.csv"
    ),

    "original_chemical_identifiers": str(
        TOXICITY_OUTPUT
        / "ALL_ORIGINAL_CHEMICAL_IDENTIFIERS.csv"
    ),

    "spectral_metadata": str(
        SPECTRAL_OUTPUT
        / "ALL_RECOVERED_SPECTRAL_METADATA.csv"
    ),

    "spectral_peak_arrays": str(npz_path),

    "paired_toxicity_candidates": str(
        PAIRED_OUTPUT
        / "PAIRED_MS2_TOXICITY_CANDIDATES.csv"
    ),

    "paired_spectral_metadata": str(
        PAIRED_OUTPUT
        / "PAIRED_SPECTRAL_METADATA.csv"
    ),

    "paired_mgf": str(paired_mgf),

    "endpoint_data_availability": str(
        CODE_DIR
        / "18_ENDPOINT_PAIRED_DATA_AVAILABILITY.csv"
    ),

    "target_definition_evidence": str(
        CODE_DIR
        / "19_ORIGINAL_TARGET_DEFINITION_EVIDENCE.csv"
    ),

    "toxicity_label_conflicts": str(
        CODE_DIR
        / "17_TOXICITY_LABEL_CONFLICTS.csv"
    ),

    "massbank_download_results": str(
        CODE_DIR
        / "13_MASSBANK_DOWNLOAD_RESULTS.csv"
    ),

    "final_summary": str(
        CODE_DIR
        / "23_FINAL_CODE_02_SUMMARY.json"
    )
}

save_json(
    configuration,
    ROOT / "00_DATA_INVENTORY"
    / "LATEST_CODE_02_CONFIGURATION.json"
)

save_json(
    summary,
    ROOT / "00_DATA_INVENTORY"
    / "LATEST_CODE_02_SUMMARY.json"
)

# ======================================================================
# 33. COMPLETION
# ======================================================================

section("CODE 2 COMPLETED")

log("Main output directory:")
log(CODE_DIR)

log("\nMost important results:")

for filename in [
    "02_ARCHIVE_EXTRACTION_SUMMARY.csv",
    "05_CORRECTED_TABLE_SCHEMA_INVENTORY.csv",
    "07_ORIGINAL_TOXICITY_TARGET_SUMMARY.csv",
    "09_LOCAL_SPECTRAL_PARSING_SUMMARY.csv",
    "13_MASSBANK_DOWNLOAD_RESULTS.csv",
    "17_TOXICITY_LABEL_CONFLICTS.csv",
    "18_ENDPOINT_PAIRED_DATA_AVAILABILITY.csv",
    "19_ORIGINAL_TARGET_DEFINITION_EVIDENCE.csv",
    "20_MATCHED_TOXICITY_SOURCE_SUMMARY.csv",
    "21_DIRECT_SPECTRAL_MODELING_FEASIBILITY.csv",
    "23_FINAL_CODE_02_SUMMARY.csv"
]:

    log(filename)

log("\nPaired dataset directory:")
log(PAIRED_OUTPUT)

log("\nExperimental spectral peak arrays:")
log(npz_path)

log("\nPaired experimental MGF:")
log(paired_mgf)

log("\nNo toxicity labels averaged.")
log("No toxicity labels log-transformed.")
log("No SIRIUS processing performed.")
log("No models trained.")
log("No toxicity predictions generated.")

log(
    "\nNEXT STEP: VERIFY EXPERIMENTAL TARGETS "
    "AND ASSESS PAIRED DATASET SUFFICIENCY."
)
