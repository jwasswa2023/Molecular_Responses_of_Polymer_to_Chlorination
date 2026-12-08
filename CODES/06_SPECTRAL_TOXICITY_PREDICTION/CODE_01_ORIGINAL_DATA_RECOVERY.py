
# ======================================================================
# SPECTRAL TOXICITY MODEL DEVELOPMENT
#
# CODE 1: ORIGINAL TRAINING DATA RECOVERY AND INVENTORY
#
# Tools:
#   1. MS2Tox
#   2. MLinvitroTox
#
# Objectives:
#   - Recover original repositories
#   - Reuse previously downloaded resources
#   - Recover experimental toxicity datasets
#   - Recover molecular structures and fingerprints
#   - Identify training, testing and validation datasets
#   - Identify experimental spectral validation resources
#   - Inspect original model training implementations
#   - Document missing resources
#
# No model training
# No toxicity predictions
# No SIRIUS calculations
# No modification of original datasets
# ======================================================================

from google.colab import drive
from pathlib import Path as _DrivePath
if not _DrivePath("/content/drive/MyDrive").is_dir():
    drive.mount("/content/drive")
from pathlib import Path
from datetime import datetime
from IPython.display import display

import pandas as pd
import numpy as np

import os
import re
import ast
import json
import time
import shutil
import hashlib
import zipfile
import tarfile
import subprocess
import requests
import traceback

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

LOCAL_ROOT = Path(
    "/content/SPECTRAL_TOXICITY_DEVELOPMENT"
)

RUN_ID = datetime.now().strftime("%Y%m%d_%H%M%S")

CODE_DIR = (
    ROOT / "00_DATA_INVENTORY"
    / "CODE_01_DATA_RECOVERY"
    / RUN_ID
)

# Attempt public repository downloads only
# when previously recovered sources are unavailable.

ALLOW_REPOSITORY_DOWNLOAD = True

# Do not automatically download the complete EPA
# invitroDB database in this first code.
# Its size and contents will be investigated first.

DOWNLOAD_FULL_EPA_DATABASE = False

# Maximum number of rows used for previewing
# ordinary CSV and TSV files.

PREVIEW_ROWS = 5

# Maximum number of rows used for profiling
# candidate target columns.

PROFILE_ROWS = 100000

# Existing MS2Tox resources

EXISTING_MS2TOX = (
    TOX_DIR / "02_MODELS"
    / "MS2Tox"
    / "ORIGINAL_MS2TOX_REPOSITORY"
)

# Existing MLinvitroTox resources

EXISTING_MLINVITROTOX = (
    TOX_DIR / "MLINVITROTOX_STUDY"
)

EXISTING_ML_CONFIG = (
    EXISTING_MLINVITROTOX
    / "00_INVENTORY"
    / "LATEST_CODE_01_CONFIGURATION.json"
)

MS2TOX_GITHUB = (
    "https://github.com/kruvelab/MS2Tox.git"
)

MLINVITROTOX_GITLAB = (
    "https://gitlab.renkulab.io/"
    "expectmine/mlinvitrotox.git"
)

MLINVITROTOX_TUTORIAL = (
    "https://github.com/"
    "LiliGasser/MLinvitroTox-tutorial.git"
)

ML_PACKAGE_VERSION = "0.3.5"

ML_PYPI_URL = (
    "https://pypi.org/pypi/"
    f"mlinvitrotox/{ML_PACKAGE_VERSION}/json"
)

ML_ZENODO_URL = (
    "https://zenodo.org/api/records/13323297"
)

EPA_INVITRODB_DOI = (
    "10.23645/epacomptox.6062623.v11"
)

# ======================================================================
# 2. CREATE STUDY DIRECTORY STRUCTURE
# ======================================================================

folders = [
    "00_DATA_INVENTORY",
    "01_EXPERIMENTAL_TOXICITY_DATA",
    "02_MASSBANK_SPECTRA",
    "03_MOLECULAR_FINGERPRINTS",
    "04_DATA_SPLITS",
    "05_MODEL_TRAINING",
    "06_SPECTRAL_VALIDATION",
    "07_UNCERTAINTY_ANALYSIS",
    "08_POLYMER_APPLICATION",
    "09_RESULTS",
    "10_SCRIPTS",
    "11_ORIGINAL_REPOSITORIES",
    "LOGS"
]

for folder in folders:

    (ROOT / folder).mkdir(
        parents=True,
        exist_ok=True
    )

for tool in ["MS2Tox", "MLinvitroTox"]:

    for folder in [
        "01_EXPERIMENTAL_TOXICITY_DATA",
        "02_MASSBANK_SPECTRA",
        "03_MOLECULAR_FINGERPRINTS",
        "04_DATA_SPLITS",
        "06_SPECTRAL_VALIDATION",
        "11_ORIGINAL_REPOSITORIES"
    ]:

        (ROOT / folder / tool).mkdir(
            parents=True,
            exist_ok=True
        )

LOCAL_ROOT.mkdir(
    parents=True,
    exist_ok=True
)

CODE_DIR.mkdir(
    parents=True,
    exist_ok=True
)

assert TOX_DIR.is_dir(), (
    "Existing toxicity study directory not found."
)

LOG_FILE = (
    ROOT / "LOGS"
    / f"CODE_01_DATA_RECOVERY_{RUN_ID}.txt"
)

ERRORS = []
RECOVERY_RECORDS = []
SOURCE_ROOTS = []

# ======================================================================
# 3. HELPER FUNCTIONS
# ======================================================================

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


def save_json(data, path):

    Path(path).write_text(
        json.dumps(
            data,
            indent=2,
            default=str
        ),
        encoding="utf-8"
    )


def record_error(stage, source, error):

    ERRORS.append({
        "stage": stage,
        "source": str(source),
        "error": str(error)
    })

    log(f"WARNING: {stage}: {error}")


def sha256_file(path):

    digest = hashlib.sha256()

    with open(path, "rb") as f:

        for block in iter(
            lambda: f.read(1024 * 1024),
            b""
        ):

            digest.update(block)

    return digest.hexdigest()


def verified_copy(source, destination):

    source = Path(source)
    destination = Path(destination)

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    source_hash = sha256_file(source)

    if destination.exists():

        if sha256_file(destination) == source_hash:

            return "ALREADY_PRESENT_VERIFIED"

        # Preserve both versions rather than overwrite.

        destination = destination.with_name(
            destination.stem
            + "_"
            + source_hash[:12]
            + destination.suffix
        )

    if not destination.exists():

        shutil.copy2(source, destination)

    assert sha256_file(destination) == source_hash

    return "COPIED_AND_VERIFIED"


def run_command(command, timeout=600):

    result = subprocess.run(
        command,
        capture_output=True,
        text=True,
        timeout=timeout
    )

    return {
        "returncode": result.returncode,
        "stdout": result.stdout,
        "stderr": result.stderr
    }


def register_source(tool, label, path):

    path = Path(path)

    if not path.is_dir():

        return False

    resolved = str(path.resolve())

    if any(
        item["path"] == resolved
        and item["tool"] == tool
        for item in SOURCE_ROOTS
    ):

        return True

    SOURCE_ROOTS.append({
        "tool": tool,
        "label": label,
        "path": resolved
    })

    log(f"Registered source: {tool} | {label}")
    log(resolved)

    return True


def clone_repository(url, destination):

    destination = Path(destination)

    if (destination / ".git").is_dir():

        log(f"Reusing repository: {destination}")
        return True

    if destination.exists() and any(
        destination.iterdir()
    ):

        record_error(
            "repository_clone",
            destination,
            "Destination exists and is not empty."
        )

        return False

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    try:

        result = run_command(
            [
                "git",
                "clone",
                "--depth",
                "1",
                url,
                str(destination)
            ],
            timeout=900
        )

        save_json(
            result,
            CODE_DIR
            / f"CLONE_{destination.name}.json"
        )

        if result["returncode"] != 0:

            record_error(
                "repository_clone",
                url,
                result["stderr"]
            )

            return False

        return True

    except Exception as e:

        record_error(
            "repository_clone",
            url,
            e
        )

        return False


def repository_commit(path):

    try:

        result = run_command(
            [
                "git",
                "-C",
                str(path),
                "rev-parse",
                "HEAD"
            ],
            timeout=30
        )

        if result["returncode"] == 0:

            return result["stdout"].strip()

    except Exception:

        pass

    return None


def safe_extract_archive(archive, destination):

    archive = Path(archive)
    destination = Path(destination)

    destination.mkdir(
        parents=True,
        exist_ok=True
    )

    base = destination.resolve()

    def validate_member(name):

        target = (
            destination / name
        ).resolve()

        if not target.is_relative_to(base):

            raise ValueError(
                f"Unsafe archive path: {name}"
            )

    if zipfile.is_zipfile(archive):

        with zipfile.ZipFile(archive) as z:

            for member in z.infolist():

                validate_member(member.filename)

                mode = member.external_attr >> 16

                if (mode & 0o170000) == 0o120000:

                    raise ValueError(
                        "Archive contains symbolic link."
                    )

            z.extractall(destination)

        return True

    if tarfile.is_tarfile(archive):

        with tarfile.open(archive, "r:*") as t:

            for member in t.getmembers():

                validate_member(member.name)

                if not (
                    member.isfile()
                    or member.isdir()
                ):

                    raise ValueError(
                        "Unsupported archive member."
                    )

            t.extractall(destination)

        return True

    return False


def download_file(url, destination, expected_sha256=None):

    destination = Path(destination)

    destination.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    if destination.is_file():

        if (
            expected_sha256 is None
            or sha256_file(destination)
            == expected_sha256
        ):

            return destination

    temporary = destination.with_suffix(
        destination.suffix + ".partial"
    )

    with requests.get(
        url,
        stream=True,
        timeout=(30, 180)
    ) as response:

        response.raise_for_status()

        with open(temporary, "wb") as f:

            for block in response.iter_content(
                chunk_size=1024 * 1024
            ):

                if block:

                    f.write(block)

    if expected_sha256 is not None:

        actual_hash = sha256_file(temporary)

        if actual_hash != expected_sha256:

            temporary.unlink(missing_ok=True)

            raise ValueError(
                "Downloaded file checksum mismatch."
            )

    temporary.replace(destination)

    return destination


section("SPECTRAL TOXICITY MODEL DEVELOPMENT")

log(f"Study directory: {ROOT}")
log(f"Run ID: {RUN_ID}")
log(f"Local workspace: {LOCAL_ROOT}")

# ======================================================================
# 4. RECOVER ORIGINAL MS2TOX REPOSITORY
# ======================================================================

section("RECOVERING ORIGINAL MS2TOX REPOSITORY")

if EXISTING_MS2TOX.is_dir():

    log("Previously downloaded MS2Tox repository found.")

    register_source(
        "MS2Tox",
        "ORIGINAL_REPOSITORY",
        EXISTING_MS2TOX
    )

    ms2tox_repo = EXISTING_MS2TOX

else:

    ms2tox_repo = (
        LOCAL_ROOT / "MS2Tox"
    )

    if ALLOW_REPOSITORY_DOWNLOAD:

        if clone_repository(
            MS2TOX_GITHUB,
            ms2tox_repo
        ):

            register_source(
                "MS2Tox",
                "ORIGINAL_REPOSITORY",
                ms2tox_repo
            )

    else:

        log("MS2Tox repository unavailable.")

if ms2tox_repo.is_dir():

    log(
        "MS2Tox commit: "
        + str(repository_commit(ms2tox_repo))
    )

    log("\nTop-level repository contents:")

    for path in sorted(ms2tox_repo.iterdir()):

        if path.name != ".git":

            log(
                f"{'DIR' if path.is_dir() else 'FILE'}"
                f" | {path.name}"
            )

    # Recover complete repository data and code,
    # preserving the original directory hierarchy.

    ms2tox_destination = (
        ROOT / "11_ORIGINAL_REPOSITORIES"
        / "MS2Tox"
    )

    for source in sorted(
        ms2tox_repo.rglob("*")
    ):

        if not source.is_file():

            continue

        relative = source.relative_to(
            ms2tox_repo
        )

        if ".git" in relative.parts:

            continue

        try:

            status = verified_copy(
                source,
                ms2tox_destination / relative
            )

            RECOVERY_RECORDS.append({
                "tool": "MS2Tox",
                "resource": str(relative),
                "source": str(source),
                "status": status
            })

        except Exception as e:

            record_error(
                "MS2Tox_copy",
                source,
                e
            )

    register_source(
        "MS2Tox",
        "PERSISTENT_REPOSITORY",
        ms2tox_destination
    )

# ======================================================================
# 5. RECOVER EXISTING MLINVITROTOX RESOURCES
# ======================================================================

section("RECOVERING ORIGINAL MLINVITROTOX RESOURCES")

ml_config = {}

if EXISTING_ML_CONFIG.is_file():

    ml_config = json.loads(
        EXISTING_ML_CONFIG.read_text()
    )

    log("Previous MLinvitroTox configuration found.")

    save_json(
        ml_config,
        CODE_DIR
        / "PREVIOUS_MLINVITROTOX_CONFIGURATION.json"
    )

else:

    log("Previous configuration not found.")

# Recover previously extracted source code.

ml_source_path = ml_config.get(
    "package_source_directory"
)

ml_source_available = False

if ml_source_path:

    ml_source_available = register_source(
        "MLinvitroTox",
        "PACKAGE_SOURCE",
        ml_source_path
    )

# Recover previously extracted pretrained models.

ml_model_path = ml_config.get(
    "extracted_model_directory"
)

ml_models_available = False

if ml_model_path:

    ml_models_available = register_source(
        "MLinvitroTox",
        "PRETRAINED_MODELS",
        ml_model_path
    )

# Recover previously downloaded tutorial.

tutorial_path = ml_config.get(
    "tutorial_local_directory"
)

if tutorial_path:

    register_source(
        "MLinvitroTox",
        "OFFICIAL_TUTORIAL",
        tutorial_path
    )

# ======================================================================
# 6. RECOVER ORIGINAL PACKAGE SOURCE FROM SAVED ARCHIVES
# ======================================================================

section("RECOVERING MLINVITROTOX SOURCE ARCHIVES")

package_archives = []

saved_source_archive = ml_config.get(
    "package_source_archive"
)

if saved_source_archive:

    candidate = Path(saved_source_archive)

    if candidate.is_file():

        package_archives.append(candidate)

official_package_dir = (
    EXISTING_MLINVITROTOX
    / "02_MODELS"
    / "OFFICIAL_PACKAGE"
)

if official_package_dir.is_dir():

    package_archives.extend([
        path
        for path in official_package_dir.rglob("*")
        if path.is_file()
        and path.name.lower().endswith(
            (".tar.gz", ".tgz", ".zip")
        )
    ])

package_archives = sorted(
    set(package_archives)
)

for archive in package_archives:

    log(f"Recovered source archive: {archive.name}")

    try:

        verified_copy(
            archive,
            ROOT / "11_ORIGINAL_REPOSITORIES"
            / "MLinvitroTox"
            / "ARCHIVES"
            / archive.name
        )

    except Exception as e:

        record_error(
            "package_archive_copy",
            archive,
            e
        )

# Extract source archive only if previous
# Colab extraction is unavailable.

if not ml_source_available:

    for archive in package_archives:

        destination = (
            LOCAL_ROOT
            / "MLINVITROTOX_PACKAGE_SOURCE"
            / sha256_file(archive)[:16]
        )

        try:

            if safe_extract_archive(
                archive,
                destination
            ):

                ml_source_available = register_source(
                    "MLinvitroTox",
                    "PACKAGE_SOURCE",
                    destination
                )

                if ml_source_available:

                    break

        except Exception as e:

            record_error(
                "package_archive_extraction",
                archive,
                e
            )

# ======================================================================
# 7. DOWNLOAD OFFICIAL PACKAGE SOURCE IF NECESSARY
# ======================================================================

section("CHECKING OFFICIAL PYPI SOURCE DISTRIBUTION")

if (
    not ml_source_available
    and ALLOW_REPOSITORY_DOWNLOAD
):

    try:

        response = requests.get(
            ML_PYPI_URL,
            timeout=60
        )

        response.raise_for_status()

        pypi_metadata = response.json()

        save_json(
            pypi_metadata,
            CODE_DIR / "PYPI_RELEASE_METADATA.json"
        )

        source_distributions = [
            item
            for item in pypi_metadata.get(
                "urls", []
            )
            if item.get("packagetype") == "sdist"
        ]

        for item in source_distributions:

            archive = download_file(
                item["url"],
                ROOT / "11_ORIGINAL_REPOSITORIES"
                / "MLinvitroTox"
                / "ARCHIVES"
                / item["filename"],
                item.get(
                    "digests", {}
                ).get("sha256")
            )

            destination = (
                LOCAL_ROOT
                / "MLINVITROTOX_PACKAGE_SOURCE"
                / sha256_file(archive)[:16]
            )

            if safe_extract_archive(
                archive,
                destination
            ):

                ml_source_available = register_source(
                    "MLinvitroTox",
                    "PACKAGE_SOURCE",
                    destination
                )

                break

    except Exception as e:

        record_error(
            "PyPI_source_recovery",
            ML_PYPI_URL,
            e
        )

else:

    log(
        "Existing package source will be reused."
        if ml_source_available
        else "Additional download disabled."
    )

# ======================================================================
# 8. RECOVER PRETRAINED MODEL ARCHIVES
# ======================================================================

section("RECOVERING MLINVITROTOX MODEL ARCHIVES")

model_archives = []

for path in ml_config.get(
    "pretrained_model_archive_paths",
    []
):

    path = Path(path)

    if path.is_file():

        model_archives.append(path)

previous_model_dir = (
    EXISTING_MLINVITROTOX
    / "02_MODELS"
    / "PRETRAINED_MODELS"
)

if previous_model_dir.is_dir():

    model_archives.extend([
        path
        for path in previous_model_dir.rglob("*")
        if path.is_file()
        and path.name.lower().endswith(
            (
                ".itox",
                ".zip",
                ".tar.gz",
                ".tgz"
            )
        )
    ])

model_archives = sorted(
    set(model_archives)
)

for archive in model_archives:

    log(
        f"{archive.name}: "
        f"{archive.stat().st_size / 1e6:.2f} MB"
    )

# Reuse existing extracted model files if available.
# Otherwise extract the already downloaded archive.

if not ml_models_available:

    for archive in model_archives:

        destination = (
            LOCAL_ROOT
            / "MLINVITROTOX_EXTRACTED_MODELS"
            / sha256_file(archive)[:16]
        )

        try:

            if safe_extract_archive(
                archive,
                destination
            ):

                ml_models_available = register_source(
                    "MLinvitroTox",
                    "PRETRAINED_MODELS",
                    destination
                )

                if ml_models_available:

                    break

        except Exception as e:

            record_error(
                "model_archive_extraction",
                archive,
                e
            )

# ======================================================================
# 9. INSPECT ADDITIONAL OFFICIAL REPOSITORIES
# ======================================================================

section("CHECKING ADDITIONAL PUBLIC REPOSITORIES")

# The package source is sufficient for many tasks.
# The GitLab repository may contain additional
# experimental data or training resources.

gitlab_destination = (
    LOCAL_ROOT / "MLINVITROTOX_GITLAB"
)

if ALLOW_REPOSITORY_DOWNLOAD:

    if clone_repository(
        MLINVITROTOX_GITLAB,
        gitlab_destination
    ):

        register_source(
            "MLinvitroTox",
            "OFFICIAL_GITLAB",
            gitlab_destination
        )

tutorial_available = any(
    source["label"] == "OFFICIAL_TUTORIAL"
    for source in SOURCE_ROOTS
)

if (
    not tutorial_available
    and ALLOW_REPOSITORY_DOWNLOAD
):

    tutorial_destination = (
        LOCAL_ROOT / "MLINVITROTOX_TUTORIAL"
    )

    if clone_repository(
        MLINVITROTOX_TUTORIAL,
        tutorial_destination
    ):

        register_source(
            "MLinvitroTox",
            "OFFICIAL_TUTORIAL",
            tutorial_destination
        )

# ======================================================================
# 10. VERIFY PUBLIC DATA DEPOSIT METADATA
# ======================================================================

section("CHECKING PUBLIC DATA DEPOSIT METADATA")

public_resources = [
    {
        "tool": "MS2Tox",
        "resource": "Original GitHub repository",
        "url": MS2TOX_GITHUB
    },
    {
        "tool": "MS2Tox",
        "resource": "EPA CompTox",
        "url": "https://comptox.epa.gov/dashboard/"
    },
    {
        "tool": "MLinvitroTox",
        "resource": "Original GitLab repository",
        "url": MLINVITROTOX_GITLAB
    },
    {
        "tool": "MLinvitroTox",
        "resource": "PyPI source distribution",
        "url": ML_PYPI_URL
    },
    {
        "tool": "MLinvitroTox",
        "resource": "Zenodo model deposit",
        "url": ML_ZENODO_URL
    },
    {
        "tool": "MLinvitroTox",
        "resource": "EPA invitroDB v4.1",
        "url": (
            "https://doi.org/"
            + EPA_INVITRODB_DOI
        )
    },
    {
        "tool": "Both",
        "resource": "MassBank experimental spectra",
        "url": (
            "https://github.com/"
            "MassBank/MassBank-data"
        )
    }
]

pd.DataFrame(public_resources).to_csv(
    CODE_DIR / "01_PUBLIC_DATA_RESOURCES.csv",
    index=False
)

# Recover Zenodo metadata without downloading
# the large archive again.

try:

    response = requests.get(
        ML_ZENODO_URL,
        timeout=60
    )

    response.raise_for_status()

    zenodo_metadata = response.json()

    save_json(
        zenodo_metadata,
        CODE_DIR / "02_ZENODO_METADATA.json"
    )

    zenodo_files = []

    for item in zenodo_metadata.get(
        "files", []
    ):

        zenodo_files.append({
            "filename": item.get("key"),
            "size_MB": (
                item.get("size", 0) / 1e6
            ),
            "checksum": item.get("checksum"),
            "download_url": item.get(
                "links", {}
            ).get("self")
        })

    zenodo_df = pd.DataFrame(zenodo_files)

    zenodo_df.to_csv(
        CODE_DIR / "03_ZENODO_FILE_INVENTORY.csv",
        index=False
    )

    display(zenodo_df)

except Exception as e:

    record_error(
        "Zenodo_metadata",
        ML_ZENODO_URL,
        e
    )

# Resolve the EPA dataset DOI through DataCite.

try:

    datacite_url = (
        "https://api.datacite.org/dois/"
        + EPA_INVITRODB_DOI
    )

    response = requests.get(
        datacite_url,
        timeout=60
    )

    response.raise_for_status()

    epa_metadata = response.json()

    save_json(
        epa_metadata,
        CODE_DIR / "04_EPA_INVITRODB_METADATA.json"
    )

    attributes = (
        epa_metadata.get("data", {})
        .get("attributes", {})
    )

    epa_summary = {
        "doi": attributes.get("doi"),
        "titles": attributes.get("titles"),
        "publisher": attributes.get("publisher"),
        "publicationYear": attributes.get(
            "publicationYear"
        ),
        "url": attributes.get("url"),
        "sizes": attributes.get("sizes"),
        "formats": attributes.get("formats"),
        "contentUrl": attributes.get("contentUrl"),
        "relatedIdentifiers": attributes.get(
            "relatedIdentifiers"
        )
    }

    save_json(
        epa_summary,
        CODE_DIR / "05_EPA_DATASET_SUMMARY.json"
    )

    log(json.dumps(
        epa_summary,
        indent=2,
        default=str
    ))

except Exception as e:

    record_error(
        "EPA_DOI_metadata",
        EPA_INVITRODB_DOI,
        e
    )

if not DOWNLOAD_FULL_EPA_DATABASE:

    log(
        "Full EPA database download deferred "
        "until the required tables are identified."
    )

# ======================================================================
# 11. BUILD COMPLETE ORIGINAL FILE INVENTORY
# ======================================================================

section("BUILDING COMPLETE FILE INVENTORY")

inventory = []

for source in SOURCE_ROOTS:

    root = Path(source["path"])

    log(
        f"Scanning: {source['tool']} | "
        f"{source['label']}"
    )

    for path in sorted(root.rglob("*")):

        if not path.is_file():

            continue

        relative = path.relative_to(root)

        if ".git" in relative.parts:

            continue

        try:

            size = path.stat().st_size

            inventory.append({
                "tool": source["tool"],
                "source_label": source["label"],
                "source_root": str(root),
                "relative_path": str(relative),
                "filename": path.name,
                "extension": path.suffix.lower(),
                "size_bytes": size,
                "size_MB": size / 1e6,
                "absolute_path": str(path)
            })

        except Exception as e:

            record_error(
                "file_inventory",
                path,
                e
            )

inventory_df = pd.DataFrame(inventory)

assert len(inventory_df) > 0, (
    "No original repository files recovered."
)

inventory_df.to_csv(
    CODE_DIR / "06_COMPLETE_FILE_INVENTORY.csv",
    index=False
)

extension_summary = (
    inventory_df.groupby(
        ["tool", "source_label", "extension"]
    )
    .agg(
        files=("filename", "size"),
        total_MB=("size_MB", "sum")
    )
    .reset_index()
)

extension_summary.to_csv(
    CODE_DIR / "07_FILE_EXTENSION_SUMMARY.csv",
    index=False
)

display(extension_summary)

# ======================================================================
# 12. IDENTIFY CANDIDATE TRAINING AND VALIDATION FILES
# ======================================================================

section("IDENTIFYING ORIGINAL DATASETS")

TABLE_EXTENSIONS = {
    ".csv",
    ".tsv",
    ".txt",
    ".parquet",
    ".xlsx",
    ".xls",
    ".rds",
    ".rdata",
    ".feather",
    ".sqlite",
    ".db",
    ".sql",
    ".sdf",
    ".mgf",
    ".msp",
    ".ms",
    ".fpt"
}

ARCHIVE_EXTENSIONS = {
    ".zip",
    ".gz",
    ".tgz",
    ".itox",
    ".tar"
}

def classify_resource(relative_path, extension):

    text = relative_path.lower()

    tags = []

    if any(
        token in text
        for token in [
            "training", "train_", "train.",
            "trainset", "trainingdata"
        ]
    ):

        tags.append("TRAINING_DATA")

    if any(
        token in text
        for token in [
            "testing", "test_", "test.",
            "testset"
        ]
    ):

        tags.append("TEST_DATA")

    if any(
        token in text
        for token in [
            "validation", "validate", "massbank"
        ]
    ):

        tags.append("VALIDATION_DATA")

    if any(
        token in text
        for token in [
            "toxicity", "ecotox", "lc50",
            "ec50", "fish", "algae",
            "daphnia", "waterflea",
            "water_flea", "hitcall",
            "toxcast", "tox21", "invitrodb",
            "bioactivity", "assay"
        ]
    ):

        tags.append("POTENTIAL_EXPERIMENTAL_TOXICITY")

    if any(
        token in text
        for token in [
            "fingerprint", "fingerid",
            "true-fps", "pred-fps",
            "selected_features", "fp_table"
        ]
    ):

        tags.append("FINGERPRINT_DATA")

    if any(
        token in text
        for token in [
            "smiles", "inchi", "structure",
            "chemical_list", "selected_chemicals"
        ]
    ) or extension == ".sdf":

        tags.append("CHEMICAL_STRUCTURE_DATA")

    if any(
        token in text
        for token in [
            "massbank", "spectra", "spectral",
            "msms", "ms2"
        ]
    ) or extension in {
        ".mgf", ".msp", ".ms", ".fpt"
    }:

        tags.append("POTENTIAL_SPECTRAL_DATA")

    if any(
        token in text
        for token in [
            "split", "partition", "fold",
            "selected_chemicals"
        ]
    ):

        tags.append("DATA_PARTITION_INFORMATION")

    if "application" in text:

        tags.append("APPLICATION_DATA")

    if extension in ARCHIVE_EXTENSIONS:

        tags.append("ARCHIVE")

    if extension in {
        ".joblib", ".pkl", ".pickle",
        ".model", ".rds", ".rdata"
    }:

        tags.append("SERIALIZED_OBJECT")

    if extension in {
        ".py", ".r", ".rmd", ".ipynb"
    }:

        tags.append("SOURCE_CODE")

    return ";".join(tags)


inventory_df["candidate_categories"] = [
    classify_resource(
        row.relative_path,
        row.extension
    )
    for row in inventory_df.itertuples()
]

candidates = inventory_df[
    inventory_df["extension"].isin(
        TABLE_EXTENSIONS
        | ARCHIVE_EXTENSIONS
    )
].copy()

candidates.to_csv(
    CODE_DIR / "08_CANDIDATE_DATA_FILES.csv",
    index=False
)

log(
    f"Candidate data files: {len(candidates)}"
)

display(
    candidates[
        [
            "tool",
            "source_label",
            "relative_path",
            "size_MB",
            "candidate_categories"
        ]
    ].head(100)
)

# ======================================================================
# 13. DEDUPLICATE IDENTICAL DATA FILES
# ======================================================================

section("IDENTIFYING IDENTICAL DATA FILES")

# Duplicate copies may exist in the old repository,
# new repository and package source distribution.
#
# Hashing identifies exact duplicates without
# changing or deleting any original file.

hash_records = []

for i, row in enumerate(
    candidates.itertuples(),
    start=1
):

    path = Path(row.absolute_path)

    try:

        digest = sha256_file(path)

        hash_records.append({
            "absolute_path": str(path),
            "tool": row.tool,
            "sha256": digest
        })

    except Exception as e:

        record_error(
            "file_hash",
            path,
            e
        )

    if i % 250 == 0:

        log(
            f"Hashed {i}/{len(candidates)} files"
        )

hash_df = pd.DataFrame(hash_records)

if len(hash_df):

    candidates = candidates.merge(
        hash_df,
        on=["absolute_path", "tool"],
        how="left",
        validate="many_to_one"
    )

else:

    candidates["sha256"] = None

candidates.to_csv(
    CODE_DIR / "09_DATA_FILE_CHECKSUMS.csv",
    index=False
)

unique_data = (
    candidates.dropna(subset=["sha256"])
    .drop_duplicates(
        subset=["tool", "sha256"]
    )
    .copy()
)

log(
    "Unique candidate data files: "
    + str(len(unique_data))
)

unique_data.to_csv(
    CODE_DIR / "10_UNIQUE_DATA_FILES.csv",
    index=False
)

# ======================================================================
# 14. INSPECT TABLE SCHEMAS AND ROW COUNTS
# ======================================================================

section("INSPECTING ORIGINAL DATASET CONTENTS")

try:

    import pyarrow.parquet as pq

    PARQUET_AVAILABLE = True

except ImportError:

    PARQUET_AVAILABLE = False

    log(
        "PyArrow unavailable. "
        "Parquet inspection will be deferred."
    )

TABLE_RECORDS = []
COLUMN_RECORDS = []
PREVIEW_RECORDS = []
TARGET_RECORDS = []

TARGET_PATTERN = re.compile(
    r"lc[_\s-]?50|ec[_\s-]?50|"
    r"ic[_\s-]?50|ac[_\s-]?50|"
    r"hit[_\s-]?call|bioactivity|"
    r"toxicity|potency|"
    r"(^|[_\s])(target|label|response|"
    r"activity|class|y)([_\s]|$)",
    re.IGNORECASE
)

IDENTIFIER_PATTERN = re.compile(
    r"smiles|inchi|dtxsid|dtxcid|"
    r"casrn|cas_number|^cas$|"
    r"pubchem|compound|chemical|"
    r"massbank|accession|spectrum|"
    r"spectral|^guid$",
    re.IGNORECASE
)

SPLIT_PATTERN = re.compile(
    r"split|partition|fold|"
    r"train_test|validation_set|"
    r"dataset_type|^set$",
    re.IGNORECASE
)

def inspect_delimited(path):

    if path.suffix.lower() == ".tsv":

        sep = "\t"

    elif path.suffix.lower() == ".csv":

        sep = ","

    else:

        sep = None

    kwargs = {
        "sep": sep,
        "low_memory": False
    }

    if sep is None:

        kwargs.pop("low_memory")
        kwargs["engine"] = "python"

    preview = pd.read_csv(
        path,
        nrows=PREVIEW_ROWS,
        **kwargs
    )

    columns = list(
        map(str, preview.columns)
    )

    row_count = 0

    # Chunked reading avoids loading large
    # fingerprint tables into memory.

    for chunk in pd.read_csv(
        path,
        chunksize=10000,
        **kwargs
    ):

        row_count += len(chunk)

    return (
        columns,
        row_count,
        preview,
        kwargs
    )


def profile_target(series):

    numeric = pd.to_numeric(
        series,
        errors="coerce"
    )

    result = {
        "profiled_rows": len(series),
        "nonmissing": int(
            series.notna().sum()
        ),
        "unique_nonmissing": int(
            series.nunique(dropna=True)
        ),
        "numeric_nonmissing": int(
            numeric.notna().sum()
        ),
        "numeric_min": None,
        "numeric_max": None,
        "numeric_median": None,
        "example_values": json.dumps(
            series.dropna()
            .astype(str)
            .unique()[:10]
            .tolist()
        )
    }

    if numeric.notna().any():

        result["numeric_min"] = float(
            numeric.min()
        )

        result["numeric_max"] = float(
            numeric.max()
        )

        result["numeric_median"] = float(
            numeric.median()
        )

    return result


# Inspect ordinary datasets, not executable
# serialized model objects.

inspectable = unique_data[
    unique_data["extension"].isin(
        [
            ".csv",
            ".tsv",
            ".txt",
            ".parquet",
            ".xlsx",
            ".xls"
        ]
    )
].copy()

# The 490 selected-feature and selected-chemical
# files are analyzed separately below.

inspectable = inspectable[
    ~inspectable["filename"].isin(
        [
            "selected_features.csv",
            "selected_chemicals.csv"
        ]
    )
]

for i, row in enumerate(
    inspectable.itertuples(),
    start=1
):

    path = Path(row.absolute_path)

    log(
        f"[{i}/{len(inspectable)}] "
        f"{row.tool} | {row.relative_path}"
    )

    try:

        columns = []
        preview = pd.DataFrame()
        row_count = None
        read_kwargs = {}
        sheet_name = None

        if path.suffix.lower() == ".parquet":

            if not PARQUET_AVAILABLE:

                raise RuntimeError(
                    "PyArrow not available."
                )

            parquet = pq.ParquetFile(path)

            columns = parquet.schema_arrow.names

            row_count = parquet.metadata.num_rows

            # Preview only a small number of columns.
            # Fingerprint tables may contain thousands.

            preview_columns = columns[:20]

            batches = parquet.iter_batches(
                batch_size=PREVIEW_ROWS,
                columns=preview_columns
            )

            batch = next(batches, None)

            if batch is not None:

                preview = batch.to_pandas()

        elif path.suffix.lower() in {
            ".xlsx", ".xls"
        }:

            # Record all sheet names, then inspect
            # the first sheet in this initial inventory.

            workbook = pd.ExcelFile(path)

            sheet_name = workbook.sheet_names[0]

            preview = pd.read_excel(
                path,
                sheet_name=sheet_name,
                nrows=PREVIEW_ROWS
            )

            columns = list(
                map(str, preview.columns)
            )

            row_count = None

            save_json(
                {
                    "file": str(path),
                    "sheets": workbook.sheet_names
                },
                CODE_DIR
                / (
                    "WORKBOOK_"
                    + row.sha256[:12]
                    + ".json"
                )
            )

        else:

            # Avoid treating arbitrary documentation
            # text as a structured dataset.

            if path.suffix.lower() == ".txt":

                with open(
                    path,
                    "r",
                    errors="replace"
                ) as f:

                    first_line = f.readline()

                if (
                    "\t" not in first_line
                    and "," not in first_line
                    and ";" not in first_line
                ):

                    continue

            (
                columns,
                row_count,
                preview,
                read_kwargs
            ) = inspect_delimited(path)

        target_columns = [
            column
            for column in columns
            if TARGET_PATTERN.search(column)
        ]

        identifier_columns = [
            column
            for column in columns
            if IDENTIFIER_PATTERN.search(column)
        ]

        split_columns = [
            column
            for column in columns
            if SPLIT_PATTERN.search(column)
        ]

        numeric_index_columns = [
            column
            for column in columns
            if re.fullmatch(
                r"(?:Un|X)?\d+",
                column
            )
        ]

        TABLE_RECORDS.append({
            "tool": row.tool,
            "source_label": row.source_label,
            "relative_path": row.relative_path,
            "absolute_path": str(path),
            "sha256": row.sha256,
            "rows": row_count,
            "columns": len(columns),
            "candidate_target_columns":
                ";".join(target_columns),
            "candidate_identifier_columns":
                ";".join(identifier_columns),
            "candidate_split_columns":
                ";".join(split_columns),
            "numeric_fingerprint_like_columns":
                len(numeric_index_columns),
            "sheet_name": sheet_name,
            "inspection_status": "SUCCESS"
        })

        for position, column in enumerate(columns):

            COLUMN_RECORDS.append({
                "tool": row.tool,
                "relative_path": row.relative_path,
                "sha256": row.sha256,
                "column_position": position,
                "column_name": column,
                "candidate_target":
                    column in target_columns,
                "candidate_identifier":
                    column in identifier_columns,
                "candidate_split":
                    column in split_columns
            })

        PREVIEW_RECORDS.append({
            "tool": row.tool,
            "relative_path": row.relative_path,
            "rows": row_count,
            "columns": len(columns),
            "preview": preview.iloc[
                :, :20
            ].to_dict(orient="records")
        })

        # Profile candidate target values without
        # transforming or interpreting their units.

        if target_columns:

            if path.suffix.lower() == ".parquet":

                profile_batches = pq.ParquetFile(
                    path
                ).iter_batches(
                    batch_size=min(
                        PROFILE_ROWS, 10000
                    ),
                    columns=target_columns
                )

                parts = []
                collected = 0

                for batch in profile_batches:

                    part = batch.to_pandas()

                    remaining = (
                        PROFILE_ROWS - collected
                    )

                    parts.append(
                        part.head(remaining)
                    )

                    collected += min(
                        len(part),
                        remaining
                    )

                    if collected >= PROFILE_ROWS:

                        break

                target_data = (
                    pd.concat(
                        parts,
                        ignore_index=True
                    )
                    if parts
                    else pd.DataFrame(
                        columns=target_columns
                    )
                )

            elif path.suffix.lower() in {
                ".xlsx", ".xls"
            }:

                target_data = pd.read_excel(
                    path,
                    sheet_name=sheet_name,
                    usecols=target_columns,
                    nrows=PROFILE_ROWS
                )

            else:

                target_data = pd.read_csv(
                    path,
                    usecols=target_columns,
                    nrows=PROFILE_ROWS,
                    **read_kwargs
                )

            for column in target_columns:

                result = profile_target(
                    target_data[column]
                )

                result.update({
                    "tool": row.tool,
                    "relative_path": row.relative_path,
                    "column": column,
                    "sha256": row.sha256
                })

                TARGET_RECORDS.append(result)

    except Exception as e:

        record_error(
            "table_inspection",
            path,
            e
        )

        TABLE_RECORDS.append({
            "tool": row.tool,
            "source_label": row.source_label,
            "relative_path": row.relative_path,
            "absolute_path": str(path),
            "sha256": row.sha256,
            "inspection_status": "FAILED",
            "error": str(e)
        })

table_df = pd.DataFrame(TABLE_RECORDS)

column_df = pd.DataFrame(COLUMN_RECORDS)

target_df = pd.DataFrame(TARGET_RECORDS)

table_df.to_csv(
    CODE_DIR / "11_DATASET_SCHEMA_INVENTORY.csv",
    index=False
)

column_df.to_csv(
    CODE_DIR / "12_ALL_DATASET_COLUMNS.csv",
    index=False
)

target_df.to_csv(
    CODE_DIR / "13_CANDIDATE_TARGET_PROFILES.csv",
    index=False
)

save_json(
    PREVIEW_RECORDS,
    CODE_DIR / "14_DATASET_PREVIEWS.json"
)

# ======================================================================
# 15. DISPLAY POTENTIAL EXPERIMENTAL TOXICITY DATA
# ======================================================================

section("POTENTIAL EXPERIMENTAL TOXICITY DATASETS")

successful_tables = table_df[
    table_df["inspection_status"].eq("SUCCESS")
].copy()

potential_targets = successful_tables[
    successful_tables[
        "candidate_target_columns"
    ].fillna("").ne("")
].copy()

potential_targets.to_csv(
    CODE_DIR / "15_POTENTIAL_TOXICITY_DATASETS.csv",
    index=False
)

for tool in ["MS2Tox", "MLinvitroTox"]:

    log(f"\n{tool}: candidate target datasets")

    subset = potential_targets[
        potential_targets["tool"].eq(tool)
    ]

    display(
        subset[
            [
                "relative_path",
                "rows",
                "columns",
                "candidate_target_columns",
                "candidate_identifier_columns"
            ]
        ]
    )

log(
    "Candidate target names do not yet establish "
    "that values are experimental measurements."
)

# ======================================================================
# 16. IDENTIFY ORIGINAL FINGERPRINT DATASETS
# ======================================================================

section("RECOVERING ORIGINAL FINGERPRINT DATASETS")

fingerprint_tables = successful_tables[
    (
        successful_tables[
            "numeric_fingerprint_like_columns"
        ].fillna(0).ge(50)
    )
    |
    (
        successful_tables[
            "relative_path"
        ].str.contains(
            r"fingerprint|fingerid|true-fps|pred-fps",
            case=False,
            regex=True
        )
    )
].copy()

fingerprint_tables.to_csv(
    CODE_DIR / "16_FINGERPRINT_DATASET_INVENTORY.csv",
    index=False
)

display(
    fingerprint_tables[
        [
            "tool",
            "relative_path",
            "rows",
            "columns",
            "numeric_fingerprint_like_columns",
            "candidate_identifier_columns"
        ]
    ]
)

# ======================================================================
# 17. RECOVER ORIGINAL SIRIUS DEFINITION TABLES
# ======================================================================

section("RECOVERING ORIGINAL FINGERPRINT DEFINITIONS")

definition_records = []

definition_candidates = unique_data[
    unique_data["filename"].str.contains(
        r"csi_fingerid|final_fingerprints|"
        r"validation_selected_absindex",
        case=False,
        regex=True
    )
]

for row in definition_candidates.itertuples():

    source = Path(row.absolute_path)

    destination = (
        ROOT / "03_MOLECULAR_FINGERPRINTS"
        / row.tool
        / "ORIGINAL_DEFINITIONS"
        / row.source_label
        / row.relative_path
    )

    try:

        status = verified_copy(
            source,
            destination
        )

        definition_records.append({
            "tool": row.tool,
            "source": str(source),
            "destination": str(destination),
            "sha256": row.sha256,
            "status": status
        })

    except Exception as e:

        record_error(
            "fingerprint_definition_copy",
            source,
            e
        )

# Recover previously extracted SIRIUS 6 definitions.

sirius6_path = ml_config.get(
    "sirius6_definition_table"
)

sirius6_candidates = []

if sirius6_path:

    path = Path(sirius6_path)

    if path.is_file():

        sirius6_candidates.append(path)

previous_sirius_dir = (
    TOX_DIR / "00_INPUT_INVENTORY"
    / "CODE_07_SIRIUS_COMPATIBILITY"
)

if previous_sirius_dir.is_dir():

    sirius6_candidates.extend(
        previous_sirius_dir.rglob(
            "08_CSI_FINGERID_DEFINITIONS_CHARGE_1.csv"
        )
    )

sirius6_candidates = sorted(
    set(sirius6_candidates)
)

for source in sirius6_candidates:

    try:

        table = pd.read_csv(source)

        required = {
            "absoluteIndex",
            "relativeIndex",
            "description"
        }

        if not required.issubset(
            table.columns
        ):

            continue

        if len(table) != 5000:

            continue

        if not table[
            "absoluteIndex"
        ].is_unique:

            continue

        if not table[
            "relativeIndex"
        ].is_unique:

            continue

        relative_indices = pd.to_numeric(
            table["relativeIndex"],
            errors="raise"
        )

        if set(relative_indices) != set(
            range(5000)
        ):

            continue

        digest = sha256_file(source)

        destination = (
            ROOT / "03_MOLECULAR_FINGERPRINTS"
            / "SIRIUS6_DEFINITIONS"
            / (
                "SIRIUS6_POSITIVE_"
                + digest[:12]
                + ".csv"
            )
        )

        status = verified_copy(
            source,
            destination
        )

        definition_records.append({
            "tool": "SIRIUS6",
            "source": str(source),
            "destination": str(destination),
            "sha256": digest,
            "status": status
        })

    except Exception as e:

        record_error(
            "SIRIUS6_definition_recovery",
            source,
            e
        )

definitions_df = pd.DataFrame(
    definition_records
)

definitions_df.to_csv(
    CODE_DIR / "17_RECOVERED_FINGERPRINT_DEFINITIONS.csv",
    index=False
)

display(definitions_df)

# ======================================================================
# 18. INSPECT MLINVITROTOX ASSAY-SPECIFIC DATA
# ======================================================================

section("RECOVERING ALL MLINVITROTOX ASSAY DATA")

assay_records = []
assay_chemical_records = []
assay_feature_records = []

model_sources = [
    source
    for source in SOURCE_ROOTS
    if source["tool"] == "MLinvitroTox"
    and source["label"] == "PRETRAINED_MODELS"
]

seen_assay_keys = set()

for source in model_sources:

    model_root = Path(source["path"])

    chemical_files = sorted(
        model_root.rglob(
            "selected_chemicals.csv"
        )
    )

    log(
        f"Assay chemical files: {len(chemical_files)}"
    )

    for chemical_file in chemical_files:

        assay_root = chemical_file.parent

        assay_id = assay_root.name

        assay_key = str(
            assay_root.relative_to(model_root)
        )

        if assay_key in seen_assay_keys:

            continue

        seen_assay_keys.add(assay_key)

        feature_files = list(
            assay_root.rglob(
                "selected_features.csv"
            )
        )

        prediction_models = list(
            assay_root.rglob(
                "best_estimator_full_data.joblib"
            )
        )

        preprocessing_models = list(
            assay_root.rglob(
                "preprocessing_model.joblib"
            )
        )

        record = {
            "assay_id": assay_id,
            "assay_key": assay_key,
            "assay_directory": str(assay_root),
            "selected_chemical_file":
                str(chemical_file),
            "selected_feature_files":
                len(feature_files),
            "prediction_models":
                len(prediction_models),
            "preprocessing_models":
                len(preprocessing_models),
            "complete_bundle": (
                len(feature_files) == 1
                and len(prediction_models) == 1
                and len(preprocessing_models) == 1
            )
        }

        try:

            chemicals = pd.read_csv(
                chemical_file
            )

            record["selected_chemical_rows"] = (
                len(chemicals)
            )

            record["selected_chemical_columns"] = (
                ";".join(
                    map(str, chemicals.columns)
                )
            )

            record["candidate_target_columns"] = (
                ";".join([
                    str(column)
                    for column in chemicals.columns
                    if TARGET_PATTERN.search(
                        str(column)
                    )
                ])
            )

            chemicals.insert(
                0, "_source_assay_id", assay_id
            )

            chemicals.insert(
                1, "_source_assay_key", assay_key
            )

            assay_chemical_records.append(
                chemicals
            )

            destination = (
                ROOT
                / "01_EXPERIMENTAL_TOXICITY_DATA"
                / "MLinvitroTox"
                / "ASSAY_SELECTED_CHEMICALS"
                / assay_key
                / "selected_chemicals.csv"
            )

            verified_copy(
                chemical_file,
                destination
            )

        except Exception as e:

            record_error(
                "assay_chemical_inspection",
                chemical_file,
                e
            )

        if len(feature_files) == 1:

            try:

                selected = pd.read_csv(
                    feature_files[0]
                )

                record[
                    "selected_feature_rows"
                ] = len(selected)

                selected.insert(
                    0,
                    "_source_assay_id",
                    assay_id
                )

                selected.insert(
                    1,
                    "_source_assay_key",
                    assay_key
                )

                assay_feature_records.append(
                    selected
                )

                destination = (
                    ROOT
                    / "03_MOLECULAR_FINGERPRINTS"
                    / "MLinvitroTox"
                    / "ASSAY_SELECTED_FEATURES"
                    / assay_key
                    / "selected_features.csv"
                )

                verified_copy(
                    feature_files[0],
                    destination
                )

            except Exception as e:

                record_error(
                    "assay_feature_inspection",
                    feature_files[0],
                    e
                )

        assay_records.append(record)

assay_df = pd.DataFrame(assay_records)

assay_df.to_csv(
    CODE_DIR / "18_MLINVITROTOX_ASSAY_INVENTORY.csv",
    index=False
)

if assay_chemical_records:

    all_assay_chemicals = pd.concat(
        assay_chemical_records,
        ignore_index=True,
        sort=False
    )

    all_assay_chemicals.to_csv(
        ROOT / "01_EXPERIMENTAL_TOXICITY_DATA"
        / "MLinvitroTox"
        / "ALL_ASSAY_SELECTED_CHEMICALS_RAW.csv",
        index=False
    )

    log(
        "Combined assay chemical records: "
        + str(len(all_assay_chemicals))
    )

    log(
        "Selected chemical table columns: "
        + str(
            all_assay_chemicals.columns.tolist()
        )
    )

    display(
        all_assay_chemicals.head(20)
    )

else:

    all_assay_chemicals = pd.DataFrame()

if assay_feature_records:

    all_assay_features = pd.concat(
        assay_feature_records,
        ignore_index=True,
        sort=False
    )

    all_assay_features.to_csv(
        ROOT / "03_MOLECULAR_FINGERPRINTS"
        / "MLinvitroTox"
        / "ALL_ASSAY_SELECTED_FEATURES_RAW.csv",
        index=False
    )

else:

    all_assay_features = pd.DataFrame()

display(assay_df.head(20))

# ======================================================================
# 19. IDENTIFY ORIGINAL SPECTRAL VALIDATION RESOURCES
# ======================================================================

section("IDENTIFYING ORIGINAL SPECTRAL VALIDATION DATA")

spectral_candidates = unique_data[
    (
        unique_data["extension"].isin(
            [".mgf", ".msp", ".ms", ".fpt"]
        )
    )
    |
    (
        unique_data["relative_path"].str.contains(
            r"massbank|validation|spectral|"
            r"exampledata|pred-fps",
            case=False,
            regex=True
        )
    )
].copy()

spectral_candidates.to_csv(
    CODE_DIR / "19_SPECTRAL_VALIDATION_FILE_INVENTORY.csv",
    index=False
)

display(
    spectral_candidates[
        [
            "tool",
            "relative_path",
            "extension",
            "size_MB"
        ]
    ].head(100)
)

# ======================================================================
# 20. EXTRACT MASSBANK ACCESSION CANDIDATES
# ======================================================================

section("SEARCHING FOR MASSBANK SPECTRAL IDENTIFIERS")

# This is an initial identifier search.
# Candidate accessions must be verified against
# the actual MassBank records before use.

accession_pattern = re.compile(
    r"(?<![A-Za-z0-9])"
    r"(?:"
    r"MSBNK-[A-Za-z0-9_.-]+"
    r"|[A-Z]{2,4}\d{5,8}"
    r")"
    r"(?![A-Za-z0-9])"
)

accession_records = []

for row in spectral_candidates.itertuples():

    path = Path(row.absolute_path)

    if path.suffix.lower() not in {
        ".csv", ".tsv", ".txt",
        ".mgf", ".msp", ".ms"
    }:

        continue

    # Restrict scanning to candidate spectral
    # files no larger than 100 MB.

    if path.stat().st_size > 100 * 1024**2:

        continue

    try:

        found = set()

        with open(
            path,
            "r",
            errors="replace"
        ) as f:

            for line in f:

                found.update(
                    accession_pattern.findall(line)
                )

        for accession in sorted(found):

            accession_records.append({
                "tool": row.tool,
                "source_file": row.relative_path,
                "candidate_accession": accession,
                "massbank_verified": False
            })

    except Exception as e:

        record_error(
            "spectral_identifier_search",
            path,
            e
        )

accession_df = pd.DataFrame(
    accession_records,
    columns=[
        "tool",
        "source_file",
        "candidate_accession",
        "massbank_verified"
    ]
)

accession_df.to_csv(
    CODE_DIR / "20_CANDIDATE_MASSBANK_ACCESSIONS.csv",
    index=False
)

log(
    "Candidate accession records: "
    + str(len(accession_df))
)

display(accession_df.head(30))

# ======================================================================
# 21. INVENTORY ORIGINAL ARCHIVE CONTENTS
# ======================================================================

section("INSPECTING ORIGINAL ARCHIVE CONTENTS")

archive_records = []

archive_candidates = unique_data[
    unique_data["extension"].isin(
        ARCHIVE_EXTENSIONS
    )
]

for row in archive_candidates.itertuples():

    path = Path(row.absolute_path)

    try:

        if zipfile.is_zipfile(path):

            with zipfile.ZipFile(path) as z:

                for member in z.infolist():

                    if member.is_dir():

                        continue

                    archive_records.append({
                        "tool": row.tool,
                        "archive": str(path),
                        "member": member.filename,
                        "size_bytes": member.file_size
                    })

        elif tarfile.is_tarfile(path):

            with tarfile.open(path, "r:*") as t:

                for member in t:

                    if member.isfile():

                        archive_records.append({
                            "tool": row.tool,
                            "archive": str(path),
                            "member": member.name,
                            "size_bytes": member.size
                        })

    except Exception as e:

        record_error(
            "archive_inventory",
            path,
            e
        )

archive_df = pd.DataFrame(
    archive_records
)

archive_df.to_csv(
    CODE_DIR / "21_ORIGINAL_ARCHIVE_CONTENTS.csv",
    index=False
)

if len(archive_df):

    display(archive_df.head(50))

# ======================================================================
# 22. INSPECT ORIGINAL MODEL TRAINING CODE
# ======================================================================

section("INSPECTING ORIGINAL MODEL TRAINING IMPLEMENTATIONS")

source_code = inventory_df[
    inventory_df["extension"].isin(
        [".py", ".r", ".rmd", ".ipynb"]
    )
].copy()

training_patterns = re.compile(
    r"read_csv|read\.csv|read\.table|"
    r"read_parquet|readRDS|read_rds|"
    r"read_excel|read\.xlsx|"
    r"load_data|load_dataset|"
    r"train_test_split|"
    r"createDataPartition|"
    r"GroupKFold|StratifiedKFold|"
    r"XGBClassifier|XGBRegressor|"
    r"xgbDART|"
    r"absoluteIndex|"
    r"selected_features|"
    r"selected_chemicals|"
    r"hitcall|LC50|EC50|"
    r"massbank|invitroDB|"
    r"target_variable|"
    r"training_true-fps|"
    r"validation_sirius-pred-fps",
    re.IGNORECASE
)

source_evidence = []
function_records = []

seen_code_hashes = set()

for row in source_code.itertuples():

    path = Path(row.absolute_path)

    try:

        digest = sha256_file(path)

        key = (row.tool, digest)

        if key in seen_code_hashes:

            continue

        seen_code_hashes.add(key)

        if path.suffix.lower() == ".ipynb":

            notebook = json.loads(
                path.read_text(
                    errors="replace"
                )
            )

            text = "\n".join(
                "".join(cell.get("source", []))
                for cell in notebook.get(
                    "cells", []
                )
                if cell.get("cell_type") == "code"
            )

        else:

            text = path.read_text(
                errors="replace"
            )

        lines = text.splitlines()

        matched = set()

        for i, line in enumerate(lines):

            if training_patterns.search(line):

                matched.update(
                    range(
                        max(0, i - 2),
                        min(len(lines), i + 3)
                    )
                )

        for i in sorted(matched):

            source_evidence.append({
                "tool": row.tool,
                "source_file": row.relative_path,
                "absolute_path": str(path),
                "line_number": i + 1,
                "source_line": lines[i]
            })

        if path.suffix.lower() == ".py":

            try:

                tree = ast.parse(text)

                for node in ast.walk(tree):

                    if isinstance(
                        node,
                        (
                            ast.FunctionDef,
                            ast.AsyncFunctionDef
                        )
                    ):

                        function_records.append({
                            "tool": row.tool,
                            "source_file":
                                row.relative_path,
                            "function": node.name,
                            "line_number": node.lineno,
                            "docstring":
                                ast.get_docstring(node)
                        })

            except SyntaxError:

                pass

        # Preserve original source files.

        destination = (
            ROOT / "11_ORIGINAL_REPOSITORIES"
            / row.tool
            / "RECOVERED_SOURCE_CODE"
            / row.source_label
            / row.relative_path
        )

        verified_copy(
            path,
            destination
        )

    except Exception as e:

        record_error(
            "training_source_inspection",
            path,
            e
        )

source_evidence_df = pd.DataFrame(
    source_evidence
)

function_df = pd.DataFrame(
    function_records
)

source_evidence_df.to_csv(
    CODE_DIR / "22_ORIGINAL_TRAINING_SOURCE_EVIDENCE.csv",
    index=False
)

function_df.to_csv(
    CODE_DIR / "23_ORIGINAL_FUNCTION_INVENTORY.csv",
    index=False
)

log(
    "Relevant source code lines: "
    + str(len(source_evidence_df))
)

# ======================================================================
# 23. IDENTIFY EXTERNAL DATA DEPENDENCIES
# ======================================================================

section("IDENTIFYING EXTERNAL TRAINING DATA DEPENDENCIES")

external_dependencies = []

url_pattern = re.compile(
    r"https?://[^\s\"'<>]+"
)

for row in source_evidence_df.itertuples():

    for url in url_pattern.findall(
        row.source_line
    ):

        external_dependencies.append({
            "tool": row.tool,
            "source_file": row.source_file,
            "line_number": row.line_number,
            "url": url.rstrip("),.;")
        })

external_df = pd.DataFrame(
    external_dependencies,
    columns=[
        "tool",
        "source_file",
        "line_number",
        "url"
    ]
).drop_duplicates()

external_df.to_csv(
    CODE_DIR / "24_EXTERNAL_DATA_DEPENDENCIES.csv",
    index=False
)

display(external_df.head(50))

# ======================================================================
# 24. RECOVER DATA FILES INTO THE NEW STUDY
# ======================================================================

section("PRESERVING ORIGINAL TRAINING AND VALIDATION DATA")

recovered_data_records = []

for row in unique_data.itertuples():

    source = Path(row.absolute_path)

    categories = row.candidate_categories

    # Assay-specific selected chemical and feature
    # files have already been recovered separately.

    if source.name in {
        "selected_chemicals.csv",
        "selected_features.csv"
    }:

        continue

    destinations = []

    # Preserve all candidate tabular datasets,
    # including files with unrecognized target names.

    if row.extension in TABLE_EXTENSIONS:

        destinations.append(
            ROOT
            / "01_EXPERIMENTAL_TOXICITY_DATA"
            / row.tool
            / "ORIGINAL_CANDIDATE_DATA"
        )

    if "FINGERPRINT_DATA" in categories:

        destinations.append(
            ROOT
            / "03_MOLECULAR_FINGERPRINTS"
            / row.tool
            / "ORIGINAL_DATA"
        )

    if "DATA_PARTITION_INFORMATION" in categories:

        destinations.append(
            ROOT
            / "04_DATA_SPLITS"
            / row.tool
            / "ORIGINAL_DATA"
        )

    if "VALIDATION_DATA" in categories:

        destinations.append(
            ROOT
            / "06_SPECTRAL_VALIDATION"
            / row.tool
            / "ORIGINAL_DATA"
        )

    if (
        row.extension in {
            ".mgf", ".msp", ".ms", ".fpt"
        }
        or "POTENTIAL_SPECTRAL_DATA" in categories
    ):

        destinations.append(
            ROOT
            / "02_MASSBANK_SPECTRA"
            / row.tool
            / "ORIGINAL_CANDIDATE_RESOURCES"
        )

    if row.extension in ARCHIVE_EXTENSIONS:

        destinations.append(
            ROOT
            / "11_ORIGINAL_REPOSITORIES"
            / row.tool
            / "DATA_ARCHIVES"
        )

    # Store one verified physical copy per file
    # here to avoid unnecessary Drive duplication.
    # Other categories remain recorded in the manifest.

    if not destinations:

        continue

    destination = (
        destinations[0]
        / row.source_label
        / row.relative_path
    )

    try:

        status = verified_copy(
            source,
            destination
        )

        recovered_data_records.append({
            "tool": row.tool,
            "source_label": row.source_label,
            "relative_path": row.relative_path,
            "source": str(source),
            "destination": str(destination),
            "candidate_categories": categories,
            "other_relevant_directories":
                ";".join(
                    map(str, destinations[1:])
                ),
            "size_MB": row.size_MB,
            "sha256": row.sha256,
            "status": status
        })

    except Exception as e:

        record_error(
            "original_data_recovery",
            source,
            e
        )

recovered_data_df = pd.DataFrame(
    recovered_data_records
)

recovered_data_df.to_csv(
    CODE_DIR / "25_RECOVERED_DATA_MANIFEST.csv",
    index=False
)

# ======================================================================
# 25. IDENTIFY KEY DATASETS FOR BOTH TOOLS
# ======================================================================

section("KEY DATASETS FOR MODEL RETRAINING")

key_patterns = {
    "MS2Tox": [
        "fish",
        "lc50",
        "ec50",
        "algae",
        "daphnia",
        "waterflea",
        "training",
        "validation",
        "finalmodeldata"
    ],
    "MLinvitroTox": [
        "training_true-fps",
        "validation_true-fps",
        "validation_sirius-pred-fps",
        "application_sirius-pred-fps",
        "chemical_list_toxcast",
        "massbank_published",
        "hitcall",
        "invitrodb",
        "assay",
        "toxcast"
    ]
}

key_records = []

for tool, patterns in key_patterns.items():

    subset = successful_tables[
        successful_tables["tool"].eq(tool)
    ]

    for row in subset.itertuples():

        text = row.relative_path.lower()

        matches = [
            pattern
            for pattern in patterns
            if pattern in text
        ]

        if matches:

            key_records.append({
                "tool": tool,
                "relative_path": row.relative_path,
                "absolute_path": row.absolute_path,
                "rows": row.rows,
                "columns": row.columns,
                "matched_keywords": ";".join(matches),
                "candidate_target_columns":
                    row.candidate_target_columns,
                "candidate_identifier_columns":
                    row.candidate_identifier_columns,
                "numeric_fingerprint_like_columns":
                    row.numeric_fingerprint_like_columns
            })

key_df = pd.DataFrame(key_records)

key_df.to_csv(
    CODE_DIR / "26_KEY_RETRAINING_DATASETS.csv",
    index=False
)

for tool in ["MS2Tox", "MLinvitroTox"]:

    log(f"\n{tool}: key recovered datasets")

    if len(key_df):

        display(
            key_df[
                key_df["tool"].eq(tool)
            ][
                [
                    "relative_path",
                    "rows",
                    "columns",
                    "candidate_target_columns",
                    "candidate_identifier_columns"
                ]
            ]
        )

# ======================================================================
# 26. PRELIMINARY DATA AVAILABILITY ASSESSMENT
# ======================================================================

section("COMPARING DATA AVAILABILITY FOR BOTH TOOLS")

comparison_records = []

for tool in ["MS2Tox", "MLinvitroTox"]:

    tool_files = unique_data[
        unique_data["tool"].eq(tool)
    ]

    tool_tables = successful_tables[
        successful_tables["tool"].eq(tool)
    ]

    tool_targets = potential_targets[
        potential_targets["tool"].eq(tool)
    ]

    tool_fingerprints = fingerprint_tables[
        fingerprint_tables["tool"].eq(tool)
    ]

    tool_spectral = spectral_candidates[
        spectral_candidates["tool"].eq(tool)
    ]

    tool_recovered = (
        recovered_data_df[
            recovered_data_df["tool"].eq(tool)
        ]
        if len(recovered_data_df)
        else pd.DataFrame()
    )

    comparison_records.append({
        "tool": tool,

        "registered_sources": sum(
            source["tool"] == tool
            for source in SOURCE_ROOTS
        ),

        "unique_candidate_data_files":
            len(tool_files),

        "successfully_inspected_tables":
            len(tool_tables),

        "tables_with_candidate_targets":
            len(tool_targets),

        "candidate_fingerprint_tables":
            len(tool_fingerprints),

        "candidate_spectral_validation_files":
            len(tool_spectral),

        "verified_data_files_preserved":
            len(tool_recovered),

        "candidate_massbank_accessions":
            int(
                accession_df.loc[
                    accession_df["tool"].eq(tool),
                    "candidate_accession"
                ].nunique()
            ),

        "experimental_target_semantics_verified":
            False,

        "original_partitions_verified":
            False,

        "spectral_validation_records_verified":
            False,

        "ready_for_model_training":
            False
    })

comparison_df = pd.DataFrame(
    comparison_records
)

comparison_df.to_csv(
    CODE_DIR / "27_MS2TOX_VS_MLINVITROTOX_DATA_AVAILABILITY.csv",
    index=False
)

display(comparison_df.T)

# ======================================================================
# 27. SAVE RECOVERY ERRORS AND SOURCE PROVENANCE
# ======================================================================

section("SAVING SOURCE PROVENANCE AND RECOVERY ERRORS")

pd.DataFrame(
    SOURCE_ROOTS
).to_csv(
    CODE_DIR / "28_REGISTERED_SOURCE_DIRECTORIES.csv",
    index=False
)

pd.DataFrame(
    RECOVERY_RECORDS
).to_csv(
    CODE_DIR / "29_REPOSITORY_RECOVERY_MANIFEST.csv",
    index=False
)

error_df = pd.DataFrame(
    ERRORS,
    columns=[
        "stage",
        "source",
        "error"
    ]
)

error_df.to_csv(
    CODE_DIR / "30_RECOVERY_ERRORS.csv",
    index=False
)

log(
    f"Recorded warnings/errors: {len(error_df)}"
)

if len(error_df):

    display(error_df.head(30))

# ======================================================================
# 28. FINAL SUMMARY
# ======================================================================

section("CODE 1 FINAL SUMMARY")

summary = {
    "run_id": RUN_ID,

    "study_directory": str(ROOT),

    "MS2Tox_repository_available":
        any(
            source["tool"] == "MS2Tox"
            for source in SOURCE_ROOTS
        ),

    "MS2Tox_repository_commit":
        repository_commit(ms2tox_repo)
        if ms2tox_repo.is_dir()
        else None,

    "MLinvitroTox_package_source_available":
        ml_source_available,

    "MLinvitroTox_model_archive_available":
        len(model_archives) > 0,

    "MLinvitroTox_extracted_models_available":
        ml_models_available,

    "MLinvitroTox_assays_recovered":
        int(
            assay_df["assay_id"].nunique()
        )
        if len(assay_df)
        else 0,

    "MLinvitroTox_complete_assay_bundles":
        int(
            assay_df["complete_bundle"].sum()
        )
        if len(assay_df)
        else 0,

    "MLinvitroTox_assay_chemical_records":
        len(all_assay_chemicals),

    "MLinvitroTox_assay_feature_records":
        len(all_assay_features),

    "registered_source_directories":
        len(SOURCE_ROOTS),

    "original_files_inventoried":
        len(inventory_df),

    "unique_candidate_data_files":
        len(unique_data),

    "tables_successfully_inspected":
        len(successful_tables),

    "MS2Tox_candidate_target_tables":
        int(
            potential_targets[
                "tool"
            ].eq("MS2Tox").sum()
        ),

    "MLinvitroTox_candidate_target_tables":
        int(
            potential_targets[
                "tool"
            ].eq("MLinvitroTox").sum()
        ),

    "candidate_fingerprint_tables":
        len(fingerprint_tables),

    "candidate_spectral_validation_files":
        len(spectral_candidates),

    "candidate_massbank_accession_records":
        len(accession_df),

    "original_definition_files_recovered":
        len(definitions_df),

    "unique_SIRIUS6_definition_tables":
        int(
            definitions_df.loc[
                definitions_df["tool"].eq("SIRIUS6"),
                "sha256"
            ].nunique()
        )
        if len(definitions_df)
        else 0,

    "verified_data_files_preserved":
        len(recovered_data_df),

    "original_training_source_evidence_lines":
        len(source_evidence_df),

    "external_data_dependencies_identified":
        len(external_df),

    "full_EPA_database_downloaded":
        False,

    "experimental_target_semantics_verified":
        False,

    "training_partitions_verified":
        False,

    "spectral_validation_data_verified":
        False,

    "serialized_models_executed":
        False,

    "models_trained":
        False,

    "new_SIRIUS_fingerprints_generated":
        False,

    "polymer_toxicity_predictions_generated":
        False,

    "warnings_or_errors":
        len(ERRORS),

    "elapsed_minutes":
        round(
            (time.time() - START_TIME) / 60,
            2
        ),

    "final_status":
        "DATA_RECOVERY_COMPLETED_REVIEW_REQUIRED"
}

summary_df = pd.DataFrame(
    summary.items(),
    columns=["parameter", "value"]
)

display(summary_df)

summary_df.to_csv(
    CODE_DIR / "31_FINAL_CODE_01_SUMMARY.csv",
    index=False
)

save_json(
    summary,
    CODE_DIR / "31_FINAL_CODE_01_SUMMARY.json"
)

# ======================================================================
# 29. SAVE CONFIGURATION FOR CODE 2
# ======================================================================

configuration = {
    "run_id": RUN_ID,

    "study_directory": str(STUDY_DIR),

    "toxicity_directory": str(TOX_DIR),

    "development_directory": str(ROOT),

    "local_workspace": str(LOCAL_ROOT),

    "code_01_output_directory": str(CODE_DIR),

    "registered_sources": SOURCE_ROOTS,

    "original_file_inventory": str(
        CODE_DIR
        / "06_COMPLETE_FILE_INVENTORY.csv"
    ),

    "dataset_schema_inventory": str(
        CODE_DIR
        / "11_DATASET_SCHEMA_INVENTORY.csv"
    ),

    "all_dataset_columns": str(
        CODE_DIR
        / "12_ALL_DATASET_COLUMNS.csv"
    ),

    "candidate_target_profiles": str(
        CODE_DIR
        / "13_CANDIDATE_TARGET_PROFILES.csv"
    ),

    "potential_toxicity_datasets": str(
        CODE_DIR
        / "15_POTENTIAL_TOXICITY_DATASETS.csv"
    ),

    "fingerprint_dataset_inventory": str(
        CODE_DIR
        / "16_FINGERPRINT_DATASET_INVENTORY.csv"
    ),

    "fingerprint_definition_inventory": str(
        CODE_DIR
        / "17_RECOVERED_FINGERPRINT_DEFINITIONS.csv"
    ),

    "mlinvitrotox_assay_inventory": str(
        CODE_DIR
        / "18_MLINVITROTOX_ASSAY_INVENTORY.csv"
    ),

    "spectral_validation_inventory": str(
        CODE_DIR
        / "19_SPECTRAL_VALIDATION_FILE_INVENTORY.csv"
    ),

    "candidate_massbank_accessions": str(
        CODE_DIR
        / "20_CANDIDATE_MASSBANK_ACCESSIONS.csv"
    ),

    "original_training_source_evidence": str(
        CODE_DIR
        / "22_ORIGINAL_TRAINING_SOURCE_EVIDENCE.csv"
    ),

    "recovered_data_manifest": str(
        CODE_DIR
        / "25_RECOVERED_DATA_MANIFEST.csv"
    ),

    "key_retraining_datasets": str(
        CODE_DIR
        / "26_KEY_RETRAINING_DATASETS.csv"
    ),

    "data_availability_comparison": str(
        CODE_DIR
        / "27_MS2TOX_VS_MLINVITROTOX_DATA_AVAILABILITY.csv"
    ),

    "recovery_errors": str(
        CODE_DIR
        / "30_RECOVERY_ERRORS.csv"
    ),

    "final_summary": str(
        CODE_DIR
        / "31_FINAL_CODE_01_SUMMARY.json"
    )
}

save_json(
    configuration,
    ROOT / "00_DATA_INVENTORY"
    / "LATEST_CODE_01_CONFIGURATION.json"
)

save_json(
    summary,
    ROOT / "00_DATA_INVENTORY"
    / "LATEST_CODE_01_SUMMARY.json"
)

# ======================================================================
# 30. COMPLETION
# ======================================================================

section("CODE 1 COMPLETED")

log("Results saved to:")
log(CODE_DIR)

log("\nImportant output files:")

for filename in [
    "11_DATASET_SCHEMA_INVENTORY.csv",
    "13_CANDIDATE_TARGET_PROFILES.csv",
    "15_POTENTIAL_TOXICITY_DATASETS.csv",
    "16_FINGERPRINT_DATASET_INVENTORY.csv",
    "18_MLINVITROTOX_ASSAY_INVENTORY.csv",
    "19_SPECTRAL_VALIDATION_FILE_INVENTORY.csv",
    "22_ORIGINAL_TRAINING_SOURCE_EVIDENCE.csv",
    "25_RECOVERED_DATA_MANIFEST.csv",
    "26_KEY_RETRAINING_DATASETS.csv",
    "27_MS2TOX_VS_MLINVITROTOX_DATA_AVAILABILITY.csv",
    "30_RECOVERY_ERRORS.csv",
    "31_FINAL_CODE_01_SUMMARY.csv"
]:

    log(filename)

log("\nNo original datasets modified.")
log("No experimental targets transformed.")
log("No serialized models executed.")
log("No model training performed.")
log("No new SIRIUS fingerprints generated.")
log("No polymer toxicity predictions performed.")

log("\nREADY FOR CODE 2: DATASET VERIFICATION")
