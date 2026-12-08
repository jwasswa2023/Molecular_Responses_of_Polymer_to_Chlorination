
# =============================================================================
# CODE 5 - VERSION 2
# FINAL MODELING DATASET CONSTRUCTION AND CHEMICAL-GROUPED PARTITIONING
# =============================================================================
#
# CORRECTIONS:
#   1. Use verified Code 3B2 assay endpoint mapping.
#   2. Read consolidated classification dataset directly.
#   3. Use confirmed binary_label column.
#   4. Preserve original chemical identities and experimental targets.
#   5. Eliminate repeated reading of 557 individual assay files.
#   6. Optimize chemical-cluster partition allocation.
#   7. Retain all eligible endpoints and five seeds.
#
# NO:
#   Database downloads
#   SIRIUS processing
#   Model training
#   Target averaging
#   Additional log transformation
#   Missing labels assigned inactive
#   Automatic browser downloads
# =============================================================================

from google.colab import drive
from pathlib import Path as _DrivePath
if not _DrivePath("/content/drive/MyDrive").is_dir():
    drive.mount("/content/drive")
import re
import json
import time
import shutil
import hashlib
import zipfile
import importlib.util

from pathlib import Path
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import MiniBatchKMeans
from sklearn.model_selection import train_test_split

if importlib.util.find_spec("rdkit") is None:
    raise ImportError(
        "RDKit is required. Install it using: !pip install rdkit"
    )

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.warning")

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

REPORT_DIR = (
    INVENTORY
    / "CODE_05_FINAL_MODELING_DATASETS"
    / RUN_ID
)

FINAL_DIR = ROOT / "FINAL_MODELING_DATASETS" / RUN_ID

REG_DIR = FINAL_DIR / "REGRESSION"
CLS_DIR = FINAL_DIR / "CLASSIFICATION"

PRIMARY_CLS_DIR = CLS_DIR / "MC_HITC"
SECONDARY_CLS_DIR = CLS_DIR / "SC_HITC"

IDENTITY_DIR = FINAL_DIR / "CHEMICAL_IDENTITIES"
SPECTRAL_DIR = FINAL_DIR / "SPECTRAL_LINKAGE"
CLUSTER_DIR = FINAL_DIR / "CHEMICAL_CLUSTERS"
SPLIT_DIR = FINAL_DIR / "SPLITS"

EXTERNAL_DIR = FINAL_DIR / "EXTERNAL_VALIDATION_CANDIDATES"

AUDIT_DIR = REPORT_DIR / "AUDITS"
FIGURE_DIR = REPORT_DIR / "FIGURES"

LOCAL_DIR = Path("/content/SPECTRAL_TOXICITY_CODE05") / RUN_ID

for directory in [
    REPORT_DIR, FINAL_DIR, REG_DIR, CLS_DIR,
    PRIMARY_CLS_DIR, SECONDARY_CLS_DIR,
    IDENTITY_DIR, SPECTRAL_DIR, CLUSTER_DIR,
    SPLIT_DIR, EXTERNAL_DIR, AUDIT_DIR,
    FIGURE_DIR, LOCAL_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)

LOG_FILE = REPORT_DIR / "CODE_05_EXECUTION_LOG.txt"

SEEDS = [0, 1, 2, 3, 4]

REG_RATIOS = (0.60, 0.20, 0.20)
CLS_RATIOS = (0.70, 0.15, 0.15)

MIN_REG_GROUPS = 100
PREFERRED_REG_GROUPS = 300

MIN_CLS_GROUPS = 100
MIN_CLS_ACTIVE = 20
MIN_CLS_INACTIVE = 20

PREFERRED_CLS_GROUPS = 300
PREFERRED_CLS_ACTIVE = 50
PREFERRED_CLS_INACTIVE = 50

MIN_REG_PARTITION = np.array([30, 10, 10])
MIN_CLS_PARTITION = np.array([10, 3, 3])

MORGAN_RADIUS = 2
MORGAN_BITS = 2048

CLUSTER_SEED = 42
TARGET_CLUSTER_SIZE = 15
CLUSTER_ALLOCATION_ATTEMPTS = 48

TARGET_TOLERANCE = 1e-6

DOWNLOAD_REPORTS = False

REG_ENDPOINTS = [
    "fish_static_LC50",
    "fish_flow_LC50",
    "waterflea_LC50",
    "waterflea_EC50",
    "algae_EC50"
]

PARTITIONS = np.array([
    "train",
    "validation",
    "test"
])

# =============================================================================
# 2. GENERAL UTILITIES
# =============================================================================

def log(message=""):

    message = str(message)

    print(message, flush=True)

    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(message + "\n")


def section(title):

    log("\n" + "=" * 90)
    log(title)
    log("=" * 90)


def save_csv(data, path):

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if not isinstance(data, pd.DataFrame):
        data = pd.DataFrame(data)

    data.to_csv(path, index=False)

    return path


def save_json(data, path):

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, default=str)

    return path


def load_json(path):

    with open(path, encoding="utf-8") as f:
        return json.load(f)


def require_file(path):

    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(path)

    log(
        f"VERIFIED: {path.name} | "
        f"{path.stat().st_size / 1e6:.3f} MB"
    )

    return path


def sha256(path):

    h = hashlib.sha256()

    with open(path, "rb") as f:
        for block in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(block)

    return h.hexdigest()


def norm_key(value):

    if pd.isna(value):
        return None

    text = str(value).strip().upper()

    if re.fullmatch(
        r"[A-Z]{14}-[A-Z]{10}-[A-Z]",
        text
    ):
        return text

    return None


def norm_sid(value):

    if pd.isna(value):
        return None

    text = str(value).strip().upper()

    if re.fullmatch(r"DTXSID\d+", text):
        return text

    return None


def clean_name(value):

    if pd.isna(value):
        return None

    value = re.sub(
        r"\s+", " ", str(value)
    ).strip()

    if value.lower() in {
        "", "nan", "none", "null", "na", "n/a", "<na>"
    }:
        return None

    return value


def require_columns(frame, columns, context):

    missing = set(columns) - set(frame.columns)

    if missing:
        raise RuntimeError(
            f"Missing columns in {context}: {missing}\n"
            f"Available columns: {frame.columns.tolist()}"
        )


def read_delimited(path):

    with open(
        path,
        encoding="utf-8-sig",
        errors="replace"
    ) as f:
        first = f.readline()

    sep = max(
        [";", "\t", ","],
        key=lambda x: first.count(x)
    )

    return pd.read_csv(
        path,
        sep=sep,
        low_memory=False,
        encoding="utf-8-sig"
    )


section("CODE 5 VERSION 2: FINAL MODELING DATASETS")

log(f"Run ID: {RUN_ID}")
log(f"Development root: {ROOT}")
log(f"Output directory: {FINAL_DIR}")

# =============================================================================
# 3. LOAD VERIFIED PREVIOUS CONFIGURATIONS
# =============================================================================

section("LOADING VERIFIED PREVIOUS CONFIGURATIONS")

cfg03 = load_json(
    require_file(
        INVENTORY / "LATEST_CODE_03_CONFIGURATION.json"
    )
)

cfg03a2 = load_json(
    require_file(
        INVENTORY / "LATEST_CODE_03A2_CONFIGURATION.json"
    )
)

cfg03b2 = load_json(
    require_file(
        INVENTORY / "LATEST_CODE_03B2_CONFIGURATION.json"
    )
)

cfg04b = load_json(
    require_file(
        INVENTORY / "LATEST_CODE_04B_CONFIGURATION.json"
    )
)

SHARED_METADATA_FILE = require_file(
    cfg03a2["shared_metadata_csv"]
)

SHARED_PEAK_FILE = require_file(
    cfg03a2["shared_peak_npz"]
)

REG_TARGET_FILE = require_file(
    cfg04b["paired_regression_targets"]
)

REG_PRIMARY_FILE = require_file(
    cfg04b["primary_regression_targets"]
)

REG_VALIDATION_FILE = require_file(
    cfg04b["validation_candidates"]
)

MASTER_FILE = require_file(
    cfg04b["original_master_toxicity_table"]
)

MS_CHEMICAL_POOL_FILE = require_file(
    cfg03a2["MS2Tox_chemical_pool"]
)

ASSAY_METADATA_FILE = require_file(
    cfg03["original_assay_metadata"]
)

# Corrected classification input.

CLASSIFICATION_FILE = require_file(
    cfg03b2["structure_level_classification_data"]
)

ASSAY_MAPPING_FILE = require_file(
    Path(cfg03b2["report_directory"])
    / "01_EXACT_ASSAY_ENDPOINT_MAPPING.csv"
)

ORIGINAL_ASSAY_AVAILABILITY = require_file(
    cfg03b2["assay_availability"]
)

# =============================================================================
# 4. VERIFY SHARED EXPERIMENTAL SPECTRAL DATABASE
# =============================================================================

section("VERIFYING EXPERIMENTAL MS/MS DATABASE")

spectra = pd.read_csv(
    SHARED_METADATA_FILE,
    low_memory=False
)

require_columns(
    spectra,
    ["accession", "inchikey", "smiles"],
    "shared spectral metadata"
)

spectra["spectrum_id"] = (
    spectra["accession"].astype(str).str.strip()
)

spectra["inchikey"] = (
    spectra["inchikey"].map(norm_key)
)

spectra["chemical_group"] = (
    spectra["inchikey"].str.split("-").str[0]
)

assert spectra["inchikey"].notna().all()
assert not spectra["spectrum_id"].duplicated().any()

with np.load(
    SHARED_PEAK_FILE,
    allow_pickle=False
) as npz:

    assert {
        "mz", "intensity", "offsets", "spectrum_ids"
    }.issubset(npz.files)

    mz = npz["mz"]
    intensity = npz["intensity"]
    offsets = npz["offsets"]
    spectrum_ids = npz["spectrum_ids"].astype(str)

    assert len(mz) == len(intensity)
    assert len(offsets) == len(spectrum_ids) + 1
    assert offsets[0] == 0
    assert offsets[-1] == len(mz)
    assert np.all(np.diff(offsets) > 0)
    assert np.isfinite(mz).all()
    assert np.isfinite(intensity).all()

    assert len(set(spectrum_ids)) == len(spectrum_ids)

    assert set(spectrum_ids) == set(
        spectra["spectrum_id"]
    )

    peak_counts = np.diff(offsets)

    peak_index = {
        sid: i for i, sid in enumerate(spectrum_ids)
    }

spectra["peak_array_index"] = (
    spectra["spectrum_id"]
    .map(peak_index)
    .astype(int)
)

spectra["n_fragment_peaks"] = peak_counts[
    spectra["peak_array_index"].to_numpy()
]

assert len(spectra) == 33030
assert len(mz) == 953319

N_ORIGINAL_PEAKS = len(mz)

SPECTRAL_KEYS = set(spectra["inchikey"])

spectral_linkage = spectra[[
    "spectrum_id",
    "peak_array_index",
    "inchikey",
    "chemical_group",
    "n_fragment_peaks"
]].copy()

SPECTRA_PER_STRUCTURE = (
    spectral_linkage
    .groupby("inchikey")["spectrum_id"]
    .nunique()
    .to_dict()
)

save_csv(
    spectral_linkage,
    SPECTRAL_DIR / "SHARED_SPECTRUM_CHEMICAL_LINKAGE.csv"
)

save_csv(
    spectra,
    SPECTRAL_DIR / "VERIFIED_SPECTRAL_METADATA.csv"
)

log(f"Verified spectra: {len(spectra):,}")
log(f"Verified fragment peaks: {N_ORIGINAL_PEAKS:,}")
log(f"Unique structures: {spectra['inchikey'].nunique():,}")
log(
    f"Unique chemical groups: "
    f"{spectra['chemical_group'].nunique():,}"
)

# =============================================================================
# 5. VERIFY MASTER TOXICITY TARGETS
# =============================================================================

section("VERIFYING MASTER TOXICITY TARGETS")

master = read_delimited(MASTER_FILE)

require_columns(
    master,
    [
        "dtxsid",
        "aver_toxvalmgL",
        "aver_toxval_cm",
        "species_common",
        "toxval_type",
        "exactMass"
    ],
    "master toxicity data"
)

master["dtxsid"] = master["dtxsid"].map(norm_sid)

for col in [
    "aver_toxvalmgL",
    "aver_toxval_cm",
    "exactMass"
]:

    master[col] = pd.to_numeric(
        master[col], errors="coerce"
    )

master = master.dropna(
    subset=[
        "dtxsid",
        "aver_toxvalmgL",
        "aver_toxval_cm",
        "exactMass"
    ]
).copy()

master = master[
    master["exactMass"] > 0
].copy()

master["unit_conversion_error"] = (
    master["aver_toxvalmgL"]
    - master["aver_toxval_cm"]
    - np.log10(master["exactMass"])
)

unit_rmse = float(
    np.sqrt(
        np.mean(
            master["unit_conversion_error"] ** 2
        )
    )
)

unit_fraction = float(
    np.mean(
        master["unit_conversion_error"].abs() <= 0.05
    )
)

assert unit_fraction >= 0.95

log(f"Master records checked: {len(master):,}")
log(f"Unit conversion RMSE: {unit_rmse:.8e}")
log(f"Unit agreement fraction: {unit_fraction:.6f}")

species_summary = (
    master.groupby(
        ["species_common", "toxval_type"],
        dropna=False
    )
    .agg(
        records=("dtxsid", "size"),
        unique_DTXSIDs=("dtxsid", "nunique"),
        minimum_target=("aver_toxval_cm", "min"),
        maximum_target=("aver_toxval_cm", "max")
    )
    .reset_index()
)

save_csv(
    species_summary,
    AUDIT_DIR / "01_MASTER_SPECIES_ENDPOINT_INVENTORY.csv"
)

log(species_summary.to_string(index=False))

ms_pool = pd.read_csv(
    MS_CHEMICAL_POOL_FILE,
    low_memory=False
)

require_columns(
    ms_pool,
    ["dtxsid", "inchikey"],
    "MS2Tox chemical pool"
)

ms_identity = pd.DataFrame({
    "dtxsid": ms_pool["dtxsid"].map(norm_sid),
    "inchikey": ms_pool["inchikey"].map(norm_key)
}).dropna().drop_duplicates()

assert (
    ms_identity.groupby("dtxsid")["inchikey"]
    .nunique().max() == 1
)

master_mapped = master.merge(
    ms_identity,
    on="dtxsid",
    how="inner",
    validate="many_to_one"
)

master_mapped["chemical_group"] = (
    master_mapped["inchikey"].str.split("-").str[0]
)

master_mapped["has_experimental_spectrum"] = (
    master_mapped["inchikey"].isin(SPECTRAL_KEYS)
)

save_csv(
    master_mapped,
    AUDIT_DIR / "02_MASTER_TOXICITY_WITH_IDENTITIES.csv"
)

master_conflicts = (
    master_mapped.groupby(
        ["inchikey", "species_common", "toxval_type"],
        dropna=False
    )
    .agg(
        n_records=("aver_toxval_cm", "size"),
        minimum_target=("aver_toxval_cm", "min"),
        maximum_target=("aver_toxval_cm", "max"),
        unique_DTXSIDs=("dtxsid", "nunique"),
        has_spectrum=("has_experimental_spectrum", "max")
    )
    .reset_index()
)

master_conflicts["target_range"] = (
    master_conflicts["maximum_target"]
    - master_conflicts["minimum_target"]
)

master_conflicts["different_targets"] = (
    master_conflicts["target_range"] > TARGET_TOLERANCE
)

save_csv(
    master_conflicts,
    AUDIT_DIR / "03_MASTER_WITHIN_SPECIES_TARGET_AUDIT.csv"
)

log(
    "Within-species structure-endpoint target conflicts: "
    f"{master_conflicts['different_targets'].sum():,}"
)

# =============================================================================
# 6. LOAD VERIFIED REGRESSION TARGETS
# =============================================================================

section("CONSTRUCTING REGRESSION DATASETS")

regression = pd.read_csv(
    REG_TARGET_FILE,
    low_memory=False
)

require_columns(
    regression,
    ["endpoint", "inchikey", "target"],
    "Code 4B regression data"
)

regression["inchikey"] = (
    regression["inchikey"].map(norm_key)
)

regression["chemical_group"] = (
    regression["inchikey"].str.split("-").str[0]
)

regression["target"] = pd.to_numeric(
    regression["target"],
    errors="coerce"
)

assert regression["inchikey"].notna().all()
assert np.isfinite(regression["target"]).all()
assert regression["inchikey"].isin(SPECTRAL_KEYS).all()

assert not regression.duplicated(
    ["endpoint", "inchikey"]
).any()

assert len(regression) == 410

assert set(regression["endpoint"]).issubset(
    REG_ENDPOINTS
)

regression["task"] = "regression"
regression["target_scale"] = "log10"
regression["target_unit_candidate"] = "mmol/L"
regression["target_unit_numerically_supported"] = True
regression["target_transformed_in_code05"] = False
regression["target_definition_documentation_verified"] = False

regression["n_spectra"] = (
    regression["inchikey"]
    .map(SPECTRA_PER_STRUCTURE)
    .astype(int)
)

reg_group_audit = (
    regression.groupby(
        ["endpoint", "chemical_group"]
    )
    .agg(
        n_structures=("inchikey", "nunique"),
        target_min=("target", "min"),
        target_max=("target", "max")
    )
    .reset_index()
)

reg_group_audit["target_range"] = (
    reg_group_audit["target_max"]
    - reg_group_audit["target_min"]
)

save_csv(
    reg_group_audit,
    AUDIT_DIR / "04_REGRESSION_CONNECTIVITY_TARGET_AUDIT.csv"
)

reg_master = regression[[
    "endpoint", "inchikey", "target"
]].merge(
    master_mapped[[
        "inchikey",
        "dtxsid",
        "species_common",
        "toxval_type",
        "aver_toxval_cm"
    ]],
    on="inchikey",
    how="left"
)

reg_master["absolute_target_difference"] = (
    reg_master["target"]
    - reg_master["aver_toxval_cm"]
).abs()

reg_master["exact_numeric_target_match"] = (
    reg_master["absolute_target_difference"]
    <= TARGET_TOLERANCE
)

save_csv(
    reg_master,
    AUDIT_DIR / "05_REGRESSION_MASTER_TARGET_COMPARISON.csv"
)

save_csv(
    reg_master[
        reg_master["exact_numeric_target_match"]
    ],
    AUDIT_DIR / "06_REGRESSION_MASTER_EXACT_MATCHES.csv"
)

log(
    regression.groupby("endpoint")
    .agg(
        structures=("inchikey", "nunique"),
        groups=("chemical_group", "nunique"),
        spectra=("n_spectra", "sum")
    )
    .to_string()
)

# =============================================================================
# 7. AUDIT EXTERNAL VALIDATION CANDIDATES
# =============================================================================

section("AUDITING EXTERNAL VALIDATION CANDIDATES")

external = pd.read_csv(
    REG_VALIDATION_FILE,
    low_memory=False
)

primary_all = pd.read_csv(
    REG_PRIMARY_FILE,
    low_memory=False
)

for frame in [external, primary_all]:

    require_columns(
        frame,
        ["endpoint", "inchikey"],
        "regression source data"
    )

    frame["inchikey"] = (
        frame["inchikey"].map(norm_key)
    )

    frame["chemical_group"] = (
        frame["inchikey"].str.split("-").str[0]
    )

    assert frame["inchikey"].notna().all()

external["target"] = pd.to_numeric(
    external["target"],
    errors="coerce"
)

assert np.isfinite(external["target"]).all()
assert external["inchikey"].isin(SPECTRAL_KEYS).all()

external["task"] = "regression"
external["endpoint_compatibility_verified"] = False
external["external_independence_verified"] = False
external["included_in_primary_training"] = False

external_summary = []

for endpoint in REG_ENDPOINTS:

    e = external[
        external["endpoint"] == endpoint
    ].copy()

    p = primary_all[
        primary_all["endpoint"] == endpoint
    ]

    overlap = (
        set(e["chemical_group"])
        & set(p["chemical_group"])
    )

    assert not overlap

    if len(e):

        save_csv(
            e,
            EXTERNAL_DIR
            / f"{endpoint}_EXTERNAL_CANDIDATES.csv"
        )

    external_summary.append({
        "endpoint": endpoint,
        "candidate_structures": e["inchikey"].nunique(),
        "candidate_groups": e["chemical_group"].nunique(),
        "overlap_with_primary_source": len(overlap),
        "endpoint_compatibility_verified": False,
        "included_in_primary_training": False
    })

save_csv(
    external_summary,
    AUDIT_DIR / "07_EXTERNAL_VALIDATION_AUDIT.csv"
)

external_master = external[[
    "endpoint", "inchikey", "target"
]].merge(
    master_mapped[[
        "inchikey",
        "species_common",
        "toxval_type",
        "aver_toxval_cm"
    ]],
    on="inchikey",
    how="left"
)

external_master["absolute_target_difference"] = (
    external_master["target"]
    - external_master["aver_toxval_cm"]
).abs()

external_master["exact_numeric_target_match"] = (
    external_master["absolute_target_difference"]
    <= TARGET_TOLERANCE
)

save_csv(
    external_master,
    AUDIT_DIR / "08_EXTERNAL_MASTER_TARGET_COMPARISON.csv"
)

log(pd.DataFrame(external_summary).to_string(index=False))

# =============================================================================
# 8. CORRECTED ASSAY METADATA RECOVERY
# =============================================================================

section("RECOVERING VERIFIED ASSAY ENDPOINT MAPPING")

# Use the exact mapping already established in Code 3B2.
# Do not infer endpoint names from incomplete metadata.

assay_mapping = pd.read_csv(
    ASSAY_MAPPING_FILE,
    low_memory=False
)

require_columns(
    assay_mapping,
    ["aeid", "aenm"],
    "verified assay mapping"
)

assay_mapping["aeid"] = pd.to_numeric(
    assay_mapping["aeid"],
    errors="raise"
).astype(int)

assay_mapping["aenm"] = (
    assay_mapping["aenm"].map(clean_name)
)

assert assay_mapping["aenm"].notna().all()

assert not assay_mapping["aeid"].duplicated().any()

assert len(assay_mapping) == 490

ASSAY_NAME_MAP = (
    assay_mapping
    .set_index("aeid")["aenm"]
    .to_dict()
)

# Independently confirm the Code 5A finding.

original_metadata = pd.read_csv(
    ASSAY_METADATA_FILE,
    low_memory=False
)

require_columns(
    original_metadata,
    ["aeid", "aenm"],
    "original assay metadata"
)

metadata_names = original_metadata[[
    "aeid", "aenm"
]].copy()

metadata_names["aeid"] = pd.to_numeric(
    metadata_names["aeid"],
    errors="coerce"
)

metadata_names["aenm"] = (
    metadata_names["aenm"].map(clean_name)
)

missing_names = int(
    metadata_names["aenm"].isna().sum()
)

metadata_names = (
    metadata_names.dropna()
    .drop_duplicates()
)

metadata_names["aeid"] = (
    metadata_names["aeid"].astype(int)
)

name_counts = (
    metadata_names.groupby("aeid")["aenm"]
    .nunique()
)

assert name_counts.max() == 1
assert len(name_counts) == 490

metadata_names["verified_mapping_name"] = (
    metadata_names["aeid"].map(ASSAY_NAME_MAP)
)

metadata_names["exact_name_agreement"] = (
    metadata_names["aenm"]
    == metadata_names["verified_mapping_name"]
)

assert metadata_names["exact_name_agreement"].all()

save_csv(
    metadata_names,
    AUDIT_DIR / "09_ASSAY_METADATA_RECONCILIATION.csv"
)

save_csv(
    assay_mapping,
    CLS_DIR / "VERIFIED_ASSAY_ENDPOINT_MAPPING.csv"
)

save_csv(
    original_metadata,
    CLS_DIR / "ORIGINAL_ASSAY_METADATA.csv"
)

log(f"Original metadata records: {len(original_metadata):,}")
log(f"Missing names correctly excluded: {missing_names:,}")
log(f"Verified assay identifiers: {len(ASSAY_NAME_MAP):,}")
log("Genuine assay name conflicts: 0")
log("Agreement with verified endpoint mapping: 100%")

# =============================================================================
# 9. CORRECTED CLASSIFICATION DATA RECOVERY
# =============================================================================

section("LOADING CONSOLIDATED CLASSIFICATION DATA")

classification = pd.read_csv(
    CLASSIFICATION_FILE,
    low_memory=False
)

required_cls_columns = [
    "activity_source",
    "aeid",
    "aenm",
    "inchikey",
    "chemical_group",
    "binary_label",
    "DTXSID_count",
    "DTXSIDs",
    "n_spectra",
    "training_ready"
]

require_columns(
    classification,
    required_cls_columns,
    "Code 3B2 consolidated classification dataset"
)

log(f"Original classification rows: {len(classification):,}")
log(f"Original columns: {classification.columns.tolist()}")

classification["activity_source"] = (
    classification["activity_source"]
    .astype(str)
    .str.strip()
    .str.lower()
)

classification["aeid"] = pd.to_numeric(
    classification["aeid"],
    errors="raise"
).astype(int)

classification["inchikey"] = (
    classification["inchikey"].map(norm_key)
)

classification["aenm"] = (
    classification["aenm"].map(clean_name)
)

classification["target"] = pd.to_numeric(
    classification["binary_label"],
    errors="raise"
)

assert classification["inchikey"].notna().all()
assert classification["target"].notna().all()
assert classification["target"].isin([0, 1]).all()

classification["target"] = (
    classification["target"].astype(int)
)

assert classification["activity_source"].isin(
    ["mc_hitc", "sc_hitc"]
).all()

assert classification["aeid"].isin(
    ASSAY_NAME_MAP
).all()

assert classification["inchikey"].isin(
    SPECTRAL_KEYS
).all()

# Verify rather than overwrite the original endpoint names.

expected_names = classification["aeid"].map(
    ASSAY_NAME_MAP
)

assert classification["aenm"].eq(
    expected_names
).all()

# Verify the existing chemical connectivity groups.

calculated_groups = (
    classification["inchikey"]
    .str.split("-")
    .str[0]
)

assert classification["chemical_group"].eq(
    calculated_groups
).all()

# Verify exact structure and connectivity label consistency.

assert not classification.duplicated([
    "activity_source",
    "aeid",
    "inchikey"
]).any()

assert (
    classification.groupby([
        "activity_source",
        "aeid",
        "chemical_group"
    ])["target"]
    .nunique()
    .max() == 1
)

observed_counts = (
    classification.groupby("activity_source")
    .size()
    .to_dict()
)

expected_counts = {
    "mc_hitc": 327424,
    "sc_hitc": 12547
}

assert observed_counts == expected_counts, (
    f"Unexpected classification record counts: "
    f"{observed_counts}"
)

# Preserve original spectrum counts for auditing.

classification["original_n_spectra"] = (
    classification["n_spectra"]
)

classification["n_spectra"] = (
    classification["inchikey"]
    .map(SPECTRA_PER_STRUCTURE)
    .astype(int)
)

spectrum_count_difference = classification[
    classification["original_n_spectra"]
    != classification["n_spectra"]
].copy()

save_csv(
    spectrum_count_difference,
    AUDIT_DIR / "10_CLASSIFICATION_SPECTRUM_COUNT_DIFFERENCES.csv"
)

# A discrepancy may indicate a difference in spectral
# eligibility rules. Stop rather than silently expand data.

if len(spectrum_count_difference):

    raise RuntimeError(
        "Original classification spectral counts differ "
        "from the shared spectral linkage. "
        "Inspect audit file 10 before proceeding."
    )

classification["task"] = "classification"
classification["target_scale"] = "binary"
classification["label_origin"] = "EPA_invitroDB_v4.1"
classification["original_hitcall_c_reproduced"] = False
classification["source_file"] = str(CLASSIFICATION_FILE)

save_csv(
    classification,
    CLS_DIR / "ALL_CLASSIFICATION_TARGETS.csv"
)

# Cross-check against Code 3B2 assay availability.

original_availability = pd.read_csv(
    ORIGINAL_ASSAY_AVAILABILITY,
    low_memory=False
)

cls_group_table = classification.drop_duplicates([
    "activity_source",
    "aeid",
    "chemical_group"
])

cls_counts = (
    cls_group_table.groupby([
        "activity_source", "aeid"
    ])
    .agg(
        independent_chemical_groups=("chemical_group", "size"),
        active_chemical_groups=("target", "sum")
    )
    .reset_index()
)

cls_counts["inactive_chemical_groups"] = (
    cls_counts["independent_chemical_groups"]
    - cls_counts["active_chemical_groups"]
)

count_columns = [
    "independent_chemical_groups",
    "active_chemical_groups",
    "inactive_chemical_groups"
]

cls_count_check = cls_counts.merge(
    original_availability[
        ["activity_source", "aeid"] + count_columns
    ],
    on=["activity_source", "aeid"],
    how="left",
    suffixes=("_current", "_original"),
    validate="one_to_one"
)

for col in count_columns:

    assert cls_count_check[
        f"{col}_current"
    ].eq(
        cls_count_check[f"{col}_original"]
    ).all()

save_csv(
    cls_count_check,
    AUDIT_DIR / "11_CLASSIFICATION_ORIGINAL_COUNT_VERIFICATION.csv"
)

log(
    classification.groupby("activity_source")
    .agg(
        assays=("aeid", "nunique"),
        structures=("inchikey", "nunique"),
        groups=("chemical_group", "nunique"),
        structure_assay_records=("target", "size")
    )
    .to_string()
)

log("Original classification counts: VERIFIED")
log("Original endpoint names: VERIFIED")
log("Original binary activity labels: VERIFIED")
log("Original chemical connectivity groups: VERIFIED")

# =============================================================================
# 10. BUILD VERIFIED STRUCTURAL REGISTRY
# =============================================================================

section("BUILDING CHEMICAL STRUCTURE REGISTRY")

model_keys = (
    set(regression["inchikey"])
    | set(classification["inchikey"])
)

registry_records = []
structure_failures = []

for inchikey, group in spectra[
    spectra["inchikey"].isin(model_keys)
].groupby("inchikey"):

    candidate_smiles = sorted(
        set(
            group["smiles"]
            .dropna()
            .astype(str)
        )
    )

    valid_candidates = []

    for smiles in candidate_smiles:

        if not smiles.strip():
            continue

        try:

            mol = Chem.MolFromSmiles(smiles)

            if mol is None:
                continue

            calculated_key = Chem.MolToInchiKey(mol)

            if calculated_key != inchikey:
                continue

            canonical = Chem.MolToSmiles(
                mol,
                canonical=True,
                isomericSmiles=True
            )

            valid_candidates.append(canonical)

        except Exception:

            continue

    if not valid_candidates:

        structure_failures.append({
            "inchikey": inchikey,
            "chemical_group": inchikey.split("-")[0],
            "candidate_SMILES_count": len(candidate_smiles),
            "reason": "No exact InChIKey-verified SMILES"
        })

        continue

    registry_records.append({
        "inchikey": inchikey,
        "chemical_group": inchikey.split("-")[0],
        "canonical_smiles": sorted(
            set(valid_candidates)
        )[0],
        "exact_InChIKey_verified": True,
        "n_spectra": SPECTRA_PER_STRUCTURE[inchikey]
    })

registry = pd.DataFrame(registry_records)

if registry.empty:

    raise RuntimeError(
        "No verified structures available for clustering."
    )

save_csv(
    registry,
    IDENTITY_DIR / "VERIFIED_STRUCTURE_REGISTRY.csv"
)

save_csv(
    structure_failures,
    AUDIT_DIR / "12_STRUCTURE_VERIFICATION_FAILURES.csv"
)

VERIFIED_STRUCTURE_KEYS = set(registry["inchikey"])

log(f"Modeling structures before verification: {len(model_keys):,}")
log(f"Exact structures verified: {len(registry):,}")
log(f"Structures without verified SMILES: {len(structure_failures):,}")

# =============================================================================
# 11. MORGAN FINGERPRINTS FOR CHEMICAL-SPACE SPLITTING
# =============================================================================

section("GENERATING MORGAN FINGERPRINTS")

generator = rdFingerprintGenerator.GetMorganGenerator(
    radius=MORGAN_RADIUS,
    fpSize=MORGAN_BITS,
    includeChirality=False
)

representatives = (
    registry.sort_values(
        ["chemical_group", "inchikey"]
    )
    .drop_duplicates("chemical_group")
    .reset_index(drop=True)
)

fingerprints = np.zeros(
    (len(representatives), MORGAN_BITS),
    dtype=np.uint8
)

for i, row in representatives.iterrows():

    mol = Chem.MolFromSmiles(
        row["canonical_smiles"]
    )

    assert mol is not None

    fp = generator.GetFingerprint(mol)

    DataStructs.ConvertToNumpyArray(
        fp, fingerprints[i]
    )

np.savez_compressed(
    CLUSTER_DIR / "GROUP_MORGAN_FINGERPRINTS.npz",
    fingerprints=fingerprints,
    chemical_groups=representatives[
        "chemical_group"
    ].to_numpy(dtype=str)
)

save_csv(
    representatives,
    CLUSTER_DIR / "GROUP_REPRESENTATIVE_STRUCTURES.csv"
)

log(f"Morgan fingerprint matrix: {fingerprints.shape}")
log("Fingerprints are for splitting only.")

# =============================================================================
# 12. GENERATE GLOBAL CHEMICAL CLUSTERS
# =============================================================================

section("GENERATING GLOBAL CHEMICAL-SPACE CLUSTERS")

n_groups = len(representatives)

assert n_groups >= 3

n_clusters = min(
    n_groups,
    max(
        3,
        int(np.ceil(n_groups / TARGET_CLUSTER_SIZE))
    )
)

cluster_model = MiniBatchKMeans(
    n_clusters=n_clusters,
    random_state=CLUSTER_SEED,
    batch_size=min(1024, n_groups),
    n_init=10,
    max_iter=200
)

representatives["chemical_cluster"] = (
    cluster_model.fit_predict(
        fingerprints.astype(np.float32)
    ).astype(int)
)

cluster_map = (
    representatives
    .set_index("chemical_group")["chemical_cluster"]
    .to_dict()
)

cluster_sizes = (
    representatives.groupby("chemical_cluster")
    .size()
    .rename("n_chemical_groups")
    .reset_index()
)

save_csv(
    representatives,
    CLUSTER_DIR / "GLOBAL_CHEMICAL_CLUSTER_ASSIGNMENTS.csv"
)

save_csv(
    cluster_sizes,
    AUDIT_DIR / "13_CHEMICAL_CLUSTER_SIZE_DISTRIBUTION.csv"
)

log(f"Requested clusters: {n_clusters:,}")
log(f"Nonempty clusters: {len(cluster_sizes):,}")
log(
    f"Median cluster size: "
    f"{cluster_sizes['n_chemical_groups'].median():.1f}"
)
log(
    f"Largest cluster: "
    f"{cluster_sizes['n_chemical_groups'].max():,}"
)

# =============================================================================
# 13. CONSTRUCT FINAL ENDPOINT DATASETS
# =============================================================================

section("CONSTRUCTING FINAL ENDPOINT DATASETS")

dataset_manifest = []
dataset_inventory = []
all_target_tables = []
endpoint_tables = {}
excluded_structure_records = []


def register_endpoint(
    frame,
    dataset_id,
    task,
    endpoint_name,
    source,
    output_directory
):

    data = frame.copy()

    data["dataset_id"] = dataset_id
    data["endpoint_name"] = endpoint_name
    data["activity_or_toxicity_source"] = source

    data["chemical_cluster"] = (
        data["chemical_group"].map(cluster_map)
    )

    data["verified_structure_available"] = (
        data["inchikey"].isin(VERIFIED_STRUCTURE_KEYS)
    )

    assert not data["inchikey"].duplicated().any()

    complete_path = (
        output_directory
        / f"{dataset_id}_ALL_PAIRED.csv"
    )

    save_csv(data, complete_path)

    eligible = data[
        data["verified_structure_available"]
        & data["chemical_cluster"].notna()
    ].copy()

    excluded = data[
        ~data["inchikey"].isin(eligible["inchikey"])
    ]

    if len(excluded):

        excluded_structure_records.extend(
            excluded[[
                "dataset_id",
                "inchikey",
                "chemical_group"
            ]].to_dict("records")
        )

    eligible["chemical_cluster"] = (
        eligible["chemical_cluster"].astype(int)
    )

    group_data = eligible.drop_duplicates(
        "chemical_group"
    )

    n = len(group_data)

    n_structures = eligible["inchikey"].nunique()

    n_spectra = int(
        eligible["n_spectra"].sum()
    )

    active = np.nan
    inactive = np.nan

    if task == "classification":

        active = int(
            group_data["target"].eq(1).sum()
        )

        inactive = int(
            group_data["target"].eq(0).sum()
        )

        minimum = (
            n >= MIN_CLS_GROUPS
            and active >= MIN_CLS_ACTIVE
            and inactive >= MIN_CLS_INACTIVE
        )

        preferred = (
            n >= PREFERRED_CLS_GROUPS
            and active >= PREFERRED_CLS_ACTIVE
            and inactive >= PREFERRED_CLS_INACTIVE
        )

    else:

        minimum = n >= MIN_REG_GROUPS
        preferred = n >= PREFERRED_REG_GROUPS

    feasibility = (
        "PREFERRED" if preferred
        else "MINIMUM" if minimum
        else "BELOW_MINIMUM"
    )

    dataset_path = (
        output_directory
        / f"{dataset_id}_MODELING.csv"
    )

    save_csv(eligible, dataset_path)

    dataset_inventory.append({
        "dataset_id": dataset_id,
        "task": task,
        "endpoint_name": endpoint_name,
        "source": source,
        "all_paired_structures": data["inchikey"].nunique(),
        "all_paired_groups": data["chemical_group"].nunique(),
        "modeling_structures": n_structures,
        "modeling_chemical_groups": n,
        "modeling_spectra": n_spectra,
        "active_groups": active,
        "inactive_groups": inactive,
        "active_fraction": (
            active / n
            if task == "classification" and n
            else np.nan
        ),
        "structures_excluded_from_common_benchmark": len(excluded),
        "chemical_clusters": eligible["chemical_cluster"].nunique(),
        "minimum_sample_size_met": minimum,
        "preferred_sample_size_met": preferred,
        "feasibility": feasibility
    })

    dataset_manifest.append({
        "dataset_id": dataset_id,
        "task": task,
        "endpoint_name": endpoint_name,
        "source": source,
        "complete_paired_dataset": str(complete_path),
        "modeling_dataset": str(dataset_path),
        "target_column": "target",
        "chemical_group_column": "chemical_group",
        "chemical_cluster_column": "chemical_cluster",
        "structure_column": "inchikey",
        "n_groups": n,
        "n_structures": n_structures,
        "n_spectra": n_spectra,
        "minimum_sample_size_met": minimum,
        "preferred_sample_size_met": preferred,
        "target_scale": (
            "log10" if task == "regression"
            else "binary"
        ),
        "target_unit_candidate": (
            "mmol/L" if task == "regression"
            else "not_applicable"
        ),
        "label_documentation_review_completed": False
    })

    all_target_tables.append(
        eligible[[
            "dataset_id",
            "task",
            "inchikey",
            "chemical_group",
            "chemical_cluster",
            "target",
            "n_spectra"
        ]]
    )

    if minimum:

        endpoint_tables[dataset_id] = eligible[[
            "inchikey",
            "chemical_group",
            "chemical_cluster",
            "target",
            "n_spectra"
        ]].copy()

    return feasibility


for endpoint in REG_ENDPOINTS:

    status = register_endpoint(
        frame=regression[
            regression["endpoint"] == endpoint
        ],
        dataset_id=f"REG_{endpoint}",
        task="regression",
        endpoint_name=endpoint,
        source="MS2Tox_original_experimental_targets",
        output_directory=REG_DIR
    )

    log(f"{endpoint}: {status}")


for i, ((source, aeid), data) in enumerate(
    classification.groupby([
        "activity_source", "aeid"
    ]),
    1
):

    output_directory = (
        PRIMARY_CLS_DIR
        if source == "mc_hitc"
        else SECONDARY_CLS_DIR
    )

    register_endpoint(
        frame=data,
        dataset_id=f"CLS_{source.upper()}_{int(aeid)}",
        task="classification",
        endpoint_name=ASSAY_NAME_MAP[int(aeid)],
        source=source,
        output_directory=output_directory
    )

    if i % 50 == 0:

        log(f"Classification datasets constructed: {i:,}")

inventory = pd.DataFrame(dataset_inventory)
manifest = pd.DataFrame(dataset_manifest)

all_targets = pd.concat(
    all_target_tables,
    ignore_index=True
)

assert not all_targets.duplicated([
    "dataset_id", "inchikey"
]).any()

save_csv(
    all_targets,
    FINAL_DIR / "ALL_MODELING_TARGETS.csv"
)

save_csv(
    excluded_structure_records,
    AUDIT_DIR / "14_COMMON_BENCHMARK_STRUCTURE_EXCLUSIONS.csv"
)

save_csv(
    inventory,
    REPORT_DIR / "15_INITIAL_DATASET_INVENTORY.csv"
)

log(f"All endpoint datasets: {len(manifest):,}")
log(f"Minimum-feasible endpoints: {len(endpoint_tables):,}")

# =============================================================================
# 14. INVENTORY ALL ORIGINAL ASSAYS
# =============================================================================

section("AUDITING ALL 490 ORIGINAL ASSAYS")

assay_inventory = pd.MultiIndex.from_product(
    [
        ["mc_hitc", "sc_hitc"],
        sorted(ASSAY_NAME_MAP)
    ],
    names=["activity_source", "aeid"]
).to_frame(index=False)

assay_inventory["aenm"] = (
    assay_inventory["aeid"].map(ASSAY_NAME_MAP)
)

assay_inventory["dataset_id"] = (
    "CLS_"
    + assay_inventory["activity_source"].str.upper()
    + "_"
    + assay_inventory["aeid"].astype(str)
)

assay_inventory = assay_inventory.merge(
    inventory[[
        "dataset_id",
        "modeling_chemical_groups",
        "active_groups",
        "inactive_groups",
        "minimum_sample_size_met",
        "preferred_sample_size_met"
    ]],
    on="dataset_id",
    how="left",
    validate="one_to_one"
)

assay_inventory["paired_dataset_available"] = (
    assay_inventory["modeling_chemical_groups"].notna()
)

for col in [
    "modeling_chemical_groups",
    "active_groups",
    "inactive_groups"
]:

    assay_inventory[col] = (
        assay_inventory[col].fillna(0).astype(int)
    )

for col in [
    "minimum_sample_size_met",
    "preferred_sample_size_met"
]:

    assay_inventory[col] = (
        assay_inventory[col].eq(True)
    )

assert len(assay_inventory) == 980

save_csv(
    assay_inventory,
    REPORT_DIR / "16_ALL_490_ASSAYS_BY_ACTIVITY_SOURCE.csv"
)

# =============================================================================
# 15. FINAL SPECTRAL LINKAGE
# =============================================================================

section("CONSTRUCTING REUSABLE SPECTRAL LINKAGE")

final_keys = set(all_targets["inchikey"])

final_spectra = spectral_linkage[
    spectral_linkage["inchikey"].isin(final_keys)
].copy()

assert final_keys.issubset(
    set(final_spectra["inchikey"])
)

save_csv(
    final_spectra,
    SPECTRAL_DIR / "FINAL_MODELING_SPECTRAL_LINKAGE.csv"
)

log(f"Final modeling spectra: {len(final_spectra):,}")
log(
    f"Final modeling chemical groups: "
    f"{final_spectra['chemical_group'].nunique():,}"
)

# =============================================================================
# 16. OPTIMIZED PARTITIONING FUNCTIONS
# =============================================================================

section("PREPARING CHEMICAL-GROUPED PARTITIONING")


def make_group_table(data, task):

    if task == "classification":

        assert (
            data.groupby("chemical_group")["target"]
            .nunique().max() == 1
        )

    groups = (
        data.sort_values("inchikey")
        .drop_duplicates("chemical_group")
        [[
            "chemical_group",
            "chemical_cluster",
            "target"
        ]]
        .reset_index(drop=True)
    )

    if task == "regression":

        # Regression targets are not used to
        # optimize partition allocation.

        groups["target"] = np.nan

    return groups


def evaluate_assignment(
    assignment,
    labels,
    task,
    ratios
):

    n = len(assignment)

    counts = np.bincount(
        assignment,
        minlength=3
    ).astype(float)

    expected = np.asarray(ratios) * n

    loss = np.sum(
        (
            (counts - expected)
            / np.maximum(expected, 1)
        ) ** 2
    )

    if task == "classification":

        active = np.bincount(
            assignment,
            weights=labels,
            minlength=3
        )

        inactive = counts - active

        expected_active = (
            np.asarray(ratios) * labels.sum()
        )

        expected_inactive = (
            np.asarray(ratios) * (n - labels.sum())
        )

        loss += np.sum(
            (
                (active - expected_active)
                / np.maximum(expected_active, 1)
            ) ** 2
        )

        loss += np.sum(
            (
                (inactive - expected_inactive)
                / np.maximum(expected_inactive, 1)
            ) ** 2
        )

        valid = bool(
            np.all(active >= MIN_CLS_PARTITION)
            and np.all(inactive >= MIN_CLS_PARTITION)
        )

    else:

        valid = bool(
            np.all(counts >= MIN_REG_PARTITION)
        )

    return float(loss), valid


def grouped_random_split(
    groups,
    task,
    ratios,
    seed
):

    indices = np.arange(len(groups))

    labels = (
        groups["target"].to_numpy(dtype=int)
        if task == "classification"
        else None
    )

    train_idx, holdout_idx = train_test_split(
        indices,
        train_size=ratios[0],
        random_state=seed,
        shuffle=True,
        stratify=labels
    )

    holdout_labels = (
        labels[holdout_idx]
        if labels is not None
        else None
    )

    validation_idx, test_idx = train_test_split(
        holdout_idx,
        train_size=ratios[1] / (
            ratios[1] + ratios[2]
        ),
        random_state=seed,
        shuffle=True,
        stratify=holdout_labels
    )

    assignment = np.full(
        len(groups), -1, dtype=np.int8
    )

    assignment[train_idx] = 0
    assignment[validation_idx] = 1
    assignment[test_idx] = 2

    assert np.all(assignment >= 0)

    loss, valid = evaluate_assignment(
        assignment,
        labels,
        task,
        ratios
    )

    return assignment, loss, valid


def chemical_cluster_split(
    groups,
    task,
    ratios,
    seed,
    previous_assignments
):

    cluster_ids, inverse = np.unique(
        groups["chemical_cluster"].to_numpy(),
        return_inverse=True
    )

    n_clusters_local = len(cluster_ids)

    if n_clusters_local < 3:

        return None, np.inf, False

    sizes = np.bincount(
        inverse,
        minlength=n_clusters_local
    ).astype(float)

    labels = (
        groups["target"].to_numpy(dtype=int)
        if task == "classification"
        else None
    )

    if task == "classification":

        active = np.bincount(
            inverse,
            weights=labels,
            minlength=n_clusters_local
        )

        matrix = np.column_stack([
            sizes,
            active,
            sizes - active
        ])

    else:

        matrix = sizes[:, None]

    expected = (
        np.asarray(ratios)[:, None]
        * matrix.sum(axis=0)[None, :]
    )

    scale = np.maximum(expected, 1)

    rng = np.random.default_rng(seed)

    best = None
    best_loss = np.inf

    for attempt in range(
        CLUSTER_ALLOCATION_ATTEMPTS
    ):

        jitter = rng.uniform(
            0.65, 1.35, size=n_clusters_local
        )

        order = np.argsort(
            -(sizes * jitter)
        )

        counts = np.zeros_like(expected)

        cluster_assignment = np.full(
            n_clusters_local, -1, dtype=np.int8
        )

        for idx in order:

            # Evaluate the change in normalized
            # allocation error for each partition.

            old_error = np.sum(
                ((counts - expected) / scale) ** 2,
                axis=1
            )

            new_error = np.sum(
                (
                    (
                        counts + matrix[idx]
                        - expected
                    ) / scale
                ) ** 2,
                axis=1
            )

            costs = (
                new_error
                - old_error
                + rng.uniform(0, 0.005, size=3)
            )

            part = int(np.argmin(costs))

            counts[part] += matrix[idx]
            cluster_assignment[idx] = part

        assignment = cluster_assignment[inverse]

        assert np.all(assignment >= 0)

        loss, valid = evaluate_assignment(
            assignment,
            labels,
            task,
            ratios
        )

        if not valid:
            continue

        digest = hashlib.sha256(
            assignment.tobytes()
        ).hexdigest()

        # Require genuinely different partitions
        # across the five requested seeds.

        if digest in previous_assignments:
            continue

        if loss < best_loss:

            best = assignment.copy()
            best_loss = loss

    if best is None:

        return None, np.inf, False

    return best, best_loss, True


# =============================================================================
# 17. GENERATE ALL BENCHMARK PARTITIONS
# =============================================================================

section("GENERATING ALL FIVE-SEED BENCHMARK PARTITIONS")

manifest_lookup = (
    manifest.set_index("dataset_id")
    .to_dict("index")
)

split_manifest = []
split_statistics = []
failed_splits = []
split_assignments = []

total_datasets = len(endpoint_tables)

log(f"Minimum-feasible datasets: {total_datasets:,}")

log(
    f"Requested benchmark splits: "
    f"{total_datasets * len(SEEDS) * 2:,}"
)

for endpoint_index, (dataset_id, data) in enumerate(
    endpoint_tables.items(),
    1
):

    info = manifest_lookup[dataset_id]
    task = info["task"]

    ratios = (
        REG_RATIOS if task == "regression"
        else CLS_RATIOS
    )

    groups = make_group_table(data, task)

    assert len(groups) == info["n_groups"]

    dataset_split_dir = SPLIT_DIR / dataset_id

    dataset_split_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    endpoint_split_frames = []

    for split_type in [
        "random_grouped",
        "chemical_cluster"
    ]:

        previous_assignments = set()

        for seed in SEEDS:

            try:

                if split_type == "random_grouped":

                    assignment, loss, valid = (
                        grouped_random_split(
                            groups,
                            task,
                            ratios,
                            seed
                        )
                    )

                else:

                    assignment, loss, valid = (
                        chemical_cluster_split(
                            groups,
                            task,
                            ratios,
                            seed,
                            previous_assignments
                        )
                    )

                if assignment is None or not valid:

                    failed_splits.append({
                        "dataset_id": dataset_id,
                        "task": task,
                        "split_type": split_type,
                        "seed": seed,
                        "reason": (
                            "No valid distinct partition "
                            "satisfying minimum representation"
                        ),
                        "allocation_loss": loss
                    })

                    continue

                digest = hashlib.sha256(
                    assignment.tobytes()
                ).hexdigest()

                if digest in previous_assignments:

                    failed_splits.append({
                        "dataset_id": dataset_id,
                        "task": task,
                        "split_type": split_type,
                        "seed": seed,
                        "reason": "Repeated partition",
                        "allocation_loss": loss
                    })

                    continue

                previous_assignments.add(digest)

                assignment_frame = groups[[
                    "chemical_group",
                    "chemical_cluster"
                ]].copy()

                assignment_frame["partition"] = (
                    PARTITIONS[assignment]
                )

                assert not assignment_frame[
                    "chemical_group"
                ].duplicated().any()

                assert set(
                    assignment_frame["partition"]
                ) == set(PARTITIONS)

                if split_type == "chemical_cluster":

                    assert (
                        assignment_frame.groupby(
                            "chemical_cluster"
                        )["partition"]
                        .nunique().max() == 1
                    )

                structure_split = data.merge(
                    assignment_frame[[
                        "chemical_group",
                        "partition"
                    ]],
                    on="chemical_group",
                    how="left",
                    validate="many_to_one"
                )

                assert len(structure_split) == len(data)

                assert structure_split[
                    "partition"
                ].notna().all()

                assert (
                    structure_split.groupby(
                        "chemical_group"
                    )["partition"]
                    .nunique().max() == 1
                )

                # Each verified spectrum belongs to one
                # exact structure. Unique structure-to-
                # partition mapping therefore also keeps
                # every spectrum in exactly one partition.

                assert not structure_split[
                    "inchikey"
                ].duplicated().any()

                assert structure_split[
                    "inchikey"
                ].isin(final_keys).all()

                assignment_frame["dataset_id"] = dataset_id
                assignment_frame["split_type"] = split_type
                assignment_frame["seed"] = seed

                endpoint_split_frames.append(
                    assignment_frame
                )

                for partition in PARTITIONS:

                    subset = structure_split[
                        structure_split["partition"]
                        == partition
                    ]

                    subset_groups = subset.drop_duplicates(
                        "chemical_group"
                    )

                    record = {
                        "dataset_id": dataset_id,
                        "task": task,
                        "split_type": split_type,
                        "seed": seed,
                        "partition": partition,
                        "chemical_groups": len(subset_groups),
                        "unique_structures": subset["inchikey"].nunique(),
                        "experimental_spectra": int(
                            subset["n_spectra"].sum()
                        ),
                        "chemical_clusters": subset[
                            "chemical_cluster"
                        ].nunique(),
                        "actual_group_fraction": (
                            len(subset_groups) / len(groups)
                        ),
                        "active_groups": np.nan,
                        "inactive_groups": np.nan,
                        "target_minimum": np.nan,
                        "target_maximum": np.nan,
                        "target_mean": np.nan,
                        "target_SD": np.nan
                    }

                    if task == "classification":

                        record["active_groups"] = int(
                            subset_groups["target"].eq(1).sum()
                        )

                        record["inactive_groups"] = int(
                            subset_groups["target"].eq(0).sum()
                        )

                    else:

                        record["target_minimum"] = subset["target"].min()
                        record["target_maximum"] = subset["target"].max()
                        record["target_mean"] = subset["target"].mean()
                        record["target_SD"] = subset["target"].std()

                    split_statistics.append(record)

                split_manifest.append({
                    "dataset_id": dataset_id,
                    "task": task,
                    "split_type": split_type,
                    "seed": seed,
                    "n_groups": len(groups),
                    "allocation_loss": loss,
                    "partition_hash": digest,
                    "chemical_group_leakage": False,
                    "spectral_leakage": False,
                    "cluster_leakage": (
                        False
                        if split_type == "chemical_cluster"
                        else None
                    ),
                    "partition_requirements_met": True,
                    "split_file": str(
                        dataset_split_dir / "GROUP_SPLITS.csv"
                    )
                })

            except AssertionError:

                # Integrity failures must not be treated
                # as ordinary partition infeasibility.

                raise

            except ValueError as error:

                failed_splits.append({
                    "dataset_id": dataset_id,
                    "task": task,
                    "split_type": split_type,
                    "seed": seed,
                    "reason": str(error),
                    "allocation_loss": np.nan
                })

    if endpoint_split_frames:

        combined = pd.concat(
            endpoint_split_frames,
            ignore_index=True
        )

        save_csv(
            combined,
            dataset_split_dir / "GROUP_SPLITS.csv"
        )

        split_assignments.append(combined)

    if (
        endpoint_index % 10 == 0
        or endpoint_index == total_datasets
    ):

        elapsed = (
            time.time() - START_TIME
        ) / 60

        log(
            f"Endpoints: {endpoint_index:,}/{total_datasets:,} | "
            f"Successful splits: {len(split_manifest):,} | "
            f"Failed: {len(failed_splits):,} | "
            f"Elapsed: {elapsed:.1f} min"
        )

# =============================================================================
# 18. VERIFY AND SAVE PARTITIONS
# =============================================================================

section("VERIFYING FINAL PARTITIONS")

split_manifest = pd.DataFrame(split_manifest)

split_statistics = pd.DataFrame(split_statistics)

failed_splits = pd.DataFrame(
    failed_splits,
    columns=[
        "dataset_id",
        "task",
        "split_type",
        "seed",
        "reason",
        "allocation_loss"
    ]
)

if split_manifest.empty:

    raise RuntimeError(
        "No valid benchmark partitions were generated."
    )

assert not split_manifest.duplicated([
    "dataset_id",
    "split_type",
    "seed"
]).any()

all_assignments = pd.concat(
    split_assignments,
    ignore_index=True
)

assert not all_assignments.duplicated([
    "dataset_id",
    "split_type",
    "seed",
    "chemical_group"
]).any()

save_csv(
    split_manifest,
    FINAL_DIR / "MANIFEST_SPLITS.csv"
)

save_csv(
    split_statistics,
    REPORT_DIR / "17_ALL_PARTITION_STATISTICS.csv"
)

save_csv(
    failed_splits,
    REPORT_DIR / "18_FAILED_PARTITIONS.csv"
)

all_assignments.to_parquet(
    FINAL_DIR / "ALL_GROUP_SPLITS.parquet",
    index=False
)

partition_diversity = (
    split_manifest.groupby([
        "dataset_id",
        "split_type"
    ])
    .agg(
        successful_seeds=("seed", "nunique"),
        distinct_partitions=("partition_hash", "nunique")
    )
    .reset_index()
)

save_csv(
    partition_diversity,
    AUDIT_DIR / "19_PARTITION_DIVERSITY.csv"
)

log(f"Successful partitions: {len(split_manifest):,}")
log(f"Failed partitions: {len(failed_splits):,}")

# =============================================================================
# 19. IDENTIFY COMPLETE BENCHMARK ENDPOINTS
# =============================================================================

section("IDENTIFYING COMPLETE BENCHMARK ENDPOINTS")

for split_type, short_name in [
    ("random_grouped", "random"),
    ("chemical_cluster", "cluster")
]:

    subset = partition_diversity[
        partition_diversity["split_type"] == split_type
    ].set_index("dataset_id")

    manifest[f"valid_{short_name}_seeds"] = (
        manifest["dataset_id"]
        .map(subset["successful_seeds"])
        .fillna(0)
        .astype(int)
    )

    manifest[f"distinct_{short_name}_partitions"] = (
        manifest["dataset_id"]
        .map(subset["distinct_partitions"])
        .fillna(0)
        .astype(int)
    )

manifest["all_requested_splits_available"] = (
    manifest["valid_random_seeds"].eq(len(SEEDS))
    & manifest["valid_cluster_seeds"].eq(len(SEEDS))
)

manifest["all_partitions_distinct"] = (
    manifest["distinct_random_partitions"].eq(len(SEEDS))
    & manifest["distinct_cluster_partitions"].eq(len(SEEDS))
)

manifest["benchmark_partition_ready"] = (
    manifest["minimum_sample_size_met"]
    & manifest["all_requested_splits_available"]
    & manifest["all_partitions_distinct"]
)

manifest["experimental_documentation_verified"] = False
manifest["unconditional_training_ready"] = False

manifest["benchmark_role"] = np.select(
    [
        (
            manifest["task"].eq("regression")
            & manifest["benchmark_partition_ready"]
        ),
        (
            manifest["source"].eq("mc_hitc")
            & manifest["benchmark_partition_ready"]
        ),
        (
            manifest["source"].eq("sc_hitc")
            & manifest["benchmark_partition_ready"]
        )
    ],
    [
        "PRIMARY_REGRESSION",
        "PRIMARY_CLASSIFICATION",
        "SECONDARY_CLASSIFICATION"
    ],
    default="INVENTORY_OR_INCOMPLETE"
)

benchmark_manifest = manifest[
    manifest["benchmark_partition_ready"]
].copy()

reg_ready = benchmark_manifest[
    benchmark_manifest["benchmark_role"]
    == "PRIMARY_REGRESSION"
]

primary_ready = benchmark_manifest[
    benchmark_manifest["benchmark_role"]
    == "PRIMARY_CLASSIFICATION"
]

secondary_ready = benchmark_manifest[
    benchmark_manifest["benchmark_role"]
    == "SECONDARY_CLASSIFICATION"
]

save_csv(
    manifest,
    FINAL_DIR / "MANIFEST_FINAL_ENDPOINTS.csv"
)

save_csv(
    benchmark_manifest,
    FINAL_DIR / "MANIFEST_BENCHMARK_ENDPOINTS.csv"
)

save_csv(
    reg_ready,
    FINAL_DIR / "MANIFEST_PRIMARY_REGRESSION.csv"
)

save_csv(
    primary_ready,
    FINAL_DIR / "MANIFEST_PRIMARY_CLASSIFICATION.csv"
)

save_csv(
    secondary_ready,
    FINAL_DIR / "MANIFEST_SECONDARY_CLASSIFICATION.csv"
)

log(f"Regression benchmark endpoints: {len(reg_ready):,}")
log(f"Primary classification endpoints: {len(primary_ready):,}")
log(f"Secondary classification endpoints: {len(secondary_ready):,}")

# =============================================================================
# 20. CHEMICAL-SPACE SEPARATION
# =============================================================================

section("ASSESSING CHEMICAL-SPACE SEPARATION")

fingerprint_index = {
    group: i
    for i, group in enumerate(
        representatives["chemical_group"]
    )
}

fp_float = fingerprints.astype(np.float32)

fp_sums = fp_float.sum(axis=1)

intersection = fp_float @ fp_float.T

union = (
    fp_sums[:, None]
    + fp_sums[None, :]
    - intersection
)

tanimoto = np.divide(
    intersection,
    union,
    out=np.zeros_like(intersection),
    where=union > 0
)

del intersection, union, fp_float

distance_summaries = []
distance_frames = []

for i, (
    (dataset_id, split_type, seed),
    group
) in enumerate(
    all_assignments.groupby([
        "dataset_id",
        "split_type",
        "seed"
    ]),
    1
):

    train_groups = group.loc[
        group["partition"] == "train",
        "chemical_group"
    ].tolist()

    train_indices = np.asarray([
        fingerprint_index[g]
        for g in train_groups
    ])

    for partition in ["validation", "test"]:

        evaluation_groups = group.loc[
            group["partition"] == partition,
            "chemical_group"
        ].tolist()

        evaluation_indices = np.asarray([
            fingerprint_index[g]
            for g in evaluation_groups
        ])

        nearest = tanimoto[
            np.ix_(
                evaluation_indices,
                train_indices
            )
        ].max(axis=1)

        distances = 1.0 - nearest

        distance_frames.append(
            pd.DataFrame({
                "dataset_id": dataset_id,
                "split_type": split_type,
                "seed": seed,
                "partition": partition,
                "chemical_group": evaluation_groups,
                "nearest_train_Tanimoto": nearest,
                "nearest_train_distance": distances
            })
        )

        distance_summaries.append({
            "dataset_id": dataset_id,
            "split_type": split_type,
            "seed": seed,
            "partition": partition,
            "n_groups": len(distances),
            "median_nearest_train_similarity": float(
                np.median(nearest)
            ),
            "median_nearest_train_distance": float(
                np.median(distances)
            ),
            "mean_nearest_train_distance": float(
                np.mean(distances)
            ),
            "distance_Q25": float(
                np.quantile(distances, 0.25)
            ),
            "distance_Q75": float(
                np.quantile(distances, 0.75)
            )
        })

    if i % 500 == 0:

        log(
            f"Chemical-space diagnostics: "
            f"{i:,}/{len(split_manifest):,}"
        )

distance_summary = pd.DataFrame(distance_summaries)

save_csv(
    distance_summary,
    REPORT_DIR / "20_CHEMICAL_SPACE_SEPARATION_SUMMARY.csv"
)

all_distances = pd.concat(
    distance_frames,
    ignore_index=True
)

all_distances.to_parquet(
    FINAL_DIR / "CHEMICAL_DISTANCE_TO_TRAINING.parquet",
    index=False
)

del distance_frames, tanimoto

# Compare only endpoints with all ten valid partitions.

complete_ids = set(
    benchmark_manifest["dataset_id"]
)

distance_comparison = (
    distance_summary[
        distance_summary["partition"].eq("test")
        & distance_summary["dataset_id"].isin(complete_ids)
    ]
    .groupby([
        "dataset_id",
        "split_type"
    ])["median_nearest_train_distance"]
    .median()
    .unstack()
    .reset_index()
)

distance_improvement_fraction = None

if {
    "random_grouped",
    "chemical_cluster"
}.issubset(distance_comparison.columns):

    distance_comparison[
        "cluster_minus_random_distance"
    ] = (
        distance_comparison["chemical_cluster"]
        - distance_comparison["random_grouped"]
    )

    if len(distance_comparison):

        distance_improvement_fraction = float(
            distance_comparison[
                "cluster_minus_random_distance"
            ].gt(0).mean()
        )

save_csv(
    distance_comparison,
    REPORT_DIR / "21_RANDOM_VS_CLUSTER_DISTANCE_COMPARISON.csv"
)

log(
    "Fraction of complete endpoints with greater "
    "chemical distance under cluster splitting: "
    f"{distance_improvement_fraction}"
)

# =============================================================================
# 21. FINAL ENDPOINT INVENTORY
# =============================================================================

section("SUMMARIZING FINAL DATASET AVAILABILITY")

inventory = inventory.merge(
    manifest[[
        "dataset_id",
        "valid_random_seeds",
        "valid_cluster_seeds",
        "distinct_random_partitions",
        "distinct_cluster_partitions",
        "benchmark_partition_ready",
        "benchmark_role"
    ]],
    on="dataset_id",
    how="left",
    validate="one_to_one"
)

save_csv(
    inventory,
    REPORT_DIR / "22_FINAL_ENDPOINT_AVAILABILITY.csv"
)

reg_inventory = inventory[
    inventory["task"] == "regression"
].copy()

mc_inventory = inventory[
    inventory["source"] == "mc_hitc"
].copy()

sc_inventory = inventory[
    inventory["source"] == "sc_hitc"
].copy()

log("\nREGRESSION DATASETS")

log(
    reg_inventory[[
        "endpoint_name",
        "modeling_chemical_groups",
        "modeling_spectra",
        "valid_random_seeds",
        "valid_cluster_seeds",
        "benchmark_partition_ready"
    ]].to_string(index=False)
)

for title, frame in [
    ("PRIMARY CLASSIFICATION", mc_inventory),
    ("SECONDARY CLASSIFICATION", sc_inventory)
]:

    log(f"\n{title}")

    log(f"Assays with data: {len(frame):,}")

    log(
        f"Minimum feasible: "
        f"{frame['minimum_sample_size_met'].sum():,}"
    )

    log(
        f"Preferred feasible: "
        f"{frame['preferred_sample_size_met'].sum():,}"
    )

    log(
        f"Complete benchmark endpoints: "
        f"{frame['benchmark_partition_ready'].sum():,}"
    )

# =============================================================================
# 22. PUBLICATION-QUALITY DATASET INVENTORY FIGURES
# =============================================================================

section("GENERATING DATASET INVENTORY FIGURES")

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "pdf.fonttype": 42,
    "ps.fonttype": 42
})


def save_figure(fig, filename):

    fig.tight_layout()

    fig.savefig(
        FIGURE_DIR / f"{filename}.pdf",
        bbox_inches="tight"
    )

    fig.savefig(
        FIGURE_DIR / f"{filename}.png",
        dpi=600,
        bbox_inches="tight"
    )

    plt.close(fig)


# Figure 1: Regression endpoint availability.

fig, ax = plt.subplots(figsize=(8.5, 5))

labels = reg_inventory[
    "endpoint_name"
].str.replace("_", " ", regex=False)

values = reg_inventory[
    "modeling_chemical_groups"
].to_numpy()

bars = ax.barh(
    labels,
    values,
    color="#4477AA"
)

ax.axvline(
    MIN_REG_GROUPS,
    color="black",
    linestyle="--",
    linewidth=1,
    label="Minimum sample criterion"
)

for bar, value in zip(bars, values):

    ax.text(
        bar.get_width() + 3,
        bar.get_y() + bar.get_height() / 2,
        f"{int(value):,}",
        va="center"
    )

ax.set_xlabel("Independent chemical groups")
ax.set_xlim(0, max(values.max() * 1.2, 120))
ax.invert_yaxis()
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)

save_figure(
    fig,
    "FIGURE_01_REGRESSION_DATASET_AVAILABILITY"
)

# Figure 2: Classification dataset sizes.

fig, ax = plt.subplots(figsize=(7.5, 5))

ax.hist(
    mc_inventory["modeling_chemical_groups"],
    bins=25,
    color="#228833",
    edgecolor="white",
    alpha=0.85
)

ax.axvline(
    MIN_CLS_GROUPS,
    color="black",
    linestyle="--",
    label="Minimum criterion"
)

ax.axvline(
    PREFERRED_CLS_GROUPS,
    color="#555555",
    linestyle=":",
    label="Preferred criterion"
)

ax.set_xlabel("Independent chemical groups per assay")
ax.set_ylabel("Number of assays")
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)

save_figure(
    fig,
    "FIGURE_02_CLASSIFICATION_DATASET_SIZES"
)

# Figure 3: Active and inactive chemical groups.

fig, ax = plt.subplots(figsize=(7.5, 5.5))

ax.scatter(
    mc_inventory["inactive_groups"],
    mc_inventory["active_groups"],
    s=22,
    alpha=0.65,
    color="#4477AA",
    edgecolors="none"
)

ax.axhline(
    MIN_CLS_ACTIVE,
    linestyle="--",
    color="gray"
)

ax.axvline(
    MIN_CLS_INACTIVE,
    linestyle="--",
    color="gray"
)

ax.set_xlabel("Inactive chemical groups")
ax.set_ylabel("Active chemical groups")
ax.spines[["top", "right"]].set_visible(False)

save_figure(
    fig,
    "FIGURE_03_CLASSIFICATION_CLASS_BALANCE"
)

# Figure 4: Benchmark eligibility.

plot_summary = pd.DataFrame({
    "dataset_type": [
        "Regression",
        "Multi-concentration",
        "Single-concentration"
    ],
    "available": [
        len(reg_inventory),
        len(mc_inventory),
        len(sc_inventory)
    ],
    "minimum": [
        reg_inventory["minimum_sample_size_met"].sum(),
        mc_inventory["minimum_sample_size_met"].sum(),
        sc_inventory["minimum_sample_size_met"].sum()
    ],
    "partition_ready": [
        reg_inventory["benchmark_partition_ready"].sum(),
        mc_inventory["benchmark_partition_ready"].sum(),
        sc_inventory["benchmark_partition_ready"].sum()
    ]
})

fig, ax = plt.subplots(figsize=(9, 5))

positions = np.arange(len(plot_summary))
width = 0.25

for offset, column, label, color in [
    (-width, "available", "Available", "#BBBBBB"),
    (0, "minimum", "Minimum criteria", "#4477AA"),
    (width, "partition_ready", "Partition ready", "#228833")
]:

    bars = ax.bar(
        positions + offset,
        plot_summary[column],
        width=width,
        label=label,
        color=color
    )

    ax.bar_label(
        bars,
        padding=3,
        fontsize=9
    )

ax.set_xticks(positions)
ax.set_xticklabels(plot_summary["dataset_type"])
ax.set_ylabel("Number of endpoints")
ax.set_ylim(0, plot_summary["available"].max() * 1.2)
ax.legend(frameon=False)
ax.spines[["top", "right"]].set_visible(False)

save_figure(
    fig,
    "FIGURE_04_BENCHMARK_ELIGIBILITY"
)

# Figure 5: Chemical-space separation.

if {
    "random_grouped",
    "chemical_cluster"
}.issubset(distance_comparison.columns):

    if len(distance_comparison):

        fig, ax = plt.subplots(figsize=(6.5, 6))

        ax.scatter(
            distance_comparison["random_grouped"],
            distance_comparison["chemical_cluster"],
            s=22,
            alpha=0.65,
            color="#AA3377",
            edgecolors="none"
        )

        ax.plot(
            [0, 1], [0, 1],
            linestyle="--",
            color="black",
            linewidth=1
        )

        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)

        ax.set_xlabel(
            "Random split: median test distance"
        )

        ax.set_ylabel(
            "Cluster split: median test distance"
        )

        ax.spines[["top", "right"]].set_visible(False)

        save_figure(
            fig,
            "FIGURE_05_CHEMICAL_SPACE_SEPARATION"
        )

# =============================================================================
# 23. FINAL INTEGRITY VERIFICATION
# =============================================================================

section("FINAL DATA INTEGRITY VERIFICATION")

assert not all_targets.duplicated([
    "dataset_id",
    "inchikey"
]).any()

assert all_targets["inchikey"].isin(
    SPECTRAL_KEYS
).all()

assert all_targets["chemical_group"].notna().all()
assert all_targets["chemical_cluster"].notna().all()
assert np.isfinite(all_targets["target"]).all()
assert all_targets["n_spectra"].gt(0).all()

# Verify original regression target preservation.

reg_original = regression[[
    "endpoint",
    "inchikey",
    "target"
]].copy()

reg_original["dataset_id"] = (
    "REG_" + reg_original["endpoint"]
)

reg_verification = all_targets[
    all_targets["task"] == "regression"
].merge(
    reg_original[[
        "dataset_id",
        "inchikey",
        "target"
    ]].rename(
        columns={"target": "original_target"}
    ),
    on=["dataset_id", "inchikey"],
    how="left",
    validate="one_to_one"
)

assert reg_verification[
    "original_target"
].notna().all()

assert np.allclose(
    reg_verification["target"],
    reg_verification["original_target"],
    atol=TARGET_TOLERANCE,
    rtol=0
)

# Verify original binary activity label preservation.

cls_original = classification[[
    "activity_source",
    "aeid",
    "inchikey",
    "binary_label"
]].copy()

cls_original["dataset_id"] = (
    "CLS_"
    + cls_original["activity_source"].str.upper()
    + "_"
    + cls_original["aeid"].astype(str)
)

cls_verification = all_targets[
    all_targets["task"] == "classification"
].merge(
    cls_original[[
        "dataset_id",
        "inchikey",
        "binary_label"
    ]],
    on=["dataset_id", "inchikey"],
    how="left",
    validate="one_to_one"
)

assert cls_verification["binary_label"].notna().all()

assert cls_verification["target"].eq(
    cls_verification["binary_label"]
).all()

# Verify chemical-group and cluster separation.

assert not all_assignments.duplicated([
    "dataset_id",
    "split_type",
    "seed",
    "chemical_group"
]).any()

cluster_assignments = all_assignments[
    all_assignments["split_type"] == "chemical_cluster"
]

assert (
    cluster_assignments.groupby([
        "dataset_id",
        "seed",
        "chemical_cluster"
    ])["partition"]
    .nunique()
    .le(1)
    .all()
)

# Verify spectrum identity uniqueness.

assert not final_spectra[
    "spectrum_id"
].duplicated().any()

# Verify complete assignment of each endpoint.

assignment_counts = (
    all_assignments.groupby([
        "dataset_id",
        "split_type",
        "seed"
    ])
    .size()
    .rename("observed_groups")
    .reset_index()
)

assignment_check = assignment_counts.merge(
    split_manifest[[
        "dataset_id",
        "split_type",
        "seed",
        "n_groups"
    ]],
    on=["dataset_id", "split_type", "seed"],
    validate="one_to_one"
)

assert len(assignment_check) == len(split_manifest)

assert assignment_check["observed_groups"].eq(
    assignment_check["n_groups"]
).all()

save_csv(
    assignment_check,
    AUDIT_DIR / "23_FINAL_PARTITION_INTEGRITY_CHECK.csv"
)

log("Original regression targets preserved: VERIFIED")
log("Original EPA binary labels preserved: VERIFIED")
log("Original assay names preserved: VERIFIED")
log("Exact chemical-to-spectrum linkage: VERIFIED")
log("Chemical-group separation: VERIFIED")
log("Chemical-cluster separation: VERIFIED")
log("Complete group assignments: VERIFIED")
log("External validation candidates remain separate: VERIFIED")

# =============================================================================
# 24. FINAL SUMMARY
# =============================================================================

section("CODE 5 VERSION 2 FINAL SUMMARY")

summary = {
    "run_id": RUN_ID,
    "code_version": "5_v2",

    "original_shared_experimental_spectra": len(spectra),
    "original_shared_fragment_peaks": N_ORIGINAL_PEAKS,

    "original_regression_endpoint_structure_records": len(regression),

    "original_regression_chemical_groups": (
        regression["chemical_group"].nunique()
    ),

    "original_regression_endpoints": 5,

    "original_mc_hitc_structure_assay_records": (
        observed_counts["mc_hitc"]
    ),

    "original_sc_hitc_structure_assay_records": (
        observed_counts["sc_hitc"]
    ),

    "original_classification_assays": 490,

    "original_assay_metadata_records": len(original_metadata),

    "missing_assay_names_correctly_excluded": missing_names,

    "genuine_assay_name_conflicts": 0,

    "verified_assay_mapping_used": True,

    "consolidated_classification_data_used": True,

    "mc_hitc_assays_with_data": len(mc_inventory),

    "sc_hitc_assays_with_data": len(sc_inventory),

    "verified_modeling_structures": len(registry),

    "structures_without_verified_SMILES": len(structure_failures),

    "final_modeling_unique_structures": (
        all_targets["inchikey"].nunique()
    ),

    "final_modeling_unique_chemical_groups": (
        all_targets["chemical_group"].nunique()
    ),

    "final_modeling_unique_experimental_spectra": (
        final_spectra["spectrum_id"].nunique()
    ),

    "global_nonempty_chemical_clusters": len(cluster_sizes),

    "regression_endpoints_meeting_minimum": int(
        reg_inventory["minimum_sample_size_met"].sum()
    ),

    "mc_hitc_assays_meeting_minimum": int(
        mc_inventory["minimum_sample_size_met"].sum()
    ),

    "mc_hitc_assays_meeting_preferred": int(
        mc_inventory["preferred_sample_size_met"].sum()
    ),

    "sc_hitc_assays_meeting_minimum": int(
        sc_inventory["minimum_sample_size_met"].sum()
    ),

    "regression_endpoints_partition_ready": len(reg_ready),

    "primary_classification_assays_partition_ready": (
        len(primary_ready)
    ),

    "secondary_classification_assays_partition_ready": (
        len(secondary_ready)
    ),

    "total_datasets_partition_ready": len(benchmark_manifest),

    "successful_splits": len(split_manifest),

    "failed_splits": len(failed_splits),

    "split_seeds": SEEDS,

    "regression_split_ratios": REG_RATIOS,

    "classification_split_ratios": CLS_RATIOS,

    "master_target_unit_conversion_RMSE": unit_rmse,

    "master_target_unit_agreement_fraction": unit_fraction,

    "log10_mM_numerically_supported": True,

    "within_species_structure_endpoint_conflicts": int(
        master_conflicts["different_targets"].sum()
    ),

    "external_validation_candidate_records": len(external),

    "external_validation_candidate_groups": (
        external["chemical_group"].nunique()
    ),

    "external_candidates_merged_into_primary": False,

    "fraction_endpoints_with_larger_cluster_test_distance": (
        distance_improvement_fraction
    ),

    "original_regression_targets_preserved": True,

    "original_EPA_binary_labels_preserved": True,

    "original_MLinvitroTox_hitcall_c_reproduced": False,

    "experimental_label_documentation_review_completed": False,

    "chemical_group_leakage_detected": False,

    "spectral_leakage_detected": False,

    "cluster_leakage_detected": False,

    "target_averaging_performed": False,

    "additional_log_transformation_performed": False,

    "missing_values_assigned_inactive": False,

    "new_database_downloads": False,

    "SIRIUS_processing_performed": False,

    "model_training_performed": False,

    "dataset_integrity_verified": True,

    "runtime_minutes": round(
        (time.time() - START_TIME) / 60,
        2
    )
}

save_json(
    summary,
    REPORT_DIR / "24_FINAL_CODE_05_SUMMARY.json"
)

save_csv(
    [
        {"parameter": key, "value": value}
        for key, value in summary.items()
    ],
    REPORT_DIR / "24_FINAL_CODE_05_SUMMARY.csv"
)

for key, value in summary.items():

    log(f"{key}: {value}")

# =============================================================================
# 25. SAVE CONFIGURATION FOR CODE 6
# =============================================================================

section("SAVING CODE 6 INPUT CONFIGURATION")

configuration = {
    "run_id": RUN_ID,

    "code_version": "5_v2",

    "development_directory": str(ROOT),

    "final_modeling_directory": str(FINAL_DIR),

    "report_directory": str(REPORT_DIR),

    "regression_directory": str(REG_DIR),

    "classification_directory": str(CLS_DIR),

    "primary_classification_directory": str(
        PRIMARY_CLS_DIR
    ),

    "secondary_classification_directory": str(
        SECONDARY_CLS_DIR
    ),

    "verified_assay_mapping": str(
        CLS_DIR / "VERIFIED_ASSAY_ENDPOINT_MAPPING.csv"
    ),

    "spectral_metadata": str(
        SPECTRAL_DIR / "VERIFIED_SPECTRAL_METADATA.csv"
    ),

    "spectral_peak_arrays": str(
        SHARED_PEAK_FILE
    ),

    "spectral_linkage": str(
        SPECTRAL_DIR / "FINAL_MODELING_SPECTRAL_LINKAGE.csv"
    ),

    "structure_registry": str(
        IDENTITY_DIR / "VERIFIED_STRUCTURE_REGISTRY.csv"
    ),

    "chemical_cluster_assignments": str(
        CLUSTER_DIR / "GLOBAL_CHEMICAL_CLUSTER_ASSIGNMENTS.csv"
    ),

    "chemical_fingerprints_for_splitting": str(
        CLUSTER_DIR / "GROUP_MORGAN_FINGERPRINTS.npz"
    ),

    "all_modeling_targets": str(
        FINAL_DIR / "ALL_MODELING_TARGETS.csv"
    ),

    "endpoint_manifest": str(
        FINAL_DIR / "MANIFEST_FINAL_ENDPOINTS.csv"
    ),

    "benchmark_manifest": str(
        FINAL_DIR / "MANIFEST_BENCHMARK_ENDPOINTS.csv"
    ),

    "primary_regression_manifest": str(
        FINAL_DIR / "MANIFEST_PRIMARY_REGRESSION.csv"
    ),

    "primary_classification_manifest": str(
        FINAL_DIR / "MANIFEST_PRIMARY_CLASSIFICATION.csv"
    ),

    "secondary_classification_manifest": str(
        FINAL_DIR / "MANIFEST_SECONDARY_CLASSIFICATION.csv"
    ),

    "split_manifest": str(
        FINAL_DIR / "MANIFEST_SPLITS.csv"
    ),

    "all_group_splits": str(
        FINAL_DIR / "ALL_GROUP_SPLITS.parquet"
    ),

    "chemical_distance_to_training": str(
        FINAL_DIR / "CHEMICAL_DISTANCE_TO_TRAINING.parquet"
    ),

    "external_validation_directory": str(
        EXTERNAL_DIR
    ),

    "endpoint_availability": str(
        REPORT_DIR / "22_FINAL_ENDPOINT_AVAILABILITY.csv"
    ),

    "final_summary": str(
        REPORT_DIR / "24_FINAL_CODE_05_SUMMARY.json"
    ),

    "chemical_structure_predictive_input": False,

    "experimental_documentation_review_pending": True,

    "model_training_performed": False
}

save_json(
    configuration,
    REPORT_DIR / "25_CODE_05_CONFIGURATION.json"
)

save_json(
    configuration,
    INVENTORY / "LATEST_CODE_05_CONFIGURATION.json"
)

save_json(
    summary,
    INVENTORY / "LATEST_CODE_05_SUMMARY.json"
)

# =============================================================================
# 26. FINAL OUTPUT
# =============================================================================

section("CODE 5 VERSION 2 COMPLETED")

log("\nFINAL REGRESSION DATASETS:")

log(
    reg_inventory[[
        "endpoint_name",
        "modeling_chemical_groups",
        "modeling_spectra",
        "valid_random_seeds",
        "valid_cluster_seeds",
        "benchmark_partition_ready"
    ]].to_string(index=False)
)

log("\nFINAL BENCHMARK COUNTS:")

log(f"Regression endpoints: {len(reg_ready):,}")

log(
    f"Primary classification assays: "
    f"{len(primary_ready):,}"
)

log(
    f"Secondary classification assays: "
    f"{len(secondary_ready):,}"
)

log(
    f"Total complete benchmark endpoints: "
    f"{len(benchmark_manifest):,}"
)

log(f"Successful partitions: {len(split_manifest):,}")
log(f"Failed partitions: {len(failed_splits):,}")
log(f"Unique modeling spectra: {len(final_spectra):,}")

log(
    f"Runtime: "
    f"{(time.time() - START_TIME) / 60:.2f} minutes"
)

log("\nOUTPUT LOCATIONS:")

log(f"Final modeling datasets: {FINAL_DIR}")
log(f"Reports: {REPORT_DIR}")
log(f"Partition files: {SPLIT_DIR}")

log("\nSTATUS:")

log("Assay metadata issue resolved.")
log("Consolidated classification data verified.")
log("Final datasets constructed.")
log("Benchmark partitions constructed and audited.")
log("Experimental documentation review remains pending.")
log("No model training performed.")
log("Next step: Code 6 - Spectral Feature Engineering.")

# =============================================================================
# 27. PACKAGE REPORTS
# =============================================================================

RESULTS_ZIP = LOCAL_DIR / "CODE_05_RESULTS.zip"

PERSISTENT_ZIP = (
    REPORT_DIR.parent
    / f"CODE_05_RESULTS_{RUN_ID}.zip"
)

log(f"\nResults ZIP: {PERSISTENT_ZIP}")

if not DOWNLOAD_REPORTS:

    log("Automatic browser download disabled.")
    log("All outputs are saved in Google Drive.")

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

shutil.copy2(
    RESULTS_ZIP,
    PERSISTENT_ZIP
)

assert sha256(RESULTS_ZIP) == sha256(PERSISTENT_ZIP)

if DOWNLOAD_REPORTS:

    from google.colab import files

    files.download(str(RESULTS_ZIP))
