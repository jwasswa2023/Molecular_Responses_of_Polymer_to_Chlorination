# Spectral toxicity prediction of polymer-derived dissolved constituents

This directory contains the selected reproducibility workflow for the manuscript. It excludes the two standalone diagnostic scripts (3B-1 and 5A) and superseded model/prediction/figure versions. Necessary integrity checks and upstream data dependencies remain in the retained scripts.

## Choose an entry point

- **Reproduce model training from the archived experimental data:** restore the final Code 5 dataset and its referenced metadata, peak arrays, linkage, targets, manifests and chemical splits, plus the matching configuration. Run Code 6 and then Code 7 V5. Alternatively restore Code 6 matrices and configuration and start at Code 7 V5.
- **Reproduce polymer predictions without training:** restore the Code 6 preprocessing configuration, Code 7 V5 retained model artifacts, thresholds and manifests, and the ten MGF inputs. Run Code 8 onward. Code 9 also requires the original feature-response table and cleaned quantification CSVs.
- **Reproduce the manuscript figure:** restore the verified Code 9, 9B and 10 outputs and original response data; run Code 10B.
- **Reconstruct the training database:** run Codes 1–5 in the order below, using the archived original source files and snapshots wherever possible. This is optional when the exact historical training datasets are provided. Do not substitute newly retrieved data for the authoritative historical dataset without reporting differences.

## Script sequence

| Stage | Script | Purpose |
|---|---|---|
| 1 | `CODE_01_ORIGINAL_DATA_RECOVERY.py` | Original source data recovery and inventory |
| 2 | `CODE_02_MS2TOX_EXPERIMENTAL_SPECTRA.py` | Recover aquatic toxicity data and experimental spectra |
| 3 | `CODE_03_MLINVITROTOX_EXPERIMENTAL_DATA.py` | Recover original in vitro study membership and metadata |
| 3A-1 | `CODE_03A1_MASSBANK_OFFICIAL_DOWNLOAD.py` | Download verified MassBank release |
| 3A-2 | `CODE_03A2_SHARED_SPECTRAL_RECOVERY.py` | Recover matched experimental spectra |
| 3B | `CODE_03B_EPA_ACTIVITY_RECOVERY.py` | Recover EPA activity source data |
| 3B-2 | `CODE_03B2_EXPERIMENTAL_ACTIVITY_PAIRING.py` | Extract experimental activity and pair spectra |
| 4 | `CODE_04_REGRESSION_TARGET_VERIFICATION.py` | Verify aquatic toxicity target provenance |
| 4B | `CODE_04B_SOURCE_SPECIFIC_REGRESSION.py` | Finalize source-specific regression datasets |
| 5 V2 | `CODE_05_V2_FINAL_MODELING_DATASETS.py` | Construct final targets, linkage and chemical partitions |
| 6 | `CODE_06_FULLY_CORRECTED.py` | Create spectral representations |
| 7 V5 | `CODE_07_V5_COLAB_60_TRIALS_EARLY_STOPPING.py` | Train and screen LightGBM models |
| 8 | `CODE_08_POLYMER_TOXICITY_PREDICTION.py` | Apply retained models to polymer spectra |
| 9 V2 | `CODE_09_V2_CORRECTED.py` | Link predictions to original response features |
| 9B | `CODE_09B_OVERALL_TOXICITY_FIGURE.py` | Compare hydrolysis and chlorination |
| 10 | `CODE_10_R_TOXICITY_ANALYSIS.py` | Analyze R and response classes |
| 10B | `CODE_10B_COMBINED_FIGURE_VERIFIED.py` | Generate final manuscript figure |

## Execution environment

These are Colab-oriented historical scripts. Dependencies are listed in requirements.txt, which is an inventory rather than a pinned historic environment. Colab provides google.colab. In Colab, mount Drive once and run the selected script with %run and its actual path. The default study root is:

`/content/drive/MyDrive/Colab Notebooks/NEW PLASTIC STUDY`

Keep the historical directory structure and configurations; to execute on another machine or under a new root, adapt the paths in scripts and configuration JSONs in a separate working copy. Do not run directly on the only copy of manuscript data: historically several scripts write to fixed run directories and update LATEST configuration files. Some historical acquisition scripts may download external data, and some scripts generate downloadable ZIPs. Have sufficient disk space and verify source versions before running.

## Data required for numerical reproducibility

| Original study-relative location | Contents |
|---|---|
| TOXICITY_STUDY/SPECTRAL_TOXICITY_MODEL_DEVELOPMENT/01_EXPERIMENTAL_TOXICITY_DATA | Original MS2Tox and MLinvitroTox experimental data |
| TOXICITY_STUDY/SPECTRAL_TOXICITY_MODEL_DEVELOPMENT/02_MASSBANK_SPECTRA | Reference spectra, source metadata and official MassBank release records |
| TOXICITY_STUDY/SPECTRAL_TOXICITY_MODEL_DEVELOPMENT/06_SPECTRAL_VALIDATION | Source-specific paired datasets |
| TOXICITY_STUDY/SPECTRAL_TOXICITY_MODEL_DEVELOPMENT/FINAL_MODELING_DATASETS/20261203_004655 | Final Code 5 datasets and partitions |
| TOXICITY_STUDY/SPECTRAL_TOXICITY_MODEL_DEVELOPMENT/03_SPECTRAL_FEATURES/20261203_013051 | Final Code 6 features and preprocessing |
| TOXICITY_STUDY/SPECTRAL_TOXICITY_MODEL_DEVELOPMENT/00_DATA_INVENTORY | Configuration JSONs and execution reports specifying the exact input paths |
| TOXICITY_STUDY/SPECTRAL_TOXICITY_MODEL_DEVELOPMENT/04_LIGHTGBM_MODEL_DEVELOPMENT/LIGHTGBM_TOXICITY_MODELS_V5_COLAB_STANDARD_RAM | Hyperparameter results, test predictions, actual split assignments, model manifests, metrics and fits |
| TOXICITY_STUDY/01_INPUT_DATA/MSMS_SPECTRA | Original ten polymer MGF files |
| CLEANED_INPUTS | Quantification files used for feature identity |
| RESULTS/MOLECULAR_RESPONSE_LANDSCAPE/feature_level_chlorination_response.csv | Original authoritative R and response classes |
| TOXICITY_STUDY/SPECTRAL_TOXICITY_MODEL_DEVELOPMENT/05_POLYMER_TOXICITY_PREDICTIONS/CODE_08_V1 | Polymer prediction results |
| TOXICITY_STUDY/SPECTRAL_TOXICITY_MODEL_DEVELOPMENT/06_GLOBAL_TOXICITY_ANALYSIS/CODE_09_V2_CORRECTED | Original-feature linkage and predictions |
| TOXICITY_STUDY/SPECTRAL_TOXICITY_MODEL_DEVELOPMENT/06_GLOBAL_TOXICITY_ANALYSIS/CODE_09B_OVERALL_COMPARISON | Overall comparison data |
| TOXICITY_STUDY/SPECTRAL_TOXICITY_MODEL_DEVELOPMENT/07_RESPONSE_TOXICITY_ANALYSIS/CODE_10_V1 | Response-class analysis |
| TOXICITY_STUDY/SPECTRAL_TOXICITY_MODEL_DEVELOPMENT/07_RESPONSE_TOXICITY_ANALYSIS/CODE_10B_COMBINED_FIGURE_VERIFIED | Final figure and audit |

The original acquisition used the MS2Tox and MLinvitroTox resources, MassBank 2026.11 (Zenodo record 24082491), and EPA ToxCast invitroDB v4.1. Archive the source metadata, release identifiers and repository revisions alongside the selected datasets. Data and models are not contained in this code ZIP; add reviewed datasets or links to the data deposit after permission and size checks. The full Code 11 private archive is not intended for unrestricted public redistribution.

## Historical results and interpretation

The final model-development run trained 2 regression and 413 assay-specific classifiers using F6 (3047 features), a chemical-grouped random 70/15/15 split, seed 42 and 60 randomized trials per endpoint. One fish flow-through LC50 model and 111 classification models were retained based on screening of held-out test performance. Classification scores are uncalibrated. The retained regression model had RMSE 1.09 log units, MAE 0.85 and R2 0.39. Verify endpoint units from the original documentation. Final feature linkage covered 17,436 of 17,447 original response features. These are descriptive potential hazard indicators, not experimental mixture toxicity or environmental risk. Testing was used for model screening; retained model performance is not an independent post-selection estimate.

## Code provenance and validation

See PUBLICATION_CODE_MANIFEST.csv for source and release SHA-256 checksums. The only edits to the recovered scripts are guards around Google Drive mounting to avoid an unnecessary remount. The 3A-1 source was previously transcribed from inline chat with compact formatting and console output; this release preserves that transcription. The standalone diagnostic code 3B-1 and 5A are not required by direct downstream file references; all actual preparation steps remain. The publication scripts have passed syntax and mount-only AST equivalence checks; data acquisition, training and scientific outputs were not rerun or numerically verified here. 
