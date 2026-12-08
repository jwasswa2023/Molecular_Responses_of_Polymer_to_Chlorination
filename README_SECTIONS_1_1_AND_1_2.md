# Molecular Responses of Polymer — Sections 1.1 and 1.2

This repository supplement preserves recovered computational source files for
molecular chlorination responses and prediction of chlorination responses.
These random-forest analyses are distinct from the later spectral LightGBM
toxicity models; neither is a substitute for the other.

## 1.1 Molecular chlorination response analysis

`CODES/01_MOLECULAR_CHLORINATION_RESPONSE/01_reconstruct_R_and_bootstrap.py`
reads the ten historical cleaned quantitative CSV files, uses the six active
replicate columns, sets non-finite and negative intensities to zero, computes
the polymer-specific pseudocount and R, retains features reproducible in at
least one treatment, assigns occurrence-defined responses, and estimates
response probabilities via bootstrap resampling.

**Provenance limitation:** the source is the recovered November 4 reconstruction
script, not a verified copy of the original historical R/response code.
Its 1,000 iterations and seed 2026 are explicitly reconstruction choices.
The original response CSV remains authoritative for the manuscript and all
downstream analyses. The script writes a separate reconstruction and makes
a reference-comparison audit if the original CSV is present. Do not replace
the reference to force agreement.

The original cleaned inputs included reconstructed mean columns for three
anomalous replicates (TPU Hard Chloro_2, PE Chloro_3, PCL Hydro_1). These are
not additional independent measurements; the historical active-column
reconstruction is included for reproducibility, not as an independent
replicate-based inferential analysis. Preserve genuine replicate counts
and QC records in the archive and describe the correction in the manuscript.

## 1.2 Machine learning-based prediction and interpretation

Run the three scripts, in sequence, from
`CODES/02_MACHINE_LEARNING_CHLORINATION_RESPONSE/`:

1. `01_build_molecular_representations.py`: builds MS1 molecular descriptors,
   MS/MS fragment fingerprints, neutral-loss fingerprints and interpretable
   signatures from the definitive feature-to-MGF linkage and original spectra.
2. `02_random_forest_training_evaluation_UQ.py`: restricts to a common
   formula-assigned cohort; constructs six representations; optimizes 60
   sampled hyperparameter/representation configurations using five polymer-grouped
   folds; evaluates fixed-parameter LOPO and five 80/20 stratified random
   splits; saves macro-F1, balanced accuracy, MCC, macro ROC-AUC and macro AUPRC,
   as well as ECE and entropy-based error-detection AUROC for all six
   representations. The source seed is 42.
3. `03_controlled_ablation_SHAP_figure3.py`: uses the same locked full-integrated
   RF configuration in each ablation; paired Wilcoxon tests with Holm
   adjustment; held-out stratified SHAP samples; renders final Figure 3,
   including the six-representation calibration and uncertainty panel.

**Validation terminology:** the final 60-trial pipeline globally optimizes
hyperparameters using polymer-grouped CV over the complete cohort, then
reuses those parameters in the outer LOPO assessments. The held-out polymer
is excluded from model fitting in each LOPO fold, but not from the prior
global hyperparameter selection. This is fixed-parameter LOPO, not fully
nested LOPO or wholly independent model-selection validation. The separate
historical strict-nested full-integrated RF script is included in
`OPTIONAL_PREVIOUS_ANALYSES/` for transparency, not as the source of the
six-representation final results. The linkage audit is also optional;
it is not a substitute for the definitive linkage builder.

## Inputs and outputs

The recovered originals use the original Google Colab path:
`/content/drive/MyDrive/Colab Notebooks/NEW PLASTIC STUDY`. All files should
be retained with their original filenames. Use an isolated copy of the
study data for reruns because the original ML scripts write to the historical
results paths. In Colab, upload these scripts and use `%run` with each path;
outside Colab the original mounting lines and root path need adaptation.

Required inputs:
- `CLEANED_INPUTS/`: ten quantitative CSVs
- `RESULTS/MOLECULAR_RESPONSE_LANDSCAPE/feature_level_chlorination_response.csv`:
  original feature-level response reference
- `RESULTS/MS2_DEFINITIVE_LINKAGE/01_definitive_feature_MGF_linkage.csv`:
  original definitive feature-to-MGF link table (the exact builder was not
  recovered; preserve this table as a processed input)
- ten original MGF files, listed explicitly in the representation-builder script
- if bypassing representation construction, preserve
  `RESULTS/MOLECULAR_REPRESENTATION_STEP3/` in full.

Main outputs:
- `RESULTS/MOLECULAR_RESPONSE_RECONSTRUCTION/COMBINED_ACTIVE_COLUMNS/`
- `RESULTS/MOLECULAR_REPRESENTATION_STEP3/`
- `RESULTS/FIGURE3_FINAL_ML/01_MODEL_VALIDATION_FAST60/`
- `RESULTS/FIGURE3_FINAL_ML/02_ABLATION_SHAP_FINAL/`
- `RESULTS/MANUSCRIPT_FINAL_FIGURES/FIGURE_3_FINAL/`

Run Code 11 separately to preserve original and processed data including
the MS2Tox / MLinvitroTox toxicity workflow. Do not treat the Code 11 archive
as a public-release package; review dataset rights, unpublished material,
and credentials before sharing. This supplement contains code only.

## Source integrity and verification

The six Python files are verbatim recovered sources; the three pasted-text
sources were copied to .py files without changing their contents. See
`SOURCE_PROVENANCE.csv` for the source names and hashes. The code has been
syntax checked, but the original experimental inputs and complete RF results
have not been rerun here. Verify results and the exact historical software
versions against the archived manuscript outputs before publication.
