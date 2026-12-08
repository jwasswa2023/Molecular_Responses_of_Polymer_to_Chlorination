# Molecular Responses of Polymer to Chlorination

Computational research archive for the molecular characterization, chlorination responses, and predicted toxicological profiles of dissolved organic constituents from ten polymer materials.

## Study materials

PA6, PCL, PE, PET, PP, PS, PVC, TPU Ester, TPU Ether, and TPU Hard.

## Repository map

| Directory | Contents | Status |
|---|---|---|
| CODES/01_MOLECULAR_CHLORINATION_RESPONSE | R reconstruction and bootstrap classification | Recovered reconstruction |
| CODES/02_MACHINE_LEARNING_CHLORINATION_RESPONSE | Molecular representations, random forest, LOPO, ablation, SHAP, uncertainty | Recovered |
| CODES/03_CHEMICAL_ANNOTATION | Formula/class/identity analysis | Original scripts pending |
| CODES/04_CHLORINATION_SIGNATURES | Isotope, formula differences, homologous series | Original scripts pending |
| CODES/05_TRANSFORMATION_PRODUCTS | Precursor–product pairing and fragmentation | Original scripts pending |
| CODES/06_SPECTRAL_TOXICITY_PREDICTION | LightGBM spectral modeling and hazard analysis | Codes 6–10 recovered |
| DATA, PROCESSED_DATA | Original and intermediate datasets | Not bundled; see DATA_AVAILABILITY.md |
| RESULTS, FIGURES, TRAINED_MODELS | Manuscript outputs, metrics, and fitted models | Not bundled |
| REPRODUCIBILITY | Export script and checksums | Included |

## Reproduction

Read README_SECTIONS_1_1_AND_1_2.md for the original random-forest workflow and its limitations.
Read CODES/06_SPECTRAL_TOXICITY_PREDICTION/README.md for the toxicity workflow.

The recovered scripts preserve original filenames, workflow settings, and Google Colab paths. They are archival sources, not a newly integrated portable pipeline. Run on a copy of the original study directory, not the only copy, because historical scripts may write to existing result paths. Preserve the original response classifications and feature linkage tables used for the paper.

The toxicity and response prediction workflows are separate: random forest predicts response classes; LightGBM predicts acute fish toxicity and in vitro assay activity from MS/MS.

All toxicity predictions are descriptive potential hazard indicators, not experimentally confirmed mixture toxicity or environmental risk.

## Archive completeness

This starter contains recovered code and documentation, without raw experimental data, full third-party datasets, or trained models. Original data acquisition and preparation scripts for toxicity Codes 1–5 and earlier chemistry scripts still need recovery. Do not describe this starter as the complete reproducibility archive.

See DATA_AVAILABILITY.md for the steps to preserve the complete private project and prepare a reviewed public release. No license is assigned here; the author must determine permissions for original code and third-party resources before publication.
