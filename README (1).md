# Molecular Responses of Polymer-Associated Organic Matter to Aqueous Chlorination: From Chemical Composition to Chlorinated Transformation Products

This repository accompanies a nontarget LC–HRMS/MS investigation of polymer-associated dissolved organic constituents and their responses to aqueous chlorination. It contains analytical code, molecular-feature data, spectral data, and documentation for chemical characterization, response classification, machine-learning analyses, transformation-product prioritization, and predicted toxicological hazard.

## Study materials

Ten polymer materials were investigated: polyamide-6 (PA6), polycaprolactone (PCL), polyethylene (PE), polyethylene terephthalate (PET), polypropylene (PP), polystyrene (PS), polyvinyl chloride (PVC), and three thermoplastic polyurethane formulations (TPU Ester, TPU Ether, and TPU Hard). Chlorination treatments were compared with hydrolysis controls.

## Repository organization

### Analysis code

| Directory | Analysis | Manuscript output |
|---|---|---|
| [00 — Molecular landscape](CODES/%2000_MOLECULAR_LANDSCAPE) | Cross-polymer feature sharing, elemental composition, and chemical-class distributions | Figure 1 |
| [01 — Molecular chlorination response](CODES/01_MOLECULAR_CHLORINATION_RESPONSE) | Feature-level chlorination response (R), bootstrap response classification, molecular descriptors, chlorine-formula enrichment, and formula-change signatures | Figure 2 |
| [02 — Machine learning of chlorination responses](CODES/02_MACHINE_LEARNING_CHLORINATION_RESPONSE) | Six molecular representations, random forest training, random and leave-one-polymer-out evaluation, controlled ablation, SHAP, and prediction reliability | Figure 3 |
| [03 — Chemical annotation](CODES/03_CHEMICAL_ANNOTATION_FIGURE4) | Control-associated identity exclusion, candidate consolidation, functional-group assignment, and cross-polymer occurrence | Figure 4 |
| [04 — Chlorination signatures](CODES/04_CHLORINATION_SIGNATURES) | Homologous-series analysis, integration of ChloroFinder and SIRIUS evidence, and response-supported transformation candidates | Figure 5 |
| [05 — Transformation products](CODES/05_TRANSFORMATION_PRODUCTS) | Precursor–product screening, chlorine isotope evidence, MS/MS similarity, and chlorine-associated fragment shifts for additive-associated products and PA6 products | Precursor–product figures |
| [06 — Spectral toxicity prediction](CODES/06_SPECTRAL_TOXICITY_PREDICTION) | Experimental toxicity data recovery, spectral feature construction, LightGBM training, toxicity prediction, and treatment/response-class comparisons | Toxicological response figure |

### Experimental data

| Directory | Contents |
|---|---|
| [DATA/ORIGINAL_QUANTITATIVE_FEATURES](DATA/ORIGINAL_QUANTITATIVE_FEATURES) | Original LC–HRMS quantitative feature tables for the ten polymers |
| [DATA/CLEANED_INPUTS](DATA/CLEANED_INPUTS) | Cleaned quantitative feature tables; the historical ten-file input set and filenames must be restored for the original analysis scripts |
| [DATA/MGF](DATA/MGF) | Experimental MS/MS spectra for the ten polymers |
| [DATA/SIRIUS_OUTPUT](DATA/SIRIUS_OUTPUT) | Processed SIRIUS annotation tables for the ten polymers |
| [TRAINED_MODELS](TRAINED_MODELS) | Model documentation; fitted model binaries are not presently deposited |
| [REPRODUCIBILITY](REPRODUCIBILITY) | Supporting reproducibility and archive documentation |

Additional processed inputs and reference outputs belong with their corresponding analytical workflows. Preserve the directory hierarchy described by each workflow's README.

## Reproducing the analyses

Clone or download the repository:

```bash
git clone https://github.com/jwasswa2023/Molecular_Responses_of_Polymer_to_Chlorination.git
cd Molecular_Responses_of_Polymer_to_Chlorination
```

Use the Python dependencies specified for the relevant workflow. The original machine-learning workflows were executed in Google Colab. Some scripts use historical Google Drive paths and configuration files; others accept a study-root argument or environment variable. Restore the expected filenames and directory structure or adapt the paths in a separate working copy. Run scripts in numerical order within each workflow, unless starting from an explicitly documented processed-data checkpoint.

### 00–02. Molecular composition, response analysis, and response prediction

1. Run the molecular-landscape analysis, then the Figure 1 plotting script. Inputs include the historical cleaned quantification tables, formula annotations (`FINAL_*.csv`), and `ALL_CLASSES.csv`.
2. Run the R reconstruction and bootstrap classification script. Use the original formula-annotated `feature_level_chlorination_response.csv` as the authoritative reference for the manuscript; the recovered reconstruction is not a substitute for the historical classifications. Use the Figure 2 script with this original annotated table.
3. Run the three main random forest scripts in Folder 02: representation construction, training/evaluation, and ablation/SHAP/figure generation. The optional previous analyses are provided for transparency rather than required for the final figure.

The RF analyses compare six molecular representations using 60 randomized hyperparameter configurations and polymer-grouped cross-validation. Final LOPO evaluation uses fixed hyperparameters selected globally, rather than nested hyperparameter selection within each held-out-polymer fold. Exact replication requires the original feature-response table and definitive feature-to-MGF linkage (`01_definitive_feature_MGF_linkage.csv`), in addition to the experimental spectra.

See [the response and RF workflow documentation](README_SECTIONS_1_1_AND_1_2.md) and [dependencies](requirements_sections_1_1_2.txt).

### 03. Chemical annotation

Run `01_analyze_prioritized_candidates.py` followed by `02_plot_prioritized_candidates_figure4.py`. The workflow starts with the historical candidate/scan-ID export and curated functional-group assignments, excludes candidates detected in DI-water controls, and reproduces the final 33 prioritized identities from 55 initial candidates. The upstream SIRIUS/library search and manual curation are not rerun by this package.

See [Folder 03 documentation](CODES/03_CHEMICAL_ANNOTATION_FIGURE4/README.md).

### 04–05. Chlorination signatures and transformation products

Folder 04 contains four primary scripts for homologous-series reconstruction, evidence integration, cross-workflow matching and Figure 5 generation. These reproduce the reported results from the original processed ChloroFinder, SIRIUS and response-supported evidence tables.

Folder 05 contains four primary scripts for additive precursor screening, additive spectral analysis/plotting, PA6 formula-based screening, and PA6 spectral analysis/plotting. The workflow reproduces the four selected additive relationships and ten main PA6 panels, with supplementary PA6 panels, from archived evidence and peak arrays. Candidate relationships are putative, not definitive structure or reaction-pathway assignments.

The full processed input directories described in the [Folder 04 README](CODES/04_CHLORINATION_SIGNATURES/README.md) and [Folder 05 README](CODES/05_TRANSFORMATION_PRODUCTS/README.md) are required. For Folder 05, restore the original package layout with separate `CODES/` and `DATA/` subdirectories, or set `PLASTIC_STUDY_DIR` to the actual directory containing the complete processed input hierarchy and run the scripts at their deposited locations. The top-level general DATA folder alone is not sufficient. MGF files do not contain the MS1 isotope evidence needed to independently reconstruct the isotope panels. The compact selected MS1/MS2 peak caches enable figure reproduction without re-extracting the entire mzML collection.

### 06. MS/MS-based toxicity prediction

The toxicity code is separate from the random forest response-classification workflow. It recovers experimental toxicity data associated with MS2Tox and MLinvitroTox, links chemical records to experimental reference spectra, constructs spectral descriptors, and develops endpoint-specific LightGBM models.

Run the stages in the sequence documented in [Folder 06](CODES/06_SPECTRAL_TOXICITY_PREDICTION/README.md):

- Codes 1–5 V2: source data recovery, experimental spectral matching, toxicity target preparation and grouped partitions.
- Code 6: spectral feature engineering.
- Code 7 V5: model development, 60-trial randomized hyperparameter optimization, evaluation and screening.
- Code 8: prediction for experimental polymer MS/MS spectra.
- Codes 9 V2 and 9B: linkage to the historical polymer response data and hydrolysis–chlorination comparison.
- Codes 10 and 10B: response-class analysis and manuscript figure.

The source acquisition workflow uses MS2Tox, MLinvitroTox, MassBank (Zenodo record 24082491), and EPA ToxCast invitroDB v4.1. Preserve exact source releases and configuration files. Fitted models are not required if retraining from the original training data is feasible; alternatively, depositing the final model/preprocessing artifacts or prediction tables enables independent application or figure reproduction without retraining.

Two aquatic toxicity regression and 413 assay-specific classification models were developed; one regression model and 111 classification models met the historical application-screening criteria. Toxicological predictions are descriptive indicators of potential hazard, not experimentally measured mixture toxicity or quantitative environmental risk estimates. Classification scores are uncalibrated.

## Reproducibility and data availability

The repository provides the core analytical scripts and selected experimental data. Reproduction from archived, processed inputs is distinct from regenerating every intermediate from raw instrument files or repeating external database searches. In particular, retain or deposit:

- The complete historical cleaned quantification set, with original filenames and documented QC treatment; reconstructed replicate means do not constitute independent replicates.
- The original formula-annotated feature-response table, definitive feature-to-MGF linkage, and chemical-class assignments.
- The complete processed input directories for the chlorination-signature and precursor–product workflows, including selected MS1/MS2 evidence caches.
- Versioned toxicity source data or reliable source-release links, the historical modeling configuration, and the exact final dataset/partition manifest or a documented procedure that regenerates it.

Scripts and data checkpoints have different verification levels: the packaged Figure 4, Figure 5, and precursor–product analyses were compared numerically with archived results from their respective processed inputs; a fresh end-to-end run of the entire public repository, including the historical response/RF and toxicity model-development workflows, has not been independently verified. Large raw files and third-party resources may require separate deposits or acquisition. See the individual workflow documentation for precise input requirements and limitations.

## Citation and reuse

Please cite the associated manuscript when using these materials. Publication metadata and a persistent data/code release identifier should be added when available. External software and databases retain their respective licenses and attribution requirements; this repository does not grant additional rights over third-party datasets.
