# Spectral toxicity prediction

Final recovered execution sequence:
1. Code 6: spectral features (F6 combined, 3,047 features).
2. Code 7 V5: LightGBM, chemical-grouped random 70/15/15 split, 60 sampled hyperparameter configurations per endpoint.
3. Code 8: apply the retained 112 models to experimental polymer MS/MS spectra.
4. Code 9 V2 corrected: link predictions to the original response feature table without recomputing R or response classes.
5. Code 9B: overall hydrolysis versus chlorination.
6. Code 10: R and response-class analysis.
7. Code 10B verified: combined manuscript figure.

Codes 1–5 (experimental spectral/target dataset inventory, acquisition, verification, and preparation) must be supplied from the original archive. Keep their outputs as essential inputs for Code 6.

Historical reported results: 415 models trained (2 regression and 413 assay classifiers), 112 retained (1 regression and 111 classifiers). Fish flow-through LC50 test RMSE 1.09 log units, MAE 0.85, R² 0.39. Original response-feature coverage: 17,436/17,447 (99.94%). Classification scores were not calibrated. Confirm target units from original documentation before publication. Retained models were screened on test performance, so these scores are descriptive rather than an independent estimate after model selection.

The previous versions are archival only; use the final sequence above for reference. These scripts have been syntax checked, not rerun against the original data here.
