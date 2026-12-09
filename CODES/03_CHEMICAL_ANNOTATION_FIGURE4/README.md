# 03 — Chemical annotation and Figure 4
This package reproduces the final 55-to-33 selection and figure from the historical scan-ID export and functional group assignments. It does not run SIRIUS or reconstruct the earlier library-search export. The input CSVs are the three exact files used in the October 19, 2026 figure provenance; their MD5 hashes are embedded in the analysis script and checked against those files.

## Run
Use Python 3 with pandas, numpy, matplotlib and Pillow.
```
python 01_analyze_prioritized_candidates.py
python 02_plot_prioritized_candidates_figure4.py
```
Outputs are written to results/; optional CLI arguments select alternative input and result paths.

## Scientific logic
- ALL_SCAN_IDS.csv contains 227 scan-level records associated with 55 candidate names. The table is a historical upstream export of selected library-supported candidates, not the complete raw SIRIUS database match data.
- Normalize names by case folding, whitespace collapse and trimming. Identify control rows using the original DI-water filename regex (DI_Water_DCM and DI_Water_cl in this dataset).
- If a candidate name occurs in any DI-water file, exclude every record for that name, even records from polymer samples (22 names; 123 records excluded). No new score or blank-intensity thresholds are applied.
- Use retained scan records to rebuild presence by polymer and the global maximum observed MQScore for each identity. Original manually curated functional groups and plot order are preserved from the two reference tables.
- The analysis reproduces the archived excluded rows, retained rows and final 33-candidate table exactly (dataframe equality). The per-polymer totals are 10,14,20,7,19,12,22 in PA6,PCL,PE,PET,PP,PS,PVC order.
- The current plotting script reconstructs the displayed final layout (stacked bars and six occurrence blocks, separate MQScore column). The exact later plotting source for that layout was not recovered; the recovered original October 19 script uses a different layout. Numerical values are identical to the archived analysis.

## Inputs for full upstream reproducibility
To reproduce selection before the 55-candidate stage, also preserve the original seven polymer library-search CSVs and the upstream curation / scan-ID assignment workflow, including manual decisions. The original earlier cleaning script applied MQScore >= 0.70, absolute precursor mass error <= 5 ppm, internal-standard and contaminant exclusions, and identity consolidation; do not imply that all of those steps were rerun by these scripts. The exact historical transition from original exports to ALL_SCAN_IDS.csv is not verified here.

## Results
The scores refer to the highest retained library spectral match per candidate, not identification probabilities. Colored cells are detected candidate identities, not definitive structures or treatment-specific abundances.
