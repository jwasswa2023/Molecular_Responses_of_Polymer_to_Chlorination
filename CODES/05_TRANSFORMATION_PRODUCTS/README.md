# Precursor–product analysis and chlorinated transformation-product figures

This package preserves the final analytical workflow for the four database-supported additive pairs and the PA6 main figure (A–J), together with the PA6 supplementary panels. It does not duplicate the polymer MGF files already in the repository.

## Run

From this directory, using Python 3.12 (tested):

```bash
python -m pip install -r requirements.txt
python CODES/00_screen_database_candidate_precursors.py
python CODES/01_additive_precursor_product_analysis_and_figure.py
python CODES/02_screen_PA6_formula_precursors.py
python CODES/03_PA6_precursor_product_analysis_and_figure.py
```

The first and third scripts regenerate the candidate screens. The second and fourth regenerate the final spectral analysis and figures directly from the included evidence checkpoints. They can also be run independently. All outputs are written under DATA, not over the archived reference figures. Set FIG_DPI=150 for a quick plotting test (default 600). PLASTIC_STUDY_DIR may point to an alternate copy of DATA.

| Script | Purpose |
|---|---|
| 00 | Expanded precursor/product candidate screening from the database-supported 55-candidate workflow (39 ranked relationships). |
| 01 | Four validated additive pairs, normalized MS1 and mirror spectra, modified cosine and shared/shifted fragment evidence (final V6). |
| 02 | PA6 formula-based precursor/product candidate screening (75 prioritized features, 246 relationships, 64 products with links). |
| 03 | PA6 spectral evidence, selection/ranking, MS1 and MS2 plots for ten main and fourteen supplementary panels (final V13). |

## Data and reproducibility boundary

DATA contains the original candidate tables, spectral match inventory, ChloroFinder and formula assignments, archived representative MS1/MS2 peaks, scan identifiers, PA6 link and validation tables, and compact selected-spectra caches. The caches store the actual selected peak arrays recovered from original mzML; they are not synthetic or digitized from figures. The scripts reproduce the final spectral calculations and figures from these checkpoints. The original upstream selection of the 55 database candidates, Code 3A extraction for PP/PVC/PCL, and PA6 intermediate MS2/RT control validation are retained as data checkpoints rather than rerun from raw instrument files. This is not an end-to-end reconstruction from vendor raw files. The final additive pairs were manually selected for structural interpretation, not automatically inferred by the screening script.

For independent replay of the PE and PA6 final spectrum recovery, set RAW_MZML_DIR to a folder containing the original mzML files listed in RAW_MZML_SHA256.txt (including the original misspelling "Cholor"). This bypasses the selected-spectra caches. PP, PVC and PCL still use the archived Code 3A representative peak tables. MGF alone does not contain the MS1 isotope evidence needed for these plots.

## Output locations

- DATA/55_COMPOUNDS_MS2_COMPARISON/CODE2B_EXPANDED/
- DATA/55_COMPOUNDS_MS2_COMPARISON/FIGURE_FOUR_ADDITIVE_PAIRS_V6_VALIDATED_SHIFTS/
- DATA/PA6_PRECURSOR_PRODUCT_LINKS_REBUILT/
- DATA/PA6_PRECURSOR_PRODUCT_LINKS/PA6_MS1_MS2_PUBLICATION_FIGURES_V13_VERIFIED_SHIFTS/

REFERENCE contains original final PDFs and numerical tables for comparison. Paths in original reference tables document the original Colab run and are not runtime inputs.

## Provenance and verification

Adapted from the original research notebooks TIER 1A/ 1B.ipynb (expanded screening, final additive V6, final PA6 V13) and Plastics_New.ipynb (PA6 formula-link screen). Changes are limited to portable paths, console display, reusable selected-spectrum checkpoints, optimized mzML reading with fallback, and plot resolution configuration. Original scientific selection and matching rules are retained. The PA6 link screen recovers all 246 original links; all 39 additive candidate ranking records match the archived table. The four additive scores, isotope ratios and eight validated shifts match the archived output. All 24 PA6 modified cosine scores agree within floating-point precision and all 61 validated shifts match the archived output; the main panel order is preserved.

These are putative chlorinated products supported by isotope, mass-shift and fragmentation evidence; results do not independently establish exact product structures or reaction pathways.
