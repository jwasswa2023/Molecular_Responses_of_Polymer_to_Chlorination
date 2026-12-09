# Figure 5 — Chlorination-associated molecular signatures

This package recovers the actual Figure 5 V8 workflow from the original study notebooks and archived Google Drive tables. The four numbered scripts retain the original analytical and plotting logic; only path handling and Colab mounting were adapted for portability. No new analytical thresholds or classifications were introduced.

## Reproduce the analysis and complete four-panel figure

From this folder, in a Python environment:

```bash
python -m pip install -r requirements.txt
python CODES/01_rebuild_homologous_series.py
python CODES/02_integrate_CF_SIRIUS_HS.py
python CODES/03_match_tier1_cross_workflow.py
python CODES/04_plot_figure5_v8.py
```

The default study root is the included DATA directory. Optionally set PLASTIC_STUDY_DIR to a different study copy containing RESULTS. Scripts write derived tables to RESULTS; use a working copy if preserving the deposited tables unchanged. The figure script can also be run alone using the supplied intermediate datasets. PNG, PDF, SVG, TIFF and panel-count data are written under DATA/RESULTS/MANUSCRIPT_FINAL_FIGURES/FIGURE5_V8_POLISHED. The default raster resolution is 600 dpi (override via FIG5_DPI).

## Inputs and scope

- CHLOROFINDER_ANNOTATION_ENRICHED: original enriched prioritized feature tables for all ten polymers.
- CHLOROFINDER_SIRIUS_CL_HS_STRICT_VALIDATION: original strict matching audit, source inventory and settings.
- STEP10B_REFINED_EVIDENCE_TIERS: original 29 Tier 1A and 99 Tier 1B features and tier rules.
- MANUSCRIPT_FINAL_FIGURES/FIGURE_4_PARALLEL_PIPELINES/SI_DATA: original response workflow counts used in panel A.
- HS_REBUILT_RELAXED_FIGURE_READY_V2, FIGURE5_CF_SIRIUS_HS_V2_INTEGRATED and COMPARE_TIER1_VS_CL_HS_CORRECTED: intermediate results required for direct plotting, with original plotting input tables restored byte for byte.
- REFERENCE_OUTPUTS: original archived comparisons, V8 PDF, panel counts and original MD5 provenance.

ORIGINAL_UPSTREAM_CODES preserves the earlier response prioritization, tier refinement, ChloroFinder application, annotation enrichment and strict SIRIUS validation scripts. These original Colab scripts are provided for provenance, not as tested standalone scripts: they depend on additional upstream study inputs (including raw mzML, MGF, annotation exports, and earlier response/transformation outputs) not bundled here. The verified reproduction begins at the supplied processed evidence tables, not at raw instrument files or fresh SIRIUS/ChloroFinder predictions.

## Reproduction checks

All four numbered scripts completed successfully in a local environment. Ten archived CSV tables were compared with regenerated tables using pandas frame equality (allowing dtype differences and floating-point tolerance 1e-8); all matched. All seven original plotting input files matched the archived MD5 values. The original V8 PDF is included; output layout/font rendering can vary with environment.

Verified counts: 6,567 induced; 478 response-supported; 128 Tier 1A/1B; 5,036 CF-prioritized; 447 SIRIUS chlorine-formula features; 579 supported homologous-series features including 340 formula-supported; 111 SIRIUS-Cl plus supported HS; 30 one-to-one cross-workflow matches. HS was evaluated for seven polymers, not the three TPU formulations. Cross-workflow matches and formula annotations are putative evidence, not confirmed compound identities.
