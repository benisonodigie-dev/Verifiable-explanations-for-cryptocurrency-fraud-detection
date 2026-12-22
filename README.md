# Supplementary material

## Verifiable explanations for cryptocurrency fraud detection: anchoring per-transaction attributions in a tamper-evident Merkle log

This package accompanies the revised manuscript and its response to reviewers. It contains the analysis
scripts and the derived result files from which the numbers in Section VI of the manuscript can be
recomputed or checked.

### Layout

- `repro_scripts/`  Python scripts: data loading, model training, attribution, stability and fidelity,
  agreement, ledger and latency measurement, and figure generation.
- `result_files/`   JSON summaries of the derived results.
- `figures/`        The seven figures of the revised manuscript.

### Environment

Python 3.12; numpy, scipy, pandas, scikit-learn 1.8, lightgbm 4.7, torch 2.16 (CPU), cryptography 46.
Scripts set a `B=` base path at the top; adjust it to the directory holding the data and cache files.

### Data

The Elliptic Bitcoin transaction graph (Weber et al., 2019) was used unmodified. Download the three CSV
files (features, labels, edges) from the original distribution point and run `load_data.py` to build
`cache/data.npz`.

### Result files (result_files/)

- `final_metrics.json`         detection metrics, bootstrap intervals, per-period AP for all five models
- `attr_results_part1.json`    seed stability, signed and absolute-value deletion results
- `agreement_results.json`     cross-model and same-method agreement statistics
- `ledger_results.json`        record/tree/proof/signature/head measurements
- `latency_results.json`       per-alert latency decomposition
- `lgbm_seeds_summary.json`    LightGBM seed study (8 seeds)
- `sage_global_imp.json`       GraphSAGE global attributions
- `meta.json`                  data-set counts
- `refs_orig.json`             reference list text used by the manuscript builder

The scripts retain the absolute base path used during the study; the placeholder is the `B=...` line at
the top of each file.
