# Aggregate Results

These files contain aggregate metrics only. They do not contain thread text, account IDs, or individual predictions.

- `model_comparison.csv`: validation and human-reviewed test CORE metrics for TF-IDF, neural baselines, and ARCE.
- `table3.csv`: the full main-paper comparison, including DeepSeek, on the same human-reviewed test.
- `five_seed_test.csv`: ten runs of ARCE and the symmetric dual stream using seeds 42--46.
- `five_seed_summary.csv`: arithmetic means and sample standard deviations across the five seeds.
- `per_label_results.csv`: T0, B, and S metrics; TEST rows use human-reviewed labels.
- `three_seed_validation.csv`: validation diagnostics for ARCE at 12,500 updates; this fixed-duration setting is separate from the five-seed test comparison.
- `ablation_results.csv`: one-change-at-a-time mechanism diagnostics.
- `model_diagnostics.csv`: role-swap, hard-negative, owner-reply, element, and NULL diagnostics.
- `source_slice_results.csv`: evaluation by ordinary and public-risk-lead source groups; TEST rows use human-reviewed labels.
- `source_robustness_results.csv`: ERM, source-balanced training, Group DRO, and JTT diagnostics.

The test contains 20,252 threads. CORE metrics use 18,845 decided labels, including 270 positives. The five-seed runs share training and validation data, a 20,000-update maximum, validation every 500 updates, and early stopping after six checks without improvement after update 10,000. Checkpoints maximize validation CORE AUPRC; thresholds maximize validation CORE F1, with ties resolved toward the largest threshold.

The source group is never supplied to the model. It is used only for sampling, robust-training comparisons, and evaluation slices.
