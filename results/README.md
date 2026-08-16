# Aggregate Results

These files contain aggregate metrics only. They do not contain thread text, account IDs, or individual predictions.

- `model_comparison.csv`: validation and fixed-test CORE metrics for TF-IDF, neural baselines, and ARCE.
- `per_label_results.csv`: T0, B, and S label metrics.
- `three_seed_validation.csv`: final ARCE stability runs with seeds 42, 43, and 44.
- `ablation_results.csv`: one-change-at-a-time mechanism diagnostics.
- `model_diagnostics.csv`: role-swap, hard-negative, owner-reply, element, and NULL diagnostics.
- `source_slice_results.csv`: evaluation by ordinary and public-risk-lead source groups.
- `source_robustness_results.csv`: ERM, source-balanced training, Group DRO, and JTT diagnostics.

The source group is never supplied to the model. It is used only for sampling, robust-training comparisons, and evaluation slices.
