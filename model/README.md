# Model Release

`src/arce_release/model.py` is the released ARCE implementation used by the paper. `data.py` reconstructs role-aware MacBERT inputs and element membership. `training.py` defines the masked classification, set-valued element, and role-swap margin losses. `span.py` contains the second-stage continuous-span head. `market.py` contains the independent market-review head.

The trainer reads JSONL records following `data_documentation/dataset_schema.json`. Supply authorized thread data and the training-only DAPT encoder via `--encoder`. Neither is included. The paper configuration is `configs/arce.json`.

Full ARCE requires training role pairs. Each JSONL row contains a `pair_id` and two thread records: `original` and `counterfactual`. Every fourth optimizer update includes two such pairs. The symmetric baseline uses classification loss only. Both models select the checkpoint with the highest validation CORE AUPRC starting at update 10,000. The saved CORE threshold maximizes validation F1; ties use the largest threshold.

Example:

```bash
python model/scripts/train_arce.py \
  --train PATH/TO/train.jsonl.gz \
  --validation PATH/TO/validation.jsonl.gz \
  --role-pairs PATH/TO/train_role_pairs.jsonl.gz \
  --encoder PATH/TO/dapt_encoder \
  --output outputs/arce
```

For the five-seed test, run each model with `--seed` 42 through 46. For the symmetric baseline, add `--model SYMMETRIC_DUAL_STREAM_512` and omit `--role-pairs`. Use a separate output directory for each model and seed. The published per-seed test results are in `results/five_seed_test.csv`.
