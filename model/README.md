# Model Release

`src/arce_release/model.py` is the released ARCE implementation used by the paper. `data.py` reconstructs role-aware MacBERT inputs and element membership. `training.py` defines the masked classification, set-valued element, and role-swap margin losses. `span.py` contains the second-stage continuous-span head. `market.py` contains the independent market-review head.

The public trainer reads JSONL records that follow `data_documentation/dataset_schema.json`. The anonymous artifact cannot include the restricted source text or the training-only DAPT weights. Point `--encoder` to an authorized local encoder. The final paper configuration is `configs/arce.json`.

The trainer implements the released supervised objective and checkpoint rule. When `--role-pairs` is supplied, a role-swapped pair batch is inserted every four update steps. The exact pair construction and margin are documented in the supplement and `configs/arce.json`; pair texts are not released because they derive from restricted posts.

Example:

```bash
python model/scripts/train_arce.py \
  --train PATH/TO/train.jsonl.gz \
  --validation PATH/TO/validation.jsonl.gz \
  --role-pairs PATH/TO/train_role_pairs.jsonl.gz \
  --encoder PATH/TO/dapt_encoder \
  --output outputs/arce
```
