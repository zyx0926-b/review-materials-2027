# Dataset Card

## Purpose

The dataset supports screening of directly observable investment solicitation in Chinese Weibo threads. It preserves the owner post, owner replies, comments from other users, quoted content, uncertain-role content, task labels, and continuous evidence offsets.

## Sources and sampling

One source group begins with monthly public account records from the Securities Association of China. The records normally provide one representative post for an account, so they are used only as leads for collecting the account's public history. The second group contains ordinary financial media and lawful financial bloggers. Both groups use the same collection, thread assembly, and annotation process. Each source contributes 100,000 threads, for 200,000 threads from 97 accounts. Source identity is not a model input.

## Labels

CORE is the independent binary screening target. T0 describes investment discussion. B1-B4 describe observable owner conduct. S1, S2, and S4 describe community response. Values are `0`, `1`, or `U`. Classification labels cover all test threads. Evidence annotations identify exact spans from eligible speakers. See `annotation/codebook_en.md`.

## Quality control

Candidate labels from a large language model were not treated as human truth. Rules were developed on 300 human cases, checked once on a disjoint 300-case calibration set, and tested on 20,000 source-balanced cases. Audited negative decisions were sufficiently precise for supervised negatives. Candidate positives were independently reviewed by two annotators and adjudicated when needed. The initial annotation origins are recorded in `label_origins.csv` and `annotation/workflow.md`.

## Split design

Accounts do not cross training, validation, and test sets. Near-duplicate text is kept on one side of the split. The training set is used to fit parameters. The validation set selects model structure, training checkpoint, decision threshold, and calibration. The test set is used only after choices are fixed. All 20,252 test threads have human decisions for the nine labels: 19,537 receive independent dual review with adjudication, and 715 have prior human reviews. CORE has 270 positive, 18,575 negative, and 1,407 undecidable labels. Undecidable labels are excluded from each task's metrics.

Separate human tests probe hard semantics, speaker role swaps, and speaker parsing. These behavior tests do not estimate natural prevalence.

## Known limitations

- The sample is drawn from one platform and one language.
- Comment capture can be incomplete.
- Rare B2-B4 labels support limited per-label conclusions.
- The source balance is a sampling design, not an estimate of real prevalence.
- CORE indicates reading priority, not unlawful conduct.
- Some facts require external licensing, identity, market, or factual verification.

## Restricted fields

Full text, account mappings, direct post links, and licensed CSMAR records are not redistributed. They may identify people or accounts, contain platform content, or be subject to data licenses. This artifact releases schemas, aggregate statistics, synthetic examples, evaluation code, and matching logic instead.
