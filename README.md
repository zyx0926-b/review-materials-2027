# ARCE Review Materials

This repository accompanies an anonymous submission on investment solicitation risk screening in Chinese financial social media threads. It contains the material needed to understand the experiments and inspect the implementation. The paper remains self-contained.

## Contents

| Directory | What it provides |
|---|---|
| `supplement/` | Supplementary paper |
| `annotation/` | Label definitions, annotation workflow, task prompt, and aggregate quality results |
| `data_documentation/` | Dataset schema, split counts, label counts, and synthetic examples |
| `model/` | ARCE source code, training entry point, and experiment configurations |
| `results/` | Main comparison, per-label, ablation, robustness, and multi-seed results |
| `llm_eval/` | Common task prompt, output schema, model identifiers, evaluator, and aggregate results |
| `evidence/` | Evidence protocol, evaluator, baselines, and faithfulness results |
| `market_review/` | Stock matching rules, feature definitions, matching code, and aggregate results |
| `account_report/` | Report workflow, prompts, validation code, and an anonymized English example |

## Quick start

Python 3.10 or later is recommended.

```bash
python -m pip install -r requirements.txt
python scripts/evaluate_predictions.py tests/fixtures_binary.csv
```

The example command evaluates a small synthetic prediction file. Full training uses the entry point shown in `model/README.md`, but requires authorized thread data and an authorized local copy of the training-only encoder.

## Data boundary

The repository does not contain full Weibo text, account mappings, direct post links, annotation workbooks, raw language-model responses, model checkpoints, or licensed CSMAR records. These materials contain protected platform content, identifiers, or licensed data. The released schemas, synthetic examples, aggregate tables, prompts, code, and configurations allow reviewers to inspect each experimental component without exposing those records.

All outputs are screening aids. A positive CORE score raises reading priority. It is not a legal finding.
