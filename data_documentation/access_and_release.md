# Access and Release Boundary

## Included

- Dataset and annotation schemas
- Aggregate split and label counts
- Synthetic threads that exercise the public loaders and evaluators
- Model, evidence, market matching, and evaluation code
- Frozen configurations and aggregate results
- An anonymized account-report example

## Not redistributed

| Material | Reason | Released substitute |
|---|---|---|
| Complete Weibo posts and comments | Platform content, privacy, and searchability | Schema, synthetic examples, and aggregate counts |
| Account names and source mappings | Re-identification and review anonymity | Anonymous account counts and source slices |
| Review workbooks | Annotator privacy and embedded source text | Blank template, agreement statistics, workflow |
| CSMAR records | Licensed market data | Feature schema, matching code, aggregate results |
| Direct post URLs | Account re-identification | Anonymous source identifiers and report facsimile |
| Model checkpoints | Large binary artifacts and possible metadata leakage | Architecture code and configurations |
| Raw LLM responses | Embedded restricted thread text | Task prompt, output schema, and aggregate results |

Researchers with lawful access to equivalent data can reproduce the pipeline by converting their material to `dataset_schema.json`. No claim is made that restricted content may be republished.
