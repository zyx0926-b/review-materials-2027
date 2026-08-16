# Large Language Model Evaluation

Five API models receive the same blinded thread, task definitions, and JSON output contract. Tools and browsing are disabled. The maximum response length is 1,800 tokens. Invalid JSON, a quotation that is not a continuous source substring, and evidence from an ineligible speaker are counted as system failures and remain in the denominator.

The task prompt is `prompt.txt`, the structured contract is `output_schema.json`, and the evaluated model identifiers are in `model_registry.json`. Raw responses are not redistributed because they contain restricted thread text. Aggregate results are provided for the main task, individual labels, evidence, and role swaps.

`validate_output.py` checks the output contract and evidence roles. Service-specific configuration is not included.
