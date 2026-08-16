# Annotation Schema

Each review row identifies one thread and preserves the fields below.

| Field | Type | Rule |
|---|---|---|
| `case_id` | string | Anonymous stable identifier |
| `core`, `t0`, `b1`, `b2`, `b3`, `b4`, `s1`, `s2`, `s4` | `0`, `1`, or `U` | Observable decision for each task |
| `evidence_label` | label code | Label supported by the evidence item |
| `evidence_element_id` | string | Identifier of P, O, or N element |
| `evidence_role` | role code | Must satisfy the label's eligibility rule |
| `char_start`, `char_end` | integer | Zero-based half-open source offsets |
| `evidence_text` | string | Must be an exact continuous source substring |
| `external_check` | boolean | Whether a separate factual or legal check is required |
| `notes` | string | Short boundary explanation; no identity information |
| `status` | enum | `COMPLETED` only after all required fields pass checks |

Multiple evidence rows may refer to one positive label. An evaluator accepts any human-approved item in the set. Annotators must not rewrite quotations.
