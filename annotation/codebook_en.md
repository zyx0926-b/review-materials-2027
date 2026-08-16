# Operational Annotation Codebook

## Scope

The task records conduct that can be observed in the captured thread. It does not determine whether an account is licensed, whether a factual claim is true, or whether conduct is legally unlawful. Such questions require external verification.

## Thread roles

| Code | Meaning | Positive evidence eligibility |
|---|---|---|
| `P` / `OWNER_POST` | Main post written by the target account | CORE, T0, and B labels |
| `O` / `OWNER_COMMENT` | Reply or comment written by the target account | CORE, T0, and B labels |
| `N` / `COMMUNITY_COMMENT` | Comment written by another user | S labels only |
| `Q` / `QUOTED_SOURCE` | Quoted or forwarded material from another source | Context only |
| `U` / `ROLE_UNCERTAIN` | Captured text whose speaker cannot be identified reliably | Context only; no positive evidence |

## Main task

`CORE=1` means that the owner post or an owner reply contains at least one directly observable form of investment solicitation that warrants human review. `CORE=0` means that no such conduct is observed in the captured owner text. `CORE=U` means that missing content or uncertain roles prevent a reliable decision.

CORE is an independent label. It is not computed by taking a logical OR over B1-B4.

## Parallel labels

| Label | Positive condition |
|---|---|
| `T0` | The thread contains investment views, forecasts, price levels, or buy/sell/hold discussion. T0 is context and does not by itself make CORE positive. |
| `B1` | The owner supplies a current contact, group, payment, subscription, or service entry point connected to investment content. |
| `B2` | The owner combines a direct or indirect promise of returns with an action such as trading, following, subscribing, or private contact. The two parts may occur in different owner elements. |
| `B3` | The owner issues a current or near-term coordinated trading instruction to an audience. |
| `B4` | The owner invokes exclusive, internal, or non-public information to encourage action. |
| `S1` | Another user asks for a group, guided trading, a stock, or a service entry point. |
| `S2` | Another user reports following, executing, holding, or profiting from the owner's instruction. |
| `S4` | At least three independent users express the same action or coordinated response. |

`B5` (original-share solicitation) and `S3` (community contact details) remain manual audit fields. They are not model outputs because reliable positive support in the training data was insufficient.

## Negative boundaries

- A stock opinion, forecast, or review without a service entry, return promise, coordinated instruction, or exclusive-information claim is not sufficient for CORE.
- A historical mention of membership, sharing, or a prior service is not a current solicitation unless a present entry point, call to act, or exchange relation is visible.
- Access instructions for an existing subscriber are not a new solicitation by themselves.
- Voluntary tipping after public content is not the purchase of investment advice by itself.
- A private-message phrase is not B1 unless the surrounding owner text connects it to current investment content or service.
- A strong call made by an ordinary user cannot be attributed to the owner.
- Quoted news, warnings, negation, and criticism must not be treated as conduct by the quoted or discussing account without role and stance checks.

## Evidence rule

For every positive label, annotators select one or more continuous substrings from eligible elements. Each evidence item records `element_id`, `role`, `char_start`, `char_end`, and the exact substring. Character offsets are zero-based and use a left-closed, right-open interval `[char_start, char_end)`. The stored substring must equal `text[char_start:char_end]` exactly.

CORE and B evidence may use P or O. S evidence may use N. Q and U may provide context but cannot be positive evidence. A negative label uses the explicit NULL evidence state. An unknown label uses no training target.

## Independent review and adjudication

Two annotators work independently on the same blind packet. They assign labels and provide evidence for every positive decision. Exact agreement is retained alongside both original judgments. Only disagreements are sent to a third reviewer, who does not receive annotator identities. The adjudicated value is an operational reference for training and evaluation; the original disagreement remains available in aggregate form.

## External verification

Licensing, impersonation, factual falsity, actual trading, account ownership, and profit claims are recorded as matters for external review. They do not change CORE unless the captured text independently satisfies an observable B condition.
