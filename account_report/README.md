# Review at the Account Level

The report pipeline converts dated thread results into a reading aid for human review. It does not change thread labels and does not issue an enforcement decision.

The input is a read-only evidence ledger. Each record retains an anonymous thread ID, date, speaker, element ID, model scores, exact source span or NULL, comment-capture status, and an optional unique stock match. Language-model stages may cite ledger reference IDs. They cannot rewrite source text, dates, roles, or model values.

The stages are:

1. **Segment observers** read small dated packets and return local observations with reference IDs.
2. **Cross-post consolidation** merges repeated observations. A longitudinal claim needs support from at least two different source posts.
3. **Speaker and counterevidence audit** checks speaker identity, quotation, negation, contrary posts, missing context, and missing comments. It accepts, narrows, rejects, or defers each claim.
4. **Constrained report writing** orders accepted or narrowed claims. It may not add outside facts.
5. **Local page building** restores exact text, dates, and source links from the ledger. A failed stage is displayed as incomplete analysis, not as absence of risk.

`report_demo_en.pdf` is the complete anonymized review report. It includes entry and reading guidance, account coverage, the observation window, all three source-linked findings, matched stocks, unresolved checks, and the method boundary. Interface text remains in English. Chinese source fields contain synthetic demonstration text rather than searchable text from a real account. The report contains no live source link, service setting, machine path, account mapping table, real stock identity, or reviewer identity.
