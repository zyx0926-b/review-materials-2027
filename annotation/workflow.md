# Annotation Workflow

1. **Rule development:** a 300-case human set was used to identify ambiguous boundaries and revise the prompt and codebook.
2. **One-time calibration:** a disjoint 300-case set checked the fixed rules without another tuning cycle.
3. **Process test:** the fixed weak-label process was run on 20,000 source-balanced threads. Valid structured output was obtained for 19,910 cases (99.55%).
4. **Weak-label audit:** a stratified manual audit reviewed 1,000 threads. Only 2 of 640 candidate negatives were relabeled as CoRe positive. Sampling-probability weighting estimated a 0.23% missed-positive rate among automatically accepted negatives.
5. **Positive review:** the sampling-weighted human support rate among candidate positives was 49.33%. Candidate positives from the full pool were independently reviewed by two annotators. Disagreements were adjudicated blind to annotator identity.
6. **Initial annotation layer:** 192,603 threads use model-negative decisions accepted by the automatic rule, 6,349 candidate positives use human decisions, and 1,048 unscored cases provide no supervised target.

7. **Test labels:** all 20,252 test threads have human decisions for CORE, T0, B1--B4, S1, S2, and S4. Two annotators independently review the 19,537 threads without prior human decisions; an adjudicator resolves disagreements. The remaining 715 use their prior human reviews. CORE evaluation includes 270 positives and 18,575 negatives; 1,407 undecidable cases remain masked.

Development and calibration sets are disjoint. Training fits parameters; validation selects checkpoints and thresholds. Test labels assess the fixed models. Evidence localization uses its separate span references.
