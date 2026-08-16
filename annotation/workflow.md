# Annotation Workflow

1. **Rule development:** a 300-case human set was used to identify ambiguous boundaries and revise the prompt and codebook.
2. **One-time calibration:** a disjoint 300-case set checked the fixed rules without another tuning cycle.
3. **Process test:** the fixed weak-label process was run on 20,000 source-balanced threads. Valid structured output was obtained for 19,910 cases (99.55%).
4. **Weak-label audit:** two independent annotators reviewed a stratified 300-case audit sample. The missed-positive estimate among automatically accepted CORE negatives was 1.57%, with a conservative upper bound of 4.57%.
5. **Positive review:** candidate positives from the full pool were independently reviewed by two annotators. Disagreements were adjudicated blind to annotator identity.
6. **Final reference layer:** 192,603 threads use audited model-negative decisions, 6,349 candidate positives use human-confirmed decisions, and 1,048 unscored cases provide no supervised target.

The development, calibration, weak-label audit, model-development, and final test materials are disjoint. Earlier project data and answers were not reused as reference labels.
