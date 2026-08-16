# Evidence Evaluation Protocol

## Units

An element is one owner post, owner reply, other-user comment, quoted source, or uncertain-role item. A span is a continuous character interval inside one element. Human evidence may contain several acceptable elements or spans; a prediction receives the best match against that set.

## Conditional and end-to-end evaluation

- **Conditional element Top-1:** the correct label is supplied, and only the highest-ranked eligible element is checked.
- **Conditional span:** the correct element is supplied, and the continuous span is checked.
- **End-to-end success:** the predicted label is correct, the speaker is eligible, the element belongs to the accepted set, and the span matches. Failure at any step is counted as failure.
- **Negative rejection:** the task is negative and the system returns NULL rather than unsupported text.

The paper reports conditional measures only with the condition stated. It does not call conditional Top-1 a complete explanation score.

## Baselines

`ALWAYS_MAIN_POST`, `FIRST_OWNER_ELEMENT`, `RANDOM_ELIGIBLE_ELEMENT`, and `TOP_ATTENTION_ELEMENT` are evaluated under the same eligibility and gold sets. A high score for always choosing the main post can reflect the location distribution of human evidence; it is not an end-to-end classifier.

## Span and faithfulness checks

Character precision, recall, and F1 compare sets of character positions. The selected ARCE element is also deleted from the input or kept alone. A probability decrease or threshold flip after deletion is evidence that the model used the selected content, but it does not prove that the span is the only causal explanation.
