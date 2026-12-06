# 0023. Unseen-word matching is not learnable from the Swedish dev set alone

Status: accepted (negative result; informs what data is needed)

## Context
ADR 0022 added leave-one-lemma-out (LOLO) evaluation for word-agnostic systems. Three were tried on
the Swedish dev set (10 words, one definition per word, 1,983 usages).

## Results (LOLO, official F1)
| System | Official F1 | What it learns |
|---|---|---|
| global prior | 0.361 | nothing |
| frozen pair features + shared logistic regression | 0.40-0.45 | weak word-level cues |
| fine-tuned XLM-R cross-encoder, seed 42 (T4, 4 epochs, threshold 0.5) | 0.330 | word priors |

Diagnostics for the cross-encoder: its scores are nearly constant within a word (e.g. `kvinna` mean
0.954, std 0.01; `fru` 0.114) and its within-word AUC is 0.37-0.58 (chance), pooled AUC 0.40.
Zero-shot cosine between a frozen usage embedding and the frozen definition embedding has mean
within-word AUC 0.43 (target tokens) and 0.54 (whole window). Neither training nor frozen similarity
recovers whether a usage matches its definition.

## Interpretation
With a single definition per word, "which word is this" predicts the label (word priors range from
5.7% to 94.6% positive), and nine training definitions are too few for a model to learn what
"matches this definition" means. The model takes the shortcut. This is a limitation of the training
data, not evidence that definition-conditioned matching cannot work.

## Decision
Report this honestly: on unseen words nothing tested beats the prior by a meaningful margin, and the
per-word SVM's 0.746 applies only to its ten words. Data with several definitions per lemma is what
a word-agnostic matcher needs. The English dataset (≈11.7k lemma-sense pairs, 2,344 lemmas) would
supply exactly that contrast (same sentence, different sense definitions) and should be the next step
once it and its definitions are available.

## Consequences
No word-agnostic system is adopted. Single seed only (cost-limited, free-tier T4); the conclusion
rests on the near-chance within-word AUCs rather than on seed averages. Numbers:
`reference/results/lolo_*.csv`.
