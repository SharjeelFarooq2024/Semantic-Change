# 0022. Two evaluation scopes: in-vocabulary and unseen words

Status: accepted

## Context
The reference system trains one SVM head per Swedish target word. It is strong on those ten words
(0.746 mean official F1) but cannot score any other word or language: the hidden test set uses
other words and languages. An extra English dataset exists (≈672k generated usages, 2,344 lemmas,
sense ids, no binary labels or definitions in the rows) and may be used for training or testing,
but per-word heads cannot use it either.

## Decision
1. Keep the per-word system as the **in-vocabulary** system and say so wherever its numbers appear.
2. Add **leave-one-lemma-out (LOLO)** as the protocol for **unseen-word** generalisation: each word is
   predicted by a model trained on the other nine. Systems must be word-agnostic (one shared model).
   Thresholds cannot be tuned per word (an unseen word has no labels), so a single global threshold
   is used (fitted on leave-one-word-out scores of the training words) or a fixed 0.5.
3. Word-agnostic systems take the word's definition as input: frozen pair features
   (`[u, d, u*d, |u-d|]`) with a shared logistic regression, and a fine-tuned XLM-R cross-encoder over
   (definition, sentence with the target marked). Multilingual XLM-R is what lets the same model
   apply to other languages.
4. Subtask 1 clustering is already word- and language-agnostic and needs no change.
5. The English data is not on disk; loaders and the pair formulation accept it when provided
   (positives = usage + its sense definition, negatives = the same usage with another sense's
   definition of the same lemma), which would give a large training set for the cross-encoder.

## Results so far (LOLO, Swedish dev, official F1)
Global prior 0.361; frozen pair features with a shared logistic regression 0.40-0.45 depending on
C and calibration (exploratory grid of 3 C values x 2 calibration settings, not a selected
result). Compare in-vocabulary per-word SVM 0.746: unseen words are far harder, and frozen features
barely transfer. Fine-tuned cross-encoder results are recorded separately when available.

## Consequences
The README states both scopes explicitly and never quotes the in-vocabulary score as a measure of
test-set performance on new words.
