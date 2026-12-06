# Evaluation Results (v3 — Full 149 Hand-Labeled Dataset)

All numbers are produced directly by `python eval/evaluate.py` evaluated across all 149 hand-labeled review sentences in `data/eval_set.csv`.

---

## 1. Overall Model Comparison Table

| Model | Evaluated Subset | Accuracy | Macro-F1 | Notes |
|-------|------------------|:---:|:---:|-------|
| **VADER** (Classical Lexicon) | All 149 sentences (3-class) | 58.4% | 56.6% | Rule-based baseline; compound ≥ 0.05 pos, ≤ -0.05 neg, else neu |
| **RoBERTa** (3-Class Proposed) | All 149 sentences (3-class) | **75.2%** | **74.4%** | Fine-tuned 3-class model; handles context, contrast, and neutral |
| **DistilBERT SST-2** (Binary) | Pos & Neg only (109 sentences)* | 89.0% | 88.9% | Binary SST-2 benchmark on polar sentences |

> \* **Important note on DistilBERT SST-2:** DistilBERT is trained strictly on binary sentiment (SST-2) and has no neutral class. On the 40 neutral sentences in the evaluation set, it achieves **0/40 (0.0%) accuracy by design**, because it is forced to assign either POSITIVE or NEGATIVE to every sentence.

---

## 2. RoBERTa 3-Class Detailed Evaluation

### Classification Report
```
              precision    recall  f1-score   support

    NEGATIVE      0.820     0.745     0.781        55
     NEUTRAL      0.531     0.650     0.584        40
    POSITIVE      0.900     0.833     0.865        54

    accuracy                          0.752       149
   macro avg      0.750     0.743     0.744       149
weighted avg      0.771     0.752     0.759       149

```

### Confusion Matrix
```
                 Pred NEGATIVE  Pred NEUTRAL  Pred POSITIVE
Actual NEGATIVE             41            14              0
Actual NEUTRAL               9            26              5
Actual POSITIVE              0             9             45
```

**Key Takeaway from Confusion Matrix:**
- **Zero Polar Crossover:** Not a single actual POSITIVE sentence was classified as NEGATIVE (0/54), and not a single actual NEGATIVE sentence was classified as POSITIVE (0/55).
- All classification errors are strictly between polar and NEUTRAL (e.g., subtle disclaimers or factual specifications).

---

## 3. Failure Examples: VADER Fails, RoBERTa Succeeds

These examples illustrate why deep contextual transformer representations outperform classical bag-of-words / lexicon approaches on reviews containing contrastive conjunctions and negations:

| # | Sentence | Ground Truth | VADER Prediction | RoBERTa Prediction | Linguistic Cause |
|---|----------|:------------:|:----------------:|:------------------:|------------------|
| 1 | "Compared to the rest of the cases out there, the name sounds great but the rubber is really flimsy, the plastic is a dust magnet and the fit is poor." | `NEGATIVE` | `POSITIVE` ❌ | `NEGATIVE` ✅ | VADER is misled by the positive word 'great' ('name sounds great') and misses contrastive 'but' plus negative clauses ('flimsy', 'dust magnet', 'fit is poor'). |
| 2 | "I've used tempered glass products many time but last time I ordered supershieldz 1st one was not good but 2nd fine, this time both didn't work very disappointed" | `NEGATIVE` | `POSITIVE` ❌ | `NEGATIVE` ✅ | VADER catches 'fine' and 'good' and fails on negation ('was not good', 'didn't work') and overall negative sentiment ('very disappointed'). |
| 3 | "For some company like Huawei aspiring to be international and a premium brand, whatever the revenue coming with these two ad. app (which btw a common practice among Chinese mobile vendors) are just *NOT* worth it." | `NEGATIVE` | `POSITIVE` ❌ | `NEGATIVE` ✅ | VADER is swayed by high-sentiment vocabulary ('aspiring', 'premium', 'worth') while missing capitalized negation ('just *NOT* worth it'). |

---

## 4. Failure Examples: RoBERTa Fails (For Limitations Slide)

These examples illustrate edge cases where transformer attention is misled by lexical polarity in factual or context-setting sentences:

| # | Sentence | Ground Truth | RoBERTa Prediction | Why RoBERTa Fails |
|---|----------|:------------:|:------------------:|-------------------|
| 1 | "The problem with my phone had nothing to do with the screen protector." | `NEUTRAL` | `NEGATIVE` ❌ | Negative keywords ('problem', 'nothing') trigger false negative prediction despite being a factual context disclaimer. |
| 2 | "I receive/accept NO free products or discounts that are not available to all shoppers- ever." | `NEUTRAL` | `NEGATIVE` ❌ | Reviewer transparency statement containing emphatic negation ('NO', 'ever') and commercial words ('discounts') is falsely classified as negative. |
| 3 | "Next, the corners are "reinforced"... they are a little taller than the rest of the case... protecting your corners." | `POSITIVE` | `NEUTRAL` ❌ | Factual, technical description of a protective feature ('a little taller') masks the reviewer's positive praise. |

---

## 5. End-to-End Pipeline Summary (500 Real Amazon Reviews)

- **Total Reviews:** 500
- **Total Sentences:** 2,247
- **Sentiment Breakdown:** Positive: 39.6% | Negative: 15.0% | Neutral: 45.4%
- **CPU Runtime:** 116.3s
