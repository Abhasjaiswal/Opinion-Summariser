# Project Handoff — Opinion Summarizer

**Date:** November 2026  
**Status:** Code complete. Evaluation has been run on the 149 labeled sentences.

---

## What This Project Does

Automatic Opinion Summarization from Amazon product reviews. Given a CSV of review text, the pipeline produces:
- A **positive summary** and **negative summary** (abstractive, via BART)
- A **per-aspect sentiment table** with mention counts, polarity, and net sentiment score
- An interactive **Streamlit dashboard** for live exploration

---

## Current State

| Component | Status |
|-----------|--------|
| `src/` pipeline | ✅ Working — tested on 500 real reviews |
| Streamlit app (`app.py`) | ✅ Running on `localhost:8501` |
| Evaluation (`eval/evaluate.py`) | ✅ Ready — `eval_set.csv` has 149 hand-labeled sentences |
| `data/eval_set.csv` | ✅ 149 sentences labeled — ready to run `eval/evaluate.py` |
| `PPT_CONTENT.md` | ✅ 13 slides with real numbers |
| `DEMO_SCRIPT.md` | ✅ 5-minute walkthrough |

---

## Evaluation Results (Real — Run Nov 23 2026)

**Eval set:** All 149 hand-labeled sentences — 55 NEGATIVE / 54 POSITIVE / 40 NEUTRAL (no train/test split needed)

| Model | Evaluated Subset | Accuracy | Macro-F1 | Notes |
|-------|------------------|:---:|:---:|-------|
| **VADER** (Classical Lexicon) | All 149 sentences (3-class) | 58.4% | 56.6% | Rule-based baseline; compound ≥ 0.05 pos, ≤ -0.05 neg, else neu |
| **RoBERTa** (3-Class Proposed) | All 149 sentences (3-class) | **75.2%** | **74.4%** | Fine-tuned 3-class model; contextual understanding + native neutral |
| **DistilBERT SST-2** (Binary) | Pos/Neg only (109 sentences)* | 89.0% | 88.9% | Strong on binary polar sentences; 0/40 (0.0%) on neutral by design |

**RoBERTa Confusion Matrix Highlights:**
- **Zero polar crossover:** Actual POSITIVE is never predicted as NEGATIVE (0/54), and actual NEGATIVE is never predicted as POSITIVE (0/55).
- All errors are boundary confusions with the NEUTRAL class.

To re-run: `TRANSFORMERS_OFFLINE=1 python3 eval/evaluate.py` → overwrites `eval/results.md`

---

## Running the Project

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 -m spacy download en_core_web_sm

# Start the app
TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 python3 -m streamlit run app.py
```

> On first run (without `OFFLINE` flags), models download automatically (~1.5 GB). After that, always use the offline flags.

---

## Architecture Summary

```
app.py  →  src/pipeline.py
              ├── src/preprocess.py    spaCy: clean + sentence-split
              ├── src/sentiment.py     RoBERTa: 3-class sentiment per sentence
              ├── src/aspects.py       Lexicon + noun chunks: aspect matching
              └── src/summarizer.py    Sentence-BERT ranking + BART abstractive summary
```

All stages are independent modules — each can be imported and tested standalone.

---

## Key Configuration

All tuneable parameters live in the **Streamlit sidebar** (no code changes needed):

| Parameter | Default | Effect |
|-----------|---------|--------|
| Product Category | Phone cases | Loads the matching aspect lexicon |
| Classification threshold | 0.60 | Below this → NEUTRAL |
| Summary confidence | 0.85 | Minimum confidence to include a sentence in summary input |
| Sentiment model | roberta-3class | Switch to `distilbert-sst2` to compare |

To add a new product category, add an entry to `CATEGORY_LEXICONS` in `src/aspects.py`.

---

## Known Issues and Limitations

| Issue | Severity | Notes |
|-------|----------|-------|
| Noun-chunk discovery surfaces noisy aspects | Low | "iphone", "charger", "reviewer" appear as discovered aspects for phone case reviews — extend the `STOPLIST` in `aspects.py` |
| Negative summary still has minor title-case artifacts | Low | From CAPS normalization; BART output inherits casing from input |
| CPU runtime ~116s for 500 reviews | Low | Acceptable for demo; a GPU would cut it to ~10s |
| `TRANSFORMERS_OFFLINE=1` required in sandboxed/offline environments | Low | Without it, transformers library makes unnecessary HEAD requests to HuggingFace |
| SST-2 baseline trains on binary data, eval on 3-class | Medium | Baseline maps low-confidence predictions to NEUTRAL — macro-F1 will penalise this |

---

## File Reference

| File | Purpose |
|------|---------|
| `app.py` | Streamlit UI — single file, reads `src/pipeline.py` |
| `src/preprocess.py` | `preprocess(reviews) → dict` |
| `src/sentiment.py` | `classify_sentiment(sentences, model_key, neutral_threshold) → DataFrame` |
| `src/aspects.py` | `extract_aspects(sentences_df, category) → (aspects_df, sentences_df, examples)` |
| `src/summarizer.py` | `generate_summaries(sentences_df) → dict`, `per_aspect_summaries(...)` |
| `src/pipeline.py` | `run_pipeline(reviews, ...) → dict` — main entry point |
| `eval/evaluate.py` | VADER vs RoBERTa vs DistilBERT comparison on `data/eval_set.csv` |
| `eval/diagnose.py` | Threshold sweep + model disagreement — run standalone |
| `eval/results.md` | Current evaluation results with real pipeline numbers |
| `eval/threshold_comparison.md` | Output of `diagnose.py` |
| `data/sample_reviews.csv` | 500 Amazon Cell Phone & Accessories reviews (McAuley-Lab/Amazon-Reviews-2023) |
| `data/eval_set.csv` | 149 hand-labeled sentences (55 negative / 54 positive / 40 neutral) |
| `PPT_CONTENT.md` | Slide content (13 slides). Replace `[YOUR NAME]` on slide 1 before presenting |
| `DEMO_SCRIPT.md` | Step-by-step 5-minute demo walkthrough |

---

## Verified Real Output (last run: Nov 23 2026)

```
500 reviews → 2,247 sentences  |  116.3s on CPU (MacBook, no GPU)
Positive: 39.6%  |  Negative: 15.0%  |  Neutral: 45.4%

Positive Summary (BART, abstractive):
  "This case is great. It adds to the look of my phone. Easy to install
   and super sturdy love it! This is a great case for the price."

Negative Summary (BART, abstractive):
  "My phone for 2 days and it completely broke. I could not get case
   on...was going to send back had three people try and they couldnt do it."
```

**Top aspects (Phone cases, `pct_positive = pos/(pos+neg)`):**

| Aspect | Mentions | % Pos | Net Sentiment |
|--------|:---:|:---:|:---:|
| case | 432 | 72.8% | +0.457 |
| design/look | 200 | 87.4% | +0.748 ← most loved |
| durability | 201 | 54.3% | +0.086 ← most contentious |
| fit | 178 | 66.4% | +0.327 |
| screen protector | 174 | 57.3% | +0.146 |
| protection | 172 | 69.1% | +0.383 |
| grip | 62 | 84.6% | +0.692 |

---

## Dependency Pins (Why These Exact Versions)

| Pin | Reason |
|-----|--------|
| `numpy==1.26.4` | spaCy 3.7.5 / thinc 8.2.5 requires `numpy<2.0` |
| `pyarrow<17` | pyarrow ≥17 requires `numpy>=2.0` — conflicts with above |
| `transformers==4.41.2` | Tested; newer versions may change pipeline API |
