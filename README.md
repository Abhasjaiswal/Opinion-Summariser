# Opinion Summarizer

Automatically extracts positive/negative summaries and aspect-level sentiment from product reviews using a transformer-based NLP pipeline.

---

## Quick Start

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python3 -m spacy download en_core_web_sm
```

```bash
python3 -m streamlit run app.py
```

Open `http://localhost:8501`, select **"Use sample dataset"**, choose a product category, and click **Analyze Reviews**.

---

## How It Works

Reviews go through a 4-stage pipeline:

```
Raw Reviews
  → Preprocessing       clean HTML, deduplicate, split into sentences (spaCy)
  → Sentiment           classify each sentence: POSITIVE / NEUTRAL / NEGATIVE (RoBERTa)
  → Aspect Extraction   match sentences to product aspects via lexicon + noun chunks (spaCy)
  → Summarization       rank representative sentences (Sentence-BERT) → abstract summary (BART)
```

**Models used:**

| Stage | Model |
|-------|-------|
| Sentiment | `cardiffnlp/twitter-roberta-base-sentiment-latest` (3-class) |
| Sentence ranking | `sentence-transformers/all-MiniLM-L6-v2` |
| Abstractive summary | `sshleifer/distilbart-cnn-12-6` |
| NLP / tokenization | spaCy `en_core_web_sm` |

**Key design choices:**
- Sentences with confidence < 0.60 are labelled NEUTRAL (avoids forcing polarity on ambiguous text)
- Only sentences with confidence ≥ 0.85 feed into summaries (prevents wrong-sentiment leakage)
- Aspect metric: `pct_positive = pos / (pos + neg)` — neutral excluded from denominator
- `net_sentiment = (pos − neg) / (pos + neg)` — signed −1 to +1 score per aspect

---

## Project Structure

```
.
├── app.py                    # Streamlit UI
├── requirements.txt          # Pinned dependencies
├── README.md
├── PROJECT_HANDOFF.md        # Handoff notes and known issues
├── PPT_CONTENT.md            # Slide-by-slide presentation content
├── DEMO_SCRIPT.md            # 5-minute live demo walkthrough
├── data/
│   ├── sample_reviews.csv    # 500 real Amazon Cell Phone & Accessories reviews
│   └── eval_set.csv          # 149 hand-labeled sentences for evaluation
├── src/
│   ├── preprocess.py         # HTML cleaning, dedup, sentence splitting
│   ├── sentiment.py          # RoBERTa / DistilBERT classifier with neutral threshold
│   ├── aspects.py            # Category lexicons, aspect matching, net_sentiment metric
│   ├── summarizer.py         # Sentence ranking, BART abstractive, post-processing
│   └── pipeline.py           # Orchestrates all stages; single entry point
└── eval/
    ├── evaluate.py           # VADER baseline vs DistilBERT vs RoBERTa evaluation
    ├── diagnose.py           # Threshold sweep + model disagreement analysis
    ├── results.md            # Evaluation results (updated from real runs)
    └── threshold_comparison.md
```

---

## Running the Evaluation

To evaluate all models on the 149 hand-labeled sentences in `data/eval_set.csv`:

```bash
TRANSFORMERS_OFFLINE=1 python3 eval/evaluate.py
```

Results (metrics table, classification report, confusion matrix, failure examples) are saved to `eval/results.md`.

---

## Real Pipeline Numbers (500 Amazon reviews, CPU)

| Metric | Value |
|--------|-------|
| Reviews | 500 |
| Sentences | 2,247 |
| Positive | 39.6% |
| Negative | 15.0% |
| Neutral | 45.4% |
| Runtime | 116.3s |

**Positive summary:** *"This case is great. It adds to the look of my phone. Easy to install and super sturdy love it! This is a great case for the price."*

**Negative summary:** *"My phone for 2 days and it completely broke. I could not get case on...was going to send back had three people try and they couldnt do it."*

---

## Supported Product Categories

| Category | Aspects |
|----------|---------|
| Phone cases | case, fit, durability, grip, protection, design/look, price/value, screen protector, delivery/packaging |
| Smartphones | battery, camera, display, price, performance, build, sound, delivery/service |
| Headphones | sound quality, comfort, battery, noise cancellation, build, connectivity, microphone, price/value, design |
| Custom | uses Smartphones lexicon as default |

---

## Dependencies

Python 3.12. All models run on CPU. First run downloads ~1.5 GB of model weights (cached after that).

```
transformers==4.41.2
torch==2.3.1
sentence-transformers==3.0.1
spacy==3.7.5
pandas==2.2.2
numpy==1.26.4
scikit-learn==1.5.0
streamlit==1.35.0
plotly==5.22.0
datasets==2.20.0
pyarrow<17
vaderSentiment==3.3.2
tabulate==0.9.0
```

`tabulate` is required for the in-app Markdown report (`DataFrame.to_markdown`). `vaderSentiment` is used only by the evaluation script.

> Run with `TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1` after the first download to avoid network calls.

## Data

`data/sample_reviews.csv` contains 500 reviews drawn from the [Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) Cell Phones and Accessories split (McAuley Lab). `data/eval_set.csv` contains 149 sentences labeled for this project (55 negative, 54 positive, 40 neutral). The review text is third-party data; this repository does not claim copyright over it. Pipeline figures in this README were measured on these files as shipped.
