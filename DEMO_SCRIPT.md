# Demo Script — 5-Minute Walkthrough

## Setup
- Have the Streamlit app running: `streamlit run app.py`
- Have the evaluation results ready: `eval/results.md`

---

## Walkthrough

### 1. State the Problem (30 seconds)
> "Consumers and companies face thousands of product reviews, but reading them all is impractical. Star ratings alone don't tell you *which* features are praised or criticized. Our system automatically extracts and summarizes opinions, breaking them down by feature."

### 2. Load Sample Dataset & Analyze (30 seconds)
- In the sidebar, select **"Use sample dataset"** (500 Cell Phones and Accessories reviews) and **Phone cases**
- Click **"Analyze Reviews"**
- Wait for the spinner to finish (~1 minute on first run)

### 3. Show the Summaries (45 seconds)
- Point out the **metric cards** at the top: total reviews, sentences, % positive/negative
- Read the **green Positive Summary box** — note how it captures the main praise (e.g., camera quality, display)
- Read the **red Negative Summary box** — note the main complaints (e.g., battery drain, slow charging)
- Emphasize: *"These summaries are generated automatically by BART, not just copied sentences."*

### 4. Show the Aspect Chart (45 seconds)
- Scroll to the **stacked bar chart**
- Point out which aspects are discussed most (e.g., camera, battery)
- Identify the **best-rated feature** (highest % positive) and **worst-rated feature** (lowest % positive)
- Show the sortable **aspect table** below the chart
- Expand one aspect to show example positive and negative sentences

### 5. Live Paste Test with Negation (60 seconds)
- Switch to **"Paste reviews"** in the sidebar
- Paste these 3 reviews:
  ```
  The camera takes beautiful photos in daylight.
  The battery is not good at all, drains very quickly.
  Not bad for the price, display is decent but nothing special.
  ```
- Click **"Analyze Reviews"**
- Show that "The battery is not good" is correctly classified as **NEGATIVE**
- Show that "Not bad for the price" is correctly handled
- Emphasize: *"The transformer model understands negation, unlike simpler bag-of-words approaches."*

### 6. Show Sentence-Level Predictions (30 seconds)
- Expand **"Show raw sentence-level predictions"**
- Point out the confidence scores
- Show high-confidence predictions vs. borderline ones
- Mention: *"You can adjust the confidence threshold in the sidebar to control what counts as neutral."*

### 7. Comparison Table — Baseline vs Transformer (30 seconds)
- Show the results from `eval/results.md` or reference the PPT slide
- Highlight RoBERTa (75.2% accuracy, 74.4 macro-F1) against the VADER baseline (58.4% accuracy, 56.6 macro-F1) on all 149 sentences
- Show the 3 failure examples where baseline fails on negation but transformer succeeds
- Close with: *"The transformer approach handles context and negation significantly better than traditional methods."*

---

## Likely Faculty Questions & Answers

### Q1: "Why do you work at the sentence level instead of the full review level?"
> **A:** A single review often mixes opinions — "Camera is great but battery is awful." Sentence-level analysis lets us correctly assign different sentiments to different aspects. Full-review classification would miss this nuance and assign one label to conflicting opinions.

### Q2: "Why not just use a large language model like GPT for everything?"
> **A:** Three reasons: (1) Cost — our pipeline uses free, open-source models with no API keys. (2) Reproducibility — results are deterministic and don't depend on a third-party service. (3) Efficiency — our pipeline runs on a laptop CPU in under 2 minutes. A large LLM would need either expensive API calls or a powerful GPU. Our modular approach also gives us interpretable intermediate results (sentence labels, aspect stats) that a black-box LLM wouldn't expose.

### Q3: "How do you handle neutral or ambiguous sentences?"
> **A:** We use a confidence threshold (default 0.60). If the model's confidence in POSITIVE or NEGATIVE is below this threshold, the sentence is marked NEUTRAL. Summaries only use sentences at or above 0.85 confidence, so low-confidence predictions do not enter the summary. Both thresholds are adjustable in the sidebar.
