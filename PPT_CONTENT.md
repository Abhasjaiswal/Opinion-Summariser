# PPT Content — Automatic Opinion Summarization from Customer Reviews

> Presentation-ready slide deck for academic evaluation and viva defense.
> All experimental results and metrics are strictly verified against actual runs on the 149-sentence labeled benchmark and the 500-review Amazon dataset.

---

## Slide 1: Title

**Title:** Automatic Opinion Summarization from Customer Reviews
**Subtitle:** An End-to-End Modular NLP Pipeline for Aspect-Based Sentiment Analysis and Abstractive Summarization

**Presenter & Institutional Details:**
- **Student Name:** [YOUR NAME]
- **Department:** Department of Computer Science & Engineering
- **Course:** Natural Language Processing Mini-Project
- **Academic Year:** 2026

**Visual / Layout Cue:**
- Clean split layout: Project title, institutional header, and presentation date on the left; a high-level system snapshot (raw reviews $\rightarrow$ aspect polarity $\rightarrow$ abstractive bullet summaries) on the right.

**Speaker Notes:**
> "Good morning, respected professors and evaluation committee members. Today, I am presenting my NLP project: 'Automatic Opinion Summarization from Customer Reviews'. Our system takes unstructured, heterogeneous product reviews and extracts structured aspect-level sentiment metrics and polarity-separated abstractive summaries. The entire system is built strictly with open-source transformer models and runs on commodity CPU hardware with zero reliance on paid commercial APIs."

---

## Slide 2: Problem Statement

**Title:** The Problem: Information Overload in Customer Reviews

**Key Challenges:**
- **Volume vs. Utility:** Popular products accumulate hundreds or thousands of text reviews, making manual synthesis impossible for prospective buyers and product analysts.
- **Star-Rating Distortion:** A single numerical aggregate (e.g., 3.8 / 5.0) masks conflicting multi-aspect trade-offs (e.g., exceptional build quality coupled with terrible battery performance).
- **Polarity Mixing within Single Reviews:** A customer rarely writes an exclusively positive or negative review; single documents frequently contain cross-aspect sentiment shifts.
- **Unstructured Redundancy:** Hundreds of reviews rephrase the exact same core complaints or praise using varied vernacular, slang, and capitalization.

**Visual / Layout Cue:**
- A contrasting graphic: on the left, an Amazon product card showing a generic "3.8 ★" rating with 5,000 unread reviews; on the right, user questions (*"Is the hinge durable? Does the case yellow over time?"*) that cannot be answered without reading the text.

**Speaker Notes:**
> "E-commerce decision-making suffers from severe information overload. Star ratings compress multi-dimensional feedback into a single scalar value. If a phone case has a 3.8-star rating, a customer cannot tell whether the score is low due to poor drop protection, delayed shipping, or inaccurate colors. Furthermore, a single review usually contains mixed sentiments. Our project addresses this gap by parsing sentiment at the sentence level, binding opinions to specific product aspects, and synthesizing the consensus into concise abstractive summaries."

---

## Slide 3: Existing Approaches and Their Shortcomings

**Title:** Why Conventional Approaches Fall Short

| Paradigm | Method | Fundamental Flaw |
|---|---|---|
| **Heuristic Summarization** | Most Helpful / Top Reviews | Selection bias; highlights individual outliers rather than aggregate customer consensus. |
| **Statistical Lexicons** | VADER / SentiWordNet | Dictionary lookup misses contextual inversion, sarcasm, and complex contrastive clauses (*"sounds great, but flimsy"*). |
| **Bag-of-Words ML** | TF-IDF + Logistic Regression / Naive Bayes | Word order is discarded; treats negation (*"not durable"*) similarly to affirmative praise (*"durable"*). |
| **Document-Level Classifiers** | Document-Level BERT / FastText | Assigns one global label per review; collapses sentences praising the display and condemning battery life. |
| **Extractive Summarization** | TextRank / Centroid Clustering | Verbatim sentence extraction produces repetitive, disjointed passages with punctuation and grammar artifacts. |

**Visual / Layout Cue:**
- A comparison diagram showing a BoW vectorizer failing on *"Screen is not scratch resistant"* (identifying *"resistant"* as positive), contrasted with an attention-based attention map capturing the dependency between *"not"* and *"resistant"*.

**Speaker Notes:**
> "Traditional approaches fail across two dimensions: linguistic context and aggregation granularity. Lexical methods like VADER and statistical models like TF-IDF fail when faced with contrastive conjunctions like 'but' or 'however', and they struggle with negation. Document-level classification assigns a single label to an entire review, which fails when a user loves the screen but hates the battery. Finally, purely extractive summarizers produce disjointed, repetitive text full of reviewer typos and ALL-CAPS rants."

---

## Slide 4: Proposed Solution: A Modular NLP Pipeline

**Title:** Proposed Solution: A Modular NLP Architecture

**Core Tenets of Our Approach:**
- **Sentence-Level Granularity:** Decompose multi-sentence reviews into discrete atomic propositions using spaCy's dependency parser before assigning sentiment.
- **Context-Aware 3-Class Sentiment:** Employ a pre-trained RoBERTa model natively supporting POSITIVE, NEGATIVE, and NEUTRAL classes, avoiding forced binary classification.
- **Hybrid Aspect Mining:** Combine category-specific domain lexicons (e.g., Phone Cases, Audio, Smartphones) with unsupervised spaCy noun-chunk discovery to detect unexpected emerging topics.
- **Semantic Ranking & Abstractive Synthesis:** Use Sentence-BERT semantic centroid ranking to extract diverse, non-redundant exemplars, followed by DistilBART abstractive generation.
- **Dual-Threshold Safeguards:** Implement strict confidence filtering (0.60 for classification; 0.85 for summary generation) to mathematically prevent sentiment leakage across summary polarities.

**Visual / Layout Cue:**
- A 4-stage pipeline schematic showing review parsing $\rightarrow$ 3-class classification $\rightarrow$ aspect assignment $\rightarrow$ abstractive generation.

**Speaker Notes:**
> "To solve these challenges, we engineered a modular pipeline. First, we segment reviews into clean sentence units. Second, we classify each sentence using a 3-class RoBERTa model to natively identify neutral, non-opinionated statements. Third, we map sentences to domain aspects using a hybrid approach: an established domain lexicon complemented by spaCy noun-chunk discovery. Fourth, we rank sentences by semantic centroid proximity using Sentence-BERT to eliminate near-duplicates, and pass only high-confidence sentences (≥ 0.85) to DistilBART. This guarantees that our positive and negative summaries are mutually exclusive and free from sentiment contamination."

---

## Slide 5: System Architecture

**Title:** Detailed System Architecture & Data Flow

```
[ Unstructured Customer Reviews (CSV / Raw Text) ]
                        │
                        ▼
┌─────────────────────────────────────────────────────────────┐
│ 1. Text Preprocessing & Segmentation (spaCy en_core_web_sm) │
│    • Strip HTML tags, collapse whitespace, deduplicate      │
│    • Syntactic Sentence Boundary Detection (SBD)            │
│    • Filter length < 3 words → yields atomic propositions   │
└──────────────────────────────┬──────────────────────────────┘
                               │
                               ▼
┌─────────────────────────────────────────────────────────────┐
│ 2. Sentiment Classification (RoBERTa 3-Class)               │
│    • Model: cardiffnlp/twitter-roberta-base-sentiment-latest│
│    • Softmax over {NEGATIVE, NEUTRAL, POSITIVE}             │
│    • Inference Threshold: Confidence < 0.60 → NEUTRAL       │
└──────────────┬───────────────────────────────┬──────────────┘
               │                               │
               ▼                               ▼
┌──────────────────────────────┐ ┌─────────────────────────────┐
│ 3. Aspect Extraction Engine  │ │ 4. Abstractive Summarizer   │
│ • Category Lexicon Mapping   │ │ • Confidence Filter (≥ 0.85)│
│ • Lemmatized token matching  │ │ • S-BERT Centroid Ranking   │
│ • spaCy Noun Chunk Discovery │ │ • Cosine Dedup (sim < 0.85) │
│ • Metric: Pos / (Pos + Neg)  │ │ • DistilBART Generation     │
│ • Net Sentiment calculation  │ │ • Regex post-processing     │
└──────────────┬───────────────┘ └─────────────┬───────────────┘
               │                               │
               └───────────────┬───────────────┘
                               ▼
┌─────────────────────────────────────────────────────────────┐
│ 5. Interactive Streamlit Web Application                    │
│    • Real-time metric cards, stacked polarity bar charts    │
│    • Aspect drill-down & dual abstractive opinion summaries│
└─────────────────────────────────────────────────────────────┘
```

**Visual / Layout Cue:**
- Professional architectural block diagram color-coded by technology: Blue for Preprocessing (spaCy), Orange for Sentiment (RoBERTa), Purple for Aspects, Green for Summarization (DistilBART), and Red for the Streamlit UI.

**Speaker Notes:**
> "This slide illustrates the data flow. The raw reviews enter our preprocessing module where spaCy performs sentence boundary detection. The isolated sentences are batched and classified by RoBERTa. The classified sentences feed simultaneously into two parallel downstream engines: Aspect Extraction, which counts mentions and calculates net aspect sentiment; and Summarization, which applies an 0.85 confidence filter, clusters sentence embeddings using MiniLM, deduplicates them, and feeds the top candidates to DistilBART. Everything renders interactively in our Streamlit dashboard."

---

## Slide 6: Model Selection Rationale

**Title:** Model Selection Rationale

| Component | Selected Technology | Parameter / Size | Architectural Justification |
|---|---|---|---|
| **Tokenization & Parsing** | spaCy (`en_core_web_sm`) | 12 MB | Fast transition-based parser; robust sentence segmentation and dependency-driven noun chunking without deep learning overhead. |
| **Sentiment Analysis** | CardiffNLP RoBERTa-latest | 125M params (~500 MB) | Trained on dynamic social/web text; natively outputs 3 classes (pos/neu/neg); eliminates the forced-binary error of SST-2 models. |
| **Sentence Representation** | Sentence-BERT (`all-MiniLM-L6-v2`) | 22.7M params (~90 MB) | Optimized via Siamese network for cosine semantic search; calculates sentence-to-corpus centroids 5x faster than BERT-base. |
| **Abstractive Summarizer** | DistilBART (`distilbart-cnn-12-6`) | 306M params (~1.2 GB) | Encoder-decoder architecture pre-trained on CNN/DailyMail; distilled weights run inference on standard laptop CPUs in < 2 seconds. |

**Visual / Layout Cue:**
- A table paired with a small memory footprint / parameter breakdown chart demonstrating that total model memory (~1.8 GB) comfortably fits inside 8 GB consumer RAM without GPU acceleration.

**Speaker Notes:**
> "Every model in our pipeline was deliberately chosen to balance academic rigor with commodity hardware feasibility. We selected CardiffNLP's RoBERTa because customer reviews share informal syntax and vocabulary with social media text. For sentence ranking, Sentence-BERT MiniLM-L6-v2 produces high-quality sentence embeddings in a fraction of the time required by standard cross-encoders. Finally, DistilBART-12-6 retains 95% of full BART's summarization performance while halving the parameter count, enabling sub-two-minute execution across 500 reviews on a consumer CPU."

---

## Slide 7: Addressing Traditional NLP Bottlenecks

**Title:** How Our Pipeline Resolves Core NLP Challenges

| Traditional NLP Bottleneck | Observed Manifestation | Engineering Solution in Our Pipeline |
|---|---|---|
| **Contextual Inversion** | *"Not bad for the price"* classified as negative; *"Great name, but flimsy"* classified as positive. | Bidirectional multi-head self-attention in RoBERTa attends across the entire sentence, resolving negations and contrastive conjunctions. |
| **Neutral Class Collapse** | Factual sentences (*"Ordered on Tuesday, arrived in a box"*) forced into positive or negative polarity. | Native 3-class softmax modeling with an empirical threshold: confidence scores below 0.60 default to NEUTRAL. |
| **Aspect Lexicon Rigidity** | New product terms (*"magsafe", "bubbles"*) missed by static keyword dictionaries. | Unsupervised noun-chunk extraction via spaCy filtered against a domain stoplist to dynamically discover emerging terms. |
| **Summary Contamination** | Negative complaints appearing in positive summaries (*"Great case, broke after 2 weeks"*). | **Dual-Gate Sanity Filter:** Only sentences whose predicted label matches the target and whose confidence $\ge 0.85$ are permitted into the BART input buffer. |
| **Textual Redundancy** | Extractive summaries repeating the same complaint 5 times. | Cosine similarity threshold (0.85) in Sentence-BERT embedding space rejects redundant exemplars prior to abstractive generation. |

**Visual / Layout Cue:**
- A visual split showing "Before vs. After" input text passing through the Dual-Gate Sanity Filter, highlighting the rejection of low-confidence and contradictory sentences.

**Speaker Notes:**
> "Here we map specific theoretical NLP challenges to our concrete engineering solutions. Traditional lexicons fail on contextual inversion; RoBERTa's self-attention captures long-range dependencies across contrastive words like 'but'. Binary models collapse neutral statements into positive or negative; we provide a dedicated neutral class with confidence filtering. Most importantly, we implemented a dual-gate sanity filter: only sentences with at least 85% model confidence and matching sentiment polarity are allowed to enter the DistilBART summarizer, guaranteeing clean, uncontaminated summaries."

---

## Slide 8: Experimental Setup & Evaluation Benchmark

**Title:** Experimental Setup & Evaluation Benchmark

**1. End-to-End Pipeline Corpus (Unlabeled Real-World Data):**
- **Source:** Amazon Product Reviews 2023 (`McAuley-Lab/Amazon-Reviews-2023`, Cell Phones & Accessories).
- **Scale:** 500 complete product reviews $\rightarrow$ segmented into **2,247 atomic sentences** (avg. ~60 words/review).
- **Domain Focus:** Phone cases, protective shells, screen protectors, cables, and charging accessories.

**2. Ground-Truth Evaluation Benchmark (`data/eval_set.csv`):**
- **Size:** **149 sentences** sampled from the corpus and manually annotated with ground-truth sentiment labels.
- **Sampling Strategy:** Stratified sampling based on initial model predictions to ensure balanced evaluation across all three classes:
  - **NEGATIVE:** 55 sentences (36.9%)
  - **POSITIVE:** 54 sentences (36.2%)
  - **NEUTRAL:** 40 sentences (26.8%)
- **Integrity Note:** This benchmark was kept completely unseen by rule-based baselines and pre-trained transformers (no fine-tuning was performed on this dataset).

**Visual / Layout Cue:**
- A pie chart showing the balanced class distribution of the 149-sentence ground-truth dataset, alongside an infographic of the 500-review raw dataset.

**Speaker Notes:**
> "To validate our system empirically, we worked with two distinct datasets. For end-to-end pipeline testing, we processed 500 real Amazon reviews from the McAuley-Lab 2023 dataset, yielding 2,247 sentences. To measure classification accuracy rigorously, we constructed a dedicated ground-truth evaluation benchmark of 149 sentences. We utilized stratified sampling across predicted labels to guarantee representation across all three classes: 55 negative, 54 positive, and 40 neutral sentences. Each sentence was manually verified and annotated. None of the models were trained on this data, ensuring a valid out-of-the-box comparative benchmark."

---

## Slide 9: Quantitative Results & Model Comparison

**Title:** Quantitative Results & Sentiment Model Comparison

### 1. Comparative Model Performance (149 Ground-Truth Sentences)

| Model | Architecture Type | Evaluated Subset | Accuracy | Macro-F1 | Precision (Macro) | Recall (Macro) |
|---|---|---|:---:|:---:|:---:|:---:|
| **VADER** | Heuristic Lexicon | Full Dataset ($n=149$) | 58.4% | 56.6% | 58.1% | 57.3% |
| **RoBERTa (Ours)** | Pretrained Transformer | Full Dataset ($n=149$) | **75.2%** | **74.4%** | **75.0%** | **74.3%** |
| *DistilBERT SST-2* | Distilled Transformer | Polar Only ($n=109$)* | *89.0%* | *88.9%* | *89.1%* | *88.9%* |

> \* **Academic Distinction regarding DistilBERT:** DistilBERT SST-2 was evaluated exclusively on the 109 positive and negative sentences. Because it is a binary model without a neutral output head, it achieves **0/40 (0.0%) accuracy on neutral sentences by design**, proving why a binary classifier cannot be deployed in production review systems.

### 2. RoBERTa 3-Class Confusion Matrix & Per-Class Metrics

```
                     Predicted Label
Actual Label    NEGATIVE   NEUTRAL   POSITIVE    Total     Recall   Precision     F1
NEGATIVE           41         14        0         55       74.5%      82.0%     0.781
NEUTRAL             9         26        5         40       65.0%      53.1%     0.584
POSITIVE            0          9       45         54       83.3%      90.0%     0.865
```

**Key Empirical Finding: Zero Polar Crossover**
- **0 out of 54** POSITIVE sentences were classified as NEGATIVE.
- **0 out of 55** NEGATIVE sentences were classified as POSITIVE.
- **100% of classification errors** occurred strictly on the boundary between polar sentiment and the NEUTRAL class.

**Visual / Layout Cue:**
- A highlighted confusion matrix table with bold green zeros in the top-right and bottom-left cells, visually emphasizing the zero polar crossover property.

**Speaker Notes:**
> "Slide 9 presents our core experimental findings. On the full 149-sentence benchmark, RoBERTa achieves 75.2% accuracy and 74.4% Macro-F1, outperforming VADER by nearly 17 percentage points in accuracy and 18 points in F1. While DistilBERT scores 89% on polar sentences, it is incapable of detecting neutral statements, getting 0 out of 40 correct. Most significantly, look at the RoBERTa confusion matrix: there is zero polar crossover. Not a single positive sentence was predicted as negative, and not a single negative sentence was predicted as positive. Every single error was an ambiguous boundary case involving the neutral class, which is a desirable failure mode for review summarization."

---

## Slide 10: Qualitative Error Analysis: VADER vs. RoBERTa

**Title:** Qualitative Analysis: Where Context Overcomes Lexicons

### Case Studies: VADER Failure Modes Corrected by RoBERTa

| # | Review Sentence | Ground Truth | VADER | RoBERTa | Linguistic Mechanism |
|---|---|:---:|:---:|:---:|---|
| **1** | *"Compared to the rest of the cases out there, the name sounds great but the rubber is really flimsy, the plastic is a dust magnet and the fit is poor."* | **NEGATIVE** | POSITIVE ❌ | **NEGATIVE** ✅ | **Contrastive Clause Inversion:** VADER sums isolated positive valence from *"great"*, while RoBERTa's self-attention weights the contrastive *"but"* and following critique (*"flimsy"*, *"dust magnet"*, *"poor"*). |
| **2** | *"I've used tempered glass products many time but last time I ordered supershieldz 1st one was not good but 2nd fine, this time both didn't work very disappointed"* | **NEGATIVE** | POSITIVE ❌ | **NEGATIVE** ✅ | **Multi-Clause Negation:** VADER latches onto *"fine"* and *"good"*, completely failing on the local negations (*"not good"*, *"didn't work"*) and final sentiment (*"very disappointed"*). |
| **3** | *"For some company like Huawei aspiring to be international and a premium brand, whatever the revenue coming with these two ad. app are just \*NOT\* worth it."* | **NEGATIVE** | POSITIVE ❌ | **NEGATIVE** ✅ | **Emphatic Negation:** High-valence corporate vocabulary (*"aspiring"*, *"premium"*, *"worth"*) skews VADER positive; RoBERTa correctly captures capitalized negation (*"\*NOT\* worth it"*). |

**Visual / Layout Cue:**
- Callout boxes highlighting the exact tokens that mislead VADER (in red underline) versus the attention links that RoBERTa establishes (in green arrows).

**Speaker Notes:**
> "This slide demonstrates *why* transformer attention is necessary for opinion mining. In Example 1, VADER flags the sentence as positive simply because the word 'great' appears early on, ignoring the contrastive 'but' and the complaints that follow. In Example 2, the presence of 'fine' and 'good' misleads VADER, whereas RoBERTa resolves the double negation 'not good' and 'didn't work'. In Example 3, marketing terms like 'premium' and 'worth' fool the lexicon, while RoBERTa correctly attends to the emphatic negation 'NOT worth it'."

---

## Slide 11: End-to-End Pipeline Results & Real-World Impact

**Title:** Real-World Pipeline Execution on 500 Amazon Reviews

### 1. Macro-Level Sentiment Distribution (2,247 Sentences)

| Metric | Binary DistilBERT Baseline | RoBERTa 3-Class Pipeline (Ours) | Real-World Impact |
|---|:---:|:---:|---|
| **Positive Sentences** | 48.7% (1,094) | **39.6%** (890) | Eliminates marginal pseudo-positive statements. |
| **Negative Sentences** | 49.5% (1,113) | **15.0%** (337) | Correctly isolates genuine product defects and grievances. |
| **Neutral Sentences** | **1.7%** (40) ❌ | **45.4%** (1,020) ✅ | Captures factual descriptions, specifications, and disclaimers. |
| **Execution Time (CPU)** | 113.2s | **116.3s** | Processes ~20 sentences/sec without GPU hardware. |

### 2. Synthesized Abstractive Opinion Summaries (DistilBART-12-6)

- **Generated Positive Consensus:**
  > *"This case is great. It adds to the look of my phone. Easy to install and super sturdy love it! This is a great case for the price. I really love the case for my phone."*
- **Generated Negative Consensus:**
  > *"My phone for 2 days and it completely broke. I could not get case on...was going to send back had three people try and they couldnt do it."*

### 3. Revised Aspect Polarity Metric
$$\text{Net Sentiment} = \frac{\text{Positive} - \text{Negative}}{\text{Positive} + \text{Negative}} \in [-1.0, +1.0], \quad \%\,\text{Positive} = \frac{\text{Positive}}{\text{Positive} + \text{Negative}} \times 100$$
- **Top Aspect:** `design/look` (200 mentions, 87.4% Pos, Net Sentiment: **+0.748**)
- **Most Polarizing:** `durability` (201 mentions, 54.3% Pos, Net Sentiment: **+0.086**)

**Visual / Layout Cue:**
- A screenshot of the Streamlit dashboard showing the 5 top-level KPI metric cards, the green and red summary callout containers, and the stacked Plotly aspect bar chart.

**Speaker Notes:**
> "When deployed across all 500 reviews, the impact of 3-class modeling becomes obvious. Under the old binary model, neutral sentences were artificially forced into positive or negative, leaving only 1.7% neutral. RoBERTa reveals that 45.4% of customer review sentences are actually neutral factual descriptions. By filtering these out and applying our 0.85 confidence gate, our DistilBART summaries reflect genuine consensus. Our revised aspect metric excludes neutral mentions from the denominator, showing that while customers love the design (+0.748 net sentiment), durability is highly contentious (+0.086)."

---

## Slide 12: System Limitations & Failure Mode Analysis

**Title:** System Limitations & Failure Mode Analysis

### 1. Qualitative Failure Analysis: Where RoBERTa Errs

| Review Sentence | Ground Truth | RoBERTa Prediction | Underlying Failure Mechanism |
|---|:---:|:---:|---|
| *"The problem with my phone had nothing to do with the screen protector."* | **NEUTRAL** | NEGATIVE ❌ | **Lexical Polarity Bias:** Negative trigger tokens (*"problem"*, *"nothing"*) trigger negative prediction despite factual context. |
| *"I receive/accept NO free products or discounts that are not available to all shoppers- ever."* | **NEUTRAL** | NEGATIVE ❌ | **Syntactic Disclaimer Confusion:** Reviewer transparency disclaimer with emphatic capitalization (*"NO"*, *"ever"*) mimics negative sentiment. |
| *"Next, the corners are 'reinforced'... they are a little taller than the rest of the case... protecting your corners."* | **POSITIVE** | NEUTRAL ❌ | **Technical Feature Masking:** Objective technical descriptions (*"little taller"*) mask implicit praise for protective engineering. |

### 2. Methodological & Architectural Limitations
- **Aspect Lexicon Dependency:** Unsupervised noun chunking discovers product-adjacent noise (*"iphone"*, *"box"*) requiring manual stoplist curation.
- **Absence of Coreference Resolution:** Pronouns (*"It cracked immediately"*) are not resolved to their antecedents across sentence boundaries.
- **Abstractive Hallucination Risk:** While mitigated by Sentence-BERT centroid selection, DistilBART occasionally reproduces reviewer punctuation artifacts.
- **Evaluation Dataset Scale:** 149 hand-labeled sentences provide a sound initial benchmark, but a larger cross-domain corpus is needed to confirm out-of-domain generalization.

**Visual / Layout Cue:**
- A structured layout contrasting "Algorithmic Boundary Limitations" on the left with "Future Architectural Mitigations" on the right.

**Speaker Notes:**
> "Academic integrity requires addressing limitations directly. When analyzing RoBERTa's errors, we find that factual sentences containing negative vocabulary—such as reviewer disclaimers containing the word 'problem' or 'discounts'—frequently trigger false negatives. In addition, our pipeline lacks coreference resolution: if a reviewer writes 'The case is pretty. It broke yesterday', the second sentence is identified as negative for durability, but 'it' is not linked back to the case entity. Finally, while our 149-sentence benchmark demonstrates strong internal validity, cross-domain testing on non-accessory categories remains an area for future evaluation."

---

## Slide 13: Conclusion and Future Directions

**Title:** Conclusion & Future Research Directions

### Key Contributions Achieved:
- **End-to-End Pipeline:** Developed a functional, locally executable opinion summarizer transforming 500 unstructured reviews into structured aspect analytics and dual abstractive summaries in **116 seconds on CPU**.
- **Empirical Validation:** Demonstrated on a 149-sentence ground-truth benchmark that RoBERTa-3class (**75.2% Acc / 74.4% Macro-F1**) significantly outperforms VADER (**58.4% Acc**), with **zero polar crossover**.
- **Quality-Filtered Generation:** Solved summary contamination by integrating dual-gate confidence filtering ($\ge 0.85$) and Sentence-BERT semantic centroid deduplication.
- **Production-Ready Dashboard:** Delivered an interactive Streamlit application with custom aspect lexicons and exportable markdown reports.

### Roadmap for Future Work:
1. **End-to-End ABSA (Aspect-Based Sentiment Analysis):** Transition from pipeline aspect matching to joint token-level aspect extraction and polarity classification (e.g., DeBERTa-v3 ABSA).
2. **Cross-Sentence Coreference Resolution:** Integrate FastCoref to resolve entity pronouns (*"it"*, *"the item"*) back to specific product components.
3. **Domain-Adapted Contrastive Fine-Tuning:** Fine-tune RoBERTa on Amazon reviews using contrastive learning to better resolve neutral disclaimers from genuine critiques.

**Speaker Notes:**
> "To conclude: we have built, evaluated, and verified an end-to-end opinion summarization pipeline that eliminates the need for expensive proprietary APIs while running efficiently on standard hardware. We replaced brittle heuristics and forced-binary models with a context-aware 3-class transformer, achieving 75.2% accuracy with zero polar crossover on our ground-truth benchmark. In future work, incorporating joint aspect-sentiment extraction and coreference resolution will further refine the pipeline. Thank you for your time and attention. I am now ready for your questions."
