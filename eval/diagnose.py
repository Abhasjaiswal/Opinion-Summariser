import os
import sys
import random

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src.preprocess import preprocess
from src.sentiment import classify_sentiment
from src.pipeline import run_pipeline


def random_sentence_sample(sentences_df: pd.DataFrame, n: int = 20) -> None:
    sample = sentences_df.sample(n=min(n, len(sentences_df)), random_state=42)
    print(f"\n{'='*80}")
    print(f"  {n} Random Sentences with Labels and Confidence")
    print(f"{'='*80}")
    for _, row in sample.iterrows():
        print(f"  [{row['label']:>8}] ({row['confidence']:.3f}) {row['sentence'][:100]}")
    print()


def threshold_comparison(reviews: list[str], thresholds: list[float]) -> pd.DataFrame:
    rows = []
    for t in thresholds:
        print(f"\n--- Threshold {t:.2f} ---")
        result = run_pipeline(
            reviews,
            confidence_threshold=t,
            summary_confidence=max(t, 0.85),
            model_key="roberta-3class",
            category="Phone cases",
        )
        row = {
            "threshold": t,
            "neutral_pct": result["overall"]["neutral_pct"],
            "positive_pct": result["overall"]["positive_pct"],
            "negative_pct": result["overall"]["negative_pct"],
            "positive_summary": result["positive_summary"][:200],
            "negative_summary": result["negative_summary"][:200],
        }
        rows.append(row)
        print(f"  Pos: {row['positive_pct']}%  Neg: {row['negative_pct']}%  Neutral: {row['neutral_pct']}%")
    return pd.DataFrame(rows)


def model_comparison(sentences: list[str], n: int = 200) -> tuple[pd.DataFrame, list[dict]]:
    sample = sentences[:n] if len(sentences) > n else sentences
    print(f"\nClassifying {len(sample)} sentences with both models...")
    roberta_df = classify_sentiment(sample, model_key="roberta-3class")
    distilbert_df = classify_sentiment(sample, model_key="distilbert-sst2")

    agree = 0
    disagree = 0
    examples = []

    for i in range(len(sample)):
        r_label = roberta_df.iloc[i]["label"]
        d_label = distilbert_df.iloc[i]["label"]
        if r_label == d_label:
            agree += 1
        else:
            disagree += 1
            if len(examples) < 5:
                examples.append({
                    "sentence": sample[i][:120],
                    "roberta": f"{r_label} ({roberta_df.iloc[i]['confidence']:.3f})",
                    "distilbert": f"{d_label} ({distilbert_df.iloc[i]['confidence']:.3f})",
                })

    total = agree + disagree
    stats = pd.DataFrame([{
        "total_sentences": total,
        "agree": agree,
        "disagree": disagree,
        "agreement_pct": round(agree / total * 100, 1),
        "disagreement_pct": round(disagree / total * 100, 1),
    }])
    return stats, examples


def save_threshold_report(
    threshold_df: pd.DataFrame,
    model_stats: pd.DataFrame,
    model_examples: list[dict],
    output_path: str,
) -> None:
    lines = [
        "# Diagnostic Report: Threshold & Model Comparison\n",
        "## Threshold Comparison (RoBERTa 3-class)\n",
        "| Threshold | Neutral % | Positive % | Negative % |",
        "|-----------|-----------|------------|------------|",
    ]
    for _, row in threshold_df.iterrows():
        lines.append(
            f"| {row['threshold']:.2f} | {row['neutral_pct']}% "
            f"| {row['positive_pct']}% | {row['negative_pct']}% |"
        )
    lines.append("\n### Summaries by Threshold\n")
    for _, row in threshold_df.iterrows():
        lines.append(f"#### Threshold {row['threshold']:.2f}")
        lines.append(f"- **Positive:** {row['positive_summary']}")
        lines.append(f"- **Negative:** {row['negative_summary']}")
        lines.append("")
    lines.append("\n## Model Comparison: RoBERTa 3-class vs DistilBERT SST-2\n")
    for _, row in model_stats.iterrows():
        lines.append(f"- **Total sentences compared:** {row['total_sentences']}")
        lines.append(f"- **Agreement:** {row['agree']} ({row['agreement_pct']}%)")
        lines.append(f"- **Disagreement:** {row['disagree']} ({row['disagreement_pct']}%)")
    if model_examples:
        lines.append("\n### Disagreement Examples\n")
        lines.append("| Sentence | RoBERTa | DistilBERT |")
        lines.append("|----------|---------|------------|")
        for ex in model_examples:
            lines.append(f"| {ex['sentence']} | {ex['roberta']} | {ex['distilbert']} |")
    with open(output_path, "w") as f:
        f.write("\n".join(lines))
    print(f"\nReport saved to {output_path}")


def main():
    csv_path = os.path.join(os.path.dirname(__file__), "..", "data", "sample_reviews.csv")
    output_path = os.path.join(os.path.dirname(__file__), "threshold_comparison.md")

    print("Loading reviews...")
    df = pd.read_csv(csv_path)
    reviews = df["review_text"].dropna().astype(str).tolist()
    print(f"  {len(reviews)} reviews loaded")

    prep = preprocess(reviews)
    sentences = prep["sentences"]
    print(f"  {len(sentences)} sentences extracted")

    print("\n--- Step 1: Random Sentence Sample ---")
    baseline_df = classify_sentiment(sentences[:200], model_key="roberta-3class")
    random_sentence_sample(baseline_df, n=20)

    print("\n--- Step 2: Threshold Comparison ---")
    subset = reviews[:150]
    threshold_df = threshold_comparison(subset, thresholds=[0.60, 0.75, 0.90])
    print("\nThreshold comparison table:")
    print(threshold_df[["threshold", "neutral_pct", "positive_pct", "negative_pct"]].to_string(index=False))

    print("\n--- Step 3: Model Comparison ---")
    model_stats, model_examples = model_comparison(sentences, n=200)
    print(f"\n  Agreement: {model_stats.iloc[0]['agreement_pct']}%")
    print(f"  Disagreement: {model_stats.iloc[0]['disagreement_pct']}%")
    if model_examples:
        print("\n  Disagreement examples:")
        for ex in model_examples:
            print(f"    \"{ex['sentence'][:80]}...\"")
            print(f"      RoBERTa: {ex['roberta']}  |  DistilBERT: {ex['distilbert']}")

    save_threshold_report(threshold_df, model_stats, model_examples, output_path)


if __name__ == "__main__":
    random.seed(42)
    main()
