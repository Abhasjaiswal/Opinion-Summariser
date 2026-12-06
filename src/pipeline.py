import os
import sys
import pandas as pd

_parent = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _parent not in sys.path:
    sys.path.insert(0, _parent)

from src.preprocess import preprocess
from src.sentiment import classify_sentiment
from src.aspects import extract_aspects
from src.summarizer import generate_summaries, aspect_summaries, per_aspect_summaries


def run_pipeline(
    reviews: list[str],
    confidence_threshold: float = 0.60,
    summary_confidence: float = 0.85,
    model_key: str = "roberta-3class",
    category: str = "Phone cases",
) -> dict:
    prep = preprocess(reviews)

    if prep["n_sentences"] == 0:
        return {
            "n_reviews": prep["n_reviews"],
            "n_sentences": 0,
            "overall": {"positive_pct": 0, "negative_pct": 0, "neutral_pct": 0},
            "positive_summary": "No sentences to analyze.",
            "negative_summary": "No sentences to analyze.",
            "aspects": pd.DataFrame(columns=["aspect", "mentions", "positive", "negative", "neutral", "pct_positive", "net_sentiment"]),
            "aspect_examples": {},
            "aspect_deep_summaries": {"top_positive": [], "top_negative": []},
            "sentences_df": pd.DataFrame(),
        }

    sentences_df = classify_sentiment(
        prep["sentences"],
        neutral_threshold=confidence_threshold,
        model_key=model_key,
    )
    sentences_df["review_id"] = prep["review_ids"]

    aspects_df, sentences_with_aspects, aspect_examples_raw = extract_aspects(
        sentences_df, category=category
    )

    summaries = generate_summaries(sentences_with_aspects, summary_confidence=summary_confidence)

    aspect_ex = aspect_summaries(sentences_with_aspects, aspects_df, top_aspects=5)
    deep_summaries = per_aspect_summaries(sentences_with_aspects, aspects_df, top_n=3)

    for aspect, ex in aspect_examples_raw.items():
        if aspect not in aspect_ex:
            aspect_ex[aspect] = ex

    total = len(sentences_df)
    pos_count = (sentences_df["label"] == "POSITIVE").sum()
    neg_count = (sentences_df["label"] == "NEGATIVE").sum()
    neu_count = (sentences_df["label"] == "NEUTRAL").sum()

    return {
        "n_reviews": prep["n_reviews"],
        "n_sentences": prep["n_sentences"],
        "overall": {
            "positive_pct": round(pos_count / total * 100, 1) if total else 0,
            "negative_pct": round(neg_count / total * 100, 1) if total else 0,
            "neutral_pct": round(neu_count / total * 100, 1) if total else 0,
        },
        "positive_summary": summaries["positive_summary"],
        "negative_summary": summaries["negative_summary"],
        "aspects": aspects_df,
        "aspect_examples": aspect_ex,
        "aspect_deep_summaries": deep_summaries,
        "sentences_df": sentences_with_aspects,
    }
