from transformers import pipeline as hf_pipeline
import pandas as pd


MODELS = {
    "roberta-3class": {
        "name": "cardiffnlp/twitter-roberta-base-sentiment-latest",
        "task": "sentiment-analysis",
        "label_map": {
            "positive": "POSITIVE",
            "negative": "NEGATIVE",
            "neutral": "NEUTRAL",
        },
        "has_neutral": True,
    },
    "distilbert-sst2": {
        "name": "distilbert-base-uncased-finetuned-sst-2-english",
        "task": "sentiment-analysis",
        "label_map": {
            "POSITIVE": "POSITIVE",
            "NEGATIVE": "NEGATIVE",
        },
        "has_neutral": False,
    },
}

DEFAULT_MODEL = "roberta-3class"

_model_cache: dict = {}


def _load_sentiment_model(model_key: str):
    if model_key not in _model_cache:
        config = MODELS[model_key]
        _model_cache[model_key] = hf_pipeline(
            config["task"],
            model=config["name"],
            device=-1,
            top_k=None,
        )
    return _model_cache[model_key]


def classify_sentiment(
    sentences: list[str],
    batch_size: int = 32,
    neutral_threshold: float = 0.60,
    model_key: str = DEFAULT_MODEL,
) -> pd.DataFrame:
    config = MODELS[model_key]
    label_map = config["label_map"]
    classifier = _load_sentiment_model(model_key)

    results = classifier(
        sentences,
        batch_size=batch_size,
        truncation=True,
        max_length=512,
    )

    rows = []
    for sent, scores_list in zip(sentences, results):
        best = max(scores_list, key=lambda x: x["score"])
        raw_label = best["label"].lower() if best["label"].lower() in label_map else best["label"]
        mapped_label = label_map.get(raw_label, label_map.get(best["label"], "NEUTRAL"))
        score = best["score"]

        if config["has_neutral"]:
            if mapped_label != "NEUTRAL" and score < neutral_threshold:
                final_label = "NEUTRAL"
            else:
                final_label = mapped_label
        else:
            if score < neutral_threshold:
                final_label = "NEUTRAL"
            else:
                final_label = mapped_label

        rows.append({"sentence": sent, "label": final_label, "confidence": round(score, 4)})

    return pd.DataFrame(rows)
