import re
import pandas as pd
import spacy
from typing import Union


def load_reviews(source: Union[str, list[str]], column: str = "review_text") -> list[str]:
    if isinstance(source, str):
        df = pd.read_csv(source)
        if column not in df.columns:
            raise ValueError(f"CSV must have a '{column}' column. Found: {list(df.columns)}")
        return df[column].dropna().astype(str).tolist()
    return list(source)


def clean_reviews(reviews: list[str], min_words: int = 3) -> list[str]:
    cleaned = []
    seen = set()
    for review in reviews:
        text = re.sub(r"<[^>]+>", " ", review)
        text = re.sub(r"\s+", " ", text).strip()
        if len(text.split()) < min_words:
            continue
        if text.lower() in seen:
            continue
        seen.add(text.lower())
        cleaned.append(text)
    return cleaned


def split_into_sentences(reviews: list[str], nlp=None) -> tuple[list[str], list[int]]:
    if nlp is None:
        nlp = spacy.load("en_core_web_sm")
    sentences: list[str] = []
    review_ids: list[int] = []
    for idx, review in enumerate(reviews):
        doc = nlp(review)
        for sent in doc.sents:
            text = sent.text.strip()
            if len(text.split()) >= 3:
                sentences.append(text)
                review_ids.append(idx)
    return sentences, review_ids


def preprocess(
    source: Union[str, list[str]],
    column: str = "review_text",
    min_words: int = 3,
) -> dict:
    reviews = load_reviews(source, column)
    reviews = clean_reviews(reviews, min_words)
    sentences, review_ids = split_into_sentences(reviews)
    return {
        "reviews": reviews,
        "sentences": sentences,
        "review_ids": review_ids,
        "n_reviews": len(reviews),
        "n_sentences": len(sentences),
    }
