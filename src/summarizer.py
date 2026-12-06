import functools
import re
from typing import Optional

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer
from transformers import pipeline as hf_pipeline


_PROFANITY = {
    "damn", "hell", "crap", "ass", "shit", "fuck", "wtf", "bullshit",
    "dammit", "bastard", "bitch",
}


def preprocess_for_summary(text: str) -> str:
    text = re.sub(r'\b([A-Z]{3,})\b', lambda m: m.group(1).capitalize(), text)
    text = re.sub(r'([!?]){2,}', r'\1', text)
    text = re.sub(r'\.{4,}', '...', text)
    words = text.split()
    text = ' '.join('[*]' if w.lower().strip('.,!?;:') in _PROFANITY else w for w in words)
    return text


@functools.lru_cache(maxsize=1)
def _load_sentence_model():
    return SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


@functools.lru_cache(maxsize=1)
def _load_summarizer():
    return hf_pipeline("summarization", model="sshleifer/distilbart-cnn-12-6", device=-1)


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-10))


def post_process_summary(text: str) -> str:
    text = re.sub(r'\s+([,.\!?\;:])', r'\1', text)
    text = re.sub(r'([\"\'(])\s+', r'\1', text)
    text = re.sub(r'\s{2,}', ' ', text)
    raw_sents = re.split(r'(?<=[.!?])\s+', text.strip())
    seen = set()
    clean_sents = []
    for s in raw_sents:
        s = s.strip()
        if not s:
            continue
        s = s[0].upper() + s[1:] if len(s) > 1 else s.upper()
        if not s.endswith(('.', '!', '?')):
            s += '.'
        key = s.lower().strip()
        if key not in seen:
            seen.add(key)
            clean_sents.append(s)
    return ' '.join(clean_sents)


def rank_sentences(sentences: list[str], top_k: int = 8, dedup_threshold: float = 0.85) -> list[str]:
    if len(sentences) <= 3:
        return sentences
    model = _load_sentence_model()
    embeddings = model.encode(sentences, show_progress_bar=False)
    centroid = np.mean(embeddings, axis=0)
    similarities = [_cosine_similarity(emb, centroid) for emb in embeddings]
    ranked_indices = np.argsort(similarities)[::-1]
    selected: list[str] = []
    selected_embeddings: list[np.ndarray] = []
    for idx in ranked_indices:
        if len(selected) >= top_k:
            break
        is_duplicate = any(
            _cosine_similarity(embeddings[idx], sel_emb) > dedup_threshold
            for sel_emb in selected_embeddings
        )
        if not is_duplicate:
            selected.append(sentences[idx])
            selected_embeddings.append(embeddings[idx])
    return selected


def abstractive_summary(sentences: list[str], max_length: int = 100, min_length: int = 30) -> Optional[str]:
    if len(sentences) < 5:
        return None
    try:
        summarizer = _load_summarizer()
        input_text = " ".join(sentences)
        if len(input_text.split()) > 800:
            input_text = " ".join(input_text.split()[:800])
        result = summarizer(
            input_text,
            max_length=max_length,
            min_length=min_length,
            do_sample=False,
            truncation=True,
            no_repeat_ngram_size=3,
            num_beams=4,
        )
        return post_process_summary(result[0]["summary_text"])
    except Exception as e:
        print(f"[SUMMARIZER] BART failed, using extractive fallback: {e}")
        return None


def extractive_summary(sentences: list[str], top_k: int = 3) -> str:
    return post_process_summary(" ".join(sentences[:top_k]))


def _sanity_filter(sentences_df: pd.DataFrame, target_label: str, min_confidence: float = 0.85) -> list[str]:
    mask = (sentences_df["label"] == target_label) & (sentences_df["confidence"] >= min_confidence)
    return sentences_df[mask]["sentence"].tolist()


def generate_summaries(sentences_df: pd.DataFrame, summary_confidence: float = 0.85) -> dict:
    result = {}
    for key, target_label in [("positive", "POSITIVE"), ("negative", "NEGATIVE")]:
        raw_sents = _sanity_filter(sentences_df, target_label, summary_confidence)
        filtered_sents = [preprocess_for_summary(s) for s in raw_sents]
        if not filtered_sents:
            relaxed = _sanity_filter(sentences_df, target_label, 0.60)
            if relaxed:
                filtered_sents = [preprocess_for_summary(s) for s in relaxed]
            else:
                result[f"{key}_summary"] = "No strong opinions found."
                result[f"method_{key[:3]}"] = "none"
                continue
        ranked = rank_sentences(filtered_sents, top_k=8, dedup_threshold=0.85)
        summary = abstractive_summary(ranked)
        if summary:
            result[f"{key}_summary"] = summary
            result[f"method_{key[:3]}"] = "abstractive"
        else:
            result[f"{key}_summary"] = extractive_summary(ranked)
            result[f"method_{key[:3]}"] = "extractive"
    return result


def per_aspect_summaries(
    sentences_df: pd.DataFrame,
    aspects_df: pd.DataFrame,
    top_n: int = 3,
    min_mentions: int = 5,
    min_confidence: float = 0.85,
) -> dict:
    if aspects_df.empty or "net_sentiment" not in aspects_df.columns:
        return {"top_positive": [], "top_negative": []}
    qualified = aspects_df[aspects_df["mentions"] >= min_mentions].copy()
    if qualified.empty:
        return {"top_positive": [], "top_negative": []}

    top_pos_aspects = qualified.nlargest(top_n, "net_sentiment")["aspect"].tolist()
    top_neg_aspects = qualified.nsmallest(top_n, "net_sentiment")["aspect"].tolist()

    def _extract_summary(aspect: str, label: str) -> str:
        if "aspects" not in sentences_df.columns:
            return ""
        mask = sentences_df["aspects"].apply(lambda x: aspect in x if isinstance(x, list) else False)
        filtered = sentences_df[mask]
        filtered = filtered[
            (filtered["label"] == label) & (filtered["confidence"] >= min_confidence)
        ].sort_values("confidence", ascending=False)
        if filtered.empty:
            filtered = sentences_df[mask]
            filtered = filtered[filtered["label"] == label].sort_values("confidence", ascending=False)
        top2 = [preprocess_for_summary(s) for s in filtered.head(2)["sentence"].tolist()]
        return post_process_summary(" ".join(top2)) if top2 else ""

    top_positive = [(asp, s) for asp in top_pos_aspects if (s := _extract_summary(asp, "POSITIVE"))]
    top_negative = [(asp, s) for asp in top_neg_aspects if (s := _extract_summary(asp, "NEGATIVE"))]
    return {"top_positive": top_positive, "top_negative": top_negative}


def aspect_summaries(
    sentences_df: pd.DataFrame,
    aspects_df: pd.DataFrame,
    top_aspects: int = 5,
) -> dict[str, dict[str, str]]:
    top_aspect_names = aspects_df.head(top_aspects)["aspect"].tolist()
    result: dict[str, dict[str, str]] = {}
    for aspect in top_aspect_names:
        mask = sentences_df["aspects"].apply(lambda x: aspect in x)
        aspect_sents = sentences_df[mask]
        pos = aspect_sents[aspect_sents["label"] == "POSITIVE"]
        neg = aspect_sents[aspect_sents["label"] == "NEGATIVE"]
        result[aspect] = {
            "pos": pos.sort_values("confidence", ascending=False).iloc[0]["sentence"] if not pos.empty else "",
            "neg": neg.sort_values("confidence", ascending=False).iloc[0]["sentence"] if not neg.empty else "",
        }
    return result
