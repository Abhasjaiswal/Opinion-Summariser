import functools
from collections import Counter, defaultdict

import pandas as pd
import spacy


CATEGORY_LEXICONS: dict[str, dict[str, list[str]]] = {
    "Phone cases": {
        "case": [
            "case", "cover", "protector", "shell", "bumper", "wallet",
            "holder", "sleeve", "pouch", "folio", "holster",
        ],
        "fit": [
            "fit", "snug", "tight", "loose", "bulky", "compatible",
            "compatibility", "button", "cutout", "port",
        ],
        "durability": [
            "broke", "broken", "crack", "cracked", "fell", "apart",
            "sturdy", "durable", "flimsy", "fragile", "lasted", "wear",
            "tear", "peel", "peeling",
        ],
        "grip": [
            "grip", "slippery", "grippy", "rubbery", "rubber", "texture",
            "smooth", "sticky",
        ],
        "protection": [
            "protection", "protect", "drop", "shock", "scratch",
            "shockproof", "rugged", "impact", "corner", "edge",
        ],
        "design/look": [
            "design", "look", "style", "aesthetic", "pretty", "ugly",
            "beautiful", "sleek", "slim", "thin", "color", "colour",
            "pattern", "transparent", "clear", "matte", "glossy",
        ],
        "price/value": [
            "price", "cost", "value", "money", "expensive", "cheap",
            "worth", "afford", "affordable", "budget", "deal",
        ],
        "screen protector": [
            "screen", "tempered", "glass", "film", "bubble", "install",
            "installation", "apply", "alignment", "oleophobic",
        ],
        "delivery/packaging": [
            "delivery", "packaging", "shipping", "shipped", "arrived",
            "seller", "return", "refund", "support", "warranty",
            "amazon", "box",
        ],
    },
    "Smartphones": {
        "battery": ["battery", "charge", "charging", "charger", "backup", "drain", "power", "mah"],
        "camera": ["camera", "photo", "picture", "lens", "selfie", "video", "recording"],
        "display": ["display", "screen", "brightness", "resolution", "amoled", "lcd"],
        "price": ["price", "cost", "value", "money", "expensive", "cheap", "worth", "afford"],
        "performance": ["speed", "lag", "processor", "fast", "slow", "gaming", "ram", "storage"],
        "build": ["design", "build", "weight", "look", "body", "slim", "grip", "material"],
        "sound": ["speaker", "sound", "audio", "volume", "headphone", "earphone", "mic"],
        "delivery/service": ["delivery", "packaging", "seller", "support", "warranty", "shipping"],
    },
    "Headphones": {
        "sound quality": ["sound", "audio", "bass", "treble", "clear", "muddy", "crisp", "loud"],
        "comfort": ["comfort", "comfortable", "ear", "cushion", "pad", "tight", "heavy", "light"],
        "battery": ["battery", "charge", "charging", "last", "drain", "hours"],
        "noise cancellation": ["noise", "cancellation", "anc", "isolation", "ambient", "transparency"],
        "build": ["build", "quality", "plastic", "metal", "durable", "broke", "hinge", "band"],
        "connectivity": ["bluetooth", "connect", "pair", "pairing", "wireless", "latency", "range"],
        "microphone": ["mic", "microphone", "call", "voice", "zoom"],
        "price/value": ["price", "cost", "value", "money", "expensive", "cheap", "worth"],
        "design": ["design", "look", "style", "color", "sleek", "bulky", "fold"],
    },
}

DEFAULT_LEXICON = CATEGORY_LEXICONS["Smartphones"]

STOPLIST = {
    "review", "info", "product", "item", "thing", "phone", "one", "time",
    "day", "month", "order", "buy", "purchase", "buyer", "rating", "star",
    "people", "guy", "stuff", "kind", "part", "place", "point", "way",
    "lot", "bit", "everything", "something", "nothing", "anyone", "someone",
    "year", "week", "device", "quality", "problem", "issue", "use",
}


@functools.lru_cache(maxsize=1)
def _load_spacy():
    return spacy.load("en_core_web_sm")


def _build_lemma_to_aspect(nlp, lexicon: dict[str, list[str]]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for aspect, keywords in lexicon.items():
        for kw in keywords:
            doc = nlp(kw)
            lemma = doc[0].lemma_.lower()
            mapping[lemma] = aspect
            mapping[kw.lower()] = aspect
    return mapping


def get_lexicon(category: str) -> dict[str, list[str]]:
    return CATEGORY_LEXICONS.get(category, DEFAULT_LEXICON)


def extract_aspects(
    sentences_df: pd.DataFrame,
    category: str = "Phone cases",
    top_extra: int = 10,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    nlp = _load_spacy()
    lexicon = get_lexicon(category)
    lemma_to_aspect = _build_lemma_to_aspect(nlp, lexicon)

    aspect_mentions: Counter = Counter()
    aspect_positive: Counter = Counter()
    aspect_negative: Counter = Counter()
    aspect_examples: dict[str, dict[str, str]] = defaultdict(lambda: {"pos": "", "neg": ""})
    noun_chunk_counts: Counter = Counter()

    known_lemmas = set()
    for keywords in lexicon.values():
        for kw in keywords:
            known_lemmas.add(kw.lower())
            doc = nlp(kw)
            known_lemmas.add(doc[0].lemma_.lower())

    all_aspects_col: list[list[str]] = []

    for _, row in sentences_df.iterrows():
        sent = row["sentence"]
        label = row["label"]
        doc = nlp(sent)
        matched_aspects: set[str] = set()

        for token in doc:
            lemma = token.lemma_.lower()
            if lemma in lemma_to_aspect:
                matched_aspects.add(lemma_to_aspect[lemma])
            if token.text.lower() in lemma_to_aspect:
                matched_aspects.add(lemma_to_aspect[token.text.lower()])

        for chunk in doc.noun_chunks:
            chunk_text = chunk.root.lemma_.lower()
            if (
                chunk_text not in STOPLIST
                and chunk_text not in known_lemmas
                and len(chunk_text) > 2
                and not chunk.root.is_stop
            ):
                noun_chunk_counts[chunk_text] += 1

        for aspect in matched_aspects:
            aspect_mentions[aspect] += 1
            if label == "POSITIVE":
                aspect_positive[aspect] += 1
                if not aspect_examples[aspect]["pos"]:
                    aspect_examples[aspect]["pos"] = sent
            elif label == "NEGATIVE":
                aspect_negative[aspect] += 1
                if not aspect_examples[aspect]["neg"]:
                    aspect_examples[aspect]["neg"] = sent

        all_aspects_col.append(list(matched_aspects))

    extra_aspects = [
        chunk
        for chunk, _count in noun_chunk_counts.most_common(top_extra + 20)
        if chunk not in STOPLIST and chunk not in known_lemmas
    ][:top_extra]

    for extra in extra_aspects:
        for i, row in sentences_df.iterrows():
            doc = nlp(row["sentence"])
            for token in doc:
                if token.lemma_.lower() == extra:
                    aspect_mentions[extra] += 1
                    if row["label"] == "POSITIVE":
                        aspect_positive[extra] += 1
                        if not aspect_examples[extra]["pos"]:
                            aspect_examples[extra]["pos"] = row["sentence"]
                    elif row["label"] == "NEGATIVE":
                        aspect_negative[extra] += 1
                        if not aspect_examples[extra]["neg"]:
                            aspect_examples[extra]["neg"] = row["sentence"]
                    idx = sentences_df.index.get_loc(i) if hasattr(sentences_df.index, "get_loc") else i
                    if isinstance(idx, int) and idx < len(all_aspects_col):
                        all_aspects_col[idx].append(extra)
                    break

    rows = []
    for aspect in sorted(aspect_mentions, key=aspect_mentions.get, reverse=True):
        total = aspect_mentions[aspect]
        pos = aspect_positive[aspect]
        neg = aspect_negative[aspect]
        neutral = total - pos - neg
        polar = pos + neg
        pct_positive = round(pos / polar * 100, 1) if polar > 0 else 0.0
        net_sentiment = round((pos - neg) / polar, 3) if polar > 0 else 0.0
        rows.append({
            "aspect": aspect,
            "mentions": total,
            "positive": pos,
            "negative": neg,
            "neutral": neutral,
            "pct_positive": pct_positive,
            "net_sentiment": net_sentiment,
        })

    aspects_df = pd.DataFrame(rows)
    sentences_with_aspects = sentences_df.copy()
    sentences_with_aspects["aspects"] = all_aspects_col

    return aspects_df, sentences_with_aspects, dict(aspect_examples)
