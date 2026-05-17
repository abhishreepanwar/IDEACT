"""
services/nlp.py
──────────────────────────────────────────────────────────────────────────────
NLP preprocessing pipeline for IDEACT backend.
Handles: lowercase → punctuation removal → tokenization → stopword removal
         → lemmatization → keyword extraction.
Works fully offline — no internet required.
──────────────────────────────────────────────────────────────────────────────
"""

import re
import string
from typing import List

# ── NLTK with graceful offline fallback ──────────────────────────────────────
_nltk_available = False
_lemmatizer     = None
_nltk_stops: set = set()

try:
    import nltk
    for _pkg, _path in [("punkt","tokenizers/punkt"), ("punkt_tab","tokenizers/punkt_tab"),
                         ("stopwords","corpora/stopwords"), ("wordnet","corpora/wordnet"),
                         ("omw-1.4","corpora/omw-1.4")]:
        try:
            nltk.data.find(_path)
        except LookupError:
            try:
                nltk.download(_pkg, quiet=True)
            except Exception:
                pass
    from nltk.corpus import stopwords as _nltk_sw
    from nltk.stem import WordNetLemmatizer
    _lemmatizer    = WordNetLemmatizer()
    _nltk_stops    = set(_nltk_sw.words("english"))
    _nltk_available = True
except Exception:
    pass


# ── Built-in English stopwords (always present) ───────────────────────────────
_BUILTIN_STOPWORDS = {
    "i","me","my","we","our","you","your","he","him","his","she","her","it","its",
    "they","them","their","what","which","who","this","that","these","those","am",
    "is","are","was","were","be","been","being","have","has","had","do","does","did",
    "a","an","the","and","but","if","or","because","as","until","while","of","at",
    "by","for","with","about","against","between","into","through","during","before",
    "after","above","below","to","from","up","down","in","out","on","off","over",
    "under","again","then","here","there","when","where","why","how","all","both",
    "each","few","more","most","other","some","such","no","nor","not","only","own",
    "same","so","than","too","very","can","will","just","should","now","across",
    "using","use","like","make","need","build","create","develop","provide","system",
    "platform","solution","project","india","indian","also","able","due","per","etc",
    "would","could","one","two","many","much","get","give","take","still","new",
    "year","state","district","village","area","region","people","person","lack",
}

# ── Merge all stop-word sources ───────────────────────────────────────────────
_stop_words = _nltk_stops | _BUILTIN_STOPWORDS

# ── High-signal domain terms that must never be dropped ──────────────────────
_PROTECTED_TERMS = {
    "ai","ml","iot","api","nlp","gps","sms","ussd",
    "blockchain","solar","upi","asha","sdg",
}


# ── Internal helpers ──────────────────────────────────────────────────────────

def _tokenize(text: str) -> List[str]:
    """Tokenize with NLTK if available, else use regex split."""
    if _nltk_available:
        try:
            from nltk.tokenize import word_tokenize
            return word_tokenize(text)
        except Exception:
            pass
    return re.findall(r"[a-zA-Z0-9]+(?:-[a-zA-Z0-9]+)*", text)


def _lemmatize(word: str) -> str:
    """Lemmatize with NLTK WordNet if available, else simple suffix stripping."""
    if _lemmatizer is not None:
        try:
            lemma = _lemmatizer.lemmatize(word, pos="v")
            return _lemmatizer.lemmatize(lemma, pos="n")
        except Exception:
            pass
    # Minimal rule-based fallback
    for suffix in ("ing","tion","tions","ness","ment","ers","ies","ed","es","s"):
        if word.endswith(suffix) and len(word) > len(suffix) + 2:
            return word[: -len(suffix)]
    return word


# ── Public API ────────────────────────────────────────────────────────────────

def preprocess(text: str) -> str:
    """
    Full preprocessing pipeline.

    Steps:
    1. Lowercase
    2. Remove URLs
    3. Remove standalone numbers
    4. Remove punctuation (keeping hyphens inside words)
    5. Tokenize (NLTK or regex)
    6. Remove stopwords
    7. Lemmatize
    """
    if not text or not isinstance(text, str):
        return ""

    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\b\d+\b", " ", text)
    # Remove punctuation except internal hyphens
    punc_no_hyphen = string.punctuation.replace("-", "")
    text = text.translate(str.maketrans(punc_no_hyphen, " " * len(punc_no_hyphen)))
    text = re.sub(r"(?<!\w)-|-(?!\w)", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    tokens = _tokenize(text)

    cleaned_tokens = []
    for tok in tokens:
        if tok in _PROTECTED_TERMS:
            cleaned_tokens.append(tok)
        elif tok not in _stop_words and len(tok) > 2:
            cleaned_tokens.append(_lemmatize(tok))

    return " ".join(cleaned_tokens)


def extract_keywords(text: str, top_n: int = 10) -> List[str]:
    """
    Extract top keywords by term frequency from a raw text string.
    """
    cleaned = preprocess(text)
    if not cleaned:
        return []
    freq: dict = {}
    for tok in cleaned.split():
        freq[tok] = freq.get(tok, 0) + 1
    ranked = sorted(freq.items(), key=lambda x: (-x[1], x[0]))
    return [word for word, _ in ranked[:top_n]]


def tokenize_raw(text: str) -> List[str]:
    """Tokenize without stopword removal (for display purposes)."""
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\s]", " ", text)
    return [t for t in text.split() if len(t) > 1]