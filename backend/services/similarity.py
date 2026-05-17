"""
services/similarity.py
──────────────────────────────────────────────────────────────────────────────
Cosine-similarity search over the hackathon problem dataset.

Flow:
  1. At server startup, load & preprocess all problems from the dataset.
  2. Fit a TF-IDF matrix over all preprocessed problems.
  3. For each incoming query, transform → compute cosine similarity → return top-K.

This module is a singleton: call `init_similarity_index()` once, then
`find_similar_problems()` on every request.
──────────────────────────────────────────────────────────────────────────────
"""

import json
import os
from typing import List, Dict, Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from services.nlp import preprocess

# ── Module-level singletons ──────────────────────────────────────────────────
_vectorizer: TfidfVectorizer | None = None
_tfidf_matrix                       = None      # sparse (n_docs × n_features)
_problems: List[Dict[str, Any]]     = []        # raw dataset records


# ── Initialisation ───────────────────────────────────────────────────────────

def init_similarity_index(dataset_path: str) -> None:
    """
    Build the TF-IDF index from the hackathon dataset.

    Called once at server startup (see main.py lifespan).

    Args:
        dataset_path: Absolute path to hackathon_dataset.json
    """
    global _vectorizer, _tfidf_matrix, _problems

    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    _problems = data.get("problems", [])
    if not _problems:
        raise ValueError("hackathon_dataset.json contains no problems.")

    # Pre-process every problem statement
    cleaned_texts = [preprocess(p["problem_statement"]) for p in _problems]

    # Build TF-IDF matrix  — ngram range (1,2) captures bigrams like 'clean water'
    _vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        max_features=8000,
        min_df=1,               # keep rare domain terms
        max_df=0.90,            # ignore terms in >90% of docs
        sublinear_tf=True,      # log(1+tf) dampening
    )
    _tfidf_matrix = _vectorizer.fit_transform(cleaned_texts)

    print(f"[SimilarityIndex] Indexed {len(_problems)} problems | "
          f"Vocabulary size: {len(_vectorizer.vocabulary_)}")


# ── Query API ────────────────────────────────────────────────────────────────

def find_similar_problems(
    query_text: str,
    top_k: int = 5,
    threshold: float = 0.05,
) -> List[Dict[str, Any]]:
    """
    Find the most similar problems in the dataset for a given query.

    Args:
        query_text: Raw problem statement from the user.
        top_k:      Number of similar problems to return.
        threshold:  Minimum cosine similarity to include a result (avoids noise).

    Returns:
        List of dicts, each with keys:
            - problem_statement  (str)
            - domain             (str)
            - suggested_sdgs     (List[str])
            - project_ideas      (List[str])
            - tech_tags          (List[str])
            - similarity_score   (float, 0-1)
    """
    if _vectorizer is None or _tfidf_matrix is None:
        raise RuntimeError("Similarity index not initialised. Call init_similarity_index() first.")

    # Preprocess and vectorise the query
    cleaned_query = preprocess(query_text)
    if not cleaned_query.strip():
        return []

    query_vec = _vectorizer.transform([cleaned_query])

    # Compute cosine similarity against all indexed documents
    scores = cosine_similarity(query_vec, _tfidf_matrix).flatten()

    # Get top-K indices (descending)
    top_indices = np.argsort(scores)[::-1][:top_k * 2]   # over-fetch, then filter

    results = []
    seen_statements = set()

    for idx in top_indices:
        score = float(scores[idx])
        if score < threshold:
            break
        if len(results) >= top_k:
            break

        problem = _problems[idx]
        stmt = problem["problem_statement"]

        # De-duplicate nearly-identical problem statements
        if stmt in seen_statements:
            continue
        seen_statements.add(stmt)

        results.append({
            "problem_statement": stmt,
            "domain":            problem.get("domain", "general"),
            "suggested_sdgs":    problem.get("suggested_sdgs", []),
            "project_ideas":     problem.get("project_ideas", []),
            "tech_tags":         problem.get("tech_tags", []),
            "similarity_score":  round(score, 4),
        })

    return results


def get_dataset_stats() -> Dict[str, Any]:
    """Return basic stats about the loaded dataset (for /health endpoint)."""
    if not _problems:
        return {"loaded": False}

    domain_counts: Dict[str, int] = {}
    for p in _problems:
        d = p.get("domain", "unknown")
        domain_counts[d] = domain_counts.get(d, 0) + 1

    return {
        "loaded":        True,
        "total_problems": len(_problems),
        "domains":        domain_counts,
        "vocab_size":     len(_vectorizer.vocabulary_) if _vectorizer else 0,
    }