"""
model/predict.py
──────────────────────────────────────────────────────────────────────────────
Load saved artefacts and expose a prediction function.

Called by routes at request time — never retrained here.

Artefact loading happens once at server startup via `load_model()`.
──────────────────────────────────────────────────────────────────────────────
"""

import pickle
import json
import os
from pathlib import Path
from typing import List, Dict, Any, Optional

import numpy as np

# ── Path constants ────────────────────────────────────────────────────────────
HERE            = Path(__file__).resolve().parent
VECTORIZER_PATH = HERE / "vectorizer.pkl"
MODEL_PATH      = HERE / "model.pkl"
MLB_PATH        = HERE / "label_binarizer.pkl"
METRICS_PATH    = HERE / "metrics.json"

# ── Singletons (populated by load_model) ─────────────────────────────────────
_vectorizer  = None
_clf         = None
_mlb         = None
_model_meta: Dict[str, Any] = {}


# ── Initialisation ────────────────────────────────────────────────────────────

def load_model() -> None:
    """
    Load all serialised artefacts into module-level singletons.

    Must be called once at server startup (main.py lifespan).
    Raises FileNotFoundError if artefacts are missing — run train_model.py first.
    """
    global _vectorizer, _clf, _mlb, _model_meta

    missing = [
        p for p in [VECTORIZER_PATH, MODEL_PATH, MLB_PATH]
        if not p.exists()
    ]
    if missing:
        raise FileNotFoundError(
            f"Model artefacts not found: {missing}\n"
            f"Please run:  python model/train_model.py"
        )

    print("[Model] Loading artefacts ...")

    with open(VECTORIZER_PATH, "rb") as f:
        _vectorizer = pickle.load(f)

    with open(MODEL_PATH, "rb") as f:
        _clf = pickle.load(f)

    with open(MLB_PATH, "rb") as f:
        _mlb = pickle.load(f)

    # Load training metrics for the /health endpoint
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r") as f:
            _model_meta = json.load(f)

    print(f"[Model] Loaded | Classes: {list(_mlb.classes_)} | "
          f"Features: {len(_vectorizer.vocabulary_)}")


def is_loaded() -> bool:
    """Return True if the model is ready to serve predictions."""
    return all(x is not None for x in [_vectorizer, _clf, _mlb])


# ── Prediction ────────────────────────────────────────────────────────────────

def predict_sdgs(
    cleaned_text: str,
    top_k: int = 3,
    threshold: float = 0.15,
) -> List[Dict[str, Any]]:
    """
    Predict the top SDGs for a pre-processed problem statement.

    Args:
        cleaned_text: Output of services.nlp.preprocess()
        top_k:        Maximum SDGs to return.
        threshold:    Minimum probability to include an SDG.

    Returns:
        List of dicts ordered by score descending:
            [{"sdg": "SDG 2", "name": "Zero Hunger", "score": 0.87}, ...]
    """
    if not is_loaded():
        raise RuntimeError("Model not loaded. Call load_model() at startup.")

    if not cleaned_text.strip():
        return []

    # ── Vectorise ─────────────────────────────────────────────────────────
    X = _vectorizer.transform([cleaned_text])

    # ── Get probability scores per SDG ────────────────────────────────────
    # predict_proba returns (n_samples, n_classes) — for OneVsRest each
    # estimator returns [prob_negative, prob_positive], we want the latter.
    raw_proba = _clf.predict_proba(X)          # shape: (1, n_classes) matrix
    scores    = raw_proba[0]                    # flatten to 1-D

    # ── Rank SDGs by score ────────────────────────────────────────────────
    sdg_classes = list(_mlb.classes_)          # ["SDG 1", "SDG 2", ...]
    ranked = sorted(
        enumerate(scores),
        key=lambda x: x[1],
        reverse=True
    )

    results = []
    for idx, score in ranked:
        if len(results) >= top_k:
            break
        if float(score) < threshold:
            break    # remaining will be lower (list is sorted)

        sdg_label = sdg_classes[idx]
        results.append({
            "sdg":   sdg_label,
            "name":  _SDG_NAMES.get(sdg_label, "Unknown"),
            "score": round(float(score), 4),
        })

    # Guarantee at least one result even if all fall below threshold
    if not results and ranked:
        idx, score = ranked[0]
        sdg_label = sdg_classes[idx]
        results.append({
            "sdg":   sdg_label,
            "name":  _SDG_NAMES.get(sdg_label, "Unknown"),
            "score": round(float(score), 4),
        })

    return results


def get_model_info() -> Dict[str, Any]:
    """Return metadata about the loaded model (used by /health endpoint)."""
    return {
        "loaded":         is_loaded(),
        "n_classes":      len(list(_mlb.classes_)) if _mlb else 0,
        "n_features":     len(_vectorizer.vocabulary_) if _vectorizer else 0,
        "training_metrics": _model_meta,
    }


# ── SDG name lookup ───────────────────────────────────────────────────────────
_SDG_NAMES = {
    "SDG 1":  "No Poverty",
    "SDG 2":  "Zero Hunger",
    "SDG 3":  "Good Health and Well-being",
    "SDG 4":  "Quality Education",
    "SDG 5":  "Gender Equality",
    "SDG 6":  "Clean Water and Sanitation",
    "SDG 7":  "Affordable and Clean Energy",
    "SDG 8":  "Decent Work and Economic Growth",
    "SDG 9":  "Industry, Innovation and Infrastructure",
    "SDG 10": "Reduced Inequalities",
    "SDG 11": "Sustainable Cities and Communities",
    "SDG 12": "Responsible Consumption and Production",
    "SDG 13": "Climate Action",
    "SDG 14": "Life Below Water",
    "SDG 15": "Life on Land",
    "SDG 16": "Peace, Justice and Strong Institutions",
    "SDG 17": "Partnerships for the Goals",
}