"""
model/train_model.py
──────────────────────────────────────────────────────────────────────────────
Train and save the SDG classification model.

Pipeline:
  1. Load hackathon_dataset.json
  2. Preprocess each problem statement
  3. Build a multi-label target matrix (one column per SDG 1–17)
  4. TF-IDF vectorise the cleaned text
  5. Train a Logistic Regression classifier (OneVsRest multi-label strategy)
  6. Save: vectorizer.pkl, model.pkl, label_binarizer.pkl, metrics.json

Run once before starting the server:
    python model/train_model.py
──────────────────────────────────────────────────────────────────────────────
"""

import json
import os
import sys
import pickle
import time
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    classification_report, hamming_loss, f1_score
)

# ── Path setup ───────────────────────────────────────────────────────────────
# Resolve project root regardless of where the script is run from
HERE       = Path(__file__).resolve().parent          # backend/model/
BACKEND    = HERE.parent                               # backend/
DATA_DIR   = BACKEND / "data"
MODEL_DIR  = HERE                                     # save artefacts here

# Ensure we can import our own services
sys.path.insert(0, str(BACKEND))
from services.nlp import preprocess

# ── Config ───────────────────────────────────────────────────────────────────
DATASET_PATH = DATA_DIR / "hackathon_dataset.json"
VECTORIZER_PATH = MODEL_DIR / "vectorizer.pkl"
MODEL_PATH      = MODEL_DIR / "model.pkl"
MLB_PATH        = MODEL_DIR / "label_binarizer.pkl"
METRICS_PATH    = MODEL_DIR / "metrics.json"

# All 17 SDG labels — index order matters for the binarizer
ALL_SDGS = [f"SDG {i}" for i in range(1, 18)]


# ── Data loading & preprocessing ─────────────────────────────────────────────

def load_and_preprocess(dataset_path: Path):
    """
    Load problems from JSON, preprocess text, and build multi-label targets.

    Returns:
        texts:  List[str]   — cleaned problem statements
        labels: List[List[str]] — list of SDG lists per problem
    """
    print(f"[Train] Loading dataset from {dataset_path} ...")
    with open(dataset_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    problems = data.get("problems", [])
    if not problems:
        raise ValueError("Dataset is empty!")

    print(f"[Train] Found {len(problems)} problems. Preprocessing ...")
    t0 = time.time()

    texts  = []
    labels = []

    for p in problems:
        stmt  = p.get("problem_statement", "")
        sdgs  = p.get("suggested_sdgs", [])

        cleaned = preprocess(stmt)
        if not cleaned.strip():
            continue   # skip empty after preprocessing

        # Normalise SDG labels to "SDG N" format
        norm_sdgs = []
        for s in sdgs:
            # Handle both "SDG 2" and "2" formats
            s = str(s).strip()
            if not s.startswith("SDG"):
                s = f"SDG {s}"
            if s in ALL_SDGS:
                norm_sdgs.append(s)

        if norm_sdgs:  # only include problems that have at least one valid SDG
            texts.append(cleaned)
            labels.append(norm_sdgs)

    elapsed = time.time() - t0
    print(f"[Train] Preprocessed {len(texts)} valid samples in {elapsed:.1f}s")
    return texts, labels


# ── Training ──────────────────────────────────────────────────────────────────

def train(texts, labels):
    """
    Train TF-IDF + OneVsRest LogisticRegression pipeline.

    Returns:
        vectorizer, classifier, label_binarizer, metrics dict
    """
    print("[Train] Binarizing labels ...")
    mlb = MultiLabelBinarizer(classes=ALL_SDGS)
    Y   = mlb.fit_transform(labels)

    print(f"[Train] Label matrix shape: {Y.shape}")
    print(f"[Train] SDGs present: {list(mlb.classes_)}")

    # ── TF-IDF ───────────────────────────────────────────────────────────
    print("[Train] Fitting TF-IDF vectorizer ...")
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),     # unigrams + bigrams for compound concepts
        max_features=10_000,
        min_df=1,
        max_df=0.85,
        sublinear_tf=True,      # log-TF dampening
    )
    X = vectorizer.fit_transform(texts)
    print(f"[Train] TF-IDF matrix shape: {X.shape}")

    # ── Train / Test split ────────────────────────────────────────────────
    X_train, X_test, Y_train, Y_test = train_test_split(
        X, Y, test_size=0.15, random_state=42
    )
    print(f"[Train] Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

    # ── Model ─────────────────────────────────────────────────────────────
    print("[Train] Training OneVsRest LogisticRegression ...")
    t0 = time.time()

    base_clf = LogisticRegression(
        C=1.0,
        solver="lbfgs",
        max_iter=1000,
        class_weight="balanced",   # handles imbalanced SDG labels
        random_state=42,
    )
    clf = OneVsRestClassifier(base_clf, n_jobs=-1)
    clf.fit(X_train, Y_train)

    elapsed = time.time() - t0
    print(f"[Train] Training complete in {elapsed:.1f}s")

    # ── Evaluation ───────────────────────────────────────────────────────
    print("[Train] Evaluating ...")
    Y_pred = clf.predict(X_test)

    hl  = hamming_loss(Y_test, Y_pred)
    f1m = f1_score(Y_test, Y_pred, average="macro",   zero_division=0)
    f1w = f1_score(Y_test, Y_pred, average="weighted", zero_division=0)

    print(f"  Hamming Loss   : {hl:.4f}  (lower is better)")
    print(f"  F1 Macro       : {f1m:.4f}")
    print(f"  F1 Weighted    : {f1w:.4f}")

    # Per-SDG report
    print("\n[Train] Per-SDG Classification Report:")
    report = classification_report(
        Y_test, Y_pred,
        target_names=list(mlb.classes_),
        zero_division=0
    )
    print(report)

    metrics = {
        "hamming_loss":   round(hl, 4),
        "f1_macro":       round(f1m, 4),
        "f1_weighted":    round(f1w, 4),
        "train_samples":  int(X_train.shape[0]),
        "test_samples":   int(X_test.shape[0]),
        "n_features":     int(X.shape[1]),
        "n_sdg_labels":   int(Y.shape[1]),
    }

    return vectorizer, clf, mlb, metrics


# ── Save artefacts ────────────────────────────────────────────────────────────

def save_artefacts(vectorizer, clf, mlb, metrics):
    """Pickle all trained artefacts for use at server startup."""
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    with open(VECTORIZER_PATH, "wb") as f:
        pickle.dump(vectorizer, f)
    print(f"[Train] Saved vectorizer → {VECTORIZER_PATH}")

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(clf, f)
    print(f"[Train] Saved model       → {MODEL_PATH}")

    with open(MLB_PATH, "wb") as f:
        pickle.dump(mlb, f)
    print(f"[Train] Saved binarizer   → {MLB_PATH}")

    with open(METRICS_PATH, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"[Train] Saved metrics     → {METRICS_PATH}")


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 60)
    print("  IDEACT — SDG Classification Model Training")
    print("=" * 60)

    texts, labels = load_and_preprocess(DATASET_PATH)
    vectorizer, clf, mlb, metrics = train(texts, labels)
    save_artefacts(vectorizer, clf, mlb, metrics)

    print("\n" + "=" * 60)
    print("  Training complete! Artefacts saved to model/")
    print("  Start the server with:  uvicorn main:app --reload")
    print("=" * 60)