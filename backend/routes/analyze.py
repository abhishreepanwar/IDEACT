"""
routes/analyze.py
──────────────────────────────────────────────────────────────────────────────
POST /analyze
Accepts a raw problem statement and returns:
  - cleaned_text   : preprocessed version
  - keywords       : top extracted keywords
  - predicted_sdgs : list of SDG predictions with scores
  - domain         : inferred domain
  - similar_count  : how many similar problems found in dataset
──────────────────────────────────────────────────────────────────────────────
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator

from services.nlp        import preprocess, extract_keywords
from services.similarity import find_similar_problems
from model.predict       import predict_sdgs, is_loaded

router = APIRouter()


# ── Request / Response schemas ────────────────────────────────────────────────

class AnalyzeRequest(BaseModel):
    problem_statement: str = Field(
        ...,
        min_length=10,
        max_length=2000,
        description="The hackathon problem statement to analyse.",
        examples=["Farmers in UP cannot access real-time mandi prices, causing 30% crop loss."]
    )

    @field_validator("problem_statement")
    @classmethod
    def strip_whitespace(cls, v: str) -> str:
        return v.strip()


class SDGPrediction(BaseModel):
    sdg:   str
    name:  str
    score: float


class AnalyzeResponse(BaseModel):
    cleaned_text:   str
    keywords:       list[str]
    predicted_sdgs: list[SDGPrediction]
    domain:         str
    similar_count:  int
    status:         str = "success"


# ── Route ─────────────────────────────────────────────────────────────────────

@router.post(
    "/analyze",
    response_model=AnalyzeResponse,
    summary="Analyse a problem statement",
    description="Preprocess text, extract keywords, and predict relevant SDGs using the trained model.",
    tags=["Core"],
)
async def analyze(body: AnalyzeRequest):
    """
    Core NLP analysis endpoint.

    1. Preprocess the raw problem statement (lowercase → stopword removal → lemmatize)
    2. Extract top keywords
    3. Run SDG classification via the trained Logistic Regression model
    4. Query similarity index to count matching problems
    5. Infer domain from the most similar dataset problem

    Returns structured analysis ready to display in the frontend.
    """
    if not is_loaded():
        raise HTTPException(
            status_code=503,
            detail="Model not ready. Please train the model first: python model/train_model.py"
        )

    raw_text = body.problem_statement

    # Step 1 — Preprocess
    cleaned = preprocess(raw_text)
    if not cleaned.strip():
        raise HTTPException(
            status_code=422,
            detail="Problem statement is too short or contains only stopwords. Please provide more detail."
        )

    # Step 2 — Keywords
    keywords = extract_keywords(raw_text, top_n=10)

    # Step 3 — Predict SDGs
    try:
        predicted = predict_sdgs(cleaned, top_k=3, threshold=0.12)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Model prediction error: {str(e)}")

    # Step 4 — Similarity search (lightweight — for domain inference + count)
    try:
        similar = find_similar_problems(raw_text, top_k=5)
    except Exception as e:
        similar = []   # non-fatal: similarity is optional at this endpoint

    # Step 5 — Infer domain
    domain = similar[0]["domain"] if similar else _infer_domain_from_sdgs(predicted)

    return AnalyzeResponse(
        cleaned_text   = cleaned,
        keywords       = keywords,
        predicted_sdgs = [SDGPrediction(**s) for s in predicted],
        domain         = domain,
        similar_count  = len(similar),
    )


# ── Helpers ───────────────────────────────────────────────────────────────────

def _infer_domain_from_sdgs(predicted_sdgs: list) -> str:
    """Fallback domain inference from the top predicted SDG number."""
    SDG_DOMAIN_MAP = {
        "SDG 1": "governance",  "SDG 2": "agriculture", "SDG 3": "healthcare",
        "SDG 4": "education",   "SDG 5": "safety",       "SDG 6": "water",
        "SDG 7": "energy",      "SDG 8": "fintech",      "SDG 9": "technology",
        "SDG 10": "social",     "SDG 11": "urban",       "SDG 12": "environment",
        "SDG 13": "environment","SDG 14": "environment", "SDG 15": "environment",
        "SDG 16": "governance", "SDG 17": "governance",
    }
    if predicted_sdgs:
        top_sdg = predicted_sdgs[0].get("sdg", "")
        return SDG_DOMAIN_MAP.get(top_sdg, "general")
    return "general"