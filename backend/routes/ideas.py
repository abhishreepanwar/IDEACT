"""
routes/ideas.py
──────────────────────────────────────────────────────────────────────────────
POST /ideas
Accepts a problem statement and returns structured project ideas synthesised
from:
  - Similar problems in the dataset (cosine similarity)
  - SDG predictions from the ML model
  - Domain-specific feature and tech-stack templates
──────────────────────────────────────────────────────────────────────────────
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator
from typing import List, Optional

from services.nlp        import preprocess, extract_keywords
from services.similarity import find_similar_problems
from services.recommender import generate_ideas
from model.predict       import predict_sdgs, is_loaded

router = APIRouter()


# ── Request / Response schemas ────────────────────────────────────────────────

class IdeasRequest(BaseModel):
    problem_statement: str = Field(
        ...,
        min_length=10,
        max_length=2000,
        description="Raw problem statement for which to generate project ideas.",
    )
    top_n: int = Field(
        default=3,
        ge=1,
        le=5,
        description="Number of ideas to generate (1–5).",
    )

    @field_validator("problem_statement")
    @classmethod
    def strip_text(cls, v: str) -> str:
        return v.strip()


class ProjectIdea(BaseModel):
    title:             str
    description:       str
    features:          List[str]
    tech_stack:        List[str]
    sdg_alignment:     List[str]
    india_scheme_fit:  List[str]
    hackathon_fit:     str
    complexity:        str


class SimilarProblem(BaseModel):
    problem_statement: str
    domain:            str
    suggested_sdgs:    List[str]
    similarity_score:  float


class IdeasResponse(BaseModel):
    ideas:            List[ProjectIdea]
    similar_problems: List[SimilarProblem]
    domain:           str
    top_sdgs:         List[str]
    keywords:         List[str]
    status:           str = "success"


# ── Route ─────────────────────────────────────────────────────────────────────

@router.post(
    "/ideas",
    response_model=IdeasResponse,
    summary="Generate project ideas for a problem statement",
    description=(
        "Uses cosine similarity to find related problems in the hackathon dataset, "
        "then synthesises structured project ideas with features, tech stack, "
        "and SDG alignment."
    ),
    tags=["Core"],
)
async def ideas(body: IdeasRequest):
    """
    Idea generation endpoint.

    Pipeline:
    1. Preprocess the input
    2. Predict SDGs using the trained classifier
    3. Find top-5 similar problems via TF-IDF cosine similarity
    4. Generate structured ideas using domain templates + dataset seeds
    """
    if not is_loaded():
        raise HTTPException(
            status_code=503,
            detail="Model not ready. Please run: python model/train_model.py"
        )

    raw_text = body.problem_statement
    cleaned  = preprocess(raw_text)

    if not cleaned.strip():
        raise HTTPException(
            status_code=422,
            detail="Problem statement is too short after preprocessing."
        )

    # ── Step 1: Predict SDGs ──────────────────────────────────────────────
    try:
        predicted_sdgs = predict_sdgs(cleaned, top_k=3, threshold=0.12)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"SDG prediction error: {str(e)}")

    # ── Step 2: Find similar problems ─────────────────────────────────────
    try:
        similar = find_similar_problems(raw_text, top_k=5, threshold=0.05)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Similarity search error: {str(e)}")

    # ── Step 3: Infer domain ──────────────────────────────────────────────
    domain = similar[0]["domain"] if similar else "general"

    # ── Step 4: Generate ideas ────────────────────────────────────────────
    try:
        raw_ideas = generate_ideas(
            problem_statement=raw_text,
            predicted_sdgs=predicted_sdgs,
            similar_problems=similar,
            top_n=body.top_n,
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Idea generation error: {str(e)}")

    # ── Format keywords ───────────────────────────────────────────────────
    keywords = extract_keywords(raw_text, top_n=8)

    # ── Build response ────────────────────────────────────────────────────
    return IdeasResponse(
        ideas=[ProjectIdea(**idea) for idea in raw_ideas],
        similar_problems=[
            SimilarProblem(
                problem_statement=sp["problem_statement"],
                domain=sp["domain"],
                suggested_sdgs=sp["suggested_sdgs"],
                similarity_score=sp["similarity_score"],
            )
            for sp in similar
        ],
        domain   = domain,
        top_sdgs = [s["sdg"] for s in predicted_sdgs],
        keywords = keywords,
    )