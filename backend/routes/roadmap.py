"""
routes/roadmap.py
──────────────────────────────────────────────────────────────────────────────
POST /roadmap
Generates a week-by-week execution roadmap for a hackathon project.

Domain is inferred from:
  1. The 'domain' field if explicitly provided in the request
  2. The most similar dataset problem
  3. The top predicted SDG
──────────────────────────────────────────────────────────────────────────────
"""

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator
from typing import List, Optional, Dict, Any

from services.nlp        import preprocess
from services.similarity import find_similar_problems
from services.recommender import generate_roadmap
from model.predict       import predict_sdgs, is_loaded

router = APIRouter()


# ── Request / Response schemas ────────────────────────────────────────────────

class RoadmapRequest(BaseModel):
    problem_statement: str = Field(
        ...,
        min_length=10,
        max_length=2000,
        description="The problem statement to build a roadmap for.",
    )

    domain: Optional[str] = Field(
        default=None,
        description="Explicit domain override (e.g. 'healthcare', 'agriculture'). "
                    "If omitted, domain is inferred automatically.",
    )

    duration_weeks: int = Field(
        default=4,
        ge=1,
        le=12,
        description="Roadmap duration in weeks (1–12). Default is 4 (standard hackathon).",
    )

    # ✅ Newly added fields
    tech_stack: Optional[str] = None
    team_size: Optional[str] = None

    @field_validator("problem_statement")
    @classmethod
    def strip_text(cls, v: str) -> str:
        return v.strip()


class WeekPlan(BaseModel):
    week:        int
    phase:       str
    tasks:       List[str]
    deliverable: str


class TeamMember(BaseModel):
    role:           str
    responsibility: str


class RoadmapResponse(BaseModel):
    domain:           str
    sdg_alignment:    List[str]
    total_weeks:      int
    timeline:         str
    team_structure:   List[TeamMember]
    weeks:            List[WeekPlan]
    key_risks:        List[str]
    india_apis_to_use: List[str]
    mvp_definition:   str
    status:           str = "success"


# ── Route ─────────────────────────────────────────────────────────────────────

@router.post(
    "/roadmap",
    response_model=RoadmapResponse,
    summary="Generate a week-by-week project roadmap",
    description=(
        "Rule-based roadmap generator. Infers the project domain from "
        "the problem statement, predicts relevant SDGs, and returns a "
        "structured week-wise execution plan with team, risks, and Indian APIs."
    ),
    tags=["Core"],
)
async def roadmap(body: RoadmapRequest):
    """
    Roadmap generation endpoint.

    Steps:
    1. Preprocess the problem statement
    2. Predict SDGs (to include in the roadmap context)
    3. Similarity search to infer domain if not provided
    4. Generate week-wise roadmap from domain templates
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
        raise HTTPException(status_code=500, detail=f"SDG prediction failed: {str(e)}")

    # ── Step 2: Determine domain ──────────────────────────────────────────
    domain = body.domain  # use explicitly provided domain if given

    if not domain:
        try:
            similar = find_similar_problems(raw_text, top_k=3)
            domain  = similar[0]["domain"] if similar else None
        except Exception:
            similar = []

    if not domain:
        domain = _sdg_to_domain(predicted_sdgs)

    domain = domain.lower().strip()

    # ── Step 3: Generate roadmap ──────────────────────────────────────────
    try:
        roadmap_data = generate_roadmap(
        problem_statement=raw_text,
        domain=domain,
        predicted_sdgs=predicted_sdgs,
        duration_weeks=body.duration_weeks,
        tech_stack=body.tech_stack,
        team_size=body.team_size,
    )
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Roadmap generation failed: {str(e)}")

    # ── Build response ────────────────────────────────────────────────────
    return RoadmapResponse(
        domain            = roadmap_data["domain"],
        sdg_alignment     = roadmap_data["sdg_alignment"],
        total_weeks       = roadmap_data["total_weeks"],
        timeline          = roadmap_data["timeline"],
        team_structure    = [TeamMember(**m) for m in roadmap_data["team_structure"]],
        weeks             = [WeekPlan(**w) for w in roadmap_data["weeks"]],
        key_risks         = roadmap_data["key_risks"],
        india_apis_to_use = roadmap_data["india_apis_to_use"],
        mvp_definition    = roadmap_data["mvp_definition"],
    )


# ── Helpers ───────────────────────────────────────────────────────────────────

def _sdg_to_domain(predicted_sdgs: list) -> str:
    """Map the top predicted SDG to a project domain."""
    _MAP = {
        "SDG 1": "governance", "SDG 2": "agriculture", "SDG 3": "healthcare",
        "SDG 4": "education",  "SDG 5": "safety",      "SDG 6": "water",
        "SDG 7": "energy",     "SDG 8": "fintech",     "SDG 9": "technology",
        "SDG 10": "governance","SDG 11": "urban",      "SDG 12": "environment",
        "SDG 13": "environment","SDG 14":"environment", "SDG 15": "environment",
        "SDG 16": "governance","SDG 17": "governance",
    }
    if predicted_sdgs:
        return _MAP.get(predicted_sdgs[0].get("sdg", ""), "general")
    return "general"