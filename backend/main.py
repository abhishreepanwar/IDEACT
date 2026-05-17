"""
main.py
──────────────────────────────────────────────────────────────────────────────
IDEACT Backend — FastAPI Application Entry Point

Start the server:
    uvicorn main:app --reload --host 0.0.0.0 --port 8000

API docs (auto-generated):
    http://localhost:8000/docs      (Swagger UI)
    http://localhost:8000/redoc     (ReDoc)
──────────────────────────────────────────────────────────────────────────────
"""

import os
import sys
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# ── Ensure the backend/ directory is in sys.path ─────────────────────────────
BACKEND_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(BACKEND_DIR))

from model.predict       import load_model, get_model_info
from services.similarity import init_similarity_index, get_dataset_stats
from routes.analyze      import router as analyze_router
from routes.ideas        import router as ideas_router
from routes.roadmap      import router as roadmap_router

# ── Dataset path ──────────────────────────────────────────────────────────────
DATASET_PATH = BACKEND_DIR / "data" / "hackathon_dataset.json"


# ── Application lifespan (startup / shutdown) ─────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Load all heavy artefacts once at startup.
    This prevents re-loading on every request.
    """
    print("\n" + "=" * 60)
    print("  IDEACT Backend — Starting up")
    print("=" * 60)

    # 1. Load the trained ML model
    try:
        load_model()
        print("[Startup] SDG classification model loaded.")
    except FileNotFoundError as e:
        print(f"\n[Startup] ERROR: {e}")
        print("[Startup] Run:  python model/train_model.py  then restart the server.")
        # Allow server to start (health check will report model as not ready)

    # 2. Build the similarity search index
    try:
        if DATASET_PATH.exists():
            init_similarity_index(str(DATASET_PATH))
            print("[Startup] Similarity index built.")
        else:
            print(f"[Startup] WARNING: Dataset not found at {DATASET_PATH}")
    except Exception as e:
        print(f"[Startup] WARNING: Similarity index failed: {e}")

    print("[Startup] Server ready at http://localhost:8000")
    print("[Startup] API docs at   http://localhost:8000/docs\n")

    yield   # ← server runs here

    print("\n[Shutdown] IDEACT Backend shutting down.")


# ── App instance ──────────────────────────────────────────────────────────────
app = FastAPI(
    title       = "IDEACT API",
    description = (
        "Intelligent SDG-Oriented Hackathon Project Advisor.\n\n"
        "Analyse problem statements, predict UN Sustainable Development Goals, "
        "generate project ideas, and build execution roadmaps — all using a "
        "locally trained NLP model, no external AI APIs.\n\n"
        "**Train the model before starting:**\n"
        "```\npython model/train_model.py\n```"
    ),
    version     = "1.0.0",
    lifespan    = lifespan,
    docs_url    = "/docs",
    redoc_url   = "/redoc",
)


# ── CORS ──────────────────────────────────────────────────────────────────────
# Allow the IDEACT frontend (any localhost port) and production origin
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",      # React dev server
        "http://localhost:5173",      # Vite dev server
        "http://localhost:8080",
        "http://127.0.0.1:3000",
        "http://127.0.0.1:5173",
        "https://ideact.in",          # production (update as needed)
        "*",                          # dev convenience — remove in production
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Request timing middleware ─────────────────────────────────────────────────
@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    """Add X-Process-Time header to every response for performance tracking."""
    start = time.time()
    response = await call_next(request)
    process_ms = round((time.time() - start) * 1000, 1)
    response.headers["X-Process-Time"] = f"{process_ms}ms"
    return response


# ── Routers ───────────────────────────────────────────────────────────────────
app.include_router(analyze_router, prefix="/api/v1")
app.include_router(ideas_router,   prefix="/api/v1")
app.include_router(roadmap_router, prefix="/api/v1")


# ── Health & info endpoints ───────────────────────────────────────────────────

@app.get("/", tags=["Meta"], summary="API root")
async def root():
    return {
        "project": "IDEACT",
        "version": "1.0.0",
        "description": "India SDG Hackathon Advisor — Local NLP Backend",
        "docs":    "/docs",
        "health":  "/health",
        "endpoints": {
            "analyze": "POST /api/v1/analyze",
            "ideas":   "POST /api/v1/ideas",
            "roadmap": "POST /api/v1/roadmap",
        }
    }


@app.get("/health", tags=["Meta"], summary="Health check")
async def health():
    """
    Returns the operational status of the API and its components:
      - model: ML model load status and training metrics
      - dataset: similarity index load status and stats
    """
    model_info   = get_model_info()
    dataset_info = get_dataset_stats()

    overall_ok = model_info["loaded"] and dataset_info.get("loaded", False)

    return JSONResponse(
        status_code = 200 if overall_ok else 503,
        content     = {
            "status":  "healthy" if overall_ok else "degraded",
            "model":   model_info,
            "dataset": dataset_info,
        }
    )


@app.get("/api/v1/sdgs", tags=["Reference"], summary="List all 17 SDGs")
async def list_sdgs():
    """Return all 17 UN SDG labels and names for frontend dropdowns."""
    return {
        "sdgs": [
            {"id": i, "label": f"SDG {i}", "name": name}
            for i, name in enumerate([
                "No Poverty", "Zero Hunger", "Good Health and Well-being",
                "Quality Education", "Gender Equality", "Clean Water and Sanitation",
                "Affordable and Clean Energy", "Decent Work and Economic Growth",
                "Industry, Innovation and Infrastructure", "Reduced Inequalities",
                "Sustainable Cities and Communities", "Responsible Consumption and Production",
                "Climate Action", "Life Below Water", "Life on Land",
                "Peace, Justice and Strong Institutions", "Partnerships for the Goals",
            ], start=1)
        ]
    }