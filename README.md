# IDEACT

Describe a problem statement in plain English. IDEACT maps it to the UN Sustainable Development Goals it touches, suggests hackathon-ready project ideas, and lays out a week-by-week execution plan.

Built for the India SDG hackathon context: the classifier is trained on India-focused problem statements, and the roadmap templates point at Indian government APIs and schemes.

**Stack:** FastAPI + scikit-learn backend, React (Vite) frontend.

**Build note.** The FastAPI service, its routes, the SDG model and the dataset are the existing backend. The React frontend in `frontend/` was built in December 2026 against that API, replacing an earlier single-file HTML page that is kept in the git history.

## How it works

1. **Preprocess** the problem statement (lowercase, stopwords, lemmatisation with NLTK).
2. **Classify** it against the 17 SDGs with TF-IDF features and a one-vs-rest logistic regression model trained on 510 labelled India-focused problem statements.
3. **Retrieve** the most similar problems from the same dataset with cosine similarity, which also infers the project domain.
4. **Generate** ideas and a week-wise roadmap from domain templates, seeded by the predicted SDGs and the retrieved problems.

Everything runs locally. There are no external AI API calls and no API keys.

## Results

The classifier is evaluated on a held-out split of the problem-statement dataset:

| Metric | Value |
|---|---|
| Hamming loss | 0.000 |
| Macro F1 | 0.941 |
| Weighted F1 | 1.000 |
| Train / test samples | 433 / 77 |
| Features (TF-IDF) | 884 |

These are multi-label metrics over 17 SDG classes; the full report is written to `backend/model/metrics.json` by `train_model.py`.

## Quick start

### 1. Backend

```bash
cd backend
python -m venv .venv && source .venv/bin/activate
pip install -r ../requirements.txt

# Train the SDG model (writes model/*.pkl, takes a few seconds)
python model/train_model.py

# Serve the API
uvicorn main:app --reload --port 8000
```

The trained artefacts are committed, so a fresh clone can skip `train_model.py` and go straight to `uvicorn`. Run it anyway if you want to see the training metrics.

API docs: http://localhost:8000/docs

| Endpoint | Method | Purpose |
|---|---|---|
| `/health` | GET | model and dataset status |
| `/api/v1/sdgs` | GET | all 17 SDGs with names and descriptions |
| `/api/v1/analyze` | POST | preprocess, extract keywords, predict SDGs, count similar problems |
| `/api/v1/ideas` | POST | structured project ideas with features, tech stack and SDG alignment |
| `/api/v1/roadmap` | POST | week-by-week execution plan with team, risks and MVP definition |

### 2. Frontend

```bash
cd frontend
npm install
npm run dev      # http://localhost:5173, proxies /api to the backend on :8000
```

For a production build: `npm run build`, then serve `frontend/dist` behind the same origin as the API (or set `VITE_API_BASE` to the API URL at build time).

## Project layout

```
backend/
  main.py              FastAPI app, CORS, routers under /api/v1
  routes/              analyze, ideas, roadmap endpoints with pydantic schemas
  services/            NLP preprocessing, similarity index, idea and roadmap templates
  model/               train_model.py, predict.py, trained artefacts, metrics
  data/                hackathon dataset and SDG knowledge base
frontend/
  src/App.jsx          single-page UI: problem input, SDG analysis, ideas, roadmap
  src/api.js           typed calls to the FastAPI endpoints
  src/styles.css       dark theme
  vite.config.js       dev proxy to the backend
```

The previous single-file HTML frontend has been replaced by the React app in `frontend/`.

## Limitations

- The SDG classifier is trained on 510 problem statements, so it is a hackathon-scale model: it generalises to similar India-focused civic problems, not to arbitrary text.
- Idea and roadmap content comes from curated domain templates. They are structured starting points, not generated prose.
- Domain inference falls back to the top predicted SDG when no similar problem is found.
