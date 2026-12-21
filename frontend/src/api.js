// Thin client for the IDEACT FastAPI backend.
const BASE = import.meta.env.VITE_API_BASE || "";

async function post(path, body) {
  const res = await fetch(`${BASE}${path}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    let detail = `Request failed (${res.status})`;
    try {
      const data = await res.json();
      if (data.detail) detail = data.detail;
    } catch {
      /* keep the status message */
    }
    throw new Error(detail);
  }
  return res.json();
}

export function checkHealth() {
  return fetch(`${BASE}/health`).then((r) => r.json());
}

export const analyze = (problem_statement) =>
  post("/api/v1/analyze", { problem_statement });

export const generateIdeas = (problem_statement, top_n = 3) =>
  post("/api/v1/ideas", { problem_statement, top_n });

export const buildRoadmap = (problem_statement, duration_weeks = 4, domain = null) =>
  post("/api/v1/roadmap", { problem_statement, duration_weeks, domain });
