import { useCallback, useEffect, useState } from "react";
import { analyze, buildRoadmap, checkHealth, generateIdeas } from "./api";

const EXAMPLE =
  "Farmers in Uttar Pradesh cannot access real-time mandi prices, so they sell below market rate and lose up to 30% of their crop income.";

function StatusPill({ status }) {
  const label = { checking: "checking API", online: "API online", offline: "API offline" }[status];
  return <span className={`pill pill-${status}`}>{label}</span>;
}

function Chip({ children, tone = "green" }) {
  return <span className={`chip chip-${tone}`}>{children}</span>;
}

function AnalysisCard({ data }) {
  if (!data) return null;
  return (
    <section className="card">
      <header className="card-head">
        <h2>SDG analysis</h2>
        <Chip tone="blue">{data.domain}</Chip>
      </header>
      <p className="muted">
        {data.similar_count} similar problem{data.similar_count === 1 ? "" : "s"} found in the dataset
      </p>
      <div className="sdg-list">
        {data.predicted_sdgs.map((s) => (
          <div className="sdg" key={s.sdg}>
            <div className="sdg-top">
              <strong>{s.sdg}</strong>
              <span className="muted">{s.name}</span>
              <span className="score">{(s.score * 100).toFixed(1)}%</span>
            </div>
            <div className="bar">
              <div className="bar-fill" style={{ width: `${Math.max(4, s.score * 100)}%` }} />
            </div>
          </div>
        ))}
      </div>
      <div className="chips">
        {data.keywords.map((k) => (
          <Chip key={k} tone="grey">{k}</Chip>
        ))}
      </div>
    </section>
  );
}

function IdeasCard({ data }) {
  if (!data) return null;
  return (
    <section className="card">
      <header className="card-head">
        <h2>Project ideas</h2>
        <Chip tone="amber">{data.domain}</Chip>
      </header>
      {data.ideas.map((idea) => (
        <article className="idea" key={idea.title}>
          <h3>{idea.title}</h3>
          <p>{idea.description}</p>
          <div className="chips">
            {idea.tech_stack.map((t) => (
              <Chip key={t} tone="blue">{t}</Chip>
            ))}
            {idea.sdg_alignment.map((s) => (
              <Chip key={s}>{s}</Chip>
            ))}
          </div>
          <ul className="features">
            {idea.features.map((f) => (
              <li key={f}>{f}</li>
            ))}
          </ul>
          <p className="muted small">
            {idea.complexity} complexity · {idea.hackathon_fit}
          </p>
        </article>
      ))}
    </section>
  );
}

function RoadmapCard({ data }) {
  if (!data) return null;
  return (
    <section className="card">
      <header className="card-head">
        <h2>Execution roadmap</h2>
        <Chip tone="amber">{data.total_weeks} weeks</Chip>
      </header>
      <p className="muted">{data.timeline}</p>
      <ol className="weeks">
        {data.weeks.map((w) => (
          <li key={w.week}>
            <div className="week-head">
              <strong>Week {w.week}</strong>
              <span>{w.phase}</span>
            </div>
            <ul>
              {w.tasks.map((t) => (
                <li key={t}>{t}</li>
              ))}
            </ul>
            <p className="muted small">Deliverable: {w.deliverable}</p>
          </li>
        ))}
      </ol>
      <div className="split">
        <div>
          <h4>Team</h4>
          <ul className="plain">
            {data.team_structure.map((m) => (
              <li key={m.role}>
                <strong>{m.role}</strong>: {m.responsibility}
              </li>
            ))}
          </ul>
        </div>
        <div>
          <h4>Risks</h4>
          <ul className="plain">
            {data.key_risks.map((r) => (
              <li key={r}>{r}</li>
            ))}
          </ul>
        </div>
      </div>
      <h4>MVP</h4>
      <p>{data.mvp_definition}</p>
    </section>
  );
}

export default function App() {
  const [text, setText] = useState("");
  const [status, setStatus] = useState("checking");
  const [busy, setBusy] = useState(false);
  const [analysis, setAnalysis] = useState(null);
  const [ideas, setIdeas] = useState(null);
  const [roadmap, setRoadmap] = useState(null);
  const [error, setError] = useState(null);

  useEffect(() => {
    checkHealth()
      .then(() => setStatus("online"))
      .catch(() => setStatus("offline"));
  }, []);

  const run = useCallback(async (problem) => {
    if (!problem.trim()) {
      setError("Describe the problem first.");
      return;
    }
    setBusy(true);
    setError(null);
    setAnalysis(null);
    setIdeas(null);
    setRoadmap(null);
    try {
      const [a, i, r] = await Promise.all([
        analyze(problem),
        generateIdeas(problem, 2),
        buildRoadmap(problem, 4),
      ]);
      setAnalysis(a);
      setIdeas(i);
      setRoadmap(r);
    } catch (e) {
      setError(e.message);
    } finally {
      setBusy(false);
    }
  }, []);

  useEffect(() => {
    const demo = new URLSearchParams(window.location.search).get("demo");
    if (demo) {
      setText(EXAMPLE);
      run(EXAMPLE);
    }
  }, [run]);

  return (
    <div className="page">
      <header className="topbar">
        <div>
          <h1>
            IDEACT<span className="dot">.</span>
          </h1>
          <p className="muted">
            Describe a problem. Get the SDGs it maps to, project ideas, and a week-by-week plan.
          </p>
        </div>
        <StatusPill status={status} />
      </header>

      <main>
        <section className="card input-card">
          <label htmlFor="problem">Problem statement</label>
          <textarea
            id="problem"
            rows={4}
            value={text}
            maxLength={2000}
            placeholder="e.g. Rural clinics cannot track vaccine cold-chain temperature, so doses spoil undetected."
            onChange={(e) => setText(e.target.value)}
          />
          <div className="actions">
            <button onClick={() => run(text)} disabled={busy}>
              {busy ? "Analysing…" : "Analyse and plan"}
            </button>
            <button className="ghost" onClick={() => setText(EXAMPLE)} disabled={busy}>
              Use an example
            </button>
            <span className="muted small">{text.length}/2000</span>
          </div>
          {error && <p className="error">{error}</p>}
        </section>

        <div className="grid">
          <AnalysisCard data={analysis} />
          <IdeasCard data={ideas} />
        </div>
        <RoadmapCard data={roadmap} />
      </main>

      <footer className="muted small">
        React frontend · FastAPI backend · TF-IDF and logistic regression over 17 UN SDGs
      </footer>
    </div>
  );
}
