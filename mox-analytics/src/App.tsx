
import { useState, useEffect } from "react";
import { invoke } from "@tauri-apps/api/core";
import {
  LayoutDashboard,
  Database,
  Activity,
  Cpu,
  ChartNoAxesCombined,
  Network,
  TrendingUp,
  ShieldCheck,
  ChevronRight,
  Circle,
  FolderOpen,
} from "lucide-react";
import "./App.css";
import SensorChart from "./SensorChart";
import DatasetExplorer from "./pages/DatasetExplorer";
import ResearchPages from "./pages/ResearchPages";

const pages = [
  { name: "Overview", icon: LayoutDashboard, desc: "Research overview" },
  { name: "Dataset Explorer", icon: Database, desc: "Explore gas sensor datasets" },
  { name: "Signal Processing", icon: Activity, desc: "Signal conditioning and spectral analysis" },
  { name: "System Identification", icon: Cpu, desc: "P1 — Dynamic sensor identification" },
  { name: "Gas Estimation", icon: ChartNoAxesCombined, desc: "P2 — Concentration estimation" },
  { name: "Continuous PINN", icon: Network, desc: "P3 — Continuous-time identification" },
  { name: "Sensor Drift", icon: TrendingUp, desc: "Drift analysis and compensation" },
  { name: "Validation", icon: ShieldCheck, desc: "Research validation and diagnostics" },
];

const datasets = [
  { name: "UCI 322", description: "Dynamic gas mixtures", rate: "100 Hz", purpose: "P1 / P2" },
  { name: "UCI 308", description: "Temperature-modulated sensors", rate: "25 Hz", purpose: "P3" },
  { name: "UCI 270", description: "Long-term sensor drift", rate: "Feature data", purpose: "Bonus" },
];

const pipeline = [
  ["01", "Signal processing", "Preprocessing, filtering and spectral analysis"],
  ["02", "System identification", "Physics-based MOX sensor model"],
  ["03", "Gas estimation", "Physics-informed concentration estimation"],
  ["04", "Continuous PINN", "Latent input and time constant identification"],
  ["05", "Sensor drift", "Long-term drift compensation"],
];

interface BackendStatus {
  connected: boolean;
  workspace: string;
  datasets: boolean;
  results: boolean;
  figures: boolean;
}

function App() {
  const [active, setActive] = useState("Overview");
  const [backend, setBackend] = useState<BackendStatus | null>(null);
const [backendError, setBackendError] = useState(false);

useEffect(() => {
  invoke<BackendStatus>("backend_status")
    .then(setBackend)
    .catch((error) => {
      console.error(error);
      setBackendError(true);
    });
}, []);

  const current = pages.find((page) => page.name === active)!;

  return (
    <div className="app-shell">
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon"><Activity size={23} /></div>
          <div>
            <strong>MOX Analytics</strong>
            <small>Research workstation</small>
          </div>
        </div>

        <div className="nav-label">WORKSPACE</div>

        <nav>
          {pages.map(({ name, icon: Icon }) => (
            <button
              key={name}
              className={`nav-item ${active === name ? "active" : ""}`}
              onClick={() => setActive(name)}
            >
              <Icon size={18} strokeWidth={1.7} />
              <span>{name}</span>
              {active === name && <ChevronRight size={14} />}
            </button>
          ))}
        </nav>

        <div className="sidebar-footer">
          <FolderOpen size={16} />
          <div>
            <strong>EAS SPS 2026</strong>
            <small>Local research workspace</small>
          </div>
        </div>
      </aside>

      <main className="main">
        <header className="topbar">
          <div className="breadcrumb">
            Workspace <ChevronRight size={13} /> <span>{active}</span>
          </div>
         <div
  className="connection"
  style={{
    color: backendError
      ? "#EF4444"
      : backend?.connected
        ? "#4ADE80"
        : "#999999",
  }}
>
  <Circle size={8} fill="currentColor" />
  {backendError
    ? "Backend error"
    : backend?.connected
      ? "Backend connected"
      : backend
        ? "Workspace incomplete"
        : "Connecting..."}
</div>
        </header>

        <section className="content">
          <div className="page-heading">
            <div className="eyebrow">EAS SPS / 2026–2027</div>
            <h1>{current.desc}</h1>
            <p>Gas sensor signal processing and physics-informed neural networks.</p>
          </div>

          {active === "Overview" ? (
            <>
              <div className="metrics">
                {[
                  ["Datasets", "3", "UCI repositories"],
                  ["P2 experiments", "45", "15 configurations × 3 seeds"],
                  ["Drift experiments", "36", "6 gases × 2 models × 3 seeds"],
                  ["Validation checks", "687", "Reported research checks"],
                ].map(([label, value, detail]) => (
                  <article className="panel metric" key={label}>
                    <span className="metric-label">{label}</span>
                    <strong className="metric-value">{value}</strong>
                    <small>{detail}</small>
                  </article>
                ))}
              </div>

              <div className="overview-grid">
                <article className="panel">
                  <div className="panel-heading">
                    <h2>Sensor response</h2>
                    <span className="tag">UCI 322</span>
                  </div>
                  <SensorChart />
                </article>

                <article className="panel">
                  <div className="panel-heading">
                    <h2>Research pipeline</h2>
                  </div>
                  {pipeline.map(([number, title, detail]) => (
                    <div className="pipeline-row" key={number}>
                      <span className="step-number">{number}</span>
                      <div>
                        <strong>{title}</strong>
                        <small>{detail}</small>
                      </div>
                    </div>
                  ))}
                </article>
              </div>

              <article className="panel dataset-panel">
                <div className="panel-heading">
                  <h2>Research datasets</h2>
                  <span className="muted">3 sources</span>
                </div>
                <table>
                  <thead>
                    <tr>
                      <th>Dataset</th>
                      <th>Description</th>
                      <th>Sampling rate</th>
                      <th>Application</th>
                    </tr>
                  </thead>
                  <tbody>
                    {datasets.map((data) => (
                      <tr key={data.name}>
                        <td>{data.name}</td>
                        <td>{data.description}</td>
                        <td className="mono">{data.rate}</td>
                        <td>{data.purpose}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </article>
              <p className="footnote">
                Research summary — metrics are not yet connected to local result files.
              </p>
            </>
          ) : active === "Dataset Explorer" ? (
  <DatasetExplorer />
) : (
  <ResearchPages key={active} page={active} />
)}
        </section>
      </main>
    </div>
  );
}

export default App;
