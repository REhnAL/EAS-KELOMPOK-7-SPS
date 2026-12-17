import { useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import Plot from "react-plotly.js";
import { Download, Image, RefreshCw } from "lucide-react";

type Json = any;

interface TableData {
  headers: string[];
  rows: string[][];
  total_rows: number;
}

interface SeriesData {
  time: number[];
  names: string[];
  values: (number | null)[][];
  total_rows: number;
}

interface PageConfig {
  title: string;
  description: string;
  json: string[];
  prefixes: string[];
  sections: string[];
}

const configs: Record<string, PageConfig> = {
  "Signal Processing": {
    title: "Signal processing laboratory",
    description:
      "Sampling, spectral analysis, filtering and dynamic response characterization.",
    json: ["part1_metrics.json"],
    prefixes: ["part1_"],
    sections: [
      "Sampling and uniform time grid",
      "Welch power spectral density",
      "Anti-aliasing and decimation",
      "Savitzky-Golay derivatives",
      "Step response and time constants",
      "UCI 308 spectral decomposition"
    ]
  },

  "System Identification": {
    title: "Dynamic system identification",
    description:
      "Physics-based sensor dynamics, free-run simulation and model evaluation.",
    json: ["part2_metrics.json"],
    prefixes: ["part2_"],
    sections: [
      "Measured versus simulated response",
      "Training, validation and test performance",
      "Sensor time constants",
      "Model ablation",
      "Failure analysis"
    ]
  },

  "Gas Estimation": {
    title: "Gas concentration estimation",
    description:
      "Physics-informed estimation under limited concentration labels.",
    json: ["part3_results.json"],
    prefixes: ["part3_"],
    sections: [
      "CO and ethylene estimation",
      "Label fraction and physics regularization",
      "Multi-seed evaluation",
      "Prediction accuracy",
      "Physics-only baseline"
    ]
  },

  "Continuous PINN": {
    title: "Continuous-time PINN",
    description:
      "Latent input reconstruction and continuous sensor dynamics.",
    json: ["part4_results.json"],
    prefixes: ["part4_", "p3_full_"],
    sections: [
      "Latent input reconstruction",
      "Sensor response reconstruction",
      "Physics residual",
      "Time constant identification",
      "Frequency-domain validation"
    ]
  },

  "Sensor Drift": {
    title: "Long-term sensor drift",
    description:
      "Evaluation of concentration estimation across chronological sensor batches.",
    json: ["bonus_results.json"],
    prefixes: ["bonus_"],
    sections: [
      "Data-only baseline",
      "Physics-informed drift compensation",
      "Gas-specific evaluation",
      "Batch-specific performance",
      "Drift-concentration ambiguity"
    ]
  },

  "Validation": {
    title: "Research validation",
    description:
      "Computational checks, scientific limitations and reproducibility.",
    json: [
      "part3_final_validation.json",
      "part4_final_validation.json",
      "bonus_final_validation.json"
    ],
    prefixes: [],
    sections: [
      "Computational validation",
      "Scientific warnings",
      "Model limitations",
      "Reproducibility"
    ]
  }
};

const sensorNames = [
  "S1", "S3", "S4", "S5", "S6",
  "S7", "S8", "S9", "S10", "S11",
  "S12", "S13", "S14", "S15", "S16"
];

const colors = [
  "#D4D4D4",
  "#60A5FA",
  "#F59E0B",
  "#34D399",
  "#F87171"
];

function formatValue(value: any): string {
  if (value === null || value === undefined) return "—";

  if (typeof value === "number") {
    if (!Number.isFinite(value)) return "—";
    return Number(value.toPrecision(6)).toString();
  }

  if (typeof value === "boolean") {
    return value ? "True" : "False";
  }

  if (typeof value === "object") {
    return JSON.stringify(value);
  }

  return String(value);
}

function downloadCSV(
  name: string,
  headers: string[],
  rows: any[][]
) {
  const escape = (v: any) =>
    `"${String(v ?? "").replace(/"/g, '""')}"`;

  const content = [headers, ...rows]
    .map(row => row.map(escape).join(","))
    .join("\n");

  const url = URL.createObjectURL(
    new Blob([content], {
      type: "text/csv;charset=utf-8;"
    })
  );

  const a = document.createElement("a");
  a.href = url;
  a.download = name;
  a.click();

  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function Metric({
  label,
  value,
  detail
}: {
  label: string;
  value: any;
  detail?: string;
}) {
  return (
    <article className="panel rp-metric">
      <span>{label}</span>
      <strong>{formatValue(value)}</strong>
      <small>{detail}</small>
    </article>
  );
}

function Panel({
  title,
  children
}: {
  title: string;
  children: React.ReactNode;
}) {
  return (
    <article className="panel rp-panel">
      <h3>{title}</h3>
      {children}
    </article>
  );
}

function ErrorMessage({ error }: { error: string }) {
  return error ? (
    <div className="rp-error">{error}</div>
  ) : null;
}

function useJSON(name: string) {
  const [data, setData] = useState<Json>(null);
  const [error, setError] = useState("");

  useEffect(() => {
    let cancelled = false;

    setData(null);
    setError("");

    invoke<Json>("research_json", { name })
      .then(value => {
        if (!cancelled) setData(value);
      })
      .catch(e => {
        if (!cancelled) setError(String(e));
      });

    return () => {
      cancelled = true;
    };
  }, [name]);

  return { data, error };
}

function useFiles(folder: string, prefixes: string[]) {
  const [files, setFiles] = useState<string[]>([]);
  const [error, setError] = useState("");
  const signature = prefixes.join("|");

  useEffect(() => {
    let cancelled = false;

    setFiles([]);
    setError("");

    if (!signature) return;

    Promise.all(
      signature.split("|").map(prefix =>
        invoke<string[]>("research_files", {
          folder,
          prefix
        })
      )
    )
      .then(result => {
        if (!cancelled) {
          setFiles([...new Set(result.flat())].sort());
        }
      })
      .catch(e => {
        if (!cancelled) setError(String(e));
      });

    return () => {
      cancelled = true;
    };
  }, [folder, signature]);

  return { files, error };
}

function Chart({
  traces,
  xTitle,
  yTitle,
  height = 390
}: {
  traces: any[];
  xTitle: string;
  yTitle: string;
  height?: number;
}) {
  return (
    <Plot
      data={traces}
      layout={{
        autosize: true,
        height,
        paper_bgcolor: "#191919",
        plot_bgcolor: "#191919",
        font: {
          family: "JetBrains Mono",
          size: 11,
          color: "#AAAAAA"
        },
        margin: {
          l: 75,
          r: 25,
          t: 25,
          b: 70
        },
        xaxis: {
          title: { text: xTitle },
          gridcolor: "#303030",
          zerolinecolor: "#404040"
        },
        yaxis: {
          title: { text: yTitle },
          gridcolor: "#303030",
          zerolinecolor: "#404040"
        },
        legend: {
          orientation: "h",
          y: 1.12
        },
        hovermode: "closest"
      }}
      config={{
        responsive: true,
        displaylogo: false,
        scrollZoom: true
      }}
      useResizeHandler
      style={{ width: "100%" }}
    />
  );
}

function SeriesViewer({
  name,
  timeKey,
  keys,
  channel,
  yTitle,
  labels
}: {
  name: string;
  timeKey: string;
  keys: string[];
  channel: number;
  yTitle: string;
  labels?: string[];
}) {
  const [data, setData] = useState<SeriesData | null>(null);
  const [start, setStart] = useState(0);
  const [count, setCount] = useState(1000);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);

  const keyString = keys.join("|");

  useEffect(() => {
    let cancelled = false;

    setLoading(true);
    setError("");
    setData(null);

    invoke<SeriesData>("research_series", {
      name,
      timeKey,
      keys: keyString.split("|"),
      channel,
      start,
      count
    })
      .then(value => {
        if (!cancelled) setData(value);
      })
      .catch(e => {
        if (!cancelled) setError(String(e));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });

    return () => {
      cancelled = true;
    };
  }, [name, timeKey, keyString, channel, start, count]);

  return (
    <div>
      <div className="rp-controls">
        <label>
          Start index
          <input
            type="number"
            min={0}
            max={data ? data.total_rows - 1 : undefined}
            value={start}
            onChange={e =>
              setStart(Math.max(0, Number(e.target.value)))
            }
          />
        </label>

        <label>
          Window
          <select
            value={count}
            onChange={e => setCount(Number(e.target.value))}
          >
            {[100, 500, 1000, 1500, 2000, 5000].map(n => (
              <option key={n} value={n}>{n}</option>
            ))}
          </select>
        </label>

        <button
          className="rp-button"
          disabled={!data}
          onClick={() => {
            if (!data) return;

            downloadCSV(
              name.replace(".npz", "_window.csv"),
              ["Time_s", ...data.names],
              data.time.map((t, i) => [
                t,
                ...data.values.map(v => v[i])
              ])
            );
          }}
        >
          <Download size={14} /> Export CSV
        </button>
      </div>

      <ErrorMessage error={error} />

      {loading && (
        <div className="rp-loading">Loading experiment data...</div>
      )}

      {data && (
        <>
          <Chart
            xTitle="Time (s)"
            yTitle={yTitle}
            traces={data.values.map((v, i) => ({
              x: data.time,
              y: v,
              name: labels?.[i] ?? data.names[i],
              type: "scatter",
              mode: "lines",
              line: {
                color: colors[i % colors.length],
                width: 1.5
              }
            }))}
          />

          <div className="rp-caption">
            Source: {name} · {data.time.length} displayed /
            {" "}{data.total_rows} available samples
          </div>
        </>
      )}
    </div>
  );
}

function FigureViewer({
  prefixes
}: {
  prefixes: string[];
}) {
  const { files, error } = useFiles("figures", prefixes);
  const figures = files.filter(f => f.endsWith(".png"));

  const [selected, setSelected] = useState("");
  const [url, setUrl] = useState("");
  const [imageError, setImageError] = useState("");

  const current = figures.includes(selected)
    ? selected
    : figures[0] ?? "";

  useEffect(() => {
    let cancelled = false;
    let objectURL = "";

    setUrl("");
    setImageError("");

    if (!current) return;

    invoke<number[]>("research_figure", {
      name: current
    })
      .then(bytes => {
        if (cancelled) return;

        objectURL = URL.createObjectURL(
          new Blob([new Uint8Array(bytes)], {
            type: "image/png"
          })
        );

        setUrl(objectURL);
      })
      .catch(e => {
        if (!cancelled) setImageError(String(e));
      });

    return () => {
      cancelled = true;
      if (objectURL) URL.revokeObjectURL(objectURL);
    };
  }, [current]);

  return (
    <Panel title="Research figure archive">
      <div className="rp-controls">
        <label className="rp-wide">
          Experiment figure
          <select
            value={current}
            onChange={e => setSelected(e.target.value)}
          >
            {figures.map(f => (
              <option key={f} value={f}>{f}</option>
            ))}
          </select>
        </label>

        <span className="rp-caption">
          <Image size={14} /> {figures.length} figures
        </span>
      </div>

      <ErrorMessage error={error || imageError} />

      {url ? (
        <div className="rp-figure">
          <img src={url} alt={current} />
        </div>
      ) : (
        <div className="rp-loading">
          {current ? "Loading figure..." : "No matching figures found."}
        </div>
      )}

      <div className="rp-caption">
        Original research output · {current}
      </div>
    </Panel>
  );
}

function CSVViewer({
  prefixes
}: {
  prefixes: string[];
}) {
  const { files, error: fileError } = useFiles(
    "results",
    prefixes
  );

  const tables = files.filter(f => f.endsWith(".csv"));

  const [selected, setSelected] = useState("");
  const [page, setPage] = useState(0);
  const [data, setData] = useState<TableData | null>(null);
  const [error, setError] = useState("");

  const size = 20;

  const current = tables.includes(selected)
    ? selected
    : tables[0] ?? "";

  useEffect(() => {
    let cancelled = false;

    setError("");
    setData(null);

    if (!current) return;

    invoke<TableData>("research_csv", {
      name: current,
      start: page * size,
      count: size
    })
      .then(value => {
        if (!cancelled) setData(value);
      })
      .catch(e => {
        if (!cancelled) setError(String(e));
      });

    return () => {
      cancelled = true;
    };
  }, [current, page]);

  return (
    <Panel title="Research data tables">
      <div className="rp-controls">
        <label className="rp-wide">
          Result file
          <select
            value={current}
            onChange={e => {
              setSelected(e.target.value);
              setPage(0);
            }}
          >
            {tables.map(f => (
              <option key={f} value={f}>{f}</option>
            ))}
          </select>
        </label>

        <button
          className="rp-button"
          disabled={!data}
          onClick={() => {
            if (data) {
              downloadCSV(
                current.replace(".csv", `_page${page + 1}.csv`),
                data.headers,
                data.rows
              );
            }
          }}
        >
          <Download size={14} /> Export page
        </button>
      </div>

      <ErrorMessage error={fileError || error} />

      {data ? (
        <>
          <div className="rp-table-scroll">
            <table className="rp-table">
              <thead>
                <tr>
                  {data.headers.map((h, i) => (
                    <th key={i}>{h}</th>
                  ))}
                </tr>
              </thead>

              <tbody>
                {data.rows.map((row, i) => (
                  <tr key={i}>
                    {row.map((v, j) => (
                      <td key={j}>{v}</td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="rp-pagination">
            <span>
              {data.total_rows} rows · Page {page + 1} of
              {" "}{Math.max(1, Math.ceil(data.total_rows / size))}
            </span>

            <button
              className="rp-button"
              disabled={page === 0}
              onClick={() => setPage(p => p - 1)}
            >
              Previous
            </button>

            <button
              className="rp-button"
              disabled={(page + 1) * size >= data.total_rows}
              onClick={() => setPage(p => p + 1)}
            >
              Next
            </button>
          </div>
        </>
      ) : (
        <div className="rp-loading">
          {current ? "Loading table..." : "No matching CSV files."}
        </div>
      )}
    </Panel>
  );
}

function JSONTree({
  value,
  depth = 0
}: {
  value: any;
  depth?: number;
}) {
  if (value === null || typeof value !== "object") {
    return <span className="rp-json-value">{formatValue(value)}</span>;
  }

  return (
    <div className="rp-json-tree">
      {Object.entries(value).map(([key, item]) => {
        const nested = item !== null && typeof item === "object";

        return nested ? (
          <details key={key} open={depth === 0}>
            <summary>
              {key}
              <small>
                {" "}({Array.isArray(item)
                  ? `${item.length} values`
                  : `${Object.keys(item as object).length} fields`})
              </small>
            </summary>

            <JSONTree value={item} depth={depth + 1} />
          </details>
        ) : (
          <div className="rp-json-row" key={key}>
            <span>{key}</span>
            <strong>{formatValue(item)}</strong>
          </div>
        );
      })}
    </div>
  );
}

function JSONViewer({ name }: { name: string }) {
  const { data, error } = useJSON(name);

  return (
    <Panel title={name}>
      <ErrorMessage error={error} />
      {data ? (
        <JSONTree value={data} />
      ) : (
        !error && <div className="rp-loading">Loading metrics...</div>
      )}
    </Panel>
  );
}

function Identification() {
  const { data, error } = useJSON("part2_metrics.json");

  const [split, setSplit] = useState("test");
  const [sensor, setSensor] = useState(0);

  return (
    <>
      <ErrorMessage error={error} />

      <div className="rp-metrics">
        <Metric label="Training R²" value={data?.mean_r2_train} />
        <Metric label="Validation R²" value={data?.mean_r2_validation} />
        <Metric label="Test R²" value={data?.mean_r2_test} />
        <Metric label="Test RMSE" value={Array.isArray(data?.rmse_test)
  ? data.rmse_test.reduce((a: number, b: number) => a + b, 0)
    / data.rmse_test.length
  : data?.rmse_test} />
      </div>

      <Panel title="Free-run sensor simulation">
        <div className="rp-controls">
          <label>
            Data split
            <select
              value={split}
              onChange={e => setSplit(e.target.value)}
            >
              <option value="train">Training</option>
              <option value="validation">Validation</option>
              <option value="test">Test</option>
            </select>
          </label>

          <label>
            Sensor
            <select
              value={sensor}
              onChange={e => setSensor(Number(e.target.value))}
            >
              {sensorNames.map((s, i) => (
                <option key={s} value={i}>{s}</option>
              ))}
            </select>
          </label>
        </div>

        <SeriesViewer
          key={split}
          name="part2_free_run_predictions.npz"
          timeKey={`${split}_time`}
          keys={[`${split}_measured`, `${split}_simulated`]}
          channel={sensor}
          yTitle="Sensor response"
          labels={["Measured", "Simulated"]}
        />
      </Panel>

      {data && (
        <>
          <Panel title="Sensor-level R²">
            <Chart
              xTitle="Sensor"
              yTitle="R²"
              traces={["train", "validation", "test"].map((s, i) => ({
                x: data.channels ?? sensorNames,
                y: data[`r2_${s}`],
                type: "bar",
                name: s,
                marker: { color: colors[i] }
              }))}
            />
          </Panel>

          <Panel title="Identified time constants">
            <Chart
              xTitle="Sensor"
              yTitle="Time constant (s)"
              traces={[
                {
                  x: data.channels ?? sensorNames,
                  y: data.tau_up,
                  name: "Tau up",
                  type: "bar",
                  marker: { color: colors[1] }
                },
                {
                  x: data.channels ?? sensorNames,
                  y: data.tau_down,
                  name: "Tau down",
                  type: "bar",
                  marker: { color: colors[2] }
                }
              ]}
            />
          </Panel>
        </>
      )}
    </>
  );
}

function GasEstimation() {
  const [fraction, setFraction] = useState("0p03");
  const [lambda, setLambda] = useState("1p0");
  const [seed, setSeed] = useState("2026");
  const [gas, setGas] = useState(0);
  const [baseline, setBaseline] = useState(false);

  const predictionKey = baseline
    ? "physics_only"
    : `p2_f${fraction}_l${lambda}_s${seed}`;

  return (
    <Panel title="Gas concentration prediction">
      <div className="rp-controls">
        <label>
          Gas
          <select
            value={gas}
            onChange={e => setGas(Number(e.target.value))}
          >
            <option value={0}>CO</option>
            <option value={1}>Ethylene</option>
          </select>
        </label>

        <label>
          Label fraction
          <select
            value={fraction}
            disabled={baseline}
            onChange={e => setFraction(e.target.value)}
          >
            <option value="1p0">100%</option>
            <option value="0p1">10%</option>
            <option value="0p03">3%</option>
          </select>
        </label>

        <label>
          Physics weight
          <select
            value={lambda}
            disabled={baseline}
            onChange={e => setLambda(e.target.value)}
          >
            <option value="0p0">0</option>
            <option value="0p001">0.001</option>
            <option value="0p01">0.01</option>
            <option value="0p1">0.1</option>
            <option value="1p0">1</option>
          </select>
        </label>

        <label>
          Random seed
          <select
            value={seed}
            disabled={baseline}
            onChange={e => setSeed(e.target.value)}
          >
            {[2026, 2027, 2028].map(s => (
              <option key={s}>{s}</option>
            ))}
          </select>
        </label>

        <label>
          Model
          <select
            value={baseline ? "physics" : "grid"}
            onChange={e => setBaseline(e.target.value === "physics")}
          >
            <option value="grid">Experiment grid</option>
            <option value="physics">Physics-only</option>
          </select>
        </label>
      </div>

      <SeriesViewer
        name="part3_test_predictions.npz"
        timeKey="time"
        keys={["reference", predictionKey]}
        channel={gas}
        yTitle="Concentration (ppm)"
        labels={["Reference", "Prediction"]}
      />

      <div className="rp-note">
        Reference concentrations are chamber-model targets.
        They are not independent direct measurements of chamber concentration.
      </div>
    </Panel>
  );
}

function ContinuousPINN() {
  const { files, error } = useFiles("results", ["p3_full_"]);

  const models = files.filter(f => f.endsWith(".npz"));

  const [selected, setSelected] = useState("");
  const [sensor, setSensor] = useState(0);
  const [mode, setMode] = useState("response");

  const current = models.includes(selected)
    ? selected
    : models[0] ?? "";

  const keys = mode === "latent"
    ? ["latent"]
    : mode === "residual"
      ? ["physics_residual"]
      : mode === "derivative"
        ? ["dy_dt"]
        : ["reference", "prediction"];

  return (
    <Panel title="Continuous-time experiment explorer">
      <ErrorMessage error={error} />

      <div className="rp-controls">
        <label className="rp-wide">
          Experiment
          <select
            value={current}
            onChange={e => setSelected(e.target.value)}
          >
            {models.map(f => (
              <option key={f} value={f}>{f}</option>
            ))}
          </select>
        </label>

        <label>
          Sensor
          <select
            value={sensor}
            disabled={mode === "latent"}
            onChange={e => setSensor(Number(e.target.value))}
          >
            {Array.from({ length: 16 }, (_, i) => (
              <option key={i} value={i}>S{i + 1}</option>
            ))}
          </select>
        </label>

        <label>
          Analysis
          <select
            value={mode}
            onChange={e => setMode(e.target.value)}
          >
            <option value="response">Sensor reconstruction</option>
            <option value="latent">Latent input</option>
            <option value="residual">Physics residual</option>
            <option value="derivative">Time derivative</option>
          </select>
        </label>
      </div>

      {current ? (
        <SeriesViewer
          key={`${current}-${mode}`}
          name={current}
          timeKey="time"
          keys={keys}
          channel={sensor}
          yTitle={
            mode === "latent" ? "Latent input" :
            mode === "residual" ? "Physics residual" :
            mode === "derivative" ? "Time derivative" :
            "Normalized response"
          }
        />
      ) : (
        <div className="rp-loading">
          No matching prediction archives found.
        </div>
      )}

      <div className="rp-note">
        High reconstruction accuracy does not independently establish
        physical parameter identifiability. Latent input is not a calibrated
        gas concentration.
      </div>
    </Panel>
  );
}

function SignalProcessing() {
  const { data, error } = useJSON("part1_metrics.json");

  const [sensor, setSensor] = useState(0);
  const [start, setStart] = useState(0);
  const [series, setSeries] = useState<any[]>([]);
  const [signalError, setSignalError] = useState("");

  useEffect(() => {
    let cancelled = false;

    setSignalError("");
    setSeries([]);

    const signals = [
      "derivative_fd",
      "derivative_sg11",
      "derivative_sg21"
    ];

    Promise.all(
      signals.map(signal =>
        invoke<any>("get_dataset_window", {
          dataset: "322",
          experiment: "102",
          signal,
          batch: 1,
          channels: [sensor],
          start,
          count: 1000
        })
      )
    )
      .then(result => {
        if (!cancelled) {
          setSeries(result.map((r, i) => ({
            x: r.x,
            y: r.values[0],
            name: ["Finite difference", "SG11", "SG21"][i],
            type: "scatter",
            mode: "lines",
            line: { color: colors[i], width: 1.4 }
          })));
        }
      })
      .catch(e => {
        if (!cancelled) setSignalError(String(e));
      });

    return () => {
      cancelled = true;
    };
  }, [sensor, start]);

  return (
    <>
      <ErrorMessage error={error} />

      <div className="rp-metrics">
        <Metric label="Original sampling" value="100 Hz" detail="UCI 322" />
        <Metric label="Processed sampling" value="1 Hz" detail="Two-stage decimation" />
        <Metric label="Active sensors" value={15} detail="S2 excluded" />
        <Metric
          label="Metric sections"
          value={data ? Object.keys(data).length : undefined}
          detail="Loaded research JSON"
        />
      </div>

      <Panel title="Derivative estimation comparison">
        <div className="rp-controls">
          <label>
            Sensor
            <select
              value={sensor}
              onChange={e => setSensor(Number(e.target.value))}
            >
              {sensorNames.map((s, i) => (
                <option key={s} value={i}>{s}</option>
              ))}
            </select>
          </label>

          <label>
            Start index
            <input
              type="number"
              min={0}
              max={40887}
              step={100}
              value={start}
              onChange={e => setStart(
                Math.min(40887, Math.max(0, Number(e.target.value)))
              )}
            />
          </label>
        </div>

        <ErrorMessage error={signalError} />

        {series.length > 0 && (
          <Chart
            traces={series}
            xTitle="Time (s)"
            yTitle="Derivative (1/s)"
          />
        )}

        <div className="rp-caption">
          Cached UCI 322 derivatives · finite difference and
          Savitzky-Golay comparison
        </div>
      </Panel>
    </>
  );
}

function SensorDrift() {
  const { data, error } = useJSON("bonus_results.json");

  const [rows, setRows] = useState<string[][]>([]);
  const [headers, setHeaders] = useState<string[]>([]);
  const [gas, setGas] = useState("All");
  const [batch, setBatch] = useState("All");
  const [csvError, setCsvError] = useState("");

  useEffect(() => {
    invoke<TableData>("research_csv", {
      name: "bonus_test_comparison.csv",
      start: 0,
      count: 5000
    })
      .then(result => {
        setRows(result.rows);
        setHeaders(result.headers);
      })
      .catch(e => setCsvError(String(e)));
  }, []);

  const index = (key: string) => headers.indexOf(key);

  const gases = [...new Set(
    rows.map(r => r[index("gas_name")])
  )].filter(Boolean);

  const batches = [...new Set(
    rows.map(r => r[index("batch")])
  )].filter(Boolean).sort((a, b) => Number(a) - Number(b));

  const filtered = rows.filter(r =>
    (gas === "All" || r[index("gas_name")] === gas) &&
    (batch === "All" || r[index("batch")] === batch)
  );

  const labels = filtered.map(r =>
    `${r[index("gas_name")]} · B${r[index("batch")]}`
  );

  const improvement = filtered.map(r =>
    Number(r[index("improvement_percent")])
  );

  return (
    <>
      <ErrorMessage error={error || csvError} />

      <div className="rp-metrics">
        <Metric
          label="Evaluated models"
          value={data?.evaluated_models}
        />
        <Metric
          label="Evaluation samples"
          value={data?.evaluation_samples}
        />
        <Metric
          label="Improved combinations"
          value={data?.physics_improved_combinations}
        />
        <Metric
          label="Worse combinations"
          value={data?.physics_worse_combinations}
        />
      </div>

      <Panel title="Drift compensation performance">
        <div className="rp-controls">
          <label>
            Gas
            <select
              value={gas}
              onChange={e => setGas(e.target.value)}
            >
              <option>All</option>
              {gases.map(g => (
                <option key={g}>{g}</option>
              ))}
            </select>
          </label>

          <label>
            Batch
            <select
              value={batch}
              onChange={e => setBatch(e.target.value)}
            >
              <option>All</option>
              {batches.map(b => (
                <option key={b}>{b}</option>
              ))}
            </select>
          </label>

          <button
            className="rp-button"
            disabled={!filtered.length}
            onClick={() =>
              downloadCSV(
                "drift_comparison.csv",
                headers,
                filtered
              )
            }
          >
            <Download size={14} /> Export CSV
          </button>
        </div>

        <Chart
          xTitle="Gas and batch"
          yTitle="Reported RMSE"
          height={450}
          traces={[
            {
              x: labels,
              y: filtered.map(r =>
                Number(r[index("data_only_rmse")])
              ),
              type: "bar",
              name: "Data-only",
              marker: { color: "#999999" }
            },
            {
              x: labels,
              y: filtered.map(r =>
                Number(r[index("physics_rmse")])
              ),
              type: "bar",
              name: "Physics-informed",
              marker: { color: "#60A5FA" }
            }
          ]}
        />
      </Panel>

      <Panel title="Physics-informed improvement">
        <Chart
          xTitle="Gas and batch"
          yTitle="Improvement (%)"
          height={450}
          traces={[
            {
              x: labels,
              y: improvement,
              type: "bar",
              name: "Improvement",
              marker: {
                color: improvement.map(v =>
                  v >= 0 ? "#34D399" : "#F87171"
                )
              }
            }
          ]}
        />

        <div className="rp-note">
          Positive values indicate lower error.
          Negative values indicate worse performance.
          Unlabeled late-batch features were used during
          physics-informed training. This evaluation is
          transductive rather than fully unseen-domain.
        </div>
      </Panel>
    </>
  );
}

function Validation() {
  const a = useJSON("part3_final_validation.json");
  const b = useJSON("part4_final_validation.json");
  const c = useJSON("bonus_final_validation.json");

  return (
    <>
      <div className="rp-metrics">
        <Metric
          label="Gas estimation checks"
          value={a.data?.passed}
          detail="Part 3 validation"
        />
        <Metric
          label="Continuous PINN checks"
          value={b.data?.passed_checks}
          detail="Part 4 validation"
        />
        <Metric
          label="Drift compensation checks"
          value={c.data?.passed_checks}
          detail="Bonus validation"
        />
        <Metric
          label="Failed checks"
          value={
            a.data && b.data && c.data
              ? Number(a.data.failed ?? 0) +
                Number(b.data.failed_checks ?? 0) +
                Number(c.data.failed_checks ?? 0)
              : undefined
          }
        />
      </div>

      <Panel title="Scientific warnings">
  <Metric
    label="Continuous PINN warnings"
    value={b.data?.scientific_warning_count}
  />

  {b.data?.scientific_warnings && (
    <JSONTree value={b.data.scientific_warnings} />
  )}
</Panel>
    
      <Panel title="Scientific interpretation">
        <div className="rp-note">
          Computational checks confirm specific implementation
          requirements. They do not prove scientific validity or
          generalization to unseen experimental conditions.
        </div>

        <div className="rp-limitations">
          <div>
            <strong>System identification</strong>
            <p>
              Test performance varies across sensors.
              Distribution shifts and systematic bias can reduce R².
            </p>
          </div>

          <div>
            <strong>Gas estimation</strong>
            <p>
              Physics-informed regularization is not universally
              beneficial across all label fractions and gas species.
            </p>
          </div>

          <div>
            <strong>Continuous PINN</strong>
            <p>
              Reconstruction accuracy, parameter identifiability and
              frequency-domain consistency must be evaluated separately.
            </p>
          </div>

          <div>
            <strong>Sensor drift</strong>
            <p>
              Drift and concentration effects may be ambiguous without
              additional calibration information.
            </p>
          </div>
        </div>
      </Panel>
    </>
  );
}

export default function ResearchPages({
  page
}: {
  page: string;
}) {
  const config = configs[page];

  const [tab, setTab] = useState("Analysis");
  const [revision, setRevision] = useState(0);

  if (!config) return null;

  const tabs = page === "Validation"
    ? ["Analysis", "Metrics"]
    : ["Analysis", "Figures", "Tables", "Metrics"];

  return (
    <div className="rp-root" key={revision}>
      <div className="rp-heading">
        <div>
          <div className="rp-eyebrow">RESEARCH WORKSPACE</div>
          <h2>{config.title}</h2>
          <p>{config.description}</p>
        </div>

        <button
          className="rp-button"
          onClick={() => setRevision(r => r + 1)}
        >
          <RefreshCw size={14} /> Refresh
        </button>
      </div>

      <div className="rp-tabs">
        {tabs.map(t => (
          <button
            key={t}
            className={tab === t ? "active" : ""}
            onClick={() => setTab(t)}
          >
            {t}
          </button>
        ))}
      </div>

      {tab === "Analysis" && (
        <>
          {page === "Signal Processing" && <SignalProcessing />}
          {page === "System Identification" && <Identification />}
          {page === "Gas Estimation" && <GasEstimation />}
          {page === "Continuous PINN" && <ContinuousPINN />}
          {page === "Validation" && <Validation />}

          {page === "Sensor Drift" && <SensorDrift />}

          <Panel title="Analysis coverage">
            <div className="rp-section-list">
              {config.sections.map((section, i) => (
                <div key={section}>
                  <span>{String(i + 1).padStart(2, "0")}</span>
                  {section}
                </div>
              ))}
            </div>
          </Panel>
        </>
      )}

      {tab === "Figures" && (
        <FigureViewer prefixes={config.prefixes} />
      )}

      {tab === "Tables" && (
        <CSVViewer prefixes={config.prefixes} />
      )}

      {tab === "Metrics" && config.json.map(name => (
        <JSONViewer key={name} name={name} />
      ))}
    </div>
  );
}