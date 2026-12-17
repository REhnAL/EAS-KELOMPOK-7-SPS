import { useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import Plot from "react-plotly.js";
import { Download, Database } from "lucide-react";

type Dataset = "322" | "308" | "270";

interface DatasetWindow {
  dataset: string;
  source: string;
  total_rows: number;
  sampling_rate: number | null;
  axis_label: string;
  value_label: string;
  x: number[];
  row_indices: number[];
  channels: string[];
  values: (number | null)[][];
}

const metadata = {
  "322": {
    title: "Dynamic gas mixtures",
    gas: "CO / Ethylene",
    rate: "100 Hz → 1 Hz",
    channels: 15,
    description: "Dynamic MOX sensor response",
  },
  "308": {
    title: "Temperature modulation",
    gas: "Acetone / Ethanol / Air",
    rate: "25 Hz → 5 Hz",
    channels: 16,
    description: "Temperature-modulated MOX sensors",
  },
  "270": {
    title: "Long-term sensor drift",
    gas: "6 gas classes",
    rate: "Feature-based",
    channels: 128,
    description: "Sensor drift across 10 batches",
  },
};

const signalOptions = {
  "322": [
    ["log_conductance", "Log conductance"],
    ["derivative_fd", "Finite difference"],
    ["derivative_sg11", "SG derivative — 11"],
    ["derivative_sg21", "SG derivative — 21"],
  ],
  "308": [
    ["signals", "Cached sensor response"],
    ["signals_filtered", "Filtered response"],
  ],
  "270": [
    ["X", "Original features"],
    ["X_normalized", "Normalized features"],
  ],
};

const colors = [
  "#e5e5e5", "#60a5fa", "#34d399", "#fbbf24",
  "#c084fc", "#fb7185", "#22d3ee", "#f97316",
  "#a3e635", "#818cf8", "#f472b6", "#94a3b8",
  "#2dd4bf", "#fde047", "#a78bfa", "#fca5a5",
];

function statistics(values: (number | null)[]) {
  const v = values.filter(
    (x): x is number => x !== null && Number.isFinite(x)
  );

  if (!v.length) return null;

  const mean = v.reduce((a, b) => a + b, 0) / v.length;

  const std = Math.sqrt(
    v.reduce((a, b) => a + (b - mean) ** 2, 0) / v.length
  );

  return {
    min: Math.min(...v),
    max: Math.max(...v),
    mean,
    std,
    count: v.length,
  };
}

function fmt(value: number | null | undefined) {
  return value == null ? "—" : value.toPrecision(6);
}

export default function DatasetExplorer() {
  const [dataset, setDataset] = useState<Dataset>("322");
  const [experiment, setExperiment] = useState("102");
  const [signal, setSignal] = useState("log_conductance");
  const [batch, setBatch] = useState(1);
  const [channels, setChannels] = useState([0, 1, 2]);
  const [start, setStart] = useState(0);
  const [count, setCount] = useState(1000);
  const [page, setPage] = useState(0);
  const [featureGroup, setFeatureGroup] = useState(0);
  const [data, setData] = useState<DatasetWindow | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const meta = metadata[dataset];

  useEffect(() => {
    let cancelled = false;

    setLoading(true);
    setError("");
    setPage(0);

    const timer = setTimeout(() => {
      invoke<DatasetWindow>("get_dataset_window", {
        dataset,
        experiment,
        signal,
        batch,
        channels,
        start,
        count,
      })
        .then((result) => {
          if (!cancelled) setData(result);
        })
        .catch((err) => {
          if (!cancelled) setError(String(err));
        })
        .finally(() => {
          if (!cancelled) setLoading(false);
        });
    }, 200);

    return () => {
      cancelled = true;
      clearTimeout(timer);
    };
  }, [dataset, experiment, signal, batch, channels, start, count]);

  function selectDataset(value: Dataset) {
    setDataset(value);
    setSignal(signalOptions[value][0][0]);
    setChannels([0, 1, 2]);
    setFeatureGroup(0);
    setStart(0);
    setCount(1000);
    setData(null);
  }

  function channelName(index: number) {
    if (dataset === "270") return `F${index + 1}`;
    if (dataset === "322")
      return `S${index === 0 ? 1 : index + 2}`;
    return `S${index + 1}`;
  }

  function toggleChannel(index: number) {
    setChannels((previous) => {
      if (previous.includes(index)) {
        return previous.length === 1
          ? previous
          : previous.filter((v) => v !== index);
      }

      if (previous.length >= 16) return previous;

      return [...previous, index].sort((a, b) => a - b);
    });
  }

  function exportCSV() {
    if (!data || loading || error) return;

    const header = [
      "Index",
      dataset === "270" ? "Batch_sample_index" : "Time_s",
      ...data.channels,
    ].join(",");

    const rows = data.x.map((x, i) =>
      [
        data.row_indices[i],
        x,
        ...data.values.map((v) => v[i] ?? ""),
      ].join(",")
    );

    const blob = new Blob(
      [[header, ...rows].join("\n")],
      { type: "text/csv;charset=utf-8;" }
    );

    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");

    a.href = url;
    a.download =
      `UCI${dataset}_${signal}_${start}_${data.x.length}.csv`;

    document.body.appendChild(a);
    a.click();
    a.remove();

    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  const pageSize = 15;
  const pages = Math.max(
    1,
    Math.ceil((data?.x.length ?? 0) / pageSize)
  );

  const visibleIndices = Array.from(
    {
      length: dataset === "270"
        ? 16
        : meta.channels,
    },
    (_, i) => dataset === "270"
      ? featureGroup * 16 + i
      : i
  );

  return (
    <div className="dataset-explorer">

      <div className="de-datasets">
        {(["322", "308", "270"] as Dataset[]).map((id) => (
          <button
            key={id}
            className={`de-dataset-card ${
              dataset === id ? "selected" : ""
            }`}
            onClick={() => selectDataset(id)}
          >
            <Database size={18} />
            <strong>UCI {id}</strong>
            <span>{metadata[id].title}</span>
            <small>{metadata[id].rate}</small>
          </button>
        ))}
      </div>

      <div className="metrics">
        {[
          [
            "Available samples",
            data && !loading && !error
              ? data.total_rows.toLocaleString()
              : "—",
            dataset === "270" ? `Batch ${batch}` : "Cached dataset",
          ],
          [
            dataset === "270" ? "Features" : "Channels",
            String(meta.channels),
            meta.description,
          ],
          ["Sampling", meta.rate, "Original / processed"],
          ["Gas composition", meta.gas, "Dataset coverage"],
        ].map(([label, value, detail]) => (
          <article className="panel metric" key={label}>
            <span className="metric-label">{label}</span>
            <strong className="de-metric-value">{value}</strong>
            <small>{detail}</small>
          </article>
        ))}
      </div>

      <article className="panel de-section">
        <div className="panel-heading">
          <h2>Dataset controls</h2>
          <button
            className="de-button"
            onClick={exportCSV}
            disabled={!data || loading || !!error}
          >
            <Download size={14} /> Export CSV
          </button>
        </div>

        <div className="chart-controls">

          {dataset === "308" && (
            <label>
              Experiment
              <select
                value={experiment}
                onChange={(e) => {
                  setExperiment(e.target.value);
                  setStart(0);
                }}
              >
                <option value="100">100 — Air</option>
                <option value="102">102 — Ethanol</option>
                <option value="103">103 — Acetone</option>
              </select>
            </label>
          )}

          {dataset === "270" && (
            <label>
              Batch
              <select
                value={batch}
                onChange={(e) => {
                  setBatch(Number(e.target.value));
                  setStart(0);
                }}
              >
                {Array.from({ length: 10 }, (_, i) => (
                  <option key={i} value={i + 1}>
                    Batch {i + 1}
                  </option>
                ))}
              </select>
            </label>
          )}

          <label>
            Signal / feature
            <select
              value={signal}
              onChange={(e) => setSignal(e.target.value)}
            >
              {signalOptions[dataset].map(([id, name]) => (
                <option key={id} value={id}>{name}</option>
              ))}
            </select>
          </label>

          <label>
            Start index
            <input
              type="number"
              min={0}
              max={Math.max(0, (data?.total_rows ?? 1) - 1)}
              step={100}
              value={start}
              onChange={(e) => setStart(
                Math.max(
                  0,
                  Math.min(
                    Math.max(0, (data?.total_rows ?? 1) - 1),
                    Math.floor(Number(e.target.value) || 0)
                  )
                )
              )}
            />
          </label>

          <label>
            Window (samples)
            <select
              value={count}
              onChange={(e) => setCount(Number(e.target.value))}
            >
              {[100, 250, 500, 1000, 2000, 5000].map((n) => (
                <option key={n} value={n}>{n}</option>
              ))}
            </select>
          </label>

          {dataset === "270" && (
            <label>
              Feature group
              <select
                value={featureGroup}
                onChange={(e) => setFeatureGroup(Number(e.target.value))}
              >
                {Array.from({ length: 8 }, (_, i) => (
                  <option key={i} value={i}>
                    F{i * 16 + 1}–F{i * 16 + 16}
                  </option>
                ))}
              </select>
            </label>
          )}
        </div>

        <div className="de-channel-header">
          <span>Channels · {channels.length} selected</span>
          <button
            className="de-button"
            onClick={() => setChannels([visibleIndices[0]])}
          >
            Reset selection
          </button>
        </div>

        <div className="de-channels">
          {visibleIndices.map((index) => (
            <button
              key={index}
              className={`de-channel ${
                channels.includes(index) ? "selected" : ""
              }`}
              onClick={() => toggleChannel(index)}
            >
              {channelName(index)}
            </button>
          ))}
        </div>

        <p className="footnote">
          Selected: {channels.map(channelName).join(", ")}.
          Maximum 16 simultaneous channels.
        </p>
      </article>

      {loading ? (
        <article className="panel empty-chart">
          Loading dataset...
        </article>
      ) : error ? (
        <article
          className="panel empty-chart"
          style={{ color: "#ef4444" }}
        >
          {error}
        </article>
      ) : data ? (
        <>
          <article className="panel de-section">
            <div className="panel-heading">
              <h2>
                {dataset === "270"
                  ? "Feature comparison"
                  : "Signal comparison"}
              </h2>
              <span className="tag">
                {data.x.length.toLocaleString()} samples
              </span>
            </div>

            <Plot
              data={data.channels.map((name, i) => ({
                x: data.x,
                y: data.values[i],
                name,
                type: "scatter" as const,
                mode: dataset === "270"
                  ? "markers" as const
                  : "lines" as const,
                line: {
                  color: colors[i % colors.length],
                  width: 1.3,
                },
                marker: {
                  color: colors[i % colors.length],
                  size: 4,
                },
                connectgaps: false,
              }))}
              layout={{
                autosize: true,
                height: 420,
                paper_bgcolor: "#191919",
                plot_bgcolor: "#191919",
                font: {
                  family: "JetBrains Mono",
                  size: 10,
                  color: "#999999",
                },
                margin: { l: 75, r: 25, t: 25, b: 65 },
                xaxis: {
                  title: { text: data.axis_label },
                  gridcolor: "#292929",
                },
                yaxis: {
                  title: { text: data.value_label },
                  gridcolor: "#292929",
                },
                legend: { orientation: "h" },
                hovermode: "closest",
              }}
              config={{
                responsive: true,
                displaylogo: false,
                scrollZoom: true,
              }}
              useResizeHandler
              style={{ width: "100%" }}
            />

            <p className="footnote">
              Source: {data.source} · {signal}
            </p>
          </article>

          <article className="panel de-section">
            <div className="panel-heading">
              <h2>Descriptive statistics</h2>
              <span className="tag">Selected window</span>
            </div>

            <div className="de-table-scroll">
              <table>
                <thead>
                  <tr>
                    {[
                      "Channel", "Valid samples",
                      "Minimum", "Maximum",
                      "Mean", "Population SD",
                    ].map((h) => <th key={h}>{h}</th>)}
                  </tr>
                </thead>

                <tbody>
                  {data.channels.map((name, i) => {
                    const s = statistics(data.values[i]);

                    return (
                      <tr key={name}>
                        <td style={{
                          color: colors[i % colors.length],
                        }}>
                          {name}
                        </td>
                        <td className="mono">{s?.count ?? 0}</td>
                        <td className="mono">{fmt(s?.min)}</td>
                        <td className="mono">{fmt(s?.max)}</td>
                        <td className="mono">{fmt(s?.mean)}</td>
                        <td className="mono">{fmt(s?.std)}</td>
                      </tr>
                    );
                  })}
                </tbody>
              </table>
            </div>
          </article>

          <article className="panel de-section">
            <div className="panel-heading">
              <h2>Data preview</h2>
              <span className="muted">
                {data.x.length.toLocaleString()} rows
              </span>
            </div>

            <div className="de-table-scroll">
              <table>
                <thead>
                  <tr>
                    <th>Index</th>
                    <th>{data.axis_label}</th>
                    {data.channels.map((name) => (
                      <th key={name}>{name}</th>
                    ))}
                  </tr>
                </thead>

                <tbody>
                  {data.x
                    .slice(page * pageSize, (page + 1) * pageSize)
                    .map((x, j) => {
                      const i = page * pageSize + j;

                      return (
                        <tr key={i}>
                          <td className="mono">
                            {data.row_indices[i]}
                          </td>
                          <td className="mono">{fmt(x)}</td>

                          {data.values.map((v, c) => (
                            <td className="mono" key={c}>
                              {fmt(v[i])}
                            </td>
                          ))}
                        </tr>
                      );
                    })}
                </tbody>
              </table>
            </div>

            <div className="de-pagination">
              <button
                className="de-button"
                disabled={page === 0}
                onClick={() => setPage(page - 1)}
              >
                Previous
              </button>

              <span>Page {page + 1} of {pages}</span>

              <button
                className="de-button"
                disabled={page >= pages - 1}
                onClick={() => setPage(page + 1)}
              >
                Next
              </button>
            </div>
          </article>
        </>
      ) : null}
    </div>
  );
}