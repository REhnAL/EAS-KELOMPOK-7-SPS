import { useEffect, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import Plot from "react-plotly.js";

interface SensorResponse {
  time: number[];
  values: number[];
  sensor: string;
}

const channels = [
  "S1", "S3", "S4", "S5", "S6",
  "S7", "S8", "S9", "S10", "S11",
  "S12", "S13", "S14", "S15", "S16",
];

export default function SensorChart() {
  const [sensor, setSensor] = useState(0);
  const [start, setStart] = useState(0);
  const [count, setCount] = useState(1000);
  const [data, setData] = useState<SensorResponse | null>(null);
  const [error, setError] = useState("");
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    let cancelled = false;

    setLoading(true);
    setError("");

    invoke<SensorResponse>("get_sensor_response", {
      sensor,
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

    return () => {
      cancelled = true;
    };
  }, [sensor, start, count]);

  return (
    <div>
      <div className="chart-controls">
        <label>
          Sensor
          <select
            value={sensor}
            onChange={(e) => setSensor(Number(e.target.value))}
          >
            {channels.map((name, index) => (
              <option key={name} value={index}>
                {name}
              </option>
            ))}
          </select>
        </label>

        <label>
          Window
          <select
            value={count}
            onChange={(e) => setCount(Number(e.target.value))}
          >
            <option value={500}>500 s</option>
            <option value={1000}>1000 s</option>
            <option value={2000}>2000 s</option>
            <option value={5000}>5000 s</option>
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
            onChange={(e) =>
              setStart(
                Math.min(40887, Math.max(0, Number(e.target.value)))
              )
            }
          />
        </label>
      </div>

      {loading ? (
        <div className="empty-chart">Loading sensor data...</div>
      ) : error ? (
        <div className="empty-chart" style={{ color: "#EF4444" }}>
          {error}
        </div>
      ) : data ? (
        <Plot
          data={[
            {
              x: data.time,
              y: data.values,
              type: "scatter",
              mode: "lines",
              name: data.sensor,
              line: {
                color: "#D4D4D4",
                width: 1.5,
              },
            },
          ]}
          layout={{
            autosize: true,
            height: 320,
            paper_bgcolor: "#191919",
            plot_bgcolor: "#191919",
            font: {
              family: "JetBrains Mono",
              color: "#999999",
              size: 10,
            },
            margin: { l: 65, r: 20, t: 20, b: 50 },
            xaxis: {
              title: { text: "Time (s)" },
              gridcolor: "#292929",
              zeroline: false,
            },
            yaxis: {
              title: { text: "Log conductance" },
              gridcolor: "#292929",
              zeroline: false,
            },
          }}
          config={{
            responsive: true,
            displaylogo: false,
            scrollZoom: true,
          }}
          useResizeHandler
          style={{ width: "100%" }}
        />
      ) : null}
    </div>
  );
}