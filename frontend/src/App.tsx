import React, { useEffect, useState } from "react";

type Detection = {
  class_id: number;
  label: string;
  confidence: number;
  x1: number;
  y1: number;
  x2: number;
  y2: number;
};

type DetectionResponse = {
  mode: string;
  disclaimer: string;
  frame_width: number;
  frame_height: number;
  total_objects: number;
  average_confidence: number;
  latency_ms: number;
  estimated_fps: number;
  class_counts: Record<string, number>;
  detections: Detection[];
};

type HealthResponse = {
  status: string;
  weights_available: boolean;
  device: string;
  classes: Record<string, string>;
  historical_benchmarks: {
    eval_952_images: { mAP50: number; mAP50_95: number; f1: number; l4_gpu_fps: number };
    video_1000_frames_l4: { detection_only_fps: number; with_deepsort_fps: number };
  };
};

const ALL_CLASSES = ["car", "truck", "pedestrian", "cyclist"];
const CLASS_COLORS: Record<string, string> = {
  car: "#06B6D4",
  truck: "#F59E0B",
  pedestrian: "#EF4444",
  cyclist: "#22C55E",
};

export default function App() {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [conf, setConf] = useState<number>(0.3);
  const [selectedClasses, setSelectedClasses] = useState<string[]>(ALL_CLASSES);
  const [result, setResult] = useState<DetectionResponse | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState<boolean>(false);

  useEffect(() => {
    fetch("/api/v1/health")
      .then((r) => r.json())
      .then((d: HealthResponse) => setHealth(d))
      .catch(() => setError("Unable to connect to FastAPI backend on /api/v1/health."));
  }, []);

  useEffect(() => {
    const clsParam = encodeURIComponent(selectedClasses.join(","));
    setLoading(true);
    fetch(`/api/v1/example/historical?conf=${conf.toFixed(2)}&classes=${clsParam}`)
      .then((r) => r.json())
      .then((d: DetectionResponse) => {
        setResult(d);
        setError(null);
      })
      .catch(() => setError("Failed to load precomputed historical example."))
      .finally(() => setLoading(false));
  }, [conf, selectedClasses]);

  const toggleClass = (cls: string) => {
    setSelectedClasses((prev) =>
      prev.includes(cls) ? prev.filter((c) => c !== cls) : [...prev, cls]
    );
  };

  const handleUpload = async (ev: React.ChangeEvent<HTMLInputElement>) => {
    const file = ev.target.files?.[0];
    if (!file) return;
    setLoading(true);
    setError(null);
    const fd = new FormData();
    fd.append("file", file);
    fd.append("conf", conf.toFixed(2));
    fd.append("classes", selectedClasses.join(","));
    try {
      const res = await fetch("/api/v1/detect/image", { method: "POST", body: fd });
      const data = await res.json();
      if (!res.ok) {
        setError(data.detail || "Live inference unavailable.");
      } else {
        setResult(data);
      }
    } catch {
      setError("Network error while sending image to /api/v1/detect/image.");
    } finally {
      setLoading(false);
    }
  };

  const handleExportCsv = async () => {
    if (!result) return;
    const res = await fetch("/api/v1/export/csv", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ detections: result.detections }),
    });
    const blob = await res.blob();
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = "kitti_detections.csv";
    a.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="shell">
      <header className="topbar">
        <div>
          <h1>Autonomous Perception Console</h1>
          <p className="subtitle">Experimental React + TypeScript + FastAPI Flagship Workspace</p>
        </div>
        <span className={`pill ${health?.weights_available ? "pill-ok" : "pill-off"}`}>
          {health?.weights_available ? "Live Weights Active" : "Live Weights Unavailable (HF_TOKEN Required)"}
        </span>
      </header>

      <section className="banner">
        <strong>Precomputed Example — Historical GPU Inference:</strong>{" "}
        {result?.disclaimer || "Historical NVIDIA L4 KITTI frame overlays. Live upload requires HF_TOKEN on the FastAPI server."}
      </section>

      {error && <div className="alert-error" role="alert">{error}</div>}

      <section className="controls">
        <label className="control-block">
          <span>Confidence Threshold: <strong>{conf.toFixed(2)}</strong></span>
          <input
            type="range"
            min={0.1}
            max={0.95}
            step={0.05}
            value={conf}
            onChange={(e) => setConf(parseFloat(e.target.value))}
          />
        </label>

        <div className="control-block">
          <span>KITTI 4-Class Filter</span>
          <div className="chips">
            {ALL_CLASSES.map((cls) => (
              <button
                key={cls}
                type="button"
                className={`chip ${selectedClasses.includes(cls) ? "chip-on" : ""}`}
                onClick={() => toggleClass(cls)}
              >
                {cls}
              </button>
            ))}
          </div>
        </div>

        <label className="control-block">
          <span>Upload Image (Live API)</span>
          <input type="file" accept="image/png,image/jpeg,image/webp" onChange={handleUpload} />
        </label>
      </section>

      <main className="grid">
        <div className="canvas-card">
          <div className="card-head">
            <h2>Perception SVG Overlay Canvas ({result?.frame_width ?? 1242}×{result?.frame_height ?? 375})</h2>
            <button type="button" className="btn" onClick={handleExportCsv} disabled={!result || result.detections.length === 0}>
              Export CSV
            </button>
          </div>
          {loading ? (
            <p className="muted">Updating validated detections...</p>
          ) : (
            <svg viewBox={`0 0 ${result?.frame_width ?? 1242} ${result?.frame_height ?? 375}`} className="svg-canvas" aria-label="KITTI perception overlay canvas">
              <rect width="100%" height="46%" fill="#1E293B" />
              <rect y="46%" width="100%" height="54%" fill="#0F172A" />
              <line x1="621" y1="175" x2="621" y2="375" stroke="#475569" strokeWidth="4" strokeDasharray="16 14" />
              {result?.detections.map((d, idx) => (
                <g key={idx}>
                  <rect
                    x={d.x1}
                    y={d.y1}
                    width={Math.max(1, d.x2 - d.x1)}
                    height={Math.max(1, d.y2 - d.y1)}
                    fill="none"
                    stroke={CLASS_COLORS[d.label] || "#38BDF8"}
                    strokeWidth="3"
                  />
                  <text
                    x={d.x1 + 4}
                    y={Math.max(18, d.y1 - 6)}
                    fill={CLASS_COLORS[d.label] || "#38BDF8"}
                    fontSize="16"
                    fontWeight="700"
                  >
                    {d.label} {(d.confidence * 100).toFixed(0)}%
                  </text>
                </g>
              ))}
            </svg>
          )}
        </div>

        <aside className="stats-card">
          <h2>Validated Frame Telemetry</h2>
          <div className="kpi-grid">
            <div className="kpi"><span>Filtered Objects</span><strong>{result?.total_objects ?? 0}</strong></div>
            <div className="kpi"><span>Avg Confidence</span><strong>{((result?.average_confidence ?? 0) * 100).toFixed(1)}%</strong></div>
            <div className="kpi"><span>Historical L4 Eval</span><strong>104.47 FPS</strong></div>
            <div className="kpi"><span>1k Video (+DeepSORT)</span><strong>39.60 FPS</strong></div>
          </div>

          <h3>Per-Class Counts</h3>
          <ul className="counts">
            {ALL_CLASSES.map((c) => (
              <li key={c}><span>{c}</span><strong>{result?.class_counts?.[c] ?? 0}</strong></li>
            ))}
          </ul>

          <h3>Detection Table</h3>
          {result && result.detections.length > 0 ? (
            <table className="det-table">
              <thead><tr><th>Class</th><th>Conf</th><th>BBox (x1,y1,x2,y2)</th></tr></thead>
              <tbody>
                {result.detections.map((d, i) => (
                  <tr key={i}>
                    <td>{d.label}</td>
                    <td>{(d.confidence * 100).toFixed(1)}%</td>
                    <td>{Math.round(d.x1)}, {Math.round(d.y1)}, {Math.round(d.x2)}, {Math.round(d.y2)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : (
            <p className="muted">No objects match active confidence &amp; class filters.</p>
          )}
        </aside>
      </main>
    </div>
  );
}
