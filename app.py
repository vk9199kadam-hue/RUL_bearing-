"""Lightweight Cross-Condition Bearing RUL Prediction Web Interface.

Serves a real-time dashboard at http://127.0.0.1:8501 for uploading FEMTO/XJTU-SY
vibration CSV files (or loading a sample from datasate/FEMTOBearingDataSet),
inspecting the 20 extracted Health Indicators, and predicting Remaining Useful Life.
"""

import io
import json
import os
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Tuple

import joblib
import numpy as np
import torch

from bearing_rul_pipeline import (
    LightweightBearingRULNet,
    extract_bearing_health_indicators,
)

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_SAMPLE = os.path.join(
    PROJECT_ROOT,
    "datasate",
    "FEMTOBearingDataSet",
    "Full_Test_Set",
    "Bearing1_4",
    "acc_00001.csv",
)
SAMPLE_CSV = (
    _DEFAULT_SAMPLE
    if os.path.exists(_DEFAULT_SAMPLE)
    else os.path.join(PROJECT_ROOT, "sample_data", "Bearing1_4_acc_00001.csv")
)
CKPT_PATH = os.path.join(PROJECT_ROOT, "bearing_rul_model.pt")
_DEFAULT_SCALER = os.path.join(
    PROJECT_ROOT, "datasate", "FEMTOBearingDataSet", "scaler_1_[1, 2].pkl"
)
SCALER_PATH = (
    _DEFAULT_SCALER
    if os.path.exists(_DEFAULT_SCALER)
    else os.path.join(PROJECT_ROOT, "sample_data", "scaler_1_[1, 2].pkl")
)
SCALER = joblib.load(SCALER_PATH) if os.path.exists(SCALER_PATH) else None

FEATURE_NAMES = [
    "RMS",
    "Peak",
    "Peak-to-Peak",
    "Crest Factor",
    "Shape Factor",
    "Kurtosis",
    "Skewness",
    "Spectral Mean Freq",
    "Spectral RMS Freq",
    "Log Spectral Energy",
]

# Initialize lightweight model (load saved weights if available)
MODEL = LightweightBearingRULNet(num_features=20, hidden_dim=32)
if os.path.exists(CKPT_PATH):
    MODEL.load_state_dict(torch.load(CKPT_PATH, map_location="cpu"))
MODEL.eval()


def parse_vibration_csv(csv_text: str) -> np.ndarray:
    """Parse 6-column FEMTO CSV or 2-column (H, V) CSV into `(N, 2)` float32 array."""
    lines = [ln.strip() for ln in csv_text.strip().splitlines() if ln.strip()]
    # Skip header if non-numeric
    first_parts = lines[0].replace(";", ",").split(",")
    try:
        float(first_parts[-1])
    except ValueError:
        lines = lines[1:]

    rows = []
    for ln in lines:
        parts = ln.replace(";", ",").split(",")
        if len(parts) >= 6:
            rows.append([float(parts[4]), float(parts[5])])
        elif len(parts) >= 2:
            rows.append([float(parts[0]), float(parts[1])])
    if not rows:
        raise ValueError("No valid vibration rows found in CSV.")
    return np.array(rows, dtype=np.float32)


def predict_from_vibration(
    vib: np.ndarray, window_size: int = 2560, seq_len: int = 5
) -> dict:
    """Window vibration `(N, 2)`, extract 20 HIs, and run RUL inference."""
    n = vib.shape[0]
    if n < window_size:
        # Pad if shorter than 1 window
        pad = np.zeros((window_size - n, 2), dtype=np.float32)
        vib = np.vstack([vib, pad])
    num_win = vib.shape[0] // window_size
    windows = vib[: num_win * window_size].reshape(num_win, window_size, 2)

    # Standardize using the FEMTO training scaler when available
    if SCALER is not None:
        windows_norm = SCALER.transform(windows.reshape(-1, 2)).reshape(
            num_win, window_size, 2
        ).astype(np.float32)
    else:
        mean = windows.mean(axis=(0, 1), keepdims=True)
        std = windows.std(axis=(0, 1), keepdims=True) + 1e-8
        windows_norm = (windows - mean) / std

    dummy_targets = np.zeros((num_win,), dtype=np.float32)
    hi_matrix, _ = extract_bearing_health_indicators(windows_norm, dummy_targets)

    # Build sequence of length `seq_len` (repeat last window if num_win < seq_len)
    if num_win < seq_len:
        pad_seq = np.repeat(hi_matrix[-1:, :], seq_len - num_win, axis=0)
        seq = np.vstack([hi_matrix, pad_seq])
    else:
        seq = hi_matrix[-seq_len:]

    # Shape: (1, 20, seq_len)
    x_tensor = torch.from_numpy(seq.T[None, :, :])
    t0 = time.perf_counter()
    with torch.no_grad():
        raw_pred = float(MODEL(x_tensor).item())
    latency_ms = (time.perf_counter() - t0) * 1000.0

    rul_pct = max(0.0, min(100.0, raw_pred * 100.0))
    if rul_pct >= 60.0:
        status = "Healthy"
    elif rul_pct >= 25.0:
        status = "Warning (Degrading)"
    else:
        status = "Critical (Near Failure)"

    latest_hi = hi_matrix[-1].tolist()
    hi_pairs = []
    for i, name in enumerate(FEATURE_NAMES):
        hi_pairs.append(
            {
                "name": name,
                "horizontal": round(latest_hi[2 * i], 4),
                "vertical": round(latest_hi[2 * i + 1], 4),
            }
        )

    # Downsample raw signal for chart display
    step = max(1, vib.shape[0] // 250)
    preview_h = vib[::step, 0].round(4).tolist()
    preview_v = vib[::step, 1].round(4).tolist()

    return {
        "rul_percent": round(rul_pct, 2),
        "raw_rul_score": round(raw_pred, 4),
        "status": status,
        "latency_ms": round(latency_ms, 3),
        "num_samples": int(n),
        "num_windows": int(num_win),
        "model_params": sum(p.numel() for p in MODEL.parameters()),
        "weights_loaded": os.path.exists(CKPT_PATH),
        "health_indicators": hi_pairs,
        "signal_preview": {"h": preview_h, "v": preview_v},
    }


HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Bearing RUL Prediction — Real-Time Interface</title>
  <style>
    :root {
      --bg: #0b1020; --card: #121a30; --border: #233055;
      --text: #e6ecff; --muted: #8ea0c8; --accent: #4f8cff;
      --ok: #22c55e; --warn: #f59e0b; --crit: #ef4444;
    }
    * { box-sizing: border-box; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; }
    body { margin: 0; background: var(--bg); color: var(--text); padding: 24px; }
    .container { max-width: 1100px; margin: 0 auto; }
    h1 { margin: 0 0 6px; font-size: 24px; }
    .subtitle { color: var(--muted); margin-bottom: 20px; font-size: 14px; }
    .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 16px; margin-bottom: 20px; }
    .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 18px; }
    .label { color: var(--muted); font-size: 12px; text-transform: uppercase; letter-spacing: .06em; }
    .value { font-size: 32px; font-weight: 700; margin-top: 6px; }
    .badge { display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 13px; font-weight: 600; margin-top: 8px; }
    .controls { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; }
    button { background: var(--accent); color: #fff; border: none; border-radius: 8px; padding: 10px 16px; font-weight: 600; cursor: pointer; }
    button.secondary { background: #1e2a4a; border: 1px solid var(--border); }
    button:hover { opacity: 0.92; }
    input[type=file] { color: var(--muted); }
    table { width: 100%; border-collapse: collapse; margin-top: 10px; font-size: 14px; }
    th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); }
    th { color: var(--muted); font-weight: 600; }
    canvas { width: 100%; height: 180px; background: #090e1c; border-radius: 8px; margin-top: 10px; }
    .note { color: var(--muted); font-size: 12px; margin-top: 10px; }
  </style>
</head>
<body>
  <div class="container">
    <h1>Cross-Condition Bearing RUL Prediction</h1>
    <div class="subtitle">Lightweight Conv1D + GRU (7,937+ params) • 2-Channel Vibration (Horizontal &amp; Vertical) → 20 Health Indicators</div>

    <div class="card" style="margin-bottom: 20px;">
      <div class="controls">
        <input type="file" id="csvFile" accept=".csv" />
        <button onclick="uploadCSV()">Predict from Uploaded CSV</button>
        <button class="secondary" onclick="runSample()">Load FEMTO Bearing1_4 Sample (acc_00001.csv)</button>
      </div>
      <div class="note" id="fileInfo">Ready. Upload a 2-channel or 6-column FEMTO CSV, or click "Load FEMTO Bearing1_4 Sample".</div>
    </div>

    <div class="grid">
      <div class="card">
        <div class="label">Predicted Remaining Useful Life</div>
        <div class="value" id="rulPct">-- %</div>
        <div class="badge" id="statusBadge" style="background:#1e2a4a;">Waiting for input</div>
      </div>
      <div class="card">
        <div class="label">Real-Time Inference Latency</div>
        <div class="value" id="latency">-- ms</div>
        <div class="note" id="modelInfo">Model: LightweightBearingRULNet</div>
      </div>
      <div class="card">
        <div class="label">Input Vibration Summary</div>
        <div class="value" id="samplesCount">--</div>
        <div class="note" id="windowsInfo">Windows processed: --</div>
      </div>
    </div>

    <div class="card" style="margin-bottom: 20px;">
      <div class="label">Vibration Waveform Preview (Blue: Horizontal, Green: Vertical)</div>
      <canvas id="waveCanvas" width="1000" height="180"></canvas>
    </div>

    <div class="card">
      <div class="label">Extracted Health Indicators (20 Features = 10 × 2 Channels)</div>
      <table>
        <thead>
          <tr><th>Health Indicator</th><th>Horizontal (Ch 0)</th><th>Vertical (Ch 1)</th></tr>
        </thead>
        <tbody id="hiBody">
          <tr><td colspan="3" style="color:var(--muted);">Run a prediction to view extracted features.</td></tr>
        </tbody>
      </table>
    </div>
  </div>

  <script>
    function drawWave(h, v) {
      const canvas = document.getElementById('waveCanvas');
      const ctx = canvas.getContext('2d');
      const w = canvas.width, ht = canvas.height;
      ctx.clearRect(0, 0, w, ht);
      const all = h.concat(v);
      const maxAbs = Math.max(0.01, ...all.map(Math.abs));
      const plot = (arr, color) => {
        ctx.strokeStyle = color;
        ctx.lineWidth = 1.5;
        ctx.beginPath();
        arr.forEach((val, idx) => {
          const x = (idx / Math.max(1, arr.length - 1)) * w;
          const y = ht / 2 - (val / maxAbs) * (ht * 0.42);
          if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
        });
        ctx.stroke();
      };
      plot(h, '#4f8cff');
      plot(v, '#22c55e');
    }

    function renderResult(data, sourceLabel) {
      document.getElementById('rulPct').textContent = data.rul_percent + ' %';
      const badge = document.getElementById('statusBadge');
      badge.textContent = data.status;
      badge.style.background = data.rul_percent >= 60 ? '#14532d' : (data.rul_percent >= 25 ? '#78350f' : '#7f1d1d');
      document.getElementById('latency').textContent = data.latency_ms + ' ms';
      document.getElementById('modelInfo').textContent =
        `Params: ${data.model_params.toLocaleString()} | Trained weights: ${data.weights_loaded ? 'Loaded' : 'Uninitialized (run training to save)'}`;
      document.getElementById('samplesCount').textContent = data.num_samples.toLocaleString() + ' pts';
      document.getElementById('windowsInfo').textContent = `Windows processed: ${data.num_windows} (2560 pts/win)`;
      document.getElementById('fileInfo').textContent = `Analyzed: ${sourceLabel}`;

      const tbody = document.getElementById('hiBody');
      tbody.innerHTML = data.health_indicators.map(row =>
        `<tr><td>${row.name}</td><td>${row.horizontal}</td><td>${row.vertical}</td></tr>`
      ).join('');

      drawWave(data.signal_preview.h, data.signal_preview.v);
    }

    async function runSample() {
      const res = await fetch('/api/sample');
      const data = await res.json();
      if (data.error) { alert(data.error); return; }
      renderResult(data, 'FEMTO Bearing1_4 / acc_00001.csv');
    }

    async function uploadCSV() {
      const input = document.getElementById('csvFile');
      if (!input.files.length) { alert('Please select a CSV file first.'); return; }
      const text = await input.files[0].text();
      const res = await fetch('/api/predict', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ csv: text })
      });
      const data = await res.json();
      if (data.error) { alert(data.error); return; }
      renderResult(data, input.files[0].name);
    }
  </script>
</body>
</html>
"""


class DashboardHandler(BaseHTTPRequestHandler):
    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self) -> None:
        if self.path == "/" or self.path == "/index.html":
            body = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        elif self.path == "/api/sample":
            if not os.path.exists(SAMPLE_CSV):
                self._send_json({"error": f"Sample CSV not found at {SAMPLE_CSV}"}, 404)
                return
            with open(SAMPLE_CSV, "r", encoding="utf-8") as f:
                vib = parse_vibration_csv(f.read())
            self._send_json(predict_from_vibration(vib))
        else:
            self._send_json({"error": "Not found"}, 404)

    def do_POST(self) -> None:
        if self.path == "/api/predict":
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length).decode("utf-8")
            try:
                data = json.loads(raw)
                vib = parse_vibration_csv(data["csv"])
                self._send_json(predict_from_vibration(vib))
            except Exception as exc:
                self._send_json({"error": str(exc)}, 400)
        else:
            self._send_json({"error": "Not found"}, 404)


def main() -> None:
    host, port = "127.0.0.1", 8501
    server = HTTPServer((host, port), DashboardHandler)
    print(f"Bearing RUL Interface running at http://{host}:{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
