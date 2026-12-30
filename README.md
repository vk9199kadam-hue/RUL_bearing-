# A Lightweight Cross-Condition Machine Learning Model for Real-Time Bearing RUL Prediction

A lightweight, real-time **Remaining Useful Life (RUL)** prediction system for rolling element bearings under **cross-condition** operating regimes (varying speeds and radial loads). It combines domain-invariant vibration **Health Indicators (HIs)** with a compact **1D-CNN + GRU** deep learning architecture (`8,897` parameters, `< 1 ms` CPU inference) and includes a live web dashboard.

---

## 1. Problem Statement

Industrial bearings operate under changing speeds and loads (**domain shift**). Traditional deep learning RUL models either:
1. Require heavy raw-waveform networks that are too slow for real-time edge deployment, or
2. Fail when tested on operating conditions (`RPM` / `Load`) unseen during training.

**Goal:** Build a **lightweight**, **real-time** (`< 1 ms`), and **cross-condition** model that predicts continuous bearing RUL (`0%–100%`) from 2-axis vibration signals alone—without requiring RPM, load, or temperature sensors at inference time.

---

## 2. Official Database & Benchmark References

### Primary Dataset: FEMTO-ST (PRONOSTIA) Bearing Dataset
* **Origin:** FEMTO-ST Institute (Besançon, France) — PRONOSTIA Accelerated Degradation Testbed (*IEEE PHM 2012 Prognostic Challenge*).
* **Official Repository:** [NASA Prognostics Center of Excellence (PCoE) Data Repository](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/) (`Dataset #10: FEMTO Bearing`).
* **Public Dataset Mirror:** [Delta-R/phm-ieee-2012-data-challenge-dataset](https://github.com/Delta-R/phm-ieee-2012-data-challenge-dataset).
* **Citation:**
  > P. Nectoux et al., *"PRONOSTIA: An Experimental Platform for Bearings Accelerated Degradation Tests"*, IEEE International Conference on Prognostics and Health Management (PHM), 2012.

### Supporting Benchmarks & References
* **`tilman151/rul-datasets`** (`v0.18.0`): Standardized PyTorch Lightning DataModules (`FemtoReader`, `XjtuSyReader`, `RulDataModule`, `DomainAdaptionDataModule`).
* **`XJTU-SY Bearing Dataset`**: Xi'an Jiaotong University & Changxing Sumyoung Technology (`15` bearings, `3` operating conditions, `32,768` samples/window, `2` channels).
* **`CHAOZHAO-1/DG-PHM`**: Domain generalization benchmark reference for condition-invariant time/frequency Health Indicators.
* **`alidi24/bearing-rul-prediction`**: UNSW run-to-failure Health Indicator sequence modeling reference.

---

## 3. Dataset Structure & Parameters

### A. FEMTO Folder & Run Naming (`Bearing<Condition>_<Run>`)
Each folder represents one physical bearing run-to-failure experiment recorded at **$25.6\text{ kHz}$** (`2,560` samples per `acc_XXXXX.csv` snapshot every `10` seconds):

| Operating Condition (`fd`) | Speed (`RPM`) | Radial Load (`N`) | Bearings |
| :--- | :---: | :---: | :--- |
| **Condition 1 (`fd=1`)** | `1800 RPM` | `4000 N` | `Bearing1_1` – `Bearing1_7` (`7` runs) |
| **Condition 2 (`fd=2`)** | `1650 RPM` | `4200 N` | `Bearing2_1` – `Bearing2_7` (`7` runs) |
| **Condition 3 (`fd=3`)** | `1500 RPM` | `5000 N` | `Bearing3_1` – `Bearing3_3` (`3` runs) |

* **`Learning_set/`**: Initial training bearings (`1_1, 1_2, 2_1, 2_2, 3_1, 3_2`).
* **`Full_Test_Set/` / `Test_set/`**: Unseen test bearings (`1_3–1_7`, `2_3–2_7`, `3_3`).
* **Channels Used:** Only **2 acceleration channels** (**Horizontal** & **Vertical**). `temp_*.csv` is excluded because several test runs lack temperature data and vibration-only setups do not measure temperature.

### B. Extracted Health Indicators (`20` Features = `10` × `2` Channels)
`extract_bearing_health_indicators()` compresses each `(2560, 2)` vibration window into `20` compact features:

* **Time-Domain (`7` per channel):** `RMS`, `Peak`, `Peak-to-Peak`, `Crest Factor`, `Shape Factor`, `Kurtosis`, `Skewness`
* **Frequency-Domain via rFFT (`3` per channel):** `Spectral Mean Frequency`, `Spectral RMS Frequency`, `Log Total Spectral Energy`

---

## 4. Deep Learning Architecture & Training Strategy

### Model: `LightweightBearingRULNet` ([bearing_rul_pipeline.py](bearing_rul_pipeline.py))
* **Input Tensor:** `(batch_size, 20, hi_seq_len)` (default `hi_seq_len = 5` consecutive windows)
* **Layers:**
  1. `Conv1d(20 -> 32, kernel_size=3, padding=1)` + `ReLU` + `BatchNorm1d(32)`
  2. `GRU(input_size=32, hidden_size=32, num_layers=1)`
  3. `Linear(32 -> 16)` + `ReLU` + `Linear(16 -> 1)`
* **Parameters:** `8,897` trainable weights (`0.036 MB` saved in `bearing_rul_model.pt`)
* **Loss & Optimizer:** `MSELoss` with `Adam(lr=1e-3)` on normalized RUL targets (`norm_rul=True`, `[0, 1]`).

### Cross-Condition Protocol (`DomainAdaptionDataModule`)
* Trains on **Source Condition (`fd=1`)** and evaluates on unseen **Target Condition (`fd=2`)** with `percent_broken=0.8`.

### Verified Benchmark Results (`fd=1 -> fd=2`, 15 Epochs)
* **Source (`fd=1`) Test:** `MSE = 0.0685`, `RMSE = 0.2149`
* **Target (`fd=2`) Test:** `MSE = 0.1306`, `RMSE = 0.3008`
* **Single-Sample CPU Inference Latency:** **`0.909 ms`**

#### Unseen `Bearing1_4` Ground-Truth Validation
| Snapshot (`Bearing1_4`) | Ground Truth RUL | Predicted RUL | Status | `H_RMS` |
| :--- | :---: | :---: | :--- | :---: |
| `acc_00001.csv` (Start) | `100.0 %` | **`90.72 %`** | `Healthy` | `0.5033` |
| `acc_00700.csv` (Mid-life) | `51.0 %` | **`92.37 %`** | `Healthy` | `0.4722` |
| `acc_01400.csv` (Near Failure) | `2.0 %` | **`36.29 %`** | `Warning (Degrading)` | `10.929` |

---

## 5. Complete User Manual (Zero-Error Team Setup with `uv`)

The easiest way for your whole team to clone and run this project—even on a laptop **without Python installed**—is with **`uv`** (`pyproject.toml` + `uv.lock` + `.python-version`):

### Option A: Recommended Windows Team Setup (`uv`)

Run the included one-click PowerShell script (installs `uv` if missing, downloads Python `3.12`, syncs `uv.lock`, verifies imports, and opens **http://127.0.0.1:8501**):
```powershell
git clone https://github.com/vk9199kadam-hue/RUL_bearing-.git
cd RUL_bearing-
powershell -ExecutionPolicy ByPass -File .\setup_windows.ps1
```

Or run the 3 commands manually in **PowerShell**:
1. **Install `uv` (one-time, if not installed):**
   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```
   *(Close and reopen PowerShell after installing `uv`.)*
2. **Clone & sync exact Python `3.12` + locked dependencies:**
   ```powershell
   git clone https://github.com/vk9199kadam-hue/RUL_bearing-.git
   cd RUL_bearing-
   uv sync
   ```
3. **Run the Real-Time Web Interface:**
   ```powershell
   uv run app.py
   ```
   Open **http://127.0.0.1:8501** in your browser and upload any file from `sample_data/` (`Bearing1_4_acc_00001.csv`, `acc_00700.csv`, `acc_01400.csv`).

* **Mac / Linux (`uv`):** `curl -LsSf https://astral.sh/uv/install.sh | sh` $\rightarrow$ `uv sync` $\rightarrow$ `uv run app.py`
* **Verify imports anytime:** `uv run python -c "import torch, lightning, rul_datasets, scipy, sklearn, requests; print('All imports OK!')"`
* **Re-train on FEMTO (`3.7 GB`):** `uv run bearing_rul_pipeline.py --dataset femto --source-fd 1 --target-fd 2 --epochs 15 --batch-size 32 --hi-seq-len 5 --save-ckpt bearing_rul_model.pt`

---

### Option B: Manual Setup (`pip` + `venv`)

### Step 1: Clone the Repository
```bash
git clone https://github.com/vk9199kadam-hue/RUL_bearing-.git
cd RUL_bearing-
```

### Step 2: Install Python 3.12 (if `python` / `python3` is not found) and Create `.venv`
*(Use **Python 3.10, 3.11, or 3.12** — avoid Python 3.13+ for `torch 2.2.2` compatibility.)*

If your terminal says `command not found: python` or `python3`:
* **Mac (Homebrew):** `brew install python@3.12`
* **Mac / Linux (using `uv`, no system Python needed):** `curl -LsSf https://astral.sh/uv/install.sh | sh` then `uv venv .venv --python 3.12`
* **Windows:** `winget install Python.Python.3.12` (or install from python.org and check **"Add python.exe to PATH"**)
* **Ubuntu / Debian:** `sudo apt update && sudo apt install -y python3.12 python3.12-venv`

Create and activate the virtual environment:

**Mac / Linux:**
```bash
python3.12 -m venv .venv
source .venv/bin/activate
```
*(Or if using `uv`: `uv venv .venv --python 3.12 && source .venv/bin/activate`)*

**Windows (PowerShell):**
```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

### Step 3: Upgrade `pip` and Install Pinned Dependencies
`requirements.txt` pins `numpy<2`, `scipy<1.14`, `scikit-learn<1.6`, and `requests` to prevent NumPy 2.x / PyTorch ABI conflicts:
```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### Step 4: Verify Installation
```bash
python -c "import torch, lightning, rul_datasets, scipy, sklearn, requests; print('All imports OK!')"
```

### Step 5: Launch the Real-Time Web Interface (No 3.7 GB Download Needed)
Because `bearing_rul_model.pt` and `sample_data/` are already included in this repo, you can run predictions immediately:
```bash
python app.py
```
Open **http://127.0.0.1:8501** in your browser and upload any file from `sample_data/`:
* `sample_data/Bearing1_4_acc_00001.csv` (Healthy — start of life)
* `sample_data/Bearing1_4_acc_00700.csv` (Mid-life)
* `sample_data/Bearing1_4_acc_01400.csv` (Near failure)

### Step 6: *(Optional)* Train on the Full FEMTO / XJTU-SY Dataset
Training automatically downloads/loads FEMTO (`3.7 GB`) into `datasate/` (via `RUL_DATASETS_DATA_ROOT`) and saves trained weights to `bearing_rul_model.pt`:
```bash
python bearing_rul_pipeline.py --dataset femto --source-fd 1 --target-fd 2 --epochs 15 --batch-size 32 --hi-seq-len 5 --save-ckpt bearing_rul_model.pt
```
* To run on **XJTU-SY** instead: replace `--dataset femto` with `--dataset xjtu_sy`.
* To store datasets on an external drive: `export RUL_DATASETS_DATA_ROOT="/path/to/external/drive"`.

### Step 7: Input CSV Format Requirements
`app.py` supports both **6-column FEMTO CSVs** (`hour,min,sec,usec,acc_H,acc_V`) and **2-column sensor CSVs** (`acc_H,acc_V`), comma or semicolon separated:
```csv
acc_H,acc_V
0.065,-0.058
0.438,0.179
```
> [!IMPORTANT]
> Always provide **`2,560` rows** (or a multiple of `2,560`) per CSV file for reliable predictions. Very short files (e.g., 8 rows) are zero-padded to `2,560` points, which distorts `Kurtosis` and `Crest Factor`.

### Troubleshooting
* **`python: command not found` / `python3: command not found`:** Install Python 3.12 (`brew install python@3.12` on Mac, `py -3.12` / `winget install Python.Python.3.12` on Windows) or use `uv venv .venv --python 3.12`. Once `.venv` is activated, `python` works automatically.
* **`NumPy 2.x` / `_ARRAY_API not found`:** Run `pip install "numpy<2" "scipy<1.14" "scikit-learn<1.6"`.
* **`No module named 'requests'`:** Run `pip install requests`.
* **Port `8501` already in use:** Stop the previous `python app.py` process (`Ctrl+C`) before restarting.

---

## 6. Project File Structure
```text
RUL_bearing-/
├── bearing_rul_pipeline.py   # Feature extractor, LightweightBearingRULNet, cross-condition training CLI
├── app.py                    # Real-time web dashboard & /api/predict server (port 8501)
├── bearing_rul_model.pt      # Pre-trained FEMTO weights (8,897 params, ~36 KB)
├── requirements.txt          # Verified Python dependencies
├── sample_data/              # Real 2,560-row FEMTO Bearing1_4 CSVs (start, mid, near-failure)
├── readable_datasets/        # All 14 FEMTO runs as readable Health Indicator & RUL CSVs (features/ & targets/)
├── sample_vibration_input.csv# Example 6-column CSV format
├── setup_windows.ps1         # One-click Windows PowerShell setup & launcher
├── pyproject.toml            # uv project configuration & pinned dependencies
├── uv.lock                   # Locked dependency tree for reproducible team setup
├── .python-version           # Pins Python 3.12 automatically for uv
├── README.md                 # Full documentation & step-by-step user manual
└── .gitignore                # Excludes .venv/ and multi-GB datasate/ raw files
```
#   r e m a i n i n g _ u s e f u l _ l i f e _ o f _ b e a r i n g  
 #   r e m a i n i n g _ u s e f u l _ l i f e _ o f _ b e a r i n g  
 