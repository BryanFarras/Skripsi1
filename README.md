# AI Music Detector: Explainable AI & Multi-Stem Audio Forensic System

[![Python](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.100%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.3%2B-F7931E?logo=scikitlearn&logoColor=white)](https://scikit-learn.org/)
[![Explainable AI](https://img.shields.io/badge/XAI-TreeSHAP%20Enabled-4285F4?logo=google&logoColor=white)](https://shap.readthedocs.io/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Demucs%20v4-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License: CC BY-NC-SA 4.0](https://img.shields.io/badge/License-CC_BY--NC--SA_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc-sa/4.0/)

An end-to-end, scientifically validated audio forensic framework and REST service designed to detect **open-source AI-generated synthetic music** (_Spoof_: **ACE-Step v1.5**, **HeartMuLa**, **DiffRhythm**, and **Muse**) versus **authentic human studio & traditional recordings** (_Bona-fide_: **MUSDB18** & Indonesian traditional instruments).

Unlike conventional "black-box" deep learning models, this system provides full transparency using **120-dimensional Digital Signal Processing (DSP) acoustic & sub-audio envelope modulation feature extraction** under **EBU R128 (-14.0 LUFS) loudness normalization** paired with **Explainable AI (TreeSHAP)** and a benchmarked **PyTorch Residual MLP (`DeepAudioClassifier`)**, producing quantitative feature attributions and objective forensic diagnostic summaries suitable for both lay listeners and forensic specialists.

---

## Table of Contents

1. [Key Capabilities & Innovations](#key-capabilities--innovations)
2. [Academic Benchmarks & Evaluation](#academic-benchmarks--evaluation)
3. [120-D Acoustic & Modulation Feature Taxonomy](#120-d-acoustic--modulation-feature-taxonomy)
4. [Explainable AI (TreeSHAP) Diagnostics](#explainable-ai-treeshap-diagnostics)
5. [Repository Structure](#repository-structure)
6. [Quickstart & Installation](#quickstart--installation)
7. [Running the Application](#running-the-application)
8. [Machine Learning & PyTorch Workflow (CLI)](#machine-learning--pytorch-workflow-cli)
9. [Stem Separation Tool](#stem-separation-tool)
10. [REST API Documentation](#rest-api-documentation)
11. [Citation & Academic Context](#citation--academic-context)

---

## Key Capabilities & Innovations

- **Inherent Domain Interpretability (120-D)**: Extracts 120 physical acoustic and sub-audio modulation dimensions per 5.0-second sliding window (50% overlap) at 22,050 Hz mono under EBU R128 (-14.0 LUFS) loudness normalization.
- **Codec Frame-Rate Modulation Signatures**: Captures Hilbert envelope periodicity peaks corresponding to open-source neural audio codecs (`12.5 Hz` HeartCodec, `21.5 Hz` DiffRhythm-VAE, `25.0 Hz` MuCodec, `50.0 Hz` ACE-Step DAC).
- **Strict Anti-Leakage Partitioning**: Uses `GroupShuffleSplit` & 5-Fold `StratifiedGroupKFold` by `track_id` across 3,750 slices (150 unique tracks) guaranteeing 0% song-chunk leakage, plus MP3 128 kbps CBR codec-standardization ablation.
- **Classical + Deep Neural Benchmarking**: Compares 7 tabular ML classifiers (Random Forest, Extra Trees, HistGradientBoosting, LightGBM, SVM, MLP, Logistic Regression) alongside 3 generations of PyTorch neural architectures (`ShallowAudioClassifier` v1 $\to$ `DeepMLPClassifier` v2 $\to$ `DeepAudioClassifier` v3 ResMLP), plus multi-class generator attribution.
- **Explainable AI (XAI) & Adaptive Modes**: Native segment-level TreeSHAP integration ($\bar{\phi}_i = \frac{1}{K}\sum \phi_{k,i}$) with dual **Layman (K2)** and **Expert Forensic (K1)** explanation modes.
- **Multi-Stem Decomposition & Per-Stem XAI**: Integrates Meta's Demucs v4 to break down songs into discrete stems (`mixture`, `vocals`, `drums`, `bass`, `other`) with per-stem TreeSHAP forensic auditing.
- **Cross-Domain Indonesian Traditional Music Generalization**: Zero-shot evaluation on controlled non-vocal Indonesian regional instrument pairs (Gamelan, Rindik Bambu, Sasando, Angklung, Kolintang).

---

## Academic Benchmarks & Evaluation

Evaluated on **3,750 audio segments (5.0s window, 2.5s hop)** across **150 unique tracks** (`2,800` train / `950` test slices) under strict track-level grouping:

### 1. Tabular ML & PyTorch Single-Split Benchmark

| Classifier Model | Accuracy | Balanced Acc | F1-Score | ROC-AUC | Equal Error Rate (EER) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Random Forest (Champion XAI)** | **98.21%** | **97.24%** | **98.79%** | **99.82%** | **2.00%** |
| **PyTorch `DeepAudioClassifier` (v3 ResMLP)** | **97.58%** | **96.69%** | **98.36%** | **99.63%** | **2.34%** |
| **Extra Trees** | 97.05% | 95.17% | 98.02% | 99.48% | 1.46% |
| **HistGradientBoosting** | 96.53% | 93.91% | 97.68% | 99.74% | 1.66% |
| **LightGBM** | 96.32% | 93.77% | 97.54% | 99.73% | 2.07% |
| **Support Vector Machine (RBF)** | 96.00% | 93.81% | 97.32% | 99.49% | 3.30% |
| **Multi-Layer Perceptron (Sklearn)** | 94.95% | 92.07% | 96.62% | 98.14% | 7.51% |
| **Logistic Regression (L2)** | 90.53% | 88.69% | 93.51% | 95.54% | 10.83% |

### 2. Per-Generator Detection Performance (Random Forest Champion)

| Generator / Class | Target Type | Test Slices | Recall / Specificity |
| :--- | :--- | :---: | :---: |
| **ACE-Step v1.5** | AI Spoof (`ACESTEP`) | 200 | 97.50% |
| **DiffRhythm** | AI Spoof (`DIFFRHYTHM`) | 200 | 100.00% |
| **HeartMuLa** | AI Spoof (`HEARTMULA`) | 100 | 100.00% |
| **Muse** | AI Spoof (`MUSE`) | 200 | 100.00% |
| **MUSDB18 Studio** | Bona-fide (`BONAFIDE`) | 250 | 95.20% |

### 3. PyTorch `DeepAudioClassifier` 5-Fold `StratifiedGroupKFold` Validation

- **Mean Accuracy**: `98.67% ± 0.94%` (`Balanced Acc`: `96.67% ± 2.36%`)
- **Mean F1-Score**: `99.18% ± 0.58%` (`ROC-AUC`: `99.97% ± 0.04%`, `EER`: `0.52% ± 0.80%`)

---

## 120-D Acoustic & Modulation Feature Taxonomy

Implemented in [`ml_baseline/features.py`](file:///c:/Users/asus/Documents/SKRIPSI/APPS/MY-AIDETECTOR/ml_baseline/features.py):

| Feature Category | Dims | Parameters | Forensic Significance |
| :--- | :---: | :--- | :--- |
| **MFCC (1–20)** | 40 | `mfcc_1..20_mean`, `std` | Spectral envelope and fine timbral resonance contours (`mfcc_13_mean` is #2 rank). |
| **Delta MFCC (1–20)** | 40 | `delta_mfcc_1..20_mean`, `std` | Micro-transient timbral velocity across frames (`delta_mfcc_12_std` is #5 rank). |
| **Spectral Contrast (Bands 0–5)** | 12 | `spec_contrast_b0..b5_mean`, `std` | Peak-to-valley harmonic contrast across 6 octave bands (100 Hz – 6.4 kHz). |
| **Spectral Rolloff (85%, 95%, 99%)** | 6 | `spec_rolloff85/95/99_mean`, `std` | High-frequency energy ceiling & brickwall cutoff boundaries. |
| **Spectral Centroid & Bandwidth** | 4 | `spec_centroid`, `spec_bandwidth` | Spectral center of mass and frequency dispersion. |
| **Spectral Flatness & Crest Factor** | 4 | `spec_flatness`, `spec_crest` | Diffusion noise floor vs. harmonic tonal sharpness. |
| **Zero-Crossing Rate & RMS Energy** | 4 | `zcr`, `rms_mean`, `rms_std` | Micro-dynamic loudness fluctuation under -14 LUFS (`rms_std` is #1 rank). |
| **High-Frequency Energy Ratios** | 4 | `hf_ratio` (>7.7k), `hf_ratio_9k` (>9k) | Upper air-band energy retention & lossy codec cutoff indicators. |
| **Envelope Modulation Periodicity** | 6 | `mod_peak_12.5/21.5/25/50`, `flatness`, `std` | Hilbert sub-audio envelope signatures of neural audio codec frame rates (`mod_energy_std` is #3 rank). |
| **TOTAL FEATURE DIMENSIONS** | **120** | | Extracted per 5.0-second audio segment at 22,050 Hz |

### Top Acoustic Discriminators (Gini Feature Importance on 120-D Corpus)

1. **`rms_std` (6.84%)**: Micro-dynamic amplitude fluctuation after -14.0 LUFS EBU R128 normalization.
2. **`mfcc_13_mean` (4.76%)**: Mid-high order cepstral envelope resonance contour.
3. **`mod_energy_std` (4.34%)**: Sub-audio Hilbert envelope modulation variance (200 Hz envelope rate).
4. **`rms_mean` (3.83%)**: Effective RMS density / crest factor compression under normalized loudness.
5. **`delta_mfcc_12_std` (3.36%)**: Frame-to-frame cepstral micro-transient velocity variance.

---

## Explainable AI (TreeSHAP) Diagnostics

Implemented in [`ml_baseline/explainability.py`](file:///c:/Users/asus/Documents/SKRIPSI/APPS/MY-AIDETECTOR/ml_baseline/explainability.py):

Based on cooperative game theory (Lundberg & Lee, _Nature Machine Intelligence_ 2020), every 5.0s slice $k$ is explained via exact TreeSHAP and aggregated at track level:

$$\bar{p}_{\text{AI}} = \phi_0 + \sum_{i=1}^{120} \bar{\phi}_i, \quad \bar{\phi}_i = \frac{1}{K}\sum_{k=1}^{K} \phi_{k,i}$$

- $\phi_0$: Population baseline expectation (~0.50).
- $\phi_i(x) > 0$: Acoustic dimensions pushing the prediction towards **AI-Generated (Spoof)**.
- $\phi_i(x) < 0$: Acoustic dimensions proving authentic **Human-Made (Bona-fide)** acoustics.

### Sample Automated Forensic Diagnosis Output:

```json
{
  "verdict": "SPOOF (AI-GENERATED)",
  "confidence_score": 0.631,
  "base_value": 0.5,
  "top_ai_pushing_features": [
    {
      "feature": "spec_contrast_b6_mean",
      "shap_value": 0.1602,
      "raw_value": 63.81,
      "clinical_explanation": "Severe high-frequency (>7.7kHz) contrast compression typical of neural latent diffusion."
    },
    {
      "feature": "mfcc_17_mean",
      "shap_value": 0.0855,
      "raw_value": 16.82,
      "clinical_explanation": "Micro-harmonic spectral envelope distortion from neural vocoding."
    },
    {
      "feature": "spec_rolloff85_mean",
      "shap_value": 0.0362,
      "raw_value": 7030.5,
      "clinical_explanation": "Premature high-frequency roll-off compared to professional studio master recordings."
    }
  ]
}
```

---

## Repository Structure

```
MY-AIDETECTOR/
├── backend/
│   ├── app/
│   │   ├── main.py                     # FastAPI application & startup lifecycle
│   │   ├── config.py                   # Paths, DSP constants, & environment configs
│   │   ├── api/
│   │   │   └── routes.py               # REST endpoints (/api/upload, /api/analyze-local-path, /api/explain)
│   │   ├── services/
│   │   │   ├── audio_loader.py         # Multi-format decoder (WAV, MP3, FLAC, M4A via ffmpeg)
│   │   │   ├── detector_service.py     # DSP heuristics & spectral analysis
│   │   │   ├── stem_service.py         # Neural source separation adapter (Demucs)
│   │   │   └── visualizer_service.py   # Computes FFT, Tonal Balance, & STFT
│   │   └── models/
│   │       └── schemas.py              # Pydantic schemas (Detection, XAI attributions, Stems)
│   ├── exports/                        # High-resolution exported figures (PNG)
│   ├── uploads/                        # Temporary cached audio files (.gitkeep)
│   ├── stems_temp/                     # Temporary decomposed stems (.gitkeep)
│   └── requirements.txt                # Backend dependencies
├── frontend/
│   ├── index.html                      # Forensic dashboard single-page web app
│   ├── css/
│   │   └── style.css                   # Responsive dark-theme forensic styling
│   └── js/
│       ├── app.js                      # Core frontend controller & API client
│       └── visualizer.js               # WebAudio FFT & interactive audio player
├── ml_baseline/
│   ├── config.py                       # Audio hyperparameters (sample_rate=22050, slice_sec=5.0)
│   ├── features.py                     # 120-dimensional DSP & modulation feature extraction engine
│   ├── normalization.py                # MP3 128k CBR codec standardization & EBU R128 (-14 LUFS)
│   ├── benchmark_codec_bias.py         # Codec/loudness ablation & TreeSHAP rank stability benchmark
│   ├── multiclass_attribution.py       # Multi-class generator family attribution experiment
│   ├── dataset.py                      # Temporal slicing & track-level group dataset builder
│   ├── train.py                        # Model trainer & multi-classifier benchmarker
│   ├── evaluate.py                     # EER, ROC-AUC, and Confusion Matrix reporter
│   ├── explainability.py               # TreeSHAP explainer engine (Layman K2 & Expert K1 modes)
│   ├── predict.py                      # Sliding-window inference CLI & Python API
│   ├── baseline_adapter.py             # FastAPI adapter for Random Forest, Multi-Class & PyTorch
│   ├── data/                           # Tabular datasets & controlled Indonesian traditional pairs
│   ├── models/                         # Serialized models (.joblib) & metrics.json
│   └── reports/                        # Markdown & JSON benchmark reports
├── pytorch_training/
│   ├── config.py                       # Hyperparameters for DeepAudioClassifier (120-D input)
│   ├── models/deep_audio_classifier.py # v1 ShallowMLP, v2 DeepMLP, v3 Residual DeepAudioClassifier
│   ├── train.py                        # PyTorch trainer + 5-Fold StratifiedGroupKFold validator
│   ├── plot_training_logs.py           # 300 DPI PNG & vector PDF training/ROC/EER plot generator
│   ├── checkpoints/                    # Trained PyTorch weights (best_deep_audio_classifier.pt)
│   └── reports/                        # PyTorch training & K-Fold CV evaluation report
├── misc/
│   ├── app document/                   # Research notes, model guides, XAI documentation
├── requirements.txt                # Master dependencies specification
├── install_dependencies.bat        # One-click Windows automated dependency installer
├── install_dependencies.ps1        # PowerShell automated installer with CUDA/GPU auto-detection
├── verify_env.py                   # Automated dependency & hardware diagnostic script
├── split_stems.py                  # Standalone 5-stem neural separation CLI
├── run_server.py                   # Python launcher with automatic browser opening
├── run_visualizer.bat              # Windows batch launcher
├── start_app.bat                   # One-click Windows starter
├── start_app.ps1                   # PowerShell launcher
├── test_backend.py                 # Automated end-to-end backend test suite
└── README.md
```

---

## Quickstart & Installation

### 1. Prerequisites

- **Python 3.10+** (tested on Python 3.11, 3.12, and 3.13)
- **FFmpeg** installed and accessible on system `PATH` (mandatory for decoding MP3, M4A, FLAC, and STEM.MP4 containers).
- _(Optional, Highly Recommended)_ **NVIDIA GPU with CUDA 11.8+ / 12.1+** for GPU-accelerated stem separation via Demucs.

### 2. Clone the Repository

```bash
git clone https://github.com/BryanFarras/Skripsi1.git
cd Skripsi1
```

### 3. Environment Setup

#### Option A: Automated Installation (Recommended for Windows)

The repository provides automated installation scripts that handle Python virtual environment creation, FFmpeg detection, NVIDIA CUDA GPU detection, PyTorch acceleration setup, dependency installation, and end-to-end verification in a single step:

**One-Click Batch Launcher:**
```cmd
double-click install_dependencies.bat
```

**PowerShell Launcher:**
```powershell
.\install_dependencies.ps1
```

*Optional installation switches for PowerShell:*
```powershell
# Force CPU-only installation (skip NVIDIA CUDA check):
.\install_dependencies.ps1 -CpuOnly

# Specify CUDA target (e.g. cu121 or cu118, default: cu121):
.\install_dependencies.ps1 -CudaVersion cu121

# Skip PyTorch reinstallation if already present in environment:
.\install_dependencies.ps1 -SkipPyTorch
```

**Run Environment Diagnostics Anytime:**
```powershell
python verify_env.py
```

---

#### Option B: Manual Step-by-Step Installation (Cross-Platform / Linux / macOS)

Follow the steps below to manually configure your environment:

##### Step 1: Create & Activate Virtual Environment

**Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\activate
```

**Linux / macOS (Bash):**

```bash
python3 -m venv .venv
source .venv/bin/activate
```

##### Step 2: Install FFmpeg (If not already installed)

- **Windows (winget):** `winget install Gyan.FFmpeg`
- **Windows (Chocolatey):** `choco install ffmpeg`
- **macOS (Homebrew):** `brew install ffmpeg`
- **Ubuntu/Debian:** `sudo apt update && sudo apt install -y ffmpeg`

_Verify by running `ffmpeg -version` in your terminal._

##### Step 3: Install PyTorch (Demucs & Neural Processing Backend)

Choose the command matching your hardware setup:

- **NVIDIA GPU (CUDA 12.1+ - Recommended):**
  ```powershell
  pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu121
  ```
- **NVIDIA GPU (CUDA 11.8):**
  ```powershell
  pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu118
  ```
- **CPU-Only (No NVIDIA GPU):**
  ```powershell
  pip install torch torchaudio
  ```

##### Step 4: Install Master Dependencies

```powershell
# 1. Upgrade pip, setuptools, and wheel
python -m pip install --upgrade pip setuptools wheel

# 2. Install all core REST, Audio DSP, TreeSHAP, and Demucs dependencies
pip install -r requirements.txt
```

##### Step 5: Verify Environment Installation

```powershell
python verify_env.py
```

---

## Running the Application

### Option A: One-Click Launcher (Windows)

Double-click **`start_app.bat`** or **`run_visualizer.bat`**.

### Option B: PowerShell

```powershell
.\start_app.ps1
```

### Option C: Python Command Line

```powershell
python run_server.py
```

- The backend server will initialize on `http://localhost:8000`.
- The interactive Swagger documentation is available at `http://localhost:8000/docs`.

---

## Machine Learning & PyTorch Workflow (CLI)

The machine learning and deep neural network modules are self-contained within `ml_baseline/` and `pytorch_training/`:

### 1. Train Tabular Classifiers & Multi-Class Attribution

```bash
python ml_baseline/train.py
python ml_baseline/multiclass_attribution.py
```

_Trains Random Forest, Extra Trees, HistGradientBoosting, LightGBM, SVM, Logistic Regression, and MLP with strict 75/25 track-level grouping using `ml_baseline/data/dataset.npz`, plus multi-class generator attribution (`BONAFIDE`, `ACESTEP`, `DIFFRHYTHM`, `HEARTMULA`, `MUSE`)._

### 2. Train PyTorch `DeepAudioClassifier` (v1–v3 + 5-Fold CV)

```bash
python pytorch_training/train.py
python pytorch_training/plot_training_logs.py
```

_Trains progressive PyTorch neural architectures (`v1` $\to$ `v2` $\to$ `v3` Residual MLP) and runs 5-Fold `StratifiedGroupKFold` cross-validation._

### 2. Generate Evaluation Report

```bash
python ml_baseline/evaluate.py
```

_Generates the academic evaluation report (`ml_baseline/reports/baseline_evaluation_report.md`) detailing Accuracy, F1-Score, ROC-AUC, and Equal Error Rate (EER)._

### 3. Run Sliding-Window Inference on Audio

```bash
# Run sliding-window inference on the included test sample
python ml_baseline/predict.py backend/uploads/sample_ai_test.wav

# Or analyze any custom audio track (MP3, WAV, FLAC, M4A, STEM.MP4)
python ml_baseline/predict.py path/to/your_song.wav
```

_Outputs the forensic verdict (`SPOOF` vs. `BONA-FIDE`), overall AI/Human probability, confidence percentage, peak AI spike, and a slice-by-slice temporal timeline._

> [!NOTE]
> **Custom Audio Dataset Extraction (Optional / Advanced)**:
> If you have access to raw audio directories and want to rebuild a new dataset, configure your local dataset paths in `ml_baseline/config.py` and run:
> ```bash
> python ml_baseline/dataset.py --max-bonafide 12 --max-slices 40 --rebuild
> ```

---

## Stem Separation Tool (`split_stems.py`)

Split any audio track into 5 discrete stems (`mixture`, `vocals`, `drums`, `bass`, `other`) using Meta's Demucs model:

```bash
# Decompose the included test sample into separated stems
python split_stems.py backend/uploads/sample_ai_test.wav --output-dir exports/stems

# Decompose any audio track (creates '<song>_stems/' next to input file)
python split_stems.py path/to/song.wav

# Specify a custom output directory
python split_stems.py path/to/song.mp3 --output-dir my_stems/

# Batch process an entire directory of audio files
python split_stems.py --batch-dir path/to/audio_folder/ --output-dir exports/stems/
```

---

## REST API Documentation

### Interactive Documentation

With the server running, navigate to:

- **Swagger UI**: `http://localhost:8000/docs`
- **ReDoc**: `http://localhost:8000/redoc`

### Core Endpoints

| Method | Endpoint                  | Description                                                                                               |
| :----- | :------------------------ | :-------------------------------------------------------------------------------------------------------- |
| `POST` | `/api/upload`             | Upload audio file (multipart/form-data) for full forensic analysis, spectral metrics, and XAI diagnostic. |
| `POST` | `/api/analyze-local-path` | Analyze an existing audio file on disk via absolute path.                                                 |
| `POST` | `/api/split-stems`        | Decompose an audio file into 5 individual stems using Demucs.                                             |
| `POST` | `/api/export-plot`        | Generate a publication-quality 200 DPI PNG figure of spectral curves and tonal balance.                   |
| `GET`  | `/api/health`             | Health check endpoint returning backend status.                                                           |

---

## Citation & Academic Context

This research repository forms the core experimental software and methodology for the Undergraduate Thesis (_Skripsi_):

- **Author**: Muhammad Bryan Farras (NPM: 2306230975)
- **Advisor**: Muhammad Firdaus Syawaludin Lubis
- **Institution**: Program Studi Teknik Komputer, Departemen Teknik Elektro, Fakultas Teknik, Universitas Indonesia (FTUI)
- **Topic**: _Rancang Bangun Sistem Deteksi Musik Berbasis Kecerdasan Artifisial Menggunakan Ekstraksi Fitur Akustik dan Explainable AI (TreeSHAP)_
- **Contact**: muhammad.bryan31@ui.ac.id | m.firdaus04@ui.ac.id

---

## License

This project is licensed under the [Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)](https://creativecommons.org/licenses/by-nc-sa/4.0/) license.
