# AFRL: Encrypted File Fragment Detection & Feature Extraction Studio

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg?style=for-the-badge)](https://www.gnu.org/licenses/gpl-3.0)
[![Platform: Windows | Linux | macOS](https://img.shields.io/badge/Platform-Windows%20%7C%20Linux%20%7C%20macOS-0078D4?style=for-the-badge)](https://github.com/)
[![Studio Version](https://img.shields.io/badge/Studio-v1.7-0EA5E9?style=for-the-badge)](https://github.com/luciunfair/AFRL_Studio/releases/tag/v1.7)
[![Latest Release](https://img.shields.io/badge/Download-Executable%20(.exe)-10B981?style=for-the-badge&logo=windows)](https://github.com/luciunfair/AFRL_Studio/releases/tag/v1.7)

**AFRL Studio (v1.7)** is an open-source software suite and GUI framework designed for distinguishing encrypted file fragments from high-entropy unencrypted data (such as compressed archives, multimedia streams, and packed executables). Based on research from the **University of Tehran**, AFRL combines real-time statistical hypothesis testing, local nibble variance analysis, comprehensive 36-suite feature extraction, and in-app pure-NumPy/SciPy neural & multi-modal ensemble training across a high-performance multi-core pipeline.

---

## Table of Contents

- [Overview & Research Background](#overview--research-background)
- [Key Features](#key-features)
- [Software Architecture & Pipeline](#software-architecture--pipeline)
- [GUI Screenshots Gallery](#gui-screenshots-gallery)
- [Installation & Direct EXE Download](#installation--direct-exe-download)
  - [Option A: Direct Executable Download (Recommended)](#option-a-direct-executable-download-recommended)
  - [Option B: Running with uv (Recommended for Python Users)](#option-b-running-with-uv-recommended-for-python-users)
  - [Option C: Running from Source with pip / venv](#option-c-running-from-source-with-pip--venv)
  - [Option D: Building Standalone Executable (.exe)](#option-d-building-standalone-executable-exe)
- [4-Stage Workflow Guide & Examples](#4-stage-workflow-guide--examples)
  - [Stage 1: Fragment Extractor](#stage-1-fragment-extractor)
  - [Stage 2: Feature Studio (36 Suites / 359 Columns)](#stage-2-feature-studio-36-suites--359-columns)
  - [Stage 3: Detection Methods (AFRL, HEDGE, EnCoD, DNN-BFLCp & Triumvir-Style)](#stage-3-detection-methods-afrl-hedge-encod-dnn-bflcp--triumvir-style)
  - [Stage 4: CSV Dataset Combiner](#stage-4-csv-dataset-combiner)
  - [Complete GUI Button & Control Reference](#complete-gui-button--control-reference)
- [Sample Dataset & Full-Scale Benchmarks](#sample-dataset--full-scale-benchmarks)
- [Running Automated Tests](#running-automated-tests)
- [Directory Structure](#directory-structure)
- [Citation](#citation)
- [License](#license)

---

## Overview & Research Background

Distinguishing encrypted data fragments from compressed or high-entropy unencrypted data is a critical challenge in digital forensics, network traffic analysis, ransomware early detection, and storage classification. Traditional entropy measures (e.g., Shannon entropy) fail because both compressed and encrypted payloads exhibit near-maximal entropy ($H \approx 8.0$ bits/byte).

**AFRL (A Lightweight Statistical Framework for Real-Time Detection of Encrypted File Fragments)** introduces a multi-stage decision fusion model:
1. **Local Nibble Variance (LNV):** Analyzes non-uniformity across 4-bit nibble distributions using sliding 64-byte windows ($l=64$) with 50% overlap ($s=32$).
2. **NIST SP 800-22 Statistical Fusion:** Integrates Approximate Entropy (AET), Frequency within a Block (FWT), and Runs Tests (RT).
3. **Training-Free Zero-Day Classification:** Achieves high accuracy on standard benchmarks without requiring machine learning training or pre-labeled models.

---

## Key Features

* **Universal Any-Length Adaptation:** Automatically scales block sizes, degrees of freedom, and statistical thresholds for fragment lengths ranging from 256 bytes to 8192+ bytes.
* **36 Feature Extraction Suites (359 Columns):** Complete implementation of NIST SP 800-22 (all 15 adaptive tests), HEDGE Chi-Square, BFLCp (LZ76, DFT, Monte Carlo $\pi$), EnCoD (256-byte distribution), AFRL, and SOTA multi-modal suites (Markov bigrams, Wiener spectral flatness, Haar wavelets, Rényi/Min/Tsallis entropies, Kolmogorov incompressibility).
* **5-Method Detection Studio (`1 = Encrypted`, `0 = Unencrypted`):**
  * **Training-Free Statistical Detectors:** **AFRL Framework** and **HEDGE Ensemble** run immediately on raw byte fragment CSVs with zero model training required.
  * **In-App Trainable Neural & Ensemble Detectors (Pure NumPy/SciPy):** **EnCoD Neural Network**, **DNN-BFLCp Classifier**, and **Triumvir-Style Multi-Modal Gated Ensemble** can be trained directly from Unencrypted (`0`) and Encrypted (`1`) fragment CSVs (with stratified validation/test metrics and reusable `.npz` model bundles) and then run at full speed via chunked inference.
* **Multi-Core Parallel Execution:** Chunk-buffered streaming engine using Python `multiprocessing` with custom CPU allocation control to process multi-gigabyte datasets without RAM exhaustion.
* **Modern Obsidian-Glass UI:** Sleek GUI built with FreeSimpleGUI, PIL vector rendering, high-contrast custom Canvas controls, and live execution progress tracking (ETR, chunk throughput, core utilization).

---

## Software Architecture & Pipeline

```
                               ┌─────────────────────────────────────────┐
                               │           Raw Dataset Folder            │
                               │  (Executables, Media, Encrypted, etc.)  │
                               └────────────────────┬────────────────────┘
                                                    │
                                                    ▼
┌────────────────────────────────────────────────────────────────────────────────────────────────────────┐
│ STAGE 1: FRAGMENT EXTRACTOR                                                                            │
│ • Dataset-Wide Random Sampling  │  • Per-File Uniform Sampling  │  • Random Padded Slicing             │
└───────────────────────────────────────────────────┬────────────────────────────────────────────────────┘
                                                    │
                                                    ▼
                               ┌─────────────────────────────────────────┐
                               │       Raw Byte Fragments (CSV)          │
                               │   (256B, 512B, 1024B, 4096B, 8192B+)    │
                               └──────────┬───────────────────┬──────────┘
                                          │                   │
                     ┌────────────────────┘                   └────────────────────┐
                     ▼                                                             ▼
┌────────────────────────────────────────┐                   ┌───────────────────────────────────────────┐
│ STAGE 2: FEATURE EXTRACTION STUDIO     │                   │ STAGE 3: DETECTION METHODS                │
│ • Extract up to 359 Features           │                   │ • Training-Free: AFRL, HEDGE              │
│ • NIST 1-15, HEDGE, BFLCp, SOTA, AFRL  │                   │ • Train & Predict: EnCoD, DNN-BFLCp,      │
│                                        │                   │   Triumvir-Style Multi-Modal Ensemble     │
└────────────────────┬───────────────────┘                   └─────────────────────┬─────────────────────┘
                     │                                                             │
                     ▼                                                             ▼
┌────────────────────────────────────────┐                   ┌───────────────────────────────────────────┐
│ Output: Feature Matrix CSV             │                   │ Output: Binary Predictions CSV            │
│ (Ready for ML/DL Model Training)       │                   │ (1 = Encrypted, 0 = Unencrypted)          │
└────────────────────┬───────────────────┘                   └───────────────────────────────────────────┘
                     │
                     └──────────────────────────────────────┐
                                                            ▼
                                         ┌───────────────────────────────────┐
                                         │ STAGE 4: DATASET COMBINER         │
                                         │ • Vertical Stack (Axis 0 / Rows)  │
                                         │ • Horizontal Join (Axis 1 / Cols) │
                                         └───────────────────────────────────┘
```

---

## GUI Screenshots Gallery

Explore the main application views and module interfaces:

### 1. Fragment Extractor Module
Slices dataset directories into byte fragment CSV files with custom length and sampling rules.
<p align="center">
  <img src="screenshots/Fragment_Extractor.png" alt="Fragment Extractor Interface" width="850"/>
</p>

### 2. Feature Extraction Studio
Select from 36 statistical suites (359 feature columns) with multi-core parallel processing controls.
<p align="center">
  <img src="screenshots/Feature_Studio.png" alt="Feature Studio Interface" width="850"/>
</p>

### 3. Encrypted Fragment Detection Methods
Run training-free detectors (**AFRL** & **HEDGE**) or train and deploy pure-NumPy/SciPy classifiers (**EnCoD**, **DNN-BFLCp**, & **Triumvir-Style Ensemble**) outputting `0 / 1` predictions.
<p align="center">
  <img src="screenshots/Detection_Methods.png" alt="Detection Methods Interface" width="850"/>
</p>

### 4. CSV Dataset Combiner
Merge feature and fragment datasets vertically along rows (Axis 0) or horizontally along columns (Axis 1).
<p align="center">
  <img src="screenshots/Combine_Dataset.png" alt="Combine Dataset Interface" width="850"/>
</p>

---

## Installation & Direct EXE Download

### Option A: Direct Executable Download (Recommended)

You can download the pre-compiled, standalone Windows application without needing Python or any dependency installation:

1. Visit the **[Latest Release Page (v1.7)](https://github.com/luciunfair/AFRL_Studio/releases/tag/v1.7)**.
2. Download the `AFRL_Studio.zip` archive from assets.
3. Extract the ZIP file and run `AFRL_Studio.exe`.

---

### Option B: Running with `uv` (Recommended for Python Users)

AFRL Studio provides a PEP 621 [`pyproject.toml`](pyproject.toml) configuration for fast, reproducible installation with **[uv](https://docs.astral.sh/uv/)**:

1. **Clone and Sync Dependencies:**
   ```bash
   git clone https://github.com/luciunfair/AFRL_Studio.git
   cd AFRL_Studio
   uv sync
   ```

2. **Launch AFRL Studio (via CLI Entry Point or Script):**
   ```bash
   uv run afrl-studio
   # or:
   uv run python MainGui.py
   ```

3. **Or Install Directly as an Isolated Tool from GitHub (No Manual Clone Required):**
   ```bash
   uv tool install git+https://github.com/luciunfair/AFRL_Studio.git
   afrl-studio
   ```

---

### Option C: Running from Source with `pip` / `venv`

1. **Clone the Repository:**
   ```bash
   git clone https://github.com/luciunfair/AFRL_Studio.git
   cd AFRL_Studio
   ```

2. **Create and Activate a Virtual Environment:**
   ```bash
   # Windows (PowerShell)
   python -m venv venv
   .\venv\Scripts\Activate.ps1

   # Linux / macOS
   python3 -m venv venv
   source venv/bin/activate
   ```

3. **Install Dependencies (via `pyproject.toml` or `requirements.txt`):**
   ```bash
   pip install -e .
   # or:
   pip install -r requirements.txt
   ```

4. **Launch the GUI Application:**
   ```bash
   afrl-studio
   # or:
   python MainGui.py
   ```

---

### Option D: Building Standalone Executable (.exe)

To package the application manually using PyInstaller:

1. **Install PyInstaller (via `uv` optional extra or `pip`):**
   ```bash
   uv sync --extra build
   # or:
   pip install pyinstaller
   ```

2. **Run PyInstaller Build Using the Included Spec File (Recommended):**
   ```bash
   uv run pyinstaller --noconfirm AFRL_Studio.spec
   # or:
   pyinstaller --noconfirm AFRL_Studio.spec
   ```
   *(AFRL_Studio.spec automatically configures all module search paths, hidden SciPy/zlib imports, icon assets, and bytecode exclusions.)*

3. Locate the executable in `dist/AFRL_Studio/AFRL_Studio.exe`.

---

## 4-Stage Workflow Guide & Examples

### Stage 1: Fragment Extractor

Slices binary files from a source directory into standardized, unsigned 8-bit byte fragment vectors ($0 \dots 255$).

#### Extraction Modes
* **Dataset-Wide Random Sampling:** Slices $N$ total fragments across all files in a folder.
* **Per-File Uniform Sampling:** Slices $M$ random fragments per file.
* **Per-File Sampling with Random Padding:** Pads files smaller than the fragment size using random bytes before extraction.

---

### Stage 2: Feature Studio (36 Suites / 359 Columns)

Extracts cryptographic and statistical metrics per fragment row for machine learning model training.

#### Included Benchmark Presets

| Preset | Extracted Features / Columns | Primary Target Application |
| :--- | :--- | :--- |
| **AFRL Preset** | `3_1` (AET), `4_1` (FWT), `5_1` (RT), `35_1` (LNV Success), `35_2` (LNV Stat), `36` (AFRL Combined) | Lightweight Real-Time Classification |
| **HEDGE Preset** | `3_1` (AET), `4_1` (FWT), `8_1` (Cusum), `16` (Chi2 Abs), `17` (Chi2 Conf) | Chi-Square & NIST Ensemble Benchmark |
| **EnCoD Preset** | 256 Normalized Byte Frequencies (`19_byte_frequency_distribution_0` $\dots$ `19_byte_frequency_distribution_255`) | Deep Learning / MLP Classifier Features |
| **BFLCp Preset** | Chi2 Stat/p-val, 256 Byte Frequencies, 10 DFT Coeffs, LZ76 Complexity, Monte Carlo $\pi$ | Statistical Complexity Profiling |
| **SOTA Preset** | Moments, KS-Test, 1-Wasserstein, IoC, Rényi/Min/Tsallis Entropies, Autocorrelation, Markov Bigram & MI, Recompression, Wavelet Detail, SFM, ASCII | Comprehensive Multi-Modal Feature Vector |
| **All NIST** | All 15 NIST SP 800-22 Randomness Tests (Adaptive P-Values & Pass/Fail Decisions) | Formal Cryptographic Randomness Evaluation |

---

### Stage 3: Detection Methods (AFRL, HEDGE, EnCoD, DNN-BFLCp & Triumvir-Style)

Unified binary classification studio (`1 = Encrypted`, `0 = Unencrypted`) combining training-free statistical detectors with in-app trainable neural and multi-modal ensemble models implemented in pure NumPy/SciPy (no PyTorch installation required).

#### A. Training-Free Statistical Methods

1. **AFRL Lightweight Framework (`AFRL_encrypted`):**
   * **Rule:** $\text{LNV} \le 46.98 \land p_{\text{AET}} \ge 0.01 \land p_{\text{FWT}} \ge 0.01 \land p_{\text{RT}} \ge 0.01 \implies 1 \text{ (Encrypted)}$, else $0$.
2. **HEDGE Ensemble Detector (`HEDGE_encrypted`):**
   * **Rule:** Evaluates 5 conditions: AET, FWT, Cumulative Sums, Chi-Square Absolute Band ($\mu \pm 2\sigma$), and Chi-Square Confidence Interval ($0.01 \le p \le 0.99$).

#### B. Trainable Neural & Ensemble Methods (In-App Training Studio)

Select **EnCoD**, **DNN-BFLCp**, or **Triumvir-Style**, then click **Train Model** (or **Browse Model** to reload a saved bundle) before predicting target fragment CSVs:

3. **EnCoD Neural Network (`EnCoD_encrypted`):**
   * Extracts 256-bin byte probability histograms and trains `BinaryAll_SELU` (`256 → 256 → 256 → 256 → 128 → 2` SELU + LeCun Normal MLP) or `BinarySingle_ReLU` (`256 → 256 → 256 → 64 → 2` ReLU + Glorot Uniform MLP) with `MinMax [0, 2]` (strictly fit on train split) or length-invariant `Fixed [0, 2]` scaling, saved as a `.npz` bundle.
4. **DNN-BFLCp Classifier (`BFLCp_encrypted`):**
   * Implements Skračić et al. (2023, Fig. 1): extracts BFD (256) + DFT (10) + Normalized LZ76 (1) + Chi-Square Stat/p-val (2) [+ Monte Carlo $\pi$ in `BFLCp_270` vs `BFLCp_268`], scales features (`StandardScaler` or `MinMax [0, 2]`), and trains a 5-hidden-layer BatchNorm + Dropout DNN (`270/268 → 1024 → 1536 → 1280 → 2048 → 1024 → 2`). Supports saving/loading `.npz` bundles and loading compatible `.pth` checkpoints.
5. **Triumvir-Style Multi-Modal Gated Ensemble (`Triumvir_encrypted`):**
   * **Triumvir-inspired pure-NumPy/SciPy architecture** (no PyTorch Transformer/2D-CNN dependency) splitting each fragment into three complementary modalities (`305` total dims in `Triumvir_Full`, or `302` dims omitting KS/Wasserstein in `Triumvir_Fast`):
     * **Statistical (`269` / `266` dims):** BFD (256), Chi2 stat/p-value, 4 moments, KS stat/p-value, Wasserstein distance, IoC, Rényi/Min/Tsallis entropies -> `SELU` Expert MLP (`→ 256 → 128 → 64 → 2`).
     * **Sequential (`14` dims):** Lag-{1,2,4,8} autocorrelations, mod-256 diff entropy, mean abs diff, printable ASCII ratio, 4 Markov bigram features, LZ76, `zlib` compression ratio, normalized max byte run -> `BatchNorm1d + Dropout + ReLU` Expert MLP (`14 → 128 → 64 → 32 → 2`).
     * **Spatial/Spectral (`22` dims):** 10 DFT top-5 peak magnitudes/indices, Haar wavelet detail ratio, Wiener spectral flatness, LNV, 64-byte window mean Chi2, 4 2D grid transition features, 4 8-block heterogeneity features -> `BatchNorm1d + Dropout + ReLU` Expert MLP (`22 → 128 → 64 → 32 → 2`).
   * Fits per-expert calibration temperatures ($T \in [0.1, 10.0]$ via `scipy.optimize.minimize_scalar`) and a 9-input **Gating MLP** (`cal_logits` + confidence margins) trained with mixture cross-entropy, saved as a `.npz` bundle.

> **Training Workflow:** Supply **Unencrypted Train (`0`)** and **Encrypted Train (`1`)** raw byte CSVs (plus optional held-out Test CSVs), configure architecture, scaler, epochs, batch size, learning rate, validation split, and early-stopping patience, and run multi-core training with live progress and ETR. Once saved, the trained `.npz` bundle can be reused on any target fragment CSV.

---

### Stage 4: CSV Dataset Combiner

Merges CSV files vertically along rows (Axis 0, validating matching column widths) or side-by-side along columns (Axis 1, validating matching row counts) using 10,000-row pandas chunks.

---

### Complete GUI Button & Control Reference

Every button, radio toggle, slider, and popup control in **AFRL Studio v1.7** is documented below:

| Screen / Modal | Button or Control | Exact Purpose |
| :--- | :--- | :--- |
| **Top Header & Footer** | **Guidance** / **About** | Opens the built-in offline workflow & preset reference (`Guidance`) or software version, University of Tehran authors, and GPL-3.0 license (`About`). |
| **Navigation Bar** | **1. Fragment Extractor** / **2. Feature Studio** / **3. Detection Methods** / **4. Combine Datasets** | Switches cleanly between the four pipeline stages while preserving entered paths. |
| **Status Footer** | `System Ready │ Detected N Logical CPU Cores │ Studio v1.7` | Confirms detected CPU cores, loaded detection engines, and running version. |
| **Tab 1: Fragment Extractor** | **Extraction Strategy** radios | Chooses **Dataset-Wide Random** (`N` blocks across all files), **Per-File Uniform** (`M` blocks per file), or **Per-File Random Padding** (pads short files up to `L` bytes). |
| **Tab 1: Fragment Extractor** | **Choose Folder** / **Fragment Size** / **Total Fragments** / **Save As CSV** / **Extract Fragments Now** | Picks raw input directory, slice width `L` (`256`–`8192+` B), sample count, and destination `uint8` CSV, then launches extraction. |
| **Tab 2 & Feature Studio Modal** | **Open Feature Selection Studio (36 Suites)** | Launches the full 36-suite (`359`-column) feature extraction studio (optionally pre-filling Quick Launch CSV paths). |
| **Feature Studio Modal** | **Select All** / **Clear All** & **6 Preset Buttons** (`AFRL`, `HEDGE`, `BFLCp`, `EnCoD`, `SOTA '26`, `All NIST`) | Bulk-toggles all suites or auto-selects exact literature column subsets without manual errors. |
| **Feature Studio Modal** | **Browse CSV** / **Save As CSV** / **CPU Allocation Slider (`10%–100%`)** / **Start Feature Extraction** / **Cancel** | Chooses input fragments CSV, output features CSV, and worker core budget (`10%–100%` so desktop stays responsive), then starts or cancels extraction. |
| **Tab 3: Detection Methods** | **Detection Method Radios** (`AFRL`, `HEDGE`, `EnCoD`, `DNN-BFLCp`, `Triumvir-Style`, plus custom entries in `DETECTION_METHODS_REGISTRY`) | Dynamically renders each registered detector, updates the method rule description, and reveals the **Model Setup** card for trainable classifiers. |
| **Tab 3: Detection Methods** | **Browse Model** & **Model Status** | Loads a saved `.npz` bundle (e.g., from `trained_models/`, or `.pth` for DNN-BFLCp) and displays architecture, scaler, and saved validation accuracy. |
| **Tab 3: Detection Methods** | **Train Model** | Opens the **Neural Training Studio** modal to train a new model on your own Unencrypted (`0`) and Encrypted (`1`) CSVs. |
| **Tab 3: Detection Methods** | **Browse CSV** / **Save As CSV** / **CPU Slider** / **Include column header** / **Run Detection Method (`0 / 1`)** | Picks target fragment CSV, output path, CPU budget, and optional header (e.g., `AFRL_encrypted`), then runs chunked parallel classification. |
| **Neural Training Studio Modal** | **Train CSVs (`0` & `1`)** / **Optional Test CSVs** / **Arch & Scaler Radios** / **Epochs, Batch, LR, Val Split, Patience** / **Save As `.npz`** / **Start Training** | Supplies required training CSVs and optional held-out test CSVs, configures architecture, zero-leakage scaling, and Adam early stopping, and exports a reusable `.npz` bundle. |
| **Tab 4: Combine Datasets** | **Axis 0 / Axis 1 Radios** / **First & Second CSV** / **Merged Output** / **Input CSV files contain a header row** / **Combine CSV Datasets Now** | Chooses vertical row stacking vs. horizontal column joining, prevents duplicate header rows on Axis 0, and executes chunked `10,000`-row merging. |
| **Live Progress Modal** | **Status** / **Progress Bar** / **Elapsed & ETR** / **Start Execution** / **Cancel** | Tracks live chunk throughput and estimated remaining time; **Cancel** safely stops background worker processes mid-run. |

---

## Sample Dataset & Full-Scale Benchmarks

### 1. Quick Repository Walkthrough (`sample_dataset/sample_dataset.csv`)

The repository includes a compact 20-fragment, 4096-byte benchmark in `sample_dataset/sample_dataset.csv` containing:
* **Rows 1 to 10:** Unencrypted high-entropy compressed/structured fragments sampled from ITC-IT and EnCoD validation pools.
* **Rows 11 to 20:** Encrypted fragments (AES ciphertexts).

Running the training-free baseline methods on `sample_dataset/sample_dataset.csv` reproduces the verified outputs saved in `output_sample/`:

| Detection Method | Unencrypted Accuracy (Rows 1–10) | Encrypted Accuracy (Rows 11–20) | Overall Accuracy |
| :--- | :--- | :--- | :--- |
| **AFRL Framework** | **8 / 10 (80.0%)** | **10 / 10 (100.0%)** | **18 / 20 (90.0%)** |
| **HEDGE Detector** | **8 / 10 (80.0%)** | **10 / 10 (100.0%)** | **18 / 20 (90.0%)** |

Both detectors predict `0, 0, 0, 0, 0, 1, 1, 0, 0, 0` on Rows 1–10 and `1, 1, 1, 1, 1, 1, 1, 1, 1, 1` on Rows 11–20 (saved in `output_sample/AFRL_detection/AFRL_detection.csv` and `output_sample/HEDGE_detection/HEDGE_detection.csv`), alongside the complete 20 × 359 feature table in `output_sample/all_features/all_features.csv`.

---

### 2. Full-Scale Real-Dataset Benchmarks (`ITC-IT` & `EnCoD`, 4096-byte Fragments)

All five detectors were evaluated on the held-out validation splits of **ITC-IT** (25,648 fragments: 12,824 Unencrypted + 12,824 Encrypted) and **EnCoD** (24,000 fragments: 12,000 Unencrypted + 12,000 Encrypted) at 80% CPU utilization (12 of 16 logical cores, AMD Ryzen 7 5800H, 32 GB RAM, Python 3.14.8). All three trainable models (`EnCoD BinaryAll_SELU`, `DNN-BFLCp BFLCp_270`, and `Triumvir-Style Triumvir_Full`) were trained strictly on each dataset's training split with zero validation/test leakage using Stage 3's default settings:

| Method | Train Split | ITC-IT Val Acc (F1) | EnCoD Val Acc (F1) | Latency (ms/frag) |
| :--- | :--- | :---: | :---: | :---: |
| **AFRL** | Training-Free | **95.80%** (**95.85%**) | 84.24% (86.00%) | 0.090–0.092 |
| **HEDGE** | Training-Free | 93.85% (93.76%) | 82.75% (84.27%) | 0.130 |
| **EnCoD (SELU)** | Intra / Cross | 90.84% (91.24%) / 86.77% | 84.35% (86.03%) / 82.79% | **0.042–0.043** |
| **DNN-BFLCp** | Intra / Cross | 89.64% (90.55%) / 86.69% | 84.23% (85.92%) / 80.71% | 0.405–0.415 |
| **Triumvir-Style** | Intra / Cross | 94.85% (95.00%) / **93.37%** | **85.74%** (**87.19%**) / 83.83% | 1.623–1.652 |

*(Warmed 12-core worker pools; pure-NumPy/SciPy CPU training time on 96,000 EnCoD fragments: `EnCoD = 297.9 s` [5.0 min], `Triumvir-Style = 304.7 s` [5.1 min], `DNN-BFLCp = 62.2 s` feature extraction + `381.8 s/epoch` with default budget up to 60 epochs / patience 15.)*

> **Pre-Trained `.npz` Model Bundles & Public Evaluation Datasets:**
> * **Pre-Trained Models (`trained_models/`):** All six default-trained v1.7 `.npz` model bundles (`EnCoD_Detection/`, `BFLCp_Detection/`, and `Triumvir_Detection/` for both ITC-IT and EnCoD) are included directly in this repository so you can immediately load them in Stage 3 without retraining.
> * **Extracted 4096-Byte Fragment Datasets (Zenodo Permanent Archives):**
>   * **ITC-IT Dataset (`102,586` train + `25,648` val):** [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25250749.svg)](https://doi.org/10.5281/zenodo.25250749) — [Zenodo Record 25250749](https://zenodo.org/records/25250749) (derived from ITC-Image / Tavassoli et al. 2024 and ITC-Text / Mansouri Hanis & Teimouri 2019; protocol in Hosseinabadi & Teimouri 2026)
>   * **EnCoD Dataset (`96,000` train + `24,000` val):** [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25253559.svg)](https://doi.org/10.5281/zenodo.25253559) — [Zenodo Record 25253559](https://zenodo.org/records/25253559) (derived from De Gaspari et al. 2022)

---

## Running Automated Tests

AFRL Studio includes a pure-stdlib `unittest` regression and round-trip test suite (15 tests) covering Stage 1 slicing and edge-case guards, Stage 2 any-length feature extraction (256 B / 512 B / 4096 B), NIST finite p-value edge cases, and `sample_dataset.csv` verification, Stage 3 train/save/load/predict round-trips, dynamic `DETECTION_METHODS_REGISTRY` UI wiring, Stage 4 chunked CSV concatenation guards, and Python 3.9+ packaging hygiene:

```bash
uv run python -m unittest discover -s tests -v
# or without uv:
python -m unittest discover -s tests -v
```

---

## Directory Structure

```text
AFRL_Studio/
├── MainGui.py                         # Main Obsidian-Glass Application & GUI Pipeline (v1.7)
├── pyproject.toml                     # PEP 621 Package Metadata (uv / pip install & afrl-studio CLI)
├── AFRL_Studio.spec                   # PyInstaller Spec (bundles pure-NumPy/SciPy & asset suites)
├── combine_csv/
│   └── combine.py                     # High-Performance CSV Streaming Merger
├── requirements.txt                   # Dependency Requirements
├── LICENSE                            # GNU General Public License v3.0
├── README.md                          # Project Documentation
│
├── fragment_extractor/                # Slicing Engine Modules
│   ├── extract_whole_folder_fragments.py
│   └── extract_each_file_fragments.py
│
├── feature_extractor/                 # Feature Suites, NIST Submodules & Pure-NumPy/SciPy Trainers
│   ├── nn_utils.py                    # Shared MLP/BatchNorm/Dropout, Scalers, Splits & CSV Chunking
│   ├── NIST/                          # NIST SP 800-22 Python Port (15 Adaptive Tests)
│   │   └── nist_suite.py
│   ├── AFRL_specials/                 # AFRL LNV & Decision Fusion Core Engine
│   │   └── AFRL_fspecials.py
│   ├── HEDGE_specials/                # HEDGE Chi-Square & Ensemble Suite
│   │   └── HEDGE_fspecials.py
│   ├── BFLCp_specials/                # BFLCp Features & 5-Layer BatchNorm+Dropout DNN
│   │   ├── BFLCp_fspecials.py
│   │   └── BFLCp_dnn.py
│   ├── EnCoD_specials/                # EnCoD Byte-Histogram MLP Trainer & Predictor
│   │   └── EnCoD_fspecials.py
│   ├── SOTA_specials/                 # Multi-Modal, Markov & Spectral Feature Engine
│   │   └── SOTA_fspecials.py
│   └── Triumvir_specials/             # Triumvir-Style 3-Expert Multi-Modal Gated Ensemble
│       └── Triumvir_ensemble.py
│
├── tests/                             # Automated Unit & Regression Test Suite
│   └── test_afrl_studio.py
├── .github/workflows/ci.yml           # Cross-Platform GitHub Actions CI
│
├── icons/                             # Application Icons & Vector Assets
│   ├── main_icon.png
│   └── main_icon.ico
│
├── sample_dataset/                    # Benchmark Sample Files & Portable Sampling CLI
│   ├── sample_dataset.csv
│   └── sample.py
│
├── trained_models/                    # Pre-Trained v1.7 Pure-NumPy/SciPy .npz Model Bundles
│   ├── EnCoD_Detection/
│   │   ├── ITC-IT-trained.npz
│   │   └── EnCoD-trained.npz
│   ├── BFLCp_Detection/
│   │   ├── ITC-IT-trained.npz
│   │   └── EnCoD-trained.npz
│   └── Triumvir_Detection/
│       ├── ITC-IT-trained.npz
│       └── EnCoD-trained.npz
│
├── output_sample/                     # Verified Sample Output Predictions & Feature Matrices
│   ├── AFRL_detection/
│   │   └── AFRL_detection.csv
│   ├── HEDGE_detection/
│   │   └── HEDGE_detection.csv
│   └── all_features/
│       └── all_features.csv
│
└── screenshots/                       # GUI Documentation Images
    ├── Fragment_Extractor.png
    ├── Feature_Studio.png
    ├── Detection_Methods.png
    └── Combine_Dataset.png
```

---

## Citation

If you use **AFRL Studio** or the **AFRL Framework** in academic research, please cite:

```bibtex
@article{hosseinabadi2026afrl,
  title   = {AFRL: A Lightweight Statistical Framework for Real-Time Detection of Encrypted File Fragments},
  author  = {Hosseinabadi, Alireza Aliaskari and Teimouri, Mehdi},
  journal = {SSRN Electronic Journal},
  year    = {2026},
  url     = {https://ssrn.com/abstract=6799741}
}

@software{hosseinabadi2026afrlstudio,
  title   = {AFRL Studio: Open-Source Python Software Suite for Statistical Feature Extraction and Multi-Paradigm Encrypted File Fragment Detection},
  author  = {Hosseinabadi, Alireza Aliaskari and Teimouri, Mehdi},
  version = {1.7},
  year    = {2026},
  url     = {https://github.com/luciunfair/AFRL_Studio}
}
```

Related detection benchmarks implemented or adapted in AFRL Studio: **NIST SP 800-22** (Bassham et al., 2010), **HEDGE** (Casino et al., IEEE TIFS 2019), **EnCoD** (De Gaspari et al., NCAA 2022), **DNN-BFLCp** (Skračić et al., VJCS 2023), and **Triumvir** (De Gaspari et al., ESORICS / Springer LNCS 2026, `doi:10.1007/978-3-032-38692-2_15`).

---

## License

This project is licensed under the **GNU General Public License v3.0 (GPL-3.0)**.  
Feel free to use, modify, and distribute this software in accordance with GPL-3.0 terms.