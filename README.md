# Oculesys: Real-Time Attention State Detection

**Authors:** Addi Mavengere, Lokesh Adusumilli, Ganapathi Raman Deivanayagam  
**Course:** CSCI 8945 – Advanced Representation Learning  
**Institution:** University of Georgia  

---

## 📖 Overview

Oculesys is a machine learning pipeline designed to detect cognitive load (Low vs. High Attention) using standard webcam-based eye tracking. Instead of relying on expensive, manually labeled ground-truth data, this project implements a **weakly supervised learning** strategy.

We generate **silver-standard labels** using a theoretical blink-complexity model and train advanced time-series transformers (PatchTST, Informer, TimesNet) alongside classical classifiers (SVM, Random Forest) to distinguish attentional states.

### Key Features

- **Weakly-Supervised Pipeline**  
  Generates training labels automatically using a mathematical blink-inhibition model.

- **Participant-Wise Normalization**  
  Calibrates pupil size and blink rate per user to handle physiological variance.

- **Binary Classification Pivot**  
  Focuses on distinguishing *Low Load* (Sustained/Divided Attention) from *High Load* (Switching + Divided Attention).

- **Multi-Model Benchmark**  
  Compares feature engineering approaches (SVM, RF) vs. deep representation learning (Transformers, LSTM).

---

## 🛠️ Installation

### 1. Prerequisites

- Python **3.8+**

### 2. Install Dependencies

You can install the required libraries using `pip`:

```bash
pip install numpy pandas scikit-learn matplotlib plotly joblib torch
```

> **Note:** PyTorch is required for the deep learning models (PatchTST, TimesNet, etc.).  
> If you only want to run Random Forest / SVM, you can skip it, but the script will disable the advanced models.

---

## 📂 Project Structure

Ensure your data files (CSVs) are located inside the project directory. The script recursively searches for `*_log.csv` files.

```text
Oculesys-Project/
├── run_oculesys.py          # Main executable script (Preprocessor + Trainer + Visualizer)
├── baselines.json           # (Generated) Stores per-participant calibration data
├── silver_dataset.csv       # (Generated) Processed training dataset
├── silver_sequences.npy     # (Generated) Time-series sequences for deep learning
├── Oculesys-Project-master/
│   └── Blink Detection Section/
│       └── timestamps/      # Folder containing raw CSV logs from MediaPipe
└── README.md
```

---

## 🚀 Usage

The `run_oculesys.py` script handles the entire pipeline via the `--mode` argument.

### 1. Data Processing

First, parse the raw CSV logs, calculate participant baselines (Task 1), and generate the silver dataset:

```bash
python run_oculesys.py --mode process
```

**Output:**

- `silver_dataset.csv`
- `silver_sequences.npy`
- `baselines.json`

> This step applies the **Reliability Filter** (`0.6 ≤ R ≤ 1.4`) to discard noisy windows.

---

### 2. Training Models

Train a specific model using Leave-One-Participant-Out (LOPO) cross-validation.

**Train Random Forest (Benchmark):**

```bash
python run_oculesys.py --mode train --model rf
```

**Train Support Vector Machine (Winner):**

```bash
python run_oculesys.py --mode train --model svm
```

**Train PatchTST (Deep Learning):**

```bash
python run_oculesys.py --mode train --model patchtst
```

**Available models:**

- `rf`
- `svm`
- `lstm`
- `patchtst`
- `timesnet`
- `nst` (Non-Stationary Transformer)
- `informer`

Add `--self_train` to enable the (experimental) semi-supervised self-training loop:

```bash
python run_oculesys.py --mode train --model svm --self_train
```

---

### 3. Visualization

Generate 2D decision boundary maps and interactive 3D PCA cluster plots to visualize class separability:

```bash
python run_oculesys.py --mode visualize
```

**Output:**

- `svm_regions_binary.png`
- `interactive_clusters_3d.html`

---

### 4. Full Benchmark

Run all models sequentially and generate a comparison report with bar charts:

```bash
python run_oculesys.py --mode benchmark
```

**Output:**

- `benchmark_results.csv`
- `benchmark_accuracy.png` (and related performance plots)

---

## 📊 Results Summary

Experiments on 7 participants yielded the following leaderboard (binary classification: *Low* vs. *High* load):

| Rank | Model    | Type           | Accuracy | Key Finding                                                                 |
|------|---------|----------------|----------|------------------------------------------------------------------------------|
| 🥇  | SVM      | Feature-Based   | 97%      | Explicit features (Blink Rate, Pupil Std) perfectly separated the classes.  |
| 🥈  | Informer | Deep Learning   | 87%      | Best generalization among Transformers; handled long sequences well.        |
| 🥉  | NST      | Deep Learning   | 87%      | Non-Stationary Transformer effectively handled sensor drift.                |
| 4    | PatchTST| Deep Learning   | 81%      | Strong baseline; struggled with small dataset size (~1000 windows).         |
| 5    | LSTM    | Deep Learning   | 53%      | Failed to capture robust patterns from limited data.                        |

**Conclusion:**  
For small, well-calibrated physiological datasets, **feature engineering** (SVM) currently outperforms representation learning, though Transformer models show strong potential for larger-scale data.

---

## 📜 References

This project implements architectures from the Time-Series Library (TSLib):

- TimesNet – Wu et al., ICLR 2023  
- PatchTST – Nie et al., ICLR 2023  
- Informer – Zhou et al., AAAI 2021  
- Non-Stationary Transformer – Liu et al., NeurIPS 2022  

---

## 🙌 Acknowledgments

This work was carried out as part of **CSCI 8945 – Advanced Representation Learning** at the **University of Georgia**.
