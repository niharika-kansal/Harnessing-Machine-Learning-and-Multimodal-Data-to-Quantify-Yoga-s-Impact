# 🧠 EEG-Based Mental State Classification
### Relaxed vs Concentrated · EMD · Phase Space Reconstruction · ExtraTrees · XAI

> **What:** Classify brain states (Relaxed / Concentrated) from prefrontal EEG signals using nonlinear signal processing and explainable machine learning.
>
> **Why:** Most EEG classifiers are black boxes and leak participant data. This pipeline is fully explainable, participant-independent (LOPO validated), and uses only 2 forehead electrodes — making it practically deployable.
>
> **Result:** ExtraTrees achieves **97.8% LOPO accuracy** and **κ = 0.956** on a 4-participant custom dataset. Five XAI methods unanimously confirm alpha-band ellipse area as the primary cognitive-state predictor — biologically validated.

---

## 📊 Key Results at a Glance

| Model | Accuracy | Macro F1 | Precision | Recall | κ |
|---|---|---|---|---|---|
| **ExtraTrees** ⭐ | **97.8%** | **0.978** | 0.976 | 0.981 | **0.956** |
| GradientBoosting | 97.8% | 0.975 | 0.981 | 0.975 | 0.956 |
| Logistic Regression | 93.5% | 0.924 | 0.937 | 0.931 | 0.867 |
| SVM (RBF) | 84.8% | 0.837 | 0.870 | 0.831 | 0.681 |
| MLP-128-64-32 | 93.8% | 0.937 | 0.935 | 0.942 | 0.870 |
| MLP-64-32 (CNN+BiLSTM) | 84.4% | 0.824 | 0.873 | 0.862 | 0.732 |

> All metrics are **macro-averaged** under strict **Leave-One-Participant-Out (LOPO)** cross-validation.
> RF and KNN omitted from table — identical metrics to ET and LR respectively.

---

## 🔬 Project Overview

```
Raw EEG (128 Hz, F7+F8)
    ↓  Spike repair → Bandpass 0.5–45 Hz → Notch 50 Hz
    ↓  Empirical Mode Decomposition (EMD)
    ↓  IMF2 = Alpha (8–13 Hz)  +  IMF3 = Theta (4–8 Hz)
    ↓  Phase Space Reconstruction (2D + 3D attractors)
    ↓  14 Geometric Features per channel record
    ↓  LOPO cross-validation (double — outer eval + inner tuning)
    ↓  ExtraTrees → 97.8% accuracy
    ↓  SHAP · LIME · PDP · ICE · Surrogate  →  Fully explained
```

**Core insight:** When you relax, your alpha EEG traces a **large smooth ellipse** in phase space. When you concentrate, alpha is suppressed — the ellipse collapses into a **small tight cloud**. This geometric difference (3× size ratio, U=520 perfect Mann-Whitney separation) is the foundation of the entire classifier.

---

## 📁 Repository Structure

```
📦 eeg-mental-state-classification/
│
├── 📄 eeg_pipeline1.py          ← Full pipeline: preprocessing → features → ML/DL → XAI
│
├── 📂 outputs/                  ← All generated figures and CSVs
│   ├── features_session.csv         # 46-row deduplicated feature table
│   ├── sklearn_results.csv          # All 6 ML model LOPO results
│   ├── lopo_summary.csv             # Per-participant fold breakdown
│   ├── final_model_comparison.csv   # ML + DL unified comparison
│   │
│   ├── 📂 signal_processing/
│   │   ├── psd_comparison.png           # Alpha suppression visible in PSD
│   │   ├── psr2d_state_comparison.png   # Relaxed vs Concentrated PSR (key visual)
│   │   └── selected_imf_count.png       # IMF selection statistics
│   │
│   ├── 📂 features/
│   │   ├── feature_scatter.png          # Alpha EA vs Theta EA — clean separation
│   │   ├── feature_boxplots.png         # Distribution per state per feature
│   │   ├── feature_histograms.png       # Feature value histograms
│   │   ├── feature_correlation_heatmap.png
│   │   ├── feature_radar.png
│   │   └── feature_tsne.png
│   │
│   ├── 📂 models/
│   │   ├── sklearn_best_confusion_matrix.png
│   │   ├── lopo_per_participant_accuracy.png
│   │   ├── sklearn_feature_importance.png
│   │   └── model_comparison_radar.png
│   │
│   └── 📂 xai/
│       ├── shap_bar_ExtraTrees.png          # Global feature importance
│       ├── shap_beeswarm_ExtraTrees.png     # Per-sample attribution
│       ├── shap_dependence_ExtraTrees.png   # Monotonic alpha relationship
│       ├── shap_waterfall_ExtraTrees.png    # Single-sample prediction trace
│       ├── lime_two_samples_ExtraTrees.png  # Local explanations
│       ├── lime_global_ExtraTrees.png       # LIME global summary
│       ├── pdp_alpha_ExtraTrees.png         # Partial dependence — alpha band
│       ├── pdp_theta_ExtraTrees.png         # Partial dependence — theta band
│       ├── ice_ExtraTrees.png               # Individual conditional expectation
│       ├── surrogate_decision_tree.png      # Depth-3 tree, 100% fidelity
│       ├── surrogate_logistic.png           # LR surrogate, 100% fidelity
│       └── surrogate_rules.txt             # Human-readable decision rules
│
├── 📄 requirements.txt          ← All dependencies pinned
└── 📄 README.md
```

> ⚠️ **Dataset not included** — custom EEG recordings from 4 participants. See [Dataset](#-dataset) section for protocol details and how to use your own data.

---

## 🚀 Quick Start

```bash
# 1. Clone the repo
git clone https://github.com/YOUR_USERNAME/eeg-mental-state-classification.git
cd eeg-mental-state-classification

# 2. Install dependencies
pip install -r requirements.txt

# 3. Point to your data — edit BASE_DIR in eeg_pipeline1.py
#    BASE_DIR = r"path/to/your/Custom Dataset"

# 4. Run the full pipeline (preprocessing → features → models → XAI)
python eeg_pipeline1.py
```

All outputs are saved automatically to `outputs_multiparticipant_v7/`.

---

## 📡 Dataset

**Device:** Emotiv EPOC Flex wireless EEG headset · 128 Hz · 2 channels (F7, F8)

**Participants:** 4 healthy adults (anonymised as P1–P4)

**Protocol:**
- **Relaxed:** Eyes closed, seated at rest, mind cleared
- **Concentrated:** Mental arithmetic / reading comprehension task

**Data volume:**
- 80 CSV files (4 participants × 2 states × 10 trials)
- After quality gating (peak > 250 µV or RMS > 60 µV rejected) and timestamp-based deduplication: **46 unique session-channel records**

**Why dataset is not included:** Raw EEG recordings of human participants. To use this pipeline with your own data, structure your folder as:

```
Custom Dataset/
├── ParticipantName/
│   ├── Relaxed/
│   │   ├── recording_2024.01.01T10.00.00.csv
│   │   └── ...
│   └── Concentrated/
│       └── ...
└── ...
```

Each CSV must contain `EEG.F7` and `EEG.F8` columns (Emotiv format). Update `PARTICIPANTS` and `BASE_DIR` in `eeg_pipeline1.py`.

---

## ⚙️ Pipeline Details

### 1 · Signal Preprocessing
| Step | Method | Why |
|---|---|---|
| Spike repair | MAD z-score (threshold=8) + linear interpolation | Robust to outliers; standard z-score inflated by spikes |
| DC removal | Median subtraction | Zero-phase; no distortion |
| Bandpass | 4th-order Butterworth 0.5–45 Hz, `filtfilt` | Zero-phase critical for PSR geometry |
| Notch | 50 Hz, ±1 Hz bandwidth | Indian power-line frequency |

### 2 · Empirical Mode Decomposition
- Adaptive decomposition — no fixed basis, no prior assumptions
- After bandpass filter: **IMF2 = Alpha (8–13 Hz)**, **IMF3 = Theta (4–8 Hz)**
- Both bands retained: alpha is primary discriminator, theta is complementary

### 3 · Phase Space Reconstruction
Based on **Takens' Embedding Theorem (1981)**. For delay τ (auto-estimated via autocorrelation 1/e criterion):

```
2D: p_k = (s_k, s_{k+τ})
3D: p_k = (s_k, s_{k+τ}, s_{k+2τ})
```

- **Relaxed alpha** → smooth rhythmic signal → **large ellipse** (mean EA = 254.5)
- **Concentrated alpha** → suppressed irregular signal → **small cloud** (mean EA = 82.4)
- Ratio: **3.1× larger** when relaxed · Mann-Whitney U = 520 (maximum possible) · p < 0.001

### 4 · Features (14 total = 7 per band × 2 bands)

| Feature | Method | Significance |
|---|---|---|
| `ellipse_area` | PCA eigenvalues → π × √λ₁ × √λ₂ | U=520, p<0.001 *** |
| `iqr_euclidean` | IQR of distances from 3D centroid | U=520, p<0.001 *** |
| `mean_ed_3d` | Mean distance from origin in 3D | U=520, p<0.001 *** |
| `iqr_x_2d` | IQR of s(t) coordinate | U=520, p<0.001 *** |
| `iqr_y_2d` | IQR of s(t+τ) coordinate | U=520, p<0.001 *** |
| `rms` | Root mean square amplitude | U=520, p<0.001 *** |
| `skewness` | 3rd standardised moment | p=0.061 (ns) |

All 6 alpha geometric features achieve **U=520** — the theoretical maximum (n_R=20, n_C=26). Perfect ordinal separation.

### 5 · Validation — Double LOPO
```
Outer loop: Hold out one participant entirely
  → Model trained on 3 participants, tested on 1
Inner loop: LOPO on remaining 3 for hyperparameter tuning
  → No information about test participant at any stage
```
Zero data leakage at both the model-selection and hyperparameter-tuning levels.

---

## 🔍 Explainable AI

Five XAI methods applied to ExtraTrees (97.8%) and MLP-128-64-32 (93.8%), all trained on full dataset for stable attributions:

| Method | Type | Key Finding |
|---|---|---|
| **SHAP** (TreeExplainer) | Global + Local | α ellipse area #1 · SHAP = 0.1285 |
| **LIME** | Local (model-agnostic) | α EA > 0.81 → highest local weight |
| **PDP** | Global marginal effect | Monotonically decreasing P(Concentrated) |
| **ICE** | Per-sample effect | Zero crossing lines → homogeneous effect |
| **Surrogate DT** (depth=3) | Global approximation | 100% fidelity · Root: α EA ≤ −0.204 |

**Cross-method consensus:** All 5 methods agree on the same feature ranking. The model learned the biologically correct rule:

```
IF alpha_ellipse_area (standardised) ≤ −0.204
    → CONCENTRATED
ELSE
    → RELAXED
```

This single rule, from a depth-3 decision tree surrogate, reproduces ExtraTrees' full 97.8% accuracy with 100% fidelity — confirming the feature space is **linearly separable**.

---

## 📈 Visual Results

<table>
<tr>
<td align="center"><b>PSR: Relaxed vs Concentrated</b></td>
<td align="center"><b>SHAP Feature Importance</b></td>
</tr>
<tr>
<td><img src="outputs_multiparticipant_v7/xai/psr2d_state_comparison.png" width="400"/></td>
<td><img src="outputs_multiparticipant_v7/xai/shap_bar_ExtraTrees.png" width="400"/></td>
</tr>
<tr>
<td align="center"><b>LOPO Per-Participant Accuracy</b></td>
<td align="center"><b>SHAP Beeswarm</b></td>
</tr>
<tr>
<td><img src="outputs_multiparticipant_v7/xai/lopo_per_participant_accuracy.png" width="400"/></td>
<td><img src="outputs_multiparticipant_v7/xai/shap_beeswarm_ExtraTrees.png" width="400"/></td>
</tr>
</table>

---

## 🛠️ Requirements

```txt
numpy>=1.24
pandas>=2.0
scipy>=1.10
scikit-learn>=1.3
PyEMD>=1.3
matplotlib>=3.7
torch>=2.0
shap>=0.43
lime>=0.2
```

Install all:
```bash
pip install -r requirements.txt
```

---

## 📄 Paper

This project accompanies a conference paper:

> **EEG-Based Mental State Classification Using EMD, Phase Space Reconstruction, and Explainable AI**
> Niharika · Centre of Excellence in Data Science and AI · Thapar Institute of Engineering and Technology

Key contributions:
1. Multi-band EMD strategy (alpha + theta jointly) outperforms single-band approaches
2. PSR geometric features capture nonlinear attractor structure inaccessible to FFT
3. Double-LOPO evaluation with zero leakage at both model-selection and tuning levels
4. Five-method XAI audit confirms biologically valid learning

---

## 🔭 Future Work

- [ ] Larger participant pool (≥15) for DL model competitiveness
- [ ] Fraser-Swinney mutual information criterion for τ estimation
- [ ] Real-time deployment via Emotiv EPOC Flex streaming API
- [ ] Transformer-based sequence models for large-cohort settings
- [ ] Multimodal fusion (EEG + GSR + HRV)
- [ ] Validation on public benchmarks (DEAP, SEED)

---

## 👩‍💻 Author

**Niharika** — Project Intern  
Centre of Excellence in Data Science and AI  
Thapar Institute of Engineering and Technology, Patiala  
Mentor: Dr. Sachin Kansal

---

## 📜 License

MIT License — see `LICENSE` for details.

---

<p align="center">
  <sub>Built with Python · scikit-learn · PyTorch · PyEMD · SHAP · LIME</sub>
</p>
