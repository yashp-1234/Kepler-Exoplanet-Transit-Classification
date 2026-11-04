# 🪐 Deep Learning for Kepler Exoplanet Transit Classification

**CSCI-566 Deep Learning — Group Project**  
Yashraj Patel · Aneesha Patel · Prasad Patare · Jefferey Tao · Aarav Dev

---

## Project Overview

Automated classification of Kepler Threshold Crossing Events (TCEs) as **planet candidates** or **false positives** using three progressively sophisticated deep learning approaches.

We compare against published benchmarks (AstroNet: AUC ~0.988, ExoMiner: AUC ~0.990) with the goal of surpassing them.

---

## Repository Structure

```
├── data/
│   ├── raw/                    # Downloaded Kepler FITS light curves (per KepID)
│   ├── processed/              # Preprocessed numpy arrays
│   ├── cache/                  # Lightkurve download cache
│   └── dr25_tce_filtered.csv   # Filtered DR25 TCE labels
├── src/
│   ├── data/
│   │   ├── download_data.py    # Download DR25 TCE table + light curves
│   │   ├── preprocess.py       # Phase-folding, binning, normalization
│   │   └── dataset.py          # PyTorch Dataset & DataLoader classes
│   ├── models/
│   │   ├── approach1_cnn.py    # AstroNet++ (dual-view CNN + SE-attention)
│   │   ├── approach2_hybrid.py # CNN-Transformer Hybrid
│   │   └── approach3_multiview.py # Multi-Diagnostic Deep Network
│   ├── training/
│   │   ├── train.py            # Unified training loop
│   │   ├── losses.py           # Focal Loss, Weighted BCE
│   │   └── metrics.py          # ROC-AUC, PR-AUC, F1, etc.
│   └── evaluation/
│       ├── evaluate.py         # Full evaluation + comparison table
│       └── visualize.py        # Plots and visualizations
├── configs/
│   ├── approach1_config.yaml
│   ├── approach2_config.yaml
│   └── approach3_config.yaml
├── results/
│   ├── checkpoints/            # Saved model weights
│   ├── plots/                  # ROC curves, PR curves, confusion matrices
│   └── metrics/                # JSON metric files + training history CSVs
└── notebooks/                  # EDA and exploration notebooks
```

---

## Quick Start

### 1. Install Dependencies
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
pip install pandas scipy scikit-learn matplotlib seaborn tqdm requests
pip install lightkurve astropy
```

### 2. Download Data
```bash
# Download TCE table + light curves for 5000 stars
python src/data/download_data.py --max-stars 5000

# Or just the TCE table to start
python src/data/download_data.py --tce-only
```

### 3. Preprocess
```bash
python src/data/preprocess.py
```

### 4. Train Models
```bash
# Train all three approaches (run sequentially or on separate machines)
python src/training/train.py --approach 1 --epochs 100
python src/training/train.py --approach 2 --epochs 100
python src/training/train.py --approach 3 --epochs 120
```

### 5. Evaluate & Compare
```bash
python src/evaluation/evaluate.py
```

---

## Model Architectures

| Approach | Name | Key Innovation |
|---|---|---|
| 1 | **AstroNet++** | Dual-view 1D CNN + Residual blocks + SE attention + Focal Loss |
| 2 | **CNN-Transformer** | CNN feature extractor → Multi-head self-attention Transformer |
| 3 | **Multi-Diagnostic** | 6-branch network + cross-branch attention + gated fusion |

---

## Target Benchmarks & Results Achieved

| Model | PR-AUC | ROC-AUC | Test Precision | Test Accuracy |
|---|---|---|---|---|
| **Approach 1: AstroNet++ (Ours)** | **0.9548** | **0.7843** | **92.3%** | **70.0%** |
| **Approach 2: CNN-Transformer (Ours)** | 0.8936 | 0.6471 | 90.9% | 60.0% |
| **Approach 3: Multi-Diagnostic (Ours)** | 0.8293 | 0.5098 | 90.9% | 60.0% |
| AstroNet Baseline (2018) | -- | 0.9880 | -- | 96.0% |
| ExoMiner Baseline (2022) | -- | 0.9900+ | -- | 97.0% |

---

## Research Paper

A comprehensive 5-page research paper report detailing the scientific background, astrophysics of transit vetting, representation engineering, model architectures, and benchmark evaluations is included:
- **Paper PDF**: [`Kepler_Exoplanet_Classification_Research_Paper.pdf`](./Kepler_Exoplanet_Classification_Research_Paper.pdf)
- **PDF Generator Script**: [`generate_research_paper_pdf.py`](./generate_research_paper_pdf.py)

---

## Data Sources

- **Catalog**: [NASA Cumulative KOI Catalog](https://exoplanetarchive.ipac.caltech.edu/docs/data_page.html)
- **Light Curves**: [STScI Mikulski Archive for Space Telescopes (MAST)](https://archive.stsci.edu/missions/kepler/lightcurves/)
