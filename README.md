# Deep Learning for Kepler Exoplanet Transit Classification

**CSCI-566 Deep Learning — Group Project**  
Yashraj Patel · Aneesha Patel · Prasad Patare · Jefferey Tao · Aarav Dev

---

## Project Overview

This repository classifies Kepler transit-like events as **planet candidates** (`1`) or **false positives** (`0`).

The final experiment uses the official NASA Kepler **DR25 Robovetter observed-TCE
catalog**. A deterministic seed-42 manifest contains **3,810 events from 2,000
stars**: 476 planet candidates and 3,334 false positives. The pipeline downloads
only those stars, constructs fixed-length global/local/secondary/odd/even views,
and evaluates controlled CNN ablations on one leakage-safe KepID split.

The validation-selected final model is a compact global+local CNN trained with
focal loss (`alpha=0.875`, `gamma=2.0`) and AdamW (`lr=0.001`). Across training
seeds 42, 43, and 44 it achieves **test PR-AUC 0.8026 +/- 0.0068**, **ROC-AUC
0.9403 +/- 0.0026**, and **F1 0.7465 +/- 0.0231**. Hyperparameters were selected
using validation data only; the test split was evaluated after the configuration
was locked.

The earlier 140-event Cumulative KOI pilot is retained only for provenance. It
is not directly comparable to the final DR25 experiment or published AstroNet
and ExoMiner benchmarks.

---

## Repository Structure

```
├── data/
│   ├── raw/                         # Downloaded Kepler FITS light curves (per KepID)
│   ├── processed/                   # Preprocessed numpy arrays + split_seed42.npz
│   ├── cache/                       # Lightkurve download cache
│   └── kepler_koi_filtered.csv      # Filtered Cumulative KOI catalog used by this pilot
├── src/
│   ├── data/
│   │   ├── download_data.py         # Download Cumulative KOI table + light curves
│   │   ├── download_dr25.py         # Official Robovetter labels + deterministic manifest
│   │   ├── preprocess_dr25.py       # Fixed DR25 views with quality filtering
│   │   ├── enrich_dr25_scalars.py   # Seven catalog scalar features
│   │   ├── enrich_dr25_centroids.py # Phase-folded pixel-centroid shift views
│   │   ├── create_split.py          # Leakage-free KepID split
│   │   ├── preprocess.py            # Phase-folding, binning, normalization
│   │   └── dataset.py               # PyTorch Dataset & DataLoader classes
│   ├── models/
│   │   ├── controlled_cnn.py        # Controlled final-DR25 view ablations
│   │   ├── baseline_dual_view_cnn.py # Plain dual-view 1D CNN (approach 0)
│   │   ├── approach1_cnn.py         # AstroNet++ (dual-view CNN + SE-attention)
│   │   ├── approach2_hybrid.py      # CNN-Transformer Hybrid
│   │   └── approach3_multiview.py   # Multi-Diagnostic Deep Network
│   ├── baselines/
│   │   └── train_baselines.py       # Majority / logistic / random forest
│   ├── training/
│   │   ├── train.py                 # Unified training loop
│   │   ├── losses.py                # BCE, Focal Loss, Weighted BCE
│   │   └── metrics.py               # ROC-AUC, PR-AUC, F1, balanced accuracy
│   └── evaluation/
│       ├── evaluate.py              # Original three-approach evaluation
│       └── evaluate_midterm.py      # Unified midterm comparison table
├── configs/
│   ├── baseline_dual_view_midterm.yaml
│   ├── approach1_midterm.yaml
│   ├── approach1_config.yaml
│   ├── approach2_config.yaml
│   ├── approach3_config.yaml
│   ├── final_dr25.yaml
│   └── final_tuned_global_local.yaml
├── results/
│   ├── checkpoints/                 # Original saved weights (do not overwrite for midterm)
│   ├── plots/
│   ├── metrics/
│   └── midterm_pilot/               # Corrected pilot experiments (seed 42)
├── scripts/
│   ├── run_midterm_pilot.sh
│   ├── prepare_final_dr25.sh
│   ├── run_final_experiments.sh
│   ├── tune_global_local.sh
│   ├── validate_top_configs.sh
│   ├── run_tuned_final.sh
│   ├── run_centroid_experiments.sh
│   └── lock_environment.sh
└── tests/
    └── test_midterm_pipeline.py
```

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

GPU wheels are optional. On Apple Silicon, PyTorch can use MPS when available.

### 2. Final DR25 preparation

The pilot already includes its processed arrays. The final DR25 stages are
independently gated and never run merely by installing or testing the project.

Create the official 2,000-star manifest and download exactly those stars:

```bash
bash scripts/prepare_final_dr25.sh --confirm-download
```

Preprocess already-downloaded stars and create the fixed seed-42 KepID split:

```bash
bash scripts/prepare_final_dr25.sh --confirm-preprocess
```

Use `--force` only when intentionally replacing outputs for the confirmed
stage. The downloader requires at least 50 GiB free by default and caches both
quarter FITS files and stitched arrays under `data/raw_dr25/`.

### 3. Final controlled experiments

Training seeds 42, 43, and 44 all reuse `split_seed42.npz`, so model variants
are compared on the same train/validation/test stars. Final runs use focal loss
without a weighted sampler.

```bash
bash scripts/run_final_experiments.sh --confirm-train --device auto

# One seed only
bash scripts/run_final_experiments.sh --confirm-train --seed 42 --device auto
```

Outputs are isolated under `results/final_dr25/seedXX/`. For controlled runs,
`--force` is accepted only for the exact selected seed directory and replaces
only matching run artifacts. It cannot target another seed or the midterm
directory.

### 4. Validation-only tuning and locked final model

The tuning scripts do not evaluate the test loader:

```bash
bash scripts/tune_global_local.sh --confirm-train --device auto
bash scripts/validate_top_configs.sh --confirm-train --device auto
```

After the winning configuration is fixed, run its three-seed test evaluation:

```bash
bash scripts/run_tuned_final.sh --confirm-train --device auto
```

Final metrics are written to `results/final_dr25/tuned_final/`.

### 5. Complete the remaining midterm-plan comparisons and analysis

The following commands preserve the frozen 2,000-star manifest, processed
light-curve views, seed-42 grouped split, and existing locked predictions.

Download the small official TCE parameter table and create the seven scalar
features specified in the midterm report. Missing values remain missing in the
saved raw feature array; every model fits imputation and standardization using
the training partition only.

```bash
python -m src.data.enrich_dr25_scalars --confirm-download
```

Generate the class/flag audit, fixed random visual sample, known PC and
stellar-eclipse checks, and preprocessing-diagnostic distributions:

```bash
caffeinate -i python -m src.evaluation.audit_dr25
```

Run only the missing three-seed scalar baselines, scalar-context ablation, and
AstroNet++ capacity comparison:

```bash
caffeinate -i bash scripts/run_remaining_midterm_models.sh \
  --confirm-train --device auto
```

Require one unified results table to contain every required run and seed, then
create star-level bootstrap intervals and Robovetter-linked error analysis:

```bash
python -m src.evaluation.aggregate_seeds --require-complete
python -m src.evaluation.final_error_analysis
python -m pytest -q
python -m src.evaluation.check_midterm_completion
```

Do not regenerate the final paper or push the repository until the aggregate
command reports no missing run/seed pairs and the full test suite passes.

### 6. Pixel-centroid views

Robovetter-linked error analysis showed that most locked-model false positives
carry the centroid-offset flag: a background eclipsing binary blended into the
aperture moves the photocenter during "transit", which the 1D flux views cannot
see. Each Kepler long-cadence cadence records a flux-weighted pixel centroid
(`MOM_CENTR1` column, `MOM_CENTR2` row); the downloader already caches these as
`cent1.npy`/`cent2.npy`, so no new download is needed.

`src/data/enrich_dr25_centroids.py` turns them into two views per event, in the
exact row order of the existing arrays:

- the series is split into segments at time gaps (> 0.5 d) and at pixel jumps
  (> 1 px) between out-of-transit cadences, because the quarterly 90-degree
  roll puts the star on a different CCD each quarter (a large in-transit shift
  is never treated as a jump);
- each segment's column and row are detrended by a running median of the
  out-of-transit cadences only (same window and transit mask as the flux
  detrending), interpolated across the masked transit;
- the per-cadence displacement magnitude `hypot(d_col, d_row)` is used because
  it is invariant to the quarterly roll (a signed per-axis shift would flip
  between quarters and cancel in the fold);
- it is phase-folded and median-binned into `centroid_global_views.npy`
  (2001 bins) and `centroid_local_views.npy` (201 bins, same window as the
  local flux view), then robust-standardized like every other view.

Some Robovetter false positives have ephemerides whose predicted transit
windows (+/- 1.5 durations) cover the whole orbit, leaving no out-of-transit
cadences; like the flux detrending, these fall back to an unmasked running
median. (Without this, 149 events, all false positives, got empty views, which
would have made an all-zero centroid view a label shortcut.) Events without usable
centroids keep all-zero views (never dropped); `centroid_audit.json` reports
how many, by label. On the DR25 subset every event (3,810 of 3,810) has
centroid views. Existing views, scalars, and
`split_seed42.npz` are not modified, so all earlier runs stay reproducible.

```bash
bash scripts/prepare_final_dr25.sh --confirm-centroids   # needs data/raw_dr25
bash scripts/run_centroid_experiments.sh --confirm-train --device auto
python -m src.evaluation.final_error_analysis
```

New controlled variants (approach 4):

| Variant | Inputs | Fusion |
|---|---|---|
| `global_local_centroid` | global + local flux, centroid global + local | concat |
| `all_views_scalar_centroid_cross_attn` | five flux views, seven scalars, centroid global + local | cross-attention; centroid tokens join the context keys/values |

Centroid views have their own encoders (not shared with flux). The runner also
reproduces `all_views_scalar_cross_attn` with the same command if its metrics
are missing. `final_error_analysis` writes
`false_positives_by_flag_and_model.csv`, which counts centroid-offset false
positives per model and seed to test whether the centroid branch removes them.
`aggregate_seeds` reports the cross-attention and centroid runs whenever their
metrics exist, but `--require-complete` still checks only the original runs.

### 7. Midterm corrected pilot (legacy/provenance)

This run uses the saved KepID group split, ordinary BCE with a weighted sampler, validation PR-AUC early stopping, and writes only under `results/midterm_pilot/seed42/`.

```bash
bash scripts/run_midterm_pilot.sh
```

Equivalent commands:

```bash
python src/baselines/train_baselines.py \
  --processed-dir data/processed \
  --output-dir results/midterm_pilot/seed42 \
  --seed 42

python src/training/train.py \
  --approach 0 \
  --config configs/baseline_dual_view_midterm.yaml \
  --processed-dir data/processed \
  --results-dir results/midterm_pilot/seed42 \
  --device auto

python src/training/train.py \
  --approach 1 \
  --config configs/approach1_midterm.yaml \
  --processed-dir data/processed \
  --results-dir results/midterm_pilot/seed42 \
  --device auto

python src/evaluation/evaluate_midterm.py \
  --results-dir results/midterm_pilot/seed42
```

### 8. Original three-approach training (legacy)

```bash
python src/training/train.py --approach 1 --epochs 100
python src/training/train.py --approach 2 --epochs 100
python src/training/train.py --approach 3 --epochs 120
python src/evaluation/evaluate.py
```

---

## Model Architectures

| Approach | Name | Description |
|---|---|---|
| 0 | Dual-View CNN | Plain global+local 1D CNN (midterm baseline) |
| 1 | AstroNet++ | Dual-view 1D CNN + residual blocks + SE attention |
| 2 | CNN-Transformer | CNN feature extractor → multi-head self-attention |
| 3 | Multi-Diagnostic | 6-branch network + cross-branch attention + gated fusion |
| 4 | Controlled Multi-View CNN | Final DR25 view ablations and tuned global+local model |

The midterm comparison also includes majority-class, logistic regression, and random forest baselines on scalar features. Those are comparison baselines on this 140-event sample, not claims of architectural superiority.

---

## How to read results

- `results/` is the original uncorrected pilot (training bugs such as `drop_last=True` and `patience // 5`). Keep it for provenance; do not treat it as the midterm table.
- `results/midterm_pilot/` contains the corrected seed-42 pilot used for the midterm writeup.
- `results/final_dr25/summary/` contains the controlled view-ablation results.
- `results/final_dr25/tuning/` contains validation-only hyperparameter comparisons.
- `results/final_dr25/tuned_final/` contains the locked three-seed final test results.
- `results/final_dr25/original_cross_attn/` holds the original cross-attention run's per-seed metrics and histories (training settings not recorded), kept beside the recorded rerun.
- `results/final_dr25/seedXX/` holds per-seed metrics, training histories, test predictions, and resolved configs for the pixel-centroid follow-up (see below). Its `tuned_global_local_a0875_g20_lr0001_*` files are the 2026-12-07 retrain, not the original locked run.
- Published AstroNet (2018) and ExoMiner (2022) numbers belong in literature discussion only. They must **not** be placed in the same results table, because they were evaluated on different data.

### Final DR25 results

| Model | PR-AUC | ROC-AUC | Accuracy | Balanced accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Majority | 0.1190 +/- 0.0000 | 0.5000 +/- 0.0000 | 0.8810 +/- 0.0000 | 0.5000 +/- 0.0000 | 0.0000 +/- 0.0000 | 0.0000 +/- 0.0000 | 0.0000 +/- 0.0000 |
| Scalar logistic regression | 0.4198 +/- 0.0000 | 0.8752 +/- 0.0000 | 0.8205 +/- 0.0000 | 0.7651 +/- 0.0000 | 0.3659 +/- 0.0000 | 0.6923 +/- 0.0000 | 0.4787 +/- 0.0000 |
| Scalar random forest | 0.7893 +/- 0.0005 | 0.9547 +/- 0.0006 | 0.9310 +/- 0.0011 | 0.8100 +/- 0.0080 | 0.7385 +/- 0.0087 | 0.6513 +/- 0.0178 | 0.6920 +/- 0.0080 |
| Plain global + local CNN | 0.7861 +/- 0.0325 | 0.9384 +/- 0.0083 | 0.9328 +/- 0.0085 | 0.8310 +/- 0.0372 | 0.7354 +/- 0.0738 | 0.6974 +/- 0.0847 | 0.7112 +/- 0.0351 |
| Global + local + secondary | 0.7509 +/- 0.0600 | 0.9453 +/- 0.0075 | 0.9249 +/- 0.0063 | 0.8332 +/- 0.0304 | 0.6780 +/- 0.0431 | 0.7128 +/- 0.0694 | 0.6926 +/- 0.0273 |
| Global + local + odd/even | 0.7710 +/- 0.0150 | 0.9406 +/- 0.0072 | 0.9280 +/- 0.0166 | 0.8416 +/- 0.0324 | 0.6954 +/- 0.0996 | 0.7282 +/- 0.0694 | 0.7077 +/- 0.0564 |
| All diagnostic views | 0.7693 +/- 0.0170 | 0.9510 +/- 0.0006 | 0.9304 +/- 0.0018 | 0.8319 +/- 0.0095 | 0.7106 +/- 0.0198 | 0.7026 +/- 0.0235 | 0.7061 +/- 0.0053 |
| All views + seven scalars | 0.8240 +/- 0.0398 | 0.9635 +/- 0.0012 | 0.9365 +/- 0.0118 | 0.8331 +/- 0.0219 | 0.7542 +/- 0.0681 | 0.6974 +/- 0.0387 | 0.7240 +/- 0.0451 |
| AstroNet++ capacity comparison | 0.8120 +/- 0.0128 | 0.9464 +/- 0.0078 | 0.9383 +/- 0.0110 | 0.8652 +/- 0.0121 | 0.7341 +/- 0.0742 | 0.7692 +/- 0.0308 | 0.7492 +/- 0.0312 |
| Pre-locked tuned global + local CNN | 0.8026 +/- 0.0068 | 0.9403 +/- 0.0026 | 0.9426 +/- 0.0083 | 0.8410 +/- 0.0178 | 0.7963 +/- 0.0757 | 0.7077 +/- 0.0462 | 0.7465 +/- 0.0231 |

Values are means across training seeds 42-44; `+/-` denotes sample standard
deviation. These results characterize this documented subset and protocol; do
not claim that they outperform published systems evaluated on different data.

The pre-locked tuned CNN remains the primary model because its hyperparameters
were selected using validation data before final test evaluation. The
all-views-plus-scalars and AstroNet++ rows are planned comparison experiments,
not reasons to reselect the primary model after seeing test results. For the
locked model, star-level bootstrap 95% PR-AUC intervals were 0.6800-0.8869,
0.6955-0.8792, and 0.7002-0.8933 for seeds 42, 43, and 44. Centroid-offset
flags accounted for 6/8, 13/20, and 6/9 false positives across those seeds.
The added diagnostic views corrected some reference-model errors but introduced
more: all views corrected 29 and introduced 33, odd/even corrected 32 and
introduced 40, and secondary corrected 28 and introduced 41.

### Pixel-centroid follow-up (post-lock)

These four models were trained together in one session (2026-12-07, Colab T4)
on the rebuilt DR25 arrays (3,810 events, 2,000 stars, identical seed-42 split:
546 test events, 65 planet candidates), all with focal alpha 0.875, gamma 2.0,
lr 0.001 (`scripts/run_tuned_final.sh` and
`scripts/run_centroid_experiments.sh`). Every run's exact settings are in
`results/final_dr25/seedXX/checkpoints/*_resolved_config.json`. Compare rows
within this table; the locked global + local model was retrained here so the
comparison is like for like.

| Model | PR-AUC | ROC-AUC | Accuracy | Balanced accuracy | Precision | Recall | F1 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Locked global + local (retrained) | 0.7940 +/- 0.0265 | 0.9435 +/- 0.0037 | 0.9389 +/- 0.0074 | 0.8456 +/- 0.0078 | 0.7592 +/- 0.0662 | 0.7231 +/- 0.0266 | 0.7389 +/- 0.0173 |
| Global + local + centroid | 0.8653 +/- 0.0023 | 0.9549 +/- 0.0034 | 0.9579 +/- 0.0032 | 0.8696 +/- 0.0308 | 0.8775 +/- 0.0302 | 0.7538 +/- 0.0671 | 0.8090 +/- 0.0245 |
| All views + seven scalars (cross-attention) | 0.8475 +/- 0.0126 | 0.9645 +/- 0.0024 | 0.9432 +/- 0.0048 | 0.8502 +/- 0.0029 | 0.7817 +/- 0.0385 | 0.7282 +/- 0.0089 | 0.7536 +/- 0.0147 |
| All views + seven scalars + centroid (cross-attention) | 0.8907 +/- 0.0029 | 0.9664 +/- 0.0025 | 0.9615 +/- 0.0037 | 0.8872 +/- 0.0197 | 0.8793 +/- 0.0545 | 0.7897 +/- 0.0470 | 0.8302 +/- 0.0135 |

The retrained locked model is within run-to-run variation of the pre-locked
row above (PR-AUC 0.7940 vs 0.8026). The original cross-attention run (Aarav
Dev, commit `29211bb`), whose training settings were not recorded, reported
PR-AUC 0.8636 +/- 0.0161 and F1 0.7825 +/- 0.0043. Its metric files are kept
unchanged in `results/final_dr25/original_cross_attn/`; the table above uses the
recorded rerun of the same architecture so every row shares identical settings.

False positives on the test set (from
`results/final_dr25/final_analysis/false_positives_by_flag_and_model.csv`;
the test set holds 481 false-positive events, 90 of them centroid-offset
flagged):

| Model | False positives (seeds 42/43/44) | Centroid-offset false positives |
|---|---|---|
| Locked global + local (retrained) | 17 / 20 / 9 | 12 / 10 / 7 |
| Global + local + centroid | 5 / 10 / 6 | 2 / 4 / 3 |
| All views + seven scalars (cross-attention) | 16 / 14 / 10 | 11 / 10 / 6 |
| All views + seven scalars + centroid (cross-attention) | 4 / 6 / 12 | 2 / 3 / 3 |

Caveats: the centroid branch was motivated by the test-set error analysis of
the locked model, so these are post-lock follow-up experiments rather than a
validation-selected replacement for the primary model. Robovetter's own
centroid-offset test uses the same flux-weighted centroids, so part of the gain
reflects the network learning that diagnostic. Three seeds on one split with
65 test planet candidates is a small sample.

---

## Tests

```bash
python -m pytest -q
```

Tests use local fixtures and mocks; they do not download astronomy data or
train a full model. To capture the complete resolved environment after
installation:

```bash
bash scripts/lock_environment.sh
```

This writes `requirements-final-lock.txt` using `python -m pip freeze --all`.

## Execution gates

| Flag | Authorizes |
|---|---|
| `--confirm-download` | Label and FITS network downloads only |
| `--confirm-preprocess` | Full cached-data preprocessing only |
| `--confirm-centroids` | Centroid views from cached data (`prepare_final_dr25.sh`) |
| `--confirm-train` | Neural-network training only |

The flags are independent. Confirming one stage does not authorize another.
All new Python entry points support `--help`; download and preprocessing entry
points support `--debug` for verbose logging.

---

## Research Paper

The evidence-backed final paper and its plots can be regenerated from
the saved CSV, JSON, and NPZ artifacts:

```bash
python generate_research_paper_pdf.py
```

- **Final paper**: [`Kepler_DR25_Final_Research_Paper.pdf`](./Kepler_DR25_Final_Research_Paper.pdf)
- **Generator**: [`generate_research_paper_pdf.py`](./generate_research_paper_pdf.py)
- **Plots**: [`results/final_dr25/final_report_plots/`](./results/final_dr25/final_report_plots/)
- **Plain-language team guide**: [`Kepler_DR25_Project_Team_Guide.docx`](./Kepler_DR25_Project_Team_Guide.docx)
- **Team guide generator**: [`generate_team_project_guide.py`](./generate_team_project_guide.py)

The older `Kepler_Exoplanet_Classification_Research_Paper.pdf` is retained only
as historical provenance and must not be submitted as the final DR25 report.

---

## Data Sources

- **Legacy pilot catalog**: [NASA Cumulative KOI Catalog](https://exoplanetarchive.ipac.caltech.edu/docs/data_page.html)
- **DR25 labels**: [NASA Kepler Robovetter](https://github.com/nasa/kepler-robovetter)
- **DR25 TCE documentation**: [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu/docs/Kepler_TCE_docs.html)
- **Light Curves**: [STScI Mikulski Archive for Space Telescopes (MAST)](https://archive.stsci.edu/missions/kepler/lightcurves/)
