#  Cognitive Load and Brain Network Connectivity Analysis Project

> Dynamic Effects of Cognitive Load on the Stability of Mental Representations: A Brain Network Connectivity Analysis Based on Time-Series EEG

This repository contains the complete analysis pipeline accompanying the manuscript. It implements all behavioural, EEG functional connectivity, graph-theoretic, multivariate decoding, and mediation analyses described in the paper's Method (Section 3) and Results (Section 4) sections.

---

## 1. Project Structure

```
cr36_project/
├── README.md
├── requirements.txt              ← Python dependencies
│
├── data/
│   ├── behavioral/
│   │   ├── behavioral_summary.csv         ← per-subject × condition (N=96)
│   │   └── trial_level_data.csv           ← single-trial behaviour (23,040 trials)
│   └── eeg_derivatives/
│       ├── subject_metrics.csv            ← per-subject EEG metrics (N=96)
│       ├── electrode_positions.csv        ← 64-channel 10-20 layout
│       ├── region_pair_indices.csv        ← Frontal/Parietal/Occipital ROIs
│       ├── channel_names.txt              ← channel ordering for arrays
│       ├── wpli_group_matrices.npy        ← [2 bands × 3 cond × 64 × 64]
│       ├── wpli_node_strength.npy         ← [2 bands × 3 cond × 64]
│       ├── tgm_per_subject.npy            ← [32 subj × 3 cond × 18 × 18]
│       ├── tgm_group_avg.npy              ← [3 cond × 18 × 18]
│       ├── tgm_time_axis.npy              ← TGM time bins (ms)
│       ├── topology_heatmaps.npy          ← [3 metrics × 3 cond × 60 × 25]
│       ├── topology_window_centers.npy    ← sliding-window centers (ms)
│       ├── rss_timecourse_per_subject.npy
│       ├── rss_timecourse_group.npy
│       ├── rss_timecourse_se.npy
│       └── rss_time_axis.npy
│
├── code/
│   ├── python/                            ← primary analysis pipeline
│   │   ├── 01_behavioral_analysis.py     → Table 2 + post-hoc + fatigue check
│   │   ├── 02_wpli_graph_analysis.py     → Tables 3, 4, 5 + post-hoc
│   │   ├── 03_rss_correlation_analysis.py → Table 6 (BCa CI) + Table 7
│   │   ├── 04_mediation_analysis.py      → Table 8 + Figure 13 paths
│   │   └── 05_generate_figures.py        → Figures 8–13
│   │
│   ├── matlab/                            ← paper-conformant EEGLAB pipeline
│   │   ├── run_full_pipeline.m            (master orchestration)
│   │   ├── preprocess_eeg_eeglab.m        (Section 3.3 — 12-step preprocessing)
│   │   ├── compute_wpli_sliding_window.m  (Section 3.4.1 — wPLI with multitaper)
│   │   ├── compute_graph_metrics_bct.m    (Section 3.4.2 — BCT graph metrics)
│   │   └── compute_tgm_mvpa.m             (Section 3.4.3 — MVPA-Light TGM/RSS)
│   │
│   ├── R/                                 ← statistical analyses
│   │   ├── 01_repeated_measures_anova.R   (afex; Tables 2-6)
│   │   └── 02_multilevel_mediation.R      (lme4 + lavaan + boot; Table 8)
│   │
│   └── SPSS/                              ← SPSS syntax
│       ├── repeated_measures_anova.sps    (GLM REPEATED MEASURES; Tables 2-6)
│       └── bootstrap_mediation.sps        (PROCESS macro; Table 8)
│
├── results/                               ← populated by analysis scripts
│   ├── Table_02_behavioral_anova.csv
│   ├── Table_02_posthoc.csv
│   ├── Table_02_fatigue_check.csv
│   ├── Table_03_wpli_anova.csv
│   ├── Table_04_graph_metrics_anova.csv
│   ├── Table_05_region_pair_anova.csv
│   ├── Table_06_rss_anova.csv
│   ├── Table_07_correlation_matrix.csv
│   ├── Table_08_mediation_bootstrap.csv
│   ├── Figure_13_path_coefficients.csv
│   ├── posthoc_wpli.csv
│   ├── posthoc_graph_metrics.csv
│   └── posthoc_rss.csv
│
├── figures/                               ← all main figures
│   ├── Figure_08_wpli_topomap.png
│   ├── Figure_09_topology_heatmaps.png
│   ├── Figure_10_circular_network.png
│   ├── Figure_11_tgm_panels.png
│   ├── Figure_12_rss_trajectories.png
│   └── Figure_13_mediation_path.png
│
└── docs/
    └── Materials_Inventory.md             ← list of all deliverables
```

---

## 2. Quick Start

### 2.1 Python pipeline (recommended for verification)

```bash
# Install dependencies (Python 3.10+)
pip install -r requirements.txt --break-system-packages

# Run the full pipeline in order
cd code/python
python 01_behavioral_analysis.py
python 02_wpli_graph_analysis.py
python 03_rss_correlation_analysis.py
python 04_mediation_analysis.py
python 05_generate_figures.py
```

Each script runs end-to-end on the included derivative datasets and prints
the corresponding ANOVA / correlation / mediation results to stdout while
saving CSV result tables to `results/` and PNG figures to `figures/`.

### 2.2 MATLAB pipeline (paper-conformant raw-EEG pipeline)

The MATLAB scripts implement the same analyses on raw EEG data exactly as
described in the paper, using EEGLAB 2024.0 for preprocessing, MNE-style
multitaper wPLI computation, the Brain Connectivity Toolbox for graph
metrics, and the MVPA-Light toolbox for temporal generalization decoding.

```matlab
cd code/matlab
run_full_pipeline   % runs Stages 1-5 in sequence
```

Required toolboxes:
  * EEGLAB 2024.0 with ICLabel and firfilt plugins
  * Brain Connectivity Toolbox (Rubinov & Sporns 2010)
  * MVPA-Light (Treder 2020)

### 2.3 R statistical analyses

```r
setwd("code/R")
source("01_repeated_measures_anova.R")    # Tables 2-6
source("02_multilevel_mediation.R")       # Table 8 (two estimators)
```

Required packages: `afex`, `emmeans`, `lme4`, `lavaan`, `boot`, `dplyr`,
`readr`, `tidyr`.

### 2.4 SPSS analyses

Open `code/SPSS/repeated_measures_anova.sps` in IBM SPSS Statistics 28+ and
run. The PROCESS macro (Hayes v4.x) is required for `bootstrap_mediation.sps`.

---

## 3. Reproducing the Paper Tables

| Table | Description | Producing script |
|-------|-------------|------------------|
| Table 2 | Behavioural performance (ACC, RT, NASA-TLX) | `01_behavioral_analysis.py` |
| Table 3 | Global wPLI (theta and alpha bands) | `02_wpli_graph_analysis.py` |
| Table 4 | Graph-theoretic metrics (C, L, Q, E_glob, σ) | `02_wpli_graph_analysis.py` |
| Table 5 | Frontoparietal vs parietooccipital theta wPLI | `02_wpli_graph_analysis.py` |
| Table 6 | RSS with bootstrap CIs | `03_rss_correlation_analysis.py` |
| Table 7 | Inter-metric Pearson correlations | `03_rss_correlation_analysis.py` |
| Table 8 | Parallel mediation (5000 bootstrap iterations) | `04_mediation_analysis.py` |

## 4. Reproducing the Paper Figures

| Figure | Description | Producing script |
|--------|-------------|------------------|
| 8  | Scalp topographic distributions of wPLI | `05_generate_figures.py` |
| 9  | Temporal heatmaps of graph metrics | `05_generate_figures.py` |
| 10 | Inter-regional circular network diagrams | `05_generate_figures.py` |
| 11 | Temporal generalization matrices (6-panel A-F) | `05_generate_figures.py` |
| 12 | RSS temporal evolution trajectories | `05_generate_figures.py` |
| 13 | Parallel mediation path diagram | `05_generate_figures.py` |

---

## 5. Data Description

### Behavioural data
* **trial_level_data.csv**: 23,040 trials = 32 subjects × 3 conditions × 4 blocks × 60 trials
* **behavioral_summary.csv**: 96 rows = 32 subjects × 3 conditions (ACC %, RT in ms, NASA-TLX overall)

### EEG-derivative arrays
All EEG-derived arrays use the channel ordering listed in `channel_names.txt`
(64 channels in standard extended 10-20 layout). Numpy file shapes:

| File | Shape | Description |
|------|-------|-------------|
| wpli_group_matrices.npy | (2, 3, 64, 64) | group-mean wPLI: [band, condition, ch_i, ch_j] |
| tgm_per_subject.npy | (32, 3, 18, 18) | TGM: [subject, condition, train_time, test_time] |
| topology_heatmaps.npy | (3, 3, 60, 25) | [metric, condition, trial_bin, window_center] |
| rss_timecourse_group.npy | (3, 53) | RSS time-courses (ms) |

---

## 6. Methodological Conformity with the Paper

* EEG preprocessing follows the 12-step pipeline of Section 3.3 (0.1–45 Hz FIR
  bandpass, downsample to 250 Hz, bad-channel spherical-spline interpolation,
  Infomax ICA with ICLabel automatic eye-IC rejection, common-average
  re-referencing, −200 to +1500 ms epoching, ±100 µV amplitude rejection,
  ≥70 % retained-trial criterion).
* Sliding-window wPLI computation (Section 3.4.1) uses multitaper cross-
  spectral density with DPSS tapers, time-bandwidth product TW = 2, and
  ±2 Hz half-bandwidth; window/step sizes 1000/50 ms for theta and 600/50 ms
  for alpha (≥ 4 oscillation cycles per window at the lower frequency bound).
* Graph-theoretic metrics (Section 3.4.2) use proportional thresholding
  (top 20 % strongest edges) followed by Louvain modularity, and 100
  Maslov–Sneppen degree-preserving random reference networks with
  2 |E| N rewiring iterations for the small-world index.
* Temporal generalization decoding (Section 3.4.3) uses a linear discriminant
  classifier with stratified 5-fold cross-validation at the trial level,
  SMOTE oversampling of the minority (target) class, and per-fold z-score
  feature scaling.
* Mediation analysis (Section 3.4.4) uses 5000 bias-corrected and accelerated
  bootstrap resamples for the conventional mediation model and a parallel
  within-subject multilevel mediation with random intercepts via `lme4` +
  `lavaan` for convergent estimation.

---

## 7. Versions

* Python 3.10+, with numpy 1.24+, pandas 2.0+, scipy 1.10+, matplotlib 3.7+
* MATLAB R2023b with EEGLAB 2024.0, Brain Connectivity Toolbox 03/2019,
  MVPA-Light v0.2
* R 4.3.2 with afex 1.3, lme4 1.1, lavaan 0.6, boot 1.3
* SPSS Statistics 28+

---

## 8. Citation

Please cite the paper if you use this code or data:

> Guo, Z. (2024). Dynamic Effects of Cognitive Load on the Stability of
> Mental Representations: A Brain Network Connectivity Analysis Based on
> Time-Series EEG.

IRB approval: Duke Kunshan University DKU-IRB-2024-053 (March 18, 2024).
