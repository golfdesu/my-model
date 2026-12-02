# EV Charging Load Forecasting Benchmark Suite

A high-performance multi-seed benchmarking and publication engine for Electric Vehicle (EV) aggregate charging load forecasting, evaluating **32 deep learning, state-space, tree-based, and statistical architectures** across deterministic seeds.

Part of the **4-Pillar Scientific Research Ecosystem (Unified HPO + Benchmark Monorepo)**:
1. **Obsidian Thesis Vault**: Theoretical foundations, mathematical proofs, literature digests, and BibTeX citations.
2. **Hyperparameter Optimization & End-to-End Pipeline (`hpo/`, `pipeline/`, `architectures/`)**: Optuna TPE search, automated $\epsilon = 0.01$ parsimony selection (*Hastie et al., 2009*), and shared Model 00 architecture module (`architectures/model00_v9.py`) merged into this monorepo (legacy `../hyperparameter_tuning` retained read-only as archive).
3. **Multi-Seed Benchmark Suite (This Repository)**: 10-seed robustness evaluation, hardware profiling, and automated publication tables/plots.
4. **Publication Visualization Engine (`../bencmark`)**: 4K publication figures linked via directory junctions.

---

## ⚡ Quick Start

### 1. Environment Setup
```bash
python -m venv .venv
# Linux / HPC
source .venv/bin/activate
# Windows
.venv\Scripts\activate

pip install -r requirements.txt
```

### 2. Run Single Model Benchmark or End-to-End Pipeline
```bash
# Run End-to-End Pipeline: Optuna HPO -> Parsimony Selection -> 10-Seed Benchmark (Model 00 v9)
python pipeline/run_hpo_to_benchmark.py --dataset acn_caltech_ready_v3
python pipeline/run_hpo_to_benchmark.py --dataset acn_jpl_ready_v3

# Or run HPO standalone / 10-seed Benchmark standalone
python hpo/00_hpo_tfm_custom_pytorch.py
python 00_tfm_custom_pytorch.py

# Or any canonical baseline (e.g., PatchTST, iTransformer, S-Mamba)
python 06_tfm_ptst_pytorch.py
```

### 3. Run on HPC Cluster (SLURM)
```bash
# End-to-end Pipeline on H100 (HPO -> Parsimony -> 10-Seed)
sbatch slurm/run_pipeline_00_v9_caltech_h100.sbatch
sbatch slurm/run_pipeline_00_v9_jpl_h100.sbatch

# Benchmark-only / HPO-only jobs
sbatch slurm/run_benchmark_00_v9_caltech_h100.sbatch
sbatch slurm/hpo/run_hpo_00_v9_caltech_h100.sbatch
```

### 4. Aggregate Results into Publication Tables & Plots
```bash
# Aggregate across all 4 benchmark datasets simultaneously
python tools/aggregate_benchmark.py --dataset all

# Or aggregate a specific dataset
python tools/aggregate_benchmark.py --dataset acn_caltech
```
Generates:
- `outputs/<dataset>/benchmark_summary.csv` — Comprehensive metric summary table
- `outputs/<dataset>/benchmark_seeds.csv` — Full 10-seed raw metric evaluation logs
- `docs/benchmark_multi_dataset_summary.md` — Unified cross-dataset ranking matrix
- `docs/benchmark_summary.md` & `docs/benchmark_summary.tex` — Publication Markdown & LaTeX Booktabs tables
- `plots/<dataset>/benchmark_mae_ranking.png` — Model ranking bar chart with error bars
- `plots/<dataset>/benchmark_horizon_mae.png` — Multi-step error propagation across $H = 1 \dots 48$
- `plots/<dataset>/benchmark_pareto_efficiency.png` — Pareto frontier (MAE vs Runtime/VRAM)

---

## 📊 Scientific Protocol & Invariants

All models are strictly evaluated under non-negotiable scientific ground truths to prevent data leakage:
- **Dataset**: Caltech & JPL Adaptive Charging Network (ACN) datasets.
- **Sequence Geometry**: Lookback $L = 96$ steps (48 hours), Forecast Horizon $H = 48$ steps (24 hours) at 30-minute sampling.
- **Chronological Split**: Train (first 60%), Validation (next 20%), Test (final 20%) — no random splitting or temporal leakage.
- **Preprocessing**: Feature scaling fitted strictly on the Training set.
- **10-Seed Robustness**: Evaluated on seeds `[42, 123, 456, 789, 1024, 2024, 2025, 2026, 3407, 9999]`.

---

## 🏛️ Model Catalog (32 Architectures)

| ID | Model Script | Key Mechanism / Paradigm | Provenance / Canonical Reference |
|:---|:---|:---|:---|
| **00** | `00_tfm_custom_pytorch.py` | **Proposed Inverted Custom Transformer (v9)** (Multi-Scale Front-End + Inverted Tokens + EEO Disentanglement + Dynamic Orthogonal Reg + Non-Neg Gated Readout) | **Thesis Contribution** |
| **01** | `01_tfm_enc_pytorch.py` | Vanilla Transformer Encoder | Vaswani et al. (NeurIPS 2017) |
| **02** | `02_tfm_dec_pytorch.py` | Vanilla Transformer Decoder (Causal Autoregressive) | Vaswani et al. (NeurIPS 2017) |
| **03** | `03_tfm_encdec_pytorch.py` | Full Seq2Seq Transformer (Cross-Attention) | Vaswani et al. (NeurIPS 2017) |
| **04** | `04_tfm_ifm_pytorch.py` | Informer (ProbSparse Self-Attention) | Zhou et al. (AAAI 2021) |
| **05** | `05_tfm_afm_pytorch.py` | Autoformer (Series Decomp + AutoCorrelation) | Wu et al. (NeurIPS 2021) |
| **06** | `06_tfm_ptst_pytorch.py` | PatchTST (Patching + Channel Independence) | Nie et al. (ICLR 2023) |
| **07** | `07_tfm_itfm_pytorch.py` | iTransformer (Inverted Tokens + Variate-Attention) | Liu et al. (ICLR 2024) |
| **08** | `08_tfm_timesnet_pytorch.py` | TimesNet (2D-FFT Multi-Period Inception) | Wu et al. (ICLR 2023) |
| **09** | `09_lstm_baseline_pytorch.py` | Stacked LSTM Recurrent Network | Hochreiter & Schmidhuber (1997) |
| **10** | `10_gru_baseline_pytorch.py` | Gated Recurrent Unit (GRU) Network | Cho et al. (EMNLP 2014) |
| **11** | `11_dlinear_baseline_pytorch.py` | DLinear (Moving Average Decomposition + Linear) | Zeng et al. (AAAI 2023) |
| **12** | `12_nlinear_baseline_pytorch.py` | NLinear (Reversible Last-Value Normalization) | Zeng et al. (AAAI 2023) |
| **13** | `13_smamba_baseline_pytorch.py` | S-Mamba (Bidirectional Selective State Space) | Wang et al. (2024); Gu & Dao (2023) |
| **14** | `14_powermamba_baseline_pytorch.py` | PowerMamba (Decomposed Dual-Path SSM) | Menati et al. (2024) |
| **15** | `15_timemachine_baseline_pytorch.py` | TimeMachine (Cross-Time/Channel Mamba) | Ahamed & Cheng (2024) |
| **16** | `16_s4d_baseline_pytorch.py` | S4D (Diagonal Structured State Space Model) | Gu et al. (ICLR 2022) |
| **17** | `17_xgboost_baseline.py` | XGBoost (Histogram Gradient Boosted Trees) | Chen & Guestrin (KDD 2016) |
| **18** | `18_lightgbm_baseline.py` | LightGBM (Gradient Boosted Trees with Bagging) | Ke et al. (NeurIPS 2017) |
| **19** | `19_sarima_baseline.py` | SARIMA (Seasonal Autoregressive Integrated MA) | Box & Jenkins (1970) |
| **20** | `20_tfm_mft_pytorch.py` | Multi-Factor Transformer (Factor Embedding) | Multi-Factor Benchmark |
| **21** | `21_cnn_lstm_tfm_pytorch.py` | CNN-LSTM-Transformer Hybrid | Hybrid Deep Learning |
| **22** | `22_tfm_fedformer_pytorch.py` | FEDformer (Frequency Enhanced Decomp Transformer) | Zhou et al. (ICML 2022) |
| **23** | `23_tcn_baseline_pytorch.py` | Temporal Convolutional Network (Dilated Causal) | Bai et al. (2018) |
| **24** | `24_nhits_baseline_pytorch.py` | N-HiTS (Neural Hierarchical Interpolation) | Challu et al. (AAAI 2023) |
| **25** | `25_tide_baseline_pytorch.py` | TiDE (Time-series Dense Encoder) | Das et al., Google (TMLR 2023) |
| **26** | `26_nbeats_baseline_pytorch.py` | N-BEATS (Neural Basis Expansion Analysis) | Oreshkin et al. (ICLR 2020) |
| **27** | `27_moderntcn_baseline_pytorch.py` | ModernTCN (Large-Kernel Depthwise Conv) | Dong et al. (ICLR 2024) |
| **28** | `28_crossformer_baseline_pytorch.py` | Crossformer (Two-Stage Cross-Time/Dim Attention) | Zhang & Yan (ICLR 2023) |
| **29** | `29_segrnn_baseline_pytorch.py` | SegRNN (Segment-wise Recurrent Neural Network) | Lin et al. (ICLR 2024) |
| **30** | `30_nstransformer_baseline_pytorch.py` | Non-stationary Transformer (Series De-stationarization) | Liu et al. (NeurIPS 2022) |
| **31** | `31_scinet_baseline_pytorch.py` | SCINet (Sample-Convolution and Interaction Network) | Liu et al. (NeurIPS 2022) |

---

## 🏆 Cross-Dataset Benchmark Summary (All 4 Datasets, 32 Models, 10 Seeds)

Evaluated across four benchmark datasets under strict 10-seed deterministic evaluation:
- **Caltech (With Weather):** 28 features (EV load, lags, rolling stats, calendar, weather physics)
- **Caltech (No Weather):** 22 features (weather features removed for ablation)
- **JPN (With Weather):** 28 features (JPL high-volume charging network with weather)
- **JPN (No Weather):** 22 features (JPL network without weather)

### Top-10 Overall Ranking Matrix (Sorted by Average Rank):

| Overall Rank | Model Architecture | Family | Caltech (w/ Weather) MAE ↓ | Caltech (No Weather) MAE ↓ | JPN (w/ Weather) MAE ↓ | JPN (No Weather) MAE ↓ | Avg Rank |
|:---:|---|---|:---:|:---:|:---:|:---:|:---:|
| **1** | `00_tfm_custom_pytorch` | **Custom Proposed (v9)** | **4.7593 ± 0.0890 (#1)** 🏆 | 5.1806 ± 0.0671 (#6) | **9.0597 ± 0.1127 (#1)** 🏆 | **9.3842 ± 0.3378 (#1)** 🏆 | **2.25** 🏆 |
| 2 | `07_tfm_itfm_pytorch` | Transformer (iTransformer) | 5.0937 ± 0.1477 (#4) | 5.0719 ± 0.1074 (#4) | 10.1964 ± 0.3596 (#3) | 10.0728 ± 0.3305 (#4) | 3.75 |
| 3 | `28_crossformer_baseline_pytorch` | Transformer (Crossformer) | 5.0004 ± 0.1176 (#2) | 4.9957 ± 0.1424 (#2) | 10.6725 ± 0.5144 (#7) | 10.1673 ± 0.3529 (#6) | 4.25 |
| 4 | `03_tfm_encdec_pytorch` | Transformer (Seq2Seq) | 5.0528 ± 0.1323 (#3) | 5.0171 ± 0.1212 (#3) | 10.9314 ± 0.3553 (#8) | 10.5545 ± 0.4758 (#8) | 5.50 |
| 5 | `18_lightgbm_baseline` | Tree-based GBDT | 5.3865 ± 0.0059 (#9) | 5.4525 ± 0.0078 (#10) | 10.1139 ± 0.0083 (#2) | 10.0016 ± 0.0081 (#3) | 6.00 |
| 6 | `04_tfm_ifm_pytorch` | Transformer (Informer) | 5.1754 ± 0.1009 (#7) | 5.3603 ± 0.2941 (#8) | 11.0508 ± 0.2721 (#9) | 11.0470 ± 0.4603 (#10) | 8.50 |
| 7 | `02_tfm_dec_pytorch` | Transformer (Decoder) | 5.5937 ± 0.1361 (#14) | 5.6133 ± 0.1148 (#15) | 10.2429 ± 0.2400 (#5) | 9.9867 ± 0.2415 (#2) | 9.00 |
| 8 | `23_tcn_baseline_pytorch` | CNN / 2D Temporal (TCN) | 5.1188 ± 0.1077 (#5) | 5.1500 ± 0.1209 (#5) | 11.1925 ± 0.6865 (#11) | 11.5944 ± 0.9022 (#16) | 9.25 |
| 9 | `17_xgboost_baseline` | Tree-based GBDT | 5.4623 ± 0.0099 (#10) | 5.5978 ± 0.0102 (#14) | 10.5648 ± 0.0070 (#6) | 10.3269 ± 0.0063 (#7) | 9.25 |
| 10 | `01_tfm_enc_pytorch` | Transformer (Encoder) | 5.6313 ± 0.0893 (#15) | 5.6391 ± 0.1475 (#16) | 10.2067 ± 0.3232 (#4) | 10.1465 ± 0.2708 (#5) | 10.00 |

> Full evaluation report across all 32 architectures: see [`docs/benchmark_multi_dataset_summary.md`](docs/benchmark_multi_dataset_summary.md).  
> Mathematical formulation, prior-art literature review, and academic novelty analysis: see [`docs/model_00_novelty_and_prior_art.md`](docs/model_00_novelty_and_prior_art.md).

---

## 🤖 AI Agent Guidelines

If you are an AI assistant collaborating on this codebase, refer to [**`AGENTS.md`**](AGENTS.md) for strict operational rules, hardware-specific constraints (e.g., Erawan H100 execution, Triton JIT avoidance, and BFloat16 prohibitions), and reproducibility requirements.
