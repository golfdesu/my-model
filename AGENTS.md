# AGENTS.md — Multi-Seed Benchmark Suite Operational Manual & Ground Rules

Welcome to the **EV Charging Load Forecasting & Benchmark Suite** workspace (`golfdesu/my-model`).
This repository is the dedicated Multi-Seed Production Benchmark and Publication Engine of our research program, paired with the hyperparameter tuning repository and guided by the master academic thesis vault.

---

## ⚡ Session Quick Start (อ่านก่อน — ทำให้ครบในครั้งเดียว)

### สถานะปัจจุบัน (อัปเดตทุกครั้งที่เริ่ม session)
| มิติ | สถานะ |
|---|---|
| **Benchmark results** | acn_caltech ✅ \| acn_jpn ✅ \| no_weather variants ✅ (32/32 models, Model 00 v8 #1) |
| **Paper alignment audit** | 32/32 DONE — **26 ALIGNED, 5 DEVIATED (`02, 14, 15, 16, 28` ใน `docs/paper_alignment_report_01_31.md`)** + `00` ALIGNED |
| **audit_state.json** | `configs/paper_alignment_state.json` ครอบคลุม 9 active root scripts (`9/9 ALIGNED`) |

### งานถัดไปตามลำดับ (ดูแผนฉบับเต็มใน `roadmap.md`)
1. รัน Statistical Significance Tests (Wilcoxon + Diebold-Mariano) เทียบ Model 00 v8 กับ Top Baselines และตัดสินใจแก้/relabel 5 โมเดล DEVIATED (`02, 14, 15, 16, 28`, เน้น `28_crossformer`)
2. รวมผล Model 00 v8 แล้วรัน `python tools/aggregate_benchmark.py --dataset all` + `python generate_figures.py all` (ใน `../bencmark/`)
3. ร่าง Q1 Manuscript + แปลง LaTeX + จำลอง Reviewer #2 (`socratic-defense` ฝั่ง `Obsidian\Thesis`)
4. ดู `roadmap.md` สำหรับแผน 5 Phases และ `.wikiskill/wiki/benchmark_status.md` สำหรับ status matrix

### Hard Constraints (ห้ามลืม — ใช้ทุกครั้งที่รัน HPC)
| Rule | รายละเอียด |
|---|---|
| ❌ `torch.compile` | Crash บน Erawan (ไม่มี Python.h headers) |
| ❌ `LightGBM device='cuda'` | ใช้ `device='cpu'`, `n_jobs=-1`, `max_bin=128` |
| ✅ XGBoost | `tree_method='hist'`, `device='cuda'` — ใช้ได้ |
| ✅ SLURM partition | `--partition=gpu-h100` เท่านั้นสำหรับ compute4 |
| ✅ TF32 flags | ต้องเปิด `allow_tf32=True` + `cudnn.benchmark=True` |
| ❌ Auto-Archiving / Subfolders | ห้ามสร้าง subfolder (`best_params/`, `outputs/`) ตอนรัน HPO/Train เด็ดขาด ต้องเซฟลง root (`.`) เท่านั้น ค่อยจัดเก็บตอน git pull กลับมาประเมินผล local |

### CLI ที่ใช้บ่อย
```bash
# Aggregate all results → LaTeX + CSV + plots
python tools/aggregate_benchmark.py

# Paper audit engine (models 25-31)
python .agents/skills/paper-alignment-auditor/scripts/paper_audit_engine.py

# Search paper on arXiv
python .agents/skills/literature-search-arxiv/scripts/search_arxiv.py --query "TITLE"

# Search author metrics on OpenAlex
python .agents/skills/literature-search-openalex/scripts/openalex_cli.py resolve works "PAPER TITLE"
```

---

## 1. The 4-Tier / 4-Pillar Research Ecosystem

This workspace operates as part of a tightly coupled **4-Pillar Scientific Ecosystem**:

```
+-------------------------------------------------------------------------------+
|                      PILLAR 1: OBSIDIAN THESIS VAULT                          |
|             Location: C:\Users\chaya\Documents\Obsidian\Thesis                |
|  - Literature Digest (paper_digest.md)       - BibTeX Citations (.bib)        |
|  - Research Gaps (research_gaps.md)          - EDA & Features (dataset_*.md)  |
|  - Proposed Architectures & Orthogonal Reg.  - Theoretical Foundations        |
+---------------------------------------+---------------------------------------+
                                        | (Theory, Invariants & Architecture)
                                        v
+---------------------------------------+---------------------------------------+
|                  PILLAR 2: HYPERPARAMETER OPTIMIZATION                        |
|        Location: C:\Users\chaya\Documents\Program\Practice\hyperparameter_tuning |
|                           Repo: golfdesu/HPO                                  |
|  - 32 HPO Scripts (00_hpo_*.py to 31_hpo_*.py)                                |
|  - Optuna TPE Search (50 trials, 30 epochs, patience 10)                      |
|  - Parsimony Selection Rule (Hastie et al., 2009; epsilon = 0.01)             |
|  - Master Production Configs: configs/selected_production_params.json         |
+---------------------------------------+---------------------------------------+
                                        | (Selected Parsimonious Hyperparameters)
                                        v
+---------------------------------------+---------------------------------------+
|                 PILLAR 3: MULTI-SEED BENCHMARK SUITE                          |
|               Location: C:\Users\chaya\Documents\Program\Practice\model        |
|                         Repo: golfdesu/my-model                               |
|  - 32 Benchmark Models (00_*.py to 31_*.py)                                   |
|  - 10-Seed Robustness Evaluation ([42, 123, ..., 9999])                       |
|  - 9 Evaluation Metrics + VRAM + Runtime + Multi-step Loss Tracking           |
|  - Output Directory: outputs/<dataset>/<model_name>/                          |
|  - Aggregation Engine: tools/aggregate_benchmark.py                           |
+---------------------------------------+---------------------------------------+
                                        | (Raw Results JSON & Predictions NPZ)
                                        v
+---------------------------------------+---------------------------------------+
|                 PILLAR 4: PUBLICATION VISUALIZATION ENGINE                    |
|             Location: C:\Users\chaya\Documents\Program\Practice\bencmark      |
|  - 4K UHD Figures Generator (generate_figures.py & figures.ipynb)             |
|  - 01_rankings: 11-metric 3-tier horizontal bar charts                        |
|  - 02_summary_analyses: Pareto frontier, 24h degradation, multi-horizon comp  |
|  - 03_model00_deep_dive: 4-horizon showcase & 10-seed loss ribbon             |
|  - 04_individual_forecasts: 32 individual 4-horizon profiles                  |
|  - 05_individual_learning_curves: 29 individual 10-seed training traces       |
|  - Shared Junctions: output/, plots/, docs/, .wikiskill/                     |
+-------------------------------------------------------------------------------+
```

### 1.1 External Academic Knowledge Base (Obsidian Thesis Vault & MLE Reference)
**Path (Thesis Vault)**: `C:\Users\chaya\Documents\Obsidian\Thesis`  
**Path (MLE Foundations)**: `C:\Users\chaya\Documents\Obsidian\Study_Plan\00_MLE_Foundations_Reference.md`  

Whenever agents need theoretical context, literature review details, mathematical proofs, or citation keys, consult the following canonical files:
- `paper_digest.md`: Deep literature digests for all 122 ingested papers (time-series architectures, empirical claims, and benchmarks).
- `research_gaps.md` & `progress_summary_and_research_gaps.md`: Identified research gaps across 122 papers (559 extracted gap items) and open scientific questions in EV aggregate charging load forecasting.
- `proposed_architectures.md` & `transformer_research_ideas.md`: Mathematical formulation of Model 00 (Proposed Custom Transformer with Attention Orthogonal Regularization: $\mathcal{L}_{\text{total}} = \mathcal{L}_{\text{forecast}} + \lambda_{\text{ortho}} \mathcal{L}_{\text{ortho}}$).
- `dataset_extraction_report.md`: Exploratory data analysis, feature descriptions, station dynamics, and lookback/horizon characteristics on the Caltech ACN dataset.
- `thesis_references.bib`: Master BibTeX citations with 122 verified entries and standardized citation keys.
- **`00_MLE_Foundations_Reference.md`**: Master 189-topic mathematical & theoretical foundations reference (Linear Algebra, Calculus & Backpropagation, Stochastic Modeling, Optimization & Loss Landscapes, Attention Linear Algebra, Signal Processing & Time Series Decomposition). Essential for guiding architectural upgrades and mathematical rigor for Model 00.

### 1.2 Cross-Workspace Pipeline & Transitions
- **Tuning (`../hyperparameter_tuning/`)**: Conducts 50-trial Optuna HPO and parsimony selection (`configs/selected_production_params.json`).
- **Benchmarking (Here)**: Implements production architectures with selected parameters, running 10-seed deterministic evaluation (`SEEDS = [42, 123, 456, 789, 1024, 2024, 2025, 2026, 3407, 9999]`). Raw results output to `outputs/<dataset>/<model_name>/` and root `<model_id>_results.json`.
- **Aggregation & Summary (Here)**: Run `python tools/aggregate_benchmark.py` to compile all results into LaTeX tables (`docs/benchmark_summary.tex`), Markdown tables (`docs/benchmark_summary.md`), CSV files (`outputs/benchmark_summary.csv`), and initial summary plots in `plots/`.
- **Publication Graphics & 4K Visualization (`../bencmark/`)**: Run `python generate_figures.py all` in `../bencmark/` to produce all 316+ publication-grade 4K figures across rankings, Pareto frontier, 24h degradation curves, multi-horizon profiles, and per-seed convergence ribbons. All outputs and docs remain synchronized in real time via directory junctions.
- **Progress Presentation (`C:\Users\chaya\Documents\Progress`)**: The companion presentation workspace for reporting project progress. The latest progress slide deck and related presentations should use this repository's verified `README.md`, `docs/`, `outputs/`, and `plots/` as their evidence sources. The presentation workspace does not replace benchmark documentation or experiment outputs.

#### Presentation handoff rules

1. Treat benchmark code, configuration, audit state, generated summaries, and plots in this repository as the source of truth.
2. Before preparing or revising a progress slide, check the relevant current files under `docs/`, `outputs/`, and `plots/`; do not rely on stale slide text or copied numbers.
3. Keep the presentation narrative aligned with the research pipeline: problem and motivation, protocol, proposed Model 00, baseline comparison, verified results, interpretation, limitations, and next steps.
4. If a claim or metric cannot be traced to a current repository artifact, label it as pending or ask the user for the source; never infer or fabricate it.
5. When benchmark results or audit status change, consider the latest progress slide deck in `C:\Users\chaya\Documents\Progress` a downstream deliverable that may need review, not an input to the benchmark pipeline.

---

## 2. Model Catalog (All 32 Models: 00 to 31)

| ID | Benchmark File Name (`model/`) | HPO File Name (`hyperparameter_tuning/`) | Architecture Key Mechanism | Reference Paper / Provenance |
|:---|:---|:---|:---|:---|
| **00** | `00_tfm_custom_pytorch.py` | `00_hpo_tfm_custom_pytorch.py` | **Custom Transformer** w/ Attention Orthogonal Regularization | Proposed Architecture (Thesis) |
| **01** | `01_tfm_enc_pytorch.py` | `01_hpo_tfm_pytorch.py` | **Vanilla Transformer Encoder** (MHA + Positional Encoding) | Vaswani et al. (NeurIPS 2017) |
| **02** | `02_tfm_dec_pytorch.py` | `02_hpo_dec_pytorch.py` | **Vanilla Transformer Decoder** (Causal Autoregressive Masking) | Vaswani et al. (NeurIPS 2017) |
| **03** | `03_tfm_encdec_pytorch.py` | `03_hpo_encdec_pytorch.py` | **Full Seq2Seq Transformer** (Cross-Attention Encoder-Decoder) | Vaswani et al. (NeurIPS 2017) |
| **04** | `04_tfm_ifm_pytorch.py` | `04_hpo_ifm_pytorch.py` | **Informer** (ProbSparse Self-Attention + Distillation) | Zhou et al. (AAAI 2021) |
| **05** | `05_tfm_afm_pytorch.py` | `05_hpo_afm_pytorch.py` | **Autoformer** (Series Decomposition + AutoCorrelation) | Wu et al. (NeurIPS 2021) |
| **06** | `06_tfm_ptst_pytorch.py` | `06_hpo_ptst_pytorch.py` | **PatchTST** (Patching + Channel Independence + RevIN) | Nie et al. (ICLR 2023) |
| **07** | `07_tfm_itfm_pytorch.py` | `07_hpo_itfm_pytorch.py` | **iTransformer** (Inverted Tokens + Variate-Attention) | Liu et al. (ICLR 2024) |
| **08** | `08_tfm_timesnet_pytorch.py` | `08_hpo_timesnet_pytorch.py` | **TimesNet** (2D-FFT Top-k Periods + 2D Inception Block) | Wu et al. (ICLR 2023) |
| **09** | `09_lstm_baseline_pytorch.py` | `09_hpo_lstm_pytorch.py` | **LSTM Baseline** (Multi-layer LSTM + Input Jitter) | Hochreiter & Schmidhuber (1997) |
| **10** | `10_gru_baseline_pytorch.py` | `10_hpo_gru_pytorch.py` | **GRU Baseline** (Gated Recurrent Unit + Multi-Feature Proj) | Cho et al. (EMNLP 2014) |
| **11** | `11_dlinear_baseline_pytorch.py` | `11_hpo_dlinear_pytorch.py` | **DLinear** (Moving Average Decomp + 1-Layer Linear) | Zeng et al. (AAAI 2023) |
| **12** | `12_nlinear_baseline_pytorch.py` | `12_nlinear_baseline_pytorch.py` | **NLinear** (Last-value Normalization: $\hat{Y} = W(X - X_{-1}) + X_{-1}$) | Zeng et al. (AAAI 2023) |
| **13** | `13_smamba_baseline_pytorch.py` | `13_hpo_smamba_pytorch.py` | **S-Mamba** (Bidirectional Selective State Space Model) | Wang et al. (2024); Gu & Dao (2023) |
| **14** | `14_powermamba_baseline_pytorch.py` | `14_powermamba_baseline_pytorch.py` | **PowerMamba** (Series Decomp + Dual-Path Selective SSM) | Menati et al. (2024) |
| **15** | `15_timemachine_baseline_pytorch.py` | `15_hpo_timemachine_pytorch.py` | **TimeMachine** (Quadruple Cross-Time/Channel Mamba) | Ahamed & Cheng (2024) |
| **16** | `16_s4d_baseline_pytorch.py` | `16_hpo_s4d_pytorch.py` | **S4D Baseline** (Diagonal State Space Kernel + Cauchy Conv) | Gu et al. (ICLR 2022) |
| **17** | `17_xgboost_baseline.py` | `17_hpo_xgboost.py` | **XGBoost** (Direct Multi-step Histogram GBDT) | Chen & Guestrin (KDD 2016) |
| **18** | `18_lightgbm_baseline.py` | `18_hpo_lightgbm.py` | **LightGBM** (Direct Multi-step GBDT with Subsample Bagging) | Ke et al. (NeurIPS 2017) |
| **19** | `19_sarima_baseline.py` | `19_hpo_sarima.py` | **SARIMA** (Statistical Seasonal ARIMA $(p,d,q)(P,D,Q)_{48}$) | Box & Jenkins (1970) |
| **20** | `20_tfm_mft_pytorch.py` | `20_hpo_mft_pytorch.py` | **Multi-Factor Transformer** (Factor Embedding + MHA) | Multi-Factor Benchmark |
| **21** | `21_cnn_lstm_tfm_pytorch.py` | `21_hpo_cnn_lstm_tfm_pytorch.py` | **CNN-LSTM-Transformer** (Conv1D + BiLSTM + Attention) | Hybrid DL Benchmark |
| **22** | `22_tfm_fedformer_pytorch.py` | `22_hpo_fedformer_pytorch.py` | **FEDformer** (Frequency Enhanced Decomp + Fourier Cross-Attn) | Zhou et al. (ICML 2022) |
| **23** | `23_tcn_baseline_pytorch.py` | `23_hpo_tcn_pytorch.py` | **TCN Baseline** (Dilated Causal Convolutions + ResBlocks) | Bai et al. (2018) |
| **24** | `24_nhits_baseline_pytorch.py` | `24_hpo_nhits_pytorch.py` | **N-HiTS** (Multi-rate Hierarchical Interpolation + Residuals) | Challu et al. (AAAI 2023) |
| **25** | `25_tide_baseline_pytorch.py` | `25_hpo_tide_pytorch.py` | **TiDE** (MLP ResBlock Enc-Dec + Covariates + Linear Skip) | Das et al., Google (TMLR 2023) |
| **26** | `26_nbeats_baseline_pytorch.py` | `26_hpo_nbeats_pytorch.py` | **N-BEATS** (Doubly Residual Stacks: Trend, Seasonality, Generic) | Oreshkin et al. (ICLR 2020) |
| **27** | `27_moderntcn_baseline_pytorch.py` | `27_hpo_moderntcn_pytorch.py` | **ModernTCN** (Large-Kernel Depthwise Conv + ConvFFN) | Dong et al. (ICLR 2024) |
| **28** | `28_crossformer_baseline_pytorch.py` | `28_hpo_crossformer_pytorch.py` | **Crossformer** (DSW Embedding + Two-Stage Cross-Time/Dim Attn) | Zhang & Yan (ICLR 2023) |
| **29** | `29_segrnn_baseline_pytorch.py` | `29_hpo_segrnn_pytorch.py` | **SegRNN** (Segment-wise Recurrent GRU + Direct Step Decode) | Lin et al. (ICLR 2024) |
| **30** | `30_nstransformer_baseline_pytorch.py` | `30_hpo_nstransformer_pytorch.py` | **Non-stationary Transformer** (Series Stationarization + $\tau,\Delta$ Attn) | Liu et al. (NeurIPS 2022) |
| **31** | `31_scinet_baseline_pytorch.py` | `31_hpo_scinet_pytorch.py` | **SCINet** (Recursive Downsample-Convolve-Interact SCI-Blocks Tree) | Liu et al. (NeurIPS 2022) |

---

## 3. Scientific Ground Truth & Paper Invariants (NON-NEGOTIABLE)

Every agent must strictly maintain complete compliance with these scientific invariants. Violating any of these constitutes scientific leakage and will invalidate benchmark results:

1. **Chronological Splitting Protocol**:
   - **Train**: First 60% of chronological data.
   - **Validation**: Next 20% of chronological data.
   - **Test**: Final 20% of chronological data.
   - **Rule**: NEVER shuffle sequences or apply random K-Fold cross-validation across time.
2. **Target & Preprocessing Invariants**:
   - **Target**: `kWhDelivered` (EV aggregate station load).
   - **Excluded Noise Features**: `prcp`, `tempDiff_48`, and `cldc` must remain dropped.
   - **MinMaxScaler**: Fit **ONLY on the Training split**. Transform validation/test splits using train statistics.
3. **Geometry**:
   - **Lookback ($L$)**: 96 steps (48 hours at 30-min intervals).
   - **Forecast Horizon ($H$)**: 48 steps (24 hours at 30-min intervals).
4. **Reproducibility & Multi-Seed Protocol**:
   - Multi-Seed Benchmark: `SEEDS = [42, 123, 456, 789, 1024, 2024, 2025, 2026, 3407, 9999]`.
   - Every seed must run with full determinism (`torch.manual_seed`, `np.random.seed`, `random.seed`, `torch.cuda.manual_seed_all`).

### 3.1 The Golden Rule of Benchmark Fidelity & Canonical Purity (CRITICAL INVARIANT)
- **Model 00 (Proposed Custom Transformer)**: The **ONLY** model under active proposal and architectural invention (Thesis Contribution). It incorporates Attention Orthogonal Regularization ($\lambda_{\text{ortho}}$) and thesis-specific inductive biases.
- **Models 01 through 31 (All Baselines)**: Must strictly match their canonical published research papers **100%** (Vaswani 2017, Informer, Autoformer, PatchTST, iTransformer, TimesNet, LSTM, GRU, DLinear, NLinear, S-Mamba, PowerMamba, TimeMachine, S4D, ModernTCN, etc.).
- **NO FOREIGN ARTIFACTS IN BASELINES**: Baselines MUST NOT contain ad-hoc foreign layers (e.g., `GaussianNoise` / input jittering), unofficial structural shortcuts, or artificial feature dropping. All baselines must be adapted faithfully and fairly to the EV load sequence geometry ($L=96, H=48, 28$ features) following their canonical literature specifications without unvetted modifications.

### 3.2 Strict Root-Level Artifact Invariant (NON-NEGOTIABLE)
- **Execution Phase (HPC & Local Training / HPO)**:
  - STRICTLY FORBIDDEN to create subdirectories (e.g. `best_params/`, `outputs/`, `artifacts/`) or write auto-archiving code inside training or HPO scripts.
  - All run outputs (`*_best_params.json`, `*_results.json`, `*.pt`, `*.npz`) MUST be saved directly to the repository root directory (`.`).
  - This guarantees clean, immediate inspection via `ls` on HPC clusters and straightforward Git tracking.
- **Evaluation & Archiving Phase (Post-Run Only)**:
  - Archiving and organizing artifacts into structured directories (`outputs/<dataset>/<model_name>/` or `best_params/<dataset>/`) is performed EXCLUSIVELY during local post-processing after pulling results via Git. No training or HPO script may perform this automatically during execution.

---

## 4. Hardware & Execution Constraints (Erawan HPC vs Local)

The project targets both local development (Windows / CPU / CUDA) and the **Erawan HPC cluster (`compute4` node with NVIDIA H100 80GB HBM3)**:

### ⚠️ Critical HPC Traps & Constraints
- **Trap 1: NEVER use `torch.compile` on Erawan**:
  - The Rocky Linux base image on `compute4` lacks `python3-devel` headers. Calling `torch.compile` crashes with `fatal error: Python.h: No such file or directory`. Always use PyTorch CUDA eager mode.
- **Trap 2: LightGBM must run in CPU mode**:
  - Prebuilt Linux wheels from PyPI lack the CUDA Tree Learner. Enforce `device='cpu'`, `n_jobs=-1`, and `max_bin=128`.
- **Trap 3: XGBoost runs with native CUDA GPU**:
  - XGBoost on Linux has full CUDA support. Enforce `tree_method='hist'`, `'device': 'cuda'`.
- **Trap 4: SLURM Partition Mapping (`gpu-h100`)**:
  - The H100 node (`compute4`) belongs strictly to partition **`gpu-h100`** (up to 5 days timelimit). Do NOT request `--partition=gpu` or `mixed` with `compute4`, as SLURM will reject the job with `Requested node configuration is not available`.
- **H100 Speed Optimization Checklist**:
  ```python
  if device.type == 'cuda':
      torch.backends.cuda.matmul.allow_tf32 = True
      torch.backends.cudnn.allow_tf32 = True
      torch.backends.cudnn.benchmark = True
  ```
- **No Artificial Memory Caps**: Do not set `torch.cuda.set_per_process_memory_fraction(0.5)` on HPC nodes; utilize the full 80GB HBM3.

---

## 5. Automated Publication Aggregator (`tools/aggregate_benchmark.py`)

Run this tool to automatically synthesize all completed multi-seed benchmark results:

```bash
python tools/aggregate_benchmark.py
```

### Generated Artifacts:
- **`outputs/benchmark_summary.csv`**: Machine-readable metrics across all models (Mean +/- Std for 9 metrics, Params, Peak VRAM, Runtime).
- **`docs/benchmark_summary.md`**: Markdown summary table with best and runner-up bold/underline formatting.
- **`docs/benchmark_summary.tex`**: Publication-ready Booktabs LaTeX table for inclusion in thesis manuscripts.
- **`plots/benchmark_mae_ranking.png`**: Ranking bar chart of all models with error bars.
- **`plots/benchmark_horizon_mae.png`**: Multi-step horizon error propagation curves ($H=1 \dots 48$).
- **`plots/benchmark_pareto_efficiency.png`**: Multi-objective Pareto frontier (MAE vs Parameters & Runtime).

---

## 6. Institutional Knowledge & Specialized Skills

### 6.1 Institutional Memory (`.wikiskill/wiki/`)
This project implements **Google Research: WikiSkill** (*arXiv:2608.27454*) under `.wikiskill/wiki/`:
- [`INDEX.md`](.wikiskill/wiki/INDEX.md): Knowledge catalog
- [`workspace_and_thesis_linkage.md`](.wikiskill/wiki/workspace_and_thesis_linkage.md): 3-Pillar research ecosystem architecture
- [`paper_invariants.md`](.wikiskill/wiki/paper_invariants.md): Scientific ground truth & schema parity
- [`erawan_hpc_playbook.md`](.wikiskill/wiki/erawan_hpc_playbook.md): HPC & H100 execution rules & Triton JIT avoidance
- [`model_pitfalls.md`](.wikiskill/wiki/model_pitfalls.md): Architecture traps, Mamba restrictions, and variable shadowing rules
- [`optimization_guide.md`](.wikiskill/wiki/optimization_guide.md): High-throughput compute guide
- [`production_hyperparameters.md`](.wikiskill/wiki/production_hyperparameters.md): Validated HPO configurations & parsimony registry

### 6.2 Project Specialized Skills (`.agents/skills/`)
- **`code-params-auditor`**: Audits forecasting code files and validates hyperparameter JSON files (`configs/audit_state.json`).
- **`hpo-parsimony-selector`**: Audits, selects, and structures production-ready hyperparameters using the $\epsilon$-tolerance rule (`configs/selected_production_params.json`).
- **`paper-alignment-auditor`**: Audits model implementations against canonical research papers (`configs/paper_alignment_state.json`).

### 6.3 Automated Preflight & Gating Scripts (`.wikiskill/skills/`)
- **`preflight_check.py`**: Scans model scripts before launch to catch prohibited patterns.
- **`validate_gating.py`**: Enforces rollback if any proposed modification degrades performance or breaks compliance.

### 6.4 SKILL.state Mandatory Protocol for Paper & Code Audits
Whenever an agent is tasked with **auditing, checking, or re-checking models against papers or code** (e.g. "ตรวจโค้ดกับเปเปอร์", "re-check paper alignment", "audit model X"):
1. **ANTI-WASTE DIRECTIVE**: Do NOT perform ad-hoc exhaustive reading of raw `.py` files or dumping hundreds of lines of code/PDFs into context.
2. **MANDATORY SKILL STATE ACTIVATION**:
   - First, inspect `configs/paper_alignment_state.json` (and `configs/audit_state.json`) to read existing compliance status and known deviations with zero token waste.
   - Run the programmatic audit engine:
     `python ../hyperparameter_tuning/.agents/skills/paper-alignment-auditor/scripts/paper_audit_engine.py`
3. **PERSISTENT STATE RECORDING**:
   - Whenever an issue is discovered or remediated, immediately update `configs/paper_alignment_state.json` (`status`: `"ALIGNED"` | `"DEVIATED"`, with exact mechanism details).
   - This ensures institutional memory is preserved so subsequent agents know model integrity instantly without re-auditing.

---

## 7. Agent Operational Directives & Safety Rules

1. **Explicit Permission Required**: Under `RULE[user_global]`, do NOT proactively modify or refactor code files without explaining the proposed changes and receiving explicit user authorization.
2. **Preserve Comments & Docstrings**: Keep all existing docstrings, mathematical formulas, and provenance notes intact.
3. **Audit Against Wiki Before Launch**: Cross-reference against `erawan_hpc_playbook.md`, `model_pitfalls.md`, and `paper_invariants.md` before submitting SLURM jobs or executing long runs.
