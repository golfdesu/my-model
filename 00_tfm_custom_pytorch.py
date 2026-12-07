#!/usr/bin/env python
# coding: utf-8

# # 00_tfm_custom_pytorch.py
# Model 00 (Proposed): Inverted Variate-Centric Custom Transformer in PyTorch (L=96, H=48)
# Version: v11 (Zero-Preserving RMS Stationarization + Adaptive Scale Highway + Stretched-Sigmoid STE + EEO)
# Key Architectural Mechanisms:
# - Residual Multi-Scale Depthwise Temporal Front-End (k=3, 11, 25) on Endogenous Variates
# - Structural Dual-Stream EEO Encoder: Endogenous Self-Attention + Gated Exogenous Cross-Attention + Endogenous-Only Readout
# - Zero-Inflated Regime-Gated Non-Negative Readout Head (p_active * load_mag, 0% negative kW without Softplus idle bias)
# - Calibrated Dual-Level EEO Subspace Orthogonality + Peak-Aware Composite Forecast Loss
# - Dynamic Cosine-Annealed Orthogonal Regularization:
#     * Early Representation Learning: Full isometric penalty on Q, K, V, Out + inter-head + EEO decoupling
#     * Late Convergence Fine-Tuning: Cosine decay relaxing algebraic constraints for optimal task loss minimum
# - Pre-LN RMSNorm + Hardware-Accelerated FastSDPA (Native PyTorch Scaled Dot-Product Attention)
# - Master Production Benchmark Script (Multi-Dataset Caltech/JPL with Weather, 10-Seed Deterministic Protocol)

import sys
import os
import math
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass
import gc
import json
import time
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Safe tqdm import fallback
try:
    from tqdm.auto import tqdm
except Exception:
    try:
        from tqdm import tqdm
    except Exception:
        def tqdm(iterable, *args, **kwargs):
            return iterable

warnings.filterwarnings('ignore')

# CPU Multithreading Speed Optimization
num_cpus = os.cpu_count() or 4
torch.set_num_threads(6)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print("PyTorch Version:", torch.__version__)
print("Using Device:", device)
if device.type == 'cuda':
    print("GPU Model:", torch.cuda.get_device_name(0))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
else:
    print(f"CPU Multithreading Optimized with {num_cpus} threads")

# ==============================================================================
# 1. Dataset Loading & Preprocessing (Caltech/JPN with Weather)
# ==============================================================================
dataset_target = os.environ.get('DATASET_TARGET', 'acn_caltech_ready_v3')
_ROUTER_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROUTER_ROOT not in sys.path:
    sys.path.insert(0, _ROUTER_ROOT)
from pipeline.dataset_router import resolve_dataset_config
csv_candidates, dataset_name_tag, dataset_suffix = resolve_dataset_config(dataset_target)

data_path = None
for cand in csv_candidates:
    if os.path.exists(cand):
        data_path = cand
        break

if data_path is None:
    raise FileNotFoundError(f"Could not locate dataset for target {dataset_target}")

df = pd.read_csv(data_path)
df['connectionTime'] = pd.to_datetime(df['connectionTime'])
df = df.set_index('connectionTime')
df = df.sort_index()  # safety: enforce chronological order before time-based split

# Drop unneeded noise columns (Paper Invariants: prcp, tempDiff_48, cldc)
# Keeping weather features intact (temp, rhum, wspd, pres, apparent_temp, tempMean_48)
drop_noise_cols = ['prcp', 'tempDiff_48', 'cldc']
df = df.drop(columns=drop_noise_cols, errors='ignore')

cols = []
for col in df.columns:
    df[col] = df[col].astype('float32')
    if col != 'kWhDelivered':
        cols.append(col)

X = df[cols]
y = df['kWhDelivered']

print(f"Dataset Loaded successfully from {data_path}! Total Rows: {len(df)}, Features Count: {len(cols)}")

# Train/Val/Test Split (60% / 20% / 20%)
train_len = int(len(df) * 0.6)
val_len   = int(len(df) * 0.2)

X_train = X[:train_len]
X_val   = X[train_len : train_len + val_len]
X_test  = X[train_len + val_len :]

y_train = y[:train_len]
y_val   = y[train_len : train_len + val_len]
y_test  = y[train_len + val_len :]

# Feature Scaling (MinMaxScaler on Train only)
scaler_X = MinMaxScaler()
X_train_scaled = scaler_X.fit_transform(X_train)
X_val_scaled   = scaler_X.transform(X_val)
X_test_scaled  = scaler_X.transform(X_test)

# Target Scaling (MinMaxScaler for y on Train only)
scaler_y = MinMaxScaler()
y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).flatten()
y_val_scaled   = scaler_y.transform(y_val.values.reshape(-1, 1)).flatten()
y_test_scaled  = scaler_y.transform(y_test.values.reshape(-1, 1)).flatten()

# Inverted Transformer Tokenization: Target variate appended as an input variate token
TARGET_CH_IDX = X_train_scaled.shape[1]
X_train_scaled = np.concatenate([X_train_scaled, y_train_scaled.reshape(-1, 1)], axis=1)
X_val_scaled   = np.concatenate([X_val_scaled,   y_val_scaled.reshape(-1, 1)], axis=1)
X_test_scaled  = np.concatenate([X_test_scaled,  y_test_scaled.reshape(-1, 1)], axis=1)
print(f"Target variate appended at index {TARGET_CH_IDX} (Total Variate Tokens: {X_train_scaled.shape[1]})")

# EEO Feature Partition: Endogenous (Load + Calendar + Target) vs Exogenous (Weather Physics)
exo_col_names = ['temp', 'rhum', 'wspd', 'pres', 'apparent_temp', 'tempMean_48']
exo_indices = [i for i, c in enumerate(cols) if c in exo_col_names]
endo_indices = [i for i, c in enumerate(cols) if c not in exo_col_names] + [TARGET_CH_IDX]
print(f"  -> EEO Subspace Partition: {len(endo_indices)} Endogenous Variates, {len(exo_indices)} Exogenous Weather Variates")

# Compute Peak Load Threshold (Top 20% of TRAIN in actual kW and MinMax-scaled space — zero leakage)
peak_threshold_kw = float(np.percentile(df['kWhDelivered'].iloc[:train_len], 80))
peak_threshold_scaled = float(np.percentile(y_train_scaled, 80))
print(f"Peak Load Threshold (Top 20% of TRAIN): {peak_threshold_kw:.4f} kW (scaled: {peak_threshold_scaled:.4f})")

# ==============================================================================
# 2. Sequence Windowing Helpers
# ==============================================================================
def create_windowed_tensors(X_data, y_data, lookback, horizon):
    X_win = np.lib.stride_tricks.sliding_window_view(X_data[:-horizon], window_shape=lookback, axis=0).transpose(0, 2, 1)
    y_win = np.lib.stride_tricks.sliding_window_view(y_data[lookback:], window_shape=horizon, axis=0)
    X_np = np.ascontiguousarray(X_win, dtype=np.float32)
    y_np = np.ascontiguousarray(y_win, dtype=np.float32)
    return torch.from_numpy(X_np), torch.from_numpy(y_np), X_np, y_np

# ==============================================================================
# 3. Model Architecture & Custom Loss/Regularization (Shared Single Source of Truth)
# ==============================================================================
_REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from architectures.model00_v11 import (
    RMSNorm,
    FastMHA,
    MultiScaleTemporalFrontEnd,
    AdaptiveGatedReadoutHead,
    ZeroInflatedGatedHead,
    InvertedCustomTransformer,
    EncoderDecoderTransformer,
    make_adam_optimizer,
    compute_peak_aware_composite_loss,
    compute_composite_forecast_loss,
    get_orthogonal_reg_multiplier,
    compute_orthogonal_penalty,
)


# ==============================================================================
# 5. Metrics Evaluator Helper
# ==============================================================================
def compute_metrics(actual, predicted, peak_threshold):
    mae = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2 = r2_score(actual, predicted)
    wape = (np.sum(np.abs(actual - predicted)) / np.sum(actual)) * 100

    non_zero_mask = actual > 0
    mape = np.mean(np.abs((actual[non_zero_mask] - predicted[non_zero_mask]) / actual[non_zero_mask])) * 100 if non_zero_mask.any() else np.nan

    peak_mask = actual >= peak_threshold
    if peak_mask.any():
        mae_peak = mean_absolute_error(actual[peak_mask], predicted[peak_mask])
        wape_peak = (np.sum(np.abs(actual[peak_mask] - predicted[peak_mask])) / np.sum(actual[peak_mask])) * 100
    else:
        mae_peak, wape_peak = np.nan, np.nan

    bias = float(np.mean(predicted - actual))
    negative_pct = float(np.mean(predicted < 0) * 100)

    return dict(mae=mae, rmse=rmse, r2=r2, wape=wape, mape=mape,
                mae_peak=mae_peak, wape_peak=wape_peak, bias=bias, negative_pct=negative_pct)


# ==============================================================================
# 6. Configuration & Multi-Seed Benchmark
# ==============================================================================
LOOKBACK = 96      # 48 hours history (96 * 30 min)
HORIZON  = 48      # 24 hours forecast (48 * 30 min)
BATCH_SIZE = 32    # Selected by HPO
SEEDS = [42, 123, 456, 789, 1024, 2024, 2025, 2026, 3407, 9999]

# Dataset-Specific Parsimonious Hyperparameters (Model 00 v9 HPO)
if 'jpl' in dataset_name_tag.lower() or 'jpn' in dataset_name_tag.lower():
    # ACN JPL V3 (v9 HPO Rank 1 / Trial 44: val_loss=0.018153)
    D_MODEL             = 128
    NUM_HEADS           = 8
    D_FF                = 512
    NUM_LAYERS          = 2
    DROPOUT_RATE        = 0.05
    LEARNING_RATE       = 0.00019341535240910567
    WEIGHT_DECAY        = 1.5729318975399264e-05
    PATIENCE            = 15
    LR_SCHEDULER_PATIENCE = 5
    ATTN_ORTHOGONAL_REG       = 0.003104286614933595
    INTER_HEAD_ORTHOGONAL_REG = 0.000123624597275953
    EEO_ORTHOGONAL_REG        = 7.699995708274368e-05
    _DEFAULT_SOFTPLUS_BETA    = '5.0'
    _DEFAULT_LOSS_ALPHA       = '0.7'
    _DEFAULT_PEAK_WEIGHT      = '0.25'
    _DEFAULT_UNDER_ASYM       = '0.4'
    print("Loaded v9 HPO Parameters for ACN JPL V3 (Trial 44)")
else:
    # Caltech V3 (v9 HPO Rank 1 / Trial 26: val_loss=0.012056)
    D_MODEL             = 128
    NUM_HEADS           = 8
    D_FF                = 512
    NUM_LAYERS          = 2
    DROPOUT_RATE        = 0.15
    LEARNING_RATE       = 0.00024910055198627986
    WEIGHT_DECAY        = 6.218126650879641e-06
    PATIENCE            = 15
    LR_SCHEDULER_PATIENCE = 5
    ATTN_ORTHOGONAL_REG       = 4.275656013448743e-06
    INTER_HEAD_ORTHOGONAL_REG = 5.288110148152165e-05
    EEO_ORTHOGONAL_REG        = 0.00045954676525575353
    _DEFAULT_SOFTPLUS_BETA    = '5.0'
    _DEFAULT_LOSS_ALPHA       = '0.65'
    _DEFAULT_PEAK_WEIGHT      = '0.3'
    _DEFAULT_UNDER_ASYM       = '0.1'
    print("Loaded v9 HPO Parameters for Caltech V3 (Trial 26)")

# Optional external hyperparameters override (used by pipeline/run_hpo_to_benchmark.py)
params_json_path = os.environ.get('PARAMS_JSON', '').strip()
params_source = "hardcoded_v9_default"
if params_json_path:
    if not os.path.exists(params_json_path):
        raise FileNotFoundError(f"PARAMS_JSON not found: {params_json_path}")
    with open(params_json_path, 'r', encoding='utf-8') as _pf:
        _pdata = json.load(_pf)
    _p = _pdata.get('selected_params') or _pdata.get('best_params') or _pdata
    D_MODEL                   = int(_p.get('d_model', D_MODEL))
    NUM_HEADS                 = int(_p.get('num_heads', NUM_HEADS))
    D_FF                      = int(_p.get('d_ff', D_MODEL * int(_p.get('d_ff_mult', 4))))
    NUM_LAYERS                = int(_p.get('num_layers', NUM_LAYERS))
    BATCH_SIZE                = int(_p.get('batch_size', BATCH_SIZE))
    DROPOUT_RATE              = float(_p.get('dropout_rate', DROPOUT_RATE))
    LEARNING_RATE             = float(_p.get('learning_rate', LEARNING_RATE))
    WEIGHT_DECAY              = float(_p.get('weight_decay', WEIGHT_DECAY))
    ATTN_ORTHOGONAL_REG       = float(_p.get('attn_orthogonal_reg', ATTN_ORTHOGONAL_REG))
    INTER_HEAD_ORTHOGONAL_REG = float(_p.get('inter_head_orthogonal_reg', INTER_HEAD_ORTHOGONAL_REG))
    EEO_ORTHOGONAL_REG        = float(_p.get('eeo_orthogonal_reg', EEO_ORTHOGONAL_REG))
    _DEFAULT_SOFTPLUS_BETA    = str(_p.get('softplus_beta', _DEFAULT_SOFTPLUS_BETA))
    _DEFAULT_LOSS_ALPHA       = str(_p.get('loss_alpha', _DEFAULT_LOSS_ALPHA))
    _DEFAULT_PEAK_WEIGHT      = str(_p.get('peak_weight', _DEFAULT_PEAK_WEIGHT))
    _DEFAULT_UNDER_ASYM       = str(_p.get('under_asym', _DEFAULT_UNDER_ASYM))
    params_source = params_json_path
    print(f"Loaded external hyperparameters from PARAMS_JSON: {params_json_path}")

# v11 Architectural & Loss Controls (env-overridable for clean v11 ablations)
USE_MULTISCALE_FRONTEND = os.environ.get('V9_USE_MULTISCALE', '0') == '1'
USE_ZERO_INFLATED_HEAD  = os.environ.get('V10_USE_ZERO_INFLATED', '1') == '1'
NON_NEGATIVE_HEAD       = os.environ.get('V9_NON_NEGATIVE', '1') == '1'
USE_EEO                 = os.environ.get('V9_USE_EEO', '1') == '1'
USE_ORTHO               = os.environ.get('V9_USE_ORTHO', '1') == '1'
USE_RMS_REVIN           = os.environ.get('V11_USE_RMS_REVIN', '1') == '1'
USE_STRETCHED_GATE      = os.environ.get('V11_USE_STRETCHED_GATE', '1') == '1'
BALANCED_HUBER          = os.environ.get('V11_BALANCED_HUBER', '1') == '1'
SOFTPLUS_BETA           = float(os.environ.get('V9_SOFTPLUS_BETA', _DEFAULT_SOFTPLUS_BETA))
LOSS_ALPHA              = float(os.environ.get('V9_LOSS_ALPHA', _DEFAULT_LOSS_ALPHA))
PEAK_WEIGHT             = float(os.environ.get('V9_PEAK_WEIGHT', _DEFAULT_PEAK_WEIGHT))
UNDER_ASYM              = float(os.environ.get('V9_UNDER_ASYM', _DEFAULT_UNDER_ASYM))

if not USE_ORTHO:
    ATTN_ORTHOGONAL_REG = 0.0
    INTER_HEAD_ORTHOGONAL_REG = 0.0
    EEO_ORTHOGONAL_REG = 0.0

ablation_tag_raw = os.environ.get('ABLATION_TAG', '').strip()
ablation_tag = f"_{ablation_tag_raw}" if (ablation_tag_raw and not ablation_tag_raw.startswith('_')) else ablation_tag_raw
file_prefix = f"00_tfm_custom_pytorch{ablation_tag}"

# dataset_suffix resolved via pipeline.dataset_router
output_json_filename = f"{file_prefix}_results.json"
output_json_dataset_filename = f"{file_prefix}{dataset_suffix}_results.json"
output_pt_filename = f"{file_prefix}_best.pt"
output_pt_dataset_filename = f"{file_prefix}{dataset_suffix}_best.pt"
output_npz_filename = f"{file_prefix}_predictions.npz"
output_npz_dataset_filename = f"{file_prefix}{dataset_suffix}_predictions.npz"

print(
    f"v11 Controls -> tag='{ablation_tag_raw or 'full_v11'}', multiscale={USE_MULTISCALE_FRONTEND}, "
    f"rms_revin={USE_RMS_REVIN}, stretched_gate={USE_STRETCHED_GATE}, balanced_huber={BALANCED_HUBER}, "
    f"zero_inflated={USE_ZERO_INFLATED_HEAD}, non_neg={NON_NEGATIVE_HEAD}, "
    f"peak_w={PEAK_WEIGHT}, under_asym={UNDER_ASYM}, eeo={USE_EEO}, ortho={USE_ORTHO}"
)

results_data = {
    "model_name": file_prefix,
    "ablation_tag": ablation_tag_raw or "full_v11",
    "architecture_paradigm": "inverted_variate_centric_transformer",
    "base_model": "07_tfm_itfm_pytorch",
    "version": "v11_nonneg_rms_revin_ste",
    "params_source": params_source,
    "active_custom_features": (
        (["residual_multiscale_temporal_frontend"] if USE_MULTISCALE_FRONTEND else []) +
        (["zero_preserving_rms_revin", "adaptive_scale_highway"] if USE_RMS_REVIN else []) +
        (["stretched_sigmoid_ste_gate"] if USE_STRETCHED_GATE else []) +
        (["scale_balanced_huber_mse_loss"] if BALANCED_HUBER else []) + [
            "inverted_variate_tokenization",
            "structural_dual_stream_eeo_cross_attention",
            "endogenous_only_readout_stream",
            "pre_ln_rmsnorm_backbone",
            "fast_sdpa_fused_attention",
            "independent_qkv_subspace_projections",
            "calibrated_dual_level_eeo_orthogonality",
            "zero_inflated_regime_gated_nonneg_head",
            "peak_aware_composite_forecast_loss",
            "dynamic_cosine_annealed_orthogonal_regularization",
            "zero_copy_gpu_resident_tensors"
        ]
    ),
    "attn_orthogonal_reg_strength": ATTN_ORTHOGONAL_REG,
    "inter_head_orthogonal_reg_strength": INTER_HEAD_ORTHOGONAL_REG,
    "eeo_orthogonal_reg_strength": EEO_ORTHOGONAL_REG,
    "num_endo_features": len(endo_indices),
    "num_exo_features": len(exo_indices),
    "dataset": dataset_name_tag,
    "with_weather": True,
    "seeds": {},
    "summary": {}
}

all_seed_metrics = []
all_predictions = {}
best_overall_val_loss = float("inf")
best_seed_id = None
steps_to_eval = [0, 5, 11, 47]
step_labels = {0: 'Step 0 (30 min)', 5: 'Step 5 (3 hr)', 11: 'Step 11 (6 hr)', 47: 'Step 47 (24 hr)'}

print('Pre-building sequence tensors...')
X_train_t, y_train_t, _, _ = create_windowed_tensors(X_train_scaled, y_train_scaled, LOOKBACK, HORIZON)
X_val_t, y_val_t, _, _     = create_windowed_tensors(X_val_scaled, y_val_scaled, LOOKBACK, HORIZON)
X_test_t, y_test_t, X_test_seq, y_test_seq = create_windowed_tensors(X_test_scaled, y_test_scaled, LOOKBACK, HORIZON)

# Pre-load tensors to target compute device (GPU VRAM / CPU) to eliminate per-batch transfer latency
X_train_dev = X_train_t.to(device)
y_train_dev = y_train_t.to(device)
X_val_dev   = X_val_t.to(device)
y_val_dev   = y_val_t.to(device)
X_test_dev  = X_test_t.to(device)

n_train = X_train_dev.size(0)
n_val   = X_val_dev.size(0)
n_test  = X_test_dev.size(0)
n_batches_train = n_train // BATCH_SIZE

print(f"Starting Automated {len(SEEDS)}-Seed Loop for 00_tfm_custom_pytorch in PyTorch...")

for seed_idx, SEED in enumerate(SEEDS, 1):
    seed_start_time = time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    print(f"\n=========================================================================")
    print(f"RUNNING SEED {SEED} ({seed_idx}/{len(SEEDS)})")
    print(f"=========================================================================")

    # Set random seeds for reproducibility
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)

    model = InvertedCustomTransformer(
        lookback=LOOKBACK,
        num_variates=X_train_scaled.shape[1],
        horizon=HORIZON,
        target_ch_idx=TARGET_CH_IDX,
        d_model=D_MODEL,
        num_heads=NUM_HEADS,
        d_ff=D_FF,
        num_layers=NUM_LAYERS,
        dropout_rate=DROPOUT_RATE,
        endo_indices=(endo_indices if USE_EEO else None),
        exo_indices=(exo_indices if USE_EEO else None),
        use_multiscale_frontend=USE_MULTISCALE_FRONTEND,
        use_zero_inflated=USE_ZERO_INFLATED_HEAD,
        non_negative=NON_NEGATIVE_HEAD,
        softplus_beta=SOFTPLUS_BETA,
        use_rms_revin=USE_RMS_REVIN,
        use_stretched_gate=USE_STRETCHED_GATE
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    results_data["total_parameters"] = total_params

    criterion = nn.MSELoss()
    optimizer = make_adam_optimizer(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, dev=device)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=LR_SCHEDULER_PATIENCE, min_lr=1e-5)

    epochs = 200
    patience = PATIENCE
    best_val_loss = float('inf')
    train_loss_history = []
    val_loss_history   = []
    best_epoch         = 1
    patience_counter   = 0
    best_model_weights = None

    epoch_pbar = tqdm(range(1, epochs + 1), desc=f"Seed {SEED} Training", leave=True)
    for epoch in epoch_pbar:
        model.train()
        train_loss_acc = torch.zeros((), device=device)
        perm = torch.randperm(n_train, device=device)
        reg_mult = get_orthogonal_reg_multiplier(epoch, epochs, warmup_ratio=0.25, min_ratio=0.1)
        for b_i in range(n_batches_train):
            idx = perm[b_i * BATCH_SIZE : (b_i + 1) * BATCH_SIZE]
            batch_X = X_train_dev[idx]
            batch_y = y_train_dev[idx]

            optimizer.zero_grad(set_to_none=True)
            out = model(batch_X)

            # Primary Peak-Aware Composite Forecast Loss + Dynamic Cosine Annealed Orthogonal Regularization
            forecast_loss = compute_peak_aware_composite_loss(
                out, batch_y,
                alpha=LOSS_ALPHA,
                beta=0.05,
                peak_threshold_scaled=peak_threshold_scaled,
                peak_weight=PEAK_WEIGHT,
                under_asym=UNDER_ASYM,
                balanced_huber=BALANCED_HUBER
            )
            ortho_loss = model.compute_vectorized_orthogonal_penalty(
                strength=ATTN_ORTHOGONAL_REG * reg_mult,
                inter_head_strength=INTER_HEAD_ORTHOGONAL_REG * reg_mult,
                eeo_strength=EEO_ORTHOGONAL_REG * reg_mult
            )
            loss = forecast_loss + ortho_loss

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss_acc += forecast_loss.detach()

        train_loss = float(train_loss_acc.item() / max(1, n_batches_train))

        # Validation
        model.eval()
        val_loss_acc = torch.zeros((), device=device)
        eval_batch_size = 1024
        with torch.inference_mode():
            for v_i in range(0, n_val, eval_batch_size):
                batch_X = X_val_dev[v_i : v_i + eval_batch_size]
                batch_y = y_val_dev[v_i : v_i + eval_batch_size]
                out = model(batch_X)
                loss = compute_composite_forecast_loss(
                    out, batch_y, alpha=0.5, beta=0.05, balanced_huber=BALANCED_HUBER
                )
                val_loss_acc += loss.detach() * batch_X.size(0)

        val_loss = float(val_loss_acc.item() / n_val)
        scheduler.step(val_loss)

        train_loss_history.append(float(train_loss))
        val_loss_history.append(float(val_loss))
        epoch_pbar.set_postfix({'train_loss': f"{train_loss:.5f}", 'val_loss': f"{val_loss:.5f}"})

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            patience_counter = 0
            best_model_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= patience:
                epoch_pbar.write(f"Early stopping triggered at epoch {epoch}. Best Val Loss: {best_val_loss:.6f}")
                break

    if best_model_weights is not None:
        model.load_state_dict(best_model_weights)

    # Inference on Test Set
    model.eval()
    y_pred_list = []
    eval_batch_size = 1024
    with torch.inference_mode():
        for t_i in range(0, n_test, eval_batch_size):
            batch_X = X_test_dev[t_i : t_i + eval_batch_size]
            out = model(batch_X)
            y_pred_list.append(out.cpu().numpy())

    y_pred_scaled = np.vstack(y_pred_list)

    # Inverse transform predictions and actual values back to kW scale
    y_test_seq_unscaled = scaler_y.inverse_transform(y_test_seq.reshape(-1, 1)).reshape(y_test_seq.shape)
    y_pred_unscaled     = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).reshape(y_pred_scaled.shape)

    # Extract step vectors
    actual_by_step = {step: y_test_seq_unscaled[:, step] for step in steps_to_eval}
    predictions_by_step = {step: y_pred_unscaled[:, step] for step in steps_to_eval}

    # Print evaluation metrics
    output_lines = []
    output_lines.append(f"## SEED {SEED}")
    output_lines.append("================ MODEL EVALUATION METRICS (per horizon step) ================")
    output_lines.append(f"Peak Load Threshold (Top 20% of TRAIN): {peak_threshold_kw:.4f} kW")
    output_lines.append("-------------------------------------------------------------------------------")

    for step in steps_to_eval:
        m = compute_metrics(actual_by_step[step], predictions_by_step[step], peak_threshold_kw)
        output_lines.append(f"\n[{step_labels[step]}]")
        output_lines.append(f"  Overall MAE   : {m['mae']:.4f} kW")
        output_lines.append(f"  Overall RMSE  : {m['rmse']:.4f} kW")
        output_lines.append(f"  Overall R²    : {m['r2']:.4f}")
        output_lines.append(f"  Overall MAPE  : {m['mape']:.2f}%")
        output_lines.append(f"  Overall WAPE  : {m['wape']:.2f}%")
        output_lines.append(f"  Peak Zone MAE : {m['mae_peak']:.4f} kW")
        output_lines.append(f"  Peak Zone WAPE: {m['wape_peak']:.2f}%")

    output_lines.append("=================================================================================\n")
    full_output_text = "\n".join(output_lines)
    print(full_output_text)

    overall_metrics = compute_metrics(y_test_seq_unscaled.reshape(-1), y_pred_unscaled.reshape(-1), peak_threshold_kw)
    seed_duration = round(time.time() - seed_start_time, 2)
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 2) if device.type == 'cuda' else 0.0
    overall_metrics["training_time_seconds"] = seed_duration
    overall_metrics["peak_gpu_memory_mb"] = peak_vram_mb
    all_seed_metrics.append(overall_metrics)

    per_step_metrics = {}
    for step in steps_to_eval:
        m = compute_metrics(actual_by_step[step], predictions_by_step[step], peak_threshold_kw)
        per_step_metrics[step_labels[step]] = {k: (float(v) if not np.isnan(v) else None) for k, v in m.items()}

    mae_48 = [float(mean_absolute_error(y_test_seq_unscaled[:, s], y_pred_unscaled[:, s])) for s in range(HORIZON)]
    rmse_48 = [float(np.sqrt(mean_squared_error(y_test_seq_unscaled[:, s], y_pred_unscaled[:, s]))) for s in range(HORIZON)]

    all_predictions[f"seed_{SEED}"] = y_pred_unscaled.astype(np.float32)

    if best_val_loss < best_overall_val_loss and best_model_weights is not None:
        best_overall_val_loss = best_val_loss
        best_seed_id = SEED
        torch.save(best_model_weights, output_pt_filename)
        torch.save(best_model_weights, output_pt_dataset_filename)
        results_data["best_seed"] = int(SEED)
        print(f"  [Checkpoint] New overall best model saved from SEED {SEED} (Val Loss: {best_val_loss:.6f}) -> {output_pt_filename} & {output_pt_dataset_filename}")

    results_data["seeds"][str(SEED)] = {
        "training_time_seconds": seed_duration,
        "peak_gpu_memory_mb": peak_vram_mb,
        "epochs": list(range(1, len(train_loss_history) + 1)),
        "train_loss": [float(v) for v in train_loss_history],
        "val_loss": [float(v) for v in val_loss_history],
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val_loss),
        "overall_metrics": {k: (float(v) if not np.isnan(v) else None) for k, v in overall_metrics.items()},
        "per_step_metrics": per_step_metrics,
        "step_48_metrics": {
            "mae": mae_48,
            "rmse": rmse_48
        }
    }
    with open(output_json_filename, "w", encoding="utf-8") as f:
        json.dump(results_data, f, indent=2)
    with open(output_json_dataset_filename, "w", encoding="utf-8") as f:
        json.dump(results_data, f, indent=2)
    print(f"Successfully saved SEED {SEED} results to {output_json_filename} & {output_json_dataset_filename} (Runtime: {seed_duration}s)")
    gc.collect()

all_predictions["y_true"] = y_test_seq_unscaled.astype(np.float32)
pred_stack = np.stack([all_predictions[f"seed_{s}"] for s in SEEDS], axis=0)
all_predictions["pred_mean"] = np.mean(pred_stack, axis=0).astype(np.float32)
all_predictions["pred_std"] = np.std(pred_stack, axis=0).astype(np.float32)
np.savez_compressed(output_npz_filename, **all_predictions)
np.savez_compressed(output_npz_dataset_filename, **all_predictions)
print(f"Successfully saved all seed predictions to {output_npz_filename} & {output_npz_dataset_filename}")

print(f"\n======================================================================")
print(f"FINAL SUMMARY ACROSS {len(SEEDS)} SEEDS — 00_tfm_custom_pytorch")
print(f"======================================================================")
summary_dict = {}
metric_keys = ['mae', 'rmse', 'r2', 'wape', 'mape', 'bias', 'negative_pct', 'training_time_seconds', 'peak_gpu_memory_mb']
for k in metric_keys:
    vals = [m[k] for m in all_seed_metrics if k in m and not np.isnan(m[k])]
    if vals:
        mu, sigma = float(np.mean(vals)), float(np.std(vals))
        print(f"  {k.upper():<22}: {mu:.4f} ± {sigma:.4f}")
        summary_dict[k] = {"mean": mu, "std": sigma}

all_mae_48 = [results_data["seeds"][str(s)]["step_48_metrics"]["mae"] for s in results_data["seeds"] if "step_48_metrics" in results_data["seeds"][str(s)]]
if all_mae_48:
    summary_dict["mean_mae_by_step_48"] = [float(v) for v in np.mean(all_mae_48, axis=0)]

results_data["config"] = {
    "lookback": LOOKBACK,
    "horizon": HORIZON,
    "batch_size": BATCH_SIZE,
    "seeds": SEEDS,
    "d_model": D_MODEL,
    "num_heads": NUM_HEADS,
    "d_ff": D_FF,
    "num_layers": NUM_LAYERS,
    "dropout_rate": DROPOUT_RATE,
    "weight_decay": WEIGHT_DECAY,
    "attn_orthogonal_reg": ATTN_ORTHOGONAL_REG,
    "inter_head_orthogonal_reg": INTER_HEAD_ORTHOGONAL_REG,
    "eeo_orthogonal_reg": EEO_ORTHOGONAL_REG,
    "learning_rate": LEARNING_RATE,
    "use_multiscale_frontend": USE_MULTISCALE_FRONTEND,
    "use_zero_inflated_head": USE_ZERO_INFLATED_HEAD,
    "non_negative_head": NON_NEGATIVE_HEAD,
    "use_eeo": USE_EEO,
    "use_ortho": USE_ORTHO,
    "use_rms_revin": USE_RMS_REVIN,
    "use_stretched_gate": USE_STRETCHED_GATE,
    "balanced_huber": BALANCED_HUBER,
    "softplus_beta": SOFTPLUS_BETA,
    "loss_alpha": LOSS_ALPHA,
    "peak_weight": PEAK_WEIGHT,
    "under_asym": UNDER_ASYM,
    "peak_threshold_scaled": peak_threshold_scaled,
    "total_parameters": results_data.get("total_parameters", None)
}
results_data["summary"] = summary_dict
with open(output_json_filename, "w", encoding="utf-8") as f:
    json.dump(results_data, f, indent=2)
with open(output_json_dataset_filename, "w", encoding="utf-8") as f:
    json.dump(results_data, f, indent=2)
print(f"Successfully saved final results to {output_json_filename} & {output_json_dataset_filename}")
print(f"\nFinished running all {len(SEEDS)} SEEDs in PyTorch!")
