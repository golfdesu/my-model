#!/usr/bin/env python
# coding: utf-8

# ==============================================================================
# Model 24: N-HiTS (Neural Hierarchical Interpolation for Time Series) PyTorch Implementation
# Reference: Challu et al., "N-HiTS: Neural Hierarchical Interpolation for Time Series
#            Forecasting", AAAI 2023. https://arxiv.org/abs/2201.12886
#
# Architectural Innovations:
# 1. Multi-Rate Subsampling:
#    Employs max pooling with multiple kernel sizes (e.g. 8, 4, 1) to downsample input
#    windows at diverse temporal resolutions, effectively separating low-frequency trend
#    and diurnal components from sharp high-frequency EV charging spikes.
# 2. Hierarchical Interpolation:
#    Synthesizes long-term forecasts by projecting low-rate basis coefficients through
#    hierarchical interpolation, drastically curtailing parameter count and overfitting risk.
# 3. Double Residual Stacking (Backcast + Forecast):
#    Each block subtracts its reconstructed backcast from the residual input signal while
#    accumulating its forecast into the overall prediction sum.
# 4. Pure-MLP Computational Efficiency:
#    Eliminates quadratic attention computation while maintaining competitive long-range accuracy.
#
# Scientific Invariants:
# - Lookback (L) = 96 steps (48 hours at 30-min intervals)
# - Horizon (H) = 48 steps (24 hours at 30-min intervals)
# - Chronological Split: 60% Train, 20% Val, 20% Test (Never shuffled)
# - Target: kWhDelivered (EV aggregate station load)
# - Excluded noise features: prcp, tempDiff_48, cldc
# - Scaler: MinMaxScaler fit ONLY on Training split
# - 10-Seed Benchmark: SEEDS = [42, 123, 456, 789, 1024, 2024, 2025, 2026, 3407, 9999]
# - Hardware: PyTorch CUDA Eager Mode (TF32 enabled)
# ==============================================================================

import sys
import os
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

import gc
import json
import math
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

try:
    from tqdm.auto import tqdm
except Exception:
    try:
        from tqdm import tqdm
    except Exception:
        def tqdm(iterable, *args, **kwargs):
            return iterable

warnings.filterwarnings('ignore')

# ---------------------------------------------------------
# Hardware & Multithreading Optimization
# ---------------------------------------------------------
num_cpus = os.cpu_count() or 4
torch.set_num_threads(min(6, num_cpus))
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

# ---------------------------------------------------------
# 1. Data Loading & Preprocessing (Scientific Invariants)
# Load and clean dataset (Dynamic Target: Caltech V3 / JPL V3)
dataset_target = os.environ.get('DATASET_TARGET', 'acn_caltech_ready_v3')
if 'caltech' in dataset_target.lower():
    csv_candidates = [
        '../data_cleaned/acn_caltech_ready_v3.csv',
        'data_cleaned/acn_caltech_ready_v3.csv',
        '../../data_cleaned/acn_caltech_ready_v3.csv',
        'acn_caltech_ready_v3.csv',
        '../data_cleaned/acn_caltech_ready2.csv',
        'data_cleaned/acn_caltech_ready2.csv'
    ]
    dataset_name_tag = 'acn_caltech_v3'
else:
    csv_candidates = [
        '../data_cleaned/acn_jpl_ready_v3.csv',
        'data_cleaned/acn_jpl_ready_v3.csv',
        '../../data_cleaned/acn_jpl_ready_v3.csv',
        'acn_jpl_ready_v3.csv',
        '../data_cleaned/acn_jpn_ready_v3.csv',
        'data_cleaned/acn_jpn_ready_v3.csv'
    ]
    dataset_name_tag = 'acn_jpl'

data_path = None
for cand in csv_candidates:
    if os.path.exists(cand):
        data_path = cand
        break

if data_path is None:
    raise FileNotFoundError(f"Could not locate dataset for target {dataset_target}")

print(f"Loading dataset from: {data_path} (Target: {dataset_name_tag})")
df = pd.read_csv(data_path)
df['connectionTime'] = pd.to_datetime(df['connectionTime'])
df = df.set_index('connectionTime')
df = df.sort_index()

# Drop unneeded noise columns (Paper Invariants: prcp, tempDiff_48, cldc)
drop_noise_cols = ['prcp', 'tempDiff_48', 'cldc']
df = df.drop(columns=drop_noise_cols, errors='ignore')

cols = []
for col in df.columns:
    df[col] = df[col].astype('float32')
    if col != 'kWhDelivered':
        cols.append(col)

X = df[cols]
y = df['kWhDelivered']

print(f"Dataset Loaded from {data_path}! Rows: {len(df)}, Features: {len(cols)}")

train_len = int(len(df) * 0.6)
val_len   = int(len(df) * 0.2)

X_train = X[:train_len]
X_val   = X[train_len : train_len + val_len]
X_test  = X[train_len + val_len :]

y_train = y[:train_len]
y_val   = y[train_len : train_len + val_len]
y_test  = y[train_len + val_len :]

scaler_X = MinMaxScaler()
X_train_scaled = scaler_X.fit_transform(X_train)
X_val_scaled   = scaler_X.transform(X_val)
X_test_scaled  = scaler_X.transform(X_test)

scaler_y = MinMaxScaler()
y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).flatten()
y_val_scaled   = scaler_y.transform(y_val.values.reshape(-1, 1)).flatten()
y_test_scaled  = scaler_y.transform(y_test.values.reshape(-1, 1)).flatten()

# Append target as input feature
TARGET_CH_IDX = X_train_scaled.shape[1]
X_train_scaled = np.concatenate([X_train_scaled, y_train_scaled.reshape(-1, 1)], axis=1)
X_val_scaled   = np.concatenate([X_val_scaled,   y_val_scaled.reshape(-1, 1)], axis=1)
X_test_scaled  = np.concatenate([X_test_scaled,  y_test_scaled.reshape(-1, 1)], axis=1)
num_total_features = X_train_scaled.shape[1]
print(f"Target variate appended at index {TARGET_CH_IDX} (total input features: {num_total_features})")

peak_threshold_kw = float(np.percentile(df['kWhDelivered'].iloc[:train_len], 80))
print(f"Peak Load Threshold (Top 20% of TRAIN): {peak_threshold_kw:.4f} kW")

# ---------------------------------------------------------
# 2. Windowing Helper
# ---------------------------------------------------------
def create_windowed_tensors(X_data, y_data, lookback, horizon):
    X_seq, y_seq = [], []
    total_len = len(X_data) - lookback - horizon + 1
    for i in range(total_len):
        X_seq.append(X_data[i : i + lookback])
        y_seq.append(y_data[i + lookback : i + lookback + horizon])
    return torch.tensor(np.array(X_seq), dtype=torch.float32), torch.tensor(np.array(y_seq), dtype=torch.float32)

LOOKBACK = 96
HORIZON  = 48

X_train_t, y_train_t = create_windowed_tensors(X_train_scaled, y_train_scaled, LOOKBACK, HORIZON)
X_val_t,   y_val_t   = create_windowed_tensors(X_val_scaled,   y_val_scaled,   LOOKBACK, HORIZON)
X_test_t,  y_test_t  = create_windowed_tensors(X_test_scaled,  y_test_scaled,  LOOKBACK, HORIZON)

X_train_dev, y_train_dev = X_train_t.to(device), y_train_t.to(device)
X_val_dev,   y_val_dev   = X_val_t.to(device),   y_val_t.to(device)
X_test_dev,  y_test_dev  = X_test_t.to(device),  y_test_t.to(device)

print(f"Tensors Shape: Train {X_train_t.shape}, Val {X_val_t.shape}, Test {X_test_t.shape}")

# ---------------------------------------------------------
# 3. Model Architecture: N-HiTS
# ---------------------------------------------------------
class NHiTSBlock(nn.Module):
    """
    Individual N-HiTS Block with multi-rate subsampling pooling and
    canonical hierarchical knot interpolation (Challu et al., AAAI 2023).
    """
    def __init__(
        self,
        lookback=96,
        num_features=30,
        horizon=48,
        pooling_size=8,
        n_layers=2,
        hidden_dim=128,
        dropout=0.1
    ):
        super().__init__()
        self.lookback = lookback
        self.num_features = num_features
        self.horizon = horizon
        self.pooling_size = pooling_size

        # Multi-rate subsampling pooling layer
        if pooling_size > 1:
            self.pooling = nn.MaxPool1d(kernel_size=pooling_size, stride=pooling_size, ceil_mode=True)
            pooled_len = math.ceil(lookback / pooling_size)
        else:
            self.pooling = nn.Identity()
            pooled_len = lookback

        input_dim = pooled_len * num_features

        # Multi-layer Perceptron
        layers = []
        in_d = input_dim
        for _ in range(n_layers):
            layers.append(nn.Linear(in_d, hidden_dim))
            layers.append(nn.GELU())
            layers.append(nn.Dropout(dropout))
            in_d = hidden_dim
        self.mlp = nn.Sequential(*layers)

        # Knots for forecast and backcast
        self.n_theta_f = max(4, horizon // max(1, pooling_size))
        self.n_theta_b = max(4, lookback // max(1, pooling_size))

        # Hierarchical knot projection layers (eliminates dense linear parameter explosion)
        self.backcast_theta = nn.Linear(hidden_dim, self.n_theta_b * num_features)
        self.forecast_theta = nn.Linear(hidden_dim, self.n_theta_f)

    def forward(self, x):
        # x: [B, L, D]
        B, L, D = x.shape

        # Multi-rate subsampling
        x_t = x.transpose(1, 2)  # [B, D, L]
        x_pool = self.pooling(x_t)  # [B, D, L_pooled]
        x_flat = x_pool.reshape(B, -1)  # [B, D * L_pooled]

        h = self.mlp(x_flat)  # [B, hidden_dim]

        # Backcast synthesis via Hierarchical Knot Interpolation:
        # Project h -> n_theta_b * D, reshape -> (B * D, 1, n_theta_b)
        theta_b = self.backcast_theta(h)  # [B, n_theta_b * D]
        theta_b = theta_b.view(B, self.n_theta_b, D).transpose(1, 2)  # [B, D, n_theta_b]
        theta_b = theta_b.reshape(B * D, 1, self.n_theta_b)            # [B * D, 1, n_theta_b]

        # Interpolate knots to lookback length L
        backcast = F.interpolate(theta_b, size=L, mode='linear', align_corners=True)  # [B * D, 1, L]
        backcast = backcast.view(B, D, L).transpose(1, 2)  # [B, L, D]

        # Forecast synthesis via Hierarchical Knot Interpolation:
        theta_f = self.forecast_theta(h)  # [B, n_theta_f]
        forecast = F.interpolate(
            theta_f.unsqueeze(1),
            size=self.horizon,
            mode='linear',
            align_corners=True
        ).squeeze(1)  # [B, horizon]

        return backcast, forecast


class NHiTS(nn.Module):
    """
    N-HiTS Architecture stacking multiple multi-rate resolution blocks (Challu et al., AAAI 2023).
    """
    def __init__(
        self,
        lookback=96,
        num_features=30,
        horizon=48,
        pooling_sizes=None,
        n_layers=2,
        hidden_dim=128,
        dropout=0.1
    ):
        super().__init__()
        self.lookback = lookback
        self.num_features = num_features
        self.horizon = horizon

        if pooling_sizes is None:
            pooling_sizes = [8, 4, 1]

        self.blocks = nn.ModuleList()
        for pool_size in pooling_sizes:
            self.blocks.append(
                NHiTSBlock(
                    lookback=lookback,
                    num_features=num_features,
                    horizon=horizon,
                    pooling_size=pool_size,
                    n_layers=n_layers,
                    hidden_dim=hidden_dim,
                    dropout=dropout
                )
            )

    def forward(self, x):
        # x: [B, L, D]
        residual = x
        total_forecast = torch.zeros(x.size(0), self.horizon, device=x.device)

        for block in self.blocks:
            backcast, forecast = block(residual)
            residual = residual - backcast
            total_forecast = total_forecast + forecast

        return total_forecast


NHiTSModel = NHiTS

# ---------------------------------------------------------
# 4. Training, Evaluation & Benchmarking Functions
# ---------------------------------------------------------
def train_epoch(model, X_dev, y_dev, batch_size, optimizer, criterion, device):
    model.train()
    n_samples = X_dev.size(0)
    total_loss = torch.zeros((), device=device)
    perm = torch.randperm(n_samples, device=device)
    for start in range(0, n_samples, batch_size):
        idx = perm[start:start + batch_size]
        X_batch, y_batch = X_dev[idx], y_dev[idx]
        optimizer.zero_grad(set_to_none=True)
        preds = model(X_batch)
        loss = criterion(preds, y_batch)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        total_loss += loss.detach() * idx.numel()
    return float((total_loss / n_samples).item())


def evaluate(model, X_dev, y_dev, batch_size, criterion, device):
    model.eval()
    n_samples = X_dev.size(0)
    eval_bs = max(batch_size, 256)
    total_loss = torch.zeros((), device=device)
    all_preds = []
    with torch.inference_mode():
        for start in range(0, n_samples, eval_bs):
            X_batch = X_dev[start:start + eval_bs]
            y_batch = y_dev[start:start + eval_bs]
            preds = model(X_batch)
            loss = criterion(preds, y_batch)
            total_loss += loss * y_batch.size(0)
            all_preds.append(preds)
    preds_arr = torch.cat(all_preds, dim=0).cpu().numpy()
    trues_arr = y_dev.cpu().numpy()
    return float((total_loss / n_samples).item()), preds_arr, trues_arr


def compute_metrics(actual, predicted, peak_threshold):
    mae  = float(mean_absolute_error(actual, predicted))
    rmse = float(np.sqrt(mean_squared_error(actual, predicted)))
    r2   = float(r2_score(actual, predicted))
    wape = float((np.sum(np.abs(actual - predicted)) / np.sum(actual)) * 100)
    non_zero = actual > 0
    mape = float(np.mean(np.abs((actual[non_zero] - predicted[non_zero]) / actual[non_zero])) * 100) if non_zero.any() else np.nan
    peak = actual >= peak_threshold
    if peak.any():
        mae_peak  = float(mean_absolute_error(actual[peak], predicted[peak]))
        wape_peak = float((np.sum(np.abs(actual[peak] - predicted[peak])) / np.sum(actual[peak])) * 100)
    else:
        mae_peak, wape_peak = np.nan, np.nan

    bias = float(np.mean(predicted - actual))
    negative_pct = float(np.mean(predicted < 0) * 100)

    return dict(mae=mae, rmse=rmse, r2=r2, wape=wape, mape=mape,
                mae_peak=mae_peak, wape_peak=wape_peak, bias=bias, negative_pct=negative_pct)

# ---------------------------------------------------------
# 5. Multi-Seed Benchmark Execution
# ---------------------------------------------------------
SEEDS = [42, 123, 456, 789, 1024, 2024, 2025, 2026, 3407, 9999]
MODEL_NAME = "24_nhits_baseline_pytorch"
dataset_suffix = "_caltech" if "caltech" in dataset_name_tag.lower() else "_jpl"

# Backbone Architecture Parameters (Capacity Parity)
HIDDEN_DIM = 128
N_LAYERS = 2
POOLING_SIZES = [8, 4, 1]
BATCH_SIZE = 32

if 'jpl' in dataset_name_tag.lower() or 'jpn' in dataset_name_tag.lower():
    # ACN JPL V3
    DROPOUT       = 0.20
    LEARNING_RATE = 0.0006522613256505221
    WEIGHT_DECAY  = 0.00042737733663089574
    print("Loaded Parsimonious Parameters for ACN JPL V3")
else:
    # Caltech V3
    DROPOUT       = 0.10
    LEARNING_RATE = 0.0001710507375925329
    WEIGHT_DECAY  = 7.055207146763909e-06
    print("Loaded Parsimonious Parameters for Caltech V3")

PARAMS_SOURCE = "builtin_defaults"
params_json_path = os.environ.get("PARAMS_JSON", "").strip()
if params_json_path:
    if not os.path.exists(params_json_path):
        raise FileNotFoundError(f"PARAMS_JSON file not found: {params_json_path}")
    with open(params_json_path, "r", encoding="utf-8") as f:
        raw_params = json.load(f)
    p = raw_params.get("selected_params") or raw_params.get("best_params") or raw_params
    HIDDEN_DIM    = int(p.get("hidden_dim", HIDDEN_DIM))
    N_LAYERS      = int(p.get("n_layers", N_LAYERS))
    DROPOUT       = float(p.get("dropout", p.get("dropout_rate", DROPOUT)))
    LEARNING_RATE = float(p.get("learning_rate", LEARNING_RATE))
    WEIGHT_DECAY  = float(p.get("weight_decay", WEIGHT_DECAY))
    BATCH_SIZE    = int(p.get("batch_size", BATCH_SIZE))
    if "pooling_sizes" in p:
        POOLING_SIZES = list(p["pooling_sizes"])
    elif "pooling_config" in p:
        _pool_map = {
            "standard_8_4_1": [8, 4, 1],
            "fine_4_2_1": [4, 2, 1],
            "coarse_16_8_2": [16, 8, 2],
        }
        POOLING_SIZES = _pool_map.get(p["pooling_config"], POOLING_SIZES)
    PARAMS_SOURCE = params_json_path
    print(f"Loaded PARAMS_JSON override from {params_json_path}: pooling_sizes={POOLING_SIZES}, hidden_dim={HIDDEN_DIM}, n_layers={N_LAYERS}, dropout={DROPOUT}, lr={LEARNING_RATE:.6g}, wd={WEIGHT_DECAY:.6g}, batch_size={BATCH_SIZE}")

CONFIG = {
    "lookback": LOOKBACK,
    "num_features": num_total_features,
    "horizon": HORIZON,
    "pooling_sizes": POOLING_SIZES,
    "n_layers": N_LAYERS,
    "hidden_dim": HIDDEN_DIM,
    "dropout": DROPOUT,
    "params_source": PARAMS_SOURCE,
    "learning_rate": LEARNING_RATE,
    "weight_decay": WEIGHT_DECAY,
    "batch_size": BATCH_SIZE,
    "epochs": 200,
    "patience": 15
}

def run_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    model = NHiTS(
        lookback=CONFIG["lookback"],
        num_features=CONFIG["num_features"],
        horizon=CONFIG["horizon"],
        pooling_sizes=CONFIG["pooling_sizes"],
        n_layers=CONFIG["n_layers"],
        hidden_dim=CONFIG["hidden_dim"],
        dropout=CONFIG["dropout"]
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=CONFIG["learning_rate"], weight_decay=CONFIG["weight_decay"], fused=(device.type == 'cuda'))
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=4)

    best_val_loss = float('inf')
    best_weights = None
    patience_counter = 0
    train_loss_history = []
    val_loss_history = []
    best_epoch = 1

    epoch_pbar = tqdm(range(1, CONFIG["epochs"] + 1), desc=f"Seed {seed} Training", leave=True)
    for epoch in epoch_pbar:
        train_loss = train_epoch(model, X_train_dev, y_train_dev, CONFIG["batch_size"], optimizer, criterion, device)
        val_loss, _, _ = evaluate(model, X_val_dev, y_val_dev, CONFIG["batch_size"], criterion, device)
        scheduler.step(val_loss)

        train_loss_history.append(float(train_loss))
        val_loss_history.append(float(val_loss))
        epoch_pbar.set_postfix({'train_loss': f"{train_loss:.5f}", 'val_loss': f"{val_loss:.5f}"})

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= CONFIG["patience"]:
                epoch_pbar.write(f"Early stopping triggered at epoch {epoch}. Best Val Loss: {best_val_loss:.6f}")
                break

    if best_weights is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_weights.items()})

    _, val_preds_s, val_trues_s = evaluate(model, X_val_dev, y_val_dev, CONFIG["batch_size"], criterion, device)
    _, test_preds_s, test_trues_s = evaluate(model, X_test_dev, y_test_dev, CONFIG["batch_size"], criterion, device)

    val_preds = scaler_y.inverse_transform(val_preds_s.reshape(-1, 1)).reshape(-1, HORIZON)
    val_trues = scaler_y.inverse_transform(val_trues_s.reshape(-1, 1)).reshape(-1, HORIZON)
    test_preds = scaler_y.inverse_transform(test_preds_s.reshape(-1, 1)).reshape(-1, HORIZON)
    test_trues = scaler_y.inverse_transform(test_trues_s.reshape(-1, 1)).reshape(-1, HORIZON)

    test_metrics = compute_metrics(test_trues.flatten(), test_preds.flatten(), peak_threshold_kw)
    val_metrics  = compute_metrics(val_trues.flatten(), val_preds.flatten(), peak_threshold_kw)

    steps_to_eval = [0, 5, 11, 47]
    step_labels = {0: 'Step 0 (30 min)', 5: 'Step 5 (3 hr)', 11: 'Step 11 (6 hr)', 47: 'Step 47 (24 hr)'}
    per_step_metrics = {}
    for step in steps_to_eval:
        step_m = compute_metrics(test_trues[:, step], test_preds[:, step], peak_threshold_kw)
        per_step_metrics[step_labels[step]] = {k: (float(v) if not np.isnan(v) else None) for k, v in step_m.items()}

    mae_48 = [float(mean_absolute_error(test_trues[:, s], test_preds[:, s])) for s in range(HORIZON)]
    rmse_48 = [float(np.sqrt(mean_squared_error(test_trues[:, s], test_preds[:, s]))) for s in range(HORIZON)]

    return {
        "model_weights": best_weights,
        "test_metrics": test_metrics,
        "val_metrics": val_metrics,
        "test_preds": test_preds,
        "test_trues": test_trues,
        "epochs": list(range(1, len(train_loss_history) + 1)),
        "train_loss": train_loss_history,
        "val_loss": val_loss_history,
        "best_epoch": int(best_epoch),
        "best_val_loss": float(best_val_loss),
        "per_step_metrics": per_step_metrics,
        "step_48_metrics": {
            "mae": mae_48,
            "rmse": rmse_48
        },
        "total_params": sum(p.numel() for p in model.parameters() if p.requires_grad)
    }

if __name__ == '__main__':
    print("=" * 70)
    print(f"Starting Multi-Seed Benchmark for {MODEL_NAME} across {len(SEEDS)} seeds")
    print("=" * 70)

    output_json_filename = f"{MODEL_NAME}_results.json"
    output_json_dataset_filename = f"{MODEL_NAME}{dataset_suffix}_results.json"
    output_pt_filename   = f"{MODEL_NAME}_best.pt"
    output_pt_dataset_filename = f"{MODEL_NAME}{dataset_suffix}_best.pt"
    output_npz_filename  = f"{MODEL_NAME}_predictions.npz"
    output_npz_dataset_filename = f"{MODEL_NAME}{dataset_suffix}_predictions.npz"

    results_data = {
        "model_name": MODEL_NAME,
        "seeds": {},
        "summary": {}
    }
    all_seed_metrics = []
    all_predictions = {}
    best_overall_val_loss = float('inf')
    best_seed_id = None
    best_overall_weights = None
    total_model_parameters = None

    for seed_idx, seed in enumerate(SEEDS, 1):
        print(f"\n=========================================================================")
        print(f"RUNNING SEED {seed} ({seed_idx}/{len(SEEDS)}) — {MODEL_NAME}")
        print(f"=========================================================================")
        start_t = time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        res = run_seed(seed)
        elapsed = round(time.time() - start_t, 2)
        peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 2) if device.type == 'cuda' else 0.0

        if total_model_parameters is None:
            total_model_parameters = res["total_params"]
            results_data["total_parameters"] = total_model_parameters
            print(f"Model Trainable Parameters: {total_model_parameters:,}")

        metrics = res["test_metrics"]
        metrics["training_time_seconds"] = elapsed
        metrics["peak_gpu_memory_mb"] = peak_vram_mb
        all_seed_metrics.append(metrics)

        all_predictions[f"seed_{seed}"] = res["test_preds"].astype(np.float32)

        print(f"Seed {seed} Completed in {elapsed:.1f}s | Val Loss: {res['best_val_loss']:.5f} | Test RMSE: {metrics['rmse']:.4f}, MAE: {metrics['mae']:.4f}, R2: {metrics['r2']:.4f}, WAPE: {metrics['wape']:.2f}%")

        if res["best_val_loss"] < best_overall_val_loss and res["model_weights"] is not None:
            best_overall_val_loss = res["best_val_loss"]
            best_seed_id = seed
            best_overall_weights = res["model_weights"]
            torch.save(best_overall_weights, output_pt_filename)
            torch.save(best_overall_weights, output_pt_dataset_filename)
            results_data["best_seed"] = int(seed)
            print(f"  [Checkpoint] New overall best model saved from SEED {seed} (Val Loss: {best_overall_val_loss:.6f}) -> {output_pt_filename} & {output_pt_dataset_filename}")

        results_data["seeds"][str(seed)] = {
            "training_time_seconds": elapsed,
            "peak_gpu_memory_mb": peak_vram_mb,
            "epochs": res["epochs"],
            "train_loss": res["train_loss"],
            "val_loss": res["val_loss"],
            "best_epoch": res["best_epoch"],
            "best_val_loss": res["best_val_loss"],
            "overall_metrics": {k: (float(v) if not np.isnan(v) else None) for k, v in metrics.items()},
            "per_step_metrics": res["per_step_metrics"],
            "step_48_metrics": res["step_48_metrics"]
        }

        # Save incremental results
        with open(output_json_filename, 'w', encoding='utf-8') as f:
            json.dump(results_data, f, indent=2)
        with open(output_json_dataset_filename, 'w', encoding='utf-8') as f:
            json.dump(results_data, f, indent=2)

    # Final Ensemble & Summary
    test_trues = res["test_trues"]
    all_predictions["y_true"] = test_trues.astype(np.float32)
    pred_stack = np.stack([all_predictions[f"seed_{s}"] for s in SEEDS], axis=0)
    all_predictions["pred_mean"] = np.mean(pred_stack, axis=0).astype(np.float32)
    all_predictions["pred_std"]  = np.std(pred_stack,  axis=0).astype(np.float32)

    np.savez_compressed(output_npz_filename, **all_predictions)
    np.savez_compressed(output_npz_dataset_filename, **all_predictions)
    print(f"Successfully saved all seed predictions to {output_npz_filename} & {output_npz_dataset_filename}")

    print("\n" + "=" * 70)
    print(f"FINAL SUMMARY ACROSS {len(SEEDS)} SEEDS — {MODEL_NAME}")
    print("=" * 70)
    metric_keys = ['mae', 'rmse', 'r2', 'wape', 'mape', 'bias', 'negative_pct', 'training_time_seconds', 'peak_gpu_memory_mb']
    summary_dict = {}
    for k in metric_keys:
        vals = [m[k] for m in all_seed_metrics if k in m and not np.isnan(m[k])]
        if vals:
            mu, sigma = float(np.mean(vals)), float(np.std(vals))
            print(f"  {k.upper():<22}: {mu:.4f} ± {sigma:.4f}")
            summary_dict[k] = {"mean": mu, "std": sigma}

    all_mae_48 = [results_data["seeds"][str(s)]["step_48_metrics"]["mae"] for s in results_data["seeds"] if "step_48_metrics" in results_data["seeds"][str(s)]]
    if all_mae_48:
        summary_dict["mean_mae_by_step_48"] = [float(v) for v in np.mean(all_mae_48, axis=0)]

    results_data["config"] = CONFIG
    results_data["summary"] = summary_dict

    with open(output_json_filename, 'w', encoding='utf-8') as f:
        json.dump(results_data, f, indent=2)
    with open(output_json_dataset_filename, 'w', encoding='utf-8') as f:
        json.dump(results_data, f, indent=2)

    print(f"\nArtifacts successfully saved to {output_json_filename} & {output_json_dataset_filename}")
    print(f"Finished running all {len(SEEDS)} SEEDs for {MODEL_NAME}!")
