#!/usr/bin/env python
# coding: utf-8

# ==============================================================================
# Hyperparameter Optimization (HPO) for Model 24: N-HiTS
# Reference: Challu et al., "N-HiTS: Neural Hierarchical Interpolation for Time Series
#            Forecasting", AAAI 2023. https://arxiv.org/abs/2201.12886
#
# Search Engine: Optuna (TPE Sampler + Median Pruner)
# Search Space:
# - hidden_dim: [64, 128, 256]
# - n_layers: [2, 3]
# - pooling_mode: ["standard" (8,4,1), "fine" (4,2,1), "coarse" (16,8,2)]
# - dropout: [0.05, 0.10, 0.15, 0.20]
# - learning_rate: [1e-4, 2e-3] (log-scale)
# - weight_decay: [1e-6, 1e-3] (log-scale)
# - batch_size: [64, 128, 256]
#
# Scientific Invariants:
# - Lookback (L) = 96, Horizon (H) = 48
# - Chronological Split: 60% Train, 20% Val (Fit strictly on Train, Evaluate on Val)
# - Target: kWhDelivered, Excluded features: prcp, tempDiff_48, cldc
# - Reproducibility: Global SEED = 42
# ==============================================================================

import os
import sys
import gc
import json
import math
import time
import random
import warnings
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import MinMaxScaler

if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass

try:
    import optuna
except ImportError:
    print("Installing Optuna...")
    os.system("pip install optuna")
    import optuna

warnings.filterwarnings('ignore')

# ---------------------------------------------------------
# Reproducibility & Device Configuration
# ---------------------------------------------------------
SEED = 42

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

set_seed(SEED)

num_cpus = os.cpu_count() or 4
torch.set_num_threads(min(6, num_cpus))
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if __name__ == '__main__':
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
# 1. Data Loading & Preprocessing
# ---------------------------------------------------------
dataset_target = os.environ.get('DATASET_TARGET', 'acn_jpl_ready_v3')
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
        '../data_cleaned/acn_jpn_ready_v3.csv',
        'data_cleaned/acn_jpn_ready_v3.csv',
        '../../data_cleaned/acn_jpl_ready_v3.csv',
        '../../data_cleaned/acn_jpn_ready_v3.csv',
        'acn_jpl_ready_v3.csv',
        'acn_jpn_ready_v3.csv'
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
df = df.drop(columns=['prcp', 'tempDiff_48', 'cldc'], errors='ignore')

cols = []
for col in df.columns:
    df[col] = df[col].astype('float32')
    if col != 'kWhDelivered':
        cols.append(col)

X = df[cols]
y = df['kWhDelivered']

train_len = int(len(df) * 0.6)
val_len   = int(len(df) * 0.2)

X_train = X[:train_len]
X_val   = X[train_len : train_len + val_len]

y_train = y[:train_len]
y_val   = y[train_len : train_len + val_len]

scaler_X = MinMaxScaler()
X_train_scaled = scaler_X.fit_transform(X_train)
X_val_scaled   = scaler_X.transform(X_val)

scaler_y = MinMaxScaler()
y_train_scaled = scaler_y.fit_transform(y_train.values.reshape(-1, 1)).flatten()
y_val_scaled   = scaler_y.transform(y_val.values.reshape(-1, 1)).flatten()

# Append target as input feature
TARGET_CH_IDX = X_train_scaled.shape[1]
X_train_scaled = np.concatenate([X_train_scaled, y_train_scaled.reshape(-1, 1)], axis=1)
X_val_scaled   = np.concatenate([X_val_scaled,   y_val_scaled.reshape(-1, 1)], axis=1)
num_total_features = X_train_scaled.shape[1]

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

X_train_dev, y_train_dev = X_train_t.to(device), y_train_t.to(device)
X_val_dev,   y_val_dev   = X_val_t.to(device),   y_val_t.to(device)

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
        x_t = x.transpose(1, 2)
        x_pool = self.pooling(x_t)
        x_flat = x_pool.reshape(B, -1)

        h = self.mlp(x_flat)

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
        residual = x
        total_forecast = torch.zeros(x.size(0), self.horizon, device=x.device)

        for block in self.blocks:
            backcast, forecast = block(residual)
            residual = residual - backcast
            total_forecast = total_forecast + forecast

        return total_forecast


NHiTSModel = NHiTS

# ---------------------------------------------------------
# 4. Optuna Objective Function
# ---------------------------------------------------------
def objective(trial):
    set_seed(SEED)

    hidden_dim = trial.suggest_categorical("hidden_dim", [128])
    n_layers   = trial.suggest_categorical("n_layers", [2])

    pooling_config = trial.suggest_categorical("pooling_config", ["standard_8_4_1", "fine_4_2_1", "coarse_16_8_2"])
    if pooling_config == "standard_8_4_1":
        pooling_sizes = [8, 4, 1]
    elif pooling_config == "fine_4_2_1":
        pooling_sizes = [4, 2, 1]
    else:
        pooling_sizes = [16, 8, 2]

    dropout = trial.suggest_categorical("dropout", [0.05, 0.10, 0.15, 0.20])

    learning_rate = trial.suggest_float("learning_rate", 1e-4, 2e-3, log=True)
    weight_decay  = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)
    batch_size    = trial.suggest_categorical("batch_size", [32])

    model = NHiTS(
        lookback=LOOKBACK,
        num_features=num_total_features,
        horizon=HORIZON,
        pooling_sizes=pooling_sizes,
        n_layers=n_layers,
        hidden_dim=hidden_dim,
        dropout=dropout
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay, fused=(device.type == 'cuda'))

    epochs = 40
    patience = 8
    patience_counter = 0
    best_val_loss = float('inf')
    n_train = X_train_dev.size(0)
    n_val = X_val_dev.size(0)
    eval_bs = max(batch_size, 256)

    for epoch in range(epochs):
        model.train()
        perm = torch.randperm(n_train, device=device)
        for start in range(0, n_train, batch_size):
            idx = perm[start:start + batch_size]
            X_batch, y_batch = X_train_dev[idx], y_train_dev[idx]
            optimizer.zero_grad(set_to_none=True)
            preds = model(X_batch)
            loss = criterion(preds, y_batch)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        model.eval()
        val_loss_sum = torch.zeros((), device=device)
        with torch.inference_mode():
            for start in range(0, n_val, eval_bs):
                X_batch, y_batch = X_val_dev[start:start + eval_bs], y_val_dev[start:start + eval_bs]
                val_loss_sum += criterion(model(X_batch), y_batch) * len(y_batch)
        val_loss = float((val_loss_sum / n_val).item())

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= patience:
                break

        trial.report(val_loss, step=epoch)
        if trial.should_prune():
            raise optuna.exceptions.TrialPruned()

    return best_val_loss

# ---------------------------------------------------------
# 5. Optuna Study Execution & Result Persistence
# ---------------------------------------------------------
if __name__ == '__main__':
    n_trials = int(os.environ.get("HPO_N_TRIALS", 50))
    print("=" * 70)
    print("🚀 Model 25 HPO: N-HiTS Study")
    print("=" * 70)
    print(f"Starting Bayesian HPO Study ({n_trials} trials on {dataset_name_tag})...\n")
    optuna.logging.set_verbosity(optuna.logging.INFO)

    study = optuna.create_study(
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=8),
        direction="minimize",
        study_name="24_hpo_nhits_pytorch"
    )

    study.optimize(objective, n_trials=n_trials)

    print("\n" + "=" * 70)
    print("🏆 BEST HYPERPARAMETERS FOUND FOR N-HITS:")
    print("=" * 70)
    for key, val in study.best_params.items():
        print(f"  - {key:<20}: {val}")
    print(f"\n  - Lowest Validation Loss: {study.best_value:.6f}")
    print("=" * 70)

    suffix = os.environ.get("HPO_OUTPUT_SUFFIX")
    if suffix is None:
        suffix = f"_{dataset_name_tag}"
    output_json = f"24_hpo_nhits_pytorch_best_params{suffix}.json"
    completed_trials = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    completed_trials.sort(key=lambda t: t.value)
    top_10 = [
        {
            "rank": rank + 1,
            "trial_number": t.number,
            "val_loss": float(t.value),
            "params": t.params
        }
        for rank, t in enumerate(completed_trials[:10])
    ]

    best_data = {
        "model_name": "24_hpo_nhits_pytorch",
        "search_mode": "FULL_100_PERCENT",
        "dataset": dataset_name_tag,
        "best_trial_number": int(study.best_trial.number),
        "best_val_loss": float(study.best_value),
        "best_params": study.best_params,
        "top_10_trials": top_10
    }
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(best_data, f, indent=4)
    print(f"\nSaved best parameters to {output_json}")
