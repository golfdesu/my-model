#!/usr/bin/env python
# coding: utf-8

# ==============================================================================
# Hyperparameter Optimization (HPO) for Model 27: ModernTCN
# Reference: Dong et al., "ModernTCN: A Modern Pure Convolution Structure for
#            General Time Series Analysis", ICLR 2024.
#            https://arxiv.org/abs/2401.07724
#
# Search Engine: Optuna (TPE Sampler + Median Pruner)
# Search Space:
# - d_model: [64, 128, 256]
# - kernel_size: [13, 25, 49]
# - num_layers: [2, 3, 4]
# - ffn_mult: [2, 4]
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

TARGET_CH_IDX = X_train_scaled.shape[1]
X_train_scaled = np.concatenate([X_train_scaled, y_train_scaled.reshape(-1, 1)], axis=1)
X_val_scaled   = np.concatenate([X_val_scaled,   y_val_scaled.reshape(-1, 1)], axis=1)
num_total_features = X_train_scaled.shape[1]

# ---------------------------------------------------------
# 2. Windowing Function
# ---------------------------------------------------------
def create_windowed_tensors(X_data, y_data, lookback=96, horizon=48):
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
# 3. Model Architecture: ModernTCN (Dong et al., ICLR 2024 Spotlight)
# ---------------------------------------------------------
class RevIN(nn.Module):
    """
    Reversible Instance Normalization (Kim et al., ICLR 2022)
    """
    def __init__(self, num_features: int, eps=1e-5, affine=True):
        super().__init__()
        self.num_features = num_features
        self.eps = eps
        self.affine = affine
        if self.affine:
            self.affine_weight = nn.Parameter(torch.ones(num_features))
            self.affine_bias = nn.Parameter(torch.zeros(num_features))

    def forward(self, x, mode: str):
        if mode == 'norm':
            self.mean = torch.mean(x, dim=1, keepdim=True).detach()
            self.stdev = torch.sqrt(torch.var(x, dim=1, keepdim=True, unbiased=False) + self.eps).detach()
            x = x - self.mean
            x = x / self.stdev
            if self.affine:
                x = x * self.affine_weight + self.affine_bias
            return x
        elif mode == 'denorm':
            if self.affine:
                x = (x - self.affine_bias) / (self.affine_weight + self.eps * self.eps)
            x = x * self.stdev
            x = x + self.mean
            return x


class ModernTCNBlock(nn.Module):
    """
    Authentic ModernTCN Block (Dong et al., ICLR 2024 Spotlight: luodhhh/ModernTCN)
    - Large-kernel Depthwise Conv across patch dimension N
    - Decoupled ConvFFN1 (within variables / cross-feature)
    - Decoupled ConvFFN2 (across variables / cross-channel)
    """
    def __init__(self, n_vars, d_model, kernel_size=25, ffn_ratio=2, dropout=0.1):
        super().__init__()
        self.n_vars = n_vars
        self.d_model = d_model

        # 1. Large-kernel Depthwise Conv along patch axis N
        self.dw = nn.Conv1d(
            in_channels=n_vars * d_model,
            out_channels=n_vars * d_model,
            kernel_size=kernel_size,
            stride=1,
            padding=kernel_size // 2,
            groups=n_vars * d_model
        )
        self.norm = nn.BatchNorm1d(d_model)

        d_ff = d_model * ffn_ratio
        # 2. Decoupled ConvFFN1 (within variables / cross-feature)
        self.ffn1pw1 = nn.Conv1d(n_vars * d_model, n_vars * d_ff, kernel_size=1, groups=n_vars)
        self.ffn1act = nn.GELU()
        self.ffn1pw2 = nn.Conv1d(n_vars * d_ff, n_vars * d_model, kernel_size=1, groups=n_vars)
        self.ffn1drop1 = nn.Dropout(dropout)
        self.ffn1drop2 = nn.Dropout(dropout)

        # 3. Decoupled ConvFFN2 (across variables / cross-channel)
        self.ffn2pw1 = nn.Conv1d(n_vars * d_model, n_vars * d_ff, kernel_size=1, groups=d_model)
        self.ffn2act = nn.GELU()
        self.ffn2pw2 = nn.Conv1d(n_vars * d_ff, n_vars * d_model, kernel_size=1, groups=d_model)
        self.ffn2drop1 = nn.Dropout(dropout)
        self.ffn2drop2 = nn.Dropout(dropout)

    def forward(self, x):
        # x: [B, M, D, N]
        res = x
        B, M, D, N = x.shape

        # Large-kernel DWConv
        x = x.reshape(B, M * D, N)
        x = self.dw(x)

        # Normalization over feature dimension D
        x = x.reshape(B * M, D, N)
        x = self.norm(x)
        x = x.reshape(B, M * D, N)

        # Decoupled ConvFFN1 (within variable)
        x = self.ffn1drop1(self.ffn1pw1(x))
        x = self.ffn1act(x)
        x = self.ffn1drop2(self.ffn1pw2(x))
        x = x.reshape(B, M, D, N)

        # Decoupled ConvFFN2 (across variables)
        x = x.permute(0, 2, 1, 3) # [B, D, M, N]
        x = x.reshape(B, D * M, N)
        x = self.ffn2drop1(self.ffn2pw1(x))
        x = self.ffn2act(x)
        x = self.ffn2drop2(self.ffn2pw2(x))
        x = x.reshape(B, D, M, N)
        x = x.permute(0, 2, 1, 3) # [B, M, D, N]

        return res + x


class ModernTCN(nn.Module):
    """
    ModernTCN Architecture for General Time Series Forecasting (Dong et al., ICLR 2024 Spotlight)
    """
    def __init__(
        self,
        lookback=96,
        num_features=30,
        horizon=48,
        target_idx=29,
        patch_size=8,
        patch_stride=4,
        d_model=64,
        kernel_size=25,
        num_layers=2,
        ffn_ratio=2,
        dropout=0.1
    ):
        super().__init__()
        self.lookback = lookback
        self.num_features = num_features
        self.horizon = horizon
        self.target_idx = target_idx
        self.patch_size = patch_size
        self.patch_stride = patch_stride

        # 1. Reversible Instance Normalization
        self.revin = RevIN(num_features, affine=True)

        # 2. Patching Stem: Conv1d(1, d_model) per variable
        self.stem = nn.Sequential(
            nn.Conv1d(1, d_model, kernel_size=patch_size, stride=patch_stride),
            nn.BatchNorm1d(d_model)
        )
        self.patch_num = (lookback - patch_size) // patch_stride + 1

        # 3. Stacked ModernTCN Blocks
        self.blocks = nn.ModuleList([
            ModernTCNBlock(
                n_vars=num_features,
                d_model=d_model,
                kernel_size=kernel_size,
                ffn_ratio=ffn_ratio,
                dropout=dropout
            )
            for _ in range(num_layers)
        ])

        # 4. Readout Head on target variable
        self.head = nn.Sequential(
            nn.Flatten(start_dim=-2),
            nn.Linear(d_model * self.patch_num, horizon),
            nn.Dropout(dropout)
        )

    def forward(self, x):
        # x: [B, L, M]
        # 1. RevIN normalization
        x = self.revin(x, 'norm')

        B, L, M = x.shape
        # 2. Patching Stem
        x_in = x.transpose(1, 2).reshape(B * M, 1, L)
        tokens = self.stem(x_in)
        tokens = tokens.reshape(B, M, -1, self.patch_num) # [B, M, d_model, N]

        # 3. ModernTCN Blocks
        h = tokens
        for block in self.blocks:
            h = block(h)

        # 4. Target variable readout
        h_target = h[:, self.target_idx, :, :]
        out = self.head(h_target)

        # 5. RevIN de-normalization on target variable
        target_mean = self.revin.mean[:, :, self.target_idx]
        target_stdev = self.revin.stdev[:, :, self.target_idx]
        if self.revin.affine:
            out = (out - self.revin.affine_bias[self.target_idx]) / (self.revin.affine_weight[self.target_idx] + 1e-5)
        out = out * target_stdev + target_mean

        return out

ModernTCNModel = ModernTCN

# ---------------------------------------------------------
# 4. Optuna Objective Function
# ---------------------------------------------------------
def objective(trial):
    set_seed(SEED)

    d_model = trial.suggest_categorical("d_model", [128])
    kernel_size = trial.suggest_categorical("kernel_size", [13, 25, 49])
    num_layers = trial.suggest_categorical("num_layers", [2])
    ffn_ratio = trial.suggest_categorical("ffn_ratio", [1, 2])
    dropout = trial.suggest_categorical("dropout", [0.05, 0.10, 0.15, 0.20])
    learning_rate = trial.suggest_float("learning_rate", 1e-4, 2e-3, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)
    batch_size = trial.suggest_categorical("batch_size", [32])

    model = ModernTCN(
        lookback=LOOKBACK,
        num_features=num_total_features,
        horizon=HORIZON,
        target_idx=TARGET_CH_IDX,
        patch_size=8,
        patch_stride=4,
        d_model=d_model,
        kernel_size=kernel_size,
        num_layers=num_layers,
        ffn_ratio=ffn_ratio,
        dropout=dropout
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay, fused=(device.type == 'cuda'))

    epochs = 30
    patience = 10
    best_val_loss = float('inf')
    patience_counter = 0
    n_train = X_train_dev.size(0)
    n_val = X_val_dev.size(0)
    eval_bs = max(batch_size, 256)

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=device)
        for start in range(0, n_train, batch_size):
            idx = perm[start:start + batch_size]
            bX, by = X_train_dev[idx], y_train_dev[idx]
            optimizer.zero_grad(set_to_none=True)
            preds = model(bX)
            loss = criterion(preds, by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        model.eval()
        val_loss_sum = torch.zeros((), device=device)
        with torch.inference_mode():
            for start in range(0, n_val, eval_bs):
                bX, by = X_val_dev[start:start + eval_bs], y_val_dev[start:start + eval_bs]
                val_loss_sum += criterion(model(bX), by) * bX.size(0)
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
    print("🚀 Model 27 HPO: ModernTCN (ICLR 2024) Study")
    print("=" * 70)
    print(f"Starting Bayesian HPO Study ({n_trials} trials on {dataset_name_tag})...\n")
    optuna.logging.set_verbosity(optuna.logging.INFO)

    study = optuna.create_study(
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=8),
        direction="minimize",
        study_name="27_hpo_moderntcn_pytorch"
    )

    study.optimize(objective, n_trials=n_trials)

    print("\n" + "=" * 70)
    print("🏆 BEST HYPERPARAMETERS FOUND FOR MODERNTCN:")
    print("=" * 70)
    for key, val in study.best_params.items():
        print(f"  - {key:<20}: {val}")
    print(f"\n  - Lowest Validation Loss: {study.best_value:.6f}")
    print("=" * 70)

    suffix = os.environ.get("HPO_OUTPUT_SUFFIX")
    if suffix is None:
        suffix = f"_{dataset_name_tag}"
    output_json = f"27_hpo_moderntcn_pytorch_best_params{suffix}.json"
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
        "model_name": "27_hpo_moderntcn_pytorch",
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
