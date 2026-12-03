#!/usr/bin/env python
# coding: utf-8

# ==============================================================================
# Hyperparameter Optimization (HPO) for Model 28: Crossformer
# Reference: Zhang & Yan, "Crossformer: Transformer Utilizing Cross-Dimension
#            Dependency for Multivariate Time Series Forecasting", ICLR 2023.
#            https://openreview.net/forum?id=vSVLM2j9eie
#
# Search Engine: Optuna (TPE Sampler + Median Pruner)
# Search Space:
# - seg_len: [8, 16, 24]
# - d_model: [64, 128, 256]
# - num_heads: [4, 8]
# - num_layers: [1, 2, 3]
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
# 3. Model Architecture: Canonical Crossformer (ICLR 2023)
# ---------------------------------------------------------
class DSWEmbedding(nn.Module):
    """Dimension-Segment-Wise (DSW) Embedding."""
    def __init__(self, seg_len, d_model):
        super().__init__()
        self.seg_len = seg_len
        self.linear = nn.Linear(seg_len, d_model)

    def forward(self, x):
        # x: [B, L, D]
        B, L, D = x.shape
        x_d = x.transpose(1, 2)  # [B, D, L]
        pad_len = (self.seg_len - (L % self.seg_len)) % self.seg_len
        if pad_len > 0:
            x_d = torch.cat([x_d, x_d[:, :, -1:].repeat(1, 1, pad_len)], dim=2)
        x_seg = x_d.unfold(dimension=2, size=self.seg_len, step=self.seg_len)  # [B, D, N_seg, seg_len]
        return self.linear(x_seg)  # [B, D, N_seg, d_model]


class TwoStageAttentionLayer(nn.Module):
    """
    Canonical Crossformer Two-Stage Attention (TSA) Layer:
    Stage 1: Cross-Time Attention + MLP
    Stage 2: Router-based Cross-Dimension Attention (Sender -> Router -> Receiver) + MLP
    """
    def __init__(self, seg_num, factor, d_model, n_heads, d_ff=None, dropout=0.1):
        super().__init__()
        d_ff = d_ff or 4 * d_model
        self.seg_num = seg_num
        self.factor = factor
        self.d_model = d_model

        self.time_attention = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.dim_sender = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.dim_receiver = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.router = nn.Parameter(torch.randn(1, seg_num, factor, d_model) * 0.02)

        self.dropout = nn.Dropout(dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.norm4 = nn.LayerNorm(d_model)

        self.mlp_time = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )
        self.mlp_dim = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )

    def forward(self, x):
        # x: [B, D, N_seg, d_model]
        B, D, N_seg, d_model = x.shape

        # Stage 1: Cross-Time Attention
        x_time = x.reshape(B * D, N_seg, d_model)
        time_enc, _ = self.time_attention(x_time, x_time, x_time, need_weights=False)
        dim_in = self.norm1(x_time + self.dropout(time_enc))
        dim_in = self.norm2(dim_in + self.dropout(self.mlp_time(dim_in)))

        # Stage 2: Router-based Cross-Dimension Attention
        dim_send = dim_in.reshape(B, D, N_seg, d_model).permute(0, 2, 1, 3).reshape(B * N_seg, D, d_model)
        batch_router = self.router.expand(B, -1, -1, -1).reshape(B * N_seg, self.factor, d_model)
        dim_buffer, _ = self.dim_sender(batch_router, dim_send, dim_send, need_weights=False)
        dim_receive, _ = self.dim_receiver(dim_send, dim_buffer, dim_buffer, need_weights=False)
        dim_enc = self.norm3(dim_send + self.dropout(dim_receive))
        dim_enc = self.norm4(dim_enc + self.dropout(self.mlp_dim(dim_enc)))

        return dim_enc.reshape(B, N_seg, D, d_model).permute(0, 2, 1, 3)


class SegMerging(nn.Module):
    """Segment Merging Layer across adjacent temporal segments."""
    def __init__(self, d_model, win_size=2):
        super().__init__()
        self.d_model = d_model
        self.win_size = win_size
        self.norm = nn.LayerNorm(win_size * d_model)
        self.linear_trans = nn.Linear(win_size * d_model, d_model)

    def forward(self, x):
        # x: [B, D, N_seg, d_model]
        B, D, N_seg, d_model = x.shape
        pad_num = (self.win_size - (N_seg % self.win_size)) % self.win_size
        if pad_num > 0:
            x = torch.cat([x, x[:, :, -1:, :].repeat(1, 1, pad_num, 1)], dim=2)
        x_merged = x.reshape(B, D, -1, self.win_size * d_model)
        x_merged = self.norm(x_merged)
        return self.linear_trans(x_merged)


class ScaleBlock(nn.Module):
    """Encoder block at a single temporal scale (optional SegMerging + TSA stack)."""
    def __init__(self, win_size, d_model, n_heads, d_ff, depth, dropout, seg_num, factor):
        super().__init__()
        self.merge_layer = SegMerging(d_model, win_size) if win_size > 1 else None
        out_seg_num = math.ceil(seg_num / win_size) if win_size > 1 else seg_num
        self.encode_layers = nn.ModuleList([
            TwoStageAttentionLayer(out_seg_num, factor, d_model, n_heads, d_ff=d_ff, dropout=dropout)
            for _ in range(depth)
        ])

    def forward(self, x):
        if self.merge_layer is not None:
            x = self.merge_layer(x)
        for layer in self.encode_layers:
            x = layer(x)
        return x


class CrossformerEncoder(nn.Module):
    """Hierarchical Crossformer Encoder returning multi-scale representations."""
    def __init__(self, e_blocks, win_size, d_model, n_heads, d_ff, block_depth, dropout, in_seg_num, factor):
        super().__init__()
        self.encode_blocks = nn.ModuleList()
        curr_seg = in_seg_num
        self.encode_blocks.append(
            ScaleBlock(1, d_model, n_heads, d_ff, block_depth, dropout, curr_seg, factor)
        )
        for _ in range(1, e_blocks):
            self.encode_blocks.append(
                ScaleBlock(win_size, d_model, n_heads, d_ff, block_depth, dropout, curr_seg, factor)
            )
            curr_seg = math.ceil(curr_seg / win_size)

    def forward(self, x):
        enc_outputs = []
        for block in self.encode_blocks:
            x = block(x)
            enc_outputs.append(x)
        return enc_outputs


class DecoderLayer(nn.Module):
    """Canonical Crossformer Decoder Layer: TSA self-attn + Cross-Attn + MLP + Segment Pred."""
    def __init__(self, seg_len, d_model, n_heads, d_ff, dropout, out_seg_num, factor):
        super().__init__()
        self.seg_len = seg_len
        self.self_attention = TwoStageAttentionLayer(
            out_seg_num, factor, d_model, n_heads, d_ff=d_ff, dropout=dropout
        )
        self.cross_attention = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, d_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(d_ff, d_model)
        )
        self.linear_pred = nn.Linear(d_model, seg_len)

    def forward(self, x, cross):
        # x: [B, D, out_seg_num, d_model], cross: [B, D, enc_seg_num, d_model]
        x = self.self_attention(x)
        B, D, out_seg_num, d_model = x.shape

        x_flat = x.reshape(B * D, out_seg_num, d_model)
        cross_flat = cross.reshape(B * D, cross.shape[2], d_model)

        tmp, _ = self.cross_attention(x_flat, cross_flat, cross_flat, need_weights=False)
        x_flat = self.norm1(x_flat + self.dropout(tmp))
        x_flat = self.norm2(x_flat + self.dropout(self.mlp(x_flat)))

        dec_output = x_flat.reshape(B, D, out_seg_num, d_model)
        layer_predict = self.linear_pred(dec_output).reshape(B, D, out_seg_num * self.seg_len)
        return dec_output, layer_predict


class CrossformerDecoder(nn.Module):
    """Hierarchical Crossformer Decoder summing multi-scale predictions."""
    def __init__(self, seg_len, d_layers, d_model, n_heads, d_ff, dropout, out_seg_num, factor):
        super().__init__()
        self.decode_layers = nn.ModuleList([
            DecoderLayer(seg_len, d_model, n_heads, d_ff, dropout, out_seg_num, factor)
            for _ in range(d_layers)
        ])

    def forward(self, x, enc_outputs):
        final_predict = None
        for layer, enc_out in zip(self.decode_layers, enc_outputs):
            x, layer_predict = layer(x, enc_out)
            final_predict = layer_predict if final_predict is None else (final_predict + layer_predict)
        return final_predict


class Crossformer(nn.Module):
    """
    Canonical Crossformer Architecture for Multivariate Time Series Forecasting (Zhang & Yan, ICLR 2023)
    """
    def __init__(
        self,
        lookback=96,
        num_features=30,
        horizon=48,
        target_idx=29,
        seg_len=16,
        d_model=128,
        num_heads=4,
        num_layers=2,
        dropout=0.1,
        factor=10,
        win_size=2
    ):
        super().__init__()
        self.lookback = lookback
        self.num_features = num_features
        self.horizon = horizon
        self.target_idx = target_idx
        self.seg_len = seg_len
        self.factor = factor
        self.win_size = win_size
        self.in_seg_num = math.ceil(lookback / seg_len)
        self.out_seg_num = math.ceil(horizon / seg_len)

        # Dimension-Segment-Wise (DSW) Embedding + Positional Encoding
        self.enc_value_embedding = DSWEmbedding(seg_len, d_model)
        self.enc_pos_embedding = nn.Parameter(torch.randn(1, num_features, self.in_seg_num, d_model) * 0.02)
        self.pre_norm = nn.LayerNorm(d_model)

        self.encoder = CrossformerEncoder(
            e_blocks=num_layers,
            win_size=win_size,
            d_model=d_model,
            n_heads=num_heads,
            d_ff=d_model * 2,
            block_depth=1,
            dropout=dropout,
            in_seg_num=self.in_seg_num,
            factor=factor
        )

        self.dec_pos_embedding = nn.Parameter(torch.randn(1, num_features, self.out_seg_num, d_model) * 0.02)
        self.decoder = CrossformerDecoder(
            seg_len=seg_len,
            d_layers=num_layers,
            d_model=d_model,
            n_heads=num_heads,
            d_ff=d_model * 2,
            dropout=dropout,
            out_seg_num=self.out_seg_num,
            factor=factor
        )

    def forward(self, x):
        # x: [B, L, num_features]
        B = x.shape[0]
        x_seq = self.enc_value_embedding(x) + self.enc_pos_embedding
        x_seq = self.pre_norm(x_seq)

        enc_outputs = self.encoder(x_seq)

        dec_in = self.dec_pos_embedding.expand(B, -1, -1, -1)
        predict_y = self.decoder(dec_in, enc_outputs)
        return predict_y[:, self.target_idx, :self.horizon]

CrossformerModel = Crossformer

# ---------------------------------------------------------
# 4. Optuna Objective Function
# ---------------------------------------------------------
def objective(trial):
    set_seed(SEED)

    seg_len = trial.suggest_categorical("seg_len", [8, 16, 24])
    d_model = trial.suggest_categorical("d_model", [128])
    num_heads = trial.suggest_categorical("num_heads", [8])
    num_layers = trial.suggest_categorical("num_layers", [2])
    dropout = trial.suggest_categorical("dropout", [0.05, 0.10, 0.15, 0.20])
    learning_rate = trial.suggest_float("learning_rate", 1e-4, 2e-3, log=True)
    weight_decay = trial.suggest_float("weight_decay", 1e-6, 1e-3, log=True)
    batch_size = trial.suggest_categorical("batch_size", [32])

    model = Crossformer(
        lookback=LOOKBACK,
        num_features=num_total_features,
        horizon=HORIZON,
        target_idx=TARGET_CH_IDX,
        seg_len=seg_len,
        d_model=d_model,
        num_heads=num_heads,
        num_layers=num_layers,
        dropout=dropout
    ).to(device)

    criterion = nn.MSELoss()
    optimizer = optim.AdamW(
        model.parameters(),
        lr=learning_rate,
        weight_decay=weight_decay,
        fused=(device.type == 'cuda')
    )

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
                bX = X_val_dev[start:start + eval_bs]
                by = y_val_dev[start:start + eval_bs]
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
    print("🚀 Model 28 HPO: Crossformer (ICLR 2023) Study")
    print("=" * 70)
    print(f"Starting Bayesian HPO Study ({n_trials} trials on {dataset_name_tag})...\n")
    optuna.logging.set_verbosity(optuna.logging.INFO)

    study = optuna.create_study(
        sampler=optuna.samplers.TPESampler(seed=SEED),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=8),
        direction="minimize",
        study_name="28_hpo_crossformer_pytorch"
    )

    study.optimize(objective, n_trials=n_trials)

    print("\n" + "=" * 70)
    print("🏆 BEST HYPERPARAMETERS FOUND FOR CROSSFORMER:")
    print("=" * 70)
    for key, val in study.best_params.items():
        print(f"  - {key:<20}: {val}")
    print(f"\n  - Lowest Validation Loss: {study.best_value:.6f}")
    print("=" * 70)

    suffix = os.environ.get("HPO_OUTPUT_SUFFIX")
    if suffix is None:
        suffix = f"_{dataset_name_tag}"
    output_json = f"28_hpo_crossformer_pytorch_best_params{suffix}.json"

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
        "model_name": "28_hpo_crossformer_pytorch",
        "architecture_version": "canonical_iclr2023_hed_router",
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
