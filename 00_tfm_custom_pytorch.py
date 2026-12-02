#!/usr/bin/env python
# coding: utf-8

# # 00_tfm_custom_pytorch.py
# Model 00 (Proposed): Inverted Variate-Centric Custom Transformer in PyTorch (L=96, H=48)
# Version: v9 (Multi-Scale Endogenous Front-End + Differentiable Non-Negative Gated Readout + Peak-Aware Composite Loss)
# Key Architectural Mechanisms:
# - Residual Multi-Scale Depthwise Temporal Front-End (k=3, 11, 25) on Endogenous Variates
# - Inverted Variate Tokenization: Each variate time series is projected into a d_model token
# - Endogenous-Exogenous Subspace Disentanglement: Dual input projection layers (endo_proj & exo_proj)
# - Adaptive Gated Residual Readout Head + Differentiable Non-Negative Softplus Output (0% negative kW)
# - Peak-Aware Composite Balanced Forecast Loss: Weighted MSE + Smooth L1 with mild peak/underprediction emphasis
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
# 3. Model Architecture (Inverted Variate-Centric Transformer with Dual-Context Head)
# ==============================================================================
class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization (Zhang & Sennrich, NeurIPS 2019; MLE Foundations Topic 150).
    Replaces standard LayerNorm to eliminate mean shift computation, stabilizing gradient propagation
    and preserving isometric scaling across residual connections:
    RMSNorm(x) = (x / RMS(x)) * gamma, where RMS(x) = sqrt(mean(x^2) + eps)
    """
    def __init__(self, d_model, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d_model))

    def forward(self, x):
        variance = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(variance + self.eps) * self.weight


class FastMHA(nn.Module):
    """
    Hardware-Accelerated Scaled Dot-Product Multi-Head Attention (FastMHA)
    (MLE Foundations Topic 151; FlashAttention & Online Softmax Math).
    Replaces standard un-fused MultiheadAttention with PyTorch native F.scaled_dot_product_attention.
    Executes directly in on-chip SRAM via fused FlashAttention-2 / cuDNN kernels on NVIDIA H100
    without materializing intermediate N x N attention matrices in high-bandwidth memory (HBM).
    Maintains independent Q, K, V linear projections to prevent Adam momentum coupling across orthogonal subspaces.
    """
    def __init__(self, embed_dim, num_heads, dropout=0.0):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        assert self.head_dim * num_heads == embed_dim, "embed_dim must be divisible by num_heads"

        self.q_proj = nn.Linear(embed_dim, embed_dim)
        self.k_proj = nn.Linear(embed_dim, embed_dim)
        self.v_proj = nn.Linear(embed_dim, embed_dim)
        self.out_proj = nn.Linear(embed_dim, embed_dim)
        self.dropout_p = dropout

    def forward(self, query, key, value, is_causal=False):
        B, Sq, _ = query.shape
        _, Sk, _ = key.shape

        q = self.q_proj(query).view(B, Sq, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(key).view(B, Sk, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(value).view(B, Sk, self.num_heads, self.head_dim).transpose(1, 2)

        drop_p = self.dropout_p if self.training else 0.0
        attn_out = F.scaled_dot_product_attention(q, k, v, dropout_p=drop_p, is_causal=is_causal)
        attn_out = attn_out.transpose(1, 2).reshape(B, Sq, self.embed_dim)
        return self.out_proj(attn_out)


class MultiScaleTemporalFrontEnd(nn.Module):
    """
    Lightweight Residual Multi-Scale Depthwise Temporal Front-End (v9 Upgrade).
    Applies shared odd-kernel 1D convolutions (k=3, 11, 25) along each endogenous
    variate's lookback sequence before linear variate projection, preserving the exact
    [d_model, lookback] shape of endo_proj.weight for EEO orthogonality.
    """
    def __init__(self, kernels=(3, 11, 25), init_scale=0.1):
        super().__init__()
        self.convs = nn.ModuleList([
            nn.Conv1d(1, 1, kernel_size=k, padding=k // 2)
            for k in kernels
        ])
        self.fuse = nn.Linear(len(kernels), 1)
        self.res_scale = nn.Parameter(torch.tensor(float(init_scale)))

    def forward(self, x_var):
        # x_var: [batch, num_vars, lookback]
        B, N, L = x_var.shape
        x_flat = x_var.reshape(B * N, 1, L)
        ms = torch.stack([conv(x_flat).squeeze(1) for conv in self.convs], dim=-1)  # [B*N, L, K]
        delta = F.gelu(self.fuse(ms)).squeeze(-1).reshape(B, N, L)
        return x_var + self.res_scale * delta


class AdaptiveGatedReadoutHead(nn.Module):
    """
    Adaptive Gated Residual Readout Head with Differentiable Non-Negative Output (v8/v9)

    Decouples the forecasting projection into dual pathways:
    1. Direct Target Pathway (Linear(d_model, horizon)):
       Directly maps the encoded target variate token to the 48-step forecast horizon.
    2. Contextual Auxiliary Pathway (MLP: Linear -> GELU -> Dropout -> Linear):
       Projects the global cross-variate mean token embedding to capture auxiliary
       exogenous interactions (ambient weather physics and temporal calendar context).
    3. Learnable Adaptive Step-Wise Gate (Sigmoid(Linear(d_model, horizon))):
       Initialized with bias = -2.0 (initial gate ~ 0.12) for conservative context injection.
    4. Differentiable Non-Negative Physics Constraint (v9 Upgrade):
       Applies F.softplus(..., beta=softplus_beta) so scaled outputs remain strictly >= 0.0,
       eliminating physically impossible negative EV charging load predictions.
    """
    def __init__(self, d_model, horizon, dropout_rate=0.1, non_negative=True, softplus_beta=10.0):
        super().__init__()
        self.non_negative = non_negative
        self.softplus_beta = float(softplus_beta)
        self.direct_proj = nn.Linear(d_model, horizon)
        self.context_mlp = nn.Sequential(
            nn.Linear(d_model, d_model),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(d_model, horizon)
        )
        self.gate_proj = nn.Linear(d_model, horizon)
        nn.init.constant_(self.gate_proj.bias, -2.0)
        nn.init.xavier_uniform_(self.gate_proj.weight, gain=0.01)

    def forward(self, target_token, global_context):
        # target_token: [batch, d_model]
        # global_context: [batch, d_model]
        direct_out = self.direct_proj(target_token)          # [batch, horizon]
        context_out = self.context_mlp(global_context)       # [batch, horizon]
        gate = torch.sigmoid(self.gate_proj(target_token))   # [batch, horizon]
        raw_out = direct_out + gate * context_out
        if self.non_negative:
            return F.softplus(raw_out, beta=self.softplus_beta)
        return raw_out


class InvertedCustomTransformer(nn.Module):
    """
    Model 00 Inverted Variate-Centric Transformer with EEO Disentangled Embedding,
    Multi-Scale Endogenous Front-End, and Multi-Head Cross-Variate Orthogonal Regularization (v9 Engine).
    """
    def __init__(self, lookback, num_features=None, num_variates=None, horizon=48, target_ch_idx=None,
                 d_model=64, num_heads=4, d_ff=256, num_layers=2, dropout_rate=0.1,
                 endo_indices=None, exo_indices=None,
                 use_multiscale_frontend=True, non_negative=True, softplus_beta=10.0):
        super().__init__()
        self.lookback = lookback
        self.num_variates = num_variates if num_variates is not None else num_features
        self.horizon = horizon
        self.target_ch_idx = target_ch_idx if target_ch_idx is not None else (self.num_variates - 1)
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.num_layers = num_layers
        self.endo_indices = endo_indices
        self.exo_indices = exo_indices
        self.use_multiscale_frontend = bool(use_multiscale_frontend)

        assert self.head_dim * num_heads == d_model, "d_model must be divisible by num_heads"

        if self.use_multiscale_frontend:
            self.ms_frontend = MultiScaleTemporalFrontEnd(kernels=(3, 11, 25), init_scale=0.1)

        # Disentangled EEO Variate Projections (guarded for no-weather datasets where exo_indices is empty)
        if endo_indices is not None and exo_indices is not None and len(exo_indices) > 0:
            self.use_disentangled_proj = True
            self.endo_proj = nn.Linear(lookback, d_model)
            self.exo_proj  = nn.Linear(lookback, d_model)
            self.register_buffer("endo_idx_buf", torch.as_tensor(endo_indices, dtype=torch.long))
            self.register_buffer("exo_idx_buf", torch.as_tensor(exo_indices, dtype=torch.long))
        else:
            self.use_disentangled_proj = False
            self.variate_proj = nn.Linear(lookback, d_model)

        self.register_buffer("eye_d_model", torch.eye(d_model).unsqueeze(0))
        self.register_buffer("eye_num_heads", torch.eye(num_heads).unsqueeze(0))

        self.drop_in = nn.Dropout(dropout_rate)

        # Cross-Variate Transformer Layers (Pre-LN with RMSNorm)
        self.enc_attn = nn.ModuleList([
            FastMHA(embed_dim=d_model, num_heads=num_heads, dropout=dropout_rate)
            for _ in range(num_layers)
        ])
        self.enc_norm1 = nn.ModuleList([RMSNorm(d_model) for _ in range(num_layers)])
        self.enc_ffn = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_ff),
                nn.GELU(),
                nn.Dropout(dropout_rate),
                nn.Linear(d_ff, d_model)
            ) for _ in range(num_layers)
        ])
        self.enc_norm2 = nn.ModuleList([RMSNorm(d_model) for _ in range(num_layers)])
        self.enc_final_norm = RMSNorm(d_model)
        self.drop_enc = nn.Dropout(dropout_rate)

        # Adaptive Gated Residual Readout Head (v8/v9)
        self.out_head = AdaptiveGatedReadoutHead(
            d_model, horizon, dropout_rate=dropout_rate,
            non_negative=non_negative, softplus_beta=softplus_beta
        )

        # Pre-cache attention layer references for zero-overhead vectorized penalty computation
        self.all_attn_layers = list(self.enc_attn)

    def forward(self, x):
        # x: [batch, lookback, num_variates]
        B = x.size(0)
        x_inv = x.transpose(1, 2)  # [batch, num_variates, lookback]

        # Disentangled EEO Variate Projection (+ optional Multi-Scale Endogenous Front-End)
        if self.use_disentangled_proj:
            tokens = torch.empty(B, self.num_variates, self.d_model, device=x.device, dtype=x.dtype)
            x_endo = x_inv[:, self.endo_idx_buf, :]
            if self.use_multiscale_frontend:
                x_endo = self.ms_frontend(x_endo)
            tokens[:, self.endo_idx_buf, :] = self.endo_proj(x_endo)
            tokens[:, self.exo_idx_buf, :]  = self.exo_proj(x_inv[:, self.exo_idx_buf, :])
        else:
            x_var = self.ms_frontend(x_inv) if self.use_multiscale_frontend else x_inv
            tokens = self.variate_proj(x_var)

        tokens = self.drop_in(tokens)

        # Cross-Variate Transformer Attention Layers
        for i in range(self.num_layers):
            normed = self.enc_norm1[i](tokens)
            attn_out = self.enc_attn[i](normed, normed, normed, is_causal=False)
            tokens = tokens + self.drop_enc(attn_out)

            normed = self.enc_norm2[i](tokens)
            ffn_out = self.enc_ffn[i](normed)
            tokens = tokens + self.drop_enc(ffn_out)

        tokens = self.enc_final_norm(tokens)

        # Adaptive Gated Residual Readout Head (Dual-Pathway)
        target_token = tokens[:, self.target_ch_idx, :]          # [batch, d_model]
        global_mean  = torch.mean(tokens, dim=1)                  # [batch, d_model]
        out = self.out_head(target_token, global_mean)            # [batch, horizon]
        return out

    def compute_vectorized_orthogonal_penalty(self, strength=1e-5, inter_head_strength=1e-5, eeo_strength=1e-5):
        """
        Vectorized Batched Orthogonal Regularization across Attention Subspaces
        and Disentangled EEO Feature Projection Subspaces.
        """
        if strength <= 0.0 and inter_head_strength <= 0.0 and eeo_strength <= 0.0:
            return torch.zeros((), device=self.eye_d_model.device)

        q_weights = [layer.q_proj.weight for layer in self.all_attn_layers]
        k_weights = [layer.k_proj.weight for layer in self.all_attn_layers]
        v_weights = [layer.v_proj.weight for layer in self.all_attn_layers]
        out_weights = [layer.out_proj.weight for layer in self.all_attn_layers]

        stacked_qk = torch.stack(q_weights + k_weights, dim=0)        # [2 * num_layers, d_model, d_model]
        stacked_v_out = torch.stack(v_weights + out_weights, dim=0)   # [2 * num_layers, d_model, d_model]
        all_weights = torch.cat([stacked_qk, stacked_v_out], dim=0)   # [4 * num_layers, d_model, d_model]

        penalty = torch.zeros((), device=all_weights.device)

        # 1. Batched Intra-Matrix Isometry (across all Q, K, V, Out weight matrices)
        if strength > 0.0:
            wt_w = torch.bmm(all_weights.transpose(1, 2), all_weights)
            penalty = penalty + strength * torch.sum((wt_w - self.eye_d_model) ** 2)

        # 2. Batched Inter-Head Diversity (across Q and K matrices)
        num_qk = stacked_qk.size(0)
        if inter_head_strength > 0.0 and self.num_heads > 1:
            w_heads_flat = stacked_qk.view(num_qk, self.num_heads, -1)
            head_norms = torch.norm(w_heads_flat, dim=-1, keepdim=True) + 1e-8
            norm_gram = torch.bmm(w_heads_flat, w_heads_flat.transpose(1, 2)) / (head_norms * head_norms.transpose(1, 2))
            off_diag = norm_gram - self.eye_num_heads
            inter_loss = torch.sum(off_diag ** 2) / (self.num_heads * (self.num_heads - 1))
            penalty = penalty + inter_head_strength * inter_loss

        # 3. Batched EEO Cross-Subspace Orthogonality (Endogenous vs Exogenous Projection Weights)
        if eeo_strength > 0.0 and self.use_disentangled_proj:
            w_endo = F.normalize(self.endo_proj.weight, p=2, dim=-1)  # [d_model, lookback]
            w_exo  = F.normalize(self.exo_proj.weight, p=2, dim=-1)   # [d_model, lookback]
            cross_cos = torch.mm(w_endo, w_exo.t())                   # [d_model, d_model]
            eeo_loss = torch.sum(cross_cos ** 2) / (self.d_model * self.d_model)
            penalty = penalty + eeo_strength * eeo_loss

        return penalty


def make_adam_optimizer(params, lr, weight_decay, dev):
    if dev.type == 'cuda':
        try:
            return optim.Adam(params, lr=lr, weight_decay=weight_decay, fused=True)
        except Exception:
            pass
    return optim.Adam(params, lr=lr, weight_decay=weight_decay)


# Alias for backward compatibility
EncoderDecoderTransformer = InvertedCustomTransformer


# ==============================================================================
# 4. Custom Feature: Loss Function & Orthogonal Regularization Helpers (v9)
# ==============================================================================
def compute_peak_aware_composite_loss(pred, target, alpha=0.5, beta=0.05,
                                      peak_threshold_scaled=None, peak_weight=0.25, under_asym=0.25):
    """
    Peak-Aware Composite Balanced Forecast Loss (v9 Upgrade)
    Balances L2 (MSE) for extreme surge variance control and Smooth L1 for median MAE precision,
    with mild emphasis on top-20% peak events and under-prediction risk.
    """
    base = alpha * (pred - target) ** 2 + (1.0 - alpha) * F.smooth_l1_loss(pred, target, beta=beta, reduction='none')
    if peak_threshold_scaled is not None and peak_weight > 0.0:
        is_peak = (target >= peak_threshold_scaled).float()
        is_under = (pred < target).float()
        w = 1.0 + peak_weight * is_peak * (1.0 + under_asym * is_under)
        return (w * base).mean()
    return base.mean()


def compute_composite_forecast_loss(pred, target, alpha=0.5, beta=0.05):
    """Backward-compatible unweighted composite forecast loss helper."""
    return compute_peak_aware_composite_loss(pred, target, alpha=alpha, beta=beta, peak_threshold_scaled=None, peak_weight=0.0)


def get_orthogonal_reg_multiplier(epoch, max_epochs, warmup_ratio=0.25, min_ratio=0.1):
    """
    Dynamic Cosine Annealing Multiplier for Orthogonal Regularization (v8 Upgrade)
    Phase 1 (Epochs 1 to warmup): Multiplier = 1.0 (Full isometric penalty).
    Phase 2 (Epochs warmup to max_epochs): Cosine decay down to min_ratio.
    Smoothly relaxes algebraic constraints during late-stage fine-tuning.
    """
    warmup_epochs = int(max_epochs * warmup_ratio)
    if epoch <= warmup_epochs:
        return 1.0
    progress = (epoch - warmup_epochs) / max(1, max_epochs - warmup_epochs)
    cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
    return min_ratio + (1.0 - min_ratio) * cosine_decay


def compute_orthogonal_penalty(model, strength=1e-5, inter_head_strength=1e-5, eeo_strength=1e-5, num_heads=8):
    if hasattr(model, 'compute_vectorized_orthogonal_penalty'):
        return model.compute_vectorized_orthogonal_penalty(strength, inter_head_strength, eeo_strength)
    return torch.tensor(0.0, device=device)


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

# v9 Architectural & Loss Controls (env-overridable for clean v9a/v9b/v9c HPC ablations)
USE_MULTISCALE_FRONTEND = os.environ.get('V9_USE_MULTISCALE', '1') == '1'
NON_NEGATIVE_HEAD       = os.environ.get('V9_NON_NEGATIVE', '1') == '1'
SOFTPLUS_BETA           = float(os.environ.get('V9_SOFTPLUS_BETA', _DEFAULT_SOFTPLUS_BETA))
LOSS_ALPHA              = float(os.environ.get('V9_LOSS_ALPHA', _DEFAULT_LOSS_ALPHA))
PEAK_WEIGHT             = float(os.environ.get('V9_PEAK_WEIGHT', _DEFAULT_PEAK_WEIGHT))
UNDER_ASYM              = float(os.environ.get('V9_UNDER_ASYM', _DEFAULT_UNDER_ASYM))

dataset_suffix = "_caltech" if "caltech" in dataset_name_tag.lower() else "_jpl"
output_json_filename = "00_tfm_custom_pytorch_results.json"
output_json_dataset_filename = f"00_tfm_custom_pytorch{dataset_suffix}_results.json"
output_pt_filename = "00_tfm_custom_pytorch_best.pt"
output_pt_dataset_filename = f"00_tfm_custom_pytorch{dataset_suffix}_best.pt"
output_npz_filename = "00_tfm_custom_pytorch_predictions.npz"
output_npz_dataset_filename = f"00_tfm_custom_pytorch{dataset_suffix}_predictions.npz"

results_data = {
    "model_name": "00_tfm_custom_pytorch",
    "architecture_paradigm": "inverted_variate_centric_transformer",
    "base_model": "07_tfm_itfm_pytorch",
    "version": "v9_multiscale_nonneg_peak",
    "active_custom_features": [
        "residual_multiscale_temporal_frontend",
        "inverted_variate_tokenization",
        "disentangled_eeo_variate_projections",
        "pre_ln_rmsnorm_backbone",
        "fast_sdpa_fused_attention",
        "independent_qkv_subspace_projections",
        "vectorized_batched_orthogonal_regularization",
        "adaptive_gated_residual_readout_head",
        "differentiable_nonneg_softplus_head",
        "peak_aware_composite_forecast_loss",
        "dynamic_cosine_annealed_orthogonal_regularization",
        "zero_copy_gpu_resident_tensors"
    ],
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
        endo_indices=endo_indices,
        exo_indices=exo_indices,
        use_multiscale_frontend=USE_MULTISCALE_FRONTEND,
        non_negative=NON_NEGATIVE_HEAD,
        softplus_beta=SOFTPLUS_BETA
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
                under_asym=UNDER_ASYM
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
                loss = compute_composite_forecast_loss(out, batch_y, alpha=0.5, beta=0.05)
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
    "non_negative_head": NON_NEGATIVE_HEAD,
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
