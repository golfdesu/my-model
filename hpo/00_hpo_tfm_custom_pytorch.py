import os
import sys
import gc
import json
import math
import time
import subprocess
import warnings
import numpy as np

if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import MinMaxScaler

try:
    import optuna
except ImportError:
    print("Installing Optuna...")
    os.system("pip install optuna")
    import optuna

warnings.filterwarnings('ignore')

# Reproducibility
import random
SEED = 42

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    if 'torch' in sys.modules:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

set_seed(SEED)

# CPU Multithreading Speed Optimization
num_cpus = os.cpu_count() or 4
torch.set_num_threads(min(16, num_cpus))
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

# ==============================================================================
# 1. Dataset Loading & Preprocessing (Paper Invariants: Caltech with Weather)
# ==============================================================================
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
df = df.sort_index()  # Enforce chronological order before time-based split
df = df.drop(columns=['prcp', 'tempDiff_48', 'cldc'], errors='ignore')

cols = [c for c in df.columns if c != 'kWhDelivered']
for col in df.columns:
    df[col] = df[col].astype('float32')

X = df[cols]
y = df['kWhDelivered']

# Train/Val Split (60% Train, 20% Val; Test split untouched during HPO)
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

# Inverted Transformer Tokenization: Target appended as final variate token
TARGET_CH_IDX = X_train_scaled.shape[1]
X_train_scaled = np.concatenate([X_train_scaled, y_train_scaled.reshape(-1, 1)], axis=1)
X_val_scaled   = np.concatenate([X_val_scaled,   y_val_scaled.reshape(-1, 1)], axis=1)
NUM_VARIATES   = X_train_scaled.shape[1]

# EEO Subspace Partitions
exo_col_names = ['temp', 'rhum', 'wspd', 'pres', 'apparent_temp', 'tempMean_48']
exo_indices = [i for i, c in enumerate(cols) if c in exo_col_names]
endo_indices = [i for i, c in enumerate(cols) if c not in exo_col_names] + [TARGET_CH_IDX]

# Peak Load Threshold in MinMax-scaled space (strictly from TRAIN — zero leakage)
peak_threshold_scaled = float(np.percentile(y_train_scaled, 80))

LOOKBACK = 96
HORIZON  = 48

def create_windowed_tensors(X_data, y_data, lookback, horizon):
    X_win = np.lib.stride_tricks.sliding_window_view(X_data[:-horizon], window_shape=lookback, axis=0).transpose(0, 2, 1)
    y_win = np.lib.stride_tricks.sliding_window_view(y_data[lookback:], window_shape=horizon, axis=0)
    X_t = torch.from_numpy(np.ascontiguousarray(X_win, dtype=np.float32))
    y_t = torch.from_numpy(np.ascontiguousarray(y_win, dtype=np.float32))
    return X_t, y_t

print("Pre-building sequence tensors & pre-loading to compute device...")
X_train_t, y_train_t = create_windowed_tensors(X_train_scaled, y_train_scaled, LOOKBACK, HORIZON)
X_val_t,   y_val_t   = create_windowed_tensors(X_val_scaled,   y_val_scaled,   LOOKBACK, HORIZON)

X_train_dev = X_train_t.to(device)
y_train_dev = y_train_t.to(device)
X_val_dev   = X_val_t.to(device)
y_val_dev   = y_val_t.to(device)
n_train = X_train_dev.size(0)
n_val   = X_val_dev.size(0)

print(f"Dataset Loaded: {data_path} | Train Sequences: {n_train}, Val Sequences: {n_val} (Device: {device})")
print(f"Variates: {NUM_VARIATES} (Endogenous: {len(endo_indices)}, Exogenous: {len(exo_indices)})")

# ==============================================================================
# 2. Architectural Components (Shared Single Source of Truth: architectures.model00_v10)
# ==============================================================================
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from architectures.model00_v10 import (
    RMSNorm,
    FastMHA,
    MultiScaleTemporalFrontEnd,
    AdaptiveGatedReadoutHead,
    ZeroInflatedGatedHead,
    InvertedCustomTransformer,
    make_adam_optimizer,
    compute_peak_aware_composite_loss,
    get_orthogonal_reg_multiplier,
)


# ==============================================================================
# 3. Full Search Optuna Objective Function (Model 00 v10)
# ==============================================================================
def objective(trial):
    # Architecture Search (Locked for capacity parity across benchmarks)
    d_model      = trial.suggest_categorical('d_model', [128])
    num_heads    = trial.suggest_categorical('num_heads', [8])
    d_ff_mult    = trial.suggest_categorical('d_ff_mult', [4])
    d_ff         = d_model * d_ff_mult
    num_layers   = trial.suggest_categorical('num_layers', [2])
    dropout_rate = trial.suggest_float('dropout_rate', 0.05, 0.25, step=0.05)

    # Optimization Hyperparameters
    learning_rate = trial.suggest_float('learning_rate', 1e-4, 3e-3, log=True)
    weight_decay  = trial.suggest_float('weight_decay', 1e-6, 1e-3, log=True)
    batch_size    = trial.suggest_categorical('batch_size', [32])

    # Orthogonal Regularization Weights (Thesis Custom Mechanisms)
    attn_orthogonal_reg       = trial.suggest_float('attn_orthogonal_reg', 1e-6, 1e-2, log=True)
    inter_head_orthogonal_reg = trial.suggest_float('inter_head_orthogonal_reg', 1e-6, 1e-3, log=True)
    eeo_orthogonal_reg        = trial.suggest_float('eeo_orthogonal_reg', 1e-5, 1e-2, log=True)

    # v10 Loss & Physics Head Hyperparameters
    loss_alpha    = trial.suggest_float('loss_alpha', 0.20, 0.70, step=0.05)
    peak_weight   = trial.suggest_categorical('peak_weight', [0.0, 0.15, 0.30])
    under_asym    = trial.suggest_float('under_asym', 0.0, 0.3, step=0.1)
    softplus_beta = trial.suggest_categorical('softplus_beta', [5.0, 10.0, 15.0, 20.0])

    model = InvertedCustomTransformer(
        lookback=LOOKBACK,
        num_variates=NUM_VARIATES,
        horizon=HORIZON,
        target_ch_idx=TARGET_CH_IDX,
        d_model=d_model,
        num_heads=num_heads,
        d_ff=d_ff,
        num_layers=num_layers,
        dropout_rate=dropout_rate,
        endo_indices=endo_indices,
        exo_indices=exo_indices,
        use_multiscale_frontend=False,
        use_zero_inflated=True,
        non_negative=True,
        softplus_beta=softplus_beta
    ).to(device)

    optimizer = make_adam_optimizer(model.parameters(), lr=learning_rate, weight_decay=weight_decay, dev=device)

    epochs = 30
    patience = 10
    patience_counter = 0
    best_val_loss = float('inf')
    n_batches_train = n_train // batch_size
    eval_batch_size = 1024

    for epoch in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n_train, device=device)
        reg_mult = get_orthogonal_reg_multiplier(epoch, epochs, warmup_ratio=0.25, min_ratio=0.1)
        for b_i in range(n_batches_train):
            idx = perm[b_i * batch_size : (b_i + 1) * batch_size]
            b_X = X_train_dev[idx]
            b_y = y_train_dev[idx]

            optimizer.zero_grad(set_to_none=True)
            out = model(b_X)
            forecast_loss = compute_peak_aware_composite_loss(
                out, b_y,
                alpha=loss_alpha,
                beta=0.05,
                peak_threshold_scaled=peak_threshold_scaled,
                peak_weight=peak_weight,
                under_asym=under_asym
            )
            ortho_loss = model.compute_vectorized_orthogonal_penalty(
                strength=attn_orthogonal_reg * reg_mult,
                inter_head_strength=inter_head_orthogonal_reg * reg_mult,
                eeo_strength=eeo_orthogonal_reg * reg_mult
            )
            loss = forecast_loss + ortho_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        # Fixed unweighted validation objective for fair trial comparison & pruning
        model.eval()
        val_loss_acc = torch.zeros((), device=device)
        with torch.inference_mode():
            for v_i in range(0, n_val, eval_batch_size):
                b_X = X_val_dev[v_i : v_i + eval_batch_size]
                b_y = y_val_dev[v_i : v_i + eval_batch_size]
                v_loss = compute_peak_aware_composite_loss(
                    model(b_X), b_y,
                    alpha=0.5,
                    beta=0.05,
                    peak_threshold_scaled=None,
                    peak_weight=0.0
                )
                val_loss_acc += v_loss.detach() * b_X.size(0)
        val_loss = float(val_loss_acc.item() / n_val)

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


# ==============================================================================
# 4. Main Optuna Execution Loop
# ==============================================================================
if __name__ == '__main__':
    HPO_N_TRIALS = int(os.environ.get('HPO_N_TRIALS', '50'))
    print("=" * 65)
    print(f"🚀 Model 00 v9 Inverted Custom Transformer FULL HPO ({dataset_name_tag})")
    print("=" * 65)
    print(f"Dataset   : {data_path} (Target: {dataset_name_tag})")
    print(f"Trials    : {HPO_N_TRIALS} Trials (Full Search Space on 100% Chronological Splits)")
    print("Pruner    : MedianPruner (Startup=10, Warmup=10)\n")
    optuna.logging.set_verbosity(optuna.logging.INFO)

    study = optuna.create_study(
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=10, n_warmup_steps=10),
        direction="minimize",
        study_name=f"00_hpo_tfm_custom_pytorch_v9_{dataset_name_tag}"
    )

    study.optimize(objective, n_trials=HPO_N_TRIALS)

    print("\n" + "=" * 65)
    print("🏆 BEST HYPERPARAMETERS FOUND (FULL SEARCH):")
    print("=" * 65)
    for key, val in study.best_params.items():
        print(f"  - {key:<30}: {val}")
    print(f"\n  - Lowest Validation Loss: {study.best_value:.6f}")
    print("=" * 65)

    # Save best parameters strictly to root (.) per HPC invariant
    output_json = "00_hpo_tfm_custom_pytorch_best_params.json"
    output_json_dataset = f"00_hpo_tfm_custom_pytorch_best_params_{dataset_name_tag}.json"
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
        "model_name": "00_hpo_tfm_custom_pytorch",
        "version": "v10_structural_eeo_zi_nonneg",
        "search_mode": "FULL_100_PERCENT",
        "dataset": dataset_name_tag,
        "architecture_paradigm": "inverted_variate_centric_transformer",
        "base_model": "07_hpo_itfm_pytorch",
        "best_val_loss": float(study.best_value),
        "best_params": study.best_params,
        "top_10_trials": top_10
    }

    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(best_data, f, indent=4)
    with open(output_json_dataset, "w", encoding="utf-8") as f:
        json.dump(best_data, f, indent=4)
    print(f"\nSaved best parameters strictly to root: {output_json} & {output_json_dataset}")
