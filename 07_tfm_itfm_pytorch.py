import json
#!/usr/bin/env python
# coding: utf-8

# iTransformer (Liu et al., ICLR 2024 Spotlight)
# Key innovation: Inverts temporal and variate dimensions.
# - Standard Transformer: attention over time steps (tokens = time steps)
# - iTransformer: attention over variates/features (tokens = each feature's full time series)
# This captures multivariate correlations directly.
# Especially suited for datasets with many informative features (our dataset: 30 features).

import sys
import os
if hasattr(sys.stdout, 'reconfigure'):
    try:
        sys.stdout.reconfigure(encoding='utf-8')
    except Exception:
        pass
import gc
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
# 1. Data Loading & Preprocessing
# ---------------------------------------------------------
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

# iTransformer (paper, ICLR 2024): each variate is a token and the shared head forecasts
# EVERY variate's own future; the target's forecast is read from the target variate token.
# The target series must therefore be one of the input variates -> append scaled y.
TARGET_CH_IDX = X_train_scaled.shape[1]  # index of the appended target variate
X_train_scaled = np.concatenate([X_train_scaled, y_train_scaled.reshape(-1, 1)], axis=1)
X_val_scaled   = np.concatenate([X_val_scaled,   y_val_scaled.reshape(-1, 1)], axis=1)
X_test_scaled  = np.concatenate([X_test_scaled,  y_test_scaled.reshape(-1, 1)], axis=1)
print(f"Target variate appended at index {TARGET_CH_IDX} (total variates: {X_train_scaled.shape[1]})")

peak_threshold_kw = float(np.percentile(df['kWhDelivered'].iloc[:train_len], 80))
print(f"Peak Load Threshold (Top 20% of TRAIN): {peak_threshold_kw:.4f} kW")

# ---------------------------------------------------------
# 2. Helpers
# ---------------------------------------------------------
def create_windowed_tensors(X_data, y_data, lookback, horizon):
    X_seq, y_seq = [], []
    for i in range(len(X_data) - lookback - horizon + 1):
        X_seq.append(X_data[i : i + lookback])
        y_seq.append(y_data[i + lookback : i + lookback + horizon])
    X_t = torch.tensor(np.array(X_seq, dtype=np.float32))
    y_t = torch.tensor(np.array(y_seq, dtype=np.float32))
    return X_t, y_t, np.array(X_seq, dtype=np.float32), np.array(y_seq, dtype=np.float32)

def compute_metrics(actual, predicted, peak_threshold):
    mae  = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2   = r2_score(actual, predicted)
    wape = (np.sum(np.abs(actual - predicted)) / np.sum(actual)) * 100
    non_zero = actual > 0
    mape = np.mean(np.abs((actual[non_zero] - predicted[non_zero]) / actual[non_zero])) * 100 if non_zero.any() else np.nan
    peak = actual >= peak_threshold
    if peak.any():
        mae_peak  = mean_absolute_error(actual[peak], predicted[peak])
        wape_peak = (np.sum(np.abs(actual[peak] - predicted[peak])) / np.sum(actual[peak])) * 100
    else:
        mae_peak, wape_peak = np.nan, np.nan

    bias = float(np.mean(predicted - actual))
    negative_pct = float(np.mean(predicted < 0) * 100)

    return dict(mae=mae, rmse=rmse, r2=r2, wape=wape, mape=mape, mae_peak=mae_peak, wape_peak=wape_peak, bias=bias, negative_pct=negative_pct)

# ---------------------------------------------------------
# 3. iTransformer Architecture
# ---------------------------------------------------------
class iTransformerModel(nn.Module):
    """
    iTransformer (Liu et al., ICLR 2024 Spotlight)
    Inverts the role of time and variate dimensions in Transformer.
    Each token = one input feature's full time series projected to d_model.
    Attention is computed across variates (features), not time steps.
    Captures multivariate correlations that standard Transformers miss.
    """
    def __init__(self, lookback, num_features, horizon,
                 d_model=64, num_heads=4, d_ff=256, num_layers=2, dropout_rate=0.1):
        super().__init__()
        self.num_features = num_features
        self.horizon = horizon

        # Project each variate's time series [lookback] -> [d_model]
        # Each feature becomes one token; its embedding encodes its full historical trajectory
        self.variate_proj = nn.Linear(lookback, d_model)
        self.drop_in = nn.Dropout(dropout_rate)

        # Standard Transformer encoder — but applied over the feature/variate dimension.
        # Official iTransformer (THUML): post-norm layers + GELU activation
        # + a FINAL LayerNorm after the whole stack (Encoder(norm_layer=LayerNorm)).
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=num_heads, dim_feedforward=d_ff,
            dropout=dropout_rate, batch_first=True, activation='gelu'
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers,
            norm=nn.LayerNorm(d_model)   # official: final LayerNorm over variate tokens
        )

        # Project each variate's encoded representation -> forecast horizon
        self.output_proj = nn.Linear(d_model, horizon)

    def forward(self, x):
        # x: [batch, lookback, num_features] - last variate is the appended target series

        # Invert: treat each variate as a token
        x = x.transpose(1, 2)                          # [batch, num_features, lookback]

        # Embed each variate's time series to d_model
        x = self.drop_in(self.variate_proj(x))         # [batch, num_features, d_model]

        # Attention over the variate (feature) dimension
        x = self.encoder(x)                            # [batch, num_features, d_model]

        # Project each variate's representation to the forecast horizon
        x = self.output_proj(x)                        # [batch, num_features, horizon]

        # Paper-faithful: read the forecast directly from the target variate token
        x = x[:, TARGET_CH_IDX, :]                     # [batch, horizon]
        return x

# ---------------------------------------------------------
# 4. Config & Tensor Pre-build
# ---------------------------------------------------------
import time

LOOKBACK   = 96
HORIZON    = 48
BATCH_SIZE = 32
SEEDS = [42, 123, 456, 789, 1024, 2024, 2025, 2026, 3407, 9999]

D_MODEL       = 128
NUM_HEADS     = 8
D_FF_MULT     = 4
D_FF          = D_MODEL * D_FF_MULT
NUM_LAYERS    = 2
DROPOUT_RATE  = 0.2
LEARNING_RATE = 0.0009140283686703725
WEIGHT_DECAY  = 1.4285676124002436e-06

PARAMS_SOURCE = "builtin_defaults"
params_json_path = os.environ.get("PARAMS_JSON", "").strip()
if params_json_path:
    if not os.path.exists(params_json_path):
        raise FileNotFoundError(f"PARAMS_JSON file not found: {params_json_path}")
    with open(params_json_path, "r", encoding="utf-8") as f:
        raw_params = json.load(f)
    p = raw_params.get("selected_params") or raw_params.get("best_params") or raw_params
    D_MODEL       = int(p.get("d_model", D_MODEL))
    NUM_HEADS     = int(p.get("num_heads", NUM_HEADS))
    D_FF_MULT     = int(p.get("d_ff_mult", D_FF_MULT))
    D_FF          = D_MODEL * D_FF_MULT
    NUM_LAYERS    = int(p.get("num_layers", NUM_LAYERS))
    DROPOUT_RATE  = float(p.get("dropout_rate", p.get("dropout", DROPOUT_RATE)))
    LEARNING_RATE = float(p.get("learning_rate", LEARNING_RATE))
    WEIGHT_DECAY  = float(p.get("weight_decay", WEIGHT_DECAY))
    BATCH_SIZE    = int(p.get("batch_size", BATCH_SIZE))
    PARAMS_SOURCE = params_json_path
    print(f"Loaded PARAMS_JSON override from {params_json_path}: d_model={D_MODEL}, num_heads={NUM_HEADS}, d_ff={D_FF}, num_layers={NUM_LAYERS}, dropout={DROPOUT_RATE}, lr={LEARNING_RATE:.6g}, wd={WEIGHT_DECAY:.6g}, batch_size={BATCH_SIZE}")

output_json_filename = "07_tfm_itfm_pytorch_results.json"
output_json_dataset_filename = f"07_tfm_itfm_pytorch{dataset_suffix}_results.json"
output_pt_filename = "07_tfm_itfm_pytorch_best.pt"
output_pt_dataset_filename = f"07_tfm_itfm_pytorch{dataset_suffix}_best.pt"
output_npz_filename = "07_tfm_itfm_pytorch_predictions.npz"
output_npz_dataset_filename = f"07_tfm_itfm_pytorch{dataset_suffix}_predictions.npz"
results_data = {
    "model_name": "07_tfm_itfm_pytorch",
    "dataset": dataset_name_tag,
    "seeds": {},
    "summary": {}
}
steps_to_eval = [0, 5, 11, 47]
step_labels = {0: 'Step 0 (30 min)', 5: 'Step 5 (3 hr)', 11: 'Step 11 (6 hr)', 47: 'Step 47 (24 hr)'}

print("Pre-building sequence tensors...")
X_train_t, y_train_t, _, _ = create_windowed_tensors(X_train_scaled, y_train_scaled, LOOKBACK, HORIZON)
X_val_t,   y_val_t,   _, _ = create_windowed_tensors(X_val_scaled,   y_val_scaled,   LOOKBACK, HORIZON)
X_test_t,  y_test_t,  X_test_seq, y_test_seq = create_windowed_tensors(X_test_scaled, y_test_scaled, LOOKBACK, HORIZON)

X_train_dev, y_train_dev = X_train_t.to(device), y_train_t.to(device)
X_val_dev,   y_val_dev   = X_val_t.to(device),   y_val_t.to(device)
X_test_dev,  y_test_dev  = X_test_t.to(device),  y_test_t.to(device)
n_train = X_train_dev.size(0)
n_train_eff = (n_train // BATCH_SIZE) * BATCH_SIZE
n_val = X_val_dev.size(0)
n_test = X_test_dev.size(0)
eval_bs = max(BATCH_SIZE, 256)

print(f"Train: {X_train_t.shape}, Val: {X_val_t.shape}, Test: {X_test_t.shape}")
print(f"Starting {len(SEEDS)}-Seed Loop for iTransformer...")

# ---------------------------------------------------------
# 5. Seed Training Loop
# ---------------------------------------------------------
all_seed_metrics = []
all_predictions = {}
best_overall_val_loss = float("inf")
best_seed_id = None
for seed_idx, SEED in enumerate(SEEDS, 1):
    seed_start_time = time.time()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    print(f"\n{'='*70}")
    print(f"RUNNING SEED {SEED} ({seed_idx}/{len(SEEDS)})")
    print(f"{'='*70}")

    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)

    model = iTransformerModel(
        lookback=LOOKBACK, num_features=X_train_scaled.shape[1], horizon=HORIZON,
        d_model=D_MODEL, num_heads=NUM_HEADS, d_ff=D_FF, num_layers=NUM_LAYERS, dropout_rate=DROPOUT_RATE
    ).to(device)

    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    if seed_idx == 1:
        print(f"Model Parameters: {total_params:,}")

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, fused=(device.type == 'cuda'))
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, min_lr=1e-5)

    epochs          = 200
    patience        = 15
    best_val_loss   = float('inf')
    train_loss_history = []
    val_loss_history   = []
    best_epoch         = 1
    patience_counter = 0
    best_model_weights = None
    t0 = time.time()

    epoch_pbar = tqdm(range(1, epochs + 1), desc=f"Seed {SEED} Training", leave=True)
    for epoch in epoch_pbar:
        model.train()
        train_loss_sum = torch.zeros((), device=device)
        perm = torch.randperm(n_train, device=device)[:n_train_eff]
        for start in range(0, n_train_eff, BATCH_SIZE):
            idx = perm[start:start + BATCH_SIZE]
            bX, by = X_train_dev[idx], y_train_dev[idx]
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(bX), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_loss_sum += loss.detach() * bX.size(0)
        train_loss = float((train_loss_sum / n_train_eff).item())

        model.eval()
        val_loss_sum = torch.zeros((), device=device)
        with torch.inference_mode():
            for start in range(0, n_val, eval_bs):
                bX, by = X_val_dev[start:start + eval_bs], y_val_dev[start:start + eval_bs]
                val_loss_sum += criterion(model(bX), by) * bX.size(0)
        val_loss = float((val_loss_sum / n_val).item())
        scheduler.step(val_loss)

        train_loss_history.append(float(train_loss))
        val_loss_history.append(float(val_loss))
        if val_loss < best_val_loss:
            best_val_loss    = val_loss
            best_epoch = epoch
            patience_counter = 0
            best_model_weights = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  Early stop at epoch {epoch}")
                break

        epoch_pbar.set_postfix({
            'train': f"{train_loss:.5f}", 'val': f"{val_loss:.5f}",
            'best':  f"{best_val_loss:.5f}", 'pat': f"{patience_counter}/{patience}"
        })

    elapsed = time.time() - t0
    print(f"Training time: {elapsed:.1f}s | Best Val Loss: {best_val_loss:.6f}")

    # Restore best weights
    model.load_state_dict({k: v.to(device) for k, v in best_model_weights.items()})

    # Test evaluation
    model.eval()
    all_preds = []
    with torch.inference_mode():
        for start in range(0, n_test, eval_bs):
            all_preds.append(model(X_test_dev[start:start + eval_bs]))

    y_pred_scaled = torch.cat(all_preds, dim=0).cpu().numpy()
    y_true_scaled = y_test_dev.cpu().numpy()

    y_pred_kw = scaler_y.inverse_transform(y_pred_scaled.reshape(-1, 1)).reshape(-1, HORIZON)
    y_true_kw = scaler_y.inverse_transform(y_true_scaled.reshape(-1, 1)).reshape(-1, HORIZON)

    # Overall metrics
    metrics = compute_metrics(y_true_kw.flatten(), y_pred_kw.flatten(), peak_threshold_kw)
    all_seed_metrics.append(metrics)

    print(f"\n--- Seed {SEED} Overall Test Metrics ---")
    print(f"  MAE:  {metrics['mae']:.4f} kWh")
    print(f"  RMSE: {metrics['rmse']:.4f} kWh")
    print(f"  R²:   {metrics['r2']:.4f}")
    print(f"  WAPE: {metrics['wape']:.2f}%")

    per_step_metrics = {}
    for step in steps_to_eval:
        step_metrics = compute_metrics(y_true_kw[:, step], y_pred_kw[:, step], peak_threshold_kw)
        label = step_labels[step]
        per_step_metrics[label] = {k: (float(v) if not np.isnan(v) else None) for k, v in step_metrics.items()}
        print(f"  [{label}] MAE: {step_metrics['mae']:.4f}, RMSE: {step_metrics['rmse']:.4f}, WAPE: {step_metrics['wape']:.2f}%")

    seed_duration = round(time.time() - seed_start_time, 2)
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024**2), 2) if device.type == 'cuda' else 0.0
    metrics["training_time_seconds"] = seed_duration
    metrics["peak_gpu_memory_mb"] = peak_vram_mb

    # 48-step full horizon evaluation (24-hour error degradation)
    mae_48 = [float(mean_absolute_error(y_true_kw[:, s], y_pred_kw[:, s])) for s in range(HORIZON)]
    rmse_48 = [float(np.sqrt(mean_squared_error(y_true_kw[:, s], y_pred_kw[:, s]))) for s in range(HORIZON)]

    all_predictions[f"seed_{SEED}"] = y_pred_kw.astype(np.float32)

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
        "overall_metrics": {k: (float(v) if not np.isnan(v) else None) for k, v in metrics.items()},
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
    if device.type == 'cuda':
        torch.cuda.empty_cache()

# ---------------------------------------------------------
# 6. Final Summary
# ---------------------------------------------------------
all_predictions["y_true"] = y_true_kw.astype(np.float32)
pred_stack = np.stack([all_predictions[f"seed_{s}"] for s in SEEDS], axis=0)
all_predictions["pred_mean"] = np.mean(pred_stack, axis=0).astype(np.float32)
all_predictions["pred_std"] = np.std(pred_stack, axis=0).astype(np.float32)
np.savez_compressed(output_npz_filename, **all_predictions)
np.savez_compressed(output_npz_dataset_filename, **all_predictions)
print(f"Successfully saved all seed predictions to {output_npz_filename} & {output_npz_dataset_filename}")

print(f"\n======================================================================")
print(f"FINAL SUMMARY ACROSS {len(SEEDS)} SEEDS — 07_tfm_itfm_pytorch")
print(f"======================================================================")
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

results_data["config"] = {
    "lookback": LOOKBACK,
    "horizon": HORIZON,
    "batch_size": BATCH_SIZE if 'BATCH_SIZE' in globals() or 'BATCH_SIZE' in locals() else None,
    "d_model": D_MODEL,
    "num_heads": NUM_HEADS,
    "d_ff": D_FF,
    "num_layers": NUM_LAYERS,
    "dropout_rate": DROPOUT_RATE,
    "learning_rate": LEARNING_RATE,
    "weight_decay": WEIGHT_DECAY,
    "params_source": PARAMS_SOURCE,
    "seeds": SEEDS if 'SEEDS' in globals() or 'SEEDS' in locals() else None,
    "total_parameters": results_data.get("total_parameters", None)
}
results_data["summary"] = summary_dict
with open(output_json_filename, "w", encoding="utf-8") as f:
    json.dump(results_data, f, indent=2)
with open(output_json_dataset_filename, "w", encoding="utf-8") as f:
    json.dump(results_data, f, indent=2)
print(f"\nSaved results to {output_json_filename} & {output_json_dataset_filename}")
