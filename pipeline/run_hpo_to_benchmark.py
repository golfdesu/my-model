#!/usr/bin/env python
# coding: utf-8
"""
End-to-End Unified Pipeline Runner for All 10 Active Benchmark Models:
  1. Hyperparameter Optimization (hpo/<model>_hpo_*.py; Train 60% / Val 20%)
  2. Epsilon-Tolerance Parsimony Parameter Selection (Hastie et al., 2009)
  3. Multi-Seed Production Benchmark (<model>_*.py; 10 deterministic seeds)

All generated artifacts are written strictly to the repository root (.) per the
HPC Root-Level Artifact Invariant.
"""

import argparse
import json
import math
import os
import statistics
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline.dataset_router import resolve_dataset_tag

MODEL_ORDER = ["00", "01", "06", "07", "10", "13", "17", "24", "27", "28"]

MODEL_REGISTRY = {
    "00": {
        "hpo_script": "hpo/00_hpo_tfm_custom_pytorch.py",
        "bench_script": "00_tfm_custom_pytorch.py",
        "hpo_prefix": "00_hpo_tfm_custom_pytorch_best_params",
        "selected_prefix": "00_selected_params",
        "default_model_name": "00_hpo_tfm_custom_pytorch",
        "default_version": "v10_structural_eeo_zi_nonneg",
    },
    "01": {
        "hpo_script": "hpo/01_hpo_tfm_pytorch.py",
        "bench_script": "01_tfm_enc_pytorch.py",
        "hpo_prefix": "01_hpo_tfm_pytorch_best_params",
        "selected_prefix": "01_selected_params",
        "default_model_name": "01_hpo_tfm_pytorch",
        "default_version": "canonical_vaswani2017_encoder",
    },
    "06": {
        "hpo_script": "hpo/06_hpo_ptst_pytorch.py",
        "bench_script": "06_tfm_ptst_pytorch.py",
        "hpo_prefix": "06_hpo_ptst_pytorch_best_params",
        "selected_prefix": "06_selected_params",
        "default_model_name": "06_hpo_ptst_pytorch",
        "default_version": "canonical_patchtst_iclr2023",
    },
    "07": {
        "hpo_script": "hpo/07_hpo_itfm_pytorch.py",
        "bench_script": "07_tfm_itfm_pytorch.py",
        "hpo_prefix": "07_hpo_itfm_pytorch_best_params",
        "selected_prefix": "07_selected_params",
        "default_model_name": "07_hpo_itfm_pytorch",
        "default_version": "canonical_itransformer_iclr2024",
    },
    "10": {
        "hpo_script": "hpo/10_hpo_gru_pytorch.py",
        "bench_script": "10_gru_baseline_pytorch.py",
        "hpo_prefix": "10_hpo_gru_pytorch_best_params",
        "selected_prefix": "10_selected_params",
        "default_model_name": "10_hpo_gru_pytorch",
        "default_version": "canonical_gru_2014",
    },
    "13": {
        "hpo_script": "hpo/13_hpo_smamba_pytorch.py",
        "bench_script": "13_smamba_baseline_pytorch.py",
        "hpo_prefix": "13_hpo_smamba_pytorch_best_params",
        "selected_prefix": "13_selected_params",
        "default_model_name": "13_hpo_smamba_pytorch",
        "default_version": "canonical_smamba_2024",
    },
    "17": {
        "hpo_script": "hpo/17_hpo_xgboost.py",
        "bench_script": "17_xgboost_baseline.py",
        "hpo_prefix": "17_hpo_xgboost_best_params",
        "selected_prefix": "17_selected_params",
        "default_model_name": "17_hpo_xgboost",
        "default_version": "canonical_xgboost_kdd2016",
    },
    "24": {
        "hpo_script": "hpo/24_hpo_nhits_pytorch.py",
        "bench_script": "24_nhits_baseline_pytorch.py",
        "hpo_prefix": "24_hpo_nhits_pytorch_best_params",
        "selected_prefix": "24_selected_params",
        "default_model_name": "24_hpo_nhits_pytorch",
        "default_version": "canonical_nhits_aaai2023",
    },
    "27": {
        "hpo_script": "hpo/27_hpo_moderntcn_pytorch.py",
        "bench_script": "27_moderntcn_baseline_pytorch.py",
        "hpo_prefix": "27_hpo_moderntcn_pytorch_best_params",
        "selected_prefix": "27_selected_params",
        "default_model_name": "27_hpo_moderntcn_pytorch",
        "default_version": "canonical_moderntcn_iclr2024",
    },
    "28": {
        "hpo_script": "hpo/28_hpo_crossformer_pytorch.py",
        "bench_script": "28_crossformer_baseline_pytorch.py",
        "hpo_prefix": "28_hpo_crossformer_pytorch_best_params",
        "selected_prefix": "28_selected_params",
        "default_model_name": "28_hpo_crossformer_pytorch",
        "default_version": "canonical_iclr2023_hed_router",
    },
}


def _resolve_dataset_tag(dataset_name: str) -> str:
    return resolve_dataset_tag(dataset_name)


def _capacity_score(params: dict) -> int:
    # XGBoost: shallower trees + stronger min_child_weight = lower capacity
    if "max_depth" in params:
        return int(params["max_depth"]) * 1000 - int(float(params.get("min_child_weight", 1)) * 10)
    # N-HiTS: pooling_config controls effective knot & feature width
    if "hidden_dim" in params:
        pool_rank = {"coarse_16_8_2": 1, "standard_8_4_1": 2, "fine_4_2_1": 3}.get(
            params.get("pooling_config", "standard_8_4_1"), 2
        )
        return int(params.get("n_layers", 2)) * (int(params["hidden_dim"]) ** 2) * pool_rank
    num_layers = int(params.get("num_layers", 2))
    d_model = int(params.get("d_model", 128))
    # ModernTCN
    if "kernel_size" in params:
        return num_layers * (d_model ** 2) * int(params.get("ffn_ratio", 2)) * int(params["kernel_size"])
    # Crossformer
    if "seg_len" in params:
        return num_layers * (d_model ** 2) * max(1, 96 // int(params["seg_len"]))
    # PatchTST
    if "patch_len" in params:
        stride = int(params.get("stride", params["patch_len"]))
        return num_layers * (d_model ** 2) * int(params.get("d_ff_mult", 4)) * max(1, 96 // stride)
    # S-Mamba
    if "d_state" in params:
        return num_layers * (d_model ** 2) * int(params["d_state"])
    # Default (Model 00, 01, 07, 10)
    d_ff_mult = int(params.get("d_ff_mult", 4))
    return num_layers * (d_model ** 2) * d_ff_mult


def _safety_diagnostics(
    params: dict,
    min_dropout: float | None = 0.10,
    max_lr: float = 1.5e-3,
    min_weight_decay: float = 3e-6,
) -> tuple[int, list[str]]:
    """Return (violation_count, reasons) flagging validation-overfit or brittle edge trials."""
    violations: list[str] = []
    if "max_depth" in params:
        if int(params["max_depth"]) >= 7:
            violations.append(f"max_depth={params['max_depth']}>=7")
        if float(params.get("subsample", 1.0)) > 0.95:
            violations.append(f"subsample={float(params['subsample']):.2f}>0.95")
        if float(params.get("reg_lambda", 1.0)) < 1e-2:
            violations.append(f"reg_lambda={float(params['reg_lambda']):.1e}<1e-2")
        return len(violations), violations

    if min_dropout is not None and min_dropout > 0.0 and ("dropout_rate" in params or "dropout" in params):
        dr = float(params.get("dropout_rate", params.get("dropout", 0.0)))
        if dr + 1e-9 < float(min_dropout):
            violations.append(f"dropout={dr:.2f}<{float(min_dropout):.2f}")

    if "learning_rate" in params and float(params["learning_rate"]) > max_lr:
        violations.append(f"lr={float(params['learning_rate']):.5f}>{max_lr:.4f}")

    if "weight_decay" in params and float(params["weight_decay"]) < min_weight_decay:
        violations.append(f"wd={float(params['weight_decay']):.1e}<{min_weight_decay:.0e}")

    return len(violations), violations


def _compute_medoid_distances(candidates: list[dict]) -> list[float]:
    """Normalized L1 distance from each candidate to the median across varying continuous hyperparameters."""
    if len(candidates) <= 1:
        return [0.0 for _ in candidates]

    log_keys = {
        "learning_rate",
        "weight_decay",
        "attn_orthogonal_reg",
        "inter_head_orthogonal_reg",
        "eeo_orthogonal_reg",
        "reg_alpha",
        "reg_lambda",
    }
    lin_keys = {
        "dropout_rate",
        "dropout",
        "loss_alpha",
        "peak_weight",
        "under_asym",
        "subsample",
        "colsample_bytree",
        "min_child_weight",
    }

    vectors: list[dict[str, float]] = [{} for _ in candidates]
    for key in sorted(log_keys | lin_keys):
        vals: list[float] = []
        idxs: list[int] = []
        for idx, entry in enumerate(candidates):
            p = entry["params"]
            if key not in p or p[key] is None:
                continue
            v = float(p[key])
            if key in log_keys:
                if v <= 0.0:
                    continue
                v = math.log10(v)
            vals.append(v)
            idxs.append(idx)
        if len(vals) < 2:
            continue
        span = max(vals) - min(vals)
        if span <= 1e-12:
            continue
        med = statistics.median(vals)
        for idx, v in zip(idxs, vals):
            vectors[idx][key] = abs(v - med) / span

    distances: list[float] = []
    for vec in vectors:
        distances.append(sum(vec.values()) / len(vec) if vec else 0.0)
    return distances


def select_parsimonious_params(
    hpo_data: dict,
    epsilon: float = 0.01,
    min_dropout: float | None = 0.10,
    selection_mode: str = "safest",
    default_model_name: str = "00_hpo_tfm_custom_pytorch",
    default_version: str = "v10_structural_eeo_zi_nonneg",
) -> dict:
    """
    Select parsimonious / safest hyperparameters from an Optuna HPO summary JSON
    using the epsilon-tolerance rule (Hastie et al., 2009):
      - Identify all top trials within (1 + epsilon) * best_val_loss.
      - Prefer zero/minimal safety violations (dropout >= min_dropout, stable lr/wd).
      - Prefer lowest architectural capacity score.
      - In 'safest' mode, break remaining ties via flat-minimum medoid proximity
        (+ mild validation loss term) instead of brittle Rank-1 edge spikes.
    """
    candidates = list(hpo_data.get("top_10_trials") or [])
    if not candidates:
        candidates = [
            {
                "rank": 1,
                "trial_number": hpo_data.get("best_trial_number", 0),
                "val_loss": float(hpo_data["best_val_loss"]),
                "params": dict(hpo_data["best_params"]),
            }
        ]

    best_val_loss = min(float(t["val_loss"]) for t in candidates)
    threshold = best_val_loss * (1.0 + float(epsilon))
    in_band = [t for t in candidates if float(t["val_loss"]) <= threshold]
    if not in_band:
        in_band = [min(candidates, key=lambda t: float(t["val_loss"]))]

    if selection_mode == "safest":
        diags = [_safety_diagnostics(t["params"], min_dropout=min_dropout) for t in in_band]
        caps = [_capacity_score(t["params"]) for t in in_band]
        min_tier = min((diags[i][0], caps[i]) for i in range(len(in_band)))
        tied_indices = [i for i in range(len(in_band)) if (diags[i][0], caps[i]) == min_tier]
        tied_entries = [in_band[i] for i in tied_indices]
        medoid_dists = _compute_medoid_distances(tied_entries)
        min_tied_val = min(float(t["val_loss"]) for t in tied_entries)
        val_scale = max(min_tied_val * max(float(epsilon), 1e-6), 1e-9)

        best_pos = min(
            range(len(tied_entries)),
            key=lambda j: (
                medoid_dists[j] + 0.25 * ((float(tied_entries[j]["val_loss"]) - min_tied_val) / val_scale),
                float(tied_entries[j]["val_loss"]),
            ),
        )
        selected_idx = tied_indices[best_pos]
        selected = in_band[selected_idx]
        selected_violations = diags[selected_idx][1]
    else:
        def _sort_key(trial_entry: dict):
            p = trial_entry["params"]
            cap = _capacity_score(p)
            val = float(trial_entry["val_loss"])
            if min_dropout is not None and min_dropout > 0.0:
                dropout_val = float(p.get("dropout_rate", p.get("dropout", 0.0)))
                drop_penalty = 0 if dropout_val + 1e-9 >= float(min_dropout) else 1
                return (cap, drop_penalty, val)
            return (cap, val)

        selected = min(in_band, key=_sort_key)
        selected_violations = _safety_diagnostics(selected["params"], min_dropout=min_dropout)[1]

    selected_val_loss = float(selected["val_loss"])
    delta_pct = ((selected_val_loss - best_val_loss) / best_val_loss * 100.0) if best_val_loss > 0 else 0.0

    band_summary = [
        {
            "rank": int(t.get("rank", idx + 1)),
            "trial_number": int(t.get("trial_number", -1)),
            "val_loss": float(t["val_loss"]),
            "capacity_score": _capacity_score(t["params"]),
            "dropout_rate": float(t["params"].get("dropout_rate", t["params"].get("dropout", 0.0))),
            "safety_violations": _safety_diagnostics(t["params"], min_dropout=min_dropout)[1],
        }
        for idx, t in enumerate(in_band)
    ]

    mode_label = "safest medoid-parsimonious" if selection_mode == "safest" else "minimal-loss parsimonious"
    if selected_val_loss == best_val_loss:
        rationale = (
            f"Selected Rank {selected.get('rank', 1)} Trial {selected.get('trial_number', -1)} "
            f"(val_loss={selected_val_loss:.6f}) as {mode_label} optimum "
            f"among {len(in_band)} candidate(s) within epsilon={epsilon:.2%} tolerance."
        )
    else:
        rationale = (
            f"Selected Rank {selected.get('rank', -1)} Trial {selected.get('trial_number', -1)} "
            f"(val_loss={selected_val_loss:.6f}, +{delta_pct:.3f}% vs best={best_val_loss:.6f}) "
            f"as {mode_label} choice from {len(in_band)} candidate(s) within epsilon={epsilon:.2%} band."
        )

    return {
        "model_name": hpo_data.get("model_name", default_model_name),
        "version": hpo_data.get("architecture_version") or hpo_data.get("version") or default_version,
        "dataset": hpo_data.get("dataset"),
        "selection_mode": selection_mode,
        "selected_trial_number": int(selected.get("trial_number", -1)),
        "selected_rank": int(selected.get("rank", -1)),
        "selected_val_loss": selected_val_loss,
        "best_val_loss": best_val_loss,
        "delta_pct": delta_pct,
        "epsilon": float(epsilon),
        "min_dropout": min_dropout,
        "safety_violations": selected_violations,
        "candidates_in_band": band_summary,
        "rationale": rationale,
        "selected_params": dict(selected["params"]),
    }


def _resolve_input_path(path_str: str) -> Path:
    p = Path(path_str)
    if p.is_absolute():
        return p
    if (REPO_ROOT / p).exists():
        return REPO_ROOT / p
    return p.resolve()


def _run_single_model(model_id: str, args: argparse.Namespace, base_env: dict, dataset_tag: str) -> None:
    spec = MODEL_REGISTRY[model_id]
    default_hpo_json = REPO_ROOT / f"{spec['hpo_prefix']}_{dataset_tag}.json"
    hpo_json_path = _resolve_input_path(args.hpo_json) if (args.hpo_json and args.model != "all") else default_hpo_json
    selected_json_path = REPO_ROOT / f"{spec['selected_prefix']}_{dataset_tag}.json"

    # Step 1: HPO (Train 60% / Val 20% only — strict zero test leakage)
    if not args.skip_hpo and not args.select_only:
        print("=" * 72)
        print(f"[Pipeline 1/3] Running Optuna HPO (Model {model_id}) for dataset={args.dataset}")
        print("=" * 72)
        subprocess.run(
            [sys.executable, spec["hpo_script"]],
            cwd=str(REPO_ROOT),
            env=base_env,
            check=True,
        )

    # Step 2: Parsimony Selection -> write strictly to root (.)
    if not hpo_json_path.exists():
        raise FileNotFoundError(f"HPO JSON not found: {hpo_json_path}")

    with open(hpo_json_path, "r", encoding="utf-8") as f:
        hpo_data = json.load(f)

    selection = select_parsimonious_params(
        hpo_data,
        epsilon=args.epsilon,
        min_dropout=args.min_dropout,
        selection_mode=args.selection_mode,
        default_model_name=spec["default_model_name"],
        default_version=spec["default_version"],
    )
    selection["source_hpo_json"] = str(hpo_json_path)

    with open(selected_json_path, "w", encoding="utf-8") as f:
        json.dump(selection, f, indent=4)

    print("=" * 72)
    print(f"[Pipeline 2/3] Parsimony Parameter Selection (Model {model_id} | {dataset_tag})")
    print(f"  Source HPO JSON : {hpo_json_path}")
    print(f"  Output Selected : {selected_json_path}")
    print(f"  Selected Trial  : Trial {selection['selected_trial_number']} (Rank {selection['selected_rank']})")
    print(f"  Val Loss        : {selection['selected_val_loss']:.6f} (Best: {selection['best_val_loss']:.6f}, Delta: +{selection['delta_pct']:.3f}%)")
    print(f"  Rationale       : {selection['rationale']}")
    print("=" * 72)

    # Step 3: 10-Seed Production Benchmark
    if not args.select_only:
        print(f"[Pipeline 3/3] Launching 10-seed benchmark ({spec['bench_script']}) with PARAMS_JSON={selected_json_path}")
        bench_env = base_env.copy()
        bench_env["PARAMS_JSON"] = str(selected_json_path)
        subprocess.run(
            [sys.executable, spec["bench_script"]],
            cwd=str(REPO_ROOT),
            env=bench_env,
            check=True,
        )
        print(f"[Pipeline Complete] Model {model_id} benchmark outputs written to repository root (.).")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Unified HPO -> Parsimony Selection -> 10-Seed Benchmark Pipeline"
    )
    parser.add_argument(
        "--model",
        choices=MODEL_ORDER + ["all"],
        default="00",
        help="Target model ID to run end-to-end, or 'all' for all 10 active models (default: 00).",
    )
    parser.add_argument(
        "--dataset",
        default="acn_caltech_ready_v3",
        help="Target dataset identifier (e.g. acn_caltech_ready_v3 or acn_jpl_ready_v3).",
    )
    parser.add_argument(
        "--epsilon",
        type=float,
        default=0.01,
        help="Relative validation loss tolerance for parsimony selection (default: 0.01 = 1%%).",
    )
    parser.add_argument(
        "--min-dropout",
        type=float,
        default=0.10,
        help="Minimum safe dropout threshold within the epsilon band (default: 0.10; set <=0 to disable).",
    )
    parser.add_argument(
        "--selection-mode",
        choices=["safest", "parsimony"],
        default="safest",
        help="Selection rule within the epsilon band: 'safest' (safety floor + flat-basin medoid) or 'parsimony' (legacy).",
    )
    parser.add_argument(
        "--n-trials",
        type=int,
        default=None,
        help="Optional override for Optuna HPO_N_TRIALS (default: script default 50).",
    )
    parser.add_argument(
        "--skip-hpo",
        action="store_true",
        help="Skip Optuna HPO and load candidates from --hpo-json (or default root HPO JSON).",
    )
    parser.add_argument(
        "--hpo-json",
        default=None,
        help="Path to HPO output JSON (defaults to root <model>_hpo_*_best_params_<tag>.json).",
    )
    parser.add_argument(
        "--select-only",
        action="store_true",
        help="Run parsimony selection and write <model>_selected_params_<tag>.json without running 10-seed benchmark.",
    )
    args = parser.parse_args()

    dataset_tag = _resolve_dataset_tag(args.dataset)
    base_env = os.environ.copy()
    base_env["DATASET_TARGET"] = args.dataset
    if args.n_trials is not None:
        base_env["HPO_N_TRIALS"] = str(args.n_trials)

    target_models = MODEL_ORDER if args.model == "all" else [args.model]
    for model_id in target_models:
        _run_single_model(model_id, args, base_env, dataset_tag)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
