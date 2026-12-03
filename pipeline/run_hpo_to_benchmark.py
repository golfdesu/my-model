#!/usr/bin/env python
# coding: utf-8
"""
End-to-End Unified Pipeline Runner for Model 00 v9 & Model 28 Crossformer:
  1. Hyperparameter Optimization (hpo/<model>_hpo_*.py; Train 60% / Val 20%)
  2. Epsilon-Tolerance Parsimony Parameter Selection (Hastie et al., 2009)
  3. Multi-Seed Production Benchmark (<model>_*.py; 10 deterministic seeds)

All generated artifacts are written strictly to the repository root (.) per the
HPC Root-Level Artifact Invariant.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent

MODEL_REGISTRY = {
    "00": {
        "hpo_script": "hpo/00_hpo_tfm_custom_pytorch.py",
        "bench_script": "00_tfm_custom_pytorch.py",
        "hpo_prefix": "00_hpo_tfm_custom_pytorch_best_params",
        "selected_prefix": "00_selected_params",
        "default_model_name": "00_hpo_tfm_custom_pytorch",
        "default_version": "v9_multiscale_nonneg_peak",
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
    if "caltech" in dataset_name.lower():
        return "acn_caltech_v3"
    return "acn_jpl"


def _capacity_score(params: dict) -> int:
    num_layers = int(params.get("num_layers", 2))
    d_model = int(params.get("d_model", 128))
    if "seg_len" in params:
        seg_factor = max(1, 96 // int(params["seg_len"]))
        return num_layers * (d_model ** 2) * seg_factor
    d_ff_mult = int(params.get("d_ff_mult", 4))
    return num_layers * (d_model ** 2) * d_ff_mult


def select_parsimonious_params(
    hpo_data: dict,
    epsilon: float = 0.01,
    min_dropout: float | None = None,
    default_model_name: str = "00_hpo_tfm_custom_pytorch",
    default_version: str = "v9_multiscale_nonneg_peak",
) -> dict:
    """
    Select parsimonious hyperparameters from an Optuna HPO summary JSON using the
    epsilon-tolerance rule (Hastie et al., 2009):
      - Identify all top trials within (1 + epsilon) * best_val_loss.
      - Prefer lowest architectural capacity score, optionally preferring
        dropout_rate/dropout >= min_dropout, breaking ties by lowest val_loss.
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

    def _sort_key(trial_entry: dict):
        p = trial_entry["params"]
        cap = _capacity_score(p)
        val = float(trial_entry["val_loss"])
        if min_dropout is not None:
            dropout_val = float(p.get("dropout_rate", p.get("dropout", 0.0)))
            drop_penalty = 0 if dropout_val >= float(min_dropout) else 1
            return (cap, drop_penalty, val)
        return (cap, val)

    selected = min(in_band, key=_sort_key)
    selected_val_loss = float(selected["val_loss"])
    delta_pct = ((selected_val_loss - best_val_loss) / best_val_loss * 100.0) if best_val_loss > 0 else 0.0

    band_summary = [
        {
            "rank": int(t.get("rank", idx + 1)),
            "trial_number": int(t.get("trial_number", -1)),
            "val_loss": float(t["val_loss"]),
            "capacity_score": _capacity_score(t["params"]),
            "dropout_rate": float(t["params"].get("dropout_rate", t["params"].get("dropout", 0.0))),
        }
        for idx, t in enumerate(in_band)
    ]

    if selected_val_loss == best_val_loss:
        rationale = (
            f"Selected Rank {selected.get('rank', 1)} Trial {selected.get('trial_number', -1)} "
            f"(val_loss={selected_val_loss:.6f}) as minimal-loss parsimonious optimum "
            f"among {len(in_band)} candidate(s) within epsilon={epsilon:.2%} tolerance."
        )
    else:
        rationale = (
            f"Selected Rank {selected.get('rank', -1)} Trial {selected.get('trial_number', -1)} "
            f"(val_loss={selected_val_loss:.6f}, +{delta_pct:.3f}% vs best={best_val_loss:.6f}) "
            f"from {len(in_band)} candidate(s) within epsilon={epsilon:.2%} parsimony band."
        )

    return {
        "model_name": hpo_data.get("model_name", default_model_name),
        "version": hpo_data.get("architecture_version") or hpo_data.get("version") or default_version,
        "dataset": hpo_data.get("dataset"),
        "selected_trial_number": int(selected.get("trial_number", -1)),
        "selected_rank": int(selected.get("rank", -1)),
        "selected_val_loss": selected_val_loss,
        "best_val_loss": best_val_loss,
        "delta_pct": delta_pct,
        "epsilon": float(epsilon),
        "min_dropout": min_dropout,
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


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Unified HPO -> Parsimony Selection -> 10-Seed Benchmark Pipeline"
    )
    parser.add_argument(
        "--model",
        choices=sorted(MODEL_REGISTRY.keys()),
        default="00",
        help="Target model ID to run end-to-end (default: 00).",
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
        default=None,
        help="Optional dropout_rate/dropout preference threshold within the epsilon band.",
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

    spec = MODEL_REGISTRY[args.model]
    dataset_tag = _resolve_dataset_tag(args.dataset)
    default_hpo_json = REPO_ROOT / f"{spec['hpo_prefix']}_{dataset_tag}.json"
    hpo_json_path = _resolve_input_path(args.hpo_json) if args.hpo_json else default_hpo_json
    selected_json_path = REPO_ROOT / f"{spec['selected_prefix']}_{dataset_tag}.json"

    base_env = os.environ.copy()
    base_env["DATASET_TARGET"] = args.dataset
    if args.n_trials is not None:
        base_env["HPO_N_TRIALS"] = str(args.n_trials)

    # Step 1: HPO (Train 60% / Val 20% only — strict zero test leakage)
    if not args.skip_hpo and not args.select_only:
        print("=" * 72)
        print(f"[Pipeline 1/3] Running Optuna HPO (Model {args.model}) for dataset={args.dataset}")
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
        default_model_name=spec["default_model_name"],
        default_version=spec["default_version"],
    )
    selection["source_hpo_json"] = str(hpo_json_path)

    with open(selected_json_path, "w", encoding="utf-8") as f:
        json.dump(selection, f, indent=4)

    print("=" * 72)
    print(f"[Pipeline 2/3] Parsimony Parameter Selection (Model {args.model} | {dataset_tag})")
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
        print("[Pipeline Complete] Benchmark outputs written to repository root (.).")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
