"""Compare the original pipeline against changes #1 (drop dead/redundant
features) and #2 (bigger network), on the same honest, alloy-grouped 5-fold
cross-validation -- no alloy's rows ever span both the training and
validation side of a fold, so the reported numbers reflect performance on
steels the model has never seen, not a leaky random split.

Usage:
    python run_experiment.py
"""
import json
import time
from pathlib import Path

import torch

from src.data import FEATURES_CLEAN, FEATURES_CLEAN_PLUS_PRIORS, FEATURES_ORIGINAL, add_metallurgical_priors, load_raw
from src.train import run_group_cv

# Force CPU explicitly (passed through to every run_group_cv call below)
# rather than relying on CUDA_VISIBLE_DEVICES, which this torch/Windows
# build did not honor (torch.cuda.is_available() still returned True after
# setting it). Measured: CPU (11.9s/fold) is actually faster than GPU
# (27.6s/fold) for this model size, and the full 4-config run hung for
# over an hour on GPU vs ~10min expected -- likely GPU contention with
# other processes on this machine.
CPU = torch.device("cpu")

# A network this small is dominated by per-batch Python/dispatch overhead,
# not FLOPs -- multiple threads fight over that overhead and end up slower.
torch.set_num_threads(1)

CONFIGS = {
    "baseline (original features, 64-32 network)": dict(
        feature_cols=FEATURES_ORIGINAL, hidden1=64, hidden2=32
    ),
    "improved (clean features, 128-64 network)": dict(
        feature_cols=FEATURES_CLEAN, hidden1=128, hidden2=64
    ),
    "+ metallurgical priors + 5-seed ensemble": dict(
        feature_cols=FEATURES_CLEAN_PLUS_PRIORS, hidden1=128, hidden2=64, seeds=(1, 2, 3, 4, 5)
    ),
    "+ confidence-weighted regression (floor=0.4)": dict(
        feature_cols=FEATURES_CLEAN_PLUS_PRIORS, hidden1=128, hidden2=64, seeds=(1, 2, 3, 4, 5),
        weighted_regression=True,
    ),
}


def main():
    df = load_raw()
    df = add_metallurgical_priors(df)  # harmless to compute even for configs that don't use them
    print(f"Loaded {len(df)} rows, {df['alloy'].nunique()} unique alloys.\n")

    results = {}
    for name, cfg in CONFIGS.items():
        t0 = time.time()
        metrics = run_group_cv(df, device=CPU, **cfg)
        metrics["seconds"] = round(time.time() - t0, 1)
        results[name] = metrics
        print(
            f"{name:<45s} "
            f"F1={metrics['f1']:.3f}  AUC={metrics['auc']:.3f}  "
            f"MAE={metrics['mae_celsius']:5.2f}C  RMSE={metrics['rmse_celsius']:5.2f}C  "
            f"({metrics['seconds']}s)"
        )

    names = list(results)
    base = results[names[0]]
    print()
    for name in names[1:]:
        r = results[name]
        print(
            f"vs baseline -- {name:<45s} "
            f"MAE {base['mae_celsius']:.2f}C -> {r['mae_celsius']:.2f}C "
            f"({100 * (r['mae_celsius'] - base['mae_celsius']) / base['mae_celsius']:+.1f}%), "
            f"F1 {base['f1']:.3f} -> {r['f1']:.3f}"
        )

    print("\nPer-phase breakdown:")
    phase_names = list(next(iter(results.values()))["per_phase"])
    for phase in phase_names:
        print(f"\n  {phase}:")
        for name in names:
            p = results[name]["per_phase"][phase]
            mae_str = f"{p['mae_celsius']:5.2f}C" if p["mae_celsius"] is not None else "   n/a"
            rmse_str = f"{p['rmse_celsius']:5.2f}C" if p["rmse_celsius"] is not None else "   n/a"
            print(
                f"    {name:<45s} F1={p['f1']:.3f}  AUC={p['auc']:.3f}  "
                f"MAE={mae_str}  RMSE={rmse_str}  (n={p['n_present']})"
            )

    out_path = Path("reports") / "experiment_results.json"
    out_path.write_text(json.dumps(results, indent=2))
    print(f"\nSaved results to {out_path}")


if __name__ == "__main__":
    main()
