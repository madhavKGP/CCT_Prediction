"""Compare the legacy and corrected physics ordering penalties.

Usage from the repository root:
    python experiments/physics_loss/run_physics_loss_experiment.py
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data import FEATURES_CLEAN_PLUS_PRIORS, add_metallurgical_priors, load_raw
from src.train import run_group_cv


def main():
    torch.set_num_threads(1)
    df = add_metallurgical_priors(load_raw())
    common = dict(
        df=df,
        feature_cols=FEATURES_CLEAN_PLUS_PRIORS,
        hidden1=128,
        hidden2=64,
        epochs=80,
        n_splits=3,
        seeds=(42,),
        device=torch.device("cpu"),
        physics_lambda=0.1,
    )
    results = {
        "legacy_scaled_ordering": run_group_cv(**common, physical_ordering=False),
        "corrected_celsius_ordering": run_group_cv(**common, physical_ordering=True),
    }
    output_dir = Path(__file__).resolve().parent / "outputs"
    output_dir.mkdir(exist_ok=True)
    output = output_dir / "physics_loss_experiment.json"
    output.write_text(json.dumps(results, indent=2))
    for name, metrics in results.items():
        bainite = metrics["per_phase"]["Bainite"]
        print(
            f"{name}: overall MAE={metrics['mae_celsius']:.2f} C, "
            f"Bainite MAE={bainite['mae_celsius']:.2f} C, "
            f"Bainite F1={bainite['f1']:.3f}"
        )
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
