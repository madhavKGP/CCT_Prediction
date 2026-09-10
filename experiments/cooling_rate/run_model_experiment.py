"""Test independent heat-equation cooling features in grouped CV.

No empirical `log_cooling` value is used to construct the physical features.
Usage from the repository root:
    python experiments/cooling_rate/run_model_experiment.py
"""
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from experiments.cooling_rate.heat_transfer_cooling import add_physical_cooling_features
from src.data import FEATURES_CLEAN, add_metallurgical_priors, load_raw
from src.train import run_group_cv


PHYSICAL_FEATURES = [
    "rate_800_700_c_per_s",
    "rate_700_500_c_per_s",
    "rate_800_500_c_per_s",
    "diffusion_rate_1_per_s",
]
BASE_FEATURES_NO_EMPIRICAL_RATE = [feature for feature in FEATURES_CLEAN if feature != "log_cooling"]


def main():
    torch.set_num_threads(1)
    raw = add_metallurgical_priors(load_raw())
    df = add_physical_cooling_features(raw)
    common = dict(
        df=df,
        hidden1=128,
        hidden2=64,
        epochs=20,
        n_splits=2,
        seeds=(42,),
        device=torch.device("cpu"),
    )
    results = {
        "without_empirical_log_cooling": run_group_cv(
            **common, feature_cols=BASE_FEATURES_NO_EMPIRICAL_RATE
        ),
        "with_independent_heat_equation_features": run_group_cv(
            **common, feature_cols=BASE_FEATURES_NO_EMPIRICAL_RATE + PHYSICAL_FEATURES
        ),
    }
    output_dir = Path(__file__).resolve().parent / "outputs"
    output_dir.mkdir(exist_ok=True)
    output = output_dir / "cooling_feature_model_experiment.json"
    output.write_text(json.dumps(results, indent=2))
    for name, metrics in results.items():
        print(
            f"{name}: overall MAE={metrics['mae_celsius']:.2f} C, "
            f"RMSE={metrics['rmse_celsius']:.2f} C, "
            f"Bainite MAE={metrics['per_phase']['Bainite']['mae_celsius']:.2f} C, "
            f"Bainite F1={metrics['per_phase']['Bainite']['f1']:.3f}"
        )
    print(f"Saved {output}")


if __name__ == "__main__":
    main()
