"""Analyze paired phase-temperature changes across ordered bar diameters.

The raw data contains a 105-alloy x 14-diameter design, with a few
conflicting duplicate measurements at the same alloy/diameter. Those are
averaged before calculating diameter-to-diameter changes.

Usage:
    python analyze_phase_trends.py
"""
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data import PHASE_COLS, PHASE_TEMP_PAIRS, TEMP_COLS, load_raw


DIAMETERS = sorted([0.1, 0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0])
PHASE_NAMES = ["Ferrite", "Pearlite", "Bainite", "Martensite"]
START_COLUMNS = {"Ferrite": "Fs", "Pearlite": "Ps", "Bainite": "Bs", "Martensite": "Ms"}
EXAMPLE_ALLOY = 11


def build_summary(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return descriptive levels and same-alloy consecutive changes."""
    series = (
        df.groupby(["alloy", "Bar diameter (air)"], as_index=False)[TEMP_COLS + PHASE_COLS]
        .mean()
        .rename(columns={"Bar diameter (air)": "diameter_mm"})
        .sort_values(["alloy", "diameter_mm"])
    )

    summary_rows = []
    change_rows = []
    for phase_index, phase_name in enumerate(PHASE_NAMES):
        start_column, finish_column = (TEMP_COLS[i] for i in PHASE_TEMP_PAIRS[phase_index])
        phase_column = PHASE_COLS[phase_index]
        for diameter, group in series.groupby("diameter_mm"):
            start_present = group[start_column] > 0
            finish_present = group[finish_column] > 0
            summary_rows.append(
                {
                    "phase": phase_name,
                    "diameter_mm": diameter,
                    "alloys": len(group),
                    "phase_present_pct": round(100 * group[phase_column].mean(), 2),
                    "start_median_c": group.loc[start_present, start_column].median(),
                    "finish_median_c": group.loc[finish_present, finish_column].median(),
                    "start_present_pct": round(100 * start_present.mean(), 2),
                    "finish_present_pct": round(100 * finish_present.mean(), 2),
                }
            )

        for alloy, group in series.groupby("alloy"):
            group = group.sort_values("diameter_mm")
            for current, previous in zip(
                group.iloc[1:].itertuples(index=False), group.iloc[:-1].itertuples(index=False)
            ):
                for column, kind in ((start_column, "start"), (finish_column, "finish")):
                    old_value = getattr(previous, column)
                    new_value = getattr(current, column)
                    if old_value > 0 and new_value > 0:
                        change_rows.append(
                            {
                                "alloy": int(alloy),
                                "phase": phase_name,
                                "temperature": kind,
                                "from_diameter_mm": previous.diameter_mm,
                                "to_diameter_mm": current.diameter_mm,
                                "from_c": old_value,
                                "to_c": new_value,
                                "change_c": new_value - old_value,
                            }
                        )

    return pd.DataFrame(summary_rows), pd.DataFrame(change_rows)


def write_outputs(summary: pd.DataFrame, changes: pd.DataFrame, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(output_dir / "phase_trend_summary.csv", index=False)

    paired_summary = (
        changes.groupby(["phase", "temperature", "to_diameter_mm"], as_index=False)
        .agg(
            paired_alloys=("alloy", "nunique"),
            median_change_c=("change_c", "median"),
            mean_change_c=("change_c", "mean"),
            q25_change_c=("change_c", lambda values: values.quantile(0.25)),
            q75_change_c=("change_c", lambda values: values.quantile(0.75)),
            drop_rate=("change_c", lambda values: (values < 0).mean()),
        )
    )
    paired_summary.to_csv(output_dir / "phase_paired_changes.csv", index=False)

    start_changes = changes[changes["temperature"] == "start"].copy()
    start_changes["absolute_change_c"] = start_changes["change_c"].abs()
    abrupt_start_changes = start_changes[start_changes["absolute_change_c"] >= 30].sort_values(
        "absolute_change_c", ascending=False
    )
    start_changes.sort_values("absolute_change_c", ascending=False).to_csv(
        output_dir / "abrupt_start_changes_all.csv", index=False
    )
    abrupt_start_changes.to_csv(output_dir / "abrupt_start_changes_30c.csv", index=False)

    raw_series = load_raw()
    example_starts = (
        raw_series[raw_series["alloy"] == EXAMPLE_ALLOY]
        .groupby(["alloy", "Bar diameter (air)"], as_index=False)[TEMP_COLS]
        .mean()
        .rename(columns={"Bar diameter (air)": "diameter_mm"})
    )
    example_starts = example_starts[["alloy", "diameter_mm"] + list(START_COLUMNS.values())]
    example_starts.to_csv(output_dir / "example_alloy_11_start_temperatures.csv", index=False)

    fig, axis = plt.subplots(figsize=(11, 6))
    for phase_name, column in START_COLUMNS.items():
        values = example_starts[column].where(example_starts[column] > 0)
        axis.plot(example_starts["diameter_mm"], values, marker="o", label=phase_name)
    axis.set_xscale("log")
    axis.set_xlabel("Bar diameter (mm)")
    axis.set_ylabel("Start temperature (C); zero means absent")
    axis.set_title("All start-temperature curves for screenshot steel (alloy 11)")
    axis.grid(alpha=0.25)
    axis.legend()
    fig.tight_layout()
    fig.savefig(output_dir / "example_alloy_11_start_temperatures.png", dpi=180)
    plt.close(fig)
    report = {
        "diameters_mm": DIAMETERS,
        "method": "Each change compares the same alloy at adjacent diameters. Rows with a zero endpoint are excluded.",
        "paired_changes": paired_summary.to_dict(orient="records"),
    }
    (output_dir / "phase_trend_analysis.json").write_text(json.dumps(report, indent=2))

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    for axis, phase_name in zip(axes.flat, PHASE_NAMES):
        phase_changes = paired_summary[paired_summary["phase"] == phase_name]
        for temperature, color in (("start", "tab:blue"), ("finish", "tab:orange")):
            values = phase_changes[phase_changes["temperature"] == temperature]
            axis.plot(values["to_diameter_mm"], values["median_change_c"], marker="o", color=color, label=temperature)
        axis.axhline(0, color="black", linewidth=0.8)
        axis.set_xscale("log")
        axis.set_title(phase_name)
        axis.set_ylabel("Change from previous diameter (C)")
        axis.grid(alpha=0.25)
        axis.legend()
    for axis in axes[-1]:
        axis.set_xlabel("New bar diameter (mm)")
    fig.suptitle("Paired median temperature changes within the same steel recipe")
    fig.tight_layout()
    fig.savefig(output_dir / "phase_trends.png", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(13, 9), sharex=True)
    for axis, phase_name in zip(axes.flat, PHASE_NAMES):
        phase_summary = summary[summary["phase"] == phase_name]
        axis.plot(phase_summary["diameter_mm"], phase_summary["start_median_c"], marker="o", label="start")
        axis.plot(phase_summary["diameter_mm"], phase_summary["finish_median_c"], marker="o", label="finish")
        axis.set_xscale("log")
        axis.set_title(phase_name)
        axis.set_ylabel("Temperature (C)")
        axis.grid(alpha=0.25)
        axis.legend()
    for axis in axes[-1]:
        axis.set_xlabel("Bar diameter (mm)")
    fig.suptitle("Median phase temperatures across cooling diameters")
    fig.tight_layout()
    fig.savefig(output_dir / "phase_temperature_levels.png", dpi=180)
    plt.close(fig)

    print("Paired median changes (same alloy, previous diameter -> new diameter):")
    for row in paired_summary.itertuples(index=False):
        print(f"  {row.phase:10s} {row.temperature:6s} -> {row.to_diameter_mm:g} mm: {row.median_change_c:+.1f} C (n={row.paired_alloys})")
    print(f"\nSaved {output_dir / 'phase_trend_summary.csv'}")
    print(f"Saved {output_dir / 'phase_paired_changes.csv'}")
    print(f"Saved {output_dir / 'phase_trend_analysis.json'}")
    print(f"Saved {output_dir / 'phase_trends.png'}")
    print(f"Saved {output_dir / 'phase_temperature_levels.png'}")
    print(f"Saved {output_dir / 'example_alloy_11_start_temperatures.png'}")
    print(f"Saved {output_dir / 'abrupt_start_changes_30c.csv'} ({len(abrupt_start_changes)} changes >= 30 C)")


def main() -> None:
    summary, changes = build_summary(load_raw())
    write_outputs(summary, changes, Path(__file__).resolve().parent / "outputs")


if __name__ == "__main__":
    main()