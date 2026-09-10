"""Radial 1-D transient heat-transfer model for the steel bars.

The bar is modeled as a long cylinder with radial conduction, convection,
and radiation at its surface. The model produces characteristic cooling
rates over fixed temperature windows. It does not read the repository's
empirical `log_cooling` column; absolute laboratory cooling rates cannot be
validated because no time-temperature measurements are present.

Usage from the repository root:
    python experiments/cooling_rate/heat_transfer_cooling.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

RAW_PATH = Path(__file__).resolve().parents[2] / "data" / "raw" / "cct_data.xlsx"


def load_raw():
    df = pd.read_excel(RAW_PATH).drop_duplicates().reset_index(drop=True)
    composition = ["C", "Si", "Mn", "P", "S", "Cr", "Mo", "Ni", "AI"]
    df["alloy"] = df.groupby(composition + ["Austenised at"]).ngroup()
    return df


# Representative steel/air properties. They are explicit so a later run can
# replace them with temperature-dependent values or measured convection data.
THERMAL_CONDUCTIVITY = 30.0  # W/(m K)
DENSITY = 7850.0  # kg/m3
HEAT_CAPACITY = 600.0  # J/(kg K)
CONVECTION_COEFFICIENT = 50.0  # W/(m2 K), still-air/low-speed estimate
EMISSIVITY = 0.8
AMBIENT_C = 25.0
INITIAL_C = 920.0
SIGMA = 5.670374419e-8
N_CELLS = 32


def radial_rhs(_time, temperature, radius, dr, conductivity, density, heat_capacity, convection):
    """Finite-volume radial heat equation for a unit-length cylinder."""
    inner = np.arange(N_CELLS) * dr
    outer = (np.arange(N_CELLS) + 1) * dr
    centers = (inner + outer) / 2
    cell_volume = np.pi * (outer**2 - inner**2)
    face_area = 2 * np.pi * centers
    flux = np.zeros(N_CELLS + 1)

    internal_conductive = -conductivity * np.diff(temperature) / dr
    flux[1:N_CELLS] = face_area[1:] * internal_conductive
    surface_k = temperature[-1] + 273.15
    ambient_k = AMBIENT_C + 273.15
    surface_flux = convection * (temperature[-1] - AMBIENT_C)
    surface_flux += EMISSIVITY * SIGMA * (surface_k**4 - ambient_k**4)
    flux[-1] = 2 * np.pi * radius * surface_flux
    return -(flux[1:] - flux[:-1]) / (density * heat_capacity * cell_volume)


def simulate_cooling(diameter_mm, initial_c, conductivity=THERMAL_CONDUCTIVITY,
                    density=DENSITY, heat_capacity=HEAT_CAPACITY,
                    convection=CONVECTION_COEFFICIENT):
    radius = diameter_mm / 2000.0
    dr = radius / N_CELLS
    alpha = conductivity / (density * heat_capacity)
    biot = convection * radius / (2.0 * conductivity)
    if biot < 0.1:
        # Lumped-capacitance solution is valid for Bi < 0.1. Radiation is
        # linearized at the initial temperature for this analytic branch.
        h_radiation = EMISSIVITY * SIGMA * ((initial_c + 273.15) + (AMBIENT_C + 273.15)) * (
            (initial_c + 273.15) ** 2 + (AMBIENT_C + 273.15) ** 2
        )
        effective_h = convection + h_radiation
        tau = density * heat_capacity * radius / (2.0 * effective_h)
        threshold_times = {
            threshold: -tau * np.log((threshold - AMBIENT_C) / (initial_c - AMBIENT_C))
            for threshold in (800.0, 700.0, 500.0)
        }
        return {
            "rate_800_700_c_per_s": 100.0 / (threshold_times[700.0] - threshold_times[800.0]),
            "rate_700_500_c_per_s": 200.0 / (threshold_times[500.0] - threshold_times[700.0]),
            "rate_800_500_c_per_s": 300.0 / (threshold_times[500.0] - threshold_times[800.0]),
            "diffusion_rate_1_per_s": alpha / radius**2,
        }
    internal_time = radius**2 / alpha
    surface_time = density * heat_capacity * radius / (2.0 * convection)
    end_time = 12.0 * max(internal_time, surface_time)
    # Explicit finite volume integration. The timestep is limited by the
    # diffusion stability condition and is small enough for this 1-D test.
    dt = 0.35 * dr * dr / alpha
    temperature = np.full(N_CELLS, initial_c, dtype=float)
    time = 0.0
    sampled_times = []
    sampled_center = []
    while time <= end_time:
        sampled_times.append(time)
        sampled_center.append(temperature[0])
        temperature += dt * radial_rhs(
            time, temperature, radius, dr, conductivity, density, heat_capacity, convection
        )
        time += dt
    times = np.asarray(sampled_times)
    center = np.asarray(sampled_center)
    threshold_times = {}
    for threshold in (800.0, 700.0, 500.0):
        below = np.flatnonzero(center <= threshold)
        if not len(below):
            return np.nan, np.nan
        i = below[0]
        if i == 0:
            threshold_times[threshold] = times[0]
        else:
            threshold_times[threshold] = np.interp(
                threshold, center[i - 1 : i + 1][::-1], times[i - 1 : i + 1][::-1]
            )
    return {
        "rate_800_700_c_per_s": 100.0 / (threshold_times[700.0] - threshold_times[800.0]),
        "rate_700_500_c_per_s": 200.0 / (threshold_times[500.0] - threshold_times[700.0]),
        "rate_800_500_c_per_s": 300.0 / (threshold_times[500.0] - threshold_times[800.0]),
        "diffusion_rate_1_per_s": alpha / radius**2,
    }


def composition_properties(row):
    """Simple composition-dependent properties, independent of log_cooling."""
    conductivity = THERMAL_CONDUCTIVITY * (1.0 - 0.08 * row["C"] + 0.01 * row["Si"] - 0.01 * row["Cr"])
    heat_capacity = HEAT_CAPACITY * (1.0 + 0.08 * row["C"])
    convection = CONVECTION_COEFFICIENT * (1.0 + 0.05 * row["Si"])
    return max(conductivity, 15.0), DENSITY, heat_capacity, convection


def add_physical_cooling_features(df):
    """Add only heat-equation features; never reads the empirical cooling column."""
    df = df.copy()
    features = []
    cache = {}
    # Use one documented representative steel for the geometric cooling
    # field. Composition is already supplied to the ML model; keeping it out
    # here makes this feature a clean, independent diameter-to-thermal-scale
    # calculation rather than another composition proxy.
    conductivity, density, heat_capacity, convection = (
        THERMAL_CONDUCTIVITY, DENSITY, HEAT_CAPACITY, CONVECTION_COEFFICIENT
    )
    for _, row in df.iterrows():
        key = round(row["Bar diameter (air)"], 6)
        if key not in cache:
            cache[key] = simulate_cooling(
                row["Bar diameter (air)"], INITIAL_C,
                density, heat_capacity, convection
            )
        rates = cache[key]
        features.append(rates)
    return pd.concat([df.reset_index(drop=True), pd.DataFrame(features)], axis=1)


def main():
    raw = load_raw()
    physical = add_physical_cooling_features(raw)
    diameters = sorted(raw["Bar diameter (air)"].unique())
    rows = []
    for diameter in diameters:
        rate = physical[physical["Bar diameter (air)"].eq(diameter)]
        rows.append(
            {
                "diameter_mm": diameter,
                "rate_800_700_c_per_s": rate["rate_800_700_c_per_s"].median(),
                "rate_700_500_c_per_s": rate["rate_700_500_c_per_s"].median(),
                "rate_800_500_c_per_s": rate["rate_800_500_c_per_s"].median(),
            }
        )
    result = pd.DataFrame(rows)
    report = {
        "assumptions": {
            "geometry": "long cylinder, radial 1-D conduction",
            "boundary": "convection plus surface radiation",
            "properties": {
                "k_W_mK": THERMAL_CONDUCTIVITY,
                "rho_kg_m3": DENSITY,
                "cp_J_kgK": HEAT_CAPACITY,
                "h_W_m2K": CONVECTION_COEFFICIENT,
                "emissivity": EMISSIVITY,
            },
        },
        "validation": "No empirical cooling column is used. The output is a physically simulated rate and must be judged by downstream grouped-CV performance.",
    }
    output_dir = Path(__file__).resolve().parent / "outputs"
    output_dir.mkdir(exist_ok=True)
    result.to_csv(output_dir / "cooling_rate_1d_results.csv", index=False)
    (output_dir / "cooling_rate_1d_report.json").write_text(json.dumps(report, indent=2))
    print(result.to_string(index=False))
    print(report["validation"])
    print(f"Saved {output_dir / 'cooling_rate_1d_results.csv'}")
    print(f"Saved {output_dir / 'cooling_rate_1d_report.json'}")


if __name__ == "__main__":
    main()
