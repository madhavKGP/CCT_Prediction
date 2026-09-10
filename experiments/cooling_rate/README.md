# 1-D Cooling-rate experiment

## Purpose and reasoning

The dataset gives a bar diameter and transformation temperatures, but it does
not provide a measured time-temperature curve for each bar. The existing
`log_cooling` column is therefore not used by this experiment: using it to
calibrate a new rate would only reproduce an existing proxy.

Instead, this experiment asks whether a simple heat-transfer model can turn
diameter into a useful, independently derived cooling-severity feature. A
smaller bar has less material to conduct heat through and a larger
surface-area-to-volume ratio, so its centre should cool faster. The model
makes that idea explicit and tests whether the result helps phase prediction.

## Governing equations

The bar is treated as a long cylinder. End effects are ignored, so temperature
varies only with radius `r` and time `t`:

```text
rho * cp * dT/dt = (1/r) * d/dr(k * r * dT/dr)
```

For constant conductivity:

```text
dT/dt = alpha * (1/r) * d/dr(r * dT/dr)
alpha = k / (rho * cp)
```

`T(r,t)` is temperature, `R = diameter / 2` is the bar radius, `k` is
conductivity, `rho` is density, `cp` is specific heat, and `alpha` is thermal
diffusivity. The initial condition is uniform:

```text
T(r, 0) = T_initial
```

At the centre, symmetry gives:

```text
dT/dr (0,t) = 0
```

At the surface, convection and radiation remove heat:

```text
-k * dT/dr (R,t) = h * (T_surface - T_ambient)
						 + epsilon * sigma * (T_surface_K^4 - T_ambient_K^4)
```

`h` is the convection coefficient, `epsilon` is emissivity, and `sigma` is
the Stefan-Boltzmann constant. Kelvin is used only in the radiation term.

## Numerical method

The radius is divided into 32 annular finite volumes. Each cell stores one
temperature. Conductive flux is calculated at cell faces, and the outer face
uses the convection-plus-radiation boundary condition. The cell energy
balance is advanced explicitly:

```text
T_new = T_old + dt * (net conductive flux / (rho * cp * cell volume))
dt = 0.35 * dr^2 / alpha
```

For thermally thin bars, the Biot number is checked first:

```text
Bi = h * L_c / k
L_c = R / 2
```

When `Bi < 0.1`, internal temperature gradients are small, so the standard
lumped-capacitance solution is used:

```text
T(t) = T_ambient + (T_initial - T_ambient) * exp(-t / tau)
tau = rho * cp * L_c / h_effective
```

Radiation is linearized around the initial temperature to obtain
`h_effective`. Bars with `Bi >= 0.1` use the radial finite-volume solution.

## Cooling-rate features

The simulated centre-temperature history produces three independent rates:

```text
rate_800_700 = 100 / (time_at_700 - time_at_800)
rate_700_500 = 200 / (time_at_500 - time_at_700)
rate_800_500 = 300 / (time_at_500 - time_at_800)
```

Rates are in C/s. A fourth feature is the diffusion scale:

```text
diffusion_rate = alpha / R^2
```

No value from `log_cooling` is read, fitted, or used in these calculations.

## Test and result

The diagnostic compares the grouped-alloy model with and without these four
physical features. It excludes the empirical `log_cooling` feature from both
sides. The quick test uses two grouped folds and 20 epochs, so it is a
direction-of-effect test rather than the final benchmark.

| Features | Overall MAE | Bainite MAE | Bainite F1 |
|---|---:|---:|---:|
| No empirical cooling feature | 43.68 C | 50.42 C | 0.645 |
| Independent heat-equation features | 40.27 C | 46.19 C | 0.746 |

This improved overall MAE by 3.41 C and Bainite MAE by 4.23 C. Bainite F1
increased by 0.101, which is why the experiment is retained. A full five-fold,
production-epoch run is still required before calling the improvement
definitive.

The source data has no measured cooling-time curves, so these are
physics-derived severity features rather than experimentally validated
absolute cooling rates. The assumptions and constants are explicit so they
can later be replaced by measured steel properties or boundary conditions.

Run from the repository root:

```powershell
python experiments/cooling_rate/heat_transfer_cooling.py
```

Outputs are written to `experiments/cooling_rate/outputs/`.

The model comparison is written to
`experiments/cooling_rate/outputs/cooling_feature_model_experiment.json`.