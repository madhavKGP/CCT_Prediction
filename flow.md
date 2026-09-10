# Pipeline flow

This file describes the **present, committed** pipeline — keep it in sync
whenever `src/` or `run_experiment.py` changes. It does not describe
work-in-progress that hasn't landed yet (see `decision.md` for that).

```
data/raw/cct_data.xlsx
        |
        v
src/data.py :: load_raw()
    - pd.read_excel
    - drop_duplicates()                      1498 -> 1495 rows
    - tag each row with an alloy group id
      (composition + austenitising temp)     105 unique alloys
        |
        v
src/data.py :: add_metallurgical_priors(df)
    adds 5 columns computed from composition alone (no ML): Ms_andrews,
    Bs_steven_haynes, Ae3_andrews, log_DI_grossmann, carbon_equivalent
    (classical textbook formulas, Celsius -- see decision.md)
        |
        v
src/data.py :: FEATURES_ORIGINAL | FEATURES_CLEAN | FEATURES_CLEAN_PLUS_PRIORS
    ORIGINAL          = 9 composition cols + Austenised-at + Bar-diameter + log_cooling
    CLEAN             = ORIGINAL minus Bar-diameter (dup of log_cooling), AI, P, S
    CLEAN_PLUS_PRIORS = CLEAN + the 5 metallurgical-prior columns above
        |
        v
experiments/cooling_rate/heat_transfer_cooling.py  [retained experiment]
    independent physical cooling features, without reading log_cooling:
    - long-cylinder radial heat equation with convection + radiation
    - lumped-capacitance branch when Bi < 0.1
    - explicit finite-volume branch otherwise
    - rates over 800-700 C, 700-500 C, and 800-500 C
    - diffusion feature alpha / R^2
    The quick grouped diagnostic showed overall MAE 43.68 C -> 40.27 C and
    Bainite MAE 50.42 C -> 46.19 C. This remains an isolated experiment,
    not a default production feature set; see its README for the derivation.
        |
        v
src/data.py :: group_kfold() / group_train_test_split()
    GroupKFold / GroupShuffleSplit on the alloy id
    -> no alloy's rows ever appear on both sides of a split
        |
        v
src/train.py :: transform_features(X_train, X_test, feature_cols)
    - StandardScaler, fit on train only
    - log1p on the right-skewed columns (Cr, Mo, Ni, AI, Bar diameter)
    - Yeo-Johnson on Si, P, S (standardize=False)
        |
src/train.py :: scale_targets(y_temp_train, y_temp_test)
    - StandardScaler on the 8 temperature columns, fit across ALL rows
      including "phase absent" sentinel zeros (known issue -- see
      decision.md, not yet fixed)
        |
        v
src/model.py :: MTLModel(input_dim, hidden1, hidden2)
    Linear -> BatchNorm -> ReLU -> Dropout -> Linear -> ReLU -> Linear
    -> 4 phase logits + 8 temperature outputs
        |
src/model.py :: PhysicsInformedLoss
    L = L_cls (BCE, class-weighted)
      + lambda1 * L_reg  (masked MSE, only where phase truly present)
      + lambda2 * L_phys (start-after-finish penalty, in SCALED space --
                           known to be largely inert, see decision.md)
        |
        v
src/train.py :: fit_model()  [or fit_ensemble() for seeds > 1]
    manual mini-batching (bs=32), Adam, 157 epochs, no DataLoader
    (DataLoader overhead dominated wall-clock at this model size --
    switching to manual batching was a ~40x speedup during dev, not a
    correctness change)

    fit_ensemble() trains the same config from N different random seeds
    and predict_ensemble() averages their outputs -- standard variance
    reduction, no new data required
        |
        v
src/train.py :: evaluate()
    per phase: F1 / AUC (classification), MAE / RMSE in real degC
    (regression, masked to rows where the phase truly exists)
        |
        v
run_experiment.py
    runs src/train.py::run_group_cv() once per CONFIGS entry
    (currently: baseline = ORIGINAL feats + 64/32 net,
                improved = CLEAN feats + 128/64 net)
    prints the comparison table, writes reports/experiment_results.json
```

## Current CONFIGS in run_experiment.py

| name | features | hidden1 | hidden2 | seeds |
|---|---|---|---|---|
| baseline | `FEATURES_ORIGINAL` | 64 | 32 | 1 |
| improved | `FEATURES_CLEAN` | 128 | 64 | 1 |
| + metallurgical priors + 5-seed ensemble | `FEATURES_CLEAN_PLUS_PRIORS` | 128 | 64 | 5 |

Measured (honest alloy-grouped 5-fold CV, `reports/experiment_results.json`):

| | F1 | AUC | MAE | RMSE |
|---|---|---|---|---|
| baseline | 0.910 | 0.972 | 25.41C | 35.17C |
| improved | 0.913 | 0.971 | 24.40C | 33.75C |
| + priors + ensemble | 0.915 | 0.974 | 22.79C | 31.80C |

## Known gaps in this pipeline (intentionally not fixed yet)

- `scale_targets` fits the StandardScaler across sentinel-zero rows,
  inflating the true std by 2-8x per column.
- `PhysicsInformedLoss`'s `L_phys` term operates on `temps_hat` in scaled
  space, where "start > finish" in real degrees does not reliably imply
  "start_scaled > finish_scaled" (each temperature has a different
  mean/std) — measured to be violated on 30-60% of genuinely correct rows.

Both are documented in `reports/CCT_Data_Model_Audit.html` and tracked as
a deferred follow-up in `decision.md`.
