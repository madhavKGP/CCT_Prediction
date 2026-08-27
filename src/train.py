"""Training and evaluation harness.

Preprocessing intentionally matches the original notebook pipeline
(StandardScaler on everything, Yeo-Johnson on Si/P/S, log1p on the
right-skewed columns, y-scaler fit across all rows including the
"phase absent" sentinel zeros). Only two changes are applied here:

  1. the feature set (drop dead/redundant columns -- see src/data.py)
  2. the network capacity (hidden1/hidden2 passed through to MTLModel)

Everything else -- the y-scaling-on-zeros behaviour and the physics
penalty operating in scaled-temperature space -- is left as-is so the
comparison in run_experiment.py isolates the effect of exactly those two
changes. Both are known, separate issues (see reports/CCT_Data_Model_Audit.html)
and are a deliberate follow-up, not fixed here.
"""
import numpy as np
import torch
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.preprocessing import PowerTransformer, StandardScaler

from .data import PHASE_TEMP_PAIRS, TEMP_COLS
from .model import DEVICE, MTLModel, PhysicsInformedLoss

YEO_JOHNSON_FEATURES = ["Si", "P", "S"]
LOG1P_FEATURES = ["Cr", "Mo", "Ni", "AI", "Bar diameter (air)"]


def transform_features(X_train, X_test, feature_cols):
    """StandardScaler + Yeo-Johnson (Si/P/S) + log1p (skewed cols), fit on
    train only. Only touches columns that are actually present in
    feature_cols, so this works unchanged for both feature sets."""
    scaler = StandardScaler()
    a = scaler.fit_transform(X_train)
    b = scaler.transform(X_test)

    log_idx = [feature_cols.index(c) for c in LOG1P_FEATURES if c in feature_cols]
    if log_idx:
        a[:, log_idx] = np.log1p(a[:, log_idx])
        b[:, log_idx] = np.log1p(b[:, log_idx])

    yj_idx = [feature_cols.index(c) for c in YEO_JOHNSON_FEATURES if c in feature_cols]
    if yj_idx:
        pt = PowerTransformer(method="yeo-johnson", standardize=False)
        a[:, yj_idx] = pt.fit_transform(X_train[:, yj_idx])
        b[:, yj_idx] = pt.transform(X_test[:, yj_idx])

    return np.nan_to_num(a).astype(np.float32), np.nan_to_num(b).astype(np.float32)


def scale_targets(y_temp_train, y_temp_test):
    """Matches the original notebook: StandardScaler fit across ALL rows,
    sentinel zeros included."""
    scaler = StandardScaler()
    a = scaler.fit_transform(y_temp_train)
    b = scaler.transform(y_temp_test)
    return a.astype(np.float32), b.astype(np.float32), scaler.mean_, scaler.scale_


def class_pos_weight(y_phase_train):
    weights = [
        (y_phase_train[:, i] == 0).sum() / max((y_phase_train[:, i] == 1).sum(), 1)
        for i in range(y_phase_train.shape[1])
    ]
    return torch.tensor(weights, dtype=torch.float32)


def fit_model(X_train, y_phase_train, y_temp_train_scaled, hidden1, hidden2, epochs=157,
              batch_size=32, lr=1e-3, weight_decay=1e-4, seed=42, device=DEVICE, reg_confidence_train=None):
    torch.manual_seed(seed)
    model = MTLModel(input_dim=X_train.shape[1], hidden1=hidden1, hidden2=hidden2).to(device)
    criterion = PhysicsInformedLoss(pos_weight=class_pos_weight(y_phase_train).to(device))
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    # Whole training set fits on the GPU at once at this dataset size (a
    # few hundred rows x ~15 columns) -- moved once here rather than
    # per-batch, so training doesn't pay a host<->device transfer on every
    # one of the ~4700 mini-batches (157 epochs x ~30 batches) in a fit.
    Xt = torch.tensor(X_train, device=device)
    Pt = torch.tensor(y_phase_train, device=device)
    Tt = torch.tensor(y_temp_train_scaled, device=device)
    Ct = None if reg_confidence_train is None else torch.tensor(reg_confidence_train, device=device)
    n = len(Xt)
    n_batches = n // batch_size
    gen = torch.Generator().manual_seed(seed)

    model.train()
    for _ in range(epochs):
        perm = torch.randperm(n, generator=gen)[: n_batches * batch_size].view(n_batches, batch_size).to(device)
        for idx in perm:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(Xt[idx]), Pt[idx], Tt[idx], None if Ct is None else Ct[idx])
            loss.backward()
            optimizer.step()
    return model


def fit_ensemble(X_train, y_phase_train, y_temp_train_scaled, hidden1, hidden2, epochs=157, seeds=(1, 2, 3, 4, 5),
                  reg_confidence_train=None, device=DEVICE):
    """Train the same config from several random initializations. Neural
    net training is stochastic (random init + shuffle order), so any one
    run lands in a slightly different, similarly-good spot; averaging
    several such runs smooths that out. Costs len(seeds)x the training
    time, no new data required."""
    return [
        fit_model(X_train, y_phase_train, y_temp_train_scaled, hidden1, hidden2, epochs=epochs, seed=s,
                  reg_confidence_train=reg_confidence_train, device=device)
        for s in seeds
    ]


def predict_ensemble(models, X):
    probas, temps = zip(*(m.predict_numpy(X) for m in models))
    return np.mean(probas, axis=0), np.mean(temps, axis=0)


def best_thresholds(y_true_phase, proba):
    thresholds = []
    for i in range(y_true_phase.shape[1]):
        candidates = np.arange(0.05, 0.96, 0.01)
        scores = [f1_score(y_true_phase[:, i], (proba[:, i] >= t).astype(int), zero_division=0) for t in candidates]
        thresholds.append(candidates[int(np.argmax(scores))])
    return thresholds


PHASE_NAMES = ["Ferrite", "Pearlite", "Bainite", "Martensite"]


def evaluate(y_phase_true, proba, y_temp_true_celsius, temps_pred_scaled, mean, scale, thresholds):
    """F1/AUC per phase (classification) and masked MAE/RMSE in real
    degrees C per phase (regression, evaluated only where the phase
    truly exists in ground truth). Returns both the average across all 4
    phases (top-level keys, for a one-line comparison) and the full
    per-phase breakdown (under "per_phase", for seeing where a change
    actually helped or hurt)."""
    temps_pred_celsius = temps_pred_scaled * scale + mean

    f1s, aucs, maes, rmses = [], [], [], []
    per_phase = {}
    for i in range(4):
        pred = (proba[:, i] >= thresholds[i]).astype(int)
        f1 = f1_score(y_phase_true[:, i], pred, zero_division=0)
        auc = roc_auc_score(y_phase_true[:, i], proba[:, i])
        f1s.append(f1)
        aucs.append(auc)

        mask = y_phase_true[:, i] == 1
        start_idx, end_idx = PHASE_TEMP_PAIRS[i]
        mae = rmse = None
        if mask.sum():
            err = np.abs(
                np.c_[
                    temps_pred_celsius[mask, start_idx] - y_temp_true_celsius[mask, start_idx],
                    temps_pred_celsius[mask, end_idx] - y_temp_true_celsius[mask, end_idx],
                ]
            )
            mae = float(err.mean())
            rmse = float(np.sqrt((err**2).mean()))
            maes.append(mae)
            rmses.append(rmse)

        per_phase[PHASE_NAMES[i]] = {
            "f1": float(f1),
            "auc": float(auc),
            "mae_celsius": mae,
            "rmse_celsius": rmse,
            "n_present": int(mask.sum()),
        }

    return {
        "f1": float(np.mean(f1s)),
        "auc": float(np.mean(aucs)),
        "mae_celsius": float(np.mean(maes)),
        "rmse_celsius": float(np.mean(rmses)),
        "per_phase": per_phase,
    }


def run_group_cv(df, feature_cols, hidden1, hidden2, epochs=157, n_splits=5, seeds=(42,),
                  weighted_regression=False, device=DEVICE):
    """Alloy-grouped K-fold CV. Returns the out-of-fold metrics -- the
    honest estimate of how the model performs on alloys it has never
    seen, which is the real deployment scenario. Pass more than one seed
    to average an ensemble within each fold (see fit_ensemble).

    weighted_regression=True down-weights each row's contribution to the
    regression loss by src.data.add_regression_confidence -- see there for
    what it represents. It never zeroes a row out (floor=0.4 by default),
    and doesn't touch classification (phase presence) at all, only how
    much a temperature reading is trusted during training."""
    from .data import add_regression_confidence, group_kfold, to_arrays, to_confidence_array

    X, y_phase, y_temp, groups = to_arrays(df, feature_cols)
    reg_confidence = to_confidence_array(add_regression_confidence(df)) if weighted_regression else None
    oof_proba = np.zeros((len(X), 4))
    oof_temps = np.zeros((len(X), 8))
    mean = scale = None

    for train_idx, val_idx in group_kfold(df, n_splits):
        Xa, Xb = transform_features(X[train_idx], X[val_idx], feature_cols)
        y_temp_train_scaled, _, mean, scale = scale_targets(y_temp[train_idx], y_temp[val_idx])
        conf_train = None if reg_confidence is None else reg_confidence[train_idx]

        if len(seeds) == 1:
            model = fit_model(Xa, y_phase[train_idx], y_temp_train_scaled, hidden1, hidden2, epochs=epochs,
                               seed=seeds[0], reg_confidence_train=conf_train, device=device)
            proba, temps = model.predict_numpy(Xb)
        else:
            models = fit_ensemble(Xa, y_phase[train_idx], y_temp_train_scaled, hidden1, hidden2, epochs=epochs,
                                   seeds=seeds, reg_confidence_train=conf_train, device=device)
            proba, temps = predict_ensemble(models, Xb)

        oof_proba[val_idx] = proba
        oof_temps[val_idx] = temps

    thresholds = best_thresholds(y_phase, oof_proba)
    return evaluate(y_phase, oof_proba, y_temp, oof_temps, mean, scale, thresholds)
