"""Loading, cleaning, and splitting the CCT dataset.

Source of truth is a single raw file, data/raw/cct_data.xlsx: 1498 rows,
one per (alloy composition, austenitising temperature, bar diameter),
covering a 105-alloy x 14-diameter factorial grid.

Two feature sets are exposed:
- FEATURES_ORIGINAL: every column the original notebook pipeline used.
- FEATURES_CLEAN:    drops columns that carry no information for this
                      dataset (see README for the audit that found each one):
                        * 'Bar diameter (air)' is redundant with
                          'log_cooling' (Spearman correlation = -1.0 exactly)
                        * 'AI' (aluminium) is zero in 98% of rows -- only 2
                          of 105 alloys have it, so it acts as an alloy
                          fingerprint rather than a real predictor
                        * 'P' and 'S' are within-noise flat (std < 0.01)
                          and contribute nothing measurable

Splits are grouped by alloy (composition + austenitising temperature) so a
given steel's 14 diameters never span both train and test/val -- a random
row split leaks the alloy's other 13 rows across the split and inflates
every reported metric.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold, GroupShuffleSplit

RAW_PATH = Path(__file__).resolve().parent.parent / "data" / "raw" / "cct_data.xlsx"

COMPOSITION = ["C", "Si", "Mn", "P", "S", "Cr", "Mo", "Ni", "AI"]
PROCESS = ["Austenised at", "Bar diameter (air)", "log_cooling"]

FEATURES_ORIGINAL = COMPOSITION + PROCESS
FEATURES_CLEAN = [f for f in FEATURES_ORIGINAL if f not in ("Bar diameter (air)", "AI", "P", "S")]

# Classical composition-only metallurgy formulas (all Celsius-based, matching
# this dataset's units -- verified against Austenised-at / Ms ranges, see
# decision.md), added as extra INPUT features rather than as a loss
# constraint. The loss-constraint version was tested and found nearly inert
# (see model.py / README); giving the model the formulas' own estimates as
# features measurably helped in an earlier scratch test.
PRIOR_FEATURES = ["Ms_andrews", "Bs_steven_haynes", "Ae3_andrews", "log_DI_grossmann", "carbon_equivalent"]
FEATURES_CLEAN_PLUS_PRIORS = FEATURES_CLEAN + PRIOR_FEATURES

PHASE_COLS = ["has_f", "has_p", "has_b", "has_m"]
TEMP_COLS = ["Fs", "Ff", "Ps", "Pf", "Bs", "Bf", "Ms", "Mf"]
PHASE_TEMP_PAIRS = [(0, 1), (2, 3), (4, 5), (6, 7)]  # indices into TEMP_COLS


def load_raw(path: Path = RAW_PATH) -> pd.DataFrame:
    """Load the raw sheet, drop exact duplicate rows, tag each row with an
    alloy group id (composition + austenitising temperature)."""
    df = pd.read_excel(path)
    df = df.drop_duplicates().reset_index(drop=True)
    df["alloy"] = df.groupby(COMPOSITION + ["Austenised at"]).ngroup()
    return df


def add_metallurgical_priors(df: pd.DataFrame) -> pd.DataFrame:
    """Andrews (1965) Ms, Steven & Haynes (1956) Bs, Andrews Ae3, Grossmann
    ideal critical diameter, and carbon equivalent -- all composition-only,
    no ML involved, all Celsius. Returns a copy with the new columns added;
    call explicitly (not part of load_raw) so it's opt-in per feature set."""
    df = df.copy()
    C = df["C"].clip(lower=0)
    Si, Mn, Cr, Mo, Ni = df["Si"], df["Mn"], df["Cr"], df["Mo"], df["Ni"]

    df["Ms_andrews"] = 539 - 423 * C - 30.4 * Mn - 17.7 * Ni - 12.1 * Cr - 7.5 * Mo
    df["Bs_steven_haynes"] = 830 - 270 * C - 90 * Mn - 37 * Ni - 70 * Cr - 83 * Mo
    df["Ae3_andrews"] = 912 - 203 * np.sqrt(C) - 15.2 * Ni + 44.7 * Si + 31.5 * Mo
    df["log_DI_grossmann"] = np.log1p(
        C.clip(lower=1e-6) * (1 + 0.64 * Si) * (1 + 4.1 * Mn) * (1 + 2.33 * Cr) * (1 + 3.14 * Mo) * (1 + 0.52 * Ni)
    )
    df["carbon_equivalent"] = C + Mn / 6 + (Cr + Mo) / 5 + Ni / 15
    return df


REGRESSION_CONFIDENCE_FLOOR = 0.4
REGRESSION_CONFIDENCE_FULL_AT = 8


def add_regression_confidence(df: pd.DataFrame, floor: float = REGRESSION_CONFIDENCE_FLOOR,
                               full_at: int = REGRESSION_CONFIDENCE_FULL_AT) -> pd.DataFrame:
    """Per-row, per-phase confidence weight for the regression loss, based
    on how many diameters within that alloy the phase is present at (its
    "window width" -- see decision.md's bainite investigation).

    A phase's start/finish temperature is read off only a handful of
    points on the original CCT diagram when its window is narrow (as few
    as 2-3 diameters for ~21% of bainite's alloys), and that's exactly
    where the curve is measurably noisiest (~4-5x jaggier for bainite than
    for the other phases, even after controlling for window width). This
    down-weights those rows in the regression loss rather than dropping
    them -- every row keeps at least `floor` (default 0.4) of full weight,
    so the sparsest reading still contributes, just less confidently than
    a well-sampled one. Window width is computed from an alloy's own 14
    rows only, so this is safe to compute before any train/val split (no
    leakage across alloys or folds).

    Applies uniformly to all 4 phases (not bainite-specific) since the
    "narrow window -> noisier curve" pattern held, more weakly, for every
    phase -- singling out bainite alone would have been an ad hoc special
    case for a general effect.
    """
    df = df.copy()
    for phase, col in zip(["f", "p", "b", "m"], ["Fs", "Ps", "Bs", "Ms"]):
        present = (df[col] != 0).astype(int)
        window = present.groupby(df["alloy"]).transform("sum")
        confidence = floor + (1 - floor) * np.minimum(window / full_at, 1.0)
        df[f"conf_{phase}"] = np.where(present == 1, confidence, 1.0)  # irrelevant where absent; kept at 1.0
    return df


CONFIDENCE_COLS = ["conf_f", "conf_p", "conf_b", "conf_m"]


def to_confidence_array(df: pd.DataFrame) -> np.ndarray:
    """(N, 4) regression-confidence weights, aligned with PHASE_COLS order.
    Call add_regression_confidence(df) first."""
    return df[CONFIDENCE_COLS].values.astype(np.float32)


def group_train_test_split(df: pd.DataFrame, test_size: float = 0.2, seed: int = 42):
    """Alloy-grouped holdout split: no alloy appears in both halves."""
    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)
    train_idx, test_idx = next(splitter.split(df, groups=df["alloy"]))
    return df.iloc[train_idx].reset_index(drop=True), df.iloc[test_idx].reset_index(drop=True)


def group_kfold(df: pd.DataFrame, n_splits: int = 5):
    """Alloy-grouped K-fold splitter for cross-validation."""
    gkf = GroupKFold(n_splits=n_splits)
    return gkf.split(df, groups=df["alloy"])


def to_arrays(df: pd.DataFrame, feature_cols):
    """Extract model-ready numpy arrays from a dataframe."""
    X = df[feature_cols].values.astype(np.float32)
    y_phase = df[PHASE_COLS].values.astype(np.float32)
    y_temp = df[TEMP_COLS].values.astype(np.float32)
    groups = df["alloy"].values
    return X, y_phase, y_temp, groups
