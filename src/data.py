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
