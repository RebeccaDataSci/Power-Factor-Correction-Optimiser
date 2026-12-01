"""
Load forecasting for the capacitor bank controller.

What is forecast
----------------
`need` = total_kvar - 0.3 * total_kw : the reactive power (kvar) that the
capacitor bank must cancel to stay at the Eskom 30% limit. The controller
reads one number, `need`, so the forecaster predicts that one number.

Two targets are supported:
  * target5  : need exactly 5 minutes ahead
  * target10 : the AVERAGE need over the next 10 minutes (t+1 ... t+10).
               This is what the controller actually needs: the bill depends
               on half-hour totals, and a single minute's value is dominated
               by short start-up spikes that are not predictable.

Rules that keep the evaluation honest
-------------------------------------
* Every feature uses only information up to time t (lags and trailing
  windows, never centred or forward-looking ones).
* The data is split by TIME, never shuffled:
      train = June, validation = July, test = August.
* Models predict the CHANGE (target - need) and the current need is added
  back. The change is the part that cannot be read off the current value.
* Every model is compared with persistence ("the future looks like now").

Usage
-----
    from forecast import *
    df = load_data()
    data, X_cols = make_dataset(df, target="target10", extended=True)
    train, val, test = split_by_month(data)
    model = fit_hgb(train, X_cols, "target10")
    pred = predict(model, val, X_cols)
    model_scores(val, pred, "target10")
"""
import subprocess
import sys
from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cost import KVARH_PER_KWH_LIMIT

ROOT = Path(__file__).resolve().parent.parent
DATA_FILE = ROOT / "data" / "plant_load.csv"

HORIZON = 5       # minutes ahead for target5
WINDOW = 10       # minutes averaged for target10
STEP_KVAR = 200   # one capacitor step; a "big change" is a move larger than this

TRAIN = ("2026-06-01", "2026-06-30")
VAL = ("2026-07-01", "2026-07-31")
TEST = ("2026-08-01", "2026-08-31")


# ----------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------
def load_data() -> pd.DataFrame:
    """Load the simulated plant data, generating it first if it is missing
    (the simulator uses a fixed random seed, so the data is always the same)."""
    if not DATA_FILE.exists():
        subprocess.run([sys.executable, str(ROOT / "src" / "simulate.py")], cwd=ROOT, check=True)
    return pd.read_csv(DATA_FILE, parse_dates=["timestamp"]).set_index("timestamp")


def add_need_and_targets(df: pd.DataFrame) -> pd.DataFrame:
    """Add `need`, `target5` and `target10`. Rows at the end that have no
    future value are left as NaN and removed later by make_dataset."""
    df = df.copy()
    df["need"] = df["total_kvar"] - KVARH_PER_KWH_LIMIT * df["total_kw"]
    df["target5"] = df["need"].shift(-HORIZON)
    # mean of need over t+1 ... t+WINDOW: the rolling mean ending at t+WINDOW, moved back to t
    df["target10"] = df["need"].rolling(WINDOW).mean().shift(-WINDOW)
    return df


# ----------------------------------------------------------------------
# Features
# ----------------------------------------------------------------------
def mins_since_true(s: pd.Series, cap: int = 720) -> pd.Series:
    """Minutes since boolean series s was last True (0 on a minute where it is True)."""
    group = s.astype(int).cumsum()  # a new group starts each time s is True
    return s.groupby(group).cumcount().clip(upper=cap)


def build_features(df: pd.DataFrame, extended: bool = True) -> pd.DataFrame:
    """Features for each minute t, built only from the past.

    base (extended=False):
        need now and a few minutes ago, trailing means and spread, kW now,
        each unit's on/off state and minutes since it last switched,
        number of units on, minute of day, day of week.
    extended (extended=True) adds:
        a 60-minute mean, for each unit the minutes since it last ran and
        since it last STARTED, minutes since the last crane burst (a matte
        tap leaves a crane burst; a crushing campaign follows about two
        hours later), crane activity in the last 30 minutes, crushers running.
    """
    unit_cols = [c for c in df.columns if c.endswith("_on") and c != "n_units_on"]
    feat = pd.DataFrame(index=df.index)

    for k in [0, 1, 2, 5, 10, 30]:
        feat[f"need_lag{k}"] = df["need"].shift(k)
    for w in ([5, 15, 60] if extended else [5, 15]):
        feat[f"need_mean{w}"] = df["need"].rolling(w).mean()
    feat["need_std15"] = df["need"].rolling(15).std()
    feat["need_change5"] = df["need"] - df["need"].shift(5)
    feat["kw_now"] = df["total_kw"]

    for c in unit_cols:
        name = c.replace("_on", "")
        s = df[c].astype(bool)
        feat[c] = df[c]
        changed = (df[c].diff().fillna(0) != 0).cumsum()  # new group each time the unit switches
        feat[f"{name}_mins_since_change"] = df[c].groupby(changed).cumcount().clip(upper=180)
        if extended:
            feat[f"{name}_mins_since_on"] = mins_since_true(s)
            feat[f"{name}_mins_since_start"] = mins_since_true(s & ~s.shift(1, fill_value=False))

    if extended:
        crane = df["matte_crane_on"]
        burst = crane.rolling(10).sum().fillna(0) >= 5
        feat["mins_since_crane_burst"] = mins_since_true(burst)
        feat["crane_on_last30"] = crane.rolling(30).sum()
        feat["n_crushers_on"] = df["primary_crusher_on"] + df["secondary_crusher_on"]

    feat["n_units_on"] = df["n_units_on"]
    feat["minute_of_day"] = df.index.hour * 60 + df.index.minute
    feat["day_of_week"] = df.index.day_of_week
    return feat


def make_dataset(df: pd.DataFrame, target: str = "target10", extended: bool = True):
    """Features + need + target, with rows that lack history or a future value
    removed. Returns (data, X_cols). `df` must come from load_data()."""
    df = add_need_and_targets(df)
    feat = build_features(df, extended=extended)
    data = feat.join(df[["need", target]]).dropna()
    return data, list(feat.columns)


def split_by_month(data: pd.DataFrame):
    """Split by time: June (train), July (validation), August (test)."""
    return data.loc[TRAIN[0]:TRAIN[1]], data.loc[VAL[0]:VAL[1]], data.loc[TEST[0]:TEST[1]]


# ----------------------------------------------------------------------
# Models and scoring
# ----------------------------------------------------------------------
def fit_hgb(train: pd.DataFrame, X_cols, target: str, **kwargs) -> HistGradientBoostingRegressor:
    """Gradient boosting that predicts the CHANGE (target - need)."""
    params = dict(max_iter=300, learning_rate=0.05, random_state=0)
    params.update(kwargs)
    return HistGradientBoostingRegressor(**params).fit(train[X_cols], train[target] - train["need"])


def fit_ridge(train: pd.DataFrame, X_cols, target: str, alpha: float = 1.0):
    """Ridge regression (a linear model) that predicts the change."""
    model = make_pipeline(StandardScaler(), Ridge(alpha=alpha))
    return model.fit(train[X_cols], train[target] - train["need"])


def predict(model, d: pd.DataFrame, X_cols) -> pd.Series:
    """Forecast of the target: current need plus the predicted change."""
    return d["need"] + model.predict(d[X_cols])


def model_scores(d: pd.DataFrame, pred, target: str = "target5", step: float = STEP_KVAR) -> dict:
    """MAE over all rows, and MAE over 'big change' rows (where the target
    differs from the current need by more than one capacitor step)."""
    err = (d[target] - pred).abs()
    big = (d[target] - d["need"]).abs() > step
    return {"MAE_all": round(float(err.mean()), 1), "MAE_big_changes": round(float(err[big].mean()), 1)}


def persistence_scores(d: pd.DataFrame, target: str = "target5", step: float = STEP_KVAR) -> dict:
    """The baseline: predict that the target equals the current need."""
    out = model_scores(d, d["need"], target, step)
    big = (d[target] - d["need"]).abs() > step
    return {"rows": len(d), **out, "pct_big_changes": round(float(100 * big.mean()), 1)}


# ----------------------------------------------------------------------
def _self_test():
    # mins_since_true: 0 on a True minute, then counts up
    s = pd.Series([False, True, False, False, True, False])
    assert mins_since_true(s).tolist() == [0, 0, 1, 2, 0, 1]
    # targets: row 0's target5 is need in row 5; target10 is the mean of rows 1..10
    df = load_data()
    d = add_need_and_targets(df)
    assert d["target5"].iloc[0] == d["need"].iloc[HORIZON]
    assert abs(d["target10"].iloc[0] - d["need"].iloc[1:11].mean()) < 1e-9
    # no feature looks forward: a feature at time t must not change if the future is changed
    cut = d.iloc[:5000].copy()
    altered = d.iloc[:5000].copy()
    altered.iloc[3000:, altered.columns.get_loc("total_kvar")] += 999
    altered["need"] = altered["total_kvar"] - KVARH_PER_KWH_LIMIT * altered["total_kw"]
    f1, f2 = build_features(cut), build_features(altered)
    assert f1.iloc[:3000].equals(f2.iloc[:3000]), "a feature uses future information"
    print("forecast.py self-test passed")


if __name__ == "__main__":
    _self_test()
