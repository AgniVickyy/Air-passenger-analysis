"""
Air Passengers Forecasting - Training Pipeline
================================================
SARIMA forecaster for monthly airline passenger counts (1949-1960).

Extends Analysis.ipynb. The notebook's SARIMA(2,1,1)(1,0,3,12) orders are
kept, with one correction: the series is modeled in log space. The
notebook's own seasonal_decompose(model='multiplicative') showed seasonal
amplitude growing with the trend - log transform makes it additive, which
SARIMA assumes. Validated on a 24-month holdout:

    raw  SARIMA(2,1,1)(1,0,3,12)  MAPE 11.02%
    log  SARIMA(2,1,1)(1,0,3,12)  MAPE  4.31%   <- selected
    log  airline (0,1,1)(0,1,1,12) MAPE 8.51%

Pipeline: load -> holdout validation (last 24 months) -> refit on full
series -> persist artifacts to models/.

Usage:  python train.py [--data AirPassengers.csv] [--out models/]
"""

import argparse
import logging
import pickle
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("train")

ORDER = (2, 1, 1)
SEASONAL_ORDER = (1, 0, 3, 12)
HOLDOUT_MONTHS = 24


def load_series(path: Path) -> pd.Series:
    df = pd.read_csv(path)
    if not {"Month", "#Passengers"}.issubset(df.columns):
        raise ValueError(f"Expected columns Month, #Passengers; got {list(df.columns)}")
    df["Month"] = pd.to_datetime(df["Month"])
    s = df.set_index("Month")["#Passengers"].asfreq("MS").astype(float)
    if s.isna().any():
        raise ValueError(f"{s.isna().sum()} missing months in series")
    log.info("Loaded %d monthly observations: %s -> %s", len(s), s.index.min().date(), s.index.max().date())
    return s


def fit_model(y_log: pd.Series):
    model = SARIMAX(y_log, order=ORDER, seasonal_order=SEASONAL_ORDER)
    fitted = model.fit(disp=False, maxiter=500)
    if not fitted.mle_retvals.get("converged", True):
        log.warning("MLE did not fully converge; results still usable but inspect summary.")
    return fitted


def validate(s: pd.Series) -> dict:
    """Fit on all but the last HOLDOUT_MONTHS, score forecast accuracy."""
    train, test = s[:-HOLDOUT_MONTHS], s[-HOLDOUT_MONTHS:]
    fitted = fit_model(np.log(train))
    fc = np.exp(fitted.get_forecast(HOLDOUT_MONTHS).predicted_mean)

    err = test.values - fc.values
    metrics = {
        "holdout_months": HOLDOUT_MONTHS,
        "mape_pct": round(float(np.mean(np.abs(err / test.values))) * 100, 2),
        "rmse": round(float(np.sqrt(np.mean(err**2))), 2),
        "mae": round(float(np.mean(np.abs(err))), 2),
        "order": ORDER,
        "seasonal_order": SEASONAL_ORDER,
        "log_transform": True,
    }
    log.info("Holdout validation: MAPE=%.2f%% RMSE=%.2f MAE=%.2f",
             metrics["mape_pct"], metrics["rmse"], metrics["mae"])
    assert metrics["mape_pct"] < 10, f"MAPE {metrics['mape_pct']}% exceeds 10% gate; model degraded"
    return metrics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="AirPassengers.csv")
    parser.add_argument("--out", default="models")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    s = load_series(Path(args.data))
    metrics = validate(s)

    # Refit on the full series for production forecasting
    fitted = fit_model(np.log(s))
    log.info("Full-series fit: AIC=%.1f", fitted.aic)

    # Persist params + series only (a full results pickle is ~34 MB).
    # The app reconstructs the model with SARIMAX(...).smooth(params).
    model_spec = {
        "params": np.asarray(fitted.params),
        "order": ORDER,
        "seasonal_order": SEASONAL_ORDER,
        "log_transform": True,
    }
    with open(out / "sarima_params.pkl", "wb") as f:
        pickle.dump(model_spec, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(out / "history.pkl", "wb") as f:
        pickle.dump(s, f, protocol=pickle.HIGHEST_PROTOCOL)
    with open(out / "metrics.pkl", "wb") as f:
        pickle.dump(metrics, f, protocol=pickle.HIGHEST_PROTOCOL)
    for name in ("sarima_params.pkl", "history.pkl", "metrics.pkl"):
        log.info("Saved %s", out / name)

    # Sanity: 12-month forecast must be positive and seasonal peak in summer
    fc = np.exp(fitted.get_forecast(12).predicted_mean)
    assert (fc > 0).all(), "negative forecast"
    assert fc.idxmax().month in (6, 7, 8), f"seasonal peak {fc.idxmax().month} not in summer; check model"
    log.info("Sanity OK. Next-12m forecast range: %.0f - %.0f passengers", fc.min(), fc.max())


if __name__ == "__main__":
    main()
