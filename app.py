"""
Air Passengers Forecasting - Production API
=============================================
FastAPI service serving SARIMA forecasts of monthly airline passengers.

Endpoints
---------
GET  /                   -> web UI (index.html)
GET  /health             -> liveness + model metrics
GET  /api/history        -> full historical series
POST /api/forecast       -> {"steps": int 1-60} -> forecast + 95% CI
GET  /api/decompose      -> trend/seasonal/residual components

Run: uvicorn app:app --host 0.0.0.0 --port 8000
"""

import logging
import pickle
import warnings
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from statsmodels.tsa.seasonal import seasonal_decompose
from statsmodels.tsa.statespace.sarimax import SARIMAX

warnings.filterwarnings("ignore")
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("app")

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"

STATE: dict = {"ready": False}


def load_artifacts() -> None:
    for name in ("sarima_params.pkl", "history.pkl", "metrics.pkl"):
        path = MODELS_DIR / name
        if not path.exists():
            raise FileNotFoundError(f"Missing artifact: {path}. Run train.py first.")

    with open(MODELS_DIR / "sarima_params.pkl", "rb") as f:
        spec = pickle.load(f)
    with open(MODELS_DIR / "history.pkl", "rb") as f:
        history: pd.Series = pickle.load(f)
    with open(MODELS_DIR / "metrics.pkl", "rb") as f:
        metrics: dict = pickle.load(f)

    # Reconstruct the fitted state-space model from persisted parameters
    model = SARIMAX(np.log(history), order=spec["order"],
                    seasonal_order=spec["seasonal_order"]).smooth(spec["params"])

    STATE.update(model=model, history=history, metrics=metrics, spec=spec, ready=True)
    log.info("Model reconstructed: SARIMA%s x %s on %d observations",
             spec["order"], spec["seasonal_order"], len(history))


@asynccontextmanager
async def lifespan(app: FastAPI):
    load_artifacts()
    yield
    STATE.clear()


app = FastAPI(
    title="Air Passengers Forecast API",
    description="SARIMA(2,1,1)(1,0,3,12) on log scale. Holdout MAPE 4.31%.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


class ForecastRequest(BaseModel):
    steps: int = Field(24, ge=1, le=60, description="Months to forecast ahead (1-60)")


@app.get("/health")
def health():
    return {
        "status": "ok" if STATE.get("ready") else "loading",
        "observations": len(STATE.get("history", [])),
        "model": "SARIMA(2,1,1)(1,0,3,12) log-scale",
        "holdout_metrics": STATE.get("metrics", {}),
        "version": app.version,
    }


@app.get("/api/history")
def get_history():
    s: pd.Series = STATE["history"]
    return {
        "count": len(s),
        "start": s.index.min().strftime("%Y-%m"),
        "end": s.index.max().strftime("%Y-%m"),
        "series": [{"month": d.strftime("%Y-%m"), "passengers": int(v)} for d, v in s.items()],
    }


@app.post("/api/forecast")
def forecast(req: ForecastRequest):
    model = STATE["model"]
    fc = model.get_forecast(req.steps)
    mean = np.exp(fc.predicted_mean)
    ci = np.exp(fc.conf_int(alpha=0.05))  # 95% CI, back-transformed

    return {
        "steps": req.steps,
        "model": "SARIMA(2,1,1)(1,0,3,12) log-scale",
        "holdout_mape_pct": STATE["metrics"]["mape_pct"],
        "forecast": [
            {
                "month": d.strftime("%Y-%m"),
                "passengers": round(float(m), 1),
                "lower_95": round(float(lo), 1),
                "upper_95": round(float(hi), 1),
            }
            for d, m, lo, hi in zip(mean.index, mean.values, ci.iloc[:, 0].values, ci.iloc[:, 1].values)
        ],
    }


@app.get("/api/decompose")
def decompose():
    s: pd.Series = STATE["history"]
    result = seasonal_decompose(s, model="multiplicative", period=12)

    def serialize(comp: pd.Series) -> list:
        return [
            {"month": d.strftime("%Y-%m"), "value": None if pd.isna(v) else round(float(v), 4)}
            for d, v in comp.items()
        ]

    return {
        "model": "multiplicative",
        "period": 12,
        "trend": serialize(result.trend),
        "seasonal": serialize(result.seasonal),
        "residual": serialize(result.resid),
    }


@app.get("/")
def index():
    return FileResponse(BASE_DIR / "index.html")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=8000)
