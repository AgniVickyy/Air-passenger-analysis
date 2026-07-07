# AirCast — Air Passengers Forecasting

Production-grade SARIMA forecasting service built on the classic Air Passengers dataset (monthly totals, 1949–1960, 144 observations). Completes and extends the analysis in `Analysis.ipynb`.

## Model

The notebook's SARIMA(2,1,1)(1,0,3,12) orders are kept, with one correction: the series is fit in **log space**. The notebook's own `seasonal_decompose(model='multiplicative')` showed seasonal amplitude growing with the trend — log transform makes it additive, which SARIMA assumes.

Validated on a 24-month holdout (train 1949–1958, test 1959–1960):

| Specification | MAPE |
|---|---|
| raw SARIMA(2,1,1)(1,0,3,12) — notebook | 11.02% |
| log SARIMA(1,1,1)(1,1,1,12) | 7.71% |
| log airline (0,1,1)(0,1,1,12) | 8.51% |
| **log SARIMA(2,1,1)(1,0,3,12) — selected** | **4.31%** |

`train.py` enforces a <10% MAPE quality gate and sanity checks (positive forecasts, seasonal peak in summer) — training fails loudly if the model degrades.

## Artifact strategy

A pickled statsmodels results object is ~34 MB (it embeds data copies). Instead, `train.py` persists only the fitted **parameters** (265 bytes) plus the series; `app.py` reconstructs the state-space model at startup via `SARIMAX(...).smooth(params)` in ~0.1 s. Identical forecasts, 5 orders of magnitude smaller.

## Project structure

```
Air_passenger_Analysis/
├── AirPassengers.csv        # dataset (144 monthly observations)
├── Analysis.ipynb           # original analysis notebook
├── train.py                 # training pipeline → models/*.pkl
├── app.py                   # FastAPI service
├── index.html               # web UI (interactive Chart.js forecast with CI band)
├── models/
│   ├── sarima_params.pkl    # fitted parameters
│   ├── history.pkl          # the time series
│   └── metrics.pkl          # holdout metrics
├── tests/test_app.py        # pytest suite
├── requirements.txt
├── Dockerfile
└── .dockerignore
```

## Quickstart (local)

```bash
pip install -r requirements.txt
python train.py                  # regenerates models/ with validation gate
uvicorn app:app --port 8000      # http://localhost:8000
```

## Docker

```bash
docker build -t airpassengers-forecast .
docker run -p 8000:8000 airpassengers-forecast
```

## API

| Method | Path | Description |
|---|---|---|
| GET | `/` | Web UI — forecast chart with 95% CI band, adjustable 6–60 month horizon |
| GET | `/health` | Liveness + holdout metrics |
| GET | `/api/history` | Full historical series |
| POST | `/api/forecast` | `{"steps": 24}` → forecast + 95% CI (1–60 months) |
| GET | `/api/decompose` | Trend / seasonal / residual components |

```bash
curl -s -X POST localhost:8000/api/forecast \
  -H 'Content-Type: application/json' -d '{"steps": 12}'
```

Swagger docs at `/docs`.

## Tests

```bash
pytest tests/ -v
```

Covers: health, history integrity, forecast shape/CI ordering/positivity, seasonality (summer peak) and trend continuation, input validation (422), decomposition, UI serving.

## Trade-offs & limitations

- **Fixed orders, not auto-selected**: (2,1,1)(1,0,3,12) was validated on holdout; if the data changes, rerun candidate comparison (or add `pmdarima.auto_arima`) rather than trusting these orders.
- **CI width grows with horizon**: past ~24 months the 95% band is wide enough that point forecasts are decorative. The API caps at 60 months deliberately.
- **Stationary-world assumption**: SARIMA extrapolates 1949–1960 dynamics. Structural breaks (jet aircraft, deregulation) are invisible to it — standard limitation of the classic dataset.
