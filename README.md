## Forecasting Pipeline

### Overview
Time series forecasting pipeline that trains three models per customer and selects the best by RMSE:
- SARIMA (`pmdarima.auto_arima` with exogenous features)
- XGBoost (`XGBRegressor`)
- LightGBM (`LGBMRegressor`)

Outputs per run:
- `results/forecast.csv`: 21-day forecast for each customer
- `results/metrics.csv`: MAE, RMSE, R2 per customer and model

### Project structure
- `train.py` – orchestrates data prep, model training, evaluation, and exports
- `utils/preprocessing.py` – data loading, cleaning, feature utilities
- `utils/evaluation.py` – metrics
- `models/sarima.py` – SARIMA (pmdarima auto_arima)
- `models/xgb.py` – XGBoost model
- `models/lgbm.py` – LightGBM model
- `data/` – training data (not tracked)
- `results/` – generated forecasts and metrics

### Prerequisites
- Recommended: Conda (for a clean Python 3.11 environment)

### Quickstart (recommended: conda, Python 3.11)
```bash
git clone <this-repo>
cd Forecasting
conda env create -f environment.yml
conda activate forecasting-py311
python train.py
```

### Alternative setup (pip, Python 3.11)
If you prefer pip, ensure Python 3.11, then:
```bash
pip install -r requirements.txt
python train.py
```

### Data format
Place your training CSV at `data/train set.csv` with:
- Separator: `;`
- Columns:
  - `DATE` (string) – format: `dd/mm/YYYY`
  - `CUSTOMER` (string)
  - `QUANTITY` (non-negative integer)

The pipeline will:
- Parse dates with day-first (`%d/%m/%Y`)
- Fill missing dates between min/max per customer with zeros
- Create calendar/holiday features

### Outputs
- `results/forecast.csv`
  - Columns: `DATE`, `CUSTOMER`, `PREDICTED_QUANTITY`
- `results/metrics.csv`
  - Columns: `CUSTOMER`, `MODEL`, `MAE`, `RMSE`, `R2`
