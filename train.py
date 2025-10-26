import warnings
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

import pandas as pd
from models.sarima import train_sarima, forecast_sarima
from models.xgb import train_xgb, forecast_xgb
from models.lgbm import train_lgbm, forecast_lgbm
from utils.preprocessing import load_and_prepare_data, split_by_customer, fr_holidays, postprocess_predictions
from utils.evaluation import evaluate_model



if __name__ == "__main__":

    print("🚀 Starting training pipeline...")

    df = load_and_prepare_data('data/train set.csv')
    series = split_by_customer(df)

    all_forecasts = []
    metrics_summary = []

    for customer, data in series.items():
        print(f"\n Processing customer: {customer}")
        
        holidays = fr_holidays(data)
        y = data["QUANTITY"]
        X = pd.DataFrame({
            "year": data["DATE"].dt.year,
            "month": data["DATE"].dt.month,
            "week": data["DATE"].dt.isocalendar().week.astype(int),
            "quarter": data["DATE"].dt.quarter,
            "day_of_week": data["DATE"].dt.dayofweek,
            "day_of_year": data["DATE"].dt.dayofyear,
            "is_weekend": (data["DATE"].dt.dayofweek >= 5).astype(int),
            "is_holiday": data["DATE"].isin(holidays).astype(int)
        })

        X_train, X_test = X[:-21], X[-21:]
        y_train, y_test = y[:-21], y[-21:]

        future_dates = pd.date_range("2023-06-05", "2023-06-25", freq="D")
        X_future = pd.DataFrame({
            "year": future_dates.year,
            "month": future_dates.month,
            "week": future_dates.isocalendar().week,
            "quarter": future_dates.quarter,
            "day_of_week": future_dates.dayofweek,
            "day_of_year": future_dates.dayofyear,
            "is_weekend": (future_dates.dayofweek >= 5).astype(int),
            "is_holiday": future_dates.isin(holidays).astype(int)
        }, index=future_dates)

        # --------------------------
        # 🔹 1. SARIMA
        # --------------------------
        sarima_model = train_sarima(y_train, X=X_train[["is_weekend", "is_holiday"]])
        sarima_preds = forecast_sarima(sarima_model, n_periods=21, X=X_test[["is_weekend", "is_holiday"]])
        sarima_metrics = evaluate_model(y_test, sarima_preds)
        metrics_summary.append([customer, "SARIMA", sarima_metrics['MAE'], sarima_metrics['RMSE'], sarima_metrics['R2']])

        # --------------------------
        # 🔹 2. XGBoost
        # --------------------------
        xgb_model = train_xgb(X_train, y_train)
        xgb_preds = forecast_xgb(xgb_model, X_test)
        xgb_metrics = evaluate_model(y_test, xgb_preds)
        metrics_summary.append([customer, "XGBoost", xgb_metrics['MAE'], xgb_metrics['RMSE'], xgb_metrics['R2']])

        # --------------------------
        # 🔹 3. LightGBM
        # --------------------------
        lgbm_model = train_lgbm(X_train, y_train)
        lgbm_preds = forecast_lgbm(lgbm_model, X_test)
        lgbm_metrics = evaluate_model(y_test, lgbm_preds)
        metrics_summary.append([customer, "LightGBM", lgbm_metrics['MAE'], lgbm_metrics['RMSE'], lgbm_metrics['R2']])

        # --------------------------
        # 🔹 Comparaison des modèles
        # --------------------------
        best_model_name = min(
            [("SARIMA", sarima_metrics["RMSE"]), ("XGBoost", xgb_metrics["RMSE"]), ("LightGBM", lgbm_metrics["RMSE"])],
            key=lambda x: x[1]
        )[0]
        print(f"Best model for {customer}: {best_model_name}")

        if best_model_name == "SARIMA":
            final_model = sarima_model
            future_preds = forecast_sarima(final_model, n_periods=21, X=X_future[["is_weekend", "is_holiday"]])
        elif best_model_name == "XGBoost":
            final_model = xgb_model
            future_preds = forecast_xgb(final_model, X_future)
        else:
            final_model = lgbm_model
            future_preds = forecast_lgbm(final_model, X_future)

        future_preds = postprocess_predictions(future_preds)

        df_forecast = pd.DataFrame({
            "DATE": future_dates,
            "CUSTOMER": customer,
            "PREDICTED_QUANTITY": future_preds
        })
        all_forecasts.append(df_forecast)

    # --------------------------
    # 🔹 Export des résultats
    # --------------------------
    final_forecast = pd.concat(all_forecasts)
    final_forecast.to_csv("results/forecast.csv", index=False)
    print("\nForecast saved to results/forecast.csv")

    metrics_df = pd.DataFrame(metrics_summary, columns=["CUSTOMER", "MODEL", "MAE", "RMSE", "R2"])
    metrics_df.to_csv("results/metrics.csv", index=False)
    print("Metrics saved to results/metrics.csv")