import numpy as np
import pandas as pd
import joblib
import time
from datetime import timedelta
import tensorflow as tf
from sklearn.metrics import mean_absolute_error, mean_squared_error


from weather_price_prediction import (
    load_config,
    load_prices_range,
    load_weather_raw,
    build_dataset,
)

def main():
    total_start = time.time()

    # ------------------ LOAD CONFIG ------------------
    CFG_PATH = (
        "/Users/claas-christophheitzhausen/Desktop/Master thesis/"
        "Code Lehrstuhl/battery-trading-master/battery-trading/Data_Fetch/Weather/"
        "config_price_weathercube.json"
    )
    print(f"Loading config from: {CFG_PATH}")
    cfg = load_config(CFG_PATH)

    cfg_data  = cfg["data"]
    cfg_prep  = cfg["preprocessing"]
    cfg_train = cfg["training"]
    cfg_out   = cfg["output"]

    prices_csv = cfg_data["prices_csv"]
    weather_csv = cfg_data["weather_csv"]
    start_date = cfg_data["start_date"]
    end_date = cfg_data["end_date"]
    price_col_name = cfg_data["price_col_name"]
    weather_feature_cols = cfg_data["weather_feature_cols"]

    input_length = int(cfg_prep["input_length_hours"])
    forecast_horizon = int(cfg_prep["forecast_horizon_hours"])
    add_cal_features = bool(cfg_prep.get("add_calendar_features", True))
    normalize_features = bool(cfg_prep.get("normalize_features", True))

    model_save_path = cfg_out["save_model_path"]

    # Scaler paths (must match your reconstructed files)
    price_feature_scaler_path = cfg_out.get("price_feature_scaler_path", "price_feature_scaler.joblib")
    weather_scaler_path = cfg_out.get("weather_scaler_path", "weather_scaler.joblib")
    price_target_scaler_path = cfg_out.get("price_target_scaler_path", "price_target_scaler.joblib")

    # ------------------ LOAD MODEL & SCALERS ------------------
    print(f"\nLoading model from: {model_save_path}")
    model = tf.keras.models.load_model(model_save_path)

    if normalize_features:
        print("Loading scalers...")
        price_feature_scaler = joblib.load(price_feature_scaler_path)
        weather_scaler = joblib.load(weather_scaler_path)
        price_target_scaler = joblib.load(price_target_scaler_path)
    else:
        price_feature_scaler = None
        weather_scaler = None
        price_target_scaler = None

    # ------------------ LOAD DATA ------------------
    print("\nLoading price data...")
    t_load_prices = time.time()
    prices = load_prices_range(prices_csv, start_date, end_date, price_col_name)
    print(f"Price data loaded in {time.time() - t_load_prices:.2f} seconds. "
          f"{len(prices)} hours in the period.")

    print("\nLoading weather data...")
    t_load_weather = time.time()
    weather_raw = load_weather_raw(weather_csv)
    print(f"Weather data loaded in {time.time() - t_load_weather:.2f} seconds. "
          f"{len(weather_raw)} rows.")

    # ------------------ BUILD DATASET (UNSCALED, FULL PERIOD) ------------------
    print("\nBuilding dataset (build_dataset) – depending on size, this may take a few seconds...")
    t_build = time.time()
    (
        X_price,
        X_weather,
        y,
        anchor_times,
        num_blocks,
        num_weather_vars,
        calendar_cols,
    ) = build_dataset(
        prices=prices,
        weather=weather_raw,
        weather_feature_cols=weather_feature_cols,
        input_length=input_length,
        forecast_horizon=forecast_horizon,
        start_date=start_date,
        end_date=end_date,
        add_cal_features=add_cal_features,
    )
    print(f"Dataset finished in {time.time() - t_build:.2f} seconds.")
    print(f"Total samples: {X_price.shape[0]}")

    # ------------------ TIME WINDOW FOR EVALUATION (LAST 6 MONTHS) ------------------
    end_dt = pd.to_datetime(end_date, utc=True)
    eval_start_dt = end_dt - pd.DateOffset(months=6)

    print(f"\nEvaluation period (anchor times): {eval_start_dt} to {end_dt}")
    anchor_times = pd.to_datetime(anchor_times)

    mask = (anchor_times >= eval_start_dt) & (anchor_times < end_dt)

    Xp_eval = X_price[mask]
    Xw_eval = X_weather[mask]
    y_eval = y[mask]
    anchor_eval = anchor_times[mask]

    n_eval = Xp_eval.shape[0]
    print(f"Samples in evaluation period: {n_eval}")
    if n_eval == 0:
        raise RuntimeError("No samples found in the selected evaluation period. Check dates/mask.")

    # ------------------ SCALE FEATURES ------------------
    print("\nScaling features...")
    t_scale = time.time()

    if normalize_features:
        # Price features
        price_feature_dim = Xp_eval.shape[2]
        print("  -> Price features...")
        ts_p = time.time()
        Xp_eval_scaled = price_feature_scaler.transform(
            Xp_eval.reshape(-1, price_feature_dim)
        ).reshape(Xp_eval.shape)
        print(f"     Price scaling: {time.time() - ts_p:.2f} seconds")

        # Weather features
        print("  -> Weather features...")
        ts_w = time.time()
        n_eval, H, D = Xw_eval.shape
        assert D == num_blocks * num_weather_vars, "X_weather shape does not match num_blocks*num_weather_vars"

        num_vars = num_weather_vars
        num_blocks_check = D // num_vars
        assert num_blocks_check == num_blocks, "Inconsistent number of blocks."

        Xw_reshaped = Xw_eval.reshape(n_eval, H, num_blocks, num_vars)
        Xw_flat = Xw_reshaped.reshape(-1, num_vars)

        Xw_flat_scaled = weather_scaler.transform(Xw_flat)
        Xw_eval_scaled = Xw_flat_scaled.reshape(n_eval, H, num_blocks * num_vars)
        print(f"     Weather scaling: {time.time() - ts_w:.2f} seconds")
    else:
        Xp_eval_scaled = Xp_eval
        Xw_eval_scaled = Xw_eval

    print(f"Total scaling time: {time.time() - t_scale:.2f} seconds.")

    # ------------------ PREDICTIONS FOR ALL WINDOWS ------------------
    print("\nComputing predictions for all evaluation windows...")
    t_pred = time.time()
    y_pred_scaled = model.predict(
        {"price_input": Xp_eval_scaled, "weather_input": Xw_eval_scaled},
        batch_size=64,
        verbose=1,
    )
    print(f"Model prediction took {time.time() - t_pred:.2f} seconds.")

    if normalize_features and price_target_scaler is not None:
        y_pred = price_target_scaler.inverse_transform(
            y_pred_scaled.reshape(-1, 1)
        ).reshape(y_pred_scaled.shape)
    else:
        y_pred = y_pred_scaled

    y_true = y_eval

    # ------------------ MAE/RMSE OVERALL & PER HORIZON ------------------
    print("\nComputing metrics (MAE/RMSE)...")
    t_metrics = time.time()

    mae_global = mean_absolute_error(y_true.flatten(), y_pred.flatten())
    rmse_global = np.sqrt(mean_squared_error(y_true.flatten(), y_pred.flatten()))

    print(f"\nOverall MAE across all windows/horizons:  {mae_global:.3f} EUR/MWh")
    print(f"Overall RMSE across all windows/horizons: {rmse_global:.3f} EUR/MWh\n")

    print("MAE by horizon (h+1 ... h+{}):".format(forecast_horizon))
    horizon_mae = []
    for h in range(forecast_horizon):
        mae_h = mean_absolute_error(y_true[:, h], y_pred[:, h])
        horizon_mae.append(mae_h)
        print(f"h+{h+1:2d}: MAE = {mae_h:.3f} EUR/MWh")

    print(f"\nMetric computation took {time.time() - t_metrics:.2f} seconds.")

    # ------------------ SAVE RESULTS AS TIME SERIES ------------------
    print("\nBuilding DataFrame with time index (forecast vs. actual)...")
    t_df = time.time()
    rows = []
    for i in range(n_eval):
        t_anchor = anchor_eval[i]
        for h in range(1, forecast_horizon + 1):
            target_time = t_anchor + timedelta(hours=h)
            rows.append(
                {
                    "forecast_start_time": t_anchor,
                    "forecast_hour_ahead": h,
                    "target_time": target_time,
                    "actual_price_EUR_per_MWh": float(y_true[i, h-1]),
                    "predicted_price_EUR_per_MWh": float(y_pred[i, h-1]),
                }
            )

    eval_df = pd.DataFrame(rows)
    eval_df = eval_df.sort_values(["forecast_start_time", "forecast_hour_ahead"])
    print(f"DataFrame built in {time.time() - t_df:.2f} seconds. "
          f"{len(eval_df)} rows.")

    out_csv = cfg_out.get("evaluation_predictions_csv", "evaluation_6months_forecasts.csv")
    eval_df.to_csv(out_csv, index=False)
    print(f"\nDetailed results saved to: {out_csv}")

    # ------------------ OPTIONAL: PLOT A FEW WINDOWS ------------------
    try:
        import matplotlib.pyplot as plt

        print("\nCreating example plots (points, no lines)...")
        num_examples_to_plot = min(5, n_eval)
        idx = np.linspace(0, n_eval - 1, num_examples_to_plot, dtype=int)

        for j, i in enumerate(idx, start=1):
            t_anchor = anchor_eval[i]
            time_index = pd.date_range(
                t_anchor + timedelta(hours=1),
                t_anchor + timedelta(hours=forecast_horizon),
                freq="h",
                tz="UTC",
            )

            plt.figure(figsize=(10, 4))
            plt.scatter(time_index, y_true[i], label="Actual price", s=15)
            plt.scatter(time_index, y_pred[i], label="Forecast", s=15)
            plt.title(f"Window {i} – Anchor {t_anchor} – {forecast_horizon}h forecast")
            plt.xlabel("Time")
            plt.ylabel("Price [EUR/MWh]")
            plt.legend()
            plt.tight_layout()
            plt.show()
    except ImportError:
        print("matplotlib not available – skipping plots.")

    print(f"\nTOTAL RUNTIME: {time.time() - total_start:.2f} seconds.")


if __name__ == "__main__":
    main()