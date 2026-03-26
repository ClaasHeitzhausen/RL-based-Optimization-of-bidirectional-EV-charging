import json
import numpy as np
import pandas as pd
from datetime import timedelta

from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error

import tensorflow as tf
from tensorflow.keras import layers, callbacks, optimizers
from tensorflow.keras import Input, Model
import matplotlib.pyplot as plt
import joblib
import os



def load_config(path: str):
    """Loads a JSON config file."""
    with open(path, "r") as f:
        return json.load(f)


def load_prices_range(prices_csv: str,
                      start_date: str,
                      end_date: str,
                      price_col_name: str) -> pd.DataFrame:
    """
    Reads day_ahead_DE_continuous_manuel.csv:
      - sep=';'
      - decimal comma -> dot
      - filters to [start_date, end_date)
    Output: DataFrame with time index and column price_col_name
    """
    df = pd.read_csv(
        prices_csv,
        sep=";",
        header=None,
        skiprows=1,
        names=["timestamp", price_col_name],
    )

    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    df[price_col_name] = (
        df[price_col_name]
        .astype(str)
        .str.replace(",", ".", regex=False)
        .astype(float)
    )

    start = pd.to_datetime(start_date, utc=True)
    end = pd.to_datetime(end_date, utc=True)

    mask = (df["timestamp"] >= start) & (df["timestamp"] < end)
    df = df.loc[mask].copy()

    df = df.rename(columns={"timestamp": "time"})
    df = df.sort_values("time").set_index("time")

    return df[[price_col_name]]


def load_weather_raw(weather_csv: str) -> pd.DataFrame:
    """
    Reads the large weather file with blocks and forecast horizons.
    Expected columns include:
      - prediction_time
      - forecast_h
      - block_id
      - weather_feature_cols
    """
    df = pd.read_csv(weather_csv)
    df["prediction_time"] = pd.to_datetime(df["prediction_time"], utc=True)
    df["forecast_h"] = df["forecast_h"].astype(int)
    df["block_id"] = df["block_id"].astype(int)
    return df


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds cyclical calendar features (for the price branch).
    Expected: df.index is a UTC DatetimeIndex.

    Calendar is computed in local market time (Europe/Berlin):
      - hour of day (0-23) -> sin/cos
      - day of week (0=Monday,..,6=Sunday) -> sin/cos
      - day of year (1-365/366) -> sin/cos
    """
    idx_local = df.index.tz_convert("Europe/Berlin")

    hour = idx_local.hour
    dow = idx_local.dayofweek
    doy = idx_local.dayofyear  # 1..365/366

    df["hour_sin"] = np.sin(2 * np.pi * hour / 24.0)
    df["hour_cos"] = np.cos(2 * np.pi * hour / 24.0)

    df["dow_sin"] = np.sin(2 * np.pi * dow / 7.0)
    df["dow_cos"] = np.cos(2 * np.pi * dow / 7.0)

    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.0)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.0)

    return df


def add_price_lag_rolling_features(prices: pd.DataFrame, price_col: str) -> pd.DataFrame:
    """
    Adds explicit lagged & rolling features, e.g.:
      - lag_1, lag_24, lag_168
      - roll_mean_24, roll_mean_168, roll_std_24

    Afterwards, rows with NaN values (at the beginning) are dropped.
    """
    df = prices.copy()

    # Lags
    df["lag_1"] = df[price_col].shift(1)
    df["lag_24"] = df[price_col].shift(24)
    df["lag_168"] = df[price_col].shift(168)

    # Rolling window features
    df["roll_mean_24"] = df[price_col].rolling(window=24, min_periods=24).mean()
    df["roll_mean_168"] = df[price_col].rolling(window=168, min_periods=168).mean()
    df["roll_std_24"] = df[price_col].rolling(window=24, min_periods=24).std()

    # Shifts/rollings create NaNs at the beginning -> drop them
    df = df.dropna()

    return df


def build_weather_cube_for_time(
    sub: pd.DataFrame,
    weather_feature_cols: list,
    block_ids: list,
    horizon: int,
    global_means: np.ndarray,
) -> np.ndarray:
    """
    Builds a weather cube for a specific prediction_time:

    - Input: sub: all rows with this prediction_time
    - Output: array with shape (horizon, num_blocks * num_vars)

    For each time step h=1..horizon:
      - filters to forecast_h == h
      - sorts by block_ids
      - takes the weather_feature_cols

    More robust against missing blocks/horizons:
      - If data for (h, block_id) is missing:
          * first from the previous horizon (same block),
          * otherwise mean across all blocks for this horizon,
          * otherwise global mean (across all data, global_means).

    Semantics are identical to the original version, only more efficient.
    """
    if sub is None or sub.empty:
        return None

    num_blocks = len(block_ids)
    num_vars = len(weather_feature_cols)

    cube = np.zeros((horizon, num_blocks * num_vars), dtype=float)

    for hi, h in enumerate(range(1, horizon + 1)):
        gh = sub[sub["forecast_h"] == h]

        horizon_mean = None
        if not gh.empty:
            horizon_mean = gh[weather_feature_cols].mean().values  # (num_vars,)

        for bi, block_id in enumerate(block_ids):
            row = gh[gh["block_id"] == block_id]

            if not row.empty:
                vals = row[weather_feature_cols].values[0]
            elif hi > 0:
                # Impute: previous horizon, same block
                vals = cube[hi - 1, bi * num_vars:(bi + 1) * num_vars]
            elif horizon_mean is not None:
                # Impute: mean of this horizon across all available blocks
                vals = horizon_mean
            else:
                # Fallback: global means across all data
                vals = global_means

            cube[hi, bi * num_vars:(bi + 1) * num_vars] = vals

    return cube


def build_dataset(
    prices: pd.DataFrame,
    weather: pd.DataFrame,
    weather_feature_cols: list,
    input_length: int,
    forecast_horizon: int,
    start_date: str,
    end_date: str,
    add_cal_features: bool,
):
    """
    Builds the dataset (UNSCALED):

    - X_price:   [n_samples, input_length, d_price_features]
    - X_weather: [n_samples, forecast_horizon, num_blocks * num_weather_vars]
    - y:         [n_samples, forecast_horizon]  (true prices)

    IMPORTANT:
      - The logic is unchanged compared to the original code (same conditions),
        but significantly faster by:
          * grouping weather data by prediction_time only once,
          * computing global means only once.
    """
    price_col = prices.columns[0]

    # Restrict price range to [start_date, end_date)
    start = pd.to_datetime(start_date, utc=True)
    end = pd.to_datetime(end_date, utc=True)
    prices = prices.loc[(prices.index >= start) & (prices.index < end)].copy()

    # Lagged & rolling features
    prices = add_price_lag_rolling_features(prices, price_col)

    # Calendar features for the price branch (in local time)
    calendar_cols = []
    if add_cal_features:
        prices = add_calendar_features(prices)
        calendar_cols = [
            "hour_sin",
            "hour_cos",
            "dow_sin",
            "dow_cos",
            "doy_sin",
            "doy_cos",
        ]

    # Filter weather to time window (unscaled)
    weather = weather[
        (weather["prediction_time"] >= start) & (weather["prediction_time"] < end)
    ].copy()

    num_blocks = weather["block_id"].nunique()
    num_weather_vars = len(weather_feature_cols)
    block_ids = sorted(weather["block_id"].unique())

    # Global means across all weather data in the window
    global_means = weather[weather_feature_cols].mean().values

    # One-time grouping by prediction_time -> O(N) instead of O(N * #pred_times)
    weather_grouped = dict(tuple(weather.groupby("prediction_time")))

    # All prediction_times in weather
    pred_times = sorted(weather_grouped.keys())

    X_price_list = []
    X_weather_list = []
    y_list = []
    anchor_times = []

    # Feature list for the price branch
    extra_price_cols = [
        "lag_1",
        "lag_24",
        "lag_168",
        "roll_mean_24",
        "roll_mean_168",
        "roll_std_24",
    ]
    price_features_cols = [price_col] + extra_price_cols + calendar_cols

    for t in pred_times:
        # t must exist in the price index (anchor point)
        if t not in prices.index:
            continue

        # Price history: [t - (input_length-1), ..., t]
        hist_start = t - pd.Timedelta(hours=input_length - 1)
        if hist_start < prices.index.min():
            continue

        # Target prices: [t+1, ..., t+forecast_horizon]
        last_needed = t + pd.Timedelta(hours=forecast_horizon)
        if last_needed > prices.index.max():
            continue

        # Price history as sequence
        hist_slice = prices.loc[hist_start:t]
        if len(hist_slice) != input_length:
            continue

        # Features for price branch (price + lags/rollings + optional calendar)
        if not set(price_features_cols).issubset(hist_slice.columns):
            continue
        price_seq = hist_slice[price_features_cols].values  # (input_length, d_price)

        # Weather cube for this forecast
        sub = weather_grouped.get(t, None)
        cube = build_weather_cube_for_time(
            sub=sub,
            weather_feature_cols=weather_feature_cols,
            block_ids=block_ids,
            horizon=forecast_horizon,
            global_means=global_means,
        )
        if cube is None:
            continue

        # Targets (unscaled prices) for the next forecast_horizon hours
        future_index = pd.date_range(
            t + pd.Timedelta(hours=1),
            t + pd.Timedelta(hours=forecast_horizon),
            freq="h",
            tz="UTC",
        )

        if not future_index.isin(prices.index).all():
            continue

        y_vals = prices.loc[future_index, price_col].values  # unscaled

        X_price_list.append(price_seq)
        X_weather_list.append(cube)
        y_list.append(y_vals)
        anchor_times.append(t)

    if not X_price_list:
        raise RuntimeError("No training samples found. Check time windows and data overlap.")

    X_price_arr = np.stack(X_price_list, axis=0)
    X_weather_arr = np.stack(X_weather_list, axis=0)
    y_arr = np.stack(y_list, axis=0)
    anchor_times = np.array(anchor_times)

    return (
        X_price_arr,
        X_weather_arr,
        y_arr,
        anchor_times,
        num_blocks,
        num_weather_vars,
        calendar_cols,
    )


def build_model(
    input_length: int,
    price_feature_dim: int,
    forecast_horizon: int,
    num_blocks: int,
    num_weather_vars: int,
    cfg_model: dict,
) -> tf.keras.Model:
    """
    Two branches:
      - LSTM over price history (T x price_feature_dim)
      - LSTM over weather cube (forecast_horizon x (num_blocks*num_weather_vars))

    Output: vector of length forecast_horizon (e.g. 72).
    """
    price_lstm_units = cfg_model["price_lstm_units"]
    weather_lstm_units = cfg_model["weather_lstm_units"]
    dense_units = cfg_model["dense_units"]
    dropout = cfg_model["dropout"]

    # Branch 1: historical prices
    price_input = Input(shape=(input_length, price_feature_dim), name="price_input")
    x_price = layers.LSTM(price_lstm_units, return_sequences=False)(price_input)
    x_price = layers.Dropout(dropout)(x_price)

    # Branch 2: weather cube over horizons
    weather_input_dim = num_blocks * num_weather_vars
    weather_input = Input(shape=(forecast_horizon, weather_input_dim), name="weather_input")
    x_weather = layers.LSTM(weather_lstm_units, return_sequences=False)(weather_input)
    x_weather = layers.Dropout(dropout)(x_weather)

    # Combine
    x = layers.Concatenate()([x_price, x_weather])
    x = layers.Dense(dense_units, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    output = layers.Dense(forecast_horizon, activation="linear", name="price_forecast")(x)

    model = Model(inputs=[price_input, weather_input], outputs=output)
    return model


# ---------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------

def main():
    cfg = load_config(
        "/Users/claas-christophheitzhausen/Desktop/Master thesis/Code Lehrstuhl/battery-trading-master/battery-trading/Data_Fetch/Weather/config_price_weathercube.json"
    )

    cfg_data = cfg["data"]
    cfg_prep = cfg["preprocessing"]
    cfg_train = cfg["training"]
    cfg_model = cfg["model"]
    cfg_out = cfg["output"]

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

    train_ratio = float(cfg_train["train_ratio"])
    val_ratio = float(cfg_train["val_ratio"])
    batch_size = int(cfg_train["batch_size"])
    epochs = int(cfg_train["epochs"])
    lr = float(cfg_train["learning_rate"])
    patience = int(cfg_train["early_stopping_patience"])

    predictions_csv_path = cfg_out["predictions_csv"]
    model_save_path = cfg_out["save_model_path"]
    forecast_all_windows = bool(cfg_out.get("forecast_all_possible_windows", False))

    # Directory & paths for scalers
    scalers_dir = cfg_out.get("scalers_dir", "./scalers")
    os.makedirs(scalers_dir, exist_ok=True)

    price_feature_scaler_path = os.path.join(scalers_dir, "price_feature_scaler.joblib")
    weather_scaler_path = os.path.join(scalers_dir, "weather_scaler.joblib")
    price_target_scaler_path = os.path.join(scalers_dir, "price_target_scaler.joblib")

    # Optional path for 2.5-year evaluation CSV
    eval_2_5y_csv_path = cfg_out.get(
        "evaluation_predictions_csv_2_5y",
        "evaluation_2_5y_forecasts.csv"
    )

    # ------------------ Load data ------------------
    print("Loading price data...")
    prices = load_prices_range(
        prices_csv, start_date, end_date, price_col_name
    )
    print(f"Price data: {len(prices)} hours")

    print("Loading weather data...")
    weather_raw = load_weather_raw(weather_csv)
    print(f"Total weather rows: {len(weather_raw)}")

    # ------------------ Build dataset (UNSCALED) ------------------
    print("\nBuilding dataset (build_dataset) ...")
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

    n_samples = X_price.shape[0]
    price_feature_dim = X_price.shape[2]
    print(f"Samples: {n_samples}, X_price: {X_price.shape}, X_weather: {X_weather.shape}")

    # ------------------ Temporal split ------------------
    n_train = int(n_samples * train_ratio)
    n_val = int(n_samples * val_ratio)
    n_test = n_samples - n_train - n_val

    Xp_train = X_price[:n_train]
    Xw_train = X_weather[:n_train]
    y_train = y[:n_train]

    Xp_val = X_price[n_train:n_train + n_val]
    Xw_val = X_weather[n_train:n_train + n_val]
    y_val = y[n_train:n_train + n_val]

    Xp_test = X_price[n_train + n_val:]
    Xw_test = X_weather[n_train + n_val:]
    y_test = y[n_train + n_val:]

    print(f"Train/Val/Test: {n_train}/{n_val}/{n_test}")

    # ------------------ Feature scaling ------------------
    if normalize_features:
        # Price features
        price_feature_scaler = StandardScaler()
        Xp_train_2d = Xp_train.reshape(-1, Xp_train.shape[-1])
        Xp_train_scaled_2d = price_feature_scaler.fit_transform(Xp_train_2d)
        Xp_train = Xp_train_scaled_2d.reshape(Xp_train.shape)

        if n_val > 0:
            Xp_val = price_feature_scaler.transform(
                Xp_val.reshape(-1, Xp_val.shape[-1])
            ).reshape(Xp_val.shape)
        if n_test > 0:
            Xp_test = price_feature_scaler.transform(
                Xp_test.reshape(-1, Xp_test.shape[-1])
            ).reshape(Xp_test.shape)

        # Full X_price for later forecasts/evaluations
        X_price = price_feature_scaler.transform(
            X_price.reshape(-1, X_price.shape[-1])
        ).reshape(X_price.shape)

        # Weather features
        weather_scaler = StandardScaler()
        Xw_train_2d = Xw_train.reshape(-1, Xw_train.shape[-1])
        Xw_train_scaled_2d = weather_scaler.fit_transform(Xw_train_2d)
        Xw_train = Xw_train_scaled_2d.reshape(Xw_train.shape)

        if n_val > 0:
            Xw_val = weather_scaler.transform(
                Xw_val.reshape(-1, Xw_val.shape[-1])
            ).reshape(Xw_val.shape)
        if n_test > 0:
            Xw_test = weather_scaler.transform(
                Xw_test.reshape(-1, Xw_test.shape[-1])
            ).reshape(Xw_test.shape)

        # Full X_weather for later forecasts/evaluations
        X_weather = weather_scaler.transform(
            X_weather.reshape(-1, X_weather.shape[-1])
        ).reshape(X_weather.shape)

        # Targets (prices) scaled separately
        price_target_scaler = StandardScaler()
        y_train_scaled = price_target_scaler.fit_transform(
            y_train.reshape(-1, 1)
        ).reshape(y_train.shape)

        if n_val > 0:
            y_val_scaled = price_target_scaler.transform(
                y_val.reshape(-1, 1)
            ).reshape(y_val.shape)
        else:
            y_val_scaled = y_val  # not used

        if n_test > 0:
            y_test_scaled = price_target_scaler.transform(
                y_test.reshape(-1, 1)
            ).reshape(y_test.shape)
        else:
            y_test_scaled = y_test

        # Save scalers (only here during training!)
        joblib.dump(price_feature_scaler, price_feature_scaler_path)
        joblib.dump(weather_scaler, weather_scaler_path)
        joblib.dump(price_target_scaler, price_target_scaler_path)

        print("\nScalers saved to:")
        print("  ", price_feature_scaler_path)
        print("  ", weather_scaler_path)
        print("  ", price_target_scaler_path)

    else:
        price_target_scaler = None
        y_train_scaled = y_train
        y_val_scaled = y_val
        y_test_scaled = y_test

    # ------------------ Build & train model ------------------
    model = build_model(
        input_length=input_length,
        price_feature_dim=price_feature_dim,
        forecast_horizon=forecast_horizon,
        num_blocks=num_blocks,
        num_weather_vars=num_weather_vars,
        cfg_model=cfg_model,
    )

    opt = optimizers.Adam(learning_rate=lr)
    loss_fn = tf.keras.losses.Huber()
    model.compile(optimizer=opt, loss=loss_fn, metrics=["mae"])

    es = callbacks.EarlyStopping(
        monitor="val_loss",
        patience=patience,
        restore_best_weights=True,
    )

    rlr = callbacks.ReduceLROnPlateau(
        monitor="val_loss",
        factor=0.5,
        patience=3,
        min_lr=1e-5,
        verbose=1,
    )

    model.fit(
        {"price_input": Xp_train, "weather_input": Xw_train},
        y_train_scaled,
        validation_data=(
            {"price_input": Xp_val, "weather_input": Xw_val},
            y_val_scaled,
        ),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=[es, rlr],
        verbose=1,
    )

    model.save(model_save_path)
    print(f"\nModel saved to: {model_save_path}")

    # ------------------ Test metrics ------------------
    if n_test > 0:
        y_pred_test_scaled = model.predict(
            {"price_input": Xp_test, "weather_input": Xw_test}
        )

        # Debug: test MAE in scaled space (if scaled)
        test_mae_scaled = mean_absolute_error(
            y_test_scaled.flatten(), y_pred_test_scaled.flatten()
        )
        print(f"\nTest MAE (scaled): {test_mae_scaled:.5f}")

        # Inverse-scale back to real prices
        if normalize_features and price_target_scaler is not None:
            y_pred_test = price_target_scaler.inverse_transform(
                y_pred_test_scaled.reshape(-1, 1)
            ).reshape(y_pred_test_scaled.shape)
        else:
            y_pred_test = y_pred_test_scaled

        y_test_true = y_test  # already unscaled

        mae = mean_absolute_error(y_test_true.flatten(), y_pred_test.flatten())
        mse = mean_squared_error(y_test_true.flatten(), y_pred_test.flatten())
        rmse = np.sqrt(mse)

        print(f"Test MAE (EUR/MWh):  {mae:.3f}")
        print(f"Test RMSE (EUR/MWh): {rmse:.3f}")

        # Error by horizon (h+1 ... h+forecast_horizon)
        print("\nMAE by horizon (h+1 ... h+{}):".format(forecast_horizon))
        horizon_mae = []
        for h in range(forecast_horizon):
            mae_h = mean_absolute_error(y_test_true[:, h], y_pred_test[:, h])
            horizon_mae.append(mae_h)
            print(f"h+{h+1:2d}: MAE = {mae_h:.3f} EUR/MWh")

        # Error by days (Day 1: h1-24, Day 2: h25-48, Day 3: h49-72)
        if forecast_horizon >= 72:
            day1_slice = slice(0, 24)
            day2_slice = slice(24, 48)
            day3_slice = slice(48, 72)

            mae_day1 = mean_absolute_error(
                y_test_true[:, day1_slice].flatten(),
                y_pred_test[:, day1_slice].flatten(),
            )
            mae_day2 = mean_absolute_error(
                y_test_true[:, day2_slice].flatten(),
                y_pred_test[:, day2_slice].flatten(),
            )
            mae_day3 = mean_absolute_error(
                y_test_true[:, day3_slice].flatten(),
                y_pred_test[:, day3_slice].flatten(),
            )

            print("\nMAE by days (per 24h block):")
            print(f"Day 1 (h+1–24):  MAE = {mae_day1:.3f} EUR/MWh")
            print(f"Day 2 (h+25–48): MAE = {mae_day2:.3f} EUR/MWh")
            print(f"Day 3 (h+49–72): MAE = {mae_day3:.3f} EUR/MWh")

        # ------------------ Plots original vs. prediction ------------------
        print("\nCreating plots for test period (original vs. prediction)...")

        anchor_times_test = anchor_times[n_train + n_val:]
        num_examples_to_plot = min(3, n_test)

        for i in range(num_examples_to_plot):
            t_anchor = anchor_times_test[i]

            time_index = pd.date_range(
                t_anchor + pd.Timedelta(hours=1),
                t_anchor + pd.Timedelta(hours=forecast_horizon),
                freq="h",
                tz="UTC",
            )

            plt.figure(figsize=(12, 4))
            plt.plot(time_index, y_test_true[i], label="Original (test)")
            plt.plot(time_index, y_pred_test[i], linestyle="--", label="Prediction")
            plt.title(f"Test window {i+1}: {forecast_horizon} hours from {t_anchor}")
            plt.xlabel("Time")
            plt.ylabel("Price [EUR/MWh]")
            plt.legend()
            plt.tight_layout()
            plt.show()

    # ------------------ Extended evaluation: 2.5 years before end_date ------------------
    print("\nStarting extended evaluation over 2.5 years...")
    try:
        end_dt = pd.to_datetime(end_date, utc=True)
        # 2.5 years ≈ 30 months
        eval_start_dt = end_dt - pd.DateOffset(months=24)

        anchor_dt = pd.to_datetime(anchor_times)
        mask_eval = (anchor_dt >= eval_start_dt) & (anchor_dt < end_dt)

        Xp_eval = X_price[mask_eval]
        Xw_eval = X_weather[mask_eval]
        y_eval = y[mask_eval]
        anchor_eval = anchor_dt[mask_eval]

        n_eval = Xp_eval.shape[0]
        print(f"Samples in the 2.5-year evaluation period: {n_eval}")

        if n_eval > 0:
            y_eval_pred_scaled = model.predict(
                {"price_input": Xp_eval, "weather_input": Xw_eval},
                batch_size=batch_size,
                verbose=1,
            )

            if normalize_features and price_target_scaler is not None:
                y_eval_pred = price_target_scaler.inverse_transform(
                    y_eval_pred_scaled.reshape(-1, 1)
                ).reshape(y_eval_pred_scaled.shape)
            else:
                y_eval_pred = y_eval_pred_scaled

            y_eval_true = y_eval  # unscaled

            # global metrics
            mae_eval = mean_absolute_error(y_eval_true.flatten(), y_eval_pred.flatten())
            rmse_eval = np.sqrt(mean_squared_error(y_eval_true.flatten(), y_eval_pred.flatten()))

            print(f"\n2.5Y eval MAE (EUR/MWh):  {mae_eval:.3f}")
            print(f"2.5Y eval RMSE (EUR/MWh): {rmse_eval:.3f}")

            # Build rows for CSV
            rows_eval = []
            for i in range(n_eval):
                t_anchor = anchor_eval[i]
                for h in range(1, forecast_horizon + 1):
                    target_time = t_anchor + timedelta(hours=h)
                    rows_eval.append(
                        {
                            "forecast_start_time": t_anchor,
                            "forecast_hour_ahead": h,
                            "target_time": target_time,
                            "actual_price_EUR_per_MWh": float(y_eval_true[i, h-1]),
                            "predicted_price_EUR_per_MWh": float(y_eval_pred[i, h-1]),
                        }
                    )

            eval_df = pd.DataFrame(rows_eval)
            eval_df = eval_df.sort_values(["forecast_start_time", "forecast_hour_ahead"])
            eval_df.to_csv(eval_2_5y_csv_path, index=False)
            print(f"2.5-year evaluation saved to: {eval_2_5y_csv_path}")
        else:
            print("No samples found in the 2.5-year evaluation period.")
    except Exception as e:
        print(f"Error during 2.5-year evaluation: {e}")

    # ------------------ Generate forecast(s) ------------------
    if forecast_all_windows:
        Xp_forecast = X_price
        Xw_forecast = X_weather
        forecast_times = anchor_times
    else:
        Xp_forecast = X_price[-1:, :, :]
        Xw_forecast = X_weather[-1:, :, :]
        forecast_times = anchor_times[-1:]

    y_pred_scaled = model.predict(
        {"price_input": Xp_forecast, "weather_input": Xw_forecast}
    )

    rows = []
    for i, t_anchor in enumerate(forecast_times):
        for h in range(1, forecast_horizon + 1):
            target_time = t_anchor + timedelta(hours=h)
            pred_scaled = y_pred_scaled[i, h - 1]

            if normalize_features and price_target_scaler is not None:
                pred_unscaled = price_target_scaler.inverse_transform(
                    np.array(pred_scaled).reshape(-1, 1)
                )[0, 0]
            else:
                pred_unscaled = float(pred_scaled)

            rows.append(
                {
                    "forecast_start_time": t_anchor,
                    "forecast_hour_ahead": h,
                    "target_time": target_time,
                    "predicted_price_EUR_per_MWh": float(pred_unscaled),
                }
            )

    forecasts_df = pd.DataFrame(rows)
    forecasts_df = forecasts_df.sort_values(["forecast_start_time", "forecast_hour_ahead"])
    forecasts_df.to_csv(predictions_csv_path, index=False)
    print(f"\nForecasts saved to: {predictions_csv_path}")


if __name__ == "__main__":
    main()