import json
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import time


# Helper functions

def load_config(path: str):
    with open(path, "r") as f:
        return json.load(f)


def load_prices_range(prices_csv: str, start_date: str, end_date: str, price_col_name: str) -> pd.DataFrame:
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
    df = pd.read_csv(weather_csv)
    df["prediction_time"] = pd.to_datetime(df["prediction_time"], utc=True)
    df["forecast_h"] = df["forecast_h"].astype(int)
    df["block_id"] = df["block_id"].astype(int)
    return df


# Price features and targets

def build_price_only_dataset(
    prices: pd.DataFrame,
    input_length: int,
    forecast_horizon: int,
    start_date: str,
    end_date: str,
):
    """
    Builds ONLY:
      - X_price: [n_samples, input_length, d_price_features]
      - y:       [n_samples, forecast_horizon]
    WITHOUT weather cubes, so it is much faster.
    """

    price_col = prices.columns[0]

    # Filter to time window
    start = pd.to_datetime(start_date, utc=True)
    end = pd.to_datetime(end_date, utc=True)
    prices = prices.loc[(prices.index >= start) & (prices.index < end)].copy()

    # Lags and rolling features
    prices["lag_1"] = prices[price_col].shift(1)
    prices["lag_24"] = prices[price_col].shift(24)
    prices["lag_168"] = prices[price_col].shift(168)
    prices["roll_mean_24"] = prices[price_col].rolling(window=24, min_periods=24).mean()
    prices["roll_mean_168"] = prices[price_col].rolling(window=168, min_periods=168).mean()
    prices["roll_std_24"] = prices[price_col].rolling(window=24, min_periods=24).std()

    prices = prices.dropna()

    feature_cols = [
        price_col,
        "lag_1",
        "lag_24",
        "lag_168",
        "roll_mean_24",
        "roll_mean_168",
        "roll_std_24",
    ]

    times = prices.index

    X_list = []
    y_list = []
    anchors = []

    print("Building price samples without weather...")
    for i, t in enumerate(times):
        # Input: [t - (input_length-1), ..., t]
        hist_start = t - pd.Timedelta(hours=input_length - 1)
        last_needed = t + pd.Timedelta(hours=forecast_horizon)

        if hist_start < prices.index.min():
            continue
        if last_needed > prices.index.max():
            continue

        hist_slice = prices.loc[hist_start:t]
        if len(hist_slice) != input_length:
            continue

        future_index = pd.date_range(
            t + pd.Timedelta(hours=1),
            t + pd.Timedelta(hours=forecast_horizon),
            freq="h",
            tz="UTC",
        )
        if not future_index.isin(prices.index).all():
            continue

        X_seq = hist_slice[feature_cols].values
        y_vals = prices.loc[future_index, price_col].values

        X_list.append(X_seq)
        y_list.append(y_vals)
        anchors.append(t)

        if i % 5000 == 0:
            print(f"  Progress: {i}/{len(times)} timestamps checked...")

    if not X_list:
        raise RuntimeError("No samples found for the price dataset.")

    X_price = np.stack(X_list, axis=0)
    y = np.stack(y_list, axis=0)
    anchors = np.array(anchors)

    return X_price, y, anchors, feature_cols


# Main function

def main():
    CFG_PATH = "/Users/claas-christophheitzhausen/Desktop/Master thesis/Code Lehrstuhl/battery-trading-master/battery-trading/Data_Fetch/Weather/config_price_weathercube.json"

    print("Loading config...")
    cfg = load_config(CFG_PATH)

    cfg_data = cfg["data"]
    cfg_prep = cfg["preprocessing"]
    cfg_train = cfg["training"]
    cfg_out = cfg["output"]

    prices_csv = cfg_data["prices_csv"]
    weather_csv = cfg_data["weather_csv"]
    start_date = cfg_data["start_date"]
    end_date = cfg_data["end_date"]
    price_col_name = cfg_data["price_col_name"]
    weather_feature_cols = cfg_data["weather_feature_cols"]

    input_length = int(cfg_prep["input_length_hours"])
    forecast_horizon = int(cfg_prep["forecast_horizon_hours"])

    train_ratio = float(cfg_train["train_ratio"])
    val_ratio = float(cfg_train["val_ratio"])

    # Paths for scalers
    price_feature_scaler_path = cfg_out.get("price_feature_scaler_path", "price_feature_scaler.joblib")
    weather_scaler_path = cfg_out.get("weather_scaler_path", "weather_scaler.joblib")
    price_target_scaler_path = cfg_out.get("price_target_scaler_path", "price_target_scaler.joblib")

    # Load prices
    print("Loading price data...")
    prices = load_prices_range(prices_csv, start_date, end_date, price_col_name)

    # Load weather for weather scaler
    print("Loading weather data for the weather scaler...")
    weather_raw = load_weather_raw(weather_csv)

    # Build price dataset without weather
    t0 = time.time()
    X_price, y, anchor_times, price_feature_cols = build_price_only_dataset(
        prices=prices,
        input_length=input_length,
        forecast_horizon=forecast_horizon,
        start_date=start_date,
        end_date=end_date,
    )
    print(f"Price dataset built in {time.time() - t0:.1f} seconds.")
    print("Total samples:", X_price.shape[0])

    # Split train/val/test only for scaler fitting
    n_samples = X_price.shape[0]
    n_train = int(n_samples * train_ratio)
    n_val = int(n_samples * val_ratio)
    n_test = n_samples - n_train - n_val

    Xp_train = X_price[:n_train]
    y_train = y[:n_train]

    print(f"Train/Val/Test samples: {n_train}/{n_val}/{n_test}")

    # Fit scalers
    print("Fitting price feature scaler...")
    price_feature_scaler = StandardScaler().fit(
        Xp_train.reshape(-1, Xp_train.shape[-1])
    )

    print("Fitting price target scaler...")
    price_target_scaler = StandardScaler().fit(
        y_train.reshape(-1, 1)
    )

    print("Fitting weather feature scaler directly on raw weather data...")
    weather_scaler = StandardScaler().fit(
        weather_raw[weather_feature_cols].values
    )

    # Save scalers
    print("Saving scalers...")
    joblib.dump(price_feature_scaler, price_feature_scaler_path)
    joblib.dump(weather_scaler, weather_scaler_path)
    joblib.dump(price_target_scaler, price_target_scaler_path)

    print("Scalers saved as:")
    print("  ", price_feature_scaler_path)
    print("  ", weather_scaler_path)
    print("  ", price_target_scaler_path)


if __name__ == "__main__":
    main()