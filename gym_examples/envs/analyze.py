
import os
import calendar
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# ---------- Config ----------
CSV_PATH = "/Users/claas-christophheitzhausen/Desktop/Master thesis/Code Lehrstuhl/battery-trading-master/battery-trading/Data_Fetch/Dayahead_price/day_ahead_DE_continuous_manuel.csv"  
LOCAL_TZ = "Europe/Berlin"
YEAR = 2024
OUTPUT_DIR = "/Users/claas-christophheitzhausen/Desktop/Master thesis/Code Lehrstuhl/battery-trading-master/battery-trading/Data_Fetch/Dayahead_price"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ---------- Load data ----------
df = pd.read_csv(
    CSV_PATH,
    sep=";",
    decimal=",",
    parse_dates=["Unnamed: 0"],   # your file uses this timestamp column name
)

df = df.rename(columns={"Unnamed: 0": "timestamp", "day_ahead_price_EUR_per_MWh": "price"})
df = df.dropna(subset=["timestamp", "price"]).sort_values("timestamp")

# Ensure timestamp is timezone-aware UTC (your file already has +00:00, but keep robust)
ts_utc = pd.to_datetime(df["timestamp"], utc=True, errors="coerce")
price = pd.to_numeric(df["price"], errors="coerce")
data = pd.DataFrame({"ts_utc": ts_utc, "price": price}).dropna()

# Convert to local market time (this is where DST matters)
data["ts_local"] = data["ts_utc"].dt.tz_convert(LOCAL_TZ)
data["date_local"] = data["ts_local"].dt.date
data["hour_local"] = data["ts_local"].dt.hour
data["month"] = data["ts_local"].dt.month
data["year"] = data["ts_local"].dt.year

data_2024 = data[data["year"] == YEAR].copy()

# ---------- Helpers ----------
def month_hourly_stats(sub: pd.DataFrame) -> pd.DataFrame:
    """Hourly mean/median/p25/p75 for a month (local hours 0..23)."""
    g = sub.groupby("hour_local")["price"]
    stats = pd.DataFrame(
        {
            "mean": g.mean(),
            "median": g.median(),
            "p25": g.quantile(0.25),
            "p75": g.quantile(0.75),
            "n": g.size(),
        }
    ).reindex(range(24))
    return stats

def daily_profiles_24h(sub: pd.DataFrame) -> pd.DataFrame:
    """
    Return a date x 24 matrix (local) for days that are clean 24h days:
    - exactly 24 rows AND 24 unique hours
    This excludes DST days (23h/25h) and any missing-data days.
    """
    day_counts = sub.groupby("date_local").size()
    day_unique_hours = sub.groupby("date_local")["hour_local"].nunique()
    ok_days = day_counts.index[(day_counts == 24) & (day_unique_hours == 24)]
    sub_ok = sub[sub["date_local"].isin(ok_days)].copy()

    # Pivot into daily profiles
    prof = sub_ok.pivot(index="date_local", columns="hour_local", values="price").reindex(columns=range(24))
    return prof

def mean_corr_to_monthly_mean(daily_prof: pd.DataFrame, monthly_mean_24: np.ndarray) -> float:
    """
    Correlation between each day's 24h vector and the monthly mean vector.
    Returns the average correlation across days.
    """
    X = daily_prof.to_numpy(dtype=float)
    m = monthly_mean_24.astype(float)

    # Drop any rows with NaNs (shouldn't happen for 24h days, but keep robust)
    mask = ~np.isnan(X).any(axis=1) & ~np.isnan(m).any()
    X = X[mask]
    if X.shape[0] == 0:
        return np.nan

    # Center
    Xc = X - X.mean(axis=1, keepdims=True)
    mc = m - m.mean()

    # Corr = dot(x, m) / (||x|| ||m||)
    denom = (np.linalg.norm(Xc, axis=1) * np.linalg.norm(mc))
    denom[denom == 0] = np.nan
    corr = (Xc @ mc) / denom
    return float(np.nanmean(corr))

def plot_month(stats: pd.DataFrame, month_name: str, outpath: str) -> None:
    """Plot mean + median + 25–75 band for one month."""
    hours = np.arange(24, dtype=float)
    mean = stats["mean"].to_numpy(dtype=float)
    median = stats["median"].to_numpy(dtype=float)
    p25 = stats["p25"].to_numpy(dtype=float)
    p75 = stats["p75"].to_numpy(dtype=float)

    plt.figure(figsize=(10, 4.8))
    plt.plot(hours, mean, label="Mean")
    plt.plot(hours, median, linestyle="--", label="Median", color="0.7")
    plt.fill_between(hours, p25, p75, alpha=0.2, label="25–75 percentile")
    plt.xticks(range(24))
    plt.ylabel("Price (EUR/MWh)")
    plt.title(f"{YEAR} {month_name}")
    plt.grid(True, alpha=0.25)
    plt.legend()
    plt.tight_layout()
    plt.savefig(outpath, dpi=200)
    plt.close()

# ---------- Main loop over months ----------
rows = []

for m in range(1, 13):
    sub = data_2024[data_2024["month"] == m].copy()
    month_name = calendar.month_name[m]

    if sub.empty:
        rows.append(
            dict(
                month=m,
                month_name=month_name,
                n_hours=0,
                n_days=0,
                n_days_24h=0,
                n_irregular_days=0,
                irregular_days="",
                neg_hour_share=np.nan,
                mean_daily_range=np.nan,
                median_daily_range=np.nan,
                mean_profile_corr=np.nan,
                peak_mode_hour=np.nan,
                peak_mode_share=np.nan,
                trough_mode_hour=np.nan,
                trough_mode_share=np.nan,
            )
        )
        continue

    # DST / irregular day detection in local time
    per_day_hours = sub.groupby("date_local").size()
    irregular = per_day_hours[per_day_hours != 24].sort_index()
    irregular_days_str = ", ".join([f"{d}({int(n)}h)" for d, n in irregular.items()])

    # Hourly stats and plot
    stats = month_hourly_stats(sub)
    outpath = os.path.join(OUTPUT_DIR, f"{YEAR}-{m:02d}_{month_name}_hourly_profile.png")
    plot_month(stats, month_name, outpath)

    # Clean 24h daily profiles
    prof24 = daily_profiles_24h(sub)

    # Correlation: daily profile vs monthly mean profile
    monthly_mean_24 = stats["mean"].to_numpy(dtype=float)
    mean_corr = mean_corr_to_monthly_mean(prof24, monthly_mean_24)

    # Daily ranges (on clean 24h days)
    if len(prof24) > 0:
        daily_range = prof24.max(axis=1) - prof24.min(axis=1)
        mean_range = float(daily_range.mean())
        median_range = float(daily_range.median())

        # Peak/trough hour distribution (on clean 24h days)
        peak_hour = prof24.idxmax(axis=1)    # returns hour (0..23)
        trough_hour = prof24.idxmin(axis=1)
        peak_mode = int(peak_hour.value_counts().idxmax())
        trough_mode = int(trough_hour.value_counts().idxmax())
        peak_mode_share = float((peak_hour == peak_mode).mean())
        trough_mode_share = float((trough_hour == trough_mode).mean())
    else:
        mean_range = np.nan
        median_range = np.nan
        peak_mode = np.nan
        trough_mode = np.nan
        peak_mode_share = np.nan
        trough_mode_share = np.nan

    # Negative price share (hours)
    neg_share = float((sub["price"] < 0).mean())

    rows.append(
        dict(
            month=m,
            month_name=month_name,
            n_hours=int(len(sub)),
            n_days=int(sub["date_local"].nunique()),
            n_days_24h=int(len(prof24)),
            n_irregular_days=int(len(irregular)),
            irregular_days=irregular_days_str,
            neg_hour_share=neg_share,
            mean_daily_range=mean_range,
            median_daily_range=median_range,
            mean_profile_corr=mean_corr,
            peak_mode_hour=peak_mode,
            peak_mode_share=peak_mode_share,
            trough_mode_hour=trough_mode,
            trough_mode_share=trough_mode_share,
        )
    )

summary = pd.DataFrame(rows)

# Friendly formatting for quick reading
summary["neg_hour_share"] = (summary["neg_hour_share"] * 100).round(2)  # %
summary["mean_daily_range"] = summary["mean_daily_range"].round(2)
summary["median_daily_range"] = summary["median_daily_range"].round(2)
summary["mean_profile_corr"] = summary["mean_profile_corr"].round(3)
summary["peak_mode_share"] = (summary["peak_mode_share"] * 100).round(1)  # %
summary["trough_mode_share"] = (summary["trough_mode_share"] * 100).round(1)  # %

# Save metrics
summary_csv = os.path.join(OUTPUT_DIR, f"summary_metrics_{YEAR}.csv")
summary.to_csv(summary_csv, index=False)

# Print key columns to console
cols = [
    "month_name",
    "n_hours",
    "n_days",
    "n_days_24h",
    "n_irregular_days",
    "irregular_days",
    "neg_hour_share",
    "mean_daily_range",
    "median_daily_range",
    "mean_profile_corr",
    "trough_mode_hour",
    "trough_mode_share",
    "peak_mode_hour",
    "peak_mode_share",
]
print("\n=== Monthly metrics (2024) ===")
print(summary[cols].to_string(index=False))

print(f"\nSaved 12 monthly plots to: {OUTPUT_DIR}/")
print(f"Saved summary CSV to: {summary_csv}")


