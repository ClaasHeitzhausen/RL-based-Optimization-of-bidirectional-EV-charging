from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

"""
visualization of weekly distribution of home/not at home
"""

IN_CSV   = Path("/Users/claas-christophheitzhausen/Desktop/Master thesis/Code Lehrstuhl/battery-trading-master/trips_home_hourly_b4a_hdbscan_3.csv")    # z.B. trips_home_hourly_130_hdbscan.csv
OUT_DIR  = Path("/Users/claas-christophheitzhausen/Desktop/Master thesis/Code Lehrstuhl/battery-trading-master")                  # existiert oder wird erstellt
LOCAL_TZ = "Europe/Berlin"                                  # None lassen, falls UTC beibehalten



def load_hourly(path: Path, tz: str | None) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Datei nicht gefunden: {path}")

    df = pd.read_csv(path)
    cols = {c.lower(): c for c in df.columns}
    if "timestamp" not in cols and "time" not in cols:
        raise ValueError("Erwarte Spalte 'timestamp' (oder 'time').")
    ts_col = cols.get("timestamp", cols.get("time"))
    if "gate" not in cols:
        raise ValueError("Erwarte Spalte 'at_home' (0/1).")
    ah_col = "gate"

    df["timestamp"] = pd.to_datetime(df[ts_col], utc=True, errors="coerce")
    if df["timestamp"].isna().any():
        bad = int(df["timestamp"].isna().sum())
        raise ValueError(f"{bad} Zeitwerte konnten nicht geparst werden – Format prüfen.")

    if tz:
        df["timestamp"] = df["timestamp"].dt.tz_convert(tz)

    df["at_home"] = pd.to_numeric(df[ah_col], errors="coerce").fillna(0).clip(0, 1).astype(int)

    df["weekday"] = df["timestamp"].dt.weekday           
    df["hour"]    = df["timestamp"].dt.hour             
    df["hour_of_week"] = df["weekday"] * 24 + df["hour"] 

    return df


def aggregate(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Gibt (hour_of_week_summary, day_hour_pivot)."""
    # 0..167
    how = (
        df.groupby("hour_of_week")["at_home"]
          .mean()
          .reindex(range(168), fill_value=np.nan)
          .reset_index()
          .rename(columns={"at_home": "p_home"})
    )
    how["p_away"] = 1.0 - how["p_home"]
    hm = (
        df.groupby(["weekday", "hour"])["at_home"]
          .mean()
          .unstack("hour")
          .reindex(index=range(7), columns=range(24))
    )
    return how, hm


def save_summary_csv(how: pd.DataFrame, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    how = how.copy()
    how["weekday"] = (how["hour_of_week"] // 24).astype(int)
    how["hour"]    = (how["hour_of_week"] % 24).astype(int)
    how["weekday_name"] = how["weekday"].map(dict(enumerate(day_names)))
    how = how[["hour_of_week", "weekday", "weekday_name", "hour", "p_home", "p_away"]]
    how.to_csv(out_dir / "hour_of_week_summary.csv", index=False)


def plot_hour_of_week(how: pd.DataFrame, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    x = how["hour_of_week"].to_numpy()
    y = how["p_home"].to_numpy()

    plt.figure(figsize=(12, 4))
    plt.plot(x, y, linewidth=2)
    plt.title("Wahrscheinlichkeit zuhause pro Stunde der Woche (0..167)")
    plt.xlabel("Stunde der Woche")
    plt.ylabel("P(zuhause)")
    plt.ylim(0, 1)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_dir / "hour_of_week_line_4.png", dpi=150)
    plt.close()


def plot_heatmap(hm: pd.DataFrame, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    day_names = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]

    plt.figure(figsize=(12, 4.8))
    arr = hm.to_numpy()
    im = plt.imshow(arr, aspect="auto", vmin=0, vmax=1, origin="upper")
    plt.colorbar(im, label="P(zuhause)")
    plt.title("Heatmap: P(zuhause) nach Wochentag (Zeilen) und Stunde (Spalten)")
    plt.yticks(ticks=range(7), labels=day_names)
    plt.xticks(ticks=range(0, 24, 2), labels=[f"{h:02d}" for h in range(0, 24, 2)])
    plt.xlabel("Stunde (0–23)")
    plt.ylabel("Wochentag")
    plt.tight_layout()
    plt.savefig(out_dir / "heatmap_day_hour.png", dpi=150)
    plt.close()


def main():
    df = load_hourly(IN_CSV, LOCAL_TZ)
    how, hm = aggregate(df)
    save_summary_csv(how, OUT_DIR)
    plot_hour_of_week(how, OUT_DIR)
    plot_heatmap(hm, OUT_DIR)

if __name__ == "__main__":
    main()
