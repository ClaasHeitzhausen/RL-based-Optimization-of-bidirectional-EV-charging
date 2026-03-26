#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Prepare GFS Germany files into block features (6 blocks, 5x5) with hourly 72h forecasts
for your LSTM.

What this script does
---------------------
1) Reads all files in the folder:
       gfs_germany_12utc_YYYY_MM.csv

2) Aggregates the 10x15 grid into 6 blocks (5x5):
       block_id, block_row, block_col, block_center

3) Computes wind speed at 120 m from u/v (10 m) via the power law.

4) Aggregates block mean values for each (block_id, block_row, block_col, run_time, forecast_h):
       latitude, longitude, wind_speed_120m,
       temperature_2m_above_ground,
       total_cloud_cover_entire_atmosphere,
       downward_shortwave_radiation_flux

5) Builds an hourly time series by valid_time for each block:
       valid_time = run_time + forecast_h * 1h
   - For each (block_id, block_row, block_col, valid_time), the forecast
     with the latest run_time is used.
   - 3-hour gaps are filled to 1h via interpolation.
   - Edges are filled via forward/backward fill ("copy in both directions").

6) Generates hourly 72h forecast panels, starting from the 12-UTC runs:
   - For each run (block_id, run_time) and offset k = 0..23:
         prediction_time = run_time + k h
   - For each horizon h = 1..72:
         valid_time = prediction_time + h h
         → weather at valid_time from the hourly time series
           is taken as the forecast for (prediction_time, h).
   - Long horizons (>36h) automatically come from forecasts of the following days.

7) Writes a CSV with columns:
   block_id, block_row, block_col,
   latitude, longitude, block_center,
   prediction_time, forecast_h,
   wind_speed_120m,
   temperature_2m_above_ground,
   total_cloud_cover_entire_atmosphere,
   downward_shortwave_radiation_flux
"""

from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# CONFIGURATION
# ---------------------------------------------------------------------------

DATA_DIR = Path(
    "/Users/claas-christophheitzhausen/Desktop/Master thesis/Code Lehrstuhl/"
    "battery-trading-master/battery-trading/Data_Fetch/Weather/ee_weather_forecast"
)

# 10x15 grid → 5x5 blocks → 2x3 block grid = 6 blocks
BLOCK_H = 5
BLOCK_W = 5
ROW_COL_ZERO_BASED = True

# Wind profile: from 10 m to 120 m (power law)
Z_REF = 10.0
Z_TARGET = 120.0
ALPHA = 0.143  # ≈ 1/7

MIN_FORECAST_SRC = 1
MAX_FORECAST_SRC = 96  # raw up to max. 96h

MAX_OFFSET_HOURS = 23   # 24h window per run
MAX_FORECAST_PANEL = 72 # 72h horizon

PREDICTION_START = pd.Timestamp("2015-07-01 00:00", tz="UTC")
PREDICTION_END   = pd.Timestamp("2025-09-22 23:00", tz="UTC")

SEP = ","
DECIMAL = "."
ENCODING = "utf-8"

U_COL = "u_component_of_wind_10m_above_ground"
V_COL = "v_component_of_wind_10m_above_ground"
TEMP_COL = "temperature_2m_above_ground"
CLOUD_COL = "total_cloud_cover_entire_atmosphere"
RAD_COL = "downward_shortwave_radiation_flux"
CREATION_TIME_COL = "creation_time"   # 12 UTC run
FORECAST_HOURS_COL = "forecast_hours"


# ---------------------------------------------------------------------------
# Helper functions for files
# ---------------------------------------------------------------------------

def discover_input_files() -> List[Path]:
    files = sorted(DATA_DIR.glob("gfs_germany_12utc_*.csv"))
    if not files:
        raise FileNotFoundError(f"No gfs_germany_12utc_*.csv found in {DATA_DIR}")
    return files


def sort_key(path: Path) -> Tuple[int, int]:
    parts = path.stem.split("_")
    year = int(parts[3])
    month = int(parts[4])
    return year, month


def discover_date_range(files: List[Path]) -> Tuple[str, str]:
    files_sorted = sorted(files, key=sort_key)
    p0 = files_sorted[0].stem.split("_")
    p1 = files_sorted[-1].stem.split("_")
    start = f"{int(p0[3]):04d}-{int(p0[4]):02d}"
    end = f"{int(p1[3]):04d}-{int(p1[4]):02d}"
    return start, end


def build_output_path(files: List[Path]) -> Path:
    start, end = discover_date_range(files)
    out_dir = DATA_DIR / "processed_blocks_all"
    out_dir.mkdir(exist_ok=True)
    return out_dir / f"gfs_blocks_hourly_{start}__{end}.csv"


# ---------------------------------------------------------------------------
# Grid / blocks / wind speed
# ---------------------------------------------------------------------------

def compute_blocks(df: pd.DataFrame) -> pd.DataFrame:
    if "row" not in df.columns or "col" not in df.columns:
        raise ValueError("Columns 'row' and 'col' are required.")

    d = df.copy()

    if not ROW_COL_ZERO_BASED:
        d["row"] = d["row"] - 1
        d["col"] = d["col"] - 1

    n_rows = int(d["row"].max()) + 1
    n_cols = int(d["col"].max()) + 1

    if n_rows % BLOCK_H != 0 or n_cols % BLOCK_W != 0:
        raise ValueError(f"Grid {n_rows}x{n_cols} is not divisible by {BLOCK_H}x{BLOCK_W}.")

    n_blocks_h = n_rows // BLOCK_H  # 2
    n_blocks_w = n_cols // BLOCK_W  # 3

    d["block_row"] = d["row"] // BLOCK_H
    d["block_col"] = d["col"] // BLOCK_W
    d["block_id"] = d["block_row"] * n_blocks_w + d["block_col"]

    return d


def add_wind_speed_120m(df: pd.DataFrame) -> pd.DataFrame:
    if U_COL not in df.columns or V_COL not in df.columns:
        raise ValueError(f"Columns {U_COL} and/or {V_COL} are missing.")

    d = df.copy()
    speed_ref = np.sqrt(d[U_COL] ** 2 + d[V_COL] ** 2)

    if Z_REF <= 0 or Z_TARGET <= 0:
        raise ValueError("Z_REF and Z_TARGET must be > 0.")

    factor = (Z_TARGET / Z_REF) ** ALPHA if Z_REF != Z_TARGET else 1.0
    d["wind_speed_120m"] = speed_ref * factor
    return d


# ---------------------------------------------------------------------------
# Processing a single monthly file into block runs
# ---------------------------------------------------------------------------

def process_single_file_to_block_runs(path: Path) -> pd.DataFrame:
    print(f"Processing {path.name} ...")
    df = pd.read_csv(path, sep=SEP, decimal=DECIMAL, encoding=ENCODING)

    required = [
        "row", "col", "latitude", "longitude",
        CREATION_TIME_COL, FORECAST_HOURS_COL,
        U_COL, V_COL, TEMP_COL, CLOUD_COL, RAD_COL,
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"File {path.name} is missing columns: {missing}")

    # Run time in UTC (12 UTC)
    rt = pd.to_datetime(df[CREATION_TIME_COL], unit="ms", utc=True)
    df["run_time"] = rt.dt.floor("D") + pd.Timedelta(hours=12)

    df["forecast_h"] = df[FORECAST_HOURS_COL].astype(int)

    df = df[
        (df["forecast_h"] >= MIN_FORECAST_SRC)
        & (df["forecast_h"] <= MAX_FORECAST_SRC)
    ].copy()

    if df.empty:
        print(f"  -> no rows in horizon {MIN_FORECAST_SRC}..{MAX_FORECAST_SRC}")
        return pd.DataFrame()

    df = compute_blocks(df)
    df = add_wind_speed_120m(df)

    group_cols = ["block_id", "block_row", "block_col", "run_time", "forecast_h"]
    agg = (
        df.groupby(group_cols, as_index=False)
          .agg({
              "latitude": "mean",
              "longitude": "mean",
              "wind_speed_120m": "mean",
              TEMP_COL: "mean",
              CLOUD_COL: "mean",
              RAD_COL: "mean",
          })
    )

    agg["valid_time"] = agg["run_time"] + pd.to_timedelta(agg["forecast_h"], unit="h")
    return agg


# ---------------------------------------------------------------------------
# valid_time time series per block (with interpolation)
# ---------------------------------------------------------------------------

def normalize_forecast_leads(all_df: pd.DataFrame) -> pd.DataFrame:
    """
    Per block:
      - select the latest forecast for each valid_time (largest run_time)
      - build an hourly grid via date_range
      - fill gaps via interpolation, edges via ffill/bfill
      - IMPORTANT: extend the index to the globally required range
        so that for all (prediction_time, forecast_h) 1..72 there is
        actually a valid_time entry available.
    """
    print("Building hourly valid_time series per block ...")

    if "valid_time" not in all_df.columns:
        all_df = all_df.copy()
        all_df["valid_time"] = all_df["run_time"] + pd.to_timedelta(
            all_df["forecast_h"], unit="h"
        )

    all_df["valid_time"] = pd.to_datetime(all_df["valid_time"], utc=True)

    key_cols = ["block_id", "block_row", "block_col"]
    var_cols = ["latitude", "longitude", "wind_speed_120m",
                TEMP_COL, CLOUD_COL, RAD_COL]

    # globally required valid_time range for the panel:
    # earliest valid_time: PREDICTION_START + 1h
    # latest valid_time:   PREDICTION_END + MAX_FORECAST_PANEL h
    global_needed_start = PREDICTION_START + pd.Timedelta(hours=1)
    global_needed_end   = PREDICTION_END + pd.Timedelta(hours=MAX_FORECAST_PANEL)

    parts = []

    for (bid, brow, bcol), g in all_df.groupby(key_cols, group_keys=False):
        g = g.sort_values(["valid_time", "run_time"])

        # latest forecast per valid_time
        g_last = g.groupby("valid_time", as_index=False).last()
        g_last = g_last.set_index("valid_time").sort_index()

        # raw data range of this block
        raw_min = g_last.index.min()
        raw_max = g_last.index.max()

        # choose the index so that it covers both the raw data
        # and the globally required range
        start = min(raw_min, global_needed_start)
        end   = max(raw_max, global_needed_end)

        full_index = pd.date_range(
            start=start,
            end=end,
            freq="H",
            tz=g_last.index.tz,
        )
        g_full = g_last.reindex(full_index)

        g_full["block_id"] = bid
        g_full["block_row"] = brow
        g_full["block_col"] = bcol

        # time interpolation inside, then edges via ffill/bfill
        g_full[var_cols] = g_full[var_cols].interpolate(
            method="time", limit_direction="both"
        )
        g_full[var_cols] = g_full[var_cols].ffill().bfill()

        g_full = g_full.reset_index().rename(columns={"index": "valid_time"})
        parts.append(g_full[key_cols + ["valid_time"] + var_cols])

    normalized = pd.concat(parts, ignore_index=True)
    return normalized

# ---------------------------------------------------------------------------
# 72h forecast panels – vectorized per block
# ---------------------------------------------------------------------------

def make_hourly_prediction_panel(norm_df: pd.DataFrame,
                                 all_runs: pd.DataFrame) -> pd.DataFrame:
    """
    Generates 72h forecast panels, started from the 12-UTC runs, but vectorized:

    For each block:
      1) Take all runs of this block.
      2) For each run and offset 0..23: prediction_time = run_time + offset.
      3) For each prediction_time and h = 1..72:
           valid_time = prediction_time + h.
      4) Join on norm_df[(block_id, valid_time)] → features.

    No more triple-nested Python loop → significantly faster.
    """
    print("Generating hourly prediction panels (72h) from runs (vectorized) ...")

    norm_df = norm_df.copy()
    norm_df["valid_time"] = pd.to_datetime(norm_df["valid_time"], utc=True)

    feature_cols = [
        "latitude", "longitude",
        "wind_speed_120m",
        TEMP_COL, CLOUD_COL, RAD_COL,
    ]

    # All unique runs
    runs = (
        all_runs[["block_id", "block_row", "block_col", "run_time"]]
        .drop_duplicates()
        .copy()
    )
    runs["run_time"] = pd.to_datetime(runs["run_time"], utc=True)

    parts = []

    # work per block → less memory
    for (bid, brow, bcol), runs_b in runs.groupby(
        ["block_id", "block_row", "block_col"], group_keys=False
    ):
        norm_b = norm_df[norm_df["block_id"] == bid].copy()
        norm_b = norm_b.set_index("valid_time")[feature_cols].sort_index()

        # Offsets 0..23
        offsets = pd.DataFrame({"offset_h": range(MAX_OFFSET_HOURS + 1)})
        offsets["key"] = 1

        runs_b = runs_b.copy()
        runs_b["key"] = 1

        # Cartesian product Runs × Offsets
        pred = runs_b.merge(offsets, on="key").drop(columns="key")
        pred["prediction_time"] = pred["run_time"] + pd.to_timedelta(
            pred["offset_h"], unit="h"
        )

        # Global time filter
        pred = pred[
            (pred["prediction_time"] >= PREDICTION_START)
            & (pred["prediction_time"] <= PREDICTION_END)
        ].copy()

        if pred.empty:
            continue

        # Horizons 1..72
        h_df = pd.DataFrame({"forecast_h": range(1, MAX_FORECAST_PANEL + 1)})
        h_df["key"] = 1
        pred["key"] = 1

        panel_b = pred.merge(h_df, on="key").drop(columns="key")

        panel_b["valid_time"] = panel_b["prediction_time"] + pd.to_timedelta(
            panel_b["forecast_h"], unit="h"
        )

        # Join with norm_b (index=valid_time)
        panel_b = panel_b.set_index("valid_time")
        panel_b = panel_b.join(norm_b, how="inner")  # only where we have data
        panel_b = panel_b.reset_index()

        # Keep only meaningful columns
        panel_b = panel_b[
            [
                "block_id", "block_row", "block_col",
                "prediction_time", "forecast_h",
                "latitude", "longitude",
                "wind_speed_120m",
                TEMP_COL, CLOUD_COL, RAD_COL,
            ]
        ]

        parts.append(panel_b)

    if not parts:
        return pd.DataFrame()

    panel = pd.concat(parts, ignore_index=True)

    # Time filter again for safety
    panel = panel[
        (panel["prediction_time"] >= PREDICTION_START)
        & (panel["prediction_time"] <= PREDICTION_END)
    ].copy()

    panel = panel.sort_values(
        ["block_id", "prediction_time", "forecast_h"]
    ).reset_index(drop=True)

    return panel


# ---------------------------------------------------------------------------
# main()
# ---------------------------------------------------------------------------

def main():
    files = discover_input_files()
    files = sorted(files, key=sort_key)

    print(f"{len(files)} files found in folder {DATA_DIR}:")
    for f in files:
        print("  -", f.name)

    out_csv = build_output_path(files)
    print(f"Output CSV : {out_csv}")

    # 1) generate block-aggregated runs per file
    parts: List[pd.DataFrame] = []
    for f in files:
        part = process_single_file_to_block_runs(f)
        if not part.empty:
            parts.append(part)

    if not parts:
        print("WARNING: No data processed.")
        return

    all_runs = pd.concat(parts, ignore_index=True)
    print(
        f"Block runs: {len(all_runs)} rows, "
        f"{all_runs['block_id'].nunique()} blocks, "
        f"{all_runs['run_time'].dt.date.nunique()} run days"
    )

    # 2) build hourly valid_time series per block (with interpolation)
    norm = normalize_forecast_leads(all_runs)

    # 3) generate 72h forecast panels from runs + valid_time time series
    panel = make_hourly_prediction_panel(norm, all_runs)

    if panel.empty:
        print("WARNING: Panel empty after prediction panel generation / time filter.")
        return

    # 4) build block center from lat/lon
    panel["block_center"] = (
        panel["latitude"].round(4).astype(str)
        + ","
        + panel["longitude"].round(4).astype(str)
    )

    # 5) Keep only relevant columns
    out_cols = [
        "block_id", "block_row", "block_col",
        "latitude", "longitude", "block_center",
        "prediction_time", "forecast_h",
        "wind_speed_120m",
        TEMP_COL, CLOUD_COL, RAD_COL,
    ]
    panel = panel[out_cols].sort_values(
        ["block_id", "prediction_time", "forecast_h"]
    ).reset_index(drop=True)

    # 6) Write CSV
    panel.to_csv(
        out_csv,
        index=False,
        sep=SEP,
        decimal=DECIMAL,
        encoding=ENCODING,
    )

    print(f"Finished hourly block features saved to: {out_csv}")
    print(
        f"Rows: {len(panel)}, "
        f"Blocks: {panel['block_id'].nunique()}, "
        f"Period: {panel['prediction_time'].min()} .. {panel['prediction_time'].max()}"
    )


if __name__ == "__main__":
    main()