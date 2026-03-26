#!/usr/bin/env python3
# This script reads raw weather pixel data, removes predefined problematic coordinates, imputes missing values, aggregates the data into block-level hourly means, creates a wide-format output, applies per-variable min-max normalization to [0,1], saves both outputs, and prints diagnostic summaries.

import argparse
from pathlib import Path
from typing import List, Tuple
import numpy as np
import pandas as pd


"""
This script reads raw weather grid data, removes predefined problematic latitude/longitude coordinates,
imputes missing values using temporal and block-level information, aggregates pixel-level values into hourly block-level means,
reshapes the result into a wide format, applies per-variable min-max normalization to the range [0,1], 
saves both the aggregated and normalized outputs as CSV files,
and prints diagnostic summaries about removed coordinates, block coverage, and variable ranges 
"""

GRID_HEIGHT = 10
GRID_WIDTH = 15
BLOCK_H = 5
BLOCK_W = 5
N_BLOCKS_H = GRID_HEIGHT // BLOCK_H
N_BLOCKS_W = GRID_WIDTH // BLOCK_W

BAD_COORDS: List[Tuple[float, float]] = [
    (54.7085, 6.175666666666670),
    (54.7085, 6.787),
    (54.7085, 7.398333333333330),
    (54.7085, 8.009666666666670),
    (54.7085, 8.621000000000000),
    (54.7085, 9.232333333333330),
    (54.7085, 9.843666666666670),
    (54.7085, 10.455000000000000),
    (54.7085, 11.066333333333300),
    (54.7085, 11.677666666666700),
    (54.7085, 12.289000000000000),
    (54.7085, 12.900333333333300),
    (54.7085, 13.511666666666700),
    (54.7085, 14.123000000000000),
    (54.7085, 14.734333333333300),
    (53.9255, 6.175666666666670),
    (53.9255, 6.787),
    (53.9255, 7.398333333333330),
    (53.9255, 8.009666666666670),
    (53.9255, 8.621000000000000),
]


def parse_args():
    ap = argparse.ArgumentParser(
        description="RAW → block means (6 blocks, hourly) + per-variable [0,1] normalization; removes bad coordinates and imputes NaN."
    )
    ap.add_argument(
        "--raw_csv",
        default="/Users/claas-christophheitzhausen/Desktop/Master thesis/Code Lehrstuhl/battery-trading-master/battery-trading/Data_Fetch/Weather/mini_raw_2015-01-05_00-02h.csv",
        help="Input: raw data per pixel/time step",
    )
    ap.add_argument(
        "--out_csv",
        default="/Users/claas-christophheitzhausen/Desktop/Master thesis/Code Lehrstuhl/battery-trading-master/battery-trading/Data_Fetch/Weather/mini_blocks_2015-01-05_00-02h.csv",
        help="Output: block means (wide format)",
    )
    ap.add_argument(
        "--norm_out_csv",
        default="/Users/claas-christophheitzhausen/Desktop/Master thesis/Code Lehrstuhl/battery-trading-master/battery-trading/Data_Fetch/Weather/mini_blocks_2015-01-05_00-02h_normalized.csv",
        help="Additional output: block means normalized to [0,1] per variable (wide format)",
    )
    ap.add_argument("--sep", default=";", help="CSV separator")
    ap.add_argument("--decimal", default=",", help="CSV decimal separator")
    ap.add_argument("--encoding", default="utf-8-sig", help="CSV encoding")
    ap.add_argument("--round_bad", type=int, default=5, help="Rounding digits for bad-coordinate matching")
    return ap.parse_args()


def block_rc_from_blockid(bid: int) -> Tuple[int, int]:
    br = bid // N_BLOCKS_W
    bc = bid % N_BLOCKS_W
    return br, bc


def block_label(bid: int) -> str:
    br, bc = block_rc_from_blockid(bid)
    return f"B{br}{bc}"


def infer_variables_from_raw(df: pd.DataFrame) -> List[str]:
    base_cols = {"time", "row", "col", "block_id", "latitude", "longitude"}
    return [c for c in df.columns if c not in base_cols]


def build_bad_lookup(round_digits: int):
    return {(round(lat, round_digits), round(lon, round_digits)) for lat, lon in BAD_COORDS}


def good_guess_impute(df: pd.DataFrame, variables: List[str]) -> pd.DataFrame:
    out = df.sort_values(["row", "col", "time"]).copy()

    for var in variables:
        out[var] = (
            out.groupby(["row", "col"], group_keys=False)[var]
            .apply(lambda s: s.ffill().bfill())
        )

    for var in variables:
        mask = out[var].isna()
        if mask.any():
            blk_mean = out.groupby(["time", "block_id"], as_index=False)[var].transform("mean")
            out.loc[mask, var] = blk_mean[mask]

    for var in variables:
        med = out[var].median(skipna=True)
        out[var] = out[var].fillna(med)

    return out


def normalize_01_by_variable(agg_wide: pd.DataFrame, variables: List[str]) -> pd.DataFrame:
    norm = agg_wide.copy()
    for var in variables:
        var_cols = [c for c in norm.columns if c.endswith(f"__{var}")]
        if not var_cols:
            continue
        vmin = pd.concat([norm[c] for c in var_cols], axis=0).min(skipna=True)
        vmax = pd.concat([norm[c] for c in var_cols], axis=0).max(skipna=True)
        denom = vmax - vmin
        if pd.isna(vmin) or pd.isna(vmax) or denom == 0:
            for c in var_cols:
                norm[c] = 0.0
            print(f"[Norm] Warning: {var}: vmax==vmin or NaN → set to 0.")
        else:
            for c in var_cols:
                norm[c] = (norm[c] - vmin) / denom
    return norm


def main():
    args = parse_args()

    df = pd.read_csv(
        args.raw_csv,
        sep=args.sep,
        decimal=args.decimal,
        encoding=args.encoding,
        parse_dates=["time"],
    )

    bad_lookup = build_bad_lookup(args.round_bad)
    latr = df["latitude"].round(args.round_bad)
    lonr = df["longitude"].round(args.round_bad)
    bad_mask = [(latr.iat[i], lonr.iat[i]) in bad_lookup for i in range(len(df))]
    bad_mask = pd.Series(bad_mask, index=df.index)

    removed_coords = (
        df.loc[bad_mask, ["latitude", "longitude"]]
        .drop_duplicates()
        .sort_values(["latitude", "longitude"])
        .values.tolist()
    )

    df = df.loc[~bad_mask].copy()

    variables = infer_variables_from_raw(df)
    if not variables:
        raise RuntimeError("No variable columns found — check raw file.")
    print(f"Variables detected: {', '.join(variables)}")

    df = good_guess_impute(df, variables)

    grp = df.groupby(["time", "block_id"], as_index=False)[variables].mean()
    grp["block_label"] = grp["block_id"].apply(block_label)

    wide_parts = []
    for var in variables:
        piv = grp.pivot(index="time", columns="block_label", values=var)
        piv.columns = [f"{c}__{var}" for c in piv.columns]
        wide_parts.append(piv)

    agg_wide = pd.concat(wide_parts, axis=1).sort_index()
    agg_wide = agg_wide.reset_index()

    Path(args.out_csv).parent.mkdir(parents=True, exist_ok=True)
    agg_wide.to_csv(
        args.out_csv,
        index=False,
        sep=args.sep,
        decimal=args.decimal,
        encoding=args.encoding,
    )

    norm_wide = normalize_01_by_variable(agg_wide, variables)
    norm_wide = norm_wide.round(2)
    norm_wide.to_csv(
        args.norm_out_csv,
        index=False,
        sep=args.sep,
        decimal=args.decimal,
        encoding=args.encoding,
    )

    print("\nRemoved problematic coordinates (Lat, Lon):")
    if removed_coords:
        for lat, lon in removed_coords:
            print(f"  {lat:.5f}\t{lon:.5f}")
    else:
        print("  (none)")

    print("\nSummary per block (after removal):")
    px = (
        df.groupby(["row", "col", "block_id"], as_index=False)
        .agg(latitude=("latitude", "first"), longitude=("longitude", "first"))
    )
    for bid, sub in px.groupby("block_id"):
        lab = block_label(bid)
        n = len(sub)
        lat_min, lat_max = sub["latitude"].min(), sub["latitude"].max()
        lon_min, lon_max = sub["longitude"].min(), sub["longitude"].max()
        print(
            f"  {lab}: {n:3d} pixels | "
            f"lat [{lat_min:.5f}, {lat_max:.5f}]  lon [{lon_min:.5f}, {lon_max:.5f}]"
        )

    print("\nMin/Max per variable (before normalization):")
    for var in variables:
        var_cols = [c for c in agg_wide.columns if c.endswith(f"__{var}")]
        vmin = pd.concat([agg_wide[c] for c in var_cols], axis=0).min(skipna=True)
        vmax = pd.concat([agg_wide[c] for c in var_cols], axis=0).max(skipna=True)
        print(f"  {var:>24s}: min={vmin:.5f}  max={vmax:.5f}")


if __name__ == "__main__":
    main()