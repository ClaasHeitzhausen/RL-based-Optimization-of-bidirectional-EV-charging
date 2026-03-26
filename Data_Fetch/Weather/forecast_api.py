#!/usr/bin/env python3
import argparse
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import xarray as xr

# ------------------------------------------------------------
# GFS ds084.2 (0.25°) configuration
# ------------------------------------------------------------

GFS_ROOT = "/Users/claas-christophheitzhausen/Desktop/Master thesis/Code Lehrstuhl/battery-trading-master/battery-trading/Data_Fetch/Weather"


def gfs_file_path(init_time: datetime, lead_hours: int) -> Path:
    """
    Path for GFS ds084.2 (0.25°), typical filename:
    gfs.t{HH}z.pgrb2.0p25.f{FFF}
    Folder structure: {ROOT}/{YYYY}/{MM}/{DD}/...
    """
    y = init_time.year
    m = init_time.month
    d = init_time.day
    h = init_time.hour
    fff = f"{lead_hours:03d}"
    return (
        Path(GFS_ROOT)
        / f"{y:04d}"
        / f"{m:02d}"
        / f"{d:02d}"
        / f"gfs.t{h:02d}z.pgrb2.0p25.f{fff}"
    )



VARMAP = {
    "temperature_2m": "t2m",             # 2 m temperature
    "u_wind_100m": "u100",               # U component at 100 m
    "v_wind_100m": "v100",               # V component at 100 m
    "precipitation_acc": "tp",           # accumulated precipitation total
    "shortwave_radiation_down": "dswrf"  # downward shortwave radiation
}

GERMANY_BBOX = {
    "lat_min": 47.27,
    "lat_max": 55.10,
    "lon_min": 5.87,
    "lon_max": 15.04,
}



@dataclass(frozen=True)
class GridSpec:
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float
    height: int
    width: int
    block_h: int
    block_w: int

    @property
    def n_blocks_h(self) -> int:
        if self.height % self.block_h != 0:
            raise ValueError("height must be divisible by block_h")
        return self.height // self.block_h

    @property
    def n_blocks_w(self) -> int:
        if self.width % self.block_w != 0:
            raise ValueError("width must be divisible by block_w")
        return self.width // self.block_w

    @property
    def n_blocks(self) -> int:
        return self.n_blocks_h * self.n_blocks_w

    def pixel_center_latlon(self, r: int, c: int) -> Tuple[float, float]:
        lat_span = self.lat_max - self.lat_min
        lon_span = self.lon_max - self.lon_min
        lat = self.lat_max - (r + 0.5) * (lat_span / self.height)
        lon = self.lon_min + (c + 0.5) * (lon_span / self.width)
        return lat, lon

    def block_index_of(self, r: int, c: int) -> Tuple[int, int, int]:
        br = r // self.block_h
        bc = c // self.block_w
        bid = br * self.n_blocks_w + bc
        return br, bc, bid


class BlockAggregator:
    def __init__(
        self,
        time_index: pd.DatetimeIndex,
        variables: List[str],
        n_blocks: int,
        n_blocks_w: int,
        pixels_per_block: int,
    ):
        self.idx = time_index
        self.vars = variables
        self.n_blocks = n_blocks
        self.n_blocks_w = n_blocks_w
        self.ppb = pixels_per_block
        n_hours = len(time_index)
        self.sums: Dict[str, np.ndarray] = {
            v: np.zeros((n_hours, n_blocks), dtype=np.float64) for v in variables
        }
        self.counts: Dict[str, np.ndarray] = {
            v: np.zeros((n_hours, n_blocks), dtype=np.int32) for v in variables
        }
        self.pos = {ts: i for i, ts in enumerate(time_index)}

    def add_pixel_timeseries(self, block_id: int, df: pd.DataFrame):
        if df.empty:
            return
        times = df["time"].values
        for var in self.vars:
            if var not in df.columns:
                continue
            vals = df[var].to_numpy(dtype=np.float64, copy=False)
            for t, v in zip(times, vals):
                ts = pd.to_datetime(t)
                pos = self.pos.get(ts)
                if pos is None or pd.isna(v):
                    continue
                self.sums[var][pos, block_id] += float(v)
                self.counts[var][pos, block_id] += 1

    def finalize(self) -> pd.DataFrame:
        data = {}
        for var, sums in self.sums.items():
            cnt = self.counts[var]
            with np.errstate(invalid="ignore", divide="ignore"):
                mean = np.where(cnt > 0, sums / cnt, np.nan)
            for b in range(self.n_blocks):
                br = b // self.n_blocks_w
                bc = b % self.n_blocks_w
                data[f"B{br}{bc}__{var}"] = mean[:, b]
        out = pd.DataFrame(data, index=self.idx)
        out.index.name = "time"
        return out

# ------------------------------------------------------------
# Time helpers
# ------------------------------------------------------------

def ensure_utc(dt: datetime) -> datetime:
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def parse_iso(s: str) -> datetime:
    dt = datetime.fromisoformat(s.replace("Z", "+00:00"))
    return ensure_utc(dt)


def hourly_index(start: datetime, end: datetime) -> pd.DatetimeIndex:
    return pd.date_range(start=start, end=end, freq="h", tz=timezone.utc)

# ------------------------------------------------------------
# GFS loader
# ------------------------------------------------------------

_ds_cache: Dict[Tuple[datetime, int], xr.Dataset] = {}


def _get_latlon_coords(ds: xr.Dataset) -> Tuple[str, str]:
    """
    Tries to detect the latitude/longitude coordinate names
    (latitude/longitude or lat/lon).
    """
    lat_candidates = ["latitude", "lat"]
    lon_candidates = ["longitude", "lon"]
    lat_name = next((n for n in lat_candidates if n in ds.coords), None)
    lon_name = next((n for n in lon_candidates if n in ds.coords), None)
    if lat_name is None or lon_name is None:
        raise ValueError("Could not find latitude/longitude coordinates in the dataset.")
    return lat_name, lon_name


def open_gfs_dataset(init_time: datetime, lead_hours: int) -> Optional[xr.Dataset]:
    """
    Opens (and caches) a GFS GRIB file for a given init_time + lead_hours.
    Returns an xarray Dataset or None if the file is missing or unreadable.
    """
    key = (init_time, lead_hours)
    if key in _ds_cache:
        return _ds_cache[key]

    path = gfs_file_path(init_time, lead_hours)
    if not path.exists():
        return None

    try:
        ds = xr.open_dataset(
            path,
            engine="cfgrib",
            backend_kwargs={"indexpath": ""},
        )
    except Exception as ex:
        print(f"Error opening {path}: {ex}")
        return None

    _ds_cache[key] = ds
    return ds


def sample_gfs_at_point(ds: xr.Dataset, lat: float, lon: float) -> Dict[str, float]:
    """
    Extracts the required variables at one point (lat, lon) from a GFS dataset.
    Converts -180..180 to 0..360 if needed.
    """
    lat_name, lon_name = _get_latlon_coords(ds)

    # Handle 0..360 longitudes if necessary
    lon_data = ds[lon_name]
    if float(lon_data.max()) > 180 and lon < 0:
        lon = (lon + 360.0) % 360.0

    point = ds.sel({lat_name: lat, lon_name: lon}, method="nearest")

    out: Dict[str, float] = {}

    # Temperature
    tname = VARMAP["temperature_2m"]
    if tname in point:
        out["temperature_2m"] = float(point[tname].values)
    else:
        out["temperature_2m"] = np.nan

    # Wind speed at 100 m
    uname = VARMAP["u_wind_100m"]
    vname = VARMAP["v_wind_100m"]
    if uname in point and vname in point:
        u = float(point[uname].values)
        v = float(point[vname].values)
        out["wind_speed_100m"] = float(np.sqrt(u * u + v * v))
    else:
        out["wind_speed_100m"] = np.nan

    # Shortwave radiation
    swname = VARMAP["shortwave_radiation_down"]
    if swname in point:
        out["shortwave_radiation"] = float(point[swname].values)
    else:
        out["shortwave_radiation"] = np.nan

    # Accumulated precipitation
    tpname = VARMAP["precipitation_acc"]
    if tpname in point:
        out["precipitation_acc"] = float(point[tpname].values)
    else:
        out["precipitation_acc"] = np.nan

    return out

# ------------------------------------------------------------
# Forecast-run assignment (Day0, Day+1, Day+2, Day+3)
# ------------------------------------------------------------

def gfs_cycles_between(start: datetime, end: datetime) -> List[datetime]:
    """
    GFS cycles: 00, 06, 12, 18 UTC.
    Generate a list of init_times in [start, end].
    """
    cur = datetime(start.year, start.month, start.day, tzinfo=timezone.utc)
    cur = cur.replace(hour=(cur.hour // 6) * 6)
    out: List[datetime] = []
    while cur <= end:
        for h in (0, 6, 12, 18):
            t = cur.replace(hour=h)
            if start <= t <= end:
                out.append(t)
        cur += timedelta(days=1)
    out = sorted(set(out))
    return out


def assign_forecast_runs(
    time_index: pd.DatetimeIndex,
    lead_days: List[int]
) -> Dict[pd.Timestamp, Dict[int, Tuple[datetime, int]]]:
    """
    For each verification time ts and each lead day d (0=Day0, 1=Day+1, ...)
    determine an (init_time, lead_hours).

    Simplification:
    - For Day0: latest GFS cycle <= ts, lead = ts - init_time (rounded to full hour).
    - For Day+d: latest GFS cycle with lead ~ d*24h (also rounded).
    """
    runs = gfs_cycles_between(
        time_index.min() - timedelta(days=max(lead_days) + 2),
        time_index.max()
    )
    mapping: Dict[pd.Timestamp, Dict[int, Tuple[datetime, int]]] = {}

    for ts in time_index:
        mapping[ts] = {}
        for d in lead_days:
            best_init: Optional[datetime] = None
            best_lead: Optional[int] = None
            target_lead_hours = d * 24

            for init in runs:
                if init > ts:
                    continue
                lead = (ts - init).total_seconds() / 3600.0
                if lead < 0 or lead > 384:
                    continue
                lead_rounded = int(round(lead))
                if abs(lead_rounded - target_lead_hours) <= 1:
                    if best_init is None or init > best_init:
                        best_init = init
                        best_lead = lead_rounded

            if best_init is not None and best_lead is not None:
                mapping[ts][d] = (best_init, best_lead)

    return mapping

# ------------------------------------------------------------
# CLI
# ------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="GFS ds084.2 pipeline (Day0, Day+1..3) for the DE grid + block means"
    )
    p.add_argument("--lat_min", type=float, default=GERMANY_BBOX["lat_min"])
    p.add_argument("--lat_max", type=float, default=GERMANY_BBOX["lat_max"])
    p.add_argument("--lon_min", type=float, default=GERMANY_BBOX["lon_min"])
    p.add_argument("--lon_max", type=float, default=GERMANY_BBOX["lon_max"])
    p.add_argument("--height", type=int, default=10)
    p.add_argument("--width", type=int, default=15)
    p.add_argument("--block_h", type=int, default=5)
    p.add_argument("--block_w", type=int, default=5)

    # Time range aligned with the original code
    p.add_argument(
        "--start",
        type=str,
        default="2015-01-05T00:00:00",
        help="Start ISO UTC, e.g. 2015-01-05T00:00:00"
    )
    p.add_argument(
        "--end",
        type=str,
        default="2015-01-05T22:00:00",
        help="End ISO UTC inclusive"
    )

    p.add_argument(
        "--leads",
        type=str,
        default="0,1,2,3",
        help="Lead days (0=Day0, 1=Day+1, ...) for *_previous_dayN (0 = without suffix)"
    )

    p.add_argument(
        "--outfile",
        type=str,
        default="gfs_blocks_2015-01-05_2025-09-22.csv",
        help="Block-mean CSV"
    )
    p.add_argument(
        "--raw_outfile",
        type=str,
        default="gfs_raw_2015-01-05_2025-09-22.csv",
        help="Raw data CSV (per pixel & hour)"
    )
    p.add_argument("--sep", type=str, default=";")
    p.add_argument("--decimal", type=str, default=",")
    p.add_argument("--encoding", type=str, default="utf-8-sig")

    return p.parse_args()

# ------------------------------------------------------------
# Main pipeline
# ------------------------------------------------------------

def run():
    args = parse_args()

    start = ensure_utc(parse_iso(args.start))
    end = ensure_utc(parse_iso(args.end))
    if end < start:
        raise ValueError("end must be >= start")

    # Lead days
    try:
        lead_days = sorted({int(x) for x in args.leads.split(",") if x.strip()})
    except ValueError:
        raise ValueError("--leads must be a comma-separated list of integers, e.g. 0,1,2,3")

    # Base variables as in Open-Meteo
    base_vars = ["temperature_2m", "wind_speed_100m", "precipitation", "shortwave_radiation"]

    # Full output variable list (analogous to Open-Meteo: Day0 without suffix)
    all_vars: List[str] = []
    for v in base_vars:
        if 0 in lead_days:
            all_vars.append(v)
        for d in lead_days:
            if d == 0:
                continue
            all_vars.append(f"{v}_previous_day{d}")

    idx = hourly_index(start, end)

    gs = GridSpec(
        lat_min=args.lat_min,
        lat_max=args.lat_max,
        lon_min=args.lon_min,
        lon_max=args.lon_max,
        height=args.height,
        width=args.width,
        block_h=args.block_h,
        block_w=args.block_w,
    )

    print("Building forecast mapping (ts -> DayN -> init_time, lead_hours)...")
    forecast_map = assign_forecast_runs(idx, lead_days)

    # Pixel list
    pixels: List[Tuple[int, int, int, float, float]] = []
    for r in range(gs.height):
        for c in range(gs.width):
            _, _, bid = gs.block_index_of(r, c)
            lat, lon = gs.pixel_center_latlon(r, c)
            pixels.append((r, c, bid, lat, lon))

    total_pixels = len(pixels)
    print(
        f"Grid: {gs.height}x{gs.width} -> {total_pixels} pixels | "
        f"Blocks: {gs.n_blocks_h}x{gs.n_blocks_w}={gs.n_blocks}"
    )

    agg = BlockAggregator(
        time_index=idx,
        variables=all_vars,
        n_blocks=gs.n_blocks,
        n_blocks_w=gs.n_blocks_w,
        pixels_per_block=gs.block_h * gs.block_w,
    )

    # Recreate output files
    for pth in (args.outfile, args.raw_outfile):
        try:
            Path(pth).unlink()
        except FileNotFoundError:
            pass
    write_agg_header = True
    write_raw_header = True

    raw_frames: List[pd.DataFrame] = []

    # Main loop: pixel by pixel
    for pi, (r, c, bid, lat, lon) in enumerate(pixels, start=1):
        rows = []
        # Remember last accumulated precipitation and time for each (lead day, init_time)
        last_acc_precip: Dict[Tuple[int, datetime], float] = {}
        last_time_precip: Dict[Tuple[int, datetime], pd.Timestamp] = {}

        for ts in idx:
            row: Dict[str, object] = {
                "time": ts,
                "row": r,
                "col": c,
                "block_id": bid,
                "latitude": lat,
                "longitude": lon,
            }
            mapping_for_ts = forecast_map.get(ts, {})

            for d in lead_days:
                run_info = mapping_for_ts.get(d)
                if run_info is None:
                    continue
                init_time, lead_hours = run_info
                ds = open_gfs_dataset(init_time, lead_hours)
                if ds is None:
                    continue

                vals = sample_gfs_at_point(ds, lat, lon)

                # Key for precipitation per (lead day, init_time)
                key = (d, init_time)

                acc = vals.get("precipitation_acc", np.nan)
                precip_rate = np.nan

                if not np.isnan(acc):
                    prev_acc = last_acc_precip.get(key)
                    prev_ts = last_time_precip.get(key)

                    if prev_acc is None or prev_ts is None:
                        # First value -> rate unknown
                        precip_rate = np.nan
                    else:
                        dt_hours = (ts - prev_ts).total_seconds() / 3600.0
                        if dt_hours <= 0:
                            precip_rate = np.nan
                        else:
                            diff = acc - prev_acc
                            if diff < 0:
                                # Reset (new accumulation window)
                                precip_rate = np.nan
                            else:
                                precip_rate = diff / dt_hours  # mm/h

                    last_acc_precip[key] = acc
                    last_time_precip[key] = ts

                def out_name(var: str, dlead: int) -> str:
                    if dlead == 0:
                        return var
                    return f"{var}_previous_day{dlead}"

                # Temperature
                if not np.isnan(vals.get("temperature_2m", np.nan)):
                    row[out_name("temperature_2m", d)] = vals["temperature_2m"]

                # Wind
                if not np.isnan(vals.get("wind_speed_100m", np.nan)):
                    row[out_name("wind_speed_100m", d)] = vals["wind_speed_100m"]

                # Shortwave
                if not np.isnan(vals.get("shortwave_radiation", np.nan)):
                    row[out_name("shortwave_radiation", d)] = vals["shortwave_radiation"]

                # Precipitation
                if not np.isnan(precip_rate):
                    row[out_name("precipitation", d)] = precip_rate

            rows.append(row)

        if not rows:
            continue

        df_pix = pd.DataFrame(rows).sort_values("time")
        raw_frames.append(df_pix)

        # Aggregation
        agg.add_pixel_timeseries(bid, df_pix)

        if pi % 10 == 0 or pi == total_pixels:
            print(f"{pi}/{total_pixels} pixels processed", end="\r")

        # Write raw data to disk in batches
        if len(raw_frames) >= 50 or pi == total_pixels:
            raw_all = pd.concat(raw_frames, ignore_index=True)
            ordered_cols = [
                "time", "row", "col", "block_id", "latitude", "longitude"
            ] + [v for v in all_vars if v in raw_all.columns]
            raw_all = raw_all[ordered_cols].sort_values(["time", "row", "col"])
            raw_all.to_csv(
                args.raw_outfile,
                mode="a",
                header=write_raw_header,
                index=False,
                sep=args.sep,
                decimal=args.decimal,
                encoding=args.encoding,
            )
            write_raw_header = False
            raw_frames.clear()

    print()
    print("Finalizing block aggregation...")
    blocks = agg.finalize().reset_index()
    blocks.to_csv(
        args.outfile,
        mode="a",
        header=write_agg_header,
        index=False,
        sep=args.sep,
        decimal=args.decimal,
        encoding=args.encoding,
    )
    print("Done.")

# ------------------------------------------------------------

if __name__ == "__main__":
    run()