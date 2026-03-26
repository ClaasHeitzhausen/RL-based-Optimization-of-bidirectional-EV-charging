from __future__ import annotations
import time
from datetime import datetime, timezone
from typing import Optional, List
import pandas as pd
import requests

EC_URL = "https://api.energy-charts.info/price"
CUT_UTC = pd.Timestamp("2018-10-01 00:00:00", tz="UTC")  # zone split thing

def _iso_z(ts: pd.Timestamp) -> str:
    if ts.tzinfo is None:
        ts = ts.tz_localize("UTC")
    else:
        ts = ts.tz_convert("UTC")
    return ts.strftime("%Y-%m-%dT%H:%M:%SZ")

def _request_ec(bzn: str, start_ts: pd.Timestamp, end_ts: pd.Timestamp,
                max_retries: int = 4, backoff_base: float = 0.8) -> pd.Series:
    params = {"bzn": bzn, "start": _iso_z(start_ts), "end": _iso_z(end_ts)}
    for attempt in range(max_retries):
        try:
            r = requests.get(EC_URL, params=params, timeout=60)
            r.raise_for_status()
            data = r.json()
            ts = pd.to_datetime(data["unix_seconds"], unit="s", utc=True)
            return pd.Series(data["price"], index=ts, name="day_ahead_price_EUR_per_MWh").sort_index()
        except requests.HTTPError as e:
            code = getattr(e.response, "status_code", None)
            if code in (500, 502, 503, 504) and attempt < max_retries - 1:
                time.sleep((backoff_base ** attempt) * 2.0)
                continue
            raise

def fetch_ec_chunked(bzn: str, start: str | pd.Timestamp, end: str | pd.Timestamp,
                     chunk_days: int = 90, skip_404: bool = False) -> pd.Series:
    """Pulls data in chunks. If skip_404=True, 404 chunks just get ignored and life goes on."""
    start_ts = pd.to_datetime(start, utc=True)
    end_ts = pd.to_datetime(end, utc=True)
    if start_ts >= end_ts:
        raise ValueError(f"start {start_ts} must be before end {end_ts}")

    out: List[pd.Series] = []
    cur = start_ts
    step = pd.Timedelta(days=chunk_days)

    while cur < end_ts:
        nxt = min(cur + step, end_ts)
        try:
            s = _request_ec(bzn, cur, nxt)
            if not s.empty:
                out.append(s)
        except requests.HTTPError as e:
            if skip_404 and getattr(e.response, "status_code", None) == 404:
                # no data in this chunk, so we just move on
                pass
            else:
                raise
        cur = nxt

    if not out:
        return pd.Series(dtype="float64", name="day_ahead_price_EUR_per_MWh")
    series = pd.concat(out).sort_index()
    return series[~series.index.duplicated(keep="last")].rename("day_ahead_price_EUR_per_MWh")

def find_first_available(bzn: str, start_hint: str = "2010-01-01",
                         end_limit: str = "2019-01-01") -> Optional[pd.Timestamp]:
    """
    Tries to find the first available timestamp by poking around in yearly chunks.
    Returns the first timestamp it finds (UTC), or None if nothing shows up.
    """
    cur = pd.to_datetime(start_hint, utc=True)
    end_lim = pd.to_datetime(end_limit, utc=True)
    one_year = pd.Timedelta(days=365)

    while cur < end_lim:
        try:
            s = fetch_ec_chunked(bzn, cur, cur + one_year, chunk_days=120, skip_404=True)
            if not s.empty:
                return s.index.min()
        except requests.HTTPError:
            # if some 5xx nonsense happens, just keep looking
            pass
        cur += one_year
    return None

def build_continuous_de(auto_start_from: str = "2006-01-01",
                        end: Optional[str] = None,
                        save_csv: str = "day_ahead_DE_continuous.csv") -> pd.Series:
    """
    Builds one continuous DE series using only Energy-Charts:
      - up to and including 2018-09-30 23:00 UTC: DE-AT-LU (start gets found automatically)
      - from 2018-10-01 00:00 UTC onward       : DE-LU
    """
    end_ts = pd.to_datetime(end, utc=True) if end else pd.Timestamp(datetime.now(timezone.utc))

    # first find the earliest DE-AT-LU bit (usually something like 2015-01-01)
    first = find_first_available("DE-AT-LU", start_hint=auto_start_from, end_limit=str(CUT_UTC.date()))
    if first is None:
        print("Heads up: no DE-AT-LU data found, so we just start with DE-LU from 2018-10-01.")
        early = pd.Series(dtype="float64", name="day_ahead_price_EUR_per_MWh_2")
    else:
        early_end_inclusive = CUT_UTC - pd.Timedelta(hours=1)
        early = fetch_ec_chunked("DE-AT-LU", first, early_end_inclusive, chunk_days=120, skip_404=True)

    # late part: DE-LU
    late = fetch_ec_chunked("DE-LU", CUT_UTC, end_ts, chunk_days=120, skip_404=False)

    combined = pd.concat([early, late]).sort_index()
    combined = combined[~combined.index.duplicated(keep="last")]

    combined.to_csv(save_csv, sep=";", decimal=",")
    print(f"Saved: {save_csv} | Period: {combined.index.min()} → {combined.index.max()} | Values: {len(combined)}")
    return combined

if __name__ == "__main__":
    # builds the full series; start gets pushed forward automatically to the first available DE-AT-LU chunk
    build_continuous_de(auto_start_from="2006-01-01", save_csv="day_ahead_DE_continuous.csv")