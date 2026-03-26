#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
testing of clustering by manually chosen coordinates
"""



import json
from pathlib import Path
from typing import List, Tuple, Optional

import numpy as np
import pandas as pd

HOME_LAT: float = 51.16544454231339      
HOME_LON: float = 6.449726526732822       
HOME_RADIUS_M: float = 2000.0    


LOCAL_TZ: Optional[str] = None 


class Args:
    json_path = "/Users/claas-christophheitzhausen/Desktop/Master thesis/Code Lehrstuhl/battery-trading-master/battery-trading/sensor_57509f9ae4b09078f986a130_first700_summary_2.json"
    out_json = "/Users/claas-christophheitzhausen/Desktop/Master thesis/Code Lehrstuhl/battery-trading-master/trips_annotiert_130_HOMEFIX3.json"
    out_hourly = "/Users/claas-christophheitzhausen/Desktop/Master thesis/Code Lehrstuhl/battery-trading-master/trips_home_hourly_130_HOMEFIX3.csv"
    out_debug = "/Users/claas-christophheitzhausen/Desktop/Master thesis/Code Lehrstuhl/battery-trading-master/home_debug_130_HOMEFIX3.csv"  # optional; None zum Deaktivieren



R_EARTH = 6_371_000.0  # Meter

def haversine_m(lat1, lon1, lat2, lon2):
    """Haversine-Distanz in Meter"""
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat/2.0)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2.0)**2
    c = 2.0 * np.arcsin(np.sqrt(a))
    return R_EARTH * c

def is_inside_home(lat: Optional[float], lon: Optional[float],
                   home_lat: float, home_lon: float, radius_m: float) -> bool:
    if lat is None or lon is None:
        return False
    d = float(haversine_m(lat, lon, home_lat, home_lon))
    return d <= radius_m


def build_points_df(tracks: List[dict]) -> pd.DataFrame:
    rows = []
    for tr in tracks:
        coords = tr.get("coords", {})
        rows.append({
            "track_id": tr.get("track_id"),
            "type": "departure",
            "t": pd.to_datetime(coords.get("start_time") or tr.get("begin"), utc=True),
            "lat": coords.get("start_lat"),
            "lon": coords.get("start_lon"),
        })
        rows.append({
            "track_id": tr.get("track_id"),
            "type": "arrival",
            "t": pd.to_datetime(coords.get("end_time") or tr.get("end"), utc=True),
            "lat": coords.get("end_lat"),
            "lon": coords.get("end_lon"),
        })
    df = pd.DataFrame(rows).dropna(subset=["lat", "lon", "t"]).sort_values("t").reset_index(drop=True)
    return df


def annotate_tracks(tracks: List[dict], home_center: Tuple[float, float], radius_m: float) -> List[dict]:
    """
    Fügt jeder Fahrt Felder hinzu:
      - at_home_start: Startpunkt im Home-Geofence
      - at_home_end:   Endpunkt im Home-Geofence
    """
    home_lat, home_lon = home_center
    out = []
    for tr in tracks:
        coords = tr.get("coords", {})
        s_lat, s_lon = coords.get("start_lat"), coords.get("start_lon")
        e_lat, e_lon = coords.get("end_lat"), coords.get("end_lon")
        tr_out = dict(tr)
        tr_out["at_home_start"] = is_inside_home(s_lat, s_lon, home_lat, home_lon, radius_m)
        tr_out["at_home_end"]   = is_inside_home(e_lat, e_lon, home_lat, home_lon, radius_m)
        out.append(tr_out)
    return out


def build_hourly_home_series(df_points: pd.DataFrame,
                             home_center: Tuple[float, float],
                             radius_m: float,
                             tz: Optional[str] = None) -> pd.DataFrame:

    home_lat, home_lon = home_center
    df = df_points.sort_values("t").copy()
    if df.empty or len(df) == 1:
        return pd.DataFrame({"timestamp": [], "at_home": []})

    # Distanz jedes Events zum Home
    df["dist_home_m"] = haversine_m(df["lat"].to_numpy(), df["lon"].to_numpy(), home_lat, home_lon)
    df["inside_home"] = df["dist_home_m"] <= float(radius_m)

    # Event-Intervalle
    intervals = []
    for i in range(len(df)-1):
        cur = df.iloc[i]; nxt = df.iloc[i+1]
        if nxt["t"] <= cur["t"]:
            continue
        if cur["type"] == "arrival":
            at_home = 1 if cur["inside_home"] else 0
        else:
            at_home = 0
        intervals.append((cur["t"], nxt["t"], at_home))

    if not intervals:
        return pd.DataFrame({"timestamp": [], "at_home": []})

    start_ts = min(s for s, _, _ in intervals).floor("H")
    end_ts = max(e for _, e, _ in intervals).ceil("H")
    hours = pd.date_range(start_ts, end_ts, freq="H", tz="UTC")

    def status_at(ts):
        mid = ts + pd.Timedelta(minutes=30)
        for (s, e, ah) in intervals:
            if s <= mid <= e:
                return ah
        return 0

    series = pd.DataFrame({
        "timestamp": hours,
        "at_home": [status_at(ts) for ts in hours]
    })

    if tz:
        series["timestamp"] = series["timestamp"].dt.tz_convert(tz)
    return series

def build_debug_points(df_points: pd.DataFrame,
                       home_center: Tuple[float, float],
                       radius_m: float) -> pd.DataFrame:
    """Debug-Tabelle mit Distanz zum Home und Inside-Flag für jeden Start/Endpunkt."""
    home_lat, home_lon = home_center
    df = df_points.copy()
    df["dist_home_m"] = haversine_m(df["lat"].to_numpy(), df["lon"].to_numpy(), home_lat, home_lon)
    df["inside_home"] = df["dist_home_m"] <= float(radius_m)
    return df[["track_id", "type", "t", "lat", "lon", "dist_home_m", "inside_home"]]

def main():
    args = Args()

    p_in = Path(args.json_path)
    if not p_in.exists():
        raise FileNotFoundError(f"Eingabe nicht gefunden: {p_in}")
    with open(p_in, "r", encoding="utf-8") as f:
        tracks = json.load(f)
        if not isinstance(tracks, list):
            raise ValueError("JSON muss eine Liste von Fahrten sein.")
        
    df_pts = build_points_df(tracks)
    if df_pts.empty:
        raise RuntimeError("Keine Punkte erzeugt – Eingabedaten prüfen.")

    ann = annotate_tracks(tracks, (HOME_LAT, HOME_LON), HOME_RADIUS_M)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_json, "w", encoding="utf-8") as f:
            json.dump(ann, f, ensure_ascii=False, indent=2)
        print(f"[OK] Annotierte JSON: {args.out_json}")

    hourly = build_hourly_home_series(df_pts, (HOME_LAT, HOME_LON), HOME_RADIUS_M, tz=None)
    if LOCAL_TZ:
        hourly_local = hourly.copy()
        hourly_local["timestamp"] = hourly_local["timestamp"].dt.tz_convert(LOCAL_TZ)
        out_local = Path(args.out_hourly).with_name(Path(args.out_hourly).stem + "_LOCAL.csv")
        hourly_local.to_csv(out_local, index=False)
        print(f"[OK] Hourly CSV (lokal, {LOCAL_TZ}): {out_local}")

    if args.out_hourly:
        Path(args.out_hourly).parent.mkdir(parents=True, exist_ok=True)
        hourly.to_csv(args.out_hourly, index=False)
        print(f"[OK] Hourly CSV (UTC): {args.out_hourly}  | Umfang: {len(hourly)} Zeilen")

    if args.out_debug:
        dbg = build_debug_points(df_pts, (HOME_LAT, HOME_LON), HOME_RADIUS_M)
        dbg["t"] = dbg["t"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        Path(args.out_debug).parent.mkdir(parents=True, exist_ok=True)
        dbg.to_csv(args.out_debug, index=False)
        print(f"[OK] Debug CSV: {args.out_debug}")

    inside_rate = float(np.mean(dbg["inside_home"])) if args.out_debug else np.nan
    print("\n--- Zusammenfassung ---")
    print(f"Home: lat={HOME_LAT:.6f}, lon={HOME_LON:.6f}, radius={HOME_RADIUS_M:.0f} m")
    print(f"Events gesamt: {len(df_pts)}  |  Inside-Rate: {inside_rate if not np.isnan(inside_rate) else 'n/a'}")

if __name__ == "__main__":
    main()

