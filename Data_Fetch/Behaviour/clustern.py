#!/usr/bin/env python3

from __future__ import annotations
import json
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional

import numpy as np
import pandas as pd

# Clustering stuff
from sklearn.cluster import DBSCAN
try:
    import hdbscan  # type: ignore
    HAVE_HDBSCAN = True
except Exception:
    HAVE_HDBSCAN = False
from sklearn.cluster import OPTICS

import pyproj

R_EARTH = 6_371_000.0  # meters

# Config stuff
@dataclass
class Config:
    # input and output
    json_path: str = \
        "/Users/claas-christophheitzhausen/Desktop/Master thesis/Code Lehrstuhl/battery-trading-master/battery-trading/sensor_574e78cbe4b09078f97bbb4a_first1700_summary_2.json"
    out_json: Optional[str] = \
        "/Users/claas-christophheitzhausen/Desktop/Master thesis/Code Lehrstuhl/battery-trading-master/trips_annotiert_b4a_hdbsca_3.json"
    out_hourly: Optional[str] = \
        "/Users/claas-christophheitzhausen/Desktop/Master thesis/Code Lehrstuhl/battery-trading-master/trips_home_hourly_b4a_hdbscan_3.csv"
    out_debug_csv: Optional[str] = \
        "/Users/claas-christophheitzhausen/Desktop/Master thesis/Code Lehrstuhl/battery-trading-master/home_debug_b4a_hdbscan_3.csv"

    filter_min_trip_m: float = 1.0  # ignore trips shorter than this for home detection
    deduplicate: bool = True

    use_arrivals_only: bool = True
    night_hours: Tuple[int, int] = (15, 2)  # 18..02 as the night window
    morning_dep_hours: Tuple[int, int] = (5, 10)  # 05..10 as the morning window
    timezone: str = "Europe/Berlin"

    # projection, Germany is roughly UTM32N
    epsg_utm: str = "EPSG:32632"

    # clustering params
    min_cluster_size: int = 8
    min_samples: int = 6

    dbscan_eps_m: float = 350.0

    merge_threshold_m: float = 1000.0

    min_radius_m: float = 1000.0
    radius_quantile: float = 0.95

    w_dwell: float = 1.0
    w_night_arr: float = 1.0
    w_morning_dep: float = 1.0


def haversine_m(lat1, lon1, lat2, lon2) -> np.ndarray:
    lat1 = np.radians(lat1)
    lon1 = np.radians(lon1)
    lat2 = np.radians(lat2)
    lon2 = np.radians(lon2)
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    c = 2 * np.arcsin(np.sqrt(a))
    return R_EARTH * c


def geographic_median_weighted(lat: np.ndarray, lon: np.ndarray, w: np.ndarray,
                               tol: float = 1e-7, max_iter: int = 200) -> Tuple[float, float]:
    """Weiszfeld method for a weighted geographic median in degrees."""
    # starting guess, just the weighted mean
    lat0 = float(np.average(lat, weights=w))
    lon0 = float(np.average(lon, weights=w))
    for _ in range(max_iter):
        d = haversine_m(lat, lon, lat0, lon0) + 1e-12
        ww = w / d
        lat1 = float(np.sum(ww * lat) / np.sum(ww))
        lon1 = float(np.sum(ww * lon) / np.sum(ww))
        if float(haversine_m(lat0, lon0, lat1, lon1)) < tol:
            return lat1, lon1
        lat0, lon0 = lat1, lon1
    return lat0, lon0


def to_local(df: pd.DataFrame, tz: str) -> pd.Series:
    return df["t"].dt.tz_convert(tz)


# Input output and preprocessing

def drop_duplicate_tracks(tracks: List[dict]) -> List[dict]:
    seen = set()
    out = []
    for tr in tracks:
        c = tr.get("coords", {})
        key = (
            tr.get("track_id"),
            c.get("start_time"), c.get("end_time"),
            c.get("start_lat"), c.get("start_lon"),
            c.get("end_lat"), c.get("end_lon"),
        )
        if key in seen:
            continue
        seen.add(key)
        out.append(tr)
    return out


def build_points_df(tracks: List[dict]) -> pd.DataFrame:
    rows = []
    for tr in tracks:
        coords = tr.get("coords", {})
        start_t = pd.to_datetime(coords.get("start_time") or tr.get("begin"), utc=True)
        end_t = pd.to_datetime(coords.get("end_time") or tr.get("end"), utc=True)
        rows.append({"track_id": tr.get("track_id"), "type": "departure", "t": start_t,
                     "lat": coords.get("start_lat"), "lon": coords.get("start_lon")})
        rows.append({"track_id": tr.get("track_id"), "type": "arrival", "t": end_t,
                     "lat": coords.get("end_lat"), "lon": coords.get("end_lon")})
    df = pd.DataFrame(rows).dropna(subset=["lat", "lon", "t"]).sort_values("t").reset_index(drop=True)
    df["lat"] = df["lat"].astype(float)
    df["lon"] = df["lon"].astype(float)
    return df


def filter_mini_trips(tracks: List[dict], min_trip_m: float) -> List[dict]:
    out = []
    for tr in tracks:
        c = tr.get("coords", {})
        s_lat, s_lon, e_lat, e_lon = c.get("start_lat"), c.get("start_lon"), c.get("end_lat"), c.get("end_lon")
        if None in (s_lat, s_lon, e_lat, e_lon):
            out.append(tr)
            continue
        d = float(haversine_m(s_lat, s_lon, e_lat, e_lon))
        if d >= min_trip_m:
            out.append(tr)
    return out


# Projection

def project_to_utm(lat: np.ndarray, lon: np.ndarray, epsg_utm: str) -> Tuple[np.ndarray, np.ndarray]:
    tf = pyproj.Transformer.from_crs("EPSG:4326", epsg_utm, always_xy=True)
    x, y = tf.transform(lon, lat)  # always_xy means lon, lat order
    return np.asarray(x), np.asarray(y)


# Clustering

def cluster_arrivals(df_points: pd.DataFrame, cfg: Config) -> pd.Series:
    """Clusters only arrivals, optionally in the night window, in UTM meters, ideally with HDBSCAN."""
    df = df_points[df_points["type"] == "arrival"].copy() if cfg.use_arrivals_only else df_points.copy()

    t_local = to_local(df.assign(t=df_points["t"]), cfg.timezone)
    df["hour_local"] = t_local.dt.hour
    start, end = cfg.night_hours
    if start <= end:
        night_mask = (df["hour_local"] >= start) & (df["hour_local"] <= end)
    else:
        night_mask = (df["hour_local"] >= start) | (df["hour_local"] <= end)
    df_night = df[night_mask].copy()
    if df_night.empty:
        df_night = df.copy()  # if nothing matches, just use everything

    x, y = project_to_utm(df_night["lat"].to_numpy(), df_night["lon"].to_numpy(), cfg.epsg_utm)
    XY = np.column_stack([x, y])

    labels = None
    if HAVE_HDBSCAN:
        try:
            clusterer = hdbscan.HDBSCAN(min_cluster_size=cfg.min_cluster_size,
                                        min_samples=cfg.min_samples,
                                        metric='euclidean', cluster_selection_epsilon=0.0)
            labels = clusterer.fit_predict(XY)
        except Exception:
            labels = None
    if labels is None or (labels >= 0).sum() == 0:
        # OPTICS backup plan
        try:
            optics = OPTICS(min_samples=cfg.min_samples, metric='euclidean', cluster_method='xi', xi=0.05)
            labels = optics.fit_predict(XY)
        except Exception:
            labels = None
    if labels is None or (labels >= 0).sum() == 0:
        # DBSCAN last resort
        eps = cfg.dbscan_eps_m
        labels = DBSCAN(eps=eps, min_samples=cfg.min_samples, metric='euclidean').fit_predict(XY)

    ser = pd.Series(labels, index=df_night.index, name='cluster')
    return ser


def merge_subclusters(df_points: pd.DataFrame, labels: pd.Series, cfg: Config) -> pd.Series:
    """Merges clusters whose centers are closer than merge_threshold_m in UTM."""
    lab = labels.copy()
    valid_idx = lab[lab >= 0].index
    if valid_idx.empty:
        return lab

    pts = df_points.loc[valid_idx, ["lat", "lon"]]

    centers: Dict[int, Tuple[float, float]] = {}
    for cid, rows in pts.groupby(lab.loc[valid_idx]):
        x, y = project_to_utm(rows["lat"].to_numpy(), rows["lon"].to_numpy(), cfg.epsg_utm)
        centers[int(cid)] = (float(x.mean()), float(y.mean()))

    parent = {c: c for c in centers.keys()}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    cids = list(centers.keys())
    for i in range(len(cids)):
        for j in range(i + 1, len(cids)):
            ci, cj = cids[i], cids[j]
            xi, yi = centers[ci]
            xj, yj = centers[cj]
            d = float(np.hypot(xi - xj, yi - yj))
            if d < cfg.merge_threshold_m:
                union(ci, cj)

    # remap labels
    root_map = {c: find(c) for c in cids}
    merged = lab.copy()
    for idx, cid in lab.items():
        if cid >= 0:
            merged.at[idx] = root_map[int(cid)]
    # re encode roots to 0..K 1
    roots = sorted(set(merged[merged >= 0].unique()))
    remap = {r: i for i, r in enumerate(roots)}
    merged = merged.apply(lambda x: remap.get(int(x), -1) if x >= 0 else -1)
    return merged


# Home and geofence stuff

def score_and_pick_home(df_all_pts: pd.DataFrame, arrival_labels: pd.Series, cfg: Config) -> int:
    centers: Dict[int, Tuple[float, float]] = {}
    for cid, rows in df_all_pts.loc[arrival_labels.index].groupby(arrival_labels):
        if cid < 0:
            continue
        centers[int(cid)] = (float(rows["lat"].mean()), float(rows["lon"].mean()))
    if not centers:
        raise RuntimeError("No cluster centers available.")

    def nearest_label(row) -> int:
        best, best_d = -1, 1e18
        for cid, (clat, clon) in centers.items():
            d = float(haversine_m(row.lat, row.lon, clat, clon))
            if d < best_d:
                best_d = d
                best = cid

        return best if best_d <= 2000.0 else -1

    df = df_all_pts.copy()
    df["cluster"] = df.apply(nearest_label, axis=1)

    df = df.sort_values("t").copy()
    df["is_arr"] = df["type"].eq("arrival")
    df["next_t"] = df["t"].shift(-1)
    df["next_cluster"] = df["cluster"].shift(-1)
    same_cluster = df["cluster"].eq(df["next_cluster"]) & df["is_arr"]
    dwell_h = (df["next_t"] - df["t"]).dt.total_seconds() / 3600.0
    df["dwell_h"] = np.where(same_cluster, dwell_h, 0.0)
    dwell = df.groupby("cluster")["dwell_h"].sum()

    t_local = df["t"].dt.tz_convert(cfg.timezone)
    hours = df.assign(hour=t_local.dt.hour)
    start, end = cfg.night_hours
    if start <= end:
        night_mask = (hours["hour"] >= start) & (hours["hour"] <= end)
    else:
        night_mask = (hours["hour"] >= start) | (hours["hour"] <= end)
    night_arr = hours[(hours["type"].eq("arrival")) & night_mask].groupby("cluster").size()

    m0, m1 = cfg.morning_dep_hours
    morning_dep = hours[(hours["type"].eq("departure")) & (hours["hour"].between(m0, m1))].groupby("cluster").size()

    score = (
        dwell.fillna(0) * cfg.w_dwell
        + night_arr.fillna(0) * cfg.w_night_arr
        + morning_dep.fillna(0) * cfg.w_morning_dep
    )
    if score.empty:
        raise RuntimeError("No cluster could be scored, so there probably are not enough events.")
    return int(score.sort_values(ascending=False).index[0])


def build_geofence(df_all_pts: pd.DataFrame, cluster_id: int, cfg: Config) -> Tuple[float, float, float, pd.DataFrame]:
    """Computes the home center as a weighted geographic median and a radius from all points in the cluster."""
    pts = df_all_pts[df_all_pts["cluster"] == cluster_id]
    if pts.empty:
        raise RuntimeError("Home cluster has no points, so something is off with the settings.")

    df = pts.sort_values("t").copy()
    df["is_arr"] = df["type"].eq("arrival")
    df["next_t"] = df["t"].shift(-1)
    df["next_cluster"] = df["cluster"].shift(-1)
    same_cluster = df["cluster"].eq(df["next_cluster"]) & df["is_arr"]
    dwell_s = (df["next_t"] - df["t"]).dt.total_seconds().clip(lower=0).fillna(0.0)
    w = np.where(same_cluster, dwell_s.values, 0.0) + 60.0  # add 60s so nothing gets weight 0

    lat_c, lon_c = geographic_median_weighted(df["lat"].to_numpy(), df["lon"].to_numpy(), w)

    d = haversine_m(df["lat"].to_numpy(), df["lon"].to_numpy(), lat_c, lon_c)
    radius_m = float(max(np.quantile(d, cfg.radius_quantile), cfg.min_radius_m))
    return lat_c, lon_c, radius_m, pts


# Annotation and hourly output

def annotate_tracks(tracks: List[dict], home_center: Tuple[float, float], radius_m: float) -> List[dict]:
    """Adds gate_start and gate_end to trips instead of at_home style keys."""
    lat_c, lon_c = home_center
    annotated = []
    for tr in tracks:
        c = tr.get("coords", {})
        s_lat, s_lon = c.get("start_lat"), c.get("start_lon")
        e_lat, e_lon = c.get("end_lat"), c.get("end_lon")
        gate_start = False
        gate_end = False
        if s_lat is not None and s_lon is not None:
            gate_start = float(haversine_m(s_lat, s_lon, lat_c, lon_c)) <= radius_m
        if e_lat is not None and e_lon is not None:
            gate_end = float(haversine_m(e_lat, e_lon, lat_c, lon_c)) <= radius_m
        tr_out = dict(tr)
        tr_out["gate_start"] = bool(gate_start)
        tr_out["gate_end"] = bool(gate_end)
        # deliberately not writing the old at_home keys anymore
        annotated.append(tr_out)
    return annotated


def build_hourly_home_series(df_pts: pd.DataFrame, home_center: Tuple[float, float], radius_m: float,
                             tz: str = "UTC") -> pd.DataFrame:
    """Builds an hourly time series with a gate column instead of at_home."""
    lat_c, lon_c = home_center
    df = df_pts.sort_values("t").copy()
    df["dist_home_m"] = haversine_m(df["lat"].to_numpy(), df["lon"].to_numpy(), lat_c, lon_c)

    intervals: List[Tuple[pd.Timestamp, pd.Timestamp, int]] = []
    for i in range(len(df) - 1):
        cur = df.iloc[i]
        nxt = df.iloc[i + 1]
        start = cur["t"]
        end = nxt["t"]
        if end <= start:
            continue
        if cur["type"] == "arrival":
            gate_flag = 1 if cur["dist_home_m"] <= radius_m else 0
        else:
            gate_flag = 0
        intervals.append((start, end, gate_flag))

    if not intervals:
        return pd.DataFrame({"timestamp": [], "gate": [], "distance": []})

    first = df.iloc[0]
    first_state = int(first["type"] == "arrival" and first["dist_home_m"] <= radius_m)
    intervals.insert(0, (df["t"].min() - pd.Timedelta(hours=1), df.iloc[0]["t"], first_state))
    last = df.iloc[-1]
    last_state = int(last["type"] == "arrival" and last["dist_home_m"] <= radius_m)
    intervals.append((df.iloc[-1]["t"], df["t"].max() + pd.Timedelta(hours=1), last_state))

    start_ts = pd.to_datetime(min(s for s, _, _ in intervals)).floor("H")
    end_ts = pd.to_datetime(max(e for _, e, _ in intervals)).ceil("H")
    hours = pd.date_range(start_ts, end_ts, freq="H", tz="UTC")

    def status_at(ts):
        mid = ts + pd.Timedelta(minutes=30)
        for (s, e, ah) in intervals:
            if s <= mid <= e:
                return ah
        return 0

    series = pd.DataFrame({
        "timestamp": hours,
        "gate": [status_at(ts) for ts in hours]
    })
    if tz and tz.upper() != "UTC":
        series["timestamp"] = series["timestamp"].dt.tz_convert(tz)
    return series


def compute_hourly_distance(tracks: List[dict], tz: str = "UTC") -> pd.DataFrame:
    """Aggregates length_km by start hour and returns timestamp and distance."""
    rows: List[Tuple[pd.Timestamp, float]] = []
    for tr in tracks:
        coords = tr.get("coords", {})
        st = coords.get("start_time") or tr.get("begin")
        if not st:
            continue
        t = pd.to_datetime(st, utc=True).floor("H")
        km = float(tr.get("length_km") or 0.0)
        rows.append((t, km))
    if not rows:
        return pd.DataFrame({"timestamp": [], "distance": []})
    df = pd.DataFrame(rows, columns=["timestamp", "distance"]).groupby("timestamp", as_index=False)["distance"].sum()
    if tz and tz.upper() != "UTC":
        df["timestamp"] = df["timestamp"].dt.tz_convert(tz)
    return df


# Main

def main(cfg: Config):
    with open(cfg.json_path, "r", encoding="utf-8") as f:
        tracks: List[dict] = json.load(f)
        if not isinstance(tracks, list):
            raise ValueError("JSON has to be a list of track objects.")

    if cfg.deduplicate:
        tracks = drop_duplicate_tracks(tracks)
    if cfg.filter_min_trip_m > 0:
        tracks = filter_mini_trips(tracks, cfg.filter_min_trip_m)

    df_pts_all = build_points_df(tracks)
    if df_pts_all.empty:
        raise RuntimeError("No points got built, so the input data probably needs checking.")

    arr_labels = cluster_arrivals(df_pts_all, cfg)

    arr_labels = merge_subclusters(df_pts_all, arr_labels, cfg)

    home_cid = score_and_pick_home(df_pts_all, arr_labels, cfg)

    centers: Dict[int, Tuple[float, float]] = {}
    for cid, rows in df_pts_all.loc[arr_labels.index].groupby(arr_labels):
        if cid < 0:
            continue
        centers[int(cid)] = (float(rows["lat"].mean()), float(rows["lon"].mean()))

    def nearest_label(row) -> int:
        best, best_d = -1, 1e18
        for cid, (clat, clon) in centers.items():
            d = float(haversine_m(row.lat, row.lon, clat, clon))
            if d < best_d:
                best_d = d
                best = cid
        return best if best_d <= 2000.0 else -1

    df_pts_all = df_pts_all.copy()
    df_pts_all["cluster"] = df_pts_all.apply(nearest_label, axis=1)

    lat_c, lon_c, radius_m, pts_home = build_geofence(df_pts_all, home_cid, cfg)

    print("Result:")
    print(f"  Total number of events: {len(df_pts_all)}")
    print(f"  Home cluster ID: {home_cid}")
    print(f"  Home center: lat={lat_c:.6f}, lon={lon_c:.6f}")
    print(f"  Home radius in meters: {radius_m:.1f}")

    if cfg.out_debug_csv:
        dbg = df_pts_all.copy()
        dbg["dist_home_m"] = haversine_m(dbg["lat"].to_numpy(), dbg["lon"].to_numpy(), lat_c, lon_c)
        dbg["inside"] = (dbg["dist_home_m"] <= radius_m).astype(int)
        out = dbg[["t", "type", "lat", "lon", "cluster", "dist_home_m", "inside"]].copy()
        out["t"] = out["t"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        out.to_csv(cfg.out_debug_csv, index=False)
        print(f"Debug CSV written to: {cfg.out_debug_csv}")

    if cfg.out_json:
        ann = annotate_tracks(tracks, (lat_c, lon_c), radius_m)
        with open(cfg.out_json, "w", encoding="utf-8") as f:
            json.dump(ann, f, ensure_ascii=False, indent=2)
        print(f"JSON written to: {cfg.out_json}")

    if cfg.out_hourly:
        hourly = build_hourly_home_series(df_pts_all, (lat_c, lon_c), radius_m, tz="UTC")

        dist = compute_hourly_distance(tracks, tz="UTC")
        hourly_out = hourly.merge(dist, on="timestamp", how="left").fillna({"distance": 0.0})
        hourly_out["timestamp"] = hourly_out["timestamp"].dt.strftime("%Y-%m-%dT%H:%M:%SZ")
        hourly_out.to_csv(cfg.out_hourly, index=False)
        print(f"Hourly CSV written to: {cfg.out_hourly}")


if __name__ == "__main__":
    cfg = Config()
    main(cfg)
