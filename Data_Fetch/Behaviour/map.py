
import json
import math
from pathlib import Path
from typing import List, Dict, Optional

import pandas as pd
import folium
from folium.plugins import MarkerCluster

"""
Creation of interactive map of gps data
"""

JSON_PATH = Path("/Users/claas-christophheitzhausen/Desktop/Master thesis/Code Lehrstuhl/battery-trading-master/battery-trading/sensor_574e78cbe4b09078f97bbb4a_first700_summary_2.json")
OUT_HTML  = Path("/Users/claas-christophheitzhausen/Desktop/Master thesis/Code Lehrstuhl/battery-trading-master/battery-trading/karte574e78cbe4b09078f97bbb4a.html")

HOME_LAT: Optional[float] = None   
HOME_LON: Optional[float] = None   
HOME_RADIUS_M: float = 500.0



def load_trips(json_path: Path) -> List[Dict]:
    if not json_path.exists():
        raise FileNotFoundError(f"File not found {json_path}")
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    if not isinstance(data, list):
        raise ValueError("JSON file ERROR")
    return data


def build_points_dataframe(trips: List[Dict]) -> pd.DataFrame:

    rows = []
    for tr in trips:
        c = tr.get("coords", {})
        # Start
        if c.get("start_lat") is not None and c.get("start_lon") is not None:
            rows.append({
                "track_id": tr.get("track_id"),
                "type": "start",
                "t": pd.to_datetime(c.get("start_time") or tr.get("begin"), errors="coerce", utc=True),
                "lat": float(c["start_lat"]),
                "lon": float(c["start_lon"]),
            })
        # Ende
        if c.get("end_lat") is not None and c.get("end_lon") is not None:
            rows.append({
                "track_id": tr.get("track_id"),
                "type": "end",
                "t": pd.to_datetime(c.get("end_time") or tr.get("end"), errors="coerce", utc=True),
                "lat": float(c["end_lat"]),
                "lon": float(c["end_lon"]),
            })

    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("No location found")
    return df.dropna(subset=["lat", "lon"]).reset_index(drop=True)


def compute_map_bounds(df_points: pd.DataFrame, box_km: float = 10.0):
    """
    10×10 km Bounding-Box 
    """
    lat0 = float(df_points["lat"].median())
    lon0 = float(df_points["lon"].median())
    half_km = box_km / 2.0
    dlat = half_km / 111.0
    dlon = half_km / (111.0 * math.cos(math.radians(lat0)) + 1e-12)

    south = lat0 - dlat
    north = lat0 + dlat
    west  = lon0 - dlon
    east  = lon0 + dlon
    return (south, west), (north, east), (lat0, lon0)


def make_map(df_points: pd.DataFrame, trips: List[Dict]) -> folium.Map:
    (sw_lat, sw_lon), (ne_lat, ne_lon), (lat0, lon0) = compute_map_bounds(df_points, box_km=10.0)

    m = folium.Map(location=[lat0, lon0], zoom_start=13, control_scale=True, tiles="OpenStreetMap")
    m.fit_bounds([[sw_lat, sw_lon], [ne_lat, ne_lon]])

    start_cluster = MarkerCluster(name="Starts", show=True)
    end_cluster   = MarkerCluster(name="Ends", show=True)
    m.add_child(start_cluster)
    m.add_child(end_cluster)

    #plot
    for _, row in df_points.iterrows():
        popup = folium.Popup(
            html=f"<b>{row['type'].upper()}</b><br>"
                 f"track_id: {row.get('track_id','-')}<br>"
                 f"time: {str(row.get('t'))}",
            max_width=300
        )
        if row["type"] == "start":
            folium.CircleMarker(
                location=[row["lat"], row["lon"]],
                radius=4, weight=1, color="#1f77b4", fill=True, fill_opacity=0.8,
                popup=popup, tooltip="Start"
            ).add_to(start_cluster)
        else:
            folium.CircleMarker(
                location=[row["lat"], row["lon"]],
                radius=4, weight=1, color="#d62728", fill=True, fill_opacity=0.8,
                popup=popup, tooltip="End"
            ).add_to(end_cluster)
    for tr in trips:
        c = tr.get("coords", {})
        s_lat, s_lon = c.get("start_lat"), c.get("start_lon")
        e_lat, e_lon = c.get("end_lat"), c.get("end_lon")
        if None in (s_lat, s_lon, e_lat, e_lon):
            continue
        folium.PolyLine(
            locations=[[float(s_lat), float(s_lon)], [float(e_lat), float(e_lon)]],
            color="#666666", weight=2, opacity=0.7,
            tooltip=f"track_id: {tr.get('track_id')}"
        ).add_to(m)

    if HOME_LAT is not None and HOME_LON is not None:
        folium.Circle(
            location=[HOME_LAT, HOME_LON],
            radius=HOME_RADIUS_M,
            color="#2ca02c", weight=2, fill=True, fill_opacity=0.08,
            tooltip=f"Home r={int(HOME_RADIUS_M)} m"
        ).add_to(m)
        folium.Marker(
            [HOME_LAT, HOME_LON],
            icon=folium.Icon(color="green", icon="home", prefix="fa"),
            tooltip="Home"
        ).add_to(m)

    folium.LayerControl().add_to(m)
    return m


def main():
    trips = load_trips(JSON_PATH)
    df_pts = build_points_dataframe(trips)
    m = make_map(df_pts, trips)
    m.save(str(OUT_HTML))
    print(f"MAP finished {OUT_HTML}")


if __name__ == "__main__":
    main()
