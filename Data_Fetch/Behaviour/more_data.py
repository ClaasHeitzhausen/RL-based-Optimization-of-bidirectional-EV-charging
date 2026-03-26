#!/usr/bin/env python3
# envirocar_track_fetch.py
import argparse, requests, json, sys, time
from datetime import datetime

BASE = "https://envirocar.org/api/stable"
PAGE = 100
SLEEP = 0.1

def get_json(url, params=None):
    r = requests.get(url, params=params, timeout=60)
    if r.status_code == 404:
        raise SystemExit(f"404: Nicht gefunden -> {r.url}")
    r.raise_for_status()
    return r.json()

def iso_dt(s):
    if not s: return None
    try:
        return datetime.fromisoformat(s.replace("Z", "+00:00"))
    except Exception:
        return None

def get_track(track_id):
    return get_json(f"{BASE}/tracks/{track_id}")

def get_measurements(track_id, limit=500):
    page, all_rows = 0, []
    while True:
        data = get_json(f"{BASE}/tracks/{track_id}/measurements",
                        params={"limit": limit, "page": page})
        rows = data.get("measurements") or []
        if not rows: break
        all_rows.extend(rows)
        page += 1
        time.sleep(SLEEP)
    return all_rows

def find_latest_track_for_sensor(sensor_id):
    """Durchsucht alle Tracks und nimmt den jüngsten für diesen Sensor."""
    newest = None
    newest_begin = None
    page = 0
    while True:
        data = get_json(f"{BASE}/tracks", params={"limit": PAGE, "page": page})
        tracks = data.get("tracks", [])
        if not tracks: break
        for tr in tracks:
            props = (tr.get("sensor") or {}).get("properties", {})
            if props.get("id") == sensor_id:
                begin = tr.get("begin") or tr.get("properties", {}).get("begin")
                t = iso_dt(begin)
                if t and (newest_begin is None or t > newest_begin):
                    newest, newest_begin = tr, t
        page += 1
        time.sleep(SLEEP)
    if newest is None:
        raise SystemExit(f"Kein Track für Sensor {sensor_id} gefunden.")
    return newest  # vollständiges Track-Objekt (inkl. id)

def summarize(track, measurements):
    begin = track.get("begin") or track.get("properties", {}).get("begin")
    end   = track.get("end")   or track.get("properties", {}).get("end")
    length_km = track.get("length") or track.get("properties", {}).get("length")
    coords = (track.get("geometry") or {}).get("coordinates")

    # Start/End aus Geometrie, sonst aus Measurements
    start_lat=start_lon=end_lat=end_lon=None
    if isinstance(coords, list) and len(coords) >= 2:
        s, e = coords[0], coords[-1]   # [lon, lat]
        start_lon, start_lat = float(s[0]), float(s[1])
        end_lon,   end_lat   = float(e[0]), float(e[1])
    elif measurements:
        def coord(m):
            if m.get("geometry") and m["geometry"].get("coordinates"):
                lon, lat = m["geometry"]["coordinates"][:2]
                return float(lat), float(lon)
            lon = m.get("longitude") or m.get("lon") or m.get("x")
            lat = m.get("latitude")  or m.get("lat") or m.get("y")
            if lon is not None and lat is not None:
                return float(lat), float(lon)
            return None
        s = coord(measurements[0]); e = coord(measurements[-1])
        if s and e:
            start_lat, start_lon = s
            end_lat,   end_lon   = e

    return {
        "track_id": track.get("id"),
        "begin": begin,
        "end": end,
        "length_km": length_km,
        "start_lat": start_lat, "start_lon": start_lon,
        "end_lat": end_lat,     "end_lon": end_lon,
        "measurements_count": len(measurements),
    }

def main():
    ap = argparse.ArgumentParser(description="Fetch enviroCar Track Info")
    ap.add_argument("--track-id", help="enviroCar Track-ID")
    ap.add_argument("--sensor-id", help="enviroCar Sensor-ID (nimmt neuesten Track dieses Sensors)")
    args = ap.parse_args()

    if not args.track_id and not args.sensor_id:
        sys.exit("Bitte --track-id ODER --sensor-id angeben.")

    try:
        if args.sensor_id and not args.track_id:
            # neuesten Track für Sensor finden
            tr = find_latest_track_for_sensor(args.sensor_id)
            track_id = tr.get("id")
            print(f"Neuesten Track für Sensor {args.sensor_id} gefunden: {track_id}")
            track = tr
        else:
            track_id = args.track_id
            track = get_track(track_id)

        measurements = get_measurements(track_id)
        with open(f"{track_id}.json", "w", encoding="utf-8") as f:
            json.dump(track, f, ensure_ascii=False, indent=2)
        with open(f"{track_id}_measurements.json", "w", encoding="utf-8") as f:
            json.dump(measurements, f, ensure_ascii=False, indent=2)

        summary = summarize(track, measurements)
        with open(f"{track_id}_summary.json", "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)

        print(json.dumps(summary, ensure_ascii=False, indent=2))

    except requests.HTTPError as e:
        if e.response is not None and e.response.status_code == 401:
            sys.exit("401 Unauthorized: Brauchst du ggf. ein Token/Anmeldung?")
        raise
    except requests.exceptions.RequestException as e:
        sys.exit(f"Netzwerkfehler: {e}")

if __name__ == "__main__":
    main()

