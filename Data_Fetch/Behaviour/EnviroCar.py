import requests
import json
import os

BASE_URL = "https://envirocar.org/api/stable"

def get_tracks(limit=100, page=0):
    url = f"{BASE_URL}/tracks"
    r = requests.get(url, params={"limit": limit, "page": page}, timeout=30)
    r.raise_for_status()
    return r.json()

def save_json(data, filename):
    with open(filename, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

def get_tracks_for_sensor(sensor_id, outdir="sensor_tracks"):
    os.makedirs(outdir, exist_ok=True)
    page, limit, total = 0, 100, 0

    while True:
        data = get_tracks(limit=limit, page=page)
        tracks = data.get("tracks", [])
        if not tracks:
            break

        for tr in tracks:
            props = tr.get("sensor", {}).get("properties", {})
            if props.get("id") == sensor_id:
                fname = os.path.join(outdir, f"track_{tr['id']}.json")
                save_json(tr, fname)
                total += 1
        page += 1

    print(f"{total} Tracks für Sensor {sensor_id} gespeichert in {outdir}/")

if __name__ == "__main__":
    sensor_id = "5fd9d14e05fa792e88dc8b7b"  
    get_tracks_for_sensor(sensor_id)

