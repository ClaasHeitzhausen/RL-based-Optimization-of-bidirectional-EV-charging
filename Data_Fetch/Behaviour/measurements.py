import requests, json, time, csv, io

BASE = "https://envirocar.org/api/stable"
HEADERS = {"Accept": "application/json"}


def get_json(url, params=None):
    r = requests.get(url, params=params, headers=HEADERS, timeout=60)
    r.raise_for_status()
    return r.json()


def get_tracks_for_sensor(sensor_id, max_tracks=700, page_size=100):
   
    page, count = 0, 0
    while count < max_tracks:
        print(f"[INFO] Loading track page {page} (page_size={page_size}) ...", flush=True)
        data = get_json(f"{BASE}/tracks", params={"limit": page_size, "page": page})
        tracks = data.get("tracks", [])
        if not tracks:
            print("[INFO] No more tracks from the server.")
            break

        for tr in tracks:
            props = (tr.get("sensor") or {}).get("properties", {})
            if props.get("id") == sensor_id:
                yield tr
                count += 1
                print(f"[INFO] -> hit #{count}: track {tr.get('id')}", flush=True)
                if count >= max_tracks:
                    print(f"[INFO] Stopping after {max_tracks} hits.")
                    return
        page += 1
        time.sleep(0.1)

# Extraction stuff
def extract_from_track_obj(track):
    
    geom = (track.get("geometry") or {}).get("coordinates")
    if isinstance(geom, list) and len(geom) >= 2:
        s, e = geom[0], geom[-1]  # [lon, lat]
        return dict(src="track.geometry",
                    start_lon=float(s[0]), start_lat=float(s[1]),
                    end_lon=float(e[0]),   end_lat=float(e[1]))

    feats = track.get("features")
    if isinstance(feats, list) and feats:
        def get_coord(feat):
            c = (feat.get("geometry") or {}).get("coordinates") or []
            return (float(c[0]), float(c[1])) if len(c) >= 2 else None  # (lon, lat)
        s, e = get_coord(feats[0]), get_coord(feats[-1])
        if s and e:
            return dict(src="track.features",
                        start_lon=s[0], start_lat=s[1],
                        end_lon=e[0],   end_lat=e[1])
    return None

def extract_from_csv(track_id):
    
    r = requests.get(f"{BASE}/tracks/{track_id}.csv",
                     headers={"Accept":"text/csv"}, timeout=60)
    if r.status_code != 200 or not r.text.strip():
        return None
    reader = csv.DictReader(io.StringIO(r.text), delimiter=';')
    rows = [{(k.strip() if isinstance(k,str) else k): (v.strip() if isinstance(v,str) else v)
             for k, v in row.items()} for row in reader]
    if not rows:
        return None
    s, e = rows[0], rows[-1]
    # standard columns are usually longitude, latitude, time
    if all(k in s for k in ("longitude","latitude")) and all(k in e for k in ("longitude","latitude")):
        return dict(src="csv",
                    start_lon=float(s["longitude"]), start_lat=float(s["latitude"]), start_time=s.get("time"),
                    end_lon=float(e["longitude"]),   end_lat=float(e["latitude"]),   end_time=e.get("time"))
    # fallback in case some export decided to use weird names
    return dict(src="csv", note="column names look different",
                columns=list(s.keys()))

def extract_from_measurements(track_id, limit=500):
   
    all_rows, page = [], 0
    while True:
        js = get_json(f"{BASE}/tracks/{track_id}/measurements",
                      params={"limit": limit, "page": page})
        rows = js.get("measurements") or js.get("features") or js.get("rows") or []
        if not rows:
            break
        all_rows.extend(rows)
        page += 1
        time.sleep(0.05)
        # for huge tracks you could bail out early here if you wanted

    if not all_rows:
        return None

    def get_coord_time(m):
        # coordinates first
        g = m.get("geometry") or m.get("location") or {}
        c = g.get("coordinates")
        if isinstance(c, list) and len(c) >= 2:
            lon, lat = float(c[0]), float(c[1])
        else:
            lon = m.get("longitude") or m.get("lon") or m.get("x") or (m.get("properties") or {}).get("longitude")
            lat = m.get("latitude")  or m.get("lat") or m.get("y") or (m.get("properties") or {}).get("latitude")
            if lon is None or lat is None:
                return None
            lon, lat = float(lon), float(lat)
        # then time
        t = m.get("time")
        if t is None:
            t = (m.get("properties") or {}).get("time")
        return (lat, lon, t)

    s = get_coord_time(all_rows[0])
    e = get_coord_time(all_rows[-1])
    if s and e:
        return dict(src="measurements",
                    start_lat=s[0], start_lon=s[1], start_time=s[2],
                    end_lat=e[0],   end_lon=e[1],   end_time=e[2],
                    count=len(all_rows))
    return None

# Summary per track
def summarize_track(track):
    tid = track.get("id")
    begin = track.get("begin") or (track.get("properties") or {}).get("begin")
    end   = track.get("end")   or (track.get("properties") or {}).get("end")
    length= track.get("length") or (track.get("properties") or {}).get("length")

    coords = (extract_from_track_obj(track)
              or extract_from_csv(tid)
              or extract_from_measurements(tid))

    summary = {
        "track_id": tid,
        "begin": begin or (coords or {}).get("start_time"),
        "end":   end   or (coords or {}).get("end_time"),
        "length_km": length,
        "coords": coords
    }
    print(f"[OK] Track {tid} done (source: {(coords or {}).get('src')})")
    return summary

# Main bit
def main(sensor_id, max_tracks=700, page_size=100, out_prefix="sensor"):
    summaries = []
    for tr in get_tracks_for_sensor(sensor_id, max_tracks=max_tracks, page_size=page_size):
        summaries.append(summarize_track(tr))

    outfn = f"{out_prefix}_{sensor_id}_first{max_tracks}_summary_2.json"
    with open(outfn, "w", encoding="utf-8") as f:
        json.dump(summaries, f, ensure_ascii=False, indent=2)
    print(f"\n[DONE] {len(summaries)} tracks done -> {outfn}")

if __name__ == "__main__":
    # put your sensor id here
    SENSOR_ID = "574e78cbe4b09078f97bbb4a"

    # doing the first 100 would be lighter, but this one runs 1700
    main(SENSOR_ID, max_tracks=1700, page_size=100)

'''
"5fd9d14e05fa792e88dc8b7b",
    "track_count": 2955    geladen
  },
  {
    "sensor_id": "574e78cbe4b09078f97bbb4a",
    "track_count": 1865    geladen
  },
  {
    "sensor_id": "6437c803ca0a730aef03b07f",
    "track_count": 827
  },
  {
    "sensor_id": "64575e89ca0a730aef2f0b30",
    "track_count": 717
  },
  {
    "sensor_id": "57509f9ae4b09078f986a130",
    "track_count": 712
  },
  {
    "sensor_id": "564b916be4b0a3a81b856f28",
    "track_count": 706
  },
  {
    "sensor_id": "637290dbad53a0015aad7a2e",
    "track_count": 602
  },
  {
    "sensor_id": "576a4d5ee4b0faffa4e04dec",
    "track_count": 576
  },
  {
    "sensor_id": "6493bb4ac7e42807e74a0a69",
    "track_count": 532
  },
  {
    "sensor_id": "575442dde4b0a691927a7a1e",
    "track_count": 428
  },
  {
    "sensor_id": "574fc99de4b09078f97d721f",
    "track_count": 411
  },
  {
    "sensor_id": "523c72d1e4b060b8865cf1d4",
    "track_count": 386

    "manufacturer": "Audi",
    "model": "Audi A4"
  },
  {
    "id": "62e1324cc90dd045ba792d17",
    "year": 2016,
    "manufacturer": "Hyundai Motor (rok)",
    "model": "Ioniq"
  },
  {
    "id": "62f9e8f4c90dd045ba9315e6",
    "year": 2010,
    "manufacturer": "Honda",
    "model": "Civic"
  },
  {
    "id": "630d18a7c90dd045baa8bbd2",
    "year": 2006,
    "manufacturer": "Skoda (cz)",
    "model": "Fabia,fabia"
  },
  {
    "id": "6311dd7fad53a0015a8433f5",
    "year": 2012,
    "manufacturer": "Daimler (d)",
    "model": "Citan"
  },
  {
    "id": "6316ef4ead53a0015a89ff9b",
    "year": 2018,
    "manufacturer": "Ford (d)",
    "model": "S-max,s-max"
  },
  {
    "id": "6369198ead53a0015aa22225",
    "year": 2018,
    "manufacturer": "BMW",
    "model": "318 D"
  },
  {
    "id": "636a63fdad53a0015aa387fc",
    "year": 2018,
    "manufacturer": "Ford (d)",
    "model": "Focus"
  },
  {
    "id": "636d00b0ad53a0015aa6bd8c",
    "year": 2018,
    "manufacturer": "Toyota Europe (b)",
    "model": "Toyota Corolla"
  },
  {
    "id": "63723f98ad53a0015aad2760",
    "year": 2012,
    "manufacturer": "Ford (d)",
    "model": "Focus"
  },
  {
    "id": "637290dbad53a0015aad7a2e",
    "year": 2018,
    "manufacturer": "BMW",
    "model": "318d"
  },
  {
    "id": "637c9845ad53a0015acf7bbd",
    "year": 2019,
    "manufacturer": "Volkswagen (VW)",
    "model": "Golf D,ld,gld"
  },
  {
    "id": "6396fc65ad53a0015a0f3307",
    "year": 2018,
    "manufacturer": "Ford (d)",
    "model": "Focus"
  },
  {
    "id": "639c78f9ad53a0015a1a127e",
    "year": 2017,
    "manufacturer": "Nissan (e)",
    "model": "Rogue"
  },
  {
    "id": "639ee832ad53a0015a1edd00",
    "year": 2019,
    "manufacturer": "Volkswagen (VW)",
    "model": "Passat Cl Variant"
  },
  {
    "id": "63a5ba73ad53a0015a521518",
    "year": 2022,
    "manufacturer": "Ford (d)",
    "model": "Focus"
  },
  {
    "id": "63bfc7acad53a0015a6a1bda",
    "year": 2016,
    "manufacturer": "BMW",
    "model": "214d Active Tourer"
  },
  {
    "id": "63bfcb38ad53a0015a6a1e83",
    "year": 2015,
    "manufacturer": "Opel",
    "model": "Astra Sports Tourer"
  },
  {
    "id": "63c0185bad53a0015a6a5004",
    "year": 2016,
    "manufacturer": "BMW",
    "model": "216d Active Tourer"
  },
  {
    "id": "63c109cfad53a0015a6a8b99",
    "year": 2018,
    "manufacturer": "Toyota Europe (b)",
    "model": "Toyota Aygo"
  },
  {
    "id": "63c11886ad53a0015a6a948f",
    "year": 2008,
    "manufacturer": "Honda (rc)",
    "model": "Jazz"
  },
  {
    "id": "63c12c6bad53a0015a6aaa0f",
    "year": 2012,
    "manufacturer": "Toyota Europe (b)",
    "model": "Toyota Auris"
  },
  {
    "id": "63c6b4eead53a0015a6cfd9d",
    "year": 2018,
    "manufacturer": "Seat (e)",
    "model": "Arona"
  },
  {
    "id": "63d23e893193452d9fad601e",
    "year": 2007,
    "manufacturer": "Daihatsu (j)",
    "model": "Cuore,charade,mira"
  },
  {
    "id": "63e2616f00fd4c73625083f5",
    "year": 2008,
    "manufacturer": "Skoda (cz)",
    "model": "Fabia Combi"
  },'''