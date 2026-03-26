import pandas as pd
import numpy as np
from pathlib import Path


SRC = Path("/Users/claas-christophheitzhausen/Desktop/Master thesis/Code Lehrstuhl/battery-trading-master/trips_home_hourly_b4a_hdbscan_3.csv")
OUT = Path("/Users/claas-christophheitzhausen/Desktop/Master thesis/Code Lehrstuhl/battery-trading-master/gateb4a+distance_hourly_final.csv")

START = pd.Timestamp(2015, 1, 5, 0)        
END   = pd.Timestamp(2025, 9, 22, 22)       

df = pd.read_csv(SRC)

def to_num(s):
    return pd.to_numeric(
        s.astype(str).str.replace(" ", "", regex=False).str.replace(",", ".", regex=False),
        errors="coerce"
    )


cols = {c.lower(): c for c in df.columns}
gate_col = cols.get("gate") or cols.get("value")
dist_col = (
    cols.get("distance")
    or cols.get("trip_km_day")
    or cols.get("day_km")
    or cols.get("km")
)

if gate_col is None:
    num = df.select_dtypes(include=["number"])
    if dist_col in (num.columns if not num.empty else []):
        num = num.drop(columns=[dist_col], errors="ignore")
    if num.empty:
        for c in df.columns:
            if c == dist_col:
                continue
            x = to_num(df[c])
            if x.notna().any():
                gate_col = c
                break
    else:
        gate_col = num.columns[0]

if dist_col is None:
    raise ValueError("ERROR Empty")

g = df[gate_col]
d = df[dist_col]

if not np.issubdtype(g.dtype, np.number):
    g = to_num(g)
if not np.issubdtype(d.dtype, np.number):
    d = to_num(d)

g = g.dropna().to_numpy()
d = d.dropna().to_numpy()

if len(g) == 0:
    raise ValueError("ERROR Empty")
if len(d) == 0:
    raise ValueError("ERROR Empty")


L = len(g)
cut_tail = L % 24       

if cut_tail:
    g = g[:-cut_tail]
    d = d[:-cut_tail]
    print(f"Patternlänge von {L}h auf {len(g)}h gekürzt (letzte {cut_tail} Stunden verworfen).")

if len(g) == 0:
    raise ValueError("ERROR")


idx = pd.date_range(START, END, freq="h", tz="UTC") 



def repeat_to_len(arr, n, offset=0):
    arr = np.asarray(arr)
    if arr.size == 0:
        return arr
    offset = offset % arr.size
    head = arr[offset:]
    remaining = n - head.size
    if remaining <= 0:
        return head[:n]
    reps = (remaining + arr.size - 1) // arr.size
    tail = np.tile(arr, reps)[:remaining]
    return np.concatenate([head, tail])

gate_vals = repeat_to_len(g, len(idx), offset=OFFSET)
dist_vals = repeat_to_len(d, len(idx), offset=OFFSET)


res = pd.DataFrame({"gate": gate_vals, "distance": dist_vals}, index=idx)
res.to_csv(OUT, index_label="timestamp")

pattern_hours = len(g)
total_hours = len(idx)
repeats = (total_hours + pattern_hours - 1) // pattern_hours

print(
    f"OK -> {OUT}  |  rows={len(res)}  |  "
    f"range={res.index.min()} .. {res.index.max()}"
)
print(
    f"Musterlänge: {pattern_hours} h (Vielfaches von 24), "
    f"Horizont: {total_hours} h, "
    f"effektive Wiederholungen (ceil): {repeats}"
)
