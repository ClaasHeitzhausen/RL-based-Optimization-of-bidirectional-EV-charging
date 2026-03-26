# OBSD_api.py  (OPSD Day-Ahead 60min, DE/DE-LU)
import io, re, requests, pandas as pd

URL = "https://data.open-power-system-data.org/time_series/2020-10-06/time_series_60min_singleindex.csv"

def get_de_dayahead_60min():
    r = requests.get(URL, timeout=300)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text), low_memory=False)

    tcol = next(c for c in df.columns if "utc" in c.lower() and "time" in c.lower())
    df[tcol] = pd.to_datetime(df[tcol], utc=True, errors="coerce")


    pat = re.compile(r"(?:^|_)DE(?:-LU|_AT_LU)?_.*(day[_-]?ahead.*price|price.*day[_-]?ahead)", re.I)
    price_cols = [c for c in df.columns if pat.search(str(c))]
    if not price_cols:
        raise RuntimeError("Keine DE(-LU) Day-Ahead-Preisspalte gefunden.")
    pcol = price_cols[0]

    out = (df[[tcol, pcol]]
           .dropna()
           .rename(columns={tcol: "timestamp_utc", pcol: "day_ahead_price_EUR_per_MWh"})
           .sort_values("timestamp_utc")
           .set_index("timestamp_utc"))
    return out

if __name__ == "__main__":
    out = get_de_dayahead_60min()
    out.to_csv("opsd_DE_dayahead_60min.csv", sep=";", decimal=",")
    print("gespeichert:", "opsd_DE_dayahead_60min.csv",
          "| Zeitraum:", out.index.min(), "→", out.index.max(),
          "| Zeilen:", len(out))
