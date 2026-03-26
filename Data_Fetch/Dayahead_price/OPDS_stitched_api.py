# OPDS_stitched_api.py
import io, re, requests, pandas as pd

URL_60 = "https://data.open-power-system-data.org/time_series/2020-10-06/time_series_60min_singleindex.csv"
URL_15 = "https://data.open-power-system-data.org/time_series/2020-10-06/time_series_15min_singleindex.csv"

def _load_csv(url: str) -> pd.DataFrame:
    r = requests.get(url, timeout=300)
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text), low_memory=False)
    tcol = next(c for c in df.columns if "utc" in c.lower() and "time" in c.lower())
    df[tcol] = pd.to_datetime(df[tcol], utc=True, errors="coerce")
    return df.set_index(tcol).sort_index()

def _find_price_columns(df: pd.DataFrame) -> list[str]:
    # super loose pattern, does not care whether it's 'day_ahead_price' or 'price_day_ahead'
    pat_price = re.compile(r"day[_-]?ahead.*price|price.*day[_-]?ahead", re.I)
    return [c for c in df.columns if pat_price.search(str(c))]

def _pick_zone(colnames: list[str], zone_tokens: list[str]) -> str | None:
    # match if all tokens (for example ["DE","AT","LU"]) show up in the column name
    for c in colnames:
        s = c.upper().replace("-", "_")
        if all(tok in s for tok in zone_tokens):
            return c
    return None

def _get_de_lu_60min():
    df60 = _load_csv(URL_60)
    price_cols = _find_price_columns(df60)
    cand = _pick_zone(price_cols, ["DE","LU"])
    if cand is None:  # sometimes they are just called "DE_" without LU
        cand = _pick_zone(price_cols, ["DE"])
    return df60[cand].dropna().rename("day_ahead_price_EUR_per_MWh"), df60, price_cols

def _get_de_at_lu_best_effort():
    # first try the 60 min CSV
    try:
        df60 = _load_csv(URL_60)
        price_cols = _find_price_columns(df60)
        cand = _pick_zone(price_cols, ["DE","AT","LU"])
        if cand:
            return df60[cand].dropna().rename("day_ahead_price_EUR_per_MWh"), "60min", price_cols
    except Exception:
        pass
    # if that fails, try the 15 min CSV instead
    df15 = _load_csv(URL_15)
    price_cols = _find_price_columns(df15)
    cand = _pick_zone(price_cols, ["DE","AT","LU"])
    if cand:
        # resample to 60 min so it matches the DE LU part
        s15 = df15[cand].dropna().rename("day_ahead_price_EUR_per_MWh")
        s60 = s15.resample("60min").mean()
        return s60, "15min→60min", price_cols
    return None, None, price_cols

def get_combined_dayahead():
    de_lu, df60_dbg, cols60 = _get_de_lu_60min()
    de_at_lu, source_de_at_lu, cols_de_at_lu = _get_de_at_lu_best_effort()

    cut = pd.Timestamp("2018-10-01 00:00:00", tz="UTC")

    if de_at_lu is None:
        # no DE AT LU found, so just return DE LU and tell what happened
        info = {
            "found_DE_LU": True,
            "DE_LU_start": str(de_lu.index.min()),
            "DE_LU_end": str(de_lu.index.max()),
            "found_DE_AT_LU": False,
            "hint": "This OPSD snapshot does not contain a DE-AT-LU price column, neither in 60min nor in 15min. "
                    "For data before 2018-10-01, use something like Energy-Charts (bzn=DE-AT-LU) or an older OPSD release."
        }
        return de_lu, info

    # cut and glue together
    part1 = de_at_lu.loc[:cut - pd.Timedelta(hours=1)]
    part2 = de_lu.loc[cut:]
    combined = pd.concat([part1, part2]).sort_index()

    info = {
        "found_DE_LU": True,
        "DE_LU_start": str(de_lu.index.min()),
        "DE_LU_end": str(de_lu.index.max()),
        "found_DE_AT_LU": True,
        "DE_AT_LU_source": source_de_at_lu,  # "60min" or "15min→60min"
        "DE_AT_LU_start": str(de_at_lu.index.min()),
        "DE_AT_LU_end": str(de_at_lu.index.max()),
        "cut": str(cut),
    }
    return combined.rename("day_ahead_price_EUR_per_MWh"), info

if __name__ == "__main__":
    series, meta = get_combined_dayahead()
    if meta.get("found_DE_AT_LU"):
        out = "opsd_DE_day_ahead_combined.csv"
        series.to_csv(out, sep=";", decimal=",")
        print("saved:", out)
        print("period:", series.index.min(), "→", series.index.max(), "| values:", len(series))
        print("details:", meta)
    else:
        # fallback, only DE LU exists
        out = "opsd_DE-LU_dayahead_60min.csv"
        series.to_csv(out, sep=";", decimal=",")
        print("saved (DE-LU only):", out)
        print("period:", series.index.min(), "→", series.index.max(), "| values:", len(series))
        print("details:", meta)