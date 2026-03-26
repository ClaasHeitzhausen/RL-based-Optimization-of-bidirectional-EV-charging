import io
import sys
import requests
import pandas as pd
from datetime import datetime

RECORD_ID = 4624805
MARKET_FILE = "DE.csv"
START = "2012-01-09"   # inclusive
END   = "2017-12-31"   # inclusive
OUT   = "EPEX_DE_20120109_20171231.csv"

def find_file_download_url(record_id: int, filename: str) -> str:
    """Hits the Zenodo records API and grabs the download URL for the file we want."""
    api_url = f"https://zenodo.org/api/records/{record_id}"
    r = requests.get(api_url, timeout=60)
    r.raise_for_status()
    rec = r.json()
    # files live under rec["files"]; each thing has stuff like 'key' and links like 'self' or 'download'
    for f in rec.get("files", []):
        if f.get("key") == filename:
            # 'self' is usually enough, but 'download' works too
            return f["links"].get("self") or f["links"]["download"]
    raise FileNotFoundError(f"{filename} not found in record {record_id}")

def load_csv(url: str) -> pd.DataFrame:
    """Pulls the CSV into pandas without first dumping it to disk."""
    with requests.get(url, stream=True, timeout=120) as r:
        r.raise_for_status()
        # try to keep the encoding from getting weird
        content = r.content
    # first try a normal read; if the separator is funky, fall back
    try:
        df = pd.read_csv(io.BytesIO(content))
    except Exception:
        # usually it is comma or semicolon, so just try both
        try:
            df = pd.read_csv(io.BytesIO(content), sep=";")
        except Exception:
            df = pd.read_csv(io.BytesIO(content), sep=",")
    return df

def build_datetime(df: pd.DataFrame) -> pd.Series:
    """
    Builds one clean time column called 'ts' in local CET.
    According to the docs the dataset is already in CET and DST has been cleaned up,
    so we just treat it like plain local time and do not mess with time zones.
    Tries a few common formats:
      - existing 'datetime'/'timestamp' column
      - 'date' + 'hour'
      - ENTSO-E style 'mtu' like '2012-01-09 00:00 - 01:00'
    """
    cols = {c.lower(): c for c in df.columns}
    # easiest case, there is already some datetime-ish column
    for cand in ("datetime", "timestamp", "time", "date_time"):
        if cand in cols:
            return pd.to_datetime(df[cols[cand]], errors="coerce")
    # date plus hour combo
    if "date" in cols and "hour" in cols:
        base = pd.to_datetime(df[cols["date"]], errors="coerce")
        # hour might be numeric or some string nonsense
        hrs = pd.to_numeric(df[cols["hour"]], errors="coerce").fillna(0).astype(int)
        return base + pd.to_timedelta(hrs, unit="h")
    # ENTSO-E style MTU field
    for cand in ("mtu", "timeinterval", "time_interval"):
        if cand in cols:
            # format is something like 'YYYY-MM-DD hh:mm - hh:mm', we just take the start
            s = df[cols[cand]].astype(str).str.split(" - ").str[0]
            return pd.to_datetime(s, errors="coerce")
    # if nothing else works, just take the first column and hope for the best
    first = df.columns[0]
    try:
        return pd.to_datetime(df[first], errors="coerce")
    except Exception:
        raise ValueError("Could not figure out the time column, so the column names probably need checking.")

def main():
    url = find_file_download_url(RECORD_ID, MARKET_FILE)
    print(f"Downloading {MARKET_FILE} from {url}")
    df = load_csv(url)

    # build time column
    ts = build_datetime(df)
    if ts.isna().all():
        print("Could not parse the time column. Dumping columns for debugging:")
        print(df.columns)
        sys.exit(1)

    df = df.copy()
    df["ts"] = ts

    # filter the requested time range, inclusive
    start = pd.to_datetime(START)
    end   = pd.to_datetime(END) + pd.Timedelta(hours=23, minutes=59, seconds=59)
    df = df[(df["ts"] >= start) & (df["ts"] <= end)]

    # put ts first so the file does not look cursed
    others = [c for c in df.columns if c != "ts"]
    df = df[["ts"] + others].sort_values("ts")

    # Excel friendly in German style: semicolon separator, comma decimal
    df.to_csv(OUT, index=False, sep=";", decimal=",", encoding="utf-8-sig")
    print(f"Wrote {OUT} with {len(df)} rows")

if __name__ == "__main__":
    main()