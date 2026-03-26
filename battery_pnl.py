from pathlib import Path
import pandas as pd
import numpy as np
import re

LOGS_DIR = Path("logs")
RUN_IDS  = range(1,13) #,13 RUN_IDS  = range(90, 97)50..57  (8 Ordner)
SEEDS    = [0, 1, 2]       # 3, 4 seed=0..2


def _norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.lower())

def _find_col_any(cols, wanted_norms):
    """Try multiple normalized keys; exact match first, then contains."""
    cols = list(cols)
    ncols = [_norm(c) for c in cols]

    # exact match
    for key in wanted_norms:
        for c, nc in zip(cols, ncols):
            if nc == key:
                return c

    # contains match
    for key in wanted_norms:
        for c, nc in zip(cols, ncols):
            if key in nc:
                return c

    raise KeyError(f"None of {wanted_norms} found. Available columns: {cols}")

def read_last_row(csv_path: Path) -> pd.Series:
    """Read only the last row (chunked, works for big CSVs)."""
    last_chunk = None
    for chunk in pd.read_csv(csv_path, chunksize=200_000):
        last_chunk = chunk
    if last_chunk is None or last_chunk.empty:
        raise ValueError(f"Empty CSV: {csv_path}")
    return last_chunk.tail(1).iloc[0]

def find_run_dir(run_id: int) -> Path:
    """Find the folder that ends with l{run_id} (pick newest if multiple)."""
    matches = list(LOGS_DIR.glob(f"*s{run_id}")) #{run_id}   #_bang bfa
    if not matches:
        raise FileNotFoundError(f"No folder matching '*{run_id}' in {LOGS_DIR}")
    matches.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return matches[0]

# ---- define which columns we want (robust aliases) ----
TOTAL_KEYS = ["totalrwd", "totalreward", "totalrwdsum"]  # your data uses total_rwd -> "totalrwd"
CORR_KEYS  = ["correctreward"]
DIS_KEYS   = ["dischargeenergy"]

all_rows = []

for run_id in RUN_IDS:
    try:
        run_dir = find_run_dir(run_id)
    except Exception as e:
        print(f"\n[SKIP run {run_id}] {e}")
        continue

    print(f"\n==============================")
    print(f"RUN {run_id}  |  {run_dir.name}")
    print(f"==============================")

    seed_rows = []

    for seed in SEEDS:
        csv_path = run_dir / f"seed={seed}.csv"
        if not csv_path.exists():
            print(f"[MISSING] {csv_path}")
            continue

        last = read_last_row(csv_path)

        col_total = _find_col_any(last.index, TOTAL_KEYS)  # total_rwd
        col_corr  = _find_col_any(last.index, CORR_KEYS)   # correct_reward
        col_dis   = _find_col_any(last.index, DIS_KEYS)    # discharge_energy

        total_rwd = float(last[col_total])
        correct_rwd = float(last[col_corr])
        discharge_energy = float(last[col_dis])

        ratio = np.nan
        if np.isfinite(discharge_energy) and discharge_energy != 0:
            ratio = correct_rwd / discharge_energy

        row = {
            "run_id": run_id,
            "run_dir": run_dir.name,
            "seed": seed,
            "total_reward_last": total_rwd,
            "correct_reward_last": correct_rwd,
            "discharge_energy_last": discharge_energy,
            "correct_per_discharge_last": ratio,
            "file": str(csv_path),
        }
        seed_rows.append(row)
        all_rows.append(row)

        # ---- print per seed ----
        print(
            f"seed={seed}: total={total_rwd:,.6f} | "
            f"correct={correct_rwd:,.6f} | "
            f"discharge_energy={discharge_energy:,.6f} | "
            f"correct/discharge={ratio:,.6f}"
        )

    # ---- print per-folder mean (over seeds) ----
    if seed_rows:
        tmp = pd.DataFrame(seed_rows)
        m_total = tmp["total_reward_last"].mean()
        m_corr  = tmp["correct_reward_last"].mean()
        m_ratio = tmp["correct_per_discharge_last"].mean()

        print("---- Folder mean (über Seeds) ----")
        print(f"mean total_reward_last           = {m_total:,.6f}")
        print(f"mean correct_reward_last         = {m_corr:,.6f}")
        print(f"mean correct_reward/discharge    = {m_ratio:,.6f}")
    else:
        print("[WARN] No seeds processed in this run folder.")

# ---- overall summaries ----
df = pd.DataFrame(all_rows)
if df.empty:
    raise SystemExit("No data collected. Check folder names, seeds, and file paths.")

# 1) seed-weighted overall mean (each seed-file counts equally)
overall_seed_weighted = df[[
    "total_reward_last",
    "correct_reward_last",
    "correct_per_discharge_last"
]].mean(numeric_only=True)

# 2) run-equal overall mean (each folder counts equally: mean over seeds per folder, then mean over folders)
per_run = df.groupby(["run_id", "run_dir"], as_index=False)[[
    "total_reward_last",
    "correct_reward_last",
    "correct_per_discharge_last"
]].mean()
overall_run_equal = per_run[[
    "total_reward_last",
    "correct_reward_last",
    "correct_per_discharge_last"
]].mean(numeric_only=True)

print("\n==============================")
print("OVERALL SUMMARY")
print("==============================")
print("Seed-weighted mean (alle seed-Dateien gleich gewichtet):")
print(f"mean total_reward_last           = {overall_seed_weighted['total_reward_last']:,.6f}")
print(f"mean correct_reward_last         = {overall_seed_weighted['correct_reward_last']:,.6f}")
print(f"mean correct_reward/discharge    = {overall_seed_weighted['correct_per_discharge_last']:,.6f}")

print("\nRun-equal mean (jeder Ordner gleich gewichtet):")
print(f"mean total_reward_last           = {overall_run_equal['total_reward_last']:,.6f}")
print(f"mean correct_reward_last         = {overall_run_equal['correct_reward_last']:,.6f}")
print(f"mean correct_reward/discharge    = {overall_run_equal['correct_per_discharge_last']:,.6f}")


out_detail = LOGS_DIR / "lastrow_rewards_detail_runs_50_57.csv"
out_per_run = LOGS_DIR / "lastrow_rewards_per_run_mean_runs_50_57.csv"
df.to_csv(out_detail, index=False)
per_run.to_csv(out_per_run, index=False)
print(f"\nSaved: {out_detail}")
print(f"Saved: {out_per_run}")

