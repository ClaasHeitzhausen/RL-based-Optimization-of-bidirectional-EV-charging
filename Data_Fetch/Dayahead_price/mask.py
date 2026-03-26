# mask.py
import pandas as pd

def generate_gate_mask(
    start="2015-01-05 00:00",
    end="2025-09-22 22:00",
    filename="gate_mask.csv"
):
    """
    Makes a CSV file with these columns:
      - timestamp
      - gate (0 = work time Mon-Fri 8–17, otherwise 1)
    """
    # 1) time range thing (one row per hour)
    rng = pd.date_range(start=start, end=end, freq="h")  # 'h' instead of 'H'

    # 2) conditions and all that
    is_weekday = rng.dayofweek < 5                      # 0=Monday ... 6=Sunday
    hours = rng.hour.to_numpy()                         # numpy array so the comparison works nicely
    is_workhour = (hours >= 8) & (hours <= 16)         # work hours 8–17
    mask_zero = is_weekday & is_workhour

    # 3) 0 during work time, 1 for the rest
    values = (~mask_zero).astype(int)

    # 4) throw it into a DataFrame with a header
    df = pd.DataFrame({
        "timestamp": rng,
        "gate": values
    })

    # 5) save the thing properly
    df.to_csv(filename, index=False, date_format="%Y-%m-%d %H:%M")
    
if __name__ == "__main__":
    generate_gate_mask()


