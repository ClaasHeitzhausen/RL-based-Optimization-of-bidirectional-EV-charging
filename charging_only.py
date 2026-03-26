

import numpy as np
import numpy.linalg as la
import pandas as pd

#needs to be set
index_offset= 3496*24 #+24*(31 +30 +31+30+31+30+31+30+31+30+31) #    +30+31+30+31+30+31+30+31+30+31
max_data_steps = 365*24
gate_path = "gateb4a+distance_hourly_final.csv"
cost=0.0
battery_capacity=0.1
battery_power=0.022
efficiency=0.93
battery_storage = 0.1
mwh_per_km: float = 0.00015


charging=0.0
distance=0.0
charged=0.0
energy_consumed=0.0

def date_restriction(array):
    newarray = array[index_offset : index_offset + max_data_steps]
    return newarray
    


#price loading:
df = pd.read_csv(
                "Data_Fetch/Dayahead_price/"
                "day_ahead_DE_continuous_manuel.csv",
                sep=";",
                decimal=",",
                parse_dates=["Unnamed: 0"],)
df = (df.rename( columns={"Unnamed: 0": "timestamp","day_ahead_price_EUR_per_MWh": "da_eur_mwh", })
                .sort_values("timestamp")
                .dropna(subset=["da_eur_mwh"]))

df["timestamp"] = pd.to_datetime(df["timestamp"])
timestamps = df["timestamp"].to_numpy()

da = df["da_eur_mwh"].astype(float).to_numpy()

da = date_restriction(da)
timestamps = date_restriction(timestamps)


#load driver data:
if gate_path:
    df = pd.read_csv(gate_path)

    if "gate" in df.columns:
        gate_arr = df["gate"].to_numpy(dtype=int).squeeze()
    else:
        gate_arr = df.iloc[:, 1].to_numpy(dtype=int).squeeze()
        
    if "distance" in df.columns:
        dist_arr = df["distance"].to_numpy(dtype=float).squeeze()
    elif df.shape[1] >= 2:
        dist_arr = df.iloc[:, 2].to_numpy(dtype=float).squeeze()
    else:
        dist_arr = np.zeros_like(gate_arr, dtype=float)

    gate_arr = date_restriction(gate_arr)
    dist_arr = date_restriction(dist_arr) 

for i in range(0,max_data_steps): 
    battery_storage = max(battery_storage - mwh_per_km*dist_arr[i],0)
    energy_consumed += mwh_per_km*dist_arr[i]
    distance += dist_arr[i]
    if battery_storage <battery_capacity: 
        if gate_arr[i]==1: 
            charging = min (battery_power/efficiency,(battery_capacity-battery_storage)/efficiency)
            battery_storage += charging * efficiency
            cost+= charging * (da [i] * 1.19 + 257.0)
            charged += charging
            print(str(timestamps[i]) + " " + str(charging))

cost = cost
charged =  charged
distance = distance
energy_consumed = energy_consumed
print("Ladekosten sind: " + str(cost))
print("zurückgelegte Steecke: " + str(distance))
print("charged energy: " + str(charged))
print("energy consumed " + str(energy_consumed))



