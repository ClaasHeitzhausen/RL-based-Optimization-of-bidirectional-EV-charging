import warnings
import re
from collections import OrderedDict, deque
from enum import Enum

import numpy as np
import numpy.linalg as la
import pandas as pd

import gymnasium as gym
from gymnasium import spaces

from gym_examples.envs.parse import get_caiso_data


class Mode(Enum):
   
    DEFAULT = 0
    FINE_CONTROL = 1
    LONG_CHARGE = 2
    DIFFERENCE = 3
    SIGMOID_DIFF = 4
    PVDE=5
    PVDEONLY = 6
    REAL_DATA = 100
    PERIODIC_DATA = 101


class SimpleBatteryEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}

    def __init__(
    self,
    render_mode=None,
    pnode_id=None,
    battery_capacity=0.1,
    battery_power=0.022,
    efficiency=0.93,
    season="W23",
    mwh_per_km: float = 0.00015,
    distance_col: str | None = None,
    distance_penalty_per_mwh: float = None,
    **kwargs,
    ):
    
        """
        Constructor for simple battery env. We have three modes to describe state/action.

        Current default settings set to: Alamitos Energy Center.

        The state space is represented as

        :param pnode_id: which pnode
        :param battery_capacity: Battery capacity (MWh)
        :param battery_power: Battery power or transfer rate (MW)
        :param index_offset: starting point of data

        """

        # "state" variables
        self.rt_scale = 1  
        self.battery_power = battery_power
        self.battery_capacity = battery_capacity
        self.battery_storage = 0.0
        self.battery_home_storage = 0.0
        self.efficiency = efficiency
        self.avg_bought_lmp = 0.0  # unit: $/MWh
        self.n_charges_left = 0  # for multi-period buying
        self.num_consecutive_idle_steps = 0
        self.charge_composition = []
        self.mwh_per_km = float(mwh_per_km)
        self.distance_col = distance_col
        self._gate = None
        self.penalty=0.0
        self.correct_reward=0.0
        self.discharge_energy=0.0
        self.driving_energy=0.0
        self.direct_solar_home=0.0
        self.current_cost=0.0
        self.average_price=0.0
        self.ammount_charged=0.0
        self.reward_real=0.0
        self.reward_wo_car=0.0
        self.ammount_charged = 1e-10
        self.current_cost=  1e-10
        self.solar_count =0.0



        # below are settings for the environment
        self.more_data = bool(kwargs.get("more_data", False))
        self.solar_coloc = bool(kwargs.get("solar_coloc", False))
        self.solar_scale = kwargs.get("solar_scale", 0.0)
        self.nhistory = int(kwargs.get("nhistory", 16))
        self.nhistory_hour = max(1, int(self.nhistory))  ###/4
        self.avoid_penalty = bool(kwargs.get("avoid_penalty", False))
        self.delay_cost = bool(kwargs.get("delay_cost", False))
        self.daily_cost = float(kwargs.get("daily_cost", 0))
        self.reserve_margin_mwh = kwargs.get("reserve_margin_mwh")
        self.mode = Mode[kwargs.get("enum_mode", "DEFAULT")]

        print(self.mode)
        
        self.data = Mode.REAL_DATA
        self.pnode_id = pnode_id

        self.reset_mode = None
        self.reset_offset = 0

        self.time_features = bool(kwargs.get("time_features", False))  
        self.gate_path = kwargs.get("gate_path")  # 01-gate
        self.battery_cost = kwargs.get("battery_cost")
        self.forecast_folder = kwargs.get("forecast_folder")
        self.resident_data = kwargs.get("resident_data")

        self.distance_penalty_per_mwh = (
            float(distance_penalty_per_mwh) if distance_penalty_per_mwh is not None else None
        )

        self.apply_distance_penalty = kwargs.get("apply_distance_penalty")
        self.apply_forecast = kwargs.get("apply_forecast")
        self.apply_distance_penalty = kwargs.get("apply_distance_penalty")
        self.apply_resident = kwargs.get("apply_resident")
        self.add_past = False
        self.action = 1

        
        
        self.index_offset = int(kwargs.get("index_offset", 0))
        self.max_data_steps = int(kwargs.get("max_data_steps", 1))


       
        self.penalty_sum = 0
        
        
        
        self._load_gate()

        if not self.apply_distance_penalty:
            self.gate_path = None

        if not self.apply_forecast:
            self.forecast_folder = None

        if not self.apply_resident:
            self.resident_data = None

        

        if self.pnode_id is None:
            raise Exception("You must pass 'pnode_id' as argument into BatteryEnv")

        self.load_data(season)
        self.load_prediction()
        self.load_residential_data()

        self.index_offset = 0
        self.penalty_rate = -np.max(self.rt_lmp_arr) / 20

        self.setup_observation_space(self.index_offset)
        self.setup_action_space()

        self.window_size = 512  
        self.window = None
        self.clock = None

        assert render_mode is None or render_mode in self.metadata["render_modes"]
        self.render_mode = render_mode

        print(self.mode)
    def load_data(self, seasonyear):
        key = (seasonyear or "").strip().upper()  

        if seasonyear == "CSV_DA":
            df = pd.read_csv(
                "Data_Fetch/Dayahead_price/"
                "day_ahead_DE_continuous_manuel.csv",
                sep=";",
                decimal=",",
                parse_dates=["Unnamed: 0"],
            )

            df = (
                df.rename(
                    columns={
                        "Unnamed: 0": "timestamp",
                        "day_ahead_price_EUR_per_MWh": "da_eur_mwh",
                    }
                )
                .sort_values("timestamp")
                .dropna(subset=["da_eur_mwh"])
            )

            df["timestamp"] = pd.to_datetime(df["timestamp"])
            self.timestamps = df["timestamp"].to_numpy()

            da = df["da_eur_mwh"].astype(float).to_numpy()
            
            if self.add_past:        
                self.rt_lmp_arr_old = self.date_restriction_old(da)
                
            self.uncut_lmp_arr = da
            da = self.date_restriction(da)
            self.timestamps = self.date_restriction(self.timestamps)

            self.rt_lmp_arr = da  
            self.dam_lmp_arr = da 

            # Dummy-Arrays für Forecasts/Actuals
            zeros = np.zeros_like(da, dtype=float)
            self.demand_arr = zeros
            self.solar_arr = zeros
            self.wind_arr = zeros
            self.actual_demand_arr = zeros
            self.actual_solar_arr = zeros

            n = len(self.rt_lmp_arr)
            assert (
                n == len(self.dam_lmp_arr)
                == len(self.demand_arr)
                == len(self.solar_arr)
                == len(self.wind_arr)
                == len(self.actual_demand_arr)
                == len(self.actual_solar_arr)
            ), "Unequal lengths!"

            return

        elif self.data == Mode.REAL_DATA:
            seasonyear_split = list(filter(None, re.split(r"(\d+)", seasonyear)))
            if len(seasonyear_split) != 2:
                raise Exception(f"Given invalid season {seasonyear}, must be SeasonYear")

            season = seasonyear_split[0]
            yr = int(seasonyear_split[1])

            if season == "W":
                startdates = [
                    f"20{yr-1}1201",
                    f"20{yr-1}1231",
                    f"20{yr}0101",
                    f"20{yr}0131",
                    f"20{yr}0201",
                ]
                enddates = [
                    f"20{yr-1}1231",
                    f"20{yr}0101",
                    f"20{yr}0131",
                    f"20{yr}0201",
                    f"20{yr}0301",
                ]
            elif season == "w":
                startdates = [
                    f"20{yr}0101",
                    f"20{yr}0131",
                    f"20{yr}0201",
                    f"20{yr}0301",
                    f"20{yr}0331",
                ]
                enddates = [
                    f"20{yr}0131",
                    f"20{yr}0201",
                    f"20{yr}0301",
                    f"20{yr}0331",
                    f"20{yr}0401",
                ]
            elif season == "Sp":
                startdates = [
                    f"20{yr}0301",
                    f"20{yr}0331",
                    f"20{yr}0401",
                    f"20{yr}0501",
                    f"20{yr}0531",
                ]
                enddates = [
                    f"20{yr}0331",
                    f"20{yr}0401",
                    f"20{yr}0501",
                    f"20{yr}0531",
                    f"20{yr}0601",
                ]
            elif season == "S":
                startdates = [
                    f"20{yr}0601",
                    f"20{yr}0701",
                    f"20{yr}0731",
                    f"20{yr}0801",
                    f"20{yr}0831",
                ]
                enddates = [
                    f"20{yr}0701",
                    f"20{yr}0731",
                    f"20{yr}0801",
                    f"20{yr}0831",
                    f"20{yr}0901",
                ]
            elif season == "F":
                startdates = [f"20{yr}0901", f"20{yr}1001", f"20{yr}1031", f"20{yr}1101"]
                enddates = [f"20{yr}1001", f"20{yr}1031", f"20{yr}1101", f"20{yr}1201"]
            else:
                raise Exception("Unknown season=%s; must be 'W', 'Sp', 'S', or 'F'" % season)

            caiso_data = get_caiso_data(self.pnode_id, startdates, enddates)
            (
                rt_lmp_arr,
                dam_lmp_arr,
                demand_arr,
                solar_arr,
                wind_arr,
                actual_demand_arr,
                actual_solar_arr,
            ) = caiso_data

            self.rt_lmp_arr = rt_lmp_arr
            self.dam_lmp_arr = dam_lmp_arr
            self.demand_arr = demand_arr
            self.solar_arr = solar_arr
            self.wind_arr = wind_arr
            self.actual_demand_arr = actual_demand_arr
            self.actual_solar_arr = actual_solar_arr

            # we scale down the solar power so that it matches 10% of battery charging
            scale = self.solar_scale * min(
                1, self.battery_power / la.norm(self.actual_solar_arr, ord=np.inf)
            )
            # small values are not too small, so we zero out
            self.actual_solar_arr = scale * np.maximum(0, self.actual_solar_arr)

        elif self.data == Mode.PERIODIC_DATA:
            lo, hi = -225, 725
            ndata = 90 * 4 * 24
            self.rt_lmp_arr = (
                (hi - lo) / 2 * (np.sin(np.arange(ndata) * 2 * np.pi / (4 * 24)) + 1)
                + (hi + lo) / 2
            )

    def _load_gate(self):
        self._gate = None
        self._dist_km = None
        self._dist_uncut = None

        if not self.gate_path:
            return

        df = pd.read_csv(self.gate_path)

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
        
       
        
            
        self._dist_uncut = dist_arr

        gate_arr = self.date_restriction(gate_arr)
        dist_arr = self.date_restriction(dist_arr)
       

        self._gate = gate_arr
        self._dist_km = np.maximum(0.0, dist_arr)
        

    def load_prediction(self):
        self.prediction_array = None
        self.pred_start_times = None

        if not self.forecast_folder:
            return

        df = pd.read_csv(self.forecast_folder)
        df["forecast_start_time"] = pd.to_datetime(df["forecast_start_time"], utc=True)
        df = df.sort_values(["forecast_start_time", "forecast_hour_ahead"])

        unique_times = df["forecast_start_time"].unique()
        horizon = df["forecast_hour_ahead"].max()

        pred_mat = np.zeros((len(unique_times), horizon), dtype=np.float32)

        for i, t in enumerate(unique_times):
            g = df[df["forecast_start_time"] == t].sort_values("forecast_hour_ahead")
           
            if len(g) != horizon:
                continue
            pred_mat[i, :] = g["predicted_price_EUR_per_MWh"].to_numpy(dtype=np.float32)

        ts_env = pd.to_datetime(self.timestamps, utc=True)

       
        pred_index = {t: i for i, t in enumerate(unique_times)}

        self.pred_row_for_timestep = []
        for ts in ts_env:
            self.pred_row_for_timestep.append(pred_index.get(ts, None))

        self.prediction_array = pred_mat
        
    def load_residential_data(self):
        self.residential_pv_arr = None
        self.total_demand_wo_ev_arr = None
        self.residential_export = None

        if not self.apply_resident:
            return

        df = pd.read_csv(self.resident_data)

        df = df.sort_values("utc_timestamp").dropna(
            subset=["DE_KN_residential4_pv_diff", "total_demand_no_ev","DE_KN_residential4_grid_export"]
        )
        df["timestamp"] = pd.to_datetime(df["utc_timestamp"], utc=True)

        self.timestamps = self.date_restriction(df["timestamp"].to_numpy())

        self.residential_pv_arr = self.date_restriction(
            df["DE_KN_residential4_pv_diff"].to_numpy(dtype=float)
        )
        self.total_demand_wo_ev_arr = self.date_restriction(
            df["total_demand_no_ev"].to_numpy(dtype=float)
        )
        self.residential_export = self.date_restriction(df["DE_KN_residential4_grid_export"].to_numpy(dtype=float))
        
        n = len(self.timestamps)
        assert len(self.residential_pv_arr) == len(self.total_demand_wo_ev_arr) == n, "Unequal lengths!"


    def _hour_of_day(self, idx: int) -> int:
        if getattr(self, "timestamps", None) is not None:
            return int(pd.Timestamp(self.timestamps[int(idx)]).hour)
        return 0

    def date_restriction(self, array):
        newarray = array[self.index_offset : self.index_offset + self.max_data_steps]
        return newarray
    def date_restriction_old(self, array):
        newarray = array[self.index_offset-365*24+72: self.index_offset-365*24+72+ self.max_data_steps]
        return newarray

    def setup_observation_space(self, index_offset):
        """
        - DEFAULT: Normal on/off charging at 15 min interval
        - FINE_CONTROL: More fine-grained charging
        - LONG_CHARGE: Allowing chrage for 1-3 full days (enlarge state space to keep track of remaining charging days)

        The base state space consists of:
            1. battery state of charge (SOC) (1)
            2. current and past LMPs in chronologically decreasing order (nhistory)
        """

        dt = OrderedDict()

        self.start_index = self.index_offset
        self.time_step = self.start_index

        dt["battery_soc"] = spaces.Box(low=-0.5, high=1, shape=(1,))
        dt["lmps"] = spaces.Box(
            low =np.min(self.uncut_lmp_arr), #
            high=np.max(self.uncut_lmp_arr), #700,
            shape=(self.nhistory,))
        
        if self.add_past: 
            dt["pastlmps"] = spaces.Box(
            low=np.min(self.uncut_lmp_arr),
            high=np.max(self.uncut_lmp_arr),
            shape=(self.nhistory,),
            )

        if self.time_features:
            dt["hour_sin"] = spaces.Box(low=-1.0, high=1.0, shape=(1,))
            dt["hour_cos"] = spaces.Box(low=-1.0, high=1.0, shape=(1,))
            dt["dow_sin"] = spaces.Box(low=-1.0, high=1.0, shape=(1,))
            dt["dow_cos"] = spaces.Box(low=-1.0, high=1.0, shape=(1,))
            dt["doy_sin"] = spaces.Box(low=-1.0, high=1.0, shape=(1,))
            dt["doy_cos"] = spaces.Box(low=-1.0, high=1.0, shape=(1,))

       
        dt["gate"] = spaces.Box(low=0.0, high=1.0, shape=(self.nhistory,))
        #dt["action"] = spaces.Box(low=0.0, high=2.0, shape=(self.nhistory,))


        dt["distance_prevday_km"] = spaces.Box(low=0.0, high= np.max(self._dist_uncut), shape=(self.nhistory,)) 
    
        if self.forecast_folder is not None:
            dt["prediction"] = spaces.Box(low=-1e3, high=1e3, shape=(72,))
        
        if self.resident_data is not None:
            dt["demand"] = spaces.Box(low=-10, high=10, shape=(1,), dtype=np.float32)
            dt["pv"] = spaces.Box(low=-10, high=10, shape=(1,), dtype=np.float32)
            dt["home_price"] = spaces.Box(low=-200, high=500, shape=(1,), dtype=np.float32)

        
        if self.more_data:
            lows = np.append(
                lows,
                [np.min(self.demand_arr)] * self.nhistory_hour
                + [np.min(self.solar_arr)] * self.nhistory_hour
                + [np.min(self.wind_arr)] * self.nhistory_hour,
            )
            highs = np.append(
                highs,
                [np.max(self.demand_arr)] * self.nhistory_hour
                + [np.max(self.solar_arr)] * self.nhistory_hour
                + [np.max(self.wind_arr)] * self.nhistory_hour,
            )
            dt["demand_fcsts"] = spaces.Box(
                low=np.min(self.demand_arr),
                high=np.max(self.demand_arr),
                shape=(self.nhistory_hour,),
            )
            dt["solar_fcsts"] = spaces.Box(
                low=np.min(self.solar_arr),
                high=np.max(self.solar_arr),
                shape=(self.nhistory_hour,),
            )
            dt["wind_fcsts"] = spaces.Box(
                low=np.min(self.wind_arr),
                high=np.max(self.wind_arr),
                shape=(self.nhistory_hour,),
            )
            dt["demands"] = spaces.Box(
                low=np.min(self.actual_demand_arr),
                high=np.max(self.actual_demand_arr),
                shape=(self.nhistory_hour,),
            )

        if self.mode == Mode.LONG_CHARGE:
            lows = np.append(lows, 0)
            highs = np.append(highs, 2)
            dt["remaining_charges"] = spaces.Box(low=0, high=2, shape=())

        elif self.mode == Mode.DIFFERENCE:
            highs = np.append(0, [np.ptp(self.rt_lmp_arr)] * (self.nhistory - 1))
            lows = -highs
            highs[0] = self.battery_capacity

            
            dt = OrderedDict(
                [
                    ("battery_soc", spaces.Box(low=0, high=self.battery_capacity)),
                    (
                        "lmp_diffs",
                        spaces.Box(
                            low=-np.ptp(self.rt_lmp_arr),
                            high=np.ptp(self.rt_lmp_arr),
                            shape=(self.nhistory - 1,),
                        ),
                    ),
                ]
            )
           
            
            if self.more_data:
                highs = np.append(
                    highs,
                    [np.ptp(self.demand_arr)] * (self.nhistory_hour - 1)
                    + [np.ptp(self.solar_arr)] * (self.nhistory_hour - 1)
                    + [np.ptp(self.wind_arr)] * (self.nhistory_hour - 1),
                )
                dt["demand_fcst_diffs"] = spaces.Box(
                    low=-np.ptp(self.demand_arr),
                    high=np.ptp(self.demand_arr),
                    shape=(self.nhistory_hour - 1,),
                )
                dt["solar_fcst_diffs"] = spaces.Box(
                    low=-np.ptp(self.solar_arr),
                    high=np.ptp(self.solar_arr),
                    shape=(self.nhistory_hour - 1,),
                )
                dt["wind_fcst_diffs"] = spaces.Box(
                    low=-np.ptp(self.wind_arr),
                    high=np.ptp(self.wind_arr),
                    shape=(self.nhistory_hour - 1,),
                )
            

        elif self.mode == Mode.SIGMOID_DIFF:
            highs = np.ones(self.nhistory)
            lows = 0 * highs

            dt = OrderedDict(
                [
                    (["battery_soc"], spaces.Box(low=0.0, high=self.battery_capacity, shape=(1,))),
                    ("lmp_diff_sigmoids", spaces.Box(low=0, high=1, shape=(self.nhistory,))),
                ]
            )

            if self.more_data:
                dt["demand_fcst_diff_sigmoids"] = spaces.Box(low=0, high=1, shape=(self.nhistory_hour - 1,))
                dt["solar_fcst_diff_sigmoids"] = spaces.Box(low=0, high=1, shape=(self.nhistory_hour - 1,))
                dt["wind_fcst_diff_sigmoids"] = spaces.Box(low=0, high=1, shape=(self.nhistory_hour - 1,))

        if self.solar_coloc:
            self.actual_solar_obs_index = len(lows)
            highs = np.append(highs, [np.max(self.actual_solar_arr)] * self.nhistory_hour)
            lows = np.append(lows, [np.min(self.actual_solar_arr)] * self.nhistory_hour)
            dt["solars"] = spaces.Box(
                low=np.min(self.actual_solar_arr),
                high=np.max(self.actual_solar_arr),
                shape=(self.nhistory_hour,),
            )

        self.observation_space = spaces.Dict(dt)

    def setup_action_space(self):
        if self.mode == Mode.FINE_CONTROL:
            self.action_space = spaces.Discrete(11)
            self.action_to_direction = {
                0: -self.battery_power,
                1: -self.battery_power * 0.8,
                2: -self.battery_power * 0.6,
                3: -self.battery_power * 0.4,
                4: -self.battery_power * 0.2,
                5: 0,
                6: self.battery_power * 0.2,
                7: self.battery_power * 0.4,
                8: self.battery_power * 0.6,
                9: self.battery_power * 0.8,
                10: self.battery_power,
            }

        elif self.mode == Mode.LONG_CHARGE:
            self.action_space = spaces.Discrete(5)
            self.action_to_direction = {
                0: -self.battery_power,
                1: 0,
                2: self.battery_power,
                3: self.battery_power,  # +1 day of charging
                4: self.battery_power,  # +2 days of charging
            }
        
        elif self.mode == Mode.PVDE:
            self.action_space = spaces.Discrete(5)
            if self.apply_resident and self.mode==Mode.PVDE:
                self.action_to_direction = {
                    0: -self.battery_power,
                    1: 0,
                    2: self.battery_power,
                    3: -self.battery_power,  #discharge to home
                    4: self.battery_power,   #charge from PV
                }
            else: 
                self.action_space = spaces.Discrete(3)
                self.action_to_direction = {
                    0: -self.battery_power,
                    1: 0,
                    2: self.battery_power,}
                print("WARNING NO PV/ DEMAND")
                
        elif self.mode == Mode.PVDEONLY:
            self.action_space = spaces.Discrete(3)
            self.action_to_direction = {
                1: 0,
                3: -self.battery_power,  #discharge to home
                4: self.battery_power,   #charge from PV
            }

        else:
            self.action_space = spaces.Discrete(3)
            self.action_to_direction = {
                0: -self.battery_power,  # discharge (make money)
                1: 0,  # do nothing
                2: self.battery_power,  # charge (lose money)
            }

    def _get_obs(self):
        rt_idx = self.time_step
        da_idx = self.time_step

        # --- 1) LMP-History ---
        recent_lmps = self.rt_lmp_arr.take(
            np.arange(da_idx - self.nhistory + 1, da_idx + 1),
            mode="wrap",)[::-1]
        
        if self.add_past:       
            past_lmps = self.rt_lmp_arr_old.take(
            np.arange(da_idx - self.nhistory + 1, da_idx + 1),
            mode="wrap",)

        soc_scalar = np.array(
            [self.battery_storage / self.battery_capacity],
            dtype=np.float32, )

        obs = OrderedDict(
            [
                ("battery_soc", soc_scalar),
                ("lmps", recent_lmps.astype(np.float32)),
            ]
        )
        if self.add_past: 
            obs["pastlmps"]= past_lmps.astype(np.float32)
            
        if self.time_features and getattr(self, "timestamps", None) is not None:
            ts = pd.Timestamp(self.timestamps[self.time_step])

            hour = ts.hour
            dow = ts.dayofweek
            doy = ts.dayofyear
            days_in_year = 366 if ts.is_leap_year else 365

            hour_ang = 2 * np.pi * hour / 24.0
            dow_ang = 2 * np.pi * dow / 7.0
            doy_ang = 2 * np.pi * (doy - 1) / days_in_year

            obs["hour_sin"] = np.array([np.sin(hour_ang)], dtype=np.float32)
            obs["hour_cos"] = np.array([np.cos(hour_ang)], dtype=np.float32)
            obs["dow_sin"] = np.array([np.sin(dow_ang)], dtype=np.float32)
            obs["dow_cos"] = np.array([np.cos(dow_ang)], dtype=np.float32)
            obs["doy_sin"] = np.array([np.sin(doy_ang)], dtype=np.float32)
            obs["doy_cos"] = np.array([np.cos(doy_ang)], dtype=np.float32)

        if self._gate is not None:
            recent_gate = self._gate.take(
                np.arange(da_idx - self.nhistory + 1, da_idx + 1),
                mode="wrap",
            )[::-1]
            obs["gate"] = recent_gate.astype(np.float32)

        if self._dist_km is not None:
            recent_dist = self._dist_km.take(
                np.arange(da_idx - self.nhistory + 1, da_idx + 1),
                mode="wrap",
            )[::-1]
            obs["distance_prevday_km"] = recent_dist.astype(np.float32)

        if self.forecast_folder is not None and self.prediction_array is not None:
            row_idx = self.pred_row_for_timestep[da_idx]
            if row_idx is not None:
                obs["prediction"] = self.prediction_array[row_idx].astype(np.float32)
            else:
                obs["prediction"] = np.zeros((72,), dtype=np.float32)
            
                
        if self.resident_data is not None:
            obs["demand"] = np.array([(self.total_demand_wo_ev_arr[da_idx]/1000).astype(np.float32)], dtype=np.float32)
            obs["pv"] = np.array([(self.residential_pv_arr[da_idx]/1000).astype(np.float32)], dtype=np.float32)
            obs["home_price"] = np.array([float(self.rt_lmp_arr[da_idx] * 1.19 + 257.0)], dtype=np.float32)
            
       
        if self.more_data:
            recent_demand = self.demand_arr.take(
                np.arange(da_idx - self.nhistory_hour + 1, da_idx + 1),
                mode="wrap",
            )[::-1]
            recent_solar = self.solar_arr.take(
                np.arange(da_idx - self.nhistory_hour + 1, da_idx + 1),
                mode="wrap",
            )[::-1]
            recent_wind = self.wind_arr.take(
                np.arange(da_idx - self.nhistory_hour + 1, da_idx + 1),
                mode="wrap",
            )[::-1]
            recent_actual_demand = self.actual_demand_arr.take(
                np.arange(da_idx - self.nhistory_hour + 1, da_idx + 1),
                mode="wrap",
            )[::-1]

            obs["demand_fcsts"] = recent_demand.astype(np.float32)
            obs["solar_fcsts"] = recent_solar.astype(np.float32)
            obs["wind_fcsts"] = recent_wind.astype(np.float32)
            obs["demands"] = recent_actual_demand.astype(np.float32)


        if self.solar_coloc:
            recent_actual_solar = self.actual_solar_arr.take(
                np.arange(da_idx - self.nhistory_hour + 1, da_idx + 1),
                mode="wrap",
            )[::-1]
            obs["solars"] = recent_actual_solar.astype(np.float32)

        return obs

    def _get_info(self, solar_reward=0, grid_battery_reward=0, solar_battery_reward=0, net_load=0, correct_reward= 0, home_price=0, home_reward= 0, home_demand=0, rt_idx=0):
    
        energy_from_grid = 0.0
        energy_from_solar = 0.0

        for charge in self.charge_composition:
            if charge[0] == "grid":
                energy_from_grid += charge[1]
            elif charge[0] == "solar":
                energy_from_solar += charge[1]
            else:
                raise Exception(f"Unknown charge type: {charge[0]}")

        # Zeit-Features (nur falls vorhanden)
        time_features = {}
        if getattr(self, "timestamps", None) is not None:
            try:
                ts = self.timestamps[int(rt_idx)]
                ts = pd.Timestamp(ts)  # funktioniert für numpy.datetime64 & Timestamp
                time_features = {
                    "timestamp": ts.isoformat(),
                    "hour_of_day": int(ts.hour),
                    "day_of_week": int(ts.dayofweek),  # 0=Mo ... 6=So
                    "day_of_year": int(ts.dayofyear),
                    "month": int(ts.month),
                }
            except Exception:
                time_features = {}

        info = {
            "time_step": int(rt_idx),
            "solar_reward": float(solar_reward),
            "grid_battery_reward": float(grid_battery_reward),
            "solar_battery_reward": float(solar_battery_reward),
            "soc": float(self.battery_storage),
            "soc_grid": float(energy_from_grid),
            "soc_solar": float(energy_from_solar),
            "curr_lmp": float(self.rt_lmp_arr[rt_idx]),
            "curr_da_lmp": float(self.dam_lmp_arr[rt_idx]),
            "net_load": float(net_load),
            "correct_reward": float(correct_reward),
            "discharge_energy": float(self.discharge_energy),
            "solar_home": float(self.direct_solar_home),
            "energy_drive": float(self.driving_energy),
            "real_car_reward": float(self.reward_real),
            "reward_wo_charging": float(self.reward_wo_car),
        }
        
        if self._gate is not None:
            info["gate"] = float(self._gate[rt_idx])

        if self._dist_km is not None:
            info["distance"] = float(self._dist_km[rt_idx])
            
        if self.apply_resident: 
            info["pv"] = float(self.residential_pv_arr[rt_idx])
            info["demand"] = float(self.total_demand_wo_ev_arr[rt_idx]/1000)
            info["home_soc"] = float(self.battery_home_storage)
            info["home_price"] = float(home_price)
            info["home_reward"] = home_reward
            info["home_demand"] = home_demand

        info.update(time_features)

        return info

    def step(self, action):
        rt_idx = self.time_step
        home_reward = 0
        home_demand = 0
        energy_to_house = 0 
        energy_from_pv = 0 
        energy_from_grid = 0 
        self.penalty=0
        battery_charge =0
        self.demand=0
        self.episode_step += 1

        if self.mode == Mode.LONG_CHARGE:
            if action == 3:  # TODO: Magic number
                self.n_charges_left = 1
            elif action == 4:  # TODO: Magic number
                self.n_charges_left = 2
            else:
                self.n_charges_left = max(0, self.n_charges_left - 1)
        
        # gate translation
        if self.apply_distance_penalty:
            if float(self._gate[self.time_step]) == 0:
                action = 1
                
        if self.mode == Mode.PVDEONLY:
            if action ==0: 
                action = 3
            if action ==2: 
                action = 4
        
        charge_power = self.action_to_direction[action] 
                
        # apply battery degradation
        if self.battery_storage >= 0.9 * self.battery_capacity:
            battery_leak_amt = 0.001 / (24) * self.battery_storage  ###4*24
            self.battery_storage -= battery_leak_amt

            last_charge = None
            while battery_leak_amt > 1e-10 and len(self.charge_composition) > 0:
                last_charge = self.charge_composition.pop()
                battery_leak_cvg = min(battery_leak_amt, last_charge[1])
                battery_leak_amt -= battery_leak_cvg

            if last_charge is not None and (last_charge[1] > battery_leak_cvg):
                self.charge_composition.append((last_charge[0], last_charge[1] - battery_leak_cvg))

        # charge
        if charge_power > 0 and action ==2:
            max_charge = min(
                (self.battery_capacity - self.battery_storage)/self.efficiency,
                self.battery_power * self.rt_scale)
              
            energy_from_grid = max_charge #- solar_energy)
            battery_charge = self.efficiency * energy_from_grid #+ solar_energy

            self.battery_storage += battery_charge
            
        if charge_power > 0 and action ==4:
            max_charge = min(
                (self.battery_capacity - self.battery_storage)/self.efficiency,
                self.residential_pv_arr[rt_idx]/1000,self.battery_power * self.rt_scale)  # unit: MWh

            energy_from_pv = max_charge #- solar_energy)
            battery_charge = energy_from_pv * self.efficiency #+ solar_energy
        
            self.battery_storage += battery_charge
            self.battery_home_storage += battery_charge
            
            self.solar_count +=battery_charge
            
            self.ammount_charged += battery_charge
            self.current_cost += battery_charge * 75
            self.avg_bought_lmp = self.current_cost/ self.ammount_charged
            
        if charge_power <= 0 and action == 0:
            if self.battery_storage > self.reserve_margin_mwh:
                battery_charge = max(
                    -self.battery_storage + self.reserve_margin_mwh,
                    charge_power * self.rt_scale/self.efficiency,-self.battery_storage + self.battery_home_storage)  # unit: MWh
                energy_from_grid = battery_charge * self.efficiency
                
                self.battery_storage += battery_charge

            else:
                energy_from_grid = 0
                
        
        if charge_power <= 0 and action == 3:
            if self.battery_storage > self.reserve_margin_mwh:

                battery_charge = max(
                    -self.battery_storage + self.reserve_margin_mwh,
                    -self.total_demand_wo_ev_arr[rt_idx]/1000 * self.rt_scale/self.efficiency,
                    charge_power * self.rt_scale, -self.battery_home_storage)  # unit: MWh
                self.battery_storage += battery_charge
                self.battery_home_storage += battery_charge
                energy_to_house = battery_charge * self.efficiency
                self.demand+= battery_charge
               
                
                
            else:
                energy_from_grid = 0
    
        net_load = -energy_from_grid 
        
        if self.time_step < len(self.rt_lmp_arr) - 1:
            self.time_step += 1
        else:
            self.time_step = self.start_index
        
        curr_lmp = self.rt_lmp_arr[rt_idx] 
        home_price = float((self.rt_lmp_arr[rt_idx]) * 1.19 + 257.0)# unit: $/MWh
        solar_battery_reward = 0
        grid_battery_reward = 0
        real_reward=0
        
        if charge_power > 0:
                grid_battery_reward = (-energy_from_grid) * curr_lmp -(battery_charge * self.battery_cost / 2)
                solar_battery_reward = (-energy_from_pv) * 75 
                self.penalty = (battery_charge) * self.battery_cost / 2
                self.penalty_sum += (battery_charge) * self.battery_cost / 2
                self.ammount_charged += energy_from_grid
                self.current_cost += energy_from_grid * curr_lmp
                self.avg_bought_lmp = self.current_cost/ self.ammount_charged
        else:
                grid_battery_reward = (-energy_from_grid) * curr_lmp + (battery_charge * self.battery_cost / 2)
                solar_battery_reward = (-energy_to_house) * home_price #- self.battery_cost / 2)
                self.penalty = -(battery_charge) * self.battery_cost / 2
                self.penalty_sum += (-battery_charge) * self.battery_cost / 2
                self.discharge_energy += -battery_charge
                
        grid_reward = grid_battery_reward 
        


        reward = grid_reward + solar_battery_reward # + solar_reward
        self.correct_reward += reward + self.penalty
        
        if self.apply_resident: 
            if self.residential_pv_arr[rt_idx] - self.residential_export[rt_idx] >0 and self.residential_pv_arr[rt_idx] - self.residential_export[rt_idx] < 15:
                self.direct_solar_home += self.residential_pv_arr[rt_idx] - self.residential_export[rt_idx]

        if self.gate_path is not None:
            self.battery_storage = self.battery_storage - self.mwh_per_km * self._dist_km[rt_idx] #/2
            self.driving_energy += self.mwh_per_km * self._dist_km[rt_idx]#/2
            if self.battery_storage - self.mwh_per_km * self._dist_km[rt_idx] - self.battery_home_storage <0: 
                self.battery_home_storage += self.battery_storage - self.mwh_per_km * self._dist_km[rt_idx] - self.battery_home_storage
        
        if self.gate_path is not None:
            real_reward = reward - (1-self.solar_count/self.ammount_charged)*(self.avg_bought_lmp * 1.19 + 257.0 - self.avg_bought_lmp) * self._dist_km[rt_idx]* self.mwh_per_km #/2
            self.reward_real = self.correct_reward - (1-self.solar_count/self.ammount_charged)*(self.avg_bought_lmp * 1.19 + 257.0 - self.avg_bought_lmp) * self.driving_energy
            self.reward_wo_car = self.correct_reward + self.avg_bought_lmp * self.driving_energy
          
        if  self.gate_path is not None:
        
            reward = real_reward
        
        ex_post_penalty = 0.0
                
        if self.gate_path is not None:
                if self.battery_storage < 0:
                    ex_post_penalty = (
                        (self.battery_storage - self.reserve_margin_mwh) ** 2
                        * -self.distance_penalty_per_mwh
                        - 10 * self.distance_penalty_per_mwh * self.battery_storage**2
                    )
                elif (self.battery_storage - self.reserve_margin_mwh) < 0:
                    ex_post_penalty = (
                        (self.battery_storage - self.reserve_margin_mwh) ** 2
                        * -self.distance_penalty_per_mwh
                    )
                    
        observation = self._get_obs()
        info = self._get_info(
            solar_reward=0.0,
            grid_battery_reward=grid_battery_reward,
            solar_battery_reward=solar_battery_reward,
            net_load=net_load,
            correct_reward=self.correct_reward,
            home_price=home_price,
            home_reward = self.battery_home_storage,
            home_demand= home_demand,
            rt_idx=rt_idx, 
        )

        if self.render_mode == "human":
            self.render_frame()

        terminated = False
        truncated = False
        

        return observation, reward, terminated, truncated, info

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)

        self._min_soc_today = self.battery_storage
        self.battery_storage = 0.0
        self.avg_bought_lmp = 0
        self.charge_composition = []
        self.episode_step = 0
        self.correct_reward =0
        self.discharge_energy = 0
        self.driving_energy=0
        self.current_cost=0.0
        self.average_price=0.0
        self.ammount_charged=0.0
        self.reward_real=0.0
        self.ammount_charged = 1e-10
        self.current_cost=1e-10
        self.solar_count =0.0

        if options is not None and options.get("rand_start", False):
            self.time_step = self.np_random.integers(self.start_index, len(self.rt_lmp_arr), dtype=int)

        if self.reset_mode == "rand":
            self.time_step = self.np_random.integers(self.start_index, len(self.rt_lmp_arr), dtype=int)
        elif options is not None:
            self.time_step = options.get("start", 0) % (len(self.rt_lmp_arr) - self.start_index) + self.start_index
        else:
            self.time_step = self.start_index

        observation = self._get_obs()
        info = self._get_info()

        if self.render_mode == "human":
            self.render_frame()

        return observation, info

    def close(self):
        if self.window is not None:
            pass
            
