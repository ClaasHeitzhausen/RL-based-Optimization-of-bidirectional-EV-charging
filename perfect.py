import numpy as np
import gymnasium as gym
import gurobipy as gp
from gurobipy import GRB
import gym_examples  # sorgt i.d.R. dafür, dass BatteryEnv-v0 registriert ist


def perfect_foresight_driving_continuous(
    pnode_id,
    test_season,
    val_start_date,
    val_len_dates,
    gate_path,
    battery_cost=0.0,
    reserve_margin_mwh=0.0,
    distance_penalty_per_mwh=0.0,  
    mwh_per_km=0.00015,
    enum_mode="DEFAULT",
):
    """
    Perfect foresight MIQCP (Gurobi).
    """

    get_index = lambda x: int(24 * x)
    T = get_index(val_len_dates)

   
    seed = 0
    power = 0.022
    capacity = 0.1
    eta = 0.93

    env = gym.make(
        id="gym_examples/BatteryEnv-v0",
        battery_capacity=capacity,
        battery_power=power,
        pnode_id=pnode_id,
        nhistory=4,
        season=test_season,
        index_offset=get_index(val_start_date),
        max_data_steps=T,
        mode="default",
        efficiency=eta,
        daily_cost=0,
        more_data=False,
        delay_cost=False,
        solar_coloc=False,
        solar_scale=0.0,
        seed=seed,
        reset_mode="zero",
        reset_offset=0,
        gate_path=gate_path,
        apply_distance_penalty=True,
        distance_penalty_per_mwh=distance_penalty_per_mwh,
        reserve_margin_mwh=reserve_margin_mwh,
        mwh_per_km=mwh_per_km,
        apply_forecast=False,
        apply_resident=False,
        forecast_folder=None,
        resident_data=None,
        battery_cost=battery_cost,
        enum_mode=enum_mode,
        max_episode_steps=val_len_dates * 24,
    )
    env.reset()

    dt = float(getattr(env, "rt_scale", 1.0))
    rt_lmp = np.asarray(env.rt_lmp_arr, dtype=float)

    gate = np.ones(T, dtype=float)
    dist = np.zeros(T, dtype=float)
    if getattr(env, "_gate", None) is not None:
        gate = np.asarray(env._gate, dtype=float)
    if getattr(env, "_dist_km", None) is not None:
        dist = np.asarray(env._dist_km, dtype=float)

    drive_mwh = (float(mwh_per_km) * dist).astype(float)

    # -------------------------
    # GUROBI MODEL
    # -------------------------
    m = gp.Model("pf_drive_exact_simplified")
    m.Params.NonConvex = 2
    m.Params.OutputFlag = 1  

    P = power * dt               
    thr = 0.9 * capacity
    leak_rate = 0.001 / 24.0
    M_soc = capacity
    eps = 1e-9
    epsE = 1e-6

    
    e_ch  = m.addVars(T, lb=0.0, ub=P, name="e_ch")    
    e_dis = m.addVars(T, lb=0.0, ub=P, name="e_dis")   

    z_buy  = m.addVars(T, vtype=GRB.BINARY, name="z_buy")
    z_sell = m.addVars(T, vtype=GRB.BINARY, name="z_sell")

    soc = m.addVars(T + 1, lb=-GRB.INFINITY, ub=capacity, name="soc")
    soc_slack = m.addVars(T + 1, lb=0.0, name="soc_slack")

    leak = m.addVars(T, lb=0.0, name="leak")
    z_hi = m.addVars(T, vtype=GRB.BINARY, name="z_hi")


    E = m.addVars(T, lb=0.0, name="E_cum")           
    C = m.addVars(T, lb=-GRB.INFINITY, name="C_cum")  
    y = m.addVars(T, vtype=GRB.BINARY, name="has_charge")

    p_min = float(np.min(rt_lmp))
    p_max = float(np.max(rt_lmp))
    a_lb = min(p_min, 0.0)
    a_ub = max(p_max, 0.0)
    a = m.addVars(T, lb=a_lb, ub=a_ub, name="avg_lmp")


    m.addConstr(soc[0] == 0.0, name="soc_init")

    
    for t in range(T + 1):
        m.addConstr(
            soc[t] >= float(reserve_margin_mwh) - soc_slack[t],
            name=f"soc_res_{t}",
        )

    
    n_open = int(np.sum(gate >= 0.5))
    E_ub = max(epsE, n_open * P)

    for t in range(T):
        m.addConstr(z_buy[t] + z_sell[t] <= 1, name=f"no_simul_{t}")
        m.addConstr(e_ch[t]  <= P * z_buy[t],  name=f"ch_cap_{t}")
        m.addConstr(e_dis[t] <= P * z_sell[t], name=f"dis_cap_{t}")

       
        if gate[t] < 0.5:
            m.addConstr(z_buy[t] == 0,  name=f"gate_buy_{t}")
            m.addConstr(z_sell[t] == 0, name=f"gate_sell_{t}")

       
        m.addConstr(
            soc[t] - float(reserve_margin_mwh) + soc_slack[t] >= (1.0 / eta) * e_dis[t],
            name=f"dis_feas_{t}",
        )

       
        m.addConstr(soc[t] - thr <= M_soc * z_hi[t], name=f"hi1_{t}")
        m.addConstr(soc[t] - thr >= eps - M_soc * (1 - z_hi[t]), name=f"hi2_{t}")

        m.addConstr(leak[t] <= M_soc * z_hi[t], name=f"leak0_{t}")
        m.addConstr(leak[t] >= leak_rate * soc[t] - M_soc * (1 - z_hi[t]), name=f"leak1_{t}")
        m.addConstr(leak[t] <= leak_rate * soc[t] + M_soc * (1 - z_hi[t]), name=f"leak2_{t}")
        m.addConstr(
            soc[t + 1]
            == soc[t] + eta * e_ch[t] - (1.0 / eta) * e_dis[t] - float(drive_mwh[t]) - leak[t],
            name=f"soc_dyn_{t}",
        )

        # cumulative defs
        if t == 0:
            m.addConstr(E[t] == e_ch[t], name="E0")
            m.addConstr(C[t] == float(rt_lmp[t]) * e_ch[t], name="C0")
        else:
            m.addConstr(E[t] == E[t - 1] + e_ch[t], name=f"E_{t}")
            m.addConstr(C[t] == C[t - 1] + float(rt_lmp[t]) * e_ch[t], name=f"C_{t}")

        m.addConstr(E[t] <= E_ub * y[t], name=f"E_yub_{t}")
        m.addGenConstrIndicator(y[t], True, E[t] >= epsE, name=f"E_eps_{t}")
        m.addGenConstrIndicator(y[t], False, a[t] == 0.0, name=f"a0_{t}")
        m.addQConstr(C[t] == a[t] * E[t], name=f"avg_def_{t}")

       
        if t < T - 1:
            m.addConstr(y[t] <= y[t + 1], name=f"y_mon_{t}")

    # Objective
    rev = gp.quicksum(float(rt_lmp[t]) * (e_dis[t] - e_ch[t]) for t in range(T))
    throughput = gp.quicksum(eta * e_ch[t] + (1.0 / eta) * e_dis[t] for t in range(T))
    slack_pen = 1e6 * gp.quicksum(soc_slack[t] for t in range(T + 1))

    drive_delta = gp.quicksum((0.19 * a[t] + 257.0) * float(drive_mwh[t]) for t in range(T))

    m.setObjective(
        rev - (battery_cost / 2.0) * throughput - slack_pen - drive_delta,
        GRB.MAXIMIZE,
    )

    m.optimize()

    if m.Status not in (GRB.OPTIMAL, GRB.SUBOPTIMAL):
        raise RuntimeError(f"Gurobi ended with status {m.Status}")

    # Map energies to discrete actions (0=discharge, 1=idle, 2=charge)
    action_arr = np.ones(T, dtype=int)
    tol = 1e-8
    for t in range(T):
        ch = e_ch[t].X
        dis = e_dis[t].X
        if dis > tol and dis >= ch:
            action_arr[t] = 0
        elif ch > tol:
            action_arr[t] = 2
        else:
            action_arr[t] = 1

    class Agent:
        def __init__(self, acts):
            self.acts = acts
            self.ct = 0

        def act(self):
            if self.ct >= len(self.acts):
                return 1
            a_t = int(self.acts[self.ct])
            self.ct += 1
            return a_t

    agent = Agent(action_arr)
    get_action = lambda obs: agent.act()
    return env, get_action
