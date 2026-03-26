
import numpy as np

import genetic
import gymnasium as gym
import gym_examples

def bang_bang_offline_training(env: gym.Env, max_iter, seed): 
    env.reset()
    def objective(bounds):
        """ Evaluate profit with our strategy
        :param x: lower and upper bound for buy and sell price, respetictively
        """
        buy_price, sell_price = bounds
        if buy_price > sell_price:
            return 1e9

        sell, null, buy = 0, 1, 2
        obs, _ = env.reset()
        last_lmp = obs["lmps"][0]
        total_rwd = 0.0
        while 1:
            if last_lmp >= sell_price:
                a = sell
            elif last_lmp <= buy_price:
                a = buy
            else:
                a = null
            obs, r, term, trunc, _ = env.step(a)
            last_lmp = obs["lmps"][0]
            total_rwd += r
            if term or trunc:
                break
        return -total_rwd

    min_lmp = np.min(env.observation_space['lmps'].low)
    max_lmp = np.max(env.observation_space['lmps'].high)
    lbs, ubs = [min_lmp,]*2, [max_lmp,]*2
    bounds = genetic.optimize(
        objective, 
        lbs, 
        ubs, 
        n_iter=max_iter, 
        n_pop=100, 
        seed=seed, 
        #mutation_rate =3
        
    )
    return bounds