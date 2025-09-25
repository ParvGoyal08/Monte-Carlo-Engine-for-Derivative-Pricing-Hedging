# engines.py

from __future__ import annotations
import numpy as np
from market_env import Market
from analytical import Analytical

def generate_paths(market: Market, term: float, steps: int, sims: int, seed: int = None) -> np.ndarray:
    """Generates antithetic Monte Carlo paths using GBM."""
    if seed is not None: np.random.seed(seed)
    if sims % 2 != 0: raise ValueError("Number of simulations must be even.")
    
    dt = term / steps
    shocks = np.random.standard_normal((steps, sims // 2))

    paths_a = np.zeros((steps + 1, sims // 2))
    paths_b = np.zeros((steps + 1, sims // 2))
    paths_a[0, :], paths_b[0, :] = market.spot_price, market.spot_price

    drift = (market.rate - 0.5 * market.volatility ** 2) * dt
    diffusion = market.volatility * np.sqrt(dt)

    for t in range(1, steps + 1):
        z = shocks[t - 1]
        paths_a[t] = paths_a[t - 1] * np.exp(drift + diffusion * z)
        paths_b[t] = paths_b[t - 1] * np.exp(drift - diffusion * z)
    
    return np.concatenate((paths_a, paths_b), axis=1)

class MonteCarloEngine:
    """Defines simulation parameters."""
    def __init__(self, steps: int, sims: int, seed: int = None):
        self.steps = steps
        self.sims = sims
        self.seed = seed

class HedgingSimulator:
    """Simulates the P&L from a delta hedging strategy."""
    def __init__(self, steps: int, sims: int, seed: int = None):
        self.steps = steps
        self.sims = sims
        self.seed = seed

    def run(self, option: 'EuropeanCall', market: Market) -> np.ndarray:
        """Runs the vectorized hedging simulation."""
        dt = option.term / self.steps
        premium = Analytical.price_call_BS(market, option)
        paths = generate_paths(market, option.term, self.steps, self.sims, self.seed)

        cash_balance = np.full(self.sims, premium)
        time_left = option.term - np.arange(self.steps) * dt
        spot_prices = paths[:-1]

        deltas = Analytical.get_delta(spot_prices, option.strike, market.rate, market.volatility, time_left[:, np.newaxis])
        trades = np.diff(np.vstack([np.zeros(self.sims), deltas]), axis=0)
        
        cash_balance -= np.sum(trades * spot_prices, axis=0)
        
        final_shares_held = deltas[-1]
        option_payout = option.get_payoff(paths)
        cash_balance -= option_payout
        cash_balance += final_shares_held * paths[-1]

        return cash_balance