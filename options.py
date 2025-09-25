# options.py

from __future__ import annotations
import numpy as np
from market_env import Market
from engines import generate_paths

class Option:
    """Base class for options."""
    def __init__(self, strike: float, term: float):
        self.strike = strike
        self.term = term

    def get_payoff(self, asset_paths: np.ndarray) -> np.ndarray:
        raise NotImplementedError("Subclasses must implement the payoff method.")

    def get_price(self, engine: 'MonteCarloEngine', market: Market) -> float:
        """Prices the option using a given pricer to generate paths."""
        paths = generate_paths(market, self.term, engine.steps, engine.sims, engine.seed)
        payoffs = self.get_payoff(paths)
        return float(np.exp(-market.rate * self.term) * np.mean(payoffs))

class EuropeanCall(Option):
    """A standard European call option."""
    def get_payoff(self, asset_paths: np.ndarray) -> np.ndarray:
        return np.maximum(asset_paths[-1] - self.strike, 0.0)

class AsianCall(Option):
    """An Asian call option with a geometric average strike."""
    def get_payoff(self, asset_paths: np.ndarray) -> np.ndarray:
        avg_price = np.exp(np.mean(np.log(asset_paths[1:]), axis=0))
        return np.maximum(avg_price - self.strike, 0.0)

class BarrierCall(Option):
    """A down-and-out barrier call option."""
    def __init__(self, strike: float, term: float, barrier: float):
        super().__init__(strike, term)
        self.barrier = barrier

    def get_payoff(self, asset_paths: np.ndarray) -> np.ndarray:
        payoff = np.maximum(asset_paths[-1] - self.strike, 0.0)
        knock_out = np.any(asset_paths <= self.barrier, axis=0)
        payoff[knock_out] = 0.0
        return payoff