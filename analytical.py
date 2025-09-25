# analytical.py

from __future__ import annotations
import numpy as np
from scipy.stats import norm
from typing import Union
from market_env import Market

class Analytical:
    """Provides analytical solutions like Black-Scholes."""
    @staticmethod
    def price_call_BS(market: Market, option: Union['EuropeanCall', 'Option']):
        """Prices a European call using the Black-Scholes formula."""
        if option.term <= 0: return np.maximum(market.spot_price - option.strike, 0.0)
        d1 = (np.log(market.spot_price / option.strike) + (market.rate + 0.5 * market.volatility ** 2) * option.term) / (market.volatility * np.sqrt(option.term))
        d2 = d1 - market.volatility * np.sqrt(option.term)
        return (market.spot_price * norm.cdf(d1) - option.strike * np.exp(-market.rate * option.term) * norm.cdf(d2))

    @staticmethod
    def get_delta(S: np.ndarray, K: float, r: float, sigma: float, T: Union[float, np.ndarray]):
        """Calculates the delta of a European call."""
        if isinstance(T, (int, float)) and T <= 0: return np.where(S > K, 1.0, 0.0)
        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        return norm.cdf(d1)