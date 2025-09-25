# market_env.py

from dataclasses import dataclass

@dataclass
class Market:
    """Encapsulates market parameters."""
    spot_price: float
    rate: float
    volatility: float