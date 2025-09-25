"""
Object-Oriented Monte Carlo option pricing and hedging simulation framework.
"""

import time
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Use non-interactive backend
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.stats import norm
import seaborn as sns
from typing import Union

# -----------------------------
# 1. Core Classes for Market and Options
# -----------------------------

class MarketEnvironment:
    """Encapsulates market parameters for the simulation."""
    def __init__(self, S0: float, r: float, sigma: float):
        self.S0 = S0
        self.r = r
        self.sigma = sigma

class Option:
    """Base class for financial options."""
    def __init__(self, K: float, T: float):
        self.K = K
        self.T = T

    def payoff(self, S_paths: np.ndarray) -> np.ndarray:
        """Calculates the option's payoff for a set of asset paths."""
        raise NotImplementedError("Subclasses must implement the payoff method.")

class EuropeanCallOption(Option):
    """European call option subclass."""
    def payoff(self, S_paths: np.ndarray) -> np.ndarray:
        final_prices = S_paths[-1]
        return np.maximum(final_prices - self.K, 0.0)

class AsianCallOption(Option):
    """Asian call option with a geometric average."""
    def payoff(self, S_paths: np.ndarray) -> np.ndarray:
        avg_geom = np.exp(np.mean(np.log(S_paths[1:]), axis=0))
        return np.maximum(avg_geom - self.K, 0.0)

class BarrierCallOption(Option):
    """Down-and-Out Barrier call option."""
    def __init__(self, K: float, T: float, barrier_level: float):
        super().__init__(K, T)
        self.barrier_level = barrier_level

    def payoff(self, S_paths: np.ndarray) -> np.ndarray:
        final_payoff = np.maximum(S_paths[-1] - self.K, 0.0)
        knocked_out = np.any(S_paths <= self.barrier_level, axis=0)
        final_payoff[knocked_out] = 0.0
        return final_payoff

# -----------------------------
# 2. Analytical and Pricing Engines
# -----------------------------

class AnalyticalPricer:
    """Provides analytical solutions like Black-Scholes."""
    @staticmethod
    def black_scholes_call(market_env: MarketEnvironment, option: Union[EuropeanCallOption, Option]):
        if option.T <= 0:
            return np.maximum(market_env.S0 - option.K, 0.0)
        d1 = (np.log(market_env.S0 / option.K) + (market_env.r + 0.5 * market_env.sigma ** 2) * option.T) / (market_env.sigma * np.sqrt(option.T))
        d2 = d1 - market_env.sigma * np.sqrt(option.T)
        return (market_env.S0 * norm.cdf(d1) - option.K * np.exp(-market_env.r * option.T) * norm.cdf(d2))

    @staticmethod
    def calculate_delta(S: np.ndarray, K: float, r: float, sigma: float, T: Union[float, np.ndarray]):
        if isinstance(T, (int, float)) and T <= 0:
            return np.where(S > K, 1.0, 0.0)
        d1 = (np.log(S / K) + (r + 0.5 * sigma ** 2) * T) / (sigma * np.sqrt(T))
        return norm.cdf(d1)

class MonteCarloPricer:
    """Pricing engine using Monte Carlo simulation."""
    def __init__(self, M: int, I: int, seed: int = None):
        self.M = M  # Time steps
        self.I = I  # Paths
        self.seed = seed
        if self.I % 2 != 0:
            raise ValueError("Number of paths I must be even for antithetic variates.")

    def _generate_paths(self, market_env: MarketEnvironment, T: float) -> np.ndarray:
        """Generates antithetic asset paths."""
        if self.seed is not None: np.random.seed(self.seed)
        dt = T / self.M
        eps = np.random.standard_normal((self.M, self.I // 2))

        S_pos = np.zeros((self.M + 1, self.I // 2))
        S_neg = np.zeros((self.M + 1, self.I // 2))
        S_pos[0, :], S_neg[0, :] = market_env.S0, market_env.S0

        drift = (market_env.r - 0.5 * market_env.sigma ** 2) * dt
        vol = market_env.sigma * np.sqrt(dt)

        for t in range(1, self.M + 1):
            z = eps[t - 1]
            S_pos[t] = S_pos[t - 1] * np.exp(drift + vol * z)
            S_neg[t] = S_neg[t - 1] * np.exp(drift - vol * z)
        
        return np.concatenate((S_pos, S_neg), axis=1)

    def price(self, option: Option, market_env: MarketEnvironment) -> float:
        """Prices an option using the Monte Carlo engine."""
        S_paths = self._generate_paths(market_env, option.T)
        payoffs = option.payoff(S_paths)
        return float(np.exp(-market_env.r * option.T) * np.mean(payoffs))

class DeltaHedgingSimulator:
    """Simulates the P&L distribution from a delta hedging strategy."""
    def __init__(self, M: int, I: int, seed: int = None):
        self.M = M
        self.I = I
        self.pricer = MonteCarloPricer(M, I, seed) # Uses the same pricer for path generation

    def run_simulation(self, option: EuropeanCallOption, market_env: MarketEnvironment) -> np.ndarray:
        """Runs the vectorized hedging simulation."""
        dt = option.T / self.M
        initial_premium = AnalyticalPricer.black_scholes_call(market_env, option)
        asset_paths = self.pricer._generate_paths(market_env, option.T)

        cash_account = np.full(self.I, initial_premium)
        time_remaining = option.T - np.arange(self.M) * dt
        S_current = asset_paths[:-1]

        deltas = AnalyticalPricer.calculate_delta(S_current, option.K, market_env.r, market_env.sigma, time_remaining[:, np.newaxis])
        shares_to_trade = np.diff(np.vstack([np.zeros(self.I), deltas]), axis=0)
        
        cash_account -= np.sum(shares_to_trade * S_current, axis=0)
        
        final_shares = deltas[-1]
        option_payoff = option.payoff(asset_paths)
        cash_account -= option_payoff
        cash_account += final_shares * asset_paths[-1]

        return cash_account

# -----------------------------
# 3. Visualization Functions (kept separate as they are stateless helpers)
# -----------------------------

def plot_mc_paths(S, K, S0, barrier_level, filename='gbm_with_dist_modified.png', subset_stride=50):
    # (Plotting code remains the same as before)
    fig = plt.figure(figsize=(16, 6))
    ax_paths = plt.gca()
    ax_paths.plot(S[:, ::subset_stride], linewidth=0.8)
    ax_paths.grid(True)
    ax_paths.set_xlabel('Time Steps')
    ax_paths.set_ylabel('Index Level')
    ax_paths.axhline(K, color='r', linestyle='dashed', linewidth=2, label='Strike Price')
    ax_paths.axhline(barrier_level, color='orange', linestyle=':', linewidth=2, label='Barrier Level')
    ax_paths.scatter(0, S0, c='black', marker='x', s=100, zorder=3, label='Start Price')
    ax_paths.set_title('Monte Carlo Simulation of Geometric Brownian Motion')
    ax_paths.legend()
    divider = make_axes_locatable(ax_paths)
    ax_dist = divider.append_axes("right", size="24%", pad=0.1)
    n, bins, patches = ax_dist.hist(S[-1], bins=200, orientation='horizontal', density=True, color='gray', alpha=0.6)
    for i in range(len(patches)):
        bin_center = (bins[i] + bins[i+1]) / 2
        if bin_center >= K:
            patches[i].set_facecolor('blue')
        patches[i].set_alpha(0.7)
    ax_dist.axhline(K, color='r', linestyle='dashed', linewidth=2)
    ax_dist.set_ylim(ax_paths.get_ylim())
    ax_dist.set_xlabel('Final Price Distribution')
    ax_dist.set_yticklabels([])
    ax_dist.grid(True)
    plt.tight_layout()
    plt.savefig(filename, bbox_inches='tight')
    plt.close(fig)
    print(f"Plot saved as '{filename}'")

def plot_pnl_distribution(pnl_array, initial_premium, filename='hedging_pnl_distribution.png'):
    # (Plotting code remains the same as before)
    plt.figure(figsize=(10, 6))
    sns.histplot(pnl_array, kde=True, bins=50)
    plt.axvline(initial_premium, color='r', linestyle='dashed', linewidth=2, label=f'Initial Premium ({initial_premium:.2f})')
    plt.title('Distribution of Hedging P&L')
    plt.xlabel('Final Profit & Loss (P&L)')
    plt.ylabel('Frequency')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(filename)
    plt.close()
    print(f"Hedging P&L distribution plot saved as '{filename}'")

# -----------------------------
# 4. Main Execution
# -----------------------------

def main():
    start = time.time()

    # --- Setup ---
    market = MarketEnvironment(S0=100.0, r=0.05, sigma=0.20)
    
    # Define the options to be priced
    options = {
        "European Call": EuropeanCallOption(K=105.0, T=1.0),
        "Asian Call": AsianCallOption(K=105.0, T=1.0),
        "Barrier Call": BarrierCallOption(K=105.0, T=1.0, barrier_level=90.0)
    }

    # --- Pricing Stage ---
    print("--- Running Monte Carlo Pricing ---")
    t0 = time.time()
    pricing_engine = MonteCarloPricer(M=252, I=100_000)
    prices = {name: pricing_engine.price(opt, market) for name, opt in options.items()}
    
    print("\n--- Option Pricing Results ---")
    print(f"Initial Parameters: S0={market.S0}, r={market.r}, sigma={market.sigma}")
    
    # Print MC prices and benchmark European Call
    euro_call = options["European Call"]
    bs_price = AnalyticalPricer.black_scholes_call(market, euro_call)
    print(f"European Call (MC) : {prices['European Call']:.6f}")
    print(f"European Call (BS) : {bs_price:.6f}")
    print(f"MC vs BS Difference  : {abs(prices['European Call'] - bs_price):.6f}")
    print(f"Asian Call (MC)      : {prices['Asian Call']:.6f}")
    print(f"Barrier Call (MC)    : {prices['Barrier Call']:.6f}")
    print(f"Time for pricing stage: {time.time() - t0:.2f} seconds")

    # --- Hedging Stage ---
    print('\n--- Running Delta Hedging Simulation ---')
    t1 = time.time()
    hedging_simulator = DeltaHedgingSimulator(M=252, I=10_000)
    pnl_results = hedging_simulator.run_simulation(euro_call, market)
    
    avg_pnl = np.mean(pnl_results)
    std_pnl = np.std(pnl_results)

    print('\n--- Hedging Performance Results ---')
    print(f"Initial Premium Received: {bs_price:.6f}")
    print(f"Average Final P&L       : {avg_pnl:.6f}")
    print(f"Std. Deviation of P&L   : {std_pnl:.6f}")
    print(f"Time for hedging stage: {time.time() - t1:.2f} seconds")
    
    # --- Visualization ---
    # Generate fresh paths just for plotting if needed or reuse from an engine
    plot_paths_pricer = MonteCarloPricer(M=252, I=1000)
    S_paths_for_plot = plot_paths_pricer._generate_paths(market, euro_call.T)
    plot_mc_paths(S_paths_for_plot, euro_call.K, market.S0, options["Barrier Call"].barrier_level)
    plot_pnl_distribution(pnl_results, bs_price)

    print(f"\nTotal execution time: {time.time() - start:.2f} seconds.")

if __name__ == '__main__':
    main()