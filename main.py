# main.py

import time
import numpy as np
from market_env import Market
from options import EuropeanCall, AsianCall, BarrierCall
from engines import MonteCarloEngine, HedgingSimulator, generate_paths
from analytical import Analytical
from visualization import plot_paths, plot_pnl

def main():
    """Main execution block to run simulations and print results."""
    start_time = time.time()

    # --- Setup Market and Options ---
    market_params = Market(spot_price=150.0, rate=0.04, volatility=0.25)
    
    option_defs = {
        "European Call": EuropeanCall(strike=155.0, term=0.5),
        "Asian Call": AsianCall(strike=155.0, term=0.5),
        "Barrier Call": BarrierCall(strike=155.0, term=0.5, barrier=135.0)
    }

    # --- Pricing Stage ---
    print("--- Running Monte Carlo Pricing ---")
    pricing_engine = MonteCarloEngine(steps=252, sims=200_000)
    
    print("\n--- Option Pricing Results ---")
    print(f"Market Parameters: S0={market_params.spot_price}, r={market_params.rate}, sigma={market_params.volatility}\n")
    
    for name, opt in option_defs.items():
        price = opt.get_price(pricing_engine, market_params)
        print(f"{name:<15}: {price:.4f}")
        if name == "European Call":
            bs_price = Analytical.price_call_BS(market_params, opt)
            print(f"{'Black-Scholes':<15}: {bs_price:.4f}")
            print(f"{'MC vs BS Diff':<15}: {abs(price - bs_price):.4f}\n")

    # --- Hedging Stage ---
    print('--- Running Delta Hedging Simulation ---')
    hedging_engine = HedgingSimulator(steps=126, sims=20_000)
    pnl_results = hedging_engine.run(option_defs["European Call"], market_params)
    
    premium_received = Analytical.price_call_BS(market_params, option_defs["European Call"])
    avg_pnl = np.mean(pnl_results)
    std_pnl = np.std(pnl_results)

    print('\n--- Hedging Performance Results ---')
    print(f"Initial Premium Received: {premium_received:.4f}")
    print(f"Average Final P&L       : {avg_pnl:.4f}")
    print(f"Std. Deviation of P&L   : {std_pnl:.4f}\n")
    
    # --- Visualization ---
    paths_for_plot = generate_paths(market_params, option_defs["European Call"].term, 252, 1000)
    plot_paths(paths_for_plot, option_defs["European Call"].strike, market_params.spot_price, option_defs["Barrier Call"].barrier)
    plot_pnl(pnl_results, premium_received)

    print(f"Total execution time: {time.time() - start_time:.2f} seconds.")

if __name__ == '__main__':
    main()