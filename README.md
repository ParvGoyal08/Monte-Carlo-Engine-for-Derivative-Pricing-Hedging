# Monte Carlo Financial Engineering Toolkit

A Python-based, object-oriented toolkit for pricing financial derivatives and simulating delta hedging strategies using the Monte Carlo method.

## Key Features

* **Multi-Asset Pricing:** Prices **European**, **Asian**, and **Barrier** options.
* **Model Validation:** Benchmarks Monte Carlo results against the analytical **Black-Scholes** formula.
* **Efficiency:** Implements **Antithetic Variates** for variance reduction.
* **Risk Simulation:** Includes a vectorized **Delta Hedging Simulator** to analyze P&L distributions and hedging error.
* **Modular Design:** Clean, object-oriented structure for easy extension and maintenance.

---

## How to Run

1.  **Install prerequisites:**
    ```bash
    pip install numpy scipy seaborn matplotlib
    ```

2.  **Execute the script:**
    ```bash
    python main.py
    ```

---

## Sample Output

Running the script will produce the following output in the terminal, along with two plot images.

---

## Generated Visualizations

* **`price_paths.png`:** Shows simulated asset paths and the final price distribution.
    

* **`hedging_pnl.png`:** A histogram of the final Profit & Loss from the hedging simulation, illustrating the hedging risk.

## Model Assumptions
* Underlying follows Geometric Brownian Motion with constant drift r and volatility sigma.
* No dividends, transaction costs, or funding spreads.
* Barrier option is down-and-out with discrete monitoring at simulation time steps.
* Asian option uses geometric averaging of the path (log-based mean).
* Hedging uses Black-Scholes delta on a discrete rebalancing grid (source of hedging error).

## Tuning Parameters
Adjust in main.py:
* Increase sims (e.g. 200_000 → 400_000) to reduce Monte Carlo standard error.
* Increase steps for better path-dependent accuracy (Asian, Barrier), at cost of runtime.
* Reduce hedging steps to observe larger P&L variance from discretization.

## Interpreting Results
* European MC price should converge toward Black-Scholes price as sims grow.
* Barrier Call price should be below European Call (unless barrier rarely touched).
* Geometric Asian Call should be below or near European Call due to averaging effect.
* Hedging P&L mean should be near premium; dispersion reflects discrete hedging risk.


## Possible Extensions
Add arithmetic Asian, alternative barriers (up-and-out/in), or control variates inside MonteCarloEngine for variance reduction.