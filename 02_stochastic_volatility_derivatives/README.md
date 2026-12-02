# Stochastic Volatility Modeling & Numerical Derivative Pricing

> **Program:** MSc in Financial Engineering (WorldQuant University) — MScFE 620 Derivative Pricing  
> **Student / Modeler:** Hitesh Nanwani  
> **Key Domains:** Stochastic Calculus • Heston (1993) Model • Numerical Greeks • Dynamic Delta Hedging

---

## Executive Summary

This project implements advanced continuous-time and discrete-time derivative pricing engines. It explores the transition from constant-volatility Black-Scholes frameworks to **stochastic volatility dynamics** (Heston Model) and numerical lattice methods (Binomial & Trinomial trees) for European and American contingent claims.

Special focus is placed on **calibrating the volatility smile/surface**, measuring **numerical Greek sensitivities ($\Delta$, $\Gamma$, Vega)**, and testing **dynamic delta hedging performance** under transaction costs and discrete rebalancing intervals.

---

## Methodological Framework

### 1. Heston (1993) Stochastic Volatility Model
The asset price $S(t)$ and variance $\nu(t)$ satisfy the coupled system of Stochastic Differential Equations (SDEs):

$$dS(t) = r S(t) dt + \sqrt{\nu(t)} S(t) dW_1(t)$$

$$d\nu(t) = \kappa (\theta - \nu(t)) dt + \sigma_\nu \sqrt{\nu(t)} dW_2(t)$$

with correlated Brownian motions:
$$\mathbb{E}[dW_1(t) dW_2(t)] = \rho dt$$

- **Mean Reversion Rate ($\kappa$):** Speed at which variance reverts to its long-term mean $\theta$.
- **Vol-of-Vol ($\sigma_\nu$):** Controls the kurtosis (fat tails) of the asset return distribution.
- **Correlation ($\rho$):** Controls the skewness of the implied volatility surface (the leverage effect, typically negative for equities $\rho < 0$).
- **Feller Condition:** Verified to guarantee that variance stays strictly positive:
  $$2\kappa\theta > \sigma_\nu^2$$

### 2. Numerical Greeks via Central Finite Differences
Greeks are evaluated numerically across varying correlation regimes ($\rho = -0.30$ vs. $\rho = -0.70$):

$$\Delta = \frac{\partial V}{\partial S} \approx \frac{V(S + \Delta S) - V(S - \Delta S)}{2\Delta S}$$

$$\Gamma = \frac{\partial^2 V}{\partial S^2} \approx \frac{V(S + \Delta S) - 2V(S) + V(S - \Delta S)}{(\Delta S)^2}$$

### 3. Numerical Trees, Volatility Arbitrage (`DH`) & Optimal Delta Hedging
- **Binomial & Trinomial Lattices:** Backward induction pricing of American options with early exercise premiums.
- **Realized ($V_a$) vs. Implied ($V_i$) Vol-Arb Hedging (`optimal_delta_hedging_engine.py`):** 128-dim Gray-code Sobol QMC + dyadic Brownian Bridge with Euler, Milstein, and Merton Jump-Diffusion discretizations verifying time-0 discounted PV edge convergence to $C_{\text{BS}}(V_a) - C_{\text{BS}}(V_i)$ under $\Delta(V_a)$ hedging and discrete Gamma PnL variance under $\Delta(V_i)$ hedging.
- **Hull–White (2017) Minimum Variance Delta (`MVD`):** Multi-strike, multi-expiry quadratic regression over correlated Heston dynamics ($\rho = -0.65$) delivering `9.5%`–`10.0%` out-of-sample hedging variance reduction vs. Black–Scholes delta (`14.1%`–`15.3%` in lower/ATM delta buckets).

---

## Structure & Artifacts

```text
02_stochastic_volatility_derivatives/
├── README.md                              # Mathematical background & implementation notes
├── heston_pricing_engine.py               # Standalone Heston SDE, Fourier pricer & hedging CLI engine
├── optimal_delta_hedging_engine.py        # CQF DH: Sobol QMC + Brownian Bridge Vol-Arb & Hull-White MVD CLI
├── heston_stochastic_volatility.ipynb     # Heston SDE simulation, smile calibration & Greeks
└── derivative_pricing_trees_hedging.ipynb # Binomial/Trinomial trees & dynamic hedging engine
```

---

## Verification & Execution

To run the Heston stochastic volatility and CQF `DH` optimal delta hedging engines from the terminal:

```bash
uv run python 02_stochastic_volatility_derivatives/heston_pricing_engine.py
uv run python 02_stochastic_volatility_derivatives/optimal_delta_hedging_engine.py
```

When [`quant_cpp`](../11_cpp_quant_engine) is built and installed, both `HestonPricer` and `OptimalDeltaHedgingEngine` automatically route Monte Carlo paths, Sobol+Brownian Bridge sequences, Vol-Arb replications (`6.6x` vs Python), and Hull–White MVD calibration (`39.5x` vs Python) to the compiled C++20 + `nanobind` backend (`backend="auto"`), with clean fallback to the pure NumPy/SciPy reference implementation (`backend="python"`).

---

## Technologies Used

- **Language:** Python 3.12+ / Jupyter Notebook + optional Modern C++20 via [`quant_cpp`](../11_cpp_quant_engine)
- **Scientific Computing:** `numpy`, `scipy` (numerical integration, optimization), `pandas`
- **Visualization:** `matplotlib`, `seaborn`
