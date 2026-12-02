# Hitesh Nanwani | Quantitative Finance & Financial Engineering Portfolio

[![Python](https://img.shields.io/badge/Python-3.11%20%7C%203.12-blue?logo=python&logoColor=white)](https://www.python.org/)
[![C++20](https://img.shields.io/badge/C%2B%2B-20%20%2B%20nanobind-00599C?logo=cplusplus&logoColor=white)](./11_cpp_quant_engine)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-orange?logo=jupyter&logoColor=white)](https://jupyter.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![CQF](https://img.shields.io/badge/Certificate-CQF%20(Fitch%20Learning)-darkblue)](https://www.cqf.com/)
[![WQU MScFE](https://img.shields.io/badge/MSc-Financial%20Engineering%20(WQU)-green)](https://www.wqu.edu/)
[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-0A66C2?logo=linkedin&logoColor=white)](https://www.linkedin.com/in/hitesh-nanwani)

Quantitative finance, derivatives pricing, structured credit, and low-latency execution engineering portfolio developed alongside my **MSc in Financial Engineering (WorldQuant University)**, **Certificate in Quantitative Finance (CQF, Fitch Learning)**, and systematic alpha research as a **Quantitative Research Consultant at WorldQuant Brain** (400+ simulated statistical arbitrage alphas).

The repository spans **11 modular quantitative projects** organized into two architectural tiers:
1. **3 C++20-Accelerated Systems:** **Execution & Market Microstructure** (`11_cpp_quant_engine` `lob_risk` + `mc_pricer`), **Derivatives, Volatility Arbitrage & Optimal Delta Hedging** (`02_stochastic_volatility_derivatives` + C++20 `DH`), and **Structured Credit & Basket CDS Copulas** (`08_credit_risk_cds_bootstrapping` + C++20 `CR`)—powered by a zero-Python-dependency C++20 library (`quant_cpp_core`) and thin zero-copy `nanobind` NumPy bindings with clean Python fallback.
2. **8 Pure-Python Research & ML Modules:** Standalone CLI engines (`.py`) and interactive derivation notebooks (`.ipynb`) across statistical arbitrage, deep learning/PDE solvers, factor modeling, covariance denoising, regime risk, and Bayesian allocation (`01`, `03`–`07`, `09`–`10`).

---

## Architecture & Systems Map

```mermaid
flowchart TD
    subgraph Core["Tier 1 — 3 C++20 + nanobind Accelerated Systems"]
        EXEC["11_cpp_quant_engine (lob_risk + mc_pricer): Zero-Alloc LOB, RiskGate, AVX2 BSM & Heston MC"]
        DH["02_stochastic_volatility_derivatives + DH: Heston Fourier, 128-dim Sobol/Bridge Vol-Arb & Hull-White MVD"]
        CR["08_credit_risk_cds_bootstrapping + CR: ISDA Hazard Curve, Gaussian/Student-t Basket CDS & CRN CS01"]
    end

    subgraph Alpha["Statistical Arbitrage & Econometrics (Python)"]
        M01["01: Cointegration Pairs & Genetic Algorithms (DEAP)"]
        M09["09: Multivariate VECM & Johansen ML Cointegration"]
    end

    subgraph QuantML["Deep PDEs, ML & Factor Modeling (PyTorch / scikit-learn)"]
        M03["03: Multi-Asset LSTM Sequence Allocation"]
        M04["04: LASSO Sparse Factors, PCA & k-Means"]
        M07["07: High-Dimensional Deep FBSDE PDE Solver"]
    end

    subgraph RiskAlloc["Risk & Portfolio Construction (SciPy / RMT)"]
        M05["05: Kelly Criterion, Marchenko-Pastur RMT & HRP"]
        M06["06: DCC-GARCH, Bayesian DAGs & Markov Regimes"]
        M10["10: Black-Litterman & Idzorek Confidence Tilts"]
    end

    EXEC -. "nanobind zero-copy ndarray + GIL release" .-> DH
    EXEC -. "nanobind zero-copy ndarray + GIL release" .-> CR
    Alpha --> RiskAlloc
    QuantML --> RiskAlloc
    DH --> RiskAlloc
    CR --> RiskAlloc
    RiskAlloc --> EXEC
```

---

## Tier 1 — 3 C++20-Accelerated Quantitative Systems

| System | Module Path | Quantitative Scope & C++20 Engineering | Verified Local Performance (`clang++ 22.1.8 -O3 -mavx2 -mfma`) |
| :--- | :--- | :--- | :--- |
| **Equities Execution, Risk Gate & Parallel MC** | [`11_cpp_quant_engine`](./11_cpp_quant_engine) (`lob_risk`, `mc_pricer`) | Pre-allocated contiguous LOB (`<bit>` BBO scan, GTC/IOC/FOK, queue-priority `modify`, L2 snapshots, 0 hot-path allocs), side-effect-free `PreTradeRiskGate`, `<immintrin.h>` `__m256d` AVX2/FMA BSM + Newton-Brent IV, L1 SoA `std::jthread` Heston MC | `3.7 M/s` standalone / **`7.15 M/s` batch LOB** (`200 ns` p50) • Heston MC `42.48 ms` vs `776.26 ms` NumPy (**`18.3x`**) • Delta Hedge `5.22 ms` vs `8,830.76 ms` SciPy (**`1,692.3x`**) • AVX2 BSM `3.94 ms` / `200k` (**`8.9x`**) |
| **Derivatives & Optimal Delta Hedging (`DH`)** | [`02_stochastic_volatility_derivatives`](./02_stochastic_volatility_derivatives) + `quant_cpp::mc` | Heston (1993) Fourier inversion & Greeks (`heston_pricing_engine.py`) + **`DH` (`optimal_delta_hedging_engine.py`)**: 128-dim Joe–Kuo Gray-code Sobol QMC + recursive Brownian Bridge, Euler/Milstein/Merton-Jump Vol-Arb ($V_a$ vs $V_i$ PV edge), correlated Heston Hull–White (2017) MVD calibration | Vol-Arb (`25k x 52` @ $V_a$) `58.84 ms` C++ / `44.72 ms` CLI (`$2.76` mean PV vs `$2.76` edge); `33.59 ms` vs `223.36 ms` Python (**`6.6x`**) • HW-MVD `23.68 ms` vs `934.55 ms` Python (**`39.5x`**), `9.53%`–`10.04%` OOS variance reduction |
| **Structured Credit & Basket CDS Copulas (`CR`)** | [`08_credit_risk_cds_bootstrapping`](./08_credit_risk_cds_bootstrapping) + `quant_cpp::credit` | ISDA piecewise hazard curve bootstrapping (`<= 4.5e-7` vs Peña CQF), Cholesky + parallel `std::jthread` **Gaussian & Student-$t$ Copula** default simulation (`xoshiro256++` + Marsaglia–Tsang or Sobol + Acklam/incomplete-beta/chi2 inverse), quarterly accrued $1\text{st}$–$K\text{th}$-to-default Basket CDS pricing, CRN `+1 bp` per-entity `CS01` | `50k` 5-Name Basket + 5 `CS01` sweeps: Gaussian `59.98 ms` (`242.55`..`0.48 bps`), Student-$t$ (`df=5`) `144.19 ms` (`217.49`..`1.56 bps`) • `20k` Student-$t$ Sobol `111.39 ms` vs `679.14 ms` Python (**`6.1x`**) |

### Tier 1 Deep Dive Highlights
* **128-Dim Bitwise Sobol QMC + Dyadic Brownian Bridge:** Verbatim Joe–Kuo primitive polynomials (degree $\le 10$) and direction integers match `scipy.stats.qmc.Sobol(d=128, scramble=False, bits=30)` bit-for-bit (`0.0` diff), with `seek(index)` Gray-code state jumping for deterministic `std::jthread` parallelization and zero hot-path allocations.
* **Volatility Arbitrage ($V_a$ vs $V_i$) & Hull–White (2017) MVD:** Discretizes spot & variance dynamics under Euler, Milstein, and compensated Merton Jump-Diffusion; verifies time-0 discounted PV convergence to $C_{\text{BS}}(V_a) - C_{\text{BS}}(V_i)$ (`$2.759` vs `$2.763` theory) and calibrates Eq. (6) regularized quadratic MVD (`a, b, c`) across `200k+` multi-strike/multi-expiry Heston observations (`14.1%`–`15.3%` OOS variance reduction in `|Delta|` 0.1–0.3 wings).
* **Structured Credit Tail Risk & CRN `CS01`:** Captures fat-tailed joint-default clustering (higher $2\text{nd}$–$5\text{th}$-to-default spreads and tail correlation under Student-$t$ $\nu=5$ than Gaussian: e.g. 2TD `68.26` vs `59.04 bps`, 5TD `1.56` vs `0.48 bps`) with Common-Random-Numbers `+1 bp` per-name credit spread sensitivities.

---

## Tier 2 — 8 Quantitative Research & ML Engines (Python / PyTorch)

| # | Module | Domain | Key Mathematical Models & Frameworks | Artifacts |
| :-: | :--- | :--- | :--- | :--- |
| **01** | **[Algorithmic Trading & Genetic Algorithms](./01_algorithmic_trading_cqf)** | Systematic Trading & Alpha Generation | Engle–Granger Cointegration, Pairs Trading Z-Score Execution, Evolutionary Parameter Optimization (`deap`), Alpaca API | [Engine & Notebook](./01_algorithmic_trading_cqf) |
| **03** | **[Deep Learning for Asset Allocation](./03_deep_learning_asset_allocation)** | Quant ML & Time Series | Multi-Asset LSTM Networks, Sequence-to-Sequence Return Forecasting, Dynamic Strategic Asset Allocation | [Engine & Notebook](./03_deep_learning_asset_allocation) |
| **04** | **[Machine Learning & Factor Models](./04_machine_learning_factor_models)** | Statistical Learning & Factor Investing | LASSO ($L_1$) Sparse Selection (`TimeSeriesSplit`), PCA Eigenportfolios, $k$-Means Risk Clustering | [Engine & Notebook](./04_machine_learning_factor_models) |
| **05** | **[Portfolio Optimization & Kelly Sizing](./05_portfolio_optimization_and_kelly)** | Asset Management & Covariance Denoising | Optimal Full/Half-Kelly Sizing, Random Matrix Theory (Marchenko–Pastur Denoising), Detoning & Hierarchical Risk Parity | [Engine & Notebook](./05_portfolio_optimization_and_kelly) |
| **06** | **[Risk Management & Regime Shifts](./06_risk_management_regimes)** | Quantitative Risk & Econometrics | DCC-GARCH Volatility, VaR / Expected Shortfall, Bayesian DAGs, Natural Gas Markov Regime-Switching | [Engine & Notebook](./06_risk_management_regimes) |
| **07** | **[Deep PDE & FBSDE Pricing](./07_deep_pde_fbsde_derivative_pricing)** | Neural SDEs & High-Dim PDEs | Forward–Backward SDEs (FBSDE), Deep BSDE Method (E, Han & Jentzen), 20D Basket Non-Linear PDE Solver | [Engine & Notebook](./07_deep_pde_fbsde_derivative_pricing) |
| **09** | **[VECM & Johansen Cointegration](./09_vecm_cointegration_trading)** | Econometrics & Statistical Arbitrage | Johansen Maximum Likelihood Rank Test (Trace & Max-Eigenvalue), $\boldsymbol{\Pi} = \boldsymbol{\alpha}\boldsymbol{\beta}^\top$ Mean-Reversion Backtest | [Engine & Notebook](./09_vecm_cointegration_trading) |
| **10** | **[Black-Litterman Bayesian Allocation](./10_black_litterman_portfolio)** | Bayesian Portfolio Construction | Equilibrium Implied Returns $\boldsymbol{\Pi} = \lambda \boldsymbol{\Sigma} \mathbf{w}_{\text{mkt}}$, Idzorek Confidence Scaling & Portfolio Tilts | [Engine & Notebook](./10_black_litterman_portfolio) |

---

## Technical & Quantitative Competencies

* **Quantitative Methods:** Market Microstructure (Price-Time LOB, Queue Priority, L2 Depth), Stochastic Calculus (Heston 1993, Ito's Lemma, Euler/Milstein/Merton-Jump), Optimal Delta Hedging (Hull–White 2017 MVD, Vol-Arb Gamma PnL), 128-Dim Sobol QMC + Brownian Bridge, Forward–Backward SDEs (FBSDE), ISDA CDS Bootstrapping, Gaussian & Student-$t$ Copula Basket CDS + CRN `CS01`, Johansen Cointegration & VECM, Black–Litterman, Marchenko–Pastur RMT, HRP, Kelly Criterion, DCC-GARCH, VaR/CVaR.
* **Languages & Native Acceleration:** Python (`numpy`, `scipy`, `pandas`, `statsmodels`, `torch`, `scikit-learn`, `deap`, `arch`), Modern C++20 (`std::jthread`, `std::span`, `<bit>`, `<immintrin.h>` `__m256d` AVX2/FMA BSM kernels, L1 SoA Heston MC, Gray-code Sobol & Copula Credit, `nanobind` zero-copy `ndarray` bindings), SQL / SQLite.
* **Tooling & Test Harnesses:** CMake, Ninja, `clang++`, `uv`, `pytest` (18/18 public tests passing), `CTest` (3/3 passing with `-Wall -Wextra -Wpedantic -Werror` across core, test & benchmark targets), Jupyter, Git, Interactive Brokers API, Alpaca API.

---

## Quickstart & Reproduction

```bash
# 1. Clone and set up Python environment with uv
git clone https://github.com/HiteshdropNan/Resume.git
cd Resume
uv venv .venv
uv pip install -r requirements.txt nanobind cmake ninja scikit-build-core

# 2. Build Pure C++20 core, run CTest suite, and install editable nanobind extension
uv run --no-sync cmake -S 11_cpp_quant_engine -B 11_cpp_quant_engine/build -G Ninja -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_BUILD_TYPE=Release
uv run --no-sync cmake --build 11_cpp_quant_engine/build
uv run --no-sync ctest --test-dir 11_cpp_quant_engine/build --output-on-failure
uv pip install --no-build-isolation --no-deps -e 11_cpp_quant_engine
# Note on Windows (MinGW Clang + Ninja): pass -C cmake.args="-G;Ninja;-DCMAKE_CXX_COMPILER=clang++" --link-mode=copy

# 3. Run C++20-accelerated Tier 1 engines & benchmarks
uv run python 02_stochastic_volatility_derivatives/heston_pricing_engine.py
uv run python 02_stochastic_volatility_derivatives/optimal_delta_hedging_engine.py
uv run python 08_credit_risk_cds_bootstrapping/cds_bootstrapping_engine.py
uv run python 11_cpp_quant_engine/python/benchmarks/bench_vs_python.py

# 4. Run any Tier 2 Python module or the full pytest suite
uv run python 05_portfolio_optimization_and_kelly/kelly_rmt_optimizer.py
uv run python 07_deep_pde_fbsde_derivative_pricing/fbsde_solver.py
uv run pytest -v tests/ 11_cpp_quant_engine/python/tests/
```

---

## Contact & Links

* **Author:** Hitesh Nanwani
* **LinkedIn:** [linkedin.com/in/hitesh-nanwani](https://www.linkedin.com/in/hitesh-nanwani)
* **Repository:** [github.com/HiteshdropNan/Resume](https://github.com/HiteshdropNan/Resume)
