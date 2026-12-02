# C++20 & `nanobind` Quantitative Execution, Optimal Hedging (`DH`) & Credit Copula (`CR`) Engine

> **Modules:** `lob_risk` (Zero-Allocation Price-Time LOB + Open-Order Pre-Trade Risk Gate) &bull; `mc_pricer` (AVX2/FMA BSM + Parallel `std::jthread` Heston MC + 128-Dim Sobol QMC, Brownian Bridge, Vol-Arb & Hull–White MVD) &bull; `credit_copula` (ISDA CDS Bootstrapping + Parallel Gaussian / Student-$t$ Basket CDS + CRN `CS01`)  
> **Architecture:** Strictly decoupled **100% Pure C++20 core** (`core/`, `tests/`, `benchmarks/` with zero Python headers, compiled with `-Wall -Wextra -Wpedantic -Werror -O3 -mavx2 -mfma`) + thin **`nanobind` zero-copy NumPy `ndarray` binding layer** (`bindings/`).

---

## Architecture Overview

```text
11_cpp_quant_engine/
├── CMakeLists.txt
├── pyproject.toml
├── core/                         # 100% Pure C++20 (zero Python/nanobind dependency)
│   ├── include/quant_cpp/
│   │   ├── lob/                  # types.hpp, order_book.hpp, risk_gate.hpp
│   │   ├── mc/                   # rng.hpp, bsm.hpp, heston_mc.hpp, sobol.hpp, optimal_hedging.hpp
│   │   └── credit/               # cds_copula.hpp
│   └── src/                      # order_book.cpp, risk_gate.cpp, bsm.cpp, heston_mc.cpp, sobol.cpp, optimal_hedging.cpp, cds_copula.cpp
├── tests/                        # Pure C++20 CTest binaries (test_lob_risk, test_mc_pricer, test_cr_dh)
├── benchmarks/                   # Pure C++20 throughput & scaling benchmarks (bench_lob_risk, bench_mc_pricer, bench_cr_dh)
├── bindings/module.cpp           # Thin nanobind layer (zero-copy ndarray + gil_scoped_release)
└── python/
    ├── quant_cpp/__init__.py
    ├── tests/test_bindings.py
    └── benchmarks/bench_vs_python.py
```

### Core Subsystems
1. **Zero-Allocation Limit Order Book & Pre-Trade Risk Gate (`lob::OrderBook`, `lob::PreTradeRiskGate`):**
   - Pre-allocated contiguous array grid of price levels (`PriceTicks = int64_t`), fixed-capacity intrusive doubly-linked node pool (`std::vector<OrderNode>`), $O(1)$ backward-shift open-addressed flat hash map (`id_table_`), and C++20 `<bit>` bitmask BBO scanning (`std::countl_zero` / `std::countr_zero`).
   - Supports **GTC**, **IOC**, atomic **FOK**, queue-priority-preserving vs. re-queued **modify**, allocation-free **L2 snapshots**, and side-effect-free `const evaluate()` open-exposure risk checks—verified **0 hot-path heap allocations** via `operator new` counters in `test_lob_risk.cpp`.
2. **AVX2/FMA BSM, Heston MC & Optimal Delta Hedging (`mc::bsm`, `mc::heston_mc`, `mc::sobol`, `mc::optimal_hedging` — CQF `DH`):**
   - Explicit **`<immintrin.h>` `__m256d` AVX2/FMA batched BSM kernel** (`< 1e-11` vs scalar `std::erfc`) + Newton–Brent IV (`< 1e-8` round-trip) + L1-tiled SoA `std::jthread` Heston MC.
   - **128-Dim Gray-Code Sobol QMC + Recursive Brownian Bridge:** Bitwise Joe–Kuo direction numbers matching `scipy.stats.qmc.Sobol(d=128, scramble=False, bits=30)` bit-for-bit (`0.0` diff), with `seek()` worker jumping and Acklam / incomplete-beta / Wilson–Hilferty statistical inverse CDFs.
   - **Vol-Arb ($V_a$ vs $V_i$) & Hull–White (2017) MVD:** Euler, Milstein, and compensated Merton Jump-Diffusion delta replication converging to $C_{\text{BS}}(V_a) - C_{\text{BS}}(V_i)$ PV edge (`< $0.01`), plus correlated Heston multi-strike/multi-expiry quadratic MVD OLS (`optimal_delta_hedging_engine.py`).
3. **Structured Credit & Correlated Basket CDS Copula (`credit::cds_copula` — CQF `CR`):**
   - Exact heterogeneous piecewise hazard rate bootstrapping (`ISDA`/Peña `<= 4.5e-7`), Cholesky decomposition, and parallel `std::jthread` **Gaussian** & **Student-$t$ Copula** default simulation (`xoshiro256++` + Marsaglia–Tsang or Sobol + $\chi^2_\nu$ inverse).
   - Quarterly accrued $1\text{st}$–$K\text{th}$-to-default Basket CDS pricing and Common-Random-Numbers (CRN) `+1 bp` per-entity **`CS01`** deltas (`cds_bootstrapping_engine.py`).

---

## Verified Benchmarks

Measured locally (`clang++ 22.1.8 -O3 -mavx2 -mfma`, Windows x86_64, 8 hardware threads):

### Pure C++20 Executables (`bench_lob_risk.exe`, `bench_mc_pricer.exe`, `bench_cr_dh.exe`)
- **LOB + Open-Order Risk Gate (200k mixed orders):** **3.7 M orders/sec** (`p50 = 200.0 ns`, `p95 = 300.0 ns`, `p99 = 500.0 ns`, 0 hot-path heap allocations).
- **Heston MC Scaling (100,000 paths x 100 steps):** `1T = 323.75 ms` (`0.31 M/s`) -> `2T = 160.26 ms` (`2.02x`) -> `4T = 80.40 ms` (`4.03x`) -> **`8T = 80.25 ms`** (`1.25 M paths/s`, `4.03x` scaling).
- **Batch BSM Call Pricing / Implied Vol (200k contracts):** **`3.62 ms`** pricing / **`20.97 ms`** IV (`17.54 ms` Dynamic Delta Hedge for `10k x 52`).
- **`DH` Vol-Arb (`25k x 52` Sobol Milstein):** **`58.84 ms`** hedging @ $V_a$ (`Mean PV=$2.76`, `Edge=$2.76`, `Std=$0.98`); **`58.79 ms`** hedging @ $V_i$ (`Mean PV=$2.76`, `Std=$1.59`).
- **`DH` Hull–White (2017) MVD (`257,678` train / `259,463` test obs):** **`26.35 ms`** (`9.34%` OOS variance reduction, `(a, b, c) = (-0.19, -0.63, 1.00)`).
- **`CR` 5-Name Basket CDS + 5 CRN `CS01` Sweeps (`50,000` sims):**
  - Gaussian Copula: **`59.98 ms`** (`1st..5th = 242.55, 59.04, 15.33, 3.65, 0.48 bps`).
  - Student-$t$ (`df=5`) Copula: **`144.19 ms`** (`1st..5th = 217.49, 68.26, 23.88, 7.89, 1.56 bps`).

### Python vs. C++20 + `nanobind` (`bench_vs_python.py`)
- **Heston MC (`50k x 100`):** NumPy `776.26 ms` vs. C++20 **`42.48 ms`** (**`18.3x` speedup**).
- **Dynamic Delta Hedging (`2k x 52`):** SciPy `8,830.76 ms` vs. C++20 **`5.22 ms`** (**`1,692.3x` speedup**).
- **Batch BSM Call Pricing (`200k`, `4.75e-13` max diff):** NumPy+SciPy `34.95 ms` vs. C++20 **`3.94 ms`** (**`8.9x` speedup**).
- **Zero-Copy LOB Batch Replay (`200k` orders):** **`27.97 ms`** (**`7.15 M orders/sec`**, `200,000` accepted, `800,000` filled qty).
- **`DH` Vol-Arb (`16,384 x 52` Sobol + Bridge Milstein):** Python `223.36 ms` vs. C++20 **`33.59 ms`** (**`6.6x` speedup**, Mean PV `$2.76`).
- **`DH` Hull–White MVD (`300/300 x 26`):** Python `934.55 ms` vs. C++20 **`23.68 ms`** (**`39.5x` speedup**, `10.04%` OOS gain).
- **`CR` 5-Name Student-$t$ (`df=5`, `20k` Sobol sims + 5 CRN `CS01` sweeps):** Python `679.14 ms` vs. C++20 **`111.39 ms`** (**`6.1x` speedup**).

---

## Build, Test & Benchmark Commands

### 1. Pure C++20 Build & CTest (Zero Python Dependency)
```bash
uv run cmake -S 11_cpp_quant_engine -B 11_cpp_quant_engine/build -G Ninja -DCMAKE_CXX_COMPILER=clang++ -DCMAKE_BUILD_TYPE=Release
uv run cmake --build 11_cpp_quant_engine/build
uv run ctest --test-dir 11_cpp_quant_engine/build --output-on-failure
```

### 2. Install `nanobind` Python Extension & Run Benchmarks
```bash
# On Linux / Ubuntu:
uv pip install --no-build-isolation --no-deps -e 11_cpp_quant_engine
# On Windows with llvm-mingw Clang + Ninja:
# uv pip install --no-build-isolation --no-deps --link-mode=copy -e 11_cpp_quant_engine -C cmake.args="-G;Ninja;-DCMAKE_CXX_COMPILER=clang++"
uv run pytest -v 11_cpp_quant_engine/python/tests/test_bindings.py
uv run python 11_cpp_quant_engine/python/benchmarks/bench_vs_python.py
```
