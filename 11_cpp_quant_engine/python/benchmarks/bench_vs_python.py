"""Reproducible apples-to-apples benchmark: Pure Python (Modules 02 & 08) vs NumPy vs C++20 + nanobind."""

import importlib.util
import time
from pathlib import Path

import numpy as np
from scipy.stats import norm

import quant_cpp


REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_pillar02():
    path = REPO_ROOT / "02_stochastic_volatility_derivatives" / "heston_pricing_engine.py"
    spec = importlib.util.spec_from_file_location("p02_heston_bench", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _numpy_bsm_call(S, K, r, T, sigma):
    sqrt_T = np.sqrt(T)
    d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * sqrt_T)
    d2 = d1 - sigma * sqrt_T
    return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)


def main():
    p02 = _load_pillar02()
    pricer = p02.HestonPricer(p02.HestonParameters())
    exact_call = pricer.analytical_call_price()

    print("=" * 78)
    print("Benchmark: Python/NumPy vs. Pure C++20 + nanobind (Execution, DH & CR)")
    print("=" * 78)

    # 1. Heston Euler-Maruyama Monte Carlo (50,000 paths x 100 steps)
    n_paths, n_steps = 50_000, 100
    t0 = time.perf_counter()
    py_mc = pricer.monte_carlo_simulation(
        n_paths=n_paths, n_steps=n_steps, seed=42, return_paths=True, backend="python"
    )
    t_py_mc = (time.perf_counter() - t0) * 1e3

    hp = quant_cpp.HestonParams()
    # Warmup
    _ = quant_cpp.heston_mc_price(hp, n_paths=1000, n_steps=20, seed=1, n_threads=0)
    t0 = time.perf_counter()
    cpp_mc = quant_cpp.heston_mc_price(hp, n_paths=n_paths, n_steps=n_steps, seed=42, n_threads=0)
    t_cpp_mc = (time.perf_counter() - t0) * 1e3

    print(f"1. Heston Monte Carlo ({n_paths:,} paths x {n_steps} steps) [Exact=${exact_call:.4f}]:")
    print(f"   NumPy Python Loop : {t_py_mc:8.2f} ms | Price=${py_mc['mc_price']:.4f} +/- {py_mc['mc_stderr']:.4f}")
    print(f"   C++20 + nanobind  : {t_cpp_mc:8.2f} ms | Price=${cpp_mc.price:.4f} +/- {cpp_mc.std_error:.4f} ({cpp_mc.threads_used} threads)")
    print(f"   Speedup           : {t_py_mc / t_cpp_mc:8.1f}x")
    print("-" * 78)

    # 2. Heston Dynamic Delta Hedging (2,000 paths x 52 weekly steps)
    hedge_paths, hedge_steps = 2_000, 52
    t0 = time.perf_counter()
    py_hedge = pricer.dynamic_delta_hedging_simulation(
        n_paths=hedge_paths, n_steps=hedge_steps, seed=42, backend="python"
    )
    t_py_hedge = (time.perf_counter() - t0) * 1e3

    t0 = time.perf_counter()
    cpp_hedge = quant_cpp.heston_dynamic_delta_hedge_mc(
        hp, exact_call, n_paths=hedge_paths, n_steps=hedge_steps, seed=42, n_threads=0
    )
    t_cpp_hedge = (time.perf_counter() - t0) * 1e3

    print(f"2. Dynamic Delta Hedging ({hedge_paths:,} paths x {hedge_steps} steps):")
    print(f"   Pure Python+SciPy : {t_py_hedge:8.2f} ms | TrackStd=${py_hedge['std_hedging_error']:.4f}")
    print(f"   C++20 + nanobind  : {t_cpp_hedge:8.2f} ms | TrackStd=${cpp_hedge.std_pnl_error:.4f}")
    print(f"   Speedup           : {t_py_hedge / t_cpp_hedge:8.1f}x")
    print("-" * 78)

    # 3. Vectorized BSM Option Pricing (200,000 contracts)
    n_opt = 200_000
    rng = np.random.default_rng(42)
    S = rng.uniform(80.0, 120.0, size=n_opt)
    K = rng.uniform(80.0, 120.0, size=n_opt)
    r = np.full(n_opt, 0.05)
    T = rng.uniform(0.25, 2.0, size=n_opt)
    vol = rng.uniform(0.10, 0.60, size=n_opt)

    t0 = time.perf_counter()
    py_bsm = _numpy_bsm_call(S, K, r, T, vol)
    t_np_bsm = (time.perf_counter() - t0) * 1e3

    t0 = time.perf_counter()
    cpp_bsm = quant_cpp.bsm_price_batch(S, K, r, T, vol, quant_cpp.OptionType.Call, 0)
    t_cpp_bsm = (time.perf_counter() - t0) * 1e3

    max_diff = float(np.max(np.abs(py_bsm - cpp_bsm)))
    simd_tag = "AVX2+FMA" if quant_cpp.bsm_avx2_fma_enabled() else "Scalar"
    print(f"3. Batch BSM Call Pricing ({n_opt:,} contracts, {simd_tag}, max diff={max_diff:.2e}):")
    print(f"   NumPy + SciPy     : {t_np_bsm:8.2f} ms")
    print(f"   C++20 + nanobind  : {t_cpp_bsm:8.2f} ms")
    print(f"   Speedup           : {t_np_bsm / t_cpp_bsm:8.1f}x")
    print("-" * 78)

    # 4. Zero-Copy Batch LOB + Pre-Trade Risk Gate Replay (200,000 orders)
    n_ord = 200_000
    book = quant_cpp.OrderBook(quant_cpp.OrderBookConfig())
    gate_cfg = quant_cpp.RiskConfig()
    gate_cfg.max_net_position = 10_000_000
    gate_cfg.max_gross_position = 10_000_000
    gate_cfg.max_drawdown = 10_000_000.0
    gate_cfg.max_orders_per_window = 10_000
    gate_cfg.rate_window_ns = 1_000_000
    gate = quant_cpp.PreTradeRiskGate(gate_cfg)

    ids = np.arange(1, n_ord + 1, dtype=np.uint64)
    sides = (np.arange(n_ord) % 2).astype(np.uint8)
    prices = np.where(sides == 0, 9995 + (np.arange(n_ord) % 10), 10005 - (np.arange(n_ord) % 10)).astype(np.int64)
    qtys = np.full(n_ord, 10, dtype=np.uint64)
    ts = np.arange(1, n_ord + 1, dtype=np.uint64) * np.uint64(1_000)

    acc, rej, filled, lob_ms = quant_cpp.lob_replay_batch(book, gate, ids, sides, prices, qtys, ts, 10000)
    print(f"4. LOB + Risk Gate Batch Replay ({n_ord:,} orders via zero-copy ndarray):")
    print(f"   Accepted={acc:,} | Rejected={rej:,} | Filled Qty={filled:,}")
    print(f"   Elapsed={lob_ms:.2f} ms ({(n_ord / (lob_ms * 1e-3)) / 1e6:.2f} M orders/sec)")

    import importlib.util
    from pathlib import Path

    repo_root = Path(__file__).resolve().parents[3]

    def _load_mod(rel_path: str, name: str):
        spec = importlib.util.spec_from_file_location(name, repo_root / rel_path)
        assert spec is not None and spec.loader is not None
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod

    # 5. Optimal Delta Hedging (DH: Vol-Arb Sobol Milstein + Hull-White 2017 MVD)
    dh_mod = _load_mod("02_stochastic_volatility_derivatives/optimal_delta_hedging_engine.py", "dh_bench_mod")
    dh_eng = dh_mod.OptimalDeltaHedgingEngine()
    va_py = dh_eng.vol_arb_simulation(
        sigma_hedge=0.30, n_paths=16384, n_steps=52, use_sobol_bridge=True, backend="python"
    )
    va_cpp = dh_eng.vol_arb_simulation(
        sigma_hedge=0.30, n_paths=16384, n_steps=52, use_sobol_bridge=True, backend="cpp"
    )
    print("5. DH Optimal Hedging (Vol-Arb 16,384x52 Sobol Milstein + Hull-White MVD 300/300x26):")
    print(
        f"   Vol-Arb: Python={va_py['elapsed_ms']:.2f} ms vs C++20+SobolBridge={va_cpp['elapsed_ms']:.2f} ms "
        f"| Speedup={va_py['elapsed_ms'] / max(va_cpp['elapsed_ms'], 1e-6):.1f}x "
        f"| MeanPV=${va_cpp['mean_pv_pnl']:.2f} (Edge=${va_cpp['theoretical_pv_edge']:.2f})"
    )

    mvd_py = dh_eng.hull_white_mvd_study(n_train_paths=300, n_test_paths=300, n_steps=26, backend="python")
    mvd_cpp = dh_eng.hull_white_mvd_study(n_train_paths=300, n_test_paths=300, n_steps=26, backend="cpp")
    print(
        f"   HW-MVD:  Python={mvd_py['elapsed_ms']:.2f} ms vs C++20={mvd_cpp['elapsed_ms']:.2f} ms "
        f"| Speedup={mvd_py['elapsed_ms'] / max(mvd_cpp['elapsed_ms'], 1e-6):.1f}x "
        f"| OOS Gain={mvd_cpp['hedging_gain_oos'] * 100.0:.2f}%"
    )

    # 6. Structured Credit (CR: 5-Name Student-t Copula Basket CDS + CRN CS01)
    cr_mod = _load_mod("08_credit_risk_cds_bootstrapping/cds_bootstrapping_engine.py", "cr_bench_mod")
    bs_cr = cr_mod.CDSBootstrapper(recovery_rate=0.5)
    mats = [1.0, 2.0, 3.0, 4.0, 5.0]
    spreads = [29.0, 39.0, 46.0, 52.0, 57.0]
    dfs = [0.9803, 0.9514, 0.9159, 0.8756, 0.8328]
    corr = np.full((5, 5), 0.40)
    np.fill_diagonal(corr, 1.0)

    cr_py = bs_cr.price_kth_to_default_basket(
        mats, spreads, dfs, corr, copula="t", df=5.0, n_sims=20000, use_sobol=False, compute_cs01=True, backend="python"
    )
    cr_cpp = bs_cr.price_kth_to_default_basket(
        mats, spreads, dfs, corr, copula="t", df=5.0, n_sims=20000, use_sobol=True, compute_cs01=True, backend="cpp"
    )
    print("6. CR 5-Name Student-t (df=5) Basket CDS + 5 CRN +1bp CS01 Sweeps (20,000 sims):")
    print(
        f"   Python={cr_py['elapsed_ms']:.2f} ms vs C++20+Sobol={cr_cpp['elapsed_ms']:.2f} ms "
        f"| Speedup={cr_py['elapsed_ms'] / max(cr_cpp['elapsed_ms'], 1e-6):.1f}x "
        f"| FTD={cr_cpp['kth_fair_spreads_bps'][0]:.2f} bps, 2TD={cr_cpp['kth_fair_spreads_bps'][1]:.2f} bps"
    )
    print("=" * 78)


if __name__ == "__main__":
    main()
