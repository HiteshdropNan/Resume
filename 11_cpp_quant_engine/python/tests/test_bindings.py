"""pytest verification for quant_cpp nanobind bindings and zero-copy NumPy arrays."""

import importlib.util
from pathlib import Path

import numpy as np
import pytest

import quant_cpp


REPO_ROOT = Path(__file__).resolve().parents[3]


def _load_repo_module(rel_path: str, module_name: str):
    import sys

    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _load_pillar02():
    return _load_repo_module(
        "02_stochastic_volatility_derivatives/heston_pricing_engine.py",
        "p02_heston_ref",
    )


def _load_pillar08():
    return _load_repo_module(
        "08_credit_risk_cds_bootstrapping/cds_bootstrapping_engine.py",
        "p08_cds_ref",
    )


def test_lob_and_risk_gate_python_bindings():
    cfg = quant_cpp.OrderBookConfig()
    cfg.min_price_ticks = 9000
    cfg.max_price_ticks = 11000
    cfg.max_orders = 4096
    book = quant_cpp.OrderBook(cfg)

    rcfg = quant_cpp.RiskConfig()
    rcfg.max_order_qty = 100
    rcfg.price_collar_bps = 250.0
    gate = quant_cpp.PreTradeRiskGate(rcfg)

    # Rest ask and hit with crossing buy
    r_ask = gate.submit_with_risk(
        book, quant_cpp.OrderRequest(1, quant_cpp.Side.Sell, 10000, 50, 10), 10000
    )
    assert r_ask.accepted and r_ask.resting
    r_buy = gate.submit_with_risk(
        book, quant_cpp.OrderRequest(2, quant_cpp.Side.Buy, 10000, 30, 20), 10000
    )
    assert r_buy.accepted and r_buy.filled_qty == 30 and gate.net_position == 30

    bbo = book.bbo()
    assert bbo.has_ask and bbo.best_ask == 10000 and bbo.best_ask_qty == 20

    # Zero-copy NumPy batch replay
    n = 1000
    ids = np.arange(100, 100 + n, dtype=np.uint64)
    sides = (np.arange(n) % 2).astype(np.uint8)
    prices = np.where(sides == 0, 9995, 10005).astype(np.int64)
    qtys = np.full(n, 5, dtype=np.uint64)
    ts = np.arange(1, n + 1, dtype=np.uint64) * np.uint64(10_000_000)

    accepted, rejected, filled, elapsed_ms = quant_cpp.lob_replay_batch(
        book, gate, ids, sides, prices, qtys, ts, 10000
    )
    assert accepted == n
    assert rejected == 0
    assert elapsed_ms >= 0.0
    assert filled == 0


def test_lob_tif_modify_l2_and_open_order_risk():
    cfg = quant_cpp.OrderBookConfig()
    cfg.min_price_ticks = 9000
    cfg.max_price_ticks = 11000
    cfg.max_orders = 1024
    book = quant_cpp.OrderBook(cfg)

    rcfg = quant_cpp.RiskConfig()
    rcfg.max_order_qty = 100
    rcfg.max_net_position = 120
    rcfg.max_gross_position = 120
    rcfg.price_collar_bps = 500.0
    gate = quant_cpp.PreTradeRiskGate(rcfg)

    assert gate.submit_with_risk(
        book, quant_cpp.OrderRequest(1, quant_cpp.Side.Buy, 9990, 80, 10), 10000
    ).accepted
    assert gate.open_buy_qty == 80
    assert gate.open_order_count == 1

    # Second buy of 50 pushes worst-case long to 130 > 120 -> rejected
    rep_block = gate.submit_with_risk(
        book, quant_cpp.OrderRequest(2, quant_cpp.Side.Buy, 9990, 50, 20), 10000
    )
    assert not rep_block.accepted
    assert rep_block.reject_reason == quant_cpp.RejectReason.NetPositionLimitExceeded

    # Modify order 1 down to 50 -> preserves queue and frees open exposure so order 2 (50) passes
    assert gate.modify_with_risk(book, 1, 50, 9990, 30, 10000).accepted
    assert gate.open_buy_qty == 50
    assert gate.submit_with_risk(
        book, quant_cpp.OrderRequest(2, quant_cpp.Side.Buy, 9990, 50, 40), 10000
    ).accepted
    assert gate.open_buy_qty == 100

    # Top L2 levels + NumPy array view
    levels = book.top_levels(quant_cpp.Side.Buy, 5)
    assert len(levels) == 1 and levels[0].price_ticks == 9990 and levels[0].total_qty == 100
    arr = book.top_levels_array(quant_cpp.Side.Buy, 5)
    assert arr.shape == (1, 3) and int(arr[0, 1]) == 100 and int(arr[0, 2]) == 2

    # FOK insufficient vs IOC partial
    fok_rej = book.submit(
        quant_cpp.OrderRequest(3, quant_cpp.Side.Sell, 9990, 120, 50, quant_cpp.TimeInForce.FOK)
    )
    assert not fok_rej.accepted
    assert fok_rej.reject_reason == quant_cpp.RejectReason.FokInsufficientLiquidity

    ioc_rep = gate.submit_with_risk(
        book,
        quant_cpp.OrderRequest(4, quant_cpp.Side.Sell, 9990, 60, 60, quant_cpp.TimeInForce.IOC),
        10000,
    )
    assert ioc_rep.accepted and not ioc_rep.resting and ioc_rep.filled_qty == 60
    assert gate.open_buy_qty == 40
    assert gate.cancel_with_risk(book, 2)
    assert gate.open_buy_qty == 0


def test_bsm_zero_copy_batch_and_implied_vol_roundtrip():
    from scipy.stats import norm

    assert quant_cpp.bsm_avx2_fma_enabled()
    n = 5003
    rng = np.random.default_rng(42)
    spots = rng.uniform(80.0, 120.0, size=n)
    strikes = rng.uniform(80.0, 120.0, size=n)
    rates = np.full(n, 0.05)
    maturities = rng.uniform(0.2, 2.0, size=n)
    true_vols = rng.uniform(0.10, 0.70, size=n)

    prices = quant_cpp.bsm_price_batch(
        spots, strikes, rates, maturities, true_vols, quant_cpp.OptionType.Call, 4
    )
    assert isinstance(prices, np.ndarray) and prices.shape == (n,)

    sqrt_t = np.sqrt(maturities)
    d1 = (np.log(spots / strikes) + (rates + 0.5 * true_vols**2) * maturities) / (true_vols * sqrt_t)
    d2 = d1 - true_vols * sqrt_t
    ref_calls = spots * norm.cdf(d1) - strikes * np.exp(-rates * maturities) * norm.cdf(d2)
    assert np.allclose(prices, ref_calls, atol=1e-11)

    solved_vols = quant_cpp.bsm_implied_vol_batch(
        prices, spots, strikes, rates, maturities, quant_cpp.OptionType.Call, 4
    )
    assert np.allclose(solved_vols, true_vols, atol=1e-8)


def test_heston_mc_parity_with_pillar02_fourier():
    p02 = _load_pillar02()
    py_pricer = p02.HestonPricer(p02.HestonParameters())
    exact = py_pricer.analytical_call_price()

    cpp_via_p02 = py_pricer.monte_carlo_simulation(
        n_paths=50_000, n_steps=100, seed=42, backend="cpp"
    )
    py_via_p02 = py_pricer.monte_carlo_simulation(
        n_paths=10_000, n_steps=100, seed=42, backend="python"
    )
    assert cpp_via_p02["backend"] == "cpp"
    assert py_via_p02["backend"] == "python"
    assert abs(cpp_via_p02["mc_price"] - exact) <= max(4.0 * cpp_via_p02["mc_stderr"], 0.15)
    assert abs(py_via_p02["mc_price"] - exact) <= max(4.0 * py_via_p02["mc_stderr"], 0.30)

    hedge_cpp = py_pricer.dynamic_delta_hedging_simulation(
        n_paths=1000, n_steps=52, seed=42, backend="cpp"
    )
    assert hedge_cpp["backend"] == "cpp" and hedge_cpp["std_hedging_error"] > 0.0

    hp = quant_cpp.HestonParams()
    assert hp.satisfies_feller()
    mc_res = quant_cpp.heston_mc_price(hp, n_paths=50_000, n_steps=100, seed=42, n_threads=0)
    assert abs(mc_res.price - exact) <= max(4.0 * mc_res.std_error, 0.15)

    hedge = quant_cpp.heston_dynamic_delta_hedge_mc(
        hp, exact, n_paths=1000, n_steps=52, seed=42, n_threads=0
    )
    assert hedge.std_pnl_error > 0.0
    assert abs(hedge.mean_pnl_error) < 0.30


def test_sobol_and_student_t_differential_vs_scipy():
    from scipy.stats import chi2, qmc, t as student_t

    sob_ref = qmc.Sobol(d=64, scramble=False, bits=30).random(32)
    sob_cpp = quant_cpp.sobol_uniforms_batch(32, 64)
    assert np.allclose(sob_cpp, sob_ref, atol=1e-12)

    norms = quant_cpp.sobol_normals_batch(8, 16)
    assert np.allclose(norms[0], np.zeros(16), atol=1e-12)

    xs = np.linspace(-6.0, 6.0, 25)
    for df in (3.0, 5.0, 10.0, 30.0):
        cdfs_cpp = np.array([quant_cpp.student_t_cdf(float(x), df) for x in xs])
        cdfs_ref = student_t.cdf(xs, df=df)
        assert np.allclose(cdfs_cpp, cdfs_ref, atol=1e-10)

    ps = np.array([2.0**-30, 1e-6, 0.005, 0.05, 0.25, 0.5, 0.75, 0.95, 0.995, 1.0 - 2.0**-30])
    for df in (1.0, 3.0, 5.0, 10.0, 30.0):
        chi_cpp = np.array([quant_cpp.chi2_inv_cdf(float(p), df) for p in ps])
        assert np.allclose(chi_cpp, chi2.ppf(ps, df=df), rtol=1e-10, atol=1e-22)

    from scipy.stats import norm

    p_tails = np.array([1e-12, 1e-9, 1e-4, 0.5, 1.0 - 1e-4, 1.0 - 1e-9, 1.0 - 1e-12])
    z_cpp = np.array([quant_cpp.norm_inv_cdf(float(p)) for p in p_tails])
    assert np.allclose(z_cpp, norm.ppf(p_tails), rtol=1e-12, atol=1e-13)


def test_dh_vol_arb_and_mvd_python_cpp_bridge():
    path = REPO_ROOT / "02_stochastic_volatility_derivatives" / "optimal_delta_hedging_engine.py"
    spec = importlib.util.spec_from_file_location("p02_dh_ref", path)
    assert spec is not None and spec.loader is not None
    dh_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dh_mod)

    eng = dh_mod.OptimalDeltaHedgingEngine()
    res_cpp = eng.vol_arb_simulation(sigma_hedge=0.30, n_paths=4096, n_steps=52, use_sobol_bridge=True, backend="cpp")
    res_py = eng.vol_arb_simulation(sigma_hedge=0.30, n_paths=4096, n_steps=52, use_sobol_bridge=True, backend="python")
    assert res_cpp["backend"] == "cpp" and res_py["backend"] == "python"
    assert abs(res_cpp["mean_pv_pnl"] - res_cpp["theoretical_pv_edge"]) < 0.08
    assert abs(res_py["mean_pv_pnl"] - res_cpp["mean_pv_pnl"]) < 0.12

    mvd = eng.hull_white_mvd_study(n_train_paths=200, n_test_paths=200, n_steps=26, backend="cpp")
    assert mvd["hedging_gain_oos"] > 0.02 and mvd["mv_sse_oos"] < mvd["bs_sse_oos"]

    jump_eng = dh_mod.OptimalDeltaHedgingEngine(
        dh_mod.VolArbParameters(jump_lambda=1.0, jump_mean=-0.06, jump_vol=0.12)
    )
    j_cpp = jump_eng.vol_arb_simulation(
        sigma_hedge=0.30, n_paths=4096, n_steps=52, scheme="merton_jump", use_sobol_bridge=False, backend="cpp"
    )
    j_py = jump_eng.vol_arb_simulation(
        sigma_hedge=0.30, n_paths=4096, n_steps=52, scheme="merton_jump", use_sobol_bridge=False, backend="python"
    )
    assert j_cpp["backend"] == "cpp" and j_py["backend"] == "python"
    assert abs(j_cpp["mean_pv_pnl"] - j_py["mean_pv_pnl"]) < 0.35
    assert abs(j_cpp["std_pv_pnl"] - j_py["std_pv_pnl"]) < 0.35


def test_cr_basket_cds_copula_and_cs01_python_cpp_parity():
    p08 = _load_pillar08()
    bs = p08.CDSBootstrapper(recovery_rate=0.5)
    mats = [1, 2, 3, 4, 5]
    spreads = [29.0, 39.0, 46.0, 52.0, 57.0]
    dfs = [0.9803, 0.9514, 0.9159, 0.8756, 0.8328]
    corr = np.full((5, 5), 0.35)
    np.fill_diagonal(corr, 1.0)

    res_cpp = bs.price_kth_to_default_basket(
        mats, spreads, dfs, corr, copula="t", df=5.0, n_sims=20000, use_sobol=True, compute_cs01=True, backend="cpp"
    )
    res_py = bs.price_kth_to_default_basket(
        mats, spreads, dfs, corr, copula="t", df=5.0, n_sims=10000, use_sobol=False, compute_cs01=False, backend="python"
    )
    assert res_cpp["backend"] == "cpp" and res_py["backend"] == "python"
    assert all(res_cpp["kth_fair_spreads_bps"][k] > res_cpp["kth_fair_spreads_bps"][k + 1] for k in range(4))
    assert all(c > 0.0 for c in res_cpp["cs01_by_name_bps"])
    assert abs(res_cpp["kth_fair_spreads_bps"][0] - res_py["kth_fair_spreads_bps"][0]) < 15.0

    # Stub maturity (T=4.3) + Sobol parity between C++ and Python fallback
    stub_cpp = bs.price_kth_to_default_basket(
        mats, spreads, dfs, corr, maturity_years=4.3, payment_freq_years=0.25, copula="gaussian", n_sims=4096, use_sobol=True, compute_cs01=False, backend="cpp"
    )
    stub_py = bs.price_kth_to_default_basket(
        mats, spreads, dfs, corr, maturity_years=4.3, payment_freq_years=0.25, copula="gaussian", n_sims=4096, use_sobol=True, compute_cs01=False, backend="python"
    )
    assert abs(stub_cpp["kth_pv_annuity"][0] - stub_py["kth_pv_annuity"][0]) < 0.02
    assert abs(stub_cpp["kth_fair_spreads_bps"][0] - stub_py["kth_fair_spreads_bps"][0]) < 2.0
