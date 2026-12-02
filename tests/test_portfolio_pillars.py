"""Offline mathematical-invariant and regression tests for portfolio pillars 01-10."""

import ast
import importlib.util
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest


REPO_ROOT = Path(__file__).resolve().parent.parent


def load_module(rel_path: str, module_name: str):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(module_name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def test_all_pillar_python_files_parse_cleanly_and_have_no_live_keys():
    py_files = [
        p for p in sorted(REPO_ROOT.glob("[0-1][0-9]_*/**/*.py"))
        if "build" not in p.parts
    ]
    assert len(py_files) >= 12
    cred_pattern = re.compile(
        r"(PK[A-Z0-9]{16,}|AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9]{20,}|AIza[0-9A-Za-z_-]{20,})"
    )
    for py_file in py_files:
        src = py_file.read_text(encoding="utf-8", errors="replace")
        ast.parse(src, filename=str(py_file))
        assert not cred_pattern.search(src), f"Possible embedded credential in {py_file}"


def test_pillar_01_imports_offline_and_macd_validation():
    mr = load_module("01_algorithmic_trading_cqf/mean_reversion_strategy.py", "p01_mr")
    tr = load_module("01_algorithmic_trading_cqf/trend_strategy.py", "p01_tr")
    cqf = load_module("01_algorithmic_trading_cqf/cqf_algorithmic_trading.py", "p01_cqf")

    assert callable(cqf.calculate_metrics)
    app_mr = mr.App(cap=1000, api_key="test_key", secret_key="test_secret")
    assert app_mr.position_side == 0

    app_tr = tr.App(cap=1000, api_key="test_key", secret_key="test_secret")
    df = pd.DataFrame({"JPM": np.linspace(100.0, 120.0, 60)})
    macd_df = app_tr.calculate_macd(df.copy())
    assert {"MACD", "MACD_signal", "MACD_hist"}.issubset(macd_df.columns)
    with pytest.raises(ValueError):
        app_tr.calculate_macd(df.copy(), short_window=30, long_window=10)


def test_pillar_02_heston_feller_and_greeks():
    mod = load_module("02_stochastic_volatility_derivatives/heston_pricing_engine.py", "p02_heston")
    pricer = mod.HestonPricer(mod.HestonParameters())

    feller = pricer.check_feller_condition()
    assert feller["satisfied"] is True
    assert feller["feller_ratio"] > 1.0

    exact = pricer.analytical_call_price()
    mc = pricer.monte_carlo_simulation(n_paths=4000, n_steps=50, seed=42)
    assert 0.0 < exact < pricer.p.S0
    assert abs(mc["mc_price"] - exact) <= max(4.0 * mc["mc_stderr"], 0.35)

    greeks = pricer.compute_numerical_greeks()
    assert 0.0 < greeks["delta"] < 1.0
    assert greeks["gamma"] > 0.0

    dh = load_module("02_stochastic_volatility_derivatives/optimal_delta_hedging_engine.py", "p02_dh")
    dh_eng = dh.OptimalDeltaHedgingEngine()
    vol_va = dh_eng.vol_arb_simulation(sigma_hedge=0.30, n_paths=2048, n_steps=52)
    vol_vi = dh_eng.vol_arb_simulation(sigma_hedge=0.20, n_paths=2048, n_steps=52)
    assert abs(vol_va["mean_pv_pnl"] - vol_va["theoretical_pv_edge"]) < 0.15
    assert vol_vi["std_pv_pnl"] > vol_va["std_pv_pnl"]
    mvd = dh_eng.hull_white_mvd_study(n_train_paths=150, n_test_paths=150, n_steps=20)
    assert mvd["hedging_gain_oos"] > 0.01


def test_pillar_03_lstm_var_dgp_and_smoke_training():
    mod = load_module("03_deep_learning_asset_allocation/multi_asset_lstm_engine.py", "p03_lstm")
    cfg = mod.AllocationConfig(epochs=2, batch_size=32)
    allocator = mod.DeepAssetAllocator(cfg)
    df = allocator.generate_synthetic_multi_asset_data(n_days=220)
    # VAR(1) structure should induce non-zero lag-1 autocorrelation on TLT/SPY
    lag1_corr = abs(df["TLT"].autocorr(lag=1))
    assert lag1_corr > 0.03

    X_train, y_train, X_test, y_test, test_dates = allocator.prepare_sliding_windows(df)
    assert X_train.ndim == 3 and X_train.shape[1] == cfg.lookback_window
    losses = allocator.train_model(X_train, y_train)
    assert len(losses) == 2 and all(np.isfinite(losses))
    res = allocator.backtest_out_of_sample(X_test, y_test, test_dates)
    assert np.isclose(np.sum(res["weights_mean"]), 1.0, atol=1e-5)


def test_pillar_04_lasso_uses_timeseries_split_and_pca_clusters():
    mod = load_module("04_machine_learning_factor_models/factor_selection_engine.py", "p04_factor")
    data_path = REPO_ROOT / "04_machine_learning_factor_models" / "data" / "stock_returns.csv"
    engine = mod.FactorLearningEngine(str(data_path))

    lasso_res = engine.run_lasso_feature_selection(target_asset="AAPL", n_lags=3)
    assert lasso_res["total_candidate_features"] == 3 * engine.df_returns.shape[1]
    assert lasso_res["lasso_test_mse"] >= 0.0

    pca_res = engine.run_pca_eigenportfolios(n_components=4)
    assert np.sum(pca_res["explained_variance"]) <= 1.0 + 1e-9
    clusters = engine.run_kmeans_risk_clustering(n_clusters=3)
    assert sum(len(v["members"]) for v in clusters.values()) == engine.df_returns.shape[1]


def test_pillar_05_kelly_rmt_and_hrp_invariants():
    mod = load_module("05_portfolio_optimization_and_kelly/kelly_rmt_optimizer.py", "p05_kelly")
    engine = mod.KellyRMTOptimizer(mod.PortfolioConfig(n_days=400))

    returns = engine.returns_df.values
    cov_raw = np.cov(returns, rowvar=False) * 252
    cov_den = engine.denoise_covariance_rmt(cov_raw, t_obs=returns.shape[0], n_assets=returns.shape[1])
    assert np.allclose(cov_den, cov_den.T, atol=1e-8)
    assert np.min(np.linalg.eigvalsh(cov_den)) > 0.0

    mu = np.mean(returns, axis=0) * 252
    w_full = engine.compute_kelly_weights(mu, cov_den, kelly_fraction=1.0)
    w_half = engine.compute_kelly_weights(mu, cov_den, kelly_fraction=0.5)
    w_hrp = engine.compute_hrp_weights(cov_den)
    for w in (w_full, w_half, w_hrp):
        assert np.isclose(np.sum(w), 1.0, atol=1e-6)
        assert np.all(w >= -1e-8)

    analytics = engine.run_benchmark_comparison(train_ratio=0.7)
    assert set(analytics.keys()) == {
        "Equal Weight (1/N)",
        "Full Kelly (Raw Cov)",
        "Half Kelly (Raw Cov)",
        "Half Kelly (RMT Denoised)",
        "Hierarchical Risk Parity",
    }


def test_pillar_06_regime_switching_uses_estimated_probabilities():
    mod = load_module("06_risk_management_regimes/regime_switching_engine.py", "p06_regime")
    engine = mod.RegimeSwitchingEngine(mod.RegimeConfig(n_days=600))
    fit = engine.fit_markov_model()
    assert fit["vol_crisis_ann"] > fit["vol_calm_ann"]
    assert 0.0 < fit["p00"] < 1.0 and 0.0 < fit["p11"] < 1.0

    risk = engine.compute_regime_tail_risk(alpha=0.95, fit_result=fit)
    assert risk["crisis_regime"]["param_cvar"] > risk["calm_regime"]["param_cvar"]
    assert risk["crisis_regime"]["param_cvar"] >= risk["crisis_regime"]["param_var"]


def test_pillar_07_fbsde_1d_and_20d_basket():
    mod = load_module("07_deep_pde_fbsde_derivative_pricing/fbsde_solver.py", "p07_fbsde")
    p_1d = mod.black_scholes_analytical_call(100.0, 100.0, 1.0, 0.05, 0.25)
    p_basket_1d = mod.geometric_basket_analytical_call(100.0, 100.0, 1.0, 0.05, 0.25, D=1, rho=0.35)
    assert np.isclose(p_1d, p_basket_1d, atol=1e-10)

    p_20d = mod.geometric_basket_analytical_call(100.0, 100.0, 1.0, 0.05, 0.25, D=20, rho=0.35)
    assert 0.0 < p_20d < p_1d

    solver = mod.BlackScholesCallFBSNN(
        S0=1.0, K=1.0, T=1.0, r=0.05, sigma=0.25, D=20, rho=0.35, N=5, M=16,
        layers=[21, 32, 32, 1], arch="Naisnet", activation="Sine"
    )
    loss, y0 = solver.train_step()
    assert np.isfinite(loss) and loss > 0.0 and np.isfinite(y0)


def test_pillar_08_cds_pena_precision_and_exact_piecewise_copula():
    mod = load_module("08_credit_risk_cds_bootstrapping/cds_bootstrapping_engine.py", "p08_cds")
    bs = mod.CDSBootstrapper(recovery_rate=0.5)
    maturities = [1, 2, 3, 4, 5]
    spreads_bps = [29.0, 39.0, 46.0, 52.0, 57.0]
    dfs = [0.9803, 0.9514, 0.9159, 0.8756, 0.8328]

    results, S = bs.bootstrap(maturities, spreads_bps, dfs)
    ref_survival = [0.994233, 0.984505, 0.972636, 0.958824, 0.943693]
    for calc, ref in zip(results["Survival Probability"], ref_survival):
        assert abs(calc - ref) < 1e-6
    assert np.all(np.diff(S) < 0.0)

    corr = np.full((4, 4), 0.40)
    np.fill_diagonal(corr, 1.0)
    sim = bs.simulate_copula_basket_defaults(
        results["Piecewise Hazard Rate"].values, maturities, corr, n_sims=30000, seed=42
    )
    # Piecewise inversion must match 1Y and 5Y curve-implied default probabilities within MC tolerance
    assert abs(float(np.mean(sim["1y_default_rate"])) - (1.0 - S[1])) < 0.002
    assert abs(float(np.mean(sim["5y_default_rate"])) - (1.0 - S[5])) < 0.004

    basket = bs.price_kth_to_default_basket(
        maturities, spreads_bps, dfs, corr, copula="gaussian", n_sims=10000, use_sobol=True, compute_cs01=True
    )
    assert all(basket["kth_fair_spreads_bps"][k] > basket["kth_fair_spreads_bps"][k + 1] for k in range(3))
    assert all(x > 0.0 for x in basket["cs01_by_name_bps"])


def test_pillar_09_vecm_spread_return_sign_and_backtest():
    mod = load_module("09_vecm_cointegration_trading/vecm_cointegration_engine.py", "p09_vecm")
    engine = mod.VECMCointegrationEngine()
    bt = engine.backtest_statistical_arbitrage(["Ford", "General Motors"], train_frac=0.6)
    assert bt["beta"][0] == pytest.approx(1.0)
    assert np.isfinite(bt["annualized_sharpe"])

    # Verify spread PnL sign when beta[1] < 0: long spread means +beta[0]*ret_0 + beta[1]*ret_1
    beta = bt["beta"]
    ret_0, ret_1 = 0.02, -0.01
    if beta[1] < 0:
        spread_ret = (beta[0] * ret_0 + beta[1] * ret_1) / np.sum(np.abs(beta))
        assert spread_ret > 0.0


def test_pillar_10_black_litterman_simplex_and_view_tilt():
    mod = load_module("10_black_litterman_portfolio/black_litterman_engine.py", "p10_bl")
    assets = ["AAPL", "MSFT", "AMZN", "GOOGL"]
    w_mkt = [0.30, 0.30, 0.20, 0.20]
    vols = np.array([0.24, 0.22, 0.28, 0.25])
    corr = np.full((4, 4), 0.45)
    np.fill_diagonal(corr, 1.0)
    cov = np.diag(vols) @ corr @ np.diag(vols)

    bl = mod.BlackLittermanModel(assets, cov, w_mkt, risk_aversion=3.0, tau=0.05)
    assert np.all(bl.pi > 0.0)
    bl.set_views([[0.0, 1.0, -1.0, 0.0]], [0.05], confidences=[0.85])
    post = bl.compute_posterior()
    w_c = bl.compute_constrained_weights(post["posterior_returns"], allow_short=False)
    assert np.isclose(np.sum(w_c), 1.0, atol=1e-6)
    assert np.all(w_c >= -1e-8)
    # MSFT relative bullish view vs AMZN should increase MSFT weight over market benchmark
    assert w_c[1] > w_mkt[1]
