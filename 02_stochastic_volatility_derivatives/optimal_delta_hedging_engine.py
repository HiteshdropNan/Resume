"""
Optimal Delta Hedging, Sobol QMC & Volatility Arbitrage Engine (CQF DH)
=======================================================================
Pairs a decoupled Pure C++20 / nanobind core (Gray-code Sobol QMC + Brownian Bridge,
Milstein/Jump discretizations, Realized vs. Implied Vol-Arb Gamma PnL attribution,
and Hull-White 2017 Minimum Variance Delta) with automatic pure-Python fallback.
"""

import heapq
import time
from dataclasses import dataclass
import numpy as np
from scipy.stats import norm

try:
    import quant_cpp as _quant_cpp
except ImportError:  # pragma: no cover - optional C++20 nanobind accelerator
    _quant_cpp = None


@dataclass
class VolArbParameters:
    S0: float = 100.0
    K: float = 100.0
    r: float = 0.04
    T: float = 0.5
    sigma_implied: float = 0.20
    sigma_realized: float = 0.30
    sigma_hedge: float = 0.20
    jump_lambda: float = 0.0
    jump_mean: float = -0.05
    jump_vol: float = 0.12
    option_type: str = "call"


def _bsm_price_delta_gamma(S: np.ndarray | float, K: float, r: float, T: float, sigma: float, is_call: bool):
    sqrt_t = np.sqrt(max(T, 1e-8))
    vol_sqrt = sigma * sqrt_t
    d1 = (np.log(np.asarray(S) / K) + (r + 0.5 * sigma * sigma) * T) / vol_sqrt
    d2 = d1 - vol_sqrt
    df = np.exp(-r * T)
    pdf_d1 = norm.pdf(d1)
    gamma = pdf_d1 / (np.asarray(S) * vol_sqrt)
    if is_call:
        delta = norm.cdf(d1)
        price = np.asarray(S) * delta - K * df * norm.cdf(d2)
    else:
        delta = norm.cdf(d1) - 1.0
        price = K * df * norm.cdf(-d2) - np.asarray(S) * norm.cdf(-d1)
    return price, delta, gamma


def _brownian_bridge_normals(std_normals: np.ndarray, total_time: float) -> np.ndarray:
    """Map Sobol/independent standard normals to unit Brownian step normals via dyadic bridge."""
    n_paths, n_steps = std_normals.shape
    dt = total_time / float(n_steps)
    sqrt_dt = np.sqrt(dt)
    path = np.zeros((n_paths, n_steps + 1), dtype=np.float64)
    path[:, n_steps] = np.sqrt(total_time) * std_normals[:, 0]
    if n_steps > 1:
        # Match C++ std::priority_queue<Interval>: largest length first, ties broken by smallest lo.
        pq = [(-n_steps, 0, n_steps)]
        coord = 1
        while pq:
            _, lo, hi = heapq.heappop(pq)
            if hi - lo <= 1:
                continue
            mid = lo + (hi - lo) // 2
            dt_lr = (hi - lo) * dt
            dt_l = (mid - lo) * dt
            dt_r = (hi - mid) * dt
            path[:, mid] = (
                (dt_r / dt_lr) * path[:, lo]
                + (dt_l / dt_lr) * path[:, hi]
                + np.sqrt((dt_l * dt_r) / dt_lr) * std_normals[:, coord]
            )
            coord += 1
            if mid - lo > 1:
                heapq.heappush(pq, (-(mid - lo), lo, mid))
            if hi - mid > 1:
                heapq.heappush(pq, (-(hi - mid), mid, hi))
    return np.diff(path, axis=1) / sqrt_dt


class OptimalDeltaHedgingEngine:
    """Volatility Arbitrage (Va vs. Vi) and Hull-White (2017) MVD hedging engine."""

    def __init__(self, params: VolArbParameters | None = None):
        self.p = params or VolArbParameters()

    def _use_cpp_backend(self, backend: str) -> bool:
        if backend not in ("auto", "cpp", "python"):
            raise ValueError(f"Unsupported backend '{backend}'; expected 'auto', 'cpp', or 'python'.")
        if backend == "cpp":
            if _quant_cpp is None:
                raise RuntimeError("quant_cpp C++20 extension is not installed or importable.")
            return True
        if backend == "python":
            return False
        return _quant_cpp is not None

    def vol_arb_simulation(
        self,
        sigma_hedge: float | None = None,
        n_paths: int = 25000,
        n_steps: int = 52,
        seed: int = 42,
        *,
        scheme: str = "milstein",
        use_sobol_bridge: bool = True,
        backend: str = "auto",
    ) -> dict:
        """Simulate dynamic delta replication of an option bought at Vi while Va materializes."""
        p = self.p
        hedge_vol = p.sigma_hedge if sigma_hedge is None else float(sigma_hedge)
        scheme_key = scheme.lower()
        if scheme_key not in ("euler", "milstein", "merton_jump"):
            raise ValueError(f"Unsupported scheme '{scheme}'.")

        if self._use_cpp_backend(backend):
            vp = _quant_cpp.VolArbHedgeParams()
            vp.S0 = p.S0
            vp.K = p.K
            vp.r = p.r
            vp.T = p.T
            vp.sigma_implied = p.sigma_implied
            vp.sigma_realized = p.sigma_realized
            vp.sigma_hedge = hedge_vol
            vp.jump_lambda = p.jump_lambda
            vp.jump_mean = p.jump_mean
            vp.jump_vol = p.jump_vol
            vp.option_type = (
                _quant_cpp.OptionType.Call if p.option_type.lower() == "call" else _quant_cpp.OptionType.Put
            )
            scheme_map = {
                "euler": _quant_cpp.DiscretizationScheme.Euler,
                "milstein": _quant_cpp.DiscretizationScheme.Milstein,
                "merton_jump": _quant_cpp.DiscretizationScheme.MertonJump,
            }
            res = _quant_cpp.simulate_vol_arb_hedging(
                vp,
                n_paths=int(n_paths),
                n_steps=int(n_steps),
                seed=int(seed),
                n_threads=0,
                scheme=scheme_map[scheme_key],
                use_sobol_bridge=bool(use_sobol_bridge and scheme_key != "merton_jump"),
            )
            return {
                "mean_pv_pnl": float(res.mean_pv_pnl),
                "std_pv_pnl": float(res.std_pv_pnl),
                "mean_gamma_explained_pnl": float(res.mean_gamma_explained_pnl),
                "theoretical_pv_edge": float(res.theoretical_pv_edge),
                "elapsed_ms": float(res.elapsed_ms),
                "n_paths": int(res.n_paths),
                "backend": "cpp",
            }

        # Pure-Python vectorized reference fallback
        t0 = time.perf_counter()
        is_call = p.option_type.lower() == "call"
        v_imp, _, _ = _bsm_price_delta_gamma(p.S0, p.K, p.r, p.T, p.sigma_implied, is_call)
        v_real, _, _ = _bsm_price_delta_gamma(p.S0, p.K, p.r, p.T, p.sigma_realized, is_call)

        dt = p.T / n_steps
        sqrt_dt = np.sqrt(dt)
        exp_r_dt = np.exp(p.r * dt)
        disc_T = np.exp(-p.r * p.T)

        rng = np.random.default_rng(seed)
        if use_sobol_bridge and scheme_key != "merton_jump":
            from scipy.stats import qmc

            sobol = qmc.Sobol(d=n_steps, scramble=False)
            _ = sobol.random(1)  # Skip zero origin
            u = np.clip(sobol.random(n_paths), 1e-12, 1.0 - 1e-12)
            Z = _brownian_bridge_normals(norm.ppf(u), p.T)
        else:
            Z = rng.standard_normal((n_paths, n_steps))

        S = np.full(n_paths, p.S0, dtype=np.float64)
        cash = np.full(n_paths, -float(v_imp), dtype=np.float64)
        shares = np.zeros(n_paths, dtype=np.float64)
        gamma_pv = np.zeros(n_paths, dtype=np.float64)
        jump_comp = p.jump_lambda * (np.exp(p.jump_mean + 0.5 * (p.jump_vol**2)) - 1.0)

        for step in range(n_steps):
            t_rem = max(p.T - step * dt, 1e-6)
            _, delta, gamma = _bsm_price_delta_gamma(S, p.K, p.r, t_rem, hedge_vol, is_call)
            target_shares = -delta
            cash -= (target_shares - shares) * S
            shares = target_shares

            dw = sqrt_dt * Z[:, step]
            if scheme_key == "euler":
                S_next = np.maximum(1e-8, S * (1.0 + p.r * dt + p.sigma_realized * dw))
            elif scheme_key == "milstein":
                S_next = np.maximum(
                    1e-8,
                    S * (1.0 + p.r * dt + p.sigma_realized * dw + 0.5 * (p.sigma_realized ** 2) * (dw ** 2 - dt)),
                )
            else:
                n_jumps = rng.poisson(p.jump_lambda * dt, size=n_paths)
                jump_mult = np.ones(n_paths, dtype=np.float64)
                for idx in np.flatnonzero(n_jumps > 0):
                    draws = rng.normal(p.jump_mean, p.jump_vol, size=int(n_jumps[idx]))
                    jump_mult[idx] = np.exp(np.sum(draws))
                drift = (p.r - jump_comp - 0.5 * (p.sigma_realized**2)) * dt
                S_next = np.maximum(1e-8, S * np.exp(drift + p.sigma_realized * dw) * jump_mult)
            ret = (S_next - S) / S
            gamma_pv += np.exp(-p.r * (step + 1) * dt) * 0.5 * gamma * (S ** 2) * (ret ** 2 - hedge_vol ** 2 * dt)
            cash *= exp_r_dt
            S = S_next

        payoff = np.maximum(S - p.K, 0.0) if is_call else np.maximum(p.K - S, 0.0)
        pv_pnl = disc_T * (payoff + shares * S + cash)
        return {
            "mean_pv_pnl": float(np.mean(pv_pnl)),
            "std_pv_pnl": float(np.std(pv_pnl)),
            "mean_gamma_explained_pnl": float(np.mean(gamma_pv)),
            "theoretical_pv_edge": float(v_real - v_imp),
            "elapsed_ms": (time.perf_counter() - t0) * 1e3,
            "n_paths": int(n_paths),
            "backend": "python",
        }

    def hull_white_mvd_study(
        self,
        *,
        rho: float = -0.65,
        sigma_v: float = 0.40,
        n_train_paths: int = 400,
        n_test_paths: int = 400,
        n_steps: int = 26,
        seed: int = 42,
        backend: str = "auto",
    ) -> dict:
        """Fit Hull-White (2017) MVD parameters (a, b, c) and evaluate OOS variance reduction."""
        if self._use_cpp_backend(backend):
            hp = _quant_cpp.HestonParams()
            hp.S0 = self.p.S0
            hp.K = self.p.K
            hp.r = self.p.r
            hp.T = self.p.T
            hp.v0 = 0.04
            hp.kappa = 2.0
            hp.theta = 0.04
            hp.sigma_v = float(sigma_v)
            hp.rho = float(rho)
            res = _quant_cpp.run_hull_white_mvd_experiment(
                hp,
                n_train_paths=int(n_train_paths),
                n_test_paths=int(n_test_paths),
                n_steps=int(n_steps),
                seed=int(seed),
                n_threads=0,
                option_type=(
                    _quant_cpp.OptionType.Call if self.p.option_type.lower() == "call" else _quant_cpp.OptionType.Put
                ),
            )
            return {
                "a": float(res.a),
                "b": float(res.b),
                "c": float(res.c),
                "bs_sse_oos": float(res.bs_sse_oos),
                "mv_sse_oos": float(res.mv_sse_oos),
                "hedging_gain_oos": float(res.hedging_gain_oos),
                "bucket_centers": list(res.bucket_centers),
                "bucket_gain_oos": list(res.bucket_gain_oos),
                "elapsed_ms": float(res.elapsed_ms),
                "n_train_obs": int(res.n_train_obs),
                "n_test_obs": int(res.n_test_obs),
                "backend": "cpp",
            }

        # Pure-Python fallback
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        dt = self.p.T / n_steps
        sqrt_dt = np.sqrt(dt)
        rho_comp = np.sqrt(max(0.0, 1.0 - rho * rho))
        moneyness = np.array([0.78, 0.86, 0.93, 1.00, 1.07, 1.15, 1.24])
        expiries = np.array([0.15, 0.35, 0.65, 1.00])
        is_call = self.p.option_type.lower() == "call"

        def _collect(n_p: int, run_rng):
            Xs, ys, abs_d = [], [], []
            S = np.full(n_p, self.p.S0)
            v = np.full(n_p, 0.04)
            Ks = self.p.S0 * moneyness
            for _ in range(n_steps - 1):
                z1 = run_rng.standard_normal(n_p)
                z2 = rho * z1 + rho_comp * run_rng.standard_normal(n_p)
                v_c = np.maximum(v, 1e-6)
                v_sq = np.sqrt(v_c)
                S_next = S * np.exp((self.p.r - 0.5 * v_c) * dt + v_sq * sqrt_dt * z1)
                v_next = np.maximum(1e-6, v + 2.0 * (0.04 - v_c) * dt + sigma_v * v_sq * sqrt_dt * z2)
                dS = S_next - S
                for rem_T in expiries:
                    rem_next = max(rem_T - dt, 1e-4)
                    sqrt_T = np.sqrt(rem_T)
                    for K in Ks:
                        atm_c = np.sqrt(np.maximum(v_c, 1e-4))
                        lm_c = np.log(np.maximum(K / S, 1e-4))
                        iv_c = np.clip(atm_c + (0.25 * rho * sigma_v / np.maximum(atm_c, 0.05)) * lm_c + 0.02 * lm_c**2, 0.03, 2.0)
                        d1 = (np.log(S / K) + (self.p.r + 0.5 * iv_c**2) * rem_T) / (iv_c * sqrt_T)
                        d2 = d1 - iv_c * sqrt_T
                        delta = norm.cdf(d1) if is_call else (norm.cdf(d1) - 1.0)
                        vega = S * norm.pdf(d1) * sqrt_T
                        px_c = (S * delta - K * np.exp(-self.p.r * rem_T) * norm.cdf(d2)) if is_call else (K * np.exp(-self.p.r * rem_T) * norm.cdf(-d2) - S * norm.cdf(-d1))

                        atm_n = np.sqrt(np.maximum(v_next, 1e-4))
                        lm_n = np.log(np.maximum(K / S_next, 1e-4))
                        iv_n = np.clip(atm_n + (0.25 * rho * sigma_v / np.maximum(atm_n, 0.05)) * lm_n + 0.02 * lm_n**2, 0.03, 2.0)
                        d1n = (np.log(S_next / K) + (self.p.r + 0.5 * iv_n**2) * rem_next) / (iv_n * np.sqrt(rem_next))
                        d2n = d1n - iv_n * np.sqrt(rem_next)
                        px_n = (S_next * norm.cdf(d1n) - K * np.exp(-self.p.r * rem_next) * norm.cdf(d2n)) if is_call else (K * np.exp(-self.p.r * rem_next) * norm.cdf(-d2n) - S_next * norm.cdf(-d1n))

                        keep = (np.abs(delta) >= 0.05) & (np.abs(delta) <= 0.95)
                        if np.any(keep):
                            g_sc = (vega[keep] * dS[keep]) / (S[keep] * sqrt_T)
                            dk = delta[keep]
                            Xs.append(np.column_stack([g_sc, g_sc * dk, g_sc * dk**2]))
                            ys.append((px_n[keep] - px_c[keep]) - dk * dS[keep])
                            abs_d.append(np.abs(dk))
                S, v = S_next, v_next
            return np.vstack(Xs), np.concatenate(ys), np.concatenate(abs_d)

        X_tr, y_tr, _ = _collect(n_train_paths, rng)
        beta = np.linalg.solve(X_tr.T @ X_tr + 1e-10 * np.eye(3), X_tr.T @ y_tr)
        X_te, y_te, d_te = _collect(n_test_paths, np.random.default_rng(seed ^ 0x517CC1B7))
        mv_err = y_te - X_te @ beta
        bs_sse = float(np.sum(y_te**2))
        mv_sse = float(np.sum(mv_err**2))

        centers = [0.1 * (i + 1) for i in range(9)]
        bkt_gains = []
        bkts = np.clip(np.floor(d_te * 10.0 - 0.5).astype(int), 0, 8)
        for bi in range(9):
            m = bkts == bi
            if np.any(m):
                b_bs = float(np.sum(y_te[m] ** 2))
                b_mv = float(np.sum(mv_err[m] ** 2))
                bkt_gains.append(1.0 - b_mv / b_bs if b_bs > 1e-18 else 0.0)
            else:
                bkt_gains.append(0.0)

        return {
            "a": float(beta[0]),
            "b": float(beta[1]),
            "c": float(beta[2]),
            "bs_sse_oos": bs_sse,
            "mv_sse_oos": mv_sse,
            "hedging_gain_oos": 1.0 - mv_sse / max(bs_sse, 1e-18),
            "bucket_centers": centers,
            "bucket_gain_oos": bkt_gains,
            "elapsed_ms": (time.perf_counter() - t0) * 1e3,
            "n_train_obs": int(len(y_tr)),
            "n_test_obs": int(len(y_te)),
            "backend": "python",
        }


def main():
    print("=" * 78)
    print("Optimal Delta Hedging, Sobol QMC & Volatility Arbitrage Engine (CQF DH)")
    print("=" * 78)
    eng = OptimalDeltaHedgingEngine()
    res_va = eng.vol_arb_simulation(sigma_hedge=0.30, n_paths=25000, n_steps=52, use_sobol_bridge=True)
    res_vi = eng.vol_arb_simulation(sigma_hedge=0.20, n_paths=25000, n_steps=52, use_sobol_bridge=True)
    print(f"1. Vol-Arb Hedging (Va=30% vs Vi=20%, 25k x 52 Sobol Milstein) [{res_va['backend']}]:")
    print(f"   Hedging @ Va: Mean PV = ${res_va['mean_pv_pnl']:.3f} (Theory=${res_va['theoretical_pv_edge']:.3f}) | Std = ${res_va['std_pv_pnl']:.3f} ({res_va['elapsed_ms']:.2f} ms)")
    print(f"   Hedging @ Vi: Mean PV = ${res_vi['mean_pv_pnl']:.3f} (Gamma Expl=${res_vi['mean_gamma_explained_pnl']:.3f}) | Std = ${res_vi['std_pv_pnl']:.3f} ({res_vi['elapsed_ms']:.2f} ms)")
    print("-" * 78)

    mvd = eng.hull_white_mvd_study()
    print(f"2. Hull-White (2017) MVD Out-of-Sample Variance Reduction [{mvd['backend']}]:")
    print(f"   Train/Test Obs: {mvd['n_train_obs']:,} / {mvd['n_test_obs']:,} | Fit Time: {mvd['elapsed_ms']:.2f} ms")
    print(f"   Quadratic Skew Params: a={mvd['a']:.3f}, b={mvd['b']:.3f}, c={mvd['c']:.3f}")
    print(f"   Overall OOS Hedging Gain vs. BS Delta: {mvd['hedging_gain_oos'] * 100:.2f}%")
    print("   Bucket Gains (|Delta| 0.1..0.9):", [f"{g * 100:.1f}%" for g in mvd["bucket_gain_oos"]])
    print("=" * 78)


if __name__ == "__main__":
    main()
