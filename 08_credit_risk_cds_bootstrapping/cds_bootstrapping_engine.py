#!/usr/bin/env python
"""
Credit Risk & CDS Hazard Rate Bootstrapping Engine.
Implements the ISDA Standard Model for extracting default probabilities
and piecewise-constant hazard rate term structures from market CDS par spreads.
Includes Gaussian Copula simulation for correlated multi-name credit baskets.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

try:
    import quant_cpp as _quant_cpp
except ImportError:  # pragma: no cover - optional C++20 nanobind accelerator
    _quant_cpp = None


class CDSBootstrapper:
    """
    Bootstraps survival probabilities S(t) and piecewise hazard rates lambda(t)
    from market Credit Default Swap (CDS) par spreads.
    """
    def __init__(self, recovery_rate=0.5):
        self.R = recovery_rate  # Recovery rate (typically 40% for senior unsecured, 50% for sovereign)
        self.loss_given_default = 1.0 - recovery_rate

    def bootstrap(self, maturities, spreads_bps, discount_factors):
        """
        Calculates implied survival probabilities S(t) iteratively:
          Premium Leg = Protection Leg
        
        Parameters:
          maturities: array-like of maturities in years [1, 2, 3, ...]
          spreads_bps: array-like of CDS par spreads in basis points [29, 39, ...]
          discount_factors: array-like of risk-free discount factors D(0, t)

        Returns:
          DataFrame containing bootstrapped survival probabilities,
          cumulative default probabilities, and piecewise hazard rates.
        """
        maturities = np.array(maturities, dtype=float)
        spreads = np.array(spreads_bps, dtype=float) * 1e-4  # Convert bps to decimal
        dfs = np.array(discount_factors, dtype=float)
        N = len(maturities)

        S = np.zeros(N + 1)
        S[0] = 1.0  # At t=0, survival probability is 100%

        dt = np.diff(np.insert(maturities, 0, 0.0))

        # Year 1 bootstrap
        S[1] = (self.loss_given_default * dfs[0]) / (
            self.loss_given_default * dfs[0] + spreads[0] * dt[0] * dfs[0]
        )

        # Iterative bootstrap for Year 2 to N
        for n in range(1, N):
            s_n = spreads[n]
            # Accumulate prior protection and premium legs
            accrued = 0.0
            for i in range(n):
                prot_i = self.loss_given_default * dfs[i] * (S[i] - S[i + 1])
                prem_i = s_n * dt[i] * dfs[i] * S[i + 1]
                accrued += (prot_i - prem_i)

            denom = (self.loss_given_default * dfs[n]) + (s_n * dt[n] * dfs[n])
            numer = (self.loss_given_default * dfs[n] * S[n]) + accrued
            S[n + 1] = numer / denom

        # Calculate piecewise constant hazard rates: lambda_i = -ln(S_i / S_{i-1}) / dt_i
        hazard_rates = np.zeros(N)
        for i in range(N):
            hazard_rates[i] = -np.log(S[i + 1] / S[i]) / dt[i]

        cum_default_probs = 1.0 - S[1:]

        results = pd.DataFrame({
            "Maturity (Years)": maturities,
            "Spread (bps)": spreads_bps,
            "Discount Factor": dfs,
            "Survival Probability": S[1:],
            "Cumulative Default Prob": cum_default_probs,
            "Piecewise Hazard Rate": hazard_rates,
            "Hazard Rate (bps)": hazard_rates * 10000
        })

        return results, S

    def price_cds(self, spread_bps, maturity_idx, S, dfs, dt=1.0):
        """Computes the mark-to-market NPV of a CDS position given survival curve."""
        s = spread_bps * 1e-4
        prem_leg = sum(s * dt * dfs[i] * S[i + 1] for i in range(maturity_idx))
        prot_leg = sum(self.loss_given_default * dfs[i] * (S[i] - S[i + 1]) for i in range(maturity_idx))
        return prot_leg - prem_leg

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

    def simulate_copula_basket_defaults(
        self,
        hazard_rates,
        maturities,
        corr_matrix,
        n_sims: int = 50000,
        seed: int = 42,
        *,
        copula: str = "gaussian",
        df: float = 5.0,
        use_sobol: bool = False,
        backend: str = "auto",
    ):
        """
        Simulates default times for a correlated multi-name credit basket using a Gaussian
        or Student-t Copula with Cholesky decomposition and exact piecewise-constant hazard
        term-structure inversion. Routes to C++20/nanobind when available.
        """
        copula_norm = copula.lower()
        if copula_norm not in ("gaussian", "t", "student_t"):
            raise ValueError(f"Unsupported copula '{copula}'; expected 'gaussian' or 't'.")

        knots = np.asarray(maturities, dtype=np.float64)
        corr = np.ascontiguousarray(corr_matrix, dtype=np.float64)
        n_names = corr.shape[0]

        lambdas_in = np.asarray(hazard_rates, dtype=np.float64)
        if lambdas_in.ndim == 1:
            lambdas_2d = np.ascontiguousarray(np.broadcast_to(lambdas_in, (n_names, len(knots))), dtype=np.float64)
        else:
            lambdas_2d = np.ascontiguousarray(lambdas_in, dtype=np.float64)

        if self._use_cpp_backend(backend):
            cpp_copula = (
                _quant_cpp.CopulaType.Gaussian
                if copula_norm == "gaussian"
                else _quant_cpp.CopulaType.StudentT
            )
            default_times = _quant_cpp.simulate_hazard_copula_batch(
                knots,
                lambdas_2d,
                corr,
                copula=cpp_copula,
                t_df=float(df),
                n_sims=int(n_sims),
                seed=int(seed),
                n_threads=0,
                use_sobol=bool(use_sobol),
            )
            used_backend = "cpp"
        else:
            from scipy.stats import chi2, norm, qmc, t as student_t

            rng = np.random.default_rng(seed)
            L = np.linalg.cholesky(corr)
            if use_sobol:
                sobol_dim = n_names + (0 if copula_norm == "gaussian" else 1)
                sobol = qmc.Sobol(d=sobol_dim, scramble=False)
                _ = sobol.random(1)
                u_qmc = np.clip(sobol.random(n_sims), 1e-12, 1.0 - 1e-12)
                Z = norm.ppf(u_qmc[:, :n_names])
                Z_corr = Z @ L.T
                if copula_norm == "gaussian":
                    U = np.clip(norm.cdf(Z_corr), 1e-12, 1.0 - 1e-12)
                else:
                    chi2_draws = chi2.ppf(u_qmc[:, n_names : n_names + 1], df=float(df)) / float(df)
                    T_corr = Z_corr / np.sqrt(chi2_draws)
                    U = np.clip(student_t.cdf(T_corr, df=float(df)), 1e-12, 1.0 - 1e-12)
            else:
                Z = rng.standard_normal((n_sims, n_names))
                Z_corr = Z @ L.T
                if copula_norm == "gaussian":
                    U = np.clip(norm.cdf(Z_corr), 1e-12, 1.0 - 1e-12)
                else:
                    chi2_draws = rng.chisquare(df, size=(n_sims, 1)) / float(df)
                    T_corr = Z_corr / np.sqrt(chi2_draws)
                    U = np.clip(student_t.cdf(T_corr, df=float(df)), 1e-12, 1.0 - 1e-12)

            dt = np.diff(np.insert(knots, 0, 0.0))
            cum_H = np.cumsum(lambdas_2d * dt[None, :], axis=1)
            H_prev = np.concatenate([np.zeros((n_names, 1)), cum_H[:, :-1]], axis=1)
            t_prev = np.insert(knots[:-1], 0, 0.0)

            E = -np.log(U)
            default_times = np.empty_like(E)
            assigned = np.zeros_like(E, dtype=bool)
            for k in range(len(knots)):
                mask = (~assigned) & (E <= cum_H[None, :, k])
                default_times[mask] = t_prev[k] + (
                    (E - H_prev[None, :, k]) / lambdas_2d[None, :, k]
                )[mask]
                assigned |= mask

            tail_mask = ~assigned
            default_times[tail_mask] = knots[-1] + (
                (E - cum_H[None, :, -1]) / lambdas_2d[None, :, -1]
            )[tail_mask]
            used_backend = "python"

        def_1y = (default_times <= 1.0).astype(float)
        def_5y = (default_times <= 5.0).astype(float)
        return {
            "default_times": default_times,
            "1y_default_rate": np.mean(def_1y, axis=0),
            "5y_default_rate": np.mean(def_5y, axis=0),
            "empirical_1y_corr": np.corrcoef(def_1y.T),
            "first_to_default_5y_prob": float(np.mean(np.min(default_times, axis=1) <= 5.0)),
            "backend": used_backend,
        }

    def price_kth_to_default_basket(
        self,
        maturities,
        name_spreads_bps,
        discount_factors,
        corr_matrix,
        *,
        maturity_years: float = 5.0,
        payment_freq_years: float = 0.25,
        copula: str = "gaussian",
        df: float = 5.0,
        n_sims: int = 50000,
        seed: int = 42,
        use_sobol: bool = True,
        compute_cs01: bool = True,
        backend: str = "auto",
    ) -> dict:
        """
        Prices 1st-through-Kth-to-default Basket CDS contracts with quarterly coupon accruals
        and optional Common-Random-Numbers (CRN) per-entity +1bp CS01 credit sensitivities.
        """
        copula_norm = copula.lower()
        if copula_norm not in ("gaussian", "t", "student_t"):
            raise ValueError(f"Unsupported copula '{copula}'; expected 'gaussian' or 't'.")

        mats = [float(x) for x in maturities]
        dfs = [float(x) for x in discount_factors]
        spreads_2d = np.asarray(name_spreads_bps, dtype=np.float64)
        corr = np.asarray(corr_matrix, dtype=np.float64)
        n_names = corr.shape[0]
        if spreads_2d.ndim == 1:
            spreads_2d = np.broadcast_to(spreads_2d, (n_names, len(mats))).copy()

        if self._use_cpp_backend(backend):
            curves = []
            for i in range(n_names):
                spec = _quant_cpp.CdsCurveSpec()
                spec.maturities = mats
                spec.spreads_bps = [float(s) for s in spreads_2d[i]]
                spec.discount_factors = dfs
                spec.recovery_rate = float(self.R)
                curves.append(spec)

            cfg = _quant_cpp.BasketCdsConfig()
            cfg.name_curves = curves
            cfg.corr_matrix_flat = corr.ravel().tolist()
            cfg.maturity_years = float(maturity_years)
            cfg.payment_freq_years = float(payment_freq_years)
            cfg.copula = (
                _quant_cpp.CopulaType.Gaussian
                if copula_norm == "gaussian"
                else _quant_cpp.CopulaType.StudentT
            )
            cfg.t_df = float(df)

            res = _quant_cpp.price_basket_cds_mc(
                cfg,
                n_sims=int(n_sims),
                seed=int(seed),
                n_threads=0,
                use_sobol=bool(use_sobol),
                compute_cs01=bool(compute_cs01),
            )
            return {
                "kth_fair_spreads_bps": list(res.kth_fair_spreads_bps),
                "kth_pv_protection": list(res.kth_pv_protection),
                "kth_pv_annuity": list(res.kth_pv_annuity),
                "cs01_by_name_bps": list(res.cs01_by_name_bps),
                "elapsed_ms": float(res.elapsed_ms),
                "threads_used": int(res.threads_used),
                "backend": "cpp",
            }

        # Pure-Python fallback
        import time

        t0 = time.perf_counter()
        lambdas = np.vstack([self.bootstrap(mats, spreads_2d[i], dfs)[0]["Piecewise Hazard Rate"].values for i in range(n_names)])
        sim = self.simulate_copula_basket_defaults(
            lambdas, mats, corr, n_sims=n_sims, seed=seed, copula=copula_norm, df=df, use_sobol=bool(use_sobol), backend="python"
        )
        taus = np.sort(sim["default_times"], axis=1)
        zero_rates = -np.log(np.asarray(dfs)) / np.asarray(mats)

        def _df(t_arr):
            r_interp = np.interp(t_arr, mats, zero_rates)
            return np.exp(-r_interp * t_arr)

        pay_dates_list = []
        t_cur = 0.0
        while t_cur + 1e-12 < maturity_years:
            t_next = min(maturity_years, t_cur + payment_freq_years)
            pay_dates_list.append(t_next)
            t_cur = t_next
        pay_dates = np.asarray(pay_dates_list, dtype=np.float64)
        prev_dates = np.insert(pay_dates[:-1], 0, 0.0)
        pay_dfs = _df(pay_dates)
        dts = pay_dates - prev_dates

        kth_spreads, kth_dl, kth_pl = [], [], []
        for k in range(n_names):
            tk = taus[:, k]
            in_hor = tk <= maturity_years
            dl = np.where(in_hor, self.loss_given_default * _df(np.minimum(tk, maturity_years)), 0.0)
            stop_t = np.minimum(tk, maturity_years)[:, None]
            full_mask = stop_t > pay_dates[None, :]
            accrual_mask = (stop_t > prev_dates[None, :]) & (stop_t <= pay_dates[None, :])
            pl = np.sum(full_mask * (dts * pay_dfs)[None, :], axis=1) + np.sum(
                accrual_mask * ((stop_t - prev_dates[None, :]) * _df(np.minimum(stop_t, maturity_years))),
                axis=1,
            )
            mean_dl, mean_pl = float(np.mean(dl)), float(np.mean(pl))
            kth_dl.append(mean_dl)
            kth_pl.append(mean_pl)
            kth_spreads.append(10000.0 * mean_dl / max(mean_pl, 1e-12))

        cs01 = []
        if compute_cs01:
            base_ftd = kth_spreads[0]
            for j in range(n_names):
                bumped = spreads_2d.copy()
                bumped[j] += 1.0
                sub = self.price_kth_to_default_basket(
                    mats, bumped, dfs, corr, maturity_years=maturity_years,
                    payment_freq_years=payment_freq_years, copula=copula_norm, df=df,
                    n_sims=n_sims, seed=seed, use_sobol=bool(use_sobol), compute_cs01=False, backend="python",
                )
                cs01.append(sub["kth_fair_spreads_bps"][0] - base_ftd)

        return {
            "kth_fair_spreads_bps": kth_spreads,
            "kth_pv_protection": kth_dl,
            "kth_pv_annuity": kth_pl,
            "cs01_by_name_bps": cs01,
            "elapsed_ms": (time.perf_counter() - t0) * 1e3,
            "threads_used": 1,
            "backend": "python",
        }


def main():
    print("=" * 75)
    print("Credit Risk & CDS Hazard Rate Bootstrapping Engine")
    print("=" * 75)

    # Benchmark CQF Peña CDS Curve
    maturities = [1, 2, 3, 4, 5]
    spreads_bps = [29.0, 39.0, 46.0, 52.0, 57.0]
    dfs = [0.9803, 0.9514, 0.9159, 0.8756, 0.8328]
    R = 0.5  # 50% recovery rate

    bootstrapper = CDSBootstrapper(recovery_rate=R)
    results, S = bootstrapper.bootstrap(maturities, spreads_bps, dfs)

    print(f"Recovery Rate: {R * 100:.1f}%\n")
    print("Bootstrapped Term Structure:")
    print(results.to_string(index=False, justify="right"))

    print("-" * 75)
    print("Benchmark Validation vs. CQF Peña Reference Table:")
    ref_survival = [0.994233, 0.984505, 0.972636, 0.958824, 0.943693]
    for i, (calc, ref) in enumerate(zip(results["Survival Probability"], ref_survival), 1):
        err = abs(calc - ref)
        print(f"  Year {i}: Implied S(t) = {calc:.6f} | Reference = {ref:.6f} | Abs Diff = {err:.8f}")

    print("-" * 75)
    print("Correlated 5-Name Credit Basket (Gaussian vs. Student-t Copula):")
    n_names = 5
    rho = 0.35
    corr_matrix = np.full((n_names, n_names), rho)
    np.fill_diagonal(corr_matrix, 1.0)
    basket_spreads = np.tile(spreads_bps, (n_names, 1))
    basket_spreads[0] = [55.0, 70.0, 82.0, 92.0, 100.0]
    basket_spreads[4] = [18.0, 24.0, 28.0, 32.0, 35.0]

    g_res = bootstrapper.price_kth_to_default_basket(
        maturities, basket_spreads, dfs, corr_matrix, copula="gaussian", n_sims=50000, use_sobol=True, compute_cs01=True
    )
    t_res = bootstrapper.price_kth_to_default_basket(
        maturities, basket_spreads, dfs, corr_matrix, copula="t", df=5.0, n_sims=50000, use_sobol=True, compute_cs01=False
    )

    print(f"  [Backend: {g_res['backend']} | Threads: {g_res['threads_used']} | Gaussian Time: {g_res['elapsed_ms']:.2f} ms]")
    ordinals = {1: "1st", 2: "2nd", 3: "3rd"}
    for k in range(n_names):
        label = ordinals.get(k + 1, f"{k + 1}th")
        print(
            f"  {label}-to-Default Fair Spread: "
            f"Gaussian = {g_res['kth_fair_spreads_bps'][k]:6.2f} bps | "
            f"Student-t(df=5) = {t_res['kth_fair_spreads_bps'][k]:6.2f} bps"
        )
    print("  Per-Entity CRN +1bp CS01 on 1st-to-Default (bps):", [round(x, 4) for x in g_res["cs01_by_name_bps"]])
    print("=" * 75)


if __name__ == "__main__":
    main()
