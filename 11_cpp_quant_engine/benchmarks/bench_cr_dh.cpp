#include "quant_cpp/credit/cds_copula.hpp"
#include "quant_cpp/mc/optimal_hedging.hpp"

#include <iomanip>
#include <iostream>
#include <vector>

using namespace quant_cpp::mc;
using namespace quant_cpp::credit;

int main() {
    std::cout << std::fixed << std::setprecision(2);
    std::cout << "=== DH: Optimal Hedging, Sobol QMC & Hull-White MVD Benchmark ===\n";

    VolArbHedgeParams p_va{
        .S0 = 100.0, .K = 100.0, .r = 0.04, .T = 0.5,
        .sigma_implied = 0.20, .sigma_realized = 0.30, .sigma_hedge = 0.30,
    };
    const auto r_va = simulate_vol_arb_hedging(
        p_va, 25'000, 52, 42, 0, DiscretizationScheme::Milstein, true
    );
    VolArbHedgeParams p_vi = p_va;
    p_vi.sigma_hedge = 0.20;
    const auto r_vi = simulate_vol_arb_hedging(
        p_vi, 25'000, 52, 42, 0, DiscretizationScheme::Milstein, true
    );
    std::cout << "Vol-Arb Hedge @ Va (25k x 52 Sobol Milstein) : " << r_va.elapsed_ms
              << " ms | Mean PV=$" << r_va.mean_pv_pnl << " (Edge=$" << r_va.theoretical_pv_edge
              << ") | Std=$" << r_va.std_pv_pnl << "\n";
    std::cout << "Vol-Arb Hedge @ Vi (25k x 52 Sobol Milstein) : " << r_vi.elapsed_ms
              << " ms | Mean PV=$" << r_vi.mean_pv_pnl << " | Std=$" << r_vi.std_pv_pnl << "\n";

    HestonParams dyn{
        .S0 = 100.0, .K = 100.0, .r = 0.04, .T = 0.5,
        .v0 = 0.04, .kappa = 2.0, .theta = 0.04, .sigma_v = 0.40, .rho = -0.65,
    };
    const auto mvd = run_hull_white_mvd_experiment(dyn, 500, 500, 26, 42, 0, OptionType::Call);
    std::cout << "Hull-White MVD Calibration + OOS (" << mvd.n_train_obs << " train / "
              << mvd.n_test_obs << " test obs): " << mvd.elapsed_ms
              << " ms | Gain=" << (mvd.hedging_gain_oos * 100.0)
              << "% | (a,b,c)=(" << mvd.a << ", " << mvd.b << ", " << mvd.c << ")\n";

    std::cout << "\n=== CR: 5-Name Basket CDS Gaussian vs. Student-t Copula (50,000 sims) ===\n";
    CdsCurveSpec base{
        .maturities = {1.0, 2.0, 3.0, 4.0, 5.0},
        .spreads_bps = {29.0, 39.0, 46.0, 52.0, 57.0},
        .discount_factors = {0.9803, 0.9514, 0.9159, 0.8756, 0.8328},
        .recovery_rate = 0.5,
    };
    std::vector<CdsCurveSpec> curves(5, base);
    curves[0].spreads_bps = {55.0, 70.0, 82.0, 92.0, 100.0};
    curves[4].spreads_bps = {18.0, 24.0, 28.0, 32.0, 35.0};

    std::vector<double> corr(25, 0.35);
    for (std::size_t i = 0; i < 5; ++i) corr[i * 5 + i] = 1.0;

    BasketCdsConfig cfg{
        .name_curves = curves,
        .corr_matrix_flat = corr,
        .maturity_years = 5.0,
        .payment_freq_years = 0.25,
        .copula = CopulaType::Gaussian,
    };
    const auto g_res = price_basket_cds_mc(cfg, 50'000, 42, 0, true, true);
    cfg.copula = CopulaType::StudentT;
    cfg.t_df = 5.0;
    const auto t_res = price_basket_cds_mc(cfg, 50'000, 42, 0, true, true);

    std::cout << "Gaussian Copula (+5 CS01 sweeps): " << g_res.elapsed_ms
              << " ms | 1st..5th (bps):";
    for (double s : g_res.kth_fair_spreads_bps) std::cout << " " << s;
    std::cout << "\nStudent-t (df=5) (+5 CS01 sweeps): " << t_res.elapsed_ms
              << " ms | 1st..5th (bps):";
    for (double s : t_res.kth_fair_spreads_bps) std::cout << " " << s;
    std::cout << "\n";
    return 0;
}
