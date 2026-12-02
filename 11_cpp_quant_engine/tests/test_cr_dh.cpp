#include "test_assert.hpp"
#include "quant_cpp/credit/cds_copula.hpp"
#include "quant_cpp/mc/bsm.hpp"
#include "quant_cpp/mc/optimal_hedging.hpp"
#include "quant_cpp/mc/sobol.hpp"

#include <cmath>
#include <cstdlib>
#include <iostream>
#include <new>
#include <vector>

namespace {

thread_local bool g_track_allocs = false;
thread_local std::size_t g_alloc_count = 0;

}  // namespace

void* operator new(std::size_t sz) {
    if (g_track_allocs) {
        ++g_alloc_count;
    }
    if (void* ptr = std::malloc(sz)) {
        return ptr;
    }
    throw std::bad_alloc{};
}

void operator delete(void* ptr) noexcept {
    std::free(ptr);
}

void operator delete(void* ptr, std::size_t) noexcept {
    std::free(ptr);
}

using namespace quant_cpp::mc;
using namespace quant_cpp::credit;

void test_sobol_bridge_accuracy_and_zero_allocs() {
    for (double p : {1e-12, 1e-9, 1e-4, 0.025, 0.25, 0.5, 0.85, 0.9999, 1.0 - 1e-9, 1.0 - 1e-12}) {
        const double z = norm_inv_cdf(p);
        const double tail_err =
            (p <= 0.5) ? std::abs(norm_cdf(z) - p) : std::abs(norm_cdf(-z) - (1.0 - p));
        QUANT_TEST_CHECK(tail_err <= 1e-14 * std::min(p, 1.0 - p) + 1e-15);
    }

    // Verify Student-t symmetry and chi2 inverse CDF round-trip behavior including df=1 extremes
    QUANT_TEST_CHECK(std::abs(student_t_cdf(0.0, 5.0) - 0.5) < 1e-14);
    QUANT_TEST_CHECK(std::abs(student_t_cdf(-1.8, 4.0) + student_t_cdf(1.8, 4.0) - 1.0) < 1e-12);
    QUANT_TEST_CHECK(chi2_inv_cdf(0.95, 5.0) > 10.5 && chi2_inv_cdf(0.95, 5.0) < 11.5);
    const double p_low_chi = 1.0 / static_cast<double>(1ULL << 30);
    const double chi_df1 = chi2_inv_cdf(p_low_chi, 1.0);
    QUANT_TEST_CHECK(std::abs(std::erf(std::sqrt(0.5 * chi_df1)) - p_low_chi) <= 1e-13 * p_low_chi);

    SobolSequence seq_a(16);
    SobolSequence seq_b(16);
    std::vector<double> u_a(16), u_b(16), step_z(16), scratch(17);
    for (int i = 0; i < 10; ++i) seq_a.next_uniforms(u_a);
    seq_b.seek(9);
    seq_b.next_uniforms(u_b);
    for (std::size_t d = 0; d < 16; ++d) {
        QUANT_TEST_CHECK(std::abs(u_a[d] - u_b[d]) < 1e-15);
    }

    BrownianBridge bridge(16, 1.0);
    g_alloc_count = 0;
    g_track_allocs = true;
    for (int i = 0; i < 256; ++i) {
        seq_b.next_normals(u_b);
        bridge.transform_unit_normals(u_b, step_z, scratch);
    }
    g_track_allocs = false;
    QUANT_TEST_CHECK(g_alloc_count == 0);
}

void test_dh_vol_arb_and_mvd() {
    VolArbHedgeParams p_va{
        .S0 = 100.0, .K = 100.0, .r = 0.04, .T = 0.5,
        .sigma_implied = 0.20, .sigma_realized = 0.30, .sigma_hedge = 0.30,
        .type = OptionType::Call,
    };
    const auto va_52 = simulate_vol_arb_hedging(
        p_va, 4'096, 52, 42, 4, DiscretizationScheme::Milstein, true
    );
    const auto va_20 = simulate_vol_arb_hedging(
        p_va, 4'096, 20, 42, 4, DiscretizationScheme::Milstein, true
    );
    QUANT_TEST_CHECK(std::abs(va_52.mean_pv_pnl - va_52.theoretical_pv_edge) < 0.08);
    // Hedging at realized volatility reduces discretization std as dt shrinks
    QUANT_TEST_CHECK(va_52.std_pv_pnl < va_20.std_pv_pnl);

    VolArbHedgeParams p_vi = p_va;
    p_vi.sigma_hedge = 0.20;
    const auto vi_52 = simulate_vol_arb_hedging(
        p_vi, 4'096, 52, 42, 4, DiscretizationScheme::Milstein, true
    );
    QUANT_TEST_CHECK(vi_52.mean_pv_pnl > 2.0);
    QUANT_TEST_CHECK(vi_52.std_pv_pnl > va_52.std_pv_pnl);
    QUANT_TEST_CHECK(vi_52.mean_gamma_explained_pnl > 2.0);

    // Merton Jump-Diffusion check under PRNG
    VolArbHedgeParams p_jump = p_vi;
    p_jump.jump_lambda = 0.5;
    p_jump.jump_mean = -0.06;
    p_jump.jump_vol = 0.12;
    const auto jump_res = simulate_vol_arb_hedging(
        p_jump, 2'000, 52, 42, 4, DiscretizationScheme::MertonJump, false
    );
    QUANT_TEST_CHECK(std::isfinite(jump_res.mean_pv_pnl) && jump_res.std_pv_pnl > 0.0);

    // Hull-White (2017) MVD under correlated Heston skew (rho = -0.65)
    HestonParams dyn{
        .S0 = 100.0, .K = 100.0, .r = 0.04, .T = 0.5,
        .v0 = 0.04, .kappa = 2.0, .theta = 0.04, .sigma_v = 0.40, .rho = -0.65,
    };
    const auto mvd = run_hull_white_mvd_experiment(dyn, 250, 250, 26, 42, 4, OptionType::Call);
    QUANT_TEST_CHECK(mvd.n_train_obs > 10'000 && mvd.n_test_obs > 10'000);
    QUANT_TEST_CHECK(mvd.mv_sse_oos < mvd.bs_sse_oos);
    QUANT_TEST_CHECK(mvd.hedging_gain_oos > 0.02);
}

void test_cr_pena_bootstrap_and_basket_copula() {
    const std::vector<double> mats = {1.0, 2.0, 3.0, 4.0, 5.0};
    const std::vector<double> dfs = {0.9803, 0.9514, 0.9159, 0.8756, 0.8328};
    const std::vector<double> spreads = {29.0, 39.0, 46.0, 52.0, 57.0};
    const std::vector<double> ref_surv = {0.994233, 0.984505, 0.972636, 0.958824, 0.943693};

    CdsCurveSpec base_curve{
        .maturities = mats, .spreads_bps = spreads, .discount_factors = dfs, .recovery_rate = 0.5
    };
    const auto bs = bootstrap_cds_curve(base_curve);
    for (std::size_t i = 0; i < 5; ++i) {
        QUANT_TEST_CHECK(std::abs(bs.survival_probs[i + 1] - ref_surv[i]) < 1e-6);
    }

    // Heterogeneous 5-name basket (entity 0 wider credit, entity 4 tighter credit)
    std::vector<CdsCurveSpec> curves(5, base_curve);
    curves[0].spreads_bps = {55.0, 70.0, 82.0, 92.0, 100.0};
    curves[4].spreads_bps = {18.0, 24.0, 28.0, 32.0, 35.0};

    std::vector<double> corr(25, 0.35);
    for (std::size_t i = 0; i < 5; ++i) corr[i * 5 + i] = 1.0;

    BasketCdsConfig g_cfg{
        .name_curves = curves,
        .corr_matrix_flat = corr,
        .maturity_years = 5.0,
        .payment_freq_years = 0.25,
        .copula = CopulaType::Gaussian,
    };
    const auto g_res = price_basket_cds_mc(g_cfg, 20'000, 42, 4, true, true);
    for (std::size_t k = 0; k + 1 < 5; ++k) {
        // Arbitrage monotonicity: 1st-to-default > 2nd > 3rd > 4th > 5th
        QUANT_TEST_CHECK(g_res.kth_fair_spreads_bps[k] > g_res.kth_fair_spreads_bps[k + 1]);
    }
    for (double cs01 : g_res.cs01_by_name_bps) {
        QUANT_TEST_CHECK(cs01 > 0.0);
    }

    BasketCdsConfig t_cfg = g_cfg;
    t_cfg.copula = CopulaType::StudentT;
    t_cfg.t_df = 4.0;
    const auto t_res = price_basket_cds_mc(t_cfg, 20'000, 42, 4, true, false);
    for (std::size_t k = 0; k + 1 < 5; ++k) {
        QUANT_TEST_CHECK(t_res.kth_fair_spreads_bps[k] > t_res.kth_fair_spreads_bps[k + 1]);
    }
    // Lower df Student-t clusters extreme joint tail events (higher 5th-to-default spread)
    QUANT_TEST_CHECK(t_res.kth_fair_spreads_bps[4] > g_res.kth_fair_spreads_bps[4]);
}

int main() {
    test_sobol_bridge_accuracy_and_zero_allocs();
    test_dh_vol_arb_and_mvd();
    test_cr_pena_bootstrap_and_basket_copula();
    std::cout << "All CR (Basket CDS Copula) & DH (Sobol QMC / Vol-Arb / MVD) tests passed.\n";
    return 0;
}
