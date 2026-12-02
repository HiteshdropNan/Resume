#pragma once

#include "quant_cpp/mc/bsm.hpp"
#include "quant_cpp/mc/heston_mc.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace quant_cpp::mc {

enum class DiscretizationScheme : std::uint8_t {
    Euler = 0,
    Milstein = 1,
    MertonJump = 2,
};

struct VolArbHedgeParams {
    double S0{100.0};
    double K{100.0};
    double r{0.04};
    double T{0.5};
    double sigma_implied{0.20};
    double sigma_realized{0.30};
    double sigma_hedge{0.20};  // Set to sigma_realized (Va) or sigma_implied (Vi)
    double jump_lambda{0.0};   // Annual Poisson intensity (when MertonJump)
    double jump_mean{-0.05};
    double jump_vol{0.12};
    OptionType type{OptionType::Call};
};

struct VolArbHedgeResult {
    double mean_pv_pnl{0.0};               // Replicated PnL discounted by exp(-rT)
    double std_pv_pnl{0.0};
    double mean_gamma_explained_pnl{0.0};
    double theoretical_pv_edge{0.0};       // bsm_price(Va) - bsm_price(Vi)
    double elapsed_ms{0.0};
    std::size_t n_paths{0};
    unsigned threads_used{1};
};

struct MvdFitResult {
    double a{0.0};
    double b{0.0};
    double c{0.0};
    double bs_sse_oos{0.0};
    double mv_sse_oos{0.0};
    double hedging_gain_oos{0.0};          // 1 - mv_sse_oos / bs_sse_oos
    std::vector<double> bucket_centers;    // 0.1 .. 0.9 delta bins
    std::vector<double> bucket_gain_oos;
    double elapsed_ms{0.0};
    std::size_t n_train_obs{0};
    std::size_t n_test_obs{0};
};

/**
 * Parallel Volatility-Arbitrage dynamic delta replication simulator comparing hedging at
 * realized volatility (Va) vs. implied volatility (Vi), supporting Euler, Milstein,
 * Merton Jump-Diffusion, and Gray-code Sobol + Brownian Bridge QMC.
 */
[[nodiscard]] VolArbHedgeResult simulate_vol_arb_hedging(
    const VolArbHedgeParams& params,
    std::size_t n_paths = 10'000,
    std::size_t n_steps = 52,
    std::uint64_t seed = 42,
    unsigned n_threads = 0,
    DiscretizationScheme scheme = DiscretizationScheme::Milstein,
    bool use_sobol_bridge = false
);

/**
 * Calibrates Hull-White (2017) Minimum Variance Delta quadratic parameters (a, b, c)
 * via regularized OLS across multi-expiry / multi-strike correlated Heston training paths,
 * then evaluates out-of-sample variance reduction (Gain) across delta buckets.
 */
[[nodiscard]] MvdFitResult run_hull_white_mvd_experiment(
    const HestonParams& dynamics,
    std::size_t n_train_paths = 400,
    std::size_t n_test_paths = 400,
    std::size_t n_steps = 26,
    std::uint64_t seed = 42,
    unsigned n_threads = 0,
    OptionType type = OptionType::Call
);

}  // namespace quant_cpp::mc
