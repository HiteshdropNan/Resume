#pragma once

#include <cstddef>
#include <cstdint>

namespace quant_cpp::mc {

struct HestonParams {
    double S0{80.0};
    double K{80.0};
    double r{0.055};
    double T{1.0};
    double v0{0.04};
    double kappa{1.5};
    double theta{0.04};
    double sigma_v{0.30};
    double rho{-0.30};

    [[nodiscard]] constexpr bool satisfies_feller() const noexcept {
        return (2.0 * kappa * theta) > (sigma_v * sigma_v);
    }
};

struct HestonMcResult {
    double price{0.0};
    double std_error{0.0};
    double elapsed_ms{0.0};
    std::size_t n_paths{0};
    unsigned threads_used{1};
};

struct DeltaHedgeResult {
    double mean_pnl_error{0.0};
    double std_pnl_error{0.0};
    double relative_tracking_error{0.0};
    double initial_option_price{0.0};
    double elapsed_ms{0.0};
    std::size_t n_paths{0};
};

[[nodiscard]] HestonMcResult heston_mc_price(
    const HestonParams& params,
    std::size_t n_paths = 25'000,
    std::size_t n_steps = 100,
    std::uint64_t seed = 42,
    unsigned n_threads = 0,
    bool antithetic = true
);

[[nodiscard]] DeltaHedgeResult heston_dynamic_delta_hedge_mc(
    const HestonParams& params,
    double initial_call_price,
    std::size_t n_paths = 1'000,
    std::size_t n_steps = 52,
    std::uint64_t seed = 42,
    unsigned n_threads = 0
);

}  // namespace quant_cpp::mc
