#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace quant_cpp::mc {

enum class OptionType : std::uint8_t {
    Call = 0,
    Put = 1,
};

struct BsmGreeks {
    double price{0.0};
    double delta{0.0};
    double gamma{0.0};
    double vega{0.0};
    double theta{0.0};
    double rho{0.0};
};

[[nodiscard]] bool bsm_avx2_fma_enabled() noexcept;

[[nodiscard]] double norm_cdf(double x) noexcept;
[[nodiscard]] double norm_pdf(double x) noexcept;

[[nodiscard]] double bsm_price(
    double S, double K, double r, double T, double sigma, OptionType type = OptionType::Call
) noexcept;

[[nodiscard]] BsmGreeks bsm_greeks(
    double S, double K, double r, double T, double sigma, OptionType type = OptionType::Call
) noexcept;

[[nodiscard]] double bsm_implied_vol(
    double market_price,
    double S,
    double K,
    double r,
    double T,
    OptionType type = OptionType::Call,
    double tol = 1e-9,
    int max_iter = 64
) noexcept;

void bsm_price_batch(
    std::span<const double> spots,
    std::span<const double> strikes,
    std::span<const double> rates,
    std::span<const double> maturities,
    std::span<const double> vols,
    std::span<double> out_prices,
    OptionType type = OptionType::Call,
    unsigned n_threads = 0
);

void bsm_implied_vol_batch(
    std::span<const double> market_prices,
    std::span<const double> spots,
    std::span<const double> strikes,
    std::span<const double> rates,
    std::span<const double> maturities,
    std::span<double> out_vols,
    OptionType type = OptionType::Call,
    unsigned n_threads = 0
);

}  // namespace quant_cpp::mc
