#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace quant_cpp::credit {

enum class CopulaType : std::uint8_t {
    Gaussian = 0,
    StudentT = 1,
};

struct CdsCurveSpec {
    std::vector<double> maturities;        // e.g. {1.0, 2.0, 3.0, 4.0, 5.0}
    std::vector<double> spreads_bps;       // Par CDS spreads in bps
    std::vector<double> discount_factors;  // Risk-free D(0, t_i)
    double recovery_rate{0.5};
};

struct CdsBootstrapResult {
    std::vector<double> survival_probs;  // Size N + 1 (S[0] = 1.0)
    std::vector<double> hazard_rates;    // Size N piecewise constant lambdas
};

struct BasketCdsConfig {
    std::vector<CdsCurveSpec> name_curves;  // K heterogeneous entity curves
    std::vector<double> corr_matrix_flat;   // K x K symmetric positive-definite matrix
    double maturity_years{5.0};
    double payment_freq_years{0.25};        // Quarterly premium accruals
    CopulaType copula{CopulaType::Gaussian};
    double t_df{5.0};                       // Student-t degrees of freedom
};

struct BasketCdsResult {
    std::vector<double> kth_fair_spreads_bps;   // 1st..K-th to default fair spreads (bps)
    std::vector<double> kth_pv_protection;      // <DL_k>
    std::vector<double> kth_pv_annuity;         // <PL_unit_k>
    std::vector<double> marginal_1y_def_rates;  // Size K
    std::vector<double> marginal_5y_def_rates;  // Size K
    std::vector<double> cs01_by_name_bps;       // 1st-to-default sensitivity per +1bp curve bump
    double elapsed_ms{0.0};
    std::size_t n_sims{0};
    unsigned threads_used{1};
};

/** Exact ISDA/Pena recursive bootstrap of survival probabilities and piecewise hazard rates. */
[[nodiscard]] CdsBootstrapResult bootstrap_cds_curve(const CdsCurveSpec& spec);

/** Computes lower-triangular Cholesky factor L of an n x n symmetric positive-definite matrix. */
[[nodiscard]] std::vector<double> cholesky_decompose(
    std::size_t n, std::span<const double> matrix_flat
);

/**
 * Parallel Gaussian or Student-t Copula default-time sampler writing row-major
 * (n_sims x K) default times into out_default_times cleanly with zero inner allocations.
 */
void simulate_copula_default_times_batch(
    const BasketCdsConfig& config,
    std::span<double> out_default_times,
    std::size_t n_sims,
    std::uint64_t seed = 42,
    unsigned n_threads = 0,
    bool use_sobol = false
);

/** Direct hazard-rate term-structure entry point (per-name or shared piecewise lambdas). */
void simulate_hazard_copula_default_times(
    std::span<const double> maturities,
    std::span<const double> hazard_rates_flat,
    std::size_t n_names,
    std::span<const double> corr_matrix_flat,
    std::span<double> out_default_times,
    std::size_t n_sims,
    CopulaType copula = CopulaType::Gaussian,
    double t_df = 5.0,
    std::uint64_t seed = 42,
    unsigned n_threads = 0,
    bool use_sobol = false
);

/**
 * Parallel 1st..K-th-to-default Basket CDS pricer with exact piecewise hazard inversion,
 * quarterly + default-accrued premium legs, and optional CRN +1bp per-name CS01 deltas.
 */
[[nodiscard]] BasketCdsResult price_basket_cds_mc(
    const BasketCdsConfig& config,
    std::size_t n_sims = 50'000,
    std::uint64_t seed = 42,
    unsigned n_threads = 0,
    bool use_sobol = false,
    bool compute_cs01 = false
);

}  // namespace quant_cpp::credit
