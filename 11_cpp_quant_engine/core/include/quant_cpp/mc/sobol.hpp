#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace quant_cpp::mc {

inline constexpr std::size_t kMaxSobolDims = 128;
inline constexpr unsigned kSobolBits = 30;

/** High-precision inverse standard normal CDF (Acklam rational + Halley refinement). */
[[nodiscard]] double norm_inv_cdf(double p) noexcept;

/** Student-t CDF via symmetry-reflected regularized incomplete beta function. */
[[nodiscard]] double student_t_cdf(double x, double df) noexcept;

/** Chi-squared inverse CDF via Wilson-Hilferty guess + bracketed Newton refinement. */
[[nodiscard]] double chi2_inv_cdf(double p, double df) noexcept;

/**
 * Deterministic Gray-code Sobol QMC generator supporting up to 128 dimensions
 * (30-bit Joe-Kuo direction numbers matching unscrambled SciPy QMC points).
 * Performs zero heap allocations in step/seek calls after construction.
 */
class SobolSequence {
public:
    explicit SobolSequence(std::size_t dim);

    void seek(std::uint64_t index) noexcept;
    void next_uniforms(std::span<double> out) noexcept;
    void next_normals(std::span<double> out) noexcept;

    [[nodiscard]] std::size_t dim() const noexcept { return dim_; }
    [[nodiscard]] std::uint64_t index() const noexcept { return index_; }

private:
    std::size_t dim_{1};
    std::uint64_t index_{0};
    std::vector<std::uint32_t> dir_v_;
    std::vector<std::uint32_t> state_;
};

/**
 * Dyadic Brownian Bridge mapping hierarchical low-discrepancy standard normal
 * coordinates onto global Brownian increments with zero runtime allocations.
 */
class BrownianBridge {
public:
    BrownianBridge(std::size_t n_steps, double total_time);

    void transform_unit_normals(
        std::span<const double> std_normals_in,
        std::span<double> unit_step_normals_out,
        std::span<double> bridge_path_scratch
    ) const noexcept;

    [[nodiscard]] std::size_t n_steps() const noexcept { return n_steps_; }

private:
    struct BridgeStep {
        std::uint32_t left{0};
        std::uint32_t bridge{0};
        std::uint32_t right{0};
        double w_left{0.0};
        double w_right{0.0};
        double stddev{0.0};
    };

    std::size_t n_steps_{0};
    std::vector<BridgeStep> steps_;
    std::vector<double> sqrt_dt_;
};

}  // namespace quant_cpp::mc
