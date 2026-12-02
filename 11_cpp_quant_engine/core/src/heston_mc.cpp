#include "quant_cpp/mc/heston_mc.hpp"
#include "quant_cpp/mc/bsm.hpp"
#include "quant_cpp/mc/rng.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <thread>
#include <vector>

namespace quant_cpp::mc {

namespace {

inline constexpr std::size_t kTileSize = 256;

[[nodiscard]] unsigned resolve_mc_threads(unsigned requested, std::size_t n_units) noexcept {
    if (n_units < 256) return 1U;
    unsigned hw = (requested == 0) ? std::thread::hardware_concurrency() : requested;
    if (hw == 0) hw = 1U;
    return static_cast<unsigned>(std::min<std::size_t>(hw, n_units));
}

struct Accumulator {
    double sum{0.0};
    double sum_sq{0.0};
    std::size_t count{0};
};

}  // namespace

HestonMcResult heston_mc_price(
    const HestonParams& p,
    std::size_t n_paths,
    std::size_t n_steps,
    std::uint64_t seed,
    unsigned n_threads,
    bool antithetic
) {
    if (n_paths == 0 || n_steps == 0 || p.T <= 0.0 || p.S0 <= 0.0) {
        throw std::invalid_argument("heston_mc_price: invalid simulation parameters");
    }
    if (p.rho < -1.0 || p.rho > 1.0) {
        throw std::invalid_argument("heston_mc_price: rho must lie in [-1, 1]");
    }

    const auto t0 = std::chrono::steady_clock::now();

    const std::size_t n_units = antithetic ? ((n_paths + 1) / 2) : n_paths;
    const unsigned threads = resolve_mc_threads(n_threads, n_units);

    const double dt = p.T / static_cast<double>(n_steps);
    const double sqrt_dt = std::sqrt(dt);
    const double rho_comp = std::sqrt(std::max(0.0, 1.0 - p.rho * p.rho));
    const double disc = std::exp(-p.r * p.T);

    std::vector<Accumulator> acc(threads);
    {
        std::vector<std::jthread> workers;
        workers.reserve(threads);
        const std::size_t chunk = (n_units + threads - 1) / threads;

        for (unsigned tid = 0; tid < threads; ++tid) {
            const std::size_t begin = tid * chunk;
            const std::size_t end = std::min(n_units, begin + chunk);
            if (begin >= end) break;

            workers.emplace_back([&, tid, begin, end]() {
                // Deterministic stream per worker index
                Xoshiro256PlusPlus rng(seed ^ (0x9e3779b97f4a7c15ULL * (tid + 1ULL)));
                Accumulator local{};

                alignas(32) std::array<double, kTileSize> s_pos{};
                alignas(32) std::array<double, kTileSize> v_pos{};
                alignas(32) std::array<double, kTileSize> s_neg{};
                alignas(32) std::array<double, kTileSize> v_neg{};
                alignas(32) std::array<double, kTileSize> z1_buf{};
                alignas(32) std::array<double, kTileSize> z2_buf{};

                for (std::size_t base = begin; base < end; base += kTileSize) {
                    const std::size_t m = std::min(kTileSize, end - base);
                    for (std::size_t k = 0; k < m; ++k) {
                        s_pos[k] = p.S0;
                        v_pos[k] = p.v0;
                        if (antithetic) {
                            s_neg[k] = p.S0;
                            v_neg[k] = p.v0;
                        }
                    }

                    for (std::size_t step = 0; step < n_steps; ++step) {
                        for (std::size_t k = 0; k < m; ++k) {
                            const double g1 = rng.next_normal();
                            const double g_ind = rng.next_normal();
                            z1_buf[k] = g1;
                            z2_buf[k] = p.rho * g1 + rho_comp * g_ind;
                        }

                        // Cache-friendly L1-tiled Structure-of-Arrays (SoA) Euler-Maruyama loop
                        for (std::size_t k = 0; k < m; ++k) {
                            const double v_c = std::max(v_pos[k], 0.0);
                            const double v_sq = std::sqrt(v_c);
                            const double z1 = z1_buf[k];
                            const double z2 = z2_buf[k];

                            s_pos[k] *= std::exp((p.r - 0.5 * v_c) * dt + v_sq * sqrt_dt * z1);
                            v_pos[k] = std::max(
                                0.0,
                                v_pos[k] + p.kappa * (p.theta - v_c) * dt +
                                    p.sigma_v * v_sq * sqrt_dt * z2
                            );
                        }

                        if (antithetic) {
                            for (std::size_t k = 0; k < m; ++k) {
                                const double v_c = std::max(v_neg[k], 0.0);
                                const double v_sq = std::sqrt(v_c);
                                const double z1 = -z1_buf[k];
                                const double z2 = -z2_buf[k];

                                s_neg[k] *= std::exp((p.r - 0.5 * v_c) * dt + v_sq * sqrt_dt * z1);
                                v_neg[k] = std::max(
                                    0.0,
                                    v_neg[k] + p.kappa * (p.theta - v_c) * dt +
                                        p.sigma_v * v_sq * sqrt_dt * z2
                                );
                            }
                        }
                    }

                    for (std::size_t k = 0; k < m; ++k) {
                        const double pay_pos = disc * std::max(s_pos[k] - p.K, 0.0);
                        const double sample =
                            antithetic
                                ? 0.5 * (pay_pos + disc * std::max(s_neg[k] - p.K, 0.0))
                                : pay_pos;
                        local.sum += sample;
                        local.sum_sq += sample * sample;
                        ++local.count;
                    }
                }
                acc[tid] = local;
            });
        }
    }

    double total_sum = 0.0;
    double total_sum_sq = 0.0;
    std::size_t total_samples = 0;
    for (const auto& a : acc) {
        total_sum += a.sum;
        total_sum_sq += a.sum_sq;
        total_samples += a.count;
    }

    const double mean = total_sum / static_cast<double>(total_samples);
    const double var =
        std::max(0.0, (total_sum_sq / static_cast<double>(total_samples)) - mean * mean);
    const double std_err = std::sqrt(var / static_cast<double>(total_samples));

    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    return HestonMcResult{
        .price = mean,
        .std_error = std_err,
        .elapsed_ms = elapsed_ms,
        .n_paths = antithetic ? (total_samples * 2) : total_samples,
        .threads_used = threads,
    };
}

DeltaHedgeResult heston_dynamic_delta_hedge_mc(
    const HestonParams& p,
    double initial_call_price,
    std::size_t n_paths,
    std::size_t n_steps,
    std::uint64_t seed,
    unsigned n_threads
) {
    if (n_paths == 0 || n_steps == 0 || p.T <= 0.0 || p.S0 <= 0.0 || initial_call_price <= 0.0) {
        throw std::invalid_argument("heston_dynamic_delta_hedge_mc: invalid parameters");
    }

    const auto t0 = std::chrono::steady_clock::now();
    const unsigned threads = resolve_mc_threads(n_threads, n_paths);
    const double dt = p.T / static_cast<double>(n_steps);
    const double sqrt_dt = std::sqrt(dt);
    const double exp_r_dt = std::exp(p.r * dt);
    const double rho_comp = std::sqrt(std::max(0.0, 1.0 - p.rho * p.rho));

    std::vector<Accumulator> acc(threads);
    {
        std::vector<std::jthread> workers;
        workers.reserve(threads);
        const std::size_t chunk = (n_paths + threads - 1) / threads;

        for (unsigned tid = 0; tid < threads; ++tid) {
            const std::size_t begin = tid * chunk;
            const std::size_t end = std::min(n_paths, begin + chunk);
            if (begin >= end) break;

            workers.emplace_back([&, tid, begin, end]() {
                Xoshiro256PlusPlus rng(seed ^ (0xa5a5a5a5a5a5a5a5ULL * (tid + 1ULL)));
                Accumulator local{};

                for (std::size_t path = begin; path < end; ++path) {
                    double S = p.S0;
                    double v = p.v0;
                    double cash = initial_call_price;
                    double stock_holding = 0.0;

                    for (std::size_t step = 0; step < n_steps; ++step) {
                        const double t_rem =
                            std::max(p.T - static_cast<double>(step) * dt, 1e-4);
                        const double sigma_curr = std::sqrt(std::max(v, 1e-4));
                        const double d1 =
                            (std::log(S / p.K) + (p.r + 0.5 * sigma_curr * sigma_curr) * t_rem) /
                            (sigma_curr * std::sqrt(t_rem));
                        const double target_delta = norm_cdf(d1);

                        const double share_diff = target_delta - stock_holding;
                        cash = cash * exp_r_dt - share_diff * S;
                        stock_holding = target_delta;

                        const double z1 = rng.next_normal();
                        const double z_ind = rng.next_normal();
                        const double z2 = p.rho * z1 + rho_comp * z_ind;
                        const double v_c = std::max(v, 0.0);
                        const double v_sq = std::sqrt(v_c);

                        S *= std::exp((p.r - 0.5 * v_c) * dt + v_sq * sqrt_dt * z1);
                        v = std::max(
                            0.0,
                            v + p.kappa * (p.theta - v_c) * dt + p.sigma_v * v_sq * sqrt_dt * z2
                        );
                    }

                    const double terminal_payoff = std::max(S - p.K, 0.0);
                    const double portfolio_val = stock_holding * S + cash;
                    const double err = portfolio_val - terminal_payoff;
                    local.sum += err;
                    local.sum_sq += err * err;
                    ++local.count;
                }
                acc[tid] = local;
            });
        }
    }

    double total_sum = 0.0;
    double total_sum_sq = 0.0;
    std::size_t total_count = 0;
    for (const auto& a : acc) {
        total_sum += a.sum;
        total_sum_sq += a.sum_sq;
        total_count += a.count;
    }

    const double mean = total_sum / static_cast<double>(total_count);
    const double var = std::max(0.0, (total_sum_sq / static_cast<double>(total_count)) - mean * mean);
    const double std_dev = std::sqrt(var);

    const auto t1 = std::chrono::steady_clock::now();
    const double elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

    return DeltaHedgeResult{
        .mean_pnl_error = mean,
        .std_pnl_error = std_dev,
        .relative_tracking_error = std_dev / initial_call_price,
        .initial_option_price = initial_call_price,
        .elapsed_ms = elapsed_ms,
        .n_paths = total_count,
    };
}

}  // namespace quant_cpp::mc
