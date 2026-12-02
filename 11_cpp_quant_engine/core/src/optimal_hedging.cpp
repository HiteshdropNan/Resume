#include "quant_cpp/mc/optimal_hedging.hpp"
#include "quant_cpp/mc/rng.hpp"
#include "quant_cpp/mc/sobol.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <stdexcept>
#include <thread>
#include <vector>

namespace quant_cpp::mc {

namespace {

[[nodiscard]] unsigned resolve_dh_threads(unsigned requested, std::size_t n_paths) noexcept {
    if (n_paths < 256) return 1U;
    unsigned hw = (requested == 0) ? std::thread::hardware_concurrency() : requested;
    if (hw == 0) hw = 1U;
    return static_cast<unsigned>(std::min<std::size_t>(hw, n_paths));
}

[[nodiscard]] std::uint64_t sample_poisson(Xoshiro256PlusPlus& rng, double lambda_dt) noexcept {
    if (lambda_dt <= 0.0) return 0ULL;
    const double limit = std::exp(-lambda_dt);
    std::uint64_t k = 0ULL;
    double prod = 1.0;
    do {
        ++k;
        prod *= std::max(rng.uniform01(), 1e-15);
    } while (prod > limit);
    return k - 1ULL;
}

[[nodiscard]] std::array<double, 3> solve_3x3(
    std::array<std::array<double, 3>, 3> A, std::array<double, 3> rhs
) noexcept {
    for (int col = 0; col < 3; ++col) {
        int piv = col;
        double best = std::abs(A[col][col]);
        for (int r = col + 1; r < 3; ++r) {
            if (std::abs(A[r][col]) > best) {
                best = std::abs(A[r][col]);
                piv = r;
            }
        }
        if (piv != col) {
            std::swap(A[col], A[piv]);
            std::swap(rhs[col], rhs[piv]);
        }
        const double diag = A[col][col];
        if (std::abs(diag) <= 1e-18) return {0.0, 0.0, 0.0};
        for (int r = col + 1; r < 3; ++r) {
            const double factor = A[r][col] / diag;
            for (int k = col; k < 3; ++k) {
                A[r][k] -= factor * A[col][k];
            }
            rhs[r] -= factor * rhs[col];
        }
    }

    std::array<double, 3> x{};
    for (int r = 2; r >= 0; --r) {
        double s = rhs[r];
        for (int k = r + 1; k < 3; ++k) {
            s -= A[r][k] * x[k];
        }
        x[r] = s / A[r][r];
    }
    return x;
}

// Practitioner implied volatility along a correlated stochastic-vol surface.
[[nodiscard]] inline double heston_practitioner_iv(
    double S, double K, double v, const HestonParams& dyn
) noexcept {
    const double atm = std::sqrt(std::max(v, 1e-4));
    const double log_m = std::log(std::max(K / S, 1e-4));
    const double skew_coeff = 0.25 * dyn.rho * dyn.sigma_v / std::max(atm, 0.05);
    return std::clamp(atm + skew_coeff * log_m + 0.02 * log_m * log_m, 0.03, 2.0);
}

struct MvdPanelAcc {
    double xtx[3][3]{};
    double xty[3]{};
    double bs_sse{0.0};
    double mv_sse{0.0};
    std::array<double, 9> bucket_bs_sse{};
    std::array<double, 9> bucket_mv_sse{};
    std::size_t obs_count{0};
};

[[nodiscard]] MvdPanelAcc simulate_mvd_panel(
    const HestonParams& dyn,
    std::size_t n_paths,
    std::size_t n_steps,
    std::uint64_t seed,
    unsigned n_threads,
    OptionType type,
    bool fit_mode,
    const std::array<double, 3>& beta
) {
    static constexpr std::array<double, 7> kMoneyness = {0.78, 0.86, 0.93, 1.00, 1.07, 1.15, 1.24};
    static constexpr std::array<double, 4> kExpiries = {0.15, 0.35, 0.65, 1.00};

    const double dt = dyn.T / static_cast<double>(n_steps);
    const double sqrt_dt = std::sqrt(dt);
    const double rho_comp = std::sqrt(std::max(0.0, 1.0 - dyn.rho * dyn.rho));
    const unsigned threads = resolve_dh_threads(n_threads, n_paths);

    std::vector<MvdPanelAcc> acc(threads);
    {
        std::vector<std::jthread> workers;
        workers.reserve(threads);
        const std::size_t chunk = (n_paths + threads - 1) / threads;

        for (unsigned tid = 0; tid < threads; ++tid) {
            const std::size_t begin = tid * chunk;
            const std::size_t end = std::min(n_paths, begin + chunk);
            if (begin >= end) break;

            workers.emplace_back([&, tid, begin, end]() {
                MvdPanelAcc local{};
                Xoshiro256PlusPlus rng(seed ^ (0x9e3779b97f4a7c15ULL * (tid + 1ULL)));

                for (std::size_t path = begin; path < end; ++path) {
                    double S = dyn.S0;
                    double v = dyn.v0;

                    for (std::size_t step = 0; step + 1 < n_steps; ++step) {
                        const double z1 = rng.next_normal();
                        const double z_ind = rng.next_normal();
                        const double z2 = dyn.rho * z1 + rho_comp * z_ind;

                        const double v_c = std::max(v, 1e-6);
                        const double v_sq = std::sqrt(v_c);
                        const double S_next = S * std::exp((dyn.r - 0.5 * v_c) * dt + v_sq * sqrt_dt * z1);
                        const double v_next = std::max(
                            1e-6,
                            v + dyn.kappa * (dyn.theta - v_c) * dt + dyn.sigma_v * v_sq * sqrt_dt * z2
                        );
                        const double dS = S_next - S;

                        for (double rem_T : kExpiries) {
                            const double rem_T_next = std::max(rem_T - dt, 1e-4);
                            const double sqrt_T = std::sqrt(rem_T);
                            for (double m : kMoneyness) {
                                const double K = dyn.S0 * m;
                                const double iv_curr = heston_practitioner_iv(S, K, v_c, dyn);
                                const BsmGreeks g = bsm_greeks(S, K, dyn.r, rem_T, iv_curr, type);
                                const double abs_delta = std::abs(g.delta);
                                if (abs_delta < 0.05 || abs_delta > 0.95) continue;

                                const double iv_next = heston_practitioner_iv(S_next, K, v_next, dyn);
                                const double px_next = bsm_price(S_next, K, dyn.r, rem_T_next, iv_next, type);
                                const double df = px_next - g.price;
                                const double bs_err = df - g.delta * dS;
                                const double g_scale = (g.vega * dS) / (S * sqrt_T);

                                if (fit_mode) {
                                    const double x0 = g_scale;
                                    const double x1 = g_scale * g.delta;
                                    const double x2 = x1 * g.delta;
                                    const double xr[3] = {x0, x1, x2};
                                    for (int r_i = 0; r_i < 3; ++r_i) {
                                        local.xty[r_i] += xr[r_i] * bs_err;
                                        for (int c_i = 0; c_i < 3; ++c_i) {
                                            local.xtx[r_i][c_i] += xr[r_i] * xr[c_i];
                                        }
                                    }
                                } else {
                                    const double adj =
                                        (g.vega / (S * sqrt_T)) *
                                        (beta[0] + beta[1] * g.delta + beta[2] * g.delta * g.delta);
                                    const double mv_delta = g.delta + adj;
                                    const double mv_err = df - mv_delta * dS;
                                    const double bs_sq = bs_err * bs_err;
                                    const double mv_sq = mv_err * mv_err;
                                    local.bs_sse += bs_sq;
                                    local.mv_sse += mv_sq;

                                    int bkt = static_cast<int>(std::floor(abs_delta * 10.0 - 0.5));
                                    bkt = std::clamp(bkt, 0, 8);
                                    local.bucket_bs_sse[static_cast<std::size_t>(bkt)] += bs_sq;
                                    local.bucket_mv_sse[static_cast<std::size_t>(bkt)] += mv_sq;
                                }
                                ++local.obs_count;
                            }
                        }
                        S = S_next;
                        v = v_next;
                    }
                }
                acc[tid] = local;
            });
        }
    }

    MvdPanelAcc merged{};
    for (const auto& a : acc) {
        merged.obs_count += a.obs_count;
        merged.bs_sse += a.bs_sse;
        merged.mv_sse += a.mv_sse;
        for (int i = 0; i < 3; ++i) {
            merged.xty[i] += a.xty[i];
            for (int j = 0; j < 3; ++j) {
                merged.xtx[i][j] += a.xtx[i][j];
            }
        }
        for (std::size_t b_i = 0; b_i < 9; ++b_i) {
            merged.bucket_bs_sse[b_i] += a.bucket_bs_sse[b_i];
            merged.bucket_mv_sse[b_i] += a.bucket_mv_sse[b_i];
        }
    }
    return merged;
}

}  // namespace

VolArbHedgeResult simulate_vol_arb_hedging(
    const VolArbHedgeParams& params,
    std::size_t n_paths,
    std::size_t n_steps,
    std::uint64_t seed,
    unsigned n_threads,
    DiscretizationScheme scheme,
    bool use_sobol_bridge
) {
    if (n_paths == 0 || n_steps == 0 || params.S0 <= 0.0 || params.K <= 0.0 ||
        params.T <= 0.0 || params.sigma_implied <= 0.0 || params.sigma_realized <= 0.0 ||
        params.sigma_hedge <= 0.0) {
        throw std::invalid_argument("simulate_vol_arb_hedging: invalid simulation parameters");
    }
    if (use_sobol_bridge && (n_steps > kMaxSobolDims || scheme == DiscretizationScheme::MertonJump)) {
        throw std::invalid_argument(
            "Sobol Brownian Bridge requires n_steps <= 128 and Euler/Milstein scheme"
        );
    }

    const auto t0 = std::chrono::steady_clock::now();

    const double v_imp = bsm_price(params.S0, params.K, params.r, params.T, params.sigma_implied, params.type);
    const double v_real = bsm_price(params.S0, params.K, params.r, params.T, params.sigma_realized, params.type);
    const double theoretical_pv_edge = v_real - v_imp;

    const double dt = params.T / static_cast<double>(n_steps);
    const double sqrt_dt = std::sqrt(dt);
    const double exp_r_dt = std::exp(params.r * dt);
    const double disc_T = std::exp(-params.r * params.T);
    const double jump_comp =
        params.jump_lambda * (std::exp(params.jump_mean + 0.5 * params.jump_vol * params.jump_vol) - 1.0);

    const BrownianBridge bridge(use_sobol_bridge ? n_steps : 1ULL, params.T);
    const unsigned threads = resolve_dh_threads(n_threads, n_paths);

    struct WorkerAcc {
        double sum_pv{0.0};
        double sum_pv_sq{0.0};
        double sum_gamma_pnl{0.0};
        std::size_t count{0};
    };

    std::vector<WorkerAcc> acc(threads);
    {
        std::vector<std::jthread> workers;
        workers.reserve(threads);
        const std::size_t chunk = (n_paths + threads - 1) / threads;

        for (unsigned tid = 0; tid < threads; ++tid) {
            const std::size_t begin = tid * chunk;
            const std::size_t end = std::min(n_paths, begin + chunk);
            if (begin >= end) break;

            workers.emplace_back([&, tid, begin, end]() {
                WorkerAcc local{};
                Xoshiro256PlusPlus rng(seed ^ (0x9e3779b97f4a7c15ULL * (tid + 1ULL)));
                SobolSequence sobol(use_sobol_bridge ? n_steps : 1ULL);
                if (use_sobol_bridge) {
                    sobol.seek(1ULL + begin);
                }

                std::vector<double> sobol_z(use_sobol_bridge ? n_steps : 1ULL, 0.0);
                std::vector<double> step_z(use_sobol_bridge ? n_steps : 1ULL, 0.0);
                std::vector<double> bridge_path(use_sobol_bridge ? (n_steps + 1) : 2ULL, 0.0);

                for (std::size_t path = begin; path < end; ++path) {
                    if (use_sobol_bridge) {
                        sobol.next_normals(sobol_z);
                        bridge.transform_unit_normals(sobol_z, step_z, bridge_path);
                    }

                    double S = params.S0;
                    double cash = -v_imp;  // Long option at implied price Vi
                    double shares = 0.0;
                    double path_gamma_pv = 0.0;

                    for (std::size_t step = 0; step < n_steps; ++step) {
                        const double t_rem = std::max(params.T - static_cast<double>(step) * dt, 1e-6);
                        const BsmGreeks g = bsm_greeks(
                            S, params.K, params.r, t_rem, params.sigma_hedge, params.type
                        );
                        // Delta-neutral hedge holds -Delta shares against long option
                        const double target_shares = -g.delta;
                        cash -= (target_shares - shares) * S;
                        shares = target_shares;

                        const double z = use_sobol_bridge ? step_z[step] : rng.next_normal();
                        const double dw = sqrt_dt * z;
                        double S_next = S;

                        if (scheme == DiscretizationScheme::Euler) {
                            S_next = std::max(1e-8, S * (1.0 + params.r * dt + params.sigma_realized * dw));
                        } else if (scheme == DiscretizationScheme::Milstein) {
                            S_next = std::max(
                                1e-8,
                                S * (1.0 + params.r * dt + params.sigma_realized * dw +
                                     0.5 * params.sigma_realized * params.sigma_realized * (dw * dw - dt))
                            );
                        } else {
                            double jump_mult = 1.0;
                            const std::uint64_t n_jumps = sample_poisson(rng, params.jump_lambda * dt);
                            for (std::uint64_t j = 0; j < n_jumps; ++j) {
                                jump_mult *= std::exp(params.jump_mean + params.jump_vol * rng.next_normal());
                            }
                            const double drift = (params.r - jump_comp - 0.5 * params.sigma_realized * params.sigma_realized) * dt;
                            S_next = S * std::exp(drift + params.sigma_realized * dw) * jump_mult;
                        }

                        const double ret = (S_next - S) / S;
                        const double step_disc = std::exp(-params.r * static_cast<double>(step + 1) * dt);
                        path_gamma_pv += step_disc * 0.5 * g.gamma * S * S *
                                         (ret * ret - params.sigma_hedge * params.sigma_hedge * dt);

                        cash *= exp_r_dt;
                        S = S_next;
                    }

                    const double payoff =
                        (params.type == OptionType::Call) ? std::max(S - params.K, 0.0)
                                                          : std::max(params.K - S, 0.0);
                    const double pv_pnl = disc_T * (payoff + shares * S + cash);
                    local.sum_pv += pv_pnl;
                    local.sum_pv_sq += pv_pnl * pv_pnl;
                    local.sum_gamma_pnl += path_gamma_pv;
                    ++local.count;
                }
                acc[tid] = local;
            });
        }
    }

    double sum_pv = 0.0;
    double sum_pv_sq = 0.0;
    double sum_gamma = 0.0;
    std::size_t total = 0;
    for (const auto& a : acc) {
        sum_pv += a.sum_pv;
        sum_pv_sq += a.sum_pv_sq;
        sum_gamma += a.sum_gamma_pnl;
        total += a.count;
    }

    const double mean = sum_pv / static_cast<double>(total);
    const double var = std::max(0.0, (sum_pv_sq / static_cast<double>(total)) - mean * mean);
    const auto t1 = std::chrono::steady_clock::now();

    return VolArbHedgeResult{
        .mean_pv_pnl = mean,
        .std_pv_pnl = std::sqrt(var),
        .mean_gamma_explained_pnl = sum_gamma / static_cast<double>(total),
        .theoretical_pv_edge = theoretical_pv_edge,
        .elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count(),
        .n_paths = total,
        .threads_used = threads,
    };
}

MvdFitResult run_hull_white_mvd_experiment(
    const HestonParams& dynamics,
    std::size_t n_train_paths,
    std::size_t n_test_paths,
    std::size_t n_steps,
    std::uint64_t seed,
    unsigned n_threads,
    OptionType type
) {
    if (n_train_paths == 0 || n_test_paths == 0 || n_steps < 2 || dynamics.S0 <= 0.0 || dynamics.T <= 0.0) {
        throw std::invalid_argument("run_hull_white_mvd_experiment: invalid simulation parameters");
    }

    const auto t0 = std::chrono::steady_clock::now();

    const MvdPanelAcc train = simulate_mvd_panel(
        dynamics, n_train_paths, n_steps, seed, n_threads, type, true, {0.0, 0.0, 0.0}
    );

    std::array<std::array<double, 3>, 3> A{};
    std::array<double, 3> rhs{};
    for (int i = 0; i < 3; ++i) {
        rhs[i] = train.xty[i];
        for (int j = 0; j < 3; ++j) {
            A[i][j] = train.xtx[i][j] + ((i == j) ? 1e-10 : 0.0);
        }
    }
    const std::array<double, 3> beta = solve_3x3(A, rhs);

    const MvdPanelAcc test = simulate_mvd_panel(
        dynamics, n_test_paths, n_steps, seed ^ 0x517cc1b727220a95ULL, n_threads, type, false, beta
    );

    const double gain = (test.bs_sse > 1e-18) ? (1.0 - test.mv_sse / test.bs_sse) : 0.0;
    std::vector<double> centers(9);
    std::vector<double> bucket_gains(9, 0.0);
    for (std::size_t i = 0; i < 9; ++i) {
        centers[i] = 0.1 * static_cast<double>(i + 1);
        bucket_gains[i] = (test.bucket_bs_sse[i] > 1e-18)
                              ? (1.0 - test.bucket_mv_sse[i] / test.bucket_bs_sse[i])
                              : 0.0;
    }

    const auto t1 = std::chrono::steady_clock::now();
    return MvdFitResult{
        .a = beta[0],
        .b = beta[1],
        .c = beta[2],
        .bs_sse_oos = test.bs_sse,
        .mv_sse_oos = test.mv_sse,
        .hedging_gain_oos = gain,
        .bucket_centers = std::move(centers),
        .bucket_gain_oos = std::move(bucket_gains),
        .elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count(),
        .n_train_obs = train.obs_count,
        .n_test_obs = test.obs_count,
    };
}

}  // namespace quant_cpp::mc
