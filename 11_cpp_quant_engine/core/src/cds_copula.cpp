#include "quant_cpp/credit/cds_copula.hpp"
#include "quant_cpp/mc/bsm.hpp"
#include "quant_cpp/mc/rng.hpp"
#include "quant_cpp/mc/sobol.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <thread>
#include <utility>
#include <vector>

namespace quant_cpp::credit {

namespace {

struct CompiledEntity {
    std::vector<double> knots;
    std::vector<double> lambdas;
    std::vector<double> cum_h;
    std::vector<double> h_prev;
    std::vector<double> t_prev;
    double recovery_rate{0.5};
    double lgd{0.5};
};

struct ZeroCurve {
    std::vector<double> maturities;
    std::vector<double> zero_rates;  // continuously compounded -ln(D(0, t)) / t
};

[[nodiscard]] ZeroCurve build_zero_curve(const CdsCurveSpec& ref) {
    ZeroCurve zc;
    zc.maturities = ref.maturities;
    zc.zero_rates.resize(ref.maturities.size());
    for (std::size_t i = 0; i < ref.maturities.size(); ++i) {
        zc.zero_rates[i] = -std::log(ref.discount_factors[i]) / ref.maturities[i];
    }
    return zc;
}

[[nodiscard]] double discount_factor_at(const ZeroCurve& zc, double t) noexcept {
    if (t <= 0.0) return 1.0;
    const std::size_t n = zc.maturities.size();
    if (t <= zc.maturities[0]) {
        return std::exp(-zc.zero_rates[0] * t);
    }
    if (t >= zc.maturities[n - 1]) {
        return std::exp(-zc.zero_rates[n - 1] * t);
    }
    for (std::size_t i = 1; i < n; ++i) {
        if (t <= zc.maturities[i]) {
            const double w = (t - zc.maturities[i - 1]) / (zc.maturities[i] - zc.maturities[i - 1]);
            const double r = (1.0 - w) * zc.zero_rates[i - 1] + w * zc.zero_rates[i];
            return std::exp(-r * t);
        }
    }
    return std::exp(-zc.zero_rates[n - 1] * t);
}

[[nodiscard]] CompiledEntity compile_from_lambdas(
    std::span<const double> knots, std::span<const double> lambdas, double recovery_rate
) {
    const std::size_t m = knots.size();
    CompiledEntity e;
    e.knots.assign(knots.begin(), knots.end());
    e.lambdas.assign(lambdas.begin(), lambdas.end());
    e.cum_h.resize(m);
    e.h_prev.resize(m);
    e.t_prev.resize(m);
    e.recovery_rate = recovery_rate;
    e.lgd = 1.0 - recovery_rate;

    double running_h = 0.0;
    double prev_t = 0.0;
    for (std::size_t k = 0; k < m; ++k) {
        const double dt = e.knots[k] - prev_t;
        if (dt <= 0.0 || e.lambdas[k] <= 0.0) {
            throw std::invalid_argument("Invalid knot spacing or non-positive hazard rate");
        }
        e.h_prev[k] = running_h;
        e.t_prev[k] = prev_t;
        running_h += e.lambdas[k] * dt;
        e.cum_h[k] = running_h;
        prev_t = e.knots[k];
    }
    return e;
}

[[nodiscard]] CompiledEntity compile_entity(const CdsCurveSpec& spec) {
    const CdsBootstrapResult bs = bootstrap_cds_curve(spec);
    return compile_from_lambdas(spec.maturities, bs.hazard_rates, spec.recovery_rate);
}

[[nodiscard]] double invert_hazard(const CompiledEntity& e, double u) noexcept {
    const double u_clamped = std::clamp(u, 1e-12, 1.0 - 1e-12);
    const double E = -std::log(u_clamped);
    const std::size_t m = e.knots.size();
    for (std::size_t k = 0; k < m; ++k) {
        if (E <= e.cum_h[k]) {
            return e.t_prev[k] + (E - e.h_prev[k]) / e.lambdas[k];
        }
    }
    return e.knots[m - 1] + (E - e.cum_h[m - 1]) / e.lambdas[m - 1];
}

// Marsaglia-Tsang (2000) Gamma(alpha, 1) -> chi2_nu / nu for Student-t Copula PRNG mode.
[[nodiscard]] double sample_chi2_over_df(mc::Xoshiro256PlusPlus& rng, double df) noexcept {
    const double alpha = 0.5 * df;
    if (alpha < 1.0) {
        // Ahrens-Dieter boost: Gamma(a) = Gamma(a + 1) * U^(1/a)
        const double boosted = sample_chi2_over_df(rng, df + 2.0) * (df + 2.0) * 0.5;
        const double u = std::max(rng.uniform01(), 1e-15);
        return (2.0 * boosted * std::pow(u, 1.0 / alpha)) / df;
    }

    const double d = alpha - 1.0 / 3.0;
    const double c = 1.0 / std::sqrt(9.0 * d);
    while (true) {
        double x = 0.0;
        double v = 0.0;
        do {
            x = rng.next_normal();
            v = 1.0 + c * x;
        } while (v <= 0.0);
        v = v * v * v;
        const double u = std::max(rng.uniform01(), 1e-15);
        const double x2 = x * x;
        if (u < 1.0 - 0.0331 * x2 * x2) {
            return (2.0 * d * v) / df;
        }
        if (std::log(u) < 0.5 * x2 + d * (1.0 - v + std::log(v))) {
            return (2.0 * d * v) / df;
        }
    }
}

[[nodiscard]] unsigned resolve_credit_threads(unsigned requested, std::size_t n_sims) noexcept {
    if (n_sims < 512) return 1U;
    unsigned hw = (requested == 0) ? std::thread::hardware_concurrency() : requested;
    if (hw == 0) hw = 1U;
    return static_cast<unsigned>(std::min<std::size_t>(hw, n_sims));
}

void run_default_times_workers(
    const std::vector<CompiledEntity>& entities,
    std::span<const double> corr_matrix_flat,
    std::span<double> out_default_times,
    std::size_t n_sims,
    CopulaType copula,
    double t_df,
    std::uint64_t seed,
    unsigned n_threads,
    bool use_sobol
) {
    const std::size_t n_names = entities.size();
    if (n_sims == 0) return;
    if (out_default_times.size() != n_sims * n_names) {
        throw std::invalid_argument("out_default_times must have length n_sims * n_names");
    }
    const std::vector<double> L = cholesky_decompose(n_names, corr_matrix_flat);
    const unsigned threads = resolve_credit_threads(n_threads, n_sims);
    const std::size_t sobol_dims = n_names + ((copula == CopulaType::StudentT) ? 1ULL : 0ULL);
    if (use_sobol && sobol_dims > mc::kMaxSobolDims) {
        throw std::invalid_argument("Basket Sobol dimensions exceed kMaxSobolDims (128)");
    }

    std::vector<std::jthread> workers;
    workers.reserve(threads);
    const std::size_t chunk = (n_sims + threads - 1) / threads;

    for (unsigned tid = 0; tid < threads; ++tid) {
        const std::size_t begin = tid * chunk;
        const std::size_t end = std::min(n_sims, begin + chunk);
        if (begin >= end) break;

        workers.emplace_back([&, tid, begin, end]() {
            mc::Xoshiro256PlusPlus rng(seed ^ (0x9e3779b97f4a7c15ULL * (tid + 1ULL)));
            mc::SobolSequence sobol(use_sobol ? sobol_dims : 1ULL);
            if (use_sobol) {
                sobol.seek(1ULL + begin);
            }

            std::vector<double> z_ind(sobol_dims, 0.0);
            std::vector<double> u_sobol(sobol_dims, 0.0);

            for (std::size_t sim = begin; sim < end; ++sim) {
                double w_scale = 1.0;
                if (use_sobol) {
                    sobol.next_uniforms(u_sobol);
                    for (std::size_t j = 0; j < n_names; ++j) {
                        z_ind[j] = mc::norm_inv_cdf(std::clamp(u_sobol[j], 1e-12, 1.0 - 1e-12));
                    }
                    if (copula == CopulaType::StudentT) {
                        const double uw = std::clamp(u_sobol[n_names], 1e-12, 1.0 - 1e-12);
                        w_scale = mc::chi2_inv_cdf(uw, t_df) / t_df;
                    }
                } else {
                    for (std::size_t j = 0; j < n_names; ++j) {
                        z_ind[j] = rng.next_normal();
                    }
                    if (copula == CopulaType::StudentT) {
                        w_scale = sample_chi2_over_df(rng, t_df);
                    }
                }

                const double inv_sqrt_w =
                    (copula == CopulaType::StudentT) ? (1.0 / std::sqrt(w_scale)) : 1.0;
                double* row_out = &out_default_times[sim * n_names];

                for (std::size_t row = 0; row < n_names; ++row) {
                    double dot = 0.0;
                    const double* l_row = &L[row * n_names];
                    for (std::size_t col = 0; col <= row; ++col) {
                        dot += l_row[col] * z_ind[col];
                    }
                    const double u_i =
                        (copula == CopulaType::StudentT)
                            ? mc::student_t_cdf(dot * inv_sqrt_w, t_df)
                            : mc::norm_cdf(dot);
                    row_out[row] = invert_hazard(entities[row], u_i);
                }
            }
        });
    }
}

void validate_basket_config(const BasketCdsConfig& config, bool use_sobol) {
    const std::size_t n_names = config.name_curves.size();
    if (n_names == 0) {
        throw std::invalid_argument("BasketCdsConfig requires at least 1 reference curve");
    }
    if (config.corr_matrix_flat.size() != n_names * n_names) {
        throw std::invalid_argument("corr_matrix_flat length must equal n_names * n_names");
    }
    if (config.maturity_years <= 0.0 || config.payment_freq_years <= 0.0) {
        throw std::invalid_argument("maturity_years and payment_freq_years must be positive");
    }
    if (config.copula == CopulaType::StudentT && config.t_df <= 0.0) {
        throw std::invalid_argument("Student-t Copula requires t_df > 0");
    }
    if (use_sobol) {
        const std::size_t sobol_dims =
            n_names + ((config.copula == CopulaType::StudentT) ? 1ULL : 0ULL);
        if (sobol_dims > mc::kMaxSobolDims) {
            throw std::invalid_argument("Basket Sobol dimensions exceed kMaxSobolDims (128)");
        }
    }
}

struct BasketAccumulator {
    std::vector<double> dl_sum;
    std::vector<double> pl_sum;
    std::vector<double> def_1y;
    std::vector<double> def_5y;
    std::size_t count{0};
};

[[nodiscard]] BasketCdsResult run_basket_pricing_internal(
    const BasketCdsConfig& config,
    std::size_t n_sims,
    std::uint64_t seed,
    unsigned n_threads,
    bool use_sobol
) {
    const auto t0 = std::chrono::steady_clock::now();

    const std::size_t n_names = config.name_curves.size();
    std::vector<CompiledEntity> entities;
    entities.reserve(n_names);
    for (const auto& spec : config.name_curves) {
        entities.push_back(compile_entity(spec));
    }
    const std::vector<double> L = cholesky_decompose(n_names, config.corr_matrix_flat);
    const ZeroCurve zc = build_zero_curve(config.name_curves[0]);

    // Precompute quarterly coupon dates and their discount factors once outside threads
    std::vector<double> pay_t_prev;
    std::vector<double> pay_t_curr;
    std::vector<double> pay_df;
    for (double t_prev = 0.0; t_prev + 1e-12 < config.maturity_years;) {
        const double t_next = std::min(config.maturity_years, t_prev + config.payment_freq_years);
        pay_t_prev.push_back(t_prev);
        pay_t_curr.push_back(t_next);
        pay_df.push_back(discount_factor_at(zc, t_next));
        t_prev = t_next;
    }

    const unsigned threads = resolve_credit_threads(n_threads, n_sims);
    const std::size_t sobol_dims =
        n_names + ((config.copula == CopulaType::StudentT) ? 1ULL : 0ULL);

    std::vector<BasketAccumulator> acc(threads);
    for (auto& a : acc) {
        a.dl_sum.assign(n_names, 0.0);
        a.pl_sum.assign(n_names, 0.0);
        a.def_1y.assign(n_names, 0.0);
        a.def_5y.assign(n_names, 0.0);
    }

    {
        std::vector<std::jthread> workers;
        workers.reserve(threads);
        const std::size_t chunk = (n_sims + threads - 1) / threads;

        for (unsigned tid = 0; tid < threads; ++tid) {
            const std::size_t begin = tid * chunk;
            const std::size_t end = std::min(n_sims, begin + chunk);
            if (begin >= end) break;

            workers.emplace_back([&, tid, begin, end]() {
                BasketAccumulator& local = acc[tid];
                mc::Xoshiro256PlusPlus rng(seed ^ (0x9e3779b97f4a7c15ULL * (tid + 1ULL)));
                mc::SobolSequence sobol(use_sobol ? sobol_dims : 1ULL);
                if (use_sobol) {
                    sobol.seek(1ULL + begin);
                }

                std::vector<double> z_ind(sobol_dims, 0.0);
                std::vector<double> u_sobol(sobol_dims, 0.0);
                std::vector<double> z_corr(n_names, 0.0);
                std::vector<std::pair<double, std::size_t>> events(n_names);

                for (std::size_t sim = begin; sim < end; ++sim) {
                    double w_scale = 1.0;
                    if (use_sobol) {
                        sobol.next_uniforms(u_sobol);
                        for (std::size_t j = 0; j < n_names; ++j) {
                            const double u = std::clamp(u_sobol[j], 1e-12, 1.0 - 1e-12);
                            z_ind[j] = mc::norm_inv_cdf(u);
                        }
                        if (config.copula == CopulaType::StudentT) {
                            const double uw = std::clamp(u_sobol[n_names], 1e-12, 1.0 - 1e-12);
                            w_scale = mc::chi2_inv_cdf(uw, config.t_df) / config.t_df;
                        }
                    } else {
                        for (std::size_t j = 0; j < n_names; ++j) {
                            z_ind[j] = rng.next_normal();
                        }
                        if (config.copula == CopulaType::StudentT) {
                            w_scale = sample_chi2_over_df(rng, config.t_df);
                        }
                    }

                    const double inv_sqrt_w =
                        (config.copula == CopulaType::StudentT) ? (1.0 / std::sqrt(w_scale)) : 1.0;

                    for (std::size_t row = 0; row < n_names; ++row) {
                        double dot = 0.0;
                        const double* l_row = &L[row * n_names];
                        for (std::size_t col = 0; col <= row; ++col) {
                            dot += l_row[col] * z_ind[col];
                        }
                        z_corr[row] = dot;

                        const double u_i =
                            (config.copula == CopulaType::StudentT)
                                ? mc::student_t_cdf(dot * inv_sqrt_w, config.t_df)
                                : mc::norm_cdf(dot);
                        const double tau = invert_hazard(entities[row], u_i);
                        events[row] = {tau, row};
                        if (tau <= 1.0) local.def_1y[row] += 1.0;
                        if (tau <= 5.0) local.def_5y[row] += 1.0;
                    }

                    std::sort(
                        events.begin(),
                        events.end(),
                        [](const auto& a, const auto& b) noexcept { return a.first < b.first; }
                    );

                    for (std::size_t k = 0; k < n_names; ++k) {
                        const double tau_k = events[k].first;
                        const std::size_t name_k = events[k].second;
                        if (tau_k <= config.maturity_years) {
                            local.dl_sum[k] += entities[name_k].lgd * discount_factor_at(zc, tau_k);
                        }

                        const double stop_t = std::min(tau_k, config.maturity_years);
                        double pl_unit = 0.0;
                        for (std::size_t q = 0; q < pay_t_curr.size(); ++q) {
                            const double tp = pay_t_prev[q];
                            const double tc = pay_t_curr[q];
                            if (stop_t > tc) {
                                pl_unit += (tc - tp) * pay_df[q];
                            } else {
                                if (stop_t > tp) {
                                    pl_unit += (stop_t - tp) * discount_factor_at(zc, stop_t);
                                }
                                break;
                            }
                        }
                        local.pl_sum[k] += pl_unit;
                    }
                    ++local.count;
                }
            });
        }
    }

    BasketCdsResult out{};
    out.n_sims = n_sims;
    out.threads_used = threads;
    out.kth_fair_spreads_bps.assign(n_names, 0.0);
    out.kth_pv_protection.assign(n_names, 0.0);
    out.kth_pv_annuity.assign(n_names, 0.0);
    out.marginal_1y_def_rates.assign(n_names, 0.0);
    out.marginal_5y_def_rates.assign(n_names, 0.0);

    std::size_t total_count = 0;
    for (const auto& a : acc) {
        total_count += a.count;
        for (std::size_t k = 0; k < n_names; ++k) {
            out.kth_pv_protection[k] += a.dl_sum[k];
            out.kth_pv_annuity[k] += a.pl_sum[k];
            out.marginal_1y_def_rates[k] += a.def_1y[k];
            out.marginal_5y_def_rates[k] += a.def_5y[k];
        }
    }

    const double inv_n = 1.0 / static_cast<double>(total_count);
    for (std::size_t k = 0; k < n_names; ++k) {
        out.kth_pv_protection[k] *= inv_n;
        out.kth_pv_annuity[k] *= inv_n;
        out.marginal_1y_def_rates[k] *= inv_n;
        out.marginal_5y_def_rates[k] *= inv_n;
        out.kth_fair_spreads_bps[k] =
            (out.kth_pv_annuity[k] > 1e-12)
                ? (10'000.0 * out.kth_pv_protection[k] / out.kth_pv_annuity[k])
                : 0.0;
    }

    const auto t1 = std::chrono::steady_clock::now();
    out.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    return out;
}

}  // namespace

CdsBootstrapResult bootstrap_cds_curve(const CdsCurveSpec& spec) {
    const std::size_t n = spec.maturities.size();
    if (n == 0 || spec.spreads_bps.size() != n || spec.discount_factors.size() != n) {
        throw std::invalid_argument("CdsCurveSpec vectors must be non-empty and identically sized");
    }
    if (spec.recovery_rate < 0.0 || spec.recovery_rate >= 1.0) {
        throw std::invalid_argument("recovery_rate must lie in [0, 1)");
    }

    const double lgd = 1.0 - spec.recovery_rate;
    std::vector<double> dt(n);
    for (std::size_t i = 0; i < n; ++i) {
        const double prev = (i == 0) ? 0.0 : spec.maturities[i - 1];
        dt[i] = spec.maturities[i] - prev;
        if (dt[i] <= 0.0 || spec.discount_factors[i] <= 0.0 || spec.spreads_bps[i] <= 0.0) {
            throw std::invalid_argument("Invalid maturities, discount factors, or spreads in CdsCurveSpec");
        }
    }

    CdsBootstrapResult res;
    res.survival_probs.assign(n + 1, 0.0);
    res.hazard_rates.assign(n, 0.0);
    res.survival_probs[0] = 1.0;

    const double s0 = spec.spreads_bps[0] * 1e-4;
    res.survival_probs[1] =
        (lgd * spec.discount_factors[0]) /
        (lgd * spec.discount_factors[0] + s0 * dt[0] * spec.discount_factors[0]);

    for (std::size_t k = 1; k < n; ++k) {
        const double sk = spec.spreads_bps[k] * 1e-4;
        double accrued = 0.0;
        for (std::size_t i = 0; i < k; ++i) {
            const double prot_i = lgd * spec.discount_factors[i] * (res.survival_probs[i] - res.survival_probs[i + 1]);
            const double prem_i = sk * dt[i] * spec.discount_factors[i] * res.survival_probs[i + 1];
            accrued += (prot_i - prem_i);
        }
        const double denom = lgd * spec.discount_factors[k] + sk * dt[k] * spec.discount_factors[k];
        const double numer = lgd * spec.discount_factors[k] * res.survival_probs[k] + accrued;
        res.survival_probs[k + 1] = numer / denom;
        if (res.survival_probs[k + 1] <= 0.0 || res.survival_probs[k + 1] >= res.survival_probs[k]) {
            throw std::domain_error("Bootstrapped survival curve is non-monotonic or non-positive");
        }
    }

    for (std::size_t i = 0; i < n; ++i) {
        res.hazard_rates[i] = -std::log(res.survival_probs[i + 1] / res.survival_probs[i]) / dt[i];
    }
    return res;
}

std::vector<double> cholesky_decompose(std::size_t n, std::span<const double> matrix_flat) {
    if (n == 0 || matrix_flat.size() != n * n) {
        throw std::invalid_argument("cholesky_decompose: matrix size mismatch");
    }
    std::vector<double> l(n * n, 0.0);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t j = 0; j <= i; ++j) {
            double sum = matrix_flat[i * n + j];
            for (std::size_t k = 0; k < j; ++k) {
                sum -= l[i * n + k] * l[j * n + k];
            }
            if (i == j) {
                if (sum <= 1e-14) {
                    throw std::invalid_argument("Correlation matrix is not strictly positive definite");
                }
                l[i * n + j] = std::sqrt(sum);
            } else {
                l[i * n + j] = sum / l[j * n + j];
            }
        }
    }
    return l;
}

void simulate_copula_default_times_batch(
    const BasketCdsConfig& config,
    std::span<double> out_default_times,
    std::size_t n_sims,
    std::uint64_t seed,
    unsigned n_threads,
    bool use_sobol
) {
    validate_basket_config(config, use_sobol);
    std::vector<CompiledEntity> entities;
    entities.reserve(config.name_curves.size());
    for (const auto& spec : config.name_curves) {
        entities.push_back(compile_entity(spec));
    }
    run_default_times_workers(
        entities, config.corr_matrix_flat, out_default_times, n_sims, config.copula, config.t_df,
        seed, n_threads, use_sobol
    );
}

void simulate_hazard_copula_default_times(
    std::span<const double> maturities,
    std::span<const double> hazard_rates_flat,
    std::size_t n_names,
    std::span<const double> corr_matrix_flat,
    std::span<double> out_default_times,
    std::size_t n_sims,
    CopulaType copula,
    double t_df,
    std::uint64_t seed,
    unsigned n_threads,
    bool use_sobol
) {
    const std::size_t m = maturities.size();
    if (n_names == 0 || m == 0 || hazard_rates_flat.size() != n_names * m) {
        throw std::invalid_argument("simulate_hazard_copula_default_times: dimension mismatch");
    }
    if (copula == CopulaType::StudentT && t_df <= 0.0) {
        throw std::invalid_argument("Student-t Copula requires t_df > 0");
    }
    std::vector<CompiledEntity> entities;
    entities.reserve(n_names);
    for (std::size_t i = 0; i < n_names; ++i) {
        entities.push_back(compile_from_lambdas(maturities, hazard_rates_flat.subspan(i * m, m), 0.5));
    }
    run_default_times_workers(
        entities, corr_matrix_flat, out_default_times, n_sims, copula, t_df, seed, n_threads, use_sobol
    );
}

BasketCdsResult price_basket_cds_mc(
    const BasketCdsConfig& config,
    std::size_t n_sims,
    std::uint64_t seed,
    unsigned n_threads,
    bool use_sobol,
    bool compute_cs01
) {
    validate_basket_config(config, use_sobol);
    if (n_sims == 0) {
        throw std::invalid_argument("n_sims must be positive");
    }

    const auto t_start = std::chrono::steady_clock::now();
    BasketCdsResult base = run_basket_pricing_internal(config, n_sims, seed, n_threads, use_sobol);

    if (compute_cs01) {
        const std::size_t n_names = config.name_curves.size();
        base.cs01_by_name_bps.assign(n_names, 0.0);
        BasketCdsConfig bumped = config;

        for (std::size_t j = 0; j < n_names; ++j) {
            bumped.name_curves[j] = config.name_curves[j];
            for (double& s : bumped.name_curves[j].spreads_bps) {
                s += 1.0;  // +1 bp parallel par spread bump for entity j
            }
            const BasketCdsResult res_j = run_basket_pricing_internal(
                bumped, n_sims, seed, n_threads, use_sobol
            );
            base.cs01_by_name_bps[j] = res_j.kth_fair_spreads_bps[0] - base.kth_fair_spreads_bps[0];
            bumped.name_curves[j] = config.name_curves[j];
        }
    }

    const auto t_end = std::chrono::steady_clock::now();
    base.elapsed_ms = std::chrono::duration<double, std::milli>(t_end - t_start).count();
    return base;
}

}  // namespace quant_cpp::credit
