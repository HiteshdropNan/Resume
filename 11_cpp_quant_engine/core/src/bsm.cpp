#include "quant_cpp/mc/bsm.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

#if defined(__AVX2__) && defined(__FMA__)
#include <immintrin.h>
#endif

namespace quant_cpp::mc {

namespace {

inline constexpr double kInvSqrt2 = 0.70710678118654752440;
inline constexpr double kInvSqrt2Pi = 0.39894228040143267794;
inline constexpr double kPi = 3.14159265358979323846;

[[nodiscard]] unsigned resolve_threads(unsigned requested, std::size_t n_items) noexcept {
    if (n_items < 4096) return 1;
    unsigned t = (requested == 0) ? std::thread::hardware_concurrency() : requested;
    return (t == 0) ? 1U : t;
}

#if defined(__AVX2__) && defined(__FMA__)

[[nodiscard]] inline __m256d exp_avx2(__m256d x) noexcept {
    const __m256d exp_hi = _mm256_set1_pd(709.0);
    const __m256d exp_lo = _mm256_set1_pd(-708.0);
    const __m256d inv_ln2 = _mm256_set1_pd(1.44269504088896340736);
    const __m256d ln2_hi = _mm256_set1_pd(0.693147180369123816490);
    const __m256d ln2_lo = _mm256_set1_pd(1.90821492927058770002e-10);

    const __m256d clamped = _mm256_max_pd(_mm256_min_pd(x, exp_hi), exp_lo);
    const __m256d fn =
        _mm256_round_pd(_mm256_mul_pd(clamped, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256d r = _mm256_fnmadd_pd(fn, ln2_hi, clamped);
    r = _mm256_fnmadd_pd(fn, ln2_lo, r);

    // Degree-12 Taylor polynomial for exp(r), |r| <= ln(2)/2 (< 6e-15 truncation error)
    __m256d poly = _mm256_set1_pd(1.0 / 479001600.0);
    poly = _mm256_fmadd_pd(poly, r, _mm256_set1_pd(1.0 / 39916800.0));
    poly = _mm256_fmadd_pd(poly, r, _mm256_set1_pd(1.0 / 3628800.0));
    poly = _mm256_fmadd_pd(poly, r, _mm256_set1_pd(1.0 / 362880.0));
    poly = _mm256_fmadd_pd(poly, r, _mm256_set1_pd(1.0 / 40320.0));
    poly = _mm256_fmadd_pd(poly, r, _mm256_set1_pd(1.0 / 5040.0));
    poly = _mm256_fmadd_pd(poly, r, _mm256_set1_pd(1.0 / 720.0));
    poly = _mm256_fmadd_pd(poly, r, _mm256_set1_pd(1.0 / 120.0));
    poly = _mm256_fmadd_pd(poly, r, _mm256_set1_pd(1.0 / 24.0));
    poly = _mm256_fmadd_pd(poly, r, _mm256_set1_pd(1.0 / 6.0));
    poly = _mm256_fmadd_pd(poly, r, _mm256_set1_pd(0.5));
    poly = _mm256_fmadd_pd(poly, r, _mm256_set1_pd(1.0));
    poly = _mm256_fmadd_pd(poly, r, _mm256_set1_pd(1.0));

    const __m128i n32 = _mm256_cvtpd_epi32(fn);
    const __m256i n64 = _mm256_cvtepi32_epi64(n32);
    const __m256i bias = _mm256_set1_epi64x(1023);
    const __m256i pow2n_i = _mm256_slli_epi64(_mm256_add_epi64(n64, bias), 52);
    const __m256d res = _mm256_mul_pd(poly, _mm256_castsi256_pd(pow2n_i));

    const __m256d underflow = _mm256_cmp_pd(x, exp_lo, _CMP_LE_OQ);
    return _mm256_andnot_pd(underflow, res);
}

[[nodiscard]] inline __m256d log_avx2(__m256d x) noexcept {
    const __m256i mant_mask = _mm256_set1_epi64x(0x000fffffffffffffLL);
    const __m256i exp_zero_bits = _mm256_set1_epi64x(0x3ff0000000000000LL);
    const __m256i bias = _mm256_set1_epi64x(1023);
    const __m256i one_i64 = _mm256_set1_epi64x(1);
    const __m256i i64_magic = _mm256_set1_epi64x(0x4338000000000000LL);
    const __m256d i64_sub = _mm256_castsi256_pd(i64_magic);

    const __m256d sqrt2 = _mm256_set1_pd(1.41421356237309504880);
    const __m256d half = _mm256_set1_pd(0.5);
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d two = _mm256_set1_pd(2.0);
    const __m256d ln2_hi = _mm256_set1_pd(0.693147180369123816490);
    const __m256d ln2_lo = _mm256_set1_pd(1.90821492927058770002e-10);

    const __m256i xi = _mm256_castpd_si256(x);
    __m256i e = _mm256_sub_epi64(_mm256_srli_epi64(xi, 52), bias);
    __m256d m = _mm256_castsi256_pd(_mm256_or_si256(_mm256_and_si256(xi, mant_mask), exp_zero_bits));

    const __m256d gt_sqrt2 = _mm256_cmp_pd(m, sqrt2, _CMP_GT_OQ);
    m = _mm256_blendv_pd(m, _mm256_mul_pd(m, half), gt_sqrt2);
    e = _mm256_add_epi64(e, _mm256_and_si256(_mm256_castpd_si256(gt_sqrt2), one_i64));

    const __m256d e_dbl = _mm256_sub_pd(_mm256_castsi256_pd(_mm256_add_epi64(e, i64_magic)), i64_sub);

    // m in [sqrt(0.5), sqrt(2)] => |u| <= 0.17158 => degree-17 odd series is ~5e-16 accurate
    const __m256d u = _mm256_div_pd(_mm256_sub_pd(m, one), _mm256_add_pd(m, one));
    const __m256d u2 = _mm256_mul_pd(u, u);

    __m256d poly = _mm256_set1_pd(1.0 / 17.0);
    poly = _mm256_fmadd_pd(poly, u2, _mm256_set1_pd(1.0 / 15.0));
    poly = _mm256_fmadd_pd(poly, u2, _mm256_set1_pd(1.0 / 13.0));
    poly = _mm256_fmadd_pd(poly, u2, _mm256_set1_pd(1.0 / 11.0));
    poly = _mm256_fmadd_pd(poly, u2, _mm256_set1_pd(1.0 / 9.0));
    poly = _mm256_fmadd_pd(poly, u2, _mm256_set1_pd(1.0 / 7.0));
    poly = _mm256_fmadd_pd(poly, u2, _mm256_set1_pd(1.0 / 5.0));
    poly = _mm256_fmadd_pd(poly, u2, _mm256_set1_pd(1.0 / 3.0));
    poly = _mm256_fmadd_pd(poly, u2, one);

    const __m256d ln_m = _mm256_mul_pd(_mm256_mul_pd(two, u), poly);
    return _mm256_fmadd_pd(e_dbl, ln2_hi, _mm256_fmadd_pd(e_dbl, ln2_lo, ln_m));
}

[[nodiscard]] inline __m256d norm_cdf_avx2(__m256d x) noexcept {
    static constexpr std::array<double, 10> kErfP1 = {
        1.12837916709551234e+00, -3.76126389032881536e-01, 1.12837916788594686e-01,
        -2.68661728898020556e-02, 5.22401000837142537e-03, -8.55098060132756404e-04,
        1.21836203154863026e-04, -1.85384504444401952e-05, 7.11447615172816947e-06,
        -3.59082592087258496e-06,
    };
    static constexpr std::array<double, 21> kErfcCheb = {
        3.17839919920686664e-01, 2.38889285659432987e-01, 1.25167862373260236e-02,
        -1.39899557542467524e-03, -6.47289093309330696e-05, 2.40763869357360099e-05,
        -1.40558042317883297e-06, -2.87104174615663433e-07, 7.19212216168915480e-08,
        -4.88716422286540584e-09, -9.60963755442662640e-10, 3.15365334534298886e-10,
        -3.64855003127322016e-11, -1.65226034136728147e-12, 1.51197452512982561e-12,
        -2.99412036437315300e-13, 2.15374105931838203e-14, 4.93550773326702170e-15,
        -2.02664783297220258e-15, 3.20308798497576927e-16, -4.42983132890098908e-17,
    };

    const __m256d sign_mask = _mm256_set1_pd(-0.0);
    const __m256d one = _mm256_set1_pd(1.0);
    const __m256d half = _mm256_set1_pd(0.5);
    const __m256d two = _mm256_set1_pd(2.0);
    const __m256d inv_sqrt2 = _mm256_set1_pd(kInvSqrt2);

    const __m256d abs_x = _mm256_andnot_pd(sign_mask, x);
    const __m256d y = _mm256_mul_pd(abs_x, inv_sqrt2);
    const __m256d y2 = _mm256_mul_pd(y, y);

    // Branch 1: y in [0, 0.6] -> erf(y) = y * P1(y^2)
    __m256d p1 = _mm256_set1_pd(kErfP1[9]);
    for (int k = 8; k >= 0; --k) {
        p1 = _mm256_fmadd_pd(p1, y2, _mm256_set1_pd(kErfP1[static_cast<std::size_t>(k)]));
    }
    const __m256d erf_lo = _mm256_mul_pd(y, p1);
    const __m256d erfc_lo = _mm256_sub_pd(one, erf_lo);

    // Branch 2: y in (0.6, 6.0] -> erfc(y) = exp(-y^2) * Clenshaw(w)
    const __m256d t_mid = _mm256_set1_pd(7.67857142857142794e-01);
    const __m256d t_scale = _mm256_set1_pd(2.07407407407407396e+00);
    const __m256d t = _mm256_div_pd(two, _mm256_add_pd(one, y));
    const __m256d w = _mm256_mul_pd(_mm256_sub_pd(t, t_mid), t_scale);
    const __m256d two_w = _mm256_add_pd(w, w);

    __m256d b1 = _mm256_setzero_pd();
    __m256d b2 = _mm256_setzero_pd();
    for (int k = 20; k >= 1; --k) {
        const __m256d bk = _mm256_sub_pd(
            _mm256_fmadd_pd(two_w, b1, _mm256_set1_pd(kErfcCheb[static_cast<std::size_t>(k)])),
            b2
        );
        b2 = b1;
        b1 = bk;
    }
    const __m256d scaled_erfc = _mm256_sub_pd(_mm256_fmadd_pd(w, b1, _mm256_set1_pd(kErfcCheb[0])), b2);
    const __m256d exp_neg_y2 = exp_avx2(_mm256_xor_pd(y2, sign_mask));
    __m256d erfc_hi = _mm256_mul_pd(exp_neg_y2, scaled_erfc);

    // Beyond y = 6.0 (|x| > 8.485), 0.5 * erfc(y) < 1.1e-17 < 0.5 * DBL_EPSILON
    const __m256d beyond_tail = _mm256_cmp_pd(y, _mm256_set1_pd(6.0), _CMP_GT_OQ);
    erfc_hi = _mm256_andnot_pd(beyond_tail, erfc_hi);

    const __m256d is_lo = _mm256_cmp_pd(y, _mm256_set1_pd(0.6), _CMP_LE_OQ);
    const __m256d erfc_y = _mm256_blendv_pd(erfc_hi, erfc_lo, is_lo);

    const __m256d phi_neg = _mm256_mul_pd(half, erfc_y);
    const __m256d phi_pos = _mm256_sub_pd(one, phi_neg);
    return _mm256_blendv_pd(phi_pos, phi_neg, x);
}

void bsm_price_chunk_avx2(
    const double* spots,
    const double* strikes,
    const double* rates,
    const double* maturities,
    const double* vols,
    double* out,
    std::size_t begin,
    std::size_t end,
    OptionType type
) noexcept {
    const __m256d zero = _mm256_setzero_pd();
    const __m256d half = _mm256_set1_pd(0.5);
    const __m256d sign_mask = _mm256_set1_pd(-0.0);
    const __m256d max_df_arg = _mm256_set1_pd(700.0);

    std::size_t i = begin;
    for (; i + 4 <= end; i += 4) {
        const __m256d S = _mm256_loadu_pd(spots + i);
        const __m256d K = _mm256_loadu_pd(strikes + i);
        const __m256d r = _mm256_loadu_pd(rates + i);
        const __m256d T = _mm256_loadu_pd(maturities + i);
        const __m256d sigma = _mm256_loadu_pd(vols + i);

        const __m256d rt = _mm256_mul_pd(r, T);
        const __m256d abs_rt = _mm256_andnot_pd(sign_mask, rt);
        const __m256d valid_pos = _mm256_and_pd(
            _mm256_and_pd(_mm256_cmp_pd(S, zero, _CMP_GT_OQ), _mm256_cmp_pd(K, zero, _CMP_GT_OQ)),
            _mm256_and_pd(_mm256_cmp_pd(T, zero, _CMP_GT_OQ), _mm256_cmp_pd(sigma, zero, _CMP_GT_OQ))
        );
        const __m256d valid_rt = _mm256_cmp_pd(abs_rt, max_df_arg, _CMP_LE_OQ);
        if (_mm256_movemask_pd(_mm256_and_pd(valid_pos, valid_rt)) != 0xF) [[unlikely]] {
            for (std::size_t j = 0; j < 4; ++j) {
                out[i + j] = bsm_price(
                    spots[i + j], strikes[i + j], rates[i + j], maturities[i + j], vols[i + j], type
                );
            }
            continue;
        }

        const __m256d sqrt_T = _mm256_sqrt_pd(T);
        const __m256d vol_sqrt_T = _mm256_mul_pd(sigma, sqrt_T);
        const __m256d log_sk = log_avx2(_mm256_div_pd(S, K));
        const __m256d var_rate = _mm256_fmadd_pd(half, _mm256_mul_pd(sigma, sigma), r);
        const __m256d d1 = _mm256_div_pd(_mm256_fmadd_pd(var_rate, T, log_sk), vol_sqrt_T);
        const __m256d d2 = _mm256_sub_pd(d1, vol_sqrt_T);
        const __m256d df = exp_avx2(_mm256_xor_pd(rt, sign_mask));

        __m256d px;
        if (type == OptionType::Call) {
            const __m256d cdf1 = norm_cdf_avx2(d1);
            const __m256d cdf2 = norm_cdf_avx2(d2);
            px = _mm256_fmsub_pd(S, cdf1, _mm256_mul_pd(_mm256_mul_pd(K, df), cdf2));
        } else {
            const __m256d cdf_neg1 = norm_cdf_avx2(_mm256_xor_pd(d1, sign_mask));
            const __m256d cdf_neg2 = norm_cdf_avx2(_mm256_xor_pd(d2, sign_mask));
            px = _mm256_fmsub_pd(_mm256_mul_pd(K, df), cdf_neg2, _mm256_mul_pd(S, cdf_neg1));
        }
        px = _mm256_max_pd(px, zero);
        _mm256_storeu_pd(out + i, px);
    }

    for (; i < end; ++i) {
        out[i] = bsm_price(spots[i], strikes[i], rates[i], maturities[i], vols[i], type);
    }
}

#endif  // defined(__AVX2__) && defined(__FMA__)

}  // namespace

bool bsm_avx2_fma_enabled() noexcept {
#if defined(__AVX2__) && defined(__FMA__)
    return true;
#else
    return false;
#endif
}

double norm_cdf(double x) noexcept {
    return 0.5 * std::erfc(-x * kInvSqrt2);
}

double norm_pdf(double x) noexcept {
    return kInvSqrt2Pi * std::exp(-0.5 * x * x);
}

double bsm_price(
    double S, double K, double r, double T, double sigma, OptionType type
) noexcept {
    if (T <= 0.0 || sigma <= 0.0) {
        const double df = std::exp(-r * std::max(T, 0.0));
        if (type == OptionType::Call) return std::max(0.0, S - K * df);
        return std::max(0.0, K * df - S);
    }
    const double sqrt_T = std::sqrt(T);
    const double vol_sqrt_T = sigma * sqrt_T;
    const double d1 = (std::log(S / K) + (r + 0.5 * sigma * sigma) * T) / vol_sqrt_T;
    const double d2 = d1 - vol_sqrt_T;
    const double df = std::exp(-r * T);

    if (type == OptionType::Call) {
        return S * norm_cdf(d1) - K * df * norm_cdf(d2);
    }
    return K * df * norm_cdf(-d2) - S * norm_cdf(-d1);
}

BsmGreeks bsm_greeks(
    double S, double K, double r, double T, double sigma, OptionType type
) noexcept {
    BsmGreeks g{};
    if (T <= 0.0 || sigma <= 0.0) {
        g.price = bsm_price(S, K, r, T, sigma, type);
        if (type == OptionType::Call) {
            g.delta = (S > K) ? 1.0 : 0.0;
        } else {
            g.delta = (S < K) ? -1.0 : 0.0;
        }
        return g;
    }

    const double sqrt_T = std::sqrt(T);
    const double vol_sqrt_T = sigma * sqrt_T;
    const double d1 = (std::log(S / K) + (r + 0.5 * sigma * sigma) * T) / vol_sqrt_T;
    const double d2 = d1 - vol_sqrt_T;
    const double df = std::exp(-r * T);
    const double pdf_d1 = norm_pdf(d1);
    const double cdf_d1 = norm_cdf(d1);
    const double cdf_d2 = norm_cdf(d2);

    g.gamma = pdf_d1 / (S * vol_sqrt_T);
    g.vega = S * pdf_d1 * sqrt_T;

    if (type == OptionType::Call) {
        g.price = S * cdf_d1 - K * df * cdf_d2;
        g.delta = cdf_d1;
        g.theta = -(S * pdf_d1 * sigma) / (2.0 * sqrt_T) - r * K * df * cdf_d2;
        g.rho = K * T * df * cdf_d2;
    } else {
        const double cdf_neg_d1 = 1.0 - cdf_d1;
        const double cdf_neg_d2 = 1.0 - cdf_d2;
        g.price = K * df * cdf_neg_d2 - S * cdf_neg_d1;
        g.delta = cdf_d1 - 1.0;
        g.theta = -(S * pdf_d1 * sigma) / (2.0 * sqrt_T) + r * K * df * cdf_neg_d2;
        g.rho = -K * T * df * cdf_neg_d2;
    }
    return g;
}

double bsm_implied_vol(
    double market_price,
    double S,
    double K,
    double r,
    double T,
    OptionType type,
    double tol,
    int max_iter
) noexcept {
    if (S <= 0.0 || K <= 0.0 || T <= 0.0) {
        return std::numeric_limits<double>::quiet_NaN();
    }

    const double df = std::exp(-r * T);
    const double lower = (type == OptionType::Call)
                             ? std::max(0.0, S - K * df)
                             : std::max(0.0, K * df - S);
    const double upper = (type == OptionType::Call) ? S : (K * df);

    if (market_price < lower - 1e-12 || market_price >= upper) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    if (std::abs(market_price - lower) <= 1e-12) {
        return 0.0;
    }

    double lo = 1e-6;
    double hi = 10.0;
    double sigma = std::clamp(std::sqrt(2.0 * kPi / T) * market_price / S, lo + 1e-4, hi - 1e-4);

    for (int iter = 0; iter < max_iter; ++iter) {
        const BsmGreeks g = bsm_greeks(S, K, r, T, sigma, type);
        const double diff = g.price - market_price;
        const double price_floor = 1e-13 * std::max(1.0, S);
        if (std::abs(diff) <= price_floor || (g.vega > 1e-12 && std::abs(diff) / g.vega <= tol && std::abs(diff) <= tol)) {
            return sigma;
        }
        if (diff < 0.0) {
            lo = sigma;
        } else {
            hi = sigma;
        }
        if ((hi - lo) <= tol) {
            return 0.5 * (lo + hi);
        }

        const double newton = (g.vega > 1e-12) ? (sigma - diff / g.vega) : -1.0;
        if (newton > lo && newton < hi) {
            sigma = newton;
        } else {
            sigma = 0.5 * (lo + hi);
        }
    }
    return sigma;
}

void bsm_price_batch(
    std::span<const double> spots,
    std::span<const double> strikes,
    std::span<const double> rates,
    std::span<const double> maturities,
    std::span<const double> vols,
    std::span<double> out_prices,
    OptionType type,
    unsigned n_threads
) {
    const std::size_t n = spots.size();
    if (strikes.size() != n || rates.size() != n || maturities.size() != n ||
        vols.size() != n || out_prices.size() != n) {
        throw std::invalid_argument("bsm_price_batch: all spans must have identical length");
    }
    if (n == 0) return;

    const unsigned threads = resolve_threads(n_threads, n);
    if (threads <= 1) {
#if defined(__AVX2__) && defined(__FMA__)
        bsm_price_chunk_avx2(
            spots.data(), strikes.data(), rates.data(), maturities.data(), vols.data(),
            out_prices.data(), 0, n, type
        );
#else
        for (std::size_t i = 0; i < n; ++i) {
            out_prices[i] = bsm_price(spots[i], strikes[i], rates[i], maturities[i], vols[i], type);
        }
#endif
        return;
    }

    std::vector<std::jthread> workers;
    workers.reserve(threads);
    const std::size_t chunk = (n + threads - 1) / threads;
    for (unsigned t = 0; t < threads; ++t) {
        const std::size_t begin = t * chunk;
        const std::size_t end = std::min(n, begin + chunk);
        if (begin >= end) break;
        workers.emplace_back([=]() {
#if defined(__AVX2__) && defined(__FMA__)
            bsm_price_chunk_avx2(
                spots.data(), strikes.data(), rates.data(), maturities.data(), vols.data(),
                out_prices.data(), begin, end, type
            );
#else
            for (std::size_t i = begin; i < end; ++i) {
                out_prices[i] =
                    bsm_price(spots[i], strikes[i], rates[i], maturities[i], vols[i], type);
            }
#endif
        });
    }
}

void bsm_implied_vol_batch(
    std::span<const double> market_prices,
    std::span<const double> spots,
    std::span<const double> strikes,
    std::span<const double> rates,
    std::span<const double> maturities,
    std::span<double> out_vols,
    OptionType type,
    unsigned n_threads
) {
    const std::size_t n = market_prices.size();
    if (spots.size() != n || strikes.size() != n || rates.size() != n ||
        maturities.size() != n || out_vols.size() != n) {
        throw std::invalid_argument("bsm_implied_vol_batch: all spans must have identical length");
    }
    if (n == 0) return;

    const unsigned threads = resolve_threads(n_threads, n);
    if (threads <= 1) {
        for (std::size_t i = 0; i < n; ++i) {
            out_vols[i] =
                bsm_implied_vol(market_prices[i], spots[i], strikes[i], rates[i], maturities[i], type);
        }
        return;
    }

    std::vector<std::jthread> workers;
    workers.reserve(threads);
    const std::size_t chunk = (n + threads - 1) / threads;
    for (unsigned t = 0; t < threads; ++t) {
        const std::size_t begin = t * chunk;
        const std::size_t end = std::min(n, begin + chunk);
        if (begin >= end) break;
        workers.emplace_back([=]() {
            for (std::size_t i = begin; i < end; ++i) {
                out_vols[i] = bsm_implied_vol(
                    market_prices[i], spots[i], strikes[i], rates[i], maturities[i], type
                );
            }
        });
    }
}

}  // namespace quant_cpp::mc
