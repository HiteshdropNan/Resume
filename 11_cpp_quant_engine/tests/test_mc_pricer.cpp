#include "test_assert.hpp"
#include "quant_cpp/mc/bsm.hpp"
#include "quant_cpp/mc/heston_mc.hpp"

#include <cmath>
#include <iostream>
#include <vector>

using namespace quant_cpp::mc;

void test_bsm_put_call_parity_and_greeks() {
    const double S = 105.0;
    const double K = 100.0;
    const double r = 0.05;
    const double T = 0.75;
    const double sigma = 0.24;

    const auto call_g = bsm_greeks(S, K, r, T, sigma, OptionType::Call);
    const auto put_g = bsm_greeks(S, K, r, T, sigma, OptionType::Put);

    // Put-Call Parity: C - P = S - K * exp(-rT)
    const double parity_lhs = call_g.price - put_g.price;
    const double parity_rhs = S - K * std::exp(-r * T);
    QUANT_TEST_CHECK(std::abs(parity_lhs - parity_rhs) < 1e-11);

    // Finite-difference check on Delta and Gamma
    const double h = 1e-4;
    const double c_up = bsm_price(S + h, K, r, T, sigma, OptionType::Call);
    const double c_dn = bsm_price(S - h, K, r, T, sigma, OptionType::Call);
    const double fd_delta = (c_up - c_dn) / (2.0 * h);
    const double fd_gamma = (c_up - 2.0 * call_g.price + c_dn) / (h * h);
    QUANT_TEST_CHECK(std::abs(fd_delta - call_g.delta) < 1e-7);
    QUANT_TEST_CHECK(std::abs(fd_gamma - call_g.gamma) < 1e-5);
    QUANT_TEST_CHECK(std::abs((call_g.delta - put_g.delta) - 1.0) < 1e-12);
}

void test_bsm_implied_vol_round_trip() {
    for (double target_vol : {0.05, 0.18, 0.42, 0.85, 1.40}) {
        for (OptionType type : {OptionType::Call, OptionType::Put}) {
            const double px = bsm_price(100.0, 108.0, 0.04, 0.5, target_vol, type);
            const double solved = bsm_implied_vol(px, 100.0, 108.0, 0.04, 0.5, type);
            QUANT_TEST_CHECK(std::abs(solved - target_vol) < 1e-9);
        }
    }
    // Invalid price below intrinsic returns NaN
    QUANT_TEST_CHECK(std::isnan(bsm_implied_vol(5.0, 110.0, 100.0, 0.0, 1.0, OptionType::Call)));
}

void test_bsm_batch_parallel_consistency() {
    QUANT_TEST_CHECK(bsm_avx2_fma_enabled());

    // Odd size (8195) exercises AVX2 4-wide chunks, scalar tail, boundaries, Calls & Puts
    constexpr std::size_t kN = 8195;
    std::vector<double> S(kN), K(kN), r(kN), T(kN), vol(kN);
    for (std::size_t i = 0; i < kN; ++i) {
        const double frac = static_cast<double>(i) / static_cast<double>(kN);
        S[i] = 60.0 + 80.0 * frac;
        K[i] = 140.0 - 80.0 * frac;
        r[i] = -0.01 + 0.12 * frac;
        T[i] = 0.05 + 3.0 * frac;
        vol[i] = 0.08 + 0.90 * frac;
    }
    // Include degenerate boundary lanes inside SIMD chunks
    T[5] = 0.0;
    vol[6] = 0.0;

    std::vector<double> call_1t(kN), call_4t(kN), put_4t(kN);
    bsm_price_batch(S, K, r, T, vol, call_1t, OptionType::Call, 1);
    bsm_price_batch(S, K, r, T, vol, call_4t, OptionType::Call, 4);
    bsm_price_batch(S, K, r, T, vol, put_4t, OptionType::Put, 4);

    for (std::size_t i = 0; i < kN; ++i) {
        const double ref_call = bsm_price(S[i], K[i], r[i], T[i], vol[i], OptionType::Call);
        const double ref_put = bsm_price(S[i], K[i], r[i], T[i], vol[i], OptionType::Put);
        QUANT_TEST_CHECK(std::abs(call_1t[i] - ref_call) < 1e-11);
        QUANT_TEST_CHECK(std::abs(call_4t[i] - ref_call) < 1e-11);
        QUANT_TEST_CHECK(std::abs(put_4t[i] - ref_put) < 1e-11);
    }

    // Regular points IV round-trip on AVX2 batch prices
    constexpr std::size_t kIvN = 4096;
    std::vector<double> iv_S(kIvN, 100.0), iv_K(kIvN), iv_r(kIvN, 0.05), iv_T(kIvN, 1.0),
        iv_vol(kIvN, 0.25), iv_px(kIvN), iv_solved(kIvN);
    for (std::size_t i = 0; i < kIvN; ++i) {
        iv_K[i] = 75.0 + 50.0 * (static_cast<double>(i) / static_cast<double>(kIvN));
    }
    bsm_price_batch(iv_S, iv_K, iv_r, iv_T, iv_vol, iv_px, OptionType::Call, 4);
    bsm_implied_vol_batch(iv_px, iv_S, iv_K, iv_r, iv_T, iv_solved, OptionType::Call, 4);
    for (std::size_t i = 0; i < kIvN; ++i) {
        QUANT_TEST_CHECK(std::abs(iv_solved[i] - 0.25) < 1e-8);
    }
}

void test_heston_mc_and_delta_hedge() {
    HestonParams p{};
    QUANT_TEST_CHECK(p.satisfies_feller());

    // Benchmark reference from Heston (1993) Fourier analytical pricer: ~$8.4614
    const auto mc_anti = heston_mc_price(p, 50'000, 100, 42, 4, true);
    const auto mc_raw = heston_mc_price(p, 50'000, 100, 42, 4, false);
    QUANT_TEST_CHECK(std::abs(mc_anti.price - 8.4614) < 0.15);
    QUANT_TEST_CHECK(mc_anti.std_error < mc_raw.std_error);

    // Deterministic reproducibility across identical seed & thread count
    const auto mc_repeat = heston_mc_price(p, 50'000, 100, 42, 4, true);
    QUANT_TEST_CHECK(std::abs(mc_anti.price - mc_repeat.price) < 1e-12);

    const auto hedge = heston_dynamic_delta_hedge_mc(p, mc_anti.price, 2'000, 52, 42, 4);
    QUANT_TEST_CHECK(hedge.std_pnl_error > 0.0);
    QUANT_TEST_CHECK(std::abs(hedge.mean_pnl_error) < 0.30);
}

int main() {
    test_bsm_put_call_parity_and_greeks();
    test_bsm_implied_vol_round_trip();
    test_bsm_batch_parallel_consistency();
    test_heston_mc_and_delta_hedge();
    std::cout << "All mc_pricer pure C++20 unit tests passed.\n";
    return 0;
}
