#include "quant_cpp/mc/bsm.hpp"
#include "quant_cpp/mc/heston_mc.hpp"

#include <chrono>
#include <iomanip>
#include <iostream>
#include <thread>
#include <vector>

using namespace quant_cpp::mc;

int main() {
    const HestonParams p{};
    constexpr std::size_t kPaths = 100'000;
    constexpr std::size_t kSteps = 100;

    std::cout << std::fixed << std::setprecision(2);
    std::cout << "=== Heston Monte Carlo std::jthread Scaling Benchmark (" << kPaths << " paths x "
              << kSteps << " steps) ===\n";

    const unsigned max_hw = std::max(1U, std::thread::hardware_concurrency());
    double single_ms = 0.0;
    for (unsigned t : {1U, 2U, 4U, max_hw}) {
        if (t > max_hw) continue;
        const auto res = heston_mc_price(p, kPaths, kSteps, 42, t, true);
        if (t == 1U) single_ms = res.elapsed_ms;
        const double paths_per_sec =
            static_cast<double>(res.n_paths) / (res.elapsed_ms * 1e-3);
        const double speedup = (res.elapsed_ms > 0.0) ? (single_ms / res.elapsed_ms) : 1.0;
        std::cout << "Threads=" << std::setw(2) << res.threads_used
                  << " | Price=$" << res.price << " +/- " << res.std_error
                  << " | Time=" << std::setw(7) << res.elapsed_ms << " ms"
                  << " | Throughput=" << std::setw(6) << (paths_per_sec / 1e6) << " M paths/s"
                  << " | Scaling=" << speedup << "x\n";
    }

    const auto hedge = heston_dynamic_delta_hedge_mc(p, 8.4614, 10'000, 52, 42, 0);
    std::cout << "\nDynamic Delta Hedge (10,000 paths x 52 weekly steps): "
              << hedge.elapsed_ms << " ms | Mean Err=$" << hedge.mean_pnl_error
              << " | Tracking Std=$" << hedge.std_pnl_error << "\n";

    constexpr std::size_t kBatch = 200'000;
    std::vector<double> S(kBatch, 100.0), K(kBatch), r(kBatch, 0.05), T(kBatch, 1.0),
        vol(kBatch, 0.25), prices(kBatch), ivs(kBatch);
    for (std::size_t i = 0; i < kBatch; ++i) {
        K[i] = 70.0 + 60.0 * (static_cast<double>(i) / static_cast<double>(kBatch));
    }

    const auto b0 = std::chrono::steady_clock::now();
    bsm_price_batch(S, K, r, T, vol, prices, OptionType::Call, 0);
    const auto b1 = std::chrono::steady_clock::now();
    bsm_implied_vol_batch(prices, S, K, r, T, ivs, OptionType::Call, 0);
    const auto b2 = std::chrono::steady_clock::now();

    std::cout << "BSM Batch Price (" << kBatch << " options): "
              << std::chrono::duration<double, std::milli>(b1 - b0).count() << " ms\n";
    std::cout << "BSM Batch Implied Vol (" << kBatch << " options): "
              << std::chrono::duration<double, std::milli>(b2 - b1).count() << " ms\n";
    return 0;
}
