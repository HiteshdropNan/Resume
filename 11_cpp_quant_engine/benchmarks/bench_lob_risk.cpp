#include "quant_cpp/lob/order_book.hpp"
#include "quant_cpp/lob/risk_gate.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <vector>

using namespace quant_cpp::lob;

int main() {
    constexpr std::size_t kWarmup = 20'000;
    constexpr std::size_t kIterations = 200'000;

    OrderBook book({.min_price_ticks = 9'500, .max_price_ticks = 10'500, .max_orders = 131'072});
    PreTradeRiskGate gate(RiskConfig{
        .tick_size = 0.01,
        .max_order_qty = 10'000,
        .max_order_notional = 5'000'000.0,
        .price_collar_bps = 500.0,
        .max_net_position = 10'000'000,
        .max_gross_position = 10'000'000,
        .max_drawdown = 10'000'000.0,
        .max_orders_per_window = 10'000,
        .rate_window_ns = 1'000'000ULL,
    });

    auto make_req = [](std::size_t i) -> OrderRequest {
        const Side side = (i & 1U) == 0 ? Side::Buy : Side::Sell;
        const PriceTicks offset = static_cast<PriceTicks>((i >> 1U) % 25U);
        const PriceTicks px = (side == Side::Buy) ? (9995 + offset) : (10005 - offset);
        return OrderRequest{
            .id = static_cast<OrderId>(i + 1),
            .side = side,
            .price_ticks = px,
            .qty = 10,
            .timestamp_ns = static_cast<TimestampNs>(i) * 1'000ULL,
        };
    };

    for (std::size_t i = 0; i < kWarmup; ++i) {
        (void)gate.submit_with_risk(book, make_req(i), 10000);
        if (i >= 512) (void)gate.cancel_with_risk(book, static_cast<OrderId>(i - 511));
    }
    book.reset();
    gate.reset();

    std::vector<double> latencies_ns;
    latencies_ns.reserve(kIterations);

    const auto wall_start = std::chrono::steady_clock::now();
    for (std::size_t i = 0; i < kIterations; ++i) {
        const OrderRequest req = make_req(i);
        const auto t0 = std::chrono::steady_clock::now();
        const auto rep = gate.submit_with_risk(book, req, 10000);
        if (rep.resting && (i % 4 == 0)) {
            (void)gate.cancel_with_risk(book, req.id);
        }
        const auto t1 = std::chrono::steady_clock::now();
        latencies_ns.push_back(
            static_cast<double>(std::chrono::duration_cast<std::chrono::nanoseconds>(t1 - t0).count())
        );
    }
    const auto wall_end = std::chrono::steady_clock::now();

    std::sort(latencies_ns.begin(), latencies_ns.end());
    const double total_sec = std::chrono::duration<double>(wall_end - wall_start).count();
    const double throughput = static_cast<double>(kIterations) / total_sec;
    const double p50 = latencies_ns[kIterations / 2];
    const double p95 = latencies_ns[(kIterations * 95) / 100];
    const double p99 = latencies_ns[(kIterations * 99) / 100];

    std::cout << std::fixed << std::setprecision(1);
    std::cout << "=== LOB + Pre-Trade Risk Gate Benchmark ===\n";
    std::cout << "Orders processed : " << kIterations << "\n";
    std::cout << "Throughput       : " << throughput / 1e6 << " M orders/sec\n";
    std::cout << "Latency p50      : " << p50 << " ns\n";
    std::cout << "Latency p95      : " << p95 << " ns\n";
    std::cout << "Latency p99      : " << p99 << " ns\n";
    return 0;
}
