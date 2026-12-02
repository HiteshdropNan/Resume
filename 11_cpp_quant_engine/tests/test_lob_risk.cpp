#include "test_assert.hpp"
#include "quant_cpp/lob/order_book.hpp"
#include "quant_cpp/lob/risk_gate.hpp"

#include <atomic>
#include <cstdlib>
#include <iostream>
#include <new>

namespace {

// Global allocation counter to prove zero heap allocations on hot path after construction.
thread_local bool g_track_allocs = false;
thread_local std::size_t g_alloc_count = 0;

}  // namespace

void* operator new(std::size_t sz) {
    if (g_track_allocs) {
        ++g_alloc_count;
    }
    if (void* ptr = std::malloc(sz)) {
        return ptr;
    }
    throw std::bad_alloc{};
}

void operator delete(void* ptr) noexcept {
    std::free(ptr);
}

void operator delete(void* ptr, std::size_t) noexcept {
    std::free(ptr);
}

using namespace quant_cpp::lob;

void test_price_time_fifo_and_partial_fills() {
    OrderBook book({.min_price_ticks = 9000, .max_price_ticks = 11000, .max_orders = 1024});

    // Two asks at same price level 10000: order 1 then order 2
    auto r1 = book.submit({.id = 1, .side = Side::Sell, .price_ticks = 10000, .qty = 50, .timestamp_ns = 1});
    auto r2 = book.submit({.id = 2, .side = Side::Sell, .price_ticks = 10000, .qty = 75, .timestamp_ns = 2});
    auto r3 = book.submit({.id = 3, .side = Side::Buy, .price_ticks = 9990, .qty = 100, .timestamp_ns = 3});
    QUANT_TEST_CHECK(r1.accepted && r1.resting);
    QUANT_TEST_CHECK(r2.accepted && r2.resting);
    QUANT_TEST_CHECK(r3.accepted && r3.resting);

    auto snap = book.bbo();
    QUANT_TEST_CHECK(snap.has_bid && snap.has_ask);
    QUANT_TEST_CHECK(snap.best_bid == 9990 && snap.best_bid_qty == 100);
    QUANT_TEST_CHECK(snap.best_ask == 10000 && snap.best_ask_qty == 125);
    QUANT_TEST_CHECK(snap.spread_ticks() == 10);

    // Crossing buy sweeps order 1 completely and fills 30 of order 2 (FIFO)
    auto r4 = book.submit({.id = 4, .side = Side::Buy, .price_ticks = 10005, .qty = 80, .timestamp_ns = 4});
    QUANT_TEST_CHECK(r4.accepted && !r4.resting);
    QUANT_TEST_CHECK(r4.filled_qty == 80 && r4.remaining_qty == 0);
    QUANT_TEST_CHECK(r4.trade_count == 2);
    QUANT_TEST_CHECK(!book.contains(1));
    QUANT_TEST_CHECK(book.contains(2));
    QUANT_TEST_CHECK(book.level_qty(Side::Sell, 10000) == 45);

    // Cancel remaining order 2 -> ask side empty
    QUANT_TEST_CHECK(book.cancel(2));
    QUANT_TEST_CHECK(!book.cancel(2));
    snap = book.bbo();
    QUANT_TEST_CHECK(!snap.has_ask && snap.has_bid);
}

void test_ioc_fok_modify_and_l2_depth() {
    OrderBook book({.min_price_ticks = 9000, .max_price_ticks = 11000, .max_orders = 1024});

    // Multi-level book: bids 9990 (100), 9985 (60); asks 10000 (40), 10005 (80)
    QUANT_TEST_CHECK(book.submit({.id = 1, .side = Side::Sell, .price_ticks = 10000, .qty = 40, .timestamp_ns = 1}).resting);
    QUANT_TEST_CHECK(book.submit({.id = 2, .side = Side::Sell, .price_ticks = 10005, .qty = 80, .timestamp_ns = 2}).resting);
    QUANT_TEST_CHECK(book.submit({.id = 3, .side = Side::Buy, .price_ticks = 9990, .qty = 50, .timestamp_ns = 3}).resting);
    QUANT_TEST_CHECK(book.submit({.id = 4, .side = Side::Buy, .price_ticks = 9990, .qty = 50, .timestamp_ns = 4}).resting);
    QUANT_TEST_CHECK(book.submit({.id = 5, .side = Side::Buy, .price_ticks = 9985, .qty = 60, .timestamp_ns = 5}).resting);

    // Check sorted L2 depth snapshots
    LevelSnapshot bids[4]{};
    LevelSnapshot asks[4]{};
    QUANT_TEST_CHECK(book.top_levels(Side::Buy, bids, 4) == 2);
    QUANT_TEST_CHECK(bids[0].price_ticks == 9990 && bids[0].total_qty == 100 && bids[0].order_count == 2);
    QUANT_TEST_CHECK(bids[1].price_ticks == 9985 && bids[1].total_qty == 60 && bids[1].order_count == 1);
    QUANT_TEST_CHECK(book.top_levels(Side::Sell, asks, 4) == 2);
    QUANT_TEST_CHECK(asks[0].price_ticks == 10000 && asks[0].total_qty == 40);
    QUANT_TEST_CHECK(asks[1].price_ticks == 10005 && asks[1].total_qty == 80);

    // FOK requiring 130 across asks <= 10005 (only 120 available) rejects atomically
    auto fok_fail = book.submit(
        {.id = 10, .side = Side::Buy, .price_ticks = 10005, .qty = 130, .timestamp_ns = 10, .tif = TimeInForce::FOK}
    );
    QUANT_TEST_CHECK(!fok_fail.accepted && !fok_fail.resting);
    QUANT_TEST_CHECK(fok_fail.reject_reason == RejectReason::FokInsufficientLiquidity);
    QUANT_TEST_CHECK(book.level_qty(Side::Sell, 10000) == 40 && book.level_qty(Side::Sell, 10005) == 80);

    // FOK requiring 90 sweeps 40 @ 10000 + 50 @ 10005
    auto fok_ok = book.submit(
        {.id = 11, .side = Side::Buy, .price_ticks = 10005, .qty = 90, .timestamp_ns = 11, .tif = TimeInForce::FOK}
    );
    QUANT_TEST_CHECK(fok_ok.accepted && !fok_ok.resting && fok_ok.filled_qty == 90);
    QUANT_TEST_CHECK(book.level_qty(Side::Sell, 10000) == 0 && book.level_qty(Side::Sell, 10005) == 30);

    // IOC partial fill: ask 10005 still has 30; buy 50 IOC fills 30 and cancels 20 without resting
    auto ioc_rep = book.submit(
        {.id = 12, .side = Side::Buy, .price_ticks = 10005, .qty = 50, .timestamp_ns = 12, .tif = TimeInForce::IOC}
    );
    QUANT_TEST_CHECK(ioc_rep.accepted && !ioc_rep.resting && ioc_rep.filled_qty == 30 && ioc_rep.remaining_qty == 20);
    QUANT_TEST_CHECK(!book.contains(12));

    // Modify in-place qty reduce on bid #3 (50 -> 30 @ 9990) MUST preserve FIFO priority ahead of #4
    auto mod_down = book.modify(3, 30, 9990);
    QUANT_TEST_CHECK(mod_down.accepted && mod_down.resting && mod_down.remaining_qty == 30);
    auto sell_hit = book.submit({.id = 13, .side = Side::Sell, .price_ticks = 9990, .qty = 40, .timestamp_ns = 13});
    QUANT_TEST_CHECK(sell_hit.filled_qty == 40);
    QUANT_TEST_CHECK(!book.contains(3));  // Bid #3 was still ahead of #4 and filled cleanly first
    QUANT_TEST_CHECK(book.contains(4) && book.level_qty(Side::Buy, 9990) == 40);

    // Modify size increase on #4 (40 -> 60 @ 9990) loses queue priority behind newly submitted #14
    QUANT_TEST_CHECK(book.submit({.id = 14, .side = Side::Buy, .price_ticks = 9990, .qty = 25, .timestamp_ns = 14}).resting);
    auto mod_up = book.modify(4, 60, 9990);
    QUANT_TEST_CHECK(mod_up.accepted && mod_up.resting && mod_up.remaining_qty == 60);
    auto sell_sweep = book.submit({.id = 15, .side = Side::Sell, .price_ticks = 9990, .qty = 25, .timestamp_ns = 15});
    QUANT_TEST_CHECK(sell_sweep.filled_qty == 25);
    QUANT_TEST_CHECK(!book.contains(14));  // #14 moved ahead of #4 after #4's qty-up modify
    QUANT_TEST_CHECK(book.contains(4));
}

void test_bitmask_bbo_across_wide_gaps() {
    OrderBook book({.min_price_ticks = 0, .max_price_ticks = 50000, .max_orders = 1024});
    QUANT_TEST_CHECK(book.submit({.id = 10, .side = Side::Buy, .price_ticks = 123, .qty = 10, .timestamp_ns = 1}).accepted);
    QUANT_TEST_CHECK(book.submit({.id = 11, .side = Side::Buy, .price_ticks = 25000, .qty = 20, .timestamp_ns = 2}).accepted);
    QUANT_TEST_CHECK(book.submit({.id = 12, .side = Side::Sell, .price_ticks = 25100, .qty = 15, .timestamp_ns = 3}).accepted);
    QUANT_TEST_CHECK(book.submit({.id = 13, .side = Side::Sell, .price_ticks = 49999, .qty = 30, .timestamp_ns = 4}).accepted);

    QUANT_TEST_CHECK(book.cancel(11));
    QUANT_TEST_CHECK(book.cancel(12));
    auto snap = book.bbo();
    QUANT_TEST_CHECK(snap.best_bid == 123 && snap.best_bid_qty == 10);
    QUANT_TEST_CHECK(snap.best_ask == 49999 && snap.best_ask_qty == 30);
}

void test_risk_gate_rejections_and_kill_switch() {
    OrderBook book({.min_price_ticks = 9000, .max_price_ticks = 11000, .max_orders = 1024});
    RiskConfig rcfg{
        .tick_size = 0.01,
        .max_order_qty = 100,
        .max_order_notional = 9600.0,
        .price_collar_bps = 200.0,
        .max_net_position = 150,
        .max_gross_position = 150,
        .max_drawdown = 50.0,
        .max_orders_per_window = 3,
        .rate_window_ns = 1000,
    };
    PreTradeRiskGate gate(rcfg);

    // Qty breach
    auto rep = gate.submit_with_risk(book, {.id = 1, .side = Side::Buy, .price_ticks = 10000, .qty = 101, .timestamp_ns = 100}, 10000);
    QUANT_TEST_CHECK(!rep.accepted && rep.reject_reason == RejectReason::MaxOrderQtyExceeded);

    // Notional breach (97 * $100 = $9700 > $9600)
    rep = gate.submit_with_risk(book, {.id = 2, .side = Side::Buy, .price_ticks = 10000, .qty = 97, .timestamp_ns = 110}, 10000);
    QUANT_TEST_CHECK(!rep.accepted && rep.reject_reason == RejectReason::MaxNotionalExceeded);

    // Price collar breach (10500 vs ref 10000 = 500 bps > 200 bps)
    rep = gate.submit_with_risk(book, {.id = 3, .side = Side::Buy, .price_ticks = 10500, .qty = 10, .timestamp_ns = 120}, 10000);
    QUANT_TEST_CHECK(!rep.accepted && rep.reject_reason == RejectReason::PriceCollarBreached);

    // Seed ask then buy 40 at 10000 -> net pos +40; rate window allows 3 within ns=1000
    QUANT_TEST_CHECK(book.submit({.id = 99, .side = Side::Sell, .price_ticks = 10000, .qty = 40, .timestamp_ns = 50}).accepted);
    rep = gate.submit_with_risk(book, {.id = 4, .side = Side::Buy, .price_ticks = 10000, .qty = 40, .timestamp_ns = 200}, 10000);
    QUANT_TEST_CHECK(rep.accepted && rep.filled_qty == 40 && gate.net_position() == 40);

    // Cost-free dry check via const evaluate() MUST NOT mutate rolling rate window
    const PreTradeRiskGate& const_gate = gate;
    for (int k = 0; k < 5; ++k) {
        auto dry = const_gate.evaluate(
            {.id = 700 + static_cast<OrderId>(k), .side = Side::Buy, .price_ticks = 10000, .qty = 5, .timestamp_ns = 250},
            10000
        );
        QUANT_TEST_CHECK(dry.allowed);
    }

    // 2nd and 3rd orders inside window succeed; 4th triggers rate limit
    QUANT_TEST_CHECK(gate.submit_with_risk(book, {.id = 5, .side = Side::Buy, .price_ticks = 10000, .qty = 10, .timestamp_ns = 300}, 10000).accepted);
    QUANT_TEST_CHECK(gate.submit_with_risk(book, {.id = 6, .side = Side::Buy, .price_ticks = 10000, .qty = 10, .timestamp_ns = 400}, 10000).accepted);
    rep = gate.submit_with_risk(book, {.id = 7, .side = Side::Buy, .price_ticks = 10000, .qty = 10, .timestamp_ns = 500}, 10000);
    QUANT_TEST_CHECK(!rep.accepted && rep.reject_reason == RejectReason::RateLimitExceeded);

    // Open-order resting exposure check: after window slides (ts = 5000), net=40 + open_buy=20 = 60.
    // Max net=150 allows 90 more, rejects 95!
    QUANT_TEST_CHECK(gate.open_buy_qty() == 20);
    auto too_much_open = gate.submit_with_risk(
        book, {.id = 8, .side = Side::Buy, .price_ticks = 10000, .qty = 95, .timestamp_ns = 5000}, 10000
    );
    QUANT_TEST_CHECK(!too_much_open.accepted && too_much_open.reject_reason == RejectReason::NetPositionLimitExceeded);

    // Canceling resting order #5 (qty 10) frees exposure so buying 95 succeeds
    QUANT_TEST_CHECK(gate.cancel_with_risk(book, 5));
    QUANT_TEST_CHECK(gate.open_buy_qty() == 10);
    auto now_fits = gate.submit_with_risk(
        book, {.id = 9, .side = Side::Buy, .price_ticks = 10000, .qty = 95, .timestamp_ns = 5100}, 10000
    );
    QUANT_TEST_CHECK(now_fits.accepted && gate.open_buy_qty() == 105);

    // modify_with_risk reducing order #9 (95 -> 50) updates open_buy_qty cleanly
    auto mod_ok = gate.modify_with_risk(book, 9, 50, 9999, 5200, 10000);
    QUANT_TEST_CHECK(mod_ok.accepted && gate.open_buy_qty() == 60);

    // Mark-to-market drop of $200 (> $50 drawdown) trips kill switch permanently until reset
    gate.update_mark_to_market(9500);
    QUANT_TEST_CHECK(gate.kill_switch_tripped());
    rep = gate.submit_with_risk(book, {.id = 10, .side = Side::Buy, .price_ticks = 9500, .qty = 1, .timestamp_ns = 5500}, 9500);
    QUANT_TEST_CHECK(!rep.accepted && rep.reject_reason == RejectReason::DrawdownKillSwitchTriggered);
}

void test_zero_heap_allocations_on_hot_path() {
    OrderBook book({.min_price_ticks = 9000, .max_price_ticks = 11000, .max_orders = 4096});
    PreTradeRiskGate gate(RiskConfig{});
    LevelSnapshot depth_buf[8]{};

    g_alloc_count = 0;
    g_track_allocs = true;
    for (OrderId i = 1; i <= 1000; ++i) {
        const Side side = (i % 2 == 0) ? Side::Buy : Side::Sell;
        const PriceTicks px = (side == Side::Buy) ? (9990 + static_cast<PriceTicks>(i % 20))
                                                  : (10005 + static_cast<PriceTicks>(i % 20));
        const OrderRequest req{
            .id = i,
            .side = side,
            .price_ticks = px,
            .qty = 5,
            .timestamp_ns = i * 10'000'000ULL,
        };
        (void)gate.evaluate(req, 10000);
        auto rep = gate.submit_with_risk(book, req, 10000);
        QUANT_TEST_CHECK(rep.accepted);
        if (rep.resting && i % 4 == 0) {
            (void)gate.modify_with_risk(book, i, 3, px, req.timestamp_ns + 1000, 10000);
        }
        if (i % 3 == 0) {
            (void)gate.cancel_with_risk(book, i);
        }
        (void)book.top_levels(Side::Buy, depth_buf, 8);
    }
    g_track_allocs = false;
    QUANT_TEST_CHECK(g_alloc_count == 0);
}

int main() {
    test_price_time_fifo_and_partial_fills();
    test_ioc_fok_modify_and_l2_depth();
    test_bitmask_bbo_across_wide_gaps();
    test_risk_gate_rejections_and_kill_switch();
    test_zero_heap_allocations_on_hot_path();
    std::cout << "All lob_risk pure C++20 unit tests passed (0 hot-path allocations).\n";
    return 0;
}
