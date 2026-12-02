#pragma once

#include "quant_cpp/lob/order_book.hpp"
#include "quant_cpp/lob/types.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace quant_cpp::lob {

struct RiskConfig {
    double tick_size{0.01};
    Qty max_order_qty{10'000};
    double max_order_notional{5'000'000.0};
    double price_collar_bps{250.0};
    std::int64_t max_net_position{50'000};
    Qty max_gross_position{100'000};
    double max_drawdown{250'000.0};
    std::uint32_t max_orders_per_window{1'000};
    TimestampNs rate_window_ns{1'000'000'000ULL};
    std::size_t max_tracked_orders{131'072};
};

struct RiskDecision {
    bool allowed{false};
    RejectReason reason{RejectReason::None};
};

/**
 * Deterministic sub-microsecond pre-trade risk safeguard gate.
 * Pre-allocates its timestamp ring buffer and open-order table in constructor so
 * const evaluate(), submit_with_risk(), modify_with_risk(), and cancel_with_risk()
 * execute with zero heap allocations on the hot path.
 */
class PreTradeRiskGate {
public:
    explicit PreTradeRiskGate(RiskConfig config = {});

    [[nodiscard]] RiskDecision evaluate(
        const OrderRequest& req, PriceTicks ref_price_ticks = 0
    ) const noexcept;

    [[nodiscard]] ExecReport submit_with_risk(
        OrderBook& book, const OrderRequest& req, PriceTicks ref_price_ticks = 0
    ) noexcept;

    [[nodiscard]] ExecReport modify_with_risk(
        OrderBook& book,
        OrderId id,
        Qty new_qty,
        PriceTicks new_price,
        TimestampNs timestamp_ns = 0,
        PriceTicks ref_price_ticks = 0
    ) noexcept;

    [[nodiscard]] bool cancel_with_risk(OrderBook& book, OrderId id) noexcept;

    void on_passive_fill(OrderId order_id, Qty filled_qty, PriceTicks fill_price_ticks) noexcept;
    void record_fill(Side side, Qty qty, PriceTicks fill_price_ticks) noexcept;
    void update_mark_to_market(PriceTicks mark_price_ticks) noexcept;
    void reset() noexcept;

    [[nodiscard]] std::int64_t net_position() const noexcept { return net_position_; }
    [[nodiscard]] Qty open_buy_qty() const noexcept { return open_buy_qty_; }
    [[nodiscard]] Qty open_sell_qty() const noexcept { return open_sell_qty_; }
    [[nodiscard]] std::size_t open_order_count() const noexcept { return open_count_; }
    [[nodiscard]] double current_drawdown() const noexcept { return current_drawdown_; }
    [[nodiscard]] bool kill_switch_tripped() const noexcept { return kill_switch_tripped_; }
    [[nodiscard]] const RiskConfig& config() const noexcept { return cfg_; }

private:
    struct TrackedOrder {
        OrderId id{0};
        Side side{Side::Buy};
        Qty open_qty{0};
        PriceTicks price_ticks{0};
    };

    RiskConfig cfg_;
    std::vector<TimestampNs> rate_ring_;
    std::size_t ring_head_{0};
    std::size_t ring_count_{0};

    std::vector<TrackedOrder> open_table_;
    std::size_t open_mask_{0};
    std::size_t open_count_{0};
    Qty open_buy_qty_{0};
    Qty open_sell_qty_{0};

    std::int64_t net_position_{0};
    double cash_{0.0};
    double peak_equity_{0.0};
    double current_drawdown_{0.0};
    bool kill_switch_tripped_{false};

    [[nodiscard]] RiskDecision evaluate_with_delta(
        const OrderRequest& req,
        PriceTicks ref_price_ticks,
        Qty replaced_buy_qty,
        Qty replaced_sell_qty,
        bool needs_open_slot
    ) const noexcept;

    void record_rate_timestamp(TimestampNs timestamp_ns) noexcept;

    [[nodiscard]] TrackedOrder* find_open_order(OrderId id) noexcept;
    void upsert_open_order(OrderId id, Side side, Qty qty, PriceTicks price_ticks) noexcept;
    void erase_open_order(OrderId id) noexcept;
    void reduce_open_order(OrderId id, Qty filled_qty) noexcept;

    static void on_book_fill(
        void* ctx,
        OrderId maker_id,
        Side maker_side,
        Qty filled_qty,
        PriceTicks fill_price,
        bool fully_filled
    ) noexcept;
};

}  // namespace quant_cpp::lob
