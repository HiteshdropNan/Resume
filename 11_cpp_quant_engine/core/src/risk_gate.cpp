#include "quant_cpp/lob/risk_gate.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdlib>

namespace quant_cpp::lob {

namespace {

[[nodiscard]] constexpr std::size_t next_power_of_two(std::size_t x) noexcept {
    if (x <= 2) return 2;
    return std::bit_ceil(x);
}

[[nodiscard]] constexpr std::uint64_t mix_hash(std::uint64_t k) noexcept {
    k ^= k >> 33;
    k *= 0xff51afd7ed558ccdULL;
    k ^= k >> 33;
    k *= 0xc4ceb9fe1a85ec53ULL;
    k ^= k >> 33;
    return k;
}

}  // namespace

PreTradeRiskGate::PreTradeRiskGate(RiskConfig config) : cfg_(config) {
    if (cfg_.max_orders_per_window > 0) {
        rate_ring_.resize(cfg_.max_orders_per_window, 0ULL);
    }
    const std::size_t cap = std::max<std::size_t>(cfg_.max_tracked_orders, 16);
    const std::size_t table_cap = next_power_of_two(cap * 2);
    open_table_.resize(table_cap);
    open_mask_ = table_cap - 1;
}

void PreTradeRiskGate::reset() noexcept {
    std::fill(rate_ring_.begin(), rate_ring_.end(), 0ULL);
    ring_head_ = 0;
    ring_count_ = 0;
    std::fill(open_table_.begin(), open_table_.end(), TrackedOrder{});
    open_count_ = 0;
    open_buy_qty_ = 0;
    open_sell_qty_ = 0;
    net_position_ = 0;
    cash_ = 0.0;
    peak_equity_ = 0.0;
    current_drawdown_ = 0.0;
    kill_switch_tripped_ = false;
}

PreTradeRiskGate::TrackedOrder* PreTradeRiskGate::find_open_order(OrderId id) noexcept {
    if (id == 0 || open_table_.empty()) return nullptr;
    std::size_t pos = static_cast<std::size_t>(mix_hash(id)) & open_mask_;
    while (true) {
        TrackedOrder& slot = open_table_[pos];
        if (slot.id == 0) return nullptr;
        if (slot.id == id) return &slot;
        pos = (pos + 1) & open_mask_;
    }
}

void PreTradeRiskGate::upsert_open_order(
    OrderId id, Side side, Qty qty, PriceTicks price_ticks
) noexcept {
    if (id == 0 || qty == 0 || open_table_.empty()) return;
    std::size_t pos = static_cast<std::size_t>(mix_hash(id)) & open_mask_;
    while (true) {
        TrackedOrder& slot = open_table_[pos];
        if (slot.id == 0) {
            slot.id = id;
            slot.side = side;
            slot.open_qty = qty;
            slot.price_ticks = price_ticks;
            ++open_count_;
            if (side == Side::Buy) {
                open_buy_qty_ += qty;
            } else {
                open_sell_qty_ += qty;
            }
            return;
        }
        if (slot.id == id) {
            if (slot.side == Side::Buy) {
                open_buy_qty_ = (open_buy_qty_ >= slot.open_qty) ? (open_buy_qty_ - slot.open_qty) : 0;
            } else {
                open_sell_qty_ = (open_sell_qty_ >= slot.open_qty) ? (open_sell_qty_ - slot.open_qty) : 0;
            }
            slot.side = side;
            slot.open_qty = qty;
            slot.price_ticks = price_ticks;
            if (side == Side::Buy) {
                open_buy_qty_ += qty;
            } else {
                open_sell_qty_ += qty;
            }
            return;
        }
        pos = (pos + 1) & open_mask_;
    }
}

void PreTradeRiskGate::erase_open_order(OrderId id) noexcept {
    if (id == 0 || open_table_.empty()) return;
    std::size_t pos = static_cast<std::size_t>(mix_hash(id)) & open_mask_;
    while (open_table_[pos].id != 0) {
        if (open_table_[pos].id == id) {
            const TrackedOrder removed = open_table_[pos];
            if (removed.side == Side::Buy) {
                open_buy_qty_ = (open_buy_qty_ >= removed.open_qty) ? (open_buy_qty_ - removed.open_qty) : 0;
            } else {
                open_sell_qty_ = (open_sell_qty_ >= removed.open_qty) ? (open_sell_qty_ - removed.open_qty) : 0;
            }
            --open_count_;

            std::size_t empty_pos = pos;
            std::size_t scan = (pos + 1) & open_mask_;
            while (open_table_[scan].id != 0) {
                const std::size_t home = static_cast<std::size_t>(mix_hash(open_table_[scan].id)) & open_mask_;
                const std::size_t dist_scan = (scan - home) & open_mask_;
                const std::size_t dist_empty = (scan - empty_pos) & open_mask_;
                if (dist_empty <= dist_scan) {
                    open_table_[empty_pos] = open_table_[scan];
                    empty_pos = scan;
                }
                scan = (scan + 1) & open_mask_;
            }
            open_table_[empty_pos] = TrackedOrder{};
            return;
        }
        pos = (pos + 1) & open_mask_;
    }
}

void PreTradeRiskGate::reduce_open_order(OrderId id, Qty filled_qty) noexcept {
    TrackedOrder* slot = find_open_order(id);
    if (slot == nullptr || filled_qty == 0) return;

    const Qty applied = std::min(slot->open_qty, filled_qty);
    if (slot->side == Side::Buy) {
        open_buy_qty_ = (open_buy_qty_ >= applied) ? (open_buy_qty_ - applied) : 0;
    } else {
        open_sell_qty_ = (open_sell_qty_ >= applied) ? (open_sell_qty_ - applied) : 0;
    }
    slot->open_qty -= applied;
    if (slot->open_qty == 0) {
        erase_open_order(id);
    }
}

void PreTradeRiskGate::on_book_fill(
    void* ctx,
    OrderId maker_id,
    Side maker_side,
    Qty filled_qty,
    PriceTicks fill_price,
    bool fully_filled
) noexcept {
    (void)maker_side;
    (void)fill_price;
    auto* self = static_cast<PreTradeRiskGate*>(ctx);
    if (self == nullptr) return;
    if (fully_filled) {
        self->erase_open_order(maker_id);
    } else {
        self->reduce_open_order(maker_id, filled_qty);
    }
}

RiskDecision PreTradeRiskGate::evaluate(
    const OrderRequest& req, PriceTicks ref_price_ticks
) const noexcept {
    return evaluate_with_delta(req, ref_price_ticks, 0, 0, true);
}

RiskDecision PreTradeRiskGate::evaluate_with_delta(
    const OrderRequest& req,
    PriceTicks ref_price_ticks,
    Qty replaced_buy_qty,
    Qty replaced_sell_qty,
    bool needs_open_slot
) const noexcept {
    if (kill_switch_tripped_) [[unlikely]] {
        return {false, RejectReason::DrawdownKillSwitchTriggered};
    }
    if (req.id == 0 || req.qty == 0 || req.price_ticks <= 0) [[unlikely]] {
        return {false, RejectReason::InvalidOrder};
    }
    if (req.qty > cfg_.max_order_qty) [[unlikely]] {
        return {false, RejectReason::MaxOrderQtyExceeded};
    }

    const double price = static_cast<double>(req.price_ticks) * cfg_.tick_size;
    const double notional = price * static_cast<double>(req.qty);
    if (notional > cfg_.max_order_notional) [[unlikely]] {
        return {false, RejectReason::MaxNotionalExceeded};
    }

    if (ref_price_ticks > 0 && cfg_.price_collar_bps > 0.0) {
        const double ref_price = static_cast<double>(ref_price_ticks) * cfg_.tick_size;
        const double deviation_bps = std::abs(price - ref_price) / ref_price * 10'000.0;
        if (deviation_bps > cfg_.price_collar_bps) [[unlikely]] {
            return {false, RejectReason::PriceCollarBreached};
        }
    }

    const std::size_t max_tracked = std::max<std::size_t>(cfg_.max_tracked_orders, 16);
    if (needs_open_slot && req.tif == TimeInForce::GTC && open_count_ >= max_tracked) [[unlikely]] {
        return {false, RejectReason::PoolExhausted};
    }

    const Qty eff_open_buy = (open_buy_qty_ >= replaced_buy_qty) ? (open_buy_qty_ - replaced_buy_qty) : 0;
    const Qty eff_open_sell = (open_sell_qty_ >= replaced_sell_qty) ? (open_sell_qty_ - replaced_sell_qty) : 0;

    const std::int64_t worst_case_pos =
        (req.side == Side::Buy)
            ? (net_position_ + static_cast<std::int64_t>(eff_open_buy) + static_cast<std::int64_t>(req.qty))
            : (net_position_ - static_cast<std::int64_t>(eff_open_sell) - static_cast<std::int64_t>(req.qty));

    if (std::abs(worst_case_pos) > cfg_.max_net_position) [[unlikely]] {
        return {false, RejectReason::NetPositionLimitExceeded};
    }

    const Qty projected_gross = static_cast<Qty>(std::abs(worst_case_pos));
    if (projected_gross > cfg_.max_gross_position) [[unlikely]] {
        return {false, RejectReason::GrossPositionLimitExceeded};
    }

    if (!rate_ring_.empty() && cfg_.rate_window_ns > 0) {
        const TimestampNs cutoff =
            (req.timestamp_ns > cfg_.rate_window_ns) ? (req.timestamp_ns - cfg_.rate_window_ns) : 0ULL;
        std::size_t expired = 0;
        while (expired < ring_count_ &&
               rate_ring_[(ring_head_ + expired) % rate_ring_.size()] < cutoff) {
            ++expired;
        }
        if ((ring_count_ - expired) >= rate_ring_.size()) [[unlikely]] {
            return {false, RejectReason::RateLimitExceeded};
        }
    }

    return {true, RejectReason::None};
}

void PreTradeRiskGate::record_rate_timestamp(TimestampNs timestamp_ns) noexcept {
    if (rate_ring_.empty() || cfg_.rate_window_ns == 0) return;

    const TimestampNs cutoff =
        (timestamp_ns > cfg_.rate_window_ns) ? (timestamp_ns - cfg_.rate_window_ns) : 0ULL;
    while (ring_count_ > 0 && rate_ring_[ring_head_] < cutoff) {
        ring_head_ = (ring_head_ + 1) % rate_ring_.size();
        --ring_count_;
    }
    if (ring_count_ < rate_ring_.size()) {
        const std::size_t write_idx = (ring_head_ + ring_count_) % rate_ring_.size();
        rate_ring_[write_idx] = timestamp_ns;
        ++ring_count_;
    }
}

ExecReport PreTradeRiskGate::submit_with_risk(
    OrderBook& book, const OrderRequest& req, PriceTicks ref_price_ticks
) noexcept {
    PriceTicks effective_ref = ref_price_ticks;
    if (effective_ref <= 0) {
        const BboSnapshot snap = book.bbo();
        if (snap.has_bid && snap.has_ask) {
            effective_ref = (snap.best_bid + snap.best_ask) / 2;
        }
    }

    const RiskDecision decision = evaluate(req, effective_ref);
    if (!decision.allowed) [[unlikely]] {
        ExecReport rep{};
        rep.order_id = req.id;
        rep.remaining_qty = req.qty;
        rep.reject_reason = decision.reason;
        rep.accepted = false;
        return rep;
    }

    const ExecReport rep = book.submit_with_fills(req, &PreTradeRiskGate::on_book_fill, this);
    if (!rep.accepted && rep.filled_qty == 0) [[unlikely]] {
        return rep;
    }

    record_rate_timestamp(req.timestamp_ns);
    if (rep.filled_qty > 0) {
        record_fill(req.side, rep.filled_qty, rep.last_fill_price);
    }
    if (rep.resting && rep.remaining_qty > 0) {
        upsert_open_order(req.id, req.side, rep.remaining_qty, req.price_ticks);
    }
    return rep;
}

ExecReport PreTradeRiskGate::modify_with_risk(
    OrderBook& book,
    OrderId id,
    Qty new_qty,
    PriceTicks new_price,
    TimestampNs timestamp_ns,
    PriceTicks ref_price_ticks
) noexcept {
    Side side{};
    PriceTicks old_px{};
    Qty book_qty{};
    if (!book.order_info(id, side, old_px, book_qty)) [[unlikely]] {
        erase_open_order(id);
        ExecReport rep{};
        rep.order_id = id;
        rep.reject_reason = RejectReason::OrderNotFound;
        return rep;
    }

    TrackedOrder* tracked = find_open_order(id);
    if (tracked != nullptr && tracked->open_qty > book_qty) {
        reduce_open_order(id, tracked->open_qty - book_qty);
        tracked = find_open_order(id);
    }
    const bool had_tracked = (tracked != nullptr);
    const Qty replaced_buy = (had_tracked && tracked->side == Side::Buy) ? tracked->open_qty : 0;
    const Qty replaced_sell = (had_tracked && tracked->side == Side::Sell) ? tracked->open_qty : 0;

    PriceTicks effective_ref = ref_price_ticks;
    if (effective_ref <= 0) {
        const BboSnapshot snap = book.bbo();
        if (snap.has_bid && snap.has_ask) {
            effective_ref = (snap.best_bid + snap.best_ask) / 2;
        }
    }

    const OrderRequest mod_req{
        .id = id,
        .side = side,
        .price_ticks = new_price,
        .qty = new_qty,
        .timestamp_ns = timestamp_ns,
        .tif = TimeInForce::GTC,
    };
    const RiskDecision decision = evaluate_with_delta(
        mod_req, effective_ref, replaced_buy, replaced_sell, !had_tracked
    );
    if (!decision.allowed) [[unlikely]] {
        ExecReport rep{};
        rep.order_id = id;
        rep.remaining_qty = new_qty;
        rep.reject_reason = decision.reason;
        rep.accepted = false;
        return rep;
    }

    const ExecReport rep = book.modify_with_fills(
        id, new_qty, new_price, &PreTradeRiskGate::on_book_fill, this
    );
    if (!rep.accepted && rep.filled_qty == 0) [[unlikely]] {
        return rep;
    }

    erase_open_order(id);
    record_rate_timestamp(timestamp_ns);
    if (rep.filled_qty > 0) {
        record_fill(side, rep.filled_qty, rep.last_fill_price);
    }
    if (rep.resting && rep.remaining_qty > 0) {
        upsert_open_order(id, side, rep.remaining_qty, new_price);
    }
    return rep;
}

bool PreTradeRiskGate::cancel_with_risk(OrderBook& book, OrderId id) noexcept {
    const bool canceled = book.cancel(id);
    erase_open_order(id);
    return canceled;
}

void PreTradeRiskGate::on_passive_fill(
    OrderId order_id, Qty filled_qty, PriceTicks fill_price_ticks
) noexcept {
    TrackedOrder* tracked = find_open_order(order_id);
    if (tracked != nullptr) {
        const Side s = tracked->side;
        reduce_open_order(order_id, filled_qty);
        record_fill(s, filled_qty, fill_price_ticks);
    }
}

void PreTradeRiskGate::record_fill(Side side, Qty qty, PriceTicks fill_price_ticks) noexcept {
    const double fill_px = static_cast<double>(fill_price_ticks) * cfg_.tick_size;
    if (side == Side::Buy) {
        net_position_ += static_cast<std::int64_t>(qty);
        cash_ -= fill_px * static_cast<double>(qty);
    } else {
        net_position_ -= static_cast<std::int64_t>(qty);
        cash_ += fill_px * static_cast<double>(qty);
    }
    update_mark_to_market(fill_price_ticks);
}

void PreTradeRiskGate::update_mark_to_market(PriceTicks mark_price_ticks) noexcept {
    const double mark_px = static_cast<double>(mark_price_ticks) * cfg_.tick_size;
    const double equity = cash_ + static_cast<double>(net_position_) * mark_px;
    if (equity > peak_equity_) {
        peak_equity_ = equity;
    }
    current_drawdown_ = peak_equity_ - equity;
    if (current_drawdown_ > cfg_.max_drawdown) [[unlikely]] {
        kill_switch_tripped_ = true;
    }
}

}  // namespace quant_cpp::lob
