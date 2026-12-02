#include "quant_cpp/lob/order_book.hpp"

#include <algorithm>
#include <bit>
#include <stdexcept>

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

OrderBook::OrderBook(OrderBookConfig config) : cfg_(config) {
    if (cfg_.max_price_ticks < cfg_.min_price_ticks) {
        throw std::invalid_argument("max_price_ticks must be >= min_price_ticks");
    }
    if (cfg_.max_orders == 0) {
        throw std::invalid_argument("max_orders must be positive");
    }

    const std::size_t num_levels =
        static_cast<std::size_t>(cfg_.max_price_ticks - cfg_.min_price_ticks) + 1;
    const std::size_t num_words = (num_levels + 63) / 64;

    pool_.resize(cfg_.max_orders);
    bids_.resize(num_levels);
    asks_.resize(num_levels);
    bid_bitmap_.assign(num_words, 0ULL);
    ask_bitmap_.assign(num_words, 0ULL);

    const std::size_t table_cap = next_power_of_two(cfg_.max_orders * 2);
    id_table_.resize(table_cap);
    id_mask_ = table_cap - 1;

    reset();
}

void OrderBook::reset() noexcept {
    for (std::size_t i = 0; i < pool_.size(); ++i) {
        pool_[i] = OrderNode{};
        pool_[i].next_idx = (i + 1 < pool_.size()) ? static_cast<std::uint32_t>(i + 1) : kNullIdx;
    }
    free_head_ = 0;
    active_orders_ = 0;
    best_bid_lvl_ = kInvalidLevel;
    best_ask_lvl_ = kInvalidLevel;

    std::fill(bids_.begin(), bids_.end(), PriceLevel{});
    std::fill(asks_.begin(), asks_.end(), PriceLevel{});
    std::fill(bid_bitmap_.begin(), bid_bitmap_.end(), 0ULL);
    std::fill(ask_bitmap_.begin(), ask_bitmap_.end(), 0ULL);
    std::fill(id_table_.begin(), id_table_.end(), IdSlot{});
}

std::uint32_t OrderBook::allocate_node() noexcept {
    if (free_head_ == kNullIdx) return kNullIdx;
    const std::uint32_t idx = free_head_;
    free_head_ = pool_[idx].next_idx;
    pool_[idx].prev_idx = kNullIdx;
    pool_[idx].next_idx = kNullIdx;
    return idx;
}

void OrderBook::release_node(std::uint32_t pool_idx) noexcept {
    pool_[pool_idx].id = 0;
    pool_[pool_idx].qty = 0;
    pool_[pool_idx].prev_idx = kNullIdx;
    pool_[pool_idx].next_idx = free_head_;
    free_head_ = pool_idx;
}

std::uint32_t OrderBook::find_order_slot(OrderId id) const noexcept {
    if (id == 0) return kNullIdx;
    std::size_t pos = static_cast<std::size_t>(mix_hash(id)) & id_mask_;
    while (true) {
        const IdSlot& slot = id_table_[pos];
        if (slot.id == 0) return kNullIdx;
        if (slot.id == id) return slot.pool_idx;
        pos = (pos + 1) & id_mask_;
    }
}

bool OrderBook::insert_order_slot(OrderId id, std::uint32_t pool_idx) noexcept {
    std::size_t pos = static_cast<std::size_t>(mix_hash(id)) & id_mask_;
    while (true) {
        IdSlot& slot = id_table_[pos];
        if (slot.id == 0) {
            slot.id = id;
            slot.pool_idx = pool_idx;
            return true;
        }
        if (slot.id == id) [[unlikely]] {
            return false;
        }
        pos = (pos + 1) & id_mask_;
    }
}

void OrderBook::erase_order_slot(OrderId id) noexcept {
    std::size_t pos = static_cast<std::size_t>(mix_hash(id)) & id_mask_;
    while (id_table_[pos].id != 0) {
        if (id_table_[pos].id == id) {
            // Backward-shift deletion avoids tombstones and keeps O(1) lookups clean.
            std::size_t empty_pos = pos;
            std::size_t scan = (pos + 1) & id_mask_;
            while (id_table_[scan].id != 0) {
                const std::size_t home = static_cast<std::size_t>(mix_hash(id_table_[scan].id)) & id_mask_;
                const std::size_t dist_scan = (scan - home) & id_mask_;
                const std::size_t dist_empty = (scan - empty_pos) & id_mask_;
                if (dist_empty <= dist_scan) {
                    id_table_[empty_pos] = id_table_[scan];
                    empty_pos = scan;
                }
                scan = (scan + 1) & id_mask_;
            }
            id_table_[empty_pos] = IdSlot{};
            return;
        }
        pos = (pos + 1) & id_mask_;
    }
}

void OrderBook::set_level_bit(std::vector<std::uint64_t>& bm, std::size_t lvl) noexcept {
    bm[lvl >> 6] |= (1ULL << (lvl & 63));
}

void OrderBook::clear_level_bit(std::vector<std::uint64_t>& bm, std::size_t lvl) noexcept {
    bm[lvl >> 6] &= ~(1ULL << (lvl & 63));
}

std::size_t OrderBook::find_prev_bid_level(std::size_t start_lvl) const noexcept {
    if (start_lvl == kInvalidLevel || bids_.empty() || start_lvl >= bids_.size()) return kInvalidLevel;
    std::size_t word_idx = start_lvl >> 6;
    const unsigned bit_idx = static_cast<unsigned>(start_lvl & 63);
    const std::uint64_t mask = (~0ULL) >> (63U - bit_idx);
    std::uint64_t w = bid_bitmap_[word_idx] & mask;
    while (w == 0) {
        if (word_idx == 0) return kInvalidLevel;
        --word_idx;
        w = bid_bitmap_[word_idx];
    }
    const unsigned highest_bit = 63U - static_cast<unsigned>(std::countl_zero(w));
    return (word_idx << 6) + highest_bit;
}

std::size_t OrderBook::find_next_ask_level(std::size_t start_lvl) const noexcept {
    if (start_lvl == kInvalidLevel || asks_.empty() || start_lvl >= asks_.size()) return kInvalidLevel;
    std::size_t word_idx = start_lvl >> 6;
    const unsigned bit_idx = static_cast<unsigned>(start_lvl & 63);
    const std::uint64_t mask = (~0ULL) << bit_idx;
    std::uint64_t w = ask_bitmap_[word_idx] & mask;
    while (w == 0) {
        ++word_idx;
        if (word_idx >= ask_bitmap_.size()) return kInvalidLevel;
        w = ask_bitmap_[word_idx];
    }
    const unsigned lowest_bit = static_cast<unsigned>(std::countr_zero(w));
    return (word_idx << 6) + lowest_bit;
}

void OrderBook::append_to_level(std::size_t lvl, std::uint32_t pool_idx, Side side) noexcept {
    PriceLevel& level = (side == Side::Buy) ? bids_[lvl] : asks_[lvl];
    OrderNode& node = pool_[pool_idx];
    node.prev_idx = level.tail_idx;
    node.next_idx = kNullIdx;

    if (level.tail_idx != kNullIdx) {
        pool_[level.tail_idx].next_idx = pool_idx;
    } else {
        level.head_idx = pool_idx;
    }
    level.tail_idx = pool_idx;
    level.total_qty += node.qty;
    ++level.order_count;

    if (side == Side::Buy) {
        set_level_bit(bid_bitmap_, lvl);
        if (best_bid_lvl_ == kInvalidLevel || lvl > best_bid_lvl_) {
            best_bid_lvl_ = lvl;
        }
    } else {
        set_level_bit(ask_bitmap_, lvl);
        if (best_ask_lvl_ == kInvalidLevel || lvl < best_ask_lvl_) {
            best_ask_lvl_ = lvl;
        }
    }
}

void OrderBook::unlink_from_level(std::size_t lvl, std::uint32_t pool_idx, Side side) noexcept {
    PriceLevel& level = (side == Side::Buy) ? bids_[lvl] : asks_[lvl];
    const OrderNode& node = pool_[pool_idx];

    if (node.prev_idx != kNullIdx) {
        pool_[node.prev_idx].next_idx = node.next_idx;
    } else {
        level.head_idx = node.next_idx;
    }
    if (node.next_idx != kNullIdx) {
        pool_[node.next_idx].prev_idx = node.prev_idx;
    } else {
        level.tail_idx = node.prev_idx;
    }

    level.total_qty -= node.qty;
    --level.order_count;

    if (level.order_count == 0) {
        level.head_idx = kNullIdx;
        level.tail_idx = kNullIdx;
        level.total_qty = 0;
        if (side == Side::Buy) {
            clear_level_bit(bid_bitmap_, lvl);
            if (best_bid_lvl_ == lvl) {
                best_bid_lvl_ = find_prev_bid_level(lvl);
            }
        } else {
            clear_level_bit(ask_bitmap_, lvl);
            if (best_ask_lvl_ == lvl) {
                best_ask_lvl_ = find_next_ask_level(lvl);
            }
        }
    }
}

bool OrderBook::has_sufficient_fok_liquidity(
    Side side, std::size_t order_lvl, Qty needed
) const noexcept {
    Qty avail = 0;
    if (side == Side::Buy) {
        std::size_t lvl = best_ask_lvl_;
        while (lvl != kInvalidLevel && lvl <= order_lvl) {
            avail += asks_[lvl].total_qty;
            if (avail >= needed) return true;
            if (lvl + 1 >= asks_.size()) break;
            lvl = find_next_ask_level(lvl + 1);
        }
    } else {
        std::size_t lvl = best_bid_lvl_;
        while (lvl != kInvalidLevel && lvl >= order_lvl) {
            avail += bids_[lvl].total_qty;
            if (avail >= needed) return true;
            if (lvl == 0) break;
            lvl = find_prev_bid_level(lvl - 1);
        }
    }
    return avail >= needed;
}

ExecReport OrderBook::submit(const OrderRequest& req) noexcept {
    return submit_with_fills(req, nullptr, nullptr);
}

ExecReport OrderBook::submit_with_fills(
    const OrderRequest& req, FillCallback on_fill, void* fill_ctx
) noexcept {
    ExecReport rep{};
    rep.order_id = req.id;

    if (req.id == 0 || req.qty == 0 || !valid_price(req.price_ticks)) [[unlikely]] {
        rep.reject_reason = RejectReason::InvalidOrder;
        rep.remaining_qty = req.qty;
        return rep;
    }
    if (find_order_slot(req.id) != kNullIdx) [[unlikely]] {
        rep.reject_reason = RejectReason::DuplicateOrderId;
        rep.remaining_qty = req.qty;
        return rep;
    }

    const std::size_t order_lvl = to_level_idx(req.price_ticks);
    if (req.tif == TimeInForce::FOK && !has_sufficient_fok_liquidity(req.side, order_lvl, req.qty)) [[unlikely]] {
        rep.reject_reason = RejectReason::FokInsufficientLiquidity;
        rep.remaining_qty = req.qty;
        return rep;
    }

    Qty rem = req.qty;

    if (req.side == Side::Buy) {
        while (rem > 0 && best_ask_lvl_ != kInvalidLevel && best_ask_lvl_ <= order_lvl) {
            PriceLevel& ask_lvl = asks_[best_ask_lvl_];
            while (rem > 0 && ask_lvl.head_idx != kNullIdx) {
                const std::uint32_t maker_idx = ask_lvl.head_idx;
                OrderNode& maker = pool_[maker_idx];
                const Qty traded = std::min(rem, maker.qty);
                const OrderId maker_id = maker.id;
                const Side maker_side = maker.side;
                const PriceTicks maker_px = maker.price_ticks;
                const bool fully_filled = (traded == maker.qty);

                rem -= traded;
                rep.filled_qty += traded;
                rep.last_fill_price = maker_px;
                ++rep.trade_count;

                if (fully_filled) {
                    unlink_from_level(best_ask_lvl_, maker_idx, Side::Sell);
                    erase_order_slot(maker_id);
                    release_node(maker_idx);
                    --active_orders_;
                } else {
                    maker.qty -= traded;
                    ask_lvl.total_qty -= traded;
                }

                if (on_fill != nullptr) {
                    on_fill(fill_ctx, maker_id, maker_side, traded, maker_px, fully_filled);
                }
            }
        }
    } else {
        while (rem > 0 && best_bid_lvl_ != kInvalidLevel && best_bid_lvl_ >= order_lvl) {
            PriceLevel& bid_lvl = bids_[best_bid_lvl_];
            while (rem > 0 && bid_lvl.head_idx != kNullIdx) {
                const std::uint32_t maker_idx = bid_lvl.head_idx;
                OrderNode& maker = pool_[maker_idx];
                const Qty traded = std::min(rem, maker.qty);
                const OrderId maker_id = maker.id;
                const Side maker_side = maker.side;
                const PriceTicks maker_px = maker.price_ticks;
                const bool fully_filled = (traded == maker.qty);

                rem -= traded;
                rep.filled_qty += traded;
                rep.last_fill_price = maker_px;
                ++rep.trade_count;

                if (fully_filled) {
                    unlink_from_level(best_bid_lvl_, maker_idx, Side::Buy);
                    erase_order_slot(maker_id);
                    release_node(maker_idx);
                    --active_orders_;
                } else {
                    maker.qty -= traded;
                    bid_lvl.total_qty -= traded;
                }

                if (on_fill != nullptr) {
                    on_fill(fill_ctx, maker_id, maker_side, traded, maker_px, fully_filled);
                }
            }
        }
    }

    rep.remaining_qty = rem;
    rep.accepted = true;

    if (req.tif != TimeInForce::GTC) {
        rep.resting = false;
        return rep;
    }

    if (rem > 0) {
        const std::uint32_t pool_idx = allocate_node();
        if (pool_idx == kNullIdx) [[unlikely]] {
            // Order executed partially against resting liquidity, but pool is full for remainder.
            rep.reject_reason = RejectReason::PoolExhausted;
            rep.accepted = rep.filled_qty > 0;
            rep.resting = false;
            return rep;
        }
        OrderNode& node = pool_[pool_idx];
        node.id = req.id;
        node.price_ticks = req.price_ticks;
        node.qty = rem;
        node.side = req.side;
        insert_order_slot(req.id, pool_idx);
        append_to_level(order_lvl, pool_idx, req.side);
        ++active_orders_;
        rep.resting = true;
    }

    return rep;
}

ExecReport OrderBook::modify(OrderId id, Qty new_qty, PriceTicks new_price) noexcept {
    return modify_with_fills(id, new_qty, new_price, nullptr, nullptr);
}

ExecReport OrderBook::modify_with_fills(
    OrderId id, Qty new_qty, PriceTicks new_price, FillCallback on_fill, void* fill_ctx
) noexcept {
    ExecReport rep{};
    rep.order_id = id;

    const std::uint32_t pool_idx = find_order_slot(id);
    if (pool_idx == kNullIdx) [[unlikely]] {
        rep.reject_reason = RejectReason::OrderNotFound;
        return rep;
    }
    if (new_qty == 0 || !valid_price(new_price)) [[unlikely]] {
        rep.reject_reason = RejectReason::InvalidOrder;
        return rep;
    }

    OrderNode& node = pool_[pool_idx];
    if (new_price == node.price_ticks && new_qty <= node.qty) {
        const Qty delta = node.qty - new_qty;
        const std::size_t lvl = to_level_idx(node.price_ticks);
        PriceLevel& level = (node.side == Side::Buy) ? bids_[lvl] : asks_[lvl];
        node.qty = new_qty;
        level.total_qty -= delta;
        rep.accepted = true;
        rep.resting = true;
        rep.remaining_qty = new_qty;
        return rep;
    }

    const Side side = node.side;
    const std::size_t old_lvl = to_level_idx(node.price_ticks);
    unlink_from_level(old_lvl, pool_idx, side);
    erase_order_slot(id);
    release_node(pool_idx);
    --active_orders_;

    return submit_with_fills(
        OrderRequest{
            .id = id,
            .side = side,
            .price_ticks = new_price,
            .qty = new_qty,
            .timestamp_ns = 0,
            .tif = TimeInForce::GTC,
        },
        on_fill,
        fill_ctx
    );
}

bool OrderBook::cancel(OrderId id) noexcept {
    const std::uint32_t pool_idx = find_order_slot(id);
    if (pool_idx == kNullIdx) return false;

    const OrderNode& node = pool_[pool_idx];
    const std::size_t lvl = to_level_idx(node.price_ticks);
    unlink_from_level(lvl, pool_idx, node.side);
    erase_order_slot(id);
    release_node(pool_idx);
    --active_orders_;
    return true;
}

bool OrderBook::contains(OrderId id) const noexcept {
    return find_order_slot(id) != kNullIdx;
}

bool OrderBook::order_info(
    OrderId id, Side& side_out, PriceTicks& price_out, Qty& qty_out
) const noexcept {
    const std::uint32_t pool_idx = find_order_slot(id);
    if (pool_idx == kNullIdx) return false;
    const OrderNode& node = pool_[pool_idx];
    side_out = node.side;
    price_out = node.price_ticks;
    qty_out = node.qty;
    return true;
}

BboSnapshot OrderBook::bbo() const noexcept {
    BboSnapshot snap{};
    if (best_bid_lvl_ != kInvalidLevel) {
        snap.has_bid = true;
        snap.best_bid = to_price_ticks(best_bid_lvl_);
        snap.best_bid_qty = bids_[best_bid_lvl_].total_qty;
    }
    if (best_ask_lvl_ != kInvalidLevel) {
        snap.has_ask = true;
        snap.best_ask = to_price_ticks(best_ask_lvl_);
        snap.best_ask_qty = asks_[best_ask_lvl_].total_qty;
    }
    return snap;
}

std::size_t OrderBook::top_levels(
    Side side, LevelSnapshot* out, std::size_t max_levels
) const noexcept {
    if (out == nullptr || max_levels == 0) return 0;

    std::size_t count = 0;
    if (side == Side::Buy) {
        std::size_t lvl = best_bid_lvl_;
        while (lvl != kInvalidLevel && count < max_levels) {
            out[count++] = LevelSnapshot{
                .price_ticks = to_price_ticks(lvl),
                .total_qty = bids_[lvl].total_qty,
                .order_count = bids_[lvl].order_count,
            };
            if (lvl == 0) break;
            lvl = find_prev_bid_level(lvl - 1);
        }
    } else {
        std::size_t lvl = best_ask_lvl_;
        while (lvl != kInvalidLevel && count < max_levels) {
            out[count++] = LevelSnapshot{
                .price_ticks = to_price_ticks(lvl),
                .total_qty = asks_[lvl].total_qty,
                .order_count = asks_[lvl].order_count,
            };
            if (lvl + 1 >= asks_.size()) break;
            lvl = find_next_ask_level(lvl + 1);
        }
    }
    return count;
}

Qty OrderBook::level_qty(Side side, PriceTicks price_ticks) const noexcept {
    if (!valid_price(price_ticks)) return 0;
    const std::size_t lvl = to_level_idx(price_ticks);
    return (side == Side::Buy) ? bids_[lvl].total_qty : asks_[lvl].total_qty;
}

}  // namespace quant_cpp::lob
