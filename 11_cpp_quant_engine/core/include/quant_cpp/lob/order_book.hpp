#pragma once

#include "quant_cpp/lob/types.hpp"

#include <cstddef>
#include <span>
#include <vector>

namespace quant_cpp::lob {

struct OrderBookConfig {
    PriceTicks min_price_ticks{0};
    PriceTicks max_price_ticks{200'000};
    std::size_t max_orders{131'072};
};

/**
 * Zero-allocation (post-construction) price-time priority Limit Order Book.
 * Uses a contiguous array grid of price levels, C++20 bitmask BBO scanning,
 * an intrusive doubly-linked node pool, and an open-addressed flat hash table
 * with backward-shift deletion for O(1) order lookup and cancellation.
 */
class OrderBook {
public:
    explicit OrderBook(OrderBookConfig config = {});

    [[nodiscard]] ExecReport submit(const OrderRequest& req) noexcept;
    [[nodiscard]] ExecReport submit_with_fills(
        const OrderRequest& req, FillCallback on_fill, void* fill_ctx
    ) noexcept;
    [[nodiscard]] ExecReport modify(OrderId id, Qty new_qty, PriceTicks new_price) noexcept;
    [[nodiscard]] ExecReport modify_with_fills(
        OrderId id, Qty new_qty, PriceTicks new_price, FillCallback on_fill, void* fill_ctx
    ) noexcept;
    [[nodiscard]] bool cancel(OrderId id) noexcept;
    [[nodiscard]] bool contains(OrderId id) const noexcept;
    [[nodiscard]] bool order_info(
        OrderId id, Side& side_out, PriceTicks& price_out, Qty& qty_out
    ) const noexcept;

    [[nodiscard]] BboSnapshot bbo() const noexcept;
    [[nodiscard]] std::size_t top_levels(
        Side side, LevelSnapshot* out, std::size_t max_levels
    ) const noexcept;
    [[nodiscard]] std::size_t top_levels(
        Side side, std::span<LevelSnapshot> out
    ) const noexcept {
        return top_levels(side, out.data(), out.size());
    }
    [[nodiscard]] Qty level_qty(Side side, PriceTicks price_ticks) const noexcept;
    [[nodiscard]] std::size_t active_order_count() const noexcept { return active_orders_; }
    [[nodiscard]] std::size_t capacity() const noexcept { return pool_.size(); }
    [[nodiscard]] PriceTicks min_price_ticks() const noexcept { return cfg_.min_price_ticks; }
    [[nodiscard]] PriceTicks max_price_ticks() const noexcept { return cfg_.max_price_ticks; }

    void reset() noexcept;

private:
    struct OrderNode {
        OrderId id{0};
        PriceTicks price_ticks{0};
        Qty qty{0};
        Side side{Side::Buy};
        std::uint32_t prev_idx{kNullIdx};
        std::uint32_t next_idx{kNullIdx};
    };

    struct PriceLevel {
        std::uint32_t head_idx{kNullIdx};
        std::uint32_t tail_idx{kNullIdx};
        Qty total_qty{0};
        std::uint32_t order_count{0};
    };

    struct IdSlot {
        OrderId id{0};
        std::uint32_t pool_idx{kNullIdx};
    };

    OrderBookConfig cfg_;
    std::vector<OrderNode> pool_;
    std::vector<PriceLevel> bids_;
    std::vector<PriceLevel> asks_;
    std::vector<std::uint64_t> bid_bitmap_;
    std::vector<std::uint64_t> ask_bitmap_;
    std::vector<IdSlot> id_table_;
    std::size_t id_mask_{0};

    std::uint32_t free_head_{0};
    std::size_t active_orders_{0};
    std::size_t best_bid_lvl_{kInvalidLevel};
    std::size_t best_ask_lvl_{kInvalidLevel};

    [[nodiscard]] bool valid_price(PriceTicks price_ticks) const noexcept {
        return price_ticks >= cfg_.min_price_ticks && price_ticks <= cfg_.max_price_ticks;
    }
    [[nodiscard]] std::size_t to_level_idx(PriceTicks price_ticks) const noexcept {
        return static_cast<std::size_t>(price_ticks - cfg_.min_price_ticks);
    }
    [[nodiscard]] PriceTicks to_price_ticks(std::size_t lvl) const noexcept {
        return cfg_.min_price_ticks + static_cast<PriceTicks>(lvl);
    }

    [[nodiscard]] std::uint32_t allocate_node() noexcept;
    void release_node(std::uint32_t pool_idx) noexcept;

    [[nodiscard]] std::uint32_t find_order_slot(OrderId id) const noexcept;
    bool insert_order_slot(OrderId id, std::uint32_t pool_idx) noexcept;
    void erase_order_slot(OrderId id) noexcept;

    void set_level_bit(std::vector<std::uint64_t>& bm, std::size_t lvl) noexcept;
    void clear_level_bit(std::vector<std::uint64_t>& bm, std::size_t lvl) noexcept;
    [[nodiscard]] std::size_t find_prev_bid_level(std::size_t start_lvl) const noexcept;
    [[nodiscard]] std::size_t find_next_ask_level(std::size_t start_lvl) const noexcept;

    void append_to_level(std::size_t lvl, std::uint32_t pool_idx, Side side) noexcept;
    void unlink_from_level(std::size_t lvl, std::uint32_t pool_idx, Side side) noexcept;
    [[nodiscard]] bool has_sufficient_fok_liquidity(
        Side side, std::size_t order_lvl, Qty needed
    ) const noexcept;
};

}  // namespace quant_cpp::lob
