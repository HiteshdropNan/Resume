#pragma once

#include <cstdint>
#include <limits>

namespace quant_cpp::lob {

using OrderId = std::uint64_t;
using PriceTicks = std::int64_t;
using Qty = std::uint64_t;
using TimestampNs = std::uint64_t;

inline constexpr std::uint32_t kNullIdx = std::numeric_limits<std::uint32_t>::max();
inline constexpr std::size_t kInvalidLevel = std::numeric_limits<std::size_t>::max();

enum class Side : std::uint8_t {
    Buy = 0,
    Sell = 1,
};

enum class TimeInForce : std::uint8_t {
    GTC = 0,
    IOC = 1,
    FOK = 2,
};

enum class RejectReason : std::uint8_t {
    None = 0,
    InvalidOrder,
    DuplicateOrderId,
    PoolExhausted,
    MaxOrderQtyExceeded,
    MaxNotionalExceeded,
    PriceCollarBreached,
    NetPositionLimitExceeded,
    GrossPositionLimitExceeded,
    DrawdownKillSwitchTriggered,
    RateLimitExceeded,
    FokInsufficientLiquidity,
    OrderNotFound,
};

struct OrderRequest {
    OrderId id{0};
    Side side{Side::Buy};
    PriceTicks price_ticks{0};
    Qty qty{0};
    TimestampNs timestamp_ns{0};
    TimeInForce tif{TimeInForce::GTC};
};

struct LevelSnapshot {
    PriceTicks price_ticks{0};
    Qty total_qty{0};
    std::uint32_t order_count{0};
};

using FillCallback = void (*)(
    void* ctx, OrderId maker_id, Side maker_side, Qty filled_qty, PriceTicks fill_price, bool fully_filled
) noexcept;

struct ExecReport {
    OrderId order_id{0};
    Qty filled_qty{0};
    Qty remaining_qty{0};
    PriceTicks last_fill_price{0};
    std::uint32_t trade_count{0};
    RejectReason reject_reason{RejectReason::None};
    bool accepted{false};
    bool resting{false};
};

struct BboSnapshot {
    bool has_bid{false};
    bool has_ask{false};
    PriceTicks best_bid{0};
    Qty best_bid_qty{0};
    PriceTicks best_ask{0};
    Qty best_ask_qty{0};

    [[nodiscard]] constexpr PriceTicks spread_ticks() const noexcept {
        if (!has_bid || !has_ask) return 0;
        return best_ask - best_bid;
    }

    [[nodiscard]] constexpr double mid_price_ticks() const noexcept {
        if (has_bid && has_ask) {
            return 0.5 * (static_cast<double>(best_bid) + static_cast<double>(best_ask));
        }
        if (has_bid) return static_cast<double>(best_bid);
        if (has_ask) return static_cast<double>(best_ask);
        return 0.0;
    }

    [[nodiscard]] constexpr double imbalance() const noexcept {
        const double denom = static_cast<double>(best_bid_qty + best_ask_qty);
        if (denom <= 0.0) return 0.0;
        return (static_cast<double>(best_bid_qty) - static_cast<double>(best_ask_qty)) / denom;
    }
};

}  // namespace quant_cpp::lob
