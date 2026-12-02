#include "quant_cpp/credit/cds_copula.hpp"
#include "quant_cpp/lob/order_book.hpp"
#include "quant_cpp/lob/risk_gate.hpp"
#include "quant_cpp/mc/bsm.hpp"
#include "quant_cpp/mc/heston_mc.hpp"
#include "quant_cpp/mc/optimal_hedging.hpp"
#include "quant_cpp/mc/sobol.hpp"

#include <chrono>
#include <cstdint>
#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/vector.h>
#include <span>
#include <stdexcept>
#include <tuple>
#include <vector>

namespace nb = nanobind;
using namespace quant_cpp::lob;
using namespace quant_cpp::mc;

namespace {

nb::ndarray<nb::numpy, double, nb::ndim<1>> py_bsm_price_batch(
    nb::ndarray<const double, nb::ndim<1>, nb::c_contig> spots,
    nb::ndarray<const double, nb::ndim<1>, nb::c_contig> strikes,
    nb::ndarray<const double, nb::ndim<1>, nb::c_contig> rates,
    nb::ndarray<const double, nb::ndim<1>, nb::c_contig> maturities,
    nb::ndarray<const double, nb::ndim<1>, nb::c_contig> vols,
    OptionType type,
    unsigned n_threads
) {
    const std::size_t n = spots.shape(0);
    if (strikes.shape(0) != n || rates.shape(0) != n || maturities.shape(0) != n ||
        vols.shape(0) != n) {
        throw std::invalid_argument("All input arrays must have the same 1D length");
    }

    auto* out_buf = new double[n];
    nb::capsule owner(out_buf, [](void* p) noexcept { delete[] static_cast<double*>(p); });

    const std::span<const double> s_span(spots.data(), n);
    const std::span<const double> k_span(strikes.data(), n);
    const std::span<const double> r_span(rates.data(), n);
    const std::span<const double> t_span(maturities.data(), n);
    const std::span<const double> v_span(vols.data(), n);
    const std::span<double> out_span(out_buf, n);

    {
        nb::gil_scoped_release release;
        bsm_price_batch(s_span, k_span, r_span, t_span, v_span, out_span, type, n_threads);
    }

    return nb::ndarray<nb::numpy, double, nb::ndim<1>>(out_buf, {n}, owner);
}

nb::ndarray<nb::numpy, double, nb::ndim<1>> py_bsm_implied_vol_batch(
    nb::ndarray<const double, nb::ndim<1>, nb::c_contig> market_prices,
    nb::ndarray<const double, nb::ndim<1>, nb::c_contig> spots,
    nb::ndarray<const double, nb::ndim<1>, nb::c_contig> strikes,
    nb::ndarray<const double, nb::ndim<1>, nb::c_contig> rates,
    nb::ndarray<const double, nb::ndim<1>, nb::c_contig> maturities,
    OptionType type,
    unsigned n_threads
) {
    const std::size_t n = market_prices.shape(0);
    if (spots.shape(0) != n || strikes.shape(0) != n || rates.shape(0) != n ||
        maturities.shape(0) != n) {
        throw std::invalid_argument("All input arrays must have the same 1D length");
    }

    auto* out_buf = new double[n];
    nb::capsule owner(out_buf, [](void* p) noexcept { delete[] static_cast<double*>(p); });

    const std::span<const double> mp_span(market_prices.data(), n);
    const std::span<const double> s_span(spots.data(), n);
    const std::span<const double> k_span(strikes.data(), n);
    const std::span<const double> r_span(rates.data(), n);
    const std::span<const double> t_span(maturities.data(), n);
    const std::span<double> out_span(out_buf, n);

    {
        nb::gil_scoped_release release;
        bsm_implied_vol_batch(mp_span, s_span, k_span, r_span, t_span, out_span, type, n_threads);
    }

    return nb::ndarray<nb::numpy, double, nb::ndim<1>>(out_buf, {n}, owner);
}

std::tuple<std::size_t, std::size_t, std::uint64_t, double> py_lob_replay_batch(
    OrderBook& book,
    PreTradeRiskGate& gate,
    nb::ndarray<const std::uint64_t, nb::ndim<1>, nb::c_contig> ids,
    nb::ndarray<const std::uint8_t, nb::ndim<1>, nb::c_contig> sides,
    nb::ndarray<const std::int64_t, nb::ndim<1>, nb::c_contig> price_ticks,
    nb::ndarray<const std::uint64_t, nb::ndim<1>, nb::c_contig> qtys,
    nb::ndarray<const std::uint64_t, nb::ndim<1>, nb::c_contig> timestamps_ns,
    PriceTicks ref_price_ticks
) {
    const std::size_t n = ids.shape(0);
    if (sides.shape(0) != n || price_ticks.shape(0) != n || qtys.shape(0) != n ||
        timestamps_ns.shape(0) != n) {
        throw std::invalid_argument("All order arrays must have the same 1D length");
    }

    const std::uint64_t* id_ptr = ids.data();
    const std::uint8_t* side_ptr = sides.data();
    const std::int64_t* px_ptr = price_ticks.data();
    const std::uint64_t* qty_ptr = qtys.data();
    const std::uint64_t* ts_ptr = timestamps_ns.data();

    std::size_t accepted = 0;
    std::size_t rejected = 0;
    std::uint64_t total_filled = 0;
    double elapsed_ms = 0.0;

    {
        nb::gil_scoped_release release;
        const auto t0 = std::chrono::steady_clock::now();
        for (std::size_t i = 0; i < n; ++i) {
            const OrderRequest req{
                .id = id_ptr[i],
                .side = (side_ptr[i] == 0) ? Side::Buy : Side::Sell,
                .price_ticks = px_ptr[i],
                .qty = qty_ptr[i],
                .timestamp_ns = ts_ptr[i],
            };
            const ExecReport rep = gate.submit_with_risk(book, req, ref_price_ticks);
            if (rep.accepted) {
                ++accepted;
                total_filled += rep.filled_qty;
            } else {
                ++rejected;
            }
        }
        const auto t1 = std::chrono::steady_clock::now();
        elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }

    return {accepted, rejected, total_filled, elapsed_ms};
}

nb::ndarray<nb::numpy, double, nb::ndim<2>> py_sobol_batch(
    std::size_t n_points, std::size_t dim, bool as_normals, bool skip_origin
) {
    if (n_points == 0) {
        auto* buf = new double[1];
        nb::capsule owner(buf, [](void* p) noexcept { delete[] static_cast<double*>(p); });
        return nb::ndarray<nb::numpy, double, nb::ndim<2>>(buf, {0, dim}, owner);
    }
    auto* out_buf = new double[n_points * dim];
    nb::capsule owner(out_buf, [](void* p) noexcept { delete[] static_cast<double*>(p); });
    {
        nb::gil_scoped_release release;
        SobolSequence seq(dim);
        if (skip_origin) {
            seq.seek(1ULL);
        }
        for (std::size_t i = 0; i < n_points; ++i) {
            std::span<double> row(out_buf + i * dim, dim);
            if (as_normals) {
                seq.next_normals(row);
            } else {
                seq.next_uniforms(row);
            }
        }
    }
    return nb::ndarray<nb::numpy, double, nb::ndim<2>>(out_buf, {n_points, dim}, owner);
}

nb::ndarray<nb::numpy, double, nb::ndim<2>> py_simulate_hazard_copula(
    nb::ndarray<const double, nb::ndim<1>, nb::c_contig> maturities,
    nb::ndarray<const double, nb::ndim<2>, nb::c_contig> hazard_rates,
    nb::ndarray<const double, nb::ndim<2>, nb::c_contig> corr_matrix,
    quant_cpp::credit::CopulaType copula,
    double t_df,
    std::size_t n_sims,
    std::uint64_t seed,
    unsigned n_threads,
    bool use_sobol
) {
    const std::size_t n_names = hazard_rates.shape(0);
    const std::size_t n_knots = hazard_rates.shape(1);
    if (maturities.shape(0) != n_knots) {
        throw std::invalid_argument("maturities length must match hazard_rates.shape[1]");
    }
    if (corr_matrix.shape(0) != n_names || corr_matrix.shape(1) != n_names) {
        throw std::invalid_argument("corr_matrix must have shape (n_names, n_names)");
    }

    auto* out_buf = new double[std::max<std::size_t>(1, n_sims * n_names)];
    nb::capsule owner(out_buf, [](void* p) noexcept { delete[] static_cast<double*>(p); });
    const std::span<const double> mat_span(maturities.data(), n_knots);
    const std::span<const double> haz_span(hazard_rates.data(), n_names * n_knots);
    const std::span<const double> corr_span(corr_matrix.data(), n_names * n_names);
    const std::span<double> out_span(out_buf, n_sims * n_names);

    {
        nb::gil_scoped_release release;
        quant_cpp::credit::simulate_hazard_copula_default_times(
            mat_span, haz_span, n_names, corr_span, out_span,
            n_sims, copula, t_df, seed, n_threads, use_sobol
        );
    }
    return nb::ndarray<nb::numpy, double, nb::ndim<2>>(out_buf, {n_sims, n_names}, owner);
}

}  // namespace

NB_MODULE(_quant_cpp, m) {
    m.doc() = "C++20 zero-allocation LOB/Pre-Trade Risk Gate and parallel Monte Carlo pricing kernels";

    nb::enum_<Side>(m, "Side")
        .value("Buy", Side::Buy)
        .value("Sell", Side::Sell);

    nb::enum_<TimeInForce>(m, "TimeInForce")
        .value("GTC", TimeInForce::GTC)
        .value("IOC", TimeInForce::IOC)
        .value("FOK", TimeInForce::FOK);

    nb::enum_<RejectReason>(m, "RejectReason")
        .value("None_", RejectReason::None)
        .value("InvalidOrder", RejectReason::InvalidOrder)
        .value("DuplicateOrderId", RejectReason::DuplicateOrderId)
        .value("PoolExhausted", RejectReason::PoolExhausted)
        .value("MaxOrderQtyExceeded", RejectReason::MaxOrderQtyExceeded)
        .value("MaxNotionalExceeded", RejectReason::MaxNotionalExceeded)
        .value("PriceCollarBreached", RejectReason::PriceCollarBreached)
        .value("NetPositionLimitExceeded", RejectReason::NetPositionLimitExceeded)
        .value("GrossPositionLimitExceeded", RejectReason::GrossPositionLimitExceeded)
        .value("DrawdownKillSwitchTriggered", RejectReason::DrawdownKillSwitchTriggered)
        .value("RateLimitExceeded", RejectReason::RateLimitExceeded)
        .value("FokInsufficientLiquidity", RejectReason::FokInsufficientLiquidity)
        .value("OrderNotFound", RejectReason::OrderNotFound);

    nb::class_<OrderRequest>(m, "OrderRequest")
        .def(nb::init<>())
        .def(nb::init<OrderId, Side, PriceTicks, Qty, TimestampNs, TimeInForce>(),
             nb::arg("id"), nb::arg("side"), nb::arg("price_ticks"), nb::arg("qty"),
             nb::arg("timestamp_ns") = 0, nb::arg("tif") = TimeInForce::GTC)
        .def_rw("id", &OrderRequest::id)
        .def_rw("side", &OrderRequest::side)
        .def_rw("price_ticks", &OrderRequest::price_ticks)
        .def_rw("qty", &OrderRequest::qty)
        .def_rw("timestamp_ns", &OrderRequest::timestamp_ns)
        .def_rw("tif", &OrderRequest::tif);

    nb::class_<LevelSnapshot>(m, "LevelSnapshot")
        .def_ro("price_ticks", &LevelSnapshot::price_ticks)
        .def_ro("total_qty", &LevelSnapshot::total_qty)
        .def_ro("order_count", &LevelSnapshot::order_count);

    nb::class_<ExecReport>(m, "ExecReport")
        .def_ro("order_id", &ExecReport::order_id)
        .def_ro("filled_qty", &ExecReport::filled_qty)
        .def_ro("remaining_qty", &ExecReport::remaining_qty)
        .def_ro("last_fill_price", &ExecReport::last_fill_price)
        .def_ro("trade_count", &ExecReport::trade_count)
        .def_ro("reject_reason", &ExecReport::reject_reason)
        .def_ro("accepted", &ExecReport::accepted)
        .def_ro("resting", &ExecReport::resting);

    nb::class_<BboSnapshot>(m, "BboSnapshot")
        .def_ro("has_bid", &BboSnapshot::has_bid)
        .def_ro("has_ask", &BboSnapshot::has_ask)
        .def_ro("best_bid", &BboSnapshot::best_bid)
        .def_ro("best_bid_qty", &BboSnapshot::best_bid_qty)
        .def_ro("best_ask", &BboSnapshot::best_ask)
        .def_ro("best_ask_qty", &BboSnapshot::best_ask_qty)
        .def("spread_ticks", &BboSnapshot::spread_ticks)
        .def("mid_price_ticks", &BboSnapshot::mid_price_ticks)
        .def("imbalance", &BboSnapshot::imbalance);

    nb::class_<OrderBookConfig>(m, "OrderBookConfig")
        .def(nb::init<>())
        .def_rw("min_price_ticks", &OrderBookConfig::min_price_ticks)
        .def_rw("max_price_ticks", &OrderBookConfig::max_price_ticks)
        .def_rw("max_orders", &OrderBookConfig::max_orders);

    nb::class_<OrderBook>(m, "OrderBook")
        .def(nb::init<OrderBookConfig>(), nb::arg("config") = OrderBookConfig{})
        .def("submit", &OrderBook::submit, nb::arg("req"))
        .def("modify", &OrderBook::modify, nb::arg("id"), nb::arg("new_qty"), nb::arg("new_price"))
        .def("cancel", &OrderBook::cancel, nb::arg("id"))
        .def("contains", &OrderBook::contains, nb::arg("id"))
        .def("bbo", &OrderBook::bbo)
        .def("top_levels",
             [](const OrderBook& book, Side side, std::size_t depth) {
                 std::vector<LevelSnapshot> levels(depth);
                 const std::size_t n = book.top_levels(side, levels.data(), levels.size());
                 levels.resize(n);
                 return levels;
             },
             nb::arg("side"), nb::arg("depth") = 10)
        .def("top_levels_array",
             [](const OrderBook& book, Side side, std::size_t depth) {
                 std::vector<LevelSnapshot> tmp(depth);
                 const std::size_t n = book.top_levels(side, tmp.data(), tmp.size());
                 auto* out_buf = new std::int64_t[n * 3];
                 nb::capsule owner(out_buf, [](void* p) noexcept { delete[] static_cast<std::int64_t*>(p); });
                 for (std::size_t i = 0; i < n; ++i) {
                     out_buf[i * 3 + 0] = tmp[i].price_ticks;
                     out_buf[i * 3 + 1] = static_cast<std::int64_t>(tmp[i].total_qty);
                     out_buf[i * 3 + 2] = static_cast<std::int64_t>(tmp[i].order_count);
                 }
                 return nb::ndarray<nb::numpy, std::int64_t, nb::ndim<2>>(out_buf, {n, 3}, owner);
             },
             nb::arg("side"), nb::arg("depth") = 10)
        .def("level_qty", &OrderBook::level_qty, nb::arg("side"), nb::arg("price_ticks"))
        .def("active_order_count", &OrderBook::active_order_count)
        .def("capacity", &OrderBook::capacity)
        .def("reset", &OrderBook::reset);

    nb::class_<RiskConfig>(m, "RiskConfig")
        .def(nb::init<>())
        .def_rw("tick_size", &RiskConfig::tick_size)
        .def_rw("max_order_qty", &RiskConfig::max_order_qty)
        .def_rw("max_order_notional", &RiskConfig::max_order_notional)
        .def_rw("price_collar_bps", &RiskConfig::price_collar_bps)
        .def_rw("max_net_position", &RiskConfig::max_net_position)
        .def_rw("max_gross_position", &RiskConfig::max_gross_position)
        .def_rw("max_drawdown", &RiskConfig::max_drawdown)
        .def_rw("max_orders_per_window", &RiskConfig::max_orders_per_window)
        .def_rw("rate_window_ns", &RiskConfig::rate_window_ns)
        .def_rw("max_tracked_orders", &RiskConfig::max_tracked_orders);

    nb::class_<RiskDecision>(m, "RiskDecision")
        .def_ro("allowed", &RiskDecision::allowed)
        .def_ro("reason", &RiskDecision::reason);

    nb::class_<PreTradeRiskGate>(m, "PreTradeRiskGate")
        .def(nb::init<RiskConfig>(), nb::arg("config") = RiskConfig{})
        .def("evaluate", &PreTradeRiskGate::evaluate, nb::arg("req"), nb::arg("ref_price_ticks") = 0)
        .def("submit_with_risk", &PreTradeRiskGate::submit_with_risk,
             nb::arg("book"), nb::arg("req"), nb::arg("ref_price_ticks") = 0)
        .def("modify_with_risk", &PreTradeRiskGate::modify_with_risk,
             nb::arg("book"), nb::arg("id"), nb::arg("new_qty"), nb::arg("new_price"),
             nb::arg("timestamp_ns") = 0, nb::arg("ref_price_ticks") = 0)
        .def("cancel_with_risk", &PreTradeRiskGate::cancel_with_risk, nb::arg("book"), nb::arg("id"))
        .def("on_passive_fill", &PreTradeRiskGate::on_passive_fill,
             nb::arg("order_id"), nb::arg("filled_qty"), nb::arg("fill_price_ticks"))
        .def("update_mark_to_market", &PreTradeRiskGate::update_mark_to_market, nb::arg("mark_price_ticks"))
        .def("reset", &PreTradeRiskGate::reset)
        .def_prop_ro("net_position", &PreTradeRiskGate::net_position)
        .def_prop_ro("open_buy_qty", &PreTradeRiskGate::open_buy_qty)
        .def_prop_ro("open_sell_qty", &PreTradeRiskGate::open_sell_qty)
        .def_prop_ro("open_order_count", &PreTradeRiskGate::open_order_count)
        .def_prop_ro("current_drawdown", &PreTradeRiskGate::current_drawdown)
        .def_prop_ro("kill_switch_tripped", &PreTradeRiskGate::kill_switch_tripped);

    m.def("lob_replay_batch", &py_lob_replay_batch,
          nb::arg("book"), nb::arg("gate"), nb::arg("ids"), nb::arg("sides"),
          nb::arg("price_ticks"), nb::arg("qtys"), nb::arg("timestamps_ns"),
          nb::arg("ref_price_ticks") = 0);

    nb::enum_<OptionType>(m, "OptionType")
        .value("Call", OptionType::Call)
        .value("Put", OptionType::Put);

    nb::class_<BsmGreeks>(m, "BsmGreeks")
        .def_ro("price", &BsmGreeks::price)
        .def_ro("delta", &BsmGreeks::delta)
        .def_ro("gamma", &BsmGreeks::gamma)
        .def_ro("vega", &BsmGreeks::vega)
        .def_ro("theta", &BsmGreeks::theta)
        .def_ro("rho", &BsmGreeks::rho);

    m.def("bsm_avx2_fma_enabled", &bsm_avx2_fma_enabled);
    m.def("bsm_price", &bsm_price, nb::arg("S"), nb::arg("K"), nb::arg("r"),
          nb::arg("T"), nb::arg("sigma"), nb::arg("option_type") = OptionType::Call);
    m.def("bsm_greeks", &bsm_greeks, nb::arg("S"), nb::arg("K"), nb::arg("r"),
          nb::arg("T"), nb::arg("sigma"), nb::arg("option_type") = OptionType::Call);
    m.def("bsm_implied_vol", &bsm_implied_vol,
          nb::arg("market_price"), nb::arg("S"), nb::arg("K"), nb::arg("r"),
          nb::arg("T"), nb::arg("option_type") = OptionType::Call,
          nb::arg("tol") = 1e-9, nb::arg("max_iter") = 64);

    m.def("bsm_price_batch", &py_bsm_price_batch,
          nb::arg("spots"), nb::arg("strikes"), nb::arg("rates"),
          nb::arg("maturities"), nb::arg("vols"),
          nb::arg("option_type") = OptionType::Call, nb::arg("n_threads") = 0);
    m.def("bsm_implied_vol_batch", &py_bsm_implied_vol_batch,
          nb::arg("market_prices"), nb::arg("spots"), nb::arg("strikes"),
          nb::arg("rates"), nb::arg("maturities"),
          nb::arg("option_type") = OptionType::Call, nb::arg("n_threads") = 0);

    nb::class_<HestonParams>(m, "HestonParams")
        .def(nb::init<>())
        .def_rw("S0", &HestonParams::S0)
        .def_rw("K", &HestonParams::K)
        .def_rw("r", &HestonParams::r)
        .def_rw("T", &HestonParams::T)
        .def_rw("v0", &HestonParams::v0)
        .def_rw("kappa", &HestonParams::kappa)
        .def_rw("theta", &HestonParams::theta)
        .def_rw("sigma_v", &HestonParams::sigma_v)
        .def_rw("rho", &HestonParams::rho)
        .def("satisfies_feller", &HestonParams::satisfies_feller);

    nb::class_<HestonMcResult>(m, "HestonMcResult")
        .def_ro("price", &HestonMcResult::price)
        .def_ro("std_error", &HestonMcResult::std_error)
        .def_ro("elapsed_ms", &HestonMcResult::elapsed_ms)
        .def_ro("n_paths", &HestonMcResult::n_paths)
        .def_ro("threads_used", &HestonMcResult::threads_used);

    nb::class_<DeltaHedgeResult>(m, "DeltaHedgeResult")
        .def_ro("mean_pnl_error", &DeltaHedgeResult::mean_pnl_error)
        .def_ro("std_pnl_error", &DeltaHedgeResult::std_pnl_error)
        .def_ro("relative_tracking_error", &DeltaHedgeResult::relative_tracking_error)
        .def_ro("initial_option_price", &DeltaHedgeResult::initial_option_price)
        .def_ro("elapsed_ms", &DeltaHedgeResult::elapsed_ms)
        .def_ro("n_paths", &DeltaHedgeResult::n_paths);

    m.def("heston_mc_price",
          [](const HestonParams& p, std::size_t n_paths, std::size_t n_steps,
             std::uint64_t seed, unsigned n_threads, bool antithetic) {
              nb::gil_scoped_release release;
              return heston_mc_price(p, n_paths, n_steps, seed, n_threads, antithetic);
          },
          nb::arg("params"), nb::arg("n_paths") = 25'000, nb::arg("n_steps") = 100,
          nb::arg("seed") = 42, nb::arg("n_threads") = 0, nb::arg("antithetic") = true);

    m.def("heston_dynamic_delta_hedge_mc",
          [](const HestonParams& p, double initial_call_price, std::size_t n_paths,
             std::size_t n_steps, std::uint64_t seed, unsigned n_threads) {
              nb::gil_scoped_release release;
              return heston_dynamic_delta_hedge_mc(
                  p, initial_call_price, n_paths, n_steps, seed, n_threads
              );
          },
          nb::arg("params"), nb::arg("initial_call_price"), nb::arg("n_paths") = 1'000,
          nb::arg("n_steps") = 52, nb::arg("seed") = 42, nb::arg("n_threads") = 0);

    // ---- DH: Sobol QMC, Statistical Inverse/CDF, Vol-Arb & Hull-White MVD ----
    m.def("norm_inv_cdf", &norm_inv_cdf, nb::arg("p"));
    m.def("student_t_cdf", &student_t_cdf, nb::arg("x"), nb::arg("df"));
    m.def("chi2_inv_cdf", &chi2_inv_cdf, nb::arg("p"), nb::arg("df"));
    m.def("sobol_uniforms_batch",
          [](std::size_t n_points, std::size_t dim, bool skip_origin) {
              return py_sobol_batch(n_points, dim, false, skip_origin);
          },
          nb::arg("n_points"), nb::arg("dim"), nb::arg("skip_origin") = false);
    m.def("sobol_normals_batch",
          [](std::size_t n_points, std::size_t dim, bool skip_origin) {
              return py_sobol_batch(n_points, dim, true, skip_origin);
          },
          nb::arg("n_points"), nb::arg("dim"), nb::arg("skip_origin") = true);

    nb::enum_<DiscretizationScheme>(m, "DiscretizationScheme")
        .value("Euler", DiscretizationScheme::Euler)
        .value("Milstein", DiscretizationScheme::Milstein)
        .value("MertonJump", DiscretizationScheme::MertonJump);

    nb::class_<VolArbHedgeParams>(m, "VolArbHedgeParams")
        .def(nb::init<>())
        .def_rw("S0", &VolArbHedgeParams::S0)
        .def_rw("K", &VolArbHedgeParams::K)
        .def_rw("r", &VolArbHedgeParams::r)
        .def_rw("T", &VolArbHedgeParams::T)
        .def_rw("sigma_implied", &VolArbHedgeParams::sigma_implied)
        .def_rw("sigma_realized", &VolArbHedgeParams::sigma_realized)
        .def_rw("sigma_hedge", &VolArbHedgeParams::sigma_hedge)
        .def_rw("jump_lambda", &VolArbHedgeParams::jump_lambda)
        .def_rw("jump_mean", &VolArbHedgeParams::jump_mean)
        .def_rw("jump_vol", &VolArbHedgeParams::jump_vol)
        .def_rw("option_type", &VolArbHedgeParams::type);

    nb::class_<VolArbHedgeResult>(m, "VolArbHedgeResult")
        .def_ro("mean_pv_pnl", &VolArbHedgeResult::mean_pv_pnl)
        .def_ro("std_pv_pnl", &VolArbHedgeResult::std_pv_pnl)
        .def_ro("mean_gamma_explained_pnl", &VolArbHedgeResult::mean_gamma_explained_pnl)
        .def_ro("theoretical_pv_edge", &VolArbHedgeResult::theoretical_pv_edge)
        .def_ro("elapsed_ms", &VolArbHedgeResult::elapsed_ms)
        .def_ro("n_paths", &VolArbHedgeResult::n_paths)
        .def_ro("threads_used", &VolArbHedgeResult::threads_used);

    nb::class_<MvdFitResult>(m, "MvdFitResult")
        .def_ro("a", &MvdFitResult::a)
        .def_ro("b", &MvdFitResult::b)
        .def_ro("c", &MvdFitResult::c)
        .def_ro("bs_sse_oos", &MvdFitResult::bs_sse_oos)
        .def_ro("mv_sse_oos", &MvdFitResult::mv_sse_oos)
        .def_ro("hedging_gain_oos", &MvdFitResult::hedging_gain_oos)
        .def_ro("bucket_centers", &MvdFitResult::bucket_centers)
        .def_ro("bucket_gain_oos", &MvdFitResult::bucket_gain_oos)
        .def_ro("elapsed_ms", &MvdFitResult::elapsed_ms)
        .def_ro("n_train_obs", &MvdFitResult::n_train_obs)
        .def_ro("n_test_obs", &MvdFitResult::n_test_obs);

    m.def("simulate_vol_arb_hedging",
          [](const VolArbHedgeParams& params, std::size_t n_paths, std::size_t n_steps,
             std::uint64_t seed, unsigned n_threads, DiscretizationScheme scheme,
             bool use_sobol_bridge) {
              nb::gil_scoped_release release;
              return simulate_vol_arb_hedging(
                  params, n_paths, n_steps, seed, n_threads, scheme, use_sobol_bridge
              );
          },
          nb::arg("params"), nb::arg("n_paths") = 10'000, nb::arg("n_steps") = 52,
          nb::arg("seed") = 42, nb::arg("n_threads") = 0,
          nb::arg("scheme") = DiscretizationScheme::Milstein,
          nb::arg("use_sobol_bridge") = false);

    m.def("run_hull_white_mvd_experiment",
          [](const HestonParams& dynamics, std::size_t n_train_paths, std::size_t n_test_paths,
             std::size_t n_steps, std::uint64_t seed, unsigned n_threads, OptionType option_type) {
              nb::gil_scoped_release release;
              return run_hull_white_mvd_experiment(
                  dynamics, n_train_paths, n_test_paths, n_steps, seed, n_threads, option_type
              );
          },
          nb::arg("dynamics"), nb::arg("n_train_paths") = 400, nb::arg("n_test_paths") = 400,
          nb::arg("n_steps") = 26, nb::arg("seed") = 42, nb::arg("n_threads") = 0,
          nb::arg("option_type") = OptionType::Call);

    // ---- CR: Credit Risk CDS Bootstrapping & Basket Copula Engine ----
    using namespace quant_cpp::credit;

    nb::enum_<CopulaType>(m, "CopulaType")
        .value("Gaussian", CopulaType::Gaussian)
        .value("StudentT", CopulaType::StudentT);

    nb::class_<CdsCurveSpec>(m, "CdsCurveSpec")
        .def(nb::init<>())
        .def_rw("maturities", &CdsCurveSpec::maturities)
        .def_rw("spreads_bps", &CdsCurveSpec::spreads_bps)
        .def_rw("discount_factors", &CdsCurveSpec::discount_factors)
        .def_rw("recovery_rate", &CdsCurveSpec::recovery_rate);

    nb::class_<CdsBootstrapResult>(m, "CdsBootstrapResult")
        .def_ro("survival_probs", &CdsBootstrapResult::survival_probs)
        .def_ro("hazard_rates", &CdsBootstrapResult::hazard_rates);

    nb::class_<BasketCdsConfig>(m, "BasketCdsConfig")
        .def(nb::init<>())
        .def_rw("name_curves", &BasketCdsConfig::name_curves)
        .def_rw("corr_matrix_flat", &BasketCdsConfig::corr_matrix_flat)
        .def_rw("maturity_years", &BasketCdsConfig::maturity_years)
        .def_rw("payment_freq_years", &BasketCdsConfig::payment_freq_years)
        .def_rw("copula", &BasketCdsConfig::copula)
        .def_rw("t_df", &BasketCdsConfig::t_df);

    nb::class_<BasketCdsResult>(m, "BasketCdsResult")
        .def_ro("kth_fair_spreads_bps", &BasketCdsResult::kth_fair_spreads_bps)
        .def_ro("kth_pv_protection", &BasketCdsResult::kth_pv_protection)
        .def_ro("kth_pv_annuity", &BasketCdsResult::kth_pv_annuity)
        .def_ro("marginal_1y_def_rates", &BasketCdsResult::marginal_1y_def_rates)
        .def_ro("marginal_5y_def_rates", &BasketCdsResult::marginal_5y_def_rates)
        .def_ro("cs01_by_name_bps", &BasketCdsResult::cs01_by_name_bps)
        .def_ro("elapsed_ms", &BasketCdsResult::elapsed_ms)
        .def_ro("n_sims", &BasketCdsResult::n_sims)
        .def_ro("threads_used", &BasketCdsResult::threads_used);

    m.def("bootstrap_cds_curve", &bootstrap_cds_curve, nb::arg("spec"));
    m.def("simulate_hazard_copula_batch", &py_simulate_hazard_copula,
          nb::arg("maturities"), nb::arg("hazard_rates"), nb::arg("corr_matrix"),
          nb::arg("copula") = CopulaType::Gaussian, nb::arg("t_df") = 5.0,
          nb::arg("n_sims") = 50'000, nb::arg("seed") = 42,
          nb::arg("n_threads") = 0, nb::arg("use_sobol") = false);
    m.def("price_basket_cds_mc",
          [](const BasketCdsConfig& config, std::size_t n_sims, std::uint64_t seed,
             unsigned n_threads, bool use_sobol, bool compute_cs01) {
              nb::gil_scoped_release release;
              return price_basket_cds_mc(
                  config, n_sims, seed, n_threads, use_sobol, compute_cs01
              );
          },
          nb::arg("config"), nb::arg("n_sims") = 50'000, nb::arg("seed") = 42,
          nb::arg("n_threads") = 0, nb::arg("use_sobol") = false, nb::arg("compute_cs01") = false);
}
