#include "quant_cpp/mc/sobol.hpp"
#include "quant_cpp/mc/bsm.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <queue>
#include <stdexcept>

namespace quant_cpp::mc {

namespace {

struct JoeKuoSpec {
    std::uint16_t poly;
    std::uint8_t deg;
    std::array<std::uint16_t, 10> m_init;
};

// First 128 Joe-Kuo (2008) Sobol primitive polynomials and initial direction integers.
inline constexpr std::array<JoeKuoSpec, kMaxSobolDims> kJoeKuoTable = {{
    {1U, 0U, {0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U}},
    {3U, 1U, {1U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U}},
    {7U, 2U, {1U, 3U, 0U, 0U, 0U, 0U, 0U, 0U, 0U, 0U}},
    {11U, 3U, {1U, 3U, 1U, 0U, 0U, 0U, 0U, 0U, 0U, 0U}},
    {13U, 3U, {1U, 1U, 1U, 0U, 0U, 0U, 0U, 0U, 0U, 0U}},
    {19U, 4U, {1U, 1U, 3U, 3U, 0U, 0U, 0U, 0U, 0U, 0U}},
    {25U, 4U, {1U, 3U, 5U, 13U, 0U, 0U, 0U, 0U, 0U, 0U}},
    {37U, 5U, {1U, 1U, 5U, 5U, 17U, 0U, 0U, 0U, 0U, 0U}},
    {41U, 5U, {1U, 1U, 5U, 5U, 5U, 0U, 0U, 0U, 0U, 0U}},
    {47U, 5U, {1U, 1U, 7U, 11U, 19U, 0U, 0U, 0U, 0U, 0U}},
    {55U, 5U, {1U, 1U, 5U, 1U, 1U, 0U, 0U, 0U, 0U, 0U}},
    {59U, 5U, {1U, 1U, 1U, 3U, 11U, 0U, 0U, 0U, 0U, 0U}},
    {61U, 5U, {1U, 3U, 5U, 5U, 31U, 0U, 0U, 0U, 0U, 0U}},
    {67U, 6U, {1U, 3U, 3U, 9U, 7U, 49U, 0U, 0U, 0U, 0U}},
    {91U, 6U, {1U, 1U, 1U, 15U, 21U, 21U, 0U, 0U, 0U, 0U}},
    {97U, 6U, {1U, 3U, 1U, 13U, 27U, 49U, 0U, 0U, 0U, 0U}},
    {103U, 6U, {1U, 1U, 1U, 15U, 7U, 5U, 0U, 0U, 0U, 0U}},
    {109U, 6U, {1U, 3U, 1U, 15U, 13U, 25U, 0U, 0U, 0U, 0U}},
    {115U, 6U, {1U, 1U, 5U, 5U, 19U, 61U, 0U, 0U, 0U, 0U}},
    {131U, 7U, {1U, 3U, 7U, 11U, 23U, 15U, 103U, 0U, 0U, 0U}},
    {137U, 7U, {1U, 3U, 7U, 13U, 13U, 15U, 69U, 0U, 0U, 0U}},
    {143U, 7U, {1U, 1U, 3U, 13U, 7U, 35U, 63U, 0U, 0U, 0U}},
    {145U, 7U, {1U, 3U, 5U, 9U, 1U, 25U, 53U, 0U, 0U, 0U}},
    {157U, 7U, {1U, 3U, 1U, 13U, 9U, 35U, 107U, 0U, 0U, 0U}},
    {167U, 7U, {1U, 3U, 1U, 5U, 27U, 61U, 31U, 0U, 0U, 0U}},
    {171U, 7U, {1U, 1U, 5U, 11U, 19U, 41U, 61U, 0U, 0U, 0U}},
    {185U, 7U, {1U, 3U, 5U, 3U, 3U, 13U, 69U, 0U, 0U, 0U}},
    {191U, 7U, {1U, 1U, 7U, 13U, 1U, 19U, 1U, 0U, 0U, 0U}},
    {193U, 7U, {1U, 3U, 7U, 5U, 13U, 19U, 59U, 0U, 0U, 0U}},
    {203U, 7U, {1U, 1U, 3U, 9U, 25U, 29U, 41U, 0U, 0U, 0U}},
    {211U, 7U, {1U, 3U, 5U, 13U, 23U, 1U, 55U, 0U, 0U, 0U}},
    {213U, 7U, {1U, 3U, 7U, 3U, 13U, 59U, 17U, 0U, 0U, 0U}},
    {229U, 7U, {1U, 3U, 1U, 3U, 5U, 53U, 69U, 0U, 0U, 0U}},
    {239U, 7U, {1U, 1U, 5U, 5U, 23U, 33U, 13U, 0U, 0U, 0U}},
    {241U, 7U, {1U, 1U, 7U, 7U, 1U, 61U, 123U, 0U, 0U, 0U}},
    {247U, 7U, {1U, 1U, 7U, 9U, 13U, 61U, 49U, 0U, 0U, 0U}},
    {253U, 7U, {1U, 3U, 3U, 5U, 3U, 55U, 33U, 0U, 0U, 0U}},
    {285U, 8U, {1U, 3U, 1U, 15U, 31U, 13U, 49U, 245U, 0U, 0U}},
    {299U, 8U, {1U, 3U, 5U, 15U, 31U, 59U, 63U, 97U, 0U, 0U}},
    {301U, 8U, {1U, 3U, 1U, 11U, 11U, 11U, 77U, 249U, 0U, 0U}},
    {333U, 8U, {1U, 3U, 1U, 11U, 27U, 43U, 71U, 9U, 0U, 0U}},
    {351U, 8U, {1U, 1U, 7U, 15U, 21U, 11U, 81U, 45U, 0U, 0U}},
    {355U, 8U, {1U, 3U, 7U, 3U, 25U, 31U, 65U, 79U, 0U, 0U}},
    {357U, 8U, {1U, 3U, 1U, 1U, 19U, 11U, 3U, 205U, 0U, 0U}},
    {361U, 8U, {1U, 1U, 5U, 9U, 19U, 21U, 29U, 157U, 0U, 0U}},
    {369U, 8U, {1U, 3U, 7U, 11U, 1U, 33U, 89U, 185U, 0U, 0U}},
    {391U, 8U, {1U, 3U, 3U, 3U, 15U, 9U, 79U, 71U, 0U, 0U}},
    {397U, 8U, {1U, 3U, 7U, 11U, 15U, 39U, 119U, 27U, 0U, 0U}},
    {425U, 8U, {1U, 1U, 3U, 1U, 11U, 31U, 97U, 225U, 0U, 0U}},
    {451U, 8U, {1U, 1U, 1U, 3U, 23U, 43U, 57U, 177U, 0U, 0U}},
    {463U, 8U, {1U, 3U, 7U, 7U, 17U, 17U, 37U, 71U, 0U, 0U}},
    {487U, 8U, {1U, 3U, 1U, 5U, 27U, 63U, 123U, 213U, 0U, 0U}},
    {501U, 8U, {1U, 1U, 3U, 5U, 11U, 43U, 53U, 133U, 0U, 0U}},
    {529U, 9U, {1U, 3U, 5U, 5U, 29U, 17U, 47U, 173U, 479U, 0U}},
    {539U, 9U, {1U, 3U, 3U, 11U, 3U, 1U, 109U, 9U, 69U, 0U}},
    {545U, 9U, {1U, 1U, 1U, 5U, 17U, 39U, 23U, 5U, 343U, 0U}},
    {557U, 9U, {1U, 3U, 1U, 5U, 25U, 15U, 31U, 103U, 499U, 0U}},
    {563U, 9U, {1U, 1U, 1U, 11U, 11U, 17U, 63U, 105U, 183U, 0U}},
    {601U, 9U, {1U, 1U, 5U, 11U, 9U, 29U, 97U, 231U, 363U, 0U}},
    {607U, 9U, {1U, 1U, 5U, 15U, 19U, 45U, 41U, 7U, 383U, 0U}},
    {617U, 9U, {1U, 3U, 7U, 7U, 31U, 19U, 83U, 137U, 221U, 0U}},
    {623U, 9U, {1U, 1U, 1U, 3U, 23U, 15U, 111U, 223U, 83U, 0U}},
    {631U, 9U, {1U, 1U, 5U, 13U, 31U, 15U, 55U, 25U, 161U, 0U}},
    {637U, 9U, {1U, 1U, 3U, 13U, 25U, 47U, 39U, 87U, 257U, 0U}},
    {647U, 9U, {1U, 1U, 1U, 11U, 21U, 53U, 125U, 249U, 293U, 0U}},
    {661U, 9U, {1U, 1U, 7U, 11U, 11U, 7U, 57U, 79U, 323U, 0U}},
    {675U, 9U, {1U, 1U, 5U, 5U, 17U, 13U, 81U, 3U, 131U, 0U}},
    {677U, 9U, {1U, 1U, 7U, 13U, 23U, 7U, 65U, 251U, 475U, 0U}},
    {687U, 9U, {1U, 3U, 5U, 1U, 9U, 43U, 3U, 149U, 11U, 0U}},
    {695U, 9U, {1U, 1U, 3U, 13U, 31U, 13U, 13U, 255U, 487U, 0U}},
    {701U, 9U, {1U, 3U, 3U, 1U, 5U, 63U, 89U, 91U, 127U, 0U}},
    {719U, 9U, {1U, 1U, 3U, 3U, 1U, 19U, 123U, 127U, 237U, 0U}},
    {721U, 9U, {1U, 1U, 5U, 7U, 23U, 31U, 37U, 243U, 289U, 0U}},
    {731U, 9U, {1U, 1U, 5U, 11U, 17U, 53U, 117U, 183U, 491U, 0U}},
    {757U, 9U, {1U, 1U, 1U, 5U, 1U, 13U, 13U, 209U, 345U, 0U}},
    {761U, 9U, {1U, 1U, 3U, 15U, 1U, 57U, 115U, 7U, 33U, 0U}},
    {787U, 9U, {1U, 3U, 1U, 11U, 7U, 43U, 81U, 207U, 175U, 0U}},
    {789U, 9U, {1U, 3U, 1U, 1U, 15U, 27U, 63U, 255U, 49U, 0U}},
    {799U, 9U, {1U, 3U, 5U, 3U, 27U, 61U, 105U, 171U, 305U, 0U}},
    {803U, 9U, {1U, 1U, 5U, 3U, 1U, 3U, 57U, 249U, 149U, 0U}},
    {817U, 9U, {1U, 1U, 3U, 5U, 5U, 57U, 15U, 13U, 159U, 0U}},
    {827U, 9U, {1U, 1U, 1U, 11U, 7U, 11U, 105U, 141U, 225U, 0U}},
    {847U, 9U, {1U, 3U, 3U, 5U, 27U, 59U, 121U, 101U, 271U, 0U}},
    {859U, 9U, {1U, 3U, 5U, 9U, 11U, 49U, 51U, 59U, 115U, 0U}},
    {865U, 9U, {1U, 1U, 7U, 1U, 23U, 45U, 125U, 71U, 419U, 0U}},
    {875U, 9U, {1U, 1U, 3U, 5U, 23U, 5U, 105U, 109U, 75U, 0U}},
    {877U, 9U, {1U, 1U, 7U, 15U, 7U, 11U, 67U, 121U, 453U, 0U}},
    {883U, 9U, {1U, 3U, 7U, 3U, 9U, 13U, 31U, 27U, 449U, 0U}},
    {895U, 9U, {1U, 3U, 1U, 15U, 19U, 39U, 39U, 89U, 15U, 0U}},
    {901U, 9U, {1U, 1U, 1U, 1U, 1U, 33U, 73U, 145U, 379U, 0U}},
    {911U, 9U, {1U, 3U, 1U, 15U, 15U, 43U, 29U, 13U, 483U, 0U}},
    {949U, 9U, {1U, 1U, 7U, 3U, 19U, 27U, 85U, 131U, 431U, 0U}},
    {953U, 9U, {1U, 3U, 3U, 3U, 5U, 35U, 23U, 195U, 349U, 0U}},
    {967U, 9U, {1U, 3U, 3U, 7U, 9U, 27U, 39U, 59U, 297U, 0U}},
    {971U, 9U, {1U, 1U, 3U, 9U, 11U, 17U, 13U, 241U, 157U, 0U}},
    {973U, 9U, {1U, 3U, 7U, 15U, 25U, 57U, 33U, 189U, 213U, 0U}},
    {981U, 9U, {1U, 1U, 7U, 1U, 9U, 55U, 73U, 83U, 217U, 0U}},
    {985U, 9U, {1U, 3U, 3U, 13U, 19U, 27U, 23U, 113U, 249U, 0U}},
    {995U, 9U, {1U, 3U, 5U, 3U, 23U, 43U, 3U, 253U, 479U, 0U}},
    {1001U, 9U, {1U, 1U, 5U, 5U, 11U, 5U, 45U, 117U, 217U, 0U}},
    {1019U, 9U, {1U, 3U, 3U, 7U, 29U, 37U, 33U, 123U, 147U, 0U}},
    {1033U, 10U, {1U, 3U, 1U, 15U, 5U, 5U, 37U, 227U, 223U, 459U}},
    {1051U, 10U, {1U, 1U, 7U, 5U, 5U, 39U, 63U, 255U, 135U, 487U}},
    {1063U, 10U, {1U, 3U, 1U, 7U, 9U, 7U, 87U, 249U, 217U, 599U}},
    {1069U, 10U, {1U, 1U, 3U, 13U, 9U, 47U, 7U, 225U, 363U, 247U}},
    {1125U, 10U, {1U, 3U, 7U, 13U, 19U, 13U, 9U, 67U, 9U, 737U}},
    {1135U, 10U, {1U, 3U, 5U, 5U, 19U, 59U, 7U, 41U, 319U, 677U}},
    {1153U, 10U, {1U, 1U, 5U, 3U, 31U, 63U, 15U, 43U, 207U, 789U}},
    {1163U, 10U, {1U, 1U, 7U, 9U, 13U, 39U, 3U, 47U, 497U, 169U}},
    {1221U, 10U, {1U, 3U, 1U, 7U, 21U, 17U, 97U, 19U, 415U, 905U}},
    {1239U, 10U, {1U, 3U, 7U, 1U, 3U, 31U, 71U, 111U, 165U, 127U}},
    {1255U, 10U, {1U, 1U, 5U, 11U, 1U, 61U, 83U, 119U, 203U, 847U}},
    {1267U, 10U, {1U, 3U, 3U, 13U, 9U, 61U, 19U, 97U, 47U, 35U}},
    {1279U, 10U, {1U, 1U, 7U, 7U, 15U, 29U, 63U, 95U, 417U, 469U}},
    {1293U, 10U, {1U, 3U, 1U, 9U, 25U, 9U, 71U, 57U, 213U, 385U}},
    {1305U, 10U, {1U, 3U, 5U, 13U, 31U, 47U, 101U, 57U, 39U, 341U}},
    {1315U, 10U, {1U, 1U, 3U, 3U, 31U, 57U, 125U, 173U, 365U, 551U}},
    {1329U, 10U, {1U, 3U, 7U, 1U, 13U, 57U, 67U, 157U, 451U, 707U}},
    {1341U, 10U, {1U, 1U, 1U, 7U, 21U, 13U, 105U, 89U, 429U, 965U}},
    {1347U, 10U, {1U, 1U, 5U, 9U, 17U, 51U, 45U, 119U, 157U, 141U}},
    {1367U, 10U, {1U, 3U, 7U, 7U, 13U, 45U, 91U, 9U, 129U, 741U}},
    {1387U, 10U, {1U, 3U, 7U, 1U, 23U, 57U, 67U, 141U, 151U, 571U}},
    {1413U, 10U, {1U, 1U, 3U, 11U, 17U, 47U, 93U, 107U, 375U, 157U}},
    {1423U, 10U, {1U, 3U, 3U, 5U, 11U, 21U, 43U, 51U, 169U, 915U}},
    {1431U, 10U, {1U, 1U, 5U, 3U, 15U, 55U, 101U, 67U, 455U, 625U}},
    {1441U, 10U, {1U, 3U, 5U, 9U, 1U, 23U, 29U, 47U, 345U, 595U}},
    {1479U, 10U, {1U, 3U, 7U, 7U, 5U, 49U, 29U, 155U, 323U, 589U}},
    {1509U, 10U, {1U, 3U, 3U, 7U, 5U, 41U, 127U, 61U, 261U, 717U}},
}};

inline constexpr double kInvSobolScale = 1.0 / static_cast<double>(1ULL << kSobolBits);
inline constexpr double kMinProb = 0.5 * kInvSobolScale;

[[nodiscard]] double betacf(double a, double b, double x) noexcept {
    constexpr int kMaxIter = 250;
    constexpr double kEps = 3e-15;
    constexpr double kFpMin = 1e-300;

    const double qab = a + b;
    const double qap = a + 1.0;
    const double qam = a - 1.0;

    double c = 1.0;
    double d = 1.0 - qab * x / qap;
    if (std::abs(d) < kFpMin) d = kFpMin;
    d = 1.0 / d;
    double h = d;

    for (int m = 1; m <= kMaxIter; ++m) {
        const double dm = static_cast<double>(m);
        const double m2 = 2.0 * dm;

        double aa = dm * (b - dm) * x / ((qam + m2) * (a + m2));
        d = 1.0 + aa * d;
        if (std::abs(d) < kFpMin) d = kFpMin;
        c = 1.0 + aa / c;
        if (std::abs(c) < kFpMin) c = kFpMin;
        d = 1.0 / d;
        h *= d * c;

        aa = -(a + dm) * (qab + dm) * x / ((a + m2) * (qap + m2));
        d = 1.0 + aa * d;
        if (std::abs(d) < kFpMin) d = kFpMin;
        c = 1.0 + aa / c;
        if (std::abs(c) < kFpMin) c = kFpMin;
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if (std::abs(del - 1.0) <= kEps) break;
    }
    return h;
}

[[nodiscard]] double reg_inc_beta(double a, double b, double x) noexcept {
    if (x <= 0.0) return 0.0;
    if (x >= 1.0) return 1.0;

    const double bt = std::exp(
        std::lgamma(a + b) - std::lgamma(a) - std::lgamma(b) +
        a * std::log(x) + b * std::log(1.0 - x)
    );
    if (x < (a + 1.0) / (a + b + 2.0)) {
        return bt * betacf(a, b, x) / a;
    }
    return 1.0 - bt * betacf(b, a, 1.0 - x) / b;
}

struct GammaPQ {
    double p{0.0};
    double q{1.0};
    double log_p{-std::numeric_limits<double>::infinity()};
};

[[nodiscard]] GammaPQ gamma_pq(double a, double x, double gln) noexcept {
    if (x <= 0.0) {
        return {0.0, 1.0, -std::numeric_limits<double>::infinity()};
    }
    constexpr int kMaxIter = 400;
    constexpr double kEps = 3e-15;
    constexpr double kFpMin = 1e-300;

    if (x < a + 1.0) {
        double ap = a;
        double sum = 1.0 / a;
        double del = sum;
        for (int n = 1; n <= kMaxIter; ++n) {
            ap += 1.0;
            del *= x / ap;
            sum += del;
            if (std::abs(del) <= std::abs(sum) * kEps) break;
        }
        const double log_p = std::log(sum) - x + a * std::log(x) - gln;
        const double p = (log_p > -745.0) ? std::min(1.0, std::exp(log_p)) : 0.0;
        return {p, std::max(0.0, 1.0 - p), log_p};
    }

    double b = x + 1.0 - a;
    double c = 1.0 / kFpMin;
    double d = 1.0 / b;
    double h = d;
    for (int i = 1; i <= kMaxIter; ++i) {
        const double di = static_cast<double>(i);
        const double an = -di * (di - a);
        b += 2.0;
        d = an * d + b;
        if (std::abs(d) < kFpMin) d = kFpMin;
        c = b + an / c;
        if (std::abs(c) < kFpMin) c = kFpMin;
        d = 1.0 / d;
        const double del = d * c;
        h *= del;
        if (std::abs(del - 1.0) <= kEps) break;
    }
    const double log_pref = -x + a * std::log(x) - gln;
    const double q = (log_pref > -745.0) ? std::min(1.0, std::exp(log_pref) * h) : 0.0;
    const double p = std::max(0.0, 1.0 - q);
    const double log_p = (p > 0.0) ? std::log(p) : -std::numeric_limits<double>::infinity();
    return {p, q, log_p};
}

}  // namespace

double norm_inv_cdf(double p) noexcept {
    if (p <= 0.0) return -std::numeric_limits<double>::infinity();
    if (p >= 1.0) return std::numeric_limits<double>::infinity();
    if (p == 0.5) return 0.0;
    if (p > 0.5) return -norm_inv_cdf(1.0 - p);

    static constexpr double a[6] = {
        -3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
        1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00
    };
    static constexpr double b[5] = {
        -5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
        6.680131188771972e+01, -1.328068155288572e+01
    };
    static constexpr double c[6] = {
        -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
        -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00
    };
    static constexpr double d[4] = {
        7.784695709041462e-03, 3.224671290700398e-01,
        2.445134137142996e+00, 3.754408661907416e+00
    };

    constexpr double kPLow = 0.02425;

    double x = 0.0;
    if (p < kPLow) {
        const double q = std::sqrt(-2.0 * std::log(p));
        x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) /
            ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1.0);
    } else {
        const double q = p - 0.5;
        const double r = q * q;
        x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q /
            (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1.0);
    }

    // One Halley step on lower/central tail (p <= 0.5 -> erfc(+|x|/sqrt2), full precision).
    const double pdf = norm_pdf(x);
    if (pdf > 1e-300) {
        const double e = norm_cdf(x) - p;
        const double u = e / pdf;
        x -= u / (1.0 + 0.5 * x * u);
    }
    return x;
}

double student_t_cdf(double x, double df) noexcept {
    if (df <= 0.0) return std::numeric_limits<double>::quiet_NaN();
    if (x == 0.0) return 0.5;
    const double z = df / (df + x * x);
    const double half_ib = 0.5 * reg_inc_beta(0.5 * df, 0.5, z);
    return (x > 0.0) ? (1.0 - half_ib) : half_ib;
}

double chi2_inv_cdf(double p, double df) noexcept {
    if (df <= 0.0) return std::numeric_limits<double>::quiet_NaN();
    if (p <= 0.0) return 0.0;
    if (p >= 1.0) return std::numeric_limits<double>::infinity();

    const double a = 0.5 * df;
    const double gln = std::lgamma(a);
    const bool upper_tail = (p > 0.5);
    const double target = upper_tail ? (1.0 - p) : p;
    if (target <= 0.0) return upper_tail ? std::numeric_limits<double>::infinity() : 0.0;

    double x = 0.0;
    if (!upper_tail && (a < 1.0 || p < 1e-3)) {
        const double log_x_asym = (std::log(p) + gln + std::log(a)) / a;
        x = (log_x_asym > -700.0) ? std::exp(log_x_asym) : 1e-300;
    } else {
        const double z = norm_inv_cdf(p);
        const double t_wh = 1.0 - 1.0 / (9.0 * a) + z * std::sqrt(1.0 / (9.0 * a));
        x = (t_wh > 0.0) ? (a * t_wh * t_wh * t_wh) : std::max(1e-12, 0.5 * a);
    }
    x = std::max(x, 1e-305);

    auto residual = [&](double xv) noexcept -> double {
        const GammaPQ pq = gamma_pq(a, xv, gln);
        return upper_tail ? (target - pq.q) : (pq.p - target);
    };

    double lo = 0.0;
    double hi = std::max(x * 2.0, 1e-300);
    if (residual(x) <= 0.0) {
        lo = x;
        for (int s = 0; s < 100 && residual(hi) < 0.0 && hi < 1e300; ++s) {
            lo = hi;
            hi *= 2.0;
        }
    } else {
        hi = x;
        double probe = 0.25 * x;
        for (int s = 0; s < 100 && probe > 0.0; ++s) {
            if (residual(probe) <= 0.0) {
                lo = probe;
                break;
            }
            hi = probe;
            probe *= 0.25;
        }
    }

    const bool use_log_newton = (!upper_tail && p < 1e-3);
    const double log_p_target = use_log_newton ? std::log(p) : 0.0;

    for (int iter = 0; iter < 64; ++iter) {
        const GammaPQ pq = gamma_pq(a, x, gln);
        const double err = upper_tail ? (target - pq.q) : (pq.p - target);
        if (std::abs(err) <= 1e-14 * target || (hi - lo) <= 1e-13 * x) break;

        if (err < 0.0) {
            lo = std::max(lo, x);
        } else {
            hi = std::min(hi, x);
        }

        double next = 0.0;
        if (use_log_newton && std::isfinite(pq.log_p)) {
            const double log_err = pq.log_p - log_p_target;
            const double log_deriv = a * std::log(x) - x - gln - pq.log_p;
            const double deriv = (log_deriv > -700.0) ? std::exp(log_deriv) : 0.0;
            const double step_u = (deriv > 1e-300) ? (-log_err / deriv) : 0.0;
            if (std::abs(step_u) < 50.0) {
                next = x * std::exp(step_u);
            }
        } else {
            const double log_pdf = (a - 1.0) * std::log(x) - x - gln;
            const double pdf = (log_pdf > -700.0) ? std::exp(log_pdf) : 0.0;
            if (pdf > 1e-300) {
                next = x - err / pdf;
            }
        }

        if (next > lo && next < hi) {
            x = next;
        } else {
            x = (use_log_newton && lo > 0.0) ? std::sqrt(lo * hi) : (0.5 * (lo + hi));
        }
    }
    return 2.0 * x;
}

SobolSequence::SobolSequence(std::size_t dim) : dim_(dim) {
    if (dim_ == 0 || dim_ > kMaxSobolDims) {
        throw std::invalid_argument("SobolSequence dimension must be in [1, 128]");
    }
    dir_v_.assign(dim_ * kSobolBits, 0U);
    state_.assign(dim_, 0U);

    // Dimension 0: standard Van der Corput base-2
    for (unsigned i = 0; i < kSobolBits; ++i) {
        dir_v_[i] = 1U << (kSobolBits - 1U - i);
    }

    for (std::size_t j = 1; j < dim_; ++j) {
        const JoeKuoSpec& spec = kJoeKuoTable[j];
        const unsigned deg = spec.deg;
        std::uint32_t* row = &dir_v_[j * kSobolBits];
        for (unsigned i = 0; i < deg; ++i) {
            row[i] = static_cast<std::uint32_t>(spec.m_init[i]) << (kSobolBits - 1U - i);
        }
        for (unsigned i = deg; i < kSobolBits; ++i) {
            std::uint32_t val = row[i - deg] ^ (row[i - deg] >> deg);
            for (unsigned k = 1; k < deg; ++k) {
                if ((spec.poly >> (deg - k)) & 1U) {
                    val ^= row[i - k];
                }
            }
            row[i] = val;
        }
    }
}

void SobolSequence::seek(std::uint64_t index) noexcept {
    index_ = index;
    const std::uint64_t gray = index ^ (index >> 1ULL);
    std::fill(state_.begin(), state_.end(), 0U);
    for (unsigned bit = 0; bit < kSobolBits; ++bit) {
        if ((gray >> bit) & 1ULL) {
            for (std::size_t j = 0; j < dim_; ++j) {
                state_[j] ^= dir_v_[j * kSobolBits + bit];
            }
        }
    }
}

void SobolSequence::next_uniforms(std::span<double> out) noexcept {
    const std::size_t n = std::min(dim_, out.size());
    for (std::size_t j = 0; j < n; ++j) {
        out[j] = static_cast<double>(state_[j]) * kInvSobolScale;
    }
    const unsigned c = static_cast<unsigned>(std::countr_zero(index_ + 1ULL));
    if (c < kSobolBits) {
        for (std::size_t j = 0; j < dim_; ++j) {
            state_[j] ^= dir_v_[j * kSobolBits + c];
        }
    }
    ++index_;
}

void SobolSequence::next_normals(std::span<double> out) noexcept {
    const std::size_t n = std::min(dim_, out.size());
    for (std::size_t j = 0; j < n; ++j) {
        const double u = std::clamp(
            static_cast<double>(state_[j]) * kInvSobolScale, kMinProb, 1.0 - kMinProb
        );
        out[j] = norm_inv_cdf(u);
    }
    const unsigned c = static_cast<unsigned>(std::countr_zero(index_ + 1ULL));
    if (c < kSobolBits) {
        for (std::size_t j = 0; j < dim_; ++j) {
            state_[j] ^= dir_v_[j * kSobolBits + c];
        }
    }
    ++index_;
}

BrownianBridge::BrownianBridge(std::size_t n_steps, double total_time) : n_steps_(n_steps) {
    if (n_steps_ == 0 || total_time <= 0.0) {
        throw std::invalid_argument("BrownianBridge requires n_steps > 0 and total_time > 0");
    }

    const double dt = total_time / static_cast<double>(n_steps_);
    sqrt_dt_.assign(n_steps_, std::sqrt(dt));
    steps_.reserve(n_steps_);

    // Step 0 anchors terminal Brownian position W(T) on Sobol coordinate 0
    steps_.push_back(BridgeStep{
        .left = 0U,
        .bridge = static_cast<std::uint32_t>(n_steps_),
        .right = 0U,
        .w_left = 0.0,
        .w_right = 0.0,
        .stddev = std::sqrt(total_time),
    });

    if (n_steps_ == 1) return;

    struct Interval {
        std::uint32_t len;
        std::uint32_t lo;
        std::uint32_t hi;
        bool operator<(const Interval& o) const noexcept {
            if (len != o.len) return len < o.len;
            return lo > o.lo;
        }
    };

    std::priority_queue<Interval> pq;
    pq.push(Interval{static_cast<std::uint32_t>(n_steps_), 0U, static_cast<std::uint32_t>(n_steps_)});

    while (!pq.empty()) {
        const Interval cur = pq.top();
        pq.pop();
        if (cur.hi - cur.lo <= 1U) continue;

        const std::uint32_t mid = cur.lo + (cur.hi - cur.lo) / 2U;
        const double t_lo = static_cast<double>(cur.lo) * dt;
        const double t_mid = static_cast<double>(mid) * dt;
        const double t_hi = static_cast<double>(cur.hi) * dt;
        const double dt_lr = t_hi - t_lo;
        const double dt_l = t_mid - t_lo;
        const double dt_r = t_hi - t_mid;

        steps_.push_back(BridgeStep{
            .left = cur.lo,
            .bridge = mid,
            .right = cur.hi,
            .w_left = dt_r / dt_lr,
            .w_right = dt_l / dt_lr,
            .stddev = std::sqrt((dt_l * dt_r) / dt_lr),
        });

        if (mid - cur.lo > 1U) pq.push(Interval{mid - cur.lo, cur.lo, mid});
        if (cur.hi - mid > 1U) pq.push(Interval{cur.hi - mid, mid, cur.hi});
    }
}

void BrownianBridge::transform_unit_normals(
    std::span<const double> std_normals_in,
    std::span<double> unit_step_normals_out,
    std::span<double> bridge_path_scratch
) const noexcept {
    bridge_path_scratch[0] = 0.0;
    const BridgeStep& terminal = steps_[0];
    bridge_path_scratch[terminal.bridge] = terminal.stddev * std_normals_in[0];

    for (std::size_t k = 1; k < n_steps_; ++k) {
        const BridgeStep& s = steps_[k];
        bridge_path_scratch[s.bridge] =
            s.w_left * bridge_path_scratch[s.left] +
            s.w_right * bridge_path_scratch[s.right] +
            s.stddev * std_normals_in[k];
    }

    for (std::size_t t = 0; t < n_steps_; ++t) {
        unit_step_normals_out[t] = (bridge_path_scratch[t + 1] - bridge_path_scratch[t]) / sqrt_dt_[t];
    }
}

}  // namespace quant_cpp::mc
