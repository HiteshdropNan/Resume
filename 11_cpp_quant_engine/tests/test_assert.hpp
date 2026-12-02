#pragma once

#include <cstdlib>
#include <iostream>

#define QUANT_TEST_CHECK(expr)                                                 \
    do {                                                                       \
        if (!(expr)) {                                                         \
            std::cerr << "CHECK FAILED: " << #expr << " at " << __FILE__ << ":" \
                      << __LINE__ << "\n";                                     \
            std::abort();                                                      \
        }                                                                      \
    } while (false)
