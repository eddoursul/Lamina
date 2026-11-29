// tests/server/check.hpp - the server's C++ tests' check: a condition that fails is printed with its file and line and
// counted in `fails` (a test's main returns non-zero when any failed).
#pragma once

#include <cstdio>

static int fails = 0;
#define CHECK(c)                                                                                                       \
    do {                                                                                                               \
        if (!(c)) {                                                                                                    \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c);                                          \
            ++fails;                                                                                                   \
        }                                                                                                              \
    } while (0)
