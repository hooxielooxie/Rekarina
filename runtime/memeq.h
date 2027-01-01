// rk_neq(a, b, n): nonzero when the n bytes at a and b differ. For equality tests on the replay's hot paths: the draws'
// state and cache keys, the descriptor and dynamic-state checks, the texture keys. The C library's memcmp orders the
// bytes, is not expanded inline for keys over 64 bytes, and was the replay thread's busiest library call (about 3 %
// of its running time in a profiled tour, 2026-12-09). An equality test needs only the OR of the XORs, 32 bytes at a
// time; for a constant n the compiler unrolls it. Not for sorting: it says nothing of which side is greater.
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef uint64_t rk_v4u64 __attribute__((vector_size(32)));

static inline __attribute__((always_inline)) int rk_neq(const void *a, const void *b, size_t n) {
    const unsigned char *p = (const unsigned char *)a, *q = (const unsigned char *)b;
    while (n >= 32) {
        rk_v4u64 x, y;
        memcpy(&x, p, 32);
        memcpy(&y, q, 32);
        x ^= y;
        if (x[0] | x[1] | x[2] | x[3]) return 1;
        p += 32, q += 32, n -= 32;
    }
    uint64_t acc = 0;
    while (n >= 8) {
        uint64_t x, y;
        memcpy(&x, p, 8);
        memcpy(&y, q, 8);
        acc |= x ^ y;
        p += 8, q += 8, n -= 8;
    }
    while (n) acc |= (uint64_t)(*p++ ^ *q++), n--;
    return acc != 0;
}
