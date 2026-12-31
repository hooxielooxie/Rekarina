// The short way through system functions that the game calls thousands of times in every frame, by hand (recomp/native.txt
// names them, recomp/gen.py checks that their code is the one these lines stand for). The generated function runs the
// macro first; what it does not settle goes on in the lifted code, unchanged.
#pragma once
#include "cpu.h"

// The system's mutex: +8 how many times its owner holds it, +0x18 the lock's word: the owner's thread handle, 0 when nobody
// has it, bit 30 set while others wait. A thread's own handle is at +0x110 of the block TPIDRRO points to. Taking a free
// one and giving back one that nobody waits for are a compare-and-swap each; the lifted way there was some 150 instructions a
// pair, in seven functions. In a town the game does 17,500 pairs a frame.
#define RT_OS_LOCK_MUTEX(c, lifted, helper) do {                                                                    \
        const uint64_t m_ = (c)->x[0];                                                                             \
        uint32_t free_ = 0;                                                                                        \
        if (__builtin_expect(__atomic_compare_exchange_n((uint32_t *)(uintptr_t)(m_ + 0x18), &free_,               \
                LD32((c)->tpidrro + 0x110), 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST), 1)) {                          \
            STS32(m_ + 8, LD32(m_ + 8) + 1);                                                                       \
            RK_MARK(m_ + 8, 0x14);                                                                                 \
            return;                                                                                                \
        }                                                                                                          \
        __attribute__((musttail)) return lifted(c);   /* somebody's, perhaps this thread's own */                  \
    } while (0)

// leave: the lock's own release, which wakes who waits (its compare-and-swap fails on bit 30, as this one did).
#define RT_OS_UNLOCK_MUTEX(c, lifted, leave) do {                                                                   \
        const uint64_t m_ = (c)->x[0];                                                                             \
        const uint32_t held_ = LD32(m_ + 8) - 1;                                                                   \
        uint32_t me_ = LD32((c)->tpidrro + 0x110);                                                                 \
        STS32(m_ + 8, held_);                                                                                      \
        RK_MARK(m_ + 8, 0x14);                                                                                     \
        if (held_ || __builtin_expect(__atomic_compare_exchange_n((uint32_t *)(uintptr_t)(m_ + 0x18), &me_, 0u, 0, \
                __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST), 1)) return;                                                    \
        (c)->x[0] = m_ + 0x18;                                                                                     \
        __attribute__((musttail)) return leave(c);                                                                 \
    } while (0)
