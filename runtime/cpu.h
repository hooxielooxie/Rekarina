// Adapted from LAS Recomp runtime/cpu.h @ da35b83 (MIT, Copyright (c) 2026 Peiikai).
// Guest CPU state and helpers used by recompiled code.
#pragma once
#include <stddef.h>
#include <stdint.h>
#include <string.h>

typedef struct __attribute__((aligned(16))) Cpu {
    uint64_t x[32];          // x0-x30 (x[31] unused; sp is separate)
    uint64_t sp;             // 256
    uint64_t pc;             // 264: target for indirect dispatch
    uint64_t nzcv;           // 272: flags in bits 31..28
    uint64_t tpidr;          // 280
    uint64_t tpidrro;        // 288
    uint64_t excl_addr;      // 296
    uint64_t excl_val;       // 304
    void *thread;            // 312: runtime thread object
    uint64_t fpcr;           // 320: guest FPCR/FPSR (portable FP/SIMD lowering only; the asm path uses the host's)
    uint64_t fpsr;           // 328
    uint64_t excl_val_hi;    // 336: upper half of a 128-bit exclusive pair (LDXP/LDAXP of two X registers)
    uint8_t _pad[512 - 344];
    __uint128_t v[32];       // 512
} Cpu;

_Static_assert(offsetof(Cpu, sp) == 256, "sp");
_Static_assert(offsetof(Cpu, pc) == 264, "pc");
_Static_assert(offsetof(Cpu, nzcv) == 272, "nzcv");
_Static_assert(offsetof(Cpu, fpcr) == 320, "fpcr");
_Static_assert(offsetof(Cpu, fpsr) == 328, "fpsr");
_Static_assert(offsetof(Cpu, v) == 512, "v");

// RT_CPU: the Cpu parameter of the lifted functions and of the helpers they call. No guest load or store reaches the
// Cpu (guest addresses are the game's memory; the Cpu is the host's), and no callee keeps the pointer, so the lifted
// code says both to clang: restrict (LLVM's noalias) and noescape. Clang then keeps c->x[n], c->v[n] and the flags in
// host registers across the guest's stores and writes them back only before a call that takes c, much as the Longshot
// project's lifter keeps every guest register in a slot synced only at calls (builder/crates/llvm sync.rs; GPL-3.0,
// read for behaviour). Before, every guest store made clang load the registers it had not kept in locals again. What
// this needs to hold: while a lifted function runs, only a call that takes c reads or writes its Cpu. The one call of
// the lifted code without it that can is the host's setjmp (plat_jmp_save: a guest longjmp returns there with registers
// written through c), so recomp/gen.py puts RT_CPU_FENCE after it. RT_NOALIAS=0 compiles the same lift as before
// (REKARINA_GEN_EXTRA=-DRT_NOALIAS=0).
#ifndef RT_NOALIAS
#define RT_NOALIAS 1
#endif
#if RT_NOALIAS
#define RT_CPU __attribute__((noescape)) Cpu *__restrict
#define RT_CPU_FENCE(c) __asm__ volatile("" : : "r"(c) : "memory")
#else
#define RT_CPU Cpu *
#define RT_CPU_FENCE(c) ((void)0)
#endif

typedef void (*GuestFn)(Cpu *);
// The lifted code's own indirect calls (rt_dispatch_call, RT_DISPATCH_JUMP) go through this one, which carries RT_CPU,
// so that they do not count as the Cpu escaping; the table also holds host functions, which keep GuestFn.
typedef void (*GuestFnNA)(RT_CPU);

// The slim lift (recomp-rs/src/slim.rs): a function with V registers keeps them in a Cpu of its own, c, and copies one
// from or to the thread's Cpu, g, only where another function reads it. RT_POISON (gen.py --slim 2) writes a mark into
// the copies nobody may read: a read of one shows as 0xdead...<register>.
#define VCOPY(d, s, n) ((d)->v[n] = (s)->v[n])
#define RT_POISON(c, m) do {                                                                       \
        for (uint64_t m_ = (m); m_; m_ &= m_ - 1) {                                                \
            int r_ = __builtin_ctzll(m_);                                                          \
            uint64_t p_ = 0xdead000000000000ull | (unsigned)r_;                                    \
            if (r_ < 31) (c)->x[r_] = p_;                                                          \
            else if (r_ >= 32) (c)->v[r_ - 32] = (__uint128_t)p_ << 64 | p_;                       \
        }                                                                                          \
    } while (0)

// ---- runtime services (runtime/*.c)
void rt_dispatch(RT_CPU c);                 // call function at c->pc

// The dispatch table of runtime/dispatch.c (one cache line), read by rt_dispatch_call below.
typedef struct __attribute__((aligned(64))) {
    const uint32_t *slot;   // per 4 guest bytes from lo: the function's offset from anchor, 0 none
    uintptr_t anchor;
    uint64_t lo;
    uint64_t slots;
} RtDispatchTable;
// RT_LOCAL: data of this executable. Without it a MinGW build reads an extern variable through a pointer of its own
// (.refptr, for data a DLL might export), one more load before each use in every lifted function.
#define RT_LOCAL __attribute__((visibility("hidden")))
extern RT_LOCAL RtDispatchTable rt_dispatch_table;
extern RT_LOCAL int rt_dispatch_inline_on;   // 0: every call site goes through rt_dispatch (REKARINA_DISPATCH_INLINE=0)

// The imports whose function the runtime takes over by name: what the loader found for each (loader.c), in the order of recomp/gen.py's
// imports.h. The lifted code calls them from here, without the stub's slot and the table's lookup; pc is for the host
// functions that find out by it who they are (hostfn.c hostfn_entry).
typedef struct { uint64_t pc; GuestFnNA fn; } RtImport;
extern RT_LOCAL RtImport rt_imports[];

// An indirect CALL of the lifted code (BLR; recomp/gen.py emits it, tail jumps keep rt_dispatch): rt_dispatch's lookup
// done at the call site, so that each site's indirect call has its own entry in the host's branch predictor instead
// of every virtual call of the game sharing rt_dispatch's one jump. A pending preempt request, a host function or a pc
// outside the table goes to rt_dispatch as before.
static inline __attribute__((always_inline)) void rt_dispatch_call(RT_CPU c) {
    const RtDispatchTable *d = &rt_dispatch_table;
    uint64_t i = __builtin_rotateright64(c->pc - d->lo, 2);
    uint32_t off = i < d->slots ? d->slot[i] : 0;
    if (__builtin_expect(!off || !rt_dispatch_inline_on || (c->thread && __atomic_load_n((const int *)c->thread, __ATOMIC_RELAXED)), 0)) {
        rt_dispatch(c);
        return;
    }
    ((GuestFnNA)(d->anchor + off))(c);
}

// An indirect JUMP of the lifted code that leaves the function (a BR that is no jump table: the import stubs' `br x17`,
// virtual tail calls): rt_dispatch_call's lookup as a tail jump at the site, so that each stub and tail call has its
// own predictor entry too. A macro, because the tail calls must be the lifted function's own `return`.
#define RT_DISPATCH_JUMP(c) do {                                                                                             const RtDispatchTable *d_ = &rt_dispatch_table;                                                                      uint64_t i_ = __builtin_rotateright64((c)->pc - d_->lo, 2);                                                          uint32_t o_ = i_ < d_->slots ? d_->slot[i_] : 0;                                                                     if (__builtin_expect(!o_ || !rt_dispatch_inline_on ||                                                                                     ((c)->thread && __atomic_load_n((const int *)(c)->thread, __ATOMIC_RELAXED)), 0))                  __attribute__((musttail)) return rt_dispatch(c);                                                                 __attribute__((musttail)) return ((GuestFnNA)(d_->anchor + o_))(c);                                                } while (0)
void rt_spin_gate(RT_CPU c, uint64_t head);  // a pass of a spin wait loop (kernel.c, recomp/patches.py `spin`)
void rt_svc(RT_CPU c, uint32_t imm, uint64_t pc);
void rt_brk(RT_CPU c, uint32_t imm, uint64_t pc) __attribute__((noreturn));
void rt_udf(RT_CPU c, uint64_t pc) __attribute__((noreturn));
uint64_t rt_ticks(void);

#if defined(__aarch64__)
static inline uint64_t rt_get_fpcr(void) { uint64_t v; __asm__ volatile("mrs %0, fpcr" : "=r"(v)); return v; }
static inline uint64_t rt_get_fpsr(void) { uint64_t v; __asm__ volatile("mrs %0, fpsr" : "=r"(v)); return v; }
static inline void rt_set_fpcr(uint64_t v) { __asm__ volatile("msr fpcr, %0" :: "r"(v)); }
static inline void rt_set_fpsr(uint64_t v) { __asm__ volatile("msr fpsr, %0" :: "r"(v)); }
static inline void rt_fpcr_sync(const Cpu *c) { (void)c; }
#else
// Host FP state is not the guest's here: code lifted with --simd=c keeps FPCR/FPSR in Cpu (c->fpcr, zeroed
// with the Cpu), so the host-side reset in thread start-up has nothing to do.
static inline uint64_t rt_get_fpcr(void) { return 0; }
static inline uint64_t rt_get_fpsr(void) { return 0; }
static inline void rt_set_fpcr(uint64_t v) { (void)v; }
static inline void rt_set_fpsr(uint64_t v) { (void)v; }
// The MXCSR of a host thread running guest code mirrors c->fpcr: FTZ|DAZ = FPCR.FZ, RC = nearest (FPCR.RMode takes
// the slow paths of runtime/simd.h, which switch RC around one operation). The FP helpers rely on it without checking,
// so it is set wherever FPCR or the host FP context changes: MSR FPCR (recomp/lifter.py), rt_call (thread and fiber
// entry, host code calling guest code), fiber resume (runtime/kernel.c fiber_resumed; fibers keep their own MXCSR).
static inline void rt_fpcr_sync(const Cpu *c) {
    unsigned cur = __builtin_ia32_stmxcsr();
    unsigned want = (cur & ~0xE040u) | (c->fpcr & (1u << 24) ? 0x8040u : 0);   // FTZ 0x8000, DAZ 0x40, RC 0x6000
    if (cur != want) __builtin_ia32_ldmxcsr(want);
}
#endif

// ---- memory: guest addresses are host addresses
typedef uint16_t __attribute__((aligned(1), may_alias)) u16u;
typedef uint32_t __attribute__((aligned(1), may_alias)) u32u;
typedef uint64_t __attribute__((aligned(1), may_alias)) u64u;
typedef uint8_t __attribute__((may_alias)) u8a;

// Function-entry profiler (runtime/fnprof.c, LARECOMP_FNPROF): one predictable branch per call when off.
extern RT_LOCAL volatile int g_fnprof;
void fnprof_hit(uint64_t addr, uint64_t lr, uint64_t x0);
#define FN_ENTER(a) do { if (__builtin_expect(g_fnprof, 0)) fnprof_hit(a, c->x[30], c->x[0]); } while (0)

#define LD8(a)  (*(const u8a *)(uintptr_t)(a))
#define LD16(a) (*(const u16u *)(uintptr_t)(a))
#define LD32(a) (*(const u32u *)(uintptr_t)(a))
#define LD64(a) (*(const u64u *)(uintptr_t)(a))

// ---- the soft write watch (runtime/memory.c, "soft write watch"). A store to guest memory marks the 4 KiB page of
// its first byte in a byte table at a fixed host address, one byte per guest page (RT_ADDRESS_LIMIT >> 12 =
// 128 MiB of address space, committed over guest memory only), so the index is the address shifted and the mark two
// instructions with no register of its own. The mark follows the data: the compiler keeps a char store after a
// may_alias store it cannot tell apart, and x86 keeps stores in order, so whoever takes a mark and then reads the page
// reads the data it marks, and a mark set after the take stays for the next one. Asking the OS instead (GetWriteWatch,
// Linux's write protection) cost ~13-30 us a query in the TLB flushes of its reset, ~0.8 ms of the replay thread's
// frame in the Market (2026-12-15); reading the marks costs microseconds. Stores relative to the stack pointer do not
// mark (STS*, recomp/lifter.py): the GPU reads nothing on a guest stack. The lifter's atomics mark with RK_MARK.
#define RK_WMARK_BASE 0x40000000ull
// The page number masked to the table's 2^27 pages (the 39-bit guest space, host.h RT_ADDRESS_LIMIT): a store the game
// makes to host memory above it marks some guest page too many, never a byte outside the table (an and of an imm32).
#define RK_WMARK(a) (((uint8_t *)(uintptr_t)RK_WMARK_BASE)[((uint64_t)(a) >> 12) & 0x7ffffffull])
#ifdef RK_NO_WMARK   // a test that runs these helpers on host memory, which no table covers (tests/excl_mt.py)
#define RK_MARK(a, n) ((void)(a), (void)(n))
#else
// The page of the first byte alone (the store's size is a constant: the second mark folds away up to a page). A store
// that crosses into the next page writes there unmarked; the reader takes a marked page as marking the next one too
// (memory.c sww_collect), at the cost of a page read again after a dirty one. The second mark of every store had been
// four instructions of ~1.4 million store sites, about 7 % of the lifted code.
#define RK_MARK(a, n) ((void)(RK_WMARK(a) = 1), (n) > 4096 ? (void)(RK_WMARK((uint64_t)(a) + (n) - 1) = 1) : (void)0)
#endif
#define RK_STM_(T, a, v, n) ({ uint64_t rk_wa_ = (uint64_t)(a); *(T *)(uintptr_t)rk_wa_ = (v); RK_MARK(rk_wa_, n); })
#define ST8(a, v)  ({ uint64_t rk_wa_ = (uint64_t)(a); *(u8a *)(uintptr_t)rk_wa_ = (uint8_t)(v); (void)(RK_WMARK(rk_wa_) = 1); })
#define ST16(a, v) RK_STM_(u16u, a, (uint16_t)(v), 2)
#define ST32(a, v) RK_STM_(u32u, a, (uint32_t)(v), 4)
#define ST64(a, v) RK_STM_(u64u, a, (uint64_t)(v), 8)
#define STS8(a, v)  (*(u8a *)(uintptr_t)(a) = (uint8_t)(v))
#define STS16(a, v) (*(u16u *)(uintptr_t)(a) = (uint16_t)(v))
#define STS32(a, v) (*(u32u *)(uintptr_t)(a) = (uint32_t)(v))
#define STS64(a, v) (*(u64u *)(uintptr_t)(a) = (uint64_t)(v))
// A pair store (STP) or a store of several whole registers (ST1): every part stored, then one mark over all of its
// bytes. The span is at most 64 bytes, so its first and last byte's pages hold every byte between: the parts' own
// marks of their inner bytes marked nothing more (an STP had four marks, two of them always on those two pages).
#define RK_STP_(T, a, v1, v2, n) ({ uint64_t rk_wa_ = (uint64_t)(a); *(T *)(uintptr_t)rk_wa_ = (v1); \
                                    *(T *)(uintptr_t)(rk_wa_ + (n)) = (v2); RK_MARK(rk_wa_, 2 * (n)); })
#define STP32(a, v1, v2) RK_STP_(u32u, a, (uint32_t)(v1), (uint32_t)(v2), 4)
#define STP64(a, v1, v2) RK_STP_(u64u, a, (uint64_t)(v1), (uint64_t)(v2), 8)

// ---- exclusive monitor (emulated with compare-and-swap)
#define EXCL(N, T)                                                                         \
    static inline uint64_t ldx##N(RT_CPU c, uint64_t a) {                                    \
        T v = __atomic_load_n((T *)(uintptr_t)a, __ATOMIC_ACQUIRE);                        \
        c->excl_addr = a;                                                                  \
        c->excl_val = v;                                                                   \
        return v;                                                                          \
    }                                                                                      \
    static inline uint32_t stx##N(RT_CPU c, uint64_t a, uint64_t v) {                        \
        if (c->excl_addr != a) return 1;                                                   \
        c->excl_addr = ~0ull;                                                              \
        T expected = (T)c->excl_val;                                                       \
        int ok = __atomic_compare_exchange_n((T *)(uintptr_t)a, &expected, (T)v, 0,        \
                                             __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);          \
        if (ok) RK_MARK(a, sizeof(T));                                                     \
        return !ok;                                                                        \
    }                                                                                      \
    static inline uint64_t lda##N(uint64_t a) {                                            \
        return __atomic_load_n((T *)(uintptr_t)a, __ATOMIC_ACQUIRE);                       \
    }                                                                                      \
    static inline void stl##N(uint64_t a, uint64_t v) {                                    \
        __atomic_store_n((T *)(uintptr_t)a, (T)v, __ATOMIC_RELEASE);                       \
        RK_MARK(a, sizeof(T));                                                             \
    }
EXCL(8, uint8_t)
EXCL(16, uint16_t)
EXCL(32, uint32_t)
EXCL(64, uint64_t)

// Exclusive pair of two X registers: one 16-byte-aligned 128-bit access (cmpxchg16b; x86-64-v2 has CX16).
// A pair of two W registers is a 64-bit exclusive and uses ldx64/stx64.
static inline __uint128_t ldxp128(RT_CPU c, uint64_t a) {
    __uint128_t v = __atomic_load_n((__uint128_t *)(uintptr_t)a, __ATOMIC_ACQUIRE);
    c->excl_addr = a;
    c->excl_val = (uint64_t)v;
    c->excl_val_hi = (uint64_t)(v >> 64);
    return v;
}
static inline uint32_t stxp128(RT_CPU c, uint64_t a, uint64_t lo, uint64_t hi) {
    if (c->excl_addr != a) return 1;
    c->excl_addr = ~0ull;
    __uint128_t expected = ((__uint128_t)c->excl_val_hi << 64) | c->excl_val;
    __uint128_t v = ((__uint128_t)hi << 64) | lo;
    int ok = __atomic_compare_exchange_n((__uint128_t *)(uintptr_t)a, &expected, v, 0, __ATOMIC_SEQ_CST,
                                         __ATOMIC_SEQ_CST);
    if (ok) RK_MARK(a, 16);
    return !ok;
}

// ---- LSE atomics (ARMv8.1; the A57 lacks them, the SDK carries them behind a CPU feature check).
// Add, clear, xor, set and swap map to __atomic builtins in the lifter; min/max need a CAS loop. Return the old value.
#define ATOMIC_MINMAX(N, T, S)                                                             \
    static inline T atomic_smax##N(uint64_t a, T v) {                                      \
        T o = __atomic_load_n((T *)(uintptr_t)a, __ATOMIC_RELAXED);                        \
        while (!__atomic_compare_exchange_n((T *)(uintptr_t)a, &o, (S)o > (S)v ? o : v, 1, \
                                            __ATOMIC_SEQ_CST, __ATOMIC_RELAXED)) {}        \
        RK_MARK(a, sizeof(T));                                                             \
        return o;                                                                          \
    }                                                                                      \
    static inline T atomic_smin##N(uint64_t a, T v) {                                      \
        T o = __atomic_load_n((T *)(uintptr_t)a, __ATOMIC_RELAXED);                        \
        while (!__atomic_compare_exchange_n((T *)(uintptr_t)a, &o, (S)o < (S)v ? o : v, 1, \
                                            __ATOMIC_SEQ_CST, __ATOMIC_RELAXED)) {}        \
        RK_MARK(a, sizeof(T));                                                             \
        return o;                                                                          \
    }                                                                                      \
    static inline T atomic_umax##N(uint64_t a, T v) {                                      \
        T o = __atomic_load_n((T *)(uintptr_t)a, __ATOMIC_RELAXED);                        \
        while (!__atomic_compare_exchange_n((T *)(uintptr_t)a, &o, o > v ? o : v, 1,       \
                                            __ATOMIC_SEQ_CST, __ATOMIC_RELAXED)) {}        \
        RK_MARK(a, sizeof(T));                                                             \
        return o;                                                                          \
    }                                                                                      \
    static inline T atomic_umin##N(uint64_t a, T v) {                                      \
        T o = __atomic_load_n((T *)(uintptr_t)a, __ATOMIC_RELAXED);                        \
        while (!__atomic_compare_exchange_n((T *)(uintptr_t)a, &o, o < v ? o : v, 1,       \
                                            __ATOMIC_SEQ_CST, __ATOMIC_RELAXED)) {}        \
        RK_MARK(a, sizeof(T));                                                             \
        return o;                                                                          \
    }
ATOMIC_MINMAX(8, uint8_t, int8_t)
ATOMIC_MINMAX(16, uint16_t, int16_t)
ATOMIC_MINMAX(32, uint32_t, int32_t)
ATOMIC_MINMAX(64, uint64_t, int64_t)

// ---- flags (packed NZCV in bits 31..28)
#define FLAG_N(c) (((c)->nzcv >> 31) & 1)
#define FLAG_Z(c) (((c)->nzcv >> 30) & 1)
#define FLAG_C(c) (((c)->nzcv >> 29) & 1)
#define FLAG_V(c) (((c)->nzcv >> 28) & 1)
#define COND_EQ(c) (FLAG_Z(c))
#define COND_NE(c) (!FLAG_Z(c))
#define COND_CS(c) (FLAG_C(c))
#define COND_CC(c) (!FLAG_C(c))
#define COND_MI(c) (FLAG_N(c))
#define COND_PL(c) (!FLAG_N(c))
#define COND_VS(c) (FLAG_V(c))
#define COND_VC(c) (!FLAG_V(c))
#define COND_HI(c) (FLAG_C(c) && !FLAG_Z(c))
#define COND_LS(c) (!(FLAG_C(c) && !FLAG_Z(c)))
#define COND_GE(c) (FLAG_N(c) == FLAG_V(c))
#define COND_LT(c) (FLAG_N(c) != FLAG_V(c))
#define COND_GT(c) (!FLAG_Z(c) && FLAG_N(c) == FLAG_V(c))
#define COND_LE(c) (!(!FLAG_Z(c) && FLAG_N(c) == FLAG_V(c)))

#define MKFLAGS(n, z, cy, v) \
    (((uint64_t)(n) << 31) | ((uint64_t)(z) << 30) | ((uint64_t)(cy) << 29) | ((uint64_t)(v) << 28))

static inline uint64_t adds64(RT_CPU c, uint64_t a, uint64_t b) {
    uint64_t r = a + b;
    c->nzcv = MKFLAGS(r >> 63, r == 0, r < a, ((a ^ r) & (b ^ r)) >> 63);
    return r;
}
static inline uint64_t subs64(RT_CPU c, uint64_t a, uint64_t b) {
    uint64_t r = a - b;
    c->nzcv = MKFLAGS(r >> 63, r == 0, a >= b, ((a ^ b) & (a ^ r)) >> 63);
    return r;
}
static inline uint32_t adds32(RT_CPU c, uint32_t a, uint32_t b) {
    uint32_t r = a + b;
    c->nzcv = MKFLAGS(r >> 31, r == 0, r < a, ((a ^ r) & (b ^ r)) >> 31);
    return r;
}
static inline uint32_t subs32(RT_CPU c, uint32_t a, uint32_t b) {
    uint32_t r = a - b;
    c->nzcv = MKFLAGS(r >> 31, r == 0, a >= b, ((a ^ b) & (a ^ r)) >> 31);
    return r;
}
static inline uint64_t logic64(RT_CPU c, uint64_t r) { c->nzcv = MKFLAGS(r >> 63, r == 0, 0, 0); return r; }
static inline uint32_t logic32(RT_CPU c, uint32_t r) { c->nzcv = MKFLAGS(r >> 31, r == 0, 0, 0); return r; }

#define ADC_IMPL(N, S)                                                                     \
    static inline uint##N##_t adc##N(RT_CPU c, uint##N##_t a, uint##N##_t b) {               \
        return a + b + (uint##N##_t)FLAG_C(c);                                             \
    }                                                                                      \
    static inline uint##N##_t sbc##N(RT_CPU c, uint##N##_t a, uint##N##_t b) {               \
        return a - b - 1 + (uint##N##_t)FLAG_C(c);                                         \
    }                                                                                      \
    static inline uint##N##_t adcs##N(RT_CPU c, uint##N##_t a, uint##N##_t b) {              \
        uint##N##_t cin = FLAG_C(c), r = a + b + cin;                                      \
        int carry = cin ? r <= a : r < a;                                                  \
        c->nzcv = MKFLAGS(r >> (N - 1), r == 0, carry, ((a ^ r) & (b ^ r)) >> (N - 1));    \
        return r;                                                                          \
    }                                                                                      \
    static inline uint##N##_t sbcs##N(RT_CPU c, uint##N##_t a, uint##N##_t b) {              \
        return adcs##N(c, a, (uint##N##_t)~b);                                             \
    }
ADC_IMPL(64, )
ADC_IMPL(32, )

// ---- function-local flags (recomp/flags.py)
// Generated functions keep NZCV in a local Flags F, never in c->nzcv. A definition of a known kind stores its
// operands (a - b, a + b, or a logic result in a); fc_<kind>(&F, CC_xx) computes a condition from them, so a compare
// and its branch become one host compare. F.nz holds the packed form for definitions only known packed (CCMP, FCMP,
// MSR, ADCS) and for readers that several kinds of definition reach. Every helper is always inlined with a constant
// condition, so F stays in registers and only the condition's own arithmetic remains.
typedef struct { uint64_t a, b, nz; } Flags;
enum { CC_EQ, CC_NE, CC_CS, CC_CC, CC_MI, CC_PL, CC_VS, CC_VC, CC_HI, CC_LS, CC_GE, CC_LT, CC_GT, CC_LE };
#define CPU_FL static inline __attribute__((always_inline))

CPU_FL int fl_cond(int cc, int n, int z, int cy, int v) {
    switch (cc) {
    case CC_EQ: return z;
    case CC_NE: return !z;
    case CC_CS: return cy;
    case CC_CC: return !cy;
    case CC_MI: return n;
    case CC_PL: return !n;
    case CC_VS: return v;
    case CC_VC: return !v;
    case CC_HI: return cy && !z;
    case CC_LS: return !cy || z;
    case CC_GE: return n == v;
    case CC_LT: return n != v;
    case CC_GT: return !z && n == v;
    default: return z || n != v;
    }
}

// Subtract (SUBS, CMP): conditions as host compares of the operands.
#define FL_SUB(N, U, S)                                                                    \
    CPU_FL U fsub##N(Flags *f, U a, U b) { f->a = a; f->b = b; return (U)(a - b); }            \
    CPU_FL int fc_sub##N(const Flags *f, int cc) {                                             \
        U a = (U)f->a, b = (U)f->b, r = (U)(a - b);                                        \
        switch (cc) {                                                                      \
        case CC_EQ: return a == b;                                                         \
        case CC_NE: return a != b;                                                         \
        case CC_CS: return a >= b;                                                         \
        case CC_CC: return a < b;                                                          \
        case CC_MI: return (S)r < 0;                                                       \
        case CC_PL: return (S)r >= 0;                                                      \
        case CC_VS: return (S)((a ^ b) & (a ^ r)) < 0;                                     \
        case CC_VC: return (S)((a ^ b) & (a ^ r)) >= 0;                                    \
        case CC_HI: return a > b;                                                          \
        case CC_LS: return a <= b;                                                         \
        case CC_GE: return (S)a >= (S)b;                                                   \
        case CC_LT: return (S)a < (S)b;                                                    \
        case CC_GT: return (S)a > (S)b;                                                    \
        default: return (S)a <= (S)b;                                                      \
        }                                                                                  \
    }                                                                                      \
    CPU_FL uint64_t nz_sub##N(U a, U b) {                                                      \
        U r = (U)(a - b);                                                                  \
        return MKFLAGS((S)r < 0, r == 0, a >= b, (S)((a ^ b) & (a ^ r)) < 0);              \
    }                                                                                      \
    CPU_FL uint64_t fnz_sub##N(const Flags *f) { return nz_sub##N((U)f->a, (U)f->b); }
FL_SUB(64, uint64_t, int64_t)
FL_SUB(32, uint32_t, int32_t)

// Add (ADDS, CMN) and logic results (ANDS, TST, BICS): conditions from N, Z, C, V.
#define FL_ADD(N, U, S)                                                                    \
    CPU_FL U fadd##N(Flags *f, U a, U b) { f->a = a; f->b = b; return (U)(a + b); }            \
    CPU_FL uint64_t nz_add##N(U a, U b) {                                                      \
        U r = (U)(a + b);                                                                  \
        return MKFLAGS((S)r < 0, r == 0, r < a, (S)((a ^ r) & (b ^ r)) < 0);               \
    }                                                                                      \
    CPU_FL int fc_add##N(const Flags *f, int cc) {                                             \
        U a = (U)f->a, b = (U)f->b, r = (U)(a + b);                                        \
        return fl_cond(cc, (S)r < 0, r == 0, r < a, (S)((a ^ r) & (b ^ r)) < 0);           \
    }                                                                                      \
    CPU_FL uint64_t fnz_add##N(const Flags *f) { return nz_add##N((U)f->a, (U)f->b); }         \
    CPU_FL U flogic##N(Flags *f, U r) { f->a = r; return r; }                                  \
    CPU_FL int fc_logic##N(const Flags *f, int cc) {                                           \
        U r = (U)f->a;                                                                     \
        return fl_cond(cc, (S)r < 0, r == 0, 0, 0);                                        \
    }                                                                                      \
    CPU_FL uint64_t fnz_logic##N(const Flags *f) { return MKFLAGS((S)f->a < 0, (U)f->a == 0, 0, 0); }
FL_ADD(64, uint64_t, int64_t)
FL_ADD(32, uint32_t, int32_t)

// Packed flags.
CPU_FL int fc_nz(const Flags *f, int cc) {
    return fl_cond(cc, f->nz >> 31 & 1, f->nz >> 30 & 1, f->nz >> 29 & 1, f->nz >> 28 & 1);
}
CPU_FL uint64_t fnz_nz(const Flags *f) { return f->nz; }

// ADC, SBC, ADCS, SBCS with the carry in from F.
#define FL_ADC(N, U)                                                                       \
    CPU_FL U adc##N##f(int cin, U a, U b) { return (U)(a + b + (U)cin); }                      \
    CPU_FL U sbc##N##f(int cin, U a, U b) { return (U)(a - b - 1 + (U)cin); }                  \
    CPU_FL U adcs##N##f(Flags *f, int cin, U a, U b) {                                         \
        U r = (U)(a + b + (U)cin);                                                         \
        int carry = cin ? r <= a : r < a;                                                  \
        f->nz = MKFLAGS(r >> (N - 1), r == 0, carry, ((a ^ r) & (b ^ r)) >> (N - 1));      \
        return r;                                                                          \
    }                                                                                      \
    CPU_FL U sbcs##N##f(Flags *f, int cin, U a, U b) { return adcs##N##f(f, cin, a, (U)~b); }
FL_ADC(64, uint64_t)
FL_ADC(32, uint32_t)
#undef CPU_FL

// ---- bit ops
#define ROR64(v, r) ((uint64_t)(v) >> ((r) & 63) | (uint64_t)(v) << ((64 - ((r) & 63)) & 63))
#define ROR32(v, r) ((uint32_t)(v) >> ((r) & 31) | (uint32_t)(v) << ((32 - ((r) & 31)) & 31))
static inline uint64_t clz64(uint64_t v) { return v ? __builtin_clzll(v) : 64; }
static inline uint32_t clz32(uint32_t v) { return v ? __builtin_clz(v) : 32; }
static inline uint64_t cls64(uint64_t v) { return clz64(v ^ (uint64_t)((int64_t)v >> 1)) - 1; }
static inline uint32_t cls32(uint32_t v) { return clz32(v ^ (uint32_t)((int32_t)v >> 1)) - 1; }
static inline uint64_t rbit64(uint64_t v) { return __builtin_bitreverse64(v); }
static inline uint32_t rbit32(uint32_t v) { return __builtin_bitreverse32(v); }
static inline uint32_t rev16_32(uint32_t v) { return ((v & 0x00ff00ffu) << 8) | ((v >> 8) & 0x00ff00ffu); }
static inline uint64_t rev16_64(uint64_t v) {
    return ((v & 0x00ff00ff00ff00ffull) << 8) | ((v >> 8) & 0x00ff00ff00ff00ffull);
}
static inline uint64_t rev32_64(uint64_t v) {
    return ((uint64_t)__builtin_bswap32((uint32_t)v)) | ((uint64_t)__builtin_bswap32((uint32_t)(v >> 32)) << 32);
}
static inline uint64_t udiv64(uint64_t a, uint64_t b) { return b ? a / b : 0; }
static inline uint32_t udiv32(uint32_t a, uint32_t b) { return b ? a / b : 0; }
static inline uint64_t sdiv64(uint64_t a, uint64_t b) {
    if (!b) return 0;
    if ((int64_t)a == INT64_MIN && (int64_t)b == -1) return a;
    return (uint64_t)((int64_t)a / (int64_t)b);
}
static inline uint32_t sdiv32(uint32_t a, uint32_t b) {
    if (!b) return 0;
    if ((int32_t)a == INT32_MIN && (int32_t)b == -1) return a;
    return (uint32_t)((int32_t)a / (int32_t)b);
}

// Portable FP/SIMD helpers for code lifted with --simd=c (default off AArch64; gen.py includes simd.h itself
// in that mode, so AArch64 hosts can build it too).
#if !defined(__cplusplus) && !defined(__aarch64__)
#include "simd.h"
#endif
