// Guest memory that the game's own file can give back (REKARINA_MEM_SOURCES=0|1|check|drop, 0 by default; Windows).
//
// Most of what the game holds in memory and never touches is what it unpacked from its files when a map loaded: textures,
// models, collision. On a PC with 16 GB the process has 10 to 11 GB of it resident, Windows and the player's other
// programs 4 to 5, and the PC runs out. Windows then writes the coldest pages to the page file and reads them back at the
// next touch. On a disk that is slow at small reads beside large writes the game stood still for 0.4 to 22 seconds at a time, its sound
// included (2.0.12-rc.44 and rc.45, an RX 580 and a GTX 1650; memory.c "Cold memory given back" makes the choice of
// what goes, not its price). The bytes are on the disk already, in the game's file. So each unpacking is noted: which
// bytes of which file gave which range, with which dictionary (ov_zstd.c calls src_unpacked, romfs.c src_read, and the
// game's large copies take the notes along, nvn_api_core.c). A range that still holds those bytes can be let go without
// a single write, and a thread that touches it later finds it unpacked again.
//
// - A note is a hint, never trusted: before a range goes its bytes are unpacked from the file again and compared with
//   the memory, the second time with the pages read-only, so nothing can write between the look and the end.
// - A page let go is decommitted. Its next access faults (memory.c heap_fault asks src_fault first) and the faulting
//   thread unpacks the range again. What the kernel or the driver touches cannot fault there: mem_thaw and mem_heap_need,
//   which every such caller makes first, call src_need.
// - Only the pools the texture code alone reads (vk_memory.c vk_mem_cold_pools) are taken so far: textures whose bytes
//   went to the card when they were made. They were 2.6 to 3.0 GiB on those PCs.
//
// 1: the notes and a line a minute on how much of memory they cover. check: every note's range compared once, nothing
// let go. drop: let go.
#define ZSTD_STATIC_LINKING_ONLY
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zstd.h>

#include "cfg.h"
#include "host.h"
#include "platform/platform.h"

#define PAGE 4096ull
#define REG_SHIFT 21
#define NOTE_MIN (64u << 10)      // an unpacking or a copy smaller than this is not noted
#define SRC_MAX (32u << 20)       // nor one that unpacks to more: one page of it back would cost all of it
#define RUN_MIN (64u << 10)       // whole pages of one source in a row that are worth letting go
#define NONE 0xffffffffu
#define FETCH_TRIES 20

typedef struct {
    uint64_t row, at;             // the file (romfs.c row) and where in it the packed bytes begin
    uint32_t packed, size;        // their number, and what they unpack to
    const ZSTD_DDict *dd;         // ov_zstd.c keeps every dictionary for the run
    uint32_t next;                // the hash chain
    uint8_t back;                 // times a range of it was needed again: each doubles the wait before it goes the next time
    uint32_t due_s;               // seconds of the run before which it stays
} Source;
typedef struct { uint64_t lo, hi; uint32_t src, off; } Note;   // [lo, hi) was given the bytes [off, off + hi - lo) of src
typedef struct { Note *v; uint32_t n, cap; } Reg;              // the notes inside one 2 MiB region, by address

static int mode = -1;             // 0 off, 1 notes, 2 check, 3 drop
static PlatMutex nm = PLAT_MUTEX_INIT;   // the notes, the sources, the reads
static Reg *regs;                 // by address >> REG_SHIFT
static Source *srcs;
static uint32_t nsrc, csrc, *heads, nheads;
static uint64_t noted_bytes, noted_n, copied_n, unread_n;

// The game's latest file reads: the packed bytes an unpacking takes are looked for among them.
typedef struct { uint64_t buf, n, row, off; } ReadRec;
#define READS 1024
static ReadRec reads[READS];
static uint32_t nreads;

// What was let go, by address. gm also stands for "a range is being taken": a thread that faults on one waits for it.
static PlatMutex gm = PLAT_MUTEX_INIT;
static Note *gone;
static volatile uint32_t ngone;
static uint32_t cgone;
static volatile uint64_t taking_lo, taking_hi;
static uint64_t gone_bytes, dropped_bytes, dropped_n, back_bytes, back_n, back_ns, back_max_ns, differ_n, differ_bytes, same_bytes;

int src_mode(void) {
    if (mode < 0) {
        const char *e = cfg_get("REKARINA_MEM_SOURCES");
        int m = !e || !*e ? 0 : !strcmp(e, "check") ? 2 : !strcmp(e, "drop") ? 3 : atoi(e) ? 1 : 0;
        if (m) {
            plat_mutex_lock(&nm);
            if (!regs) regs = calloc(RT_ADDRESS_LIMIT >> REG_SHIFT, sizeof *regs);
            nheads = 1u << 16;
            if (!heads) heads = malloc(nheads * sizeof *heads);
            if (!regs || !heads) m = 0;
            else memset(heads, 0xff, nheads * sizeof *heads);
            plat_mutex_unlock(&nm);
            rt_log("mem: sources: what the game unpacks is noted with its place in the game's file (REKARINA_MEM_SOURCES=%s)", e);
        }
        __atomic_store_n(&mode, m, __ATOMIC_RELEASE);
    }
    return mode;
}

// ---- the notes (nm held)
static uint32_t source_of(uint64_t row, uint64_t at, uint32_t packed, uint32_t size, const ZSTD_DDict *dd) {
    const uint32_t h = (uint32_t)((row * 0x9E3779B97F4A7C15ull ^ at * 0xC2B2AE3D27D4EB4Full) >> 40) & (nheads - 1);
    for (uint32_t i = heads[h]; i != NONE; i = srcs[i].next)
        if (srcs[i].row == row && srcs[i].at == at && srcs[i].packed == packed && srcs[i].size == size && srcs[i].dd == dd) return i;
    if (nsrc == csrc) {
        const uint32_t c = csrc ? csrc * 2 : 4096;
        Source *t = realloc(srcs, c * sizeof *t);
        if (!t) return NONE;
        srcs = t, csrc = c;
    }
    srcs[nsrc] = (Source){.row = row, .at = at, .packed = packed, .size = size, .dd = dd, .next = heads[h]};
    heads[h] = nsrc;
    return nsrc++;
}

// [lo, hi) inside one region: what was noted there goes, src's bytes from off on are noted (NONE: nothing is).
static void reg_put(Reg *g, uint64_t lo, uint64_t hi, uint32_t src, uint32_t off) {
    uint32_t i = 0, j;
    while (i < g->n && g->v[i].hi <= lo) i++;
    Note left = {0}, right = {0};
    for (j = i; j < g->n && g->v[j].lo < hi; j++) {
        const Note o = g->v[j];
        noted_bytes -= (o.hi < hi ? o.hi : hi) - (o.lo > lo ? o.lo : lo);
        if (o.lo < lo) left = o, left.hi = lo;
        if (o.hi > hi) right = o, right.off += (uint32_t)(hi - o.lo), right.lo = hi;
    }
    const uint32_t add = (left.hi != 0) + (src != NONE) + (right.hi != 0), n = g->n - (j - i) + add;
    if (!add && i == j) return;
    if (n > g->cap) {
        const uint32_t c = n < 8 ? 8 : n + n / 2;
        Note *t = realloc(g->v, c * sizeof *t);
        if (!t) {   // no note is always right
            for (uint32_t k = 0; k < g->n; k++) noted_bytes -= g->v[k].hi - g->v[k].lo;
            for (uint32_t k = i; k < j; k++) noted_bytes += (g->v[k].hi < hi ? g->v[k].hi : hi) - (g->v[k].lo > lo ? g->v[k].lo : lo);
            g->n = 0;
            return;
        }
        g->v = t, g->cap = c;
    }
    if (g->n > j) memmove(g->v + i + add, g->v + j, (g->n - j) * sizeof *g->v);
    g->n = n;
    if (left.hi) g->v[i++] = left;
    if (src != NONE) g->v[i++] = (Note){lo, hi, src, off}, noted_bytes += hi - lo;
    if (right.hi) g->v[i] = right;
}

static void put(uint64_t lo, uint64_t hi, uint32_t src, uint32_t off) {
    for (uint64_t a = lo; a < hi;) {
        uint64_t b = ((a >> REG_SHIFT) + 1) << REG_SHIFT;
        if (b > hi) b = hi;
        reg_put(&regs[a >> REG_SHIFT], a, b, src, src == NONE ? 0 : off + (uint32_t)(a - lo));
        a = b;
    }
}

// The notes that touch [lo, hi), cut to it, up to max of them; the number.
static uint32_t get(uint64_t lo, uint64_t hi, Note *out, uint32_t max) {
    uint32_t k = 0;
    for (uint64_t r = lo >> REG_SHIFT; r <= (hi - 1) >> REG_SHIFT && k < max; r++) {
        const Reg *g = &regs[r];
        for (uint32_t i = 0; i < g->n && g->v[i].lo < hi && k < max; i++) {
            Note o = g->v[i];
            if (o.hi <= lo) continue;
            if (o.lo < lo) o.off += (uint32_t)(lo - o.lo), o.lo = lo;
            if (o.hi > hi) o.hi = hi;
            out[k++] = o;
        }
    }
    return k;
}

static int guest(uint64_t a, uint64_t n) { return n && a && a < RT_ADDRESS_LIMIT && n <= RT_ADDRESS_LIMIT - a; }

// The game read n bytes of its own file in row, from off on, to buf.
void src_read(uint64_t buf, uint64_t n, uint64_t row, uint64_t off) {
    if (!src_mode() || !guest(buf, n)) return;
    plat_mutex_lock(&nm);
    for (uint32_t k = 1; k <= 16 && k <= nreads; k++) {   // the next piece of a file read in pieces
        ReadRec *r = &reads[(nreads - k) % READS];
        if (r->row == row && r->buf + r->n == buf && r->off + r->n == off) {
            r->n += n;
            plat_mutex_unlock(&nm);
            return;
        }
    }
    reads[nreads++ % READS] = (ReadRec){buf, n, row, off};
    plat_mutex_unlock(&nm);
}

// n bytes at dst are what the packed ones at from unpack to, with dd (ov_zstd.c).
void src_unpacked(uint64_t dst, uint64_t n, uint64_t from, uint64_t packed, const void *dd) {
    if (n < NOTE_MIN || n > SRC_MAX || packed > SRC_MAX || !src_mode() || !guest(dst, n)) return;
    plat_mutex_lock(&nm);
    uint32_t s = NONE;
    for (uint32_t k = 1; k <= READS && k <= nreads; k++) {
        const ReadRec *r = &reads[(nreads - k) % READS];
        if (from >= r->buf + r->n || from + packed <= r->buf) continue;
        if (from >= r->buf && from + packed <= r->buf + r->n)
            s = source_of(r->row, r->off + (from - r->buf), (uint32_t)packed, (uint32_t)n, dd);
        break;   // the newest read that touches the bytes decides
    }
    put(dst, dst + n, s, 0);
    if (s == NONE) unread_n++;
    else noted_n++;
    plat_mutex_unlock(&nm);
}

// The game copied n bytes: what is known of them is known of the copy.
void src_copied(uint64_t dst, uint64_t from, uint64_t n) {
    if (n < NOTE_MIN || !src_mode() || !guest(dst, n) || !guest(from, n)) return;
    static Note t[2048];   // nm
    plat_mutex_lock(&nm);
    const uint32_t k = get(from, from + n, t, 2048);
    put(dst, dst + n, NONE, 0);
    for (uint32_t i = 0; i < k; i++) put(dst + (t[i].lo - from), dst + (t[i].hi - from), t[i].src, t[i].off);
    copied_n += k != 0;
    plat_mutex_unlock(&nm);
}

// ---- from the file again
int romfs_row_read(uint64_t row, uint64_t off, void *buf, uint64_t n);   // romfs.c

static uint8_t *fetch(const Source *s, ZSTD_DCtx *dc) {   // malloc'd, s->size bytes; NULL when the file no longer gives them
    uint8_t *packed = malloc(s->packed ? s->packed : 1), *out = malloc(s->size);
    int ok = packed && out && dc && romfs_row_read(s->row, s->at, packed, s->packed);
    if (ok) {
        const size_t r = s->dd ? ZSTD_decompress_usingDDict(dc, out, s->size, packed, s->packed, s->dd)
                               : ZSTD_decompressDCtx(dc, out, s->size, packed, s->packed);
        ok = r == s->size;
    }
    free(packed);
    if (!ok) free(out), out = NULL;
    return out;
}

// ---- what is gone (gm held)
static uint32_t gone_at(uint64_t a) {   // the first range that ends after a
    uint32_t lo = 0, hi = ngone;
    while (lo < hi) {
        const uint32_t m = (lo + hi) / 2;
        if (gone[m].hi <= a) lo = m + 1;
        else hi = m;
    }
    return lo;
}

static int gone_add(Note g) {
    if (ngone == cgone) {
        const uint32_t c = cgone ? cgone * 2 : 1024;
        Note *t = realloc(gone, c * sizeof *t);
        if (!t) return 0;
        gone = t, cgone = c;
    }
    const uint32_t i = gone_at(g.lo);
    memmove(gone + i + 1, gone + i, (ngone - i) * sizeof *gone);
    gone[i] = g;
    __atomic_store_n(&ngone, ngone + 1, __ATOMIC_RELEASE);
    gone_bytes += g.hi - g.lo;
    return 1;
}

static void gone_cut(uint32_t i) {
    gone_bytes -= gone[i].hi - gone[i].lo;
    memmove(gone + i, gone + i + 1, (ngone - i - 1) * sizeof *gone);
    __atomic_store_n(&ngone, ngone - 1, __ATOMIC_RELEASE);
}

static uint32_t run_s(void) {
    static uint64_t t0;
    if (!t0) t0 = plat_now_ms();
    return (uint32_t)((plat_now_ms() - t0) / 1000);
}

static void commit_page_run(uint64_t a, uint64_t n) {
    for (int k = 0; !plat_mem_commit(a, n); k++) {
        if (k == 200) rt_fatal("memory: commit %#llx+%#llx refused by the system", (unsigned long long)a, (unsigned long long)n);
        mem_commit_refused_note();
        plat_sleep_ms(50);
    }
}

// Range i is in memory again, and the ranges beside it from the same unpacking: who reads one part reads the rest next, and
// the file is unpacked once. Page by page: a page is there from its commit on, and a thread that reads it before its
// bytes are would read zeros; so the time between the two is one page's copy.
static void bring_back(uint32_t i) {
    static ZSTD_DCtx *dc;   // gm
    const uint32_t src = gone[i].src;
    const uint64_t t0 = plat_now_ns();
    if (!dc) dc = ZSTD_createDCtx();
    plat_mutex_lock(&nm);
    const Source s = srcs[src];
    plat_mutex_unlock(&nm);
    uint8_t *b = NULL;
    for (int k = 0; k < FETCH_TRIES && !(b = fetch(&s, dc)); k++) plat_sleep_ms(100);
    if (!b) rt_fatal("memory: the bytes at %#llx cannot be read from the game's file again", (unsigned long long)gone[i].lo);
    while (i && gone[i - 1].src == src) i--;
    while (i < ngone && gone[i].src == src) {
        const Note g = gone[i];
        for (uint64_t a = g.lo; a < g.hi; a += PAGE) {
            commit_page_run(a, PAGE);
            memcpy((void *)(uintptr_t)a, b + g.off + (a - g.lo), PAGE);
        }
        back_bytes += g.hi - g.lo;
        gone_cut(i);
    }
    free(b);
    const uint64_t d = plat_now_ns() - t0;
    back_n++, back_ns += d;
    if (d > back_max_ns) back_max_ns = d;
    plat_mutex_lock(&nm);
    Source *p = &srcs[src];
    if (p->back < 10) p->back++;
    p->due_s = run_s() + (30u << p->back);
    plat_mutex_unlock(&nm);
}

// Something of [a, a + n) is gone, or on its way: a look without the lock. A take names its range before it looks at the
// hold a mem_thaw leaves (memory.c mem_take_same), so of the two one always sees the other.
static int touched(uint64_t a, uint64_t n) {
    return mode == 3 && n && a < RT_ADDRESS_LIMIT &&
           (__atomic_load_n(&ngone, __ATOMIC_ACQUIRE) ||
            (__atomic_load_n(&taking_lo, __ATOMIC_ACQUIRE) < a + n && __atomic_load_n(&taking_hi, __ATOMIC_ACQUIRE) > a));
}

// memory.c heap_fault, before its own look: 1 when the access should run again.
int src_fault(uint64_t a) {
    if (!touched(a, 1)) return 0;
    int again = 0;
    plat_mutex_lock(&gm);
    const uint32_t i = gone_at(a);
    if (i < ngone && gone[i].lo <= a) bring_back(i), again = 1;
    plat_mutex_unlock(&gm);
    if (again) return 1;
    // brought back, or let be, by another thread while this one waited
    uint64_t end;
    return plat_mem_state(a & ~(PAGE - 1), (a & ~(PAGE - 1)) + PAGE, &end) == PLAT_PROT_RW;
}

// The kernel or the driver is about to use [a, a + n) (memory.c mem_thaw, mem_heap_need): it is in memory after this.
// (bring_back reads the file through mem_thaw itself, into memory of its own: past RT_ADDRESS_LIMIT, so touched says no.)
void src_need(uint64_t a, uint64_t n) {
    if (!touched(a, n)) return;
    plat_mutex_lock(&gm);
    for (uint32_t i; (i = gone_at(a)) < ngone && gone[i].lo < a + n;) bring_back(i);
    plat_mutex_unlock(&gm);
}

// All of [a, a + n) is about to be written over: what is gone inside it needs no bytes from the file, only its pages.
void src_new(uint64_t a, uint64_t n) {
    if (!touched(a, n)) return;
    plat_mutex_lock(&gm);
    for (uint32_t i; (i = gone_at(a)) < ngone && gone[i].lo < a + n;) {
        const Note g = gone[i];
        if (g.lo < a || g.hi > a + n) {
            bring_back(i);
            continue;
        }
        commit_page_run(g.lo, g.hi - g.lo);
        gone_cut(i);
    }
    plat_mutex_unlock(&gm);
}

// The game gave [a, a + n) back (memory.c decommit): what is gone there stays gone. A range that only touches it comes back
// first: its other pages are still the game's.
void src_forget(uint64_t a, uint64_t n) {
    if (mode <= 0 || !guest(a, n)) return;
    if (touched(a, n)) {
        plat_mutex_lock(&gm);
        for (uint32_t i; (i = gone_at(a)) < ngone && gone[i].lo < a + n;) {
            if (gone[i].lo >= a && gone[i].hi <= a + n) gone_cut(i);
            else bring_back(i);
        }
        plat_mutex_unlock(&gm);
    }
    plat_mutex_lock(&nm);
    put(a, a + n, NONE, 0);
    plat_mutex_unlock(&nm);
}

// ---- letting go (memory.c's cold thread)
// One noted range, whole pages of it, whose source unpacked to b: compared, in drop mode let go. The bytes the same.
static uint64_t take_one(const Note *t, const uint8_t *b, int m) {
    const uint64_t a = (t->lo + PAGE - 1) & ~(PAGE - 1), n = (t->hi & ~(PAGE - 1)) - a;
    const uint32_t off = t->off + (uint32_t)(a - t->lo);
    int r = 0;
    if (b && m == 2) {
        r = mem_take_same(a, n, b + off, 3);
        if (r) same_bytes += n;
    } else if (b) {
        plat_mutex_lock(&gm);
        __atomic_store_n(&taking_lo, a, __ATOMIC_RELEASE), __atomic_store_n(&taking_hi, a + n, __ATOMIC_RELEASE);
        r = mem_take_same(a, n, b + off, 0);   // read-only and the same
        if (r == 1) {
            const int noted = gone_add((Note){a, a + n, t->src, off});
            if (noted && mem_take_same(a, n, NULL, 1)) dropped_bytes += n, dropped_n++;
            else {   // no room for the note, or pages that cannot be given back: as it was, and not tried again
                mem_take_same(a, n, NULL, 2);
                if (noted) gone_cut(gone_at(a));
                r = 0;
            }
        }
        __atomic_store_n(&taking_hi, 0, __ATOMIC_RELEASE), __atomic_store_n(&taking_lo, 0, __ATOMIC_RELEASE);
        plat_mutex_unlock(&gm);
    }
    if (!r) differ_n++, differ_bytes += n;
    if (!r || m == 2) {   // other bytes by now, or looked at once: no note
        plat_mutex_lock(&nm);
        put(t->lo, t->hi, NONE, 0);
        plat_mutex_unlock(&nm);
    }
    return r == 1 ? n : 0;   // -1: a file read may be on its way there, the next pass looks again
}

// The noted ranges inside [lo, lo + size) that still hold their source's bytes: compared, in drop mode let go, at most
// budget bytes. The bytes it dealt with.
uint64_t src_take(uint64_t lo, uint64_t size, uint64_t budget) {
    int m = src_mode();
    if (m < 2 || !size) return 0;
    if (m == 3 && !mem_fault_hooked()) m = 2;   // nobody would bring a range back (REKARINA_HEAP_COMMIT=all)
    static Note t[1024];        // the cold thread's alone
    static ZSTD_DCtx *dc;
    if (!dc) dc = ZSTD_createDCtx();
    uint64_t took = 0;
    uint32_t have = NONE;
    uint8_t *b = NULL;
    for (uint64_t w = lo; w < lo + size && took < budget; w += 32u << 20) {   // notes of 64 KiB and more: a window's fit
        const uint64_t e = w + (32u << 20) < lo + size ? w + (32u << 20) : lo + size;
        plat_mutex_lock(&nm);
        const uint32_t k = get(w, e, t, 1024);
        plat_mutex_unlock(&nm);
        for (uint32_t i = 0; i < k && took < budget; i++) {
            const uint64_t a = (t[i].lo + PAGE - 1) & ~(PAGE - 1), z = t[i].hi & ~(PAGE - 1);
            if (z < a + RUN_MIN) continue;
            plat_mutex_lock(&gm);
            const uint32_t g = gone_at(a);
            const int away = g < ngone && gone[g].lo < z;
            plat_mutex_unlock(&gm);
            if (away) continue;
            plat_mutex_lock(&nm);
            const Source s = srcs[t[i].src];
            plat_mutex_unlock(&nm);
            if (s.due_s > run_s()) continue;
            if (have != t[i].src) free(b), b = fetch(&s, dc), have = t[i].src;
            took += take_one(&t[i], b, m);
        }
    }
    free(b);
    return took;
}

// How much of the game's memory the notes cover, and what became of it. The cold thread, once a minute.
void src_say(void) {
    if (src_mode() <= 0) return;
    rt_log("mem: sources: %.0f MiB noted now, from %u places in the game's file (%llu unpackings, %llu whose packed bytes no file "
           "read brought, %llu copies); compared %.0f MiB the same, %.0f MiB (%llu) no longer; let go %.0f MiB in %llu "
           "ranges, %.0f MiB of it now; needed again %.0f MiB in %llu, %.1f ms on average, %.1f at most",
           noted_bytes / 1048576.0, nsrc, (unsigned long long)noted_n, (unsigned long long)unread_n, (unsigned long long)copied_n,
           (same_bytes + dropped_bytes) / 1048576.0, differ_bytes / 1048576.0, (unsigned long long)differ_n,
           dropped_bytes / 1048576.0, (unsigned long long)dropped_n, gone_bytes / 1048576.0, back_bytes / 1048576.0,
           (unsigned long long)back_n, back_n ? back_ns / 1e6 / (double)back_n : 0.0, back_max_ns / 1e6);
}
