// Uniform blocks as of the submit call. NVN starts the GPU when nvnQueueSubmitCommands returns and the GPU reads the
// constants soon after; here the replay records for several milliseconds, and the GPU reads a pool's bytes when it
// runs the part that uses them (the VRAM mirror's sync copies run then, vk_memory.c "VRAM mirror"). Meanwhile the game,
// having handed the frame over, rewrites per-object uniform blocks on other threads with no fence: late draws read
// another object's matrix (phantom rocks, a flat far field; TotK 1.2.1's producer f_70008c6460, 14-24 ms after the
// submit). So at the start of a submission's recording every uniform range it binds is copied into an arena of its own,
// and the uniform bindings of the replay use the copy.
// - Only ranges of imported pools (memory the CPU writes) are copied, aligned out to 256 bytes (the largest
//   minUniformBufferOffsetAlignment) and at most 64 KiB from the bound address, overlapping ones merged.
// - A range the GPU wrote in a submission that has not completed is left out: its bytes reach guest memory only with
//   that submission's write-back, the mirror holds them until then.
// - A GPU write within the submission (UpdateUniformBuffer, a storage buffer a shader writes, a buffer copy or fill,
//   an image-to-buffer copy: vk_usnap_drop) drops the copies it touches from then on, so later draws read the result.
// - The arena goes back to a free list once the submission's fence is done (completion thread).
// The design follows MacNativeGames' REKARINA_UBO_SNAPSHOT (games/totk/third_party/d2r_gfx/gfx/nvn/nvn_mtl.m usnap_take,
// usnap_drop; MIT, Copyright (c) 2026 jhaizhou); the code is ours.
// The copy is taken where vk_exec_record starts: at the submit call when the replay runs on the submitting thread, later
// with REKARINA_REPLAY_ASYNC. REKARINA_UBO_SNAPSHOT=0 binds live memory as before; =ab alternates (REKARINA_AB).
#include <immintrin.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"   // DEBUG-USNAP-MASK
#include "host.h"
#include "nvn_api.h"
#include "vk.h"
#include "vk_dlaa.h"
#include "platform/platform.h"

#define ALIGN 256u
#define MAX_RANGE (64u << 10)
#define ARENA_MIN (4u << 20)
#define CALL_DEPTH 16

typedef struct Arena {
    struct Arena *next;
    VkBuffer buf;
    VmaAllocation alloc;
    uint8_t *map;
    uint8_t *cpu;    // with DLSS (vk_dlaa_available), the same bytes in host memory for the CPU's reads (vk_usnap_bytes):
                     // map is often device memory through the BAR, written fast but read back at about a microsecond a
                     // cache line. Without DLSS nothing reads them back, and the bytes go into map in one copy.
    uint8_t *side;   // without cpu, with deferred inline updates: the host bytes of the regions they write (Reg.ub)
    uint64_t size;
    struct CopyJob *job;   // the copies into it made beside the recording ("Copies beside the recording"), NULL before the first
} Arena;

typedef struct { uint64_t lo, hi; } Rng;
// dropped: bit 0 a GPU write in the replay's order made the copy stale; bit 1 an inline uniform update did
// (vk_usnap_drop_update), at update serial useq: a chunk of a stretch handed out before that update still reads the copy
typedef struct { uint64_t lo, hi, off; int dropped; uint32_t useq; uint8_t ub; } Reg;   // ub: deferred updates may write it
typedef struct { uint64_t lo, hi, fence; int ub; } Wrote;   // ub: a deferred inline uniform update's (vk_usnap_defer)

static struct {
    int mode;                   // rt_knob: 0 off, 1 on, 2 ab
    int on;                     // this submission has a snapshot
    uint64_t fence, gen;
    uint32_t useq;              // inline uniform updates that dropped regions (vk_usnap_drop_update)
    Arena *arena;
    Arena *retired;             // earlier snapshots of this submission (vk_usnap_resnap): the draws recorded before read them
    Rng *col;                   // collected ranges
    int ncol, ccol;
    Reg *reg;                   // merged, sorted by lo, disjoint
    int nreg, creg;
    Wrote *wr;                  // GPU writes of submissions not known to be complete
    int nwr, cwr;
    // since the last summary
    uint64_t subs, regions, bytes, copy_ns, hits, drops, inflight, refused, off_subs, resnaps;
    uint64_t walk_ns, merge_ns, mcopy_ns, dcopy_ns;   // copy_ns split: the command walk, the merge, the copies
    uint64_t captured, late_drops;   // snapshots the submitting thread took; their regions dropped at the install
} U;

static Arena *free_arenas;
static PlatMutex free_lock = PLAT_MUTEX_INIT;

// ---- Deferred inline uniform updates (REKARINA_UB_DEFER)
// An inline uniform update (nvnCommandBufferUpdateUniformBuffer, vk_exec_draw.c op_update_ub) took a full barrier before
// its copy into the buffer, so that the draws before it finish with the old bytes, and the pass after it began with
// another one, a copy having come between the passes. The benchmark tour made ~80 a frame, 24 bytes each into one
// 4 KiB block that ~40 bindings a frame read (DEBUG-UBCENSUS / UBSHADOW, 2026-12-18): nearly every pass waited for the
// GPU to go idle, and the other full barriers kept them waiting when only some of their kinds went (REKARINA_
// BARRIER_DROP). Deferred, an update into a range this submission's snapshot holds is kept here: a binding after it
// reads a copy made on the CPU (vk_usnap_overlay: the snapshot's bytes with the deferred updates before the binding
// over them), and the updates go into the buffer together where the recording ends (vk_usnap_du_flush), behind one
// barrier. Every inline update's bytes are kept until its submission is done, deferred or not: the block they write
// is in flight meanwhile, and the snapshot of a later submission takes it with them laid over memory's (ifl_patch),
// where it left such a block out before. Off in a held submission's rest, and with copies taken at the submit call
// (ASYNC_CAPTURE). After Longshot's ub_overlay and flush_ub_updates (gpu/vk/vk_replay.cpp, read for behaviour); the
// code is ours.
#define IFL_N 16384u              // entries, by running number modulo IFL_N
#define IFL_BYTES (1u << 20)      // their bytes, a ring
typedef struct { uint64_t lo, hi, fence, boff; uint32_t dseq; uint8_t def; } Ifl;   // def: deferred (else written at once)
static Ifl IFL[IFL_N];
static uint8_t *iflb;
static uint32_t ifl_head, ifl_cur;            // the oldest entry kept; the running submission's first
static volatile uint32_t ifl_tail;            // the next entry (release: chunk threads read below it)
static uint64_t iflb_head, iflb_tail;         // the byte ring's running offsets
static uint32_t du_written, du_npend;         // the running submission's entries below this are in their buffers;
                                              // deferred ones not yet written
static volatile uint32_t du_seq;              // updates deferred so far: a deferred entry's dseq is its number
static volatile uint64_t du_lo = UINT64_MAX, du_hi;   // the running submission's deferred entries span this
static _Thread_local uint32_t du_lim = UINT32_MAX;    // a chunk thread: the deferred updates its stretch came after
static struct { uint64_t defers, overlays, kept, flushed, spans, no_place, no_room, ub_based, nobase, conflicts; } DS;
int vk_replay_capture_early(void);   // vk_backend.c

// While frames end beside the next one (vk_sync.c, REKARINA_ASYNC_DLSS) they are deferred without the setting too: the
// end's bindings then read copies and never the block itself, which the next frame updates while that end still runs,
// and its own updates go in with the part behind it. All of the frame's: one written at once drops the block's copy.
static int du_all;   // 1: the setting; 0: only with such frame ends
static int du_on(void) {
    static int on = -1;
    if (on < 0) {
        int want = rt_knob("UB_DEFER", "0") != 0, may = !vk_replay_capture_early();
        du_all = want && may;
        on = (want || vk_tail_views) && may;
        rt_log("vk_usnap: inline uniform updates %s (REKARINA_UB_DEFER=%d)",
               du_all ? "deferred to the end of their recording, bindings after them read copies made on the CPU"
                  : want ? "written where they come (copies taken at the submit call)"
                  : on ? "written where they come, deferred while frames end beside the next one" : "written where they come", want);
    }
    return on;
}
int vk_usnap_defers(void) { return du_on() && (du_all || vk_sync_tail_live()); }   // the updates recorded now

static inline const uint8_t *ifl_bytes(const Ifl *e) { return iflb + e->boff % IFL_BYTES; }

// Keeps an update's bytes (def: deferred). 0: no room (then it is written at once, and its block is left out of later
// snapshots while it is in flight, as before).
static int ifl_append(uint64_t addr, uint64_t n, const void *data, int def) {
    if (!iflb && !(iflb = malloc(IFL_BYTES))) rt_fatal("vk_usnap: out of memory");
    uint32_t t = ifl_tail;
    uint64_t at = iflb_tail, pos = at % IFL_BYTES;
    if (pos + n > IFL_BYTES) at += IFL_BYTES - pos;   // no entry wraps round the ring
    if (t - ifl_head >= IFL_N || at + n - iflb_head > IFL_BYTES) {
        DS.no_room++;
        return 0;
    }
    memcpy(iflb + at % IFL_BYTES, data, n);
    IFL[t % IFL_N] = (Ifl){addr, addr + n, U.fence, at, def ? du_seq + 1 : du_seq, (uint8_t)def};
    iflb_tail = at + n;
    if (def) {
        if (addr < du_lo) __atomic_store_n(&du_lo, addr, __ATOMIC_RELAXED);
        if (addr + n > du_hi) __atomic_store_n(&du_hi, addr + n, __ATOMIC_RELAXED);
        __atomic_store_n(&du_seq, du_seq + 1, __ATOMIC_RELEASE);
        du_npend++;
    }
    __atomic_store_n(&ifl_tail, t + 1, __ATOMIC_RELEASE);
    return 1;
}

// A new submission: the entries of done ones go, the rest are in flight.
static void du_begin(void) {
    if (!iflb) return;
    uint64_t done = vk_sync_fence_done();
    uint32_t tail = ifl_tail;
    while (ifl_head != tail && IFL[ifl_head % IFL_N].fence <= done) ifl_head++;
    iflb_head = ifl_head != tail ? IFL[ifl_head % IFL_N].boff : iflb_tail;
    ifl_cur = du_written = tail, du_npend = 0;
    __atomic_store_n(&du_lo, UINT64_MAX, __ATOMIC_RELAXED), __atomic_store_n(&du_hi, 0, __ATOMIC_RELAXED);
}

// The kept updates the GPU has made or will have made before this point of the replay, over a snapshot's regions (dst
// holds region r's bytes at r->off): every one of submissions before the running one, and the running one's written at
// once (its deferred ones reach bindings through vk_usnap_overlay).
typedef struct { uint32_t head, tail, cur; } IflSpan;   // the kept updates at one moment of the replay
static IflSpan ifl_now(void) { return (IflSpan){ifl_head, ifl_tail, ifl_cur}; }
static void ifl_patch_at(IflSpan at, const Reg *reg, int nreg, uint8_t *dst) {
    if (!iflb || !nreg) return;
    for (uint32_t k = at.head; k != at.tail; k++) {
        const Ifl *e = &IFL[k % IFL_N];
        if (e->hi <= reg[0].lo || e->lo >= reg[nreg - 1].hi) continue;
        if (e->def && k - at.head >= at.cur - at.head) continue;
        int a = 0, b = nreg;
        while (a < b) {
            int m = (a + b) / 2;
            if (reg[m].hi <= e->lo) a = m + 1;
            else b = m;
        }
        for (int i = a; i < nreg && reg[i].lo < e->hi; i++) {
            uint64_t lo = e->lo > reg[i].lo ? e->lo : reg[i].lo, hi = e->hi < reg[i].hi ? e->hi : reg[i].hi;
            if (lo < hi) memcpy(dst + reg[i].off + (lo - reg[i].lo), ifl_bytes(e) + (lo - e->lo), hi - lo);
        }
    }
}
static void ifl_patch(const Reg *reg, int nreg, uint8_t *dst) { ifl_patch_at(ifl_now(), reg, nreg, dst); }

// ---- Copies beside the recording (REKARINA_SNAP_BESIDE)
// The frame's one large submission copies about 600 ranges, 0.75 MiB: 0.085 ms into host memory and 0.045 ms more into
// device memory (Ryzen 7 9700X, the field), at the very start of its recording, on the thread the whole frame waits for.
// The recording needs only the places the ranges get, which are known before a byte is copied. So the copies go to
// vk_batch.c in pieces of whole ranges, and the recording goes on at once. A read of a copy on the processor waits for
// them (arena_ready), and so does the submitter thread before it hands a part to the driver (vk_sync.c), and the end of
// the recording (vk_usnap_end), so that they are as of the submit call still: the game's thread returns from that call
// after it. The job keeps its own list of ranges and its own view of the kept updates: the recording marks ranges
// dropped and keeps new updates meanwhile. Small submissions copy in place: waking a thread costs as much.
#define COPY_PIECE (64u << 10)
#define COPY_PIECES 64
#define COPY_MIN (128u << 10)
typedef struct CopyJob {
    uint64_t no;            // its number (vk_batch.c)
    Reg *reg;
    int nreg, creg, host;   // host: into Arena.cpu first; 2: they are there already
    int first[COPY_PIECES + 1];
    uint64_t total;
    IflSpan ifl;
    uint8_t *check;         // REKARINA_SNAP_BESIDE=check: the bytes as the recording thread found them at the post
    uint64_t checkn;
} CopyJob;
static struct { uint64_t posts, checked, differ; } CS;

// The regions' bytes into the copy. They lie all over the game's memory and mostly left the caches since the game wrote
// them (782 KiB in 610 pieces a submission at the Market): the first lines of the pieces to come are asked for ahead, so
// their waits for memory overlap. Pieces of 0.5 to 2 KiB: 25 to 33 % less time on a Ryzen 7 9700X.
static void regs_copy(uint8_t *dst, const Reg *r, int n) {
    enum { AHEAD = 3, BYTES = 512 };
    for (int i = 0; i < n; i++) {
        if (i + AHEAD < n) {
            const uint8_t *p = (const uint8_t *)(uintptr_t)r[i + AHEAD].lo;
            const uint64_t m = r[i + AHEAD].hi - r[i + AHEAD].lo;
            for (uint64_t at = 0; at < m && at < BYTES; at += 64) __builtin_prefetch(p + at);
        }
        memcpy(dst + r[i].off, (const void *)(uintptr_t)r[i].lo, r[i].hi - r[i].lo);
    }
}

static void copy_piece(void *arg, int k) {
    Arena *a = arg;
    const CopyJob *j = a->job;
    const Reg *r = j->reg + j->first[k];
    int n = j->first[k + 1] - j->first[k];
    uint64_t at = r[0].off, end = j->first[k + 1] < j->nreg ? r[n].off : j->total;
    uint8_t *dst = j->host ? a->cpu : a->map;
    if (j->host != 2) {
        regs_copy(dst, r, n);
        ifl_patch_at(j->ifl, r, n, dst);
    }
    if (dst != a->map) memcpy(a->map + at, dst + at, end - at);
    vmaFlushAllocation(vk_ctx()->vma, a->alloc, at, end - at);   // a no-op on coherent memory
}

// 0: not posted (the caller copies). host as in CopyJob.
static int copy_post(Arena *a, const Reg *reg, int nreg, uint64_t total, int host) {
    static int mode = -1, check;
    if (mode < 0) {
        const char *e = cfg_get("REKARINA_SNAP_BESIDE");
        check = e && !strcmp(e, "check");
        mode = check ? 1 : rt_knob("SNAP_BESIDE", "1");
        if (mode && !vk_batch_threads()) mode = 0;
        rt_log("vk_usnap: a large submission's uniform copies are made %s (REKARINA_SNAP_BESIDE)",
               mode ? "beside its recording" : "before its recording");
    }
    if (total < COPY_MIN || !RT_KNOB_ON(mode)) return 0;
    if (!a->job && !(a->job = calloc(1, sizeof *a->job))) rt_fatal("vk_usnap: out of memory");
    CopyJob *j = a->job;
    if (j->creg < nreg) {
        free(j->reg);
        j->creg = nreg + nreg / 2;
        if (!(j->reg = malloc(sizeof *j->reg * (size_t)j->creg))) rt_fatal("vk_usnap: out of memory");
    }
    memcpy(j->reg, reg, sizeof *reg * (size_t)nreg);
    j->nreg = nreg, j->host = host, j->total = total, j->ifl = ifl_now();
    uint64_t each = total / COPY_PIECES > COPY_PIECE ? total / COPY_PIECES : COPY_PIECE, next = each;
    int np = 1;
    j->first[0] = 0;
    for (int i = 1; i < nreg && np < COPY_PIECES; i++)
        if (reg[i].off >= next) j->first[np++] = i, next = reg[i].off + each;
    j->first[np] = nreg;
    if (__builtin_expect(check && host != 2, 0)) {
        if (j->checkn < total && !(j->check = realloc(j->check, j->checkn = total))) rt_fatal("vk_usnap: out of memory");
        for (int i = 0; i < nreg; i++) memcpy(j->check + reg[i].off, (const void *)(uintptr_t)reg[i].lo, reg[i].hi - reg[i].lo);
        ifl_patch(reg, nreg, j->check);
    }
    CS.posts++;
    j->no = vk_batch_post(copy_piece, a, np);
    return 1;
}

static inline void arena_ready(const Arena *a) { if (a->job) vk_batch_wait(a->job->no); }

// The end of a recording that read a: its copies are done; checked against the recording thread's own when asked.
static void arena_close(Arena *a) {
    if (!a || !a->job || !a->job->no) return;
    CopyJob *j = a->job;
    vk_batch_wait(j->no);
    j->no = 0;
    if (__builtin_expect(!j->check || j->host == 2, 1)) return;
    for (int i = 0; i < j->nreg; i++) {
        uint64_t n = j->reg[i].hi - j->reg[i].lo;
        const uint8_t *got = (j->host ? a->cpu : a->map) + j->reg[i].off, *want = j->check + j->reg[i].off;
        CS.checked++;
        if (!memcmp(got, want, n)) continue;
        uint64_t k = 0;
        while (got[k] == want[k]) k++;
        if (CS.differ++ < 40)
            rt_log("vk_usnap: beside check: %#llx+%#llx differs from the bytes at the post from +%#llx on: written meanwhile, "
                   "or a poke", (unsigned long long)j->reg[i].lo, (unsigned long long)n, (unsigned long long)k);
    }
}

// The host bytes of the blocks deferred updates write (Reg.ub), where the arena keeps no full host copy: the snapshot's
// bytes with the kept updates over them, as the device copy has them (vk_usnap_overlay reads them).
static void side_fill(Arena *a, const Reg *reg, int nreg) {
    if (!a->side && !(a->side = malloc(a->size))) rt_fatal("vk_usnap: out of memory");
    for (int i = 0; i < nreg; i++)
        if (reg[i].ub) memcpy(a->side + reg[i].off, (const void *)(uintptr_t)reg[i].lo, reg[i].hi - reg[i].lo);
    ifl_patch(reg, nreg, a->side);
}

static void du_summary(double s) {
    if (!du_on()) return;
    rt_log("vk_usnap: deferred inline uniform updates per submission: %.1f (not deferred: %.1f outside the copies, %.1f no "
           "room), %.1f copies over them made for bindings and %.1f taken again, %.1f written in %.1f spans; blocks taken "
           "with in-flight updates laid over them %.1f; bindings with no copy under such updates %llu, GPU writes into "
           "their bytes %llu", DS.defers / s, DS.no_place / s, DS.no_room / s, DS.overlays / s, DS.kept / s,
           DS.flushed / s, DS.spans / s, DS.ub_based / s, (unsigned long long)DS.nobase, (unsigned long long)DS.conflicts);
    DS.defers = DS.no_place = DS.no_room = DS.overlays = DS.kept = DS.flushed = DS.spans = DS.ub_based = 0;
}

// DEBUG-USNAP-GPUW: REKARINA_USNAP_GPUW=1 leaves out of the snapshot every range the GPU has written at any time, =2 only
// logs such ranges. Pages written: vk_usnap_drop (record time), vk_gpu_written and global memory writes (fence).
#define GW_N (1u << 18)
static uint64_t gw_pages[GW_N];
static PlatMutex gw_lock = PLAT_MUTEX_INIT;
static volatile int gw_mode;
void vk_usnap_gpuw(uint64_t addr, uint64_t n) {
    if (!__atomic_load_n(&gw_mode, __ATOMIC_RELAXED) || !n) return;
    uint64_t p0 = addr >> 12, p1 = (addr + n - 1) >> 12;
    if (p1 - p0 > 16384) p1 = p0 + 16384;
    plat_mutex_lock(&gw_lock);
    for (uint64_t p = p0; p <= p1; p++) {
        uint32_t h = (uint32_t)((p * 0x9E3779B97F4A7C15ull) >> 46) & (GW_N - 1);
        for (uint32_t k = 0; k < GW_N; k++, h = (h + 1) & (GW_N - 1)) {
            if (gw_pages[h] == p + 1) break;
            if (!gw_pages[h]) { gw_pages[h] = p + 1; break; }
        }
    }
    plat_mutex_unlock(&gw_lock);
}
static int gw_hit(uint64_t lo, uint64_t hi) {
    int hit = 0;
    plat_mutex_lock(&gw_lock);
    for (uint64_t p = lo >> 12; p <= (hi - 1) >> 12 && !hit; p++) {
        uint32_t h = (uint32_t)((p * 0x9E3779B97F4A7C15ull) >> 46) & (GW_N - 1);
        for (uint32_t k = 0; k < GW_N && gw_pages[h]; k++, h = (h + 1) & (GW_N - 1))
            if (gw_pages[h] == p + 1) { hit = 1; break; }
    }
    plat_mutex_unlock(&gw_lock);
    return hit;
}

static void *grow(void *p, int *cap, size_t elem) {
    int n = *cap ? *cap * 2 : 1024;
    void *q = realloc(p, (size_t)n * elem);
    if (!q) rt_fatal("vk_usnap: out of memory");
    *cap = n;
    return q;
}

static Arena *arena_get(uint64_t need) {
    plat_mutex_lock(&free_lock);
    Arena **pp = &free_arenas, *a = NULL;
    for (; *pp; pp = &(*pp)->next)
        if ((*pp)->size >= need) {
            a = *pp, *pp = a->next;
            break;
        }
    plat_mutex_unlock(&free_lock);
    if (a) return a;
    a = calloc(1, sizeof *a);
    if (!a) rt_fatal("vk_usnap: out of memory");
    a->size = need < ARENA_MIN ? ARENA_MIN : (need + (1u << 20) - 1) & ~(uint64_t)((1u << 20) - 1);
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = a->size,
                             // transfer source: DLAA copies the camera block out (vk_dlaa.c mv_pass)
                             .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT};
    // Device-local through the BAR when the device has it (the GPU reads constants on every draw), else host memory.
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
                                  .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                                           VMA_ALLOCATION_CREATE_MAPPED_BIT | vk_mem_own_flag(),
                                  .priority = VK_PRIO_FRAME};
    VmaAllocationInfo info;
    VkResult res = vmaCreateBuffer(vk_ctx()->vma, &bi, &ai, &a->buf, &a->alloc, &info);
    if (res != VK_SUCCESS) {
        rt_log("vk_usnap: arena of %llu bytes failed (%d): this submission binds live memory",
               (unsigned long long)a->size, (int)res);
        free(a);
        return NULL;
    }
    a->map = info.pMappedData;
    VkMemoryPropertyFlags mf = 0;   // where VMA put it: under VRAM pressure AUTO_PREFER_DEVICE can fall back to host memory
    vmaGetAllocationMemoryProperties(vk_ctx()->vma, a->alloc, &mf);
    rt_log("vk_usnap: new arena of %.1f MiB in %s", a->size / 1048576.0,
           (mf & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) ? "device-local memory" : "host memory (uniform reads cross PCIe)");
    return a;
}

static void arena_done(void *arg) {   // completion thread: the GPU has read it
    Arena *a = arg;
    plat_mutex_lock(&free_lock);
    a->next = free_arenas, free_arenas = a;
    plat_mutex_unlock(&free_lock);
}

// DEBUG-USNAP-MASK: REKARINA_USNAP_SCHED=<tick0>:<ticks> with REKARINA_USNAP_RANGES=lo-hi,lo-hi,...: from tick0 on, each
// window of <ticks> game ticks snapshots only the bindings in the next range (the stage mask still applies)
// OoT: the fog's light injection (a compute pass) reads a uniform block of 0x3500 bytes, bound at two slots, that the
// game keeps in two buffers by frame and writes after the submission's snapshot is taken and before the console's GPU
// would read it, with no wait for the CPU between (every CPU wait of the frame is met before the copy: the game
// signals earlier). The copy then held an older state in some frames: the first dungeon's light shaft lost light for
// a frame and its smoothing showed it for eight (25-38 dips per 1000 frames; 0 with the compute blocks live; 197 when
// that block alone was copied, 2026-11-20). So that block is read where it is (USNAP_LIVE_SIZE: a compute-stage block
// of that size). Every compute block read live (the first form of this fix, REKARINA_USNAP_STAGES=0xffdf) mended the
// shaft as well but read every other compute block live too, though only this one was shown to need it; the others
// keep their copy as in 1.2.7. The graphics stages keep the snapshot too: their camera, jitter and shadow blocks are
// rewritten for the next frame and read live they shook the picture.
// REKARINA_USNAP_STAGES=<mask of stage slots> picks the stages copied (0xffdf: every compute block live);
// REKARINA_USNAP_LIVE_SIZE=0 copies the injection's block too (1.2.7's way).
#define USNAP_STAGES_DEFAULT 0xffff
#ifdef GAME_OOT
#define USNAP_LIVE_SIZE_DEFAULT "0x3500"
#else
#define USNAP_LIVE_SIZE_DEFAULT "0"
#endif
static uint64_t sched_lo, sched_hi = ~0ull;
static void sched_update(void) {
    static int read, nr, cur = -2;
    static uint64_t t0, w, rl[32], rh[32];
    if (!read) {
        read = 1;
        const char *e = cfg_get("REKARINA_USNAP_SCHED"), *r = cfg_get("REKARINA_USNAP_RANGES");
        if (e && r) {
            char *x;
            t0 = strtoull(e, &x, 0), w = *x == ':' ? strtoull(x + 1, NULL, 0) : 40;
            for (const char *p = r; *p && nr < 32;) {
                rl[nr] = strtoull(p, &x, 16);
                rh[nr] = *x == '-' ? strtoull(x + 1, &x, 16) : rl[nr];
                nr++;
                p = *x == ',' ? x + 1 : x;
                if (!*x) break;
            }
        }
    }
    if (!nr) return;
    uint64_t t = frame_step_ticks();
    int i = t < t0 ? -1 : (int)((t - t0) / (w ? w : 1));
    if (i >= nr) i = -1;
    if (i == cur) return;
    cur = i;
    sched_lo = i < 0 ? 0 : rl[i], sched_hi = i < 0 ? ~0ull : rh[i];
    rt_log("USNAPSCHED: config %d (%#llx..%#llx) from frame %llu tick %llu", i, (unsigned long long)sched_lo,
           (unsigned long long)sched_hi, (unsigned long long)__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED),
           (unsigned long long)t);
}

static _Thread_local uint64_t collect_turn = 1;   // this thread's collections, counted (collect_ubo)

// Appends the range a uniform bind names to col (ncol of ccol): U's own list, or a capture's (vk_usnap_capture).
static void collect_ubo(const p_bind_buf *b, Rng **col, int *ncol, int *ccol) {
    // DEBUG-USNAP-MASK: REKARINA_USNAP_STAGES=<mask of stage slots>, REKARINA_USNAP_LO/HI=<guest range> snapshotted
    static int64_t smask = -1;
    static uint64_t alo, ahi, live_size;
    if (smask < 0) {
        const char *e = cfg_get("REKARINA_USNAP_STAGES");
        smask = e ? strtoll(e, NULL, 0) : USNAP_STAGES_DEFAULT;
        e = cfg_get("REKARINA_USNAP_LIVE_SIZE"), live_size = strtoull(e ? e : USNAP_LIVE_SIZE_DEFAULT, NULL, 0);
        e = cfg_get("REKARINA_USNAP_LO"), alo = e ? strtoull(e, NULL, 0) : 0;
        e = cfg_get("REKARINA_USNAP_HI"), ahi = e ? strtoull(e, NULL, 0) : ~0ull;
    }
    int live = (b->stage & 15) == 5 && live_size && b->size == live_size;   // the injection's block
    static int live_told;
    if (live && live_told < 4 && __atomic_fetch_add(&live_told, 1, __ATOMIC_RELAXED) < 4)
        rt_log("vk_usnap: the compute block %#llx of %#llx bytes at c%d is read where it is (REKARINA_USNAP_LIVE_SIZE)",
               (unsigned long long)b->addr, (unsigned long long)b->size, (int)b->index);
    if (!(smask >> (b->stage & 15) & 1) || b->addr < alo || b->addr >= ahi || live ||
        (!(b->stage & 15) && (b->addr < sched_lo || b->addr >= sched_hi))) {
        return;
    }
    if (b->addr && b->size) {
        uint64_t n = b->size < MAX_RANGE ? b->size : MAX_RANGE;
        // the vertex stage's object and bone blocks: also the game's other copy on either side, which still
        // holds last frame's (vk_mvprev.c)
        uint64_t step = vk_mvprev_step(b->stage, b->index, b->size);
        // which neighbours lie in an imported pool, per block and vk_mem_gen: the same blocks are bound by
        // many draws, and two resolves for each binding were a quarter of the snapshot's time
        // per thread: a capture on the submitting thread collects beside the replay thread
        // turn: the collection that appended the block last; a block bound again adds nothing to the sort and the merge
        static _Thread_local struct { uint64_t addr, size, gen, step, turn; int ok; } nc[1024];
        uint32_t ci = (uint32_t)((b->addr ^ n << 48) * 0x9E3779B97F4A7C15ull >> 54);
        uint64_t gen = vk_mem_gen();
        int same = nc[ci].addr == b->addr && nc[ci].size == n && nc[ci].gen == gen && nc[ci].step == step;
        int known = step && same, ok = 0;
        if (same && nc[ci].turn == collect_turn) return;
        for (int k = step ? -1 : 0; k <= (step ? 1 : 0); k++) {
            uint64_t at = b->addr + (uint64_t)((int64_t)k * (int64_t)step);
            if (k < 0 && b->addr < step) continue;
            // a neighbour past its pool would make the whole merged region fail the pool check below, and
            // the bindings in it read live memory again
            VkMemSpan sp;
            uint64_t lo = at & ~(uint64_t)(ALIGN - 1);
            if (k && known) {
                if (!(nc[ci].ok >> (k + 1) & 1)) continue;
            } else if (k) {
                if (!vk_mem_resolve(lo, at + n - lo, &sp) || sp.alloc || !sp.pool || sp.avail < at + n - lo ||
                    (sp.cls != VK_MCLS_HOST_CACHED && sp.cls != VK_MCLS_HOST_UNC))
                    continue;
                ok |= 1 << (k + 1);
            }
            if (*ncol == *ccol) *col = grow(*col, ccol, sizeof **col), rt_heap_note("usnap col", *col, *ccol * sizeof **col);
            (*col)[(*ncol)++] = (Rng){at & ~(uint64_t)(ALIGN - 1), at + n};
        }
        if (!same) nc[ci].addr = b->addr, nc[ci].size = n, nc[ci].gen = gen, nc[ci].step = step, nc[ci].ok = ok;
        nc[ci].turn = collect_turn;
    }
}

static void collect(const op_hdr *h, int depth, Rng **col, int *ncol, int *ccol) {
    for (;;) {
        if (h->size < sizeof *h || (h->size & 7) || h->op >= OP_COUNT_)
            rt_fatal("vk_usnap: corrupt command record at %p: op %u size %u", (const void *)h, h->op, h->size);
        const void *a = nvn_op_payload(h);
        if (h->op == OP_END) return;
        if (h->op == OP_JUMP) {
            h = (const op_hdr *)(uintptr_t)((const p_jump *)a)->target;
            continue;
        }
        if (h->op == OP_CALL && depth < CALL_DEPTH) collect(nvn_op_first(((const p_jump *)a)->target), depth + 1, col, ncol, ccol);
        if (h->op == OP_BIND_UBO) collect_ubo(a, col, ncol, ccol);
        h = nvn_op_next(h);
    }
}

// The recording at handle, by the notes made with it when it has them.
static void collect_handle(uint64_t handle, Rng **col, int *ncol, int *ccol) {
    uint32_t n = 0;
    const uint32_t *note = nvn_recording_notes(handle, &n);
    if (!note) {
        collect(nvn_op_first(handle), 0, col, ncol, ccol);
        return;
    }
    for (uint32_t i = 0; i < n; i++) {
        if (i + 8 < n) __builtin_prefetch((const void *)(uintptr_t)(handle + NVN_NOTE_AT(note[i + 8])));
        if (NVN_NOTE_KIND(note[i]) == NVN_NOTE_UBO)
            collect_ubo((const void *)(uintptr_t)(handle + NVN_NOTE_AT(note[i]) + sizeof(op_hdr)), col, ncol, ccol);
    }
}

static int by_lo(const void *a, const void *b) {
    uint64_t x = ((const Rng *)a)->lo, y = ((const Rng *)b)->lo;
    return x < y ? -1 : x > y;
}
static int wr_by_lo(const void *a, const void *b) {
    uint64_t x = ((const Wrote *)a)->lo, y = ((const Wrote *)b)->lo;
    return x < y ? -1 : x > y;
}

// Sorts the collected ranges by lo. A town frame binds about 10,000 uniform ranges and qsort took half a millisecond
// of the copy's 0.96 ms on the game thread, so they go through an LSD radix sort on (lo - lowest) / ALIGN, three
// passes of 11 bits; qsort is left for a span that does not fit in 33 bits (2 TiB).
#define RADIX_BITS 11
static void sort_col(Rng *col, int n, int cap) {
    static _Thread_local Rng *tmp;
    static _Thread_local int ctmp;
    if (n <= 48) {   // most submissions: the counts of the passes below are 6,144 words whatever n is
        for (int i = 1; i < n; i++) {
            Rng r = col[i];
            int k = i;
            while (k && col[k - 1].lo > r.lo) col[k] = col[k - 1], k--;
            col[k] = r;
        }
        return;
    }
    uint64_t lo = UINT64_MAX, hi = 0;
    for (int i = 0; i < n; i++) {
        if (col[i].lo < lo) lo = col[i].lo;
        if (col[i].lo > hi) hi = col[i].lo;
    }
    if ((hi - lo) / ALIGN >> (3 * RADIX_BITS)) {
        qsort(col, (size_t)n, sizeof *col, by_lo);
        return;
    }
    if (ctmp < n) {
        free(tmp);
        ctmp = cap;
        if (!(tmp = malloc((size_t)ctmp * sizeof *tmp))) rt_fatal("vk_usnap: out of memory");
    }
    Rng *src = col, *dst = tmp;
    for (int pass = 0; pass < 3; pass++) {
        int shift = pass * RADIX_BITS, count[1 << RADIX_BITS] = {0};
        for (int i = 0; i < n; i++) count[(src[i].lo - lo) / ALIGN >> shift & ((1 << RADIX_BITS) - 1)]++;
        for (int k = 0, sum = 0; k < 1 << RADIX_BITS; k++) {
            int c = count[k];
            count[k] = sum, sum += c;
        }
        for (int i = 0; i < n; i++) dst[count[(src[i].lo - lo) / ALIGN >> shift & ((1 << RADIX_BITS) - 1)]++] = src[i];
        Rng *t = src;
        src = dst, dst = t;
    }
    if (src != col) memcpy(col, src, (size_t)n * sizeof *src);   // three passes end in tmp
}

// Keeps the GPU writes of submissions that are not done, merged into disjoint ranges sorted by lo (the terrain rewrites
// one block before every draw: hundreds of equal entries), each with the newest fence among its parts.
static void wr_prune(void) {
    uint64_t done = vk_sync_fence_done();
    int n = 0;
    for (int i = 0; i < U.nwr; i++)
        if (U.wr[i].fence > done) U.wr[n++] = U.wr[i];
    qsort(U.wr, (size_t)n, sizeof *U.wr, wr_by_lo);
    int m = 0;
    for (int i = 0; i < n; i++) {
        if (m && U.wr[i].lo <= U.wr[m - 1].hi) {
            if (U.wr[i].hi > U.wr[m - 1].hi) U.wr[m - 1].hi = U.wr[i].hi;
            if (U.wr[i].fence > U.wr[m - 1].fence) U.wr[m - 1].fence = U.wr[i].fence;
            U.wr[m - 1].ub &= U.wr[i].ub;
        } else {
            U.wr[m++] = U.wr[i];
        }
    }
    U.nwr = m;
}
// 0: no write in flight touches [lo, hi); 1: only deferred inline uniform updates do; 2: other writes do.
static int wr_hits(const Wrote *wr, int nwr, uint64_t lo, uint64_t hi) {   // pruned: disjoint, sorted
    int a = 0, b = nwr, hit = 0;
    while (a < b) {
        int k = (a + b) / 2;
        if (wr[k].hi <= lo) a = k + 1;
        else b = k;
    }
    for (; a < nwr && wr[a].lo < hi; a++) {
        if (!wr[a].ub) return 2;
        hit = 1;
    }
    return hit;
}

// ---- Copies taken on the submitting thread (vk_backend.c, the asynchronous replay with REKARINA_ASYNC_CAPTURE)
// The game's submit call takes a submission's uniform copies itself (vk_usnap_capture) while the replay thread may still
// record the submissions before it; the replay thread puts them in place when it starts that submission
// (vk_usnap_install). Two things then run beside each other: the capture reads the GPU writes in flight (U.wr), which
// the replay thread adds to as it records, so U.wr is shared under wr_lock; and the writes the replay thread records
// after a capture read U.wr would have left their ranges out of it, so every write also goes into a ring with a running
// number (wring, wseq), and the install drops the captured regions that the writes after its number touch, as the
// replay's own copy would have left them out (they read live memory, where the mirror holds the GPU's bytes).
#define WRING_N 65536u
static struct { uint64_t lo, hi; } wring[WRING_N];
static uint64_t wseq;
static PlatMutex wr_lock = PLAT_MUTEX_INIT;
int vk_replay_capture_early(void);   // vk_backend.c
static int wr_shared(void) {
    static int on = -1;
    if (on < 0) on = vk_replay_capture_early();
    return on;
}

// Records a GPU write of [addr, addr + n) for the snapshots of later submissions (U.fence: the submission recorded).
static void wr_add_k(uint64_t addr, uint64_t n, int ub) {
    int sh = wr_shared();
    if (sh) plat_mutex_lock(&wr_lock);
    if (U.nwr == U.cwr) U.wr = grow(U.wr, &U.cwr, sizeof *U.wr), rt_heap_note("usnap wr", U.wr, U.cwr * sizeof *U.wr);
    U.wr[U.nwr++] = (Wrote){addr, addr + n, U.fence, ub};
    if (sh) {
        wring[wseq % WRING_N].lo = addr, wring[wseq % WRING_N].hi = addr + n;
        wseq++;
        plat_mutex_unlock(&wr_lock);
    }
}

static void wr_add(uint64_t addr, uint64_t n) { wr_add_k(addr, n, 0); }

// The GPU writes in flight, pruned and merged (wr_prune), for one merge pass; seq: the writes recorded up to that view.
// Shared, a copy in a buffer of the calling thread's, since the other thread prunes U.wr again after the lock.
static const Wrote *wr_view(int *n, uint64_t *seq) {
    if (!wr_shared()) {
        wr_prune();
        *n = U.nwr;
        if (seq) *seq = 0;
        return U.wr;
    }
    static _Thread_local Wrote *wv;
    static _Thread_local int cwv;
    plat_mutex_lock(&wr_lock);
    wr_prune();
    if (cwv < U.nwr) {
        int c = U.nwr < 1024 ? 1024 : U.nwr * 2;
        free(wv);
        if (!(wv = malloc(sizeof *wv * (size_t)c))) rt_fatal("vk_usnap: out of memory");
        cwv = c;
    }
    if (U.nwr) memcpy(wv, U.wr, sizeof *wv * (size_t)U.nwr);
    *n = U.nwr;
    if (seq) *seq = wseq;
    plat_mutex_unlock(&wr_lock);
    return wv;
}

static void take(uint64_t t0);
static int first_above(uint64_t a);
static void capture_summary(void);

static void summary(void) {
    if (U.subs + U.off_subs < 3600) return;
    double s = U.subs ? (double)U.subs : 1.0;
    rt_log("vk_usnap: %llu submissions with a snapshot, %llu without; per submission %.0f ranges, %.1f KiB copied in "
           "%.3f ms, %.0f uniform bindings from the copy, %.1f dropped by GPU writes, %.1f left out (GPU writes in "
           "flight), %.1f refused (not an imported pool); %llu taken again after a wait for the CPU; %llu taken at the "
           "submit call, %.1f of their regions dropped for GPU writes recorded after it; ms per submission: the "
           "command walk %.3f, the merge %.3f, the copies %.3f + %.3f into device memory",
           (unsigned long long)U.subs, (unsigned long long)U.off_subs, U.regions / s, U.bytes / s / 1024.0,
           U.copy_ns / s / 1e6, U.hits / s, U.drops / s, U.inflight / s, U.refused / s, (unsigned long long)U.resnaps,
           (unsigned long long)U.captured, U.late_drops / (U.captured ? (double)U.captured : 1.0),
           U.walk_ns / s / 1e6, U.merge_ns / s / 1e6, U.mcopy_ns / s / 1e6, U.dcopy_ns / s / 1e6);
    du_summary(s);
    capture_summary();
    if (CS.posts) {
        uint64_t waits, ns;
        vk_batch_stats(&waits, &ns);
        rt_log("vk_usnap: %.1f %% of the snapshots copied beside the recording; %llu waits for work beside it found it "
               "unfinished, %.3f ms a snapshot; ranges checked %llu, not as at the post %llu", 100.0 * (double)CS.posts / s,
               (unsigned long long)waits, (double)ns / s / 1e6, (unsigned long long)CS.checked, (unsigned long long)CS.differ);
        CS.posts = 0;
    }
    U.subs = U.off_subs = U.regions = U.bytes = U.copy_ns = U.hits = U.drops = U.inflight = U.refused = U.resnaps = 0;
    U.walk_ns = U.merge_ns = U.mcopy_ns = U.dcopy_ns = 0;
    U.captured = U.late_drops = 0;
}

void vk_usnap_begin(const uint64_t *handles, int n, uint64_t fence) {
    du_begin();
    if (!U.mode) U.mode = rt_knob("UBO_SNAPSHOT", "1") + 1;   // stored +1: 0 is "not read yet"
    static int gw_read;   // DEBUG-USNAP-GPUW
    if (!gw_read) gw_read = 1, __atomic_store_n(&gw_mode, rt_knob("USNAP_GPUW", "0"), __ATOMIC_RELAXED);
    U.on = 0, U.fence = fence, U.gen++;
    summary();
    if (!RT_KNOB_ON(U.mode - 1)) {
        U.off_subs++;
        return;
    }
    uint64_t t0 = kern_now_ns();
    sched_update();   // DEBUG-USNAP-MASK
    U.ncol = 0;
    collect_turn++;
    for (int i = 0; i < n; i++)
        if (handles[i]) collect_handle(handles[i], &U.col, &U.ncol, &U.ccol);
    U.walk_ns += kern_now_ns() - t0;
    take(t0);
}

// A snapshot being made: its regions (merged, checked, sorted by lo) and the arena that holds their bytes.
typedef struct { Reg *reg; int nreg, creg, on, two; Arena *arena; uint64_t total, refused, inflight, merge_ns, mcopy_ns, dcopy_ns; } Snap;

// The collected ranges col (ncol of ccol) merged, checked against the GPU writes in flight wr (nwr) and copied into a
// new arena: s->on when it worked.
static void snap_make(Snap *s, Rng *col, int ncol, int ccol, const Wrote *wr, int nwr) {
    uint64_t m0 = kern_now_ns();
    sort_col(col, ncol, ccol);
    // merge, keeping only what lies wholly in one imported pool and no GPU write in flight touches
    s->nreg = 0;
    uint64_t total = 0;
    for (int i = 0; i < ncol;) {
        uint64_t lo = col[i].lo, hi = col[i].hi;
        for (i++; i < ncol && col[i].lo <= hi; i++)
            if (col[i].hi > hi) hi = col[i].hi;
        VkMemSpan sp;
        if (!vk_mem_resolve(lo, hi - lo, &sp) || sp.alloc || !sp.pool || sp.avail < hi - lo ||
            (sp.cls != VK_MCLS_HOST_CACHED && sp.cls != VK_MCLS_HOST_UNC)) {
            s->refused++;
            continue;
        }
        int wh = wr_hits(wr, nwr, lo, hi);
        if (wh == 2) {
            s->inflight++;
            continue;
        }
        if (wh) DS.ub_based++;   // its deferred updates in flight are laid over it below (ifl_patch)
        if (gw_mode && gw_hit(lo, hi)) {   // DEBUG-USNAP-GPUW
            static uint64_t seen[256];
            static int nseen;
            int k = 0;
            while (k < nseen && seen[k] != lo) k++;
            if (k == nseen && nseen < 256) {
                seen[nseen++] = lo;
                rt_log("USNAPGW: snapshot region %#llx..%#llx overlaps pages the GPU wrote%s", (unsigned long long)lo,
                       (unsigned long long)hi, gw_mode == 1 ? ": left out" : "");
            }
            if (gw_mode == 1) continue;
        }
        if (s->nreg == s->creg) s->reg = grow(s->reg, &s->creg, sizeof *s->reg), rt_heap_note("usnap reg", s->reg, s->creg * sizeof *s->reg);
        s->reg[s->nreg++] = (Reg){lo, hi, total, 0};
        s->reg[s->nreg - 1].ub = wh == 1;   // a block inline updates write: on the host too (Arena.side)
        total += (hi - lo + ALIGN - 1) & ~(uint64_t)(ALIGN - 1);
    }
    uint64_t m1 = kern_now_ns();
    s->merge_ns = m1 - m0;
    if (!s->nreg) return;
    if (!(s->arena = arena_get(total))) return;
    s->total = total;
    uint8_t *dst = s->arena->map;
    // a host copy too where the replay reads the copies on the CPU: DLSS's camera, and the asynchronous replay's
    // storage pointers (vk_exec_draw.c ubo_ptr), each draw's an uncached read across the bus otherwise
    if (vk_dlaa_available() || vk_replay_async()) {
        if (!s->arena->cpu && !(s->arena->cpu = malloc(s->arena->size))) rt_fatal("vk_usnap: out of memory");
        dst = s->arena->cpu;
    }
    if (!s->two && copy_post(s->arena, s->reg, s->nreg, total, dst != s->arena->map)) {
        if (dst == s->arena->map && du_on()) side_fill(s->arena, s->reg, s->nreg);
        s->mcopy_ns = kern_now_ns() - m1, s->on = 1;
        return;
    }
    regs_copy(dst, s->reg, s->nreg);
    ifl_patch(s->reg, s->nreg, dst);
    uint64_t m2 = kern_now_ns();
    if (dst != s->arena->map && s->two) s->two = 2;   // the replay thread writes the device copy (vk_usnap_install)
    else if (dst != s->arena->map) memcpy(s->arena->map, dst, total);   // one sequential write into the device copy
    else if (du_on()) side_fill(s->arena, s->reg, s->nreg);
    s->mcopy_ns = m2 - m1, s->dcopy_ns = kern_now_ns() - m2;
    vmaFlushAllocation(vk_ctx()->vma, s->arena->alloc, 0, total);   // a no-op on coherent memory
    s->on = 1;
}

// The collected ranges merged, checked and copied into a new arena (U.on when it worked).
static void take(uint64_t t0) {
    int nwr;
    const Wrote *wr = wr_view(&nwr, NULL);
    Snap s = {.reg = U.reg, .creg = U.creg};
    snap_make(&s, U.col, U.ncol, U.ccol, wr, nwr);
    U.reg = s.reg, U.creg = s.creg, U.nreg = s.nreg;
    U.refused += s.refused, U.inflight += s.inflight;
    U.merge_ns += s.merge_ns, U.mcopy_ns += s.mcopy_ns, U.dcopy_ns += s.dcopy_ns;
    if (!s.on) return;
    U.arena = s.arena, U.on = 1;
    U.subs++, U.regions += (uint64_t)U.nreg, U.bytes += s.total, U.copy_ns += kern_now_ns() - t0;
}

// The submitting thread's copy of a submission's uniform ranges (top of "Copies taken on the submitting thread"); the
// replay thread hands it to vk_usnap_install at the submission's start, or to vk_usnap_capture_free.
// no: its number on the capture thread (below), 0 when the submitting thread took it itself
typedef struct { uint64_t lo, hi, sum; } CapSum;
typedef struct UsnapCap { Snap s; uint64_t seq, ns, walk_ns, no; int off; CapSum *sum; int nsum; uint64_t at, end; } UsnapCap;

static void capture_run(UsnapCap *c, const uint64_t *handles, int n) {
    uint64_t t0 = kern_now_ns();
    static _Thread_local Rng *col;
    static _Thread_local int ccol;
    int ncol = 0;
    collect_turn++;
    for (int i = 0; i < n; i++)
        if (handles[i]) collect_handle(handles[i], &col, &ncol, &ccol);
    c->walk_ns = kern_now_ns() - t0;
    int nwr;
    const Wrote *wr = wr_view(&nwr, &c->seq);
    c->s.two = 1;
    snap_make(&c->s, col, ncol, ccol, wr, nwr);
    c->ns = kern_now_ns() - t0;
}

// REKARINA_CAPTURE_THREAD (1 on, the default; 0 off; ab: by turns): the copies of a frame's one large submission (1.2 of its
// 1.5 MiB of recordings, right before the present) are taken on a thread of their own, beside the game's. Taking them
// was 0.9 ms of the submit call on a Ryzen 7 9700X, and the handshake before it 1.6 ms on a Steam Deck, in every frame
// and all of it on the way the frame waits for: the game's next frame begins after this call. On the console the call
// returns at once and the GPU reads the blocks over the milliseconds after it, so the game keeps them until it knows
// the GPU is done with them. It learns that from fences and events, which the replay signals after it has recorded the
// submission, and that begins with the finished copies (vk_usnap_install). The small submissions' copies stay the
// submitting thread's: the game writes their blocks anew within the frame, and they take 0.05 ms each. The next
// submission waits for the copies of the one before, so the thread never falls a frame behind. A few blocks are written
// anew right after the call all the same (REKARINA_CAPTURE_THREAD_CHECK: 73 of 2.1 million ranges at the Market, all but six
// of them one 64 KiB block the game goes on filling). The console's GPU reads later still and finds them the same way.
#define CAP_FAR_NOTES 1500u
static struct { PlatMutex lk; PlatCond go, done; UsnapCap *c; uint64_t *h; int n; uint64_t posted, finished; int up;
                uint64_t late_n, late_ns; } CT;
static void capture_main(void *arg) {
    (void)arg;
    for (;;) {
        plat_mutex_lock(&CT.lk);
        while (CT.posted == CT.finished) plat_cond_wait(&CT.go, &CT.lk);
        UsnapCap *c = CT.c;
        uint64_t *h = CT.h;
        int n = CT.n;
        plat_mutex_unlock(&CT.lk);
        capture_run(c, h, n);
        c->end = kern_now_ns();
        free(h);
        plat_mutex_lock(&CT.lk);
        __atomic_store_n(&CT.finished, CT.finished + 1, __ATOMIC_RELEASE);
        plat_mutex_unlock(&CT.lk);
        plat_cond_broadcast(&CT.done);
    }
}
static void capture_join(uint64_t no) {
    if (__atomic_load_n(&CT.finished, __ATOMIC_ACQUIRE) >= no) return;
    uint64_t t0 = kern_now_ns();
    plat_mutex_lock(&CT.lk);
    while (CT.finished < no) plat_cond_wait(&CT.done, &CT.lk);
    plat_mutex_unlock(&CT.lk);
    __atomic_fetch_add(&CT.late_n, 1, __ATOMIC_RELAXED), __atomic_fetch_add(&CT.late_ns, kern_now_ns() - t0, __ATOMIC_RELAXED);
}
static void capture_summary(void) {
    static uint64_t seen;
    uint64_t p = __atomic_load_n(&CT.finished, __ATOMIC_RELAXED);
    if (p == seen) return;
    uint64_t n = __atomic_exchange_n(&CT.late_n, 0, __ATOMIC_RELAXED), ns = __atomic_exchange_n(&CT.late_ns, 0, __ATOMIC_RELAXED);
    rt_log("vk_usnap: the capture thread: %llu submissions; %llu times the next one or the replay waited for it, %.3f ms each",
           (unsigned long long)(p - seen), (unsigned long long)n, n ? ns / 1e6 / (double)n : 0.);
    seen = p;
}
// REKARINA_CAPTURE_THREAD_CHECK=1: the blocks' bytes are summed at the submit call too, and a copy that came out with other
// bytes is counted: the game wrote the block between its submit call and the copy.
static uint64_t cap_sum(const uint8_t *p, uint64_t n) {
    uint64_t h = n;
    for (uint64_t v; n >= 8; p += 8, n -= 8) memcpy(&v, p, 8), h = (h ^ v) * 0x9E3779B97F4A7C15ull, h ^= h >> 29;
    for (; n; n--) h = (h ^ *p++) * 0x100000001B3ull;
    return h;
}
static void cap_sums(UsnapCap *c, const uint64_t *handles, int n) {
    static Rng *col;   // under the front end's submit lock
    static int ccol;
    int ncol = 0;
    collect_turn++;
    for (int i = 0; i < n; i++)
        if (handles[i]) collect_handle(handles[i], &col, &ncol, &ccol);
    sort_col(col, ncol, ccol);
    if (!ncol || !(c->sum = malloc(sizeof *c->sum * (size_t)ncol))) return;
    for (int i = 0; i < ncol;) {
        uint64_t lo = col[i].lo, hi = col[i].hi;
        for (i++; i < ncol && col[i].lo <= hi; i++)
            if (col[i].hi > hi) hi = col[i].hi;
        VkMemSpan sp;
        if (!vk_mem_resolve(lo, hi - lo, &sp) || sp.alloc || !sp.pool || sp.avail < hi - lo) continue;
        c->sum[c->nsum++] = (CapSum){lo, hi, cap_sum((const uint8_t *)(uintptr_t)lo, hi - lo)};
    }
}
static void cap_compare(UsnapCap *c) {
    static uint64_t subs, regs, bad, said;
    uint64_t n0 = regs, b0 = bad, lo = 0, hi = 0, off = 0, diff = 0;
    for (int i = 0, k = 0; c->s.on && c->s.arena->cpu && i < c->s.nreg; i++) {
        const Reg *r = &c->s.reg[i];
        while (k < c->nsum && c->sum[k].lo < r->lo) k++;
        if (k == c->nsum || c->sum[k].lo != r->lo || c->sum[k].hi != r->hi) continue;
        regs++;
        const uint8_t *p = c->s.arena->cpu + r->off;
        if (cap_sum(p, r->hi - r->lo) == c->sum[k].sum) continue;
        if (bad++ == b0) lo = r->lo, hi = r->hi;
    }
    if (bad > b0 && said < 400) {
        const uint8_t *q = (const uint8_t *)(uintptr_t)lo;   // live now: more of it may have changed since
        for (int i = 0; i < c->s.nreg; i++)
            if (c->s.reg[i].lo == lo)
                for (uint64_t a = 0; a < hi - lo; a++)
                    if (q[a] != c->s.arena->cpu[c->s.reg[i].off + a] && !diff++) off = a;
        said++, rt_log("vk_usnap: submission %llu: the game wrote %llu of %llu ranges between its submit call and the capture "
                       "thread's copy, which ended %.3f ms after it; the first %#llx..%#llx, where %llu bytes from %#llx on are "
                       "others again now", (unsigned long long)c->no, (unsigned long long)(bad - b0),
                       (unsigned long long)(regs - n0), (c->end - c->at) / 1e6, (unsigned long long)lo, (unsigned long long)hi,
                       (unsigned long long)diff, (unsigned long long)off);
    }
    if (++subs % 600 == 0)
        rt_log("vk_usnap: the capture thread's check: %llu submissions, %llu ranges, %llu with other bytes than at the submit call",
               (unsigned long long)subs, (unsigned long long)regs, (unsigned long long)bad);
    free(c->sum), c->sum = NULL;
}
// 1: the capture thread has taken c over.
static int capture_far(UsnapCap *c, const uint64_t *handles, int n) {
    static int mode = -1;
    if (mode < 0) {
        mode = rt_knob("CAPTURE_THREAD", "1");
        if (mode && !(CT.up = plat_thread_spawn(capture_main, NULL, "vk capture", 0))) mode = 0;
        rt_log("vk_usnap: the copies of a frame's large submission are taken %s (REKARINA_CAPTURE_THREAD=%d)",
               mode ? "on a thread of their own" : "by the submitting thread", mode);
    }
    if (!RT_KNOB_ON(mode)) return 0;
    uint64_t notes = 0;
    for (int i = 0; i < n; i++) {
        uint32_t k = 0;
        if (handles[i] && !nvn_recording_notes(handles[i], &k)) return 0;
        notes += k;
    }
    if (notes < CAP_FAR_NOTES) return 0;
    uint64_t *h = malloc(sizeof *h * (size_t)n);
    if (!h) rt_fatal("vk_usnap: out of memory");
    memcpy(h, handles, sizeof *h * (size_t)n);
    static int check = -1;
    if (check < 0) check = rt_knob("CAPTURE_THREAD_CHECK", "0");
    if (check) cap_sums(c, handles, n), c->at = kern_now_ns();
    plat_mutex_lock(&CT.lk);
    CT.c = c, CT.h = h, CT.n = n;
    c->no = ++CT.posted;
    plat_mutex_unlock(&CT.lk);
    plat_cond_signal(&CT.go);
    return 1;
}

void *vk_usnap_capture(const uint64_t *handles, int n) {   // under the front end's submit lock
    if (CT.up) capture_join(CT.posted);
    UsnapCap *c = calloc(1, sizeof *c);
    if (!c) rt_fatal("vk_usnap: out of memory");
    static int mode = -1;
    if (mode < 0) mode = rt_knob("UBO_SNAPSHOT", "1");
    if (mode != 1) {   // off (or the A/B mode, which alternates on the replay thread): bindings read live memory
        c->off = 1;
        return c;
    }
    if (!capture_far(c, handles, n)) capture_run(c, handles, n);
    return c;
}

// The replay thread, where vk_exec_record would take the copies (vk_usnap_begin): the capture becomes this submission's
// snapshot, less the regions that GPU writes recorded since the capture touch.
void vk_usnap_install(void *cap, uint64_t fence) {
    UsnapCap *c = cap;
    capture_join(c->no);
    if (c->sum) cap_compare(c);
    if (!U.mode) U.mode = rt_knob("UBO_SNAPSHOT", "1") + 1;
    U.on = 0, U.fence = fence, U.gen++;
    summary();
    U.refused += c->s.refused, U.inflight += c->s.inflight;
    if (!c->s.on) {
        if (c->off) U.off_subs++;
        if (c->s.arena) vk_completion_add(fence, arena_done, c->s.arena);
        free(c->s.reg), free(c);
        return;
    }
    if (U.creg < c->s.nreg) {   // U's own array, as take() keeps it
        while (U.creg < c->s.nreg) U.reg = grow(U.reg, &U.creg, sizeof *U.reg);
        rt_heap_note("usnap reg", U.reg, U.creg * sizeof *U.reg);
    }
    memcpy(U.reg, c->s.reg, sizeof *U.reg * (size_t)c->s.nreg);
    U.nreg = c->s.nreg;
    free(c->s.reg);
    U.arena = c->s.arena, U.on = 1;
    if (c->s.two == 2) {   // the second copy, 570 KiB five times a frame: not on the thread the game's frame waits for
        uint64_t t0 = kern_now_ns();
        if (!copy_post(U.arena, U.reg, U.nreg, c->s.total, 2)) {
            memcpy(U.arena->map, U.arena->cpu, c->s.total);
            vmaFlushAllocation(vk_ctx()->vma, U.arena->alloc, 0, c->s.total);
        }
        c->s.dcopy_ns = kern_now_ns() - t0;
    }
    uint64_t late = 0;
    plat_mutex_lock(&wr_lock);
    if (wseq - c->seq > WRING_N) {   // more writes than the ring keeps: every region reads live memory
        for (int i = 0; i < U.nreg; i++) U.reg[i].dropped |= 1;
        late = (uint64_t)U.nreg;
    } else {
        for (uint64_t q = c->seq; q < wseq; q++) {
            uint64_t lo = wring[q % WRING_N].lo, hi = wring[q % WRING_N].hi;
            for (int i = first_above(lo); i < U.nreg && U.reg[i].lo < hi; i++)
                if (!(U.reg[i].dropped & 1)) U.reg[i].dropped |= 1, late++;
        }
    }
    plat_mutex_unlock(&wr_lock);
    U.drops += late, U.late_drops += late;
    U.walk_ns += c->walk_ns, U.merge_ns += c->s.merge_ns, U.mcopy_ns += c->s.mcopy_ns, U.dcopy_ns += c->s.dcopy_ns;
    U.subs++, U.captured++, U.regions += (uint64_t)U.nreg, U.bytes += c->s.total, U.copy_ns += c->ns;
    free(c);
}

// A capture no recording took (its submission recorded nothing): the arena goes back once fence is done.
void vk_usnap_capture_free(void *cap, uint64_t fence) {
    UsnapCap *c = cap;
    if (!c) return;
    capture_join(c->no);
    free(c->sum);
    if (c->s.arena) vk_completion_add(fence, arena_done, c->s.arena);
    free(c->s.reg), free(c);
}

// A wait in the command stream for the CPU (OP_WAIT_EVENT) has been satisfied: the commands after it read the uniform
// blocks as the CPU left them by then, as the console's GPU, which stopped there, reads them. The ranges bound from
// `from` to the end of its recording and in the recordings `rest` are copied again into a new arena; the draws
// recorded before keep the old one, which goes back at the fence with it.
void vk_usnap_resnap(const void *from, const uint64_t *rest, int nrest) {
    if (!U.on) return;   // no snapshot in this submission: its bindings read memory as it is
    uint64_t t0 = kern_now_ns();
    if (U.arena) U.arena->next = U.retired, U.retired = U.arena, U.arena = NULL;
    U.on = 0, U.gen++;
    U.ncol = 0;
    collect_turn++;   // the blocks the submission's first part bound are copied again too
    collect(from, 0, &U.col, &U.ncol, &U.ccol);
    for (int i = 0; i < nrest; i++)
        if (rest[i]) collect(nvn_op_first(rest[i]), 0, &U.col, &U.ncol, &U.ccol);
    U.resnaps++;
    take(t0);
}

// A submission held at a wait for another queue (vk_exec.c "Queues interleaved") reads the uniform blocks as of its own
// submit, as the rest of it would have: its snapshot is taken out of U here and goes in and out of U around each stretch
// of the rest (the game rewrites these blocks for the next frame meanwhile; read live, the culling of a held compute
// queue used the next frame's block, and every second frame's mesh lists were wrong). A GPU write of the rest also drops
// the copies of the submission it is recorded in (U.other).
typedef struct UsnapHeld { Arena *arena; Reg *reg; int nreg, creg, on; } UsnapHeld;
static UsnapHeld *U_other;

void *vk_usnap_hold(void) {
    UsnapHeld *h = calloc(1, sizeof *h);
    if (!h) rt_fatal("vk_usnap: out of memory");
    arena_close(U.arena);
    for (Arena *a = U.retired; a; a = a->next) arena_close(a);
    h->arena = U.arena, h->on = U.on, h->nreg = U.nreg, h->creg = U.nreg;
    if (U.on && U.nreg) {
        if (!(h->reg = malloc(sizeof *h->reg * (size_t)U.nreg))) rt_fatal("vk_usnap: out of memory");
        memcpy(h->reg, U.reg, sizeof *h->reg * (size_t)U.nreg);
    }
    U.arena = NULL, U.on = 0, U.gen++;   // the parts recorded so far keep it: it goes back at the rest's last fence
    return h;
}

// The exchange is made under vk_par_lock: vk_exec.c held_resume does not wait for the chunks of a draw stretch, and a
// chunk drops regions of U under that lock (vk_usnap_drop, for a binding its draw writes). Without it a drop could pair
// one snapshot's region array with the other's count and the enter's U_other, and write past the end of the held copy
// (malloc'd to its exact count in vk_usnap_hold): a broken heap.
extern PlatMutex vk_par_lock;   // vk_exec.c
static int held_lock(void) {   // REKARINA_USNAP_HELD_LOCK=0: no lock and an immediate free, as before (a test switch)
    static int on = -1;
    if (on < 0) on = rt_knob("USNAP_HELD_LOCK", "1") != 0;
    return on;
}
static void held_exchange(UsnapHeld *h, UsnapHeld *other) {
    int lk = held_lock();
    if (lk) plat_mutex_lock(&vk_par_lock);
    Arena *a = U.arena; Reg *r = U.reg; int n = U.nreg, c = U.creg, on = U.on;
    U.arena = h->arena, U.reg = h->reg, U.nreg = h->nreg, U.creg = h->creg, U.on = h->on;
    h->arena = a, h->reg = r, h->nreg = n, h->creg = c, h->on = on;
    U.gen++;
    U_other = other;
    if (lk) plat_mutex_unlock(&vk_par_lock);
}
void vk_usnap_held_enter(void *held) { held_exchange(held, held); }   // now U is the held one's, held the running one's
void vk_usnap_held_leave(void *held) { held_exchange(held, NULL); }

void vk_usnap_held_done(void *held, uint64_t fence) {
    UsnapHeld *h = held;
    if (h->arena) vk_completion_add(fence, arena_done, h->arena);
    // the chunks of the rest's last stretch may still read these regions through their view (vk_usnap_par_view): freed
    // once the GPU is past the submission being recorded, after every chunk of it
    if (held_lock()) vk_defer_free(h->reg), vk_defer_free(h);
    else free(h->reg), free(h);
}

void vk_usnap_end(uint64_t fence) {
    arena_close(U.arena);
    for (Arena *a = U.retired; a; a = a->next) arena_close(a);
    if (U.arena) vk_completion_add(fence, arena_done, U.arena), U.arena = NULL;
    for (Arena *a = U.retired, *next; a; a = next) next = a->next, vk_completion_add(fence, arena_done, a);
    U.retired = NULL;
    U.on = 0, U.gen++;
}

// First region whose end is above a.
// The first region of reg[0..n) (sorted, apart) that ends above a.
static int first_above_in(const Reg *reg, int n, uint64_t a) {
    int lo = 0, hi = n;
    while (lo < hi) {
        int m = (lo + hi) / 2;
        if (reg[m].hi <= a) lo = m + 1;
        else hi = m;
    }
    return lo;
}
static int first_above(uint64_t a) { return first_above_in(U.reg, U.nreg, a); }

// The snapshot of the submission whose draw stretches are recorded in chunks (vk_exec.c), as the chunk threads read
// it: taken by the replay thread before the chunks go out (vk_usnap_par_view) and left alone until they are waited for.
// U itself changes places with a held rest's snapshot while a chunk may still be recorded (vk_usnap_held_enter); the
// arena and the regions the view names stay the running submission's. A region dropped meanwhile is seen dropped.
static struct { Arena *arena; Reg *reg; int nreg, on; uint64_t gen; } PV;
void vk_usnap_par_view(void) {
    if (PV.arena == U.arena && PV.reg == U.reg && PV.nreg == U.nreg && PV.on == U.on) return;
    PV.arena = U.arena, PV.reg = U.reg, PV.nreg = U.nreg, PV.on = U.on, PV.gen++;
}

// The update serial a chunk's lookups count drops up to (vk_usnap_view_limit): set from its stretch's handout, so the
// inline uniform updates the replay thread records meanwhile (it no longer waits for the chunks at one) do not take
// the copy from draws that come before them.
static _Thread_local uint32_t view_useq = UINT32_MAX;
uint32_t vk_usnap_update_serial(void) { return U.useq; }
void vk_usnap_view_limit(uint32_t useq) { view_useq = useq; }

// The deferred updates the calling thread sees: a chunk those before its stretch, the replay thread all of the running
// submission's (none in a held submission's rest, which reads its own snapshot).
static uint32_t du_visible(void) {
    extern _Thread_local int vk_par_worker;   // vk_exec.c
    return vk_par_worker ? du_lim : U_other ? 0 : UINT32_MAX;
}

// The last of them over [addr, addr+n), as a running number + 1; 0: none.
static uint32_t du_last(uint64_t addr, uint64_t n) {
    uint32_t cur = ifl_cur, tail = __atomic_load_n(&ifl_tail, __ATOMIC_ACQUIRE);
    if (cur == tail || addr >= __atomic_load_n(&du_hi, __ATOMIC_RELAXED) || addr + n <= __atomic_load_n(&du_lo, __ATOMIC_RELAXED))
        return 0;
    uint32_t lim = du_visible(), last = 0;
    for (uint32_t k = cur; k != tail; k++) {
        const Ifl *e = &IFL[k % IFL_N];
        if (e->dseq > lim) break;
        if (e->def && e->lo < addr + n && addr < e->hi) last = k + 1;
    }
    return last;
}

int vk_usnap_defer(uint64_t addr, uint64_t n, const void *data) {
    if (!du_on() || !U.mode || !U.on || U_other || !n || n > 65536) return 0;
    int i = first_above(addr);
    if (i >= U.nreg || U.reg[i].lo > addr || addr + n > U.reg[i].hi || U.reg[i].dropped || !U.arena ||
        (!U.arena->cpu && !U.reg[i].ub)) {   // (a block written first now: on the host from the next submission)
        DS.no_place++;
        return 0;
    }
    if (!ifl_append(addr, n, data, 1)) return 0;
    vk_usnap_gpuw(addr, n);   // DEBUG-USNAP-GPUW
    wr_add_k(addr, n, 1);     // in flight for the snapshots after it (ifl_patch)
    U.gen++;                  // bindings over it are made again (vk_exec_draw.c bind_sig)
    DS.defers++;
    return 1;
}

uint32_t vk_usnap_du_serial(void) { return U_other ? 0 : __atomic_load_n(&du_seq, __ATOMIC_ACQUIRE); }
void vk_usnap_du_limit(uint32_t dseq) { du_lim = dseq; }
int vk_usnap_du_pending(void) { return du_npend != 0; }

int vk_usnap_overlay(uint64_t addr, uint64_t n, uint8_t *(*alloc)(void *ctx, uint64_t n, VkBuffer *b, VkDeviceSize *o),
                     void *ctx, VkDescriptorBufferInfo *out) {
    extern _Thread_local int vk_par_worker;   // vk_exec.c
    uint32_t last = n ? du_last(addr, n) : 0;
    if (!last) return 0;
    // the region holding the range, as find_view or vk_usnap_find would take it
    const Reg *reg = vk_par_worker ? PV.reg : U.reg;
    int nreg = vk_par_worker ? PV.nreg : U.nreg, on = vk_par_worker ? PV.on : U.on;
    Arena *ar = vk_par_worker ? PV.arena : U.arena;
    int a = 0, b = nreg;
    while (a < b) {
        int m = (a + b) / 2;
        if (reg[m].hi <= addr) a = m + 1;
        else b = m;
    }
    const Reg *r = on && a < nreg ? &reg[a] : NULL;
    int dropped = r ? __atomic_load_n(&r->dropped, __ATOMIC_ACQUIRE) : 1;
    const uint8_t *base = !r || !ar ? NULL : ar->cpu ? ar->cpu : r->ub ? ar->side : NULL;
    if (!base || addr < r->lo || addr + n > r->hi || (dropped & 1) ||
        ((dropped & 2) && (!vk_par_worker || r->useq <= view_useq))) {
        uint64_t k = __atomic_add_fetch(&DS.nobase, 1, __ATOMIC_RELAXED);
        if (k == 1)
            rt_log("vk_usnap: a uniform binding at %#llx (%llu bytes) reads deferred inline updates and has no copy to lay "
                   "them over: it reads the buffer, without them", (unsigned long long)addr, (unsigned long long)n);
        return -1;
    }
    // the copy made last for the same range and updates (the bindings of a block between two of its updates)
    static _Thread_local struct { uint64_t addr, n; uint32_t last, cur; const Arena *ar; VkDescriptorBufferInfo bi; } oc[8];
    typeof(oc[0]) *c = &oc[(addr >> 8 ^ last) & 7];
    if (c->addr == addr && c->n == n && c->last == last && c->cur == ifl_cur && c->ar == ar) {
        *out = c->bi;
        __atomic_add_fetch(&DS.kept, 1, __ATOMIC_RELAXED);
        return 1;
    }
    VkBuffer buf;
    VkDeviceSize off;
    arena_ready(ar);
    uint8_t *p = alloc(ctx, n, &buf, &off);
    memcpy(p, base + r->off + (addr - r->lo), n);
    uint32_t lim = du_visible();
    for (uint32_t k = ifl_cur; k != last; k++) {
        const Ifl *e = &IFL[k % IFL_N];
        if (e->dseq > lim) break;
        if (!e->def) continue;
        uint64_t lo = e->lo > addr ? e->lo : addr, hi = e->hi < addr + n ? e->hi : addr + n;
        if (lo < hi) memcpy(p + (lo - addr), ifl_bytes(e) + (lo - e->lo), hi - lo);
    }
    *out = (VkDescriptorBufferInfo){buf, off, n};
    c->addr = addr, c->n = n, c->last = last, c->cur = ifl_cur, c->ar = ar, c->bi = *out;
    __atomic_add_fetch(&DS.overlays, 1, __ATOMIC_RELAXED);
    return 1;
}

static int du_by_lo(const void *a, const void *b) {
    const Ifl *x = &IFL[*(const uint32_t *)a % IFL_N], *y = &IFL[*(const uint32_t *)b % IFL_N];
    return x->lo < y->lo ? -1 : x->lo > y->lo;
}

void vk_usnap_du_flush(void (*write)(void *ctx, uint64_t addr, const uint8_t *d, uint64_t n), void *ctx) {
    uint32_t from = du_written, tail = ifl_tail;
    if (!iflb || from == tail || !du_npend) return;
    static uint32_t *ix;
    static uint8_t *buf;
    static uint32_t cix;
    static uint64_t cbuf;
    uint32_t n = 0;
    if (tail - from > cix) {
        free(ix);
        cix = tail - from < 1024 ? 1024 : (tail - from) * 2;
        if (!(ix = malloc(sizeof *ix * cix))) rt_fatal("vk_usnap: out of memory");
    }
    for (uint32_t k = from; k != tail; k++)
        if (IFL[k % IFL_N].def) ix[n++] = k;
    qsort(ix, n, sizeof *ix, du_by_lo);
    for (uint32_t i = 0; i < n;) {
        uint64_t lo = IFL[ix[i] % IFL_N].lo, hi = IFL[ix[i] % IFL_N].hi;
        uint32_t j = i + 1;
        while (j < n && IFL[ix[j] % IFL_N].lo <= hi) {   // overlapping or touching: one span without a gap
            if (IFL[ix[j] % IFL_N].hi > hi) hi = IFL[ix[j] % IFL_N].hi;
            j++;
        }
        if (hi - lo > cbuf) {
            free(buf);
            cbuf = hi - lo < 65536 ? 65536 : (hi - lo) * 2;
            if (!(buf = malloc(cbuf))) rt_fatal("vk_usnap: out of memory");
        }
        for (uint32_t k = from; k != tail; k++) {   // in the stream's order: a later update's bytes over an earlier one's
            const Ifl *e = &IFL[k % IFL_N];
            if (e->def && e->lo < hi && lo < e->hi) memcpy(buf + (e->lo - lo), ifl_bytes(e), e->hi - e->lo);
        }
        write(ctx, lo, buf, hi - lo);
        DS.spans++;
        i = j;
    }
    DS.flushed += n;
    du_written = tail, du_npend = 0;
}


static int find_view(uint64_t addr, uint64_t n, uint64_t align, VkDescriptorBufferInfo *out) {
    if (!PV.on || !n) return 0;
    if (iflb && du_last(addr, n)) return 0;   // under deferred updates: vk_usnap_overlay's copy, not this one
    static _Thread_local struct { uint64_t addr, gen; int i; } vc[256];
    typeof(vc[0]) *c = &vc[(addr >> 8 ^ addr >> 16) & 255];
    int i;
    if (c->addr == addr && c->gen == PV.gen) i = c->i;
    else {
        int lo = 0, hi = PV.nreg;
        while (lo < hi) {
            int m = (lo + hi) / 2;
            if (PV.reg[m].hi <= addr) lo = m + 1;
            else hi = m;
        }
        i = lo, c->addr = addr, c->gen = PV.gen, c->i = i;
    }
    if (i >= PV.nreg) return 0;
    const Reg *r = &PV.reg[i];
    int dropped = __atomic_load_n(&r->dropped, __ATOMIC_ACQUIRE);
    if ((dropped & 1) || ((dropped & 2) && r->useq <= view_useq) || addr < r->lo || addr + n > r->hi) return 0;
    uint64_t off = r->off + (addr - r->lo);
    if (off % align) return 0;
    *out = (VkDescriptorBufferInfo){PV.arena->buf, off, n};
    return 1;
}

int vk_usnap_find(uint64_t addr, uint64_t n, uint64_t align, VkDescriptorBufferInfo *out) {
    extern _Thread_local int vk_par_worker;   // vk_exec.c: this thread records a chunk of a draw stretch
    if (vk_par_worker) return find_view(addr, n, align, out);
    if (!U.on || !n) return 0;
    if (iflb && du_last(addr, n)) return 0;   // under deferred updates: vk_usnap_overlay's copy, not this one
    // The scene's blocks are bound by draw after draw: the region found for an address is kept while the snapshot
    // stands (U.gen moves with every new snapshot and every dropped region), which spares the search of ~900 regions.
    static _Thread_local struct { uint64_t addr, gen; int i; } fc[256];   // each replaying thread its own
    typeof(fc[0]) *c = &fc[(addr >> 8 ^ addr >> 16) & 255];
    int i;
    if (c->addr == addr && c->gen == U.gen) i = c->i;
    else i = first_above(addr), c->addr = addr, c->gen = U.gen, c->i = i;
    if (i >= U.nreg) return 0;
    const Reg *r = &U.reg[i];
    if (r->dropped || addr < r->lo || addr + n > r->hi) return 0;
    uint64_t off = r->off + (addr - r->lo);
    if (off % align) return 0;
    *out = (VkDescriptorBufferInfo){U.arena->buf, off, n};
    U.hits++;
    return 1;
}

void vk_usnap_drop(uint64_t addr, uint64_t n) {
    vk_usnap_gpuw(addr, n);   // DEBUG-USNAP-GPUW
    if (!U.mode || !n) return;
    if (iflb && du_last(addr, n) && __atomic_add_fetch(&DS.conflicts, 1, __ATOMIC_RELAXED) == 1)
        rt_log("vk_usnap: a GPU write at %#llx (%llu bytes) meets deferred inline uniform updates: they land after it",
               (unsigned long long)addr, (unsigned long long)n);
    wr_add(addr, n);
    // A held rest writes: the running submission's copies of the range go too. Its regions are a copy of a snapshot's,
    // sorted and apart as U's: searched, not walked (the walk over ~900 regions at every written binding of a held rest
    // was a tenth of bind_resources' own samples on a 4-thread processor, 2026-12-19).
    if (U_other && U_other->on)
        for (int i = first_above_in(U_other->reg, U_other->nreg, addr); i < U_other->nreg && U_other->reg[i].lo < addr + n; i++)
            if (!(U_other->reg[i].dropped & 1))
                __atomic_store_n(&U_other->reg[i].dropped, U_other->reg[i].dropped | 1, __ATOMIC_RELEASE), U.drops++, U.gen++;
    if (!U.on) return;
    for (int i = first_above(addr); i < U.nreg && U.reg[i].lo < addr + n; i++)
        if (!(U.reg[i].dropped & 1)) __atomic_store_n(&U.reg[i].dropped, U.reg[i].dropped | 1, __ATOMIC_RELEASE), U.drops++, U.gen++;
}

// An inline uniform update (vk_exec_draw.c op_update_ub) as vk_usnap_drop, except that the running submission's
// regions are marked with the update's serial: chunks of stretches handed out before it keep reading the copy, as the
// draws before the update do in the replay's order. A held rest's regions go as by a GPU write.
void vk_usnap_drop_update(uint64_t addr, uint64_t n, const void *data) {
    if (!U.mode || !n || !U.on) {
        vk_usnap_drop(addr, n);
        return;
    }
    if (U_other && U_other->on) {
        int on = U.on;
        U.on = 0;   // the held rest's regions and the write record, through the plain path
        vk_usnap_drop(addr, n);
        U.on = on;
    } else {
        vk_usnap_gpuw(addr, n);
        // with deferral on, its bytes are kept while it is in flight: a later snapshot takes its block (ifl_patch)
        wr_add_k(addr, n, data && du_on() && ifl_append(addr, n, data, 0));
    }
    uint32_t s = ++U.useq;
    for (int i = first_above(addr); i < U.nreg && U.reg[i].lo < addr + n; i++)
        if (!U.reg[i].dropped) {
            U.reg[i].useq = s;
            __atomic_store_n(&U.reg[i].dropped, 2, __ATOMIC_RELEASE);
            U.drops++, U.gen++;
        }
}

uint64_t vk_usnap_gen(void) { return U.gen; }

// the host copy where there is one (DLSS), else the device copy
static uint8_t *host_copy(void) {
    arena_ready(U.arena);
    return U.arena->cpu ? U.arena->cpu : U.arena->map;
}

const uint8_t *vk_usnap_map(void) { return U.arena ? host_copy() : NULL; }

// A deferred wait for the CPU's signal is met (vk_exec_xfer.c vk_exec_wait_resolve): the arena of the commands after the
// wait, taken before the signal, takes the CPU's bytes again before the part that reads it goes to the GPU.
void vk_usnap_refresh(void) {
    if (!U.on || !U.arena || !U.nreg) return;
    uint64_t t0 = kern_now_ns(), total = 0;
    uint8_t *dst = host_copy();
    for (int i = 0; i < U.nreg; i++) {
        memcpy(dst + U.reg[i].off, (const void *)(uintptr_t)U.reg[i].lo, U.reg[i].hi - U.reg[i].lo);
        if (U.reg[i].off + (U.reg[i].hi - U.reg[i].lo) > total) total = U.reg[i].off + (U.reg[i].hi - U.reg[i].lo);
    }
    ifl_patch(U.reg, U.nreg, dst);
    if (!U.arena->cpu && U.arena->side) side_fill(U.arena, U.reg, U.nreg);
    if (dst != U.arena->map) memcpy(U.arena->map, dst, total);
    vmaFlushAllocation(vk_ctx()->vma, U.arena->alloc, 0, total);
    U.copy_ns += kern_now_ns() - t0;
}

// Replaces bytes of this submission's copy of a guest range, in the host copy and in the one the GPU reads (vk_dlaa.c
// vk_dlaa_pjitter). 0 when the range has no copy.
int vk_usnap_poke(uint64_t addr, const void *p, uint64_t n) {
    VkDescriptorBufferInfo bi;
    if (!vk_usnap_find(addr, n, 1, &bi)) return 0;
    memcpy(host_copy() + bi.offset, p, n);
    if (U.arena->cpu) memcpy(U.arena->map + bi.offset, p, n);
    vmaFlushAllocation(vk_ctx()->vma, U.arena->alloc, bi.offset, n);
    return 1;
}

// The arena vk_usnap_find's offsets point into on this thread: a chunk thread's lookups go through its view
// (find_view), whose arena stays the running submission's while U changes places with a held rest's snapshot
// (vk_usnap_held_enter); the replay thread's go through U.
static Arena *found_arena(void) {
    extern _Thread_local int vk_par_worker;   // vk_exec.c
    return vk_par_worker ? PV.arena : U.arena;
}

const uint8_t *vk_usnap_bytes(uint64_t addr, uint64_t n) {
    VkDescriptorBufferInfo bi;
    if (!vk_usnap_find(addr, n, 1, &bi)) return NULL;
    Arena *a = found_arena();
    arena_ready(a);
    return (a->cpu ? a->cpu : a->map) + bi.offset;
}

// The copy of [addr, addr+n) into out; 0 when the range has no copy. Without a host copy (no DLAA: take() writes the
// device copy alone) the bytes are in device memory through the BAR, write-combined, where every plain load is an
// uncached read across the bus: the shadow mask filter's camera (44 floats, vk_maskfilter.c camera) took 1.7 % of the
// render thread's samples that way in the field (2026-12-01, REKARINA_PROFILE_RENDER). Streaming loads read whole
// 64-byte lines; a line that holds a byte of the range lies in that byte's page, which is mapped.
int vk_usnap_read(uint64_t addr, void *out, uint64_t n) {
    VkDescriptorBufferInfo bi;
    if (!vk_usnap_find(addr, n, 1, &bi)) return 0;
    Arena *ar = found_arena();
    arena_ready(ar);
    const uint8_t *src = (ar->cpu ? ar->cpu : ar->map) + bi.offset;
    if (ar->cpu || !n) {
        memcpy(out, src, n);
        return 1;
    }
    _mm_mfence();   // the device copy's writes (take) leave the write-combining buffers first
    uintptr_t s = (uintptr_t)src, a = s & ~(uintptr_t)63, e = s + n;
    uint8_t *o = out;
    for (; a < e; a += 64) {
        __m128i line[4];
        for (int k = 0; k < 4; k++) line[k] = _mm_stream_load_si128((__m128i *)(a + 16 * (uintptr_t)k));
        uintptr_t lo = a < s ? s - a : 0, hi = a + 64 > e ? e - a : 64;
        memcpy(o, (const uint8_t *)line + lo, hi - lo);
        o += hi - lo;
    }
    return 1;
}

// The arenas back on the free list (vk_exec_draw_shutdown: the device is idle, every completion ran).
void vk_usnap_shutdown(void) {
    plat_mutex_lock(&free_lock);
    for (Arena *a = free_arenas, *next; a; a = next) next = a->next, vmaDestroyBuffer(vk_ctx()->vma, a->buf, a->alloc), free(a->cpu), free(a->side), free(a->job ? a->job->reg : NULL), free(a->job), free(a);
    free_arenas = NULL;
    plat_mutex_unlock(&free_lock);
}
