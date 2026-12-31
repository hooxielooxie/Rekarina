// vk_batch.c: work in pieces, done by a few threads while the thread that asked for it goes on
//
// Part of what the recording of a submission does is copying bytes: the uniform blocks its draws read (vk_usnap.c). The
// recording needs to know where the bytes will be, but only the GPU needs the bytes, and it starts on a part when the
// submitter thread (vk_sync.c) hands the part over. So the recording thread posts the copies and goes on, and whoever
// needs the bytes waits for them: the submitter before it hands a part over, a read of them on the processor, and the end
// of the submit call, after which the game may write their sources again. A waiter does pieces itself, so a wait is never
// longer than the pieces other threads are in the middle of.
//
// Batches are numbered from 1 in the order they were posted, by one thread at a time (vk_sync.c holds its lock over a
// submission). BATCHES of them can be under way: a post waits for the one whose place it takes. A batch's piece count and
// its next piece carry its number, so that a thread that comes late to a place never takes a piece of a batch that is not
// ready, and a piece it takes of a later batch is simply done for that one.
//
// What uses it is off by default (REKARINA_SNAP_BESIDE, REKARINA_PRO_BESIDE, REKARINA_CB_AHEAD, REKARINA_PAR_BEGIN; "ab":
// by turns): on a Ryzen 7 9700X with an RTX 5070 the replay thread had 0.29 ms less to do a frame, and the frame was 0.04
// +- 0.03 ms shorter for 0.25 % more processor cycles (2026-12-24). Not measured where the replay sets the pace.
#include <immintrin.h>

#include "cfg.h"
#include "host.h"
#include "platform/platform.h"
#include "vk.h"

#define BATCHES 32u
#define NOT_READY 0x40000000u

typedef struct {
    void (*fn)(void *arg, int piece);
    void *arg;
    volatile uint64_t size;    // number << 32 | pieces
    volatile uint64_t next;    // number << 32 | the next piece to take
    volatile int32_t done;     // pieces done
} Batch;
static Batch bq[BATCHES];
static volatile uint64_t posted;   // the last number given
static volatile uint64_t late_n, late_ns;   // waits that found their batch unfinished, and their time
static PlatMutex work_lock = PLAT_MUTEX_INIT;
static PlatCond work = PLAT_COND_INIT;

static int take_piece(Batch *b) {
    if ((uint32_t)__atomic_load_n(&b->next, __ATOMIC_RELAXED) >= (uint32_t)__atomic_load_n(&b->size, __ATOMIC_RELAXED))
        return 0;   // nothing left, without taking the line from the others
    uint64_t c = __atomic_fetch_add(&b->next, 1, __ATOMIC_ACQ_REL), s = __atomic_load_n(&b->size, __ATOMIC_ACQUIRE);
    if (c >> 32 != s >> 32 || (uint32_t)c >= (uint32_t)s) return 0;
    b->fn(b->arg, (int)(uint32_t)c);
    _mm_sfence();   // write-combined bytes leave this processor before the piece counts as done
    __atomic_fetch_add(&b->done, 1, __ATOMIC_ACQ_REL);
    return 1;
}

static void batch_thread(void *arg) {
    (void)arg;
    uint64_t seen = 0;
    for (;;) {
        plat_mutex_lock(&work_lock);
        while (posted == seen) plat_cond_wait(&work, &work_lock);
        uint64_t n = posted;
        plat_mutex_unlock(&work_lock);
        if (n - seen > BATCHES) seen = n - BATCHES;
        while (seen != n) {
            seen++;
            while (take_piece(&bq[seen % BATCHES])) {}
        }
    }
}

// The threads that do the work, started at the first call: 0 where the game's own threads need every processor.
static int threads = -1;
int vk_batch_threads(void) {
    int n = threads;
    if (n >= 0) return n;
    int cpus = (int)plat_cpu_usable(), want = cpus >= 12 ? 3 : cpus >= 8 ? 2 : 0;
    n = 0;
    for (int i = 0; i < want; i++)
        if (plat_thread_spawn(batch_thread, NULL, "vk batch", 0)) n++;
    return threads = n;
}

uint64_t vk_batch_posted(void) { return __atomic_load_n(&posted, __ATOMIC_ACQUIRE); }

uint64_t vk_batch_post(void (*fn)(void *arg, int piece), void *arg, int pieces) {
    uint64_t t = posted + 1;
    Batch *b = &bq[t % BATCHES];
    if (t > BATCHES) vk_batch_wait(t - BATCHES);
    __atomic_store_n(&b->next, t << 32 | NOT_READY, __ATOMIC_SEQ_CST);
    b->fn = fn, b->arg = arg;
    __atomic_store_n(&b->done, 0, __ATOMIC_RELAXED);
    __atomic_store_n(&b->size, t << 32 | (uint32_t)pieces, __ATOMIC_RELEASE);
    __atomic_store_n(&b->next, t << 32, __ATOMIC_RELEASE);
    plat_mutex_lock(&work_lock);
    __atomic_store_n(&posted, t, __ATOMIC_RELEASE);
    if (pieces >= threads) plat_cond_broadcast(&work);
    else for (int i = 0; i < pieces; i++) plat_cond_signal(&work);
    plat_mutex_unlock(&work_lock);
    return t;
}

// Batch t is done when this returns; 0: none.
void vk_batch_wait(uint64_t t) {
    if (!t) return;
    Batch *b = &bq[t % BATCHES];
    uint64_t s = __atomic_load_n(&b->size, __ATOMIC_ACQUIRE);
    if (s >> 32 != (uint32_t)t) return;   // done long ago: a later one has its place
    if (__atomic_load_n(&b->done, __ATOMIC_ACQUIRE) >= (int32_t)(uint32_t)s) return;
    uint64_t t0 = plat_now_ns();
    while (take_piece(b)) {}
    static int spins;
    if (!spins) spins = (int)plat_spin_count(4000);
    for (int i = 0; __atomic_load_n(&b->size, __ATOMIC_ACQUIRE) == s &&
                    __atomic_load_n(&b->done, __ATOMIC_ACQUIRE) < (int32_t)(uint32_t)s; i++)
        if (i < spins) _mm_pause();
        else plat_yield();
    __atomic_fetch_add(&late_n, 1, __ATOMIC_RELAXED);
    __atomic_fetch_add(&late_ns, plat_now_ns() - t0, __ATOMIC_RELAXED);
}

// Since the last call.
void vk_batch_stats(uint64_t *waits, uint64_t *ns) {
    *waits = __atomic_exchange_n(&late_n, 0, __ATOMIC_RELAXED), *ns = __atomic_exchange_n(&late_ns, 0, __ATOMIC_RELAXED);
}

// Every batch up to t is done when this returns.
void vk_batch_wait_all(uint64_t t) {
    static volatile uint64_t settled;   // every batch up to it is done
    uint64_t s = __atomic_load_n(&settled, __ATOMIC_ACQUIRE);
    if (t <= s) return;
    for (uint64_t k = t - s > BATCHES ? t - BATCHES + 1 : s + 1; k <= t; k++) vk_batch_wait(k);
    while (s < t && !__atomic_compare_exchange_n(&settled, &s, t, 0, __ATOMIC_RELEASE, __ATOMIC_RELAXED)) {}
}
