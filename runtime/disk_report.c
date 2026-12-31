// disk_report.c: who keeps the disk busy. Players' PCs with a slow solid-state disk stand still for a second at a time while it
// answers nobody (a read of 256 KiB took 1.4 s, a write of 572 bytes 0.9 s, for the first five minutes of a session, with
// memory free and the processors idle: 2.0.12-rc.50, a SATA disk). The log said that the disk was busy, not with what.
// Once a minute, when the disk had work or was slow: how busy, how much, how long a request took, and which programs read
// and wrote most since the report before.
#include <stdlib.h>
#include <string.h>
#include "host.h"
#include "platform/platform.h"

enum { MOST = 1024 };
typedef struct { uint64_t born, rd, wr; uint32_t pid; } Seen;
typedef struct { char name[64]; uint64_t rd, wr; } Mover;
static struct {
    PlatDiskLoad was;
    Seen seen[MOST];
    int nseen, on;
    volatile int32_t busy;
    char path[1024];
} D;

typedef struct { Seen *now; int n; Mover m[MOST]; int nm; } Walk;

static void one(const PlatProgram *p, void *ctx) {
    Walk *w = ctx;
    const uint32_t pid = p->pid;
    const uint64_t born = p->born;
    uint64_t rd = p->rd, wr = p->wr;
    const char *name = p->name;
    if (w->n >= MOST) return;
    w->now[w->n++] = (Seen){born, rd, wr, pid};
    for (int i = 0; i < D.nseen; i++)
        if (D.seen[i].pid == pid && D.seen[i].born == born) {
            rd = rd > D.seen[i].rd ? rd - D.seen[i].rd : 0, wr = wr > D.seen[i].wr ? wr - D.seen[i].wr : 0;
            break;
        }
    if (!(rd | wr)) return;
    int k = 0;   // programs of one name together (a browser has dozens)
    while (k < w->nm && strcmp(w->m[k].name, name)) k++;
    if (k == w->nm) snprintf(w->m[w->nm++].name, sizeof w->m[0].name, "%s", *name ? name : "Windows itself");
    w->m[k].rd += rd, w->m[k].wr += wr;
}

static int order(const void *a, const void *b) {
    const Mover *x = a, *y = b;
    const uint64_t p = x->rd + x->wr, q = y->rd + y->wr;
    return p < q ? 1 : p > q ? -1 : 0;
}

// The programs' part since the call before, into out; the counters are kept for the next call.
static void movers(char *out, size_t cap) {
    Walk *w = calloc(1, sizeof *w);
    Seen *now = malloc(sizeof D.seen);
    *out = 0;
    if (w && now) {
        w->now = now;
        if (plat_programs(one, w)) {
            qsort(w->m, (size_t)w->nm, sizeof w->m[0], order);
            size_t o = 0;
            for (int k = 0; k < w->nm && k < 4 && o + 120 < cap; k++) {
                if (w->m[k].rd + w->m[k].wr < (8u << 20)) break;
                o += (size_t)snprintf(out + o, cap - o, "%s%s %.0f read and %.0f written", k ? ", " : "", w->m[k].name,
                                      w->m[k].rd / 1048576.0, w->m[k].wr / 1048576.0);
            }
            memcpy(D.seen, now, (size_t)w->n * sizeof *now);
            D.nseen = w->n;
        }
    }
    free(now), free(w);
}

// The first counters, at the start of the program: the first report covers the load too.
void disk_report_begin(const char *path) {
    char none[8];
    snprintf(D.path, sizeof D.path, "%s", path);
    if (!plat_disk_load(D.path, &D.was)) return;
    D.on = 1;
    movers(none, sizeof none);
}

// Once a minute on a thread of its own (perf.c ft_threads): the list of programs takes milliseconds.
void disk_report(void) {
    PlatDiskLoad n;
    if (!D.on || plat_inc32(&D.busy) != 1) { if (D.on) plat_dec32(&D.busy); return; }
    if (plat_disk_load(D.path, &n) && n.at_ns > D.was.at_ns) {
        const PlatDiskLoad *p = &D.was;
        const double span = (double)(n.at_ns - p->at_ns), idle = (double)(n.idle_ns - p->idle_ns);
        const uint32_t rn = n.rd_n - p->rd_n, wn = n.wr_n - p->wr_n;
        const double busy = idle < span ? 100.0 - 100.0 * idle / span : 0.0;
        const double rms = rn ? (double)(n.rd_ns - p->rd_ns) / 1e6 / rn : 0.0, wms = wn ? (double)(n.wr_ns - p->wr_ns) / 1e6 / wn : 0.0;
        char who[600];
        movers(who, sizeof who);
        if (busy >= 15.0 || (rn >= 20 && rms >= 15.0) || (wn >= 20 && wms >= 15.0))
            rt_log("disk: the game's disk was busy for %.0f %% of the last %.0f s: %.0f MiB read (%u requests, %.1f ms each), %.0f MiB "
                   "written (%u, %.1f ms each), %u waiting now; MiB by program, all disks and Windows' cache included: %s",
                   busy, span / 1e9, (n.rd_bytes - p->rd_bytes) / 1048576.0, rn, rms, (n.wr_bytes - p->wr_bytes) / 1048576.0, wn, wms,
                   n.queue, *who ? who : "none over 8");
        D.was = n;
    }
    plat_dec32(&D.busy);
}

// ---- who had the processors in a long frame (REKARINA_WHO_CPU=1, a test: 0 by default)
// "other programs 68 %" in a long frame's line names nobody: on a PC nobody sat at, four frames of 27 to 31 ms in five minutes
// all had that and nothing else (2026-12-29). A thread counts every program's cycles five times a second, some milliseconds
// each, and after a long frame it says who had most since the count before the frame.
#define WHO_MS 200
typedef struct { uint64_t born, c; uint32_t pid; } WhoSeen;
typedef struct { char name[48]; uint64_t c; } WhoSum;
typedef struct { WhoSeen v[MOST]; int n; uint64_t tsc; } WhoSnap;
static struct { WhoSnap s[3]; int at; volatile uint64_t frame; WhoSum m[MOST]; int nm; const WhoSnap *old; } W;
static void who_take(const PlatProgram *p, void *ctx) {
    WhoSnap *s = ctx;
    if (s->n < MOST) s->v[s->n++] = (WhoSeen){p->born, p->cycles, p->pid};
}
static void who_sum(const PlatProgram *p, void *ctx) {
    (void)ctx;
    uint64_t c = p->cycles;
    for (int i = 0; i < W.old->n; i++)
        if (W.old->v[i].pid == p->pid && W.old->v[i].born == p->born) { c = c > W.old->v[i].c ? c - W.old->v[i].c : 0; break; }
    if (!c || !p->pid) return;   // pid 0: the idle threads
    int k = 0;
    while (k < W.nm && strcmp(W.m[k].name, p->name)) k++;
    if (k == MOST) return;
    if (k == W.nm) snprintf(W.m[W.nm].name, sizeof W.m[0].name, "%s", p->name), W.m[W.nm++].c = 0;
    W.m[k].c += c;
}
static int who_order(const void *a, const void *b) {
    const uint64_t x = ((const WhoSum *)a)->c, y = ((const WhoSum *)b)->c;
    return x < y ? 1 : x > y ? -1 : 0;
}
static void who_main(void *arg) {
    (void)arg;
    uint64_t idle, proc, tsc;
    int ncpu = 1;
    for (;;) {
        plat_sleep_ms(WHO_MS);
        const uint64_t f = plat_xchg64((volatile int64_t *)&W.frame, 0);
        plat_cpu_cycles(&idle, &proc, &tsc, &ncpu);
        if (f) {
            W.old = &W.s[(W.at + 1) % 3];   // the count before the last one: the frame lies behind it
            W.nm = 0;
            if (W.old->n && plat_programs(who_sum, NULL)) {
                qsort(W.m, (size_t)W.nm, sizeof W.m[0], who_order);
                char line[400];
                size_t o = 0;
                const double all = (double)(tsc - W.old->tsc) * ncpu;
                for (int k = 0; k < W.nm && k < 6 && o + 80 < sizeof line; k++)
                    o += (size_t)snprintf(line + o, sizeof line - o, "%s%s %.0f %%", k ? ", " : "", W.m[k].name, 100.0 * (double)W.m[k].c / all);
                rt_log("who: the processors over the %.0f ms around frame %llu: %s", sec_ticks_ms(tsc - W.old->tsc),
                       (unsigned long long)f, line);
            }
        }
        W.at = (W.at + 1) % 3;
        W.s[W.at].n = 0, W.s[W.at].tsc = tsc;
        plat_programs(who_take, &W.s[W.at]);
    }
}
void who_cpu_long(uint64_t frame) {   // perf.c lf_frame: a long frame was told
    static int on = -1;
    if (on < 0) on = rt_knob("WHO_CPU", "0") && plat_thread_spawn(who_main, NULL, "who has the cpu", 0);
    if (on) plat_xchg64((volatile int64_t *)&W.frame, (int64_t)frame);
}
