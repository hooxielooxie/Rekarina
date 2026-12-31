// The sampling profiler on Linux (REKARINA_PROFILE): the processor's own counters, read through
// perf_event_open for this process's threads only, which needs no rights and no tool beside the game. It exists for the
// Steam Deck and other handhelds, whose small caches and slow memory no desktop shows: besides the cycles it samples the
// data fetched from main memory, so the report says which functions wait for memory and which compute.
//
// REKARINA_PROFILE=1: it counts while a place of the benchmark counts (oot_bench_counting), and does nothing without a
// benchmark, as the game starts again for play after one and keeps the line. "play" or a path: from the start on. The
// report goes to logs/rekarina-profile.txt beside the log (a path given: there), at the end of the benchmark's last place
// or when the game closes: the busiest threads with their cycles, instructions and misses, the functions by cycles and by
// memory fetches, who called the C library (its copies: a fifth of a Steam Deck's memory fetches), then the sampled
// addresses for tools that know the build. Names come from the program's own symbols.
#define _GNU_SOURCE   // pthread_setname_np
#include <elf.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <linux/perf_event.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <dirent.h>
#include <signal.h>
#include <time.h>
#include <ucontext.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <unistd.h>

#include "cfg.h"
#include "host.h"
#include "prof.h"
#include "sysinfo.h"
#include "platform/platform.h"

__attribute__((weak)) int oot_bench_running(void) { return 0; }
__attribute__((weak)) int oot_bench_counting(void) { return 1; }

enum { MAX_THREADS = 24, PICK = 16, RING_PAGES = 8, ADDR_BITS = 18, ADDRS = 1 << ADDR_BITS, CALLER_BITS = 13, CALLERS = 1 << CALLER_BITS };
enum { S_CYCLES, S_MEMORY, S_KINDS };   // what a sample stands for
enum { C_CYCLES, C_INSTR, C_MEMORY, C_L3, C_DTLB, C_ICACHE, C_ITLB, C_N };

typedef struct {
    int tid, fd[C_N];
    void *ring[S_KINDS];
    char name[32];
    uint64_t samples[S_KINDS], cpu0, cpu;   // clock ticks on the processor while counting
    uint64_t sys0, sys;                     // of them in the kernel
    int timer;                              // the clock of its processor time (tick_start), 0 none
} Thr;
typedef struct { uint64_t ip; uint32_t n[S_KINDS], thr; } Addr;   // ip 0: free; thr: a bit per thread slot

static struct {
    Thr t[MAX_THREADS];
    int nt, amd, soft, counting, done, play, stack;   // stack: samples carry the word the stack pointer points to
    long page;
    Addr *a, *c;   // by address; by the caller of the C library's functions
    uint64_t lost, over, on_ns, on_since, period[S_KINDS];
    char path[PLAT_PATH_MAX * 3 + 48];
    pthread_mutex_t m;
} P = {.m = PTHREAD_MUTEX_INITIALIZER};

static int cpu_is_amd(void) {
    unsigned a = 0, b, c, d;
    __asm__ volatile("cpuid" : "+a"(a), "=b"(b), "=c"(c), "=d"(d));
    return b == 0x68747541;   // "Auth"enticAMD
}

// pinned: always on the processor's few counters (six of a core here, one of them the kernel's), the rest take turns
static int counter_open(int tid, uint32_t type, uint64_t config, uint64_t period, int pinned) {
    struct perf_event_attr at;
    memset(&at, 0, sizeof at);
    at.size = sizeof at, at.type = type, at.config = config;
    at.disabled = 1, at.exclude_kernel = 1, at.exclude_hv = 1, at.pinned = pinned;
    at.read_format = PERF_FORMAT_TOTAL_TIME_ENABLED | PERF_FORMAT_TOTAL_TIME_RUNNING;
    if (period) at.sample_period = period, at.sample_type = PERF_SAMPLE_IP, at.watermark = 1, at.wakeup_watermark = 1 << 30;
    if (period && P.stack) at.sample_type |= PERF_SAMPLE_STACK_USER, at.sample_stack_user = 8;
    return (int)syscall(SYS_perf_event_open, &at, tid, -1, -1, PERF_FLAG_FD_CLOEXEC);
}

static uint64_t task_ticks_(int tid, char *name, size_t cap, uint64_t *sys) {   // utime + stime of a thread, and its name; 0: gone
    char p[64], b[512];
    snprintf(p, sizeof p, "/proc/self/task/%d/stat", tid);
    int f = open(p, O_RDONLY | O_CLOEXEC);
    if (f < 0) return 0;
    ssize_t n = read(f, b, sizeof b - 1);
    close(f);
    if (n <= 0) return 0;
    b[n] = 0;
    char *o = strchr(b, '('), *e = strrchr(b, ')');
    if (!o || !e) return 0;
    if (name) snprintf(name, cap, "%.*s", (int)(e - o - 1), o + 1);
    unsigned long long u = 0, s = 0;
    if (sscanf(e + 1, " %*c %*d %*d %*d %*d %*d %*u %*u %*u %*u %*u %llu %llu", &u, &s) != 2) return 0;
    if (sys) *sys = s;
    return u + s;
}
static uint64_t task_ticks(int tid, char *name, size_t cap) { return task_ticks_(tid, name, cap, NULL); }

// ---- the kernel's share. The counters above leave the kernel out (what the system allows a program without rights), and
// a Steam Deck's replay thread turned out to spend two fifths of its time there (2.0.12-rc.42). A timer on the thread's
// own processor time sends it a signal every 2 ms of it, and a signal that comes up in the kernel is taken on the way
// back to the program: the address then stands right behind the system call. Which call and who made it is read off the
// registers and the stack: the first address in the driver's or the program's code.
typedef struct { uint64_t ip, lib, exe; uint32_t req; int16_t nr; uint8_t slot, sys; } Tick;   // nr: the call's number, -1 unknown
enum { TICKS = 1 << 17, TICK_RANGES = 64 };
static Tick *ticks;
static volatile uint32_t nticks;
static volatile int ticks_on;
static struct { uint64_t lo, hi; int kind; } tick_code[TICK_RANGES];   // 1 the program, 2 another library, 3 the C library
static int ntick_code;
static int tick_kind(uint64_t a) {
    for (int i = 0; i < ntick_code; i++)
        if (a >= tick_code[i].lo && a < tick_code[i].hi) return tick_code[i].kind;
    return 0;
}
static void on_tick(int sig, siginfo_t *si, void *ctx) {
    (void)sig;
    if (!ticks_on || !ticks) return;
    const int e = errno;
    const greg_t *g = ((const ucontext_t *)ctx)->uc_mcontext.gregs;
    uint32_t i = __atomic_fetch_add(&nticks, 1, __ATOMIC_RELAXED);
    if (i < TICKS) {
        Tick t = {.ip = (uint64_t)g[REG_RIP], .slot = (uint8_t)si->si_value.sival_int};
        const uint8_t *c = (const uint8_t *)(uintptr_t)t.ip;
        const int k = tick_kind(t.ip);
        if (k && c[-2] == 0x0f && c[-1] == 0x05) {
            t.sys = 1, t.nr = -1;
            if (c[-7] == 0xb8) t.nr = (int16_t)(c[-6] | c[-5] << 8);   // the C library's wrappers: mov $number, %eax; syscall
            if (t.nr == SYS_ioctl) t.req = (uint32_t)g[REG_RSI];
            const uint64_t *sp = (const uint64_t *)(uintptr_t)g[REG_RSP];
            if (k == 1) t.exe = t.ip;
            if (k == 2) t.lib = t.ip;
            for (int n = 0; n < 160 && !t.exe; n++) {   // the caller's stack is there: this many words stay below its base
                const int w = tick_kind(sp[n]);
                if (w == 1) t.exe = sp[n];
                else if (w == 2 && !t.lib) t.lib = sp[n];
            }
        }
        ticks[i] = t;
    }
    errno = e;
}
static void ticks_init(void) {
    FILE *f = fopen("/proc/self/maps", "r");
    char l[1200], self[512] = "";
    ssize_t n = readlink("/proc/self/exe", self, sizeof self - 1);
    if (n > 0) self[n] = 0;
    while (f && ntick_code < TICK_RANGES && fgets(l, sizeof l, f)) {
        unsigned long long lo, hi;
        char perm[8], file[1024] = "";
        if (sscanf(l, "%llx-%llx %7s %*s %*s %*s %1023[^\n]", &lo, &hi, perm, file) < 3 || perm[2] != 'x' || !*file) continue;
        tick_code[ntick_code].lo = lo, tick_code[ntick_code].hi = hi;
        tick_code[ntick_code++].kind = !strcmp(file, self) ? 1 : strstr(file, "/libc.so") || strstr(file, "/libc-") ? 3 : 2;
    }
    if (f) fclose(f);
    struct sigaction sa;
    memset(&sa, 0, sizeof sa);
    sa.sa_sigaction = on_tick, sa.sa_flags = SA_SIGINFO | SA_RESTART | SA_ONSTACK;
    sigemptyset(&sa.sa_mask);
    if (!sigaction(SIGPROF, &sa, NULL)) ticks = calloc(TICKS, sizeof *ticks);
}
static int tick_start(int tid, int slot) {   // the timer of a thread, stopped; 0: none
    struct { int64_t value; int signo, notify, tid, pad[11]; } ev = {slot, SIGPROF, SIGEV_THREAD_ID, tid, {0}};   // the kernel's sigevent
    _Static_assert(sizeof ev == 64, "struct sigevent");
    int id = 0;
    const clockid_t clk = (clockid_t)((~(unsigned)tid << 3) | 6u);   // that thread's processor time
    return ticks && !syscall(SYS_timer_create, clk, &ev, &id) ? id + 1 : 0;
}
static void tick_switch(int timer, int on) {
    struct itimerspec v = {{0, on ? 2000000 : 0}, {0, on ? 2000000 : 0}};
    if (timer) syscall(SYS_timer_settime, timer - 1, 0, &v, NULL);
}

// The counters of one thread. The DRAM fills and the L3 fills are AMD's "demand data cache fills by source" (event 0x43,
// the same from Zen 2 to Zen 4), the walks its second-level TLB misses; other processors get the kernel's generic ones.
static int thread_open(Thr *t) {
    for (int i = 0; i < C_N; i++) t->fd[i] = -1;
    if (P.soft) {
        t->fd[C_CYCLES] = counter_open(t->tid, PERF_TYPE_SOFTWARE, PERF_COUNT_SW_CPU_CLOCK, P.period[S_CYCLES], 0);
    } else {
        t->fd[C_CYCLES] = counter_open(t->tid, PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES, P.period[S_CYCLES], 1);
        if (t->fd[C_CYCLES] < 0) return 0;
        t->fd[C_INSTR] = counter_open(t->tid, PERF_TYPE_HARDWARE, PERF_COUNT_HW_INSTRUCTIONS, 0, 1);
        t->fd[C_MEMORY] = P.amd ? counter_open(t->tid, PERF_TYPE_RAW, 0x0843, P.period[S_MEMORY], 1)
                                : counter_open(t->tid, PERF_TYPE_HARDWARE, PERF_COUNT_HW_CACHE_MISSES, P.period[S_MEMORY], 1);
        if (P.amd) {
            t->fd[C_L3] = counter_open(t->tid, PERF_TYPE_RAW, 0x0243, 0, 0);
            t->fd[C_DTLB] = counter_open(t->tid, PERF_TYPE_RAW, 0xf045, 0, 0);
            t->fd[C_ICACHE] = counter_open(t->tid, PERF_TYPE_RAW, 0x0083, 0, 0);
            t->fd[C_ITLB] = counter_open(t->tid, PERF_TYPE_RAW, 0x0785, 0, 0);
        }
    }
    if (t->fd[C_CYCLES] < 0) return 0;
    for (int k = 0; k < S_KINDS; k++) {
        int f = t->fd[k == S_CYCLES ? C_CYCLES : C_MEMORY];
        t->ring[k] = f < 0 ? MAP_FAILED : mmap(NULL, (size_t)(1 + RING_PAGES) * (size_t)P.page, PROT_READ | PROT_WRITE, MAP_SHARED, f, 0);
    }
    return t->ring[S_CYCLES] != MAP_FAILED;
}

static void thread_switch(Thr *t, int on) {
    for (int i = 0; i < C_N; i++)
        if (t->fd[i] >= 0) ioctl(t->fd[i], on ? PERF_EVENT_IOC_ENABLE : PERF_EVENT_IOC_DISABLE, 0);
    tick_switch(t->timer, on);
    if (on) t->cpu0 = task_ticks_(t->tid, NULL, 0, &t->sys0);
    else {
        uint64_t s = 0, c = task_ticks_(t->tid, NULL, 0, &s);
        if (c > t->cpu0 && t->cpu0) t->cpu += c - t->cpu0, t->sys += s > t->sys0 ? s - t->sys0 : 0;
    }
}

static void note(Addr *a, int bits, uint64_t ip, int kind, int thr) {
    uint32_t i = (uint32_t)((ip * 0x9E3779B97F4A7C15ull) >> (64 - bits));
    for (int n = 0; n < 64; n++, i = (i + 1) & ((1u << bits) - 1)) {
        if (!a[i].ip) a[i].ip = ip;
        if (a[i].ip == ip) {
            a[i].n[kind]++, a[i].thr |= 1u << thr;
            return;
        }
    }
    P.over++;
}

static void drain(Thr *t, int slot) {
    for (int k = 0; k < S_KINDS; k++) {
        if (t->ring[k] == MAP_FAILED) continue;
        struct perf_event_mmap_page *h = t->ring[k];
        const uint8_t *d = (const uint8_t *)t->ring[k] + P.page;
        uint64_t size = (uint64_t)RING_PAGES * (uint64_t)P.page, head = __atomic_load_n(&h->data_head, __ATOMIC_ACQUIRE), at = h->data_tail;
        while (at < head) {
            uint64_t w[8] = {0};   // records are whole 8-byte words: a sample's header, address, stack size (8), word, size read
            struct perf_event_header r;
            for (size_t i = 0; i < 1; i++) memcpy(&w[i], d + (at + i * 8) % size, 8);
            memcpy(&r, w, sizeof r);
            if (r.size < 8) break;
            for (size_t i = 1; i < 5 && i * 8 < r.size; i++) memcpy(&w[i], d + (at + i * 8) % size, 8);
            if (r.type == PERF_RECORD_SAMPLE) {
                note(P.a, ADDR_BITS, w[1], k, slot), t->samples[k]++;
                // memcpy and its like keep nothing on the stack: the word there is where they return to
                if (P.stack && w[2] == 8 && w[4] == 8 && tick_kind(w[1]) == 3) {
                    const int by = tick_kind(w[3]);
                    note(P.c, CALLER_BITS, by == 1 || by == 2 ? w[3] : 1, k, slot);
                }
            } else if (r.type == PERF_RECORD_LOST) P.lost += w[2];
            at += r.size;
        }
        __atomic_store_n(&h->data_tail, head, __ATOMIC_RELEASE);
    }
}

// The busiest threads of a third of a second that have no counters yet.
static void threads_pick(void) {
    static int tid[1024];
    static uint64_t c0[1024];
    int n = 0;
    DIR *d = opendir("/proc/self/task");
    if (!d) return;
    for (struct dirent *e; (e = readdir(d)) && n < 1024;)
        if (e->d_name[0] != '.') tid[n] = atoi(e->d_name), c0[n] = task_ticks(tid[n], NULL, 0), n++;
    closedir(d);
    usleep(330000);
    for (int i = 0; i < n; i++) {
        uint64_t c = task_ticks(tid[i], NULL, 0);
        c0[i] = c > c0[i] ? c - c0[i] : 0;
    }
    int self = (int)syscall(SYS_gettid);
    for (int k = 0; k < PICK && P.nt < MAX_THREADS; k++) {
        int b = -1;
        for (int i = 0; i < n; i++)
            if (c0[i] && (b < 0 || c0[i] > c0[b])) b = i;
        if (b < 0) break;
        c0[b] = 0;
        int have = tid[b] == self;
        for (int i = 0; i < P.nt; i++) have |= P.t[i].tid == tid[b];
        if (have) continue;
        Thr *t = &P.t[P.nt];
        memset(t, 0, sizeof *t);
        t->tid = tid[b];
        if (!task_ticks(t->tid, t->name, sizeof t->name) || !thread_open(t)) continue;
        t->timer = tick_start(t->tid, P.nt);
        P.nt++;
    }
}

// ---- names
typedef struct { uint64_t at, size; const char *name; } Sym;
static Sym *syms;
static size_t nsyms;
static int sym_cmp(const void *a, const void *b) {
    const Sym *x = a, *y = b;
    return x->at < y->at ? -1 : x->at > y->at;
}
// The functions of one mapped file, whose code lies at lo from its offset off on (0, 0: the program, at its own addresses).
static void syms_of(const char *path, uint64_t lo, uint64_t off) {
    int f = open(path, O_RDONLY | O_CLOEXEC);
    struct stat st;
    if (f < 0) return;
    const uint8_t *b = fstat(f, &st) || st.st_size < (off_t)sizeof(Elf64_Ehdr) ? MAP_FAILED : mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, f, 0);
    close(f);
    if (b == MAP_FAILED) return;
    const Elf64_Ehdr *e = (const void *)b;
    if (memcmp(e->e_ident, ELFMAG, SELFMAG) || !e->e_shoff) return;
    uint64_t bias = 0;
    const Elf64_Phdr *ph = (const void *)(b + e->e_phoff);
    for (int i = 0; lo && i < e->e_phnum; i++)
        if (ph[i].p_type == PT_LOAD && off < ph[i].p_offset + ph[i].p_filesz && off + 4096 > ph[i].p_offset)
            bias = lo - (ph[i].p_vaddr - ph[i].p_offset + off);
    const Elf64_Shdr *s = (const void *)(b + e->e_shoff);
    for (int i = 0; i < e->e_shnum; i++) {
        if (s[i].sh_type != SHT_SYMTAB) continue;
        const Elf64_Sym *y = (const void *)(b + s[i].sh_offset);
        const char *str = (const char *)(b + s[s[i].sh_link].sh_offset);
        size_t n = s[i].sh_size / sizeof *y;
        Sym *more = realloc(syms, sizeof *syms * (nsyms + n + 1));
        if (!more) return;
        syms = more;
        for (size_t k = 0; k < n; k++)
            if (ELF64_ST_TYPE(y[k].st_info) == STT_FUNC && y[k].st_value)
                syms[nsyms++] = (Sym){y[k].st_value + bias, y[k].st_size, str + y[k].st_name};
    }
}
typedef struct { uint64_t lo, hi, off; char name[48]; } Map;
static Map *maps;
static int nmaps;
static void maps_load(void) {
    FILE *f = fopen("/proc/self/maps", "r");
    char l[1200];
    maps = calloc(4096, sizeof *maps);
    while (f && maps && nmaps < 4096 && fgets(l, sizeof l, f)) {
        unsigned long long lo, hi, off;
        char perm[8], file[1024] = "";
        if (sscanf(l, "%llx-%llx %7s %llx %*s %*s %1023[^\n]", &lo, &hi, perm, &off, file) < 4 || perm[2] != 'x') continue;
        const char *n = strrchr(file, '/');
        Map *m = &maps[nmaps++];
        m->lo = lo, m->hi = hi, m->off = off;
        snprintf(m->name, sizeof m->name, "%s", n ? n + 1 : *file ? file : "(memory)");
        // A driver of one's own that still has its symbols (the players' have none) is named by its functions too.
        if (strstr(m->name, "libvulkan_")) syms_of(file, lo, off);
    }
    if (f) fclose(f);
}
static const char *name_of(uint64_t ip, uint64_t *start) {   // a function of the program, else the library
    size_t lo = 0, hi = nsyms;
    while (lo < hi) {
        size_t m = (lo + hi) / 2;
        if (syms[m].at <= ip) lo = m + 1;
        else hi = m;
    }
    if (lo && (ip < syms[lo - 1].at + syms[lo - 1].size)) return *start = syms[lo - 1].at, syms[lo - 1].name;
    for (int i = 0; i < nmaps; i++)
        if (ip >= maps[i].lo && ip < maps[i].hi) return *start = maps[i].lo - maps[i].off, maps[i].name;
    return *start = 0, "?";
}

typedef struct { const char *name; uint64_t start, ip, n[S_KINDS]; uint32_t thr; } Row;
static int by_kind;
static int row_cmp(const void *a, const void *b) {
    const Row *x = a, *y = b;
    return x->n[by_kind] < y->n[by_kind] ? 1 : x->n[by_kind] > y->n[by_kind] ? -1 : x->ip < y->ip ? -1 : x->ip > y->ip;
}
static int row_name(const void *a, const void *b) {
    const Row *x = a, *y = b;
    int c = strcmp(x->name, y->name);
    return c ? c : x->start < y->start ? -1 : x->start > y->start;
}

// The system calls by the time their threads spent in them: thread, call (an ioctl's request), the driver's function or
// library that made it, the program's own function above it.
static int tick_cmp(const void *a, const void *b) {
    const Tick *x = a, *y = b;
#define TICK_BY(m) if (x->m != y->m) return x->m < y->m ? -1 : 1
    TICK_BY(slot); TICK_BY(ip); TICK_BY(req); TICK_BY(lib); TICK_BY(exe);
    return 0;
}
typedef struct { Tick t; uint32_t n; } TickRow;
static int tick_most(const void *a, const void *b) {
    const TickRow *x = a, *y = b;
    return x->n < y->n ? 1 : x->n > y->n ? -1 : 0;
}
static void ticks_report(FILE *f) {
    ticks_on = 0;
    uint32_t n = nticks < TICKS ? nticks : TICKS, of[MAX_THREADS] = {0}, in[MAX_THREADS] = {0};
    if (!ticks || !n) return;
    uint32_t k = 0;
    for (uint32_t i = 0; i < n; i++) {
        if (ticks[i].slot >= MAX_THREADS || !ticks[i].ip) continue;
        of[ticks[i].slot]++, in[ticks[i].slot] += ticks[i].sys;
        if (!ticks[i].sys) continue;
        // where in the program's function does not matter here
        uint64_t s;
        Tick t = ticks[i];
        if (t.exe) name_of(t.exe, &s), t.exe = s ? s : t.exe;
        ticks[k++] = t;
    }
    qsort(ticks, k, sizeof *ticks, tick_cmp);
    TickRow *r = calloc(k ? k : 1, sizeof *r);
    uint32_t m = 0;
    for (uint32_t i = 0; r && i < k; i++) {
        if (!m || tick_cmp(&r[m - 1].t, &ticks[i])) r[m++].t = ticks[i];
        r[m - 1].n++;
    }
    fprintf(f, "\nsystem calls by time, %% of the thread's (a tick every 2 ms of it; %u ticks, %u in calls):\n", n, k);
    for (int i = 0; i < P.nt; i++)
        if (of[i]) fprintf(f, "thread %d %-16s %5.1f %%\n", i, P.t[i].name, 100.0 * in[i] / of[i]);
    if (r) qsort(r, m, sizeof *r, tick_most);
    for (uint32_t i = 0; r && i < m && i < 120 && r[i].n > 2; i++) {
        const Tick *t = &r[i].t;
        uint64_t a = 0, b = 0, c = 0;
        const char *w = name_of(t->ip, &a), *d = t->lib ? name_of(t->lib, &b) : "-", *e = t->exe ? name_of(t->exe, &c) : "-";
        fprintf(f, "%6.2f thread %d call %d %s+%#" PRIx64 " request %#x from %s+%#" PRIx64 " from %s\n", 100.0 * r[i].n / of[t->slot],
                t->slot, t->nr, w, t->ip - a, t->req, d, t->lib ? t->lib - b : 0, e);
    }
    free(r);
}

static double counter_read(int fd) {   // scaled up where the kernel shared the hardware counters out
    uint64_t v[3] = {0};
    if (fd < 0 || read(fd, v, sizeof v) != sizeof v || !v[2]) return 0;
    return (double)v[0] * ((double)v[1] / (double)v[2]);
}

static void report(void) {
    FILE *f = fopen(P.path, "w");
    if (!f) {
        rt_log("prof: %s: cannot be written: %s", P.path, strerror(errno));
        return;
    }
    syms_of("/proc/self/exe", 0, 0), maps_load();
    if (nsyms) qsort(syms, nsyms, sizeof *syms, sym_cmp);
    double secs = (double)P.on_ns / 1e9, hz = (double)sysconf(_SC_CLK_TCK);
    fprintf(f, RT_FILE_STEM "-profile 1\nbuild %s\ncounted %.1f s, %s, lost %" PRIu64 ", no room %" PRIu64 "\n", rt_port_version, secs,
            P.soft ? "by time (no processor counters here)" : P.amd ? "processor counters (AMD)" : "processor counters (generic)", P.lost, P.over);
    fprintf(f, "\nthreads: %% of a processor, user cycles in GHz, instructions a cycle; per 1000 instructions: data from memory, from the L3, "
               "data TLB walks, code from beyond the L2, code TLB walks; cycles waited a memory fetch at 100 ns each, %% of all\n");
    uint64_t tot[S_KINDS] = {0};
    for (int i = 0; i < P.nt; i++) {
        Thr *t = &P.t[i];
        double c[C_N];
        for (int k = 0; k < C_N; k++) c[k] = counter_read(t->fd[k]);
        double ki = c[C_INSTR] / 1000, busy = secs > 0 ? 100.0 * (double)t->cpu / hz / secs : 0;
        double ghz = t->cpu ? c[C_CYCLES] / ((double)t->cpu / hz) / 1e9 : 0;
        for (int k = 0; k < S_KINDS; k++) tot[k] += t->samples[k];
        fprintf(f, "thread %d %-16s %5.1f %% (%4.1f in the kernel) %.2f GHz ipc %.2f; mem %.2f l3 %.2f dtlb %.2f icache %.2f itlb %.2f; memory %.0f %%; samples %" PRIu64 " %" PRIu64 "\n",
                i, t->name, busy, secs > 0 ? 100.0 * (double)t->sys / hz / secs : 0, ghz, c[C_CYCLES] > 0 ? c[C_INSTR] / c[C_CYCLES] : 0, ki > 0 ? c[C_MEMORY] / ki : 0, ki > 0 ? c[C_L3] / ki : 0,
                ki > 0 ? c[C_DTLB] / ki : 0, ki > 0 ? c[C_ICACHE] / ki : 0, ki > 0 ? c[C_ITLB] / ki : 0,
                c[C_CYCLES] > 0 ? 100 * c[C_MEMORY] * 100 * ghz / c[C_CYCLES] : 0, t->samples[S_CYCLES], t->samples[S_MEMORY]);
    }
    ticks_report(f);
    size_t n = 0;
    Row *r = calloc(ADDRS, sizeof *r), *g = calloc(ADDRS, sizeof *g);
    for (size_t i = 0; r && g && i < ADDRS; i++)
        if (P.a[i].ip) {
            r[n] = (Row){NULL, 0, P.a[i].ip, {P.a[i].n[0], P.a[i].n[1]}, P.a[i].thr};
            r[n].name = name_of(r[n].ip, &r[n].start), n++;
        }
    if (n) {
        qsort(r, n, sizeof *r, row_name);
        size_t ng = 0;
        for (size_t i = 0; i < n; i++) {
            if (!ng || row_name(&g[ng - 1], &r[i])) g[ng++] = (Row){r[i].name, r[i].start, r[i].start, {0}, 0};
            for (int k = 0; k < S_KINDS; k++) g[ng - 1].n[k] += r[i].n[k];
            g[ng - 1].thr |= r[i].thr;
        }
        for (by_kind = 0; by_kind < S_KINDS; by_kind++) {
            qsort(g, ng, sizeof *g, row_cmp);
            fprintf(f, "\nfunctions by %s: %% of the cycles, %% of the memory fetches, threads\n", by_kind ? "memory fetches" : "cycles");
            for (size_t i = 0; i < ng && i < (by_kind ? 120 : 260) && g[i].n[by_kind]; i++)
                fprintf(f, "%6.2f %6.2f %s %#x\n", tot[0] ? 100.0 * (double)g[i].n[0] / (double)tot[0] : 0,
                        tot[1] ? 100.0 * (double)g[i].n[1] / (double)tot[1] : 0, g[i].name, g[i].thr);
        }
        size_t nc = 0;
        for (size_t i = 0; i < CALLERS; i++)
            if (P.c[i].ip) {
                g[nc] = (Row){"(from inside it)", 1, P.c[i].ip, {P.c[i].n[0], P.c[i].n[1]}, P.c[i].thr};
                if (g[nc].ip != 1) g[nc].name = name_of(g[nc].ip, &g[nc].start);
                nc++;
            }
        by_kind = S_MEMORY;
        qsort(g, nc, sizeof *g, row_cmp);
        if (nc) fprintf(f, "\nthe C library's functions by who called them: %% of the cycles, %% of the memory fetches, caller + offset, threads\n");
        for (size_t i = 0; i < nc && i < 100; i++)
            fprintf(f, "%6.2f %6.2f %s+%#" PRIx64 " %#x\n", tot[0] ? 100.0 * (double)g[i].n[0] / (double)tot[0] : 0,
                    tot[1] ? 100.0 * (double)g[i].n[1] / (double)tot[1] : 0, g[i].name, g[i].ip - g[i].start, g[i].thr);
        for (by_kind = 0; by_kind < S_KINDS; by_kind++) {
            qsort(r, n, sizeof *r, row_cmp);
            fprintf(f, "\naddresses by %s: samples of cycles, of memory fetches, function + offset\n", by_kind ? "memory fetches" : "cycles");
            for (size_t i = 0; i < n && i < 900 && r[i].n[by_kind] > 1; i++)
                fprintf(f, "%u %u %s+%#" PRIx64 "\n", (unsigned)r[i].n[0], (unsigned)r[i].n[1], r[i].name, r[i].ip - r[i].start);
        }
    }
    char *info = malloc(16384);
    if (info && sysinfo_text(info, 16384) > 0) fprintf(f, "\n%s", info);
    fclose(f);
    free(info), free(r), free(g);
    rt_log("prof: %.1f s of %d threads counted, written to %s", secs, P.nt, P.path);
}

static void counting(int on) {
    if (on == P.counting) return;
    if (on && P.nt < MAX_THREADS) threads_pick();
    for (int i = 0; i < P.nt; i++) thread_switch(&P.t[i], on);
    if (on) P.on_since = plat_now_ns();
    else P.on_ns += plat_now_ns() - P.on_since;
    P.counting = on;
}

void prof_sampler_write(void) {
    if (!P.a) return;
    pthread_mutex_lock(&P.m);
    if (!P.done) {
        P.done = 1;
        counting(0);
        for (int i = 0; i < P.nt; i++) drain(&P.t[i], i);
        if (P.on_ns) report();
    }
    pthread_mutex_unlock(&P.m);
}

static void *collector(void *arg) {
    (void)arg;
    pthread_setname_np(pthread_self(), "profiler");
    int bench = 0;
    while (!P.done) {
        usleep(40000);
        int run = oot_bench_running(), want = P.play || (run && oot_bench_counting());
        bench |= run;
        pthread_mutex_lock(&P.m);
        if (!P.done) {
            counting(want);
            for (int i = 0; i < P.nt; i++) drain(&P.t[i], i);
        }
        pthread_mutex_unlock(&P.m);
        if (bench && !run && !P.play) prof_sampler_write();
    }
    return NULL;
}

int prof_sampler_start(void) {
    const char *v = cfg_get("REKARINA_PROFILE");
    if (!v || !*v || !strcmp(v, "0")) return 0;
    P.page = sysconf(_SC_PAGESIZE), P.amd = cpu_is_amd();
    P.period[S_CYCLES] = 2000003, P.period[S_MEMORY] = 10007;   // about 1200 samples a second of a busy thread at 2.5 GHz
    int f = counter_open(0, PERF_TYPE_HARDWARE, PERF_COUNT_HW_CPU_CYCLES, 0, 0);
    if (f < 0) {
        P.soft = 1, P.period[S_CYCLES] = 1000003;   // ns
        rt_log("prof: no processor counters (%s): sampling by time", strerror(errno));
        f = counter_open(0, PERF_TYPE_SOFTWARE, PERF_COUNT_SW_CPU_CLOCK, 0, 0);
    }
    if (f < 0) {
        rt_log("prof: REKARINA_PROFILE: the system allows no counters (%s; /proc/sys/kernel/perf_event_paranoid)", strerror(errno));
        return 0;
    }
    close(f);
    P.stack = 1;
    f = counter_open(0, P.soft ? PERF_TYPE_SOFTWARE : PERF_TYPE_HARDWARE, P.soft ? PERF_COUNT_SW_CPU_CLOCK : PERF_COUNT_HW_CPU_CYCLES, P.period[S_CYCLES], 0);
    if (f < 0) P.stack = 0;   // a kernel that gives no word of the stack
    else close(f);
    P.play = strcmp(v, "1") != 0;
    if (!P.play || !strcmp(v, "play")) {
        const char *lp = rt_log_path();
        snprintf(P.path, sizeof P.path, "%s", lp ? lp : "");
        char *cut = strrchr(P.path, '/');
        snprintf(cut ? cut + 1 : P.path, sizeof P.path - (size_t)(cut ? cut + 1 - P.path : 0), RT_FILE_STEM "-profile.txt");
    } else {
        snprintf(P.path, sizeof P.path, "%s", v);
    }
    P.a = calloc(ADDRS, sizeof *P.a), P.c = calloc(CALLERS, sizeof *P.c);
    ticks_init();
    ticks_on = 1;
    pthread_t t;
    if (!P.a || !P.c || pthread_create(&t, NULL, collector, NULL)) return 0;
    pthread_detach(t);
    rt_log("prof: %s, report to %s", P.soft ? "sampling by time" : "the processor's counters by thread", P.path);
    return 1;
}
