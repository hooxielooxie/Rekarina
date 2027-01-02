// The graphics clock a handheld runs best at (Linux, SteamOS's own service). On some chips the driver's automatic clock spends
// a small power limit badly: a Ryzen Z2 Go at 15 W ran the game at 23.9 fps with its graphics part at 0.6 GHz on average, and
// at 34.0 fps with a fixed 1000 MHz, the same 15 W and the same processor clock (a tester's benchmarks, 2.0.12-rc.47,
// 2026-12-29). Fixing it needs no more than what the console's own menu does: steamos-manager, a service of the session, holds
// the clock it is asked for (com.steampowered.SteamOSManager1.GpuPerformanceLevel1). The best clock differs by chip, by power limit and
// by what the game's processor side needs, so nothing is assumed: the frame time decides.
//
// REKARINA_GPU_CLOCK / gpu_clock = tune: while the hero stands or walks in play and no limit holds the frame, a clock
// is compared with the driver's own in turns (A B B A, a few seconds each, so a view that changes meanwhile counts for both),
// then its neighbours with it, until none is better. The first ones lie around the clock the driver's own ran at on average: at
// 15 W a clock far above it takes the power from the processor (rc.50 on that Z2 Go tried 1600 and 1800 MHz alone, 44 and 52 ms
// against 33). SteamOS's own frame limit is not the game's: a frame rate that is a whole number to a quarter of a percent twice in a
// row counts as held by one, or both clocks give the limit's time and the comparison says nothing (30 fps, the same run).
// What was found is kept by power limit (gpu-clocks.txt beside the pipelines):
// from then on it is held from the first moment at that limit, and every tenth time compared with the driver's own again. The
// benchmark compares nothing. gpu_clock = <MHz>: that clock, no comparing.
// The driver's clocks come back when the game ends, and at the next start if it could not do so. A clock the owner has fixed
// is left alone, and one he fixes while the game runs ends the tuning. Another power profile chosen while the game runs takes
// the clock away with it (a tester's word): its limit has a clock of its own then.
#include "vk.h"
#ifdef __linux__
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "cfg.h"
#include "host.h"
#include "platform/platform.h"

#define BUS_NAME "com.steampowered.SteamOSManager1"
#define BUS_PATH "/com/steampowered/SteamOSManager1"
#define BUS_GPU "com.steampowered.SteamOSManager1.GpuPerformanceLevel1"
#define BUS_TDP "com.steampowered.SteamOSManager1.TdpLimit1"

extern GfxStats gfx_counters;
int oot_place_current(char *map, size_t n, int *child);                    // oot_warp.c: the hero is in play
const char *oot_bench_value(void);                                         // oot_warp.c: a start for the benchmark
int vk_pipeline_side_file(const char *name, char *out, size_t cap);        // vk_pipeline.c: a file beside the pipelines
int vk_gpu_mhz(double *mhz);                                               // vk_gpu_clock.c: the graphics clock now

static unsigned held;            // the clock asked for, MHz; 0: the driver's own
static unsigned tdp;             // the power limit (limit_now); 0 not known
static struct Found { unsigned w, mhz, uses; } found[16];   // by power limit: the clock found there, how often it was used
static int nfound;
#define OWN_IS_BEST 1u           // as a clock found: none was better than the driver's own

static struct Found *found_at(unsigned w, int make) {
    for (int i = 0; i < nfound; i++)
        if (found[i].w == w) return &found[i];
    if (!make) return NULL;
    struct Found *f = &found[nfound < 16 ? nfound++ : 15];
    *f = (struct Found){.w = w};
    return f;
}

// systemd's busctl speaks to the session's bus; what it prints, without the line's end. 0 when it failed.
static int bus(char *out, size_t cap, const char *what, const char *iface, const char *prop, const char *type, const char *value) {
    const char *a[] = {"busctl", "--user", "--timeout=3", what, BUS_NAME, BUS_PATH, iface, prop, type, value, NULL};
    int r = plat_run(a, out, cap, 5000);
    out[strcspn(out, "\r\n")] = 0;
    return r == 0;
}

static int get_uint(const char *iface, const char *prop, unsigned *v) {   // "u 1000"
    char t[200];
    if (!bus(t, sizeof t, "get-property", iface, prop, NULL, NULL) || t[0] != 'u') return 0;
    *v = (unsigned)strtoul(t + 1, NULL, 10);
    return 1;
}

// The power limit as one number: its watts, and 1000 for each step of the machine's power profile where the service names no
// limit. A Legion Go S answers no TdpLimit there (0 W in a tester's log): its limits are the firmware's, by profile
// (/sys/firmware/acpi/platform_profile), the watts of the custom one in the kernel's list of the maker's attributes, as on the ROG
// Ally. Any user may read both.
static const char *const profiles[] = {"", "low-power", "quiet", "balanced", "balanced-performance", "performance", "custom"};
static unsigned file_uint(const char *path) {
    char line[64] = "";
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    if (!fgets(line, sizeof line, f)) line[0] = 0;
    fclose(f);
    return (unsigned)strtoul(line, NULL, 10);
}
static unsigned limit_now(void) {
    unsigned w = 0;
    if (get_uint(BUS_TDP, "TdpLimit", &w) && w) return w % 1000;
    char line[64] = "";
    FILE *f = fopen("/sys/firmware/acpi/platform_profile", "r");
    unsigned k = 0;
    if (f) {
        if (!fgets(line, sizeof line, f)) line[0] = 0;
        fclose(f);
        line[strcspn(line, "\r\n")] = 0;
        for (unsigned i = 1; i < sizeof profiles / sizeof *profiles; i++)
            if (!strcmp(line, profiles[i])) k = i;
    }
    static const char *const at[] = {"lenovo-wmi-other", "lenovo-wmi-other-0", "asus-armoury"};
    for (size_t i = 0; i < sizeof at / sizeof *at && !w; i++) {
        char p[160];
        snprintf(p, sizeof p, "/sys/class/firmware-attributes/%s/attributes/ppt_pl1_spl/current_value", at[i]);
        w = file_uint(p);
    }
    return k * 1000 + w % 1000;
}
static const char *limit_text(unsigned l, char *out, size_t cap) {
    const unsigned w = l % 1000, k = l / 1000;
    if (w) snprintf(out, cap, "%u W%s%s", w, k ? ", " : "", k ? profiles[k] : "");
    else snprintf(out, cap, "%s%s", k ? "the power profile " : "a power limit the system does not name", k ? profiles[k] : "");
    return out;
}

static int level_is(const char *want) {   // s "auto"; -1 not known
    char t[200], w[32];
    if (!bus(t, sizeof t, "get-property", BUS_GPU, "GpuPerformanceLevel", NULL, NULL) || t[0] != 's') return -1;
    snprintf(w, sizeof w, "\"%s\"", want);
    return strstr(t, w) != NULL;
}

static void side_write(void) {   // a line for each limit: the limit, the clock, the uses; then the clock held now
    char p[1024];
    if (!vk_pipeline_side_file("gpu-clocks.txt", p, sizeof p)) return;
    FILE *f = fopen(p, "wb");
    if (!f) return;
    for (int i = 0; i < nfound; i++) fprintf(f, "%u %u %u\n", found[i].w, found[i].mhz, found[i].uses);
    fprintf(f, "held %u\n", held);
    fclose(f);
}

static unsigned side_read(void) {   // the clock the last session held at its end; 0 none
    char p[1024], line[80];
    unsigned was = 0, w, mhz, uses;
    for (int i = 0; i < 600 && !vk_pipeline_side_file("gpu-clocks.txt", p, sizeof p); i++) plat_sleep_ms(50);   // the folder is named a little later
    FILE *f = vk_pipeline_side_file("gpu-clocks.txt", p, sizeof p) ? fopen(p, "rb") : NULL;
    while (f && fgets(line, sizeof line, f)) {
        if (sscanf(line, "held %u", &was) == 1) continue;
        if (sscanf(line, "%u %u %u", &w, &mhz, &uses) != 3 || !mhz) continue;
        struct Found *k = found_at(w, 1);
        k->mhz = mhz, k->uses = uses;
    }
    if (f) fclose(f);
    return was;
}

static PlatMutex hold_lock = PLAT_MUTEX_INIT;
static volatile int ending;      // the game ends: no clock is asked for any more

static int hold_locked(unsigned mhz) {
    char t[200], v[16];
    if (!mhz) {
        if (!held) return 1;
        int ok = bus(t, sizeof t, "set-property", BUS_GPU, "GpuPerformanceLevel", "s", "auto");
        held = 0;
        side_write();
        return ok;
    }
    const int first = !held;
    held = mhz;
    if (first) side_write();   // before the change: the next start undoes it when this one cannot
    snprintf(v, sizeof v, "%u", mhz);
    if (first && !bus(t, sizeof t, "set-property", BUS_GPU, "GpuPerformanceLevel", "s", "manual")) return 0;
    if (!bus(t, sizeof t, "set-property", BUS_GPU, "ManualGpuClock", "u", v)) return 0;
    if (!first) side_write();
    return 1;
}

static int hold(unsigned mhz) {
    plat_mutex_lock(&hold_lock);
    int ok = (!mhz || !ending) && hold_locked(mhz);
    plat_mutex_unlock(&hold_lock);
    return ok;
}

// SteamOS has per-application profiles: a game starts under one profile and SteamOS changes it when it detects the
// game (its manual GPU clock, its TDP). While the tuner compares clocks, a clock or level chosen outside (by SteamOS or
// the owner) ends the tuning without writing back 'auto', so their setting stays.
static volatile int outside_left;
static int outside_clock_taken(void) {
    if (ending || outside_left) return outside_left;
    unsigned now = 0;
    int taken;
    if (held) {
        taken = level_is("manual") == 0 || (get_uint(BUS_GPU, "ManualGpuClock", &now) && now != held);
    } else {
        taken = level_is("auto") == 0;
    }
    if (!taken) return 0;
    rt_log("vk: GPU clock: changed outside the game: left alone from now on");
    outside_left = 1, held = 0;
    return 1;
}

// Wait for SteamOS to apply the application's own profile before tuning or holding a clock found earlier: its profile
// must stand for a few seconds (a change restarts the wait). 0: a clock or level was chosen outside, leave it.
static int settle_profile(void) {
    tdp = limit_now();
    for (int ms = 0, stable = 0; ms < 15000 && stable < 6000;) {
        plat_sleep_ms(250), ms += 250;
        if (outside_clock_taken()) return 0;
        unsigned w = limit_now();
        if (w && w != tdp) {
            char a[64], b[64];
            rt_log("vk: GPU clock: the power limit went from %s to %s while settling", limit_text(tdp, a, sizeof a),
                   limit_text(w, b, sizeof b));
            tdp = w, stable = 0;
        } else {
            stable += 250;
        }
    }
    return !outside_clock_taken();
}

static void at_exit(void) {   // plat_exit, and a crash: the tuner's thread gives the lock back within a request
    __atomic_store_n(&ending, 1, __ATOMIC_SEQ_CST);
    for (int i = 0; i < 100; i++, plat_sleep_ms(10))
        if (plat_mutex_trylock(&hold_lock)) {
            hold_locked(0);
            plat_mutex_unlock(&hold_lock);
            return;
        }
}

// The frames of some seconds: the mean time of one, the card's busy part of it, the clock. ok: the hero was in play all along,
// and no part of it ran at under a third of the rate of the rest (a load, a page of the menu).
typedef struct { double ms, gpu, mhz; int ok; } Look;
static uint64_t frame_edge(uint64_t *frame) {   // the moment of the next present, and its number
    const uint64_t f = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    for (int i = 0; i < 200 && (*frame = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED)) == f; i++) plat_sleep_ms(1);
    return plat_now_ns();
}
static Look look(int slices) {
    enum { SLICE_MS = 250 };
    char m0[64] = "", m1[64] = "";
    int child, nf = 0;
    Look r = {.ok = oot_place_current(m0, sizeof m0, &child)};
    uint64_t f0, t0 = frame_edge(&f0), b0 = perf_gpu_busy_total(), f = f0, least = ~0ull;
    double mhz, sum = 0;
    for (int i = 0; i < slices; i++) {
        plat_sleep_ms(SLICE_MS);
        uint64_t g = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
        if (g - f < least) least = g - f;
        f = g;
        if (vk_gpu_mhz(&mhz)) sum += mhz, nf++;
    }
    uint64_t f1, t1 = frame_edge(&f1), n = f1 - f0;
    if (!oot_place_current(m1, sizeof m1, &child) || strcmp(m0, m1) || !n || least * 3 < n / (uint64_t)slices) r.ok = 0;
    if (n) r.ms = (double)(t1 - t0) / 1e6 / (double)n, r.gpu = (double)(perf_gpu_busy_total() - b0) / 1e6 / (double)n;
    if (nf) r.mhz = sum / nf;
    return r;
}

// The frame time at clock a over the one at clock b (0: the driver's own), in turns; 0 when play was interrupted or the
// service refused. b holds afterwards.
static double against(unsigned a, unsigned b) {
    double sa = 0, sb = 0;
    for (int k = 0; k < 4; k++) {
        const int is_a = k == 1 || k == 2;
        if (outside_clock_taken()) return 0;
        if (k != 2 && !hold(is_a ? a : b)) return 0;   // the third turn is the second one's clock
        if (k != 2) plat_sleep_ms(750);
        Look l = look(12);
        if (!l.ok) { if (!outside_clock_taken()) hold(b); return 0; }
        *(is_a ? &sa : &sb) += l.ms;
    }
    char na[24], nb[24];
    snprintf(na, sizeof na, "%u MHz", a), snprintf(nb, sizeof nb, "%u MHz", b);
    rt_log("vk: GPU clock: %s: %.1f ms a frame, %s: %.1f", na, sa / 2, b ? nb : "the driver's own", sb / 2);
    return sa / sb;
}

#define GAIN_FIRST 0.97     // worth leaving the driver's clocks for
#define GAIN_STEP 0.985     // worth another step
// The best clock, the driver's own having run at mean: 0 the driver's own, -1 play was interrupted.
static int climb(double mean, unsigned lo, unsigned hi) {
    static const double around[] = {1.3, 1.0, 0.8};
    unsigned best = 0, tried = 0;
    double r = 0;
    for (size_t i = 0; i < sizeof around / sizeof *around && !best; i++) {
        unsigned c = (unsigned)(mean * around[i] / 100 + 0.5) * 100;
        if (c < lo) c = (lo + 99) / 100 * 100;
        if (c > hi) c = hi / 100 * 100;
        if (c == tried) continue;
        tried = c;
        if (!(r = against(c, 0))) return outside_left ? -3 : -1;
        if (r <= GAIN_FIRST) best = c;
    }
    if (!best) return 0;
    hold(best);
    for (int step = 200; step >= 100; step /= 2) {
        int moved = 0;
        while (best + step <= hi && (r = against(best + step, best)) > 0 && r < GAIN_STEP) best += step, moved = 1, hold(best);
        if (!r) return outside_left ? -3 : -1;
        while (!moved && best >= lo + step && (r = against(best - step, best)) > 0 && r < GAIN_STEP) best -= step, hold(best);
        if (!r) return outside_left ? -3 : -1;
    }
    return (int)best;
}

// Until the owner changes something: 1 the power limit (tdp has the new one), 0 the clock or the level. A clock that is only gone, the
// level the driver's own again, is asked for once more, three times in a session: Steam sets its own profile for a game it
// starts, which can come after our clock, and so does another profile with the same limit.
static int watched(void) {
    static int again;
    for (;;) {
        plat_sleep_ms(15000);
        unsigned now = 0, clock = held;
        if (ending) return 0;
        const unsigned w = limit_now();
        if (w && w != tdp) {
            char a[64], b[64];
            rt_log("vk: GPU clock: the power limit went from %s to %s", limit_text(tdp, a, sizeof a), limit_text(w, b, sizeof b));
            tdp = w;
            if (level_is("auto") == 1) held = 0, side_write();
            else hold(0);
            return 1;
        }
        if (!clock) continue;   // the driver's own is the best at this limit
        if (level_is("auto") == 1 && again < 3 && !ending) {
            again++, held = 0;
            rt_log("vk: GPU clock: the driver's own again (a profile of the system's?): %u MHz asked for once more: %s", clock,
                   hold(clock) ? "done" : "refused");
        } else if (level_is("manual") == 0 || (get_uint(BUS_GPU, "ManualGpuClock", &now) && now != clock)) {
            if (ending) return 0;
            rt_log("vk: GPU clock: changed outside the game: left alone from now on");
            held = 0;
            side_write();
            return 0;
        }
    }
}

static int whole_rate(double ms) {   // a frame rate a limit outside the game would give
    const double fps = ms > 0 ? 1000.0 / ms : 0;
    return fps >= 9.5 && fabs(fps - round(fps)) < 0.0025 * fps;
}

// The best clock at this power limit, by the frame time in play: 0 the driver's own, -1 play was never quiet long enough, -2
// another power limit meanwhile. known: the clock found before, only to be compared with the driver's own (0: from the start).
static int tuned(unsigned known, unsigned lo, unsigned hi) {
    int said = 0;
    if (outside_clock_taken()) return -3;
    if (known) hold(known);   // held until play allows the comparison
    for (int disturbed = 0; disturbed < 20;) {
        plat_sleep_ms(3000);
        if (outside_clock_taken()) return -3;
        perf_gpu_timing_ask(1);
        Look l = look(16);
        double hz = frame_step_limit_hz();
        // nothing to win: no play, or the game's limit reached, or another's
        if (l.ok && whole_rate(l.ms)) {
            const double first = l.ms;
            l = look(16);
            if (l.ok && whole_rate(l.ms) && fabs(l.ms - first) < 0.005 * first) {
                if (!said) rt_log("vk: GPU clock: %.1f ms a frame, %.2f a second: a frame limit outside the game holds it: no comparing until it is gone", l.ms, 1000 / l.ms);
                said = 1;
                l.ok = 0;
            }
        }
        perf_gpu_timing_ask(0);
        if (!l.ok || (hz > 0 && l.ms < 1030.0 / hz)) {
            if (l.ms > 0) plat_sleep_ms(7000);
            continue;
        }
        const unsigned w = limit_now();
        if (w && w != tdp) {
            tdp = w;
            return -2;
        }
        const double mean = l.mhz > 0 ? l.mhz : (lo + hi) / 2 / 1.3;
        rt_log("vk: GPU clock: %.1f ms a frame, the card %.1f of it at %.0f MHz: %s", l.ms, l.gpu, l.mhz,
               known ? "checking the last session's clock" : "comparing the clocks around");
        if (known) {
            double r = against(known, 0);
            if (outside_left) return -3;
            if (r > 0 && r <= GAIN_FIRST) return (int)known;
            if (r > 0) known = 0;   // no longer: from the start
            else disturbed++;
            continue;
        }
        int best = climb(mean, lo, hi);
        if (best == -3) return -3;
        if (best >= 0) return best;
        hold(0);
        disturbed++;
    }
    return -1;
}

static void tune_main(void *arg) {
    const unsigned fixed = (unsigned)(uintptr_t)arg;
    unsigned lo = 0, hi = 0;
    const unsigned was = side_read();
    int level = level_is("auto");
    if (level < 0) {
        rt_log("vk: GPU clock: the driver's own: no SteamOS service here that sets it (busctl, " BUS_NAME ")");
        return;
    }
    if (!level && was) {   // left behind by a game that could not end in order
        unsigned now = 0;
        if (get_uint(BUS_GPU, "ManualGpuClock", &now) && now == was) held = was, hold(0), level = level_is("auto");
        rt_log("vk: GPU clock: the last session left %u MHz behind; %s", was, level == 1 ? "the driver's own again" : "still held");
    }
    if (level != 1) {
        rt_log("vk: GPU clock: the driver's own: a clock or level someone chose stays");
        return;
    }
    if (!get_uint(BUS_GPU, "ManualGpuClockMin", &lo) || !get_uint(BUS_GPU, "ManualGpuClockMax", &hi) || hi <= lo) {
        rt_log("vk: GPU clock: the driver's own: the service names no range of clocks");
        return;
    }
    tdp = limit_now();
    plat_on_exit(at_exit);
    if (fixed) {
        const unsigned c = fixed < lo ? lo : fixed > hi ? hi : fixed;
        rt_log("vk: GPU clock: %u MHz of %u to %u held while the game runs (REKARINA_GPU_CLOCK): %s", c, lo, hi, hold(c) ? "done" : "refused");
        while (watched()) hold(c);
        return;
    }
    if (!settle_profile()) return;
    const int counts = oot_bench_value() != NULL;   // the benchmark: with what is known, no comparing in it
    char lt[64];
    do {
        if (outside_clock_taken()) return;
        limit_text(tdp, lt, sizeof lt);
        struct Found *k = found_at(tdp, 0);
        unsigned known = k ? k->mhz : 0;
        if (known && (counts || ++k->uses % 10)) {
            if (known == OWN_IS_BEST) {
                side_write();
                rt_log("vk: GPU clock: the driver's own: a fixed one was no better at %s (REKARINA_GPU_CLOCK=tune)", lt);
            } else {
                rt_log("vk: GPU clock: %u MHz held while the game runs, found before at %s (REKARINA_GPU_CLOCK=tune): %s", known, lt,
                       hold(known) ? "done" : "refused");
            }
            continue;
        }
        if (counts) {
            rt_log("vk: GPU clock: the driver's own: nothing found yet at %s, and the benchmark compares nothing", lt);
            continue;
        }
        rt_log("vk: GPU clock: tuned in play between %u and %u MHz at %s (REKARINA_GPU_CLOCK=tune)", lo, hi, lt);
        int best = -2;
        while (best == -2) best = tuned(known == OWN_IS_BEST ? 0 : known, lo, hi);
        if (best == -3) return;
        if (best < 0) {
            rt_log("vk: GPU clock: never undisturbed for long enough: the driver's own");
            continue;
        }
        k = found_at(tdp, 1);
        k->mhz = best ? (unsigned)best : OWN_IS_BEST;
        hold((unsigned)best);
        side_write();
        if (best) rt_log("vk: GPU clock: %d MHz held while the game runs", best);
        else rt_log("vk: GPU clock: the driver's own is as good as a fixed one");
    } while (watched());
}

// vk_gpu_clock.c: gpu_clock = tune (mhz 0) or a clock.
void vk_gpu_tune_start(unsigned mhz) {
    if (!plat_thread_spawn(tune_main, (void *)(uintptr_t)mhz, "gpu clock", 0)) rt_log("vk: GPU clock: the driver's own (no thread)");
}
#endif
