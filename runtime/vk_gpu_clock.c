// The GPU's clock on the Steam Deck (Linux, AMD's kernel driver amdgpu). On the Deck the driver's automatic clocks fall
// behind this game: the frame waits on reads of GPU results, the GPU looks idle for that moment, and its clock drops for
// the next stretch of work. amdgpu lets a process ask for its stable power state through a context of its own: the
// device's render node (VK_EXT_physical_device_drm) is opened once more beside the driver's file, a context is made on
// it (AMDGPU_CTX_OP_ALLOC_CTX) and asks for the peak stable state (AMDGPU_CTX_OP_SET_STABLE_PSTATE), which the driver
// applies to the whole device. Nothing is submitted on that context, and the file stays open until the process ends:
// the driver then frees the context and puts the level back, whether the game closed or crashed. A level someone chose
// (power_dpm_force_performance_level other than auto, read from sysfs, readable by every user) is left alone.
//
// Another port of the game measured this on a Steam Deck OLED and an LCD (handheld settings, the forest outside the
// hero's house): 11.1 -> 16.2 fps and the 1 % low 6.8 -> 12.1, at the same ~15 W, the APU at its power limit there
// anyway. Here it took about 2 ms (10 %) off the GPU's time per frame and no frame off the rate: a Deck LCD on
// 2.0.7-rc.11, the forest walk, limiter off, held 37.3 / 29.2 fps (mean 33.6) against 38.2 / 29.7 (34.3) with the
// driver's clocks (GavlanWantSoul, 2026-12-01). Its long frames there wait for the game's own cycle, not for the GPU,
// and the APU's CPU and GPU share one power limit, so a GPU held at its peak only takes power from the CPU (and heat
// and battery). REKARINA_GPU_CLOCK / gpu_clock: unset or 0, the driver's own clocks; 1 the peak on any amdgpu device
// under Linux (the Deck's line says so); adaptive the standard stable state (1100 MHz on the Deck) and the peak only
// while the game waits for the GPU (vk_gpu_clock_waited, below). The ioctl's structures are written out as the kernel's
// include/uapi/drm/amdgpu_drm.h has them, so no libdrm is needed. tune, or a clock in MHz: vk_gpu_tune.c.
//
// The adaptive mode follows the Longshot project's (its gpu_clock.h Adapt, the default on the Deck there since it
// measured 1 % lows +5.1 % and frames over 50 ms 11 -> 4 against the peak held throughout; the idea of following the
// share of time spent waiting for the GPU is Ryujinx's AutoFlushCounter; ideas only, our own code): every 2 s a thread
// takes the time the game's threads spent waiting for values already submitted to the GPU; above 10 % of the look in two
// looks in a row, the peak. After 30 s at the peak it tries the standard again; when the waits bring it straight back
// (the first two looks), the next hold is twice as long, up to 240 s. A change takes the driver 5-11 ms, off any frame's
// path. Not yet measured on a Deck here: an opt-in for testers beside the driver's own clocks (2026-12-08).
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "cfg.h"
#include "host.h"
#include "vk.h"
#include "platform/platform.h"

static volatile int gc_adapt;         // 1 while the adaptive mode runs: vk_gpu_clock_waited counts
static volatile int64_t gc_wait_ns;   // the game's waits for the GPU since the last look, all threads summed

// vk_sync.c vk_sync_fence_wait / vk_sync_results_wait: a wait for a value the GPU already had ended (t0: its start). A
// value still queued for the asynchronous replay is not counted: that wait is the replay's CPU time, which the peak
// would only take power from. One relaxed load when the adaptive mode is off.
void vk_gpu_clock_waited(uint64_t t0) {
    if (!__atomic_load_n(&gc_adapt, __ATOMIC_RELAXED)) return;
    __atomic_fetch_add(&gc_wait_ns, (int64_t)(kern_now_ns() - t0), __ATOMIC_RELAXED);
}

#ifdef __linux__
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/stat.h>
#include <sys/sysmacros.h>
#include <unistd.h>

typedef struct { uint32_t op, flags, ctx_id; int32_t priority; } AmdCtxIn;   // struct drm_amdgpu_ctx_in
typedef union {                                                               // union drm_amdgpu_ctx_out
    struct { uint32_t ctx_id, pad; } alloc;
    struct { uint64_t flags; uint32_t hangs, reset_status; } state;
    struct { uint32_t flags, pad; } pstate;
} AmdCtxOut;
typedef union { AmdCtxIn in; AmdCtxOut out; } AmdCtx;                         // union drm_amdgpu_ctx
_Static_assert(sizeof(AmdCtx) == 16, "union drm_amdgpu_ctx is 16 bytes");
enum { AMD_CTX_OP_ALLOC = 1, AMD_CTX_OP_SET_STABLE_PSTATE = 6, AMD_PSTATE_STANDARD = 1, AMD_PSTATE_PEAK = 4 };
// DRM_IOWR(DRM_COMMAND_BASE + DRM_AMDGPU_CTX, union drm_amdgpu_ctx): the base 'd', the command base 0x40, the call 2
#define AMD_IOCTL_CTX _IOWR('d', 0x40 + 0x02, AmdCtx)

static int read_line(const char *path, char *out, size_t n) {
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    int ok = fgets(out, (int)n, f) != NULL;
    fclose(f);
    out[ok ? strcspn(out, "\r\n") : 0] = 0;
    return ok;
}

// What the clocks were while a place of the benchmark counted (oot_warp.c bench_tick): on a handheld the processor and the
// graphics share one power limit, and a tester's report said how long each took a frame but not at which clock. A thread
// reads the kernel's own files twice a second: every logical processor's clock, and for amdgpu the graphics clock, the
// power drawn and its limit (the whole chip's on an APU, the card's else). Files a system does not have are left out.
static struct {
    PlatMutex lk;
    int on, up, n, ng, nw;
    int hold, bound;   // vk_power_bound
    double cpu, top, gpu, watt, cap;   // sums over the looks: MHz, MHz, MHz, W; the limit as last read
} cw = {.lk = PLAT_MUTEX_INIT};
static char cw_dev[64], cw_mon[160];   // the device's folder in sysfs (vk_gpu_clock_hold), its hwmon folder

static int read_num(const char *dir, const char *name, double *v) {
    char path[224], t[48];
    snprintf(path, sizeof path, "%s/%s", dir, name);
    if (!read_line(path, t, sizeof t)) return 0;
    char *end;
    *v = strtod(t, &end);
    return end != t;
}

static void cw_find(char *out, size_t n) {   // the device's hwmon folder
    char path[96];
    snprintf(path, sizeof path, "%s/hwmon", cw_dev);
    DIR *d = cw_dev[0] ? opendir(path) : NULL;
    for (struct dirent *e; d && !out[0] && (e = readdir(d));)
        if (!strncmp(e->d_name, "hwmon", 5) && strlen(e->d_name) < 24) snprintf(out, n, "%s/%.23s", path, e->d_name);
    if (d) closedir(d);
}

int vk_gpu_mhz(double *mhz) {   // the graphics clock now (vk_gpu_tune.c, its one thread)
    static char mon[160];
    double hz;
    if (!mon[0]) cw_find(mon, sizeof mon);
    if (!mon[0] || !read_num(mon, "freq1_input", &hz)) return 0;
    *mhz = hz / 1e6;
    return 1;
}

static void cw_main(void *arg) {
    (void)arg;
    cw_find(cw_mon, sizeof cw_mon);
    int cpus = (int)plat_cpu_count();
    for (;; plat_sleep_ms(500)) {
        int on = __atomic_load_n(&cw.on, __ATOMIC_ACQUIRE);
        if (!on && !__atomic_load_n(&cw.hold, __ATOMIC_RELAXED)) continue;
        double sum = 0, top = 0, v, g = 0, w = 0, cap = 0;
        int k = 0;
        for (int i = 0; on && i < cpus; i++) {
            char dir[64];
            snprintf(dir, sizeof dir, "/sys/devices/system/cpu/cpu%d/cpufreq", i);
            if (!read_num(dir, "scaling_cur_freq", &v)) continue;   // kHz
            k++, sum += v / 1e3, top = v / 1e3 > top ? v / 1e3 : top;
        }
        int hg = cw_mon[0] && read_num(cw_mon, "freq1_input", &g);   // Hz
        int hw = cw_mon[0] && (read_num(cw_mon, "power1_average", &w) || read_num(cw_mon, "power1_input", &w));   // uW
        if (hw && !read_num(cw_mon, "power1_cap", &cap)) cap = 0;
        __atomic_store_n(&cw.bound, hw && cap > 0 && w >= 0.93 * cap, __ATOMIC_RELAXED);
        plat_mutex_lock(&cw.lk);
        if (cw.on) {
            if (k) cw.n++, cw.cpu += sum / k, cw.top += top;
            if (hg) cw.ng++, cw.gpu += g / 1e6;
            if (hw) cw.nw++, cw.watt += w / 1e6, cw.cap = cap / 1e6;
        }
        plat_mutex_unlock(&cw.lk);
    }
}

// 1 while the chip draws all the power it may (a Steam Deck in the field: 14.9 W of 15): what the graphics part does not
// take then goes to the processor's clocks, and the other way round. Asked by frame_rate.c dyn_present, for an integrated
// graphics part only; the first call starts the looks, one that wants none (want 0) ends them.
int vk_power_bound(int want) {
    if (want != __atomic_load_n(&cw.hold, __ATOMIC_RELAXED)) {
        plat_mutex_lock(&cw.lk);
        cw.hold = want, cw.bound = 0;
        if (want && !cw.up) cw.up = plat_thread_spawn(cw_main, NULL, "clock watch", 0) ? 1 : -1;
        plat_mutex_unlock(&cw.lk);
    }
    return want && __atomic_load_n(&cw.bound, __ATOMIC_RELAXED);
}

// on: the count begins. Else it ends, and out gets ", processor 2.90 GHz (its fastest core 3.40), graphics 1.10 GHz,
// 14.8 W of 15", or nothing where the system says none of it.
void vk_clock_watch(int on, char *out, size_t n) {
    if (out && n) *out = 0;
    plat_mutex_lock(&cw.lk);
    if (on) {
        cw.n = cw.ng = cw.nw = 0, cw.cpu = cw.top = cw.gpu = cw.watt = cw.cap = 0;
        if (!cw.up) cw.up = plat_thread_spawn(cw_main, NULL, "clock watch", 0) ? 1 : -1;
    } else if (out && n) {
        size_t l = 0;
#define CW_ADD(...) do { int k_ = l < n ? snprintf(out + l, n - l, __VA_ARGS__) : 0; if (k_ > 0) l += (size_t)k_; } while (0)
        if (cw.n) CW_ADD(", processor %.2f GHz (its fastest core %.2f)", cw.cpu / cw.n / 1e3, cw.top / cw.n / 1e3);
        if (cw.ng) CW_ADD(", graphics %.2f GHz", cw.gpu / cw.ng / 1e3);
        if (cw.nw) CW_ADD(", %.1f W", cw.watt / cw.nw);
        if (cw.nw && cw.cap > 0) CW_ADD(" of %.0f", cw.cap);
#undef CW_ADD
    }
    __atomic_store_n(&cw.on, on, __ATOMIC_RELEASE);
    plat_mutex_unlock(&cw.lk);
}

enum { GC_LOOK_MS = 2000, GC_SHARE_PCT = 10, GC_HOLD_S = 30, GC_HOLD_MAX_S = 240 };
typedef struct {
    int peak;          // the state: 0 the standard, 1 the peak
    int over;          // looks in a row above GC_SHARE_PCT, at the standard
    int hold_s;        // the time at the peak before the next try of the standard
    int at_peak_ms;    // time at the peak since the move
    int tried;         // a try of the standard is on: since_try looks since it
    int since_try;
} GcRule;

// One look of GC_LOOK_MS; share: the percent of it the game waited for the GPU. Returns the state to hold.
static int gc_look(GcRule *r, double share) {
    if (r->peak) {
        r->at_peak_ms += GC_LOOK_MS;
        if (r->at_peak_ms >= r->hold_s * 1000) r->peak = 0, r->over = 0, r->tried = 1, r->since_try = 0;
        return r->peak;
    }
    r->over = share > GC_SHARE_PCT ? r->over + 1 : 0;
    if (r->tried) r->since_try++;
    if (r->over >= 2) {   // straight back after a try (its first two looks): the hold doubles; else the first hold
        int back = r->tried && r->since_try <= 2;
        r->hold_s = back ? (r->hold_s * 2 < GC_HOLD_MAX_S ? r->hold_s * 2 : GC_HOLD_MAX_S) : GC_HOLD_S;
        r->peak = 1, r->over = 0, r->at_peak_ms = 0, r->tried = 0;
    } else if (r->tried && r->since_try > 2) {
        r->tried = 0;
    }
    return r->peak;
}

static int gc_fd = -1;
static uint32_t gc_ctx;

static int gc_set(uint32_t state) {
    AmdCtx a = {.in = {.op = AMD_CTX_OP_SET_STABLE_PSTATE, .ctx_id = gc_ctx, .flags = state}};
    return ioctl(gc_fd, AMD_IOCTL_CTX, &a) == 0;
}

static void gc_main(void *arg) {
    (void)arg;
    GcRule r = {.hold_s = GC_HOLD_S};
    uint64_t t = kern_now_ns();
    __atomic_exchange_n(&gc_wait_ns, 0, __ATOMIC_RELAXED);
    for (;;) {
        plat_sleep_ms(GC_LOOK_MS);
        uint64_t now = kern_now_ns();
        int64_t w = __atomic_exchange_n(&gc_wait_ns, 0, __ATOMIC_RELAXED);
        double share = now > t ? 100.0 * (double)w / (double)(now - t) : 0.0;
        t = now;
        int was = r.peak;
        if (gc_look(&r, share) == was) continue;
        uint64_t c0 = kern_now_ns();
        if (!gc_set(r.peak ? AMD_PSTATE_PEAK : AMD_PSTATE_STANDARD)) {
            rt_log("vk: GPU clock: adaptive: amdgpu refused the %s power state (%s); the state stays as it was",
                   r.peak ? "peak" : "standard", strerror(errno));
            __atomic_store_n(&gc_adapt, 0, __ATOMIC_RELAXED);
            return;
        }
        if (r.peak)
            rt_log("vk: GPU clock: adaptive: the peak (the game waited for the GPU %.0f %% of the last 2 s; next try of "
                   "the standard in %d s; the change took %.1f ms)", share, r.hold_s, (kern_now_ns() - c0) / 1e6);
        else
            rt_log("vk: GPU clock: adaptive: the standard again (a try after %d s at the peak; the change took %.1f ms)",
                   r.hold_s, (kern_now_ns() - c0) / 1e6);
    }
}

void vk_gpu_clock_hold(VkPhysicalDevice pd, int drm_ext) {
    VkPhysicalDeviceProperties p;
    vkGetPhysicalDeviceProperties(pd, &p);
    VkPhysicalDeviceDrmPropertiesEXT node = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRM_PROPERTIES_EXT};
    if (drm_ext) {
        VkPhysicalDeviceProperties2 p2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, .pNext = &node};
        vkGetPhysicalDeviceProperties2(pd, &p2);
        if (node.hasRender)   // vk_clock_watch
            snprintf(cw_dev, sizeof cw_dev, "/sys/dev/char/%lld:%lld/device", (long long)node.renderMajor, (long long)node.renderMinor);
    }
    const char *want = cfg_get("REKARINA_GPU_CLOCK");
    if (want && (!strcmp(want, "tune") || atoi(want) >= 100)) {   // vk_gpu_tune.c: SteamOS's service, any handheld it knows
        void vk_gpu_tune_start(unsigned mhz);
        if (p.vendorID == 0x1002 && p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) vk_gpu_tune_start((unsigned)atoi(want));
        return;
    }
    int set = want && *want, on = set && strcmp(want, "0") && strcmp(want, "off");
    int adapt = on && !strcmp(want, "adaptive");
    int deck_apu = strstr(p.deviceName, "Custom GPU 0405") || strstr(p.deviceName, "Custom GPU 0932");
    int deck = deck_apu || (!strcmp(cfg_device_profile(), "deck") && p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU);
    if (p.vendorID == 0x1002 && deck && !on) {
        rt_log("vk: GPU clock: the driver's own (REKARINA_GPU_CLOCK=1 holds amdgpu's peak power state, =adaptive the "
               "standard and the peak while the game waits for the GPU)");
        return;
    }
    if (p.vendorID != 0x1002 || !on) return;   // no line: another vendor, or off
    // Only the Deck's own chips are asked for a fixed state: other handhelds (a Ryzen Z1 Extreme's) have switched
    // themselves off when a program asked amdgpu for the peak one (another port's report, 2026-12-21). =force asks all.
    if (!deck_apu && strcmp(want, "force")) {
        rt_log("vk: GPU clock: the driver's own (REKARINA_GPU_CLOCK is for the Steam Deck's chip; this one is %s)", p.deviceName);
        return;
    }
    if (!node.hasRender) {
        rt_log("vk: GPU clock: the driver's own (the device's render node is not known: no VK_EXT_physical_device_drm)");
        return;
    }
    char path[128], level[48] = "", now[48] = "", dev[48];
    snprintf(path, sizeof path, "/sys/dev/char/%lld:%lld/device/power_dpm_force_performance_level",
             (long long)node.renderMajor, (long long)node.renderMinor);
    if (!read_line(path, level, sizeof level) || strcmp(level, "auto")) {
        rt_log("vk: GPU clock: the driver's own (the power level is %s, not auto: a level someone chose stays)",
               level[0] ? level : "not readable");
        return;
    }
    snprintf(dev, sizeof dev, "/dev/dri/renderD%lld", (long long)node.renderMinor);
    int fd = open(dev, O_RDWR | O_CLOEXEC);
    struct stat st;
    if (fd < 0 || fstat(fd, &st) || !S_ISCHR(st.st_mode) ||
        st.st_rdev != makedev((unsigned)node.renderMajor, (unsigned)node.renderMinor)) {
        rt_log("vk: GPU clock: the driver's own (%s is not the device's render node: %s)", dev,
               fd < 0 ? strerror(errno) : "another device");
        if (fd >= 0) close(fd);
        return;
    }
    AmdCtx a = {.in = {.op = AMD_CTX_OP_ALLOC}};
    if (ioctl(fd, AMD_IOCTL_CTX, &a)) {
        rt_log("vk: GPU clock: the driver's own (no amdgpu context on %s: %s)", dev, strerror(errno));
        close(fd);
        return;
    }
    gc_fd = fd, gc_ctx = a.out.alloc.ctx_id;
    if (!gc_set(adapt ? AMD_PSTATE_STANDARD : AMD_PSTATE_PEAK)) {
        rt_log("vk: GPU clock: the driver's own (amdgpu refused the %s power state: %s)", adapt ? "standard" : "peak",
               strerror(errno));
        close(fd);   // the context with it
        gc_fd = -1;
        return;
    }
    read_line(path, now, sizeof now);   // fd stays open, and the context on it, until the process ends
    if (!adapt) {
        rt_log("vk: GPU clock: amdgpu's peak power state held while the game runs (REKARINA_GPU_CLOCK; the power level "
               "auto -> %s); REKARINA_GPU_CLOCK=0 leaves the clocks to the driver", now[0] ? now : "not read");
        return;
    }
    __atomic_store_n(&gc_adapt, 1, __ATOMIC_RELAXED);
    if (!plat_thread_spawn(gc_main, NULL, "gpu clock", 0)) {
        __atomic_store_n(&gc_adapt, 0, __ATOMIC_RELAXED);
        rt_log("vk: GPU clock: amdgpu's standard power state held (no thread for the adaptive mode; the power level auto "
               "-> %s)", now[0] ? now : "not read");
        return;
    }
    rt_log("vk: GPU clock: adaptive: amdgpu's standard power state, the peak while the game waits for the GPU "
           "(REKARINA_GPU_CLOCK=adaptive; the power level auto -> %s); =0 leaves the clocks to the driver",
           now[0] ? now : "not read");
}
#else
void vk_gpu_clock_hold(VkPhysicalDevice pd, int drm_ext) {
    (void)pd, (void)drm_ext;
}
void vk_clock_watch(int on, char *out, size_t n) {   // Linux's files alone
    (void)on;
    if (out && n) *out = 0;
}
#endif
