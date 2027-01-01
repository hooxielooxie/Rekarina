// Adapted from MacNativeGames games/totk/runtime/game_patches.c @ ebe621d (MIT, Copyright (c) 2026 MacNativeGames
// contributors): runtime_frame_step_update (2338bb0: no 1/120 s floor) and the speed survey's player chain
// (world_survey.c player_actor).
// Frame rate: the frame limit and the real-time frame step, the host half of the patch sets fps60, realtime and cloth
// (build tables patches-v121.txt, patches-v143.txt).
//
// TotK's adaptive present-interval controller (main+0x8f26c8) turns the main thread's measured work into a number of
// 60 Hz ticks clamped to [minimum, maximum]; shipping data sets the minimum to 2 (30 fps), the set fps60 lowers it to
// 1. The controller still raises the interval when a frame does not fit. Shipping code then steps the game by whole
// vsyncs (VFR step main+0x7ede6c: ratio = interval * 0.5, seconds = interval / 60; global ratio at main+0x8f2394), so
// game speed is right only when frames take exactly their interval. With the set realtime both read the patch page
// instead: +0 ratio = seconds * 30, +4 seconds (1.4.3: +8 interval = seconds * 60, the producer's nominal interval
// before its half-step coefficient), the moving average of the last 5 display intervals, at most 1/15 s
// (slower frames slow the game down, as on the console) and at least 1/240 s, so a higher frame-rate cap only changes
// the pacer (frame_step_cap_ns, REKARINA_FPS_LIMIT). The set cloth gives hair and cloth the same clock and needs realtime.
//
// The floor: with a shorter step (ratio below 0.125) 1.4.3 aborts within seconds of some save loads (issue #241, a
// 280 Hz monitor): Havok's hkDefaultMemoryImpl reports "Out of memory" for the buffer the physics pre-solve (profiler
// scope "TtPreSolve") resizes in main+0x1261630. Forced steps on the Depths save: 1/240 s plays, 1/244 s and shorter
// abort; the field, sky island and fight saves play at 1/280 s, the town save aborts after about 800 frames. The
// same short steps also crash a physics worker reading that buffer's contacts: an access violation in main+0x1292560
// or its caller main+0x1286870 (narrowphase contact setup, reached from the grid task main+0x12f1ea0), reading a
// Havok body's shape at body+0x78 as null or garbage (issues #29 and #92, 240 Hz monitors with fps_limit = display).
// Steps drawn from 1/252..1/230 s crash the Depths load there in seconds; 1/240..1/230 s plays. The frame limit
// stops at 240 too (LIMIT_MAX_HZ), so the floor only catches the average dipping under 1/240 s at that limit: a
// present late by less than a period keeps the pacer's phase (nvn_api_obj.c, pace), so the next display interval is
// shorter than the period. No limit makes the game run slower than the clock.
//
// OoT is another program with another physics build and takes far shorter steps: forced steps of 1/480 and 1/1000 s
// (REKARINA_STEP_TEST_HZ) play all places of the benchmark. Its floor and its highest limit are 1/1000 s, which is
// what "no limit" means there: a frame of the game takes longer than that on any PC.
//
// The sample is the display time the pacer gives each present (nvnQueuePresentTexture), so the step follows the
// frames as shown, pacing waits included. With the step on, the pacer ignores the game's interval and holds a frame
// only to the frame limit (nvn_api_obj.c present_period): the controller's 2 or 3 vsyncs would only add latency. The
// vsync event stays at 60 Hz whatever the limit: the game does not wait for it each frame (1.4.3 shows its title at 144
// fps with the event at 60 Hz).
// One 64-bit and one 32-bit store per present; the guest reads the floats on its own threads, and each stays finite
// and in range whichever store it sees.
//
// The world clock (frame_step_world_us) sums the steps from the first present that finds the player actor away from
// the origin, where the title screen keeps it: the end of the first save load. Recorded and scripted input
// (input.c) runs on it, so a replay presses at the same game time at any frame rate and after a first load of any
// length; a later load (fast travel) still shifts what follows by its length.
//
// REKARINA_TRACE=perf adds a line per 120 presents: fps, the game seconds stepped against wall seconds, and with
// REKARINA_SPEED_PROBE=1 the player's position and ground speed (an independent check: the hero runs at the same speed at
// any frame rate when game time follows wall time).
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "gfx.h"
#include "host.h"
#include "input.h"
#include "input_map.h"
#include "pacelog.h"   // DEBUG-PACELOG
#include "layout.h"
#include "platform/platform.h"

#define STEP_SAMPLES 5
// OoT was capped at 1/30 s from 2026-11-06: with steps up to 1/15 s (the forest house at 15-25 fps) 11 of 13 runs
// crashed at the camera turn (main+0xc938d0, an empty resource slot). The same evening patch set resguard sent that
// read to the function's own invalid-handle path, and the cap stayed: a PC under 30 fps ran the game in slow motion
// (players on a GTX 1650 SUPER and an RTX 3050 laptop in the field and the Market), where another port of the game
// keeps its speed down to 15 fps. Both games now take steps up to 1/15 s; a slower frame still slows the game down.
#define STEP_MAX_DEFAULT (1.0 / 15.0)
static double STEP_MAX_S = STEP_MAX_DEFAULT;   // longest step; a longer frame slows the game down
#define STEP_RESET_S 0.25          // a gap this long (loading, a debugger) restarts the average
#define STEP_FIRST_S (1.0 / 60.0)
#ifdef GAME_OOT
#define LIMIT_MAX_HZ 1000          // the most frames a second any limit gives: 1 / the shortest step the game takes
#else
#define LIMIT_MAX_HZ 240           // a shorter step makes the game's physics run out of memory
#endif
#define STEP_MIN_S (1.0 / LIMIT_MAX_HZ)   // shortest step

static _Atomic uint64_t *step_word;   // patch page +0: ratio (low float), seconds (high float)
static double step_now = STEP_FIRST_S;   // the step the patch page holds: what the game steps each frame
static double step_test;   // REKARINA_STEP_TEST_HZ=<rate>: in play the steps are around 1/rate s, for what a rate this PC cannot reach does
static _Atomic uint32_t *step_interval;   // patch page +8: seconds * 60 (patches-v143.txt realtime)
static uint64_t last_ns;
static double samples[STEP_SAMPLES];
static unsigned sample_count, sample_next;

static void step_store(float seconds) {
    step_now = seconds;
    float ratio = seconds * 30.0f, interval = seconds * 60.0f;
    uint32_t lo, hi, iv;
    memcpy(&lo, &ratio, 4);
    memcpy(&hi, &seconds, 4);
    memcpy(&iv, &interval, 4);
    atomic_store_explicit(step_word, (uint64_t)lo | (uint64_t)hi << 32, memory_order_release);
    atomic_store_explicit(step_interval, iv, memory_order_release);
}

static void frame_limit_live(void);

void frame_step_init(void) {
    int fps60 = rt_patch_set("fps60"), realtime = rt_patch_set("realtime"), cloth = rt_patch_set("cloth");
    if (realtime < 0) {
        rt_log("frame rate: no patch table, shipping 30 fps whole-vsync steps");
        return;
    }
    if (!rt_patch_enabled(realtime) && rt_patch_enabled(cloth)) {
        rt_patch_disable(cloth);
        rt_log("frame rate: cloth clock off, it needs the real-time step (REKARINA_REALTIME=0)");
    }
    {   // DEBUG-STEPMAX: REKARINA_STEP_MAX_FPS=<rate>: the longest step is 1/rate s (A/B of STEP_MAX_DEFAULT)
        const char *e = cfg_get("REKARINA_STEP_MAX_FPS");
        if (e && atoi(e) > 0) STEP_MAX_S = 1.0 / atoi(e), rt_log("frame rate: longest step 1/%d s (REKARINA_STEP_MAX_FPS)", atoi(e));
    }
    {
        const char *e = cfg_get("REKARINA_STEP_TEST_HZ");
        if (e && atoi(e) > 0) step_test = 1.0 / atoi(e), rt_log("frame rate: in play the steps are around 1/%d s, whatever the frames take (REKARINA_STEP_TEST_HZ)", atoi(e));
    }
    if (rt_patch_enabled(realtime)) {
        step_word = (_Atomic uint64_t *)rt_patch_page();
        step_interval = (_Atomic uint32_t *)((uint8_t *)rt_patch_page() + 8);
        step_store((float)STEP_FIRST_S);
    }
    frame_limit_live();   // REKARINA_FPS_LIMIT decides the set fps60 from the start
    char how[96] = "whole-vsync steps";
    if (step_word)
        snprintf(how, sizeof how, "real-time step (5-frame average of display intervals, at most 1/%.0f s)", 1.0 / STEP_MAX_S);
    rt_log("frame rate: present interval %s, %s",
           fps60 < 0 ? "the game's own" : rt_patch_enabled(fps60) ? "1..3 (above 30 fps)" : "2..3 (shipping 30 fps)", how);
}

int frame_step_realtime(void) { return step_word != NULL; }
double frame_step_now(void) { return step_now; }   // DEBUG-PACELOG: the step the patch page holds

// The frame limit (menu, REKARINA_FPS_LIMIT, live): any whole rate from 30 up, none (no limit), display (the refresh rate
// of the window's monitor) or half (half of that). No limit goes over LIMIT_MAX_HZ, the rate of the shortest step the
// game takes (STEP_MIN_S); a higher number gives it. Unset, the older REKARINA_FPS60=0 still means 30. A limit of 30 switches the set
// fps60 off (the shipping minimum interval 2), every other limit switches it on; the controller reads its minimum
// interval from the patched sites each frame. With the real-time step the pacer holds frames to the limit; above 60
// only the pacer changes, as the step's floor is the limit's ceiling. Without it the game steps whole 60 Hz vsyncs and the pacer
// follows the game's interval, so the limit stops at 60.
#define LIMIT_MIN_HZ 30
static int fps60_set = -2;
static unsigned limit_seen;
static int limit_read;
static int limit_hz = -1;   // 0: display; -1 before the first read
static int limit_div = 1;   // with limit_hz 0: the monitor's rate divided by this (2: REKARINA_FPS_LIMIT=half)

static int limit_parse(void) {
    const char *e = cfg_get("REKARINA_FPS_LIMIT"), *old = cfg_get("REKARINA_FPS60");
#ifdef GAME_OOT
    if (!e || !*e) return 0;   // OoT: unset is the monitor's rate, cfg.c's default
#endif
    if (!e || !*e) return old && !strcmp(old, "0") ? 30 : 60;
    if (!strcmp(e, "display")) return 0;
    if (!strcmp(e, "half")) return -2;   // half the monitor's rate (frame_limit_live)
    if (!strcmp(e, "none")) return LIMIT_MAX_HZ;
    char *end;
    long n = strtol(e, &end, 10);
    if (!*end && n > LIMIT_MAX_HZ) {
        rt_log("frame rate: REKARINA_FPS_LIMIT=%s is above %d, the shortest step the game takes; %d", e,
               LIMIT_MAX_HZ, LIMIT_MAX_HZ);
        return LIMIT_MAX_HZ;
    }
    if (!*end && n >= LIMIT_MIN_HZ) return (int)n;
    rt_log("frame rate: REKARINA_FPS_LIMIT=%s is not %d..%d, none, display or half; 60", e, LIMIT_MIN_HZ, LIMIT_MAX_HZ);
    return 60;
}

static void frame_limit_live(void) {
    unsigned v = cfg_version();
    if (limit_read && v == limit_seen) return;
    limit_read = 1;
    limit_seen = v;
    oe_mode_live();   // the console mode changes with the settings too (ov_system.c)
    int hz = limit_parse(), div = 1;
    if (hz == -2) hz = 0, div = 2;
    if (hz == limit_hz && div == limit_div) return;
    limit_hz = hz, limit_div = div;
    if (div > 1) rt_log("frame rate: limit half the monitor's rate");
    if (fps60_set == -2) fps60_set = rt_patch_set("fps60");
    if (fps60_set >= 0) rt_patch_switch(fps60_set, hz != 30);
    if ((hz > 60 || hz == 0) && !step_word)
        rt_log("frame rate: limits above 60 need the real-time step (REKARINA_REALTIME=1); 60 fps");
    else if (hz == LIMIT_MAX_HZ) rt_log("frame rate: no limit");
    else if (hz) rt_log("frame rate: limit %d fps", hz);
    else if (gfx_window_refresh_hz() > 0) rt_log("frame rate: limit at the monitor's refresh rate (%.3f Hz now)", gfx_window_refresh_hz());
    else rt_log("frame rate: limit at the monitor's refresh rate (60 until the window measures it)");
}


// REKARINA_MOVIE_FPS (default 60, 0 off): the frame rate while a movie plays. A movie's event script counts the game's updates
// as 60 Hz frames whatever the step: above 60 fps its narration lines start early, over one another, and the closing
// fade to black comes long before the movie ends and hides it; below it (a player's 30 fps limit) the script runs at half
// speed against the movie and its sound, which stalls the opening movie. So a movie plays at this rate whatever the limit
// says, a lower one included. The movies are 60 fps, so the rate shows the same pictures.
__attribute__((weak)) int codec_movie_live(void) { return 0; }
static int movie_cap_hz(void) {
    static int hz = -1;
    if (hz < 0) {
        const char *e = cfg_get("REKARINA_MOVIE_FPS");
        hz = e && *e ? atoi(e) : 60;
        if (hz && hz < LIMIT_MIN_HZ) hz = 60;
    }
    if (!hz || !codec_movie_live()) return 0;
    static int logged;
    if (logged++ < 3) rt_log("frame rate: a movie plays: %d fps until it ends, whatever the limit (REKARINA_MOVIE_FPS)", hz);
    return hz;
}

// REKARINA_PAGE_FPS (default 60, 0 off): the frame rate while a page of the game is open, a screen that draws no 3D scene
// while the game loads no map (the item picker, the pause screens, the log of a talk). The game's own transitions out
// of such a page take a 60 Hz tick of game time: closing the item picker draws its backdrop's fade with no world under it
// until a whole tick has passed, so at small real-time steps (200 fps: a quarter tick) that tick was several dark frames
// before the world came back (MozkoMor; the console and another port show none). With whole ticks on the page the
// transition ends in the update that starts it: the flash watch found the dark frames at a 240 fps limit (2 frames,
// luma 21 against 53) and none at a 60 fps limit or with the game's fixed step, same save, same presses (2026-12-01).
// The step is the average of the last five display intervals, so it is a whole tick by the time a page closes.
// A page is told by the render passes the replay began since the last present: the picker records 8 a frame, the pause
// screens 8 to 20, a scene 80 to 400 (548 flight recordings, 2026-12-01); inside a scene no frame went under PAGE_PASSES
// but in runs of 40 and more, the pages and loading screens. vk_texture_scene_in_frame does not serve: the picker's
// item pictures make it 111 first texture lookups a submission, over its 24.
#define PAGE_PASSES 32
#define PAGE_FRAMES 3   // frames in a row under PAGE_PASSES before the cap
uint64_t vk_exec_passes_ever(void);   // vk_exec.c
int oot_map_loading(void);            // oot_warp.c (vk_texture.c's weak one says -1, unknown, elsewhere)
static int page_cap_hz(void) {
    static int hz = -1;
    static uint64_t seen, passes, quiet;   // the frame last looked at, the pass count then, frames in a row under PAGE_PASSES
    if (hz < 0) {
        const char *e = cfg_get("REKARINA_PAGE_FPS");
        hz = e && *e ? atoi(e) : 60;
        if (hz && hz < LIMIT_MIN_HZ) hz = 60;
    }
    if (!hz) return 0;
    uint64_t f = gfx_stats().frames;
    if (f != seen) {
        uint64_t p = vk_exec_passes_ever(), dp = p - passes;
        quiet = dp < PAGE_PASSES ? quiet + 1 : 0;
        seen = f, passes = p;
    }
    if (quiet < PAGE_FRAMES || oot_map_loading() != 0) return 0;
    static int logged;
    if (logged++ < 3) rt_log("frame rate: a page of the game is open (no scene, no map loading): %d fps until the scene is back "
                             "(REKARINA_PAGE_FPS)", hz);
    return hz;
}

// The benchmark measures what the PC does, not the frame limit: while it runs there is none (LIMIT_MAX_HZ), and
// the player's limit holds again when the game starts again for play after it (a tester's 60 fps cap on a Deck read
// as 60 in every place). The display's own wait (vk_present = fifo) still counts: that one is the player's choice of
// picture. oot_warp.c says whether it runs; other games have no benchmark.
__attribute__((weak)) int oot_bench_running(void) { return 0; }

// Frame generation shows two or more frames for each the game draws: AMD's two, DLSS's multiplier (vk_dlssg.c
// REKARINA_FRAMEGEN_MULT). Every limit counts the game's own frames, the monitor's rate included, and the screen gets
// that many times as many: a limit of 60 draws 60 and shows 120 at 2x, on a 60 Hz monitor too, where the game's own
// 60 frames keep the input as quick as without generation (the project's owner, 2026-12-17: a limit of 60 drew 30
// with generation on, which doubled the delay of every input). What the display cannot show of the generated frames
// its presentation drops or waits for (V-Sync then holds the game to what fits). From 2.0 to 2.0.12-rc.3 every limit
// counted the screen's frames; before 2.0 only AMD's generation was counted.
uint64_t frame_step_cap_ns(void) {
    frame_limit_live();
    double hz = limit_hz ? limit_hz : gfx_window_refresh_hz() / limit_div;
    if (hz < LIMIT_MIN_HZ) hz = limit_div > 1 && hz > 0 ? LIMIT_MIN_HZ : 60;   // display rate unknown (no window yet)
    if (hz > LIMIT_MAX_HZ) hz = LIMIT_MAX_HZ;
    if (oot_bench_running()) {
        static int said;
        if (!said++) rt_log("frame rate: the benchmark runs without the frame limit (%.0f fps set)", hz);
        hz = LIMIT_MAX_HZ;
    }
    int mhz = movie_cap_hz();
    if (mhz) hz = mhz;   // above or below: the movie's script keeps its own 60 Hz count (movie_cap_hz)
    int phz = page_cap_hz();
    if (phz && phz < hz) hz = phz;   // only lowers: a page at a 30 or 45 fps limit stays at it
    return (uint64_t)(1e9 / hz + 0.5);
}

// The frame rate the limit gives the game, for the performance overlay: the setting, the monitor's rate for "display", 60
// at most without the real-time step (the game's own frames, frame generation or not); 0 before the first frame read
// the setting.
double frame_step_limit_hz(void) {
    int hz = limit_hz;
    if (hz < 0) return 0;
    double r = hz ? hz : gfx_window_refresh_hz() / limit_div;
    if (r < LIMIT_MIN_HZ) r = limit_div > 1 && r > 0 ? LIMIT_MIN_HZ : 60;
    return !step_word && r > 60 ? 60 : r > LIMIT_MAX_HZ ? LIMIT_MAX_HZ : r;
}

// The scene's scale of the game's 1440-line picture while the fixed path runs (recomp/patches-oot-v111.txt, set res_fixed): the
// DLSS mode's share when DLSS or FSR 3.1 runs, else the whole picture (render_scale and REKARINA_SCENE_SCALE lower it).
int vk_dlaa_available(void), vk_dlaa_fsr1(void);
__attribute__((weak)) int vk_power_bound(int want) { return (void)want, 0; }   // vk_gpu_clock.c (Linux)
static int dyn_pct;   // REKARINA_DYNAMIC_SCALE's scene size now, percent of the picture; 0: the setting's own
// The settings' share; *follow: whether the dynamic scale may go below it (dyn_present).
static double settings_share(int *follow) {
    // The mode's share only where an upscaler runs (vk_dlaa_available: DLSS or FSR loaded at start). On a card
    // without DLSS and taa = dlss, or with taa = fsr3 and no AMD library, the scene stayed at 67 % or less with only
    // the game's own scaler to bring it back: a soft picture the menu gave no reason for.
    if (vk_dlaa_available() && cfg_bool("REKARINA_DLAA")) {
        const char *m = cfg_value("REKARINA_DLSS");
        *follow = vk_dlaa_fsr1();
        return !strcmp(m, "quality") ? 2.0 / 3 : !strcmp(m, "balanced") ? 0.58 : !strcmp(m, "performance") ? 0.5
             : !strcmp(m, "ultra_performance") ? 1.0 / 3 : 1.0;
    }
    // Without DLSS the scene has the picture's size, 2560x1440: at the 0.625 the console mostly picks (1600x900) the
    // game's own scaler left the base picture soft. render_scale = 50..100 in rekarina.ini lowers it for slower cards;
    // REKARINA_SCENE_SCALE (a share, 0.25..1) is the test override.
    const char *e = cfg_get("REKARINA_SCENE_SCALE"), *r = cfg_value("REKARINA_RENDER_SCALE");
    double s = e && *e ? atof(e) : r && *r >= '0' && *r <= '9' ? atof(r) / 100.0 : 1.0;
    *follow = 1;
    return s < 0.25 ? 0.25 : s > 1.0 ? 1.0 : s;
}
static double scene_share(void) {
    int follow, dyn = __atomic_load_n(&dyn_pct, __ATOMIC_RELAXED);
    double s = settings_share(&follow);
    return follow && dyn && dyn / 100.0 < s ? dyn / 100.0 : s;
}

// The scene's share of the game's picture where the fixed path sets it (OoT), else 0: the overlay's "3D
// scene" line, for which res_sizes has only placeholders in a build without scene patch sets.
double res_fixed_scene_share(void) {
    static int set = -2;
    if (set == -2) set = rt_patch_set("res_fixed");
    return set < 0 ? 0.0 : scene_share();
}

// REKARINA_DYNAMIC_SCALE=<percent>: the scene gets smaller while the graphics card is what misses the frame limit, down
// to that share of the picture, and grows back to render_scale when there is time again (off, the default: it keeps its
// size). For cards at the edge of their limit: a player's GTX 1050 Ti takes 36 ms for one place of the field and under
// 33 everywhere else, so a fixed smaller scene costs sharpness in all the others. Without an upscaler, or with FSR 1 (a
// Steam Deck's default), which scales each frame by itself from its mode's size or a smaller one; DLSS and the temporal
// FSR keep the size of their mode: their history starts again at every new one.
//
// A change makes the game create its scene targets anew: one frame of 8 to 12 ms more on an RTX 5070 at 1440p, no
// flash and no block of the picture that jumps (17 changes watched frame by frame, 2026-12-23), and a visible hitch on a
// GTX 1050 Ti (a tester, 2026-12-24, whose scene went 100, 95, 90, 85 half a second apart each time the field came into
// view). So one change goes all the way to the size the card's time asks for, in steps of 5 %: down after a quarter of a
// second of clearly late frames (half a second of slightly late ones), by 10 % or more and to the floor when it is 10 %
// further or less, up only after DYN_UP_NS and with room for the whole picture, or for 20 % more when it stays smaller
// than nine tenths of it (the same tester, a build later: 80, 95, 100 a few seconds apart is seen as a picture that keeps
// changing); when a step up had to be taken back soon, the next one waits twice as long.
//
// The card is what holds the frame when its busy time fills the interval. A processor-bound frame has room on the
// card, and a smaller scene would cost sharpness for nothing. A handheld at its power limit is the exception
// (vk_power_bound): there the processor and the graphics share 15 W, a Steam Deck's processor ran at 2.5 of its 3.5 GHz with
// the card busy for 15 of 19 ms, and what a smaller scene saves goes to the processor. Such a step is watched, and taken
// back when the frames did not get shorter.
#define DYN_WINDOW_NS 250000000ull
#define DYN_UP_NS 3000000000ull
int res_dynamic_floor(void) {
    static unsigned seen = ~0u;
    static int pct;
    unsigned v = cfg_version();
    if (__atomic_load_n(&seen, __ATOMIC_ACQUIRE) != v) {
        const char *e = cfg_value("REKARINA_DYNAMIC_SCALE");
        int p = e && *e >= '0' && *e <= '9' ? atoi(e) : 0;
        __atomic_store_n(&pct, p < 25 ? 0 : p > 95 ? 95 : p, __ATOMIC_RELAXED);
        __atomic_store_n(&seen, v, __ATOMIC_RELEASE);
    }
    return __atomic_load_n(&pct, __ATOMIC_RELAXED);
}
// The scene's next size for a window's averages; the current one to stay. lim: the limit's frame time, ms.
static int dyn_next(int cur, int top, int low, double ms, double gpu, double lim, uint64_t now, int shared) {
    static int late, watched, from;     // watched: windows since a step for the shared power, from the size before it
    static double before, after;        // the frame times around it
    static uint64_t moved, raised, down, hold = DYN_UP_NS;
    static uint64_t no_shared_until, rest = 20000000000ull;   // after a step that brought nothing, twice as long each time
    if (watched && ++watched > 3) {     // the first two hold the new targets' frame
        after += ms;
        if (watched < 7) return cur;
        int gained = after / 4 < before;
        watched = 0;
        if (!gained) {
            no_shared_until = now + rest;
            if (rest < 600000000000ull) rest *= 2;
            moved = now;
            return from;
        }
        rest = 20000000000ull;
    } else if (watched) return cur;
    if (now < no_shared_until) shared = 0;
    int card = gpu > ms * 0.88;
    if (ms > lim * 1.04 && (card || (shared && gpu > ms * 0.6))) {
        late += gpu > lim * 1.06 ? 2 : 1;
        if (late < 2 || cur <= low) return cur;
        late = 0;
        if (raised && now - raised < 3 * DYN_UP_NS) hold = hold < 32 * DYN_UP_NS ? 2 * hold : hold;   // that step up was too early
        else if (hold > DYN_UP_NS) hold /= 2;
        moved = now, raised = 0;
        if (!card) watched = 1, from = cur, before = ms, after = 0;
        int next = cur - 5;
        if (card) {   // about two thirds of the card's time go with the pixels; 6 % of the limit is left free
            double k = 1.0 - (1.0 - 0.94 * lim / gpu) / 0.65;
            int fit = (int)(cur * sqrt(k > 0.25 ? k : 0.25) / 5) * 5;
            // a view that is still turning costs more in the next window: not 5 and 5 again, and twice as far when the
            // last step down was not enough for two seconds
            const int least = down && now - down < 2000000000ull ? 20 : 10;
            down = now;
            if (next > cur - least) next = cur - least;
            if (fit < next) next = fit;
            if (next <= low + 10) next = low;
        }
        return next < low ? low : next;
    }
    late = 0;
    if (shared && ms > lim * 1.04) return cur;
    if (cur >= top || now - moved < hold || (ms > lim * 1.5 && gpu < lim * 0.25)) return cur;   // (the last: a loading screen)
    // the largest size that fits, by the same measure as a step down
    double room = (0.88 * (ms > lim ? ms : lim) / (gpu > 1 ? gpu : 1) - 0.35) / 0.65;
    int next = (int)(cur * sqrt(room > 0 ? room : 0) / 5) * 5;
    if (next < top && (next < cur + 10 || (top - next <= 10 && next < cur + 20))) return cur;   // one change, not two or three
    moved = raised = now;
    return next > top ? top : next;
}
static uint64_t dyn_sum, dyn_n;
double res_dynamic_mean(void) {   // the presents' mean size since the last call, percent of the picture; 0: not dynamic
    uint64_t n = __atomic_exchange_n(&dyn_n, 0, __ATOMIC_RELAXED), s = __atomic_exchange_n(&dyn_sum, 0, __ATOMIC_RELAXED);
    return n ? (double)s / (double)n : 0;
}
// Each present: 1 when the scene's size has to be written again.
static int dyn_present(void) {
    static uint64_t t0, gpu0, changes;
    static uint64_t mid_t, mid_gpu;   // the window's second half on its own
    static unsigned n, mid_n;
    int low = res_dynamic_floor(), cur = __atomic_load_n(&dyn_pct, __ATOMIC_RELAXED);
    int follow, top = (int)(settings_share(&follow) * 100 + 0.99);
    // The benchmark draws every place at the same size, as it runs without the frame limit: a GTX 1050 Ti's five places came
    // at 100, 80, 80, 100 and 80 % of the picture, and no build could be told from another by them (sunrihui, 2026-12-30).
    if (low && follow && oot_bench_running()) {
        static int said;
        if (!said++) rt_log("resolution: the benchmark runs without the dynamic resolution (down to %d %% set)", low);
        low = 0;
    }
    if (!low || !follow) {
        t0 = 0;
        vk_power_bound(0);
        if (cur) __atomic_store_n(&dyn_pct, 0, __ATOMIC_RELAXED);
        return cur != 0;
    }
    uint64_t now = plat_now_ns(), busy = perf_gpu_busy_total();
    n++;
    {   // DEBUG-DYNTEST: REKARINA_DYNAMIC_TEST=<frame>:<percent>,...: the scene's size at those frames, and only then
        static const char *at;
        static int on = -1;
        if (on < 0) at = cfg_get("REKARINA_DYNAMIC_TEST"), on = at && *at;
        if (on) {
            extern GfxStats gfx_counters;
            uint64_t f = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
            char *q;
            while (*at) {
                uint64_t w = strtoull(at, &q, 10);
                if (*q != ':' || w > f) break;
                int pct = (int)strtol(q + 1, &q, 10);
                at = *q == ',' ? q + 1 : q;
                __atomic_store_n(&dyn_pct, pct, __ATOMIC_RELAXED);
                rt_log("resolution: test: the scene goes from %d to %d %% at frame %llu", cur ? cur : top, pct, (unsigned long long)f);
                return 1;
            }
            return 0;
        }
    }
    if (cur) __atomic_fetch_add(&dyn_sum, (uint64_t)cur, __ATOMIC_RELAXED), __atomic_fetch_add(&dyn_n, 1, __ATOMIC_RELAXED);
    if (t0 && !mid_n && now - t0 >= DYN_WINDOW_NS / 2) mid_t = now, mid_gpu = busy, mid_n = n;
    if (t0 && now - t0 < DYN_WINDOW_NS) return 0;
    double ms = (now - t0) / 1e6 / n, gpu = (busy - gpu0) / 1e6 / n, hz = frame_step_limit_hz();
    int whole = t0 && now - t0 < 4 * DYN_WINDOW_NS && n >= 4;   // not over a loading screen
    if (mid_n && n >= mid_n + 3) {   // while the camera turns towards more the first half is of a cheaper view
        double ms2 = (now - mid_t) / 1e6 / (n - mid_n), gpu2 = (busy - mid_gpu) / 1e6 / (n - mid_n);
        if (gpu2 > gpu) ms = ms2 > ms ? ms2 : ms, gpu = gpu2;
    }
    t0 = now, gpu0 = busy, n = mid_n = 0;
    if (!whole || gpu <= 0 || hz <= 0) return 0;   // no time measured on this card: the size stays
    if (low > top) low = top;
    if (!cur || cur > top) cur = top;
    int next = dyn_next(cur, top, low, ms, gpu, 1000.0 / hz, now, vk_power_bound(1));
    if (next == cur && __atomic_load_n(&dyn_pct, __ATOMIC_RELAXED)) return 0;
    __atomic_store_n(&dyn_pct, next, __ATOMIC_RELAXED);
    if (next != cur && (++changes <= 20 || changes % 50 == 0))
        rt_log("resolution: the scene goes from %d to %d %% of the picture: %.1f ms a frame, the card %.1f of them, the limit's %.1f "
               "(change %llu; REKARINA_DYNAMIC_SCALE)", cur, next, ms, gpu, 1000.0 / hz, (unsigned long long)changes);
    return next != cur;
}

// Each present. The set goes on once the controller has filled the fields the fixed path keeps.
#define RES_FIXED_AFTER 120
void res_fixed_present(void) {
    static int set = -2;
    static uint64_t presents;
    static unsigned seen = ~0u;
    static int ran = -1;   // an upscaler that came up on its thread after the setting changed (vk_dlaa.c up_live)
    if (set == -2) set = rt_patch_set("res_fixed");
    if (set < 0) return;
    unsigned v = cfg_version();
    int runs = vk_dlaa_available();
    if (dyn_present() || v != seen || runs != ran) {
        seen = v, ran = runs;
        static double was;
        const double share = scene_share();
        void vk_exec_scene_resized(double share, double was);
        if (was && share != was && presents > RES_FIXED_AFTER) vk_exec_scene_resized(share, was);   // its first frame is not shown
        was = share;
        float s = (float)(share * wide_scale_k());
        memcpy((uint8_t *)rt_patch_page() + 240, &s, 4);
    }
    if (++presents == RES_FIXED_AFTER && rt_knob("FIXED_SCENE", "1")) {
        rt_patch_switch(set, 1);
        rt_log("resolution: the game's dynamic resolution off: the scene at %.0f %% of its picture", scene_share() * 100);
    }
}

// ---- REKARINA_TRACE=perf speed lines
static uint64_t win_t0, win_frames, win_hist[4];   // win_hist: frames by present interval 1, 2, 3+ ([0] unused)
static double win_game;
static int probe = -1;
static float last_pos[3];
static uint64_t last_pos_ns;

static int read_guest(uint64_t a, void *out, size_t n) { return a && plat_mem_read(a, out, n); }
static uint64_t read_ptr(uint64_t a) {
    uint64_t p = 0;
    return read_guest(a, &p, 8) ? p : 0;
}
// 1.2.1: [main+0x4728538] (1.1.0: [main+0x4630a68], 1.4.3: [main+0x3add238]) +0x1e8 scene, its component 13 lists the
// resident actors; the one named "Player" has its position at +0x2b4 (MacNativeGames world_survey.c, game_version.h
// REKARINA_GAME_V121/V143). The 1.1.0 slot was measured from its own dereference chain: 181 scene accesses in that build
// read it, and one of them reproduces this walk (the 14-component check, component 13, the 0x70 stride and the name
// compare) instruction for instruction.
static int player_pos(float xyz[3]) {
#ifdef GAME_NS2
    (void)xyz;   // the walk above is TotK's: no player position, the world clock does not start
    return 0;
#endif
    uint64_t module = read_ptr(MOD_MAIN_BASE + (RT_V143 ? 0x3add238 : RT_V110 ? 0x4630a68 : 0x4728538)),
             scene = module ? read_ptr(module + 0x1e8) : 0;
    int32_t count = 0;
    if (!scene || !read_guest(scene + 0x50, &count, 4) || count < 14 || count > 256) return 0;
    uint64_t comps = read_ptr(scene + 0x58), resident = comps ? read_ptr(comps + 13 * 8) : 0;
    if (!resident || !read_guest(resident + 0x20, &count, 4) || count < 1 || count > 64) return 0;
    uint64_t links = read_ptr(resident + 0x28);
    for (int i = 0; links && i < count; i++) {
        uint64_t data = read_ptr(links + (uint64_t)i * 0x70 + 8), actor = data ? read_ptr(data + 0x40) : 0;
        uint64_t name = actor ? read_ptr(actor + 0x218) : 0;
        char text[7];
        if (name && read_guest(name, text, 7) && !memcmp(text, "Player", 7))
            return read_guest(actor + 0x2b4, xyz, 12) && isfinite(xyz[0]) && isfinite(xyz[2]);
    }
    return 0;
}

static void speed_report(uint64_t now, double step, int interval) {
    if (!win_t0) {
        win_t0 = now;
        return;
    }
    win_frames++;
    win_game += step;
    win_hist[interval < 1 ? 1 : interval > 3 ? 3 : interval]++;
    if (win_frames < 120) return;
    if (probe < 0) {
        const char *e = cfg_get("REKARINA_SPEED_PROBE");
        probe = e && !strcmp(e, "1");
    }
    double wall = (double)(now - win_t0) * 1e-9;
    char pos[160] = "";
    float p[3];
    if (probe && player_pos(p)) {
        double d = last_pos_ns ? hypot(p[0] - last_pos[0], p[2] - last_pos[2]) : 0,
               s = last_pos_ns ? (double)(now - last_pos_ns) * 1e-9 : 0;
        snprintf(pos, sizeof pos, "; player %.1f %.1f %.1f, %.2f m in %.3f s = %.2f m/s", p[0], p[1], p[2], d, s,
                 s > 0 ? d / s : 0);
        memcpy(last_pos, p, sizeof p);
        last_pos_ns = now;
    }
    if (step_word)
        rt_log("fps: %llu frames in %.3f s (%.1f fps), %.3f s game stepped, speed %.3f; interval 1/2/3+ %llu/%llu/%llu%s",
               (unsigned long long)win_frames, wall, (double)win_frames / wall, win_game, win_game / wall,
               (unsigned long long)win_hist[1], (unsigned long long)win_hist[2], (unsigned long long)win_hist[3], pos);
    else
        rt_log("fps: %llu frames in %.3f s (%.1f fps), whole-vsync steps; interval 1/2/3+ %llu/%llu/%llu%s",
               (unsigned long long)win_frames, wall, (double)win_frames / wall, (unsigned long long)win_hist[1],
               (unsigned long long)win_hist[2], (unsigned long long)win_hist[3], pos);
    win_t0 = now;
    win_frames = 0;
    win_game = 0;
    memset(win_hist, 0, sizeof win_hist);
}

static _Atomic int64_t world_us = -1;
static _Atomic uint64_t game_us;   // game time stepped since the first present (frame_step_ticks)
static uint64_t presents;

int64_t frame_step_world_us(void) { return atomic_load_explicit(&world_us, memory_order_relaxed); }
uint64_t frame_step_ticks(void) { return atomic_load_explicit(&game_us, memory_order_relaxed) * 60 / 1000000; }
uint64_t frame_step_presents(void) { return __atomic_load_n(&presents, __ATOMIC_RELAXED); }   // oot_fps.c drive_target

static void world_clock(double dt, double step) {
    presents++;
    int64_t w = atomic_load_explicit(&world_us, memory_order_relaxed);
    if (w < 0) {
        float p[3];
        if (!player_pos(p) || fabsf(p[0]) + fabsf(p[2]) < 1.0f) return;   // a few guest reads, until the load ends
        rt_log("frame step: world clock starts at present %llu, %.2f s after the guest started (the player at %.1f %.1f %.1f)",
               (unsigned long long)presents, rt_guest_start_ns ? (kern_now_ns() - rt_guest_start_ns) / 1e9 : 0.0, p[0],
               p[1], p[2]);
        atomic_store_explicit(&world_us, 0, memory_order_relaxed);
        return;
    }
    if (!step_word) step = dt > STEP_MAX_S ? STEP_MAX_S : dt;   // whole-vsync steps: the display time stands in
    atomic_store_explicit(&world_us, w + (int64_t)(step * 1e6 + 0.5), memory_order_relaxed);
}

// ---- DEBUG-PACELOG: REKARINA_PACELOG=<file>, CSV at exit: frame, the moments in microseconds from the first acquire
// (acquire, call, return, flip, gpu, visible, blit, GPU timestamp, the game's handover, the display slot the pacer gave;
// 0: not seen; pacelog.h), the step in microseconds. A store or two per moment.
#define PL_CAP (1u << 18)   // about 45 minutes at 95 fps; later frames overwrite the oldest
static struct PlRec { uint64_t t[PL_N]; uint64_t frame; float step, d[PLD_N]; } *pl;
static int pl_state = -1;
static uint64_t pl_t0;

int pacelog_on(void) {
    if (__builtin_expect(pl_state < 0, 0)) {
        const char *e = cfg_get("REKARINA_PACELOG");
        pl_state = e && *e && (pl = calloc(PL_CAP, sizeof *pl)) != NULL;
        if (pl_state) rt_log("frame rate: pacing log on (REKARINA_PACELOG=%s)", e);
    }
    return pl_state;
}

static struct PlRec *pl_rec(uint64_t frame) {
    struct PlRec *r = &pl[frame % PL_CAP];
    if (r->frame != frame) memset(r, 0, sizeof *r), r->frame = frame;
    return r;
}

void pacelog_mark(int what, uint64_t frame, uint64_t ns) {
    if (!pacelog_on() || what < 0 || what >= PL_N || !frame) return;
    if (!pl_t0 && what != PL_VIS) pl_t0 = ns;
    pl_rec(frame)->t[what] = ns;
}

void pacelog_dur(int what, uint64_t frame, uint64_t ns) {
    if (!pacelog_on() || what < 0 || what >= PLD_N || !frame) return;
    pl_rec(frame)->d[what] = (float)(ns / 1e3);
}

void pacelog_step(uint64_t frame, double step_s) {
    if (!pacelog_on() || !frame) return;
    pl_rec(frame)->step = (float)(step_s * 1e6);
}

void pacelog_write(void) {
    if (pl_state <= 0) return;
    FILE *f = fopen(cfg_get("REKARINA_PACELOG"), "w");
    if (!f) return;
    fprintf(f, "frame,acq_us,call_us,ret_us,flip_us,gpu_us,vis_us,blit_us,gts_us,step_us,pad_us,upd_us,hand_us,slot_us,hold_us,mwait_us,qwait_us,psync_us,gwait_us,glast_us\n");
    uint64_t lo = ~0ull, hi = 0;
    for (uint32_t i = 0; i < PL_CAP; i++)
        if (pl[i].frame) lo = pl[i].frame < lo ? pl[i].frame : lo, hi = pl[i].frame > hi ? pl[i].frame : hi;
    for (uint64_t fr = lo; hi && fr <= hi; fr++) {
        const struct PlRec *r = &pl[fr % PL_CAP];
        if (r->frame != fr) continue;
        fprintf(f, "%llu", (unsigned long long)fr);
        for (int k = 0; k < PL_N; k++) {   // the step after PL_GTS, so the columns before it keep their places
            if (k == PL_PAD) fprintf(f, ",%.1f", r->step);
            fprintf(f, ",%.1f", k == PL_VIS ? r->t[k] / 1e3   // the presentation engine's clock (it may not be ours): as it is
                                : r->t[k] && r->t[k] >= pl_t0 ? (r->t[k] - pl_t0) / 1e3 : 0.0);
        }
        for (int k = 0; k < PLD_N; k++) fprintf(f, ",%.1f", r->d[k]);
        fprintf(f, "\n");
    }
    fclose(f);
    rt_log("frame rate: pacing log of frames %llu-%llu written", (unsigned long long)lo, (unsigned long long)hi);
    pl_state = 0;
}

// Fast forward (REKARINA_FAST_FORWARD, the Game tab): while its key or the gamepad's two triggers are held, each step is
// REKARINA_FAST_FORWARD_SPEED percent of the real-time one, still at most the longest step, so the game runs that many
// times as fast where the frame rate leaves room for it (at 60 fps 400 % reaches the longest step, 1/15 s, which the game
// takes at 15 fps anyway). The real-time step only; not while an arrival's first frames are held. DEBUG:
// REKARINA_FAST_FORWARD_HOLD=1 holds it from the start (test runs: the input script has no keys).
static int ff_how, ff_pct = 200, ff_on, ff_test = -1;
static unsigned ff_seen = ~0u;
static uint64_t ff_from_ns, ff_note_ns;
static double ff_game;   // the game time stepped in this hold

static void ff_live(void) {
    unsigned v = cfg_version();
    if (v == ff_seen) return;
    ff_seen = v;
    const char *k = cfg_value("REKARINA_FAST_FORWARD");
    ff_how = !strcmp(k, "f2") ? KEY_F2 : !strcmp(k, "f3") ? KEY_F3 : !strcmp(k, "zlzr") ? INPUT_FF_TRIGGERS : 0;
    int p = atoi(cfg_value("REKARINA_FAST_FORWARD_SPEED"));
    ff_pct = p >= 150 && p <= 400 ? p : 200;
    if (ff_test < 0) {
        ff_test = rt_knob("FAST_FORWARD_HOLD", "0") != 0;   // a switch without a row: cfg_bool had no default to fall back on
        if (ff_test) rt_log("fast forward: held from the start (REKARINA_FAST_FORWARD_HOLD)");
    }
}

static double ff_scale(double step, uint64_t now_ns) {
    ff_live();
    int held = ff_test || input_fast_forward_held(ff_how);
    if (held != ff_on) {
        ff_on = held;
        if (held) ff_from_ns = ff_note_ns = now_ns, ff_game = 0, rt_log("fast forward: on, %d %%", ff_pct);
        else rt_log("fast forward: off after %.1f s, the game stepped %.1f s", (now_ns - ff_from_ns) * 1e-9, ff_game);
    }
    if (!held) return step;
    step *= ff_pct / 100.0;
    if (step > STEP_MAX_S) step = STEP_MAX_S;
    ff_game += step;
    if (now_ns - ff_note_ns >= 10000000000ull) {   // a long hold reports every 10 s
        ff_note_ns = now_ns;
        rt_log("fast forward: held %.1f s, the game stepped %.1f s", (now_ns - ff_from_ns) * 1e-9, ff_game);
    }
    return step;
}

// vk_arrive.c: while a scene's first frames are held unshown, each steps the game by the shortest step, so its opening
// animation and fade barely move before the first frame is shown; the average starts again after.
static int step_hold;
void frame_step_hold(int on) { step_hold = on; }

// The step for a display interval of dt: the average of the last STEP_SAMPLES intervals, except around a hitch.
// One interval several times the average went into it like any other, so a 100 ms hitch at 100 fps froze the picture and
// then ran the game at nearly three times its speed for five frames: the hitch was seen twice. Now the frame after it
// takes the whole time at once (up to the longest step), as a game that steps by its last frame's time does, and the
// next ones go on at the speed before. Two such intervals in a row are a new pace, not a hitch: the average starts again
// from them, and in the same way when the frames get several times shorter (a closed menu, a scene's cut), which ran the
// game fast for four frames too. An average too full of its old pace was found by the Longshot project (video.rs
// StepFilter; GPL-3.0, read for behaviour). REKARINA_HITCH_STEP=0: every interval into the average, as before.
#define STEP_JUMP 2.5              // an interval this many times the average, or its part, is out of the pace
#define STEP_HITCH_S 0.025         // ... and a hitch only from this length on
static double step_filter(double dt) {
    static int on = -1, slow, fast;   // the last interval was a hitch; was far under the average
    static double was;
    if (on < 0) on = rt_knob("HITCH_STEP", "1") != 0;
    double avg = 0;
    for (unsigned i = 0; i < sample_count; i++) avg += samples[i] / sample_count;
    int known = sample_count >= 3;   // fewer say little about the pace: uneven frames would step one by one
    int late = on && dt > (known ? STEP_JUMP * avg : STEP_MAX_S) && dt > STEP_HITCH_S, quick = on && known && dt * STEP_JUMP < avg;
    if (late && !slow) {
        slow = 1, fast = 0;
        return dt < STEP_MAX_S ? dt : STEP_MAX_S;
    }
    if (late || (quick && fast)) sample_count = sample_next = 0;
    if (quick && fast) samples[sample_next++] = was, sample_count++;
    slow = 0, fast = quick && !fast, was = dt;
    // The longest step bounds the average, not each display interval. A present late by less than a period is
    // followed by a shorter interval that keeps the pacer's phase; with each interval cut at STEP_MAX_S first,
    // the late one lost its excess and the short one still counted, so at a frame limit equal to the longest
    // step (30 fps in OoT before 1.2.10) every late frame took game time away for good: a player's laptop ran the game in
    // slow motion at a 30 limit and at normal speed at 40 or 60. One interval still counts at most twice the longest step.
    samples[sample_next++ % STEP_SAMPLES] = dt > 2 * STEP_MAX_S ? 2 * STEP_MAX_S : dt;
    if (sample_count < STEP_SAMPLES) sample_count++;
    double sum = 0;
    for (unsigned i = 0; i < sample_count; i++) sum += samples[i];
    return sum / sample_count;
}

void frame_step_present(uint64_t display_ns, int interval) {
    frame_limit_live();
    double step = 0, dt = last_ns ? (double)(display_ns - last_ns) * 1e-9 : 0;
    if (step_word && step_hold) {
        sample_count = sample_next = 0;
        step = STEP_MIN_S;
        step_store((float)step);
    } else if (step_word && last_ns) {
        if (dt > STEP_RESET_S || dt < STEP_MIN_S * 0.25) {   // a pause; two presents at once
            sample_count = sample_next = 0;
        } else {
            step = step_filter(dt);
            if (step > STEP_MAX_S) step = STEP_MAX_S;
            if (step < STEP_MIN_S) step = STEP_MIN_S;
            step = ff_scale(step, display_ns);
            if (step_test > 0 && frame_step_world_us() >= 0) {   // 0.7 to 1.4 of it, another one each frame, as real frames differ
                static uint32_t x = 2463534242u;
                x ^= x << 13, x ^= x >> 17, x ^= x << 5;
                step = step_test * (0.7 + 0.7 * (x % 1024) / 1023.0);
            }
            step_store((float)step);
            if (dt > STEP_MAX_S) dt = STEP_MAX_S;   // world_clock's frame time, as before
        }
    }
    last_ns = display_ns;
    // The game clock of untimed script lines: what the game stepped this frame, the patch page's step with the
    // real-time step (kept through a reset), whole vsyncs without it.
    double game = step_word ? step_now : (interval > 0 ? interval : 1) / 60.0;
    atomic_store_explicit(&game_us, atomic_load_explicit(&game_us, memory_order_relaxed) + (uint64_t)(game * 1e6 + 0.5),
                          memory_order_relaxed);
    world_clock(dt, step);
    if (rt_trace & RT_TRACE_PERF) speed_report(display_ns, step, interval);
}
