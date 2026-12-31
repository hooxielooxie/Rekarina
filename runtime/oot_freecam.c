// The free camera (the menu's Tools: ui/cheats_tab.cpp): the view leaves the hero and flies where the player
// steers it, with the game held still, for looking around a place and for pictures. Asked for by a player on 2026-12-02.
//
// The site freecam (recomp/patches-oot-v111.txt) calls free_view at the head of the loop over a camera's views, after the
// game's own camera update: x20 the view, its world-to-view matrix at +8 (3 rows of 4 floats: right, up, back), the eye
// and the target as doubles at +96 and +120. For the view of the first camera, the one the picture is drawn from, the
// matrix of the flown camera is written over the game's; everything drawn and culled after it follows. The set is
// switched on for the flight only.
//
// The game is held by its own pause manager: a pause is a type (by its name's hash) with a count of requests, and while
// the count is above 0 the systems the type's row marks stand still. The type is the developers' own, which stops the
// characters and the clock and keeps the scene drawn. It would stop the camera too, and the site with it, so the
// camera's bit is taken out of the row while it is held.
//
// Which site, which objects and which pause was read from the Longshot project (game/sites/sites.toml camera.view,
// game-core debug.rs and pause.rs; GPL-3.0, read for behaviour, this is our own code), whose main is this one.
// REKARINA_FREE_CAM_TEST: each new number above 0 starts a flight (an input script's SET line: a test without the menu).
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "host.h"
#include "input_map.h"
#include "oot_freecam.h"
#include "platform/platform.h"

#if __has_include("patches.h")
#include "layout.h"
#include "patches.h"
#endif

#if defined(GAME_OOT) && defined(RT_PATCH_PAGE)

#define HOST_FREE_VIEW (RT_PATCH_PAGE + 0xba0)
#define VIEW_VTABLE (MOD_MAIN_BASE + 0x4bf8a88ull)      // the view of a camera that looks at a point
#define CAMERA_HOLDER (MOD_MAIN_BASE + 0x4c86bc0ull)    // -> -> the camera manager: count +32, cameras +40, a camera's view +120
#define PAUSE_MANAGER (MOD_MAIN_BASE + 0x4e97e38ull)
#define PAUSE_REQUEST (MOD_MAIN_BASE + 0xafb980ull)     // (w0 the type's hash)
#define PAUSE_RELEASE (MOD_MAIN_BASE + 0xafba70ull)
#define DEBUG_PAUSE 0x2d67e2dau
#define ROW_CAMERA 0x06c42abfu
#define HOLD_AFTER_NS 150000000ull   // the interface is hidden by its own update, which the pause may stop: that first
#define LOST_NS 2000000000ull        // the view no longer comes by (another map loads): the flight is over
#define PI 3.14159265358979323846

static int32_t wanted;          // 1: the player wants the flight (any thread)
static int32_t engaged;         // 1 from its start until the game goes on again
static int32_t hold_wanted;     // the game held still during it
static uint64_t started_ns, seen_ns, ended_ns;   // the first two under lk
static int set = -2;
static PlatMutex lk = PLAT_MUTEX_INIT;

static struct {   // what the pad and the mouse ask for (under lk)
    float move[3], look[2];   // right, up, forward; right, up: -1..1
    float speed;
    double turn[2];           // radians the mouse turned and nobody took yet: right, down
} in;

static struct {   // the flight (under lk)
    int on;
    uint64_t view, last;
    double eye[3], yaw, pitch, vel[3], rate[2];
    int held;
    uint32_t *row;            // the word of the pause's row the camera's bit was taken from
    uint32_t bit;
} fly;

static int readable(uint64_t a, uint64_t n) {   // the heap, or the module's own data
    return (a >= MOD_MAIN_BASE && a + n <= MOD_MAIN_BASE + MOD_MAIN_SIZE) || mem_guest_readable(a, n);
}
static uint64_t rd(uint64_t a) { return readable(a, 8) ? *(const uint64_t *)(uintptr_t)a : 0; }
static uint32_t rd32(uint64_t a) { return readable(a, 4) ? *(const uint32_t *)(uintptr_t)a : 0; }

int oot_freecam_on(void) { return __atomic_load_n(&wanted, __ATOMIC_RELAXED); }

static uint32_t views_seen;       // since the flight was asked for: the views that came by the site, for the log
static uint64_t first_view, first_type, other_type;   // the first camera's view and its type, the type of the last view that came by
static int main_view(uint64_t view) {
    uint64_t mgr = rd(rd(CAMERA_HOLDER));
    uint64_t cam = mgr && rd32(mgr + 32) ? rd(rd(mgr + 40)) : 0, first = cam ? rd(cam + 120) : 0;
    __atomic_add_fetch(&views_seen, 1, __ATOMIC_RELAXED);
    first_view = first, first_type = first ? rd(first) : 0, other_type = rd(view);
    return first && first == view && first_type == VIEW_VTABLE;
}

// ---- the pause
static uint64_t pause_entry(uint64_t mgr) {   // the type's entry: 32 bytes each, the hash at +8, the row at +12, the count at +28
    uint32_t n = rd32(mgr);
    uint64_t e = rd(mgr + 8);
    if (!e || n > 4096 || !readable(e, 32ull * n)) return 0;
    for (uint32_t i = 0; i < n; i++, e += 32)
        if (rd32(e + 8) == DEBUG_PAUSE) return e;
    return 0;
}
static int pause_row_bit(uint64_t mgr, uint32_t row) {   // open addressing: the hashes at +0x10, the bits at +0x18
    uint64_t keys = rd(mgr + 0x10), bits = rd(mgr + 0x18);
    uint32_t cap = rd32(mgr + 0x24);
    if (!keys || !bits || !cap || cap > 4096 || !readable(keys, 4ull * cap) || !readable(bits, cap)) return -1;
    for (uint32_t k = 0, i = row % cap; k < cap; k++, i = i + 1 < cap ? i + 1 : 0) {
        uint32_t key = ((const uint32_t *)(uintptr_t)keys)[i];
        if (!key) return -1;
        if (key == row) return ((const uint8_t *)(uintptr_t)bits)[i] & 127;
    }
    return -1;
}
// A call of the game's own code from the site, with every register as the site had it.
static void call_game(Cpu *c, uint64_t fn, uint64_t a0) {
    uint64_t x[32], sp = c->sp, pc = c->pc, nzcv = c->nzcv;
    __uint128_t v[32];
    memcpy(x, c->x, sizeof x);
    memcpy(v, c->v, sizeof v);
    rt_call(c, fn, 1, a0);
    memcpy(c->x, x, sizeof x);
    memcpy(c->v, v, sizeof v);
    c->sp = sp, c->pc = pc, c->nzcv = nzcv;
}
static void hold(Cpu *c, int on) {   // (lk held)
    if (on == fly.held) return;
    uint64_t mgr = rd(PAUSE_MANAGER), e = mgr ? pause_entry(mgr) : 0;
    if (on) {
        int b = e ? pause_row_bit(mgr, ROW_CAMERA) : -1;
        if (b < 0) {
            static int said;
            if (!said++) rt_log("free camera: the game's pause was not found: it goes on during the flight");
            __atomic_store_n(&hold_wanted, 0, __ATOMIC_RELAXED);
            return;
        }
        uint32_t *w = (uint32_t *)(uintptr_t)(e + 12 + 4 * (b >> 5)), bit = 1u << (b & 31);
        fly.row = NULL;
        if (__atomic_fetch_and(w, ~bit, __ATOMIC_RELAXED) & bit) fly.row = w, fly.bit = bit;
        call_game(c, PAUSE_REQUEST, DEBUG_PAUSE);
    } else {
        call_game(c, PAUSE_RELEASE, DEBUG_PAUSE);
        if (fly.row) __atomic_fetch_or(fly.row, fly.bit, __ATOMIC_RELAXED), fly.row = NULL;
    }
    fly.held = on;
}

// ---- the flight
static void stop(const char *why) {   // (lk held) any thread: the next of the game's own calls lets the game go
    __atomic_store_n(&wanted, 0, __ATOMIC_RELEASE);
    __atomic_store_n(&ended_ns, plat_now_ns(), __ATOMIC_RELEASE);
    if (fly.on) rt_log("free camera: off (%s)", why);
    else rt_log("free camera: off (%s): %u views came by, none of them the first camera's (that one %#llx of type main+%#llx; "
                "the last to come by of type main+%#llx)", why, __atomic_load_n(&views_seen, __ATOMIC_RELAXED),
                (unsigned long long)first_view, (unsigned long long)(first_type ? first_type - MOD_MAIN_BASE : 0),
                (unsigned long long)(other_type ? other_type - MOD_MAIN_BASE : 0));
}
static void let_go(Cpu *c) {   // (lk held) a game thread, once the flight is over
    hold(c, 0);
    fly.on = 0;
    __atomic_store_n(&engaged, 0, __ATOMIC_RELEASE);
    rt_patch_switch(set, 0);
}
void oot_freecam_tick(Cpu *c);
// Once a frame from the game's own update (oot_warp.c): ends a flight whose view no longer comes by (another map loads,
// the title screen), and lets the game go after it when the view's site does not.
void oot_freecam_tick(Cpu *c) {
    if (!__atomic_load_n(&engaged, __ATOMIC_ACQUIRE)) return;
    plat_mutex_lock(&lk);
    if (oot_freecam_on() && plat_now_ns() - seen_ns > LOST_NS) stop("the view is gone: another place, or no game in play");
    if (!oot_freecam_on()) let_go(c);
    plat_mutex_unlock(&lk);
}

static void axes_of(double yaw, double pitch, double a[3][3]) {   // right, up, back; yaw 0 toward +z, pitch of the back row
    double sy = sin(yaw), cy = cos(yaw), sp = sin(pitch), cp = cos(pitch);
    const double r[3][3] = {{cy, 0, -sy}, {-sp * sy, cp, -sp * cy}, {cp * sy, sp, cp * cy}};
    memcpy(a, r, sizeof r);
}

static void step(double dt) {
    double ease = 1 - exp(-dt / 0.12);   // moves start and stop softly, for a film as for a hand on a stick
    for (int i = 0; i < 2; i++) fly.rate[i] += ((double)in.look[i] - fly.rate[i]) * ease;
    fly.yaw = remainder(fly.yaw - 1.6 * dt * fly.rate[0] - in.turn[0], 2 * PI);
    fly.pitch += -1.2 * dt * fly.rate[1] + in.turn[1];
    fly.pitch = fly.pitch < -1.55 ? -1.55 : fly.pitch > 1.55 ? 1.55 : fly.pitch;
    in.turn[0] = in.turn[1] = 0;
    double a[3][3];
    axes_of(fly.yaw, fly.pitch, a);
    for (int i = 0; i < 3; i++) {
        double to = (a[0][i] * in.move[0] - a[2][i] * in.move[2] + (i == 1) * in.move[1]) * in.speed;
        fly.vel[i] += (to - fly.vel[i]) * ease;
        fly.eye[i] += fly.vel[i] * dt;
    }
}

static void free_view(Cpu *c) {
    uint64_t view = c->x[20];
    if (!main_view(view)) return;
    plat_mutex_lock(&lk);
    uint64_t now = plat_now_ns();
    if (!oot_freecam_on()) {
        let_go(c);
        plat_mutex_unlock(&lk);
        return;
    }
    seen_ns = now;
    if (!fly.on || fly.view != view) {
        double e[3], t[3];
        memcpy(e, (const void *)(uintptr_t)(view + 96), sizeof e);
        memcpy(t, (const void *)(uintptr_t)(view + 120), sizeof t);
        double x = e[0] - t[0], y = e[1] - t[1], z = e[2] - t[2], len = sqrt(x * x + y * y + z * z);
        if (!(len > 1e-6 && len < 1e6)) { plat_mutex_unlock(&lk); return; }
        int held = fly.held;
        uint32_t *row = fly.row, bit = fly.bit;
        memset(&fly, 0, sizeof fly);
        fly.held = held, fly.row = row, fly.bit = bit;
        memcpy(fly.eye, e, sizeof e);
        fly.yaw = atan2(x, z), fly.pitch = atan2(y, hypot(x, z));
        fly.on = 1, fly.view = view, fly.last = now;
        rt_log("free camera: on at %.1f, %.1f, %.1f", e[0], e[1], e[2]);
    }
    hold(c, __atomic_load_n(&hold_wanted, __ATOMIC_RELAXED) && now - started_ns > HOLD_AFTER_NS);
    double dt = (double)(now - fly.last) / 1e9;
    fly.last = now;
    step(dt > 0.1 ? 0.1 : dt);
    double a[3][3];
    float m[12];
    axes_of(fly.yaw, fly.pitch, a);
    for (int r = 0; r < 3; r++) {
        for (int i = 0; i < 3; i++) m[4 * r + i] = (float)a[r][i];
        m[4 * r + 3] = (float)-(a[r][0] * fly.eye[0] + a[r][1] * fly.eye[1] + a[r][2] * fly.eye[2]);
    }
    memcpy((void *)(uintptr_t)(view + 8), m, sizeof m);
    plat_mutex_unlock(&lk);
}

int oot_freecam_ready(void) {
    if (set == -2) set = rt_patch_set("freecam");
    return set >= 0;
}

void oot_freecam_start(void) {
    if (!oot_freecam_ready() || oot_freecam_on()) return;
    plat_mutex_lock(&lk);
    memset(&in, 0, sizeof in);
    started_ns = plat_now_ns();
    seen_ns = started_ns;
    views_seen = 0, first_view = first_type = other_type = 0;
    __atomic_store_n(&engaged, 1, __ATOMIC_RELEASE);
    __atomic_store_n(&hold_wanted, 1, __ATOMIC_RELAXED);
    __atomic_store_n(&wanted, 1, __ATOMIC_RELEASE);
    rt_patch_switch(set, 1);
    plat_mutex_unlock(&lk);
}

// The mouse's counts (input.c mouse_camera), times the player's sensitivity: 0.08 degrees a count, as in play.
void oot_freecam_mouse(int32_t dx, int32_t dy, float sens) {
    plat_mutex_lock(&lk);
    in.turn[0] += dx * 0.08 * sens * PI / 180, in.turn[1] += dy * 0.08 * sens * PI / 180;
    plat_mutex_unlock(&lk);
}

// Each input poll (input.c poll_blocked), after the menu took its share: 1 while the flight has the input, so the game
// gets none, and after it until everything held is let go. The left stick moves, the right one looks, ZR and ZL go up
// and down, R is four times faster and L four times slower, X lets the game run or holds it, B ends the flight.
int oot_freecam_input(uint64_t buttons, int32_t lx, int32_t ly, int32_t rx, int32_t ry) {
    static _Atomic unsigned seen = ~0u;
    static _Atomic int test;
    unsigned v = cfg_version();
    if (atomic_exchange_explicit(&seen, v, memory_order_relaxed) != v) {
        const char *e = cfg_get("REKARINA_FREE_CAM_TEST");
        int t = e ? atoi(e) : 0;
        if (atomic_exchange_explicit(&test, t, memory_order_relaxed) != t && t) oot_freecam_start();
    }
    static uint64_t was;
    if (!oot_freecam_on()) {
        uint64_t end = __atomic_load_n(&ended_ns, __ATOMIC_ACQUIRE);
        if (!end) return 0;
        if ((buttons || lx || ly || rx || ry) && plat_now_ns() - end < 1000000000ull) return 1;
        __atomic_store_n(&ended_ns, 0, __ATOMIC_RELEASE);
        return 0;
    }
    plat_mutex_lock(&lk);
    uint64_t pressed = buttons & ~was;
    was = buttons;
    int up = (int)(buttons >> B_ZR & 1) - (int)(buttons >> B_ZL & 1);
    in.move[0] = lx / 32767.0f, in.move[1] = (float)up, in.move[2] = ly / 32767.0f;
    in.look[0] = rx / 32767.0f, in.look[1] = ry / 32767.0f;
    in.speed = 6.0f * (buttons >> B_R & 1 ? 4.0f : 1.0f) * (buttons >> B_L & 1 ? 0.25f : 1.0f);   // metres a second
    if (pressed >> B_X & 1) __atomic_xor_fetch(&hold_wanted, 1, __ATOMIC_RELAXED);
    if (pressed >> B_B & 1) stop("B");
    plat_mutex_unlock(&lk);
    return 1;
}

__attribute__((constructor)) static void oot_freecam_register(void) { rt_register_host(HOST_FREE_VIEW, free_view); }

#else
int oot_freecam_on(void) { return 0; }
void oot_freecam_tick(Cpu *c) { (void)c; }
int oot_freecam_ready(void) { return 0; }
void oot_freecam_start(void) {}
void oot_freecam_mouse(int32_t dx, int32_t dy, float sens) { (void)dx, (void)dy, (void)sens; }
int oot_freecam_input(uint64_t buttons, int32_t lx, int32_t ly, int32_t rx, int32_t ry) {
    (void)buttons, (void)lx, (void)ly, (void)rx, (void)ry;
    return 0;
}
#endif
