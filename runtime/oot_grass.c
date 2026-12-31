// OoT: Grass distance (REKARINA_GRASS_DISTANCE, live; the host half of the patch set grassreach, whose comment in
// recomp/patches-oot-v111.txt says where the site is).
// The game hands out the short grass blades around the hero within a radius (22 m, 30 m in one place) and thins each
// blade by its distance (from 12 to about 20 m). It makes the radius and the two fades' reciprocals once a frame for each
// view, in a block on its stack that it then copies to the view's constants, and every program of the blades reads them
// there: the compute programs that pick the patches, those of the GPU culling, and the ones that draw. The site is after
// the three are made and before the copy, so one change reaches all of them, from the next frame on. Until 2026-12-22 the
// words were scaled in the shaders that read them, by a list of our cache keys (gfx_shader.c, GRASS_KEYS): a program the
// list missed kept the game's reach and the blades past it blinked out on the frames the game chose that one (a swing of
// the sword), and a change in play needed other pipelines. The place in the game's code is the Longshot project's
// (game/mods/grass, the site foliage.grassReach; GPL-3.0, read for behaviour), whose main is this one.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "host.h"

#if __has_include("patches.h")
#include "layout.h"
#include "patches.h"
#endif

#if defined(GAME_OOT) && defined(RT_PATCH_PAGE)

#define HOST_GRASS_REACH (RT_PATCH_PAGE + 0xbb0)

// (The fades: a number of pixels of a 1080-line picture times tan(fov / 2), so a blade's distance times one of them is
// how wide those pixels are out there: linear in the distance, and n times as far is the number divided by n.)

// The reach as a multiple of the game's: 0.5 (half of it: fewer blades for slower cards) to 4.
static float grass_reach(void) {
    static volatile uint32_t seen, bits = 0x3f800000u;   // seen: cfg_version() + 1 the value was read at, 0 never
    uint32_t v = (uint32_t)cfg_version() + 1;
    float n;
    if (__atomic_load_n(&seen, __ATOMIC_ACQUIRE) != v) {
        const char *e = cfg_get("REKARINA_GRASS_DISTANCE");
        n = e && *e ? (float)atof(e) : 1.0f;
        if (!(n >= 0.25f && n <= 4.0f)) n = 1.0f;
        uint32_t b;
        memcpy(&b, &n, 4);
        uint32_t was = __atomic_exchange_n(&bits, b, __ATOMIC_ACQ_REL);
        __atomic_store_n(&seen, v, __ATOMIC_RELEASE);
        if (was != b) rt_log("oot: grass distance %gx (REKARINA_GRASS_DISTANCE)", (double)n);
        return n;
    }
    uint32_t b = __atomic_load_n(&bits, __ATOMIC_RELAXED);
    memcpy(&n, &b, 4);
    return n;
}

static void scale(uint64_t at, float by) {
    float f;
    memcpy(&f, (const void *)(uintptr_t)at, 4);
    if (!(f > 0.0f && f < 1e9f)) return;   // not the word this is about: left as it is
    f *= by;
    memcpy((void *)(uintptr_t)at, &f, 4);
}

// The same block holds what bends the plants back: the plants' update (12 compute programs, one formula) keeps a bend for
// every plant and each frame moves it towards the push of whoever stands there by the share at sp+0x180 (1 - 0.866 at 60
// frames a second, 1 - 0.866^step at others), then multiplies it by the damping at sp+0x184 (0.99^step) and by the
// plant's own strength, 0 to 2, which is not scaled by the step. So what a frame carries into the next is (1 - share) *
// damping * strength: under 1 at 60 frames a second for a strength up to 1.16, but at 144 only up to 1.07 and at 240 up to
// 1.04. A plant above that bends further every frame until it lies in the ground: the purple flowers of the field sank
// out of sight as the hero came near. The share is kept at what carries as much over as at 60 frames a second does;
// slower frames keep the game's. How fast a plant stands up again follows the damping, which stays as it is. That the
// flowers fold, and that the share is where to mend it, is the Longshot project's find (its flower program in
// game/mods/grass; GPL-3.0, read for behaviour).
static void plant_spring(uint64_t sp) {
    static uint8_t said;
    float share, damp;
    memcpy(&share, (const void *)(uintptr_t)(sp + 0x180), 4), memcpy(&damp, (const void *)(uintptr_t)(sp + 0x184), 4);
    if (!(share > 0.0f && share < 1.0f && damp > 0.9f && damp <= 1.0f)) return;   // not the words this is about
    float least = 1.0f - 0.866f * 0.99f / damp;
    if (share >= least - 0.0005f) return;   // (60 frames a second itself, within its rounding)
    if (!__atomic_load_n(&said, __ATOMIC_RELAXED) && !__atomic_exchange_n(&said, 1, __ATOMIC_RELAXED))
        rt_log("oot: short frames: the plants bend back by %g a frame, not %g (damping %g)", (double)least, (double)share, (double)damp);
    memcpy((void *)(uintptr_t)(sp + 0x180), &least, 4);
}

// main+0x569cb4, right after a call and its following str w27, [sp, #0x408]: the block is at sp+0x168, the radius at sp+0x204,
// the fades' reciprocals at sp+0x190 and sp+0x194. Changes no register. The game makes the block anew each time, so
// nothing adds up.
static void grass_view(Cpu *c) {
    static uint8_t said;
    float n = grass_reach();
    if (!__atomic_load_n(&said, __ATOMIC_RELAXED) && !__atomic_exchange_n(&said, 1, __ATOMIC_RELAXED)) {
        float r, a, b;
        memcpy(&r, (const void *)(uintptr_t)(c->sp + 0x204), 4);
        memcpy(&a, (const void *)(uintptr_t)(c->sp + 0x190), 4), memcpy(&b, (const void *)(uintptr_t)(c->sp + 0x194), 4);
        rt_log("oot: the grass view's radius %g m, fades %g %g; drawn %gx as far (set grassreach)", (double)r, (double)a, (double)b,
               (double)n);
    }
    plant_spring(c->sp);
    if (n == 1.0f) return;
    scale(c->sp + 0x204, n);
    scale(c->sp + 0x190, 1.0f / n), scale(c->sp + 0x194, 1.0f / n);
}

__attribute__((constructor)) static void oot_grass_register(void) { rt_register_host(HOST_GRASS_REACH, grass_view); }

#endif
