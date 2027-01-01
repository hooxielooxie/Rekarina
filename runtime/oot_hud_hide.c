// Hiding the game's interface in play (REKARINA_HUD, live): "full" the game's own, "no_map" without the minimap, "hidden"
// without the hearts, the magic, the items, the action prompts, the guides, the ride's gauge and the minimap: a clean
// picture to play or to take pictures in. Menus, talk, the pause screen and its map stay as they are. A key flips
// between hidden and shown in play (REKARINA_HUD_KEY, the window's thread: oot_hud_key).
//
// Every screen of the game's interface is updated once a frame through one function, which also draws it; the site
// menumouse calls the host there before the work (oot_menu_mouse.c menu_update). A screen draws through two projection
// matrices it keeps at screen+0x1c0 (4 x 4 floats each; the first scales by 2/3840 and 2/2160, the second the same with
// y flipped). With the four scales at 0 its panes cover no pixel, while its animations and its input go on, so the
// interface is right again in the frame it comes back. That a zero projection hides a screen, and which screens make up
// the interface in play, was read from the Longshot project's widescreen mod (GPL-3.0: read for behaviour, this is our
// own code); it puts the values back after each update, this file keeps them until the screen is shown again.
// REKARINA_HUD_HIDE=0: never touches a projection (a test).
#include <math.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "cfg.h"
#include "host.h"
#include "oot_freecam.h"
#include "platform/platform.h"

#if __has_include("patches.h")
#include "layout.h"
#include "patches.h"
#endif

#if defined(GAME_OOT) && defined(RT_PATCH_PAGE)

#define PROJECTION 0x1c0
static const int kScale[4] = {0, 5, 16, 21};   // the scales across and up of both matrices, by the float's index

// The screens by their vtable in module main.
#define MAP_VTABLE (MOD_MAIN_BASE + 0x4be8300ull)   // the minimap (its byte at +0x2350 is 1) and the pause screen's map
#define MAP_IS_MINI 0x2350
static const uint32_t kPlay[] = {
    0x4beb710,   // hearts, magic, items
    0x4beafe0,   // the dive's gauge
    0x4be5a50,   // the action prompts
    0x4be2d48,   // the action guide
    0x4be5318,   // the controls guide
    0x4be7400,   // the ride's gauge
};

enum { HUD_FULL, HUD_NO_MAP, HUD_HIDDEN };
static int hud_mode(void) {   // the setting, read again after a change (every screen's update asks)
    if (oot_freecam_on()) return HUD_HIDDEN;   // a flight of the free camera
    static _Atomic unsigned seen = ~0u;
    static _Atomic int mode;
    unsigned v = cfg_version();
    if (atomic_load_explicit(&seen, memory_order_acquire) != v) {
        const char *e = cfg_value("REKARINA_HUD");
        atomic_store_explicit(&mode, !strcmp(e, "hidden") ? HUD_HIDDEN : !strcmp(e, "no_map") ? HUD_NO_MAP : HUD_FULL,
                              memory_order_relaxed);
        atomic_store_explicit(&seen, v, memory_order_release);
    }
    return atomic_load_explicit(&mode, memory_order_relaxed);
}

// The screens hidden now, with the scales they had. One screen is updated by one thread at a time; the lock is for the
// table, as several of the game's threads run screens.
static struct { uint64_t screen; float scale[4]; } hid[16];
static PlatMutex hid_lock = PLAT_MUTEX_INIT;
static _Atomic int n_hid;

static int hides(uint64_t screen, uint64_t vt, int mode) {
    if (mode == HUD_FULL) return 0;
    if (vt == MAP_VTABLE) return *(const uint8_t *)(uintptr_t)(screen + MAP_IS_MINI) == 1;
    if (mode != HUD_HIDDEN) return 0;
    for (size_t i = 0; i < sizeof kPlay / sizeof *kPlay; i++)
        if (vt == MOD_MAIN_BASE + kPlay[i]) return 1;
    return 0;
}

// The site menumouse, before a screen's update (x0 the screen, checked by the caller to be an object's address).
void oot_hud_screen(uint64_t screen) {
    int mode = hud_mode();
    if (mode == HUD_FULL && !atomic_load_explicit(&n_hid, memory_order_acquire)) return;
    static int on = -1;
    if (on < 0) on = rt_knob("HUD_HIDE", "1");
    if (!on) return;
    int want = hides(screen, *(const uint64_t *)(uintptr_t)screen, mode);
    float *m = (float *)(uintptr_t)(screen + PROJECTION);
    plat_mutex_lock(&hid_lock);
    int at = -1, spare = -1;
    for (int i = 0; i < 16; i++) {
        if (hid[i].screen == screen) at = i;
        else if (!hid[i].screen && spare < 0) spare = i;
    }
    int zero = m[0] == 0 && m[5] == 0 && m[16] == 0 && m[21] == 0;
    if (want && !zero) {
        // only the pair every screen has, so another object at a freed screen's address is left alone; a screen that
        // set its projection anew while hidden is taken again with the new values
        int pair = isfinite(m[0]) && isfinite(m[5]) && m[0] > 0 && m[5] > 0 && m[16] == m[0] && m[21] == -m[5];
        if (at < 0) at = spare;
        if (pair && at >= 0) {
            if (!hid[at].screen) atomic_fetch_add_explicit(&n_hid, 1, memory_order_release);
            hid[at].screen = screen;
            for (int i = 0; i < 4; i++) hid[at].scale[i] = m[kScale[i]], m[kScale[i]] = 0;
        }
    } else if (!want && at >= 0) {
        if (zero)
            for (int i = 0; i < 4; i++) m[kScale[i]] = hid[at].scale[i];
        hid[at].screen = 0;
        atomic_fetch_sub_explicit(&n_hid, 1, memory_order_release);
    }
    plat_mutex_unlock(&hid_lock);
}

// The key (the window's thread): hidden, or what was shown before it was hidden ("full" after a start with it hidden).
void oot_hud_key(void) {
    static char before[8] = "full";
    const char *now = cfg_value("REKARINA_HUD");
    int hidden = !strcmp(now, "hidden");
    if (!hidden) snprintf(before, sizeof before, "%s", now);
    cfg_set("REKARINA_HUD", hidden ? before : "hidden");
    cfg_save_soon();
    rt_log("the game's interface in play: %s (the key of REKARINA_HUD_KEY)", cfg_value("REKARINA_HUD"));
}

#else
void oot_hud_screen(uint64_t screen) { (void)screen; }
void oot_hud_key(void) {}
#endif
