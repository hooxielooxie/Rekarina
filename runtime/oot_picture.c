// The picture's size changed in the running game (OoT 1.1.1, main build e0f3ccfa): the game's half of widescreen.c "The
// picture's height without a restart".
//
// The engine keeps one picture object ([[[main+0x4c829c0]]+0xd8]): a record of 0x208 bytes for each of its two modes
// (+0xf0; docked, then handheld) with the mode's size (+4, +8) and, for each class of display (three: 2160, 1440 and
// 1080 lines), the share of that size it draws, across and down (+0x1e4, floats). The picture it draws is at +0x10 and
// +0x14. A function of the frame (main+0x6502e0) works that size out again whenever the mode, the display's class or the
// sub-size it was made for (+0x54d, a byte) differs from the one asked for (+0x54c or +0x54e), then tells the renderer,
// which makes its targets anew and sets the window's crop to the new size: the console's way when it is put in its
// dock. So other shares in the records and a sub-size that never matches (+0x54d) are a new picture at the next frame.
// The game writes the byte back itself. The shares are at most the ones the game started with: its window's textures and
// its texture heap were made for that size.
#ifdef GAME_OOT
#include <math.h>
#include <stdint.h>
#include <string.h>

#include "cpu.h"
#include "host.h"
#include "platform/platform.h"

#if __has_include("patches.h")
#include "layout.h"
#include "patches.h"
#endif

#if defined(RT_PATCH_PAGE)
#define PICTURE_ROOT (MOD_MAIN_BASE + 0x4c829c0)
#define MODE_AT(m) (0xf0u + 0x208u * (unsigned)(m))
#define SHARES_AT 0x1e4u   // in a mode's record: class 0 across, down, class 1 across, ...
#define NSHARES 6
#define SUB_NOW 0x54du
#define SUB_NONE 0x7e      // a sub-size the game has no record of: it never equals the one asked for

static uint64_t object;                 // the picture object the shares below were read from
static float first[2][NSHARES];         // its shares as the game set them
static float put[2][NSHARES];           // and as written last

static uint64_t g64(uint64_t a) {
    uint64_t v = 0;
    return a >= 0x10000 && a < RT_ADDRESS_LIMIT && !(a & 7) && plat_mem_read(a, &v, 8) ? v : 0;
}

// The object, once its records hold a w x h picture (the one the game started with) and shares that make sense; else 0.
static uint64_t picture_object(unsigned w, unsigned h) {
    uint64_t o = g64(g64(g64(PICTURE_ROOT)) + 0xd8);
    int32_t size[2];
    if (!o || !plat_mem_read(o + MODE_AT(0) + 4, size, 8)) return 0;
    if (size[0] != (int32_t)w || size[1] != (int32_t)h) {
        static int said;
        if (!said++)
            rt_log("picture: the game's record holds %dx%d, not %ux%u: the height changes with a restart only", size[0],
                   size[1], w, h);
        return 0;
    }
    return o;
}

// The game draws a w x h picture from its next frame on, of the sw x sh it started with (w <= sw, h <= sh). Called at
// every present while the picture is not the first one, too: a record the game filled again gets the shares again. 1: the
// game has them.
int oot_picture_size(unsigned w, unsigned h, unsigned sw, unsigned sh) {
    uint64_t o = picture_object(sw, sh);
    if (!o) return 0;
    float now[2][NSHARES];
    for (int m = 0; m < 2; m++)
        if (!plat_mem_read(o + MODE_AT(m) + SHARES_AT, now[m], sizeof now[m])) return 0;
    if (o != object || memcmp(now, put, sizeof now)) {   // the game's own values: a new object, or a record filled again
        for (int m = 0; m < 2; m++)
            for (int i = 0; i < NSHARES; i++)
                if (!(now[m][i] > 0.0f && now[m][i] <= 1.0f)) return 0;
        memcpy(first, now, sizeof first);
        memcpy(put, now, sizeof put);
        object = o;
    }
    // A hair over the size: the game cuts the product to whole pixels.
    double kx = w >= sw ? 1.0 : (w + 0.05) / sw, ky = h >= sh ? 1.0 : (h + 0.05) / sh;
    float want[2][NSHARES];
    for (int m = 0; m < 2; m++)
        for (int i = 0; i < NSHARES; i++) want[m][i] = (float)(first[m][i] * (i & 1 ? ky : kx));
    if (!memcmp(want, put, sizeof want)) return 1;
    for (int m = 0; m < 2; m++) rk_gmemcpy(o + MODE_AT(m) + SHARES_AT, want[m], sizeof want[m]);
    memcpy(put, want, sizeof put);
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
    const uint8_t none = SUB_NONE;
    rk_gmemcpy(o + SUB_NOW, &none, 1);   // last: the frame that sees it reads the shares above
    return 1;
}
#endif
#endif
