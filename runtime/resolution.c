// Game resolution: the size the game composes its frame in (its output: canvas, UI and swapchain) and the size of its
// 3D scene, above the shipped 1920x1080 and 1600x900. The game does the rendering itself, as with the community
// resolution mods (UltraCam, Visual Fixes): the patch sets output and scene (recomp/patches-v121.txt,
// patches-v143.txt; MacNativeGames games/totk/runtime/game_patches.c and game_patches_v143.c, MIT, Copyright (c) 2026
// MacNativeGames contributors) make the game read both sizes from the patch page, and the texture heap that holds the
// output- and scene-sized render targets grows with them.
//
// Settings, read at start: REKARINA_OUTPUT_RES = <w>x<h> (default 1920x1080, the game's own), REKARINA_RENDER_SCALE = the
// scene's size relative to the output: "game" (default, 5/6, the game's 1600x900 at 1080p) or a percentage; above 100
// the game supersamples its scene, which smooths edges (anti-aliasing) at the cost of GPU time. The game's own final
// pass (FSR 1 EASU) scales the scene to the output; the present scales the output to the window (vk_fsr.c).
//
// Patch page: +16 the scene size {w, h} as floats, +32 the output size and +48 the swapchain size as {w, h} in one
// 64-bit word, +40 the renderer (1.2.1) or display configuration (1.4.3) the patched code stores there.
// +56 the camera's aspect ratio as a float when the output is not 16:9 (set aspect), +60 the field-of-view factor
// (set fov, res_fov_live).
// 1.4.3 scales the scene it reads by output width / 1920 (a 2560x1440 output renders its 1600x900 scene at 2128x1200;
// MacNativeGames measured the same), so its page holds the wanted size divided by that factor and the game's 5/6 needs
// no scene patch. 1.2.1 renders the size it reads (1600x900 on a 2560x1440 output): its page holds the wanted size, and
// the scene set is on whenever the output differs from 1920x1080.
//
// Heap: agl's DynamicTextureAllocator is one fixed heap, "DynamicTextureAllocatorMem" in
// System/HeapSize/Product.Nin_NX_NVN.HeapDef.byml.zs (113664 KiB, carved from "Graphics", 201728 KiB). At 2560x1440
// the shipped size runs out at the title screen. Both heaps grow by the same amount: the shipped size times the output's
// pixel ratio above 1920x1080 plus the scene's above 1600x900 (MacNativeGames' measurement: a 3440x1440 canvas with a
// 4620x1935 scene crashed at +258 MiB and loaded at +400 MiB; this formula gives +750 MiB there). romfs.c serves the
// rewritten table (res_heapdef_build) in place of the original; memory.c adds the amount to the application pool, so
// no other heap shrinks. Without the rewritten table (a RomFS that lacks it, a format this code does not know) the
// patch sets stay off and the game keeps its own sizes.
#ifndef _WIN32
#include <dirent.h>
#endif
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zstd.h>

#include "cfg.h"
#include "host.h"
#include "platform/platform.h"

#define BASE_W 1920
#define BASE_H 1080
#define SCENE_W 1600
#define SCENE_H 900
#define DTA_KIB 113664u      // DynamicTextureAllocatorMem, shipped
#define SCENE_MAX 4096       // per side, as MacNativeGames' REKARINA_RENDER_RES
#define SHADOW_BASE 960      // the sun shadow map's base size (its cascades: a D16 array of 4 layers)

static struct {
    int decided;
    unsigned ow, oh, sw, sh;   // output and scene
    int scene_set;             // the scene differs from the game's 5/6 of the output
    int heapdef_ok;            // romfs.c serves the grown HeapDef
    int on;                    // res_init switched the patch sets on
    unsigned shadow;           // fixed sun shadow map size (REKARINA_SHADOW_RES), 0: the game's own
    double dlss_k;             // REKARINA_DLSS quality/balanced/performance/ultra_performance: the scene's share of the output, else 0
    double base_k;             // the scene's share without a DLSS mode (render_scale, or the game's 5/6)
    unsigned hw, hh;           // the largest scene a DLSS mode change can ask for: the heap is sized for it
    int live;                  // 1.4.3 with DLSS able to run: the DLSS mode can change while the game runs
} R;

// The scene size is decided before the device exists, so NGX cannot be asked yet. NGX loads DLSS from nvngx_dlss.dll
// next to rekarina.exe on Windows, libnvidia-ngx-dlss.so.<version> next to totk on Linux (vk_dlaa.c vk_dlaa_init):
// without that file DLSS never runs, and a DLSS mode would leave the game's plain scaling at 50..67 % of the output.
static int dlss_dll(void) {
#ifdef _WIN32
    char exe[1024], path[1024 + 32];
    if (!plat_exe_path(exe, sizeof exe)) return 1;
    char *last = plat_last_sep(exe);
    if (!last) return 1;
    snprintf(path, sizeof path, "%.*s/nvngx_dlss.dll", (int)(last - exe), exe);
    return plat_file_exists(path);
#else
    char exe[1024];
    if (!plat_exe_path(exe, sizeof exe)) return 1;
    char *last = plat_last_sep(exe);
    if (!last) return 1;
    *last = 0;
    DIR *d = opendir(exe);
    if (!d) return 1;
    int found = 0;
    for (struct dirent *e; !found && (e = readdir(d));)
        found = !strncmp(e->d_name, "libnvidia-ngx-dlss.so.", 22);
    closedir(d);
    return found;
#endif
}

int res_dlss_model_present(void) { return dlss_dll(); }

// The scene size for a share k of the output, within SCENE_MAX per side.
static void scene_for(double k, unsigned *w, unsigned *h) {
    double sw = R.ow * k, sh = R.oh * k;
    double fit = fmin(1.0, fmin(SCENE_MAX / sw, SCENE_MAX / sh));
    *w = (unsigned)(sw * fit + 0.5);
    *h = (unsigned)(sh * fit + 0.5);
}

// The scene's share of the output for a REKARINA_DLSS mode; 0 for dlaa (the scene keeps base_k), while DLSS/DLAA is off
// (the mode the menu still holds would shrink the scene for the plain upscaler) and where DLSS cannot run (dlss_dll).
static double dlss_share(const char *m) {
    static const struct { const char *name; double k; } dlss[] = {
        {"quality", 2.0 / 3.0}, {"balanced", 0.58}, {"performance", 0.5}, {"ultra_performance", 1.0 / 3.0}};
    static int dll = -1;
    if (!cfg_bool("REKARINA_DLAA")) return 0;
    for (int i = 0; i < (int)(sizeof dlss / sizeof dlss[0]); i++)
        if (!strcmp(m, dlss[i].name)) {
            if (dll < 0 && !(dll = dlss_dll())) {
#ifdef _WIN32
                rt_log("resolution: DLSS %s needs nvngx_dlss.dll next to " RT_EXE_FILE ", which is missing: the scene follows "
                       "render_scale", m);
#else
                rt_log("resolution: DLSS %s needs libnvidia-ngx-dlss.so.<version> next to totk, which is missing: the "
                       "scene follows render_scale", m);
#endif
            }
            return dll ? dlss[i].k : 0;
        }
    return 0;
}

static void decide(void) {
    if (R.decided) return;
    R.decided = 1;
    R.ow = BASE_W;
    R.oh = BASE_H;
    const char *o = cfg_value("REKARINA_OUTPUT_RES");
    unsigned w = 0, h = 0;
    char tail;
    if (sscanf(o, "%ux%u%c", &w, &h, &tail) == 2 && w >= 1280 && h >= 720 && w <= 7680 && h <= 4320) {
        R.ow = w & ~1u;
        R.oh = h & ~1u;
    } else {
        rt_log("resolution: REKARINA_OUTPUT_RES=%s is not <width>x<height> in 1280x720..7680x4320; 1920x1080", o);
    }
    const char *s = cfg_value("REKARINA_RENDER_SCALE");
    double k = 5.0 / 6.0;
    if (strcmp(s, "game")) {
        char *end;
        double pct = strtod(s, &end);
        if (end != s && !*end && pct >= 25 && pct <= 400) {
            k = pct / 100.0;
            R.scene_set = 1;
        } else {
            rt_log("resolution: REKARINA_RENDER_SCALE=%s is not game or a percentage 25..400; game", s);
        }
    }
    // A DLSS mode other than dlaa sets the scene size instead. On 1.4.3 with DLSS able to run (DLAA on, the DLL there)
    // the mode can change while the game runs (res_dlss_mode): the scene patch is then always on and the heap is sized
    // for the largest scene the modes ask for. Everyone else keeps the game's own scene size and its dynamic resolution
    // unless render_scale or a DLSS mode asks for another, and a heap sized for that scene alone.
    R.base_k = k;
    R.live = RT_V143 && cfg_bool("REKARINA_DLAA") && dlss_dll();
    const char *m = cfg_value("REKARINA_DLSS");
    R.dlss_k = dlss_share(m);
    if (R.dlss_k) rt_log("resolution: DLSS %s: the scene at %.0f %% of the output (render_scale ignored)", m, R.dlss_k * 100);
    double sk = R.dlss_k ? R.dlss_k : k;
    if (R.live || R.dlss_k || R.ow * sk > SCENE_MAX || R.oh * sk > SCENE_MAX) R.scene_set = 1;
    scene_for(sk, &R.sw, &R.sh);
    if (R.live) scene_for(fmax(k, 2.0 / 3.0), &R.hw, &R.hh);
    else R.hw = R.sw, R.hh = R.sh;
    const char *sr = cfg_value("REKARINA_SHADOW_RES");
    if (strcmp(sr, "game")) {
        unsigned n = (unsigned)atoi(sr);
        if (n >= 256 && n <= 4096 && !(n & 7)) R.shadow = n;
        else rt_log("resolution: REKARINA_SHADOW_RES=%s is not game or a size 256..4096 (a multiple of 8); game", sr);
    }
}

// Texture heap for a sun shadow map above the base size: the four layers of 2 bytes, three maps in flight (the engine
// makes the array anew each frame).
static uint64_t shadow_kib(void) {
    return R.shadow > SHADOW_BASE ? ((uint64_t)R.shadow * R.shadow - SHADOW_BASE * SHADOW_BASE) * 8 * 3 / 1024 : 0;
}

static int bigger(void) {
    decide();
    return R.ow != BASE_W || R.oh != BASE_H || R.scene_set || shadow_kib();
}

// The generated C carries the output and scene patch sets for the builds that have them. Without them (OoT) the game draws
// at its own sizes, and its heap grows for its full-size scene and its widescreen picture instead (widescreen.c).
int res_adjustable(void) { return rt_patch_set("output") >= 0 && rt_patch_set("scene") >= 0; }

uint64_t res_heap_extra_kib(void) {
    if (!res_adjustable()) return wide_heap_extra_kib();   // OoT: its scene and widescreen picture (widescreen.c)
    if (!bigger()) return 0;
    double grow = fmax(0.0, (double)R.ow * R.oh / (BASE_W * BASE_H) - 1.0) +
                  fmax(0.0, (double)R.hw * R.hh / (SCENE_W * SCENE_H) - 1.0);
    uint64_t kib = grow > 0 ? (uint64_t)ceil(DTA_KIB * (1.0 + grow) / 1024.0) * 1024 - DTA_KIB : 0;
    return kib + ((shadow_kib() + 1023) & ~1023ull);   // whole MiB
}

uint64_t res_heap_extra_bytes(void) { return ((res_heap_extra_kib() << 10) + 0x1fffff) & ~0x1fffffull; }

// ---- the HeapDef table. BYML version 2..7, little endian ("YB"): a hash node is {u8 0xC1, u24 count} and count
// entries {u24 key index, u8 type, u32 value}; an int (type 0xD1) is stored in the entry, so a size changes in place.
typedef struct { uint8_t *p; size_t n; uint32_t keys; } Byml;

static int u32_at(const Byml *b, size_t off, uint32_t *v) {
    if (off + 4 > b->n) return 0;
    memcpy(v, b->p + off, 4);
    return 1;
}

static const char *key_name(const Byml *b, uint32_t k) {
    uint32_t head, at;
    if (!u32_at(b, b->keys, &head) || (head & 0xff) != 0xc2 || k >= head >> 8 || !u32_at(b, b->keys + 4 + 4 * k, &at) ||
        b->keys + at >= b->n || !memchr(b->p + b->keys + at, 0, b->n - b->keys - at))
        return NULL;
    return (const char *)b->p + b->keys + at;
}

// The offset of the value of hash node `node`'s entry `name`, which must have type `type`; 0 when there is none.
static size_t field(const Byml *b, uint32_t node, const char *name, uint8_t type) {
    uint32_t head;
    if (!u32_at(b, node, &head) || (head & 0xff) != 0xc1) return 0;
    for (uint32_t i = 0; i < head >> 8; i++) {
        uint32_t e;
        if (!u32_at(b, node + 4 + 8 * (size_t)i, &e)) return 0;
        const char *k = key_name(b, e & 0xffffff);
        if (k && !strcmp(k, name)) return e >> 24 == type ? node + 8 + 8 * (size_t)i : 0;
    }
    return 0;
}

static size_t heap_size_field(const Byml *b, uint32_t heaps, const char *heap) {
    size_t at = field(b, heaps, heap, 0xc1);
    uint32_t node;
    return at && u32_at(b, at, &node) ? field(b, node, "Size", 0xd1) : 0;
}

int res_heapdef_build(const void *in, size_t n, void **out, size_t *out_n) {
    uint64_t extra = res_heap_extra_kib();
    *out = NULL;
    if (!extra) return 0;
    if (ZSTD_getDictID_fromFrame(in, n)) {
        rt_log("resolution: the HeapDef table needs a zstd dictionary; the game keeps its own resolution");
        return 0;
    }
    unsigned long long raw = ZSTD_getFrameContentSize(in, n);
    if (raw == ZSTD_CONTENTSIZE_UNKNOWN || raw == ZSTD_CONTENTSIZE_ERROR || raw > (64u << 20)) {
        rt_log("resolution: the HeapDef table is not a zstd frame with a size; the game keeps its own resolution");
        return 0;
    }
    Byml b = {malloc((size_t)raw), (size_t)raw, 0};
    if (!b.p) return 0;
    size_t got = ZSTD_decompress(b.p, b.n, in, n);
    uint32_t root, heaps = 0;
    uint16_t ver = 0;
    if (!ZSTD_isError(got) && got == b.n && b.n >= 16) memcpy(&ver, b.p + 2, 2);
    size_t heaps_at = 0, dta_at = 0, gfx_at = 0;
    if (ver >= 2 && ver <= 7 && !memcmp(b.p, "YB", 2) && u32_at(&b, 4, &b.keys) && u32_at(&b, 12, &root) &&
        (heaps_at = field(&b, root, "Heaps", 0xc1)) && u32_at(&b, heaps_at, &heaps)) {
        dta_at = heap_size_field(&b, heaps, "DynamicTextureAllocatorMem");
        gfx_at = heap_size_field(&b, heaps, "Graphics");
    }
    if (!dta_at || !gfx_at) {
        rt_log("resolution: the HeapDef table has no DynamicTextureAllocatorMem / Graphics sizes; the game keeps its own "
               "resolution");
        free(b.p);
        return 0;
    }
    int32_t dta, gfx;
    memcpy(&dta, b.p + dta_at, 4);
    memcpy(&gfx, b.p + gfx_at, 4);
    int32_t dta2 = dta + (int32_t)extra, gfx2 = gfx + (int32_t)extra;
    memcpy(b.p + dta_at, &dta2, 4);
    memcpy(b.p + gfx_at, &gfx2, 4);
    size_t cap = ZSTD_compressBound(b.n);
    void *z = malloc(cap);
    size_t zn = z ? ZSTD_compress(z, cap, b.p, b.n, 9) : 0;
    free(b.p);
    if (!z || ZSTD_isError(zn)) {
        free(z);
        return 0;
    }
    *out = z;
    *out_n = zn;
    rt_log("resolution: HeapDef DynamicTextureAllocatorMem %d -> %d KiB, Graphics %d -> %d KiB", dta, dta2, gfx, gfx2);
    return 1;
}

void res_heapdef_served(void) { R.heapdef_ok = 1; }

// ---- sun shadow map size: each frame the engine sizes its shadow cascades to the area they cover, down to about 400 near
// the ground, which draws foliage shadows blocky, and each change of size moves the shadow texels, so leaf shadows jump.
// A fixed size (the shadow set, recomp/patches-v121.txt) keeps them still and sharper. Page +92.
static void shadow_init(uint8_t *page) {
    if (!R.shadow) {
        rt_log("resolution: sun shadow map sized by the game (REKARINA_SHADOW_RES=game)");
        return;
    }
    int set = rt_patch_set("shadow");
    if (set < 0) {
        rt_log("resolution: the generated C has no shadow patch set: the game sizes its shadow map");
        return;
    }
    int32_t n = (int32_t)R.shadow;
    memcpy(page + 92, &n, 4);
    rt_patch_switch(set, 1);
    rt_log("resolution: sun shadow map %ux%u (REKARINA_SHADOW_RES)", R.shadow, R.shadow);
}

// ---- start: the patch page and the sets
static uint64_t pack(unsigned w, unsigned h) { return (uint64_t)h << 32 | w; }

// REKARINA_SHADOW_RANGE (percent, 50 to 400; 100 = the game's): the sun's shadow cascades end at 20, 40, 80 and 160 m.
// Other values multiply those distances through the cascade patch set (recomp/patches-v143.txt), so the sharp first
// cascade reaches further and the visible steps between cascades move away from the player, at the cost of shadow
// texels per metre (REKARINA_SHADOW_SCALE pays that back).
static void res_shadow_range(void) {
    int pct = cfg_int("REKARINA_SHADOW_RANGE"), set = rt_patch_set("cascade");
    if (pct == 100) return;
    if (set < 0) {
        rt_log("resolution: the generated C has no cascade patch set; shadow_range stays 100");
        return;
    }
    float k = (float)(pct < 50 ? 50 : pct > 400 ? 400 : pct) / 100.0f, d[4] = {20 * k, 40 * k, 80 * k, 160 * k};
    memcpy((uint8_t *)rt_patch_page() + 64, d, sizeof d);
    rt_patch_switch(set, 1);
    rt_log("resolution: shadow cascades end at %g, %g, %g and %g m", d[0], d[1], d[2], d[3]);
}

void res_init(void) {
    res_shadow_range();
    if (!bigger()) {
        rt_log("resolution: the game's own (output 1920x1080, scene 1600x900)");
        shadow_init(rt_patch_page());
        return;
    }
    int output = rt_patch_set("output"), scene = rt_patch_set("scene");
    if (output < 0 || scene < 0) {
        rt_log("resolution: the generated C has no output and scene patch sets; the game keeps its own resolution");
        return;
    }
    fs_init();   // romfs.c serves the grown HeapDef from here on (res_heapdef_served)
    if (res_heap_extra_kib() && !R.heapdef_ok) {   // sizes at or below the shipped ones fit the shipped heaps
        rt_log("resolution: no grown HeapDef table; the game keeps its own resolution");
        return;
    }
    uint8_t *page = rt_patch_page();
    double k = RT_V143 ? (double)R.ow / BASE_W : 1.0;   // 1.4.3's own scaling of the scene with the output width
    int scene_on = R.scene_set || (!RT_V143 && (R.ow != BASE_W || R.oh != BASE_H));
    float sc[2] = {(float)(R.sw / k), (float)(R.sh / k)};
    uint64_t out = pack(R.ow, R.oh), none = 0;
    memcpy(page + 16, sc, sizeof sc);
    memcpy(page + 32, &out, 8);
    memcpy(page + 40, &none, 8);
    memcpy(page + 48, &out, 8);
    rt_patch_switch(output, R.ow != BASE_W || R.oh != BASE_H);
    rt_patch_switch(scene, scene_on);
    R.on = 1;
    if (R.live) g_fnprof = 1;   // until the game sets its render size: res_fn_hit, or res_present gives up
    // Another shape than 16:9 (more than 1% off): the camera takes the output's ratio (recomp/patches-v121.txt and
    // patches-v143.txt, set aspect), so a 21:9 output shows more of the world at the sides instead of a stretched 16:9 view. The HUD's layouts
    // for that shape come from romfs-patches-<w>x<h> (romfs.c overlay_init, tools/make_romfs_patches.py --aspect).
    double ratio = (double)R.ow / R.oh, game = (double)BASE_W / BASE_H;
    int aspect = rt_patch_set("aspect");
    if (!res_is_16x9(R.ow, R.oh)) {
        if (aspect < 0) {
            rt_log("resolution: output %ux%u is not 16:9 and this game version has no camera aspect patch; the view "
                   "is stretched", R.ow, R.oh);
        } else {
            float r = (float)ratio;
            memcpy(page + 56, &r, sizeof r);
            rt_patch_switch(aspect, 1);
            rt_log("resolution: camera aspect ratio %.4f (16:9 is %.4f)", ratio, game);
        }
    } else {
        rt_patch_switch(aspect, 0);   // the page holds no ratio
    }
    shadow_init(page);
    rt_log("resolution: output %ux%u, scene %ux%u%s; texture heap +%llu KiB", R.ow, R.oh, R.sw, R.sh,
           scene_on ? "" : " (the game's own 5/6 of the output)", (unsigned long long)res_heap_extra_kib());
}

// The scene's share of the output while an upscaler scales it, 0 where the scene has the output's size. OoT sets its
// scene by the mode wherever DLSS or FSR runs (frame_rate.c scene_share, the fixed path), with or without the DLSS
// model file; TotK's follows dlss_share, which needs the file. Until 2.0.10 OoT asked dlss_share too: on a Radeon
// without nvngx_dlss.dll FSR then ran at the 67 % scene's own size and the game's scaler stretched its picture (a
// tester's RX 6600 XT, FSR 4 at 1707x960 -> 1707x960 under a 2560x1440 window).
double res_fixed_scene_share(void);
static double upscale_k(void) {
    decide();
    double f = res_fixed_scene_share();
    if (f > 0) return f < 0.999 ? f : 0.0;
    return R.dlss_k;
}

// DLSS upscaling: textures are sampled for the output's resolution, not the scene's (NVIDIA's DLSS guide: a mip bias
// of log2(render / output)), so their detail survives the scaling. 0 without a DLSS mode.
float res_dlss_lod_bias(void) { return res_dlss_lod_bias_share(1.0f); }

// The same with share (0..1) of the extra level: log2(render / output) + share * extra.
float res_dlss_lod_bias_share(float share) {
    static float extra = 1e9f;   // DEBUG-BIAS: REKARINA_DLSS_BIAS_EXTRA=<levels> on top (NVIDIA's guide subtracts one more)
    if (extra > 1e8f) { const char *e = cfg_get("REKARINA_DLSS_BIAS_EXTRA"); extra = e ? (float)atof(e) : -1.0f; }
    double k = upscale_k();
    return k ? (float)log2(k) + share * extra : 0.0f;
}

// A DLSS mode that scales (REKARINA_DLSS quality ... ultra_performance); 0: the scene has the output's size (DLAA).
// Asked while an upscaler runs (vk_dlaa.c): OoT's share outside one is render_scale's, which no upscaler scales.
int res_dlss_upscales(void) { return upscale_k() != 0; }

// 16:9 within 1% (1366x768 counts): the shape the game's own layouts and camera are made for.
int res_is_16x9(unsigned w, unsigned h) {
    double rel = ((double)w / h) / ((double)BASE_W / BASE_H);
    return rel >= 0.99 && rel <= 1.01;
}

// The game resolution asks for a romfs-patches-<w>x<h> overlay: it is not 16:9 and the game version has the camera
// aspect patch (set aspect); the UI layouts of another shape only fit a camera that follows the same shape.
int res_wants_wide_overlay(const unsigned out[2]) {
    return !res_is_16x9(out[0], out[1]) && rt_patch_set("aspect") >= 0;
}

// Field of view (REKARINA_FOV, percent of the game's own, 50..140, live): the camera's vertical view angle times the
// factor on page +60 (recomp/patches-v143.txt, set fov). The horizontal angle follows through the aspect ratio. 100
// switches the set off, so the camera code is the game's own. Runs on a settings change (gfx_present.c
// window_settings_live), the first time at the first present.
#define FOV_MIN 50
#define FOV_MAX 140
// Events keep the game's own angle: the set is off while the event manager plays one (a conversation, a cutscene),
// checked at every present (res_present). Their cameras are framed for the game's angle, and their depth of field with
// them: at a lower field of view a tester's conversations were soft all over, the speaker included, and sharp at 100 %
// (Ciao, 2.0.11-rc.1). The ReLink port keeps event cameras at their authored angle the same way (its oot_fov.c, the
// event manager's +104; GPL-3.0, read for behaviour). REKARINA_FOV_EVENTS=1 scales them as before.
// The pause screen keeps it too (oot_menu_mouse.c oot_pause_age_ms: its last update within FOV_PAUSE_MS): its hero and
// item previews are 3D views framed for the game's angle, and at 70 % the hero's head left the top of his frame and
// an item's model sat at the right edge, cut off (Forgejo issue 14, an RX 580 at FOV 70; 2.0.10). The window is tight
// so that play comes back at the player's angle within a few frames of closing it.
__attribute__((weak)) int oot_event_playing(void) { return -1; }   // oot_warp.c
__attribute__((weak)) int oot_pause_age_ms(void) { return -1; }    // oot_menu_mouse.c
#define FOV_PAUSE_MS 100
static int fov_set = -2, fov_scaled, fov_on;
enum { FOV_PLAY, FOV_EVENT, FOV_PAUSE };
static int fov_scene(void) {   // what this present shows: play has the player's angle, the others the game's own
    static int events_too = -1;
    if (events_too < 0) events_too = rt_knob("FOV_EVENTS", "0") != 0;
    if (events_too) return FOV_PLAY;
    const int pa = oot_pause_age_ms();
    return pa >= 0 && pa < FOV_PAUSE_MS ? FOV_PAUSE : oot_event_playing() == 1 ? FOV_EVENT : FOV_PLAY;
}
static void fov_gate(int scene) {
    if (fov_set < 0) return;
    int want = fov_scaled && scene == FOV_PLAY;
    if (want == fov_on) return;
    int was = fov_on;   // -1: a settings change (fov_step), not an event's start or end
    fov_on = want;
    rt_patch_switch(fov_set, want);
    static int said;
    if (fov_scaled && (was >= 0 || !want) && said < 4)
        said++, rt_log("resolution: field of view %s", want ? "back on after an event or a pause screen"
                                                             : "the game's own while an event or a pause screen plays");
}
// A field of view of its own for an area (a player's wish, 2026-12-23: a closer camera in the crowded town than in the
// field). REKARINA_FOV_AREAS holds them, "<map>=<percent> <map>=<percent>", the map by the game's own name. The menu's
// second slider sets REKARINA_FOV_HERE, which lives as long as the game runs (cfg.c session_only): on arrival in an area
// it takes the area's value or none, and a change of it, the player's in the menu, goes into the area's entry. Every
// eighth present. The map's name changes when the new area can be seen already, so the new angle came as a jump; it comes
// as a zoom of REKARINA_FOV_ZOOM milliseconds (500; 0: at once) after an arrival (fov_step; the same player, 2026-12-24).
// REKARINA_FOV_ZOOM_IN and _OUT: the same for a zoom to a narrower and to a wider view alone (a wish of 2026-12-28).
// The arrival is watched for a field of view that is the same everywhere too: most entrances play an event, the hero
// walking in, at the game's own angle, and its end is where the zoom starts.
// REKARINA_FOV_PER_AREA=0: no area has its own, the entries stay for when it is on again. A file from before that key
// that holds entries has it on.
__attribute__((weak)) int oot_place_current(char *map, size_t n, int *child) { (void)map, (void)n, (void)child; return 0; }   // oot_warp.c
#define FOV_HERE "REKARINA_FOV_HERE"
#define FOV_AREAS "REKARINA_FOV_AREAS"
#define FOV_PER_AREA "REKARINA_FOV_PER_AREA"
static int fov_arrived;                 // the hero came into another area: fov_step has not seen it yet
static volatile int fov_areas_forget;   // the menu's reset (another thread's): the area counts as one just entered
int res_fov_areas_count(void) {
    const char *all = cfg_get(FOV_AREAS);
    int n = 0;
    for (const char *p = all ? all : ""; (p = strchr(p, '=')); p++) n++;
    return n;
}
void res_fov_areas_reset(void) {
    const char *k[] = {FOV_AREAS, FOV_HERE};
    cfg_reset(k, 2);
    __atomic_store_n(&fov_areas_forget, 1, __ATOMIC_RELEASE);
}
static void fov_area_tick(void) {
    static char at[64], here[8];
    static unsigned n;
    static int was_on = -1;
    if (was_on < 0 && !cfg_is_set(FOV_PER_AREA) && res_fov_areas_count()) cfg_set(FOV_PER_AREA, "1");
    const int on = atoi(cfg_value(FOV_PER_AREA)) != 0;
    if (on != was_on || __atomic_exchange_n(&fov_areas_forget, 0, __ATOMIC_ACQ_REL)) {
        const char *k = FOV_HERE;
        const char *cur = cfg_get(FOV_HERE);
        if (!on && cur && *cur) cfg_reset(&k, 1);
        was_on = on, at[0] = here[0] = 0;
    }
    if (!on && !fov_scaled) return;
    char map[64], list[2048];
    int child = 0;
    if (++n % 8 || !oot_place_current(map, sizeof map, &child) || !map[0]) return;
    const char *cur = cfg_get(FOV_HERE), *all = cfg_get(FOV_AREAS);
    if (!cur) cur = "";
    int arrived = strcmp(map, at) != 0, changed = !arrived && strcmp(cur, here);
    if (!on) {
        if (arrived) fov_arrived = 1, snprintf(at, sizeof at, "%s", map);
        return;
    }
    if (!arrived && !changed) return;
    char found[8] = "";
    size_t o = 0, ml = strlen(map);
    list[0] = 0;
    for (const char *p = all ? all : ""; *(p += strspn(p, " ,;"));) {   // the entries, this area's apart
        size_t l = strcspn(p, " ,;");
        if (l > ml && p[ml] == '=' && !strncmp(p, map, ml)) snprintf(found, sizeof found, "%.*s", (int)(l - ml - 1), p + ml + 1);
        else if (o + l + 2 < sizeof list) o += (size_t)snprintf(list + o, sizeof list - o, "%s%.*s", o ? " " : "", (int)l, p);
        p += l;
    }
    if (arrived) {
        snprintf(at, sizeof at, "%s", map);
        snprintf(here, sizeof here, "%s", atoi(found) ? found : "");
        const char *k = FOV_HERE;
        if (*here) cfg_set(FOV_HERE, here);
        else if (*cur) cfg_reset(&k, 1);
        res_fov_live();   // now, not at the present path's next look: fov_step knows an area's value from a slider's by it
        fov_arrived = 1;
        return;
    }
    snprintf(here, sizeof here, "%s", cur);
    if (*here && o + ml + strlen(here) + 3 < sizeof list) snprintf(list + o, sizeof list - o, "%s%s=%s", o ? " " : "", map, here);
    const char *k = FOV_AREAS;
    if (list[0]) cfg_set(FOV_AREAS, list);
    else cfg_reset(&k, 1);
}

static volatile int fov_want = 100;   // percent, by the settings (res_fov_live); fov_step brings the camera there
void res_fov_live(void) {
    const char *here = cfg_get(FOV_HERE);   // the area's own, where it has one
    int pct = here && atoi(here) > 0 ? atoi(here) : cfg_int("REKARINA_FOV");
    __atomic_store_n(&fov_want, pct < FOV_MIN ? FOV_MIN : pct > FOV_MAX ? FOV_MAX : pct, __ATOMIC_RELAXED);
}

// At each present, on the game's thread: a slider's value at once, an arrival's as a zoom from what the picture has. That
// is the game's own angle while the entrance's event plays, so the zoom waits for the event's end (the first one within
// FOV_ARRIVAL_NS), and starts again there should it be on its way. Only presents that show play move it on, a long one by
// 50 ms: an area's first frames are the long ones. By the clock from the arrival on it was over, or a second had passed,
// before the event ended, and the new angle came as a jump.
#define FOV_ARRIVAL_NS 30000000000ull
static void fov_step(int scene) {
    static double now_pct = 100, now_vert = 1.0, from = 100, at_ms = -1;   // at_ms: how far the zoom is; -1: none
    static uint64_t last, arrival;   // the present before this one; an arrival whose event has not ended yet
    static int to = 100, zoom_ms = -1, in_ms, out_ms, was = FOV_PLAY;
    const int want = __atomic_load_n(&fov_want, __ATOMIC_RELAXED), arrived = fov_arrived;
    // a picture narrower than 16:9 widens the vertical angle as well (widescreen.c wide_fov_factor)
    const double vert = wide_fov_factor(), shown = was == FOV_PLAY ? now_pct * now_vert : 100;
    const uint64_t now = plat_now_ns();
    const double dt = last ? (double)(now - last) / 1e6 : 0;
    const int ended = was == FOV_EVENT && scene == FOV_PLAY;
    if (arrived) arrival = now, fov_arrived = 0;
    const int again = ended && (at_ms >= 0 || (arrival && now - arrival < FOV_ARRIVAL_NS));
    if (ended) arrival = 0;
    last = now, was = scene;
    if (want == to && at_ms < 0 && !again && vert == now_vert) return;
    if (fov_set == -2) fov_set = rt_patch_set("fov");
    if (fov_set < 0) {
        if (want != to) rt_log("resolution: this game version has no field-of-view patch; REKARINA_FOV=%d does nothing", want);
        to = want, now_vert = vert;
        return;
    }
    if (zoom_ms < 0) {
        const char *e = cfg_get("REKARINA_FOV_ZOOM"), *in = cfg_get("REKARINA_FOV_ZOOM_IN"), *wide = cfg_get("REKARINA_FOV_ZOOM_OUT");
        zoom_ms = e && *e ? atoi(e) : 500;
        in_ms = in && *in ? atoi(in) : zoom_ms, out_ms = wide && *wide ? atoi(wide) : zoom_ms;
    }
    if (want != to || again) {
        static int said;
        zoom_ms = want * vert < shown ? in_ms : out_ms;
        const int zoom = zoom_ms > 0 && (arrived || again);
        char how[40] = "";
        if (zoom) snprintf(how, sizeof how, ", as a zoom of %d ms", zoom_ms);
        if (want != to)
            rt_log("resolution: field of view %d%% of the game's%s%s", want, how,
                   vert != 1.0 ? ", the vertical view widened for a picture narrower than 16:9" : "");
        else if (zoom && shown != want * vert && said < 8)
            said++, rt_log("resolution: the entrance's event is over: field of view %d%%%s", want, how);
        to = want, from = shown / vert, at_ms = zoom ? 0 : -1;
    } else if (at_ms >= 0 && scene == FOV_PLAY)
        at_ms += dt < 50 ? dt : 50;
    double pct = to;
    if (at_ms >= 0) {
        double x = at_ms / zoom_ms;
        if (x < 1) x = x * x * (3 - 2 * x), pct = from * pow(to / from, x);   // even steps of magnification
        else at_ms = -1;
    }
    now_pct = pct, now_vert = vert;
    const float k = (float)(pct / 100.0 * vert);
    memcpy((uint8_t *)rt_patch_page() + 60, &k, sizeof k);   // before the switch: a site that sees it on reads k
    const int scaled = k != 1.0f;
    if (scaled != fov_scaled) fov_scaled = scaled, fov_on = -1;   // fov_gate switches the set now and at each present
    fov_gate(scene);
}

void res_wanted(unsigned out[2]) {
    decide();
    out[0] = R.ow, out[1] = R.oh;
}

// A REKARINA_DLSS change while the game runs (vk_dlaa.c, at a present): the new scene size goes to the patch page, where
// the game reads it when it sets its render size (main+0x585e48). 1.4.3 does that once, at start: its renderer setup
// (main+0x7000e67028) calls main+0x585bd0(renderer, force), which picks the console mode's sizes and flags the render
// targets for re-creation. The setup call is caught through the function-entry hook (res_fn_hit, on only until then),
// and the next nvnQueuePresentTexture on the game's thread calls it again with force set (res_present), between frames
// as at start. The heap was sized for the largest scene a mode asks for. 1 when the size changed.
#define SET_RENDER_SIZE 0x7000585bd0ull
static uint64_t renderer;          // x0 of the game's own call of SET_RENDER_SIZE
static volatile int size_pending;  // the page holds a size the game has not set yet

void res_fn_hit(uint64_t addr, uint64_t x0) {
    if (addr != SET_RENDER_SIZE) return;
    renderer = x0;
    g_fnprof = 0;
    rt_log("resolution: renderer at %#llx; the scene size can change while the game runs", (unsigned long long)x0);
}

void res_present(Cpu *c) {
    const int scene = fov_scene();
    fov_step(scene);
    fov_gate(scene);   // events keep the game's angle
    fov_area_tick();
    // The hook runs on every guest function entry while it waits: should the game set its render size before
    // res_init or never, it stops after 1800 presents (half a minute at 60 fps) and modes change at the next start.
    static unsigned waited;
    if (g_fnprof && !renderer && ++waited == 1800) {
        g_fnprof = 0;
        rt_log("resolution: the game's render size setup was not seen; DLSS modes change at the next start");
    }
    if (!size_pending || !renderer) return;
    size_pending = 0;
    Cpu keep = *c;   // the guest's registers as at the present call: the setup runs as if it never happened
    rt_call(c, SET_RENDER_SIZE, 2, (uint64_t)renderer, (uint64_t)1);
    memcpy(c->x, keep.x, sizeof c->x);
    memcpy(c->v, keep.v, sizeof c->v);
    c->nzcv = keep.nzcv, c->fpsr = keep.fpsr;
    rt_log("resolution: the game set the scene size %ux%u", R.sw, R.sh);
}

int res_dlss_mode(const char *m) {
    decide();
    double k = dlss_share(m);
    if (k == R.dlss_k || !R.on) return 0;
    if (!RT_V143 || !renderer) {
        rt_log("resolution: DLSS %s takes effect at the next start (the game set its render size already)", m);
        return 0;
    }
    R.dlss_k = k;
    unsigned w, h;
    scene_for(k ? k : R.base_k, &w, &h);
    if (w == R.sw && h == R.sh) return 0;
    double s = RT_V143 ? (double)R.ow / BASE_W : 1.0;
    float sc[2] = {(float)(w / s), (float)(h / s)};
    memcpy((uint8_t *)rt_patch_page() + 16, sc, sizeof sc);
    R.sw = w, R.sh = h;
    size_pending = 1;
    rt_log("resolution: DLSS %s: scene %ux%u", m, w, h);
    return 1;
}

void res_sizes(unsigned out[2], unsigned scene[2]) {
    decide();
    out[0] = R.on ? R.ow : BASE_W, out[1] = R.on ? R.oh : BASE_H;
    scene[0] = R.on ? R.sw : SCENE_W, scene[1] = R.on ? R.sh : SCENE_H;
}
