// Intel XeSS Super Resolution through Intel's libxess.dll, loaded at run time from beside the executable, in the place of
// DLSS in vk_dlaa.c (REKARINA_TAA = xess). The library is Intel's, under its own license, and Rekarina does not carry it; no
// SDK code is compiled in: the few types and entry points used are declared here after Intel's XeSS-SR developer guide.
//
// XeSS takes the inputs vk_dlaa.c makes for DLSS and FSR: the scene's light (linear HDR), its depth (smaller is nearer)
// and the motion vectors at the render size, in render pixels from this frame to the one before.
//
// Unlike FSR it wants device extensions and features (VK_EXT_mutable_descriptor_type and what else the library names),
// so they are asked for before the device is made. Its inputs must be in SHADER_READ_ONLY_OPTIMAL: the images live in
// GENERAL and are moved there and back around its dispatches.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "host.h"
#include "platform/platform.h"
#include "vk.h"
#include "vk_xess.h"

#define XESS_LIB "libxess.dll"

// ---------------------------------------------------------------- the library's interface (64-bit, 8-byte packing)
typedef struct XessCtx XessCtx;
typedef int XessResult;   // 0 done, above 0 a warning, below 0 an error
enum { XESS_OK = 0, XESS_OLD_DRIVER = 2 };
enum { XESS_ULTRA_PERFORMANCE = 100, XESS_PERFORMANCE, XESS_BALANCED, XESS_QUALITY, XESS_ULTRA_QUALITY,
       XESS_ULTRA_QUALITY_PLUS, XESS_NATIVE_AA };
enum { XESS_AUTO_EXPOSURE = 1 << 8 };   // no flag: HDR light, depth not inverted, motion in pixels at the render size
enum { XESS_LOG_WARNING = 2, XESS_LOG_ERROR = 3 };

typedef struct { uint16_t major, minor, patch, reserved; } XessVersion;
typedef struct { uint32_t x, y; } Xess2D;
typedef struct {
    VkImageView view;
    VkImage image;
    VkImageSubresourceRange range;
    VkFormat format;
    uint32_t width, height;
} XessImage;
typedef struct {
    Xess2D output;
    int32_t quality;
    uint32_t flags, creation_nodes, visible_nodes;
    VkDeviceMemory buffer_heap;      // none of these three: the library allocates its own
    uint64_t buffer_heap_offset;
    VkDeviceMemory texture_heap;
    uint64_t texture_heap_offset;
    VkPipelineCache cache;
} XessInit;
typedef struct {
    XessImage color, motion, depth, exposure, responsive, output;
    float jitter_x, jitter_y, exposure_scale;
    uint32_t reset, width, height;
    Xess2D color_base, motion_base, depth_base, responsive_base, reserved, output_base;
} XessExecute;
_Static_assert(sizeof(XessImage) == 48 && sizeof(XessInit) == 64 && sizeof(XessExecute) == 360, "libxess.dll's layouts");

static struct {
    int tried, ok;
    XessResult (*get_version)(XessVersion *);
    XessResult (*instance_exts)(uint32_t *n, const char *const **names, uint32_t *api);
    XessResult (*device_exts)(VkInstance, VkPhysicalDevice, uint32_t *n, const char *const **names);
    XessResult (*device_features)(VkInstance, VkPhysicalDevice, void **chain);
    XessResult (*create)(VkInstance, VkPhysicalDevice, VkDevice, XessCtx **);
    XessResult (*build)(XessCtx *, VkPipelineCache, _Bool blocking, uint32_t flags);
    XessResult (*init)(XessCtx *, const XessInit *);
    XessResult (*execute)(XessCtx *, VkCommandBuffer, const XessExecute *);
    XessResult (*destroy)(XessCtx *);
    XessResult (*input_range)(XessCtx *, const Xess2D *out, int32_t quality, Xess2D *best, Xess2D *least, Xess2D *most);
    XessResult (*set_log)(XessCtx *, int32_t level, void (*)(const char *, int32_t));
    XessResult (*driver_check)(XessCtx *);
    char version[24];
} X;

static int dev_ok = -1;   // the device has all XeSS names (vk_xess_device_exts, _features); -1: it was not asked for

// One context per render and output size, as vk_dlaa.c keeps its work images; the least recently used goes for a new one.
#define CONTEXTS 6
static struct Ctx {
    XessCtx *ctx;
    uint32_t w, h, ow, oh;
    uint64_t used;
} C[CONTEXTS];
static uint64_t uses;

static void log_line(const char *msg, int32_t level) {   // (from any thread of the library's)
    static int told;
    if (level >= XESS_LOG_WARNING && __atomic_fetch_add(&told, 1, __ATOMIC_RELAXED) < 40)
        rt_log("xess: the library %s: %s", level == XESS_LOG_ERROR ? "reports an error" : "warns", msg ? msg : "");
}

int vk_xess_offered(void) {
#ifdef _WIN32
    static int there = -1;
    if (there < 0) {
        char path[PLAT_PATH_MAX];
        char *cut = plat_exe_path(path, sizeof path) ? plat_last_sep(path) : NULL;
        size_t at = cut ? (size_t)(cut + 1 - path) : 0;
        there = cut && at + sizeof XESS_LIB <= sizeof path && (strcpy(path + at, XESS_LIB), plat_file_exists(path));
    }
    return there && dev_ok != 0 && (!X.tried || X.ok);
#else
    return 0;
#endif
}

int vk_xess_load(void) {
#ifdef _WIN32
    if (X.tried) return X.ok;
    X.tried = 1;
    int missing = 0;
    void *lib = plat_lib_open_beside(XESS_LIB, &missing);
    if (!lib) {
        rt_log("xess: %s %s", XESS_LIB, missing ? "is not beside the executable" : "does not load");
        return 0;
    }
#define SYM(field, name) (X.field = (__typeof__(X.field))plat_lib_sym(lib, name))
    SYM(get_version, "xessGetVersion");
    SYM(build, "xessVKBuildPipelines");
    SYM(set_log, "xessSetLoggingCallback");
    SYM(driver_check, "xessIsOptimalDriver");
    X.ok = SYM(instance_exts, "xessVKGetRequiredInstanceExtensions") && SYM(device_exts, "xessVKGetRequiredDeviceExtensions") &&
           SYM(device_features, "xessVKGetRequiredDeviceFeatures") && SYM(create, "xessVKCreateContext") &&
           SYM(init, "xessVKInit") && SYM(execute, "xessVKExecute") && SYM(destroy, "xessDestroyContext") &&
           SYM(input_range, "xessGetOptimalInputResolution");
#undef SYM
    XessVersion v = {0};
    if (X.get_version && X.get_version(&v) == XESS_OK)
        snprintf(X.version, sizeof X.version, "%u.%u.%u", v.major, v.minor, v.patch);
    if (X.ok) rt_log("xess: %s loaded (XeSS Super Resolution %s)", XESS_LIB, X.version[0] ? X.version : "of an unknown version");
    else rt_log("xess: %s lacks the Vulkan entry points: a newer one from Intel's XeSS SDK has them", XESS_LIB);
    return X.ok;
#else
    return 0;
#endif
}

const char *vk_xess_version(void) { return X.version; }
int vk_xess_device_ready(void) { return dev_ok == 1; }

// ---------------------------------------------------------------- what the instance and the device need
static int listed(const char *const *ext, uint32_t n, const char *name) {
    for (uint32_t i = 0; i < n; i++)
        if (!strcmp(ext[i], name)) return 1;
    return 0;
}

// The names stay the library's own, which is never unloaded.
void vk_xess_instance_exts(const char **ext, uint32_t *n, uint32_t max) {
    if (!vk_xess_load()) return;
    uint32_t k = 0, api = 0;
    const char *const *names = NULL;
    XessResult r = X.instance_exts(&k, &names, &api);
    if (r != XESS_OK) {
        rt_log("xess: the library names no instance extensions (%d): XeSS cannot run here", r);
        dev_ok = 0;
        return;
    }
    for (uint32_t i = 0; i < k; i++) {
        if (listed(ext, *n, names[i])) continue;
        if (*n >= max) {
            rt_log("xess: no room for the instance extension %s: XeSS off", names[i]);
            dev_ok = 0;
            return;
        }
        ext[(*n)++] = names[i];
    }
}

void vk_xess_device_exts(VkInstance inst, VkPhysicalDevice phys, const VkExtensionProperties *have, uint32_t nhave,
                         const char **ext, uint32_t *n, uint32_t max) {
    if (!vk_xess_load() || dev_ok == 0) return;
    uint32_t k = 0, add = 0;
    const char *const *names = NULL;
    XessResult r = X.device_exts(inst, phys, &k, &names);
    dev_ok = r == XESS_OK;
    if (!dev_ok) rt_log("xess: this card or its driver lacks what XeSS needs (%d)", r);
    for (uint32_t i = 0; dev_ok && i < k; i++) {   // all of them or none
        int there = 0;
        for (uint32_t j = 0; j < nhave && !there; j++) there = !strcmp(have[j].extensionName, names[i]);
        add += !listed(ext, *n, names[i]);
        if (!there || *n + add > max) {
            rt_log("xess: %s %s: XeSS off", there ? "no room for" : "the device lacks", names[i]);
            dev_ok = 0;
        }
    }
    for (uint32_t i = 0; dev_ok && i < k; i++)
        if (!listed(ext, *n, names[i])) ext[(*n)++] = names[i], rt_log("xess: device extension %s", names[i]);
}

// The library sets its features in the chain's structures and adds structures of its own (its memory) where it needs any.
void *vk_xess_device_features(VkInstance inst, VkPhysicalDevice phys, VkPhysicalDeviceFeatures2 *f2) {
    void *chain = f2;
    if (dev_ok != 1) return f2;
    XessResult r = X.device_features(inst, phys, &chain);
    if (r == XESS_OK && chain) return chain;
    rt_log("xess: the device's features for XeSS could not be asked for (%d): XeSS off", r);
    dev_ok = 0;
    return f2;
}

// ---------------------------------------------------------------- contexts
static struct Ctx *find(uint32_t w, uint32_t h, uint32_t ow, uint32_t oh) {
    for (int i = 0; i < CONTEXTS; i++)
        if (C[i].ctx && C[i].w == w && C[i].h == h && C[i].ow == ow && C[i].oh == oh) return &C[i];
    return NULL;
}

int vk_xess_have(uint32_t w, uint32_t h, uint32_t ow, uint32_t oh) { return find(w, h, ow, oh) != NULL; }

static const char *quality_name(int32_t q) {
    static const char *const names[] = {"Ultra Performance", "Performance", "Balanced", "Quality", "Ultra Quality",
                                        "Ultra Quality Plus", "Native Anti-Aliasing"};
    return q >= XESS_ULTRA_PERFORMANCE && q <= XESS_NATIVE_AA ? names[q - XESS_ULTRA_PERFORMANCE] : "?";
}

// The mode setting (REKARINA_DLSS) gives the render size in DLSS's shares of the output. XeSS's presets of the same names
// have other ones (its Quality is 1.7x, its Balanced 2x), so the preset is the one whose own size is nearest to this
// size among those whose range holds it. 0: none does.
static int32_t quality_for(XessCtx *ctx, uint32_t w, uint32_t h, uint32_t ow, uint32_t oh) {
    Xess2D out = {ow, oh};
    int32_t best = 0;
    uint32_t best_d = UINT32_MAX;
    for (int32_t q = XESS_NATIVE_AA; q >= XESS_ULTRA_PERFORMANCE; q--) {
        Xess2D opt = {0}, lo = {0}, hi = {0};
        if (X.input_range(ctx, &out, q, &opt, &lo, &hi) < 0) continue;
        if (w < lo.x || w > hi.x || h < lo.y || h > hi.y) continue;
        uint32_t d = opt.x > w ? opt.x - w : w - opt.x;
        if (d < best_d) best_d = d, best = q;
    }
    return best;
}

int vk_xess_prepare(uint32_t w, uint32_t h, uint32_t ow, uint32_t oh) {
    if (find(w, h, ow, oh)) return 1;
    if (!vk_xess_load() || dev_ok != 1) return 0;
    const VkCtx *c = vk_ctx();
    const uint64_t t0 = plat_now_ns();
    struct Ctx *s = &C[0];
    for (int i = 1; i < CONTEXTS && s->ctx; i++)
        if (!C[i].ctx || C[i].used < s->used) s = &C[i];
    if (s->ctx) {
        vk_queue_lock(), vkDeviceWaitIdle(c->device), vk_queue_unlock();
        X.destroy(s->ctx), s->ctx = NULL;
    }
    XessCtx *ctx = NULL;
    int32_t q = 0;
    XessResult r = X.create(c->instance, c->phys, c->device, &ctx);
    if (r >= 0 && ctx) {
        if (X.set_log) X.set_log(ctx, XESS_LOG_WARNING, log_line);
        if (!(q = quality_for(ctx, w, h, ow, oh))) rt_log("xess: no preset of XeSS takes %ux%u for %ux%u", w, h, ow, oh);
    }
    if (q) {
        // The programs first, which take the time and no queue. The initialisation then brings the network's weights to
        // the card on a queue of the device, so it holds the queues' lock.
        if (X.build) X.build(ctx, VK_NULL_HANDLE, 1, XESS_AUTO_EXPOSURE);
        XessInit in = {.output = {ow, oh}, .quality = q, .flags = XESS_AUTO_EXPOSURE};
        vk_queue_lock();
        r = X.init(ctx, &in);
        vk_queue_unlock();
    }
    if (r < 0 || !ctx || !q) {
        if (r < 0) rt_log("xess: no context for %ux%u -> %ux%u (%d)", w, h, ow, oh, r);
        if (ctx) X.destroy(ctx);
        return 0;
    }
    static int told;
    if (!told++ && X.driver_check && X.driver_check(ctx) == XESS_OLD_DRIVER)
        rt_log("xess: the graphics driver is older than the library would like");
    *s = (struct Ctx){ctx, w, h, ow, oh, ++uses};
    rt_log("xess: XeSS %s for %ux%u -> %ux%u (its preset %s) in %.0f ms", X.version, w, h, ow, oh, quality_name(q),
           (plat_now_ns() - t0) / 1e6);
    return 1;
}

void vk_xess_release(void) {
    for (int i = 0; i < CONTEXTS; i++)
        if (C[i].ctx) X.destroy(C[i].ctx), C[i].ctx = NULL;
}

// ---------------------------------------------------------------- a frame
static XessImage image_info(const VkXessImage *i) {   // (a depth/stencil image's view is its depth alone)
    return (XessImage){i->view, i->image, {i->aspect & ~(VkImageAspectFlags)VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1, 0, 1},
                       i->format, i->width, i->height};
}

// The inputs from GENERAL to SHADER_READ_ONLY_OPTIMAL (back: the other way), and the output's accesses in order: the
// library synchronises neither.
static void layouts(VkCommandBuffer cb, const VkXessImage *const in[3], const VkXessImage *out, int back) {
    const VkPipelineStageFlags2 all = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, cs = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    const VkAccessFlags2 any = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                         rw = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;
    const VkImageLayout gen = VK_IMAGE_LAYOUT_GENERAL, ro = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkImageMemoryBarrier2 b[4];
    for (int i = 0; i < 4; i++) {
        const VkXessImage *im = i < 3 ? in[i] : out;
        b[i] = (VkImageMemoryBarrier2){
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
            .srcStageMask = back ? cs : all, .dstStageMask = back ? all : cs,
            .srcAccessMask = !back ? any : i < 3 ? 0 : rw, .dstAccessMask = back ? any : i < 3 ? VK_ACCESS_2_SHADER_READ_BIT : rw,
            .oldLayout = back && i < 3 ? ro : gen, .newLayout = !back && i < 3 ? ro : gen,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = im->image, .subresourceRange = {im->aspect, 0, 1, 0, 1}};
    }
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 4, .pImageMemoryBarriers = b};
    vkCmdPipelineBarrier2(cb, &di);
}

int vk_xess_upscale(VkCommandBuffer cb, const VkXessImage *color, const VkXessImage *depth, const VkXessImage *mv,
                    const VkXessImage *out, float jx, float jy, int reset) {
    if (!vk_xess_prepare(color->width, color->height, out->width, out->height)) return 0;
    struct Ctx *s = find(color->width, color->height, out->width, out->height);
    s->used = ++uses;
    // DEBUG-JSIGN: REKARINA_XESS_JSIGN bit 0 flips the x offset given to XeSS, bit 1 the y offset
    static int js = -1;
    if (js < 0) { const char *v = cfg_get("REKARINA_XESS_JSIGN"); js = v ? atoi(v) & 3 : 0; }
    XessExecute e = {.color = image_info(color), .motion = image_info(mv), .depth = image_info(depth), .output = image_info(out),
                     .jitter_x = js & 1 ? -jx : jx, .jitter_y = js & 2 ? -jy : jy, .exposure_scale = 1.0f,
                     .reset = reset != 0, .width = color->width, .height = color->height};
    const VkXessImage *in[3] = {color, depth, mv};
    layouts(cb, in, out, 0);
    XessResult r = X.execute(s->ctx, cb, &e);
    layouts(cb, in, out, 1);
    if (r >= 0) return 1;
    static int told;
    if (told++ < 8) rt_log("xess: XeSS could not be recorded (%d)", r);
    return 0;
}
