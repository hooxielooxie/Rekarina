// DLSS Frame Generation beside the next frame. Streamline holds the queue it presents on until the generated pictures of
// that present are done (its default, DLSSGQueueParallelismMode::eBlockPresentingClientQueue). The game presents on the
// queue it draws on, so the next frame's draws wait out every generation: about 2.4 ms each at 2560x1440 on an RTX 5070,
// behind the 2 ms of DLAA the frame ends with. The game's present returns once its frame's results are there, before
// either, so the processor is well into the next frame by then and the card has not begun it. Its other mode,
// eBlockNoClientQueues, holds no queue of ours. (Presents on a second graphics queue of the game's were tried and
// dropped: Reflex held the frames in waves, docs/oot-notes.md.)
//
// Generation then reads its inputs while the next frame is drawn, and the depth is the game's own image, cleared and
// drawn again at once. So each frame hands it copies: depth, motion and the picture without the HUD, in a ring of
// FGQ_RING. Streamline says with a timeline when it has read them; a slot is written again behind the value of its last
// present (vk_fgq_wait, in the submission that holds the copies): two frames on, so in practice nothing waits.
//
// Off (REKARINA_DLSSG_PARALLEL=1 asks for it, and Reflex's sleep goes with it: vk_dlssg.c sleep_wanted). It was the default of
// 2.0.12-rc.52 alone: 116 fps against 102 at 2x, 315 shown at 3x (RTX 5070, 1440p, DLAA, 2026-12-29), but counted, not seen. A player
// with an RTX 5090 at 4K, 90 fps of its own by the limit and even to 1 %, saw the shown frames come unevenly, and evenly again in
// rc.51 (Thefailsafe, 2026-12-29): the generated picture now shares the card with the next frame and is done sooner or later
// each time. Measured on the screen on 2026-12-30 (MsBetweenDisplayChange, NVIDIA's FvSDKTestClient_Public.exe --test_case 6;
// immediate swapchain, 1440p, DLAA, 2x, the 1st, 50th and 99th percentile between two frames): 223 to 226 shown a second at
// 3.7/4.3/5.6 ms as it is, 252 at 1.0/3.9/6.6 beside the next frame; with the limit at 90 3.9/5.5/7.0 against 1.8/5.5/9.4
// (2.4/5.5/8.4 with Reflex's sleep). So 13 % more frames, and neighbours 1.0 instead of 0.4 ms apart: it stays off. Nothing the
// game itself can count shows this.
// Streamline does not go back: once a run has had this mode its queue stays free, whatever the later options say, so a
// test that goes through the modes compares nothing with "-" after the first "p".
// The present thread's alone but for the test's figures, which come from others.
#include "host.h"
#include "cfg.h"
#include "vk.h"
#include "vk_fgq.h"
#include "platform/platform.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FGQ_RING 3
typedef struct { VkImage image; VkImageView view; VmaAllocation mem; VkFormat format; uint32_t w, h; } FgqImage;
static struct {
    FgqImage im[FGQ_RING][3];      // depth, motion, HUD-less picture
    uint64_t value[FGQ_RING];      // the timeline's value behind the slot's last present; 0: never presented
    VkSemaphore of[FGQ_RING];      // ... and that timeline
    int cur;                       // the slot of the frame being recorded; -1: it has no copies
    int next;
    uint64_t need;                 // what this frame's copies wait for
    VkSemaphore sem;               // the timeline of the last present: Streamline's, another one once it made its images anew
    int unsaid;                    // presents in a row with copies and no timeline
    int failed;
} Q = {.cur = -1};

static int asked = -1;             // the setting
static int off(const char *why) {
    Q.failed = 1, Q.cur = -1;
    rt_log("dlssg: %s: generation runs before the next frame, not beside it", why);
    return 0;
}

// ---- DEBUG-FGTEST: REKARINA_DLSSG_TEST=<seconds>:<mode>,<mode>,...: one run goes through the modes by turns, each for so
// many seconds, over and over, and the log has a line for each stretch. A mode is the settings' own (-) with, by letter:
//   p generation beside the next frame    s no sleep of Reflex's at the frame's start    r with it    b Reflex with boost
//   d DLSS on the compute queue too (vk_dlaa.c async_want)    2..6 the multiplier    o no generation
// The first TEST_SKIP_NS of a stretch are not counted: frames of the mode before are still on their way.
#define TEST_MODES 32
#define TEST_SKIP_NS 700000000ull
#define TEST_BINS 1200                 // of 50 us
typedef struct { char name[8]; int parallel, nosleep, sleep, boost, async, mult, off; } TestMode;
static struct {
    int n, at;                         // the modes; the one that runs, -1 before generation did
    uint64_t len, from, first, before; // a stretch's length, its start, its first counted frame, the last frame
    uint64_t stretch, frames, worst;
    uint32_t bin[TEST_BINS];
    uint64_t busy0, wait0;
    TestMode m[TEST_MODES];
} X;
static volatile int64_t x_slept, x_call, x_shown;   // of the counted frames: Reflex's sleep, the present call, the pictures shown

static void test_read(void) {
    static int done;
    if (done++) return;
    const char *e = cfg_get("REKARINA_DLSSG_TEST"), *p = e ? strchr(e, ':') : NULL;
    X.at = -1;
    if (!p || atof(e) <= 0) return;
    X.len = (uint64_t)(atof(e) * 1e9);
    if (X.len < 2 * TEST_SKIP_NS) X.len = 2 * TEST_SKIP_NS;
    for (p++; *p && X.n < TEST_MODES;) {
        TestMode *m = &X.m[X.n];
        size_t k = strcspn(p, ",");
        if (k) {
            memset(m, 0, sizeof *m);
            snprintf(m->name, sizeof m->name, "%.*s", (int)k, p);
            for (const char *c = m->name; *c; c++) {
                if (*c == 'p') m->parallel = 1;
                else if (*c == 's') m->nosleep = 1;
                else if (*c == 'r') m->sleep = 1;
                else if (*c == 'b') m->boost = 1;
                else if (*c == 'd') m->async = 1;
                else if (*c == 'o') m->off = 1;
                else if (*c >= '2' && *c <= '6') m->mult = *c - '0';
            }
            X.n++;
        }
        p += k;
        if (*p) p++;
    }
    if (X.n) rt_log("dlssg: test of %d modes, %.1f s each, by turns (REKARINA_DLSSG_TEST=%s)", X.n, (double)X.len / 1e9, e);
}
static const TestMode *test_mode(void) {
    int i = __atomic_load_n(&X.at, __ATOMIC_ACQUIRE);
    return X.n && i >= 0 ? &X.m[i] : NULL;
}

static void test_report(uint64_t now) {
    extern volatile int64_t nvn_gpu_waited_ns;   // nvn_api_obj.c
    double f = (double)X.frames, ms = (double)(X.before - X.first) / 1e6 / f;
    uint64_t left = X.frames / 100, bare = 0, queued = 0;
    int b = TEST_BINS - 1;
    while (b > 0 && X.bin[b] <= left) left -= X.bin[b--];
    vk_sync_idle_take(&bare, &queued);
    int64_t w = __atomic_load_n(&nvn_gpu_waited_ns, __ATOMIC_RELAXED) - (int64_t)X.wait0;
    (void)now;
    rt_log("dlssg: test %llu [%s]: %.3f ms a frame, %.1f fps, %.1f shown; %llu frames, p99 %.2f, longest %.1f; ms a frame: "
           "Reflex slept %.2f, the present call %.2f, the GPU busy %.2f, idle without work %.2f, idle with work queued %.2f, "
           "the game waited for its results %.2f", (unsigned long long)X.stretch, X.m[X.at].name, ms, 1e3 / ms,
           (double)plat_xchg64(&x_shown, 0) / f * 1e3 / ms, (unsigned long long)X.frames, (b + 1) * 0.05, (double)X.worst / 1e6,
           (double)plat_xchg64(&x_slept, 0) / 1e6 / f, (double)plat_xchg64(&x_call, 0) / 1e6 / f,
           (double)(perf_gpu_busy_total() - X.busy0) / 1e6 / f, (double)bare / 1e6 / f, (double)queued / 1e6 / f,
           w > 0 ? (double)w / 1e6 / f : 0.0);
}

// Each frame that may generate, before anything of it is handed on: may move to the next mode.
void vk_fgq_test_frame(int may) {
    test_read();
    if (!X.n) return;
    uint64_t now = plat_now_ns();
    if (!may) {   // a menu, a pause screen, a load: the stretch starts again behind it
        X.from = 0;
        return;
    }
    if (X.from && now - X.from >= X.len) {
        if (X.first && X.frames > 8) test_report(now);
        X.stretch++, X.from = 0;
    }
    if (!X.from) {
        __atomic_store_n(&X.at, (int)(X.stretch % (uint64_t)X.n), __ATOMIC_RELEASE);
        X.from = now, X.first = 0;
    } else if (!X.first) {
        if (now - X.from >= TEST_SKIP_NS) {
            extern volatile int64_t nvn_gpu_waited_ns;
            uint64_t a, b;
            X.first = now, X.frames = X.worst = 0;
            memset(X.bin, 0, sizeof X.bin);
            plat_xchg64(&x_slept, 0), plat_xchg64(&x_call, 0), plat_xchg64(&x_shown, 0);
            vk_sync_idle_take(&a, &b);
            X.busy0 = perf_gpu_busy_total(), X.wait0 = (uint64_t)__atomic_load_n(&nvn_gpu_waited_ns, __ATOMIC_RELAXED);
        }
    } else {
        uint64_t d = now - X.before, b = d / 50000;
        X.frames++, X.bin[b < TEST_BINS ? b : TEST_BINS - 1]++;
        if (d > X.worst) X.worst = d;
    }
    X.before = now;
}
int vk_fgq_test_mult(void) { const TestMode *m = test_mode(); return m ? m->mult : 0; }
int vk_fgq_test_off(void) { const TestMode *m = test_mode(); return m && m->off; }
int vk_fgq_test_nosleep(void) { const TestMode *m = test_mode(); return m && m->nosleep; }
int vk_fgq_test_sleep(void) { const TestMode *m = test_mode(); return m && m->sleep; }
int vk_fgq_test_boost(void) { const TestMode *m = test_mode(); return m && m->boost; }
void vk_fgq_test_slept(uint64_t ns) { if (X.n) plat_add64(&x_slept, (int64_t)ns); }
void vk_fgq_test_called(uint64_t ns, uint64_t shown) { if (X.n) plat_add64(&x_call, (int64_t)ns), plat_add64(&x_shown, (int64_t)shown); }

// ---- the setting

int vk_fgq_asked(void) {
    if (asked < 0) test_read(), asked = X.n || rt_knob("DLSSG_PARALLEL", "0");
    return asked;
}
int vk_fgq_on(void) {
    if (Q.failed || vk_fgq_asked() <= 0) return 0;
    const TestMode *m = test_mode();
    return X.n ? m && m->parallel : 1;
}
int vk_fgq_async(void) {
    static int on = -1;
    if (on < 0) test_read(), on = rt_knob("DLSSG_ASYNC_DLSS", "0");
    const TestMode *m = test_mode();
    return vk_fgq_on() && (X.n ? m && m->async : on);
}

// ---- the copies

static VkImageAspectFlags aspect(int k) { return k ? VK_IMAGE_ASPECT_COLOR_BIT : VK_IMAGE_ASPECT_DEPTH_BIT; }

static int image_for(FgqImage *q, const VkFgqImage *from, int k) {
    if (q->image && q->w == from->w && q->h == from->h && q->format == from->format) return 1;
    VkCtx *c = vk_ctx();
    if (q->image) {   // another size: rare, and everything that reads the old one must be over
        vk_queue_lock(), vkDeviceWaitIdle(c->device), vk_queue_unlock();
        if (q->view) vkDestroyImageView(c->device, q->view, NULL);
        vmaDestroyImage(c->vma, q->image, q->mem);
        memset(q, 0, sizeof *q);
    }
    VkImageCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = from->format,
                            .extent = {from->w, from->h, 1}, .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
                            .tiling = VK_IMAGE_TILING_OPTIMAL,
                            .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                     (k ? VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT
                                        : VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT)};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, .priority = VK_PRIO_FRAME};
    if (vmaCreateImage(c->vma, &ii, &ai, &q->image, &q->mem, NULL) != VK_SUCCESS) return q->image = VK_NULL_HANDLE, 0;
    VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = q->image,
                                .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = from->format,
                                .subresourceRange = {aspect(k), 0, 1, 0, 1}};
    if (vkCreateImageView(c->device, &vi, NULL, &q->view) != VK_SUCCESS) return q->view = VK_NULL_HANDLE, 0;
    q->format = from->format, q->w = from->w, q->h = from->h;
    return 1;
}

// Every image is in the general layout before and after; a new or overwritten one comes from nothing.
static VkImageMemoryBarrier2 step(VkImage im, VkFormat f, int k, VkImageLayout from, VkPipelineStageFlags2 s0, VkAccessFlags2 a0,
                                  VkPipelineStageFlags2 s1, VkAccessFlags2 a1) {
    int stencil = f == VK_FORMAT_D24_UNORM_S8_UINT || f == VK_FORMAT_D32_SFLOAT_S8_UINT || f == VK_FORMAT_D16_UNORM_S8_UINT;
    return (VkImageMemoryBarrier2){.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, .srcStageMask = s0, .srcAccessMask = a0,
                                   .dstStageMask = s1, .dstAccessMask = a1, .oldLayout = from, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                                   .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                   .image = im,
                                   .subresourceRange = {aspect(k) | (stencil ? VK_IMAGE_ASPECT_STENCIL_BIT : 0), 0, 1, 0, 1}};
}

int vk_fgq_inputs(VkCommandBuffer cb, VkFgqImage in[3]) {
    Q.cur = -1, Q.need = 0;
    if (!vk_fgq_on()) return 0;
    static int said;
    if (!said) said = 1, rt_log("dlssg: generation runs beside the next frame (REKARINA_DLSSG_PARALLEL)");
    int s = Q.next;
    VkImageMemoryBarrier2 b[6];
    uint32_t n = 0;
    const VkPipelineStageFlags2 every = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, copy = VK_PIPELINE_STAGE_2_COPY_BIT;
    for (int k = 0; k < 3; k++) {
        if (!in[k].image) continue;
        if (!image_for(&Q.im[s][k], &in[k], k)) return off("no memory for its inputs");
        b[n++] = step(in[k].image, in[k].format, k, VK_IMAGE_LAYOUT_GENERAL, every, VK_ACCESS_2_MEMORY_WRITE_BIT, copy,
                      VK_ACCESS_2_TRANSFER_READ_BIT);
        b[n++] = step(Q.im[s][k].image, in[k].format, k, VK_IMAGE_LAYOUT_UNDEFINED, every, 0, copy, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    }
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = n, .pImageMemoryBarriers = b};
    vkCmdPipelineBarrier2(cb, &di);
    n = 0;
    for (int k = 0; k < 3; k++) {
        if (!in[k].image) continue;
        FgqImage *q = &Q.im[s][k];
        VkImageCopy r = {.srcSubresource = {aspect(k), 0, 0, 1}, .dstSubresource = {aspect(k), 0, 0, 1}, .extent = {q->w, q->h, 1}};
        vkCmdCopyImage(cb, in[k].image, VK_IMAGE_LAYOUT_GENERAL, q->image, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
        b[n++] = step(q->image, q->format, k, VK_IMAGE_LAYOUT_GENERAL, copy, VK_ACCESS_2_TRANSFER_WRITE_BIT, every,
                      VK_ACCESS_2_MEMORY_READ_BIT);
        // what this queue writes next into the source comes after the read
        b[n++] = step(in[k].image, q->format, k, VK_IMAGE_LAYOUT_GENERAL, copy, 0, every, 0);
        in[k].image = q->image, in[k].view = q->view;
    }
    di.imageMemoryBarrierCount = n;
    vkCmdPipelineBarrier2(cb, &di);
    Q.cur = s, Q.need = Q.of[s] == Q.sem ? Q.value[s] : 0;   // (another timeline: the images it stood for are gone)
    Q.next = (s + 1) % FGQ_RING;
    return 1;
}

void vk_fgq_skip(void) { Q.cur = -1, Q.need = 0; }

int vk_fgq_wait(VkSemaphoreSubmitInfo *w) {
    if (Q.cur < 0 || !Q.need) return 0;
    *w = (VkSemaphoreSubmitInfo){.sType = VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, .semaphore = Q.sem, .value = Q.need,
                                 .stageMask = VK_PIPELINE_STAGE_2_COPY_BIT};
    return 1;
}

void vk_fgq_presented(VkSemaphore sem, uint64_t value) {
    if (Q.cur < 0) return;
    if (!sem) {   // without it nothing says when a slot may be written again
        if (++Q.unsaid == 60) off("Streamline does not say when it has read its inputs");
        Q.cur = -1;
        return;
    }
    Q.unsaid = 0, Q.sem = sem;
    Q.of[Q.cur] = sem, Q.value[Q.cur] = value;
    Q.cur = -1;
}
