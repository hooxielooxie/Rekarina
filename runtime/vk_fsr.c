// AMD FidelityFX Super Resolution 1 on the present path (gfx_present.c present_image): when the window is larger than
// the game's output, EASU scales the game's crop rectangle to the swapchain size and RCAS sharpens it, in place of the
// bilinear vkCmdBlitImage. REKARINA_UPSCALER=fsr|bilinear picks it, REKARINA_SHARPNESS (0..100, 0 = no RCAS pass) sets RCAS;
// both apply at the next frame.
//
// Per frame: EASU reads the source through a view of its own format (the same colour conversion the blit does) and
// writes an image of the picture's size on the swapchain (all of it, or the part between black bars,
// gfx_window.c fit_rect); RCAS reads that and writes a second one (work_format: A2B10G10R10 for an 8-bit source, else
// RGBA16F); a 1:1 blit converts the result into its place in
// the swapchain image, which the caller left in TRANSFER_DST. The shaders (runtime/shaders/fsr_*.comp)
// compute AMD's constants from the push constants. Cost: two compute passes over the swapchain size and one copy per
// present; nothing on the game's draws.
//
// The source view of slot s is destroyed when slot s records again: present_image has waited for that slot's fence.
// The two intermediate images are shared by all slots; each frame's first barrier orders it after the previous
// frame's reads (one queue, so the barrier covers earlier submissions).
#include "vk.h"

#include <string.h>

#include "cfg.h"
#include "vk_dlaa.h"
#include "fsr_easu_spv.h"
#include "fsr_rcas_spv.h"
#include "host.h"
#include "gfx.h"
#include "platform/platform.h"

#define SLOTS 8

static struct {
    int tried, ok;
    PFN_vkCmdPushDescriptorSetKHR push;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout layout;
    VkPipeline easu, rcas;
    VkSampler sampler;
    // The work images, a set per work format (work_format: 0 A2B10G10R10, 1 RGBA16F). Frame generation's HUD-less
    // picture and the screen's picture both pass here in one frame, and their formats can differ (an 8-bit picture and a
    // 16-bit one, 2.0.11-rc.32, a tester's Linux log with DLAA, FSR and frame generation): with one set the images were
    // made again at every pass, two 40 MiB allocations and a wait for the whole GPU per frame, and the pass recorded first
    // kept naming images the second one had destroyed before the frame was submitted. The GPU then wrote where they had
    // been and the device was lost seconds after the hero started to move.
    struct {
        VkImage img[2];            // EASU output, RCAS output
        VmaAllocation alloc[2];
        VkImageView view[2];
        uint32_t w, h;             // their size
        VkFormat work;             // their format (work_format)
    } set[2];
    VkImageView src_view[SLOTS];   // the source view each slot's last frame read
    int logged;
} F;

static VkPipeline make_pipeline(VkCtx *c, const uint32_t *code, size_t size) {
    VkShaderModuleCreateInfo mi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = size, .pCode = code};
    VkShaderModule m = VK_NULL_HANDLE;
    if (vkCreateShaderModule(c->device, &mi, NULL, &m) != VK_SUCCESS) return VK_NULL_HANDLE;
    VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m, .pName = "main"},
                                      .layout = F.layout};
    VkPipeline p = VK_NULL_HANDLE;
    if (vk_create_compute(c->device, VK_NULL_HANDLE, &ci, &p) != VK_SUCCESS) p = VK_NULL_HANDLE;
    vkDestroyShaderModule(c->device, m, NULL);
    return p;
}

// A copy of a compute shader whose storage images take any format (malloc'd; NULL when out of memory): each OpTypeImage
// with Sampled 2 gets the format Unknown and the module the capability StorageImageWriteWithoutFormat, which the device
// has (vk_device.c requires it). EASU's and RCAS's one storage image is write-only (GLSL writeonly: NonReadable), so
// one pipeline writes the RGBA16F work images and the A2B10G10R10 ones alike (work_format).
static uint32_t *spv_write_any(const uint32_t *code, size_t size, size_t *out_size) {
    size_t n = size / 4;
    uint32_t *o = malloc(size + 8);
    if (!o || n < 5) { free(o); return NULL; }
    memcpy(o, code, 5 * 4);
    size_t k = 5;
    int cap = 0;
    for (size_t i = 5; i < n;) {
        uint32_t wc = code[i] >> 16, op = code[i] & 0xffff;
        if (!wc || i + wc > n) { free(o); return NULL; }
        memcpy(o + k, code + i, wc * 4);
        if (op == 25 && wc >= 9 && o[k + 7] == 2) o[k + 8] = 0;              // OpTypeImage, a storage image: Unknown
        k += wc;
        if (op == 17 && !cap) o[k++] = (2u << 16) | 17, o[k++] = 56, cap = 1;   // OpCapability StorageImageWriteWithoutFormat
        i += wc;
    }
    *out_size = k * 4;
    return o;
}

// The work images' format for a source of format src. An 8-bit UNORM source (the game's SDR picture; its values are
// display-encoded, the view converts nothing) fits A2B10G10R10: its 10-bit steps are finer than the 8 bits the picture
// and the swapchain hold, and EASU's and RCAS's results stay within the source's range (their deringing), so the
// picture is the same while each pass moves half the bytes of RGBA16F (two writes and two reads of the window's size a
// frame: 59 MB less at 2560x1440, 133 MB at 3840x2160; the bandwidth weak cards run short of). Any other source (HDR's
// RGBA16F or 10-bit PQ) keeps RGBA16F. REKARINA_FSR_WORK=16f (a test knob, live: an input script's SET compares both
// on one paused picture) keeps RGBA16F for every source.
static VkFormat work_format(VkCtx *c, VkFormat src) {
    static int narrow = -1, can = -1;
    static unsigned seen = ~0u;
    if (can < 0) {
        VkFormatProperties fp;
        vkGetPhysicalDeviceFormatProperties(c->phys, VK_FORMAT_A2B10G10R10_UNORM_PACK32, &fp);
        const VkFormatFeatureFlags need = VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                                          VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT | VK_FORMAT_FEATURE_BLIT_SRC_BIT;
        can = (fp.optimalTilingFeatures & need) == need;
    }
    if (cfg_version() != seen) {
        seen = cfg_version();
        const char *k = cfg_get("REKARINA_FSR_WORK");
        int was = narrow;
        narrow = can && !(k && !strcmp(k, "16f"));
        if (narrow != was)
            rt_log("vk: FSR's work images for an 8-bit picture: %s (REKARINA_FSR_WORK%s)",
                   narrow ? "A2B10G10R10, half the bytes of RGBA16F" : can ? "RGBA16F" : "RGBA16F (the card cannot store A2B10G10R10)",
                   k && !strcmp(k, "16f") ? "=16f" : "");
    }
    return narrow && (src == VK_FORMAT_R8G8B8A8_UNORM || src == VK_FORMAT_B8G8R8A8_UNORM)
               ? VK_FORMAT_A2B10G10R10_UNORM_PACK32 : VK_FORMAT_R16G16B16A16_SFLOAT;
}

static int init(VkCtx *c) {
    F.tried = 1;
    F.push = (PFN_vkCmdPushDescriptorSetKHR)vkGetDeviceProcAddr(c->device, "vkCmdPushDescriptorSetKHR");
    if (!F.push) {
        rt_log("vk: FSR off: no VK_KHR_push_descriptor; the present scales bilinearly");
        return 0;
    }
    VkDescriptorSetLayoutBinding b[2] = {
        {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT}};
    VkDescriptorSetLayoutCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                           .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                           .bindingCount = 2, .pBindings = b};
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 32};
    VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                     .pSetLayouts = &F.dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
    VkSamplerCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_LINEAR,
                              .minFilter = VK_FILTER_LINEAR, .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
                              .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .maxLod = 0};
    if (vkCreateDescriptorSetLayout(c->device, &dci, NULL, &F.dsl) != VK_SUCCESS ||
        vkCreatePipelineLayout(c->device, &li, NULL, &F.layout) != VK_SUCCESS ||
        vkCreateSampler(c->device, &si, NULL, &F.sampler) != VK_SUCCESS) {
        rt_log("vk: FSR off: its pipelines could not be created; the present scales bilinearly");
        return 0;
    }
    size_t es = 0, rs = 0;
    uint32_t *e = spv_write_any(fsr_easu_spv, sizeof fsr_easu_spv, &es), *r = spv_write_any(fsr_rcas_spv, sizeof fsr_rcas_spv, &rs);
    F.easu = e ? make_pipeline(c, e, es) : VK_NULL_HANDLE;
    F.rcas = r ? make_pipeline(c, r, rs) : VK_NULL_HANDLE;
    free(e), free(r);
    if (!F.easu || !F.rcas) {
        rt_log("vk: FSR off: its pipelines could not be created; the present scales bilinearly");
        return 0;
    }
    rt_log("vk: FSR 1 (EASU + RCAS) ready for the present");
    return F.ok = 1;
}

static void free_set(VkCtx *c, int k) {
    for (int i = 0; i < 2; i++) {
        if (F.set[k].view[i]) vkDestroyImageView(c->device, F.set[k].view[i], NULL);
        if (F.set[k].img[i]) vmaDestroyImage(c->vma, F.set[k].img[i], F.set[k].alloc[i]);
        F.set[k].view[i] = VK_NULL_HANDLE;
        F.set[k].img[i] = VK_NULL_HANDLE;
    }
    F.set[k].w = F.set[k].h = 0;
}

// The set for format f at w x h, made when missing or of another size; NULL when it cannot be made.
static __typeof__(F.set[0]) *ensure_images(VkCtx *c, uint32_t w, uint32_t h, VkFormat f) {
    int k = f == VK_FORMAT_R16G16B16A16_SFLOAT;
    __typeof__(F.set[0]) *t = &F.set[k];
    if (t->img[0] && t->w == w && t->h == h && t->work == f) return t;
    // A swapchain size change (or the picture's format: HDR on or off): earlier presents may still read the old images.
    // vkDeviceWaitIdle needs every queue externally synchronized, so it holds the queue lock like a submission. The frame
    // being recorded names no image of this set: its passes all have the same size, and the other format has its own set.
    if (t->img[0]) {
        vk_queue_lock();
        vkDeviceWaitIdle(c->device);
        vk_queue_unlock();
        free_set(c, k);
    }
    for (int i = 0; i < 2; i++) {
        VkImageCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
                                .format = f, .extent = {w, h, 1}, .mipLevels = 1,
                                .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
                                .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                         VK_IMAGE_USAGE_TRANSFER_SRC_BIT};
        VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, .priority = VK_PRIO_FRAME};
        if (vmaCreateImage(c->vma, &ci, &ai, &t->img[i], &t->alloc[i], NULL) != VK_SUCCESS) {
            t->img[i] = VK_NULL_HANDLE;
            free_set(c, k);
            return NULL;
        }
        VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = t->img[i],
                                    .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = f,
                                    .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        if (vkCreateImageView(c->device, &vi, NULL, &t->view[i]) != VK_SUCCESS) {
            t->view[i] = VK_NULL_HANDLE;
            free_set(c, k);
            return NULL;
        }
    }
    t->w = w;
    t->h = h;
    t->work = f;
    {   // DEBUG-FSRSETS: how often the work images are made (each time after the first per format: a size change)
        static int made;
        if (++made <= 8)
            rt_log("vk: FSR's work images made at %ux%u, format %d (%d so far)", w, h, (int)f, made);
    }
    return t;
}

static void barrier(VkCommandBuffer cb, VkImage img, VkImageLayout from, VkImageLayout to, VkPipelineStageFlags2 ss,
                    VkAccessFlags2 sa, VkPipelineStageFlags2 ds, VkAccessFlags2 da) {
    VkImageMemoryBarrier2 b = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, .srcStageMask = ss, .srcAccessMask = sa,
                               .dstStageMask = ds, .dstAccessMask = da, .oldLayout = from, .newLayout = to,
                               .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                               .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = img,
                               .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    VkDependencyInfo d = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1,
                          .pImageMemoryBarriers = &b};
    vkCmdPipelineBarrier2(cb, &d);
}

static void bind_pass(VkCommandBuffer cb, VkPipeline p, VkImageView in, VkImageView out, const float pc[8]) {
    VkDescriptorImageInfo ii = {F.sampler, in, VK_IMAGE_LAYOUT_GENERAL}, oi = {VK_NULL_HANDLE, out, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w[2] = {
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ii},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &oi}};
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p);
    rec_push(F.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, F.layout, 0, 2, w);
    vkCmdPushConstants(cb, F.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, pc);
}

int vk_fsr_record(VkCommandBuffer cb, unsigned slot, VkImage src, VkFormat fmt, int sw, int sh, const int crop[4],
                  VkImage dst, const int out[4]) {
    int cw = crop[2], ch = crop[3];
    uint32_t dw = (uint32_t)out[2], dh = (uint32_t)out[3];
    int rcas_only = dw == (uint32_t)cw && dh == (uint32_t)ch && !crop[0] && !crop[1] && vk_dlaa_sharpens() && cfg_int("REKARINA_SHARPNESS") > 0;
    {   // DEBUG-RCASWHY
        static int n;
        static uint64_t f;
        f++;
        if (f > 1500 && n < 3) n++, rt_log("RCASWHY frame %llu: dst %ux%u crop %d,%d %dx%d src %dx%d fmt %d sharpens %d sharpness %d upscaler %s",
                                           (unsigned long long)f, dw, dh, crop[0], crop[1], cw, ch, sw, sh, (int)fmt, vk_dlaa_sharpens(),
                                           cfg_int("REKARINA_SHARPNESS"), cfg_value("REKARINA_UPSCALER"));
    }
    if (strcmp(cfg_value("REKARINA_UPSCALER"), "fsr") || ((dw <= (uint32_t)cw && dh <= (uint32_t)ch) && !rcas_only) || !fmt) return 0;
    VkCtx *c = vk_ctx();
    if (!F.tried) init(c);
    __typeof__(F.set[0]) *t = F.ok ? ensure_images(c, dw, dh, work_format(c, fmt)) : NULL;
    if (!t) return 0;
    slot %= SLOTS;
    if (F.src_view[slot]) vkDestroyImageView(c->device, F.src_view[slot], NULL);
    VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = src,
                                .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = fmt,
                                .components = {VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_IDENTITY,
                                               VK_COMPONENT_SWIZZLE_IDENTITY, VK_COMPONENT_SWIZZLE_ONE},
                                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    if (vkCreateImageView(c->device, &vi, NULL, &F.src_view[slot]) != VK_SUCCESS) {
        F.src_view[slot] = VK_NULL_HANDLE;
        return 0;
    }
    int sharp = cfg_int("REKARINA_SHARPNESS");
    if (sharp < 0) sharp = 0;
    if (sharp > 100) sharp = 100;
    if (!F.logged && (dw != (uint32_t)cw || dh != (uint32_t)ch)) {
        F.logged = 1;
        rt_log("vk: FSR upscales %dx%d to %ux%u (sharpness %d)", cw, ch, dw, dh, sharp);
    }
    const VkPipelineStageFlags2 CS = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, XF = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    // the game's writes to the source become visible to the compute read; the earlier frame's reads of the
    // intermediates finish before this frame writes them
    barrier(cb, src, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            VK_ACCESS_2_MEMORY_WRITE_BIT, CS, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    for (int i = 0; i < 2; i++)
        barrier(cb, t->img[i], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, CS | XF, 0, CS,
                VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    uint32_t gx = (dw + 15) / 16, gy = (dh + 15) / 16;
    if (rcas_only) {
        // A picture of the window's size from DLSS: RCAS alone, at the slider's strength (vk_dlaa_sharpens). 2: no scaling
        // happened, for the overlay. RCAS's stops: 0 the strongest, each stop halves it.
        float pc[8] = {(float)dw, (float)dh, (float)(100 - sharp) / 50.0f, 0, 0, 0, 0, 0};
        bind_pass(cb, F.rcas, F.src_view[slot], t->view[1], pc);
        vkCmdDispatch(cb, gx, gy, 1);
        barrier(cb, t->img[1], VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                XF, VK_ACCESS_2_TRANSFER_READ_BIT);
        barrier(cb, src, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, CS, 0, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0);
        VkImageBlit r1 = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                          .srcOffsets = {{0, 0, 0}, {(int)dw, (int)dh, 1}},
                          .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                          .dstOffsets = {{out[0], out[1], 0}, {out[0] + (int)dw, out[1] + (int)dh, 1}}};
        vkCmdBlitImage(cb, t->img[1], VK_IMAGE_LAYOUT_GENERAL, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &r1, VK_FILTER_NEAREST);
        return 2;
    }
    float easu[8] = {(float)cw, (float)ch, (float)sw, (float)sh, (float)dw, (float)dh, (float)crop[0], (float)crop[1]};
    bind_pass(cb, F.easu, F.src_view[slot], t->view[0], easu);
    vkCmdDispatch(cb, gx, gy, 1);
    int last = 0;
    if (sharp > 0) {
        barrier(cb, t->img[0], VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                CS, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        float rcas[8] = {(float)dw, (float)dh, (float)(100 - sharp) / 50.0f, 0, 0, 0, 0, 0};
        bind_pass(cb, F.rcas, t->view[0], t->view[1], rcas);
        vkCmdDispatch(cb, gx, gy, 1);
        last = 1;
    }
    barrier(cb, t->img[last], VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
            XF, VK_ACCESS_2_TRANSFER_READ_BIT);
    // later submissions that write the source wait for the compute read
    barrier(cb, src, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, CS, 0, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0);
    VkImageBlit region = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                          .srcOffsets = {{0, 0, 0}, {(int)dw, (int)dh, 1}},
                          .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                          .dstOffsets = {{out[0], out[1], 0}, {out[0] + (int)dw, out[1] + (int)dh, 1}}};
    vkCmdBlitImage(cb, t->img[last], VK_IMAGE_LAYOUT_GENERAL, dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region,
                   VK_FILTER_NEAREST);
    return 1;
}

// ---- FSR 1 on the 3D scene (REKARINA_TAA = fsr1; vk_dlaa.c evaluate): the scene drawn smaller (the DLSS mode's share),
// scaled to the game's picture in place of the game's own scaling dispatch, as DLSS and FSR 3.1 are. Spatial: no
// motion vectors, no jitter, no history, so it costs the same on every card and shows nothing a temporal upscaler can
// smear. Four compute passes on the replay's command buffer: the encode (tools/make_fsr_scene.py) maps the light
// target's linear light into 0..1 at the scene size, EASU scales it to the picture's size, RCAS sharpens it at the
// sharpness setting (none at 0), the decode turns it back into linear light in the caller's RGBA16F image, which the
// caller then blits into the game's target. Its own layout and pipelines: this runs on the replay thread, the present's
// FSR above on the present thread.
#include "fsr_scene_spv.h"
#include "fxaa_spv.h"
#include "smaa_blend_spv.h"
#include "smaa_edge_spv.h"
#include "smaa_lut.h"
#include "smaa_weight_spv.h"

static struct {
    int tried, ok;
    PFN_vkCmdPushDescriptorSetKHR push;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout layout;
    VkPipeline enc, easu, rcas, dec;
    VkPipeline sq;                 // the plain scaler's square pass (vk_fsr_plain), made at its first use
    int sq_tried;
    VkSampler sampler;
    VkImage img[2];                // the encoded scene (scene size), EASU's picture before RCAS (picture size)
    VmaAllocation alloc[2];
    VkImageView view[2];
    uint32_t w[2], h[2];
} S;

static VkPipeline scene_pipeline(VkCtx *c, const uint32_t *code, size_t size) {
    VkShaderModuleCreateInfo mi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = size, .pCode = code};
    VkShaderModule m = VK_NULL_HANDLE;
    if (vkCreateShaderModule(c->device, &mi, NULL, &m) != VK_SUCCESS) return VK_NULL_HANDLE;
    VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m, .pName = "main"},
                                      .layout = S.layout};
    VkPipeline p = VK_NULL_HANDLE;
    if (vk_create_compute(c->device, VK_NULL_HANDLE, &ci, &p) != VK_SUCCESS) p = VK_NULL_HANDLE;
    vkDestroyShaderModule(c->device, m, NULL);
    return p;
}

static int scene_init(VkCtx *c) {
    S.tried = 1;
    S.push = (PFN_vkCmdPushDescriptorSetKHR)vkGetDeviceProcAddr(c->device, "vkCmdPushDescriptorSetKHR");
    if (!S.push) {
        rt_log("vk: FSR 1 on the scene off: no VK_KHR_push_descriptor");
        return 0;
    }
    // bindings 2 and 3: two more sampled images, SMAA's (vk_fsr_smaa); the other passes push 0 and 1 only and their
    // shaders declare no more
    VkDescriptorSetLayoutBinding b[4] = {
        {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT}};
    VkDescriptorSetLayoutCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                           .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                           .bindingCount = 4, .pBindings = b};
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 32};
    VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                     .pSetLayouts = &S.dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
    VkSamplerCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_LINEAR,
                              .minFilter = VK_FILTER_LINEAR, .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
                              .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .maxLod = 0};
    if (vkCreateDescriptorSetLayout(c->device, &dci, NULL, &S.dsl) != VK_SUCCESS ||
        vkCreatePipelineLayout(c->device, &li, NULL, &S.layout) != VK_SUCCESS ||
        vkCreateSampler(c->device, &si, NULL, &S.sampler) != VK_SUCCESS ||
        !(S.enc = scene_pipeline(c, fsr_scene_encode_spv, sizeof fsr_scene_encode_spv)) ||
        !(S.easu = scene_pipeline(c, fsr_easu_spv, sizeof fsr_easu_spv)) ||
        !(S.rcas = scene_pipeline(c, fsr_rcas_spv, sizeof fsr_rcas_spv)) ||
        !(S.dec = scene_pipeline(c, fsr_scene_decode_spv, sizeof fsr_scene_decode_spv))) {
        rt_log("vk: FSR 1 on the scene off: its pipelines could not be created");
        return 0;
    }
    return S.ok = 1;
}

// The passes over the scene, made at their first use (0: they could not be). The edge smoothing's thread makes them too
// (fx_build), so the first use waits for it where both come at once.
static PlatMutex scene_lock = PLAT_MUTEX_INIT;
static int scene_ready(VkCtx *c) {
    plat_mutex_lock(&scene_lock);
    if (!S.tried) scene_init(c);
    int ok = S.ok;
    plat_mutex_unlock(&scene_lock);
    return ok;
}

static void scene_free(VkCtx *c, int i) {
    if (S.view[i]) vkDestroyImageView(c->device, S.view[i], NULL);
    if (S.img[i]) vmaDestroyImage(c->vma, S.img[i], S.alloc[i]);
    S.view[i] = VK_NULL_HANDLE, S.img[i] = VK_NULL_HANDLE, S.w[i] = S.h[i] = 0;
}

// Work image i (0 the encoded scene, 1 EASU's picture) at w x h, in GENERAL. Another size waits for the device first:
// earlier frames may still read the old one (the scene's size changes with the DLSS mode or the window, rarely).
static int scene_image(VkCtx *c, VkCommandBuffer cb, int i, uint32_t w, uint32_t h) {
    if (S.img[i] && S.w[i] == w && S.h[i] == h) return 1;
    if (S.img[i]) {
        vk_queue_lock();
        vkDeviceWaitIdle(c->device);
        vk_queue_unlock();
        scene_free(c, i);
    }
    VkImageCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
                            .format = VK_FORMAT_R16G16B16A16_SFLOAT, .extent = {w, h, 1}, .mipLevels = 1,
                            .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
                            .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                                     VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT};   // (vk_fsr_plain)
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, .priority = VK_PRIO_FRAME};
    if (vmaCreateImage(c->vma, &ci, &ai, &S.img[i], &S.alloc[i], NULL) != VK_SUCCESS) {
        S.img[i] = VK_NULL_HANDLE;
        return 0;
    }
    VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = S.img[i],
                                .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = VK_FORMAT_R16G16B16A16_SFLOAT,
                                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    if (vkCreateImageView(c->device, &vi, NULL, &S.view[i]) != VK_SUCCESS) {
        S.view[i] = VK_NULL_HANDLE;
        scene_free(c, i);
        return 0;
    }
    barrier(cb, S.img[i], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    S.w[i] = w, S.h[i] = h;
    return 1;
}

static void scene_pass(VkCommandBuffer cb, VkPipeline p, VkImageView in, VkImageView out, const float pc[8]) {
    VkDescriptorImageInfo ii = {S.sampler, in, VK_IMAGE_LAYOUT_GENERAL}, oi = {VK_NULL_HANDLE, out, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w[2] = {
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ii},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &oi}};
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p);
    rec_push(S.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, S.layout, 0, in ? 2 : 1, in ? w : w + 1);
    vkCmdPushConstants(cb, S.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, pc);
}

static void compute_after_compute(VkCommandBuffer cb) {
    VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                           .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                                            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT};
    VkDependencyInfo d = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(cb, &d);
}

int vk_fsr_scene(VkCommandBuffer cb, VkImageView src, uint32_t w, uint32_t h, VkImageView out, uint32_t ow, uint32_t oh) {
    VkCtx *c = vk_ctx();
    if (!scene_ready(c) || !w || !h || !ow || !oh) return 0;
    int sharp = vk_dlaa_up_sharpness();   // the upscalers' own sharpness; at auto, the Sharpness row's
    if (sharp < 0) sharp = cfg_int("REKARINA_SHARPNESS");
    if (sharp < 0) sharp = 0;
    if (sharp > 100) sharp = 100;
    if (!scene_image(c, cb, 0, w, h) || (sharp > 0 && !scene_image(c, cb, 1, ow, oh))) return 0;
    // the caller ordered the scene's draws before this and earlier frames' reads of these images (a full barrier)
    float enc[8] = {(float)w, (float)h, 0, 0, 0, 0, 0, 0};
    scene_pass(cb, S.enc, src, S.view[0], enc);
    vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);
    compute_after_compute(cb);
    float easu[8] = {(float)w, (float)h, (float)w, (float)h, (float)ow, (float)oh, 0, 0};
    scene_pass(cb, S.easu, S.view[0], sharp > 0 ? S.view[1] : out, easu);
    vkCmdDispatch(cb, (ow + 15) / 16, (oh + 15) / 16, 1);
    compute_after_compute(cb);
    if (sharp > 0) {   // RCAS's stops: 0 the strongest, each stop halves it (as the present's)
        float rcas[8] = {(float)ow, (float)oh, (float)(100 - sharp) / 50.0f, 0, 0, 0, 0, 0};
        scene_pass(cb, S.rcas, S.view[1], out, rcas);
        vkCmdDispatch(cb, (ow + 15) / 16, (oh + 15) / 16, 1);
        compute_after_compute(cb);
    }
    float dec[8] = {(float)ow, (float)oh, 0, 0, 0, 0, 0, 0};
    scene_pass(cb, S.dec, VK_NULL_HANDLE, out, dec);
    vkCmdDispatch(cb, (ow + 7) / 8, (oh + 7) / 8, 1);
    static int told;
    if (!told++) rt_log("vk: FSR 1 scales the scene %ux%u to %ux%u (sharpness %d)", w, h, ow, oh, sharp);
    return 1;
}

// RCAS alone on an upscaler's picture before the HUD is drawn over it (vk_dlaa.c sharpen_out): src and dst are RGBA16F
// images of w x h in GENERAL, src sampled, dst written as storage. The scene FSR's pipelines (this runs on the replay
// thread too). The caller orders the writes before and the reads after. sharp 1..100 (RCAS's stops as the present's:
// 100 the strongest, each 50 below halves it). 0: nothing recorded.
int vk_fsr_sharpen(VkCommandBuffer cb, VkImageView src, VkImageView dst, uint32_t w, uint32_t h, int sharp) {
    VkCtx *c = vk_ctx();
    if (!scene_ready(c) || !w || !h || sharp <= 0) return 0;
    if (sharp > 100) sharp = 100;
    float rcas[8] = {(float)w, (float)h, (float)(100 - sharp) / 50.0f, 0, 0, 0, 0, 0};
    scene_pass(cb, S.rcas, src, dst, rcas);
    vkCmdDispatch(cb, (w + 15) / 16, (h + 15) / 16, 1);
    return 1;
}

// The game's scaler replaced by a plain scaling (vk_dlaa.c plain_dispatch). src: the scaler's input as the scaler
// samples it, sw x sh: the game's anti-aliasing writes the square roots of the picture's light there (RGB9E5 words read
// through an E5B9G9R9 view), close to the eye's scale, as RCAS wants it. RCAS at sharp 1..100 (0: none) there, then
// the square pass into linear light (tools/make_fsr_scene.py), then a blit into dst (dw x dh, GENERAL), bilinear where
// the sizes differ. The scene FSR's two work images take the input's size. 0: nothing recorded (no pipeline).
// A scene smaller than the picture (a handheld's or a Steam Deck's: the game's scaler enlarged 640x360 to 960x540 there,
// 3.7 ms of a Deck's 22 ms of GPU work in the forest, the frame's costliest dispatch) is enlarged by EASU instead of the
// blit's bilinear filter: EASU into a work image of the picture's size, RCAS, the square pass, a copy of the same size.
// The input's square roots are close to the eye's scale, as EASU wants them too. REKARINA_PLAIN_EASU=0: bilinear.
static int plain_easu(VkCtx *c, VkCommandBuffer cb, VkImageView src, uint32_t sw, uint32_t sh, VkImage dst, uint32_t dw,
                      uint32_t dh, int sharp) {
    if (!scene_image(c, cb, 0, dw, dh) || !scene_image(c, cb, 1, dw, dh)) return 0;
    // EASU into the image the next step does not write; RCAS (if any) into the other; the square pass ends in image 0
    int e = sharp > 0 ? 0 : 1;
    float easu[8] = {(float)sw, (float)sh, (float)sw, (float)sh, (float)dw, (float)dh, 0, 0};
    scene_pass(cb, S.easu, src, S.view[e], easu);
    vkCmdDispatch(cb, (dw + 15) / 16, (dh + 15) / 16, 1);
    compute_after_compute(cb);
    VkImageView in = S.view[e];
    if (sharp > 0) {
        float rcas[8] = {(float)dw, (float)dh, (float)(100 - sharp) / 50.0f, 0, 0, 0, 0, 0};
        scene_pass(cb, S.rcas, S.view[0], S.view[1], rcas);
        vkCmdDispatch(cb, (dw + 15) / 16, (dh + 15) / 16, 1);
        compute_after_compute(cb);
        in = S.view[1];
    }
    float sq[8] = {(float)dw, (float)dh, 0, 0, 0, 0, 0, 0};
    scene_pass(cb, S.sq, in, S.view[0], sq);
    vkCmdDispatch(cb, (dw + 7) / 8, (dh + 7) / 8, 1);
    VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT, .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT};
    VkDependencyInfo d = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(cb, &d);
    VkImageBlit whole = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                         .srcOffsets = {{0, 0, 0}, {(int32_t)dw, (int32_t)dh, 1}},
                         .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                         .dstOffsets = {{0, 0, 0}, {(int32_t)dw, (int32_t)dh, 1}}};
    vkCmdBlitImage(cb, S.img[0], VK_IMAGE_LAYOUT_GENERAL, dst, VK_IMAGE_LAYOUT_GENERAL, 1, &whole, VK_FILTER_NEAREST);
    static int told;
    if (!told++) rt_log("vk: the plain scaler enlarges %ux%u to %ux%u with EASU (REKARINA_PLAIN_EASU=0: bilinear)", sw, sh, dw, dh);
    return 1;
}

int vk_fsr_plain(VkCommandBuffer cb, VkImageView src, uint32_t sw, uint32_t sh, VkImage dst, uint32_t dw, uint32_t dh,
                 int sharp) {
    VkCtx *c = vk_ctx();
    if (scene_ready(c) && !S.sq_tried) {
        S.sq_tried = 1;
        S.sq = scene_pipeline(c, fsr_scene_square_spv, sizeof fsr_scene_square_spv);
        if (!S.sq) rt_log("vk: the plain scaler's square pass could not be created: the game's scaler stays");
    }
    if (sharp > 100) sharp = 100;
    static int easu_on = -1;
    if (easu_on < 0) easu_on = rt_knob("PLAIN_EASU", "1");
    if (S.ok && S.sq && easu_on && (dw > sw || dh > sh)) return plain_easu(c, cb, src, sw, sh, dst, dw, dh, sharp);
    if (!S.ok || !S.sq || !scene_image(c, cb, 0, sw, sh) || (sharp > 0 && !scene_image(c, cb, 1, sw, sh))) return 0;
    VkImageView in = src;
    if (sharp > 0) {
        float rcas[8] = {(float)sw, (float)sh, (float)(100 - sharp) / 50.0f, 0, 0, 0, 0, 0};
        scene_pass(cb, S.rcas, src, S.view[1], rcas);
        vkCmdDispatch(cb, (sw + 15) / 16, (sh + 15) / 16, 1);
        compute_after_compute(cb);
        in = S.view[1];
    }
    float sq[8] = {(float)sw, (float)sh, 0, 0, 0, 0, 0, 0};
    scene_pass(cb, S.sq, in, S.view[0], sq);
    vkCmdDispatch(cb, (sw + 7) / 8, (sh + 7) / 8, 1);
    VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT, .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT};
    VkDependencyInfo d = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(cb, &d);
    VkImageBlit whole = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                         .srcOffsets = {{0, 0, 0}, {(int32_t)sw, (int32_t)sh, 1}},
                         .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                         .dstOffsets = {{0, 0, 0}, {(int32_t)dw, (int32_t)dh, 1}}};
    vkCmdBlitImage(cb, S.img[0], VK_IMAGE_LAYOUT_GENERAL, dst, VK_IMAGE_LAYOUT_GENERAL, 1, &whole,
                   sw == dw && sh == dh ? VK_FILTER_NEAREST : VK_FILTER_LINEAR);
    return 1;
}

// Edge smoothing (runtime/shaders/fxaa.comp) over the game's scaler's input, before the scaler or the plain scaling reads
// it: one compute pass at the input's size into an R32UI work image of RGB9E5 words. The plain scaling samples that image
// through a view of its words as the input's format (FX.read); for the game's scaler, which has the input bound, it is
// copied back over the input (the formats are both 32-bit, which vkCmdCopyImage allows). The scene FSR's layout and
// sampler (a linear one: the walk along an edge samples between texels). On the replay thread.
static struct {
    VkPipeline p;
    VkImage img;
    VmaAllocation alloc;
    VkImageView view, read;   // read: the words as E5B9G9R9, sampled (null: no such view, the copy back stays)
    uint32_t w, h;
} FX;

static void fxaa_free(VkCtx *c) {
    if (FX.view) vkDestroyImageView(c->device, FX.view, NULL);
    if (FX.read) vkDestroyImageView(c->device, FX.read, NULL);
    if (FX.img) vmaDestroyImage(c->vma, FX.img, FX.alloc);
    FX.view = FX.read = VK_NULL_HANDLE, FX.img = VK_NULL_HANDLE, FX.w = FX.h = 0;
}

// the work image goes back once the GPU is past what is recorded now (vk_memory.c vk_defer_image)
static void fx_retire(void) {
    vk_defer_view(FX.view);
    if (FX.read) vk_defer_view(FX.read);
    vk_defer_image(FX.img, FX.alloc);
    FX.view = FX.read = VK_NULL_HANDLE, FX.img = VK_NULL_HANDLE, FX.alloc = NULL, FX.w = FX.h = 0;
}

// The work image of both edge passes: R32UI words at the input's size, in GENERAL. At another size the old one is
// retired: earlier frames may still read it.
static int fx_work(VkCtx *c, VkCommandBuffer cb, uint32_t w, uint32_t h) {
    if (FX.img && FX.w == w && FX.h == h) return 1;
    if (FX.img) fx_retire();
    const VkFormat both[2] = {VK_FORMAT_R32_UINT, VK_FORMAT_E5B9G9R9_UFLOAT_PACK32};
    VkImageFormatListCreateInfo fl = {.sType = VK_STRUCTURE_TYPE_IMAGE_FORMAT_LIST_CREATE_INFO, .viewFormatCount = 2,
                                      .pViewFormats = both};
    VkImageCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .pNext = &fl,
                            .flags = VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT, .imageType = VK_IMAGE_TYPE_2D,
                            .format = VK_FORMAT_R32_UINT, .extent = {w, h, 1}, .mipLevels = 1, .arrayLayers = 1,
                            .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
                            .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, .priority = VK_PRIO_FRAME};
    if (vmaCreateImage(c->vma, &ci, &ai, &FX.img, &FX.alloc, NULL) != VK_SUCCESS) {
        FX.img = VK_NULL_HANDLE;
        return 0;
    }
    VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = FX.img,
                                .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = VK_FORMAT_R32_UINT,
                                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    if (vkCreateImageView(c->device, &vi, NULL, &FX.view) != VK_SUCCESS) {
        FX.view = VK_NULL_HANDLE;
        fxaa_free(c);
        return 0;
    }
    // the view of the words as the shared-exponent format is sampled only (the format has no storage use)
    VkImageViewUsageCreateInfo vu = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO, .usage = VK_IMAGE_USAGE_SAMPLED_BIT};
    vi.pNext = &vu, vi.format = VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
    if (vkCreateImageView(c->device, &vi, NULL, &FX.read) != VK_SUCCESS) FX.read = VK_NULL_HANDLE;
    barrier(cb, FX.img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    FX.w = w, FX.h = h;
    return 1;
}

// the previous frame's read of the work image (the copy back, or the plain scaling's samples) is done before this
// frame's pass writes it (one queue)
static void fx_before(VkCommandBuffer cb) {
    barrier(cb, FX.img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
            VK_PIPELINE_STAGE_2_COPY_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
}

// The smoothed picture to its reader, once the last pass has written it: the work image copied over the input. With
// REKARINA_FX_COPY=0 and read, the work image itself (*read its view as the input's format: the plain scaling samples it,
// and the input keeps the unsmoothed picture nothing reads any more). That saves the copy, but it was slower: an RTX 5070
// at 1440p in play, ABBA (2026-12-22): 109.4 / 108.8 fps against 113.8 / 113.2 with the copy, 6.90 against 6.72 ms of
// the GPU a frame.
static void fx_copy_back(VkCommandBuffer cb, VkImage img, uint32_t w, uint32_t h);
static void fx_out(VkCommandBuffer cb, VkImage img, uint32_t w, uint32_t h, VkImageView *read) {
    static int copy = -1;
    if (copy < 0) copy = rt_knob("FX_COPY", "1");
    if (!read || !FX.read || copy) { fx_copy_back(cb, img, w, h); return; }
    barrier(cb, FX.img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    *read = FX.read;
}

// the work image over the input, once the last pass has written it and the passes have read the input
static void fx_copy_back(VkCommandBuffer cb, VkImage img, uint32_t w, uint32_t h) {
    barrier(cb, FX.img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    barrier(cb, img, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT, VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkImageCopy whole = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                         .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .extent = {w, h, 1}};
    vkCmdCopyImage(cb, FX.img, VK_IMAGE_LAYOUT_GENERAL, img, VK_IMAGE_LAYOUT_GENERAL, 1, &whole);
}

// The edge smoothing's pipelines are built on a thread of its own at the first frame that wants them, and the smoothing
// starts once they are there. Built where the frame is recorded, the menu's row held the picture for 0.27 s at the first
// switch (an RTX 5070, 2026-12-22).
enum { FX_FXAA, FX_SMAA, FX_N };
static struct { volatile int32_t state; PlatThread *t; } fx_made[FX_N];   // state: 0 not asked for, 1 being built, 2 done
static void smaa_pipelines(VkCtx *c);

static void fx_build(void *arg) {
    int k = (int)(intptr_t)arg;
    VkCtx *c = vk_ctx();
    if (scene_ready(c)) {
        if (k == FX_SMAA) {
            smaa_pipelines(c);
        } else {
            FX.p = scene_pipeline(c, fxaa_spv, sizeof fxaa_spv);
            if (!FX.p) rt_log("vk: edge smoothing (FXAA) off: its pipeline could not be created");
        }
    }
    __atomic_store_n(&fx_made[k].state, 2, __ATOMIC_RELEASE);
}

// 1 once the pipelines of kind k are built, or were tried and failed
static int fx_ready(int k) {
    int s = __atomic_load_n(&fx_made[k].state, __ATOMIC_ACQUIRE);
    if (s) return s == 2;
    fx_made[k].state = 1;
    fx_made[k].t = plat_thread_new(fx_build, (void *)(intptr_t)k, "edge smoothing");
    if (fx_made[k].t) return 0;
    fx_build((void *)(intptr_t)k);
    return 1;
}

int vk_fsr_fxaa(VkCommandBuffer cb, VkImageView src, VkImage img, uint32_t w, uint32_t h, VkImageView *read) {
    VkCtx *c = vk_ctx();
    if (!src || !img || !w || !h || !fx_ready(FX_FXAA) || !FX.p || !fx_work(c, cb, w, h)) return 0;
    fx_before(cb);
    float pc[8] = {(float)w, (float)h, 0, 0, 0, 0, 0, 0};
    scene_pass(cb, FX.p, src, FX.view, pc);
    vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);
    fx_out(cb, img, w, h, read);
    static int told;
    if (!told++) rt_log("vk: edge smoothing (FXAA) on the game's scaler's input, %ux%u", w, h);
    return 1;
}

// SMAA 1x (edge_aa = smaa) at the same place as the FXAA above, in three passes (runtime/shaders/smaa_edge.comp,
// smaa_weight.comp, smaa_blend.comp): the edges into an RGBA8 image, each pixel's four blending weights into another
// (both at the input's size, made at the first SMAA frame and at another size), the blend into the FXAA's work image,
// read there by the plain scaling or copied back over the input (fx_out). The area and search tables (runtime/smaa_lut.h) go to two small images at the first
// SMAA frame, through a host-visible buffer kept until vk_fsr_release (180 KiB); nothing of it exists while the option
// is off. The edges and the area table are read with the scene layout's linear sampler, the search table with a
// nearest one of its own. REKARINA_SMAA_DEBUG = edges or weights (a development aid) shows that image instead.
enum { SM_EDGES, SM_WEIGHTS, SM_AREA, SM_SEARCH, SM_N };
static struct {
    int ok, tables;
    VkPipeline edge, weight, blend;
    VkSampler nearest;
    VkImage img[SM_N];
    VmaAllocation alloc[SM_N];
    VkImageView view[SM_N];
    VkBuffer stage;
    VmaAllocation stage_alloc;
    uint32_t w, h;
} SM;

static void smaa_free(VkCtx *c, int i) {
    if (SM.view[i]) vkDestroyImageView(c->device, SM.view[i], NULL);
    if (SM.img[i]) vmaDestroyImage(c->vma, SM.img[i], SM.alloc[i]);
    SM.view[i] = VK_NULL_HANDLE, SM.img[i] = VK_NULL_HANDLE;
}

// the edges and weights images go back once the GPU is past what is recorded now
static void smaa_retire(void) {
    for (int i = SM_EDGES; i <= SM_WEIGHTS; i++) {
        vk_defer_view(SM.view[i]);
        vk_defer_image(SM.img[i], SM.alloc[i]);
        SM.view[i] = VK_NULL_HANDLE, SM.img[i] = VK_NULL_HANDLE, SM.alloc[i] = NULL;
    }
    SM.w = SM.h = 0;
}

static int smaa_image(VkCtx *c, int i, VkFormat f, uint32_t w, uint32_t h, VkImageUsageFlags usage) {
    VkImageCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = f,
                            .extent = {w, h, 1}, .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
                            .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = usage | VK_IMAGE_USAGE_SAMPLED_BIT};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, .priority = VK_PRIO_FRAME};
    if (vmaCreateImage(c->vma, &ci, &ai, &SM.img[i], &SM.alloc[i], NULL) != VK_SUCCESS) {
        SM.img[i] = VK_NULL_HANDLE;
        return 0;
    }
    VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = SM.img[i],
                                .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = f,
                                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    if (vkCreateImageView(c->device, &vi, NULL, &SM.view[i]) != VK_SUCCESS) {
        SM.view[i] = VK_NULL_HANDLE;
        smaa_free(c, i);
        return 0;
    }
    return 1;
}

// the tables into their images, recorded into cb (once; a failure turns SMAA off for the session)
static int smaa_tables(VkCtx *c, VkCommandBuffer cb) {
    if (SM.tables) return SM.tables > 0;
    SM.tables = -1;
    VkDeviceSize asz = sizeof smaa_area_bytes, ssz = sizeof smaa_search_bytes;
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = asz + ssz,
                             .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                                  .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                                           VMA_ALLOCATION_CREATE_MAPPED_BIT};
    VmaAllocationInfo info;
    if (vmaCreateBuffer(c->vma, &bi, &ai, &SM.stage, &SM.stage_alloc, &info) != VK_SUCCESS || !info.pMappedData) {
        if (SM.stage) vmaDestroyBuffer(c->vma, SM.stage, SM.stage_alloc);
        SM.stage = VK_NULL_HANDLE;
        return 0;
    }
    memcpy(info.pMappedData, smaa_area_bytes, asz);
    memcpy((uint8_t *)info.pMappedData + asz, smaa_search_bytes, ssz);
    vmaFlushAllocation(c->vma, SM.stage_alloc, 0, VK_WHOLE_SIZE);
    if (!smaa_image(c, SM_AREA, VK_FORMAT_R8G8_UNORM, SMAA_AREA_W, SMAA_AREA_H, VK_IMAGE_USAGE_TRANSFER_DST_BIT) ||
        !smaa_image(c, SM_SEARCH, VK_FORMAT_R8_UNORM, SMAA_SEARCH_W, SMAA_SEARCH_H, VK_IMAGE_USAGE_TRANSFER_DST_BIT))
        return 0;
    for (int i = SM_AREA; i <= SM_SEARCH; i++)
        barrier(cb, SM.img[i], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0,
                VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkBufferImageCopy r = {.bufferOffset = 0, .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                           .imageExtent = {SMAA_AREA_W, SMAA_AREA_H, 1}};
    vkCmdCopyBufferToImage(cb, SM.stage, SM.img[SM_AREA], VK_IMAGE_LAYOUT_GENERAL, 1, &r);
    r.bufferOffset = asz, r.imageExtent = (VkExtent3D){SMAA_SEARCH_W, SMAA_SEARCH_H, 1};
    vkCmdCopyBufferToImage(cb, SM.stage, SM.img[SM_SEARCH], VK_IMAGE_LAYOUT_GENERAL, 1, &r);
    for (int i = SM_AREA; i <= SM_SEARCH; i++)
        barrier(cb, SM.img[i], VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_COPY_BIT,
                VK_ACCESS_2_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    return SM.tables = 1;
}

// scene_pass with up to two more sampled images at bindings 2 and 3 (a null view: no write for it)
static void scene_pass_aux(VkCommandBuffer cb, VkPipeline p, VkImageView in, VkImageView out, VkImageView a2,
                           VkSampler s2, VkImageView a3, VkSampler s3, const float pc[8]) {
    VkDescriptorImageInfo ii[4] = {{S.sampler, in, VK_IMAGE_LAYOUT_GENERAL}, {VK_NULL_HANDLE, out, VK_IMAGE_LAYOUT_GENERAL},
                                   {s2, a2, VK_IMAGE_LAYOUT_GENERAL}, {s3, a3, VK_IMAGE_LAYOUT_GENERAL}};
    VkWriteDescriptorSet w[4];
    uint32_t n = 0;
    for (uint32_t i = 0; i < 4; i++) {
        if (!ii[i].imageView) continue;
        w[n++] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = i,
                                        .descriptorCount = 1,
                                        .descriptorType = i == 1 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                                                 : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                        .pImageInfo = &ii[i]};
    }
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, p);
    rec_push(S.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, S.layout, 0, n, w);
    vkCmdPushConstants(cb, S.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 32, pc);
}

// the sampler and the three pipelines, on the edge smoothing's thread (fx_build)
static void smaa_pipelines(VkCtx *c) {
    VkSamplerCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_NEAREST,
                              .minFilter = VK_FILTER_NEAREST, .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
                              .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .maxLod = 0};
    SM.ok = vkCreateSampler(c->device, &si, NULL, &SM.nearest) == VK_SUCCESS &&
            (SM.edge = scene_pipeline(c, smaa_edge_spv, sizeof smaa_edge_spv)) &&
            (SM.weight = scene_pipeline(c, smaa_weight_spv, sizeof smaa_weight_spv)) &&
            (SM.blend = scene_pipeline(c, smaa_blend_spv, sizeof smaa_blend_spv));
    if (!SM.ok) rt_log("vk: edge smoothing (SMAA) off: its pipelines could not be created");
}

int vk_fsr_smaa(VkCommandBuffer cb, VkImageView src, VkImage img, uint32_t w, uint32_t h, VkImageView *read) {
    VkCtx *c = vk_ctx();
    if (!src || !img || !w || !h || !fx_ready(FX_SMAA) || !SM.ok || !fx_work(c, cb, w, h)) return 0;
    if (!smaa_tables(c, cb)) {
        if (!SM.ok++) rt_log("vk: edge smoothing (SMAA) off: its lookup tables could not be made");
        SM.ok = 0;
        return 0;
    }
    if (!SM.img[SM_EDGES] || SM.w != w || SM.h != h) {   // another size: earlier frames may still read the old ones
        if (SM.img[SM_EDGES]) smaa_retire();
        if (!smaa_image(c, SM_EDGES, VK_FORMAT_R8G8B8A8_UNORM, w, h, VK_IMAGE_USAGE_STORAGE_BIT) ||
            !smaa_image(c, SM_WEIGHTS, VK_FORMAT_R8G8B8A8_UNORM, w, h, VK_IMAGE_USAGE_STORAGE_BIT)) {
            smaa_free(c, SM_EDGES), smaa_free(c, SM_WEIGHTS);
            return 0;
        }
        for (int i = SM_EDGES; i <= SM_WEIGHTS; i++)
            barrier(cb, SM.img[i], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                    0, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        SM.w = w, SM.h = h;
    }
    static int view = -1;
    if (view < 0) {
        const char *e = cfg_get("REKARINA_SMAA_DEBUG");
        view = !e ? 0 : !strcmp(e, "edges") ? 1 : !strcmp(e, "weights") ? 2 : 0;
    }
    float pc[8] = {1.0f / (float)w, 1.0f / (float)h, (float)w, (float)h, (float)view, 0, 0, 0};
    uint32_t gx = (w + 7) / 8, gy = (h + 7) / 8;
    fx_before(cb);
    compute_after_compute(cb);   // the previous frame's reads of the edges and weights before this frame's writes
    scene_pass_aux(cb, SM.edge, src, SM.view[SM_EDGES], VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, VK_NULL_HANDLE, pc);
    vkCmdDispatch(cb, gx, gy, 1);
    compute_after_compute(cb);
    scene_pass_aux(cb, SM.weight, SM.view[SM_EDGES], SM.view[SM_WEIGHTS], SM.view[SM_AREA], S.sampler,
                   SM.view[SM_SEARCH], SM.nearest, pc);
    vkCmdDispatch(cb, gx, gy, 1);
    compute_after_compute(cb);
    scene_pass_aux(cb, SM.blend, src, FX.view, SM.view[SM_WEIGHTS], S.sampler, SM.view[SM_EDGES], SM.nearest, pc);
    vkCmdDispatch(cb, gx, gy, 1);
    fx_out(cb, img, w, h, read);
    static uint32_t told_w;
    if (told_w != w && (told_w = w))
        rt_log("vk: edge smoothing (SMAA, high preset) on the game's scaler's input, %ux%u: edges and weights images "
               "%.1f MiB, the work image it shares with FXAA %.1f MiB, tables 0.2 MiB%s", w, h, (double)w * h * 8 / (1 << 20),
               (double)w * h * 4 / (1 << 20), view ? (view == 1 ? ", showing its edges (REKARINA_SMAA_DEBUG)"
                                                         : ", showing its weights (REKARINA_SMAA_DEBUG)") : "");
    return 1;
}

// Once a frame with the edge smoothing wanted (vk_dlaa.c vk_dlaa_frame, on the thread that records the passes): 0 none,
// 1 FXAA, 2 SMAA. The work images of a mode no longer on go back once the GPU is past the frames that used them: SMAA's
// edges and weights when it is not SMAA, the shared work image when there is no edge smoothing at all. The pipelines,
// the samplers and the 180 KiB of SMAA's tables stay until vk_fsr_release.
void vk_fsr_edge_mode(int mode) {
    if (mode != 2 && SM.img[SM_EDGES]) {
        double mib = (double)SM.w * SM.h * 8 / (1 << 20);
        smaa_retire();
        rt_log("vk: edge smoothing (SMAA) off: its edges and weights images (%.1f MiB) go back", mib);
    }
    if (!mode && FX.img) {
        double mib = (double)FX.w * FX.h * 4 / (1 << 20);
        fx_retire();
        rt_log("vk: edge smoothing off: its work image (%.1f MiB) goes back", mib);
    }
}

void vk_fsr_release(void) {
    VkCtx *c = vk_ctx();
    for (int k = 0; k < FX_N; k++) {   // the edge smoothing's threads are done before what they made goes
        if (fx_made[k].t) plat_thread_join(fx_made[k].t);
        fx_made[k].t = NULL, fx_made[k].state = 0;
    }
    if (c) {
        fxaa_free(c);
        if (FX.p) vkDestroyPipeline(c->device, FX.p, NULL);
        memset(&FX, 0, sizeof FX);
    }
    if (c) {
        for (int i = 0; i < SM_N; i++) smaa_free(c, i);
        VkPipeline ps[3] = {SM.edge, SM.weight, SM.blend};
        for (int i = 0; i < 3; i++)
            if (ps[i]) vkDestroyPipeline(c->device, ps[i], NULL);
        if (SM.nearest) vkDestroySampler(c->device, SM.nearest, NULL);
        if (SM.stage) vmaDestroyBuffer(c->vma, SM.stage, SM.stage_alloc);
        memset(&SM, 0, sizeof SM);
    }
    if (c && S.tried) {
        for (int i = 0; i < 2; i++) scene_free(c, i);
        VkPipeline ps[5] = {S.enc, S.easu, S.rcas, S.dec, S.sq};
        for (int i = 0; i < 5; i++)
            if (ps[i]) vkDestroyPipeline(c->device, ps[i], NULL);
        if (S.sampler) vkDestroySampler(c->device, S.sampler, NULL);
        if (S.layout) vkDestroyPipelineLayout(c->device, S.layout, NULL);
        if (S.dsl) vkDestroyDescriptorSetLayout(c->device, S.dsl, NULL);
        memset(&S, 0, sizeof S);
    }
    if (!c || !F.tried) return;
    for (int k = 0; k < 2; k++) free_set(c, k);
    for (int i = 0; i < SLOTS; i++)
        if (F.src_view[i]) vkDestroyImageView(c->device, F.src_view[i], NULL);
    if (F.easu) vkDestroyPipeline(c->device, F.easu, NULL);
    if (F.rcas) vkDestroyPipeline(c->device, F.rcas, NULL);
    if (F.sampler) vkDestroySampler(c->device, F.sampler, NULL);
    if (F.layout) vkDestroyPipelineLayout(c->device, F.layout, NULL);
    if (F.dsl) vkDestroyDescriptorSetLayout(c->device, F.dsl, NULL);
    memset(&F, 0, sizeof F);
}
