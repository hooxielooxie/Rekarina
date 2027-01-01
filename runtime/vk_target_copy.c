// Copies of render targets, for the draws that read what they write (vk_exec_draw.c copies_take).
//
// A copy is a plain image of the target's format and size that is only sampled. There are few of them, by size: the content
// of one is good for the draws recorded right after it was taken, and the next one of its size goes over it. The commands
// run in the order they are recorded in, those of a draw stretch's chunks too, so one image serves them all.
#include <stdlib.h>
#include <string.h>

#include "host.h"
#include "platform/platform.h"
#include "vk.h"
#include "vk_exec.h"
#include "vk_target_copy.h"

#define COPIES 16
#define VIEWS 8
struct TargetCopy {
    VkImage img;
    VmaAllocation mem;
    VkFormat fmt;
    VkImageAspectFlags aspect;
    uint32_t w, h, levels, layers;
    uint8_t cube;
    uint64_t used;                       // the frame it was last taken in
    struct { VkImageViewType type; VkFormat fmt; VkComponentMapping swz; VkImageSubresourceRange r; VkImageView view; } v[VIEWS];
    int nv;
};
static TargetCopy copies[COPIES];
static PlatMutex copies_lock = PLAT_MUTEX_INIT;

static void copy_destroy(TargetCopy *t) {
    VkCtx *c = vk_ctx();
    for (int i = 0; i < t->nv; i++) vkDestroyImageView(c->device, t->v[i].view, NULL);
    vmaDestroyImage(c->vma, t->img, t->mem);
}

static void copy_free(void *arg) {   // completion thread, after the last submission that may sample it
    copy_destroy(arg);
    free(arg);
}

void target_copies_release(void) {   // the device is idle
    for (int i = 0; i < COPIES; i++)
        if (copies[i].img) copy_destroy(&copies[i]);
    memset(copies, 0, sizeof copies);
}

VkImage target_copy_handle(const TargetCopy *t) { return t->img; }

// The image for copies of targets like img; NULL when img is of a kind that is not copied or none can be made.
TargetCopy *target_copy_image(const VkTexImage *img) {
    if (img->type != VK_IMAGE_TYPE_2D || img->samples > 1 || img->depth > 1 || img->block_views || img->gone ||
        !(img->usage & VK_IMAGE_USAGE_TRANSFER_SRC_BIT))
        return NULL;
    const uint32_t levels = img->levels ? img->levels : 1, layers = img->layers ? img->layers : 1;
    const uint8_t cube = layers >= 6 && img->width == img->height &&
                         (img->cube_ok || img->view_type == VK_IMAGE_VIEW_TYPE_CUBE || img->view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY);
    const uint64_t frame = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    TargetCopy *t = NULL;
    plat_mutex_lock(&copies_lock);
    for (int i = 0; i < COPIES && !t; i++) {
        TargetCopy *c = &copies[i];
        if (c->img && c->fmt == img->format && c->w == img->width && c->h == img->height && c->levels == levels &&
            c->layers == layers && c->cube == cube)
            t = c;
    }
    if (!t) {
        static int refused;
        TargetCopy n = {.fmt = img->format, .aspect = img->aspect, .w = img->width, .h = img->height, .levels = levels, .layers = layers, .cube = cube};
        const int colour = !(img->aspect & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT));
        VkImageCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = n.fmt,
                                .flags = (colour ? VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT : 0) | (cube ? VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT : 0),
                                .extent = {n.w, n.h, 1}, .mipLevels = levels, .arrayLayers = layers, .samples = VK_SAMPLE_COUNT_1_BIT,
                                .tiling = VK_IMAGE_TILING_OPTIMAL,
                                .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT};
        VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, .priority = VK_PRIO_FRAME};
        const VkResult r = refused > 8 ? VK_ERROR_OUT_OF_DEVICE_MEMORY : vmaCreateImage(vk_ctx()->vma, &ci, &ai, &n.img, &n.mem, NULL);
        if (r != VK_SUCCESS) {
            if (++refused <= 4)
                rt_log("vk: no image for a copy of a render target, %ux%u format %d (%d): its draws read the target itself", n.w, n.h, (int)n.fmt, (int)r);
        } else {
            vk_addr_label((uint64_t)(uintptr_t)n.img, "copy of a target %ux%u format %d", n.w, n.h, (int)n.fmt);
            t = &copies[0];   // a free place, or the one longest unused
            for (int i = 0; i < COPIES && t->img; i++)
                if (!copies[i].img || copies[i].used < t->used) t = &copies[i];
            if (t->img) {   // the submission being recorded may still sample it
                TargetCopy *old = malloc(sizeof *old);
                if (!old) rt_fatal("vk: out of memory (a copy of a render target)");
                *old = *t;
                vk_completion_add(vk_sync_issued() + 1, copy_free, old);
            }
            *t = n;
            static int nlog;
            if (nlog++ < 24)
                rt_log("vk: copies of the %ux%u target of format %d (%u levels, %u layers) for the draws that read what they write", n.w, n.h,
                       (int)n.fmt, levels, layers);
        }
    }
    if (t) t->used = frame;
    plat_mutex_unlock(&copies_lock);
    return t;
}

// The commands, outside a pass: everything recorded before is done and seen by the copies, they by everything after.
void target_copies_record(VkExec *ex, void *arg) {
    const TargetCopyJob *j = arg;
    VkMemoryBarrier2 m = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                          .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT, .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                          .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT};
    VkImageMemoryBarrier2 ib[TARGET_COPY_MOST];
    for (int i = 0; i < j->n; i++)
        ib[i] = (VkImageMemoryBarrier2){.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,   // the old texels are dropped
                                        .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                        .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                        .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                                        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                                        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                        .image = j->to[i]->img,
                                        .subresourceRange = {j->to[i]->aspect, 0, VK_REMAINING_MIP_LEVELS, 0, VK_REMAINING_ARRAY_LAYERS}};
    VkDependencyInfo d0 = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &m,
                           .imageMemoryBarrierCount = (uint32_t)j->n, .pImageMemoryBarriers = ib};
    vkCmdPipelineBarrier2(ex->cb, &d0);
    for (int i = 0; i < j->n; i++) {
        const TargetCopy *t = j->to[i];
        const VkImageAspectFlags a = t->aspect & VK_IMAGE_ASPECT_DEPTH_BIT ? VK_IMAGE_ASPECT_DEPTH_BIT : t->aspect;
        VkImageCopy r[16];
        uint32_t n = 0;
        for (uint32_t l = 0; l < t->levels && n < 16; l++) {
            const uint32_t w = t->w >> l, h = t->h >> l;
            r[n++] = (VkImageCopy){.srcSubresource = {a, l, 0, t->layers}, .dstSubresource = {a, l, 0, t->layers}, .extent = {w ? w : 1, h ? h : 1, 1}};
        }
        vkCmdCopyImage(ex->cb, j->from[i], VK_IMAGE_LAYOUT_GENERAL, t->img, VK_IMAGE_LAYOUT_GENERAL, n, r);
        ex->recorded++;
    }
    VkDependencyInfo d1 = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &m};
    vkCmdPipelineBarrier2(ex->cb, &d1);
    ex->recorded += 2;
}

// The view of the copy that ci describes of the target itself; VK_NULL_HANDLE when it has none and none can be made.
VkImageView target_copy_view(TargetCopy *t, const VkImageViewCreateInfo *ci) {
    VkImageView view = VK_NULL_HANDLE;
    plat_mutex_lock(&copies_lock);
    for (int i = 0; i < t->nv && !view; i++)
        if (t->v[i].type == ci->viewType && t->v[i].fmt == ci->format && !memcmp(&t->v[i].swz, &ci->components, sizeof ci->components) &&
            !memcmp(&t->v[i].r, &ci->subresourceRange, sizeof ci->subresourceRange))
            view = t->v[i].view;
    if (!view && t->nv < VIEWS) {
        VkImageViewCreateInfo mine = *ci;
        mine.pNext = NULL, mine.image = t->img;
        if (vkCreateImageView(vk_ctx()->device, &mine, NULL, &view) == VK_SUCCESS) {
            t->v[t->nv].type = ci->viewType, t->v[t->nv].fmt = ci->format, t->v[t->nv].swz = ci->components;
            t->v[t->nv].r = ci->subresourceRange, t->v[t->nv++].view = view;
        } else {
            view = VK_NULL_HANDLE;
        }
    }
    plat_mutex_unlock(&copies_lock);
    return view;
}
