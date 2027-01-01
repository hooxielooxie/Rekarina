// The characters' own motion in OoT's frame, for DLSS and frame generation, after Longshot's actor motion
// (https://git.magicbean.dev/MagicBeanDev/Longshot @ 7a014436: gpu/vk/vk_temporal.cpp actor_motion, gpu/vk/dlss_actor.h,
// gpu/vk/vk_draw.cpp skin_check; GPL-3.0). The camera pass (vk_dlaa.c mv_pass, dlaa_mv.comp) gives every pixel the
// camera's motion; a character that moves on its own gets the wrong one there, and its depth check masks such pixels so
// DLSS takes this frame's picture for them (the hero at the render resolution while he runs). Here the game's skinned
// draws into the scene are drawn again with their vertices skinned twice, with this frame's bones and with last frame's
// (shaders/dlss_actor_vs.vert), so each pixel they show gets its own motion, and the mask is cleared there
// (shaders/dlss_actor_fs.frag).
// - vk_actor_draw (op_draw_idx, on the thread that records the draw): a skinned draw into the scene DLSS takes, writing
//   depth: its vertex stream and indices by device address, and its pose (the object's origin at its block c4 + 0x40,
//   the bone palette at c6: 3 x 4 row-major matrices) copied out of the uniform snapshot (vk_usnap.c) into this frame's
//   slot of a mapped ring. Skinned: indexed triangles, one instance, the position at attribute 0 (RGB32F or RGBA16F),
//   weights at 4 (5) and joints at 6 (7) in the formats the game uses (skin_check's rules, below).
// - vk_actor_record (mv_pass, after the camera pass): each of this frame's draws is paired with last frame's draw of the
//   same model (vertex and index buffers, count, base vertex, program) by place, the origin plus the mean of its bones'
//   translations, the nearest first and never further apart than the reach (pair_by_place), and drawn into the motion
//   and mask images where its depth is the scene's.
// - vk_actor_end (evaluate, every frame): this frame's draws become last frame's.
// REKARINA_DLSS_ACTOR_MV=0 (test): the camera's motion alone, as before.
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <immintrin.h>

#include "cfg.h"
#include "host.h"
#include "nvn_api.h"
#include "vk.h"
#include "vk_exec.h"
#include "vk_dlaa.h"
#include "vk_rec.h"
#include "platform/platform.h"

#include "dlss_actor_vs_spv.h"
#include "dlss_actor_fs_spv.h"

#define SLOTS 8u                 // pose slots: this frame's, last frame's, and ones the GPU may still read
#define SLOT_BYTES (2u << 20)    // a slot: the cameras, then the poses (Longshot: 13 KB a draw at 280 bones)
#define HEAD_BYTES 256u          // the cameras at a slot's start (36 words)
#define MAX_DRAWS 768            // skinned draws a frame
#define MAX_BONES 1024u
#define TOLERANCE 64u            // float steps of depth from the scene's within which a pixel is the draw's (Longshot's)

enum { HALF_POS = 1, BYTE_JOINTS = 2, SINGLE = 8, PAIR = 32, NO_WEIGHT = 128 };   // Push.formats (per set: << set; bits 16-19 the influences taken)

typedef struct {   // shaders/dlss_actor_vs.vert's push constants in its layout
    uint64_t head, vertices, indices, origins[2], bones[2];
    uint32_t nbones, stride, count, first, itype;
    int32_t base_vertex;
    uint32_t pos, sets, joints[2], weights[2], formats, tolerance;
} Push;
_Static_assert(sizeof(Push) == 7 * 8 + 14 * 4 && sizeof(Push) <= 128, "dlss_actor_vs.vert's push constants");

typedef struct {
    uint64_t model;              // vertex and index buffers, count, base vertex, program (model_key)
    uint64_t order;              // the draw's command in the stream: its n-th among the model's draws
    uint64_t frame;              // gfx_counters.frames at the draw
    int nth;
    float place[3];
    uint32_t pose, nbones;       // the pose's offset in its slot (origin: 16 bytes, then the palette)
    uint64_t mesh;               // its vertex buffer's guest address (coloured_has)
    uint64_t va, ia;             // the vertex stream's device address, the indices' (4-aligned down)
    VkBuffer ib;                 // 16- and 32-bit indices: their buffer, drawn indexed from its index first_ib on
    uint32_t first_ib;
    uint32_t nverts, first, count, itype, stride, pos, sets, joints[2], weights[2], formats;
    int32_t base_vertex;
} Act;

static struct {
    int ok;                      // -1 not made, 0 off, 1 ready
    VkBuffer buf;
    VmaAllocation mem;
    uint8_t *map;
    VkDeviceAddress addr;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout layout;
    VkPipeline pipe;
    VkSampler samp;
    PFN_vkGetBufferDeviceAddress bda;
    char lock;                   // the draws' list and the slot's bytes (draws come from several recording threads)
    uint32_t slot, used;         // this frame's slot, the bytes of it taken
    uint32_t last_slot;          // last frame's
    Act d[2][MAX_DRAWS];         // [cur]: this frame's draws, [cur ^ 1]: last frame's
    int n[2], cur;
    uint64_t last_ns;
    // the summary: frames, draws kept, drawn, not paired, left out (no room, no snapshot, no address, no colour)
    uint64_t frames, kept, drawn, unpaired, full, nosnap, noaddr, hidden, trimmed;   // trimmed: fewer influences than the layout holds
} A = {.ok = -1};

// A hidden mesh (Longshot vk_draw.cpp hidden_depth_draw and gpu/vk/hidden_mesh.h, the "faded" rule): when the camera is
// pushed into the hero (a crawl tunnel, against a tree or a wall) the game stops drawing his colour but goes on drawing
// his body into the scene's depth, his meshes' depth-only draws. Drawn again here, that body's motion covered what the
// screen shows through it (3-10 % of the picture with the camera still, worse than the camera's vectors). So a skinned
// draw keeps its own motion only when its mesh (its vertex buffer, as Longshot's rule names a mesh) had a colour draw into
// the scene in the same frame: the hero's depth draws and his colour pass share their vertex buffers. Per list (A.cur), an
// open-addressing set of vertex buffer addresses filled from every recording thread without a lock.
#define CSLOTS 1024u
static uint64_t coloured[2][CSLOTS];
static uint32_t cslot(uint64_t key) { return (uint32_t)((key * 0x9E3779B97F4A7C15ull) >> 40) & (CSLOTS - 1); }
static void coloured_add(int list, uint64_t key) {
    uint32_t at = cslot(key);
    for (uint32_t n = 0; n < CSLOTS; n++, at = (at + 1) & (CSLOTS - 1)) {
        uint64_t v = __atomic_load_n(&coloured[list][at], __ATOMIC_RELAXED);
        if (v == key) return;
        if (!v) {
            if (__atomic_compare_exchange_n(&coloured[list][at], &v, key, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED) || v == key)
                return;
        }
    }
}
static int coloured_has(int list, uint64_t key) {
    uint32_t at = cslot(key);
    for (uint32_t n = 0; n < CSLOTS; n++, at = (at + 1) & (CSLOTS - 1)) {
        uint64_t v = __atomic_load_n(&coloured[list][at], __ATOMIC_RELAXED);
        if (v == key) return 1;
        if (!v) return 0;
    }
    return 0;
}
// The draw writes colour into some target: a target with a channel mask (the hero's depth draws have none, his colour
// draws all four). Not by pipe.fs: the replay's state does not hold the fragment shader by the time a draw is recorded.
static int writes_colour(const VkExec *ex) {
    if (ex->pipe.raster_discard) return 0;
    for (int i = 0; i < 8; i++)
        if (ex->pipe.color_fmt[i] && vk_pipeline_target_wmask(&ex->pipe, i)) return 1;
    return 0;
}

static void lock(void) {
    while (__atomic_test_and_set(&A.lock, __ATOMIC_ACQUIRE)) _mm_pause();
}
static void unlock(void) { __atomic_clear(&A.lock, __ATOMIC_RELEASE); }

static int knob(void) {
    static int on = -1;
    if (on < 0) on = rt_knob("DLSS_ACTOR_MV", "1");
    return on;
}

static int init(void) {
    if (A.ok >= 0) return A.ok;
    A.ok = 0;
    const VkCtx *c = vk_ctx();
    if (!c->has_buffer_device_address) {
        rt_log("dlaa: no buffer device addresses: the characters keep the camera's motion");
        return 0;
    }
    A.bda = (PFN_vkGetBufferDeviceAddress)vkGetDeviceProcAddr(c->device, "vkGetBufferDeviceAddress");
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = (VkDeviceSize)SLOTS * SLOT_BYTES,
                             .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                                  .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                                           VMA_ALLOCATION_CREATE_MAPPED_BIT};
    VmaAllocationInfo info;
    VkShaderModule m[2] = {VK_NULL_HANDLE, VK_NULL_HANDLE};
    if (!A.bda || vmaCreateBuffer(c->vma, &bi, &ai, &A.buf, &A.mem, &info) != VK_SUCCESS) goto fail;
    A.map = info.pMappedData;
    VkBufferDeviceAddressInfo dai = {.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = A.buf};
    A.addr = A.bda(c->device, &dai);
    if (!A.map || !A.addr) goto fail;
    VkDescriptorSetLayoutBinding b = {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL};
    VkDescriptorSetLayoutCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                           .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                           .bindingCount = 1, .pBindings = &b};
    VkPushConstantRange pr = {VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(Push)};
    VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                     .pSetLayouts = &A.dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
    VkSamplerCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_NEAREST,
                              .minFilter = VK_FILTER_NEAREST, .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
                              .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE};
    VkShaderModuleCreateInfo mi[2] = {
        {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sizeof dlss_actor_vs_spv, .pCode = dlss_actor_vs_spv},
        {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sizeof dlss_actor_fs_spv, .pCode = dlss_actor_fs_spv}};
    if (vkCreateDescriptorSetLayout(c->device, &dci, NULL, &A.dsl) != VK_SUCCESS ||
        vkCreatePipelineLayout(c->device, &li, NULL, &A.layout) != VK_SUCCESS ||
        vkCreateSampler(c->device, &si, NULL, &A.samp) != VK_SUCCESS ||
        vkCreateShaderModule(c->device, &mi[0], NULL, &m[0]) != VK_SUCCESS ||
        vkCreateShaderModule(c->device, &mi[1], NULL, &m[1]) != VK_SUCCESS)
        goto fail;
    VkPipelineShaderStageCreateInfo st[2] = {
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_VERTEX_BIT, .module = m[0],
         .pName = "main"},
        {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, .stage = VK_SHADER_STAGE_FRAGMENT_BIT, .module = m[1],
         .pName = "main"}};
    VkPipelineVertexInputStateCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia = {.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO,
                                                 .topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkPipelineViewportStateCreateInfo vp = {.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO,
                                            .viewportCount = 1, .scissorCount = 1};
    VkPipelineRasterizationStateCreateInfo rs = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO,
                                                 .polygonMode = VK_POLYGON_MODE_FILL, .cullMode = VK_CULL_MODE_NONE,
                                                 .lineWidth = 1.0f};
    VkPipelineMultisampleStateCreateInfo ms = {.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO,
                                               .rasterizationSamples = VK_SAMPLE_COUNT_1_BIT};
    VkPipelineColorBlendAttachmentState ba[2] = {
        {.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT},
        {.colorWriteMask = VK_COLOR_COMPONENT_R_BIT}};
    VkPipelineColorBlendStateCreateInfo cb = {.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO,
                                              .attachmentCount = 2, .pAttachments = ba};
    VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo ds = {.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO,
                                           .dynamicStateCount = 2, .pDynamicStates = dyn};
    VkFormat fmt[2] = {VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_R8_UNORM};
    VkPipelineRenderingCreateInfo ri = {.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO,
                                        .colorAttachmentCount = 2, .pColorAttachmentFormats = fmt};
    VkGraphicsPipelineCreateInfo gi = {.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, .pNext = &ri,
                                       .stageCount = 2, .pStages = st, .pVertexInputState = &vi,
                                       .pInputAssemblyState = &ia, .pViewportState = &vp, .pRasterizationState = &rs,
                                       .pMultisampleState = &ms, .pColorBlendState = &cb, .pDynamicState = &ds,
                                       .layout = A.layout};
    VkResult r = vk_create_graphics(c->device, VK_NULL_HANDLE, &gi, &A.pipe);
    vkDestroyShaderModule(c->device, m[0], NULL), vkDestroyShaderModule(c->device, m[1], NULL);
    if (r != VK_SUCCESS) goto fail;
    rt_log("dlaa: the characters' own motion is on (skinned draws drawn again with last frame's bones; %u slots of %u KiB)",
           SLOTS, SLOT_BYTES >> 10);
    return A.ok = 1;
fail:
    for (int i = 0; i < 2; i++)
        if (m[i]) vkDestroyShaderModule(c->device, m[i], NULL);
    rt_log("dlaa: the characters' own motion could not be set up: they keep the camera's motion");
    return 0;
}

// A range of guest memory by its device address, 0 when it is not backed; its buffer and offset into buf and off
static uint64_t device_address(uint64_t addr, uint64_t size, VkBuffer *buf, uint64_t *off) {
    VkMemSpan sp;
    if (!addr || !vk_mem_resolve(addr, size, &sp) || !sp.buffer) return 0;
    VkBufferDeviceAddressInfo dai = {.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = sp.buffer};
    VkDeviceAddress base = A.bda(vk_ctx()->device, &dai);
    if (buf) *buf = sp.buffer, *off = sp.offset;
    return base ? base + sp.offset : 0;
}

static uint64_t model_key(uint64_t vbuf, uint64_t ibuf, int count, int base_vertex, uint64_t program) {
    uint64_t h = 0x5bd1e995, v[5] = {vbuf, ibuf, (uint32_t)count, (uint32_t)base_vertex, program};
    for (int i = 0; i < 5; i++) {
        h ^= v[i] + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
        h *= 0xff51afd7ed558ccdull;
    }
    return h;
}

// Where a pose is: its origin plus the mean of its bones' translations (the game's copies of one model may share an
// origin and differ in their bones, or the other way round); bones without a finite translation are left out
static void place_of(const float *origin, const uint8_t *palette, uint32_t nbones, float place[3]) {
    double t[3] = {0, 0, 0};
    uint32_t used = 0;
    for (uint32_t b = 0; b < nbones; b++) {
        float m[12];
        memcpy(m, palette + (size_t)b * 48, sizeof m);
        if (!isfinite(m[3]) || !isfinite(m[7]) || !isfinite(m[11])) continue;
        t[0] += m[3], t[1] += m[7], t[2] += m[11];
        used++;
    }
    for (int k = 0; k < 3; k++) place[k] = origin[k] + (used ? (float)(t[k] / used) : 0.0f);
}

void vk_actor_draw(VkExec *ex, int prim, int itype, int count, int base_vertex, int instances, uint64_t ibuf,
                   uint64_t order) {
    if (A.ok != 1 || !knob() || prim != NVN_DRAW_PRIMITIVE_TRIANGLES || instances > 1 || count <= 0 || itype < 0 ||
        itype > 2 || !vk_dlaa_actor_on())
        return;
    // skin_check's rules (Longshot vk_draw.cpp): the position at attribute 0, RGB32F or RGBA16F, from stream 0; the
    // weights at 4 and 5, the joints at 6 and 7: four influences (RGBA8 weights, RGBA16UI or RGBA8UI joints), two (RG8,
    // RG8UI), a second set of one (R8, R8UI or R16UI: the hero's fifth bone, his cap's among them), or a rigid model on
    // one bone (a joint and no weight: the fairy's body, props, held items)
    const va_st *va = (const va_st *)ex->pipe.vattr;
    const va_st pos = va[0];
    if ((pos.fmt != NVN_FORMAT_RGB32F && pos.fmt != NVN_FORMAT_RGBA16F) || pos.stream || !va[6].fmt) return;
    // (a skinned draw's colour into any target, for the hidden-mesh rule: its mesh is shown in this frame. The hero's
    // colour pass tests against a depth image of its own, not the one his depth draws write)
    if (ex->vbuf[0].address && writes_colour(ex)) coloured_add(__atomic_load_n(&A.cur, __ATOMIC_RELAXED), ex->vbuf[0].address);
    if (!ex->pipe.ds.dw || !vk_dlaa_actor_scene(ex)) return;
    const p_bind_buf *bones = &ex->ubo[0][3], *obj = &ex->ubo[0][1];
    if (!bones->addr || bones->size < 48 || bones->size % 48 || !obj->addr || obj->size < 0x4c) return;
    uint32_t formats = pos.fmt == NVN_FORMAT_RGBA16F ? HALF_POS : 0, sets = 0, joints[2] = {0, 0}, weights[2] = {0, 0};
    for (int set = 0; set < 2; set++) {
        const va_st w = va[4 + set], j = va[6 + set];
        if (set == 1 && w.fmt == NVN_FORMAT_R8 && (j.fmt == NVN_FORMAT_R8UI || j.fmt == NVN_FORMAT_R16UI) && !w.stream &&
            !j.stream) {
            formats |= SINGLE << set;
            if (j.fmt == NVN_FORMAT_R8UI) formats |= BYTE_JOINTS << set;
            weights[set] = w.offset, joints[set] = j.offset, sets = set + 1;
            break;
        }
        if (set == 0 && !w.fmt && (j.fmt == NVN_FORMAT_R8UI || j.fmt == NVN_FORMAT_R16UI) && !j.stream) {
            formats |= (SINGLE | NO_WEIGHT) << set;
            if (j.fmt == NVN_FORMAT_R8UI) formats |= BYTE_JOINTS << set;
            weights[set] = 0, joints[set] = j.offset, sets = set + 1;
            break;
        }
        if (w.fmt == NVN_FORMAT_RG8 && j.fmt == NVN_FORMAT_RG8UI && !w.stream && !j.stream) {
            formats |= (PAIR | BYTE_JOINTS) << set;
            weights[set] = w.offset, joints[set] = j.offset, sets = set + 1;
            continue;
        }
        if (w.fmt != NVN_FORMAT_RGBA8 || (j.fmt != NVN_FORMAT_RGBA16UI && j.fmt != NVN_FORMAT_RGBA8UI) || w.stream ||
            j.stream || w.offset % 4 || j.offset % 4)
            break;
        if (j.fmt == NVN_FORMAT_RGBA8UI) formats |= BYTE_JOINTS << set;
        weights[set] = w.offset, joints[set] = j.offset, sets = set + 1;
    }
    // The influences the game's vertex stage takes of a vertex, the object block's word at 0x30 (after Longshot #3997,
    // gpu/vk/dlss_actor.h with_taken): the layout can hold one slot more than that (7 influences in two RGBA8 sets, 3 in
    // one), and the spare slot is not a weight (255 on joint 1 in every vertex of the model files). Read as one, it added
    // a second copy of the vertex: the hero's arms, hands and legs were drawn far from where the scene has them, failed
    // the depth test and kept the camera's motion (smear in made frames). A value outside 1-8 leaves every slot read.
    const uint8_t *infl = vk_usnap_bytes(obj->addr + 0x30, 4);
    uint32_t taken = 0;
    if (infl) memcpy(&taken, infl, 4);
    if (taken >= 1 && taken <= 8) {
        formats |= taken << 16;
        uint32_t slots = 0;
        for (uint32_t s = 0; s < sets; s++) slots += formats & (SINGLE << s) ? 1u : formats & (PAIR << s) ? 2u : 4u;
        if (taken < slots) __atomic_add_fetch(&A.trimmed, 1, __ATOMIC_RELAXED);
    }
    const NVNbufferRange *vb = &ex->vbuf[0];
    uint32_t stride = ex->pipe.vstream[0].stride;
    if (!sets || !stride || stride % 4 || pos.offset % 4 || !vb->address || vb->size < stride) return;
    uint32_t nb = (uint32_t)(bones->size / 48);
    if (nb > MAX_BONES) nb = MAX_BONES;
    static const uint32_t isize[3] = {1, 2, 4};
    VkBuffer ivk = VK_NULL_HANDLE;
    uint64_t ioff = 0;
    uint64_t vaddr = device_address(vb->address, vb->size, NULL, NULL),
             iaddr = device_address(ibuf, (uint64_t)count * isize[itype], &ivk, &ioff);
    const uint8_t *pal = vk_usnap_bytes(bones->addr, (uint64_t)nb * 48), *org = vk_usnap_bytes(obj->addr + 0x40, 12);
    if (!vaddr || !iaddr || vaddr % 4) {
        __atomic_add_fetch(&A.noaddr, 1, __ATOMIC_RELAXED);
        return;
    }
    if (!pal || !org) {
        __atomic_add_fetch(&A.nosnap, 1, __ATOMIC_RELAXED);
        return;
    }
    uint32_t bytes = (16u + nb * 48u + 15u) & ~15u;
    lock();
    int i = A.n[A.cur];
    uint32_t at = A.used;
    int room = i < MAX_DRAWS && HEAD_BYTES + at + bytes <= SLOT_BYTES;
    if (room) A.n[A.cur] = i + 1, A.used = at + bytes;
    Act *a = room ? &A.d[A.cur][i] : NULL;
    if (a) a->nbones = 0;   // (not filled yet: vk_actor_record runs after every recording thread joined)
    uint32_t slot = A.slot;
    unlock();
    if (!a) {
        __atomic_add_fetch(&A.full, 1, __ATOMIC_RELAXED);
        return;
    }
    uint8_t *dst = A.map + (size_t)slot * SLOT_BYTES + HEAD_BYTES + at;
    float origin[4] = {0, 0, 0, 0};
    memcpy(origin, org, 12);
    memcpy(dst, origin, 16);
    memcpy(dst + 16, pal, (size_t)nb * 48);
    place_of(origin, pal, nb, a->place);
    a->model = model_key(vb->address, ibuf, count, base_vertex, (uint64_t)(uintptr_t)ex->prog);
    a->mesh = vb->address;
    a->order = order, a->nth = 0;
    a->frame = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    a->pose = HEAD_BYTES + at;
    a->va = vaddr, a->ia = iaddr & ~3ull, a->first = (uint32_t)((iaddr & 3) >> itype);
    // 16- and 32-bit indices from their own buffer (the replay's bind: offset 0, the first index from it), so the
    // hardware runs each vertex once and not once per index it has (a triangle mesh refers to a vertex about six times)
    a->ib = itype && !(ioff % isize[itype]) && ioff / isize[itype] + (uint64_t)count <= UINT32_MAX ? ivk : VK_NULL_HANDLE;
    a->first_ib = a->ib ? (uint32_t)(ioff / isize[itype]) : 0;
    uint64_t nv = vb->size / stride;
    a->nverts = nv > UINT32_MAX ? UINT32_MAX : (uint32_t)nv;
    a->count = (uint32_t)count, a->itype = (uint32_t)itype, a->base_vertex = base_vertex;
    a->stride = stride / 4, a->pos = pos.offset, a->sets = sets, a->formats = formats;
    a->joints[0] = joints[0], a->joints[1] = joints[1], a->weights[0] = weights[0], a->weights[1] = weights[1];
    __atomic_store_n(&a->nbones, nb, __ATOMIC_RELEASE);
}

// ---- pairing (Longshot dlss_actor.h pair_by_place)
typedef struct { double d; int other, i, j; } Cand;
static int cand_cmp(const void *x, const void *y) {
    const Cand *a = x, *b = y;
    if (a->d != b->d) return a->d < b->d ? -1 : 1;
    if (a->other != b->other) return a->other - b->other;
    if (a->i != b->i) return a->i - b->i;
    return a->j - b->j;
}
static double dist3(const float *a, const float *b) {
    double s = 0;
    for (int k = 0; k < 3; k++) s += ((double)a[k] - b[k]) * ((double)a[k] - b[k]);
    return sqrt(s);
}

// For each of now[0..nn) (indices into this frame's draws) the index of last frame's draw it is (then[0..nt)), or -1:
// all copies of a model at once, the nearest pairs first, never further apart than reach. Draw order (each copy with
// last frame's same n-th) is kept when it is as good: every pair of it within the reach, and more copies paired, or as
// many with no longer a total distance. Nearest first alone swaps two close copies that move the same way; draw order
// alone swaps copies the game draws in another order (the stones of a row took each other's places).
static void pair_by_place(const Act *cur, const int *now, int nn, const Act *old, const int *then, int nt, float reach,
                          int *out) {
    for (int i = 0; i < nn; i++) out[i] = -1;
    Cand stack[256], *c = nn * nt <= 256 ? stack : malloc(sizeof *c * (size_t)nn * (size_t)nt);
    if (!c) return;
    int nc = 0;
    for (int i = 0; i < nn; i++)
        for (int j = 0; j < nt; j++) {
            double d = dist3(cur[now[i]].place, old[then[j]].place);
            if (isfinite(d) && d <= reach) c[nc++] = (Cand){d, cur[now[i]].nth != old[then[j]].nth, i, j};
        }
    qsort(c, (size_t)nc, sizeof *c, cand_cmp);
    char taken_s[64], *taken = nt <= 64 ? taken_s : calloc((size_t)nt, 1);
    if (!taken) {
        if (c != stack) free(c);
        return;
    }
    memset(taken, 0, (size_t)nt);
    int near_n = 0;
    double near_total = 0;
    for (int k = 0; k < nc; k++)
        if (out[c[k].i] < 0 && !taken[c[k].j]) out[c[k].i] = c[k].j, taken[c[k].j] = 1, near_n++, near_total += c[k].d;
    // by draw order
    memset(taken, 0, (size_t)nt);
    int ord_n = 0, ok = 1;
    double ord_total = 0;
    int ord_s[64], *ord = nn <= 64 ? ord_s : malloc(sizeof *ord * (size_t)nn);
    if (ord) {
        for (int i = 0; i < nn && ok; i++) {
            ord[i] = -1;
            int j = 0;
            while (j < nt && old[then[j]].nth != cur[now[i]].nth) j++;
            if (j == nt) continue;
            double d = dist3(cur[now[i]].place, old[then[j]].place);
            if (taken[j] || !(d <= reach)) ok = 0;
            else ord[i] = j, taken[j] = 1, ord_n++, ord_total += d;
        }
        if (ok && (ord_n > near_n || (ord_n == near_n && ord_total <= near_total + 1e-6)))
            for (int i = 0; i < nn; i++) out[i] = ord[i];
        if (ord != ord_s) free(ord);
    }
    if (taken != taken_s) free(taken);
    if (c != stack) free(c);
}

static const Act *sort_base;
static int by_model(const void *x, const void *y) {
    const Act *a = &sort_base[*(const int *)x], *b = &sort_base[*(const int *)y];
    if (a->model != b->model) return a->model < b->model ? -1 : 1;
    if (a->order != b->order) return a->order < b->order ? -1 : 1;
    return 0;
}

// The draws of a list that count (filled, of its newest frame), sorted by model and stream order, their n-th set
static int sorted(Act *d, int n, int *idx) {
    uint64_t newest = 0;
    for (int i = 0; i < n; i++)
        if (__atomic_load_n(&d[i].nbones, __ATOMIC_ACQUIRE) && d[i].frame > newest) newest = d[i].frame;
    int k = 0;
    for (int i = 0; i < n; i++)
        if (d[i].nbones && d[i].frame == newest) idx[k++] = i;
    sort_base = d;
    qsort(idx, (size_t)k, sizeof *idx, by_model);
    for (int i = 0; i < k; i++) d[idx[i]].nth = i && d[idx[i - 1]].model == d[idx[i]].model ? d[idx[i - 1]].nth + 1 : 0;
    return k;
}

int vk_actor_record(VkCommandBuffer cb, VkImageView mv, VkImageView mask, VkImageView depth, uint32_t w, uint32_t h,
                    const double cur[16], const double prev[16], float jx, float jy) {
    if (!knob() || !init()) return 0;
    Act *now = A.d[A.cur], *old = A.d[A.cur ^ 1];
    static int ni[MAX_DRAWS], ti[MAX_DRAWS], pairs[MAX_DRAWS];
    int nn = sorted(now, A.n[A.cur], ni), nt = sorted(old, A.n[A.cur ^ 1], ti);
    if (!nn || !nt) return 0;
    // The reach: 60 world units (metres) a second times the time between the two poses, taken as 1/60 s at the least and
    // 1/30 s at the most (Longshot's: 1 a frame at 60 fps, some ten times a running hero; under the 2.3 between the stones
    // of a row, which draw order would otherwise pair each with its neighbour)
    uint64_t t = plat_now_ns();
    double between = A.last_ns ? (double)(t - A.last_ns) / 1e9 : 1.0 / 60.0;
    float reach = 60.0f * (float)(between < 1.0 / 60.0 ? 1.0 / 60.0 : between > 1.0 / 30.0 ? 1.0 / 30.0 : between);
    for (int i = 0; i < nn; i++) pairs[i] = -1;
    for (int a = 0, b = 0; a < nn;) {   // per model: now[ni[a..a2)], old[ti[b..b2)]
        int a2 = a;
        while (a2 < nn && now[ni[a2]].model == now[ni[a]].model) a2++;
        while (b < nt && old[ti[b]].model < now[ni[a]].model) b++;
        int b2 = b;
        while (b2 < nt && old[ti[b2]].model == now[ni[a]].model) b2++;
        if (b2 > b) {
            int out[MAX_DRAWS];
            pair_by_place(now, ni + a, a2 - a, old, ti + b, b2 - b, reach, out);
            for (int i = a; i < a2; i++) pairs[i] = out[i - a] >= 0 ? ti[b + out[i - a]] : -1;
        }
        a = a2;
    }
    // the cameras into this frame's slot head
    uint8_t *head = A.map + (size_t)A.slot * SLOT_BYTES;
    float hf[36];
    for (int i = 0; i < 16; i++) hf[i] = (float)cur[i], hf[16 + i] = (float)prev[i];
    hf[32] = jx, hf[33] = jy, hf[34] = (float)w, hf[35] = (float)h;
    memcpy(head, hf, sizeof hf);
    vmaFlushAllocation(vk_ctx()->vma, A.mem, (VkDeviceSize)A.slot * SLOT_BYTES, SLOT_BYTES);
    VkRenderingAttachmentInfo ca[2] = {
        {.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = mv, .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD, .storeOp = VK_ATTACHMENT_STORE_OP_STORE},
        {.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = mask, .imageLayout = VK_IMAGE_LAYOUT_GENERAL,
         .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD, .storeOp = VK_ATTACHMENT_STORE_OP_STORE}};
    VkRenderingInfo ri = {.sType = VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = {{0, 0}, {w, h}}, .layerCount = 1,
                          .colorAttachmentCount = 2, .pColorAttachments = ca};
    int drawn = 0;
    VkBuffer bound_ib = VK_NULL_HANDLE;
    VkIndexType bound_it = VK_INDEX_TYPE_UINT16;
    VkDeviceAddress here = A.addr + (VkDeviceAddress)A.slot * SLOT_BYTES, there = A.addr + (VkDeviceAddress)A.last_slot * SLOT_BYTES;
    for (int i = 0; i < nn; i++) {
        const Act *a = &now[ni[i]];
        const Act *b = pairs[i] >= 0 ? &old[pairs[i]] : NULL;
        if (!b || b->nbones != a->nbones) {
            A.unpaired++;
            continue;
        }
        if (!coloured_has(A.cur, a->mesh)) {   // a hidden mesh: its body is not on the screen
            A.hidden++;
            continue;
        }
        if (!drawn) {
            vkCmdBeginRendering(cb, &ri);
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, A.pipe);
            VkViewport v = {0, 0, (float)w, (float)h, 0.0f, 1.0f};
            VkRect2D sc = {{0, 0}, {w, h}};
            vkCmdSetViewport(cb, 0, 1, &v);
            vkCmdSetScissor(cb, 0, 1, &sc);
            VkDescriptorImageInfo ii = {A.samp, depth, VK_IMAGE_LAYOUT_GENERAL};
            VkWriteDescriptorSet wr = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1,
                                       .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ii};
            rec_push(vk_pipeline_push_fn(), cb, VK_PIPELINE_BIND_POINT_GRAPHICS, A.layout, 0, 1, &wr);
        }
        Push p = {.head = here, .vertices = a->va, .indices = a->ia,
                  .origins = {here + a->pose, there + b->pose}, .bones = {here + a->pose + 16, there + b->pose + 16},
                  .nbones = a->nbones, .stride = a->stride, .count = a->nverts, .first = a->first,
                  .itype = a->ib ? 3u : a->itype, .base_vertex = a->base_vertex, .pos = a->pos, .sets = a->sets,
                  .joints = {a->joints[0], a->joints[1]}, .weights = {a->weights[0], a->weights[1]},
                  .formats = a->formats, .tolerance = TOLERANCE};
        vkCmdPushConstants(cb, A.layout, VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof p, &p);
        if (a->ib) {   // gl_VertexIndex is the vertex (the base vertex added)
            VkIndexType it = a->itype == 1 ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32;
            if (a->ib != bound_ib || it != bound_it) vkCmdBindIndexBuffer(cb, a->ib, 0, it), bound_ib = a->ib, bound_it = it;
            vkCmdDrawIndexed(cb, a->count, 1, a->first_ib, a->base_vertex, 0);
        } else {
            vkCmdDraw(cb, a->count, 1, 0, 0);   // 8-bit indices: vertex i of a draw is its i-th index
        }
        drawn++;
    }
    if (drawn) {
        vkCmdEndRendering(cb);
        // This pipeline's states are static (no culling, no depth test, no blending, write masks RG and R), and binding
        // it put them into the command buffer: the replay's record of its dynamic states (vk_pipeline.c
        // vk_pipeline_set_dynamic) no longer holds. Without this the game's next draws kept the RG mask and wrote no
        // blue: after DLSS the leaves went flat blue or yellow, the prompts' white keys yellow with violet halos.
        vk_pipeline_dynamic_forget();
        if (bound_ib) vk_exec_draw_index_forget();   // and the replay's index buffer is not bound now
    }
    A.drawn += (uint64_t)drawn, A.kept += (uint64_t)nn;
    return drawn;
}

void vk_actor_end(void) {
    if (A.ok != 1) return;
    A.last_ns = plat_now_ns();
    A.frames++;
    if (A.frames % 1800 == 0)
        rt_log("dlaa: characters' motion: %llu frames, %.1f skinned draws a frame, %.1f drawn again; %llu not paired, "
               "left out: %llu no room, %llu no snapshot, %llu no address, %llu hidden (no colour from their mesh); %.1f a frame "
               "skinned with fewer influences than their layout holds (the game's count)",
               (unsigned long long)A.frames, (double)A.kept / 1800.0, (double)A.drawn / 1800.0,
               (unsigned long long)A.unpaired, (unsigned long long)A.full, (unsigned long long)A.nosnap,
               (unsigned long long)A.noaddr, (unsigned long long)A.hidden, (double)A.trimmed / 1800.0),
            A.kept = A.drawn = A.unpaired = A.full = A.nosnap = A.noaddr = A.hidden = A.trimmed = 0;
    lock();
    A.cur ^= 1, A.n[A.cur] = 0;
    memset(coloured[A.cur], 0, sizeof coloured[A.cur]);
    A.last_slot = A.slot, A.slot = (A.slot + 1) % SLOTS, A.used = 0;
    unlock();
}
