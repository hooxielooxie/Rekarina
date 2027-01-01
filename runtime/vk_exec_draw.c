// Draws, binds and dispatches of the Vulkan op-stream replay: the strong
// vk_exec_op_draw behind vk_exec.c's weak hook. The bind ops fill the VkExec slots; a draw opens the pass, resolves the
// bound program to translated shaders (the translator's answers come from the bound state), asks vk_pipeline.c for the
// pipeline, pushes (or allocates) set 0 as VkPipeInfo.bindings says and records the dynamic state, vertex and index
// buffers and the draw. A dispatch ends the pass and does the same for the compute shader. UPDATE_UB is a buffer copy
// from transient memory between full barriers.
//
// Per command buffer the replay keeps transient memory (support buffers, copied uniform ranges, generated indices),
// descriptor pools, image views and the storage-buffer ranges the GPU may write; all of it is freed, and the ranges are
// reported with vk_gpu_written, from one completion callback once the submission's fence is done (the write watch
// does not see GPU writes). Nothing here locks: it runs on the submitting thread under vk_sync_submit's lock.
//
// Provenance: the op semantics (bind ops, program and slot conventions, draw and dispatch flow, vertex streams with a
// zeroed buffer for unbound ones) follow MacNativeGames games/totk/third_party/d2r_gfx/gfx/nvn/nvn_mtl.m:7409-7460,
// 9365-9488, 9489-9921, 10013-10079 @ b75be8cf (MIT, Copyright (c) 2026 jhaizhou); the uniform-buffer spans, texture and
// sampler descriptor lookups and the dispatch flow follow LAS Recomp runtime/nvn/vulkan/exec.c:1851-1908, 2300-2516
// @ da35b83a (MIT, Copyright (c) 2026 Peiikai). The support buffer layout is Ryujinx's SupportBuffer.cs (MIT).
#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "memeq.h"
#include "cfg.h"
#include "host.h"
#include "hw_policy.h"
#include "nvn_api.h"
#include "nvn_hmap.h"
#include "tex.h"
#include "vk.h"
#include "vk_exec.h"
#include "vk_target_copy.h"
#include "platform/platform.h"
#include "vk_dlaa.h"

#define MAX_BINDINGS 128
#define MAX_DESC 1024
#define CHUNK_BYTES (4u << 20)
#define ZERO_BYTES 65536u
#define SUPPORT_BYTES 1456u   // Ryujinx SupportBuffer (std140): alpha_test, is_bgra[8], viewport_inverse, viewport_size, ...;
                              // 1408 pcss and 1424 shadow_spread (translator patches 0010, 0011), 1440 HDR (support_fill)
#define NVN_STAGE_VS 0
#define NVN_STAGE_FS 1
#define NVN_STAGE_CS 5
#ifdef GAME_NS2
// NVN2's geometry stage and the replay's slots of its task and mesh stages (nvn_ctl.h nvn_stage_slot)
#define NVN_STAGE_GS 2
#define NVN_STAGE_TS NVN2_SLOT_TASK
#define NVN_STAGE_MS NVN2_SLOT_MESH
#define C0_SLOTS 6                       // a c0 bank per stage slot
#define C0_K(st) (st)
#else
#define C0_SLOTS 3                       // vertex, fragment, compute
#define C0_K(st) ((st) == NVN_STAGE_VS ? 0 : (st) == NVN_STAGE_FS ? 1 : 2)
#endif
#define ONESHOT_WAIT_MS 30000u   // prepare_draw: how long a one-shot draw waits for its pipeline before it is skipped

enum { W_PROGRAM, W_SHADER, W_PIPELINE, W_NO_VS, W_INDEX, W_UB, W_BIND, W_SSBO_ALIGN, W_SSBO_SLOT, W_RESTART, W_INDIRECT, W_COUNT };

static void warn_once(int key, const char *fmt, ...) {
    static volatile int32_t seen[W_COUNT];
    if (__atomic_exchange_n(&seen[key], 1, __ATOMIC_RELAXED)) return;
    char msg[256];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(msg, sizeof msg, fmt, ap);
    va_end(ap);
    rt_log("vk: %s (logged once)", msg);
}

// What the replay leaves out while a shader is translated or a pipeline built beside it. Counted per frame for the
// flight recorder (mesh_skip, cs_skip in frames.tsv; the other draws are draws_skip_shader and draws_skip_pipe); the
// first of each kind in a frame gets a log line naming the program, at most 400 in a session. A frame where the
// game's grass or its culling dispatch is left out shows the grass missing: these lines say which frames.
enum { LO_MESH_SHADER, LO_MESH_PIPE, LO_CS_SHADER, LO_CS_PIPE, LO_N };
// Scene draws and dispatches left out so far while their shader or pipeline is made (mesh, geometry and emulated mesh
// draws and dispatches here, the other draws at "a background worker is building it" below): the arrival hold stays
// while a frame it holds leaves any out (vk_arrive.c), so the first picture shown has the place's road and rocks. A
// dispatch counts since a frame's waits for compute builds share one window (vk_pipeline.c cs_wait_until): what
// it computes (culling, the grass) is missing from that frame as a draw would be.
volatile uint64_t vk_exec_draws_building;
volatile uint64_t vk_exec_scene_area;   // the largest pass with a colour and a depth target so far (vk_exec.c pass setup)
// A dispatch left out also keeps its frame off the screen, as a draw left out over a depth prepass does (skip_hole;
// REKARINA_HOLE_HOLD, at most 4 frames in a row). What it computes is missing from that frame, and some of it is the
// picture's own light: the haze, the sky, the exposure. A GTX 1050 Ti, which builds the game's compute pipelines in play
// (vk_pipeline.c cs_keep_none: a card of 4.5 GiB or less), showed the whole screen white for a split second where a
// frame left dispatches out (sunrihui, 2.0.12-rc.19: frames 113 and 359 of a benchmark session, 106 compute pipelines
// built in play). The next frame has them built (0.4 to 9 ms each from the driver's cache), and the exposure the game
// carries from frame to frame stays as the last shown frame left it.
static int cs_hole_on(void) {
    static int on = -1;
    if (on < 0) on = rt_knob("CS_HOLE", "1") != 0;
    return on;
}
static void left_out(int kind, uint64_t prog, const GfxShader *sh) {
    perf_count(kind <= LO_MESH_PIPE ? PERF_CNT_MESH_SKIP : PERF_CNT_CS_SKIP);
    __atomic_add_fetch(&vk_exec_draws_building, 1, __ATOMIC_RELAXED);
    static volatile uint64_t last[LO_N];
    static volatile int32_t logs;
    uint64_t f = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) + 1;
    if (kind >= LO_CS_SHADER && cs_hole_on()) {
        void vk_arrive_hole(uint64_t frame);
        vk_arrive_hole(f);
    }
    if (__atomic_exchange_n(&last[kind], f, __ATOMIC_RELAXED) == f || __atomic_fetch_add(&logs, 1, __ATOMIC_RELAXED) >= 400)
        return;
    static const char *const what[LO_N] = {"mesh or geometry draw: a shader is being translated",
                                           "mesh or geometry draw: its pipeline is being built",
                                           "dispatch: its shader is being translated",
                                           "dispatch: its pipeline is being built"};
    char hx[17] = "-";
    if (sh) {
        const uint8_t *k8 = gfx_shader_key(sh);
        for (int j = 0; j < 8; j++) snprintf(hx + 2 * j, 3, "%02x", k8[j]);
    }
    static const char *const stn[] = {"vertex", "tess control", "tess eval", "geometry", "fragment", "compute", "task",
                                      "mesh", "mesh kernel", "task kernel"};
    int st = sh ? gfx_shader_stage(sh) : -1;
    rt_log("vk_exec: frame %llu: left out: a %s (program %llu, shader %s, %s)", (unsigned long long)f, what[kind],
           (unsigned long long)prog, hx, st >= 0 && st < (int)(sizeof stn / sizeof *stn) ? stn[st] : "-");
}

static void *grow(void *p, int *cap, size_t elem) {
    *cap = *cap ? *cap * 2 : 8;
    p = realloc(p, elem * (size_t)*cap);
    if (!p) rt_fatal("vk: out of memory");
    return p;
}

static void vk_exec_slot_cache_drop(void);   // "descriptors kept per bound slot": none outlives a command buffer
static void bk_drop(void);                   // "bindings kept from the draw before": neither do these

// ---- resources of one command buffer, freed by its completion callback

typedef struct { VkBuffer buf; VmaAllocation alloc; uint8_t *map; uint64_t size, used; } Chunk;
// The view cache's key: no padding (the bytes are hashed and compared whole), and the image's serial beside its handle,
// so a view of a destroyed image is never the answer for a later image the driver gives the same handle. storage: 1 for
// a view a shader writes through (sampled_view_setup): a view that reinterprets the format gets only the usage it is
// made for, so a sampled view and a storage view of the same image, format and range are two views. Keyed alike, a
// store found the view the game's play had sampled the picture through, with no storage usage, and NVIDIA's driver
// dropped every store: the second trip to the title showed the last frame of play under navy blocks instead of the
// movie, whose upscaler writes that picture (2026-11-29).
typedef struct {
    VkImage image;
    VkFormat format;
    VkImageViewType type;
    uint32_t aspect, level0, levels, layer0, layers, swz, serial, storage;
} ViewKey;
_Static_assert(sizeof(ViewKey) == 48, "ViewKey is hashed as bytes: no padding");
typedef struct { uint64_t addr, size; int owned; } Range;   // owned: a mirror wrote it and copies it back whole
typedef struct {
    Chunk *chunks;
    int nchunks, cchunks;
    VkDescriptorPool *pools;
    int npools, cpools;
    Range *written;
    int nwritten, cwritten;
} CbRes;

static _Thread_local CbRes *cur;
static _Thread_local uint64_t cur_fence;

// Descriptor pools and full-size transient chunks go back to these lists when their command buffer completes, instead
// of being destroyed and created again for the next one: each creation is a driver memory allocation (on Windows an
// allocation, a map and a paging-fence wait on the CPU), about ten of them per frame inside the replay.
#define SPARE_POOLS 64
#define SPARE_CHUNKS 64                  // each thread that records a chunk of a stretch has its own
static PlatMutex spare_lock = PLAT_MUTEX_INIT;
static VkDescriptorPool spare_pool[SPARE_POOLS];
static Chunk spare_chunk[SPARE_CHUNKS];
static int nspare_pool, nspare_chunk;

// State of the command buffer being recorded that the Vulkan command buffer itself holds.
static _Thread_local struct {
    VkPipeline pipe[2];                  // bound per bind point: 0 graphics, 1 compute
    VkPipeState st;                      // the state vk_pipeline_set_dynamic last recorded
    int st_valid;
    VkBuffer vb[17];                     // vertex buffers last bound
    VkDeviceSize vo[17], vsz[17], vstr[17];
    int vcls[17];                        // their pool class and pool record, for the census
    void *vpool[17];
    NVNbufferRange vin[16];              // the ranges they were resolved from, under vk_mem_gen vgen
    uint64_t vgen;
    int vb_valid;
    uint8_t support[SUPPORT_BYTES];      // last support buffer and where it lives
    float sup_in[3];                     // the support_fill arguments it was filled from
    VkBuffer sup_buf;
    VkDeviceSize sup_off;
    int sup_valid;
    uint8_t c0[C0_SLOTS][VK_C0_BYTES];   // last c0 bank per stage (C0_K: vertex, fragment, compute; NVN2: per slot)
    VkBuffer c0_buf[C0_SLOTS];           // and where it lives
    VkDeviceSize c0_off[C0_SLOTS];
    int c0_valid[C0_SLOTS];
    struct { p_bind_buf ssbo[16], ubo[16]; uint32_t dim[3], binst; } c0_in[C0_SLOTS];   // what vk_c0_fill read for c0[k]
    VkPipelineLayout ds_layout;          // graphics layout the sets below were last pushed or bound with
    VkPipelineLayout pool_layout[2];     // per bind point: the layout the texture pool's set is bound with (NULL: not bound)
    VkDescriptorSet ds_bound[2];         // allocated set bound per set number (0: none or pushed since)
    VkDescriptorSet ds_last[2];          // last allocated and written set per set number, contents in DS
    VkDescriptorSetLayout ds_last_layout[2];
    int ds_pushed[2];                    // set number holds the push of DS.psig under ds_layout
    int res_valid;                       // the graphics sets bound hold what the inputs in RS give (bind_resources)
} B;

// The draw marks (below, vk_exec_op_draw): on / off / not decided (-1), and the prepared draw's shaders into its record.
static int dc_on;
static void draw_crumb_shaders(const VkExec *ex, int mesh, const GfxShader *a, const GfxShader *b, const GfxShader *c);
extern int vk_oqlog_enabled;          // vk_exec_xfer.c: -1 not read, 0 off, 1 REKARINA_OQLOG names a frame and count
int vk_oqlog_on(void);
void vk_oqlog_note(const char *what, int a, int b);

// DEBUG-C3PROBE: REKARINA_C3_PROBE=1: once per shader (up to 400), words 44-47 and 75 of c3 (uniform binding 0) as the
// draw's stage reads them, with the shader's cache key.
static void c3_probe(const VkExec *ex, int st, const GfxShader *s) {
    static int on = -1;
    if (on < 0) {
        const char *e = cfg_env("REKARINA_C3_PROBE");
        on = e && *e == '1';
    }
    if (!on || !s || (unsigned)st >= 6) return;
    const uint8_t *k = gfx_shader_key(s);
    unsigned long long key = 0;
    for (int i = 0; i < 8; i++) key = key << 8 | k[i];
    static PlatMutex lock = PLAT_MUTEX_INIT;
    static unsigned long long seen[400];
    static int n;
    int fresh = 1;
    plat_mutex_lock(&lock);
    for (int i = 0; i < n; i++)
        if (seen[i] == key) fresh = 0;
    if (fresh && n < 400) seen[n++] = key;
    else fresh = 0;
    plat_mutex_unlock(&lock);
    if (!fresh) return;
    const p_bind_buf *u = &ex->ubo[st][0];
    float v[5] = {0};
    int ok = u->addr && u->size >= 304 && plat_mem_read(u->addr + 176, v, 16) && plat_mem_read(u->addr + 300, v + 4, 4);
    rt_log("C3PROBE stage %d key %016llx c3 %#llx+%u: w44-47 %g %g %g %g w75 %g%s", st, key, (unsigned long long)u->addr,
           (unsigned)u->size, v[0], v[1], v[2], v[3], v[4], ok ? "" : " (not read)");
}

// DEBUG-C3PROBE: the stages of each mesh draw whose task stage's c3 is the short grass's 1792-byte scene buffer, once
// per task/mesh/fragment triple (up to 64).
static void c3_pair(const VkExec *ex, const GfxShader *const sh[3]) {
    static int on = -1;
    if (on < 0) {
        const char *e = cfg_env("REKARINA_C3_PROBE");
        on = e && *e == '1';
    }
    if (!on || !sh[0] || ex->ubo[NVN_STAGE_TS][0].size != 1792) return;
    unsigned long long k[3] = {0};
    for (int j = 0; j < 3; j++)
        if (sh[j])
            for (int i = 0; i < 8; i++) k[j] = k[j] << 8 | gfx_shader_key(sh[j])[i];
    static PlatMutex lock = PLAT_MUTEX_INIT;
    static unsigned long long seen[64][3];
    static int n;
    int fresh = 1;
    plat_mutex_lock(&lock);
    for (int i = 0; i < n; i++)
        if (seen[i][0] == k[0] && seen[i][1] == k[1] && seen[i][2] == k[2]) fresh = 0;
    if (fresh && n < 64) seen[n][0] = k[0], seen[n][1] = k[1], seen[n][2] = k[2], n++;
    else fresh = 0;
    plat_mutex_unlock(&lock);
    if (!fresh) return;
    const p_bind_buf *m = &ex->ubo[NVN_STAGE_MS][0], *f = &ex->ubo[NVN_STAGE_FS][0];
    rt_log("C3PAIR ts %016llx ms %016llx fs %016llx: ms c3 %#llx+%u fs c3 %#llx+%u ts c3 %#llx", k[0], k[1], k[2],
           (unsigned long long)m->addr, (unsigned)m->size, (unsigned long long)f->addr, (unsigned)f->size,
           (unsigned long long)ex->ubo[NVN_STAGE_TS][0].addr);
}

// Contents of B.ds_last: the set's packed descriptors (VkDescSlot), which with its layout determine every write. A draw
// whose allocated set would hold the same reuses the set instead of allocating and writing one (a per-draw
// cost). psig: the same for the last push per set number; a push equal to it under the same layout is not recorded
// again (the descriptors stay bound across pipeline binds of that layout).
#define DS_SIG_BYTES (MAX_DESC * sizeof(VkDescSlot))
static _Thread_local struct { uint32_t n[2], pn[2]; uint8_t sig[2][DS_SIG_BYTES], psig[2][DS_SIG_BYTES]; } DS;

// REKARINA_BIND_STATS counters (bind_stats).
static _Thread_local struct {
    int on;
    uint64_t draws, bind[2], desc[2], push, push_skip, set_new, set_reuse, ac_miss, same_prog, same_all, bind_skip;
} BS = {-1};

// The inputs of the last graphics bind_resources (bind_sig) and what its build counted for the traffic census, which a
// skipped build counts again. RS_BYTES bounds the bound-slot bytes a pipeline reads (RsList): per binding at most one
// c0 storage table, otherwise one bound range or handle per descriptor.
#define RS_BYTES (MAX_BINDINGS * sizeof(((VkExec *)0)->ssbo[0]) + MAX_DESC * sizeof(p_bind_buf))
typedef struct { int cls, use; uint64_t bytes; } RsCount;
static _Thread_local struct {
    int on;                              // REKARINA_BIND_SKIP: 1 skip (default), 2 check, 0 off
    uint32_t hn;                         // words of h the last signature filled; 0: none
    uint64_t h[25];                      // generations, the lookup limit, feedback images, support inputs, base instance
    const VkPipeInfo *info;              // the pipeline whose RsList ranges body holds, as of bind op generation gen
    uint64_t gen;
    uint8_t body[RS_BYTES];
    int rec;                             // a graphics build is running: count_use records, scratch copies mark volatile
    int volatile_;                       // the build copied guest bytes into transient memory: a rebuild differs
    RsCount cnt[2 * VK_MCLS_N], pcnt[2 * VK_MCLS_N];
    int ncnt, pncnt, cnt_over;
    int cmds;                            // check mode: pushes, binds and set writes the build recorded
    uint32_t ckn;                        // check mode: the last build's packed descriptors (bytes in ck)
    uint8_t ck[DS_SIG_BYTES];
} RS = {-1};

// The bound-slot bytes of VkExec a pipeline's descriptors read, as ranges merged where they touch, built once per
// pipeline info: c0's storage table, the uniform and storage ranges of the bound slots and the texture and image
// handles. sup and c0: the support inputs and the base instance count too. p: storage buffers whose address the shader
// loads from a user uniform block; the address read from the block counts too. ok 0: never skipped (too many
// descriptors or such buffers).
#define RS_PTRS 4
typedef struct { uint32_t off, len; } RsRange;
typedef struct { int st; const GfxShaderRes *res; } RsPtr;
typedef struct { uint32_t n, bytes; uint8_t sup, c0, ok, np; RsPtr p[RS_PTRS]; RsRange r[]; } RsList;
static _Thread_local nvn_hmap rs_lists;                // VkPipeInfo pointer -> RsList, until shutdown
static _Thread_local const VkPipeInfo *rs_last;        // the last lookup
static _Thread_local const RsList *rs_last_l;

static _Thread_local uint32_t c0_dim[3], c0_binst;     // the dispatch size and base instance of the draw or dispatch being bound
#ifdef GAME_NS2
static _Thread_local uint32_t c0_mesh_first;           // the first workgroup of the mesh draw being bound (VK_C0_MESH_FIRST)
#endif
static _Thread_local uint64_t bind_gen = 1;            // bumped by every bind op that writes ex->prog, ubo, ssbo, tex or img

static void cb_done(void *arg) {   // completion thread
    CbRes *r = arg;
    VkCtx *c = vk_ctx();
    for (int i = 0; i < r->nwritten; i++)
        if (r->written[i].owned) vk_gpu_written_mirror(r->written[i].addr, r->written[i].size);
        else vk_gpu_written(r->written[i].addr, r->written[i].size);
    for (int i = 0; i < r->npools; i++) {
        vkResetDescriptorPool(c->device, r->pools[i], 0);
        plat_mutex_lock(&spare_lock);
        int kept = nspare_pool < SPARE_POOLS;
        if (kept) spare_pool[nspare_pool++] = r->pools[i];
        plat_mutex_unlock(&spare_lock);
        if (!kept) vkDestroyDescriptorPool(c->device, r->pools[i], NULL);
    }
    for (int i = 0; i < r->nchunks; i++) {
        plat_mutex_lock(&spare_lock);
        int kept = r->chunks[i].size == CHUNK_BYTES && nspare_chunk < SPARE_CHUNKS;
        if (kept) spare_chunk[nspare_chunk++] = r->chunks[i];
        plat_mutex_unlock(&spare_lock);
        if (!kept) vmaDestroyBuffer(c->vma, r->chunks[i].buf, r->chunks[i].alloc);
    }
    free(r->written), free(r->pools), free(r->chunks), free(r);
}

// bind_gen: a chunk of a draw stretch starts from a copy of the walk's state (vk_exec.c par_run), so the bound slots
// this thread last compared (RS.body) are another chunk's, changed by bind ops this thread never ran. Without the bump
// the chunk's first draw took them for current and left them stale, and a later draw whose slots equalled the stale
// ones skipped its build and drew with the first draw's sets: another object's textures and uniforms for that draw.
static void chunk_ring_reset(void);
void vk_exec_draw_new_cb(void) { memset(&B, 0, sizeof B); vk_exec_slot_cache_drop(); bk_drop(); bind_gen++; chunk_ring_reset(); }
void vk_exec_compute_forget(void) { B.pipe[1] = VK_NULL_HANDLE, B.pool_layout[1] = VK_NULL_HANDLE; }

static void dummies_init(void);
static void limits_init(void);
#ifdef GAME_NS2
static VkDescriptorBufferInfo gmem_info(VkExec *ex, int which);
// DEBUG-CSBIND (bind_resources): its counters
static struct { int on; uint64_t n, total, loop, sets, ubo, ssbo, tex, img, push, set_new, t_ubo, t_ssbo, t_tex, t_img, t_wr, n_wr, t_gm[2], n_gm[2], g_sync, g_snap, g_use, g_wb, g_n; } CSB = {.on = -1};
static VkDescriptorBufferInfo gmem_par[2];
#endif
static CbRes *cb_res(VkExec *ex);
static int mesh_emu_ready(void);
void vk_exec_draw_par_prepare(VkExec *ex) {
    cb_res(ex);
    dummies_init();
    limits_init();
    vk_tpool_prepare();
    vk_usnap_par_view();
#ifdef GAME_NS2
    gmem_par[0] = gmem_info(ex, 0), gmem_par[1] = gmem_info(ex, 1);
    mesh_emu_ready();   // the emulated draws' buffer, made here rather than by two chunks at once (vk_exec_par_emu)
#endif
}

void vk_exec_draw_shaders(const GfxShader **vs, const GfxShader **fs) {
    *vs = B.st_valid ? B.st.vs : NULL;
    *fs = B.st_valid ? B.st.fs : NULL;
}

// Marks a dispatch about to be recorded (vk.h vk_pass_mark_begin); the caller ends it after the dispatch.
static VkPassMark *dispatch_mark(VkExec *ex, const GfxShader *cs, uint32_t x, uint32_t y, uint32_t z) {
    VkPassMark *m = vk_pass_mark_begin(ex->cb, VK_MARK_DISPATCH, ex->fence);
    if (!m) return NULL;
    m->step = ex->mark_dispatches++;
    m->w = x, m->h = y, m->d = z, m->draws = 0, m->ncolor = 0;
    m->first[0] = cs, m->first[1] = m->last[0] = m->last[1] = NULL;
    return m;
}

static CbRes *cb_res(VkExec *ex) {
    if (cur && cur_fence == ex->fence) return cur;
    cur = calloc(1, sizeof *cur);
    if (!cur) rt_fatal("vk: out of memory");
    cur_fence = ex->fence;
    memset(&B, 0, sizeof B);
    vk_completion_add(ex->fence, cb_done, cur);
    return cur;
}

static void spares_wait(VkExec *ex, const char *what);
static uint8_t *scratch(VkExec *ex, uint64_t size, VkBuffer *buf, VkDeviceSize *off) {
    CbRes *r = cb_res(ex);
    size = (size + 255) & ~255ull;
    Chunk *c = r->nchunks ? &r->chunks[r->nchunks - 1] : NULL;
    if (!c || c->used + size > c->size) {
        if (r->nchunks == r->cchunks) r->chunks = grow(r->chunks, &r->cchunks, sizeof *r->chunks);
        c = &r->chunks[r->nchunks];
        uint64_t n = size > CHUNK_BYTES ? size : CHUNK_BYTES;
        int reused = 0;
        if (n == CHUNK_BYTES) {
            plat_mutex_lock(&spare_lock);
            if (nspare_chunk) *c = spare_chunk[--nspare_chunk], reused = 1;
            plat_mutex_unlock(&spare_lock);
        }
        if (reused) {
            c->used = 0;
            r->nchunks++;
            *buf = c->buf;
            *off = 0;
            c->used = size;
            return c->map;
        }
        VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = n,
                                 .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                          VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                                          VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT};
#ifdef GAME_NS2
        bi.usage |= VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;   // NVN2 indirect mesh draws read their arguments from here
        if (vk_ctx()->has_buffer_device_address) bi.usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;   // and their counts (chunk_batch_count)
#endif
        // HOST_COHERENT: the CPU fills these chunks and never flushes them. Intel's integrated GPUs (ANV, Meteor Lake)
        // offer host-cached memory only without coherence, which VMA picks for random host access: the GPU then read
        // what an earlier submission left in the chunk (an UpdateUniformBuffer payload of another draw: a lighting
        // shader's step count of 0x3f800000 instead of 128, and a loop of a billion steps).
        VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                                      .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
                                      .requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT};
        VmaAllocationInfo info;
        VkResult res = vmaCreateBuffer(vk_ctx()->vma, &bi, &ai, &c->buf, &c->alloc, &info);
        // refused: memory given back and one more try, then the GPU's earlier work waited for so that its chunks come
        // back as spares (spares_wait); the game ends only when neither gives one
        if (vk_mem_refused(res) && vk_mem_give_back("a transient buffer", n))
            res = vmaCreateBuffer(vk_ctx()->vma, &bi, &ai, &c->buf, &c->alloc, &info);
        if (vk_mem_refused(res)) {
            spares_wait(ex, "a transient buffer");
            if (n == CHUNK_BYTES) {
                plat_mutex_lock(&spare_lock);
                if (nspare_chunk) *c = spare_chunk[--nspare_chunk], reused = 1;
                plat_mutex_unlock(&spare_lock);
            }
            if (reused) {
                r->nchunks++;
                *buf = c->buf;
                *off = 0;
                c->used = size;
                return c->map;
            }
            res = vmaCreateBuffer(vk_ctx()->vma, &bi, &ai, &c->buf, &c->alloc, &info);
        }
        if (res != VK_SUCCESS) rt_fatal("vk: transient buffer of %llu bytes failed (%d)", (unsigned long long)n, (int)res);
        c->map = info.pMappedData, c->size = n, c->used = 0;
        r->nchunks++;
    }
    *buf = c->buf;
    *off = c->used;
    uint8_t *p = c->map + c->used;
    c->used += size;
    return p;
}

static _Thread_local const GfxShader *gl_cur_vs;   // DEBUG-GRASSLOG: the vertex shader of the draw prepare_draw set up last
static void grass_log(VkExec *ex, const char *kind, int count, int inst, int first, int basev, uint64_t ibuf, int isz,
                      uint64_t ind);   // DEBUG-GRASSLOG
#ifdef GAME_NS2   // draws and dispatches under a GPU condition (vk_exec_xfer.c "GPU conditions")
#define GPU_COND_BEGIN(ex) vk_exec_cond_begin(ex)
#define GPU_COND_END(ex) vk_exec_cond_end(ex)
#else
#define GPU_COND_BEGIN(ex) ((void)0)
#define GPU_COND_END(ex) ((void)0)
#endif

void vk_mem_shadow_fadd(uint64_t addr, uint64_t size);   // vk_memory.c

static void note_written(VkExec *ex, uint64_t addr, uint64_t size, int owned, int fadd) {
    CbRes *r = cb_res(ex);
    for (int i = 0; i < r->nwritten; i++)
        if (r->written[i].addr == addr && r->written[i].size == size) {
            r->written[i].owned &= owned;
            return;
        }
    if (r->nwritten == r->cwritten) r->written = grow(r->written, &r->cwritten, sizeof *r->written);
    r->written[r->nwritten++] = (Range){addr, size, owned};
    plat_mutex_lock(&vk_par_lock);   // a chunk of a draw stretch and the replay thread may both note one
    vk_mem_gpu_pending(addr, size);
    if (fadd) vk_mem_shadow_fadd(addr, size);
    plat_mutex_unlock(&vk_par_lock);
}

// ---- stand-ins for what a binding names but the game did not bind (zeros, a 1x1 image, the default sampler)

enum { DV_1D, DV_1D_ARRAY, DV_2D, DV_2D_ARRAY, DV_3D, DV_CUBE, DV_CUBE_ARRAY, DV_2D_MS, DV_2D_MS_ARRAY, DV_COUNT };

static struct {
    int ready;
    VkBuffer zbuf;
    VmaAllocation zalloc;
    VkBufferView zview;
    VkSampler samp, samp_shadow;
    struct { VkImage image; VmaAllocation alloc; VkImageView view, sview; } img[DV_COUNT];
} Z;

static const struct { VkImageType t; VkImageViewType vt; uint32_t layers; VkSampleCountFlagBits s; VkImageCreateFlags f; } dinfo[DV_COUNT] = {
    {VK_IMAGE_TYPE_1D, VK_IMAGE_VIEW_TYPE_1D, 1, VK_SAMPLE_COUNT_1_BIT, 0},
    {VK_IMAGE_TYPE_1D, VK_IMAGE_VIEW_TYPE_1D_ARRAY, 1, VK_SAMPLE_COUNT_1_BIT, 0},
    {VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D, 1, VK_SAMPLE_COUNT_1_BIT, 0},
    {VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D_ARRAY, 1, VK_SAMPLE_COUNT_1_BIT, 0},
    {VK_IMAGE_TYPE_3D, VK_IMAGE_VIEW_TYPE_3D, 1, VK_SAMPLE_COUNT_1_BIT, 0},
    {VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_CUBE, 6, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT},
    {VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_CUBE_ARRAY, 6, VK_SAMPLE_COUNT_1_BIT, VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT},
    {VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D, 1, VK_SAMPLE_COUNT_4_BIT, 0},
    {VK_IMAGE_TYPE_2D, VK_IMAGE_VIEW_TYPE_2D_ARRAY, 1, VK_SAMPLE_COUNT_4_BIT, 0}};

// A 1x1 stand-in image of view type dinfo[i] in `fmt`, moved to GENERAL and filled with `colour` (NULL: zeros) by the
// upload batch (which reaches the queue before the submission that uses it). Before the fill was added a sampler the
// game left empty read whatever the memory held. *sview is the view a storage descriptor takes (a cube becomes a 2D
// array); sampled_only leaves the storage usage out (an sRGB format has none).
static void make_dummy(int i, VkFormat fmt, const float *colour, int sampled_only, VkImage *image, VmaAllocation *alloc,
                       VkImageView *view, VkImageView *sview) {
    VkCtx *c = vk_ctx();
    int ms = dinfo[i].s != VK_SAMPLE_COUNT_1_BIT;
    VkImageCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .flags = dinfo[i].f, .imageType = dinfo[i].t,
                            .format = fmt, .extent = {1, 1, 1}, .mipLevels = 1, .arrayLayers = dinfo[i].layers,
                            .samples = dinfo[i].s, .tiling = VK_IMAGE_TILING_OPTIMAL,
                            .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                                     (ms || sampled_only ? 0 : VK_IMAGE_USAGE_STORAGE_BIT),
                            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
    VmaAllocationCreateInfo ia = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    if (vmaCreateImage(c->vma, &ii, &ia, image, alloc, NULL) != VK_SUCCESS) rt_fatal("vk: stand-in image %d failed", i);
    VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = *image,
                                .viewType = dinfo[i].vt, .format = fmt,
                                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, dinfo[i].layers}};
    if (vkCreateImageView(c->device, &vi, NULL, view) != VK_SUCCESS) rt_fatal("vk: stand-in view failed");
    *sview = *view;
    if (!ms && (dinfo[i].vt == VK_IMAGE_VIEW_TYPE_CUBE || dinfo[i].vt == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY)) {
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        if (vkCreateImageView(c->device, &vi, NULL, sview) != VK_SUCCESS) rt_fatal("vk: stand-in view failed");
    }
    // DEBUG-LIVECHECK: a stand-in made during play (a fill-in colour's, colour_dummy) can get the handle of a view
    // destroyed before; unannounced, the live check took every binding of it for a destroyed view (slot 258, the 4x4
    // fill-in texture of colour 000000ff bound to a sampler of another kind: ec3 and the stress runs, 2026-11-16)
    vk_live_check_born((uint64_t)(uintptr_t)*image);
    vk_live_check_born((uint64_t)(uintptr_t)*view);
    vk_live_check_born((uint64_t)(uintptr_t)*sview);
    VkImageMemoryBarrier2 bar = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                                 .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                 .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                                 .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                                 .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                 .image = *image, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, dinfo[i].layers}};
    VkCommandBuffer cb = vk_upload_begin();
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &bar};
    vkCmdPipelineBarrier2(cb, &di);
    VkClearColorValue cv;
    memset(&cv, 0, sizeof cv);   // all-zero bits are zero for float, signed and unsigned formats alike
    if (colour) memcpy(cv.float32, colour, sizeof cv.float32);
    vkCmdClearColorImage(cb, *image, VK_IMAGE_LAYOUT_GENERAL, &cv, 1, &bar.subresourceRange);
    vk_upload_end();
}

// Storage image stand-ins in the format a shader declares (GfxShaderRes.format: Ryujinx TextureFormat order); Vulkan wants
// the view format to match the declaration. Created on first use.
static const VkFormat tex_format[40] = {
    VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8_UNORM, VK_FORMAT_R8_SNORM, VK_FORMAT_R8_UINT, VK_FORMAT_R8_SINT,
    VK_FORMAT_R16_SFLOAT, VK_FORMAT_R16_UNORM, VK_FORMAT_R16_SNORM, VK_FORMAT_R16_UINT, VK_FORMAT_R16_SINT,
    VK_FORMAT_R32_SFLOAT, VK_FORMAT_R32_UINT, VK_FORMAT_R32_SINT, VK_FORMAT_R8G8_UNORM, VK_FORMAT_R8G8_SNORM,
    VK_FORMAT_R8G8_UINT, VK_FORMAT_R8G8_SINT, VK_FORMAT_R16G16_SFLOAT, VK_FORMAT_R16G16_UNORM, VK_FORMAT_R16G16_SNORM,
    VK_FORMAT_R16G16_UINT, VK_FORMAT_R16G16_SINT, VK_FORMAT_R32G32_SFLOAT, VK_FORMAT_R32G32_UINT, VK_FORMAT_R32G32_SINT,
    VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_SNORM, VK_FORMAT_R8G8B8A8_UINT, VK_FORMAT_R8G8B8A8_SINT,
    VK_FORMAT_R16G16B16A16_SFLOAT, VK_FORMAT_R16G16B16A16_UNORM, VK_FORMAT_R16G16B16A16_SNORM, VK_FORMAT_R16G16B16A16_UINT,
    VK_FORMAT_R16G16B16A16_SINT, VK_FORMAT_R32G32B32A32_SFLOAT, VK_FORMAT_R32G32B32A32_UINT, VK_FORMAT_R32G32B32A32_SINT,
    VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_FORMAT_A2B10G10R10_UINT_PACK32, VK_FORMAT_B10G11R11_UFLOAT_PACK32};
static struct { int used, di; VkFormat fmt; VkImage image; VmaAllocation alloc; VkImageView view, sview; } SD[48];

static VkImageView storage_dummy(int di, int code) {
    VkFormat fmt = code > 0 && code < 40 ? tex_format[code] : VK_FORMAT_R8G8B8A8_UNORM;
    if (fmt == VK_FORMAT_R8G8B8A8_UNORM || dinfo[di].s != VK_SAMPLE_COUNT_1_BIT) return Z.img[di].sview;
    for (int i = 0; i < 48; i++) {
        if (!SD[i].used) {
            SD[i].used = 1, SD[i].di = di, SD[i].fmt = fmt;
            make_dummy(di, fmt, NULL, 0, &SD[i].image, &SD[i].alloc, &SD[i].view, &SD[i].sview);
            return SD[i].sview;
        }
        if (SD[i].di == di && SD[i].fmt == fmt) return SD[i].sview;
    }
    return Z.img[di].sview;
}

// Stand-ins of one colour, for a fill-in texture of the game bound to a sampler its image cannot serve: OoT binds its
// 4x4 white, black and clear 2D textures to the 3D and cube samplers a material leaves empty (the hero's eyes read a
// 3D sampler that way: the light it scales came out as whatever the unfilled stand-in held, and the whites of the
// eyes were cyan). The console's sampler reads the texture it is given, so the stand-in has that texture's colour.
#define COLOUR_DUMMIES 32
static struct { int used, di; VkFormat fmt; uint32_t rgba; VkImage image; VmaAllocation alloc; VkImageView view, sview; } CD[COLOUR_DUMMIES];

static float unorm_linear(uint8_t v, int srgb) {   // the value a clear must name for the image to store byte v
    float x = (float)v / 255.0f;
    return !srgb ? x : x <= 0.04045f ? x / 12.92f : powf((x + 0.055f) / 1.055f, 2.4f);
}

static VkImageView colour_dummy(int di, VkFormat fmt, const uint8_t rgba[4]) {
    uint32_t key;
    memcpy(&key, rgba, 4);
    for (int i = 0; i < COLOUR_DUMMIES; i++) {
        if (!CD[i].used) {
            int srgb = fmt == VK_FORMAT_R8G8B8A8_SRGB;
            float col[4] = {unorm_linear(rgba[0], srgb), unorm_linear(rgba[1], srgb), unorm_linear(rgba[2], srgb),
                            (float)rgba[3] / 255.0f};
            CD[i].used = 1, CD[i].di = di, CD[i].fmt = fmt, CD[i].rgba = key;
            make_dummy(di, fmt, col, 1, &CD[i].image, &CD[i].alloc, &CD[i].view, &CD[i].sview);
            rt_log("vk: a fill-in texture of colour %02x%02x%02x%02x is bound to a sampler of another kind (stand-in %d, format %d)",
                   rgba[0], rgba[1], rgba[2], rgba[3], di, (int)fmt);
            return CD[i].view;
        }
        if (CD[i].di == di && CD[i].fmt == fmt && CD[i].rgba == key) return CD[i].view;
    }
    return Z.img[di].view;
}

static void dummies_init(void) {
    if (Z.ready) return;
    VkCtx *c = vk_ctx();
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = ZERO_BYTES,
                             .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                      VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                                      VK_BUFFER_USAGE_UNIFORM_TEXEL_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_TEXEL_BUFFER_BIT};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                                  .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
                                  .requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT};   // the memset below is not flushed
    VmaAllocationInfo info;
    if (vmaCreateBuffer(c->vma, &bi, &ai, &Z.zbuf, &Z.zalloc, &info) != VK_SUCCESS) rt_fatal("vk: zero buffer failed");
    memset(info.pMappedData, 0, ZERO_BYTES);
    VkBufferViewCreateInfo bv = {.sType = VK_STRUCTURE_TYPE_BUFFER_VIEW_CREATE_INFO, .buffer = Z.zbuf,
                                 .format = VK_FORMAT_R32G32B32A32_SFLOAT, .range = ZERO_BYTES};
    if (vkCreateBufferView(c->device, &bv, NULL, &Z.zview) != VK_SUCCESS) rt_fatal("vk: zero buffer view failed");
    samp_par sp;
    memset(&sp, 0, sizeof sp);
    sp.lod_max = 1000.0f;
    Z.samp = vk_sampler_for(&sp);
    sp.cmp_mode = 1, sp.cmp_func = NVN_DEPTH_FUNC_ALWAYS;
    Z.samp_shadow = vk_sampler_for(&sp);

    for (int i = 0; i < DV_COUNT; i++)
        make_dummy(i, VK_FORMAT_R8G8B8A8_UNORM, NULL, 0, &Z.img[i].image, &Z.img[i].alloc, &Z.img[i].view, &Z.img[i].sview);
    Z.ready = 1;
}

static void twins_release(VkCtx *c);

// Releases the stand-ins and the depth twins. The device must be idle; the game path leaves them to process exit like
// the pipelines.
#ifdef GAME_NS2
static void gmem_shutdown(VkCtx *c);
#endif
void vk_exec_draw_shutdown(void) {
    if (!Z.ready) return;
    VkCtx *c = vk_ctx();
    twins_release(c);
    target_copies_release();
#ifdef GAME_NS2
    gmem_shutdown(c);
#endif
    for (int i = 0; i < DV_COUNT; i++) {
        if (Z.img[i].sview != Z.img[i].view) vkDestroyImageView(c->device, Z.img[i].sview, NULL);
        vkDestroyImageView(c->device, Z.img[i].view, NULL);
        vmaDestroyImage(c->vma, Z.img[i].image, Z.img[i].alloc);
    }
    for (int i = 0; i < 48 && SD[i].used; i++) {
        if (SD[i].sview != SD[i].view) vkDestroyImageView(c->device, SD[i].sview, NULL);
        vkDestroyImageView(c->device, SD[i].view, NULL);
        vmaDestroyImage(c->vma, SD[i].image, SD[i].alloc);
    }
    memset(SD, 0, sizeof SD);
    for (int i = 0; i < COLOUR_DUMMIES && CD[i].used; i++) {
        if (CD[i].sview != CD[i].view) vkDestroyImageView(c->device, CD[i].sview, NULL);
        vkDestroyImageView(c->device, CD[i].view, NULL);
        vmaDestroyImage(c->vma, CD[i].image, CD[i].alloc);
    }
    memset(CD, 0, sizeof CD);
    nvn_hm_clear(&rs_lists, free);
    rs_last = NULL, rs_last_l = NULL;
    for (int i = 0; i < nspare_pool; i++) vkDestroyDescriptorPool(c->device, spare_pool[i], NULL);
    for (int i = 0; i < nspare_chunk; i++) vmaDestroyBuffer(c->vma, spare_chunk[i].buf, spare_chunk[i].alloc);
    nspare_pool = nspare_chunk = 0;
    vk_usnap_shutdown();
    vkDestroyBufferView(c->device, Z.zview, NULL);
    vmaDestroyBuffer(c->vma, Z.zbuf, Z.zalloc);
    memset(&Z, 0, sizeof Z);
}

// ---- resource types

static VkImageViewType res_view_type(uint16_t t) {
    int arr = t & 0x100;
    switch (t & 0xff) {
    case 1: return arr ? VK_IMAGE_VIEW_TYPE_1D_ARRAY : VK_IMAGE_VIEW_TYPE_1D;
    case 4: return VK_IMAGE_VIEW_TYPE_3D;
    case 5: return arr ? VK_IMAGE_VIEW_TYPE_CUBE_ARRAY : VK_IMAGE_VIEW_TYPE_CUBE;
    default: return arr ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    }
}

static int dummy_index(VkImageViewType vt, int ms) {
    switch (vt) {
    case VK_IMAGE_VIEW_TYPE_1D: return DV_1D;
    case VK_IMAGE_VIEW_TYPE_1D_ARRAY: return DV_1D_ARRAY;
    case VK_IMAGE_VIEW_TYPE_3D: return DV_3D;
    case VK_IMAGE_VIEW_TYPE_CUBE: return DV_CUBE;
    case VK_IMAGE_VIEW_TYPE_CUBE_ARRAY: return DV_CUBE_ARRAY;
    case VK_IMAGE_VIEW_TYPE_2D_ARRAY: return ms ? DV_2D_MS_ARRAY : DV_2D_ARRAY;
    default: return ms ? DV_2D_MS : DV_2D;
    }
}

// GFX_TEX_* of a bound texture slot (the translator's tex_type / img_type answers).
static int gfx_type_of(const VkTexImage *img, const view_t *v, int hv) {
    if (hv && v->set_target) return vk_pipeline_tex_type(v->target);
    int ms = img->samples > 1;
    switch (img->view_type) {
    case VK_IMAGE_VIEW_TYPE_1D: return GFX_TEX_1D;
    case VK_IMAGE_VIEW_TYPE_1D_ARRAY: return GFX_TEX_1D_ARRAY;
    case VK_IMAGE_VIEW_TYPE_2D_ARRAY: return ms ? GFX_TEX_2D_MS_ARRAY : GFX_TEX_2D_ARRAY;
    case VK_IMAGE_VIEW_TYPE_3D: return GFX_TEX_3D;
    case VK_IMAGE_VIEW_TYPE_CUBE: return GFX_TEX_CUBE;
    case VK_IMAGE_VIEW_TYPE_CUBE_ARRAY: return GFX_TEX_CUBE_ARRAY;
    default: return ms ? GFX_TEX_2D_MS : GFX_TEX_2D;
    }
}

static VkComponentSwizzle swz_of(uint8_t s) {
    switch (s) {
    case NVN_TEXTURE_SWIZZLE_ZERO: return VK_COMPONENT_SWIZZLE_ZERO;
    case NVN_TEXTURE_SWIZZLE_ONE: return VK_COMPONENT_SWIZZLE_ONE;
    case NVN_TEXTURE_SWIZZLE_R: return VK_COMPONENT_SWIZZLE_R;
    case NVN_TEXTURE_SWIZZLE_G: return VK_COMPONENT_SWIZZLE_G;
    case NVN_TEXTURE_SWIZZLE_B: return VK_COMPONENT_SWIZZLE_B;
    default: return VK_COMPONENT_SWIZZLE_A;
    }
}

// A view in STENCIL mode samples the stencil plane (TextureViewSetDepthStencilMode); otherwise depth wins. The
// translator declares every sampled image float and the shader takes the raw bits, as for integer formats (nxnative
// nvn_mtl.m).
VkImageAspectFlags vk_exec_view_aspect(const VkTexImage *img, const view_t *v, int hv) {
    if (hv && v->set_dsmode && v->dsmode == NVN_TEXTURE_DEPTH_STENCIL_MODE_STENCIL && (img->aspect & VK_IMAGE_ASPECT_STENCIL_BIT))
        return VK_IMAGE_ASPECT_STENCIL_BIT;
    return img->aspect & VK_IMAGE_ASPECT_DEPTH_BIT     ? VK_IMAGE_ASPECT_DEPTH_BIT
           : img->aspect & VK_IMAGE_ASPECT_STENCIL_BIT ? VK_IMAGE_ASPECT_STENCIL_BIT
                                                       : VK_IMAGE_ASPECT_COLOR_BIT;
}

// Image views of registered textures, kept for their image's lifetime: made per command buffer they were created again
// every frame (vkCreateImageView took about 8% of the fight replay on the 7900X). Used under the texture lock, as
// vk_exec_image_gone is (destroy_tex), which hands the views of a destroyed image to the deferred release with it.
typedef struct ViewNode { struct ViewNode *next; ViewKey k; VkImageView view; } ViewNode;
// DEBUG-LASTVIEW: the sampled view being created or created last (the profiler's hang watch logs it: a process that
// stopped inside vkCreateImageView says for which image)
static struct { VkImageViewCreateInfo ci; VkTexImage img; volatile int in_call; } last_view;
void vk_exec_last_view_log(void) {
    const VkImageViewCreateInfo *c = &last_view.ci;
    const VkTexImage *m = &last_view.img;
    rt_log("vk_exec: the last sampled view (%s): image %#llx addr %#llx %ux%ux%u, %u levels, %u layers, %u samples, format %d, "
           "usage %#x, gone %d; view type %d format %d aspect %#x levels %u+%u layers %u+%u",
           last_view.in_call ? "vkCreateImageView has not returned" : "created", (unsigned long long)(uintptr_t)m->image,
           (unsigned long long)m->addr, m->width, m->height, m->depth, m->levels, m->layers, m->samples, (int)m->format,
           (unsigned)m->usage, (int)m->gone, (int)c->viewType, (int)c->format, (unsigned)c->subresourceRange.aspectMask,
           c->subresourceRange.baseMipLevel, c->subresourceRange.levelCount, c->subresourceRange.baseArrayLayer,
           c->subresourceRange.layerCount);
}
static nvn_hmap view_of;                 // ViewKey -> VkImageView
static nvn_hmap views_by_image;          // VkImage -> its first ViewNode
// DEBUG-VIEWWATCH: REKARINA_VIEWWATCH=<hex addr>: the sampled views made for images of the texture at that address, and
// their purges (a stale view the live check found handed out for a 4x4 texture, 2026-11-16)
static uint64_t vw_addr = 1;
static VkImage vw_img[64];
static int vw_n;

#ifdef GAME_NS2
// Bytes of one texel of the uncompressed formats NVN2 views reinterpret between; 0 for any other format.
static uint32_t texel_bytes(VkFormat f) {
    switch (f) {
    case VK_FORMAT_R8_UNORM: case VK_FORMAT_R8_SNORM: case VK_FORMAT_R8_UINT: case VK_FORMAT_R8_SINT: return 1;
    case VK_FORMAT_R8G8_UNORM: case VK_FORMAT_R8G8_SNORM: case VK_FORMAT_R8G8_UINT: case VK_FORMAT_R8G8_SINT:
    case VK_FORMAT_R16_UNORM: case VK_FORMAT_R16_SNORM: case VK_FORMAT_R16_UINT: case VK_FORMAT_R16_SINT:
    case VK_FORMAT_R16_SFLOAT: return 2;
    case VK_FORMAT_R8G8B8A8_UNORM: case VK_FORMAT_R8G8B8A8_SNORM: case VK_FORMAT_R8G8B8A8_UINT:
    case VK_FORMAT_R8G8B8A8_SINT: case VK_FORMAT_R8G8B8A8_SRGB: case VK_FORMAT_B8G8R8A8_UNORM: case VK_FORMAT_B8G8R8A8_SRGB:
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32: case VK_FORMAT_A2B10G10R10_UINT_PACK32:
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32: case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32:
    case VK_FORMAT_R16G16_UNORM: case VK_FORMAT_R16G16_SNORM: case VK_FORMAT_R16G16_UINT: case VK_FORMAT_R16G16_SINT:
    case VK_FORMAT_R16G16_SFLOAT: case VK_FORMAT_R32_UINT: case VK_FORMAT_R32_SINT: case VK_FORMAT_R32_SFLOAT: return 4;
    case VK_FORMAT_R16G16B16A16_UNORM: case VK_FORMAT_R16G16B16A16_SNORM: case VK_FORMAT_R16G16B16A16_UINT:
    case VK_FORMAT_R16G16B16A16_SINT: case VK_FORMAT_R16G16B16A16_SFLOAT: case VK_FORMAT_R32G32_UINT:
    case VK_FORMAT_R32G32_SINT: case VK_FORMAT_R32G32_SFLOAT: return 8;
    case VK_FORMAT_R32G32B32A32_UINT: case VK_FORMAT_R32G32B32A32_SINT: case VK_FORMAT_R32G32B32A32_SFLOAT: return 16;
    default: return 0;
    }
}

// The format of an NVN2 texture view that reinterprets its texture's texels (nvnTextureViewSetFormat): OoT's 3D frame
// packs RGB9E5 words into r11g11b10f and rgba8 images through R32UI image views, and samples them back through
// RGB9E5 views. Used when the view format maps directly to a Vulkan format with the image's texel size and the GPU can
// sample it (sampled) or store to it (storage); the image is MUTABLE_FORMAT (vk_texture.c). 0: the image's format.
static VkFormat reinterpret_format(const VkTexImage *img, const view_t *v, int hv, int storage) {
    TexVkFormat b;
    if (!hv || !v->set_format || img->block_views || img->aspect != VK_IMAGE_ASPECT_COLOR_BIT ||
        !tex_vk_format(v->format, &b) || b.vk != b.ideal || b.depth || b.stencil || b.vk == img->format)
        return VK_FORMAT_UNDEFINED;   // depth images are not MUTABLE_FORMAT
    uint32_t n = texel_bytes(b.vk);
    if (!n || n != texel_bytes(img->format)) return VK_FORMAT_UNDEFINED;
    VkFormatProperties fp;
    vkGetPhysicalDeviceFormatProperties(vk_ctx()->phys, b.vk, &fp);
    VkFormatFeatureFlags need = storage ? VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT : VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
    if (!(fp.optimalTilingFeatures & need)) return VK_FORMAT_UNDEFINED;
    return b.vk;
}
#endif

void vk_watchin_draw(VkExec *ex, const GfxShader *vs, const GfxShader *fs);
// DEBUG-WATCHIN: REKARINA_WATCHIN=<fragment shader input id, 16 hex>:<from>-<to> (with REKARINA_PAR_CHUNKS=0, so that
// a pass ends after its draws): the small textures (at most 64K texels a layer) that draws of that shader sample in
// those frames are copied whole (level 0, layer 0) at the pass's end into a host ring, and each is logged 6 presents
// later: "WATCHIN <frame> slot <s> <addr> s<serial> <w>x<h> vkfmt <f> sum <32-bit words> nonzero <texels> mean <v>",
// mean being the decoded average of the colour channels for float and unorm formats. For the inputs of OoT's water.
#define WIN_MAX 24
#define WIN_SLOT (4u << 20)
#define WIN_RING 96
typedef struct { uint64_t frame, addr; VkImage image; VkFormat fmt; uint32_t w, h, d, slot, serial, tb, x0, y0, rw, rh; } WinImg;
static WinImg win_pend[WIN_MAX], win_meta[WIN_RING];
static int win_npend, win_on = -1;
static uint64_t win_head, win_done;
static VkBuffer win_buf;
static VmaAllocation win_alloc;
static uint8_t *win_map;
static uint8_t win_fs[8];
static unsigned long long win_lo, win_hi;
static PlatMutex win_lock = PLAT_MUTEX_INIT;
static int watchin_on(void) {
    if (__builtin_expect(win_on >= 0, 1)) return win_on;
    win_on = 0;
#ifdef GAME_NS2
    const char *e = cfg_get("REKARINA_WATCHIN");
    char id[17];
    if (e && sscanf(e, "%16[0-9a-fA-F]:%llu-%llu", id, &win_lo, &win_hi) == 3 && strlen(id) == 16) {
        for (int i = 0; i < 8; i++) { unsigned v; sscanf(id + 2 * i, "%2x", &v); win_fs[i] = (uint8_t)v; }
        VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = (VkDeviceSize)WIN_RING * WIN_SLOT,
                                 .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT};
        VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO,
                                      .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT};
        VmaAllocationInfo info;
        if (vmaCreateBuffer(vk_ctx()->vma, &bi, &ai, &win_buf, &win_alloc, &info) == VK_SUCCESS && info.pMappedData)
            win_map = info.pMappedData, win_on = 1;
        rt_log("vk: WATCHIN %s for fs %s, frames %llu-%llu", win_on ? "on" : "off (no buffer)", id, win_lo, win_hi);
    }
#endif
    return win_on;
}
// DEBUG-WATCHBUF: with REKARINA_WATCHIN, REKARINA_WATCHBUF=<file> also writes, at the first draw of that shader in each
// frame, the bytes of every uniform and storage buffer its fragment stage binds as guest memory holds them when the draw
// is recorded (CPU-visible pools only, at most 64 KiB each): records of frame (8), kind (1: 0 uniform, 1 storage),
// slot (1), address (8), size (4), then the bytes.
// The same storage ranges as the GPU reads them: copied at the pass's end from the buffer a span picks (the VRAM mirror
// where the pool has one) into a host ring, written to the file as kind 2 when logged (vk_watchin_log).
#define WB_RING 256
#define WB_SLOT 65536u
static FILE *wb_out;
static struct { uint64_t frame, addr; uint32_t n; uint8_t slot; } wb_pend[16], wb_meta[WB_RING];
static int wb_npend;
static uint64_t wb_head, wb_done;
static VkBuffer wb_buf;
static VmaAllocation wb_alloc;
static uint8_t *wb_map;
static void watchbuf_draw(VkExec *ex, unsigned long long f) {
    static FILE *out;
    static int on = -1;
    static unsigned long long last;
    if (on < 0) {
        const char *p = cfg_get("REKARINA_WATCHBUF");
        on = p && *p && (out = fopen(p, "wb")) != NULL;
        wb_out = out;
        if (on) {
            VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = (VkDeviceSize)WB_RING * WB_SLOT,
                                     .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT};
            VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO,
                                          .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT};
            VmaAllocationInfo info;
            if (vmaCreateBuffer(vk_ctx()->vma, &bi, &ai, &wb_buf, &wb_alloc, &info) == VK_SUCCESS) wb_map = info.pMappedData;
        }
    }
    if (!on || f == last) return;
    last = f;
    for (int kind = 0; kind < 2; kind++)
        for (int q = 0; q < (kind ? 16 : 18); q++) {
            const p_bind_buf *b = kind ? &ex->ssbo[NVN_STAGE_FS][q] : &ex->ubo[NVN_STAGE_FS][q];
            if (!b->addr || !b->size || b->addr < 0x10000 || b->addr >= 0x8000000000ull) continue;
            uint32_t n = b->size > 65536 ? 65536u : (uint32_t)b->size;
            uint8_t hdr[22];
            uint64_t fr = f, a = b->addr;
            memcpy(hdr, &fr, 8), hdr[8] = (uint8_t)kind, hdr[9] = (uint8_t)q, memcpy(hdr + 10, &a, 8), memcpy(hdr + 18, &n, 4);
            fwrite(hdr, 1, sizeof hdr, out);
            fwrite((const void *)(uintptr_t)b->addr, 1, n, out);
            if (kind && wb_map && wb_npend < 16)
                wb_pend[wb_npend].frame = f, wb_pend[wb_npend].addr = b->addr, wb_pend[wb_npend].n = n,
                wb_pend[wb_npend++].slot = (uint8_t)q;
        }
    fflush(out);
}

void vk_watchin_draw(VkExec *ex, const GfxShader *vs, const GfxShader *fs) {   // a draw, before it is recorded
    if (!watchin_on() || !fs) return;
#ifdef GAME_NS2
    unsigned long long f = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    if (f < win_lo || f > win_hi || rk_neq(gfx_shader_input_id(fs), win_fs, 8)) return;
    watchbuf_draw(ex, f);
    for (int st = 0; st < 2; st++) {   // the vertex stage's textures (logged as slot 100 + n, whole) and the fragment stage's
    const GfxShader *sh = st ? fs : vs;
    if (!sh) continue;
    const GfxShaderRes *res;
    int nres = gfx_shader_resources(sh, GFX_RES_TEX, &res);
    for (int r = 0; r < nres; r++) {
        if (res[r].slot < 0 || res[r].slot >= 128) continue;
        uint64_t h = ex->tex[st ? NVN_STAGE_FS : NVN_STAGE_VS][res[r].slot];
        int hit = 0;
        const VkTexImage *img = h ? vk_texture_by_id_fast((int)(h & 0xfffff), NULL, NULL, &hit) : NULL;
        if (!img || !hit || !img->image || img->aspect != VK_IMAGE_ASPECT_COLOR_BIT) continue;
        if (img->type != VK_IMAGE_TYPE_2D && img->type != VK_IMAGE_TYPE_3D) continue;
        uint32_t tb = texel_bytes(img->format), dd = img->type == VK_IMAGE_TYPE_3D ? img->depth : 1;
        // the water's part of the screen in the pond test (scratch/o/wsteps.py: x 0-42 %, y 65-93 % of the picture);
        // textures not aligned with the screen get the same part of themselves
        uint32_t x0 = 0, y0 = (uint32_t)(img->height * 0.65), rw = (uint32_t)(img->width * 0.42), rh = (uint32_t)(img->height * 0.28);
        if (!st) x0 = y0 = 0, rw = img->width, rh = img->height;
        if (!rw) rw = 1;
        if (!rh) rh = 1;
        if (!tb || (uint64_t)rw * rh * dd * tb > WIN_SLOT) continue;
        int seen = 0;
        for (int i = 0; i < win_npend; i++) seen |= win_pend[i].image == img->image;
        if (seen || win_npend == WIN_MAX) continue;
        win_pend[win_npend++] = (WinImg){f, img->addr, img->image, img->format, img->width, img->height, dd,
                                         (uint32_t)res[r].slot + (st ? 0u : 100u), img->serial, tb, x0, y0, rw, rh};
    }
    }
#endif
}
void vk_watchin_pass_end(VkExec *ex) {   // vk_exec.c vk_exec_pass_end, outside the pass
    if (wb_npend) {
        VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                               .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT, .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                               .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT};
        VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
        vkCmdPipelineBarrier2(ex->cb, &di);
        for (int i = 0; i < wb_npend; i++) {
            VkMemSpan sp;
            if (!vk_mem_resolve(wb_pend[i].addr, 1, &sp)) continue;
            VK_MEM_PICK(sp);
            uint64_t n = wb_pend[i].n < sp.avail ? wb_pend[i].n : sp.avail;
            plat_mutex_lock(&win_lock);
            if (wb_head - wb_done >= WB_RING) { plat_mutex_unlock(&win_lock); break; }
            uint64_t sl = wb_head++ % WB_RING;
            wb_meta[sl] = wb_pend[i];
            wb_meta[sl].n = (uint32_t)n;
            plat_mutex_unlock(&win_lock);
            VkBufferCopy c = {sp.offset, sl * WB_SLOT, n};
            vkCmdCopyBuffer(ex->cb, sp.buffer, wb_buf, 1, &c);
            ex->recorded++;
        }
        wb_npend = 0;
    }
    if (!win_npend) return;
    VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT, .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                           .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(ex->cb, &di);
    for (int i = 0; i < win_npend; i++) {
        plat_mutex_lock(&win_lock);
        if (win_head - win_done >= WIN_RING) { plat_mutex_unlock(&win_lock); break; }
        uint64_t s = win_head++ % WIN_RING;
        win_meta[s] = win_pend[i];
        plat_mutex_unlock(&win_lock);
        VkBufferImageCopy r = {.bufferOffset = s * WIN_SLOT, .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                               .imageOffset = {(int32_t)win_pend[i].x0, (int32_t)win_pend[i].y0, 0},
                               .imageExtent = {win_pend[i].rw, win_pend[i].rh, win_pend[i].d}};
        vkCmdCopyImageToBuffer(ex->cb, win_pend[i].image, VK_IMAGE_LAYOUT_GENERAL, win_buf, 1, &r);
        ex->recorded++;
    }
    win_npend = 0;
}
static float win_half(uint16_t h) {
    uint32_t e = h >> 10 & 31, m = h & 1023;
    float v = !e ? ldexpf((float)m / 1024.0f, -14) : e == 31 ? 0.0f : ldexpf(1.0f + (float)m / 1024.0f, (int)e - 15);
    return h & 0x8000 ? -v : v;
}
static float win_f11(uint32_t v, int mb) {
    uint32_t e = v >> mb, m = v & ((1u << mb) - 1);
    if (!e) return ldexpf((float)m / (float)(1u << mb), -14);
    return e == 31 ? 0.0f : ldexpf(1.0f + (float)m / (float)(1u << mb), (int)e - 15);
}
void vk_watchin_log(uint64_t frame) {   // a present
    if (win_on <= 0) return;
    plat_mutex_lock(&win_lock);
    if (wb_map && wb_out) {
        vmaInvalidateAllocation(vk_ctx()->vma, wb_alloc, 0, VK_WHOLE_SIZE);
        while (wb_done < wb_head && wb_meta[wb_done % WB_RING].frame + 6 <= frame) {
            uint64_t sl = wb_done++ % WB_RING;
            uint8_t hdr[22];
            memcpy(hdr, &wb_meta[sl].frame, 8), hdr[8] = 2, hdr[9] = wb_meta[sl].slot, memcpy(hdr + 10, &wb_meta[sl].addr, 8);
            memcpy(hdr + 18, &wb_meta[sl].n, 4);
            fwrite(hdr, 1, sizeof hdr, wb_out);
            fwrite(wb_map + sl * WB_SLOT, 1, wb_meta[sl].n, wb_out);
        }
        fflush(wb_out);
    }
    vmaInvalidateAllocation(vk_ctx()->vma, win_alloc, 0, VK_WHOLE_SIZE);
    while (win_done < win_head && win_meta[win_done % WIN_RING].frame + 6 <= frame) {
        uint64_t s = win_done++ % WIN_RING;
        const WinImg *m = &win_meta[s];
        const uint8_t *p = win_map + s * WIN_SLOT;
        uint64_t n = (uint64_t)m->rw * m->rh * m->d, sum = 0, nz = 0, step = n > 65536 ? n / 65536 : 1, seen = 0;
        double acc = 0;
        int dec = 1;
        for (uint64_t t = 0; t < n; t += step, seen++) {   // at most 64K texels, evenly spread: the present thread's time
            const uint8_t *q = p + t * m->tb;
            int any = 0;
            for (uint32_t b = 0; b + 4 <= m->tb; b += 4) { uint32_t w; memcpy(&w, q + b, 4); sum += w; any |= w != 0; }
            if (m->tb < 4) { uint32_t w = 0; memcpy(&w, q, m->tb); sum += w; any |= w != 0; }
            nz += any;
            switch (m->fmt) {
            case VK_FORMAT_B10G11R11_UFLOAT_PACK32: { uint32_t w; memcpy(&w, q, 4);
                acc += (win_f11(w & 0x7ff, 6) + win_f11(w >> 11 & 0x7ff, 6) + win_f11(w >> 22, 5)) / 3; break; }
            case VK_FORMAT_R16G16B16A16_SFLOAT: { uint16_t h[4]; memcpy(h, q, 8); acc += (win_half(h[0]) + win_half(h[1]) + win_half(h[2])) / 3; break; }
            case VK_FORMAT_R16G16_SFLOAT: { uint16_t h[2]; memcpy(h, q, 4); acc += (win_half(h[0]) + win_half(h[1])) / 2; break; }
            case VK_FORMAT_R16_SFLOAT: { uint16_t h; memcpy(&h, q, 2); acc += win_half(h); break; }
            case VK_FORMAT_R32_SFLOAT: case VK_FORMAT_R32G32_SFLOAT: { float v; memcpy(&v, q, 4); acc += v; break; }
            case VK_FORMAT_R32G32B32A32_SFLOAT: { float v[3]; memcpy(v, q, 12); acc += (v[0] + v[1] + v[2]) / 3; break; }
            case VK_FORMAT_R8G8B8A8_UNORM: case VK_FORMAT_R8G8B8A8_SRGB: case VK_FORMAT_B8G8R8A8_UNORM: case VK_FORMAT_B8G8R8A8_SRGB:
                acc += (q[0] + q[1] + q[2]) / 765.0; break;
            case VK_FORMAT_R8_UNORM: acc += q[0] / 255.0; break;
            case VK_FORMAT_R8G8_UNORM: acc += (q[0] + q[1]) / 510.0; break;
            default: dec = 0; break;
            }
        }
        rt_log("WATCHIN %llu slot %u %#llx s%u %ux%ux%u vkfmt %d sum %llu nonzero %llu mean %.6f", (unsigned long long)m->frame,
               m->slot, (unsigned long long)m->addr, m->serial, m->w, m->h, m->d, (int)m->fmt, (unsigned long long)sum,
               (unsigned long long)nz, dec && seen ? acc / (double)seen : -1.0);
    }
    plat_mutex_unlock(&win_lock);
}

// The view cache's key of a sampled or storage view of img for a shader resource of type `rtype`, and the create info
// of that view (ci->pNext points at *use when the view needs a usage of its own). 0: the image cannot serve it. Touches
// no table: get_view and the views made ahead (vk_exec_views_ahead) share it.
static int sampled_view_setup(const VkTexImage *img, const view_t *v, int hv, uint16_t rtype, int storage, ViewKey *kout,
                              VkImageViewCreateInfo *ciout, VkImageViewUsageCreateInfo *useout) {
    VkImageViewType vt = res_view_type(rtype);
    int ms = (rtype & 0x200) != 0;
    if ((img->samples > 1) != ms || (storage && ms)) return 0;
    if (storage && !(img->usage & VK_IMAGE_USAGE_STORAGE_BIT)) return 0;
    int cube = vt == VK_IMAGE_VIEW_TYPE_CUBE || vt == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
    int ok = 0;
    switch (vt) {
    case VK_IMAGE_VIEW_TYPE_1D:
    case VK_IMAGE_VIEW_TYPE_1D_ARRAY: ok = img->type == VK_IMAGE_TYPE_1D; break;
    case VK_IMAGE_VIEW_TYPE_3D: ok = img->type == VK_IMAGE_TYPE_3D; break;
    case VK_IMAGE_VIEW_TYPE_CUBE:
    case VK_IMAGE_VIEW_TYPE_CUBE_ARRAY:
        ok = img->type == VK_IMAGE_TYPE_2D && (img->view_type == VK_IMAGE_VIEW_TYPE_CUBE || img->view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY ||
                                               img->cube_ok);   // a 2D array of whole cubes (vk_texture.c tex_plan)
        break;
    default: ok = img->type == VK_IMAGE_TYPE_2D; break;
    }
    if (!ok) return 0;
    uint32_t l0 = hv && v->set_levels ? v->base_level : 0;
    if (l0 >= img->levels) return 0;
    uint32_t nl = hv && v->set_levels && v->nlevels ? v->nlevels : img->levels - l0;
    if (l0 + nl > img->levels) nl = img->levels - l0;
    if (storage) nl = 1;
    uint32_t y0 = 0, ny = 1;
    if (vt != VK_IMAGE_VIEW_TYPE_3D) {
        y0 = hv && v->set_layers ? v->min_layer : 0;
        if (y0 >= img->layers) return 0;
        uint32_t rest = hv && v->set_layers && v->nlayers ? v->nlayers : img->layers - y0;
        if (y0 + rest > img->layers) rest = img->layers - y0;
        if (vt == VK_IMAGE_VIEW_TYPE_1D || vt == VK_IMAGE_VIEW_TYPE_2D) ny = 1;
        else if (vt == VK_IMAGE_VIEW_TYPE_CUBE) ny = 6;
        else if (vt == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY) ny = rest / 6 * 6;
        else ny = rest;
        if (!ny || y0 + ny > img->layers) return 0;
    }
    if (storage && cube) vt = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    uint32_t aspect = vk_exec_view_aspect(img, v, hv);
    uint8_t sw[4] = {NVN_TEXTURE_SWIZZLE_R, NVN_TEXTURE_SWIZZLE_G, NVN_TEXTURE_SWIZZLE_B, NVN_TEXTURE_SWIZZLE_A};
    if (!storage) {   // MNG nvn_mtl.m tex_swizzle_sel: view selectors replace the texture's, then the format remap
        memcpy(sw, hv && v->set_swizzle ? v->swz : img->swz, 4);
        if (img->alpha_one || img->chan[0])
            for (int i = 0; i < 4; i++) {
                if (img->alpha_one && sw[i] == NVN_TEXTURE_SWIZZLE_A) sw[i] = NVN_TEXTURE_SWIZZLE_ONE;
                else if (img->chan[0] && sw[i] >= NVN_TEXTURE_SWIZZLE_R && sw[i] <= NVN_TEXTURE_SWIZZLE_A)
                    sw[i] = img->chan[sw[i] - NVN_TEXTURE_SWIZZLE_R];
            }
    }
    uint32_t swz = (uint32_t)sw[0] | (uint32_t)sw[1] << 8 | (uint32_t)sw[2] << 16 | (uint32_t)sw[3] << 24;
#ifdef GAME_NS2
    // NVN2 colour images have storage usage (vk_texture.c): a storage view of an sRGB one is its UNORM format, which the
    // image slot's own view names too (OoT's movie composition writes its sRGB output through a 0x25 view). A view
    // format of the same texel size replaces the image's (reinterpret_format).
    VkFormat rf = reinterpret_format(img, v, hv, storage);
    VkFormat vf = rf ? rf : storage ? vk_storage_format(img->format) : img->format;
    *kout = (ViewKey){img->image, vf, vt, aspect, l0, nl, y0, ny, swz, img->serial, storage != 0};
#else
    *kout = (ViewKey){img->image, img->format, vt, aspect, l0, nl, y0, ny, swz, img->serial, storage != 0};
#endif
    VkImageViewCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = img->image, .viewType = vt,
                                .format = img->format,
                                .components = {swz_of(sw[0]), swz_of(sw[1]), swz_of(sw[2]), swz_of(sw[3])},
                                .subresourceRange = {aspect, l0, nl, y0, ny}};
    *useout = (VkImageViewUsageCreateInfo){.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
                                           .usage = VK_IMAGE_USAGE_SAMPLED_BIT};
    if (img->block_views) ci.pNext = useout;   // the image's COLOR_ATTACHMENT usage is its block views' (vk_texture.c)
#ifdef GAME_NS2
    ci.format = vf;
    if (!storage && (img->usage & VK_IMAGE_USAGE_STORAGE_BIT) && vk_storage_format(vf) != vf) {
        useout->usage = VK_IMAGE_USAGE_SAMPLED_BIT | (img->usage & VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT);
        ci.pNext = useout;   // an sRGB view has no storage usage to inherit
    }
    if (rf) {   // a reinterpreting view has only the usage it is made for: RGB9E5 is no attachment or storage format
        useout->usage = storage ? VK_IMAGE_USAGE_STORAGE_BIT
                                : VK_IMAGE_USAGE_SAMPLED_BIT | (img->usage & VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT);
        ci.pNext = useout;
    }
#endif
    *ciout = ci;
    return 1;
}

// Views the replay thread created (vkCreateImageView in get_view and vk_exec_target_view), views taken from those made
// ahead with their image (vk_exec_views_adopt) and made-ahead views no lookup would have named (dropped): the counters of
// REKARINA_VIEWS_AHEAD, logged with the made-ahead images (vk_texture.c).
static volatile int64_t n_views_replay, n_views_adopted, n_views_dropped;
void vk_exec_views_stats(int64_t *replay, int64_t *adopted, int64_t *dropped) {
    *replay = __atomic_exchange_n(&n_views_replay, 0, __ATOMIC_RELAXED);
    *adopted = __atomic_exchange_n(&n_views_adopted, 0, __ATOMIC_RELAXED);
    *dropped = __atomic_exchange_n(&n_views_dropped, 0, __ATOMIC_RELAXED);
}

// DEBUG-VIEWFMT: REKARINA_VIEW_FORMATS=1: every pair of an image's format and another a view of it has, once, of the images
// that are render targets: which reinterpretations a list of view formats at the image's creation would have to name.
static void view_formats_note(const VkTexImage *img, const ViewKey *k) {
    static int on = -1;
    static struct { uint32_t f, v, how; } seen[128];
    static int n;
    if (on < 0) on = rt_knob("VIEW_FORMATS", "0") != 0;
    if (!on || !(img->usage & VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) return;
    const uint32_t how = (k->swz >= 0xfffffffeu ? 1u : k->storage ? 2u : 0u) | ((uint64_t)img->width * img->height > 512 * 512 ? 4u : 0u);
    for (int i = 0; i < n; i++)
        if (seen[i].f == (uint32_t)img->format && seen[i].v == (uint32_t)k->format && seen[i].how == how) return;
    if (n == 128) return;
    seen[n].f = (uint32_t)img->format, seen[n].v = (uint32_t)k->format, seen[n++].how = how;
    rt_log("VIEWFMT image %d view %d %s %s%s %ux%ux%u levels %u layers %u addr %#llx", (int)img->format, (int)k->format,
           how & 1 ? "target" : how & 2 ? "storage" : "sampled", how & 4 ? "large" : "small", k->format == img->format ? "" : " OTHER",
           img->width, img->height, img->depth, img->levels, img->layers, (unsigned long long)img->addr);
}
static void view_cache_put(const VkTexImage *img, const ViewKey *k, VkImageView view) {   // texture lock held
    view_formats_note(img, k);
    if (__builtin_expect(img->listed, 0)) vk_texture_listed_view(img, k->format);
    if (!view_of.klen) nvn_hm_init(&view_of, sizeof(ViewKey)), nvn_hm_init(&views_by_image, sizeof(VkImage));
    ViewNode *n = malloc(sizeof *n);
    if (!n) rt_fatal("vk: out of memory");
    *n = (ViewNode){nvn_hm_get(&views_by_image, &img->image), *k, view};
    nvn_hm_put(&views_by_image, &img->image, n);
    nvn_hm_put(&view_of, k, (void *)view);
}

// An image view of a registered texture for a shader resource of type `rtype` (GfxShaderRes.type); VK_NULL_HANDLE when
// the image cannot serve it (the caller binds a stand-in). Texture lock held.
static VkImageView get_view(VkExec *ex, const VkTexImage *img, const view_t *v, int hv, uint16_t rtype, int storage) {
    (void)ex;
    ViewKey k;
    VkImageViewCreateInfo ci;
    VkImageViewUsageCreateInfo use;
    if (!sampled_view_setup(img, v, hv, rtype, storage, &k, &ci, &use)) return VK_NULL_HANDLE;
    if (!view_of.klen) nvn_hm_init(&view_of, sizeof(ViewKey)), nvn_hm_init(&views_by_image, sizeof(VkImage));
    if (__builtin_expect(vw_addr == 1, 0)) { const char *e = cfg_get("REKARINA_VIEWWATCH"); vw_addr = e && *e ? strtoull(e, NULL, 16) : 0; }
    if (__builtin_expect(vk_live_check_on(), 0) && !img->gone)   // DEBUG-LIVECHECK: a live record's image
        vk_live_check_use((uint64_t)(uintptr_t)img->image, "a sampled view's image", img->addr);
    if (__builtin_expect(vk_live_check_on(), 0)) {   // DEBUG-VIEWLOCK: the cache's tables are the texture lock's
        int vk_texture_lock_held(void);
        static volatile int32_t n_unlocked;
        if (!vk_texture_lock_held() && plat_inc32(&n_unlocked) <= 8)
            rt_log("LIVE CHECK: the view cache is used without the texture lock (caller %p, worker %d, image %#llx addr %#llx)",
                   __builtin_return_address(0), vk_par_worker, (unsigned long long)(uintptr_t)img->image,
                   (unsigned long long)img->addr);
    }
    VkImageView found = (VkImageView)nvn_hm_get(&view_of, &k);
    if (found) return found;
    VkImageView view;
    last_view = (typeof(last_view)){ci, *img, 1};   // DEBUG-LASTVIEW
    vk_drv_urgent(1);   // the frame waits for this call: the image-ahead thread and the reaper let it go first
    VkResult vr = vkCreateImageView(vk_ctx()->device, &ci, NULL, &view);
    vk_drv_urgent(-1);
    if (vr != VK_SUCCESS) return VK_NULL_HANDLE;
    last_view.in_call = 0;
    __atomic_fetch_add(&n_views_replay, 1, __ATOMIC_RELAXED);
    vk_live_check_born((uint64_t)(uintptr_t)view);   // DEBUG-LIVECHECK
    // An image that is already gone (destroy_tex keeps its record for the command buffer being recorded) gets a view for
    // this use only. Its views were purged when it went (vk_exec_views_gone); one cached now would stay under the image's
    // handle for good, and the next image the driver gives that handle would be sampled through it: a view of freed
    // memory. vk_exec_target_view below has had the same rule since the white-scene fix. The view differs on every
    // lookup, so a draw built with it is never taken as the same as the next (RS.volatile_).
    if (img->gone) {
        vk_defer_view(view);
        RS.volatile_ = 1;
        return view;
    }
    view_cache_put(img, &k, view);
    if (__builtin_expect(vw_addr > 1, 0) && img->addr == vw_addr) {   // DEBUG-VIEWWATCH
        if (vw_n < 64) vw_img[vw_n++] = img->image;
        rt_log("VIEWWATCH frame %llu: view %#llx made for image %#llx serial %u addr %#llx (worker %d)",
               (unsigned long long)__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED), (unsigned long long)(uintptr_t)view,
               (unsigned long long)(uintptr_t)img->image, img->serial, (unsigned long long)img->addr, vk_par_worker);
    }
    return view;
}

// The key and create info of an attachment view (vk_exec_target_view, vk_exec_views_ahead). Attachment keys carry a
// swizzle word no sampled key has (those hold four NVN selectors, each below 8).
static void target_view_setup(const VkTexImage *img, VkFormat format, VkImageViewType type, uint32_t aspect, uint32_t level,
                              uint32_t base, uint32_t layers, int blocks, ViewKey *kout, VkImageViewCreateInfo *ciout,
                              VkImageViewUsageCreateInfo *useout) {
    *kout = (ViewKey){img->image, format, type, aspect, level, 1, base, layers, blocks ? 0xfffffffeu : 0xffffffffu, img->serial, 0};
    VkImageViewCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = img->image,
                                .viewType = type, .format = format, .subresourceRange = {aspect, level, 1, base, layers}};
    *useout = (VkImageViewUsageCreateInfo){.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO,
                                           .usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT};
    if (blocks) ci.pNext = useout;   // not the BC image's sampling and transfer usages
#ifdef GAME_NS2
    if (!blocks && (img->usage & VK_IMAGE_USAGE_STORAGE_BIT) && vk_storage_format(format) != format) {
        useout->usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | (img->usage & VK_IMAGE_USAGE_ATTACHMENT_FEEDBACK_LOOP_BIT_EXT);
        ci.pNext = useout;   // an sRGB view of an NVN2 image with storage usage (vk_texture.c) leaves that usage out
    }
#endif
    *ciout = ci;
}

// An attachment view of a registered texture, kept with its sampled views for the image's lifetime: made per command
// buffer, every render target's views were created again each frame (vkCreateImageView under vk_exec_pass_begin, 2%
// of the fight replay on the 7900X). The texture lock guards the tables, as for get_view; vk_exec_pass_begin may already
// hold it.
VkImageView vk_exec_target_view(const VkTexImage *img, VkFormat format, VkImageViewType type, uint32_t aspect,
                                uint32_t level, uint32_t base, uint32_t layers, int blocks) {
    vk_texture_lock();   // destroy_tex sets gone and purges the image's views with it held
    if (__builtin_expect(vk_live_check_on(), 0) && !img->gone)   // DEBUG-LIVECHECK
        vk_live_check_use((uint64_t)(uintptr_t)img->image, "a render target's image", img->addr);
    ViewKey k;
    VkImageViewCreateInfo ci;
    VkImageViewUsageCreateInfo use;
    target_view_setup(img, format, type, aspect, level, base, layers, blocks, &k, &ci, &use);
    if (!view_of.klen) nvn_hm_init(&view_of, sizeof(ViewKey)), nvn_hm_init(&views_by_image, sizeof(VkImage));
    // A texture destroyed while a command buffer or DLSS still held it (img->gone): its image lives on until the GPU is
    // past the submission being recorded (vk_defer_image), so a view for this use is made, and goes the same way. Cached,
    // it outlived the image: Vulkan hands the handle to a later image, which then got the view of the dead image's memory
    // and the GPU faulted reading it at the start of a pass.
    VkImageView view = img->gone ? VK_NULL_HANDLE : (VkImageView)nvn_hm_get(&view_of, &k);
    if (!view) {
        vk_drv_urgent(1);
        VkResult vr = vkCreateImageView(vk_ctx()->device, &ci, NULL, &view);
        vk_drv_urgent(-1);
        if (vk_mem_refused(vr) && (vk_mem_give_back("a render target view", 0), 1)) vr = vkCreateImageView(vk_ctx()->device, &ci, NULL, &view);
        if (vr != VK_SUCCESS) rt_fatal("vk: render target view (format %d) could not be created (%d)", (int)format, (int)vr);
        __atomic_fetch_add(&n_views_replay, 1, __ATOMIC_RELAXED);
        vk_live_check_born((uint64_t)(uintptr_t)view);   // DEBUG-LIVECHECK
        if (img->gone) {
            vk_defer_view(view);
            vk_texture_unlock();
            return view;
        }
        view_cache_put(img, &k, view);
    }
    vk_texture_unlock();
    return view;
}

// ---- Views made ahead with their image (REKARINA_VIEWS_AHEAD)
// A new image is cheap for the replay since the images in pool memory are made ahead (vk_texture.c pm_main), but its
// views were still made by the replay thread at their first use (get_view, vk_exec_target_view), and while the thread
// that makes the images ahead and the reaper that destroys the old ones are inside the driver, vkCreateImageView waits
// for them: NVIDIA's driver makes kernel calls for an image's address space with its object lock held. While the hero
// turns, the game gives its transient render targets new sizes and addresses every frame (~15 new images a frame) and
// the replay waited there for ~8 ms a frame, with the texture lock held (the game's registrations waited behind it):
// scripted half turns 46 frames over 25 ms in 1,300 (2026-11-17, profile slow-frame dumps). So the thread that makes an
// image ahead also makes the views its first uses ask for: the whole-image sampled view of its own type (with the
// texture's swizzle) and, for an attachable image, the whole-image attachment view. The replay takes them into the
// view cache when it takes the image (vk_exec_views_adopt), keyed as get_view and vk_exec_target_view would key them;
// one whose key the image's record does not give is destroyed (never handed out). No table is touched ahead.

// The shader resource type (GfxShaderRes.type) of an image's own view type.
static uint16_t rtype_of(const VkTexImage *img) {
    uint16_t ms = img->samples > 1 ? 0x200 : 0;
    switch (img->view_type) {
    case VK_IMAGE_VIEW_TYPE_1D: return 1;
    case VK_IMAGE_VIEW_TYPE_1D_ARRAY: return 0x101;
    case VK_IMAGE_VIEW_TYPE_3D: return 4;
    case VK_IMAGE_VIEW_TYPE_CUBE: return 5;
    case VK_IMAGE_VIEW_TYPE_CUBE_ARRAY: return 0x105;
    case VK_IMAGE_VIEW_TYPE_2D_ARRAY: return (uint16_t)(0x102 | ms);
    default: return (uint16_t)(2 | ms);
    }
}

// The default views of img: 0 the sampled one, 1 the attachment one (as vk_exec.c resolve_target names a target bound
// without a texture view), 2 for a single-sample 2D image its whole-image 2D array view, which the texture pool's
// array set asks for (vk_texpool.c resolve_slot: vk_exec_pool_view of type 0x103; after the first two the views the
// replay still made for these images, 2026-11-17 REKARINA_VIEWLOG). 0: that view is not made ahead.
static int ahead_setup(const VkTexImage *img, int which, ViewKey *k, VkImageViewCreateInfo *ci, VkImageViewUsageCreateInfo *use) {
    if (!which) return (img->usage & VK_IMAGE_USAGE_SAMPLED_BIT) && sampled_view_setup(img, NULL, 0, rtype_of(img), 0, k, ci, use);
    if (which == 2)
        return (img->usage & VK_IMAGE_USAGE_SAMPLED_BIT) && img->view_type == VK_IMAGE_VIEW_TYPE_2D && img->samples <= 1 &&
               sampled_view_setup(img, NULL, 0, 0x102, 0, k, ci, use);
    int depth = (img->aspect & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT)) != 0;
    VkImageUsageFlags need = depth ? VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT : VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    if (!(img->usage & need) || img->block_views || img->type != VK_IMAGE_TYPE_2D || !img->layers) return 0;
    uint32_t aspect = depth ? img->aspect & (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT) : VK_IMAGE_ASPECT_COLOR_BIT;
    target_view_setup(img, img->format, img->layers > 1 ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D, aspect, 0, 0,
                      img->layers, 0, k, ci, use);
    return 1;
}

int vk_exec_views_ahead_on(void) {
    static int on = -1;
    if (on < 0) on = rt_knob("VIEWS_AHEAD", "1");
    return on;
}

// The thread that makes images ahead (vk_texture.c pm_main), right after the bind: img is the record the image will get
// (serial 0). Fills va; no lock, no table.
void vk_exec_views_ahead(const VkTexImage *img, VkViewsAhead *va) {
    memset(va, 0, sizeof *va);
    if (!vk_exec_views_ahead_on() || !img->image) return;
    va->image = img->image;
    for (int w = 0; w < VK_VIEWS_AHEAD; w++) {
        ViewKey k;
        VkImageViewCreateInfo ci;
        VkImageViewUsageCreateInfo use;
        if (!ahead_setup(img, w, &k, &ci, &use)) continue;
        if (vkCreateImageView(vk_ctx()->device, &ci, NULL, &va->view[w]) != VK_SUCCESS) {
            va->view[w] = VK_NULL_HANDLE;
            continue;
        }
        vk_live_check_born((uint64_t)(uintptr_t)va->view[w]);   // DEBUG-LIVECHECK
        _Static_assert(sizeof va->key[w] == sizeof k, "VkViewsAhead.key holds a ViewKey");
        memcpy(va->key[w], &k, sizeof k);
    }
}

// Views made ahead that nobody took: destroyed at once (never handed out, so no submission names them).
void vk_exec_views_ahead_drop(VkViewsAhead *va) {
    VkCtx *c = vk_ctx();
    for (int w = 0; w < VK_VIEWS_AHEAD; w++)
        if (va->view[w]) {
            if (c) vkDestroyImageView(c->device, va->view[w], NULL);
            va->view[w] = VK_NULL_HANDLE;
            __atomic_fetch_add(&n_views_dropped, 1, __ATOMIC_RELAXED);
        }
    va->image = VK_NULL_HANDLE;
}

// create_tex took the image made ahead and gave img its record (texture lock held): the views go into the cache under
// the keys get_view and vk_exec_target_view compute for that record, where they match what was made; the rest is dropped.
void vk_exec_views_adopt(const VkTexImage *img, VkViewsAhead *va) {
    if (!view_of.klen) nvn_hm_init(&view_of, sizeof(ViewKey)), nvn_hm_init(&views_by_image, sizeof(VkImage));
    if (va->image != img->image || img->gone) {
        vk_exec_views_ahead_drop(va);
        return;
    }
    for (int w = 0; w < VK_VIEWS_AHEAD; w++) {
        if (!va->view[w]) continue;
        ViewKey k, made;
        VkImageViewCreateInfo ci;
        VkImageViewUsageCreateInfo use;
        memcpy(&made, va->key[w], sizeof made);
        made.serial = img->serial;   // the record's serial is given when the image is taken
        if (!ahead_setup(img, w, &k, &ci, &use) || rk_neq(&k, &made, sizeof k) || nvn_hm_get(&view_of, &k)) continue;
        view_cache_put(img, &k, va->view[w]);
        va->view[w] = VK_NULL_HANDLE;
        __atomic_fetch_add(&n_views_adopted, 1, __ATOMIC_RELAXED);
    }
    vk_exec_views_ahead_drop(va);
}

int vk_exec_image_gone(VkImage image) {
    vk_exec_bc_gone(image);
    vk_hdr_image_gone(image);
    vk_tpool_image_gone(image);
    return vk_exec_views_gone(image);
}

int vk_exec_views_gone(VkImage image) {
    if (!views_by_image.klen) return 0;
    int purged = 0, watched = 0;
    for (int i = 0; vw_addr > 1 && i < vw_n && !watched; i++) watched = vw_img[i] == image;   // DEBUG-VIEWWATCH
    for (ViewNode *n = nvn_hm_del(&views_by_image, &image), *next; n; n = next, purged++) {
        next = n->next;
        if (watched)
            rt_log("VIEWWATCH frame %llu: view %#llx of image %#llx (key image %#llx serial %u) purged",
                   (unsigned long long)__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED), (unsigned long long)(uintptr_t)n->view,
                   (unsigned long long)(uintptr_t)image, (unsigned long long)(uintptr_t)n->k.image, n->k.serial);
        nvn_hm_del(&view_of, &n->k);
        vk_defer_view(n->view);
        free(n);
    }
    return purged;
}

// ---- program to shaders

// (program, stage, answers) -> shader, 4-way set-associative, most recently used first. A miss costs a SHA-256 of the
// whole shader code (gfx_shader.c req_init), slow on CPUs without SHA instructions: a field frame looks up ~3000 and
// the 2048-slot direct-mapped table this replaced missed 3% of them on conflicts.
#define SHADER_SETS 2048
#define SHADER_WAYS 4
typedef struct { uint64_t serial; int stage; int used; GfxShaderAnswers a; const GfxShader *s; } ShaderEnt;
static _Thread_local ShaderEnt (*shader_tab)[SHADER_WAYS];   // SHADER_SETS sets: rec_tables
static void rec_tables(void);

#ifdef GAME_NS2
// The replay's stage slot of a program's shader i (nvn_ctl.h: NVN reads control +0x714; NVN2 the stage byte or the SPH,
// task and mesh in the tessellation slots, tessellation itself not replayed), or -1.
static int stage_slot_of(const prog_t *p, uint32_t i) {
    const uint8_t *c = p->sd[i].control;
    if (!c || !p->sd[i].data) return -1;
    int st = nvn_ctl_stage(c, (const uint8_t *)(uintptr_t)p->sd[i].data);
#ifdef GAME_NS2
    if (nvn2_ctl(c) && (st == 3 || st == 4)) {
        static uint8_t once;
        if (!__atomic_exchange_n(&once, 1, __ATOMIC_RELAXED)) rt_log("vk_exec: NVN2 tessellation shaders are not replayed");
        return -1;
    }
#endif
    return nvn_stage_slot(st);
}

static int find_stage_scan(const prog_t *p, int nvn_stage, const uint8_t **ctl, const uint8_t **code, uint32_t *len) {
    for (uint32_t i = 0; i < p->nstage && i < 6; i++) {
        if (stage_slot_of(p, i) != nvn_stage) continue;
        const uint8_t *c = p->sd[i].control;
        *len = nvn_ctl_code_len(c);
        *ctl = c, *code = (const uint8_t *)(uintptr_t)p->sd[i].data;
        return 1;
    }
    return 0;
}
#else
static int find_stage_scan(const prog_t *p, int nvn_stage, const uint8_t **ctl, const uint8_t **code, uint32_t *len) {
    for (uint32_t i = 0; i < p->nstage && i < 6; i++) {
        const uint8_t *c = p->sd[i].control;
        if (!c || !p->sd[i].data) continue;
        uint32_t st;
        memcpy(&st, c + 0x714, 4);
        if ((int)st != nvn_stage) continue;
        memcpy(len, c + 0x704, 4);
        *ctl = c, *code = (const uint8_t *)(uintptr_t)p->sd[i].data;
        return 1;
    }
    return 0;
}
#endif

// Which shader of a program serves each NVN stage, and its code length, per program serial (new at every
// nvnProgramSetShaders): the scan reads two words of every stage's control block, cold guest cache lines, and runs
// several times a draw. Direct-mapped; a collision only scans again.
#define STAGEM_N 512
static _Thread_local struct { uint64_t serial; int8_t idx[6]; uint32_t len[6]; } stagem[STAGEM_N];

static int find_stage(const prog_t *p, int nvn_stage, const uint8_t **ctl, const uint8_t **code, uint32_t *len) {
    if (!p->serial || (unsigned)nvn_stage >= 6) return find_stage_scan(p, nvn_stage, ctl, code, len);
    typeof(stagem[0]) *m = &stagem[p->serial * 0x9E3779B97F4A7C15ull >> 55];
    if (m->serial != p->serial) {
        m->serial = p->serial;
        memset(m->idx, -1, sizeof m->idx);
        for (uint32_t i = 0; i < p->nstage && i < 6; i++) {
#ifdef GAME_NS2
            int st = stage_slot_of(p, i);
            if (st >= 0 && st < 6 && m->idx[st] < 0) m->idx[st] = (int8_t)i, m->len[st] = nvn_ctl_code_len(p->sd[i].control);
#else
            const uint8_t *c = p->sd[i].control;
            if (!c || !p->sd[i].data) continue;
            uint32_t st;
            memcpy(&st, c + 0x714, 4);
            if (st < 6 && m->idx[st] < 0) m->idx[st] = (int8_t)i, memcpy(&m->len[st], c + 0x704, 4);
#endif
        }
    }
    int i = m->idx[nvn_stage];
    if (i < 0) return 0;
    *ctl = p->sd[i].control, *code = (const uint8_t *)(uintptr_t)p->sd[i].data, *len = m->len[nvn_stage];
    return 1;
}

// Texture and image types of a stage's first 32 slots, each kept with the handle and the generation and slot token it
// was looked up under: a slot is looked up again, a hash probe, only when the handle changed or its slot may resolve
// otherwise (slot_still).
static _Thread_local struct { uint64_t tex[32], img[32], ttok[32], itok[32]; uint32_t tgen[32], igen[32]; uint8_t tt[32], it[32], ifmt[32]; } AC[6];

// vk_texture_slot_token of the slot a texture or image handle names; an empty handle always resolves to nothing.
static uint64_t token_of(uint64_t h) { return h ? vk_texture_slot_token((int)(h & 0xfffff)) : 1; }

// Whether what handle h resolved to under the global generation *egen and its slot token etok (both read before that
// lookup) still holds at global generation gen: nothing at all changed since, or not its slot (the token, read only when
// the global generation moved, about every 16 draws). A token hit moves *egen to gen.
static int slot_still(uint32_t *egen, uint64_t etok, uint64_t h, uint32_t gen) {
    if (*egen == gen) return 1;
    uint64_t t = token_of(h);
    if (!t || t != etok) return 0;
    *egen = gen;
    return 1;
}
static int shader_memo_on(void);

// ---- shared lookups (REKARINA_TEX_MEMO_SHARED, with the shared descriptor memo TDS below): small results of texture slot
// lookups that each recording thread kept in a memo of its own (a slot's texture and image types for answers_for, the
// sampled subresource for feedback_scan), shared between threads the same way: written under the texture lock, read
// without it under a sequence word, valid while the slot's token and the generation hold (slot_still).
#define SHM_N 8192
typedef struct { volatile uint32_t seq; uint32_t gen; uint64_t key, tok; uint8_t data[24]; } Shm;
static Shm shm_ac[SHM_N], shm_fm[SHM_N];
static int tds_mode(void);
static inline Shm *shm_at(Shm *t, uint64_t key) { return &t[(key * 0x9E3779B97F4A7C15ull) >> 51]; }   // 13 bits: SHM_N
static int shm_get(Shm *t, uint64_t key, uint64_t h, uint32_t gen, uint64_t *tok, void *out, size_t n) {
    Shm *s = shm_at(t, key);
    uint32_t q = __atomic_load_n(&s->seq, __ATOMIC_ACQUIRE);
    if (!q || (q & 1)) return 0;
    uint32_t g = s->gen;
    uint64_t k = s->key, tk = s->tok;
    uint8_t d[24];
    memcpy(d, s->data, n);
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    if (__atomic_load_n(&s->seq, __ATOMIC_RELAXED) != q || k != key || !slot_still(&g, tk, h, gen)) return 0;
    memcpy(out, d, n);
    *tok = tk;
    return 1;
}
static void shm_put(Shm *t, uint64_t key, uint64_t tok, uint32_t gen, const void *data, size_t n) {   // texture lock held
    Shm *s = shm_at(t, key);
    uint32_t q = __atomic_load_n(&s->seq, __ATOMIC_RELAXED);
    __atomic_store_n(&s->seq, q + 1, __ATOMIC_RELAXED);
    __atomic_thread_fence(__ATOMIC_RELEASE);
    s->gen = gen, s->key = key, s->tok = tok;
    memcpy(s->data, data, n);
    __atomic_store_n(&s->seq, q + 2, __ATOMIC_RELEASE);
}

// The slots of (program, stage) whose types its translation reads (gfx_shader_slot_mask), learned from its first
// shader; ~0u while unknown. The types of other slots select the same shader, so answers_for leaves them zero instead
// of looking up all 64 handles. Direct-mapped by serial and stage; a collision only relearns.
#define SLOTM_N 4096
static _Thread_local struct { uint64_t serial; int st; uint32_t m; } slotm[SLOTM_N];

static uint32_t slotm_idx(uint64_t serial, int st) { return (uint32_t)((serial * 8 + (uint64_t)st) * 0x9E3779B97F4A7C15ull >> 52); }

static uint32_t slot_mask_of(uint64_t serial, int st) {
    const typeof(slotm[0]) *e = &slotm[slotm_idx(serial, st)];
    return serial && e->serial == serial && e->st == st ? e->m : ~0u;
}

static void slot_mask_learn(uint64_t serial, int st, const GfxShader *s) {
    if (!serial || slot_mask_of(serial, st) != ~0u) return;
    slotm[slotm_idx(serial, st)] = (typeof(slotm[0])){serial, st, gfx_shader_slot_mask(s)};
}

// Slot lookup for the helpers below: without the texture lock when the slot's resolution is current
// (vk_texture_by_id_fast), else under it, taken here once (*locked).
static const VkTexImage *by_id_try(uint64_t h, view_t *v, int *hv, int *locked) {
    int hit;
    const VkTexImage *img = vk_texture_by_id_fast((int)(h & 0xfffff), v, hv, &hit);
    if (hit) return img;
    if (!*locked) vk_texture_lock(), *locked = 1;
    return vk_texture_by_id_locked((int)(h & 0xfffff), v, hv);
}

static uint8_t type_of_handle_(uint64_t h, int *locked) {
    view_t v;
    int hv;
    const VkTexImage *img = h ? by_id_try(h, &v, &hv, locked) : NULL;
    return img ? (uint8_t)gfx_type_of(img, &v, hv) : 0;
}
static uint8_t type_of_handle(uint64_t h) {   // texture lock held
    int locked = 1;
    return type_of_handle_(h, &locked);
}

#ifdef GAME_NS2
// The format an image slot stores through, as a GfxShaderAnswers.img_format code (Ryujinx TextureFormat order,
// gfx_shader.c fmt_names): the view's format when it reinterprets the texture (reinterpret_format), else the image's.
// Without it the translator takes every formatted store as R8G8B8A8Unorm: OoT's 3D frame stores RGB9E5 words through
// R32UI views of r11g11b10f and rgba8 images (translator patch 0027 declares the image from this answer). Texture lock.
static uint8_t img_format_of_handle_(uint64_t h, int *locked) {
    view_t v;
    int hv;
    const VkTexImage *img = h ? by_id_try(h, &v, &hv, locked) : NULL;
    if (!img) return 0;
    VkFormat f = reinterpret_format(img, &v, hv, 1);
    if (!f) f = vk_storage_format(img->format);
    switch (f) {
    case VK_FORMAT_R8_UNORM: return 1;              case VK_FORMAT_R8_SNORM: return 2;
    case VK_FORMAT_R8_UINT: return 3;               case VK_FORMAT_R8_SINT: return 4;
    case VK_FORMAT_R16_SFLOAT: return 5;            case VK_FORMAT_R16_UNORM: return 6;
    case VK_FORMAT_R16_SNORM: return 7;             case VK_FORMAT_R16_UINT: return 8;
    case VK_FORMAT_R16_SINT: return 9;              case VK_FORMAT_R32_SFLOAT: return 10;
    case VK_FORMAT_R32_UINT: return 11;             case VK_FORMAT_R32_SINT: return 12;
    case VK_FORMAT_R8G8_UNORM: return 13;           case VK_FORMAT_R8G8_SNORM: return 14;
    case VK_FORMAT_R8G8_UINT: return 15;            case VK_FORMAT_R8G8_SINT: return 16;
    case VK_FORMAT_R16G16_SFLOAT: return 17;        case VK_FORMAT_R16G16_UNORM: return 18;
    case VK_FORMAT_R16G16_SNORM: return 19;         case VK_FORMAT_R16G16_UINT: return 20;
    case VK_FORMAT_R16G16_SINT: return 21;          case VK_FORMAT_R32G32_SFLOAT: return 22;
    case VK_FORMAT_R32G32_UINT: return 23;          case VK_FORMAT_R32G32_SINT: return 24;
    case VK_FORMAT_R8G8B8A8_UNORM: case VK_FORMAT_R8G8B8A8_SRGB:
    case VK_FORMAT_B8G8R8A8_UNORM: case VK_FORMAT_B8G8R8A8_SRGB: return 25;
    case VK_FORMAT_R8G8B8A8_SNORM: return 26;       case VK_FORMAT_R8G8B8A8_UINT: return 27;
    case VK_FORMAT_R8G8B8A8_SINT: return 28;        case VK_FORMAT_R16G16B16A16_SFLOAT: return 29;
    case VK_FORMAT_R16G16B16A16_UNORM: return 30;   case VK_FORMAT_R16G16B16A16_SNORM: return 31;
    case VK_FORMAT_R16G16B16A16_UINT: return 32;    case VK_FORMAT_R16G16B16A16_SINT: return 33;
    case VK_FORMAT_R32G32B32A32_SFLOAT: return 34;  case VK_FORMAT_R32G32B32A32_UINT: return 35;
    case VK_FORMAT_R32G32B32A32_SINT: return 36;    case VK_FORMAT_A2B10G10R10_UNORM_PACK32: return 37;
    case VK_FORMAT_A2B10G10R10_UINT_PACK32: return 38;
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32: return 39;
    default: return 0;
    }
}
#endif

// The answers of stage st for the slots in mask; the types of other slots stay zero.
static void answers_for(VkExec *ex, int st, const uint8_t *ctl, uint32_t mask, GfxShaderAnswers *a) {
    memset(a, 0, sizeof *a);
    if (st == NVN_STAGE_VS) vk_pipeline_answers(&ex->pipe, a, NULL);
    else if (st == NVN_STAGE_FS) vk_pipeline_answers(&ex->pipe, NULL, a);
#ifndef GAME_NS2
    else
        for (int k = 0; k < 3; k++) {
            uint32_t l;
            memcpy(&l, ctl + 0x748 + 4 * k, 4);
            a->local[k] = (uint16_t)(l ? l : 1);
        }
#else
    else if (st == NVN_STAGE_CS) {
        uint32_t l[3];
        nvn_ctl_local(ctl, l);
        for (int k = 0; k < 3; k++) a->local[k] = (uint16_t)(l[k] ? l[k] : 1);
        uint32_t sh = nvn2_ctl_shared(ctl);   // NVN2 compute's shared memory (MacNativeGames: the request's "shared")
        if (sh) a->shared_bytes = (sh + 15) / 16 * 16;
    }
#endif
    typeof(AC[0]) *c = &AC[st];
    // The generation and tokens are read before the lookups (one that creates an entry changes them) and unlocked: a
    // registration racing with them is ordered after this draw, and a slot stored under older ones is only looked up
    // again.
    uint32_t gen = vk_texture_slots_gen();
    int locked = 0, check = shader_memo_on() == 2;
    for (uint32_t m = mask; m; m &= m - 1) {
        int slot = __builtin_ctz(m);
        uint64_t h = ex->tex[st][slot], hi = ex->img[st][slot];
        int tmiss = c->tex[slot] != h || !c->ttok[slot] || !slot_still(&c->tgen[slot], c->ttok[slot], h, gen);
        int imiss = c->img[slot] != hi || !c->itok[slot] || !slot_still(&c->igen[slot], c->itok[slot], hi, gen);
        if ((tmiss || imiss) && !check && tds_mode()) {   // what another thread looked up (shm_ac), without the lock
            uint8_t d[2];
            uint64_t tk;
            if (tmiss && h && shm_get(shm_ac, h << 1, h, gen, &tk, d, 1))
                c->tt[slot] = d[0], c->tex[slot] = h, c->ttok[slot] = tk, c->tgen[slot] = gen, tmiss = 0;
            if (imiss && hi && shm_get(shm_ac, hi << 1 | 1, hi, gen, &tk, d, 2)) {
                c->it[slot] = d[0], c->img[slot] = hi, c->itok[slot] = tk, c->igen[slot] = gen, imiss = 0;
#ifdef GAME_NS2
                c->ifmt[slot] = d[1];
#endif
            }
        }
        uint64_t tt = tmiss ? token_of(h) : 0, it = imiss ? token_of(hi) : 0;
        if ((tmiss || imiss || check) && !locked) BS.ac_miss++;
        if (check && !locked) vk_texture_lock(), locked = 1;
        // (the lookups take the lock only when a slot's resolution is not current: by_id_try)
        if (tmiss) c->tt[slot] = type_of_handle_(h, &locked), c->tex[slot] = h, c->ttok[slot] = tt, c->tgen[slot] = gen;
        if (imiss) c->it[slot] = type_of_handle_(hi, &locked), c->img[slot] = hi, c->itok[slot] = it, c->igen[slot] = gen;
#ifdef GAME_NS2
        if (imiss) c->ifmt[slot] = c->it[slot] ? img_format_of_handle_(hi, &locked) : 0;
#endif
        if (tds_mode() && locked && tmiss && h && tt) shm_put(shm_ac, h << 1, tt, gen, &c->tt[slot], 1);   // (writers hold the lock)
        if (tds_mode() && locked && imiss && hi && it) {
            uint8_t d[2] = {c->it[slot], 0};
#ifdef GAME_NS2
            d[1] = c->ifmt[slot];
#endif
            shm_put(shm_ac, hi << 1 | 1, it, gen, d, 2);
        }
        if (check && (type_of_handle(h) != c->tt[slot] || type_of_handle(hi) != c->it[slot]))   // REKARINA_SHADER_MEMO=check
            rt_fatal("vk_exec: kept texture types of stage %d slot %d differ from a lookup", st, slot);
        a->tex_type[slot] = c->tt[slot], a->img_type[slot] = c->it[slot];
#ifdef GAME_NS2
        a->img_format[slot] = c->ifmt[slot];
#endif
    }
    if (locked) vk_texture_unlock();
}

// *present: the program has this stage. Returns NULL when it has not or the translation failed. pending (graphics
// stages, vk_pipeline_async_on): a shader not translated yet is queued and NULL returned with *pending = 1. await: a
// shader queued earlier is waited for (gfx_shader_await) instead.
static int sf_mvprev;   // shader_for asks for the vertex shader's last-frame variant (per-object motion)
static _Thread_local int sf_msc;   // shader_for asks for the mesh stage as a compute kernel (mesh_emulate; chunks too)

static const GfxShader *shader_for(VkExec *ex, int st, int *present, int *pending, int await) {
    const uint8_t *ctl, *code;
    uint32_t len;
    *present = 0;
    if (pending) *pending = 0;
    if (!ex->prog || !find_stage(ex->prog, st, &ctl, &code, &len)) return NULL;
    *present = 1;
    GfxShaderAnswers a;
    uint64_t serial = ex->prog->serial;
    answers_for(ex, st, ctl, slot_mask_of(serial, st), &a);
    a.mvprev = (uint8_t)(sf_mvprev && st == NVN_STAGE_VS);
    int msc = sf_msc && (st == NVN_STAGE_MS || st == NVN_STAGE_TS);
    int stk = st | (msc ? 0x100 : 0);   // the variant's own entries in the table
    ShaderEnt *set = NULL;
    if (serial) {
        uint64_t h = (serial * 0x9E3779B97F4A7C15ull ^ (uint64_t)stk) ^ nvn_hm_hash(&a, sizeof a);   // a is zero-padded
        if (__builtin_expect(!shader_tab, 0)) rec_tables();
        set = shader_tab[(h ^ h >> 29) & (SHADER_SETS - 1)];
        for (int w = 0; w < SHADER_WAYS && set[w].used; w++) {
            ShaderEnt *e = &set[w];
            if (e->serial != serial || e->stage != stk || rk_neq(&e->a, &a, sizeof a)) continue;
            if (w) {   // to the front
                ShaderEnt hit = *e;
                memmove(&set[1], &set[0], w * sizeof *set);
                set[0] = hit;
            }
            return set[0].s;
        }
    }
#ifdef GAME_NS2
    int gs = st == NVN_STAGE_VS ? GFX_STAGE_VS : st == NVN_STAGE_FS ? GFX_STAGE_FS : st == NVN_STAGE_GS ? GFX_STAGE_GS
           : st == NVN_STAGE_TS ? (msc ? GFX_STAGE_TSC : GFX_STAGE_TS) : st == NVN_STAGE_MS ? (msc ? GFX_STAGE_MSC : GFX_STAGE_MS) : GFX_STAGE_CS;
#else
    int gs = st == NVN_STAGE_VS ? GFX_STAGE_VS : st == NVN_STAGE_FS ? GFX_STAGE_FS : GFX_STAGE_CS;
#endif
    const GfxShader *s = await ? gfx_shader_await(gs, ctl, code, len, &a)
                       : pending && (vk_pipeline_async_on() || a.mvprev) ? gfx_shader_get_async(gs, ctl, code, len, &a, pending)
                                                           : gfx_shader_get(gs, ctl, code, len, NULL, &a);
    if (pending && *pending) return NULL;
    if (s) slot_mask_learn(serial, st, s);
    if (!s) warn_once(W_SHADER, "a stage %d shader of program %llu failed to translate: draws with it are skipped", st,
                      (unsigned long long)serial);
    else if (set) {   // in front, the least recently used way drops out
        memmove(&set[1], &set[0], (SHADER_WAYS - 1) * sizeof *set);
        set[0] = (ShaderEnt){.serial = serial, .stage = stk, .used = 1, .a = a, .s = s};
    }
    return s;
}

// ---- descriptors

static int nvn_stage_of(int gfx_stage) {
#ifdef GAME_NS2
    if (gfx_stage == GFX_STAGE_GS) return NVN_STAGE_GS;
    if (gfx_stage == GFX_STAGE_TS) return NVN_STAGE_TS;
    if (gfx_stage == GFX_STAGE_MS || gfx_stage == GFX_STAGE_MSC) return NVN_STAGE_MS;   // MSC: the mesh stage's resources
    if (gfx_stage == GFX_STAGE_TSC) return NVN_STAGE_TS;
#endif
    return gfx_stage == GFX_STAGE_VS ? NVN_STAGE_VS : gfx_stage == GFX_STAGE_FS ? NVN_STAGE_FS : NVN_STAGE_CS;
}

static VkDescriptorBufferInfo zero_info(uint64_t max) {
    return (VkDescriptorBufferInfo){Z.zbuf, 0, max < ZERO_BYTES ? max : ZERO_BYTES};
}

// ---- descriptors kept per bound slot (REKARINA_SLOT_CACHE: 0 off, 1 on, check)
// A graphics draw resolves each of its bindings from the slot it names: a uniform range through the submission's
// snapshot or its pool, a texture through the descriptor memo (TD). Between two draws only a few slots are bound
// again (OoT: 3.3 bind ops for the dozen descriptors of a draw), yet every draw looked every slot up. Here
// the descriptor made for a slot is kept beside it and taken again while the slot's value is the same and nothing it
// was made from has moved: the stamp stands for the texture slot generation and write-watch epoch, the sampler
// generation, the memory and snapshot generations, and the command buffer with its submission (the notes a lookup
// leaves for the part's prologue, the census and the mirror sync are per command buffer and repeat as no-ops inside
// one: the argument of the whole-draw skip above bind_skip_on). Kept: uniform slots 3 and up (not the driver's own
// banks) and sampled textures while no image is in the feedback layout and DLSS swaps no light target. Not kept:
// storage buffers and images (they note their writes), a range copied into transient memory (RS.volatile_), per-object
// motion's overrides. A hit repeats the census count and takes no texture lock.
// Off by default. Measured 2026-12-09 (ABBA of the benchmark tour on the RTX 5070): with a 4 GB card's settings (1080
// DLSS Quality, quarter textures, a 3370 MiB budget) the chunk threads waited for the texture lock 170 times a frame,
// mostly in the lookups a hit skips, and 63 with the cache (the replay's waits 0.30 -> 0.13 ms a frame), +0.8 % fps; in
// base mode, where the lock is seldom contended, -1.1 % fps (the stamp and the stores cost more than the hits save).
// 1 turns it on; check: every hit is resolved again and compared; a difference stops the run (slot_cache_moved).
typedef struct { uint64_t stamp, h; uint16_t type; uint8_t separate; VkDescriptorImageInfo out; } ScTex;
typedef struct { uint64_t stamp, addr, size; VkDescriptorBufferInfo out; int cls, use; uint64_t n; } ScBuf;
static _Thread_local struct {
    int on;
    uint64_t stamp, key[4], hits, misses;
    ScTex tex[6][128];
    ScBuf ubo[6][18];
} SC = {.on = -1, .stamp = 1};
static _Thread_local struct { int on, cls, use; uint64_t n; } sc_cap;   // count_use's arguments while a slot's descriptor is made

static int slot_cache_on(void) {
    if (SC.on < 0) {
        const char *e = cfg_get("REKARINA_SLOT_CACHE");
        SC.on = !e || !*e ? 0 : !strcmp(e, "check") ? 2 : atoi(e) != 0;
        if (SC.on) rt_log("vk_exec: descriptors kept per bound slot%s (REKARINA_SLOT_CACHE)", SC.on == 2 ? ", every hit checked" : "");
    }
    return SC.on;
}

// The stamp of this build's generations; a change of any makes every kept descriptor stale.
static void slot_cache_key(const VkExec *ex, uint64_t k[4]) {
    k[0] = (uint64_t)vk_texture_slots_gen() << 32 | vk_texture_epoch(), k[1] = vk_sampler_gen();
    k[2] = vk_mem_gen() + vk_usnap_gen(), k[3] = (uint64_t)(uintptr_t)ex->cb ^ ex->fence << 1;
}
static _Thread_local uint64_t sc_raced;   // check mode: differences after a generation moved during the draw
static void slot_cache_stamp(const VkExec *ex) {
    uint64_t k[4];
    slot_cache_key(ex, k);
    if (rk_neq(k, SC.key, sizeof k)) memcpy(SC.key, k, sizeof k), SC.stamp++;
    if (!((SC.hits + SC.misses + 1) & 0x3fffff))
        rt_log("vk_exec: slot descriptors: %llu taken again, %llu made%s", (unsigned long long)SC.hits,
               (unsigned long long)SC.misses, SC.on == 2 && sc_raced ? " (check: some differed after a generation moved)" : "");
}

// Check mode: whether a generation moved since this draw's stamp. Another thread can move one while the draw binds:
// a chunk of a draw stretch that binds a range a shader writes drops the snapshot's copy of it (bind_range,
// vk_usnap_drop), and a lookup after that gives the pool's buffer where one before it gave the copy. Without the cache
// the binding takes whichever the lookup meets at that moment as well, so such a difference is counted, not fatal;
// one with every generation as the stamp saw it is a descriptor the stamp failed to cover.
static int slot_cache_moved(const VkExec *ex) {
    uint64_t k[4];
    slot_cache_key(ex, k);
    if (!rk_neq(k, SC.key, sizeof k)) return 0;
    if (!sc_raced++) rt_log("vk_exec: slot descriptor check: a kept descriptor differed after a generation moved during the draw (counted, not an error)");
    return 1;
}

static void vk_exec_slot_cache_drop(void) { SC.stamp++; }

// vk_mem_count, also kept per (class, use) while a graphics build runs (RS).
static void count_use(int cls, int use, uint64_t n) {
    vk_mem_count(cls, use, n);
    if (sc_cap.on) sc_cap.cls = cls, sc_cap.use = use, sc_cap.n += n;
    if (!RS.rec) return;
    for (int i = 0; i < RS.ncnt; i++)
        if (RS.cnt[i].cls == cls && RS.cnt[i].use == use) {
            RS.cnt[i].bytes += n;
            return;
        }
    if (RS.ncnt < (int)(sizeof RS.cnt / sizeof RS.cnt[0])) RS.cnt[RS.ncnt++] = (RsCount){cls, use, n};
    else RS.cnt_over = 1;
}

// A buffer descriptor for [addr, addr+size) of guest memory: its backing (a pool's VRAM mirror when it has one) when
// aligned, a copy in transient memory when the backing is host memory with an unaligned offset. 0 when neither works.
// written: the shader stores into it (a mirror's range goes back to guest memory at the end of the submission); 2: it
// adds into it with float atomics (GFX_SSBO_FADD: the range goes back as additions).
static _Thread_local int bind_owned;   // the last bind_range of a written range: a mirror holds it (vk_mem_gpu_wrote returned 1)
static int bind_range(VkExec *ex, uint64_t addr, uint64_t size, uint64_t align, uint64_t max, int use, int written,
                      VkDescriptorBufferInfo *out) {
    VkMemSpan sp;
    bind_owned = 0;
    if (!addr || !vk_mem_resolve(addr, 1, &sp)) return 0;
    uint64_t n = size && size < sp.avail ? size : sp.avail;
    if (n > max) n = max;
    if (!n) return 0;
    if (sp.offset % align == 0) {
        VK_MEM_USE(sp);
        VK_MEM_CENSUS(sp, n);
        *out = (VkDescriptorBufferInfo){sp.buffer, sp.offset, n};
        if (written) {
            plat_mutex_lock(&vk_par_lock);   // a chunk of a draw stretch and the replay thread may both note one
            bind_owned = written == 2 ? vk_mem_gpu_wrote_adds(&sp, n) : vk_mem_gpu_wrote_shader(&sp, n);
            vk_usnap_drop(addr, n);
            plat_mutex_unlock(&vk_par_lock);
        }
        count_use(sp.cls, use, n);
        VK_MEM_BOUND(sp);
        return 1;
    }
    if (sp.alloc) return 0;
    VkBuffer b;
    VkDeviceSize o;
    RS.volatile_ = 1;
    memcpy(scratch(ex, n, &b, &o), (const void *)(uintptr_t)addr, n);
    vk_mem_count(sp.cls, VK_MUSE_CPU_READ, n);
    vk_mem_count(VK_MCLS_SCRATCH, use, n);
    *out = (VkDescriptorBufferInfo){b, o, n};
    return 1;
}

static void c0_table(uint8_t *at, const p_bind_buf b[16]) {
    for (int r = 0; r < 16; r++) {
        uint64_t a = b[r].addr;
        uint32_t n = (uint32_t)b[r].size;
        memcpy(at + 16 * r, &a, 8);
        memcpy(at + 16 * r + 8, &n, 4);
    }
}

// The driver constant bank c0 as GLSLC-compiled shaders read it. Storage-buffer tables {u64 address, u32 size} every
// 16 bytes at 0x110 (vertex), 0x510 (fragment), 0x310 (compute): Ryujinx's GlobalToStorage fallback loads each
// candidate base from here and compares the global pointer against it. Compute: dispatch size at 0x200, the uniform
// buffer table at 0x210 + 16 r. Graphics: the largest point size (Maxwell's limit, GLSLC clamps gl_PointSize to it) at
// 0x610, the base instance at 0x644. Other stages: zeros. Unbound slots read zero, since the replay keeps them zero.
// Layout: nxnative dm/gfx/nvn/nvn_mtl.m (MIT).
void vk_c0_fill(uint8_t bank[VK_C0_BYTES], int stage, const p_bind_buf ssbo[16], const p_bind_buf ubo[16],
                const uint32_t dispatch[3], uint32_t base_instance) {
    memset(bank, 0, VK_C0_BYTES);
    int base = stage == NVN_STAGE_VS ? 0x110 : stage == NVN_STAGE_FS ? 0x510 : stage == NVN_STAGE_CS ? 0x310 : -1;
#ifdef GAME_NS2
    // seedds/nxnative dmsh_abi.h (MIT): the geometry stage's table at 0x410 (NieR:Automata), NVN2's task stage's at
    // 0x670 and its mesh stage's at 0x770 (Mario Kart World's task and mesh shaders)
    if (stage == NVN_STAGE_GS) base = 0x410;
    else if (stage == NVN_STAGE_TS) base = 0x670;
    else if (stage == NVN_STAGE_MS) base = 0x770;
#endif
    if (base < 0) return;
    c0_table(bank + base, ssbo);
    if (stage == NVN_STAGE_CS) {
        memcpy(bank + 0x200, dispatch, 12);
#ifdef GAME_NS2
        // NVN2 compute also reads the group counts below its per-shader layout at 0x10: a light culling shader's cluster
        // is (z * c0[8] + y) * c0[4] + x (seedds/nxnative DMSH_C0_DISPATCH_NVN2, Fire Emblem Fortune's Weave)
        {   // DEBUG-C0DIM: REKARINA_C0_DIM_AT=<byte>: where the group counts go (4 as above; 0: the other reading, tried for OoT's fog)
            static int at = -1;
            if (at < 0) { const char *e = cfg_get("REKARINA_C0_DIM_AT"); at = e ? atoi(e) : 4; }
            memcpy(bank + at, dispatch, 12);
        }
#endif
        c0_table(bank + 0x210, ubo);
        return;
    }
    const float max_point = 2047.0f;
    memcpy(bank + 0x610, &max_point, 4);
    memcpy(bank + 0x644, &base_instance, 4);
}

static int c0_on(void) {   // REKARINA_FIX_C0=0: c0 reads zeros instead of the driver constants
    static int on = -1;
    if (on < 0) {
        on = cfg_bool("REKARINA_FIX_C0");
    }
    return on;
}

// c0 from replay scratch; a bank equal to the stage's previous one reuses its range, so it costs no copy.
static VkDescriptorBufferInfo c0_refill(VkExec *ex, int st, int k, typeof(B.c0_in[0]) *pin, int cs, uint32_t dim0);
static VkDescriptorBufferInfo c0_info(VkExec *ex, int st) {
    int k = C0_K(st);
    // vk_c0_fill reads the storage slots, and the uniform slots and dispatch size for compute or the base instance for
    // graphics: equal inputs give the same bank, so neither the fill nor the 2 KiB compare is needed.
    // Compared field by field against the slots themselves: building a copy of the inputs to compare it (784 bytes
    // zeroed, filled and compared) was 1,700 times a frame in the forest, 4 MiB of memory traffic.
    typeof(B.c0_in[0]) *pin = &B.c0_in[k];
    int cs = st == NVN_STAGE_CS;
    uint32_t dim0 = cs ? c0_dim[0] : 0;
#ifdef GAME_NS2
    if (st == NVN_STAGE_TS || st == NVN_STAGE_MS) dim0 = c0_mesh_first;   // the mesh draw's first workgroup
#endif
    int same = B.c0_valid[k] && !rk_neq(pin->ssbo, ex->ssbo[st], sizeof pin->ssbo) && pin->dim[0] == dim0 &&
               (cs ? !rk_neq(pin->ubo, ex->ubo[st], sizeof pin->ubo) && pin->dim[1] == c0_dim[1] && pin->dim[2] == c0_dim[2]
                   : pin->binst == c0_binst);
    if (same) return (VkDescriptorBufferInfo){B.c0_buf[k], B.c0_off[k], VK_C0_BYTES};
    return c0_refill(ex, st, k, pin, cs, dim0);
}

// c0_info's fill when its inputs changed: out of line, so the 2.5 KiB bank it builds is not on the stack of every
// uniform binding that inlines the comparison above.
static __attribute__((noinline)) VkDescriptorBufferInfo c0_refill(VkExec *ex, int st, int k, typeof(B.c0_in[0]) *pin, int cs,
                                                                  uint32_t dim0) {
    memcpy(pin->ssbo, ex->ssbo[st], sizeof pin->ssbo);
    pin->dim[0] = dim0;
    if (cs) memcpy(pin->ubo, ex->ubo[st], sizeof pin->ubo), pin->dim[1] = c0_dim[1], pin->dim[2] = c0_dim[2];
    else pin->binst = c0_binst;
    uint8_t tmp[VK_C0_BYTES];
    vk_c0_fill(tmp, st, ex->ssbo[st], ex->ubo[st], c0_dim, c0_binst);
#ifdef GAME_NS2
    if (st == NVN_STAGE_TS || st == NVN_STAGE_MS) memcpy(tmp + VK_C0_MESH_FIRST, &c0_mesh_first, 4);
#endif
    if (!B.c0_valid[k] || rk_neq(tmp, B.c0[k], VK_C0_BYTES)) {
        memcpy(scratch(ex, VK_C0_BYTES, &B.c0_buf[k], &B.c0_off[k]), tmp, VK_C0_BYTES);
        memcpy(B.c0[k], tmp, VK_C0_BYTES);
        B.c0_valid[k] = 1;
    }
    return (VkDescriptorBufferInfo){B.c0_buf[k], B.c0_off[k], VK_C0_BYTES};
}

// The buffer range limits, read once: the device's properties are a cold cache line on every binding of every draw.
static struct { uint64_t ubo_max, ubo_align, sbo_max, sbo_align; } LIM;

static void limits_init(void) {
    const VkPhysicalDeviceLimits *l = &vk_ctx()->props.limits;
    LIM.ubo_align = l->minUniformBufferOffsetAlignment, LIM.sbo_max = l->maxStorageBufferRange;
    LIM.sbo_align = l->minStorageBufferOffsetAlignment;
    __atomic_store_n(&LIM.ubo_max, l->maxUniformBufferRange, __ATOMIC_RELEASE);
}


// Per-object motion (section at the end): while it records a draw again, these replace the uniform bindings of the
// vertex stage's slots 18-20 (last frame's camera, bones and place) and the fragment stage's slot 3 (its parameters).
static int mo_ovr_on;
static VkDescriptorBufferInfo mo_ovr[2][32];   // [vertex, fragment][slot]; buffer 0: not replaced

static uint8_t *ov_alloc(void *ctx, uint64_t n, VkBuffer *b, VkDeviceSize *o) { return scratch((VkExec *)ctx, n, b, o); }

static VkDescriptorBufferInfo ubo_info(VkExec *ex, int st, int slot) {
    if (mo_ovr_on && (st == NVN_STAGE_VS || st == NVN_STAGE_FS) && slot >= 0 && slot < 32 && mo_ovr[st][slot].buffer)
        return mo_ovr[st][slot];
    if (!__atomic_load_n(&LIM.ubo_max, __ATOMIC_ACQUIRE)) limits_init();
    uint64_t max = LIM.ubo_max, align = LIM.ubo_align;
    VkDescriptorBufferInfo bi;
    if (slot == 0 && c0_on()) return c0_info(ex, st);
#ifdef GAME_NS2
    if (slot == NVN2_PUSH_BANK) {   // NVN2 push constants: this draw's or dispatch's copy of the stage group's block
        VkBuffer pb;
        VkDeviceSize po;
        memcpy(scratch(ex, NVN2_PUSH_SIZE, &pb, &po), ex->push[st == NVN_STAGE_CS], NVN2_PUSH_SIZE);
        return (VkDescriptorBufferInfo){pb, po, NVN2_PUSH_SIZE};
    }
#endif
    if (slot == 1 && ex->prog) {   // compiler constants stored after the shader code
        const uint8_t *ctl, *code;
        uint32_t len, c1;
        if (find_stage(ex->prog, st, &ctl, &code, &len)) {
            c1 = nvn_ctl_c1_off(ctl);
            if (c1 < len && bind_range(ex, (uint64_t)(uintptr_t)code + c1, len - c1, align, max, VK_MUSE_UBO, 0, &bi))
                return bi;
        }
    } else if (slot >= 3 && slot - 3 < 18) {
        const p_bind_buf *b = &ex->ubo[st][slot - 3];
        // the copy with the deferred inline updates before this point over it (vk_usnap.c), made on the CPU
        if (b->size && vk_usnap_overlay(b->addr, b->size < max ? b->size : max, ov_alloc, ex, &bi) > 0) {
            count_use(VK_MCLS_SCRATCH, VK_MUSE_UBO, bi.range);
            return bi;
        }
        if (b->size && vk_usnap_find(b->addr, b->size < max ? b->size : max, align, &bi)) {   // as of the submit call
            count_use(VK_MCLS_SCRATCH, VK_MUSE_UBO, bi.range);
            return bi;
        }
        if (bind_range(ex, b->addr, b->size, align, max, VK_MUSE_UBO, 0, &bi)) return bi;
    }
    return zero_info(max);
}

// DEBUG-PROBE: the buffer a stage's uniform slot binds right now (vk_dump.c vk_probe_draw), and the support buffer.
VkDescriptorBufferInfo vk_exec_probe_ubo(VkExec *ex, int st, int slot) { return ubo_info(ex, st, slot); }
VkDescriptorBufferInfo vk_exec_probe_support(void) {
    return B.sup_valid ? (VkDescriptorBufferInfo){B.sup_buf, B.sup_off, SUPPORT_BYTES} : (VkDescriptorBufferInfo){0};
}

// The NVN slot of a storage binding. Ryujinx numbers a shader's storage buffers in the order it meets them
// (GfxShaderRes.slot); the NVN slot is the entry of the driver constant buffer c0 that holds the buffer's address
// (cbuf_slot 0, handle = word offset): 16-byte entries at byte 0x110 (vertex), 0x510 (fragment) and 0x310 (compute).
// A compute address at c0 0x210..0x30f is uniform block (offset - 0x210) / 16 read as storage: *ubo is set. -1: the
// address is not in c0 (the shader loads it from a user uniform block: ubo_ptr) or the stage has no known table.
// Mapping: MacNativeGames games/totk/tools/totk_xlate/Service.cs:206-222 @ b75be8cf (MIT, Copyright (c) 2026 jhaizhou).
static int ssbo_slot(const GfxShaderRes *r, int st, int *ubo) {
    *ubo = 0;
    if (r->cbuf_slot != 0) return -1;
    int off = r->handle * 4, base = st == NVN_STAGE_VS ? 0x110 : st == NVN_STAGE_FS ? 0x510 : st == NVN_STAGE_CS ? 0x310 : -1;
#ifdef GAME_NS2
    if (st == NVN_STAGE_GS) base = 0x410;   // vk_c0_fill
    else if (st == NVN_STAGE_TS) base = 0x670;
    else if (st == NVN_STAGE_MS) base = 0x770;
#endif
    if (st == NVN_STAGE_CS && off >= 0x210 && off < 0x310 && (off - 0x210) % 16 == 0) {
        *ubo = 1;
        return (off - 0x210) / 16;
    }
    return base >= 0 && off >= base && off < base + 0x100 && (off - base) % 16 == 0 ? (off - base) / 16 : -1;
}

// 1 when the shader loads the storage buffer's address from a user uniform block (cbuf_slot 3.., NVN uniform slot
// cbuf_slot - 3, byte offset handle * 4). The Depths terrain reads its vertices through one, about 500 draws a frame;
// with a zero buffer they collapse and the ground is missing. MacNativeGames resolves these the same way (NVN_RB_SBUFU,
// games/totk/third_party/d2r_gfx/gfx/nvn/nvn_mtl.m @ b75be8cf).
static int ubo_ptr_res(const GfxShaderRes *r) {
    return r->cbuf_slot >= 3 && r->cbuf_slot - 3 < 18;
}

// The inline uniform updates of the submission being replayed, newest last (a ring of UPD_N). op_update_ub writes them
// into the buffer's GPU copy; guest memory gets them only from the write-back when the submission ends. The terrain
// rewrites its pointer block this way before every draw, all at one address, so ubo_ptr reads the latest update that
// covers the pointer, else memory. Payloads stay in the recorded command buffer for the whole replay.
#define UPD_N 4096
static struct {
    uint64_t fence;                      // the submission the entries belong to
    uint32_t n;                          // updates noted in it
    struct { uint64_t lo, hi; const uint8_t *data; } u[UPD_N];
} UPD;

// A chunk of a draw stretch reads the updates noted before its stretch was handed out (vk_exec_draw_upd_limit): the
// replay thread may note later ones meanwhile (it no longer waits for the chunks at an update).
static _Thread_local uint32_t upd_lim = UINT32_MAX;
// (the ring holds another submission's updates until this one notes its first: none of this one's then)
uint32_t vk_exec_draw_upd_count(uint64_t fence) { return UPD.fence == fence ? UPD.n : 0; }
void vk_exec_draw_upd_limit(uint32_t n) { upd_lim = n; }

static void upd_note(const VkExec *ex, const p_update_ub *u) {
    if (UPD.fence != ex->fence) UPD.fence = ex->fence, UPD.n = 0;
    UPD.u[UPD.n % UPD_N] = (typeof(UPD.u[0])){u->dst, u->dst + u->size, u->data};
    __atomic_store_n(&UPD.n, UPD.n + 1, __ATOMIC_RELEASE);
}

// 1 when an update of this submission supplied [a, a+n).
static int upd_read(const VkExec *ex, uint64_t a, void *out, size_t n) {
    if (UPD.fence != ex->fence) return 0;
    uint32_t top = __atomic_load_n(&UPD.n, __ATOMIC_ACQUIRE), win = UPD_N;
    if (upd_lim != UINT32_MAX) {
        if (top - upd_lim >= UPD_N / 2) return 0;   // the ring went round meanwhile (never seen): memory
        top = upd_lim;
        win = UPD_N / 2;   // the replay thread writes the entries above the limit: those of the older half are kept
    }
    for (uint32_t i = top, end = top > win ? top - win : 0; i-- > end;) {
        const typeof(UPD.u[0]) *e = &UPD.u[i % UPD_N];
        uint64_t lo = e->lo, hi = e->hi;
        const uint8_t *d = e->data;
        if (a >= hi || a + n <= lo) continue;
        if (a < lo || a + n > hi) return 0;   // partly covered: memory
        memcpy(out, d + (a - lo), n);
        // (a chunk: the entry it read was not written again meanwhile)
        return upd_lim == UINT32_MAX || __atomic_load_n(&UPD.n, __ATOMIC_ACQUIRE) - upd_lim < UPD_N / 2;
    }
    return 0;
}

// That address as the bound block holds it at this point of the replay; 0 when the block is unbound or too short. The
// block has no size field.
static uint64_t ubo_ptr(const VkExec *ex, int st, const GfxShaderRes *r) {
    const p_bind_buf *u = &ex->ubo[st][r->cbuf_slot - 3];
    uint64_t off = (uint64_t)r->handle * 4, a = 0;
    VkMemSpan sp;
    if (!u->addr || u->size < off + 8 || upd_read(ex, u->addr + off, &a, 8)) return a;
    // Else the submission's copy of the block (vk_usnap.c), which is what the GPU reads the block from (ubo_info): the
    // asynchronous replay records after nvnQueueSubmitCommands returned to the game (vk_exec.c vk_replay_captured;
    // with REKARINA_ASYNC_CAPTURE the copy is as of the submit call, up to a frame earlier), and by then the game may
    // have pointed the block at its next frame's buffer: an emulated mesh kernel read the Market sky's particles
    // through such a pointer as teal squares (an RX 5700 XT, async with capture, 2026-12-04). The synchronous replay
    // records while the game waits, so there memory holds what the copy holds and is read as before (the copy may be
    // in device memory alone, an uncached read across the bus; the asynchronous replay keeps a host copy: vk_usnap.c
    // snap_make). Memory when there is no copy.
    if (vk_replay_async() && vk_usnap_read(u->addr + off, &a, 8)) return a;
    if (vk_mem_resolve(u->addr + off, 8, &sp)) memcpy(&a, (const void *)(uintptr_t)(u->addr + off), 8);
    return a;
}

#ifdef GAME_NS2
// ---- NVN2 global memory at loaded addresses (docs/oot-xlate.md "gmem_map", "Reply")
// An Ampere shader that loads or stores at an address it read from memory, which the translator tied to no storage
// buffer, looks the address up in the pool table and goes through a PhysicalStorageBuffer pointer at address + delta
// (vk_memory.c vk_mem_gmem_table). Its reflection lists two storage buffers under cb_slot 255 (GFX_CB_GMEM): the table
// (cb_offset 0: 8192 entries of 8 u32 {start lo, hi, end lo, hi, delta lo, hi, 0, 0}, sorted by start, entry 0
// empty, unused entries starting at ~0, then the index the shaders find an entry by: GMEM_L1_WORDS chunk words, one
// per 2 MiB below 2^40, the entry whose range holds the whole chunk or GMEM_SPLIT | n for a chunk several entries
// share, n naming the n-th page table after them, GMEM_L2_WORDS words, one per 4 KiB page, the page's entry; 0 none:
// translator patch 0032) and its write log (cb_offset 1: a bitmap of 8192 bits, a store or atomic through
// entry e sets bit e). Ported from seedds/nxnative dm/gfx/nvn/nvn_mtl.m gmem_map / gml_take @ ee9b776 (MIT; the hint
// rule and the bitmap, docs/reference/frame-rate.md "A full-frame shader overflows the raw write log"), written for
// this replay. The table lives in a buffer of its own per generation of the pools and their mirrors, filled once, in
// device-local memory where the device has host-visible VRAM (every access reads it: with the table and logs in host
// memory, OoT's movie network took 120-140 ms of GPU time a frame, 86 ms with them in VRAM, 9 ms with its pool's
// accesses in the mirror too; vk_memory.c). Every submission gets one zeroed log per table it uses from a ring (in VRAM
// too: the stores' atomics stay on the GPU), and once the submission is done the entries whose bits are set count as
// written by the GPU: in guest memory (an import buffer) vk_gpu_written tells the texture cache and the mirrors, as
// copies and storage writes report theirs; in a device copy (a mirror, device memory) a write is only counted. Guest
// entries are split at 2 MiB boundaries (larger when the table would overflow), so a write marks its own 2 MiB rather
// than a whole pool.
#define GMEM_ENTRIES 8192             // the translator's GmemMapLog2 (patch 0029): the forest has some 4,140 pools
#define GMEM_ENTRY_WORDS 8
#define GMEM_TABLE_BYTES (GMEM_ENTRIES * GMEM_ENTRY_WORDS * 4)
#define GMEM_LOG_BYTES (GMEM_ENTRIES / 8)
#define GMEM_LOGS 256                    // logs in flight at most: one per submission and table, freed at its fence
#define GMEM_NO_LOG GMEM_LOGS            // every log was in flight: a transient one that no one reads
#define GMEM_HINT_SHIFT 21               // a chunk word per 2 MiB (the translator's GmemHintShift)
#define GMEM_INDEX_END (1ull << 40)      // the index covers addresses below this
#define GMEM_L1_BASE (GMEM_ENTRIES * GMEM_ENTRY_WORDS)              // in words, after the entries
#define GMEM_L1_WORDS ((uint32_t)(GMEM_INDEX_END >> GMEM_HINT_SHIFT))
#define GMEM_L2_BASE (GMEM_L1_BASE + GMEM_L1_WORDS)
#define GMEM_L2_WORDS (1u << (GMEM_HINT_SHIFT - 12))
#define GMEM_SPLIT 0x80000000u           // a chunk several entries share: the low bits name its page table
#define GMEM_PIECE (2ull << 20)          // guest pools are split at multiples of this, at least

// A table's buffer, kept for a later table once no submission uses it: the pools change every few frames while a scene
// loads and plays (512 tables in 30 s on the forest porch), and a new 2.6 MiB device-local buffer each time cost 2 ms a
// table, up to 112 ms when VMA took a new block. Only the chunk words it or the new table set are written (nz: the
// chunk words it holds that are not 0); the entries and page tables are copied whole.
typedef struct GmemBuf {
    struct GmemBuf *next;
    VkBuffer buf;
    VmaAllocation alloc;
    uint8_t *map;
    uint64_t cap;                        // bytes
    VkDeviceAddress addr;                // of its first word: entry 0, whose first four words are 0 (gmem_fill)
    uint32_t *nz, nnz, nzcap;
    // the host-read marks of its table (gmem_marks_buf): GMEM_MARK_PIECES words per entry in system memory, their
    // device address
    VkBuffer mk;
    VmaAllocation mk_alloc;
    uint32_t *mk_map;
    VkDeviceAddress mk_addr;
    int mk_failed;
    // what a kept buffer still holds (gmem_unref, gmem_next): the layout, the mirror generation and event, read marks
    uint64_t layout, mgen, moves;
    int marks;
} GmemBuf;
static PlatMutex gmem_free_lock = PLAT_MUTEX_INIT;
static GmemBuf *gmem_free;               // kept buffers (gmem_unref, any thread)
static int gmem_nfree;
static struct GmemSnap *gmem_snap_free;  // kept snapshots (gmem_unref), under gmem_free_lock
static int gmem_snap_nfree;

typedef struct GmemSnap {                // one table: its buffer, and its entries for reading the logs that used it
    struct GmemSnap *next;               // in gmem_snap_free
    uint64_t gen;
    int n;
    int marks;                           // its host-memory entries carry read marks (gmem_read_marks)
    uint32_t rep[GMEM_ENTRIES / 32];     // with marks: the entries already reported once (gmem_read_marks)
    volatile int32_t refs;               // the current table's own reference, plus one per submission using it
    GmemBuf *gb;
    uint64_t tbytes;                     // the entries and the index
    uint64_t built_ns;                   // DEBUG-USECHECK: when it was built (gmem_check)
    uint64_t mgen, moves, handed;        // gmem_patch: the mirror generation and event it holds, vk_sync_handed at its build
    uint64_t layout;                     // GL.id when its entries and index were made (gmem_next)
    VkMemGmemEnt e[GMEM_ENTRIES];
} GmemSnap;
typedef struct { uint32_t slot; GmemSnap *snap; VkBuffer sbuf; VkDeviceSize soff; } GmemUse;
// DEBUG-GMEMFAULT: the tables a submission may still read (built, refs not yet 0), for the lost device's report
// (vk_exec_gmem_fault); under gmem_free_lock. Beyond GMEM_LIVE_N at once the newest go unlisted.
#define GMEM_LIVE_N 64
static GmemSnap *gmem_live[GMEM_LIVE_N];
typedef struct { int n, cap; GmemUse *v; uint64_t fence; } GmemPend;   // the tables and logs of one submission, read at its fence

static struct {
    GmemSnap *cur;
    VkBuffer lbuf;                       // GMEM_LOGS logs, host-visible and coherent
    VmaAllocation lalloc;
    uint8_t *lmap;
    volatile uint8_t busy[GMEM_LOGS];
    uint32_t next;
    int failed;
    GmemPend *pend;                      // the submission being recorded
    uint64_t pend_fence;
    uint64_t logs, writes, dev_writes, full;   // statistics (completion thread for writes)
} GM;

// On a card of 9.5 GiB or more (no memory of its own: vk_mem_own_flag) the tables came from VMA's own blocks of
// host-visible video memory, and VMA gave a block back once it went empty and made a new one at the next growth: in the
// benchmark tour the replay thread made 2 to 5 blocks of 16 MiB at arrivals, 4 to 17 ms each, one of them a 42 ms frame
// in the village (RTX 5070, 2.0.11-rc.41, scratch n58 la3). A pool of their own keeps GMEM_POOL_MIN blocks from the
// first table on, made while the game loads. REKARINA_GMEM_POOL=0: VMA's own blocks, as before.
#define GMEM_POOL_BLOCK (32ull << 20)
#define GMEM_POOL_MIN 3
static VmaPool gmem_pool_for(const VkBufferCreateInfo *bi, const VmaAllocationCreateInfo *ai) {   // replay thread
    static int state;   // 0 not tried yet, 1 made, -1 none
    static VmaPool pool;
    if (state) return state > 0 ? pool : NULL;
    if (vk_mem_own_flag() || !rt_knob("GMEM_POOL", "1")) return state = -1, NULL;
    VkCtx *c = vk_ctx();
    uint32_t t;
    VmaPoolCreateInfo pi = {.blockSize = GMEM_POOL_BLOCK, .minBlockCount = GMEM_POOL_MIN};
    if (vmaFindMemoryTypeIndexForBufferInfo(c->vma, bi, ai, &t) != VK_SUCCESS ||
        (pi.memoryTypeIndex = t, vmaCreatePool(c->vma, &pi, &pool)) != VK_SUCCESS) {
        rt_log("vk: the global memory pool tables' own VMA pool could not be made: VMA's own blocks (REKARINA_GMEM_POOL)");
        return state = -1, NULL;
    }
    rt_log("vk: the global memory pool tables have a VMA pool of their own in memory type %u: %d blocks of %llu MiB "
           "kept (REKARINA_GMEM_POOL)", t, GMEM_POOL_MIN, (unsigned long long)(GMEM_POOL_BLOCK >> 20));
    state = 1;
    return pool;
}

// A mapped storage buffer, device-local where the device has host-visible VRAM, else in host memory. *where: which.
static VkBuffer gmem_buffer(VkDeviceSize size, VmaAllocation *a, uint8_t **map, const char **where) {
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size,
                             .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                      (vk_ctx()->has_buffer_device_address ? VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT : 0)};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE,
                                  .flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                                           (size >= (1u << 20) ? vk_mem_own_flag() : 0),
                                  .requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT};
    VmaAllocationInfo info;
    VkBuffer b = VK_NULL_HANDLE;
    VmaAllocator vma = vk_ctx()->vma;
    VmaAllocationCreateInfo pai = ai;
    pai.pool = size <= GMEM_POOL_BLOCK / 2 ? gmem_pool_for(&bi, &ai) : NULL;
    if ((!pai.pool || vmaCreateBuffer(vma, &bi, &pai, &b, a, &info) != VK_SUCCESS) &&
        vmaCreateBuffer(vma, &bi, &ai, &b, a, &info) != VK_SUCCESS) return VK_NULL_HANDLE;
    if (!info.pMappedData) {
        vmaDestroyBuffer(vma, b, *a);
        return VK_NULL_HANDLE;
    }
    VkMemoryPropertyFlags f = 0;
    vmaGetAllocationMemoryProperties(vma, *a, &f);
    *where = (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) ? "device-local" : "host memory";
    *map = info.pMappedData;
    return b;
}

// Host-read marks (spv_gmem_cache.c "Host-read marks", vk_memory.c "Mirrors for loads from host memory"): each table
// buffer has GMEM_MARK_PIECES words per entry in system memory, host-cached, one per 64 KiB piece of the entry's range,
// which a kernel's load helper sets through their device address (the entry's words 6 and 7 name the first) when it
// reads that piece in host memory (1 MiB for the 8,192 entries). Read on the completion thread
// (gmem_read_marks) from cached memory: the table itself lies in video memory, where the CPU's reads cross PCIe one by
// one. Made at the buffer's first table; none (no marks) when it cannot be.
#define GMEM_MARK_PIECES 32   // an entry in host memory spans 2 MiB at most (the table's split): 32 pieces of 64 KiB
static int gmem_marks_buf(GmemBuf *gb) {
    if (gb->mk_map) return 1;
    if (gb->mk_failed) return 0;
    VkCtx *c = vk_ctx();
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = GMEM_ENTRIES * GMEM_MARK_PIECES * 4,
                             .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                                  .flags = VMA_ALLOCATION_CREATE_MAPPED_BIT | VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT,
                                  .requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                  .preferredFlags = VK_MEMORY_PROPERTY_HOST_CACHED_BIT};
    VmaAllocationInfo info;
    static PFN_vkGetBufferDeviceAddress bda;
    if (!bda) bda = (PFN_vkGetBufferDeviceAddress)vkGetDeviceProcAddr(c->device, "vkGetBufferDeviceAddress");
    if (!c->has_buffer_device_address || !bda ||
        vmaCreateBuffer(c->vma, &bi, &ai, &gb->mk, &gb->mk_alloc, &info) != VK_SUCCESS || !info.pMappedData) {
        if (gb->mk) vmaDestroyBuffer(c->vma, gb->mk, gb->mk_alloc);
        gb->mk = VK_NULL_HANDLE, gb->mk_alloc = NULL, gb->mk_failed = 1;
        static int said;
        if (!said++) rt_log("vk: the global memory table's read marks could not be allocated: loads from host memory stay there");
        return 0;
    }
    VkBufferDeviceAddressInfo ba = {.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = gb->mk};
    gb->mk_addr = bda(c->device, &ba);
    gb->mk_map = info.pMappedData;
    return 1;
}

static void gmem_buf_destroy(GmemBuf *gb) {
    VmaAllocator vma = vk_ctx()->vma;
    vmaDestroyBuffer(vma, gb->buf, gb->alloc);
    if (gb->mk) vmaDestroyBuffer(vma, gb->mk, gb->mk_alloc);
    free(gb->nz);
    free(gb);
}

static void gmem_unref(GmemSnap *s) {
    if (!s || __atomic_sub_fetch(&s->refs, 1, __ATOMIC_ACQ_REL)) return;
    GmemBuf *gb = s->gb;
    if (gb) {
        gb->layout = s->layout, gb->mgen = s->mgen, gb->moves = s->moves, gb->marks = s->marks;
        plat_mutex_lock(&gmem_free_lock);
        if (gmem_nfree < 8) gb->next = gmem_free, gmem_free = gb, gmem_nfree++, gb = NULL;
        plat_mutex_unlock(&gmem_free_lock);
    }
    if (gb) gmem_buf_destroy(gb);
    plat_mutex_lock(&gmem_free_lock);
    for (int i = 0; i < GMEM_LIVE_N; i++)   // DEBUG-GMEMFAULT
        if (gmem_live[i] == s) gmem_live[i] = NULL;
    if (gmem_snap_nfree < 8) s->next = gmem_snap_free, gmem_snap_free = s, gmem_snap_nfree++, s = NULL;
    plat_mutex_unlock(&gmem_free_lock);
    free(s);
}

// DEBUG-GMEMFAULT: a lost device's fault address against the pool tables still in use. An entry whose range lands on
// the address names the guest range a shader reached it through (its pool buffer gone, or a delta that was never right);
// a guest address below an entry, in the entry's first 2 MiB chunk, that its delta moves onto the address would get
// there only through an index word naming that entry, since the shaders test only the end of the entry they find
// (translator patch 0017, GlobalToStorage.TryGenerateRawStorageOp). Called from vk_device.c's fault report.
void vk_exec_gmem_fault(uint64_t addr, uint64_t precision) {
    if (!precision) precision = 1;
    uint64_t lo = addr & ~(precision - 1), hi = lo + precision, now = plat_now_ns();
    int locked = plat_mutex_trylock(&gmem_free_lock), tables = 0, said = 0;
    for (int i = 0; i < GMEM_LIVE_N; i++) {
        const GmemSnap *s = gmem_live[i];
        if (!s) continue;
        tables++;
        for (int k = 1; k < s->n && k < GMEM_ENTRIES && said < 24; k++) {
            const VkMemGmemEnt *e = &s->e[k];
            uint64_t a = e->lo + e->delta, b = e->hi + e->delta, g = lo - e->delta;
            if (a < hi && b > lo) {
                said++;
                rt_log("vk: fault address %#llx: the pool table built %.1f ms before the report%s (refs %d) sends guest %#llx-%#llx "
                       "(entry %d, %s) to %#llx-%#llx, which holds the address (guest %#llx)", (unsigned long long)addr,
                       (now - s->built_ns) / 1e6, s == GM.cur ? ", the current one" : "", (int)s->refs,
                       (unsigned long long)e->lo, (unsigned long long)e->hi, k, e->cpu ? "host memory" : e->mirror ? "a mirror" : "device memory",
                       (unsigned long long)a, (unsigned long long)b, (unsigned long long)g);
            } else if (g < e->lo && g >= (e->lo & ~((1ull << GMEM_HINT_SHIFT) - 1))) {
                said++;
                rt_log("vk: fault address %#llx: guest %#llx, below entry %d (%#llx-%#llx) in its first chunk, would land there "
                       "through that entry (a table built %.1f ms before the report%s)", (unsigned long long)addr,
                       (unsigned long long)g, k, (unsigned long long)e->lo, (unsigned long long)e->hi, (now - s->built_ns) / 1e6,
                       s == GM.cur ? ", the current one" : "");
            }
        }
    }
    rt_log("vk: fault address %#llx: %d pool tables still in use looked at%s%s", (unsigned long long)addr, tables,
           said ? "" : ": none of their entries sends a guest address there", locked ? "" : " (without their lock)");
    if (locked) plat_mutex_unlock(&gmem_free_lock);
}

static GmemSnap *gmem_snapshot_build(uint64_t gen);
// The table a submission binds is the one of its first use, until the replay itself changes a mirror or a wait for the
// CPU is met (vk_exec_gmem_unpin). The game's other threads create pools while the replay runs, 3-5 a frame for
// some 200 frames after a scene appears, and each made the next draw rebuild the table (0.5 ms): 1-2 ms of every
// such frame. A pool created after the submit call cannot be named by commands recorded before it, and one that goes
// keeps its buffer until the submission's fence. REKARINA_GMEM_PIN=0: rebuilt at every pool change, as before.
static struct { uint64_t fence, mgen, refused; int on, unpin; } GP = {.on = -1};   // refused: no new table in that submission
void vk_exec_gmem_unpin(void) { GP.unpin = 1; }

// DEBUG-USECHECK: REKARINA_USE_CHECK: each pool buffer destroyed since the last look (vk_memory.c gone[]) against the
// table a submission binds now: an entry that still sends guest addresses into such a buffer's device addresses is
// logged, unless a live pool buffer has those addresses now (the driver gave them to a new one). Built before the
// destruction: the table outlived its pools; built after: an address the table took from somewhere stale.
int vk_mem_gone_next(uint32_t *cursor, uint64_t *a, uint64_t *n, uint64_t *at_ns);
int vk_mem_live_covers(uint64_t a, uint64_t b);
static void gmem_check(const GmemSnap *s, uint64_t fence) {
    static uint32_t cursor;
    static int said;
    uint64_t a, n, at, now = plat_now_ns();
    while (vk_mem_gone_next(&cursor, &a, &n, &at))
        for (int k = 1; k < s->n; k++) {
            uint64_t lo = s->e[k].lo + s->e[k].delta, hi = s->e[k].hi + s->e[k].delta;
            if (lo >= a + n || hi <= a || !at) continue;
            int before = s->built_ns < at;
            if (!before && vk_mem_live_covers(lo, hi)) continue;
            if (said++ < 64)
                rt_log("USE CHECK: TABLE HAZARD: the pool table bound in submission %llu (built %.1f ms %s the buffer's end) "
                       "sends guest %#llx-%#llx to %#llx-%#llx, inside a pool buffer destroyed %.1f ms ago (%#llx+%#llx)",
                       (unsigned long long)fence, (before ? at - s->built_ns : s->built_ns - at) / 1e6,
                       before ? "before" : "after", (unsigned long long)s->e[k].lo, (unsigned long long)s->e[k].hi,
                       (unsigned long long)lo, (unsigned long long)hi, (now - at) / 1e6, (unsigned long long)a,
                       (unsigned long long)n);
        }
}

// A mirror made since the table was built, in a table no command handed to the GPU reads yet: its pool's entries get the
// mirror's delta in place. Where the hero arrives a frame makes 40 to 70 mirrors one by one, each before the draw that
// binds it, and each made the next draw build the whole table again (some 4,500 pools, 4 MiB, 1 to 2 ms, and a new
// buffer from the ninth on, as none is free before the frame's submissions are done): 50 to 160 ms of a frame of 130 to
// 275 ms on a 9950X3D with an RTX 5070. The commands of the part recorded before the mirror was made then read the
// mirror too; the part's prologue fills it before any of them runs. After the part has gone the next mirror builds a
// table anew, as does every other change (a mirror given up, a partial one, a pool the table does not hold whole).
// REKARINA_GMEM_PATCH=0: built again for each mirror, as before.
static uint64_t gmem_patched, gmem_patch_no;

// The layout of the last table built (gmem_snapshot_build): its entries' words, the chunk words that are not 0 (nz: which,
// nzv: their values) and its page tables, in the CPU's memory. The entries follow the mirrors put into the table since
// (gmem_moved), the index depends on the pools alone. id 0: none, or one a failed change left half made. Replay thread.
static struct {
    uint64_t id, made;
    uint32_t *l1, *nz, *nzv, *ew, *pt;   // l1: a scratch of every chunk word, 0 between builds
    size_t ptcap;                        // words
    uint32_t nnz, nsplit;
} GL;

static int gmem_first(const GmemSnap *s, uint64_t a) {   // the first entry that starts at a or after it
    int lo = 1, hi = s->n;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (s->e[mid].lo < a) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

// The entries of a mirror just made get its delta, in s and in the layout's words when s is of that layout: the first of
// them in *from, how many returned, 0 when s does not hold the mirror's pool whole and in host memory.
static int gmem_moved(GmemSnap *s, const VkMemGmemMove *v, int *from) {
    uint64_t at = v->lo;
    int lo = gmem_first(s, at), k = lo;
    while (k < s->n && s->e[k].lo == at && s->e[k].cpu && s->e[k].hi <= v->hi) at = s->e[k++].hi;
    if (at != v->hi) return 0;
    for (int j = lo; j < k; j++) {
        s->e[j].delta = v->delta, s->e[j].cpu = 0, s->e[j].mirror = 1;
        if (GL.id && s->layout == GL.id) {
            uint32_t *w = &GL.ew[j * GMEM_ENTRY_WORDS + 4];
            w[0] = (uint32_t)v->delta, w[1] = (uint32_t)(v->delta >> 32), w[2] = w[3] = 0;   // no read marks: device memory now
        }
    }
    *from = lo;
    return k - lo;
}

static int gmem_patch(VkExec *ex, uint64_t mg, uint64_t gen) {
    static int on = -1;
    if (on < 0) on = rt_knob("GMEM_PATCH", "1");
    GmemSnap *s = GM.cur;
    if (!on || s->mgen == mg || s->handed != vk_sync_handed()) return 0;
    int pinned = GP.on && GP.fence == ex->fence && !GP.unpin;   // the pools' changes wait for the next submission
    if (!pinned && gen - mg != s->gen - s->mgen) return 0;
    uint64_t t0 = sec_begin();
    static VkMemGmemMove v[256];
    int n = vk_mem_gmem_moves(&s->moves, s->mgen, v, 256);
    for (int i = 0; i < n; i++) {
        int lo, k = gmem_moved(s, &v[i], &lo);
        if (!k) { gmem_patch_no++, GL.id = 0; return 0; }   // s->moves is past events s does not hold: built anew
        for (int j = lo; j < lo + k; j++) {
            uint32_t w[4] = {(uint32_t)v[i].delta, (uint32_t)(v[i].delta >> 32), 0, 0};   // no read marks: device memory now
            memcpy(s->gb->map + ((size_t)j * GMEM_ENTRY_WORDS + 4) * 4, w, sizeof w);
        }
    }
    if (n < 0) return 0;
    gmem_patched += (uint64_t)n;
    s->gen += mg - s->mgen, s->mgen = mg;
    GP.mgen = mg;
    sec_end(SEC_GM_PATCH, t0);
    return 1;
}

// The pools' ranges as vk_mem_gmem_table lists them: a scratch, kept from table to table.
static VkMemGmemEnt *gmem_raw_list(void) {
    static VkMemGmemEnt *raw;
    if (!raw && !(raw = malloc(sizeof *raw * GMEM_ENTRIES))) rt_fatal("vk: out of memory (global memory pool table)");
    return raw;
}

// A buffer for a table of tbytes: a kept one, of the given layout (0: none asked for) before any other large enough, else
// a new one with room for 256 more shared chunks. NULL: refused.
static GmemBuf *gmem_buf_take(uint64_t tbytes, uint64_t layout, const char **where) {
    GmemBuf *gb = NULL;
    plat_mutex_lock(&gmem_free_lock);
    for (int any = !layout; any < 2 && !gb; any++)
        for (GmemBuf **pp = &gmem_free; *pp; pp = &(*pp)->next)
            if ((*pp)->cap >= tbytes && (any || (*pp)->layout == layout)) { gb = *pp, *pp = gb->next, gmem_nfree--; break; }
    plat_mutex_unlock(&gmem_free_lock);
    if (gb) return gb;
    if (!(gb = calloc(1, sizeof *gb))) rt_fatal("vk: out of memory (global memory pool table)");
    gb->cap = tbytes + 256ull * GMEM_L2_WORDS * 4;
    // With memory of its own (a card under 9.5 GiB, vk_mem_own_flag) a new buffer is a vkAllocateMemory on the
    // replay thread, 5 to 6 ms for 4 MiB of host-visible video memory, and the tables grow a few KiB with the
    // pools: a 4 GB tour made 34 of them (3.5 to 4.4 MiB), the kept ones each a little too small. Whole MiB plus
    // one more, so a kept buffer takes the next tables; on a larger card too, where each new one took room in the
    // tables' pool (gmem_pool_for) while the kept ones too small for it held theirs.
    gb->cap = ((gb->cap + (1ull << 20) - 1) & ~((1ull << 20) - 1)) + (1ull << 20);
    if (!(gb->buf = gmem_buffer(gb->cap, &gb->alloc, &gb->map, where))) {
        // refused: the kept buffers too small for this table go first (the GPU is done with them: gmem_unref), as
        // memory of the same kind, then what vk_mem_give_back frees
        GmemBuf *kept;
        plat_mutex_lock(&gmem_free_lock);
        kept = gmem_free, gmem_free = NULL, gmem_nfree = 0;
        plat_mutex_unlock(&gmem_free_lock);
        int dropped = 0;
        for (GmemBuf *k = kept, *next; k; k = next, dropped++) {
            next = k->next;
            gmem_buf_destroy(k);
        }
        if (dropped || vk_mem_give_back("the global memory pool table", gb->cap))
            gb->buf = gmem_buffer(gb->cap, &gb->alloc, &gb->map, where);
        if (!gb->buf && dropped && vk_mem_give_back("the global memory pool table", gb->cap))
            gb->buf = gmem_buffer(gb->cap, &gb->alloc, &gb->map, where);
    }
    if (!gb->buf) {
        // refused: the table before stays bound (gmem_snapshot) and the next submission builds again. A 4 GB RTX
        // 3050 ended here on "the global memory pool table (4657152 bytes) could not be allocated" (2026-11-22).
        static volatile int32_t said;
        if (plat_inc32(&said) <= 16)
            rt_log("vk: the global memory pool table (%llu bytes) could not be allocated: the table before stays for this "
                   "submission", (unsigned long long)gb->cap);
        free(gb);
        return NULL;
    }
    memset(gb->map + (size_t)GMEM_L1_BASE * 4, 0, (size_t)GMEM_L1_WORDS * 4);   // every chunk word: none
    if (vk_ctx()->has_buffer_device_address) {
        static PFN_vkGetBufferDeviceAddress bda;
        if (!bda) bda = (PFN_vkGetBufferDeviceAddress)vkGetDeviceProcAddr(vk_ctx()->device, "vkGetBufferDeviceAddress");
        VkBufferDeviceAddressInfo ba = {.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = gb->buf};
        gb->addr = bda ? bda(vk_ctx()->device, &ba) : 0;
    }
    return gb;
}

// The host-memory entries' read marks in gb: their words cleared, their device addresses in words 6 and 7 of the
// layout's entries (0 without marks). s->marks: whether they are read (gmem_read_marks).
static void gmem_marks_begin(GmemSnap *s, GmemBuf *gb) {
    static int64_t marks_until = -2;   // DEBUG-MARKS-UNTIL: REKARINA_GMEM_MARKS_UNTIL=<frame>: tables built after it carry no marks
    if (marks_until == -2) {
        const char *e = cfg_get("REKARINA_GMEM_MARKS_UNTIL");
        marks_until = e && *e ? atoll(e) : -1;
    }
    int cpu = 0;
    for (int k = 1; k < s->n && !cpu; k++) cpu = s->e[k].cpu;
    s->marks = cpu && vk_mem_gmem_read_marks() && gmem_marks_buf(gb) &&
               (marks_until < 0 || __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) <= (uint64_t)marks_until);
    if (s->marks) memset(s->rep, 0, sizeof s->rep);
    for (int k = 1; cpu && k < s->n; k++) {
        if (!s->e[k].cpu) continue;   // only these entries' words are read
        VkDeviceAddress a = 0;
        if (s->marks) {
            memset(gb->mk_map + (size_t)k * GMEM_MARK_PIECES, 0, GMEM_MARK_PIECES * 4);
            a = gb->mk_addr + (VkDeviceAddress)k * GMEM_MARK_PIECES * 4;
        }
        GL.ew[k * GMEM_ENTRY_WORDS + 6] = (uint32_t)a, GL.ew[k * GMEM_ENTRY_WORDS + 7] = (uint32_t)(a >> 32);
    }
}

// The whole layout into gb: the entries, the chunk words (those of gb's last table first back to 0), the page tables.
static void gmem_fill(GmemBuf *gb) {
    uint32_t *m = (uint32_t *)gb->map;
    memcpy(m, GL.ew, GMEM_TABLE_BYTES);
    // Words 4 and 5 of the empty entry 0, whose range holds no address: where a load that finds no entry reads its zeros in the
    // walk without a branch (spv_gmem_cache.c body4), the entry's own first four words.
    m[4] = (uint32_t)gb->addr, m[5] = (uint32_t)(gb->addr >> 32);
    for (uint32_t i = 0; i < gb->nnz; i++) m[GMEM_L1_BASE + gb->nz[i]] = 0;
    for (uint32_t i = 0; i < GL.nnz; i++) m[GMEM_L1_BASE + GL.nz[i]] = GL.nzv[i];
    if (GL.nsplit) memcpy(m + GMEM_L2_BASE, GL.pt, (size_t)GL.nsplit * GMEM_L2_WORDS * 4);
    if (gb->nzcap < GL.nnz && !(gb->nz = realloc(gb->nz, sizeof *gb->nz * (gb->nzcap = GL.nnz))))
        rt_fatal("vk: out of memory (global memory pool table)");
    memcpy(gb->nz, GL.nz, sizeof *GL.nz * GL.nnz);
    gb->nnz = GL.nnz;
}

static void gmem_make_current(GmemSnap *s) {
    plat_mutex_lock(&gmem_free_lock);   // DEBUG-GMEMFAULT
    for (int i = 0; i < GMEM_LIVE_N; i++)
        if (!gmem_live[i]) { gmem_live[i] = s; break; }
    plat_mutex_unlock(&gmem_free_lock);
    if (GM.cur) gmem_unref(GM.cur);
    GM.cur = s;
}

// DEBUG-GMEMVERIFY: a table made from the one before (gmem_next), the first 200: its buffer against the layout's words,
// read back, and its entries against the pools as they are now (fresh: no pool changed since the build).
static void gmem_next_check(const GmemSnap *s, int fresh) {
    static int on = -1, tables, said;
    if (on < 0) on = rt_knob("GMEM_VERIFY", "0");
    if (!on || tables >= 200) return;
    tables++;
    const uint32_t *m = (const uint32_t *)s->gb->map;
    uint64_t bad_e = 0, bad_i = 0, bad_p = 0, n = 0;
    for (uint32_t i = 0; i < GMEM_ENTRIES * GMEM_ENTRY_WORDS; i++) bad_e += m[i] != GL.ew[i] && i != 4 && i != 5;   // (gmem_fill)
    for (uint32_t i = 0; i < GL.nnz; i++) bad_i += m[GMEM_L1_BASE + GL.nz[i]] != GL.nzv[i];
    for (size_t i = 0; i < (size_t)GL.nsplit * GMEM_L2_WORDS; i++) bad_i += m[GMEM_L2_BASE + i] != GL.pt[i];
    if (fresh) {
        VkMemGmemEnt *raw = gmem_raw_list();
        uint64_t gen;
        int nr = vk_mem_gmem_table(raw, GMEM_ENTRIES, &gen), j = 1;
        for (int k = 1; k < s->n && gen == s->gen; k++, n++) {
            const VkMemGmemEnt *e = &s->e[k];
            while (j < nr && raw[j].hi <= e->lo) j++;
            bad_p += j >= nr || raw[j].lo > e->lo || raw[j].hi < e->hi || raw[j].delta != e->delta || !raw[j].cpu != !e->cpu;
        }
    }
    if (tables <= 4 || ((bad_e || bad_i || bad_p) && said++ < 24))
        rt_log("GMEMVERIFY next table %d: %llu entry words and %llu index words differ from the layout, %llu of %llu entries from "
               "the pools", tables, (unsigned long long)bad_e, (unsigned long long)bad_i, (unsigned long long)bad_p,
               (unsigned long long)n);
}

// A mirror made after commands that read the current table have gone to the GPU: gmem_patch may not touch that table any
// more, but only the mirror's entries changed, so the next one is the same layout with their new deltas. A kept buffer
// that held this layout gets the entries of the mirrors made since it was let go, a few words; another one a copy from
// the CPU's memory. Neither lists the pools (the pool lock and some 4,500 records) nor makes the index: of the 1.3 to 1.6
// ms a build took on a player's four-core laptop those were two thirds, up to 13 builds a frame at an arrival. NULL when
// a pool came or went, or a mirror was given up: a build. REKARINA_GMEM_NEXT=0: always a build, as before.
static uint64_t gmem_nexts, gmem_next_few;
static GmemSnap *gmem_next(VkExec *ex, uint64_t mg, uint64_t gen) {
    static int on = -1;
    if (on < 0) on = rt_knob("GMEM_NEXT", "1");
    GmemSnap *c = GM.cur;
    if (!on || !GL.id || c->layout != GL.id || c->mgen == mg) return NULL;
    int pinned = GP.on && GP.fence == ex->fence && !GP.unpin;   // as gmem_patch
    if (!pinned && gen - mg != c->gen - c->mgen) return NULL;
    static VkMemGmemMove v[256];
    uint64_t at = c->moves;
    int n = vk_mem_gmem_moves(&at, c->mgen, v, 256);
    if (n < 0) return NULL;
    uint64_t t0 = sec_begin();
    GmemSnap *s = NULL;
    plat_mutex_lock(&gmem_free_lock);
    if (gmem_snap_free) s = gmem_snap_free, gmem_snap_free = s->next, gmem_snap_nfree--;
    plat_mutex_unlock(&gmem_free_lock);
    if (!s && !(s = malloc(sizeof *s))) return NULL;
    s->next = NULL, s->gb = NULL, s->marks = 0, s->refs = 1;
    s->n = c->n, s->tbytes = c->tbytes, s->built_ns = c->built_ns, s->layout = c->layout;   // the pools as of c's build
    memcpy(s->e, c->e, sizeof *s->e * (size_t)c->n);
    int ok = 1;
    for (int i = 0, from; i < n && ok; i++) ok = gmem_moved(s, &v[i], &from) > 0;
    s->mgen = mg, s->moves = at, s->gen = c->gen + (mg - c->mgen), s->handed = vk_sync_handed();
    const char *where = "kept";
    GmemBuf *gb = ok ? gmem_buf_take(s->tbytes, s->layout, &where) : NULL;
    if (!gb) {   // the layout's words may be ahead of c's entries: made anew before they are used again
        GL.id = 0;
        gmem_unref(s);
        return NULL;
    }
    int had = gb->marks, few = gb->layout == s->layout;
    gmem_marks_begin(s, gb);
    few = few && had == s->marks;
    if (few) {
        static VkMemGmemMove w[256];
        uint64_t from = gb->moves;
        int k = vk_mem_gmem_moves(&from, gb->mgen, w, 256);
        few = k >= 0;
        for (int i = 0; i < k; i++)
            for (int j = gmem_first(s, w[i].lo); j < s->n && s->e[j].lo < w[i].hi; j++)
                memcpy(gb->map + ((size_t)j * GMEM_ENTRY_WORDS + 4) * 4, &GL.ew[j * GMEM_ENTRY_WORDS + 4], 16);
    }
    if (!few) gmem_fill(gb);
    s->gb = gb;
    gmem_make_current(s);
    if (!pinned) GP.fence = ex->fence, GP.unpin = 0;
    GP.mgen = mg;
    gmem_nexts++, gmem_next_few += (uint64_t)few;
    sec_end(SEC_GM_PATCH, t0);
    gmem_next_check(s, !pinned);
    return s;
}

static GmemSnap *gmem_snapshot_(VkExec *ex);
static GmemSnap *gmem_snapshot(VkExec *ex) {
    GmemSnap *s = gmem_snapshot_(ex);
    if (__builtin_expect(vk_uc_on_, 0) && s) gmem_check(s, ex->fence);
    return s;
}

static GmemSnap *gmem_snapshot_(VkExec *ex) {
    uint64_t mg = vk_mem_gmem_mgen(), gen = vk_mem_gmem_gen();
    if (GP.on < 0) GP.on = rt_knob("GMEM_PIN",
#ifdef GAME_OOT
                                   "1"
#else
                                   "0"
#endif
                                   );
    if (GM.cur && (GM.cur->gen == gen || (GP.on && GP.fence == ex->fence && GP.mgen == mg && !GP.unpin) ||
                   (GP.refused && GP.refused == ex->fence))) {
        if (GP.fence != ex->fence) GP.fence = ex->fence, GP.mgen = mg, GP.unpin = 0;   // the submission's first use
        return GM.cur;
    }
    if (GM.cur && (gmem_patch(ex, mg, gen) || gmem_next(ex, mg, gen))) return GM.cur;
    static uint64_t by_pools;   // DEBUG-GMEMTIME: builds because a pool came or went; the rest: a mirror's other changes
    by_pools += GM.cur && gen - mg != GM.cur->gen - GM.cur->mgen;
    GP.fence = ex->fence, GP.mgen = mg, GP.unpin = 0;
    {   // DEBUG-GMEMTIME: the cost of the table's rebuilds
        static uint64_t n, ns, mx;
        uint64_t t0 = plat_now_ns(), sec0 = sec_begin();
        GmemSnap *s = gmem_snapshot_build(gen);
        sec_end(SEC_GM_BUILD, sec0);
        uint64_t dt = plat_now_ns() - t0;
        vk_spike.gmem += dt;   // DEBUG-SPIKE
        n++, ns += dt;
        if (dt > mx) mx = dt;
        if (n % 64 == 0)
            rt_log("GMEMTIME %llu rebuilds (%llu as a pool came or went), %.3f ms each, %.3f ms at most; %llu mirrors put into "
                   "a table in place, %llu not; %llu tables made from the one before, %llu of them by their changed entries alone",
                   (unsigned long long)n, (unsigned long long)by_pools, ns / 1e6 / (double)n, mx / 1e6,
                   (unsigned long long)gmem_patched, (unsigned long long)gmem_patch_no, (unsigned long long)gmem_nexts,
                   (unsigned long long)gmem_next_few);
        // no memory for a new table: the one before stays, pinned for this submission (GP), so the next draws of it
        // do not ask again; a pool created since is not in it (its global memory reads find no entry for that frame)
        if (!s && GM.cur) {
            GP.refused = ex->fence;
            return GM.cur;
        }
        if (!s) rt_fatal("vk: the global memory pool table could not be allocated, and there is none before it");
        return s;
    }
}
static GmemSnap *gmem_snapshot_build(uint64_t gen) {
    {   // DEBUG-GMEMREFUSE: REKARINA_GMEM_REFUSE_FRAMES=<n>: a new table is refused for n presents after each one made,
        // as when its buffer cannot be allocated (the table before stays): that path on any PC, and the pool table
        // check's positive control (gmem_check)
        static int64_t nf = -1;
        static uint64_t made_at;
        if (nf < 0) {
            const char *v = cfg_get("REKARINA_GMEM_REFUSE_FRAMES");
            nf = v ? atoll(v) : 0;
        }
        uint64_t f = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
        if (nf > 0 && GM.cur && f - made_at < (uint64_t)nf) return NULL;
        made_at = f;
    }
    // Nothing is allocated per table but its buffer: the snapshot comes from the kept ones (gmem_unref) and the scratch
    // (raw, the page tables pt, l1, nz, ew) stays from table to table. A 16 GB laptop with its memory nearly full
    // (2.0.0-rc.12, a tester's log, the Market at night) took 6.1 ms a rebuild where the parts below took 1.6: the
    // rest went to the fresh 256 KiB snapshot (calloc), the 1.9 MiB of page tables and their frees, pages Windows had
    // to find and zero at every one of 700 rebuilds a minute. Only e[0..n) of a snapshot is read (gmem_report,
    // gmem_check), so a kept one is not cleared.
    GmemSnap *s = NULL;
    plat_mutex_lock(&gmem_free_lock);
    if (gmem_snap_free) s = gmem_snap_free, gmem_snap_free = s->next, gmem_snap_nfree--;
    plat_mutex_unlock(&gmem_free_lock);
    if (!s) s = malloc(sizeof *s);
    VkMemGmemEnt *raw = gmem_raw_list();
    if (!s) rt_fatal("vk: out of memory (global memory pool table)");
    s->next = NULL, s->gb = NULL, s->n = 0, s->tbytes = 0, s->layout = 0;
    GL.id = 0;   // its words are about to be another table's
    s->built_ns = plat_now_ns();   // DEBUG-USECHECK (gmem_check)
    uint64_t gt0 = plat_now_ns();   // DEBUG-GMEMTIME
    s->mgen = vk_mem_gmem_mgen(), s->moves = vk_mem_gmem_moves_at(), s->handed = vk_sync_handed();
    uint64_t sec0 = sec_begin();
    int n = vk_mem_gmem_table(raw, GMEM_ENTRIES, &s->gen);
    sec_end(SEC_GM_LIST, sec0);
    uint64_t gt1 = plat_now_ns();
    // The smallest piece size, from 2 MiB up, at which the split guest pools fit the table; none: left whole.
    uint64_t piece = 0;
    for (uint64_t g = GMEM_PIECE; g <= (1ull << 40) && !piece; g <<= 1) {
        uint64_t c = (uint64_t)n;
        for (int k = 1; k < n; k++)
            if (raw[k].cpu || raw[k].mirror) c += (raw[k].hi - 1) / g - raw[k].lo / g;
        if (c <= GMEM_ENTRIES) piece = g;
    }
    // What the ranges point at: the GPU's own memory (a device pool's memory, or a mirror: mirror 1) or host memory (an
    // import buffer, cpu 1), whose every access crosses PCIe. Logged with the first table and again each time the host
    // share has grown by 64 MiB (the first 24 times), so a player's log shows how much of what the kernels can reach lies
    // in host memory.
    uint64_t kb[3] = {0}, kn[3] = {0};   // device pools, mirrors, import buffers
    for (int k = 1; k < n; k++) {
        int kind = raw[k].cpu ? 2 : raw[k].mirror ? 1 : 0;
        kn[kind]++, kb[kind] += raw[k].hi - raw[k].lo;
    }
    s->e[0] = raw[0];
    s->n = 1;
    for (int k = 1; k < n; k++)
        for (uint64_t lo = raw[k].lo, hi; lo < raw[k].hi && s->n < GMEM_ENTRIES; lo = hi) {
            hi = raw[k].hi;
            if ((raw[k].cpu || raw[k].mirror) && piece && (lo / piece + 1) * piece < hi) hi = (lo / piece + 1) * piece;
            s->e[s->n++] = (VkMemGmemEnt){lo, hi, raw[k].delta, raw[k].cpu, raw[k].mirror};
        }
    s->refs = 1;
    // The index: the chunk words (entries are disjoint, so a chunk one entry holds whole has no other), giving each
    // shared chunk a page table, then the pages of the shared chunks. l1 is a scratch of the whole chunk range, zero
    // between tables; nz lists the words this table sets.
    if (!GL.l1 && (!(GL.l1 = calloc(GMEM_L1_WORDS, 4)) || !(GL.nz = malloc((size_t)GMEM_L1_WORDS * 4)) ||
                   !(GL.nzv = malloc((size_t)GMEM_L1_WORDS * 4)) || !(GL.ew = malloc(GMEM_TABLE_BYTES))))
        rt_fatal("vk: out of memory (global memory pool table)");
    uint32_t *l1 = GL.l1, *nz = GL.nz, *ew = GL.ew;
    uint32_t nnz = 0, nsplit = 0;
    for (int k = 1; k < s->n; k++) {
        uint64_t lo = s->e[k].lo, hi = s->e[k].hi < GMEM_INDEX_END ? s->e[k].hi : GMEM_INDEX_END;
        for (uint64_t c = lo >> GMEM_HINT_SHIFT; lo < hi && c <= (hi - 1) >> GMEM_HINT_SHIFT; c++) {
            uint64_t cs = c << GMEM_HINT_SHIFT, ce = cs + (1ull << GMEM_HINT_SHIFT);
            if (lo <= cs && hi >= ce) l1[c] = (uint32_t)k, nz[nnz++] = (uint32_t)c;
            else if (!(l1[c] & GMEM_SPLIT)) l1[c] = GMEM_SPLIT | nsplit++, nz[nnz++] = (uint32_t)c;
        }
    }
    s->tbytes = ((uint64_t)GMEM_L2_BASE + (uint64_t)nsplit * GMEM_L2_WORDS) * 4;
    size_t ptn = (size_t)nsplit * GMEM_L2_WORDS + 1;
    if (ptn > GL.ptcap) {
        free(GL.pt);
        GL.ptcap = ptn + 256u * GMEM_L2_WORDS;
        if (!(GL.pt = malloc(GL.ptcap * 4))) rt_fatal("vk: out of memory (global memory pool table)");
    }
    uint32_t *pt = GL.pt;
    memset(pt, 0, ptn * sizeof *pt);
    uint64_t unaligned = 0;
    for (int k = 1; k < s->n; k++) {
        uint64_t lo = s->e[k].lo, hi = s->e[k].hi < GMEM_INDEX_END ? s->e[k].hi : GMEM_INDEX_END;
        for (uint64_t c = lo >> GMEM_HINT_SHIFT; lo < hi && c <= (hi - 1) >> GMEM_HINT_SHIFT; c++) {
            if (!(l1[c] & GMEM_SPLIT)) continue;
            uint64_t cs = c << GMEM_HINT_SHIFT, ce = cs + (1ull << GMEM_HINT_SHIFT);
            uint64_t a = lo > cs ? lo : cs, e = hi < ce ? hi : ce;
            uint32_t *t = pt + (size_t)(l1[c] & ~GMEM_SPLIT) * GMEM_L2_WORDS;
            for (uint64_t pg = a >> 12; pg <= (e - 1) >> 12; pg++) t[pg & (GMEM_L2_WORDS - 1)] = (uint32_t)k;
            if ((a | e) & 0xfff) unaligned++;   // a page two entries share goes to the later one
        }
    }
    uint64_t gt2 = plat_now_ns();   // DEBUG-GMEMTIME
    memset(ew, 0, GMEM_TABLE_BYTES);
    for (int k = 1; k < GMEM_ENTRIES; k++) ew[k * GMEM_ENTRY_WORDS] = ew[k * GMEM_ENTRY_WORDS + 1] = ~0u;
    for (int k = 1; k < s->n; k++) {
        uint32_t *w = &ew[k * GMEM_ENTRY_WORDS];
        w[0] = (uint32_t)s->e[k].lo, w[1] = (uint32_t)(s->e[k].lo >> 32);
        w[2] = (uint32_t)s->e[k].hi, w[3] = (uint32_t)(s->e[k].hi >> 32);
        w[4] = (uint32_t)s->e[k].delta, w[5] = (uint32_t)(s->e[k].delta >> 32);
    }
    const char *where = "kept";
    GmemBuf *gb = gmem_buf_take(s->tbytes, 0, &where);
    if (!gb) {   // refused: the table before stays bound (gmem_snapshot) and the next submission builds again
        for (uint32_t i = 0; i < nnz; i++) l1[nz[i]] = 0;
        s->refs = 1, gmem_unref(s);   // back to the kept snapshots
        return NULL;
    }
    for (uint32_t i = 0; i < nnz; i++) GL.nzv[i] = l1[nz[i]];
    GL.nnz = nnz, GL.nsplit = nsplit, s->layout = GL.id = ++GL.made;
    gmem_marks_begin(s, gb);
    uint64_t gt3 = plat_now_ns();   // DEBUG-GMEMTIME
    gmem_fill(gb);
    uint32_t *m = (uint32_t *)gb->map;
    {   // DEBUG-GMEMVERIFY: REKARINA_GMEM_VERIFY=1: the first 400 tables walked as the shaders walk them (the chunk word,
        // then the page word of a shared chunk) at every page of every entry and at its last byte; an address whose
        // walk names another entry is logged (the first 24). REKARINA_GMEM_CACHE=2 keeps a range by the entry's start
        // and end, which holds only if every address inside them walks to that entry.
        static int on = -1, tables, said;
        if (on < 0) on = rt_knob("GMEM_VERIFY", "0");
        if (on && tables < 400) {
            tables++;
            uint64_t walked = 0, wrong = 0;
            for (int k = 1; k < s->n; k++) {
                uint64_t lo = s->e[k].lo, hi = s->e[k].hi < GMEM_INDEX_END ? s->e[k].hi : GMEM_INDEX_END;
                for (uint64_t a = lo, next; a < hi; a = next) {
                    next = ((a >> 12) + 1) << 12;   // the next page's start, and the last byte after the last page
                    if (next >= hi) next = a < hi - 1 ? hi - 1 : hi;
                    uint32_t wd = l1[a >> GMEM_HINT_SHIFT];
                    if (wd & GMEM_SPLIT) wd = pt[(size_t)(wd & ~GMEM_SPLIT) * GMEM_L2_WORDS + ((a >> 12) & (GMEM_L2_WORDS - 1))];
                    walked++;
                    if (wd != (uint32_t)k) {
                        wrong++;
                        if (said++ < 24)
                            rt_log("GMEMVERIFY table %d: address %#llx in entry %d [%#llx, %#llx) walks to entry %u [%#llx, %#llx)",
                                   tables, (unsigned long long)a, k, (unsigned long long)s->e[k].lo,
                                   (unsigned long long)s->e[k].hi, wd, wd < (uint32_t)s->n ? (unsigned long long)s->e[wd].lo : 0ull,
                                   wd < (uint32_t)s->n ? (unsigned long long)s->e[wd].hi : 0ull);
                    }
                }
            }
            if (tables <= 4 || wrong) rt_log("GMEMVERIFY table %d: %d entries, %llu addresses walked, %llu to another entry",
                                            tables, s->n - 1, (unsigned long long)walked, (unsigned long long)wrong);
        }
    }
    for (uint32_t i = 0; i < nnz; i++) l1[nz[i]] = 0;
    s->gb = gb;
    {   // DEBUG-GMEMTIME: where a rebuild's time goes
        static uint64_t tn, ta, tb, tc, td;
        uint64_t gt4 = plat_now_ns();
        tn++, ta += gt1 - gt0, tb += gt2 - gt1, tc += gt3 - gt2, td += gt4 - gt3;
        if (tn % 64 == 0)
            rt_log("GMEMSPLIT %llu rebuilds: pool list %.3f ms, index %.3f, entries %.3f, copy to the buffer %.3f (%llu KiB)",
                   (unsigned long long)tn, ta / 1e6 / (double)tn, tb / 1e6 / (double)tn, tc / 1e6 / (double)tn, td / 1e6 / (double)tn,
                   (unsigned long long)(s->tbytes >> 10));
    }
    {   // DEBUG-GMEMDUMP: REKARINA_GMEM_DUMP=<path>: the first table's words, for checking the index offline
        static int done, looked;
        static const char *dp;
        if (!looked) dp = cfg_get("REKARINA_GMEM_DUMP"), looked = 1;
        if (dp && !done && s->n > 1000) {
            FILE *f = fopen(dp, "wb");
            if (f) fwrite(m, 1, s->tbytes, f), fclose(f), done = 1;
        }
    }
    gmem_make_current(s);
    static int said;
    if (!said++)
        rt_log("vk: global memory pool table: %d entries from %d ranges, guest pools split every %llu KiB (pool generation "
               "%llu), %u chunks shared by entries, %llu boundaries inside a page, %s; rebuilt when the pools change",
               s->n - 1, n - 1, (unsigned long long)(piece >> 10), (unsigned long long)s->gen, nsplit,
               (unsigned long long)unaligned, where);
    static uint64_t host_said;
    static int host_lines;
    if (host_lines < 24 && (host_lines == 0 || kb[2] >= host_said + (64ull << 20))) {
        host_lines++, host_said = kb[2];
        rt_log("vk: global memory pool table kinds: device pools %llu (%llu MiB), mirrors in video memory %llu (%llu MiB), "
               "host memory %llu (%llu MiB)%s", (unsigned long long)kn[0], (unsigned long long)(kb[0] >> 20),
               (unsigned long long)kn[1], (unsigned long long)(kb[1] >> 20), (unsigned long long)kn[2],
               (unsigned long long)(kb[2] >> 20), s->marks ? ", read marks on the host memory ones" : "");
    }
    return s;
}

// Completion thread: the entries of table s whose bits are set in acc count as written by the GPU; adjacent guest
// entries are reported as one range.
// Under shadow storage each guest entry goes alone (vk_mem_shadow_gmem_written merges the pieces a submission recorded
// as pending, which are entries).
static void gmem_report(GmemSnap *s, const uint32_t acc[GMEM_ENTRIES / 32], uint64_t fence) {
    uint64_t lo = 0, hi = 0;
    int shadow = vk_mem_shadow_on();
    for (int w = 0; w <= GMEM_ENTRIES / 32; w++)
        for (uint32_t m = w < GMEM_ENTRIES / 32 ? acc[w] : 1; m; m &= m - 1) {
            int e = w < GMEM_ENTRIES / 32 ? w * 32 + __builtin_ctz(m) : 0;   // past the end: report the last run
            if (e > 0 && e < s->n && !s->e[e].cpu) {
                __atomic_fetch_add(&GM.dev_writes, 1, __ATOMIC_RELAXED);
                if (s->e[e].mirror) vk_mem_gmem_written(s->e[e].lo, s->e[e].hi);
                static int logged;
                if (logged++ < ((rt_trace & RT_TRACE_GFX) ? 256 : 4))
                    rt_log("vk: global memory writes reached the device copy of guest range %#llx..%#llx",
                           (unsigned long long)s->e[e].lo, (unsigned long long)s->e[e].hi);
                continue;
            }
            if (!shadow && e > 0 && e < s->n && s->e[e].lo == hi && hi) {   // continues the run
                hi = s->e[e].hi;
                continue;
            }
            if (hi) {
                if (shadow) vk_mem_shadow_gmem_written(lo, hi, fence);
                else vk_gpu_written(lo, hi - lo);
                vk_mem_gmem_host_written(lo, hi);
                __atomic_fetch_add(&GM.writes, 1, __ATOMIC_RELAXED);
                static int logged;   // the first ones always, more with REKARINA_TRACE=gfx
                if (logged++ < ((rt_trace & RT_TRACE_GFX) ? 256 : 16))
                    rt_log("vk: global memory writes reached guest range %#llx..%#llx", (unsigned long long)lo,
                           (unsigned long long)hi);
            }
            lo = hi = 0;
            if (e > 0 && e < s->n) lo = s->e[e].lo, hi = s->e[e].hi;
        }
}

// Completion thread: the host-memory entries of table s whose read marks a kernel set ask for mirrors
// (vk_mem_gmem_host_read), each once per table: an entry whose pool stays in host memory (refused for room, or left
// there by host_read_drain's rules) would be marked again by every submission that reads it, and the replay thread
// would look it up at every one: rep keeps the reported ones, until the next table, built when the pools change. A mark
// is cleared once read. The mark's address stays in the table as long as the GPU may read it. Until 2.0.12-rc.31 a
// reported entry's was cleared there (words 6 and 7), so that later walks store nothing, and a kernel that read one
// half of the address before that and the other after it stored its mark at the low half alone. The device was lost: on
// GTX 1650 cards, whose ranges stay in host memory for want of room, so that their kernels mark at every walk ("write
// invalid" at 0x2d367000, 0x38071000, 0xcf87a000 and 0xfa3c2000 with every buffer from 0x2e0200000 up; the driver's crash
// dump names a store of a compute shader; 2026-12-08 to -18). What is reported is the
// runs of marked 64 KiB pieces from the entry's start (the last one to the entry's end), not the whole entry.
static void gmem_read_marks(GmemSnap *s) {
    if (!s->marks || !s->gb || !s->gb->mk_map) return;
    uint64_t t0 = plat_now_ns();
    volatile uint32_t *mk = s->gb->mk_map;
    int asked = 0, again = 0;
    for (int k = 1; k < s->n; k++) {
        if (!s->e[k].cpu) continue;
        volatile uint32_t *pw = mk + (size_t)k * GMEM_MARK_PIECES;
        uint32_t set = 0;
        for (int j = 0; j < GMEM_MARK_PIECES; j++)
            if (pw[j]) pw[j] = 0, set |= 1u << j;
        if (!set) continue;
        uint32_t bit = 1u << (k & 31);
        if (__atomic_fetch_or(&s->rep[k >> 5], bit, __ATOMIC_RELAXED) & bit) {
            again++;
            continue;
        }
        uint64_t lo = s->e[k].lo, hi = s->e[k].hi;
        while (set) {   // each run of marked pieces as one range
            int a = __builtin_ctz(set), b = a;
            while (b + 1 < GMEM_MARK_PIECES && (set >> (b + 1) & 1)) b++;
            set &= ~((2u << b) - (1u << a));   // bits a..b (2u << 31 is 0: a..31)
            uint64_t plo = lo + ((uint64_t)a << 16), phi = b == GMEM_MARK_PIECES - 1 ? hi : lo + ((uint64_t)(b + 1) << 16);
            if (phi > hi) phi = hi;
            if (plo >= phi) continue;
            asked++;
            vk_mem_gmem_host_read(plo, phi);
        }
    }
    vk_mem_gmem_marks_read(asked, again, plat_now_ns() - t0);
}

// Completion thread: the logs of one submission, one per table it used; then they go back to the ring.
static void gmem_done(void *arg) {
    GmemPend *p = arg;
    for (int i = 0; i < p->n; i++) {
        GmemUse *u = &p->v[i];
        if (u->slot != GMEM_NO_LOG) {
            uint32_t acc[GMEM_ENTRIES / 32];
            memcpy(acc, GM.lmap + (size_t)u->slot * GMEM_LOG_BYTES, sizeof acc);   // a few wide reads of the log
            gmem_report(u->snap, acc, p->fence);
            __atomic_store_n(&GM.busy[u->slot], 0, __ATOMIC_RELEASE);
        }
        gmem_read_marks(u->snap);
        gmem_unref(u->snap);
    }
    vk_mem_shadow_gmem_done(p->fence);   // shadow storage: the pieces recorded as pending that no log showed written
    free(p->v);
    free(p);
}

static int gmem_logs_init(void) {
    if (GM.lmap) return 1;
    if (GM.failed) return 0;
    const char *where = "";
    if (!(GM.lbuf = gmem_buffer((VkDeviceSize)GMEM_LOGS * GMEM_LOG_BYTES, &GM.lalloc, &GM.lmap, &where))) {
        GM.failed = 1;
        rt_log("vk: global memory write logs could not be allocated: writes through loaded addresses are not reported");
        return 0;
    }
    rt_log("vk: global memory write logs: %d in a ring, %s", GMEM_LOGS, where);
    return 1;
}

static void gmem_shutdown(VkCtx *c) {   // after the last submission completed (vk_backend_shutdown order)
    if (GM.lbuf) vmaDestroyBuffer(c->vma, GM.lbuf, GM.lalloc);
    if (GM.cur) gmem_unref(GM.cur);
    if (GM.logs) rt_log("vk: global memory: %llu write logs, %llu guest ranges and %llu device entries reported written, %llu logs unread",
                        (unsigned long long)GM.logs, (unsigned long long)GM.writes, (unsigned long long)GM.dev_writes,
                        (unsigned long long)GM.full);
    GM.lbuf = VK_NULL_HANDLE, GM.lalloc = NULL, GM.lmap = NULL, GM.cur = NULL;
}

// The submission's use of table s: its log (zeroed when the submission first uses s) and a reference to s until its
// fence.
static GmemUse *gmem_use(VkExec *ex, GmemSnap *s) {
    if (!GM.pend || GM.pend_fence != ex->fence) {   // the first use of this submission: read at its fence
        GM.pend = calloc(1, sizeof *GM.pend);
        if (!GM.pend) rt_fatal("vk: out of memory (global memory write logs)");
        GM.pend_fence = GM.pend->fence = ex->fence;
        vk_completion_add(ex->fence, gmem_done, GM.pend);
    }
    GmemPend *p = GM.pend;
    for (int i = p->n - 1; i >= 0; i--)
        if (p->v[i].snap == s) return &p->v[i];
    if (p->n == p->cap) {
        p->cap = p->cap ? p->cap * 2 : 4;
        p->v = realloc(p->v, sizeof *p->v * (size_t)p->cap);
        if (!p->v) rt_fatal("vk: out of memory (global memory write logs)");
    }
    GmemUse u = {GMEM_NO_LOG, s, VK_NULL_HANDLE, 0};
    if (gmem_logs_init()) {
        for (uint32_t k = 0; k < GMEM_LOGS; k++) {
            uint32_t i = (GM.next + k) % GMEM_LOGS;
            if (!__atomic_load_n(&GM.busy[i], __ATOMIC_ACQUIRE)) { u.slot = i; break; }
        }
        if (u.slot == GMEM_NO_LOG) {
            static int said;
            if (!said++) rt_log("vk: all %d global memory write logs are in flight: some writes are not reported", GMEM_LOGS);
            GM.full++;
        }
    }
    if (u.slot == GMEM_NO_LOG) {
        memset(scratch(ex, GMEM_LOG_BYTES, &u.sbuf, &u.soff), 0, GMEM_LOG_BYTES);
    } else {
        GM.next = u.slot + 1;
        GM.busy[u.slot] = 1;
        memset(GM.lmap + (size_t)u.slot * GMEM_LOG_BYTES, 0, GMEM_LOG_BYTES);
    }
    __atomic_add_fetch(&s->refs, 1, __ATOMIC_RELAXED);
    p->v[p->n++] = u;
    if (!GM.logs++) rt_log("vk: first draw or dispatch with a global memory write log (submission %llu)", (unsigned long long)ex->fence);
    return &p->v[p->n - 1];
}

// The descriptor of the pool table (which 0) or of the submission's write log (which 1) for the draw or dispatch
// being bound.
static VkDescriptorBufferInfo gmem_info(VkExec *ex, int which) {
    if (vk_par_worker) {
        RS.volatile_ = 1;
        return gmem_par[which];
    }
    uint64_t g0 = CSB.on > 0 ? plat_now_ns() : 0;   // DEBUG-CSBIND
    vk_mem_gmem_sync();   // the mirrors the table points into hold the CPU's writes (once per submission)
    uint64_t g1 = g0 ? plat_now_ns() : 0;
    GmemSnap *s = gmem_snapshot(ex);
    uint64_t g2 = g0 ? plat_now_ns() : 0;
    GmemUse *u = gmem_use(ex, s);
    if (g0) {
        uint64_t g3 = plat_now_ns();
        __atomic_add_fetch(&CSB.g_sync, g1 - g0, __ATOMIC_RELAXED);
        __atomic_add_fetch(&CSB.g_snap, g2 - g1, __ATOMIC_RELAXED);
        __atomic_add_fetch(&CSB.g_use, g3 - g2, __ATOMIC_RELAXED);
        __atomic_add_fetch(&CSB.g_n, 1, __ATOMIC_RELAXED);
    }
    RS.volatile_ = 1;   // the table and the log are this submission's: never skipped as a repeat of another build
    if (which == 0) return (VkDescriptorBufferInfo){s->gb->buf, 0, s->tbytes};
    uint64_t g4 = g0 ? plat_now_ns() : 0;
    vk_mem_shadow_gmem_record(ex->fence);   // shadow storage: the pieces such stores reached before are pending
    vk_mem_gmem_writeback();   // the shader may store: the mirror pieces stores reached before go back to guest memory
    if (g0) __atomic_add_fetch(&CSB.g_wb, plat_now_ns() - g4, __ATOMIC_RELAXED);
    if (u->slot == GMEM_NO_LOG) return (VkDescriptorBufferInfo){u->sbuf, u->soff, GMEM_LOG_BYTES};
    return (VkDescriptorBufferInfo){GM.lbuf, (VkDeviceSize)u->slot * GMEM_LOG_BYTES, GMEM_LOG_BYTES};
}
#endif

// DEBUG-POOLTAB (REKARINA_POOLTAB=1): the storage buffers of draws whose shaders read the texture pool, once per address:
// where the buffer is, and its first words. The shaders take their texture handles from such tables (vk_texpool.c).
static void pooltab_log(VkExec *ex, int st, const GfxShaderRes *r, uint32_t binding) {
    int ubo, slot = ssbo_slot(r, st, &ubo);
    uint64_t addr = 0, size = 0;
    if (slot >= 0 && slot < 16) {
        const p_bind_buf *b = ubo ? &ex->ubo[st][slot] : &ex->ssbo[st][slot];
        addr = b->addr, size = b->size;
    } else if (ubo_ptr_res(r)) addr = ubo_ptr(ex, st, r);
    static uint64_t seen[512];
    static volatile int32_t n;
    int m = n < 512 ? n : 512;
    for (int i = 0; i < m; i++)
        if (seen[i] == (addr ^ (uint64_t)binding << 48)) return;
    if (m == 512) return;
    seen[__atomic_fetch_add(&n, 1, __ATOMIC_RELAXED) & 511] = addr ^ (uint64_t)binding << 48;
    VkMemSpan sp;
    char line[1024];
    size_t o = 0;
    line[0] = 0;
    if (addr && vk_mem_resolve(addr, 256, &sp)) {
        const uint32_t *w = (const uint32_t *)(uintptr_t)addr;
        for (int i = 0; i < 64; i++) o += (size_t)snprintf(line + o, sizeof line - o, " %x", w[i]);
    }
    rt_log("pooltab: frame %llu stage %d binding %u slot %d ubo %d cb %d+%#x addr %#llx size %#llx:%s",
           (unsigned long long)gfx_counters.frames, st, binding, slot, ubo, r->cbuf_slot, r->handle * 4,
           (unsigned long long)addr, (unsigned long long)size, o ? line : " not backed");
}

static VkDescriptorBufferInfo ssbo_info(VkExec *ex, int st, const GfxShaderRes *r, int written) {
    if (!__atomic_load_n(&LIM.ubo_max, __ATOMIC_ACQUIRE)) limits_init();
    uint64_t max = LIM.sbo_max, align = LIM.sbo_align;
    VkDescriptorBufferInfo bi;
#ifdef GAME_NS2
    if (r->cbuf_slot == GFX_CB_GMEM) {
        if (vk_tail_watch & 1) vk_sync_tail_loose("memory at addresses it loads");
        return gmem_info(ex, r->handle == 1);
    }
#endif
    int ubo, slot = ssbo_slot(r, st, &ubo);
    p_bind_buf up = {0};
    const p_bind_buf *b = NULL;
    if (slot >= 0 && slot < 16) b = ubo ? &ex->ubo[st][slot] : &ex->ssbo[st][slot];
    else if (ubo_ptr_res(r)) up.addr = ubo_ptr(ex, st, r), b = &up;   // size 0: up to the end of the backing
    if (b) {
        // vk_caps.c: shaders translated for sbuf_align address the buffer from its address rounded down to it.
        uint64_t lead = vk_caps.sbuf_align ? b->addr & (vk_caps.sbuf_align - 1) : 0;
        if (bind_range(ex, b->addr - lead, b->size ? b->size + lead : 0, align, max, ubo ? VK_MUSE_UBO : VK_MUSE_SSBO,
                       written, &bi)) {
            if (written && bi.buffer != VK_NULL_HANDLE) note_written(ex, b->addr - lead, bi.range, bind_owned, written == 2);
            return bi;
        }
        if (b->addr) warn_once(W_SSBO_ALIGN, "storage buffer %#llx is not backed or not aligned: a zero buffer is bound",
                               (unsigned long long)b->addr);
    } else {
        warn_once(W_SSBO_SLOT, "a storage buffer whose address is at c%d+%#x (stage %d) is not replayed: a zero buffer is bound",
                  r->cbuf_slot, r->handle * 4, st);
    }
    return zero_info(max);
}

// ---- feedback loops (maxwell.md 1.9, vk.h VkCtx.feedback)
// TotK's G-buffer and terrain shaders sample targets of the pass that renders them, at their own pixel, after earlier
// draws of the pass wrote them (albedo, normals, R32F linear depth). Maxwell reads see those writes; in Vulkan the read
// is undefined without a barrier, and on the RX 9070 it showed as dark screen-aligned blocks on the island ground
// and hid a companion's sage spirit. Before a draw whose fragment shader samples an attachment of
// the open pass that a draw or clear of the pass wrote since the pass began or the last barrier:
// - VK_FEEDBACK_LAYOUT: the image is learned (VkTexImage.fb_learned; it has the feedback usage since its creation), the
//   pass restarts once with it in ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT, and from then on its passes attach it in that
//   layout, its descriptors carry that layout, the draws that sample it use a pipeline with the feedback flag
//   (VkPipeState.feedback) and a by-region barrier precedes such a draw. In OoT the colour targets only: a depth target has
//   not the usage, and a draw that samples what the pass wrote of it takes the restart (vk_device.c feedback_depth).
// - VK_FEEDBACK_RESTART: the pass ends and restarts behind the full barrier (vk_exec_pass_begin).
static int in_fbl(const VkExec *ex, VkImage img) {
    for (int i = 0; i < ex->nfbl; i++)
        if (ex->fbl_img[i] == img) return 1;
    return 0;
}

// The image and the levels [l0, l1) and layers [a0, a1) a texture's view covers.
typedef struct { VkImage image; uint32_t l0, l1, a0, a1; } SubRange;

static SubRange sub_of(const VkTexImage *img, const view_t *v, int hv) {
    SubRange r = {img->image, 0, img->levels, 0, img->layers};
    if (hv && v->set_levels) r.l0 = v->base_level, r.l1 = v->base_level + (v->nlevels ? v->nlevels : img->levels);
    if (hv && v->set_layers) r.a0 = v->min_layer, r.a1 = v->min_layer + (v->nlayers ? v->nlayers : img->layers);
    return r;
}

// Attachment slots of the open pass (bit 8 depth) whose subresource r covers.
static uint32_t attached_as(const VkExec *ex, const SubRange *r) {
    uint32_t m = 0;
    if (!r->image) return 0;
    for (uint32_t i = 0; i < 9; i++) {
        const VkExecTarget *t = i < 8 ? &ex->color[i] : &ex->depth;
        if ((i < 8 && i >= ex->pass_ncolor) || t->image != r->image) continue;
        if (t->level < r->l0 || t->level >= r->l1) continue;
        if (!t->is3d && (t->base_layer + t->layers <= r->a0 || t->base_layer >= r->a1)) continue;
        m |= 1u << i;
    }
    return m;
}

// REKARINA_TEX_MEMO (tex_info, feedback_scan): 0 off, 1 on, 2 (=check) computes every hit again and stops on a difference.
static int td_mode(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = cfg_value("REKARINA_TEX_MEMO");
        on = !strcmp(e, "check") ? 2 : strcmp(e, "0") != 0;
    }
    return on;
}

// The subresource a texture handle samples, per handle, kept while its slot resolves the same (slot_still): a draw's
// texture bindings change the whole-scan memo below, but the handles they bind were mostly looked up before, in this
// pass or an earlier one. Direct-mapped.
#define FM_N 8192
typedef struct { uint64_t h, tok; uint32_t gen; SubRange r; } FmEnt;
static _Thread_local FmEnt *FM;   // FM_N entries: rec_tables

static SubRange sampled_sub(uint64_t h) {   // texture lock held
    view_t v;
    int hv;
    const VkTexImage *img = vk_texture_by_id_locked((int)(h & 0xfffff), &v, &hv);
    return img ? sub_of(img, &v, hv) : (SubRange){0};
}

static int tu_on(void);
static uint64_t tu_hits;   // answers kept under a chunk's limit and used again: texture bindings and the scan's
// The same under a chunk's limit (TU, below): kept for that limit only.
#define FU_N 256
typedef struct { uint64_t h, tok, lim; uint32_t gen; SubRange r; } FuEnt;
static _Thread_local FuEnt *FU;
// Attachments of the open pass the fragment shader fs samples; kept while the shader, the texture bindings and the
// pass stay the same.
static uint32_t feedback_scan(VkExec *ex, const GfxShader *fs) {
    if (ex->fb_fs == fs && ex->fb_serial == ex->tex_serial && ex->fb_pass == ex->pass_serial) return ex->fb_sampled;
    const GfxShaderRes *res;
    int n = gfx_shader_resources(fs, GFX_RES_TEX, &res);
    uint32_t m = 0, gen = vk_texture_slots_gen();   // before any lookup
    int memo = td_mode(), locked = 0;
    for (int r = 0; r < n; r++) {
        // Bound slots (0..127) only. The bindless pool arrays have slot -1 and tens of thousands of descriptors: walking
        // them is many empty iterations per scan and finds nothing, since no bound slot backs them.
        if (res[r].slot < 0) continue;
        int count = res[r].count ? res[r].count : 1;
        if (count > 128 - res[r].slot) count = 128 - res[r].slot;
        for (int k = 0; k < count; k++) {
            int slot = res[r].slot + k;
            uint64_t h = ex->tex[NVN_STAGE_FS][slot];
            if (!h) continue;
            if (__builtin_expect(!FM, 0)) rec_tables();
            typeof(FM[0]) *f = &FM[(h * 0x9E3779B97F4A7C15ull) >> 51];
            // (a chunk whose limit leaves out a write at the slot's storage neither takes nor keeps a memo: vk_texture.c
            // "lookups as of a place")
            int clean = vk_texture_asof_clean((int)(h & 0xfffff));
            if (memo && clean && f->h == h && slot_still(&f->gen, f->tok, h, gen)) {
                if (memo == 2) {
                    if (!locked) vk_texture_lock(), locked = 1;
                    SubRange c = sampled_sub(h);
                    if (rk_neq(&c, &f->r, sizeof c))
                        rt_fatal("vk_exec: feedback memo of handle %#llx differs from a lookup", (unsigned long long)h);
                }
                m |= attached_as(ex, &f->r);
                continue;
            }
            if (memo == 1 && clean && tds_mode()) {   // what another thread looked up (shm_fm), without the lock
                SubRange sr;
                uint64_t tk;
                if (shm_get(shm_fm, h, h, gen, &tk, &sr, sizeof sr)) {
                    m |= attached_as(ex, &sr);
                    *f = (typeof(*f)){.h = h, .tok = tk, .gen = gen, .r = sr};
                    continue;
                }
            }
            FuEnt *u = NULL;
            uint64_t lim = 0;
            if (memo && !clean && tu_on()) {
                if (__builtin_expect(!FU, 0) && !(FU = calloc(FU_N, sizeof *FU))) rt_fatal("vk: out of memory for a recording thread's tables");
                lim = vk_texture_asof_limit();
                u = &FU[(h * 0x9E3779B97F4A7C15ull) >> 56];
                if (u->h == h && u->lim == lim && slot_still(&u->gen, u->tok, h, gen)) {
                    m |= attached_as(ex, &u->r);
                    __atomic_fetch_add(&tu_hits, 1, __ATOMIC_RELAXED);
                    if (memo == 2) {
                        uint64_t t0 = u->tok;
                        view_t kv;
                        int khv;
                        const VkTexImage *ki = by_id_try(h, &kv, &khv, &locked);
                        SubRange kr = ki ? sub_of(ki, &kv, khv) : (SubRange){0};
                        if (memcmp(&kr, &u->r, sizeof kr) && token_of(h) == t0)
                            rt_fatal("vk_exec: the feedback scan's answer for handle %#llx under limit %llu differs from a lookup",
                                     (unsigned long long)h, (unsigned long long)lim);
                    }
                    continue;
                }
            }
            uint64_t tok = token_of(h);   // before the lookup
            view_t sv;
            int shv;
            const VkTexImage *simg = by_id_try(h, &sv, &shv, &locked);
            SubRange sr = simg ? sub_of(simg, &sv, shv) : (SubRange){0};
            m |= attached_as(ex, &sr);
            if (u) *u = (FuEnt){.h = h, .tok = tok, .lim = lim, .gen = gen, .r = sr};
            if (tok && clean) *f = (typeof(*f)){.h = h, .tok = tok, .gen = gen, .r = sr};
            else if (!u) f->h = 0;
            if (tok && clean && tds_mode() && locked) shm_put(shm_fm, h, tok, gen, &sr, sizeof sr);   // (writers hold the lock)
        }
    }
    if (locked) vk_texture_unlock();
    ex->fb_fs = fs, ex->fb_serial = ex->tex_serial, ex->fb_pass = ex->pass_serial, ex->fb_sampled = m;
    return m;
}

// DEBUG-FBDRAWS: REKARINA_FEEDBACK_LOG=1: how many draws a frame sample an attachment of their own pass (m) and one written
// before them in it (d); mesh draws (mesh 1), which no feedback scan looks at otherwise, in counts of their own.
static uint64_t target_copies_n;  // copies of a pass's targets so far (copies_take)
static uint32_t fb_mesh_dirty;   // DEBUG-FBDRAWS (one recording thread's worth of truth: a count, no rule)
static void feedback_count(VkExec *ex, uint32_t m, uint32_t d, int mesh) {
    static int on = -1;
    static uint64_t n[2][6], f0;
    if (on < 0) on = rt_knob("FEEDBACK_LOG", "0") != 0;
    if (!on) return;
    const int dw = (ex->pipe.ds.dt && ex->pipe.ds.dw) || ex->pipe.ds.st;
    if (m & 0x100) __atomic_fetch_add(&n[mesh][0], 1, __ATOMIC_RELAXED);
    if (m & 0x100 && dw) __atomic_fetch_add(&n[mesh][1], 1, __ATOMIC_RELAXED);
    if (d & 0x100) __atomic_fetch_add(&n[mesh][2], 1, __ATOMIC_RELAXED);
    if (m & 0xff) __atomic_fetch_add(&n[mesh][3], 1, __ATOMIC_RELAXED);
    if (d & 0xff) __atomic_fetch_add(&n[mesh][4], 1, __ATOMIC_RELAXED);
    if (ex->pass_w >= 600 && ((m & 0x100) || dw)) {
        // reads of the depth after mesh draws of the same pass wrote it, and mesh draws that write the scene's depth
        if (mesh && dw) __atomic_store_n(&fb_mesh_dirty, ex->pass_serial + 1, __ATOMIC_RELAXED), __atomic_fetch_add(&n[1][5], 1, __ATOMIC_RELAXED);
        else if (m & 0x100 && __atomic_load_n(&fb_mesh_dirty, __ATOMIC_RELAXED) == ex->pass_serial + 1) __atomic_fetch_add(&n[0][5], 1, __ATOMIC_RELAXED);
    }
    uint64_t f = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED), o = __atomic_load_n(&f0, __ATOMIC_RELAXED);
    if (f >= o + 300 && __atomic_compare_exchange_n(&f0, &o, f, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
        double span = (double)(f - o);
        double v[2][6];
        for (int k = 0; k < 2; k++) for (int i = 0; i < 6; i++) v[k][i] = (double)__atomic_exchange_n(&n[k][i], 0, __ATOMIC_RELAXED) / span;
        rt_log("FBCOUNT frame %llu: draws a frame that read their pass's depth %.1f, writing it as well %.2f, after the pass wrote it %.2f, after a "
               "mesh draw wrote it %.2f; its colour %.2f, after the pass wrote it %.2f; mesh draws %.1f, writing it as well %.2f, after the pass "
               "wrote it %.2f, writing the scene's depth at all %.1f; its colour %.2f, after the pass wrote it %.2f; copies of targets %.2f",
               (unsigned long long)f, v[0][0], v[0][1], v[0][2], v[0][5], v[0][3], v[0][4], v[1][0], v[1][1], v[1][2], v[1][5], v[1][3], v[1][4],
               (double)__atomic_exchange_n(&target_copies_n, 0, __ATOMIC_RELAXED) / span);
    }
}

// ---- the draws that read what they write (REKARINA_TARGET_COPY; vk_target_copy.c)
//
// Most draws of the lit scene read the depth of their pass and only test against it. A few test it, write it and read it at
// once: what the prepass leaves out, an object that fades in for one (none or one a frame in most places, 37 in a view over the
// lake; four materials in the benchmark's places). And three to five draws a frame read a colour target they write: the scene's
// once, the faces of a small cube, a 130 x 130 picture.
// AMD's cards keep a target compressed, the depth in tiles with a hierarchy over them (HTILE), colours in blocks with their
// keys (DCC), and their texture unit reads both as they are. A tile that is being written has its words and its entry of
// different moments, and what is read from it is garbage in a block of 8 x 8 pixels: the dark blocks on an RX 9070 in the other
// game. (Mesa's RADV has a switch for a game that does this in the general layout: radv_disable_tc_compat_htile_general.) The
// feedback layout prevents that by taking the compression from the target: for the depth that was the scene's early test
// (vk_device.c feedback_depth), and on Windows the mere usage takes it from every target.
// So such a draw samples a copy instead. The depth's is taken before the first of them in a pass of the game's and kept for
// the ones after it: the game puts no barrier between them, so nothing promises any of them the depth of the one before,
// on its own console neither. A colour's is taken for each draw, which may blend by hand over the one before.
// A chunk of a draw stretch takes its own depth copy (into the same image: the chunks run in their order on the card)
// unless the pass had one before the stretch.
// On other cards these draws may read the target itself, but each that writes the depth ended the pass and began it again
// behind a full barrier, for the depth the one before had written: over the lake 40 times a frame, where the copy leaves 5
// (an RTX 5070 at 1080 lines: 4.4 against 4.7 ms of GPU time and 5.9 against 6.8 ms of the replay thread's a frame). There the
// copy is for frames with DEPTH_COPY_MANY of them or more, counted in the frame before: for one or two a restart costs less.
#define DEPTH_COPY_MANY 4
#define COLOUR_COPIES_MOST 32            // a frame: past them a draw reads the target itself
enum { TC_DEPTH = 1, TC_COLOUR = 2, TC_MANY = 4 };   // TC_MANY: the depth only where a frame has many such draws
static _Thread_local struct { VkImage of; TargetCopy *c; } tc_now[TARGET_COPY_MOST];   // what the draw being recorded samples in
static _Thread_local int tc_n;                                                          // place of its pass's targets

static int target_copy_mode(void) {
    static int on = -1;
    if (on < 0) {
        const VkCtx *c = vk_ctx();
        const char *e = cfg_get("REKARINA_TARGET_COPY");
        const int set = e && *e && strcmp(e, "auto");
#ifdef GAME_OOT
        const int o = set ? atoi(e) & 7 : c->feedback == VK_FEEDBACK_LAYOUT ? (c->feedback_depth ? 0 : TC_DEPTH)
                    : hw_pol.feedback_layout ? TC_DEPTH | TC_COLOUR : TC_DEPTH | TC_MANY;
#else
        const int o = set ? atoi(e) & 7 : 0;
        (void)c;
#endif
        static uint8_t said;
        if (!__atomic_exchange_n(&said, 1, __ATOMIC_RELAXED))
            rt_log("vk_exec: draws that read what they write sample %s (REKARINA_TARGET_COPY=%s)",
                   !(o & 3) ? "the target itself" : (o & 3) == 3 ? "a copy of it" : o & TC_MANY ? "a copy of the depth in frames with several" : "a copy of the depth",
                   set ? e : "auto");
        on = o;
    }
    return on;
}

// A draw that writes the depth it reads is here: whether the frame before had many of them.
static int depth_copy_many(void) {
    static uint64_t frame, n, before;   // the frame counted, its such draws so far, those of the frame before (a race may lose one)
    const uint64_t f = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    uint64_t was = __atomic_load_n(&frame, __ATOMIC_RELAXED);
    if (was != f && __atomic_compare_exchange_n(&frame, &was, f, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
        const uint64_t c = __atomic_exchange_n(&n, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&before, was + 1 == f ? c : 0, __ATOMIC_RELAXED);
    }
    __atomic_fetch_add(&n, 1, __ATOMIC_RELAXED);
    return __atomic_load_n(&before, __ATOMIC_RELAXED) >= DEPTH_COPY_MANY;
}
static int colour_copy_room(void) {
    static uint64_t frame, n;
    const uint64_t f = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    if (__atomic_exchange_n(&frame, f, __ATOMIC_RELAXED) != f) __atomic_store_n(&n, 0, __ATOMIC_RELAXED);
    if (__atomic_fetch_add(&n, 1, __ATOMIC_RELAXED) < COLOUR_COPIES_MOST) return 1;
    static uint8_t once;
    if (!__atomic_exchange_n(&once, 1, __ATOMIC_RELAXED))
        rt_log("vk_exec: more than %d draws in a frame read the colour they write: the rest reads the target itself", COLOUR_COPIES_MOST);
    return 0;
}

// The copies of the targets that the draw being recorded (its pipeline state in ex->pipe) reads (m, feedback_scan) and
// writes; those not there yet are taken now, between two halves of the pass. Returns the attachments a copy stands for.
static uint32_t copies_take(VkExec *ex, uint32_t m) {
    const int mode = target_copy_mode();
    const VkPipeState *s = &ex->pipe;
    uint32_t w = 0, got = 0;
    if (!(mode & 3)) return 0;
    if (mode & TC_DEPTH && m & 0x100 && s->ds.dt && s->ds.dw && (!(mode & TC_MANY) || depth_copy_many())) w = 0x100;
    if (mode & TC_COLOUR && m & 0xff)
        for (uint32_t i = 0; i < ex->pass_ncolor; i++)
            if (m >> i & 1 && vk_pipeline_target_wmask(s, (int)i)) w |= 1u << i;
    w &= ~ex->fbl_mask;
    if (!w) return 0;
    TargetCopyJob j = {0};
    int depth_new = 0;
    for (uint32_t left = w; left;) {
        const uint32_t i = (uint32_t)__builtin_ctz(left);
        const VkExecTarget *t = i < 8 ? &ex->color[i] : &ex->depth;
        uint32_t same = 1u << i;   // one image may be several targets of the pass: the faces of a cube
        for (uint32_t k = 0; k < 9; k++)
            if (m >> k & 1 && (k < 8 ? &ex->color[k] : &ex->depth)->image == t->image) same |= 1u << k;
        left &= ~same;
        if (!t->img || t->img->image != t->image || t->is3d || t->blocks) continue;
        TargetCopy *c = NULL;
        if (i == 8 && ex->dcopy && ex->dcopy_pass == ex->pass_serial && ex->dcopy_of == t->image && ex->dcopy_img == target_copy_handle(ex->dcopy)) {
            c = ex->dcopy;
        } else {
            if (i < 8 && !colour_copy_room()) continue;
            if (!(c = target_copy_image(t->img))) continue;
            j.from[j.n] = t->image, j.to[j.n++] = c;
            depth_new |= i == 8;
        }
        tc_now[tc_n].of = t->image, tc_now[tc_n++].c = c;
        got |= same;
    }
    if (j.n) {
        const int kept = !depth_new && ex->dcopy && ex->dcopy_pass == ex->pass_serial;
        if (vk_par_worker) {
            vk_exec_par_restart_with(ex, target_copies_record, &j);
        } else {
            vk_exec_pass_end(ex);
            target_copies_record(ex, &j);
            ex->barrier_at = ex->recorded;   // the full barrier behind the copies is the pass's
            vk_exec_pass_begin(ex);
        }
        if (depth_new) {
            for (int i = 0; i < tc_n; i++)
                if (tc_now[i].of == ex->depth.image) ex->dcopy = tc_now[i].c;
            ex->dcopy_of = ex->depth.image, ex->dcopy_img = target_copy_handle(ex->dcopy), ex->dcopy_pass = ex->pass_serial;
        } else if (kept) {
            ex->dcopy_pass = ex->pass_serial;
        }
        vk_exec_frame.target_copies += (uint64_t)j.n;
        __atomic_fetch_add(&target_copies_n, (uint64_t)j.n, __ATOMIC_RELAXED);
    }
    return got;
}

// The view of a copy for a resource whose handle names the target itself (tex_info).
static void target_copy_swap(const GfxShaderRes *r, uint64_t h, VkDescriptorImageInfo *out) {   // texture lock held
    view_t v;
    int hv;
    const VkTexImage *img = vk_texture_by_id_locked((int)(h & 0xfffff), &v, &hv);
    for (int i = 0; img && i < tc_n; i++) {
        if (tc_now[i].of != img->image) continue;
        ViewKey k;
        VkImageViewCreateInfo ci;
        VkImageViewUsageCreateInfo use;
        if (!sampled_view_setup(img, &v, hv, r->type, 0, &k, &ci, &use) || ci.subresourceRange.aspectMask & VK_IMAGE_ASPECT_STENCIL_BIT) return;
        VkImageView view = target_copy_view(tc_now[i].c, &ci);
        if (view) out->imageView = view, out->imageLayout = VK_IMAGE_LAYOUT_GENERAL;
        return;
    }
}

// Before the pipeline lookup of a draw with fragment shader fs: learns and restarts as the mode says. Returns the
// sampled attachments in the feedback layout (the pipeline's feedback flag and feedback_barrier).
static uint32_t feedback_prepare(VkExec *ex, const GfxShader *fs) {
    int mode = vk_ctx()->feedback;
    tc_n = 0;
    if (mode == VK_FEEDBACK_OFF || !fs || !ex->in_pass) return 0;
    uint32_t m = feedback_scan(ex, fs);
    if (__builtin_expect(m & 0xff || (m && ex->pipe.ds.dt && ex->pipe.ds.dw), 0)) m &= ~copies_take(ex, m);
    uint32_t d = m & ex->fb_dirty;
    if (d) vk_exec_frame.fb_draws++;
    feedback_count(ex, m, d, 0);
    if (d & ~(mode == VK_FEEDBACK_LAYOUT ? ex->fbl_mask : 0)) {
        if (mode == VK_FEEDBACK_LAYOUT)
            for (uint32_t i = 0; i < 9; i++) {
                const VkExecTarget *t = i < 8 ? &ex->color[i] : &ex->depth;
                if ((d >> i & 1) && t->img && t->img->fb_usage) ((VkTexImage *)t->img)->fb_learned = 1;
            }
        if (vk_par_worker) {
            vk_exec_par_restart(ex);   // a chunk's own pass, in the layout it has: the learned layout comes with the next pass
        } else {
            const int copied = ex->dcopy && ex->dcopy_pass == ex->pass_serial;
            vk_exec_pass_end(ex);
            vk_exec_pass_begin(ex);   // learned targets now in the feedback layout; the full barrier cleared fb_dirty
            if (copied) ex->dcopy_pass = ex->pass_serial;   // still the game's same pass
        }
        vk_exec_frame.fb_restarts++;
    }
    return mode == VK_FEEDBACK_LAYOUT ? m & ex->fbl_mask : 0;
}

// By-region barrier inside the pass: earlier attachment writes become visible to this draw's fragment shader reads.
static void feedback_barrier(VkExec *ex) {
    VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                           .srcStageMask = VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                                           VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                           .srcAccessMask = VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                           .dstStageMask = VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT,
                           .dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .dependencyFlags = VK_DEPENDENCY_BY_REGION_BIT,
                           .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(ex->cb, &di);
    ex->recorded++;
    ex->fb_dirty = 0;
    vk_exec_frame.fb_barriers++;
}

// Marks the attachments the draw with state s writes: colour targets with a nonzero effective write mask, depth with
// depth writes or the stencil test on.
static void feedback_written(VkExec *ex, const VkPipeState *s) {
    if (vk_ctx()->feedback == VK_FEEDBACK_OFF) return;
    if (ex->depth.image && !(ex->fb_dirty & 0x100) && ((s->ds.dt && s->ds.dw) || s->ds.st)) ex->fb_dirty |= 0x100;
    for (uint32_t i = 0; i < ex->pass_ncolor; i++)
        if (ex->color[i].image && !(ex->fb_dirty >> i & 1) && vk_pipeline_target_wmask(s, (int)i)) ex->fb_dirty |= 1u << i;
}

// DEBUG-FBDRAWS: REKARINA_FEEDBACK_LOG=1: every kind of draw that samples an attachment of its own pass, once: which of
// them (bit 8 the depth), which the pass wrote before it, and what the draw writes itself.
static void feedback_told(VkExec *ex, const GfxShader *fs, const VkPipeState *s) {
    static int on = -1;
    static struct { uint64_t fs; uint32_t how; } seen[256];
    static volatile int32_t n;
    if (on < 0) on = rt_knob("FEEDBACK_LOG", "0") != 0;
    if (!on || !fs || !ex->in_pass) return;
    const uint32_t m = feedback_scan(ex, fs);
    if (!m) return;
    uint32_t w = (s->ds.dt && s->ds.dw) || s->ds.st ? 0x100 : 0;
    for (uint32_t i = 0; i < ex->pass_ncolor; i++)
        if (ex->color[i].image && vk_pipeline_target_wmask(s, (int)i)) w |= 1u << i;
    const uint32_t how = m | (ex->fb_dirty & m) << 9 | (w & 0x103) << 18;
    uint64_t k;
    memcpy(&k, gfx_shader_key(fs), 8);
    int have = __atomic_load_n(&n, __ATOMIC_ACQUIRE);
    for (int i = 0; i < have && i < 256; i++)
        if (seen[i].fs == k && seen[i].how == how) return;
    if (have >= 256) return;
    const int at = plat_inc32(&n) - 1;
    if (at >= 256) return;
    seen[at].fs = k, seen[at].how = how;
    rt_log("FBDRAW fs %016llx samples %#x of its pass, written before it %#x, writes %#x (depth test %d write %d func %d stencil %d), pass %ux%u, "
           "%u colours of format %d, depth format %d, frame %llu%s", (unsigned long long)__builtin_bswap64(k), m, ex->fb_dirty & m, w, (int)s->ds.dt, (int)s->ds.dw,
           (int)s->ds.df, (int)s->ds.st, ex->pass_w, ex->pass_h, ex->pass_ncolor, (int)ex->pass_color[0], (int)ex->pass_depth,
           (unsigned long long)__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED), vk_par_worker ? " (a chunk)" : "");
}

static void tex_info_full(VkExec *ex, const GfxShaderRes *r, uint64_t h, int storage, int separate,
                          VkDescriptorImageInfo *out, VkImage *image);

VkImageView vk_exec_pool_view(const VkTexImage *img, const view_t *v, int hv, uint16_t rtype) {
    return get_view(NULL, img, v, hv, rtype, 0);
}

void vk_exec_pool_dummies(VkImageView *view_2d, VkImageView *view_2d_array, VkSampler *samp) {
    dummies_init();
    *view_2d = Z.img[DV_2D].view, *view_2d_array = Z.img[DV_2D_ARRAY].view, *samp = Z.samp;
}

// Sampled-texture descriptors per (handle, resource type, separate), kept while nothing they derive from changed: the
// slot's resolution and texture entry (slot_still) and the samplers (vk_sampler_gen); the layout is set again on every
// hit from the images in the feedback layout (in_fbl of the image kept with it). The first binding of a slot in a submission (vk_texture_epoch) still makes the slot lookup
// for its storage check; a re-upload writes the same image, so the descriptor stays. Draws bind the same textures
// thousands of times a frame (15,000 lookups a frame in the monsters fight); a hit skips the slot lookup, the view key
// with its hash probe and the sampler lookup. Storage images, which note their binding per submission, are
// not kept. Direct-mapped; texture lock held. REKARINA_TEX_MEMO=0 turns it off; =check computes every hit again and stops
// on a difference.
#define TD_N 8192
typedef struct {
    uint64_t h, tok;
    uint32_t gen, epoch, sgen;
    uint16_t type;
    uint8_t separate, valid;
    VkImage image;
    VkDescriptorImageInfo out;
} TdEnt;
static _Thread_local TdEnt *TD;   // TD_N entries: rec_tables

// The recording threads' tables (shader_tab, FM, TD; 2.3 MiB), made by a thread at its first use. As thread-local
// arrays every thread of the process carried them, the game's own threads and every worker: the static TLS was 3.04
// MiB (the .tls section of the 2.0.7-rc.12 map), which each thread got and touched when it started (the loader and glibc
// copy and clear a thread's whole TLS block), and which glibc takes out of a thread's stack (platform linux.c
// plat_thread_new_ex). Now only the replay thread and the chunk recorders hold them.
static void rec_tables(void) {
    if (!shader_tab) shader_tab = calloc(SHADER_SETS, sizeof *shader_tab);
    if (!FM) FM = calloc(FM_N, sizeof *FM);
    if (!TD) TD = calloc(TD_N, sizeof *TD);
    if (!shader_tab || !FM || !TD) rt_fatal("vk: out of memory for a recording thread's tables");
}

// bind_resources_ leaves the texture lock to the lookups (td_lock: its flag): a descriptor taken from the memo below
// needs none (the slot's token and the generations are read unlocked, as bind_sig and answers_for read them; a slot
// registered again meanwhile is ordered after this draw, and what it replaced lives until the submission being
// recorded is done). Every draw took the lock for its texture bindings, so the threads that record the chunks of a
// draw stretch (vk_exec.c) queued up behind one another on it. Other callers hold the lock themselves (td_lock NULL).
static typeof(TD[0]) *td_all[32];   // DEBUG-WHONAMES: every thread's memo
static volatile int32_t td_all_n;
static _Thread_local int td_listed;
static _Thread_local int *td_lock;
#define TD_LOCK() do { if (td_lock && !*td_lock) vk_texture_lock(), *td_lock = 1; } while (0)

// DEBUG-WHONAMES (the device fault report): cached views and descriptor memos of the image
void vk_exec_draw_who_names(uint64_t image) {
    VkImage im = (VkImage)(uintptr_t)image;
    rt_log("  view cache: %s", views_by_image.klen && nvn_hm_get(&views_by_image, &im) ? "holds views of it" : "none");
    int n = td_all_n < 32 ? td_all_n : 32, hits = 0;
    for (int t = 0; t < n; t++)
        for (int i = 0; i < TD_N; i++) {
            const typeof(TD[0]) *m = &td_all[t][i];
            if (!m->valid || (uint64_t)(uintptr_t)m->image != image) continue;
            if (hits++ < 8)
                rt_log("  descriptor memo of thread %d: handle %#llx token %#llx (now %#llx) generation %u (now %u) epoch %u (now %u)",
                       t, (unsigned long long)m->h, (unsigned long long)m->tok, (unsigned long long)token_of(m->h), m->gen,
                       vk_texture_slots_gen(), m->epoch, vk_texture_epoch());
        }
    rt_log("  descriptor memos: %d entries of %d threads hold it", hits, n);
}

// A memo hit's per-submission storage check (the slot's first binding in a submission) on a thread that records the
// chunks of a draw stretch: the slot is queued here, lock-free, and the replay thread checks the queued slots at the
// join (vk_exec_par_join, before the part and its uploads are submitted), under one hold of the texture lock and with
// each one's "as of" limit. The draw keeps the memo's descriptor either way: the check re-uploads into the same image.
// So the chunk threads no longer take the texture lock for these (about a thousand checks a frame; the replay thread
// waited 0.3 ms a frame for chunk threads' holds, RL_TEX). REKARINA_CHUNK_TEXCHECK=0: the chunk checks for itself.
#define TCHK_N 16384
static struct { uint32_t id; uint64_t asof; } tchk[TCHK_N];
static volatile uint32_t tchk_n;
static volatile uint64_t tchk_queued, tchk_full, chunk_miss_locks;   // REKARINA_TRACE=perf
static volatile uint64_t tds_hits, tds_misses, tds_hold_cuts;   // the shared memo and the short holds (below), racy counts
static uint64_t tchk_drained, tchk_drains, tchk_ns[2], tchk_cnt[2];   // [1]: read ahead
static int tchk_on(void) {
    static int on = -1;
    if (on < 0) on = rt_knob("CHUNK_TEXCHECK", "1");
    return on;
}
static int tchk_push(uint64_t h) {
    uint32_t i = __atomic_fetch_add(&tchk_n, 1, __ATOMIC_RELAXED);
    if (i >= TCHK_N) {
        __atomic_fetch_add(&tchk_full, 1, __ATOMIC_RELAXED);
        return 0;
    }
    tchk[i].id = (uint32_t)(h & 0xfffff), tchk[i].asof = vk_texture_asof_limit();
    __atomic_fetch_add(&tchk_queued, 1, __ATOMIC_RELAXED);
    return 1;
}
// vk_exec_par_join, on the replay thread once every chunk is done (their pushes are ordered before their done flags)
void vk_exec_draw_tchk_drain(void) {
    uint32_t n = __atomic_load_n(&tchk_n, __ATOMIC_ACQUIRE);
    if (!n) return;
    if (n > TCHK_N) n = TCHK_N;
    uint64_t t0 = plat_now_ns();
    // Two hundred slots a join, each with its texture's record elsewhere in memory: read ahead (REKARINA_TCHK_PREFETCH=0: not).
    void vk_texture_prefetch(int id, int ahead);
    static int pf_mode = -1;
    if (pf_mode < 0) pf_mode = rt_knob("TCHK_PREFETCH", "1");
    int pf = RT_KNOB_ON(pf_mode);
    vk_texture_lock();
    uint64_t was = vk_texture_asof_limit();
    for (uint32_t i = 0; i < n; i++) {
        if (pf) {
            if (i + 12 < n) vk_texture_prefetch((int)tchk[i + 12].id, 1);
            if (i + 6 < n) vk_texture_prefetch((int)tchk[i + 6].id, 0);
        }
        vk_texture_asof(tchk[i].asof);
        vk_texture_by_id_locked((int)tchk[i].id, NULL, NULL);
    }
    vk_texture_asof(was);
    vk_texture_unlock();
    __atomic_store_n(&tchk_n, 0, __ATOMIC_RELEASE);
    tchk_drained += n, tchk_drains++;
    tchk_ns[pf] += plat_now_ns() - t0, tchk_cnt[pf] += n;
}
void vk_exec_draw_tchk_log(void) {
    rt_log("perf: chunk texture lookups: storage checks left to the replay thread %llu (%.1f per join, %llu queue full), "
           "texture lock taken by a chunk for a memo miss or an uncached binding %llu; shared memo %llu hits, %llu misses; "
           "holds ended after a texture binding %llu; a queued check took %.0f ns, read ahead %.0f; answers kept under a chunk's limit %llu",
           (unsigned long long)tchk_queued, tchk_drains ? (double)tchk_drained / (double)tchk_drains : 0.0,
           (unsigned long long)tchk_full, (unsigned long long)chunk_miss_locks, (unsigned long long)tds_hits,
           (unsigned long long)tds_misses, (unsigned long long)tds_hold_cuts,
           tchk_cnt[0] ? (double)tchk_ns[0] / (double)tchk_cnt[0] : 0.0, tchk_cnt[1] ? (double)tchk_ns[1] / (double)tchk_cnt[1] : 0.0,
           (unsigned long long)__atomic_exchange_n(&tu_hits, 0, __ATOMIC_RELAXED));
    memset(tchk_ns, 0, sizeof tchk_ns), memset(tchk_cnt, 0, sizeof tchk_cnt);
    tchk_queued = tchk_full = chunk_miss_locks = 0, tchk_drained = tchk_drains = 0, tds_hits = tds_misses = tds_hold_cuts = 0;
}

// ---- the shared descriptor memo (TDS; REKARINA_TEX_MEMO_SHARED=0: each thread its own, as before)
// A second level behind each thread's memo (TD): what one thread resolved under the texture lock, another takes without
// the lock while the same conditions hold (the slot's token and generation, the sampler generation; the per-submission
// storage check stays per thread, or queued for a chunk thread, as on a TD hit). The threads that record the chunks of a
// draw stretch each kept a memo of their own and resolved under the lock what another thread had resolved a moment
// before, and the replay thread waited for those holds: 4.5 s of a 175 s tour behind chunk threads in tex_info_lookup_
// (the lock-holder record, 2026-11-17). Entries are written with the texture lock held (writers are serialized by it) and read
// under a sequence word: an odd word (a write in progress) or one that moved during the read is a miss.
#define TDS_N 16384
typedef struct {
    uint64_t h, tok;
    uint32_t gen, epoch, sgen;
    uint16_t type;
    uint8_t separate;
    VkImage image;
    VkDescriptorImageInfo out;
} TdsEnt;
static struct { volatile uint32_t seq; TdsEnt e; } TDS[TDS_N];

static int tds_mode(void) {
    static int on = -1;
    if (on < 0) on = rt_knob("TEX_MEMO_SHARED", "1");
    return on;
}

static inline uint32_t tds_idx(uint64_t h, uint16_t type, int separate) {
    return (uint32_t)((h * 0x9E3779B97F4A7C15ull ^ (uint64_t)type << 7 ^ (uint64_t)separate) >> 50);   // 14 bits: TDS_N
}

// 1 with *o filled when the entry for (h, type, separate) holds under generation gen and sampler generation sg.
static int tds_get(uint64_t h, uint16_t type, int separate, uint32_t sg, uint32_t gen, TdsEnt *o) {
    typeof(TDS[0]) *s = &TDS[tds_idx(h, type, separate)];
    uint32_t q = __atomic_load_n(&s->seq, __ATOMIC_ACQUIRE);
    if (!q || (q & 1)) return 0;
    memcpy(o, (const void *)&s->e, sizeof *o);
    __atomic_thread_fence(__ATOMIC_ACQUIRE);
    if (__atomic_load_n(&s->seq, __ATOMIC_RELAXED) != q) return 0;
    return o->h == h && o->type == type && o->separate == separate && o->sgen == sg && slot_still(&o->gen, o->tok, h, gen);
}

static void tds_put(uint64_t h, uint16_t type, int separate, uint64_t tok, uint32_t gen, uint32_t ep, uint32_t sg, VkImage image,
                    const VkDescriptorImageInfo *out) {   // texture lock held
    typeof(TDS[0]) *s = &TDS[tds_idx(h, type, separate)];
    uint32_t q = __atomic_load_n(&s->seq, __ATOMIC_RELAXED);
    __atomic_store_n(&s->seq, q + 1, __ATOMIC_RELAXED);
    __atomic_thread_fence(__ATOMIC_RELEASE);
    TdsEnt e = {.h = h, .tok = tok, .gen = gen, .epoch = ep, .sgen = sg, .type = type, .separate = (uint8_t)separate,
                .image = image, .out = *out};
    memcpy((void *)&s->e, &e, sizeof e);
    __atomic_store_n(&s->seq, q + 2, __ATOMIC_RELEASE);
}

static void tex_info_lookup_(VkExec *ex, const GfxShaderRes *r, uint64_t h, int storage, int separate,
                             VkDescriptorImageInfo *out, int *memo_hit);

// A memo hit's per-submission storage check of slot h: nothing to do when the slot was already checked and noted as
// drawn in this submission (by any thread: vk_texture_by_id_fast, no lock); else a chunk leaves it to the replay
// thread (tchk) and the replay thread does it under the texture lock. Each slot's first binding in a submission took
// the lock in every thread that bound it, and the chunks queued it for the replay thread again and again: at the
// Market's square the replay waited behind tex_info_lookup_ 753 times in 5,200 frames (REKARINA_LOCKMAP, 2026-11-18).
static void memo_storage_check(uint64_t h) {
    int hit;
    vk_texture_by_id_fast((int)(h & 0xfffff), NULL, NULL, &hit);
    if (hit) return;
    if (vk_par_worker && tchk_on() && tchk_push(h)) return;
    TD_LOCK();
    vk_texture_by_id_locked((int)(h & 0xfffff), NULL, NULL);
}

static void tex_info_lookup(VkExec *ex, const GfxShaderRes *r, uint64_t h, int storage, int separate,
                            VkDescriptorImageInfo *out) {
    int hit = 0;
    tex_info_lookup_(ex, r, h, storage, separate, out, &hit);
    // DEBUG-LIVECHECK: the view a draw binds, from the memo or from a lookup
    if (__builtin_expect(vk_live_check_on(), 0) && h && out->imageView &&
        vk_live_check_use((uint64_t)(uintptr_t)out->imageView, hit ? "a draw's texture binding (descriptor memo)"
                                                                     : "a draw's texture binding (lookup)", h)) {
        extern _Thread_local int vk_par_worker;
        void vk_texture_slot_log(int id);
        rt_log("LIVE CHECK: the binding: handle %#llx type %#x storage %d, %s, slot token now %#llx, generation %u, epoch %u",
               (unsigned long long)h, r->type, storage, vk_par_worker ? "recorded in a chunk" : "recorded by the replay",
               (unsigned long long)token_of(h), vk_texture_slots_gen(), vk_texture_epoch());
        vk_texture_slot_log((int)(h & 0xfffff));
    }
}

// What a chunk resolved under its limit, kept by its thread for that limit, submission and slot token only. A stretch
// binds the frame's targets (the shadow maps, the scene's depth) for draw after draw while the replay thread already
// records later passes into them, so each of those bindings took the texture lock for a whole lookup, a good half of all
// the lock's takes by chunks. A write recorded before the limit cannot be added later, so the answer stays the same
// while the slot's token does. REKARINA_TEX_MEMO_ASOF=0: as before.
typedef struct {
    uint64_t h, tok, lim;
    uint32_t gen, epoch, sgen;
    uint16_t type;
    uint8_t separate;
    VkImage image;
    VkDescriptorImageInfo out;
} TuEnt;
#define TU_N 256
static _Thread_local TuEnt *TU;   // a chunk thread's own, made at its first use
static int tu_on(void) {
    static int m = -1;
    if (m < 0) m = rt_knob("TEX_MEMO_ASOF", "1");
    return RT_KNOB_ON(m);
}
static void tex_info_lookup_(VkExec *ex, const GfxShaderRes *r, uint64_t h, int storage, int separate,
                             VkDescriptorImageInfo *out, int *memo_hit) {
    int td_on = td_mode();
    VkImage image;
    if (__builtin_expect(!TD, 0)) rec_tables();
    if (!td_listed) {   // DEBUG-WHONAMES
        td_listed = 1;
        int i = __atomic_fetch_add(&td_all_n, 1, __ATOMIC_RELAXED);
        if (i < 32) td_all[i] = TD;
    }
    // (a chunk whose limit leaves out a GPU write at the slot's storage resolves for itself and keeps the answer for its
    // own limit alone: TU, below; vk_texture.c "lookups as of a place")
    int clean = !h || storage || !td_on || vk_texture_asof_clean((int)(h & 0xfffff));
    if (!h || storage || !td_on || !clean) {
        TuEnt *u = NULL;
        uint64_t lim = 0, utok = 0;
        uint32_t ugen = 0, uep = 0, usg = 0;
        if (!clean && td_on && tu_on()) {
            if (__builtin_expect(!TU, 0) && !(TU = calloc(TU_N, sizeof *TU))) rt_fatal("vk: out of memory for a recording thread's tables");
            lim = vk_texture_asof_limit(), ugen = vk_texture_slots_gen(), uep = vk_texture_epoch(), usg = vk_sampler_gen();
            u = &TU[(h * 0x9E3779B97F4A7C15ull ^ (uint64_t)r->type << 7 ^ (uint64_t)separate) >> 56];
            if (u->h == h && u->type == r->type && u->separate == separate && u->lim == lim && u->epoch == uep &&
                u->sgen == usg && slot_still(&u->gen, u->tok, h, ugen)) {
                *out = u->out;
                out->imageLayout = u->image && ex->nfbl && in_fbl(ex, u->image) ? VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT
                                                                                 : VK_IMAGE_LAYOUT_GENERAL;
                __atomic_fetch_add(&tu_hits, 1, __ATOMIC_RELAXED);
                if (td_on == 2) {
                    VkDescriptorImageInfo full;
                    TD_LOCK();
                    tex_info_full(ex, r, h, storage, separate, &full, &image);
                    if ((full.sampler != out->sampler || full.imageView != out->imageView || full.imageLayout != out->imageLayout) &&
                        token_of(h) == u->tok)
                        rt_fatal("vk_exec: the answer kept for handle %#llx type %#x under limit %llu differs from a lookup: view %#llx -> "
                                 "%#llx, layout %d -> %d", (unsigned long long)h, r->type, (unsigned long long)lim,
                                 (unsigned long long)(uintptr_t)out->imageView, (unsigned long long)(uintptr_t)full.imageView,
                                 (int)out->imageLayout, (int)full.imageLayout);
                }
                return;
            }
            utok = token_of(h);   // before the lookup
        }
        if (h) {
            if (vk_par_worker && td_lock && !*td_lock) __atomic_fetch_add(&chunk_miss_locks, 1, __ATOMIC_RELAXED);
            TD_LOCK();
        }
        tex_info_full(ex, r, h, storage, separate, out, &image);
        if (u) *u = (TuEnt){.h = h, .tok = utok, .lim = lim, .gen = ugen, .epoch = uep, .sgen = usg, .type = r->type,
                            .separate = (uint8_t)separate, .image = image, .out = *out};
        return;
    }
    uint32_t gen = vk_texture_slots_gen(), ep = vk_texture_epoch(), sg = vk_sampler_gen();   // before any lookup
    typeof(TD[0]) *m = &TD[(h * 0x9E3779B97F4A7C15ull ^ (uint64_t)r->type << 7 ^ (uint64_t)separate) >> 51];
    if (m->valid && m->h == h && m->type == r->type && m->separate == separate && m->sgen == sg &&
        slot_still(&m->gen, m->tok, h, gen)) {
        *memo_hit = 1;
        if (m->epoch != ep) {   // the slot's first binding in this submission: only its storage check is due
            memo_storage_check(h);
            m->epoch = ep;
        }
        *out = m->out;
        out->imageLayout = m->image && ex->nfbl && in_fbl(ex, m->image) ? VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT
                                                                          : VK_IMAGE_LAYOUT_GENERAL;
        if (td_on == 2) {
            VkDescriptorImageInfo full;
            TD_LOCK();
            tex_info_full(ex, r, h, storage, separate, &full, &image);
            if (full.sampler != out->sampler || full.imageView != out->imageView || full.imageLayout != out->imageLayout) {
                // DEBUG-MEMOCHECK: a slot registered again between the memo's test and the lookup is no fault of the memo
                uint64_t tnow = token_of(h);
                static volatile int32_t n_raced;
                if (tnow != m->tok) {
                    if (__atomic_fetch_add(&n_raced, 1, __ATOMIC_RELAXED) < 8)
                        rt_log("memo check: handle %#llx registered again during the check (token %#llx -> %#llx)",
                               (unsigned long long)h, (unsigned long long)m->tok, (unsigned long long)tnow);
                    *out = full;
                    return;
                }
                rt_log("memo check: handle %#llx type %#x worker %d: token %#llx (same now), generation %u (now %u, memo test saw %u), "
                       "epoch %u (now %u); view %#llx -> %#llx, sampler %#llx -> %#llx, layout %d -> %d, image %#llx -> %#llx",
                       (unsigned long long)h, r->type, vk_par_worker, (unsigned long long)m->tok, m->gen, vk_texture_slots_gen(), gen,
                       m->epoch, vk_texture_epoch(), (unsigned long long)(uintptr_t)out->imageView,
                       (unsigned long long)(uintptr_t)full.imageView, (unsigned long long)(uintptr_t)out->sampler,
                       (unsigned long long)(uintptr_t)full.sampler, (int)out->imageLayout, (int)full.imageLayout,
                       (unsigned long long)(uintptr_t)m->image, (unsigned long long)(uintptr_t)image);
                {
                    void vk_texture_who_names(uint64_t image);
                    vk_texture_who_names((uint64_t)(uintptr_t)m->image);
                    vk_texture_who_names((uint64_t)(uintptr_t)image);
                }
                rt_fatal("vk_exec: texture descriptor memo of handle %#llx type %#x differs from a lookup",
                         (unsigned long long)h, r->type);
            }
        }
        return;
    }
    if (tds_mode()) {   // what another thread resolved under the same conditions, without the lock (TDS)
        TdsEnt s;
        if (tds_get(h, r->type, separate, sg, gen, &s)) {
            *memo_hit = 1;
            if (s.epoch != ep) memo_storage_check(h);   // this submission's storage check
            *m = (typeof(*m)){.h = h, .tok = s.tok, .gen = s.gen, .epoch = ep, .sgen = sg, .type = r->type,
                              .separate = (uint8_t)separate, .valid = 1, .image = s.image, .out = s.out};
            *out = s.out;
            out->imageLayout = s.image && ex->nfbl && in_fbl(ex, s.image) ? VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT
                                                                          : VK_IMAGE_LAYOUT_GENERAL;
            __atomic_fetch_add(&tds_hits, 1, __ATOMIC_RELAXED);
            return;
        }
        __atomic_fetch_add(&tds_misses, 1, __ATOMIC_RELAXED);
    }
    uint64_t tok = token_of(h);   // before the lookup
    if (vk_par_worker && td_lock && !*td_lock) __atomic_fetch_add(&chunk_miss_locks, 1, __ATOMIC_RELAXED);
    TD_LOCK();
    tex_info_full(ex, r, h, storage, separate, out, &image);
    *m = (typeof(*m)){.h = h, .tok = tok, .gen = gen, .epoch = ep, .sgen = sg, .type = r->type,
                      .separate = (uint8_t)separate, .valid = 1, .image = image, .out = *out};
    if (tds_mode()) tds_put(h, r->type, separate, tok, gen, ep, sg, image, out);   // texture lock held (TD_LOCK)
}

static void tex_info_full(VkExec *ex, const GfxShaderRes *r, uint64_t h, int storage, int separate,
                          VkDescriptorImageInfo *out, VkImage *image) {
    int ms = (r->type & 0x200) != 0;
    *image = VK_NULL_HANDLE;
    VkImageView view = VK_NULL_HANDLE;
    VkSampler samp = VK_NULL_HANDLE;
    VkImageLayout layout = VK_IMAGE_LAYOUT_GENERAL;
    uint8_t fill[4];
    int filled = 0;   // the slot holds one of the game's fill-in textures and its image cannot serve this sampler
    if (h) {
        view_t v;
        int hv;
        const VkTexImage *img = vk_texture_by_id_locked((int)(h & 0xfffff), &v, &hv);
        if (img) view = get_view(ex, img, &v, hv, r->type, storage), *image = img->image;
        if (img && !view && !storage && !ms && vk_texture_fill_colour_locked(img, fill)) {
            const uint8_t *sw = hv && v.set_swizzle ? v.swz : img->swz;   // the selectors get_view would give the view
            uint8_t c[4];
            for (int i = 0; i < 4; i++)
                c[i] = sw[i] == NVN_TEXTURE_SWIZZLE_ZERO ? 0
                     : sw[i] == NVN_TEXTURE_SWIZZLE_ONE || (sw[i] == NVN_TEXTURE_SWIZZLE_A && img->alpha_one) ? 255
                     : sw[i] >= NVN_TEXTURE_SWIZZLE_R && sw[i] <= NVN_TEXTURE_SWIZZLE_A ? fill[sw[i] - NVN_TEXTURE_SWIZZLE_R]
                     : fill[i];
            memcpy(fill, c, 4);
            filled = 1 + (img->format == VK_FORMAT_R8G8B8A8_SRGB);
        }
        if (img && storage) vk_texture_storage_bound_locked(img);
        if (img && !storage && ex->nfbl && in_fbl(ex, img->image)) layout = VK_IMAGE_LAYOUT_ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT;
        if (!storage && !separate) {
            // A depth texture sampled without a compare reads one texel on the Switch, whatever the sampler's filter:
            // blending neighbouring depths puts reconstructed positions in mid-air at object edges (shadow masks).
            int sid = (int)(h >> 20 & 0xfff);
            int point = img && (img->aspect & VK_IMAGE_ASPECT_DEPTH_BIT) && !(r->type & 0x400) &&
                        vk_exec_view_aspect(img, &v, hv) != VK_IMAGE_ASPECT_STENCIL_BIT;
            samp = point ? vk_sampler_point_by_id_locked(sid)
                 : r->type & 0x400 ? vk_sampler_compare_by_id_locked(sid) : vk_sampler_by_id_locked(sid);
            if ((r->type & 0xff) == 4 && img) vk_debug_samp3d_locked(sid, 0, (int)img->format);   // DEBUG-SAMP3D
        }
    }
    if (!view) {
        int di = dummy_index(res_view_type(r->type), ms);
        view = storage ? storage_dummy(di, r->format)
             : filled ? colour_dummy(di, filled == 2 ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM, fill) : Z.img[di].view;
    }
    if (!samp) samp = r->type & 0x400 ? Z.samp_shadow : Z.samp;
    *out = (VkDescriptorImageInfo){separate || storage ? VK_NULL_HANDLE : samp, view, layout};
}

// ---- depth twins: colour images under a compare sampler in a compute shader
// TotK's compute passes sample an R32_SFLOAT texture through a shadow sampler. Maxwell compares any single-channel
// float or unorm texel; Vulkan only formats with SAMPLED_IMAGE_DEPTH_COMPARISON (VUID-vkCmdDispatch-None-06479), which
// AMD's drivers do not give R32_SFLOAT, so the result there is undefined. Such an image gets a depth twin of the same
// size and bits (R32_SFLOAT -> D32_SFLOAT, R16_UNORM -> D16_UNORM), copied through a buffer right before each dispatch
// that samples it (a dispatch is outside any render pass), and the dispatch samples the twin. Draws keep the colour
// image: a copy cannot go inside their pass. Design: Savage Wind Recomp runtime/nvn/vulkan/exec.c depth_twin_update
// (https://github.com/Revivedx/SavageWindRecomp, MIT); the code is ours. REKARINA_DEPTH_TWIN=0: off.
#define TWINS 8
typedef struct { VkImage src, img; VmaAllocation mem; VkImageView view[2]; uint32_t w, h, layers; VkFormat fmt; } Twin;
static Twin twins[TWINS];
static unsigned twin_next;
static _Thread_local int twin_dispatch;  // op_dispatch*: the resources this thread binds are a dispatch's
static VkBuffer twin_buf;
static VmaAllocation twin_buf_mem;
static VkDeviceSize twin_buf_cap;

static void twin_free(void *arg) {   // completion thread, after the last submission that may sample it
    Twin *t = arg;
    VkCtx *c = vk_ctx();
    for (int k = 0; k < 2; k++)
        if (t->view[k]) vkDestroyImageView(c->device, t->view[k], NULL);
    vmaDestroyImage(c->vma, t->img, t->mem);
    free(t);
}

typedef struct { VkBuffer buf; VmaAllocation mem; } TwinBuf;
static void twin_buf_free(void *arg) {   // completion thread, after the last submission that may copy through it
    TwinBuf *b = arg;
    vmaDestroyBuffer(vk_ctx()->vma, b->buf, b->mem);
    free(b);
}

static VkFormat twin_format(const VkTexImage *img) {
    static int on = -1;
    if (on < 0) on = rt_knob("DEPTH_TWIN", "1");
    if (!on || (img->aspect & VK_IMAGE_ASPECT_DEPTH_BIT) || img->samples > 1 || img->depth > 1) return VK_FORMAT_UNDEFINED;
    VkFormat df = img->format == VK_FORMAT_R32_SFLOAT ? VK_FORMAT_D32_SFLOAT
                : img->format == VK_FORMAT_R16_UNORM  ? VK_FORMAT_D16_UNORM : VK_FORMAT_UNDEFINED;
    if (!df) return df;
    static int compares[2] = {-1, -1};   // per source format: the driver compares it as it is
    int i = df == VK_FORMAT_D16_UNORM;
    if (compares[i] < 0) {
        VkFormatProperties3 p3 = {.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_3};
        VkFormatProperties2 p2 = {.sType = VK_STRUCTURE_TYPE_FORMAT_PROPERTIES_2, .pNext = &p3};
        vkGetPhysicalDeviceFormatProperties2(vk_ctx()->phys, img->format, &p2);
        compares[i] = (p3.optimalTilingFeatures & VK_FORMAT_FEATURE_2_SAMPLED_IMAGE_DEPTH_COMPARISON_BIT) != 0;
        rt_log("vk_exec: %s under a compare sampler: %s", i ? "R16_UNORM" : "R32_SFLOAT",
               compares[i] ? "compared by the driver" : "sampled through a depth twin in compute passes");
    }
    return compares[i] ? VK_FORMAT_UNDEFINED : df;
}

static void twins_release(VkCtx *c) {
    for (int i = 0; i < TWINS; i++) {
        for (int k = 0; k < 2; k++)
            if (twins[i].view[k]) vkDestroyImageView(c->device, twins[i].view[k], NULL);
        if (twins[i].img) vmaDestroyImage(c->vma, twins[i].img, twins[i].mem);
    }
    memset(twins, 0, sizeof twins);
    if (twin_buf) vmaDestroyBuffer(c->vma, twin_buf, twin_buf_mem);
    twin_buf = VK_NULL_HANDLE, twin_buf_mem = NULL, twin_buf_cap = 0;
}

// The twin of img holding img's current texels, the copies recorded into ex->cb; NULL when img needs none or it cannot
// be made.
static Twin *twin_update(VkExec *ex, const VkTexImage *img) {
    VkFormat df = twin_format(img);
    if (!df) return NULL;
    VkCtx *c = vk_ctx();
    uint32_t bpp = df == VK_FORMAT_D32_SFLOAT ? 4 : 2, layers = img->layers ? img->layers : 1;
    VkDeviceSize bytes = (VkDeviceSize)img->width * img->height * layers * bpp;
    if (bytes > (64u << 20)) return NULL;
    if (bytes > twin_buf_cap) {   // one copy buffer, grown; the old one goes after the submission being recorded
        VkDeviceSize want = twin_buf_cap ? twin_buf_cap * 2 : 1u << 16;
        while (want < bytes) want *= 2;
        VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = want,
                                 .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT};
        VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
        VkBuffer nb;
        VmaAllocation nm;
        if (vmaCreateBuffer(c->vma, &bi, &ai, &nb, &nm, NULL) != VK_SUCCESS) return NULL;
        if (twin_buf) {
            TwinBuf *old = malloc(sizeof *old);
            if (!old) rt_fatal("vk: out of memory (depth twin)");
            *old = (TwinBuf){twin_buf, twin_buf_mem};
            vk_completion_add(vk_sync_issued() + 1, twin_buf_free, old);
        }
        twin_buf = nb, twin_buf_mem = nm, twin_buf_cap = want;
    }
    Twin *t = NULL;
    for (int i = 0; i < TWINS && !t; i++)
        if (twins[i].img && twins[i].src == img->image && twins[i].w == img->width && twins[i].h == img->height &&
            twins[i].layers == layers && twins[i].fmt == df)
            t = &twins[i];
    if (!t) {
        t = &twins[twin_next++ % TWINS];
        if (t->img) {   // the submission being recorded may still sample the replaced twin
            Twin *old = malloc(sizeof *old);
            if (!old) rt_fatal("vk: out of memory (depth twin)");
            *old = *t;
            vk_completion_add(vk_sync_issued() + 1, twin_free, old);
        }
        *t = (Twin){.src = img->image, .w = img->width, .h = img->height, .layers = layers, .fmt = df};
        VkImageCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = df,
                                .extent = {img->width, img->height, 1}, .mipLevels = 1, .arrayLayers = layers,
                                .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
                                .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT};
        VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, .priority = VK_PRIO_FRAME};
        if (vmaCreateImage(c->vma, &ci, &ai, &t->img, &t->mem, NULL) != VK_SUCCESS) {
            *t = (Twin){0};
            return NULL;
        }
        vk_addr_label((uint64_t)(uintptr_t)t->img, "depth twin of %#llx %ux%u", (unsigned long long)(uintptr_t)img->image,
                      img->width, img->height);
        for (int k = 0; k < 2; k++) {
            VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = t->img,
                                        .viewType = k ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D, .format = df,
                                        .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, k ? layers : 1}};
            if (vkCreateImageView(c->device, &vi, NULL, &t->view[k]) != VK_SUCCESS) t->view[k] = VK_NULL_HANDLE;
        }
        static int nlog;
        if (nlog++ < 8)
            rt_log("vk_exec: depth twin %ux%ux%u %s for a compute pass's compare sampler", img->width, img->height,
                   layers, df == VK_FORMAT_D32_SFLOAT ? "D32_SFLOAT" : "D16_UNORM");
    }
    // The source's earlier writes and the twin's earlier readers before the copies; the twin's old texels are dropped.
    VkMemoryBarrier2 m0 = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT, .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                           .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT};
    VkImageMemoryBarrier2 ib = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                                .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT, .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                .image = t->img, .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, layers}};
    VkDependencyInfo d0 = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &m0,
                           .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &ib};
    vkCmdPipelineBarrier2(ex->cb, &d0);
    VkBufferImageCopy src = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, layers},
                             .imageExtent = {img->width, img->height, 1}};
    vkCmdCopyImageToBuffer(ex->cb, img->image, VK_IMAGE_LAYOUT_GENERAL, twin_buf, 1, &src);
    VkMemoryBarrier2 m1 = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                           .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT, .dstStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                           .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT};
    VkDependencyInfo d1 = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &m1};
    vkCmdPipelineBarrier2(ex->cb, &d1);
    VkBufferImageCopy dst = {.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, layers},
                             .imageExtent = {img->width, img->height, 1}};
    vkCmdCopyBufferToImage(ex->cb, twin_buf, t->img, VK_IMAGE_LAYOUT_GENERAL, 1, &dst);
    // The twin's texels before the dispatch; the source's next writers and the buffer's next copy after these copies.
    VkMemoryBarrier2 m2 = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_COPY_BIT,
                           .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT, .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT};
    VkDependencyInfo d2 = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &m2};
    vkCmdPipelineBarrier2(ex->cb, &d2);
    ex->recorded += 5;
    return t;
}

// The image descriptor of slot h; in a dispatch, a compare-sampled colour image the driver cannot compare is swapped
// for its depth twin; in a pass larger than it, the scene's light target, once DLSS scaled it this frame, for DLSS's
// output (vk_dlaa.c).
static void tex_info(VkExec *ex, const GfxShaderRes *r, uint64_t h, int storage, int separate, VkDescriptorImageInfo *out) {
    tex_info_lookup(ex, r, h, storage, separate, out);
    {   // DEBUG-R8LOG: the textures a draw into a subtitle line target (R8, 256+ wide, 400 or less high) samples
        static int on = -1, n;
        if (on < 0) on = cfg_get("REKARINA_R8LOG") != NULL;
        if (on && h && n < 300 && ex->in_pass && ex->pipe.color_fmt[0] == 0x1 && ex->pass_w >= 256 && ex->pass_h <= 400) {
            TD_LOCK();
            const VkTexImage *img = vk_texture_by_id_locked((int)(h & 0xfffff), NULL, NULL);
            uint32_t up = 0;
            int lc = 0, pw = 0;
            if (img) vk_texture_debug(img, &up, &lc, &pw);
            n++;
            rt_log("R8LOG frame %llu draw into %ux%u samples handle %#llx: %s addr %#llx %ux%u vkfmt %d uploads %u last_change %d "
                   "pages_written %d", (unsigned long long)__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED), ex->pass_w,
                   ex->pass_h, (unsigned long long)h, img ? "image" : "none", img ? (unsigned long long)img->addr : 0ull,
                   img ? img->width : 0, img ? img->height : 0, img ? (int)img->format : 0, up, lc, pw);
        }
    }
    if (h && !ex->in_pass && vk_dlaa_pathlog()) {   // DEBUG-PATHLOG: a dispatch's large images
        TD_LOCK();
        const VkTexImage *img = vk_texture_by_id_locked((int)(h & 0xfffff), NULL, NULL);
        if (img && img->width >= 600)   // (600: the 720-line pictures and their 5/6 and 3/4 intermediates too)
            rt_log("PATHLOG   dispatch %s handle %#llx: %llx %ux%u vkfmt %d", storage ? "STORAGE" : "samples", (unsigned long long)h,
                   (unsigned long long)img->addr, img->width, img->height, (int)img->format);
    }
    if (h && ex->in_pass && !ex->depth.image && ex->pass_w >= 600 && vk_dlaa_pathlog()) {   // DEBUG-PATHLOG
        TD_LOCK();
        const VkTexImage *img = vk_texture_by_id_locked((int)(h & 0xfffff), NULL, NULL);
        rt_log("PATHLOG   pass %u %ux%u samples handle %#llx%s: %llx %ux%u vkfmt %d%s", (unsigned)ex->pass_serial, ex->pass_w, ex->pass_h,
               (unsigned long long)h, storage ? " (storage)" : "", img ? (unsigned long long)img->addr : 0ull, img ? img->width : 0,
               img ? img->height : 0, img ? (int)img->format : 0,
               img && img == vk_dlaa_swap_img ? (ex->pass_w > vk_dlaa_swap_img->width + 1 && !storage ? " = light target, SWAPPED for DLSS's" : " = light target, not swapped") : "");
    }
    if (h && !storage && vk_dlaa_swap_img && (vk_dlaa_swap_all || (ex->in_pass && ex->pass_w > vk_dlaa_swap_img->width + 1))) {
        TD_LOCK();
        if (vk_texture_by_id_locked((int)(h & 0xfffff), NULL, NULL) == vk_dlaa_swap_img)
            out->imageView = vk_dlaa_swap_view, out->imageLayout = VK_IMAGE_LAYOUT_GENERAL;
    }
    if (__builtin_expect(tc_n, 0) && h && !storage && ex->in_pass) {   // "the draws that read what they write"
        TD_LOCK();
        target_copy_swap(r, h, out);
    }
    if (!twin_dispatch || storage || separate || !h || !(r->type & 0x400)) return;
    VkImageViewType vt = res_view_type(r->type);
    if (vt != VK_IMAGE_VIEW_TYPE_2D && vt != VK_IMAGE_VIEW_TYPE_2D_ARRAY) return;
    TD_LOCK();
    const VkTexImage *img = vk_texture_by_id_locked((int)(h & 0xfffff), NULL, NULL);
    Twin *t = img ? twin_update(ex, img) : NULL;
    VkImageView v = t ? t->view[vt == VK_IMAGE_VIEW_TYPE_2D_ARRAY] : VK_NULL_HANDLE;
    if (v) out->imageView = v, out->imageLayout = VK_IMAGE_LAYOUT_GENERAL;
}

// A refused allocation in the recording (a descriptor pool or set, a transient chunk) after vk_mem_give_back and a new
// try: the GPU's earlier submissions are waited for, half a second at most, so that their completions (cb_done) put
// their descriptor pools and chunks back on the spare lists, which hold memory the driver gave already. Only after a
// refusal, which ended the game before (a 4 GB RTX 3050: "descriptor set allocation failed (-2)", 2026-11-22).
static void spares_wait(VkExec *ex, const char *what) {
    uint64_t v = vk_sync_fence_issued(), t0 = plat_now_ns();
    if (ex->fence && v >= ex->fence) v = ex->fence - 1;
    int ok = v ? vk_sync_fence_wait(v, 500000000ull) : 1;
    static volatile int32_t said;
    if (plat_inc32(&said) <= 16)
        rt_log("vk: %s refused twice: waited %.1f ms for the GPU's earlier work to give its pools back (%s)", what,
               (plat_now_ns() - t0) / 1e6, ok ? "done" : "not done in time");
}

static VkDescriptorSet alloc_set(VkExec *ex, VkDescriptorSetLayout layout) {
    CbRes *r = cb_res(ex);
    VkCtx *c = vk_ctx();
    int refused = 0;
    // 0: the open pool; then a new or spare pool. A pool or set the driver refuses for want of memory: memory given
    // back and a spare or new pool (attempt 1 to 2), then the GPU's earlier work waited for so that its pools come back
    // as spares (attempt 3); the game ends only when even those are refused.
    for (int attempt = 0; attempt < 4; attempt++) {
        if (r->npools) {
            VkDescriptorSetAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                                              .descriptorPool = r->pools[r->npools - 1], .descriptorSetCount = 1,
                                              .pSetLayouts = &layout};
            VkDescriptorSet set;
            VkResult res = vkAllocateDescriptorSets(c->device, &ai, &set);
            if (res == VK_SUCCESS) return set;
            if (vk_mem_refused(res)) refused++;
            else if (res != VK_ERROR_OUT_OF_POOL_MEMORY && res != VK_ERROR_FRAGMENTED_POOL) rt_fatal("vk: descriptor set allocation failed (%d)", (int)res);
            if (vk_mem_refused(res) && attempt == 3) rt_fatal("vk: descriptor set allocation failed (%d)", (int)res);
        }
        if (refused == 1 && attempt < 3) vk_mem_give_back("a descriptor set", 1 << 20);
        if (refused && attempt == 2) spares_wait(ex, "a descriptor set");
        static const VkDescriptorPoolSize sizes[] = {
            {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 4096}, {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2048},
            {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4096}, {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1024},
            {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1024}, {VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER, 256},
            {VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER, 256}};
        VkDescriptorPoolCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, .maxSets = 256,
                                         .poolSizeCount = sizeof sizes / sizeof sizes[0], .pPoolSizes = sizes};
        if (r->npools == r->cpools) r->pools = grow(r->pools, &r->cpools, sizeof *r->pools);
        VkDescriptorPool pool = VK_NULL_HANDLE;
        plat_mutex_lock(&spare_lock);
        if (nspare_pool) pool = spare_pool[--nspare_pool];
        plat_mutex_unlock(&spare_lock);
        VkResult pr = pool ? VK_SUCCESS : vkCreateDescriptorPool(c->device, &pi, NULL, &pool);
        if (pr != VK_SUCCESS) {
            if (!vk_mem_refused(pr) || attempt == 3) rt_fatal("vk: descriptor pool failed (%d)", (int)pr);
            refused++;   // the next round gives memory back or waits for spares
            continue;
        }
        r->pools[r->npools++] = pool;
    }
    rt_fatal("vk: descriptor set allocation failed four times");
    return VK_NULL_HANDLE;
}

static void support_in(const VkExec *ex, float in[3]) {   // what support_fill reads: viewport size, point size
    float k = ex->pass_scale > 1 ? (float)ex->pass_scale : 1.0f;
    in[0] = ex->in_pass && ex->has_vp ? ex->vp[0][2] * k : (float)ex->pass_w;
    in[1] = ex->in_pass && ex->has_vp ? ex->vp[0][3] * k : (float)ex->pass_h;
    in[2] = ex->point_size > 0 ? ex->point_size : 1.0f;
}

// REKARINA_PCSS (percent, 0 = off): the pcss field of the support buffer, which translator patch 0010 reads in every
// explicit-LOD compare on a 2D array texture (the sun cascades). x: penumbra width in UV per unit of light-space depth
// between receiver and blocker (0 keeps the game's single compare), y and z: the narrowest and widest disc radius,
// w: the blocker search radius, all in UV of the cascade map. Radii are in UV, so they hold at any REKARINA_SHADOW_SCALE.
// REKARINA_PCSS_K overrides the depth-to-penumbra factor at 100 percent, for tuning.
static const float *pcss_params(void) {
    static float p[4] = {-1, 0, 0, 0};
    if (p[0] < 0) {
        int pct = cfg_int("REKARINA_PCSS");
        pct = pct < 0 ? 0 : pct > 200 ? 200 : pct;
        const char *k = cfg_get("REKARINA_PCSS_K");
        float k100 = k && *k ? (float)atof(k) : 0.5f;
        p[0] = k100 * (float)pct / 100.0f;
        p[1] = 0.35f / 960.0f, p[2] = 5.0f / 960.0f, p[3] = 4.0f / 960.0f;
        if (pct) rt_log("vk: soft shadows (PCSS) at %d%% (depth factor %g)", pct, p[0]);
    }
    return p;
}

// The shadow_spread field of the support buffer: the factor translator patch 0011 applies to the lighting shaders' sun
// shadow filter offset (element 56 .xy of their lighting block), 1 / REKARINA_SHADOW_SCALE. The game spaces its four
// compares for its own shadow map texels; with maps REKARINA_SHADOW_SCALE times larger, the same offset in UV spans that
// many more texels and the near cascade shows four separate copies of each edge. Dividing by the scale keeps the game's
// spacing in texels. The offset is in UV of the shadow map, so the output resolution plays no part. The scale is read
// once, as vk_texture.c shadow_scale reads it: the maps keep the size they were made with.
static const float *shadow_spread_params(void) {
    static float p[4] = {0, 0, 0, 0};
    if (p[0] == 0) {
        int scale = cfg_int("REKARINA_SHADOW_SCALE");
        scale = scale < 1 ? 1 : scale > 4 ? 4 : scale;
        p[0] = 1.0f / (float)scale;
    }
    return p;
}

static void support_fill(uint8_t *b, float w, float h, float point_size) {
    memset(b, 0, SUPPORT_BYTES);
    float inv[4] = {w > 0 ? 2.0f / w : 0, h > 0 ? 2.0f / h : 0, 0, 0}, size[4] = {w, h, 0, 0};
    memcpy(b + 144, inv, 16);
    memcpy(b + 160, size, 16);
    const float one = 1.0f;
    memcpy(b + 1392, &point_size, 4);   // point_size (translator patch 0008): vertex shaders that write none output it
    memcpy(b + 1408, pcss_params(), 16);   // pcss (translator patch 0010): soft sun shadows in the cascade compares
    memcpy(b + 1424, shadow_spread_params(), 16);    // shadow_spread (translator patch 0011): sun shadow filter width
    for (int i = 0; i < 73; i++) memcpy(b + 192 + 16 * i, &one, 4);   // render scale 1: the host renders at guest size
    if (vk_hdr_wanted()) {   // read by the HDR tonemap only (shaders/hdr_tonemap.frag), which declares it past the translator's
        float hdr[4];
        vk_hdr_support(hdr);
        memcpy(b + 1440, hdr, 16);
    }
}

// REKARINA_BIND_STATS=1: bindings and descriptors per draw of each stage (Task 2.2's choice of the pushed stage), and how
// often a draw repeats the previous one, logged every 20000 draws: pushes recorded and skipped, allocated sets written
// and reused, stage texture-type recomputations (answers_for), draws with the previous draw's program, bound state
// and textures (shaders and pipeline would be the same) and those that also have its buffers and viewport (all
// descriptors would be the same). BS is declared beside DS.
static int bind_stats_on(void) {
    if (BS.on < 0) {
        const char *e = cfg_get("REKARINA_BIND_STATS");
        BS.on = e && *e && strcmp(e, "0");
    }
    return BS.on;
}

static void bind_stats(const VkPipeInfo *info) {
    if (!bind_stats_on() || info->bind_point != VK_PIPELINE_BIND_POINT_GRAPHICS) return;
    for (uint32_t i = 0; i < info->n_bindings; i++) {
        const VkPipeBinding *b = &info->bindings[i];
        int fs = info->n_sets > 1 ? b->set : !(b->stages & VK_SHADER_STAGE_VERTEX_BIT);
        BS.bind[fs]++, BS.desc[fs] += b->count ? b->count : 1;
    }
    if (++BS.draws % 20000 == 0) {
        double d = (double)BS.draws;
        rt_log("vk_exec: per draw over %llu draws: vertex %.2f bindings %.2f descriptors, fragment %.2f bindings %.2f descriptors",
               (unsigned long long)BS.draws, BS.bind[0] / d, BS.desc[0] / d, BS.bind[1] / d, BS.desc[1] / d);
        rt_log("vk_exec: per draw: pushes %.3f skipped %.3f, sets written %.3f reused %.3f, texture types %.3f; "
               "same program and state as the draw before %.3f, also same buffers %.3f; descriptor builds skipped %.3f",
               BS.push / d, BS.push_skip / d, BS.set_new / d, BS.set_reuse / d, BS.ac_miss / d, BS.same_prog / d,
               BS.same_all / d, BS.bind_skip / d);
    }
}

// The bound state a draw reads, compared with the previous draw's (REKARINA_BIND_STATS only).
static void repeat_stats(const VkExec *ex, const VkPipeInfo *info) {
    static struct {
        const prog_t *prog;
        VkPipeState pipe;
        uint64_t tex[2][128], img[2][32];
        const VkPipeInfo *info;
        p_bind_buf ubo[2][18], ssbo[2][16];
        float vp[6], point_size;
    } last, cur;
    if (!bind_stats_on()) return;
    memset(&cur, 0, sizeof cur);
    cur.prog = ex->prog, cur.pipe = ex->pipe, cur.info = info;
    const int st[2] = {NVN_STAGE_VS, NVN_STAGE_FS};
    for (int k = 0; k < 2; k++) {
        memcpy(cur.tex[k], ex->tex[st[k]], sizeof cur.tex[k]), memcpy(cur.img[k], ex->img[st[k]], sizeof cur.img[k]);
        memcpy(cur.ubo[k], ex->ubo[st[k]], sizeof cur.ubo[k]), memcpy(cur.ssbo[k], ex->ssbo[st[k]], sizeof cur.ssbo[k]);
    }
    memcpy(cur.vp, ex->vp[0], sizeof cur.vp), cur.point_size = ex->point_size;
    size_t prog_part = offsetof(typeof(cur), info);
    if (!rk_neq(&cur, &last, prog_part)) {
        BS.same_prog++;
        if (!rk_neq((const char *)&cur + prog_part, (const char *)&last + prog_part, sizeof cur - prog_part)) BS.same_all++;
    }
    last = cur;
}

static int push_skip_on(void) {   // REKARINA_PUSH_SKIP=0: every graphics draw pushes its set again
    static int on = -1;
    if (on < 0) {
        on = cfg_bool("REKARINA_PUSH_SKIP");
    }
    return on;
}

// A graphics draw whose descriptor inputs equal the previous graphics draw's in this command buffer skips building its
// sets: every write would be the same, the push would be skipped and the allocated set reused without a bind (about a
// quarter of field and monsters2 draws, REKARINA_BIND_STATS). The inputs, compared and stored in place, are what
// bind_resources and its helpers read beyond the pipeline info's fixed bindings and Z's stand-ins:
// - the info (bindings, layouts), the program and its serial (the compiler-constant range of UBO slot 1);
// - vk_texture_slots_gen, vk_texture_epoch (a slot's image, view and once-per-submit storage check), vk_sampler_gen;
// - vk_mem_gen (buffer and offset of a span, mirror creation and per-submission sync);
// - the images in the feedback layout (the sampled layout);
// - per binding: the support inputs, c0's storage table and base instance, the bound uniform and storage ranges, the
//   texture and image handles (RsList; compared only when a bind op ran since the last draw, bind_gen);
// - storage buffer addresses read from user uniform blocks (RsList.p, ubo_ptr): compared on every draw, since the
//   block's contents change without a bind op.
// The side effects of a build repeat as no-ops in the same command buffer and submission: c0 and support buffers kept
// in B, note_written's ranges, vk_mem_gpu_wrote's write-backs, the per-submission mirror sync and dirty census note,
// the views cached per submission. The census counts are added again. A build that copied guest bytes into transient
// memory (an unaligned host range) is never skipped after: the copy may differ. B.res_valid says the sets bound hold
// the last build; vk_exec_draw_new_cb's memset clears it, and every build clears it until it ends.
// REKARINA_BIND_SKIP=0 builds every draw; =check builds every draw and stops when a draw with equal inputs gets other
// writes, census counts or descriptor commands.
static int bind_skip_on(void) {
    if (RS.on < 0) {
        const char *e = cfg_value("REKARINA_BIND_SKIP");
        RS.on = !strcmp(e, "check") ? 2 : strcmp(e, "0") != 0;
        if (RS.on != 1) rt_log("vk_exec: descriptor build skip %s", RS.on ? "check" : "off");
    }
    return RS.on;
}

static void rs_add(RsRange *r, uint32_t *n, const VkExec *ex, const void *at, size_t len) {
    uint32_t off = (uint32_t)((const uint8_t *)at - (const uint8_t *)ex);
    if (*n && r[*n - 1].off + r[*n - 1].len == off) r[*n - 1].len += (uint32_t)len;
    else r[(*n)++] = (RsRange){off, (uint32_t)len};
}

static const RsList *rs_list(const VkExec *ex, const VkPipeInfo *info) {
    if (info == rs_last) return rs_last_l;
    if (!rs_lists.klen) nvn_hm_init(&rs_lists, sizeof info);
    RsList *l = nvn_hm_get(&rs_lists, &info);
    if (!l) {
        // per thread: the chunks of a draw stretch build their lists at the same time (vk_exec.c par_run). Shared, two
        // threads wrote their ranges over each other's, and a pipeline's list, kept until shutdown, named the wrong
        // slots: its draws were taken for repeats of the draw before them and drew with that draw's sets.
        static _Thread_local RsRange tmp[MAX_DESC];
        RsPtr ptr[RS_PTRS];
        uint32_t n = 0, nd = 0, np = 0;
        int sup = 0, c0 = 0, ok = 1;
        for (uint32_t i = 0; i < info->n_bindings && ok; i++) {
            const VkPipeBinding *b = &info->bindings[i];
            const GfxShaderRes *r = b->res;
            uint32_t cnt = b->count ? b->count : 1;
            if ((nd += cnt) > MAX_DESC) { ok = 0; break; }   // the build stops on it
            int st = nvn_stage_of(b->stage);
            if (b->kind == VK_PIPE_SUPPORT) {
                sup = 1;
            } else if (b->kind == GFX_RES_UBO) {
                for (uint32_t k = 0; k < cnt; k++) {
                    int slot = r->slot + (int)k;
                    if (slot == 0 && c0_on()) c0 = 1, rs_add(tmp, &n, ex, ex->ssbo[st], sizeof ex->ssbo[st]);
                    else if (slot >= 3 && slot - 3 < 18) rs_add(tmp, &n, ex, &ex->ubo[st][slot - 3], sizeof(p_bind_buf));
#ifdef GAME_NS2
                    else if (slot == NVN2_PUSH_BANK) rs_add(tmp, &n, ex, ex->push[st == NVN_STAGE_CS], NVN2_PUSH_SIZE);
#endif
                }   // slot 1: the program (bind_sig); others: the zero buffer
            } else if (b->kind == GFX_RES_SSBO) {   // every descriptor of the binding is the same range
                int ubo, slot = ssbo_slot(r, st, &ubo);
                if (slot >= 0 && slot < 16) {
                    rs_add(tmp, &n, ex, ubo ? &ex->ubo[st][slot] : &ex->ssbo[st][slot], sizeof(p_bind_buf));
                } else if (ubo_ptr_res(r)) {
                    if (np == RS_PTRS) { ok = 0; break; }
                    rs_add(tmp, &n, ex, &ex->ubo[st][r->cbuf_slot - 3], sizeof(p_bind_buf));
                    ptr[np++] = (RsPtr){st, r};
                }
            } else if ((b->kind == GFX_RES_TEX || b->kind == GFX_RES_IMG) && b->type != VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER &&
                       b->type != VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER) {
                int img = b->kind == GFX_RES_IMG, cap = img ? 32 : 128;
                for (uint32_t k = 0; k < cnt; k++) {
                    int slot = r->slot + (int)k;
                    if (slot >= 0 && slot < cap) rs_add(tmp, &n, ex, img ? &ex->img[st][slot] : &ex->tex[st][slot], 8);
                }
            }
        }
        uint64_t bytes = 0;
        for (uint32_t i = 0; i < n; i++) bytes += tmp[i].len;
        if (bytes > RS_BYTES) ok = 0;
        l = malloc(sizeof *l + sizeof *tmp * n);
        if (!l) rt_fatal("vk: out of memory");
        l->n = n, l->bytes = (uint32_t)bytes, l->sup = (uint8_t)sup, l->c0 = (uint8_t)c0, l->ok = (uint8_t)ok;
        l->np = (uint8_t)np;
        memcpy(l->p, ptr, sizeof *ptr * np);
        memcpy(l->r, tmp, sizeof *tmp * n);
        nvn_hm_put(&rs_lists, &info, l);
    }
    rs_last = info, rs_last_l = l;
    return l;
}

// The signature of a graphics draw's descriptor inputs into RS; 1 when it equals the stored one. The bound-slot bytes
// are compared only when a bind op ran since they were stored or the pipeline changed: otherwise they are the same.
// Check mode compares them anyway and stops when the bind op generation said they could not differ but they do.
static int bind_sig(const VkExec *ex, const VkPipeInfo *info) {
    const RsList *l = rs_list(ex, info);
    if (!l->ok) return RS.hn = 0, RS.info = NULL, 0;
    uint64_t *h = RS.h, diff = 0;
    uint32_t n = 0;
#define PUT(v) do { uint64_t v_ = (uint64_t)(v); diff |= h[n] ^ v_; h[n++] = v_; } while (0)
    PUT((uintptr_t)info);
    PUT((uintptr_t)ex->prog);
    PUT(ex->prog->serial);
    PUT((uint64_t)vk_texture_slots_gen() << 32 | vk_texture_epoch());
    PUT((uint64_t)vk_sampler_gen() << 32 | (uint32_t)ex->nfbl | (tc_n ? 0x100u : 0));
    PUT(vk_mem_gen() + vk_usnap_gen());   // both only grow
    PUT(vk_texture_asof_limit());         // a chunk of another stretch may resolve the same slots otherwise
    for (int i = 0; i < ex->nfbl && i < 9; i++) PUT((uintptr_t)ex->fbl_img[i]);
    if (l->sup) {
        float in[3];
        support_in(ex, in);
        uint64_t a;
        uint32_t ps;
        memcpy(&a, in, 8), memcpy(&ps, &in[2], 4);
        PUT(a);
        PUT(ps);
    }
    if (l->c0) PUT(c0_binst);
#ifdef GAME_NS2
    if (l->c0) PUT(c0_mesh_first);
#endif
    for (int i = 0; i < l->np; i++) PUT(ubo_ptr(ex, l->p[i].st, l->p[i].res));
#undef PUT
    diff |= n != RS.hn;
    RS.hn = n;
    int fast = RS.info == info && RS.gen == bind_gen;
    if (fast && RS.on != 2) return !diff;
    const uint8_t *e = (const uint8_t *)ex;
    uint8_t *d = RS.body;
    int bd = 0;
    for (uint32_t i = 0; i < l->n; i++) {
        const RsRange *r = &l->r[i];
        if (!bd && rk_neq(d, e + r->off, r->len)) bd = 1;
        if (bd) memcpy(d, e + r->off, r->len);
        d += r->len;
    }
    if (fast && bd) rt_fatal("vk_exec: descriptor build skip check: bound slots changed without a bind op");
    RS.info = info, RS.gen = bind_gen;
    return !diff && !bd;
}

// Writes allocated set s from its packed descriptors d: through the layout's update template, or with the write
// structs w[i0..i1) when it has none.
static void write_set(const VkPipeInfo *info, uint32_t s, VkDescriptorSet set, const VkDescSlot *d, VkWriteDescriptorSet *w,
                      uint32_t i0, uint32_t i1) {
    if (i1 == i0) return;
    if (info->tpl[s]) {
        vk_pipeline_update_tpl_fn()(vk_ctx()->device, set, info->tpl[s], d);
        return;
    }
    for (uint32_t k = i0; k < i1; k++) w[k].dstSet = set;
    vkUpdateDescriptorSets(vk_ctx()->device, i1 - i0, w + i0, 0, NULL);
}

// Writes the pipeline's sets from the bound state: set 0, and set 1 with independent layouts. Each is pushed into the
// command buffer, or allocated, written and bound; a graphics set whose contents equal the last one allocated for that
// set number in this command buffer is reused, and bound again only when another layout or a push came between. A
// graphics push equal to the last one at its set number, with no other layout or bind between, is not recorded.
// The descriptors go into one packed array d, a VkDescSlot per descriptor in binding order, which a set's update
// template reads directly (VkPipeInfo.tpl); write structs are filled only when a set has no template.
// What bind_resources_ derived from the info alone at every draw: the bindings of each set and each binding's slot. The
// loop over the bindings to find the sets took 8 % of bind_resources' samples in the village and the load of
// res->slot, one reflection entry per binding, 19 % (tools: REKARINA_PROFILE with llvm-objdump -d -l).
static void pipe_prep(VkPipeInfo *info) {
    uint32_t n_sets = info->n_sets ? info->n_sets : 1;
    VkPipeBinding *pb = (VkPipeBinding *)info->bindings;
    info->need_w = 0;
    for (uint32_t s = 0, i0 = 0; s < 2; s++) {
        uint32_t i1 = i0;
        if (s < n_sets)
            while (i1 < info->n_bindings && (n_sets == 1 || pb[i1].set == s)) i1++;
        info->set_lo[s] = i0, info->set_hi[s] = i1, i0 = i1;
        if (s < n_sets && i1 > info->set_lo[s] && !info->tpl[s]) info->need_w = 1;
    }
    for (uint32_t i = 0; i < info->n_bindings; i++) {
        pb[i].nst = (int8_t)nvn_stage_of(pb[i].stage);
        pb[i].slot = (int16_t)(pb[i].res ? pb[i].res->slot : 0);
    }
    info->prep = 1;
}

// ---- bindings kept from the draw before (REKARINA_BIND_KEEP: 1 on, 0 off, ab by turns, check)
// Two draws in a row differ in a few slots: 3.3 bind ops stand before a draw of a dozen descriptors. bind_resources_
// resolved all of them again whenever one had changed, and to do it read every binding's description (32 bytes) and its
// reflection entry, whose cache misses were three quarters of its own time on the path a handheld takes. Here
// - a pipeline's bindings are packed once into a plan of 12 bytes each (BindPlan), read in a row;
// - the descriptor made for a slot stays beside it (BK), current while its bit is set: a bind op that changes a slot
//   clears the slot's bit (bk_*), a new command buffer clears all of them, and so does a move of a generation the
//   descriptors were made under;
// - a draw resolves only the slots its plan reads whose bits are clear, then puts the kept descriptors in their places
//   (another pipeline than the draw before it: six draws of seven in the field) or only the ones just made (the same
//   pipeline), and then a set none of whose descriptors changed stays bound without a compare.
// Made again for every draw: storage a shader writes and storage images (they note their writes), the pool's table and
// log, storage whose address a uniform block holds, a range copied into transient memory because it is not aligned.
// Vertex and fragment stages only; every other pipeline, and per-object motion's overrides, take bind_resources_.
// The idea of marking what a bind op changed and of visiting only that is valentderah's (totk-pc-recomp,
// TOTK_BIND_DIRTY, MIT); the plan, the descriptors kept by slot across pipelines and this code are our own.
// check: every draw's descriptors are resolved again in full and compared; a difference with no generation moved stops.
enum { BH_UBO, BH_SSBO, BH_TEX, BH_ALWAYS, BH_C0, BH_C1, BH_PUSH, BH_ZERO, BH_VIEW };
typedef struct {
    uint8_t how, s;                      // BH_*; 0 vertex, 1 fragment
    uint8_t slot, i;                     // in the stage's uniform, storage or texture slots; the binding in the info
    uint16_t d, type;                    // its descriptor in the packed array; a texture's kind
    uint8_t separate, pixel, set, k;     // k: the descriptor in the binding's array
} BpEnt;
struct BindPlan {
    uint8_t ok, twice;                   // ok 0: bind_resources_ builds it; twice: two bindings read one slot
    uint16_t n, nd;
    uint16_t end[4];                     // e is sorted by how: where the entries of the first four end
    uint32_t d0[2], dn[2];               // each set's descriptors: the first, how many
    uint32_t ubo[2], ssbo[2];            // slots read, by stage
    uint64_t tex[2][2];
    uint8_t c0[2], c1[2], push[2];       // entry + 1 that reads it; 0: none
    uint8_t ubo_e[2][18], ssbo_e[2][16], tex_e[2][128];   // the entry that reads the slot
    BpEnt e[];
};
typedef struct { VkDescSlot out; uint16_t type; uint8_t separate; } BkTex;
static _Thread_local struct {
    int mode;                            // this draw's
    const VkPipeInfo *info;              // the pipeline d was built for by the last draw; NULL: none
    uint32_t ubo[2], ssbo[2];            // slots whose descriptor below is current
    uint64_t tex[2][2];
    uint8_t c0[2], c1[2], push;
    uint32_t binst[2];
    uint64_t key[7];
    int nfbl;
    VkImage fbl[9];
    uint64_t draws, same, built, moved, sets, kept;   // DEBUG-BINDKEEP
    VkDescriptorBufferInfo ubo_d[2][18], ssbo_d[2][16], c0_d[2], c1_d[2], push_d;
    BkTex tex_d[2][128];
    VkDescSlot d[MAX_DESC];
} BK;
static int bk_on = -1;

static void bk_drop(void) {
    BK.info = NULL;
    memset(BK.ubo, 0, sizeof BK.ubo), memset(BK.ssbo, 0, sizeof BK.ssbo), memset(BK.tex, 0, sizeof BK.tex);
    memset(BK.c0, 0, sizeof BK.c0), memset(BK.c1, 0, sizeof BK.c1), BK.push = 0;
}

// The graphics stage's row here; 2: none.
static inline int bk_row(int st) { return st == NVN_STAGE_VS ? 0 : st == NVN_STAGE_FS ? 1 : 2; }

static struct BindPlan *plan_make(const VkPipeInfo *info) {
    uint32_t nd = 0;
    for (uint32_t i = 0; i < info->n_bindings; i++) nd += info->bindings[i].count ? info->bindings[i].count : 1;
    struct BindPlan *p = calloc(1, sizeof *p + sizeof(BpEnt) * nd);
    if (!p) rt_fatal("vk: out of memory");
    uint32_t n_sets = info->n_sets ? info->n_sets : 1;
    p->ok = info->bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS && n_sets <= 2 && !info->need_w && nd < 255 && info->n_bindings <= MAX_BINDINGS;
    for (uint32_t i = 0, d = 0; i < info->n_bindings && p->ok; i++) {
        const VkPipeBinding *b = &info->bindings[i];
        const GfxShaderRes *r = b->res;
        uint32_t cnt = b->count ? b->count : 1;
        int st = b->nst, s = b->kind == VK_PIPE_SUPPORT ? 0 : bk_row(st);
        if (s > 1) { p->ok = 0; break; }
        uint8_t set = n_sets == 2 && i >= info->set_lo[1];
        if (!p->dn[set]) p->d0[set] = d;
        p->dn[set] += cnt;
        for (uint32_t k = 0; k < cnt; k++, d++) {
            BpEnt *e = &p->e[p->n++];
            *e = (BpEnt){.how = BH_ALWAYS, .s = (uint8_t)s, .i = (uint8_t)i, .d = (uint16_t)d, .set = set, .k = (uint8_t)k};
            int slot = b->slot + (int)k;
            if (b->kind == GFX_RES_UBO) {
                if (slot == 0 && c0_on()) e->how = BH_C0;
                else if (slot == 1) e->how = BH_C1;
#ifdef GAME_NS2
                else if (slot == NVN2_PUSH_BANK) e->how = BH_PUSH;
#endif
                else if (slot >= 3 && slot - 3 < 18) {
                    e->how = BH_UBO, e->slot = (uint8_t)(slot - 3);
                } else e->how = BH_ZERO;
            } else if (b->kind == GFX_RES_SSBO) {
                int ubo, ss = ssbo_slot(r, st, &ubo);   // (every descriptor of the binding is the same range)
                if (r->cbuf_slot != GFX_CB_GMEM && !(r->flags & (1 | GFX_SSBO_FADD)) && ss >= 0 && ss < 16 && !ubo) {
                    e->how = BH_SSBO, e->slot = (uint8_t)ss;
                }
            } else if (b->kind == GFX_RES_TEX || b->kind == GFX_RES_IMG) {
                if (b->type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER || b->type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER) {
                    e->how = BH_VIEW;
                } else if (b->kind == GFX_RES_TEX && slot >= 0 && slot < 128) {
                    e->how = BH_TEX, e->slot = (uint8_t)slot, e->type = r->type, e->separate = r->separate;
                    e->pixel = (r->flags & GFX_TEX_PIXEL) != 0;
                }
            } else if (b->kind != VK_PIPE_SUPPORT) {
                p->ok = 0;
            }
        }
        p->nd = (uint16_t)d;
    }
    for (int i = 1; i < p->n; i++) {   // by how, a binding's descriptors in their order
        BpEnt e = p->e[i];
        int j = i;
        for (; j > 0 && p->e[j - 1].how > e.how; j--) p->e[j] = p->e[j - 1];
        p->e[j] = e;
    }
    for (int i = 0; i < p->n; i++) {
        const BpEnt *e = &p->e[i];
        const uint8_t at = (uint8_t)i;
        for (int h = e->how; h < 4; h++) p->end[h] = (uint16_t)(i + 1);
        uint8_t *one = e->how == BH_C0 ? &p->c0[e->s] : e->how == BH_C1 ? &p->c1[e->s] : e->how == BH_PUSH ? &p->push[e->s] : NULL;
        if (one) {
            if (*one) p->twice = 1;
            *one = at + 1;
        } else if (e->how == BH_UBO) {
            if (p->ubo[e->s] >> e->slot & 1) p->twice = 1;
            p->ubo[e->s] |= 1u << e->slot, p->ubo_e[e->s][e->slot] = at;
        } else if (e->how == BH_SSBO) {
            if (p->ssbo[e->s] >> e->slot & 1) p->twice = 1;
            p->ssbo[e->s] |= 1u << e->slot, p->ssbo_e[e->s][e->slot] = at;
        } else if (e->how == BH_TEX) {
            if (p->tex[e->s][e->slot >> 6] >> (e->slot & 63) & 1) p->twice = 1;
            p->tex[e->s][e->slot >> 6] |= 1ull << (e->slot & 63), p->tex_e[e->s][e->slot] = at;
        }
    }
    return p;
}

static const struct BindPlan *plan_of(const VkPipeInfo *info) {
    struct BindPlan *p = __atomic_load_n(&info->plan, __ATOMIC_ACQUIRE);
    if (__builtin_expect(p != NULL, 1)) return p;
    if (!info->prep) pipe_prep((VkPipeInfo *)info);
    struct BindPlan *was = NULL, *made = plan_make(info);   // chunks of a stretch may make it at the same time
    if (__atomic_compare_exchange_n(&((VkPipeInfo *)info)->plan, &was, made, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) return made;
    free(made);
    return was;
}

// Everything the kept descriptors were made under besides the slots themselves; a move of any drops them.
static void bk_key(const VkExec *ex, uint64_t k[7]) {
    k[0] = (uint64_t)vk_texture_slots_gen() << 32 | vk_texture_epoch();
    k[1] = (uint64_t)vk_sampler_gen() << 32 | (uint32_t)(vk_tail_watch << 1 | (vk_uc_on_ != 0));
    k[2] = vk_mem_gen() + vk_usnap_gen();   // both only grow
    k[3] = vk_texture_asof_limit();
    k[4] = ex->fence;
    const VkTexImage *sw = vk_dlaa_swap_img;
    k[5] = (uintptr_t)sw;
    k[6] = sw && (vk_dlaa_swap_all || (ex->in_pass && ex->pass_w > sw->width + 1)) ? (uint64_t)(uintptr_t)vk_dlaa_swap_view | 1 : 0;   // tex_info's test
}

static int tex_hold_short(void);
// An entry's descriptor into o; 1 when it may be kept (nothing of it is this draw's alone).
static int bk_resolve(VkExec *ex, const VkPipeInfo *info, const BpEnt *e, VkDescSlot *o, int *locked) {
    const VkPipeBinding *b = &info->bindings[e->i];
    const GfxShaderRes *r = b->res;
    int st = b->nst, slot = b->slot + e->k, was = RS.volatile_;
    RS.volatile_ = 0;
    if (b->kind == VK_PIPE_SUPPORT) {
        float in[3];
        support_in(ex, in);
        if (!B.sup_valid || rk_neq(in, B.sup_in, sizeof in)) {
            uint8_t tmp[SUPPORT_BYTES];
            support_fill(tmp, in[0], in[1], in[2]);
            memcpy(B.sup_in, in, sizeof in);
            if (!B.sup_valid || rk_neq(tmp, B.support, SUPPORT_BYTES)) {   // a new buffer only when the contents changed
                VkBuffer sb;
                VkDeviceSize so;
                memcpy(scratch(ex, SUPPORT_BYTES, &sb, &so), tmp, SUPPORT_BYTES);
                memcpy(B.support, tmp, SUPPORT_BYTES);
                B.sup_buf = sb, B.sup_off = so, B.sup_valid = 1;
            }
        }
        o->buffer = (VkDescriptorBufferInfo){B.sup_buf, B.sup_off, SUPPORT_BYTES};
    } else if (b->kind == GFX_RES_UBO) {
        o->buffer = ubo_info(ex, st, slot);
    } else if (b->kind == GFX_RES_SSBO) {
        o->buffer = ssbo_info(ex, st, r, r->flags & GFX_SSBO_FADD ? 2 : r->flags & 1);
#ifdef GAME_NS2
        if (info->pool && r->cbuf_slot != GFX_CB_GMEM) {   // as in bind_resources_: a table its shaders take handles from
            int ubo, ss = ssbo_slot(r, st, &ubo);
            uint64_t ta = 0;
            if (ss >= 0 && ss < 16) ta = ubo ? ex->ubo[st][ss].addr : ex->ssbo[st][ss].addr;
            else if (ubo_ptr_res(r)) ta = ubo_ptr(ex, st, r);
            if (ta && o->buffer.range && o->buffer.range != VK_WHOLE_SIZE)
                vk_texture_handle_table(ta - (vk_caps.sbuf_align ? ta & (vk_caps.sbuf_align - 1) : 0), o->buffer.range);
        }
#endif
    } else {
        int img = b->kind == GFX_RES_IMG;
        uint64_t h = img ? (slot >= 0 && slot < 32 ? ex->img[st][slot] : 0) : (slot >= 0 && slot < 128 ? ex->tex[st][slot] : 0);
        td_lock = locked;
        tex_info(ex, r, h, img, r->separate, &o->image);   // takes the texture lock when it looks up
        td_lock = NULL;
        o->w[2] = (uint32_t)o->image.imageLayout;   // zero the tail padding
        for (int k = 0; __builtin_expect(vk_uc_on_, 0) && k < 1; k++)
            vk_uc_note_view(ex->cb, (uint64_t)(uintptr_t)o->image.imageView, img ? UC_STORAGE : UC_SAMPLED, __builtin_return_address(0));
        if (vk_tail_watch && o->image.imageView)
            vk_tail_view(ex->cb, (uint64_t)(uintptr_t)o->image.imageView, img ? UC_STORAGE : UC_SAMPLED);
        if (*locked && tex_hold_short()) vk_texture_unlock(), *locked = 0, tds_hold_cuts++;
    }
    int keep = !RS.volatile_;
    RS.volatile_ |= was;
    return keep;
}

// The descriptor of a slot whose bit is clear, made and put beside it; its bit is set when it may be kept.
static __attribute__((noinline)) void bk_make(VkExec *ex, const VkPipeInfo *info, const BpEnt *e, int *locked) {
    const int s = e->s, slot = e->slot;
    VkDescSlot v;
    const int keep = bk_resolve(ex, info, e, &v, locked);
    BK.built++;
    if (e->how == BH_UBO) BK.ubo_d[s][slot] = v.buffer, BK.ubo[s] |= (uint32_t)keep << slot;
    else if (e->how == BH_SSBO) BK.ssbo_d[s][slot] = v.buffer, BK.ssbo[s] |= (uint32_t)keep << slot;
    else BK.tex_d[s][slot] = (BkTex){v, e->type, e->separate}, BK.tex[s][slot >> 6] |= (uint64_t)keep << (slot & 63);
}

// An entry's descriptor into its place in d; the set as a bit when it differs from what was there.
static inline __attribute__((always_inline)) uint32_t bk_put(const BpEnt *e, const VkDescSlot *v) {
    VkDescSlot *o = &BK.d[e->d];
    if (o->w[0] == v->w[0] && o->w[1] == v->w[1] && o->w[2] == v->w[2]) return 0;
    *o = *v;
    return 1u << e->set;
}
static inline __attribute__((always_inline)) uint32_t bk_put_buf(const BpEnt *e, const VkDescriptorBufferInfo *b) {
    VkDescSlot v;
    v.buffer = *b;
    return bk_put(e, &v);
}
static inline __attribute__((always_inline)) uint32_t bk_put_tex(VkExec *ex, const VkPipeInfo *info, const BpEnt *e, int *locked) {
    const BkTex *t = &BK.tex_d[e->s][e->slot];
    if (__builtin_expect(t->type != e->type || t->separate != e->separate, 0)) bk_make(ex, info, e, locked);   // the slot read as another kind
    VkDescSlot v = t->out;
    if (__builtin_expect(e->pixel, 0)) v.image.sampler = Z.samp;   // the nearest texel, clamped
    return bk_put(e, &v);
}
// The entries that are neither a uniform block, a storage buffer nor a texture of a slot.
static uint32_t bk_other(VkExec *ex, const VkPipeInfo *info, const BpEnt *e, int *locked) {
    const int s = e->s;
    VkDescSlot v;
    switch (e->how) {
    case BH_C0:
        if (!BK.c0[s] || BK.binst[s] != c0_binst)
            BK.c0_d[s] = c0_info(ex, s ? NVN_STAGE_FS : NVN_STAGE_VS), BK.binst[s] = c0_binst, BK.c0[s] = 1, BK.built++;
        return bk_put_buf(e, &BK.c0_d[s]);
    case BH_C1:
        if (!BK.c1[s]) BK.c1[s] = (uint8_t)bk_resolve(ex, info, e, &v, locked), BK.c1_d[s] = v.buffer, BK.built++;
        return bk_put_buf(e, &BK.c1_d[s]);
#ifdef GAME_NS2
    case BH_PUSH:
        if (!BK.push) BK.push_d = ubo_info(ex, s ? NVN_STAGE_FS : NVN_STAGE_VS, NVN2_PUSH_BANK), BK.push = 1, BK.built++;
        return bk_put_buf(e, &BK.push_d);
#endif
    case BH_ZERO: v.buffer = zero_info(LIM.ubo_max); return bk_put(e, &v);
    case BH_VIEW: v.w[0] = v.w[1] = v.w[2] = 0, v.view = Z.zview; return bk_put(e, &v);
    }
    BK.built++;
    bk_resolve(ex, info, e, &v, locked);
    return bk_put(e, &v);
}

static void bk_check(VkExec *ex, const VkPipeInfo *info, const struct BindPlan *p, int *locked) {
    static volatile int32_t raced;
    for (int i = 0; i < p->n; i++) {
        const BpEnt *e = &p->e[i];
        VkDescSlot v;
        if (e->how == BH_ALWAYS || e->how == BH_PUSH) continue;   // made for this draw; a push block's copy is a new one
        if (e->how == BH_VIEW) v.w[0] = v.w[1] = v.w[2] = 0, v.view = Z.zview;
        else if (!bk_resolve(ex, info, e, &v, locked)) continue;
        if (e->pixel) v.image.sampler = Z.samp;
        if (!rk_neq(&v, &BK.d[e->d], sizeof v)) continue;
        uint64_t k[7];
        bk_key(ex, k);
        if (rk_neq(k, BK.key, sizeof k)) {
            if (plat_inc32(&raced) <= 4) rt_log("vk_exec: bind keep check: a kept descriptor differed after a generation moved during the draw");
            continue;
        }
        const VkDescSlot *w = &BK.d[e->d];
        rt_fatal("vk_exec: bind keep check: program %llu, binding %u (kind %u, stage %u, slot %u): kept %#llx %#llx %#llx, "
                 "a lookup gives %#llx %#llx %#llx", (unsigned long long)ex->prog->serial, e->i, e->how, e->s, e->slot,
                 (unsigned long long)w->w[0], (unsigned long long)w->w[1], (unsigned long long)w->w[2],
                 (unsigned long long)v.w[0], (unsigned long long)v.w[1], (unsigned long long)v.w[2]);
    }
}

// The texture pool's set (vk_texpool.c) after sets 0 and 1: binding those with another layout first would disturb it.
// Once per layout and command buffer: the set stays bound while the layout it was bound with stays in use. Bound again
// for every draw it was 2,400 vkCmdBindDescriptorSets a frame in the forest (0.28 ms inside the driver).
// REKARINA_POOL_BIND_KEEP=0: a bind per draw.
// A draw with another layout, with the pool or without, may disturb the set: the next one binds it again.
static void bind_pool_set(VkExec *ex, const VkPipeInfo *info) {
    static int keep = -1;
    if (keep < 0) keep = rt_knob("POOL_BIND_KEEP", "1");
    int pk = info->bind_point == VK_PIPELINE_BIND_POINT_COMPUTE;
    if (!keep || B.pool_layout[pk] != info->layout) {
        B.pool_layout[pk] = VK_NULL_HANDLE;
        if (info->pool) {
            vk_tpool_bind(ex->cb, info->bind_point, info->layout);
            if (vk_tail_watch & 1) vk_sync_tail_loose("the texture pool");
            B.pool_layout[pk] = info->layout;
        }
    }
}

// bind_resources_ for a draw whose pipeline has a plan. 0: it has none that serves.
static int bind_kept(VkExec *ex, const VkPipeInfo *info, int mode) {
    const struct BindPlan *p = plan_of(info);
    if (__builtin_expect(!p->ok || mo_ovr_on || tc_n, 0)) return BK.info = NULL, 0;
    if (!__atomic_load_n(&LIM.ubo_max, __ATOMIC_ACQUIRE)) limits_init();
    uint64_t k[7];
    bk_key(ex, k);
    if (__builtin_expect(rk_neq(k, BK.key, sizeof k), 0)) {
        if (k[1] != BK.key[1] || k[2] != BK.key[2] || k[4] != BK.key[4]) {   // buffers (k[1]: their uses are noted again)
            memset(BK.ubo, 0, sizeof BK.ubo), memset(BK.ssbo, 0, sizeof BK.ssbo);
            memset(BK.c1, 0, sizeof BK.c1);
        }
        if (k[0] != BK.key[0] || k[1] != BK.key[1] || k[3] != BK.key[3] || k[4] != BK.key[4] || k[5] != BK.key[5] || k[6] != BK.key[6])
            memset(BK.tex, 0, sizeof BK.tex);
        memcpy(BK.key, k, sizeof k);
        BK.moved++;
    }
    if (__builtin_expect(ex->nfbl | BK.nfbl, 0)) {   // images in the feedback layout: their descriptors say so
        int n = ex->nfbl < 9 ? ex->nfbl : 9;
        if (n != BK.nfbl || memcmp(BK.fbl, ex->fbl_img, sizeof *BK.fbl * (size_t)n)) {
            memset(BK.tex, 0, sizeof BK.tex);
            BK.nfbl = n, memcpy(BK.fbl, ex->fbl_img, sizeof *BK.fbl * (size_t)n);
        }
    }
    int locked = 0;
    uint32_t changed = 0;   // sets
    const int same = BK.info == info && !p->twice;
    BK.draws++;
    // The slots it reads whose descriptors are not current. A handful: 3.3 bind ops stand before a draw. With the same
    // pipeline as the draw before they are the only ones of its places that can differ.
    for (int s = 0; s < 2; s++) {
        for (uint32_t m = p->ubo[s] & ~BK.ubo[s]; m; m &= m - 1) {
            const BpEnt *e = &p->e[p->ubo_e[s][__builtin_ctz(m)]];
            bk_make(ex, info, e, &locked);
            if (same) changed |= bk_put_buf(e, &BK.ubo_d[s][e->slot]);
        }
        for (uint32_t m = p->ssbo[s] & ~BK.ssbo[s]; m; m &= m - 1) {
            const BpEnt *e = &p->e[p->ssbo_e[s][__builtin_ctz(m)]];
            bk_make(ex, info, e, &locked);
            if (same) changed |= bk_put_buf(e, &BK.ssbo_d[s][e->slot]);
        }
        for (int q = 0; q < 2; q++)
            for (uint64_t m = p->tex[s][q] & ~BK.tex[s][q]; m; m &= m - 1) {
                const BpEnt *e = &p->e[p->tex_e[s][q << 6 | __builtin_ctzll(m)]];
                bk_make(ex, info, e, &locked);
                if (same) changed |= bk_put_tex(ex, info, e, &locked);
            }
    }
    int i = 0;
    if (same) {
        BK.same++;
        i = p->end[BH_TEX];
    } else {
        for (; i < p->end[BH_UBO]; i++) BK.d[p->e[i].d].buffer = BK.ubo_d[p->e[i].s][p->e[i].slot];
        for (; i < p->end[BH_SSBO]; i++) BK.d[p->e[i].d].buffer = BK.ssbo_d[p->e[i].s][p->e[i].slot];
        for (; i < p->end[BH_TEX]; i++) bk_put_tex(ex, info, &p->e[i], &locked);
    }
    for (; i < p->n; i++) changed |= bk_other(ex, info, &p->e[i], &locked);
    BK.info = info;
    if (mode == 2) bk_check(ex, info, p, &locked);
    if (locked) vk_texture_unlock();
    if (info->layout != B.ds_layout) {   // another layout: sets bound before may be disturbed
        B.ds_layout = info->layout;
        B.ds_bound[0] = B.ds_bound[1] = VK_NULL_HANDLE;
        B.ds_pushed[0] = B.ds_pushed[1] = 0;
    }
    const uint32_t n_sets = info->n_sets ? info->n_sets : 1;
    for (uint32_t s = 0; s < n_sets; s++) {
        const VkDescSlot *ds = &BK.d[p->d0[s]];
        const uint32_t dbytes = (uint32_t)(p->dn[s] * sizeof *ds);
        if (!dbytes) continue;   // (no fragment stage: set 1 is empty and unused)
        const int stays = same && !(changed >> s & 1);
        if (s ? info->push1 : info->push) {
            // Not compared with the push before it: another pipeline's repeats it for 1 draw in 250.
            if (stays && B.ds_pushed[s] && push_skip_on()) {
                BS.push_skip++, BK.kept++;
                continue;
            }
            rec_push_tpl(vk_pipeline_push_tpl_fn(), ex->cb, info->tpl[s], info->layout, s, ds, dbytes);
            BS.push++, BK.sets++;
            B.ds_bound[s] = VK_NULL_HANDLE, B.ds_pushed[s] = 1;
            DS.pn[s] = 0;   // bind_resources_ has no bytes of this push to compare with
        } else {
            VkDescriptorSetLayout sl = s ? info->set_layout1 : info->set_layout;
            VkDescriptorSet set = B.ds_last[s];
            if (!set || B.ds_last_layout[s] != sl || DS.n[s] != dbytes || (!stays && rk_neq(DS.sig[s], ds, dbytes))) {
                set = alloc_set(ex, sl);
                vk_pipeline_update_tpl_fn()(vk_ctx()->device, set, info->tpl[s], ds);
                B.ds_last[s] = set, B.ds_last_layout[s] = sl, DS.n[s] = dbytes;
                memcpy(DS.sig[s], ds, dbytes);
                BS.set_new++, BK.sets++;
            } else {
                BS.set_reuse++, BK.kept++;
            }
            if (B.ds_bound[s] != set) {
                vkCmdBindDescriptorSets(ex->cb, info->bind_point, info->layout, s, 1, &set, 0, NULL);
                B.ds_bound[s] = set, B.ds_pushed[s] = 0;
            }
        }
    }
    bind_pool_set(ex, info);
    B.res_valid = 0;   // bind_resources_'s own skip compares with a build of its own
    ex->recorded++;
    if (__builtin_expect(!(BK.draws & 0xfffff), 0))
        rt_log("vk_exec: bind keep: %llu draws of this thread: %.1f %% of the pipeline before them, %.2f descriptors made a draw, "
               "%.2f sets written and %.2f kept, the generations moved before %.2f %%", (unsigned long long)BK.draws,
               100.0 * (double)BK.same / (double)BK.draws, (double)BK.built / (double)BK.draws, (double)BK.sets / (double)BK.draws,
               (double)BK.kept / (double)BK.draws, 100.0 * (double)BK.moved / (double)BK.draws);
    return 1;
}

static int bind_keep_mode(void) {   // 0 off, 1 on, 2 check
    if (bk_on < 0) {
        const char *e = cfg_get("REKARINA_BIND_KEEP");
        int m = e && !strcmp(e, "check") ? 3 : rt_knob("BIND_KEEP", "1");
        if (e && *e) rt_log("vk_exec: bindings kept from the draw before: %s (REKARINA_BIND_KEEP)", m == 3 ? "checked" : m == 2 ? "by turns" : m ? "on" : "off");
        bk_on = m;
    }
    return bk_on == 3 ? 2 : RT_KNOB_ON(bk_on);
}

static void bind_resources_(VkExec *ex, const VkPipeInfo *info);
// DEBUG-CSBIND: REKARINA_BIND_STATS_CS=1: where a dispatch's binding time goes (the loop over its bindings, the sets'
// push or write, the rest), and its bindings by kind, logged every 4,000 dispatches (replay thread and chunk threads).
static _Thread_local uint64_t csb_loop, csb_sets;
static void bind_resources(VkExec *ex, const VkPipeInfo *info) {
    uint64_t t = sec_begin();
    if (CSB.on < 0) CSB.on = cfg_env("REKARINA_BIND_STATS_CS") != NULL;
    uint64_t c0 = CSB.on && info->bind_point == VK_PIPELINE_BIND_POINT_COMPUTE ? plat_now_ns() : 0;
    bind_resources_(ex, info);
    if (c0) {
        uint64_t n = __atomic_add_fetch(&CSB.n, 1, __ATOMIC_RELAXED);
        __atomic_add_fetch(&CSB.total, plat_now_ns() - c0, __ATOMIC_RELAXED);
        __atomic_add_fetch(&CSB.loop, csb_loop, __ATOMIC_RELAXED);
        __atomic_add_fetch(&CSB.sets, csb_sets, __ATOMIC_RELAXED);
        if (n % 4000 == 0)
            rt_log("CSBIND %llu dispatches: per dispatch %.2f us (bindings loop %.2f, sets %.2f, rest %.2f); bindings ubo %.2f "
                   "ssbo %.2f tex %.2f img %.2f; pushes %.2f sets written %.2f; us per dispatch in ubo %.2f ssbo %.2f tex %.2f "
                   "img %.2f; written ssbo %.2f a dispatch, %.2f us of the ssbo time; gmem table %.2f a dispatch %.2f us, log %.2f %.2f us",
                   (unsigned long long)n, CSB.total / 1e3 / n,
                   CSB.loop / 1e3 / n, CSB.sets / 1e3 / n, (CSB.total - CSB.loop - CSB.sets) / 1e3 / n, CSB.ubo / (double)n,
                   CSB.ssbo / (double)n, CSB.tex / (double)n, CSB.img / (double)n, CSB.push / (double)n, CSB.set_new / (double)n,
                   CSB.t_ubo / 1e3 / n, CSB.t_ssbo / 1e3 / n, CSB.t_tex / 1e3 / n, CSB.t_img / 1e3 / n, CSB.n_wr / (double)n,
                   CSB.t_wr / 1e3 / n, CSB.n_gm[0] / (double)n, CSB.t_gm[0] / 1e3 / n, CSB.n_gm[1] / (double)n,
                   CSB.t_gm[1] / 1e3 / n);
        if (n % 4000 == 0 && CSB.g_n)
            rt_log("CSBIND gmem: %llu binds: per bind sync %.2f us, table %.2f us, log %.2f us, write-back %.2f us",
                   (unsigned long long)CSB.g_n, CSB.g_sync / 1e3 / CSB.g_n, CSB.g_snap / 1e3 / CSB.g_n,
                   CSB.g_use / 1e3 / CSB.g_n, CSB.g_wb / 1e3 / CSB.g_n);
    }
    sec_end(info->bind_point == VK_PIPELINE_BIND_POINT_COMPUTE ? SEC_BIND_CS : SEC_BIND_RES, t);   // BIND_CS: dispatches
}

static int tex_hold_short(void) {   // REKARINA_TEX_HOLD: binding (the default since 2026-11-17) or draw (as before)
    static int on = -1;
    if (on < 0) { const char *e = cfg_get("REKARINA_TEX_HOLD"); on = !(e && !strcmp(e, "draw")); }
    return on;
}

static void bind_resources_(VkExec *ex, const VkPipeInfo *info) {
    static _Thread_local VkWriteDescriptorSet w[MAX_BINDINGS];
    static _Thread_local VkDescSlot d[MAX_DESC];
    static _Thread_local VkBufferView bv[MAX_DESC];
    if (info->n_bindings > MAX_BINDINGS) rt_fatal("vk: %u descriptor bindings exceed the replay's %d", info->n_bindings, MAX_BINDINGS);
    bind_stats(info);
    int gfx = info->bind_point == VK_PIPELINE_BIND_POINT_GRAPHICS;
    if (gfx) {
        const int keep = bind_keep_mode();
        if (keep && bind_kept(ex, info, keep)) return;
    }
    BK.info = NULL;   // the sets below are another build's (a dispatch's too: DS and B.ds_last are one for both)
    int skip = gfx ? bind_skip_on() : 0, same = 0, was_valid = B.res_valid;
    if (skip) {
        same = bind_sig(ex, info);
        if (same && was_valid && skip == 1) {
            for (int i = 0; i < RS.ncnt; i++) vk_mem_count(RS.cnt[i].cls, RS.cnt[i].use, RS.cnt[i].bytes);
            BS.bind_skip++;
            ex->recorded++;
            return;
        }
        B.res_valid = 0;   // until the build below ends
        if (skip == 2) memcpy(RS.pcnt, RS.cnt, sizeof RS.cnt), RS.pncnt = RS.ncnt;
        RS.rec = 1, RS.ncnt = 0, RS.cnt_over = 0, RS.volatile_ = 0, RS.cmds = 0;
    }
    uint32_t n_sets = info->n_sets ? info->n_sets : 1;
    if (!info->prep) pipe_prep((VkPipeInfo *)info);
    // bindings [lo, hi) and first descriptor per set; need_w: a set without a template, fill the write structs
    uint32_t lo[2] = {info->set_lo[0], info->set_lo[1]}, hi[2] = {info->set_hi[0], info->set_hi[1]}, d0[2] = {0, 0};
    int need_w = info->need_w;
    uint32_t nd = 0;
    int tlocked = 0;   // the texture lock, taken at the draw's first texture lookup and held to its last
    int sc = gfx && !mo_ovr_on ? slot_cache_on() : 0;   // "descriptors kept per bound slot"
    if (sc) slot_cache_stamp(ex);
    int sc_tex = sc && !ex->nfbl && !vk_dlaa_swap_img && !tc_n;
    td_lock = &tlocked;
    const int csb = CSB.on > 0 && !gfx;   // DEBUG-CSBIND
    uint64_t csb_t = csb ? plat_now_ns() : 0;
    for (uint32_t i = 0; i < info->n_bindings; i++) {
        const VkPipeBinding *b = &info->bindings[i];
        const GfxShaderRes *r = b->res;
        uint32_t cnt = b->count ? b->count : 1;
        if (nd + cnt > MAX_DESC) rt_fatal("vk: %u descriptors exceed the replay's %d", nd + cnt, MAX_DESC);
        if (n_sets == 2 && i == lo[1]) d0[1] = nd;
        VkDescSlot *o = &d[nd];
        int st = b->nst, kind = 0;   // kind: 0 buffer, 1 image, 2 texel buffer view
        uint64_t csb_b = csb ? plat_now_ns() : 0;   // DEBUG-CSBIND
        if (b->kind == VK_PIPE_SUPPORT) {
            float in[3];
            support_in(ex, in);
            if (!B.sup_valid || rk_neq(in, B.sup_in, sizeof in)) {   // support_fill reads only these
                uint8_t tmp[SUPPORT_BYTES];
                support_fill(tmp, in[0], in[1], in[2]);
                memcpy(B.sup_in, in, sizeof in);
                if (!B.sup_valid || rk_neq(tmp, B.support, SUPPORT_BYTES)) {   // a new buffer only when the contents changed
                    VkBuffer sb;
                    VkDeviceSize so;
                    memcpy(scratch(ex, SUPPORT_BYTES, &sb, &so), tmp, SUPPORT_BYTES);
                    memcpy(B.support, tmp, SUPPORT_BYTES);
                    B.sup_buf = sb, B.sup_off = so, B.sup_valid = 1;
                }
            }
            o->buffer = (VkDescriptorBufferInfo){B.sup_buf, B.sup_off, SUPPORT_BYTES};
        } else if (b->kind == GFX_RES_UBO) {
            for (uint32_t k = 0; k < cnt; k++) {
                int slot = b->slot + (int)k;
                if (!sc || (unsigned)st >= 6 || slot < 3 || slot - 3 >= 18) {
                    o[k].buffer = ubo_info(ex, st, slot);
                    continue;
                }
                const p_bind_buf *u = &ex->ubo[st][slot - 3];
                ScBuf *e = &SC.ubo[st][slot - 3];
                if (e->stamp == SC.stamp && e->addr == u->addr && e->size == u->size) {
                    o[k].buffer = e->out;
                    if (e->n) count_use(e->cls, e->use, e->n);
                    SC.hits++;
                    if (sc == 2) {
                        VkDescriptorBufferInfo x = ubo_info(ex, st, slot);
                        if ((x.buffer != e->out.buffer || x.offset != e->out.offset || x.range != e->out.range) && !slot_cache_moved(ex))
                            rt_fatal("vk_exec: slot descriptor check: uniform slot %d of stage %d (%#llx + %#llx) kept as offset %#llx "
                                     "range %#llx, a lookup gives offset %#llx range %#llx%s", slot, st, (unsigned long long)u->addr,
                                     (unsigned long long)u->size, (unsigned long long)e->out.offset, (unsigned long long)e->out.range,
                                     (unsigned long long)x.offset, (unsigned long long)x.range,
                                     x.buffer != e->out.buffer ? " in another buffer" : "");
                    }
                    continue;
                }
                int vol = RS.volatile_;
                RS.volatile_ = 0;
                sc_cap = (typeof(sc_cap)){.on = 1};
                o[k].buffer = ubo_info(ex, st, slot);
                sc_cap.on = 0;
                if (RS.volatile_) e->stamp = 0;   // a copy made for this draw: the next draw gets its own
                else *e = (ScBuf){SC.stamp, u->addr, u->size, o[k].buffer, sc_cap.cls, sc_cap.use, sc_cap.n};
                RS.volatile_ |= vol;
                SC.misses++;
            }
        } else if (b->kind == GFX_RES_SSBO) {
            {   // DEBUG-POOLTAB
                static int tab = -1;
                if (tab < 0) { const char *e = cfg_get("REKARINA_POOLTAB"); tab = e && *e == '1'; }
                if (tab && info->pool && r->cbuf_slot != GFX_CB_GMEM) pooltab_log(ex, st, r, b->binding);
            }
            for (uint32_t k = 0; k < cnt; k++) o[k].buffer = ssbo_info(ex, st, r, r->flags & GFX_SSBO_FADD ? 2 : r->flags & 1);
#ifdef GAME_NS2
            // a storage buffer of a draw that reads the texture pool: one of the tables its shaders take texture
            // handles from (vk_texture.c "handle tables")
            if (info->pool && r->cbuf_slot != GFX_CB_GMEM) {
                int ubo, slot = ssbo_slot(r, st, &ubo);
                uint64_t ta = 0;
                if (slot >= 0 && slot < 16) ta = ubo ? ex->ubo[st][slot].addr : ex->ssbo[st][slot].addr;
                else if (ubo_ptr_res(r)) ta = ubo_ptr(ex, st, r);
                if (ta && o[0].buffer.range && o[0].buffer.range != VK_WHOLE_SIZE)
                    vk_texture_handle_table(ta - (vk_caps.sbuf_align ? ta & (vk_caps.sbuf_align - 1) : 0), o[0].buffer.range);
            }
#endif
        } else if (b->kind == GFX_RES_TEX || b->kind == GFX_RES_IMG) {
            int img = b->kind == GFX_RES_IMG;
            if (b->type == VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER || b->type == VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER) {
                kind = 2;
                for (uint32_t k = 0; k < cnt; k++) {   // buffer textures are not replayed yet
                    o[k].w[0] = 0, o[k].w[1] = 0, o[k].w[2] = 0;
                    o[k].view = Z.zview;
                    if (need_w) bv[nd + k] = Z.zview;
                }
            } else {
                kind = 1;
                // tex_info looks up with the texture lock held. Locking and unlocking around each binding was ~6,000
                // pairs a frame in forest village, 0.3-0.4 ms of the replay thread inside the lock's own code. A draw
                // whose textures are all kept per slot takes no lock at all.
                for (uint32_t k = 0; k < cnt; k++) {
                    int slot = b->slot + (int)k;
                    uint64_t h = 0;
                    if (img) h = slot >= 0 && slot < 32 ? ex->img[st][slot] : 0;
                    else h = slot >= 0 && slot < 128 ? ex->tex[st][slot] : 0;
                    ScTex *e = sc_tex && !img && h && (unsigned)st < 6 ? &SC.tex[st][slot] : NULL;
                    if (e && e->stamp == SC.stamp && e->h == h && e->type == r->type && e->separate == r->separate) {
                        o[k].image = e->out;
                        o[k].w[2] = (uint32_t)o[k].image.imageLayout;
                        SC.hits++;
                        if (sc == 2) {
                            VkDescriptorImageInfo x;
                            if (!tlocked) vk_texture_lock(), tlocked = 1;
                            tex_info(ex, r, h, img, r->separate, &x);
                            if ((x.sampler != e->out.sampler || x.imageView != e->out.imageView || x.imageLayout != e->out.imageLayout) &&
                                !slot_cache_moved(ex))
                                rt_fatal("vk_exec: slot descriptor check: texture slot %d of stage %d (handle %#llx, type %#x) "
                                         "kept with another %s than a lookup gives", slot, st, (unsigned long long)h, r->type,
                                         x.imageView != e->out.imageView ? "view" : x.sampler != e->out.sampler ? "sampler" : "layout");
                        }
                        continue;
                    }
                    tex_info(ex, r, h, img, r->separate, &o[k].image);   // takes the texture lock when it looks up
                    o[k].w[2] = (uint32_t)o[k].image.imageLayout;   // zero the tail padding
                    if (e) *e = (ScTex){SC.stamp, h, r->type, r->separate, o[k].image}, SC.misses++;
                }
                if (__builtin_expect(!img && (r->flags & GFX_TEX_PIXEL), 0))   // (after the slot cache: it keeps the game's sampler)
                    for (uint32_t k = 0; k < cnt; k++) o[k].image.sampler = Z.samp;   // the nearest texel, clamped
                for (uint32_t k = 0; __builtin_expect(vk_uc_on_, 0) && k < cnt; k++)   // DEBUG-USECHECK: whatever path sets them
                    vk_uc_note_view(ex->cb, (uint64_t)(uintptr_t)o[k].image.imageView, img ? UC_STORAGE : UC_SAMPLED,
                                    __builtin_return_address(0));
                for (uint32_t k = 0; vk_tail_watch && k < cnt; k++)   // the frame's end beside the next frame (vk_sync.c)
                    if (o[k].image.imageView) vk_tail_view(ex->cb, (uint64_t)(uintptr_t)o[k].image.imageView, img ? UC_STORAGE : UC_SAMPLED);
                // REKARINA_TEX_HOLD=binding: the lock a lookup of this binding took goes now, not at the draw's last
                // binding: the buffers resolved after it (uniform and storage ranges, the mirrors' notes) ran with the
                // texture lock held, and the replay thread waited behind chunk threads' holds (A's LOCKWHO 2026-11-17).
                if (tlocked && tex_hold_short()) vk_texture_unlock(), tlocked = 0, tds_hold_cuts++;
            }
        } else {
            rt_fatal("vk: binding %u has an unknown kind %d", (unsigned)b->binding, (int)b->kind);
        }
        if (csb) {   // DEBUG-CSBIND
            uint64_t dt = plat_now_ns() - csb_b;
            uint64_t *c = b->kind == GFX_RES_UBO ? &CSB.t_ubo : b->kind == GFX_RES_SSBO ? &CSB.t_ssbo
                        : b->kind == GFX_RES_TEX ? &CSB.t_tex : b->kind == GFX_RES_IMG ? &CSB.t_img : NULL;
            if (c) __atomic_add_fetch(c, dt, __ATOMIC_RELAXED);
            if (b->kind == GFX_RES_SSBO && (r->flags & (1 | GFX_SSBO_FADD)))
                __atomic_add_fetch(&CSB.t_wr, dt, __ATOMIC_RELAXED), __atomic_add_fetch(&CSB.n_wr, 1, __ATOMIC_RELAXED);
#ifdef GAME_NS2
            if (b->kind == GFX_RES_SSBO && r->cbuf_slot == GFX_CB_GMEM) {
                int wh = r->handle == 1;
                __atomic_add_fetch(&CSB.t_gm[wh], dt, __ATOMIC_RELAXED), __atomic_add_fetch(&CSB.n_gm[wh], 1, __ATOMIC_RELAXED);
            }
#endif
        }
        if (need_w) {
            w[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                                          .dstBinding = b->binding, .descriptorCount = cnt, .descriptorType = b->type};
            if (kind == 0) w[i].pBufferInfo = &o->buffer;   // a VkDescSlot is as large as either info struct
            else if (kind == 1) w[i].pImageInfo = &o->image;
            else w[i].pTexelBufferView = &bv[nd];
        }
        nd += cnt;
    }
    td_lock = NULL;
    if (tlocked) vk_texture_unlock();
    if (csb) {   // DEBUG-CSBIND
        uint64_t now = plat_now_ns();
        csb_loop = now - csb_t, csb_t = now;
        for (uint32_t i = 0; i < info->n_bindings; i++) {
            int kd = info->bindings[i].kind;
            uint64_t *c = kd == GFX_RES_UBO ? &CSB.ubo : kd == GFX_RES_SSBO ? &CSB.ssbo : kd == GFX_RES_TEX ? &CSB.tex
                        : kd == GFX_RES_IMG ? &CSB.img : NULL;
            if (c) __atomic_add_fetch(c, info->bindings[i].count ? info->bindings[i].count : 1, __ATOMIC_RELAXED);
        }
    }
    if (gfx && info->layout != B.ds_layout) {   // another layout: sets bound before may be disturbed
        B.ds_layout = info->layout;
        B.ds_bound[0] = B.ds_bound[1] = VK_NULL_HANDLE;
        B.ds_pushed[0] = B.ds_pushed[1] = 0;
    }
    for (uint32_t s = 0; s < n_sets; s++) {
        uint32_t i0 = lo[s], i1 = hi[s];
        const VkDescSlot *ds = &d[d0[s]];
        uint32_t dbytes = (uint32_t)(((s + 1 < n_sets ? d0[s + 1] : nd) - d0[s]) * sizeof *d);
        if (s && i1 == i0) continue;   // no fragment stage: set 1 is empty and unused
        if (s ? info->push1 : info->push) {
            uint32_t n = gfx && push_skip_on() ? dbytes : 0;
            if (n && B.ds_pushed[s] && DS.pn[s] == n && !rk_neq(DS.psig[s], ds, n)) {
                BS.push_skip++;
                continue;
            }
            if (info->tpl[s]) rec_push_tpl(vk_pipeline_push_tpl_fn(), ex->cb, info->tpl[s], info->layout, s, ds, dbytes);
            else rec_push(vk_pipeline_push_fn(), ex->cb, info->bind_point, info->layout, s, i1 - i0, w + i0);
            BS.push++;
            if (csb) __atomic_add_fetch(&CSB.push, 1, __ATOMIC_RELAXED);   // DEBUG-CSBIND
            RS.cmds++;
            if (gfx) {
                B.ds_bound[s] = VK_NULL_HANDLE, B.ds_pushed[s] = n != 0;
                if (n) DS.pn[s] = n, memcpy(DS.psig[s], ds, n);
            }
        } else if (!gfx || s > 1) {
            VkDescriptorSet set = alloc_set(ex, s ? info->set_layout1 : info->set_layout);
            write_set(info, s, set, ds, w, i0, i1);
            vkCmdBindDescriptorSets(ex->cb, info->bind_point, info->layout, s, 1, &set, 0, NULL);
            if (csb) __atomic_add_fetch(&CSB.set_new, 1, __ATOMIC_RELAXED);   // DEBUG-CSBIND
        } else {
            VkDescriptorSetLayout sl = s ? info->set_layout1 : info->set_layout;
            VkDescriptorSet set = B.ds_last[s];
            if (!set || B.ds_last_layout[s] != sl || DS.n[s] != dbytes || rk_neq(DS.sig[s], ds, dbytes)) {
                set = alloc_set(ex, sl);
                write_set(info, s, set, ds, w, i0, i1);
                B.ds_last[s] = set, B.ds_last_layout[s] = sl, DS.n[s] = dbytes;
                memcpy(DS.sig[s], ds, dbytes);
                BS.set_new++;
                RS.cmds++;
            } else {
                BS.set_reuse++;
            }
            if (B.ds_bound[s] != set) {
                vkCmdBindDescriptorSets(ex->cb, info->bind_point, info->layout, s, 1, &set, 0, NULL);
                B.ds_bound[s] = set, B.ds_pushed[s] = 0;
                RS.cmds++;
            }
        }
    }
    if (csb) csb_sets = plat_now_ns() - csb_t;   // DEBUG-CSBIND
    bind_pool_set(ex, info);
    if (skip) {
        RS.rec = 0;
        // An equal next draw records nothing when every push set holds its push (REKARINA_PUSH_SKIP on) and nothing made
        // the build unrepeatable; allocated sets are always bound to the one written last.
        int valid = !RS.volatile_ && !RS.cnt_over && RS.hn;
        for (uint32_t s = 0; s < n_sets; s++)
            if (hi[s] > lo[s] && (s ? info->push1 : info->push) && !B.ds_pushed[s]) valid = 0;
        if (skip == 2) {   // with the pipeline info equal (bind_sig), the packed descriptors determine every write
            uint32_t n = (uint32_t)(nd * sizeof *d);
            int wr = n != RS.ckn || rk_neq(RS.ck, d, n);
            int cn = RS.ncnt != RS.pncnt || rk_neq(RS.cnt, RS.pcnt, sizeof RS.cnt[0] * (size_t)RS.ncnt);
            if (same && was_valid && (wr || cn || RS.cmds)) {   // DEBUG-SKIPCHECK: which descriptor differs
                const uint64_t *a = (const uint64_t *)RS.ck, *b2 = (const uint64_t *)d;
                uint32_t words = sizeof *d / 8, dn = n < RS.ckn ? n : RS.ckn;
                rt_log("skip check: wr %d cn %d cmds %d, %u descriptor bytes (were %u)", wr, cn, RS.cmds, n, RS.ckn);
                for (uint32_t i = 0, at = 0, shown = 0; i < info->n_bindings && shown < 6; i++) {
                    const VkPipeBinding *pb = &info->bindings[i];
                    uint32_t cnt = pb->count ? pb->count : 1;
                    for (uint32_t k = 0; k < cnt && shown < 6; k++, at++) {
                        if ((at + 1) * sizeof *d > dn || !rk_neq(&a[at * words], &b2[at * words], sizeof *d)) continue;
                        rt_log("skip check: binding %u[%u] kind %d type %d stage %d slot %d: was %#llx %#llx %#llx, is %#llx %#llx %#llx",
                               i, k, (int)pb->kind, (int)pb->type, (int)pb->nst, (int)pb->slot + (int)k,
                               (unsigned long long)a[at * words], (unsigned long long)a[at * words + 1],
                               (unsigned long long)(words > 2 ? a[at * words + 2] : 0), (unsigned long long)b2[at * words],
                               (unsigned long long)b2[at * words + 1], (unsigned long long)(words > 2 ? b2[at * words + 2] : 0));
                        shown++;
                    }
                }
                rt_fatal("vk_exec: descriptor build skip check: a draw of program %llu with the inputs of the previous one "
                         "gets %s", (unsigned long long)ex->prog->serial,
                         RS.cmds ? "descriptor commands" : wr ? "other writes" : "other census counts");
            }
            if (same && was_valid) BS.bind_skip++;   // the draws a skip would have spared, compared instead
            RS.ckn = n;
            memcpy(RS.ck, d, n);
        }
        B.res_valid = valid;
    }
    ex->recorded++;
}

// ---- draws

static void bind_pipeline(VkExec *ex, VkPipelineBindPoint bp, VkPipeline p) {
    int k = bp == VK_PIPELINE_BIND_POINT_COMPUTE;
    if (B.pipe[k] == p) return;
    vkCmdBindPipeline(ex->cb, bp, p);
    ex->recorded++;
    B.pipe[k] = p;
    if (!k) B.st_valid = 0;
}

static VkViewport draw_viewport(VkExec *ex) {
    float x = 0, y = 0, w = (float)ex->pass_w, h = (float)ex->pass_h;
    if (ex->has_vp) {
        float k = ex->pass_scale > 1 ? (float)ex->pass_scale : 1.0f;
        x = ex->vp[0][0] * k, y = ex->vp[0][1] * k, w = ex->vp[0][2] * k, h = ex->vp[0][3] * k;
    }
    if (w < 1) w = 1;
    if (h < 1) h = 1;
    VkViewport v = {x, y + h, w, -h, ex->depth_range[0], ex->depth_range[1]};   // the y flip: negative height
    vk_dlaa_viewport(ex, &v);   // the scene's draws move by the DLAA jitter
    return v;
}

// The sun's shadow maps get a slope bias while an upscaler jitters the scene's camera (REKARINA_SUN_JITTER_BIAS=0: none).
// The game gives those maps no bias of their own: its shadow pass rebuilds each pixel's position from the scene's depth and
// moves it along a normal it rebuilds from the depths beside it, which keeps a surface out of its own shadow. The pass
// does not know the jitter, so the positions are off by up to half a pixel, another way each frame, and on a wall seen at a
// steep angle under a low sun the move is too short to cover that: the whole wall flickers between lit and shadowed. The
// slope follows the height the scene is drawn at (half the lines, twice the error). Left alone: maps up to 768 texels (the
// characters'), casters whose fragment shader reads a texture (leaves and other cut-outs, which would lose shadow and are
// never such a wall), maps with a bias of the game's own. (The cause and the cure were found by Longshot's authors, its
// gpu/vk/sun_jitter_bias.h; this is our own code.)
extern _Thread_local int vk_pipeline_sun_bias;   // vk_pipeline.c vk_pipeline_set_dynamic
static float sun_slope(const VkExec *ex, const GfxShader *fs) {
    const VkExecTarget *z = &ex->depth;
    if (z->format != VK_FORMAT_D16_UNORM || !z->image || ex->color[0].image || z->width != z->height) return 0.0f;
    if (z->width <= 768u * (z->scale > 1 ? z->scale : 1u)) return 0.0f;
    static int on = -1;
    if (on < 0) {
        on = rt_knob("SUN_JITTER_BIAS", "1");
        if (!on) rt_log("vk_exec: no slope bias in the sun's shadow maps under an upscaler's jitter (REKARINA_SUN_JITTER_BIAS=0)");
    }
    uint32_t lines = on ? vk_dlaa_jitter_lines() : 0;
    if (!lines) return 0.0f;
    if (ex->pipe.poly.offset_en && (ex->poly_offset.factor != 0.0f || ex->poly_offset.units != 0.0f)) return 0.0f;
    const GfxShaderRes *res;
    if (fs && gfx_shader_resources(fs, GFX_RES_TEX, &res) > 0) return 0.0f;
    static uint8_t said;
    if (!__atomic_exchange_n(&said, 1, __ATOMIC_RELAXED))
        rt_log("vk_exec: the sun's shadow maps take a slope bias while the scene's camera is jittered (%u lines: %.2f)", lines,
               2.0f * 960.0f / (float)lines);
    float s = 2.0f * 960.0f / (float)lines;
    return s < 6.0f ? s : 6.0f;
}
// Before a draw's dynamic state is set.
static void sun_slope_take(VkExec *ex, const GfxShader *fs) {
    float s = sun_slope(ex, fs);
    if (s == ex->sun_slope) return;
    ex->sun_slope = s;
    ex->dirty |= VK_EXEC_DIRTY_DEPTH_BIAS;
    B.st_valid = 0;
}

static void record_fixed(VkExec *ex) {
    VkCommandBuffer cb = ex->cb;
    if (ex->dirty & VK_EXEC_DIRTY_VIEWPORT) {
        VkViewport v = draw_viewport(ex);
        vkCmdSetViewportWithCount(cb, 1, &v);
        ex->recorded++;
    }
    if (ex->dirty & VK_EXEC_DIRTY_SCISSOR) {
        VkRect2D r = vk_exec_scissor(ex);
        vkCmdSetScissorWithCount(cb, 1, &r);
        ex->recorded++;
    }
    if (ex->dirty & VK_EXEC_DIRTY_DEPTH_BIAS) {
        if (ex->sun_slope != 0.0f) vkCmdSetDepthBias(cb, 0.0f, 0.0f, ex->sun_slope);
        else vkCmdSetDepthBias(cb, ex->poly_offset.units, ex->poly_offset.clamp, ex->poly_offset.factor);
        ex->recorded++;
    }
    if (ex->dirty & VK_EXEC_DIRTY_BLEND_CONST) {
        vkCmdSetBlendConstants(cb, ex->blend_color);
        ex->recorded++;
    }
    if (ex->dirty & VK_EXEC_DIRTY_STENCIL) {
        for (int f = 0; f < 2; f++) {
            VkStencilFaceFlags face = f ? VK_STENCIL_FACE_BACK_BIT : VK_STENCIL_FACE_FRONT_BIT;
            vkCmdSetStencilCompareMask(cb, face, ex->st_vmask[f]);
            vkCmdSetStencilWriteMask(cb, face, ex->st_wmask[f]);
            vkCmdSetStencilReference(cb, face, ex->st_ref[f]);
            ex->recorded += 3;
        }
    }
    ex->dirty = 0;
}

static void bind_vertex_buffers(VkExec *ex) {
    VkBuffer vb[17];
    VkDeviceSize vo[17], vsz[17], vstr[17];
    int vcls[17] = {0};
    void *vpool[17] = {0};
    int dyn = vk_pipeline_vertex_input_dynamic();
    // A stream whose range is the one its bound buffer was resolved from, with no pool or mirror change since
    // (vk_mem_gen, read before any resolve), resolves to that buffer again: most draws change one stream or none.
    uint64_t gen = vk_mem_gen();
    int same_gen = B.vb_valid && B.vgen == gen;
    for (int b = 0; b < 17; b++) {
        vb[b] = Z.zbuf, vo[b] = 0, vsz[b] = ZERO_BYTES, vstr[b] = b < 16 ? ex->pipe.vstream[b].stride : 0;
        if (b == VK_PIPE_ZERO_BINDING) continue;
        const NVNbufferRange *r = &ex->vbuf[b];
        if (same_gen && B.vin[b].address == r->address && B.vin[b].size == r->size) {
            vb[b] = B.vb[b], vo[b] = B.vo[b], vsz[b] = B.vsz[b], vcls[b] = B.vcls[b], vpool[b] = B.vpool[b];
            continue;
        }
        VkMemSpan sp;
        if (!r->address || !vk_mem_resolve(r->address, 1, &sp)) continue;
        VK_MEM_USE(sp);
        uint64_t n = r->size && r->size < sp.avail ? r->size : sp.avail;
        VK_MEM_CENSUS(sp, n);
        vb[b] = sp.buffer, vo[b] = sp.offset, vsz[b] = n, vcls[b] = sp.cls, vpool[b] = sp.pool;
    }
    memcpy(B.vcls, vcls, sizeof vcls), memcpy(B.vpool, vpool, sizeof vpool);
    memcpy(B.vin, ex->vbuf, sizeof B.vin);
    B.vgen = gen;
    if (B.vb_valid && !rk_neq(B.vb, vb, sizeof vb) && !rk_neq(B.vo, vo, sizeof vo) && !rk_neq(B.vsz, vsz, sizeof vsz) &&
        (dyn || !rk_neq(B.vstr, vstr, sizeof vstr)))
        return;
    vkCmdBindVertexBuffers2(ex->cb, 0, 17, vb, vo, vsz, dyn ? NULL : vstr);
    ex->recorded++;
    for (int b = 0; b < 17; b++)
        if (vcls[b]) vk_mem_count(vcls[b], VK_MUSE_VB, vsz[b]);
    if (rt_trace & RT_TRACE_PERF)
        for (int b = 0; b < 17; b++)
            if (vpool[b]) vk_mem_bound_note(vpool[b]);
    memcpy(B.vb, vb, sizeof vb), memcpy(B.vo, vo, sizeof vo), memcpy(B.vsz, vsz, sizeof vsz), memcpy(B.vstr, vstr, sizeof vstr);
    B.vb_valid = 1;
}

// REKARINA_PIPE_SKIP: which draws are skipped, rather than waited for, while their shaders or pipeline build.
// strict (0): only draws whose pass targets were all rendered in the previous presented frame; a pass with a target
//   that was not counts as one-shot and waits.
// any (1): also draws in a pass with at least one target rendered in the previous frame (a per-frame depth
//   buffer or g-buffer with a colour target the frame before did not use: half-resolution effect buffers in fights).
//   Passes with none (volumes, LUTs, shadow layers seen for the first time) still wait, and so do passes whose only
//   recent target is the depth buffer while a colour target is rendered for the first time (item icon captures).
// fullscreen (2, default): as any, and full-screen draws into such passes are skipped instead of waiting from their
//   budget. A full-screen pass whose stage libraries are cold in the driver cache took 86 ms on average (up to 194 ms)
//   in a fight on an RX 9070: three frames in a row each spent the 50 ms budget, and some of the draws were skipped
//   after all. Skipping costs the pass for the frames until the pipeline is ready.
static int pipe_skip_mode(void) {
    static int mode = -1;
    if (mode < 0) {
        const char *e = cfg_value("REKARINA_PIPE_SKIP");
        mode = !strcmp(e, "strict") || !strcmp(e, "0") ? 0 : !strcmp(e, "fullscreen") || !strcmp(e, "2") ? 2 : 1;
        static const char *const what[3] = {"only draws into per-frame passes (REKARINA_PIPE_SKIP=strict)",
                                            "draws into passes with a target the previous frame rendered",
                                            "those and full-screen draws (REKARINA_PIPE_SKIP=fullscreen)"};
        rt_log("vk_exec: draws skipped while their pipeline builds: %s", what[mode]);
    }
    return mode;
}

// The previous draw's shaders, kept while its program, bound pipeline state, the vertex and fragment stages' first 32
// texture and image handles and every slot's resolution (vk_texture_slots_gen, read unlocked: a registration racing
// with it is ordered after this draw, as answers_for's own check would order it) stay the same: answers_for reads
// nothing else, so shader_for would return the same shaders. About 65% of field draws repeat them
// (REKARINA_BIND_STATS). REKARINA_SHADER_MEMO=0 turns it off; =check looks the shaders up on every hit too, and every slot's
// texture type in answers_for, and stops on a difference.
// tex_serial (bumped by every texture and image bind) equal to the key's means the handles were not rebound since
// they were compared, so the 1 KiB compare is skipped; a rebind to the same handles still matches by the compare.
typedef struct {
    const prog_t *prog;
    uint64_t serial;
    uint32_t gen, tex_serial;
    uint64_t tex[2][32], img[2][32];
    VkPipeState pipe;
} MemoKey;
static _Thread_local struct { int on, valid, has_fs; MemoKey k; const GfxShader *vs, *fs; } SM = {-1};

static void memo_key(const VkExec *ex, uint32_t gen, MemoKey *k) {
    k->prog = ex->prog, k->serial = ex->prog->serial, k->gen = gen, k->tex_serial = ex->tex_serial;
    memcpy(k->tex[0], ex->tex[NVN_STAGE_VS], sizeof k->tex[0]), memcpy(k->tex[1], ex->tex[NVN_STAGE_FS], sizeof k->tex[1]);
    memcpy(k->img[0], ex->img[NVN_STAGE_VS], sizeof k->img[0]), memcpy(k->img[1], ex->img[NVN_STAGE_FS], sizeof k->img[1]);
    memcpy(&k->pipe, &ex->pipe, sizeof k->pipe);
}

static int memo_match(const VkExec *ex, uint32_t gen, MemoKey *k) {
    if (k->prog != ex->prog || k->serial != ex->prog->serial || k->gen != gen || rk_neq(&k->pipe, &ex->pipe, sizeof k->pipe))
        return 0;
    if (k->tex_serial == ex->tex_serial) return 1;
    if (rk_neq(k->tex[0], ex->tex[NVN_STAGE_VS], sizeof k->tex[0]) || rk_neq(k->tex[1], ex->tex[NVN_STAGE_FS], sizeof k->tex[1]) ||
        rk_neq(k->img[0], ex->img[NVN_STAGE_VS], sizeof k->img[0]) || rk_neq(k->img[1], ex->img[NVN_STAGE_FS], sizeof k->img[1]))
        return 0;
    k->tex_serial = ex->tex_serial;
    return 1;
}

static int shader_memo_on(void) {
    if (SM.on < 0) {
        const char *e = cfg_value("REKARINA_SHADER_MEMO");
        SM.on = !strcmp(e, "check") ? 2 : strcmp(e, "0") != 0;
    }
    return SM.on;
}

static _Thread_local struct { int on, valid; VkPipeState s; const VkPipeInfo *info; } PM = {-1};

static int pipe_memo_on(void) {
    if (PM.on < 0) PM.on = cfg_bool("REKARINA_PIPE_MEMO");
    return PM.on;
}

// ---- draw kits (REKARINA_DRAW_KITS: 1 on, 0 off, ab by turns, check: every kit is compared with the lookups)
// What a draw's program and pipeline state decide, whatever data it draws with: its translated shaders, its pipeline and
// the texture kinds the shaders were translated for, in one record beside the program (prog_t.ext). 70 to 87 % of the
// field's and the Market's draws come with a program, state and arguments of the last four frames (2026-12-24), but
// seldom with those of the draw before them, which is all the memos above keep: the others went through six tables
// (the program's stages, the slots its shaders ask about, the shader table for each stage, the pipeline key and its table
// under the pipelines' lock), most of them kept per recording thread, so a draw that another thread recorded a
// frame ago met cold ones. That was 4 % of the whole process's cycles on a handheld's path.
// A kit is written once and read by every thread without a lock; only info[], a pipeline per feedback layout, is filled
// in later. It names shaders and pipeline records that stay for the run. Kits go, and the notes of a program that the
// game let go, only between submissions, when no thread records (vk_exec_draw_kits_service).
// A program has a few: one for each kind of pass it is drawn in. They were told apart by comparing the state, 200 bytes at
// the far end of each kit, one after the other down the list: the first use of the processor's time inside prepare_draw, 1.8 %
// of the whole process's cycles on the stand-in for a Steam Deck (2.0.12-rc.50's profile). Now each has the hash of all that in its first
// cache line, beside the shaders and the pipelines (64 bits of a good mix stand for the state itself), and the program's note points at
// the ones found last (prog_ext.at, by five bits of the hash: 32 places; four places still collided for programs with
// several kits and sent the draw down the whole list, the hottest point of prepare_draw in the handheld's profile),
// so the usual draw reads two lines of its kit and no other kit.
#define KIT_TYPES 14
// The part of the queue's state that decides the shaders or the pipeline, unused entries zero (kit_state): the rest is
// dynamic state, set for each draw whatever the kit.
typedef struct {
    int32_t color_fmt[8], depth_fmt;
    uint8_t samples, clamp, discard, a2c, mode, blend_en, logic_op, n_color;
    uint32_t wmask;
    uint64_t blend[8];
    uint8_t vfmt[16];                    // attribute formats
    uint32_t vattr[16], rate;            // without dynamic vertex input: the attributes whole, the streams that step by instance
} KitState;
typedef struct DrawKit {
    struct DrawKit *next;                // the program's next one; set before this one is seen
    uint64_t hash;                       // kit_hash of the state and the draw's arguments
    const GfxShader *vs, *fs;            // fs NULL: a program without a fragment stage
    const VkPipeInfo *info[4];           // by VkPipeState.feedback; NULL until a draw has looked it up
    // the second cache line
    uint32_t seen;                       // vk_pipe_sec at its last draw
    uint8_t prim, restart, noclamp, ntypes;
    struct { uint8_t st, slot, tt, it, ifmt; } ty[KIT_TYPES];   // stage, c2 slot: texture kind, image kind and format there
    prog_ext *of;                        // NULL: its program went
    KitState s;                          // for the check and the log alone
} DrawKit;
_Static_assert(offsetof(DrawKit, seen) == 64, "what every draw reads of a kit is its first two cache lines");
static struct {
    PlatMutex lock;                      // adding, and the lists below
    DrawKit **all;
    uint32_t n, cap, dead;
    prog_ext *gone;                      // let go by the game, the newest first
    uint64_t subs;                       // submissions begun
    uint32_t trimmed;                    // vk_pipe_sec of the last trim
    int on;
    uint64_t added, freed, many;         // many: more texture kinds than a kit holds
} KT = {.lock = PLAT_MUTEX_INIT, .on = -1};
static _Thread_local struct { uint64_t hit, miss, other; } KS;
#define KIT_MAX 12288u                   // about 9 MB

static int kits_on(void) {   // 0 off, 1 on, 2 check
    if (KT.on < 0) {
        const char *e = cfg_get("REKARINA_DRAW_KITS");
        KT.on = e && !strcmp(e, "check") ? 3 : rt_knob("DRAW_KITS", "1");
        if (e && *e) rt_log("vk_exec: draw kits %s (REKARINA_DRAW_KITS)", KT.on == 3 ? "checked" : KT.on == 2 ? "by turns" : KT.on ? "on" : "off");
    }
    return KT.on == 3 ? 2 : RT_KNOB_ON(KT.on);
}

void vk_prog_ext_retire(prog_ext *x) {
    plat_mutex_lock(&KT.lock);
    x->retired = KT.subs, x->next = KT.gone, KT.gone = x;
    plat_mutex_unlock(&KT.lock);
}

static int kit_static(void) {   // VK_STATIC_*
    static int st = -1;
    if (st < 0) st = (int)vk_pipeline_static_state();
    return st;
}

static inline __attribute__((always_inline)) uint64_t kit_mix(uint64_t h, uint64_t v) {
    h = (h ^ v) * 0x9E3779B97F4A7C15ull;
    return h ^ h >> 29;
}

// What kit_state keeps of the state, with the draw's arguments, as 64 bits: every word of a KitState that is not zero for
// each of them. Straight from the queue's state: a KitState put together first is read back wider than it was written, and the
// processor waits for its own stores.
static uint64_t kit_hash(const VkPipeState *s, int prim, int restart, int noclamp) {
    const int st = kit_static();
    uint32_t n = 8;
    while (n && !s->color_fmt[n - 1]) n--;
    const uint32_t on = s->color.blend_en & ((1u << n) - 1);
    uint64_t v, h = kit_mix(0x243F6A8885A308D3ull, (uint64_t)(uint8_t)prim | (uint64_t)(restart != 0) << 8 | (uint64_t)(uint8_t)noclamp << 16 |
                                                   (uint64_t)n << 24 | (uint64_t)(uint32_t)s->depth_fmt << 32);
    for (uint32_t i = 0; i < n; i += 2) memcpy(&v, &s->color_fmt[i], 8), h = kit_mix(h, v);
    h = kit_mix(h, (uint64_t)s->samples | (uint64_t)s->raster_discard << 8 | (uint64_t)(uint8_t)(st & VK_STATIC_CLAMP ? s->depth_clamp : 0) << 16 |
                   (uint64_t)(uint8_t)(st & VK_STATIC_A2C ? s->ms.a2c : 0) << 24 | (uint64_t)(uint8_t)(st & VK_STATIC_POLY ? s->poly.mode : 0) << 32 |
                   (uint64_t)(uint8_t)s->color.logic_op << 40 | (uint64_t)on << 48);
    if (st & VK_STATIC_WMASK) h = kit_mix(h, s->chmask.mask);
    for (uint32_t m = on; m; m &= m - 1) memcpy(&v, &s->blend[__builtin_ctz(m)], 8), h = kit_mix(h, v);
    typedef uint8_t bytes64 __attribute__((vector_size(64)));
    bytes64 a;
    memcpy(&a, s->vattr, 64);   // the formats, the low byte of each word (va_st)
    const __typeof__(__builtin_shufflevector(a, a, 0, 4, 8, 12, 16, 20, 24, 28)) lo = __builtin_shufflevector(a, a, 0, 4, 8, 12, 16, 20, 24, 28),
                                                                                hi = __builtin_shufflevector(a, a, 32, 36, 40, 44, 48, 52, 56, 60);
    memcpy(&v, &lo, 8), h = kit_mix(h, v);
    memcpy(&v, &hi, 8), h = kit_mix(h, v);
    if (st & VK_STATIC_VTX) {
        uint32_t rate = 0;
        for (int i = 0; i < 16; i += 2) memcpy(&v, &s->vattr[i], 8), h = kit_mix(h, v);
        for (int i = 0; i < 16; i++) rate |= (uint32_t)(s->vstream[i].divisor != 0) << i;
        h = kit_mix(h, rate);
    }
    return h ^ h >> 32;
}

static void kit_state(const VkPipeState *s, KitState *k) {
    const int st = kit_static();
    memset(k, 0, sizeof *k);
    memcpy(k->color_fmt, s->color_fmt, sizeof k->color_fmt);
    k->depth_fmt = s->depth_fmt, k->samples = s->samples, k->discard = s->raster_discard;
    if (st & VK_STATIC_CLAMP) k->clamp = s->depth_clamp;
    if (st & VK_STATIC_A2C) k->a2c = s->ms.a2c;
    if (st & VK_STATIC_POLY) k->mode = s->poly.mode;
    if (st & VK_STATIC_WMASK) k->wmask = s->chmask.mask;
    k->logic_op = s->color.logic_op;
    for (int i = 0; i < 8; i++)
        if (s->color_fmt[i]) k->n_color = (uint8_t)(i + 1);
    k->blend_en = (uint8_t)(s->color.blend_en & ((1u << k->n_color) - 1));
    for (uint32_t m = k->blend_en; m; m &= m - 1) memcpy(&k->blend[__builtin_ctz(m)], &s->blend[__builtin_ctz(m)], sizeof k->blend[0]);
    for (int i = 0; i < 16; i++) k->vfmt[i] = (uint8_t)((const va_st *)&s->vattr[i])->fmt;
    if (st & VK_STATIC_VTX) {
        memcpy(k->vattr, s->vattr, sizeof k->vattr);
        for (int i = 0; i < 16; i++) k->rate |= (uint32_t)(s->vstream[i].divisor != 0) << i;
    }
}

// The kinds of the textures bound now are the ones the kit's shaders were translated for.
static int kit_types(VkExec *ex, const DrawKit *k, uint32_t gen) {
    for (int i = 0; i < k->ntypes; i++) {
        int st = k->ty[i].st, slot = k->ty[i].slot;
        typeof(AC[0]) *c = &AC[st];
        uint64_t h = ex->tex[st][slot], hi = ex->img[st][slot];
        if (c->tex[slot] != h || !c->ttok[slot] || !slot_still(&c->tgen[slot], c->ttok[slot], h, gen) || c->img[slot] != hi ||
            !c->itok[slot] || !slot_still(&c->igen[slot], c->itok[slot], hi, gen)) {
            GfxShaderAnswers a;
            answers_for(ex, st, NULL, 1u << slot, &a);   // looks this slot up into AC
        }
        if (c->tt[slot] != k->ty[i].tt || c->it[slot] != k->ty[i].it) return 0;
#ifdef GAME_NS2
        if (c->ifmt[slot] != k->ty[i].ifmt) return 0;
#endif
    }
    return 1;
}

static DrawKit *kit_find(VkExec *ex, int prim, int restart, int noclamp, uint32_t gen) {
    prog_ext *x = ex->prog->ext;
    if (!x || !__atomic_load_n(&x->kits, __ATOMIC_ACQUIRE)) return NULL;
    const uint64_t h = kit_hash(&ex->pipe, prim, restart, noclamp);
    DrawKit **at = &x->at[h >> 59], *was = __atomic_load_n(at, __ATOMIC_ACQUIRE), *k = was;
    if (__builtin_expect(!k || k->hash != h || !kit_types(ex, k, gen), 0)) {
        for (k = __atomic_load_n(&x->kits, __ATOMIC_ACQUIRE); k; k = k->next)
            if (k->hash == h && k != was && kit_types(ex, k, gen)) break;
        if (!k) return NULL;
        // (two kits of one state differ in the kinds of their textures alone: the first found keeps the place, or the threads
        // that draw with both would hand the line to each other)
        if (!was || was->hash != h) __atomic_store_n(at, k, __ATOMIC_RELEASE);
    }
    if (__builtin_expect(kits_on() == 2, 0)) {
        KitState s;
        kit_state(&ex->pipe, &s);
        if (k->prim != prim || k->restart != (restart != 0) || k->noclamp != noclamp || rk_neq(&k->s, &s, sizeof s))
            rt_fatal("vk_exec: draw kit of program %llu: another state has its hash %#llx", (unsigned long long)ex->prog->serial, (unsigned long long)h);
    }
    uint32_t t = __atomic_load_n(&vk_pipe_sec, __ATOMIC_RELAXED);
    if (__atomic_load_n(&k->seen, __ATOMIC_RELAXED) != t) __atomic_store_n(&k->seen, t, __ATOMIC_RELAXED);
    return k;
}

// A draw whose shaders and pipeline were just looked up (the kinds are still in AC, which only this thread writes).
static void kit_add(VkExec *ex, int prim, int restart, int noclamp, const GfxShader *vs, const GfxShader *fs, int fb, const VkPipeInfo *info) {
    prog_ext *x = ex->prog->ext;
    if (!x || KT.n >= KIT_MAX * 2) return;
    DrawKit *k = calloc(1, sizeof *k);
    if (!k) return;
    static const int stages[2] = {NVN_STAGE_VS, NVN_STAGE_FS};
    for (int j = 0; j < 2; j++) {
        if (j && !fs) break;
        for (uint32_t m = gfx_shader_slot_mask(j ? fs : vs); m; m &= m - 1) {
            int st = stages[j], slot = __builtin_ctz(m);
            if (k->ntypes == KIT_TYPES) {
                free(k);
                __atomic_add_fetch(&KT.many, 1, __ATOMIC_RELAXED);
                return;
            }
            k->ty[k->ntypes].st = (uint8_t)st, k->ty[k->ntypes].slot = (uint8_t)slot;
            k->ty[k->ntypes].tt = AC[st].tt[slot], k->ty[k->ntypes].it = AC[st].it[slot];
#ifdef GAME_NS2
            k->ty[k->ntypes].ifmt = AC[st].ifmt[slot];
#endif
            k->ntypes++;
        }
    }
    k->of = x, k->vs = vs, k->fs = fs, k->info[fb] = info;
    k->prim = (uint8_t)prim, k->restart = restart != 0, k->noclamp = (uint8_t)noclamp;
    k->seen = __atomic_load_n(&vk_pipe_sec, __ATOMIC_RELAXED);
    kit_state(&ex->pipe, &k->s);
    k->hash = kit_hash(&ex->pipe, prim, restart, noclamp);
    if (kits_on() == 2 && x->kits) {   // what keeps a program's kits apart, for a program with many
        static uint64_t told, by[8];
        const DrawKit *o = x->kits;
        uint32_t n = 0;
        for (const DrawKit *q = o; q; q = q->next) n++;
        const int d[8] = {k->prim != o->prim || k->restart != o->restart || k->noclamp != o->noclamp,
                          rk_neq(k->ty, o->ty, sizeof k->ty), rk_neq(k->s.color_fmt, o->s.color_fmt, 36),
                          k->s.blend_en != o->s.blend_en || rk_neq(k->s.blend, o->s.blend, sizeof k->s.blend),
                          rk_neq(k->s.vfmt, o->s.vfmt, sizeof k->s.vfmt), rk_neq(k->s.vattr, o->s.vattr, sizeof k->s.vattr) || k->s.rate != o->s.rate,
                          k->s.samples != o->s.samples || k->s.discard != o->s.discard || k->s.clamp != o->s.clamp, k->vs != o->vs || k->fs != o->fs};
        for (int i = 0; i < 8; i++) by[i] += d[i];
        if (n >= 8 && told++ % 64 == 0)
            rt_log("vk_exec: draw kits: program %llu has %u; new ones differ from the last by the draw %llu, texture kinds %llu, "
                   "targets %llu, blending %llu, attribute formats %llu, attributes %llu, samples %llu, shaders %llu times",
                   (unsigned long long)ex->prog->serial, n, (unsigned long long)by[0], (unsigned long long)by[1], (unsigned long long)by[2],
                   (unsigned long long)by[3], (unsigned long long)by[4], (unsigned long long)by[5], (unsigned long long)by[6],
                   (unsigned long long)by[7]);
    }
    plat_mutex_lock(&KT.lock);
    if (KT.n == KT.cap) {
        uint32_t cap = KT.cap ? KT.cap * 2 : 1024;
        DrawKit **a = realloc(KT.all, cap * sizeof *a);
        if (!a) {
            plat_mutex_unlock(&KT.lock);
            free(k);
            return;
        }
        KT.all = a, KT.cap = cap;
    }
    KT.all[KT.n++] = k, KT.added++;
    k->next = x->kits;
    __atomic_store_n(&x->kits, k, __ATOMIC_RELEASE);
    plat_mutex_unlock(&KT.lock);
}

// Between submissions, no thread recording (vk_exec.c vk_exec_record): the notes of programs let go three submissions ago
// or earlier are freed, and with more than KIT_MAX kits the ones no draw took for a minute.
void vk_exec_draw_kits_service(void) {
    uint64_t subs = __atomic_add_fetch(&KT.subs, 1, __ATOMIC_RELAXED);
    uint32_t sec = __atomic_load_n(&vk_pipe_sec, __ATOMIC_RELAXED);
    if (!__atomic_load_n(&KT.gone, __ATOMIC_RELAXED) && KT.n < KIT_MAX) return;
    plat_mutex_lock(&KT.lock);
    prog_ext **at = &KT.gone;
    while (*at && (*at)->retired + 3 > subs) at = &(*at)->next;
    prog_ext *x = *at;
    *at = NULL;
    while (x) {
        for (DrawKit *k = x->kits; k; k = k->next) k->of = NULL, KT.dead++;
        prog_ext *n = x->next;
        free(x);
        x = n;
    }
    int full = KT.n >= KIT_MAX && sec >= KT.trimmed + 10;
    if (KT.dead >= 512 || full) {
        if (full) KT.trimmed = sec;
        uint32_t n = 0;
        for (uint32_t i = 0; i < KT.n; i++) {
            DrawKit *k = KT.all[i];
            if (k->of && !(full && sec > k->seen + 60)) {
                KT.all[n++] = k;
                continue;
            }
            if (k->of) {
                DrawKit **p = &k->of->kits;
                while (*p != k) p = &(*p)->next;
                *p = k->next;
                for (int j = 0; j < 4; j++)
                    if (k->of->at[j] == k) k->of->at[j] = NULL;
            }
            free(k);
            KT.freed++;
        }
        KT.n = n, KT.dead = 0;
    }
    plat_mutex_unlock(&KT.lock);
}

static void kits_note(int hit) {   // a line at every 1,000,000th draw of a thread, the first at 100,000
    if (hit) KS.hit++;
    else KS.miss++;
    uint64_t n = KS.hit + KS.miss;
    if (n == 100000 || n % 1000000 == 0)
        rt_log("vk_exec: draw kits: %.1f %% of this thread's %llu draws took one; %u kits of %llu made, %llu draws ask about too "
               "many textures", 100.0 * (double)KS.hit / (double)n, (unsigned long long)n, KT.n, (unsigned long long)KT.added,
               (unsigned long long)KT.many);
}

// REKARINA_SECTIONS, log only: whether an 8-entry table of recent picks would have turned a memo miss into a hit.
static _Thread_local uint64_t sim_shader[8], sim_pipe[8];
static uint64_t sim_mix(uint64_t h, const void *p, size_t n) {
    const uint64_t *w = p;
    for (size_t i = 0; i < n / 8; i++) h = (h ^ w[i]) * 0x9E3779B97F4A7C15ull;
    return h | 1;
}
static void sim_mix_hit(int kind, uint64_t *t, uint64_t key) {
    int i;
    for (i = 0; i < 8 && t[i] != key; i++) {}
    if (i < 8) sec_count(kind, 1);
    else i = 7;
    memmove(t + 1, t, sizeof *t * (size_t)i);
    t[0] = key;
}

// Pass, shaders, pipeline, fixed state and resources for a draw. 0: the draw is skipped.
#ifdef GAME_NS2
static int stages_has(VkExec *ex, int st);
static int prepare_stages(VkExec *ex, int mesh, int prim, int restart);
static _Thread_local VkPipeInfo *mesh_info;   // the pipeline of the mesh draw being prepared (prepare_stages)

// DEBUG-SHADOWCLAMP: REKARINA_SHADOW_CLAMP=auto|shader|0|1: how a draw into the sun's cascade array (a D16 depth target
// that is one layer of an image of several, no colour target beside it) gets the depth clamp the game asks for.
// 1: from the device (depthClampEnable), as every other draw. 0: no clamp at all (a test: what lies in front of a
// cascade's near plane is clipped and its shadow lost). shader: without the device's clamp, the draw's last stage
// before the rasterizer holding the depth at the near plane itself (gfx_shader.c gfx_shader_near_twin, where what
// that keeps and changes is listed). auto, the default: 0 on AMD's Windows driver for RDNA 3 and 4 (its LLPC
// branch: vk_caps.amd_prop without amd_sc), 1 everywhere else.
// Why: on an RX 7900 XTX the cascade layers 1 and 2 (the two with a perspective warp; layer 0 is orthographic and
// right) come out all 0 in a fifth to a third of the frames, so their shadows blink; RDNA 2 and NVIDIA draw them. Its
// owner's runs: his own Vulkan layer forcing the clamp off for these draws, and 2.0.0-rc.2 with REKARINA_SHADOW_CLAMP=0:
// every layer filled, no flicker; rc.2 with REKARINA_DEPTH_NDC=shader (the 0..w clip space, the clamp kept): flicker
// as before; the emulated mesh path: flicker; steady mesh counts. So the fault goes with the device's clamp (the
// near and far clip off) on that hardware, in either clip space, and the draws must not use it there. With the
// clamp simply off the field's nearest cascade loses the casters in front of its near plane (the RTX 5070,
// 2026-11-24: the share of its texels at depth 0 falls from 35.4 to 0.2 %), so 2.0.0-rc.3 had the shader hold them
// instead there. His run of rc.3 (2026-11-25): the hold gives his card the SAME broken cascades as the device's clamp
// (no sun at whole places, the drawbridge's flicker worse), where no clamp at all gives the right picture at all nine
// of his places. So it is not the clamp state: something among the geometry that lands on the near plane breaks the
// two warped cascades when it is drawn, by either means. Until that part is told apart (REKARINA_SHADOW_HOLD,
// gfx_shader.c near_hold_k: a guard on the hold, for his next run) the default there is no clamp: the picture he
// called right, at the price of the casters in front of a cascade's near plane.
// Returns 0: the draw keeps the game's state; 1: clamp off; 2: clamp off with the near twin where it can be made.
static int shadow_clamp_mode(const VkExec *ex) {
    static int mode = -1;
    if (mode < 0) {
        const char *e = cfg_env("REKARINA_SHADOW_CLAMP");
        mode = e && !strcmp(e, "shader") ? 2 : e && *e == '0' ? 1 : e && *e == '1' ? 0 : hw_pol.shadow_noclamp ? 1 : 0;
    }
    if (!mode || !ex->pipe.depth_clamp) return 0;
    const VkExecTarget *z = &ex->depth;
    if (!z->image || z->format != VK_FORMAT_D16_UNORM || !z->img || z->img->layers < 2) return 0;
    for (int i = 0; i < 8; i++)
        if (ex->color[i].image) return 0;
    static volatile int32_t told;
    if (!__atomic_exchange_n(&told, 1, __ATOMIC_RELAXED)) {
        const char *e = cfg_env("REKARINA_SHADOW_CLAMP");
        rt_log("vk_exec: draws into the sun's cascade array (%ux%u D16, %u layers) go without the device's depth clamp%s "
               "(%s; REKARINA_SHADOW_CLAMP=1: the device's clamp)", z->width, z->height, z->img->layers,
               mode == 2 ? ", their last stage holds the depth at the near plane itself" : ", nothing in its place",
               e && *e && strcmp(e, "auto") ? mode == 2 ? "REKARINA_SHADOW_CLAMP=shader" : "REKARINA_SHADOW_CLAMP=0"
                                            : "AMD's Windows driver for RDNA 3 and 4");
    }
    return mode;
}

// DEBUG-SKIPSH: REKARINA_SKIP_SH=<hash>[,<hash>...]: draws with a shader whose SPIR-V FNV-1a hash (vk_dump.c shader_hash,
// as the dump lists it) is one of these are skipped, to see what they draw.
static int skip_sh(const GfxShader *s) {
    static int n = -1;
    static uint64_t want[16];
    static struct { const GfxShader *s; int hit; } memo[4096];
    static int nm;
    if (n < 0) {
        n = 0;
        const char *e = cfg_get("REKARINA_SKIP_SH");
        while (e && *e && n < 16) {
            want[n++] = strtoull(e, (char **)&e, 16);
            while (*e == ',') e++;
        }
    }
    if (!n || !s) return 0;
    for (int i = 0; i < nm; i++)
        if (memo[i].s == s) return memo[i].hit;
    uint64_t words = 0, h = 0xcbf29ce484222325ull;
    const uint8_t *w = (const uint8_t *)gfx_shader_spirv(s, &words);
    for (uint64_t i = 0; w && i < words * 4; i++) h = (h ^ w[i]) * 0x100000001b3ull;
    int hit = 0;
    for (int i = 0; i < n; i++) hit |= want[i] == h;
    if (nm < 4096) memo[nm].s = s, memo[nm].hit = hit, nm++;
    return hit;
}
#endif
int vk_dbg_cond_unknown, vk_dbg_cond_why;   // DEBUG-SKIPLOG: the last RENDER_COND rendered because its count was not known
static void dbg_skipcount(VkExec *ex, int skipped) {   // DEBUG-SKIPLOG: REKARINA_SKIPLOG=lo-hi, per frame
    static int on = -1;
    static unsigned long long lo, hi, lastf;
    static int nskip, ncond, nall, nunk, ngpu, why[16];
    if (on < 0) { const char *e = cfg_env("REKARINA_SKIPLOG"); on = e && sscanf(e, "%llu-%llu", &lo, &hi) == 2; }
    if (!on) return;
    unsigned long long f = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    if (f != lastf) {
        if (lastf >= lo && lastf <= hi)
            rt_log("SKIPLOG frame %llu draws %d conditional %d skipped %d gpu %d unknown %d why %d %d %d %d %d %d %d %d", lastf, nall, ncond, nskip, ngpu, nunk,
                   why[1], why[2], why[3], why[4], why[10], why[11], why[12], why[13]);
        lastf = f, nskip = ncond = nall = nunk = ngpu = 0;
        memset(why, 0, sizeof why);
    }
    nall++;
#ifdef GAME_NS2
    if (ex->gpu_cond) ngpu++;
    else
#endif
    if (ex->has_render_cond && !skipped && vk_dbg_cond_unknown) nunk++, why[vk_dbg_cond_why & 15]++;
    if (ex->has_render_cond) ncond++;
    if (skipped) nskip++;
}

// DEBUG-READWATCH: REKARINA_READWATCH=<hex storage address>: every draw (vertex and fragment stage) and dispatch that
// binds a texture or storage image whose image lies at that address, one line each (frame, the draw or dispatch, the
// pass's size and first colour target, the stage, the kind, the slot, the image's size and serial, the shader's input
// id), at most 20000 lines: who reads a target the frame has not drawn yet.
static void readwatch(const VkExec *ex, int stage, const GfxShader *sh, const char *what) {
    static int on = -1;
    static uint64_t want;
    static volatile int32_t lines;
    if (on < 0) { const char *e = cfg_get("REKARINA_READWATCH"); on = e && *e; want = on ? strtoull(e, NULL, 16) : 0; }
    if (!on || !sh || lines >= 20000) return;
    for (int kind = GFX_RES_TEX; kind <= GFX_RES_IMG; kind++) {
        const GfxShaderRes *r;
        int n = gfx_shader_resources(sh, kind, &r);
        for (int i = 0; i < n; i++) {
            if (r[i].slot < 0 || r[i].slot >= 32) continue;
            uint64_t h = kind == GFX_RES_IMG ? ex->img[stage][r[i].slot] : ex->tex[stage][r[i].slot];
            int hit = 0;
            const VkTexImage *img = h ? vk_texture_by_id_fast((int)(h & 0xfffff), NULL, NULL, &hit) : NULL;
            if (!img || !hit || img->addr != want) continue;
            const uint8_t *id = gfx_shader_input_id(sh);
            plat_inc32(&lines);
            rt_log("READWATCH %llu %s %llu pass %ux%u c0 %#llx stage %d %s slot %d %ux%u serial %u shader %02x%02x%02x%02x%02x%02x%02x%02x",
                   (unsigned long long)__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED), what,
                   (unsigned long long)vk_exec_frame.draws, ex->pass_w, ex->pass_h,
                   ex->color[0].img ? (unsigned long long)ex->color[0].img->addr : 0ull, stage,
                   kind == GFX_RES_IMG ? "image" : "texture", r[i].slot, img->width, img->height, img->serial, id[0], id[1],
                   id[2], id[3], id[4], id[5], id[6], id[7]);
        }
    }
}

// A draw left out while its shaders translate or its pipeline builds, and the hole it leaves. Over a depth prepass (its
// depth tested, not written, under the prepass's render condition or EQUAL) the skip leaves the object as the prepass
// made it (the white hero). An opaque draw that writes depth into the scene's own pass (a colour and a depth target, an
// eighth or more of the largest such pass so far) is the prepass itself: skipped, the lit draw over it finds no depth
// to match, the object is gone and the far haze shows through it. A GTX 1050 Ti (mesh draws emulated, pipelines built
// in play) showed whole frames of sky and white haze right after arriving at the ranch: 106 such skips in its session,
// none of them held (sunrihui, 2.0.12-rc.11, 2026-12-18); on rc.12 the field still flashed white: the mesh draws (the
// foliage, emulated there) are left out in prepare_stages and mesh_emulate_ while their shaders translate and their
// pipelines build, and none of those skips was looked at. When such a draw blends into no target (an object's lit
// surface, not an effect laid over it), its frame is not shown (vk_arrive.c vk_arrive_hole): a blended draw missing
// for a frame leaves no hole, and a frame held for one would cost a repeated picture for nothing seen.
// Returns whether the skip leaves a hole (prepare_draw notes its pipeline for the next start).
static int skip_hole(VkExec *ex, const VkPipeState *s) {
    // the pass's size and targets: a mesh draw is left out before its pass begins. A draw stretch's chunk thread does
    // not resolve them (its views and target records are the replay thread's): it keeps the pass it was given.
    if (!ex->in_pass && !vk_par_worker) vk_exec_rt_resolve(ex);
    const uint64_t scene = __atomic_load_n(&vk_exec_scene_area, __ATOMIC_RELAXED);
    const int prepass = s->ds.dt && s->ds.dw && !s->color.blend_en && ex->pass_ncolor && ex->pass_depth && scene &&
                        (uint64_t)ex->pass_w * ex->pass_h * 8 >= scene;
    if (!((s->ds.dt && !s->ds.dw && (ex->has_render_cond || s->ds.df == NVN_DEPTH_FUNC_EQUAL)) || prepass)) return 0;
    void vk_arrive_hole(uint64_t frame);
    if (!s->color.blend_en) vk_arrive_hole(__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) + 1);
    return 1;
}

static int prepare_draw(VkExec *ex, int prim, int32_t count, int restart) {
    dbg_skipcount(ex, ex->render_disabled);
    if (ex->render_disabled) {   // DEBUG-DRAWDBG
        void vk_oqlog_skip(VkExec *ex);
        vk_oqlog_skip(ex);   // DEBUG-OQLOG
        {   // DEBUG-DRAWLIST: the draws a condition skipped, with their c4 and the condition's address and kind
            static int on = -1;
            static uint64_t fr0;
            if (on < 0) { const char *e = cfg_get("REKARINA_DRAWLIST"); on = e && *e; fr0 = on ? strtoull(e, NULL, 0) : 0; }
            if (on && __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) == fr0)
                rt_log("DRAWSKIP pass %u c4 %#llx df %d count %d cond %d addr %#llx mode %d zero %d prog %llu", ex->pass_serial,
                       (unsigned long long)ex->ubo[NVN_STAGE_VS][1].addr, (int)ex->pipe.ds.df, count, ex->has_render_cond,
                       (unsigned long long)ex->render_cond.addr, (int)ex->render_cond.mode, ex->dbg_zero,
                       (unsigned long long)(ex->prog ? ex->prog->serial : 0));
        }
        int vk_dump_active_dbg(void);
        if (vk_dump_armed && cfg_env("REKARINA_DRAWDBG") && vk_dump_active_dbg()) {
            uint64_t a = ex->render_cond.addr, x = 0, y = 0;
            VkMemSpan sp;
            if (ex->has_render_cond && vk_mem_resolve(a, 24, &sp) && !sp.alloc) memcpy(&x, (void *)(uintptr_t)a, 8), memcpy(&y, (void *)(uintptr_t)(a + 16), 8);
            rt_log("DRAWDBG SKIP frame %llu depth %#llx cond %d addr %#llx mode %d x %llu y %llu", (unsigned long long)__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED), ex->depth.img ? (unsigned long long)ex->depth.img->addr : 0ull,
                   ex->has_render_cond, (unsigned long long)a, (int)ex->render_cond.mode, (unsigned long long)x, (unsigned long long)y);
        }
        return 0;
    }
    const int kits = ex->prog && ex->prog->ext ? kits_on() : 0;
#ifdef GAME_NS2
    // (a program with a kit has no geometry stage)
    if (!(kits && __atomic_load_n(&ex->prog->ext->kits, __ATOMIC_RELAXED)) && stages_has(ex, NVN_STAGE_GS))
        return prepare_stages(ex, 0, prim, restart);
#endif
    cb_res(ex);
    dummies_init();
    if (ex->pass_noatt) {   // no attachment: the pass covers this draw's viewport or scissor, reopened when it needs more
        uint32_t w, h;
        vk_exec_noatt_dims(ex, &w, &h);
        if (ex->in_pass && (w > ex->pass_w || h > ex->pass_h)) vk_exec_pass_end(ex);
        if (!ex->in_pass) ex->rt_resolved = 0;
    }
    if (!ex->in_pass) ex->dirty |= VK_EXEC_DIRTY_VIEWPORT | VK_EXEC_DIRTY_SCISSOR;
    vk_exec_pass_begin(ex);
    VkRect2D sc = vk_exec_scissor(ex);
    if (!sc.extent.width || !sc.extent.height) {
        void vk_oqlog_note(const char *what, int a, int b);
        vk_oqlog_note("emptyscissor", (int)ex->pass_w, (int)ex->pass_h);   // DEBUG-OQLOG
        return 0;
    }
    if (!ex->prog) return vk_exec_oq_draw_lost(ex), warn_once(W_PROGRAM, "a draw without a bound program is skipped"), 0;
    int has_vs, has_fs, vs_wait = 0, fs_wait = 0, memo = shader_memo_on();
    const GfxShader *vs, *fs;
    uint32_t gen = memo || kits ? vk_texture_slots_gen() : 0;   // before shader_for, whose lookups may bump it
    // DEBUG-SHADOWCLAMP: a cascade draw without the device's clamp takes the twin that holds the depth at the near plane
    const int scm = shadow_clamp_mode(ex);
    const int kit_ok = kits && scm != 2 && !gfx_mesh_ndc_shader();
    DrawKit *kit = kit_ok ? kit_find(ex, prim, restart, scm, gen) : NULL;
    if (kits) kits_note(kit != NULL);
    if (kit) {
        vs = kit->vs, fs = kit->fs, has_vs = 1, has_fs = fs != NULL;
        if (kits == 2) {
            int hv, hf, wv, wf;
            const GfxShader *v2 = shader_for(ex, NVN_STAGE_VS, &hv, &wv, 0), *f2 = shader_for(ex, NVN_STAGE_FS, &hf, &wf, 0);
            if ((v2 != vs || f2 != fs || hf != has_fs || wv || wf) && gen == vk_texture_slots_gen())
                rt_fatal("vk_exec: draw kit of program %llu: other shaders than the lookup's (vertex %s, fragment %s, waits %d %d)",
                         (unsigned long long)ex->prog->serial, v2 == vs ? "same" : "other", f2 == fs ? "same" : "other", wv, wf);
        }
    } else if (kit_ok) {
        vs = shader_for(ex, NVN_STAGE_VS, &has_vs, &vs_wait, 0);
        fs = shader_for(ex, NVN_STAGE_FS, &has_fs, &fs_wait, 0);
    } else if (memo && SM.valid && memo_match(ex, gen, &SM.k)) {
        vs = SM.vs, fs = SM.fs, has_vs = 1, has_fs = SM.has_fs;
        if (memo == 2) {
            int hv, hf, wv, wf;
            const GfxShader *v2 = shader_for(ex, NVN_STAGE_VS, &hv, &wv, 0), *f2 = shader_for(ex, NVN_STAGE_FS, &hf, &wf, 0);
            if (v2 != vs || f2 != fs || hf != has_fs || wv || wf)
                rt_fatal("vk_exec: shader memo of program %llu differs from the lookup", (unsigned long long)ex->prog->serial);
        }
    } else {
        SM.valid = 0;
        uint64_t sec1 = sec_begin();
        vs = shader_for(ex, NVN_STAGE_VS, &has_vs, &vs_wait, 0);
        fs = shader_for(ex, NVN_STAGE_FS, &has_fs, &fs_wait, 0);
        if (sec1) {
            sec_end(SEC_SHADER_MISS, sec1);
            uint64_t h = ex->prog->serial + ((uint64_t)gen << 32) + ((uint64_t)ex->tex_serial << 17);   // the key, not ex->tex's 6 KiB: 340 misses a frame
            sim_mix_hit(SEC_SIM8_SHADER, sim_shader, sim_mix(h, &ex->pipe, sizeof ex->pipe));
        }
        if (memo && vs && !vs_wait && !fs_wait && (!has_fs || fs))
            memo_key(ex, gen, &SM.k), SM.vs = vs, SM.fs = fs, SM.has_fs = has_fs, SM.valid = 1;
    }
    if (!has_vs) return vk_exec_oq_draw_lost(ex), warn_once(W_NO_VS, "a draw with a program that has no vertex stage is skipped"), 0;
    // A draw into a target the previous frame did not render (or into none) waits for a pending shader or pipeline:
    // one-shot draws (volumes and LUTs generated once, later only sampled) would leave their target empty for the
    // session. A draw into per-frame targets is skipped until they are ready and comes back next frame.
    int oneshot = -1, skip = pipe_skip_mode();   // -1: not looked up
    if (vs_wait || fs_wait) {
        if (!(oneshot = !vk_exec_targets_recent(ex, skip >= 1))) return perf_count(PERF_CNT_SHADER_SKIP), 0;   // skipped until ready
        perf_count(PERF_CNT_ONESHOT_WAIT);
        if (vs_wait) vs = shader_for(ex, NVN_STAGE_VS, &has_vs, NULL, 1);
        if (fs_wait) fs = shader_for(ex, NVN_STAGE_FS, &has_fs, NULL, 1);
    }
    if (!vs || (has_fs && !fs)) return vk_exec_oq_draw_lost(ex), 0;
    if (skip_sh(vs) || skip_sh(fs)) return 0;   // DEBUG-SKIPSH
    {   // DEBUG-VALOG: REKARINA_VALOG=<vs hash>:<frame>: that frame's draws with that vertex shader, their attribute formats
        // and the raw bytes of vertex 0 for each attribute (CPU-visible vertex buffers only), at most 8 draws
        static int on = -1, nl;
        static uint64_t want, fr0;
        static const GfxShader *hs[256];
        static uint64_t hh[256];
        static int nh;
        if (on < 0) {
            const char *e = cfg_get("REKARINA_VALOG");
            char *q = NULL;
            on = e && *e;
            want = on ? strtoull(e, &q, 16) : 0;
            fr0 = q && *q == ':' ? strtoull(q + 1, NULL, 0) : 0;
        }
        if (on && nl < 8 && __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) == fr0) {
            uint64_t h = 0;
            for (int i = 0; i < nh; i++) if (hs[i] == vs) h = hh[i];
            if (!h) {
                uint64_t words = 0;
                const uint8_t *w8 = (const uint8_t *)gfx_shader_spirv(vs, &words);
                h = 0xcbf29ce484222325ull;
                for (uint64_t i = 0; w8 && i < words * 4; i++) h = (h ^ w8[i]) * 0x100000001b3ull;
                if (nh < 256) hs[nh] = vs, hh[nh] = h, nh++;
            }
            if (h == want) {
                nl++;
                for (int a = 0; a < 16; a++) {
                    const va_st *va = (const va_st *)&ex->pipe.vattr[a];
                    if (!va->fmt) continue;
                    const NVNbufferRange *vb = &ex->vbuf[va->stream & 15];
                    uint32_t stride = ex->pipe.vstream[va->stream & 15].stride;
                    char line[512];
                    int o = snprintf(line, sizeof line, "VALOG attr %d fmt %#x offset %u stream %u stride %u vb %#llx+%#llx:", a,
                                     va->fmt, va->offset, va->stream, stride, (unsigned long long)vb->address,
                                     (unsigned long long)vb->size);
                    VkMemSpan sp;
                    if (vb->address && vk_mem_resolve(vb->address, 64, &sp) && !sp.alloc && !nvn_gpu_only(vb->address)) {
                        for (int v = 0; v < 3; v++) {
                            const uint8_t *p8 = (const uint8_t *)(uintptr_t)(vb->address + (uint64_t)v * stride + va->offset);
                            o += snprintf(line + o, sizeof line - (size_t)o, " v%d", v);
                            for (int k = 0; k < 8; k++) o += snprintf(line + o, sizeof line - (size_t)o, " %02x", p8[k]);
                        }
                    } else {
                        o += snprintf(line + o, sizeof line - (size_t)o, " (not CPU-visible)");
                    }
                    rt_log("%s", line);
                }
            }
        }
    }
    if (vk_dlaa_skip_draw(ex, fs)) return 0;   // the game's FXAA off, or its scaling replaced by DLSS (vk_dlaa.c)
    uint32_t fbl = feedback_prepare(ex, fs);
    VkPipeState s = ex->pipe;
    s.vs = vs, s.fs = fs;
    // DEBUG-DEPTHNDC: REKARINA_DEPTH_NDC=shader: the vertex shader, last before the rasterizer here, converts the depth
    // itself where its twin could be made (gfx_shader.c ndc_twin_make): the twin is drawn, without negativeOneToOne
    const GfxShader *ndc = gfx_mesh_ndc_shader() ? gfx_shader_ndc_twin(vs) : NULL;
    const GfxShader *held = scm == 2 ? gfx_shader_near_twin(vs, ndc != NULL) : NULL;
    if (held) s.vs = held;
    else if (ndc) s.vs = ndc;
    if (dc_on > 0) draw_crumb_shaders(ex, 0, s.vs, NULL, s.fs);   // the draw marks' record (vk_exec_op_draw)
    c3_probe(ex, NVN_STAGE_VS, s.vs), c3_probe(ex, NVN_STAGE_FS, s.fs);   // DEBUG-C3PROBE
    if (gfx_shader_debug_mark(fs)) s.chmask.mask = 0xffffffffu, s.color.blend_en = 0;   // DEBUG-UVDEBUG: its colour lands
    {   // DEBUG-DRAWLIST: REKARINA_DRAWLIST=<frame>: every draw of that frame: pass, shader hashes (as the dump), c4, depth state
        static int on = -1;
        static uint64_t fr0;
        if (on < 0) { const char *e = cfg_get("REKARINA_DRAWLIST"); on = e && *e; fr0 = on ? strtoull(e, NULL, 0) : 0; }
        if (on && __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) == fr0) {
            static const GfxShader *hs[1024];
            static uint64_t hh[1024];
            static int nh;
            uint64_t hv[2] = {0, 0};
            const GfxShader *ss[2] = {vs, fs};
            for (int q = 0; q < 2; q++) {
                if (!ss[q]) continue;
                for (int i = 0; i < nh; i++) if (hs[i] == ss[q]) hv[q] = hh[i];
                if (!hv[q]) {
                    uint64_t words = 0;
                    const uint8_t *w8 = (const uint8_t *)gfx_shader_spirv(ss[q], &words);
                    uint64_t h = 0xcbf29ce484222325ull;
                    for (uint64_t i = 0; w8 && i < words * 4; i++) h = (h ^ w8[i]) * 0x100000001b3ull;
                    hv[q] = h;
                    if (nh < 1024) hs[nh] = ss[q], hh[nh] = h, nh++;
                }
            }
            rt_log("DRAW pass %u vs %016llx fs %016llx c4 %#llx c3 %#llx df %d dt %d dw %d prim %d count %d cond %d", ex->pass_serial,
                   (unsigned long long)hv[0], (unsigned long long)hv[1], (unsigned long long)ex->ubo[NVN_STAGE_VS][1].addr,
                   (unsigned long long)ex->ubo[NVN_STAGE_VS][0].addr, (int)s.ds.df, (int)s.ds.dt, (int)s.ds.dw, prim, count,
                   ex->has_render_cond);
        }
    }
    s.feedback = (uint8_t)((fbl & 0xff ? 1 : 0) | (fbl & 0x100 ? 2 : 0));
    s.prim = (uint8_t)prim;
    s.depth_minus_w = (uint8_t)(nvn_depth_minus_w() != 0 && !ndc);   // DEBUG-DEPTHNDC: a twin converts it itself
    if (scm == 1 || held) s.depth_clamp = 0;                         // DEBUG-SHADOWCLAMP
    s.y_flip = 1;
    s.prim_restart = (uint8_t)(restart != 0);
    const VkPipeInfo *info = NULL;
    int pending;
    // A draw of at most 6 vertices over half the render area or more (a full-screen triangle or quad, a tile) waits for
    // its pipeline: skipping it can leave a black tile. The waits share 50 ms per presented frame
    // (REKARINA_PIPE_SKIP=fullscreen skips them instead). A one-shot draw waits without that budget. Every other draw
    // whose pipeline is being built is skipped. REKARINA_PIPE_DRAW_WAIT_MS=<ms> (default 4: vk_pipeline.c
    // vk_pipeline_draw_wait_default) makes such a draw wait for its shader libraries and their link instead, within
    // <ms> a frame shared by them (vk_pipeline.c graphics counts only those waits), and skips it past that. Skipped, an object's depth from the depth prepass can
    // stay while its lit draw is missing for a frame: a player's one-frame bright green hero at his falls into the
    // Market's fountain (a laptop on Linux, 2026-12-05), which did not show on the developer's PC with or without the
    // wait, went with 4. Its price on a cold start into the Market (an empty pipeline cache folder, RTX 5070, 1080p, 120
    // fps cap): with 4, 136 of 244 such draws made their frame for 595 ms of waits, and the 1 % low fell from 46.5 to
    // 42.6 fps.
    static uint64_t wait_frame;
    static uint64_t wait_left_ns;
    static int draw_wait = -1;
    if (draw_wait < 0) {
        const char *e = cfg_get("REKARINA_PIPE_DRAW_WAIT_MS");
        int vk_pipeline_draw_wait_default(void);   // vk_pipeline.c: 4
        draw_wait = e && *e ? atoi(e) : vk_pipeline_draw_wait_default();
        draw_wait = draw_wait < 0 ? 0 : draw_wait > 100 ? 100 : draw_wait;
        rt_log("vk_exec: a scene draw whose pipeline is being built waits for its libraries within %d ms a frame "
               "(REKARINA_PIPE_DRAW_WAIT_MS)", draw_wait);
    }
    uint32_t wait_ms = 0;
    uint64_t t0 = 0;
    if (oneshot > 0) {
        wait_ms = ONESHOT_WAIT_MS;
    } else if (skip < 2 && count <= 6 && (uint64_t)sc.extent.width * sc.extent.height * 2 >= (uint64_t)ex->pass_w * ex->pass_h) {
        uint64_t f = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
        if (f != wait_frame) wait_frame = f, wait_left_ns = 50000000;
        wait_ms = (uint32_t)(wait_left_ns / 1000000);
        if (wait_ms) t0 = kern_now_ns();
    }
    const uint32_t link_wait = !wait_ms && draw_wait ? VK_PIPE_WAIT_LINK | (uint32_t)draw_wait : 0;   // no clock here
    // The previous draw's pipeline while its state repeats (PM, REKARINA_PIPE_MEMO=0 turns it off): the cache key is made
    // from the state alone, and a pipeline once found only changes from its fast link to its optimised build, read
    // from the info the cache entry keeps.
    VkPipeline p;
    const char *why = NULL;
    uint64_t w0 = 0;
    // (an entry whose pipeline went while video memory was short, vk_pipeline_graphics_evict, reads VK_NULL_HANDLE: the
    // lookup has it built again)
    if (kit && (info = __atomic_load_n(&kit->info[s.feedback & 3], __ATOMIC_ACQUIRE)) &&
        (p = __atomic_load_n(&info->pipeline, __ATOMIC_ACQUIRE))) {
        pending = 0;
        vk_pipe_mark(info);
        if (kits == 2) {
            const VkPipeInfo *i2;
            int w2;
            VkPipeline p2 = vk_pipeline_graphics_async(&s, &i2, &w2, 0);
            if (p2 && !w2 && i2 != info)
                rt_fatal("vk_exec: draw kit of program %llu: another pipeline than the lookup's", (unsigned long long)ex->prog->serial);
        }
    } else if (pipe_memo_on() && PM.valid && !rk_neq(&PM.s, &s, sizeof s) && (p = __atomic_load_n(&PM.info->pipeline, __ATOMIC_ACQUIRE))) {
        info = PM.info, pending = 0;
        vk_pipe_mark(info);
    } else {
        w0 = t0 ? t0 : wait_ms ? kern_now_ns() : 0;   // the clock is read only for draws that may wait
        uint64_t sec1 = sec_begin();
        p = vk_pipeline_graphics_async(&s, &info, &pending, wait_ms ? wait_ms : link_wait);
        if (sec1) sec_end(SEC_PIPE_MISS, sec1), sim_mix_hit(SEC_SIM8_PIPE, sim_pipe, sim_mix(1, &s, sizeof s));
        if (t0) {
            uint64_t spent = kern_now_ns() - t0;
            wait_left_ns = spent < wait_left_ns ? wait_left_ns - spent : 0;
        }
        why = oneshot > 0 ? "one-shot, shader" : wait_ms ? "full-screen" : NULL;
        if (pending && oneshot < 0 && !vk_exec_targets_recent(ex, skip >= 1)) {
            perf_count(PERF_CNT_ONESHOT_WAIT);
            why = "one-shot";
            if (!w0) w0 = kern_now_ns();
            p = vk_pipeline_graphics_async(&s, &info, &pending, ONESHOT_WAIT_MS);
        }
        PM.valid = !pending && p && info;
        if (PM.valid) PM.s = s, PM.info = info;
    }
    uint64_t waited = w0 ? kern_now_ns() - w0 : 0;
    static int wait_logs, wait_all = -1;   // DEBUG-ONESHOTLOG: REKARINA_ONESHOT_LOG=1: every such draw, however short its wait
    if (wait_all < 0) wait_all = cfg_env("REKARINA_ONESHOT_LOG") != NULL;
    if (why && (waited >= 2000000 || wait_all) && wait_logs < 200) {
        char tg[512];
        const uint8_t *a = gfx_shader_input_id(s.vs), *z = s.fs ? gfx_shader_input_id(s.fs) : NULL;
        unsigned long long ia = 0, iz = 0;
        for (int i = 0; i < 8; i++) ia = ia << 8 | a[i], iz = iz << 8 | (z ? z[i] : 0);
        wait_logs++;
        vk_exec_targets_describe(ex, tg, sizeof tg);
        rt_log("vk_exec: frame %llu: a draw waited %.1f ms for its pipeline (%s%s): %u vertices, vs %016llx fs %016llx, "
               "pass %ux%u, %s", (unsigned long long)__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) + 1,
               waited / 1e6, why, pending ? ", skipped after all" : "", count, ia, iz, ex->pass_w, ex->pass_h, tg);
    }
    if (pending) {   // a background worker is building it: the draw is skipped until it is ready
        __atomic_add_fetch(&vk_exec_draws_building, 1, __ATOMIC_RELAXED);
        if (skip_hole(ex, &s)) vk_pipeline_note_hole(&s);   // the next start builds that pipeline ahead
        // The first 300 such draws of a run, with their depth state: a skipped draw that tests against a depth prepass
        // without writing (EQUAL, LEQUAL, GEQUAL) leaves the prepass's depth with nothing lit over it, the one-frame white
        // or green hero at a fall into water on a card that builds its pipelines in play (seed by use or none).
        // REKARINA_SKIP_LOG_FROM=<frame>: from that frame on (a field's arrival can use up the 300 first).
        static volatile int32_t skip_logs;
        static int64_t skip_from = -1;
        if (skip_from < 0) { const char *e = cfg_get("REKARINA_SKIP_LOG_FROM"); skip_from = e && *e ? atoll(e) : 0; }
        uint64_t sf = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) + 1;
        if (sf >= (uint64_t)skip_from && __atomic_fetch_add(&skip_logs, 1, __ATOMIC_RELAXED) < 300) {
            const char *vk_pipeline_skip_why(void);
            char tg[512];
            const uint8_t *a = gfx_shader_input_id(s.vs), *z = s.fs ? gfx_shader_input_id(s.fs) : NULL;
            unsigned long long ia = 0, iz = 0;
            for (int i = 0; i < 8; i++) ia = ia << 8 | a[i], iz = iz << 8 | (z ? z[i] : 0);
            vk_exec_targets_describe(ex, tg, sizeof tg);
            rt_log("vk_exec: frame %llu: skipped a draw while its pipeline builds (%s): %u vertices, vs %016llx fs %016llx, "
                   "depth test %d write %d func %d, blend %d, condition %d, pass %ux%u, %s", (unsigned long long)sf,
                   vk_pipeline_skip_why(), count, ia, iz, (int)s.ds.dt, (int)s.ds.dw, (int)s.ds.df, (int)s.color.blend_en,
                   ex->has_render_cond, ex->pass_w, ex->pass_h, tg);
        }
        return vk_exec_oq_draw_lost(ex), 0;
    }
    if (!p || !info) return vk_exec_oq_draw_lost(ex), warn_once(W_PIPELINE, "a graphics pipeline could not be created: draws with it are skipped"), 0;
    if (kit_ok) {   // kept for the next draw like it
        if (!kit && !vs_wait && !fs_wait && s.vs == vs && s.fs == fs) kit_add(ex, prim, restart, scm, vs, fs, s.feedback & 3, info);
        else if (kit && !__atomic_load_n(&kit->info[s.feedback & 3], __ATOMIC_RELAXED))
            __atomic_store_n(&kit->info[s.feedback & 3], info, __ATOMIC_RELEASE);
    }
    bind_pipeline(ex, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
    sun_slope_take(ex, s.fs);
    if (!B.st_valid || rk_neq(&B.st, &s, sizeof s)) {
        uint64_t sec1 = sec_begin();
        vk_pipeline_sun_bias = ex->sun_slope != 0.0f;
        vk_pipeline_set_dynamic(ex->cb, &s);
        vk_pipeline_sun_bias = 0;
        sec_end(SEC_SET_DYN, sec1);
        ex->recorded++;
        B.st = s, B.st_valid = 1;
        if (ex->mark && vk_exec_frame.draws == ex->mark_draws0) ex->mark->first[0] = vs, ex->mark->first[1] = fs;
    }
    if (ex->mark && !ex->mark->count && vk_exec_frame.draws == ex->mark_draws0) {
        // The pass mark's detail (vk.h VkPassMark.tex): the first draw's fragment textures, read without the texture lock
        // (a slot whose resolution is not current is left out). Once a pass.
        VkPassMark *m = ex->mark;
        static int timed = -1;   // DEBUG-MARKDETAIL: with REKARINA_MARK_DETAIL set, what these copies cost
        if (timed < 0) timed = cfg_env("REKARINA_MARK_DETAIL") != NULL;
        uint64_t t0 = timed ? plat_now_ns() : 0;
        m->count = count ? count : -1;
        memset(m->tex, 0, sizeof m->tex);
        const GfxShaderRes *res;
        int nres = s.fs ? gfx_shader_resources(s.fs, GFX_RES_TEX, &res) : 0, k = 0;
        for (int r = 0; r < nres && k < 3; r++) {
            if (res[r].slot < 0 || res[r].slot >= 128) continue;
            uint64_t h = ex->tex[NVN_STAGE_FS][res[r].slot];
            int hit = 0;
            const VkTexImage *img = h ? vk_texture_by_id_fast((int)(h & 0xfffff), NULL, NULL, &hit) : NULL;
            if (img && hit) m->tex[k++] = vk_pass_mark_image(img);
        }
        if (timed) {
            static uint64_t ns, calls;
            ns += plat_now_ns() - t0;
            if (!(++calls & 0x3fff))
                rt_log("MARKDETAIL first-draw copies: %llu so far, %.0f ns each (two clock reads included), frame %llu",
                       (unsigned long long)calls, (double)ns / (double)calls,
                       (unsigned long long)__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED));
        }
    }
    vk_watchin_draw(ex, s.vs, s.fs);   // DEBUG-WATCHIN
    readwatch(ex, NVN_STAGE_VS, s.vs, "draw"), readwatch(ex, NVN_STAGE_FS, s.fs, "draw");   // DEBUG-READWATCH
    {   // DEBUG-DRAWIN: REKARINA_DRAWIN=<from>-<to>: each draw of those frames into a colour target at least 2560 wide:
        // the fragment shader's input id, its textures (slot, storage address, size, layers, image serial) and an FNV
        // hash of each of its uniform blocks as guest memory holds them now (CPU-visible pools only), one line a draw
        static int on = -1;
        static unsigned long long lo, hi;
        if (on < 0) { const char *e = cfg_get("REKARINA_DRAWIN"); on = e && sscanf(e, "%llu-%llu", &lo, &hi) == 2; }
        unsigned long long f = on ? __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) : 0;
        if (on && f >= lo && f <= hi && s.fs && ex->pass_w >= 2560 && ex->color[0].img) {
            char line[2048];
            const uint8_t *fid = gfx_shader_input_id(s.fs);
            int o = snprintf(line, sizeof line, "DRAWIN %llu draw %llu c0 %#llx z %#llx n %u fs %02x%02x%02x%02x%02x%02x%02x%02x tex",
                             f, (unsigned long long)vk_exec_frame.draws, (unsigned long long)ex->color[0].img->addr,
                             ex->depth.img ? (unsigned long long)ex->depth.img->addr : 0ull, (unsigned)count, fid[0], fid[1],
                             fid[2], fid[3], fid[4], fid[5], fid[6], fid[7]);
            const GfxShaderRes *res;
            int nres = gfx_shader_resources(s.fs, GFX_RES_TEX, &res);
            for (int r = 0; r < nres && o < (int)sizeof line - 96; r++) {
                if (res[r].slot < 0 || res[r].slot >= 128) continue;
                uint64_t h = ex->tex[NVN_STAGE_FS][res[r].slot];
                int hit = 0;
                const VkTexImage *img = h ? vk_texture_by_id_fast((int)(h & 0xfffff), NULL, NULL, &hit) : NULL;
                if (img && hit)
                    o += snprintf(line + o, sizeof line - (size_t)o, " %d:%#llx:%ux%ux%u:s%u", res[r].slot,
                                  (unsigned long long)img->addr, img->width, img->height, img->layers, img->serial);
                else
                    o += snprintf(line + o, sizeof line - (size_t)o, " %d:?", res[r].slot);
            }
            o += snprintf(line + o, sizeof line - (size_t)o, " ubo");
            for (int q = 0; q < 18 && o < (int)sizeof line - 48; q++) {
                const p_bind_buf *u = &ex->ubo[NVN_STAGE_FS][q];
                if (!u->addr || !u->size) continue;
                uint64_t hh = 0;
                if (u->addr > 0x10000 && u->addr < 0x8000000000ull) {
                    const uint8_t *p = (const uint8_t *)(uintptr_t)u->addr;
                    uint64_t nb = u->size < 4096 ? u->size : 4096;
                    hh = 1469598103934665603ull;
                    for (uint64_t i = 0; i < nb; i++) hh = (hh ^ p[i]) * 1099511628211ull;
                }
                o += snprintf(line + o, sizeof line - (size_t)o, " %d:%#llx+%llu:%08llx", q, (unsigned long long)u->addr,
                              (unsigned long long)u->size, (unsigned long long)(hh & 0xffffffffull));
            }
            rt_log("%s", line);
        }
    }
    vk_dlaa_draw(ex);
    vk_maskfilter_draw(ex);   // the shadow mask filter's camera (REKARINA_MASK_FILTER, on in OoT)
    vk_dlaa_pjitter(ex, NVN_STAGE_VS);
    vk_dlaa_ubodump(ex, s.vs, NULL, s.fs, 0);
    vk_mvsurvey_draw(ex);
    vk_mvprev_draw(ex);
    record_fixed(ex);
    repeat_stats(ex, info);
    bind_resources(ex, info);
    if (fbl & ex->fb_dirty) feedback_barrier(ex);
    feedback_told(ex, fs, &s);
    feedback_written(ex, &s);
    bind_vertex_buffers(ex);
    if (vk_dump_armed) vk_dump_draw(ex, &s, p, info);
    gl_cur_vs = s.vs;   // DEBUG-GRASSLOG
    if (vk_hdr_track) vk_hdr_draw(ex, info);
    vk_exec_oq_draw(ex);
    {   // DEBUG-OQLOG: a draw under a condition decided by a segment without queries (rendered with REKARINA_PRED_ZERO=0)
        int vk_oqlog_on(void);
        if (ex->has_render_cond && ex->dbg_zero && vk_oqlog_on()) {
            const uint8_t *a = gfx_shader_input_id(s.vs), *z = s.fs ? gfx_shader_input_id(s.fs) : NULL;
            unsigned long long ia = 0, iz = 0;
            for (int i = 0; i < 8; i++) ia = ia << 8 | a[i], iz = iz << 8 | (z ? z[i] : 0);
            rt_log("OQ zerodraw f %llu vs %016llx fs %016llx count %d prim %d pass %ux%u depth %d/%d/%d blend %d",
                   (unsigned long long)__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED), ia, iz, count, prim,
                   ex->pass_w, ex->pass_h, (int)s.ds.dt, (int)s.ds.dw, (int)s.ds.df, (int)s.color.blend_en);
        }
    }
    return 1;
}

// ---- per-object motion
// The camera pass (vk_dlaa.c mv_pass) gives everything the camera's motion, so a character that moves with the camera,
// or on its own, gets the wrong one and DLSS throws its history away there. Each solid scene draw whose position reads
// an object's own uniform blocks (bones c5, place c7, c6; mvobj_draw_ says which are left out and why) is therefore
// drawn a second time (listed during the replay, MQ, and recorded by mv_pass) with its vertex shader's last-frame
// variant (translator patch 0015: the position again from last frame's blocks, bound at slot bank + 15, and last
// frame's camera, written to a spare output) and the fragment shader of vk_mvobj_fs.h, which writes last frame's window
// position minus this frame's. The draw keeps everything else of the original: vertex and index buffers, the other
// uniform blocks, the jittered viewport and the scene depth, tested with the game's own test and its equal case
// (LEQUAL, GEQUAL) without writes, so only the visible surface writes its vector. Last frame's blocks:
// vk_mvprev_find and mo_prev_block; the camera: vk_dlaa_prev_camera. A draw whose variant or pipeline is still
// building, or whose last-frame blocks are not in the snapshot, keeps the camera's motion. REKARINA_DLAA_OBJMV=0 turns it
// off (vk_mvprev.c).
#include "vk_mvobj_fs.h"
static const char MO_FS_RES[] = "{\"key\":\"mvobj\",\"stage\":\"ps\",\"notes\":[],\"cbufs\":[{\"binding\":1,\"slot\":3}],"
                                "\"sbufs\":[],\"textures\":[],\"images\":[]}";
static struct {
    const GfxShader *fs[16];     // per input Location
    int failed;
    uint64_t cand, still, draws, nodata, building, ran, dropped;
    uint64_t ns_check, ns_rec, n_rec, ns_emit, ns_still;
    uint64_t ns_part[3], n_part[3], misses, cyc[3], ncyc, big;   // checks: filter, data and stillness (memo misses), variant and pipeline   // time spent: checks and lookups of every candidate; recording the draws again   // cand: draws whose vertex shader reads c5 or c7
    uint64_t why[5];             // nodata by cause: camera, bones, place, bones copy, place copy
    uint64_t no_out, storage, no_fs;   // variant without the extra output, with storage resources; no fs
    uint64_t other_cam;          // listed draws left out: their camera block is not the scene camera
    uint64_t lk[14][5];          // last-frame lookups per binding index: none, self, side, nearer, refused (another object)
    uint64_t e_draws, e_pipe, e_dyn, e_push, e_pushw, e_sets, e_vb, e_setw, e_setreuse;   // emitted commands (summary)
} MO;

// The motion draws of the frame, kept as a list while the scene replays and recorded into the replay's own command
// buffer by vk_mvobj_execute, through the recorder thread (vk_rec.h) like every other draw: recording them straight
// into a secondary command buffer made the driver's work for each one on the replay thread. What a draw shares with
// the one before it (pipeline, dynamic state, viewport, buffers, descriptors) is recorded once; a push descriptor set
// is pushed again only where a binding changed (pushes update the set in place while its layout stays bound).
typedef struct {
    VkPipeline pipe;
    const VkPipeInfo *info;
    uint32_t st, desc, vb;       // indices into MQ.st, MQ.desc (the draw's packed descriptors) and MQ.vb
    VkDescriptorSet set[2];      // allocated sets; VK_NULL_HANDLE for a pushed one
    VkViewport v;
    VkRect2D sc;
    float bias[3];
    VkBuffer ib;
    VkDeviceSize ib_off;
    VkIndexType it;
    uint32_t count, instances, base_instance;
    int32_t base_vertex;
    uint64_t cam;                // the draw's camera block (c4), this frame's
} MoDraw;
typedef struct { VkBuffer b[17]; VkDeviceSize o[17], sz[17], str[17]; } MoVb;
static struct {
    uint64_t frame, fence;       // the frame and submission the list belongs to
    VkFormat depth_fmt;
    MoDraw *d;
    VkPipeState *st;
    VkDescSlot *desc;
    MoVb *vb;
    int n, cap, nst, cst, nvb, cvb;
    uint32_t ndesc, cdesc;
    NVNbufferRange vin[17];      // the vertex ranges MQ.vb[nvb - 1] was resolved from, under vk_mem_gen vgen
    uint64_t vgen;
    float sup_in[3];             // the support buffer last filled for the list and its inputs
    VkDescriptorBufferInfo sup;
    float par_in[4];             // the fragment shader's parameters last written and their inputs
    VkDescriptorBufferInfo par;
    VkDescriptorSetLayout aset_layout[2];   // the last allocated set per set number, with its descriptors
    VkDescriptorSet aset[2];
    uint32_t aset_n[2];
    VkDescSlot aset_d[2][MAX_DESC];
} MQ;

static void *mo_grow(void *p, int *cap, int need, size_t elem) {
    if (need <= *cap) return p;
    int c = *cap ? *cap : 256;
    while (c < need) c *= 2;
    if (!(p = realloc(p, elem * (size_t)c))) rt_fatal("vk_exec: out of memory");
    *cap = c;
    return p;
}

// The position bank masks of the draws considered (gfx_shader_mvprev_banks), with counts, for the summary.
static struct { uint32_t mask; uint64_t n; int ubo, ssbo, tex; } MM[32];   // ubo, ssbo, tex: the first vertex shader's
static void mo_mask_note(uint32_t banks, const GfxShader *vs) {
    for (int i = 0; i < 32; i++)
        if (MM[i].mask == banks || !MM[i].n) {
            if (!MM[i].n) {
                const GfxShaderRes *r;
                MM[i].ubo = gfx_shader_resources(vs, GFX_RES_UBO, &r), MM[i].ssbo = gfx_shader_resources(vs, GFX_RES_SSBO, &r);
                MM[i].tex = gfx_shader_resources(vs, GFX_RES_TEX, &r);
            }
            MM[i].mask = banks, MM[i].n++;
            return;
        }
}

static void mo_drop(void) {
    if (MQ.n) MO.dropped++;
    MQ.n = MQ.nst = MQ.nvb = 0, MQ.ndesc = 0, MQ.frame = 0;
}

static uint64_t mo_gen = 1;   // the list's snapshot (mo_prev_cached), bumped by mo_begin
static struct { uint32_t mask, chg, n; } MF[16];   // this list's draws per position banks and changed banks
static char fm_last[400];                          // the last executed list's, formatted (vk_mvobj_frame_masks)

// Starts this frame's list (the old one, never executed, is dropped).
static void mo_begin(VkExec *ex, uint64_t frame) {
    mo_drop();
    mo_gen++;
    memset(MF, 0, sizeof MF);
    MQ.frame = frame, MQ.fence = ex->fence, MQ.depth_fmt = ex->depth.format;
    memset(MQ.vin, 0, sizeof MQ.vin);
    MQ.vgen = 0, MQ.sup.buffer = MQ.par.buffer = VK_NULL_HANDLE;
    memset(MQ.aset, 0, sizeof MQ.aset);
}

static const GfxShader *mo_fs(int loc) {
    if (loc < 0 || loc >= 16) return NULL;
    if (!MO.fs[loc]) {
        uint32_t w[sizeof mvobj_fs_spv / 4];
        memcpy(w, mvobj_fs_spv, sizeof w);
        w[MVOBJ_FS_LOCATION_WORD] = (uint32_t)loc;
        MO.fs[loc] = gfx_shader_own(w, sizeof w / 4, MO_FS_RES);
        if (!MO.fs[loc]) MO.failed = 1, rt_log("vk_exec: the per-object motion fragment shader is malformed: off");
    }
    return MO.fs[loc];
}

// The write of binding b from its packed descriptors.
static VkWriteDescriptorSet mo_write(const VkPipeBinding *b, const VkDescSlot *d) {
    VkWriteDescriptorSet w = {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = b->binding,
                              .descriptorCount = b->count ? b->count : 1, .descriptorType = b->type};
    if (b->type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER || b->type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
        b->type == VK_DESCRIPTOR_TYPE_SAMPLER)
        w.pImageInfo = &d->image;
    else
        w.pBufferInfo = &d->buffer;   // VkDescSlot is 24 bytes, as VkDescriptorBufferInfo: arrays line up
    return w;
}

// The descriptors of a motion draw, packed into MQ.desc at q->desc without the binding caches of the command buffer
// being replayed (B, DS, RS), which then stay true for its next draw: uniform buffers (through ubo_info, so with
// mo_ovr), the support buffer and sampled textures. An allocated set is written here (or the last one reused when it
// would hold the same); a pushed set is pushed by mo_emit. 0 for a pipeline with storage buffers, images or texel
// buffers (not drawn again).
static int mo_desc(VkExec *ex, const VkPipeInfo *info, MoDraw *q) {
    if (info->n_bindings > MAX_BINDINGS) return 0;
    uint32_t total = 0;
    for (uint32_t i = 0; i < info->n_bindings; i++) total += info->bindings[i].count ? info->bindings[i].count : 1;
    if (total > MAX_DESC) return 0;
    int cdesc = (int)MQ.cdesc;
    MQ.desc = mo_grow(MQ.desc, &cdesc, (int)(MQ.ndesc + total), sizeof *MQ.desc);
    MQ.cdesc = (uint32_t)cdesc;
    VkDescSlot *d = MQ.desc + MQ.ndesc;
    memset(d, 0, total * sizeof *d);   // unused bytes zero: equal descriptors compare equal
    for (uint32_t i = 0, nd = 0; i < info->n_bindings; i++) {
        const VkPipeBinding *b = &info->bindings[i];
        const GfxShaderRes *r = b->res;
        uint32_t cnt = b->count ? b->count : 1;
        VkDescSlot *o = &d[nd];
        int st = nvn_stage_of(b->stage);
        if (b->kind == VK_PIPE_SUPPORT) {
            float in[3];
            support_in(ex, in);
            if (!MQ.sup.buffer || rk_neq(in, MQ.sup_in, sizeof in)) {
                VkBuffer sb;
                VkDeviceSize so;
                support_fill(scratch(ex, SUPPORT_BYTES, &sb, &so), in[0], in[1], in[2]);
                MQ.sup = (VkDescriptorBufferInfo){sb, so, SUPPORT_BYTES};
                memcpy(MQ.sup_in, in, sizeof in);
            }
            o->buffer = MQ.sup;
        } else if (b->kind == GFX_RES_UBO) {
            for (uint32_t k = 0; k < cnt; k++) o[k].buffer = ubo_info(ex, st, r->slot + (int)k);
        } else if (b->kind == GFX_RES_SSBO && !(r->flags & 1)) {   // read only: instance data of foliage and such
            for (uint32_t k = 0; k < cnt; k++) o[k].buffer = ssbo_info(ex, st, r, 0);
        } else if (b->kind == GFX_RES_TEX && b->type != VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER) {
            vk_texture_lock();
            for (uint32_t k = 0; k < cnt; k++) {
                int slot = r->slot + (int)k;
                tex_info(ex, r, slot >= 0 && slot < 128 ? ex->tex[st][slot] : 0, 0, r->separate, &o[k].image);
            }
            vk_texture_unlock();
        } else {
            return 0;
        }
        nd += cnt;
    }
    uint32_t n_sets = info->n_sets ? info->n_sets : 1;
    q->set[0] = q->set[1] = VK_NULL_HANDLE;
    for (uint32_t s = 0, i0 = 0, k0 = 0; s < n_sets && s < 2; s++) {
        uint32_t i1 = i0, k1 = k0;
        while (i1 < info->n_bindings && (n_sets == 1 || info->bindings[i1].set == s))
            k1 += info->bindings[i1].count ? info->bindings[i1].count : 1, i1++;
        if (i1 > i0 && !(s ? info->push1 : info->push)) {
            VkDescriptorSetLayout sl = s ? info->set_layout1 : info->set_layout;
            if (MQ.aset[s] && MQ.aset_layout[s] == sl && MQ.aset_n[s] == k1 - k0 &&
                !rk_neq(MQ.aset_d[s], d + k0, (k1 - k0) * sizeof *d)) {
                q->set[s] = MQ.aset[s];
                MO.e_setreuse++;
            } else {
                static VkWriteDescriptorSet w[MAX_BINDINGS];
                VkDescriptorSet set = alloc_set(ex, sl);
                for (uint32_t i = i0, k = k0; i < i1; k += info->bindings[i].count ? info->bindings[i].count : 1, i++)
                    w[i - i0] = mo_write(&info->bindings[i], d + k), w[i - i0].dstSet = set;
                vkUpdateDescriptorSets(vk_ctx()->device, i1 - i0, w, 0, NULL);
                q->set[s] = MQ.aset[s] = set, MQ.aset_layout[s] = sl, MQ.aset_n[s] = k1 - k0;
                memcpy(MQ.aset_d[s], d + k0, (k1 - k0) * sizeof *d);
                MO.e_setw++;
            }
        }
        i0 = i1, k0 = k1;
    }
    q->desc = MQ.ndesc;
    MQ.ndesc += total;
    return 1;
}

// The draw's vertex buffers as bind_vertex_buffers resolves them, into MQ.vb; the previous entry again while the
// ranges and vk_mem_gen are the same (most motion draws in a row are one model's parts).
static uint32_t mo_vertex_buffers(VkExec *ex) {
    uint64_t gen = vk_mem_gen();
    if (MQ.nvb && MQ.vgen == gen && !rk_neq(MQ.vin, ex->vbuf, sizeof MQ.vin)) {
        const MoVb *l = &MQ.vb[MQ.nvb - 1];
        int same = 1;
        if (!vk_pipeline_vertex_input_dynamic())
            for (int b = 0; b < 16 && same; b++) same = l->str[b] == ex->pipe.vstream[b].stride;
        if (same) return (uint32_t)MQ.nvb - 1;
    }
    MQ.vb = mo_grow(MQ.vb, &MQ.cvb, MQ.nvb + 1, sizeof *MQ.vb);
    MoVb *v = &MQ.vb[MQ.nvb];
    for (int b = 0; b < 17; b++) {
        v->b[b] = Z.zbuf, v->o[b] = 0, v->sz[b] = ZERO_BYTES, v->str[b] = b < 16 ? ex->pipe.vstream[b].stride : 0;
        if (b == VK_PIPE_ZERO_BINDING) continue;
        const NVNbufferRange *r = &ex->vbuf[b];
        VkMemSpan sp;
        if (!r->address || !vk_mem_resolve(r->address, 1, &sp)) continue;
        VK_MEM_USE(sp);
        v->sz[b] = r->size && r->size < sp.avail ? r->size : sp.avail;
        VK_MEM_RANGE(sp, v->sz[b]);
        v->b[b] = sp.buffer, v->o[b] = sp.offset;
    }
    memcpy(MQ.vin, ex->vbuf, sizeof MQ.vin);
    MQ.vgen = gen;
    return (uint32_t)MQ.nvb++;
}

static _Thread_local VkBuffer ibs_buf;   // (defined with bind_index below)

// Records the list into cb (the replay's command buffer, inside the motion pass's rendering), skipping what the draw
// before already set.
static void mo_emit(VkCommandBuffer cb) {
    int dyn_vi = vk_pipeline_vertex_input_dynamic();
    VkPipeline pipe = VK_NULL_HANDLE;
    uint32_t st = UINT32_MAX, vb = UINT32_MAX;
    VkPipelineLayout lay[2] = {0};
    const VkPipeInfo *pinfo[2] = {0};
    int pdesc[2] = {-1, -1};      // the pushed set's descriptors (MQ.desc index) under lay/pinfo, -1 none
    VkDescriptorSet bound[2] = {0};
    const MoDraw *p = NULL;
    for (int n = 0; n < MQ.n; p = &MQ.d[n++]) {
        const MoDraw *q = &MQ.d[n];
        const VkPipeInfo *info = q->info;
        if (q->pipe != pipe) vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, q->pipe), pipe = q->pipe, MO.e_pipe++;
        if (q->st != st) vk_pipeline_set_dynamic(cb, &MQ.st[q->st]), st = q->st, MO.e_dyn++;
        if (!p || rk_neq(&q->v, &p->v, sizeof q->v)) vkCmdSetViewportWithCount(cb, 1, &q->v);
        if (!p || rk_neq(&q->sc, &p->sc, sizeof q->sc)) vkCmdSetScissorWithCount(cb, 1, &q->sc);
        if (!p || rk_neq(q->bias, p->bias, sizeof q->bias)) vkCmdSetDepthBias(cb, q->bias[0], q->bias[1], q->bias[2]);
        uint32_t n_sets = info->n_sets ? info->n_sets : 1;
        const VkDescSlot *d = MQ.desc + q->desc;
        for (uint32_t s = 0, i0 = 0, k0 = 0; s < n_sets && s < 2; s++) {
            uint32_t i1 = i0, k1 = k0;
            while (i1 < info->n_bindings && (n_sets == 1 || info->bindings[i1].set == s))
                k1 += info->bindings[i1].count ? info->bindings[i1].count : 1, i1++;
            if (i1 > i0) {
                if (s ? info->push1 : info->push) {
                    // the bindings that differ from the last push of this layout and pipeline (all after another)
                    int same = lay[s] == info->layout && pinfo[s] == info && pdesc[s] >= 0;
                    const VkDescSlot *pd = same ? MQ.desc + pdesc[s] : NULL;
                    VkWriteDescriptorSet w[MAX_BINDINGS];
                    uint32_t nw = 0;
                    for (uint32_t i = i0, k = k0; i < i1; i++) {
                        uint32_t cnt = info->bindings[i].count ? info->bindings[i].count : 1;
                        if (!same || rk_neq(d + k, pd + k, cnt * sizeof *d)) w[nw++] = mo_write(&info->bindings[i], d + k);
                        k += cnt;
                    }
                    if (nw) rec_push(vk_pipeline_push_fn(), cb, VK_PIPELINE_BIND_POINT_GRAPHICS, info->layout, s, nw, w);
                    MO.e_push += nw != 0, MO.e_pushw += nw;
                    lay[s] = info->layout, pinfo[s] = info, pdesc[s] = (int)q->desc, bound[s] = VK_NULL_HANDLE;
                } else if (q->set[s] != bound[s] || lay[s] != info->layout) {
                    vkCmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, info->layout, s, 1, &q->set[s], 0, NULL);
                    bound[s] = q->set[s], lay[s] = info->layout, pinfo[s] = info, pdesc[s] = -1, MO.e_sets++;
                }
            }
            i0 = i1, k0 = k1;
        }
        if (q->vb != vb) {
            const MoVb *v = &MQ.vb[q->vb];
            vkCmdBindVertexBuffers2(cb, 0, 17, v->b, v->o, v->sz, dyn_vi ? NULL : v->str);
            vb = q->vb, MO.e_vb++;
        }
        if (!p || q->ib != p->ib || q->ib_off != p->ib_off || q->it != p->it) ibs_buf = VK_NULL_HANDLE, vkCmdBindIndexBuffer(cb, q->ib, q->ib_off, q->it);
        vkCmdDrawIndexed(cb, q->count, q->instances, 0, q->base_vertex, q->base_instance);
        MO.e_draws++;
    }
}

static void mvobj_draw_(VkExec *ex, const p_draw_idx *d, VkBuffer ib, VkDeviceSize ib_off, uint64_t t0);
static void mvobj_draw(VkExec *ex, const p_draw_idx *d, VkBuffer ib, VkDeviceSize ib_off) {
    if (MO.failed || !vk_mvprev_on() || !B.st_valid) return;
    if (gfx_shader_pool_mask(B.st.vs)) return;   // mo_emit binds sets 0 and 1 only, not the texture pool's set
    static int timed = -1;
    if (timed < 0) timed = rt_knob("MVOBJ_TIMES", "0");   // REKARINA_MVOBJ_TIMES=1: the summary's times (the clock reads cost)
    if (!timed) return mvobj_draw_(ex, d, ib, ib_off, 0);
    uint64_t t0 = kern_now_ns();
    mvobj_draw_(ex, d, ib, ib_off, t0);
    MO.ns_check += kern_now_ns() - t0;
}

// REKARINA_MVOBJ_BANKS=1 (test): for scene draws, the words of each other uniform bank (c3, c6, c8-c16) that changed
// since the same shader's draw last frame, logged at frame 3000: where the time that moves wind and water lives
static void mvobj_banks(VkExec *ex) {
    static int on = -1;
    if (on < 0) on = rt_knob("MVOBJ_BANKS", "0");
    if (!on || !B.st_valid) return;
    uint64_t frame = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    if (frame < 2999 || frame > 3000) return;
    static struct { const GfxShader *vs; int bank; uint64_t frame; float w[64]; int n; } tab[4096];
    static int logged;
    const GfxShaderRes *ur;
    int nu = gfx_shader_resources(B.st.vs, GFX_RES_UBO, &ur);
    for (int i = 0; i < nu; i++) {
        int bank = ur[i].slot;
        if (bank < 3 || bank == 4 || bank == 5 || bank == 7 || bank > 16) continue;
        const p_bind_buf *u = &ex->ubo[NVN_STAGE_VS][bank - 3];
        uint32_t n = u->size < 256 ? (uint32_t)u->size / 4 : 64;
        const float *now = n ? (const float *)vk_usnap_bytes(u->addr, n * 4) : NULL;
        if (!now) continue;
        uint32_t k = (uint32_t)(((uintptr_t)B.st.vs ^ (uint64_t)bank * 0x9E3779B97F4A7C15ull) * 0xff51afd7ed558ccdull >> 52);
        if (frame == 2999) {
            tab[k].vs = B.st.vs, tab[k].bank = bank, tab[k].frame = frame, tab[k].n = (int)n;
            memcpy(tab[k].w, now, n * 4);
        } else if (tab[k].vs == B.st.vs && tab[k].bank == bank && tab[k].frame == 2999 && logged < 80) {
            char line[700];
            int o = 0, nd = 0;
            for (int j = 0; j < tab[k].n && j < (int)n && o < 600; j++)
                if (rk_neq(&tab[k].w[j], &now[j], 4)) nd++, o += snprintf(line + o, sizeof line - o, " [%d] %g>%g", j, tab[k].w[j], now[j]);
            if (nd) logged++, rt_log("mvbanks: vs %p c%d size %#llx: %d words%s", (const void *)B.st.vs, bank,
                                     (unsigned long long)u->size, nd, line);
            tab[k].frame = 0;
        }
    }
}

// 1: old is cur a little changed or the same (every float within 10 %, at least 1.0 and at most 4.0); *changed: not
// the same. The cap: TotK's world positions are in the thousands, and 10 % of them let another object's block a few
// units away pass as this one moved; nothing moves 4 units in a frame.
static int mo_similar(const uint8_t *cur, const uint8_t *old, uint64_t n, int *changed) {
    *changed = 0;
    if (!rk_neq(cur, old, n)) return 1;
    // word by word as integers; float arithmetic only on two normal floats (the blocks hold integers too, and
    // denormal arithmetic took this loop 1.9 million cycles a block)
    const uint32_t *x = (const uint32_t *)cur, *y = (const uint32_t *)old;
    for (uint64_t w = 0; w < n / 4; w++) {
        if (x[w] == y[w]) continue;
        uint32_t ex = x[w] >> 23 & 0xff, ey = y[w] >> 23 & 0xff;
        if (!ex || ex == 0xff || !ey || ey == 0xff) continue;   // not both normal floats: an integer or a tiny value
        float fx, fy;
        memcpy(&fx, &x[w], 4), memcpy(&fy, &y[w], 4);
        float dd = fabsf(fx - fy), tol = 0.1f * fabsf(fy);
        if (dd > (tol < 1.0f ? 1.0f : tol > 4.0f ? 4.0f : tol)) return 0;
    }
    *changed = 1;
    return 1;
}

// Last frame's copy of a block, accepted when it is this frame's block a little changed (mo_similar,
// which see): a block of another object the address rule found would make motion up. 1 and *out: found (the block itself
// when it is unchanged, *changed 0); 0: none, the draw keeps this frame's block there.
static int mo_prev_block(int index, const p_bind_buf *u, VkDescriptorBufferInfo *out, int *changed) {
    uint64_t max = LIM.ubo_max, n = u->size < max ? u->size : max, pa;
    int how;
    *changed = 0;
    // c9 and c11 keep this frame's block. With the copies the address rule finds for c11 and last frame's c9, the
    // c4 c7 c9 c11 draws (walls, cliffs, arches) got several pixels of motion under a still camera (REKARINA_MV_CHECK,
    // those draws alone: 34 % of the picture moving; with c11 kept, 0.8 %). With c11 kept, their c9 still changes every
    // frame while nothing moves (the check's per-draw line: about 120 such draws a frame changed in c9 alone), the
    // object scale the picture shows is 0.6-0.8 of theirs, and with the hero stopped against a cliff 40-77 % of the picture
    // got 1-3 px of motion that flipped direction, three times the warp error of the camera's vectors. With c9 kept too,
    // the turning run is as good (object warp error 0.46 of the camera's). Why their copies are wrong is not known.
    // REKARINA_MVPREV_SKIP=<hex bank mask> (test) replaces the default a00 (bit n: cn).
    static long skip = -2;
    if (skip == -2) {
        const char *e = cfg_get("REKARINA_MVPREV_SKIP");
        skip = e && *e ? strtol(e, NULL, 16) : 1L << 9 | 1L << 11;
    }
    if (skip >> (index + 3) & 1) return 0;
    uint64_t c0 = __builtin_ia32_rdtsc();
    int found = vk_mvprev_find(index, u->addr, u->size, &pa, &how);
    uint64_t c1 = __builtin_ia32_rdtsc();
    MO.cyc[0] += c1 - c0, MO.ncyc++, MO.big += n;
    if (index >= 0 && index < 14) MO.lk[index][found ? how : MVPREV_NONE]++;
    if (!found || !vk_usnap_find(pa, n, LIM.ubo_align, out)) return 0;
    if (how == MVPREV_SELF) return 1;   // bound at the same address last frame: not written again
    const uint8_t *map = vk_usnap_map(), *cur = vk_usnap_bytes(u->addr, n);
    uint64_t c2 = __builtin_ia32_rdtsc();
    MO.cyc[1] += c2 - c1;
    if (!cur) return 0;
    const uint8_t *old = map + out->offset;
    static long trust = -2;   // REKARINA_MVPREV_TRUST=<hex bank mask> (test): the copy found is taken without the check
    if (trust == -2) {
        const char *e = cfg_get("REKARINA_MVPREV_TRUST");
        trust = e && *e ? strtol(e, NULL, 16) : 0;
    }
    if (trust >> (index + 3) & 1) {
        *changed = rk_neq(cur, old, n) != 0;
        return 1;
    }
    int r = mo_similar(cur, old, n, changed);
    MO.cyc[2] += __builtin_ia32_rdtsc() - c2;
    if (!r && index >= 0 && index < 14) MO.lk[index][4]++;
    return r;
}

// mo_prev_block once per block and list: many draws share their blocks (the scene's c14, a model's c7 and c9 across
// its parts), and the lookup with its comparison was most of the checks' time.
static int mo_prev_cached(int index, const p_bind_buf *u, VkDescriptorBufferInfo *out, int *changed) {
    static struct { uint64_t gen, addr, size; int index, r, changed; VkDescriptorBufferInfo out; } bc[4096];
    uint32_t i = (uint32_t)((u->addr ^ (uint64_t)index << 56 ^ u->size << 40) * 0x9E3779B97F4A7C15ull >> 52);
    if (bc[i].gen == mo_gen && bc[i].addr == u->addr && bc[i].size == u->size && bc[i].index == index) {
        *out = bc[i].out, *changed = bc[i].changed;
        return bc[i].r;
    }
    int r = mo_prev_block(index, u, out, changed);
    bc[i].gen = mo_gen, bc[i].addr = u->addr, bc[i].size = u->size, bc[i].index = index;
    bc[i].r = r, bc[i].changed = *changed, bc[i].out = *out;
    return r;
}

static void mvobj_draw_(VkExec *ex, const p_draw_idx *d, VkBuffer ib, VkDeviceSize ib_off, uint64_t t0) {
    mvobj_banks(ex);
    const VkExecTarget *z = &ex->depth;
    if (!z->image || z->width < DLAA_SCENE_MIN_W || z->format != VK_FORMAT_D32_SFLOAT || B.st.samples > 1 || B.st.raster_discard)
        return;
    // solid geometry only, which tests and writes the scene depth: effects, particles and screen quads write none, and
    // drawn again they would put their motion on the surfaces behind them (DLSS takes those from the surface)
    if (!B.st.ds.dt || !B.st.ds.dw) return;
    // a vertex shader that reads a user bank besides the camera's (c4) may move on its own
    const GfxShaderRes *ur;
    int nu = gfx_shader_resources(B.st.vs, GFX_RES_UBO, &ur), reads = 0;
    for (int i = 0; i < nu; i++) reads |= ur[i].slot >= 3 && ur[i].slot <= 16 && ur[i].slot != 4;
    if (!reads) return;
    MO.cand++;
    uint64_t tp = t0 ? kern_now_ns() : 0;
    if (t0) MO.ns_part[0] += tp - t0, MO.n_part[0]++;
    uint64_t frame = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    if (MQ.frame != frame || MQ.fence != ex->fence || MQ.depth_fmt != z->format) mo_begin(ex, frame);
    if (!__atomic_load_n(&LIM.ubo_max, __ATOMIC_ACQUIRE)) limits_init();
    // the variant: the translation of the same code and answers, kept per shader once found; it names the banks the
    // position depends on (0: none, the shader is skipped from then on)
    static struct { const GfxShader *of, *vs; uint32_t banks; } vmemo[1024];
    uint32_t vi = (uint32_t)((uintptr_t)B.st.vs * 0x9E3779B97F4A7C15ull >> 54);
    if (vmemo[vi].of != B.st.vs) {
        int has, pending = 0;
        sf_mvprev = 1;
        const GfxShader *v = shader_for(ex, NVN_STAGE_VS, &has, &pending, 0);
        sf_mvprev = 0;
        if (!v || pending) {
            MO.building++;
            return;
        }
        GfxShaderIo io[32];
        uint32_t extra = gfx_shader_outputs(v, io) & ~gfx_shader_outputs(B.st.vs, io);
        uint32_t banks = extra ? gfx_shader_mvprev_banks(v) & 0x1fff8u : 0;
        vmemo[vi].of = B.st.vs, vmemo[vi].vs = v, vmemo[vi].banks = banks;
        vk_mvprev_want((banks & ~(1u << 4)) >> 3);   // binding index = bank - 3
    }
    const GfxShader *vs = vmemo[vi].vs;
    uint32_t banks = vmemo[vi].banks;
    if (!banks || !(banks & ~(1u << 4))) {
        MO.no_out++;
        return;
    }
    // a position without the scene camera (c4) has a view of its own (c8 c9 c10 [c13]: its c8 is at a new address every
    // frame, last frame's is never found): drawn again it would get this frame's view and no camera motion
    // (REKARINA_MV_CHECK while turning: 6.2 px end-point error against the camera vectors' 1.7)
    static int noc4 = -1;
    if (noc4 < 0) noc4 = rt_knob("MVOBJ_NOC4", "0");   // REKARINA_MVOBJ_NOC4=1 (test): drawn again all the same
    if (!(banks >> 4 & 1) && !noc4) {
        MO.no_out++;
        return;
    }
    // only positions that read an object's own blocks: bones (c5), place (c7) or c6. The rest (terrain and grass: c14
    // c15 c16, with or without c9) measured no better than the camera's motion (REKARINA_MV_CHECK, turning, those draws
    // alone: object warp error 0.112 against the camera's 0.113, the object part 0.4 of what the picture shows) and
    // were half the draws checked and listed. REKARINA_MVOBJ_ALL=1 (test) takes them again.
    static int all = -1;
    if (all < 0) all = rt_knob("MVOBJ_ALL", "0");
    if (!all && !(banks & (1u << 5 | 1u << 6 | 1u << 7))) {
        MO.no_out++;
        return;
    }
    // REKARINA_MVOBJ_ONLY=<hex bank mask> (test): only draws whose position reads no bank outside the mask (bit n: cn)
    static long only = -2;
    if (only == -2) {
        const char *e = cfg_get("REKARINA_MVOBJ_ONLY");
        only = e && *e ? strtol(e, NULL, 16) : -1;
    }
    if (only >= 0 && banks & ~(uint32_t)only & ~(1u << 4)) return;
    static long exact = -2;   // REKARINA_MVOBJ_EXACT=<hex bank mask> (test): only draws with exactly these position banks
    if (exact == -2) {
        const char *e = cfg_get("REKARINA_MVOBJ_EXACT");
        exact = e && *e ? strtol(e, NULL, 16) : -1;
    }
    if (exact >= 0 && banks != (uint32_t)exact) return;
    mo_mask_note(banks, B.st.vs);
    // last frame's camera and blocks; held still when none of the position's blocks changed (most of the scenery)
    VkDescriptorBufferInfo cam, prevb[17];
    float jit[2];
    if (!vk_dlaa_prev_camera(&cam, jit)) {
        MO.nodata++, MO.why[0]++;
        return;
    }
    static struct { uint64_t frame, key; int moving; VkDescriptorBufferInfo b[17]; uint32_t have; } memo[8192];
    uint64_t key = banks;
    for (int b = 3; b <= 16; b++)
        if (banks >> b & 1 && b != 4) key = (key ^ ex->ubo[NVN_STAGE_VS][b - 3].addr) * 0x100000001b3ull;
    uint32_t mi = (uint32_t)(key * 0xff51afd7ed558ccdull >> 51);
    uint32_t have = 0;
    if (memo[mi].frame == frame && memo[mi].key == key) {
        if (!memo[mi].moving) {
            if (t0) MO.ns_still += kern_now_ns() - tp;
            return (void)MO.still++;
        }
        memcpy(prevb, memo[mi].b, sizeof prevb), have = memo[mi].have;
    } else {
        MO.misses++;
        int moving = 0;
        for (int b = 3; b <= 16; b++) {
            if (!(banks >> b & 1) || b == 4) continue;
            const p_bind_buf *u = &ex->ubo[NVN_STAGE_VS][b - 3];
            int changed;
            if (u->addr && u->size && mo_prev_cached(b - 3, u, &prevb[b], &changed))
                have |= 1u << b, moving |= changed << b;   // the banks whose block changed
        }
        memo[mi].frame = frame, memo[mi].key = key, memo[mi].moving = moving;
        memcpy(memo[mi].b, prevb, sizeof prevb), memo[mi].have = have;
        if (!moving) {
            if (t0) MO.ns_still += kern_now_ns() - tp;
            return (void)MO.still++;
        }
    }
    if (t0) MO.ns_part[1] += kern_now_ns() - tp, MO.n_part[1]++, tp = kern_now_ns();
    GfxShaderIo io[32];
    uint32_t extra = gfx_shader_outputs(vs, io) & ~gfx_shader_outputs(B.st.vs, io);
    const GfxShaderRes *r;
    if (gfx_shader_resources(vs, GFX_RES_IMG, &r)) {
        MO.storage++;
        return;
    }
    const GfxShader *fs = mo_fs(31 - __builtin_clz(extra));
    if (!fs) {
        MO.no_fs++;
        return;
    }
    VkPipeState ms = B.st;
    ms.vs = vs, ms.fs = fs, ms.feedback = 0;
    memset(ms.color_fmt, 0, sizeof ms.color_fmt);
    ms.color_fmt[0] = NVN_FORMAT_RG16F;
    // blending off (blend_en below); the factors stay the game's, valid NVN values
    ms.color.blend_en = 0, ms.color.logic_op = 0;
    ms.chmask.mask = 0x3;   // r and g of target 0
    ms.ms.a2c = 0;
    // the game's own test with its equal case (LESS -> LEQUAL, GREATER -> GEQUAL): the surface the draw left in the
    // scene depth passes, anything nearer hides it (REKARINA_MVOBJ_EQUAL=1: EQUAL, for comparison)
    static int eq = -1;
    if (eq < 0) eq = rt_knob("MVOBJ_EQUAL", "0");
    int df = B.st.ds.df;
    df = eq ? NVN_DEPTH_FUNC_EQUAL : df == NVN_DEPTH_FUNC_LESS ? NVN_DEPTH_FUNC_LEQUAL
       : df == NVN_DEPTH_FUNC_GREATER ? NVN_DEPTH_FUNC_GEQUAL : df == NVN_DEPTH_FUNC_LEQUAL || df == NVN_DEPTH_FUNC_GEQUAL ? df
       : NVN_DEPTH_FUNC_EQUAL;
    ms.ds.dt = 1, ms.ds.dw = 0, ms.ds.df = (uint64_t)df, ms.ds.st = 0;
    // the pipeline per state, kept: the lookup hashes and locks the whole state
    static struct { VkPipeState st; VkPipeline p; const VkPipeInfo *info; int used; } pmemo[64];
    static int plast = -1;   // the entry of the last draw: a model's parts in a row share the state, no hash then
    uint32_t pi;
    if (plast >= 0 && pmemo[plast].used && !rk_neq(&pmemo[plast].st, &ms, sizeof ms)) {
        pi = (uint32_t)plast;
    } else {
        uint64_t ph = 0xcbf29ce484222325ull;
        for (size_t i = 0; i < sizeof ms; i += 8) {
            uint64_t w8;
            memcpy(&w8, (const uint8_t *)&ms + i, sizeof ms - i < 8 ? sizeof ms - i : 8);
            ph = (ph ^ w8) * 0x100000001b3ull;
        }
        pi = (uint32_t)(ph >> 58);
    }
    const VkPipeInfo *info = NULL;
    VkPipeline pipe;
    int pending = 0;
    if (pmemo[pi].used && !rk_neq(&pmemo[pi].st, &ms, sizeof ms) &&
        (pipe = __atomic_load_n(&pmemo[pi].info->pipeline, __ATOMIC_ACQUIRE))) {   // its optimised build once swapped in
        info = pmemo[pi].info;   // (VK_NULL_HANDLE: it went while video memory was short; the lookup builds it again)
        vk_pipe_mark(info);
    } else {
        pipe = vk_pipeline_graphics_async(&ms, &info, &pending, 0);
        if (pending || !pipe || !info) {
            MO.building += pending != 0;
            return;
        }
        pmemo[pi].st = ms, pmemo[pi].p = pipe, pmemo[pi].info = info, pmemo[pi].used = 1;
    }
    plast = (int)pi;
    uint64_t t1 = kern_now_ns();
    if (t0) MO.ns_part[2] += t1 - tp, MO.n_part[2]++;
    if (t0) MO.ns_check -= t1 - t0;   // counted as recording below
    // into the frame's list, past the primary's binding caches (mo_desc); mo_emit records it
    MQ.d = mo_grow(MQ.d, &MQ.cap, MQ.n + 1, sizeof *MQ.d);
    MoDraw *q = &MQ.d[MQ.n];
    float par_in[4] = {(float)z->width, (float)z->height, jit[0], jit[1]};
    if (!MQ.par.buffer || rk_neq(par_in, MQ.par_in, sizeof par_in)) {
        VkBuffer pbuf;
        VkDeviceSize poff;
        memcpy(scratch(ex, 16, &pbuf, &poff), par_in, sizeof par_in);
        MQ.par = (VkDescriptorBufferInfo){pbuf, poff, 16};
        memcpy(MQ.par_in, par_in, sizeof par_in);
    }
    memset(mo_ovr, 0, sizeof mo_ovr);
    for (int bk = 3; bk <= 16; bk++)   // last frame's block, or this frame's where none was found
        mo_ovr[NVN_STAGE_VS][bk + 15] = bk == 4 ? cam : have >> bk & 1 ? prevb[bk] : ubo_info(ex, NVN_STAGE_VS, bk);
    mo_ovr[NVN_STAGE_FS][3] = MQ.par;
    mo_ovr_on = 1;
    int bound = mo_desc(ex, info, q);
    mo_ovr_on = 0;
    if (!bound) {
        MO.storage++;
        return;
    }
    q->pipe = pipe, q->info = info;
    if (!MQ.nst || rk_neq(&MQ.st[MQ.nst - 1], &ms, sizeof ms)) {
        MQ.st = mo_grow(MQ.st, &MQ.cst, MQ.nst + 1, sizeof *MQ.st);
        MQ.st[MQ.nst++] = ms;
    }
    q->st = (uint32_t)MQ.nst - 1;
    q->v = draw_viewport(ex), q->sc = vk_exec_scissor(ex);
    q->bias[0] = ex->poly_offset.units, q->bias[1] = ex->poly_offset.clamp, q->bias[2] = ex->poly_offset.factor;
    q->vb = mo_vertex_buffers(ex);
    q->ib = ib, q->ib_off = ib_off;
    q->it = d->itype == NVN_INDEX_TYPE_UNSIGNED_SHORT ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32;
    q->count = (uint32_t)d->count, q->instances = d->instances > 0 ? (uint32_t)d->instances : 1;
    q->base_vertex = d->base_vertex, q->base_instance = (uint32_t)d->base_instance;
    q->cam = ex->ubo[NVN_STAGE_VS][1].addr;
    MQ.n++;
    MO.draws++;
    for (int i = 0; i < 16; i++)   // the frame's draws per position banks and changed banks (vk_mvobj_frame_masks)
        if (!MF[i].n || (MF[i].mask == banks && MF[i].chg == (uint32_t)memo[mi].moving)) {
            MF[i].mask = banks, MF[i].chg = (uint32_t)memo[mi].moving, MF[i].n++;
            break;
        }
    if (t0) MO.ns_rec += kern_now_ns() - t1, MO.n_rec++;
}

int vk_mvobj_execute(VkExec *ex, uint64_t cam, VkImageView mv, VkImageView depth, VkFormat depth_fmt, uint32_t w,
                     uint32_t h) {
    static uint64_t frames;
    if (++frames % 60 == 0)
        rt_log("vk_exec: per-object motion: %.2f ms a frame checking, %.2f ms listing (%.1f us a draw), %.2f ms recording",
               MO.ns_check / 1e6 / (frames ? frames : 1), MO.ns_rec / 1e6 / (frames ? frames : 1),
               MO.n_rec ? MO.ns_rec / 1e3 / MO.n_rec : 0.0, MO.ns_emit / 1e6 / (frames ? frames : 1));
    if (frames % 600 == 0) {
        char l[1400];
        int o = 0;
        for (int i = 0; i < 32 && MM[i].n && o < 1300; i++)
            o += snprintf(l + o, sizeof l - o, " %#x:%llu (u%d s%d t%d)", MM[i].mask, (unsigned long long)MM[i].n, MM[i].ubo,
                          MM[i].ssbo, MM[i].tex);
        if (o) rt_log("vk_exec: per-object motion position banks (bit n: cn) and draws:%s", l);
        o = 0;
        for (int i = 0; i < 14 && o < 1300; i++)
            if (MO.lk[i][0] + MO.lk[i][1] + MO.lk[i][2] + MO.lk[i][3])
                o += snprintf(l + o, sizeof l - o, " c%d %llu/%llu/%llu/%llu/%llu", i + 3, (unsigned long long)MO.lk[i][0],
                              (unsigned long long)MO.lk[i][1], (unsigned long long)MO.lk[i][2],
                              (unsigned long long)MO.lk[i][3], (unsigned long long)MO.lk[i][4]);
        if (o) rt_log("vk_exec: per-object motion last-frame lookups (none/self/side/nearer/refused):%s", l);
    }
    if (frames % 60 == 0 && MO.ran)
        rt_log("vk_exec: per-object motion recorded a frame: %.0f draws, %.0f pipeline binds, %.0f dynamic states, %.0f "
               "pushes of %.1f bindings, %.0f set binds, %.0f vertex buffer binds; sets written %.0f, reused %.0f",
               (double)MO.e_draws / MO.ran, (double)MO.e_pipe / MO.ran, (double)MO.e_dyn / MO.ran, (double)MO.e_push / MO.ran,
               MO.e_push ? (double)MO.e_pushw / MO.e_push : 0.0, (double)MO.e_sets / MO.ran, (double)MO.e_vb / MO.ran,
               (double)MO.e_setw / MO.ran, (double)MO.e_setreuse / MO.ran);
    if (frames % 60 == 0)
        rt_log("vk_exec: per-object motion checks: filter %.2f ms (%.0f a frame), data %.2f ms (%.0f), variant and "
               "pipeline %.2f ms (%.0f); %.0f objects looked up; still draws %.2f ms", MO.ns_part[0] / 1e6 / frames,
               (double)MO.n_part[0] / frames,
               MO.ns_part[1] / 1e6 / frames, (double)MO.n_part[1] / frames, MO.ns_part[2] / 1e6 / frames,
               (double)MO.n_part[2] / frames, (double)MO.misses / frames, MO.ns_still / 1e6 / frames);
    if (frames % 60 == 0 && MO.ncyc)
        rt_log("vk_exec: per-object motion lookups: %llu cycles finding last frame's, %llu the copies, %llu comparing, "
               "a lookup; %llu bytes a lookup", (unsigned long long)(MO.cyc[0] / MO.ncyc),
               (unsigned long long)(MO.cyc[1] / MO.ncyc), (unsigned long long)(MO.cyc[2] / MO.ncyc),
               (unsigned long long)(MO.big / MO.ncyc));
    if (frames % 60 == 0)
        rt_log("vk_exec: per-object motion: %llu draws read place or bones, %llu of them still, %llu drawn again, %llu without last frame's data, %llu "
               "waiting for a shader or pipeline; %llu frames ran, %llu dropped (no data: camera %llu, bones %llu, place %llu, "
               "bones copy %llu, place copy %llu; uniform alignment %llu; variant without its output %llu, with storage %llu, "
               "no fragment shader %llu; another camera %llu)",
               (unsigned long long)MO.cand, (unsigned long long)MO.still, (unsigned long long)MO.draws, (unsigned long long)MO.nodata,
               (unsigned long long)MO.building,
               (unsigned long long)MO.ran, (unsigned long long)MO.dropped, (unsigned long long)MO.why[0],
               (unsigned long long)MO.why[1], (unsigned long long)MO.why[2], (unsigned long long)MO.why[3],
               (unsigned long long)MO.why[4], (unsigned long long)LIM.ubo_align, (unsigned long long)MO.no_out,
               (unsigned long long)MO.storage, (unsigned long long)MO.no_fs, (unsigned long long)MO.other_cam);
    if (!MQ.n) return 0;
    static int exec = -1;
    if (exec < 0) exec = rt_knob("MVOBJ_EXEC", "1");   // REKARINA_MVOBJ_EXEC=0: listed, never recorded (test)
    if (!exec) {
        mo_drop();
        return 0;
    }
    uint64_t frame = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    if (MQ.frame != frame || MQ.fence != ex->fence || MQ.depth_fmt != depth_fmt) {
        mo_drop();
        return 0;
    }
    int fo = 0;
    for (int i = 0; i < 16 && MF[i].n && fo < (int)sizeof fm_last - 40; i++)
        fo += snprintf(fm_last + fo, sizeof fm_last - fo, " %#x/%#x:%u", MF[i].mask, MF[i].chg, MF[i].n);
    if (!fo) fm_last[0] = 0;
    // only draws with the scene camera block (vk_dlaa.c mv_pass's): last frame's camera they get is that block's, and
    // a draw of another view would move by the difference between the two views
    int kept = 0;
    for (int i = 0; i < MQ.n; i++)
        if (MQ.d[i].cam == cam) MQ.d[kept++] = MQ.d[i];
        else MO.other_cam++;
    MQ.n = kept;
    if (!MQ.n) {
        mo_drop();
        return 0;
    }
    uint64_t t0 = kern_now_ns();
    VkCommandBuffer cb = ex->cb;
    VkRenderingAttachmentInfo ca = {.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = mv,
                                    .imageLayout = VK_IMAGE_LAYOUT_GENERAL, .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
                                    .storeOp = VK_ATTACHMENT_STORE_OP_STORE};
    VkRenderingAttachmentInfo da = {.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, .imageView = depth,
                                    .imageLayout = VK_IMAGE_LAYOUT_GENERAL, .loadOp = VK_ATTACHMENT_LOAD_OP_LOAD,
                                    .storeOp = VK_ATTACHMENT_STORE_OP_STORE};
    VkRenderingInfo ri = {.sType = VK_STRUCTURE_TYPE_RENDERING_INFO, .renderArea = {{0, 0}, {w, h}}, .layerCount = 1,
                          .colorAttachmentCount = 1, .pColorAttachments = &ca, .pDepthAttachment = &da};
    vkCmdBeginRendering(cb, &ri);   // through the recorder (vk_rec.h), in order with the draws and the end
    mo_emit(cb);
    vkCmdEndRendering(cb);
    // the draws left their pipeline, descriptors, buffers and dynamic state bound: the next game draw sets everything
    vk_exec_draw_new_cb();
    ex->dirty = VK_EXEC_DIRTY_ALL;
    ex->recorded += MQ.n;
    MQ.n = MQ.nst = MQ.nvb = 0, MQ.ndesc = 0, MQ.frame = 0;
    MO.ran++;
    MO.ns_emit += kern_now_ns() - t0;
    return 1;
}

// The index buffer the replay's command buffer has bound at offset 0 (ibs_buf NULL: none, or bound at another
// offset): an indexed draw whose indices lie in that buffer needs no bind of its own, its offset becomes the draw's
// first index. OoT gives every draw its own index address, 2,700 binds a frame in the forest, nearly all
// into the same few pool buffers. REKARINA_IB_KEEP=0: a bind per draw.
static _Thread_local VkBuffer ibs_buf;
static _Thread_local VkIndexType ibs_type;
static _Thread_local uint64_t ibs_serial;
static _Thread_local VkCommandBuffer ibs_cb;

// Another index buffer was bound into the replay's command buffer (vk_actor.c, the characters' motion pass): the
// next indexed draw binds its own.
void vk_exec_draw_index_forget(void) { ibs_buf = VK_NULL_HANDLE; }

static void bind_index(VkExec *ex, const void *data, uint64_t bytes, VkIndexType type) {
    VkBuffer b;
    VkDeviceSize o;
    memcpy(scratch(ex, bytes, &b, &o), data, bytes);
    ibs_buf = VK_NULL_HANDLE;
    vkCmdBindIndexBuffer(ex->cb, b, o, type);
    ex->recorded++;
}


// ---- DEBUG-DRAWTIME: REKARINA_DRAWTIME=<frame>: a GPU timestamp before every draw of that frame and at the end of each
// pass and chunk of a draw stretch; three frames later the time from a draw's stamp to the next one of its command buffer is
// put on the draw and summed per (vertex or mesh, fragment) pair and per pass, beside the fragments shaded and the triangles
// behind the clipping (a query around each draw). every:<frames>: one frame again and again,
// that many apart, the first that many from now, so that a player need not know a frame's number. Each shader is named by
// the hash of its SPIR-V and by the first 8 bytes of its input id (the id GPU_PASSTIME prints).
// The state moves on the replay thread; a chunk's thread takes stamps of its own and links them.
#define DT_N 16384
typedef struct { const GfxShader *vs, *fs; uint32_t pass, next; } DtMark;   // next: the stamp after it in its command buffer, 0 none
static struct {
    volatile int state;   // 0 not read, -1 off, 1 armed, 2 recording
    uint64_t frame, every, pass0;
    VkQueryPool pool, st;   // st: each draw's fragments shaded and triangles behind the clipping, where the card counts them
    volatile int32_t n;   // stamps taken; the first is number 1
    DtMark m[DT_N];
} DT;
static uint64_t dt_fnv(const GfxShader *s) {   // the report's: each shader's code is hashed once
    static const GfxShader *k[512];
    static uint64_t v[512];
    if (!s) return 0;
    for (int i = 0; i < 512 && k[i]; i++)
        if (k[i] == s) return v[i];
    uint64_t w = 0, h = 0xcbf29ce484222325ull;
    const uint8_t *p = (const uint8_t *)gfx_shader_spirv(s, &w);
    for (uint64_t i = 0; p && i < w * 4; i++) h = (h ^ p[i]) * 0x100000001b3ull;
    for (int i = 0; i < 512; i++)
        if (!k[i]) { k[i] = s, v[i] = h; break; }
    return h;
}
static uint64_t dt_id(const GfxShader *s) {
    const uint8_t *p = s ? gfx_shader_input_id(s) : NULL;
    uint64_t v = 0;
    for (int i = 0; p && i < 8; i++) v = v << 8 | p[i];
    return v;
}
typedef struct { const GfxShader *vs, *fs; double ms; uint32_t n; uint64_t frags, prims; } DtAgg;
static int dt_by_ms(const void *a, const void *b) {
    double x = ((const DtAgg *)a)->ms, y = ((const DtAgg *)b)->ms;
    return x < y ? 1 : x > y ? -1 : 0;
}
// Out of line: its tables (12 KiB of stack) made the frame of every draw that inlined dt_stamp 13 KiB, a stack probe
// (___chkstk_ms) on each of a frame's ~2,000 draws (0.7 % of the render thread's samples in the field).
static __attribute__((noinline, cold)) void dt_report(void) {
    VkCtx *c = vk_ctx();
    uint32_t n = (uint32_t)DT.n < DT_N ? (uint32_t)DT.n + 1 : DT_N;
    uint64_t (*ts)[2] = calloc(n, sizeof *ts);   // the time, and whether it was written: a dropped command buffer's was not
    if (!ts) return;
    if (n > 1 && vkGetQueryPoolResults(c->device, DT.pool, 1, n - 1, sizeof *ts * (n - 1), ts + 1, sizeof *ts,
                                       VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) < 0) {
        rt_log("DRAWTIME: no results");
        free(ts);
        return;
    }
    uint64_t (*st)[3] = DT.st ? calloc(n, sizeof *st) : NULL;   // the triangles, the fragments, whether they were written
    if (st && n > 1) vkGetQueryPoolResults(c->device, DT.st, 1, n - 1, sizeof *st * (n - 1), st + 1, sizeof *st,
                                           VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
    double period = c->props.limits.timestampPeriod / 1e6;   // ms per tick
    static DtAgg agg[4096];
    int na = 0;
    double total = 0, passms[1024] = {0}, best[1024] = {0};
    uint32_t passn[1024] = {0}, dear[1024] = {0};
    for (uint32_t i = 1; i < n; i++) {
        const DtMark *d = &DT.m[i];
        if (!d->next || d->next >= n || !ts[i][1] || !ts[d->next][1] || ts[d->next][0] < ts[i][0]) continue;
        double ms = (double)(ts[d->next][0] - ts[i][0]) * period;
        if (ms > 50) continue;
        total += ms;
        if (d->pass < 1024) {
            passms[d->pass] += ms, passn[d->pass]++;
            if (ms > best[d->pass]) best[d->pass] = ms, dear[d->pass] = i;
        }
        int k = 0;
        while (k < na && (agg[k].vs != d->vs || agg[k].fs != d->fs)) k++;
        if (k == na && na < 4096) agg[na++] = (DtAgg){d->vs, d->fs, 0, 0, 0, 0};
        if (k < na) agg[k].ms += ms, agg[k].n++;
        if (k < na && st && st[i][2]) agg[k].prims += st[i][0], agg[k].frags += st[i][1];
    }
    qsort(agg, (size_t)na, sizeof *agg, dt_by_ms);
    rt_log("DRAWTIME frame %llu: %u stamps%s, %.2f ms in draws, %d shader pairs", (unsigned long long)DT.frame, n - 1,
           DT.n >= DT_N ? " (more did not fit)" : "", total, na);
    const char *dir = cfg_get("REKARINA_DRAWTIME_DIR");   // the SPIR-V of the 20 dearest pairs' shaders, as <hash>.spv
    for (int k = 0; dir && k < na && k < 20; k++)
        for (int s = 0; s < 2; s++) {
            const GfxShader *sh = s ? agg[k].fs : agg[k].vs;
            uint64_t w = 0;
            const uint32_t *code = sh ? gfx_shader_spirv(sh, &w) : NULL;
            char path[600];
            snprintf(path, sizeof path, "%s/%016llx.spv", dir, (unsigned long long)dt_fnv(sh));
            FILE *f = code ? fopen(path, "wb") : NULL;
            if (f) fwrite(code, 4, (size_t)w, f), fclose(f);
        }
    for (int k = 0; k < na && k < 40; k++)
        rt_log("DRAWTIME %7.3f ms %5u draws  vs %016llx fs %016llx, input ids vs %016llx fs %016llx; %.3f M fragments shaded, %.3f M triangles",
               agg[k].ms, agg[k].n, (unsigned long long)dt_fnv(agg[k].vs), (unsigned long long)dt_fnv(agg[k].fs),
               (unsigned long long)dt_id(agg[k].vs), (unsigned long long)dt_id(agg[k].fs), (double)agg[k].frags / 1e6, (double)agg[k].prims / 1e6);
    for (uint32_t p = 0; p < 1024; p++)
        if (passms[p] > 0.15)
            rt_log("DRAWTIME pass %u: %.3f ms in %u draws; dearest draw %.3f ms, input ids vs %016llx fs %016llx", p, passms[p],
                   passn[p], best[p], (unsigned long long)dt_id(DT.m[dear[p]].vs), (unsigned long long)dt_id(DT.m[dear[p]].fs));
    free(ts), free(st);
}
static _Thread_local const GfxShader *dt_ms;   // a mesh draw's mesh shader, named in place of the vertex shader
static __attribute__((noinline, cold)) void dt_step(const VkExec *ex, uint64_t fr) {   // replay thread
    if (!DT.state) {
        const char *e = cfg_get("REKARINA_DRAWTIME");
        DT.state = -1;
        if (!e || !*e) return;
        if (!strncmp(e, "every:", 6)) {
            DT.every = strtoull(e + 6, NULL, 0);
            if (DT.every < 120) DT.every = 120;
            DT.frame = fr + DT.every;
        } else DT.frame = strtoull(e, NULL, 0);
        VkQueryPoolCreateInfo qi = {.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP,
                                    .queryCount = DT_N};
        if (vkCreateQueryPool(vk_ctx()->device, &qi, NULL, &DT.pool) != VK_SUCCESS) return;
        vkResetQueryPool(vk_ctx()->device, DT.pool, 0, DT_N);
        VkPhysicalDeviceFeatures pf;
        vkGetPhysicalDeviceFeatures(vk_ctx()->phys, &pf);
        qi.queryType = VK_QUERY_TYPE_PIPELINE_STATISTICS;
        qi.pipelineStatistics = VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT | VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT;
        if (!pf.pipelineStatisticsQuery || vkCreateQueryPool(vk_ctx()->device, &qi, NULL, &DT.st) != VK_SUCCESS) DT.st = VK_NULL_HANDLE;
        else vkResetQueryPool(vk_ctx()->device, DT.st, 0, DT_N);
        DT.state = 1;
    }
    if (DT.state == 1 && fr >= DT.frame) {
        DT.frame = fr, DT.pass0 = ex->pass_serial;
        __atomic_store_n(&DT.state, 2, __ATOMIC_RELEASE);
    } else if (DT.state == 2 && fr >= DT.frame + 3) {
        dt_report();
        DT.state = -1;
        if (DT.every) {
            vkResetQueryPool(vk_ctx()->device, DT.pool, 0, DT_N);
            if (DT.st) vkResetQueryPool(vk_ctx()->device, DT.st, 0, DT_N);
            DT.n = 0, DT.frame = fr + DT.every, DT.state = 1;
        }
    }
}
static __attribute__((noinline, cold)) void dt_stamp_(VkExec *ex, int end) {
    static _Thread_local uint32_t prev;   // this thread's stamp before in the same command buffer, 0 none
    uint32_t was = prev;
    const GfxShader *vs = NULL, *fs = NULL, *ms = dt_ms;
    prev = 0, dt_ms = NULL;
    if (was && DT.st) vkCmdEndQuery(ex->cb, DT.st, was);   // before any way out below: a pass must not end with it open
    uint64_t fr = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    if (!vk_par_worker) dt_step(ex, fr);
    if (__atomic_load_n(&DT.state, __ATOMIC_ACQUIRE) != 2 || fr != DT.frame || (end && !was)) return;
    if (DT.n >= DT_N - 1) return;
    int32_t i = plat_inc32(&DT.n);
    if (i >= DT_N) return;
    if (!end) vk_exec_draw_shaders(&vs, &fs);
    DT.m[i] = (DtMark){vs ? vs : ms, fs, (uint32_t)(ex->pass_serial - DT.pass0), 0};
    if (was) DT.m[was].next = (uint32_t)i;
    if (!end) prev = (uint32_t)i;
    vkCmdWriteTimestamp(ex->cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, DT.pool, (uint32_t)i);
    if (!end && DT.st) vkCmdBeginQuery(ex->cb, DT.st, (uint32_t)i, 0);
}
static inline void dt_stamp(VkExec *ex, int end) {
    if (__builtin_expect(DT.state >= 0, 0)) dt_stamp_(ex, end);
}
void vk_exec_drawtime_pass_end(VkExec *ex) { dt_stamp(ex, 1); }

static void op_draw(VkExec *ex, const p_draw *d) {
    c0_binst = (uint32_t)d->base_instance;
    if (d->count <= 0 || !prepare_draw(ex, d->prim, d->count, 0)) return;
    if (!vk_par_worker) vk_exec_frame.draws++;   // a diagnostic count: not written by every chunk's thread
    dt_stamp(ex, 0);   // DEBUG-DRAWTIME
    vk_probe_draw(ex, (uint32_t)d->count, (uint32_t)d->instances);   // DEBUG-PROBE
    grass_log(ex, "arr", d->count, d->instances, d->base_instance, d->first, 0, 0, 0);   // DEBUG-GRASSLOG
    uint32_t inst = d->instances > 0 ? (uint32_t)d->instances : 1, first = (uint32_t)d->first, n = (uint32_t)d->count;
    if (d->prim == NVN_DRAW_PRIMITIVE_QUADS && n >= 4) {   // quads become two triangles each
        uint32_t q = n / 4;
        uint32_t *ix = malloc(sizeof *ix * 6 * q);
        if (!ix) rt_fatal("vk: out of memory");
        for (uint32_t i = 0; i < q; i++) {
            uint32_t v = first + 4 * i, k[6] = {0, 1, 2, 0, 2, 3};
            for (int j = 0; j < 6; j++) ix[6 * i + j] = v + k[j];
        }
        bind_index(ex, ix, sizeof *ix * 6 * q, VK_INDEX_TYPE_UINT32);
        free(ix);
        GPU_COND_BEGIN(ex);
        vkCmdDrawIndexed(ex->cb, 6 * q, inst, 0, 0, (uint32_t)d->base_instance);
        GPU_COND_END(ex);
    } else if (d->prim == NVN_DRAW_PRIMITIVE_LINE_LOOP && n >= 2) {   // a strip that returns to its first vertex
        uint32_t *ix = malloc(sizeof *ix * (n + 1));
        if (!ix) rt_fatal("vk: out of memory");
        for (uint32_t i = 0; i < n; i++) ix[i] = first + i;
        ix[n] = first;
        bind_index(ex, ix, sizeof *ix * (n + 1), VK_INDEX_TYPE_UINT32);
        free(ix);
        GPU_COND_BEGIN(ex);
        vkCmdDrawIndexed(ex->cb, n + 1, inst, 0, 0, (uint32_t)d->base_instance);
        GPU_COND_END(ex);
    } else {
        GPU_COND_BEGIN(ex);
        vkCmdDraw(ex->cb, n, inst, first, (uint32_t)d->base_instance);
        GPU_COND_END(ex);
    }
    ex->recorded++;
}

// Primitive restart of an indexed draw. NVN restarts strips wherever an index equals the SetPrimitiveRestart value;
// Vulkan restarts only at the all-ones value of the bound index type, and only strips and fans without
// primitiveTopologyListRestart. Byte indices are widened to 16 bits, so their restart value becomes 0xffff
// (op_draw_idx). Without restart the 0xffff entries of TOTK's terrain and cliff strips fetch vertex 65535 + base and
// the triangles around them drop out.
static int restart_for(const VkExec *ex, int prim, int itype) {
    if (!ex->prim_restart.enable) return 0;
    switch (vk_pipeline_topology(prim)) {
    case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP: case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP: case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN:
    case VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY: case VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY: break;
    default: return 0;   // lists: a restart index only drops the unfinished primitive
    }
    static const uint32_t all_ones[3] = {0xffu, 0xffffu, 0xffffffffu};
    if (ex->prim_restart.index == all_ones[itype]) return 1;
    warn_once(W_RESTART, "primitive restart index %#x with %d-byte indices is not replayed: strips drawn without restart",
              ex->prim_restart.index, 1 << itype);
    return 0;
}

// DEBUG-DRAWDBG: per draw of the dumped frame into the main depth targets, the bytes the vertex stage reads
static uint64_t dbg_fnv(const uint8_t *p, uint64_t n) {
    uint64_t h = 1469598103934665603ull;
    for (uint64_t i = 0; i < n; i++) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}
static void dbg_draw(VkExec *ex, int count) {
    int vk_dump_active_dbg(void);
    if (!vk_dump_armed || !cfg_env("REKARINA_DRAWDBG") || !ex->depth.img || !vk_dump_active_dbg()) return;
    uint64_t da = ex->depth.img->addr;
    if (da != 0x8000000000ull && da != 0x8001518e00ull) return;
    char line[1024];
    int o = snprintf(line, sizeof line, "DRAWDBG depth %#llx df %d dw %d prog %llu n %d", (unsigned long long)da,
                     (int)ex->pipe.ds.df, (int)ex->pipe.ds.dw, (unsigned long long)(ex->prog ? ex->prog->serial : 0), count);
    o += snprintf(line + o, sizeof line - (size_t)o, " vp %g,%g %gx%g z %g..%g dr %g..%g po %d %g/%g/%g", ex->vp[0][0],
                  ex->vp[0][1], ex->vp[0][2], ex->vp[0][3], ex->vp[0][4], ex->vp[0][5], ex->depth_range[0], ex->depth_range[1],
                  (int)ex->pipe.poly.offset_en, ex->poly_offset.factor, ex->poly_offset.units, ex->poly_offset.clamp);
    for (int s = 0; s < 3; s++) {
        const p_bind_buf *u = &ex->ubo[NVN_STAGE_VS][s];
        if (!u->addr || !u->size) continue;
        uint64_t n = u->size < 0x4000 ? u->size : 0x4000;
        const uint8_t *snap = vk_usnap_bytes(u->addr, n);
        VkMemSpan sp;
        uint64_t hg = vk_mem_resolve(u->addr, n, &sp) && !sp.alloc ? dbg_fnv((const uint8_t *)(uintptr_t)u->addr, n) : 0;
        VkDescriptorBufferInfo sbi;
        uint64_t mx = LIM.ubo_max;
        int live = !vk_usnap_find(u->addr, u->size < mx ? u->size : mx, LIM.ubo_align, &sbi);
        o += snprintf(line + o, sizeof line - (size_t)o, " c%d %#llx+%#llx %s snap %016llx guest %016llx", s + 3,
                      (unsigned long long)u->addr, (unsigned long long)u->size, live ? "LIVE" : "snap",
                      (unsigned long long)(snap ? dbg_fnv(snap, n) : 0), (unsigned long long)hg);
    }
    for (int i = 0; i < 2; i++) {
        const NVNbufferRange *v = &ex->vbuf[i];
        if (!v->address) continue;
        uint64_t n = v->size < (4u << 20) ? v->size : (4u << 20);
        VkMemSpan sp;
        uint64_t hg = vk_mem_resolve(v->address, n, &sp) && !sp.alloc ? dbg_fnv((const uint8_t *)(uintptr_t)v->address, n) : 0;
        o += snprintf(line + o, sizeof line - (size_t)o, " vb%d %#llx+%#llx %016llx", i, (unsigned long long)v->address,
                      (unsigned long long)v->size, (unsigned long long)hg);
    }
    rt_log("%s", line);
}

// DEBUG-GRASSLOG: REKARINA_GRASSLOG=<vs spirv hash>,... with REKARINA_GRASSLOG_FROM=<frame> (default 4400), 40 frames: per draw
// with that vertex shader, the draw's numbers and hashes of the bytes its vertex stage reads (index bytes, vertex
// streams, uniform blocks as the snapshot and guest memory hold them, indirect arguments)
static uint64_t gl_fnv(const uint8_t *p, uint64_t n) {
    uint64_t h = 1469598103934665603ull;
    for (uint64_t i = 0; i < n; i++) h = (h ^ p[i]) * 1099511628211ull;
    return h;
}
static uint64_t gl_guest(uint64_t addr, uint64_t n) {   // 0: not host memory
    VkMemSpan sp;
    if (!addr || !n || !vk_mem_resolve(addr, n, &sp) || sp.alloc || !sp.pool || nvn_gpu_only(addr)) return 0;
    return gl_fnv((const uint8_t *)(uintptr_t)addr, n);
}
static void grass_log(VkExec *ex, const char *kind, int count, int inst, int first, int basev, uint64_t ibuf, int isz,
                      uint64_t ind) {
    static int n = -1;
    static uint64_t want[8], from;
    static const GfxShader *seen_s[64];
    static uint64_t seen_h[64];
    static int nseen;
    if (n < 0) {
        n = 0;
        const char *s = cfg_get("REKARINA_GRASSLOG"), *f = cfg_get("REKARINA_GRASSLOG_FROM");
        from = f && *f ? strtoull(f, NULL, 0) : 4400;
        for (char *x; s && *s && n < 8; s = *x == ',' ? x + 1 : x) {
            want[n++] = strtoull(s, &x, 16);
            if (x == s) break;
        }
    }
    uint64_t fr = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    {
        static int once;
        if (!once && fr >= from) once = 1, rt_log("GRASS first call at frame %llu: %d hashes, vs %p", (unsigned long long)fr, n, (const void *)gl_cur_vs);
    }
    if (!n || !gl_cur_vs) return;
    if (fr < from || fr >= from + 40) return;
    uint64_t h = 0;
    for (int i = 0; i < nseen; i++)
        if (seen_s[i] == gl_cur_vs) h = seen_h[i];
    if (!h) {
        uint64_t words = 0;
        const uint8_t *b = (const uint8_t *)gfx_shader_spirv(gl_cur_vs, &words);
        h = 0xcbf29ce484222325ull;
        for (uint64_t i = 0; b && i < words * 4; i++) h = (h ^ b[i]) * 0x100000001b3ull;
        if (nseen < 64) seen_s[nseen] = gl_cur_vs, seen_h[nseen] = h, nseen++;
    }
    int hit = 0;
    for (int i = 0; i < n; i++) hit |= want[i] == h;
    if (!hit) return;
    char line[2048];
    int o = snprintf(line, sizeof line, "GRASS frame %llu vs %016llx %s n %d inst %d first %d basev %d", (unsigned long long)fr,
                     (unsigned long long)h, kind, count, inst, first, basev);
    if (ibuf && count > 0)
        o += snprintf(line + o, sizeof line - (size_t)o, " ib %#llx %016llx", (unsigned long long)ibuf,
                      (unsigned long long)gl_guest(ibuf, (uint64_t)count * (uint64_t)isz));
    if (ind) {
        VkMemSpan sp;
        const uint32_t *a = vk_mem_resolve(ind, 20, &sp) && !sp.alloc && !nvn_gpu_only(ind) ? (const uint32_t *)(uintptr_t)ind : NULL;
        if (a) o += snprintf(line + o, sizeof line - (size_t)o, " ind %#llx {%u %u %u %d %u}", (unsigned long long)ind, a[0], a[1],
                             a[2], (int)a[3], a[4]);
        else o += snprintf(line + o, sizeof line - (size_t)o, " ind %#llx {device}", (unsigned long long)ind);
    }
    for (int b = 0; b < 16 && o < (int)sizeof line - 120; b++) {
        const NVNbufferRange *v = &ex->vbuf[b];
        if (!v->address || !ex->pipe.vstream[b].stride) continue;
        uint64_t m = v->size < (1u << 20) ? v->size : (1u << 20);
        o += snprintf(line + o, sizeof line - (size_t)o, " vb%d %#llx+%#llx/%u %016llx", b, (unsigned long long)v->address,
                      (unsigned long long)v->size, ex->pipe.vstream[b].stride, (unsigned long long)gl_guest(v->address, m));
    }
    for (int s = 0; s < 18 && o < (int)sizeof line - 120; s++) {
        const p_bind_buf *u = &ex->ubo[NVN_STAGE_VS][s];
        if (!u->addr || !u->size) continue;
        uint64_t m = u->size < 0x10000 ? u->size : 0x10000;
        const uint8_t *snap = vk_usnap_bytes(u->addr, m);
        o += snprintf(line + o, sizeof line - (size_t)o, " c%d %#llx+%#llx s%016llx g%016llx", s + 3,
                      (unsigned long long)u->addr, (unsigned long long)u->size,
                      (unsigned long long)(snap ? gl_fnv(snap, m) : 0), (unsigned long long)gl_guest(u->addr, m));
    }
    rt_log("%s", line);
}

static void op_draw_idx(VkExec *ex, const p_draw_idx *d) {
    c0_binst = (uint32_t)d->base_instance;
    static const uint32_t isize[3] = {1, 2, 4};
    if (d->itype < 0 || d->itype > 2) return warn_once(W_INDEX, "index type %d is unknown: draw skipped", d->itype);
    int restart = restart_for(ex, d->prim, d->itype);
    if (d->count <= 0 || !prepare_draw(ex, d->prim, d->count, restart)) return;
    if (!vk_par_worker) vk_exec_frame.draws++;   // a diagnostic count: not written by every chunk's thread
    dt_stamp(ex, 0);   // DEBUG-DRAWTIME
    dbg_draw(ex, d->count);   // DEBUG-DRAWDBG
    vk_probe_draw(ex, (uint32_t)d->count, (uint32_t)d->instances);   // DEBUG-PROBE
    grass_log(ex, "idx", d->count, d->instances, d->base_instance, d->base_vertex, d->ibuf, (int)isize[d->itype], 0);   // DEBUG-GRASSLOG
    uint64_t bytes = (uint64_t)d->count * isize[d->itype];
    uint32_t first_index = 0;
    VkMemSpan sp;
    if (!vk_mem_resolve(d->ibuf, bytes, &sp)) return warn_once(W_INDEX, "index buffer %#llx is not backed: draws with it are skipped", (unsigned long long)d->ibuf);
    if (d->itype == NVN_INDEX_TYPE_UNSIGNED_BYTE) {   // no uint8 index type here: widen (host-readable backing only)
        if (sp.alloc) return warn_once(W_INDEX, "byte indices in device-local memory: draw skipped");
        vk_mem_count(sp.cls, VK_MUSE_CPU_READ, bytes);
        vk_mem_count(VK_MCLS_SCRATCH, VK_MUSE_IB, 2 * bytes);
        uint16_t *ix = malloc(sizeof *ix * (size_t)d->count);
        if (!ix) rt_fatal("vk: out of memory");
        for (int i = 0; i < d->count; i++) {
            uint8_t v = ((const uint8_t *)(uintptr_t)d->ibuf)[i];
            ix[i] = restart && v == 0xff ? 0xffff : v;
        }
        bind_index(ex, ix, sizeof *ix * (size_t)d->count, VK_INDEX_TYPE_UINT16);
        free(ix);
    } else if (sp.offset % isize[d->itype]) {
        return warn_once(W_INDEX, "index buffer %#llx is not aligned to its index size: draw skipped", (unsigned long long)d->ibuf);
    } else {
        VK_MEM_USE(sp);
        VK_MEM_CENSUS(sp, bytes);
        VkIndexType it = d->itype == NVN_INDEX_TYPE_UNSIGNED_SHORT ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32;
        static int keep = -1;
        if (keep < 0) keep = rt_knob("IB_KEEP", "1");
        uint64_t first = sp.offset / isize[d->itype];
        if (keep && first + (uint64_t)d->count <= UINT32_MAX) {
            uint64_t serial = vk_sync_cb_serial();
            if (ibs_buf != sp.buffer || ibs_type != it || ibs_serial != serial || ibs_cb != ex->cb) {
                ibs_buf = sp.buffer, ibs_type = it, ibs_serial = serial, ibs_cb = ex->cb;
                vkCmdBindIndexBuffer(ex->cb, sp.buffer, 0, it);
                ex->recorded++;
            }
            first_index = (uint32_t)first;
        } else {
            ibs_buf = VK_NULL_HANDLE;
            vkCmdBindIndexBuffer(ex->cb, sp.buffer, sp.offset, it);
            ex->recorded++;
        }
        vk_mem_count(sp.cls, VK_MUSE_IB, bytes);
        VK_MEM_BOUND(sp);
    }
    GPU_COND_BEGIN(ex);
    vkCmdDrawIndexed(ex->cb, (uint32_t)d->count, d->instances > 0 ? (uint32_t)d->instances : 1, first_index, d->base_vertex,
                     (uint32_t)d->base_instance);
    GPU_COND_END(ex);
    ex->recorded++;
    if (d->itype != NVN_INDEX_TYPE_UNSIGNED_BYTE) mvobj_draw(ex, d, sp.buffer, sp.offset);
    vk_actor_draw(ex, d->prim, d->itype, d->count, d->base_vertex, d->instances, d->ibuf, (uint64_t)(uintptr_t)d);
}

// DrawElementsIndirect: the arguments are read by the GPU from the pool buffer (they are often written by an earlier
// dispatch), as nxnative nvn_mtl.m does. The base instance stays out of c0 (0x644): c0 cannot be patched by a transfer
// inside a pass; gl_BaseInstance of the Vulkan draw is the argument's. Byte indices need the count to be widened: skipped.
static void op_draw_idx_ind(VkExec *ex, const p_draw_idx_ind *d) {
    c0_binst = 0;
    if (d->itype != NVN_INDEX_TYPE_UNSIGNED_SHORT && d->itype != NVN_INDEX_TYPE_UNSIGNED_INT)
        return warn_once(W_INDEX, "indirect draw with index type %d: skipped", d->itype);
    VkMemSpan ib, ip;
    if (!vk_mem_resolve(d->ind, sizeof(VkDrawIndexedIndirectCommand), &ip) || ip.offset % 4)
        return warn_once(W_INDIRECT, "indirect draw arguments at %#llx are not backed or not aligned: draws skipped", (unsigned long long)d->ind);
    if (!vk_mem_resolve(d->ibuf, 1, &ib) || ib.offset % (d->itype == NVN_INDEX_TYPE_UNSIGNED_SHORT ? 2 : 4))
        return warn_once(W_INDEX, "index buffer %#llx is not backed or not aligned: indirect draws skipped", (unsigned long long)d->ibuf);
    if (!prepare_draw(ex, d->prim, 0x7fffffff, restart_for(ex, d->prim, d->itype))) return;
    if (!vk_par_worker) vk_exec_frame.draws++;   // a diagnostic count: not written by every chunk's thread
    dt_stamp(ex, 0);   // DEBUG-DRAWTIME
    grass_log(ex, "idx-ind", 0, 0, 0, 0, d->ibuf, d->itype == NVN_INDEX_TYPE_UNSIGNED_SHORT ? 2 : 4, d->ind);   // DEBUG-GRASSLOG
    VK_MEM_USE(ip);
    VK_MEM_USE(ib);
    VK_MEM_CENSUS(ip, sizeof(VkDrawIndexedIndirectCommand));
    VK_MEM_CENSUS(ib, ib.avail);   // an indirect draw's index count is the GPU's: the buffer's rest
    ibs_buf = VK_NULL_HANDLE;
    vkCmdBindIndexBuffer(ex->cb, ib.buffer, ib.offset, d->itype == NVN_INDEX_TYPE_UNSIGNED_SHORT ? VK_INDEX_TYPE_UINT16 : VK_INDEX_TYPE_UINT32);
    GPU_COND_BEGIN(ex);
    vkCmdDrawIndexedIndirect(ex->cb, ip.buffer, ip.offset, 1, sizeof(VkDrawIndexedIndirectCommand));
    GPU_COND_END(ex);
    ex->recorded += 2;
    vk_mem_count(ip.cls, VK_MUSE_IND, sizeof(VkDrawIndexedIndirectCommand));
    VK_MEM_BOUND(ip);
    VK_MEM_BOUND(ib);
}

#ifdef GAME_NS2
// ---- NVN2 geometry and mesh draws (GAME_NS2)
// Programs with a geometry stage (vertex, geometry, fragment) and NVN2's task and mesh programs (task optional, mesh,
// fragment) are drawn with pipelines built whole by vk_pipeline_stages: the graphics pipeline library path above knows
// vertex and fragment stages only. The geometry stage runs as Vulkan's own (MacNativeGames and seedds/nxnative run it as
// compute because Metal has none); task and mesh shaders run through VK_EXT_mesh_shader. Shaders are translated
// synchronously and pipelines built on the draw's thread, so these draws are never skipped for a missing pipeline.
// REKARINA_FOLIAGE_SHADOW_CULL=<layer>[f] (0 to 3; 3 turns it off): the foliage's mesh draws into the sun's shadow
// cascades from this array layer on drop one side of their cards ("f": the front faces, else the back faces). The game
// draws them double-sided, and stacks of alpha-tested cards seen from the sun reach about 1,000 million fragments in one
// draw of the far cascade. The cascades hold nothing but foliage (buildings, terrain and trunks are in the static map),
// and a card is one plane: the cards whose culled side faces the sun cast no shadow at all, so from cascade 1 (about
// 10 m) on every tree's and bush's shadow lost about half its cards, lighter and full of holes (players: shorter shadow
// distance than other ports). Off by default on NVIDIA, where it bought no measurable frame time (vk_exec_draw.c
// foliage_shadow_default); layer 1 elsewhere. Cull mode is dynamic state, so this needs no other pipeline.
static int foliage_shadow_default(int other) { return hw_pol.foliage_shadow_off ? 3 : other; }
static void foliage_shadow_cull(const VkExec *ex, VkPipeState *s) {
    static int from = -1, face;
    if (from < 0) {
        const char *e = cfg_get("REKARINA_FOLIAGE_SHADOW_CULL");
        from = e && *e ? atoi(e) : foliage_shadow_default(1);
        face = e && strchr(e, 'f') ? NVN_FACE_FRONT : NVN_FACE_BACK;
    }
    if (!ex->color[0].image && ex->depth.image && (int)ex->depth.base_layer >= from && s->poly.cull == NVN_FACE_NONE)
        s->poly.cull = (unsigned)face;
}

// REKARINA_FOLIAGE_SHADOW_VRS (0 to 3; 3 turns it off): the foliage's mesh draws in the shadow cascades from this array
// layer on shade one fragment per 2x2 pixels. A leaf's alpha test then runs a quarter as often, and its cut-out is
// decided per 2x2 block of texels: blocky leaf shadows from cascade 2 (about 32 m) on, and since the game fits its
// cascades to the view every frame, the blocks land elsewhere on the leaves in each frame while the camera moves, and
// on every sway of a leaf: the far trees' shadows flickered more (measured: docs/oot-notes.md, "Foliage shadows").
// Off by default on NVIDIA (foliage_shadow_default), layer 2 elsewhere. A mesh pipeline has the rate as dynamic state,
// so every mesh draw sets it; its stand-in linked from libraries (vk_pipeline.c mesh_fast) has it static, one pixel, and
// a rate set after its bind would be undefined, on the draws after it too.
static void mesh_shading_rate(VkExec *ex) {
    static PFN_vkCmdSetFragmentShadingRateKHR fn;
    static int looked, from;
    if (!looked) {
        looked = 1;
        const char *e = cfg_get("REKARINA_FOLIAGE_SHADOW_VRS");
        from = e && *e ? atoi(e) : foliage_shadow_default(2);
        if (vk_ctx()->has_vrs)
            fn = (PFN_vkCmdSetFragmentShadingRateKHR)vkGetDeviceProcAddr(vk_ctx()->device, "vkCmdSetFragmentShadingRateKHR");
    }
    if (!fn || (mesh_info && mesh_info->stand_in)) return;
    rec_shading_rate(fn, ex->cb, !ex->color[0].image && ex->depth.image && (int)ex->depth.base_layer >= from ? 2 : 1);
    ex->recorded++;
}

// REKARINA_MESH_TASK=auto|0|1: whether draws through a task shader are drawn (OoT's short grass). On AMD's Windows
// driver (seen on the RDNA 2 branch, 2026.04.17) such a draw under a GPU render condition stops the GPU or ends in an
// access violation inside amdvlk64.dll; mesh_task_cond draws them without the condition there, so auto draws them
// everywhere (until 2026-11-15 auto left them out on that driver: the short grass was missing).
// REKARINA_MESH_TASK_COND=auto|0|1: whether a draw through a task shader stays under the game's GPU render condition.
// On AMD's Windows driver a task-shader draw inside conditional rendering stops the GPU or crashes the driver (the
// breadcrumb of the lost device was a direct mesh draw under a condition); outside one it draws (2026-11-15, the
// integrated Radeon: the short grass shows, no fault in the runs). auto: no condition for those draws on that driver
// (the grass the game's occlusion query would cull is drawn anyway: a little more GPU work), the condition elsewhere.
static _Thread_local int task_draw;   // prepare_stages: the draw being prepared runs a task shader
static int mesh_task_cond(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = cfg_get("REKARINA_MESH_TASK_COND");
        on = e && *e && strcmp(e, "auto") ? atoi(e) != 0 : hw_pol.mesh_task_cond;
        if (!on) rt_log("vk_exec: draws through task shaders are drawn outside the game's render conditions (REKARINA_MESH_TASK_COND)");
    }
    return on;
}

// DEBUG-MESHCOND: REKARINA_MESH_COND=0 (a test, off by default): every mesh draw, not only those through a task shader,
// is drawn outside the game's GPU render condition, for the lost devices on AMD's Windows driver in the scene's draw
// stretch (the breadcrumb of the first such loss was a direct mesh draw under a condition, 2026-11-14).
static int mesh_cond(void) {
    static int on = -1;
    if (on < 0) {
        on = rt_knob("MESH_COND", "1");
        if (!on) rt_log("vk_exec: every mesh draw is drawn outside the game's render conditions (REKARINA_MESH_COND=0)");
    }
    return on;
}

static int mesh_task_draws(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = cfg_get("REKARINA_MESH_TASK");
        on = e && *e && strcmp(e, "auto") ? atoi(e) != 0 : 1;
        if (!on) rt_log("vk_exec: draws through task shaders are left out (REKARINA_MESH_TASK=0): the short grass is missing");
    }
    return on;
}

static int stages_has(VkExec *ex, int st) {
    const uint8_t *ctl, *code;
    uint32_t len;
    return ex->prog && find_stage(ex->prog, st, &ctl, &code, &len);
}

// mesh: 0 vertex (and geometry) and fragment stages, 1 task and mesh stages, 2 an emulated mesh draw (mesh_emulate):
// prep_emu_vs and the fragment stage, the vertices bound by the caller.
static _Thread_local const GfxShader *prep_emu_vs;
static int prepare_stages(VkExec *ex, int mesh, int prim, int restart) {
    if (ex->render_disabled) {
        void vk_oqlog_skip(VkExec *ex);
        vk_oqlog_skip(ex);   // DEBUG-OQLOG
        return 0;
    }
    cb_res(ex);
    dummies_init();
    if (ex->pass_noatt) {   // as prepare_draw
        uint32_t w, h;
        vk_exec_noatt_dims(ex, &w, &h);
        if (ex->in_pass && (w > ex->pass_w || h > ex->pass_h)) vk_exec_pass_end(ex);
        if (!ex->in_pass) ex->rt_resolved = 0;
    }
    if (!ex->in_pass) ex->dirty |= VK_EXEC_DIRTY_VIEWPORT | VK_EXEC_DIRTY_SCISSOR;
    vk_exec_pass_begin(ex);
    VkRect2D sc = vk_exec_scissor(ex);
    if (!sc.extent.width || !sc.extent.height) return 0;
    if (!ex->prog) return vk_exec_oq_draw_lost(ex), warn_once(W_PROGRAM, "a draw without a bound program is skipped"), 0;
    int h0, h1, h2;
    const GfxShader *sh[3];
    uint64_t sec1 = sec_begin();
    // a shader not translated yet is translated beside the replay and the draw left out meanwhile, as its pipeline
    // is built beside (vk_pipeline.c mesh_queue): neither wait belongs on the replay thread
    int w0 = 0, w1 = 0, w2 = 0;
    if (mesh == 2) {
        sh[0] = prep_emu_vs, sh[1] = NULL, h0 = h1 = 1;
        sh[2] = shader_for(ex, NVN_STAGE_FS, &h2, &w2, 0);
    } else {
        sh[0] = shader_for(ex, mesh ? NVN_STAGE_TS : NVN_STAGE_VS, &h0, &w0, 0);
        sh[1] = shader_for(ex, mesh ? NVN_STAGE_MS : NVN_STAGE_GS, &h1, &w1, 0);
        sh[2] = shader_for(ex, NVN_STAGE_FS, &h2, &w2, 0);
    }
    sec_end(SEC_SHADER_MESH, sec1);
    if (w0 || w1 || w2) return skip_hole(ex, &ex->pipe), left_out(LO_MESH_SHADER, ex->prog->serial, NULL), vk_exec_oq_draw_lost(ex), 0;
    if (mesh == 2 ? !sh[0] || (h2 && !sh[2]) : !h1 || !sh[1] || (h0 && !sh[0]) || (h2 && !sh[2]) || (!mesh && !sh[0])) {
        static uint8_t once[2];
        if (!__atomic_exchange_n(&once[mesh & 1], 1, __ATOMIC_RELAXED))
            rt_log("vk_exec: a %s draw without its shaders (%s %s, %s %s, fragment %s): skipped (logged once)",
                   mesh ? "mesh" : "geometry", mesh ? "task" : "vertex", !h0 ? "-" : sh[0] ? "ok" : "failed",
                   mesh ? "mesh" : "geometry", !h1 ? "-" : sh[1] ? "ok" : "failed", !h2 ? "-" : sh[2] ? "ok" : "failed");
        return vk_exec_oq_draw_lost(ex), 0;
    }
    if (skip_sh(sh[0]) || skip_sh(sh[1]) || skip_sh(sh[2])) return 0;   // DEBUG-SKIPSH
    if (mesh == 1 && sh[0] && !mesh_task_draws()) return vk_exec_oq_draw_lost(ex), 0;
    task_draw = mesh == 1 && sh[0];
    // DEBUG-DEPTHNDC: REKARINA_DEPTH_NDC=shader: the last stage before the rasterizer (the mesh shader; the geometry
    // shader, else the vertex shader; the emulated mesh draw's vertex shader) converts the depth itself where its twin
    // could be made (gfx_shader.c ndc_twin_make): the twin is drawn, without negativeOneToOne
    int last = mesh == 1 || (mesh == 0 && sh[1]) ? 1 : 0;
    const GfxShader *ndc = gfx_mesh_ndc_shader() ? gfx_shader_ndc_twin(sh[last]) : NULL;
    // DEBUG-SHADOWCLAMP: a cascade draw without the device's clamp takes the twin that holds the depth at the near plane
    int scm = shadow_clamp_mode(ex);
    const GfxShader *held = scm == 2 ? gfx_shader_near_twin(sh[last], ndc != NULL) : NULL;
    if (held) sh[last] = held;
    else if (ndc) sh[last] = ndc;
    VkPipeState s = ex->pipe;
    s.vs = mesh == 1 ? NULL : sh[0], s.fs = sh[2];
    if (dc_on > 0) draw_crumb_shaders(ex, mesh == 1, sh[0], sh[1], sh[2]);   // the draw marks' record (vk_exec_op_draw)
    if (mesh == 1) c3_probe(ex, NVN_STAGE_TS, sh[0]), c3_probe(ex, NVN_STAGE_MS, sh[1]), c3_pair(ex, sh);   // DEBUG-C3PROBE
    c3_probe(ex, NVN_STAGE_FS, sh[2]);   // DEBUG-C3PROBE
    if (mesh) foliage_shadow_cull(ex, &s);
    if (mesh == 1) vk_dlaa_pjitter(ex, NVN_STAGE_MS);
    if (mesh != 2) vk_dlaa_ubodump(ex, sh[0], sh[1], sh[2], mesh);
    s.feedback = 0;
    tc_n = 0;   // (no mesh draw of the scene writes the depth it reads: docs/oot-notes.md, 2026-12-29)
    {   // DEBUG-FBDRAWS
        static int on = -1;
        if (on < 0) on = rt_knob("FEEDBACK_LOG", "0") != 0;
        if (on && sh[2]) { const uint32_t fm = feedback_scan(ex, sh[2]); feedback_count(ex, fm, fm & ex->fb_dirty, 1); feedback_told(ex, sh[2], &s); }
        else if (on) feedback_count(ex, 0, 0, 1);
    }
    s.prim = (uint8_t)prim;
    s.depth_minus_w = (uint8_t)(nvn_depth_minus_w() != 0 && !ndc);   // DEBUG-DEPTHNDC: a twin converts it itself
    if (scm == 1 || held) s.depth_clamp = 0;                         // DEBUG-SHADOWCLAMP
    s.y_flip = 1;
    s.prim_restart = (uint8_t)(restart != 0);
    const VkPipeInfo *info = NULL;
    sec1 = sec_begin();
    VkPipeline p = vk_pipeline_stages(&s, sh, mesh, &info);
    sec_end(SEC_PIPE_MESH, sec1);
    if (mesh == 1) mesh_info = (VkPipeInfo *)info;
    if (!p && vk_pipeline_stages_pending())
        return skip_hole(ex, &ex->pipe), left_out(LO_MESH_PIPE, ex->prog->serial, sh[1] ? sh[1] : sh[0]), vk_exec_oq_draw_lost(ex), 0;
    if (!p || !info) return vk_exec_oq_draw_lost(ex), warn_once(W_PIPELINE, "a geometry or mesh pipeline could not be created: draws with it are skipped"), 0;
    bind_pipeline(ex, VK_PIPELINE_BIND_POINT_GRAPHICS, p);
    sun_slope_take(ex, sh[2]);
    if (mesh == 2) {   // its vertex input and topology are static: the dynamic state is set without them, and forgotten after
        extern _Thread_local int vk_pipeline_topo_static;   // vk_pipeline.c vk_pipeline_set_dynamic
        VkPipeState d = s;
        d.vs = NULL;
        vk_pipeline_topo_static = 1;
        vk_pipeline_sun_bias = ex->sun_slope != 0.0f;
        vk_pipeline_set_dynamic(ex->cb, &d);
        vk_pipeline_sun_bias = 0;
        vk_pipeline_topo_static = 0;
        ex->recorded++;
        B.st_valid = 0;
    } else if (!B.st_valid || rk_neq(&B.st, &s, sizeof s)) {
        uint64_t sec1 = sec_begin();
        vk_pipeline_sun_bias = ex->sun_slope != 0.0f;
        vk_pipeline_set_dynamic(ex->cb, &s);
        vk_pipeline_sun_bias = 0;
        sec_end(SEC_SET_DYN, sec1);
        ex->recorded++;
        B.st = s, B.st_valid = 1;
    }
    record_fixed(ex);
    bind_resources(ex, info);
    if (!mesh) bind_vertex_buffers(ex);
    if (vk_dump_armed && mesh != 2) {   // listed with the task (else mesh, else geometry) shader in the vertex column, prim 100 + mesh
        VkPipeState d = s;
        d.vs = mesh ? (sh[0] ? sh[0] : sh[1]) : sh[0];
        d.prim = (uint8_t)(100 + mesh);
        vk_dump_draw(ex, &d, p, info);
        if (mesh && sh[0]) { d.vs = sh[1], d.prim = 102; vk_dump_draw(ex, &d, p, info); }   // and the mesh shader
    }
    vk_exec_oq_draw(ex);
    return 1;
}

// DrawMeshTasks(first, count) and DrawMeshTasksIndirect: vkCmdDrawMeshTasksEXT with count workgroups along x. NVN2
// numbers them from first, which the translated task (or task-less mesh) shader adds to its workgroup number from c0
// (VK_C0_MESH_FIRST). The indirect record is NVN's {count, first} (assumed, nvn_obj.h p_draw_mesh_ind): its count is
// copied on the GPU into a {count, 1, 1} argument before the pass, and first is taken as 0 (said once).
// DEBUG-MESHCOUNT: REKARINA_MESHCOUNT=<frame>: for 40 frames from <frame>, the {count, first} each DrawMeshTasksIndirect
// record held when the GPU copied it, read back at the fence and logged per frame (record address and count).
// REKARINA_MESHCOUNT=first: the 40 frames from the first such copy of the run (a scene's first frames, where the
// records may not have been filled yet). Both count copy paths record: the batch (mesh_ind_copy) and the one per draw.
// With REKARINA_MESHCOUNT_PROG a batched copy carries the program and pass width of the draw that started its batch,
// not its own draw's: REKARINA_MESH_BATCH=0 names each draw's own.
typedef struct { uint64_t frame, ind, prog; uint32_t w, h; } McMeta;
static VkBuffer mc_buf;
static VmaAllocation mc_alloc;
static uint32_t *mc_map;
static McMeta mc_meta[8192];
static uint32_t mc_next;
static uint64_t mc_from;
typedef struct { uint32_t lo, hi; } McJob;
static void mc_done(void *arg) {
    McJob *j = arg;
    char line[1600];
    int o = 0;
    uint64_t fr = ~0ull;
    for (uint32_t i = j->lo; i < j->hi; i++) {
        uint32_t k = i % 8192;
        if (mc_meta[k].frame != fr || o > 1400) {
            if (o) rt_log("%s", line);
            fr = mc_meta[k].frame;
            o = snprintf(line, sizeof line, "MESHCOUNT frame %llu:", (unsigned long long)fr);
        }
        const uint32_t *w = mc_map + (size_t)k * 16;
        o += snprintf(line + o, sizeof line - (size_t)o, " %llx=%u/%u", (unsigned long long)mc_meta[k].ind, w[0], w[1]);
        if (cfg_env("REKARINA_MESHCOUNT_PROG"))   // the draw's program and the pass's width
            o += snprintf(line + o, sizeof line - (size_t)o, "(p%llu,%u)", (unsigned long long)mc_meta[k].prog, mc_meta[k].w);
        if (cfg_env("REKARINA_MESHCOUNT_WIDE"))   // the record's next 14 words too
            for (int q = 2; q < 16; q++) o += snprintf(line + o, sizeof line - (size_t)o, "%c%x", q == 2 ? '[' : ' ', w[q]);
        if (cfg_env("REKARINA_MESHCOUNT_WIDE")) o += snprintf(line + o, sizeof line - (size_t)o, "]");
    }
    if (o) rt_log("%s", line);
    free(j);
}
static uint32_t mc_sub_lo;
static uint64_t mc_sub_fence;
static void mc_record(VkExec *ex, VkBuffer src, VkDeviceSize off, uint64_t ind, uint64_t avail) {
    static int on = -1;
    uint64_t fr = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    if (on < 0) {
        const char *e = cfg_get("REKARINA_MESHCOUNT");
        on = e && *e;
        mc_from = !on ? 0 : !strcmp(e, "first") ? fr : strtoull(e, NULL, 0);
        if (on) rt_log("MESHCOUNT: the counts of indirect mesh draws are logged for 40 frames from frame %llu", (unsigned long long)mc_from);
    }
    if (!on || fr < mc_from || fr >= mc_from + 40) return;
    if (!mc_buf) {
        VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = 8192 * 64,
                                 .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT};
        VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                                      .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT};
        VmaAllocationInfo info;
        if (vmaCreateBuffer(vk_ctx()->vma, &bi, &ai, &mc_buf, &mc_alloc, &info) != VK_SUCCESS) { on = 0; return; }
        mc_map = info.pMappedData;
    }
    if (mc_sub_fence != ex->fence) {   // a submission's records go to one callback at its fence
        if (mc_sub_fence && mc_next != mc_sub_lo) {
            McJob *j = malloc(sizeof *j);
            *j = (McJob){mc_sub_lo, mc_next};
            vk_completion_add(mc_sub_fence, mc_done, j);
        }
        mc_sub_fence = ex->fence, mc_sub_lo = mc_next;
    }
    uint32_t k = mc_next++ % 8192;
    mc_meta[k] = (McMeta){fr, ind, ex->prog ? ex->prog->serial : 0, ex->pass_w, ex->pass_h};
    VkBufferCopy cp = {off, (VkDeviceSize)k * 64, avail >= 64 ? 64 : 8};
    vkCmdCopyBuffer(ex->cb, src, mc_buf, 1, &cp);
    ex->recorded++;
}

// Indirect mesh draws: NVN's record is {count, first}, Vulkan's {x, y, z}, so the count is copied into a {count, 1, 1}
// of scratch memory first, outside the pass, between full barriers. One draw at a time that ended the pass and drained
// the GPU three times per draw (~60 foliage draws a frame in the forest: ~180 full barriers). The counts cannot change
// within a stretch of the command stream that writes no memory (vk_exec_op_quiet: a culling dispatch that fills them
// comes with the game's barrier, which ends the stretch), so the first indirect mesh draw of a stretch copies the counts
// of every indirect mesh draw up to the stretch's end at once and the others draw without leaving the pass. The
// samples-passed counter's resets and reports between the draws record no write of memory and leave the stretch open
// (vk_exec.c vk_exec_op_counter_only). REKARINA_MESH_BATCH=0: one copy per draw.
// The batch has no fixed size: it holds every indirect mesh draw of the stretch. It held 256 records at most, and a
// stretch that stays open across the counter's resets and reports can hold more; the draw after them then missed it
// and started a batch of its own, which ends the pass in the middle of an occlusion query's draws. The query was cut
// in two, a render condition taken from such a query is unknown, and an unknown condition draws. A tester's GTX 1650
// (2.0.11-rc.21) had "several queries" at 0.1 to 0.5 a frame in an indoor place, and a bright fog over the field for
// a frame or two every few seconds that went with REKARINA_MESH_IND_COUNTERS=0; the field's 300-frame averages stayed
// at 0.0, which a cut once in a few seconds does not move. The draws run in the order the batch walked them, so the
// lookup starts after the last one found. A record that is not backed is kept too, without a buffer: its draw is
// skipped without a batch of its own.
typedef struct { uint64_t ind; VkBuffer b; VkDeviceSize o; const uint32_t *p; } MeshInd;
static MeshInd *mesh_ind;
static int nmesh_ind, cmesh_ind, mesh_ind_next, mesh_ind_most;
static uint64_t mesh_ind_window;
static _Thread_local const uint32_t *mesh_ind_args;   // the {count, 1, 1} the last find or copy gave, as the CPU sees it

static int mesh_ind_find(uint64_t ind, VkBuffer *b, VkDeviceSize *o) {
    if (mesh_ind_window != vk_exec_mi_window) return 0;
    for (int k = 0, i = mesh_ind_next; k < nmesh_ind; k++, i = i + 1 < nmesh_ind ? i + 1 : 0)
        if (mesh_ind[i].ind == ind) {
            mesh_ind_next = i + 1 < nmesh_ind ? i + 1 : 0;
            *b = mesh_ind[i].b, *o = mesh_ind[i].o, mesh_ind_args = mesh_ind[i].p;
            return 1;
        }
    return 0;
}

void vk_exec_mesh_ind_wrote(uint64_t lo, uint64_t hi) {
    if (mesh_ind_window != vk_exec_mi_window) return;
    for (int i = 0; i < nmesh_ind; i++)
        if (mesh_ind[i].ind < hi && mesh_ind[i].ind + 8 > lo) mesh_ind[i].ind = ~0ull;
}

// The copy of one record's count into a fresh {count, 1, 1}. 0 when the record is not backed (the draw is skipped).
static int mesh_ind_copy(VkExec *ex, uint64_t ind, VkBuffer *ib, VkDeviceSize *io) {
    VkMemSpan ip;
    if (!vk_mem_resolve(ind, 8, &ip) || ip.offset % 4) return 0;
    static const uint32_t init[3] = {0, 1, 1};
    uint8_t *at = scratch(ex, sizeof init, ib, io);
    memcpy(at, init, sizeof init);
    mesh_ind_args = (const uint32_t *)at;
    VK_MEM_USE(ip);
    VK_MEM_CENSUS(ip, 8);
    VkBufferCopy cp = {ip.offset, *io, 4};
    vkCmdCopyBuffer(ex->cb, ip.buffer, *ib, 1, &cp);
    mc_record(ex, ip.buffer, ip.offset, ind, ip.avail);   // DEBUG-MESHCOUNT
    VK_MEM_BOUND(ip);
    ex->recorded++;
    return 1;
}

static void emu_barrier_on(VkCommandBuffer cb, VkPipelineStageFlags2 src, VkAccessFlags2 sa, VkPipelineStageFlags2 dst,
                           VkAccessFlags2 da);   // below, with the emulated mesh draws
// The barrier after a batch's copies of the counts: only the draws' indirect reads wait for them, not the work after
// them (a full barrier there drained the GPU once more each batch; the full one before the copies stays). That full
// one already orders everything before it, attachments included, ahead of the pass the draws begin, and the copies
// write only the count ring: the callers mark it (relaxed_at) so that pass begins with no barrier of its own, where it
// took a full one ~7 times a frame in the benchmark tour (2026-12-18).
static void mesh_ind_counts_ready(VkExec *ex) {
    emu_barrier_on(ex->cb, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
    ex->recorded++;
}
// The counts of the indirect mesh draws from the current op to the end of its stretch, behind one barrier pair.
// A record that two draws of the stretch share is copied twice (the same count): looking for it among the copies made
// would cost the walk a search per draw.
static void mesh_ind_batch(VkExec *ex) {
    nmesh_ind = mesh_ind_next = 0;
    mesh_ind_window = vk_exec_mi_window;
    // the bytes written by the ops the batch went over (vk_exec_op_mesh_ind_over): a draw behind one whose record lies
    // there ends the batch, and copies its count at its own place
    enum { MI_WROTE = 64 };
    uint64_t wlo[MI_WROTE], whi[MI_WROTE];
    int nw = 0;
    vk_crumb(ex->cb, VK_CRUMB_MESHCNT, vk_exec_frame.mesh_batches);   // DEBUG-COPYCRUMB
    for (const op_hdr *h = vk_exec_cur_op; h;) {
        if (h->op == OP_JUMP) { h = (const op_hdr *)(uintptr_t)((const p_jump *)nvn_op_payload(h))->target; continue; }
        if (h->size < sizeof *h || (h->size & 7) || h->op >= OP_COUNT_) break;
        uint64_t lo, hi;
        int over = vk_exec_op_mesh_ind_over(h, &lo, &hi);
        if (!over || (over == 2 && nw == MI_WROTE)) break;
        if (over == 2) wlo[nw] = lo, whi[nw++] = hi;
        if (h->op == OP_DRAW_MESH_IND) {
            if (nmesh_ind == cmesh_ind) {
                cmesh_ind = cmesh_ind ? cmesh_ind * 2 : 512;
                mesh_ind = realloc(mesh_ind, sizeof *mesh_ind * (size_t)cmesh_ind);
                if (!mesh_ind) rt_fatal("vk: out of memory (indirect mesh draw counts)");
            }
            uint64_t ind = ((const p_draw_mesh_ind *)nvn_op_payload(h))->ind;
            int written = 0;
            for (int i = 0; i < nw; i++) written |= ind < whi[i] && ind + 8 > wlo[i];
            if (written) break;
            VkBuffer b = VK_NULL_HANDLE;
            VkDeviceSize o = 0;
            if (!mesh_ind_copy(ex, ind, &b, &o)) b = VK_NULL_HANDLE;
            mesh_ind[nmesh_ind++] = (MeshInd){ind, b, o, b ? mesh_ind_args : NULL};
        }
        h = nvn_op_next(h);
    }
    vk_crumb(ex->cb, VK_CRUMB_MESHCNT_END, vk_exec_frame.mesh_batches);   // DEBUG-COPYCRUMB
    vk_exec_frame.mesh_batches++;
    if (nmesh_ind > 256 && nmesh_ind > mesh_ind_most + mesh_ind_most / 4) {   // more than the old batch held; again at +25 %
        mesh_ind_most = nmesh_ind;
        rt_log("vk_exec: indirect mesh draws: a count batch of %d draws, the most so far (one stretch of draws between barriers)",
               nmesh_ind);
    }
}

// ---- mesh draws on a GPU without VK_EXT_mesh_shader
// The mesh shader runs as a compute kernel (GFX_STAGE_MSC, tools/xlate MeshStageWrapper.GenerateAsCompute), one
// workgroup a meshlet, with the mesh stage's resources; it writes the meshlets' vertices and triangles into the
// emulation buffer (vk.h VK_MESH_EMU_*) and the indexed draw's arguments into its head, and an indexed indirect draw
// reads them back through gfx_shader_meshc_vs and the program's fragment shader. One buffer for every such draw, so
// each one ends the render pass, waits for the previous draw's reads and starts the pass again: slow, but the foliage
// is there. Not yet: draws with a task shader (the short grass), point and line meshes, per-primitive attributes. The
// draw itself runs under the game's GPU render condition (the kernels always run). REKARINA_MESH_EMULATE=auto (on where the device has no mesh shaders and has
// buffer device addresses), 1 (also where it has them: the check against the real mesh path), 0 off.
static VkBuffer emu_buf;
static VmaAllocation emu_alloc;
static uint64_t emu_addr;
static int emu_failed;
static _Thread_local const char *emu_step;   // the step of an emulated draw this thread records (the crash record)

uint64_t vk_mesh_emu_address(void) { return __atomic_load_n(&emu_addr, __ATOMIC_ACQUIRE); }
const char *vk_exec_crash_step(void) { return emu_step; }

// The kernels take the emulation buffer's address as a run-time value (translator patch 0045): pushed before each
// dispatch into their layout's push constants (vk_pipeline.c layout_get, Bindings.emu). The two constants the runtime
// patched into the module before came out with the high word lost on AMD's driver for RDNA 1 and 2: the mesh kernel's
// first read of a task's launch count went to the buffer + 0x1000 with the high word all ones, and the device was lost
// at the first emulated frame (an RX 5700 XT, the integrated Radeon with REKARINA_MESH_EMULATE=1; 2026-11-21).
static void emu_push_address(VkExec *ex, const VkPipeInfo *pi, VkDeviceSize slot) {
    uint64_t a = __atomic_load_n(&emu_addr, __ATOMIC_ACQUIRE) + slot;
    uint32_t w[2] = {(uint32_t)a, (uint32_t)(a >> 32)};
    vkCmdPushConstants(ex->cb, pi->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, VK_MESH_EMU_PUSH_BYTES, w);
}

static int mesh_emu_wanted(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = cfg_get("REKARINA_MESH_EMULATE");
        int force = e && *e == '1', off = e && *e == '0';
        on = !off && vk_ctx()->has_buffer_device_address && (force || !vk_pipeline_mesh_on());
        if (on) rt_log("vk_exec: mesh draws run emulated: the mesh shader as compute, the meshlets drawn as indexed triangles%s",
                       force ? " (REKARINA_MESH_EMULATE=1)" : " (the device has no mesh shaders)");
    }
    return on;
}

int vk_exec_mesh_emulated(void) { return mesh_emu_wanted(); }
static int mesh_emu_tasks(void);
// Every mesh draw of triangles runs emulated: a plant's depth pass and its colour pass alike.
int vk_exec_mesh_triangles_emulated(void) { return mesh_emu_wanted() || mesh_emu_tasks() == 2; }

// REKARINA_MESH_EMULATE=tasks: on a card that has mesh shaders, only the draws through a task shader run emulated (the
// task and mesh kernels, the meshlets drawn as indexed triangles); mesh draws without a task keep the card's own mesh
// shaders. auto (hw_pol.mesh_task_emu): so on AMD's Windows driver for Navi 21 to 23 (RX 6600 to 6950 XT). On those
// cards the device was lost with the GPU stopped right after the count copies of the foliage's indirect mesh draws
// (the breadcrumb "the end of mesh draw count copies" in all four losses of an RX 6800's report, 2026-11-26, three on
// rc.5 and one on rc.6, the forest and the field), and on RX 6600s in the village with the camera turned to the
// mountain. Another port of the same game (Longshot, gpu/vk/mesh_mode.h task_mesh_fallback_default and the
// task_mesh_fallback rule of gpu/vk/device_policy.h) found the same: AMD's driver timed out on the native task + mesh
// path of those chips (an RX 6800 XT lost the device within minutes where the compute path played 25 minutes; an
// RX 6600 at the session's first task + mesh draws), and draws them through compute there by default. The integrated
// RDNA 2 here drew the short grass with its own task shaders without a loss (2026-11-15), so it is not in the list.
// Cost: a dispatch, a barrier and a draw for each such draw, outside the parallel recording stretches
// (vk_exec.c par_try); the kernels are translated and their pipelines built the first time a task draw needs them,
// the draw skipped until then. 0: no emulation (the native task path).
// rc.7 sent only the task draws there, and the same RX 6800 then lost the device twice in the forest at a plain
// indirect mesh draw without a task shader, under a GPU condition (program 4047, ms 26b35affbec03a57, both rc.7 runs of
// Jin's report, 2026-11-26): so on these chips every triangle mesh draw runs emulated (2, "meshes"), as the RX 5000
// cards' do; "tasks" (1) keeps the rc.7 rule as a test value. RedTunic draws every mesh draw of those chips through
// compute too. Mode 2 is also RADV's below RDNA 4 (hw_policy.c, the light tile pass's mesh draw hung RDNA 3 there).
// Mode 5, NVIDIA's default (mesh_emu_tasks): the triangle mesh draws on the card's own mesh shaders or emulated as mode 2
// does, chosen once by the scene's pixels for each streaming multiprocessor. The emulation draws the same triangles
// for 25 to 35 % less GPU time where the mesh draws weigh (the field, the forest, the village): an RTX 5070 at 1440
// 5.3 against 6.4 ms in the field's passes, a GTX 1650 at 1080 (a tester, 2.0.12-rc.12) 14.9 against 22.0 ms, which
// took its tour from 42.3 to 44.0 fps and its 1 % low from 32.3 to 35.2. It costs the processor a dispatch and a draw
// more each, recorded in the draw stretches' chunks (vk_exec_par_emu, narrow barriers): where the processor is the limit
// the RTX 5070 at 1440 came out even (two ABBA tours, 93.6 against 93.8 fps, n62/pm1 and me16). The fps gain is where
// the GPU is the limit, so a GPU with room for its scene keeps its own mesh shaders and one short of it takes the
// emulation, whose kernels and buffer are made only then.
// The scene's area: the largest pass with a colour and a depth target (vk_exec_scene_area), once it has held for
// MESH_AUTO_STABLE presents (the title draws the scene behind it). A multiprocessor's work differs by generation
// (shader cores and clock): Turing 1, Ampere 0.75, Ada 1, Blackwell 1.1. At MESH_AUTO_PX pixels or more for each
// (REKARINA_MESH_AUTO_PX), the emulation: the RTX 5070 (48) gives 70,000 at 1440 and 157,000 at 2160, the GTX 1650 (14)
// 148,000 at 1080. Turing was 0.5 by its shader cores until a tester's RTX 2060 (30) at 1080, 138,000 at that weight,
// ran faster on its own mesh shaders (2.0.12-rc.13), while the GTX 1650's emulation took its field from 22.0 to 14.9 ms:
// at 1 the first stays at 69,000 and the second at 148,000. Without the count (a driver without
// VK_NV_shader_sm_builtins) the card's own.
// The choice is made on the replay's thread at a present (vk_exec_mesh_auto_frame), where no draw stretch is being
// recorded: the stretches' walk (vk_exec.c par_try) and their chunks see the same answer for every draw.
#define MESH_AUTO_PX 110000.0
#define MESH_AUTO_STABLE 60
static int mesh_auto_emu;   // mode 5: 1 once the choice is the emulation
int vk_pipeline_mesh_auto_last(void);   // vk_pipeline.c: the last session's choice (1 the emulation, 0 not, -1 unknown)
extern uint32_t vk_nv_sm_count;   // vk_device.c
static double mesh_auto_weight(uint32_t dev) {
    if ((dev >= 0x1e00 && dev < 0x2000) || (dev >= 0x2180 && dev < 0x2200)) return 1.0;   // Turing
    if (dev >= 0x2200 && dev < 0x2600) return 0.75;                                       // Ampere
    if (dev >= 0x2600 && dev < 0x2900) return 1.0;                                        // Ada
    return 1.1;                                                                            // Blackwell and later
}

static int mesh_emu_tasks(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = cfg_get("REKARINA_MESH_EMULATE");
        int set = e && *e && strcmp(e, "auto");
        int mode = set ? (!strcmp(e, "tasks") ? 1 : !strcmp(e, "meshes") ? 2 : 0) : hw_pol.mesh_task_emu ? 2 : hw_pol.nvidia ? 5 : 0;
        on = !mesh_emu_wanted() && vk_ctx()->has_buffer_device_address && vk_pipeline_mesh_on() ? mode : 0;
        if (on == 2)
            rt_log("vk_exec: triangle mesh draws run emulated, with or without a task shader; point and line meshes on the card's "
                   "mesh shaders (%s)", set ? "REKARINA_MESH_EMULATE=meshes" : "this GPU's driver (Navi 21 to 23, RADV below RDNA 4, Intel's Windows driver); REKARINA_MESH_EMULATE=0: native");
        else if (on == 1)
            rt_log("vk_exec: draws through a task shader run emulated, other mesh draws on the card's mesh shaders "
                   "(REKARINA_MESH_EMULATE=tasks)");
        else if (on == 5)
            rt_log("vk_exec: mesh draws on the card's own mesh shaders or emulated, chosen once the scene's size is known by "
                   "how much it asks of this GPU (mesh_emulate = 0: always its own, meshes: always emulated)");
        else if (hw_pol.mesh_task_emu && set && !mesh_emu_wanted())
            rt_log("vk_exec: mesh draws on the card's own mesh and task shaders (REKARINA_MESH_EMULATE=%s)", e);
    }
    return on;
}

// A draw under program p that mesh_emu_tasks sends to the emulation: its mesh shader outputs triangles (and, in mode 1,
// it runs a task shader). A mesh shader of points or lines (the grass's shadow, control +0x5f) has no kernel (the translator takes
// triangles only, tools/xlate/Program.cs "as_compute") and keeps the card's own path rather than lose the draw.
static int mesh_task_emulated(const prog_t *p) {
    const uint8_t *ctl, *code;
    uint32_t len;
    int mode = p ? mesh_emu_tasks() : 0;
    if (mode == 5 && !__atomic_load_n(&mesh_auto_emu, __ATOMIC_ACQUIRE)) return 0;
    if (!mode || (mode == 1 && !find_stage(p, NVN_STAGE_TS, &ctl, &code, &len)) || !find_stage(p, NVN_STAGE_MS, &ctl, &code, &len))
        return 0;
    return nvn2_ctl(ctl) && ctl[0x5f] == 3;
}

// Mode 5's choice, at a present on the replay's thread (vk_backend.c present_image).
static void emu_batch_drop_frame(void);
void vk_exec_mesh_auto_frame(void) {
    static int decided, stable;
    static uint64_t area0;
    emu_batch_drop_frame();
    if (decided || mesh_emu_tasks() != 5) return;
    uint64_t a = __atomic_load_n(&vk_exec_scene_area, __ATOMIC_RELAXED);
    if (!a) return;
    if (a != area0) { area0 = a, stable = 0; return; }
    if (++stable < MESH_AUTO_STABLE) return;
    decided = 1;
    const VkCtx *c = vk_ctx();
    const uint32_t dev = c ? c->props.deviceID : 0;
    const double w = mesh_auto_weight(dev), sm = vk_nv_sm_count * w;
    double lim = MESH_AUTO_PX;
    const char *e = cfg_get("REKARINA_MESH_AUTO_PX");
    if (e && *e && atof(e) > 0) lim = atof(e);
    const double per = sm > 0 ? (double)a / sm : 0;
    const int emu = sm > 0 && per >= lim;
    __atomic_store_n(&mesh_auto_emu, emu, __ATOMIC_RELEASE);
    void vk_pipeline_mesh_auto_note(int emu);
    vk_pipeline_mesh_auto_note(emu);   // for the next start's entry step (vk_exec_mesh_emu_any)
    rt_log("vk_exec: mesh draws %s: the scene's %.2f MP on %u multiprocessors (device %#x, weight %.2f) are %.0f pixels "
           "each, %s %.0f", emu ? "emulated from now on" : "on the card's own mesh shaders", a / 1e6, vk_nv_sm_count, dev, w,
           per, emu ? "at or over" : "under", lim);
}

// The strict multiplies (gfx_shader.c strict_fmul_on) for mode 5's kernels: NVIDIA's compiler rounds the grass's depth
// and colour kernels apart without them (white blade tips; Longshot's report on an RTX 5080, and here 0.12 % of the
// village's pixels flipping back against none on the card's own mesh shaders, 2026-12-18). mesh_strict_fmul = 0 keeps
// them off.
int vk_exec_mesh_auto_strict(void) {
    // (before the choice, the last session's: the entry step's kernels are then the ones play would make)
    if (mesh_emu_tasks() != 5 || (!__atomic_load_n(&mesh_auto_emu, __ATOMIC_ACQUIRE) && vk_pipeline_mesh_auto_last() != 1))
        return 0;
    const char *e = cfg_get("REKARINA_MESH_STRICT_FMUL");
    return !(e && *e && strcmp(e, "auto") && !atoi(e));
}

// For the parallel recording's stretches (vk_exec.c par_try): whether a mesh draw under program p runs emulated.
int vk_exec_mesh_draw_emulated(const prog_t *p) { return mesh_emu_wanted() || mesh_task_emulated(p); }

// A samples-passed reset on the replay thread (vk_exec_xfer.c reset_counter): the window's count batch is made at its
// first indirect mesh draw and ends the pass there. Between the reset and its report, once a draw of theirs began a
// query, that pass end cuts the report's count into two queries, a condition on it is unknown and its object is drawn
// (vk_exec_xfer.c vk_exec_oq_cut_harms). At the reset no query of its own is open yet: when the window has an indirect
// mesh draw still to come, the batch is made here and the draws find their counts in it. Each window is walked once.
void vk_exec_mesh_ind_ahead(VkExec *ex) {
    static int batch = -1;
    static uint64_t looked;
    if (batch < 0) batch = rt_knob("MESH_BATCH", "1");
    if (!batch || vk_par_walk || vk_par_worker || !vk_exec_cur_op || mesh_ind_window == vk_exec_mi_window ||
        looked == vk_exec_op_window || mesh_emu_wanted() || !vk_pipeline_mesh_on() || !vk_exec_op_counter_only(vk_exec_cur_op))
        return;
    looked = vk_exec_op_window;
    const prog_t *prog = ex->prog;
    for (const op_hdr *h = nvn_op_next(vk_exec_cur_op);;) {
        if (h->size < sizeof *h || (h->size & 7) || h->op >= OP_COUNT_) return;
        if (h->op == OP_JUMP) { h = (const op_hdr *)(uintptr_t)((const p_jump *)nvn_op_payload(h))->target; continue; }
        if (!vk_exec_op_quiet(h->op) && !vk_exec_op_counter_only(h)) return;
        if (h->op == OP_BIND_PROGRAM) {
            const p_bind_program *b = nvn_op_payload(h);
            if (b->stages & ~NVN_SHADER_STAGE_COMPUTE_BIT) prog = b->prog;
        } else if (h->op == OP_DRAW_MESH_IND && !mesh_task_emulated(prog)) {
            break;
        }
        h = nvn_op_next(h);
    }
    vk_exec_pass_end(ex);
    cb_res(ex);
    vk_exec_barrier(ex);   // earlier writes of the records are visible to the copies
    int full = ex->barrier_at == ex->recorded;
    mesh_ind_batch(ex);    // (from the reset: the walk passes it and the ops up to the draw, as quiet as the draw's own)
    mesh_ind_counts_ready(ex);   // the counts are visible to the draws' indirect reads
    if (full) ex->relaxed_at = ex->recorded;   // mesh_ind_counts_ready: the next pass begin needs no barrier of its own
}


// ---- Indirect mesh draws in the stretches' chunks (REKARINA_PAR_MESH_IND, default 1)
// The plants are drawn with counts the game's culling writes on the GPU, and each such draw ended the draw stretch it was
// in: its count is copied into Vulkan's layout outside a pass. With a handheld's settings in the Market that was 890 of
// the replay thread's 7200 us a frame, and the draws around them went one by one or in stretches of their own
// (2026-12-23). The copies are now made once, ahead of the stretch that has the first such draw; the walk looks up each
// draw's copy, and the chunk's thread records the draw as it does a direct one.
_Thread_local const VkMeshIndArg *vk_exec_mesh_ind_here;
int vk_exec_par_mesh_ind(void) {
    static int on = -1;
    if (on < 0) {
        on = rt_knob("PAR_MESH_IND", "1");
        if (on && !rt_knob("MESH_BATCH", "1")) on = 0;
        if (!on) rt_log("vk_exec: an indirect mesh draw ends the draw stretch (REKARINA_PAR_MESH_IND=0)");
    }
    return RT_KNOB_ON(on) && (mesh_emu_wanted() ? vk_exec_par_emu() : vk_pipeline_mesh_on());
}

int vk_exec_mesh_ind_have(uint64_t ind, int *at) {
    if (mesh_ind_window != vk_exec_mi_window) return 0;
    for (int k = 0, i = *at < nmesh_ind ? *at : 0; k < nmesh_ind; k++, i = i + 1 < nmesh_ind ? i + 1 : 0)
        if (mesh_ind[i].ind == ind) return *at = i + 1, 1;
    return 0;
}

// Called with the pass ended, at the stretch's first op: nothing in the stretch writes a count, so the copies hold every
// one of its draws.
void vk_exec_mesh_ind_stretch(VkExec *ex) {
    cb_res(ex);
    // earlier writes of the records are visible to the copies; the stretch's targets stay in the feedback layout, in which
    // its chunks begin their passes
    vk_exec_barrier_keep(ex);
    int full = ex->barrier_at == ex->recorded;
    mesh_ind_batch(ex);
    if (mesh_emu_wanted() || mesh_emu_tasks()) {   // an emulated draw also copies its count on
        vk_exec_barrier_keep(ex);
    } else {
        mesh_ind_counts_ready(ex);
        if (full) ex->relaxed_at = ex->recorded;
    }
}

void vk_exec_mesh_ind_take(uint64_t ind, VkMeshIndArg *m) {
    *m = (VkMeshIndArg){0};
    if (mesh_ind_find(ind, &m->b, &m->o)) m->p = mesh_ind_args;
}

static int mesh_ind_chunk(VkBuffer *b, VkDeviceSize *o) {   // on the chunk's thread: the draw's copy (0: none)
    const VkMeshIndArg *m = vk_exec_mesh_ind_here;
    if (!m || !m->b) return 0;
    *b = m->b, *o = m->o, mesh_ind_args = m->p;
    return 1;
}

static int mesh_emu_batch_n(void);
static int ceb_want(void);
static VkDeviceSize ceb_buffer_bytes(void);   // the batches in chunks: their windows of slots (chunk_batch_take)
#define EMU_PLANE_BYTES (65ull << 20)   // a batch's draw writes its arguments, meshlets and indices in a plane of its own

// The mesh kernel's dispatch under a task, cut down to the launches the tasks asked for (runtime/shaders/
// mesh_emu_launches.comp, run by emu_launches_fix between the task kernel and the mesh kernel). The task kernel (translator
// patch 0043) asks for {64, tasks, 1} mesh workgroups, and workgroup (j, t) returns at once past task t's launch count.
// The ground cover's tasks launch 1 to 4, so nearly every workgroup only started and stopped; each still takes its
// workgroup memory while it runs, which on a Steam Deck limits how many run at once, and its marks showed the ground
// cover's mesh kernels as the field's costliest GPU work (1.5 ms a draw, 2.0.11-rc.23). The kernel puts the most
// launches of any of the draw's tasks in place of the 64: the same workgroups do work, in the same order (j and t keep
// their meaning, as nothing past a task's own count ran). Longshot's compute fallback counts the started mesh workgroups
// in its task epilogue instead (refs/longshot-now emit_spirv_mesh.cpp TaskEpilogue): that is a change of the
// translation, and of every player's shader cache with it, where this one is the runtime's own. Made with the buffer,
// before any chunk records an emulated draw. REKARINA_MESH_EMU_LAUNCHES=0 (mesh_emu_launches in rekarina.ini): the 64.
#include "mesh_emu_heads_spv.h"
#include "mesh_emu_launches_spv.h"
#include "mesh_emu_split_spv.h"
static VkPipelineLayout emu_lfix_layout;
static VkPipeline emu_lfix_pipe;
static uint64_t emu_lfix_runs;

// A draw under a task that launches more meshlets than its mesh kernel holds, drawn in pieces (runtime/shaders/
// mesh_emu_split.comp says why and how; emu_split_pieces, emu_split_piece below). The counts the first piece's kernel
// tells come back through emu_told, a word a draw in memory the processor reads: a hint, read whenever it is there.
// REKARINA_MESH_EMU_SPLIT=0 (mesh_emu_split in rekarina.ini): one piece, the rest dropped, as before 2.0.12-rc.31.
#define EMU_SPLIT_DRAWS 4096u   // and a word past them for a draw that found no place (emu_split_place)
static VkPipelineLayout emu_split_layout, emu_heads_layout;
static VkPipeline emu_split_pipe, emu_heads_pipe;
static PFN_vkGetBufferDeviceAddress emu_bda;
static VkBuffer emu_told_buf;
static uint32_t *emu_told;
static uint64_t emu_told_addr;
static VkPipeline emu_small_kernel(VkCtx *c, const uint32_t *code, size_t bytes, uint32_t push, VkPipelineLayout *layout) {
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, push};
    VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .pushConstantRangeCount = 1,
                                     .pPushConstantRanges = &pr};
    VkShaderModuleCreateInfo mi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = bytes, .pCode = code};
    VkShaderModule m = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    if (vkCreatePipelineLayout(c->device, &li, NULL, layout) == VK_SUCCESS &&
        vkCreateShaderModule(c->device, &mi, NULL, &m) == VK_SUCCESS) {
        VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                          .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                    .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m, .pName = "main"},
                                          .layout = *layout};
        if (vk_create_compute(c->device, VK_NULL_HANDLE, &ci, &pipe) != VK_SUCCESS) pipe = VK_NULL_HANDLE;
    }
    if (m) vkDestroyShaderModule(c->device, m, NULL);
    return pipe;
}
static void emu_split_make(VkCtx *c) {
    if (!rt_knob("MESH_EMU_SPLIT", "1")) {
        rt_log("vk_exec: an emulated draw's meshlets past its kernel's room are dropped (REKARINA_MESH_EMU_SPLIT=0)");
        return;
    }
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = (EMU_SPLIT_DRAWS + 1) * 4,
                             .usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                      VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                                  .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
                                  .requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT};
    PFN_vkGetBufferDeviceAddress bda = (PFN_vkGetBufferDeviceAddress)vkGetDeviceProcAddr(c->device, "vkGetBufferDeviceAddress");
    VkBuffer buf = VK_NULL_HANDLE;
    VmaAllocation alloc = NULL;
    VmaAllocationInfo info = {0};
    VkPipeline pipe = VK_NULL_HANDLE;
    if (bda && vmaCreateBuffer(c->vma, &bi, &ai, &buf, &alloc, &info) == VK_SUCCESS && info.pMappedData) {
        memset(info.pMappedData, 0, (EMU_SPLIT_DRAWS + 1) * 4);
        VkBufferDeviceAddressInfo ii = {.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = buf};
        emu_told = info.pMappedData, emu_told_addr = bda(c->device, &ii), emu_told_buf = buf;
        emu_bda = bda;
        __atomic_store_n(&emu_heads_pipe, emu_small_kernel(c, mesh_emu_heads_spv, sizeof mesh_emu_heads_spv, 16, &emu_heads_layout),
                         __ATOMIC_RELEASE);
        pipe = emu_small_kernel(c, mesh_emu_split_spv, sizeof mesh_emu_split_spv, 32, &emu_split_layout);
    }
    __atomic_store_n(&emu_split_pipe, pipe, __ATOMIC_RELEASE);
    if (!pipe) rt_log("vk_exec: the kernel that splits emulated draws could not be made: meshlets past a kernel's room are dropped");
}

// The pieces an emulated draw is recorded in: one of count task workgroups, or one whose count is the GPU's (ind: read
// from this guest address), with a task (a hillside's far trees) or without (the woods' plants, 2,121 meshlets where
// their colour kernel holds 2,048 at 2880 lines). 0 where it cannot pass its kernel's room, or by what it launched so
// far stays under half of it: then it may join a batch. Else 1 or more, drawn one by one with emu_split_piece before
// each piece's mesh kernel. *told is its word in emu_told (EMU_NOT_TOLD: none). What it launched is known a few frames
// late and a turning camera changes it fast, so there is half as much again to spare, the number falls slowly, and a
// draw not met before takes as many pieces as it could need.
// The draw is asked again every time it is drawn one by one, and in a batch: a draw whose workgroups the GPU counts
// every time (a copy of the count, emu_told_copy), one under a task at every fourth meeting, or every second where the
// count is the GPU's (that time it goes one by one). By its own meetings and not by the frame's number: the game writes
// the GPU's counts to one address in even frames and to another in odd ones, so a draw is two here, and asked in every
// fourth frame one of the two was never asked: the woods' leaves went white in odd frames only (2026-12-22).
#define EMU_NOT_TOLD (~0u)
typedef struct {
    uint64_t key, frame_peak;            // frame_peak: a frame's number << 32 | the peak all its draws of the entry go by
    uint32_t most, met, fell, seen;      // fell: the frame most last fell in; seen: last drawn
    uint32_t peak;                       // the most it launched since the entry was made
} EmuSplit;
static EmuSplit emu_splits[EMU_SPLIT_DRAWS];
static uint64_t emu_split_new, emu_split_many;   // draws in pieces: not known yet, known to need them (the perf line)
// The draw's place in the table: one of EMU_SPLIT_WAYS from its hash on. A draw not met before takes one that is free or
// whose draw was not seen for EMU_SPLIT_OLD frames (*fresh). It had one place at first, and of two draws of a frame with
// the same one each took it from the other every frame: both stayed unknown and went in four pieces, a pass broken for
// each, for as long as they were on screen (a quarter of the field's emulated draws that go one by one, 2026-12-24).
#define EMU_SPLIT_WAYS 16u
#define EMU_SPLIT_OLD 240u
static uint32_t emu_split_place(uint64_t k, uint32_t fr, uint32_t none, int *fresh) {
    uint32_t h = (uint32_t)(k >> 52) & (EMU_SPLIT_DRAWS - 1);
    *fresh = 0;
    for (uint32_t i = 0; i < EMU_SPLIT_WAYS; i++) {
        uint32_t at = (h + i) & (EMU_SPLIT_DRAWS - 1);
        if (__atomic_load_n(&emu_splits[at].key, __ATOMIC_ACQUIRE) == k) return at;
    }
    *fresh = 1;
    for (uint32_t i = 0; i < EMU_SPLIT_WAYS; i++) {
        uint32_t at = (h + i) & (EMU_SPLIT_DRAWS - 1);
        EmuSplit *e = &emu_splits[at];
        uint64_t old = __atomic_load_n(&e->key, __ATOMIC_ACQUIRE);
        if (old && fr - __atomic_load_n(&e->seen, __ATOMIC_RELAXED) < EMU_SPLIT_OLD) continue;
        if (!__atomic_compare_exchange_n(&e->key, &old, 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) continue;
        __atomic_store_n(&e->most, 0, __ATOMIC_RELAXED);   // (1: no draw's key; another thread finds the draw once it is whole)
        __atomic_store_n(&e->peak, 0, __ATOMIC_RELAXED), __atomic_store_n(&e->frame_peak, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&e->seen, fr, __ATOMIC_RELAXED);
        __atomic_store_n(&emu_told[at], none, __ATOMIC_RELAXED);
        __atomic_store_n(&e->key, k, __ATOMIC_RELEASE);
        return at;
    }
    return EMU_SPLIT_DRAWS;
}
// *peak: the most the draw launched since it was first met, 0 if nothing is known. A draw without a task whose
// workgroups the GPU counts has one entry for all the passes that draw it, whatever their kernels: they read the same
// count. Its peak holds for a frame (frame_peak), so the depth pass and the colour pass give it the same room in a batch.
// tsc: the task's kernel; the depth pass and the colour pass draw under the same one. learn: a draw under a task with a
// place for everything it may launch is told too, for its room in a batch (emu_task_allot).
static uint32_t emu_split_pieces(const GfxShader *msc, const GfxShader *tsc, uint32_t count, uint64_t ind, uint32_t room, int learn,
                                 uint32_t *told, uint32_t *peak) {
    const int task = tsc != NULL, fits = !ind && (uint64_t)count * 64u <= room;
    if (!room || (fits && !learn) || (!ind && count > 7680u) || !__atomic_load_n(&emu_split_pipe, __ATOMIC_ACQUIRE)) return 0;
    uint64_t k = 0;
    if (task) memcpy(&k, gfx_shader_key(learn ? tsc : msc), 8);
    k = (k ^ count ^ ind) * 0x9E3779B97F4A7C15ull;
    const uint32_t none = task ? 0 : EMU_NOT_TOLD;   // the word before the GPU told: several draws under a task share one (the most)
    int fresh;
    uint32_t fr = (uint32_t)__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED), at = emu_split_place(k, fr, none, &fresh);
    static uint64_t asked, met;
    uint64_t an = __atomic_add_fetch(&asked, 1, __ATOMIC_RELAXED);
    if (an == 2000 || an == 200000)
        rt_log("vk_exec: emulated draws that may pass their kernel's room: %llu so far, %llu of them not met before",
               (unsigned long long)an, (unsigned long long)__atomic_load_n(&met, __ATOMIC_RELAXED));
    *told = at;
    if (fresh) __atomic_add_fetch(&met, 1, __ATOMIC_RELAXED);
    if (at == EMU_SPLIT_DRAWS && fits) return *told = EMU_NOT_TOLD, 0;
    if (at == EMU_SPLIT_DRAWS) {   // no place: as a draw not met before
        __atomic_add_fetch(&emu_split_new, 1, __ATOMIC_RELAXED);
        return ind || count >= room / 16 ? 4 : (count * 64u + room - 1) / room;
    }
    EmuSplit *e = &emu_splits[at];
    __atomic_store_n(&e->seen, fr, __ATOMIC_RELAXED);
    uint32_t most = __atomic_load_n(&e->most, __ATOMIC_RELAXED), now = __atomic_exchange_n(&emu_told[at], none, __ATOMIC_RELAXED);
    if (now != none) {   // a rise counts at once, a fall bit by bit, a step a frame; 1 for a draw that launched nothing
        if (!now) now = 1;
        if (now >= most) most = now;
        else if (__atomic_exchange_n(&e->fell, fr, __ATOMIC_RELAXED) != fr) most -= (most - now + 63) / 64;
        __atomic_store_n(&e->most, most, __ATOMIC_RELAXED);
    }
    uint32_t top = __atomic_load_n(&e->peak, __ATOMIC_RELAXED);
    if (most > top) __atomic_store_n(&e->peak, top = most, __ATOMIC_RELAXED);
    uint64_t was = __atomic_load_n(&e->frame_peak, __ATOMIC_RELAXED), is = (uint64_t)fr << 32 | top;
    while ((uint32_t)(was >> 32) != fr && !__atomic_compare_exchange_n(&e->frame_peak, &was, is, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
    *peak = (uint32_t)(was >> 32) == fr ? (uint32_t)was : top;
    if (fits) return 0;
    if (!most) {
        __atomic_add_fetch(&emu_split_new, 1, __ATOMIC_RELAXED);
        return ind || count >= room / 16 ? 4 : (count * 64u + room - 1) / room;
    }
    if (most <= room / 2)
        return task && !learn && !(__atomic_fetch_add(&e->met, 1, __ATOMIC_RELAXED) % (ind ? 2 : 4)) ? 1 : 0;
    uint64_t want = (uint64_t)most * 3 / 2;
    uint32_t n = (uint32_t)((want + room - 1) / room);
    if (n > 8) n = 8;
    if (n > 1) __atomic_add_fetch(&emu_split_many, 1, __ATOMIC_RELAXED);
    static uint8_t said;
    if (n > 1 && !__atomic_exchange_n(&said, 1, __ATOMIC_RELAXED))
        rt_log("vk_exec: an emulated mesh draw (%s) launches up to %u meshlets where its kernel holds %u: drawn in %u "
               "pieces (REKARINA_MESH_EMU_SPLIT)", ind ? "the GPU's count" : "a direct one", most, room, n);
    return n;
}

// The count of a draw without a task (ib, io: its copy) to the runtime's word for it, outside any pass: a hint, so no
// barrier for the processor's read.
static void emu_told_copy(VkCommandBuffer cb, VkBuffer ib, VkDeviceSize io, uint32_t told) {
    VkBufferCopy cp = {io, told * 4ull, 4};
    vkCmdCopyBuffer(cb, ib, emu_told_buf, 1, &cp);
}

static void emu_launches_make(VkCtx *c) {
    if (!rt_knob("MESH_EMU_LAUNCHES", "1")) {
        rt_log("vk_exec: emulated draws under a task run 64 mesh workgroups a task (REKARINA_MESH_EMU_LAUNCHES=0)");
        return;
    }
    VkPipeline pipe = emu_small_kernel(c, mesh_emu_launches_spv, sizeof mesh_emu_launches_spv, 16, &emu_lfix_layout);
    __atomic_store_n(&emu_lfix_pipe, pipe, __ATOMIC_RELEASE);
    rt_log(pipe ? "vk_exec: emulated draws under a task run only the mesh workgroups their tasks launch (the most of any task)"
                : "vk_exec: the launch count kernel could not be made: emulated draws under a task run 64 mesh workgroups a task");
}

static VkDeviceSize emu_buffer_size(void) {
    VkDeviceSize size = VK_MESH_EMU_BYTES + 2 * VK_MESH_EMU_RING_BYTES;   // the replay thread's ring, the chunks' ring
    if (mesh_emu_batch_n() > 1) size = EMU_PLANE_BYTES * (VkDeviceSize)mesh_emu_batch_n();   // planes 0 to n - 1 (mesh_emu_batch_take)
    if (ceb_want() && size < ceb_buffer_bytes()) size = ceb_buffer_bytes();
    return size;
}
// A buffer for the emulation of size bytes: 1 with *b, *a, its device address and whether it lies in device-local memory.
// Memory of its own at the priority of the render targets: the kernels write every meshlet of the frame into it and the
// draws read them back. Without a priority the system put the smaller buffer that emu_batch_drop_frame makes, with video
// memory already over the budget, into the PC's memory: a GTX 1650 of 4 GB (Crisward, 2.0.12-rc.33, 2026-12-23) spent 126
// ms of two frames in the field on the kernels against 7 to 9 in the next places, and the field ran at 32 fps against 39.
static int emu_buffer_new(VkDeviceSize size, VkBuffer *b, VmaAllocation *a, uint64_t *addr, int *local) {
    VkCtx *c = vk_ctx();
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = size,
                             .usage = VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                                      VK_BUFFER_USAGE_VERTEX_BUFFER_BIT | VK_BUFFER_USAGE_INDEX_BUFFER_BIT |
                                      VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                                      VK_BUFFER_USAGE_TRANSFER_SRC_BIT};   // the launch counts are copied out (emu_told_copy)
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, .priority = VK_PRIO_FRAME,
                                  .flags = VMA_ALLOCATION_CREATE_DEDICATED_MEMORY_BIT};
    PFN_vkGetBufferDeviceAddress bda = (PFN_vkGetBufferDeviceAddress)vkGetDeviceProcAddr(c->device, "vkGetBufferDeviceAddress");
    if (!bda || vmaCreateBuffer(c->vma, &bi, &ai, b, a, NULL) != VK_SUCCESS) return 0;
    VkBufferDeviceAddressInfo ii = {.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = *b};
    *addr = bda(c->device, &ii);
    VmaAllocationInfo ainf;
    vmaGetAllocationInfo(c->vma, *a, &ainf);
    *local = ainf.memoryType < c->mem_props.memoryTypeCount &&
             (c->mem_props.memoryTypes[ainf.memoryType].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    return 1;
}

static int mesh_emu_buffer(void) {
    if (emu_addr || emu_failed) return emu_addr != 0;
    VkCtx *c = vk_ctx();
    VkDeviceSize size = emu_buffer_size();
    uint64_t addr = 0;
    int local = 0;
    if (!emu_buffer_new(size, &emu_buf, &emu_alloc, &addr, &local)) {
        emu_failed = 1;
        rt_log("vk_exec: the mesh emulation buffer (%llu MiB) could not be made: mesh draws are skipped",
               (unsigned long long)(VK_MESH_EMU_BYTES >> 20));
        return 0;
    }
    __atomic_store_n(&emu_addr, addr, __ATOMIC_RELEASE);
    rt_log("vk_exec: mesh emulation buffer: %llu MiB at device address %#llx, %s memory", (unsigned long long)(size >> 20),
           (unsigned long long)emu_addr, local ? "device-local" : "HOST");
    emu_launches_make(c);
    emu_split_make(c);
    return emu_addr != 0;
}

// For the entry step (vk_pipeline.c vk_pipeline_prewarm's compute list): whether any mesh draw runs emulated on this
// device, so the emulation's kernels this PC met (compute-used.bin) are built before play like the compute shaders. It
// makes the emulation buffer first (the first emulated draw would make it anyway): a kernel that names the buffer by
// its marker constants is built with the buffer's address in them (vk_pipeline.c meshc_module), and without the buffer
// every such build at the entry step failed and was made again in play.
// (mode 5: only once the emulation is chosen; the entry step at the start comes before the choice and builds no kernel)
// In mode 5 the last session's choice stands in (vk_pipeline.c vk_pipeline_mesh_auto_last): where it was the emulation,
// the entry step builds as if it were chosen; the choice in play is still made as before.
int vk_exec_mesh_emu_any(void) {
    if (mesh_emu_tasks() == 5 && !__atomic_load_n(&mesh_auto_emu, __ATOMIC_ACQUIRE) && vk_pipeline_mesh_auto_last() != 1)
        return 0;
    return (mesh_emu_wanted() || mesh_emu_tasks()) && mesh_emu_buffer();
}

// The entry step (vk_pipeline.c mk_queue): 0 where a mesh draw whose mesh shader outputs triangles never runs on the
// card's own mesh shaders: every such draw emulated (no mesh shaders, REKARINA_MESH_EMULATE=1, or mode 2 of
// mesh_emu_tasks), or in mode 1 the ones with a task shader (has_task).
int vk_exec_mesh_tris_native(int has_task) {
    if (mesh_emu_wanted()) return 0;
    int m = mesh_emu_tasks();
    return !(m == 2 || (m == 1 && has_task));   // mode 5: both forms are prepared, the choice comes later
}

// The barriers of an emulated draw (REKARINA_MESH_EMU_BARRIER=narrow; off by default until a Radeon RX 6000 and a Steam
// Deck confirm it: the full barrier at each step otherwise, as before).
// The full barrier (vk_exec_barrier, all commands to all commands) made each kernel wait for all the fragment work of
// the passes before it, and each draw for it again: two drains of the GPU per emulated draw, where the RX 6600 to
// 6950 and the Steam Deck draw every triangle mesh draw this way (the forest: 13 of a 27 ms frame were gaps between
// marks on the Deck, 2026-11-29; an RX 6800 busy 19 of 28 ms in the Market). What the kernels need is narrower:
// - before them: the previous emulated draw's reads of the buffer done (vertex input, index, indirect, vertex shader:
//   a write after a read, no memory to make visible) and the writes of the game's dispatches, copies and clears since
//   the last full barrier visible (compute and transfer). A native draw after a dispatch gets the dispatch's results
//   from its pass's begin barrier; every other order the game asks of the mesh stage is a full barrier of its own
//   (game_barrier keeps ORDER_PRIMITIVES full), recorded before this one. The fragment work before need not finish.
// - before the draw: the kernel's writes visible to the vertex input, the index fetch, the indirect read and the
//   vertex shader. The draw's pass begins on it with only the fragment barrier of a pass after a pass (emu_ready_at,
//   vk_exec.c barrier_to_), not the full one; any
//   other barrier asked in between is still recorded in full (barrier_at stays where the last full one was).
// Where images wait in the feedback layout (ex->nfbl), the full barrier stays: it moves them back.
static int mesh_emu_narrow(VkExec *ex) {
    static int on = -1;
    if (on < 0) {
        const char *e = cfg_get("REKARINA_MESH_EMU_BARRIER");
        on = e && *e ? !strcmp(e, "narrow") : mesh_emu_tasks() == 5;   // (mode 5: measured on an RTX 5070 and a GTX 1650)
        // said once: a Deck tester could not tell from the log whether mesh_emu_barrier = narrow was read (rc.3)
        rt_log("vk_exec: emulated mesh draws: %s", on ? "narrow barriers and the slot ring (mesh_emu_barrier = narrow)"
                                                      : "a full barrier before their kernels (mesh_emu_barrier = narrow "
                                                        "narrows them)");
    }
    return on && !ex->nfbl;
}
static void mesh_emu_barrier(VkExec *ex, VkPipelineStageFlags2 src, VkAccessFlags2 sa, VkPipelineStageFlags2 dst,
                             VkAccessFlags2 da) {
    VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = src, .srcAccessMask = sa,
                           .dstStageMask = dst, .dstAccessMask = da};
    VkDependencyInfo dep = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(ex->cb, &dep);
    ex->recorded++;
    vk_exec_frame.relaxed_barriers++;
}
#define EMU_VERTEX_READS (VK_PIPELINE_STAGE_2_VERTEX_ATTRIBUTE_INPUT_BIT | VK_PIPELINE_STAGE_2_INDEX_INPUT_BIT | \
                          VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_VERTEX_SHADER_BIT)
static void mesh_emu_before_kernels(VkExec *ex) {
    if (!mesh_emu_narrow(ex)) return vk_exec_barrier(ex);
    vk_exec_pass_end(ex);
    // A transfer stage in the source waits for all fragment work on RADV (its copies may run as draws): only after
    // a copy or clear of the game's since the last full barrier.
    VkPipelineStageFlags2 xfer = ex->xfer_at > ex->barrier_at ? VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT : 0;
    // (Nor may the access name a copy's write without its stage: RADV waits for the fragment work on the access alone.)
    mesh_emu_barrier(ex, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | xfer | EMU_VERTEX_READS,
                     VK_ACCESS_2_SHADER_WRITE_BIT | (xfer ? VK_ACCESS_2_TRANSFER_WRITE_BIT : 0),
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                     VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
}
static void mesh_emu_after_task(VkExec *ex) {
    if (!mesh_emu_narrow(ex)) return vk_exec_barrier(ex);
    mesh_emu_barrier(ex, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                     VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                     VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
}
static void mesh_emu_before_draw(VkExec *ex) {
    if (!mesh_emu_narrow(ex)) return vk_exec_barrier(ex);
    mesh_emu_barrier(ex, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT, EMU_VERTEX_READS,
                     VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_2_INDEX_READ_BIT |
                         VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT);
    ex->emu_ready_at = ex->recorded;   // the pass the draw begins takes the fragment barrier only (vk_exec.c barrier_to_)
}

// The heads of the emulated draws' arguments. An indirect draw (or one under a task) starts its arguments at zero, so a
// draw whose count is 0 draws nothing rather than the previous draw's meshlets; that clear (vkCmdFillBuffer) and its
// transfer barrier came before every such draw, and a transfer stage in a barrier's source waits for all fragment work
// on RADV. The kernels take the buffer's address from push constants, so each draw takes the next slot of a ring of
// VK_MESH_EMU_SLOTS heads instead (its base, and with it its vertex and index regions, VK_MESH_EMU_SLOT_BYTES further
// on), and the ring is cleared once for that many draws: at the first emulated draw of a command buffer (after a full
// barrier: no earlier work still reads a head) and when it is used up. A kernel built with the address in constants
// (an older translation, vk_pipeline.c meshc_module) keeps one place: slot 0, which the ring never hands out, and the clear before each draw (emu_kernel_fixed).
// The slots go out from the top down (since 2.0.12-rc.31). A task kernel writes its launch counts 4 KiB past its base
// and its payloads 64 KiB past it, over the heads of the slots 16 and more above its own. Handed out from the bottom up,
// those were the next draws' heads, cleared too early: a draw under a task then began with another draw's counts as its
// first index, vertex offset and meshlet counter and drew that draw's vertices, or left meshlets of its own out. From the
// top down they are the heads of draws already done, whose reads the barrier before the kernels waits for.
static uint32_t emu_slot_next;   // the slots left
static VkCommandBuffer emu_slot_cb;
static int emu_fixed_seen;   // emu_kernel_fixed met a kernel with marker constants
static uint64_t emu_slot_fence, emu_ring_clears, emu_ring_draws;
static volatile int emu_fixed;
void vk_mesh_emu_fixed_seen(const uint8_t *key, int task) {
    if (!__atomic_exchange_n(&emu_fixed, 1, __ATOMIC_RELAXED))
        rt_log("vk_exec: an emulated %s kernel holds the buffer's address in constants (shader %02x%02x%02x%02x%02x%02x%02x%02x, "
               "translated before patch 0045): its draws keep argument slot 0", task ? "task" : "mesh", key[0], key[1], key[2], key[3],
               key[4], key[5], key[6], key[7]);
}
static int mesh_emu_ring(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = cfg_get("REKARINA_MESH_EMU_BARRIER");
        on = e && *e ? !strcmp(e, "narrow") : mesh_emu_tasks() == 5;
    }
    return on;
}
// A kernel translated before patch 0045 names the buffer by two marker constants that vk_pipeline.c meshc_module replaces
// with the buffer's base: it writes its arguments at slot 0 whatever is pushed. Such a kernel's draws keep slot 0 and
// its clear before each draw; the ring hands out slots from 1, so the two kinds mix. One such kernel used to turn the
// ring off for every draw, and the releases' translator cache had some: the narrow barriers' ring never ran for players
// (an RX 6600's rc.3 log, our own runs, 2026-11-30). Looked up once per shader (its SPIR-V scanned for the markers).
static int emu_kernel_fixed(const GfxShader *s) {
    enum { N = 1024 };
    static PlatMutex lock = PLAT_MUTEX_INIT;
    static struct { const GfxShader *s; uint8_t key[8]; int fixed; } memo[N];
    if (!s) return 0;
    const uint8_t *key = gfx_shader_key(s);
    uint32_t h = (uint32_t)((((uintptr_t)s >> 4) ^ key[0] ^ (uint32_t)key[1] << 8) * 2654435761u) & (N - 1);
    int fixed = 1;   // a full memo: the safe way
    plat_mutex_lock(&lock);
    for (uint32_t i = 0; i < N; i++) {
        uint32_t k = (h + i) & (N - 1);
        if (memo[k].s == s && !rk_neq(memo[k].key, key, 8)) {
            fixed = memo[k].fixed;
            break;
        }
        if (!memo[k].s) {
            uint64_t n = 0;
            const uint32_t *w = gfx_shader_spirv(s, &n);
            int found = !w;   // no code to look at: the safe way
            for (uint64_t j = 5; w && j < n;) {
                uint32_t len = w[j] >> 16, op = w[j] & 0xffff;
                if (!len || j + len > n) break;
                if (op == 43 && len == 4 && (w[j + 3] == VK_MESH_EMU_ADDRESS_LO || w[j + 3] == VK_MESH_EMU_ADDRESS_HI)) {
                    found = 1;
                    break;
                }
                j += len;
            }
            memo[k].s = s, memo[k].fixed = found;
            if (found) __atomic_store_n(&emu_fixed_seen, 1, __ATOMIC_RELAXED);
            memcpy(memo[k].key, key, 8);
            fixed = found;
            break;
        }
    }
    plat_mutex_unlock(&lock);
    return fixed;
}
static VkDeviceSize mesh_emu_slot(VkExec *ex) {
    if (emu_slot_cb != ex->cb || emu_slot_fence != ex->fence || !emu_slot_next) {
        vk_exec_barrier(ex);
        vkCmdFillBuffer(ex->cb, emu_buf, 0, VK_MESH_EMU_RING_BYTES, 0);
        ex->recorded++;
        mesh_emu_barrier(ex, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                         VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                         VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
        emu_slot_cb = ex->cb, emu_slot_fence = ex->fence, emu_slot_next = VK_MESH_EMU_SLOTS - 1;   // slot 0: the kernels with markers
        if (!emu_ring_clears++)
            rt_log("vk_exec: emulated mesh draws take argument slots of a ring of %u, cleared once for that many draws",
                   VK_MESH_EMU_SLOTS);
    }
    emu_ring_draws++;
    return (VkDeviceSize)(emu_slot_next--) * VK_MESH_EMU_SLOT_BYTES;
}

// Batches of emulated draws (REKARINA_MESH_EMU_BATCH=<n>, mesh_emu_batch in rekarina.ini: 1 to 16, 0 off, auto or
// unset mesh_emu_batch_n's default). A kernel is a dispatch, and a dispatch cannot run inside a render pass: one by
// one, every emulated draw ended its pass, ran its kernels between barriers and began the pass again (load and store
// of every target), and on the Deck those breaks were about 13 ms of a 27 ms forest frame (gaps between the marks,
// 2026-11-29). In a batch the first emulated draw of a stretch of the pass ends it once and puts two command buffers
// into the part before the rest of the pass (vk_sync_chain_ex): the first holds the task kernels, the second the mesh
// kernels, and up to n draws of the stretch record their kernels there, each into a plane of the emulation buffer of
// its own (EMU_PLANE_BYTES apart: every region of a draw, from its arguments to its indices, lies inside its plane, so
// no draw of the batch overwrites another's meshlets), while their draws stay in the pass in order. The barriers, once
// per batch:
// - before the kernels, a full one (ALL to ALL): the pass so far, the game's dispatches and copies, the previous
//   batch's draws that read these planes; it also orders the pass's targets before the pass begins again;
// - the planes' arguments cleared (a draw whose count is 0 runs no workgroup and must draw nothing), transfer to compute
//   and indirect;
// - after the task kernels, compute to compute and indirect (the mesh kernels' dispatch arguments);
// - after the mesh kernels, compute to the vertex input, index, indirect and vertex shader reads of the draws.
// Moving a kernel ahead of the draws before it in its pass changes nothing it reads: everything that writes memory
// (dispatches, copies, clears, the game's barriers that order primitives, the count copies of indirect mesh draws)
// ends the pass, and with it the batch. A stretch ends at the pass's end, a part's submission (vk_exec_par_join seals
// it), after n draws, and on a kernel that names the buffer by its marker constants (plane 0, one by one as before).
// The planes start at 0, which the one-by-one path uses too (its arguments, ring slots and regions): never at the same
// time, as a batch begins with a full barrier and a draw one by one ends the batch and waits for every earlier draw's
// reads and kernel's writes before its kernels (mesh_emu_before_kernels). So the buffer is n planes of 65 MiB (n = 1:
// the one 64 MiB buffer).
static struct {
    int open;
    VkCommandBuffer pre[2];        // the task kernels (and the clears), the mesh kernels
    VkCommandBuffer cur;           // the replay's command buffer they precede
    uint64_t pass_ends;            // vk_exec_pass_ends when the batch began
    uint32_t used;                 // planes handed out (used is the next)
    uint32_t tmask;                // the planes of draws under a task (emu_launches_fix)
    VkPipeline pipe[2];            // the compute pipeline bound in pre[i]
    VkPipelineLayout pool[2];      // the layout the texture pool's set is bound with in pre[i]
    VkPassMark *mark;              // the batch's kernels while a GPU pass-time profile records (emu_mark_begin)
    uint64_t batches, draws, no_room;
} EB;

// The kernels of an emulated draw, or of a batch, as a mark of their own (VK_MARK_EMU) while a GPU pass-time profile
// records (vk_crumbs.c): its report then has their GPU time apart from the passes' and from the gaps between marks,
// where it fell before (a Steam Deck spent 9 ms of a 24 ms frame outside its marks, 2.0.11-rc.17). None otherwise.
static VkPassMark *emu_mark_begin(const VkExec *ex, VkCommandBuffer cb, const GfxShader *msc, const GfxShader *tsc, int batch) {
    if (!vk_passtime_active()) return NULL;
    VkPassMark *m = vk_pass_mark_begin(cb, VK_MARK_EMU, ex->fence);
    if (m) {
        m->step = 1, m->w = (uint32_t)batch, m->h = m->d = 0, m->chunk = (uint16_t)(vk_par_worker != 0), m->ncolor = 0;
        m->first[0] = msc, m->first[1] = tsc, m->last[0] = m->last[1] = NULL;
    }
    return m;
}

// REKARINA_MESH_EMU_BATCH / mesh_emu_batch: draws a batch takes; 0 off, the one-by-one path. Unset: 4 on NVIDIA's
// driver with 3.5 GiB of the card's own or more, off elsewhere; given up while the game runs when video memory stays
// short or the replay thread is the frame's bottleneck (emu_batch_drop_frame). With batches on, an emulated draw ends
// its draw stretch (vk_exec_par_emu) and the replay thread records it; off, the stretches' chunks record them in
// parallel, in batches of their own (chunk_batch_take), with more kernels and breaks of the passes on the GPU. Where
// the replay thread holds the frame back, off wins: an RTX 5070 with every mesh draw emulated on all 16 logical
// processors, the benchmark tour at 1080 (ABBA, n67/eb3.sh), 108.9 and 106.8 fps with batches of 4 against 124.8 and
// 124.6 without. Where the GPU does, on wins: 2.0.12-rc.22 had them off by default, and a GTX 1650 of 4 GB with a
// 4-core laptop processor (Crisward, 2026-12-20) fell from 44.1 to 42.4 fps against rc.21 (1 % low 36 / 29 in the
// field), its emulated kernels 81 dispatches of 85 draws against 29 of 83 and 0.8 to 2.3 ms more GPU time a frame.
// Earlier, two testers' benchmarks with 4 against 0
// (2.0.12-rc.17/18, 2026-12-19): a GTX 1050 Ti of 4 GB with an i5-4690, bound by the GPU, 32.6 against 31.4 fps (1 %
// low 26.5 / 25.0), the GPU 1 to 2.3 ms a frame less in four of the five places (fewer breaks of the passes); a GTX
// 1650 with a 4-core laptop processor 43.4 against 42.4 (0.1 % low 23.9 / 18.5, frames over 25 ms 479 / 743). An RTX
// 5070 held to 2 cores and 4 threads with the emulation forced, the same either way (ABBA, n67/eb.sh). AMD stays off:
// an RX 6600 (Windows, AMD's driver, 2.0.5-rc.8, the_artspear) played the village 3 to 5 fps slower with batches of 4,
// its frames waiting on the replay; under 3.5 GiB (a GTX 1060 of 3 GB) the 196 MiB more are not there to spare. auto
// takes 4 (260 MiB of planes against the one-by-one path's 64), 2 on a card with under 5.5 GiB of its own (an RX 5500
// XT of 4 GB: 130 MiB); an integrated GPU (the Steam Deck, 0 GiB of its own) takes 4 from the memory it shares.
static int eb_dropped;   // emu_batch_drop_frame: the batches given up for video memory (from then on n is 0)
static int mesh_emu_batch_n(void) {
    static int n = -1;
    if (__atomic_load_n(&eb_dropped, __ATOMIC_ACQUIRE)) return 0;
    if (n < 0) {
        const char *e = cfg_get("REKARINA_MESH_EMU_BATCH");
        double gib = vk_mem_card_gib();
        n = !e || !*e ? (hw_pol.nvidia && gib >= 3.5 ? 4 : 0) : strcmp(e, "auto") ? atoi(e) : gib > 0.0 && gib < 5.5 ? 2 : 4;
        if (n < 0) n = 0;
        if (n > 16) n = 16;
        if (n && rt_knob("VK_RECORDER", "0")) n = 0;   // the recorder thread owns the replay's command buffers
    }
    return n;
}

static void emu_barrier_on(VkCommandBuffer cb, VkPipelineStageFlags2 src, VkAccessFlags2 sa, VkPipelineStageFlags2 dst,
                           VkAccessFlags2 da) {
    VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = src, .srcAccessMask = sa,
                           .dstStageMask = dst, .dstAccessMask = da};
    VkDependencyInfo dep = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(cb, &dep);
}

// The launch count kernel (emu_launches_make) after the task kernels and their barrier, before the mesh kernels read
// their dispatch arguments: one workgroup a plane, so the planes stride bytes apart from so, the task draws' planes in
// mask. The commands it recorded (4), or 0 with the kernel off. The caller's bound compute pipeline is this one after
// it (vk_exec_compute_forget where the replay's binding cache tracks cb).
static int emu_launches_fix(VkCommandBuffer cb, VkDeviceSize so, uint32_t stride, uint32_t mask, uint32_t planes) {
    VkPipeline pipe = __atomic_load_n(&emu_lfix_pipe, __ATOMIC_ACQUIRE);
    if (!pipe || !mask || !planes) return 0;
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    uint64_t a = __atomic_load_n(&emu_addr, __ATOMIC_ACQUIRE) + so;
    uint32_t w[4] = {(uint32_t)a, (uint32_t)(a >> 32), stride, mask};
    vkCmdPushConstants(cb, emu_lfix_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof w, w);
    vkCmdDispatch(cb, planes, 1, 1);
    emu_barrier_on(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                   VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
    __atomic_fetch_add(&emu_lfix_runs, 1, __ATOMIC_RELAXED);
    return 4;
}

// Piece i of a draw under a task (emu_split_pieces), after its task kernel's barrier or, from the second piece on, after
// the barrier behind the draw of the piece before: the launch counts of its tasks alone for the mesh kernel that
// follows. In place of emu_launches_fix, whose work it does too. counted: a draw without a task whose workgroups the GPU
// counts (emu_split_count put the count into the draw's head): the piece's share of them as the mesh kernel's dispatch
// arguments; its first workgroup is the runtime's (VK_C0_MESH_FIRST). The commands it recorded.
#define EMU_SPLIT_COUNT_OFFSET 52u   // the head's word 13, which no kernel uses
static int emu_split_count(VkCommandBuffer cb, VkDeviceSize so, VkBuffer ib, VkDeviceSize io) {
    // the count's own copy and the ring's clear come first
    emu_barrier_on(cb, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkBufferCopy cp = {io, so + EMU_SPLIT_COUNT_OFFSET, 4};
    vkCmdCopyBuffer(cb, ib, emu_buf, 1, &cp);
    emu_barrier_on(cb, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
    return 3;
}
static void emu_split_run(VkCommandBuffer cb, VkDeviceSize so, uint32_t told, uint32_t piece, uint32_t room, uint64_t from) {
    uint64_t a = __atomic_load_n(&emu_addr, __ATOMIC_ACQUIRE) + so, t = emu_told_addr + told * 4ull;
    uint32_t w[8] = {(uint32_t)a, (uint32_t)(a >> 32), (uint32_t)t, (uint32_t)(t >> 32), piece, room, (uint32_t)from, (uint32_t)(from >> 32)};
    vkCmdPushConstants(cb, emu_split_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof w, w);
    vkCmdDispatch(cb, 1, 1, 1);
}
static int emu_split_piece(VkCommandBuffer cb, VkDeviceSize so, uint32_t told, uint32_t i, uint32_t room, int counted) {
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, __atomic_load_n(&emu_split_pipe, __ATOMIC_ACQUIRE));
    emu_split_run(cb, so, told, i | (counted ? 0x80000000u : 0u), room, 0);
    emu_barrier_on(cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                   VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
    return 4;
}

void vk_exec_draw_emu_seal(void) {
    if (!EB.open) return;
    EB.open = 0;
    emu_barrier_on(EB.pre[0], VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                   VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
    emu_launches_fix(EB.pre[0], 0, (uint32_t)EMU_PLANE_BYTES, EB.tmask, EB.used);
    vkEndCommandBuffer(EB.pre[0]);
    if (EB.mark) {   // from the first task kernel to the last mesh kernel (the barrier after them is the draws')
        EB.mark->step = EB.used;
        vk_pass_mark_end(EB.pre[1], EB.mark);
        EB.mark = NULL;
    }
    emu_barrier_on(EB.pre[1], VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT, EMU_VERTEX_READS,
                   VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_2_INDEX_READ_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                       VK_ACCESS_2_SHADER_READ_BIT);
    vkEndCommandBuffer(EB.pre[1]);
}

// The batches given up while video memory is short or while the replay thread holds the frame back
// (REKARINA_MESH_EMU_BATCH_DROP, default 1; 0 keeps them; 2 gives them up after EB_DROP_SECS whatever the memory, a test
// of the change on a card with room; 3 asks the replay thread's share alone and logs its first 40 answers, a test of
// that rule). The replay thread: batches put the emulated draws' recording on it, where the
// stretches' chunks would share it among the replay threads. Once it ran for EB_BUSY_PCT of the wall time or more
// (its own CPU time, plat_thread_cpu_ns: waits for the GPU's fences and for the game's frames are not in it) in
// EB_BUSY_SECS answers in a row that had emulated draws in batches, the frame waits on it and not on the GPU, and the
// batches go (REKARINA_MESH_EMU_BATCH_BUSY=<percent>, 0 never). Batches of
// 4 hold 260 MiB of the card against the one-by-one path's 64 (EMU_PLANE_BYTES): a 4 GB GTX 1650 at game_res 1440
// held 3.5 to 3.8 GiB in the adult field and at the lake against a budget of 3.3 to 3.45, the driver moved the game's
// memory to the PC's and the frame rate fell from 40-45 to 15-20 fps; with mesh_emu_batch = 0 it stayed at 40-45 on
// the same route (Crisward, 2.0.12-rc.21, 2026-12-19). Where the card has room the batches stay: the same card, GPU-
// bound, ran 1 fps faster with them and its 0.1 % low 18.5 against 23.9 without. Asked at a present on the replay's
// thread (vk_exec_mesh_auto_frame: no stretch is being recorded, every batch is sealed with its part), once a second:
// once the game's use of the card stays over the budget the system gives it for EB_DROP_SECS answers in a row, the
// batches are off from then on, the stretches' emulated draws go to their chunks' batches as with mesh_emu_batch = 0
// (vk_exec_par_emu), and a buffer of that size takes the planes' place. The old one goes once the GPU is past every
// submission handed out so far (vk_defer_past_reserved): the kernels take the address as each is recorded (push
// constants, patch 0045), so nothing recorded from now on names it. A kernel with marker constants holds the address
// in its module: with one made the batches stay.
#define EB_DROP_SECS 5
#define EB_BUSY_SECS 5
typedef struct { VkBuffer buf; VmaAllocation alloc; } EmuOld;
static void emu_old_free(void *arg) {
    EmuOld *o = arg;
    VkCtx *c = vk_ctx();
    if (c && c->vma) vmaDestroyBuffer(c->vma, o->buf, o->alloc);
    free(o);
}
static void emu_batch_drop_frame(void) {
    static int on = -1, over, busy, busy_pct = -1;
    static uint64_t next_ns, cpu0, wall0, draws0;
    static uint32_t tid;
    static double share;
    if (on < 0) {   // a number (rt_knob is a switch: 2 and 3 would be 1)
        const char *e = cfg_get("REKARINA_MESH_EMU_BATCH_DROP");
        on = e && *e ? atoi(e) : 1;
    }
    if (!on || !emu_buf || EB.open || mesh_emu_batch_n() < 2 || __atomic_load_n(&emu_fixed_seen, __ATOMIC_RELAXED)) return;
    uint64_t now = plat_now_ns();
    if (now < next_ns) return;
    next_ns = now + 1000000000ull;
    uint64_t used = 0, budget = 0;
    int exact = 0;
    over = on != 3 && ((vk_mem_vram(&used, &budget, &exact) && exact && budget && used > budget) || on == 2) ? over + 1 : 0;
    {   // the replay thread's share of the wall time since the last answer
        if (busy_pct < 0) {
            const char *e = cfg_get("REKARINA_MESH_EMU_BATCH_BUSY");
            busy_pct = e && *e ? atoi(e) : 85;
            tid = plat_thread_id();
        }
        uint64_t cpu = busy_pct > 0 ? plat_thread_cpu_ns(tid) : 0, d = EB.draws;
        share = cpu && cpu0 && now > wall0 ? (double)(cpu - cpu0) / (double)(now - wall0) : 0;
        busy = busy_pct > 0 && d != draws0 && share * 100 >= busy_pct ? busy + 1 : 0;
        cpu0 = cpu, wall0 = now, draws0 = d;
        static int answers;
        if (on == 3 && answers < 40)
            rt_log("vk_exec: DEBUG-EBBUSY answer %d: the replay thread ran %.1f %%, %d in a row at or over %d %%", answers + 1,
                   share * 100, busy, busy_pct);
        if (busy_pct > 0 && ++answers == 20)   // once, for the logs: what the rule sees in play
            rt_log("vk_exec: the replay thread ran %.0f %% of the last second (batches of emulated mesh draws stay while "
                   "it runs under %d %%)", share * 100, busy_pct);
    }
    if (over < EB_DROP_SECS && busy < EB_BUSY_SECS) return;
    VkDeviceSize was = emu_buffer_size();
    __atomic_store_n(&eb_dropped, 1, __ATOMIC_RELEASE);
    VkDeviceSize size = emu_buffer_size();
    EmuOld *o = malloc(sizeof *o);
    VkBuffer nb = VK_NULL_HANDLE;
    VmaAllocation na = NULL;
    uint64_t addr = 0;
    int local = 0;
    if (!o || !emu_buffer_new(size, &nb, &na, &addr, &local)) {
        free(o);
        __atomic_store_n(&eb_dropped, 0, __ATOMIC_RELEASE);
        on = 0;
        rt_log("vk_exec: video memory short: a smaller mesh emulation buffer (%llu MiB) could not be made, the batches stay",
               (unsigned long long)(size >> 20));
        return;
    }
    o->buf = emu_buf, o->alloc = emu_alloc;
    emu_buf = nb, emu_alloc = na;
    __atomic_store_n(&emu_addr, addr, __ATOMIC_RELEASE);
    emu_slot_cb = VK_NULL_HANDLE;   // the replay's argument ring is cleared in the new buffer at its next draw
    vk_defer_past_reserved(1);
    vk_defer_call(emu_old_free, o);
    vk_defer_past_reserved(0);
    if (over >= EB_DROP_SECS)
        rt_log("vk_exec: video memory short (%.0f MiB in use, %.0f MiB of budget for %d s): emulated mesh draws run "
               "without batches from now on, their buffer %llu MiB in place of %llu, %s memory "
               "(REKARINA_MESH_EMU_BATCH_DROP=0 keeps them)", used / 1048576.0, budget / 1048576.0, EB_DROP_SECS,
               (unsigned long long)(size >> 20), (unsigned long long)(was >> 20), local ? "device-local" : "HOST");
    else
        rt_log("vk_exec: the replay thread ran %.0f %% of the time for %d s (the frame waits on it, not on the GPU): "
               "emulated mesh draws run without batches from now on, recorded in parallel in the draw stretches' chunks, "
               "their buffer %llu MiB in place of %llu (REKARINA_MESH_EMU_BATCH_BUSY=0 keeps them)", share * 100,
               EB_BUSY_SECS, (unsigned long long)(size >> 20), (unsigned long long)(was >> 20));
}

// 1 and the plane of this draw's kernels (*so) in the open batch or a new one; 0: the draw goes one by one (batches
// off, a kernel with markers, a draw in pieces, targets in the feedback layout, no room left in the part).
static int mesh_emu_batch_take(VkExec *ex, const GfxShader *msc, const GfxShader *tsc, int pieces, VkDeviceSize *so) {
    uint32_t n = (uint32_t)mesh_emu_batch_n();
    if (!n || pieces || ex->nfbl || emu_kernel_fixed(msc) || (tsc && emu_kernel_fixed(tsc))) return 0;
    if (EB.open && EB.cur == ex->cb && EB.pass_ends == vk_exec_pass_ends && EB.used < n) {
        EB.draws++;
        *so = (VkDeviceSize)(EB.used++) * EMU_PLANE_BYTES;
        return 1;
    }
    vk_exec_draw_emu_seal();
    if (vk_sync_chain_pending() + 3 > 44) {   // as vk_exec.c par_try: the part's chain has room for 48
        EB.no_room++;
        return 0;
    }
    vk_exec_pass_end(ex);
    VkCommandBuffer pre[2];
    VkCommandBuffer next = vk_sync_chain_ex(2, pre, 1, NULL);
    if (!next) {
        EB.no_room++;
        return 0;
    }
    ex->cb = next;
    ex->dirty = VK_EXEC_DIRTY_ALL;
    vk_exec_draw_new_cb();
    EB.open = 1, EB.pre[0] = pre[0], EB.pre[1] = pre[1], EB.cur = next, EB.pass_ends = vk_exec_pass_ends, EB.used = 0;
    EB.tmask = 0;
    EB.pipe[0] = EB.pipe[1] = VK_NULL_HANDLE, EB.pool[0] = EB.pool[1] = VK_NULL_HANDLE;
    emu_barrier_on(pre[0], VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                   VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    for (uint32_t p = 0; p < n; p++) vkCmdFillBuffer(pre[0], emu_buf, p * EMU_PLANE_BYTES, 64, 0);
    emu_barrier_on(pre[0], VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                   VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
    EB.mark = emu_mark_begin(ex, pre[0], msc, tsc, 1);
    if (!EB.batches++)
        rt_log("vk_exec: emulated mesh draws run in batches of up to %u: their kernels before the pass, the pass unbroken "
               "(REKARINA_MESH_EMU_BATCH)", n);
    if ((rt_trace & RT_TRACE_PERF) && !(EB.batches & 4095))
        rt_log("perf: emulated mesh batches %llu, draws in them %llu, no room in the part %llu, launch count runs %llu",
               (unsigned long long)EB.batches, (unsigned long long)(EB.draws + EB.batches), (unsigned long long)EB.no_room,
               (unsigned long long)__atomic_load_n(&emu_lfix_runs, __ATOMIC_RELAXED));
    EB.used = 1;
    *so = 0;
    return 1;
}

// A batched draw's kernels are recorded into the batch's command buffer i (0 task, 1 mesh) between these two: the
// replay's own command buffer and what it has bound stay as they were (the compute pipeline and the pool's set are
// kept per command buffer; the positions the barrier logic compares, recorded and the *_at marks, are the replay's).
typedef struct {
    VkCommandBuffer cb;
    VkPipeline pipe;
    VkPipelineLayout pool;
    int recorded, barrier_at, pass_end_at, dispatch_end_at, relaxed_at, emu_ready_at, xfer_at;
} EmuSaved;
// While a kernel is recorded into a batch's command buffer, a command the texture cache records at the replay's place
// (vk_texture.c alias_copy, through vk_exec_inline_begin) goes into that command buffer, which is outside any pass: the
// pass it would end is in another command buffer (vk_exec.c vk_exec_inline_begin).
extern _Thread_local VkCommandBuffer vk_exec_pre_cb;
static void emu_batch_enter_(VkExec *ex, VkCommandBuffer cb, VkPipeline pipe, VkPipelineLayout pool, EmuSaved *s) {
    *s = (EmuSaved){ex->cb, B.pipe[1], B.pool_layout[1], ex->recorded, ex->barrier_at, ex->pass_end_at, ex->dispatch_end_at,
                    ex->relaxed_at, ex->emu_ready_at, ex->xfer_at};
    ex->cb = cb;
    vk_exec_pre_cb = cb;
    B.pipe[1] = pipe, B.pool_layout[1] = pool;
}
static void emu_batch_leave_(VkExec *ex, VkPipeline *pipe, VkPipelineLayout *pool, const EmuSaved *s) {
    *pipe = B.pipe[1], *pool = B.pool_layout[1];
    ex->cb = s->cb;
    vk_exec_pre_cb = VK_NULL_HANDLE;
    B.pipe[1] = s->pipe, B.pool_layout[1] = s->pool;
    ex->recorded = s->recorded, ex->barrier_at = s->barrier_at, ex->pass_end_at = s->pass_end_at;
    ex->dispatch_end_at = s->dispatch_end_at, ex->relaxed_at = s->relaxed_at, ex->emu_ready_at = s->emu_ready_at;
    ex->xfer_at = s->xfer_at;
}
static void emu_batch_enter(VkExec *ex, int i, EmuSaved *s) { emu_batch_enter_(ex, EB.pre[i], EB.pipe[i], EB.pool[i], s); }
static void emu_batch_leave(VkExec *ex, int i, const EmuSaved *s) { emu_batch_leave_(ex, &EB.pipe[i], &EB.pool[i], s); }

// ---- Batches of emulated draws inside a chunk (REKARINA_PAR_EMU_BATCH, par_emu_batch in rekarina.ini: 1 by default, 0 off)
// Where every triangle mesh draw runs emulated (no mesh shaders: GTX 9 and 10, RX 5000, the Steam Deck, the ROG Ally
// under RADV; AMD's Windows driver for Navi 21 to 23 and Intel's: the draws with a task), each emulated draw a chunk
// records ends its pass, runs its task and mesh kernels between full barriers and begins the pass again: three drains
// of the GPU a draw. The ground cover's draws are small (a task or two, a few mesh workgroups), so the GPU sat nearly
// idle through each: a Steam Deck spent 9 of a 24 ms frame outside its pass marks (2.0.11-rc.17). The batches of the
// replay thread (REKARINA_MESH_EMU_BATCH, mesh_emu_batch_take) cannot run in chunks and so put every stretch with an
// emulated draw back on the replay thread, which an RX 6600 paid for in frame time (its frames waited on the replay).
// Longshot measured the GPU's side of the same idea on an RX 580: its fallback draws 10.3 -> 5 ms a frame, +27 % fps
// (its PR 3490, RX_VK_FALLBACK_OVERLAP: the stages of up to 8 draws side by side, 4 barriers a batch; ideas only).
// Here the walk gives each chunk of a stretch that may hold an emulated draw two more command buffers ahead of its own
// in the part (vk_exec.c par_try): the chunk records its emulated draws' task kernels into the first and their mesh
// kernels into the second, each draw into a slot of the emulation buffer of its own, and the draws themselves stay in
// its pass, unbroken. The GPU then runs, per chunk:
// - a full barrier (the chunks before it in the part are done with every slot; the game's dispatches before the
//   stretch, whose results the kernels read, are done), the task draws' arguments cleared,
// - the task kernels side by side, a barrier, the launch counts (emu_launches_fix), the mesh kernels side by side,
// - a barrier to the vertex input, then the chunk's own command buffer: its pass and its draws in order.
// Moving a kernel ahead of the draws before it in its pass changes nothing it reads: a stretch holds no op that writes
// memory (they end the walk), as for the replay thread's batches.
// The slots: windows of CEB_WINDOW_SLOTS slots of CEB_SLOT_BYTES, a draw taking as many of one window as its regions
// need at most. A kernel puts its arguments and payloads at its base, its vertices VK_MESH_EMU_VERTEX_OFFSET and its
// indices VK_MESH_EMU_INDEX_OFFSET past it (translator patch 0043); a meshlet takes gfx_shader_emu_share bytes at most of
// either region, so a draw of m meshlets stays inside its slots in every region if they hold m times that, and its
// arguments and payloads (64 KiB and a payload a task, 16 KiB at most). A window's 8 MiB of slots
// keep every draw's arguments under its vertices and every vertex under its indices; window w starts 16 MiB times w
// into the buffer, so its arguments and vertices fill [16w, 16w + 16) MiB and its indices [16w + 48, 16w + 56) MiB:
// three windows never overlap and take 88 MiB (against 64 MiB for draws one by one). A card of less than 4.5 GiB keeps
// one window, 32 slots in 56 MiB, and the buffer its 64 MiB (ceb_windows): a 3 GiB card ran over its budget in the
// village (Roze, 2026-12-02).
// A draw under a task takes 64 meshlets a task at most (MeshStage.EmuTaskLaunches); batched up to CEB_TASKS_MAX tasks
// (8 at first: an eighth of the forest's emulated draws in chunks had more, and every draw of the chunk after them went
// one by one; the slots' size decides now, as it does for a draw without a task).
// Where the windows overlap the regions of an emulated draw one by one (base 0, or the chunks' ring; ceb_base): after such
// a draw no draw of the chunk joins its batch (CEB.closed), so every batched draw comes before it in the chunk and its
// full barrier waits for their reads. A draw in pieces or a kernel with the buffer's address in constants: one by one,
// as before.
// Targets in the feedback layout (every AMD card: attachments the pass's own shaders sample) are no reason to stay out. A
// stretch changes no layout: the pass its chunks begin again was begun with the targets in theirs, before the first
// chunk's two command buffers run, and a kernel that samples one gets it in that layout (in_fbl). They were left out only
// because the replay thread's batches move the layouts, and one such draw closed its chunk's batch for all after it: of
// the first 20,000 emulated draws in chunks a Steam Deck and a Legion Go S batched 1,700 to 2,300 in the benchmark (the
// Market and the field, where the scene's depth is a feedback target), 4,500 to 5,000 stayed out for the layout and
// 12,700 to 13,900 followed one that had (logs of 2.0.12-rc.29 to rc.34, 2026-12-24). REKARINA_PAR_EMU_FBL=0 leaves them
// out as up to 2.0.12-rc.37, and a draw one by one then closes the batch as it did.
#define CEB_SLOT_BYTES (256ull << 10)
#define CEB_WINDOW_SLOTS 32u   // the launch count kernel's mask is 32 bits; 32 x 256 KiB = 8 MiB = VK_MESH_EMU_VERTEX_OFFSET
#define CEB_WINDOWS 3u
#define CEB_WINDOW_BYTES (16ull << 20)
#define CEB_BUFFER_MAX (88ull << 20)   // three windows
#define CEB_TASKS_MAX 64u
#define CEB_PAYLOAD_MAX (16ull << 10)
_Static_assert(CEB_SLOT_BYTES * CEB_WINDOW_SLOTS <= VK_MESH_EMU_VERTEX_OFFSET, "a window's arguments stay under its vertices");
_Static_assert(VK_MESH_EMU_VERTEX_OFFSET + CEB_SLOT_BYTES * CEB_WINDOW_SLOTS <= CEB_WINDOW_BYTES, "and its vertices in the window");
_Static_assert(VK_MESH_EMU_VERTEX_OFFSET + CEB_SLOT_BYTES * CEB_WINDOW_SLOTS <= VK_MESH_EMU_INDEX_OFFSET, "vertices under indices");
_Static_assert(CEB_WINDOW_BYTES * (CEB_WINDOWS - 1) + CEB_WINDOW_BYTES <= VK_MESH_EMU_INDEX_OFFSET, "windows under the indices");
_Static_assert(CEB_WINDOW_BYTES * (CEB_WINDOWS - 1) + VK_MESH_EMU_INDEX_OFFSET + CEB_SLOT_BYTES * CEB_WINDOW_SLOTS <= CEB_BUFFER_MAX,
               "the last window's indices inside the buffer");
static _Thread_local struct {
    VkCommandBuffer pre[2];        // the chunk's command buffers for the task kernels, the mesh kernels (NULL: none)
    int open;                      // the batch began (its first barrier is recorded)
    int closed;                    // an emulated draw went one by one: no later draw of the chunk joins
    uint32_t used;                 // slots handed out (window used / CEB_WINDOW_SLOTS)
    uint32_t tmask[CEB_WINDOWS];   // per window, the first slots of draws under a task (emu_launches_fix)
    uint32_t draws;
    VkPipeline pipe[2];            // the compute pipeline bound in pre[i]
    VkPipelineLayout pool[2];      // the layout the texture pool's set is bound with in pre[i]
    VkPassMark *mark;              // the batch's kernels while a GPU pass-time profile records
    int narrow;                    // the batch began behind chunk_batch_open's narrow barrier
    uint32_t ncount;               // the draws whose meshlets the GPU counts and cuts to their room (chunk_batch_count, emu_task_allot)
    struct { VkDeviceSize so; uint64_t from; uint32_t told, allot, counted; } count[CEB_WINDOW_SLOTS * CEB_WINDOWS];
} CEB;
static uint64_t ceb_batches, ceb_draws, ceb_alone, ceb_full, ceb_said, ceb_pieces;

static int ceb_want(void) {
    static int want = -1;
    if (want < 0) want = rt_knob("PAR_EMU_BATCH", "1");
    return want;
}
static uint32_t ceb_windows(void) {   // the device exists (the emulation buffer is made after it)
    static uint32_t n;
    if (!n) {
        double gib = vk_mem_card_gib();
        n = gib > 0 && gib < 4.5 ? 1u : CEB_WINDOWS;
    }
    return n;
}
// Where the windows start. At 0 they lie over the regions of a draw one by one. With REKARINA_PAR_EMU_APART (the default
// where there is memory to spare: 88 MiB more on a card of 5.5 GiB and up or a GPU that shares the PC's) they start
// behind those regions, so such a draw leaves the batch open: before, every draw of the chunk after it went one by one
// as well (a quarter of all on a GTX 1650, 12,700 of 20,000 on a Steam Deck, 2026-12-24).
static VkDeviceSize ceb_base(void) {
    static int apart = -1;
    if (apart < 0) {
        double gib = vk_mem_card_gib();
        apart = rt_knob("PAR_EMU_APART", gib > 0 && gib < 5.5 ? "0" : "1") != 0;
    }
    return apart ? VK_MESH_EMU_BYTES + 2 * VK_MESH_EMU_RING_BYTES : 0;
}
static VkDeviceSize ceb_buffer_bytes(void) {
    return ceb_base() + CEB_WINDOW_BYTES * (ceb_windows() - 1) + VK_MESH_EMU_INDEX_OFFSET + CEB_SLOT_BYTES * CEB_WINDOW_SLOTS;
}

int vk_exec_draw_chunk_emu_on(void) {
    static int on = -1;
    if (!vk_exec_par_emu()) return 0;   // batches on: the emulated draws end the stretch (decided again once given up)
    if (on < 0) {
        int want = ceb_want();
        // (mode 5: the buffer is made once the emulation is chosen, mesh_emu_ready; a card that keeps its own mesh shaders
        // holds none of its 88 MiB)
        on = want && (mesh_emu_tasks() == 5 || ((mesh_emu_wanted() || mesh_emu_tasks()) && mesh_emu_buffer()));
        if (want)
            rt_log("vk_exec: emulated mesh draws in chunks %s", on ? "run in batches: their kernels ahead of the chunk, its pass "
                                                                     "unbroken (par_emu_batch = 0 turns them off)"
                                                                   : "stay one by one (par_emu_batch needs par_emu and emulated draws)");
    }
    return on;
}

void vk_exec_draw_chunk_emu_set(VkCommandBuffer pre0, VkCommandBuffer pre1) {
    memset(&CEB, 0, sizeof CEB);
    CEB.pre[0] = pre0, CEB.pre[1] = pre1;
}

void vk_exec_draw_chunk_emu_end(void) {
    if (!CEB.pre[0]) return;
    if (CEB.open) {
        // the clears and the task kernels' writes for the launch counts and the mesh kernels (their dispatch arguments)
        emu_barrier_on(CEB.pre[0], (CEB.narrow ? 0 : VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT) | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                       (CEB.narrow ? 0 : VK_ACCESS_2_TRANSFER_WRITE_BIT) | VK_ACCESS_2_SHADER_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                       VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
        if (CEB.ncount) {
            vkCmdBindPipeline(CEB.pre[0], VK_PIPELINE_BIND_POINT_COMPUTE, __atomic_load_n(&emu_split_pipe, __ATOMIC_ACQUIRE));
            for (uint32_t i = 0; i < CEB.ncount; i++)
                emu_split_run(CEB.pre[0], CEB.count[i].so, CEB.count[i].told, CEB.count[i].counted, CEB.count[i].allot, CEB.count[i].from);
            emu_barrier_on(CEB.pre[0], VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                           VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
        }
        for (uint32_t w = 0; w < CEB_WINDOWS && w * CEB_WINDOW_SLOTS < CEB.used; w++) {
            uint32_t n = CEB.used - w * CEB_WINDOW_SLOTS;
            if (CEB.tmask[w])   // (each binds its pipeline: nothing follows in pre[0])
                emu_launches_fix(CEB.pre[0], ceb_base() + w * CEB_WINDOW_BYTES, (uint32_t)CEB_SLOT_BYTES, CEB.tmask[w],
                                 n < CEB_WINDOW_SLOTS ? n : CEB_WINDOW_SLOTS);
        }
        if (CEB.mark) {
            CEB.mark->step = CEB.draws;
            vk_pass_mark_end(CEB.pre[1], CEB.mark);
        }
        emu_barrier_on(CEB.pre[1], VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT, EMU_VERTEX_READS,
                       VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_2_INDEX_READ_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT |
                           VK_ACCESS_2_SHADER_READ_BIT);
        __atomic_fetch_add(&ceb_batches, 1, __ATOMIC_RELAXED);
        __atomic_fetch_add(&ceb_draws, CEB.draws, __ATOMIC_RELAXED);
    }
    vkEndCommandBuffer(CEB.pre[0]);
    vkEndCommandBuffer(CEB.pre[1]);
    CEB.pre[0] = CEB.pre[1] = VK_NULL_HANDLE;
    if ((rt_trace & RT_TRACE_PERF) && __atomic_load_n(&ceb_batches, __ATOMIC_RELAXED) >= 4096 &&
        !__atomic_exchange_n(&ceb_said, 1, __ATOMIC_RELAXED)) {
        uint64_t nb = __atomic_exchange_n(&ceb_batches, 0, __ATOMIC_RELAXED), nd = __atomic_exchange_n(&ceb_draws, 0, __ATOMIC_RELAXED);
        uint64_t na = __atomic_exchange_n(&ceb_alone, 0, __ATOMIC_RELAXED), nf = __atomic_exchange_n(&ceb_full, 0, __ATOMIC_RELAXED);
        rt_log("perf: emulated draws in chunks: %llu batches, %.1f draws each; %llu draws one by one, %llu of them for want of "
               "slots, %llu in pieces (%llu not known yet, %llu known to need them, on every thread)", (unsigned long long)nb, nb ? (double)nd / (double)nb : 0.0, (unsigned long long)na,
               (unsigned long long)nf, (unsigned long long)__atomic_exchange_n(&ceb_pieces, 0, __ATOMIC_RELAXED),
               (unsigned long long)__atomic_exchange_n(&emu_split_new, 0, __ATOMIC_RELAXED),
               (unsigned long long)__atomic_exchange_n(&emu_split_many, 0, __ATOMIC_RELAXED));
        __atomic_store_n(&ceb_said, 0, __ATOMIC_RELAXED);
    }
}

// 1 and the base of this draw's slots (*so) in the chunk's batch; 0: the draw goes one by one (and closes the batch).
// count: the task workgroups under a task, else the mesh workgroups.
// Why the emulated draws of chunks went into a batch or not (CEB_WHY_*), told once after CEB_WHY_TELL draws: which
// draws the batches miss (an indirect draw's count is the GPU's, so it has no slots of a known size).
enum { CEB_WHY_TAKEN, CEB_WHY_NO_CB, CEB_WHY_CLOSED, CEB_WHY_FBL, CEB_WHY_EMPTY, CEB_WHY_FIXED, CEB_WHY_TASKS, CEB_WHY_FULL,
       CEB_WHY_INDIRECT, CEB_WHY_PIECES, CEB_WHY_N, CEB_WHY_TELL = 20000 };
static uint64_t ceb_why[CEB_WHY_N], ceb_why_all;
static int ceb_note(int why) {
    __atomic_fetch_add(&ceb_why[why], 1, __ATOMIC_RELAXED);
    if (__atomic_add_fetch(&ceb_why_all, 1, __ATOMIC_RELAXED) == CEB_WHY_TELL) {
        uint64_t w[CEB_WHY_N];
        for (int i = 0; i < CEB_WHY_N; i++) w[i] = __atomic_load_n(&ceb_why[i], __ATOMIC_RELAXED);
        rt_log("vk_exec: emulated draws in chunks, the first %u: batched %llu; one by one: no batch buffers %llu, after a "
               "draw one by one %llu, feedback layout %llu, empty %llu, kernel with a fixed address %llu, over %u tasks %llu, "
               "slots full %llu, indirect %llu, in pieces %llu", (unsigned)CEB_WHY_TELL, (unsigned long long)w[0],
               (unsigned long long)w[1], (unsigned long long)w[2], (unsigned long long)w[3], (unsigned long long)w[4],
               (unsigned long long)w[5], CEB_TASKS_MAX, (unsigned long long)w[6], (unsigned long long)w[7],
               (unsigned long long)w[8], (unsigned long long)w[9]);
    }
    return 0;
}
// REKARINA_PAR_EMU_IND (default 1): the draws without a task whose workgroups the GPU counts (most plants of the field)
// join a chunk's batch too. The most such a draw launched so far is known (emu_split_pieces): it gets slots for half as
// much again and EMU_IND_SPARE more, EMU_IND_LEAST at least, and the GPU cuts a count past them (mesh_emu_split.comp), so
// it cannot write into the next draw's slots. A count that jumps past that misses its last meshlets until the runtime
// was told, a few frames, in the depth pass and the colour pass alike. A draw not met yet, or one that may fill half its
// kernel's room, goes one by one. Before, all of them did: 18 of the 46 emulated draws a frame of the field on an RTX
// 5070, each with its pass ended and begun again behind full barriers (2026-12-24).
#define EMU_IND_SPARE 64u
#define EMU_IND_LEAST 160u   // 3 MiB of slots for a colour kernel's meshlets
static int emu_ind_on(void) {
    static int on = -1;
    if (on < 0) on = ceb_want() ? rt_knob("PAR_EMU_IND", "1") : 0;
    return RT_KNOB_ON(on) && __atomic_load_n(&emu_split_pipe, __ATOMIC_ACQUIRE);
}
static uint32_t emu_ind_allot(uint32_t peak, uint32_t room) {   // 0: one by one
    if (!peak || !emu_ind_on()) return 0;
    uint32_t n = peak + peak / 2 + EMU_IND_SPARE;
    if (n < EMU_IND_LEAST) n = EMU_IND_LEAST;
    return n < room ? n : room;
}
int vk_exec_draw_chunk_ind_on(void) { return emu_ind_on(); }
// REKARINA_PAR_EMU_TASK (default 1): a draw under a task gets room in a batch for twice the most it launched so far and
// EMU_IND_SPARE / 2 more, a quarter of what its tasks may launch at least, and the GPU cuts what passes that, whole tasks at
// a time (mesh_emu_split.comp), as with a counted draw. A task may launch 64 meshlets and the game's ground cover launches
// 1 to 4: with room for all 64 a batch of the Market held 3.6 draws and most of the rest went one by one for want of
// slots (2026-12-24). A draw not met yet gets room for all it may launch.
static int emu_task_on(void) {
    static int on = -1;
    if (on < 0) on = ceb_want() ? rt_knob("PAR_EMU_TASK", "1") : 0;
    return RT_KNOB_ON(on) && __atomic_load_n(&emu_split_pipe, __ATOMIC_ACQUIRE);
}
static uint32_t emu_task_allot(uint32_t peak, uint32_t tasks, uint32_t room) {
    const uint32_t all = tasks < room / 64 ? tasks * 64 : room, least = all / 4;
    if (!peak) return all;
    uint32_t n = 2 * peak + EMU_IND_SPARE / 2;
    if (n < least) n = least;
    return n < all ? n : all;
}

static int ceb_gate(int alone, int pieces) {
    if (!ceb_want()) return 0;
    if (alone) return ceb_note(CEB_WHY_INDIRECT);
    if (pieces) return ceb_note(CEB_WHY_PIECES);
    return 1;
}

static int ceb_fbl_on(void) {
    static int on = -1;
    if (on < 0) on = rt_knob("PAR_EMU_FBL", "1");
    return RT_KNOB_ON(on);
}
// REKARINA_PAR_EMU_BATCH_NARROW: the batch waits for what its kernels need and not for the fragment work before it. Its
// full barrier let the GPU run dry ahead of every batch, some 30 times a frame on a Steam Deck in the field, and the kernels
// ran alone behind it. They need the vertex reads of the draws before (the slots are theirs again), the kernels before
// and the game's dispatches (as in mesh_emu_before_kernels), and a copy of the game's where one came since the last full
// barrier; the chunk's own pass waits for the fragment work before it with a barrier of its own (vk_exec.c
// par_fragment_barrier). The heads are cleared by a kernel (mesh_emu_heads.comp) and a count is read where it is: a fill
// or a copy of the driver's would have RADV wait for the fragment work again.
static int ceb_narrow(void) {
    static int on = -1;
    if (on < 0) {
        on = rt_knob("PAR_EMU_BATCH_NARROW", "1") && __atomic_load_n(&emu_heads_pipe, __ATOMIC_ACQUIRE) &&
             __atomic_load_n(&emu_split_pipe, __ATOMIC_ACQUIRE);
        if (on) rt_log("vk_exec: the batches of emulated draws in chunks run beside the fragment work before them (par_emu_batch_narrow)");
    }
    return on;
}
static void chunk_batch_open(VkExec *ex) {
    CEB.open = 1;
    CEB.narrow = ceb_narrow();
    if (!CEB.narrow) {   // everything before the chunk done: the earlier chunks' reads of the slots, the game's writes
        emu_barrier_on(CEB.pre[0], VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
        return;
    }
    const VkPipelineStageFlags2 xfer = ex->xfer_at > ex->barrier_at ? VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT : 0;
    emu_barrier_on(CEB.pre[0], VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | xfer | EMU_VERTEX_READS,
                   VK_ACCESS_2_SHADER_WRITE_BIT | (xfer ? VK_ACCESS_2_TRANSFER_WRITE_BIT : 0),
                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
    const uint64_t a = __atomic_load_n(&emu_addr, __ATOMIC_ACQUIRE) + ceb_base();
    const uint32_t w[4] = {(uint32_t)a, (uint32_t)(a >> 32), (uint32_t)CEB_SLOT_BYTES, (uint32_t)CEB_WINDOW_BYTES};
    vkCmdBindPipeline(CEB.pre[0], VK_PIPELINE_BIND_POINT_COMPUTE, __atomic_load_n(&emu_heads_pipe, __ATOMIC_ACQUIRE));
    vkCmdPushConstants(CEB.pre[0], emu_heads_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof w, w);
    vkCmdDispatch(CEB.pre[0], ceb_windows(), 1, 1);
}

// count: the workgroups, or the tasks; allot: the meshlets to make room for where the GPU cuts them to that, 0: all it may launch.
static int chunk_batch_take(VkExec *ex, const GfxShader *msc, const GfxShader *tsc, uint32_t count, uint32_t allot,
                            uint32_t max_meshlets, VkDeviceSize *so) {
    if (!CEB.pre[0]) return ceb_note(CEB_WHY_NO_CB);
    if (CEB.closed) return ceb_note(CEB_WHY_CLOSED);
    if (ex->nfbl && !ceb_fbl_on()) return ceb_note(CEB_WHY_FBL);
    if (!max_meshlets || !count) return ceb_note(CEB_WHY_EMPTY);
    if (emu_kernel_fixed(msc) || (tsc && emu_kernel_fixed(tsc))) return ceb_note(CEB_WHY_FIXED);
    if (tsc && count > CEB_TASKS_MAX) return ceb_note(CEB_WHY_TASKS);
    uint64_t meshlets = allot ? allot : tsc ? (uint64_t)count * 64u : count;   // MeshStage.EmuTaskLaunches launches a task at most
    if (meshlets > max_meshlets) meshlets = max_meshlets;
    uint64_t bytes = meshlets * gfx_shader_emu_share(msc);   // of the vertex or the index region, whichever takes more
    uint64_t head = 64;                                       // arguments, launches, payloads
    if (tsc) {
        const uint32_t a = gfx_shader_emu_payload(msc), b = gfx_shader_emu_payload(tsc), most = a > b ? a : b;
        head = (64ull << 10) + count * (a && b && most < CEB_PAYLOAD_MAX ? most : CEB_PAYLOAD_MAX);
    }
    if (bytes < head) bytes = head;
    uint32_t k = (uint32_t)((bytes + CEB_SLOT_BYTES - 1) / CEB_SLOT_BYTES), at = CEB.used;
    if (at % CEB_WINDOW_SLOTS + k > CEB_WINDOW_SLOTS) at = (at / CEB_WINDOW_SLOTS + 1) * CEB_WINDOW_SLOTS;   // the next window
    if (k > CEB_WINDOW_SLOTS || at + k > CEB_WINDOW_SLOTS * ceb_windows()) {
        __atomic_fetch_add(&ceb_full, 1, __ATOMIC_RELAXED);
        return ceb_note(CEB_WHY_FULL);
    }
    if (!CEB.open) {
        chunk_batch_open(ex);
        CEB.mark = emu_mark_begin(ex, CEB.pre[0], msc, tsc, 1);
        static uint8_t first;
        if (!__atomic_exchange_n(&first, 1, __ATOMIC_RELAXED))
            rt_log("vk_exec: the first batch of emulated mesh draws in a chunk (slots of %llu KiB, %u a batch in %u windows)",
                   (unsigned long long)(CEB_SLOT_BYTES >> 10), CEB_WINDOW_SLOTS * ceb_windows(), ceb_windows());
    }
    *so = ceb_base() + (VkDeviceSize)(at / CEB_WINDOW_SLOTS) * CEB_WINDOW_BYTES + (VkDeviceSize)(at % CEB_WINDOW_SLOTS) * CEB_SLOT_BYTES;
    if (tsc) {   // the index count and the meshlet counter start at zero (not the mesh kernel's arguments, the task kernel's)
        if (!allot) CEB.tmask[at / CEB_WINDOW_SLOTS] |= 1u << (at % CEB_WINDOW_SLOTS);
        if (!CEB.narrow) {
            vkCmdFillBuffer(CEB.pre[0], emu_buf, *so, 20, 0);
            vkCmdFillBuffer(CEB.pre[0], emu_buf, *so + VK_MESH_EMU_COUNTER_OFFSET, 4, 0);
        }
    }
    CEB.used = at + k;
    CEB.draws++;
    ceb_note(CEB_WHY_TAKEN);
    return 1;
}

static void chunk_batch_cut(VkDeviceSize so, uint32_t told, uint32_t allot, uint32_t counted, uint64_t from) {
    CEB.count[CEB.ncount].so = so, CEB.count[CEB.ncount].told = told, CEB.count[CEB.ncount].from = from;
    CEB.count[CEB.ncount].allot = allot, CEB.count[CEB.ncount++].counted = counted;
}
// A draw in the batch whose workgroups the GPU counts: its index count starts at 0 (no workgroup runs for a count of 0) and
// the count goes into its head, where emu_split_run cuts it to the draw's room at the chunk's end.
static void chunk_batch_count(VkDeviceSize so, VkBuffer ib, VkDeviceSize io, uint32_t told, uint32_t allot) {
    if (CEB.narrow) {
        VkBufferDeviceAddressInfo ii = {.sType = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, .buffer = ib};
        return chunk_batch_cut(so, told, allot, 0x80000000u, emu_bda(vk_ctx()->device, &ii) + io);
    }
    vkCmdFillBuffer(CEB.pre[0], emu_buf, so, 20, 0);
    VkBufferCopy cp = {io, so + EMU_SPLIT_COUNT_OFFSET, 4};
    vkCmdCopyBuffer(CEB.pre[0], ib, emu_buf, 1, &cp);
    chunk_batch_cut(so, told, allot, 0x80000000u, 0);
}

// The game shades its plants with an EQUAL depth test against a depth pass drawn before it by ANOTHER mesh shader of the
// same task (the Market's potted plants: kernel 3cb65f47 writes the depth with LESS, kernel 925c3c3d shades with EQUAL,
// one frame logged with REKARINA_MESH_EMU_LOG on the RTX, 2026-11-30). On the console both compute the same position
// bit for bit; as two compute kernels a compiler is free to round them differently (a multiply and an add fused in one
// and not the other), and a position one bit off moves the whole triangle's depth: the shading pass fails the test on
// the whole leaf and the lighting shows the empty g-buffer, white (an RX 6800's Market under RADV, a frame or a few at a
// time; RX 6000 under Windows in the forest, 2.0.x). REKARINA_MESH_EMU_DEPTH=relax (2.0.5-rc.1 and rc.2 by default, a
// test since) makes such a draw test LESS_OR_EQUAL with a bias of MESH_EMU_BIAS_UNITS and MESH_EMU_BIAS_SLOPE toward the
// camera instead (both dynamic state: no other pipeline). That takes more than the depth pass's own surface: on the RTX
// through the same path (the forest from the save, the camera still, 30 consecutive frames, the pixels that flip and
// flip back), 0.09 and 0.11 % with EQUAL against 0.17 % with LESS_OR_EQUAL and no bias and 0.19-0.27 % with biases of 4
// to 16 units (2026-11-30), the ground's plants shimmering: a tester's RX 6000 saw the white gone and the plants flicker
// and look wrong. So EQUAL is the default again, and the white is the compilers' to fix (vk_pipeline.c
// REKARINA_MESH_EMU_OPT). REKARINA_MESH_EMU_DEPTH=exact is the default's name.
// Except on NVIDIA cards whose mesh draws run emulated (no mesh shaders: GTX 10 and older; 2026-12-07): a GTX 1060
// 3GB showed whole leaves white for a frame or two all over the forest with EQUAL, fewer with relax at -4 units,
// slope -1, and none in its clips at -16 units, slope -2; on the RTX through the same path that bias flickered no
// more than -4/-1 (0.19 against 0.21 % of pixels flipping back, 0.10 % with EQUAL). There, unset (or auto) relaxed
// with -16/-2 (emu_relax_auto); AMD keeps EQUAL, where a tester saw the relaxed plants flicker. Since 2026-12-15 the
// strict multiplies (gfx_shader.c strict_fmul_on) are auto there instead, which make the two kernels' positions agree,
// and the relax let leaf cards show through the haze on a GTX 1050 Ti: auto relaxes only with them turned off.
#define MESH_EMU_BIAS_UNITS (-4.0f)
#define MESH_EMU_BIAS_SLOPE (-1.0f)
extern _Thread_local int vk_pipeline_emu_relax;   // vk_pipeline.c vk_pipeline_set_dynamic
static uint64_t emu_relaxed;
static int mesh_emu_cond(void) {   // REKARINA_MESH_EMU_COND (default 1): the emulated draw under the game's GPU condition
    static int on = -1;
    if (on < 0) {
        on = rt_knob("MESH_EMU_COND", "1");
        if (!on) rt_log("vk_exec: emulated mesh draws are drawn outside the game's render conditions (REKARINA_MESH_EMU_COND=0)");
    }
    return on;
}
static int emu_relax_auto;   // the relax is the default here (NVIDIA, mesh draws emulated): bias -16 units, slope -2
static int mesh_emu_depth_relax(const VkExec *ex) {
    static int on = -1;
    if (on < 0) {
        const char *e = cfg_get("REKARINA_MESH_EMU_DEPTH");
        int unset = !e || !*e || !strcmp(e, "auto");
        extern int gfx_shader_strict_fmul(void);
        emu_relax_auto = unset && hw_pol.nvidia && mesh_emu_wanted() && !gfx_shader_strict_fmul();
        on = e && !strcmp(e, "relax") ? 1 : e && !strcmp(e, "alt") ? 2 : emu_relax_auto ? 1 : 0;   // DEBUG-EMUALT: alt
        if (on)
            rt_log("vk_exec: emulated mesh draws that test depth EQUAL without writing it test LESS_OR_EQUAL with a small "
                   "bias toward the camera%s", on == 2 ? " in odd frames only (REKARINA_MESH_EMU_DEPTH=alt)"
                   : emu_relax_auto ? " (the default on an NVIDIA card without mesh shaders; mesh_emu_depth = exact "
                                      "turns it off)" : " (REKARINA_MESH_EMU_DEPTH=relax)");
    }
    if (on == 2 && !(__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) & 1)) return 0;
    return on && ex->pipe.ds.dt && ex->pipe.ds.df == NVN_DEPTH_FUNC_EQUAL && !ex->pipe.ds.dw;
}

// DEBUG-EMUPEEK: REKARINA_MESH_EMU_PEEK=<frame>: after each emulated draw's mesh kernel in that frame, the draw's 64-byte
// head (its indexed arguments; under a task the mesh kernel's dispatch and the meshlets taken, VK_MESH_EMU_*) is copied
// back and logged at the fence against the meshlets the buffer holds: "EMUPEEK f <frame> d <n> <msc> task <0|1> index
// count <n> meshlets drawn <n> taken <n> max <n>". A draw that takes more than max loses the rest, which ones by the
// counter's order on the GPU.
#define EP_N 512
typedef struct { uint64_t frame; uint32_t n, max, prims, task, sampled, ind, batch; char key[17]; } EpMeta;
static VkBuffer ep_buf;
static VmaAllocation ep_alloc;
static uint32_t *ep_map, ep_next;
static EpMeta ep_meta[EP_N];
static void ep_done(void *arg) {
    const EpMeta *m = arg;
    const uint32_t *w = ep_map + (size_t)m->n * 16;
    // the meshlets it asked for: under a task the counter, of an indirect draw its workgroups (at most a meshlet each)
    uint32_t asked = m->task ? w[12] : m->ind ? w[13] : 0;
    if (m->sampled) {   // a sampled frame (ep_record): only a draw that lost meshlets is logged
        static volatile int32_t said;
        if (asked > m->max && __atomic_fetch_add(&said, 1, __ATOMIC_RELAXED) < 30)
            rt_log("vk_exec: frame %llu: an emulated mesh draw %s took %u meshlets where the buffer holds %u: %u "
                   "were not drawn (mesh kernel %s%s)", (unsigned long long)m->frame, m->task ? "under a task" : "with an indirect count",
                   asked, m->max, asked - m->max, m->key, m->batch ? ", in a batch" : "");
        return;
    }
    uint32_t drawn = m->prims ? w[0] / (m->prims * 3) : 0;
    rt_log("EMUPEEK f %llu d %u %s task %u ind %u batch %u index count %u meshlets drawn %u taken %u max %u%s", (unsigned long long)m->frame,
           m->n, m->key, m->task, m->ind, m->batch, w[0], drawn, m->task || m->ind ? asked : drawn, m->max,
           asked > m->max ? "  OVER: the rest dropped" : "");
}
static void ep_record(VkExec *ex, VkDeviceSize so, const uint8_t *k8, uint32_t max, uint32_t prims, int task, VkBuffer ib,
                      VkDeviceSize io, int batch) {
    static int on = -1;
    static uint64_t from, every = 1024;
    if (on < 0) {
        const char *e = cfg_get("REKARINA_MESH_EMU_PEEK");
        on = e && *e;
        from = on ? strtoull(e, NULL, 0) : 0;
        const char *s = cfg_get("REKARINA_MESH_EMU_SAMPLE");   // DEBUG-EMUPEEK: one frame in that many is looked at instead
        if (s && atoi(s) > 1) every = (uint64_t)atoi(s);
    }
    uint64_t fr = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    // Without the knob one frame in 1024 is looked at, its emulated draws under a task or with an indirect count only (ib,
    // io: the count's copy), batched ones too (recorded in the batch's buffer behind the kernel): such a draw that takes
    // more meshlets than its mesh kernel's room in the buffer loses the rest without a trace, which ones by the
    // counter's order on the GPU, and a colour kernel holds fewer than its depth kernel (more vec4s a vertex): the
    // depth pass then has blades the colour pass lacks, white on screen. The log names such a draw (64 bytes copied a
    // task draw in that frame, the ring's records long done when it comes round again).
    int sampled = 0;
    if (!on) {
        if ((!task && !ib) || fr % every != every / 2) return;
        sampled = 1;
    } else if (fr != from || ep_next >= EP_N) return;
    if (!ep_buf) {
        VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = (VkDeviceSize)EP_N * 64,
                                 .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT};
        VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                                      .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT};
        VmaAllocationInfo info;
        if (vmaCreateBuffer(vk_ctx()->vma, &bi, &ai, &ep_buf, &ep_alloc, &info) != VK_SUCCESS) { on = 0; return; }
        ep_map = info.pMappedData;
    }
    uint32_t n = ep_next++ % EP_N;
    EpMeta *m = &ep_meta[n];
    *m = (EpMeta){fr, n, max, prims, (uint32_t)task, (uint32_t)sampled, ib != VK_NULL_HANDLE, (uint32_t)batch, {0}};
    for (int i = 0; i < 8; i++) snprintf(m->key + 2 * i, 3, "%02x", k8[i]);
    VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           .srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT, .dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                           .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT};
    VkDependencyInfo dep = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(ex->cb, &dep);
    VkBufferCopy cp = {so, (VkDeviceSize)n * 64, 64};
    vkCmdCopyBuffer(ex->cb, emu_buf, ep_buf, 1, &cp);
    if (ib && !task) {   // over the head's unused word 13
        VkMemoryBarrier2 wb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                               .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT, .dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT,
                               .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT};
        VkDependencyInfo wd = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &wb};
        vkCmdPipelineBarrier2(ex->cb, &wd);
        VkBufferCopy ic = {io, (VkDeviceSize)n * 64 + 52, 4};
        vkCmdCopyBuffer(ex->cb, ib, ep_buf, 1, &ic);
        ex->recorded += 2;
    }
    ex->recorded += 2;
    vk_completion_add(ex->fence, ep_done, m);
}

// ---- Emulated mesh draws inside a stretch's chunk (REKARINA_PAR_EMU, default 1)
// Every mesh draw runs emulated on a card without mesh shaders (the RX 5000 cards), every triangle one on AMD's Windows
// driver for Navi 21 to 23 and on Intel's (mesh_emu_tasks). Each ended the draw stretch it was in (vk_exec.c par_try),
// so most of a frame's draws were recorded by the replay thread itself: an RX 5700 XT's sections at the Market (a
// player's report, 2026-12-02, 2.0.9-rc.2) showed 2,030 resource binds a frame on the replay thread against 290 on an
// RTX whose mesh draws are its own, 11 chunks a frame against 38, and the replay at 17.8 ms of a 19.5 ms frame with
// the GPU busy 14.2 ms. A direct emulated draw is now a draw of the stretch: its chunk records it as the replay thread
// would, with its pass ended for the kernels and begun again after them (vk_exec_inline_begin / _end: a full barrier,
// the chunk's own rendering info), the same commands in the same order on the GPU. What differs on a chunk thread:
// - the occlusion query: the walk cut the segment at this draw (vk_exec.c par_try) and gave it a slot of its own; the
//   query of the draws before it ends inside their pass, and the draw's slot begins after the kernels (or at the next
//   draw, if this one is skipped before them);
// - the barriers are full ones (no narrow barriers, no argument ring: slot 0 with its clear, as a kernel with marker
//   constants has it), and no batch (mesh_emu_batch_take is the replay thread's; with batches on the draws end the
//   stretch as before);
// - the emulation buffer is made on the replay thread before the chunks (vk_exec_draw_par_prepare).
// An indirect mesh draw still ends the stretch (its count copies end the pass).
static _Thread_local int emu_chunk_q = -2;   // the draw's query slot while its kernels are recorded (-2: none held)
// (asked anew each time: the batches may be given up in play, emu_batch_drop_frame, and the stretches' draws go to
// their chunks from the next walk on)
int vk_exec_par_emu(void) {
    static int want = -1;
    if (want < 0) {
        want = rt_knob("PAR_EMU", "1");
        int on = want && !mesh_emu_batch_n();
        if (want && (mesh_emu_wanted() || mesh_emu_tasks()))
            rt_log("vk_exec: emulated mesh draws %s", on ? "are recorded in the draw stretches' chunks (REKARINA_PAR_EMU=0: they end "
                                                           "the stretch)" : "end the draw stretch (batches are on)");
    }
    return want && !mesh_emu_batch_n();
}

static int mesh_emu_ready(void) {
    if (mesh_emu_tasks() == 5 && !__atomic_load_n(&mesh_auto_emu, __ATOMIC_ACQUIRE)) return 0;   // no buffer while native
    return vk_exec_par_emu() && (mesh_emu_wanted() || mesh_emu_tasks()) ? mesh_emu_buffer() : 0;
}

// REKARINA_PAR_EMU_NARROW=1 (par_emu_narrow in rekarina.ini; off by default until a Steam Deck and an RX 6000 measure
// it). An emulated draw a chunk records ends its pass behind a full barrier, runs its kernels with a full barrier
// between them and begins the pass again behind another (vk_exec_inline_end 2): three drains of the GPU a draw, on the
// paths where every triangle mesh draw runs emulated. A Steam Deck's GPU was busy ~25 ms a frame with ~15 ms in its
// passes (a tester's rc.8 log, 2026-12-07; the RTX shows no such gap). With the switch the draws of a chunk take
// argument slots of a ring of their own (VK_MESH_EMU_RING_BYTES past the replay thread's ring, the regions behind
// each slot moving with it as there): cleared behind a full barrier at the chunk's first such draw, and again when it is
// used up or when the chunk recorded anything else between its passes since the last such draw (a copy, whose transfer
// writes a narrow barrier would have to wait for; vk_exec.c vk_exec_chunk_inlines counts). The barriers then:
// - before the kernels: the earlier kernels' writes done and the earlier emulated draws' vertex reads (their regions
//   overlap the next slot's), not the fragment work, which runs on beside the kernels;
// - after the task kernel: its writes for the mesh kernel and its indirect arguments;
// - before the draw: the kernels' writes for the vertex input, and the attachments written before the pass ended for
//   the pass begun again: one wait for the fragment work, where there were three.
// Kernels of an older translation (emu_kernel_fixed) and images in the feedback layout keep the full barriers.
static int par_emu_narrow(void) {
    static int on = -1;
    if (on < 0) {
        on = rt_knob("PAR_EMU_NARROW", mesh_emu_tasks() == 5 ? "1" : "0");
        if (on) rt_log("vk_exec: emulated mesh draws in chunks: narrow barriers and a ring of their own (par_emu_narrow)");
    }
    return on;
}
static _Thread_local uint32_t cring_next, cring_inl;   // the slots left, handed out from the top down as mesh_emu_slot's
static void chunk_ring_reset(void) { cring_next = 0; }
extern _Thread_local uint32_t vk_exec_chunk_inlines;
// After the chunk's pass ended for this draw: the ring has a cleared head left and only the previous emulated draw
// went between the passes since.
static int chunk_ring_live(void) { return cring_next && vk_exec_chunk_inlines == cring_inl + 1; }
static void emu_barrier_on(VkCommandBuffer cb, VkPipelineStageFlags2 src, VkAccessFlags2 sa, VkPipelineStageFlags2 dst,
                           VkAccessFlags2 da);
// The draw's argument slot in the chunks' ring; live 0: a full barrier was just recorded, so no earlier work reads a
// head and the ring is cleared first.
static VkDeviceSize chunk_ring_slot(VkExec *ex, int live) {
    if (!live) {
        vkCmdFillBuffer(ex->cb, emu_buf, VK_MESH_EMU_RING_BYTES, VK_MESH_EMU_RING_BYTES, 0);
        emu_barrier_on(ex->cb, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                       VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
        ex->recorded += 2;
        cring_next = VK_MESH_EMU_SLOTS;
    }
    cring_inl = vk_exec_chunk_inlines;
    return VK_MESH_EMU_RING_BYTES + (VkDeviceSize)(--cring_next) * VK_MESH_EMU_SLOT_BYTES;
}

static void mesh_emulate_(VkExec *ex, const p_draw_mesh *d, const p_draw_mesh_ind *di);
static void mesh_emulate(VkExec *ex, const p_draw_mesh *d, const p_draw_mesh_ind *di) {
    if (!vk_par_worker) return mesh_emulate_(ex, d, di);
    if (ex->render_disabled || !ex->prog) return;   // (the walk cut nothing and gave no slot for it)
    emu_chunk_q = vk_exec_oq_worker_pend_take();
    vk_exec_oq_worker_end(ex);
    mesh_emulate_(ex, d, di);
    // skipped before its kernels: the next draw begins it, or it stays unbegun when it was left out (vk_exec_xfer.c OW)
    if (emu_chunk_q != -2) vk_exec_oq_worker_slot_back(emu_chunk_q);
    emu_chunk_q = -2;
}

static void emu_chunk_full(VkExec *ex) {   // ALL to ALL, as vk_exec_barrier outside a pass
    VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT, .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT};
    VkDependencyInfo dep = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(ex->cb, &dep);
    ex->recorded++;
}

static void mesh_emulate_(VkExec *ex, const p_draw_mesh *d, const p_draw_mesh_ind *di) {
    if (ex->render_disabled || !ex->prog) return;
    const int chunk = vk_par_worker;
    const uint8_t *ctl, *code;
    uint32_t len;
    int task = find_stage(ex->prog, NVN_STAGE_TS, &ctl, &code, &len);
    {   // REKARINA_MESH_EMULATE_TASKS=0: draws with a task shader are skipped (as before 2026-11-15)
        static int tasks = -1;
        if (tasks < 0) tasks = rt_knob("MESH_EMULATE_TASKS", "1");
        if (task && !tasks) return vk_exec_oq_draw_lost(ex);
    }
    if (!di && !d->count) return;
    if (!mesh_emu_buffer()) return vk_exec_oq_draw_lost(ex);
    int present = 0, pending = 0;
    sf_msc = 1;
    const GfxShader *msc = shader_for(ex, NVN_STAGE_MS, &present, &pending, 0);
    int tpending = 0;
    const GfxShader *tsc = task ? shader_for(ex, NVN_STAGE_TS, &present, &tpending, 0) : NULL;
    sf_msc = 0;
    // Left out while its kernels translate or their pipelines build (below): counted as the mesh stage's skips are
    // (left_out), so an arrival hold waits for these draws too. Without it a card whose mesh draws are all emulated
    // (no mesh shaders: a GTX 1050 Ti 4GB, which builds its compute pipelines at their first dispatch) showed its
    // first frames after the hold with holes: about 90 emulation kernels were built in play at the field's arrival, 5 to
    // 9 ms each from the driver's cache, past the 4 ms a dispatch waits (sunrihui, 2.0.12-rc.15).
    if (pending || tpending)   // its kernels translate beside
        return skip_hole(ex, &ex->pipe), left_out(LO_MESH_SHADER, ex->prog->serial, pending ? msc : tsc), vk_exec_oq_draw_lost(ex);
    if (!msc || (task && !tsc)) return vk_exec_oq_draw_lost(ex);
    uint32_t vec4s, max_meshlets;
    const uint8_t *locs;
    gfx_shader_meshc(msc, &vec4s, &max_meshlets, &locs);
    {   // DEBUG-MESHEMU: REKARINA_MESH_EMU_LOG=<frame>: the emulated draws of that frame (first: the first 64 of the run);
        // REKARINA_MESH_EMU_SKIP=<key prefix>[,...]
        static int64_t logf = -2;
        static int nfirst;
        static const char *skip;
        if (logf == -2) {
            const char *e = cfg_get("REKARINA_MESH_EMU_LOG");
            logf = e && !strcmp(e, "first") ? -3 : e && *e ? atoll(e) : -1;
            skip = cfg_get("REKARINA_MESH_EMU_SKIP");
        }
        char hx[17], thx[17] = "-";
        const uint8_t *k8 = gfx_shader_key(msc);
        for (int i = 0; i < 8; i++) snprintf(hx + 2 * i, 3, "%02x", k8[i]);
        static int64_t logn = -1;   // REKARINA_MESH_EMU_LOGN=<frames> (default 1): that many frames from REKARINA_MESH_EMU_LOG
        if (logn < 0) {
            const char *e = cfg_get("REKARINA_MESH_EMU_LOGN");
            logn = e && *e ? atoll(e) : 1;
        }
        uint64_t lfr = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
        if ((logf >= 0 && lfr >= (uint64_t)logf && lfr < (uint64_t)(logf + logn)) || (logf == -3 && nfirst++ < 64)) {
            for (int i = 0; tsc && i < 8; i++) snprintf(thx + 2 * i, 3, "%02x", gfx_shader_key(tsc)[i]);
            {   // DEBUG-MESHEMU2: the draw's bindings for the task and mesh stages (which draws of two passes are one object's)
                char bl[1400];
                int o = 0;
                static const int stg[2] = {NVN_STAGE_TS, NVN_STAGE_MS};
                for (int s = 0; s < 2 && o < (int)sizeof bl - 80; s++) {
                    o += snprintf(bl + o, sizeof bl - (size_t)o, " %s ubo", s ? "M" : "T");
                    for (int i = 0; i < 18 && o < (int)sizeof bl - 60; i++)
                        if (ex->ubo[stg[s]][i].addr)
                            o += snprintf(bl + o, sizeof bl - (size_t)o, " %d:%llx/%llx", i, (unsigned long long)ex->ubo[stg[s]][i].addr,
                                          (unsigned long long)ex->ubo[stg[s]][i].size);
                    o += snprintf(bl + o, sizeof bl - (size_t)o, " ssbo");
                    for (int i = 0; i < 16 && o < (int)sizeof bl - 60; i++)
                        if (ex->ssbo[stg[s]][i].addr)
                            o += snprintf(bl + o, sizeof bl - (size_t)o, " %d:%llx/%llx", i, (unsigned long long)ex->ssbo[stg[s]][i].addr,
                                          (unsigned long long)ex->ssbo[stg[s]][i].size);
                }
                uint64_t ph = 1469598103934665603ull;
                for (int i = 0; i < NVN2_PUSH_SIZE; i++) ph = (ph ^ ex->push[0][i]) * 1099511628211ull;
                char ll[100];
                int lo = 0;
                for (uint32_t i = 0; i + 1 < vec4s && lo < 90; i++) lo += snprintf(ll + lo, sizeof ll - (size_t)lo, "%s%u", i ? "," : "", locs[i]);
                ll[lo] = 0;
                rt_log("MESHEMU2 frame %llu msc %s locs [%s] ind %llx push %016llx%s", (unsigned long long)lfr, hx, ll,
                       di ? (unsigned long long)di->ind : 0ull, (unsigned long long)ph, bl);
            }
            // with the pass and the depth state (NVN depth func, test, write) and the colour targets written: a depth pass and
            // the colour pass that tests EQUAL against it pair up by the same pass size and mesh shader
            rt_log("MESHEMU msc %s tsc %s vec4s %u locs %u max %u%s count %d first %d frame %llu pass %ux%u df %d dt %d dw %d "
                   "colours %d", hx, thx, vec4s, vec4s - 1,
                   max_meshlets, di ? " indirect" : "", di ? -1 : (int)d->count, di ? -1 : (int)d->first,
                   (unsigned long long)__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED), ex->pass_w, ex->pass_h,
                   (int)ex->pipe.ds.df, (int)ex->pipe.ds.dt, (int)ex->pipe.ds.dw, (int)ex->pass_ncolor);
        }
        if (skip && strstr(skip, hx)) return;
        static const char *save;   // REKARINA_MESH_EMU_SAVE=<key prefix>:<dir>: that shader's kernel and its mesh stage, once
        static int saved;
        if (!save) save = cfg_get("REKARINA_MESH_EMU_SAVE") ? cfg_get("REKARINA_MESH_EMU_SAVE") : "";
        const char *colon = strchr(save, ':');
        if (colon && !saved && !strncmp(hx, save, (size_t)(colon - save))) {
            saved = 1;
            int pr2 = 0, pe2 = 0;
            const GfxShader *ms = shader_for(ex, NVN_STAGE_MS, &pr2, &pe2, 0);
            const GfxShader *two[2] = {msc, ms};
            for (int i = 0; i < 2; i++) {
                if (!two[i]) continue;
                uint64_t nw;
                const uint32_t *code = gfx_shader_spirv(two[i], &nw);
                char path[600];
                snprintf(path, sizeof path, "%s/%s_%s.spv", colon + 1, i ? "ms" : "msc", hx);
                FILE *f = fopen(path, "wb");
                if (f) fwrite(code, 4, nw, f), fclose(f);
            }
            rt_log("MESHEMU saved %s (mesh stage %s)", hx, ms ? "too" : "missing");
        }
    }
    const GfxShader *vs = gfx_shader_meshc_vs(msc);
    if (!vs) return vk_exec_oq_draw_lost(ex);
    const VkPipeInfo *info = NULL;
    VkPipeline cp = vk_pipeline_compute(msc, &info);
    if (vk_pipeline_compute_pending())
        return skip_hole(ex, &ex->pipe), left_out(LO_MESH_PIPE, ex->prog->serial, msc), vk_exec_oq_draw_lost(ex);
    if (!cp || !info)
        return vk_exec_oq_draw_lost(ex), warn_once(W_PIPELINE, "an emulated mesh shader's compute pipeline could not be built: skipped");
    const VkPipeInfo *tinfo = NULL;
    VkPipeline tp = task ? vk_pipeline_compute(tsc, &tinfo) : VK_NULL_HANDLE;
    if (task && vk_pipeline_compute_pending())
        return skip_hole(ex, &ex->pipe), left_out(LO_MESH_PIPE, ex->prog->serial, tsc), vk_exec_oq_draw_lost(ex);
    if (task && (!tp || !tinfo))
        return vk_exec_oq_draw_lost(ex), warn_once(W_PIPELINE, "an emulated task shader's compute pipeline could not be built: skipped");
    VkBuffer ib = VK_NULL_HANDLE;
    VkDeviceSize io = 0;
    if (di && chunk) {
        if (!mesh_ind_chunk(&ib, &io))
            return warn_once(W_INDIRECT, "mesh draw arguments at %#llx are not backed or not aligned: skipped", (unsigned long long)di->ind);
        c0_mesh_first = 0;
    } else if (di) {   // the {count, 1, 1} copies of the stretch's indirect mesh draws, as for the real draws below
        if (!mesh_ind_find(di->ind, &ib, &io)) {
            vk_exec_pass_end(ex);
            cb_res(ex);
            vk_exec_barrier(ex);
            mesh_ind_batch(ex);
            vk_exec_barrier(ex);
        }
        if (!mesh_ind_find(di->ind, &ib, &io) || !ib)
            return warn_once(W_INDIRECT, "mesh draw arguments at %#llx are not backed or not aligned: skipped", (unsigned long long)di->ind);
        c0_mesh_first = 0;
    }
    cb_res(ex);
    dummies_init();
    vk_dlaa_pjitter(ex, NVN_STAGE_MS);
    // A direct draw of more workgroups than the buffer holds meshlets would lose the rest (the kernel writes nothing
    // past max_meshlets and draws only those): it runs in pieces of at most max_meshlets workgroups, each piece's
    // first workgroup moved on through c0 (VK_C0_MESH_FIRST, which the kernel adds to its workgroup number as the
    // mesh stage does) and drawn before the next piece's dispatch writes the buffer again. An indirect count is the
    // GPU's, and so are its pieces' shares of it (emu_split_piece). Under a task the meshlets are taken by a counter, and the
    // pieces are groups of tasks the GPU makes from their launch counts (emu_split_pieces), for a direct and an indirect
    // draw alike: the task kernel runs once, before the first.
    uint32_t total = di || task ? 1 : d->count, piece = di || task || !max_meshlets ? total : max_meshlets;
    uint32_t told = EMU_NOT_TOLD;
    uint32_t peak = 0;
    const int learn = chunk && task && !di && CEB.pre[0] && emu_task_on();
    uint32_t split = task || di ? emu_split_pieces(msc, task ? tsc : NULL, di ? 0 : d->count, di ? di->ind : 0, max_meshlets, learn, &told, &peak) : 0;
    uint32_t allot = 0;   // the room in a chunk's batch of a draw the GPU cuts to it
    if (chunk && !split && told < EMU_SPLIT_DRAWS) {
        if (di && !task) allot = emu_ind_allot(peak, max_meshlets);
        else if (learn) allot = emu_task_allot(peak, d->count, max_meshlets);
    }
    VkDeviceSize split_so = 0;
    if (split) total = split, piece = 1;
    if (total > piece && !split) {
        static uint8_t said;
        if (!__atomic_exchange_n(&said, 1, __ATOMIC_RELAXED))
            rt_log("vk_exec: an emulated mesh draw of %u workgroups runs in %u pieces (the buffer holds %u meshlets of "
                   "%u vec4s a vertex)", total, (total + piece - 1) / piece, max_meshlets, vec4s);
    }
    for (uint32_t done = 0; done < total; done += piece) {
        uint32_t n = total - done < piece ? total - done : piece;
        if (!di) c0_mesh_first = d->first + (split ? 0 : done);
        else if (split && !task) c0_mesh_first = done * max_meshlets;
        // A batch (mesh_emu_batch_take): the kernels go before the pass into the batch's command buffers, the draw stays in
        // the pass, which goes on unbroken.
        VkDeviceSize so = 0;
        if (!chunk && mesh_emu_batch_take(ex, msc, tsc, split || total > piece, &so)) {
            EmuSaved sv;
            if (di && !task && told != EMU_NOT_TOLD) emu_told_copy(EB.pre[0], ib, io, told);
            if (task) {
                emu_step = "the task kernel (batched)";
                EB.tmask |= 1u << (uint32_t)(so / EMU_PLANE_BYTES);
                emu_batch_enter(ex, 0, &sv);
                bind_pipeline(ex, VK_PIPELINE_BIND_POINT_COMPUTE, tp);
                twin_dispatch = 1;
                bind_resources(ex, tinfo);
                twin_dispatch = 0;
                emu_push_address(ex, tinfo, so);
                if (di) vkCmdDispatchIndirect(ex->cb, ib, io);
                else vkCmdDispatch(ex->cb, d->count, 1, 1);
                emu_batch_leave(ex, 0, &sv);
            }
            emu_step = "the mesh kernel (batched)";
            emu_batch_enter(ex, 1, &sv);
            bind_pipeline(ex, VK_PIPELINE_BIND_POINT_COMPUTE, cp);
            twin_dispatch = 1;
            bind_resources(ex, info);
            twin_dispatch = 0;
            emu_push_address(ex, info, so);
            if (task) vkCmdDispatchIndirect(ex->cb, emu_buf, VK_MESH_EMU_MESH_ARGS_OFFSET + so);
            else if (di) vkCmdDispatchIndirect(ex->cb, ib, io);
            else vkCmdDispatch(ex->cb, n, 1, 1);
            ep_record(ex, so, gfx_shader_key(msc), max_meshlets, 0, task, ib, io, 1);   // DEBUG-EMUPEEK
            emu_batch_leave(ex, 1, &sv);
            if (!ex->in_pass) ex->emu_ready_at = ex->recorded;   // the pass begins again on the batch's barriers and a fragment one
        } else if (chunk && ceb_gate(di && !allot, split || total > piece) &&
                   chunk_batch_take(ex, msc, tsc, task ? d->count : di ? allot : n, allot, max_meshlets, &so)) {
            // A batch in a chunk (chunk_batch_take): the kernels into the chunk's two command buffers ahead of its own,
            // the draw in the chunk's pass, which goes on.
            EmuSaved sv;
            if (task) {
                emu_step = "the task kernel (batched in a chunk)";
                emu_batch_enter_(ex, CEB.pre[0], CEB.pipe[0], CEB.pool[0], &sv);
                bind_pipeline(ex, VK_PIPELINE_BIND_POINT_COMPUTE, tp);
                twin_dispatch = 1;
                bind_resources(ex, tinfo);
                twin_dispatch = 0;
                emu_push_address(ex, tinfo, so);
                vkCmdDispatch(ex->cb, d->count, 1, 1);
                emu_batch_leave_(ex, &CEB.pipe[0], &CEB.pool[0], &sv);
            }
            emu_step = "the mesh kernel (batched in a chunk)";
            emu_batch_enter_(ex, CEB.pre[1], CEB.pipe[1], CEB.pool[1], &sv);
            bind_pipeline(ex, VK_PIPELINE_BIND_POINT_COMPUTE, cp);
            twin_dispatch = 1;
            bind_resources(ex, info);
            twin_dispatch = 0;
            emu_push_address(ex, info, so);
            if (allot && task) chunk_batch_cut(so, told, allot, 0, 0);
            else if (allot) chunk_batch_count(so, ib, io, told, allot);
            if (task || allot) vkCmdDispatchIndirect(ex->cb, emu_buf, VK_MESH_EMU_MESH_ARGS_OFFSET + so);
            else vkCmdDispatch(ex->cb, n, 1, 1);
            emu_batch_leave_(ex, &CEB.pipe[1], &CEB.pool[1], &sv);
            // the draws before this one ended their query in mesh_emulate; its own slot begins at the draw (prepare_stages)
            vk_exec_oq_worker_slot_back(emu_chunk_q);
            emu_chunk_q = -2;
        } else {
            // one by one the draw may as well tell what it launches: the split kernel does the launch count kernel's work
            if (task && !split && told != EMU_NOT_TOLD) split = 1;
            if (chunk && CEB.pre[0]) {   // one by one: where its regions overlap the slots, no later draw of the chunk joins
                if (!ceb_base() || !ceb_fbl_on()) CEB.closed = 1;
                __atomic_fetch_add(&ceb_alone, 1, __ATOMIC_RELAXED);
            }
            emu_step = "end the pass";
            // A full barrier: it ends the pass, and the previous emulated draw's reads and every earlier write are done before
            // the kernels run. Not vk_exec_dispatch_barrier: after one of the game's dispatches that records nothing (dispatch
            // after dispatch is ordered by the game's own barriers), but this kernel is the mesh stage of a draw, and a draw
            // after a dispatch sees its results without a barrier from the game (a native draw gets that order from the
            // barrier at its pass's start, vk_exec_pass_begin). Without it the kernel could read the foliage's culling
            // results while the game's dispatch still wrote them: the grass flashing white in patches on RX 6600 to 6950,
            // where every triangle mesh draw runs emulated, gone with REKARINA_MESH_EMULATE=0 (2026-11-27). Narrowed to what the
            // kernels need (mesh_emu_before_kernels).
            int cnar = 0, clive = 0;   // par_emu_narrow: this chunk draw's narrow barriers, and its ring's state
            if (chunk) {   // the chunk's pass ends (its draws' query ended in mesh_emulate) behind a full barrier
                int reopen = 0;
                if (!vk_exec_inline_begin(&reopen)) return;
                cnar = par_emu_narrow() && !ex->nfbl && !emu_kernel_fixed(msc) && !(tsc && emu_kernel_fixed(tsc));
                clive = cnar && chunk_ring_live();
                if (clive) {   // the earlier kernels' writes and emulated draws' vertex reads done, not the fragment work
                    emu_barrier_on(ex->cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | EMU_VERTEX_READS, VK_ACCESS_2_SHADER_WRITE_BIT,
                                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                   VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT);
                    ex->recorded++;
                } else {
                    emu_chunk_full(ex);
                }
            } else {
                mesh_emu_before_kernels(ex);
            }
            int ring = !chunk && mesh_emu_ring() && !emu_kernel_fixed(msc) && !(tsc && emu_kernel_fixed(tsc));
            int later = split && done;   // a later piece: the first one's place, with the task kernel's payloads in it
            so = later ? split_so : ring ? mesh_emu_slot(ex) : cnar ? chunk_ring_slot(ex, clive) : 0;
            split_so = so;
            VkPassMark *em = emu_mark_begin(ex, ex->cb, msc, tsc, 0);   // behind the barrier: the kernels' own time
            if (!ring && !cnar && (di || task) && !later) {
                emu_step = "clear the arguments";
                // An indirect count of 0 (the game's own culling hid the object) runs no workgroup, so nothing writes this draw's
                // arguments and the draw took the previous emulated draw's, with that draw's vertices read at this one's
                // stride: slivers across the scene. The arguments start at no triangles; workgroup 0 writes them when it runs.
                // Under a task the mesh kernel's dispatch arguments and the meshlet counter start at zero too (64 bytes).
                vkCmdFillBuffer(ex->cb, emu_buf, 0, task ? 64 : sizeof(VkDrawIndexedIndirectCommand), 0);
                VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                                       .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                       .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                                       .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT};
                VkDependencyInfo dep = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
                vkCmdPipelineBarrier2(ex->cb, &dep);
                ex->recorded++;
            }
            if (task && !later) {   // the task kernel keeps the payloads and launch counts, and the mesh kernel's arguments
                emu_step = "the task kernel";
                bind_pipeline(ex, VK_PIPELINE_BIND_POINT_COMPUTE, tp);
                twin_dispatch = 1;
                bind_resources(ex, tinfo);
                twin_dispatch = 0;
                emu_push_address(ex, tinfo, so);
                if (di) vkCmdDispatchIndirect(ex->cb, ib, io);
                else vkCmdDispatch(ex->cb, d->count, 1, 1);
                ex->dispatch_end_at = ++ex->recorded;
                if (chunk && cnar) {
                    emu_barrier_on(ex->cb, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_WRITE_BIT,
                                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
                                   VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT |
                                       VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT);
                    ex->recorded++;
                } else if (chunk) {
                    emu_chunk_full(ex);
                } else {
                    mesh_emu_after_task(ex);
                }
                emu_step = "the launch count kernel";
                int fixn = split ? 0 : emu_launches_fix(ex->cb, so, 0, 1, 1);
                if (fixn) ex->recorded += fixn, vk_exec_compute_forget();
            }
            if (split) {
                emu_step = "the split kernel";
                if (!task && !later) ex->recorded += emu_split_count(ex->cb, so, ib, io);
                ex->recorded += emu_split_piece(ex->cb, so, told, done, max_meshlets, !task);
                vk_exec_compute_forget();
            } else if (di && told != EMU_NOT_TOLD) {
                emu_told_copy(ex->cb, ib, io, told);
                ex->recorded++;
            }
            emu_step = "the mesh kernel";
            bind_pipeline(ex, VK_PIPELINE_BIND_POINT_COMPUTE, cp);
            twin_dispatch = 1;
            bind_resources(ex, info);
            twin_dispatch = 0;
            emu_push_address(ex, info, so);
            if (task || split) vkCmdDispatchIndirect(ex->cb, emu_buf, VK_MESH_EMU_MESH_ARGS_OFFSET + so);
            else if (di) vkCmdDispatchIndirect(ex->cb, ib, io);
            else vkCmdDispatch(ex->cb, n, 1, 1);
            ex->dispatch_end_at = ++ex->recorded;
            if (em) vk_pass_mark_end(ex->cb, em);
            if (chunk) {   // a full barrier and the chunk's pass again; the draw's query begins at it (prepare_stages)
                if (cnar) {   // the kernels' writes for the vertex input; the attachments for the pass begun again, and
                              // for the fragment shaders' sampled reads (vk_exec_inline_end clears fb_dirty after it)
                    emu_barrier_on(ex->cb,
                                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                                       VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                                   VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                                       VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                                   EMU_VERTEX_READS | VK_PIPELINE_STAGE_2_FRAGMENT_SHADER_BIT |
                                       VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT |
                                       VK_PIPELINE_STAGE_2_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_2_LATE_FRAGMENT_TESTS_BIT,
                                   VK_ACCESS_2_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_2_INDEX_READ_BIT |
                                       VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT |
                                       VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT |
                                       VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                       VK_ACCESS_2_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT);
                    ex->recorded++;
                    vk_exec_inline_end(3);
                } else {
                    vk_exec_inline_end(2);
                }
                // A draw in pieces: each piece ends the pass again, which ends the query, and the walk gave the draw one
                // slot. Its count is unknown then, and so is that of the draws that share the slot after it
                // (vk_exec_oq_worker_uncounted); where the slot must be begun, it begins at the last piece.
                if (done + n >= total) {
                    if (emu_chunk_q != -2) vk_exec_oq_worker_slot_back(emu_chunk_q);
                    emu_chunk_q = -2;
                } else if (!done) {
                    __atomic_fetch_add(&ceb_pieces, 1, __ATOMIC_RELAXED);
                    if (vk_exec_oq_worker_uncounted(emu_chunk_q)) emu_chunk_q = -2;
                }
            } else {
                ep_record(ex, so, gfx_shader_key(msc), max_meshlets, 0, task, ib, io, 0);   // DEBUG-EMUPEEK
                mesh_emu_before_draw(ex);   // the meshlets are written before the draw reads them as vertices, indices and arguments
            }
        }
        emu_step = "the draw's pipeline and resources";
        prep_emu_vs = vs;
        int relax = mesh_emu_depth_relax(ex);
        vk_pipeline_emu_relax = relax;
        int ok = prepare_stages(ex, 2, gfx_shader_emu_points(msc) ? NVN_DRAW_PRIMITIVE_POINTS : NVN_DRAW_PRIMITIVE_TRIANGLES, 0);
        vk_pipeline_emu_relax = 0;
        prep_emu_vs = NULL;
        if (ok && relax) {   // the bias toward the camera that lets the relaxed test take the depth pass's own surface
            static float bu = 1.0f, bs;   // DEBUG-EMUBIAS: REKARINA_MESH_EMU_BIAS=<units>[,<slope>] (a test)
            if (bu > 0.5f) {
                const char *e = cfg_get("REKARINA_MESH_EMU_BIAS");
                bu = emu_relax_auto ? -16.0f : MESH_EMU_BIAS_UNITS, bs = emu_relax_auto ? -2.0f : MESH_EMU_BIAS_SLOPE;
                if (e && *e) {
                    bu = strtof(e, NULL);
                    const char *k = strchr(e, ',');
                    bs = k ? strtof(k + 1, NULL) : 0.0f;
                    if (bu > 0.0f) bu = -bu;
                    rt_log("vk_exec: emulated EQUAL draws relaxed with a bias of %.2f units, slope %.2f (REKARINA_MESH_EMU_BIAS)", bu, bs);
                }
            }
            vkCmdSetDepthBias(ex->cb, bu, 0.0f, bs);
            ex->recorded++;
            ex->dirty |= VK_EXEC_DIRTY_DEPTH_BIAS;   // the next draw sets the game's own again
            if (!emu_relaxed++) rt_log("vk_exec: the first emulated draw with its EQUAL depth test relaxed (pass %ux%u)", ex->pass_w, ex->pass_h);
        }
        if (!ok) {
            emu_step = NULL;
            return;
        }
        emu_step = "the draw";
        VkDeviceSize vo = (gfx_shader_emu_direct(msc) ? VK_MESH_EMU_ADDRESS_OFFSET : VK_MESH_EMU_VERTEX_OFFSET) + so;
        vkCmdBindVertexBuffers2(ex->cb, 0, 1, &emu_buf, &vo, NULL, NULL);   // the recorder wraps this one (the stride is static)
        vkCmdBindIndexBuffer(ex->cb, emu_buf, VK_MESH_EMU_INDEX_OFFSET + so, VK_INDEX_TYPE_UINT32);
        // The game's GPU render condition, as around every other draw: the foliage's draws are culled and their level
        // of detail chosen on the GPU, and drawn outside it every variant of a plant was drawn, one over the other
        // (the leaves flickering and wrongly shaped on an RX 6000 with the white fix in, 2.0.5-rc.1). The draw is an
        // ordinary indexed one, so the AMD Windows driver's trouble with task draws under a condition (mesh_task_cond)
        // does not apply; the kernels still run. REKARINA_MESH_EMU_COND=0: drawn always, as before.
        int ecnd = mesh_emu_cond() && mesh_cond();
        dt_stamp(ex, 0);   // DEBUG-DRAWTIME
        if (ecnd) GPU_COND_BEGIN(ex);
        vkCmdDrawIndexedIndirect(ex->cb, emu_buf, so, 1, sizeof(VkDrawIndexedIndirectCommand));
        if (ecnd) GPU_COND_END(ex);
        ex->recorded++;
        B.vb_valid = 0, ibs_buf = VK_NULL_HANDLE;   // the next draw binds its own vertex and index buffers
        vk_pipeline_dynamic_forget();
    }
    emu_step = NULL;
    if (!vk_par_worker) vk_exec_frame.draws++;
    {
        static uint8_t said;
        if (!__atomic_exchange_n(&said, 1, __ATOMIC_RELAXED))
            rt_log("vk_exec: first emulated mesh draw: %u vec4s a vertex, at most %u meshlets a draw", vec4s, max_meshlets);
    }
}

// DEBUG-MESHARGS: the last mesh draws on the card's own mesh shaders, each with the place of its count: a lost graphics
// device lists those of its last submissions with the counts the GPU copied (vk_exec_mesh_args_report). A count comes from
// a culling kernel, and nothing on the way checks it. About ten stores a draw.
#define MESH_ARGS_N 4096
typedef struct { const uint32_t *p; const GfxShader *ts, *ms; uint64_t ind, fence, frame, prog; uint32_t count; uint16_t w, h; uint8_t par, cond, alt; uint32_t draws; uint64_t made, now; } MeshArg;
static MeshArg mesh_args[MESH_ARGS_N];
static uint32_t mesh_args_n;
static void mesh_args_note(VkExec *ex, const p_draw_mesh *d, const p_draw_mesh_ind *di, int cond) {
    MeshArg *m = &mesh_args[__atomic_fetch_add(&mesh_args_n, 1, __ATOMIC_RELAXED) % MESH_ARGS_N];
    int hp;
    *m = (MeshArg){di ? mesh_ind_args : NULL, shader_for(ex, NVN_STAGE_TS, &hp, NULL, 0), shader_for(ex, NVN_STAGE_MS, &hp, NULL, 0),
                   di ? di->ind : 0, ex->fence, __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) + 1,
                   ex->prog ? ex->prog->serial : 0, d ? (uint32_t)d->count : 0, (uint16_t)ex->pass_w, (uint16_t)ex->pass_h,
                   (uint8_t)vk_par_worker, (uint8_t)cond};
    if (mesh_info)
        m->draws = __atomic_fetch_add(&mesh_info->mesh_draws, 1, __ATOMIC_RELAXED), m->made = mesh_info->made_ns,
        m->alt = mesh_info->stand_in, m->now = plat_now_ns();
}
static unsigned long long dc_shader_id(const GfxShader *s);
void vk_exec_mesh_args_report(void) {
    uint32_t n = __atomic_load_n(&mesh_args_n, __ATOMIC_RELAXED);
    if (!n) return;
    uint64_t last = mesh_args[(n - 1) % MESH_ARGS_N].fence;
    rt_log("vk: mesh draws on the card's own mesh shaders: %u recorded; those of the last submissions:", n);
    for (uint32_t k = n > 160 ? n - 160 : 0; k < n; k++) {
        const MeshArg *m = &mesh_args[k % MESH_ARGS_N];
        if (m->fence + 3 < last) continue;
        rt_log("vk:   mesh draw %u: submission %llu frame %llu, pass %ux%u%s%s, program %llu, ts %016llx ms %016llx, count %u%s%s", k,
               (unsigned long long)m->fence, (unsigned long long)m->frame, m->w, m->h, m->par ? " in a chunk" : "",
               m->cond ? ", GPU condition" : "", (unsigned long long)m->prog, dc_shader_id(m->ts), dc_shader_id(m->ms),
               m->p ? m->p[0] : m->count, m->p ? " read by the GPU from " : " given", "");
        rt_log("vk:     its pipeline: %s, %u draws before, made %.1f ms before the draw", m->alt ? "a fast-linked stand-in" : "its own",
               m->draws, m->made ? (m->now - m->made) / 1e6 : -1.0);
        if (m->p) rt_log("vk:     its record %#llx, arguments %u %u %u", (unsigned long long)m->ind, m->p[0], m->p[1], m->p[2]);
    }
}

static void op_draw_mesh(VkExec *ex, const p_draw_mesh *d, const p_draw_mesh_ind *di) {
    {   // DEBUG-SSBOLOG: the mesh draws of that frame, with the mesh stage's slots 0-1
        static int on = -1;
        static uint64_t from;
        if (on < 0) { const char *e = cfg_get("REKARINA_SSBOLOG"); on = e && *e; from = on ? strtoull(e, NULL, 0) : 0; }
        if (on && __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) == from)
            rt_log("SSBO mesh draw stages %#x ind %#llx ms0 %#llx+%#llx ms1 %#llx+%#llx ts0 %#llx", (unsigned)ex->prog_stages, di ? (unsigned long long)di->ind : 0ull,
                   (unsigned long long)ex->ssbo[NVN_STAGE_MS][0].addr, (unsigned long long)ex->ssbo[NVN_STAGE_MS][0].size,
                   (unsigned long long)ex->ssbo[NVN_STAGE_MS][1].addr, (unsigned long long)ex->ssbo[NVN_STAGE_MS][1].size,
                   (unsigned long long)ex->ssbo[NVN_STAGE_TS][0].addr);
    }
    // (a chunk of a parallel stretch holds an emulated draw only with REKARINA_PAR_EMU, vk_exec.c par_try ends the stretch
    // before it otherwise; were one there all the same, it takes the card's path)
    if (mesh_emu_wanted() || ((!vk_par_worker || vk_exec_par_emu()) && mesh_task_emulated(ex->prog)))
        return mesh_emulate(ex, d, di);
    if (!vk_pipeline_mesh_on())
        return warn_once(W_PIPELINE, "a mesh draw on a GPU without VK_EXT_mesh_shader task and mesh shaders: skipped");
    VkBuffer ib = VK_NULL_HANDLE;
    VkDeviceSize io = 0;
    static int batch = -1;
    if (batch < 0) batch = rt_knob("MESH_BATCH", "1");
    if (di && vk_par_worker) {   // in a stretch's chunk: its count was copied ahead of the stretch
        if (!mesh_ind_chunk(&ib, &io))
            return warn_once(W_INDIRECT, "mesh draw arguments at %#llx are not backed or not aligned: skipped", (unsigned long long)di->ind);
        c0_mesh_first = 0;
    } else if (di && batch) {
        if (!mesh_ind_find(di->ind, &ib, &io)) {
            vk_exec_pass_end(ex);
            cb_res(ex);
            vk_exec_barrier(ex);   // earlier writes of the records are visible to the copies
            int full = ex->barrier_at == ex->recorded;
            mesh_ind_batch(ex);
            mesh_ind_counts_ready(ex);   // the counts are visible to the draws' indirect reads
            if (full) ex->relaxed_at = ex->recorded;   // the pass begin after needs no barrier (mesh_ind_counts_ready)
        }
        if (!mesh_ind_find(di->ind, &ib, &io) || !ib)
            return warn_once(W_INDIRECT, "mesh draw arguments at %#llx are not backed or not aligned: skipped", (unsigned long long)di->ind);
        c0_mesh_first = 0;
    } else if (di) {
        VkMemSpan ip;
        if (!vk_mem_resolve(di->ind, 8, &ip) || ip.offset % 4)
            return warn_once(W_INDIRECT, "mesh draw arguments at %#llx are not backed or not aligned: skipped", (unsigned long long)di->ind);
        static uint8_t once;
        if (!__atomic_exchange_n(&once, 1, __ATOMIC_RELAXED))
            rt_log("vk_exec: DrawMeshTasksIndirect: the record is read as {count, first} and first taken as 0 (unverified)");
        vk_exec_pass_end(ex);
        cb_res(ex);
        static const uint32_t init[3] = {0, 1, 1};
        memcpy(scratch(ex, sizeof init, &ib, &io), init, sizeof init);
        vk_exec_barrier(ex);   // earlier writes of the record are visible to the copy
        VK_MEM_USE(ip);
        VK_MEM_CENSUS(ip, 8);
        {   // DEBUG-MESHLOG: REKARINA_MESHLOG=<frame>: from that frame, 400 records: the record, the buffer the copy reads it from and the pool table's entry for it
            static int on = -1, nl;
            static uint64_t from;
            if (on < 0) { const char *e = cfg_get("REKARINA_MESHLOG"); on = e && *e; from = on ? strtoull(e, NULL, 0) : 0; }
            uint64_t fr = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
            if (on && fr >= from && nl < 400) {
                nl++;
                const GmemSnap *s = GM.cur;
                int ent = -1;
                for (int k = 1; s && k < s->n; k++)
                    if (di->ind >= s->e[k].lo && di->ind < s->e[k].hi) { ent = k; break; }
                VkMemSpan raw;
                int rr = vk_mem_resolve(di->ind, 8, &raw);
                const uint32_t *g = rr && !raw.alloc && !nvn_gpu_only(di->ind) ? (const uint32_t *)(uintptr_t)di->ind : NULL;
                rt_log("MESH frame %llu ind %#llx copy-from %p+%#llx (import %p, %s) table entry %d %s guest {%u %u}",
                       (unsigned long long)fr, (unsigned long long)di->ind, (void *)ip.buffer, (unsigned long long)ip.offset,
                       (void *)raw.buffer, ip.buffer == raw.buffer ? "import" : "mirror", ent,
                       ent < 0 ? "NONE" : s->e[ent].mirror ? "mirror" : s->e[ent].cpu ? "import" : "device", g ? g[0] : 0,
                       g ? g[1] : 0);
            }
        }
        VkBufferCopy cp = {ip.offset, io, 4};
        vkCmdCopyBuffer(ex->cb, ip.buffer, ib, 1, &cp);
        mc_record(ex, ip.buffer, ip.offset, di->ind, ip.avail);   // DEBUG-MESHCOUNT
        VK_MEM_BOUND(ip);
        ex->recorded++;
        vk_exec_barrier(ex);   // the count is visible to the draw's indirect read
        c0_mesh_first = 0;
    } else {
        c0_mesh_first = d->first;
    }
    int big_ok = prepare_stages(ex, 1, NVN_DRAW_PRIMITIVE_TRIANGLES, 0);
    {   // DEBUG-BIGLOG: mesh draws into a depth target 8192 or more wide (OoT's static shadow map) and whether they ran
        static int on = -1, n;
        if (on < 0) on = cfg_get("REKARINA_BIGLOG") != NULL;
        if (on && ex->rt.depth && ex->rt.depth->d.width >= 8192 && n < 60) {
            int hp;
            const GfxShader *msh = shader_for(ex, NVN_STAGE_MS, &hp, NULL, 0), *fsh = shader_for(ex, NVN_STAGE_FS, &hp, NULL, 0);
            uint64_t hm = 0xcbf29ce484222325ull, hf = 0xcbf29ce484222325ull, w = 0;
            const uint8_t *q = msh ? (const uint8_t *)gfx_shader_spirv(msh, &w) : NULL;
            for (uint64_t i = 0; q && i < w * 4; i++) hm = (hm ^ q[i]) * 0x100000001b3ull;
            q = fsh ? (const uint8_t *)gfx_shader_spirv(fsh, &w) : NULL;
            for (uint64_t i = 0; q && i < w * 4; i++) hf = (hf ^ q[i]) * 0x100000001b3ull;
            rt_log("BIGLOG mesh shaders ms %016llx fs %016llx", (unsigned long long)hm, (unsigned long long)hf);
        }
        if (on && ex->rt.depth && ex->rt.depth->d.width >= 8192 && n++ < 60)
            rt_log("BIGLOG mesh draw into %ux%u: %s count %d first %d prog %llu, recorded %d, frame %llu", ex->rt.depth->d.width,
                   ex->rt.depth->d.height, di ? "indirect" : "direct", di ? -1 : (int)d->count, di ? -1 : (int)d->first,
                   (unsigned long long)(ex->prog ? ex->prog->serial : 0), big_ok,
                   (unsigned long long)__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED));
    }
    if (!big_ok) return;
    if (!vk_par_worker) vk_exec_frame.draws++;   // a diagnostic count: not written by every chunk's thread
    if (DT.state > 0) {   // DEBUG-DRAWTIME: the mesh shader stands for the draw's vertex shader
        int hp;
        dt_ms = shader_for(ex, NVN_STAGE_MS, &hp, NULL, 0);
    }
    dt_stamp(ex, 0);   // DEBUG-DRAWTIME
    int cond = (!task_draw || mesh_task_cond()) && mesh_cond();
    if (cond) {
        extern _Thread_local int vk_cond_mesh;   // DEBUG-CONDZERO (vk_exec_xfer.c)
        vk_cond_mesh = 1;
        GPU_COND_BEGIN(ex);
        vk_cond_mesh = 0;
    }
    mesh_shading_rate(ex);
    mesh_args_note(ex, d, di, cond);
    if (di) vk_pipeline_draw_mesh_indirect(ex->cb, ib, io);
    else vk_pipeline_draw_mesh(ex->cb, d->count);
    if (cond) GPU_COND_END(ex);
    ex->recorded++;
}
#endif

// DEBUG-PEEK: REKARINA_PEEK=<frame>: after every dispatch of that frame, the first 64 bytes of each storage buffer bound
// to the compute stage (and an indirect dispatch's group counts) are copied on the GPU and logged at the fence, in
// order: "PEEK f <frame> d <n> caller <addr> ind x y z | s<slot> <addr>: 16 words".
#define PK_SLOTS 13                      // 12 storage slots and the indirect record
#define PK_N 1024                        // dispatches logged at most
typedef struct { uint64_t frame, caller, addr[PK_SLOTS]; uint32_t n; } PkMeta;
static VkBuffer pk_buf;
static VmaAllocation pk_alloc;
static uint32_t *pk_map;
static PkMeta pk_meta[PK_N];
static uint32_t pk_next;
static void pk_done(void *arg) {
    PkMeta *m = arg;
    char line[2048];
    int o = snprintf(line, sizeof line, "PEEK f %llu d %u caller %#llx", (unsigned long long)m->frame, m->n,
                     (unsigned long long)m->caller);
    const uint32_t *w = pk_map + (size_t)m->n * PK_SLOTS * 16;
    if (m->addr[12]) o += snprintf(line + o, sizeof line - (size_t)o, " ind %u %u %u", w[12 * 16], w[12 * 16 + 1], w[12 * 16 + 2]);
    rt_log("%s", line);
    for (int s = 0; s < 12; s++) {
        if (!m->addr[s]) continue;
        o = snprintf(line, sizeof line, "PEEK   s%d %#llx:", s, (unsigned long long)m->addr[s]);
        for (int k = 0; k < 16; k++) o += snprintf(line + o, sizeof line - (size_t)o, " %x", w[s * 16 + k]);
        rt_log("%s", line);
    }
}
void pk_dump_done(void *arg) {   // DEBUG-PEEK: REKARINA_PEEK_DUMP's file, in REKARINA_PROFILE_DIR's parent or the working directory
    struct { VkBuffer b; VmaAllocation al; void *map; int n, slot, bytes; } *pd = arg;
    char path[600];
    const char *dir = cfg_env("REKARINA_PEEK_DIR");
    snprintf(path, sizeof path, "%s/peek_d%d_s%d.bin", dir && *dir ? dir : ".", pd->n, pd->slot);
    FILE *f = fopen(path, "wb");
    if (f) fwrite(pd->map, 1, (size_t)pd->bytes, f), fclose(f);
    rt_log("PEEK dump %s (%d bytes)", path, pd->bytes);
    vmaDestroyBuffer(vk_ctx()->vma, pd->b, pd->al);
    free(pd);
}
static void pk_record(VkExec *ex, uint64_t ind, uint64_t caller) {
    static int on = -1;
    static uint64_t from;
    if (on < 0) {
        const char *e = cfg_get("REKARINA_PEEK");
        on = e && *e;
        from = on ? strtoull(e, NULL, 0) : 0;
    }
    uint64_t fr = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    if (!on || fr != from || pk_next >= PK_N) return;
    if (!pk_buf) {
        VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = (VkDeviceSize)PK_N * PK_SLOTS * 64,
                                 .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT};
        VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                                      .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT};
        VmaAllocationInfo info;
        if (vmaCreateBuffer(vk_ctx()->vma, &bi, &ai, &pk_buf, &pk_alloc, &info) != VK_SUCCESS) { on = 0; return; }
        pk_map = info.pMappedData;
    }
    uint32_t n = pk_next++;
    PkMeta *m = &pk_meta[n];
    *m = (PkMeta){fr, caller, {0}, n};
    vk_exec_barrier(ex);   // the dispatch's writes are visible to the copies
    for (int s = 0; s < PK_SLOTS; s++) {
        uint64_t a = s < 12 ? ex->ssbo[NVN_STAGE_CS][s].addr : ind;
        VkMemSpan sp;
        if (!a || !vk_mem_resolve(a, 64, &sp) || sp.avail < 64) continue;
        m->addr[s] = a;
        VkBufferCopy cp = {sp.offset, ((VkDeviceSize)n * PK_SLOTS + (VkDeviceSize)s) * 64, 64};
        vkCmdCopyBuffer(ex->cb, sp.buffer, pk_buf, 1, &cp);
        ex->recorded++;
    }
    vk_completion_add(ex->fence, pk_done, m);
    {   // REKARINA_PEEK_ADDR=<addr>[:<bytes>][,...]: those GPU ranges after dispatch 0 too, as peek_a<addr>.bin
        static int na = -1;
        static uint64_t aa[16], an[16];
        if (na < 0) {
            na = 0;
            const char *e = cfg_env("REKARINA_PEEK_ADDR");
            while (e && *e && na < 16) {
                char *q;
                aa[na] = strtoull(e, &q, 16);
                an[na] = *q == ':' ? strtoull(q + 1, &q, 0) : 64;
                na++;
                e = q;
                while (*e == ',') e++;
            }
        }
        for (int i = 0; n == 0 && i < na; i++) {
            VkMemSpan sp;
            if (!vk_mem_resolve(aa[i], an[i], &sp) || sp.avail < an[i]) { rt_log("PEEK addr %#llx not backed", (unsigned long long)aa[i]); continue; }
            typedef struct { VkBuffer b; VmaAllocation al; void *map; int n, slot, bytes; } PkDump;
            PkDump *pd = calloc(1, sizeof *pd);
            VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = an[i], .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT};
            VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                                          .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT};
            VmaAllocationInfo info;
            if (pd && vmaCreateBuffer(vk_ctx()->vma, &bi, &ai, &pd->b, &pd->al, &info) == VK_SUCCESS) {
                pd->map = info.pMappedData, pd->n = 1000 + i, pd->slot = 0, pd->bytes = (int)an[i];
                VkBufferCopy cp = {sp.offset, 0, an[i]};
                vkCmdCopyBuffer(ex->cb, sp.buffer, pd->b, 1, &cp);
                ex->recorded++;
                void pk_dump_done(void *arg);
                vk_completion_add(ex->fence, pk_dump_done, pd);
            }
        }
    }
    {   // REKARINA_PEEK_DUMP=<dispatch>:<slot>:<bytes>: that dispatch's storage slot written to peek_d<n>_s<slot>.bin at the fence
        static int dd = -2, ds, dn;
        if (dd == -2) {
            const char *e = cfg_env("REKARINA_PEEK_DUMP");
            char *q;
            dd = e && *e ? (int)strtol(e, &q, 0) : -1;
            if (dd >= 0) ds = *q == ':' ? (int)strtol(q + 1, &q, 0) : 0, dn = *q == ':' ? (int)strtol(q + 1, &q, 0) : 4096;
        }
        uint64_t a = dd == (int)n && ds >= 0 && ds < 16 ? ex->ssbo[NVN_STAGE_CS][ds].addr : 0;
        VkMemSpan sp;
        if (a && dn > 0 && vk_mem_resolve(a, (uint64_t)dn, &sp) && sp.avail >= (uint64_t)dn) {
            typedef struct { VkBuffer b; VmaAllocation al; void *map; int n, slot, bytes; } PkDump;
            PkDump *pd = calloc(1, sizeof *pd);
            VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = (VkDeviceSize)dn,
                                     .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT};
            VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                                          .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT};
            VmaAllocationInfo info;
            if (pd && vmaCreateBuffer(vk_ctx()->vma, &bi, &ai, &pd->b, &pd->al, &info) == VK_SUCCESS) {
                pd->map = info.pMappedData, pd->n = (int)n, pd->slot = ds, pd->bytes = dn;
                VkBufferCopy cp = {sp.offset, 0, (VkDeviceSize)dn};
                vkCmdCopyBuffer(ex->cb, sp.buffer, pd->b, 1, &cp);
                ex->recorded++;
                void pk_dump_done(void *arg);
                vk_completion_add(ex->fence, pk_dump_done, pd);
            }
        }
    }
    // REKARINA_PEEK_CPU=<slot>:<byte offset>:<words>[:<per line>]: also that range of a CPU-visible storage buffer, read now
    static int cs = -2, co, cn, cl;
    if (cs == -2) {
        const char *e = cfg_get("REKARINA_PEEK_CPU");
        cs = -1;
        if (e && *e) {
            char *q;
            cs = (int)strtol(e, &q, 0);
            co = *q == ':' ? (int)strtol(q + 1, &q, 0) : 0;
            cn = *q == ':' ? (int)strtol(q + 1, &q, 0) : 16;
            cl = *q == ':' ? (int)strtol(q + 1, &q, 0) : 16;
            if (cl <= 0) cl = 16;
        }
    }
    {   // and the compute stage's c3 (the first 128 vec4) when it is CPU-visible
        const p_bind_buf *u = &ex->ubo[NVN_STAGE_CS][0];
        const char *sc = cfg_env("REKARINA_C3_SCALE");   // DEBUG: <first vec4>:<count>:<factor>, applied once per buffer
        static uint64_t scaled[64];
        static int nscaled;
        if (sc && u->addr && !nvn_gpu_only(u->addr)) {
            char *q;
            int v0 = (int)strtol(sc, &q, 0), vn = *q == ':' ? (int)strtol(q + 1, &q, 0) : 1;
            float fac = *q == ':' ? strtof(q + 1, NULL) : 1.0f;
            int seen = 0;
            for (int i = 0; i < nscaled; i++) seen |= scaled[i] == u->addr;
            if (!seen && nscaled < 64) {
                scaled[nscaled++] = u->addr;
                float *f = (float *)(uintptr_t)u->addr;
                if (u->size < (uint64_t)16 * (uint64_t)(v0 + vn)) vn = 0;   // not this buffer
                for (int i = 4 * v0; i < 4 * (v0 + vn); i++) f[i] *= fac;
                rt_log("C3_SCALE: c3 at %#llx vec4 %d..%d x %g", (unsigned long long)u->addr, v0, v0 + vn - 1, fac);
            }
        }
        VkMemSpan ur;
        const char *uk = cfg_env("REKARINA_PEEK_C3");   // =1: c3; =<n> (3 or more): c<n>
        if (uk && atoi(uk) > 3) u = &ex->ubo[NVN_STAGE_CS][atoi(uk) - 3];
        if (uk && u->addr && !nvn_gpu_only(u->addr) && vk_mem_resolve(u->addr, 16, &ur) && !ur.alloc) {
            uint64_t nv = u->size / 16 < (atoi(uk) > 3 ? 4096u : 128u) ? u->size / 16 : (atoi(uk) > 3 ? 4096u : 128u);
            const float *f = (const float *)(uintptr_t)u->addr;
            for (uint64_t i = 0; i < nv; i += 4) {
                char line[512];
                int o = snprintf(line, sizeof line, "PEEKC3 d %u [%llu]", n, (unsigned long long)i);
                const uint32_t *x = (const uint32_t *)f;
                for (uint64_t k = i; k < i + 4 && k < nv; k++)
                    o += atoi(uk) > 3 ? snprintf(line + o, sizeof line - (size_t)o, "  %08x %08x %08x %08x", x[4 * k], x[4 * k + 1],
                                                 x[4 * k + 2], x[4 * k + 3])
                                      : snprintf(line + o, sizeof line - (size_t)o, "  %.4g %.4g %.4g %.4g", f[4 * k], f[4 * k + 1],
                                                 f[4 * k + 2], f[4 * k + 3]);
                rt_log("%s", line);
            }
        }
    }
    uint64_t a = cs >= 0 && cs < 16 ? ex->ssbo[NVN_STAGE_CS][cs].addr : 0;
    VkMemSpan raw;
    if (a && !nvn_gpu_only(a) && vk_mem_resolve(a + (uint64_t)co, (uint64_t)cn * 4, &raw) && !raw.alloc) {
        const float *f = (const float *)(uintptr_t)(a + (uint64_t)co);
        char line[4096];
        for (int i = 0; i < cn; i += cl) {
            int o = snprintf(line, sizeof line, "PEEKCPU d %u +%#x:", n, co + i * 4);
            for (int k = i; k < i + cl && k < cn && o < (int)sizeof line - 32; k++) o += snprintf(line + o, sizeof line - (size_t)o, " %.4g", f[k]);
            rt_log("%s", line);
        }
    }
}

// ---- dispatch and uniform buffer updates

// REKARINA_GPU_GRID=0: the graphics card's own occlusion culling hides nothing. The game keeps a grid of 32x18 tiles
// with the farthest depth of each, made from one frame's depth, and its culling kernels two frames later drop every
// plant and rock whose sphere lies behind all the tiles it covers. The programs that write the grid are known by their
// shaders' input ids (shader-answers.bin; the programs 33cf8087, 55017568, b8f7e193, fada7ada); after one of them the whole grid is filled with a depth nothing lies behind. A test switch for plants
// that vanish for a few frames as the camera starts to move (a tester's GTX 1650 SUPER, 2.0.12-rc.31).
#define GRID_AT 5488
#define GRID_BYTES (32 * 18 * 4)
static void grid_far(VkExec *ex, const GfxShader *cs) {
    static int on = -1;
    if (on < 0) on = rt_knob("GPU_GRID", "1");
    if (on) return;
    static const uint32_t IDS[] = {0x01960954, 0x2d2e8310, 0xa7d9f22b, 0xbdec9262};
    const uint8_t *id = gfx_shader_input_id(cs);
    uint32_t a = (uint32_t)id[0] << 24 | id[1] << 16 | id[2] << 8 | id[3];
    int hit = 0;
    for (size_t i = 0; i < sizeof IDS / sizeof IDS[0]; i++) hit |= a == IDS[i];
    if (!hit) return;
    const p_bind_buf *u = &ex->ssbo[NVN_STAGE_CS][0];   // the block it writes: storage slot 0
    static int told;
    if (told++ < 1)
        rt_log("vk: the graphics card's occlusion culling is off (GPU_GRID=0): grid of %08x at %#llx, block %llu bytes", a,
               (unsigned long long)u->addr, (unsigned long long)u->size);
    if (!u->addr || u->size < GRID_AT + GRID_BYTES) return;
    const p_clear_buf f = {.addr = u->addr + GRID_AT, .size = GRID_BYTES, .value = 0x7149f2ca};   // 1e30f
    vk_exec_op_xfer(ex, OP_CLEAR_BUF, &f);
}

#ifdef GAME_NS2
// The compute program of a dispatch is the one bound with the compute bit (VkExec.cprog), else the program bound last.
#define DISPATCH_PROGRAM(ex) const prog_t *gprog_ = (ex)->prog; if ((ex)->cprog) (ex)->prog = (ex)->cprog
#define DISPATCH_PROGRAM_END(ex) ((ex)->prog = gprog_)
static void op_dispatch_(VkExec *ex, const p_dispatch *d);
static void op_dispatch(VkExec *ex, const p_dispatch *d) {
    DISPATCH_PROGRAM(ex);
    op_dispatch_(ex, d);
    DISPATCH_PROGRAM_END(ex);
}
static void op_dispatch_(VkExec *ex, const p_dispatch *d) {
#else
static void op_dispatch(VkExec *ex, const p_dispatch *d) {
#endif
    if (d->x <= 0 || d->y <= 0 || d->z <= 0) return;
    if (!ex->prog) return warn_once(W_PROGRAM, "a dispatch without a bound program is skipped");
    vk_contact_flush(ex);
    cb_res(ex);
    dummies_init();
    int present;
    // A compute shader this machine has not translated yet is translated beside the replay, and one whose pipeline is
    // not built yet gets it built beside (vk_pipeline.c "a compute pipeline no prebuild made"): the dispatch is left
    // out meanwhile. Waiting for either on the replay thread froze the game for half a second (2026-11-14).
    int cs_wait = 0;
    const GfxShader *cs = shader_for(ex, NVN_STAGE_CS, &present, &cs_wait, 0);
    if (!cs) {
        if (cs_wait) left_out(LO_CS_SHADER, ex->prog->serial, NULL);
        return;
    }
    // The movies' U-Net where a movie frame does not fit its time (vk_movienet.c) is left out before its pipeline is
    // asked for, and pass 12, which then adds nothing of it, asks for its own pipeline alone: the whole ones were built
    // first and not used, and on a driver cache without them one such build ran beside the game for minutes, the
    // whole session long (a tester's GTX 1650 SUPER, 2.0.11-rc.20). Where pass 12's own cannot be built, the whole one.
    if (vk_movienet_skip(cs)) return;
    if (vk_movienet_plain_scale(cs) && vk_dlaa_movie_scale(ex, cs, (int)d->x, (int)d->y)) return;   // the movies' upscaler as a blit
    // The game's scaler network: an upscaler or the plain scaling in its place before its pipeline is asked for
    const int net = gfx_shader_scaler_net(cs);
    if (net && (vk_dlaa_dispatch(ex, cs) || vk_dlaa_net_plain(ex, cs, 0))) return;
    // The pending flag is the thread's answer from its last call, so it is read only after a call made for this
    // dispatch: read before one, a dispatch left out earlier on this thread left every later one out too until some
    // other call cleared it (2.0.11-rc.21 and rc.22: 27 dispatches of a frame in the field, the haze gone for that
    // frame and the next ones far too bright for a second; two testers' 4 GB cards, which build compute in play).
    const VkPipeInfo *info = NULL;
    VkPipeline p = VK_NULL_HANDLE;
    int pending = 0;
    if (vk_movienet_on() && vk_movienet_is_pass12(cs)) {
        p = vk_pipeline_compute_passthrough(cs, &info);
        pending = vk_pipeline_compute_pending();
    }
    if (!p && !pending) {
        p = vk_pipeline_compute(cs, &info);
        pending = vk_pipeline_compute_pending();
    }
    if (pending) {   // being compiled beside (vk_pipeline.c)
        if (net && vk_dlaa_net_plain(ex, cs, 1)) return;
        return left_out(LO_CS_PIPE, ex->prog->serial, cs);
    }
    if (!p || !info) return warn_once(W_PIPELINE, "a compute pipeline could not be created: dispatches with it are skipped");
    {   // DEBUG-SKIPCS: REKARINA_SKIP_CS=<input id prefix, 16 hex>[,...]: these dispatches are not run, to measure what they cost
        static const char *want;
        static int want_read;
        if (!want_read) want = cfg_env("REKARINA_SKIP_CS"), want_read = 1;   // read once: this runs for every dispatch
        if (want) {
            char id[17];
            const uint8_t *iid = gfx_shader_input_id(cs);
            for (int i = 0; i < 8; i++) sprintf(id + 2 * i, "%02x", iid[i]);
            if (strstr(want, id)) return;
        }
    }
    if (vk_displog_frame()) {   // DEBUG-DISPLOG: one line per dispatch with the compute program's input id and size
        const uint8_t *iid = gfx_shader_input_id(cs);
        rt_log("DISPLOG %llu %02x%02x%02x%02x%02x%02x%02x%02x %d %d %d lr %#llx", (unsigned long long)__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED), iid[0], iid[1], iid[2], iid[3], iid[4], iid[5], iid[6], iid[7], (int)d->x, (int)d->y, (int)d->z, (unsigned long long)d->caller);
    }
    if (!net && vk_dlaa_dispatch(ex, cs)) return;   // the game's scaling dispatch: DLSS wrote its picture instead
    vk_exec_dispatch_barrier(ex);   // ends the pass; earlier writes are visible to the shader
    bind_pipeline(ex, VK_PIPELINE_BIND_POINT_COMPUTE, p);
    c0_dim[0] = (uint32_t)d->x, c0_dim[1] = (uint32_t)d->y, c0_dim[2] = (uint32_t)d->z;
    {   // DEBUG-IMGWHERE: REKARINA_IMGWHERE=<input id prefix, 16 hex>: where the images and textures of these dispatches live, 12 times
        static int left = 12;
        static const char *want_e;
        static int want_e_read;
        if (!want_e_read) want_e = cfg_env("REKARINA_IMGWHERE"), want_e_read = 1;   // read once: this runs for every dispatch
        const char *want = left ? want_e : NULL;
        char id[17] = "";
        const uint8_t *iid = want ? gfx_shader_input_id(cs) : NULL;
        for (int i = 0; want && i < 8; i++) sprintf(id + 2 * i, "%02x", iid[i]);
        if (want && strstr(want, id)) {
            left--;
            const GfxShaderRes *r;
            vk_texture_lock();
            rt_log("IMGWHERE dispatch %s %dx%dx%d", id, (int)d->x, (int)d->y, (int)d->z);
            for (int kind = GFX_RES_TEX; kind <= GFX_RES_IMG; kind++) {
                int n = gfx_shader_resources(cs, kind, &r);
                for (int i = 0; i < n; i++)
                    if (r[i].slot >= 0 && r[i].slot < 32)
                        vk_debug_image_where_locked((int)((kind == GFX_RES_IMG ? ex->img[NVN_STAGE_CS][r[i].slot] : ex->tex[NVN_STAGE_CS][r[i].slot]) & 0xfffff),
                                                    kind == GFX_RES_IMG ? "image" : "texture");
            }
            vk_texture_unlock();
        }
    }
    {   // DEBUG-WBWHO
        extern uint64_t vk_dbg_cur_cs;
        const uint8_t *iid = gfx_shader_input_id(cs);
        vk_dbg_cur_cs = 0;
        for (int i = 0; i < 8; i++) vk_dbg_cur_cs = vk_dbg_cur_cs << 8 | iid[i];
    }
    readwatch(ex, NVN_STAGE_CS, cs, "dispatch");   // DEBUG-READWATCH
    twin_dispatch = 1;
    bind_resources(ex, info);
    twin_dispatch = 0;
    VkPassMark *m = dispatch_mark(ex, cs, (uint32_t)d->x, (uint32_t)d->y, (uint32_t)d->z);
    GPU_COND_BEGIN(ex);
    vkCmdDispatch(ex->cb, (uint32_t)d->x, (uint32_t)d->y, (uint32_t)d->z);
    GPU_COND_END(ex);
    vk_pass_mark_end(ex->cb, m);
    ex->dispatch_end_at = ++ex->recorded;
    pk_record(ex, 0, d->caller);   // DEBUG-PEEK
    if (vk_dump_armed) vk_dump_dispatch(ex, cs, p, info, d);
    vk_probe_dispatch(ex, cs, info);   // DEBUG-PROBE
    grid_far(ex, cs);
}

// DispatchComputeIndirect: vkCmdDispatchIndirect from the pool buffer. The shader reads the group counts from c0 0x200,
// so they are copied there on the GPU, into a c0 range no other dispatch uses, before the dispatch.
#ifdef GAME_NS2
static void op_dispatch_ind_(VkExec *ex, const p_dispatch_ind *d);
static void op_dispatch_ind(VkExec *ex, const p_dispatch_ind *d) {
    DISPATCH_PROGRAM(ex);
    op_dispatch_ind_(ex, d);
    DISPATCH_PROGRAM_END(ex);
}
static void op_dispatch_ind_(VkExec *ex, const p_dispatch_ind *d) {
#else
static void op_dispatch_ind(VkExec *ex, const p_dispatch_ind *d) {
#endif
    if (!ex->prog) return warn_once(W_PROGRAM, "a dispatch without a bound program is skipped");
    VkMemSpan ip;
    if (!vk_mem_resolve(d->ind, sizeof(VkDispatchIndirectCommand), &ip) || ip.offset % 4)
        return warn_once(W_INDIRECT, "indirect dispatch arguments at %#llx are not backed or not aligned: skipped", (unsigned long long)d->ind);
    cb_res(ex);
    dummies_init();
    int present;
    int cs_wait = 0;   // as in op_dispatch: translated and built beside the replay, left out meanwhile
    const GfxShader *cs = shader_for(ex, NVN_STAGE_CS, &present, &cs_wait, 0);
    if (!cs) {
        if (cs_wait) left_out(LO_CS_SHADER, ex->prog->serial, NULL);
        return;
    }
    const VkPipeInfo *info = NULL;
    VkPipeline p = vk_pipeline_compute(cs, &info);
    if (vk_pipeline_compute_pending()) return left_out(LO_CS_PIPE, ex->prog->serial, cs);   // being compiled beside (vk_pipeline.c)
    if (!p || !info) return warn_once(W_PIPELINE, "a compute pipeline could not be created: dispatches with it are skipped");
    vk_exec_barrier(ex);
    VK_MEM_USE(ip);
    VK_MEM_CENSUS(ip, sizeof(VkDispatchIndirectCommand));
    bind_pipeline(ex, VK_PIPELINE_BIND_POINT_COMPUTE, p);
    c0_dim[0] = c0_dim[1] = c0_dim[2] = 0;
    B.c0_valid[C0_K(NVN_STAGE_CS)] = 0;   // a fresh c0 range: the copy below must not change one an earlier dispatch reads
    twin_dispatch = 1;
    bind_resources(ex, info);
    twin_dispatch = 0;
    if (B.c0_valid[C0_K(NVN_STAGE_CS)]) {   // the shader binds c0
        VkBufferCopy cp = {ip.offset, B.c0_off[C0_K(NVN_STAGE_CS)] + 0x200, sizeof(VkDispatchIndirectCommand)};
        vkCmdCopyBuffer(ex->cb, ip.buffer, B.c0_buf[C0_K(NVN_STAGE_CS)], 1, &cp);
        ex->recorded++;
#ifdef GAME_NS2
        cp.dstOffset = B.c0_off[C0_K(NVN_STAGE_CS)] + 4;   // vk_c0_fill: NVN2 compute reads them there too
        vkCmdCopyBuffer(ex->cb, ip.buffer, B.c0_buf[C0_K(NVN_STAGE_CS)], 1, &cp);
        ex->recorded++;
#endif
        // The copies before the dispatch reads them. The full barrier above ordered the work before the dispatch, so
        // this one waits for the copies alone: a full one drained the GPU again ~14 times a frame, about 0.4 ms of the
        // GPU's 6.1 at 1440p on the RTX 5070 (DEBUG-BARDROP, 2026-12-18).
#ifdef GAME_NS2
        emu_barrier_on(ex->cb, VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_UNIFORM_READ_BIT | VK_ACCESS_2_SHADER_READ_BIT);
        ex->recorded++;
#else
        vk_exec_barrier(ex);
#endif
        B.c0_valid[C0_K(NVN_STAGE_CS)] = 0;   // the range no longer holds B.c0[k]
    }
    VkPassMark *m = dispatch_mark(ex, cs, 0, 0, 0);
    GPU_COND_BEGIN(ex);
    vkCmdDispatchIndirect(ex->cb, ip.buffer, ip.offset);
    GPU_COND_END(ex);
    vk_pass_mark_end(ex->cb, m);
    ex->dispatch_end_at = ++ex->recorded;
    pk_record(ex, d->ind, d->caller);   // DEBUG-PEEK
    vk_mem_count(ip.cls, VK_MUSE_IND, sizeof(VkDispatchIndirectCommand));
    VK_MEM_BOUND(ip);
    if (vk_dump_armed) vk_dump_dispatch(ex, cs, p, info, &(p_dispatch){0, 0, 0, d->caller});
    vk_probe_dispatch(ex, cs, info);   // DEBUG-PROBE
}

// DEBUG-DISPLOG: REKARINA_DISPLOG=<first frame>:<frames>: in those frames a line per dispatch (op_dispatch), per inline
// uniform update (op_update_ub), per game barrier and per barrier decision before a dispatch (vk_exec.c), to read what
// stands between the dispatches of a frame.
int vk_displog_frame(void) {
    static int on = -1;
    static uint64_t from, cnt;
    if (on < 0) { const char *e = cfg_get("REKARINA_DISPLOG"); on = e && sscanf(e, "%llu:%llu", (unsigned long long *)&from, (unsigned long long *)&cnt) == 2; }
    if (!on) return 0;
    uint64_t f = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    return f >= from && f < from + cnt;
}

// Inline uniform updates in a row (REKARINA_UB_ROW=1; off by default: a full barrier before every copy, as up to
// 2.0.11). Measured 2026-12-16 with CLEAR_IN_PASS (n59/cl.out, ABBA at 1440 on the RTX 5070): ~95 fewer full barriers
// a frame, the GPU's time a frame unchanged (6.7 against 6.6 ms), fps 104.5 against 108.5: no gain, kept as a switch
// for cards where a barrier may cost more. The barrier before an update's copy makes the earlier draws finish with the old contents. When since
// the last full barrier nothing but other updates' copies was recorded, to ranges apart from this one, that barrier
// already stands between those draws and this copy too, and the copies need no order among themselves. The draw or
// dispatch after the row orders itself behind the copies as before (its pass begin or its own barrier). In the
// benchmark tour such updates made ~80 of the ~280 full barriers of a frame (DEBUG-BARRIERSITES, 2026-12-16).
static struct { const VkExec *ex; VkCommandBuffer cb; uint64_t base, at; int n; VkBuffer buf[16]; VkDeviceSize lo[16], hi[16]; } UR;
static int ub_row(void) {
    static int on = -1;
    if (on < 0) on = rt_knob("UB_ROW", "0") != 0;
    return on;
}

// The deferred inline uniform updates of the submission (vk_usnap.c) into their buffers: one barrier, then a copy per
// span of their bytes. Where the recording ends, and before a held submission's rest (vk_exec.c).
static void ub_flush_write(void *ctx, uint64_t addr, const uint8_t *d, uint64_t n) {
    VkExec *ex = ctx;
    while (n) {
        VkMemSpan sp;
        if (!vk_mem_resolve(addr, n, &sp) && !vk_mem_resolve(addr, 1, &sp)) {
            warn_once(W_UB, "UpdateUniformBuffer to %#llx is not backed: dropped", (unsigned long long)addr);
            return;
        }
        uint64_t k = sp.avail < n ? sp.avail : n;
        if (!k) return;
        VkBuffer b;
        VkDeviceSize o;
        memcpy(scratch(ex, k, &b, &o), d, k);
        VK_MEM_PICK(sp);
        VK_MEM_RANGE(sp, k);
        vk_mem_tail_write(&sp, k);
        VkBufferCopy cp = {o, sp.offset, k};
        vkCmdCopyBuffer(ex->cb, b, sp.buffer, 1, &cp);
        ex->recorded++;
        addr += k, d += k, n -= k;
    }
}
void vk_exec_ub_flush(VkExec *ex) {
    if (!vk_usnap_du_pending()) return;
    vk_exec_pass_end(ex);
    vk_exec_barrier(ex);   // the work recorded before is done with the buffers' old bytes
    vk_usnap_du_flush(ub_flush_write, ex);
}

static void op_update_ub(VkExec *ex, const p_update_ub *u) {
    if (!u->size) return;
    if (vk_displog_frame())
        rt_log("DISPLOG ub %#llx %llu bytes, in pass %d, %u since the last dispatch", (unsigned long long)u->dst,
               (unsigned long long)u->size, ex->in_pass, (unsigned)(ex->recorded - ex->dispatch_end_at));
    VkMemSpan sp;
    if (!vk_mem_resolve(u->dst, u->size, &sp)) return warn_once(W_UB, "UpdateUniformBuffer to %#llx is not backed: dropped", (unsigned long long)u->dst);
    if (!vk_exec_ac_value && vk_usnap_defers() && vk_usnap_defer(u->dst, u->size, u->data)) {
        // deferred (vk_usnap.c "Deferred inline uniform updates"): no barrier and no copy here, so the passes around it
        // go on as pass after pass; the write-back notes as for the copy, and the update ring for ubo_ptr's reads
        plat_mutex_lock(&vk_par_lock);
        int owned = vk_mem_gpu_wrote_later(&sp, u->size);
        plat_mutex_unlock(&vk_par_lock);
        vk_mem_count(sp.cls, VK_MUSE_GPU_WRITE, u->size);
        note_written(ex, u->dst, u->size, owned, 0);
        upd_note(ex, u);
        return;
    }
    vk_exec_ub_flush(ex);   // deferred ones before it land first (an update written at once: rare)
    cb_res(ex);
    int row = ub_row() && UR.ex == ex && UR.cb == ex->cb && UR.at == ex->recorded && UR.base == ex->barrier_at && UR.n < 16;
    for (int i = 0; row && i < UR.n; i++)
        if (UR.buf[i] == sp.buffer && sp.offset < UR.hi[i] && UR.lo[i] < sp.offset + u->size) row = 0;
    if (row) vk_exec_pass_end(ex), vk_exec_frame.skipped_barriers++;   // the row's barrier covers this copy too
    else {
        vk_exec_barrier(ex);   // earlier draws finished with the old contents
        UR.ex = ex, UR.cb = ex->cb, UR.n = 0, UR.base = ex->barrier_at == ex->recorded ? ex->barrier_at : ~0ull;
    }
    VkBuffer b;
    VkDeviceSize o;
    memcpy(scratch(ex, u->size, &b, &o), u->data, u->size);
    VK_MEM_PICK(sp);
    VK_MEM_RANGE(sp, u->size);
    VkBufferCopy cp = {o, sp.offset, u->size};
    vkCmdCopyBuffer(ex->cb, b, sp.buffer, 1, &cp);
    // Chunks of a draw stretch may still be recording (vk_exec.c par_join_op: an update no longer waits for them): the
    // write-back note under the lock they note theirs with, and the snapshot's copy of the range dropped only for
    // draws after this point (vk_usnap_drop_update).
    plat_mutex_lock(&vk_par_lock);
    int owned = vk_mem_gpu_wrote(&sp, u->size);
    if (vk_exec_ub_nojoin()) vk_usnap_drop_update(u->dst, u->size, u->data);
    else vk_usnap_drop(u->dst, u->size);
    plat_mutex_unlock(&vk_par_lock);
    ex->recorded++;
    UR.buf[UR.n] = sp.buffer, UR.lo[UR.n] = sp.offset, UR.hi[UR.n] = sp.offset + u->size, UR.n++, UR.at = ex->recorded;
    vk_mem_count(sp.cls, VK_MUSE_GPU_WRITE, u->size);
    note_written(ex, u->dst, u->size, owned, 0);
    upd_note(ex, u);
}

// ---- bind ops

// The handles a bind op just stored are looked up by the next draw a few hundred nanoseconds later: in the descriptor
// memo (TD), the feedback memo (FM) and the texture registry's slot table, megabytes of tables a frame's handles are
// scattered over, so each lookup was a cache miss on the replay thread (the single hottest lines of tex_info,
// feedback_scan and vk_texture_by_id_locked in the village profile). Asked for here, the lines arrive while the ops
// between the bind and the draw are decoded. TD and FM share the index: the type and separate bits of TD's hash lie
// below the 51 bits its shift drops.
static void prefetch_handles(const uint64_t *row, int cap, const p_bind_handles *b) {
    if (!row || b->first < 0 || b->n <= 0 || b->n > 32 || b->first + b->n > cap) return;
    if (vk_par_walk && !vk_par_worker) return;   // the walk of a stretch: the chunks' threads look the handles up
    if (!TD || !FM) return;                        // nothing looked up on this thread yet (rec_tables)
    for (int i = 0; i < b->n; i++) {
        uint64_t h = row[b->first + i];
        if (!h) continue;
        uint32_t k = (uint32_t)((h * 0x9E3779B97F4A7C15ull) >> 51);
        __builtin_prefetch(&TD[k]);
        __builtin_prefetch((const char *)&TD[k] + sizeof TD[0] - 1);
        __builtin_prefetch(&FM[k]);
        vk_texture_slot_prefetch((int)(h & 0xfffff));
    }
}

static void bind_handles(uint64_t *dst, int cap, const p_bind_handles *b) {
    if (b->stage < 0 || b->stage >= 6 || b->first < 0 || b->n < 0 || b->n > 32 || b->first + b->n > cap) {
        warn_once(W_BIND, "a bind of %d handles at %d of stage %d is out of range: ignored", b->n, b->first, b->stage);
        return;
    }
    memcpy(&dst[b->first], b->h, sizeof(uint64_t) * (size_t)b->n);
}

#ifdef GAME_NS2
// One ID space per descriptor pool (nvn_api_obj.c nvn_dpool_base): the IDs of the handles just bound move to the part
// of the back end's tables that the bound texture (and sampler) pool owns. A game with one pool of each kind has base 0.
static void pool_rebase(VkExec *ex, const p_bind_handles *b, uint64_t *row, int cap, int tex, int samp) {
    int32_t tb = tex && ex->tex_pool ? ex->tex_pool->base : 0, sb = samp && ex->samp_pool ? ex->samp_pool->base : 0;
    if ((!tb && !sb) || !row || b->first < 0 || b->n < 0 || b->first + b->n > cap) return;
    for (int i = b->first; i < b->first + b->n; i++) {   // texture ID in bits 0-19, sampler ID (also a separate one) 20-31
        uint64_t h = row[i], tid = h & 0xfffff, sid = h >> 20 & 0xfff;
        if (tid && tex) tid += (uint64_t)tb;
        if (sid && samp) sid += (uint64_t)sb;
        row[i] = (tid & 0xfffff) | (sid & 0xfff) << 20;
    }
}
#endif

// Draw marks (DEBUG-DRAWCRUMB grown into the lost device's report): a breadcrumb before every draw op (vk_crumbs.c,
// words 4 and 5: the top of the pipe once the GPU reaches it, the bottom once everything before it has finished) and a
// ring of what each draw was. A lost device then names the draw the GPU could not finish (the first whose bottom mark
// never came: everything before it had finished) and the ones it had reached beyond it, each with its shaders, its
// arguments (an indirect draw's as the CPU's copy reads them now), its buffers (one whose memory went is marked) and
// its textures, and writes those draws' shader code beside the log (logs/<stem>-lost-shaders.bin, which the problem
// report carries), so one player's log is enough to read the shader that hung. Why: on AMD's drivers a hang reports no
// fault address ("No fault detected"), and the pass marks say only the pass and the part of up to 60 draws (three
// RX 6600 logs of a crash looking at the mountain from the village, 2026-11-25, named no draw).
// REKARINA_DRAW_CRUMBS=1 always, with both marks; top always, the top-of-pipe mark alone (the report then names the last
// draw the GPU reached and the ones before it; what to ask of a player whose NVIDIA card lost the device with a fault
// address and no draw); 0 never; unset: the run after a lost device on AMD (vk_crumbs.c vk_draw_marks_default).
#define DC_N (1u << 16)
typedef struct {
    uint32_t n, op, prev, mark;          // prev: the draw recorded before it into the same command buffer (0 none);
                                         // mark: the pass mark it was recorded under (vk_crumbs.c ring; 0 none)
    uint64_t fence, prog, frame, ibuf, ind, vb[4], vbn[4], ubo[2][6], ubon[2][6], ssbo[2][4], tex[2][8];
    uint8_t tslot[2][8], ntex[2];        // the textures the shaders read (vertex or mesh, fragment): slot and handle
    const GfxShader *sh[3];              // vertex or task, geometry or mesh, fragment: set once the draw is prepared
    int32_t count, base, first, instances;
    uint16_t pass_w, pass_h;
    uint8_t worker, cond, prepared;
} DrawCrumb;
static DrawCrumb *dc_ring;
static volatile int32_t dc_seq;
static int dc_on = -1;
static _Thread_local uint32_t dc_cur, dc_last;   // the draw being prepared; the last one marked into dc_last_cb
static _Thread_local VkCommandBuffer dc_last_cb;

static int draw_marks_on(void) {
    if (dc_on >= 0) return dc_on;
    const char *e = cfg_get("REKARINA_DRAW_CRUMBS");
    int vk_draw_marks_default(void), vk_draw_marks_possible(void), vk_draw_marks_default_top(void);
    void vk_draw_marks_top_only(int on);
    int on = e && *e ? *e != '0' : vk_draw_marks_default();
    int top = e && *e ? !strcmp(e, "top") : vk_draw_marks_default_top();
    if (on && !vk_draw_marks_possible()) on = 0;
    if (on && !(dc_ring = calloc(DC_N, sizeof *dc_ring))) on = 0;
    if (on) vk_draw_marks_top_only(top);
    if (on || (e && *e))
        rt_log("vk: draw marks %s (%s%s): a lost graphics device names the draw the GPU %s", on ? "on" : "off",
               e && *e ? "REKARINA_DRAW_CRUMBS" : "a run of the last three lost the graphics device, the buffer marks",
               on && top ? "; top-of-pipe marks alone" : "", on && top ? "had reached" : "could not finish");
    __atomic_store_n(&dc_on, on, __ATOMIC_RELEASE);
    return on;
}

static void draw_crumb(VkExec *ex, uint32_t op, const void *payload) {
    extern _Thread_local int vk_par_worker;
    uint32_t n = (uint32_t)__atomic_add_fetch(&dc_seq, 1, __ATOMIC_RELAXED) & 0x0fffffff;
    if (!n) n = (uint32_t)__atomic_add_fetch(&dc_seq, 1, __ATOMIC_RELAXED) & 0x0fffffff;   // 0 means none
    DrawCrumb *d = &dc_ring[n & (DC_N - 1)];
    memset(d, 0, sizeof *d);
    d->n = n, d->op = op, d->fence = ex->fence, d->prog = ex->prog ? ex->prog->serial : 0;
    d->prev = dc_last_cb == ex->cb ? dc_last : 0;
    dc_last = n, dc_last_cb = ex->cb, dc_cur = n;
    d->mark = ex->mark ? ex->mark->id : 0;
    d->frame = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) + 1;
    d->pass_w = (uint16_t)ex->pass_w, d->pass_h = (uint16_t)ex->pass_h;
    d->worker = (uint8_t)vk_par_worker;
    d->instances = 1;
#ifdef GAME_NS2
    d->cond = (uint8_t)ex->gpu_cond;
#endif
    if (op == OP_DRAW_IDX) {
        const p_draw_idx *p = payload;
        d->ibuf = p->ibuf, d->count = p->count, d->base = p->base_vertex, d->instances = p->instances > 0 ? p->instances : 1;
        d->first = p->base_instance;
    } else if (op == OP_DRAW) {
        const p_draw *p = payload;
        d->count = p->count, d->base = p->first, d->instances = p->instances > 0 ? p->instances : 1, d->first = p->base_instance;
    } else if (op == OP_DRAW_IDX_IND) {
        const p_draw_idx_ind *p = payload;
        d->ibuf = p->ibuf, d->ind = p->ind, d->count = -1;
#ifdef GAME_NS2
    } else if (op == OP_DRAW_MESH) {
        const p_draw_mesh *p = payload;
        d->count = (int32_t)p->count, d->base = (int32_t)p->first;
    } else if (op == OP_DRAW_MESH_IND) {
        d->ind = ((const p_draw_mesh_ind *)payload)->ind, d->count = -1;
#endif
    }
    for (int i = 0; i < 4; i++) d->vb[i] = ex->vbuf[i].address, d->vbn[i] = ex->vbuf[i].size;
    static const int st[2] = {NVN_STAGE_VS, NVN_STAGE_FS};
    for (int s = 0; s < 2; s++) {
        for (int i = 0; i < 6; i++) d->ubo[s][i] = ex->ubo[st[s]][i].addr, d->ubon[s][i] = ex->ubo[st[s]][i].size;
        for (int i = 0; i < 4; i++) d->ssbo[s][i] = ex->ssbo[st[s]][i].addr;
    }
    vk_crumb(ex->cb, VK_CRUMB_DRAW, n);
}

// DEBUG-DRAWSOF: REKARINA_DRAWS_OF=<shader id>[:<n>] with REKARINA_DRAW_CRUMBS on: the first n (100) draws through a shader
// of that id, each with what is bound for it, one line a draw as a lost device's report names it.
static unsigned long long dc_shader_id(const GfxShader *s);
void vk_exec_draw_crumb_describe(uint32_t n, char *o, size_t size);
static void draws_of(uint32_t n, const GfxShader *a, const GfxShader *b, const GfxShader *c) {
    static unsigned long long id;
    static volatile int32_t left = -1;
    if (left < 0) {
        const char *e = cfg_env("REKARINA_DRAWS_OF"), *k = e ? strchr(e, ':') : NULL;
        id = e && *e ? strtoull(e, NULL, 16) : 0;
        left = !id ? 0 : k ? atoi(k + 1) : 100;
    }
    if (!left || (dc_shader_id(a) != id && dc_shader_id(b) != id && dc_shader_id(c) != id)) return;
    if (__atomic_fetch_sub(&left, 1, __ATOMIC_RELAXED) <= 0) { __atomic_store_n(&left, 0, __ATOMIC_RELAXED); return; }
    char t[4096];
    vk_exec_draw_crumb_describe(n, t, sizeof t);
    rt_log("DRAWSOF %s", t);
}

// The prepared draw's shaders (prepare_draw, prepare_stages), into the record of the draw being prepared.
static void draw_crumb_shaders(const VkExec *ex, int mesh, const GfxShader *a, const GfxShader *b, const GfxShader *c) {
    if (dc_on <= 0 || !dc_cur) return;
    DrawCrumb *d = &dc_ring[dc_cur & (DC_N - 1)];
    if (d->n == dc_cur) {
        d->sh[0] = a, d->sh[1] = b, d->sh[2] = c, d->prepared = 1;
        // the textures the shaders read, at their slots (the bound handles of slots no shader reads are left out)
        const GfxShader *rs[2] = {mesh ? b : a, c};
        const int stage[2] = {mesh ? NVN_STAGE_MS : NVN_STAGE_VS, NVN_STAGE_FS};
        for (int s = 0; s < 2; s++) {
            const GfxShaderRes *res;
            int nres = rs[s] ? gfx_shader_resources(rs[s], GFX_RES_TEX, &res) : 0, k = 0;
            for (int r = 0; r < nres && k < 8; r++) {
                if (res[r].slot < 0 || res[r].slot >= 128) continue;
                d->tslot[s][k] = (uint8_t)res[r].slot, d->tex[s][k] = ex->tex[stage[s]][res[r].slot], k++;
            }
            d->ntex[s] = (uint8_t)k;
        }
        draws_of(d->n, a, b, c);
    }
    dc_cur = 0;
}

uint64_t vk_exec_draw_crumb_fence(uint32_t n) {   // DEBUG-LIVECHECK: the submission of draw crumb n, 0 unknown
    const DrawCrumb *d = dc_ring ? &dc_ring[n & (DC_N - 1)] : NULL;
    return d && d->n == n ? d->fence : 0;
}

static unsigned long long dc_shader_id(const GfxShader *s) {   // the first 8 bytes of the input id (gfx.h), as the logs
    if (!s) return 0;
    const uint8_t *iid = gfx_shader_input_id(s);
    unsigned long long v = 0;
    for (int i = 0; i < 8; i++) v = v << 8 | iid[i];
    return v;
}

void vk_exec_draw_crumb_describe(uint32_t n, char *o, size_t size) {
    const DrawCrumb *d = dc_ring ? &dc_ring[n & (DC_N - 1)] : NULL;
    if (!d || d->n != n) {
        snprintf(o, size, "draw %u (no record: a later draw took its slot)", n);
        return;
    }
    int mesh = 0;
#ifdef GAME_NS2
    mesh = d->op == OP_DRAW_MESH || d->op == OP_DRAW_MESH_IND;
#endif
    size_t k = (size_t)snprintf(o, size, "draw %u: %s of submission %llu, frame %llu, pass %ux%u (mark %u), program %llu, ", n,
                                nvn_op_name(d->op), (unsigned long long)d->fence, (unsigned long long)d->frame, d->pass_w,
                                d->pass_h, d->mark, (unsigned long long)d->prog);
    if (k < size) {
        if (!d->prepared)
            k += (size_t)snprintf(o + k, size - k, "not drawn (left out or still being prepared)");
        else if (mesh)
            k += (size_t)snprintf(o + k, size - k, "ts %016llx ms %016llx fs %016llx", dc_shader_id(d->sh[0]),
                                  dc_shader_id(d->sh[1]), dc_shader_id(d->sh[2]));
        else
            k += (size_t)snprintf(o + k, size - k, "vs %016llx%s fs %016llx", dc_shader_id(d->sh[0]), d->sh[1] ? " gs" : "",
                                  dc_shader_id(d->sh[2]));
    }
    if (k < size && d->ind) {
        uint32_t a[5] = {0};
        int ok = plat_mem_read(d->ind, a, mesh ? 12 : 20);
        if (!ok) k += (size_t)snprintf(o + k, size - k, ", indirect at %#llx (not readable)", (unsigned long long)d->ind);
        else if (mesh)
            k += (size_t)snprintf(o + k, size - k, ", indirect at %#llx, the CPU's copy now: %u x %u x %u groups",
                                  (unsigned long long)d->ind, a[0], a[1], a[2]);
        else
            k += (size_t)snprintf(o + k, size - k, ", indirect at %#llx, the CPU's copy now: %u indices, %u instances, first %u, "
                                  "base vertex %d, base instance %u", (unsigned long long)d->ind, a[0], a[1], a[2], (int32_t)a[3], a[4]);
    } else if (k < size)
        k += (size_t)snprintf(o + k, size - k, ", %d %s, %d instance%s, base %d, base instance %d", d->count,
                              mesh ? "groups" : "elements", d->instances, d->instances == 1 ? "" : "s", d->base, d->first);
    if (k < size)
        k += (size_t)snprintf(o + k, size - k, ", %s%s;", d->worker ? "recorded in a chunk" : "recorded by the replay",
                              d->cond ? ", under a GPU condition" : "");
    VkMemSpan sp;
#define ADDR(what, a, len) do { if ((a) && k < size) k += (size_t)snprintf(o + k, size - k, " %s %#llx+%#llx%s", what, \
        (unsigned long long)(a), (unsigned long long)(len), vk_mem_resolve((a), 1, &sp) ? "" : " NOT BACKED NOW"); } while (0)
    ADDR("index", d->ibuf, 0);
    for (int i = 0; i < 4; i++) ADDR("vb", d->vb[i], d->vbn[i]);
    for (int s = 0; s < 2; s++) {
        for (int i = 0; i < 6; i++) ADDR(s ? "fs-ubo" : "vs-ubo", d->ubo[s][i], d->ubon[s][i]);
        for (int i = 0; i < 4; i++) ADDR(s ? "fs-ssbo" : "vs-ssbo", d->ssbo[s][i], 0);
    }
#undef ADDR
    for (int s = 0; s < 2; s++)
        for (int i = 0; i < d->ntex[s] && i < 8; i++) {
            if (k >= size) break;
            const char *sn = s ? "fs" : mesh ? "ms" : "vs";
            int cur = 0;
            const VkTexImage *t = d->tex[s][i] ? vk_texture_by_id_report((int)(d->tex[s][i] & 0xfffff), &cur) : NULL;
            if (t)
                k += (size_t)snprintf(o + k, size - k, " %s-tex%u %#llx = image %u %ux%u fmt %d, %u levels %u layers%s%s", sn,
                                      d->tslot[s][i], (unsigned long long)d->tex[s][i], t->serial, t->width, t->height,
                                      (int)t->format, t->levels, t->layers, cur ? "" : " (as last resolved)",
                                      t->bound && !vk_mem_resolve(t->addr, 1, &sp) ? " ITS MEMORY NOT BACKED NOW" : "");
            else
                k += (size_t)snprintf(o + k, size - k, " %s-tex%u %#llx (no image now)", sn, d->tslot[s][i],
                                      (unsigned long long)d->tex[s][i]);
        }
}

// Writes the shaders of the listed draws, each once, to logs/<stem>-lost-shaders.bin beside the log: "RKLS", version
// 1, the count; then per shader its 8-byte id (as the log prints it), its stage (0 vertex or task, 1 geometry or mesh,
// 2 fragment), its word count and its SPIR-V words (gfx_shader_spirv: unpacked again if it was parked).
static void dc_write_shaders(const uint32_t *list, int nl) {
    const char *lp = rt_log_path();   // beside the log, or in the working folder when the log goes elsewhere
    char path[1024];
    snprintf(path, sizeof path, "%s", lp ? lp : "");
    char *cut = strrchr(path, '/'), *cut2 = strrchr(path, '\\');
    if (cut2 > cut) cut = cut2;
    if (cut) snprintf(cut + 1, sizeof path - (size_t)(cut + 1 - path), "%s", RT_FILE_STEM "-lost-shaders.bin");
    else snprintf(path, sizeof path, "%s", RT_FILE_STEM "-lost-shaders.bin");
    const GfxShader *seen[48];
    int ns = 0, nmod = 0;
    FILE *f = fopen(path, "wb");
    if (!f) return;
    uint32_t hdr[3] = {0x534c4b52u, 1, 0};   // "RKLS"
    fwrite(hdr, 4, 3, f);
    for (int i = 0; i < nl; i++) {
        const DrawCrumb *d = &dc_ring[list[i] & (DC_N - 1)];
        if (d->n != list[i] || !d->prepared) continue;
        for (int s = 0; s < 3; s++) {
            const GfxShader *sh = d->sh[s];
            int dup = !sh;
            for (int j = 0; j < ns && !dup; j++) dup = seen[j] == sh;
            if (dup || ns >= 48) continue;
            seen[ns++] = sh;
            uint64_t w = 0;
            const uint32_t *code = gfx_shader_spirv(sh, &w);
            if (!code || !w) continue;
            unsigned long long id = dc_shader_id(sh);
            uint32_t meta[2] = {(uint32_t)s, (uint32_t)w};
            fwrite(&id, 8, 1, f), fwrite(meta, 4, 2, f), fwrite(code, 4, (size_t)w, f);
            nmod++;
        }
    }
    hdr[2] = (uint32_t)nmod;
    fseek(f, 0, SEEK_SET);
    fwrite(hdr, 4, 3, f);
    fclose(f);
    rt_log("vk: draw marks: the code of %d shaders of those draws written to %s", nmod, path);
}

// The lost device's draws (vk_crumbs.c vk_crumbs_report): reached, the newest draw whose top mark the GPU wrote;
// finished, the newest draw before which everything had finished: the GPU did not finish that draw. The draws from it
// to the reached one, in the order the GPU met them (each record's prev), when they are in one command buffer.
void vk_exec_draw_marks_report(uint32_t reached, uint32_t finished) {
    if (dc_on <= 0 || !dc_ring) return;
    if (!reached && !finished) {
        rt_log("vk: draw marks: the GPU reached no marked draw");
        return;
    }
    int vk_draw_marks_is_top_only(void);
    if (vk_draw_marks_is_top_only()) {   // no end-of-pipe marks: the last draw reached and the ones recorded before it
        static char tt[4096];
        uint32_t tl[8];
        int ntl = 0;
        rt_log("vk: draw marks: the GPU last reached draw %u (top-of-pipe marks alone: that draw or one of the few before "
               "it, still in the pipe, is the one that failed)", reached);
        for (uint32_t x = reached; x && ntl < 6;) {
            const DrawCrumb *d = &dc_ring[x & (DC_N - 1)];
            if (d->n != x) break;
            vk_exec_draw_crumb_describe(x, tt, sizeof tt);
            rt_log("vk:   %s %s", ntl ? "before it:" : "LAST REACHED", tt);
            tl[ntl++] = x;
            x = d->prev;
        }
        dc_write_shaders(tl, ntl);
        return;
    }
    rt_log("vk: draw marks: the GPU last reached draw %u; everything before the mark of draw %u had finished, so the GPU "
           "did not finish draw %u (the commands from its mark to the next draw's: its preparation and the draw)%s", reached,
           finished, finished, reached == finished ? "" : "; the draws after it had begun or were queued");
    static char t[4096];
    uint32_t list[24];
    int nl = 0;
    list[nl++] = finished;
    // the walk back from the reached draw to the unfinished one
    uint32_t chain[24], nc = 0, x = reached;
    while (x && x != finished && nc < 23) {
        const DrawCrumb *d = &dc_ring[x & (DC_N - 1)];
        if (d->n != x) break;
        chain[nc++] = x;
        x = d->prev;
    }
    int linked = x == finished;
    vk_exec_draw_crumb_describe(finished, t, sizeof t);
    rt_log("vk:   NOT FINISHED %s", t);
    if (reached != finished) {
        if (linked)
            for (int i = (int)nc - 1; i >= 0; i--) {
                vk_exec_draw_crumb_describe(chain[i], t, sizeof t);
                rt_log("vk:   then %s", t);
                if (nl < 24) list[nl++] = chain[i];
            }
        else {
            vk_exec_draw_crumb_describe(reached, t, sizeof t);
            rt_log("vk:   last reached (another command buffer; %u draws walked back) %s", nc, t);
            if (nl < 24) list[nl++] = reached;
        }
    }
    {   // the two draws before the unfinished one, for the pass's context
        const DrawCrumb *d = &dc_ring[finished & (DC_N - 1)];
        uint32_t p = d->n == finished ? d->prev : 0;
        for (int i = 0; i < 2 && p; i++) {
            const DrawCrumb *q = &dc_ring[p & (DC_N - 1)];
            if (q->n != p) break;
            vk_exec_draw_crumb_describe(p, t, sizeof t);
            rt_log("vk:   finished before it: %s", t);
            p = q->prev;
        }
    }
    dc_write_shaders(list, nl);
}

void vk_exec_op_draw(VkExec *ex, uint32_t op, const void *payload) {
    if (__builtin_expect(dc_on < 0, 0)) draw_marks_on();
    if (dc_on && ex->cb && (op == OP_DRAW || op == OP_DRAW_IDX || op == OP_DRAW_IDX_IND
#ifdef GAME_NS2
                            || op == OP_DRAW_MESH || op == OP_DRAW_MESH_IND
#endif
                            ))
        draw_crumb(ex, op, payload);
    {   // DEBUG-DRAWMARKSTEST: REKARINA_DRAW_MARKS_TEST=<frame>: the lost device's draw report once, at that frame's
        // first marked draw, from the words as the GPU has written them so far (no loss: a check of the report's text
        // and of the shader file it writes)
        extern _Thread_local int vk_par_worker;
        static int64_t at = -2;
        if (at == -2) { const char *e = cfg_env("REKARINA_DRAW_MARKS_TEST"); at = e && *e ? strtoll(e, NULL, 0) : -1; }
        int64_t want = __atomic_load_n(&at, __ATOMIC_RELAXED);
        if (want >= 0 && dc_on > 0 && !vk_par_worker &&
            (int64_t)__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) >= want &&
            __atomic_compare_exchange_n(&at, &want, -1, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {
            int vk_draw_marks_read(uint32_t *reached, uint32_t *finished);
            uint32_t r = 0, f = 0;
            if (vk_draw_marks_read(&r, &f)) rt_log("vk: draw marks test at frame %llu (no loss: the words as they stand)",
                                                   (unsigned long long)__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED)),
                                            vk_exec_draw_marks_report(r, f);
        }
    }
    if ((op == OP_DRAW || op == OP_DRAW_IDX || op == OP_DRAW_IDX_IND
#ifdef GAME_NS2
         || op == OP_DRAW_MESH || op == OP_DRAW_MESH_IND
#endif
         ) && __builtin_expect(vk_oqlog_enabled != 0, 0)) {   // DEBUG-OQLOG: every draw op the game made while samples were counted
        if (vk_oqlog_enabled < 0) vk_oqlog_on();
        vk_oqlog_note(nvn_op_name(op), ex->render_disabled, op == OP_DRAW_IDX ? ((const p_draw_idx *)payload)->count : -1);
    }
    switch (op) {
    case OP_BIND_PROGRAM: {
        const p_bind_program *b = payload;
#ifdef GAME_NS2
        // NVN binds the stages the mask names (MacNativeGames ns2-port.md: Pokemon Pokopia binds compute programs
        // between draws). Compute goes to cprog, every other stage bit (NVN2's task and mesh bits included) to prog.
        if (b->stages & NVN_SHADER_STAGE_COMPUTE_BIT) ex->cprog = b->prog;
        if (b->stages & ~NVN_SHADER_STAGE_COMPUTE_BIT) ex->prog = b->prog, ex->prog_stages = b->stages;
#else
        ex->prog = b->prog, ex->prog_stages = b->stages;
#endif
        __builtin_prefetch(b->prog);   // its serial and stages are read at the next draw
        BK.c1[0] = BK.c1[1] = 0;
        bind_gen++;
        break;
    }
    case OP_BIND_STATE: {
        const p_bind_state *b = payload;
        blend_st bs;
        switch (b->kind) {
        case 0:
            memcpy(&bs, b->bytes, sizeof bs);
            if (bs.target < 8) ex->pipe.blend[bs.target] = bs;
            break;
        case 1: memcpy(&ex->pipe.color, b->bytes, sizeof ex->pipe.color); break;
        case 2: memcpy(&ex->pipe.chmask, b->bytes, sizeof ex->pipe.chmask); break;
        case 3: memcpy(&ex->pipe.ms, b->bytes, sizeof ex->pipe.ms); break;
        case 4: memcpy(&ex->pipe.poly, b->bytes, sizeof ex->pipe.poly); break;
        case 5: memcpy(&ex->pipe.ds, b->bytes, sizeof ex->pipe.ds); break;
        case 6: memcpy(&ex->point_size, b->bytes, sizeof ex->point_size); break;
        }
        break;
    }
    case OP_BIND_VATTR: {
        const p_bind_vattr *b = payload;
        if (b->first < 0 || b->n < 0 || b->first + b->n > 16) break;
        memset(ex->pipe.vattr, 0, sizeof ex->pipe.vattr);   // MNG: the new list replaces the old one
        memcpy(&ex->pipe.vattr[b->first], b->st, sizeof(uint32_t) * (size_t)b->n);
        break;
    }
    case OP_BIND_VSTREAM: {
        const p_bind_vstream *b = payload;
        if (b->first < 0 || b->n < 0 || b->first + b->n > 16) break;
        memset(ex->pipe.vstream, 0, sizeof ex->pipe.vstream);
        memcpy(&ex->pipe.vstream[b->first], b->st, sizeof(vs_st) * (size_t)b->n);
        break;
    }
    case OP_BIND_VBUF: {
        const p_bind_vbuf *b = payload;
        if (b->first < 0 || b->n < 0 || b->first + b->n > 16) break;
        memcpy(&ex->vbuf[b->first], b->r, sizeof(NVNbufferRange) * (size_t)b->n);
        break;
    }
    case OP_BIND_UBO: {
        const p_bind_buf *b = payload;
        if (b->stage >= 0 && b->stage < 6 && b->index >= 0 && b->index < 18) {
            p_bind_buf *o = &ex->ubo[b->stage][b->index];
            const int q = bk_row(b->stage);
            if (q < 2 && (o->addr != b->addr || o->size != b->size)) BK.ubo[q] &= ~(1u << b->index);
            *o = *b;
        }
        bind_gen++;
        break;
    }
    case OP_BIND_SSBO: {
        const p_bind_buf *b = payload;
        if (b->stage >= 0 && b->stage < 6 && b->index >= 0 && b->index < 16) {
            p_bind_buf *o = &ex->ssbo[b->stage][b->index];
            const int q = bk_row(b->stage);
            if (q < 2 && (o->addr != b->addr || o->size != b->size)) BK.ssbo[q] &= ~(1u << b->index), BK.c0[q] = 0;
            *o = *b;
        }
        {   // DEBUG-SSBOLOG: REKARINA_SSBOLOG=<frame>: every storage buffer bind of that frame
            static int on = -1;
            static uint64_t from;
            if (on < 0) { const char *e = cfg_get("REKARINA_SSBOLOG"); on = e && *e; from = on ? strtoull(e, NULL, 0) : 0; }
            if (on && __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) == from)
                rt_log("SSBO bind stage %d index %d addr %#llx size %#llx", b->stage, b->index, (unsigned long long)b->addr,
                       (unsigned long long)b->size);
        }
        bind_gen++;
        break;
    }
    case OP_BIND_TEX: {
        const p_bind_handles *b = payload;
        const int q = b->first >= 0 && b->n > 0 && b->n <= 32 && b->first + b->n <= 128 ? bk_row(b->stage) : 2;
        uint64_t was[32];
        if (q < 2) memcpy(was, &ex->tex[b->stage][b->first], sizeof *was * (size_t)b->n);
        bind_handles(b->stage >= 0 && b->stage < 6 ? ex->tex[b->stage] : NULL, 128, b);
#ifdef GAME_NS2
        pool_rebase(ex, b, b->stage >= 0 && b->stage < 6 ? ex->tex[b->stage] : NULL, 128, 1, 1);
#endif
        for (int i = 0; q < 2 && i < b->n; i++)
            if (ex->tex[b->stage][b->first + i] != was[i]) BK.tex[q][(b->first + i) >> 6] &= ~(1ull << ((b->first + i) & 63));
        prefetch_handles(b->stage >= 0 && b->stage < 6 ? ex->tex[b->stage] : NULL, 128, b);
        ex->tex_serial++;
        bind_gen++;
        break;
    }
    case OP_BIND_SAMP: {
        const p_bind_handles *b = payload;
        bind_handles(b->stage >= 0 && b->stage < 6 ? ex->samp[b->stage] : NULL, 128, b);
#ifdef GAME_NS2
        pool_rebase(ex, b, b->stage >= 0 && b->stage < 6 ? ex->samp[b->stage] : NULL, 128, 0, 1);
#endif
        break;
    }
    case OP_BIND_IMG: {
        const p_bind_handles *b = payload;
        bind_handles(b->stage >= 0 && b->stage < 6 ? ex->img[b->stage] : NULL, 32, b);
#ifdef GAME_NS2
        pool_rebase(ex, b, b->stage >= 0 && b->stage < 6 ? ex->img[b->stage] : NULL, 32, 1, 0);
#endif
        ex->tex_serial++;   // the shader memo's handle check (feedback_scan reads only textures: a rescan at most)
        bind_gen++;
        break;
    }
    case OP_UPDATE_UB: op_update_ub(ex, payload); break;
    case OP_DRAW: op_draw(ex, payload); break;
    case OP_DRAW_IDX: op_draw_idx(ex, payload); break;
    case OP_DISPATCH: op_dispatch(ex, payload); break;
    case OP_DRAW_IDX_IND: op_draw_idx_ind(ex, payload); break;
    case OP_DISPATCH_IND: op_dispatch_ind(ex, payload); break;
#ifdef GAME_NS2
    case OP_PUSH_CONST: {
        const p_push_const *b = payload;
        if (b->offset + (uint64_t)b->size <= NVN2_PUSH_SIZE) memcpy(ex->push[b->compute != 0] + b->offset, b->data, b->size);
        if (!b->compute) BK.push = 0;
        bind_gen++;
        break;
    }
    case OP_DRAW_MESH: op_draw_mesh(ex, payload, NULL); break;
    case OP_DRAW_MESH_IND: op_draw_mesh(ex, NULL, payload); break;
#endif
    default: rt_fatal("vk: op %s is not a draw op", nvn_op_name(op));
    }
}

// The last executed list's draws as " <position banks>/<changed banks>:<draws>" (bit n: cn), for REKARINA_MV_CHECK's lines.
const char *vk_mvobj_frame_masks(void) { return fm_last; }
