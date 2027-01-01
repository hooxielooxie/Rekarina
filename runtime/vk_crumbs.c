// GPU breadcrumbs for a lost device (vk.h vk_crumb). VK_AMD_buffer_marker writes a 32-bit code into a buffer from
// the command stream: at TOP_OF_PIPE once the command processor reaches the marker, at BOTTOM_OF_PIPE once every
// command before it has finished. Each crumb writes both, into two words of one host-coherent buffer, so after a
// device loss word 0 names the newest point the GPU reached and word 1 the newest point it had finished: the hang lies
// between them. A code is the crumb kind in the top 4 bits and its number in the low 28. The markers cost two small
// writes per crumb, and crumbs mark submissions, upload batches, ASTC chunks and presents, not draws.
//
// Pass marks (vk.h vk_pass_mark_begin) use words 2 and 3 of the same buffer: the replay marks the start and the end of
// every render pass and dispatch, and a ring of records says what each mark was. The design follows Savage Wind
// Recomp's GPU checkpoints (refs/SavageWindRecomp runtime/nvn/vulkan/exec.c ck_mark and vk_checkpoints_report: a mark
// per pass and dispatch, numbers in a ring of 4096, text only at the device loss); the code is ours.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "host.h"
#include "nvn_api.h"
#include "vk.h"
#include "report.h"
#include "hw_policy.h"

static PFN_vkCmdWriteBufferMarkerAMD write_marker;
static VkBuffer buf;
static VmaAllocation alloc;
static volatile uint32_t *words;   // 0, 1: crumbs; 2, 3: pass marks; 4, 5: draw marks (vk_exec_draw.c); 6, 7: the frame ends' queue's
                                   // crumbs, 8, 9: DLSS's (VK_CRUMB_ON); 10: the entry step's first binds (vk_crumb_binds)

// Pass marks (below)
int vk_pass_marks_on;
static int pm_amd;                          // marks into words 2 and 3
static PFN_vkCmdSetCheckpointNV set_checkpoint;
static void pass_marks_init(VkCtx *c);

static void buffer_init(VkCtx *c) {
    write_marker = (PFN_vkCmdWriteBufferMarkerAMD)vkGetDeviceProcAddr(c->device, "vkCmdWriteBufferMarkerAMD");
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = 48,
                             .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                                  .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT,
                                  .requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT};
    VmaAllocationInfo info;
    if (!write_marker || vmaCreateBuffer(c->vma, &bi, &ai, &buf, &alloc, &info) != VK_SUCCESS) {
        rt_log("vk: GPU breadcrumbs unavailable");
        write_marker = NULL;
        return;
    }
    words = info.pMappedData;
    for (int i = 0; i < 12; i++) words[i] = 0;
    rt_log("vk: GPU breadcrumbs on (VK_AMD_buffer_marker)");
}

void vk_crumbs_init(VkCtx *c) {
    // DEBUG-NOCRUMBS: REKARINA_CRUMBS=0: no breadcrumbs at all (what the per-part crumbs cost the GPU)
    if (c->has_buffer_marker && rt_knob("CRUMBS", "1")) buffer_init(c);
    pass_marks_init(c);
}

void vk_crumbs_release(void) {
    VkCtx *c = vk_ctx();
    if (buf && c) vmaDestroyBuffer(c->vma, buf, alloc);
    buf = VK_NULL_HANDLE, alloc = NULL, words = NULL, write_marker = NULL;
    vk_pass_marks_on = pm_amd = 0, set_checkpoint = NULL;
}

// The entry step's first binds (vk_pipeline.c pipe_warm): a mark after n of them, and the last mark the GPU has reached.
void vk_crumb_binds(VkCommandBuffer cb, uint32_t n) {
    if (write_marker) write_marker(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, buf, 40, n);
}
uint32_t vk_crumb_binds_passed(void) { return words ? words[10] : 0; }

int rec_crumb(VkCommandBuffer cb, int kind, uint64_t n);   // vk_rec.c
static int draw_top_only;   // the draws' marks are written at the top of the pipe only (vk_draw_marks_top_only)

void vk_crumb(VkCommandBuffer cb, int kind, uint64_t n) {
    if (!write_marker || !cb || rec_crumb(cb, kind, n)) return;
    vk_crumb_now(cb, kind, n);
}

void vk_crumb_now(VkCommandBuffer cb, int kind, uint64_t n) {
    if (!write_marker || !cb) return;
    uint32_t code = (uint32_t)kind << 28 | (uint32_t)(n & 0x0fffffff);
    unsigned q = (unsigned)(n >> 60);   // VK_CRUMB_ON
    // a draw's mark has words of its own: the parts' stay readable
    VkDeviceSize at = kind == VK_CRUMB_DRAW ? 16 : q ? 16 + q * 8 : 0;
    write_marker(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, buf, at, code);
    if (kind == VK_CRUMB_DRAW && draw_top_only) return;   // (vk_draw_marks_top_only below)
    write_marker(cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, buf, at + 4, code);
}

static void describe(uint32_t code, char *o, size_t size) {
    static const char *const kinds[] = {"nothing", "the start of a part of submission", "the end of submission",
                                        "the start of upload batch", "the end of upload batch",
                                        "ASTC decode chunk", "the start of present",
                                        "the end of present"};
    unsigned k = code >> 28;
    if (k >= VK_CRUMB_CHUNK && k <= VK_CRUMB_AFTER_STRETCH) {   // DEBUG-PARCRUMB
        char d[200];
        vk_exec_par_describe((code & 0x0fffffff) >> 4, d, sizeof d);
        snprintf(o, size, "%s %u of draw stretch %u (%s)", k == VK_CRUMB_CHUNK ? "the start of chunk" : k == VK_CRUMB_CHUNK_END ?
                 "the end of chunk" : "the replay thread's command buffer after chunk count", code & 15, (code & 0x0fffffff) >> 4, d);
        return;
    }
    static const char *const copies[] = {"the start of an alias copy from the texture at page", "the end of an alias copy from the texture at page",
                                         "the start of mesh draw count copies, batch", "the end of mesh draw count copies, batch"};
    if (k == VK_CRUMB_DRAW) {   // DEBUG-DRAWCRUMB
        void vk_exec_draw_crumb_describe(uint32_t n, char *o, size_t size);
        vk_exec_draw_crumb_describe(code & 0x0fffffff, o, size);
        return;
    }
    if (k >= VK_CRUMB_ALIAS && k <= VK_CRUMB_MESHCNT_END) {   // DEBUG-COPYCRUMB
        snprintf(o, size, "%s %#x", copies[k - VK_CRUMB_ALIAS], code & 0x0fffffff);
        return;
    }
    if (!code) snprintf(o, size, "nothing yet");
    else if (k < sizeof kinds / sizeof *kinds) snprintf(o, size, "%s %u", kinds[k], code & 0x0fffffff);
    else snprintf(o, size, "unknown code %#x", code);
}

// DEBUG-LIVECHECK: how far the GPU is by its breadcrumbs: the submission (low 28 bits of its value) of the newest
// command whose end-of-pipe marker ran, and whether that command was the submission's last (its end crumb). 0: the
// newest marker is not one that names a submission (an upload batch, a present), or there are no breadcrumbs.
int vk_crumbs_progress(uint32_t *sub, int *ended, uint32_t *raw) {
    if (!words) return 0;
    uint32_t code = words[1], k = code >> 28, n = code & 0x0fffffff;
    *raw = code;
    if (k == VK_CRUMB_SUBMIT_END) { *sub = n, *ended = 1; return 1; }
    if (k == VK_CRUMB_SUBMIT) { *sub = n, *ended = 0; return 1; }
    if (k == VK_CRUMB_DRAW) {
        uint64_t vk_exec_draw_crumb_fence(uint32_t n);
        uint64_t f = vk_exec_draw_crumb_fence(n);
        if (!f) return 0;
        *sub = (uint32_t)(f & 0x0fffffff), *ended = 0;
        return 1;
    }
    return 0;
}

void vk_crumbs_report(void) {
#ifdef GAME_NS2
    void vk_exec_mesh_args_report(void);   // vk_exec_draw.c
    vk_exec_mesh_args_report();
#endif
    if (!words) return;
    char reached[1100], finished[1100];
    describe(words[0], reached, sizeof reached);
    describe(words[1], finished, sizeof finished);
    rt_log("vk: GPU breadcrumbs: the GPU last reached %s", reached);
    rt_log("vk: GPU breadcrumbs: everything before %s had finished", finished);
    for (int q = 1; q < 3; q++) {   // (VK_CRUMB_ON)
        if (!words[4 + 2 * q]) continue;
        describe(words[4 + 2 * q], reached, sizeof reached);
        describe(words[5 + 2 * q], finished, sizeof finished);
        rt_log("vk: GPU breadcrumbs: beside that graphics queue, %s last reached %s; everything before %s had finished there",
               q == 1 ? "the queue of the frames' ends" : "DLSS's compute queue", reached, finished);
    }
    void vk_exec_draw_marks_report(uint32_t reached, uint32_t finished);   // vk_exec_draw.c
    vk_exec_draw_marks_report(words[4] & 0x0fffffff, words[5] & 0x0fffffff);
}

// The draw marks' default (vk_exec_draw.c draw_marks_on): the run after a lost graphics device, where the buffer marks
// exist, on AMD. There the end-of-pipe write is an event the hardware signals as work retires, with no wait, and a
// lost device on AMD's drivers reports no fault address ("No fault detected": a hang, not a bad read), so the marks
// are the only way to name the draw. Off AMD the marks are never on by themselves: the end-of-pipe write waits for
// the GPU to drain there (the pass marks' tenth of a frame, pass_marks_init below), and the top-of-pipe mark alone
// (REKARINA_DRAW_CRUMBS=top, vk_draw_marks_default_top) still took 4 to 8 % of the frame rate on an RTX 5070 at 1440p
// (86.9 / 91.2 fps against 94.0 / 94.8, 2026-11-25), which a player's run does not pay unasked: a player with such a
// loss is asked to set the switch for a run.
static int marks_after_loss(void);
int vk_draw_marks_default(void) { return write_marker && words && hw_pol.amd && marks_after_loss(); }
int vk_draw_marks_default_top(void) { return !hw_pol.amd; }
void vk_draw_marks_top_only(int on) { draw_top_only = on; }
int vk_draw_marks_is_top_only(void) { return draw_top_only; }
int vk_draw_marks_possible(void) { return write_marker && words; }
int vk_draw_marks_read(uint32_t *reached, uint32_t *finished) {   // DEBUG-DRAWMARKSTEST: the words as they stand
    if (!words) return 0;
    *reached = words[4] & 0x0fffffff, *finished = words[5] & 0x0fffffff;
    return 1;
}

// ---- pass marks

// Cost per pass or dispatch: about twenty stores into the ring and two commands, one at the start and one at the end,
// each a marker write or a checkpoint. Per draw nothing, except that the branch of vk_exec_draw.c prepare_draw that
// records changed pipeline state also notes the shaders of a pass's first draw. A full barrier already precedes every
// pass and dispatch (vk_exec.c vk_exec_pass_begin, vk_exec_draw.c op_dispatch), so the end-of-pipe write adds no wait.
static VkPassMark ring[VK_PASS_MARKS];
static uint32_t seq;                        // marks made; the replay thread and chunk threads take ids atomically

// REKARINA_PASS_CRUMBS: unset, buffer marks where VK_AMD_buffer_marker exists; 1, also NVIDIA checkpoints; nv, NVIDIA
// checkpoints alone; 0, neither. A buffer mark at the end of a pass waits for the GPU to finish what came before it, so
// the marks also take the overlap of passes away: a forest GPU hang on the dev PC (one in four 8-minute tours without
// marks, 2026-12-05) never came in nine tours with them. NVIDIA's checkpoints are the driver's own and keep the overlap.
// After a run whose graphics device was lost (report.c report_recent_run_lost_device: logs/rekarina.1.log to .3.log at
// this start, the three runs before this one), a player's run (one that writes logs/rekarina.log) marks its passes as
// REKARINA_PASS_CRUMBS=1 would, unless the setting says otherwise: the logs that two players sent of such losses said
// only which submission's part the GPU was in (2026-11-19), and the marks cost about a tenth of the GPU's frame, so not
// every run pays for them. Three runs and not one: a player's losses come with clean runs between them, and with the
// run right after a loss alone the next loss came without its marks (an RX 6800's four losses, 2026-11-26).
static int lost_runs_ago;   // marks_after_loss: which run before this one lost the device (1 the previous one)
static int marks_after_loss(void) {
    static int on = -1;
    if (on < 0) {
        const char *e = cfg_get("REKARINA_PASS_CRUMBS");
        lost_runs_ago = (!e || !*e) && rt_log_path() ? report_recent_run_lost_device(3) : 0;
        on = lost_runs_ago > 0;
    }
    return on;
}

int vk_pass_marks_want_nv(void) {
    const char *e = cfg_get("REKARINA_PASS_CRUMBS");
    return (e && *e && strcmp(e, "0") != 0) || marks_after_loss();
}

static void pass_marks_init(VkCtx *c) {
    const char *e = cfg_get("REKARINA_PASS_CRUMBS");
    // The pass timing (REKARINA_GPU_PASSTIME) needs the marks and wins over the menu's Off (pass_crumbs = 0): a player
    // asked for the timing in rekarina.ini and got no line of it, the menu row set to Off long before (2.0.11-rc.34).
    int off = e && !strcmp(e, "0") && !cfg_get("REKARINA_GPU_PASSTIME"), asked_off = off;
#ifdef GAME_OOT
    // OoT: off unless asked for (REKARINA_PASS_CRUMBS=1, or =amd for the buffer marks alone). A frame of forest
    // village has ~295 passes and dispatches, each marked at its start and at its end, and a mark at the end of the
    // pipe makes the GPU finish what is in flight before it goes on: with the marks the native 2560x1440 scene took
    // 13.5 ms of GPU time a frame, without them 12.2 (68 against 75 fps, standing camera, RTX 5070).
    if ((!e || !*e) && !cfg_get("REKARINA_GPU_PASSTIME") && !marks_after_loss()) off = 1;   // the pass timing needs the marks
#endif
    if (marks_after_loss())
        rt_log("vk: %s lost the graphics device: this one marks its passes for the report",
               lost_runs_ago == 1 ? "the last run" : lost_runs_ago == 2 ? "the run before the last" : "a run three starts ago");
    set_checkpoint = c->has_nv_checkpoints
                         ? (PFN_vkCmdSetCheckpointNV)vkGetDeviceProcAddr(c->device, "vkCmdSetCheckpointNV") : NULL;
    pm_amd = !off && write_marker && words && !(e && !strcmp(e, "nv"));
    vk_pass_marks_on = pm_amd || set_checkpoint;
    if (vk_pass_marks_on)
        rt_log("vk: pass marks on (%s%s%s; REKARINA_PASS_CRUMBS=0 turns them off%s)", pm_amd ? "VK_AMD_buffer_marker" : "",
               pm_amd && set_checkpoint ? " and " : "", set_checkpoint ? "VK_NV_device_diagnostic_checkpoints" : "",
               set_checkpoint ? "" : ", =1 adds NVIDIA checkpoints where the driver has them");
    else
        rt_log("vk: pass marks off (%s)",
               asked_off ? "REKARINA_PASS_CRUMBS=0"
               : off ? "the default: REKARINA_PASS_CRUMBS=1 turns them on, and the run after a lost graphics device has them"
                     : "no VK_AMD_buffer_marker; REKARINA_PASS_CRUMBS=1 asks for NVIDIA checkpoints");
}

static void describe_mark(uint32_t id, char *o, size_t size);

// ---- GPU time per pass (REKARINA_GPU_PASSTIME=<frame>): every pass and dispatch mark of frames <frame> and <frame> + 1
// also writes a timestamp at its start (top of pipe) and end (bottom of pipe); at frame <frame> + 8 the times are read
// and the 40 longest logged with what each mark was. A diagnostic: it adds two timestamp writes per pass.
// The game may also ask for one profile (vk_passtime_request: the benchmark, at each place before it counts): where the
// pass marks are off, marks are then made for the profiled frames alone (pt_window), with nothing but their
// timestamps, so the frames around them keep their speed.
#define PT_N 4096                            // marks profiled at most (two queries each)
static struct {
    int state;                               // 0 not decided, 1 waiting, 2 recording, 3 recorded, -1 off or done
    uint64_t frame;
    uint64_t every;                          // REKARINA_GPU_PASSTIME=every:<frames>: frames between profiles (0: once)
    VkQueryPool pool;
    uint32_t id0, id1;                       // marks [id0, id1) were profiled
    char label[64];                          // what asked for this profile ("" for REKARINA_GPU_PASSTIME)
} PT;
static int pt_asked;                         // a request (vk_passtime_request) the replay thread has not taken
static char pt_asked_label[64];
static int pt_window;                        // marks are made for an asked profile while the pass marks are off
static int64_t pt_last_us = -1;              // the last profile's GPU time in passes and dispatches a frame, us

static uint64_t pt_frame(void) { return __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED); }

int vk_passtime_active(void) { return __atomic_load_n(&PT.state, __ATOMIC_RELAXED) == 2; }

// The marks' union on the GPU's clock, and their time by kind. The shape's gaps add up each mark's start after the end of
// the one recorded before it, but chunks are recorded by several threads in an order of their own, so in record order
// they overlap and the gaps can pass the span (a Steam Deck's Market, 2.0.11-rc.17: 46 ms of gaps in a 57 ms span).
// Here the intervals are sorted by start and merged: what lies in the span outside every mark is the GPU's time in
// barriers, clears, copies and query copies, its idle waits for the next submission, and our own passes that carry no
// mark (the upscaler, the presentation). By kind each mark counts whole, so kernels inside a chunk count in both.
static int pt_cmp_begin(const void *a, const void *b) {
    const uint64_t *x = a, *y = b;
    return x[0] < y[0] ? -1 : x[0] > y[0];
}
// The longest stretches outside every mark go by name, with the marks before and behind them: at the edge of a submission the
// GPU waited for the next one, inside one it is barriers and work without a mark.
static void pt_cover(VkCtx *c, uint32_t n, double per, uint64_t first, uint64_t last) {
    uint64_t (*iv)[3] = calloc(n ? n : 1, sizeof *iv);   // begin, end, the mark
    enum { GAPS = 12 };
    struct { uint64_t t; uint32_t before, behind; } gap[GAPS] = {0};
    double edge_ms = 0, in_ms = 0;
    uint32_t edge_n = 0, in_n = 0, end_id = 0;
    if (!iv) return;
    double kind_ms[VK_MARK_EMU + 1] = {0};
    uint32_t kind_n[VK_MARK_EMU + 1] = {0}, k = 0, emu_draws = 0, emu_in_chunks = 0;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t id = PT.id0 + i, q = (id % PT_N) * 2;
        uint64_t r[4] = {0};
        if (vkGetQueryPoolResults(c->device, PT.pool, q, 2, sizeof r, r, 2 * sizeof r[0],
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) < 0 || !r[1] || !r[3] ||
            r[2] < r[0])
            continue;
        iv[k][0] = r[0], iv[k][1] = r[2], iv[k][2] = id, k++;
        const VkPassMark *m = vk_pass_mark_record(id);
        int kd = m && m->kind <= VK_MARK_EMU ? m->kind : 0;
        kind_ms[kd] += (double)(r[2] - r[0]) * per, kind_n[kd]++;
        if (kd == VK_MARK_EMU) emu_draws += m->step, emu_in_chunks += m->chunk;
    }
    qsort(iv, k, sizeof *iv, pt_cmp_begin);
    uint64_t covered = 0, s = 0, e = 0;
    for (uint32_t i = 0; i < k; i++) {
        if (i && iv[i][0] <= e) {
            if (iv[i][1] > e) e = iv[i][1], end_id = (uint32_t)iv[i][2];
            continue;
        }
        covered += e - s;   // the run before (none before the first)
        if (i) {
            const uint64_t t = iv[i][0] - e;
            const VkPassMark *a = vk_pass_mark_record(end_id), *b = vk_pass_mark_record((uint32_t)iv[i][2]);
            if (a && b && a->fence != b->fence) edge_ms += (double)t * per, edge_n++;
            else in_ms += (double)t * per, in_n++;
            uint32_t at = 0;
            while (at < GAPS && gap[at].t >= t) at++;
            if (at < GAPS) {
                memmove(gap + at + 1, gap + at, (GAPS - 1 - at) * sizeof *gap);
                gap[at].t = t, gap[at].before = end_id, gap[at].behind = (uint32_t)iv[i][2];
            }
        }
        s = iv[i][0], e = iv[i][1], end_id = (uint32_t)iv[i][2];
    }
    covered += e - s;
    double span = first && last > first ? (double)(last - first) * per : 0.0, cov = (double)covered * per;
    rt_log("GPU_PASSTIME cover: the marks cover %.2f ms of the %.2f ms span, %.2f ms outside any mark (barriers, clears, "
           "copies, idle between submissions, our own passes); by kind: passes %.2f ms (%u), chunks %.2f ms (%u), dispatches "
           "%.2f ms (%u), emulated mesh kernels %.2f ms (%u marks of %u draws, %u inside chunks), copies and write-back "
           "%.2f ms (%u)", cov, span, span > cov ? span - cov : 0.0, kind_ms[VK_MARK_PASS], kind_n[VK_MARK_PASS],
           kind_ms[VK_MARK_CHUNK], kind_n[VK_MARK_CHUNK], kind_ms[VK_MARK_DISPATCH], kind_n[VK_MARK_DISPATCH],
           kind_ms[VK_MARK_EMU], kind_n[VK_MARK_EMU], emu_draws, emu_in_chunks,
           kind_ms[VK_MARK_PROLOGUE] + kind_ms[VK_MARK_WRITEBACK] + kind_ms[VK_MARK_MERGE] + kind_ms[VK_MARK_WBCOPY],
           kind_n[VK_MARK_PROLOGUE] + kind_n[VK_MARK_WRITEBACK] + kind_n[VK_MARK_MERGE] + kind_n[VK_MARK_WBCOPY]);
    rt_log("GPU_PASSTIME outside: %.2f ms between two submissions (%u stretches), %.2f ms inside one (%u)", edge_ms, edge_n, in_ms, in_n);
    for (uint32_t i = 0; i < GAPS && gap[i].t; i++) {
        char a[256], b[256];
        describe_mark(gap[i].before, a, sizeof a), describe_mark(gap[i].behind, b, sizeof b);
        rt_log("GPU_PASSTIME outside %.3f ms  behind %.110s  |  before %.110s", (double)gap[i].t * per, a, b);
    }
    free(iv);
}

static void pt_report(void) {
    VkCtx *c = vk_ctx();
    uint32_t n = PT.id1 - PT.id0;
    if (n > PT_N) n = PT_N;
    uint64_t *v = calloc((size_t)n * 4, sizeof *v);
    struct { double ms; uint32_t id; uint64_t t0, t1; } *t = calloc(n ? n : 1, sizeof *t);
    if (!v || !t) return;
    double sum = 0, per = c->props.limits.timestampPeriod / 1e6;
    uint32_t k = 0;
    // Also the shape of the frame: marks by duration and the GPU time between one mark's end and the next one's
    // start (barriers, copies, clears and query copies outside any mark), in record order.
    uint64_t prev_end = 0, first = 0, last = 0;
    double gaps = 0, bucket_ms[4] = {0};
    uint32_t bucket_n[4] = {0};
    for (uint32_t i = 0; i < n; i++) {
        uint32_t id = PT.id0 + i, q = (id % PT_N) * 2;
        uint64_t r[4] = {0};
        if (vkGetQueryPoolResults(c->device, PT.pool, q, 2, sizeof r, r, 2 * sizeof r[0],
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) < 0 || !r[1] || !r[3])
            continue;
        double ms = (double)(r[2] - r[0]) * per;
        t[k].ms = ms, t[k].id = id, t[k].t0 = r[0], t[k].t1 = r[2], k++;
        // an emulated draw's kernels (VK_MARK_EMU) are in the longest list and pt_cover; the sum and the shape stay
        // passes and dispatches as before (the benchmark's GPU time a frame), the kernels mostly inside chunks besides
        const VkPassMark *pm = vk_pass_mark_record(id);
        if (pm && pm->kind == VK_MARK_EMU) continue;
        sum += ms;
        if (prev_end && r[0] > prev_end) gaps += (double)(r[0] - prev_end) * per;
        if (!first || r[0] < first) first = r[0];
        if (r[2] > last) last = r[2];
        prev_end = r[2];
        int b = ms < 0.02 ? 0 : ms < 0.1 ? 1 : ms < 0.5 ? 2 : 3;
        bucket_n[b]++, bucket_ms[b] += ms;
    }
    rt_log("GPU_PASSTIME shape: span %.2f ms, gaps between marks %.2f ms; marks under 20 us %u (%.2f ms), 20-100 us %u "
           "(%.2f ms), 0.1-0.5 ms %u (%.2f ms), over 0.5 ms %u (%.2f ms)", first && last > first ? (last - first) * per : 0.0,
           gaps, bucket_n[0], bucket_ms[0], bucket_n[1], bucket_ms[1], bucket_n[2], bucket_ms[2], bucket_n[3], bucket_ms[3]);
    pt_cover(c, n, per, first, last);
    if (cfg_env("REKARINA_GPU_PASSTIME_ALL"))   // DEBUG: every mark of the two frames in record order, with its start
        for (uint32_t i = 0; i < k; i++) {         // after the span's first and the GPU time since the mark before it ended
            char d[256];
            describe_mark(t[i].id, d, sizeof d);
            double at = first && t[i].t0 >= first ? (double)(t[i].t0 - first) * per : -1.0;
            double gap = i && t[i - 1].t1 ? ((double)t[i].t0 - (double)t[i - 1].t1) * per : 0.0;
            rt_log("GPU_PT_SEQ %4u %6.3f ms at %7.3f gap %7.3f  %s", i, t[i].ms, at, gap, d);
        }
    for (uint32_t i = 1; i < k; i++)   // longest first
        for (uint32_t j = i; j > 0 && t[j].ms > t[j - 1].ms; j--) {
            typeof(*t) x = t[j]; t[j] = t[j - 1]; t[j - 1] = x;
        }
    __atomic_store_n(&pt_last_us, k ? (int64_t)(sum * 500.0) : -1, __ATOMIC_RELEASE);
    rt_log("GPU_PASSTIME frames %llu-%llu%s%s: %u marks timed, %.2f ms in passes and dispatches (two frames)",
           (unsigned long long)PT.frame, (unsigned long long)PT.frame + 1, PT.label[0] ? ", " : "", PT.label, k, sum);
    for (uint32_t i = 0; i < k && i < 40; i++) {
        char d[256];
        describe_mark(t[i].id, d, sizeof d);
        rt_log("GPU_PASSTIME %6.3f ms  %s", t[i].ms, d);
    }
    free(v), free(t);
}

// The mark's timestamp, when its frame is profiled. Recorder thread (vk_pass_mark_cmd).
static void pt_cmd(VkCommandBuffer cb, uint32_t id, int end) {
    if (PT.state != 2 && PT.state != 3) return;
    if (id < PT.id0 || (PT.state == 3 && id >= PT.id1) || id - PT.id0 >= PT_N) return;
    // The real command: this runs where the recorder (vk_rec.c) plays its packets into cb, and vk_rec.h routes
    // vkCmdWriteTimestamp to a new packet (written into the stream being played, it broke it: unknown packet).
#undef vkCmdWriteTimestamp
    static int drained = -1;   // DEBUG-PTDRAIN: REKARINA_PASSTIME_DRAINED=1: a mark starts once the work before it is done
    if (drained < 0) drained = cfg_get("REKARINA_PASSTIME_DRAINED") != NULL;
    {   // DEBUG-PTBAR: REKARINA_PASSTIME_BARRIER=1: a full barrier before each stamp of a dispatch or copy mark, so a mark's time is its own work
        static int bar = -1;
        if (bar < 0) bar = cfg_env("REKARINA_PASSTIME_BARRIER") != NULL;
        const VkPassMark *pm = bar ? vk_pass_mark_record(id) : NULL;
        if (pm && pm->kind == VK_MARK_DISPATCH) {
#undef vkCmdPipelineBarrier2
            VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                   .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT, .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                   .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT};
            VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
            vkCmdPipelineBarrier2(cb, &di);
        }
    }
    vkCmdWriteTimestamp(cb, end || drained ? VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, PT.pool,
                        (id % PT_N) * 2 + (end != 0));
}

// The profile's state at a new mark id. Replay thread (vk_pass_mark_begin).
static int pt_pool(void) {   // the query pool, made once; its queries reset (host reset)
    VkCtx *c = vk_ctx();
    if (!PT.pool) {
        VkQueryPoolCreateInfo qi = {.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, .queryType = VK_QUERY_TYPE_TIMESTAMP,
                                    .queryCount = PT_N * 2};
        if (vkCreateQueryPool(c->device, &qi, NULL, &PT.pool) != VK_SUCCESS) return PT.pool = VK_NULL_HANDLE, 0;
    }
    vkResetQueryPool(c->device, PT.pool, 0, PT_N * 2);
    return 1;
}

static void pt_mark(uint32_t id) {
    if (!PT.state) {
        const char *e = cfg_get("REKARINA_GPU_PASSTIME");
        PT.state = -1;
        if (e && *e) {
            // every:<frames>: two frames profiled again and again, that many frames apart, the first that many frames
            // from now: a player standing anywhere sends the times without knowing a frame number (a Radeon's field,
            // 2026-12-03)
            if (!strncmp(e, "every:", 6)) {
                PT.every = strtoull(e + 6, NULL, 0);
                if (PT.every < 120) PT.every = 120;
                PT.frame = pt_frame() + PT.every;
            } else {
                PT.frame = strtoull(e, NULL, 0);
            }
            if (pt_pool()) PT.state = 1;
        }
    }
    // An asked profile starts with the next frame, unless one is being recorded (it then waits for the next ask)
    if (__atomic_load_n(&pt_asked, __ATOMIC_ACQUIRE) && PT.state != 2 && PT.state != 3) {
        __atomic_store_n(&pt_asked, 0, __ATOMIC_RELAXED);
        if (pt_pool()) {
            memcpy(PT.label, pt_asked_label, sizeof PT.label);
            PT.frame = pt_frame() + 1, PT.state = 1;
            pt_window = !vk_pass_marks_on;
        }
    }
    if (PT.state < 0) return;
    uint64_t f = pt_frame();
    if (PT.state == 1 && f >= PT.frame) PT.state = 2, PT.id0 = id;
    else if (PT.state == 2 && f >= PT.frame + 2) PT.state = 3, PT.id1 = id;
    else if (PT.state == 3 && f >= PT.frame + 8) {
        pt_report();
        PT.state = -1, PT.label[0] = 0, pt_window = 0;
        if (PT.every) {   // the next round: the pool's queries reset (host reset, as at its creation)
            vkResetQueryPool(vk_ctx()->device, PT.pool, 0, PT_N * 2);
            PT.frame = f + PT.every, PT.state = 1;
        }
    }
}

// One profile of the next two frames, logged as GPU_PASSTIME lines with <label>; vk_passtime_last_ms gives its GPU time
// a frame once it is read (8 frames later). Any thread; a request while a profile is recorded waits for it to end.
void vk_passtime_request(const char *label) {
    snprintf(pt_asked_label, sizeof pt_asked_label, "%s", label ? label : "");
    __atomic_store_n(&pt_last_us, -1, __ATOMIC_RELAXED);
    __atomic_store_n(&pt_asked, 1, __ATOMIC_RELEASE);
}
double vk_passtime_last_ms(void) {
    int64_t us = __atomic_load_n(&pt_last_us, __ATOMIC_ACQUIRE);
    return us < 0 ? -1.0 : us / 1000.0;
}

void vk_pass_mark_cmd(VkCommandBuffer cb, uint32_t id, int end) {
    if (pm_amd)
        write_marker(cb, end ? VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, buf,
                     end ? 12 : 8, id);
    if (set_checkpoint) set_checkpoint(cb, (const void *)(uintptr_t)((uint64_t)id << 1 | (end != 0)));
    pt_cmd(cb, id, end);
}

VkPassMark *vk_pass_mark_begin(VkCommandBuffer cb, int kind, uint64_t fence) {
    if (!cb || (!vk_pass_marks_on && !pt_window && !__atomic_load_n(&pt_asked, __ATOMIC_RELAXED))) return NULL;
    uint32_t id = __atomic_add_fetch(&seq, 1, __ATOMIC_RELAXED);
    if (!id) id = __atomic_add_fetch(&seq, 1, __ATOMIC_RELAXED);   // 0 means no mark
    // the pass timing's state belongs to the replay thread (an emulated draw's kernels are made in chunks too, and only
    // while a profile records)
    if (kind != VK_MARK_CHUNK && kind != VK_MARK_EMU && kind != VK_MARK_UPSCALE) pt_mark(id);
    VkPassMark *m = &ring[id & (VK_PASS_MARKS - 1)];
    m->id = id, m->kind = (uint8_t)kind, m->fence = fence, m->draws = UINT32_MAX, m->step = 0;
    m->chunk = m->nchunks = 0, m->mesh_draws = m->cond_draws = m->stretch_draws = 0;
    rec_pass_mark(cb, id, 0);
    return m;
}

// vk_pass_mark_begin would make a mark now.
int vk_pass_marks_wanted(void) { return vk_pass_marks_on || pt_window || __atomic_load_n(&pt_asked, __ATOMIC_RELAXED); }

void vk_pass_mark_end(VkCommandBuffer cb, const VkPassMark *m) {
    if (m && cb) rec_pass_mark(cb, m->id, 1);
}

int vk_pass_marks_read(uint32_t *started, uint32_t *finished) {
    if (!pm_amd) return 0;
    *started = words[2], *finished = words[3];
    return 1;
}

const VkPassMark *vk_pass_mark_record(uint32_t id) {
    const VkPassMark *m = &ring[id & (VK_PASS_MARKS - 1)];
    return id && m->id == id ? m : NULL;
}

// The first 8 bytes of the shader's input id (gfx_shader.c), the start of its stored input's name <cache>/in/<id>.in.
static unsigned long long shader_id(const GfxShader *s) {
    if (!s) return 0;
    const uint8_t *iid = gfx_shader_input_id(s);
    unsigned long long v = 0;
    for (int i = 0; i < 8; i++) v = v << 8 | iid[i];
    {   // DEBUG-SHDUMP: REKARINA_SHDUMP_ID=<hex>,<hex>...: this shader's SPIR-V goes to REKARINA_SHDUMP_DIR/<id>.spv once
        const char *e = cfg_env("REKARINA_SHDUMP_ID");
        char hex[17]; snprintf(hex, sizeof hex, "%016llx", v);
        static unsigned long long done[64]; static int nd; int seen = 0;
        for (int i = 0; i < nd; i++) seen |= done[i] == v;
        if (e && strstr(e, hex) && !seen && nd < 64) {
            uint64_t words = 0; const uint32_t *w = gfx_shader_spirv(s, &words); char path[600];
            snprintf(path, sizeof path, "%s/%s.spv", cfg_env("REKARINA_SHDUMP_DIR") ? cfg_env("REKARINA_SHDUMP_DIR") : ".", hex);
            FILE *f = fopen(path, "wb"); if (f && w) fwrite(w, 4, (size_t)words, f); if (f) fclose(f);
            done[nd++] = v;
        }
    }
    return v;
}

static void describe_mark(uint32_t id, char *o, size_t size) {
    const VkPassMark *m = vk_pass_mark_record(id);
    if (!id) {
        snprintf(o, size, "nothing yet");
        return;
    }
    if (!m) {
        snprintf(o, size, "no record (a later mark took its slot)");
        return;
    }
    if (m->kind == VK_MARK_PROLOGUE && m->step >= 1 && m->step <= 3) {   // DEBUG-PROPARTS (vk_memory.c pro_part_begin)
        static const char *const p[] = {"copies from guest memory (pools a shader writes)", "uploads", "snapshot copies"};
        snprintf(o, size, "mirror prologue part: %s, %u copies, %u KiB", p[m->step - 1], m->w, m->h);
        return;
    }
    if (m->kind >= VK_MARK_PROLOGUE && m->kind <= VK_MARK_WBCOPY) {
        static const char *const k[] = {"mirror prologue", "write-back and merges", "merge dispatches", "write-back copies"};
        snprintf(o, size, "%s of submission %llu", k[m->kind - VK_MARK_PROLOGUE], (unsigned long long)m->fence);
        return;
    }
    if (m->kind == VK_MARK_DISPATCH) {
        snprintf(o, size, "dispatch %u of submission %llu: %ux%ux%u groups%s, cs %016llx", m->step,
                 (unsigned long long)m->fence, m->w, m->h, m->d, m->w ? "" : " (indirect)", shader_id(m->first[0]));
        return;
    }
    if (m->kind == VK_MARK_UPSCALE) {
        const char *vk_fsr3own_pass_name(int p);
        snprintf(o, size, "FSR 3.1 pass %s (submission %llu): %ux%u groups", vk_fsr3own_pass_name((int)m->step),
                 (unsigned long long)m->fence, m->w, m->h);
        return;
    }
    if (m->kind == VK_MARK_EMU) {   // first[0]: the first draw's mesh kernel, first[1] its task kernel (NULL: none)
        snprintf(o, size, "emulated mesh kernels of %u draw%s%s of submission %llu: first mesh %016llx task %016llx%s",
                 m->step, m->step == 1 ? "" : "s", m->w ? " (a batch)" : "", (unsigned long long)m->fence,
                 shader_id(m->first[0]), shader_id(m->first[1]), m->chunk ? ", inside a chunk" : "");
        return;
    }
    size_t n;
    if (m->kind == VK_MARK_CHUNK)
        n = (size_t)snprintf(o, size, "chunk %u of up to %u of the draw stretch after pass %u of submission %llu: %ux%u, %u layer%s, colour formats",
                             m->chunk + 1u, m->nchunks, m->step, (unsigned long long)m->fence, m->w, m->h, m->d, m->d == 1 ? "" : "s");
    else
        n = (size_t)snprintf(o, size, "pass %u of submission %llu: %ux%u, %u layer%s, colour formats", m->step,
                             (unsigned long long)m->fence, m->w, m->h, m->d, m->d == 1 ? "" : "s");
    for (int i = 0; i < m->ncolor && i < 8 && n < size; i++)
        n += (size_t)snprintf(o + n, size - n, "%s%d", i ? "," : " ", (int)m->color[i]);
    if (!m->ncolor && n < size) n += (size_t)snprintf(o + n, size - n, " none");
    if (n < size) n += (size_t)snprintf(o + n, size - n, ", depth format %d", (int)m->depth);
    if (n >= size) return;
    if (m->draws == UINT32_MAX)
        n += (size_t)snprintf(o + n, size - n, ", still recording; first draw vs %016llx fs %016llx", shader_id(m->first[0]),
                              shader_id(m->first[1]));
    else if (!m->draws)
        n += (size_t)snprintf(o + n, size - n, ", no draws");
    else
        n += (size_t)snprintf(o + n, size - n, ", %u draws; first vs %016llx fs %016llx, last vs %016llx fs %016llx", m->draws,
                              shader_id(m->first[0]), shader_id(m->first[1]), shader_id(m->last[0]), shader_id(m->last[1]));
    if (n >= size) return;
    if (m->kind == VK_MARK_CHUNK && m->draws != UINT32_MAX)
        snprintf(o + n, size - n, " (%u through mesh shaders, %u under a GPU render condition)", m->mesh_draws, m->cond_draws);
    else if (m->kind == VK_MARK_PASS && m->nchunks)
        snprintf(o + n, size - n, "; a draw stretch of %u draws in up to %u chunks follows it (the chunks have marks of their own)",
                 m->stretch_draws, m->nchunks);
}

void vk_pass_mark_text(uint32_t id, char *o, size_t size) { describe_mark(id, o, size); }

VkMarkImage vk_pass_mark_image(const void *tex_image) {
    const VkTexImage *t = tex_image;
    if (!t) return (VkMarkImage){0};
    return (VkMarkImage){.addr = t->addr, .w = t->width, .h = t->height, .levels = t->levels, .layers = t->layers,
                         .serial = t->serial, .format = t->format,
                         .flags = (uint8_t)(VK_MARK_IMG_SET | (t->bound ? VK_MARK_IMG_BOUND : 0) |
                                            (t->mirrored ? VK_MARK_IMG_MIRRORED : 0) | (t->gpu_owned ? VK_MARK_IMG_GPU_OWNED : 0) |
                                            (t->usage & VK_IMAGE_USAGE_STORAGE_BIT ? VK_MARK_IMG_STORAGE : 0))};
}

static size_t mark_image_text(const VkMarkImage *i, char *o, size_t size) {
    int n = snprintf(o, size, "%ux%u format %d, %u level%s, %u layer%s, storage %#llx, %s%s%s%s, image number %u",
                     i->w, i->h, (int)i->format, i->levels, i->levels == 1 ? "" : "s", i->layers, i->layers == 1 ? "" : "s",
                     (unsigned long long)i->addr, i->flags & VK_MARK_IMG_BOUND ? "in the game's pool memory" : "memory of its own",
                     i->flags & VK_MARK_IMG_MIRRORED ? ", CPU-written" : "", i->flags & VK_MARK_IMG_GPU_OWNED ? ", GPU-written" : "",
                     i->flags & VK_MARK_IMG_STORAGE ? ", storage usage" : "", (unsigned)i->serial);
    return n < 0 ? 0 : (size_t)n < size ? (size_t)n : size - 1;
}

void vk_pass_mark_detail(uint32_t id, char *o, size_t size) {
    const VkPassMark *m = vk_pass_mark_record(id);
    o[0] = 0;
    if (!m || (m->kind != VK_MARK_PASS && m->kind != VK_MARK_CHUNK) || !(m->tgt.flags & VK_MARK_IMG_SET)) return;
    uint32_t vk_texture_image_serial_now(void);
    size_t n = (size_t)snprintf(o, size, "vk:   mark %u renders into ", (unsigned)id);
    if (n < size) n += mark_image_text(&m->tgt, o + n, size - n);
    if (n < size) n += (size_t)snprintf(o + n, size - n, " (%u images made so far)", (unsigned)vk_texture_image_serial_now());
    if (!m->count) return;
    if (n < size) n += (size_t)snprintf(o + n, size - n, "; its first draw, %d elements, samples", (int)m->count);
    int k = 0;
    for (int i = 0; i < 3 && n < size; i++) {
        if (!(m->tex[i].flags & VK_MARK_IMG_SET)) continue;
        n += (size_t)snprintf(o + n, size - n, "%s", k++ ? "; and " : " ");
        if (n < size) n += mark_image_text(&m->tex[i], o + n, size - n);
    }
    if (!k && n < size) snprintf(o + n, size - n, " no texture at a bound slot that could be read without the lock");
}

void vk_pass_marks_format(const char *source, uint32_t started, uint32_t finished, char *o, size_t size) {
    char a[640], b[640];
    describe_mark(started, a, sizeof a);
    describe_mark(finished, b, sizeof b);
    snprintf(o, size,
             "vk: pass marks (%s, %u made): the GPU last started mark %u and last finished mark %u\n"
             "vk:   last started %u: %s\n"
             "vk:   last finished %u: %s",
             source, (unsigned)seq, (unsigned)started, (unsigned)finished, (unsigned)started, a, (unsigned)finished, b);
}

static void log_lines(char *t) {
    for (char *line = t, *nl; line && *line; line = nl ? nl + 1 : NULL) {
        nl = strchr(line, '\n');
        if (nl) *nl = 0;
        rt_log("%s", line);
    }
}

// vkGetQueueCheckpointData2NV, else vkGetQueueCheckpointDataNV, on queue vq (the replay's graphics queue; beside it the
// queue of the frames' ends once one ran, vk_sync.c vk_sync_tail_open): one entry per
// stage with the last checkpoint that stage executed. A checkpoint is the mark's id times 2, plus 1 at its end, so the
// top-of-pipe entry names the last start or end the GPU reached, and the bottom-of-pipe entry the last one before which
// everything had finished: at a start, that is the end of the mark before it.
static void nv_report(VkQueue vq, const char *name) {
    VkCtx *c = vk_ctx();
    if (!c || !set_checkpoint) return;
    PFN_vkGetQueueCheckpointData2NV get2 =
        (PFN_vkGetQueueCheckpointData2NV)vkGetDeviceProcAddr(c->device, "vkGetQueueCheckpointData2NV");
    PFN_vkGetQueueCheckpointDataNV get1 =
        (PFN_vkGetQueueCheckpointDataNV)vkGetDeviceProcAddr(c->device, "vkGetQueueCheckpointDataNV");
    enum { MAXN = 32 };
    uint64_t stage[MAXN], marker[MAXN];
    uint32_t n = 0;
    if (get2) {
        VkCheckpointData2NV d[MAXN];
        get2(vq, &n, NULL);
        if (n > MAXN) n = MAXN;
        for (uint32_t i = 0; i < n; i++) d[i] = (VkCheckpointData2NV){.sType = VK_STRUCTURE_TYPE_CHECKPOINT_DATA_2_NV};
        get2(vq, &n, d);
        for (uint32_t i = 0; i < n; i++) stage[i] = d[i].stage, marker[i] = (uint64_t)(uintptr_t)d[i].pCheckpointMarker;
    } else if (get1) {
        VkCheckpointDataNV d[MAXN];
        get1(vq, &n, NULL);
        if (n > MAXN) n = MAXN;
        for (uint32_t i = 0; i < n; i++) d[i] = (VkCheckpointDataNV){.sType = VK_STRUCTURE_TYPE_CHECKPOINT_DATA_NV};
        get1(vq, &n, d);
        for (uint32_t i = 0; i < n; i++) stage[i] = d[i].stage, marker[i] = (uint64_t)(uintptr_t)d[i].pCheckpointMarker;
    } else {
        rt_log("vk: pass marks: no vkGetQueueCheckpointDataNV entry point");
        return;
    }
    uint32_t started = 0, finished = 0;
    for (uint32_t i = 0; i < n; i++) {
        uint32_t id = (uint32_t)(marker[i] >> 1);
        int end = (int)(marker[i] & 1);
        rt_log("vk: checkpoint of stage %#llx: the %s of mark %u", (unsigned long long)stage[i], end ? "end" : "start", id);
        if (stage[i] == VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT) started = id;
        if (stage[i] == VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT) finished = end ? id : id ? id - 1 : 0;
    }
    if (!n) rt_log("vk: pass marks: the driver reported no checkpoints%s", name);
    else if (*name) rt_log("vk: pass marks: the checkpoints above and the marks below are%s", name);
    char t[2048];
    vk_pass_marks_format("VK_NV_device_diagnostic_checkpoints", started, finished, t, sizeof t);
    log_lines(t);
}

void vk_pass_marks_report(void) {
    if (!vk_pass_marks_on) return;
    uint32_t started, finished;
    char t[2048];
    if (vk_pass_marks_read(&started, &finished)) {
        vk_pass_marks_format("VK_AMD_buffer_marker", started, finished, t, sizeof t);
        log_lines(t);
        vk_pass_mark_detail(started, t, sizeof t);
        if (t[0]) rt_log("%s", t);
        if (finished != started) {
            vk_pass_mark_detail(finished, t, sizeof t);
            if (t[0]) rt_log("%s", t);
        }
    }
    nv_report(vk_ctx() ? vk_ctx()->gfx_queue : VK_NULL_HANDLE, "");
    if (words && words[6]) nv_report(vk_ctx()->tail_queue, " of the queue of the frames' ends");
}
