// vk_drvguard.c: a shader the graphics driver crashed on in play is not given to it again.
//
// A driver's compiler can stop the whole game on one shader: AMD's 26.12.1 for an RX 6800 XT read a wild address while it
// compiled an effect of the last fight, at the same hit of every try, so the player could not get past it (Sascha3dArt,
// 2.0.12-rc.52, 2026-12-29: two logs, two addresses inside amdvlk64.dll, and one fragment shader both had asked for and
// neither had got). The preparation ahead of play survives such a crash by its journal (vk_pipeline.c "preparation that
// outlives a driver crash"); a build in play left nothing behind. So each thread notes which shader modules it hands to
// the driver, and the crash handler (main.c) writes the one of the thread that crashed into driver-crashes.txt, in the
// pipeline cache's folder, with the card and the driver's version. From the next start on the build of a pipeline or
// library with that module is refused before the driver sees it, as if the driver had refused it: its draws are left out.
// The same shader in another form (a whole pipeline where the library crashed) has another hash and is still tried once.
// Another driver version starts anew, and so does deleting the file. REKARINA_DRIVER_GUARD=0: neither noted nor refused.
#include "host.h"
#include "cfg.h"
#include "vk.h"
#include "platform/platform.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define KEEP 8   // a thread's newest modules: a pipeline names three at most, made just before it
typedef struct { VkShaderModule m; uint64_t h; } Made;
static _Thread_local Made made[KEEP];
static _Thread_local unsigned made_n;
static _Thread_local uint64_t in_hand;    // the module the driver is compiling on this thread (0: none)
static _Thread_local VkShaderStageFlagBits in_stage;
static struct { char path[PLAT_PATH_MAX * 2 + 32], key[40]; uint64_t *bad; size_t n; int on; } G;

static uint64_t code_hash(const uint32_t *w, uint64_t words) {
    uint64_t h = 0x9E3779B97F4A7C15ull ^ words;
    for (uint64_t i = 0; i + 2 <= words; i += 2) {
        uint64_t v;
        memcpy(&v, w + i, 8);
        h = (h ^ v) * 0xff51afd7ed558ccdull, h ^= h >> 32;
    }
    if (words & 1) h = (h ^ w[words - 1]) * 0xff51afd7ed558ccdull, h ^= h >> 32;
    return h ? h : 1;
}

// vk_pipeline.c, once, before the first build: the folder of the pipeline cache and the card's key (gpu_key).
void vk_drvguard_init(const char *dir, const char *key) {
    if (G.on || !rt_knob("DRIVER_GUARD", "1")) return;
    snprintf(G.path, sizeof G.path, "%s/driver-crashes.txt", dir);
    snprintf(G.key, sizeof G.key, "%s", key);
    uint64_t n = 0;
    char *s = (char *)plat_file_read(G.path, &n);
    for (char *line = s, *next; line && *line; line = next) {
        next = strchr(line, '\n');
        if (next) *next++ = 0;
        unsigned long long h;
        char k[40];
        if (sscanf(line, "%16llx %39s", &h, k) != 2 || strcmp(k, G.key)) continue;
        uint64_t *g = realloc(G.bad, (G.n + 1) * sizeof *g);
        if (g) G.bad = g, G.bad[G.n++] = h;
    }
    free(s);
    if (G.n)
        rt_log("driver guard: this graphics driver crashed on %zu shader%s in an earlier run: not given to it again (%s)", G.n,
               G.n == 1 ? "" : "s", G.path);
    __atomic_store_n(&G.on, 1, __ATOMIC_RELEASE);
}

void vk_drvguard_module(VkShaderModule m, const uint32_t *w, uint64_t words) {   // a module this thread made
    if (__atomic_load_n(&G.on, __ATOMIC_ACQUIRE)) made[made_n++ % KEEP] = (Made){m, code_hash(w, words)};
}

// Around a create call: 0 when one of its modules crashed this driver before (the call is not to be made). The module
// noted for a crash is the last stage's: of a whole pipeline's two the fragment shader, by far the likelier one.
int vk_drvguard_in(const VkPipelineShaderStageCreateInfo *st, uint32_t n) {
    if (!__atomic_load_n(&G.on, __ATOMIC_ACQUIRE)) return 1;
    uint64_t last = 0;
    for (uint32_t i = 0; i < n; i++)
        for (unsigned k = 1; k <= KEEP; k++) {   // the newest first: a destroyed module's handle comes again
            const Made *q = &made[(made_n - k) % KEEP];
            if (!st[i].module || q->m != st[i].module) continue;
            for (size_t b = 0; b < G.n; b++)
                if (G.bad[b] == q->h) {
                    static volatile int32_t said;
                    if (plat_inc32(&said) <= 8)
                        rt_log("driver guard: a build with shader %016llx is left out (the driver crashed on it before)",
                               (unsigned long long)q->h);
                    return 0;
                }
            last = q->h, in_stage = st[i].stage;
            break;
        }
    in_hand = last;
    {   // REKARINA_TEST_DRIVER_CRASH=<n>: the n-th fragment build with a noted module reads address 0, as a driver's crash
        static int at = -1;
        static volatile int32_t seen;
        if (at < 0) {
            const char *e = cfg_env("REKARINA_TEST_DRIVER_CRASH");
            at = e ? atoi(e) : 0;
        }
        if (at > 0 && last && in_stage == VK_SHADER_STAGE_FRAGMENT_BIT && plat_inc32(&seen) == at) *(volatile int *)0 = 1;
    }
    return 1;
}
void vk_drvguard_out(void) { in_hand = 0; }

// main.c crash_handler, on the thread that crashed.
void vk_drvguard_crashed(void) {
    if (!in_hand || !G.on) return;
    rt_logf("  the graphics driver was compiling a %s shader on this thread (%016llx): left out from the next start on (%s)\n",
            in_stage == VK_SHADER_STAGE_FRAGMENT_BIT ? "fragment" : in_stage == VK_SHADER_STAGE_VERTEX_BIT ? "vertex"
            : in_stage == VK_SHADER_STAGE_COMPUTE_BIT ? "compute" : "mesh", (unsigned long long)in_hand, G.path);
    FILE *f = fopen(G.path, "ab");
    if (!f) return;
    fprintf(f, "%016llx %s\n", (unsigned long long)in_hand, G.key);
    fclose(f);
}
