// HMMA.16816 with an f16 accumulator where the GPU has no cooperative matrices (AMD before RDNA 3, Intel, GTX 10 and 16):
// the translator's stand-in, dmsh_hmma16816_f16 (translator patch 0017, HelperFunctionManager GenerateHmma16816F16), with
// its body swapped at pipeline creation for one that moves less through workgroup memory.
//
// The stand-in stores each lane's four A words, two B words and two C words into its subgroup's 256-word block, waits for
// the subgroup, and loads back the 16 A words of its rows g and g + 8 and the 16 B words of its columns 2t and 2t + 1:
// 10 stores and 32 loads of workgroup memory a lane per multiply (lane L, g = L / 4, t = L % 4, PTX mma.m16n8k16's
// fragments). A lane's two rows of A are held by the four lanes of its own quad (lanes 4g to 4g + 3: word r of lane 4g + s
// is row g + 8 (r & 1), k pair s + 4 (r >> 1)), so this body takes them by quad broadcasts with constant lane indices,
// which AMD's compilers make DPP moves of the registers, with no workgroup memory at all. B's columns sit in two other
// quads, so B goes through the block as before; C was stored only for another backend's version of the helper and is
// left out. 2 stores and 16 loads a lane per multiply instead of 10 and 32, the same two subgroup barriers.
//
// The words are the stand-in's bit for bit: every product is the same f16 halves converted to f32, added with fma in the
// same order (row, then column, then k pair, low half first) into the same f32 sums, packed to f16 at the end. Longshot
// (GPL-3.0, read for its behaviour only: gpu/vk/eden/shader_recompiler/backend/spirv/mma_software.h) measured A by quad
// broadcasts with B staged in workgroup memory as its fastest exact form on a Steam Deck (the game's upscaler network at
// resolution 100 %: 8.61 ms a frame with A and B by shuffles, 3.82 ms with quad broadcasts).
//
// REKARINA_HMMA_QUAD (hmma_quad in rekarina.ini): 0 (the default), auto (AMD and Intel GPUs whose subgroups have quad
// operations in compute), 1 on any such GPU. Off by default until it is measured on such a GPU: forced on an RTX
// (2026-12-03) the network ran 0.15 ms faster, but the driver took 19.3 s for one of its pipelines (59 ms before),
// 0.7-1.1 GB more driver memory, and the network was left out for 235-400 frames while it built. Only modules that hold
// the stand-in change; their pipelines are built once more by the driver after the switch changes.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "gfx.h"
#include "host.h"
#include "vk.h"

enum {
    OP_NAME = 5, OP_EXT_INST = 12, OP_CAPABILITY = 17, OP_TYPE_INT = 21, OP_TYPE_FLOAT = 22, OP_TYPE_VECTOR = 23,
    OP_TYPE_POINTER = 32, OP_CONSTANT = 43, OP_FUNCTION = 54, OP_FUNCTION_PARAMETER = 55, OP_FUNCTION_END = 56,
    OP_VARIABLE = 59, OP_LOAD = 61, OP_STORE = 62, OP_ACCESS_CHAIN = 65, OP_DECORATE = 71, OP_COMPOSITE_CONSTRUCT = 80,
    OP_COMPOSITE_EXTRACT = 81, OP_BITCAST = 124, OP_IADD = 128, OP_SHR = 194, OP_SHL = 196, OP_AND = 199, OP_CONTROL_BARRIER = 224,
    OP_LABEL = 248, OP_RETURN_VALUE = 254, OP_DECORATE_STRING = 332, OP_QUAD_BROADCAST = 365,
    CAP_GROUP_NON_UNIFORM = 61, CAP_GROUP_NON_UNIFORM_QUAD = 68,
    GLSL_FMA = 50, GLSL_PACK_HALF = 58, GLSL_UNPACK_HALF = 62,
    SC_WORKGROUP = 4, SCOPE_SUBGROUP = 3,
};

static int mode = -1;   // 0 off, 1 on
static uint64_t swapped, refused;

int vk_hmma_quad_on(void) {
    int m = __atomic_load_n(&mode, __ATOMIC_ACQUIRE);
    if (m >= 0) return m;
    const char *e = cfg_get("REKARINA_HMMA_QUAD");
    int want = !e || !*e ? 0 : !strcmp(e, "auto") ? vk_caps.amd || vk_caps.vendor == 0x8086 : atoi(e) != 0;
    m = want && vk_caps.sg_quad && !gfx_shader_coop_matrix;
    rt_log("vk_hmma: the HMMA stand-in takes A by quad broadcasts: %s", m ? "yes (REKARINA_HMMA_QUAD=0 turns it off)"
           : !vk_caps.sg_quad ? "no (no subgroup quad operations in compute)"
           : gfx_shader_coop_matrix ? "no (cooperative matrices run HMMA here)"
           : "no (REKARINA_HMMA_QUAD=auto or 1 turns it on)");
    __atomic_store_n(&mode, m, __ATOMIC_RELEASE);
    return m;
}

// The module being written: the words and the next free id.
typedef struct {
    uint32_t *o;
    uint64_t k, cap;
    uint32_t bound;
} Out;

static void put(Out *w, uint32_t x) {
    if (w->k < w->cap) w->o[w->k] = x;
    w->k++;
}
static uint32_t id(Out *w) { return w->bound++; }
static uint32_t op3(Out *w, uint32_t op, uint32_t t, uint32_t a) {   // result = op(a)
    uint32_t r = id(w);
    put(w, 4u << 16 | op), put(w, t), put(w, r), put(w, a);
    return r;
}
static uint32_t op4(Out *w, uint32_t op, uint32_t t, uint32_t a, uint32_t b) {   // result = op(a, b)
    uint32_t r = id(w);
    put(w, 5u << 16 | op), put(w, t), put(w, r), put(w, a), put(w, b);
    return r;
}

// What the stand-in's module names, found in its words. The helper's parameters and result are the translator's 32-bit
// int (signed: the shader IR's S32), the block's words u32; the body works in u32 (a quad broadcast's lane index must be
// unsigned) and bitcasts at the parameters and the result, as the stand-in does.
typedef struct {
    uint32_t u32, ret, f32, v2f32, glsl, ptr_wg, var, prefix[4], nprefix;
    uint32_t barrier[8], nbarrier;
    uint32_t c[129];   // uint constants by value (0 to 8, 128): an id, or 0 to be made
} Ids;

static uint32_t chain_load(Out *w, const Ids *s, uint32_t index) {
    uint32_t p = id(w);
    put(w, (4u + s->nprefix + 1) << 16 | OP_ACCESS_CHAIN), put(w, s->ptr_wg), put(w, p), put(w, s->var);
    for (uint32_t i = 0; i < s->nprefix; i++) put(w, s->prefix[i]);
    put(w, index);
    return op3(w, OP_LOAD, s->u32, p);
}
static void chain_store(Out *w, const Ids *s, uint32_t index, uint32_t value) {
    uint32_t p = id(w);
    put(w, (4u + s->nprefix + 1) << 16 | OP_ACCESS_CHAIN), put(w, s->ptr_wg), put(w, p), put(w, s->var);
    for (uint32_t i = 0; i < s->nprefix; i++) put(w, s->prefix[i]);
    put(w, index);
    put(w, 3u << 16 | OP_STORE), put(w, p), put(w, value);
}
static void unpack(Out *w, const Ids *s, uint32_t word, uint32_t *lo, uint32_t *hi) {
    uint32_t v = id(w);
    put(w, 6u << 16 | OP_EXT_INST), put(w, s->v2f32), put(w, v), put(w, s->glsl), put(w, GLSL_UNPACK_HALF), put(w, word);
    *lo = id(w), put(w, 5u << 16 | OP_COMPOSITE_EXTRACT), put(w, s->f32), put(w, *lo), put(w, v), put(w, 0);
    *hi = id(w), put(w, 5u << 16 | OP_COMPOSITE_EXTRACT), put(w, s->f32), put(w, *hi), put(w, v), put(w, 1);
}
static uint32_t fma3(Out *w, const Ids *s, uint32_t a, uint32_t b, uint32_t c) {
    uint32_t r = id(w);
    put(w, 8u << 16 | OP_EXT_INST), put(w, s->f32), put(w, r), put(w, s->glsl), put(w, GLSL_FMA), put(w, a), put(w, b), put(w, c);
    return r;
}

// The new body, from its OpLabel to its OpReturnValue. p: the 11 parameters (pointers: lane, the block's word offset,
// A 0-3, B 0-1, C 0-1, the second D word out).
static uint32_t load_u(Out *w, const Ids *s, uint32_t param) {   // a parameter's word as u32
    uint32_t v = op3(w, OP_LOAD, s->ret, param);
    return s->ret == s->u32 ? v : op3(w, OP_BITCAST, s->u32, v);
}

static void body(Out *w, const Ids *s, const uint32_t *p) {
    uint32_t U = s->u32;
    put(w, 2u << 16 | OP_LABEL), put(w, id(w));
    uint32_t lane = load_u(w, s, p[0]), bse = load_u(w, s, p[1]), a[4], b[2], c[2];
    for (int i = 0; i < 4; i++) a[i] = load_u(w, s, p[2 + i]);
    for (int i = 0; i < 2; i++) b[i] = load_u(w, s, p[6 + i]), c[i] = load_u(w, s, p[8 + i]);
    uint32_t g = op4(w, OP_SHR, U, lane, s->c[2]), t = op4(w, OP_AND, U, lane, s->c[3]);
    // B as the stand-in lays it out: word 128 + 8 n + j of the block holds column n's k pair j
    uint32_t bb = op4(w, OP_IADD, U, bse, s->c[128]);
    uint32_t at = op4(w, OP_IADD, U, op4(w, OP_IADD, U, bb, op4(w, OP_SHL, U, g, s->c[3])), t);
    chain_store(w, s, at, b[0]);
    chain_store(w, s, op4(w, OP_IADD, U, at, s->c[4]), b[1]);
    for (uint32_t i = 0; i < s->nbarrier; i++) put(w, s->barrier[i]);
    // A: rows g (words 0 and 2) and g + 8 (words 1 and 3) of the quad's lanes, k pair s from word 0 / 1, s + 4 from 2 / 3
    uint32_t alo[2][8], ahi[2][8];
    for (int q = 0; q < 2; q++)
        for (int kw = 0; kw < 8; kw++) {
            uint32_t v = id(w);
            put(w, 6u << 16 | OP_QUAD_BROADCAST), put(w, U), put(w, v), put(w, s->c[SCOPE_SUBGROUP]), put(w, a[q + (kw >> 2) * 2]),
                put(w, s->c[kw & 3]);
            unpack(w, s, v, &alo[q][kw], &ahi[q][kw]);
        }
    // B: columns 2t and 2t + 1, words 128 + 16 t + kw and 136 + 16 t + kw
    uint32_t blo[2][8], bhi[2][8];
    uint32_t col0 = op4(w, OP_IADD, U, bb, op4(w, OP_SHL, U, t, s->c[4]));
    for (int j = 0; j < 2; j++) {
        uint32_t cb = j ? op4(w, OP_IADD, U, col0, s->c[8]) : col0;
        for (int kw = 0; kw < 8; kw++)
            unpack(w, s, chain_load(w, s, kw ? op4(w, OP_IADD, U, cb, s->c[kw]) : cb), &blo[j][kw], &bhi[j][kw]);
    }
    uint32_t d[2];
    for (int q = 0; q < 2; q++) {
        uint32_t acc[2];
        unpack(w, s, c[q], &acc[0], &acc[1]);
        for (int j = 0; j < 2; j++)
            for (int kw = 0; kw < 8; kw++) {
                acc[j] = fma3(w, s, alo[q][kw], blo[j][kw], acc[j]);
                acc[j] = fma3(w, s, ahi[q][kw], bhi[j][kw], acc[j]);
            }
        uint32_t v = id(w);
        put(w, 5u << 16 | OP_COMPOSITE_CONSTRUCT), put(w, s->v2f32), put(w, v), put(w, acc[0]), put(w, acc[1]);
        d[q] = id(w);
        put(w, 6u << 16 | OP_EXT_INST), put(w, U), put(w, d[q]), put(w, s->glsl), put(w, GLSL_PACK_HALF), put(w, v);
    }
    // the next multiply's stores into the block wait for every lane's loads of this one
    for (uint32_t i = 0; i < s->nbarrier; i++) put(w, s->barrier[i]);
    if (s->ret != U)
        for (int q = 0; q < 2; q++) d[q] = op3(w, OP_BITCAST, s->ret, d[q]);
    put(w, 3u << 16 | OP_STORE), put(w, p[10]), put(w, d[1]);
    put(w, 2u << 16 | OP_RETURN_VALUE), put(w, d[0]);
}

static void refuse(const char *why) {
    if (__atomic_add_fetch(&refused, 1, __ATOMIC_RELAXED) <= 4) rt_log("vk_hmma: a module with the HMMA stand-in kept as it is: %s", why);
}

uint32_t *vk_hmma_quad_module(const uint32_t *code, uint64_t words, uint64_t *out_words) {
    if (!code || words < 5 || code[0] != 0x07230203u || !vk_hmma_quad_on()) return NULL;
    uint64_t fn_at = 0, fn_body = 0, fn_end = 0, first_fn = 0, caps_end = 0;
    uint32_t fn = 0, ret_t = 0, params[11], ptypes[11], np = 0, bound = code[3];
    int has_gnu = 0, has_quad = 0;
    for (uint64_t i = 5; i < words;) {   // the helper: its name, function, parameters and body
        uint32_t n = code[i] >> 16, op = code[i] & 0xffff;
        if (!n || i + n > words) return NULL;
        const uint32_t *x = code + i + 1;
        if (op == OP_CAPABILITY) caps_end = i + n, has_gnu |= x[0] == CAP_GROUP_NON_UNIFORM, has_quad |= x[0] == CAP_GROUP_NON_UNIFORM_QUAD;
        if (op == OP_NAME && n >= 3 && !strncmp((const char *)(x + 1), "dmsh_hmma16816_f16", (n - 2) * 4)) fn = x[0];
        if (op == OP_FUNCTION && !first_fn) first_fn = i;
        if (op == OP_FUNCTION && fn && x[1] == fn) fn_at = i, ret_t = x[0];
        if (op == OP_FUNCTION_PARAMETER && fn_at && !fn_body) {
            if (np < 11) params[np] = x[1], ptypes[np] = x[0];
            np++;
        }
        if (fn_at && !fn_body && op != OP_FUNCTION && op != OP_FUNCTION_PARAMETER) fn_body = i;
        if (op == OP_FUNCTION_END && fn_at && !fn_end && i > fn_at) fn_end = i;
        i += n;
    }
    if (!fn) return NULL;   // no stand-in: most modules
    if (!fn_at || !fn_body || !fn_end || np != 11 || !caps_end || code[1] < 0x00010300u) return refuse("not the expected helper"), NULL;
    Ids s = {.ret = ret_t};
    // the body's own words: the block (an access chain on a workgroup variable), the GLSL set, the float types, the barrier
    uint32_t wg_vars[16], nwg = 0;
    for (uint64_t i = 5; i < first_fn;) {
        uint32_t n = code[i] >> 16, op = code[i] & 0xffff;
        const uint32_t *x = code + i + 1;
        if (op == OP_VARIABLE && n >= 4 && x[2] == SC_WORKGROUP && nwg < 16) wg_vars[nwg++] = x[1];
        i += n;
    }
    for (uint64_t i = fn_body; i < fn_end;) {
        uint32_t n = code[i] >> 16, op = code[i] & 0xffff;
        const uint32_t *x = code + i + 1;
        if (op == OP_ACCESS_CHAIN && !s.var && n >= 5 && n - 5 <= 4)
            for (uint32_t v = 0; v < nwg; v++)
                if (x[2] == wg_vars[v]) {
                    s.ptr_wg = x[0], s.var = x[2], s.nprefix = n - 5;
                    for (uint32_t k = 0; k < s.nprefix; k++) s.prefix[k] = x[3 + k];
                }
        if (op == OP_EXT_INST && n >= 5) {
            if (x[3] == GLSL_UNPACK_HALF) s.v2f32 = x[0], s.glsl = x[2];
            if (x[3] == GLSL_FMA) s.f32 = x[0];
        }
        if (op == OP_CONTROL_BARRIER && !s.nbarrier && n <= 8) memcpy(s.barrier, code + i, n * 4), s.nbarrier = n;
        i += n;
    }
    if (!s.var || !s.v2f32 || !s.f32 || !s.glsl || !s.nbarrier) return refuse("its block, half conversions or barrier not found"), NULL;
    for (uint64_t i = 5; i < first_fn;) {   // the block's word type
        uint32_t n = code[i] >> 16, op = code[i] & 0xffff;
        if (op == OP_TYPE_POINTER && n == 4 && code[i + 1] == s.ptr_wg) s.u32 = code[i + 3];
        if (op == OP_TYPE_POINTER && n == 4)   // every parameter points at the helper's int
            for (uint32_t k = 0; k < 11; k++)
                if (code[i + 1] == ptypes[k] && code[i + 3] != ret_t) return refuse("a parameter is not the helper's int"), NULL;
        i += n;
    }
    int u_ok = 0, ret_ok = 0;
    for (uint64_t i = 5; i < first_fn;) {   // the block's words are u32, the helper's 32-bit ints of either sign
        uint32_t n = code[i] >> 16, op = code[i] & 0xffff;
        const uint32_t *x = code + i + 1;
        if (op == OP_TYPE_INT && n == 4 && x[0] == s.u32) u_ok = x[1] == 32 && x[2] == 0;
        if (op == OP_TYPE_INT && n == 4 && x[0] == ret_t) ret_ok = x[1] == 32;
        i += n;
    }
    if (!u_ok || !ret_ok) return refuse(!u_ok ? "the block's words are not u32" : "the helper's words are not 32-bit ints"), NULL;
    for (uint64_t i = 5; i < first_fn;) {   // the u32 constants it may use already
        uint32_t n = code[i] >> 16, op = code[i] & 0xffff;
        const uint32_t *x = code + i + 1;
        if (op == OP_CONSTANT && n == 4 && x[0] == s.u32 && x[2] <= 128 && !s.c[x[2]]) s.c[x[2]] = x[1];
        i += n;
    }
    static const uint32_t need[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 128};
    // the helper's own ids: their names and decorations go with the old body
    uint8_t *dead = calloc(((size_t)bound + 7) / 8, 1);
    Out w = {.cap = words + 4096, .bound = bound};
    w.o = malloc((size_t)w.cap * 4);
    if (!dead || !w.o) {
        free(dead), free(w.o);
        return NULL;
    }
    for (uint64_t i = fn_body; i < fn_end;) {
        uint32_t n = code[i] >> 16, op = code[i] & 0xffff;
        uint32_t rid = op == OP_LABEL ? code[i + 1] : n >= 3 ? code[i + 2] : 0;   // OpLabel's id, else the result after the type
        int none = op == 62 || op == 224 || op == 225 || op == 249 || op == 250 || op == 246 || op == 247 || op == 253 || op == 254;
        if (!none && rid && rid < bound) dead[rid >> 3] |= (uint8_t)(1u << (rid & 7));
        i += n;
    }
    for (int i = 0; i < 5; i++) put(&w, code[i]);
    for (uint64_t i = 5; i < fn_body;) {   // up to the helper's body, less what named or decorated its ids, plus
        uint32_t n = code[i] >> 16, op = code[i] & 0xffff, x0 = n >= 2 ? code[i + 1] : 0;
        if (i == first_fn)   // the constants it lacks, after every type
            for (size_t k = 0; k < sizeof need / sizeof need[0]; k++)
                if (!s.c[need[k]]) s.c[need[k]] = id(&w), put(&w, 4u << 16 | OP_CONSTANT), put(&w, s.u32), put(&w, s.c[need[k]]), put(&w, need[k]);
        int on_dead = i < first_fn && (op == OP_NAME || op == OP_DECORATE || op == OP_DECORATE_STRING) && x0 < bound &&
                      dead[x0 >> 3] >> (x0 & 7) & 1;
        if (!on_dead)
            for (uint32_t k = 0; k < n; k++) put(&w, code[i + k]);
        i += n;
        if (i == caps_end) {   // the quad operations' capabilities, after the module's own
            if (!has_gnu) put(&w, 2u << 16 | OP_CAPABILITY), put(&w, CAP_GROUP_NON_UNIFORM);
            if (!has_quad) put(&w, 2u << 16 | OP_CAPABILITY), put(&w, CAP_GROUP_NON_UNIFORM_QUAD);
        }
    }
    free(dead);
    body(&w, &s, params);
    for (uint64_t i = fn_end; i < words; i++) put(&w, code[i]);
    if (w.k > w.cap) {
        free(w.o);
        return refuse("the new module outgrew its buffer"), NULL;
    }
    w.o[3] = w.bound;
    *out_words = w.k;
    if (__atomic_add_fetch(&swapped, 1, __ATOMIC_RELAXED) <= 2)
        rt_log("vk_hmma: a module's HMMA stand-in in quad broadcasts (%llu words, was %llu)", (unsigned long long)w.k,
               (unsigned long long)words);
    return w.o;
}
