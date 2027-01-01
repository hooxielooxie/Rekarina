// Screen-linear varyings (SPIR-V NoPerspective, Maxwell's PixelImap ScreenLinear) carried perspective-correct.
//
// On Radeons a triangle clipped against the near plane gets wrong values in its NoPerspective attributes near the clip:
// the water writes its screen position (clip.xy / clip.w) that way, and where a vertex sits close to w = 0 the value at
// the clip runs away, the water's exp2 of it overflows and the water's edges show dotted red lines with a red glow
// (Forgejo #11, a Steam Deck; the same water line another port of the game fixed on Radeons by this rewrite). The
// value can be had without that interpolation: the vertex stage writes the varying times its Position.w and lets it
// interpolate perspective-correct, the fragment stage multiplies what it reads by FragCoord.w (1 / w), which gives back
// the screen-linear value: sum(b_i * v_i * w_i / w_i) / sum(b_i / w_i) * sum(b_i / w_i) = sum(b_i * v_i), b the
// screen-space weights. The two rewrites go together, for the same Locations (vk_pipeline.c np_mask), or the value is
// off by w. Both return a new module (malloc'd, *out_n words) or NULL when the module is not shaped as the
// translator's are (the caller then uses neither).
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "spirv_np.h"

enum {
    OP_NOP = 0, OP_ENTRY_POINT = 15, OP_TYPE_INT = 21, OP_TYPE_FLOAT = 22, OP_TYPE_VECTOR = 23, OP_TYPE_STRUCT = 30,
    OP_TYPE_POINTER = 32, OP_CONSTANT = 43, OP_FUNCTION = 54, OP_FUNCTION_END = 56, OP_VARIABLE = 59, OP_LOAD = 61,
    OP_STORE = 62, OP_ACCESS_CHAIN = 65, OP_IN_BOUNDS_ACCESS_CHAIN = 66, OP_DECORATE = 71, OP_MEMBER_DECORATE = 72,
    OP_COMPOSITE_EXTRACT = 81, OP_FMUL = 133, OP_VECTOR_TIMES_SCALAR = 142, OP_LABEL = 248, OP_RETURN = 253,
    DEC_BUILTIN = 11, DEC_NOPERSPECTIVE = 13, DEC_LOCATION = 30, DEC_XFB_BUFFER = 36,
    BI_POSITION = 0, BI_FRAGCOORD = 15, SC_INPUT = 1, SC_OUTPUT = 3, SC_PRIVATE = 6, SC_FUNCTION = 7,
};

#define MAXV 64   // variables rewritten at most (32 Locations, packed ones split into components)

// What the module declares, by id (ids past the bound are refused).
typedef struct {
    const uint32_t *w;
    uint64_t n, fn_at, ann_end, ep_at;   // first OpFunction, end of the annotations, OpEntryPoint
    uint32_t bound, ep_fn;
    uint8_t *kind;                        // per id: 1 float32 type, 2 float vector type, 3 int32 type, 4 pointer type, 5 struct
    uint32_t *a, *b;                      // per id: pointer: storage class, pointee; vector: component, count; int: signedness
    uint32_t *var_ptr;                    // per variable id: its pointer type (0: not a global variable)
    uint32_t *var_sc;                     // per variable id: storage class
    int32_t *loc;                         // per id: Location + 1
    uint8_t *np, *xfb, *builtin_pos, *builtin_fc;   // per id: decorated NoPerspective, Xfb, BuiltIn Position/FragCoord
    uint32_t pos_struct, pos_member;      // gl_PerVertex: its struct type and Position's member index (pos_struct 0: none)
    uint32_t float_t, int_t;              // float32 and int32 (either signedness) type ids
} Mod;

static void mod_free(Mod *m) {
    free(m->kind), free(m->a), free(m->b), free(m->var_ptr), free(m->var_sc), free(m->loc), free(m->np), free(m->xfb);
    free(m->builtin_pos), free(m->builtin_fc);
}

static int mod_read(Mod *m, const uint32_t *w, uint64_t n) {
    memset(m, 0, sizeof *m);
    if (n < 5 || w[0] != 0x07230203u || w[3] > (1u << 22)) return 0;
    m->w = w, m->n = n, m->bound = w[3];
    uint32_t B = m->bound;
    m->kind = calloc(B, 1), m->a = calloc(B, 4), m->b = calloc(B, 4), m->var_ptr = calloc(B, 4), m->var_sc = calloc(B, 4);
    m->loc = calloc(B, 4), m->np = calloc(B, 1), m->xfb = calloc(B, 1), m->builtin_pos = calloc(B, 1), m->builtin_fc = calloc(B, 1);
    if (!m->kind || !m->a || !m->b || !m->var_ptr || !m->var_sc || !m->loc || !m->np || !m->xfb || !m->builtin_pos || !m->builtin_fc)
        return 0;
    for (uint64_t i = 5; i < n;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > n) return 0;
        const uint32_t *o = w + i + 1;
        uint32_t id = len > 1 ? o[0] : 0;
        if (op == OP_FUNCTION) {
            m->fn_at = i;
            break;
        }
        if (op == OP_ENTRY_POINT && !m->ep_at) m->ep_at = i, m->ep_fn = len > 2 ? o[1] : 0;
        if (op == OP_DECORATE || op == OP_MEMBER_DECORATE || op == 73 || op == 74 || op == 75 || op == 332 || op == 5632 || op == 5633)
            m->ann_end = i + len;
        if (op == OP_DECORATE && len >= 3 && id < B) {
            if (o[1] == DEC_NOPERSPECTIVE) m->np[id] = 1;
            else if (o[1] == DEC_LOCATION && len >= 4) m->loc[id] = (int32_t)o[2] + 1;
            else if (o[1] == DEC_XFB_BUFFER) m->xfb[id] = 1;
            else if (o[1] == DEC_BUILTIN && len >= 4 && o[2] == BI_POSITION) m->builtin_pos[id] = 1;
            else if (o[1] == DEC_BUILTIN && len >= 4 && o[2] == BI_FRAGCOORD) m->builtin_fc[id] = 1;
        } else if (op == OP_MEMBER_DECORATE && len >= 5 && id < B && o[2] == DEC_BUILTIN && o[3] == BI_POSITION) {
            m->pos_struct = id, m->pos_member = o[1];
        } else if (op == OP_TYPE_FLOAT && len >= 3 && id < B && o[1] == 32) {
            m->kind[id] = 1;
            if (!m->float_t) m->float_t = id;
        } else if (op == OP_TYPE_INT && len >= 4 && id < B && o[1] == 32) {
            m->kind[id] = 3, m->a[id] = o[2];
            if (!m->int_t) m->int_t = id;
        } else if (op == OP_TYPE_VECTOR && len >= 4 && id < B && o[1] < B && m->kind[o[1]] == 1) {
            m->kind[id] = 2, m->a[id] = o[1], m->b[id] = o[2];
        } else if (op == OP_TYPE_POINTER && len >= 4 && id < B) {
            m->kind[id] = 4, m->a[id] = o[1], m->b[id] = o[2];
        } else if (op == OP_TYPE_STRUCT && id < B) {
            m->kind[id] = 5;
        } else if (op == OP_VARIABLE && len >= 4 && o[1] < B && o[0] < B && o[2] != SC_FUNCTION) {
            m->var_ptr[o[1]] = o[0], m->var_sc[o[1]] = o[2];
        }
        i += len;
    }
    return m->fn_at && m->ep_at && m->ann_end && m->ep_fn;
}

static uint32_t pointee(const Mod *m, uint32_t ptr) { return ptr < m->bound && m->kind[ptr] == 4 ? m->b[ptr] : 0; }
static int float_like(const Mod *m, uint32_t t) { return t && t < m->bound && (m->kind[t] == 1 || m->kind[t] == 2); }

// The output being built: the module's words with instructions added in three places and ids renamed in the bodies.
typedef struct {
    uint32_t *g;            // new global instructions (types, constants, variables), put before the first OpFunction
    uint32_t ng, capg;
    uint32_t bound;
} Add;

static int add_words(Add *x, const uint32_t *ins, uint32_t len) {
    if (x->ng + len > x->capg) {
        uint32_t cap = x->capg ? x->capg * 2 : 256;
        while (cap < x->ng + len) cap *= 2;
        uint32_t *g = realloc(x->g, cap * 4);
        if (!g) return 0;
        x->g = g, x->capg = cap;
    }
    memcpy(x->g + x->ng, ins, len * 4);
    x->ng += len;
    return 1;
}

// A pointer type (storage class sc, to type t): the module's own or a new one.
static uint32_t ptr_type(const Mod *m, Add *x, uint32_t sc, uint32_t t) {
    for (uint32_t id = 1; id < m->bound; id++)
        if (m->kind[id] == 4 && m->a[id] == sc && m->b[id] == t) return id;
    for (uint32_t i = 0; i + 4 <= x->ng; i += x->g[i] >> 16)   // one this rewrite added
        if ((x->g[i] & 0xffff) == OP_TYPE_POINTER && x->g[i + 2] == sc && x->g[i + 3] == t) return x->g[i + 1];
    uint32_t id = x->bound++, ins[4] = {4u << 16 | OP_TYPE_POINTER, id, sc, t};
    return add_words(x, ins, 4) ? id : 0;
}

// An int32 constant: the module's own or a new one.
static uint32_t int_const(const Mod *m, Add *x, uint32_t v) {
    if (!m->int_t) return 0;
    for (uint64_t i = 5; i < m->fn_at;) {
        uint32_t op = m->w[i] & 0xffff, len = m->w[i] >> 16;
        if (op == OP_CONSTANT && len == 4 && m->w[i + 1] < m->bound && m->kind[m->w[i + 1]] == 3 && m->w[i + 3] == v)
            return m->w[i + 2];
        i += len;
    }
    for (uint32_t i = 0; i + 4 <= x->ng; i += x->g[i] >> 16)
        if ((x->g[i] & 0xffff) == OP_CONSTANT && x->g[i + 1] == m->int_t && x->g[i + 3] == v) return x->g[i + 2];
    uint32_t id = x->bound++, ins[4] = {4u << 16 | OP_CONSTANT, m->int_t, id, v};
    return add_words(x, ins, 4) ? id : 0;
}

// Writes the module: the header with the new bound, the entry point with `iface` added to its interface, the
// annotations without the NoPerspective decorations of drop[] and with `ann` after them, the globals with x->g after
// them, then the functions through body() (which copies or changes each instruction of a function).
typedef int (*BodyFn)(void *ctx, const uint32_t *ins, uint32_t len, int in_entry, uint32_t **o);
static uint32_t *emit(const Mod *m, Add *x, const uint32_t *iface, uint32_t niface, const uint32_t *ann, uint32_t nann,
                      const uint32_t *drop, uint32_t ndrop, BodyFn body, void *ctx, uint64_t extra, uint64_t *out_n) {
    uint64_t cap = m->n + niface + nann + x->ng + extra;   // extra: exactly what body() adds
    uint32_t *o = malloc(cap * 4), *p = o;
    if (!o) return NULL;
    memcpy(p, m->w, 5 * 4), p[3] = x->bound, p += 5;
    int in_entry = 0;
    for (uint64_t i = 5; i < m->n;) {
        uint32_t op = m->w[i] & 0xffff, len = m->w[i] >> 16;
        const uint32_t *ins = m->w + i;
        if (i == m->fn_at) memcpy(p, x->g, x->ng * 4), p += x->ng;
        if (i == m->ep_at) {
            *p++ = (len + niface) << 16 | op;
            memcpy(p, ins + 1, (len - 1) * 4), p += len - 1;
            memcpy(p, iface, niface * 4), p += niface;
        } else if (i < m->fn_at) {
            int skip = 0;
            if (op == OP_DECORATE && len >= 3 && ins[2] == DEC_NOPERSPECTIVE)
                for (uint32_t k = 0; k < ndrop; k++) skip |= drop[k] == ins[1];
            if (!skip) memcpy(p, ins, len * 4), p += len;
        } else {
            if (op == OP_FUNCTION) in_entry = len >= 3 && ins[2] == m->ep_fn;
            if (!body(ctx, ins, len, in_entry, &p)) {
                free(o);
                return NULL;
            }
            if (op == OP_FUNCTION_END) in_entry = 0;
        }
        if (i + len == m->ann_end) memcpy(p, ann, nann * 4), p += nann;
        i += len;
    }
    o[3] = x->bound;   // with the ids the body hooks took
    *out_n = (uint64_t)(p - o);
    return o;
}

// ---- the fragment stage

typedef struct {
    const Mod *m;
    Add *x;
    uint32_t nv, in_var[MAXV], priv[MAXV], type[MAXV];      // Input variable, its Private copy, its float type
    uint32_t fc_var, v4, ptr_in_float, ptr_priv_float;      // FragCoord, vec4 float, the access chain pointer types
    int started;                                             // the copy is in the entry function's first block
    int fail;
} FsCtx;

static int fs_index(const FsCtx *c, uint32_t id) {
    for (uint32_t k = 0; k < c->nv; k++)
        if (c->in_var[k] == id) return (int)k;
    return -1;
}

static int fs_body(void *ctx, const uint32_t *ins, uint32_t len, int in_entry, uint32_t **op) {
    FsCtx *c = ctx;
    uint32_t *p = *op, opc = ins[0] & 0xffff;
    // The copy: at the entry function's first instruction after its first OpLabel and its OpVariables
    if (in_entry && !c->started && opc != OP_FUNCTION && opc != 55 && opc != OP_LABEL &&   // 55: OpFunctionParameter
        !(opc == OP_VARIABLE && len >= 4 && ins[3] == SC_FUNCTION) && opc != 8 /* OpLine */ && opc != 317 /* OpNoLine */) {
        c->started = 1;
        Add *x = c->x;
        uint32_t fc = x->bound++, fcw = x->bound++;
        *p++ = 4u << 16 | OP_LOAD, *p++ = c->v4, *p++ = fc, *p++ = c->fc_var;
        *p++ = 5u << 16 | OP_COMPOSITE_EXTRACT, *p++ = c->m->float_t, *p++ = fcw, *p++ = fc, *p++ = 3;
        for (uint32_t k = 0; k < c->nv; k++) {
            uint32_t v = x->bound++, s = x->bound++, t = c->type[k];
            *p++ = 4u << 16 | OP_LOAD, *p++ = t, *p++ = v, *p++ = c->in_var[k];
            if (c->m->kind[t] == 2) *p++ = 5u << 16 | OP_VECTOR_TIMES_SCALAR, *p++ = t, *p++ = s, *p++ = v, *p++ = fcw;
            else *p++ = 5u << 16 | OP_FMUL, *p++ = t, *p++ = s, *p++ = v, *p++ = fcw;
            *p++ = 3u << 16 | OP_STORE, *p++ = c->priv[k], *p++ = s;
        }
    }
    // Uses of a rewritten Input variable read its Private copy (an access chain gets the Private pointer type)
    uint32_t *at = p;
    memcpy(p, ins, len * 4), p += len;
    if (opc == OP_LOAD && len >= 4) {
        int k = fs_index(c, at[3]);
        if (k >= 0) at[3] = c->priv[k];
    } else if ((opc == OP_ACCESS_CHAIN || opc == OP_IN_BOUNDS_ACCESS_CHAIN) && len >= 4) {
        int k = fs_index(c, at[3]);
        if (k >= 0) {
            if (at[1] != c->ptr_in_float) return c->fail = 1, 0;   // only component pointers of float vectors are expected
            at[1] = c->ptr_priv_float, at[3] = c->priv[k];
        }
    } else {   // a pointer to the variable used otherwise (a call, a copy, an InterpolateAt*): a shape not handled
        uint32_t from = len, to = len;   // the operand words that can hold a pointer, [from, to)
        if (opc == 57) from = 4;                                  // OpFunctionCall: the arguments
        else if (opc == 12) from = 5;                             // OpExtInst: the operands
        else if (opc == 83 || opc == 67) from = 3, to = 4;        // OpCopyObject, OpPtrAccessChain
        else if (opc == 63) from = 1, to = 3;                     // OpCopyMemory
        else if (opc == OP_STORE) from = 1, to = 2;
        for (uint32_t i = from; i < to && i < len; i++)
            if (fs_index(c, ins[i]) >= 0) return c->fail = 1, 0;
    }
    *op = p;
    return 1;
}

uint32_t *spirv_np_fragment(const uint32_t *w, uint64_t n, uint32_t mask, uint64_t *out_n) {
    Mod m;
    Add x = {0};
    uint32_t *o = NULL;
    if (!mod_read(&m, w, n) || !m.float_t) goto out;
    x.bound = m.bound;
    FsCtx c = {.m = &m, .x = &x};
    for (uint32_t id = 1; id < m.bound; id++) {
        if (!m.var_ptr[id] || m.var_sc[id] != SC_INPUT || !m.np[id] || m.loc[id] < 1 || m.loc[id] > 32) continue;
        if (!(mask >> (m.loc[id] - 1) & 1)) continue;
        uint32_t t = pointee(&m, m.var_ptr[id]);
        if (!float_like(&m, t) || c.nv == MAXV) goto out;
        c.in_var[c.nv] = id, c.type[c.nv++] = t;
    }
    if (!c.nv) goto out;
    // vec4 float, FragCoord (the module's, else a new Input variable), the float pointer types of the access chains
    for (uint32_t id = 1; id < m.bound && !c.v4; id++)
        if (m.kind[id] == 2 && m.a[id] == m.float_t && m.b[id] == 4) c.v4 = id;
    for (uint32_t id = 1; id < m.bound && !c.fc_var; id++)
        if (m.builtin_fc[id] && m.var_ptr[id] && m.var_sc[id] == SC_INPUT) c.fc_var = id;
    uint32_t iface[1 + MAXV], niface = 0, ann[4], nann = 0;
    if (!c.v4) {
        c.v4 = x.bound++;
        uint32_t ins[4] = {4u << 16 | OP_TYPE_VECTOR, c.v4, m.float_t, 4};
        if (!add_words(&x, ins, 4)) goto out;
    }
    if (!c.fc_var) {
        uint32_t pt = ptr_type(&m, &x, SC_INPUT, c.v4);
        c.fc_var = x.bound++;
        uint32_t ins[4] = {4u << 16 | OP_VARIABLE, pt, c.fc_var, SC_INPUT};
        if (!pt || !add_words(&x, ins, 4)) goto out;
        iface[niface++] = c.fc_var;
        ann[0] = 4u << 16 | OP_DECORATE, ann[1] = c.fc_var, ann[2] = DEC_BUILTIN, ann[3] = BI_FRAGCOORD, nann = 4;
    } else if (pointee(&m, m.var_ptr[c.fc_var]) != c.v4) {
        goto out;
    }
    c.ptr_in_float = ptr_type(&m, &x, SC_INPUT, m.float_t);
    c.ptr_priv_float = ptr_type(&m, &x, SC_PRIVATE, m.float_t);
    if (!c.ptr_in_float || !c.ptr_priv_float) goto out;
    for (uint32_t k = 0; k < c.nv; k++) {
        uint32_t pt = ptr_type(&m, &x, SC_PRIVATE, c.type[k]);
        c.priv[k] = x.bound++;
        uint32_t ins[4] = {4u << 16 | OP_VARIABLE, pt, c.priv[k], SC_PRIVATE};
        if (!pt || !add_words(&x, ins, 4)) goto out;
        if (w[1] >= 0x00010400) iface[niface++] = c.priv[k];   // SPIR-V 1.4 lists every global an entry point uses
    }
    o = emit(&m, &x, iface, niface, ann, nann, c.in_var, c.nv, fs_body, &c, 9 + 12 * (uint64_t)c.nv, out_n);
    if (o && (!c.started || c.fail)) free(o), o = NULL;
out:
    free(x.g);
    mod_free(&m);
    return o;
}

// ---- the vertex stage

typedef struct {
    const Mod *m;
    Add *x;
    uint32_t nv, out_var[MAXV], type[MAXV];
    uint32_t pos_var, v4, ptr_out_float, c_member, c_3;      // Position: its variable (a vec4, or gl_PerVertex)
    int returns;
} VsCtx;

static int vs_body(void *ctx, const uint32_t *ins, uint32_t len, int in_entry, uint32_t **op) {
    VsCtx *c = ctx;
    uint32_t *p = *op, opc = ins[0] & 0xffff;
    if (in_entry && opc == OP_RETURN) {   // before each return of the entry function: the outputs times Position.w
        Add *x = c->x;
        uint32_t w = x->bound++;
        if (c->c_member) {   // gl_PerVertex: an access chain to Position.w
            uint32_t pp = x->bound++;
            *p++ = 6u << 16 | OP_ACCESS_CHAIN, *p++ = c->ptr_out_float, *p++ = pp, *p++ = c->pos_var, *p++ = c->c_member, *p++ = c->c_3;
            *p++ = 4u << 16 | OP_LOAD, *p++ = c->m->float_t, *p++ = w, *p++ = pp;
        } else {
            uint32_t pv = x->bound++;
            *p++ = 4u << 16 | OP_LOAD, *p++ = c->v4, *p++ = pv, *p++ = c->pos_var;
            *p++ = 5u << 16 | OP_COMPOSITE_EXTRACT, *p++ = c->m->float_t, *p++ = w, *p++ = pv, *p++ = 3;
        }
        for (uint32_t k = 0; k < c->nv; k++) {
            uint32_t v = x->bound++, s = x->bound++, t = c->type[k];
            *p++ = 4u << 16 | OP_LOAD, *p++ = t, *p++ = v, *p++ = c->out_var[k];
            if (c->m->kind[t] == 2) *p++ = 5u << 16 | OP_VECTOR_TIMES_SCALAR, *p++ = t, *p++ = s, *p++ = v, *p++ = w;
            else *p++ = 5u << 16 | OP_FMUL, *p++ = t, *p++ = s, *p++ = v, *p++ = w;
            *p++ = 3u << 16 | OP_STORE, *p++ = c->out_var[k], *p++ = s;
        }
        c->returns++;
    }
    memcpy(p, ins, len * 4), p += len;
    *op = p;
    return 1;
}

uint32_t *spirv_np_vertex(const uint32_t *w, uint64_t n, uint32_t mask, uint64_t *out_n) {
    Mod m;
    Add x = {0};
    uint32_t *o = NULL;
    if (!mask || !mod_read(&m, w, n) || !m.float_t) goto out;
    x.bound = m.bound;
    VsCtx c = {.m = &m, .x = &x};
    uint32_t found = 0;
    for (uint32_t id = 1; id < m.bound; id++) {
        if (m.xfb[id]) goto out;   // transform feedback would capture the scaled values
        if (!m.var_ptr[id] || m.var_sc[id] != SC_OUTPUT || m.loc[id] < 1 || m.loc[id] > 32) continue;
        if (!(mask >> (m.loc[id] - 1) & 1)) continue;
        uint32_t t = pointee(&m, m.var_ptr[id]);
        if (!float_like(&m, t) || c.nv == MAXV) goto out;
        c.out_var[c.nv] = id, c.type[c.nv++] = t, found |= 1u << (m.loc[id] - 1);
    }
    if (found != mask) goto out;   // every Location the fragment stage scales back
    for (uint32_t id = 1; id < m.bound && !c.v4; id++)
        if (m.kind[id] == 2 && m.a[id] == m.float_t && m.b[id] == 4) c.v4 = id;
    for (uint32_t id = 1; id < m.bound && !c.pos_var; id++) {
        if (!m.var_ptr[id] || m.var_sc[id] != SC_OUTPUT) continue;
        uint32_t t = pointee(&m, m.var_ptr[id]);
        if (m.builtin_pos[id] && t == c.v4 && c.v4) c.pos_var = id;
        else if (m.pos_struct && t == m.pos_struct) c.pos_var = id;
    }
    if (!c.pos_var) goto out;
    if (!m.builtin_pos[c.pos_var]) {   // the member of gl_PerVertex
        c.ptr_out_float = ptr_type(&m, &x, SC_OUTPUT, m.float_t);
        c.c_member = int_const(&m, &x, m.pos_member), c.c_3 = int_const(&m, &x, 3);
        if (!c.ptr_out_float || !c.c_member || !c.c_3) goto out;
    }
    uint64_t returns = 0;   // the entry function's returns, each of which gets the multiplies
    for (uint64_t i = m.fn_at, entry = 0; i < m.n;) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > m.n) goto out;
        if (op == OP_FUNCTION) entry = len >= 3 && w[i + 2] == m.ep_fn;
        else if (op == OP_RETURN && entry) returns++;
        i += len;
    }
    o = emit(&m, &x, NULL, 0, NULL, 0, NULL, 0, vs_body, &c, returns * (10 + 12 * (uint64_t)c.nv), out_n);
    if (o && !c.returns) free(o), o = NULL;
out:
    free(x.g);
    mod_free(&m);
    return o;
}
