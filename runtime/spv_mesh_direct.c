// The mesh emulation's kernels without their vertices in workgroup memory.
//
// Where mesh draws run emulated (vk_exec_draw.c mesh_emulate) a mesh shader is a compute kernel, one workgroup of 32
// threads a meshlet. The translator (patch 0043) keeps the stage's outputs in workgroup memory, as the guest's hardware
// does, and copies them into the emulation buffer when the shader is done: 7 to 20 KiB a meshlet, cleared first in a
// loop of a hundred steps and copied in one of twenty. That memory decides how many meshlets a GPU works on at once. An
// RDNA 2 workgroup processor has 128 KiB of it, so its four SIMDs hold six to eight such meshlets, one or two each, and
// stand still through every load of the shader, which is most of its time. On a Steam Deck the kernels took 5.4 of the
// field's 19.3 ms a frame that way (its own pass times, 2.0.12-rc.47).
//
// gfx_spv_mesh_direct rewrites such a kernel: a vertex attribute goes to the emulation buffer where the shader stores it.
// The buffer keeps the guest's layout, blocks of 32 vertices with one word of each vertex side by side, so the threads'
// stores of one instruction are 128 bytes in a row. What stays in workgroup memory is the payload and the primitives'
// index bytes, under a kilobyte. The frame around the shader is written anew:
// - under a task, launches past the task's count return, the meshlet's place is taken from the counter before the shader
//   runs (its stores need it), and the payload is copied in;
// - the primitives' words start at zero (a meshlet the shader leaves empty has no count), and so does the rest without
//   a task;
// - after the shader, the triangles' indices go out as before (past the count, or naming a vertex the meshlet does not
//   have: degenerate). An index is the place of the vertex's first word in the draw's vertex region, in words.
// - the draw's head gets the vertex region's address besides the draw's arguments (words 14 and 15), which the vertex
//   shader reads as its only vertex input, one an instance (gfx_shader.c meshc_vs_direct), and loads the words itself.
// An index byte's store was a compare and swap loop over its word, in which the threads of one word retry each other; two
// atomics, an AND that clears the byte and an OR that puts it, store the same byte without one.
//
// The module's shape is the translator's and is checked as it is read; a kernel that is not as expected (one from before
// patch 0049, one of points or with attributes of primitives, which this does not do) stays as it was.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "spv_mesh_direct.h"

enum {
    M_NAME = 5, M_MEMBER_NAME = 6, M_EXT_INST = 12, M_ENTRY_POINT = 15, M_EXECUTION_MODE = 16, M_TYPE_VOID = 19, M_TYPE_BOOL = 20,
    M_TYPE_INT = 21, M_TYPE_VECTOR = 23, M_TYPE_ARRAY = 28, M_TYPE_STRUCT = 30, M_TYPE_POINTER = 32, M_CONSTANT_TRUE = 41,
    M_CONSTANT_FALSE = 42, M_CONSTANT = 43, M_FUNCTION = 54, M_PARAMETER = 55, M_FUNCTION_END = 56, M_CALL = 57, M_VARIABLE = 59,
    M_LOAD = 61, M_STORE = 62, M_ACCESS = 65, M_DECORATE = 71, M_CONSTRUCT = 80, M_EXTRACT = 81, M_UCONVERT = 113, M_SCONVERT = 114,
    M_TO_PTR = 120, M_BITCAST = 124, M_IADD = 128, M_ISUB = 130, M_IMUL = 132, M_LAND = 167, M_SELECT = 169, M_IEQUAL = 170,
    M_UGE = 174, M_ULT = 176, M_SHR = 194, M_SHL = 196, M_AND = 199, M_NOT = 200, M_INSERT = 201, M_BARRIER = 224,
    M_ATOMIC_FIRST = 227, M_ATOMIC_CAS = 230, M_ATOMIC_IADD = 234, M_ATOMIC_UMAX = 239, M_ATOMIC_AND = 240, M_ATOMIC_OR = 241,
    M_ATOMIC_LAST = 242, M_LOOP_MERGE = 246, M_SELECTION_MERGE = 247, M_LABEL = 248, M_BRANCH = 249, M_BRANCH_COND = 250,
    M_RETURN = 253, M_IMPORT = 11,
    M_SC_WORKGROUP = 4, M_SC_PRIVATE = 6, M_SC_FUNCTION = 7, M_SC_PUSH = 9, M_SC_PHYSICAL = 5349,
    M_BI_COUNT = 24, M_BI_GROUP = 26, M_BI_THREAD = 27,
    M_G_UMIN = 38,
    // the emulation buffer (runtime/vk.h VK_MESH_EMU_*; tools/xlate MeshStage.Emu*)
    M_COUNTER = 48, M_ADDRESS = 56, M_LAUNCH = 4 << 10, M_PAYLOAD = 64 << 10, M_VERTICES = 8 << 20, M_INDICES = 48 << 20,
    M_END = 64 << 20,
    M_MAX_FUNCTIONS = 64, M_MAX_CONSTANTS = 512,
};

typedef struct {
    uint32_t *w;
    uint64_t n, cap;
    int bad;
} Mb;
static void mb_put(Mb *b, uint32_t v) {
    if (b->n == b->cap) {
        uint64_t cap = b->cap ? b->cap * 2 : 4096;
        uint32_t *p = b->bad ? NULL : realloc(b->w, cap * 4);
        if (!p) {
            b->bad = 1;
            return;
        }
        b->w = p, b->cap = cap;
    }
    b->w[b->n++] = v;
}
static void mb_copy(Mb *b, const uint32_t *w, uint64_t n) {
    for (uint64_t i = 0; i < n; i++) mb_put(b, w[i]);
}
static void mb_op(Mb *b, uint32_t op, uint32_t n, const uint32_t *a) {
    mb_put(b, (n + 1) << 16 | op);
    mb_copy(b, a, n);
}
#define OP(b, op, ...) mb_op(b, op, (uint32_t)(sizeof((uint32_t[]){__VA_ARGS__}) / 4), (uint32_t[]){__VA_ARGS__})
#define OP0(b, op) mb_op(b, op, 0, NULL)

typedef struct {
    const uint32_t *w;
    uint64_t n;
    uint32_t bound, next;
    uint32_t *def;   // per id: the word position of its instruction, 0 for none
    // the types and variables of the module
    uint32_t t_void, t_bool, t_u32, t_u64, t_uv2, t_uv3, p_fn, p_wg, p_phys, p_push, p_priv, wg, wg_array, glsl;
    uint32_t v_lid, v_gid, v_cnt, v_push, v_priv, entry;
    struct { uint32_t id; uint64_t at, end; int cas; } fn[M_MAX_FUNCTIONS];
    uint32_t nfn;
    struct { uint32_t type, id; uint64_t v; } k[M_MAX_CONSTANTS];
    uint32_t nk;
    int bad;
} Md;

static uint32_t op_of(const Md *d, uint32_t id) { return id && id < d->bound && d->def[id] ? d->w[d->def[id]] & 0xffff : 0; }
static const uint32_t *ins_of(const Md *d, uint32_t id) { return d->w + d->def[id]; }
// a 32-bit integer constant of the module
static int const_of(const Md *d, uint32_t id, uint32_t *v) {
    if (op_of(d, id) != M_CONSTANT || ins_of(d, id)[0] >> 16 != 4) return 0;
    *v = ins_of(d, id)[3];
    return 1;
}
static uint32_t id_new(Md *d) { return d->next++; }
// a constant of the new code, once each
static uint32_t konst(Md *d, uint32_t type, uint64_t v) {
    for (uint32_t i = 0; i < d->nk; i++)
        if (d->k[i].type == type && d->k[i].v == v) return d->k[i].id;
    if (d->nk == M_MAX_CONSTANTS) {
        d->bad = 1;
        return 0;
    }
    d->k[d->nk].type = type, d->k[d->nk].v = v;
    return d->k[d->nk++].id = id_new(d);
}

// What the value `id` of a vertex's vec4 number a stands for in the translator's copy (MeshStageWrapper GenerateAsCompute): 1 and
// a constant (*v), 2 and the block of 32 words it is loaded from (*v), 0 for anything else. In the copy that takes a vec4 a
// step, the block and whether there is one are picked with selects on the vec4's number.
static int copied(const Md *d, uint32_t id, uint32_t a, uint32_t *v, int depth) {
    if (depth > 80) return 0;
    const uint32_t op = op_of(d, id);
    if (!op) return 0;
    const uint32_t *x = ins_of(d, id);
    if (op == M_CONSTANT) return const_of(d, id, v);
    if (op == M_CONSTANT_TRUE || op == M_CONSTANT_FALSE) return *v = op == M_CONSTANT_TRUE, 1;
    uint32_t c, b;
    if (op == M_IEQUAL) {
        if (!const_of(d, x[4], &c) && !const_of(d, x[3], &c)) return 0;
        return *v = c == a, 1;
    }
    if (op == M_SELECT) return copied(d, x[3], a, &c, depth + 1) == 1 ? copied(d, c ? x[4] : x[5], a, v, depth + 1) : 0;
    if (op != M_LOAD || op_of(d, x[3]) != M_ACCESS) return 0;
    const uint32_t *ac = ins_of(d, x[3]);
    if (ac[0] >> 16 != 5 || ac[3] != d->wg || op_of(d, ac[4]) != M_IADD) return 0;
    const uint32_t *sum = ins_of(d, ac[4]);
    if (copied(d, sum[4], a, &b, depth + 1) != 1 || (b & 31)) return 0;
    return *v = b >> 5, 2;
}

// ---- the new entry function
typedef struct {
    Md *d;
    Mb *b;
    uint32_t counter, lid, threads;
} Mf;
static uint32_t U(Mf *f, uint32_t v) { return konst(f->d, f->d->t_u32, v); }
static uint32_t bin(Mf *f, uint32_t op, uint32_t type, uint32_t x, uint32_t y) {
    const uint32_t r = id_new(f->d);
    OP(f->b, op, type, r, x, y);
    return r;
}
static uint32_t un(Mf *f, uint32_t op, uint32_t type, uint32_t x) {
    const uint32_t r = id_new(f->d);
    OP(f->b, op, type, r, x);
    return r;
}
static uint32_t part(Mf *f, uint32_t v, uint32_t i) {
    const uint32_t r = id_new(f->d);
    OP(f->b, M_EXTRACT, f->d->t_u32, r, v, i);
    return r;
}
static uint32_t umin(Mf *f, uint32_t x, uint32_t y) {
    const uint32_t r = id_new(f->d);
    OP(f->b, M_EXT_INST, f->d->t_u32, r, f->d->glsl, M_G_UMIN, x, y);
    return r;
}
static uint32_t shared_at(Mf *f, uint32_t word) {
    const uint32_t r = id_new(f->d);
    OP(f->b, M_ACCESS, f->d->p_wg, r, f->d->wg, word);
    return r;
}
// a pointer to a word of the buffer: a 64-bit address plus a 32-bit number of words (0: none) plus bytes
static uint32_t word_at(Mf *f, uint32_t address, uint32_t words, uint32_t bytes) {
    Md *d = f->d;
    if (words) address = bin(f, M_IADD, d->t_u64, address, un(f, M_UCONVERT, d->t_u64, bin(f, M_IMUL, d->t_u32, words, U(f, 4))));
    if (bytes) address = bin(f, M_IADD, d->t_u64, address, konst(d, d->t_u64, bytes));
    return un(f, M_TO_PTR, d->p_phys, address);
}
static uint32_t get(Mf *f, uint32_t ptr) {
    const uint32_t r = id_new(f->d);
    OP(f->b, M_LOAD, f->d->t_u32, r, ptr, 2 /* Aligned */, 4);
    return r;
}
static void put(Mf *f, uint32_t ptr, uint32_t v) { OP(f->b, M_STORE, ptr, v, 2 /* Aligned */, 4); }
static void barrier(Mf *f) {   // Workgroup, Workgroup, AcquireRelease | WorkgroupMemory
    OP(f->b, M_BARRIER, U(f, 2), U(f, 2), U(f, 0x108));
}
typedef struct { uint32_t merge; } If_;
static If_ if_begin(Mf *f, uint32_t cond) {
    const uint32_t then = id_new(f->d);
    If_ i = {id_new(f->d)};
    OP(f->b, M_SELECTION_MERGE, i.merge, 0);
    OP(f->b, M_BRANCH_COND, cond, then, i.merge);
    OP(f->b, M_LABEL, then);
    return i;
}
static void if_end(Mf *f, If_ i) {
    OP(f->b, M_BRANCH, i.merge);
    OP(f->b, M_LABEL, i.merge);
}
static void return_if(Mf *f, uint32_t cond) {
    If_ i = if_begin(f, cond);
    OP0(f->b, M_RETURN);
    OP(f->b, M_LABEL, i.merge);
}
// for (i = lid; i < end; i += threads)
typedef struct { uint32_t header, next, merge, i; } Loop_;
static Loop_ loop_begin(Mf *f, uint32_t end) {
    Md *d = f->d;
    Loop_ l = {id_new(d), id_new(d), id_new(d), 0};
    const uint32_t check = id_new(d), body = id_new(d);
    OP(f->b, M_STORE, f->counter, f->lid);
    OP(f->b, M_BRANCH, l.header);
    OP(f->b, M_LABEL, l.header);
    OP(f->b, M_LOOP_MERGE, l.merge, l.next, 0);
    OP(f->b, M_BRANCH, check);
    OP(f->b, M_LABEL, check);
    l.i = un(f, M_LOAD, d->t_u32, f->counter);
    OP(f->b, M_BRANCH_COND, bin(f, M_ULT, d->t_bool, l.i, U(f, end)), body, l.merge);
    OP(f->b, M_LABEL, body);
    return l;
}
static void loop_end(Mf *f, Loop_ l) {
    OP(f->b, M_BRANCH, l.next);
    OP(f->b, M_LABEL, l.next);
    OP(f->b, M_STORE, f->counter, bin(f, M_IADD, f->d->t_u32, l.i, U(f, f->threads)));
    OP(f->b, M_BRANCH, l.header);
    OP(f->b, M_LABEL, l.merge);
}

// The entry function: words 0..3 of the workgroup memory, the payload from word 4, the primitives' bytes from word `prim`, and
// one more word of its own at `slot`.
static void entry_put(Md *d, Mb *b, const GfxMeshDirect *m, uint32_t body, uint32_t prim, uint32_t slot, uint32_t block_words) {
    const uint32_t *old = ins_of(d, d->entry);
    Mf f_ = {d, b, id_new(d), 0, m->threads}, *f = &f_;
    const uint32_t u32 = d->t_u32, u64 = d->t_u64, yn = d->t_bool;
    mb_copy(b, old, old[0] >> 16);
    OP(b, M_LABEL, id_new(d));
    OP(b, M_VARIABLE, d->p_fn, f->counter, M_SC_FUNCTION);
    f->lid = part(f, un(f, M_LOAD, d->t_uv3, d->v_lid), 0);
    const uint32_t gid = un(f, M_LOAD, d->t_uv3, d->v_gid), group = part(f, gid, 0), first = bin(f, M_IEQUAL, yn, f->lid, U(f, 0));
    const uint32_t push = id_new(d);
    OP(b, M_ACCESS, d->p_push, push, d->v_push, U(f, 0));
    const uint32_t base = un(f, M_BITCAST, u64, un(f, M_LOAD, d->t_uv2, push));
    const uint32_t vertices = bin(f, M_IADD, u64, base, konst(d, u64, M_VERTICES)), address = un(f, M_BITCAST, d->t_uv2, vertices);
    uint32_t meshlet = group, task = 0;
    if (m->task) {
        task = part(f, gid, 1);
        return_if(f, bin(f, M_UGE, yn, group, get(f, word_at(f, base, task, M_LAUNCH))));
        If_ i = if_begin(f, first);
        const uint32_t taken = id_new(d);
        OP(b, M_ATOMIC_IADD, u32, taken, word_at(f, base, 0, M_COUNTER), U(f, 1), U(f, 0), U(f, 1));
        OP(b, M_STORE, shared_at(f, U(f, slot)), taken);
        if_end(f, i);
        barrier(f);
        meshlet = un(f, M_LOAD, u32, shared_at(f, U(f, slot)));
        return_if(f, bin(f, M_UGE, yn, meshlet, U(f, m->max_meshlets)));
        i = if_begin(f, first);
        const uint32_t most = id_new(d);
        OP(b, M_ATOMIC_UMAX, u32, most, word_at(f, base, 0, 0), U(f, 1), U(f, 0),
           bin(f, M_IMUL, u32, bin(f, M_IADD, u32, meshlet, U(f, 1)), U(f, m->max_primitives * 3)));
        put(f, word_at(f, base, 0, 4), U(f, 1));
        put(f, word_at(f, base, 0, M_ADDRESS), part(f, address, 0));
        put(f, word_at(f, base, 0, M_ADDRESS + 4), part(f, address, 1));
        if_end(f, i);
    } else {
        const uint32_t groups = part(f, un(f, M_LOAD, d->t_uv3, d->v_cnt), 0);
        If_ i = if_begin(f, bin(f, M_LAND, yn, bin(f, M_IEQUAL, yn, group, U(f, 0)), first));
        put(f, word_at(f, base, 0, 0), bin(f, M_IMUL, u32, umin(f, groups, U(f, m->max_meshlets)), U(f, m->max_primitives * 3)));
        put(f, word_at(f, base, 0, 4), U(f, 1));
        for (uint32_t o = 8; o < 20; o += 4) put(f, word_at(f, base, 0, o), U(f, 0));
        put(f, word_at(f, base, 0, M_ADDRESS), part(f, address, 0));
        put(f, word_at(f, base, 0, M_ADDRESS + 4), part(f, address, 1));
        if_end(f, i);
        return_if(f, bin(f, M_UGE, yn, group, U(f, m->max_meshlets)));
    }
    {   // the workgroup memory at zero: all of it, or under a task what the payload does not fill
        const uint32_t from = m->task ? prim : 0;
        Loop_ l = loop_begin(f, slot - from);
        OP(b, M_STORE, shared_at(f, from ? bin(f, M_IADD, u32, l.i, U(f, from)) : l.i), U(f, 0));
        loop_end(f, l);
    }
    if (m->task && m->payload_words) {
        const uint32_t at = bin(f, M_IMUL, u32, task, U(f, m->payload_words));
        Loop_ l = loop_begin(f, m->payload_words);
        const uint32_t word = get(f, word_at(f, base, bin(f, M_IADD, u32, at, l.i), M_PAYLOAD));
        OP(b, M_STORE, shared_at(f, bin(f, M_IADD, u32, l.i, U(f, 4))), word);
        loop_end(f, l);
    }
    barrier(f);
    const uint32_t start = bin(f, M_IMUL, u32, meshlet, U(f, m->area_words));
    OP(b, M_STORE, d->v_priv, bin(f, M_IADD, u64, vertices, un(f, M_UCONVERT, u64, bin(f, M_IMUL, u32, start, U(f, 4)))));
    OP(b, M_CALL, d->t_void, id_new(d), body);
    barrier(f);

    const uint32_t count = umin(f, bin(f, M_SHR, u32, un(f, M_LOAD, u32, shared_at(f, U(f, prim))), U(f, 24)), U(f, m->max_primitives));
    const uint32_t out = bin(f, M_IMUL, u32, meshlet, U(f, m->max_primitives * 3));
    Loop_ l = loop_begin(f, m->max_primitives);
    const uint32_t n3 = bin(f, M_IMUL, u32, l.i, U(f, 3));
    uint32_t live = bin(f, M_ULT, yn, l.i, count), index[3];
    for (uint32_t k = 0; k < 3; k++) {
        const uint32_t at = bin(f, M_IADD, u32, n3, U(f, prim * 4 + 4 + k));
        const uint32_t word = un(f, M_LOAD, u32, shared_at(f, bin(f, M_SHR, u32, at, U(f, 2))));
        const uint32_t shift = bin(f, M_SHL, u32, bin(f, M_AND, u32, at, U(f, 3)), U(f, 3));
        index[k] = bin(f, M_AND, u32, bin(f, M_SHR, u32, word, shift), U(f, 0xff));
        live = bin(f, M_LAND, yn, live, bin(f, M_ULT, yn, index[k], U(f, m->max_vertices)));
    }
    for (uint32_t k = 0; k < 3; k++) {
        const uint32_t block = bin(f, M_IMUL, u32, bin(f, M_SHR, u32, index[k], U(f, 5)), U(f, block_words));
        const uint32_t place = bin(f, M_IADD, u32, start, bin(f, M_IADD, u32, block, bin(f, M_AND, u32, index[k], U(f, 31))));
        const uint32_t v = id_new(d);
        OP(b, M_SELECT, u32, v, live, place, start);
        put(f, word_at(f, base, bin(f, M_IADD, u32, out, n3), M_INDICES + 4 * k), v);
    }
    loop_end(f, l);
    OP0(b, M_RETURN);
    OP0(b, M_FUNCTION_END);
}

// The helper that stores one byte of the primitives (a void function of two function pointers, the byte's offset and its value),
// written anew: the word's byte cleared, then put. cut: the words that left the memory before it.
static int byte_put(Md *d, Mb *b, uint32_t fn, uint32_t cut) {
    const uint64_t at = d->fn[fn].at, end = d->fn[fn].end;
    uint32_t p[2], np = 0, insert = 0, v;
    uint64_t body = 0;
    for (uint64_t i = at; i < end; i += d->w[i] >> 16) {
        const uint32_t op = d->w[i] & 0xffff;
        if (op == M_PARAMETER) {
            if (np == 2) return 0;
            p[np++] = d->w[i + 2];
        }
        if (op == M_LABEL && !body) body = i;
        if (op == M_INSERT) {   // a byte: OpBitFieldInsert of 8 bits
            if (insert++ || !const_of(d, d->w[i + 6], &v) || v != 8) return 0;
        }
        if (op == M_CALL) return 0;
    }
    if (np != 2 || insert != 1 || !body) return 0;
    uint32_t in[2];
    Mf f_ = {d, b, 0, 0, 0}, *f = &f_;
    const uint32_t u32 = d->t_u32;
    mb_copy(b, d->w + at, body - at);
    OP(b, M_LABEL, id_new(d));
    for (int i = 0; i < 2; i++) {
        const uint32_t pt = ins_of(d, p[i])[1];
        if (op_of(d, pt) != M_TYPE_POINTER || op_of(d, ins_of(d, pt)[3]) != M_TYPE_INT) return 0;
        const uint32_t t = ins_of(d, pt)[3], x = un(f, M_LOAD, t, p[i]);
        in[i] = t == u32 ? x : un(f, M_BITCAST, u32, x);
    }
    const uint32_t word = bin(f, M_ISUB, u32, bin(f, M_SHR, u32, in[0], U(f, 2)), U(f, cut)), ptr = shared_at(f, word);
    const uint32_t shift = bin(f, M_SHL, u32, bin(f, M_AND, u32, in[0], U(f, 3)), U(f, 3));
    const uint32_t keep = un(f, M_NOT, u32, bin(f, M_SHL, u32, U(f, 0xff), shift));
    const uint32_t byte = bin(f, M_SHL, u32, bin(f, M_AND, u32, in[1], U(f, 0xff)), shift), r0 = id_new(d), r1 = id_new(d);
    OP(b, M_ATOMIC_AND, u32, r0, ptr, U(f, 2) /* Workgroup */, U(f, 0), keep);
    OP(b, M_ATOMIC_OR, u32, r1, ptr, U(f, 2), U(f, 0), byte);
    OP0(b, M_RETURN);
    OP0(b, M_FUNCTION_END);
    return 1;
}

// The shader itself: its attribute stores go to the vertex region. out: the byte the attributes start at in the stage memory,
// prim: the primitives'.
static int body_put(Md *d, Mb *b, uint32_t fn, uint32_t out, uint32_t prim) {
    const uint64_t at = d->fn[fn].at, end = d->fn[fn].end;
    uint8_t *moved = calloc(d->bound, 1);   // access chains that are pointers into the buffer now
    if (!moved) return 0;
    uint32_t base = 0, stores = 0;
    int labels = 0, ok = 1;
    Mf f_ = {d, b, 0, 0, 0}, *f = &f_;
    for (uint64_t i = at; i < end && ok; i += d->w[i] >> 16) {
        const uint32_t *x = d->w + i, op = x[0] & 0xffff, len = x[0] >> 16;
        if (op == M_LABEL) labels++;
        if (labels == 1 && !base && op != M_LABEL && op != M_VARIABLE) base = un(f, M_LOAD, d->t_u64, d->v_priv);
        if (op == M_ACCESS && x[3] == d->wg) {
            uint32_t c, s;
            if (len != 5) ok = 0;
            else if (const_of(d, x[4], &c)) ok = c * 4 < out;   // the workgroup's number, the payload: they stay
            else {
                const uint32_t *shr = op_of(d, x[4]) == M_SHR ? ins_of(d, x[4]) : NULL;
                const uint32_t *sum = shr && const_of(d, shr[4], &s) && s == 2 && op_of(d, shr[3]) == M_IADD ? ins_of(d, shr[3]) : NULL;
                uint32_t dyn = 0;
                if (sum && const_of(d, sum[4], &c)) dyn = sum[3];
                else if (sum && const_of(d, sum[3], &c)) dyn = sum[4];
                if (!dyn || c >= prim) ok = 0;
                else if (c >= out) {
                    const uint32_t from = bin(f, M_IADD, d->t_u64, base, un(f, M_SCONVERT, d->t_u64, dyn));
                    const uint32_t p = c == out ? from : bin(f, M_IADD, d->t_u64, from, konst(d, d->t_u64, c - out));
                    OP(b, M_TO_PTR, d->p_phys, x[2], p);
                    moved[x[2]] = 1;
                    continue;
                }
            }
        }
        if (op == M_STORE && x[1] < d->bound && moved[x[1]]) {
            if (len != 3) ok = 0;
            else OP(b, M_STORE, x[1], x[2], 2 /* Aligned */, 4), stores++;
            continue;
        }
        if (op == M_LOAD && moved[x[3]]) ok = 0;   // read back: not this shader
        if (op >= M_ATOMIC_FIRST && op <= M_ATOMIC_LAST) {   // atomics of its own only on the game's buffers
            const uint32_t p = x[op == M_ATOMIC_FIRST + 1 ? 1 : 3];   // OpAtomicStore names its pointer first
            if (moved[p] || (op_of(d, p) == M_ACCESS && ins_of(d, p)[3] == d->wg)) ok = 0;
        }
        mb_copy(b, x, len);
    }
    free(moved);
    return ok && base && stores;
}

static int types_read(Md *d) {
    uint32_t len_id = 0;
    for (uint64_t i = 5; i < d->n;) {
        const uint32_t *x = d->w + i, op = x[0] & 0xffff, len = x[0] >> 16;
        if (!len || i + len > d->n) return 0;
        const uint32_t cur = d->nfn ? d->nfn - 1 : 0;
        switch (op) {
        case M_IMPORT: d->glsl = x[1]; d->def[x[1]] = (uint32_t)i; break;
        case M_ENTRY_POINT:
            if (d->entry || x[1] != 5) return 0;
            d->entry = x[2];
            break;
        case M_DECORATE:
            if (len == 4 && x[2] == 11) {   // BuiltIn
                if (x[3] == M_BI_THREAD && !d->v_lid) d->v_lid = x[1];
                if (x[3] == M_BI_GROUP && !d->v_gid) d->v_gid = x[1];
                if (x[3] == M_BI_COUNT) d->v_cnt = x[1];
            }
            break;
        case M_TYPE_VOID: d->t_void = x[1]; break;
        case M_TYPE_BOOL: d->t_bool = x[1]; break;
        case M_TYPE_INT:
            if (x[2] == 32 && !x[3]) d->t_u32 = x[1];
            if (x[2] == 64 && !x[3]) d->t_u64 = x[1];
            break;
        case M_TYPE_VECTOR:
            if (x[2] == d->t_u32 && x[3] == 2) d->t_uv2 = x[1];
            if (x[2] == d->t_u32 && x[3] == 3) d->t_uv3 = x[1];
            break;
        case M_TYPE_POINTER:
            if (x[3] == d->t_u32) {
                if (x[2] == M_SC_FUNCTION) d->p_fn = x[1];
                if (x[2] == M_SC_WORKGROUP) d->p_wg = x[1];
                if (x[2] == M_SC_PHYSICAL) d->p_phys = x[1];
            }
            if (x[3] == d->t_uv2 && x[2] == M_SC_PUSH) d->p_push = x[1];
            if (x[3] == d->t_u64 && x[2] == M_SC_PRIVATE) d->p_priv = x[1];
            break;
        case M_VARIABLE:
            if (x[3] == M_SC_PUSH) d->v_push = x[2];
            if (x[3] == M_SC_WORKGROUP) {
                if (d->wg || len != 4) return 0;
                d->wg = x[2];
                if (op_of(d, x[1]) != M_TYPE_POINTER) return 0;
                d->wg_array = ins_of(d, x[1])[3];
                if (op_of(d, d->wg_array) != M_TYPE_ARRAY || ins_of(d, d->wg_array)[2] != d->t_u32) return 0;
                len_id = ins_of(d, d->wg_array)[3];
            }
            break;
        case M_FUNCTION:
            if (d->nfn == M_MAX_FUNCTIONS) return 0;
            d->fn[d->nfn].id = x[2], d->fn[d->nfn].at = i, d->fn[d->nfn].end = 0, d->fn[d->nfn].cas = 0;
            d->nfn++;
            break;
        case M_FUNCTION_END: d->fn[cur].end = i + len; break;
        case M_ATOMIC_CAS: d->fn[cur].cas = 1; break;
        }
        // every result id's place: types name theirs first, everything with a type second
        if (op >= 19 && op <= 33) { if (x[1] < d->bound) d->def[x[1]] = (uint32_t)i; }
        else if (op == M_LABEL) { if (x[1] < d->bound) d->def[x[1]] = (uint32_t)i; }
        else if (len >= 3 && op >= 41 && op != M_STORE && op != M_DECORATE && op != 72 && op != M_BARRIER && op != 225 &&
                 !(op >= M_LOOP_MERGE && op <= 255) && op != 63 && op != 64 && op != 218 && op != 219 && op != 99) {
            if (x[2] < d->bound) d->def[x[2]] = (uint32_t)i;
        } else if (op == M_EXT_INST) {
            if (x[2] < d->bound) d->def[x[2]] = (uint32_t)i;
        }
        i += len;
    }
    uint32_t v;
    return d->glsl && d->entry && d->v_lid && d->v_gid && d->v_cnt && d->t_void && d->t_bool && d->t_u32 && d->t_u64 && d->t_uv2 &&
           d->t_uv3 && d->p_fn && d->p_wg && d->p_phys && d->p_push && d->v_push && d->wg && const_of(d, len_id, &v);
}

int gfx_spv_mesh_direct(uint32_t **words, uint64_t *nwords, GfxMeshDirect *m) {
    const uint32_t *w = *words;
    const uint64_t n = *nwords;
    // (from SPIR-V 1.4 on the entry point lists every global variable, as the translator's kernels do)
    if (n < 5 || w[0] != 0x07230203 || w[1] < 0x00010400 || w[3] > (1u << 22) || !m->vec4s || m->vec4s > 33 || !m->threads ||
        !m->max_vertices || m->max_vertices > 256 || !m->max_primitives || m->max_primitives > 256)
        return 0;
    Md *d = calloc(1, sizeof *d);
    Mb code = {0}, o = {0};
    uint8_t *gone = NULL;
    int ok = 0;
    if (!d) return 0;
    d->w = w, d->n = n, d->bound = d->next = w[3];
    d->def = calloc(d->bound, 4);
    if (!d->def || !types_read(d)) goto out;

    // the stage memory (tools/xlate Program.cs MakeMeshStage): the outputs after the payload, blocks of 32 vertices for the larger
    // of the vertex and primitive counts, the primitives' bytes behind them
    uint32_t size, main_fn = M_MAX_FUNCTIONS, body_fn = M_MAX_FUNCTIONS, cas_fn = M_MAX_FUNCTIONS, body = 0;
    if (!const_of(d, ins_of(d, d->wg_array)[3], &size)) goto out;
    const uint32_t out = 16 + ((m->payload_words * 4 + 15) & ~15u), tail = (4 + 3 * m->max_primitives + 3) & ~3u;
    const uint32_t most = m->max_vertices > m->max_primitives ? m->max_vertices : m->max_primitives, blocks = (most + 31) / 32;
    if (size * 4 <= out + tail || (size * 4 - out - tail) % (blocks * 128)) goto out;
    const uint32_t prim = size * 4 - tail, comps = (prim - out) / (blocks * 128), cut = (prim - out) / 4;

    // the entry function's call, and the copy of the vertices in it: which block of words every component comes from
    int prim_read = 0;
    uint32_t nvec = 0;
    memset(m->slot, 0xff, sizeof m->slot);
    for (uint32_t i = 0; i < d->nfn; i++) {
        if (!d->fn[i].end) goto out;
        if (d->fn[i].id == d->entry) main_fn = i;
        if (d->fn[i].cas) {
            if (cas_fn != M_MAX_FUNCTIONS) goto out;
            cas_fn = i;
        }
    }
    if (main_fn == M_MAX_FUNCTIONS || cas_fn == M_MAX_FUNCTIONS || cas_fn == main_fn) goto out;
    uint32_t made[34];
    for (uint64_t i = d->fn[main_fn].at; i < d->fn[main_fn].end; i += w[i] >> 16) {
        const uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        uint32_t c;
        if (op == M_CALL) {
            if (body || len != 4) goto out;
            body = w[i + 3];
        }
        if (op == M_CONSTRUCT && len == 7) {
            if (nvec == 33) goto out;
            made[nvec++] = (uint32_t)i;
        }
        if (op == M_ACCESS && w[i + 3] == d->wg && const_of(d, w[i + 4], &c) && c * 4 == prim) prim_read = 1;
    }
    if (!body || !prim_read || (nvec != m->vec4s && nvec != 1)) goto out;
    for (uint32_t i = 0; i < d->nfn; i++)
        if (d->fn[i].id == body) body_fn = i;
    if (body_fn == M_MAX_FUNCTIONS || body_fn == cas_fn) goto out;
    for (uint32_t a = 0; a < m->vec4s; a++) {
        const uint32_t *x = w + made[nvec == 1 ? 0 : a];
        for (uint32_t k = 0; k < 4; k++) {
            uint32_t v;
            const int kind = copied(d, x[3 + k], a, &v, 0);
            if (kind == 2 && v < comps) m->slot[a][k] = (int16_t)v;
            else if (kind != 1 || v != (k == 3 ? 0x3f800000u : 0u)) goto out;
        }
    }
    if (m->slot[0][0] < 0 || m->slot[0][3] < 0) goto out;

    m->block_words = comps * 32, m->area_words = (m->max_vertices + 31) / 32 * m->block_words;
    const uint32_t by_vertices = (M_INDICES - M_VERTICES) / (m->area_words * 4), by_indices = (M_END - M_INDICES) / (m->max_primitives * 12);
    m->max_meshlets = by_vertices < by_indices ? by_vertices : by_indices;
    m->was_bytes = size * 4, m->now_bytes = (size - cut + 1) * 4;

    // the functions, then the module around them (their constants and the variable go ahead of the first function)
    if (!d->p_priv) d->p_priv = id_new(d);
    d->v_priv = id_new(d);
    const uint32_t new_len = id_new(d);
    for (uint32_t i = 0; i < d->nfn; i++) {
        if (i == main_fn) entry_put(d, &code, m, body, prim / 4 - cut, size - cut, m->block_words);
        else if (i == cas_fn) {
            if (!byte_put(d, &code, i, cut)) goto out;
        } else if (i == body_fn) {
            if (!body_put(d, &code, i, out, prim)) goto out;
        } else {
            for (uint64_t j = d->fn[i].at; j < d->fn[i].end; j += w[j] >> 16)
                if ((w[j] & 0xffff) == M_ACCESS && w[j + 3] == d->wg) goto out;
            mb_copy(&code, w + d->fn[i].at, d->fn[i].end - d->fn[i].at);
        }
    }
    if (d->bad || !(gone = calloc(d->bound, 1))) goto out;
    for (uint32_t f = 0; f < 2; f++)   // ids of the functions written anew: names and decorations of them go too
        for (uint64_t i = d->fn[f ? cas_fn : main_fn].at; i < d->fn[f ? cas_fn : main_fn].end; i += w[i] >> 16) {
            const uint32_t op = w[i] & 0xffff, len = w[i] >> 16, id = op == M_LABEL ? w[i + 1] : len >= 3 ? w[i + 2] : 0;
            if (op != M_FUNCTION && op != M_PARAMETER && op != M_STORE && id && id < d->bound && d->def[id] == i) gone[id] = 1;
        }
    mb_copy(&o, w, 5);
    const uint64_t first_fn = d->fn[0].at;
    for (uint64_t i = 5; i < first_fn; i += w[i] >> 16) {
        const uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if ((op == M_NAME || op == M_DECORATE) && w[i + 1] < d->bound && gone[w[i + 1]]) continue;
        if (op == M_TYPE_ARRAY && w[i + 1] == d->wg_array) {
            OP(&o, M_CONSTANT, d->t_u32, new_len, size - cut + 1);
            OP(&o, M_TYPE_ARRAY, w[i + 1], w[i + 2], new_len);
            continue;
        }
        if (op == M_ENTRY_POINT) {
            mb_put(&o, (len + 1) << 16 | op), mb_copy(&o, w + i + 1, len - 1), mb_put(&o, d->v_priv);
            continue;
        }
        mb_copy(&o, w + i, len);
    }
    if (d->p_priv >= d->bound) OP(&o, M_TYPE_POINTER, d->p_priv, M_SC_PRIVATE, d->t_u64);
    OP(&o, M_VARIABLE, d->p_priv, d->v_priv, M_SC_PRIVATE);
    for (uint32_t i = 0; i < d->nk; i++) {
        if (d->k[i].type == d->t_u64) OP(&o, M_CONSTANT, d->t_u64, d->k[i].id, (uint32_t)d->k[i].v, (uint32_t)(d->k[i].v >> 32));
        else OP(&o, M_CONSTANT, d->k[i].type, d->k[i].id, (uint32_t)d->k[i].v);
    }
    mb_copy(&o, code.w, code.n);
    if (o.bad || code.bad) goto out;
    o.w[3] = d->next;
    free(*words);
    *words = o.w, *nwords = o.n, o.w = NULL;
    ok = 1;
out:
    free(o.w), free(code.w), free(gone), free(d->def), free(d);
    return ok;
}
