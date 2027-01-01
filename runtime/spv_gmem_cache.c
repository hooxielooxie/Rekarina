// The translator's global memory load helper with a one-page cache (REKARINA_GMEM_CACHE).
//
// A guest shader reads global memory through a helper the translator emits once per module: the guest address (two
// 32-bit halves, lo and hi) goes through a two-level table in a storage buffer (a 2 MiB level indexed by hi and lo >> 21,
// and for split ranges a 4 KiB level indexed by lo >> 12), then the entry's four words give the range's end and the
// offset to the host address, and the word is loaded through a buffer device address. That is up to four dependent
// loads before the one the shader asked for. The light-grid kernel a8c46fdd1c615026 calls it 208 times (each 16-byte
// guest load becomes four 32-bit calls at +0, +4, +8 and +12), and on RTX 20 and 30 cards the inlined kernel runs about
// twenty times slower than on an RTX 50 (Shoh_Gamer's GPU_PASSTIME, 2026-12-04).
//
// spv_gmem_cache rewrites the helper's body with a cache per invocation, in Private variables: the last call's hi and
// lo >> 12 and the entry's four words. A call on the same 4 KiB page as the last one skips the table walk and the entry's
// loads and only does the range check and the final load. The table is ours and read only while a kernel runs (no guest
// store reaches it), and the entry depends on hi and lo >> 12 alone, so every call returns the same word as before, bit
// for bit. The helper is matched exactly, by its sequence of instructions and the constants they use; any other body
// or a decoration this does not know on the helper leaves the module as it is. In a module of SPIR-V 1.4 or later (the
// mesh and task shaders: EXT mesh needs 1.4) the new variables go into every entry point's interface, as 1.4 requires
// of each global it uses. The field's foliage mesh shader d9c58b97 calls the 16-byte helper 61 times and compiled to
// 255 registers on an RTX 5070 without the cache, and the same code run as a kernel (REKARINA_MESH_EMULATE) took 12 to
// 28 % less of the GPU's time in the places of the benchmark tour at 4K (2026-12-18).
//
// REKARINA_GMEM_CACHE=2 keys the cache on the table entry's range instead of the page, and shares it between all the
// helpers of the module, the 16-byte form (patch 0048) included: Private variables hold the last entry's start, end and
// delta (64-bit, as lo/hi pairs). A call whose address lies in [start, end) and below 2^40 goes straight to the final
// load at address + delta; any other call walks the table as before, checks the range as before and, on a hit, keeps
// the entry. Entries are disjoint and one entry's range maps through one delta, so a hit returns what the walk would.
// Mode 1 keeps the page cache and rewrites only the 4-byte form.
//
// Host-read marks (modes 2 and 3, marks 1): an entry whose range lies in host memory (an imported pool without a VRAM
// mirror, or a partial mirror's pieces without memory: every load crosses PCIe) holds in words 6 and 7 the device
// address of its mark, a word in system memory the table's builder clears (vk_exec_draw.c gmem_snapshot_build); every
// other entry holds 0 there. A walk that ends in a marked entry with the address inside it stores 1 in the word of the
// 64 KiB piece the address lies in: the mark's address + 4 * ((address - start) >> 16), the piece 31 at most (an entry
// in host memory spans 2 MiB at most, the table's split; the low words' difference is the offset). Once the submission
// is done the runtime gives those pieces a mirror (vk_mem_gmem_host_read), so the next table sends those loads to video
// memory. One word per entry made the whole entry resident, up to 2 MiB for a kernel that read a few records of it:
// 100 to 350 MiB more video memory on a 4 GB card (Crisward's GTX 1650, 2.0.11-rc.19), past its budget in the field.
// The walk runs once per range with the cache, so the store is rare (a piece read only through the kept range is marked
// at a later table, when the entry is split around the pieces made resident), and once the range has its mirror its
// entry has no mark. The mark lies in a buffer of the runtime's that no guest address reaches.
// Mode 3 is mode 2 without the cache: the walk at every call, as the translator wrote it, plus the marks (the Turing
// default, hw_policy.c gmem_cache_off).
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

enum {
    O_NAME = 5, O_ENTRY_POINT = 15, O_TYPE_INT = 21, O_TYPE_POINTER = 32, O_CONSTANT = 43, O_FUNCTION = 54, O_FUNCTION_PARAMETER = 55,
    O_FUNCTION_END = 56, O_VARIABLE = 59, O_LOAD = 61, O_STORE = 62, O_ACCESS = 65, O_DECORATE = 71,
    O_COMPOSITE_CONSTRUCT = 80, O_CONVERT_U_TO_PTR = 120, O_BITCAST = 124, O_IADD = 128, O_ISUB = 130, O_IMUL = 132,
    O_LOGICAL_OR = 166, O_LOGICAL_AND = 167, O_LOGICAL_NOT = 168, O_SELECT = 169, O_IEQUAL = 170, O_INOTEQUAL = 171, O_ULESS = 176,
    O_SHR = 194, O_SHL = 196, O_OR = 197, O_AND = 199, O_PHI = 245, O_SELECTION_MERGE = 247, O_LABEL = 248,
    O_BRANCH = 249, O_BRANCH_COND = 250, O_RETURN_VALUE = 254, O_DECORATE_ID = 332, O_DECORATE_STRING = 5632,
    SC_PRIVATE = 6,
    MAX_HELPERS = 4,
    N_INT = 20,
};

// The helper's body as the translator emits it (the light-grid kernel's %70, 2026-12-05): its opcodes from the first
// label to the function's end, and the constants its operands name, in order (an access chain's first index, the
// selects' and the return's zeros included).
static const uint16_t kOps[] = {
    248, 59,  59,  59,  59,  59,  61,  124, 176, 61,  196, 61,  194, 197, 199, 128, 65,  61,  124, 169, 62,  61,
    62,  61,  194, 171, 247, 250, 248, 61,  199, 132, 61,  194, 199, 128, 128, 65,  61,  124, 62,  249, 248, 61,
    132, 62,  61,  128, 65,  61,  124, 62,  61,  124, 61,  124, 176, 61,  61,  124, 170, 61,  124, 61,  128, 65,
    61,  176, 167, 166, 247, 250, 248, 61,  61,  128, 65,  61,  124, 128, 62,  61,  124, 61,  61,  128, 65,  61,
    124, 128, 61,  124, 61,  124, 176, 169, 128, 124, 80,  124, 120, 61,  124, 254, 248, 254};
static const uint32_t kConsts[] = {0x100, 0xb,   0x15, 0x7ffff, 0x10000, 0, 0, 0x1f, 0, 0x7fffffff, 0x200, 0xc, 0x1ff, 0x90000,
                                   0,     0x8,   0x3,  0,       0x2,     0, 0x4, 0,  0x5, 0,        0x1,   0,   0};
enum { N_OPS = sizeof kOps / sizeof *kOps, N_CONSTS = sizeof kConsts / sizeof *kConsts };

// The 16-byte form (translator patch 0048: one walk for a wide load; the light-grid kernel's %70 since 2.0.11): the same
// walk and range check, then the words at +4, +8 and +12 into its three out parameters and the word at +0 returned;
// out of range all four are 0.
static const uint16_t kOps4[] = {
    248, 59,  59,  59,  59,  59,  59,  59,  59,  59,  61,  124, 176, 61,  196, 61,  194, 197, 199, 128, 65,  61,  124, 169,
    62,  61,  62,  61,  194, 171, 247, 250, 248, 61,  199, 132, 61,  194, 199, 128, 128, 65,  61,  124, 62,  249, 248, 61,
    132, 62,  61,  128, 65,  61,  124, 62,  61,  124, 61,  124, 176, 61,  61,  124, 170, 61,  124, 61,  128, 65,  61,  176,
    167, 166, 247, 250, 248, 61,  61,  128, 65,  61,  124, 128, 62,  61,  61,  128, 65,  61,  124, 128, 61,  124, 61,  124,
    176, 169, 128, 62,  61,  128, 62,  61,  124, 61,  61,  124, 61,  124, 176, 169, 128, 124, 80,  124, 120, 61,  124, 62,
    61,  128, 62,  61,  124, 61,  61,  124, 61,  124, 176, 169, 128, 124, 80,  124, 120, 61,  124, 62,  61,  128, 62,  61,
    124, 61,  61,  124, 61,  124, 176, 169, 128, 124, 80,  124, 120, 61,  124, 62,  61,  124, 61,  124, 80,  124, 120, 61,
    124, 254, 248, 62,  62,  62,  254};
static const uint32_t kConsts4[] = {0x100, 0xb, 0x15, 0x7ffff, 0x10000, 0, 0, 0x1f, 0, 0x7fffffff, 0x200, 0xc, 0x1ff,
                                    0x90000, 0, 8, 3, 0, 2, 0, 4, 0, 5, 0, 1, 0, 4, 1, 0, 8, 1, 0, 0xc, 1, 0, 0, 0, 0, 0};
enum { N_OPS4 = sizeof kOps4 / sizeof *kOps4, N_CONSTS4 = sizeof kConsts4 / sizeof *kConsts4 };

typedef struct {
    uint32_t fn, body, end;           // word indices: OpFunction, the body's first label, OpFunctionEnd
    uint32_t kind;                    // 1: a word, the template kOps; 4: 16 bytes, kOps4
    uint32_t p_lo, p_hi, p_out[3];    // the parameters: pointers to lo and hi; the 16-byte form's three outputs
    uint32_t s32, u32, bool_t, uptr, table, c0, v2u, u64, psb;   // types and ids the new body names
    uint32_t mem[4], n_mem;           // the final load's memory operands
} Helper;

// 1 when the instruction names a constant in operand k (the template's rule: result type and id left out, the merges'
// and branches' literals, a load's memory operands and a variable's initializer are not counted)
static int counted(uint32_t op, uint32_t k, uint32_t wc) {
    if (op == O_VARIABLE || op == O_LABEL || op == O_SELECTION_MERGE || op == O_BRANCH_COND || op == O_BRANCH) return 0;
    if (op == O_STORE || op == O_RETURN_VALUE) return k >= 1 && k < (op == O_STORE ? 3u : wc);
    if (op == O_LOAD) return k == 3;
    return k >= 3 && k < wc;
}

// The helper starting at fn (an OpFunction), filled into h: 1 when its body is the template's.
static int match(const uint32_t *w, uint64_t words, uint32_t fn, const uint32_t *cval, const uint8_t *is_const,
                 uint32_t bound, Helper *h) {
    memset(h, 0, sizeof *h);
    h->fn = fn;
    uint32_t i = fn + (w[fn] >> 16), np = 0, par[5] = {0};
    while (i < words && (w[i] & 0xffff) == O_FUNCTION_PARAMETER) {
        if (np < 5) par[np] = w[i + 2];
        np++, i += w[i] >> 16;
    }
    if (np != 2 && np != 5) return 0;
    h->kind = np == 2 ? 1 : 4;
    h->p_lo = par[0], h->p_hi = par[1], h->p_out[0] = par[2], h->p_out[1] = par[3], h->p_out[2] = par[4];
    const uint16_t *tops = np == 2 ? kOps : kOps4;
    const uint32_t *tconsts = np == 2 ? kConsts : kConsts4;
    const uint32_t tn = np == 2 ? N_OPS : N_OPS4, tnc = np == 2 ? N_CONSTS : N_CONSTS4;
    h->body = i, h->s32 = w[fn + 1];
    uint32_t n = 0, nc = 0, ac = 0;
    for (; i < words; i += w[i] >> 16) {
        uint32_t op = w[i] & 0xffff, wc = w[i] >> 16;
        if (!wc || i + wc > words) return 0;
        if (op == O_FUNCTION_END) break;
        if (n >= tn || op != tops[n]) return 0;
        for (uint32_t k = 1; k < wc; k++)
            if (counted(op, k, wc) && w[i + k] < bound && is_const[w[i + k]]) {
                if (nc >= tnc || cval[w[i + k]] != tconsts[nc]) return 0;
                nc++;
            }
        switch (op) {
        case O_ACCESS:   // all six into one table, with the same result type and first index
            if (wc != 6) return 0;
            if (!ac++) h->uptr = w[i + 1], h->table = w[i + 3], h->c0 = w[i + 4];
            else if (w[i + 1] != h->uptr || w[i + 3] != h->table || w[i + 4] != h->c0) return 0;
            break;
        case O_LOAD:
            if (ac == 1 && !h->u32) h->u32 = w[i + 1];   // the first table load, right after the first access chain
            if (wc > 4) {   // a final load through the device address (the 16-byte form's four alike)
                if (wc - 4 > 4 || (h->n_mem && (h->n_mem != wc - 4 || memcmp(h->mem, w + i + 4, (wc - 4) * 4)))) return 0;
                h->n_mem = wc - 4;
                memcpy(h->mem, w + i + 4, (wc - 4) * 4);
            }
            break;
        case O_ULESS:
            h->bool_t = w[i + 1];
            break;
        case O_COMPOSITE_CONSTRUCT:
            h->v2u = w[i + 1];
            break;
        case O_CONVERT_U_TO_PTR:
            h->psb = w[i + 1];
            break;
        case O_BITCAST:
            if (n + 1 < tn && tops[n + 1] == O_CONVERT_U_TO_PTR) h->u64 = w[i + 1];
            break;
        }
        n++;
    }
    if (n != tn || nc != tnc || ac != 6 || i >= words || !h->u32 || !h->bool_t || !h->v2u || !h->psb || !h->u64)
        return 0;
    h->end = i;
    return 1;
}

typedef struct {
    uint32_t *w;
    uint64_t n, cap;
    int bad;
} Out;

static void put(Out *o, const uint32_t *v, uint32_t n) {
    if (o->bad) return;
    if (o->n + n > o->cap) {
        uint64_t c = o->cap * 2 + n + 256;
        uint32_t *p = realloc(o->w, c * 4);
        if (!p) {
            o->bad = 1;
            return;
        }
        o->w = p, o->cap = c;
    }
    memcpy(o->w + o->n, v, n * 4);
    o->n += n;
}

static void ins(Out *o, uint32_t op, uint32_t n, const uint32_t *args) {
    uint32_t head = (n + 1) << 16 | op;
    put(o, &head, 1);
    put(o, args, n);
}
#define I(o, op, ...) ins(o, op, sizeof((uint32_t[]){__VA_ARGS__}) / 4, (uint32_t[]){__VA_ARGS__})

// The constants and variables one helper's new body names.
typedef struct {
    uint32_t c[N_INT];   // int: 12 11 21 524287 65536 0 31 0x7fffffff 512 511 589824 8 2 3 4 5 -1 1 6 7
    uint32_t cu[10];     // uint: 256 1 0 4 8 12 0xffffffff 16 31 2
    uint32_t v[6];       // Private. Mode 1: hi, page (int), the entry's words 2 to 5 (uint). Mode 2, shared by every
                         // helper of the module: the entry's start, end and delta, low word first (uint)
} Ids;
static const uint32_t kUint[10] = {256, 1, 0, 4, 8, 12, 0xffffffffu, 16, 31, 2};
enum { U256, U1, U0, U4, U8, U12, UMAX, U16, U31, U2, N_UINT };
static const uint32_t kInt[N_INT] = {12, 11, 21, 524287, 65536, 0, 31, 0x7fffffff, 512, 511, 589824, 8, 2, 3, 4, 5,
                                     0xffffffffu, 1, 6, 7};
enum { C12, C11, C21, C7FFFF, C10000, C0, C31, C7FFFFFFF, C512, C511, C90000, C8, C2, C3, C4, C5, CM1, C1, C6, C7 };

static void body(Out *o, const Helper *h, const Ids *d, uint32_t *next) {
    uint32_t id = *next;
#define N (id++)
    const uint32_t S = h->s32, U = h->u32, B = h->bool_t;
    const uint32_t L0 = N, Lmiss = N, Ll2 = N, Lw = N, Lm = N, Lld = N, Lout = N;
    const uint32_t lo = N, hi = N, pg = N, chi = N, cpg = N, e1b = N, e2b = N, hit = N;
    I(o, O_LABEL, L0);
    I(o, O_LOAD, S, lo, h->p_lo);
    I(o, O_LOAD, S, hi, h->p_hi);
    I(o, O_SHR, S, pg, lo, d->c[C12]);
    I(o, O_LOAD, S, chi, d->v[0]);
    I(o, O_LOAD, S, cpg, d->v[1]);
    I(o, O_IEQUAL, B, e1b, hi, chi);
    I(o, O_IEQUAL, B, e2b, pg, cpg);
    I(o, O_LOGICAL_AND, B, hit, e1b, e2b);
    I(o, O_SELECTION_MERGE, Lm, 0);
    I(o, O_BRANCH_COND, hit, Lm, Lmiss);
    // the miss: the table walk as the translator wrote it, and the entry's words into the cache
    const uint32_t hiu = N, ok = N, a = N, b = N, c = N, dd = N, i1 = N, p1 = N, v1 = N, l1 = N, e1 = N, top = N, two = N;
    I(o, O_LABEL, Lmiss);
    I(o, O_BITCAST, U, hiu, hi);
    I(o, O_ULESS, B, ok, hiu, d->cu[0]);
    I(o, O_SHL, S, a, hi, d->c[C11]);
    I(o, O_SHR, S, b, lo, d->c[C21]);
    I(o, O_OR, S, c, a, b);
    I(o, O_AND, S, dd, c, d->c[C7FFFF]);
    I(o, O_IADD, S, i1, dd, d->c[C10000]);
    I(o, O_ACCESS, h->uptr, p1, h->table, h->c0, i1);
    I(o, O_LOAD, U, v1, p1);
    I(o, O_BITCAST, S, l1, v1);
    I(o, O_SELECT, S, e1, ok, l1, d->c[C0]);
    I(o, O_SHR, S, top, e1, d->c[C31]);
    I(o, O_INOTEQUAL, B, two, top, d->c[C0]);
    I(o, O_SELECTION_MERGE, Lw, 0);
    I(o, O_BRANCH_COND, two, Ll2, Lw);
    const uint32_t m = N, mm = N, qq = N, r = N, i2 = N, p2 = N, v2 = N, e2 = N;
    I(o, O_LABEL, Ll2);
    I(o, O_AND, S, m, e1, d->c[C7FFFFFFF]);
    I(o, O_IMUL, S, mm, m, d->c[C512]);
    I(o, O_AND, S, qq, pg, d->c[C511]);
    I(o, O_IADD, S, r, mm, qq);
    I(o, O_IADD, S, i2, r, d->c[C90000]);
    I(o, O_ACCESS, h->uptr, p2, h->table, h->c0, i2);
    I(o, O_LOAD, U, v2, p2);
    I(o, O_BITCAST, S, e2, v2);
    I(o, O_BRANCH, Lw);
    const uint32_t e = N, base = N;
    I(o, O_LABEL, Lw);
    I(o, O_PHI, S, e, e1, Lmiss, e2, Ll2);
    I(o, O_IMUL, S, base, e, d->c[C8]);
    uint32_t wv[4];
    for (int k = 0; k < 4; k++) {
        const uint32_t j = N, q = N;
        wv[k] = N;
        I(o, O_IADD, S, j, base, d->c[C2 + k]);
        I(o, O_ACCESS, h->uptr, q, h->table, h->c0, j);
        I(o, O_LOAD, U, wv[k], q);
    }
    I(o, O_STORE, d->v[0], hi);
    I(o, O_STORE, d->v[1], pg);
    for (int k = 0; k < 4; k++) I(o, O_STORE, d->v[2 + k], wv[k]);
    I(o, O_BRANCH, Lm);
    // both: the range check and the load, with the cached words
    const uint32_t x2 = N, x3 = N, x4 = N, x5 = N, hu = N, lu = N, lt = N, eq = N, lt2 = N, an = N, in = N;
    I(o, O_LABEL, Lm);
    I(o, O_LOAD, U, x2, d->v[2]);
    I(o, O_LOAD, U, x3, d->v[3]);
    I(o, O_LOAD, U, x4, d->v[4]);
    I(o, O_LOAD, U, x5, d->v[5]);
    I(o, O_BITCAST, U, hu, hi);
    I(o, O_BITCAST, U, lu, lo);
    I(o, O_ULESS, B, lt, hu, x3);
    I(o, O_IEQUAL, B, eq, hu, x3);
    I(o, O_ULESS, B, lt2, lu, x2);
    I(o, O_LOGICAL_AND, B, an, eq, lt2);
    I(o, O_LOGICAL_OR, B, in, lt, an);
    I(o, O_SELECTION_MERGE, Lout, 0);
    I(o, O_BRANCH_COND, in, Lld, Lout);
    const uint32_t alo = N, ah0 = N, cy = N, cyi = N, ahi = N, vv = N, u64 = N, ptr = N, val = N, res = N;
    I(o, O_LABEL, Lld);
    I(o, O_IADD, U, alo, lu, x4);
    I(o, O_IADD, U, ah0, hu, x5);
    I(o, O_ULESS, B, cy, alo, lu);
    I(o, O_SELECT, U, cyi, cy, d->cu[1], d->cu[2]);
    I(o, O_IADD, U, ahi, ah0, cyi);
    I(o, O_COMPOSITE_CONSTRUCT, h->v2u, vv, alo, ahi);
    I(o, O_BITCAST, h->u64, u64, vv);
    I(o, O_CONVERT_U_TO_PTR, h->psb, ptr, u64);
    {
        uint32_t lw[7] = {U, val, ptr};
        memcpy(lw + 3, h->mem, h->n_mem * 4);
        ins(o, O_LOAD, 3 + h->n_mem, lw);
    }
    I(o, O_BITCAST, S, res, val);
    I(o, O_RETURN_VALUE, res);
    I(o, O_LABEL, Lout);
    I(o, O_RETURN_VALUE, d->c[C0]);
#undef N
    *next = id;
}

// Mode 2: the walk keyed by the entry's range. The table's entries are disjoint ranges of guest addresses (vk_exec_draw.c
// "NVN2 global memory at loaded addresses": words 0-1 start, 2-3 end, 4-5 delta) and the index gives a page the entry
// that holds it (no entry boundary falls inside a page: the table's log line counts them, 0 in every log so far), so
// an address inside the last entry found [start, end) and below 2^40 (the index's reach) walks to that entry again. The
// helper therefore keeps that entry's six words per invocation, shared by all the module's helpers, and skips the walk
// and the entry's loads for any address in its range: a kernel reading many records of one buffer through one pointer
// walks once instead of once per record (the light-grid kernel's ~95 indexed loads of one array; the page cache of
// mode 1 missed whenever a record sat on another 4 KiB page). Out of range the walk runs as the translator wrote it,
// and its entry replaces the kept one when the address lies in it. The loads and the result are the original's.
// keep 0 (mode 3): never a hit (an unsigned compare against 0), and the walk's entry is not kept. marks 1: the
// host-read mark (above).
static void body2(Out *o, const Helper *h, const Ids *d, uint32_t *next, int keep, int marks) {
    uint32_t id = *next;
#define N (id++)
    const uint32_t S = h->s32, U = h->u32, B = h->bool_t;
    const uint32_t L0 = N, Lmiss = N, Ll2 = N, Lw = N, Lst = N, Ls = N, Lm = N, Lld = N, Lout = N, Lmk = N, Lmk2 = N;
    // the test against the kept range
    const uint32_t lo = N, hi = N, lu = N, hu = N;
    uint32_t k[6];
    for (int j = 0; j < 6; j++) k[j] = N;
    I(o, O_LABEL, L0);
    I(o, O_LOAD, S, lo, h->p_lo);
    I(o, O_LOAD, S, hi, h->p_hi);
    I(o, O_BITCAST, U, lu, lo);
    I(o, O_BITCAST, U, hu, hi);
    for (int j = 0; j < 6; j++) I(o, O_LOAD, U, k[j], d->v[j]);
    // inside [start, end) as 64-bit numbers: not below start, below end; and hi below 256 (2^40)
    const uint32_t a1 = N, a2 = N, a3 = N, a4 = N, below = N, nb = N, b1 = N, b2 = N, b3 = N, b4 = N, lt = N, okh = N,
                   h1 = N, hit = N;
    I(o, O_ULESS, B, a1, hu, k[1]);
    I(o, O_IEQUAL, B, a2, hu, k[1]);
    I(o, O_ULESS, B, a3, lu, k[0]);
    I(o, O_LOGICAL_AND, B, a4, a2, a3);
    I(o, O_LOGICAL_OR, B, below, a1, a4);
    I(o, O_LOGICAL_NOT, B, nb, below);
    I(o, O_ULESS, B, b1, hu, k[3]);
    I(o, O_IEQUAL, B, b2, hu, k[3]);
    I(o, O_ULESS, B, b3, lu, k[2]);
    I(o, O_LOGICAL_AND, B, b4, b2, b3);
    I(o, O_LOGICAL_OR, B, lt, b1, b4);
    I(o, O_ULESS, B, okh, hu, d->cu[U256]);
    I(o, O_LOGICAL_AND, B, h1, nb, lt);
    if (keep) I(o, O_LOGICAL_AND, B, hit, h1, okh);
    else I(o, O_ULESS, B, hit, hu, d->cu[U0]);   // false
    I(o, O_SELECTION_MERGE, Lm, 0);
    I(o, O_BRANCH_COND, hit, Lm, Lmiss);
    // the miss: the table walk as the translator wrote it
    const uint32_t ok = N, sa = N, sb = N, sc = N, sd = N, i1 = N, p1 = N, v1 = N, l1 = N, e1 = N, top = N, two = N;
    I(o, O_LABEL, Lmiss);
    I(o, O_ULESS, B, ok, hu, d->cu[U256]);
    I(o, O_SHL, S, sa, hi, d->c[C11]);
    I(o, O_SHR, S, sb, lo, d->c[C21]);
    I(o, O_OR, S, sc, sa, sb);
    I(o, O_AND, S, sd, sc, d->c[C7FFFF]);
    I(o, O_IADD, S, i1, sd, d->c[C10000]);
    I(o, O_ACCESS, h->uptr, p1, h->table, h->c0, i1);
    I(o, O_LOAD, U, v1, p1);
    I(o, O_BITCAST, S, l1, v1);
    I(o, O_SELECT, S, e1, ok, l1, d->c[C0]);
    I(o, O_SHR, S, top, e1, d->c[C31]);
    I(o, O_INOTEQUAL, B, two, top, d->c[C0]);
    I(o, O_SELECTION_MERGE, Lw, 0);
    I(o, O_BRANCH_COND, two, Ll2, Lw);
    const uint32_t pg = N, m = N, mm = N, qq = N, r = N, i2 = N, p2 = N, v2 = N, e2 = N;
    I(o, O_LABEL, Ll2);
    I(o, O_SHR, S, pg, lo, d->c[C12]);
    I(o, O_AND, S, m, e1, d->c[C7FFFFFFF]);
    I(o, O_IMUL, S, mm, m, d->c[C512]);
    I(o, O_AND, S, qq, pg, d->c[C511]);
    I(o, O_IADD, S, r, mm, qq);
    I(o, O_IADD, S, i2, r, d->c[C90000]);
    I(o, O_ACCESS, h->uptr, p2, h->table, h->c0, i2);
    I(o, O_LOAD, U, v2, p2);
    I(o, O_BITCAST, S, e2, v2);
    I(o, O_BRANCH, Lw);
    // the entry's six words, the original's range check (below end), and whether the address lies in the entry
    const uint32_t e = N, base = N;
    I(o, O_LABEL, Lw);
    I(o, O_PHI, S, e, e1, Lmiss, e2, Ll2);
    I(o, O_IMUL, S, base, e, d->c[C8]);
    uint32_t wv[6];
    for (int j = 0; j < 6; j++) {
        const uint32_t jj = N, q = N;
        wv[j] = N;
        if (j) I(o, O_IADD, S, jj, base, d->c[j == 1 ? C1 : C2 + j - 2]);   // + 1 .. 5
        I(o, O_ACCESS, h->uptr, q, h->table, h->c0, j ? jj : base);
        I(o, O_LOAD, U, wv[j], q);
    }
    const uint32_t c1 = N, c2 = N, c3 = N, c4 = N, in = N, s1 = N, s2 = N, s3 = N, s4 = N, sbel = N, sin = N, st = N;
    I(o, O_ULESS, B, c1, hu, wv[3]);
    I(o, O_IEQUAL, B, c2, hu, wv[3]);
    I(o, O_ULESS, B, c3, lu, wv[2]);
    I(o, O_LOGICAL_AND, B, c4, c2, c3);
    I(o, O_LOGICAL_OR, B, in, c1, c4);
    I(o, O_ULESS, B, s1, hu, wv[1]);
    I(o, O_IEQUAL, B, s2, hu, wv[1]);
    I(o, O_ULESS, B, s3, lu, wv[0]);
    I(o, O_LOGICAL_AND, B, s4, s2, s3);
    I(o, O_LOGICAL_OR, B, sbel, s1, s4);
    I(o, O_LOGICAL_NOT, B, sin, sbel);
    I(o, O_LOGICAL_AND, B, st, in, sin);
    I(o, O_SELECTION_MERGE, Ls, 0);
    I(o, O_BRANCH_COND, st, Lst, Ls);
    I(o, O_LABEL, Lst);
    if (keep)
        for (int j = 0; j < 6; j++) I(o, O_STORE, d->v[j], wv[j]);
    if (marks) {   // words 6 and 7: the mark's address, 0 when the range lies in video memory
        const uint32_t j6 = N, q6 = N, w6 = N, j7 = N, q7 = N, w7 = N, any = N, host = N;
        I(o, O_IADD, S, j6, base, d->c[C6]);
        I(o, O_ACCESS, h->uptr, q6, h->table, h->c0, j6);
        I(o, O_LOAD, U, w6, q6);
        I(o, O_IADD, S, j7, base, d->c[C7]);
        I(o, O_ACCESS, h->uptr, q7, h->table, h->c0, j7);
        I(o, O_LOAD, U, w7, q7);
        I(o, O_OR, U, any, w6, w7);
        I(o, O_INOTEQUAL, B, host, any, d->cu[U0]);
        I(o, O_SELECTION_MERGE, Lmk2, 0);
        I(o, O_BRANCH_COND, host, Lmk, Lmk2);
        I(o, O_LABEL, Lmk);
        {   // the piece's word: words 6-7 + 4 * min((lo - start) >> 16, 31), the carry into the high word kept
            const uint32_t off = N, pc = N, small = N, pi = N, by = N, mlo = N, mcy = N, mcyi = N, mhi = N;
            I(o, O_ISUB, U, off, lu, wv[0]);
            I(o, O_SHR, U, pc, off, d->cu[U16]);
            I(o, O_ULESS, B, small, pc, d->cu[U31]);
            I(o, O_SELECT, U, pi, small, pc, d->cu[U31]);
            I(o, O_SHL, U, by, pi, d->cu[U2]);
            I(o, O_IADD, U, mlo, w6, by);
            I(o, O_ULESS, B, mcy, mlo, w6);
            I(o, O_SELECT, U, mcyi, mcy, d->cu[U1], d->cu[U0]);
            I(o, O_IADD, U, mhi, w7, mcyi);
            const uint32_t mv = N, m64 = N, mp = N;
            I(o, O_COMPOSITE_CONSTRUCT, h->v2u, mv, mlo, mhi);
            I(o, O_BITCAST, h->u64, m64, mv);
            I(o, O_CONVERT_U_TO_PTR, h->psb, mp, m64);
            uint32_t sw[6] = {mp, d->cu[U1]};
            memcpy(sw + 2, h->mem, h->n_mem * 4);   // the final load's memory operands (Aligned 4)
            ins(o, O_STORE, 2 + h->n_mem, sw);
        }
        I(o, O_BRANCH, Lmk2);
        I(o, O_LABEL, Lmk2);
    }
    I(o, O_BRANCH, Ls);
    I(o, O_LABEL, Ls);
    I(o, O_BRANCH, Lm);
    // both: the load (or loads) at address + delta when in range, else 0
    const uint32_t good = N, dlo = N, dhi = N;
    I(o, O_LABEL, Lm);
    I(o, O_PHI, B, good, hit, L0, in, Ls);
    I(o, O_PHI, U, dlo, k[4], L0, wv[4], Ls);
    I(o, O_PHI, U, dhi, k[5], L0, wv[5], Ls);
    I(o, O_SELECTION_MERGE, Lout, 0);
    I(o, O_BRANCH_COND, good, Lld, Lout);
    const uint32_t alo = N, ah0 = N, cy = N, cyi = N, ahi = N;
    I(o, O_LABEL, Lld);
    I(o, O_IADD, U, alo, lu, dlo);
    I(o, O_IADD, U, ah0, hu, dhi);
    I(o, O_ULESS, B, cy, alo, lu);
    I(o, O_SELECT, U, cyi, cy, d->cu[U1], d->cu[U0]);
    I(o, O_IADD, U, ahi, ah0, cyi);
    // one word through the device address (lo, hi) of the original's types and memory operands
#define LOAD_AT(xlo, xhi, val)                                                                                            \
    do {                                                                                                                  \
        const uint32_t vv_ = N, u64_ = N, ptr_ = N;                                                                       \
        I(o, O_COMPOSITE_CONSTRUCT, h->v2u, vv_, xlo, xhi);                                                               \
        I(o, O_BITCAST, h->u64, u64_, vv_);                                                                               \
        I(o, O_CONVERT_U_TO_PTR, h->psb, ptr_, u64_);                                                                     \
        uint32_t lw_[7] = {U, val, ptr_};                                                                                 \
        memcpy(lw_ + 3, h->mem, h->n_mem * 4);                                                                            \
        ins(o, O_LOAD, 3 + h->n_mem, lw_);                                                                                \
    } while (0)
    if (h->kind == 4)   // the words at +4, +8 and +12 into the outputs, each address carried as the original does
        for (int j = 0; j < 3; j++) {
            const uint32_t xl = N, xc = N, xci = N, xh = N, xv = N, xs = N;
            I(o, O_IADD, U, xl, alo, d->cu[U4 + j]);
            I(o, O_ULESS, B, xc, xl, alo);
            I(o, O_SELECT, U, xci, xc, d->cu[U1], d->cu[U0]);
            I(o, O_IADD, U, xh, ahi, xci);
            LOAD_AT(xl, xh, xv);
            I(o, O_BITCAST, S, xs, xv);
            I(o, O_STORE, h->p_out[j], xs);
        }
    const uint32_t val = N, res = N;
    LOAD_AT(alo, ahi, val);
#undef LOAD_AT
    I(o, O_BITCAST, S, res, val);
    I(o, O_RETURN_VALUE, res);
    I(o, O_LABEL, Lout);
    if (h->kind == 4)
        for (int j = 0; j < 3; j++) I(o, O_STORE, h->p_out[j], d->c[C0]);
    I(o, O_RETURN_VALUE, d->c[C0]);
#undef N
    *next = id;
}

// Mode 4: the walk without a branch (vk_pipeline.c gmem_flat_mode). The translator's walk has two or three, and a driver
// waits for every load before it: a plant's kernel walks the table 137 times a vertex, four or five loads one behind the
// other each time, and one walk behind the other. In one block the loads of walks that do not depend on each other go out
// together. The second level is read always (the first level's word again where the piece is not split), the entry's
// four words in one go, and an address in no range reads a word of zeros instead, whose address the table keeps in words 4
// and 5 of its empty entry 0 (vk_exec_draw.c gmem_fill).
// A kernel that mostly finds the range it found last is better off with the cache of mode 2, whose hits need one load where
// this needs four in a row: the light-grid kernel took 0.14 to 0.20 ms a dispatch with it on an RTX 5070 and 0.52 this way
// (4K, 2026-12-29), though the statistics of a driver, which count every branch as taken, say the opposite.
static void body4(Out *o, const Helper *h, const Ids *d, uint32_t *next) {
    uint32_t id = *next;
#define N (id++)
    const uint32_t S = h->s32, U = h->u32, B = h->bool_t;
    const uint32_t L0 = N, lo = N, hi = N, lu = N, hu = N, ok = N, sa = N, sb = N, sc = N, sd = N, i1 = N, p1 = N, v1 = N, l1 = N,
                   e1 = N, top = N, two = N, pg = N, m = N, mm = N, qq = N, r = N, i2 = N, at = N, p2 = N, v2 = N, e2 = N, e = N;
    I(o, O_LABEL, L0);
    I(o, O_LOAD, S, lo, h->p_lo);
    I(o, O_LOAD, S, hi, h->p_hi);
    I(o, O_BITCAST, U, lu, lo);
    I(o, O_BITCAST, U, hu, hi);
    I(o, O_ULESS, B, ok, hu, d->cu[U256]);
    I(o, O_SHL, S, sa, hi, d->c[C11]);
    I(o, O_SHR, S, sb, lo, d->c[C21]);
    I(o, O_OR, S, sc, sa, sb);
    I(o, O_AND, S, sd, sc, d->c[C7FFFF]);
    I(o, O_IADD, S, i1, sd, d->c[C10000]);
    I(o, O_ACCESS, h->uptr, p1, h->table, h->c0, i1);
    I(o, O_LOAD, U, v1, p1);
    I(o, O_BITCAST, S, l1, v1);
    I(o, O_SELECT, S, e1, ok, l1, d->c[C0]);
    I(o, O_SHR, S, top, e1, d->c[C31]);
    I(o, O_INOTEQUAL, B, two, top, d->c[C0]);
    I(o, O_SHR, S, pg, lo, d->c[C12]);
    I(o, O_AND, S, m, e1, d->c[C7FFFFFFF]);
    I(o, O_IMUL, S, mm, m, d->c[C512]);
    I(o, O_AND, S, qq, pg, d->c[C511]);
    I(o, O_IADD, S, r, mm, qq);
    I(o, O_IADD, S, i2, r, d->c[C90000]);
    I(o, O_SELECT, S, at, two, i2, i1);
    I(o, O_ACCESS, h->uptr, p2, h->table, h->c0, at);
    I(o, O_LOAD, U, v2, p2);
    I(o, O_BITCAST, S, e2, v2);
    I(o, O_SELECT, S, e, ok, e2, d->c[C0]);
    const uint32_t base = N;
    I(o, O_IMUL, S, base, e, d->c[C8]);
    uint32_t wv[4];
    for (int j = 0; j < 4; j++) {
        const uint32_t jj = N, q = N;
        wv[j] = N;
        I(o, O_IADD, S, jj, base, d->c[C2 + j]);
        I(o, O_ACCESS, h->uptr, q, h->table, h->c0, jj);
        I(o, O_LOAD, U, wv[j], q);
    }
    const uint32_t c1 = N, c2 = N, c3 = N, c4 = N, in = N, alo0 = N, ah0 = N, cy = N, cyi = N, ahi0 = N;
    I(o, O_ULESS, B, c1, hu, wv[1]);
    I(o, O_IEQUAL, B, c2, hu, wv[1]);
    I(o, O_ULESS, B, c3, lu, wv[0]);
    I(o, O_LOGICAL_AND, B, c4, c2, c3);
    I(o, O_LOGICAL_OR, B, in, c1, c4);
    I(o, O_IADD, U, alo0, lu, wv[2]);
    I(o, O_IADD, U, ah0, hu, wv[3]);
    I(o, O_ULESS, B, cy, alo0, lu);
    I(o, O_SELECT, U, cyi, cy, d->cu[U1], d->cu[U0]);
    I(o, O_IADD, U, ahi0, ah0, cyi);
    const uint32_t q4 = N, q5 = N, plo = N, phi = N, alo = N, ahi = N;
    I(o, O_ACCESS, h->uptr, q4, h->table, h->c0, d->c[C4]);
    I(o, O_LOAD, U, plo, q4);
    I(o, O_ACCESS, h->uptr, q5, h->table, h->c0, d->c[C5]);
    I(o, O_LOAD, U, phi, q5);
    I(o, O_SELECT, U, alo, in, alo0, plo);
    I(o, O_SELECT, U, ahi, in, ahi0, phi);
    const int words = h->kind == 4 ? 4 : 1;
    uint32_t res = 0;
    for (int j = words - 1; j >= 0; j--) {   // the words at +12, +8 and +4 into the outputs, the one at +0 returned
        uint32_t xl = alo, xh = ahi;
        if (j) {
            const uint32_t xc = N, xci = N;
            xl = N, xh = N;
            I(o, O_IADD, U, xl, alo, d->cu[U4 + j - 1]);
            I(o, O_ULESS, B, xc, xl, alo);
            I(o, O_SELECT, U, xci, xc, d->cu[U1], d->cu[U0]);
            I(o, O_IADD, U, xh, ahi, xci);
        }
        const uint32_t vv = N, u64 = N, ptr = N, val = N, x = N;
        I(o, O_COMPOSITE_CONSTRUCT, h->v2u, vv, xl, xh);
        I(o, O_BITCAST, h->u64, u64, vv);
        I(o, O_CONVERT_U_TO_PTR, h->psb, ptr, u64);
        uint32_t lw[7] = {U, val, ptr};
        memcpy(lw + 3, h->mem, h->n_mem * 4);
        ins(o, O_LOAD, 3 + h->n_mem, lw);
        I(o, O_BITCAST, S, x, val);
        if (j) I(o, O_STORE, h->p_out[j - 1], x);
        else res = x;
    }
    I(o, O_RETURN_VALUE, res);
#undef N
    *next = id;
}

// mode 1: the page cache of the one-word helper; mode 2: the range cache of both forms (body2), one for the module;
// mode 3: both forms walking at every call (body2 without the cache); mode 4: that without a branch (body4). marks: the
// host-read marks (modes 2 and 3).
uint32_t *spv_gmem_cache(const uint32_t *w, uint64_t words, uint64_t *nw, int *helpers, int mode, int marks) {
    *helpers = 0;
    if (mode < 1 || mode > 4 || words < 5 || w[0] != 0x07230203u || w[1] > 0x00010600u) return NULL;
    const int v14 = w[1] >= 0x00010400u;   // entry points list every global they use
    uint32_t newvars[6 * MAX_HELPERS];
    int nnew = 0;
    const uint32_t bound = w[3];
    uint32_t *cval = calloc(bound, 4);
    uint8_t *is_const = calloc(bound, 1), *dead = calloc(bound, 1);
    Helper h[MAX_HELPERS];
    int nh = 0;
    uint32_t first_fn = 0, ptr_priv_s = 0, ptr_priv_u = 0, int_signed[2] = {0, 0};
    uint32_t *out_w = NULL;
    if (!cval || !is_const || !dead) goto done;
    for (uint64_t i = 5; i < words;) {
        uint32_t op = w[i] & 0xffff, wc = w[i] >> 16;
        if (!wc || i + wc > words) goto done;
        if (op == O_CONSTANT && wc == 4 && w[i + 2] < bound) cval[w[i + 2]] = w[i + 3], is_const[w[i + 2]] = 1;
        if (op == O_TYPE_INT && wc == 4 && w[i + 2] == 32) int_signed[w[i + 3] ? 1 : 0] = w[i + 1];
        if (op == O_FUNCTION && !first_fn) first_fn = (uint32_t)i;
        i += wc;
    }
    // constants of another type than 32-bit integers do not count
    for (uint64_t i = 5; i < first_fn; i += w[i] >> 16)
        if ((w[i] & 0xffff) == O_CONSTANT && (w[i + 1] != int_signed[0] && w[i + 1] != int_signed[1]) && w[i + 2] < bound)
            is_const[w[i + 2]] = 0;
    for (uint64_t i = first_fn; i < words && nh < MAX_HELPERS; i += w[i] >> 16)
        if ((w[i] & 0xffff) == O_FUNCTION && w[i + 1] == int_signed[1] &&
            match(w, words, (uint32_t)i, cval, is_const, bound, &h[nh]) && (mode >= 2 || h[nh].kind == 1))
            nh++;
    if (!nh) goto done;
    for (int k = 0; k < nh; k++)   // the old bodies' ids: their names and decorations go
        for (uint32_t i = h[k].body; i < h[k].end; i += w[i] >> 16) {
            uint32_t op = w[i] & 0xffff;
            uint32_t r = op == O_LABEL ? w[i + 1] : op == O_STORE || op == O_SELECTION_MERGE || op == O_BRANCH ||
                                                            op == O_BRANCH_COND || op == O_RETURN_VALUE ? 0 : w[i + 2];
            if (r && r < bound) dead[r] = 1;
        }
    for (uint64_t i = 5; i < first_fn; i += w[i] >> 16) {
        uint32_t op = w[i] & 0xffff;
        if (op == O_TYPE_POINTER && w[i + 2] == SC_PRIVATE) {
            if (w[i + 3] == int_signed[1]) ptr_priv_s = w[i + 1];
            if (w[i + 3] == h[0].u32) ptr_priv_u = w[i + 1];
        }
    }
    {
        Out o = {0};
        uint32_t next = bound;
        put(&o, w, 5);
        Ids ids[MAX_HELPERS];
        for (uint64_t i = 5; i < words;) {
            uint32_t op = w[i] & 0xffff, wc = w[i] >> 16;
            if (i == first_fn) {   // the new types, constants and variables, before the first function
                if (!ptr_priv_s) ptr_priv_s = next++, I(&o, O_TYPE_POINTER, ptr_priv_s, SC_PRIVATE, h[0].s32);
                if (!ptr_priv_u) ptr_priv_u = next++, I(&o, O_TYPE_POINTER, ptr_priv_u, SC_PRIVATE, h[0].u32);
                uint32_t shared[6] = {0};
                for (int k = 0; k < nh; k++) {
                    for (int c = 0; c < N_INT; c++) ids[k].c[c] = next++, I(&o, O_CONSTANT, h[k].s32, ids[k].c[c], kInt[c]);
                    for (int c = 0; c < N_UINT; c++) ids[k].cu[c] = next++, I(&o, O_CONSTANT, h[k].u32, ids[k].cu[c], kUint[c]);
                    if (mode == 1)   // never hit before the first walk: the page (lo >> 12, under 2^20) starts at -1
                        for (int v = 0; v < 6; v++)
                            ids[k].v[v] = next++, I(&o, O_VARIABLE, v < 2 ? ptr_priv_s : ptr_priv_u, ids[k].v[v], SC_PRIVATE,
                                                   v < 2 ? ids[k].c[CM1] : ids[k].cu[U0]),
                            newvars[nnew++] = ids[k].v[v];
                    else if (mode < 4) {   // one range for the module, empty at first: start 2^64 - 1, end 0
                        if (!k)
                            for (int v = 0; v < 6; v++)
                                shared[v] = next++, I(&o, O_VARIABLE, ptr_priv_u, shared[v], SC_PRIVATE,
                                                      v < 2 ? ids[0].cu[UMAX] : ids[0].cu[U0]),
                                newvars[nnew++] = shared[v];
                        memcpy(ids[k].v, shared, sizeof shared);
                    }
                }
            }
            int k = -1;
            for (int j = 0; j < nh; j++)
                if (i == h[j].body) k = j;
            if (k >= 0) {   // a helper's body: the new one in place of the old
                if (mode == 1) body(&o, &h[k], &ids[k], &next);
                else if (mode == 4) body4(&o, &h[k], &ids[k], &next);
                else body2(&o, &h[k], &ids[k], &next, mode == 2, marks);
                i = h[k].end;
                continue;
            }
            int drop = (op == O_NAME || op == O_DECORATE || op == O_DECORATE_ID || op == O_DECORATE_STRING) && wc >= 2 &&
                       w[i + 1] < bound && dead[w[i + 1]];
            if (!drop) put(&o, w + i, wc);
            i += wc;
        }
        if (o.bad) {
            free(o.w);
            goto done;
        }
        o.w[3] = next;
        if (v14 && nnew) {   // the entry points (before the first function) with the new variables in their interfaces
            uint32_t *x = malloc(((size_t)o.n + 16 * (size_t)nnew) * 4);
            if (!x) {
                free(o.w);
                goto done;
            }
            uint64_t n = 5, j = 5;
            memcpy(x, o.w, 20);
            int in_fns = 0;
            while (j < o.n) {
                uint32_t op = o.w[j] & 0xffff, wc = o.w[j] >> 16;
                if (!wc || j + wc > o.n) {
                    free(x), free(o.w);
                    goto done;
                }
                if (op == O_FUNCTION) in_fns = 1;
                memcpy(x + n, o.w + j, (size_t)wc * 4);
                if (op == O_ENTRY_POINT && !in_fns && wc + nnew < 0x10000) {
                    memcpy(x + n + wc, newvars, (size_t)nnew * 4);
                    x[n] = (wc + (uint32_t)nnew) << 16 | op;
                    n += (uint64_t)nnew;
                }
                n += wc, j += wc;
            }
            free(o.w);
            o.w = x, o.n = n;
        }
        out_w = o.w, *nw = o.n, *helpers = nh;
    }
done:
    free(cval), free(is_const), free(dead);
    return out_w;
}
