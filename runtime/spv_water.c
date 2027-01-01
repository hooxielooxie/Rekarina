// The water volumes' composition pass reads two of its pictures texel by texel.
//
// Before the scene is lit, a fragment program puts the water volumes seen from the camera into one picture: for each
// pixel the depth of a volume's front face, the depth of its back face and the volume's properties, which it looks up in
// a storage buffer by the volume's number. The number and the front depth come from two pictures drawn just before, of
// the pass's own size. The program reads them with a filtering sampler at a coordinate a vertex shader made. Where the
// interpolated coordinate is not quite the texel's middle, the filter mixes in the neighbour, and at the rim of a volume
// the neighbour is empty: the number comes out between two volumes, another entry of the table is used, and thin red
// glowing lines stand along the water's edge. Drivers differ in how exactly they interpolate, so some players see the
// lines at every shore (Radeon on Linux, the Steam Deck) and others never do.
//
// gfx_spv_water_fetch turns those two reads into fetches of the texel the coordinate lies in; the other two pictures
// (the back faces' depth and the refraction's offsets) stay filtered. The cause and which two reads they are were found
// by the Longshot project (water_volume_pass.h, #4366; GPL-3.0, read for behaviour), which fetches at the pixel's own
// position in the translator. Here the module is edited, so no shader is translated again.
//
// The program is known by its shape, as its input id differs with the state it is drawn in: a fragment shader with an
// input interpolated linearly on the screen, a storage buffer, and four reads of plain 2D pictures and no other. Of
// those reads one's red value is only rounded and kept (the number) and one's red value is only kept (the depth), both
// in one basic block. A module that fits less than exactly is left as it is.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "gfx.h"

enum {
    O_ENTRY = 15, O_CAPABILITY = 17, O_TYPE_INT = 21, O_TYPE_FLOAT = 22, O_TYPE_VECTOR = 23, O_TYPE_IMAGE = 25,
    O_TYPE_SAMPLED_IMAGE = 27, O_CONSTANT = 43, O_FUNCTION = 54, O_LOAD = 61, O_STORE = 62, O_DECORATE = 71,
    O_COMPOSITE_EXTRACT = 81, O_SAMPLE_IMPLICIT = 87, O_FETCH = 95, O_IMAGE = 100, O_QUERY_SIZE_LOD = 103,
    O_CONVERT_F_TO_S = 110, O_CONVERT_S_TO_F = 111, O_FMUL = 133, O_LABEL = 248, O_EXT_INST = 12,
    GLSL_ROUND_EVEN = 2, MODEL_FRAGMENT = 4, CAP_IMAGE_QUERY = 50, DEC_BUFFER_BLOCK = 3, DEC_NO_PERSPECTIVE = 13,
    DIM_2D = 1, OPERAND_LOD = 2,
};

typedef struct {
    uint64_t at;        // word position of the read
    uint32_t block;     // the basic block it stands in
    uint32_t type, id, simg, uv, simg_type;
} Read;

// In the functions from fn on: how often a word equal to id stands behind an instruction's own result (a literal that
// happens to equal it counts too, which only keeps the module as it is), and the instruction of the last such use.
static int uses(const uint32_t *w, uint64_t n, uint64_t fn, uint32_t id, uint64_t *at) {
    int c = 0;
    for (uint64_t i = fn; i < n; i += w[i] >> 16) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        uint32_t skip = op == O_STORE ? 1 : 3;   // the ops asked about here have a type and a result; a store has neither
        for (uint32_t k = skip; k < len; k++)
            if (w[i + k] == id) c++, *at = i;
        if (op != O_STORE && len >= 2 && len <= 3 && (w[i + 1] == id || (len == 3 && w[i + 2] == id && op != O_LABEL))) c++, *at = i;
    }
    return c;
}

// The red value of a read, when that is all the module takes of it and it is used once: that use's position, else 0.
static uint64_t red_use(const uint32_t *w, uint64_t n, uint64_t fn, uint32_t id) {
    uint64_t at = 0;
    if (uses(w, n, fn, id, &at) != 1 || (w[at] & 0xffff) != O_COMPOSITE_EXTRACT || w[at] >> 16 != 5 || w[at + 4] != 0) return 0;
    uint32_t red = w[at + 2];
    return uses(w, n, fn, red, &at) == 1 ? at : 0;
}

int gfx_spv_water_fetch(uint32_t **words, uint64_t *nwords) {
    const uint32_t *w = *words;
    uint64_t n = *nwords;
    if (n < 5 || w[0] != 0x07230203 || w[3] >= 1u << 16) return 0;
    uint32_t bound = w[3];
    Read r[4];
    int nr = 0, fragment = 0, screen = 0, buffer = 0, query = 0;
    uint32_t f32 = 0, i32 = 0, v2f = 0, v2i = 0, zero = 0, block = 0;
    uint64_t fn = 0;
    for (uint64_t i = 5; i < n;) {   // cheap things first: most modules leave here
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > n) return 0;
        const uint32_t *a = w + i + 1;
        if (op == O_ENTRY && len >= 3) {
            if (a[0] != MODEL_FRAGMENT) return 0;
            fragment = 1;
        } else if (op == O_CAPABILITY && len == 2) query |= a[0] == CAP_IMAGE_QUERY;
        else if (op == O_DECORATE && len >= 3) screen |= a[1] == DEC_NO_PERSPECTIVE, buffer |= a[1] == DEC_BUFFER_BLOCK;
        else if (op == O_TYPE_FLOAT && len == 3 && a[1] == 32) f32 = a[0];
        else if (op == O_TYPE_INT && len == 4 && a[1] == 32 && a[2] == 1) i32 = a[0];
        else if (op == O_TYPE_VECTOR && len == 4 && a[2] == 2 && f32 && a[1] == f32) v2f = a[0];
        else if (op == O_TYPE_VECTOR && len == 4 && a[2] == 2 && i32 && a[1] == i32) v2i = a[0];
        else if (op == O_CONSTANT && len == 4 && i32 && a[0] == i32 && a[2] == 0) zero = a[1];
        else if (op == O_FUNCTION && !fn) {
            if (!fragment || !screen || !buffer || !v2f || !i32) return 0;
            fn = i;
        } else if (op == O_LABEL) block++;
        else if (op == O_SAMPLE_IMPLICIT) {
            if (nr == 4 || len < 5 || len > 6 || (len == 6 && a[4])) return 0;   // no bias, offset or clamp
            r[nr++] = (Read){i, block, a[0], a[1], a[2], a[3], 0};
        } else if (op > O_SAMPLE_IMPLICIT && op <= 107) return 0;                // any other read or query of a picture
        i += len;
    }
    if (nr != 4 || !fn) return 0;
    int number = -1, depth = -1;
    for (int k = 0; k < 4; k++) {
        uint64_t at = red_use(w, n, fn, r[k].id), next = 0;
        if (!at) continue;
        if ((w[at] & 0xffff) == O_STORE && w[at] >> 16 >= 3) {
            if (depth >= 0) return 0;
            depth = k;
        } else if ((w[at] & 0xffff) == O_EXT_INST && w[at] >> 16 == 6 && w[at + 4] == GLSL_ROUND_EVEN &&
                   uses(w, n, fn, w[at + 2], &next) == 1 && (w[next] & 0xffff) == O_STORE) {
            if (number >= 0) return 0;
            number = k;
        }
    }
    if (number < 0 || depth < 0 || r[number].block != r[depth].block) return 0;
    // each picture's image type: the loaded value's type, a sampled image of a plain 2D float image
    uint32_t img_type[2] = {0, 0};
    const Read *pick[2] = {&r[number < depth ? number : depth], &r[number < depth ? depth : number]};
    for (int k = 0; k < 2; k++) {
        uint32_t st = 0;
        for (uint64_t i = fn; i < n && !st; i += w[i] >> 16)
            if ((w[i] & 0xffff) == O_LOAD && w[i + 2] == pick[k]->simg) st = w[i + 1];
        for (uint64_t i = 5; st && i < fn; i += w[i] >> 16)
            if ((w[i] & 0xffff) == O_TYPE_SAMPLED_IMAGE && w[i + 1] == st) img_type[k] = w[i + 2];
        int plain = 0;
        for (uint64_t i = 5; img_type[k] && i < fn; i += w[i] >> 16)
            if ((w[i] & 0xffff) == O_TYPE_IMAGE && w[i] >> 16 >= 9 && w[i + 1] == img_type[k])
                plain = w[i + 2] == f32 && w[i + 3] == DIM_2D && !w[i + 5] && !w[i + 6];
        if (!plain) return 0;
    }
    uint32_t *o = malloc((n + 2 + 8 + 2 * 29) * 4);
    if (!o) return 0;
    uint64_t m = 5;
    uint32_t next = bound;
    memcpy(o, w, 5 * 4);
    if (!query) o[m++] = 2u << 16 | O_CAPABILITY, o[m++] = CAP_IMAGE_QUERY;
    for (uint64_t i = 5; i < n;) {
        uint32_t len = w[i] >> 16;
        if (i == fn) {
            if (!v2i) v2i = next++, o[m++] = 4u << 16 | O_TYPE_VECTOR, o[m++] = v2i, o[m++] = i32, o[m++] = 2;
            if (!zero) zero = next++, o[m++] = 4u << 16 | O_CONSTANT, o[m++] = i32, o[m++] = zero, o[m++] = 0;
        }
        int k = i == pick[0]->at ? 0 : i == pick[1]->at ? 1 : -1;
        if (k < 0) {
            memcpy(o + m, w + i, (size_t)len * 4);
            m += len, i += len;
            continue;
        }
        const Read *p = pick[k];   // the texel the coordinate lies in: int(uv * size)
        uint32_t img = next++, size = next++, sizef = next++, at = next++, texel = next++;
        o[m++] = 4u << 16 | O_IMAGE, o[m++] = img_type[k], o[m++] = img, o[m++] = p->simg;
        o[m++] = 5u << 16 | O_QUERY_SIZE_LOD, o[m++] = v2i, o[m++] = size, o[m++] = img, o[m++] = zero;
        o[m++] = 4u << 16 | O_CONVERT_S_TO_F, o[m++] = v2f, o[m++] = sizef, o[m++] = size;
        o[m++] = 5u << 16 | O_FMUL, o[m++] = v2f, o[m++] = at, o[m++] = p->uv, o[m++] = sizef;
        o[m++] = 4u << 16 | O_CONVERT_F_TO_S, o[m++] = v2i, o[m++] = texel, o[m++] = at;
        o[m++] = 7u << 16 | O_FETCH, o[m++] = p->type, o[m++] = p->id, o[m++] = img, o[m++] = texel, o[m++] = OPERAND_LOD, o[m++] = zero;
        i += len;
    }
    o[3] = next;
    free(*words);
    *words = o, *nwords = m;
    return 2;
}
