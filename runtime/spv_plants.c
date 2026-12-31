// A plant the hero touches waits for the one that moves (REKARINA_PLANT_HANDOVER).
//
// Plants stand still as instances the GPU culls and draws. When a sword or a body touches one, the culling kernel sets
// the instance's state to 1 and lists it for the CPU, which draws a plant of its own there, one that bends or falls. Each
// later pass of the kernel counts the state up, still drawing the instance, and from 3 to 252 it leaves it out; the CPU
// writes 253 when its plant is at rest, and the instance is drawn three passes longer beside it until the state is 0. So
// the game gives its CPU two passes to read the list and draw. A PC with a frame or two more on their way to the
// screen is later than that, and the plant is gone in between: for one frame on a fast card, for five to seven on a
// GTX 1650 SUPER at its limit (a player's clip, every swing the same).
//
// gfx_spv_plant_handover moves the 3: the instance is left out from state 3 + more on. Until then both stand in the same
// place, as they do on the way back.
//
// The kernels are known by the comparison, (state - 3) >= 250 of unsigned words, whose two constants no other program has
// in that shape. A module without it is left as it is.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "gfx.h"

enum { O_CONSTANT = 43, O_FUNCTION = 54, O_BITCAST = 124, O_IADD = 128, O_UGE = 174 };

int gfx_spv_plant_handover(uint32_t **words, uint64_t *nwords, uint32_t more) {
    uint32_t *w = *words;
    const uint64_t n = *nwords;
    if (n < 5 || !more || more > 200) return 0;
    uint32_t c3 = 0, t3 = 0, c250 = 0, t250 = 0;
    uint64_t fn = 0;
    for (uint64_t i = 5; i < n; i += w[i] >> 16) {
        uint32_t op = w[i] & 0xffff, len = w[i] >> 16;
        if (!len || i + len > n) return 0;
        if (op == O_FUNCTION && !fn) fn = i;
        if (op != O_CONSTANT || len != 4 || fn) continue;
        if (w[i + 3] == (uint32_t)-3) t3 = w[i + 1], c3 = w[i + 2];
        if (w[i + 3] == 250) t250 = w[i + 1], c250 = w[i + 2];
    }
    if (!fn || !c3 || !c250) return 0;
    uint64_t add[4], cmp[4];   // word positions of the additions of -3 and of the comparisons with 250
    int found = 0;
    for (uint64_t i = fn; i < n; i += w[i] >> 16) {
        if ((w[i] & 0xffff) != O_IADD || w[i] >> 16 != 5 || w[i + 4] != c3) continue;
        uint64_t j = i + 5;
        uint32_t v = w[i + 2];
        if (j + 4 <= n && (w[j] & 0xffff) == O_BITCAST && w[j] >> 16 == 4 && w[j + 3] == v) v = w[j + 2], j += 4;
        if (j + 5 > n || (w[j] & 0xffff) != O_UGE || w[j] >> 16 != 5 || w[j + 3] != v || w[j + 4] != c250) continue;
        if (found == 4) return 0;
        add[found] = i, cmp[found++] = j;
    }
    if (!found) return 0;
    uint32_t *o = malloc((n + 8) * 4);
    if (!o) return 0;
    const uint32_t less = w[3], left = w[3] + 1;   // -(3 + more) and 250 - more
    for (int k = 0; k < found; k++) w[add[k] + 4] = less, w[cmp[k] + 4] = left;
    memcpy(o, w, fn * 4);
    const uint32_t c[8] = {4u << 16 | O_CONSTANT, t3, less, 0u - 3u - more, 4u << 16 | O_CONSTANT, t250, left, 250 - more};
    memcpy(o + fn, c, sizeof c);
    memcpy(o + fn + 8, w + fn, (n - fn) * 4);
    o[3] = left + 1;
    free(w);
    *words = o, *nwords = n + 8;
    return found;
}
