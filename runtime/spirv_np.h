// Screen-linear varyings carried perspective-correct (spirv_np.c): the vertex stage's Outputs at the Locations of mask
// times Position.w, the fragment stage's NoPerspective Inputs at those Locations read perspective-correct times
// FragCoord.w. Both or neither. NULL: the module is not shaped as expected (or nothing to do).
#pragma once
#include <stdint.h>

uint32_t *spirv_np_vertex(const uint32_t *w, uint64_t n, uint32_t mask, uint64_t *out_n);
uint32_t *spirv_np_fragment(const uint32_t *w, uint64_t n, uint32_t mask, uint64_t *out_n);
