#pragma once
#include <stdint.h>
// spv_mesh_direct.c: a mesh emulation kernel writes its vertices straight into the emulation buffer, in the guest's own layout,
// and keeps them out of workgroup memory. In: what the reflection says of the kernel. Out: the layout. Returns 1 with *words
// replaced, 0 leaving a kernel it does not know as it was.
typedef struct {
    uint32_t threads, max_vertices, max_primitives, payload_words, vec4s, task;
    uint32_t block_words, area_words;   // words of a block of 32 vertices, of a meshlet's vertices
    uint32_t max_meshlets;              // the most the buffer's regions hold
    uint32_t was_bytes, now_bytes;      // the workgroup memory
    int16_t slot[33][4];                // vec4 a's component k is word 32 x slot of its block, by vertex; -1: 0 (w: 1)
} GfxMeshDirect;
int gfx_spv_mesh_direct(uint32_t **words, uint64_t *nwords, GfxMeshDirect *m);
