// mesh_direct_patch.c: runtime/spv_mesh_direct.c, and with a ninth argument the branch-free table walk of runtime/spv_gmem_cache.c,
// on one mesh emulation kernel, for tests/mesh_direct_check.py.
//
//   cc -O1 -g -fsanitize=address,undefined -I runtime -o mesh_direct_patch tests/mesh_direct_patch.c runtime/spv_mesh_direct.c
//      runtime/spv_gmem_cache.c
//   mesh_direct_patch in/<name>.spv out/<name>.spv <threads> <max_vertices> <max_primitives> <payload_words> <vec4s> <task>
//      [<binding of the pool table>] >> all.txt
//
// The six numbers are the kernel's reflection ("mesh": threads, max_vertices, max_primitives, payload_words; "as_compute": vec4s,
// task). It prints the line of all.txt; a kernel the patch leaves alone gets none, and the exit code 1.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "spv_mesh_direct.h"
uint32_t *spv_gmem_cache(const uint32_t *code, uint64_t words, uint64_t *nw, int *helpers, int mode, int marks);

int main(int argc, char **argv) {
    if (argc < 9) return fprintf(stderr, "see the top of tests/mesh_direct_patch.c\n"), 2;
    FILE *f = fopen(argv[1], "rb");
    if (!f) return perror(argv[1]), 2;
    fseek(f, 0, SEEK_END);
    const long n = ftell(f);
    rewind(f);
    uint32_t *w = malloc((size_t)n);
    if (!w || fread(w, 1, (size_t)n, f) != (size_t)n) return 2;
    fclose(f);
    GfxMeshDirect m = {.threads = (uint32_t)atoi(argv[3]), .max_vertices = (uint32_t)atoi(argv[4]), .max_primitives = (uint32_t)atoi(argv[5]),
                       .payload_words = (uint32_t)atoi(argv[6]), .vec4s = (uint32_t)atoi(argv[7]), .task = (uint32_t)atoi(argv[8])};
    uint64_t nw = (uint64_t)n / 4, fw = 0;
    int helpers = 0;
    if (!gfx_spv_mesh_direct(&w, &nw, &m)) return free(w), 1;
    if (argc > 9) {
        uint32_t *flat = spv_gmem_cache(w, nw, &fw, &helpers, 4, 0);
        if (flat) free(w), w = flat, nw = fw;
    }
    if (!(f = fopen(argv[2], "wb")) || fwrite(w, 4, (size_t)nw, f) != (size_t)nw) return perror(argv[2]), 2;
    fclose(f), free(w);
    const char *name = strrchr(argv[1], '/') ? strrchr(argv[1], '/') + 1 : argv[1];
    printf("%.*s", (int)(strlen(name) > 4 ? strlen(name) - 4 : strlen(name)), name);
    for (int i = 3; i < 9; i++) printf(" %s", argv[i]);
    printf(" %u %u %u", m.block_words, m.area_words, m.max_meshlets);
    for (uint32_t a = 0; a < m.vec4s; a++) printf(" %d,%d,%d,%d", m.slot[a][0], m.slot[a][1], m.slot[a][2], m.slot[a][3]);
    if (argc > 9) printf(" t%s", argv[9]);
    puts("");
    return 0;
}
