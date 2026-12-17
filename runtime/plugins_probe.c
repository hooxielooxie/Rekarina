// --probe-plugins: the plugin folder's rules (mods.c find_plugin), the player's allowance of a library by its hash
// (mods_plugin_allowed, mods_plugin_allow) and the loader's refusals (plugins.c), on a mods folder of its own next to
// rekarina.exe that it removes again. Needs no game files.
//
// REKARINA_PLUGIN_PROBE=<library>: that plugin is copied into the folder too, must load, and is then driven: its
// input callback on made-up game states (plugins_probe_hooks: no game runs, the port's menu is a counter) with the
// right stick and A pressed and held, and each pointer box it claims clicked through plugins_pointer as
// oot_menu_mouse.c reports a click. What it did in each state is printed: a plugin's author compares it with what the
// plugin should do (docs/plugins.md).
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define RK_PLUGIN_PORT
#include "rekarina_plugin.h"

#include "cfg.h"
#include "host.h"
#include "mods.h"
#include "platform/platform.h"
#include "plugins.h"
#include "sha256.h"

#ifdef _WIN32
#define EXT ".dll"
#else
#define EXT ".so"
#endif

static int fails;
#define CHECK(c, what) do { if (!(c)) { fails++; fprintf(stderr, "FAIL plugins: %s\n", what); } } while (0)

static void put(const char *root, const char *rel, const void *data, size_t n) {
    char p[2048];
    snprintf(p, sizeof p, "%s/%s", root, rel);
    char *slash = strrchr(p, '/');
    *slash = 0;
    plat_file_mkdir_p(p);
    *slash = '/';
    plat_file_write(p, data, n);
}

static int remove_cb(const char *name, int kind, uint64_t size, void *ctx);
static void remove_tree(const char *dir) {
    plat_fs_list(dir, remove_cb, (void *)dir);
    plat_fs_rmdir(dir);
}
static int remove_cb(const char *name, int kind, uint64_t size, void *ctx) {
    (void)size;
    char sub[2048];
    snprintf(sub, sizeof sub, "%s/%s", (const char *)ctx, name);
    if (kind == PLAT_FS_DIR) remove_tree(sub);
    else plat_fs_unlink(sub);
    return 1;
}

static ModInfo *mod_named(const char *name) {
    for (int i = 0; i < mods_count(); i++)
        if (!strcmp(mods_at(i)->name, name)) return mods_at(i);
    return NULL;
}

int probe_plugins(void) {
    char root[1024];
    if (!plat_exe_path(root, sizeof root)) return 1;
    char *cut = strrchr(root, '/'), *back = strrchr(root, '\\');
    if (back > cut) cut = back;
    if (!cut) return 1;
    strcpy(cut + 1, "plugins-probe");
    remove_tree(root);
    plat_file_mkdir_p(root);
    // Junk: a file named like a library that is none. Two: two libraries, neither named plugin.dll. Named: two
    // libraries, one named plugin.dll (junk too). Off: switched off. Art: RomFS only. New: a plugin nobody allowed.
    // Changed: allowed, then its file changed (the allowance holds another hash).
    put(root, "Junk/plugin/junk" EXT, "not a library", 13);
    put(root, "Two/plugin/a" EXT, "a", 1);
    put(root, "Two/plugin/b" EXT, "b", 1);
    put(root, "Named/plugin/dep" EXT, "d", 1);
    put(root, "Named/plugin/plugin" EXT, "p", 1);
    put(root, "Off/plugin/off" EXT, "o", 1);
    put(root, "Off/plugin/readme.txt", "o", 1);
    put(root, "Art/romfs/x.bin", "x", 1);
    put(root, "New/plugin/new" EXT, "n", 1);
    put(root, "Changed/plugin/changed" EXT, "c1", 2);
    uint8_t old[32];
    char allowed[200];
    sha256("c0", 2, old);   // the file as it was when the player allowed it
    int k = 0;
    for (int i = 0; i < 32; i++) k += snprintf(allowed + k, sizeof allowed - (size_t)k, "%02x", old[i]);
    snprintf(allowed + k, sizeof allowed - (size_t)k, ":Changed");
    cfg_set("REKARINA_MODS_PLUGINS_ALLOWED", allowed);
    const char *lib = cfg_env("REKARINA_PLUGIN_PROBE");
    if (lib && *lib) {
        uint64_t n = 0;
        void *data = plat_file_read(lib, &n);
        CHECK(data != NULL, "REKARINA_PLUGIN_PROBE names a library that can be read");
        if (data) put(root, "Real/plugin/real" EXT, data, (size_t)n);
        free(data);
    }
    cfg_set("REKARINA_MODS_DIR", root);
    cfg_set("REKARINA_MODS_ORDER", "");
    cfg_set("REKARINA_MODS_DISABLED", "Off");
    mods_scan();
    ModInfo *junk = mod_named("Junk"), *two = mod_named("Two"), *named = mod_named("Named"), *off = mod_named("Off"),
            *art = mod_named("Art"), *real = mod_named("Real"), *fresh = mod_named("New"), *changed = mod_named("Changed");
    CHECK(changed && strlen(changed->plugin_sha) == 64 && !mods_plugin_allowed(changed),
          "an allowance of another file (another hash) does not count");
    CHECK(fresh && !mods_plugin_allowed(fresh), "a new plugin is not allowed");
    // the player allows these (the Mods tab's question); Junk twice: its entry is replaced, not repeated
    if (junk) mods_plugin_allow(junk), mods_plugin_allow(junk);
    if (named) mods_plugin_allow(named);
    if (real) mods_plugin_allow(real);
    const char *list = cfg_get("REKARINA_MODS_PLUGINS_ALLOWED");
    CHECK(junk && mods_plugin_allowed(junk), "an allowed plugin is allowed");
    CHECK(list && strstr(list, ":Changed|") && strstr(list, ":Junk") && !strstr(strstr(list, ":Junk") + 1, ":Junk"),
          "the allowance keeps the other entries and one per folder");
    char first[64];
    CHECK(plugins_waiting(first, sizeof first) == 0, "before the start no plugin waits (no notice)");
    plugins_load();
    // the start's notice (ui/menu.cpp plugin_notice_active): the switched-on mods whose plugin waits, New and Changed;
    // not Off (switched off)
    CHECK(plugins_waiting(first, sizeof first) == 2 && !strcmp(first, "Changed"),
          "the notice counts the two switched-on mods whose plugin waits");

    CHECK(junk && junk->kind == MOD_DLL && junk->problem == MOD_OK, "a plugin alone makes a usable mod");
    CHECK(junk && junk->plugin_state == MOD_PLUGIN_REFUSED && strstr(junk->plugin_note, "does not load"),
          "a file that is no library is refused");
    CHECK(two && two->plugin_state == MOD_PLUGIN_REFUSED && !two->plugin[0] && strstr(two->plugin_note, "none is named"),
          "two libraries, none named plugin" EXT ": refused at the scan");
    CHECK(named && strstr(named->plugin, "plugin" EXT) && named->plugin_state == MOD_PLUGIN_REFUSED,
          "two libraries: plugin" EXT " is the plugin (and refused, it is junk)");
    CHECK(off && !off->enabled && off->kind == MOD_DLL && off->plugin_state == MOD_PLUGIN_NONE,
          "a switched-off mod's plugin is not loaded");
    CHECK(art && art->kind == MOD_ROMFS && !art->plugin[0], "a RomFS mod has no plugin");
    CHECK(fresh && fresh->plugin_state == MOD_PLUGIN_WAITING, "a plugin nobody allowed is not loaded: it waits");
    CHECK(changed && changed->plugin_state == MOD_PLUGIN_WAITING, "a plugin whose file changed waits again");
    if (changed) mods_plugin_allow(changed);
    CHECK(changed && mods_plugin_allowed(changed), "allowing the changed file records its new hash");
    CHECK(plugins_waiting(first, sizeof first) == 1 && !strcmp(first, "New"), "an allowed plugin no longer counts");
    if (fresh) mods_plugin_allow(fresh);
    CHECK(plugins_waiting(NULL, 0) == 0, "with every plugin allowed there is no notice");
    for (int i = 0; i < mods_count(); i++)
        if (mods_at(i)->plugin_note[0]) printf("plugins: %s: %s\n", mods_at(i)->name, mods_at(i)->plugin_note);

    if (real) {
        CHECK(real->plugin_state == MOD_PLUGIN_RUNNING, "the REKARINA_PLUGIN_PROBE library runs");
        int opens = 0;
        RkGameState st = {.size = sizeof st, .device = RK_DEVICE_PAD_XBOX, .pause_page = RK_PAGE_NONE};
        plugins_probe_hooks(&st, &opens);
        static const char *const names[] = {"in play", "pause screen, Collection", "pause screen, Equipment",
                                            "pause screen, Items", "pause screen, System"};
        for (int k = 0; k < 5 && real->plugin_state == MOD_PLUGIN_RUNNING; k++) {
            plat_sleep_ms(300);   // the boxes and the draw request of the state before run out
            st.pause_shown = k > 0, st.pause_page = k > 0 ? k - 1 : RK_PAGE_NONE;
            uint64_t b = 0;
            for (int i = 0; i < 3; i++) b = 0, plugins_input(&b);   // the state settles in; buttons let go
            int before = opens;
            const uint64_t held = RK_PAD_BIT(RK_PAD_STICK_R) | RK_PAD_BIT(RK_PAD_A);
            b = held;
            plugins_input(&b);   // pressed
            uint64_t taken = held & ~b;
            b = held;
            plugins_input(&b);   // held
            taken |= held & ~b;
            int by_pad = opens - before;
            b = 0;
            plugins_input(&b);
            float boxes[8][4];
            int ids[8], n = plugins_probe_boxes(boxes, ids, 8), by_click = 0;
            for (int i = 0; i < n; i++) {
                int was = opens;
                plugins_pointer(1, (boxes[i][0] + boxes[i][2]) / 2, (boxes[i][1] + boxes[i][3]) / 2, 1);
                b = 0;
                plugins_input(&b);
                by_click += opens - was;
                printf("plugins: %s: box %d at %.0f %.0f %.0f %.0f\n", names[k], ids[i], boxes[i][0], boxes[i][1],
                       boxes[i][2], boxes[i][3]);
            }
            plugins_pointer(0, 0, 0, 0);
            printf("plugins: %s: takes%s%s%s from the pad, opens the menu %d times on the pad and %d on a click, %d "
                   "pointer boxes, %s\n", names[k], taken & RK_PAD_BIT(RK_PAD_STICK_R) ? " the right stick" : "",
                   taken & RK_PAD_BIT(RK_PAD_A) ? " A" : "", taken ? "" : " nothing", by_pad, by_click, n,
                   plugins_draw_wanted() ? "draws" : "draws nothing");
        }
        plugins_probe_hooks(NULL, NULL);
    }
    remove_tree(root);
    printf("plugins: %s\n", fails ? "FAIL" : "ok");
    return fails ? 1 : 0;
}
