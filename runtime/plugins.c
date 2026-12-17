// Plugins: the libraries mods bring in their plugin folder (plugins.h; the interface is rekarina_plugin.h).
//
// Loading. plugins_load runs once at start, from rt_boot after the mods' ExeFS patches are switched and before the
// game's code runs: for each mod of the scan (mods.c) in the mods' order that is on, usable (MOD_OK, or
// MOD_EXEFS_UNSUPPORTED, whose other files are used), has a library and the player allowed that library (its
// SHA-256 in REKARINA_MODS_PLUGINS_ALLOWED, mods.c mods_plugin_allowed), it loads the library (plat_lib_load: its own
// imports from its folder), looks up rk_plugin_init and calls it with a host table of its own. A library without the
// entry, one whose init returns NULL, one built for a newer interface (RkPluginInfo.api_version above ours), one with
// a short RkPluginInfo, and one whose id is not usable or taken by a plugin above it is refused: the reason goes into
// the log and onto its mod's row (ModInfo.plugin_note, the Mods tab of ui/menu.cpp). A refused library stays loaded,
// unused: the platform layer has no unload, and init may have started something. A mod switched on in the menu loads
// its plugin at the next start, like its other files.
//
// The allowance. A plugin is a program that runs with the player's rights; game files, ExeFS patches and cheats only
// change the game. So a library loads only after the player said yes to that exact file: a new mod with a plugin, and
// a plugin whose file changed since (another SHA-256), is left out with MOD_PLUGIN_WAITING, and its row in the Mods tab
// asks (ui/menu.cpp plugin_allow_confirm; the launcher asks the same, installer/mods.py allow). An allowance given
// while the game runs takes effect at the next start: loading at start alone keeps init on the main thread before the
// game's threads run, as the interface promises.
//
// Calls into a plugin. input: from input.c poll_blocked, the game's pad read (the guest thread that reads the pad),
// while the game has the input. draw: from ui/menu.cpp menu_overlay_frame on the present thread, under the present
// lock, while the menu is closed and the plugin asked for it in the last quarter second (request_draw keeps the
// overlay's ImGui frame running; without a request the overlay costs what it did before). The pointer reaches the
// plugins from oot_menu_mouse.c menu_update, on the thread of the game's front menu screen: a box a plugin claimed
// (pointer_box, a quarter second) takes the hover and the click there, the game's menu does not see them; the click is
// handed to the plugin's next input call. Each call into a plugin marks the thread (in_plugin), so a crash inside one
// names it (plugins_crash_note, from main.c's crash handler).
//
// Settings. A plugin's key k is the rekarina.ini key plugin_<id>_<k> (cfg.c files those under [plugins] and knows
// the prefix), REKARINA_PLUGIN_<ID>_<K> in the environment.
#include <stdarg.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define RK_PLUGIN_PORT
#include "rekarina_plugin.h"

#include "cfg.h"
#include "host.h"
#include "input.h"
#include "input_map.h"
#include "mods.h"
#include "platform/platform.h"
#include "plugins.h"
#include "ui/menu.h"
#include "ui_text.h"

#ifdef GAME_OOT
int oot_pause_shown(void);                          // oot_menu_mouse.c: 1 while the pause screen is shown
int oot_pause_page(void);                           // its page in front, RK_PAGE_* numbers; -1 unknown
int oot_menu_boxes(float (*out)[4], int max);       // the front menu screen's shown buttons, layout units
#endif

#define MAX_PLUGINS 32
#define MAX_BOXES 8
#define HOLD_NS 250000000ull   // a pointer box or a draw request lasts a quarter second

typedef struct {
    int id;
    float box[4];
    uint64_t until;
} Claim;

struct RkPlugin {
    RkPluginHost host;
    RkPluginInfo info;             // the plugin's, copied as far as both know it
    char id[32], name[64], version[32], mod[256], lib[2048];
    Claim boxes[MAX_BOXES];        // under lock
    volatile int32_t clicked, hovered;
    volatile uint64_t draw_until;  // plat_now_ns until which the plugin draws
};

static RkPlugin *plugins[MAX_PLUGINS];
static int nplugins;               // set once by plugins_load, before the game's threads run
static PlatMutex lock = PLAT_MUTEX_INIT;   // the claims
static volatile int32_t ptr_shown;
static volatile uint64_t ptr_ns;   // plat_now_ns of the pointer's last place
static float ptr_x, ptr_y;         // under lock
static const RkGameState *probe_state;   // plugins_probe_hooks
static int *probe_opens;

// The thread's call into a plugin, for the crash report.
static _Thread_local const RkPlugin *in_plugin;
static _Thread_local const char *in_what;
#define CALL_IN(p, what, call) \
    do { \
        const RkPlugin *was_ = in_plugin; \
        const char *what_was_ = in_what; \
        in_plugin = (p), in_what = (what); \
        call; \
        in_plugin = was_, in_what = what_was_; \
    } while (0)

int plugins_count(void) { return __atomic_load_n(&nplugins, __ATOMIC_ACQUIRE); }

int plugins_waiting(char *first, size_t cap) {
    int n = 0;
    if (first && cap) first[0] = 0;
    for (int i = 0; i < mods_count(); i++) {
        const ModInfo *m = mods_at(i);
        if (m->plugin_state != MOD_PLUGIN_WAITING || !m->enabled || mods_plugin_allowed(m)) continue;
        if (!n++ && first && cap) snprintf(first, cap, "%s", m->name);
    }
    return n;
}

void plugins_probe_hooks(const void *state, int *menu_opens) {
    probe_state = state;
    probe_opens = menu_opens;
}

int plugins_probe_boxes(float (*boxes)[4], int *ids, int max) {
    int n = 0, count = plugins_count();
    uint64_t now = plat_now_ns();
    plat_mutex_lock(&lock);
    for (int i = 0; i < count; i++)
        for (int k = 0; k < MAX_BOXES && n < max; k++)
            if (plugins[i]->boxes[k].id && plugins[i]->boxes[k].until > now)
                memcpy(boxes[n], plugins[i]->boxes[k].box, sizeof *boxes), ids[n++] = plugins[i]->boxes[k].id;
    plat_mutex_unlock(&lock);
    return n;
}

// 1 when s is 1..max of a-z, 0-9 and '_'.
static int good_name(const char *s, size_t max) {
    size_t n = s ? strlen(s) : 0;
    if (!n || n > max) return 0;
    for (size_t i = 0; i < n; i++)
        if (!((s[i] >= 'a' && s[i] <= 'z') || (s[i] >= '0' && s[i] <= '9') || s[i] == '_')) return 0;
    return 1;
}

// ---- the host table

static void h_log(RkPlugin *p, const char *fmt, ...) {
    char line[1024];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(line, sizeof line, fmt ? fmt : "", ap);
    va_end(ap);
    rt_log("plugin %s: %s", p ? p->id : "?", line);
}

// REKARINA_PLUGIN_<ID>_<KEY> of p, upper case; 0 when key is not a usable name.
static int setting_name(const RkPlugin *p, const char *key, char *out, size_t cap) {
    if (!p || !good_name(key, 31)) return 0;
    snprintf(out, cap, "REKARINA_PLUGIN_%s_%s", p->id, key);
    for (char *c = out; *c; c++)
        if (*c >= 'a' && *c <= 'z') *c = (char)(*c - 'a' + 'A');
    return 1;
}

static const char *h_setting_get(RkPlugin *p, const char *key) {
    char name[96];
    return setting_name(p, key, name, sizeof name) ? cfg_get(name) : NULL;
}

static void h_setting_set(RkPlugin *p, const char *key, const char *value) {
    char name[96];
    if (!setting_name(p, key, name, sizeof name)) {
        rt_log("plugin %s: setting_set: '%s' is not a usable key (1..31 of a-z, 0-9, '_')", p ? p->id : "?",
               key ? key : "(null)");
        return;
    }
    cfg_set(name, value ? value : "");
    if (!cfg_save()) rt_log("plugin %s: setting_set: " RT_INI_FILE " could not be written", p->id);
}

static int device_now(void) {
    if (!input_pad_in_use()) return RK_DEVICE_KEYBOARD_MOUSE;
    int f = input_pad_family();
    return f == PROMPTS_PS ? RK_DEVICE_PAD_PLAYSTATION : f == PROMPTS_NINTENDO ? RK_DEVICE_PAD_NINTENDO : RK_DEVICE_PAD_XBOX;
}

static void h_game_state(RkPlugin *p, RkGameState *out) {
    (void)p;
    if (!out || out->size < sizeof out->size) return;
    RkGameState s;
    if (probe_state) {
        s = *probe_state;
    } else {
        memset(&s, 0, sizeof s);
        s.pause_page = RK_PAGE_NONE;
#ifdef GAME_OOT
        s.pause_shown = oot_pause_shown() == 1;
        if (s.pause_shown) s.pause_page = oot_pause_page();
#endif
        s.menu_open = menu_is_open();
        s.device = device_now();
        s.pointer_shown = __atomic_load_n(&ptr_shown, __ATOMIC_RELAXED) &&
                          plat_now_ns() - __atomic_load_n(&ptr_ns, __ATOMIC_RELAXED) < 100000000ull;
        plat_mutex_lock(&lock);
        s.pointer_x = ptr_x, s.pointer_y = ptr_y;
        plat_mutex_unlock(&lock);
    }
    uint32_t n = out->size < sizeof s ? out->size : (uint32_t)sizeof s;
    s.size = n;
    memcpy(out, &s, n);
}

static int h_game_buttons(RkPlugin *p, float (*boxes)[4], int max) {
    (void)p;
    if (!boxes || max <= 0) return 0;
#ifdef GAME_OOT
    return oot_menu_boxes(boxes, max);
#else
    return 0;
#endif
}

static const char *h_ui_language(RkPlugin *p) {
    (void)p;
    return menu_text_lang();
}

static void h_pointer_box(RkPlugin *p, int id, const float box[4]) {
    if (!p || !box || id < 1 || id > 1000 || !(box[0] < box[2]) || !(box[1] < box[3])) return;
    uint64_t until = plat_now_ns() + HOLD_NS;
    plat_mutex_lock(&lock);
    Claim *slot = NULL;
    for (int i = 0; i < MAX_BOXES && !slot; i++)
        if (p->boxes[i].id == id) slot = &p->boxes[i];
    for (int i = 0; i < MAX_BOXES && !slot; i++)
        if (!p->boxes[i].id || p->boxes[i].until < until - HOLD_NS) slot = &p->boxes[i];
    if (slot) slot->id = id, memcpy(slot->box, box, sizeof slot->box), slot->until = until;
    plat_mutex_unlock(&lock);
}

static void h_request_draw(RkPlugin *p) {
    if (p) __atomic_store_n(&p->draw_until, plat_now_ns() + HOLD_NS, __ATOMIC_RELAXED);
}

static int h_menu_is_open(RkPlugin *p) {
    (void)p;
    return menu_is_open();
}

static void h_menu_open(RkPlugin *p, int open) {
    if (probe_opens) {
        *probe_opens += open ? 1 : 0;
        return;
    }
    if (!!open == !!menu_is_open()) return;
    rt_log("plugin %s: %s the menu", p ? p->id : "?", open ? "opens" : "closes");
    menu_toggle();
}

static _Thread_local int drawing;   // inside plugins_draw on this thread

static void h_draw_rect(RkPlugin *p, const float box[4], uint32_t fill, uint32_t edge, float rounding) {
    (void)p;
    if (drawing && box) menu_plugin_rect(box, fill, edge, rounding);
}

static float h_draw_text(RkPlugin *p, float x, float y, float size, uint32_t color, int font, const char *utf8) {
    (void)p;
    return drawing && utf8 ? menu_plugin_text(x, y, size, color, font, utf8, 1) : 0;
}

static float h_text_width(RkPlugin *p, float size, int font, const char *utf8) {
    (void)p;
    return drawing && utf8 ? menu_plugin_text(0, 0, size, 0, font, utf8, 0) : 0;
}

static void h_draw_plate(RkPlugin *p, const float box[4], const char *label, const char *key, int lit) {
    (void)p;
    if (drawing && box) menu_plugin_plate(box, label ? label : "", key, lit);
}

// ---- loading

static void refuse(ModInfo *m, const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(m->plugin_note, sizeof m->plugin_note, fmt, ap);
    va_end(ap);
    m->plugin_state = MOD_PLUGIN_REFUSED;
    rt_log("plugins: %s: %s is not loaded: %s", m->name, m->plugin[0] ? m->plugin : "its plugin", m->plugin_note);
}

static void load_one(ModInfo *m) {
    if (nplugins == MAX_PLUGINS) {
        refuse(m, "more than %d plugins are on", MAX_PLUGINS);
        return;
    }
    char why[512];
    void *lib = plat_lib_load(m->plugin, why, sizeof why);
    if (!lib) {
        refuse(m, "the library does not load: %s", why);
        return;
    }
    RkPluginInitFn init = (RkPluginInitFn)plat_lib_sym(lib, RK_PLUGIN_ENTRY);
    if (!init) {
        refuse(m, "the library has no " RK_PLUGIN_ENTRY "; it is no plugin of this port");
        return;
    }
    RkPlugin *p = calloc(1, sizeof *p);
    if (!p) {
        refuse(m, "out of memory");
        return;
    }
    snprintf(p->mod, sizeof p->mod, "%s", m->name);
    snprintf(p->lib, sizeof p->lib, "%s", m->plugin);
    snprintf(p->id, sizeof p->id, "(%s)", m->name);   // the log's name until the plugin says its id
    char dir[2100];
    snprintf(dir, sizeof dir, "%s/%s", mods_dir(), m->name);
    RkPluginHost *h = &p->host;
    h->size = sizeof *h, h->api_version = RK_PLUGIN_API_VERSION, h->plugin = p, h->mod_dir = strdup(dir);
    h->log = h_log, h->setting_get = h_setting_get, h->setting_set = h_setting_set, h->game_state = h_game_state;
    h->game_buttons = h_game_buttons, h->ui_language = h_ui_language, h->pointer_box = h_pointer_box;
    h->request_draw = h_request_draw, h->menu_is_open = h_menu_is_open, h->menu_open = h_menu_open;
    h->draw_rect = h_draw_rect, h->draw_text = h_draw_text, h->text_width = h_text_width, h->draw_plate = h_draw_plate;
    const RkPluginInfo *info = NULL;
    CALL_IN(p, RK_PLUGIN_ENTRY, info = init(h, RK_PLUGIN_API_VERSION));
    if (!info) {
        refuse(m, RK_PLUGIN_ENTRY " declined to run (the plugin's own lines in the log say why)");
        return;   // p stays: the plugin may keep the host table
    }
    if (info->size < offsetof(RkPluginInfo, input)) {
        refuse(m, "its RkPluginInfo is %u bytes, too short for any interface version", info->size);
        return;
    }
    if (!info->api_version || info->api_version > RK_PLUGIN_API_VERSION) {
        refuse(m, "it is built for plugin interface %u; this port has %u (a newer Rekarina may run it)",
               info->api_version, RK_PLUGIN_API_VERSION);
        return;
    }
    memcpy(&p->info, info, info->size < sizeof p->info ? info->size : sizeof p->info);
    if (!good_name(p->info.id, 24)) {
        refuse(m, "its id '%.40s' is not 1..24 of a-z, 0-9 and '_'", p->info.id ? p->info.id : "(none)");
        return;
    }
    for (int i = 0; i < nplugins; i++)
        if (!strcmp(plugins[i]->id, p->info.id)) {
            refuse(m, "the plugin of %s already has the id %s", plugins[i]->mod, p->info.id);
            return;
        }
    snprintf(p->id, sizeof p->id, "%s", p->info.id);
    snprintf(p->name, sizeof p->name, "%s", p->info.name && *p->info.name ? p->info.name : p->info.id);
    snprintf(p->version, sizeof p->version, "%s", p->info.version ? p->info.version : "");
    m->plugin_state = MOD_PLUGIN_RUNNING;
    snprintf(m->plugin_note, sizeof m->plugin_note, "%s%s%s", p->name, p->version[0] ? " " : "", p->version);
    rt_log("plugins: %s: %s %s (id %s, interface %u) from %s, callbacks:%s%s", m->name, p->name, p->version, p->id,
           p->info.api_version, m->plugin, p->info.input ? " input" : "", p->info.draw ? " draw" : "");
    plugins[nplugins] = p;
    __atomic_store_n(&nplugins, nplugins + 1, __ATOMIC_RELEASE);
}

void plugins_load(void) {
    static int done;
    if (done) return;
    done = 1;
    mods_scan();
    int with = 0;
    for (int i = 0; i < mods_count(); i++) {
        ModInfo *m = mods_at(i);
        if (!(m->kind & MOD_DLL)) continue;
        with++;
        if (!m->enabled || (m->problem != MOD_OK && m->problem != MOD_EXEFS_UNSUPPORTED)) {
            m->plugin_state = MOD_PLUGIN_NONE;   // its mod is off; its row says why
            continue;
        }
        if (m->plugin_state == MOD_PLUGIN_REFUSED) {   // mods.c: the folder's libraries name no plugin
            rt_log("plugins: %s: not loaded: %s", m->name, m->plugin_note);
            continue;
        }
        if (!m->plugin_sha[0]) {
            refuse(m, "the library cannot be read");
            continue;
        }
        if (!mods_plugin_allowed(m)) {
            m->plugin_state = MOD_PLUGIN_WAITING;
            snprintf(m->plugin_note, sizeof m->plugin_note, "%s", m->plugin);
            rt_log("plugins: %s: %s waits for the player's permission (SHA-256 %s is not allowed): not loaded", m->name,
                   m->plugin, m->plugin_sha);
            continue;
        }
        load_one(m);
    }
    if (with) rt_log("plugins: %d running of %d mods with a plugin (interface %u)", nplugins, with, RK_PLUGIN_API_VERSION);
    char first[256];
    int waiting = plugins_waiting(first, sizeof first);
    if (waiting)   // a mod switched on before its plugin was allowed never asked: the overlay says so (ui/menu.cpp)
        rt_log("plugins: %d switched-on mod%s (%s%s) wait%s for the player's permission: the game shows a notice; "
               "F1 > Mods asks", waiting, waiting == 1 ? "" : "s", first, waiting == 1 ? "" : ", ...", waiting == 1 ? "s" : "");
}

// ---- calls into the plugins

void plugins_input(uint64_t *buttons) {
    int n = plugins_count();
    if (!n) return;
    static uint64_t was;   // the game's previous read (one thread reads the pad for the game)
    uint64_t raw = *buttons, left = raw;
    for (int i = 0; i < n; i++) {
        RkPlugin *p = plugins[i];
        if (!p->info.input) continue;
        RkInput in = {.size = sizeof in, .buttons = left, .pressed = left & ~was};
        in.clicked = __atomic_exchange_n(&p->clicked, 0, __ATOMIC_RELAXED);
        in.hovered = __atomic_load_n(&p->hovered, __ATOMIC_RELAXED);
        CALL_IN(p, "input", p->info.input(p->info.user, &in));
        left &= ~in.consume;
    }
    was = raw;
    *buttons = left;
}

int plugins_pointer(int shown, float x, float y, int click) {
    int n = plugins_count();
    if (!n) return 0;
    __atomic_store_n(&ptr_shown, shown, __ATOMIC_RELAXED);
    if (!shown) {
        for (int i = 0; i < n; i++) __atomic_store_n(&plugins[i]->hovered, 0, __ATOMIC_RELAXED);
        return 0;
    }
    uint64_t now = plat_now_ns();
    __atomic_store_n(&ptr_ns, now, __ATOMIC_RELAXED);
    int taken = 0;
    plat_mutex_lock(&lock);
    ptr_x = x, ptr_y = y;
    for (int i = 0; i < n; i++) {   // the mods' order: the top plugin's box wins where two overlap
        RkPlugin *p = plugins[i];
        int over = 0;
        for (int k = 0; k < MAX_BOXES && !over && !taken; k++) {
            const Claim *c = &p->boxes[k];
            if (c->id && c->until > now && x >= c->box[0] && x <= c->box[2] && y >= c->box[1] && y <= c->box[3])
                over = c->id;
        }
        __atomic_store_n(&p->hovered, over, __ATOMIC_RELAXED);
        if (over) {
            taken = 1;
            if (click) {
                __atomic_store_n(&p->clicked, over, __ATOMIC_RELAXED);
                rt_log("plugin %s: click (%.0f, %.0f) on its box %d", p->id, x, y, over);
            }
        }
    }
    plat_mutex_unlock(&lock);
    return taken;
}

int plugins_draw_wanted(void) {
    int n = plugins_count();
    if (!n) return 0;
    uint64_t now = plat_now_ns();
    for (int i = 0; i < n; i++)
        if (plugins[i]->info.draw && __atomic_load_n(&plugins[i]->draw_until, __ATOMIC_RELAXED) > now) return 1;
    return 0;
}

void plugins_draw(const float picture[4]) {
    int n = plugins_count();
    uint64_t now = plat_now_ns();
    RkDraw d = {.size = sizeof d, .picture = {picture[0], picture[1], picture[2], picture[3]},
                .pixels_per_unit = picture[3] / 2160.0f};
    drawing = 1;
    for (int i = 0; i < n; i++) {
        RkPlugin *p = plugins[i];
        if (p->info.draw && __atomic_load_n(&p->draw_until, __ATOMIC_RELAXED) > now)
            CALL_IN(p, "draw", p->info.draw(p->info.user, &d));
    }
    drawing = 0;
}

void plugins_crash_note(void) {
    if (in_plugin)
        rt_logf("  in plugin %s (%s, mod %s), its %s call\n", in_plugin->id, in_plugin->lib, in_plugin->mod,
                in_what ? in_what : "?");
    int n = plugins_count();
    for (int i = 0; i < n; i++) rt_logf("  plugin loaded: %s %s from %s\n", plugins[i]->id, plugins[i]->version,
                                        plugins[i]->lib);
}
