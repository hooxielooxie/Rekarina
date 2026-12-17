// Rekarina plugins: the C interface between the port and a plugin, a library a mod brings in its plugin folder
// (mods/<mod>/plugin/<name>.dll on Windows, <name>.so on Linux). This header is the whole interface: a plugin includes
// it alone and links against nothing of the port's. docs/plugins.md is the author's guide; runtime/plugins.c is the
// port's side.
//
// At start (after the mods folder's scan, before the game's code runs) the port loads the plugin of every mod that is
// switched on, in the mods' order, and calls its rk_plugin_init with a host table: the functions below, its own size
// and the interface version. The plugin returns what it is (RkPluginInfo) and the callbacks it wants. A library
// without rk_plugin_init, one built for a newer interface, one whose init returns NULL and one whose id is not usable
// is unloaded again; the reason is on its mod's row in the Mods tab of the settings menu (F1) and in the log.
//
// Versions. RK_PLUGIN_API_VERSION grows by one whenever this header gains something. A change never moves or removes
// a field: the structs only grow at their end, and each carries its size. So a plugin built for version 1 runs on a
// port of a later version, and a plugin built for a later version on an older port is refused. A plugin that uses a
// host function newer than version 1 asks RK_HOST_HAS first.
//
// Units. Places on the screen are in the game's layout units, the ones its own menus use: the picture is 3840 x 2160,
// the origin is its middle, x grows to the right and y upward. A box is {x0, y0, x1, y1} with x0 < x1, y0 < y1. The
// port maps them onto the game picture as it is shown (its letterbox or pillarbox included), so a box sits on the same
// spot of the game's menu at every window size.
//
// Threads. Every callback names the thread it runs on. The plugin's own state that two callbacks share needs its own
// care (atomics or a lock); the host functions say from where they may be called.
#pragma once
#include <stddef.h>
#include <stdint.h>

#define RK_PLUGIN_API_VERSION 1

#ifdef _WIN32
#define RK_PLUGIN_EXPORT __declspec(dllexport)
#else
#define RK_PLUGIN_EXPORT __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct RkPlugin RkPlugin;   // the port's handle of one loaded plugin: the first argument of every host function

// The pad's buttons as the port hands them to the game (the Switch's npad bits): RK_PAD_BIT(RK_PAD_STICK_R) is a
// press of the right stick, whichever device it came from (a key bound to it counts as well).
enum {
    RK_PAD_A = 0, RK_PAD_B, RK_PAD_X, RK_PAD_Y, RK_PAD_STICK_L, RK_PAD_STICK_R, RK_PAD_L, RK_PAD_R, RK_PAD_ZL, RK_PAD_ZR,
    RK_PAD_PLUS, RK_PAD_MINUS, RK_PAD_LEFT, RK_PAD_UP, RK_PAD_RIGHT, RK_PAD_DOWN
};
#define RK_PAD_BIT(b) (1ull << (b))

// The device the player used last, with the kind of labels a gamepad has (for a button hint: "R3" on a PlayStation
// pad, "RS" on others, a key name on the keyboard).
enum { RK_DEVICE_KEYBOARD_MOUSE = 0, RK_DEVICE_PAD_XBOX = 1, RK_DEVICE_PAD_PLAYSTATION = 2, RK_DEVICE_PAD_NINTENDO = 3 };

// The pages of the game's pause screen (L and R turn them). RK_PAGE_NONE: the pause screen is not shown, or its page
// is not known yet (a page that is still sliding in).
enum { RK_PAGE_NONE = -1, RK_PAGE_COLLECTION = 0, RK_PAGE_EQUIPMENT = 1, RK_PAGE_ITEMS = 2, RK_PAGE_SYSTEM = 3 };

// The two faces of the port's menu: RK_FONT_TEXT for running text, RK_FONT_TITLE (small capitals) for labels.
enum { RK_FONT_TEXT = 0, RK_FONT_TITLE = 1 };

// A colour as the draw functions take it: red, green, blue, alpha, each 0..255.
#define RK_RGBA(r, g, b, a) \
    ((uint32_t)(r) | (uint32_t)(g) << 8 | (uint32_t)(b) << 16 | (uint32_t)(a) << 24)

typedef struct {
    uint32_t size;          // set by the caller to sizeof(RkGameState); the port fills what both know
    int32_t pause_shown;    // 1 while the game's pause screen is in front
    int32_t pause_page;     // RK_PAGE_*: its page in front
    int32_t menu_open;      // 1 while the port's settings menu (F1) is open
    int32_t device;         // RK_DEVICE_*
    int32_t pointer_shown;  // 1 while the mouse pointer is free over a menu of the game (keyboard and mouse in use)
    float pointer_x, pointer_y;   // its place in layout units, while pointer_shown
} RkGameState;

// One read of the pad by the game (the input callback).
typedef struct {
    uint32_t size;          // sizeof(RkInput) of the port
    uint64_t buttons;       // RK_PAD_BIT bits held in this read, less those the plugins above this one consumed
    uint64_t pressed;       // of those, the ones not held in the game's previous read
    uint64_t consume;       // set by the plugin: these bits do not reach the game, nor the plugins below, in this read
    int32_t clicked;        // a left click landed on one of the plugin's pointer boxes since its last input call: the
                            // box's id; 0 none
    int32_t hovered;        // the pointer is over one of the plugin's pointer boxes now: its id; 0 none
} RkInput;

// One frame of the overlay (the draw callback).
typedef struct {
    uint32_t size;          // sizeof(RkDraw) of the port
    float picture[4];       // the game picture in the window's image, in pixels: x, y, width, height
    float pixels_per_unit;  // pixels per layout unit at this size
} RkDraw;

typedef struct RkPluginHost RkPluginHost;

// What rk_plugin_init returns. The struct and the strings it points to stay valid while the process runs (a static).
typedef struct {
    uint32_t size;          // sizeof(RkPluginInfo) as the plugin was built
    uint32_t api_version;   // RK_PLUGIN_API_VERSION as the plugin was built
    const char *id;         // 1..24 of a-z, 0-9 and '_': unique among the loaded plugins; names the plugin's settings
    const char *name;       // shown on its mod's row and in the log, UTF-8
    const char *version;    // likewise ("1.0.0")
    void *user;             // handed back to every callback
    // Each read of the pad by the game, on the thread that reads it (the game's input thread), about once a frame.
    // Not while the port's menu or a text entry has the input. in->consume takes buttons away from the game.
    void (*input)(void *user, RkInput *in);
    // The port's overlay, on the present thread, once a frame while the port's menu is closed and the plugin asked
    // for it in the last quarter second (request_draw). The draw_* host functions work here only.
    void (*draw)(void *user, const RkDraw *d);
} RkPluginInfo;

struct RkPluginHost {
    uint32_t size;          // sizeof(RkPluginHost) of the port: a function past it is missing (RK_HOST_HAS)
    uint32_t api_version;   // RK_PLUGIN_API_VERSION of the port
    RkPlugin *plugin;       // this plugin's handle
    const char *mod_dir;    // the plugin's mod folder, UTF-8: its own files go there

    // ---- any thread
    // A line in logs/rekarina.log after "plugin <id>: " (printf format, UTF-8).
    void (*log)(RkPlugin *p, const char *fmt, ...);
    // The plugin's settings: rekarina.ini keys plugin_<id>_<key> under [plugins] (key: 1..31 of a-z, 0-9 and '_').
    // setting_get: the value, or NULL when unset; the string stays valid while the process runs. setting_set writes
    // rekarina.ini at once: call it when a value changes, not every frame.
    const char *(*setting_get)(RkPlugin *p, const char *key);
    void (*setting_set)(RkPlugin *p, const char *key, const char *value);
    // The game and the port now; out->size is set by the caller.
    void (*game_state)(RkPlugin *p, RkGameState *out);
    // The boxes of the buttons the game's menu in front shows (the pause screen's page and its buttons), in layout
    // units, refreshed a few times a second; at most max of them, the count returned. 0 while no menu is in front.
    int (*game_buttons)(RkPlugin *p, float (*boxes)[4], int max);
    // The language of the port's menu: "en", "de", "fr", "pt-BR", "zh-Hans", ... (follows a change of the setting).
    const char *(*ui_language)(RkPlugin *p);

    // ---- the input callback only
    // Claims box (layout units) for the pointer for the next quarter second: while the pointer is over it the game's
    // menu takes no hover and no click there; the plugin gets them (RkInput.hovered, .clicked) under id (1..1000).
    // Call it in every input call while the box should stay claimed.
    void (*pointer_box)(RkPlugin *p, int id, const float box[4]);
    // The draw callback runs for the next quarter second (the overlay stays up meanwhile). Call it in every input
    // call while there is something to draw.
    void (*request_draw)(RkPlugin *p);
    // The port's settings menu (F1): whether it is open, and open (1) or close (0) it, as F1 does.
    int (*menu_is_open)(RkPlugin *p);
    void (*menu_open)(RkPlugin *p, int open);

    // ---- the draw callback only (layout units; a call outside it does nothing)
    // A filled box with rounded corners (rounding: the corners' radius) and an edge of one pixel (0: none).
    void (*draw_rect)(RkPlugin *p, const float box[4], uint32_t fill, uint32_t edge, float rounding);
    // A line of text: x its left end, y the middle of its letters, size its height. Returns its width.
    float (*draw_text)(RkPlugin *p, float x, float y, float size, uint32_t color, int font, const char *utf8);
    float (*text_width)(RkPlugin *p, float size, int font, const char *utf8);
    // A button plate in the look of the port's menu: dark glass, lit while lit is 1, the label in the menu's small
    // capitals with a key cap before it (key: "F1", "RS", ...; NULL or "" none), both fitted to the box.
    void (*draw_plate)(RkPlugin *p, const float box[4], const char *label, const char *key, int lit);
};

// 1 when the port's host table has the function or field f (a plugin built for a later version on an older port).
#define RK_HOST_HAS(host, f) ((host)->size >= offsetof(RkPluginHost, f) + sizeof((host)->f))

// The plugin's entry, exported under this name. api_version: the port's. Returns what the plugin is, or NULL when it
// does not want to run (say why with host->log first). Runs on the main thread at start; host stays valid while the
// process runs.
typedef const RkPluginInfo *(*RkPluginInitFn)(const RkPluginHost *host, uint32_t api_version);
#define RK_PLUGIN_ENTRY "rk_plugin_init"
#ifndef RK_PLUGIN_PORT   // the port's own files (runtime/plugins.c) define it and do not export the entry
RK_PLUGIN_EXPORT const RkPluginInfo *rk_plugin_init(const RkPluginHost *host, uint32_t api_version);
#endif

#ifdef __cplusplus
}
#endif
