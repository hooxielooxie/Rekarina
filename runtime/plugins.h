// Plugins (plugins.c): the libraries mods bring in their plugin folder (mods.c finds them), loaded at start, and the
// port's seams to them. What a plugin sees is rekarina_plugin.h; docs/plugins.md is the author's guide.
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// rt_boot (boot.c), after the mods' ExeFS patches are switched: the plugin of every mod that is on and usable, in the
// mods' order. Each mod's row gets the result (ModInfo.plugin_state, plugin_note). Once.
void plugins_load(void);
int plugins_count(void);   // the plugins running; any thread
// The switched-on mods whose plugin waits for the player's permission (MOD_PLUGIN_WAITING) and is still not allowed:
// their count, and the first one's folder name into first (may be NULL). The menu's thread (it reads the mods list and
// rekarina.ini's allowance as the Mods tab does): the notice at the start and the Mods tab's cursor (ui/menu.cpp).
int plugins_waiting(char *first, size_t cap);

// input.c poll_blocked: the game's pad read while the game has the input. The plugins' input callbacks in the mods'
// order; the bits they consume leave *buttons.
void plugins_input(uint64_t *buttons);
// oot_menu_mouse.c menu_update, on the front menu screen's thread: the pointer over the game's menu (shown 0: the
// pointer is not the menu's now), in layout units; click: the left button went down. 1 when the pointer is over a box
// a plugin claimed: the click and the hover there are the plugin's, the game's menu does not take them.
int plugins_pointer(int shown, float x, float y, int click);
// ui/menu.cpp menu_overlay_frame, on the present thread: 1 while a plugin asked to draw (the overlay stays up).
int plugins_draw_wanted(void);
// ui/menu.cpp, on the present thread inside the overlay's frame, the menu closed: the plugins' draw callbacks.
// picture: the game picture in the swapchain image, pixels (x, y, w, h).
void plugins_draw(const float picture[4]);
// main.c crash_handler: the plugin whose callback the crashing thread was in, and the libraries loaded, into the log.
void plugins_crash_note(void);
// --probe-plugins (plugins_probe.c): the plugin folder's rules and the refusals, without game files.
int probe_plugins(void);

// The probe's stand-ins (plugins_probe.c): a game state (an RkGameState) and a counter of the opens asked for in place
// of the port's menu. NULL: the real ones.
void plugins_probe_hooks(const void *state, int *menu_opens);
// The pointer boxes the plugins claim now, at most max: boxes and their ids; the count.
int plugins_probe_boxes(float (*boxes)[4], int *ids, int max);

// ui/menu.cpp: the drawing behind the host table's draw functions, in layout units on the game picture of the frame
// plugins_draw runs; outside it they do nothing.
void menu_plugin_rect(const float box[4], uint32_t fill, uint32_t edge, float rounding);
float menu_plugin_text(float x, float y, float size, uint32_t color, int font, const char *utf8, int draw);
void menu_plugin_plate(const float box[4], const char *label, const char *key, int lit);

#ifdef __cplusplus
}
#endif
