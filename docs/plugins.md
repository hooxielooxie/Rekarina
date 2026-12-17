# Writing a plugin

A plugin is a library the port loads at start from a mod's `plugin` folder ([mods.md](mods.md), "Plugins"): a DLL on
Windows, a `.so` on Linux. It talks to the port through one C header, [runtime/rekarina_plugin.h](../runtime/rekarina_plugin.h),
and links against nothing of the port's. This page is the guide; the header is the reference, every field and function
is described there.

What a plugin can do (interface version 1):

- write lines into the game's log, and keep settings in `rekarina.ini`;
- see whether the game's pause screen is shown and which of its pages is in front, where the buttons of the game's
  menu in front are, whether the port's settings menu is open, which device the player uses and the menu's language;
- read every pad read of the game and take buttons away from it;
- claim boxes of the screen for the mouse pointer: hovers and clicks there go to the plugin, not to the game's menu;
- draw boxes, text and button plates in the look of the port's menu over the game picture;
- open and close the port's settings menu.

It cannot read or write the game's memory or call the game's code: that stays with the port's own patches.

A plugin runs only after the player allowed its file ([mods.md](mods.md), "Allowing a plugin"): the game asks once,
names your mod and your library, and records the library's SHA-256. Every new build of your plugin is a new file, so
players are asked again after an update; say so in your mod's notes. While you develop, allow your build once in the
Mods tab after each change, or test it with `--probe-plugins` first, which needs no allowance.

## The entry

The library exports one function, `rk_plugin_init`. The port calls it once at start, on the main thread, before the
game's code runs, with a host table (`RkPluginHost`) and the port's interface version. It returns a static
`RkPluginInfo`: its id, name and version, the interface version it was built for, a user pointer and its callbacks.

```c
#include "rekarina_plugin.h"

static const RkPluginHost *host;

// The game's pad read, about once a frame: keep the overlay up while the pause screen shows.
static void on_input(void *user, RkInput *in) {
    (void)user, (void)in;
    RkGameState s = {.size = sizeof s};
    host->game_state(host->plugin, &s);
    if (s.pause_shown) host->request_draw(host->plugin);
}

// The overlay, on the present thread.
static void on_draw(void *user, const RkDraw *d) {
    (void)user, (void)d;
    host->draw_text(host->plugin, -1800, 980, 60, RK_RGBA(232, 219, 189, 255), RK_FONT_TITLE, "Hello");
}

RK_PLUGIN_EXPORT const RkPluginInfo *rk_plugin_init(const RkPluginHost *h, uint32_t api_version) {
    static const RkPluginInfo info = {
        .size = sizeof info, .api_version = RK_PLUGIN_API_VERSION, .id = "hello", .name = "Hello",
        .version = "1.0.0", .input = on_input, .draw = on_draw,
    };
    (void)api_version;
    host = h;
    h->log(h->plugin, "running on interface %u", h->api_version);
    return &info;
}
```

Return NULL to stay out (after a `host->log` line saying why). The port refuses a library without the entry, a plugin
built for a newer interface than its own, and an id that is not 1 to 24 of `a-z`, `0-9` and `_` or that a plugin
higher in the mods' order already has. A refused plugin's mod row on the Mods tab and the log say why.

## Building

The header is plain C (C99, or C++ through its `extern "C"`); copy it into your project or point the compiler at
the port's `runtime` folder. Build a 64-bit library.

Clang for Windows (the MSYS2 UCRT64 one of [building.md](building.md), or the `llvm\bin\clang.exe` that comes with
Rekarina's setup):

```
clang -shared -O2 -Wall -I <rekarina>\runtime -o menu_button.dll menu_button.c
```

MSVC, from a "x64 Native Tools" prompt:

```
cl /LD /O2 /W4 /I <rekarina>\runtime menu_button.c /Fe:menu_button.dll
```

Linux:

```
clang -shared -fPIC -O2 -Wall -I <rekarina>/runtime -o menu_button.so menu_button.c
```

A plugin in C++ links its C++ runtime statically (`-static-libstdc++`, or `/MT` with MSVC), or ships the runtime's
libraries beside it in `plugin`: the port looks for a plugin's imports in its own folder first. The folder then holds
several libraries, and the plugin's own is named `plugin.dll`.

To check a build without starting the game, run the port's probe on it:

```
set REKARINA_PLUGIN_PROBE=C:\path\to\menu_button.dll
Rekarina.exe --probe-plugins
```

It loads the plugin from a made-up mods folder beside the exe and drives it without the game: its `input` callback on
made-up states (in play, each page of the pause screen, with a mouse click on each box it claims and with the right
stick held) and prints, for each, what it took from the pad, whether it opened the menu and whether it asked to draw.
Its own log lines come with it.

## Threads

| Callback | Thread | When |
|---|---|---|
| `rk_plugin_init` | the main thread | once, at start, before the game's code runs |
| `input` | the guest thread that reads the pad for the game | every pad read of the game (about once a frame) while the game has the input: not while the port's menu or a text entry is open |
| `draw` | the present thread, under the present lock | every presented frame while the port's menu is closed and the plugin called `request_draw` in the last quarter second |

A callback must return quickly: `input` holds up the game's frame, `draw` the picture. Do slow work (files, the
network) on a thread of your own. State that two callbacks share (a hover read in `input` and drawn in `draw`) needs
atomics or a lock.

The host functions say where they may be called:

| Functions | From |
|---|---|
| `log`, `setting_get`, `setting_set`, `game_state`, `game_buttons`, `ui_language` | any thread (`setting_set` writes `rekarina.ini`: call it when a value changes, not every frame) |
| `pointer_box`, `request_draw`, `menu_is_open`, `menu_open` | the `input` callback |
| `draw_rect`, `draw_text`, `text_width`, `draw_plate` | the `draw` callback; elsewhere they do nothing |

## Places and units

Boxes and points are in the game's layout units, the ones the game's own menus use: the picture is 3840 x 2160, the
origin is its middle, x grows to the right and y upward. A box is `{x0, y0, x1, y1}`. The port maps them onto the game
picture as it is shown (a letterbox or pillarbox included), so a box covers the same part of the game's menu at every
window size. `game_buttons` gives the boxes of the buttons the game's front menu shows, in the same units: a plugin
places its own things clear of them.

## Input

`RkInput.buttons` holds the pad bits of this read (`RK_PAD_BIT(RK_PAD_STICK_R)` and so on; a key bound to a button
sets the same bit), `pressed` the ones that came down since the game's previous read. Bits the plugin sets in
`consume` do not reach the game in this read, nor the plugins below it in the mods' order. Take only what the plugin
needs, only while it needs it: a button kept from the game in play is a button the player loses.

The mouse: while the game's menu has the pointer (keyboard and mouse in use, a menu of the game in front),
`game_state` gives its place. A plugin that wants clicks claims a box with `pointer_box` in every `input` call; while
the pointer is over a claimed box the game's menu takes no hover and no click there, `RkInput.hovered` names the box
and a left click there comes as `RkInput.clicked` in the next `input` call.

## Drawing

`draw_rect`, `draw_text` and `draw_plate` draw into the port's overlay, over the game picture and under the settings
menu. Colours are `RK_RGBA(r, g, b, a)`. `RK_FONT_TEXT` is the menu's text face, `RK_FONT_TITLE` its small capitals;
both carry the glyphs of the menu's language. `draw_plate` is a button in the look of the menu's own (dark glass, lit
while hovered, an optional key cap before the label). The overlay costs nothing while no plugin asks to draw:
`request_draw` keeps it up for a quarter second, so call it in each `input` call while there is something to show.

## Settings and text

`setting_get(p, "key")` and `setting_set(p, "key", "value")` read and write `plugin_<id>_key` under `[plugins]` in
`rekarina.ini`; the environment variable `REKARINA_PLUGIN_<ID>_<KEY>` wins over the file, as for the port's own
settings. `ui_language` is the language the port's menu shows (`"en"`, `"de"`, `"pt-BR"`, `"zh-Hans"`, ...): a plugin
with text of its own shows it in that language where it has it.

## Versions

`RK_PLUGIN_API_VERSION` is 1. When the header gains something, the number grows by one; nothing is moved or removed,
every struct only grows at its end and carries its size. So:

- a plugin built for version 1 runs on every later port;
- a plugin built for a later version is refused by an older port (the row says which version it needs);
- a plugin that wants to run on older ports too and uses something newer asks first: `RK_HOST_HAS(host, function)` for a
  host function, the `size` field for a struct's field.
