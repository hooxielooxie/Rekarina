// The Cheats tab of the in-game menu: in OoT the Tools first (travel, the hero's age, the time of day, a place kept:
// tools_block, oot_tools.h), then the cheats of the mods' cheat files (cheats.c), a heading per mod in the Mods tab's
// order, then a row per cheat in file order and a line per group label of the file; a cheat that cannot be switched
// here is greyed out with the reason. While code cheats wait for a rebuild, a row on top restarts the game into it.
#include <stdio.h>
#include <string.h>

#include "imgui.h"
#include "ui/option_rows.h"

extern "C" {
#include "cheats.h"
#include "ui_text.h"
}
#ifdef GAME_OOT
#include "oot_tools.h"
#include "oot_freecam.h"

// The Tools: each row's value is picked with left and right and done with A or Enter (the note beside the label says
// so once the pick differs from what is). Travel, the age and the way back close the menu, so the trip shows; the
// state of the last request stands beside its row until the next. Returns true when the menu should close.
static bool tools_block(void) {
    static const int times[4] = {6 * 3600, 12 * 3600, 18 * 3600, 0};
    static const UiTextId time_names[4] = {UI_MENU_TOOLS_MORNING, UI_MENU_TOOLS_NOON, UI_MENU_TOOLS_EVENING,
                                           UI_MENU_TOOLS_NIGHT};
    static int pick = -1, age_pick = -1, age_seen = -1, time_pick = -1, last_row;
    static char value[192], note[192];
    bool close = false;
    opt_text(UI_MENU_TOOLS_INTRO, true);
    opt_group(UI_MENU_TOOLS);
    char map[64];
    int child = -1;
    bool here = oot_place_current(map, sizeof map, &child) != 0;
    int n = oot_tools_dests(), st = oot_tools_state();
    const char *status = st == OOT_TOOLS_WAITING ? menu_text(UI_MENU_TOOLS_WAITING)
                         : st == OOT_TOOLS_NOT_NOW ? menu_text(UI_MENU_TOOLS_NOT_NOW)
                         : st == OOT_TOOLS_FAILED  ? menu_text(UI_MENU_TOOLS_FAILED)
                                                   : NULL;
    // where to travel: the place the hero is in when the page first shows
    if (n > 0 && (pick < 0 || pick >= n)) pick = oot_tools_dest_here() >= 0 ? oot_tools_dest_here() : 0;
    // every place's name as the row and its list show it (a boss room as "<the dungeon>: boss")
    static char names[64][112];
    static const char *name_v[64];
    int nn = n > 64 ? 64 : n;
    for (int i = 0; i < nn; i++) {
        int boss = 0;
        const char *name = oot_tools_dest(i, &boss);
        if (boss) snprintf(names[i], sizeof names[i], menu_text(boss == 2 ? UI_MENU_TOOLS_FINAL : UI_MENU_TOOLS_BOSS), name);
        else snprintf(names[i], sizeof names[i], "%s", name);
        name_v[i] = names[i];
    }
    snprintf(value, sizeof value, "%s", nn > 0 ? names[pick >= 0 && pick < nn ? pick : 0] : n < 0 ? "..." : "");
    if (!here) opt_disable_next(UI_MENU_TOOLS_NO_HERO);
    else if (n == 0) opt_disable_next(UI_MENU_TOOLS_NO_NAMES);
    // left and right step through the places; Enter, A or a click shows them all, and the one picked there goes
    // (a player asked for it: stepping through 42 places to find one, 2026-12-19)
    int r = 0;
    int to = opt_step_list("##tools_travel", menu_text(UI_MENU_TOOLS_TRAVEL), value,
                           status && last_row == 1 ? status : menu_text(UI_MENU_TOOLS_GO), menu_text(UI_MENU_TOOLS_TRAVEL_DESC),
                           name_v, nn, pick, &r);
    if ((r == -1 || r == 1) && nn > 0) pick = (pick + r + nn) % nn;
    if (to >= 0) pick = to, oot_tools_travel(pick), last_row = 1, close = true;

    // the age: the pick follows the hero's own until it is stepped
    if (child != age_seen) age_seen = child, age_pick = child;
    if (!here || child < 0) opt_disable_next(UI_MENU_TOOLS_NO_HERO);
    bool age_differs = age_pick >= 0 && age_pick != child;
    r = opt_step_text("##tools_age", menu_text(UI_MENU_TOOLS_AGE),
                      age_pick < 0 ? "" : menu_text(age_pick ? UI_MENU_TOOLS_CHILD : UI_MENU_TOOLS_ADULT),
                      status && last_row == 2 ? status : menu_text(age_differs ? UI_MENU_TOOLS_SWITCH : UI_MENU_TOOLS_RELOADS),
                      menu_text(UI_MENU_TOOLS_AGE_DESC));
    if ((r == -1 || r == 1) && age_pick >= 0) age_pick = !age_pick;
    if (r == 2 && age_differs) oot_tools_age(age_pick), last_row = 2, close = true;

    // the time of day: the pick starts at the part of the day it is
    if (time_pick < 0) {
        int t = oot_day_seconds();
        time_pick = t < 0 ? 0 : t < 6 * 3600 ? 3 : t < 12 * 3600 ? 0 : t < 18 * 3600 ? 1 : 2;
    }
    if (!here) opt_disable_next(UI_MENU_TOOLS_NO_HERO);
    else if (oot_tools_time_still() == 1) opt_disable_next(UI_MENU_TOOLS_TIME_STILL);
    r = opt_step_text("##tools_time", menu_text(UI_MENU_TOOLS_TIME), menu_text(time_names[time_pick]),
                      status && last_row == 3 ? (st == OOT_TOOLS_FAILED ? menu_text(UI_MENU_TOOLS_TIME_STILL) : status)
                                              : menu_text(UI_MENU_TOOLS_SET),
                      menu_text(UI_MENU_TOOLS_TIME_DESC));
    if (r == -1 || r == 1) time_pick = (time_pick + r + 4) % 4;
    if (r == 2) oot_tools_time(times[time_pick]), last_row = 3;

    // the camera off the hero: the menu closes and the flight begins
    if (oot_freecam_ready()) {
        if (!here) opt_disable_next(UI_MENU_TOOLS_NO_HERO);
        if (opt_button("##tools_freecam", UI_MENU_TOOLS_FREECAM, UI_MENU_TOOLS_FREECAM_DESC)) oot_freecam_start(), close = true;
    }

    // a place kept, and the way back to it
    if (!here) opt_disable_next(UI_MENU_TOOLS_NO_HERO);
    if (opt_button("##tools_remember", UI_MENU_TOOLS_REMEMBER, UI_MENU_TOOLS_REMEMBER_DESC)) oot_tools_remember();
    int minutes = 0;
    char kept[96];
    bool have = oot_tools_kept(kept, sizeof kept, &minutes) != 0;
    if (have && minutes > 0) snprintf(note, sizeof note, menu_text(UI_MENU_TOOLS_AGO), kept, minutes);
    else if (have) snprintf(note, sizeof note, menu_text(UI_MENU_TOOLS_JUST_NOW), kept);
    if (!here) opt_disable_next(UI_MENU_TOOLS_NO_HERO);
    else if (!have) opt_disable_next(UI_MENU_TOOLS_NOTHING_KEPT);
    r = opt_text_row("##tools_return", menu_text(UI_MENU_TOOLS_RETURN), "",
                     status && last_row == 4 ? status : have ? note : NULL, menu_text(UI_MENU_TOOLS_RETURN_DESC), false);
    if (r == 2 && have) oot_tools_return(), last_row = 4, close = true;
    return close;
}
#endif

// Returns 1 when "Rebuild the game now" was chosen: the menu then asks to restart (ui/menu.cpp restart_confirm); 2 when
// a tool asks the menu to close.
extern "C" int tab_cheats(float scale) {
    opt_begin("##cheats", scale);
    static char line[512], desc[768], buttons[192];
    int closing = 0;
#ifdef GAME_OOT
    if (tools_block()) closing = 2;
    opt_group(UI_MENU_TOOLS_MOD_CHEATS);
#endif
    int n = cheats_count();
    if (!n) {
        snprintf(line, sizeof line, menu_text(UI_MENU_CHEATS_NONE), cheats_file()[0] ? cheats_file() : "<build id>.txt");
        opt_text_str(line);
        opt_end();
        return closing;
    }
    bool rebuild =
        cheats_rebuild_pending() && opt_button("##restart", UI_MENU_CHEATS_REBUILD, UI_MENU_CHEATS_REBUILD_DESC);
    for (int i = 0; i < n; i++) {
        const CheatInfo *c = cheats_info(i);
        if (!i || strcmp(c->mod, cheats_info(i - 1)->mod)) {
            int listed = 0;
            for (int j = i; j < n && !strcmp(cheats_info(j)->mod, c->mod); j++)
                listed += cheats_info(j)->kind != CHEAT_HEADING;
            snprintf(line, sizeof line, menu_text(UI_MENU_CHEATS_MOD), c->mod, listed);
            opt_group_text(line);
        }
        UiTextId text = UI_MENU_CHEAT_CODE_DESC;
        switch (c->kind) {
        case CHEAT_HEADING:
            if (!strstr(c->name, "TID=")) opt_text_str(c->name);   // the file's title line only names the game
            continue;
        case CHEAT_CODE: break;
        case CHEAT_KEY: text = UI_MENU_CHEAT_KEY_DESC; break;
        case CHEAT_DATA: text = UI_MENU_CHEAT_DATA_DESC; break;
        case CHEAT_MASTER: text = UI_MENU_CHEAT_MASTER_DESC, opt_disable_next(UI_MENU_CHEAT_MASTER); break;
        case CHEAT_RESTORE: text = UI_MENU_CHEAT_RESTORE_DESC, opt_disable_next(UI_MENU_CHEAT_RESTORE); break;
        case CHEAT_REBUILD: text = UI_MENU_CHEAT_REBUILD_DESC, opt_disable_next(UI_MENU_CHEAT_REBUILD); break;
        case CHEAT_UNSUPPORTED:
            text = UI_MENU_CHEAT_UNSUPPORTED_DESC, opt_disable_next(UI_MENU_CHEAT_UNSUPPORTED);
            break;
        }
        if (c->kind == CHEAT_KEY)
            snprintf(desc, sizeof desc, menu_text(text), cheats_buttons(c->buttons, buttons, sizeof buttons));
        else if (c->kind == CHEAT_UNSUPPORTED)
            snprintf(desc, sizeof desc, "%s %s", menu_text(text), c->note);
        else
            snprintf(desc, sizeof desc, "%s", menu_text(text));
        if (opt_toggle_text(c->key, c->name, desc, cheats_on(i) != 0)) {
            cheats_set(i, !cheats_on(i));
            opt_save_soon();
        }
    }
    opt_end();
    return rebuild ? 1 : closing;
}
