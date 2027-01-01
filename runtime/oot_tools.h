// The in-game menu's Tools (ui/cheats_tab.cpp): travel to a place, the hero's age, the time of day and a place kept,
// asked on the menu's thread and done on the game's (oot_warp.c, "the in-game menu's Tools"). OoT only.
#pragma once
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

enum { OOT_TOOLS_IDLE, OOT_TOOLS_WAITING, OOT_TOOLS_GOING, OOT_TOOLS_NOT_NOW, OOT_TOOLS_FAILED };

// The places to travel to: their count (the first call starts reading the game's names of them; -1 while it reads),
// a place's name in the game's language with boss 1 when it is the name of the dungeon whose boss room it is, 2 its
// last fight's room, 0 the place's own; and the place the hero is in (-1 none of them).
int oot_tools_dests(void);
const char *oot_tools_dest(int i, int *boss);
int oot_tools_dests_wait(void);   // the count, read now or waited for: for the menu font (oot_achievements.c)
int oot_tools_dest_here(void);

// The requests: each replaces the one before; the game takes it when no event plays and no map loads, within 15 s.
void oot_tools_travel(int i);
void oot_tools_age(int child);
void oot_tools_time(int seconds);   // seconds since midnight
void oot_tools_return(void);        // to the place kept
// OOT_TOOLS_*: WAITING until the game took the last request, GOING while its map loads, NOT_NOW when it waited 15 s
// for the game, FAILED when it could not be made.
int oot_tools_state(void);
// 1 while the game holds its clock (early in the story, or a grown-up's first night): the time of day cannot change
int oot_tools_time_still(void);

// The place kept: oot_tools_remember keeps where the hero stands (1, or 0 with no hero in play); oot_tools_kept gives
// its map's name and the minutes since (0 when none is kept).
int oot_tools_remember(void);
int oot_tools_kept(char *name, size_t n, int *minutes);

// oot_warp.c: the map the hero is in and his age (1 child, 0 grown-up, -1 unknown), 1 when seen in the last 5 s
int oot_place_current(char *map, size_t n, int *child);
int res_fov_areas_count(void);    // resolution.c: how many areas have a field of view of their own
void res_fov_areas_reset(void);   // none has any more
// oot_fps.c: the game's time of day in seconds since midnight, -1 not known
int oot_day_seconds(void);

#ifdef __cplusplus
}
#endif
