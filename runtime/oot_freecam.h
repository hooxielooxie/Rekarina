// The free camera (oot_freecam.c): the view flown by the player with the game held still. OoT only; elsewhere it is off.
#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

int oot_freecam_ready(void);   // 1 when the game has the site
int oot_freecam_on(void);      // 1 during a flight
void oot_freecam_start(void);  // any thread
// input.c: 1 while the flight has the input; the mouse's counts with the player's sensitivity
int oot_freecam_input(uint64_t buttons, int32_t lx, int32_t ly, int32_t rx, int32_t ry);
void oot_freecam_mouse(int32_t dx, int32_t dy, float sens);

#ifdef __cplusplus
}
#endif
