// The Steam Deck's own vibration for the game's (deck_haptics.c): tones on the actuators behind its trackpads.
#pragma once
#include <stdint.h>

#include "input.h"

// The HID node of the Deck's own controls, NULL when it went away. The node is opened on the module's own thread.
void deck_haptics_node(const char *path);
// The node is open and took a report: the game's vibration goes to deck_haptics_play, not to Steam's rumble. Any thread.
int deck_haptics_ready(void);
// The game's left and right side as they are to be felt (strength and curve applied), held for at most ms milliseconds.
void deck_haptics_play(const InputVibration v[2], uint32_t ms);

// One side's tone: its gain (dB, at most 0) and its frequency; 0 for silence. Pure.
int deck_haptics_tone(const InputVibration *v, int *gain_db, int *hz);
// The feature report that plays v on a trackpad (0 left, 1 right), or with NULL ends its tone. Pure.
#define DECK_HAPTICS_REPORT 65
void deck_haptics_report(int pad, const InputVibration *v, uint8_t out[DECK_HAPTICS_REPORT]);
