// The Steam Deck's own vibration for the game's: tones on the two actuators behind its trackpads.
//
// The Deck has no rumble motors. Steam Input plays a game's rumble on those actuators as pulse trains made from the two
// motor strengths an XInput pad has, and this game's vibration loses most of itself there: it is two bands a side, each
// at its own frequency, mostly at small amplitudes. Here each side's trackpad plays a tone at the frequency of its
// stronger band, as loud as both bands together. The Longshot project did this first and measured it on a Deck LCD
// (deck_haptics.rs, read for behaviour; its peaks were 6 dB louder than Steam's rumble there).
//
// The report is Valve's haptic command as SDL's steam/controller_structs.h has it (ID_TRIGGER_HAPTIC_CMD 0xEA,
// MsgTriggerHaptic; zlib licence): an unnumbered feature report with the pad (0 left, 1 right), the command (3, a tone),
// the intensity (0: the user's), the gain (signed dB: 0 is the top and never exceeded, more can harm the actuators), the
// frequency in Hz and the length in ms (both little-endian).
//
// A tone lasts TONE_MS and goes out again every RESEND_MS while it plays, so the Deck falls silent by itself within
// TONE_MS when the game ends or hangs. The writes run on a thread of their own: a feature report waits for the
// controller, and the gamepad thread reads the buttons.
#include <math.h>
#include <stdio.h>
#include <string.h>

#include <SDL3/SDL_hidapi.h>
#include <SDL3/SDL_error.h>

#include "deck_haptics.h"
#include "host.h"
#include "platform/platform.h"

enum { TONE_MS = 150, RESEND_MS = 60, HOLD_MS = 200, GAIN_MIN_DB = -30, HZ_MIN = 100, HZ_MAX = 1000 };

static PlatMutex lock = PLAT_MUTEX_INIT;
static PlatCond wake = PLAT_COND_INIT;
// under the lock: the node asked for ("" none) and which one that is, the game's newest values and until when they hold
static char want_path[256];
static unsigned want_gen;
static InputVibration want[2];
static uint64_t want_until_ms;
static int news;                     // ... came since the thread last looked
static int started;
static volatile int32_t ready;       // the node is open and took a report

int deck_haptics_tone(const InputVibration *v, int *gain_db, int *hz) {
    float l = v->amp_low > 0 ? v->amp_low : 0, h = v->amp_high > 0 ? v->amp_high : 0;   // NaN: 0
    float a = sqrtf(l * l + h * h);
    if (!(a > 0)) return 0;
    float db = roundf(20.0f * log10f(a < 1 ? a : 1));
    if (db < GAIN_MIN_DB) return 0;
    float f = h > l ? v->freq_high : v->freq_low;
    if (!(f > 0) || !isfinite(f)) f = h > l ? 320 : 160;
    *gain_db = (int)db;
    *hz = (int)(f < HZ_MIN ? HZ_MIN : f > HZ_MAX ? HZ_MAX : f + 0.5f);
    return 1;
}

void deck_haptics_report(int pad, const InputVibration *v, uint8_t out[DECK_HAPTICS_REPORT]) {
    int db, hz;
    memset(out, 0, DECK_HAPTICS_REPORT);   // byte 0: the report has no number
    out[1] = 0xEA, out[2] = 8, out[3] = (uint8_t)pad, out[4] = 3;
    if (v && deck_haptics_tone(v, &db, &hz)) {
        out[6] = (uint8_t)(int8_t)db;
        out[7] = (uint8_t)hz, out[8] = (uint8_t)(hz >> 8);
        out[9] = (uint8_t)TONE_MS, out[10] = (uint8_t)(TONE_MS >> 8);
    } else {
        out[6] = 0x80, out[10] = 0x80;   // -128 dB: the tone that plays ends
    }
}

static int send(SDL_hid_device *dev, int pad, const InputVibration *v) {
    uint8_t b[DECK_HAPTICS_REPORT];
    deck_haptics_report(pad, v, b);
    return SDL_hid_send_feature_report(dev, b, sizeof b) == (int)sizeof b;
}

static void run(void *arg) {
    (void)arg;
    SDL_hid_device *dev = NULL;
    unsigned gen = 0;
    int refused = 0;                 // this node refused a report: Steam's rumble until another one comes
    InputVibration now_v[2];
    uint8_t sent[2][DECK_HAPTICS_REPORT] = {{0}};
    uint64_t sent_ms[2] = {0};
    int playing = 0;
    for (;;) {
        char path[sizeof want_path];
        plat_mutex_lock(&lock);
        while (gen == want_gen && !news && !playing) plat_cond_wait(&wake, &lock);
        news = 0;
        int other = gen != want_gen;
        gen = want_gen;
        memcpy(path, want_path, sizeof path);
        memcpy(now_v, want, sizeof now_v);
        int on = plat_now_ns() / 1000000u < want_until_ms;
        plat_mutex_unlock(&lock);
        if (other) {
            __atomic_store_n(&ready, 0, __ATOMIC_RELEASE);
            if (dev) SDL_hid_close(dev);
            dev = path[0] ? SDL_hid_open_path(path) : NULL;
            refused = 0, playing = 0;
            // taken only once it takes both pads' silence, which changes nothing: a node that refuses leaves Steam's rumble
            int ok = dev && send(dev, 0, NULL) && send(dev, 1, NULL);
            if (path[0]) rt_log("vibration: the Steam Deck's trackpads %s", ok ? "play the game's vibration, each side at its own pitch (deck_haptics = 0: Steam's rumble)"
                                                                               : "take no haptics report: Steam's rumble plays");
            if (path[0] && !ok) rt_log("vibration: ... %s", SDL_GetError()), refused = 1;
            for (int s = 0; s < 2; s++) deck_haptics_report(s, NULL, sent[s]);
            __atomic_store_n(&ready, ok, __ATOMIC_RELEASE);
        }
        if (!dev || refused) continue;
        playing = 0;
        for (int s = 0; s < 2 && !refused; s++) {
            uint8_t b[DECK_HAPTICS_REPORT];
            int db, hz, sound = on && deck_haptics_tone(&now_v[s], &db, &hz);
            deck_haptics_report(s, sound ? &now_v[s] : NULL, b);
            uint64_t t = plat_now_ns() / 1000000u;
            playing |= sound;
            if (!memcmp(b, sent[s], sizeof b) && !(sound && t - sent_ms[s] >= RESEND_MS)) continue;
            if (SDL_hid_send_feature_report(dev, b, sizeof b) != (int)sizeof b) {
                rt_log("vibration: the Steam Deck's trackpads refused a haptics report (%s): Steam's rumble plays", SDL_GetError());
                __atomic_store_n(&ready, 0, __ATOMIC_RELEASE);
                refused = 1, playing = 0;
                break;
            }
            memcpy(sent[s], b, sizeof b), sent_ms[s] = t;
        }
        if (playing) plat_wait_ns(15000000);   // the next change, or the tone again before it ends
    }
}

void deck_haptics_node(const char *path) {
    plat_mutex_lock(&lock);
    if (strcmp(path ? path : "", want_path)) {
        snprintf(want_path, sizeof want_path, "%s", path ? path : "");
        want_gen++;
        if (!started && want_path[0]) started = plat_thread_spawn(run, NULL, "deck haptics", 0) ? 1 : -1;
        plat_cond_signal(&wake);
    }
    plat_mutex_unlock(&lock);
}

int deck_haptics_ready(void) { return __atomic_load_n(&ready, __ATOMIC_ACQUIRE); }

void deck_haptics_play(const InputVibration v[2], uint32_t ms) {
    plat_mutex_lock(&lock);
    memcpy(want, v, sizeof want);
    want_until_ms = plat_now_ns() / 1000000u + (ms < HOLD_MS ? ms : HOLD_MS);
    news = 1;
    plat_cond_signal(&wake);
    plat_mutex_unlock(&lock);
}
