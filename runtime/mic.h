// The PC's microphone behind the game's audio input streams (ns2_host.c, "audio input"). REKARINA_MIC names the
// recording device: unset or "default" the system's default microphone, "off" silence (the game still gets its
// streams, as from a console in a quiet room), "none" no input device at all (a test of the old way), or the device's
// name as the menu's Microphone row lists it. A device opens when the game starts to listen, on a thread of its own
// (ns2_host.c mic_main), and closes 3 s after it stops unless it starts again in that time.
#pragma once

int mic_capture_open(int rate, int channels, int sample_bytes);   // a capture of that format: a handle, -1 none
void mic_capture_close(int h);
int mic_capture_available(int h);                                 // frames captured and not read yet
int mic_capture_read(int h, void *out, int frames);               // frames copied into out
void mic_capture_drop(int h, int frames);                         // frames thrown away (the oldest first)
void mic_capture_clear(int h);                                    // all it holds thrown away

// The menu's Microphone row: the PC's recording devices (names valid until the next call), at most max. The system is
// asked at most once a second on a thread of its own and the call never waits: the first one knows none yet.
int mic_device_names(const char **names, int max);
