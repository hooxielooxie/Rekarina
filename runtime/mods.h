// Player mods (mods.c): one folder per mod under mods/ next to rekarina.exe (REKARINA_MODS_DIR), unpacked as emulators take
// them: <mod>/romfs, <mod>/exefs and <mod>/cheats, the Atmosphere layout (atmosphere/contents/<title id>/romfs,
// atmosphere/exefs_patches/<name>/*.ips) or TKMM's merged output (romfs or romfslite, exefs, cheats), and the port's
// own <mod>/plugin (a plugin library, plugins.c and rekarina_plugin.h). ExeFS patch
// files (.ips, .pchtxt) for the game's main are patch sets the setup builds into the game (tools/exefs_patches.py),
// switched with their mod (mods_exefs_switch). The list is scanned once at start (romfs.c overlay_init);
// its order and switches live in rekarina.ini [mods] (REKARINA_MODS_ORDER: names top first, separated by '|';
// REKARINA_MODS_DISABLED: names switched off). The top mod wins a file two mods replace. A plugin library runs only once
// the player allowed that file (REKARINA_MODS_PLUGINS_ALLOWED, mods_plugin_allow).
#pragma once
#include <stdint.h>

// The game's title id as the folders of the Atmosphere layouts spell it. (The Switch 2 game's was missing: its build
// looked for the other game's folder, so a mod unpacked for an SD card showed as empty.)
#ifdef GAME_OOT
#define MODS_TITLE "0400486024DEC000"
#else
#define MODS_TITLE "0100F2C0115B6000"
#endif

// ModInfo.kind bits. MOD_SUBSDK: Switch code modules in its exefs; MOD_DLL: a plugin library of the port's own.
enum { MOD_ROMFS = 1, MOD_EXEFS = 2, MOD_SUBSDK = 4, MOD_CHEATS = 8, MOD_DLL = 16 };
typedef enum {
    MOD_OK,
    MOD_EMPTY,          // no RomFS file, no ExeFS patch, no cheat file
    MOD_PLUGIN,         // has Switch code modules (exefs/subsdk*, a replaced exefs/main): the port cannot load the Switch's
                        // modules, so the whole mod stays off (its RomFS files may expect that code). A plugin library
                        // of the port's own (MOD_DLL) is not this: plugins.c loads it
    MOD_EXEFS_LATER,    // has ExeFS patches for this game's main that the game was built without: the rebuild at the
                        // next start builds them in; the whole mod stays off until then
    MOD_EXEFS_UNSUPPORTED,   // an ExeFS patch file the port cannot apply (note says why): its ExeFS patches are left
                             // out, its RomFS files and cheats are used (a translation mod that 1.2.10 ran without
                             // its code patch kept working there)
    MOD_EXEFS_OTHER,    // only ExeFS patches, all for another game version
    MOD_BAD_NAME,       // its folder name holds '|', the separator of the order keys
} ModProblem;

typedef struct {
    char name[256];        // folder name, UTF-8
    char romfs[2048];      // UTF-8 path of its RomFS root; "" none
    char exefs[2048];      // UTF-8 path of its ExeFS folder; "" none
    char cheats[2048];     // UTF-8 path of its cheats folder; "" none
    int kind, enabled;
    ModProblem problem;
    uint32_t replaced, added, overridden;   // romfs.c: files served (replacing / added), files a higher mod serves
    uint32_t other_version;                 // files for another game version (RomFS *.Product.<n>.*, ExeFS patches
                                            // for another build), not used
    char overridden_by[256];                // the first higher mod that took one of its files
    char note[256];                         // MOD_EXEFS_UNSUPPORTED: why
    uint32_t pending, pending_key;          // ExeFS patch files the build lacks; FNV-1a of their names and contents
    int nsets;
    uint32_t sets[16];                      // the built patch sets mod_<hash> of its ExeFS patch files
    char overrides[256];                    // the port's own patch sets its patches replace, comma separated
    char plugin[2048];                      // UTF-8 path of its plugin library (MOD_DLL); "" none
    int plugin_state;                       // plugins.c: MOD_PLUGIN_* of that library at this start
    char plugin_note[256];                  // MOD_PLUGIN_RUNNING: its name and version; MOD_PLUGIN_REFUSED: why
    char plugin_sha[65];                    // SHA-256 of the library, hex; "" when it could not be read
} ModInfo;
// ModInfo.plugin_state. NONE also for a mod that was off at start; WAITING: the player has not allowed this library
// (this file, by its hash) yet, so it was not loaded.
enum { MOD_PLUGIN_NONE, MOD_PLUGIN_RUNNING, MOD_PLUGIN_REFUSED, MOD_PLUGIN_WAITING };

void mods_scan(void);              // once; later calls return at once
const char *mods_dir(void);        // the folder scanned (default: <dir of rekarina.exe>/mods)
int mods_count(void);
ModInfo *mods_at(int i);           // 0 = top of the order; NULL out of range
// Menu edits (present path). They change the list mods_at shows and write REKARINA_MODS_ORDER / REKARINA_MODS_DISABLED with
// cfg_set; romfs.c used the start state, so they apply at the next start.
void mods_set_enabled(int i, int on);
void mods_move(int i, int delta);  // -1 up, +1 down; nothing at the ends
int mods_changed(void);            // 1 when the order or a switch differs from the start
// The allowance of plugin libraries: REKARINA_MODS_PLUGINS_ALLOWED lists "<sha256>:<folder name>" entries separated by
// '|'. A library runs only when its mod's entry holds its current hash, so a new plugin and a changed file wait for the
// player. mods_plugin_allowed: 1 when m's library is allowed (now, cfg_get: an allowance given in the menu counts at
// once). mods_plugin_allow: records m's library (replacing an older entry of the same folder), written with cfg_set;
// it loads at the next start. Switching a mod off keeps its allowance.
int mods_plugin_allowed(const ModInfo *m);
void mods_plugin_allow(const ModInfo *m);
// After rt_patches_init: the patch sets of the enabled mods' ExeFS patches on, the port's own sets they replace off.
void mods_exefs_switch(void);
// The ExeFS patch files of the enabled mods that the build lacks, their FNV-1a mixed into *key (cheats.c starts the
// rebuild for them).
int mods_exefs_pending(uint32_t *key);
// The hex of the game main's build id (64 digits), "" when exefs/main cannot be read.
const char *mods_main_build_id(void);
