// The save folder shared with other devices (rekarina.ini save_folder).
//
// A folder the player names so one save serves several devices: a cloud drive's folder, or one a sync tool keeps equal
// to a phone's. It holds the save's files as consoles and emulators keep them (file_name below) and nothing of ours.
// The game never plays from it: its save stays <profile>/save/<uid> with the commits and backups of fs_host.c. The two
// are made equal
//
//   at start, before the first save mount (save_folder_start), by the side that changed since they last were equal;
//   after each Commit (save_folder_put and save_folder_run), each file that differs renamed over the old one.
//
// <profile>/save-folder.txt holds the digest of the save both sides held last, and while the folder is being written the
// digest of the save going there. With them a start decides:
//
//   the folder holds no save       the game's is written to it;
//   the game has no save           the folder's is taken; not when it is the one both held last, as then a new
//                                  playthrough emptied the game's (installer/saves.py new_playthrough);
//   only the game's moved on       it is written to the folder, as is one whose writing a crash cut off;
//   only the folder's did          it is taken;
//   both did                       the one whose progress.sav was written last wins;
//   nothing recorded yet           the folder's is taken: the player has just named it.
//
// A save that loses its place without having been on both sides goes to <profile>/save-before-import/<time>/save, where
// the launcher's Saves page brings it back from; the one the game played also goes to save-backup, as at every Commit.
// A file that cannot be read, or is empty as a half-made one is, leaves both sides as they are until the next time.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "fs.h"
#include "host.h"
#include "platform/platform.h"

#define SLOTS 6
#define NFILES (2 + 2 * SLOTS)
#define FILE_MAX (16 << 20)   // a save's largest file has about 120 KB
#define PATH_CAP 1200

typedef struct {
    uint8_t *data[NFILES];   // NULL: the save does not have the file
    uint64_t size[NFILES];
    uint64_t digest;         // of the names, sizes and bytes; 0: no save
    int64_t written;         // when the newest progress.sav was written, seconds since 1970
} Save;

static char folder[1024], record[PATH_CAP], kept[PATH_CAP];   // folder empty: the setting is off
static uint64_t both, going;                                  // the record: see above; 0 none

static PlatMutex mu = PLAT_MUTEX_INIT;
static PlatCond idle_cv = PLAT_COND_INIT;
static Save *waiting;   // the newest committed save not written to the folder yet
static int running;     // a thread is in save_folder_run

static void file_name(int i, char out[32]) {
    if (i < 2) snprintf(out, 32, "%s", i ? "option.sav" : "account.sav");
    else snprintf(out, 32, "slot_%02d/%s", (i - 2) / 2, i & 1 ? "progress.sav" : "caption.sav");
}

static void file_path(const char *root, int i, char out[PATH_CAP]) {
    char name[32];
    file_name(i, name);
    snprintf(out, PATH_CAP, "%s/%s", root, name);
}

static uint64_t mix(uint64_t h, const void *p, uint64_t n) {   // FNV-1a
    for (uint64_t i = 0; i < n; i++) h = (h ^ ((const uint8_t *)p)[i]) * 0x100000001b3ull;
    return h;
}

static void drop(Save *s) {
    for (int i = 0; i < NFILES; i++) free(s->data[i]);
    *s = (Save){0};
}

// The save under root into *s. 1: there is one, 0: there is none (no slot's progress.sav), -1: a file of it cannot be
// read as a whole, *s is empty.
static int load(const char *root, Save *s) {
    *s = (Save){0};
    uint64_t h = 0xcbf29ce484222325ull;
    int slots = 0;
    for (int i = 0; i < NFILES; i++) {
        char name[32], path[PATH_CAP];
        file_name(i, name);
        file_path(root, i, path);
        if (plat_fs_kind(path) == PLAT_FS_MISSING) continue;
        int64_t n = plat_file_size(path);
        s->data[i] = n > 0 && n <= FILE_MAX ? plat_file_read(path, &s->size[i]) : NULL;
        if (!s->data[i] || s->size[i] != (uint64_t)n) {
            rt_log("save folder: %s cannot be read (%lld bytes); the save here and the one in save_folder stay as they "
                   "are for now", path, (long long)n);
            drop(s);
            return -1;
        }
        h = mix(mix(mix(h, name, strlen(name)), &s->size[i], sizeof s->size[i]), s->data[i], s->size[i]);
        int64_t made, written;
        if (i >= 2 && (i & 1)) {
            slots++;
            if (plat_file_times(path, &made, &written) && written > s->written) s->written = written;
        }
    }
    if (!slots) {
        drop(s);
        return 0;
    }
    s->digest = h ? h : 1;
    return 1;
}

static int same_file(const Save *a, const Save *b, int i) {
    return a->size[i] == b->size[i] && (!a->data[i]) == (!b->data[i]) &&
           (!a->data[i] || !memcmp(a->data[i], b->data[i], a->size[i]));
}

// The files of s that differ from old's (what root holds now) into root, each whole or not at all; files s does not have
// go. 1 when root holds s.
static int store(const char *root, const Save *s, const Save *old) {
    for (int i = 0; i < NFILES; i++) {
        if (same_file(s, old, i)) continue;
        char path[PATH_CAP];
        file_path(root, i, path);
        if (!s->data[i]) {
            if (plat_fs_unlink(path) && plat_fs_kind(path) != PLAT_FS_MISSING) return 0;
            continue;
        }
        char *cut = strrchr(path, '/');
        *cut = 0;
        if (!plat_dir_exists(path)) plat_file_mkdir_p(path);
        *cut = '/';
        int ok = 0;
        for (int left = 10; !ok && left--;) {   // a sync tool or a virus scanner has the file open for a moment
            ok = plat_file_write_atomic(path, s->data[i], (size_t)s->size[i]);
            if (!ok && left) plat_sleep_ms(50);
        }
        if (!ok) {
            rt_log("save folder: %s cannot be written", path);
            return 0;
        }
    }
    return 1;
}

// ---- the record
static void record_read(void) {
    both = going = 0;
    uint64_t n;
    char *text = (char *)plat_file_read(record, &n);
    if (!text) return;
    char *line = strstr(text, "folder ");
    unsigned long long b = 0, g = 0;
    size_t len = strlen(folder);
    // another folder than the one it was written for: nothing is known about this one
    if (line && !strncmp(line + 7, folder, len) && (line[7 + len] == '\n' || line[7 + len] == '\r' || !line[7 + len]) &&
        sscanf(text, "both %llx going %llx", &b, &g) == 2) both = b, going = g;
    free(text);
}

static void record_write(uint64_t b, uint64_t g) {
    char text[1200];
    int n = snprintf(text, sizeof text, "both %016llx\ngoing %016llx\nfolder %s\n", (unsigned long long)b,
                     (unsigned long long)g, folder);
    both = b, going = g;
    if (!plat_file_write_atomic(record, text, (size_t)n)) rt_log("save folder: cannot write %s", record);
}

// A save that loses its place, into a new folder of save-before-import.
static void keep(const Save *s, const char *whose) {
    struct tm t = {0};
    plat_localtime((int64_t)(plat_unix_time_ns() / 1000000000u), &t);
    char dir[PATH_CAP + 64], stamp[48];
    snprintf(stamp, sizeof stamp, "%04d%02d%02d-%02d%02d%02d", t.tm_year + 1900, t.tm_mon + 1, t.tm_mday, t.tm_hour,
             t.tm_min, t.tm_sec);
    snprintf(dir, sizeof dir, "%s/%s", kept, stamp);
    for (int i = 2; plat_fs_kind(dir) != PLAT_FS_MISSING; i++) snprintf(dir, sizeof dir, "%s/%s-%d", kept, stamp, i);
    strcat(dir, "/save");
    plat_file_mkdir_p(dir);
    static const Save none;
    if (store(dir, s, &none)) rt_log("save folder: %s is kept in %s", whose, dir);
    else rt_log("save folder: %s could not be kept in %s", whose, dir);
}

// The game's save into the folder, which holds theirs (an empty Save: none).
static void put(const Save *ours, const Save *theirs) {
    if (theirs->digest && theirs->digest != both && theirs->digest != ours->digest) keep(theirs, "the folder's save");
    uint64_t was = both;
    record_write(was, ours->digest);
    if (!store(folder, ours, theirs)) return;   // going stays: the next Commit or start writes it
    record_write(ours->digest, 0);
    rt_log("save folder: the game's save is in %s", folder);
}

// ---- called by fs_host.c
// The setting's folder and the profile, before the first save mount; dir NULL or empty: off.
void save_folder_open(const char *dir, const char *profile) {
    folder[0] = 0;
    if (!dir || !*dir) return;
    if (dir[0] != '/' && dir[0] != '\\' && dir[1] != ':') {
        rt_log("save folder: save_folder = %s is no full path; not used", dir);
        return;
    }
    size_t n = strlen(dir);
    while (n > 1 && (dir[n - 1] == '/' || dir[n - 1] == '\\') && dir[n - 2] != ':') n--;
    if (n >= sizeof folder || strlen(profile) > sizeof folder) {
        rt_log("save folder: save_folder is too long; not used");
        return;
    }
    memcpy(folder, dir, n);
    folder[n] = 0;
    snprintf(record, sizeof record, "%s/save-folder.txt", profile);
    snprintf(kept, sizeof kept, "%s/save-before-import", profile);
    record_read();
}

// The start's step (the rule above) with the game's save in root. 1: the folder's save is to be played and lies whole in
// stage, which the caller swaps in as a Commit and then calls save_folder_taken.
int save_folder_start(const char *root, const char *stage) {
    if (!*folder) return 0;
    if (!plat_dir_exists(folder)) {
        rt_log("save folder: %s is not there now; the save stays on this PC until it is", folder);
        return 0;
    }
    Save ours, theirs;
    int o = load(root, &ours), t = load(folder, &theirs), take = 0;
    if (o < 0 || t < 0) {
        drop(&ours);
        drop(&theirs);
        return 0;
    }
    if (o && t && ours.digest == theirs.digest) {
        if (both != ours.digest || going) record_write(ours.digest, 0);
        rt_log("save folder: %s holds the save the game plays", folder);
    } else if (o && (!t || going == ours.digest || both == theirs.digest)) {
        put(&ours, &theirs);
    } else if (o && both && both != ours.digest && ours.written > theirs.written) {
        rt_log("save folder: both saves were played since they last were equal; this PC's is the newer one");
        put(&ours, &theirs);
    } else if (!o && t && both == theirs.digest) {
        rt_log("save folder: a new playthrough: the folder keeps the earlier save until the game saves");
    } else if (t) {
        if (o && ours.digest != both) keep(&ours, "the save the game had");
        plat_file_mkdir_p(stage);
        static const Save none;
        take = store(stage, &theirs, &none);
        if (take) rt_log("save folder: the game plays the save from %s", folder);
        going = take ? theirs.digest : 0;
    }
    drop(&ours);
    drop(&theirs);
    return take;
}

// The save save_folder_start put in stage is the game's now. Recorded only here: a crash before leaves a start that
// finds what it found.
void save_folder_taken(void) { record_write(going, 0); }

// A Commit landed in root, which holds still while this runs: the save is read, for save_folder_run to write out.
void save_folder_put(const char *root) {
    if (!*folder) return;
    Save *s = malloc(sizeof *s);
    if (!s) return;
    if (load(root, s) != 1) {
        free(s);
        return;
    }
    plat_mutex_lock(&mu);
    Save *old = waiting;
    waiting = s;
    plat_mutex_unlock(&mu);
    if (old) drop(old), free(old);
}

// What save_folder_put left goes to the folder, on the thread of the Commit after the game may go on: a cloud drive or a
// network folder can take its time. One thread writes at a time; a save that comes meanwhile is written after.
void save_folder_run(void) {
    plat_mutex_lock(&mu);
    if (running) {
        plat_mutex_unlock(&mu);
        return;
    }
    running = 1;
    while (waiting) {
        Save *s = waiting, theirs;
        waiting = NULL;
        plat_mutex_unlock(&mu);
        if (plat_dir_exists(folder) && load(folder, &theirs) >= 0) {
            if (theirs.digest == s->digest) record_write(s->digest, 0);
            else put(s, &theirs);
            drop(&theirs);
        }
        drop(s);
        free(s);
        plat_mutex_lock(&mu);
    }
    running = 0;
    plat_mutex_unlock(&mu);
    plat_cond_broadcast(&idle_cv);
}

// At exit: waits for the folder, 10 s at most. What does not get there the next start writes.
void save_folder_flush(void) {
    uint64_t end = plat_now_ns() + 10000000000ull;
    plat_mutex_lock(&mu);
    while (waiting || running) {
        uint64_t now = plat_now_ns();
        if (now >= end) {
            rt_log("save folder: %s is slow; the save goes there at the next start", folder);
            break;
        }
        plat_cond_wait_ns(&idle_cv, &mu, end - now);
    }
    plat_mutex_unlock(&mu);
}
