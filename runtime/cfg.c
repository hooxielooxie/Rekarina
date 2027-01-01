// rekarina.ini: file-backed defaults for the REKARINA_* environment variables (docs/controls.md, rekarina.ini.example).
// Format: "key = value" lines, '#' or ';' at the start of a line begins a comment, [sections] only group. A key is a
// variable name without "REKARINA_" (an optional REKARINA_ prefix is accepted), case-insensitive. A value is the rest of the
// line, trimmed, optionally in double quotes; an empty value counts as unset. The environment wins over the file.
//
// The prefix was TOTK_ until 2026-11-15 (the runtime came from the TotK recompiler). The old one still works everywhere:
// a name with either prefix is the same setting (code generated before the rename asks for TOTK_ names), the
// environment is read as REKARINA_<key>, then TOTK_<key>, and an ini line may carry either prefix.
//
// Live settings: cfg_set changes a value in memory (readers see the new pointer; the old string is kept, so a pointer
// cfg_get handed out stays valid) and cfg_save writes only the changed keys back, keeping the rest of the file.
// Readers take no lock: an entry is complete before n_entries counts it, and value pointers are swapped atomically.
#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>

#include "cfg.h"
#include "host.h"
#include "platform/platform.h"

// vk_texture.c VRAM_PRESSURE_DEFAULT: released textures are dropped above this share of the budget, which keeps a margin
// only under Windows (vk_memory.c room_main)
#ifdef _WIN32
#define TEX_VRAM_PRESSURE_DEFAULT "90"
#else
#define TEX_VRAM_PRESSURE_DEFAULT "75"
#endif

#define PREFIX "REKARINA_"
#define PREFIX_LEN 9
#define OLD_PREFIX "TOTK_"
#define OLD_PREFIX_LEN 5
#define CFG_MAX_KEYS 512

typedef struct { char *key, *value; int dirty, removed; } CfgEntry;   // key upper-case, without the prefix; value NULL after cfg_reset

static CfgEntry entries[CFG_MAX_KEYS];
static int n_entries;
static unsigned version;
static PlatMutex set_lock = PLAT_MUTEX_INIT;   // cfg_set, cfg_reset, cfg_save; never held while a file is read or written
static PlatMutex save_lock = PLAT_MUTEX_INIT;  // one writer of the file at a time; taken before set_lock
static int save_ok = 1;                         // the last cfg_save_to wrote (or had nothing to write)

// Every name the runtime reads (and the patch sets in generated/), without the prefix. A file key outside this list is
// logged as unknown. A new variable goes here too, or its ini key logs a harmless "unknown key" line.
static const char *const known[] = {
    "AB", "ACHIEVEMENTS", "ACHIEVEMENT_SOUND", "ACHIEVEMENT_TEST", "ACHIEVEMENT_TOASTS", "AMIIBO_DIR", "AMIIBO_KEY", "AMIIBO_LAST", "ANISO", "ARRIVE_HOLD", "ARRIVE_HOLD_MS", "ARRIVE_WAIT_DRAWS", "ARRIVE_MIN_MS", "ARRIVE_FADE_MS", "ARRIVE_TRACE", "ARRIVE_POOL_MS", "TPOOL_CHECK_EVERY", "APP_POOL", "ASPECT", "ASPECT_PATCH", "ASSUME_FOCUS", "ASTC", "ASTC_BC", "ASTC_TIME", "TEX_CACHE", "TEX_CACHE_MB", "ASYNC_CAPTURE", "ASYNC_PREEMPT", "AUDIO", "AUDIO_CHANNELS", "AUDIO_OFF", "AUDIO_PREFILL_MS", "AUDIO_RAMP",
    "BACKGROUND_WINDOW", "BENCHMARK", "BIND_A", "BIND_B", "BIND_DOWN", "BIND_L", "BIND_LCLICK", "BIND_LEFT", "BIND_LSTICK_DOWN", "BIND_LSTICK_LEFT",
    "BIND_LSTICK_RIGHT", "BIND_LSTICK_UP", "BIND_MINUS",
    "BIND_PLUS", "BIND_R", "BIND_RCLICK", "BIND_RIGHT", "BIND_RSTICK_DOWN", "BIND_RSTICK_LEFT", "BIND_RSTICK_RIGHT", "BIND_RSTICK_UP",
    "BIND_SHAKE",
    "BIND_SKIP", "BIND_STATS", "BIND_UP", "BIND_X", "BIND_Y",
    "BIND_ZL", "BIND_ZR", "BLOCK_VIEWS_3D", "CAMFOLLOW_TRACE", "CLOTH_REALTIME", "COLOR_BRIGHTNESS", "COLOR_CONTRAST", "COLOR_GAMMA",
    "COLOR_PRESET", "COLOR_SATURATION", "CS_CONTRACT", "COLOR_VISION", "COLOR_VISION_STRENGTH", "CONTACT_DEBUG", "CONTACT_SHADOWS", "CORE_DIAG", "CPU_PROBE", "CRIT", "CRIT_OUT",
    "DAYTIME", "DEFER_GRACE", "POOL_QUARANTINE", "DESC_TEMPLATE", "DEVICE_PROFILE", "DISCORD_APP_ID", "DISCORD_IMAGE", "DISCORD_RPC", "DLAA", "DLAA_JITTER", "DLAA_MV", "DLAA_MASKDEBUG", "DLAA_MVDEBUG", "DLAA_OBJMV", "DLAA_PJITTER", "DLAA_PJ_YS", "DLAA_SURVEY", "DLAA_TIMES", "DLSS", "DLSSG_UNAVAILABLE", "DLSS_CHAR_MASK", "DLSS_CUT", "DLSS_PRESET", "DLSS_REACTIVE", "DLSS5", "DLSS5_SCALE", "DLSS5_DETAIL", "DLSS5_COLOR", "DLSS5_GUARD", "DLSS5_STYLE", "DLSS5_INTENSITY", "DLSS5_STRUCTURE", "DLSS5_TONE", "DLSS5_SKIN", "DLSS5_DEBUG", "DLSS5_LINUX", "DUMP", "DUMP_BUF", "DUMP_DIR",
    "TARGET_COPY",                                            // vk_exec_draw.c target_copy_mode
    "DRIVER_GUARD",                                           // vk_drvguard.c
    "WHO_CPU",                                                // disk_report.c who_cpu_long
    "DRAW_CORES",                                             // perf.c rt_draw_cores
    "TARGET_FORMATS",                                         // vk_texture.c target_formats
    "DUMP_LOG", "DUMP_RETURN", "EDGE_AA", "EXEFS", "FEEDBACK", "FEEDBACK_DEPTH", "FEEDBACK_LOG", "VIEW_FORMATS", "FIX_C0", "FIX_ZERO", "FLIGHT", "FLIGHT_AT", "FLIGHT_DIR", "FLIGHT_FRAMES",
    "FLIGHT_SPIKE_MS", "FLIGHT_THUMB", "FLIGHT_THUMBS", "PERFMON_GUARD_DIR", "ROOM_RELEASED_AGE", "TEX_MAKE_AHEAD_SHORT_MB", "FLUSH_SPAN", "FLUSH_UPLOAD", "MIRROR_SYNC_EACH", "TEX_EVICT", "FOLIAGE_SHADOW_CULL", "FOLIAGE_SHADOW_VRS", "FOV", "FOV_PATCH", "FPS60", "FPS_LIMIT", "FRAMETIMES", "FREEZE_IDLE", "FREEZE_WHOLE", "FREE_CORES", "GUEST_CORE_COUNT",
    "FAST_FORWARD", "FAST_FORWARD_HOLD", "FAST_RETIRE", "FAST_FORWARD_SPEED", "FAST_TEXT", "FS_CONTRACT", "FULLSCREEN", "FXAA", "GMEM_NOINLINE", "GMEM_CACHE", "GMEM_CACHE_EMU", "GMEM_FLAT", "KEEP_L2", "GMEM_READ_MIRROR", "PIPE_EVICT_SECS", "PIPE_EVICT_LINE", "ENTRY_RELEASE", "MEM_TRIM", "GPL", "GPL_DRAW_BUILD", "GPU", "GPU_INDEX", "GPU_NAME", "HDR", "HDR_GAME_NITS", "HDR_HUE", "HDR_TONEMAP", "HEAP_COMMIT",
    "HDR_NO_SURFACE", "HDR_PEAK_NITS", "HDR_UI_NITS", "HIGHFPS_FIX", "INPUT", "INPUT_RECORD", "INPUT_SCRIPT", "LANG", "LIB_PREBUILD",
    "LIB_PREBUILD_KEEP", "LIB_PREBUILD_THREADS", "LOCALE", "LOD_GUARD", "LOG_THREAD", "TEX_COMPACT_MS", "MEM_SOURCES", "LSTICK_DEADZONE", "MEMORY", "LINUX_GUEST_MEMORY", "SHADOW_PAGE_PRE", "SHADOW_GMEM_PRE", "MENU_LANG", "MENU_TEST", "MESH_ASYNC",
    "MESH_GPL", "MESH_SEED_LIBS", "MESH_EMULATE", "MESH_EMU_BARRIER", "MESH_EMU_BATCH", "MESH_EMU_LAUNCHES", "MESH_EMU_SPLIT", "MESH_EMU_SNAP", "MESH_EMU_DIRECT", "CS_PLAY_WAIT_MS", "FG_PRESENT_QUEUE", "FG_ASYNC", "FG_PACING_LINES", "FG_PRESENT_TIMES", "FG_VERSION", "DIRTY_HOT", "DIRTY_CENSUS", "GPU_CLOCK", "MESH_EMU_OPT", "MESH_EMU_DEPTH", "MESH_EMU_COND", "MESH_WAIT_MS", "MESH_KEYS_DROP", "MESH_LIB_PREPARE", "MESH_COLD", "MESH_ALT_ONLY", "MESH_FS_AHEAD",
    "LOW_HEALTH_ALARM", "COMPANION_VOICE", "MUSIC_VOLUME", "MENU_CURSOR", "MENU_CURSOR_LOG", "MENU_MOUSE_PATCH", "MENU_MOUSE_LOG", "MENU_TEST_DIR", "MENU_TEST_SET", "MIC", "MINIMAL_LAYOUT", "PAUSE_KEY", "HUD", "HUD_KEY", "HUD_HIDE", "FREE_CAM_TEST", "PAUSE_TEST", "BG_PAUSE", "MIRROR_GAP", "MODS_DIR", "MODS_DISABLED", "MODS_ORDER", "MODS_REBUILD", "MOTION", "GYRO_CALIBRATION", "GYRO_BIAS", "PAD_FOLLOW", "PAD_DRIVER", "PAD_SPEAKER", "PAD_SPEAKER_VOLUME", "PAD_SPEAKER_GAIN", "PAD_SPEAKER_TRACE", "PAD_SPEAKER_VOICE", "PAD_SPEAKER_TARGET", "PAD_SPEAKER_COMPANION", "PAD_SPEAKER_MUSIC", "PAD_SPEAKER_PICKUP", "PAD_SPEAKER_HEALTH", "PAD_SPEAKER_ITEMS", "PAD_SPEAKER_CUES", "PAD_SPEAKER_MENU", "CURSOR_HIDE", "CURSOR_CONFINE", "NSHOLD_MS", "BG_MUTE", "MENU_SCRIPT", "KBM_OFF", "KEY_STATE", "MENU_GUIDE", "SCREENSHOT_KEY", "SCREENSHOT_OVERLAY", "TEST_FAULT", "TEST_RAM_MB", "TEST_RESIZE", "PIPE_AUTOSAVE", "REPORT_NO_OPEN", "NO_CRASH_BOX", "MOUSE_MODE", "MOUSE_DIRECT_PATCH", "MOUSE_SENS", "MOUSE_SENS_Y", "MOUSE_INVERT_Y", "MOUSE_RAW", "MOVIE_HOST", "MOVIE_PACE",
    "MVOBJ_ALL", "MVOBJ_BANKS", "MVOBJ_EQUAL", "MVOBJ_EXACT", "MVOBJ_EXEC", "MVOBJ_NOC4", "MVOBJ_ONLY", "MVOBJ_TIMES", "MVPREV_CHECK", "MVPREV_GROW", "MVPREV_SKIP", "MVPREV_TRUST", "MV_CHECK",
    "MV_SURVEY",
    "NV_CACHE", "NV_CACHE_DIR", "NV_CACHE_ROLL_MB", "NV_CACHE_XLATE_ROLL",            // vk_device.c vk_nvidia_cache_beside_exe
    "ONE_PER_CORE", "OPERATION_MODE", "OUTPUT_RES", "PAD_LAYOUT", "PASS_CRUMBS", "DRAW_CRUMBS", "NV_DIAG", "PATCH_OUTPUT", "PATCH_SCENE", "PCSS", "PCSS_K", "PERF_OVERLAY", "VRAM_NOTICE", "PERF_SLOW_MS", "PIPELINE_CACHE", "PIPELINE_CACHE_LOAD", "PIPELINE_CACHE_KEEP", "WARM_APP_CACHE", "WARM_FRESH_CACHE", "WARM_STOP", "ENTRY_LIBRARIES", "ENTRY_TEXTURES", "SHADER_CACHE_FLUSH", "PIPELINE_CACHE_RESET_MB", "WARM_RECORD_STATE", "PIPE_SAVE_SAME", "PIPE_BINARY", "FAST_CORES", "CACHE_CORES", "PIPE_MEMO", "PIPE_PREBUILD", "PIPE_SKIP", "PIPE_SYNC", "PIPE_WAIT",
    "PLACE_KEEP", "PLACE_LEAN", "PLACE_SETS", "PREWARM_ORDER", "MOVIE_SCALER", "MODS_CODELESS", "SEED_PREBUILD",   // vk_pipeline.c keys_seed
    "SELECTOR_TEST",   // input.c sel_test_on (DEBUG-SELTEST)
    "REPLAY_QUIET",   // vk_backend.c replay_enqueue: registrations and releases do not wake the replay
    "WAKE_CORE",   // kernel.c wake: the waker asks for the woken thread's virtual core
    "SUBGROUP_FADD",   // vk_caps.c: float add reductions summed over the subgroup (translator patch 0051)
    "PREWARM_XLATE", "PREPARE_DRIVER", "PREPARE_TEXTURES_CHECK", "PREPARE_TEXTURES_LEVELS", "PREP_SCREEN", "PREP_SHOT", "PREP_SHOT_AT", "PROBE_MOVIE", "PROBE_MOVIE_SHOT", "PROFILE", "PROFILE_CHAINS", "PROG_SNAP", "PROFILE_DIR", "PROFILE_FRAMES",
    "PROFILE_MAIN", "PROFILE_RENDER", "PROMPTS", "PROMPT_GLYPHS", "PUSH_SKIP", "PUSH_STAGE", "RDOC", "RDOC_DIR", "RDOC_DLL", "REALTIME", "REC_END", "REEXEC",
    "DYNAMIC_SCALE", "DYNAMIC_TEST", "DRAG", "RESIZE_HOLD", "RENDER_SCALE", "REPLAY_ASYNC",
    "REPLAY_CHECK", "RESOLVE_CHECK", "RESTART_WAIT", "ROMFS", "ROMFS_INDEX", "ROMFS_MMAP", "ROMFS_MODS", "ROMFS_PATCHES",
    "REPLAY_THREADS", "ROMFS_PROOF_DIR", "ROMFS_VERIFY", "RSTICK_DEADZONE", "PAD_INVERT_X", "PAD_INVERT_Y", "RUMBLE", "RUMBLE_CURVE", "RUMBLE_GAP_MS", "RUMBLE_STRENGTH", "RUMBLE_TRIGGERS", "VIBRATION", "DUALSENSE_EXTRAS", "DUALSENSE_CRISP", "DUALSENSE_GAME_TRIGGERS", "PAD_LIGHT", "RH_TEST", "SECTIONS", "SHADER_CACHE",
    "SHADER_MEMO", "SHADOW_RANGE", "SHADOW_RES", "SHADOW_SCALE", "SHARED_FONTS", "SHARPNESS", "SOUND_JOB", "REPORT_SAME_THREAD", "ENTRY_SERIAL", "SHOTS", "SHOTS_DIR", "SKIP_LOG_FROM",
    "SHOTS_FULL", "MASK_SERIES", "SUNFIT_DUMP", "SUNFIT_PATCH", "SUN_HOLD", "DRAW_KITS", "BIND_KEEP", "CMD_PIECES", "HOST_DIRECT", "SNAP_BESIDE", "PRO_BESIDE", "CB_AHEAD", "PLANT_HANDOVER", "CODE_NAMES", "TPOOL_BREATHE", "UPLOAD_ASIDE", "GMEM_NEXT", "COMPACT_AHEAD", "EVENT_SLEEP", "SUBMIT_GO", "FS_LOOSE", "PAR_BEGIN", "CLEAR_IN_PASS", "SUN_SHADOW", "SUN_STEADY", "SUN_JITTER_BIAS", "WATER_FETCH", "CMD_QUICK", "CAPTURE_THREAD", "CAPTURE_THREAD_CHECK", "CMD_NOTES_CHECK", "SUN_STEADY_FAR", "FAR_SHADOW", "FAR_SHADOW_PATCH", "HEAP_USE_LOG", "MASK_FILTER", "DEPTH_CLEAR", "CLEAR_LOG", "COOP_MATRIX", "HMMA_QUAD", "SPEED_PROBE", "SPIN", "SPIN_HANDOFF_US", "TEX_GPU_LIST", "TEX_DEAD_OVER", "TEX_OVER", "TS_TEXQ_FILES", "FOLD_MAP", "FOLD_SUBMIT_SLOT", "FOLD_SLEEP", "FOLD_AP_SPIN", "AP_SPIN_US", "SUBMIT_PRIO", "SPLIT_DRAWS", "SPLIT_IN_PASS", "SPLIT_US", "SLEEP_SPIN", "GUEST_YIELD", "POLL_SLEEP_US", "TPOOL_FRAME_NEW_MS", "SHADOW_ON_DEMAND", "STICK_DEADZONE", "STICK_SENS",
    "TEXT_SPEED", "TEXT_SIZE", "TEXT_SPEED_PATCH", "CAMERA_SPEED_PATCH", "NO_CAMERA_CENTERING", "DAMAGE_TAKEN", "DAMAGE_PATCH", "SKIP_CINEMATICS", "CINEMATIC_PATCH", "NOTE_KEYS", "NOTE_BENDS", "NOTE_KEYS_PATCH",   // OoT: oot_options.c
    "SKIP_TITLE", "RESUME", "GRASS_DISTANCE", "DEPTH_OF_FIELD", "TREE_DISTANCE",                           // OoT: oot_title_skip.c; oot_grass.c
    "VOICE_OPTION_FOLLOW",                                    // OoT: the patch set voiceopt
    "SAVE_BACKUPS",                                           // fs_host.c save_backups
    "SAVE_FOLDER",                                            // save_folder.c
    "GEN_SEED",                                               // vk_memory.c gen_next (a test switch)
    "EXIT_GRACE_MS", "TEST_EXIT_HANG",                        // main.c rt_exit_guard (test switches)
    "STICK_BITS", "STICK_TRACE",                              // input.c poll_merged, stick_trace (test switches)
    "MESH_NDC", "DEPTH_NDC", "SHADOW_CLAMP", "SHADOW_HOLD", "PRESENT_HOLD", "CUBE_ARRAYS", "ASTC_BC7",
    "SWKBD_ANSWER",
    "LATE_STEADY", "CPU_SAVE", "PIPE_REST", "WARM_PLACES", "TEX_MEMO_ASOF", "TCHK_PREFETCH", "LOSS_RESTART", "LOSS_RESTARTED", "FSR_VERSION", "FSR_LIB", "FSR3_OWN", "FX_COPY", "GPU_GRID", "OQ_FORCE", "UPSCALER_THREAD", "CS_KEEP", "MOVIE_UNET", "MESH_INDICES", "MESH_TASK", "VRAM_BUDGET_MB", "VRAM_TRACE", "OWN_SMALL_CARD", "MIRROR_POOL", "MIRROR_PACK", "VMA_HEAP_MB", "SUBMIT_RETRY", "SUBMIT_REFUSE", "REFUSE_SWEEPS", "DLSS_RETRY", "DLSS_CREATE_REFUSE", "VMA_DUMP", "SNAP_RING_MB", "TEX_EVICT_CLASS", "PRED_WAIT", "PRED_AVAIL", "MESH_IND_COUNTERS", "PIPE_DRAW_WAIT_MS", "PIPE_MISS_DIFF", "LATE_BRIDGE_PLAY", "LATE_BRIDGE", "LATE_ONE_FRAME", "LATE_SUMS", "SYNC_SUMS", "DLSS_PAGE_RESET_MS", "TPOOL_HIDE", "POOLTAB", "VMA_BLOCK_MB", "VMA_RESERVE", "TEX_SUBALLOC_KB", "STAGING_KEEP", "TEX_HOT", "TEX_LEFT", "SQ_MEM", "SQ_SUP", "SQ_SUP_MB", "TEX_DEAD_ALIAS", "MIRROR_LEFT",
    "SWKBD_TEST", "NO_PRELOAD", "WIDE_CAM", "FULLSCREEN_FRAMED", "WS_FLOOR_MB", "WS_HARD", "PAR_CLEAR_JOIN", "CODE_WARM", "CODE_LARGE_PAGES", "HEAP_LARGE_PAGES", "FOV_ZOOM", "FOV_ZOOM_IN", "FOV_ZOOM_OUT", "DLAA_CAM_HOLD", "DLAA_CAM_ALT", "TEST_PAD", "TOOLS_TEST_CLOCK", "UPDATE_CHECK", "TEST_PREPARE_SHADERS", "TEST_STALL", "TEST_READ_FAIL", "FIXED_SCENE", "FRAMEGEN", "FRAMEGEN_MULT", "CODE_PARK", "CODE_PARK_BESIDE", "MESH_OPT", "IMPORT_GRACE_S", "MIRROR_SPARSE", "SPARSE_WAIT", "REFLEX", "ANTILAG", "GAME_ASPECT", "GAME_RES", "HUD_EDGES", "SCENE_SCALE", "SHADOW_COMPARE", "TAA", "TEX_ALIAS", "TEX_MEMO", "TEX_QUALITY", "TEX_SAME_REG", "DLAA_WARM", "DLAA_SHARPEN", "DLSS_SHARP_HERE", "DLSS_SHARP_PASS", "DLSS_SHARP_DEPTH", "DLSS_ACTOR_MV", "DLAA_PAST_SCALER", "DLSS_BIAS_FOLLOW", "DLSS_BIAS_ALL", "DLSS_BIAS_FULL", "PERIODIC_FRAMES", "UPSCALER_SHARPNESS", "PLAIN_SCALER", "DLAA_BIAS", "DLAA_FEAT_CLR", "SHARPNESS_CYCLE", "UPSCALER_SHARPNESS_CYCLE", "FG_CAPTURE", "FG_LUMINANCE_FILL", "HDR_METADATA_DRIVER", "TPOOL_PUMP_MS", "TPOOL_MOVIE_MS", "MOVIE_FPS", "PAGE_FPS", "ASYNC_HOLD", "TEX_ADOPT", "TEX_VRAM_PRESSURE", "TS_POOL_ASK", "TIMER_1MS", "PROCESS_PRIORITY", "RENDER_CORE", "GPU_LOAD_ZERO", "GPU_PASSTIME", "GPU_SLOW", "PIPESTATS", "OQLOG", "PRED_ZERO", "PRED_LAZY", "UB_DEFER", "RES_GUARD", "TPOOL", "TPOOL_MS", "TPOOL_REGBITS", "PAR_UB_JOIN", "PAR_FBL", "HEAP_CHECK", "EVICT_SLICES", "EVICT_QUIET", "EVICT_BY_TIME", "USNAP_HELD_LOCK", "TPOOL_OLD_MS", "EVICT_HOLD_MS", "PRESSURE_KEEP_USED", "TRACE", "TXD_TRANSPOSE", "UBO_SNAPSHOT", "UPSCALER", "VK_DYN_A2C", "VK_DYN_VERTEX", "VK_NO_FLOAT64",
    "VK_LAYERS", "VK_PRESENT", "VK_RECORDER", "VK_SSBO_ALIGN", "VK_SUBGROUP", "VK_SUBGROUP_PIN", "VK_VALIDATION", "VOICE_LANG", "VOLUME", "VRAM_HEADROOM", "VS_OUTS",
    "WALK_KEY", "WALK_SCALE", "WARP_AT", "WARP_FADE", "WARP_PLACES", "WARP_REPORT", "WARP_SHOTS", "HOLD_SHOTS", "WARP_TRACE", "PLACE_LOG_S", "STICK_DASH", "DASH_KEY", "DASH_TOGGLE", "DASH_PATCH", "DASH_LOG", "WB_EXACT", "WB_FENCE_LIMIT", "WB_MERGE", "WINDOW_SIZE", "XLATE", "XLATE_ID", "XLATE_KEEP", "XLATE_PROCS",
    "ZSTD_CHECK", "ZSTD_NATIVE",
    "UNSTICK", "UNSTICK_LOG",                                 // kernel.c unstick_main
    "BENCH_TURN",                                             // oot_warp.c bench_turn (a test switch)
    "WATER_PIXEL",                                            // gfx_shader.c mark_pixel_reads
    "PAR_FILL_JOIN",                                          // vk_exec.c vk_exec_fill_nojoin
    "PAR_MESH_IND", "MESH_IND_OVER",                          // vk_exec_draw.c vk_exec_par_mesh_ind, vk_exec.c vk_exec_op_mesh_ind_over
    "PAR_EMU",                                                // vk_exec_draw.c vk_exec_par_emu (a Deck test: par_emu = 0)
    "HITCH_STEP",                                             // frame_rate.c step_filter
    "DECK_GYRO", "DECK_HAPTICS",                              // input.c deck_gyro_prepare, deck_haptics.c (Linux)
    "PAR_EMU_NARROW",                                         // vk_exec_draw.c par_emu_narrow
    "PAR_EMU_BATCH_NARROW",                                   // vk_exec_draw.c ceb_narrow
    "PAR_EMU_IND", "PAR_EMU_FBL", "PAR_EMU_APART", "PAR_EMU_TASK",            // vk_exec_draw.c (what joins a batch in a chunk)
    "PAR_EMU_BATCH",                                          // vk_exec_draw.c ceb_want (emulated draws in chunks in batches)
    "CB_POOL_RESET",                                          // vk_sync.c cb_pool_reset
    "FG_LIVE", "REFLEX_LIVE", "DLAA_PREP", "DLSSG_PRELOAD",                    // vk_fg.cpp fg_live, vk_reflex.c live, vk_dlaa.c vk_dlaa_wanted
    "DLSSG_PARALLEL", "DLSSG_ASYNC_DLSS", "DLSSG_TEST", "DLSSG_NO_MAILBOX", "DLSSG_SLEEP",       // vk_fgq.c
    // Test and debug switches (DEBUG- blocks, A/B switches handed to testers): read from the ini as from the
    // environment, so a tester's line takes effect and must not log as unknown.
    "ALIASLOG", "ALIASLOG_EMPTY", "ALLOC_TEST_REFUSE_TYPE", "ARRIVE_STALL", "ARRIVE_STEP", "ASYNC_SUMS",
    "ASYNC_DLSS", "ASYNC_DLSS_AB", "ASYNC_DLAA",   // vk_dlaa.c async_want: DLSS beside the next frame
    "ASYNC_WB_MIN_KB", "AUDIO_DUMP", "AV1_THREADS", "BARRIER_EXPERIMENT", "BARRIER_SPIN_WATCH", "FG_CTX_FAIL", "BIGLOG", "BIGLOG_ARM_API", "BLOCK_SPIN_US",
    "BOX_LIGHT_RESET", "C0_DIM_AT", "CAMLOG", "CAMSCAN", "CASLOG", "CHUNK_ASOF", "CHUNK_STATE", "CODE_PARK_DELAY_S",
    "COLD_TRIM", "COLD_TRIM_MB", "COLD_SWEEP_MB", "COLD_EARLY_MB", "MEM_RENEW", "STREAM_AHEAD", "HOLE_HOLD", "COLOR_TAIL_BIND", "COMMIT_TIGHT_MB", "COMMIT_WALK", "COMPACT_LOG", "COMPACT_STRESS",
    "COMPACT_TIGHT_PCT", "CONSOLE", "CPUPAGES", "CS_BUILD_DELAY_MS", "DEBUG_DPI_AWARENESS", "DEBUG_SC_EXTENT",
    "DEPTH_EQ", "DISPATCH_BARRIER", "DISPLOG", "DISPLR", "DLAA_CAM_DROP", "DLAA_FEAT_OR", "DLAA_JSIGN",
    "DLAA_PATHLOG", "DLAA_PJLOG", "DLAA_PJ_KINDS", "DLSSG_DLL", "DLSS_BIAS_EXTRA", "DLSS_RELOAD", "DOF_LOG", "DRAWIN",
    "DRAWLIST", "DRAWTIME", "DRAWTIME_DIR", "DUMP_AFTER_CLEARS", "DUMP_CLEARS", "DUMP_EMPTY", "DUMP_ON_DARK",
    "DUMP_SKIP_RUNS", "DUMP_TEX", "DUMP_UBO", "EMU_GAP", "EVENT_EARLY", "EVENT_HELD", "STOP_WATCH", "EVENT_LAG", "EVENT_WAIT_MS", "EVICT_HOLD_FREE_PCT", "EVLOG",
    "EVLOG2", "EXPTRAP", "FIRST_NIGHT_FIX", "FITLOG", "FLIGHT_FLASH_DARK", "FNWATCH", "FOLLOW_ANY", "FOLLOW_SHAPE",
    "FRAME_CLOCK", "FRAME_START", "FRAME_START_PCT", "FREEZE_FRAME_US", "FSR_WORK", "FTRACE", "GAME_BARRIER",
    "GMEM_DEMOTE_MAX", "GMEM_DUMP", "GMEM_HOT_NOSYNC", "GMEM_MARKS_UNTIL", "GMEM_MERGE_SMALL", "GMEM_MIRROR_ALL",
    "GMEM_MIRROR_ALL_MAX_KIB", "GMEM_MIRROR_ALL_MIN_KIB", "GMEM_PATCH", "GAME_RES_TEST", "IMPORT_OUTSIDE", "GMEM_PIN", "GMEM_REFUSE_FRAMES", "GMEM_SNAP_GAP", "GMEM_WRITEBACK",
    "GMEM_WRITEBACK_FROM", "GPL_FBL", "GPL_KEEP_FAST", "GRAPHICS_SCALE", "GRAPH_PROBE", "GRASSLOG", "GRASSLOG_FROM",
    "HANG_DUMP", "HANG_MS", "HEADROOM_PRIO", "HEAP_GROWTH_MIN_MB", "HELDLOG", "HL_SHOT", "HT_TAKE_US", "HWWATCH",
    "HWWATCH_CHANGES", "HWWATCH_FRAME", "HWWATCH_RW", "IMGWATCH", "INI_READONLY", "INI_FILE", "KSIG_FAST", "KWAKE", "LAZY_K",
    "LISTLOG", "LISTLOG_DUMP", "LISTLOG_DUMP_AT", "LISTLOG_GRID", "LOAD_ALL_ROOM_MB", "LUMLOG", "MEMSCAN",
    "MEMSCAN_FADE", "MERGELOG", "MERGE_ALL", "MERGE_EMPTY", "MERGE_GROUP", "MERGE_IDLE_FRAMES", "MERGE_MAX_MB",
    "MERGE_PER_RANGE", "MERGE_POOL", "MERGE_VRAM_DST", "MESHCOUNT", "MESHLOG", "MESH_EMU_BIAS", "MESH_EMU_LOG",
    "MESH_EMU_LOGN", "MIRROR_COPY_KERNEL", "MESH_EMU_PEEK", "MESH_EMU_SAMPLE", "MESH_EMU_SAVE", "MESH_EMU_SKIP", "MESH_STRICT_FMUL", "MESH_TASK_COND",
    "MIRROR_OWN_MB", "MOUSELOG", "MOUSE_INJECT", "MOUSE_STICK_RATE", "NGX_COUNT", "NONUNIFORM", "NOTE_WAIT_LOG",
    "NO_SUCH_SETTING", "NP_FIX", "OQSTAT", "OWNED_SKIP", "PACELOG", "PADS_DEFER", "PADS_FILE", "PADS_FRESH",
    "PAD_PICTURE", "PAD_PICTURE_AT", "PAGECHK_SAVE", "PAR_CHUNKS", "PAR_CRUMBS", "PAR_IDLE", "PAR_JOIN_SPIN",
    "PAR_MIN", "PAR_PER", "PAR_SPIN", "PASSLIST", "PASSLIST_AT", "PASSTIME_DRAINED", "PRO_PARTS", "PASS_BARRIER", "PASS_PROBE",
    "PASS_PROBE_MINW", "PEEK", "SMAA_DEBUG", "PEEK_CPU", "PIN_SWEEP", "PIPESTATS_DUMP", "PIPE_BINARY_MAX_MB", "PIPE_DROP_SH",
    "PIPE_MEM_TRACE", "POOL_BIG_MB", "POOL_END", "POOL_HISTORY", "POOL_IMAGE_HOLD_DEPTH_MS", "POOL_IMAGE_HOLD_MS",
    "POOL_TWIN", "POOL_TWIN_CHUNK_MB", "PRESENT_FINISH", "PRESENT_SLEEP_US", "PRESENT_SYNC", "PRESENT_TIMING",
    "PRESNAP_ASYNC", "PRESNAP_MIN_KB", "PRESNAP_WINDOW", "PRESSURE_GRACE", "PRIVATE_SHRINK", "PROBE_CODEC_SHOT",
    "PROBE_CS", "PROBE_FS", "PROBE_SKIP", "PROBE_VS", "PROFILE_ALONE", "PROFILE_GUEST", "PROFILE_LONGRUN", "PROFILE_PAR", "PROFILE_RUNNING",
    "PROFILE_SLOW", "PROFILE_SLOWSUB", "PROMPTS_AT", "QUAR_KEEP", "QUAR_STEP_MB", "R8LOG", "READBACK_FRAMES", "FB_KEEP", "READWATCH",
    "READ_MIRROR_LINE", "READ_MIRROR_MAX_MB", "REC_DELAY_US", "REL_DEPTH_MAX", "REPLAY_HANDSHAKE", "REPLAY_PRIO", "REPORT_LAG", "RESFENCE",
    "RESULTS_CODE", "RESULTS_FENCE", "RESULTS_HOST", "RESULT_WATCH", "RESULT_WATCH_FROM", "RESULT_WATCH_HOLD", "RESULT_WATCH_MAX",
    "RESULT_WATCH_MIN", "ROB2", "ROUND_PEAK", "RTWHO", "RTWHO_AT", "RUNLOG", "SC_SHOT", "SDR_TONEMAP", "SHADOW",
    "SHADOW_PLAIN_FRAMES", "SHARPNESS_AT", "SHOTS_ARM", "SKIP_SH", "SLEEP_SITES", "SLOT_CACHE", "SLOWCALL_US",
    "SNAPLOG", "SNAP_POOL_MB", "SNAP_SKIP_POOL", "SPARSE_REFUSE", "SPIKE_MS", "SSBOLOG", "STAGING_REFUSE",
    "STALL_WATCH", "STALL_WATCH_CENSUS", "STALL_WATCH_CPUS", "STEP_MAX_FPS", "SUBLOG", "SUBMIT_WAIT", "SVCTRACE_US",
    "SYNCLOG", "SYNCLOG_FROM", "SYNCREMAP", "SYNCWLOG", "SYNCWTIME", "TC_SLOW", "TEST_FOCUS", "TEST_LIB_DELAY_MS",
    "TEST_MOUSE", "TEST_PAD_GYRO", "TEST_SLOW_BUILD", "TEXLIST_AT", "TEXNEW", "TEXWATCH", "TEXWATCH_FROM",
    "TEXWATCH_KEYS", "TEX_CACHE_KEEP_OLD", "TEX_DROP_AGE", "TEX_HOLD", "TEX_MAKE_AHEAD_MB", "TEX_POOL",
    "TEX_PREMAKE_OWN", "TEX_PREMAKE_THREADS", "TEX_QUALITY_BC", "TEX_QUALITY_BY", "TEX_READ_DELAY_MS", "TEX_REL", "TEX_SPIN", "TEX_STREAM_MB",
    "TEX_STREAM_THREADS", "TEX_STREAM_WAIT_MS", "TPOOL_BURST_MIN", "TPOOL_COPIES", "TPOOL_DEFER_OLD", "UBODUMP",
    "UPLOG", "USNAP_HI", "USNAP_LIVE_SIZE", "USNAP_LO", "USNAP_RANGES", "USNAP_SCHED", "USNAP_STAGES", "VALOG",
    "VIDEO", "VIDEO_AFTER", "VIDEO_BITRATE", "VIDEO_ENCODER", "VIDEO_FPS", "VIDEO_FULL", "VIEWWATCH",
    "VK_ADDR_REPORT", "VRAM_COMPACT", "VRAM_HOG_MB", "VRAM_LOG_EVERY", "VRAM_MARGIN_PCT", "VRAM_UMA_RAM", "UMA_KEEP_MB", "WAIT_OFF_CORE", "WATCHBUF",
    "WATCHIN", "WATCHPX", "WATCHPX_AT", "WATCHPX_BLIT", "WATCHPX_BOX", "WATCHPX_FRAMES", "WBLOG", "WBWHO",
    "WB_EARLY_KB", "WB_SKIP_OVER_KB", "WB_SKIP_POOLS", "YIELD_BUDGET_US", "ZSTD_JOBS",
};

// The rekarina.ini section a key cfg_set may write goes to when the file lacks it (rekarina.ini.example's sections).
static const struct { const char *key, *section; } sections[] = {
    {"FPS_LIMIT", "frame rate"}, {"FPS60", "frame rate"}, {"BENCHMARK", "performance"},
    {"REALTIME", "frame rate"}, {"CLOTH_REALTIME", "frame rate"}, {"HIGHFPS_FIX", "frame rate"},
    {"FULLSCREEN", "display"}, {"WINDOW_SIZE", "display"}, {"PERF_OVERLAY", "display"}, {"VRAM_NOTICE", "display"}, {"VK_PRESENT", "display"},
    {"GPU_INDEX", "display"}, {"GPU_NAME", "display"}, {"OUTPUT_RES", "display"}, {"RENDER_SCALE", "display"}, {"DYNAMIC_SCALE", "display"}, {"UPSCALER", "display"},
    {"SHARPNESS", "display"}, {"UPSCALER_SHARPNESS", "display"}, {"PLAIN_SCALER", "display"}, {"EDGE_AA", "display"}, {"ASPECT", "display"}, {"FOV", "display"}, {"FOV_AREAS", "display"}, {"FOV_PER_AREA", "display"}, {"FOV_HERE", "display"}, {"ANISO", "display"},
    {"COLOR_PRESET", "display"},
    {"COLOR_BRIGHTNESS", "display"}, {"COLOR_CONTRAST", "display"}, {"COLOR_SATURATION", "display"},
    {"COLOR_GAMMA", "display"}, {"COLOR_VISION", "display"}, {"COLOR_VISION_STRENGTH", "display"}, {"HDR", "display"}, {"HDR_PEAK_NITS", "display"}, {"HDR_GAME_NITS", "display"},
    {"HDR_UI_NITS", "display"}, {"HDR_HUE", "display"}, {"HDR_TONEMAP", "display"}, {"SHADOW_RES", "display"}, {"SUN_SHADOW", "display"}, {"SUN_STEADY_FAR", "display"}, {"FAR_SHADOW", "display"}, {"GRASS_DISTANCE", "display"}, {"DEPTH_OF_FIELD", "display"}, {"TREE_DISTANCE", "display"},
    {"DLAA", "display"}, {"DLSS", "display"}, {"DLSS_PRESET", "display"}, {"DLSS5", "display"}, {"DLSS5_SCALE", "display"}, {"DLSS5_DETAIL", "display"}, {"DLSS5_COLOR", "display"}, {"DLSS5_GUARD", "display"}, {"DLSS5_STYLE", "display"}, {"DLSS5_INTENSITY", "display"}, {"DLSS5_STRUCTURE", "display"}, {"DLSS5_TONE", "display"}, {"DLSS5_SKIN", "display"}, {"FSR_VERSION", "display"}, {"FSR_LIB", "display"}, {"DLSS_CHAR_MASK", "display"}, {"FXAA", "display"},
    {"TAA", "display"}, {"FRAMEGEN", "display"}, {"FRAMEGEN_MULT", "display"}, {"REFLEX", "display"}, {"ANTILAG", "display"}, {"GAME_ASPECT", "display"}, {"GAME_RES", "display"}, {"HUD_EDGES", "display"},
    {"DEVICE_PROFILE", "display"}, {"ASSUME_FOCUS", "display"},
    {"ACHIEVEMENTS", "achievements"}, {"ACHIEVEMENT_TOASTS", "achievements"}, {"ACHIEVEMENT_SOUND", "achievements"},
    {"UPDATE_CHECK", "updates"}, {"DISCORD_RPC", "discord"}, {"DISCORD_APP_ID", "discord"}, {"DISCORD_IMAGE", "discord"},
    {"SHADOW_SCALE", "display"}, {"SHADOW_RANGE", "display"}, {"CONTACT_SHADOWS", "display"},
    {"PCSS", "display"},
    {"SAVE_BACKUPS", "files"}, {"SAVE_FOLDER", "files"}, {"SKIP_TITLE", "files"},
    {"MODS_DIR", "mods"}, {"MODS_ORDER", "mods"}, {"MODS_DISABLED", "mods"}, {"MODS_REBUILD", "mods"},
    {"MENU_LANG", "language"}, {"LANG", "language"}, {"VOICE_LANG", "language"}, {"FAST_TEXT", "language"}, {"TEXT_SPEED", "language"}, {"TEXT_SIZE", "language"}, {"DAMAGE_TAKEN", "cheats"}, {"SKIP_CINEMATICS", "cheats"}, {"OPERATION_MODE", "language"},
    {"VOLUME", "audio"}, {"MUSIC_VOLUME", "audio"}, {"AUDIO_CHANNELS", "audio"}, {"BG_MUTE", "audio"}, {"LOW_HEALTH_ALARM", "audio"}, {"COMPANION_VOICE", "audio"}, {"BG_PAUSE", "audio"}, {"MIC", "audio"}, {"PAD_SPEAKER", "audio"}, {"PAD_SPEAKER_VOLUME", "audio"}, {"PAD_SPEAKER_VOICE", "audio"}, {"PAD_SPEAKER_TARGET", "audio"}, {"PAD_SPEAKER_COMPANION", "audio"}, {"PAD_SPEAKER_MUSIC", "audio"}, {"PAD_SPEAKER_PICKUP", "audio"}, {"PAD_SPEAKER_HEALTH", "audio"}, {"PAD_SPEAKER_ITEMS", "audio"}, {"PAD_SPEAKER_CUES", "audio"}, {"PAD_SPEAKER_MENU", "audio"}, {"PAUSE_KEY", "input"}, {"HUD", "display"}, {"HUD_KEY", "input"}, {"FAST_FORWARD", "input"}, {"FAST_FORWARD_SPEED", "input"},
    {"MOTION", "input"}, {"GYRO_CALIBRATION", "input"}, {"GYRO_BIAS", "input"}, {"VIBRATION", "input"}, {"DUALSENSE_EXTRAS", "input"}, {"PAD_LIGHT", "input"}, {"DUALSENSE_CRISP", "input"}, {"DUALSENSE_GAME_TRIGGERS", "input"}, {"RUMBLE_STRENGTH", "input"}, {"RUMBLE_CURVE", "input"}, {"RUMBLE_TRIGGERS", "input"},
    {"PAD_LAYOUT", "input"}, {"PROMPTS", "input"}, {"PROMPT_GLYPHS", "input"}, {"STICK_DEADZONE", "input"}, {"LSTICK_DEADZONE", "input"}, {"RSTICK_DEADZONE", "input"}, {"PAD_INVERT_X", "input"}, {"PAD_INVERT_Y", "input"},
    {"STICK_SENS", "input"}, {"NO_CAMERA_CENTERING", "input"},
    {"MENU_CURSOR", "input"}, {"PAD_FOLLOW", "input"}, {"PAD_DRIVER", "input"}, {"KBM_OFF", "input"}, {"MENU_GUIDE", "input"}, {"SCREENSHOT_KEY", "input"}, {"SCREENSHOT_OVERLAY", "input"}, {"CURSOR_HIDE", "input"}, {"CURSOR_CONFINE", "input"}, {"MOUSE_MODE", "input"}, {"MOUSE_SENS", "input"}, {"MOUSE_SENS_Y", "input"},
    {"MOUSE_INVERT_Y", "input"}, {"MOUSE_RAW", "input"}, {"KEY_PLACES", "input"}, {"WALK_KEY", "input"}, {"WALK_SCALE", "input"}, {"STICK_DASH", "input"}, {"DASH_KEY", "input"}, {"DASH_TOGGLE", "input"}, {"NOTE_KEYS", "input"}, {"NOTE_BENDS", "input"}, {"INPUT_RECORD", "input"},
    {"BIND_A", "input"}, {"BIND_B", "input"}, {"BIND_X", "input"}, {"BIND_Y", "input"}, {"BIND_LCLICK", "input"},
    {"BIND_RCLICK", "input"}, {"BIND_L", "input"}, {"BIND_R", "input"}, {"BIND_ZL", "input"}, {"BIND_ZR", "input"},
    {"BIND_PLUS", "input"}, {"BIND_MINUS", "input"}, {"BIND_LEFT", "input"}, {"BIND_UP", "input"},
    {"BIND_RIGHT", "input"}, {"BIND_DOWN", "input"}, {"BIND_LSTICK_LEFT", "input"}, {"BIND_LSTICK_UP", "input"},
    {"BIND_LSTICK_RIGHT", "input"}, {"BIND_LSTICK_DOWN", "input"}, {"BIND_RSTICK_LEFT", "input"},
    {"BIND_RSTICK_UP", "input"}, {"BIND_RSTICK_RIGHT", "input"}, {"BIND_RSTICK_DOWN", "input"}, {"BIND_SHAKE", "input"},
    {"ASYNC_PREEMPT", "performance"}, {"REPLAY_ASYNC", "performance"}, {"ASYNC_DLSS", "performance"}, {"FREE_CORES", "performance"}, {"GUEST_CORE_COUNT", "performance"},
    {"TIMER_1MS", "performance"}, {"WS_HARD", "performance"}, {"PROCESS_PRIORITY", "performance"}, {"PIPE_WAIT", "performance"}, {"PIPE_SKIP", "performance"},
    {"LIB_PREBUILD", "performance"}, {"LIB_PREBUILD_THREADS", "performance"}, {"PIPE_PREBUILD", "performance"}, {"PIPE_BINARY", "performance"}, {"FAST_CORES", "performance"}, {"CACHE_CORES", "performance"},
    {"ZSTD_NATIVE", "performance"}, {"ZSTD_CHECK", "performance"},
    {"PREWARM_XLATE", "performance"}, {"PREP_SCREEN", "performance"}, {"GPL", "performance"}, {"ASTC", "performance"}, {"MEMORY", "performance"},
    {"TEX_ALIAS", "performance"}, {"TEX_VRAM_PRESSURE", "performance"}, {"TEX_QUALITY", "performance"}, {"ASTC_BC", "performance"}, {"TEX_CACHE", "performance"}, {"TEX_CACHE_MB", "performance"}, {"LOD_GUARD", "performance"}, {"FIX_C0", "performance"}, {"FIX_ZERO", "performance"},
    {"BIND_SKIP", "performance"}, {"SHADER_MEMO", "performance"}, {"PIPE_MEMO", "performance"}, {"TEX_MEMO", "performance"}, {"DESC_TEMPLATE", "performance"}, {"FAST_RETIRE", "performance"}, {"GMEM_NOINLINE", "performance"}, {"GMEM_CACHE", "performance"}, {"GMEM_READ_MIRROR", "performance"}, {"GMEM_CACHE_GFX", "performance"}, {"GMEM_FLAT", "performance"}, {"KEEP_L2", "performance"}, {"CS_CONTRACT", "performance"}, {"FS_CONTRACT", "performance"}, {"PIPE_EVICT_SECS", "performance"}, {"PIPE_EVICT_LINE", "performance"},
    {"PUSH_SKIP", "performance"}, {"SPLIT_DRAWS", "performance"}, {"REPLAY_THREADS", "performance"}, {"SPLIT_IN_PASS", "performance"}, {"SPLIT_US", "performance"}, {"VK_VALIDATION", "performance"},
    {"VK_DYN_VERTEX", "performance"}, {"VK_DYN_A2C", "performance"}, {"VK_SUBGROUP_PIN", "performance"},
    {"TRACE", "diagnostics"}, {"FLIGHT", "diagnostics"}, {"PASS_CRUMBS", "diagnostics"}, {"DRAW_CRUMBS", "diagnostics"}, {"NV_DIAG", "diagnostics"}, {"FLIGHT_SPIKE_MS", "diagnostics"},
    {"WB_FENCE_LIMIT", "diagnostics"}, {"WB_MERGE", "diagnostics"}, {"WB_EXACT", "diagnostics"},
    {"MV_SURVEY", "diagnostics"},
};

// The settings the menu shows: the value in effect when the key is unset, and what the key accepts. The only place a
// default lives: consumers read cfg_value / cfg_int / cfg_double / cfg_bool. A row with an empty default has no fixed
// value (it depends on the machine); its consumer reads cfg_get and keeps an "unset" branch.
#define LIVE 1
#define RESTART 0
static const CfgMeta metas[] = {
    // Screen
    {"FULLSCREEN", "0", "0|1", LIVE}, {"WINDOW_SIZE", "1920x1080", NULL, LIVE},
    {"VK_PRESENT", "mailbox", "mailbox|fifo|immediate", LIVE}, {"GPU_INDEX", "", NULL, RESTART},
    {"GPU_NAME", "", NULL, RESTART},   // written with GPU_INDEX by the menu: the card's name decides (vk_device.c pick_device)
    {"PERF_OVERLAY", "off", "off|fps|full", LIVE},
    {"VRAM_NOTICE", "0", "0|1", LIVE},   // the low video memory notice at the top of the picture (ui/menu.cpp)
#ifdef GAME_OOT   // OoT: the scene's share of the picture is read on every present (frame_rate.c scene_share)
    {"OUTPUT_RES", "1920x1080", NULL, RESTART}, {"RENDER_SCALE", "100", "50|55|60|65|67|70|75|80|85|90|95|100", LIVE}, {"DYNAMIC_SCALE", "off", "off|90|80|70|60|50", LIVE},
#else
    {"OUTPUT_RES", "1920x1080", NULL, RESTART}, {"RENDER_SCALE", "game", "game|50|67|75|100|125|150|200", RESTART},
#endif
    {"UPSCALER", "fsr", "fsr|bilinear|nearest", LIVE}, {"SHARPNESS", "80", "0..100", LIVE},
    {"UPSCALER_SHARPNESS", "auto", "auto|0..100", LIVE},   // vk_dlaa.c vk_dlaa_up_sharpness
    {"PLAIN_SCALER", "auto", "auto|0|1", LIVE},   // vk_dlaa.c plain_wanted, plain_dispatch
    {"DLAA", "0", "0|1", RESTART}, {"DLSS", "dlaa", "dlaa|quality|balanced|performance|ultra_performance", LIVE},
    {"DLSS_PRESET", "default", "default|k|m|l|j|e", LIVE},   // vk_dlaa.c preset_value
    // DLSS 5 (vk_dlss5.inc dlss5_cfg): offered only with NVIDIA's model file; the defaults are Longshot's tuned ones
    {"DLSS5", "0", "0|1", LIVE}, {"DLSS5_SCALE", "65", "25..100", LIVE}, {"DLSS5_DETAIL", "164", "0..300", LIVE},
    {"DLSS5_COLOR", "126", "0..200", LIVE}, {"DLSS5_GUARD", "170", "100..400", LIVE},
    {"DLSS5_STYLE", "cinematic", "standard|natural|cinematic", LIVE},
    {"DLSS5_INTENSITY", "162", "model|0..200", LIVE}, {"DLSS5_STRUCTURE", "122", "model|0..200", LIVE},
    {"DLSS5_TONE", "114", "model|0..200", LIVE}, {"DLSS5_SKIN", "74", "model|0..200", LIVE},
    {"FSR_VERSION", "auto", "auto|4|3", LIVE},               // vk_ffx.cpp fsr_version
    {"DLSS_CHAR_MASK", "65", "0|35|65|100", LIVE}, {"FXAA", "1", "0|1", LIVE}, {"EDGE_AA", "off", "off|fxaa|smaa", LIVE},
    {"ASPECT", "fit", "fit|stretch", LIVE}, {"FOV", "100", "50..140", LIVE},
    {"FOV_HERE", "", "50..140", LIVE}, {"FOV_AREAS", "", NULL, LIVE}, {"FOV_PER_AREA", "0", "0|1", LIVE},
    {"ANISO", "game", "game|2|4|8|16", LIVE},   // vk_texture.c sampler_features
    // colour adjustment (vk_color.c); the preset is the menu's, the four values are what the present uses
    {"COLOR_PRESET", "default", "default|vivid|clarity|custom", LIVE}, {"COLOR_BRIGHTNESS", "0", "-30..30", LIVE},
    {"COLOR_CONTRAST", "100", "70..150", LIVE}, {"COLOR_SATURATION", "100", "50..200", LIVE},
    {"COLOR_GAMMA", "1", "0.8..1.2", LIVE},
    {"COLOR_VISION", "off", "off|protan|deutan|tritan", LIVE}, {"COLOR_VISION_STRENGTH", "100", "0..100", LIVE},
    // HDR output (vk_hdr.c): on at start (the tonemap shader is swapped as shaders load); the nits apply at once
    {"HDR", "0", "0|1", RESTART}, {"HDR_PEAK_NITS", "1000", "400..10000", LIVE}, {"HDR_GAME_NITS", "203", "80..500", LIVE},
    {"HDR_UI_NITS", "203", "80..500", LIVE}, {"HDR_HUE", "80", "0..100", LIVE},
    // the tone mapper of the game's own HDR (hdr_scene.frag): the game's, or RenoDX's PsychoV
    {"HDR_TONEMAP", "game", "game|psychov", LIVE},
    {"DEVICE_PROFILE", "auto", "auto|desktop|deck|handheld", RESTART},
    {"SHADOW_RES", "game", "game|256|512|768|1024|1536|2048", RESTART},
#ifdef GAME_OOT   // the sun cascades' map, set sunfit (oot_sunfit.c sun_wanted): read again on each settings change
    {"SUN_SHADOW", "auto", "auto|game|2200|3072", LIVE},
    {"SUN_STEADY_FAR", "0", "0|1", LIVE},   // cascades 1 and 2 steady too (oot_sunfit.c far_on): the next frame
    {"GRASS_DISTANCE", "1", "0.5|1|2|3|4", LIVE},   // OoT: the short grass blades' reach (oot_grass.c)
    {"DEPTH_OF_FIELD", "1", "0|1", LIVE},   // OoT: 0 leaves the blur pass out (oot_options.c, set dofoff)
    {"TREE_DISTANCE", "1", "0.6|0.8|1|1.25|1.5", LIVE},   // OoT: trees and bushes (oot_options.c, set treereach)
    // the towns' far shadow map, set farshadow (oot_farshadow.c far_pick): read at each map's setup, so a change reaches
    // the next map, never the one on screen (RESTART: no row says when that is)
    {"FAR_SHADOW", "auto", "auto|game|6144|4096", RESTART},
#endif
    {"SHADOW_SCALE", "1", "1..4", RESTART},
    {"SHADOW_RANGE", "100", "50..400", RESTART}, {"CONTACT_SHADOWS", "0", "0..100", RESTART},
    {"PCSS", "0", "0..200", RESTART},
    // Game
#ifdef GAME_OOT   // OoT: the real-time step is its own (recomp/patches-oot-v111.txt); up to the monitor's rate
    {"FPS_LIMIT", "display", "30|35|40|45|50|60|75|90|120|144|165|240|none|half|display", LIVE}, {"FPS60", "1", "0|1", LIVE},
#else
    {"FPS_LIMIT", "60", "30|40|45|60|90|120|144|half|display", LIVE}, {"FPS60", "1", "0|1", LIVE},
#endif
    {"REALTIME", "1", "0|1", RESTART}, {"CLOTH_REALTIME", "1", "0|1", RESTART},
    {"MODS_REBUILD", "auto", "auto|off", RESTART},
    {"HIGHFPS_FIX", "1", "0|1", RESTART},
    {"LANG", "", "ja|en-US|fr|de|it|es|zh-CN|ko|nl|pt|ru|zh-TW|en-GB|fr-CA|es-419|zh-Hans|zh-Hant|pt-BR|pl", RESTART},
    {"OPERATION_MODE", "docked", "docked|handheld", LIVE},
    {"FAST_TEXT", "0", "0|1", RESTART},   // OoT: romfs-patches-fasttext at start (romfs.c)
    {"TEXT_SPEED", "normal", "normal|2|4|instant", LIVE},   // OoT: the patch set textspeed (oot_options.c)
    {"TEXT_SIZE", "100", "100|110|125|150|175", LIVE},     // OoT: the same set (oot_options.c text_size)
    {"DAMAGE_TAKEN", "100", "0|50|100|200|400", LIVE},       // OoT: the patch set damage (oot_options.c damage_taken)
    {"SKIP_CINEMATICS", "0", "0|1", LIVE},                 // OoT: the patch set cinematic (oot_options.c skip_cinematics)
    {"VOICE_LANG", "game", "game|en|ja|de|fr|it|es|es-419|pt-BR|fr-CA", RESTART},   // OoT: voice_lang.c
    {"SKIP_TITLE", "0", "0|1", RESTART},   // OoT: a start with a save goes past the title screen (oot_title_skip.c)
    {"SAVE_BACKUPS", "3", "1..50", LIVE},   // the saves save-backup keeps, read at every save (fs_host.c save_backups)
    {"ASSUME_FOCUS", "1", "0|1", LIVE},   // read on every focus change (ov_system.c)
    {"HEAP_CHECK", "0", NULL, LIVE},      // test runs: the process heap checked every n presents (perf.c heap_check)
    {"DLSSG_UNAVAILABLE", "0", "0|1", RESTART},   // test runs: DLSS-G counted missing, AMD's takes over (vk_dlssg.c)
    // Sound, Controls, Menu
    {"VOLUME", "100", "0..100", LIVE}, {"MUSIC_VOLUME", "100", "0..100", LIVE},   // OoT: pad_speaker.c pad_speaker_gain
    {"AUDIO_CHANNELS", "stereo", "auto|stereo|5.1", RESTART},
    {"LOW_HEALTH_ALARM", "1", "0|1", LIVE}, {"COMPANION_VOICE", "1", "0|1", LIVE},   // OoT: pad_speaker.c pad_speaker_muting
    {"BG_MUTE", "0", "0|1", LIVE},   // silent while the window is in the background (audio_mixer.c)
    // the controller speaker (pad_speaker.c): a cabled DualSense plays the chosen kinds of sound; each off (the TV), pad
    // (the controller alone) or both
    {"PAD_SPEAKER", "1", "0|1", LIVE}, {"PAD_SPEAKER_VOLUME", "100", "0..200", LIVE}, {"PAD_SPEAKER_GAIN", "4", "0..7", LIVE},
    {"PAD_SPEAKER_VOICE", "pad", "off|pad|both", LIVE}, {"PAD_SPEAKER_TARGET", "pad", "off|pad|both", LIVE}, {"PAD_SPEAKER_COMPANION", "both", "off|pad|both", LIVE}, {"PAD_SPEAKER_MUSIC", "both", "off|pad|both", LIVE}, {"PAD_SPEAKER_PICKUP", "pad", "off|pad|both", LIVE},
    {"PAD_SPEAKER_HEALTH", "pad", "off|pad|both", LIVE}, {"PAD_SPEAKER_ITEMS", "both", "off|pad|both", LIVE}, {"PAD_SPEAKER_CUES", "both", "off|pad|both", LIVE}, {"PAD_SPEAKER_MENU", "pad", "off|pad|both", LIVE},
    {"BG_PAUSE", "0", "0|1", LIVE},   // the game stops while the window is in the background (kernel.c kern_pause_set)
    {"PAUSE_KEY", "pause", "none|pause|f5|f6|f7", LIVE},   // stops the game and starts it again (gfx_window_win.c)
    // the game's interface in play, and the key that hides and shows it (oot_hud_hide.c)
    {"HUD", "full", "full|no_map|hidden", LIVE}, {"HUD_KEY", "none", "none|f5|f6|f7", LIVE},
    // held, the game runs faster (frame_rate.c ff_live): a key with the window in front, or the gamepad's two triggers
    {"FAST_FORWARD", "off", "off|f2|f3|zlzr", LIVE}, {"FAST_FORWARD_SPEED", "200", "150|200|300|400", LIVE},
    {"MIC", "default", NULL, LIVE},   // the microphone the game hears when it listens (mic.c): default, off, none or a device name
    {"MOTION", "1", "0|1", LIVE}, {"VIBRATION", "auto", "auto|basic|off", LIVE}, {"DUALSENSE_EXTRAS", "1", "0|1", LIVE}, {"PAD_LIGHT", "1", "0|1", LIVE}, {"DUALSENSE_CRISP", "1", "0|1", RESTART}, {"DUALSENSE_GAME_TRIGGERS", "1", "0|1", LIVE},
    // the gyro's resting bias (motion_fusion.c): taken off while on; the biases are written by the Calibrate gyro row
    {"GYRO_CALIBRATION", "1", "0|1", LIVE}, {"GYRO_BIAS", "", NULL, RESTART},
    {"RUMBLE_STRENGTH", "100", "0..300", LIVE}, {"RUMBLE_CURVE", "0.6", "0.2..1.5", LIVE},
    {"RUMBLE_TRIGGERS", "0", "0|1", LIVE}, {"PAD_LAYOUT", "auto", "auto|nintendo|xbox", LIVE},
    // read at start; the menu says when a change waits for a restart (ui/menu.cpp prompts_note) and where the sets
    // change in the running game (romfs_prompts_live)
#ifdef GAME_OOT   // OoT: auto, the set of the device the player used last (input.c input_prompts_wanted), switched live
    {"PROMPTS", "auto", "auto|nintendo|xbox|pc|playstation|rekarina", LIVE},
#else
    {"PROMPTS", "nintendo", "nintendo|xbox|pc|playstation|rekarina", LIVE},
#endif
#ifdef GAME_OOT   // patch set promptglyphs (runtime/oot_fps.c prompt_glyphs): a text laid out before a live prompt change
    // takes the new buttons; this row is its default (runtime/patches.c), so the patch file's own default (0) stays
    // and an update needs no new lift
    {"PROMPT_GLYPHS", "1", "0|1", RESTART},
#endif
#ifdef GAME_OOT   // OoT: the stick camera's turn speeds through the patch set camspeed, live (oot_options.c)
    {"STICK_DEADZONE", "8", "0..50", LIVE}, {"STICK_SENS", "1", "0.1..3", LIVE},
    {"NO_CAMERA_CENTERING", "0", "0|1", LIVE},   // the patch set camcenter, live (oot_options.c)
#else             // TotK: its camera pack, rewritten at start (camera_speed.c)
    {"STICK_DEADZONE", "8", "0..50", LIVE}, {"STICK_SENS", "1", "0.1..3", RESTART},
#endif
    {"LSTICK_DEADZONE", "", "0..50", LIVE}, {"RSTICK_DEADZONE", "", "0..50", LIVE},
    // the gamepad's right stick turned over left-right / up-down (input.c pad_invert)
    {"PAD_INVERT_X", "0", "0|1", LIVE}, {"PAD_INVERT_Y", "0", "0|1", LIVE},
    {"MOUSE_MODE", "direct", "stick|direct|off", LIVE},
    {"MOUSE_SENS", "1", "0..10", LIVE}, {"MENU_CURSOR", "1", "0|1", LIVE},
    // the mouse camera's vertical counts: times MOUSE_SENS_Y, turned over by MOUSE_INVERT_Y (input.c mouse_take_camera);
    // MOUSE_RAW 0 takes the cursor's motion in place of raw input (input_win.c mouse_raw)
    {"MOUSE_SENS_Y", "1", "0.1..3", LIVE}, {"MOUSE_INVERT_Y", "0", "0|1", LIVE}, {"MOUSE_RAW", "1", "0|1", LIVE},
    // KEY_PLACES 1 the default keys lie where a US keyboard has them, whatever its letters (input_map.c input_map_place)
    {"KEY_PLACES", "1", "0|1", LIVE},
    {"WALK_KEY", "none", NULL, LIVE}, {"WALK_SCALE", "0.51", "0.2..0.9", LIVE},
    // the game's dash on an input of its own: the left stick's press while it is tilted, and this key (input.c dash_apply)
    {"STICK_DASH", "0", "0|1", LIVE}, {"DASH_KEY", "v", NULL, LIVE}, {"DASH_TOGGLE", "0", "0|1", LIVE}, {"NOTE_KEYS", "z,x,c,v,b", NULL, LIVE}, {"NOTE_BENDS", "down,left,right,up", NULL, LIVE},
    // several gamepads: the one pressed last is read (input.c pad_follow); compat: the system's XInput / DirectInput
    // path in place of SDL's own drivers, for a controller listed but silent (input.c start)
    {"PAD_FOLLOW", "1", "0|1", LIVE}, {"PAD_DRIVER", "auto", "auto|compat", RESTART},
    // the cursor over the window hides after this many seconds without moving (input_win.c, input_sdl.c); 0 never
    {"CURSOR_HIDE", "3", "0|1|3|5|10", LIVE},
    // a cursor shown in full screen stays inside the window (input_win.c cursor_update, input_sdl.c cursor_apply)
    {"CURSOR_CONFINE", "1", "0|1", LIVE},
    // keyboard and mouse ignored while a gamepad is connected (input.c kbm_off); the screenshot key and whether the
    // picture keeps the menu and the overlays (input.c screenshot_key, gfx_present.c screenshot_path)
    {"KBM_OFF", "0", "0|1", LIVE}, {"MENU_GUIDE", "1", "0|1", LIVE}, {"SCREENSHOT_KEY", "f12", "none|f12|f9|f7|f6|f5", LIVE},
    {"SCREENSHOT_OVERLAY", "0", "0|1", LIVE},
    // the order of the menu's own list (ui/menu.cpp tab_menu langs[], after "Automatic")
    {"MENU_LANG", "", "en|de|es|fr|it|nl|pt|pt-BR|ru|ja|ko|zh-Hans|zh-Hant", LIVE},
    {"AMIIBO_DIR", "", NULL, LIVE},
    {"AMIIBO_KEY", "f4", "none|f4|f3|f2", LIVE},   // taps the last amiibo without the menu (amiibo.c amiibo_tap_last)
    {"AMIIBO_LAST", "", NULL, LIVE},                   // the dump tapped last on the Amiibo page
    // Discord Rich Presence (discord_rpc.c): on by default, as other ports show theirs; the status names only the port
    // and the play time, Discord's own settings can hide it, and the Menu tab of the settings menu switches it off.
    // The update notice (update_note.c): one request for the newest release when the game starts.
    {"UPDATE_CHECK", "1", "0|1", LIVE},
    {"DISCORD_RPC", "1", "0|1", LIVE},
    // The achievements (oot_achievements.c): the game's own stat counters and defeated foes, read while playing; what is
    // unlocked stays in the profile folder. The toast while playing and its sound can be off apart.
    {"ACHIEVEMENTS", "1", "0|1", LIVE}, {"ACHIEVEMENT_TOASTS", "1", "0|1", LIVE}, {"ACHIEVEMENT_SOUND", "1", "0|1", LIVE},
#ifdef GAME_OOT   // Rekarina's own Discord application and its art asset (the key Discord gave the uploaded file)
    {"DISCORD_APP_ID", "1571222830069194843", NULL, LIVE},
    {"DISCORD_IMAGE", "discord-icon", NULL, LIVE},
#else             // the application of TotK Recomp
    {"DISCORD_APP_ID", "1567232599846293504", NULL, LIVE},
    {"DISCORD_IMAGE", "totk_512x512", NULL, LIVE},
#endif
    // Advanced: scheduling
    {"ASYNC_PREEMPT", "1", "0|1|2", RESTART}, {"REPLAY_ASYNC", "0", "0|1", RESTART},
    {"ASYNC_DLSS", "0", "0|1|2", RESTART},   // vk_device.c, vk_dlaa.c: DLSS's upscale on the compute queue (off until one lost device is explained; 1: while the GPU holds the frame and the card is not nearly full, 2: always)
    {"FREE_CORES", "0", "0|1", RESTART}, {"TIMER_1MS", "1", "0|1", RESTART},
    {"WS_HARD", "1", "0|1", RESTART},   // main.c: the working set's minimum is a hard one
    {"PROCESS_PRIORITY", "above", "normal|above|high", RESTART},   // main.c
    // shaders and pipelines
    {"PIPE_WAIT", "default", "default|draw", RESTART}, {"PIPE_SKIP", "fullscreen", "strict|any|fullscreen", RESTART},
    {"LIB_PREBUILD", "1", "0|1", RESTART}, {"LIB_PREBUILD_THREADS", "", "1..64", RESTART},
    {"PIPE_PREBUILD", "1", "0|1", RESTART}, {"PREWARM_XLATE", "", "1..64", RESTART}, {"PREP_SCREEN", "1", "0|1", RESTART}, {"PREPARE_DRIVER", "1", "0|1", RESTART}, {"GPL", "1", "0|1", RESTART},
    {"SEED_PREBUILD", "auto", "auto|all|used|place|none", RESTART},   // no menu row: the release's records at the start (vk_pipeline.c keys_seed)
    // textures and memory
    {"ASTC", "auto", "auto|gpu|native|cpu", RESTART}, {"MEMORY", "auto", "auto|import|mirror|verify", RESTART},
    {"TEX_ALIAS", "1", "0|1", RESTART}, {"TEX_VRAM_PRESSURE", TEX_VRAM_PRESSURE_DEFAULT, "0..100", RESTART},
    {"TEX_QUALITY", "auto", "auto|full|half|quarter", LIVE},   // vk_texture.c "texture quality"
    {"TEX_CACHE", "1", "0|1", RESTART}, {"TEX_CACHE_MB", "14336", "256..65536", RESTART},   // vk_texture.c "texture cache"
#ifdef GAME_OOT   // OoT: BC3 by default (vk_astc.c create_bc_pipeline)
    {"ASTC_BC", "1", "0|1", RESTART},
#else
    {"ASTC_BC", "", "0|1", RESTART},
#endif
    // (OoT too, since a checked run compared the two decoders: recomp/patches-oot-v111.txt, set zstd)
    {"ZSTD_NATIVE", "1", "0|1", RESTART}, {"ZSTD_CHECK", "0", "0|1", RESTART},
    // render fixes
    {"LOD_GUARD", "1", "0|1", RESTART}, {"FIX_C0", "1", "0|1", RESTART}, {"FIX_ZERO", "1", "0|1", RESTART},
    // TAA: no fixed default, the device's own: unset runs as dlss did, DLSS where it runs and AMD FSR in its place
    // elsewhere (vk_dlaa.c vk_dlaa_init); the menu shows and marks that one (ui/menu.cpp rows_upscale)
    {"TAA", "", "dlss|fsr3|fsr1", RESTART}, {"GAME_ASPECT", "16:9", "16:9|window|16:10|21:9|32:9", RESTART}, {"HUD_EDGES", "1", "0|1", RESTART}, {"GAME_RES", "1440", "720|800|900|1080|1440|1800|2160|2880|window", RESTART}, {"FRAMEGEN", "off", "off|fsr3|dlss", RESTART}, {"FRAMEGEN_MULT", "2", "2|3|4|5|6", LIVE}, {"REFLEX", "0", "0|1|2", LIVE}, {"ANTILAG", "0", "0|1", LIVE}, {"BIND_SKIP", "1", "0|1", RESTART}, {"SHADER_MEMO", "1", "0|1", RESTART}, {"PIPE_MEMO", "1", "0|1", RESTART}, {"TEX_MEMO", "1", "0|1", RESTART},
    {"DESC_TEMPLATE", "1", "0|1", RESTART},
    {"FAST_RETIRE", "1", "0|1", RESTART},
    {"GMEM_NOINLINE", "0", "0..4096", RESTART},
    {"GMEM_CACHE", "2", "0|1|2", RESTART},
    {"GMEM_READ_MIRROR", "1", "0|1", RESTART},
    {"GMEM_CACHE_GFX", "0", "0|1", RESTART},
    {"GMEM_FLAT", "auto", "auto|0|1|2", RESTART},
    {"KEEP_L2", "auto", "auto|0|1", RESTART},
    {"CS_CONTRACT", "0", "0|1", RESTART},
    {"FS_CONTRACT", "0", "0|1", RESTART},
    {"PIPE_EVICT_SECS", "120", "0..3600", RESTART},
    {"PIPE_EVICT_LINE", "95", "0..100", RESTART},
    {"PUSH_SKIP", "1", "0|1", RESTART}, {"SPLIT_DRAWS", "16", "0..1000", RESTART}, {"REPLAY_THREADS", "0", "0..12", RESTART},
    {"SPLIT_US", "150", "0..20000", RESTART}, {"SPLIT_IN_PASS", "60", "0..5000", RESTART},
    // Vulkan
    {"VK_VALIDATION", "0", "0|1", RESTART}, {"VK_DYN_VERTEX", "", "0|1", RESTART},
    {"VK_DYN_A2C", "", "0|1", RESTART}, {"VK_SUBGROUP_PIN", "1", "0|1", RESTART},
    // diagnostics
    {"TRACE", "", NULL, RESTART}, {"FLIGHT", "0", "0|1", RESTART}, {"FLIGHT_SPIKE_MS", "100", "0..60000", RESTART},
    {"WB_FENCE_LIMIT", "65536", "0..1073741824", RESTART}, {"WB_MERGE", "1", "0|1", RESTART}, {"WB_EXACT", "1", "0|1", RESTART},
    {"PASS_CRUMBS", "", "0|1", RESTART},
    {"DRAW_CRUMBS", "", "0|1|top", RESTART},   // vk_exec_draw.c draw marks; unset: the run after a lost device, on AMD   // vk_crumbs.c pass marks; unset: VK_AMD_buffer_marker only
    {"INPUT_RECORD", "", NULL, RESTART},
};

static int is_known(const char *key) {
    for (size_t i = 0; i < sizeof known / sizeof *known; i++)
        if (!strcmp(known[i], key)) return 1;
    return !strncmp(key, "CHEAT_", 6);   // cheats.c and the cheat patch sets (tools/cheats.py)
}

static void clear(void) {
    for (int i = 0; i < n_entries; i++) free(entries[i].key), free(entries[i].value);
    n_entries = 0;
}

static char *trim(char *s) {
    while (*s == ' ' || *s == '\t') s++;
    char *e = s + strlen(s);
    while (e > s && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\r')) *--e = 0;
    return s;
}

// The key of a setting's name (either prefix), or NULL for a name that is no setting's.
static const char *key_of(const char *name) {
    if (!strncasecmp(name, PREFIX, PREFIX_LEN)) return name + PREFIX_LEN;
    if (!strncasecmp(name, OLD_PREFIX, OLD_PREFIX_LEN)) return name + OLD_PREFIX_LEN;
    return NULL;
}

// The spelling the settings table lists for a value typed in another letter case. A row that lists its values
// ("mailbox|fifo|immediate") was read with the listed spelling only: "Immediate" typed into rekarina.ini by hand was no
// value the present mode knew, it fell back to VSync, and a tester's benchmark of "Immediate" measured VSync
// (2.0.11-rc.21). Writes the listed spelling over value (the same length) and returns 1 when the two differed only in
// case; 0 for an exact match, no match, or a row that lists no values.
static int listed_case(const char *key, char *value) {
    const CfgMeta *m = NULL;
    for (size_t i = 0; i < sizeof metas / sizeof *metas && !m; i++)
        if (!strcasecmp(metas[i].key, key)) m = &metas[i];
    if (!m || !m->values || !strchr(m->values, '|')) return 0;
    size_t n = strlen(value);
    for (int pass = 0; pass < 2; pass++)   // an exact match first: it is never rewritten
        for (const char *p = m->values;;) {
            const char *q = strchr(p, '|');
            size_t l = q ? (size_t)(q - p) : strlen(p);
            if (l == n && (pass ? !strncasecmp(p, value, n) : !memcmp(p, value, n))) {
                if (!pass) return 0;
                memcpy(value, p, n);
                return 1;
            }
            if (!q) break;
            p = q + 1;
        }
    return 0;
}

// A value from the environment without the blanks around it, in the spelling its row lists (listed_case). `set
// REKARINA_X=0 ` in a .bat file keeps the space after the 0, and a switch that compares with "0" (rt_knob) then read
// "0 " as on: two players' test runs changed nothing and the log could not say why (2026-11-21). The changed copy is
// kept, as callers keep the pointer they get (a new one when the variable changes); said once per variable and value.
static const char *env_trim(const char *var, const char *key, const char *e) {
    size_t n = e ? strlen(e) : 0;
    if (!n) return e;
    const char *a = e, *z = e + n;
    while (a < z && isspace((unsigned char)*a)) a++;
    while (z > a && isspace((unsigned char)z[-1])) z--;
    int blanks = a != e || z != e + n, recase = 0;
    char probe[64];
    if ((size_t)(z - a) < sizeof probe) {
        memcpy(probe, a, (size_t)(z - a));
        probe[z - a] = 0;
        recase = listed_case(key, probe);
    }
    if (!blanks && !recase) return e;
    static struct { char var[128]; char *orig, *value; } kept[32];
    static int nkept;
    static PlatMutex lock = PLAT_MUTEX_INIT;
    const char *r = e;
    plat_mutex_lock(&lock);
    int i = 0, said = 0;
    while (i < nkept && strcmp(kept[i].var, var)) i++;
    if (i < nkept ? strcmp(kept[i].orig, e) != 0 : nkept < 32) {   // new, or the variable changed (old strings stay)
        char *v = malloc((size_t)(z - a) + 1), *o = strdup(e);
        if (v && o) {
            memcpy(v, a, (size_t)(z - a));
            v[z - a] = 0;
            if (recase) listed_case(key, v);
            snprintf(kept[i].var, sizeof kept[i].var, "%s", var);
            kept[i].orig = o;
            kept[i].value = v;
            if (i == nkept) nkept++;
            said = 1;
        } else {
            free(v), free(o);
        }
    }
    if (i < nkept) r = kept[i].value;
    plat_mutex_unlock(&lock);
    // outside the lock: the log may read a setting itself
    if (said)
        rt_log("cfg: %s is \"%s\" in the environment%s: read as \"%s\"%s", var, e, blanks ? ", with blanks around the value" : "",
               r, recase ? ", the spelling the setting lists" : "");
    return r;
}

// The environment's value for a key: REKARINA_<key>, else TOTK_<key>.
static const char *env_of(const char *key) {
    char var[128];
    snprintf(var, sizeof var, PREFIX "%s", key);
    const char *e = getenv(var);
    if (e) return env_trim(var, key, e);
    snprintf(var, sizeof var, OLD_PREFIX "%s", key);
    return env_trim(var, key, getenv(var));
}

const char *cfg_env(const char *name) {
    const char *k = key_of(name);
    return k ? env_of(k) : getenv(name);
}

// The upper-case key without the prefix, in place.
static char *norm_key(char *key) {
    for (char *p = key; *p; p++) *p = (char)toupper((unsigned char)*p);
    const char *k = key_of(key);
    return k ? (char *)k : key;
}

static void add(char *key, char *value, int line) {
    key = norm_key(key);
    size_t vl = strlen(value);
    if (vl >= 2 && value[0] == '"' && value[vl - 1] == '"') value[vl - 1] = 0, value++;
    if (!*key) return;
    if (!is_known(key)) rt_log("cfg: " RT_INI_FILE " line %d: unknown key '%s'", line, key);
    if (!*value) return;   // "key =" leaves the setting at its default
    char typed[64];
    snprintf(typed, sizeof typed, "%s", value);
    if (listed_case(key, value))
        rt_log("cfg: " RT_INI_FILE " line %d: %s = %s read as \"%s\", the spelling the setting lists", line, key, typed, value);
    for (int i = 0; i < n_entries; i++)
        if (!strcmp(entries[i].key, key)) {   // a repeated key: the later line wins
            free(entries[i].value);
            entries[i].value = strdup(value);
            return;
        }
    if (n_entries == CFG_MAX_KEYS) return;
    entries[n_entries++] = (CfgEntry){strdup(key), strdup(value), 0, 0};
}

// 0.1.9 had the Xbox prompts as a pad layout: pad_layout = xbox_prompts is pad_layout = nintendo with prompts = xbox.
// Read as those two, which the menu shows and the next cfg_save writes; a prompts line of the file's own wins. The
// value still works from the environment (input_pad_layout_pick, input_prompts_pick).
static void migrate(void) {
    CfgEntry *layout = NULL, *prompts = NULL;
    for (int i = 0; i < n_entries; i++) {
        if (!strcmp(entries[i].key, "PAD_LAYOUT")) layout = &entries[i];
        if (!strcmp(entries[i].key, "PROMPTS")) prompts = &entries[i];
    }
    if (!layout || strcasecmp(layout->value, "xbox_prompts")) return;
    free(layout->value);
    layout->value = strdup("nintendo");
    layout->dirty = 1;
    if (!prompts && n_entries < CFG_MAX_KEYS) entries[n_entries++] = (CfgEntry){strdup("PROMPTS"), strdup("xbox"), 1, 0};
    rt_log("cfg: " RT_INI_FILE " pad_layout = xbox_prompts is read as pad_layout = nintendo and prompts = %s",
           prompts ? prompts->value : "xbox");
}

int cfg_load(const char *path) {
    clear();
    uint64_t size = 0;
    uint8_t *data = plat_file_read(path, &size);
    if (!data) return 0;
    char *p = (char *)data;
    if (size >= 3 && !memcmp(p, "\xEF\xBB\xBF", 3)) p += 3;   // editors add a BOM
    for (int line = 1; *p; line++) {
        char *eol = strchr(p, '\n');
        if (eol) *eol = 0;
        char *s = trim(p);
        char *eq = strchr(s, '=');
        if (*s && *s != '#' && *s != ';' && *s != '[') {
            if (!eq) rt_log("cfg: " RT_INI_FILE " line %d: no '=' in '%s'", line, s);
            else {
                *eq = 0;
                add(trim(s), trim(eq + 1), line);
            }
        }
        if (!eol) break;
        p = eol + 1;
    }
    free(data);
    migrate();
    return 1;
}

// ---- device profiles: defaults for a known machine, below the environment and rekarina.ini and above the table, so any
// key the player sets wins and resetting a key in the menu returns to the profile's value. REKARINA_DEVICE_PROFILE = auto
// (default: the Steam Deck or a Windows handheld when the firmware says so), desktop (none), deck or handheld.
//
// The Steam Deck (LCD Jupiter, OLED Galileo; 1280x800, 16:10, 4 Zen 2 cores, RDNA 2 with 8 CUs sharing 16 GB): the game
// at the screen's 1280x800 with its own scene scale (the aspect patch gives the camera its 16:10, resolution.c, and the
// romfs-patches-1280x800 overlay the HUD's);
// fullscreen and vsync, as gamescope composes Game Mode; 60 fps (40 before 2026-12-29, which the Deck now holds with room).
// OoT: the game's own handheld mode (the console's screen: a 1920x1080 picture, ~30 % less GPU time than docked on an
// RTX 5070 standing in the village, 2026-11-15) and quarter textures (the 16 GB are the GPU's memory too; the free-memory
// counter "auto" uses is not there under Proton).
// Starting points to replace with measured ones (docs/tester-guide.md, Steam Deck).
typedef struct { const char *key, *value; } ProfileKey;
static const ProfileKey DECK[] = {
    {"FULLSCREEN", "1"}, {"WINDOW_SIZE", "1280x800"}, {"OUTPUT_RES", "1280x800"}, {"RENDER_SCALE", "game"},
    {"VK_PRESENT", "fifo"}, {"FPS_LIMIT", "60"},
    // The Deck's own gyro under Linux (input.c deck_gyro_prepare): Steam hands games a virtual pad without motion
    // sensors. A tester's Steam Deck OLED, launched from Steam, read live gyro and accelerometer with it (GitHub #19,
    // 2026-12-18); the buttons and sticks stay Steam Input's. deck_gyro = 0 in rekarina.ini turns it off.
    {"DECK_GYRO", "1"},
#ifdef GAME_OOT
    {"OPERATION_MODE", "handheld"}, {"TEX_QUALITY", "quarter"},
    // The forest on a Steam Deck (RADV, Mesa 24.3, 4 cores and 8 threads), 1.2.10, the scripted walk, the limiter off: 10.5
    // fps with the keys above, 27 to 32 with these; neither the mesh emulation alone nor the other keys alone move it
    // (10.6 and 10.7). The picture at 720 lines with the 3D scene at half of it scaled up by FSR 1, the frame's replay on
    // its own thread so the GPU is not left waiting for the CPU, six recording threads then (four by default; eight
    // were slower; three now, below), and the compute emulation of mesh draws: one mesh draw of the lighting pass cost a fixed 14 ms on RADV
    // whatever its size, under 3 ms emulated. The cost: the emulation changes the forest's fog and light shafts (darker
    // than the mesh draw's). It is on because 10 fps is not playable; mesh_emulate = 0 in rekarina.ini turns it off.
    // The scale is quality (two thirds): the game's handheld mode already draws three quarters of the 720-line picture
    // (960x540), and performance's half of that was 480x270 where half the picture, 640x360, was meant (a tester's
    // Deck, rc.24: the forest at 24 fps either way, bound by the CPU, so the larger scene costs nothing seen).
    // Three recording threads since 2026-12-17 (six before): the frame is now bound by the game's own threads (a
    // tester's Deck in the field, rc.42: the replay waited 892 of its 977 ms for their signals), and the recording
    // threads take their processors. A Ryzen 7 9700X held to 4 cores and 8 threads with these keys (async replay, mesh
    // emulation, 720, quarter textures, uncapped), the benchmark tour, ABBA: 3 threads 116.1 and 115.0 fps against 6 at
    // 107.2 and 108.8 (1 % low 82.1 / 82.6 against 79.7 / 80.6). Two since 2026-12-18: held to 2 cores and 4 threads,
    // which loads it as a Deck is loaded (the tester's replay thread was off the processor 4 to 10 ms of a long frame),
    // 2 threads ran 65-66 fps against 52-61 with 3 and 45-65 with 1 (vk_exec.c par_on has the runs); at 4 cores and 8
    // threads 2 and 3 came out the same. Three again since 2026-12-22, when the replay had become what bounds the frame
    // there: the benchmark on the tester's Deck (2.0.12-rc.29, one run each) gave 49.8 fps with 3 against 49.3 with 2, and
    // a 1 % low of 35.8 against 33.3, better at each of the five places. replay_threads in rekarina.ini sets it.
    {"TAA", "fsr1"}, {"DLSS", "quality"}, {"REPLAY_ASYNC", "1"}, {"REPLAY_THREADS", "3"}, {"MESH_EMULATE", "1"},
    // The picture in the screen's own 1280x800 and the scene at the handheld mode's three quarters of it (960x600), nothing
    // else taken off, since 2026-12-29. Before, FSR 1 stretched two thirds of that again on a 720-line 16:9 picture: a scene of
    // 640x360, from the days of 25 fps. A tester's Deck OLED at its 15 W ran the benchmark at 55.6 fps with these four, his own
    // choice (52 to 60 by place, 1 % low 45; 2.0.12-rc.47), its graphics part busy 12.5 to 15.4 ms a frame.
    {"GAME_RES", "800"}, {"GAME_ASPECT", "16:10"}, {"DLAA", "0"}, {"SHARPNESS", "55"},
    // The end of a memory pool queued for the replay instead of waiting for it (vk_backend.c "Queued pool ends"): a
    // tester's Deck (rc.21) drained the replay queue at pool ends for 1.3 to 5.5 ms of a frame. A Ryzen 7 9700X held to
    // 2 cores and 4 threads with these keys, the benchmark tour (2026-12-21): 75.6 and 73.3 fps against 67.6
    // and 63.5 with the drain (1 % low 53.3 / 51.0 against 46.8 / 42.1), no flashes in the flight recorder, the game's
    // waits at pool ends 396 ms a run against 991. pool_end = drain in rekarina.ini brings the wait back.
    {"POOL_END", "stream"},
    // The 3D scene enlarged by EASU instead of the game's own scaler network (vk_fsr.c vk_fsr_plain): the network was
    // the costliest single dispatch of a Deck frame, about 3.7 ms of GPU work (a tester's pass timings, rc.20), on a
    // frame the GPU bounds once the memory comes from the driver (34-35 fps in the forest, rc.27); EASU there costs well
    // under a millisecond, and the picture is a touch softer (the owner's choice, 2026-11-29). plain_scaler = 0 brings
    // the network back.
    {"PLAIN_SCALER", "1"},
    // Guest memory from the GPU driver under Linux (vk_memory.c vk_mem_driver_memory; auto takes it on NVIDIA only). Under
    // shadow storage a tester's Deck in the forest (rc.24) spent 9.7 ms of every 40 ms frame on write-watch queries (880
    // a frame over 4,400 MiB) and about 4.8 ms more copying pools into their shadows: the CPU the forest is bound by. The
    // Deck passed `--memory-test` and ran 8.8 fps with driver memory against 5.1 under shadow storage (1.2.3), and a ROG
    // Ally X on the same driver family played the field 24 to 28 fps against 18 to 20 (cfg.c HANDHELD).
    {"LINUX_GUEST_MEMORY", "driver"},
    // Copies of the pools the game draws from, as on a discrete card, not the pools themselves: only then can the game be
    // told of its results before the frame's end (vk_sync.c vk_sync_results_on), and without that the replay of the next
    // frame waited 12 ms of every frame for the game. A tester's Deck (2.0.12-rc.27, unclenuggets), the benchmark: the
    // Market 38.8 fps with the pools in place, 49.4 with the copies (1 % low 25.3 and 33.1); the other places kept their
    // 31 to 40 fps because the shader archive's copy found no room there, which vk_memory.c vk_mem_use and mirror_create
    // now go around. The copies take 0.3 to 0.6 GB of the PC's memory. memory = import in rekarina.ini: in place.
    {"MEMORY", "mirror"},
#endif
    {NULL, NULL},
};
// Windows handhelds (ROG Ally and Ally X, ROG Xbox Ally, Legion Go, MSI Claw: 1920x1080 or more, an integrated GPU
// sharing 16 to 32 GB): fullscreen at the screen's size, the game's handheld mode, 60 fps. Texture quality stays auto
// (Windows reports the free video memory there).
static const ProfileKey HANDHELD[] = {
    {"FULLSCREEN", "1"}, {"FPS_LIMIT", "60"},
#ifdef GAME_OOT
    // The picture at 1080 lines, not the desktop's 1440: these screens have 1080 or 1200 (a Legion Go 1600), and an
    // integrated GPU is what bounds them. A Legion Go S (Ryzen Z2 Go, SteamOS, 25 W) ran the benchmark at 23 fps with
    // 1440, its GPU 30 to 37 ms a frame (a tester, 2.0.11); 1080 draws 56 % of those pixels.
    {"GAME_RES", "1080"},
    // The picture in the screen's shape: a 16:10 screen (Legion Go S 1920x1200, Legion Go 2560x1600) had the 16:9
    // picture with bars above and below; the window's shape fills it, and at the same height a 16:10 picture is narrower
    // (1728x1080 against 1920x1080), so it costs nothing. A 16:9 screen (ROG Ally, Claw) keeps the game's own.
    {"GAME_ASPECT", "window"},
    {"OPERATION_MODE", "handheld"},
#ifndef _WIN32
    // The same handhelds under Linux (Bazzite, SteamOS) draw through RADV: a ROG Ally X (Phoenix, Mesa 25.2.4) lost its
    // graphics device about 40 s into the field, twice at the same mesh draw of a 120x68 pass (a tester's draw marks,
    // 2.0.0-rc.25); the compute emulation of mesh draws, which the Steam Deck profile already takes, goes around it.
    // Guest memory from the GPU driver (vk_memory.c vk_mem_driver_memory; auto takes it on NVIDIA only): the same Ally X
    // ran the field at 24 to 28 fps with it against 18 to 20 under shadow storage, with 3.3 GB of memory committed
    // against 8 (rc.25), and played six minutes of the field without a fault at 44 to 48 fps with the emulation (rc.26).
    {"MESH_EMULATE", "1"}, {"LINUX_GUEST_MEMORY", "driver"},
#endif
#endif
    {NULL, NULL},
};
// Another maker's handheld under SteamOS (a Legion Go S): Steam sets SteamDeck=1 there too, and such a machine had the
// Deck's profile whole, so its 1920x1200 screen got the 1280x800 picture of the Deck's (a tester's report, 2026-12-22).
// The picture is HANDHELD's, the keys that take work from four Zen cores and an integrated Radeon are DECK's (their
// reasons are there). The same tester's Z2 Go drew a 1080-line picture from a 540-line scene, as here, in 13 to 16 ms
// of GPU a frame and held his 40 fps limit in every place of the benchmark. Textures stay auto: by the memory it finds.
static const ProfileKey STEAMOS_HANDHELD[] = {
    {"FULLSCREEN", "1"}, {"VK_PRESENT", "fifo"}, {"FPS_LIMIT", "60"},
#ifdef GAME_OOT
    {"GAME_RES", "1080"}, {"GAME_ASPECT", "window"}, {"OPERATION_MODE", "handheld"},
    {"DLAA", "1"}, {"TAA", "fsr1"}, {"DLSS", "quality"}, {"PLAIN_SCALER", "1"},
    {"REPLAY_ASYNC", "1"}, {"REPLAY_THREADS", "3"}, {"MESH_EMULATE", "1"}, {"POOL_END", "stream"},
    {"LINUX_GUEST_MEMORY", "driver"}, {"MEMORY", "mirror"},
    // The graphics clock found by the frame time and held through SteamOS's own service (vk_gpu_tune.c has the reason and the
    // numbers: a Z2 Go at 15 W, 23.9 fps with the driver's clocks, 34.0 with a fixed 1000 MHz). gpu_clock = 0: the driver's.
    {"GPU_CLOCK", "tune"},
#endif
    {NULL, NULL},
};
// device_profile = deck on a machine that is no Deck: the launcher's set for low-end PCs (installer/settings.py low_end_on) and what
// players with a GTX 1050 or older set by hand. For them DECK with the picture it had when it was chosen for that: 720 lines in
// 16:9, FSR 1 from two thirds of the scene, 40 fps. Asked before DECK.
static const ProfileKey LIGHT[] = {
    {"FPS_LIMIT", "40"},
#ifdef GAME_OOT
    {"GAME_RES", "720"}, {"GAME_ASPECT", "16:9"}, {"DLAA", "1"}, {"SHARPNESS", "80"},
#endif
    {NULL, NULL},
};
static int profile_light;  // written before profile
static int profile = -1;   // 0 none, 1 Steam Deck, 2 Windows handheld, 3 another maker's handheld under SteamOS
static const ProfileKey *const PROFILE_KEYS[4] = {NULL, DECK, HANDHELD, STEAMOS_HANDHELD};

static int read_line(const char *path, char *out, size_t n) {
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    int ok = fgets(out, (int)n, f) != NULL;
    fclose(f);
    out[ok ? strcspn(out, "\r\n") : 0] = 0;
    return ok;
}

// Steam sets SteamDeck=1 on a Steam Deck and on other makers' handhelds with SteamOS.
static int steam_says_deck(void) {
    const char *env = getenv("SteamDeck");
    return env && !strcmp(env, "1");
}

// The Steam Deck: Valve's board, product Jupiter or Galileo (/sys/class/dmi/id, or the BIOS key Wine fills from it
// and Windows on a Deck has).
static int on_steam_deck(void) {
    char vendor[64], product[64];
    if (plat_machine_name(product, sizeof product) && (!strcmp(product, "Jupiter") || !strcmp(product, "Galileo")))
        return 1;
    return read_line("/sys/class/dmi/id/board_vendor", vendor, sizeof vendor) && !strcmp(vendor, "Valve") &&
           read_line("/sys/class/dmi/id/product_name", product, sizeof product) &&
           (!strcmp(product, "Jupiter") || !strcmp(product, "Galileo"));
}

// A handheld PC by the firmware's product name: ROG Ally (RC71L), Ally X (RC72LA), ROG Xbox Ally (RC73), Legion Go
// (83E1, 83N0, 83N1), Legion Go S (83L3), MSI Claw. Lenovo's product name is the machine type; under Linux the family
// and version lines name the model as well ("Legion Go S 8APU1"), which finds the machine types not listed here (the
// Legion Go S sold with SteamOS among them).
static int on_windows_handheld(void) {
    static const char *const names[] = {"ROG Ally", "RC71L", "RC72LA", "RC73", "Legion Go", "83E1", "83L3", "83N0", "83N1",
                                        "Claw"};
    char p[3][128] = {{0}};
    plat_machine_name(p[0], sizeof p[0]);
    read_line("/sys/class/dmi/id/product_family", p[1], sizeof p[1]);
    read_line("/sys/class/dmi/id/product_version", p[2], sizeof p[2]);
    for (int k = 0; k < 3; k++)
        for (size_t i = 0; *p[k] && i < sizeof names / sizeof *names; i++)
            if (strstr(p[k], names[i])) return 1;
    return 0;
}

static const char *raw_get(const char *name);

static int profile_of(void) {
    int p = __atomic_load_n(&profile, __ATOMIC_ACQUIRE);
    if (p >= 0) return p;
    const char *set = raw_get(PREFIX "DEVICE_PROFILE");
    if (set && !strcmp(set, "deck")) p = 1, profile_light = !on_steam_deck() && !steam_says_deck();
    else if (set && !strcmp(set, "handheld")) p = steam_says_deck() ? 3 : 2;
    else if (set && *set && strcmp(set, "auto")) p = 0;
    else if (on_steam_deck()) p = 1;
    else if (on_windows_handheld()) p = steam_says_deck() ? 3 : 2;
    else p = steam_says_deck();   // no name of the firmware's known: the Deck's, as Steam says
    __atomic_store_n(&profile, p, __ATOMIC_RELEASE);
    return p;
}

const char *cfg_device_profile(void) {
    int p = profile_of();
    return p == 1 ? "deck" : p ? "handheld" : "desktop";
}

static const char *raw_get(const char *name) {
    const char *key = key_of(name);
    if (!key) return getenv(name);
    const char *e = env_of(key);
    if (e) return e;
    int n = __atomic_load_n(&n_entries, __ATOMIC_ACQUIRE);
    for (int i = 0; i < n; i++)
        if (!strcasecmp(entries[i].key, key)) return __atomic_load_n(&entries[i].value, __ATOMIC_ACQUIRE);
    return NULL;
}

// RecompLauncher's full-screen view for a controller started this game (it sets RECOMPLAUNCHER_MODE for what it starts;
// its docs/DEVELOPERS.md, "Controllers and Big Picture mode"): fullscreen is the default then, a player's own choice wins.
static int from_big_picture(void) {
    static int on = -1;
    if (on < 0) {
        const char *m = getenv("RECOMPLAUNCHER_MODE");
        on = m && !strcmp(m, "bigpicture");
    }
    return on;
}

const char *cfg_get(const char *name) {
    const char *v = raw_get(name), *key = key_of(name);
    if (v || !key) return v;
    int p = profile_of();
    for (const ProfileKey *k = p == 1 && profile_light ? LIGHT : NULL; k && k->key; k++)
        if (!strcasecmp(k->key, key)) return k->value;
    for (const ProfileKey *k = p ? PROFILE_KEYS[p] : NULL; k && k->key; k++)
        if (!strcasecmp(k->key, key)) return k->value;
    return from_big_picture() && !strcasecmp(key, "FULLSCREEN") ? "1" : NULL;
}

// Whether name's value comes from the player (the environment or rekarina.ini), not a profile or the table.
int cfg_is_set(const char *name) { return raw_get(name) != NULL; }

unsigned cfg_version(void) { return __atomic_load_n(&version, __ATOMIC_ACQUIRE); }

int cfg_from_env(const char *name) { return cfg_env(name) != NULL; }

// Keys that hold a state of the running game for the menu and are never written to the file: the field of view of the
// area the hero is in (resolution.c fov_area_tick keeps the areas' values in FOV_AREAS).
static int session_only(const char *key) { return !strcmp(key, "FOV_HERE"); }

void cfg_set(const char *name, const char *value) {
    const char *k = key_of(name);
    if (!k || !value) return;
    char key[64];
    snprintf(key, sizeof key, "%s", k);
    for (char *p = key; *p; p++) *p = (char)toupper((unsigned char)*p);
    plat_mutex_lock(&set_lock);
    int i = 0, n = n_entries;
    while (i < n && strcmp(entries[i].key, key)) i++;
    if (i < n) {
        if (!entries[i].value || strcmp(entries[i].value, value)) {
            __atomic_store_n(&entries[i].value, strdup(value), __ATOMIC_RELEASE);   // the old string stays for readers
            entries[i].dirty = !session_only(key);
        }
        entries[i].removed = 0;   // a value set after cfg_reset replaces the line instead of deleting it
    } else if (n < CFG_MAX_KEYS) {
        entries[n] = (CfgEntry){strdup(key), strdup(value), !session_only(key), 0};
        __atomic_store_n(&n_entries, n + 1, __ATOMIC_RELEASE);
    }
    __atomic_add_fetch(&version, 1, __ATOMIC_RELEASE);
    plat_mutex_unlock(&set_lock);
}

int cfg_reset(const char *const *keys, int n) {
    int done = 0;
    plat_mutex_lock(&set_lock);
    for (int k = 0; k < n; k++) {
        char key[64];
        snprintf(key, sizeof key, "%s", keys[k]);
        const char *name = norm_key(key);
        if (env_of(name)) continue;   // the environment wins; the file line stays
        int i = 0;
        while (i < n_entries && strcmp(entries[i].key, name)) i++;
        if (i == n_entries) {   // no value in memory ("key =" in the file): the line still has to go
            if (i == CFG_MAX_KEYS) continue;
            entries[i] = (CfgEntry){strdup(name), NULL, 0, 1};
            __atomic_store_n(&n_entries, i + 1, __ATOMIC_RELEASE);
        } else if (entries[i].value) {
            __atomic_store_n(&entries[i].value, NULL, __ATOMIC_RELEASE);   // the old string stays for readers
            entries[i].dirty = 0;
            entries[i].removed = !session_only(name);   // cfg_save_to deletes the key's lines
            done++;
        } else {
            entries[i].removed = 1;
        }
    }
    if (done) __atomic_add_fetch(&version, 1, __ATOMIC_RELEASE);
    plat_mutex_unlock(&set_lock);
    return done;
}

int cfg_last_save_ok(void) { return __atomic_load_n(&save_ok, __ATOMIC_ACQUIRE); }

void cfg_each_active(void (*cb)(const char *key, const char *value, int from_env, void *ctx), void *ctx) {
    int n = __atomic_load_n(&n_entries, __ATOMIC_ACQUIRE);
    for (int i = 0; i < n; i++) {
        const char *v = __atomic_load_n(&entries[i].value, __ATOMIC_ACQUIRE);
        if (v) cb(entries[i].key, v, 0, ctx);
    }
    for (size_t i = 0; i < sizeof known / sizeof *known; i++) {
        const char *e = env_of(known[i]);
        if (e) cb(known[i], e, 1, ctx);
    }
}

const CfgMeta *cfg_meta(const char *key) {
    char k[64];
    snprintf(k, sizeof k, "%s", key);
    const char *name = norm_key(k);
    for (size_t i = 0; i < sizeof metas / sizeof *metas; i++)
        if (!strcmp(metas[i].key, name)) return &metas[i];
    return NULL;
}

const CfgMeta *cfg_meta_at(int i) { return i >= 0 && (size_t)i < sizeof metas / sizeof *metas ? &metas[i] : NULL; }

// A name without a row reads as "0": it was a fatal, and a debug switch read through cfg_bool without a row stopped
// the game for every player who reached it (REKARINA_NOTE_WAIT_LOG at the instrument's first note wait, 2.0.10-rc.16
// and rc.17). tests/cfg_rows_test.py finds such reads before a build.
static const char *value_of(const char *name) {
    const char *e = cfg_get(name);
    if (e && *e) return e;
    const CfgMeta *m = cfg_meta(name);
    if (!m) {
        static volatile int32_t said;
        if (plat_inc32(&said) <= 8) rt_log("cfg: %s has no row in the settings table: read as 0", name);
        return "0";
    }
    return m->def;
}

// cfg_value's answers on each thread, by the name's address and its letters, until a setting changes (cfg_set,
// cfg_reset: version) or the environment does (plat_setenv: env_moves). A read costs two snprintfs, two getenv calls
// (the C runtime's lock and a walk of the environment) and walks of the entries and the settings table: the replay
// thread's reads at every present (vk_dlaa_frame) took 0.4 % of its time in the Market (2.0.12-rc.22 profile). The
// strings it returns are never freed (cfg_set keeps the old one for readers; the table's are constants), and one from
// the environment is read again after any plat_setenv.
typedef struct { char name[56]; const char *val; unsigned ver, env; } CfgMemo;
static __thread CfgMemo memo[32];
static unsigned env_moves;
static void env_moved(void) { __atomic_add_fetch(&env_moves, 1, __ATOMIC_RELEASE); }
__attribute__((constructor)) static void memo_hook(void) { plat_env_hook = env_moved; }

const char *cfg_value(const char *name) {
    size_t n = strlen(name);
    if (n >= sizeof memo[0].name) return value_of(name);
    unsigned ver = __atomic_load_n(&version, __ATOMIC_ACQUIRE) + 1, env = __atomic_load_n(&env_moves, __ATOMIC_ACQUIRE);
    CfgMemo *m = &memo[(uint32_t)(((uintptr_t)name >> 3) * 0x9E3779B1u) >> 27];
    if (m->ver == ver && m->env == env && !memcmp(m->name, name, n + 1)) return m->val;
    const char *v = value_of(name);
    memcpy(m->name, name, n + 1), m->val = v, m->ver = ver, m->env = env;
    return v;
}

// The row's default as a number, for a set value that does not parse.
static double default_number(const char *name) {
    const CfgMeta *m = cfg_meta(name);
    return m ? strtod(m->def, NULL) : 0.0;
}

double cfg_double(const char *name) {
    const char *v = cfg_value(name);
    char *end;
    double d = strtod(v, &end);
    return end == v || *end || d != d ? default_number(name) : d;
}

int cfg_int(const char *name) {
    const char *v = cfg_value(name);
    char *end;
    long l = strtol(v, &end, 10);
    return end == v || *end ? (int)default_number(name) : (int)l;
}

int cfg_bool(const char *name) { return strcmp(cfg_value(name), "0") != 0; }

// ---- cfg_save: the file as lines, each with its line ending
typedef struct { const char *s; size_t n; } Line;   // n includes the '\n' (and '\r') when present

static int line_count(const char *p, size_t size) {
    int n = 0;
    for (size_t i = 0; i < size; i++) n += p[i] == '\n';
    return n + 1;
}

// The line's text without its ending, BOM and surrounding blanks, into out.
static void line_text(const Line *l, int first, char *out, size_t cap) {
    size_t n = l->n;
    const char *s = l->s;
    if (first && n >= 3 && !memcmp(s, "\xEF\xBB\xBF", 3)) s += 3, n -= 3;
    while (n && (s[n - 1] == '\n' || s[n - 1] == '\r')) n--;
    if (n >= cap) n = cap - 1;
    memcpy(out, s, n);
    out[n] = 0;
    char *t = trim(out);
    memmove(out, t, strlen(t) + 1);
}

// The key of a "key = value" line (comment = 0) or of a commented "# key = value" line (comment = 1), normalised,
// into key; 0 when the line is not one.
static int line_key(const char *text, int comment, char *key, size_t cap) {
    if (comment) {
        if (*text != '#' && *text != ';') return 0;
        text++;
        while (*text == ' ' || *text == '\t') text++;
    }
    if (!*text || *text == '#' || *text == ';' || *text == '[') return 0;
    const char *eq = strchr(text, '=');
    if (!eq) return 0;
    size_t n = (size_t)(eq - text);
    while (n && (text[n - 1] == ' ' || text[n - 1] == '\t')) n--;
    if (!n || n >= cap) return 0;
    for (size_t i = 0; i < n; i++)
        if (!isalnum((unsigned char)text[i]) && text[i] != '_') return 0;
    char tmp[128];
    memcpy(tmp, text, n);
    tmp[n] = 0;
    snprintf(key, cap, "%s", norm_key(tmp));
    return 1;
}

// The section name of a "[name]" line, lower-case, into out; 0 when the line is not one.
static int line_section(const char *text, char *out, size_t cap) {
    if (*text != '[') return 0;
    const char *e = strchr(text, ']');
    if (!e) return 0;
    char tmp[128];
    size_t n = (size_t)(e - text - 1);
    if (n >= sizeof tmp) n = sizeof tmp - 1;
    memcpy(tmp, text + 1, n);
    tmp[n] = 0;
    snprintf(out, cap, "%s", trim(tmp));
    for (char *p = out; *p; p++) *p = (char)tolower((unsigned char)*p);
    return 1;
}

typedef struct { char *buf; size_t n, cap; } Out;
static void put(Out *o, const char *s, size_t n) {
    if (o->n + n + 1 > o->cap) {
        o->cap = (o->n + n + 1) * 2;
        o->buf = realloc(o->buf, o->cap);
        if (!o->buf) rt_fatal("cfg: out of memory writing " RT_INI_FILE);
    }
    memcpy(o->buf + o->n, s, n);
    o->n += n;
}
static void puts_(Out *o, const char *s) { put(o, s, strlen(s)); }

static const char *section_of(const char *key) {
    for (size_t i = 0; i < sizeof sections / sizeof *sections; i++)
        if (!strcmp(sections[i].key, key)) return sections[i].section;
    if (!strncmp(key, "CHEAT_", 6)) return "cheats";   // cheats.c: one key per cheat of the cheat file
    return NULL;
}

// "key = value" + eol for entry e (key lower-case)
static void put_entry(Out *o, const CfgEntry *e, const char *eol) {
    char k[64];
    snprintf(k, sizeof k, "%s", e->key);
    for (char *p = k; *p; p++) *p = (char)tolower((unsigned char)*p);
    puts_(o, k);
    puts_(o, " = ");
    puts_(o, e->value);
    puts_(o, eol);
}

static int unsaved(void) {
    int any = 0;
    for (int i = 0; i < n_entries; i++) any |= entries[i].dirty | entries[i].removed;
    return any;
}

// The file is read before set_lock is taken and written after it is let go, so that a cfg_set of the game's or the
// window's thread never waits for the drive (or for the virus scanner that looks at the new file).
int cfg_save_to(const char *path) {
    plat_mutex_lock(&save_lock);
    plat_mutex_lock(&set_lock);
    int any = unsaved();
    plat_mutex_unlock(&set_lock);
    if (!any) {
        __atomic_store_n(&save_ok, 1, __ATOMIC_RELEASE);
        plat_mutex_unlock(&save_lock);
        return 1;
    }
    uint64_t size = 0;
    uint8_t *data = plat_file_read(path, &size);
    if (!data && plat_file_exists(path) && plat_file_size(path) != 0) {
        // the file is there but unreadable (locked, transient error): rebuilding it from nothing would lose its lines
        rt_log("cfg: cannot read %s, nothing written", path);
        __atomic_store_n(&save_ok, 0, __ATOMIC_RELEASE);
        plat_mutex_unlock(&save_lock);
        return 0;
    }
    plat_mutex_lock(&set_lock);
    int n = n_entries;
    const char *text = data ? (const char *)data : "";
    int nl = data ? line_count(text, size) : 0;
    Line *lines = calloc((size_t)nl + 1, sizeof *lines);
    // after[i]: entries to write after line i (-1 = none); replace[i]: the entry whose value line i now carries
    int *replace = malloc(sizeof(int) * ((size_t)nl + 1)), *after_key = malloc(sizeof(int) * (size_t)(n + 1));
    char *drop = calloc((size_t)nl + 1, 1);   // lines of a reset key
    char *was = calloc((size_t)n + 1, 1);     // what this save takes of each entry: 1 its value, 2 its removal
    if (!lines || !replace || !after_key || !drop || !was) rt_fatal("cfg: out of memory writing " RT_INI_FILE);
    for (int i = 0, at = 0; i < nl; i++) {
        size_t start = (size_t)at;
        while ((uint64_t)at < size && text[at] != '\n') at++;
        if ((uint64_t)at < size) at++;
        lines[i] = (Line){text + start, (size_t)at - start};
        replace[i] = -1;
    }
    if (nl && !lines[nl - 1].n) nl--;   // the text ended with a newline: no last empty line
    const char *eol = data && strstr(text, "\r\n") ? "\r\n" : "\n";
    char t[1024], k[128], sec[128];
    for (int e = 0; e < n; e++) {
        after_key[e] = -2;   // -2 clean, -1 append in a new section at the end, >= 0 insert after that line
        if (entries[e].removed)
            for (int i = 0; i < nl; i++) {
                line_text(&lines[i], i == 0, t, sizeof t);
                if (line_key(t, 0, k, sizeof k) && !strcmp(k, entries[e].key)) drop[i] = 1;
            }
        if (!entries[e].dirty) continue;
        int last = -1;
        for (int i = 0; i < nl; i++) {
            line_text(&lines[i], i == 0, t, sizeof t);
            if (line_key(t, 0, k, sizeof k) && !strcmp(k, entries[e].key)) last = i;
        }
        if (last >= 0) {
            replace[last] = e;
            continue;
        }
        const char *want = section_of(entries[e].key);
        int in = 0, example = -1, tail = -1;
        for (int i = 0; i < nl && want; i++) {
            line_text(&lines[i], i == 0, t, sizeof t);
            if (line_section(t, sec, sizeof sec)) {
                in = !strcmp(sec, want);
                if (in) tail = i;
                continue;
            }
            if (!in) continue;
            if (*t) tail = i;
            if (line_key(t, 1, k, sizeof k) && !strcmp(k, entries[e].key)) example = i;
        }
        after_key[e] = example >= 0 ? example : tail;
    }
    Out o = {0};
    for (int i = 0; i < nl; i++) {
        if (drop[i]) {
            // the line leaves the file; keys inserted after it still need a line ending before them
        } else if (replace[i] >= 0) {
            // keep the line's indentation and key spelling, put the new value after " = "
            const char *s = lines[i].s;
            size_t len = lines[i].n;
            if (i == 0 && len >= 3 && !memcmp(s, "\xEF\xBB\xBF", 3)) put(&o, s, 3), s += 3, len -= 3;
            const char *eq = memchr(s, '=', len);
            size_t kn = (size_t)(eq - s);
            while (kn && (s[kn - 1] == ' ' || s[kn - 1] == '\t')) kn--;
            put(&o, s, kn);
            puts_(&o, " = ");
            puts_(&o, entries[replace[i]].value);
            int had_eol = len && s[len - 1] == '\n';
            if (had_eol) puts_(&o, eol);
        } else {
            put(&o, lines[i].s, lines[i].n);
        }
        for (int e = 0; e < n; e++)
            if (after_key[e] == i) {
                if (o.n && o.buf[o.n - 1] != '\n') puts_(&o, eol);
                put_entry(&o, &entries[e], eol);
            }
    }
    // keys whose section the file lacks: one new section each, at the end
    for (int e = 0; e < n; e++) {
        if (after_key[e] != -1) continue;
        const char *want = section_of(entries[e].key);
        if (o.n && o.buf[o.n - 1] != '\n') puts_(&o, eol);
        if (want) {
            if (o.n) puts_(&o, eol);
            puts_(&o, "[");
            puts_(&o, want);
            puts_(&o, "]");
            puts_(&o, eol);
        }
        put_entry(&o, &entries[e], eol);
        // the following keys of the same new section go right after this one
        for (int f = e + 1; f < n && want; f++)
            if (after_key[f] == -1 && section_of(entries[f].key) && !strcmp(section_of(entries[f].key), want)) {
                put_entry(&o, &entries[f], eol);
                after_key[f] = -3;
            }
    }
    for (int e = 0; e < n; e++) {
        was[e] = (char)(entries[e].dirty ? 1 : entries[e].removed ? 2 : 0);
        entries[e].dirty = entries[e].removed = 0;
    }
    plat_mutex_unlock(&set_lock);
    int ok = plat_file_write_atomic(path, o.buf ? o.buf : "", o.n);
    if (!ok) {
        rt_log("cfg: cannot write %s", path);
        plat_mutex_lock(&set_lock);   // the next save takes them again; what was set or reset meanwhile stands
        for (int e = 0; e < n; e++)
            if (was[e] && !entries[e].dirty && !entries[e].removed) {
                if (entries[e].value) entries[e].dirty = 1;
                else entries[e].removed = 1;
            }
        plat_mutex_unlock(&set_lock);
    }
    __atomic_store_n(&save_ok, ok ? 1 : 0, __ATOMIC_RELEASE);
    free(was);
    free(o.buf);
    free(drop);
    free(after_key);
    free(replace);
    free(lines);
    free(data);
    plat_mutex_unlock(&save_lock);
    return ok;
}

static char ini_path[1024];

static int find_ini(void) {
    if (ini_path[0]) return 1;
    char path[1024];
    // DEBUG-INIFILE: REKARINA_INI_FILE=<path>: a test run's own settings file. What the environment sets cannot be
    // changed in the running game, so a run that changes a setting starts from a file.
    const char *own = getenv(PREFIX "INI_FILE");
    if (own && *own && strlen(own) < sizeof ini_path) {
        strcpy(ini_path, own);
        return 1;
    }
    if (!plat_exe_path(path, sizeof path)) return 0;
    char *cut = plat_last_sep(path);
    if (!cut) cut = strrchr(path, '/');
    if (!cut || cut + 1 + sizeof RT_INI_FILE >= path + sizeof path) return 0;
    strcpy(cut + 1, RT_INI_FILE);
#ifdef RT_OLD_FILE_STEM
    // A folder made before the file got its name: the player's settings move over, once. (A file that cannot be
    // renamed is read where it is.)
    if (!plat_file_exists(path)) {
        char old[1024];
        snprintf(old, sizeof old, "%.*s" RT_OLD_FILE_STEM ".ini", (int)(cut + 1 - path), path);
        if (plat_file_exists(old)) {
            if (plat_file_replace(old, path)) rt_log("cfg: %s renamed to " RT_INI_FILE, old);
            else snprintf(path, sizeof path, "%s", old);
        }
    }
#endif
    snprintf(ini_path, sizeof ini_path, "%s", path);
    return 1;
}

int cfg_save(void) {
    // REKARINA_INI_READONLY=1 (test runs from a shared build folder): changes made in the run stay in it; the file beside
    // the exe, which every other run reads, is not written.
    if (cfg_from_env(PREFIX "INI_READONLY") && cfg_bool(PREFIX "INI_READONLY")) {
        static int said;
        if (!said++) rt_log("cfg: REKARINA_INI_READONLY: " RT_INI_FILE " is not written in this run");
        __atomic_store_n(&save_ok, 1, __ATOMIC_RELEASE);
        return 1;
    }
    if (find_ini()) return cfg_save_to(ini_path);
    __atomic_store_n(&save_ok, 0, __ATOMIC_RELEASE);
    return 0;
}

// ---- the same save on a thread of its own, for the frame's and the window's threads: the file is read, written beside
// the old one and put in its place, which takes 10 to 100 ms on a slow drive or under a virus scanner. The thread ends
// when nothing more was asked for. cfg_save (the window closing, a restart) waits for it at save_lock.
static PlatMutex soon_lock = PLAT_MUTEX_INIT;
static int soon_want, soon_alive;

static void soon_main(void *arg) {
    (void)arg;
    for (;;) {
        plat_mutex_lock(&soon_lock);
        int go = soon_want;
        soon_want = 0;
        if (!go) soon_alive = 0;
        plat_mutex_unlock(&soon_lock);
        if (!go) return;
        cfg_save();
    }
}

void cfg_save_soon(void) {
    plat_mutex_lock(&soon_lock);
    soon_want = 1;
    int start = !soon_alive;
    soon_alive = 1;
    plat_mutex_unlock(&soon_lock);
    if (!start) return;
    PlatThread *t = plat_thread_new(soon_main, NULL, "settings file");
    if (t) plat_thread_detach(t);
    else soon_main(NULL);   // no thread: here
}

void cfg_save_settle(void) {
    plat_mutex_lock(&soon_lock);
    int busy = soon_alive;
    plat_mutex_unlock(&soon_lock);
    if (busy) cfg_save();   // waits at save_lock for the write under way, or makes it itself
}

static void load_ini(void) {
    if (!find_ini()) return;
    if (!cfg_load(ini_path)) {
        rt_log("cfg: no settings file at %s", ini_path);
        return;
    }
    rt_log("cfg: read %s: %d keys", ini_path, n_entries);
    for (int i = 0; i < n_entries; i++)
        if (env_of(entries[i].key))
            rt_log("cfg: " PREFIX "%s (or " OLD_PREFIX "%s) is set in the environment and overrides " RT_INI_FILE,
                   entries[i].key, entries[i].key);
}

void cfg_init(void) {
    load_ini();
    // Frame generation takes DLSS / DLAA's depth and motion vectors (vk_dlaa.c): asked for from the base mode (a
    // rekarina.ini line, the setup), it switches dlaa on in the settings themselves, so every part that reads dlaa
    // (the scene's size, the upscaling pass, the motion vectors) agrees. dlaa set to 0 in the environment wins: the
    // frame generation then logs that it is off.
    const char *fg = cfg_get(PREFIX "FRAMEGEN");
    if (fg && *fg && strcmp(fg, "off") && !cfg_bool(PREFIX "DLAA") && !cfg_from_env(PREFIX "DLAA")) {
        cfg_set(PREFIX "DLAA", "1");
        rt_log("cfg: framegen = %s turns dlaa on: frame generation takes its depth and motion vectors", fg);
    }
    if (profile_of())
        rt_log("cfg: device profile %s: defaults for the keys " RT_INI_FILE " does not set (REKARINA_DEVICE_PROFILE=desktop "
               "turns it off)", profile_of() == 1 ? profile_light ? "deck, a PC's light set" : "Steam Deck" : profile_of() == 2 ? "handheld" : "handheld with SteamOS");
}
