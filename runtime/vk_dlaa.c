// DLAA: NVIDIA DLSS at the scene's own size (REKARINA_DLAA, rekarina.ini dlaa). NGX is loaded at run time from the driver's
// NGX core: on Windows _nvngx.dll, found through HKLM\SOFTWARE\NVIDIA Corporation\Global\NGXCore; on Linux
// libnvidia-ngx.so.1, which the NVIDIA driver installs on the library path. NGX loads the DLSS model from the folder of
// the executable: nvngx_dlss.dll on Windows, libnvidia-ngx-dlss.so.<version> on Linux. No NVIDIA SDK code or header is
// compiled in: the few NGX types used are declared here from the SDK's documented ABI.
//
// The core's parameter object is a C++ class whose virtual functions are called through its vtable: the Set overloads
// in slots 0-7 and the Get overloads in 8-15. MSVC (the Windows core) lays out each group of overloads in reverse
// declaration order, the Itanium C++ ABI (the Linux core, built with GCC) in declaration order. vtable_ok checks the
// layout with a set-then-get round trip before anything relies on it.
//
// Where DLAA runs in the frame, the jitter and the motion vectors: see the sections below.
#ifdef _WIN32
#define COBJMACROS
#include <windows.h>
#include <dxgi.h>
#include <immintrin.h>
#endif
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <wchar.h>
#ifndef _WIN32
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "cfg.h"
#include "gfx.h"
#include "host.h"
#include "hw_policy.h"
#include "nvn_api.h"
#include "platform/platform.h"
#include "vk.h"
#include "vk_dlaa.h"
#include "vk_exec.h"
#include "vk_dlssg.h"
#include "vk_fg.h"
#include "vk_ffx.h"
#include "vk_fgq.h"
#include "vk_fsr3own.h"
#include "vk_xess.h"

// Native HDR output is not in this port: the scene always goes through the game's own tonemap.
static int vk_hdr_native(void) { return 0; }
static int vk_hdr_native_picture(VkFormat f) { (void)f; return 0; }
#include "vk_rec.h"
#ifdef GAME_NS2
#include "ov.h"
#endif
#include "tex.h"
#include "dlaa_mv_spv.h"

typedef int NgxResult;   // NVSDK_NGX_Result: 1 success, 0xBAD00000 | n failures
#define NGX_OK(r) (((unsigned)(r) & 0xFFF00000u) != 0xBAD00000u)
#define NGX_VERSION_API 0x15
#define NGX_FEATURE_SUPERSAMPLING 1
#define NGX_PERFQ_DLAA 5   // NVSDK_NGX_PerfQuality_Value: 0 performance, 1 balanced, 2 quality, 3 ultra performance
typedef struct NgxParam NgxParam;
typedef struct NgxHandle NgxHandle;
typedef struct { void *slot[17]; } NgxParamVtbl;
struct NgxParam { const NgxParamVtbl *vt; };
typedef struct {   // NVSDK_NGX_ImageViewInfo_VK
    VkImageView view;
    VkImage image;
    VkImageSubresourceRange range;
    VkFormat format;
    unsigned width, height;
} NgxImageView;
typedef struct {   // NVSDK_NGX_Resource_VK
    union { NgxImageView img; struct { VkBuffer buffer; unsigned bytes; } buf; } r;
    int type;      // 0 image view, 1 buffer
    _Bool rw;
} NgxResourceVK;

typedef NgxResult (*PFN_Init)(unsigned long long app, const wchar_t *path, VkInstance, VkPhysicalDevice, VkDevice,
                              PFN_vkGetInstanceProcAddr, PFN_vkGetDeviceProcAddr, int version, const void *info);
typedef NgxResult (*PFN_ReqExt)(unsigned *ni, const char ***ie, unsigned *nd, const char ***de);
typedef NgxResult (*PFN_Params)(NgxParam **);
typedef NgxResult (*PFN_DestroyParams)(NgxParam *);
typedef NgxResult (*PFN_Create)(VkCommandBuffer, int feature, NgxParam *, NgxHandle **);
typedef NgxResult (*PFN_Evaluate)(VkCommandBuffer, const NgxHandle *, const NgxParam *, void *callback);
typedef NgxResult (*PFN_Release)(NgxHandle *);

static struct {
    void *core;   // the NGX core library (an HMODULE on Windows)
    PFN_Init init;
    PFN_ReqExt req_ext;
    PFN_Params caps, alloc_params;
    PFN_DestroyParams destroy_params;
    PFN_Create create;
    PFN_Evaluate evaluate;
    PFN_Release release;
    // NVSDK_NGX_VULKAN_GetFeatureInstanceExtensionRequirements / ...DeviceExtensionRequirements: the extensions DLSS Frame
    // Generation through NGX asks for (vk_ngxfg_wanted); NULL where the core lacks them
    void *feat_inst_req, *feat_dev_req;
    NgxParam *capsp;   // GetCapabilityParameters' map (dlss_init)
    int tried, loaded;
    int available;   // an upscaler runs or can (up_commit)
    int dlss;        // NGX is up and DLSS runs here (dlss_up)
    int exts;        // the device was made with what NGX asks for (vk_dlaa_device_exts)
    int wanted;   // -1 not read yet
} N = {.wanted = -1};

// DLSS Frame Generation through NGX (vk_ngxfg_*, at the end of this file)
static struct {
    int max;            // generated frames per rendered one NGX allows (MultiFrameCountMax, at most 3), 0: none
    NgxHandle *feat;
    NgxParam *p;
    uint32_t w, h;      // the picture the feature was made for
    VkFormat fmt;
    int failed, reset;
    uint64_t evals;
} FG;

typedef void (*SetI)(NgxParam *, const char *, int);
typedef void (*SetU)(NgxParam *, const char *, unsigned);
typedef void (*SetF)(NgxParam *, const char *, float);
typedef void (*SetP)(NgxParam *, const char *, void *);
typedef NgxResult (*GetI)(const NgxParam *, const char *, int *);
typedef NgxResult (*GetU)(const NgxParam *, const char *, unsigned *);
typedef NgxResult (*GetF)(const NgxParam *, const char *, float *);
typedef NgxResult (*GetP)(const NgxParam *, const char *, void **);
// The SDK declares Set(u64), Set(float), Set(double), Set(u32), Set(int), Set(ID3D11Resource *), Set(ID3D12Resource *),
// Set(void *), then the Get overloads in the same order, then Reset.
#ifdef _WIN32
enum { S_P = 0, S_D12, S_D11, S_I, S_U32, S_D, S_F, S_U64, G_P, G_D12, G_D11, G_I, G_U32, G_D, G_F, G_U64 };
#else
enum { S_U64 = 0, S_F, S_D, S_U32, S_I, S_D11, S_D12, S_P, G_U64, G_F, G_D, G_U32, G_I, G_D11, G_D12, G_P };
#endif
static void p_seti(NgxParam *p, const char *n, int v) { ((SetI)p->vt->slot[S_I])(p, n, v); }
static void p_setu(NgxParam *p, const char *n, unsigned v) { ((SetU)p->vt->slot[S_U32])(p, n, v); }
static void p_setf(NgxParam *p, const char *n, float v) { ((SetF)p->vt->slot[S_F])(p, n, v); }
static void p_setp(NgxParam *p, const char *n, void *v) { ((SetP)p->vt->slot[S_P])(p, n, v); }
static int p_geti(const NgxParam *p, const char *n, int *v) { return NGX_OK(((GetI)p->vt->slot[G_I])(p, n, v)); }
static int p_getu(const NgxParam *p, const char *n, unsigned *v) { return NGX_OK(((GetU)p->vt->slot[G_U32])(p, n, v)); }
static int p_getf(const NgxParam *p, const char *n, float *v) { return NGX_OK(((GetF)p->vt->slot[G_F])(p, n, v)); }
static int p_getp(const NgxParam *p, const char *n, void **v) { return NGX_OK(((GetP)p->vt->slot[G_P])(p, n, v)); }

#ifdef _WIN32
#define DLSS_MODEL "nvngx_dlss.dll"
#define DLSSG_MODEL "nvngx_dlssg.dll"
#else
#define DLSS_MODEL "libnvidia-ngx-dlss.so.<version>"
#define DLSSG_MODEL "libnvidia-ngx-dlssg.so.<version>"
#endif

// NGX is brought up only when dlaa is on at start: its device extensions can only be asked for at device creation, and
// loading the driver's NGX core on every NVIDIA machine would cost start time and change the device with DLAA off. So
// dlaa applies after a restart; switched off, nothing else of DLAA runs.
// Frame generation (vk_dlssg.c, vk_fg.cpp) takes the temporal upscaler's depth and motion vectors: asked for, it has
// switched dlaa on in the settings at start (cfg.c cfg_init). FSR 1 has no motion vectors: FSR 3.1 takes its place then.
static int fg_asked(void) {
    const char *v = cfg_value("REKARINA_FRAMEGEN");
    return v && *v && strcmp(v, "off");
}

// The largest dedicated video memory of the machine's adapters in MiB, from DXGI (read before any Vulkan call: frame
// generation asks vk_dlaa_wanted before the instance); 0 unknown, and on other systems
static uint64_t dxgi_vram_mib(void) {
#ifdef _WIN32
    static int64_t mib = -1;
    if (mib >= 0) return (uint64_t)mib;
    mib = 0;
    HMODULE d = LoadLibraryW(L"dxgi.dll");
    typedef HRESULT(WINAPI * PFN_create)(REFIID, void **);
    PFN_create create = d ? (PFN_create)(void *)GetProcAddress(d, "CreateDXGIFactory1") : NULL;
    static const GUID iid_factory1 = {0x770aae78, 0xf26f, 0x4dba, {0xa8, 0x29, 0x25, 0x3c, 0x83, 0xd1, 0xb3, 0x87}};
    IDXGIFactory1 *f = NULL;
    if (create && SUCCEEDED(create(&iid_factory1, (void **)&f)) && f) {
        IDXGIAdapter1 *a = NULL;
        for (UINT i = 0; i < 16 && IDXGIFactory1_EnumAdapters1(f, i, &a) == S_OK && a; i++) {
            DXGI_ADAPTER_DESC1 desc;
            if (SUCCEEDED(IDXGIAdapter1_GetDesc1(a, &desc)) && !(desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE) &&
                (int64_t)(desc.DedicatedVideoMemory >> 20) > mib)
                mib = (int64_t)(desc.DedicatedVideoMemory >> 20);
            IDXGIAdapter1_Release(a);
            a = NULL;
        }
        IDXGIFactory1_Release(f);
    }
    return (uint64_t)mib;
#else
    return 0;
#endif
}

// REKARINA_DLAA_PREP (dlaa_prep in rekarina.ini: auto, 0 or 1): the upscaler is made ready at start though dlaa is off
// (its library loaded), so the menu turns it on in the running game, and frame generation with it: the state of a run
// started with dlaa on and switched off in the menu, which vk_dlaa_frame (D.on) and vk_mvprev_frame follow already.
// Measured on an RTX 5070 at 1440p (two ABBA quartets of the five-place benchmark, 2026-12-16): 125.2 against 126.0 fps,
// inside the run-to-run spread, and about 210 MiB more video memory outside VMA (NGX).
// OoT's auto leaves it out: the upscaler comes up in the running game on any card, on a thread of its own, when the menu
// turns it on or takes another one (up_live), and only NGX's device extensions are asked for at start (ngx_prep).
// With DLSS Frame Generation loaded at start (REKARINA_DLSSG_PRELOAD) it is made ready with it. 0: nothing of it at
// start, and the switch applies at the next one. TotK's auto: on with 7.5 GiB of dedicated video memory or more on
// Windows; off on smaller cards, integrated GPUs and other systems, where the memory is short.
#define PREP_MIN_VRAM_MIB 7680
int vk_dlaa_wanted(void) {
    static int wanted = -1;
    if (wanted < 0) {
        wanted = cfg_bool("REKARINA_DLAA");
        const char *pv = cfg_get("REKARINA_DLAA_PREP");
        int asked = pv && *pv && strcmp(pv, "auto");
#ifdef GAME_OOT
        if (!wanted && !asked && rt_knob("DLSSG_PRELOAD", "0")) {
            wanted = 1;
            rt_log("dlaa: the upscaler made ready though it is off: DLSS Frame Generation is loaded at start");
        }
        uint64_t vram = 0;
#else
        uint64_t vram = asked ? 0 : dxgi_vram_mib();
#endif
        if (!wanted && (asked ? rt_knob("DLAA_PREP", "0") : vram >= PREP_MIN_VRAM_MIB)) {
            wanted = 1;
            if (asked)
                rt_log("dlaa: the upscaler made ready though it is off (REKARINA_DLAA_PREP): the menu turns it on in the "
                       "running game");
            else
                rt_log("dlaa: the upscaler made ready though it is off (%llu MiB of video memory; dlaa_prep = 0 leaves "
                       "it out): the menu turns it on in the running game", (unsigned long long)vram);
        }
    }
    return wanted;
}

// The temporal upscaler behind dlaa (REKARINA_TAA; OoT follows the setting in the running game, up_live): NVIDIA DLSS through
// NGX, or AMD FSR 3.1 through amd_fidelityfx_vk.dll (vk_ffx.cpp), which takes the same inputs and needs no device
// extensions. The DLSS mode setting (REKARINA_DLSS) is the render scale for both. taa unset (the table has no fixed
// default: it is the device's own), dlss and any other value take DLSS where it runs and AMD FSR in its place on every
// other card (vk_dlaa_init); the menu names that one (vk_dlaa_dlss_offered).
enum { UP_NONE = -1, UP_DLSS, UP_FSR3, UP_XESS, UP_FSR1 };
static int up_asked(void) {   // the upscaler the settings ask for now
    const char *v = cfg_value("REKARINA_TAA");
    if (!strcmp(v, "fsr3")) return UP_FSR3;
    if (!strcmp(v, "xess")) return UP_XESS;
    if (strcmp(v, "fsr1")) return UP_DLSS;
    return fg_asked() ? UP_FSR3 : UP_FSR1;   // frame generation needs motion vectors, which FSR 1 has not
}
static int fsr3_on = -1;   // REKARINA_TAA = fsr3, or DLSS cannot run on this card (up_commit)
// FSR 3.1 as the runtime's own passes (vk_fsr3own.c) in place of AMD's library: where no library runs (Linux without the
// Linux FSR 4 one, a Windows folder without AMD's DLL), on a Windows card of 4.5 GiB or less (fsr3_own_small), or
// REKARINA_FSR3_OWN=1
static int own3;
static int fsr3(void) {
    if (fsr3_on < 0) {
        fsr3_on = up_asked() == UP_FSR3;
        if (fsr3_on && !strcmp(cfg_value("REKARINA_TAA"), "fsr1"))
            rt_log("dlaa: AMD FSR (temporal) in place of FSR 1 for frame generation, which needs motion vectors");
    }
    return fsr3_on;
}
// REKARINA_TAA = fsr1: AMD FSR 1, spatial (vk_fsr.c vk_fsr_scene), at the same point of the frame and at the same DLSS mode
// sizes, from the light target alone: no motion vectors, no jitter, no library. For cards where a temporal upscaler
// costs too much (a Radeon RX 6000, a handheld); at the dlaa mode (the scene at the picture's size) it does nothing.
static int fsr1_on = -1;
static int fsr1(void) {
    if (fsr1_on < 0) fsr1_on = up_asked() == UP_FSR1;
    return fsr1_on;
}
// REKARINA_TAA = xess: Intel XeSS (vk_xess.c) with DLSS's inputs, where Intel's library lies beside the game and the device
// was made with what it needs (xess_prep); AMD FSR takes its place elsewhere (up_bring). It has no sharpening of its own, so
// its picture is sharpened as DLSS's is (sharpen_out, vk_dlaa_sharpens).
static int xess_on = -1;
static int xess(void) {
    if (xess_on < 0) xess_on = up_asked() == UP_XESS;
    return xess_on;
}
static int dlss(void) { return !fsr3() && !xess() && !fsr1(); }
int vk_dlaa_xess(void) { return (vk_dlaa_wanted() || vk_dlaa_available()) && xess(); }
int vk_dlaa_fsr1(void) { return (vk_dlaa_wanted() || vk_dlaa_available()) && fsr1(); }
int vk_dlaa_fsr3(void) { return (vk_dlaa_wanted() || vk_dlaa_available()) && fsr3(); }

// Whether NGX's instance and device extensions are asked for at start, which nothing can add to a device later: when DLSS
// is the upscaler of this start and, in OoT, wherever its model file is beside the game, so the menu can turn DLSS on in
// the running game (up_live; REKARINA_DLAA_PREP=0 leaves them out). Only the driver's NGX core is loaded for that.
static int ngx_prep(void) {
    if (vk_dlaa_wanted() && dlss()) return 1;
#ifdef GAME_OOT
    static int on = -1;
    if (on < 0) {
        const char *pv = cfg_get("REKARINA_DLAA_PREP");
        on = !(pv && !strcmp(pv, "0")) && res_dlss_model_present();
    }
    return on;
#else
    return 0;
#endif
}

// The same for what Intel XeSS needs of the instance and the device (vk_xess.c): where it is the upscaler of this start and,
// in OoT, wherever its library is beside the game.
int vk_dlaa_xess_prep(void) {
    if (vk_dlaa_wanted() && xess()) return 1;
#ifdef GAME_OOT
    const char *pv = cfg_get("REKARINA_DLAA_PREP");
    return !(pv && !strcmp(pv, "0")) && vk_xess_offered();
#else
    return 0;
#endif
}

#ifdef _WIN32
// Where the NGX core is when the driver's NGXCore entry misses it. A player's RTX 3060 Ti (driver 630.20) had the entry
// pointing at a DriverStore folder without _nvngx.dll (an entry an earlier driver left, or a driver that keeps the file
// elsewhere) and lost DLSS. The fallbacks: the folder of the NVIDIA driver Windows has active (the display adapters'
// class key names each adapter's Vulkan driver manifest, VulkanDriverName, which sits in that driver's DriverStore
// folder), then the newest NVIDIA folder in the DriverStore that holds the core. In each folder the core may be at the
// top or one folder down.
static int core_at(const char *dir, char *path, size_t cap) {
    snprintf(path, cap, "%s\\_nvngx.dll", dir);
    return GetFileAttributesA(path) != INVALID_FILE_ATTRIBUTES;
}
static int core_in(const char *dir, char *path, size_t cap) {
    if (core_at(dir, path, cap)) return 1;
    char pat[MAX_PATH + 8], sub[2 * MAX_PATH + 8];
    snprintf(pat, sizeof pat, "%s\\*", dir);
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(pat, &fd);
    if (h == INVALID_HANDLE_VALUE) return 0;
    int ok = 0;
    do {
        if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) || fd.cFileName[0] == '.') continue;
        snprintf(sub, sizeof sub, "%s\\%s", dir, fd.cFileName);
        ok = core_at(sub, path, cap);
    } while (!ok && FindNextFileA(h, &fd));
    FindClose(h);
    return ok;
}
static int core_from_adapter(char *path, size_t cap) {
    for (int i = 0; i < 32; i++) {
        char key[128], prov[96] = {0}, vk[2 * MAX_PATH] = {0};
        snprintf(key, sizeof key, "SYSTEM\\CurrentControlSet\\Control\\Class\\{4d36e968-e325-11ce-bfc1-08002be10318}\\%04d", i);
        DWORD n = sizeof prov;
        if (RegGetValueA(HKEY_LOCAL_MACHINE, key, "ProviderName", RRF_RT_REG_SZ, NULL, prov, &n) != ERROR_SUCCESS ||
            !strstr(prov, "NVIDIA"))
            continue;
        n = sizeof vk - 2;
        if (RegGetValueA(HKEY_LOCAL_MACHINE, key, "VulkanDriverName", RRF_RT_REG_SZ | RRF_RT_REG_MULTI_SZ, NULL, vk, &n) !=
            ERROR_SUCCESS)
            continue;
        char *cut = strrchr(vk, '\\');   // the manifest's folder (a multi-string's first entry)
        if (!cut) continue;
        *cut = 0;
        if (core_in(vk, path, cap)) return 1;
    }
    return 0;
}
static int core_from_store(char *path, size_t cap) {
    char sys[MAX_PATH], pat[MAX_PATH + 48], dir[2 * MAX_PATH], got[2 * MAX_PATH + 16];
    UINT k = GetSystemDirectoryA(sys, sizeof sys);
    if (!k || k >= sizeof sys) return 0;
    snprintf(pat, sizeof pat, "%s\\DriverStore\\FileRepository\\nv*", sys);
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(pat, &fd);
    if (h == INVALID_HANDLE_VALUE) return 0;
    FILETIME best = {0};
    int ok = 0;
    do {
        if (!(fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) || CompareFileTime(&fd.ftCreationTime, &best) <= 0) continue;
        snprintf(dir, sizeof dir, "%s\\DriverStore\\FileRepository\\%s", sys, fd.cFileName);
        if (!core_in(dir, got, sizeof got)) continue;
        best = fd.ftCreationTime, ok = 1;
        snprintf(path, cap, "%s", got);
    } while (FindNextFileA(h, &fd));
    FindClose(h);
    return ok;
}
#endif

static int core_load(void) {
    if (N.tried) return N.loaded;
    N.tried = 1;
#ifdef _WIN32
    char dir[MAX_PATH] = {0}, path[2 * MAX_PATH + 32];
    DWORD n = sizeof dir;
    int reg = RegGetValueA(HKEY_LOCAL_MACHINE, "SOFTWARE\\NVIDIA Corporation\\Global\\NGXCore", "FullPath", RRF_RT_REG_SZ,
                           NULL, dir, &n) == ERROR_SUCCESS;
    if (!reg || !core_at(dir, path, sizeof path)) {
        char was[2 * MAX_PATH + 32];
        snprintf(was, sizeof was, "%s", reg ? path : "nothing (no NGXCore entry)");
        const char *from = NULL;
        if (core_from_adapter(path, sizeof path)) from = "the active NVIDIA driver's folder";
        else if (core_from_store(path, sizeof path)) from = "the newest NVIDIA driver folder that has it";
        if (!from) {
            rt_log("dlaa: the driver's NGXCore entry names %s, and neither the active NVIDIA driver's folder nor any "
                   "NVIDIA DriverStore folder has _nvngx.dll: DLAA off", was);
            return 0;
        }
        rt_log("dlaa: the driver's NGXCore entry names %s, which is not there; the NGX core from %s: %s", was, from, path);
    }
    // The core's own dependencies sit beside it in the driver's DriverStore folder. LoadLibraryA with a full path
    // looks for them in the usual places only, not there, and a player's RTX 3060 Laptop (driver 576.88) got error 126
    // (a module not found) where his other games run DLSS. The DLL's own folder joins the search for its dependencies
    // (LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR with the default folders); a Windows that refuses those flags (error 87) gets
    // the altered search path, which also starts at the DLL's folder.
    N.core = LoadLibraryExA(path, NULL, LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS);
    DWORD err = N.core ? 0 : GetLastError();
    if (!N.core && err == ERROR_INVALID_PARAMETER) {
        N.core = LoadLibraryExA(path, NULL, LOAD_WITH_ALTERED_SEARCH_PATH);
        err = N.core ? 0 : GetLastError();
    }
    if (!N.core) {
        DWORD at = GetFileAttributesA(path);
        rt_log("dlaa: cannot load %s (error %lu; the file %s): DLAA off", path, err,
               at == INVALID_FILE_ATTRIBUTES ? "is not there" : "is there (126: a module it needs was not found)");
        return 0;
    }
#define FN(f, name) N.f = (void *)GetProcAddress((HMODULE)N.core, name)
#else
    // The driver's NGX core; the dynamic loader finds it where the driver put it (/usr/lib, /usr/lib/x86_64-linux-gnu).
    const char *path = "libnvidia-ngx.so.1";
    N.core = plat_lib_open(path);
    if (!N.core) {
        rt_log("dlaa: cannot load %s (not an NVIDIA driver, or one without NGX): DLAA off", path);
        return 0;
    }
#define FN(f, name) N.f = plat_lib_sym(N.core, name)
#endif
    FN(init, "NVSDK_NGX_VULKAN_Init_Ext2");
    FN(req_ext, "NVSDK_NGX_VULKAN_RequiredExtensions");
    FN(caps, "NVSDK_NGX_VULKAN_GetCapabilityParameters");
    FN(alloc_params, "NVSDK_NGX_VULKAN_AllocateParameters");
    FN(destroy_params, "NVSDK_NGX_VULKAN_DestroyParameters");
    FN(create, "NVSDK_NGX_VULKAN_CreateFeature");
    FN(evaluate, "NVSDK_NGX_VULKAN_EvaluateFeature");
    FN(release, "NVSDK_NGX_VULKAN_ReleaseFeature");
    FN(feat_inst_req, "NVSDK_NGX_VULKAN_GetFeatureInstanceExtensionRequirements");   // optional (vk_ngxfg_wanted)
    FN(feat_dev_req, "NVSDK_NGX_VULKAN_GetFeatureDeviceExtensionRequirements");
#undef FN
    if (!N.init || !N.req_ext || !N.caps || !N.alloc_params || !N.create || !N.evaluate || !N.release) {
        rt_log("dlaa: the NGX core %s lacks Vulkan entry points: DLAA off", path);
        return 0;
    }
    N.loaded = 1;
    rt_log("dlaa: NGX core %s", path);
    return 1;
}

static int listed(const char *const *list, uint32_t n, const char *s) {
    for (uint32_t i = 0; i < n; i++)
        if (!strcmp(list[i], s)) return 1;
    return 0;
}

// DLSS Frame Generation through NGX itself (vk_ngxfg_*, vk_ngxsc.c): asked for at start (REKARINA_FRAMEGEN =
// dlss, vk_dlssg.c vk_dlssg_wanted: not after a start it stopped, nor on a 4 GB card) where NVIDIA Streamline does not
// run, which is the Linux build; on Windows with REKARINA_DLSSG_NGX=1 in Streamline's place (this path tested on an RTX
// card there). DLSS must be the upscaler: NGX is brought up only for it, and its depth and motion vectors are the inputs.
int vk_ngxfg_wanted(void) {
    static int w = -1;
    if (w < 0) w = vk_dlssg_ngx_path() && vk_dlssg_wanted() && vk_dlaa_wanted() && dlss();
    return w;
}

// NVSDK_NGX_FeatureDiscoveryInfo with an application id (the SDK's struct, 64-bit), for the questions which instance and
// device extensions frame generation wants.
typedef struct {
    int sdk, feature;
    struct { int type; union { struct { const char *id; int engine; const char *ver; } project; unsigned long long app; } v; } ident;
    const wchar_t *path;
    const void *info;
} NgxDiscovery;
typedef NgxResult (*PFN_FeatInstReq)(const NgxDiscovery *, uint32_t *, VkExtensionProperties **);
typedef NgxResult (*PFN_FeatDevReq)(VkInstance, VkPhysicalDevice, const NgxDiscovery *, uint32_t *, VkExtensionProperties **);
#define NGX_FEATURE_FRAME_GENERATION 11   // NVSDK_NGX_Feature_FrameGeneration
#define NGX_APP_ID 231313132ull           // the application id NVIDIA's DLSS samples use for builds without an issued one
static void fg_discovery(NgxDiscovery *d) {
    static const wchar_t here[] = L".";
    memset(d, 0, sizeof *d);
    d->sdk = NGX_VERSION_API, d->feature = NGX_FEATURE_FRAME_GENERATION;
    d->ident.type = 0, d->ident.v.app = NGX_APP_ID;   // NVSDK_NGX_Application_Identifier_Type_Application_Id
    d->path = here;
}
// The names NGX lists are copied: its list may not outlive the call, and the instance and device creation keep the
// pointers.
static char fg_names[16][VK_MAX_EXTENSION_NAME_SIZE];
static int fg_nnames;
static const char *fg_keep(const char *name) {
    for (int i = 0; i < fg_nnames; i++)
        if (!strcmp(fg_names[i], name)) return fg_names[i];
    if (fg_nnames >= 16) return NULL;
    snprintf(fg_names[fg_nnames], sizeof fg_names[0], "%s", name);
    return fg_names[fg_nnames++];
}

void vk_dlaa_instance_exts(const char **ext, uint32_t *n, uint32_t max) {
    if (vk_dlaa_xess_prep()) vk_xess_instance_exts(ext, n, max);
    unsigned ni = 0, nd = 0;
    const char **ie = NULL, **de = NULL;
    if (!ngx_prep() || !core_load() || !NGX_OK(N.req_ext(&ni, &ie, &nd, &de))) return;
    for (unsigned i = 0; i < ni; i++)
        if (!listed(ext, *n, ie[i]) && *n < max) ext[(*n)++] = ie[i];
    if (vk_ngxfg_wanted() && N.feat_inst_req) {   // frame generation's own, where the core names any
        NgxDiscovery d;
        fg_discovery(&d);
        uint32_t k = 0;
        VkExtensionProperties *pr = NULL;
        NgxResult r = ((PFN_FeatInstReq)N.feat_inst_req)(&d, &k, &pr);
        if (!NGX_OK(r)) rt_log("ngxfg: NGX names no instance extensions for frame generation (%08x)", (unsigned)r);
        for (uint32_t i = 0; NGX_OK(r) && pr && i < k; i++) {
            const char *nm = fg_keep(pr[i].extensionName);
            if (nm && !listed(ext, *n, nm) && *n < max) ext[(*n)++] = nm, rt_log("ngxfg: instance extension %s", nm);
        }
    }
}

void vk_dlaa_device_exts(const VkExtensionProperties *have, uint32_t nhave, const char **ext, uint32_t *n,
                         uint32_t max) {
    unsigned ni = 0, nd = 0;
    const char **ie = NULL, **de = NULL;
    if (!ngx_prep() || !core_load() || !NGX_OK(N.req_ext(&ni, &ie, &nd, &de))) return;
    N.exts = 1;
    for (unsigned i = 0; i < nd; i++) {
        int ok = 0;
        for (uint32_t k = 0; k < nhave && !ok; k++) ok = !strcmp(have[k].extensionName, de[i]);
        if (!ok) rt_log("dlaa: the device lacks %s, which NGX asks for", de[i]);
        else if (!listed(ext, *n, de[i]) && *n < max) ext[(*n)++] = de[i];
    }
    // Frame generation's device extensions, where NGX answers this question (a driver may say it does not implement it:
    // NGX's general list above is then all it gets, and the feature is asked for with that).
    const VkCtx *c = vk_ctx();
    if (vk_ngxfg_wanted() && N.feat_dev_req && c && c->instance && c->phys) {
        NgxDiscovery d;
        fg_discovery(&d);
        uint32_t k = 0;
        VkExtensionProperties *pr = NULL;
        NgxResult r = ((PFN_FeatDevReq)N.feat_dev_req)(c->instance, c->phys, &d, &k, &pr);
        if (!NGX_OK(r)) rt_log("ngxfg: NGX names no device extensions for frame generation (%08x)", (unsigned)r);
        for (uint32_t i = 0; NGX_OK(r) && pr && i < k; i++) {
            int ok = 0;
            for (uint32_t j = 0; j < nhave && !ok; j++) ok = !strcmp(have[j].extensionName, pr[i].extensionName);
            const char *nm = ok ? fg_keep(pr[i].extensionName) : NULL;
            if (!ok) rt_log("ngxfg: the device lacks %s, which frame generation asks for", pr[i].extensionName);
            else if (nm && !listed(ext, *n, nm) && *n < max) ext[(*n)++] = nm, rt_log("ngxfg: device extension %s", nm);
        }
    }
}

static int vtable_ok(void) {
    NgxParam *p = NULL;
    if (!NGX_OK(N.alloc_params(&p)) || !p) return 0;
    int i = 0;
    unsigned u = 0;
    float f = 0;
    void *v = NULL;
    p_seti(p, "TotK.Test.I", -12345);
    p_setu(p, "TotK.Test.U", 4000000000u);
    p_setf(p, "TotK.Test.F", 1.25f);
    p_setp(p, "TotK.Test.P", (void *)p);
    int ok = p_geti(p, "TotK.Test.I", &i) && i == -12345 && p_getu(p, "TotK.Test.U", &u) && u == 4000000000u &&
             p_getf(p, "TotK.Test.F", &f) && f == 1.25f && p_getp(p, "TotK.Test.P", &v) && v == (void *)p;
    if (N.destroy_params) N.destroy_params(p);
    if (!ok) rt_log("dlaa: NGX parameter layout check failed (i=%d u=%u f=%g p=%p): DLAA off", i, u, f, v);
    return ok;
}

#ifndef _WIN32
// UTF-8 to UTF-32 wchar_t, without the C library's locale (the runtime never sets one, so mbstowcs would stop at the
// first non-ASCII byte). Returns 0 on malformed input or when out has no room.
static int utf8_to_wide(const char *in, wchar_t *out, size_t cap) {
    const unsigned char *u = (const unsigned char *)in;
    size_t n = 0;
    while (*u) {
        unsigned c = *u++, more = c < 0x80 ? 0 : c >= 0xF0 ? 3 : c >= 0xE0 ? 2 : c >= 0xC0 ? 1 : 4;
        if (more == 4) return 0;
        if (more) c &= 0x3F >> more;
        for (unsigned k = 0; k < more; k++, u++) {
            if ((*u & 0xC0) != 0x80) return 0;
            c = c << 6 | (*u & 0x3F);
        }
        if (n + 1 >= cap) return 0;
        out[n++] = (wchar_t)c;
    }
    out[n] = 0;
    return 1;
}
#endif

#ifndef _WIN32
// NGX's Linux library turns the wide paths it is given back into bytes in the "C" locale, which fails on any letter past
// ASCII (the path comes out empty), and its driver part loads NVIDIA's libraries by their real path, which must be ASCII
// too: both found by the Longshot project (gpu/vk/vk_dlss.cpp wide, GPL-3.0, read for what it does). A player's game in
// "~/Transferências" got "DLSS NOT available" with libnvidia-ngx-dlss.so beside the game (a player's report,
// 2026-12-02). So where the game's folder is not all ASCII, NVIDIA's libraries there (libnvidia-ngx-dlss.so.<version>,
// libnvidia-ngx-dlssg.so.<version>) are hard-linked, or copied where a link cannot be made, into a folder of ours whose
// path is ASCII, kept in step with the game's (a library gone from the game's folder goes from it too), and NGX is
// given that folder: $XDG_DATA_HOME/rekarina/ngx, ~/.local/share/rekarina/ngx, $XDG_RUNTIME_DIR/rekarina-ngx or
// /tmp/rekarina-ngx-<uid>, the first that is ASCII and works.
static int ascii_path(const char *s) {
    for (; *s; s++)
        if ((unsigned char)*s >= 0x80) return 0;
    return 1;
}

static int ngx_lib(const char *name) {
    return !strncmp(name, "libnvidia-ngx-dlss.so.", 22) || !strncmp(name, "libnvidia-ngx-dlssg.so.", 23);
}

static int mkdirs(char *path) {   // like mkdir -p; path is restored
    for (char *p = path + 1; *p; p++)
        if (*p == '/') {
            *p = 0;
            int r = mkdir(path, 0755);
            *p = '/';
            if (r && errno != EEXIST) return 0;
        }
    return !mkdir(path, 0755) || errno == EEXIST;
}

static int copy_file(const char *from, const char *to) {   // through a temporary name, so a half copy is never taken
    char tmp[PLAT_PATH_MAX + 8];
    snprintf(tmp, sizeof tmp, "%s.part", to);
    int in = open(from, O_RDONLY | O_CLOEXEC), out = in < 0 ? -1 : open(tmp, O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0755);
    int ok = in >= 0 && out >= 0;
    static char buf[1 << 16];
    for (ssize_t n; ok && (n = read(in, buf, sizeof buf)) != 0;) {
        if (n < 0 && errno == EINTR) continue;
        ok = n > 0;
        for (ssize_t w = 0; ok && w < n;) {
            ssize_t k = write(out, buf + w, (size_t)(n - w));
            if (k < 0 && errno == EINTR) continue;
            ok = k > 0, w += k > 0 ? k : 0;
        }
    }
    if (in >= 0) close(in);
    if (out >= 0 && close(out)) ok = 0;
    ok = ok && !rename(tmp, to);
    if (!ok) unlink(tmp);
    return ok;
}

// NVIDIA's libraries of game into dir (made if missing); 1 when every one is there.
static int ngx_mirror_into(const char *game, char *dir) {
    if (!ascii_path(dir) || !mkdirs(dir)) return 0;
    DIR *d = opendir(game);
    if (!d) return 0;
    int ok = 1, n = 0;
    for (struct dirent *e; ok && (e = readdir(d));) {
        if (!ngx_lib(e->d_name)) continue;
        char src[PLAT_PATH_MAX], dst[PLAT_PATH_MAX];
        struct stat ss, ds;
        snprintf(src, sizeof src, "%s/%s", game, e->d_name);
        snprintf(dst, sizeof dst, "%s/%s", dir, e->d_name);
        if (stat(src, &ss) || !S_ISREG(ss.st_mode)) continue;
        n++;
        if (!stat(dst, &ds) && ds.st_size == ss.st_size && (ds.st_ino == ss.st_ino || ds.st_mtime >= ss.st_mtime)) continue;
        unlink(dst);
        ok = !link(src, dst) || copy_file(src, dst);
        if (ok) rt_log("dlaa: %s %s for NGX into %s", e->d_name, stat(dst, &ds) || ds.st_ino != ss.st_ino ? "copied" : "linked", dir);
    }
    closedir(d);
    if (ok && (d = opendir(dir))) {   // a library the game's folder no longer has (an older version) goes
        for (struct dirent *e; (e = readdir(d));) {
            char src[PLAT_PATH_MAX], dst[PLAT_PATH_MAX];
            snprintf(src, sizeof src, "%s/%s", game, e->d_name);
            snprintf(dst, sizeof dst, "%s/%s", dir, e->d_name);
            if (ngx_lib(e->d_name) && !plat_file_exists(src)) unlink(dst);
        }
        closedir(d);
    }
    if (ok && !n) rt_log("dlaa: the game's folder has no NVIDIA DLSS library (libnvidia-ngx-dlss.so.<version>)");
    return ok;
}

// The folder NGX is given, in out (UTF-8): the game's own when its path is ASCII, else an ASCII mirror (above), else the
// game's as it is (NGX may then find nothing: the log says why).
static void ngx_folder(const char *game, char *out, size_t cap) {
    snprintf(out, cap, "%s", game);
    if (ascii_path(game)) return;
    const char *xd = getenv("XDG_DATA_HOME"), *home = getenv("HOME"), *run = getenv("XDG_RUNTIME_DIR");
    char cand[4][PLAT_PATH_MAX];
    int nc = 0;
    if (xd && *xd == '/') snprintf(cand[nc++], PLAT_PATH_MAX, "%s/rekarina/ngx", xd);
    if (home && *home == '/') snprintf(cand[nc++], PLAT_PATH_MAX, "%s/.local/share/rekarina/ngx", home);
    if (run && *run == '/') snprintf(cand[nc++], PLAT_PATH_MAX, "%s/rekarina-ngx", run);
    snprintf(cand[nc++], PLAT_PATH_MAX, "/tmp/rekarina-ngx-%u", (unsigned)getuid());
    for (int i = 0; i < nc; i++)
        if (ngx_mirror_into(game, cand[i])) {
            rt_log("dlaa: the game's folder %s is not all ASCII, which NVIDIA's Linux NGX cannot open: NGX is given %s",
                   game, cand[i]);
            snprintf(out, cap, "%s", cand[i]);
            return;
        }
    rt_log("dlaa: the game's folder %s is not all ASCII, which NVIDIA's Linux NGX cannot open, and no ASCII folder could "
           "take its libraries: DLSS may not start (a folder with plain letters only fixes it)", game);
}
#endif

// NGX's own log lines into ours (NVSDK_NGX_LoggingInfo's callback, at its level ON): on by default on Linux, where its
// failures say little otherwise (REKARINA_NGX_LOG=0 off), and with REKARINA_NGX_LOG=1 on Windows. At most NGX_LOG_MAX lines.
#define NGX_LOG_MAX 300
static volatile int32_t ngx_log_n;
static void ngx_log_line(const char *msg, int level, int feature) {
    (void)level;
    if (plat_inc32(&ngx_log_n) > NGX_LOG_MAX) return;
    char line[512];
    size_t n = msg ? strlen(msg) : 0;
    while (n && (msg[n - 1] == '\n' || msg[n - 1] == '\r' || msg[n - 1] == ' ')) n--;
    snprintf(line, sizeof line, "%.*s", (int)(n < sizeof line - 1 ? n : sizeof line - 1), msg ? msg : "");
    rt_log("ngx(%d): %s", feature, line);
}
typedef struct {   // NVSDK_NGX_FeatureCommonInfo (SDK version 0x14 and later)
    struct { const wchar_t *const *path; unsigned len; } paths;
    void *internal;
    struct { void (*cb)(const char *, int, int); int min_level; _Bool other_sinks_off; } log;
} NgxCommonInfo;

static void dlss_init(void);
static void dlss5_probe(NgxParam *caps);   // vk_dlss5.inc

// DEBUG-NGXCMDS: REKARINA_NGX_COUNT=1: NGX gets its Vulkan functions through ngx_gipa / ngx_gdpa, which hand it counting
// stand-ins for the commands it records; each feature creation then logs how many commands NGX recorded into the command
// buffer it was given (feature_make), a refused creation included, and the command functions NGX asked for that are not
// counted are logged once. Off: NGX gets the loader's functions, as before.
static VkCommandBuffer ngx_watch;   // the command buffer of the creation being made
static int ngx_cmds, ngx_asked;
static char ngx_uncounted[512];
static void ngx_count(VkCommandBuffer cb) {
    if (cb == ngx_watch) __atomic_fetch_add(&ngx_cmds, 1, __ATOMIC_RELAXED);
}
#define NGXC(fn, params, args)                                                                                          \
    static PFN_vkVoidFunction ngxr_##fn;                                                                                \
    static VKAPI_ATTR void VKAPI_CALL ngxw_##fn params {                                                                \
        ngx_count(cb);                                                                                                  \
        ((PFN_##fn)ngxr_##fn) args;                                                                                     \
    }
NGXC(vkCmdBindPipeline, (VkCommandBuffer cb, VkPipelineBindPoint a, VkPipeline b), (cb, a, b))
NGXC(vkCmdBindDescriptorSets, (VkCommandBuffer cb, VkPipelineBindPoint a, VkPipelineLayout b, uint32_t c, uint32_t d,
                               const VkDescriptorSet *e, uint32_t f, const uint32_t *g), (cb, a, b, c, d, e, f, g))
NGXC(vkCmdPushConstants, (VkCommandBuffer cb, VkPipelineLayout a, VkShaderStageFlags b, uint32_t c, uint32_t d,
                          const void *e), (cb, a, b, c, d, e))
NGXC(vkCmdPushDescriptorSetKHR, (VkCommandBuffer cb, VkPipelineBindPoint a, VkPipelineLayout b, uint32_t c, uint32_t d,
                                 const VkWriteDescriptorSet *e), (cb, a, b, c, d, e))
NGXC(vkCmdDispatch, (VkCommandBuffer cb, uint32_t a, uint32_t b, uint32_t c), (cb, a, b, c))
NGXC(vkCmdDispatchIndirect, (VkCommandBuffer cb, VkBuffer a, VkDeviceSize b), (cb, a, b))
NGXC(vkCmdPipelineBarrier, (VkCommandBuffer cb, VkPipelineStageFlags a, VkPipelineStageFlags b, VkDependencyFlags c,
                            uint32_t d, const VkMemoryBarrier *e, uint32_t f, const VkBufferMemoryBarrier *g, uint32_t h,
                            const VkImageMemoryBarrier *i), (cb, a, b, c, d, e, f, g, h, i))
NGXC(vkCmdPipelineBarrier2, (VkCommandBuffer cb, const VkDependencyInfo *a), (cb, a))
NGXC(vkCmdCopyBuffer, (VkCommandBuffer cb, VkBuffer a, VkBuffer b, uint32_t c, const VkBufferCopy *d), (cb, a, b, c, d))
NGXC(vkCmdCopyBufferToImage, (VkCommandBuffer cb, VkBuffer a, VkImage b, VkImageLayout c, uint32_t d,
                              const VkBufferImageCopy *e), (cb, a, b, c, d, e))
NGXC(vkCmdCopyImage, (VkCommandBuffer cb, VkImage a, VkImageLayout b, VkImage c, VkImageLayout d, uint32_t e,
                      const VkImageCopy *f), (cb, a, b, c, d, e, f))
NGXC(vkCmdCopyImageToBuffer, (VkCommandBuffer cb, VkImage a, VkImageLayout b, VkBuffer c, uint32_t d,
                              const VkBufferImageCopy *e), (cb, a, b, c, d, e))
NGXC(vkCmdFillBuffer, (VkCommandBuffer cb, VkBuffer a, VkDeviceSize b, VkDeviceSize c, uint32_t d), (cb, a, b, c, d))
NGXC(vkCmdUpdateBuffer, (VkCommandBuffer cb, VkBuffer a, VkDeviceSize b, VkDeviceSize c, const void *d), (cb, a, b, c, d))
NGXC(vkCmdClearColorImage, (VkCommandBuffer cb, VkImage a, VkImageLayout b, const VkClearColorValue *c, uint32_t d,
                            const VkImageSubresourceRange *e), (cb, a, b, c, d, e))
NGXC(vkCmdResetQueryPool, (VkCommandBuffer cb, VkQueryPool a, uint32_t b, uint32_t c), (cb, a, b, c))
NGXC(vkCmdWriteTimestamp, (VkCommandBuffer cb, VkPipelineStageFlagBits a, VkQueryPool b, uint32_t c), (cb, a, b, c))
static int ngx_kernels;   // of ngx_cmds: launches of DLSS's own kernels
static PFN_vkVoidFunction ngxr_vkCmdCuLaunchKernelNVX;
static VKAPI_ATTR void VKAPI_CALL ngxw_vkCmdCuLaunchKernelNVX(VkCommandBuffer cb, const VkCuLaunchInfoNVX *a) {
    if (cb == ngx_watch) __atomic_fetch_add(&ngx_kernels, 1, __ATOMIC_RELAXED);
    ngx_count(cb);
    ((PFN_vkCmdCuLaunchKernelNVX)ngxr_vkCmdCuLaunchKernelNVX)(cb, a);
}
NGXC(vkCmdBeginDebugUtilsLabelEXT, (VkCommandBuffer cb, const VkDebugUtilsLabelEXT *a), (cb, a))
NGXC(vkCmdEndDebugUtilsLabelEXT, (VkCommandBuffer cb), (cb))
#undef NGXC
#define NGXT(fn, name) {name, (PFN_vkVoidFunction)ngxw_##fn, &ngxr_##fn}
static const struct { const char *name; PFN_vkVoidFunction w; PFN_vkVoidFunction *real; } ngx_tab[] = {
    NGXT(vkCmdBindPipeline, "vkCmdBindPipeline"), NGXT(vkCmdBindDescriptorSets, "vkCmdBindDescriptorSets"),
    NGXT(vkCmdPushConstants, "vkCmdPushConstants"), NGXT(vkCmdPushDescriptorSetKHR, "vkCmdPushDescriptorSetKHR"),
    NGXT(vkCmdDispatch, "vkCmdDispatch"), NGXT(vkCmdDispatchIndirect, "vkCmdDispatchIndirect"),
    NGXT(vkCmdPipelineBarrier, "vkCmdPipelineBarrier"), NGXT(vkCmdPipelineBarrier2, "vkCmdPipelineBarrier2"),
    NGXT(vkCmdPipelineBarrier2, "vkCmdPipelineBarrier2KHR"), NGXT(vkCmdCopyBuffer, "vkCmdCopyBuffer"),
    NGXT(vkCmdCopyBufferToImage, "vkCmdCopyBufferToImage"), NGXT(vkCmdCopyImage, "vkCmdCopyImage"),
    NGXT(vkCmdCopyImageToBuffer, "vkCmdCopyImageToBuffer"), NGXT(vkCmdFillBuffer, "vkCmdFillBuffer"),
    NGXT(vkCmdUpdateBuffer, "vkCmdUpdateBuffer"), NGXT(vkCmdClearColorImage, "vkCmdClearColorImage"),
    NGXT(vkCmdResetQueryPool, "vkCmdResetQueryPool"), NGXT(vkCmdWriteTimestamp, "vkCmdWriteTimestamp"),
    NGXT(vkCmdCuLaunchKernelNVX, "vkCmdCuLaunchKernelNVX"),
    NGXT(vkCmdBeginDebugUtilsLabelEXT, "vkCmdBeginDebugUtilsLabelEXT"),
    NGXT(vkCmdEndDebugUtilsLabelEXT, "vkCmdEndDebugUtilsLabelEXT"),
};
#undef NGXT
// NGX's memory: its allocations, binds and buffer addresses go through these stand-ins (ngx_mem_tab), which count them
// by the call of ours they came in (ngx_phase: 1 a feature's creation, 2 an evaluation) with the driver's refusals and
// the buffer addresses it answered 0 for. A creation NGX reports as made after the driver refused one of its own
// allocations is not used (feature_make, REKARINA_NGX_ALLOC_GUARD, default on).
static int ngx_phase;
static struct { int n, refused, zero; uint64_t bytes; VkResult first; char what[48]; } ngx_mem;
static void ngx_mem_note(VkResult r, uint64_t bytes, const char *what) {
    if (!ngx_phase) return;
    ngx_mem.n++, ngx_mem.bytes += bytes;
    if (r != VK_SUCCESS && !ngx_mem.refused++) ngx_mem.first = r, snprintf(ngx_mem.what, sizeof ngx_mem.what, "%s", what);
}
// With a queue for DLSS beside the next frame (async_want) NGX's images and buffers are used by both queue families: they
// are made shared between them, so that DLSS can go from one queue to the other with its history.
static const uint32_t *ngx_share(VkSharingMode *mode, uint32_t *n) {
    static uint32_t fam[2];
    const VkCtx *c = vk_ctx();
    if (!c->tail_queue || *mode != VK_SHARING_MODE_EXCLUSIVE) return NULL;
    fam[0] = c->gfx_family, fam[1] = c->awb_family;
    *mode = VK_SHARING_MODE_CONCURRENT, *n = 2;
    return fam;
}
static PFN_vkVoidFunction ngxr_alloc, ngxr_cbuf, ngxr_cimg, ngxr_bbuf, ngxr_bimg, ngxr_bbuf2, ngxr_bimg2, ngxr_bda;
static VKAPI_ATTR VkResult VKAPI_CALL ngxw_alloc(VkDevice d, const VkMemoryAllocateInfo *i, const VkAllocationCallbacks *a,
                                                 VkDeviceMemory *m) {
    VkResult r = ((PFN_vkAllocateMemory)ngxr_alloc)(d, i, a, m);
    ngx_mem_note(r, i ? i->allocationSize : 0, "vkAllocateMemory");
    return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL ngxw_cbuf(VkDevice d, const VkBufferCreateInfo *i, const VkAllocationCallbacks *a,
                                                VkBuffer *b) {
    VkBufferCreateInfo ci = *i;
    const uint32_t *fam = ngx_share(&ci.sharingMode, &ci.queueFamilyIndexCount);
    if (fam) ci.pQueueFamilyIndices = fam;
    VkResult r = ((PFN_vkCreateBuffer)ngxr_cbuf)(d, &ci, a, b);
    ngx_mem_note(r, 0, "vkCreateBuffer");
    return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL ngxw_cimg(VkDevice d, const VkImageCreateInfo *i, const VkAllocationCallbacks *a,
                                                VkImage *im) {
    VkImageCreateInfo ci = *i;
    const uint32_t *fam = ngx_share(&ci.sharingMode, &ci.queueFamilyIndexCount);
    if (fam) ci.pQueueFamilyIndices = fam;
    VkResult r = ((PFN_vkCreateImage)ngxr_cimg)(d, &ci, a, im);
    ngx_mem_note(r, 0, "vkCreateImage");
    return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL ngxw_bbuf(VkDevice d, VkBuffer b, VkDeviceMemory m, VkDeviceSize o) {
    VkResult r = ((PFN_vkBindBufferMemory)ngxr_bbuf)(d, b, m, o);
    ngx_mem_note(r, 0, "vkBindBufferMemory");
    return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL ngxw_bimg(VkDevice d, VkImage im, VkDeviceMemory m, VkDeviceSize o) {
    VkResult r = ((PFN_vkBindImageMemory)ngxr_bimg)(d, im, m, o);
    ngx_mem_note(r, 0, "vkBindImageMemory");
    return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL ngxw_bbuf2(VkDevice d, uint32_t n, const VkBindBufferMemoryInfo *i) {
    VkResult r = ((PFN_vkBindBufferMemory2)ngxr_bbuf2)(d, n, i);
    ngx_mem_note(r, 0, "vkBindBufferMemory2");
    return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL ngxw_bimg2(VkDevice d, uint32_t n, const VkBindImageMemoryInfo *i) {
    VkResult r = ((PFN_vkBindImageMemory2)ngxr_bimg2)(d, n, i);
    ngx_mem_note(r, 0, "vkBindImageMemory2");
    return r;
}
static VKAPI_ATTR VkDeviceAddress VKAPI_CALL ngxw_bda(VkDevice d, const VkBufferDeviceAddressInfo *i) {
    VkDeviceAddress a = ((PFN_vkGetBufferDeviceAddress)ngxr_bda)(d, i);
    if (!a && ngx_phase) ngx_mem.zero++;
    return a;
}
// The addresses and handles of image views DLSS's kernels read and write (VK_NVX_image_view_handle) and its kernels'
// modules (VK_NVX_binary_import): a failure or a 0 there counts as a refused memory call.
static PFN_vkVoidFunction ngxr_vaddr, ngxr_vh, ngxr_vh64, ngxr_cumod, ngxr_cufn;
static VKAPI_ATTR VkResult VKAPI_CALL ngxw_vaddr(VkDevice d, VkImageView v, VkImageViewAddressPropertiesNVX *p) {
    VkResult r = ((PFN_vkGetImageViewAddressNVX)ngxr_vaddr)(d, v, p);
    ngx_mem_note(r, 0, "vkGetImageViewAddressNVX");
    if (r == VK_SUCCESS && p && !p->deviceAddress && ngx_phase) ngx_mem.zero++;
    return r;
}
static VKAPI_ATTR uint32_t VKAPI_CALL ngxw_vh(VkDevice d, const VkImageViewHandleInfoNVX *i) {
    uint32_t h = ((PFN_vkGetImageViewHandleNVX)ngxr_vh)(d, i);
    ngx_mem_note(VK_SUCCESS, 0, "vkGetImageViewHandleNVX");
    if (!h && ngx_phase) ngx_mem.zero++;
    return h;
}
static VKAPI_ATTR uint64_t VKAPI_CALL ngxw_vh64(VkDevice d, const VkImageViewHandleInfoNVX *i) {
    uint64_t h = ((PFN_vkGetImageViewHandle64NVX)ngxr_vh64)(d, i);
    ngx_mem_note(VK_SUCCESS, 0, "vkGetImageViewHandle64NVX");
    if (!h && ngx_phase) ngx_mem.zero++;
    return h;
}
static VKAPI_ATTR VkResult VKAPI_CALL ngxw_cumod(VkDevice d, const VkCuModuleCreateInfoNVX *i, const VkAllocationCallbacks *a,
                                                 VkCuModuleNVX *m) {
    VkResult r = ((PFN_vkCreateCuModuleNVX)ngxr_cumod)(d, i, a, m);
    ngx_mem_note(r, 0, "vkCreateCuModuleNVX");
    return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL ngxw_cufn(VkDevice d, const VkCuFunctionCreateInfoNVX *i, const VkAllocationCallbacks *a,
                                                VkCuFunctionNVX *f) {
    VkResult r = ((PFN_vkCreateCuFunctionNVX)ngxr_cufn)(d, i, a, f);
    ngx_mem_note(r, 0, "vkCreateCuFunctionNVX");
    return r;
}
static const struct { const char *name; PFN_vkVoidFunction w; PFN_vkVoidFunction *real; } ngx_mem_tab[] = {
    {"vkGetImageViewAddressNVX", (PFN_vkVoidFunction)ngxw_vaddr, &ngxr_vaddr},
    {"vkGetImageViewHandleNVX", (PFN_vkVoidFunction)ngxw_vh, &ngxr_vh},
    {"vkGetImageViewHandle64NVX", (PFN_vkVoidFunction)ngxw_vh64, &ngxr_vh64},
    {"vkCreateCuModuleNVX", (PFN_vkVoidFunction)ngxw_cumod, &ngxr_cumod},
    {"vkCreateCuFunctionNVX", (PFN_vkVoidFunction)ngxw_cufn, &ngxr_cufn},
    {"vkAllocateMemory", (PFN_vkVoidFunction)ngxw_alloc, &ngxr_alloc},
    {"vkCreateBuffer", (PFN_vkVoidFunction)ngxw_cbuf, &ngxr_cbuf},
    {"vkCreateImage", (PFN_vkVoidFunction)ngxw_cimg, &ngxr_cimg},
    {"vkBindBufferMemory", (PFN_vkVoidFunction)ngxw_bbuf, &ngxr_bbuf},
    {"vkBindImageMemory", (PFN_vkVoidFunction)ngxw_bimg, &ngxr_bimg},
    {"vkBindBufferMemory2", (PFN_vkVoidFunction)ngxw_bbuf2, &ngxr_bbuf2},
    {"vkBindBufferMemory2KHR", (PFN_vkVoidFunction)ngxw_bbuf2, &ngxr_bbuf2},
    {"vkBindImageMemory2", (PFN_vkVoidFunction)ngxw_bimg2, &ngxr_bimg2},
    {"vkBindImageMemory2KHR", (PFN_vkVoidFunction)ngxw_bimg2, &ngxr_bimg2},
    {"vkGetBufferDeviceAddress", (PFN_vkVoidFunction)ngxw_bda, &ngxr_bda},
    {"vkGetBufferDeviceAddressKHR", (PFN_vkVoidFunction)ngxw_bda, &ngxr_bda},
    {"vkGetBufferDeviceAddressEXT", (PFN_vkVoidFunction)ngxw_bda, &ngxr_bda},
};
static int ngx_count_on(void);
static PFN_vkVoidFunction ngx_hook(const char *name, PFN_vkVoidFunction real) {
    if (!real) return real;
    for (size_t i = 0; i < sizeof ngx_mem_tab / sizeof ngx_mem_tab[0]; i++)
        if (!strcmp(name, ngx_mem_tab[i].name)) {
            if (!*ngx_mem_tab[i].real) *ngx_mem_tab[i].real = real;
            return ngx_mem_tab[i].w;
        }
    if (strncmp(name, "vkCmd", 5) || !ngx_count_on()) return real;
    __atomic_fetch_add(&ngx_asked, 1, __ATOMIC_RELAXED);
    for (size_t i = 0; i < sizeof ngx_tab / sizeof ngx_tab[0]; i++)
        if (!strcmp(name, ngx_tab[i].name)) {
            if (!*ngx_tab[i].real) *ngx_tab[i].real = real;
            return ngx_tab[i].w;
        }
    size_t n = strlen(ngx_uncounted), k = strlen(name);
    if (!strstr(ngx_uncounted, name) && n + k + 2 < sizeof ngx_uncounted)
        snprintf(ngx_uncounted + n, sizeof ngx_uncounted - n, "%s%s", n ? " " : "", name);
    return real;
}
static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL ngx_gdpa(VkDevice d, const char *name) {
    return ngx_hook(name, vkGetDeviceProcAddr(d, name));
}
static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL ngx_gipa(VkInstance i, const char *name) {
    if (!strcmp(name, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)ngx_gdpa;
    return ngx_hook(name, vkGetInstanceProcAddr(i, name));
}
static int ngx_count_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = cfg_get("REKARINA_NGX_COUNT");
        on = v && atoi(v) > 0;
    }
    return on;
}

// taa = dlss on a card where DLSS cannot run (AMD, Intel, a GeForce GTX, an NVIDIA driver without NGX, a missing model
// file): AMD FSR, which runs on any card, takes its place. Until 2026-11-15 the DLSS / DLAA switch then did nothing, and
// the DLSS mode still made the scene smaller (frame_rate.c scene_share): a soft picture. The launcher writes
// taa = fsr3 for such cards, but "Reset all settings" (taa unset) and an ini older than its presets ask for DLSS.
static int dlss_answer = -1;   // NGX's answer here (dlss_up ran: DLSS was asked for in this run); -1 none

// REKARINA_FSR3_OWN unset (auto) on Windows: FSR 3.1 as the runtime's own passes on a card of 4.5 GiB of its own video
// memory or less, AMD's library elsewhere. The library asks for one 256 MiB block when it makes its context: a
// tester's GTX 1060 3GB (2.0.10-rc.18, 960x540 to 1280x720, its budget 2.4 GB) had it refused again and again, and
// every refusal sent the texture cache into giving memory back as at a full budget, while the frame went without
// FSR. The own passes make their images at the output's size (195 MiB at 2560x1440, about a quarter of that at
// 1280x720) as separate allocations; FSR 4 needs an RDNA 4 card, none of which is that small. Linux keeps its own
// order (vk_dlaa_init). 0 and 1 choose.
// Not on NVIDIA cards: on a GTX 1050 Ti 4GB (sunrihui, 2.0.12-rc.7 and rc.8, 2026-12-17) the own passes stopped the
// GPU in one of them (prepare reactivity, luma instability, accumulate) at the field's arrival or minutes later
// in most of his starts, the driver reset each time, and with fsr3_own = 0 AMD's library ran his starts without one; its 256
// MiB block fitted his card. A refused block leaves a frame without FSR; a stopped GPU ends the game.
double vk_mem_card_gib(void);   // vk_memory.c: the card's own video memory, 0 on an integrated GPU, -1 before the device
static int fsr3_own_small(void) {
#ifdef _WIN32
    const char *e = cfg_get("REKARINA_FSR3_OWN");
    if (e && *e && strcmp(e, "auto")) return 0;   // set: the caller's rule
    double gib = vk_mem_card_gib();
    if (!(gib > 0 && gib <= 4.5) || hw_pol.nvidia || !vk_fsr3own_ready()) return 0;
    rt_log("dlaa: FSR 3.1 as the runtime's own passes on a card of %.1f GiB: AMD's library asks for one 256 MiB block "
           "for its context (REKARINA_FSR3_OWN=0: the library)", gib);
    return 1;
#else
    return 0;
#endif
}

// NGX brought up, once a run; 1 where DLSS can run. Only on a device made with NGX's extensions (ngx_prep).
static int dlss_up(void) {
    if (dlss_answer < 0) {
        if (N.exts) dlss_init();
        __atomic_store_n(&dlss_answer, N.dlss, __ATOMIC_RELEASE);
    }
    return N.dlss;
}

static const char *up_name(int k, int own) {
    return k == UP_DLSS ? "NVIDIA DLSS" : k == UP_XESS ? "Intel XeSS" : k == UP_FSR1 ? "AMD FSR 1 (spatial, EASU + RCAS)"
         : k == UP_FSR3 ? own ? "AMD FSR 3.1 as the runtime's own passes (vk_fsr3own.c)" : "AMD FSR (temporal)" : "none";
}

// The upscaler that runs for the asked one, its library loaded or NGX brought up on the way; *own: FSR 3.1 as the
// runtime's own passes. DLSS or XeSS where it cannot run gives way to AMD FSR: AMD's library, or FSR 3.1's own passes on a small
// card (fsr3_own_small) and where the library is missing or refused (a damaged install, Linux without the Linux FSR 4
// one, vk_ffx_load). On Linux the device's own upscaler without DLSS stays FSR 1, cheaper on a handheld, unless frame
// generation asks for motion vectors; FSR 3.1 runs there when it is chosen (taa = fsr3), as menu.cpp taa_in_effect names
// it. FSR 1 is the runtime's own shaders and runs everywhere.
static int up_bring(int k, int *own) {
    *own = 0;
    if (k == UP_DLSS && dlss_up()) return UP_DLSS;
    if (k == UP_XESS && vk_xess_load() && vk_xess_device_ready()) return UP_XESS;
    if (k == UP_FSR1) return UP_FSR1;
    const char *oe = cfg_get("REKARINA_FSR3_OWN");
    *own = oe && *oe && strcmp(oe, "auto") ? rt_knob("FSR3_OWN", "0") && vk_fsr3own_ready() : fsr3_own_small();
    if (*own || vk_ffx_load()) return UP_FSR3;
#ifndef _WIN32
    if (k == UP_DLSS && !fg_asked()) return UP_FSR1;
#endif
    if (vk_fsr3own_ready()) return *own = 1, UP_FSR3;
    return UP_FSR1;
}

// What runs from here on. Called at start and, between two frames, by up_live.
static void up_commit(int k, int own, int asked) {
    fsr3_on = k == UP_FSR3, xess_on = k == UP_XESS, fsr1_on = k == UP_FSR1, own3 = own;
    __atomic_store_n(&N.available, k != UP_NONE, __ATOMIC_RELEASE);
    rt_log("dlaa: the upscaler is %s%s", up_name(k, own), asked == UP_DLSS && k != UP_DLSS ? ": DLSS cannot run here"
           : asked == UP_XESS && k != UP_XESS ? ": XeSS cannot run here" : "");
}

static struct {
    int asked;             // the one last asked for (UP_*), UP_NONE: none was yet
    PlatThread *th;        // it is brought up there now
    int done, got, own;    // the thread's answer, done written last
    uint64_t t0;
    uint32_t w, h, ow, oh; // the sizes the upscaler before ran at when the thread began, 0 where none did
    uint64_t drop[3];      // the frame the memory of DLSS, FSR 3, XeSS goes back at, 0 none (up_drop)
    uint64_t off_drop;     // the frame the memory of an upscaler switched off goes back at, 0 none
} K = {.asked = UP_NONE};

void vk_dlaa_init(void) {
    if (!vk_dlaa_wanted()) return;
    int own = 0, k = up_bring(K.asked = up_asked(), &own);
    up_commit(k, own, K.asked);
}

static void dlss_init(void) {
    if (!core_load()) return;
#ifdef _WIN32
    wchar_t wdir[MAX_PATH];
    DWORD len = GetModuleFileNameW(NULL, wdir, MAX_PATH);
    while (len && wdir[len - 1] != L'\\') len--;
    wdir[len] = 0;
#else
    // The executable's folder, where NGX looks for libnvidia-ngx-dlss.so and writes its logs, as a wchar_t string:
    // 32-bit code points here, as the Linux core expects.
    // (an ASCII folder: ngx_folder)
    char dir[PLAT_PATH_MAX], folder[PLAT_PATH_MAX];
    wchar_t wdir[PLAT_PATH_MAX];
    char *cut = plat_exe_path(dir, sizeof dir) ? plat_last_sep(dir) : NULL;
    if (cut) *cut = 0, ngx_folder(dir, folder, sizeof folder);
    if (!cut || !utf8_to_wide(folder, wdir, PLAT_PATH_MAX)) {
        rt_log("dlaa: cannot name the executable's folder for NGX: DLAA off");
        return;
    }
#endif
    const VkCtx *c = vk_ctx();
    // The folder NGX looks for NVIDIA's libraries in, besides the application's (which it finds itself), and its log
    const wchar_t *paths[1] = {wdir};
    NgxCommonInfo info;
    memset(&info, 0, sizeof info);
    info.paths.path = paths, info.paths.len = 1;
#ifdef _WIN32
    int nlog = rt_knob("NGX_LOG", "0");
    const void *pinfo = nlog ? &info : NULL;   // (the application's folder is the one NGX looks in anyway)
#else
    int nlog = rt_knob("NGX_LOG", "1");
    const void *pinfo = &info;
#endif
    if (nlog) info.log.cb = ngx_log_line, info.log.min_level = 1;   // NVSDK_NGX_LOGGING_LEVEL_ON
    // NGX's Vulkan functions through ngx_gipa / ngx_gdpa (ngx_hook): its memory calls counted, its commands too with
    // REKARINA_NGX_COUNT. REKARINA_NGX_GETTERS=0: the loader's, as before.
    int wrap = rt_knob("NGX_GETTERS", "1") || ngx_count_on();
    NgxResult r = N.init(NGX_APP_ID, wdir, c->instance, c->phys, c->device, wrap ? ngx_gipa : vkGetInstanceProcAddr,
                         wrap ? ngx_gdpa : vkGetDeviceProcAddr, NGX_VERSION_API, pinfo);
    if (!NGX_OK(r)) {
        rt_log("dlaa: NGX init failed (%08x): DLAA off", (unsigned)r);
        return;
    }
    if (!vtable_ok()) return;
    NgxParam *caps = NULL;
    int avail = 0, driver = 0;
    if (NGX_OK(N.caps(&caps)) && caps) {
        p_geti(caps, "SuperSampling.Available", &avail);
        p_geti(caps, "SuperSampling.NeedsUpdatedDriver", &driver);
    }
    N.dlss = avail != 0;
    N.capsp = caps;
    rt_log("dlaa: NGX up; DLSS %s%s", avail ? "available" : "NOT available (is " DLSS_MODEL " next to the executable?)",
           driver ? "; the driver needs an update" : "");
    if (N.dlss) dlss5_probe(caps);   // DLSS 5, with NVIDIA's file beside the executable (vk_dlss5.inc)
    if (vk_ngxfg_wanted() && caps) {
        int fga = 0, fgdrv = 0;
        unsigned mx = 0;
        p_geti(caps, "FrameGeneration.Available", &fga);
        p_geti(caps, "FrameGeneration.NeedsUpdatedDriver", &fgdrv);
        if (!p_getu(caps, "DLSSG.MultiFrameCountMax", &mx)) mx = 1;
        // the menu's multiplier goes to 4x (vk_dlssg.c mult_wanted): at most three generated frames
        FG.max = fga && N.dlss ? (mx > 3 ? 3 : mx < 1 ? 1 : (int)mx) : 0;
        rt_log("ngxfg: DLSS Frame Generation through NGX %s%s", fga ? "available" : "NOT available (is " DLSSG_MODEL
               " next to the executable? an RTX 40 or 50 card?)", fgdrv ? "; the driver needs an update" : "");
        if (FG.max) rt_log("ngxfg: up to %dx (MultiFrameCountMax %u)", FG.max + 1, mx);
#ifdef _WIN32
        else vk_fg_take_over("NGX's frame generation is not available");   // AMD's, as for Streamline (vk_dlssg.c)
#endif
    }
}

int vk_dlaa_available(void) { return __atomic_load_n(&N.available, __ATOMIC_ACQUIRE); }

// The upscaler's switch (dlaa) and its kind (taa) apply in the running game (up_live): not DLSS on a device made
// without NGX's extensions (REKARINA_DLAA_PREP=0, or its model file was not there at start), nor XeSS on one without what
// it needs, nor in TotK a kind other than the start's.
int vk_dlaa_applies_live(void) {
#ifdef GAME_OOT
    if (!vk_ctx()) return 0;
    if (up_asked() == UP_XESS) return vk_xess_device_ready() || !vk_xess_offered();
    return up_asked() != UP_DLSS || N.exts || !vk_dlaa_dlss_offered();
#else
    return vk_dlaa_available() && up_asked() == K.asked;
#endif
}

// The menu's upscaler rows (ui/menu.cpp rows_upscale): whether NVIDIA DLSS can run on this device. NGX's own answer
// where vk_dlaa_init asked it; else, NGX not brought up at start, an NVIDIA RTX card with the DLSS model beside the
// game (resolution.c res_dlss_model_present): the cards DLSS runs on and the file NGX loads it from. 1 before the
// device exists.
int vk_dlaa_dlss_offered(void) {
    int a = __atomic_load_n(&dlss_answer, __ATOMIC_ACQUIRE);
    if (a >= 0) return a;
    static int guess = -1;   // the card and the files do not change while the game runs
    if (guess < 0) {
        const VkCtx *c = vk_ctx();
        if (!c) return 1;
        guess = hw_pol.rtx && res_dlss_model_present();
        rt_log("dlaa: NVIDIA DLSS %s on %s (NGX not asked at this start: by the card and %s)",
               guess ? "offered" : "not offered", c->props.deviceName, DLSS_MODEL);
    }
    return guess;
}

// ---------------------------------------------------------------- where DLAA runs in the game's frame
// Measured (REKARINA_DUMP, frame 2100 at the first town, 2560x1440 scene): the G-buffer passes draw into five targets with
// the scene depth (d32f at the scene size), one of them the R11G11B10F light target; lighting and the transparents
// then draw into that light target alone, the last time with the scene depth attached; the first pass narrower than a
// quarter of the scene starts the bloom chain, which reads it. After the bloom come the tonemap and post passes, then
// the HUD is drawn into the same target and a last pass copies it to the 8-bit output.
// So: after the G-buffer, a pass at the scene size with exactly one colour target (R11G11B10F or RGBA16F) and the D32F
// depth arms the frame with that pair; the next pass at most a quarter as wide ends the scene (no jitter after it) and,
// when the scene is as wide as the output, runs DLAA on the armed target first. Bloom, tonemap, post and HUD then all
// work on the anti-aliased picture.
// Upscaling (a scene smaller than the output: REKARINA_DLSS quality/balanced/performance, or the game's own 5/6): measured
// at a 960x536 scene, 1920x1080 output, the bloom and its composite write back into the light target at the scene size,
// then one full-screen draw (the FXAA shader below, which also scales) reads it into an output-sized R11G11B10F target
// with no depth, and the HUD is drawn over that target at the output size. DLSS runs at the begin of that pass: it
// reads the light target and its result is blitted into the pass's target, whose scaling draw is then skipped. The
// HUD, drawn afterwards into the same target, is never jittered nor passed through DLSS.
// The scaling draw is not always that FXAA shader: at a 1280x720 scene and 1920x1080 output (1.4.3, dlss = quality)
// the game's tonemap (guest fs 7e114c4330dc212a) reads the light target and writes the output-sized target itself,
// over DLSS's picture, so the jittered scene reached the screen and the whole picture shook. So from DLSS's evaluation
// to the frame's end, draws in passes larger than the light target sample DLSS's output in its place
// (vk_dlaa_swap_img, applied by vk_exec_draw.c tex_info): whichever shader scales, it scales DLSS's picture.
static struct {
    VkExecTarget color, depth;   // the armed pair, valid in the frame it was armed
    int armed, done, gbuf;       // this frame: armed on the light target, DLAA ran, the G-buffer was drawn
    int ended, up;               // this frame: the scene is drawn (jitter over), DLSS wrote the scaled output
    struct Size {                // a DLSS feature and its work images per scene size (dynamic resolution flips it)
        uint32_t w, h, ow, oh;   // render size, output size
        VkImage out, mv;
        VmaAllocation out_mem, mv_mem;
        VkImageView out_view, mv_view;
        VkImageView out_as_light;   // the output's view as the light target's: alpha 1 (dlaa_beside)
        VkImage sharp;           // the output sharpened before the HUD (sharpen_out), made at its first use
        VmaAllocation sharp_mem;
        VkImageView sharp_view;
        int sharp_failed;        // it could not be made: the output goes unsharpened
        VkImage mask, chars[2];  // the bias mask DLSS reads, the character class mask of this and last frame (R8)
        VmaAllocation mask_mem, chars_mem[2];
        VkImageView mask_view, chars_view[2];
        int chars_cur, chars_ok; // chars[chars_cur] is written next; chars_ok: the other holds last frame's
        VkImage dist[2];         // each pixel's view distance, this and last frame (R32F, dlaa_mv.comp depth_out)
        VmaAllocation dist_mem[2];
        VkImageView dist_view[2];
        int dist_cur, dist_ok;   // as chars_cur and chars_ok
        float dist_far;          // with dist_ok: the far plane's distance, 0 for an infinite one (sharpen_out)
        VkImage in_col, in_dep;  // the scene's colour and depth copied for DLSS on the compute queue (async_inputs)
        VmaAllocation in_col_mem, in_dep_mem;
        VkImageView in_col_view, in_dep_view;
        VkFormat in_col_fmt, in_dep_fmt;
        int in_failed;           // they could not be made: DLSS stays on the graphics queue
        int runs;                // evaluations of feat since it was made (async_want: its first ones on the graphics queue)
        NgxHandle *feat;
        uint64_t used;           // evals count when it last ran
    } sizes[5], *last;           // last: the one the previous DLAA frame ran with
    VkImage last_color;          // the target DLAA ran on last frame: another one means a new history
    int scene_full;              // the last evaluation's scene was the picture's size: no upscaling texture bias (dlss_mode)
    uint64_t last_addr;          // last_color's storage address and image serial (target_changed)
    uint32_t last_serial;
    uint32_t last_w, last_h;     // and its size and format (target_changed: a change back to it keeps the history)
    int last_format;
    NgxParam *params;
    int failed, reset;
    int paused, pause_load, fails;   // dl_pause: the game's own scaling until the next try; failures since one worked
    uint64_t pause_until_ns;
    uint64_t pause_frame;            // gfx_counters.frames at the refusal (retry_safe: no try within RETRY_FRAMES)
    int pause_final;                 // retry_safe: not NGX's out of memory: no try until a DLSS setting changes
    NgxResult feat_res;          // NGX's answer to the last feature creation (feature_make)
    int early_full;              // the pause screens' full-size feature was made
    uint64_t evals, frames_missed;
    // jitter (vk_dlaa_viewport)
    VkImage jdepth;              // the scene depth of the last frame DLAA ran on: passes drawing with it are jittered
    float jx, jy;                // the offset the next scene draws take, render pixels (window x right, y down)
    float ux, uy;                // the offset this frame's scene draws took (DLSS and the motion vectors get these)
    uint32_t jframe;
    int jit_ok, jit_used, hold;  // jitter allowed this frame / a draw used it / frames left without it
    // projection jitter (vk_dlaa_pjitter): the scene size DLSS last ran at, the blocks jittered this frame
    uint32_t pj_w, pj_h, pj_n;
    struct { uint64_t addr; float rows[8], dx, dy; } pj[8];
    uint64_t holds;
    // camera (vk_dlaa_draw) and motion vectors (mv_pass)
    uint64_t cam_addr;           // this frame's scene camera block (vk_dlaa_draw), 0: none seen
    uint32_t cam_size, cam_vp;   // its size and the offset of its view-projection rows
    // OoT: this frame's scene contexts of light-target draws (vk_dlaa_draw); bytes: the block's first OCAM_BYTES as a
    // draw of it saw them (have), for an evaluation that no longer finds the block in the snapshot (mv_pass)
    struct { uint64_t addr; uint32_t n, have; float bytes[44]; } views[8];
    int nviews;
    int cam_taken;               // an evaluation took this frame's camera since the last present (views_reset)
    // frames without a camera (mv_none): no scene context seen, or its snapshot copy gone; cam_saved: evaluations that
    // took the camera from a draw's copy because the snapshot had lost it
    uint64_t cam_none_seen, cam_none_snap, cam_saved;
    // presents that found scene contexts already collected after the frame's evaluation: the next frame's scene was
    // replayed before this frame's present (the game submits it first), and a reset there wiped its camera
    uint64_t cam_early;
    // frames without a camera that held the last one (mv_pass, CAM_HOLD): cam_held in a row now, cam_holds in all
    int cam_held;
    uint64_t cam_holds;
    // since the last reset of the scene contexts (views_reset), for the "no camera" line: a draw into the scene depth
    // was seen (sd_same), a draw into another D32 depth target of a scene's width (sd_other)
    int sd_same, sd_other;
    // scene contexts of draws into another depth target of the last evaluation's size, by draws (vk_dlaa_draw): the
    // camera of a frame whose scene went there alone (mv_pass); cam_alt: evaluations that took it
    uint64_t alt_addr[4];
    uint32_t alt_n[4];
    int nalt;
    uint64_t cam_alt;
    VkBuffer camb;               // two CAM_SLOT slots: this frame's block and last frame's
    VmaAllocation camb_mem;
    VkBuffer mvm;                // MVM_SLOTS pairs of blocks for dlaa_mv.comp: the identity and the reprojection (mv_pass)
    VmaAllocation mvm_mem;
    uint8_t *mvm_map;
    uint32_t mvm_slot;
    double cam_prev[16];         // last frame's view-projection (rows 3-6 of its block), for the reprojection
    int cam_slot, cam_prev_ok;   // the slot this frame writes / the other slot holds last frame's camera
    VkDescriptorSetLayout mv_dsl;
    VkPipelineLayout mv_layout;
    VkPipeline mv_pipe;
    VkSampler mv_samp;
    int mv_ok;                   // -1 not built, 0 failed, 1 ready
    uint64_t mv_frames, mv_none, masked;   // masked: frames with the characters' bias mask
    uint64_t why[3];             // history resets: scene size changed, no camera, scene target changed
    uint64_t cuts;               // of the "no camera" resets: camera cuts (camera_cut)
    uint64_t turns, turn_evals;  // menu page turns, and the evaluations they started anew (page_turning)
    uint64_t out_addr;           // the storage of the game's output picture, where DLSS ran at the scaling dispatch
    uint32_t disp_w, disp_h;     // the output DLSS last wrote (scaling dispatch or output pass), and its frame
    uint64_t disp_frame;
    // DLAA's picture past the game's anti-aliasing and scaler (past_scaler): the scaler's compute shader, learnt from the
    // frame before (the last dispatch of the frame that wrote a picture of the scene's size), and this frame's
    const GfxShader *past_cs, *past_seen;
    int past_wait;               // this frame's picture (pic) waits for the scaler's dispatch
    uint64_t past_done, past_missed;   // frames the scaler's dispatch took DLAA's picture / evaluated frames it did not
    uint64_t past_stale;               // of the missed: the light target drawn into after DLSS ran (past_stale_pass)
    VkImage pic;                 // the picture the last evaluation showed (DLSS's output or its sharpened copy), pic_w x pic_h
    uint32_t pic_w, pic_h;
    uint64_t at_dispatch, at_pass;   // evaluations by where they ran (vk_dlaa_dispatch / vk_dlaa_pass)
    int on;                      // the dlaa setting, read at each present (the menu switches it live)
    int preset, preset_dirty;    // the DLSS model features are created with (preset_value); a change pending
    VkExecTarget ids;            // this frame's G-buffer target 0 (object classes in green), valid with ids_ok
    int ids_ok;
    unsigned cfg_seen;           // cfg_version when preset was read
    uint64_t last_eval_ns;       // plat_now_ns of the previous evaluation (FrameTimeDeltaInMsec)
    VkFfxImage fg_depth, fg_mv;  // the last evaluation's depth and motion vectors, for frame generation
    VkImageView fg_depth_view, fg_mv_view;
    VkDlaaCamera fg_cam;         // this frame's camera (mv_pass), fg_cam_ok when known; fg_cam_any: filled once
    int fg_cam_ok, fg_cam_any;
    float fg_jx, fg_jy;
    int fg_fresh, fg_reset;      // fresh: not handed out yet (vk_dlaa_fg_inputs); reset: this evaluation reset its history
    // the picture without the HUD for frame generation (vk_dlaa_fg_hudless): the game's finished picture before its HUD
    // (hudless_at_pass) encoded to sRGB as the game's last pass encodes its picture, then copied bit for bit into an RGBA8
    // UNORM image, the format the present reads; with HDR on, as RGBA16F, as the game's float picture the present encodes
    // (hl_srgb unused)
    VkImage hl_srgb, hl;
    VmaAllocation hl_srgb_mem, hl_mem;
    VkImageView hl_view;
    uint32_t hl_w, hl_h;
    VkFormat hl_fmt;
    int hl_fresh;
    // where that copy is taken (hudless_at_pass): after the evaluation at the scaling dispatch the game's own passes still
    // run on the picture (in DLAA its anti-aliasing and its scaler's dispatches), so the copy waits for the first render
    // pass that draws into the picture (the HUD's) or into the window texture (a frame without HUD)
    int hl_later;                // set by vk_dlaa_dispatch around its evaluation: the copy may wait
    int hl_wait;                 // this frame's copy is still to be taken
    const VkTexImage *hl_pic;    // the output-sized colour image a dispatch wrote last since the evaluation, NULL: none yet
    VkImage hl_pic_image;
    uint64_t hl_pic_addr;        // its storage: the HUD's pass may draw into it through another entry of that storage
    uint32_t hl_ow, hl_oh;       // the output's size: the picture's where the upscaler's output is smaller
    uint32_t hl_eval_w, hl_eval_h;   // the upscaler's output size at the evaluation this copy waits after
    uint64_t hl_taken, hl_window, hl_early, hl_missed;   // copies at the HUD's pass, at the window copy, at DLSS, none
    // presents (the present thread) that found a later frame's HUD-less copy or depth and motion already recorded by the
    // replay: hl_fresh and fg_fresh count the frames recorded since the present before
    uint64_t hl_ahead, fg_ahead;
    // the game's pause screens (vk_dlaa_fg_inputs): oot_pass is set while OoT's frame runs the upscaler at an output pass;
    // fg_menu: the evaluation handed to frame generation ran there; fg_menu_on, fg_menu_at, fg_menu_n: the stretch now
    int oot_pass, fg_menu, fg_menu_on;
    uint64_t fg_menu_at, fg_menu_n, fg_menu_frames;
} D = {.mv_ok = -1, .cfg_seen = ~0u};

int vk_dlaa_fg_hudless(VkImage *img, VkImageView *view, uint32_t *w, uint32_t *h, VkFormat *fmt) {
    int n = __atomic_exchange_n(&D.hl_fresh, 0, __ATOMIC_ACQ_REL);
    if (!n) return 0;
    if (n > 1) D.hl_ahead++;
    *img = D.hl, *view = D.hl_view, *w = D.hl_w, *h = D.hl_h, *fmt = D.hl_fmt;
    return 1;
}

int vk_dlaa_fg_views(VkImageView *depth, VkImageView *mv) {
    *depth = D.fg_depth_view, *mv = D.fg_mv_view;
    return D.fg_depth_view && D.fg_mv_view;
}

int vk_dlaa_fg_camera(VkDlaaCamera *c) {
    if (!D.fg_cam_ok) return 0;
    *c = D.fg_cam;
    return 1;
}

// OoT's play frames run the upscaler at the game's scaling dispatch (vk_dlaa_dispatch); its pause screens draw their 3D
// (the hero on the Equipment tab, the items turning) into a scene the game ends at an output pass (vk_dlaa_pass_),
// with a camera of their own. Frame generation given those frames blended the tabs into each other and ghosted the
// turning items (owner, 2026-11-20, DLSS-G), so they give it no inputs: both frame generations go off there (DLSS-G
// keeps its resources, vk_dlssg.c) and the first play frame after them starts generation's history anew.
// REKARINA_FG_MENU_OFF=0: such frames are handed on as before (test).
static int fg_menu_frame(void) {
    static int on = -1;
    if (on < 0) on = rt_knob("FG_MENU_OFF", "1");
    int menu = on && D.fg_menu;
    uint64_t f = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    if (menu != D.fg_menu_on) {
        if (menu) rt_log("dlaa: frame generation off from frame %llu: the scene is drawn outside the game's scaling dispatch "
                         "(a pause screen)", (unsigned long long)f);
        else rt_log("dlaa: frame generation back at frame %llu after %llu frames of a pause screen (stretch %llu)",
                    (unsigned long long)f, (unsigned long long)(f - D.fg_menu_at), (unsigned long long)D.fg_menu_n);
        if (menu) D.fg_menu_at = f, D.fg_menu_n++;
        else D.fg_reset = 1;   // the frame before is the last one before the pause screen
        D.fg_menu_on = menu;
    }
    if (menu) D.fg_menu_frames++;
    return menu;
}

int vk_dlaa_fg_inputs(VkFfxImage *depth, VkFfxImage *mv, float *jx, float *jy, int *reset) {
    int n = __atomic_exchange_n(&D.fg_fresh, 0, __ATOMIC_ACQ_REL);
    if (!n || D.failed) return 0;
    if (n > 1) D.fg_ahead++;
    if (fg_menu_frame()) return 0;
    // the upscaler's history resets (another scene size, no camera, another scene target) are frame generation's too:
    // its last frame's depth and motion are of another picture
    *depth = D.fg_depth, *mv = D.fg_mv, *jx = D.fg_jx, *jy = D.fg_jy, *reset = D.fg_reset;
    D.fg_reset = 0;
    return 1;
}

const VkTexImage *vk_dlaa_swap_img;
VkImageView vk_dlaa_swap_view;
int vk_dlaa_swap_all;

static int dl_active(void) { return N.available && !D.failed && D.on && !D.paused; }

static void dl_fail(const char *what, NgxResult r) {
    rt_log("dlaa: %s failed (%08x): DLAA off for this run", what, (unsigned)r);
    D.failed = 1;
}

// A DLSS feature (or its work images, or FSR 3.1's context) that could not be made: a 4 GB RTX 3050 was refused it in
// about half of its runs, at the first scene or later at another output size (2026-11-22/23), and dl_fail then left the
// game's own scaling of its 960x540 scene for the rest of the run, the "grainy" picture, also from the middle of a
// session on. NGX's answer is logged (13 in the low bits is FAIL_OutOfGPUMemory); the frames take the game's own path
// (dl_active is 0) until the next try, DL_TRIES of them after 1, 2, 4, 8 and 16 s and then every 30 s, or sooner after
// the next loading screen. Before a try the texture cache gives memory back (vk_mem_give_back). DLSS's first frames
// after a pause are not jittered (D.hold), so a try that fails again shows no shake. REKARINA_DLSS_RETRY=0: dl_fail.
#define DL_TRIES 12
// DEBUG-DLSSRELOAD: REKARINA_DLSS_RELOAD=1: at each loading screen every DLSS feature and its images are freed
// (vk_dlaa_frame), so the scene's first frame after it makes the feature again, under the pressure of a map's arrival:
// one creation a map change instead of one a run (the second report's loss came at such a creation, the one right
// after NGX had refused one). =2: also a refused creation is tried again in the next frame instead of after the pause.
// =3: the scene's creation waits 6 s into the scene (the memory full), unless the last one was refused: then it is
// tried in the scene's first frame, after the loading screen, as when the loss came.
static int reload_mode(void) {
    static int m = -1;
    if (m < 0) {
        const char *v = cfg_get("REKARINA_DLSS_RELOAD");
        m = v ? atoi(v) : 0;
    }
    return m;
}
static int reload_quick;   // DEBUG-DLSSRELOAD =2: the next frame's try was given (until a creation is made)
static int reload_refused;   // DEBUG-DLSSRELOAD =3: NGX refused the last creation
// Longshot 3.2 (refs/longshot-now, its DLSS retry) tries a refused creation again only when NGX said out of GPU memory,
// never at once (600 frames later), and leaves DLSS off for any other answer until a setting changes. Ours tried
// any answer again, in the scene's first frame after a loading screen even when the refusal was a frame before it:
// the second report's loss came at such a try (bad00002, then made at the loading screen's end, then "write
// invalid at 0"). REKARINA_DLSS_RETRY_SAFE=1 (default) takes Longshot's rule for those two; =0 as before.
#define RETRY_FRAMES 600
static int retry_safe(void) {
    static int on = -1;
    if (on < 0) on = rt_knob("DLSS_RETRY_SAFE", "1");
    return on;
}
// mem: the creation was refused for want of video memory: NGX's FAIL_OutOfGPUMemory, or FSR's context refused with
// FFX_API_RETURN_ERROR_MEMORY, or with _RUNTIME_ERROR after the driver refused one of its allocations or on a card near
// its budget (vk_ffx_create_oom).
// Such a refusal is tried again after the texture cache gives memory back; any other is final until a setting changes
// (retry_safe). FSR's refusal was final too until 2.0.10: a 3 GB card, its memory over the budget by the time the scene
// came, had the native-size context of the Native AA it chose refused in four of its five runs (2.0.6 to 2.0.9), and
// the game's own picture for the rest of each session.
static void dl_pause_mem(const char *what, NgxResult r, int mem) {
    D.fails++;
    if (D.fails > DL_TRIES || !rt_knob("DLSS_RETRY", "1")) {
        dl_fail(what, r);
        return;
    }
    int s = D.fails <= 5 ? 1 << (D.fails - 1) : 30;
    D.paused = 1, D.pause_load = 0;
    D.pause_until_ns = plat_now_ns() + (uint64_t)s * 1000000000ull;
    if (reload_mode() == 2 && !reload_quick) D.pause_until_ns = plat_now_ns(), reload_quick = 1;   // DEBUG-DLSSRELOAD
    int oom = mem;
    D.pause_frame = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    D.pause_final = retry_safe() && !oom;
    if (D.pause_final) {
        rt_log("dlaa: %s failed (%08x, not an out of GPU memory answer): the game's own scaling until a DLSS setting "
               "changes", what, (unsigned)r);
        return;
    }
    vk_mem_give_back(oom ? "DLSS or FSR (out of GPU memory)" : "DLSS", 256ull << 20);
    rt_log("dlaa: %s failed (%08x%s): the game's own scaling until it is tried again in %d s or after the next loading "
           "screen (try %d of %d)", what, (unsigned)r, oom ? ", out of GPU memory" : "", s, D.fails + 1, DL_TRIES + 1);
}
static void dl_pause(const char *what, NgxResult r) {
    dl_pause_mem(what, r, ((unsigned)r & 0xFFF00000u) == 0xBAD00000u && ((unsigned)r & 0xFFFFF) == 13);
}

static void dl_resume_check(void) {   // vk_dlaa_frame, while paused
    int no_scene = perf_scene_frames_ago() >= 30;   // a loading screen (vk_texture.c)
    if (no_scene) D.pause_load = 1;
    if (D.pause_final) return;   // retry_safe: until a DLSS setting changes (vk_dlaa_frame)
    if (retry_safe() && __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) - D.pause_frame < RETRY_FRAMES) return;
    if (plat_now_ns() < D.pause_until_ns && !(D.pause_load && !no_scene)) return;
    D.paused = 0;
    rt_log("dlaa: DLSS is tried again (%s)", D.pause_load && !no_scene ? "a loading screen ended" : "its pause is over");
    D.reset = 1, D.cam_prev_ok = 0, D.jit_ok = D.jit_used = D.armed = D.done = D.gbuf = D.ended = D.up = 0;
    D.hold = 4;   // the try's frames unjittered
}

static int image2d(uint32_t w, uint32_t h, VkFormat f, VkImageUsageFlags usage, VkImage *img, VmaAllocation *mem,
                   VkImageView *view) {
    const VkCtx *c = vk_ctx();
    int depth = f == VK_FORMAT_D32_SFLOAT || f == VK_FORMAT_D24_UNORM_S8_UINT || f == VK_FORMAT_D32_SFLOAT_S8_UINT || f == VK_FORMAT_D16_UNORM;
    uint32_t fam[2] = {c->gfx_family, c->awb_family};
    VkImageCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = f,
                            .extent = {w, h, 1}, .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
                            .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = usage,
                            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
    if (c->tail_queue)   // DLSS may run on the compute queue (async_want): both families use them
        ii.sharingMode = VK_SHARING_MODE_CONCURRENT, ii.queueFamilyIndexCount = 2, ii.pQueueFamilyIndices = fam;
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, .priority = VK_PRIO_FRAME};
    if (vmaCreateImage(c->vma, &ii, &ai, img, mem, NULL) != VK_SUCCESS) return 0;
    VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = *img,
                                .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = f,
                                .subresourceRange = {depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    return vkCreateImageView(c->device, &vi, NULL, view) == VK_SUCCESS;
}

// a replaced image or view to the deferral (freed once the GPU is past every submission made or being recorded now)
static void drop_view(VkImageView v) {
    if (v) vk_defer_view(v);
}
static void drop_image(VkImage i, VmaAllocation m) {
    if (i) vk_defer_image(i, m);
}

// An evicted size's images may still be named by work the GPU has not done. vkDeviceWaitIdle covers what reached a
// queue (frame generation's work on its own queue reads this size's motion vectors: vk_dlaa_fg_inputs), not a
// submission the replay holds at a wait (vk_exec.c, queues interleaved) nor the frame being recorded: the images then
// go to the deferral, which waits for those too. A DLSS feature is released by NGX after the GPU is idle, as NGX asks.
static void size_drop(struct Size *e);
// A feature no frame will use again: released once no submission can name it (vk_dlaa_frame, 120 presents later), so
// that no wait for the GPU stops the frame.
static struct { NgxHandle *f; uint64_t at; } gone[16];
static int feat_retire(struct Size *e) {   // 1: the size holds no feature any more
    if (!e->feat) return 1;
    for (int i = 0; i < 16; i++) {
        if (gone[i].f) continue;
        gone[i].f = e->feat, gone[i].at = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) + 120, e->feat = NULL;
        return 1;
    }
    return 0;
}
static void feat_reap(void) {
    uint64_t now = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    for (int i = 0; i < 16; i++)
        if (gone[i].f && now >= gone[i].at) N.release(gone[i].f), gone[i].f = NULL;
}
static void free_size(struct Size *e) {
    const VkCtx *c = vk_ctx();
    vk_queue_lock(), vkDeviceWaitIdle(c->device), vk_queue_unlock();
    size_drop(e);
}
static void size_drop(struct Size *e) {   // the GPU done with its feature (free_size, up_live)
    VkImageView v[] = {e->out_view, e->mv_view, e->sharp_view, e->mask_view, e->chars_view[0], e->chars_view[1],
                       e->dist_view[0], e->dist_view[1], e->in_col_view, e->in_dep_view, e->out_as_light};
    for (size_t i = 0; i < sizeof v / sizeof *v; i++)
        drop_view(v[i]);
    drop_image(e->in_col, e->in_col_mem);
    drop_image(e->in_dep, e->in_dep_mem);
    drop_image(e->sharp, e->sharp_mem);
    drop_image(e->out, e->out_mem);
    drop_image(e->mv, e->mv_mem);
    drop_image(e->mask, e->mask_mem);
    for (int i = 0; i < 2; i++) {
        drop_image(e->chars[i], e->chars_mem[i]);
        drop_image(e->dist[i], e->dist_mem[i]);
    }
    if (e->feat && N.release) N.release(e->feat);
    memset(e, 0, sizeof *e);
}

// The entry for a scene and output size: its output (RGBA16F at the output size, written by DLSS, then blitted into
// the target) and motion vectors (RG16F at the scene size, render pixels), both kept in GENERAL like every image of the
// back end. the game's dynamic resolution switches between a few sizes; each keeps its feature, the least recently used
// goes for a new one.
static struct Size *size_for(VkCommandBuffer cb, uint32_t w, uint32_t h, uint32_t ow, uint32_t oh) {
    struct Size *e = NULL, *lru = &D.sizes[0];
    for (int i = 0; i < 5; i++) {
        if (D.sizes[i].w == w && D.sizes[i].h == h && D.sizes[i].ow == ow && D.sizes[i].oh == oh) return &D.sizes[i];
        if (!D.sizes[i].out && !e) e = &D.sizes[i];
        if (D.sizes[i].used < lru->used) lru = &D.sizes[i];
    }
    if (!e) {
        if (D.last == lru) D.last = NULL;
        e = lru;
        if (feat_retire(e)) size_drop(e);   // its images go to the deferral
        else free_size(e);
    }
    VkImageUsageFlags u = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                          VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    VkImageUsageFlags u8 = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    if (!image2d(ow, oh, VK_FORMAT_R16G16B16A16_SFLOAT, u, &e->out, &e->out_mem, &e->out_view) ||
        !image2d(w, h, VK_FORMAT_R16G16_SFLOAT, u | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, &e->mv, &e->mv_mem, &e->mv_view) ||
        !image2d(w, h, VK_FORMAT_R8_UNORM, u8 | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT, &e->mask, &e->mask_mem, &e->mask_view) ||
        !image2d(w, h, VK_FORMAT_R8_UNORM, u8, &e->chars[0], &e->chars_mem[0], &e->chars_view[0]) ||
        !image2d(w, h, VK_FORMAT_R8_UNORM, u8, &e->chars[1], &e->chars_mem[1], &e->chars_view[1]) ||
        !image2d(w, h, VK_FORMAT_R32_SFLOAT, u8, &e->dist[0], &e->dist_mem[0], &e->dist_view[0]) ||
        !image2d(w, h, VK_FORMAT_R32_SFLOAT, u8, &e->dist[1], &e->dist_mem[1], &e->dist_view[1]))
        return NULL;
    VkImageMemoryBarrier2 ib[7];
    VkImage im[7] = {e->out, e->mv, e->mask, e->chars[0], e->chars[1], e->dist[0], e->dist[1]};
    for (int i = 0; i < 7; i++)
        ib[i] = (VkImageMemoryBarrier2){.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                                        .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                        .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                        .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                                        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                                        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = im[i],
                                        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 7,
                           .pImageMemoryBarriers = ib};
    vkCmdPipelineBarrier2(cb, &di);
    e->w = w, e->h = h, e->ow = ow, e->oh = oh;
    return e;
}

static void full_barrier(VkCommandBuffer cb) {
    VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                           .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
                           .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(cb, &di);
}

static NgxResourceVK res_image(VkImageView v, VkImage img, VkFormat f, uint32_t w, uint32_t h, VkImageAspectFlags a,
                               int rw) {
    NgxResourceVK r;
    memset(&r, 0, sizeof r);
    r.r.img = (NgxImageView){v, img, {a, 0, 1, 0, 1}, f, w, h};
    r.type = 0;
    r.rw = rw;
    return r;
}

// ---------------------------------------------------------------- timing (REKARINA_DLAA_TIMES=1)
// GPU timestamps around the camera motion dispatch, the per-object motion pass and DLSS's evaluation, and the CPU
// time of NGX's call and of draining the recorder before it, summed and logged every TIMES_SUMMARY frames:
//   dlaa times: gpu camera motion a ms, object motion b ms, DLSS c ms (frames timed); cpu: recorder drain d ms, NGX
//   evaluate e ms, motion pass recording f ms
// Each frame takes its own slot of TIMES_SLOTS; a slot's results are read when it comes round again (by then the GPU is
// long done with it; not ready: that frame is left out).
// The timestamps are taken in every frame the upscaler runs (five a frame), the summary lines only with the knob: the
// benchmark's place lines add the upscaler's GPU time (the motion passes and the evaluation) to the game's own passes
// (vk_dlaa_bench_ms). Its GPU time a frame there counted the game's passes only, so a player's runs with DLSS's K model
// on an RTX 3050 Laptop came out 10 % slower than with E at the same "GPU ms a frame" (2026-12-09) although the
// difference was K's own time. REKARINA_DLAA_TIMES=0 takes no timestamps.
enum { T_MV0, T_MV1, T_OBJ, T_DL0, T_DL1, T_N };
#define TIMES_SLOTS 8u
#define TIMES_SUMMARY 600
static struct {
    int on;                      // -1 not read
    int log;                     // REKARINA_DLAA_TIMES=1: the summary lines
    VkQueryPool pool;
    uint32_t slot;
    int used[TIMES_SLOTS];       // the slot holds a frame's timestamps (all T_N written)
    double gpu[3];               // ms summed: camera motion, object motion, DLSS
    uint64_t frames, cpu_drain, cpu_ngx, cpu_mv;   // ns summed
} T = {.on = -1};
static uint64_t tb_ns, tb_n;     // the benchmark's: the three GPU times summed (ns), the frames, since vk_dlaa_bench_ms

static int times_on(void) {
    if (T.on < 0) {
        const char *v = cfg_get("REKARINA_DLAA_TIMES");
        T.on = !(v && *v == '0'), T.log = v && *v == '1';
        VkQueryPoolCreateInfo qi = {.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                                    .queryType = VK_QUERY_TYPE_TIMESTAMP, .queryCount = TIMES_SLOTS * T_N};
        if (T.on && vkCreateQueryPool(vk_ctx()->device, &qi, NULL, &T.pool) != VK_SUCCESS) T.on = 0;
    }
    return T.on;
}

// The upscaler's GPU time a frame (the camera's and the characters' motion passes and the evaluation of DLSS, FSR 3.1
// or FSR 1) over the frames timed since the last call, -1 with none; *name its name. The benchmark (oot_warp.c) takes
// it at the start and the end of a place's counting.
double vk_dlaa_bench_ms(const char **name) {
    uint64_t n = __atomic_exchange_n(&tb_n, 0, __ATOMIC_ACQUIRE), ns = __atomic_exchange_n(&tb_ns, 0, __ATOMIC_RELAXED);
    if (name) *name = fsr1() ? "FSR 1" : fsr3() ? "FSR 3.1" : xess() ? "XeSS" : "DLSS";
    return n ? ns / 1e6 / (double)n : -1.0;
}

static void times_mark(VkCommandBuffer cb, int which) {
    if (times_on()) vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, T.pool, T.slot * T_N + (uint32_t)which);
}

// At the start of a frame's timing (mv_pass): the slot's last results are read and it is reset.
static void times_begin(VkCommandBuffer cb) {
    if (!times_on()) return;
    T.slot = (T.slot + 1) % TIMES_SLOTS;
    if (T.used[T.slot]) {
        uint64_t q[T_N];
        if (vkGetQueryPoolResults(vk_ctx()->device, T.pool, T.slot * T_N, T_N, sizeof q, q, sizeof q[0],
                                  VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
            double ns = vk_ctx()->props.limits.timestampPeriod / 1e6;   // ticks to ms
            double a = (double)(q[T_MV1] - q[T_MV0]) * ns, b = (double)(q[T_OBJ] - q[T_MV1]) * ns;
            double d = (double)(q[T_DL1] - q[T_DL0]) * ns;
            T.gpu[0] += a, T.gpu[1] += b, T.gpu[2] += d;
            if (a >= 0 && b >= 0 && d >= 0 && a + b + d < 1000.0) {   // a frame's own times, not a wrapped counter's
                __atomic_add_fetch(&tb_ns, (uint64_t)((a + b + d) * 1e6), __ATOMIC_RELAXED);
                __atomic_add_fetch(&tb_n, 1, __ATOMIC_RELEASE);
            }
            if (++T.frames % TIMES_SUMMARY == 0 && T.log) {
                rt_log("dlaa times: gpu camera motion %.3f ms, object motion %.3f ms, DLSS %.3f ms (%llu frames timed); "
                       "cpu: recorder drain %.3f ms, NGX evaluate %.3f ms, motion pass recording %.3f ms",
                       T.gpu[0] / TIMES_SUMMARY, T.gpu[1] / TIMES_SUMMARY, T.gpu[2] / TIMES_SUMMARY,
                       (unsigned long long)T.frames, T.cpu_drain / 1e6 / TIMES_SUMMARY, T.cpu_ngx / 1e6 / TIMES_SUMMARY,
                       T.cpu_mv / 1e6 / TIMES_SUMMARY);
            }
            if (T.frames % TIMES_SUMMARY == 0) {
                T.gpu[0] = T.gpu[1] = T.gpu[2] = 0, T.cpu_drain = T.cpu_ngx = T.cpu_mv = 0;
            }
        }
    }
    T.used[T.slot] = 0;
    vkCmdResetQueryPool(cb, T.pool, T.slot * T_N, T_N);
}

// ---------------------------------------------------------------- motion vectors
// The camera's motion first (runtime/shaders/dlaa_mv.comp): this frame's scene camera block is copied out of the
// replay's uniform snapshot (vk_usnap.c, as of the submit call) into one slot of camb, last frame's stays in the other,
// and the compute pass reprojects every pixel's depth through the two (inv4 and mv_pass below). Then the per-object
// pass (vk_exec_draw.c, vk_mvobj_execute) writes the motion of whatever moves on its own over it.
static const float *pj_clean(uint64_t addr, const float *cr, float *out);   // below, with the projection jitter
#define CAM_BYTES 256u   // vec4 rows 0-15: view, view-projection (3-6), projection, inverse view
#define OCAM_BLOCK 0x3500u   // OoT's scene context block (vk_dlaa_draw)
#define OCAM_BYTES 0xb0u     // its rows 0-10: the view and the projection
#define CAM_HOLD 8           // play frames in a row without a camera that hold the last one (mv_pass)
_Static_assert(sizeof D.views[0].bytes == OCAM_BYTES, "a view's saved bytes are the block's first OCAM_BYTES");

// The frame's scene contexts (D.views, D.cam_addr): the threads that record draws add to them (vk_dlaa_draw), the
// evaluation reads and resets them.
static char views_lock;
static void views_take(void) {
    while (__atomic_test_and_set(&views_lock, __ATOMIC_ACQUIRE)) _mm_pause();
}
static void views_give(void) { __atomic_clear(&views_lock, __ATOMIC_RELEASE); }

static void views_reset(void) {
    views_take();
    D.cam_addr = 0, D.nviews = 0, D.sd_same = D.sd_other = 0, D.nalt = 0;
    views_give();
}

// The bytes a draw saw of the scene context at addr; 0 when none was kept.
static int views_saved(uint64_t addr, float *out) {
    int ok = 0;
    views_take();
    for (int i = 0; i < D.nviews && !ok; i++)
        if (D.views[i].addr == addr && D.views[i].have) memcpy(out, D.views[i].bytes, OCAM_BYTES), ok = 1;
    views_give();
    return ok;
}
#define CAM_BLOCK 0x940u   // the whole block, kept for the per-object motion pass's vertex shaders (vk_exec_draw.c)
#define CAM_SLOT 0xa00u    // camb slot stride
#define MVM_SLOTS 16u      // frames the GPU may still be reading the reprojection blocks of

// dlaa_mv.comp's push constants in its layout (std430: dz at offset 32)
typedef struct {
    float size[2], jitter[2], bias, prev_ok, zfit, zprev_ok;
    float dz[4];   // the projection's [2][2], [2][3], [3][2], [3][3]
    float zmask;
} MvPush;

static int mv_init(void) {
    if (D.mv_ok >= 0) return D.mv_ok;
    D.mv_ok = 0;
    const VkCtx *c = vk_ctx();
    VkDescriptorSetLayoutBinding b[10] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {2, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {3, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {6, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {7, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {8, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {9, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}};
    VkDescriptorSetLayoutCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                           .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                           .bindingCount = 10, .pBindings = b};
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(MvPush)};
    VkSamplerCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_NEAREST,
                              .minFilter = VK_FILTER_NEAREST, .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
                              .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE};
    VkShaderModuleCreateInfo mi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sizeof dlaa_mv_spv,
                                   .pCode = dlaa_mv_spv};
    VkShaderModule m = VK_NULL_HANDLE;
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = 2 * CAM_SLOT,
                             .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    if (vkCreateDescriptorSetLayout(c->device, &dci, NULL, &D.mv_dsl) != VK_SUCCESS) goto fail;
    VkBufferCreateInfo mbi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = MVM_SLOTS * 2 * CAM_BYTES,
                              .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT};
    VmaAllocationCreateInfo mai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                                   .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                                            VMA_ALLOCATION_CREATE_MAPPED_BIT};
    VmaAllocationInfo minfo;
    if (vmaCreateBuffer(c->vma, &mbi, &mai, &D.mvm, &D.mvm_mem, &minfo) != VK_SUCCESS) goto fail;
    D.mvm_map = minfo.pMappedData;
    VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                     .pSetLayouts = &D.mv_dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
    if (vkCreatePipelineLayout(c->device, &li, NULL, &D.mv_layout) != VK_SUCCESS ||
        vkCreateSampler(c->device, &si, NULL, &D.mv_samp) != VK_SUCCESS ||
        vkCreateShaderModule(c->device, &mi, NULL, &m) != VK_SUCCESS ||
        vmaCreateBuffer(c->vma, &bi, &ai, &D.camb, &D.camb_mem, NULL) != VK_SUCCESS)
        goto fail;
    VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m, .pName = "main"},
                                      .layout = D.mv_layout};
    VkResult r = vk_create_compute(c->device, VK_NULL_HANDLE, &ci, &D.mv_pipe);
    vkDestroyShaderModule(c->device, m, NULL);
    if (r != VK_SUCCESS) goto fail;
    return D.mv_ok = 1;
fail:
    rt_log("dlaa: the motion-vector pass could not be set up: DLAA runs with zero motion");
    return 0;
}

// The reprojection from this frame's clip space to last frame's, last * inverse(this), in double precision: the shader
// took each pixel back to world space through a float inverse of the view-projection, and with the game's world
// coordinates in the thousands and its far plane the result was noise of a fraction of a pixel and more on distant
// surfaces, which DLSS followed into a shimmer like heat haze (roofs and trees, most of all in the upscaling modes).
// The shader is unchanged: its "this frame" block gets the identity and its "last frame" block this matrix, so it
// applies just the one matrix to each pixel. A still camera gives the identity, and zero motion exactly.
static int inv4(const double m[16], double o[16]) {
    double a[4][8];
    for (int r = 0; r < 4; r++)
        for (int k = 0; k < 8; k++) a[r][k] = k < 4 ? m[r * 4 + k] : (k - 4 == r);
    for (int col = 0; col < 4; col++) {
        int piv = col;
        for (int r = col + 1; r < 4; r++)
            if (fabs(a[r][col]) > fabs(a[piv][col])) piv = r;
        if (fabs(a[piv][col]) < 1e-300) return 0;
        for (int k = 0; k < 8; k++) { double t = a[col][k]; a[col][k] = a[piv][k]; a[piv][k] = t; }
        double d = a[col][col];
        for (int k = 0; k < 8; k++) a[col][k] /= d;
        for (int r = 0; r < 4; r++)
            if (r != col) {
                double f = a[r][col];
                for (int k = 0; k < 8; k++) a[r][k] -= f * a[col][k];
            }
    }
    for (int r = 0; r < 4; r++)
        for (int k = 0; k < 4; k++) o[r * 4 + k] = a[r][k + 4];
    return 1;
}

// OoT's camera from its scene context block (vk_dlaa_draw): its scene vertex shaders take the world position to
// the camera through rows 0-2 (a 3x4 view) and then to clip space through rows 7-10 (the projection, 4x4), so the
// view-projection is rows 7-10 times rows 0-2.
static void ocam_vp(const float *v, double out[16]) {
    const float *P = v + 7 * 4;
    double V[16] = {v[0], v[1], v[2], v[3], v[4], v[5], v[6], v[7], v[8], v[9], v[10], v[11], 0, 0, 0, 1};
    for (int r = 0; r < 4; r++)
        for (int k = 0; k < 4; k++) {
            double acc = 0;
            for (int j = 0; j < 4; j++) acc += (double)P[r * 4 + j] * V[j * 4 + k];
            out[r * 4 + k] = acc;
        }
}

// A camera cut: a cutscene's next shot, or a turn or jump no history can follow. The reprojection alone never says so
// (inv4 fails only on a singular matrix), so DLSS, FSR and frame generation kept the last shot's history and moved it
// along as if the camera had flown there: a ghost of the last shot over the first frames of the next, and a generated
// frame that mixed both. The test (after the Longshot project's camera cut, read for its rule; our code): 75 points of
// this frame's view, 5 x 5 across the screen at 2, 8 and 32 units from the camera (the game's units are metres), are
// taken to last frame's screen through its view-projection. A point is seen when it lands on that screen at about the
// same depth (its clip w within 1.25 times). Fewer than 15 seen: a cut. Longshot measured this game's camera with the
// same points: a cutscene's next shot leaves 0 to 5 seen; the quick swing behind the hero (up to 60 degrees a frame)
// 25 to 36; a walk, a side step and the hookshot's pull nearly all. A cut is a turn of more than about 65 degrees in one
// frame or a jump of about 8 m along the view. cur_inv is the inverse of cur. REKARINA_DLSS_CUT=0: no test.
static int camera_cut(const double prev[16], const double cur[16], const double cur_inv[16], int *seen_out) {
    // the camera's centre: the one point the view-projection takes to (0, 0, z, 0)
    double c4[4];
    for (int r = 0; r < 4; r++) c4[r] = cur_inv[r * 4 + 2];
    *seen_out = -1;
    if (fabs(c4[3]) < 1e-12) return 0;   // no centre (not a perspective view): no test
    double C[3] = {c4[0] / c4[3], c4[1] / c4[3], c4[2] / c4[3]};
    static const double grid[5] = {-0.8, -0.4, 0.0, 0.4, 0.8}, dist[3] = {2.0, 8.0, 32.0};
    int seen = 0, tested = 0;
    for (int gy = 0; gy < 5; gy++)
        for (int gx = 0; gx < 5; gx++) {
            // a point of this pixel's ray: the middle of the depth range in every depth convention
            double n[4] = {grid[gx], grid[gy], 0.5, 1.0}, a[4];
            for (int r = 0; r < 4; r++) a[r] = cur_inv[r * 4] * n[0] + cur_inv[r * 4 + 1] * n[1] + cur_inv[r * 4 + 2] * n[2] + cur_inv[r * 4 + 3];
            if (fabs(a[3]) < 1e-12) continue;
            double dir[3] = {a[0] / a[3] - C[0], a[1] / a[3] - C[1], a[2] / a[3] - C[2]};
            double len = sqrt(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
            if (!(len > 1e-9)) continue;
            for (int k = 0; k < 3; k++) {
                double X[4] = {C[0] + dir[0] / len * dist[k], C[1] + dir[1] / len * dist[k], C[2] + dir[2] / len * dist[k], 1.0};
                double wc = cur[12] * X[0] + cur[13] * X[1] + cur[14] * X[2] + cur[15];
                if (!(wc > 1e-6)) continue;   // behind this camera (the ray's point was): not a test of the old one
                tested++;
                double px = prev[0] * X[0] + prev[1] * X[1] + prev[2] * X[2] + prev[3];
                double py = prev[4] * X[0] + prev[5] * X[1] + prev[6] * X[2] + prev[7];
                double pw = prev[12] * X[0] + prev[13] * X[1] + prev[14] * X[2] + prev[15];
                if (pw > 1e-6 && fabs(px) <= pw && fabs(py) <= pw && pw <= wc * 1.25 && pw * 1.25 >= wc) seen++;
            }
        }
    *seen_out = seen;
    return tested >= 60 && seen * 5 < tested;   // under a fifth (15 of 75)
}

// For the shadow mask's temporal filter (vk_maskfilter.c): the same view-projection and inverse.
void vk_dlaa_ocam_vp(const float *rows, double out[16]) { ocam_vp(rows, out); }
int vk_dlaa_inv4(const double m[16], double out[16]) { return inv4(m, out); }

// Frame generation's camera (vk_dlaa_fg_camera) from the OoT block: the projection is rows 7-10, the view rows 0-2
// (rows: right, up, back; the camera looks down -z), m the reprojection from this frame's clip space to last frame's.
// Each matrix is handed out transposed, for row vectors.
static void fg_store(float out[16], const double m[16]) {
    for (int r = 0; r < 4; r++)
        for (int k = 0; k < 4; k++) out[r * 4 + k] = (float)m[k * 4 + r];
}
static void fg_camera(const float *v, const double m[16]) {
    double P[16], Pi[16], mi[16];
    for (int i = 0; i < 16; i++) P[i] = v[28 + i];
    if (!inv4(P, Pi) || !inv4(m, mi)) return;
    VkDlaaCamera *c = &D.fg_cam;
    fg_store(c->view_to_clip, P), fg_store(c->clip_to_view, Pi);
    fg_store(c->clip_to_prev_clip, m), fg_store(c->prev_clip_to_clip, mi);
    for (int i = 0; i < 3; i++) {
        c->right[i] = v[i], c->up[i] = v[4 + i], c->fwd[i] = -v[8 + i];
        // the position: -R^T t, R the view's 3x3 and t its last column
        c->pos[i] = -(v[i] * v[3] + v[4 + i] * v[7] + v[8 + i] * v[11]);
    }
    {   // DEBUG-CAMLOG: REKARINA_CAMLOG=1: each frame's camera direction (yaw from +z toward +x, pitch up, degrees) and
        // position, from the view matrix (how the camera answers input: docs/oot-notes.md, "The mouse camera, raw")
        static int on = -1;
        if (on < 0) on = cfg_get("REKARINA_CAMLOG") != NULL;
        if (on)
            rt_log("CAMLOG %llu %.4f %.4f %.3f %.3f %.3f t %.3f", (unsigned long long)__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED),
                   atan2(c->fwd[0], c->fwd[2]) * 57.29578, asin(fmax(-1.0, fmin(1.0, c->fwd[1]))) * 57.29578, c->pos[0], c->pos[1], c->pos[2],
                   plat_now_ns() / 1e6);
    }
    c->fov_y = P[5] != 0 ? 2.0f * (float)atan(1.0 / fabs(P[5])) : 1.0f;
    c->aspect = P[0] != 0 ? (float)fabs(P[5] / P[0]) : 1.777f;
    D.fg_cam_ok = D.fg_cam_any = 1;
}

// The pass, recorded through the recorder like the replay's own commands. 0: no camera this frame (the vectors stay
// zero and DLSS starts a new history). bias > 0 with this frame's G-buffer classes (D.ids) also writes e->mask, the
// bias mask (dlaa_mv.comp); *masked says whether it did.
static int mv_pass(VkExec *ex, struct Size *e, VkImageView zv, float jx, float jy, float bias, int *masked) {
    *masked = 0;
    VkCommandBuffer cb = ex->cb;
    uint32_t w = e->w, h = e->h;
    // A frame whose scene went into another depth target of its size alone (vk_dlaa_draw): the scene context most of
    // those draws bound. REKARINA_DLAA_CAM_ALT=0: such a frame has no camera, as before (a test).
    static int alt_on = -1;
    if (alt_on < 0) alt_on = rt_knob("DLAA_CAM_ALT", "1");
    if (alt_on && !D.cam_addr && !D.sd_same && D.nalt) {
        views_take();
        int best = 0;
        for (int k = 1; k < D.nalt; k++)
            if (D.alt_n[k] > D.alt_n[best]) best = k;
        D.cam_addr = D.alt_addr[best], D.cam_size = OCAM_BLOCK, D.cam_vp = 0;
        views_give();
        if (D.cam_alt++ < 8)
            rt_log("dlaa: the camera at frame %llu from the scene drawn into another depth target of its size (%llu so far)",
                   (unsigned long long)__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED), (unsigned long long)D.cam_alt);
    }
    VkDescriptorBufferInfo cam;
    int found = D.cam_addr && vk_usnap_find(D.cam_addr, D.cam_size == OCAM_BLOCK ? OCAM_BYTES : D.cam_size, 4, &cam);
    // OoT's camera is only read here (the shader gets the matrices from D.mvm): a block the snapshot lost since its draws
    // (a later write into its range drops the copy, vk_usnap_drop) is taken as a draw of it saw it
    float saved[OCAM_BYTES / 4];
    int have_saved = !found && D.cam_addr && D.cam_size == OCAM_BLOCK && views_saved(D.cam_addr, saved);
    {   // DEBUG-CAMDROP: REKARINA_DLAA_CAM_DROP=<n>: every n-th evaluation takes no camera, as if the snapshot had lost it,
        // so a test run reaches the camera hold below (CAM_HOLD) on demand: such frames come only now and then in play
        static int drop = -1;
        static uint64_t drop_evals;
        if (drop < 0) {
            const char *v = cfg_get("REKARINA_DLAA_CAM_DROP");
            drop = v ? atoi(v) : 0;
            if (drop > 0) rt_log("dlaa: DEBUG every %d-th evaluation without a camera (REKARINA_DLAA_CAM_DROP)", drop);
        }
        if (drop > 0 && D.cam_addr && ++drop_evals % (uint64_t)drop == 0) found = have_saved = 0;
    }
    if (!mv_init() || !D.cam_addr || (!found && !have_saved)) {
        D.mv_none++;
        if (!D.cam_addr) D.cam_none_seen++;
        else if (!found) D.cam_none_snap++;
        // A play frame without a camera holds the last one (CAM_HOLD): zero motion and the history kept, for DLSS and
        // for frame generation (its camera the last one, not moved). A new history there cost two in a row, this
        // frame's and the next one's, which had no camera before it: a player's RTX 5090 at 120 fps (2.0.10-rc.2, DLSS
        // Quality, DLSS-G 2x) lost a frame without a camera every few seconds at the Market, 19 in 14400, and saw each
        // as a hitch, the picture's sharpness starting over and generation leaving its frames out. Zero motion is right
        // where the game drew no scene (the picture is the last one) and close where it did: one frame's camera motion.
        static int hold_on = -1;
        if (hold_on < 0) hold_on = rt_knob("DLAA_CAM_HOLD", "1");
        int hold = hold_on && D.mv_ok == 1 && D.cam_prev_ok && D.fg_cam_any && D.cam_held < CAM_HOLD;
        if (D.cam_none_seen + D.cam_none_snap <= 8 && (!D.cam_addr || !found))
            rt_log("dlaa: no camera at frame %llu: %s (%llu such frames; scenes begun before the last frame's present %llu; "
                   "since the last evaluation draws into the scene depth %s, into another depth of a scene's width %s): %s",
                   (unsigned long long)__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED),
                   !D.cam_addr ? "no draw into the scene depth bound a scene context since the last reset"
                               : "the scene context's copy left the snapshot and no draw's copy was kept",
                   (unsigned long long)(D.cam_none_seen + D.cam_none_snap), (unsigned long long)D.cam_early,
                   D.sd_same ? "yes" : "no", D.sd_other ? "yes" : "no",
                   hold ? "the last camera held, zero motion, the history kept (REKARINA_DLAA_CAM_HOLD)" : "a new history");
        e->chars_ok = e->dist_ok = 0;
        if (hold) {
            // the last camera stays the previous one (cam_prev, cam_slot); frame generation gets it unmoved
            D.cam_held++, D.cam_holds++;
            VkDlaaCamera *c = &D.fg_cam;
            for (int i = 0; i < 16; i++) c->clip_to_prev_clip[i] = c->prev_clip_to_clip[i] = (i % 5 == 0) ? 1.0f : 0.0f;
            D.fg_cam_ok = 1;
            return 2;
        }
        D.cam_prev_ok = 0, D.fg_cam_ok = 0;
        return 0;
    }
    D.cam_held = 0;
    if (have_saved && D.cam_saved++ < 8)
        rt_log("dlaa: the camera at frame %llu from a draw's copy: the snapshot lost the scene context %#llx (%llu so far)",
               (unsigned long long)__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED), (unsigned long long)D.cam_addr,
               (unsigned long long)D.cam_saved);
    // this frame's view-projection as the snapshot holds it, for the reprojection; kept as last frame's for the next
    const float *cr = have_saved ? saved
                      : D.cam_size == OCAM_BLOCK ? (const float *)vk_usnap_bytes(D.cam_addr, OCAM_BYTES)
                                                 : (const float *)vk_usnap_bytes(D.cam_addr + D.cam_vp, 64);
    double cur_vp[16], m[16], ci[16];
    int have_m = 0;
    float clean[OCAM_BYTES / 4];
    if (cr && D.cam_size == OCAM_BLOCK) cr = pj_clean(D.cam_addr, cr, clean);
    {   // DEBUG-CAMLOG: REKARINA_DLAA_CAMLOG=1: the camera block's rows 0-10 and the depth convention, a few times
        static int on = -1;
        if (on < 0) on = rt_knob("DLAA_CAMLOG", "0");
        if (on && cr && D.cam_size == OCAM_BLOCK && (D.evals == 300 || D.evals == 301 || D.evals == 900)) {
            rt_log("CAMLOG eval %llu addr %#llx scene %ux%u depth format %d depth_minus_w %d", (unsigned long long)D.evals,
                   (unsigned long long)D.cam_addr, w, h, (int)D.depth.format, nvn_depth_minus_w());
            for (int r = 0; r < 11; r++)
                rt_log("CAMLOG row %2d: %14.7g %14.7g %14.7g %14.7g", r, cr[r * 4], cr[r * 4 + 1], cr[r * 4 + 2], cr[r * 4 + 3]);
        }
    }
    if (cr && D.cam_size == OCAM_BLOCK) ocam_vp(cr, cur_vp);
    else if (cr)
        for (int i = 0; i < 16; i++) cur_vp[i] = cr[i];
    if (cr) {
        if (D.cam_prev_ok && inv4(cur_vp, ci)) {
            for (int r = 0; r < 4; r++)
                for (int k = 0; k < 4; k++) {
                    double v = 0;
                    for (int j = 0; j < 4; j++) v += D.cam_prev[r * 4 + j] * ci[j * 4 + k];
                    m[r * 4 + k] = v;
                }
            have_m = 1;
            static int cut_on = -1;
            if (cut_on < 0) cut_on = rt_knob("DLSS_CUT", "1");
            int seen;
            if (cut_on && camera_cut(D.cam_prev, cur_vp, ci, &seen)) {   // a new shot: zero motion, a new history
                have_m = 0;
                if (D.cuts++ < 40)
                    rt_log("dlaa: a camera cut at frame %llu (%d of 75 points of the view were on the last frame's screen): "
                           "the temporal history starts again (REKARINA_DLSS_CUT)",
                           (unsigned long long)__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED), seen);
            }
        }
    }
    D.fg_cam_ok = 0;
    if (cr && have_m && D.cam_size == OCAM_BLOCK) fg_camera(cr, m);
    int s = D.cam_slot, had_prev = D.cam_prev_ok;
    if (D.cam_size == CAM_BLOCK) {   // the whole block, for the per-object motion pass (the deferred engine's only)
        VkBufferCopy bc = {cam.offset, (VkDeviceSize)s * CAM_SLOT, CAM_BLOCK};
        vkCmdCopyBuffer(cb, cam.buffer, D.camb, 1, &bc);
        full_barrier(cb);
    }
    D.cam_slot ^= 1, D.cam_prev_ok = cr != NULL;
    double prev_vp[16];   // (last frame's, for the characters' motion: vk_actor_record)
    memcpy(prev_vp, D.cam_prev, sizeof prev_vp);
    if (cr) memcpy(D.cam_prev, cur_vp, sizeof cur_vp);
    if (!had_prev || !have_m) {   // nothing to reproject into: zero motion, new history
        e->chars_ok = e->dist_ok = 0;
        return 0;
    }
    VkDescriptorImageInfo zi = {D.mv_samp, zv, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo oi = {VK_NULL_HANDLE, e->mv_view, VK_IMAGE_LAYOUT_GENERAL};
    uint32_t ms = D.mvm_slot++ % MVM_SLOTS;
    float *blk = (float *)(D.mvm_map + (size_t)ms * 2 * CAM_BYTES);   // rows 3-6 of each block are read
    memset(blk, 0, 2 * CAM_BYTES);
    for (int r = 0; r < 4; r++)
        for (int k = 0; k < 4; k++)
            blk[12 + r * 4 + k] = r == k ? 1.0f : 0.0f, blk[64 + 12 + r * 4 + k] = (float)m[r * 4 + k];
    vmaFlushAllocation(vk_ctx()->vma, D.mvm_mem, (VkDeviceSize)ms * 2 * CAM_BYTES, 2 * CAM_BYTES);
    VkDescriptorBufferInfo cur = {D.mvm, (VkDeviceSize)ms * 2 * CAM_BYTES, CAM_BYTES};
    VkDescriptorBufferInfo prev = {D.mvm, (VkDeviceSize)ms * 2 * CAM_BYTES + CAM_BYTES, CAM_BYTES};
    // The class mask needs the G-buffer at the scene size; otherwise bindings 4-7 get the mask images as stand-ins
    // (the shader returns before reading them with bias 0).
    const VkExecTarget *ids = &D.ids;
    int use = bias > 0 && D.ids_ok && ids->image && ids->width == w && ids->height == h && !ids->is3d;
    VkImageView iv = use ? vk_exec_target_view(ids->img, ids->format, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT,
                                               ids->level, ids->base_layer, 1, 0)
                         : e->mask_view;
    int cur_c = e->chars_cur;
    VkDescriptorImageInfo ii = {D.mv_samp, iv, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo mki = {VK_NULL_HANDLE, e->mask_view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo cpi = {VK_NULL_HANDLE, e->chars_view[cur_c ^ 1], VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo coi = {VK_NULL_HANDLE, e->chars_view[cur_c], VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo dpi = {VK_NULL_HANDLE, e->dist_view[e->dist_cur ^ 1], VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo doi = {VK_NULL_HANDLE, e->dist_view[e->dist_cur], VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet wr[10] = {
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &zi},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &oi},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &cur},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, .pBufferInfo = &prev},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 4, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ii},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 5, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &mki},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 6, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &cpi},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 7, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &coi},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 8, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &dpi},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 9, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &doi}};
    times_begin(cb);
    times_mark(cb, T_MV0);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, D.mv_pipe);
    rec_push(vk_pipeline_push_fn(), cb, VK_PIPELINE_BIND_POINT_COMPUTE, D.mv_layout, 0, 10, wr);
    // The depth check (dlaa_mv.comp, depth_prev) where nothing else gives characters their own motion: OoT's frame,
    // which has neither the per-object pass nor the class buffer. Its distances take the projection's depth terms from
    // rows 7-10 of the scene context (ocam_vp). REKARINA_DLAA_ZFIT=0 (test): the camera's motion alone, as before.
    static int zfit_on = -1;
    if (zfit_on < 0) zfit_on = rt_knob("DLAA_ZFIT", "1");
    int zfit = zfit_on && !use && cr && D.cam_size == OCAM_BLOCK;
    MvPush pc = {{(float)w, (float)h}, {jx, jy}, use ? bias : 0.0f, use && e->chars_ok ? 1.0f : 0.0f,
                 zfit ? 1.0f : 0.0f, zfit && e->dist_ok ? 1.0f : 0.0f,
                 {zfit ? cr[38] : 0.0f, zfit ? cr[39] : 0.0f, zfit ? cr[42] : 0.0f, zfit ? cr[43] : 0.0f},
                 zfit ? bias : 0.0f};
    vkCmdPushConstants(cb, D.mv_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);
    full_barrier(cb);
    times_mark(cb, T_MV1);
    vk_mvcheck_camera(cb, e->mv, w, h, jx, jy);   // REKARINA_MV_CHECK (test)
    // the characters' own motion over the camera's (vk_exec_draw.c, per-object motion)
    uint64_t c0 = T.on > 0 ? kern_now_ns() : 0;
    if (D.cam_size == CAM_BLOCK && vk_mvobj_execute(ex, D.cam_addr, e->mv_view, zv, D.depth.format, w, h)) full_barrier(cb);
    // the characters' own motion in OoT's frame (vk_actor.c), which also clears the depth check's mask on them
    if (zfit && vk_actor_record(cb, e->mv_view, e->mask_view, zv, w, h, cur_vp, prev_vp, jx, jy)) full_barrier(cb);
    if (T.on > 0) T.cpu_mv += kern_now_ns() - c0;
    times_mark(cb, T_OBJ);
    if (T.on > 0) T.used[T.slot] = 1;   // the DLSS marks follow in evaluate
    vk_mvcheck_final(cb, ex->fence, e->mv, D.color.image, D.color.format, D.color.level, D.color.base_layer, w, h, jx, jy);
    D.mv_frames++;
    if (use) e->chars_cur ^= 1, e->chars_ok = 1, D.masked++;
    else e->chars_ok = 0;
    if (zfit && bias > 0) D.masked++;
    e->dist_cur ^= 1, e->dist_ok = zfit;
    e->dist_far = 0.0f;
    if (zfit) {   // dlaa_mv.comp dist() at both ends of ndc depth: the farther one is the sky's, unless it is infinite
        double fz[2];
        int inf = 0;
        for (int k = 0; k < 2; k++) {
            double zn = k ? 1.0 : -1.0, den = (double)cr[42] * zn - cr[38];
            fz[k] = fabs(den) < 1e-12 ? 1e30 : fabs(((double)cr[39] - (double)cr[43] * zn) / den);
            if (fz[k] >= 1e7) inf = 1;
        }
        if (!inf) e->dist_far = (float)(fz[0] > fz[1] ? fz[0] : fz[1]);
    }
    *masked = use || (zfit && bias > 0);
    return 1;
}

// Last frame's camera block for the per-object motion pass, recorded before this frame's mv_pass: that pass writes
// this frame's into slot cam_slot and leaves the other slot, last frame's, as it is. 0: none (no history).
int vk_dlaa_prev_camera(VkDescriptorBufferInfo *out, float jitter[2]) {
    if (!dl_active() || !D.cam_prev_ok || !D.camb) return 0;
    if (D.cam_size != CAM_BLOCK) return 0;   // the per-object pass knows the deferred engine's block only
    *out = (VkDescriptorBufferInfo){D.camb, (VkDeviceSize)(D.cam_slot ^ 1) * CAM_SLOT, CAM_BLOCK};
    jitter[0] = D.jit_ok ? D.jx : 0.0f, jitter[1] = D.jit_ok ? D.jy : 0.0f;
    return 1;
}

// ---------------------------------------------------------------- reactive mask
// Particles, smoke, sparks and other transparents have no motion vectors of their own: the motion image holds the
// surface's behind them, and DLSS carried their old colour along that surface (trails behind sparks, smoke smeared
// with the camera). DLSS takes a mask of where to trust this frame's colour over the history (NGX
// "DLSS.Input.Bias.Current.Color.Mask"). It is made from the picture itself, at no cost on the CPU: the light target is
// copied when the transparents start (the pass that arms DLAA, vk_dlaa_pass) and compared with what DLSS gets
// (runtime/dlaa_mask_spv.h, tools/make_dlaa_mask.py): the share of a pixel's colour that changed, from MASK_THR on,
// times MASK_GAIN. Off by default (REKARINA_DLSS_REACTIVE=1 turns it on, REKARINA_DLAA_MASKDEBUG=1 shows the mask instead of
// the picture): the pass that arms also draws the sky and blended fog layers over the solid scene, and the mask
// covered the sky, sunlit trees and roofs and a wide fog region besides the particles (seen with MASKDEBUG at 19:45 in
// the first save), where DLSS would give up its anti-aliasing. It needs the particle draws alone (drawn again into the
// mask, like the motion draws) before it can be on. In the upscaling modes the light target DLSS reads also holds the
// bloom by then; the copy would have to be compared at the end of the scene instead.
#include "dlaa_mask_spv.h"
#define MASK_THR 0.1f
#define MASK_GAIN 2.5f
#define SNAPS 3

static struct {
    struct Snap {                // per light target size and format: its copy at arming, and the mask
        uint32_t w, h;
        VkFormat f;
        VkImage before, mask;
        VmaAllocation before_mem, mask_mem;
        VkImageView before_view, mask_view;
        uint64_t used;
    } s[SNAPS];
    struct Snap *cur;            // this frame's copy, NULL: none
    VkDescriptorSetLayout dsl;
    VkPipelineLayout layout;
    VkPipeline pipe;
    int ok, knob;                // ok: -1 not built, 0 failed, 1 ready; knob: -1 not read
    uint64_t made, missed;       // frames with a mask; frames DLSS ran without the copy
} R = {.ok = -1, .knob = -1};

static int mask_init(void) {
    if (R.knob < 0) R.knob = rt_knob("DLSS_REACTIVE", "0");
    if (!R.knob) return 0;
    if (R.ok >= 0) return R.ok;
    R.ok = 0;
    const VkCtx *c = vk_ctx();
    VkDescriptorSetLayoutBinding b[3] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}};
    VkDescriptorSetLayoutCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                           .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                           .bindingCount = 3, .pBindings = b};
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
    VkShaderModuleCreateInfo mi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sizeof dlaa_mask_spv,
                                   .pCode = dlaa_mask_spv};
    VkShaderModule m = VK_NULL_HANDLE;
    if (vkCreateDescriptorSetLayout(c->device, &dci, NULL, &R.dsl) != VK_SUCCESS) goto fail;
    VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                     .pSetLayouts = &R.dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
    if (vkCreatePipelineLayout(c->device, &li, NULL, &R.layout) != VK_SUCCESS ||
        vkCreateShaderModule(c->device, &mi, NULL, &m) != VK_SUCCESS)
        goto fail;
    VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m, .pName = "main"},
                                      .layout = R.layout};
    VkResult r = vk_create_compute(c->device, VK_NULL_HANDLE, &ci, &R.pipe);
    vkDestroyShaderModule(c->device, m, NULL);
    if (r != VK_SUCCESS) goto fail;
    return R.ok = 1;
fail:
    rt_log("dlaa: the reactive mask pass could not be set up: DLSS runs without it");
    return 0;
}

static void free_snap(struct Snap *s) {   // a fourth size: the evicted images may still be in flight (free_size)
    drop_view(s->before_view);
    drop_view(s->mask_view);
    drop_image(s->before, s->before_mem);
    drop_image(s->mask, s->mask_mem);
    memset(s, 0, sizeof *s);
}

static struct Snap *snap_for(VkCommandBuffer cb, uint32_t w, uint32_t h, VkFormat f) {
    static uint64_t tick;
    struct Snap *e = NULL, *lru = &R.s[0];
    for (int i = 0; i < SNAPS; i++) {
        if (R.s[i].w == w && R.s[i].h == h && R.s[i].f == f) return R.s[i].used = ++tick, &R.s[i];
        if (!R.s[i].before && !e) e = &R.s[i];
        if (R.s[i].used < lru->used) lru = &R.s[i];
    }
    if (!e) free_snap(e = lru);
    VkImageUsageFlags u = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (!image2d(w, h, f, u, &e->before, &e->before_mem, &e->before_view) ||
        !image2d(w, h, VK_FORMAT_R8_UNORM, u | VK_IMAGE_USAGE_STORAGE_BIT, &e->mask, &e->mask_mem, &e->mask_view)) {
        free_snap(e);
        return NULL;
    }
    VkImageMemoryBarrier2 ib[2];
    VkImage im[2] = {e->before, e->mask};
    for (int i = 0; i < 2; i++)
        ib[i] = (VkImageMemoryBarrier2){.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                                        .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                        .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                        .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                                        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                                        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = im[i],
                                        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 2,
                           .pImageMemoryBarriers = ib};
    vkCmdPipelineBarrier2(cb, &di);
    e->w = w, e->h = h, e->f = f, e->used = ++tick;
    return e;
}

// At arming: the light target as it is before the transparents, outside any pass.
static void mask_snapshot(VkExec *ex) {
    R.cur = NULL;
    if (mask_init() <= 0) return;
    const VkExecTarget *t = &D.color;
    struct Snap *s = snap_for(ex->cb, t->width, t->height, t->format);
    if (!s) return;
    vk_exec_barrier(ex);
    VkImageCopy c = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, t->level, t->base_layer, 1},
                     .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .extent = {t->width, t->height, 1}};
    vkCmdCopyImage(ex->cb, t->image, VK_IMAGE_LAYOUT_GENERAL, s->before, VK_IMAGE_LAYOUT_GENERAL, 1, &c);
    full_barrier(ex->cb);
    ex->recorded += 2;
    R.cur = s;
}

// Before DLSS: the mask from the copy and the light target (view cv). NULL: none this frame.
static struct Snap *mask_pass(VkCommandBuffer cb, VkImageView cv, uint32_t w, uint32_t h) {
    struct Snap *s = R.cur;
    R.cur = NULL;
    if (mask_init() <= 0) return NULL;
    if (!s || s->w != w || s->h != h || s->f != D.color.format) return R.missed++, NULL;
    VkDescriptorImageInfo bi = {D.mv_samp, s->before_view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo ai = {D.mv_samp, cv, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo mi = {VK_NULL_HANDLE, s->mask_view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet wr[3] = {
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &bi},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ai},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &mi}};
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, R.pipe);
    rec_push(vk_pipeline_push_fn(), cb, VK_PIPELINE_BIND_POINT_COMPUTE, R.layout, 0, 3, wr);
    float pc[4] = {(float)w, (float)h, MASK_THR, MASK_GAIN};
    vkCmdPushConstants(cb, R.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc);
    vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);
    full_barrier(cb);
    R.made++;
    return s;
}

// ---------------------------------------------------------------- jitter
// The scene's draws (every pass drawing with the scene depth, until the DLAA point) have their viewport moved by a
// sub-pixel Halton(2,3) offset, which shifts what they rasterise as a jittered projection would; full-screen passes
// that shade by window position are unaffected. Jitter only follows a frame DLSS ran on: a jittered frame that DLSS
// does not resolve shakes on screen, so a missed DLAA point stops the jitter for a second.
// ---------------------------------------------------------------- scene jitter in guest memory (REKARINA_DLAA_PJITTER=2)
// OoT's frame has no jitter of its own, and DLSS without one repeats the same sample of every pixel while the camera
// stands: the picture goes soft, and sharp again at the next camera motion (the "sharpness jump" in dialogues).
// The game copies its camera into many uniform blocks, each renderer its own: the scene context (0x3500 bytes at c3:
// view rows 0-2, view-projection rows 3-6, projection rows 7-10, more copies further down), a 0x3c0-byte view block with
// the projection and its inverse, 0x210-byte blocks with the six matrices transposed (characters, water, particles),
// 0x700-byte blocks of the mesh stages with the view-projection, and others. A jitter in one of them moves one part of
// the picture: the scene context alone left the water, the fog sheets and the characters where they were, and DLSS,
// told that everything had moved, drew a grid over them.
// So the offset goes into every copy, in the game's own memory, before the submission that draws the scene takes its
// uniform and mirror copies: the scan below lists the submission's uniform blocks and finds the frame's camera (the
// scene context of a draw into a D32F depth target of the scene's size); every 16 floats equal to that camera's
// projection, view-projection or one of their inverses, as stored or transposed, get the offset in the form their
// kind takes (J M for a matrix that ends in clip space, M inverse(J) for one that starts there). Shaders that reach the
// bytes through pointers see the same camera, since the bytes themselves change.
// Where the matrices sit is learned per block type (size and binding point): a block of a type is searched whole a few
// times, afterwards only the places found are compared. A slot is jittered from what the game wrote; when it still holds
// what was written here (the game left the block alone since), the clean matrix kept from then is the base again, and
// with jitter off the clean matrices go back.
enum { CJ_P, CJ_VP, CJ_IP, CJ_IVP, CJ_T = 4, CJ_PATTERNS = 8 };   // | CJ_T: stored transposed
#define CJ_TYPES 512u
#define CJ_SLOTS 16384u
#define CJ_BINDS 4096
#define CJ_SEARCHES 6   // whole-block searches per type before only the known places are compared
typedef struct { uint32_t key, searches; uint16_t n; struct { uint16_t off; uint8_t kind; } s[14]; } CjType;
typedef struct { uint64_t at, stamp; float clean[16], wrote[16]; uint8_t kind, have; } CjSlot;
typedef struct { uint64_t addr; uint32_t size, key; } CjBind;
static struct {
    int mode;            // REKARINA_DLAA_PJITTER: 0 off, 1 the scene context's uniform copy only (vk_dlaa_pjitter), 2 this; -1 not read
    int ys;              // REKARINA_DLAA_PJ_YS: the sign of clip y against window y (-1: y up)
    unsigned kinds;      // REKARINA_DLAA_PJ_KINDS: bit per CJ_P..CJ_IVP (default 3: CJ_P and CJ_VP)
    CjType type[CJ_TYPES];
    CjSlot *slot;        // CJ_SLOTS, by address
    CjBind *bind;        // this submission's uniform blocks
    int nbind;
    uint64_t *seen;      // CJ_BINDS * 2 words: (addr, size) already listed
    uint64_t stamp;      // counts frames (vk_dlaa_frame)
    float dx, dy;        // this frame's offset in NDC
    uint64_t ctx[4];     // this frame's scene contexts
    int nctx;
    float pat[CJ_PATTERNS][16], scale[CJ_PATTERNS];
    uint64_t applied, restored, searched, slots_live;
    uint64_t front[256][2];   // the scan's last (addr, size) per bucket: most binds repeat a few blocks
    uint64_t ns_scan, ns_apply, timed;   // time spent, per frame with a scene (PJLOG)
} SJ = {.mode = -1};

static void sj_read(void) {
    if (SJ.mode >= 0) return;
    const char *m = cfg_get("REKARINA_DLAA_PJITTER"), *y = cfg_get("REKARINA_DLAA_PJ_YS"), *k = cfg_get("REKARINA_DLAA_PJ_KINDS");
#ifdef GAME_OOT
    SJ.mode = m && *m ? atoi(m) : 2;   // OoT: every copy of the camera, in the game's memory
#else
    SJ.mode = m && *m ? atoi(m) : 0;
#endif
    SJ.ys = y && *y ? atoi(y) : -1;
    // 3: the projection and the view-projection only. With their inverses jittered too (15) the fog and what lies under
    // water, which rebuild positions through an inverse and blend with their own last frame, changed from frame to
    // frame under a standing camera: mean second difference of consecutive frames in the upper half of the picture
    // 0.44 against 0.21 without jitter (the player saw it as flicker under water and in the fog), 0.31 with 3; the
    // detail measure of the still picture is the same (11.6).
    SJ.kinds = k && *k ? (unsigned)strtoul(k, NULL, 0) : 3u;
    if (SJ.mode == 2) {
        SJ.slot = calloc(CJ_SLOTS, sizeof *SJ.slot), SJ.bind = malloc(sizeof *SJ.bind * CJ_BINDS);
        SJ.seen = malloc(sizeof *SJ.seen * CJ_BINDS * 2 * 2);
        if (!SJ.slot || !SJ.bind || !SJ.seen) SJ.mode = 0;
    }
    if (SJ.mode) rt_log("dlaa: projection jitter mode %d (y sign %d, kinds %#x)", SJ.mode, SJ.ys, SJ.kinds);
}

// The offset applied to 16 floats as stored. To clip (projection, view-projection): rows 0 and 1 take d times row 3.
// From clip (their inverses): column 3 loses d times columns 0 and 1. Transposed storage swaps rows and columns.
static void cj_jit(float *m, int kind, float dx, float dy) {
    int t = kind & CJ_T, k = kind & 3;
    if (k == CJ_P || k == CJ_VP) {
        if (!t) for (int j = 0; j < 4; j++) m[j] += dx * m[12 + j], m[4 + j] += dy * m[12 + j];
        else for (int i = 0; i < 4; i++) m[i * 4] += dx * m[i * 4 + 3], m[i * 4 + 1] += dy * m[i * 4 + 3];
    } else {
        if (!t) for (int i = 0; i < 4; i++) m[i * 4 + 3] -= dx * m[i * 4] + dy * m[i * 4 + 1];
        else for (int j = 0; j < 4; j++) m[12 + j] -= dx * m[j] + dy * m[4 + j];
    }
}

static int cj_match(const float *v, int kind) {
    const float *p = SJ.pat[kind];
    float rel = (kind & 3) >= CJ_IP ? 2e-3f : 3e-5f, abs_ = ((kind & 3) >= CJ_IP ? 2e-4f : 1e-6f) * SJ.scale[kind];
    for (int i = 0; i < 16; i++)
        if (!(fabsf(v[i] - p[i]) <= rel * fabsf(p[i]) + abs_)) return 0;
    return 1;
}

static CjSlot *cj_slot(uint64_t at, int add) {
    uint32_t h = (uint32_t)((at >> 2) * 0x9E3779B97F4A7C15ull >> 50) & (CJ_SLOTS - 1);
    CjSlot *old = NULL;
    for (uint32_t k = 0; k < 24; k++, h = (h + 1) & (CJ_SLOTS - 1)) {
        CjSlot *e = &SJ.slot[h];
        if (e->at == at) return e;
        if (!e->at) { old = e; break; }
        if (!old || e->stamp < old->stamp) old = e;
    }
    if (!add || !old) return NULL;
    VkMemSpan sp;
    if (old->at && old->have && vk_mem_resolve(old->at, 64, &sp)) {   // an evicted slot the game left jittered goes back first
        float *g = (float *)(uintptr_t)old->at;
        if (!memcmp(g, old->wrote, sizeof old->wrote)) memcpy(g, old->clean, sizeof old->clean), SJ.restored++;
    }
    memset(old, 0, sizeof *old);
    old->at = at;
    return old;
}

static CjType *cj_type(uint32_t key) {
    uint32_t h = (key * 2654435761u) >> 23 & (CJ_TYPES - 1);
    for (uint32_t k = 0; k < CJ_TYPES; k++, h = (h + 1) & (CJ_TYPES - 1)) {
        if (SJ.type[h].key == key) return &SJ.type[h];
        if (!SJ.type[h].key) { SJ.type[h].key = key; return &SJ.type[h]; }
    }
    return NULL;
}

// Every place in the block that holds one of the frame's camera matrices joins the type's list.
static void cj_search(CjType *t, const float *v, uint32_t nf) {
    t->searches++, SJ.searched++;
    for (int kind = 0; kind < CJ_PATTERNS; kind++) {
        const float *p = SJ.pat[kind];
        int piv = 0;
        for (int i = 1; i < 16; i++)
            if (fabsf(p[i]) > fabsf(p[piv])) piv = i;
        float tol = ((kind & 3) >= CJ_IP ? 2e-3f : 3e-5f) * fabsf(p[piv]) + 1e-12f;
        for (uint32_t i = 0; i + 16 <= nf; i++) {
            if (!(fabsf(v[i + (uint32_t)piv] - p[piv]) <= tol) || !cj_match(v + i, kind)) continue;
            int k = 0;
            while (k < t->n && !(t->s[k].off == i && t->s[k].kind == kind)) k++;
            if (k == t->n && t->n < 14) t->s[t->n].off = (uint16_t)i, t->s[t->n++].kind = (uint8_t)kind;
        }
    }
}

static void cj_restore_all(void) {
    if (!SJ.slots_live) return;
    for (uint32_t i = 0; i < CJ_SLOTS; i++) {
        CjSlot *e = &SJ.slot[i];
        if (!e->at || !e->have) continue;
        float *g = (float *)(uintptr_t)e->at;
        VkMemSpan sp;
        if (vk_mem_resolve(e->at, 64, &sp) && !memcmp(g, e->wrote, sizeof e->wrote)) memcpy(g, e->clean, sizeof e->clean), SJ.restored++;
        e->have = 0;
    }
    SJ.slots_live = 0;
}

typedef struct { const tex_t *depth; uint64_t c3[6]; } SjScan;
static void sj_note(SjScan *s, const p_bind_buf *b) {
    (void)s;
    uint64_t *fr = SJ.front[(b->addr >> 6 ^ b->addr >> 14) & 255];
    if (fr[0] == b->addr && fr[1] == b->size) return;
    fr[0] = b->addr, fr[1] = b->size;
    if (!b->addr || b->size < 64 || b->size > (64u << 10) || (b->addr & 3) || nvn_gpu_only(b->addr) || SJ.nbind == CJ_BINDS) return;
    uint32_t h = (uint32_t)((b->addr ^ b->size << 40) * 0x9E3779B97F4A7C15ull >> 51) & (CJ_BINDS * 2 - 1);
    for (;; h = (h + 1) & (CJ_BINDS * 2 - 1)) {
        if (SJ.seen[h * 2] == b->addr && SJ.seen[h * 2 + 1] == b->size) return;
        if (!SJ.seen[h * 2]) break;
    }
    SJ.seen[h * 2] = b->addr, SJ.seen[h * 2 + 1] = b->size;
    SJ.bind[SJ.nbind++] = (CjBind){b->addr, (uint32_t)b->size, (uint32_t)b->size << 8 | (uint32_t)(b->stage & 7) << 5 | (uint32_t)(b->index & 31)};
}
static void sj_walk(const op_hdr *h, int depth, SjScan *s) {
    for (;;) {
        const void *a = nvn_op_payload(h);
        switch (h->op) {
        case OP_END: return;
        case OP_JUMP: h = (const op_hdr *)(uintptr_t)((const p_jump *)a)->target; continue;
        case OP_CALL:
            if (depth < 16) sj_walk(nvn_op_first(((const p_jump *)a)->target), depth + 1, s);
            break;
        case OP_SET_RT: s->depth = ((const p_set_rt *)a)->depth; break;
        case OP_BIND_UBO: {
            const p_bind_buf *b = a;
            if (b->index == 0 && b->stage >= 0 && b->stage < 6) s->c3[b->stage] = b->size == OCAM_BLOCK ? b->addr : 0;
            sj_note(s, b);
            break;
        }
        case OP_DRAW: case OP_DRAW_IDX: case OP_DRAW_IDX_IND: case OP_DRAW_MESH: case OP_DRAW_MESH_IND:
            if (SJ.nctx == 4 || !s->depth || s->depth->d.format != NVN_FORMAT_DEPTH32F || s->depth->d.width != D.pj_w ||
                s->depth->d.height != D.pj_h)
                break;
            for (int st = 0; st < 6; st++) {
                uint64_t ad = s->c3[st];
                int k = 0;
                while (k < SJ.nctx && SJ.ctx[k] != ad) k++;
                if (ad && k == SJ.nctx && SJ.nctx < 4 && !nvn_gpu_only(ad)) SJ.ctx[SJ.nctx++] = ad;
            }
            break;
        default: break;
        }
        h = nvn_op_next(h);
    }
}

static int cj_inv4f(const float *m, float *o) {
    double a[16], r[16];
    for (int i = 0; i < 16; i++) a[i] = m[i];
    if (!inv4(a, r)) return 0;
    for (int i = 0; i < 16; i++) o[i] = (float)r[i];
    return 1;
}

// The game's bytes at a slot as the game wrote them: what is there, or the clean copy when what is there was written here.
static const float *cj_clean(uint64_t at) {
    const float *g = (const float *)(uintptr_t)at;
    const CjSlot *e = cj_slot(at, 0);
    return e && e->have && !memcmp(g, e->wrote, sizeof e->wrote) ? e->clean : g;
}

// vk_backend.c: the submitting thread takes a submission's copies itself only while no jitter goes into them: the
// jitter reads the replay's bound state (VkExec), which is the submissions' before it. FSR 1 has no history and is never
// jittered (vk_dlaa_scene_jitter): the Steam Deck's profile (DLAA on with FSR 1) kept the handshake with
// REKARINA_ASYNC_CAPTURE=1 asked, for no jitter at all.
int vk_dlaa_scene_jitter_live(void) {
    sj_read();
    return SJ.mode == 2 && dl_active() && !fsr1();
}

static uint32_t sj_lines;   // vk_dlaa_jitter_lines
uint32_t vk_dlaa_jitter_lines(void) { return __atomic_load_n(&sj_lines, __ATOMIC_RELAXED); }

// vk_exec.c vk_exec_record, before the submission's mirror and uniform copies are taken.
void vk_dlaa_scene_jitter(VkExec *ex, const uint64_t *handles, int n) {
    sj_read();
    if (SJ.mode != 2) return;
    if (!dl_active() || D.hold || !D.pj_w || fsr1()) {   // FSR 1 has no history: a jittered frame would shake on screen
        __atomic_store_n(&sj_lines, 0, __ATOMIC_RELAXED);
        cj_restore_all();
        return;
    }
    if (D.ended || n <= 0 || SJ.nctx) return;   // one submission a frame draws the scene: the first with a scene context
    SjScan s = {.depth = ex->rt.depth};
    uint64_t t0 = plat_now_ns();
    SJ.nbind = 0;
    memset(SJ.seen, 0, sizeof *SJ.seen * CJ_BINDS * 2 * 2);
    memset(SJ.front, 0, sizeof SJ.front);
    for (int st = 0; st < 6; st++) {
        s.c3[st] = ex->ubo[st][0].size == OCAM_BLOCK ? ex->ubo[st][0].addr : 0;
        for (int k = 0; k < 18; k++) sj_note(&s, &ex->ubo[st][k]);   // bindings that carry over from the queue's last submission
    }
    for (int i = 0; i < n && handles[i]; i++) sj_walk(nvn_op_first(handles[i]), 0, &s);
    uint64_t t1 = plat_now_ns();
    SJ.ns_scan += t1 - t0;
    if (!SJ.nctx) return;
    // the frame's camera, as the game wrote it
    const uint64_t c0 = SJ.ctx[0];
    memcpy(SJ.pat[CJ_VP], cj_clean(c0 + 12 * 4), 64);
    memcpy(SJ.pat[CJ_P], cj_clean(c0 + 28 * 4), 64);
    if (!cj_inv4f(SJ.pat[CJ_P], SJ.pat[CJ_IP]) || !cj_inv4f(SJ.pat[CJ_VP], SJ.pat[CJ_IVP])) { SJ.nctx = 0; return; }
    for (int k = 0; k < 4; k++) {
        float mx = 0;
        for (int i = 0; i < 16; i++) {
            SJ.pat[k | CJ_T][i] = SJ.pat[k][(i & 3) * 4 + (i >> 2)];
            if (fabsf(SJ.pat[k][i]) > mx) mx = fabsf(SJ.pat[k][i]);
        }
        SJ.scale[k] = SJ.scale[k | CJ_T] = mx;
    }
    SJ.dx = 2.0f * D.jx / (float)D.pj_w, SJ.dy = (float)SJ.ys * 2.0f * D.jy / (float)D.pj_h;
    __atomic_store_n(&sj_lines, (uint32_t)D.pj_h, __ATOMIC_RELAXED);
    for (int i = 0; i < SJ.nbind; i++) {
        const CjBind *b = &SJ.bind[i];
        CjType *t = cj_type(b->key);
        if (!t) continue;
        float *g = (float *)(uintptr_t)b->addr;
        uint32_t nf = b->size / 4;
        // a block whose slots were written here is searched on its clean matrices: put them back for the search
        if (t->searches < CJ_SEARCHES || !((SJ.stamp + (b->addr >> 8)) & 1023)) {
            for (int k = 0; k < t->n; k++) {
                CjSlot *e = t->s[k].off + 16u <= nf ? cj_slot(b->addr + t->s[k].off * 4u, 0) : NULL;
                if (e && e->have && !memcmp(g + t->s[k].off, e->wrote, 64)) memcpy(g + t->s[k].off, e->clean, 64), e->have = 0;
            }
            cj_search(t, g, nf);
        }
        for (int k = 0; k < t->n; k++) {
            uint32_t off = t->s[k].off;
            int kind = t->s[k].kind;
            if (off + 16 > nf || !(SJ.kinds >> (kind & 3) & 1)) continue;
            CjSlot *e = cj_slot(b->addr + off * 4u, 1);
            if (!e || (e->have && e->stamp == SJ.stamp)) continue;   // (two kinds can share a place only by coincidence)
            float w[16];
            if (e->have && !memcmp(g + off, e->wrote, 64)) memcpy(w, e->clean, 64);       // the game left it
            else if (cj_match(g + off, kind)) memcpy(w, g + off, 64), memcpy(e->clean, w, 64);   // written anew: this frame's camera
            else { e->have = 0; continue; }   // another camera's block of the same type, or last frame's matrices
            cj_jit(w, kind, SJ.dx, SJ.dy);
            memcpy(g + off, w, 64);
            memcpy(e->wrote, w, 64);
            e->kind = (uint8_t)kind, e->have = 1, e->stamp = SJ.stamp;
            SJ.applied++, SJ.slots_live = 1;
        }
    }
    D.ux = D.jx, D.uy = D.jy, D.jit_used = 1;
    SJ.ns_apply += plat_now_ns() - t1, SJ.timed++;
}

// DEBUG-UBODUMP: REKARINA_UBODUMP=<frame>:<dir> writes every uniform block the draws of that frame bind (as the draw sees
// it: this submission's copy, else guest memory) to <dir>/ubo_<addr>_<size>.bin, and one line per draw to
// <dir>/index.txt: its number, the pass, the targets, the shaders' input ids and the blocks as stage:index:addr:size.
void vk_dlaa_ubodump(VkExec *ex, const GfxShader *vs, const GfxShader *ms, const GfxShader *fs, int mesh) {
    static int state = -1;
    static uint64_t frame;
    static char dir[400];
    static FILE *idx;
    static struct { uint64_t addr, size; } seen[8192];
    static int nseen;
    static uint32_t draw_no;
    if (state < 0) {
        const char *e = cfg_get("REKARINA_UBODUMP");
        char *end = NULL;
        state = 0;
        if (e && *e) {
            frame = strtoull(e, &end, 10);
            if (end && *end == ':') snprintf(dir, sizeof dir, "%s", end + 1), state = 1;
        }
    }
    if (!state) return;
    uint64_t f = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    if (f < frame) return;
    if (f > frame) {
        if (idx) fclose(idx), idx = NULL, rt_log("ubodump: frame %llu: %u draws, %d blocks in %s", (unsigned long long)frame, draw_no, nseen, dir);
        state = 0;
        return;
    }
    if (!idx) {
        char p[512];
        snprintf(p, sizeof p, "%s/index.txt", dir);
        if (!(idx = fopen(p, "w"))) { state = 0; return; }
    }
    unsigned long long iv = 0, im = 0, iz = 0;
    const uint8_t *a = vs ? gfx_shader_input_id(vs) : NULL, *b = ms ? gfx_shader_input_id(ms) : NULL, *c = fs ? gfx_shader_input_id(fs) : NULL;
    for (int i = 0; i < 8; i++) iv = iv << 8 | (a ? a[i] : 0), im = im << 8 | (b ? b[i] : 0), iz = iz << 8 | (c ? c[i] : 0);
    fprintf(idx, "%u pass %u %ux%u ncolor %d c0 %d %ux%u depth %d %ux%u %s vs %016llx ms %016llx fs %016llx armed %d ended %d :", ++draw_no,
            (unsigned)ex->pass_serial, ex->pass_w, ex->pass_h, ex->pass_ncolor, ex->color[0].image ? (int)ex->color[0].format : 0,
            ex->color[0].width, ex->color[0].height, ex->depth.image ? (int)ex->depth.format : 0, ex->depth.width, ex->depth.height,
            mesh ? "mesh" : "draw", iv, im, iz, D.armed, D.ended);
    for (int st = 0; st < 6; st++)
        for (int k = 0; k < 18; k++) {
            const p_bind_buf *u = &ex->ubo[st][k];
            if (!u->addr || !u->size) continue;
            fprintf(idx, " %d:%d:%llx:%llx", st, k, (unsigned long long)u->addr, (unsigned long long)u->size);
            int j = 0;
            while (j < nseen && !(seen[j].addr == u->addr && seen[j].size == u->size)) j++;
            if (j < nseen || nseen == 8192 || nvn_gpu_only(u->addr)) continue;
            seen[nseen].addr = u->addr, seen[nseen++].size = u->size;
            uint64_t nb = u->size < (64u << 10) ? u->size : (64u << 10);
            const uint8_t *src = vk_usnap_bytes(u->addr, nb);
            if (!src) src = (const uint8_t *)(uintptr_t)u->addr;
            char p[512];
            snprintf(p, sizeof p, "%s/ubo_%llx_%llx.bin", dir, (unsigned long long)u->addr, (unsigned long long)u->size);
            FILE *o = fopen(p, "wb");
            if (o) fwrite(src, 1, nb, o), fclose(o);
        }
    fputc('\n', idx);
}

static float halton(uint32_t i, uint32_t b) {
    float f = 1, r = 0;
    for (; i; i /= b) f /= (float)b, r += f * (float)(i % b);
    return r;
}

void vk_dlaa_viewport(VkExec *ex, VkViewport *v) {
    if (!D.jit_ok || D.ended || !ex->depth.image || ex->depth.image != D.jdepth) return;
    v->x += D.jx, v->y += D.jy;
    D.ux = D.jx, D.uy = D.jy, D.jit_used = 1;
}

static int scene_color(VkFormat f);

int vk_dlaa_actor_on(void) { return dl_active() && !D.ended; }
int vk_dlaa_actor_scene(const VkExec *ex) {
    return dl_active() && !D.ended && D.jdepth && ex->depth.image == D.jdepth && ex->depth.format == VK_FORMAT_D32_SFLOAT &&
           ex->ubo[0][0].size == OCAM_BLOCK && ex->ubo[0][0].addr;
}

void vk_dlaa_draw(VkExec *ex) {
    if (!dl_active() || D.ended) return;
    static int survey = -1;   // REKARINA_DLAA_SURVEY=1 (test): what is drawn into the armed light target
    if (survey < 0) survey = rt_knob("DLAA_SURVEY", "0");
    static uint64_t dfn[16];   // scene draws writing depth, by depth test (reversed depth: GREATER/GEQUAL)
    if (survey && ex->depth.image && ex->depth.image == D.jdepth && ex->pipe.ds.dt && ex->pipe.ds.dw)
        dfn[ex->pipe.ds.df & 15]++;
    if (survey && D.armed && ex->color[0].image == D.color.image) {
        static uint64_t n[2][2][2], arms, frames, last_frame;   // [blend][depth write][depth test]
        const VkPipeState *s = &ex->pipe;
        n[s->color.blend_en & 1][s->ds.dw][s->ds.dt]++;
        uint64_t f = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
        if (f != last_frame) last_frame = f, frames++;
        static uint64_t ps;
        if (ex->pass_serial != ps) ps = ex->pass_serial, arms++;
        if (frames % 300 == 0) {
            static uint64_t logged;
            if (logged != frames) {
                logged = frames;
                rt_log("dlaa survey: scene draws writing depth by depth test (NVN func 1-8: never less equal lequal "
                       "greater notequal gequal always): %llu %llu %llu %llu %llu %llu %llu %llu",
                       (unsigned long long)dfn[1], (unsigned long long)dfn[2], (unsigned long long)dfn[3],
                       (unsigned long long)dfn[4], (unsigned long long)dfn[5], (unsigned long long)dfn[6],
                       (unsigned long long)dfn[7], (unsigned long long)dfn[8]);
                rt_log("dlaa survey: %llu frames, %.1f passes a frame into the light target after arming; draws a frame "
                       "(blend/depth write/depth test): 000 %.1f 001 %.1f 010 %.1f 011 %.1f 100 %.1f 101 %.1f 110 %.1f 111 %.1f",
                       (unsigned long long)frames, (double)arms / frames, (double)n[0][0][0] / frames, (double)n[0][0][1] / frames,
                       (double)n[0][1][0] / frames, (double)n[0][1][1] / frames, (double)n[1][0][0] / frames,
                       (double)n[1][0][1] / frames, (double)n[1][1][0] / frames, (double)n[1][1][1] / frames);
            }
        }
    }
    // The scene camera of a draw into the scene depth: the deferred engine binds a 0x940-byte block at c4 with the
    // view-projection in rows 3-6 (0x30); OoT's opaque scene draws bind a 0x3500-byte scene context at c3, whose
    // rows 0-2 and 7-10 their vertex shaders use as the view and the projection (ocam_vp). Its full-screen passes bind
    // a 0x200-byte block at c3 instead, which is not the camera. Without a camera there is no camera motion and no
    // jitter (next_jitter), so DLSS runs on each frame alone without shaking the picture.
    const p_bind_buf *b = &ex->ubo[0][1];   // c4: the replay keeps user banks from c3 on
    const VkExecTarget *z = &ex->depth;
    if (!z->image || z->width < DLAA_SCENE_MIN_W || z->format != VK_FORMAT_D32_SFLOAT) return;
    // for the "no camera" line (mv_pass): plain stores, once a frame each, so the recording threads share the line
    if (D.jdepth && z->image != D.jdepth) {
        if (!D.sd_other) D.sd_other = 1;
        // The scene drawn into another depth target of the last evaluation's size: its scene context is kept aside for a
        // frame that draws nothing into the old one (mv_pass), where the game's scene went to a depth target of its own.
        // A player's RTX 5090 (2.0.10-rc.22, DLSS Quality, DLSS-G 2x) had 14 frames in the village with no draw into the
        // last frame's scene depth and draws into another one of the scene's width: each took the last camera with zero
        // motion and showed as a hitch the frame times did not.
        if (ex->ubo[0][0].size == OCAM_BLOCK && ex->ubo[0][0].addr && ex->color[0].image && scene_color(ex->color[0].format) &&
            z->width == D.fg_depth.width && z->height == D.fg_depth.height) {
            uint64_t a = ex->ubo[0][0].addr;
            views_take();
            int i = 0;
            while (i < D.nalt && D.alt_addr[i] != a) i++;
            if (i == D.nalt && D.nalt < 4) D.alt_addr[D.nalt] = a, D.alt_n[D.nalt++] = 0;
            if (i < D.nalt) D.alt_n[i]++;
            views_give();
        }
        return;
    }
    if (!D.sd_same) D.sd_same = 1;
    if (b->size == CAM_BLOCK && b->addr) D.cam_addr = b->addr, D.cam_size = CAM_BLOCK, D.cam_vp = 0x30;
    else if (ex->ubo[0][0].size == OCAM_BLOCK && ex->ubo[0][0].addr && ex->color[0].image &&
             scene_color(ex->color[0].format)) {   // OoT: the scene context most light-target draws use this frame
        uint64_t a = ex->ubo[0][0].addr;
        int i = 0, best = 0;
        // the count is one for the frame, whichever thread records the draw (vk_exec.c par_try); evaluate reads it
        // after the chunks are in
        views_take();
        while (i < D.nviews && D.views[i].addr != a) i++;
        if (i == D.nviews && D.nviews < 8) D.views[D.nviews].addr = a, D.views[D.nviews].have = 0, D.views[D.nviews++].n = 0;
        if (i < D.nviews) {
            // the block's camera as this draw sees it, at the 1st, 2nd, 4th, 8th ... draw of it: a few reads a frame,
            // the last from well inside the scene (the frame before's late draws may have bound the same block)
            uint32_t n = ++D.views[i].n;
            if (!(n & (n - 1)) && vk_usnap_read(a, D.views[i].bytes, OCAM_BYTES)) D.views[i].have = 1;
        }
        for (int k = 1; k < D.nviews; k++)
            if (D.views[k].n > D.views[best].n) best = k;
        D.cam_addr = D.views[best].addr, D.cam_size = OCAM_BLOCK, D.cam_vp = 0;
        views_give();
    }
}

// The jitter moves on right after DLAA ran, not at the present: the replay can record the next frame's scene before
// the present of this one is handled, and a step taken there landed in the middle of a frame (worse after an off/on
// switch, which shifted that order). Jitter needs a frame DLSS ran on; a frame without the DLAA point stops it.
// The sequence is as long as NVIDIA's DLSS guide asks for the upscaling ratio, 8 x (output / scene)^2 phases (18 in
// Quality, 24 in Balanced, 32 in Performance, 72 in Ultra Performance), and 16 at least, the length DLAA has used from the start.
// REKARINA_DLAA_PJITTER=1: OoT's frame gets its sub-pixel offsets through the projection in its scene context block
// (rows 7-10 of the 0x3500-byte block at c3), in this submission's uniform copy, so every pass that takes the camera from
// the block sees the same offset: the depth pre-pass, the lit passes that test EQUAL against it and the material passes
// that shade from the visibility data. A viewport offset moved only what the viewport rasterises: the texture detail the
// material passes shade stayed where it was, DLSS was told it had moved, and the standing picture went soft. Only blocks
// drawn into a depth target of the scene's size are touched, so the shadow cascades keep their own camera. The row
// form Pn += d * P3 shifts clip space by d NDC units whatever the projection's convention.
void vk_dlaa_pjitter(VkExec *ex, int stage) {
    sj_read();
    int on = SJ.mode == 1, ys = SJ.ys;
    if (!on || !dl_active() || fsr1() || D.ended || D.hold || !D.pj_w) return;
    const VkExecTarget *z = &ex->depth;
    const p_bind_buf *b = &ex->ubo[stage][0];
    if (b->size != OCAM_BLOCK || !b->addr || !z->image || z->format != VK_FORMAT_D32_SFLOAT || z->width != D.pj_w || z->height != D.pj_h)
        return;
    const float *cr = (const float *)vk_usnap_bytes(b->addr, OCAM_BYTES);
    if (!cr) return;
    uint32_t i = 0;
    while (i < D.pj_n && D.pj[i].addr != b->addr) i++;
    if (i < D.pj_n && !memcmp(cr + 28, D.pj[i].rows, sizeof D.pj[i].rows)) return;   // this copy has it already
    if (i == D.pj_n) {
        if (D.pj_n == 8) return;
        D.pj[D.pj_n++].addr = b->addr;
    }
    float dx = 2.0f * D.jx / (float)z->width, dy = (float)ys * 2.0f * D.jy / (float)z->height, r[8];
    for (int j = 0; j < 4; j++) r[j] = cr[28 + j] + dx * cr[40 + j], r[4 + j] = cr[32 + j] + dy * cr[40 + j];
    if (!vk_usnap_poke(b->addr + 28 * 4, r, sizeof r)) return;
    memcpy(D.pj[i].rows, r, sizeof r);
    D.pj[i].dx = dx, D.pj[i].dy = dy;
    D.ux = D.jx, D.uy = D.jy, D.jit_used = 1;
}

// The block without this frame's projection jitter: the camera for the motion vectors and frame generation.
static const float *pj_clean(uint64_t addr, const float *cr, float *out) {
    if (SJ.mode == 2) {   // the scene context's rows 3-6 and 7-10 as the game wrote them (vk_dlaa_scene_jitter)
        const CjSlot *vp = cj_slot(addr + 12 * 4, 0), *p = cj_slot(addr + 28 * 4, 0);
        int jv = vp && vp->have && vp->stamp == SJ.stamp, jp = p && p->have && p->stamp == SJ.stamp;
        if (!jv && !jp) return cr;
        memcpy(out, cr, OCAM_BYTES);
        if (jv) memcpy(out + 12, vp->clean, 64);
        if (jp) memcpy(out + 28, p->clean, 64);
        return out;
    }
    for (uint32_t i = 0; i < D.pj_n; i++)
        if (D.pj[i].addr == addr) {
            memcpy(out, cr, OCAM_BYTES);
            for (int j = 0; j < 4; j++) out[28 + j] -= D.pj[i].dx * cr[40 + j], out[32 + j] -= D.pj[i].dy * cr[40 + j];
            return out;
        }
    return cr;
}

static uint32_t jitter_phases(uint32_t w, uint32_t ow) {   // 8 x the area ratio, 16 to 72
    double r = w ? (double)ow / w : 1.0;
    uint32_t phases = (uint32_t)ceil(8.0 * r * r - 1e-6);
    return phases < 16 ? 16 : phases > 72 ? 72 : phases;
}

// Another scene target than last frame's: its history is from another picture, so it starts again (frame generation's
// too, through D.reset). A player's village sessions with DLSS-G at 4K counted 28 to 223 such changes where the Market
// on older builds had 2 to 5, and he saw hitches with frame generation at the same spots every time: the line says
// whether the game drew into other storage (another address) or the same storage got another image here (the same
// address, another serial).
//
// The same player's report of 2026-12-06 (2.0.11-rc.1, the village at 4K, DLSS-G 2x) showed what those changes are: the
// game draws its scene into one of two buffers of its own (two storage addresses, the same size and format), going
// from one to the other and back every one to three seconds as the camera crosses the same places, with the camera
// moving on as usual: the same picture in another buffer of the game's, as a frame graph hands out its scene buffer
// by what else that frame needs. DLSS's history lives in DLSS, not in the target, so such a change keeps it: storage
// the scene was drawn into within the last TARGET_SEEN_FRAMES, at the same size and format, is the same scene (the
// image there may be another one of ours: the same address got a new serial each time). A camera cut still starts the
// history again (camera_cut, D.why[1]); a target the scene never used does too. REKARINA_DLAA_TARGET_KEEP=0: every
// change starts it again, as before.
// The same player's rc.2 logs still had 2 to 8 such starts a session, and a hitch with frame generation alone on the
// steps up to a house in the village: the other buffer's first use in a session, and a change back to a buffer left more
// than TARGET_SEEN_FRAMES before (the game stayed on one of the two for over 30 s). So a change in a scene that goes on
// (the frame before, or the one before it, was evaluated: TARGET_GAP_FRAMES) to a target of the same size and format as
// the last one keeps the history too, whether or not that storage was seen: the camera cut test still starts it again
// at a real cut. After a gap (a loading screen, a pause screen drawn at another size) only the storage rule keeps it.
#define TARGET_SEEN_FRAMES 1800
#define TARGET_GAP_FRAMES 2
static struct { uint64_t addr, frame; uint32_t w, h; int format; } TS_[4];
static uint64_t ts_kept;
static uint64_t ts_eval_f;   // gfx_counters.frames at the last evaluation (target_check)

static void target_changed(const VkExecTarget *t);
static void target_check(const VkExecTarget *t) {   // each evaluation, before its target is used
    if (D.last_color != t->image) target_changed(t);
    ts_eval_f = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
}

static void target_changed(const VkExecTarget *t) {
    const VkTexImage *im = t->img;
    uint64_t a = im ? im->addr : 0;
    uint32_t s = im ? im->serial : 0;
    static int keep = -1;
    if (keep < 0) keep = rt_knob("DLAA_TARGET_KEEP", "1") != 0;
    uint64_t f = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    int seen = 0, old = 0;
    for (int i = 0; i < 4; i++) {
        if (a && TS_[i].addr == a && TS_[i].w == t->width && TS_[i].h == t->height && TS_[i].format == (int)t->format &&
            f - TS_[i].frame <= TARGET_SEEN_FRAMES)
            seen = 1;
        if (TS_[i].frame < TS_[old].frame) old = i;
    }
    // the scene goes on into a target of the last one's size and format (TARGET_GAP_FRAMES above)
    if (a && D.last_addr && ts_eval_f && f - ts_eval_f <= TARGET_GAP_FRAMES && D.last_w == t->width &&
        D.last_h == t->height && D.last_format == (int)t->format)
        seen = 1;
    if (D.last_addr) {   // the target left: its last frame, for a change back to it
        int i = 0;
        while (i < 4 && TS_[i].addr != D.last_addr) i++;
        if (i == 4) i = old;
        TS_[i].addr = D.last_addr, TS_[i].frame = f, TS_[i].w = D.last_w, TS_[i].h = D.last_h, TS_[i].format = D.last_format;
    }
    D.last_w = t->width, D.last_h = t->height, D.last_format = (int)t->format;
    if (keep && seen) {
        ts_kept++;
        if (ts_kept <= 8 || ts_kept % 500 == 0)
            rt_log("dlaa: the scene moved to another of the game's buffers at frame %llu (%llu so far): storage %#llx -> "
                   "%#llx, %ux%u format %d: the same scene, the history kept (REKARINA_DLAA_TARGET_KEEP)",
                   (unsigned long long)f, (unsigned long long)ts_kept, (unsigned long long)D.last_addr,
                   (unsigned long long)a, t->width, t->height, (int)t->format);
        D.last_color = t->image, D.last_addr = a, D.last_serial = s;
        return;
    }
    D.reset = 1, D.why[2]++;
    if (D.why[2] <= 40 || D.why[2] % 100 == 0)
        rt_log("dlaa: the scene target changed at frame %llu (%llu so far): storage %#llx -> %#llx, image serial %u -> %u, "
               "%ux%u format %d: the history starts again", (unsigned long long)__atomic_load_n(&gfx_counters.frames,
               __ATOMIC_RELAXED), (unsigned long long)D.why[2], (unsigned long long)D.last_addr, (unsigned long long)a,
               D.last_serial, s, t->width, t->height, (int)t->format);
    D.last_color = t->image, D.last_addr = a, D.last_serial = s;
}

static void next_jitter(uint32_t w, uint32_t ow) {
    static int nj = -1;
    if (nj < 0) nj = !rt_knob("DLAA_JITTER", "1");   // REKARINA_DLAA_JITTER=0: no jitter (test)
    uint32_t phases = jitter_phases(w, ow);
    uint32_t i = D.jframe++ % phases + 1;
    D.jx = halton(i, 2) - 0.5f, D.jy = halton(i, 3) - 0.5f;
    // The OoT scene's jitter (vk_dlaa_scene_jitter, REKARINA_DLAA_PJITTER mode 2) takes D.jx and D.jy without asking
    // jit_ok, so the switch zeroes the offset itself: a player's dlaa_jitter = 0 left that jitter on.
    if (nj) D.jx = D.jy = 0.0f;
    // Jitter only where the camera is known (vk_dlaa_draw), and not on OoT's frame: with it the picture went white
    // within seconds (no matter the motion vectors; without it the same frames look right), so DLSS there keeps its
    // history along the camera's motion but samples the same spot of each pixel.
    D.jit_ok = !D.hold && !nj && D.cam_size == CAM_BLOCK && !fsr1();   // FSR 1 keeps no history to fill
}

// DEBUG-FEATFLAGS: REKARINA_DLAA_FEAT_OR=<bits> adds NGX feature flags (4: the motion vectors include the jitter, 8: the
// depth is inverted); REKARINA_DLAA_FEAT_CLR=<bits> takes flags away (1: IsHDR, 64: AutoExposure)
static int dbg_feat_flags(void) {
    static int f = -1;
    if (f < 0) { const char *v = cfg_get("REKARINA_DLAA_FEAT_OR"); f = v ? atoi(v) : 0; }
    return f;
}
static int dbg_feat_clear(void) {
    static int f = -1;
    if (f < 0) { const char *v = cfg_get("REKARINA_DLAA_FEAT_CLR"); f = v ? atoi(v) : 0; }
    return f;
}

// The DLSS model (REKARINA_DLSS_PRESET, live): default takes NVIDIA's model per mode (evaluate: K for DLAA, Quality and
// Balanced, M for Performance, L for Ultra Performance), 0 here. A letter a..m takes that model in every mode: k pins
// K, j is the other transformer model, which NVIDIA describes as slightly less ghosting at the cost of extra flicker, e
// the older CNN model, cheaper on slower RTX cards. The value is an NVSDK_NGX_DLSS_Hint_Render_Preset (1 A ... 13 M),
// read when a feature is created; a change recreates the features (preset_check).
// On a card with under 7 GiB of its own video memory (cards of 4 and 6 GB, the line Texture quality's Automatic and the
// far shadow map take) default is E in every mode: a tester's RTX 3060 Laptop (6 GB, 2560x1440, 2.0.0-rc.4) crashed
// often and slowed down with K and ran stable with E at the same settings, and the transformer models cost such cards
// several times E's time a frame. In video memory the two are close (the Market at 1080p with DLAA on the RTX 5070: the
// driver holds about 30 MiB more outside the allocator with K, NGX's own allocations 81.5 against 54.2 MiB), so it is
// the card's time, not its memory, that E spares. A letter in the setting still takes that model on any card.
double vk_mem_card_gib(void);   // vk_memory.c: the card's own video memory, 0 on an integrated GPU, -1 before the device
static int preset_value(void) {
    const char *v = cfg_get("REKARINA_DLSS_PRESET");
    int c = v && v[0] && !v[1] ? v[0] | 0x20 : 0;
    if (c >= 'a' && c <= 'm') return c - 'a' + 1;
    static int small = -1, said;
    if (small < 0) {
        double gib = vk_mem_card_gib();
        if (gib < 0) return 0;   // no device yet: asked again
        small = gib > 0 && gib < 7.0;
        if (small && !said++)
            rt_log("dlaa: DLSS model E in every mode on this card (%.1f GiB of video memory, REKARINA_DLSS_PRESET=default; "
                   "k, j, m or l in the setting take those models)", gib);
    }
    return small ? 5 : 0;
}

// How strongly DLSS favours the current frame on characters and where they just were (REKARINA_DLSS_CHAR_MASK, percent,
// live; 0 off). Where a character's vectors are the camera's only (dlaa_objmv = 0, or a draw the per-object pass
// skips), one that moves on its own drags a faint copy of itself through DLSS's history; the bias mask makes DLSS take
// less of the history there, at the cost of some of its anti-aliasing on those pixels. OoT's frame has no class
// buffer to find characters by: there the mask covers the pixels whose depth the camera's motion does not explain
// (dlaa_mv.comp, the depth check).
static float char_bias(void) {
    const char *v = cfg_get("REKARINA_DLSS_CHAR_MASK");
    long n = v && *v ? strtol(v, NULL, 10) : 65;
    return n <= 0 ? 0.0f : n >= 100 ? 1.0f : (float)n / 100.0f;
}

// The quality setting DLSS is created with, from the scene's share of the output width.
static int perf_quality(uint32_t w, uint32_t ow) {
    if (w >= ow) return NGX_PERFQ_DLAA;
    double k = (double)w / ow;
    return k >= 0.66 ? 2 : k >= 0.57 ? 1 : k >= 0.49 ? 0 : 3;
}

// The HUD-less picture's copy of src (w x h, a colour image in GENERAL), and the log of the copies, below.
static void hudless(VkCommandBuffer cb, VkImage src, uint32_t w, uint32_t h);
static void hudless_log(void);

// The feature's creation in a command buffer of its own (REKARINA_DLSS_OWN_CREATE, default on). NGX records the new
// feature's first commands into the command buffer it is given, and a creation that NGX refused could leave commands
// recorded before it gave up (on a 4 GB card under memory pressure: bad00002, a Vulkan allocation refused inside NGX).
// Recorded into the frame's command buffer, they went to the GPU with the frame. In its own command buffer a refused
// creation's commands are dropped unsubmitted; a made one's are queued at once, in queue order before the part being
// recorded (vk_sync.c vk_sync_submit_upload: through the submitter thread, behind every part queued before), and a full
// barrier in the frame's command buffer puts the frame's DLSS work after them. The command buffers are freed once
// their fence has signalled, looked at with the next creation; the CPU never waits for them. With all CR_N in flight
// (several sizes made in a few frames) the creation takes the frame's command buffer, as before.
// REKARINA_DLSS_OWN_CREATE=0: always the frame's command buffer, as before.
#define CR_N 4
static struct { VkCommandPool pool; VkCommandBuffer cb[CR_N]; VkFence fence[CR_N]; uint64_t job[CR_N]; int slot; } CR;

static void create_reap(void) {
    const VkCtx *c = vk_ctx();
    for (int i = 0; i < CR_N; i++)
        if (CR.fence[i] && vk_sync_upload_handed(CR.job[i]) && vkGetFenceStatus(c->device, CR.fence[i]) == VK_SUCCESS) {
            vkFreeCommandBuffers(c->device, CR.pool, 1, &CR.cb[i]);
            vkDestroyFence(c->device, CR.fence[i], NULL);
            CR.cb[i] = VK_NULL_HANDLE, CR.fence[i] = VK_NULL_HANDLE;
        }
}

static VkCommandBuffer create_cb(void) {   // VK_NULL_HANDLE: take the frame's
    static int on = -1;
    if (on < 0) on = rt_knob("DLSS_OWN_CREATE", "1");
    const VkCtx *c = vk_ctx();
    if (!on) return VK_NULL_HANDLE;
    if (!CR.pool) {
        VkCommandPoolCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                      .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, .queueFamilyIndex = c->gfx_family};
        if (vkCreateCommandPool(c->device, &pi, NULL, &CR.pool) != VK_SUCCESS) return CR.pool = VK_NULL_HANDLE, VK_NULL_HANDLE;
    }
    create_reap();
    int i = 0;
    while (i < CR_N && (CR.cb[i] || CR.fence[i])) i++;
    if (i == CR_N) return VK_NULL_HANDLE;
    VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = CR.pool,
                                      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                   .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    if (vkAllocateCommandBuffers(c->device, &ai, &CR.cb[i]) != VK_SUCCESS) return CR.cb[i] = VK_NULL_HANDLE, VK_NULL_HANDLE;
    if (vkBeginCommandBuffer(CR.cb[i], &bi) != VK_SUCCESS) {
        vkFreeCommandBuffers(c->device, CR.pool, 1, &CR.cb[i]);
        return CR.cb[i] = VK_NULL_HANDLE, VK_NULL_HANDLE;
    }
    CR.slot = i;
    return CR.cb[i];
}

static void create_drop(VkCommandBuffer cb) {   // a refused creation's command buffer, never submitted
    vkFreeCommandBuffers(vk_ctx()->device, CR.pool, 1, &cb);
    CR.cb[CR.slot] = VK_NULL_HANDLE;
    static int told;
    if (told++ < 8) rt_log("dlaa: the refused creation's command buffer is dropped without being submitted");
}

static int create_submit(VkCommandBuffer cb) {   // 1: queued
    const VkCtx *c = vk_ctx();
    VkFenceCreateInfo fi = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence f = VK_NULL_HANDLE;
    if (vkEndCommandBuffer(cb) != VK_SUCCESS || vkCreateFence(c->device, &fi, NULL, &f) != VK_SUCCESS) {
        create_drop(cb);
        return 0;
    }
    uint64_t job = vk_sync_submit_upload(cb, f);
    if (!job) {   // no submitter thread: in queue order under the queue lock
        VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb};
        vk_queue_lock();
        VkResult r = vkQueueSubmit(c->gfx_queue, 1, &si, f);
        vk_queue_unlock();
        if (r != VK_SUCCESS) {
            vkDestroyFence(c->device, f, NULL);
            create_drop(cb);
            rt_log("dlaa: the DLSS creation's commands were refused by the queue (%d)", (int)r);
            return 0;
        }
    }
    CR.fence[CR.slot] = f, CR.job[CR.slot] = job;
    return 1;
}

// Creates the DLSS feature of a size; 0 when NGX refuses. The parameter object is the frame's (evaluate). cb: the frame's
// command buffer, or none on the thread that makes features ahead of their first frame (make_main).
static int feature_make(VkCommandBuffer cb, NgxParam *p, struct Size *e, uint32_t w, uint32_t h, uint32_t ow, uint32_t oh,
                        VkFormat cf, VkFormat zf) {
    p_setu(p, "CreationNodeMask", 1);
    p_setu(p, "VisibilityNodeMask", 1);
    p_setu(p, "Width", w);
    p_setu(p, "Height", h);
    p_setu(p, "OutWidth", ow);
    p_setu(p, "OutHeight", oh);
    p_seti(p, "PerfQualityValue", perf_quality(w, ow));
    // IsHDR | MVLowRes | AutoExposure: linear scene light, motion vectors at the render size, no exposure texture
    p_seti(p, "DLSS.Feature.Create.Flags", ((1 << 0) | (1 << 1) | (1 << 6) | dbg_feat_flags()) & ~dbg_feat_clear());
    p_seti(p, "DLSS.Enable.Output.Subrects", 0);
    // The model per mode (NVSDK_NGX_DLSS_Hint_Render_Preset: 1 A ... 11 K, 12 L, 13 M), as NVIDIA recommends for
    // DLSS 4.5 (310.x): K (transformer) for DLAA, Quality and Balanced, M for Performance, L for Ultra Performance.
    // M and L cost more on cards without FP8 (RTX 20/30). dlss_preset (D.preset, preset_check) takes one model for
    // every mode instead.
    int pk = D.preset ? D.preset : 11, pm = D.preset ? D.preset : 13, pl = D.preset ? D.preset : 12;
    p_setu(p, "DLSS.Hint.Render.Preset.DLAA", (unsigned)pk);
    p_setu(p, "DLSS.Hint.Render.Preset.UltraQuality", (unsigned)pk);
    p_setu(p, "DLSS.Hint.Render.Preset.Quality", (unsigned)pk);
    p_setu(p, "DLSS.Hint.Render.Preset.Balanced", (unsigned)pk);
    p_setu(p, "DLSS.Hint.Render.Preset.Performance", (unsigned)pm);
    p_setu(p, "DLSS.Hint.Render.Preset.UltraPerformance", (unsigned)pl);
    // DEBUG-DLSSREFUSE: REKARINA_DLSS_CREATE_REFUSE=<n>: the first n creations are answered as NGX's FAIL_OutOfGPUMemory
    // without asking NGX, to see dl_pause's path on any RTX card
    static int refuse = -1;
    if (refuse < 0) { const char *v = cfg_get("REKARINA_DLSS_CREATE_REFUSE"); refuse = v ? atoi(v) : 0; }
    if (refuse > 0) {
        refuse--;
        D.feat_res = (NgxResult)0xBAD0000Du;
        return 0;
    }
    VkCommandBuffer own = create_cb();
    if (!own && !cb) return D.feat_res = (NgxResult)0, 0;
    if (ngx_count_on()) ngx_watch = own ? own : cb, ngx_cmds = ngx_kernels = 0;   // DEBUG-NGXCMDS
    memset(&ngx_mem, 0, sizeof ngx_mem);
    ngx_phase = 1;
    e->runs = 0;
    NgxResult r = N.create(own ? own : cb, NGX_FEATURE_SUPERSAMPLING, p, &e->feat);
    ngx_phase = 0;
    D.feat_res = r;
    {
        static int told;
        if (ngx_mem.refused || ngx_mem.zero || told++ < 4)
            rt_log("dlaa: NGX's creation (%08x): %d memory calls, %.1f MiB allocated; the driver refused %d (the first: %s, "
                   "%d), %d buffer addresses came back 0", (unsigned)r, ngx_mem.n, ngx_mem.bytes / 1048576.0,
                   ngx_mem.refused, ngx_mem.refused ? ngx_mem.what : "-", (int)ngx_mem.first, ngx_mem.zero);
    }
    if (own && NGX_OK(r) && e->feat && (ngx_mem.refused || ngx_mem.zero) && rt_knob("NGX_ALLOC_GUARD", "1")) {
        // made by NGX's account, but without memory the driver refused it: its first evaluation wrote through a null
        // address (two lost devices on the RTX 5070 with 8 GiB held, "write invalid at 0" from DLSS's kernel): not used.
        // Its first commands are in its own command buffer, dropped unsubmitted (create_drop below).
        rt_log("dlaa: NGX reported the feature made although the driver refused %d of its memory calls: not used",
               ngx_mem.refused + ngx_mem.zero);
        N.release(e->feat);
        e->feat = NULL;
        r = (NgxResult)0xBAD0000Du;   // as NGX's own out of GPU memory (dl_pause)
        D.feat_res = r;
    }
    if (ngx_count_on()) {   // DEBUG-NGXCMDS
        ngx_watch = VK_NULL_HANDLE;
        rt_log("dlaa: NGX's %screation (%08x) recorded %d commands, %d of them kernel launches, into the %s command "
               "buffer (NGX asked for %d command functions; not counted: %s)", NGX_OK(r) && e->feat ? "" : "refused ",
               (unsigned)r, ngx_cmds, ngx_kernels, own ? "creation's own" : "frame's", ngx_asked,
               ngx_uncounted[0] ? ngx_uncounted : "none");
    }
    if (!NGX_OK(r) || !e->feat) {
        if (own) create_drop(own);   // never submitted: whatever NGX recorded before it gave up does not reach the GPU
        reload_refused = 1;          // DEBUG-DLSSRELOAD
        return 0;
    }
    reload_refused = 0;
    if (own && !create_submit(own)) {   // not submitted: the feature's first commands never ran, so it goes too
        N.release(e->feat);
        e->feat = NULL;
        D.feat_res = (NgxResult)0xBAD00001u;
        return 0;
    }
    if (own && cb) full_barrier(cb);   // the frame's DLSS work after the creation's commands (earlier in queue order)
    reload_quick = 0;            // DEBUG-DLSSRELOAD
    D.reset = 1;
    int q = perf_quality(w, ow), pr = q == 0 ? pm : q == 3 ? pl : pk;
    rt_log("dlaa: DLSS feature created at %ux%u -> %ux%u, quality value %d, preset %c (scene format %d, depth format "
           "%d)%s", w, h, ow, oh, q, 'A' + pr - 1, (int)cf, (int)zf, D.fails ? " after a failed try" : "");
    return 1;
}

// The upscalers' own sharpness (REKARINA_UPSCALER_SHARPNESS, live), -1 for auto. 0..100 sharpens the 3D picture of
// DLSS, DLAA and FSR at its own size before the HUD is drawn over it, whatever "Scaling to the window" says: RCAS on
// DLSS's output (sharpen_out), FSR 3.1's and FSR 4's own RCAS (vk_ffx.cpp), FSR 1's RCAS (vk_fsr.c vk_fsr_scene); 0
// none. auto, the default: FSR's and FSR 1's at the Sharpness row's value, DLSS's in the upscaling modes too (before
// the HUD, sharpen_out); DLAA's at the present on the finished picture, its HUD included, and only while the window's
// scaling is FSR (vk_fsr.c vk_fsr_record).
int vk_dlaa_up_sharpness(void) {
    const char *v = cfg_get("REKARINA_UPSCALER_SHARPNESS");
    char *end;
    long n = v && *v ? strtol(v, &end, 10) : 0;
    if (!v || !*v || end == v) return -1;   // unset, auto or not a number
    return n < 0 ? 0 : n > 100 ? 100 : (int)n;
}

static void to_general(VkCommandBuffer cb, VkImage img) {
    VkImageMemoryBarrier2 b = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                               .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                               .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                               .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                               .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                               .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                               .image = img, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &b};
    vkCmdPipelineBarrier2(cb, &di);
}

// DLSS's picture sharpened before the HUD at the upscalers' own sharpness: RCAS from its output into a second image of
// its size (made at the first use, 8 bytes a pixel), which then goes where the picture goes (the scaling dispatch's
// image, or the light target in DLAA). FSR 3.1 and FSR 4 sharpen in their own dispatch and FSR 1 in its own chain. The
// picture to show: the output itself where nothing sharpens. With DLAA's picture past the game's scaler (past_on) the
// Sharpness row takes the scaler's sharpening over at auto, whatever "Scaling to the window" says: the present
// sharpened only through FSR 1's scaling, so with Bilinear the row did nothing there (a tester, 2026-11-29).
//
// In the upscaling modes the Sharpness row works here too at auto, as in the other port of the game (Longshot,
// vk_sharpen.cpp sharpen_run): before, the present sharpened DLSS's finished picture, its HUD included, and only with
// "Scaling to the window" at FSR (vk_fsr.c vk_fsr_record), so with Bilinear the upscaling modes went unsharpened and
// looked soft next to DLAA, whose picture the game's scaler network sharpens (a player, 2026-12-08: "DLSS Quality,
// Balanced and Performance look blurry even at 1440p unless I use DLAA"). REKARINA_DLSS_SHARP_HERE=0 (test): the present's
// sharpening as before.
static int past_on(void);
static int sharp_here(void) {
    static int on = -1;
    if (on < 0) on = rt_knob("DLSS_SHARP_HERE", "1");
    return on && res_dlss_upscales();
}

static int out_sharpness(void) {
    int s = vk_dlaa_up_sharpness();
    return s < 0 && (past_on() || sharp_here()) ? cfg_int("REKARINA_SHARPNESS") : s;
}

// The sharpening itself (shaders/dlss_sharpen.comp, after Longshot's sharpen.comp): RCAS on the square roots of the
// light, the sky left alone and distant surfaces and outlines sharpened less, by this frame's view distances from the
// motion pass (mv_pass, dlaa_mv.comp depth_out). The strength follows the row as RCAS's stops do everywhere else here
// (vk_fsr.c): 0 the strongest, each 50 below 100 halves it. REKARINA_DLSS_SHARP_PASS=0 (test): AMD's RCAS on the
// linear light as before (vk_fsr_sharpen); REKARINA_DLSS_SHARP_DEPTH=0 (test): the same strength everywhere.
#include "dlss_sharpen_spv.h"

typedef struct {   // dlss_sharpen.comp's push constants in its layout
    int32_t size[2], rsize[2];
    float jitter[2], amount, sky_at;
    int32_t deep;
} SharpPush;

static struct {
    int ok;   // -1 not built, 0 failed, 1 ready
    VkDescriptorSetLayout dsl;
    VkPipelineLayout layout;
    VkPipeline pipe;
    VkSampler samp;
} SH = {.ok = -1};

static int sharp_init(void) {
    if (SH.ok >= 0) return SH.ok;
    SH.ok = 0;
    const VkCtx *c = vk_ctx();
    VkDescriptorSetLayoutBinding b[3] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}};
    VkDescriptorSetLayoutCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                           .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                           .bindingCount = 3, .pBindings = b};
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(SharpPush)};
    VkSamplerCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_NEAREST,
                              .minFilter = VK_FILTER_NEAREST, .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
                              .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE};
    VkShaderModuleCreateInfo mi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = sizeof dlss_sharpen_spv,
                                   .pCode = dlss_sharpen_spv};
    VkShaderModule m = VK_NULL_HANDLE;
    if (vkCreateDescriptorSetLayout(c->device, &dci, NULL, &SH.dsl) != VK_SUCCESS) goto fail;
    VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                     .pSetLayouts = &SH.dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
    if (vkCreatePipelineLayout(c->device, &li, NULL, &SH.layout) != VK_SUCCESS ||
        vkCreateSampler(c->device, &si, NULL, &SH.samp) != VK_SUCCESS ||
        vkCreateShaderModule(c->device, &mi, NULL, &m) != VK_SUCCESS)
        goto fail;
    VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m, .pName = "main"},
                                      .layout = SH.layout};
    VkResult r = vk_create_compute(c->device, VK_NULL_HANDLE, &ci, &SH.pipe);
    vkDestroyShaderModule(c->device, m, NULL);
    if (r != VK_SUCCESS) goto fail;
    return SH.ok = 1;
fail:
    rt_log("dlaa: the depth-aware sharpening pass could not be set up: AMD's RCAS on the linear light instead");
    return 0;
}

// deep: e's distances are this frame's (mv_pass ran and wrote them); jx, jy: this frame's jitter as mv_pass took it
static int sharpen_pass(VkCommandBuffer cb, struct Size *e, uint32_t ow, uint32_t oh, int s, int deep, float jx, float jy) {
    static int on = -1, depth_on = -1;
    if (on < 0) on = rt_knob("DLSS_SHARP_PASS", "1"), depth_on = rt_knob("DLSS_SHARP_DEPTH", "1");
    if (!on || !sharp_init()) return vk_fsr_sharpen(cb, e->out_view, e->sharp_view, ow, oh, s) ? 1 : 0;
    deep = deep && depth_on;
    VkDescriptorImageInfo si = {SH.samp, e->out_view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo oi = {VK_NULL_HANDLE, e->sharp_view, VK_IMAGE_LAYOUT_GENERAL};
    // (the current distances, or with deep 0 an image the shader does not read: both made with the size, in GENERAL)
    VkDescriptorImageInfo di = {VK_NULL_HANDLE, e->dist_view[e->dist_cur ^ 1], VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet wr[3] = {
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &si},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &oi},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &di}};
    SharpPush pc = {{(int32_t)ow, (int32_t)oh}, {(int32_t)e->w, (int32_t)e->h}, {deep ? jx : 0.0f, deep ? jy : 0.0f},
                    s >= 100 ? 1.0f : exp2f(-(float)(100 - s) / 50.0f), deep ? e->dist_far : 0.0f, deep};
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, SH.pipe);
    rec_push(vk_pipeline_push_fn(), cb, VK_PIPELINE_BIND_POINT_COMPUTE, SH.layout, 0, 3, wr);
    vkCmdPushConstants(cb, SH.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vkCmdDispatch(cb, (ow + 7) / 8, (oh + 7) / 8, 1);
    return deep ? 3 : 2;
}

static VkImage sharpen_out(VkCommandBuffer cb, struct Size *e, uint32_t ow, uint32_t oh, int deep, float jx, float jy) {
    int s = out_sharpness();
    if (s <= 0 || fsr3() || fsr1() || e->sharp_failed) return e->out;
    if (!e->sharp) {
        VkImageUsageFlags u = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        if (!image2d(ow, oh, VK_FORMAT_R16G16B16A16_SFLOAT, u, &e->sharp, &e->sharp_mem, &e->sharp_view)) {
            const VkCtx *c = vk_ctx();
            if (e->sharp) vmaDestroyImage(c->vma, e->sharp, e->sharp_mem);
            e->sharp = VK_NULL_HANDLE, e->sharp_view = VK_NULL_HANDLE, e->sharp_failed = 1;
            rt_log("dlaa: the sharpened picture's image (%ux%u) could not be made: DLSS's picture goes unsharpened", ow, oh);
            return e->out;
        }
        to_general(cb, e->sharp);
    }
    int how = sharpen_pass(cb, e, ow, oh, s, deep, jx, jy);
    if (!how) return e->out;
    full_barrier(cb);
    static int told = -1;
    if (told != s * 4 + how)
        told = s * 4 + how, rt_log("dlaa: DLSS's picture sharpened before the HUD at %d %% (%s, %ux%u)", s,
                                   how == 3 ? "RCAS on square roots, by distance" : how == 2 ? "RCAS on square roots, no distances this frame"
                                                                                       : "RCAS on linear light", ow, oh);
    return e->sharp;
}

// DLSS 5 (vk_dlss5.inc, included at the end of this file): after DLSS's evaluation, before its picture goes on
static int dlss5_run(VkCommandBuffer cb, VkImage out, VkImageView out_view, uint32_t ow, uint32_t oh, VkImageView zv,
                     VkImageView mv_view, uint32_t w, uint32_t h, int reset);
static int nr_reset_now;   // DLSS's history started over in this evaluation: DLSS 5's does too

// A page of OoT's pause screen or tabbed menu turning: L or R pressed on it (oot_menu_mouse.c oot_pause_turn_ms) within
// REKARINA_DLSS_PAGE_RESET_MS (default 500; 0: off). The menus are drawn into the scene DLSS works on, with no motion of
// their own: on the pause screen the next page slides in as objects of its scene while its camera stands, and on the
// tabbed menu the tab bar moves a few pixels at a switch. DLSS's history kept the old picture over the new one where the
// motion vectors said nothing moved: the tabbed menu's L and R signs and tab names doubled for about a tenth of a
// second at each switch (a reporter's RTX 3080, frame generation off, every DLSS preset; Forgejo #9). Each evaluation in
// that time starts the history anew; the pages stand still again before it ends, and the history builds up from there.
// The press is taken, not the page: the focus that names the pause screen's page comes back only once the new page is
// in, and the tabbed menu has none.
__attribute__((weak)) int oot_pause_turn_ms(void) { return -1; }   // oot_menu_mouse.c; a game without it: never
static int page_turning(void) {
    static int ms = -1;
    if (ms < 0) {
        const char *e = cfg_get("REKARINA_DLSS_PAGE_RESET_MS");
        ms = e && *e ? atoi(e) : 500;
        if (ms < 0) ms = 0;
        if (ms) rt_log("dlaa: a menu's page turning (the pause screen, the tabbed menu) starts the history anew on each of "
                       "its frames for %d ms after the press of L or R (REKARINA_DLSS_PAGE_RESET_MS)", ms);
    }
    if (!ms) return 0;
    int t = oot_pause_turn_ms();
    if (t < 0 || t >= ms) return 0;
    static int last_t = -1;
    if (last_t < 0 || t < last_t) {   // a press since the last such evaluation
        D.turns++;
        if (D.turns <= 20)
            rt_log("dlaa: a menu page turn at frame %llu (%d ms after the press): the history starts anew for "
                   "%d ms", (unsigned long long)__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED), t, ms);
    }
    last_t = t;
    return 1;
}

// ---- What a new scene size needs, made on a thread of its own (REKARINA_UPSCALER_THREAD, default on)
// The first frame at a new size, model or upscaler held the replay thread, and with it the picture, while the library made
// what that size needs: 40 to 150 ms for DLSS features whose model was loaded, 430 ms with the model still to load, 850 ms
// for the first context of AMD's FSR (an RTX 5070, 2026-12-22: the upscaler switched on in the running game). Now a thread
// makes it, and until it is there the frames go as they would without an upscaler: unjittered, through the game's own scaler,
// softer for a few frames instead of standing still. The replay thread calls nothing of the library meanwhile (evaluate
// returns first), as neither library allows two threads at once. A size counts once three frames in a row ask for it: the
// frames already recorded when a setting changes still have the size of before, and made features for nothing.
// The creations stay in the frame where another user of NGX runs beside (frame generation through NGX, DLSS 5) and with
// REKARINA_DLSS_OWN_CREATE=0.
static int dlss5_live(void);   // vk_dlss5.inc
static struct {
    PlatThread *th;
    int done, ok;              // the thread's answer, done written last
    int kind;                  // UP_DLSS, UP_FSR3 (AMD's library) or UP_XESS
    struct Size *e, *full;     // DLSS: the size, and the picture's own for the pause screens (evaluate's early_full) or none
    uint32_t w, h, ow, oh;
    VkFormat cf, zf;
    uint32_t want[4];          // the size asked for last, and by how many frames in a row
    int seen, frames;          // frames: those that waited
    uint64_t t0;
} MK;
static int make_running(void) { return MK.th && !__atomic_load_n(&MK.done, __ATOMIC_ACQUIRE); }

// AMD's FSR ready for a size, on the thread that makes it. An FSR 4 context is made in 20 ms, but the library builds its
// network's programs at the context's first dispatch: 2.1 s of the replay thread with the driver's cache cold (an RTX 5070,
// FSR 4 picked in the running game, 2026-12-22). So that dispatch happens here, on images of its own that go right after it,
// in a command buffer that is submitted (the library's first one also brings its weights to the card) and waited for. The
// first frame starts a new history anyway (make_wait). 0: refused.
static int ffx_ready(uint32_t w, uint32_t h, uint32_t ow, uint32_t oh) {
    if (vk_ffx_have(w, h, ow, oh)) return 1;
    if (!vk_ffx_prepare(w, h, ow, oh)) return 0;
    if (vk_ffx_running()[0] != '4') return 1;
    const VkCtx *c = vk_ctx();
    const uint64_t t0 = plat_now_ns();
    const VkImageUsageFlags in = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    VkFfxImage im[4] = {{VK_NULL_HANDLE, VK_FORMAT_B10G11R11_UFLOAT_PACK32, w, h, 0}, {VK_NULL_HANDLE, VK_FORMAT_R32_SFLOAT, w, h, 0},
                        {VK_NULL_HANDLE, VK_FORMAT_R16G16_SFLOAT, w, h, 0}, {VK_NULL_HANDLE, VK_FORMAT_R16G16B16A16_SFLOAT, ow, oh, 1}};
    VmaAllocation mem[4] = {0};
    VkImageView view[4] = {0};
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkFence f = VK_NULL_HANDLE;
    int ok = 1, ran = 0;
    for (int i = 0; i < 4 && ok; i++)
        ok = image2d(im[i].width, im[i].height, im[i].format, in | (im[i].storage ? VK_IMAGE_USAGE_STORAGE_BIT : 0), &im[i].image, &mem[i],
                     &view[i]);
    VkCommandPoolCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT,
                                  .queueFamilyIndex = c->gfx_family};
    VkFenceCreateInfo fi = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                   .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    ok = ok && vkCreateCommandPool(c->device, &pi, NULL, &pool) == VK_SUCCESS && vkCreateFence(c->device, &fi, NULL, &f) == VK_SUCCESS;
    if (ok) {
        VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool,
                                          .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
        ok = vkAllocateCommandBuffers(c->device, &ai, &cb) == VK_SUCCESS && vkBeginCommandBuffer(cb, &bi) == VK_SUCCESS;
    }
    if (ok) {
        const VkClearColorValue zero = {{0}};
        const VkImageSubresourceRange all = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        for (int i = 0; i < 4; i++) {
            to_general(cb, im[i].image);
            vkCmdClearColorImage(cb, im[i].image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &all);
        }
        full_barrier(cb);
        ran = vk_ffx_upscale(cb, &im[0], &im[1], &im[2], &im[3], 0, 0, 1, 16.67f, 0);
        ok = vkEndCommandBuffer(cb) == VK_SUCCESS;
    }
    if (ok && ran) {
        uint64_t job = vk_sync_submit_upload(cb, f);
        if (!job) {   // no submitter thread: in queue order under the queue lock
            VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb};
            vk_queue_lock();
            ok = vkQueueSubmit(c->gfx_queue, 1, &si, f) == VK_SUCCESS;
            vk_queue_unlock();
        }
        vk_sync_upload_wait(job);
        if (ok && vkWaitForFences(c->device, 1, &f, VK_TRUE, 10ull * 1000 * 1000 * 1000) != VK_SUCCESS)
            return 1;   // a card that hangs or is lost: what it may still use stays
    }
    if (f) vkDestroyFence(c->device, f, NULL);
    if (pool) vkDestroyCommandPool(c->device, pool, NULL);
    for (int i = 0; i < 4; i++) {
        if (view[i]) vkDestroyImageView(c->device, view[i], NULL);
        if (im[i].image) vmaDestroyImage(c->vma, im[i].image, mem[i]);
    }
    rt_log("dlaa: AMD FSR 4's first dispatch at %ux%u -> %ux%u on this thread: %s, %.0f ms", w, h, ow, oh, ran ? "done" : "not made",
           (plat_now_ns() - t0) / 1e6);
    return ran || vk_ffx_prepare(w, h, ow, oh);   // refused at the dispatch: FSR 3.1's context in its place (fsr_version)
}
static void make_main(void *arg) {
    (void)arg;
    if (MK.kind == UP_FSR3) MK.ok = ffx_ready(MK.w, MK.h, MK.ow, MK.oh);
    else if (MK.kind == UP_XESS) MK.ok = vk_xess_prepare(MK.w, MK.h, MK.ow, MK.oh);
    else {
        MK.ok = feature_make(VK_NULL_HANDLE, D.params, MK.e, MK.w, MK.h, MK.ow, MK.oh, MK.cf, MK.zf);
        if (MK.ok && MK.full) feature_make(VK_NULL_HANDLE, D.params, MK.full, MK.ow, MK.oh, MK.ow, MK.oh, MK.cf, MK.zf);
    }
    __atomic_store_n(&MK.done, 1, __ATOMIC_RELEASE);
}
static void make_join(void) {
    if (MK.th) plat_thread_join(MK.th), MK.th = NULL;
}
static int make_wait(void) {   // this frame goes without the upscaler
    MK.frames++;
    vk_actor_end();   // its skinned draws become last frame's all the same (vk_actor.c)
    D.jit_used = 0, D.hold = 4, D.reset = 1;
    return 0;
}
// 1: the frame can go on, what it needs is there (or is made in the frame, below); 0: not yet; -1: refused.
static int make_ahead(VkExec *ex, uint32_t w, uint32_t h, uint32_t ow, uint32_t oh, VkFormat cf, VkFormat zf) {
    static int on = -1;
    if (on < 0) on = rt_knob("UPSCALER_THREAD", "1") && rt_knob("DLSS_OWN_CREATE", "1");
    const int kind = fsr3() ? UP_FSR3 : xess() ? UP_XESS : UP_DLSS;
    if (!on || fsr1() || (kind == UP_FSR3 && own3)) return make_join(), 1;
    if (MK.th) {   // done (evaluate asked make_running)
        make_join();
        rt_log("dlaa: %s for %ux%u -> %ux%u %s in %.0f ms on a thread of its own; %d frames went through the game's scaler "
               "meanwhile", MK.kind == UP_FSR3 ? "AMD FSR" : MK.kind == UP_XESS ? "Intel XeSS" : "DLSS", MK.w, MK.h, MK.ow, MK.oh, MK.ok ? "made ready" : "refused",
               (plat_now_ns() - MK.t0) / 1e6, MK.frames);
        MK.frames = MK.seen = 0;
        if (MK.kind == kind && MK.w == w && MK.h == h && MK.ow == ow && MK.oh == oh && !MK.ok) {
            if (kind != UP_DLSS || D.feat_res) return -1;
            on = 0;   // no command buffer of its own to be had: made in the frame
        }
        if (MK.kind == UP_DLSS) full_barrier(ex->cb);   // DLSS's work after its creation's commands, earlier in queue order
    }
    if (kind == UP_FSR3 ? vk_ffx_have(w, h, ow, oh) : kind == UP_XESS ? vk_xess_have(w, h, ow, oh) : 0) return MK.seen = 0, 1;
    for (int i = 0; kind == UP_DLSS && i < 5; i++)
        if (D.sizes[i].w == w && D.sizes[i].h == h && D.sizes[i].ow == ow && D.sizes[i].oh == oh && D.sizes[i].feat)
            return MK.seen = 0, 1;
    if (!on || (kind == UP_DLSS && (FG.p || dlss5_live()))) return 1;
    if (!cfg_bool("REKARINA_DLAA")) return 0;   // switched off: the scene is already going back to the picture's size
    const uint32_t want[4] = {w, h, ow, oh};
    if (memcmp(want, MK.want, sizeof want)) memcpy(MK.want, want, sizeof want), MK.seen = 0;
    if (++MK.seen < 3) return 0;
    MK.kind = kind, MK.w = w, MK.h = h, MK.ow = ow, MK.oh = oh, MK.cf = cf, MK.zf = zf, MK.e = MK.full = NULL;
    if (kind == UP_DLSS) {
        // the images are made and brought to their layout here, in the frame's command buffer
        if (!D.params && !NGX_OK(N.alloc_params(&D.params))) return 1;
        if (!(MK.e = size_for(ex->cb, w, h, ow, oh))) return 1;
        MK.e->used = D.evals + 1;   // not the least recently used one for the next size_for
        if (!D.early_full && w < ow) {
            D.early_full = 1;
            if ((MK.full = size_for(ex->cb, ow, oh, ow, oh)) && MK.full->feat) MK.full = NULL;
        }
    }
    MK.done = MK.ok = 0, MK.t0 = plat_now_ns();
    if (!(MK.th = plat_thread_new(make_main, NULL, "upscaler"))) return on = 0, 1;
    return 0;
}

// ---- DLSS beside the next frame (REKARINA_ASYNC_DLSS; vk_sync.c "The frame's end beside the next frame")
// The upscale, and DLSS 5 and the sharpening behind it, on the compute queue; the picture's way on (the HUD, the output pass,
// the window) waits for them, the next frame's drawing does not. The idea is Longshot's (gpu/vk/vk_dlss.cpp async_move,
// GPL-3.0). DLSS stays in the frame's own commands
//  - for DLAA, whose picture goes back into the light target, which the next frame draws into first of all: with
//    REKARINA_ASYNC_DLAA=1 it stays out of there and what is left of the frame (the game's anti-aliasing, its scaler's
//    network, the HUD) samples it in the light target's place (dlaa_beside; dlaa_back where something draws into that late);
//  - with frame generation: its pictures are made and shown at the present, from this frame's inputs. But where DLSS's
//    generation runs beside the next frame too it reads copies (vk_fgq.c), which the present takes from what DLSS read;
//  - where the results point was left out (vk_exec.c vk_exec_results_point): the CPU then takes the frame as finished only
//    at its end, and a later end would hold the game;
//  - for a feature's first ASYNC_FIRST evaluations, whose resources NGX still makes and moves;
//  - with the tests that put another picture in place of DLSS's or read its inputs back.
#define ASYNC_FIRST 8
static const char *async_why;   // why the last evaluation stayed on the graphics queue, NULL: it did not
VkCommandBuffer vk_exec_tail_open(VkExec *ex, VkCommandBuffer dlss);   // vk_exec.c
VkCommandBuffer vk_exec_split_here(VkExec *ex);
int vk_sync_results_sent(void);
int vk_ngxsc_on(void);
// Whether the GPU holds the frame, once a frame. Beside the next frame DLSS costs the replay thread 0.1 to 0.2 ms more
// (a part more to submit, what the tail uses noted and compared): 10 % more frames in a field at 3840x2160 on an
// RTX 5070, where the GPU held the frame, 1 to 1.6 % fewer at 2560x1440, where the replay did (2026-12-22). The game's
// own waits for the GPU tell the two apart: 2 ms a frame there, 0.01 here. On at 0.4 ms a frame; off once it has not
// waited for some seconds, and where the waits then come back at once, because this was what ended them, the next try to
// go without it comes twice as late.
#define AG_ON_NS 400000.0
#define AG_OFF_NS 50000.0
#define AG_MOST_NS 4000000.0  // more counts as this: one hitch or a load does not turn it on
#define AG_QUIET 240          // frames without a wait before the first such try
static int async_gpu_holds(void) {
    extern volatile int64_t nvn_gpu_waited_ns;   // nvn_api_obj.c
    static double avg;
    static int on, seen, quiet, need = AG_QUIET, since = 1 << 20;
    static uint64_t at;
    uint64_t now = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED), n = now > at ? now - at : 1;
    at = now;
    double w = (double)plat_xchg64(&nvn_gpu_waited_ns, 0) / (double)n;   // (a menu: frames without an evaluation)
    avg += ((w < AG_MOST_NS ? w : AG_MOST_NS) - avg) / 32;
    if (++seen < 64) return 0;
    if (since < 1 << 20) since++;
    if (!on) {
        if (avg < AG_ON_NS) return 0;
        if (since <= AG_QUIET && need < AG_QUIET * 64) need *= 2;
        else if (since > 16 * AG_QUIET) need = AG_QUIET;
        on = 1, quiet = 0;
        return 1;
    }
    quiet = avg < AG_OFF_NS ? quiet + 1 : 0;
    if (quiet >= need) on = 0, since = 0;
    return on;
}
// Whether the card is nearly full, looked at once a second: the game holds over nine tenths of what the other programs
// leave of it (the budget and 192 MiB where that is not known) for AV_SECS looks in a row, until it was a little under
// that for AV_BACK. Not the budget itself, which keeps 15 % of the card free: the game stands a little over it for minutes
// with nothing slow. The one graphics device lost in play with frame ends beside the next frame (2026-12-22, one run of
// about twenty) was in this state, 11.6 of the card's 11.9 GiB taken; three longer runs in it did not lose the device, and
// the cause is not known. So DLSS stays on the graphics queue in it (REKARINA_ASYNC_DLSS=2 does not look at this).
#define AV_SECS 3
#define AV_BACK 10
static int async_card_full(void) {
    uint64_t vk_mem_vram_real(void);   // vk_memory.c
    static uint64_t next;
    static int state, n;
    uint64_t now = plat_now_ns(), used, budget;
    int exact;
    if (now < next) return state;
    next = now + 1000000000ull;
    uint64_t real = vk_mem_vram_real(), most = 0;
    if (vk_mem_vram(&used, &budget, &exact) && exact) most = real ? real / 10 * 9 : budget + (192ull << 20);
    int over = most && used > (state ? most / 32 * 31 : most);
    n = over != state ? n + 1 : 0;
    if (n >= (state ? AV_BACK : AV_SECS)) state = over, n = 0;
    return state;
}
static int past_on(void);
static int out_sharpness(void);
static int dlaa_async(void) {
    static int on = -1;
    if (on < 0) on = rt_knob("ASYNC_DLAA", "0");
    return on || vk_fgq_async();
}
static int async_want(const struct Size *e, const VkExecTarget *dst, int spatial) {
    if (!vk_sync_tail_can()) return async_why = NULL, 0;
    static int ab = -1, test;
    if (ab < 0) {   // REKARINA_ASYNC_DLSS_AB=<frames> (test): blocks of that many frames off, on, on, off
        const char *v = cfg_get("REKARINA_ASYNC_DLSS_AB");
        ab = v ? atoi(v) : 0;
        test = rt_knob("DLAA_RAW", "0") || rt_knob("DLAA_MVDEBUG", "0") || rt_knob("DLAA_MASKDEBUG", "0") || cfg_get("REKARINA_MV_CHECK");
    }
    const int same = dst == &D.color;   // DLAA
    const int in_place = same ? !D.hl_later || !dlaa_async() || past_on() || out_sharpness() > 0 : dst->width <= D.color.width;
    async_why = fsr3() || xess() || spatial ? "another upscaler" : in_place ? "no upscale in this frame"
              : !D.hl_later ? "it runs at an output pass, not at the scaling dispatch"   // (vk_dlaa_dispatch sets it)
              : vk_dlssg_active() && !vk_fgq_async() ? "the window is Streamline's, frame generation's library"   // (REKARINA_DLSSG_PRELOAD too)
              : vk_fg_wanted() || vk_ngxsc_on() || (!vk_dlssg_active() && (vk_dlssg_wanted() || vk_dlaa_hudless_wanted)) ? "frame generation"
              : !vk_sync_results_sent() ? "the CPU waits for the whole frame" : e->runs < ASYNC_FIRST ? "the first frames of a size or model"
              : test ? "a test of its inputs or picture" : NULL;
    if (!async_why && ab > 0) {
        uint64_t b = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED) / (uint64_t)ab % 4;
        if (b == 0 || b == 3) return 0;
    } else {
        static int always = -1;
        if (always < 0) always = cfg_int("REKARINA_ASYNC_DLSS") >= 2;   // (rt_knob: on or off alone)
        int holds = async_gpu_holds(), full = async_card_full();   // (both look on every frame)
        if (!async_why && !always)
            async_why = full ? "the card's memory is nearly full" : !holds ? "the processor holds the frame, not the GPU" : NULL;
    }
    return !async_why;
}
// One line when DLSS changes its queue, with the reason; at most 60 of them.
static void async_note(int on) {
    static int last = -1, said;
    static const char *last_why;
    if (on < 0 || !vk_sync_tail_can() || (on == last && (on || async_why == last_why))) return;
    static int ab = -1;
    if (ab < 0) ab = cfg_get("REKARINA_ASYNC_DLSS_AB") != NULL;
    if (ab && last >= 0) return;
    last = on, last_why = async_why;
    if (said++ >= 60) return;
    if (on) rt_log("dlaa: DLSS runs on the compute queue beside the next frame from frame %llu on (REKARINA_ASYNC_DLSS)",
                   (unsigned long long)__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED));
    else rt_log("dlaa: DLSS runs on the graphics queue from frame %llu on: %s", (unsigned long long)__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED),
                async_why ? async_why : "its inputs could not be copied");
}
// DLAA beside the next frame: its picture stays in DLSS's own image, and until the frame's end whatever samples the light
// target samples that one (vk_exec_draw.c tex_info). Its alpha reads 1, as that of a target of three channels does.
static int dlaa_beside(struct Size *e, const VkExecTarget *t) {
    if (!e->out_as_light) {
        VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = e->out,
                                    .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = VK_FORMAT_R16G16B16A16_SFLOAT,
                                    .components = {.a = VK_COMPONENT_SWIZZLE_ONE},
                                    .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        if (vkCreateImageView(vk_ctx()->device, &vi, NULL, &e->out_as_light) != VK_SUCCESS) return e->out_as_light = VK_NULL_HANDLE, 0;
    }
    vk_dlaa_swap_img = t->img, vk_dlaa_swap_view = e->out_as_light, vk_dlaa_swap_all = 1;
    return 1;
}
// Something is about to draw into the light target after all (the sun's own light at dawn comes that late): DLAA's picture
// goes in first, as it does in the frame's own commands, and the rest of the frame samples the light target again. The
// next frame's first pass into it then waits for this frame's end on the GPU (vk_sync.c vk_tail_image).
static void dlaa_back(VkExec *ex, const char *what) {
    const struct Size *e = D.last;
    const VkExecTarget *t = &D.color;
    vk_dlaa_swap_img = NULL, vk_dlaa_swap_view = VK_NULL_HANDLE, vk_dlaa_swap_all = 0;
    if (!e || !e->out || !t->image) return;
    vk_exec_par_join();
    vk_exec_pass_end(ex);
    vk_exec_barrier(ex);
    full_barrier(ex->cb);
    VkImageBlit b = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                     .srcOffsets = {{0, 0, 0}, {(int32_t)e->ow, (int32_t)e->oh, 1}},
                     .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, t->level, t->base_layer, 1},
                     .dstOffsets = {{0, 0, 0}, {(int32_t)t->width, (int32_t)t->height, 1}}};
    vkCmdBlitImage(ex->cb, e->out, VK_IMAGE_LAYOUT_GENERAL, t->image, VK_IMAGE_LAYOUT_GENERAL, 1, &b, VK_FILTER_NEAREST);
    full_barrier(ex->cb);
    ex->recorded += 3;
    ex->dirty = VK_EXEC_DIRTY_ALL;
    vk_exec_draw_new_cb();   // what the light target's name stands for changed
    static uint64_t n;
    if (++n <= 3 || n % 3600 == 0)
        rt_log("dlaa: the light target is used by a %s after DLAA ran beside the next frame: the picture goes back into it "
               "first (%llu such frames)", what, (unsigned long long)n);
}
static void dlaa_late_pass(VkExec *ex) {
    for (int i = 0; i < ex->pass_ncolor && i < 8; i++)
        if (ex->color[i].image && ex->color[i].img && ex->color[i].img == vk_dlaa_swap_img) {
            dlaa_back(ex, "render pass");
            return;
        }
}
void vk_dlaa_late_copy(VkExec *ex, const VkTexImage *a, const VkTexImage *b) {   // from it or into it
    if (a == vk_dlaa_swap_img || b == vk_dlaa_swap_img) dlaa_back(ex, "copy");
}
static void dlaa_late_dispatch(VkExec *ex, const GfxShader *cs) {
    const GfxShaderRes *r;
    int n = gfx_shader_resources(cs, GFX_RES_IMG, &r), hit = 0;
    vk_texture_lock();
    for (int i = 0; i < n && !hit; i++) {
        if (r[i].slot < 0 || r[i].slot >= 32) continue;
        uint64_t h = ex->img[5][r[i].slot];
        hit = h && vk_texture_by_id_locked((int)(h & 0xfffff), NULL, NULL) == vk_dlaa_swap_img;
    }
    vk_texture_unlock();
    if (hit) dlaa_back(ex, "dispatch");
}
// The scene's colour and depth into images of DLSS's own: the next frame draws into the game's while DLSS reads. 0: no.
static int async_inputs(VkCommandBuffer cb, struct Size *e, const VkExecTarget *t, const VkExecTarget *z, uint32_t w, uint32_t h) {
    if (e->in_failed) return 0;
    if (e->in_col && (e->in_col_fmt != t->format || e->in_dep_fmt != z->format)) {
        drop_view(e->in_col_view), drop_view(e->in_dep_view);
        drop_image(e->in_col, e->in_col_mem), drop_image(e->in_dep, e->in_dep_mem);
        e->in_col = e->in_dep = VK_NULL_HANDLE;
    }
    if (!e->in_col) {
        VkImageUsageFlags u = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;   // (vk_fgq.c copies the depth on)
        if (!image2d(w, h, t->format, u, &e->in_col, &e->in_col_mem, &e->in_col_view) ||
            !image2d(w, h, z->format, u, &e->in_dep, &e->in_dep_mem, &e->in_dep_view)) {
            drop_view(e->in_col_view), drop_view(e->in_dep_view);
            drop_image(e->in_col, e->in_col_mem), drop_image(e->in_dep, e->in_dep_mem);
            e->in_col = e->in_dep = VK_NULL_HANDLE, e->in_col_view = e->in_dep_view = VK_NULL_HANDLE, e->in_failed = 1;
            rt_log("dlaa: no memory for the copies of DLSS's inputs (%ux%u): it stays on the graphics queue", w, h);
            return 0;
        }
        e->in_col_fmt = t->format, e->in_dep_fmt = z->format;
        VkImageMemoryBarrier2 ib[2];
        for (int i = 0; i < 2; i++)
            ib[i] = (VkImageMemoryBarrier2){.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                                            .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                            .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                            .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                                            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                                            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = i ? e->in_dep : e->in_col,
                                            .subresourceRange = {i ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 2, .pImageMemoryBarriers = ib};
        vkCmdPipelineBarrier2(cb, &di);
    }
    for (int i = 0; i < 2; i++) {
        const VkExecTarget *s = i ? z : t;
        VkImageAspectFlags a = i ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
        VkImageCopy r = {.srcSubresource = {a, s->level, s->base_layer, 1}, .dstSubresource = {a, 0, 0, 1}, .extent = {w, h, 1}};
        vkCmdCopyImage(cb, s->image, VK_IMAGE_LAYOUT_GENERAL, i ? e->in_dep : e->in_col, VK_IMAGE_LAYOUT_GENERAL, 1, &r);
    }
    full_barrier(cb);
    return 1;
}

static int evaluate(VkExec *ex, const VkExecTarget *dst) {   // 0: nothing written (failed, or paused: dl_pause)
    const VkExecTarget *t = &D.color, *z = &D.depth;
    if (!dst) dst = t;
    uint32_t w = t->width, h = t->height, ow = dst->width, oh = dst->height;
    // the scene's draws may still be recorded by the chunk threads (vk_exec.c par_try): the camera they count
    // (vk_dlaa_draw) is read from here on
    vk_exec_par_join();
    VkCommandBuffer cb = ex->cb;
    D.scene_full = w >= ow && h >= oh;   // OoT's pause screens draw their scene at the picture's size (dlss_mode)
    if (make_running()) return make_wait();
    vk_exec_barrier(ex);   // what drew the scene is done (no pass is open here)
    if (D.preset_dirty) {   // another model: features are created with it, so every size gets a new one
        for (int i = 0; i < 5; i++)
            if (!feat_retire(&D.sizes[i])) free_size(&D.sizes[i]);
        D.last = NULL, D.preset_dirty = D.early_full = 0;
    }
    // FSR 1 at the picture's own size: nothing to scale, the scene stays as drawn. Before the size's entry: taken here,
    // every such frame counted as another size (the history reset, frame generation's too, and the "scene is" line in
    // the log each frame: 70,000 lines in a GTX 1060 player's report at 50 % render scale, 2026-11-30).
    int spatial = fsr1();
    if (spatial && dst == t) return 0;
    int ready = make_ahead(ex, w, h, ow, oh, t->format, z->format);
    if (!ready) return make_wait();
    if (ready < 0) {
        if (fsr3()) return dl_pause_mem("AMD FSR", vk_ffx_create_refused(), vk_ffx_create_oom()), 0;
        if (xess()) return dl_pause("Intel XeSS's context", 0), 0;
        return dl_pause("DLSS feature creation", D.feat_res), 0;
    }
    struct Size *e = size_for(cb, w, h, ow, oh);
    if (!e) return dl_pause("work image creation", 0), 0;
    if (e != D.last) {   // another size's history is from another moment
        D.reset = 1, D.why[0]++, e->chars_ok = 0;
        rt_log("dlaa: the scene is %ux%u now (output %ux%u, %llu frames so far)", w, h, ow, oh, (unsigned long long)D.evals);
    }
    if (D.oot_pass && page_turning()) D.reset = 1, D.turn_evals++;
    if (dlss() && !D.params && !NGX_OK(N.alloc_params(&D.params))) return dl_pause("parameter allocation", 0), 0;
    NgxParam *p = D.params;
    VkImageView zv = vk_exec_target_view(z->img, z->format, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_DEPTH_BIT, z->level,
                                         z->base_layer, 1, 0);
    float jx = D.jit_used ? D.ux : 0.0f, jy = D.jit_used ? D.uy : 0.0f;
    D.pj_w = w, D.pj_h = h;
    static int no_mv = -1;
    if (no_mv < 0) no_mv = !rt_knob("DLAA_MV", "1");   // REKARINA_DLAA_MV=0: zero motion (test)
    int masked = 0;
    // DLSS of the frame before on the compute queue may still read the motion vectors and masks written now, and the
    // frame's end behind it the pictures DLSS writes (vk_sync.c "The frame's end beside the next frame")
    int as = async_want(e, dst, spatial);
    // frame generation's copies of DLSS's depth and motion are taken with the copy into the window, the end's last work
    int whole = !as || vk_dlssg_active();
    if (vk_sync_tail_pending(VK_TAIL_DLSS) || (whole && vk_sync_tail_pending(VK_TAIL_ALL))) {
        cb = vk_exec_split_here(ex);
        vk_sync_tail_need(whole ? VK_TAIL_DLSS | VK_TAIL_ALL : VK_TAIL_DLSS);
    }
    // FSR 1 reads no motion; frame generation still does (vk_dlaa_fg_inputs)
    int need_mv = !spatial || vk_fg_wanted() || vk_dlssg_wanted();
    uint32_t slot_before = T.slot;
    // mv_pass: 1 the vectors written, 2 a frame without a camera that held the last one (zero motion, the history
    // kept), 0 no camera to move the history along
    int mvr = need_mv && !no_mv ? mv_pass(ex, e, zv, jx, jy, char_bias(), &masked) : 0;
    vk_actor_end();   // this frame's skinned draws become last frame's (vk_actor.c)
    // The motion passes bound pipelines and descriptors of their own (the camera's compute pass, the characters'
    // graphics pass): the next draw or dispatch binds everything again also when the evaluation below fails or pauses
    // and returns before its own reset. The characters' pass set a viewport and scissor of the scene's size.
    if (need_mv && !no_mv) vk_exec_draw_new_cb(), ex->dirty |= VK_EXEC_DIRTY_VIEWPORT | VK_EXEC_DIRTY_SCISSOR;
    if (need_mv && mvr != 1) {
        VkClearColorValue zero = {{0, 0, 0, 0}};
        VkImageSubresourceRange all = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(cb, e->mv, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &all);
        full_barrier(cb);
        if (!no_mv && !mvr) D.reset = 1, D.why[1]++;   // no camera: the history cannot be moved along
    }
    VkImageView cv = vk_exec_target_view(t->img, t->format, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, t->level,
                                         t->base_layer, 1, 0);
    struct Snap *mk = D.mv_samp && !spatial ? mask_pass(cb, cv, w, h) : NULL;
    int timed = T.on > 0 && T.used[T.slot] && T.slot != slot_before;   // mv_pass began this frame's slot (not at a camera cut)
    if (timed && !as) times_mark(cb, T_DL0);
    uint64_t c0 = timed ? kern_now_ns() : 0;
    if (spatial) {   // FSR 1 (vk_fsr.c vk_fsr_scene): through the recorder like the replay's own commands
        if (!vk_fsr_scene(cb, cv, w, h, e->out_view, ow, oh)) return dl_fail("FSR 1", 0), 0;
        goto evaluated;
    }
    rec_drain();   // NGX records into the command buffer itself: the recorder thread must have made every call so far
    if (timed) T.cpu_drain += kern_now_ns() - c0;
    if (__builtin_expect(vk_uc_on_, 0)) {   // DEBUG-USECHECK: the images NGX, FSR 3.1 or XeSS record their own commands on
        vk_uc_note(cb, (uint64_t)(uintptr_t)t->image, UC_SAMPLED, __builtin_return_address(0));
        vk_uc_note(cb, (uint64_t)(uintptr_t)z->image, UC_SAMPLED, __builtin_return_address(0));
        vk_uc_note(cb, (uint64_t)(uintptr_t)e->mv, UC_SAMPLED, __builtin_return_address(0));
        vk_uc_note(cb, (uint64_t)(uintptr_t)e->out, UC_STORAGE, __builtin_return_address(0));
    }
    if (fsr3()) {   // AMD FSR 4.1 or 3.1 (vk_ffx.cpp) in DLSS's place: the same images, then the same blit below
        if (t->level || t->base_layer || z->level || z->base_layer) return dl_fail("AMD FSR on a target that is not level 0, layer 0", 0), 0;
        target_check(t);
        uint64_t now = plat_now_ns();
        double dt = D.last_eval_ns ? (now - D.last_eval_ns) / 1e6 : 0;
        D.last_eval_ns = now;
        if (own3) {   // FSR 3.1 as the runtime's own passes (vk_fsr3own.c): the same inputs, by their views
            int sharp = vk_dlaa_up_sharpness();
            if (sharp < 0) sharp = cfg_int("REKARINA_SHARPNESS");
            if (!vk_fsr3own_upscale(cb, cv, zv, e->mv_view, e->out_view, w, h, ow, oh, jx, jy, jitter_phases(w, ow), D.reset,
                                    dt > 0 && dt < 100 ? (float)dt : 16.67f, 0, sharp))
                return dl_pause("AMD FSR 3.1 (the runtime's own passes)", 0), 0;
            static int told_own;
            if (!told_own++) rt_log("dlaa: AMD FSR 3.1 (the runtime's own passes) at %ux%u -> %ux%u (scene format %d, depth format %d)",
                                    w, h, ow, oh, (int)t->format, (int)z->format);
            goto evaluated;
        }
        VkFfxImage fc = {t->image, t->format, w, h, 0}, fz = {z->image, z->format, w, h, 0},
                   fm = {e->mv, VK_FORMAT_R16G16_SFLOAT, w, h, 1}, fo = {e->out, VK_FORMAT_R16G16B16A16_SFLOAT, ow, oh, 1};
        if (!vk_ffx_upscale(cb, &fc, &fz, &fm, &fo, jx, jy, D.reset, dt > 0 && dt < 100 ? (float)dt : 16.67f, 0)) {
            return dl_pause_mem("AMD FSR", vk_ffx_create_refused(), vk_ffx_create_oom()), 0;
        }
        // named by the version the library's context reports (vk_ffx_running): FSR 4.1 runs on this path as well
        static int told;
        const char *ver = vk_ffx_running();
        if (!told++) rt_log("dlaa: AMD FSR %s at %ux%u -> %ux%u (scene format %d, depth format %d)", ver[0] ? ver : "3.1",
                            w, h, ow, oh, (int)t->format, (int)z->format);
        goto evaluated;
    }
    if (xess()) {   // Intel XeSS (vk_xess.c): the same images, each with its view
        if (t->level || t->base_layer || z->level || z->base_layer) return dl_fail("Intel XeSS on a target that is not level 0, layer 0", 0), 0;
        target_check(t);
        D.last_eval_ns = plat_now_ns();
        VkImageAspectFlags za = VK_IMAGE_ASPECT_DEPTH_BIT;
        if (z->format == VK_FORMAT_D32_SFLOAT_S8_UINT || z->format == VK_FORMAT_D24_UNORM_S8_UINT || z->format == VK_FORMAT_D16_UNORM_S8_UINT)
            za |= VK_IMAGE_ASPECT_STENCIL_BIT;
        VkXessImage xc = {t->image, cv, t->format, w, h, VK_IMAGE_ASPECT_COLOR_BIT}, xz = {z->image, zv, z->format, w, h, za},
                    xm = {e->mv, e->mv_view, VK_FORMAT_R16G16_SFLOAT, w, h, VK_IMAGE_ASPECT_COLOR_BIT},
                    xo = {e->out, e->out_view, VK_FORMAT_R16G16B16A16_SFLOAT, ow, oh, VK_IMAGE_ASPECT_COLOR_BIT};
        if (!vk_xess_upscale(cb, &xc, &xz, &xm, &xo, jx, jy, D.reset)) return dl_pause("Intel XeSS", 0), 0;
        static int told_xess;
        if (!told_xess++) rt_log("dlaa: Intel XeSS %s at %ux%u -> %ux%u (scene format %d, depth format %d)", vk_xess_version(),
                                 w, h, ow, oh, (int)t->format, (int)z->format);
        goto evaluated;
    }
    if (!e->feat && !feature_make(cb, p, e, w, h, ow, oh, t->format, z->format)) return dl_pause("DLSS feature creation", D.feat_res), 0;
    if (!D.early_full && w < ow && !fsr3() && !spatial) {
        // The game's pause screens draw the scene at the picture's full size (2560x1440 under a 1707x960 scene): that
        // feature is made now, in the scene's first frame behind the loading screen, not when the inventory first opens.
        D.early_full = 1;
        // this frame's entry counts as used now: as the least recently used one size_for would free it (after a wait
        // for the GPU that does not cover this command buffer, which already holds its motion pass and DLSS's work)
        e->used = D.evals + 1;
        struct Size *full = size_for(cb, ow, oh, ow, oh);
        if (full && !full->feat) feature_make(cb, p, full, ow, oh, ow, oh, t->format, z->format);
    }
    target_check(t);
    // DLSS and what follows it up to its finished picture: in the frame's command buffer, or in one of the compute queue
    VkCommandBuffer wcb = cb;
    int was_as = as;
    if (as && (mk || !async_inputs(cb, e, t, z, w, h) || !(wcb = vk_sync_tail_begin()))) as = 0, wcb = cb;
    async_note(as);
    if (as) cv = e->in_col_view, zv = e->in_dep_view;
    if (timed && was_as) vkCmdWriteTimestamp2(wcb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, T.pool, T.slot * T_N + T_DL0);
    NgxResourceVK rc = res_image(cv, as ? e->in_col : t->image, t->format, w, h, VK_IMAGE_ASPECT_COLOR_BIT, 0);
    NgxResourceVK ro = res_image(e->out_view, e->out, VK_FORMAT_R16G16B16A16_SFLOAT, ow, oh, VK_IMAGE_ASPECT_COLOR_BIT, 1);
    NgxResourceVK rz = res_image(zv, as ? e->in_dep : z->image, z->format, w, h, VK_IMAGE_ASPECT_DEPTH_BIT, 0);
    NgxResourceVK rm = res_image(e->mv_view, e->mv, VK_FORMAT_R16G16_SFLOAT, w, h, VK_IMAGE_ASPECT_COLOR_BIT, 0);
    p_setp(p, "Color", &rc);
    p_setp(p, "Output", &ro);
    p_setp(p, "Depth", &rz);
    p_setp(p, "MotionVectors", &rm);
    {   // DEBUG-JSIGN: REKARINA_DLAA_JSIGN bit 0 flips the x offset given to DLSS, bit 1 the y offset, bit 2 swaps nothing
        static int js = -1;
        if (js < 0) { const char *v = cfg_get("REKARINA_DLAA_JSIGN"); js = v ? atoi(v) : 0; }
        p_setf(p, "Jitter.Offset.X", js & 1 ? -jx : jx);
        p_setf(p, "Jitter.Offset.Y", js & 2 ? -jy : jy);
    }
    p_setf(p, "Sharpness", 0.0f);
    p_seti(p, "Reset", D.reset);
    // One bias mask: the reactive one (REKARINA_DLSS_REACTIVE, a test) where it ran, else the characters' (mv_pass), else
    // none. The parameter object is reused, so it is cleared explicitly.
    NgxResourceVK rk = mk ? res_image(mk->mask_view, mk->mask, VK_FORMAT_R8_UNORM, w, h, VK_IMAGE_ASPECT_COLOR_BIT, 0)
                          : res_image(e->mask_view, e->mask, VK_FORMAT_R8_UNORM, w, h, VK_IMAGE_ASPECT_COLOR_BIT, 0);
    p_setp(p, "DLSS.Input.Bias.Current.Color.Mask", mk || masked ? (void *)&rk : NULL);
    p_setu(p, "DLSS.Input.Bias.Current.Color.Subrect.Base.X", 0);
    p_setu(p, "DLSS.Input.Bias.Current.Color.Subrect.Base.Y", 0);
    p_setf(p, "MV.Scale.X", 1.0f);
    p_setf(p, "MV.Scale.Y", 1.0f);
    p_setu(p, "DLSS.Render.Subrect.Dimensions.Width", w);
    p_setu(p, "DLSS.Render.Subrect.Dimensions.Height", h);
    p_setf(p, "DLSS.Pre.Exposure", 1.0f);
    p_setf(p, "DLSS.Exposure.Scale", 1.0f);
    // The time since the previous evaluation, which DLSS weighs its history by; 60 fps before the first and after a
    // gap (a pause, a load), where no history carries over anyway.
    uint64_t now = plat_now_ns();
    double dt = D.last_eval_ns ? (now - D.last_eval_ns) / 1e6 : 0;
    D.last_eval_ns = now;
    p_setf(p, "FrameTimeDeltaInMsec", dt > 0 && dt < 100 ? (float)dt : 16.67f);
    c0 = timed ? kern_now_ns() : 0;
    memset(&ngx_mem, 0, sizeof ngx_mem);
    ngx_phase = 2;
    NgxResult r = N.evaluate(wcb, e->feat, p, NULL);
    ngx_phase = 0;
    e->runs++;
    if (timed) T.cpu_ngx += kern_now_ns() - c0;
    if (ngx_mem.n || ngx_mem.zero) {   // NGX allocates in an evaluation too (its first, a new size)
        static int told;
        if (ngx_mem.refused || ngx_mem.zero || told++ < 8)
            rt_log("dlaa: NGX's evaluation (%08x): %d memory calls, %.1f MiB allocated; the driver refused %d (the first: %s, "
                   "%d), %d buffer addresses came back 0", (unsigned)r, ngx_mem.n, ngx_mem.bytes / 1048576.0,
                   ngx_mem.refused, ngx_mem.refused ? ngx_mem.what : "-", (int)ngx_mem.first, ngx_mem.zero);
    }
    if (!NGX_OK(r)) {
        if (as) vk_sync_tail_abandon();
        return dl_pause("DLSS evaluation", r), 0;
    }
    if (0) {
evaluated:   // the other upscalers, in the frame's command buffer
        wcb = cb, as = 0;
        async_note(0);
    }
    if (timed) times_mark(wcb, T_DL1);   // through the recorder, after NGX's own commands
    nr_reset_now = D.reset;
    D.fg_reset |= D.reset;
    D.fg_menu = D.oot_pass;
    D.reset = 0;
    D.last = e, e->used = D.evals + 1;
    full_barrier(wcb);
    {   // DEBUG-RAW: REKARINA_DLAA_RAW=1 shows the light target itself, scaled bilinearly, in place of DLSS's picture (what
        // the jitter moves and what it leaves); REKARINA_DLAA_PJLOG=<frame>:<frames> logs each frame's offset
        static int raw = -1;
        static uint64_t lf, ln;
        if (raw < 0) {
            raw = rt_knob("DLAA_RAW", "0");
            const char *l = cfg_get("REKARINA_DLAA_PJLOG");
            if (l && sscanf(l, "%llu:%llu", (unsigned long long *)&lf, (unsigned long long *)&ln) != 2) ln = 0;
        }
        uint64_t f = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
        if (ln && f >= lf && f < lf + ln)
            rt_log("PJLOG frame %llu jitter %.5f %.5f used %d scene %ux%u out %ux%u applied %llu restored %llu searched %llu blocks %d contexts %d; "
                   "per frame: scan %.1f us, apply %.1f us, %.1f slots; DLSS ran at the scaling dispatch %llu times, at a pass %llu",
                   (unsigned long long)f, jx, jy, D.jit_used, w, h, ow, oh, (unsigned long long)SJ.applied,
                   (unsigned long long)SJ.restored, (unsigned long long)SJ.searched, SJ.nbind, SJ.nctx,
                   SJ.timed ? SJ.ns_scan / 1e3 / (double)SJ.timed : 0.0, SJ.timed ? SJ.ns_apply / 1e3 / (double)SJ.timed : 0.0,
                   SJ.timed ? (double)SJ.applied / (double)SJ.timed : 0.0, (unsigned long long)D.at_dispatch, (unsigned long long)D.at_pass);
        if (raw) {
            VkImageBlit rb = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, t->level, t->base_layer, 1},
                              .srcOffsets = {{0, 0, 0}, {(int32_t)w, (int32_t)h, 1}},
                              .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                              .dstOffsets = {{0, 0, 0}, {(int32_t)ow, (int32_t)oh, 1}}};
            vkCmdBlitImage(cb, t->image, VK_IMAGE_LAYOUT_GENERAL, e->out, VK_IMAGE_LAYOUT_GENERAL, 1, &rb, VK_FILTER_LINEAR);
            full_barrier(cb);
        }
    }
    if (dlss()) dlss5_run(wcb, e->out, e->out_view, ow, oh, zv, e->mv_view, w, h, nr_reset_now);
    vk_mvcheck_output(cb, e->out, ow, oh);   // REKARINA_MV_CHECK (test)
    // the result into the scene target (DLAA: the bloom, the post passes and the HUD read it and draw over it) or into
    // the scaling pass's target (the HUD draws over it)
    VkImageBlit b = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                     .srcOffsets = {{0, 0, 0}, {(int32_t)ow, (int32_t)oh, 1}},
                     .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, dst->level, dst->base_layer, 1},
                     .dstOffsets = {{0, 0, 0}, {(int32_t)ow, (int32_t)oh, 1}}};
    // REKARINA_DLAA_MVDEBUG=1 (test): the motion vectors in place of the picture, x in red and y in green, render pixels
    // as scene light (the post passes still run over them)
    static int mvdebug = -1;
    if (mvdebug < 0) mvdebug = rt_knob("DLAA_MVDEBUG", "0");
    static int maskdebug = -1;
    if (maskdebug < 0) maskdebug = rt_knob("DLAA_MASKDEBUG", "0");
    // (REKARINA_DLAA_MASKDEBUG=1 shows whichever bias mask DLSS got: the reactive one, or the characters')
    VkImage pic = sharpen_out(wcb, e, ow, oh, mvr == 1 && e->dist_ok, jx, jy);
    if (as) cb = vk_exec_tail_open(ex, wcb);   // the frame so far goes, DLSS behind it; what follows waits for DLSS alone
    VkImage shown = mvdebug ? e->mv : maskdebug && mk ? mk->mask : maskdebug && masked ? e->mask : pic;
    if (shown != pic) b.srcOffsets[1] = (VkOffset3D){(int32_t)w, (int32_t)h, 1};
    D.pic = pic, D.pic_w = ow, D.pic_h = oh;
    if (!(as && dst == t && pic == e->out && dlaa_beside(e, t))) {
        vkCmdBlitImage(cb, shown, VK_IMAGE_LAYOUT_GENERAL, dst->image, VK_IMAGE_LAYOUT_GENERAL, 1, &b, VK_FILTER_NEAREST);
        full_barrier(cb);
        if (dst != t) vk_dlaa_swap_img = t->img, vk_dlaa_swap_view = e->out_view;   // the scaling draw reads DLSS's picture
    }
    if (vk_dlaa_hudless_wanted) {   // frame generation keeps the HUD out of its generated frames
        // At the scaling dispatch the copy waits for the HUD's first pass (hudless_at_pass): the game's anti-aliasing
        // and its scaler still run on the picture in DLAA, the window copy encodes it. At an output pass the HUD is
        // drawn into the same pass, so the copy is DLSS's output now.
        static int at_dlss = -1;
        if (at_dlss < 0) at_dlss = rt_knob("FG_HUDLESS_AT_DLSS", "0");   // REKARINA_FG_HUDLESS_AT_DLSS=1: the old copy point (test)
        // The present takes a HUD-less picture of the game picture's size only (gfx_present.c hudless_record, which
        // says that size here). Where the upscaler's output is smaller (its scene at the render scale with the game's
        // own scaler after it: a Radeon with FSR 3.1 at 67 %, 1707x960 under a 2560x1440 picture), a copy of it was
        // refused at every present and frame generation drew the HUD into its frames. Then the copy waits for the
        // game's picture of that size, as after the scaling dispatch.
        uint32_t ww = __atomic_load_n(&vk_dlaa_hl_want_w, __ATOMIC_RELAXED), wh = __atomic_load_n(&vk_dlaa_hl_want_h, __ATOMIC_RELAXED);
        int smaller = ww && wh && ow < ww && oh < wh;
        if ((D.hl_later || smaller) && !at_dlss) {
            D.hl_wait = 1, D.hl_ow = smaller ? ww : ow, D.hl_oh = smaller ? wh : oh;
            D.hl_pic = dst != t && !smaller ? dst->img : NULL, D.hl_pic_image = dst != t && !smaller ? dst->image : VK_NULL_HANDLE;
            D.hl_pic_addr = D.hl_pic ? D.hl_pic->addr : 0;
            D.hl_eval_w = ow, D.hl_eval_h = oh;
        } else {
            hudless(cb, pic, ow, oh);
            D.hl_early++, D.hl_ow = ow, D.hl_oh = oh;
            hudless_log();
        }
    }
    ex->recorded += 4;
    vk_exec_draw_new_cb();   // NGX bound pipelines and descriptor sets of its own: the next draw binds everything again
    D.jdepth = z->image;
    // for frame generation at this frame's present (vk_dlaa_fg_inputs)
    D.fg_depth = (VkFfxImage){as ? e->in_dep : z->image, z->format, w, h, 0};   // (zv is that one's view)
    D.fg_mv = (VkFfxImage){e->mv, VK_FORMAT_R16G16_SFLOAT, w, h, 1};
    D.fg_depth_view = zv, D.fg_mv_view = e->mv_view;
    D.fg_jx = jx, D.fg_jy = jy;
    __atomic_add_fetch(&D.fg_fresh, 1, __ATOMIC_ACQ_REL);
    next_jitter(w, ow);
    // The scene contexts start again here, where the camera was taken, not at the present (vk_dlaa_frame): the game
    // can submit the next frame's scene before it presents this one, and a reset at the present wiped what the replay
    // had already collected of it. That frame then had no camera: no camera motion, a new DLSS history twice over, and
    // frame generation off for it (a player's RTX 5090 with DLSS-G, 32 such frames in 14400, each a hitch).
    views_reset(), D.cam_taken = 1;
    if (++D.evals == 1 || D.evals == 300 || D.evals % 3600 == 0)   // 300: one early line with the frames counted
        rt_log("dlaa: %llu frames anti-aliased (scene %ux%u, output %ux%u; %llu frames without the DLAA point, %llu with camera "
               "motion, %llu with the characters' mask, %llu without a camera (%llu none seen, %llu snapshot copy gone; "
               "%llu from a draw's copy, %llu scenes begun before the present; %llu held the last camera), %llu jitter holds; "
               "resets: %llu size, %llu "
               "camera (%llu of them cuts), %llu target, %llu in %llu menu page turns; reactive mask %llu, "
               "without its copy %llu)",
               (unsigned long long)D.evals, w, h, ow, oh, (unsigned long long)D.frames_missed,
               (unsigned long long)D.mv_frames, (unsigned long long)D.masked, (unsigned long long)D.mv_none,
               (unsigned long long)D.cam_none_seen, (unsigned long long)D.cam_none_snap, (unsigned long long)D.cam_saved,
               (unsigned long long)D.cam_early, (unsigned long long)D.cam_holds, (unsigned long long)D.holds,
               (unsigned long long)D.why[0], (unsigned long long)D.why[1],
               (unsigned long long)D.cuts, (unsigned long long)D.why[2], (unsigned long long)D.turn_evals,
               (unsigned long long)D.turns, (unsigned long long)R.made, (unsigned long long)R.missed);
    D.fails = 0;   // the next failure has its tries anew (dl_pause)
    return 1;
}

// The HUD-less picture (vk_dlaa_fg_hudless): the game's picture before its HUD (hudless_at_pass; DLSS's output where
// the HUD follows in the same pass), through the encode the game's last pass gives its picture (linear to sRGB), as
// RGBA8 UNORM bytes like the picture the present reads. With HDR (REKARINA_HDR = 1) the game's picture stays float and
// linear up to the present, which encodes it to PQ (vk_hdr_encode): the copy is kept as RGBA16F for the same encode.
// The game's own HDR (native) encodes inside the game, which this cannot follow: no HUD-less picture there.
int vk_dlaa_hudless_wanted;
uint32_t vk_dlaa_hl_want_w, vk_dlaa_hl_want_h;   // the game picture's size the present takes the copy at (gfx_present.c)
uint32_t vk_dlaa_hl_win_w, vk_dlaa_hl_win_h;     // the window texture's, where the picture is only a part of it; else 0
static void hudless(VkCommandBuffer cb, VkImage src, uint32_t w, uint32_t h) {
    const VkCtx *c = vk_ctx();
    int hdr = vk_hdr_wanted() && !vk_hdr_native();
    if (vk_hdr_native()) return;
    VkFormat fmt = hdr ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM;
    if (D.hl && (D.hl_w != w || D.hl_h != h || D.hl_fmt != fmt)) {   // frame generation's queue, held work (free_size)
        vk_queue_lock(), vkDeviceWaitIdle(c->device), vk_queue_unlock();
        drop_view(D.hl_view);
        drop_image(D.hl, D.hl_mem);
        drop_image(D.hl_srgb, D.hl_srgb_mem);
        D.hl = D.hl_srgb = VK_NULL_HANDLE;
    }
    if (!D.hl) {
        VkImageView v2 = VK_NULL_HANDLE;
        VkImageUsageFlags u = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        if ((!hdr && !image2d(w, h, VK_FORMAT_R8G8B8A8_SRGB, u, &D.hl_srgb, &D.hl_srgb_mem, &v2)) ||
            !image2d(w, h, fmt, u | VK_IMAGE_USAGE_STORAGE_BIT, &D.hl, &D.hl_mem, &D.hl_view)) {
            rt_log("dlaa: the HUD-less picture's images could not be made: frame generation sees the HUD");
            vk_dlaa_hudless_wanted = 0;
            return;
        }
        if (v2) vkDestroyImageView(c->device, v2, NULL);
        D.hl_w = w, D.hl_h = h, D.hl_fmt = fmt;
        VkImageMemoryBarrier2 ib[2];
        VkImage im[2] = {D.hl, D.hl_srgb};
        int nim = D.hl_srgb ? 2 : 1;
        for (int i = 0; i < nim; i++)
            ib[i] = (VkImageMemoryBarrier2){.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                                            .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                            .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                            .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                                            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                                            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = im[i],
                                            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = (uint32_t)nim,
                               .pImageMemoryBarriers = ib};
        vkCmdPipelineBarrier2(cb, &di);
    }
    VkImageBlit b = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .srcOffsets = {{0, 0, 0}, {(int32_t)w, (int32_t)h, 1}},
                     .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .dstOffsets = {{0, 0, 0}, {(int32_t)w, (int32_t)h, 1}}};
    vkCmdBlitImage(cb, src, VK_IMAGE_LAYOUT_GENERAL, hdr ? D.hl : D.hl_srgb, VK_IMAGE_LAYOUT_GENERAL, 1, &b,
                   VK_FILTER_NEAREST);
    full_barrier(cb);
    if (hdr) {
        __atomic_add_fetch(&D.hl_fresh, 1, __ATOMIC_ACQ_REL);
        return;
    }
    VkImageCopy cp = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                      .extent = {w, h, 1}};
    vkCmdCopyImage(cb, D.hl_srgb, VK_IMAGE_LAYOUT_GENERAL, D.hl, VK_IMAGE_LAYOUT_GENERAL, 1, &cp);
    full_barrier(cb);
    __atomic_add_fetch(&D.hl_fresh, 1, __ATOMIC_ACQ_REL);
}

static int scene_color(VkFormat f) {
    return f == VK_FORMAT_B10G11R11_UFLOAT_PACK32 || f == VK_FORMAT_R16G16B16A16_SFLOAT;
}

// Two frame shapes. A deferred frame (the G-buffer, several colour targets at the scene size) arms on the light target
// drawn after it and ends the scene at the first pass a quarter as wide (the bloom), as described above. OoT's
// frame has no G-buffer: its light target (B10G11R11 at the scene size, with the D32F scene depth) is drawn into from the
// first opaque pass on, half- and quarter-size effect passes come and go in between, and the scene ends at the pass
// that tonemaps the light target into the 8-bit output target. So without a G-buffer the frame arms on the first
// scene-size light pass and ends at that output pass: at the output size and without depth when DLSS scales up
// (DLSS writes the output and the tonemap samples it through vk_dlaa_swap_img), an sRGB target of the scene size in
// DLAA (DLSS's picture goes back into the light target, which the tonemap then reads).
static int srgb8(VkFormat f) { return f == VK_FORMAT_R8G8B8A8_SRGB || f == VK_FORMAT_B8G8R8A8_SRGB; }

// The output target DLAA runs at. With the game's own HDR (vk_hdr.c vk_hdr_native) the same pass, at the same point of
// the frame, tonemaps into its PQ picture (vk_hdr.c vk_hdr_native_picture) instead of the 8-bit sRGB one; matching sRGB
// alone left DLAA off for the whole run there (no frame anti-aliased) and with it the frame generation that takes
// DLAA's depth and motion.
static int output_target(VkFormat f) { return srgb8(f) || vk_hdr_native_picture(f); }

// A pause screen's output pass (vk_dlaa_pass_): with the game told HDR10 (vk_hdr.c vk_hdr_game, an HDR10 display and
// hdr = 1) its last pass PQ-encodes the picture into a 10-bit window texture (format 64 on Windows) instead of the 8-bit
// sRGB one, so the pause screen's scene went without DLSS there: the game's own anti-aliasing alone, which leaves the
// dither of the hero's hair on the Equipment tab grainy at 4K (a tester's RTX 4060 laptop, rc.31; REKARINA_HDR_GAME_TEST
// shows the same pass on any display). Only here: the other passes that look for the output target keep sRGB alone.
static int pause_output_target(VkFormat f) {
    return output_target(f) || (vk_hdr_game() > 0 && (f == VK_FORMAT_A2B10G10R10_UNORM_PACK32 ||
                                                      f == VK_FORMAT_A2R10G10B10_UNORM_PACK32));
}

// DEBUG-PATHLOG: REKARINA_DLAA_PATHLOG=<frame>:<frames>[,<frame>:<frames>]: the passes of those frames from the scene's
// arming on (targets, and where DLSS ran), and what the draws of passes without depth sample (vk_exec_draw.c tex_info)
int vk_dlaa_pathlog(void) {
    static int state = -1;
    static uint64_t lo[4], n[4];
    static int nw;
    if (state < 0) {
        const char *e = cfg_get("REKARINA_DLAA_PATHLOG");
        state = 0;
        for (const char *p = e; p && *p && nw < 4;) {
            char *end;
            lo[nw] = strtoull(p, &end, 10), n[nw] = *end == ':' ? strtoull(end + 1, &end, 10) : 1;
            nw++, state = 1;
            p = *end == ',' ? end + 1 : "";
        }
    }
    if (!state) return 0;
    uint64_t f = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    for (int i = 0; i < nw; i++)
        if (f >= lo[i] && f < lo[i] + n[i]) return 1;
    return 0;
}

// Frame generation's picture without the HUD is the game's finished picture right before its HUD: frame generation
// tells the HUD apart by what differs between it and the presented frame, and keeps that out of the frames it makes.
// The copy at DLSS's evaluation was taken before passes that still change the picture (OoT in DLAA: the game's own
// anti-aliasing, three dispatches, and its scaler's dispatch run after DLSS, measured in a frame dump), so the
// presented frame differed from it over the whole scene and generation took parts of the scene for interface. So the
// evaluation at the scaling dispatch leaves the copy for later (hl_wait): every dispatch after it that writes a colour
// image of the output's size names the picture (the last one is the one the HUD is drawn into), and the copy is taken
// at the first render pass that draws into that picture (the HUD's) or, in a frame without HUD, into the window texture
// the picture is copied into. A frame that reaches neither has none: frame generation then goes without one for it.
static void hudless_track(VkExec *ex, const GfxShader *cs) {
    const GfxShaderRes *r;
    int n = gfx_shader_resources(cs, GFX_RES_IMG, &r);
    vk_texture_lock();
    for (int i = 0; i < n; i++) {
        if (r[i].slot < 0 || r[i].slot >= 32) continue;
        uint64_t h = ex->img[5][r[i].slot];   // the compute stage's images (NVN_STAGE_CS)
        const VkTexImage *img = h ? vk_texture_by_id_locked((int)(h & 0xfffff), NULL, NULL) : NULL;
        // the picture is float (B10G11R11 or RGBA16F, as the scene); the game's anti-aliasing also writes its blend
        // weights into an RGBA8 image of the output's size (black with coloured edges), which taken for the picture
        // gave frame generation green and yellow slabs and black areas with dots (owner, FSR 3 FG, 2026-11-20)
        if (img && (img->aspect & VK_IMAGE_ASPECT_COLOR_BIT) && img->width == D.hl_ow && img->height == D.hl_oh &&
            img->image && scene_color(img->format))
            D.hl_pic = img, D.hl_pic_image = img->image, D.hl_pic_addr = img->addr;
    }
    vk_texture_unlock();
}

// The HUD-less copies so far, in the log at the first and every 1800th.
static void hudless_log(void) {
    uint64_t n = D.hl_taken + D.hl_window + D.hl_early;
    if (n != 1 && n % 1800) return;
    rt_log("dlaa: frame generation's HUD-less picture %ux%u: %llu taken before the HUD's pass, %llu at the window copy, "
           "%llu at DLSS, %llu frames without one; presents that found a later frame's copy already recorded %llu, "
           "its depth and motion %llu", D.hl_ow, D.hl_oh, (unsigned long long)D.hl_taken,
           (unsigned long long)D.hl_window, (unsigned long long)D.hl_early, (unsigned long long)D.hl_missed,
           (unsigned long long)D.hl_ahead, (unsigned long long)D.fg_ahead);
}

static void hudless_at_pass(VkExec *ex) {
    const VkExecTarget *c = &ex->color[0];
    if (ex->pass_ncolor < 1 || !c->image) return;
    int pic = D.hl_pic && c->img && (c->img == D.hl_pic || (D.hl_pic_addr && c->img->addr == D.hl_pic_addr)) &&
              c->width == D.hl_ow && c->height == D.hl_oh;
    // (the window's texture may be larger than the picture: the console's handheld mode shows its top left 3/4)
    const uint32_t tw = __atomic_load_n(&vk_dlaa_hl_win_w, __ATOMIC_RELAXED), th = __atomic_load_n(&vk_dlaa_hl_win_h, __ATOMIC_RELAXED);
    int window = !pic && ex->pass_ncolor == 1 && !ex->depth.image && output_target(c->format) &&
                 ((c->width == D.hl_ow && c->height == D.hl_oh) || (tw && c->width == tw && c->height == th));
    if (!pic && !window) return;
    D.hl_wait = 0;
    // without the picture found, the upscaler's own output, only where it has the size the copy is taken at
    VkImage src = pic ? c->image : D.hl_pic ? D.hl_pic_image
                : D.last && D.pic && D.hl_eval_w == D.hl_ow && D.hl_eval_h == D.hl_oh ? D.pic : VK_NULL_HANDLE;
    if (!src) return;
    vk_exec_par_join();
    vk_exec_barrier(ex);   // the dispatches that wrote the picture are done (no pass is open here)
    VkCommandBuffer cb = ex->cb;
    full_barrier(cb);
    hudless(cb, src, D.hl_ow, D.hl_oh);
    ex->recorded += 2;
    if (pic) D.hl_taken++;
    else D.hl_window++;
    hudless_log();
}

// DLAA's picture past the game's anti-aliasing and scaler (REKARINA_DLAA_PAST_SCALER=1; unset, on where the network
// is emulated: past_on). In DLAA DLSS runs in place right before the game's post chain first reads the light target
// (vk_dlaa_dispatch), and the chain then still runs on DLSS's picture: the game's anti-aliasing (three dispatches: edges,
// blend weights, the blend into another picture of the scene's size) and its scaler's network (one dispatch, at the
// picture's own size in DLAA), which sharpens it. In the upscaling modes DLSS takes that dispatch's place. Here the
// scaler's dispatch is known by its compute shader: the one of the last dispatch, after DLSS ran in the frame before
// and before the HUD's pass (the first render pass into that dispatch's picture) or the window copy, that wrote a colour
// picture of the scene's size other than the light target. That dispatch is not run and DLSS's picture (sharpened, where
// the upscalers' sharpness asks) is copied into its image instead, so the HUD is drawn over DLSS's picture as the game
// drew it over its scaler's. Until the shader is known, and in a frame where it does not come, the chain runs as before:
// DLSS's picture went into the light target first in any case.
// Unset (auto): on where the network's matrix multiplies are emulated (gfx_shader_coop_matrix 0: GTX 10 and 16, AMD,
// Intel), where the anti-aliasing is FSR's, as plain_wanted takes the plain scaling there with no upscaler: the network
// costs the most there (8 to 9.4 ms of a GTX 1660 Ti's frame at 1440p) and, on a picture of the scene's own size, adds
// only its sharpening, which the upscalers' Sharpness row gives here. 0 and 1 choose.
static int past_on(void) {
    static int on = -1;
    if (on < 0) {
        const char *v = cfg_get("REKARINA_DLAA_PAST_SCALER");
        int set = v && *v && strcmp(v, "auto");
        on = set ? rt_knob("DLAA_PAST_SCALER", "0") : !gfx_shader_coop_matrix;
        if (!set)
            rt_log("dlaa: dlaa_past_scaler = auto: the anti-aliased picture %s", on
                   ? "goes past the game's scaler network (its matrix multiplies are emulated here)"
                   : "goes through the game's scaler network (cooperative matrices run it)");
    }
    return on;
}

static const VkTexImage *past_seen_img;   // the picture of the frame's last such dispatch so far (past_scaler)

// The copy past the scaler shows the picture DLSS made, so whatever is drawn into the light target after DLSS ran
// would be lost with it. A player's laptop (RTX 4060 under Linux, DLAA, the forest at dawn, 2026-12-03) showed whole
// frames without the sun's direct light with dlaa_past_scaler = 1, with or without DLSS's own picture (dlaa_raw = 1),
// and never with dlaa_past_scaler = 0: there the light came after the first dispatch that read the light target, where
// DLSS runs. Such a frame now keeps the chain as before (DLSS's picture in the light target, the late light drawn over
// it, the game's own scaler); the log names the first such pass or dispatch and counts the frames.
static void past_stale(const char *what, const VkTexImage *img, uint32_t w, uint32_t h, int fmt) {
    D.past_wait = 0, D.past_stale++, D.past_missed++;
    static int told;
    if (told++ < 3)
        rt_log("dlaa: the light target (%llx) was drawn into by a %s after DLSS ran (%ux%u, format %d): this frame's "
               "picture goes through the game's scaler, not past it (%llu such frames)",
               img ? (unsigned long long)img->addr : 0ull, what, w, h, fmt, (unsigned long long)D.past_stale);
}

static void past_stale_pass(VkExec *ex) {
    for (int i = 0; i < ex->pass_ncolor && i < 8; i++) {
        const VkExecTarget *c = &ex->color[i];
        if (c->image && c->img && c->img == D.color.img) {
            past_stale("render pass", c->img, c->width, c->height, (int)c->format);
            return;
        }
    }
}

static int past_stale_dispatch(VkExec *ex, const GfxShader *cs) {   // 1: cs writes the light target as a storage image
    const GfxShaderRes *r;
    int n = gfx_shader_resources(cs, GFX_RES_IMG, &r), hit = 0;
    vk_texture_lock();
    for (int i = 0; i < n && !hit; i++) {
        if (r[i].slot < 0 || r[i].slot >= 32) continue;
        uint64_t h = ex->img[5][r[i].slot];
        hit = h && D.color.img && vk_texture_by_id_locked((int)(h & 0xfffff), NULL, NULL) == D.color.img;
    }
    vk_texture_unlock();
    if (hit) past_stale("dispatch", D.color.img, D.color.width, D.color.height, (int)D.color.format);
    return hit;
}

static int past_scaler(VkExec *ex, const GfxShader *cs) {   // 1: the dispatch is replaced
    const GfxShaderRes *r;
    int n = gfx_shader_resources(cs, GFX_RES_IMG, &r);
    const VkTexImage *out = NULL;
    vk_texture_lock();
    for (int i = 0; i < n && !out; i++) {
        if (r[i].slot < 0 || r[i].slot >= 32) continue;
        uint64_t h = ex->img[5][r[i].slot];   // the compute stage's images (NVN_STAGE_CS)
        const VkTexImage *img = h ? vk_texture_by_id_locked((int)(h & 0xfffff), NULL, NULL) : NULL;
        if (img && img->image && (img->aspect & VK_IMAGE_ASPECT_COLOR_BIT) && img != D.color.img &&
            scene_color(img->format) && img->width == D.pic_w && img->height == D.pic_h)
            out = img;
    }
    int take = out && cs == D.past_cs;
    if (take) vk_texture_storage_bound_locked(out);   // the picture is written here, as the dispatch would have
    vk_texture_unlock();
    if (!out) return 0;
    D.past_seen = cs, past_seen_img = out;
    if (!take) return 0;
    vk_exec_par_join();
    vk_exec_pass_end(ex);
    vk_exec_barrier(ex);
    VkCommandBuffer cb = ex->cb;
    full_barrier(cb);
    VkImageBlit b = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                     .srcOffsets = {{0, 0, 0}, {(int32_t)D.pic_w, (int32_t)D.pic_h, 1}},
                     .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                     .dstOffsets = {{0, 0, 0}, {(int32_t)D.pic_w, (int32_t)D.pic_h, 1}}};
    vkCmdBlitImage(cb, D.pic, VK_IMAGE_LAYOUT_GENERAL, out->image, VK_IMAGE_LAYOUT_GENERAL, 1, &b, VK_FILTER_NEAREST);
    full_barrier(cb);
    ex->recorded += 3;
    D.past_wait = 0;
    if (!D.past_done++)
        rt_log("dlaa: DLAA's picture goes past the game's anti-aliasing and scaler: their last dispatch (picture %llx %ux%u "
               "format %d) takes it in its place", (unsigned long long)out->addr, out->width, out->height, (int)out->format);
    return 1;
}

// A render pass while DLAA's picture waits for the scaler's dispatch: the HUD's pass into the last dispatch's picture,
// or the window copy, ends the wait for this frame.
static void past_pass(VkExec *ex) {
    const VkExecTarget *c = &ex->color[0];
    if (ex->pass_ncolor < 1 || !c->image) return;
    if ((past_seen_img && c->img == past_seen_img) || (ex->pass_ncolor == 1 && !ex->depth.image && output_target(c->format)))
        D.past_wait = 0;
}

static int plain_wanted(void);   // below, with the settings
// The game's scaler without DLSS / DLAA / FSR (REKARINA_PLAIN_SCALER=1, live; auto, the default, takes it where the
// network's matrix multiplies are emulated: plain_wanted). With no upscaler the game's own post chain runs as on the console: its anti-aliasing (three dispatches),
// then its scaler's network (one dispatch), which on the console enlarges a 1920x1080 scene and sharpens as it does,
// and here runs on a scene of the picture's own size, where all it adds is that sharpening: halos on hair and leaves
// (a player's shot), the mean luma step between neighbours about 1.7 times the 3D drawn at twice the size and averaged
// down, and the Sharpness row could not take it back. Here the scaler's dispatch is not run: its input (the
// anti-aliased picture) is copied into its output, enlarged by EASU where the scene is smaller than the picture, and
// sharpened by RCAS at the Sharpness row (vk_fsr.c vk_fsr_plain), so the row reaches the picture with no upscaler too,
// before the HUD as the upscalers' sharpening. The dispatch is known as DLAA's (past_scaler): the scene's last pass with
// its depth arms the frame (the composite), and the scaler is the shader of the frame before's last dispatch after it
// that wrote a picture of the scene's size or larger, before the HUD's pass or the window copy. Its input is the image
// of the composite's size and the scene's colour format it samples.
static struct {
    int on;                          // the setting this frame (vk_dlaa_frame)
    int fxaa;                        // REKARINA_EDGE_AA this frame (vk_dlaa_frame): 1 fxaa, 2 smaa, 0 none
    const VkTexImage *comp;          // this frame's composite
    uint32_t w, h;
    int wait;                        // after the composite, before the HUD's pass: the scaler may come
    const GfxShader *cs, *seen;      // the scaler's shader (learnt), this frame's last candidate
    const VkTexImage *seen_img;
    uint64_t done, frames;           // frames whose scaler was replaced / frames with a composite
    uint64_t fx_done;                // frames smoothed (PL.fxaa)
} PL;

static void plain_pass(VkExec *ex) {
    const VkExecTarget *c = &ex->color[0], *z = &ex->depth;
    if (ex->pass_ncolor == 1 && c->img && c->image && scene_color(c->format) && z->image && z->format == VK_FORMAT_D32_SFLOAT &&
        c->width == z->width && c->height == z->height && c->width >= DLAA_SCENE_MIN_W && c->samples <= 1 && !c->is3d) {
        if (!PL.wait) PL.frames++;
        PL.comp = c->img, PL.w = c->width, PL.h = c->height, PL.wait = 1, PL.seen = NULL, PL.seen_img = NULL;
        return;
    }
    if (!PL.wait || ex->pass_ncolor < 1 || !c->image) return;
    if ((PL.seen_img && c->img == PL.seen_img) || (ex->pass_ncolor == 1 && !z->image && output_target(c->format)))
        PL.wait = 0;   // the HUD's pass, or the window copy
}

// net: cs is known as the scaler by its program (gfx_shader_scaler_net), so nothing is learnt and any sizes are taken.
static int plain_dispatch(VkExec *ex, const GfxShader *cs, int net) {   // 1: the dispatch is replaced
    const GfxShaderRes *r;
    int n = gfx_shader_resources(cs, GFX_RES_IMG, &r);
    const VkTexImage *out = NULL, *in = NULL;
    VkFormat in_fmt = VK_FORMAT_UNDEFINED;   // the format the scaler samples its input through
    vk_texture_lock();
    for (int i = 0; i < n && !out; i++) {
        if (r[i].slot < 0 || r[i].slot >= 32) continue;
        uint64_t h = ex->img[5][r[i].slot];
        const VkTexImage *img = h ? vk_texture_by_id_locked((int)(h & 0xfffff), NULL, NULL) : NULL;
        if (img && img->image && (img->aspect & VK_IMAGE_ASPECT_COLOR_BIT) && scene_color(img->format) &&
            (net || (img != PL.comp && img->width >= PL.w && img->height >= PL.h)))
            out = img;
    }
    int take = out && (net || cs == PL.cs);
    if (take) {   // its input: the picture of the composite's size it samples
        int nt = gfx_shader_resources(cs, GFX_RES_TEX, &r);
        for (int i = 0; i < nt && !in; i++) {
            if (r[i].slot < 0 || r[i].slot >= 128) continue;
            uint64_t h = ex->tex[5][r[i].slot];
            view_t v;
            int hv = 0;
            const VkTexImage *img = h ? vk_texture_by_id_locked((int)(h & 0xfffff), &v, &hv) : NULL;
            if (img && img->image && img != out && (img->aspect & VK_IMAGE_ASPECT_COLOR_BIT) && scene_color(img->format) &&
                (net || (img->width == PL.w && img->height == PL.h))) {
                TexVkFormat tf;
                in = img, in_fmt = hv && v.set_format && tex_vk_format(v.format, &tf) ? tf.vk : img->format;
            }
        }
        // The anti-aliasing writes the square roots of the light as RGB9E5 words (docs/oot-xlate.md, "integer image
        // views"), which the scaler samples through an E5B9G9R9 view: the one input the square pass understands
        static int told;
        if (in && in_fmt != VK_FORMAT_E5B9G9R9_UFLOAT_PACK32 && !told++)
            rt_log("dlaa: the game's scaler samples its input as format %d, not the shared-exponent picture the plain "
                   "scaling reads: the scaler stays", (int)in_fmt);
        if (in && in_fmt != VK_FORMAT_E5B9G9R9_UFLOAT_PACK32) in = NULL;
        if (in && (PL.on || net)) vk_texture_storage_bound_locked(out);   // the picture is written here, as the dispatch would have
    }
    vk_texture_unlock();
    if (!out) return 0;
    PL.seen = cs, PL.seen_img = out;
    if (!take || !in) return 0;
    vk_exec_par_join();
    vk_exec_pass_end(ex);
    vk_exec_barrier(ex);   // all to all, or nothing where the last command already is one
    VkCommandBuffer cb = ex->cb;
    int s = cfg_int("REKARINA_SHARPNESS");
    VkImageView iv = vk_exec_target_view(in, in_fmt, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1, 0);
    // Edge smoothing (REKARINA_EDGE_AA = fxaa or smaa) over the anti-aliased picture, before the scaler reads it: into a
    // work image the plain scaling samples, or in place for the game's scaler (vk_fsr.c fx_out)
    VkImageView smooth = VK_NULL_HANDLE, *read = PL.on || net ? &smooth : NULL;
    if (PL.fxaa && !dl_active() && iv && (PL.fxaa == 2 ? vk_fsr_smaa(cb, iv, in->image, in->width, in->height, read)
                                       : vk_fsr_fxaa(cb, iv, in->image, in->width, in->height, read))) {
        if (!smooth) full_barrier(cb);   // the copy back over the input; fx_out made the work image visible
        ex->recorded += PL.fxaa == 2 ? 12 : 4;
        vk_exec_draw_new_cb();   // a pipeline and descriptors of its own: the next draw or dispatch binds everything again
        if (!PL.fx_done++)
            rt_log("dlaa: edge smoothing (%s) over the game's anti-aliased picture %ux%u before its scaler",
                   PL.fxaa == 2 ? "SMAA" : "FXAA", in->width, in->height);
    }
    if (!PL.on && !net) {   // the game's scaler runs, on the smoothed picture
        PL.wait = 0;
        return 0;
    }
    if (!iv || !vk_fsr_plain(cb, smooth ? smooth : iv, in->width, in->height, out->image, out->width, out->height, s)) {
        PL.on = 0;   // no pipeline or view: the scaler runs (this run, until the setting changes)
        return 0;
    }
    full_barrier(cb);
    ex->recorded += 6;
    vk_exec_draw_new_cb();   // RCAS bound a pipeline and descriptors of its own: the next draw binds everything again
    PL.wait = 0;
    if (!PL.done++) {
        const uint8_t *iid = gfx_shader_input_id(cs);
        rt_log("dlaa: the game's scaler (compute program %02x%02x%02x%02x%02x%02x%02x%02x) replaced by a plain scaling: "
               "%ux%u read as format %d -> %ux%u format %d, sharpened at the Sharpness row (%d %%)", iid[0], iid[1], iid[2],
               iid[3], iid[4], iid[5], iid[6], iid[7], in->width, in->height, (int)in_fmt, out->width, out->height,
               (int)out->format, s);
    }
    return 1;
}

// The movies' upscaler (vk_movienet.c, pass 13: 32x8 pixels a workgroup) on a card too slow for its network: the picture
// it samples goes into its output by a filtered blit. The two hold the same numbers, already coded for the screen; the
// output's image is an sRGB one the network writes through a plain view, and a blit into it would code them again, so
// the blit goes into a plain image of its size and a copy, which moves the bytes as they are, into the output. In
// handheld mode the dispatch covers the output's top left part, and so does this.
int codec_movie_live(void);   // ns2_codec.c
static struct { VkImage img; VmaAllocation alloc; VkFormat f; uint32_t w, h; } MB;
static void movie_blit_free(void) {
    if (MB.img) vk_defer_image(MB.img, MB.alloc);
    MB.img = VK_NULL_HANDLE, MB.alloc = NULL, MB.w = MB.h = 0;
}
static VkFormat movie_plain_format(VkFormat f) {   // the format whose numbers are f's bytes; VK_FORMAT_UNDEFINED: not one the blit takes
    switch (f) {
    case VK_FORMAT_R8G8B8A8_SRGB: return VK_FORMAT_R8G8B8A8_UNORM;
    case VK_FORMAT_B8G8R8A8_SRGB: return VK_FORMAT_B8G8R8A8_UNORM;
    case VK_FORMAT_R8G8B8A8_UNORM:
    case VK_FORMAT_B8G8R8A8_UNORM:
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32:
    case VK_FORMAT_A2R10G10B10_UNORM_PACK32: return f;
    default: return VK_FORMAT_UNDEFINED;
    }
}
static int movie_blit_image(VkCommandBuffer cb, VkFormat f, uint32_t w, uint32_t h) {
    if (MB.img && MB.f == f && MB.w == w && MB.h == h) return 1;
    movie_blit_free();
    VkCtx *c = vk_ctx();
    VkImageCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D, .format = f,
                            .extent = {w, h, 1}, .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
                            .tiling = VK_IMAGE_TILING_OPTIMAL,
                            .usage = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, .priority = VK_PRIO_FRAME};
    if (vmaCreateImage(c->vma, &ci, &ai, &MB.img, &MB.alloc, NULL) != VK_SUCCESS) {
        MB.img = VK_NULL_HANDLE;
        return 0;
    }
    MB.f = f, MB.w = w, MB.h = h;
    VkImageMemoryBarrier2 ib = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                                .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                .dstStageMask = VK_PIPELINE_STAGE_2_ALL_TRANSFER_BIT, .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                .image = MB.img, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1, .pImageMemoryBarriers = &ib};
    vkCmdPipelineBarrier2(cb, &di);
    return 1;
}
int vk_dlaa_movie_scale(VkExec *ex, const GfxShader *cs, int gx, int gy) {
    const GfxShaderRes *r;
    const VkTexImage *out = NULL, *in = NULL;
    vk_texture_lock();
    int n = gfx_shader_resources(cs, GFX_RES_IMG, &r);
    for (int i = 0; i < n && !out; i++) {
        uint64_t h = r[i].slot >= 0 && r[i].slot < 32 ? ex->img[5][r[i].slot] : 0;
        const VkTexImage *img = h ? vk_texture_by_id_locked((int)(h & 0xfffff), NULL, NULL) : NULL;
        if (img && img->image && (img->aspect & VK_IMAGE_ASPECT_COLOR_BIT)) out = img;
    }
    n = gfx_shader_resources(cs, GFX_RES_TEX, &r);
    for (int i = 0; i < n; i++) {   // the movie's picture; the other texture is a small noise tile
        uint64_t h = r[i].slot >= 0 && r[i].slot < 128 ? ex->tex[5][r[i].slot] : 0;
        const VkTexImage *img = h ? vk_texture_by_id_locked((int)(h & 0xfffff), NULL, NULL) : NULL;
        if (img && img->image && img != out && (img->aspect & VK_IMAGE_ASPECT_COLOR_BIT) && img->width >= 640 &&
            (!in || img->width > in->width))
            in = img;
    }
    const VkFormat to = out ? movie_plain_format(out->format) : VK_FORMAT_UNDEFINED;
    const int ok = out && in && to && movie_plain_format(in->format) == in->format && in->format;
    if (ok) vk_texture_storage_bound_locked(out);   // the picture is written here, as the dispatch would have
    vk_texture_unlock();
    static int told;
    if (!told++)
        rt_log("dlaa: the movies' upscaler %s: %ux%u format %d -> %ux%u format %d, %dx%d groups",
               ok ? "is a plain scaling" : "stays (its pictures are not what the plain scaling reads)", in ? in->width : 0,
               in ? in->height : 0, in ? (int)in->format : 0, out ? out->width : 0, out ? out->height : 0,
               out ? (int)out->format : 0, gx, gy);
    if (!ok) return 0;
    vk_exec_par_join();
    vk_exec_pass_end(ex);
    vk_exec_barrier(ex);
    const int32_t w = gx * 32 < (int)out->width ? gx * 32 : (int)out->width, h = gy * 8 < (int)out->height ? gy * 8 : (int)out->height;
    const int by_way = to != out->format;
    if (by_way && !movie_blit_image(ex->cb, to, out->width, out->height)) return 0;
    VkImageBlit b = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                     .srcOffsets = {{0, 0, 0}, {(int32_t)in->width, (int32_t)in->height, 1}},
                     .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                     .dstOffsets = {{0, 0, 0}, {w, h, 1}}};
    vkCmdBlitImage(ex->cb, in->image, VK_IMAGE_LAYOUT_GENERAL, by_way ? MB.img : out->image, VK_IMAGE_LAYOUT_GENERAL, 1, &b,
                   VK_FILTER_LINEAR);
    full_barrier(ex->cb);
    if (by_way) {
        VkImageCopy cp = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                          .extent = {(uint32_t)w, (uint32_t)h, 1}};
        vkCmdCopyImage(ex->cb, MB.img, VK_IMAGE_LAYOUT_GENERAL, out->image, VK_IMAGE_LAYOUT_GENERAL, 1, &cp);
        full_barrier(ex->cb);
    }
    ex->recorded += 4;
    return 1;
}

static void vk_dlaa_pass_(VkExec *ex);
void vk_dlaa_pass(VkExec *ex) {
    int armed0 = D.armed, done0 = D.done, ended0 = D.ended;
    if (__builtin_expect(vk_dlaa_swap_all, 0)) dlaa_late_pass(ex);
    if (D.hl_wait) hudless_at_pass(ex);
    if (D.past_wait) past_stale_pass(ex);   // before past_pass: a pass into the light target, not the HUD's
    if (D.past_wait) past_pass(ex);
    if ((PL.on || PL.fxaa) && !dl_active()) plain_pass(ex);
    vk_dlaa_pass_(ex);
    if (vk_dlaa_pathlog()) {
        const VkExecTarget *c = &ex->color[0], *z = &ex->depth;
        rt_log("PATHLOG f %llu pass %u ncolor %d c0 %llx %ux%u fmt %d depth %llx %ux%u fmt %d | armed %d->%d ended %d->%d done %d->%d up %d light %llx",
               (unsigned long long)__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED), (unsigned)ex->pass_serial, ex->pass_ncolor,
               c->img ? (unsigned long long)c->img->addr : 0ull, c->width, c->height, c->image ? (int)c->format : 0,
               z->img ? (unsigned long long)z->img->addr : 0ull, z->width, z->height, z->image ? (int)z->format : 0, armed0, D.armed,
               ended0, D.ended, done0, D.done, D.up, D.color.img ? (unsigned long long)D.color.img->addr : 0ull);
    }
}
static int deferred;   // a scene-size G-buffer was seen: the deferred shape

// OoT scales its picture in compute: after the scene's last pass three dispatches read the light target, the third
// writing the output-sized picture as a storage image; the HUD is then drawn into that picture and it is copied to the
// window. The pass rule above (the first pass larger than the scene runs DLSS) only met the HUD's pass: in a frame with
// no HUD at all (a dialogue between two lines, a cut-scene) no such pass exists, DLSS ran at the window copy, which
// drew the game's own scaled picture over it, and the picture changed between DLSS's and the game's every time the
// interface came or went (the sharpness jump in dialogues). So DLSS runs at the scaling dispatch itself and takes its
// place: the dispatch is not run, DLSS's picture goes into its storage image. The dispatch is known by a storage image
// larger than the armed light target, or (a scene as large as the output, DLAA) the picture the window copy read last
// frame. 1: the dispatch is replaced.
// DLSS's output in play is the game's picture (widescreen.c wide_picture), in handheld mode its top left 3/4 (the
// window target's part the present shows): a candidate of another size is one of the game's effects. On a 720-line
// picture the game draws one at 5/6 of it after the scene (960x600 of 1152x720, in handheld a 720x450 dispatch beside
// the 864x540 picture), on some frames into a single target, and DLSS and FSR ran there: a picture 5/6 of the screen
// and their history started again at each change (a Steam Deck player's soft and shaking FSR, 2026-12-06). Where that
// size never comes (a shape this rule does not know), after 600 frames of passing candidates over the rule goes off and
// the output is the one DLSS wrote lately again (D.disp_*: a smaller candidate is the effect).
int wide_available(void);
void wide_picture(unsigned *w, unsigned *h);
static uint64_t out_hit, out_missed;   // the frame a candidate was the expected size; candidates passed over since
static int out_rule_off;
static int out_is_effect(uint32_t w, uint32_t h, uint64_t fnow, const char *where) {
    unsigned ew = 0, eh = 0;
    if (!out_rule_off && wide_available()) {
        wide_picture(&ew, &eh);
#ifdef GAME_NS2
        if (ov_handheld()) ew = ew * 3 / 4, eh = eh * 3 / 4;
#endif
    }
    int effect;
    if (ew) {
#ifdef GAME_NS2
        effect = !wide_picture_is(w, h, ov_handheld());
#else
        effect = !wide_picture_is(w, h, 0);
#endif
        if (!effect) out_hit = fnow, out_missed = 0;
        else if (++out_missed > 600 && fnow - out_hit > 600) {
            out_rule_off = 1, effect = 0;
            rt_log("dlaa: no %ux%u output in 600 candidates: DLSS takes the first larger picture again (%ux%u, a %s)", ew,
                   eh, w, h, where);
        }
    } else {
        effect = D.disp_frame && fnow - D.disp_frame < 600 && (w < D.disp_w || h < D.disp_h);
    }
    if (!effect) return 0;
    static int told;
    if (!told++)
        rt_log("dlaa: a %ux%u %s after the scene is not the output (the picture is %ux%u): it waits for the output", w, h,
               where, ew ? ew : D.disp_w, ew ? eh : D.disp_h);
    return 1;
}
static void out_seen(uint32_t w, uint32_t h, uint64_t fnow) { D.disp_w = w, D.disp_h = h, D.disp_frame = fnow; }

int vk_dlaa_dispatch(VkExec *ex, const GfxShader *cs) {
    static int on = -1;
    if (on < 0) on = rt_knob("DLAA_AT_DISPATCH", "1");
    if (__builtin_expect(vk_dlaa_swap_all, 0) && cs) dlaa_late_dispatch(ex, cs);
    if (D.hl_wait && cs) hudless_track(ex, cs);   // after the evaluation: the picture the HUD-less copy is taken of
    if (D.past_wait && cs) past_stale_dispatch(ex, cs);   // the light target written after DLSS: no copy this frame
    if (D.past_wait && cs && dl_active() && past_scaler(ex, cs)) return 1;   // DLAA's picture in place of the game's scaler's
    if ((PL.on || PL.fxaa) && PL.wait && cs && !dl_active() && plain_dispatch(ex, cs, 0)) return 1;   // no upscaler: a plain scaling
    if (!on || !dl_active() || D.done || !D.armed || deferred || !cs) return 0;
    const GfxShaderRes *r;
    if (!res_dlss_upscales()) {
        // DLAA, the scene at the output's size: the game's post chain (tone map, its scaler's passes, the HUD) reads the
        // light target from its first compute dispatch on, so DLSS runs in place right before that one and the chain
        // goes on with the anti-aliased picture. At the output pass, where it ran before, the chain had already read
        // the aliased scene and DLSS's picture never reached the screen.
        int nt = gfx_shader_resources(cs, GFX_RES_TEX, &r), reads = 0;
        vk_texture_lock();
        for (int i = 0; i < nt && !reads; i++) {
            if (r[i].slot < 0 || r[i].slot >= 128) continue;
            uint64_t h = ex->tex[5][r[i].slot];
            const VkTexImage *img = h ? vk_texture_by_id_locked((int)(h & 0xfffff), NULL, NULL) : NULL;
            reads = img && img == D.color.img;
        }
        vk_texture_unlock();
        if (!reads) return 0;
        vk_exec_pass_end(ex);
        D.ended = D.done = 1, D.up = 0, D.at_dispatch++;
        D.hl_later = 1;
        int wrote = evaluate(ex, NULL);
        D.hl_later = 0;
        if (wrote && past_on() && D.pic) D.past_wait = 1, past_seen_img = NULL;   // past_scaler
        return 0;
    }
    int n = gfx_shader_resources(cs, GFX_RES_IMG, &r);
    const VkTexImage *out = NULL;
    vk_texture_lock();
    for (int i = 0; i < n && !out; i++) {
        if (r[i].slot < 0 || r[i].slot >= 32) continue;
        uint64_t h = ex->img[5][r[i].slot];   // the compute stage's images (NVN_STAGE_CS)
        const VkTexImage *img = h ? vk_texture_by_id_locked((int)(h & 0xfffff), NULL, NULL) : NULL;
        if (!img || !(img->aspect & VK_IMAGE_ASPECT_COLOR_BIT) || img == D.color.img) continue;
        int larger = img->width > D.color.width && img->height > D.color.height;
        int final = D.out_addr && img->addr == D.out_addr && img->width == D.color.width && img->height == D.color.height;
        if (larger || final) out = img;
    }
    uint64_t fnow = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    if (out && out_is_effect(out->width, out->height, fnow, "dispatch")) out = NULL;   // the game's dispatch runs
    if (out) vk_texture_storage_bound_locked(out);   // the picture is written here, as the dispatch would have
    vk_texture_unlock();
    if (!out) return 0;
    VkExecTarget dst = {.image = out->image, .format = out->format, .view_type = VK_IMAGE_VIEW_TYPE_2D,
                        .aspect = VK_IMAGE_ASPECT_COLOR_BIT, .layers = 1, .width = out->width, .height = out->height,
                        .samples = 1, .img = out};
    vk_exec_pass_end(ex);
    vk_exec_results_point(ex);   // what the CPU can see of the frame is drawn: the scaling and the HUD run beside the next frame
    D.ended = D.done = 1, D.up = out->width > D.color.width;
    D.out_addr = out->addr, D.at_dispatch++;
    out_seen(out->width, out->height, fnow);
    if (vk_dlaa_pathlog())
        rt_log("PATHLOG   DLSS at the scaling dispatch: storage %llx %ux%u vkfmt %d, light %llx %ux%u", (unsigned long long)out->addr,
               out->width, out->height, (int)out->format, D.color.img ? (unsigned long long)D.color.img->addr : 0ull, D.color.width,
               D.color.height);
    D.hl_later = 1;
    int wrote = evaluate(ex, &dst);
    D.hl_later = 0;
    return wrote;   // nothing written (dl_pause): the game's own dispatch scales this frame
}

// The scaler network's dispatch is known by its program, so on a card where its matrix multiplies are emulated the plain
// scaling takes it from the first frame on, and also in a frame where an upscaler runs but did not take it (its scene was
// not armed, or DLAA's picture was not ready). Before, such a dispatch asked for its pipeline first, and with none in the
// driver's cache the picture stayed without its scaling, black, until the driver was through with it: minutes of one
// processor on NVIDIA's (a test with REKARINA_COOP_MATRIX=0 on an RTX 5070: 15 of these programs, one done in three and a
// half minutes). While a pipeline that is wanted is being built, the plain scaling stands in for it on any card.
int vk_dlaa_net_plain(VkExec *ex, const GfxShader *cs, int pending) {
    if (!pending && !(PL.on && (!dl_active() || past_on()))) return 0;
    return plain_dispatch(ex, cs, 1);
}

// The preparation (vk_pipeline.c) leaves out the scaler networks where they never run: 59 programs, each of which held a
// thread of the RTX 5070 test above for longer than the test ran. A player's GTX 1650 prepared for 55 minutes: 0.13 s a
// vertex variant, 0.34 s a fragment one, 3.0 s a compute one on average, and some 47 s for each of its last 23.
int vk_dlaa_net_idle(const GfxShader *cs) { return gfx_shader_scaler_net(cs) == 1 && plain_wanted(); }

static void vk_dlaa_pass_(VkExec *ex) {
    const VkExecTarget *c = &ex->color[0], *z = &ex->depth;
    if (!dl_active() || D.done) return;
    unsigned o[2], s[2];
    res_sizes(o, s);
    // OoT's builds carry no scene or output patch sets, so res_sizes reports placeholders there: the sizes come
    // from the frame itself (the light target's, and the output pass's).
    int scene = z->image && z->format == VK_FORMAT_D32_SFLOAT && z->width >= DLAA_SCENE_MIN_W;
    // The G-buffer: several colour targets with the D32F scene depth. Only the light target drawn after it arms the
    // frame; at night the game draws into the light target alone with the scene depth before the G-buffer too, and
    // DLAA then ran at a small pass ahead of the whole scene, which reached the screen jittered.
    // A pass of that shape smaller than the light target already armed is not one: OoT draws a half-size effect
    // into three targets with a half-size D32F depth after its scene, and taking that for a G-buffer switched every
    // later frame to the deferred shape, where DLSS's and FSR 3.1's smaller modes never found their output pass.
    if (ex->pass_ncolor >= 3 && scene && !(D.armed && (z->width < D.color.width || z->height < D.color.height))) {
        if (!deferred)
            rt_log("dlaa: a G-buffer pass (%d colour targets, depth %ux%u, target 0 format %d): the deferred frame shape",
                   ex->pass_ncolor, z->width, z->height, c->image ? (int)c->format : 0);
        D.gbuf = 1, D.armed = 0, deferred = 1;
        // target 0 is the object-class buffer (RGBA8, the scene size): the characters' bias mask reads its green. A
        // smaller pass of the same shape (640x360, seen while loading) does not replace the scene's in the same frame.
        if (c->image && c->format == VK_FORMAT_R8G8B8A8_UNORM && c->width == z->width && c->height == z->height &&
            c->samples <= 1 && !c->is3d && (!D.ids_ok || c->width >= D.ids.width))
            D.ids = *c, D.ids_ok = 1;
        return;
    }
    // the scene depth is D32F; a D16 target of the scene size also serves one composite pass before the transparents.
    // A smaller pair never takes over an armed one: the camera rune draws a half-size RGBA16F target with a half-size
    // D32F depth after the lighting (852x480 under a 1704x960 scene), and DLSS ran on that and wrote its picture into
    // the scene's own light target, which left every object black.
    if ((D.gbuf || !deferred) && ex->pass_ncolor == 1 && c->image && scene_color(c->format) && scene &&
        c->width == z->width && c->height == z->height &&
        (!D.armed || (c->width >= D.color.width && c->height >= D.color.height)) && c->samples <= 1 && !c->is3d) {
        int first = !D.armed;
        D.color = *c, D.depth = *z, D.armed = 1;
        static int told;
        if (first && !told++)
            rt_log("dlaa: first scene armed: light target %ux%u format %d, depth %ux%u", c->width, c->height, (int)c->format,
                   z->width, z->height);
        if (first) mask_snapshot(ex);   // the lit scene, before the transparents (reactive mask)
        return;
    }
    if (!D.armed) return;
    if (!deferred) {   // OoT's shape: the output pass ends the scene and runs DLSS
        int one = ex->pass_ncolor == 1 && c->image && !z->image && c->image != D.color.image && c->samples <= 1 &&
                  !c->is3d;
        D.oot_pass = 1;   // a pause screen's scene (vk_dlaa_fg_inputs)
        uint64_t fnow = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
        if (one && c->width > D.color.width && c->height > D.color.height) {
            VkExecTarget sub = *c;
#ifdef GAME_NS2
            // Handheld (REKARINA_OPERATION_MODE=handheld): the pause screen's scene goes straight into the 2560x1440
            // window target, whose top left 3/4 is the picture the present shows (nvn_api_obj.c). DLSS made the whole
            // target from a 1920x1080 scene: 1.8 times the pixels for nothing on a laptop's RTX 3050 (41-54 ms a frame,
            // 20 fps in the menu, a tester's log, rc.12), and the shown quarter was the scene's top left enlarged.
            // The same with a picture smaller than the one the game started with (widescreen.c wide_live_present): it is
            // the top left of the window target too.
            unsigned pw = c->width, ph = c->height;
            if (wide_available()) wide_picture(&pw, &ph);
            if (ov_handheld()) pw = pw * 3 / 4, ph = ph * 3 / 4;
            if ((pw < c->width || ph < c->height) && pw >= D.color.width && ph >= D.color.height)
                sub.width = pw, sub.height = ph;
#endif
            if (!out_is_effect(sub.width, sub.height, fnow, "pass")) {
                D.ended = D.done = D.up = 1;
                D.at_pass++;
                out_seen(sub.width, sub.height, fnow);
                evaluate(ex, &sub);
            }
        } else if (one && pause_output_target(c->format) && c->width == D.color.width &&
                   c->height == D.color.height) {
            D.ended = D.done = 1;
            evaluate(ex, NULL);
        }
        D.oot_pass = 0;
        return;
    }
    if (!D.ended) {
        if (!ex->pass_w || ex->pass_w * 4 > D.color.width) return;
        D.ended = 1;
        if (D.color.width >= o[0]) D.done = 1, evaluate(ex, NULL);   // DLAA in place; else wait for the scaling pass
        return;
    }
    // the game's scaling pass: one colour target of the output size, no depth
    if (ex->pass_ncolor == 1 && c->image && !z->image && scene_color(c->format) && c->width > D.color.width &&
        c->width == o[0] && c->height == o[1] && c->samples <= 1 && !c->is3d) {
        D.done = D.up = 1;
        evaluate(ex, c);
    }
}


// Whether the present sharpens DLSS's finished picture (vk_fsr.c vk_fsr_record, RCAS at the Sharpness row on every
// frame, standing or not: following the camera instead switched the sharpening on and off through a dialogue, which
// showed as flicker). Now only DLAA's picture with the game's scaler network after it: with the upscalers' own sharpness
// set (vk_dlaa_up_sharpness), in the upscaling modes (sharp_here) and past the scaler (past_on) DLSS's picture is
// sharpened before the HUD instead (sharpen_out), and the present leaves it alone.
int vk_dlaa_sharpens(void) {
    static int on = -1;
    if (on < 0) on = rt_knob("DLAA_SHARPEN", "1");
    // FSR 1 runs its own RCAS (vk_fsr_scene); past the game's scaler sharpen_out does (out_sharpness)
    return on && dl_active() && !fsr3() && !fsr1() && vk_dlaa_up_sharpness() < 0 && !past_on() && !sharp_here();
}

// The first DLSS feature of a process costs seconds, the model loading and its shaders compiling, and it fell into the
// first frame of the scene (2.3 s measured). One feature made and dropped before the guest starts leaves the next
// creations some 100 ms (the guest is not running: the graphics queue is free, this thread submits alone).
static void vk_dlaa_warm_now(void);
void vk_dlaa_warm(void) {
    if (vk_dlaa_available() && dlss() && cfg_bool("REKARINA_DLAA")) vk_dlaa_warm_now();
}
// Also on the thread that brings DLSS up in the running game (up_main): nothing else of NGX runs meanwhile, and the
// graphics queue is taken under its lock.
static void vk_dlaa_warm_now(void) {
    if (!rt_knob("DLAA_WARM", "1")) return;
    VkCtx *c = vk_ctx();
    uint64_t t0 = plat_now_ns();
    VkCommandPoolCreateInfo pi = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
                                  .flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT, .queueFamilyIndex = c->gfx_family};
    VkCommandPool pool = VK_NULL_HANDLE;
    if (vkCreateCommandPool(c->device, &pi, NULL, &pool) != VK_SUCCESS) return;
    VkCommandBufferAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, .commandPool = pool,
                                      .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkCommandBufferBeginInfo bi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
                                   .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    NgxParam *p = NULL;
    NgxHandle *feat = NULL;
    VkFence fence = VK_NULL_HANDLE;
    VkFenceCreateInfo fi = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    if (vkAllocateCommandBuffers(c->device, &ai, &cb) == VK_SUCCESS && vkBeginCommandBuffer(cb, &bi) == VK_SUCCESS &&
        NGX_OK(N.alloc_params(&p)) && vkCreateFence(c->device, &fi, NULL, &fence) == VK_SUCCESS) {
        int pv = preset_value(), pk = pv ? pv : 11;
        p_setu(p, "CreationNodeMask", 1);
        p_setu(p, "VisibilityNodeMask", 1);
        p_setu(p, "Width", 1707);
        p_setu(p, "Height", 960);
        p_setu(p, "OutWidth", 2560);
        p_setu(p, "OutHeight", 1440);
        p_seti(p, "PerfQualityValue", 2);
        p_seti(p, "DLSS.Feature.Create.Flags", (1 << 0) | (1 << 1) | (1 << 6) | dbg_feat_flags());
        p_seti(p, "DLSS.Enable.Output.Subrects", 0);
        p_setu(p, "DLSS.Hint.Render.Preset.Quality", (unsigned)pk);
        NgxResult r = N.create(cb, NGX_FEATURE_SUPERSAMPLING, p, &feat);
        vkEndCommandBuffer(cb);
        VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &cb};
        vk_queue_lock();
        VkResult sr = vkQueueSubmit(c->gfx_queue, 1, &si, fence);
        vk_queue_unlock();
        if (sr == VK_SUCCESS) vkWaitForFences(c->device, 1, &fence, VK_TRUE, UINT64_MAX);
        rt_log("dlaa: DLSS warmed in %llu ms (result %#x)",
               (unsigned long long)((plat_now_ns() - t0) / 1000000), (unsigned)r);
        if (feat) N.release(feat);
    }
    if (fence) vkDestroyFence(c->device, fence, NULL);
    vkDestroyCommandPool(c->device, pool, NULL);
}

// FSR 1's texture bias: log2 of the scene's share of the picture, AMD's figure for FSR 1 (-0.58 at the quality mode's
// 67 %). A temporal upscaler takes one level more (res_dlss_lod_bias); FSR 1 has no history to hide the shimmer that
// would bring. OoT's share comes from frame_rate.c (res_fixed_scene_share), TotK's from resolution.c.
double res_fixed_scene_share(void);
static float fsr1_bias(void) {
    double s = res_fixed_scene_share();
    if (s > 0) return s < 1 ? (float)log2(s) : 0.0f;
    return res_dlss_upscales() ? res_dlss_lod_bias() + 1.0f : 0.0f;
}

// REKARINA_DLSS, read at each present (the menu switches it live): the scene size of the mode (resolution.c) and the
// texture bias that goes with it while DLSS runs.
static void dlss_mode(void) {
    static char mode[32];
    static int bias_on = -1;
    const char *m = cfg_value("REKARINA_DLSS");
    if (strcmp(m, mode)) {
        snprintf(mode, sizeof mode, "%s", m);
        res_dlss_mode(m);
        bias_on = -1;
    }
    {   // DEBUG-UPSHARPCYCLE: REKARINA_UPSCALER_SHARPNESS_CYCLE (or REKARINA_SHARPNESS_CYCLE, the Sharpness row's)
        // =<v1>,<v2>,...:<presents> steps that sharpness through the values, each for that many presents (one camera,
        // several values in one run)
        static struct { const char *knob, *key; int nv, vals[8], cur; unsigned per; } cy[2] = {
            {"REKARINA_UPSCALER_SHARPNESS_CYCLE", "REKARINA_UPSCALER_SHARPNESS", -1, {0}, -1, 0},
            {"REKARINA_SHARPNESS_CYCLE", "REKARINA_SHARPNESS", -1, {0}, -1, 0}};
        uint64_t presents = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);   // the frame the shots log
        for (int k = 0; k < 2; k++) {
            if (cy[k].nv < 0) {
                cy[k].nv = 0;
                const char *e = cfg_get(cy[k].knob), *colon = e ? strchr(e, ':') : NULL;
                for (const char *p = e; colon && p < colon && cy[k].nv < 8; p++) {
                    cy[k].vals[cy[k].nv++] = atoi(p);
                    while (p < colon && *p != ',') p++;
                }
                cy[k].per = colon ? (unsigned)atoi(colon + 1) : 0;
                if (!cy[k].per) cy[k].nv = 0;
            }
            if (!cy[k].nv) continue;
            int want = cy[k].vals[(presents / cy[k].per) % (unsigned)cy[k].nv];
            if (want == cy[k].cur) continue;
            char v[16];
            snprintf(v, sizeof v, "%d", cy[k].cur = want);
            cfg_set(cy[k].key, v);
            rt_log("dlaa: test cycle: %s %d from frame %llu", cy[k].key, want, (unsigned long long)presents);
        }
    }
    // The texture bias. REKARINA_DLSS_BIAS_FOLLOW=1 (a test): the upscaling modes' extra level below log2(render /
    // output), NVIDIA's -1, is taken by the upscalers' sharpness (the Sharpness row's at auto) in quarter levels: none at
    // 0 %, all of it at 100 %.
    // A scene drawn at the picture's own size takes no upscaling bias: OoT's pause screens draw the hero on the
    // Equipment tab at the picture's size in every mode (vk_dlaa_pass_), and Quality's -1.58 there sampled the hair's
    // textures one and a half levels too fine; DLAA's history could not settle it and the hair stayed grainy and jagged
    // on a standing hero, where DLAA's own picture (bias 0) was smooth (a player at Quality 4K; n48 eq6/eq7, 2026-12-05).
    // The evaluation of the frame before decides (D.scene_full): the first frame of a pause screen still has the bias.
    // REKARINA_DLSS_BIAS_FULL=1: the mode's bias there as before (test).
    static int full_keep = -1;
    if (full_keep < 0) full_keep = rt_knob("DLSS_BIAS_FULL", "0");
    int b = dl_active(), full = b && D.scene_full && !full_keep && (fsr1() || res_dlss_upscales());
    static float bias_now = 0.0f;
    float bias = 0.0f;
    if (full) bias = 0.0f;   // (DLAA keeps its own: REKARINA_DLAA_BIAS below)
    else if (b && fsr1()) bias = fsr1_bias();
    else if (b) {
        static int follow = -1;
        if (follow < 0) follow = rt_knob("DLSS_BIAS_FOLLOW", "0");
        int up = vk_dlaa_up_sharpness();
        float share = !follow ? 1.0f : (float)(up >= 0 ? up : cfg_int("REKARINA_SHARPNESS")) / 100.0f;
        bias = res_dlss_lod_bias_share(share < 0 ? 0.0f : share > 1 ? 1.0f : share);
        if (follow) bias = roundf(bias * 4.0f) / 4.0f;
        // DEBUG-DLAABIAS: REKARINA_DLAA_BIAS=<levels>: a texture bias in DLAA too, where log2(render / output) is 0 and
        // the extra level of the upscaling modes is not taken (the 3D drawn at twice the size samples one level finer)
        static float dlaa_bias = 1e9f;
        if (dlaa_bias > 1e8f) { const char *e = cfg_get("REKARINA_DLAA_BIAS"); dlaa_bias = e && *e ? (float)atof(e) : 0.0f; }
        if (!res_dlss_upscales()) bias += dlaa_bias;
    }
    static int full_was;
    if (b != bias_on || bias != bias_now) {
        static unsigned full_told;
        if (b == bias_on && full != full_was) {
            if (full_told++ < 4)
                rt_log("dlaa: texture bias %.2f: the scene is drawn at %s (switch %u)", bias,
                       full ? "the picture's size (a pause screen)" : "the mode's size again", full_told);
        } else if (b == bias_on && bias != bias_now) rt_log("dlaa: texture bias %.2f with the sharpness", bias);
        bias_on = b, bias_now = bias, vk_sampler_dlss_bias(bias);
    }
    full_was = full;
    // The sharpness slider below its default (80 %) takes back the game's own texture sharpening as well, all of it at
    // 0 % (vk_sampler_sharpness): at a native picture no RCAS runs, and 0 % still showed the game's sharp textures.
    // At the default and above the game's textures stay as they are.
    {   // DEBUG-SHARPAT: REKARINA_SHARPNESS_AT=<frame>:<value> sets the slider at that present (an A/B in one run)
        static int at = -2, val;
        static uint64_t frame;
        if (at == -2) {
            const char *e = cfg_get("REKARINA_SHARPNESS_AT");
            if (!e || sscanf(e, "%d:%d", &at, &val) != 2) at = -1;
        }
        if (at >= 0 && ++frame == (uint64_t)at) {
            char v[16];
            snprintf(v, sizeof v, "%d", val);
            cfg_set("REKARINA_SHARPNESS", v);
        }
    }
    int s = cfg_int("REKARINA_SHARPNESS");
    float take = s >= 80 ? 0.0f : s <= 0 ? 0.5f : 0.5f * (float)(80 - s) / 80.0f;
    static float took = -1.0f;
    if (take != took) {
        took = take;
        vk_sampler_sharpness(take);
        rt_log("dlaa: the game's texture sharpening (LOD bias -0.5) %s at sharpness %d %%", take == 0 ? "as the game has it" :
               take == 0.5f ? "taken back to 0" : "partly taken back", s < 0 ? 0 : s > 100 ? 100 : s);
    }
}


// The preset, read again when a setting changed (the menu); a different one recreates the features at the next DLAA run.
static void preset_check(void) {
    unsigned v = cfg_version();
    if (v == D.cfg_seen) return;
    D.cfg_seen = v;
    int p = preset_value();
    if (p == D.preset) return;
    if (D.evals) {
        if (p) rt_log("dlaa: DLSS preset %c in every mode; the features are created again", 'A' + p - 1);
        else rt_log("dlaa: DLSS presets per mode; the features are created again");
    }
    D.preset = p, D.preset_dirty = 1, D.reset = 1;
}

// REKARINA_PLAIN_SCALER = auto (the default): the plain scaling where the game's scaler network has no tensor cores to
// run on. Its matrix multiplies (HMMA.16816) run on cooperative matrices where the device has them
// (gfx_shader_coop_matrix, vk_device.c) and are emulated in shared memory everywhere else: GTX 10 and 16 cards, AMD's
// RDNA 1 and 2, older cards. There that one dispatch took 8.0 to 9.4 ms of a GTX 1660 Ti's frame of about 28.5 ms of GPU
// work at 2560x1440 (a tester's pass timings, rc.18), against 0.53 ms on an RTX 5070's tensor cores, while the plain
// scaling and its RCAS cost a fraction of a millisecond. With no upscaler the scene has the picture's own size and
// all the network adds is its sharpening, which RCAS gives here at the Sharpness row (a touch softer at the row's
// default, docs/oot-notes.md), as the handheld profiles have had it since 2026-11-29 (cfg.c). 0 and 1 choose.
// The Sharpness row at 0 takes the plain scaling too: a player on an RTX card with the row at 0 and no upscaler still
// saw the network's halos on leaves against the sky (2026-12-15), and 0 means no sharpening at all.
static int plain_wanted(void) {   // (also from the preparation's threads: vk_dlaa_net_idle)
    const char *v = cfg_value("REKARINA_PLAIN_SCALER");
    if (strcmp(v, "auto")) return strcmp(v, "0") != 0;
    int on = !gfx_shader_coop_matrix ? 1 : cfg_int("REKARINA_SHARPNESS") <= 0 ? 2 : 0;
    static int told = -1;
    if (told != on)
        told = on, rt_log("dlaa: plain_scaler = auto: the game's scaler network %s", on == 1
                          ? "gives way to a plain scaling where there is no upscaler (its matrix multiplies are emulated here)"
                          : on ? "gives way to a plain scaling where there is no upscaler (Sharpness 0)"
                          : "stays (cooperative matrices run its matrix multiplies)");
    return on != 0;
}

// Either way the next frame starts a new history from an unjittered frame.
static void up_restart(void) {
    D.reset = 1, D.cam_prev_ok = 0, D.jit_ok = D.jit_used = D.armed = D.done = D.gbuf = D.ended = D.up = 0;
    D.hold = 0;
    D.paused = 0, D.fails = 0, D.pause_final = 0;   // switched on again: tried at once (dl_pause)
    D.past_wait = 0, D.past_seen = NULL, past_seen_img = NULL;
}

// The memory of an upscaler another one took the place of (k), or of the one switched off: given back UP_DROP_FRAMES or
// UP_OFF_FRAMES presents later, when no submission can name it any more, held ones included, so that no wait for the GPU
// stops the frame, and going back to it meanwhile costs nothing.
#define UP_DROP_FRAMES 120
static void dlss5_drop(const char *why);
#define UP_OFF_FRAMES 3600   // (someone comparing the picture with and without it switches back and forth)
static void up_drop(int k) {
    int n = 0;
    if (k == UP_DLSS) {
        for (int i = 0; i < 5; i++)
            if (D.sizes[i].feat && N.release) N.release(D.sizes[i].feat), D.sizes[i].feat = NULL, n++;
        D.early_full = 0;
        dlss5_drop("another upscaler runs");
    } else if (k == UP_XESS) {
        vk_xess_release();
    } else {
        vk_ffx_release();
        vk_fsr3own_images_drop();
    }
    rt_log("dlaa: %s's memory goes back (%d features)", k == UP_DLSS ? "DLSS" : k == UP_XESS ? "XeSS" : "FSR", n);
}

// OoT: the upscaler's switch and its kind follow the settings in the running game. One that was not up in this run yet
// comes up on a thread of its own, its first feature made and dropped there (vk_dlaa_warm: the model's loading and its
// shaders take seconds); the frames keep the one before until it is ready.
#ifdef GAME_OOT
static void up_main(void *arg) {
    int own = 0, k = up_bring(*(int *)arg, &own);
    if (k == UP_DLSS) vk_dlaa_warm_now();
    if (k == UP_FSR3 && !own && K.w) ffx_ready(K.w, K.h, K.ow, K.oh);   // for the scene as it is now
    if (k == UP_XESS && K.w) vk_xess_prepare(K.w, K.h, K.ow, K.oh);
    K.got = k, K.own = own;
    __atomic_store_n(&K.done, 1, __ATOMIC_RELEASE);
}
static void up_switch(int k, int own) {
    int was = !vk_dlaa_available() ? UP_NONE : fsr1() ? UP_FSR1 : fsr3() ? UP_FSR3 : xess() ? UP_XESS : UP_DLSS;
    if (k == was && own == own3) return;
    uint64_t now = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    if (was == UP_DLSS || was == UP_FSR3 || was == UP_XESS) K.drop[was] = now + UP_DROP_FRAMES;
    if (k == UP_DLSS || k == UP_FSR3 || k == UP_XESS) K.drop[k] = 0;
    up_commit(k, own, K.asked);
    D.failed = 0;
    up_restart();
}
static void up_live(void) {
    uint64_t now = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    if (MK.th && !make_running() && !dl_active()) make_join();   // switched off meanwhile: no frame takes it
    const int idle = !K.th && !MK.th;   // no thread is in the libraries: memory may go back
    for (int k = 0; k < 3 && idle; k++)
        if (K.drop[k] && now >= K.drop[k]) K.drop[k] = 0, up_drop(k);
    int on = cfg_bool("REKARINA_DLAA");
    if (!on && !K.off_drop && D.last) K.off_drop = now + UP_OFF_FRAMES;
    if (on) K.off_drop = 0;
    if (K.off_drop && now >= K.off_drop && idle) {
        K.off_drop = 0, D.last = NULL;
        up_drop(UP_DLSS), up_drop(UP_FSR3), up_drop(UP_XESS);
        for (int i = 0; i < 5; i++)
            if (D.sizes[i].out) size_drop(&D.sizes[i]);
    }
    if (K.th) {
        if (!__atomic_load_n(&K.done, __ATOMIC_ACQUIRE)) return;
        plat_thread_join(K.th), K.th = NULL;
        rt_log("dlaa: brought up in %.0f ms on its thread", (plat_now_ns() - K.t0) / 1e6);
        up_switch(K.got, K.own);
    }
    if (!on) return;   // nothing comes up for a switch that is off
    int k = up_asked();
    if (k == K.asked) return;
    static int next = UP_NONE;   // the row stepped past the upscalers between: the one it stops at for 250 ms comes up
    static uint64_t since;
    uint64_t t = plat_now_ns();
    if (k != next) next = k, since = t;
    if (vk_dlaa_available() && t - since < 250000000ull) return;
    next = UP_NONE;
    if (k == UP_DLSS && !N.exts && vk_dlaa_dlss_offered()) return;   // at the next start (vk_dlaa_applies_live)
    if (k == UP_XESS && !vk_xess_device_ready() && vk_xess_offered()) return;   // as well
    K.asked = k;
    static int arg;
    arg = k, K.done = 0, K.t0 = plat_now_ns(), K.w = 0;
    if (D.on && D.last) K.w = D.last->w, K.h = D.last->h, K.ow = D.last->ow, K.oh = D.last->oh;
    if (k == UP_FSR1) up_switch(k, 0);
    else if (!(K.th = plat_thread_new(up_main, &arg, "upscaler"))) {
        up_main(&arg);
        up_switch(K.got, K.own);
    }
}
#endif

void vk_dlaa_frame(void) {
    if (MB.img && !codec_movie_live()) movie_blit_free();   // (vk_dlaa_movie_scale's image)
    vk_dlaa_swap_img = NULL, vk_dlaa_swap_view = VK_NULL_HANDLE, vk_dlaa_swap_all = 0;
#ifdef GAME_OOT
    up_live();
#endif
    if (!K.th && !MK.th) feat_reap();   // no other thread is in NGX
    dlss_mode();
    preset_check();
    // the game's scaler with no upscaler (plain_dispatch): the frame's last candidate is the scaler from now on
    if (PL.seen && PL.seen != PL.cs) PL.cs = PL.seen;
    PL.wait = 0, PL.seen = NULL, PL.seen_img = NULL, PL.comp = NULL;
    PL.on = plain_wanted();
    const char *edge = cfg_value("REKARINA_EDGE_AA");
    PL.fxaa = !strcmp(edge, "fxaa") ? 1 : !strcmp(edge, "smaa") ? 2 : 0;
    vk_fsr_edge_mode(PL.fxaa);   // the work images of a mode switched off go back
    if (PL.on && (PL.frames == 300 || (PL.frames && PL.frames % 18000 == 0))) {
        static uint64_t told;
        if (told != PL.frames)
            told = PL.frames, rt_log("dlaa: the game's scaler replaced by a plain scaling in %llu of %llu frames with a scene",
                                     (unsigned long long)PL.done, (unsigned long long)PL.frames);
    }
    int on = N.available && cfg_bool("REKARINA_DLAA");
    if (on != D.on) {
        rt_log("dlaa: %s", on ? "on" : "off");
        D.on = on;
        up_restart();
        return;
    }
    if (D.hl_wait) D.hl_missed++, D.hl_wait = 0;   // no pass of the HUD or the window copy came: no HUD-less picture
    D.hl_pic = NULL, D.hl_pic_image = VK_NULL_HANDLE, D.hl_pic_addr = 0;
    // DLAA past the game's scaler (past_scaler): the frame's last dispatch of a picture is the scaler's from now on
    if (D.past_seen && D.past_seen != D.past_cs) {
        if (D.past_cs) D.past_missed++;
        D.past_cs = D.past_seen;
    }
    if (D.past_wait) D.past_missed++, D.past_wait = 0;
    D.past_seen = NULL, past_seen_img = NULL;
    if (past_on() && (D.past_done == 300 || (D.past_done && D.past_done % 18000 == 0))) {
        static uint64_t told;
        if (told != D.past_done)
            told = D.past_done, rt_log("dlaa: %llu frames past the game's scaler, %llu evaluated frames not (%llu of them "
                                       "with the light target drawn into after DLSS)", (unsigned long long)D.past_done,
                                       (unsigned long long)D.past_missed, (unsigned long long)D.past_stale);
    }
    if (D.paused && D.on && !D.failed) {   // a failed creation's pause (dl_pause)
        dl_resume_check();
        return;
    }
    if (!dl_active()) return;
    if (__builtin_expect(reload_mode() > 0, 0)) {   // DEBUG-DLSSRELOAD
        static int was;
        int no_scene = perf_scene_frames_ago() >= 30;   // a loading screen (vk_texture.c)
        if (no_scene && !was) {
            int n = 0;
            for (int i = 0; i < 5; i++)
                if (D.sizes[i].out || D.sizes[i].feat) free_size(&D.sizes[i]), n++;   // waits for the GPU first
            D.last = NULL, D.early_full = 0, D.fails = 0;
            static int reloads;
            rt_log("dlaa: DEBUG-DLSSRELOAD: a loading screen: %d sizes freed (reload %d)", n, ++reloads);
        }
        if (!no_scene && was && reload_mode() == 3 && !reload_refused) {   // =3: the scene's creation 6 s into it
            D.paused = 1, D.pause_load = 0, D.pause_until_ns = plat_now_ns() + 6000000000ull;
            rt_log("dlaa: DEBUG-DLSSRELOAD: the scene's DLSS is made 6 s into it");
        }
        was = no_scene;
    }
    if (!D.done) D.frames_missed++;
    if (D.jit_used && !D.done) D.hold = 60, D.holds++;   // jittered but not resolved: that frame shook
    else if (D.hold) D.hold--;
    if (!D.done) D.jit_ok = 0;
    D.armed = D.done = D.jit_used = D.gbuf = D.ended = D.up = D.ids_ok = 0;
    D.pj_n = 0;
    SJ.stamp++, SJ.nctx = 0;
    // a frame whose evaluation took the camera reset the scene contexts there (evaluate): what is collected now is the
    // next frame's; a frame without an evaluation resets them here, as before
    if (D.cam_taken && D.nviews) D.cam_early++;
    if (!D.cam_taken) views_reset();
    D.cam_taken = 0;
}

// ---------------------------------------------------------------- the game's FXAA (REKARINA_FXAA, live)
// the game's FXAA is two full-screen passes after the bloom, just before the HUD: one copies the scene target into a
// scratch target, the other draws the anti-aliased result back over the scene (found by diffing frame dumps with the
// game's own switch, ModelSceneExtensionParam EnableFXAA, on and off). With fxaa = 0 the draws of that second pass's
// fragment shader are skipped, so the scene reaches the HUD as it was. Shaders are known by the FNV-1a hash of their
// SPIR-V, as vk_dump.c names them; a translator change gives new hashes and the switch then does nothing.
// With a scene smaller than the output (the game's own 5/6 render scale, or a DLSS mode) the same shader draws the
// scaled picture into the output-sized target, in a pass without the depth attachment the in-place FXAA has: there it
// is always drawn, whatever fxaa says (skipping it would leave the 3D picture out), unless DLSS already wrote that
// target this frame.
// The stock translator's hash, the one with tools/xlate patch 0010 (PCSS, PR #89) applied, the one with patches 0010
// and 0011 (the shadow filter spread) applied, and that one with the zero_locals job flag (Mesa, vk_caps.c).
// A scaling draw this list misses still scales DLSS's picture, not
// the jittered scene: after DLSS ran, passes larger than the light target sample DLSS's output (vk_dlaa_swap_img).
static const uint64_t FXAA_FS[] = {0xf450003ebeb3dc52ull, 0x0a12f4bc2a9a4fbeull, 0x5c43ae18948d52cbull,
                                   0xaad42238801d31d8ull};

static uint64_t spirv_hash(const GfxShader *s) {
    // per thread: the draws of a stretch come from several (vk_exec.c par_try), and an entry is two words
    static _Thread_local struct { const GfxShader *s; uint64_t h; } tab[8192];
    uintptr_t k = ((uintptr_t)s >> 4) * 0x9E3779B97F4A7C15ull;
    for (uint32_t i = 0, j = (uint32_t)(k >> 51); i < 8192; i++, j = (j + 1) & 8191) {
        if (tab[j].s == s) return tab[j].h;
        if (!tab[j].s) {
            uint64_t words = 0, h = 0xcbf29ce484222325ull;
            const uint8_t *b = (const uint8_t *)gfx_shader_spirv(s, &words);
            for (uint64_t n = 0; b && n < words * 4; n++) h = (h ^ b[n]) * 0x100000001b3ull;
            tab[j].s = s, tab[j].h = h;
            return h;
        }
    }
    return 0;   // table full: no skip
}

int vk_dlaa_skip_draw(VkExec *ex, const GfxShader *fs) {
    static uint64_t frame_read = ~0ull;
    static int fxaa = 1;
    // fxaa = 0 reports once whether it found the game's FXAA draw: the first skip, or a minute of frames (3600) with
    // none, which is what a translator change that moves FXAA_FS looks like on every GPU, with or without DLSS
    static uint64_t fx_off_frames;
    static int fx_found, fx_reported;
    uint64_t f = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    if (f != frame_read) {   // once a frame: the menu switches it live
        frame_read = f, fxaa = cfg_bool("REKARINA_FXAA");
        if (!fxaa && !fx_found && !fx_reported && ++fx_off_frames == 3600) {
            fx_reported = 1;
            rt_log("dlaa: fxaa = 0 found no draw of the game's FXAA in %llu frames (its fragment shader is not in "
                   "FXAA_FS): the FXAA stays on", (unsigned long long)fx_off_frames);
        }
    }
    if (fxaa && !D.up) return 0;   // nothing to skip: no shader lookup per draw at the defaults
    if (!fs) return 0;
    uint64_t h = spirv_hash(fs);
    int known = 0;
    for (size_t i = 0; i < sizeof FXAA_FS / sizeof FXAA_FS[0]; i++) known |= h == FXAA_FS[i];
    if (!known) return 0;
    if (!ex->depth.image) {   // the scaling pass, which DLSS replaced
        static int told;
        if (D.up && !told++) rt_log("dlaa: the game's scaling draw left out, DLSS wrote it (fragment shader %016llx)",
                                    (unsigned long long)h);
        return D.up;
    }
    if (!fxaa && !fx_found) {
        fx_found = 1;
        rt_log("dlaa: fxaa = 0 skips the game's FXAA (fragment shader %016llx)", (unsigned long long)h);
    }
    return !fxaa;
}

// ---------------------------------------------------------------- DLSS Frame Generation through NGX (vk_ngxfg)
// vk_ngxsc.c's swapchain records this at the end of a frame's present command buffer, the frame's picture with its HUD
// in `frame`: NVIDIA's frame generation makes `count` pictures between the previous call's frame and this one into
// out[0..count-1], one evaluation each (MultiFrameIndex 1 to count of MultiFrameCount count). The parameters are the
// ones NVIDIA's helper NGX_VK_EVALUATE_DLSSG sets (DLSS SDK, nvsdk_ngx_helpers_dlssg_vk.h), from what the Streamline
// path tags (vk_dlssg.c vk_dlssg_frame): the depth and motion vectors of the frame DLSS last ran on, its jitter and
// camera, and the picture without the HUD (gfx_present.c hudless_record).
int vk_ngxfg_max(void) { return vk_ngxfg_wanted() && N.dlss && !FG.failed ? FG.max : 0; }
void vk_ngxfg_reset(void) { FG.reset = 1; }

// The feature for the frame's size and format: made at the first evaluation, again after a resize.
static int fg_feature(VkCommandBuffer cb, const VkNgxImage *frame, uint32_t dw, uint32_t dh) {
    if (FG.feat && FG.w == frame->w && FG.h == frame->h && FG.fmt == frame->fmt) return 1;
    if (!FG.p && !NGX_OK(N.alloc_params(&FG.p))) {
        FG.p = NULL, FG.failed = 1;
        rt_log("ngxfg: NGX gave no parameter block: frame generation off for this run");
        return 0;
    }
    if (FG.feat) N.release(FG.feat), FG.feat = NULL;   // the old size's evaluations are done (vk_ngxsc.c drained first)
    p_setu(FG.p, "CreationNodeMask", 1);
    p_setu(FG.p, "VisibilityNodeMask", 1);
    p_setu(FG.p, "Width", frame->w);
    p_setu(FG.p, "Height", frame->h);
    p_setu(FG.p, "DLSSG.BackbufferFormat", (unsigned)frame->fmt);   // NVSDK_NGX_DLSSG_Create_Params: a VkFormat
    NgxResult r = N.create(cb, NGX_FEATURE_FRAME_GENERATION, FG.p, &FG.feat);
    if (!NGX_OK(r) || !FG.feat) {
        FG.feat = NULL, FG.failed = 1;
        rt_log("ngxfg: NGX refused the frame generation feature (%08x): frame generation off for this run", (unsigned)r);
        return 0;
    }
    FG.w = frame->w, FG.h = frame->h, FG.fmt = frame->fmt, FG.reset = 1;
    rt_log("ngxfg: frame generation feature for %ux%u pictures (format %d); depth and motion vectors %ux%u", frame->w,
           frame->h, (int)frame->fmt, dw, dh);
    return 1;
}

// A subrectangle from the top left corner: DLSSG.<what>SubrectBaseX/BaseY/Width/Height.
static void fg_rect(const char *what, uint32_t w, uint32_t h) {
    static const char *const part[4] = {"BaseX", "BaseY", "Width", "Height"};
    const unsigned v[4] = {0, 0, w, h};
    char k[96];
    for (int i = 0; i < 4; i++) snprintf(k, sizeof k, "DLSSG.%sSubrect%s", what, part[i]), p_setu(FG.p, k, v[i]);
}

int vk_ngxfg_evaluate(VkCommandBuffer cb, const VkNgxImage *frame, const VkNgxImage *hudless, const VkNgxImage *out,
                      int count) {
    if (!vk_ngxfg_max() || count < 1) return 0;
    if (count > FG.max) count = FG.max;
    VkFfxImage d, m;
    VkImageView dv, mv;
    VkDlaaCamera cam;
    float jx = 0, jy = 0;
    int reset = 0;
    if (!vk_dlaa_fg_inputs(&d, &m, &jx, &jy, &reset) || !vk_dlaa_fg_views(&dv, &mv) || !vk_dlaa_fg_camera(&cam)) {
        FG.reset = 1;   // no inputs for this frame (a pause screen, no DLSS this frame): the next one starts afresh
        return 0;
    }
    if (!fg_feature(cb, frame, d.width, d.height)) return 0;
    NgxParam *p = FG.p;
    NgxResourceVK rframe = res_image(frame->view, frame->img, frame->fmt, frame->w, frame->h, VK_IMAGE_ASPECT_COLOR_BIT, 0);
    NgxResourceVK rdepth = res_image(dv, d.image, d.format, d.width, d.height, VK_IMAGE_ASPECT_DEPTH_BIT, 0);
    NgxResourceVK rmv = res_image(mv, m.image, m.format, m.width, m.height, VK_IMAGE_ASPECT_COLOR_BIT, 0);
    NgxResourceVK rhl;
    if (hudless) rhl = res_image(hudless->view, hudless->img, hudless->fmt, hudless->w, hudless->h, VK_IMAGE_ASPECT_COLOR_BIT, 0);
    const struct { const char *k; void *v; } ptrs[] = {
        {"DLSSG.Backbuffer", &rframe}, {"DLSSG.MVecs", &rmv}, {"DLSSG.Depth", &rdepth},
        {"DLSSG.HUDLess", hudless ? &rhl : NULL}, {"DLSSG.UI", NULL}, {"DLSSG.UIAlpha", NULL},
        {"DLSSG.BidirectionalDistortionField", NULL}, {"DLSSG.OutputReal", NULL},
        {"DLSSG.OutputDisableInterpolation", NULL},
        {"DLSSG.CameraViewToClip", cam.view_to_clip}, {"DLSSG.ClipToCameraView", cam.clip_to_view},
        {"DLSSG.ClipToLensClip", NULL}, {"DLSSG.ClipToPrevClip", cam.clip_to_prev_clip},
        {"DLSSG.PrevClipToClip", cam.prev_clip_to_clip}};
    for (size_t i = 0; i < sizeof ptrs / sizeof *ptrs; i++) p_setp(p, ptrs[i].k, ptrs[i].v);
    const struct { const char *k; float v; } floats[] = {
        {"DLSSG.JitterOffsetX", jx}, {"DLSSG.JitterOffsetY", jy},
        {"DLSSG.MvecScaleX", 1.0f / (float)m.width}, {"DLSSG.MvecScaleY", 1.0f / (float)m.height},   // render pixels
        {"DLSSG.CameraPinholeOffsetX", 0}, {"DLSSG.CameraPinholeOffsetY", 0},
        {"DLSSG.CameraNear", 0.1f}, {"DLSSG.CameraFar", 1e8f},   // OoT's projection, as vk_dlssg.c gives Streamline
        {"DLSSG.CameraFOV", cam.fov_y}, {"DLSSG.CameraAspectRatio", cam.aspect}};
    for (size_t i = 0; i < sizeof floats / sizeof *floats; i++) p_setf(p, floats[i].k, floats[i].v);
    static const char axis[3] = {'X', 'Y', 'Z'};
    const struct { const char *k; const float *v; } vecs[] = {
        {"Pos", cam.pos}, {"Up", cam.up}, {"Right", cam.right}, {"Fwd", cam.fwd}};
    for (size_t i = 0; i < sizeof vecs / sizeof *vecs; i++)
        for (int a = 0; a < 3; a++) {
            char k[48];
            snprintf(k, sizeof k, "DLSSG.Camera%s%c", vecs[i].k, axis[a]);
            p_setf(p, k, vecs[i].v[a]);
        }
    const struct { const char *k; unsigned v; } uints[] = {
        {"DLSSG.ColorBuffersHDR", 0}, {"DLSSG.DepthInverted", 0}, {"DLSSG.CameraMotionIncluded", 1},
        {"DLSSG.Reset", (unsigned)(reset || FG.reset)}, {"DLSSG.AutomodeOverrideReset", 0},
        {"DLSSG.NotRenderingGameFrames", 0}, {"DLSSG.OrthoProjection", 0}, {"DLSSG.MvecDilated", 0},
        {"DLSSG.MenuDetectionEnabled", 0}, {"DLSSG.MultiFrameCount", (unsigned)count}};
    for (size_t i = 0; i < sizeof uints / sizeof *uints; i++) p_setu(p, uints[i].k, uints[i].v);
    fg_rect("MVecs", m.width, m.height);
    fg_rect("Depth", d.width, d.height);
    fg_rect("HUDLess", frame->w, frame->h);
    fg_rect("InputBackbuffer", frame->w, frame->h);
    fg_rect("OutputInterpolated", frame->w, frame->h);
    int made = 0;
    for (; made < count; made++) {
        NgxResourceVK ro = res_image(out[made].view, out[made].img, out[made].fmt, out[made].w, out[made].h,
                                     VK_IMAGE_ASPECT_COLOR_BIT, 1);
        p_setp(p, "DLSSG.OutputInterpolated", &ro);
        p_setu(p, "DLSSG.MultiFrameIndex", (unsigned)(made + 1));
        NgxResult r = N.evaluate(cb, FG.feat, p, NULL);
        if (!NGX_OK(r)) {
            static int said;
            if (said++ < 8) rt_log("ngxfg: frame generation's evaluation %d of %d failed (%08x)", made + 1, count, (unsigned)r);
            break;
        }
    }
    full_barrier(cb);   // the pictures are read by the presenter's copies; NGX's own work stays inside the barrier
    FG.reset = 0;
    FG.evals++;
    if (made && (FG.evals == 1 || FG.evals % 3600 == 0))
        rt_log("ngxfg: %llu frames generated for so far, %d per rendered frame now", (unsigned long long)FG.evals, made);
    return made;
}

// The feature and its parameters go once the device is idle (vk_ngxsc.c vk_ngxsc_release); the next evaluation makes
// them again.
void vk_ngxfg_release(void) {
    if (FG.feat && N.release) N.release(FG.feat);
    if (FG.p && N.destroy_params) N.destroy_params(FG.p);
    FG.feat = NULL, FG.p = NULL, FG.w = FG.h = 0, FG.fmt = VK_FORMAT_UNDEFINED, FG.reset = 1;
}

#include "vk_dlss5.inc"
