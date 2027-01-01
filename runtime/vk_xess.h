// Intel XeSS Super Resolution (vk_xess.c): a temporal upscaler behind dlaa (REKARINA_TAA = xess) through Intel's
// libxess.dll beside the executable, loaded at run time. Windows only: Intel ships no Linux library, and elsewhere every
// call answers "not here".
#pragma once
#include <vulkan/vulkan.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct {
    VkImage image;   // level 0, layer 0, in VK_IMAGE_LAYOUT_GENERAL
    VkImageView view;
    VkFormat format;
    uint32_t width, height;
    VkImageAspectFlags aspect;   // the image's own: DEPTH with STENCIL for a depth/stencil format (a transition takes both)
} VkXessImage;

// The menu's row: libxess.dll lies beside the game and no device was found to lack what it needs. Does not load it.
int vk_xess_offered(void);
int vk_xess_load(void);              // 1 when the library is there with its entry points (loaded once)
const char *vk_xess_version(void);   // "3.0.2" once loaded, "" before
// What XeSS needs enabled, asked for while the instance and the device are made (vk_device.c); nothing adds it later.
void vk_xess_instance_exts(const char **ext, uint32_t *n, uint32_t max);
void vk_xess_device_exts(VkInstance inst, VkPhysicalDevice phys, const VkExtensionProperties *have, uint32_t nhave,
                         const char **ext, uint32_t *n, uint32_t max);
// ... its features set in the chain at f2, which the answer replaces (f2 itself where there is nothing to add)
void *vk_xess_device_features(VkInstance inst, VkPhysicalDevice phys, VkPhysicalDeviceFeatures2 *f2);
int vk_xess_device_ready(void);      // the device was made with all of it
// A context for a render and an output size. One thread at a time may be in these and in vk_xess_upscale.
int vk_xess_have(uint32_t w, uint32_t h, uint32_t ow, uint32_t oh);
int vk_xess_prepare(uint32_t w, uint32_t h, uint32_t ow, uint32_t oh);   // makes it (its programs take a while); 0: refused
// Records XeSS into cb: color (the scene's light, render size), depth, mv (R16G16F, render pixels, current to previous
// frame), out (output size, storage). jx, jy: the scene's jitter in render pixels. 0 on failure.
int vk_xess_upscale(VkCommandBuffer cb, const VkXessImage *color, const VkXessImage *depth, const VkXessImage *mv,
                    const VkXessImage *out, float jx, float jy, int reset);
void vk_xess_release(void);          // every context goes: no submission may name one any more

#ifdef __cplusplus
}
#endif
