// DLSS Frame Generation beside the next frame (vk_fgq.c): copies of the inputs it reads there, and what a write to them
// waits for. The present thread's alone but for the test's sleep.
#pragma once
#include "vk.h"

typedef struct { VkImage image; VkImageView view; VkFormat format; uint32_t w, h; } VkFgqImage;

int vk_fgq_asked(void);       // the setting (REKARINA_DLSSG_PARALLEL); read once
int vk_fgq_on(void);          // this frame's generation holds no queue of the game's
int vk_fgq_async(void);       // ... and DLSS may run on the compute queue beside the next frame as well (vk_dlaa.c async_want)
// Records copies of in[0] depth, in[1] motion and in[2] the picture without the HUD (an image of none is left out), all in
// the general layout, and puts the copies in their place. 0: nothing copied, the images are as they were.
int vk_fgq_inputs(VkCommandBuffer cb, VkFgqImage in[3]);
void vk_fgq_skip(void);       // this frame hands generation nothing to copy
int vk_fgq_wait(VkSemaphoreSubmitInfo *w);   // what the submission with those copies waits for: 1 and *w filled, or 0
void vk_fgq_presented(VkSemaphore sem, uint64_t value);   // right after the present: its inputs are read at that value (sem 0: not said)
// DEBUG-FGTEST (REKARINA_DLSSG_TEST): the mode of the frame being made, and the figures of its stretch
void vk_fgq_test_frame(int may);
int vk_fgq_test_mult(void);   // 0: the setting's
int vk_fgq_test_off(void);
int vk_fgq_test_nosleep(void);
int vk_fgq_test_sleep(void);
int vk_fgq_test_boost(void);
void vk_fgq_test_slept(uint64_t ns);
void vk_fgq_test_called(uint64_t ns, uint64_t shown);
