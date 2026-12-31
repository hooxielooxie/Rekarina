// vk_target_copy.c: copies of render targets, for the draws that read what they write.
#ifndef VK_TARGET_COPY_H
#define VK_TARGET_COPY_H
#include "vk.h"
#include "vk_exec.h"

typedef struct TargetCopy TargetCopy;
#define TARGET_COPY_MOST 9               // the targets of a pass
typedef struct { int n; VkImage from[TARGET_COPY_MOST]; TargetCopy *to[TARGET_COPY_MOST]; } TargetCopyJob;

TargetCopy *target_copy_image(const VkTexImage *img);
VkImage target_copy_handle(const TargetCopy *t);
void target_copies_record(VkExec *ex, void *job);        // a TargetCopyJob: outside a pass, with the barriers around the copies
VkImageView target_copy_view(TargetCopy *t, const VkImageViewCreateInfo *ci);
void target_copies_release(void);
#endif
