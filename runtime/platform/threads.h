// The threads of this process, for the minute's report (perf.c ft_threads). Apart from platform.h, which the game's own
// code is compiled against: a change there builds all of it again.
#ifndef PLATFORM_THREADS_H
#define PLATFORM_THREADS_H
#include <stdint.h>

typedef struct { uint32_t tid; char name[28]; } PlatThreadName;
// Every thread, the driver's and the libraries' too, with the name it was given ("" without one); returns how many. On
// Windows it takes milliseconds (the list holds the whole system's threads): not for a thread that makes frames.
int plat_thread_list(PlatThreadName *v, int max);
#endif
