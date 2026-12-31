# Handheld settings: how they were chosen

The game recognises a Steam Deck (by the firmware's product names Jupiter and Galileo) and the handhelds ROG Ally, ROG
Xbox Ally, Legion Go and MSI Claw (by the firmware's names too). Steam sets `SteamDeck=1` on every handheld with SteamOS,
so on one of another maker it only says that SteamOS runs there. The game then uses a
device profile for every setting `rekarina.ini` doesn't set (`runtime/cfg.c`). A key in `rekarina.ini` or in the menu
wins over the profile. `device_profile = desktop` turns the profile off; `deck` or `handheld` tries one on another PC.

## Steam Deck

The screen's own 1280x800, fullscreen, the game's handheld mode (`operation_mode = handheld`, about 30 % less GPU time
than docked) and quarter textures: the 16 GB are the graphics chip's memory too. The rest was measured on Decks:

| Key | Value | Why |
|---|---|---|
| `dlaa`, `taa`, `dlss` | `1`, `fsr1`, `performance` | The 3D scene at half the picture's size, scaled up by FSR 1 |
| `replay_async` | `1` | A frame's replay on its own thread: the GPU isn't left waiting for the processor. Up to a frame of latency |
| `replay_threads` | `3` | The four cores are busy with the game's own threads; 6 and 2 had worse slowest frames |
| `mesh_emulate` | `1` | One mesh draw of the forest's lighting pass cost a fixed 14 ms on RADV, under 3 ms as a compute dispatch |

Measured on an LCD Deck with Mesa 24.3 in the forest, limiter off: 10.5 fps with the first profile, 27 to 32 with these
keys. Neither half helps alone. Don't set `mesh_emulate = 0` on a Deck: native mesh shaders on RADV below RDNA 4 can
hang the graphics chip.

The benchmark of 2.0.12-rc.29 on a Deck gave 50 fps on average with a 1 % low of 36. The processor holds the frame there,
not the graphics chip (12 to 15 ms a frame).

## Other handhelds with SteamOS

A Legion Go S had the Steam Deck's profile whole until 2.0.12-rc.32, and with it a 1280x800 picture on its 1920x1200
screen. It now gets a picture of 1080 lines in the screen's own shape, the 3D scene at two thirds of the game's handheld
size scaled up by FSR 1, a 60 fps limit and textures by the memory it has. What takes work off the processor stays as on
the Deck: `replay_async`, `replay_threads = 3`, `mesh_emulate`, `pool_end`, `plain_scaler` and `memory = mirror`.

A tester's Legion Go S (Ryzen Z2 Go) with a scene of the same 540 lines took 13 to 16 ms of GPU time a frame and held its
40 fps limit in all five places of the benchmark (2.0.12-rc.30). What it does without a limit isn't measured yet.

## Windows handhelds

Fullscreen, handheld mode, a 60 fps limit, textures on automatic. The first settings draw the 3D scene at half size and
scale it with FSR 1. Worth comparing on a device: `dlss = quality` (67 %) and `balanced` (58 %) against `performance`, and
`taa = fsr3` (FSR 3.1: sharper when standing, more GPU time) against `fsr1`.

## Switches for measuring

| Key | Effect |
|---|---|
| `mesh_emu_barrier = narrow` | Narrow barriers and a ring of argument slots in the mesh emulation instead of two full barriers a draw |
| `mesh_emu_opt = 0` | Its kernels built without the driver's optimizer: the plants' depth and colour passes compute positions alike |
| `fast_cores = 1` | On processors with two kinds of cores, the game's main thread and the presenting thread stay on the fast ones |

Only set these when asked, or to compare; each forces something the build picks by itself.
