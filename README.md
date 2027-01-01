<div align="center">

[![Rekarina: the game, native on your PC. Static recompilation, not emulation, built on your own PC from your own copy. Windows, Linux and Steam Deck; DLSS, FSR 4 and frame generation.](docs/media/hero.jpg)](https://rekarina.dev)

[![Download for Windows](docs/media/btn-windows.svg)](https://rekarina.dev/download) [![Download for Linux and the Steam Deck](docs/media/btn-linux.svg)](https://rekarina.dev/download/linux) [![Join the Discord](docs/media/btn-discord.svg)](https://discord.gg/6N8PKr9zZA)

<a href="https://recomplauncher.com/game/rekarina"><picture><source media="(prefers-color-scheme: dark)" srcset="https://recomplauncher.com/assets/press/launcher/badge-light.svg"><img alt="Get it on RecompLauncher" src="https://recomplauncher.com/assets/press/launcher/badge-dark.svg" height="48"></picture></a>

[![Latest release](https://img.shields.io/github/v/release/hooxielooxie/Rekarina?label=release&color=d9951f&labelColor=141c16)](https://github.com/hooxielooxie/Rekarina/releases/latest) [![GPL-3.0 license](https://img.shields.io/badge/license-GPL--3.0-6f5a35?labelColor=141c16)](LICENSE)

[Website](https://rekarina.dev) · [Roadmap](https://rekarina.dev/roadmap/) · [Install](https://github.com/hooxielooxie/Rekarina#install) · [Performance](https://github.com/hooxielooxie/Rekarina#performance) · [Features](https://github.com/hooxielooxie/Rekarina#everything-it-does) · [Known issues](https://github.com/hooxielooxie/Rekarina#known-issues) · [Contributing](CONTRIBUTING.md)

</div>

Rekarina turns **your own copy of the game** into a real PC program. Its code is translated ahead of time and compiled
into an ordinary executable, its graphics go to a Vulkan renderer written for this one game, and the shaders are
prepared before you play. There is no emulator underneath, and that is where the frame rate comes from.

> [!IMPORTANT]
> **No game files are included, and none are downloaded.** You need your own legally obtained copy, dumped from your own console as a `.nup` (base game 1.0.0 with update 1.1.1). What the launcher builds from it contains the game, so it is for you alone: don't share it. Please don't ask for game files here; issues that link or attach them are closed.

## Why play it here

| ![](docs/media/ic-fast.svg) | ![](docs/media/ic-frames.svg) | ![](docs/media/ic-deck.svg) |
|:---:|:---:|:---:|
| **Fast, and right at any speed** | **DLSS, FSR 4, frame generation** | **Linux and the Steam Deck** |
| 60, 120, 240 or whatever your monitor does. The game's clock follows real time, so nothing runs too fast above 60. | For NVIDIA, AMD and Intel cards, with Reflex and Anti-Lag 2. Or a sharp native picture without any of it. | An AppImage that sets itself up. A Deck or a ROG Ally starts with handheld settings. |

| ![](docs/media/ic-sliders.svg) | ![](docs/media/ic-save.svg) | ![](docs/media/ic-pad.svg) |
|:---:|:---:|:---:|
| **A menu that shows its changes** | **Your save comes along** | **Your controller, or keys and mouse** |
| Esc or F1. Most settings apply while you play, with a live picture beside them. | From other ports and emulators, in one press. Several playthroughs side by side. | Gyro, HD rumble, DualSense triggers, a raw mouse camera, and prompts that follow what you hold. |

| ![](docs/media/ic-medal.svg) | ![](docs/media/ic-mods.svg) | ![](docs/media/ic-shield.svg) |
|:---:|:---:|:---:|
| **Achievements** | **Mods and cheats** | **Signed updates** |
| In the game's own look, read live from the game's own counters. | Add, order and switch them in the launcher or in the game. | The launcher installs a new version in one press and refuses anything not signed by the project. |

| ![The launcher, ready to play](docs/media/launcher-home.jpg) | ![The launcher building the game, each step with its time left](docs/media/launcher-install.jpg) |
|:---:|:---:|
| ![The launcher's Saves page](docs/media/launcher-saves.jpg) | ![The launcher's Mods page](docs/media/launcher-mods.jpg) |

## Install

1. **Download** the launcher: [Windows](https://rekarina.dev/download) or [Linux and Steam Deck](https://rekarina.dev/download/linux)
   (make the AppImage executable first). It is one file; every version is also under
   [Releases](https://github.com/hooxielooxie/Rekarina/releases).
2. **Point it** at the folder with your `.nup` dump and choose where the game goes.
3. **Press Start.** It checks the dump, builds the game and prepares the shaders and textures. That takes about an
   hour on most PCs, once, and every step shows the time it has left.
4. **Press Play.** The first start finishes the graphics driver's part, with its own progress bar.

Windows may show an "unknown publisher" page for the launcher: it has no paid certificate. Its SHA-256 is on
[the site](https://rekarina.dev/#help) and in each release's `SHA256SUMS`. Rekarina is also on
[RecompLauncher](https://recomplauncher.com/game/rekarina), which downloads the same signed files.

Saves and settings live in the game folder and survive updates and rebuilds. Every setting is in the in-game menu and
in `rekarina.ini` ([what each key does](rekarina.ini.example)); the controls are in [docs/controls.md](docs/controls.md).

### What you need

| | Minimum | Recommended |
|---|---|---|
| **System** | Windows 10 or 11, or Linux with glibc 2.34 (SteamOS 3.8 qualifies), 64-bit | Windows 11, or Linux 6.7 or newer |
| **Graphics** | Vulkan 1.3, 6 GB | NVIDIA RTX, 8 GB or more |
| **Processor** | 6 cores with AVX2 | 8 cores |
| **Memory** | 16 GB | 32 GB |
| **Disk** | 40 GB free on an SSD (30 GB without the prepared textures) | |

Rekarina is developed on an NVIDIA RTX card. Radeon and Intel Arc cards and handhelds run it, and most of what makes
them better comes from players' reports. Cards with 3 or 4 GB work with lower settings, but the towns are slow there.

## Performance

[![Frames a second in the built-in benchmark on real PCs, from a GTX 1050 Ti and the Steam Deck to an RTX 5070](docs/media/perf-pcs.jpg)](https://github.com/hooxielooxie/Rekarina/blob/main/docs/performance.md)

These are real runs of the benchmark built into the game: five of its heaviest places, the camera turning, no frame
generation. Quiet places run faster. Each PC place by place, and what to change if yours is slower than you want:
[docs/performance.md](docs/performance.md).

**Your PC isn't there?** Esc, *Run the benchmark*, three minutes, then post `rekarina-benchmark.txt` in `#performance` on
[Discord](https://discord.gg/6N8PKr9zZA). Radeon and Arc cards and RTX 40 and 50 desktops are the most wanted.

## Everything it does

<details open>
<summary><b>Picture</b></summary>

- Any 16:9 resolution, plus 21:9, 32:9 and 16:10, with the HUD moved out to the edges of a wide screen
- NVIDIA DLSS, DLAA and DLSS Frame Generation, on Linux too; AMD FSR 4.1 (on NVIDIA and Intel cards too), FSR 3.1 and FSR 1. The
  launcher fetches each vendor's library from its official source; nothing of theirs is bundled here
- Frame generation on RTX 20 and 30 cards through a community mod that a button in the launcher installs or removes
- Field of view, grass distance, texture quality, shadow distance, edge smoothing without an upscaler, colour
  vision correction, HDR10 (experimental)
- Settings chosen for your card at the first start; an update keeps yours

</details>

<details>
<summary><b>Controls</b></summary>

- Xbox and PlayStation pads, the console's own controllers and the Steam Deck, with HD rumble and gyro
- DualSense: triggers that follow the item in hand, a light bar for the hero's life, the controller's speaker
- Raw mouse camera, and the mouse in the game's own menus; every key can be bound
- Button prompts for Xbox, PlayStation, the console and the keyboard that change the moment you switch device
- Songs on keys of their own, or hummed into a microphone
- NVIDIA Reflex and AMD Anti-Lag 2

</details>

<details>
<summary><b>Playing</b></summary>

- Skip any cutscene, the three the console keeps unskippable included; skip the title screen
- Pause anywhere, cutscenes too
- Achievements; amiibo from your own dumps; damage taken from none to four times
- Several playthroughs, each with its own backups
- Voice lines in nine languages, movies and music as on the console
- The menu and the launcher in every language the game has, and the launcher in Ukrainian

</details>

<details>
<summary><b>Tools</b></summary>

- A performance overlay (F10), screenshots (F12) and a built-in benchmark that visits five heavy places
- A free camera for looking around and for pictures, with the game stopped or running
- A problem report in one press: logs, settings and hardware in one zip, no saves, your user name taken out. Nothing is
  sent anywhere
- Test builds and any earlier version from the launcher's Versions page, one click each way

</details>

## Known issues

The live list, with what to do meanwhile, is `#known-issues` on [Discord](https://discord.gg/6N8PKr9zZA). The main ones:

- **Steam Deck**: about 62 fps on average in the benchmark's five places, with dips to about 46. The forest is the slowest.
- **Radeon RX 5000 and 6000, the Steam Deck, GeForce GTX 10 and Intel Arc** draw plants through our compute path
  instead of mesh shaders, which costs frame rate, and far trees or grass can flash white.
- **Cards with 3 or 4 GB** are slow in the towns: set *Texture quality* to Quarter and lower *Picture height*.
- **AMD's frame generation** can freeze on 8 GB cards and drops frames on laptops with two graphics chips.
- DLSS leaves a slight smear on moving grass and water.
- With another program holding most of the video memory (a video editor, a second game), the frame rate collapses. The
  game says so at the top of the screen.
- A shader that no run has met yet is built when it first appears: a few milliseconds for most, longer for plants.

Found something else? In the game: Esc, Menu, *Make a problem report*. Attach the zip to
[an issue](https://github.com/hooxielooxie/Rekarina/issues/new/choose) or to a post on Discord. Reports like these have
shaped most of what each release fixes.

## Help make it better

- **Play and tell**: the test channel gets a new build every few days, and a log from hardware we don't have is worth
  more than anything else. Turn on *Test builds* in the launcher and join `#testing`.
- **Code**: [docs/building.md](docs/building.md) has the toolchain and the steps, [CONTRIBUTING.md](CONTRIBUTING.md) the
  few rules, [the documents](docs/README.md) the map. Pull requests go to `dev`.
- **A star** helps other players find the project.

## Credits

Rekarina stands on **[the recompiler](https://github.com/valentderah/totk-pc-recomp)** by Valiantsin Dzerakh: its
lifter, runtime, shader translator patches and Vulkan renderer are the foundation of this port. Thank you.

Thanks to the players who test, send logs and record clips: they are named in every release's notes. Several fixes and
ideas come from the Longshot project, each named where it is used.

It also builds on the projects below; what was taken from each, with its license, is in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

- [LAS Recomp](https://github.com/peiikai/LASRecomp), [MacNativeGames](https://github.com/ly05010419/MacNativeGames),
  [SavageWindRecomp](https://github.com/Revivedx/SavageWindRecomp),
  [d2r-mobile](https://github.com/jhaizhou-ops/d2r-mobile) and [nxnative](https://github.com/seedds/nxnative)
- [Ryujinx](https://github.com/Ryujinx/Ryujinx), [deko3d](https://github.com/devkitPro/deko3d),
  [nup](https://github.com/a55uka/nup), [RenoDX](https://github.com/clshortfuse/renodx),
  [fsr4up-vk](https://github.com/auz466/fsr4up-vk)
- [SDL 3](https://libsdl.org), [Dear ImGui](https://github.com/ocornut/imgui), [dav1d](https://code.videolan.org/videolan/dav1d),
  [Opus](https://opus-codec.org), [Zstandard](https://github.com/facebook/zstd),
  [Vulkan Memory Allocator](https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator)
- NVIDIA DLSS and Streamline, AMD FidelityFX: downloaded from their publishers at install, under their own licenses
- [Switchbrew](https://switchbrew.org) and the Switch homebrew community

## License

Rekarina is free software under the [GNU General Public License, version 3](LICENSE): use it, change it and share it,
with its source, under the same license. It comes with no warranty. The recompiler it is built on and the other
third-party code keep their own licenses and notices ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)). The license
grants nothing for the game itself.

Rekarina is an independent, non-commercial fan project, not affiliated with or endorsed by the game's publisher or the
console's maker. All trademarks belong to their owners.

Most of the code and documentation is written by AI coding agents (Claude Code) under the maintainer's direction; the
maintainer plays the builds and decides what is merged. [AGENTS.md](AGENTS.md) holds the rules they work by.
