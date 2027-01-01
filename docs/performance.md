# Performance

![Frames a second in the built-in benchmark on real PCs](media/perf-pcs.jpg)

## Real PCs

Every number here comes from the benchmark built into the game. It loads five of the heaviest places at noon, turns the
camera for 20 seconds in each and writes down every frame. Your fps limit does not apply while it runs, and frame
generation is off in all of these. The RTX 5070 is the PC the project is developed on; players sent the rest, with the
settings they play with. So read it as "what does a PC like mine give", not as a contest between cards.

<!-- pcs -->
| PC | Settings | Average | 1 % low | Build |
|---|---|---|---|---|
| **RTX 5070**, Ryzen 7 9700X | 1440p, native | **113** | 77 | 2.0.12-rc.30 |
| **RTX 5070**, Ryzen 7 9700X | 1440p, DLSS Quality | **105** | 69 | 2.0.12-rc.30 |
| **RTX 5070**, Ryzen 7 9700X | 4K, DLSS Quality | **99** | 70 | 2.0.12-rc.30 |
| **RTX 4060 Laptop**, Ryzen 7 7840HS | 1080p, DLAA | **78** | 60 | 2.0.11-rc.19 |
| **RTX 3080 Ti**, Core i5-13400 | 1440p, DLAA | **73** | 60 | 2.0.11-rc.31 |
| **Intel Arc B390**, Core Ultra X7 358H, built in | 1440p, FSR | **63** | 51 | 2.0.12 |
| **Steam Deck**, SteamOS | 800p, FSR | **62** | 46 | 2.0.12-rc.52 |
| **GTX 1650 SUPER**, Ryzen 5 3600 | 1080p, FSR | **60** | 45 | 2.0.12-rc.21 |
| **RTX 3050 Laptop**, Ryzen 7 5800H | 1080p, DLSS Quality | **57** | 45 | 2.0.11-rc.35 |
| **GTX 1650 Laptop**, Core i5-9300H | 1080p, native | **44** | 35 | 2.0.12-rc.21 |
| **GTX 1050 Ti**, Core i5-4690, 2014 | 1080p, native | **33** | 26 | 2.0.12-rc.19 |
<!-- /pcs -->

"Average" is the mean of the five places. "1 % low" is the frame rate of the slowest hundredth of the frames: the number
that says how smooth it feels.

### By place

Average / 1 % low, one run each:

<!-- places -->
| PC | Market | Open field | Mountain village | Forest | Lake |
|---|---|---|---|---|---|
| RTX 5070, 1440p, native | 106 / 74 | 117 / 82 | 118 / 83 | 119 / 80 | 105 / 66 |
| RTX 5070, 1440p, DLSS Quality | 100 / 68 | 108 / 70 | 113 / 76 | 105 / 69 | 96 / 64 |
| RTX 5070, 4K, DLSS Quality | 96 / 61 | 102 / 71 | 103 / 77 | 98 / 70 | 97 / 71 |
| RTX 4060 Laptop, 1080p, DLAA | 84 / 64 | 80 / 69 | 82 / 51 | 81 / 66 | 74 / 56 |
| RTX 3080 Ti, 1440p, DLAA | 68 / 31 | 74 / 66 | 76 / 71 | 75 / 69 | 72 / 61 |
| Intel Arc B390, 1440p, FSR | 68 / 51 | 62 / 51 | 62 / 55 | 60 / 50 | 61 / 49 |
| Steam Deck, 800p, FSR | 61 / 38 | 61 / 51 | 63 / 49 | 65 / 49 | 56 / 41 |
| GTX 1650 SUPER, 1080p, FSR | 65 / 48 | 54 / 46 | 58 / 45 | 65 / 50 | 55 / 37 |
| RTX 3050 Laptop, 1080p, DLSS Quality | 67 / 44 | 54 / 48 | 56 / 46 | 57 / 49 | 50 / 39 |
| GTX 1050 Ti, 1080p, native | 34 / 26 | 32 / 27 | 32 / 26 | 35 / 29 | 30 / 22 |
<!-- /places -->

## Add your PC

1. Set the game the way you play it and close other programs that use the graphics card.
2. Press Esc, open the menu and choose *Run the benchmark*. It takes about three minutes and leaves your save alone.
3. Post `rekarina-benchmark.txt` from the `logs` folder beside the game in `#performance` on
   [Discord](https://discord.gg/6N8PKr9zZA), or attach it to [an issue](https://github.com/hooxielooxie/Rekarina/issues/new/choose).

## If it is slower than you want

In this order, each from the in-game menu, most with the result beside it at once:

- **An upscaler**: DLSS on an RTX card, FSR on everything else. *Quality* costs little to look at and is worth the most.
- **Picture height**: the game's own drawing size. One step down is worth more than any effect you could switch off.
- **Texture quality**: *Half* or *Quarter* on cards with 3 to 6 GB. Too little video memory shows as long hitches and as
  a frame rate that keeps falling the longer you play.
- **Shadow resolution** and **Grass distance**, back to the game's own if you had raised them: the field and the forest
  gain the most.
- **Frame generation**, once the frame rate itself is 50 or more: it makes motion smoother, not the controls quicker.

A limit your PC can hold feels better than a rate that jumps about: *Frame rate limit*, one of the fixed steps or
*Monitor rate*. Without a limit the game draws as fast as the PC can.

For the Steam Deck, the ROG Ally and the Legion Go, see [handhelds.md](handhelds.md).

## How the project measures its own changes

`tools/bench_oot.py` runs the game in each place of a plan file and writes down the frame rates; its header says
how a run is made. It refuses to start while something else keeps the graphics card busy.

```
python tools/bench_oot.py --game <game folder> --plan plan.json --out results.json
```
