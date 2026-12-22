# Testing Rekarina

Most of what a release fixes was found by players on hardware we don't have. This page says how to get the test builds
and what to send back.

## Get the test build

In the launcher open *Versions and test builds...* and turn on *Test builds*. The home screen then offers each new
one, every few days. The same page takes you back to the stable version, or to any earlier one, in one click. Saves and
settings stay.

What a build changes and what it needs checked is posted in `#testing` on [Discord](https://discord.gg/6N8PKr9zZA); a
build made for one kind of hardware gets a card in `#test-requests`. Take the *Tester* role and your hardware's role
in *Channels & Roles* to be pinged.

## Send a report

In the game: Esc, Menu, *Make a problem report*. If the game doesn't start, the launcher's *Problem report* button makes
the same file. The zip holds the logs of the last runs, the settings and the computer's details. It holds no saves, and
your user name is taken out of every path. Attach it to a post in `#bug-reports` or to a GitHub issue, and say:

- what you saw, and what you expected
- the place, and whether it happens there every time
- for anything you can see: a screenshot, or a few seconds of video for flicker

## Measure

- **The benchmark:** Esc, Menu, *Run the benchmark*. It visits five heavy places for 20 seconds each, ignores your frame
  limit and leaves your saves alone. The result is `logs/rekarina-benchmark.txt`. Compare two settings or two versions
  only by runs made right after each other, with other programs that use the graphics card closed.
- **The overlay:** F10, or both stick clicks together. In full mode it shows the frame rate, the slowest 1 %, the time the
  processor and the graphics card spend on a frame, and the memory in use. That tells which of the two is the limit.

## Handhelds: a short checklist

Say which device it is (a Deck: LCD or OLED, and the SteamOS version). Mark each item done, wrong or not tried.

1. The setup in Desktop Mode: how long it took, and whether the game is on the internal drive or a card.
2. Game Mode: the game added to Steam fills the screen, and nothing in the HUD is cut off.
3. The Screen tab's *Graphics card* row says the device was found by its firmware. If it says Desktop, send the picture:
   its name is missing from our list.
4. The controls work in the game and in the menu. On a Windows handheld, if they are listed but do nothing, set
   *Controller driver* to Compatibility and restart.
5. The benchmark's result file.
6. Suspend during play and resume after a minute: picture, sound and controls come back.

How the handheld settings were chosen is in [handhelds.md](handhelds.md).

## Try a setting before it is in the menu

Now and then we ask for a run with one line added to `rekarina.ini` in the game's folder, or with a small `.bat` file.
Take it out again after the run: such a line can cost frame rate later. `rekarina.ini.example` says what every key does.
