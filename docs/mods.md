# Mods

The port loads the mods players make for the Switch emulators (Ryujinx, yuzu and its forks): texture and model
packs, gameplay and text changes from GameBanana and similar sites, TKMM's merged output, code patches (`.ips`,
`.pchtxt`) and Atmosphère cheat files. A mod can also bring a plugin: a Windows DLL (a Linux `.so`) written for the
port itself, which the game loads at start (see Plugins below). No mod or cheat file ships with the port.

## Install a mod

1. Open the settings menu (F1, Esc, or Minus and Plus together on a controller), go to the Mods tab and choose
   **Open mods folder**. That is the `mods` folder next to `Rekarina.exe`; the menu creates it when it is missing.
2. Make one folder per mod in it and unpack the mod's archive into that folder. The mod's own folders (`romfs`,
   `exefs`, `cheats`) must sit directly inside the mod's folder:

   ```
   mods\
     Better Grass\
       romfs\
         ...
     Fast Travel Anywhere\
       exefs\
         patch.pchtxt
     My cheats\
       cheats\
         277178B7DBA1B6D4.txt
   ```

   An archive laid out for a Switch SD card or an emulator works as it is. Inside the mod's folder the port also finds
   `atmosphere\contents\0100F2C0115B6000\romfs`, `contents\0100F2C0115B6000\romfs` and `0100F2C0115B6000\romfs` (for
   Rekarina's game the folder is `0400486024DEC000`), the
   same places for `exefs` and `cheats`, and `atmosphere\exefs_patches\<name>\` for code patches.
3. Start the game. A mod that patches the game's code makes the game rebuild itself first (see Code patches below).
4. Open the Mods tab to check the mod. Each row says how many game files the mod replaces and adds, how many cheats it
   brings, and why a part of it is not used.

## Order and switches

The Mods tab lists every folder in `mods`. Select a mod and press A or Enter to switch it on or off. The top face button
or Ctrl+Up moves it up, the left face button or Ctrl+Down moves it down. When two mods change the same file, the
higher one wins; the lower mod's row says how many of its files the higher one covers. Changes apply after a restart.

The menu saves the order and the switches in `rekarina.ini`, under `[mods]`, by folder name: `mods_order` and
`mods_disabled`. A folder the list does not name yet, such as a new or renamed one, goes below the named ones.

### Mods that change the same files

Two mods that edit the same game file do not combine: the higher one wins the whole file. Merge such mods with
[TKMM](https://github.com/TKMM-Team/Tkmm) (TotK Mod Manager) and set its export location to an empty folder inside
`mods`, for example `mods\TKMM`. The exported folder then counts as one mod here. Mods packaged for TKMM only
(`.tkcl` files) go the same way.

The port merges the resource size table on its own: at every start with mods on, it combines the tables the mods ship
with the game's and the port's own (the port's button font is larger than the game's) and raises the entries for files
a mod made larger or added. A separate RESTBL mod is not needed. (Before 1.2.6 a mod that shipped a table replaced the
port's, and the game stopped at its start: the button font no longer fit its entry.)

A mod that ships `Pack/Bootup.Nin_Ounce_NVN2.pack.zs` (model mods carry it for their actor data) gets the port's scene
scale on its pack: the port serves the game's Bootup pack with every `ResolutionReduceScale` of
`ModelSceneExtensionParam` at 1.0, so the scene does not drop below the full picture while the GPU looks loaded, and at
start `runtime/scene_pack.c` sets the same values in the mod's pack (written to `profile/mods/`, the log says
`scene scale: the mod's Bootup pack gets the port's scene scale`). The button prompts stay too: every prompt set carries
the same Bootup pack as `romfs-patches`, so a mod's Bootup is no reason to fall back to the Switch prompts (only a mod
that replaces a file a prompt set really changes, such as the button font, is).

## Code patches (ExeFS)

A mod with `.ips` or `.pchtxt` files patches the game's code. A patch is for one game update: an `.ips` file is named
after the build id of the update's code, a `.pchtxt` file names it on its `@nsobid` line. The game's code is compiled
ahead of time, so these patches are built into `Rekarina.exe`:

1. The first start after such a mod is added closes the game and opens the setup's rebuild window. The rebuild takes
   a few minutes (the shaders stay prepared), then the game starts again. Saves and settings are kept.
2. Until the rebuild succeeds, the whole mod stays off, its other files included.
3. After the rebuild the mod switches on and off from the Mods tab like any other, without another rebuild.

The rebuild needs the setup folder the game was installed from. When that folder was moved or deleted, run
`TotK-Setup.exe` again on the same install folder: it does the same job. Rekarina's launcher is that setup: the game
opens it on its own folder (`build-cache\rebuild.txt`), it builds the patches in and keeps the prepared shaders. `mods_rebuild = off` under `[mods]` in
`rekarina.ini` turns the automatic rebuild off.

A code patch over one of the port's own patches (the 60 FPS patch, the resolution patch and the other entries under
**Built into the port**) turns that built-in patch off while the mod is on. The mod's row names it.

## Cheats

A cheat file is part of a mod: `mods\<mod>\cheats\<build id>.txt`, switched cheat by cheat on the Cheats tab. Cheats
that change the game's code need the same rebuild as code patches. [cheats.md](cheats.md) explains the file names for
each game update, the rebuild and which cheats cannot run.

## Plugins

A plugin is code written for the port, not for the Switch: a library that the game loads at start and that talks to
the port through a small C interface. It can draw over the game in the port's overlay, read the pad and the pointer,
take a button press away from the game, open the settings menu and keep its own settings. Because it is a program, it
runs only after you allowed it ("Allowing a plugin" below). Emulator mods with Switch
code (`exefs/subsdk*`, a replaced `exefs/main`) are something else; the port still cannot load those (see the table
below).

A plugin goes into its mod's `plugin` folder:

```
mods\
  Menu Button\
    plugin\
      menu_button.dll
```

- One library in the folder is the plugin. A plugin that ships libraries of its own beside it names its main one
  `plugin.dll`; the others load from the same folder.
- A plugin loads only after you allowed it (below). Then it loads at start, in the order of the Mods tab, when its mod
  is switched on. Switching a mod with a plugin on or off takes effect after a restart, like its other files. No
  rebuild is needed.
- The mod's row on the Mods tab says whether its plugin runs (`Plugin: <name> <version>, running.`) or why it was not
  loaded. The log has the same at the start (lines starting with `plugins:`), and every line a plugin writes starts with
  `plugin <id>:`.
- A plugin's settings are in `rekarina.ini` under `[plugins]`, as `plugin_<id>_<key>`.
- When the game stops inside a plugin, the crash lines at the end of `logs\rekarina.log` name the plugin and its
  library. Switch the mod off to start without it.

### Allowing a plugin

Game files, code patches and cheats can only change the game. A plugin is a program: it runs inside the game with
your rights and can do what any program you start can do, such as read and change your files or use the network. So
the game does not load a plugin until you allowed that exact file:

- A new mod with a plugin is not loaded. Its row on the Mods tab says that its plugin waits for your permission, and
  its value reads `needs permission`. Switching it on (or pressing A or Enter on its row) asks first, with the mod's
  name, the library's file name and what a plugin can do. **Allow** switches the mod on and allows the file; the plugin
  starts with the next start of the game, not at once (plugins load before the game's own threads run). **Keep it
  off** leaves the mod off.
- A mod that is already switched on (switched on before, or its library changed) never got the question: at the
  start the game shows a short notice at the top left for a few seconds, `The plugin of the mod "<name>" needs your
  permission.` (or how many mods, when several), and the log says the same. Opening the Mods tab then puts the cursor
  on the first such row.
- The launcher's Mods page asks the same when you switch such a mod on there, and its row says `plugin needs your
  permission`.
- The allowance is for the file as it is: the game keeps its SHA-256 in `rekarina.ini` under `[mods]`, as
  `mods_plugins_allowed = <sha256>:<folder name>|...`. When the library changes (an update of the mod, or anything
  else that wrote to it), it waits again until you allow the new file.
- Switching the mod off keeps its allowance: switched on again, the same file runs without asking. To take an
  allowance back, delete the mod's entry from `mods_plugins_allowed` (or remove the mod).
- Allow plugins only from people you trust. The question protects you from a plugin you did not mean to run, not from
  a plugin you allowed.

Writing a plugin: [plugins.md](plugins.md).

## Renaming a mod folder

The port keys a mod by its folder name. A renamed folder counts as a new mod:

- it moves below the mods the list names, and comes back switched on;
- its cheats come back switched off;
- its code patches and code cheats are built again, so the next start runs the rebuild.

Rename mod folders before you set them up in the menu, not after.

## What does not work

| On the Mods tab | Why | What to do |
|---|---|---|
| This folder has no romfs, exefs or cheats files. | The archive was unpacked one level too deep (`mods\Mod\Mod\romfs`), or it holds no game files. | Move the folders up so `romfs` sits directly in the mod's folder. |
| ... files are made for another game version and are left out. | The mod's files carry another update's version in their names (`.Product.<number>.`). | Download the mod's release for your game update. |
| Its code patches (exefs) are made for another game version. | The patch files name another update's build id. | Same: get the release for your update. |
| This mod brings Switch code of its own (a subsdk module or a replaced main). | Mods such as UltraCam ship compiled Switch code. The port cannot load it. | No workaround; the whole mod stays off. |
| Its plugin was not loaded: the library does not load ... | The DLL is broken, built for another system (32-bit, Linux), or a library it needs is missing. | Get the plugin's build for Windows x64; put the libraries it needs beside it in `plugin`. |
| Its plugin was not loaded: ... has no rk_plugin_init ... | The DLL is no plugin of this port. | Check the mod's instructions. |
| Its plugin was not loaded: it is built for plugin interface ... | The plugin needs a newer Rekarina. | Update Rekarina. |
| Its plugin was not loaded: its plugin folder holds ... libraries and none is named plugin.dll. | Several DLLs and no way to tell the plugin. | Rename the plugin's own library `plugin.dll`. |
| This mod patches the game code (exefs) in a way the port cannot apply. | The patch writes the game's data, not its code, or changes code in a form the port cannot build. | No workaround; the reason follows on the row. |
| The folder name contains \|. | The mod list uses `\|` between names. | Rename the folder. |

A mod never stops the game from starting. Whatever the port cannot use is left out and shown on the Mods tab.

## When something looks wrong

1. Switch the newest mod off on the Mods tab and restart. If the problem goes away, check that the mod is made for your
   game update and does not fight another mod over the same files.
2. `logs\rekarina.log` next to `Rekarina.exe` names every mod at the start (lines starting with `mods:`), the cheats
   (`cheats:`) and the resource size table (`RomFS: resource size table:`). Open log folder on the Advanced tab of
   the menu shows the logs.
3. When reporting a problem, attach `rekarina.log` and list your mods with the links you downloaded them from.

## The launcher's side (Rekarina)

`installer/mods.py` reads the `mods` folder by the game's rules and writes the same two settings (`mods_order`,
`mods_disabled`), so the launcher and the game's Mods tab show one list. It adds a mod from a folder or a `.zip`
(a wrapping folder inside the archive is taken off; a folder with only a `plugin` folder counts as a mod) and takes one out by moving its folder to `mods-removed` beside
`mods`. A mod's code patches and code cheats are part of the launcher's build: the translate step turns them into
patch sets (`tools/exefs_patches.py`, `tools/cheats.py`), the compile and package steps follow, and the shader
preparation is left alone, since it depends on the game's code without mods. The translate step records the files it
was given in `build-cache/mods-built.txt` (path under `mods`, SHA-256); a mod with a code patch or cheat file that the
record lacks, or holds with other content, waits for a rebuild.

The launcher's Mods page (`installer/gui_oot.py`, "mods"; the Mods plate of its home screen) shows that list: a row
per mod with its mark, its name and, in the dark cell, whether it is on and what it holds (game files, a code patch,
cheat files, a plugin). Up and Down walk the list, Enter, the space bar or a click on the cell switches the mod; the plates
under the list add a mod from a `.zip` or a folder, open the mods folder, move the chosen mod up or down (Ctrl+Up,
Ctrl+Down), take it out and, when a mod that is on waits for a rebuild, start the setup on the game folder. A mod
with a code module of its own (`main` or `subsdk*` in its `exefs` folder) or with nothing for this game is listed as
not usable and cannot be switched on. The page reads the folder again whenever the window comes to the front, so a
mod unpacked into the folder by hand shows up. `installer/mods_test.py` drives the page on made-up folders.
