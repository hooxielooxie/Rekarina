"""The launcher's Settings page without its window: which settings it shows, the values each takes, what is in effect
on this computer, and what a change writes into the game folder's rekarina.ini.

The page is for what a player wants set before the game starts: the settings of the in-game menu that are read at the
start, and the few beside them that belong to the same choice (fullscreen, the frame limit, the upscaler's mode). Names,
values and labels are the in-game menu's (runtime/ui/menu.cpp, runtime/ui_text.c) and the defaults are the game's own
(runtime/cfg.c); a release does not carry those files, so they are written down here and installer/settings_test.py
compares the two.

What is in effect, as in runtime/cfg.c: the environment, then the settings file, then the device profile (a Steam Deck
or a handheld PC changes some defaults), then the table's default.

The low-end PC set (low_end_on) is the game's own light profile, device_profile = deck: 720p, FSR 1, quarter textures
and the lighter drawing paths. What belongs to the Steam Deck's own screen in it, the window, V-Sync, the frame limit
and the picture's shape, stays as the player has it. The lines it changes are kept in the game folder, and low_end_off
puts them back.
"""
import json
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

from . import components, ini

ENV_PREFIXES = ('REKARINA_', 'TOTK_')   # runtime/cfg.c env_of
SWITCH = (('0', 'set.off'), ('1', 'set.on'))


@dataclass(frozen=True)
class Setting:
    key: str            # as rekarina.ini spells it
    section: str        # the file's section for a key it has no line of (runtime/cfg.c sections[])
    default: str        # the game's own default (runtime/cfg.c metas[])
    values: tuple       # (value, its name) in the menu's order; a name is a text id ('set.', 'lang.') or the name itself

    @property
    def label(self):
        return 'set.' + self.key

    @property
    def help(self):
        return 'set.' + self.key + '_help'


def _s(key, section, default, values=()):
    return Setting(key, section, default, tuple(values))


# in the menu's order (runtime/ui_text.c ui_text_game_langs)
LANGS = tuple((code, 'lang.' + code) for code in ('en-US', 'en-GB', 'ja', 'fr', 'fr-CA', 'de', 'it', 'es', 'es-419', 'pt-BR',
                                                  'nl', 'ru', 'zh-Hans', 'zh-Hant', 'ko', 'pl'))
PAGES = (
    ('picture', (
        _s('game_res', 'display', '1440',
           (('720', '720p'), ('800', '800p'), ('900', '900p'), ('1080', '1080p'), ('1440', '1440p'), ('1800', '1800p'),
            ('2160', '2160p (4K)'), ('2880', '2880p (5K)'), ('window', 'set.by_window'))),
        _s('game_aspect', 'display', '16:9',
           (('16:9', '16:9'), ('window', 'set.by_window'), ('16:10', '16:10'), ('21:9', '21:9'), ('32:9', '32:9'))),
        _s('hud_edges', 'display', '1', SWITCH),
        _s('tex_quality', 'performance', 'auto',
           (('auto', 'set.tex_auto'), ('full', 'set.tex_full'), ('half', 'set.tex_half'), ('quarter', 'set.tex_quarter'))),
        _s('grass_distance', 'display', '1', (('0.5', '0.5x'), ('1', 'set.grass_game'), ('2', '2x'), ('3', '3x'), ('4', '4x'))),
        _s('aniso', 'display', 'game', (('game', 'set.aniso_game'), ('2', '2x'), ('4', '4x'), ('8', '8x'), ('16', '16x'))),
        _s('hdr', 'display', '0', SWITCH),
    )),
    ('upscale', (
        _s('dlaa', 'display', '0', SWITCH),
        _s('taa', 'display', '', (('dlss', 'NVIDIA DLSS'), ('fsr3', 'AMD FSR'), ('fsr1', 'AMD FSR 1'))),
        _s('dlss', 'display', 'dlaa',
           (('dlaa', 'set.mode_dlaa'), ('quality', 'set.mode_quality'), ('balanced', 'set.mode_balanced'),
            ('performance', 'set.mode_performance'), ('ultra_performance', 'set.mode_ultra'))),
        _s('edge_aa', 'display', 'off', (('off', 'set.off'), ('fxaa', 'FXAA'), ('smaa', 'SMAA'))),
        _s('framegen', 'display', 'off', (('off', 'set.off'), ('dlss', 'NVIDIA DLSS'), ('fsr3', 'AMD FSR 3.1'))),
        _s('framegen_mult', 'display', '2', (('2', '2\u00d7'), ('3', '3\u00d7'), ('4', '4\u00d7'),
                                              ('5', '5\u00d7'), ('6', '6\u00d7'))),
    )),
    ('screen', (
        _s('fullscreen', 'display', '0', SWITCH),
        _s('window_size', 'display', '1920x1080',
           ((f'{w}x{h}', f'{w} \u00d7 {h}') for w, h in ((1280, 720), (1366, 768), (1600, 900), (1920, 1080), (2560, 1440),
                                                        (3200, 1800), (3840, 2160)))),
        _s('vk_present', 'display', 'mailbox',
           (('mailbox', 'Mailbox'), ('fifo', 'set.present_vsync'), ('immediate', 'set.present_immediate'))),
        _s('fps_limit', 'frame rate', 'display',
           [(n, n + ' FPS') for n in ('30', '35', '40', '45', '50', '60', '75', '90', '120', '144', '165', '240')] +
           [('none', 'set.fps_most'), ('half', 'set.fps_half'), ('display', 'set.fps_display')]),
        _s('gpu_name', 'display', '', (('', 'set.gpu_auto'),)),
        _s('perf_overlay', 'display', 'off', (('off', 'set.off'), ('fps', 'FPS'), ('full', 'set.perf_full'))),
        _s('device_profile', 'display', 'auto',
           (('auto', 'set.auto'), ('desktop', 'set.profile_desktop'), ('deck', 'set.profile_deck'),
            ('handheld', 'set.profile_handheld'))),
    )),
    ('game', (
        _s('lang', 'language', '', (('', 'set.lang_auto'),) + LANGS),
        _s('voice_lang', 'language', 'game',
           (('game', 'set.voice_auto'), ('en', 'set.voice_en'), ('ja', 'lang.ja'), ('de', 'lang.de'), ('fr', 'lang.fr'),
            ('it', 'lang.it'), ('es', 'lang.es'), ('es-419', 'lang.es-419'), ('pt-BR', 'lang.pt-BR'),
            ('fr-CA', 'lang.fr-CA'))),
        _s('operation_mode', 'language', 'docked', (('docked', 'set.mode_docked'), ('handheld', 'set.mode_handheld'))),
        _s('fast_text', 'language', '0', SWITCH),
        _s('skip_title', 'files', '0', SWITCH),
        _s('audio_channels', 'audio', 'stereo', (('auto', 'set.auto'), ('stereo', 'set.stereo'), ('5.1', 'set.surround'))),
        _s('pad_driver', 'input', 'auto', (('auto', 'set.auto'), ('compat', 'set.pad_compat'))),
    )),
)
SETTINGS = {s.key: s for _page, rows in PAGES for s in rows}

# The device profiles' values of the keys this page shows (runtime/cfg.c DECK, HANDHELD, STEAMOS_HANDHELD): a player's
# own line wins over them, and without one they are what is in effect.
PROFILES = {
    'desktop': {},
    'deck': {'fullscreen': '1', 'window_size': '1280x800', 'vk_present': 'fifo', 'fps_limit': '60',
             'operation_mode': 'handheld', 'tex_quality': 'quarter', 'game_res': '800', 'game_aspect': '16:10', 'dlaa': '0',
             'taa': 'fsr1', 'dlss': 'quality'},
    'handheld': {'fullscreen': '1', 'fps_limit': '60', 'game_res': '1080', 'game_aspect': 'window',
                 'operation_mode': 'handheld'},
    # another maker's handheld with SteamOS: no value of device_profile, which says handheld there
    'steamos': {'fullscreen': '1', 'vk_present': 'fifo', 'fps_limit': '60', 'game_res': '1080', 'game_aspect': 'window',
                'operation_mode': 'handheld', 'dlaa': '1', 'taa': 'fsr1', 'dlss': 'quality'},
}
# device_profile = deck on a computer that is no handheld, as low_end_on writes it: the Deck's with a smaller picture (cfg.c LIGHT)
PROFILES['light'] = {**PROFILES['deck'], 'fps_limit': '40', 'game_res': '720', 'game_aspect': '16:9', 'dlaa': '1'}
DECK_PRODUCTS = ('Jupiter', 'Galileo')

# ---- the low-end PC set
# What of the profile belongs to the Steam Deck's screen and not to a slow computer: written as the player has it now.
LOW_END_KEEPS = ('fullscreen', 'window_size', 'vk_present', 'fps_limit', 'game_aspect')
# Lines of the player's that would win over the profile, or cost what it saves: out while the set is on.
LOW_END_DROPS = {'game_res': 'display', 'render_scale': 'display', 'dlaa': 'display', 'taa': 'display', 'dlss': 'display',
                 'framegen': 'display', 'plain_scaler': 'display', 'output_res': 'display', 'grass_distance': 'display',
                 'tex_quality': 'performance', 'replay_async': 'performance', 'replay_threads': 'performance',
                 'memory': 'performance', 'operation_mode': 'language'}
LOW_END_FILE = Path('build-cache') / 'before-low-end.json'
SECTIONS = {**LOW_END_DROPS, **{s.key: s.section for s in SETTINGS.values()}}


# ---- this computer

@dataclass(frozen=True)
class Machine:
    """What the page needs to know of the computer and the game folder to offer what runs here."""
    gpus: tuple = ()             # components.Gpu, every adapter
    known: bool = False          # the adapters were asked for and answered (until then nothing is left out)
    have: frozenset = frozenset()    # the component groups in the game folder (components.usable)
    fsr_fg: bool = True          # AMD's frame generation library is there
    fsr_default: bool = True     # the temporal AMD FSR is the upscaler where DLSS does not run (Linux: with FSR 4 there)
    fg_mod: bool = False         # the RTX 20 / 30 frame generation mod is installed (installer/fgmod.py)
    names: tuple = ()            # the graphics cards by the names the game picks one by
    screen: tuple = ()           # the monitor's size in its own pixels
    profile: str = 'desktop'     # what device_profile = auto comes to
    env: dict = field(default_factory=dict)   # {key: value} the environment sets


def product_names(root='/sys'):
    """The firmware's names of this computer (runtime/cfg.c on_steam_deck, on_windows_handheld)."""
    if os.name == 'nt':
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\BIOS') as key:
                return [str(winreg.QueryValueEx(key, 'SystemProductName')[0])]
        except OSError:
            return []
    found = []
    for name in ('product_name', 'product_family', 'product_version'):
        try:
            found.append((Path(root) / 'class' / 'dmi' / 'id' / name).read_text(encoding='utf-8', errors='replace').strip())
        except OSError:
            pass
    return found


def detected_profile(names, env=os.environ):
    """What device_profile = auto comes to on a computer with these firmware names."""
    steam = env.get('SteamDeck') == '1'   # Steam sets it on other makers' handhelds with SteamOS too
    if any(n in DECK_PRODUCTS for n in names):
        return 'deck'
    if any(h in n for n in names for h in components.HANDHELD_PRODUCTS if h not in DECK_PRODUCTS):
        return 'steamos' if steam else 'handheld'
    return 'deck' if steam else 'desktop'


def environment(env=os.environ):
    """{key: value} of the page's settings the environment sets: they win over the file, for the game started from here
    too, so the page shows them and changes nothing."""
    found = {}
    for key in SETTINGS:
        value = next((env[p + key.upper()].strip() for p in ENV_PREFIXES if env.get(p + key.upper(), '').strip()), '')
        if value:
            found[key] = value
    return found


def logged_gpus(dest):
    """The graphics cards as Vulkan names them, from the game's last log ("vk: gpu 0: <name> (type 2, ...)"); the
    processor standing in for a card (type 4) is left out."""
    try:
        with open(Path(dest) / 'logs' / 'rekarina.log', encoding='utf-8', errors='replace') as f:
            head = f.read(256 * 1024)
    except OSError:
        return ()
    return tuple(dict.fromkeys(m.group(1) for m in re.finditer(r'vk: gpu \d+: (.+) \(type (\d), api', head) if m.group(2) != '4'))


def card_names(gpus, dest):
    """The names the game can be told to pick a card by. Windows names its adapters as Vulkan does; Linux does not, so
    there the names come from the game's own log, and before its first start only NVIDIA's are known (nvidia-smi's)."""
    names = [g.name for g in gpus if os.name == 'nt' or g.vendor == 'nvidia']
    if os.name != 'nt':
        names = list(logged_gpus(dest)) or names
    return tuple(dict.fromkeys(names))


def machine(dest, gpus, known, screen=()):
    """The Machine of a game folder on this computer. gpus: components.detect_all's answer (known False: none yet)."""
    from . import fgmod
    dest = Path(dest)
    have = frozenset(components.usable(dest))
    if os.name == 'nt':
        fsr_fg = any((dest / f).is_file() for f in ('amd_fidelityfx_framegeneration_vk.dll', 'amd_fidelityfx_vk.dll'))
    else:
        fsr_fg = (dest / 'libamd_fidelityfx_vk.so').is_file()
    return Machine(tuple(gpus or ()), known, have, fsr_fg, os.name == 'nt' or 'fsr' in have,
                   fgmod.status(dest) == 'installed', card_names(gpus or (), dest), tuple(screen),
                   detected_profile(product_names()), environment())


# ---- the page

@dataclass(frozen=True)
class Row:
    setting: Setting
    label: str           # text ids or plain names, as Setting.values
    value: str           # what is in effect
    name: str
    default_name: str
    values: tuple        # (value, name) offered here
    changed: bool        # the file or the environment says other than the default
    disabled: str        # the text id that says why nothing changes it now, '' when it can be changed


class Values:
    """A settings file as read at one moment, on a Machine."""

    def __init__(self, values, machine):
        self.file, self.machine = dict(values), machine
        self.set = {**self.file, **machine.env}
        if self.set.get('fps60') == '0' and 'fps_limit' not in self.set:   # an older key: a limit of 30
            self.set['fps_limit'] = '30'

    @property
    def profile(self):
        chosen = self.set.get('device_profile', 'auto').lower()
        if chosen == 'auto' or chosen == 'handheld' and self.machine.profile == 'steamos':
            return self.machine.profile
        if chosen == 'deck' and self.machine.profile not in ('deck', 'steamos'):
            return 'light'
        return chosen if chosen in ('deck', 'handheld') else 'desktop'

    def gpu(self):
        """The card the game will draw with: the one its name picks, else the best."""
        wanted = self.set.get('gpu_name', '').lower()
        named = [g for g in self.machine.gpus if wanted and wanted in g.name.lower()]
        return named[0] if named else components.pick(list(self.machine.gpus))

    def dlss_here(self):
        """DLSS runs with this card and these files; before the card is known the page does not say otherwise."""
        gpu = self.gpu()
        return 'dlss' in self.machine.have and (not self.machine.known or bool(gpu and gpu.rtx))

    def default(self, key):
        """The value when the file has no line of the key."""
        found = PROFILES[self.profile].get(key) if key != 'device_profile' else None
        if found is None:
            found = SETTINGS[key].default
        if key == 'taa' and not found:   # the device's own (menu.cpp opt_default_next)
            found = 'dlss' if self.dlss_here() else 'fsr3' if self.machine.fsr_default else 'fsr1'
        return found

    def value(self, key):
        """What is in effect, in the spelling the list has."""
        value = self.set.get(key)
        if value is None:
            value = self.default(key)
        if key == 'lang':
            value = ini.canonical_language(value)
        listed = [v for v, _name in SETTINGS[key].values]
        value = next((v for v in listed if v.lower() == value.lower()), value)
        framegen = key in ('dlaa', 'taa') and self.value('framegen') != 'off'
        if key == 'dlaa' and framegen:   # frame generation needs it and turns it on (runtime/cfg.c)
            value = '1'
        if key == 'taa':   # what runs here in its place (menu.cpp taa_in_effect)
            if value not in ('dlss', 'fsr3', 'fsr1') or value == 'dlss' and not self.dlss_here():
                value = 'dlss' if self.dlss_here() else 'fsr3' if self.machine.fsr_default else 'fsr1'
            if value == 'fsr1' and framegen:   # it has no motion vectors to give
                value = 'fsr3'
        return value

    def offered(self, key):
        """(value, name) of what can be chosen on this computer, the value in effect among them."""
        s, m, gpu = SETTINGS[key], self.machine, self.gpu()
        rtx, now = (gpu.rtx or 0) if gpu else 0, self.value(key)
        values = list(s.values)
        if key == 'taa':
            fg = self.value('framegen') != 'off'
            runs = {'dlss': self.dlss_here(), 'fsr3': True, 'fsr1': not fg}
            values = [v for v in values if runs[v[0]]]
        elif key == 'framegen':
            dlss = 'dlssg' in m.have and (not m.known or rtx >= 40 or (rtx >= 20 and m.fg_mod))
            values = [v for v in values if v[0] == 'off' or (dlss if v[0] == 'dlss' else m.fsr_fg)]
        elif key == 'framegen_mult':
            values = [v for v in values if v[0] == '2' or not m.known or rtx >= 50]
        elif key == 'dlss':
            values = [(v, self.name(key, v)) for v, _name in values]
        elif key == 'gpu_name':
            values += [(n, n) for n in m.names]
            match = next((n for n in m.names if now and now.lower() in n.lower()), None)
            now = match or now
        elif key == 'window_size' and m.screen:
            fits = lambda v: all(int(a) <= b for a, b in zip(v.split('x'), m.screen))   # noqa: E731
            values = [v for v in values if fits(v[0]) or v[0] in (now, s.default)]
        if now not in [v for v, _name in values]:   # set by hand, or by a newer game: shown as it is written
            values.append((now, self.name(key, now)))
            if key in ('fps_limit', 'window_size'):   # among the numbers, where its size puts it
                values.sort(key=lambda v: _size(v[0]))
        return tuple(values)

    def name(self, key, value):
        """The name of a value, one the list lacks as it is written in the file."""
        if key == 'dlss' and value == 'dlaa' and not self.dlss_here():
            return 'set.mode_native'
        name = dict(SETTINGS[key].values).get(value)
        if name is None and key == 'window_size':
            name = value.replace('x', ' \u00d7 ')
        elif name is None and key == 'fps_limit' and value.isdigit():
            name = value + ' FPS'
        return name or value

    def disabled(self, key):
        """Why the row does nothing now (menu.cpp rows_upscale), as a text id; '' when it can be changed."""
        if key in self.machine.env:
            return 'set.by_env'
        on, fg = self.value('dlaa') != '0', self.value('framegen')
        if key == 'dlaa' and fg != 'off':
            return 'set.on_for_fg'
        if key in ('taa', 'dlss') and not on:
            return 'set.needs_dlaa' if self.dlss_here() else 'set.needs_fsr'
        if key == 'edge_aa' and on:
            return 'set.edge_base_only'
        if key == 'framegen_mult' and fg != 'dlss':
            return 'set.mult_dlss_only'
        return ''

    def label(self, key):
        """The menu calls the upscaler's switch and mode by the maker whose upscaler runs here."""
        return SETTINGS[key].label + ('_fsr' if key in ('dlaa', 'dlss') and not self.dlss_here() else '')

    def row(self, key):
        values, now, default = self.offered(key), self.value(key), self.default(key)
        if key == 'gpu_name':
            now = next((v for v, _name in values if now and v and now.lower() in v.lower()), now)
        return Row(SETTINGS[key], self.label(key), now, self.name(key, now), self.name(key, default), values,
                   now != default, self.disabled(key))

    def rows(self, page):
        return [self.row(s.key) for s in dict(PAGES)[page]]

    def step(self, key, step, wrap=False):
        """The value `step` places on in the row's list, None when it stays: the ends stop it, or lead round (wrap)."""
        row = self.row(key)
        if row.disabled or len(row.values) < 2:
            return None
        listed = [v for v, _name in row.values]
        at = listed.index(row.value) + step
        at = at % len(listed) if wrap else max(0, min(len(listed) - 1, at))
        return listed[at] if listed[at] != row.value else None

    def low_end(self):
        """The low-end PC set (or the same profile chosen by hand) is on."""
        return self.file.get('device_profile', '').lower() == 'deck'


def _size(value):
    """A number to sort a frame limit or a window size by; the words of the frame limit stay last, in their order."""
    parts = value.split('x')
    if not all(p.isdigit() for p in parts):
        return (1, {'none': 0, 'half': 1, 'display': 2}.get(value, 3))
    n = 1
    for p in parts:
        n *= int(p)
    return (0, n)


# ---- changes

def ini_file(dest):
    """The game folder's settings file, the new name unless only the old one is there."""
    from . import oot
    return oot.game_ini(dest) or Path(dest) / oot.INI


def read(dest):
    """{key: value} of the game folder's settings file; {} when it has none."""
    try:
        return ini.read_values(ini_file(dest).read_bytes())
    except FileNotFoundError:
        return {}


def reset_of(keys):
    """The change that takes keys back to their defaults: their lines go, and with them the ones that say the same."""
    changes = {key: None for key in keys}
    if 'fps_limit' in changes:
        changes['fps60'] = None     # the older key for a limit of 30
    if 'gpu_name' in changes:
        changes['gpu_index'] = None
    return changes


def change_of(key, value):
    """What choosing value writes, as the in-game menu writes it."""
    if key in ('gpu_name', 'lang') and not value:   # Automatic is the key without a line
        return reset_of([key])
    changes = {key: value}
    if key == 'gpu_name':       # the name alone picks the card; an index left from another choice would argue with it
        changes['gpu_index'] = None
    if key == 'framegen' and value != 'off':
        changes['dlaa'] = '1'   # its depth and motion vectors
    return changes


def write(dest, changes):
    """The changes in the game folder's settings file; returns the values it now has. OSError when it cannot be
    written."""
    return ini.update_file(ini_file(dest), changes, SECTIONS)


def low_end_on(dest, machine):
    """The low-end PC set: device_profile = deck, without the player's lines that would win over it. What it changes is
    kept for low_end_off. Returns the file's values."""
    test_off(dest)   # a test's lines are not what the player had
    before = read(dest)
    now = Values(before, machine)
    changes = {'device_profile': 'deck', **{key: None for key in LOW_END_DROPS},
               **{key: now.value(key) for key in LOW_END_KEEPS}}
    kept = Path(dest) / LOW_END_FILE
    kept.parent.mkdir(parents=True, exist_ok=True)
    kept.write_text(json.dumps({key: before.get(key) for key in changes}, indent=1), encoding='utf-8', newline='\n')
    try:
        return write(dest, changes)
    except OSError:
        kept.unlink(missing_ok=True)   # nothing was changed
        raise


def low_end_record(dest):
    """{key: the line's value before low_end_on, or None}; {} without a record that makes sense."""
    try:
        saved = json.loads((Path(dest) / LOW_END_FILE).read_text(encoding='utf-8'))
        return {k: v for k, v in saved.items() if k in SECTIONS and (v is None or isinstance(v, str) and '\n' not in v)}
    except (OSError, ValueError, AttributeError):
        return {}


def low_end_off(dest):
    """The settings as they were before low_end_on; without its record (the profile was chosen by hand) only the profile
    goes. Returns the file's values."""
    values = write(dest, {'device_profile': None, **low_end_record(dest)})
    (Path(dest) / LOW_END_FILE).unlink(missing_ok=True)
    return values


def reset_all(dest):
    """Every setting of the page at its default. The low-end PC set goes with them, and a test's lines; the lines it had
    taken out that are not the page's come back. Returns the file's values."""
    test_off(dest)
    kept = low_end_record(dest) if read(dest).get('device_profile', '').lower() == 'deck' else {}
    values = write(dest, {**kept, **reset_of(SETTINGS)})
    (Path(dest) / LOW_END_FILE).unlink(missing_ok=True)
    return values


# ---- a test's lines
# Lines for rekarina.ini that a tester is asked to try, taken from the message they came in: put in all at once, what they
# stood in place of kept, and put back when the test is over. By hand a line went missing, was mistyped or stayed for good.
TEST_FILE = Path('build-cache') / 'before-test.json'
TEST_LINE = re.compile(r"""(?<![?&])\b([A-Za-z][A-Za-z0-9_]{1,40})[ \t]*=[ \t]*([A-Za-z0-9_.:%-]++)(?=[\s,;`"')*]|$)""")


def test_lines(text):
    """{key: value} of the `key = value` lines in a message, in its words or on lines of their own, with or without
    the variable's prefix. A one-word name counts with the prefix or when it is a setting's ("trace = sched" could be
    words of the message, REKARINA_TRACE = sched cannot), and "ab" beside a line whose value is ab: the pair makes a
    benchmark compare a switch with itself, and the second line does nothing without the first. A value is one word; a
    path is not taken, as a message could point the game at a folder of its writer's."""
    found = {}
    lines = TEST_LINE.findall(text)
    by_turns = any(value.rstrip('.') == 'ab' for _, value in lines)
    for key, value in lines:
        name = key
        for prefix in ENV_PREFIXES:
            key = key.removeprefix(prefix)
        named, key, value = key != name, key.lower(), value.rstrip('.')
        if value and (named or '_' in key or key in SECTIONS or key == 'ab' and by_turns):
            found[key] = value
    return found


def test_record(dest):
    """{key: the line's value before the test, or None}; {} while no test is on."""
    try:
        saved = json.loads((Path(dest) / TEST_FILE).read_text(encoding='utf-8'))
        return {k: v for k, v in saved.items() if ini.KEY_LINE.fullmatch(k) and (v is None or isinstance(v, str) and '\n' not in v)}
    except (OSError, ValueError, AttributeError):
        return {}


# Test lines that players were asked to try and that have had their answer: ways round something fixed since that switch a
# speed-up off, and recorders that cost frames. Typed into the file by hand they stay for good and are easily forgotten: a
# player's benchmarks ran for weeks with the first three.
SETTLED_TESTS = {'tex_rel', 'pred_lazy', 'fb_keep', 'cs_keep', 'commit_walk', 'oq_force', 'gpu_passtime', 'crit', 'crit_out',
                 'pacelog', 'sections', 'trace', 'results_host', 'async_capture', 'capture_thread', 'guest_yield'}


def leftovers(dest, values):
    """{key: None} of the settled tests' lines among the settings file's values, beside those of a test that is on
    (test_on)."""
    return dict.fromkeys(sorted(SETTLED_TESTS & values.keys() - test_record(dest).keys()))


def test_on(dest, lines):
    """A test's lines into the settings file, beside those of a test that is on. Returns the file's values."""
    was, before = test_record(dest), read(dest)
    kept = Path(dest) / TEST_FILE
    kept.parent.mkdir(parents=True, exist_ok=True)
    kept.write_text(json.dumps({**{key: before.get(key) for key in lines}, **was}, indent=1), encoding='utf-8', newline='\n')
    try:
        return ini.update_file(ini_file(dest), lines, {**dict.fromkeys(lines, 'performance'), **SECTIONS})
    except OSError:
        if was:
            kept.write_text(json.dumps(was, indent=1), encoding='utf-8', newline='\n')
        else:
            kept.unlink(missing_ok=True)   # nothing was changed
        raise


def test_off(dest):
    """The lines as they were before the test, and those of settled tests gone. Returns the file's values."""
    was = {**leftovers(dest, read(dest)), **test_record(dest)}
    values = ini.update_file(ini_file(dest), was, {**dict.fromkeys(was, 'performance'), **SECTIONS}) if was else read(dest)
    (Path(dest) / TEST_FILE).unlink(missing_ok=True)
    return values
