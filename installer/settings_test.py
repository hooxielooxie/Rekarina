"""Tests of the Settings page's logic (installer/settings.py, the key functions of installer/ini.py) on made-up game
folders, and of its lists against the game's own sources. Standard library only.

    python -m unittest installer.settings_test
"""
import json
import re
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

from . import components, ini, settings
from .guilogic import UI_LANGUAGES, load_texts

RUNTIME = Path(__file__).resolve().parent.parent / 'runtime'
RTX = components.Gpu('NVIDIA GeForce RTX 5070', 'nvidia', 12 << 30)
RTX30 = components.Gpu('NVIDIA GeForce RTX 3060', 'nvidia', 12 << 30)
RADEON = components.Gpu('AMD Radeon RX 6600', 'amd', 8 << 30)
IGPU = components.Gpu('AMD Radeon(TM) Graphics', 'amd', 0, True)
PC = settings.Machine((RTX, IGPU), True, frozenset({'dlss', 'dlssg', 'fsr'}), names=(RTX.name, IGPU.name), screen=(2560, 1440))
AMD = settings.Machine((RADEON,), True, frozenset({'fsr'}), names=(RADEON.name,), screen=(1920, 1080))
SECTIONS = settings.SECTIONS

FILE = ('# rekarina.ini: settings\r\n'
        '[display]\r\n'
        '# Picture height.\r\n'
        '# game_res = 1440\r\n'
        '  TOTK_Fullscreen=1\r\n'
        'my_own_key = "keep me" ; as it is\r\n'
        '\r\n'
        '[audio]\r\n'
        '# volume = 100\r\n').encode()


class IniKeys(unittest.TestCase):
    def test_reads_what_the_game_reads(self):
        data = (b'\xef\xbb\xbf[display]\nREKARINA_GAME_RES = 900\ntotk_hdr=1\n  fullscreen =  0 \nfullscreen = 1\n'
                b'taa =\n# dlaa = 1\n; dlss = quality\nlang = "ru"\nno equals sign\nwindow_size = 1280x720\r\n')
        self.assertEqual(ini.read_values(data), {'game_res': '900', 'hdr': '1', 'fullscreen': '1', 'lang': 'ru',
                                                 'window_size': '1280x720'})
        self.assertEqual(ini.read_values(b''), {})

    def test_a_line_keeps_its_spelling_and_the_rest_its_bytes(self):
        new = ini.change_values(FILE, {'fullscreen': '0'}, SECTIONS)
        self.assertEqual(new, FILE.replace(b'  TOTK_Fullscreen=1\r\n', b'  TOTK_Fullscreen = 0\r\n'))

    def test_a_new_key_goes_under_its_example(self):
        new = ini.change_values(FILE, {'game_res': '720'}, SECTIONS)
        self.assertEqual(new, FILE.replace(b'# game_res = 1440\r\n', b'# game_res = 1440\r\ngame_res = 720\r\n'))

    def test_a_key_without_an_example_ends_its_section(self):
        new = ini.change_values(FILE, {'hdr': '1'}, SECTIONS)
        self.assertEqual(new, FILE.replace(b'as it is\r\n', b'as it is\r\nhdr = 1\r\n'))

    def test_a_section_the_file_lacks(self):
        new = ini.change_values(FILE, {'fast_text': '1', 'lang': 'de'}, SECTIONS)
        self.assertEqual(new, FILE + b'\r\n[language]\r\nfast_text = 1\r\nlang = de\r\n')
        self.assertEqual(ini.change_values(b'', {'hdr': '1'}, SECTIONS), b'[display]\nhdr = 1\n')
        self.assertEqual(ini.change_values(b'x = 1', {'hdr': '1'}, SECTIONS), b'x = 1\n\n[display]\nhdr = 1\n')

    def test_a_key_taken_out(self):
        data = FILE + b'fullscreen = 0\r\n'
        self.assertEqual(ini.change_values(data, {'fullscreen': None}, SECTIONS), FILE.replace(b'  TOTK_Fullscreen=1\r\n', b''))
        self.assertEqual(ini.change_values(FILE, {'hdr': None}, SECTIONS), FILE)

    def test_the_last_line_counts(self):
        data = b'hdr = 0\nhdr = 1'
        self.assertEqual(ini.change_values(data, {'hdr': '0'}, SECTIONS), b'hdr = 0\nhdr = 0')

    def test_bytes_that_are_no_text(self):
        data = b'\xef\xbb\xbf# caf\xe9 \xe2\x80\xa8 x\n[display]\nhdr = 0\n'
        self.assertEqual(ini.change_values(data, {'hdr': '1'}, SECTIONS), data.replace(b'hdr = 0', b'hdr = 1'))


class Folder(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.dest = Path(self.tmp.name) / 'game'
        self.dest.mkdir()
        self.file = self.dest / 'rekarina.ini'
        self.file.write_bytes(FILE)

    def values(self, machine=PC):
        return settings.Values(settings.read(self.dest), machine)


class Writing(Folder):
    def test_only_the_chosen_key_changes(self):
        """The game may have written the file since the page read it: what it wrote stays."""
        settings.read(self.dest)
        self.file.write_bytes(FILE + b'volume = 40\r\n')
        got = settings.write(self.dest, settings.change_of('game_res', '900'))
        self.assertEqual((got['game_res'], got['volume'], got['my_own_key']), ('900', '40', '"keep me" ; as it is'))
        self.assertIn(b'volume = 40\r\n', self.file.read_bytes())
        self.assertEqual([p.name for p in self.dest.iterdir()], ['rekarina.ini'])   # nothing left beside it

    def test_the_old_file_name(self):
        self.file.rename(self.dest / 'totk.ini')
        settings.write(self.dest, {'hdr': '1'})
        self.assertFalse(self.file.exists())
        self.assertEqual(settings.read(self.dest)['hdr'], '1')

    def test_no_file_yet(self):
        self.file.unlink()
        self.assertEqual(settings.read(self.dest), {})
        settings.write(self.dest, {'hdr': '1'})
        self.assertEqual(self.file.read_bytes(), b'[display]\nhdr = 1\n')

    def test_a_file_that_cannot_be_written(self):
        self.file.unlink()
        self.file.mkdir()
        with self.assertRaises(OSError):
            settings.write(self.dest, {'hdr': '1'})

    def test_what_a_choice_writes(self):
        change = settings.change_of
        self.assertEqual(change('framegen', 'fsr3'), {'framegen': 'fsr3', 'dlaa': '1'})
        self.assertEqual(change('framegen', 'off'), {'framegen': 'off'})
        self.assertEqual(change('gpu_name', RTX.name), {'gpu_name': RTX.name, 'gpu_index': None})
        self.assertEqual(change('gpu_name', ''), {'gpu_name': None, 'gpu_index': None})
        self.assertEqual(change('lang', ''), {'lang': None})
        self.assertEqual(settings.reset_of(['fps_limit']), {'fps_limit': None, 'fps60': None})

    def test_everything_reset(self):
        settings.write(self.dest, {'game_res': '720', 'fast_text': '1'})
        self.file.write_bytes(self.file.read_bytes() + b'fps60 = 0\r\n')
        settings.write(self.dest, settings.reset_of(settings.SETTINGS))
        self.assertEqual(settings.read(self.dest), {'my_own_key': '"keep me" ; as it is'})
        self.assertFalse(any(r.changed for page, _rows in settings.PAGES for r in self.values().rows(page)))


class LowEnd(Folder):
    BEFORE = (b'[display]\nfullscreen = 1\ndlss = quality\nframegen = dlss\ndlaa = 1\ngame_res = 2160\n'
              b'[performance]\ntex_quality = full\nmesh_emulate = 0\n[audio]\nvolume = 40\n')

    def test_on_and_off(self):
        self.file.write_bytes(self.BEFORE)
        before = settings.read(self.dest)
        self.assertFalse(self.values().low_end())
        settings.low_end_on(self.dest, PC)
        v = self.values()
        self.assertTrue(v.low_end())
        now = {key: v.value(key) for key in settings.SETTINGS}
        for key, value in {'game_res': '720', 'tex_quality': 'quarter', 'taa': 'fsr1', 'dlaa': '1', 'dlss': 'quality',
                           'framegen': 'off', 'operation_mode': 'handheld'}.items():
            self.assertEqual(now[key], value, key)
        # the window, V-Sync and the frame limit are the player's, not the Steam Deck's screen
        self.assertEqual((now['fullscreen'], now['window_size'], now['vk_present'], now['fps_limit']),
                         ('1', '1920x1080', 'mailbox', 'display'))
        kept = settings.read(self.dest)
        self.assertEqual((kept['volume'], kept['mesh_emulate']), ('40', '0'))
        settings.low_end_off(self.dest)
        self.assertEqual(settings.read(self.dest), before)
        self.assertFalse((self.dest / settings.LOW_END_FILE).exists())

    def test_a_message_s_lines(self):
        lines = settings.test_lines
        self.assertEqual(lines('Could you run it three times?\n1. as it is\n2. with `async_capture = 1` in rekarina.ini\n'
                               '3. with gpu_clock = 1 instead, it runs warmer.\nset "REKARINA_PIPE_SYNC=1"\ntaa=fsr3'),
                         {'async_capture': '1', 'gpu_clock': '1', 'pipe_sync': '1', 'taa': 'fsr3'})
        self.assertEqual(lines('Add game_res = 900.'), {'game_res': '900'})
        # what is no setting is not taken, nor an address, nor a path
        self.assertEqual(lines('fps = 60\nhello = world\nnothing here\nhttps://example.org/?utm_source=x&ref_id=2'), {})
        self.assertEqual(lines('save_folder = D:\\Cloud\nmods_dir = ../x\ndata_dir = //pc/share\nREKARINA_ROMFS = /tmp/x'), {})
        self.assertEqual(lines('REKARINA_TRACE = sched, `REKARINA_CRIT = 7600-7750`'), {'trace': 'sched', 'crit': '7600-7750'})
        # the pair that makes a benchmark compare a switch with itself; "ab" alone is no test
        self.assertEqual(lines('```\nab = 1\ncpu_save = ab\n```'), {'ab': '1', 'cpu_save': 'ab'})
        self.assertEqual(lines('ab = 1'), {})

    def test_a_test_on_and_off(self):
        self.file.write_bytes(self.BEFORE)
        before = settings.read(self.dest)
        self.assertEqual(settings.test_record(self.dest), {})
        settings.test_on(self.dest, {'mesh_emulate': '1', 'async_capture': '1'})
        settings.test_on(self.dest, {'mesh_emulate': 'tasks', 'pipe_sync': '1'})   # a second message
        now = settings.read(self.dest)
        self.assertEqual(now, {**before, 'mesh_emulate': 'tasks', 'async_capture': '1', 'pipe_sync': '1'})
        self.assertEqual(set(settings.test_record(self.dest)), {'mesh_emulate', 'async_capture', 'pipe_sync'})
        settings.test_off(self.dest)
        self.assertEqual((settings.read(self.dest), settings.test_record(self.dest)), (before, {}))
        settings.test_on(self.dest, {'mesh_emulate': '1'})
        settings.low_end_on(self.dest, PC)   # ends the test first: what it keeps are the player's lines
        settings.low_end_off(self.dest)
        self.assertEqual(settings.read(self.dest), before)

    def test_lines_left_from_a_test(self):
        kept = {'fullscreen': '1', 'far_shadow': '6144', 'bind_a': 'pad:south', 'gpu_clock': '1'}
        self.file.write_bytes(('[display]\n' + ''.join(f'{k} = {v}\n' for k, v in kept.items())
                               + 'tex_rel = 0\nREKARINA_PRED_LAZY = 0\n').encode())
        self.assertEqual(settings.leftovers(self.dest, settings.read(self.dest)), {'tex_rel': None, 'pred_lazy': None})
        settings.test_on(self.dest, {'pipe_sync': '1', 'trace': 'sched'})   # this test's own line is no leftover
        self.assertEqual(set(settings.leftovers(self.dest, settings.read(self.dest))), {'tex_rel', 'pred_lazy'})
        self.assertEqual(settings.test_off(self.dest), kept)
        self.assertEqual(settings.leftovers(self.dest, settings.read(self.dest)), {})

    def test_a_profile_chosen_by_hand(self):
        settings.write(self.dest, {'device_profile': 'deck', 'hdr': '1'})
        self.assertTrue(self.values().low_end())
        settings.low_end_off(self.dest)
        self.assertEqual({k: v for k, v in settings.read(self.dest).items() if k in SECTIONS}, {'fullscreen': '1', 'hdr': '1'})

    def test_a_record_that_makes_no_sense(self):
        settings.write(self.dest, {'device_profile': 'deck'})
        kept = self.dest / settings.LOW_END_FILE
        kept.parent.mkdir()
        for text in ('[1, 2]', 'not json', json.dumps({'hdr': 1, 'taa': 'fsr3\nx = 1', 'nonsense': '1'})):
            kept.write_text(text, encoding='utf-8')
            settings.write(self.dest, {'device_profile': 'deck'})
            settings.low_end_off(self.dest)
            self.assertEqual({k for k in settings.read(self.dest)}, {'fullscreen', 'my_own_key'}, text)


class InEffect(unittest.TestCase):
    """What the page shows for a file on a computer."""

    def row(self, key, values=None, machine=PC):
        return settings.Values(values or {}, machine).row(key)

    def offers(self, key, values=None, machine=PC):
        return [v for v, _name in self.row(key, values, machine).values]

    def test_defaults(self):
        for page, rows in settings.PAGES:
            for r in settings.Values({}, PC).rows(page):
                self.assertFalse(r.changed, r.setting.key)
                self.assertIn((r.value, r.name), r.values, r.setting.key)
                self.assertEqual(r.name, r.default_name, r.setting.key)

    def test_no_page_scrolls(self):
        self.assertLessEqual(max(len(rows) for _page, rows in settings.PAGES), 7)

    def test_values_in_another_case_and_old_codes(self):
        self.assertEqual(self.row('vk_present', {'vk_present': 'Immediate'}).value, 'immediate')
        self.assertEqual(self.row('lang', {'lang': 'zh-CN'}).value, 'zh-Hans')

    def test_a_value_set_by_hand_stays_listed(self):
        r = self.row('fps_limit', {'fps_limit': '72'})
        self.assertEqual((r.value, r.name, r.changed), ('72', '72 FPS', True))
        listed = [v for v, _name in r.values]
        self.assertEqual(listed[listed.index('72') - 1:][:3], ['60', '72', '75'])
        self.assertEqual(listed[-3:], ['none', 'half', 'display'])
        self.assertEqual(self.row('window_size', {'window_size': '1700x900'}).name, '1700 \u00d7 900')
        self.assertEqual(self.offers('game_res', {'game_res': '1000'})[-1], '1000')

    def test_older_frame_limit_key(self):
        self.assertEqual(self.row('fps_limit', {'fps60': '0'}).value, '30')
        self.assertEqual(self.row('fps_limit', {'fps60': '0', 'fps_limit': '90'}).value, '90')

    def test_window_sizes_fit_the_monitor(self):
        self.assertNotIn('3840x2160', self.offers('window_size'))
        self.assertIn('2560x1440', self.offers('window_size'))
        self.assertIn('3840x2160', self.offers('window_size', {'window_size': '3840x2160'}))
        self.assertIn('1920x1080', self.offers('window_size', machine=replace(PC, screen=(1280, 800))))   # the default

    def test_upscalers_by_card(self):
        self.assertEqual(self.offers('taa'), ['dlss', 'fsr3', 'fsr1'])
        self.assertEqual(self.offers('taa', machine=AMD), ['fsr3', 'fsr1'])
        self.assertEqual((self.row('taa').value, self.row('taa', machine=AMD).value), ('dlss', 'fsr3'))
        self.assertEqual(self.row('taa', {'taa': 'dlss'}, AMD).value, 'fsr3')   # what runs in its place
        linux = replace(AMD, have=frozenset(), fsr_default=False)
        self.assertEqual((self.row('taa', machine=linux).value, self.offers('taa', machine=linux)), ('fsr1', ['fsr3', 'fsr1']))
        self.assertEqual((self.row('dlaa').label, self.row('dlaa', machine=AMD).label), ('set.dlaa', 'set.dlaa_fsr'))
        self.assertEqual((self.row('dlss').name, self.row('dlss', machine=AMD).name), ('set.mode_dlaa', 'set.mode_native'))
        self.assertEqual(self.row('dlaa', machine=replace(PC, have=frozenset())).label, 'set.dlaa_fsr')   # no DLSS file

    def test_frame_generation(self):
        self.assertEqual(self.offers('framegen'), ['off', 'dlss', 'fsr3'])
        self.assertEqual(self.offers('framegen', machine=AMD), ['off', 'fsr3'])
        self.assertEqual(self.offers('framegen', machine=replace(AMD, fsr_fg=False)), ['off'])
        older = replace(PC, gpus=(RTX30,))
        self.assertEqual(self.offers('framegen', machine=older), ['off', 'fsr3'])
        self.assertEqual(self.offers('framegen', machine=replace(older, fg_mod=True)), ['off', 'dlss', 'fsr3'])
        self.assertEqual(self.offers('framegen_mult'), ['2', '3', '4', '5', '6'])
        self.assertEqual(self.offers('framegen_mult', machine=older), ['2'])
        on = {'framegen': 'fsr3', 'taa': 'fsr1'}
        self.assertEqual((self.row('dlaa', on).value, self.row('dlaa', on).disabled), ('1', 'set.on_for_fg'))
        self.assertEqual((self.row('taa', on).value, self.offers('taa', on)), ('fsr3', ['dlss', 'fsr3']))

    def test_rows_that_do_nothing_say_why(self):
        self.assertEqual(self.row('dlss').disabled, 'set.needs_dlaa')
        self.assertEqual(self.row('taa', machine=AMD).disabled, 'set.needs_fsr')
        self.assertEqual(self.row('taa', {'dlaa': '1'}).disabled, '')
        self.assertEqual((self.row('edge_aa').disabled, self.row('edge_aa', {'dlaa': '1'}).disabled), ('', 'set.edge_base_only'))
        self.assertEqual(self.row('framegen_mult').disabled, 'set.mult_dlss_only')
        self.assertEqual(self.row('framegen_mult', {'framegen': 'dlss'}).disabled, '')
        by_env = replace(PC, env=settings.environment({'TOTK_HDR': '1', 'REKARINA_LANG': ' ', 'REKARINA_ANISO': '8 '}))
        self.assertEqual(by_env.env, {'hdr': '1', 'aniso': '8'})
        r = self.row('hdr', {'hdr': '0'}, by_env)
        self.assertEqual((r.value, r.disabled), ('1', 'set.by_env'))
        self.assertIsNone(settings.Values({}, by_env).step('hdr', 1))

    def test_graphics_cards(self):
        self.assertEqual(self.offers('gpu_name'), ['', RTX.name, IGPU.name])
        r = self.row('gpu_name', {'gpu_name': 'geforce rtx 5070'})   # a part of the name, as the game takes it
        self.assertEqual((r.value, r.name, len(r.values)), (RTX.name, RTX.name, 3))
        self.assertEqual(self.offers('gpu_name', {'gpu_name': 'Gone'})[-1], 'Gone')
        # with the processor's graphics chosen the page offers what runs on them
        self.assertEqual(self.offers('taa', {'gpu_name': IGPU.name}), ['fsr3', 'fsr1'])
        # until the cards are known nothing is left out
        unknown = settings.Machine(have=frozenset({'dlss', 'dlssg', 'fsr'}))
        self.assertEqual(self.offers('taa', machine=unknown), ['dlss', 'fsr3', 'fsr1'])
        self.assertEqual(self.offers('framegen', machine=unknown), ['off', 'dlss', 'fsr3'])

    def test_steps(self):
        v = settings.Values({}, PC)
        self.assertEqual(v.step('game_res', -1), '1080')
        self.assertEqual(v.step('game_res', 1), '1800')
        self.assertIsNone(v.step('fullscreen', -1))
        self.assertEqual(v.step('fullscreen', -1, wrap=True), '1')
        self.assertIsNone(v.step('dlss', 1))   # its switch is off
        self.assertEqual(settings.Values({'fps_limit': 'display'}, PC).step('fps_limit', 1, wrap=True), '30')
        self.assertEqual(settings.Values({'fps_limit': '75'}, PC).step('fps_limit', 1), '90')

    def test_profiles(self):
        deck = replace(AMD, profile='deck')
        for chosen in ({}, {'device_profile': 'deck'}):
            self.assertEqual([self.row(key, chosen, deck).value for key in ('game_res', 'fps_limit', 'game_aspect', 'dlaa')],
                             ['800', '60', '16:10', '0'])
            self.assertFalse(self.row('game_res', chosen, deck).changed)
        self.assertEqual([self.row(key, {'device_profile': 'deck'}).value for key in ('game_res', 'fps_limit', 'game_aspect', 'dlaa')],
                         ['720', '40', '16:9', '1'])   # a PC with the low-end set
        self.assertEqual(self.row('game_res', {'device_profile': 'desktop'}, deck).value, '1440')
        self.assertEqual(self.row('device_profile', machine=deck).value, 'auto')
        self.assertEqual(self.row('window_size', machine=deck).name, '1280 \u00d7 800')
        self.assertEqual(self.row('fps_limit', {'device_profile': 'handheld'}).value, '60')
        found = settings.detected_profile
        self.assertEqual(found(['Jupiter'], {}), 'deck')
        self.assertEqual(found([], {'SteamDeck': '1'}), 'deck')
        self.assertEqual(found(['Jupiter'], {'SteamDeck': '1'}), 'deck')
        self.assertEqual(found(['83L3', 'Legion Go S 8APU1'], {}), 'handheld')
        self.assertEqual(found(['83L3', 'Legion Go S 8APU1'], {'SteamDeck': '1'}), 'steamos')
        legion = replace(AMD, profile='steamos')
        for chosen in ({}, {'device_profile': 'handheld'}):
            self.assertEqual((self.row('game_res', chosen, legion).value, self.row('taa', chosen, legion).value), ('1080', 'fsr1'))
        self.assertEqual(self.row('game_res', {'device_profile': 'deck'}, legion).value, '800')
        self.assertEqual(found(['MS-7C91'], {}), 'desktop')

    def test_cards_by_the_games_log(self):
        with tempfile.TemporaryDirectory() as tmp:
            (Path(tmp) / 'logs').mkdir()
            (Path(tmp) / 'logs' / 'rekarina.log').write_text(
                '0.1 vk: gpu 0: AMD Radeon RX 9070 XT (RADV NAVI48) (type 2, api 1.4.305)\n'
                '0.1 vk: gpu 1: llvmpipe (LLVM 19.1.0, 256 bits) (type 4, api 1.4.305)\n'
                '0.1 vk: gpu 1 skipped: missing extension VK_EXT_mesh_shader\n', encoding='utf-8')
            self.assertEqual(settings.logged_gpus(tmp), ('AMD Radeon RX 9070 XT (RADV NAVI48)',))
            self.assertEqual(settings.logged_gpus(Path(tmp) / 'nowhere'), ())


# ---- the game's sources

def for_oot(text):
    """A source file as the Windows build of the game sees it: the branches of GAME_OOT and _WIN32 alone."""
    out, keep = [], []
    for line in text.splitlines():
        m = re.match(r'\s*#\s*(ifdef|ifndef|if|else|elif|endif)\b\s*(\w*)', line)
        if not m:
            if all(keep):
                out.append(line)
        elif m.group(1) == 'endif':
            keep.pop()
        elif m.group(1) in ('else', 'elif'):
            keep[-1] = not keep[-1]
        else:
            known = m.group(2) in ('GAME_OOT', '_WIN32')
            keep.append(not known if m.group(1) == 'ifndef' else known if m.group(1) == 'ifdef' else True)
    return '\n'.join(re.sub(r'\s//.*', '', line) for line in out)


def literal(text):
    """The text of a C string's inside: UTF-8 as it is, or as \\x escapes."""
    raw = re.sub(rb'\\(x[0-9a-fA-F]{2}|.)', lambda m: bytes([int(m[1][1:], 16)]) if m[1][:1] == b'x' and len(m[1]) == 3 else
                 {b'n': b'\n', b't': b'\t'}.get(m[1], m[1]), text.encode('utf-8'))
    return raw.decode('utf-8')


# The page's text id of each text of the in-game menu (runtime/ui_text.c, without UI_MENU_).
MENU_TEXTS = {
    'set.on': 'ON', 'set.off': 'OFF', 'set.auto': 'AUTO', 'set.by_env': 'SET_BY_ENV',
    'set.game_res': 'GAME_RES', 'set.by_window': 'GAME_RES_NATIVE', 'set.game_aspect': 'GAME_ASPECT',
    'set.hud_edges': 'HUD_EDGES', 'set.tex_quality': 'TEX_QUALITY', 'set.tex_auto': 'TEX_QUALITY_AUTO',
    'set.tex_full': 'TEX_QUALITY_FULL', 'set.tex_half': 'TEX_QUALITY_HALF', 'set.tex_quarter': 'TEX_QUALITY_QUARTER',
    'set.grass_distance': 'GRASS_DISTANCE', 'set.grass_game': 'GRASS_DISTANCE_GAME', 'set.aniso': 'ANISO',
    'set.aniso_game': 'ANISO_GAME', 'set.hdr': 'HDR', 'set.dlaa': 'DLAA', 'set.dlaa_fsr': 'DLAA_FSR', 'set.taa': 'TAA',
    'set.dlss': 'DLSS', 'set.dlss_fsr': 'DLSS_FSR', 'set.mode_dlaa': 'DLSS_DLAA', 'set.mode_native': 'DLSS_NATIVE_AA',
    'set.mode_quality': 'DLSS_QUALITY', 'set.mode_balanced': 'DLSS_BALANCED', 'set.mode_performance': 'DLSS_PERFORMANCE',
    'set.mode_ultra': 'DLSS_ULTRA', 'set.edge_aa': 'EDGE_AA', 'set.framegen': 'FRAMEGEN', 'set.framegen_mult': 'FG_MULT',
    'set.on_for_fg': 'DLAA_FOR_FG', 'set.needs_dlaa': 'NEEDS_DLAA_ON', 'set.needs_fsr': 'NEEDS_FSR_ON',
    'set.edge_base_only': 'EDGE_AA_BASE_ONLY', 'set.fullscreen': 'FULLSCREEN', 'set.window_size': 'WINDOW_SIZE',
    'set.vk_present': 'PRESENT', 'set.present_vsync': 'PRESENT_VSYNC', 'set.present_immediate': 'PRESENT_IMMEDIATE',
    'set.fps_limit': 'FPS_LIMIT', 'set.fps_most': 'FPS_UNLIMITED', 'set.fps_half': 'FPS_HALF', 'set.fps_display': 'FPS_DISPLAY',
    'set.gpu_name': 'GPU', 'set.gpu_auto': 'GPU_AUTO', 'set.perf_overlay': 'PERF_OVERLAY', 'set.perf_full': 'PERF_FULL',
    'set.lang': 'GAME_LANG', 'set.lang_auto': 'GAME_LANG_AUTO', 'set.voice_lang': 'VOICE_LANG',
    'set.voice_auto': 'VOICE_LANG_AUTO', 'set.operation_mode': 'OPERATION_MODE', 'set.mode_docked': 'MODE_DOCKED',
    'set.mode_handheld': 'MODE_HANDHELD', 'set.fast_text': 'FAST_TEXT', 'set.skip_title': 'SKIP_TITLE',
    'set.audio_channels': 'AUDIO_CHANNELS', 'set.stereo': 'CHANNELS_STEREO', 'set.surround': 'CHANNELS_51',
    'set.pad_driver': 'PAD_DRIVER', 'set.pad_compat': 'PAD_DRIVER_COMPAT', 'ui.settings_picture': 'GRAPHICS',
    'ui.settings_screen': 'TAB_SCREEN', 'ui.settings_game': 'TAB_GAME',
}
# Rows of the menu's pages that are read at the start and are not on this page, and why.
LEFT_OUT = {
    'GPU_INDEX': 'the card is chosen by its name (GPU_NAME)',
    'MENU_LANG': 'the menu is in the language of the text, and the menu itself changes it',
}


@unittest.skipUnless((RUNTIME / 'cfg.c').is_file() and (RUNTIME / 'ui' / 'menu.cpp').is_file(), 'no runtime sources')
class GameSources(unittest.TestCase):
    """The page's keys, defaults, values and texts are the game's: a change there shows here."""

    @classmethod
    def setUpClass(cls):
        cls.cfg = for_oot((RUNTIME / 'cfg.c').read_text(encoding='utf-8'))
        cls.menu = for_oot((RUNTIME / 'ui' / 'menu.cpp').read_text(encoding='utf-8'))
        cls.rows = {k: (d, v, live) for k, d, v, live in re.findall(
            r'\{"([A-Z0-9_]+)",\s*"([^"]*)",\s*(NULL|"[^"]*"),\s*(LIVE|RESTART)\}', cls.cfg)}
        cls.sections = dict(re.findall(r'\{"([A-Z0-9_]+)",\s*"([a-z ]+)"\}',
                                       cls.cfg.partition('} sections[] = {')[2].partition('};')[0]))

    def profile(self, name):
        body = self.cfg.partition(f'static const ProfileKey {name}[] = {{')[2].partition('};')[0]
        found = {k.lower(): v for k, v in re.findall(r'\{"([A-Z0-9_]+)",\s*"([^"]*)"\}', body)}
        self.assertTrue(found, name)
        return found

    def test_keys_defaults_values_and_sections(self):
        for s in settings.SETTINGS.values():
            default, values, _live = self.rows[s.key.upper()]
            self.assertEqual(s.default, default, s.key)
            if values != 'NULL' and s.key != 'lang':
                self.assertEqual([v for v, _name in s.values], values.strip('"').split('|') if s.key not in ('framegen',)
                                 else ['off', 'dlss', 'fsr3'], s.key)
                self.assertEqual({v for v, _name in s.values}, set(values.strip('"').split('|')), s.key)
        langs = self.rows['LANG'][1].strip('"').split('|')
        self.assertLessEqual({v for v, _name in settings.LANGS}, set(langs))
        for key, section in SECTIONS.items():
            self.assertEqual(self.sections[key.upper()], section, key)

    def test_the_profiles(self):
        for name, table in (('deck', 'DECK'), ('handheld', 'HANDHELD'), ('steamos', 'STEAMOS_HANDHELD')):
            got = {k: v for k, v in self.profile(table).items() if k in settings.SETTINGS}
            self.assertEqual(settings.PROFILES[name], got, name)
        light = {k: v for k, v in {**self.profile('DECK'), **self.profile('LIGHT')}.items() if k in settings.SETTINGS}
        self.assertEqual(settings.PROFILES['light'], light)
        # every line of the light profile is either the player's to keep, taken out of the way, or no choice of a player's
        self.assertEqual(set(self.profile('DECK')) - set(settings.LOW_END_KEEPS) - set(settings.LOW_END_DROPS),
                         {'deck_gyro', 'mesh_emulate', 'pool_end', 'linux_guest_memory',
                          'sharpness'})   # (a line of the player's own wins over the profile's, as the menu wrote it)
        names = re.search(r'names\[\] = \{("ROG Ally".*?)\};', self.cfg, re.S).group(1)
        self.assertEqual(set(re.findall(r'"([^"]+)"', names)),
                         set(components.HANDHELD_PRODUCTS) - set(settings.DECK_PRODUCTS))

    # ---- the in-game menu

    def menu_list(self, key):
        """[(value, name)] of the row of `key`: a name is a text of the menu's (its UI_MENU_ id) or the words."""
        call = re.search(rf'opt_(toggle|choice|choice_list)\("REKARINA_{key.upper()}",\s*([^;]*)\)', self.menu)
        self.assertTrue(call, key)
        kind, args = call.group(1), [a.strip() for a in re.split(r',\s*(?![^(]*\))', call.group(2))]
        if kind == 'toggle':
            return args[0], [('0', 'OFF'), ('1', 'ON')]
        before = self.menu[:call.start()]

        def array(name):
            body = [m.group(1) for m in re.finditer(rf'\b{name}\[[^\]]*\] = \{{(.*?)\}};', before, re.S)][-1]
            return [t[1:-1] and literal(t[1:-1]) if t.startswith('"') else t.replace('UI_MENU_', '')
                    for t in re.findall(r'"[^"]*"|UI_MENU_\w+', body)]

        if kind == 'choice':   # the values are the settings table's
            names = args[1].partition('?')[2].partition(':')[0].strip() or args[1]   # (DLSS's names where it runs)
            return args[0], list(zip(self.rows[key.upper()][1].strip('"').split('|'), array(names)))
        if key in ('taa', 'framegen'):   # built by what runs on the card
            block = before[before.rfind('opt_choice', 0, call.start() - 1):]
            pairs = re.findall(r'values\[n\] = "([^"]*)", names\[n\+\+\] = (?:"([^"]*)"|menu_text\(UI_MENU_(\w+)\))', block)
            return args[0], [(v, literal(plain) if plain else text) for v, plain, text in pairs]
        if key == 'fps_limit':   # the numbers name themselves, the last three rows have texts
            values = array(args[1])
            texts = re.findall(r'names\[N - \d\] = menu_text\(UI_MENU_(\w+)\)', before[before.rfind('row_fps_limit'):])
            return args[0], list(zip(values, [v + ' FPS' for v in values[:-len(texts)]] + texts, strict=True))
        return args[0], list(zip(array(args[1]), array('ids' if key == 'voice_lang' else args[2])))

    def test_values_and_names_are_the_menus(self):
        for s in settings.SETTINGS.values():
            if s.key in ('gpu_name', 'device_profile', 'lang', 'window_size'):   # no fixed list, or no row, in the menu
                continue
            label, listed = self.menu_list(s.key)
            labels = [f'UI_MENU_{MENU_TEXTS[t]}' for t in (s.label, s.label + '_fsr') if t in MENU_TEXTS]
            for one in labels:
                self.assertIn(one, label, s.key)
            ours = [(v, MENU_TEXTS.get(n, n)) for v, n in s.values]
            for (v, n), (menu_v, menu_n) in zip(ours, listed, strict=True):
                self.assertEqual(v, menu_v, s.key)
                if n.startswith('lang.') or n == 'set.voice_en':
                    self.assertTrue(menu_n.startswith('LANGNAME_'), s.key)
                elif not re.fullmatch(r'\d+ FPS|Mailbox|FPS|FXAA|SMAA', n):   # the same word in every language
                    self.assertEqual({'DLSS_CHARS_OFF': 'OFF', 'PERF_OFF': 'OFF', 'CHANNELS_AUTO': 'AUTO',
                                      'PAD_DRIVER_AUTO': 'AUTO'}.get(menu_n, menu_n), n, f'{s.key} = {v}')

    def test_window_sizes(self):
        sizes = re.search(r'kSizes\[\]\[2\] = \{(.*?)\};', self.menu, re.S).group(1)
        self.assertEqual([v for v, _name in settings.SETTINGS['window_size'].values],
                         [f'{w}x{h}' for w, h in re.findall(r'(\d+), (\d+)', sizes)])

    def test_languages(self):
        text = (RUNTIME / 'ui_text.c').read_text(encoding='utf-8')
        body = text.partition('int ui_text_game_langs(')[2].partition('};')[0]
        self.assertEqual([v for v, _name in settings.LANGS], re.findall(r'\{"([\w-]+)", UI_MENU_LANGNAME', body))

    def test_no_restart_setting_is_missing(self):
        """Every row of the menu's Screen, Game and Sound pages that is read at the start is on this page."""
        def body(name):
            start = re.search(rf'static \w+ {name}\([^)]*\) \{{\n', self.menu)
            return self.menu[start.end():self.menu.index('\n}', start.end())]

        shown = set()
        for name in ('tab_screen', 'tab_game', 'tab_sound', 'rows_upscale', 'row_gpu', 'row_game_lang', 'row_fps_limit'):
            shown |= set(re.findall(r'opt_\w+\("REKARINA_(\w+)"', body(name)))
        self.assertIn('GAME_RES', shown)
        at_start = {k for k in shown if self.rows.get(k, ('', '', 'LIVE'))[2] == 'RESTART'}
        self.assertEqual(at_start - {k.upper() for k in settings.SETTINGS} - set(LEFT_OUT), set())

    def test_texts_are_the_menus(self):
        """In every language the in-game menu speaks, a label or a value here is the menu's own word."""
        texts = menu_texts()
        self.assertGreater(len(texts), 10)
        for lang, words in texts.items():
            ours = load_texts(lang)
            for ident, name in MENU_TEXTS.items():
                if words.get(name):   # (a text the menu has in English only so far is translated here)
                    self.assertEqual(ours[ident], words[name], f'{lang}: {ident}')


def menu_texts():
    """{language: {text id without UI_MENU_: text}} of runtime/ui_text.c and the files it includes."""
    def entries(body):
        found = {}
        for m in re.finditer(r'\[UI_MENU_(\w+)\]\s*=\s*((?:"(?:[^"\\]|\\.)*"|[A-Z_]+|//[^\n]*|\s)+)', body):
            parts = re.findall(r'"((?:[^"\\]|\\.)*)"|//[^\n]*|([A-Z_]+)', m.group(2))
            if not any(macro for _text, macro in parts):   # (a file name put in by a macro is in no text used here)
                found[m.group(1)] = ''.join(literal(text) for text, _macro in parts)
        return found

    parts = re.split(r'static const char \*const text_(\w+)\[UI_TEXT_COUNT\] = \{',
                     (RUNTIME / 'ui_text.c').read_text(encoding='utf-8'))
    texts = {}
    for name, body in zip(parts[1::2], parts[2::2]):
        body = body[:body.index('\n};')]
        for include in re.findall(r'#include "(ui_text_\w+\.inc)"', body):
            body += (RUNTIME / include).read_text(encoding='utf-8')
        code = {'pt_br': 'pt-BR', 'zh_hans': 'zh-Hans', 'zh_hant': 'zh-Hant'}.get(name.lower(), name)
        texts[code] = entries(body)
    return texts


class Texts(unittest.TestCase):
    def test_every_label_has_its_words(self):
        """In every language: the labels, the lines that explain a row, the values' names. (That each language has every
        text the English one has is launcher_test's to check.)"""
        needed = {n for s in settings.SETTINGS.values() for _v, n in s.values if n.startswith(('set.', 'lang.'))}
        needed |= {t for s in settings.SETTINGS.values() for t in (s.label, s.help)} | {t for t in MENU_TEXTS}
        needed |= {'set.mult_dlss_only'} | {f'ui.settings_{page}' for page, _rows in settings.PAGES}
        for lang in UI_LANGUAGES:
            self.assertEqual(needed - set(load_texts(lang)), set(), lang)


class PageTest(unittest.TestCase):
    """The page itself (gui_oot.py, section "settings") on a made-up game folder: what it shows, and what the keys, the
    pointer and its plates do to rekarina.ini. Needs a display (an unseen window on Windows)."""

    def setUp(self):
        try:
            import tkinter as tk
            from . import gui_oot, oot, shots
            from .gui import fix_tcl_paths
            fix_tcl_paths()
            self.root = shots.unseen_root() if shots.AVAILABLE else tk.Tk()
        except Exception as e:   # no Tk, or no display
            self.skipTest(str(e))
        self.addCleanup(self.root.destroy)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dest, self.gui = Path(tmp.name), gui_oot
        (self.dest / 'rekarina.ini').write_bytes(FILE)
        self.app = gui_oot.RekarinaApp(self.root, 'en', oot.find_layout(None, None))
        self.app.forced_settings = (self.dest, PC)
        self.app.open_settings()
        self.root.update()

    def file(self):
        return {k: v for k, v in settings.read(self.dest).items() if k != 'my_own_key'}

    def rows(self):
        """[(label, value)] of the rows shown."""
        c = self.app.stage
        return [(c.itemcget(r[3], 'text'), c.itemcget(r[5], 'text')) for i, r in enumerate(self.app.settings_rows)
                if c.itemcget(f'settings:row{i}', 'state') != 'hidden']

    def said(self):
        return self.app.stage.itemcget(self.app.settings_said, 'text')

    def shown(self):
        return [p.cget('text') for p in self.app.plates_made
                if p.shown and p not in self.app.settings_tabs and 'scr:settings' in self.app.stage.gettags(p.image)]

    def place(self, i, side):
        """A point of row i on its cell's left arrow (-1), middle (0) or right arrow (1), or on its name (None)."""
        g, (dx, dy) = self.gui, self.app.view
        x = g.CELL_X - 200 if side is None else g.CELL_X + {-1: 10, 0: g.CELL_W // 2, 1: g.CELL_W - 10}[side]
        return SimpleNamespace(x=x + dx, y=g.MODS_TOP + i * g.STEP_PITCH + 20 + dy, x_root=x, y_root=i, delta=0)

    def test_what_it_shows(self):
        app, cat = self.app, self.app.cat
        self.assertEqual(self.rows()[:2], [('Picture height', '1440p'), ('Picture shape', '16:9')])
        self.assertEqual(app.stage.itemcget(app.settings_default, 'text'), 'Default: 1440p')
        self.assertEqual(app.stage.itemcget(app.settings_line, 'text'), 'game_res = 1440')
        self.assertEqual(app.stage.itemcget(app.settings_help, 'text'), cat('set.game_res_help'))
        self.assertEqual(self.shown(), [cat('ui.settings_low_end'), cat('ui.settings_reset'), cat('ui.settings_reset_all'),
                                        cat('ui.settings_file'), cat('ui.oot_play'), cat('ui.back')])
        self.assertFalse(app.settings_reset.enabled)   # at its default
        app.settings_to('screen')
        self.assertEqual(self.rows()[0], ('Fullscreen', 'On'))
        self.assertTrue(app.settings_reset.enabled)
        app.settings_to('upscale')
        self.assertEqual(len(self.rows()), 6)
        app.panel_escape(None)
        self.assertNotEqual(app.screen, 'settings')

    def test_keys(self):
        app = self.app
        app.arrow(1, False)   # Right: the next value, in the file at once
        self.assertEqual((self.file(), self.rows()[0][1]), ({'fullscreen': '1', 'game_res': '1800'}, '1800p'))
        for _ in range(9):
            app.arrow(1, False)
        self.assertEqual(self.file()['game_res'], 'window')   # the end stops it
        app.press_cursor()    # Enter goes round
        self.assertEqual(self.file()['game_res'], '720')
        app.arrow(1, True)    # Down
        self.assertEqual(app.chosen_setting(), 'game_aspect')
        app.arrow(-1, True)
        app.arrow(-1, True)   # Up from the first row: the section's plate
        self.assertEqual(app.cursor_on.page, 'picture')
        app.arrow(1, False)
        self.assertEqual((app.settings_page, app.cursor_on.page), ('upscale', 'upscale'))
        app.arrow(1, True)    # into its rows
        self.assertEqual((app.settings_at, app.cursor_keys), (0, False))
        for _ in range(6):
            app.arrow(1, True)
        self.assertIs(app.cursor_on, app.settings_low)   # Down from the last row: the plates
        app.arrow(1, False)
        self.assertIs(app.cursor_on, app.settings_reset_all)   # (this row is at its default: nothing to reset)
        app.arrow(-1, True)
        self.assertEqual(app.chosen_setting(), 'framegen_mult')
        app.step_section(1)
        self.assertEqual(app.settings_page, 'screen')
        self.assertEqual(self.file(), {'fullscreen': '1', 'game_res': '720'})   # walking changed nothing

    def test_pointer(self):
        app = self.app
        app.point_setting(2, self.place(2, None))
        self.assertEqual(app.chosen_setting(), 'hud_edges')
        app.click_setting(2, self.gui.CELL_X - 200)   # on the name: chosen, not changed
        self.assertEqual(self.file(), {'fullscreen': '1'})
        app.click_setting(2, self.gui.CELL_X + self.gui.CELL_W // 2)
        self.assertEqual(self.file()['hud_edges'], '0')
        app.click_setting(2, self.gui.CELL_X + 10)   # the list starts here
        self.assertEqual(self.file()['hud_edges'], '0')
        app.click_setting(2, self.gui.CELL_X + self.gui.CELL_W - 10)
        self.assertEqual(self.file()['hud_edges'], '1')
        # the wheel: over a cell its value, in parts of a notch too; elsewhere the rows
        turn = self.place(0, 0)
        for turn.delta in (60, 60):
            app.wheel_setting(turn)
        self.assertEqual((app.settings_at, self.file()['game_res']), (0, '1800'))
        turn = self.place(0, None)
        turn.delta = -120
        app.wheel_setting(turn)
        self.assertEqual((app.settings_at, self.file()['game_res']), (1, '1800'))
        # a pointer that has not moved leaves the row to the keys
        spot = self.place(4, 0)
        app.point_setting(4, spot)
        app.arrow(1, True)
        app.point_setting(4, spot)
        self.assertEqual(app.settings_at, 5)

    def test_events_of_the_window(self):
        """The same through the canvas's own events, in the smallest window and in a larger one, whose layout stands in
        its middle: each page binds the wheel, and one that bound it alone took it from the others."""
        c = self.app.stage
        for size, shift in ((f'{self.gui.STAGE_W}x{self.gui.STAGE_H}', (0, 0)), ('1600x900', (240, 100))):
            self.root.geometry(size)
            self.root.update()
            self.assertEqual(self.app.view, shift)
            settings.write(self.dest, {'game_res': '1440'})
            self.app.settings_to('picture')
            turn = self.place(0, 0)
            c.event_generate('<MouseWheel>', x=turn.x, y=turn.y, delta=120)
            self.root.update()
            self.assertEqual(self.file()['game_res'], '1800', size)
            right = self.place(0, 1)
            c.event_generate('<Motion>', x=right.x, y=right.y)
            self.root.update()
            for name in ('<Button-1>', '<ButtonRelease-1>'):
                c.event_generate(name, x=right.x, y=right.y)
            self.root.update()
            self.assertEqual(self.file()['game_res'], '2160', size)
            turn = self.place(3, None)
            c.event_generate('<MouseWheel>', x=turn.x, y=turn.y, delta=-120)
            self.root.update()
            self.assertEqual((self.app.settings_at, self.file()['game_res']), (1, '2160'), size)

    def test_the_file_changed_meanwhile(self):
        app = self.app
        with open(self.dest / 'rekarina.ini', 'ab') as f:   # the running game saved its own
            f.write(b'volume = 30\r\ngame_res = 720\r\n')
        app.arrow(1, False)   # a step from what the file says now, and the rest of it stays
        self.assertEqual(self.file(), {'fullscreen': '1', 'volume': '30', 'game_res': '800'})

    def test_reset(self):
        app, cat = self.app, self.app.cat
        app.arrow(1, False)
        app.reset_setting()
        self.assertEqual(self.file(), {'fullscreen': '1'})
        app.ask_reset_settings()
        self.assertEqual(self.said(), cat('ui.settings_reset_ask'))
        self.assertIn(cat('ui.settings_reset_yes'), self.shown())
        app.panel_escape(None)   # Esc drops the question, the page stays
        self.assertEqual((app.screen, self.said()), ('settings', ''))
        self.assertIn(cat('ui.settings_reset_all'), self.shown())
        self.assertEqual(self.file(), {'fullscreen': '1'})
        app.ask_reset_settings()
        app.reset_settings()
        self.assertEqual((self.file(), self.said()), ({}, cat('ui.settings_reset_done')))

    def test_low_end(self):
        app, cat = self.app, self.app.cat
        app.low_end_pressed()
        self.assertEqual(self.rows()[0][1], '720p')
        self.assertEqual(self.said(), cat('ui.settings_low_end_is_on'))
        self.assertIn(cat('ui.settings_low_end_off'), self.shown())
        app.low_end_pressed()
        self.assertEqual((self.file(), self.said()), ({'fullscreen': '1'}, cat('ui.settings_low_end_undone')))
        app.forced_settings = (self.dest, replace(AMD, profile='deck'))   # a Steam Deck has it by itself
        app.open_settings()
        self.assertNotIn(cat('ui.settings_low_end'), self.shown())

    def test_a_message_pasted(self):
        app, cat = self.app, self.app.cat
        app.game_exe().touch()
        self.root.clipboard_get = lambda: 'thanks! Please add `replay_threads = 3` and\nasync_capture = 1'   # not the desktop's own
        app.paste_test()
        self.assertEqual(app.screen, 'settings')
        self.assertEqual(self.file(), {'fullscreen': '1', 'replay_threads': '3', 'async_capture': '1'})
        self.assertEqual(self.said(), cat('ui.settings_test_on', lines='replay_threads = 3, async_capture = 1'))
        self.assertIn(cat('ui.settings_test_end'), self.shown())
        self.assertNotIn(cat('ui.settings_low_end'), self.shown())
        app.end_test()
        self.assertEqual((self.file(), self.said()), ({'fullscreen': '1'}, cat('ui.settings_low_end_undone')))
        self.assertIn(cat('ui.settings_low_end'), self.shown())
        settings.ini_file(self.dest).write_bytes(b'[display]\nfullscreen = 1\ntex_rel = 0\n')   # typed in by hand
        app.open_settings()
        self.assertEqual(self.said(), cat('ui.settings_test_on', lines='tex_rel = 0'))
        app.end_test()
        self.assertEqual(self.file(), {'fullscreen': '1'})
        self.root.clipboard_get = lambda: 'hello'
        app.paste_test()
        self.assertEqual((self.file(), self.said()), ({'fullscreen': '1'}, cat('ui.settings_test_none')))

    def test_what_it_says(self):
        app, cat = self.app, self.app.cat
        app.settings_running = True
        app.refresh_settings()
        self.assertEqual((self.said(), app.settings_play.enabled), (cat('ui.settings_running'), False))
        app.arrow(1, False)
        self.assertEqual(self.said(), cat('ui.settings_running'))
        (self.dest / 'rekarina.ini').unlink()
        (self.dest / 'rekarina.ini').mkdir()   # cannot be written
        app.arrow(1, False)
        self.assertTrue(self.said().startswith(cat('ui.settings_failed', detail='')))
        self.assertEqual(self.rows()[0][0], 'Picture height')

    def test_nothing_is_cut_off_in_any_language(self):
        """Every label, reason, value, explanation and plate has its room in every language, on a computer that offers
        every value."""
        app, g = self.app, self.gui
        c = app.stage
        every = replace(PC, gpus=(components.Gpu('NVIDIA GeForce RTX 5090', 'nvidia', 32 << 30),), screen=(7680, 4320))
        room = g.CELL_W - 2 * g.ARROW_W + 12
        for lang in UI_LANGUAGES:
            app.pick_ui_language(lang)
            cat, text, small, body = app.cat, app.fonts['RekText'], app.fonts['RekSmall'], app.fonts['RekBody']
            width = lambda font, ident: font.measure(app.setting_name(ident))   # noqa: E731
            for s in settings.SETTINGS.values():   # (a graphics card's name is cut where it is longer: draw_setting)
                for _v, name in () if s.key == 'gpu_name' else settings.Values({}, every).row(s.key).values:
                    self.assertLessEqual(width(text, name), room, f'{lang}: {s.key}: {app.setting_name(name)}')
            for label, reasons in (('set.dlaa', ('on_for_fg',)), ('set.taa', ('needs_dlaa', 'needs_fsr')),
                                   ('set.dlss', ('needs_dlaa',)), ('set.dlss_fsr', ('needs_fsr',)),
                                   ('set.edge_aa', ('edge_base_only',)), ('set.framegen_mult', ('mult_dlss_only',)),
                                   *((s.label, ('by_env',)) for s in settings.SETTINGS.values())):
                for reason in reasons:
                    self.assertLessEqual(width(small, 'set.' + reason), 330, f'{lang}: {reason}')
                    self.assertLessEqual(width(body, label) + width(small, 'set.' + reason) + 16, 722 - 54 - 20, f'{lang}: {label}')
            tall = lambda item, ident: (c.itemconfigure(item, text=cat(ident)), c.bbox(item))[1]   # noqa: E731
            said = max((b[3] - b[1] for b in (tall(app.settings_said, 'ui.settings_' + i) for i in
                                              ('running', 'reset_ask', 'low_end_is_on', 'low_end_undone', 'reset_done'))))
            for s in settings.SETTINGS.values():
                self.assertLessEqual(tall(app.settings_help, s.help)[3] + 4 + said, g.STAGE_H - 58 - 4, f'{lang}: {s.key}')
            for press in (app.low_end_pressed, app.low_end_pressed, app.ask_reset_settings):   # each set of plates
                press()
                plates = sorted((p.x, p.width) for p in app.plates_made if p.shown and p.y == g.STAGE_H - 58
                                and 'scr:settings' in c.gettags(p.image))
                self.assertEqual(len(plates), 5 if app.settings_asked else 6)
                for (x, width_), (after, _w) in zip(plates, plates[1:]):
                    self.assertLessEqual(x + width_ + 6, after, lang)
            title = c.bbox(next(i for i in c.find_withtag('scr:settings') if c.itemcget(i, 'text') == cat('ui.settings_title')))
            self.assertGreaterEqual(app.settings_tabs[0].x, title[2] + 16, lang)
            self.assertLessEqual(app.nav[-1].x + app.nav[-1].width, app.lang_plate.x - 8, lang)


if __name__ == '__main__':
    unittest.main()
