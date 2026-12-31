"""Every typed settings read (cfg_bool, cfg_int, cfg_double, cfg_value, ...) of a literal name needs a row in the settings
table (runtime/cfg.c metas[]) for its default, unless the same line first asks whether a value is set (cfg_get,
cfg_from_env, cfg_is_set of the same name). Without one the read used to stop the game: REKARINA_NOTE_WAIT_LOG read
through cfg_bool stopped 2.0.10-rc.16 and rc.17 at the instrument's first note wait. Now such a read gives "0" and logs
it, and this test finds them before a build.

And every setting with a row that the game's menu names (runtime/ui/*.cpp) is described in rekarina.ini.example, the list
the README sends players to: 25 were not on 2026-12-22, among them the picture's height and the upscaler.

And every value RecompLauncher's settings screen writes (recomplauncher.json, settings) is one the table's row takes.

usage: python tests/cfg_rows_test.py   (exit 1 and what is missing)
"""
import json
import pathlib
import re
import sys

RT = pathlib.Path(__file__).resolve().parent.parent / 'runtime'
TYPED = re.compile(r'\b(cfg_bool|cfg_int|cfg_double|cfg_value|cfg_int_range|cfg_uint|cfg_num)\s*\(\s*"([A-Za-z0-9_]+)"')


def table_rows():
    cfg = (RT / 'cfg.c').read_text(encoding='utf-8', errors='replace')
    i = cfg.index('static const CfgMeta metas[] = {')
    j = cfg.index('\n};', i)
    return set(re.findall(r'\{\s*"([A-Z0-9_]+)"\s*,', cfg[i:j]))


def bare(name):
    for pre in ('REKARINA_', 'TOTK_'):
        if name.startswith(pre):
            return name[len(pre):]
    return name


NOT_DESCRIBED = {'AMIIBO_LAST',   # what the amiibo page writes for itself
                 'FOV_HERE',      # lives while the game runs (cfg.c session_only); fov_areas keeps it
                 'LOD_GUARD'}     # TotK's alone, on its Advanced tab


def missing_in_example(rows):
    menu = ''.join(p.read_text(encoding='utf-8', errors='replace') for p in sorted((RT / 'ui').glob('*.cpp')))
    named = set(re.findall(r'"REKARINA_([A-Z0-9_]+)"', menu)) & rows
    example = (RT.parent / 'rekarina.ini.example').read_text(encoding='utf-8')
    described = {k.upper() for k in re.findall(r'^# ([a-z][a-z0-9_]*) =', example, re.M)}
    return sorted(named - described - NOT_DESCRIBED)


def launcher_values(cfg):
    """What recomplauncher.json writes that the settings table does not take: a key without a row, or a value that is
    not among the row's choices ("a|b|c"; a row without choices takes anything)."""
    first = {}   # the first row of a key is this game's (GAME_OOT), a second one the other game's
    for k, choices in re.findall(r'\{\s*"([A-Z0-9_]+)"\s*,\s*"[^"]*"\s*,\s*(?:"([^"]*)"|NULL)', cfg):
        first.setdefault(k, choices)
    bad = []
    for row in json.loads((RT.parent / 'recomplauncher.json').read_text(encoding='utf-8'))['settings']:
        for values in [c['set'] for c in row.get('choices', [])] + [row.get('defaults', {})]:
            for k, v in values.items():
                choices = first.get(k.upper())
                if choices is None:
                    bad.append('%s has no row' % k)
                elif '|' in choices and v not in choices.split('|'):
                    bad.append('%s = %s is not one of %s' % (k, v, choices))
    return sorted(set(bad))


def main():
    rows = table_rows()
    bad = []
    files = sorted(list(RT.glob('*.c')) + list(RT.glob('*.cpp')) + list(RT.glob('*.h')))
    for p in files:
        for n, line in enumerate(p.read_text(encoding='utf-8', errors='replace').splitlines(), 1):
            for fn, name in TYPED.findall(line):
                if bare(name) in rows:
                    continue
                guard = re.compile(r'\b(cfg_get|cfg_from_env|cfg_is_set)\s*\(\s*"%s"' % re.escape(name))
                if guard.search(line):
                    continue
                bad.append('%s:%d %s("%s") has no row in the settings table' % (p.name, n, fn, name))
    for b in bad:
        print(b)
    print('typed settings reads without a row: %d (%d rows in the table)' % (len(bad), len(rows)))
    missing = missing_in_example(rows)
    for k in missing:
        print('the menu has REKARINA_%s, rekarina.ini.example does not describe it' % k)
    print('settings of the menu the example file lacks: %d' % len(missing))
    cfg = (RT / 'cfg.c').read_text(encoding='utf-8', errors='replace')
    i = cfg.index('static const CfgMeta metas[] = {')
    wrong = launcher_values(cfg[i:cfg.index('\n};', i)])
    for k in wrong:
        print('recomplauncher.json: %s' % k)
    print("values RecompLauncher's screen writes that the game does not take: %d" % len(wrong))
    return 1 if bad or missing or wrong else 0


if __name__ == '__main__':
    sys.exit(main())
