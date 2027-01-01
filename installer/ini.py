"""The settings file: set the game language and keep everything else (keys and syntax as runtime/cfg.c reads them),
and read and change any key of it (read_values, change_values, update_file at the end: the Settings page).

A new file starts from rekarina.ini.example, whose lines are all commented defaults. The language goes into `lang`
(a Switch language code, runtime/ov_system.c): an active `lang = ...` line is rewritten in place, else the commented
`# lang = ...` line of the example is activated, else the line is added to [language] (created at the end if
missing). Other lines, comments and line order stay as they are.
"""
import os
import re
import time
from pathlib import Path

# runtime/ov_system.c: the codes REKARINA_LANG offers. Each language appears once, under the code the game accepts.
LANGUAGES = ('ja', 'en-US', 'en-GB', 'fr', 'fr-CA', 'de', 'it', 'es', 'es-419', 'nl', 'pt', 'pt-BR', 'ru', 'ko',
             'zh-Hans', 'zh-Hant')
# OoT's languages: those, without Portugal's Portuguese (OoT ships Brazil's only), and Polish (its Mals/EUpl, the Switch
# 2's language code pl).
LANGUAGES_OOT = tuple(c for c in LANGUAGES if c != 'pt') + ('pl',)
# Older installer builds wrote these two codes; they are read as the canonical ones and rewritten on the next install.
ALIASES = {'zh-CN': 'zh-Hans', 'zh-TW': 'zh-Hant'}
# Their text falls back to the Switch shared fonts (runtime/ov_system.c), which the fonts step extracts from the
# firmware folder when the player gives one.
NEED_SHARED_FONTS = ('ko', 'zh-Hans', 'zh-Hant')

ACTIVE = re.compile(r'^(\s*)(?:totk_)?lang(\s*=\s*)(.*?)(\s*)$', re.IGNORECASE)
COMMENTED = re.compile(r'^\s*[#;]\s*(?:totk_)?lang\s*=.*$', re.IGNORECASE)
SECTION = re.compile(r'^\s*\[(.*)\]\s*$')


def canonical_language(lang):
    """The code LANGUAGES lists for lang: an alias of an older installer build is mapped, anything else is kept."""
    return ALIASES.get(lang, lang)


def set_language(text, lang):
    """text with `lang = <lang>` (an alias written as its canonical code); see the module docstring."""
    lang = canonical_language(lang)
    lines = text.splitlines()
    for i, line in enumerate(lines):
        m = ACTIVE.match(line)
        if m:
            lines[i] = f'{m.group(1)}lang{m.group(2)}{lang}'
            return '\n'.join(lines) + '\n'
    for i, line in enumerate(lines):
        if COMMENTED.match(line):
            lines[i] = f'lang = {lang}'
            return '\n'.join(lines) + '\n'
    for i, line in enumerate(lines):
        m = SECTION.match(line)
        if m and m.group(1).strip().lower() == 'language':
            lines.insert(i + 1, f'lang = {lang}')
            return '\n'.join(lines) + '\n'
    if lines and lines[-1].strip():
        lines.append('')
    lines += ['[language]', f'lang = {lang}']
    return '\n'.join(lines) + '\n'


def get_language(text):
    for line in text.splitlines():
        m = ACTIVE.match(line)
        if m:
            return m.group(3)
    return None


def write(dest, lang, example=None):
    """Write dest/totk.ini with lang; an existing file keeps its other lines. Returns the path."""
    path = Path(dest) / 'totk.ini'
    if path.is_file():
        text = path.read_text(encoding='utf-8-sig')
    elif example and Path(example).is_file():
        text = Path(example).read_text(encoding='utf-8')
    else:
        text = ''
    new = set_language(text, lang)
    if path.is_file() and new == text:
        return path
    tmp = path.with_name('totk.ini.tmp')
    tmp.write_text(new, encoding='utf-8', newline='\n')
    os.replace(tmp, path)
    return path


# ---- any key, as the game reads and writes it (runtime/cfg.c cfg_load, cfg_save_to) --------------------------------
# The launcher's Settings page changes single keys of a file that is the player's: every other byte stays, comments,
# unknown keys, line endings and a byte order mark included. A key keeps the spelling its line has (an old
# `totk_fullscreen` stays that); a key without a line goes under its commented example line, as the in-game menu puts it.

BOM = b'\xef\xbb\xbf'
KEY_LINE = re.compile(r'(?:rekarina_|totk_)?([a-z0-9_]+)', re.IGNORECASE | re.ASCII)


def _lines(data):
    """(byte order mark, the lines with their endings) of a settings file; what is no UTF-8 comes back as it was."""
    bom = BOM if data.startswith(BOM) else b''
    return bom, re.findall(r'[^\n]*\n|[^\n]+', data[len(bom):].decode('utf-8', 'surrogateescape'))


def _key(line, example=False):
    """The lower-case key, without a prefix, of a `key = value` line, or with `example` of a commented one; None for
    any other line."""
    line = line.strip(' \t\r\n')
    if example:
        if line[:1] not in ('#', ';'):
            return None
        line = line[1:].lstrip(' \t')
    name, eq, _value = line.partition('=')
    m = KEY_LINE.fullmatch(name.rstrip(' \t')) if eq else None
    return m.group(1).lower() if m else None


def read_values(data):
    """{key: value} of a settings file's bytes: the last line of a key wins, a key without a value is not set."""
    found = {}
    for line in _lines(data)[1]:
        key = _key(line)
        if key:
            value = line.partition('=')[2].strip(' \t\r\n')
            if len(value) >= 2 and value[0] == value[-1] == '"':
                value = value[1:-1]
            if value:
                found[key] = value
    return found


def change_values(data, changes, sections):
    """The file's bytes with `changes` made: {key: value}, None to take the key out (back to its default). `sections`
    names the section a key goes into when the file has no line of it."""
    bom, lines = _lines(data)
    eol = '\r\n' if any(line.endswith('\r\n') for line in lines) else '\n'
    for key, value in changes.items():
        at = [i for i, line in enumerate(lines) if _key(line) == key]
        if value is None:
            for i in reversed(at):
                del lines[i]
            continue
        if at:
            line = lines[at[-1]]
            end = line[len(line.rstrip('\r\n')):]
            lines[at[-1]] = f"{line.partition('=')[0].rstrip()} = {value}{end}"
            continue
        want, inside, example, tail = sections[key], False, None, None
        for i, line in enumerate(lines):
            m = SECTION.match(line.rstrip('\r\n'))
            if m:
                inside = m.group(1).strip().lower() == want
            if inside and line.strip():
                tail = i
                if _key(line, example=True) == key:
                    example = i
        if tail is None:
            if lines and not lines[-1].endswith('\n'):
                lines[-1] += eol
            if lines and lines[-1].strip():
                lines.append(eol)
            lines.append(f'[{want}]{eol}')
            tail = len(lines) - 1
        where = tail if example is None else example
        if not lines[where].endswith('\n'):
            lines[where] += eol
        lines.insert(where + 1, f'{key} = {value}{eol}')
    return bom + ''.join(lines).encode('utf-8', 'surrogateescape')


def update_file(path, changes, sections):
    """`changes` (change_values) made to the settings file as it is on disk at this moment, in one step: a running game
    writes its own changed keys into the same file, and neither may lose the other's. The file is replaced only when
    it is written whole. Returns the values it now has."""
    path = Path(os.path.realpath(path))   # a file that is a link stays one
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        data = b''
    new = change_values(data, changes, sections)
    if new != data:
        tmp = path.with_name(path.name + '.launcher.tmp')
        try:
            tmp.write_bytes(new)
            for left in range(9, -1, -1):
                try:
                    os.replace(tmp, path)
                    break
                except PermissionError:   # Windows: another program reads the file at this moment
                    if not left:
                        raise
                    time.sleep(0.03)
        finally:
            tmp.unlink(missing_ok=True)
    return read_values(new)
