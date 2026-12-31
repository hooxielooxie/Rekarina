"""Add the game to Steam as a non-Steam game: the launcher's More menu, "Add to Steam" (a player's idea, Discord
2026-12-16: so the Steam Deck's game mode and Big Picture start it).

Steam keeps its non-Steam games per account in userdata/<account>/config/shortcuts.vdf, in its binary key-value form:
a map is 0x00 <name> 0x00 ... 0x08, a string 0x01 <name> 0x00 <text> 0x00, a 32-bit number 0x02 <name> 0x00 <int32>,
a 64-bit one 0x07 <name> 0x00 <int64>; the file is one map "shortcuts" holding "0", "1", ... one map per game. The
entry is the game's exe in quotes, its folder as the start folder, an icon, and the id Steam gives a shortcut
(crc32 of exe and name, top bit set). Every other entry is written back as it was read. Steam reads the file at its
start and writes its own copy over it when it closes, so the game is only added while Steam is closed.
"""
import binascii
import os
import struct
from pathlib import Path

NAME = 'Rekarina'


# ---- the binary key-value form
def parse(data):
    """shortcuts.vdf's bytes as nested lists of (type, name, value); maps are lists. ValueError when damaged."""
    pos = 0

    def cstr():
        nonlocal pos
        end = data.index(b'\x00', pos)
        s = data[pos:end].decode('utf-8', 'surrogateescape')
        pos = end + 1
        return s

    def items():
        nonlocal pos
        out = []
        while True:
            if pos >= len(data):
                raise ValueError('the file ends inside a map')
            t = data[pos]
            pos += 1
            if t == 0x08:
                return out
            name = cstr()
            if t == 0x00:
                out.append((t, name, items()))
            elif t == 0x01:
                out.append((t, name, cstr()))
            elif t == 0x02:
                out.append((t, name, struct.unpack_from('<i', data, pos)[0]))
                pos += 4
            elif t == 0x07:
                out.append((t, name, struct.unpack_from('<q', data, pos)[0]))
                pos += 8
            else:
                raise ValueError(f'unknown type {t:#x} at {pos - 1}')

    try:
        root = items()
    except (IndexError, struct.error) as e:
        raise ValueError(str(e))
    return root


def dump(items):
    out = bytearray()
    for t, name, value in items:
        out.append(t)
        out += name.encode('utf-8', 'surrogateescape') + b'\x00'
        if t == 0x00:
            out += dump(value)
        elif t == 0x01:
            out += value.encode('utf-8', 'surrogateescape') + b'\x00'
        elif t == 0x02:
            out += struct.pack('<i', value)
        elif t == 0x07:
            out += struct.pack('<q', value)
    out.append(0x08)
    return bytes(out)


def shortcut_id(exe_quoted, name=NAME):
    """The id Steam gives a non-Steam game, as the signed 32-bit number the file keeps."""
    v = (binascii.crc32((exe_quoted + name).encode('utf-8')) & 0xffffffff) | 0x80000000
    return struct.unpack('<i', struct.pack('<I', v))[0]


def _plain(s):
    return os.path.normcase(os.path.normpath(s.strip().strip('"'))) if s else ''


def entry(exe, start, icon):
    q = f'"{exe}"'
    return [(0x02, 'appid', shortcut_id(q)), (0x01, 'AppName', NAME), (0x01, 'Exe', q), (0x01, 'StartDir', f'"{start}"'),
            (0x01, 'icon', str(icon) if icon else ''), (0x01, 'ShortcutPath', ''), (0x01, 'LaunchOptions', ''),
            (0x02, 'IsHidden', 0), (0x02, 'AllowDesktopConfig', 1), (0x02, 'AllowOverlay', 1), (0x02, 'OpenVR', 0),
            (0x02, 'Devkit', 0), (0x01, 'DevkitGameID', ''), (0x02, 'DevkitOverrideAppID', 0), (0x02, 'LastPlayTime', 0),
            (0x01, 'FlatpakAppID', ''), (0x00, 'tags', [])]


def merged(data, exe, start, icon):
    """The file's bytes with the game in it (b'' or None: a new file). Returns (bytes, added): an entry already
    there for this exe gets its start folder and icon again and keeps everything else."""
    root = parse(data) if data else [(0x00, 'shortcuts', [])]
    top = next((v for t, n, v in root if t == 0x00 and n.lower() == 'shortcuts'), None)
    if top is None:
        top = []
        root.append((0x00, 'shortcuts', top))
    for i, (t, n, game) in enumerate(top):
        if t != 0x00:
            continue
        fields = {name.lower(): (k, value) for k, (_t, name, value) in enumerate(game)}
        if 'exe' in fields and _plain(fields['exe'][1]) == _plain(str(exe)):
            for key, value in (('startdir', f'"{start}"'), ('icon', str(icon) if icon else '')):
                if key in fields:
                    k = fields[key][0]
                    game[k] = (0x01, game[k][1], value)
                else:
                    game.append((0x01, 'StartDir' if key == 'startdir' else 'icon', value))
            return dump(root), False
    used = {n for t, n, v in top}
    index = 0
    while str(index) in used:
        index += 1
    top.append((0x00, str(index), entry(exe, start, icon)))
    return dump(root), True


# ---- Steam on this PC
def steam_roots():
    """Steam's folders on this PC (Windows: the registry's SteamPath; Linux: the usual, Flatpak's included)."""
    found = []
    if os.name == 'nt':
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r'Software\Valve\Steam') as k:
                found.append(Path(winreg.QueryValueEx(k, 'SteamPath')[0]))
        except OSError:
            pass
        found.append(Path(os.environ.get('ProgramFiles(x86)', r'C:\Program Files (x86)')) / 'Steam')
    else:
        home = Path.home()
        found += [home / '.local/share/Steam', home / '.steam/steam', home / '.steam/root',
                  home / '.var/app/com.valvesoftware.Steam/.local/share/Steam']
    out, seen = [], set()
    for p in found:
        try:
            r = p.resolve()
        except OSError:
            continue
        if (r / 'userdata').is_dir() and str(r) not in seen:
            seen.add(str(r))
            out.append(r)
    return out


def accounts(root):
    """The config folders of the accounts that signed in to this Steam (userdata/<number>, not the anonymous 0)."""
    out = []
    try:
        for d in sorted((Path(root) / 'userdata').iterdir()):
            if d.is_dir() and d.name.isdigit() and d.name != '0':
                out.append(d / 'config')
    except OSError:
        pass
    return out


def steam_running():
    """Whether Steam's client runs (it would write its own list over the change when it closes)."""
    if os.name == 'nt':
        import subprocess
        try:
            out = subprocess.run(['tasklist', '/FI', 'IMAGENAME eq steam.exe', '/NH'], capture_output=True, text=True,
                                 timeout=10, creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0)).stdout
        except (OSError, subprocess.SubprocessError):
            return False
        return 'steam.exe' in out.lower()
    for p in Path('/proc').glob('[0-9]*/comm'):
        try:
            if p.read_text().strip() in ('steam', 'steamwebhelper'):
                return True
        except OSError:
            continue
    return False


def add(exe, start, icon=None, roots=None):
    """Adds the game to every account of every Steam found. Returns (added, already, accounts, errors): how many
    accounts got a new entry, how many had one, how many were found, and the messages of the files that failed."""
    added = already = 0
    errors, found = [], 0
    for root in (steam_roots() if roots is None else roots):
        for config in accounts(root):
            found += 1
            f = config / 'shortcuts.vdf'
            try:
                data = f.read_bytes() if f.is_file() else b''
                out, new = merged(data, exe, start, icon)
                config.mkdir(parents=True, exist_ok=True)
                if data:   # the account's list as it was, once, beside it
                    backup = config / 'shortcuts.vdf.before-rekarina'
                    if not backup.exists():
                        backup.write_bytes(data)
                tmp = f.with_suffix('.vdf.tmp')
                tmp.write_bytes(out)
                os.replace(tmp, f)
                added += new
                already += not new
            except (OSError, ValueError) as e:
                errors.append(f'{f}: {e}')
    return added, already, found, errors
