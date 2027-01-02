#!/usr/bin/env python3
"""Does the runtime compile, for Linux and for Windows? Every source file of it through clang without making an object, so a
change that breaks the other system's build shows in half a minute, without a game's files and without the lifted code.

    python tools/check_compile.py [--target linux|windows] [--clang PATH] [--include DIR ...] [--headers] [FILE ...]

--headers fetches the Vulkan headers and the memory allocator the releases pin (tools/make_release_linux.py) into
toolchain/check-headers; the other libraries' headers (SDL3, Opus, libvpx, zstd, dav1d) are the system's or an --include folder's.
--target windows off Windows needs the mingw-w64 headers; the system's headers of those five libraries are then copied out, as
/usr/include itself belongs to the other system. FILE: these files alone, as paths or names; without any, all of them.

The layout and the patch list the lifter writes come from a game, so stand-ins with made-up numbers take their place here.
On GitHub Actions an error is also written as an annotation on its line.
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tarfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tools'))
import build_game  # noqa: E402

HEADERS = ROOT / 'toolchain' / 'check-headers'
STAND_INS = ROOT / 'build' / 'check-compile'
SYSTEM = ('SDL3', 'opus', 'vpx', 'dav1d', 'zstd.h', 'zstd_errors.h')   # under the system's include folder
TRIPLE = {'linux': 'x86_64-linux-gnu', 'windows': 'x86_64-w64-windows-gnu'}
LAYOUT = '''#pragma once
#define MOD_MAIN_BASE 0x7000000000ull
#define MOD_MAIN_SIZE 0x1000000ull
#define MOD_SUBSDK0_BASE 0x7002000000ull
#define MOD_SUBSDK0_SIZE 0x10000ull
#define MOD_SDK_BASE 0x7003000000ull
#define MOD_SDK_SIZE 0x100000ull
#define MOD_COUNT 3
#define MOD_LIST(X) X(main, MAIN) X(subsdk0, SUBSDK0) X(sdk, SDK)
#define RT_GEN_WMARKS 1
'''
PATCHES = '''#pragma once
#define RT_PATCH_COUNT 1
#define RT_PATCH_PAGE 0x7004000000ull
#define RT_PATCH_SETS(X) X(0, none, "REKARINA_NONE", 0)
'''
ROMFS = '''#pragma once
#define ROMFS_MISSING 1
#define ROMFS_IMAGE_SIZE 0ull
#define ROMFS_IMAGE_SHA256 ""
#define ROMFS_INDEX_SHA256 ""
#define ROMFS_FILE_COUNT 0ull
'''
MESSAGE = re.compile(r'^(.+?):(\d+):(\d+): (fatal error|error|warning): (.*)$')


def pinned_headers():
    """toolchain/check-headers/include: vulkan, vk_video and vma, of the releases' pins. Made once."""
    import make_release as mr
    import make_release_linux as mrl
    out = HEADERS / 'include'
    stamp = HEADERS / 'pins.txt'
    want = mrl.PINS['vulkan-headers-src'][1] + ' ' + mrl.PINS['vma-header'][1]
    if stamp.is_file() and stamp.read_text(encoding='utf-8') == want:
        return out
    shutil.rmtree(HEADERS, ignore_errors=True)
    mr.PINS.update({k: mrl.PINS[k] for k in ('vulkan-headers-src', 'vma-header')})
    with tarfile.open(mr.fetch('vulkan-headers-src')) as t:
        for m in t.getmembers():
            parts = Path(m.name).parts
            if m.isfile() and len(parts) > 3 and parts[1] == 'include' and parts[2] in ('vulkan', 'vk_video') and '..' not in parts:
                p = out.joinpath(*parts[2:])
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(t.extractfile(m).read())
    (out / 'vma').mkdir(parents=True, exist_ok=True)
    shutil.copy2(mr.fetch('vma-header'), out / 'vma' / 'vk_mem_alloc.h')
    stamp.write_text(want, encoding='utf-8')
    return out


def system_headers(base=Path('/usr/include')):
    """A folder with the system's headers of the five libraries alone, for a target that is not this system."""
    out = HEADERS / 'system'
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    for name in SYSTEM:
        src = next((p for p in (base / name, base / TRIPLE['linux'] / name) if p.exists()), None)
        if src is None:
            sys.exit(f'check_compile: no {name} in {base}: install its development package, or name a folder with --include')
        shutil.copytree(src, out / name) if src.is_dir() else shutil.copy2(src, out / name)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('files', nargs='*')
    ap.add_argument('--target', choices=sorted(TRIPLE), default='windows' if os.name == 'nt' else 'linux')
    ap.add_argument('--clang', default=os.environ.get('CLANG', 'clang'))
    ap.add_argument('--include', action='append', default=[], metavar='DIR')
    ap.add_argument('--headers', action='store_true', help='fetch the pinned Vulkan headers and memory allocator')
    ap.add_argument('--flag', action='append', default=[], help='one more flag for clang')
    ap.add_argument('--jobs', type=int, default=os.cpu_count() or 4)
    args = ap.parse_args()

    build_game.WIN = args.target == 'windows'   # which system's files (build_game.other_os)
    sources = [p for p in build_game.runtime_sources() if p.suffix in ('.c', '.cpp')]
    if args.files:
        names = {Path(f).as_posix() for f in args.files}
        sources = [p for p in sources if p.name in names or p.relative_to(ROOT).as_posix() in names]
        if not sources:
            print('check_compile: none of these files is part of this system\'s runtime')
            return 0
    STAND_INS.mkdir(parents=True, exist_ok=True)
    for name, text in (('layout.h', LAYOUT), ('patches.h', PATCHES), ('romfs_config.h', ROMFS)):
        (STAND_INS / name).write_text(text, encoding='utf-8')
    build_game.write_version_header(STAND_INS)
    inc = [ROOT / 'runtime', STAND_INS, *map(Path, args.include)]
    if args.headers:
        pinned = pinned_headers()
        inc += [pinned, pinned / 'vma']
    if args.target == 'windows' and os.name != 'nt' and not args.include:
        inc.append(system_headers())
    inc.append(ROOT / 'runtime' / 'third_party' / 'imgui')
    flags = ['-fsyntax-only', f'--target={TRIPLE[args.target]}', '-O1', '-Wall', '-fno-strict-aliasing', '-march=x86-64-v3',
             '-DRT_CPU_LEVEL=3', '-DGAME_NS2', '-DGAME_OOT', '-fno-caret-diagnostics', '-fno-color-diagnostics',
             # (_UCRT: the C library the releases link; Ubuntu's mingw-w64 takes the older one by itself)
             *(['-D_WIN32_WINNT=0x0A00'] if args.target == 'windows' else []),
             *(['-D_UCRT'] if args.target == 'windows' and os.name != 'nt' else []), *args.flag]
    for d in inc:
        flags += ['-I', str(d)]

    def one(src):
        r = subprocess.run([args.clang, *flags, str(src)], capture_output=True, text=True, errors='replace')
        return src, r.returncode, r.stdout + r.stderr

    bad, warned = [], 0
    with ThreadPoolExecutor(max(1, args.jobs)) as pool:
        # the largest first: one of them left for the end would run alone
        for src, code, text in pool.map(one, sorted(sources, key=lambda p: -p.stat().st_size)):
            warned += text.count(': warning: ')
            if not code:
                continue
            bad.append(src)
            print(f'FAIL {src.relative_to(ROOT).as_posix()}')
            shown = 0
            for line in text.splitlines():
                m = MESSAGE.match(line)
                if m and 'error' in m[4] and shown < 20:
                    shown += 1
                    path = Path(m[1])
                    rel = path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix()
                    print(f'  {rel}:{m[2]}: {m[5]}')
                    if os.environ.get('GITHUB_ACTIONS') == 'true' and path.is_relative_to(ROOT):
                        print(f'::error file={rel},line={m[2]},title={args.target}::{m[5]}')
            if not shown:
                print('  ' + text.strip()[:2000])
    print(f'check_compile: {args.target}: {len(sources) - len(bad)} of {len(sources)} files compile, {warned} warnings')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
