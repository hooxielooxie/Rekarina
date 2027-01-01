"""Build rekarina-lift (recomp-rs: the lifter's C emission in Rust, byte for byte the Python one's) with the pinned Rust.

    python tools/build_lift_rs.py [--cache <folder>] [--toolchain <llvm folder>] [--out <file>]

On Linux the same build makes the Linux program: the pinned Rust for x86_64-unknown-linux-gnu, linked by the Linux
release's clang against its llvm/sysroot (--toolchain names that llvm/ folder, as for tools/build_renhdrum.py), so it
asks for no newer glibc than the game; --out defaults to build/oot/rekarina-lift there.

The Rust is the one tools/build_renhdrum.py pins (rustc, cargo and the standard library for x86_64-pc-windows-gnullvm
from static.rust-lang.org, each checked by its SHA-256, kept in --cache, default build/rust-cache, and downloaded only
when missing there). The crate has no dependencies, so nothing else is fetched. The release's llvm-mingw clang links it
(--toolchain, as for tools/build_game.py), with the C runtime linked in statically: it needs only Windows' own
libraries. --out defaults to build/oot/rekarina-lift.exe, where tools/make_rekarina_release.py takes it for the setup's
bin/; installer/oot.py hands it to recomp/gen.py --rust when the setup has it.
"""
import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))

import build_renhdrum  # noqa: E402

LINUX = build_renhdrum.LINUX
TRIPLE = build_renhdrum.TRIPLE
EXE = '' if LINUX else '.exe'


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--cache', type=Path, default=ROOT / 'build' / 'rust-cache')
    ap.add_argument('--toolchain', type=Path, help="llvm-mingw's folder on Windows (default: the newest under "
                                                   "toolchain/), the Linux release's llvm/ on Linux")
    ap.add_argument('--out', type=Path, default=ROOT / 'build' / 'oot' / ('rekarina-lift' + EXE))
    a = ap.parse_args()
    llvm = a.toolchain
    if not llvm:
        found = sorted((ROOT / 'toolchain').glob('llvm-mingw-*/llvm-mingw-*'))
        if not found:
            sys.exit('build_lift_rs: no llvm-mingw under toolchain/: name it with --toolchain')
        llvm = found[-1]
    clang = llvm.resolve() / 'bin' / ('clang' + EXE)
    if not clang.is_file():
        sys.exit(f'build_lift_rs: {clang} is missing')
    sysroot = llvm.resolve() / 'sysroot'
    if LINUX and not sysroot.is_dir():
        sys.exit(f'build_lift_rs: {sysroot} is missing: --toolchain names the Linux release\'s llvm/')
    rust = build_renhdrum.toolchain(a.cache.resolve())
    work = a.cache.resolve() / 'recomp-rs-target'
    home = a.cache.resolve() / 'cargo-home'
    home.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items()
           if k.upper() not in ('RUSTUP_TOOLCHAIN', 'CARGO_BUILD_TARGET', 'CARGO_ENCODED_RUSTFLAGS', 'RUSTFLAGS',
                                'CARGO_HOME', 'CARGO_TARGET_DIR')}
    env.update({
        'PATH': os.pathsep.join([str(rust), str(clang.parent), env.get('PATH', '')]),
        'RUSTC': str(rust / ('rustc' + EXE)),
        'CARGO_HOME': str(home),
        'CARGO_TARGET_DIR': str(work),
        f'CARGO_TARGET_{TRIPLE.replace("-", "_").upper()}_LINKER': str(clang),
        # x86-64-v2: the lifter runs before the game's CPU check, on any PC the setup runs on
        'RUSTFLAGS': f'--remap-path-prefix={ROOT}=rekarina -C target-cpu=x86-64-v2 ' + (
            f'-C link-arg=--target=x86_64-linux-gnu -C link-arg=--sysroot={sysroot} -C link-arg=-fuse-ld=lld '
            '-C link-arg=-Wl,--build-id=none' if LINUX else
            '-C target-feature=+crt-static -C link-arg=-Wl,--no-insert-timestamp'),
    })
    cmd = [str(rust / ('cargo' + EXE)), 'build', '--release', '--locked', '--offline', '--target', TRIPLE,
           '--manifest-path', str(ROOT / 'recomp-rs' / 'Cargo.toml')]
    print(f'build_lift_rs: cargo {" ".join(cmd[1:])}', flush=True)
    if subprocess.run(cmd, env=env).returncode:
        sys.exit('build_lift_rs: cargo build failed')
    built = work / TRIPLE / 'release' / ('rekarina-lift' + EXE)
    if not built.is_file():
        sys.exit(f'build_lift_rs: cargo made no {built}')
    a.out.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(built, a.out)
    print(f'build_lift_rs: {a.out} ({a.out.stat().st_size} bytes, sha256 {build_renhdrum.sha256(a.out)})')


if __name__ == '__main__':
    main()
