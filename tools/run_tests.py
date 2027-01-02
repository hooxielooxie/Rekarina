#!/usr/bin/env python3
"""Every Python test that runs without a game's files: the launcher's, the setup's and the build tools', several files at once.

    python tools/run_tests.py [--jobs N] [--list] [NAME ...]

Python 3.14 (the version the releases carry; zstd of the standard library) with tools/requirements-tests.txt. NAME: a test
file's name or a part of it. A test that needs something this machine lacks skips itself. Each file runs in a process of its own
with settings folders of its own, so the tests never see or touch an installed launcher's. Not run here: installer_gui_test and
installer_e2e (an installed game), setup_timing_test, cfg_rows_test and worktree_test (scripts of their own).
"""
import argparse
import ast
import os
import re
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LEFT_OUT = {'installer_gui_test', 'setup_timing_test', 'cfg_rows_test', 'worktree_test'}
SLOW_FIRST = ('launcher_test', 'uninstall_test', 'settings_test', 'installer_test')   # one of them started last would run alone
SPLIT = {'launcher_test'}   # its classes in processes of their own: it takes as long as all others together
RUN = "import sys, unittest; sys.path[:0] = ['.', 'tests', 'tools']; unittest.main(module={!r}, argv={!r})"


def test_files():
    files = [p for d in ('installer', 'tests') for p in sorted((ROOT / d).glob('*_test.py')) if p.stem not in LEFT_OUT]
    return sorted(files, key=lambda p: SLOW_FIRST.index(p.stem) if p.stem in SLOW_FIRST else len(SLOW_FIRST))


def parts(path):
    """[(name, the classes of it to run)] of a file: all in one, or one each for the files of SPLIT."""
    if path.stem in SPLIT:
        names = [c.name for c in ast.parse(path.read_bytes()).body if isinstance(c, ast.ClassDef) and
                 any(isinstance(f, ast.FunctionDef) and f.name.startswith('test') for f in c.body)]
        if len(names) > 1:
            return [(f'{path.stem}.{n}', [n]) for n in names]
    return [(path.stem, [])]


def run(path, name, classes, timeout):
    module = f'installer.{path.stem}' if path.parent.name == 'installer' else path.stem
    t0 = time.monotonic()
    # the temp folder by its long name: GitHub's Windows machines give C:/Users/RUNNER~1, and paths are compared as text
    temp = os.path.realpath(tempfile.gettempdir())
    with tempfile.TemporaryDirectory(prefix='rk-test-', dir=temp, ignore_cleanup_errors=True) as home:
        env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONDONTWRITEBYTECODE='1', APPDATA=home, XDG_CONFIG_HOME=home,
                   TEMP=temp, TMP=temp, TMPDIR=temp)
        try:
            r = subprocess.run([sys.executable, '-c', RUN.format(module, ['x', *classes])], cwd=ROOT, env=env, capture_output=True, text=True,
                               encoding='utf-8', errors='replace', timeout=timeout, stdin=subprocess.DEVNULL)
            code, out = r.returncode, r.stdout + r.stderr
        except subprocess.TimeoutExpired as e:
            code, out = -1, f'{(e.stderr or b"").decode("utf-8", "replace") if isinstance(e.stderr, bytes) else e.stderr or ""}\nstopped after {timeout} s'
    return path, name, code, out, time.monotonic() - t0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('names', nargs='*')
    ap.add_argument('--jobs', type=int, default=min(6, os.cpu_count() or 4))
    ap.add_argument('--timeout', type=int, default=600, help='seconds a file may take')
    ap.add_argument('--list', action='store_true')
    args = ap.parse_args()
    if sys.version_info < (3, 14):
        print(f'run_tests: Python {sys.version.split()[0]}: some tests need 3.14, the version the releases carry')
    files = [p for p in test_files() if not args.names or any(n in p.stem for n in args.names)]
    jobs = [(p, name, classes) for p in files for name, classes in parts(p)]
    if args.list:
        print('\n'.join(p.relative_to(ROOT).as_posix() for p in files))
        return 0
    if not files:
        sys.exit('run_tests: no test file of that name')
    bad, tests, split = [], 0, dict.fromkeys(SPLIT, 0)
    with ThreadPoolExecutor(max(1, args.jobs)) as pool:
        for job in as_completed([pool.submit(run, *j, args.timeout) for j in jobs]):
            path, name, code, out, took = job.result()
            ran = re.search(r'^Ran (\d+) tests? in', out, re.M)
            tests += int(ran[1]) if ran else 0
            if path.stem in split:
                split[path.stem] += int(ran[1]) if ran else 0
            last = next((ln for ln in reversed(out.splitlines()) if ln.startswith(('OK', 'FAILED', 'NO TESTS RAN'))), 'no result')
            ok = (code == 0 or last.startswith('NO TESTS RAN')) and ran is not None
            print(f'{"ok  " if ok else "FAIL"} {name}: {ran[1] if ran else 0} tests, {last}, {took:.1f} s', flush=True)
            if not ok:
                bad.append(name)
                print('\n'.join('    ' + ln for ln in out.strip().splitlines()[-60:]))
                if os.environ.get('GITHUB_ACTIONS') == 'true':
                    print(f'::error file={path.relative_to(ROOT).as_posix()}::{name}: {last}')
    for p in files:   # a class the splitting overlooked would otherwise never be missed
        want = len(re.findall(r'^    def test', p.read_text(encoding='utf-8'), re.M))
        if p.stem in split and split[p.stem] != want:
            print(f'FAIL {p.stem}: {split[p.stem]} tests ran of the {want} in the file')
            bad.append(p.stem)
    print(f'run_tests: {len(jobs) - len(bad)} of {len(jobs)} parts of {len(files)} files passed, {tests} tests')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
