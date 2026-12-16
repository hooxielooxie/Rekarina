"""The functions an execution profile saw run, for recomp/gen.py --run-list.

    python tools/run_list.py <pgo.profdata> <out.txt.gz> [--profdata <llvm-profdata>]

A lifted function (f_<address>) counts as run when its counters in the profile add up to at least --min-count (1000 by
default). In the 2.0.10 release's profile the functions below 1000 hold 76 % of the generated C and 0.003 % of the
counted executions: one of them, 620 KB of C run four times in the training, took seven minutes at -O2 alone and set
the whole compile's length on a 16-thread PC. The list is one
hex address a line, sorted, gzipped: gen.py puts these functions into the usual chunks and the others into cold chunks
of their own, which tools/build_game.py compiles at a cheaper level (REKARINA_COLD_CHUNKS). The release ships the list
beside the profile it came from (tools/data/run-oot-v111.txt.gz), and a new profile needs a new list: a function that a
new training saw run but the list leaves out compiles at the cold level.
"""
import argparse
import gzip
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def run_functions(text_path, min_count=1):
    """{address} of the lifted functions whose counters add up to min_count or more in an llvm-profdata text dump."""
    run, seen = set(), 0
    lines = Path(text_path).read_text(encoding='utf-8', errors='replace').split('\n')
    i, n = 0, len(lines)
    while i < n:
        name = lines[i]
        if name.startswith('f_') and i + 6 <= n and lines[i + 1].startswith('# Func Hash'):
            count = int(lines[i + 4])
            seen += 1
            if sum(int(v) for v in lines[i + 6:i + 6 + count] if v.strip()) >= min_count:
                run.add(int(name[2:], 16))
            i += 6 + count
        else:
            i += 1
    return run, seen


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('profile', type=Path)
    ap.add_argument('out', type=Path)
    ap.add_argument('--profdata', type=Path, help='llvm-profdata (default: the newest under toolchain/llvm-mingw-*)')
    ap.add_argument('--min-count', type=int, default=1000, help='the counts a function needs to count as run (1000)')
    a = ap.parse_args()
    tool = a.profdata
    if not tool:
        found = sorted((ROOT / 'toolchain').glob('llvm-mingw-*/llvm-mingw-*/bin/llvm-profdata*'))
        tool = found[-1] if found else Path('llvm-profdata')
    with tempfile.TemporaryDirectory() as tmp:
        text = Path(tmp) / 'profile.txt'
        p = subprocess.run([str(tool), 'merge', '-text', str(a.profile), '-o', str(text)], capture_output=True, text=True)
        if p.returncode:
            sys.exit(f'llvm-profdata merge -text failed: {(p.stdout + p.stderr).strip()[-1000:]}')
        run, seen = run_functions(text, a.min_count)
    if not run:
        sys.exit(f'{a.profile}: no lifted function with a count (is it the generated code\'s profile?)')
    body = f'# {len(run)} of {seen} lifted functions with {a.min_count} counts or more in {a.profile.name}\n' + ''.join(
        f'{x:x}\n' for x in sorted(run))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, 'wb') as raw, gzip.GzipFile(filename='', fileobj=raw, mode='wb', compresslevel=9, mtime=0) as g:
        g.write(body.encode('utf-8'))   # (no name or time in the header: the same profile gives the same bytes)
    print(f'{a.out}: {len(run)} of {seen} lifted functions seen run ({100 * len(run) / seen:.1f} %)')


if __name__ == '__main__':
    main()
