"""Every instruction word of a module lifted by recomp/lifter.py (simd='c') and by rekarina-lift, compared line for line.

    python recomp-rs/check_words.py --exefs <exefs> --module main --exe <rekarina-lift.exe> --out <folder>

Writes <out>/<module>.words (the text section's words, for the Rust side), <out>/<module>.py.txt and .rs.txt (one line
a word: address, word, then the Insn's kind, code, target and condition, or UNSUPPORTED and the message), and says how
many lines differ, with the first ones. Both sides lift every word of the text, data and padding alike, so the check
covers far more encodings than the game's functions use.
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'recomp'))

import layout  # noqa: E402
from lifter import Unsupported  # noqa: E402
from module import Module  # noqa: E402


def esc(s):
    return s.replace('\\', '\\\\').replace('\n', '\\n').replace('\t', '\\t')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--exefs', type=Path, required=True)
    ap.add_argument('--module', default='main')
    ap.add_argument('--exe', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--limit', type=int, default=0, help='the first N words only')
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    base = {n: b for n, b, _ in layout.layout(a.exefs)}[a.module]
    mod = Module(a.module, a.exefs / a.module, base, 'c')
    words = mod.words if not a.limit else mod.words[:a.limit]
    (a.out / f'{a.module}.words').write_bytes(words.astype('<u4').tobytes())
    lo = mod.lo
    lines = []
    for i, w in enumerate(words.tolist()):
        pc = lo + 4 * i
        try:
            ins = mod.lifter.lift(w, pc)
            t = ins.target
            target = '' if t is None else (f'{t:x}' if isinstance(t, int) else t)
            line = f'{ins.kind}\t{esc(ins.code or "")}\t{target}\t{esc(ins.cond or "")}'
        except Unsupported as e:
            line = f'UNSUPPORTED\t{esc(str(e))}'
        except Exception as e:  # noqa: BLE001 (a Python error the Rust side cannot copy: listed as such)
            line = f'ERROR\t{type(e).__name__}'
        lines.append(f'{pc:x}\t{w:08x}\t{line}\n')
    (a.out / f'{a.module}.py.txt').write_text(''.join(lines), encoding='utf-8', newline='\n')
    r = subprocess.run([str(a.exe), 'lift-words', str(a.out / f'{a.module}.words'), f'{lo:x}',
                        str(a.out / f'{a.module}.rs.txt')], capture_output=True, text=True)
    if r.returncode:
        sys.exit(f'rekarina-lift failed: {r.stderr.strip()}')
    rs = (a.out / f'{a.module}.rs.txt').read_text(encoding='utf-8').splitlines(True)
    diff = [(p, q) for p, q in zip(lines, rs) if p != q]
    print(f'{a.module}: {len(lines)} words, {len(rs)} lines from Rust, {len(diff)} differ')
    for p, q in diff[:12]:
        print('  py:', p.rstrip()[:300])
        print('  rs:', q.rstrip()[:300])
    sys.exit(1 if diff or len(rs) != len(lines) else 0)


if __name__ == '__main__':
    main()
