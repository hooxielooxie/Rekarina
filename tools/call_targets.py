#!/usr/bin/env python3
"""tools/data/calls-oot-v111.txt.gz: where the game's indirect calls nearly always go, for recomp/gen.py --call-list.

    call_targets.py OUT.gz EARLIER LATER [EARLIER LATER ...] [--share 0.6] [--calls 0.995]

EARLIER and LATER are two files of a run with REKARINA_DISPATCH_SITES=<file> (runtime/dispatch.c), taken while the game stood in one
place: the counts between them are that place's. A call whose most frequent target has the share asked for, over all the
places by the frame, is written with it; the rarest calls that together make less than 1 - calls of them are left out. Only
addresses are written, nothing of the game.
"""
import argparse
import collections
import gzip
import sys

MAIN = (0x7000000000, 0x7005000000)   # calls of the game's own code to its own functions: the others are imports (gen.py)


def load(path):
    counts, frame = collections.Counter(), 0
    with open(path, encoding='ascii') as f:
        for line in f:
            w = line.split()
            if w[0] == 'frame':
                frame = int(w[1])
            elif w[0] != 'lost':
                counts[int(w[0], 16), int(w[1], 16)] += int(w[2])
    return frame, counts


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('out')
    ap.add_argument('files', nargs='+')
    ap.add_argument('--share', type=float, default=0.6)
    ap.add_argument('--calls', type=float, default=0.995)
    a = ap.parse_args()
    if len(a.files) % 2:
        ap.error('an earlier and a later file for each place')
    site = collections.defaultdict(collections.Counter)
    for before, after in zip(a.files[::2], a.files[1::2]):
        f0, c0 = load(before)
        f1, c1 = load(after)
        for (ret, to), n in c1.items():
            n -= c0.get((ret, to), 0)
            if n > 0 and all(MAIN[0] <= x < MAIN[1] for x in (ret, to)):
                site[ret - 4][to] += n / (f1 - f0)
    total = sum(sum(t.values()) for t in site.values())
    rows, seen = [], 0.0
    for at, t in sorted(site.items(), key=lambda x: -sum(x[1].values())):
        n = sum(t.values())
        if seen >= a.calls * total:
            break
        seen += n
        to, most = t.most_common(1)[0]
        if most >= a.share * n:
            rows.append((at, to, most))
    text = '# where indirect calls nearly always go (tools/call_targets.py): the call, the function\n'
    text += ''.join(f'{at:x} {to:x}\n' for at, to, _ in sorted(rows))
    with open(a.out, 'wb') as f:
        f.write(gzip.compress(text.encode('ascii'), 9, mtime=0))
    print(f'{len(rows)} calls of {len(site)}, {sum(r[2] for r in rows) / total:.3f} of the {total:.0f} a frame over all places',
          file=sys.stderr)
    return 0


if __name__ == '__main__':
    sys.exit(main())
