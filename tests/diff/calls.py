"""Call trees through the lifter's --slim mode (recomp-rs/src/slim.rs) against Unicorn.

func.py checks one function against stubs for its callees. What --slim changes is what crosses a call, so here the
callees are lifted too. The trees (calls.s) are written by hand, each for one way a register's value can get lost:

- a write to a part of a register the function saved, and a save narrower than the register;
- values handed over in registers the calling convention does not name;
- patched sites (recomp/patches-*.txt), run with the patch off and on: only one of the two branches has the call;
- conditional jumps out of a function, which store for their target in the taken branch only;
- an indirect call that asks for its usual target first, and calls through rt_imports.

--slim 1 and 2 run twice, the second time with every other function in a second module, as the game calls into
its system library (recomp/gen.py bind_imports): slim.rs has to see both at once.

Compared after the root's return: with --slim what the convention defines there (X0, X1, V0-V3, and the registers a
function preserves), without it X0-X7, V0-V7 and the memory too. narrow_call_w has a callee that breaks the convention;
without --slim the caller keeps its X19 in a local and does not see that, which is known and does not count.

Needs no game files. Needs Windows, and a clang that knows AArch64 with llvm-objcopy and llvm-nm beside it.
Usage: calls.py --lifter EXE [--cases K] [--seed S] [--show N] [--work DIR]
"""
import argparse
import random
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

import unicorn as uc
from unicorn import arm64_const as A

from common import ROOT, compiler

BASE, MEM, MEM_SIZE = 0x7000000000, 0x7200000000, 0x20000
STOP = BASE + 0xF000

# root: (patch set, what replaces the instruction at site_<root>)
PATCH = {
    'p_call': (3, 'bl'),      # a call of the host function
    'p_alt': (4, 'alt'),      # the instruction at alt_<root>
    'p_cave': (5, 'cave'),    # a jump to the code at cave_<root>
    'p_entry': (6, 'b'),      # a jump to the host function
    'p_loop': (7, 'bl'),
    'p_goto': (8, 'goto'),    # a jump to back_<root>
}
KNOWN = {(0, 'narrow_call_w')}
INNER = ('site_', 'back_', 'call_')    # labels that are not functions
LIKELY = {'usual_hit': 'usual_a', 'usual_miss': 'usual_a'}   # what the lifter is told of the call at call_<root>

XR = [A.UC_ARM64_REG_X0 + i for i in range(29)] + [A.UC_ARM64_REG_X29, A.UC_ARM64_REG_X30]
VR = [A.UC_ARM64_REG_Q0 + i for i in range(32)]
RECORD = 16 + 256 + 512       # struct Record below

MAIN = '''%(parts)s
#ifdef _WIN32
#include <windows.h>
#define AT(p, n) VirtualAlloc((void *)(p), n, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE)
#else
#include <sys/mman.h>
#include <unistd.h>
#define ExitProcess _exit
static void *AT(unsigned long long p, size_t n) {
    void *m = mmap((void *)p, n, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return m == (void *)p ? m : 0;
}
#endif
#include <stdio.h>
#include <string.h>

RtDispatchTable rt_dispatch_table;
int rt_dispatch_inline_on;
uint8_t rt_patch_on[64];

// host_fn of calls.s
static void host_fn(RT_CPU c) {
    c->x[0] *= 3;
    c->x[1] ^= c->x[0];
    for (int i = 8; i < 18; i++) c->x[i] = 0x80 + i;
    c->v[0] = (unsigned __int128)c->x[1] << 64 | c->x[0];
    c->v[16] = c->v[0];
}

void rt_dispatch(RT_CPU c) {
    if (c->pc == %(host)dull) host_fn(c);
    else if (c->pc == %(other)dull) f_%(other)x(c);
    else ExitProcess(9);
}

RtImport rt_imports[] = {{%(host)dull, host_fn}};

static GuestFnNA roots[] = {%(roots)s};

struct Record { unsigned long long fn, sp, x[31], patches; unsigned __int128 v[32]; };

int main(int argc, char **argv) {
    static char mem0[%(size)d];
    static struct Record r;
    static Cpu c;
    char *mem = AT(%(mem)dull, sizeof mem0);
    if (mem != (char *)%(mem)dull) return 7;
    FILE *f = fopen(argv[1], "rb");
    fread(mem0, 1, sizeof mem0, f);
    fclose(f);
    f = fopen(argv[2], "rb");
    FILE *o = fopen(argv[3], "wb");
    while (fread(&r, sizeof r, 1, f) == 1) {
        memset(&c, 0, sizeof c);
        memcpy(mem, mem0, sizeof mem0);
        for (int i = 0; i < 64; i++) rt_patch_on[i] = r.patches >> i & 1;
        memcpy(c.x, r.x, sizeof r.x);
        memcpy(c.v, r.v, sizeof r.v);
        c.sp = r.sp;
        roots[r.fn](&c);
        memcpy(r.x, c.x, sizeof r.x);
        memcpy(r.v, c.v, sizeof r.v);
        r.sp = c.sp;
        fwrite(&r, sizeof r, 1, o);
        fwrite(mem, 1, sizeof mem0, o);
    }
    fclose(o);
    return 0;
}
'''


class Module:
    """calls.s assembled: its code, the labels, and what each patched site holds while its patch is on."""

    def __init__(self, work):
        tools = Path(compiler()).resolve().parent   # a distribution's /usr/bin/clang leads to LLVM's own folder
        elf, raw = work / 'calls.elf', work / 'calls.bin'
        subprocess.run([compiler(), '--target=aarch64-none-elf', '-c', str(Path(__file__).with_name('calls.s')), '-o',
                        str(elf)], check=True)
        subprocess.run([str(tools / 'llvm-objcopy'), '-O', 'binary', '-j', '.text', str(elf), str(raw)], check=True)
        out = subprocess.run([str(tools / 'llvm-nm'), str(elf)], capture_output=True, text=True, check=True).stdout
        rows = [r for r in (line.split() for line in out.splitlines()) if len(r) == 3 and r[2][0] != '$']
        self.sym = {name: BASE + int(at, 16) for at, _, name in rows}
        self.roots = [name for _, kind, name in rows if kind == 'T']
        self.code = raw.read_bytes()
        self.end = self.sym['mod_end']
        self.starts = sorted(at for name, at in self.sym.items() if at < self.end and not name.startswith(INNER))
        self.patched = {n: self.replacement(n, how) for n, (_, how) in PATCH.items()}

    def word(self, at):
        return struct.unpack_from('<I', self.code, at - BASE)[0]

    def replacement(self, root, how):
        site = self.sym['site_' + root]
        if how == 'alt':
            return self.word(self.sym['alt_' + root])
        to = self.sym[{'cave': 'cave_' + root, 'goto': 'back_' + root}.get(how, 'host_fn')]
        return (0x94000000 if how == 'bl' else 0x14000000) | (to - site >> 2) & 0x3FFFFFF

    def jobs(self, work, out, slim, split):
        """The lifter's job files (recomp-rs/src/job.rs): one module, or two with every other function each."""
        if not split:
            return [self.job(work, out, slim, 'main', self.starts)]
        return [self.job(work, out, slim, 'main', self.starts[::2]), self.job(work, out, slim, 'other', self.starts[1::2])]

    def job(self, work, out, slim, name, starts):
        image = work / 'calls.image'
        image.write_bytes(self.code[:self.end - BASE])
        lines = [f'module {name} {BASE:x} {self.end:x}', f'image {image}', f'outdir {out}', 'opts 6 1 0 1 0', 'hooks 0',
                 f'slim {slim}', 'starts ' + ' '.join(f'{s:x}' for s in starts)]
        ext = [s for s in self.starts if s not in starts]
        if ext:
            lines.append('ext ' + ' '.join(f'{s:x}' for s in ext))
        lines += [f'likely {self.sym["call_" + r]:x} {self.sym[f]:x}' for r, f in LIKELY.items()]
        lines.append(f'import {self.sym["import_stub"]:x} 0')
        for root, (k, how) in PATCH.items():
            site = f'patch {self.sym["site_" + root]:x} {k}'
            if how == 'cave':
                cave = range(self.sym['cave_' + root], self.sym['cave_end'], 4)
                lines.append(f'{site} cave {cave[0]:x} ' + ' '.join(f'{self.word(a):x}' for a in cave))
            else:
                lines.append(f'{site} w {self.patched[root]:x}')
        ends = dict(zip(self.starts, self.starts[1:] + [self.end]))
        lines.append('chunk 0 ' + ' '.join(f'{s:x}:{ends[s]:x}' for s in starts))
        path = work / f'{name}{slim}.job'
        path.write_text('\n'.join(lines) + '\n')
        return path


def make_cases(m, k, seed):
    r = random.Random(seed)
    out = []
    for root in m.roots:
        for on in (0, 1) if root in PATCH else (0,):
            for _ in range(k):
                x = [r.getrandbits(64) for _ in range(30)] + [STOP]
                x[0] = r.choice([0, x[0]])
                x[2] = MEM + 0x8000 + 16 * r.randrange(64)
                out.append((root, on, MEM + 0x10000, x, [r.getrandbits(128) for _ in range(32)]))
    return out


def reference(m, cases, mem0):
    mu = uc.Uc(uc.UC_ARCH_ARM64, uc.UC_MODE_ARM)
    mu.mem_map(BASE, 0x10000)
    mu.mem_write(BASE, m.code)
    mu.mem_map(MEM, MEM_SIZE)
    mu.reg_write(A.UC_ARM64_REG_CPACR_EL1, 3 << 20)
    out = []
    for root, on, sp, x, v in cases:
        if root in PATCH:
            site = m.sym['site_' + root]
            mu.mem_write(site, struct.pack('<I', m.patched[root] if on else m.word(site)))
            mu.ctl_flush_tb()
        mu.mem_write(MEM, mem0)
        for reg, val in zip(XR + VR, x + v):
            mu.reg_write(reg, val)
        mu.reg_write(A.UC_ARM64_REG_SP, sp)
        mu.emu_start(m.sym[root], STOP, count=1000)
        if mu.reg_read(A.UC_ARM64_REG_PC) != STOP:
            raise SystemExit(f'{root}: does not return in Unicorn')
        out.append((mu.reg_read(A.UC_ARM64_REG_SP), [mu.reg_read(i) for i in XR], [mu.reg_read(i) for i in VR],
                    bytes(mu.mem_read(MEM, MEM_SIZE))))
    return out


def lifted(m, work, lifter, slim, split, cflags):
    """Lift calls.s, build it with MAIN, run the cases of work/cases.bin; the records and memories it leaves."""
    out = work / f'slim{slim}{"split" if split else ""}'
    out.mkdir(exist_ok=True)
    jobs = m.jobs(work, out, slim, split)
    p = subprocess.run([lifter, 'emit', '1', *(str(x) for j in jobs for x in (j, out / f'{j.stem}.result'))],
                       capture_output=True, text=True)
    if p.returncode:
        raise SystemExit(f'--slim {slim}: the lifter failed: {p.stderr[-800:]}')
    roots = ', '.join(f'(GuestFnNA)f_{m.sym[n]:x}' for n in m.roots)
    parts = '#include "main_0000.c"' + ('\n#include "other_0000.c"' if split else '')
    (out / 'calls.c').write_text(MAIN % {'parts': parts, 'other': m.sym['usual_b'], 'host': m.sym['host_fn'], 'roots': roots, 'mem': MEM, 'size': MEM_SIZE})
    exe = out / 'calls.exe'
    subprocess.run([compiler(), '-O2', '-w', '-fno-strict-aliasing', '-I', str(ROOT / 'runtime'), '-I', str(out),
                    *cflags.split(), str(out / 'calls.c'), '-o', str(exe), '-lm'], check=True)
    subprocess.run([str(exe), str(work / 'mem.bin'), str(work / 'cases.bin'), str(out / 'out.bin')], check=True)
    return (out / 'out.bin').read_bytes()


def differences(slim, rec, mem, want):
    sp, x, v, wmem = want
    gx = struct.unpack_from('<31Q', rec, 16)
    d = []
    if struct.unpack_from('<Q', rec, 8)[0] != sp:
        d.append('sp')
    for k in [*range(2 if slim else 8), *range(19, 30)]:
        if gx[k] != x[k]:
            d.append(f'x{k} {gx[k]:x} want {x[k]:x}')
    for k in [*range(4 if slim else 8), *range(8, 16)]:
        mask = (1 << (128 if k < 8 else 64)) - 1   # of V8-V15 the convention preserves the low halves
        got = int.from_bytes(rec[272 + 16 * k:288 + 16 * k], 'little')
        if (got ^ v[k]) & mask:
            d.append(f'v{k} {got & mask:x} want {v[k] & mask:x}')
    if not slim and mem != wmem:
        d.append('memory')
    return '; '.join(d)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--lifter', required=True, help='rekarina-lift (tools/build_lift_rs.py)')
    ap.add_argument('--cases', type=int, default=200, help='cases a root, and patch state')
    ap.add_argument('--seed', type=int, default=7)
    ap.add_argument('--show', type=int, default=8)
    ap.add_argument('--work', type=Path, help='where the files go (default: a temporary folder)')
    ap.add_argument('--cflags', default='-march=x86-64-v3')
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        work = a.work or Path(tmp)
        work.mkdir(parents=True, exist_ok=True)
        m = Module(work)
        cases = make_cases(m, a.cases, a.seed)
        mem0 = random.Random(a.seed + 1).randbytes(MEM_SIZE)
        want = reference(m, cases, mem0)
        (work / 'mem.bin').write_bytes(mem0)
        with open(work / 'cases.bin', 'wb') as f:
            for root, on, sp, x, v in cases:
                f.write(struct.pack('<QQ31QQ', m.roots.index(root), sp, *x, on << PATCH[root][0] if on else 0))
                f.write(b''.join(q.to_bytes(16, 'little') for q in v))
        failed = 0
        for slim, split in ((0, 0), (1, 0), (2, 0), (1, 1), (2, 1)):
            out = lifted(m, work, a.lifter, slim, split, a.cflags)
            step = RECORD + MEM_SIZE
            if len(out) != step * len(cases):
                raise SystemExit(f'--slim {slim}: {len(out) // step} of {len(cases)} cases came back')
            bad = {}
            for i, ((root, on, *_), w) in enumerate(zip(cases, want)):
                o = out[i * step:(i + 1) * step]
                d = differences(slim, o[:RECORD], o[RECORD:], w)
                if d:
                    bad.setdefault((root, on), []).append(d)
            new = {k: d for k, d in bad.items() if (slim, k[0]) not in KNOWN}
            for (root, on), d in list(new.items())[:a.show]:
                state = f' (patch {"on" if on else "off"})' if root in PATCH else ''
                print(f'  {root}{state}: {len(d)} of {a.cases} cases, e.g. {d[0][:300]}')
            n = sum(map(len, new.values()))
            known = sum(map(len, bad.values())) - n
            print(f'--slim {slim}{", two modules" if split else ""}: {len(m.roots)} trees, {len(cases)} cases, {n} failing'
                  + (f' ({known} more known)' if known else ''))
            failed += n
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
