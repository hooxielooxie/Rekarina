"""mesh_direct_check.py <folder> [seeds] [name part]: runs mesh emulation kernels before and after runtime/spv_mesh_direct.c and
compares what they write.

<folder>/in/<name>.spv is a kernel as the translator made it, <folder>/out/<name>.spv the same after gfx_spv_mesh_direct, and
<folder>/all.txt has a line a kernel: name threads max_vertices max_primitives payload_words vec4s task block_words area_words
max_meshlets slot,slot,slot,slot ... (the layout the patch returned), then t<binding> where the kernel reads the memory pool
table. A small SPIR-V interpreter runs one workgroup of 32 threads
of both on the same made-up buffers: the workgroup memory, the emulation buffer, the game's buffers (a hash of the binding and the
place; the pool table a made-up one of eight entries, some of them behind a second level), its atomics. Every component of every vertex, every triangle and the draw's arguments must come out the same, read in each
layout's own way. A loop of the shader itself ends after 24 rounds, in both alike, since made-up counts can be anything.

Needs numpy. The kernels come from a player's own shader cache, so this is a developer's check, not part of CI.
"""
import struct
import sys
from pathlib import Path

import numpy as np

N = 32
LOOP_MOST = 24
EMU = 0x0000004000000000        # where the emulation buffer lies for the kernels
EMU_BYTES = 64 << 20
FILL = 0xdeadbeef               # a word nobody wrote
VERTICES, INDICES, LAUNCH, PAYLOAD, ADDRESS = 8 << 20, 48 << 20, 4 << 10, 64 << 10, 56
ZEROS = 0x0000005500000000      # a place of zeros, which the pool table's entry 0 names
U32, U64, F32 = np.uint32, np.uint64, np.float32


def hashed(a, b):
    """Made-up words, the same for the same two numbers: mostly ordinary floats, some small integers, some zeros."""
    x = (np.asarray(a, U64) * U64(0x9e3779b97f4a7c15)) ^ (np.asarray(b, U64) + U64(0x632be59bd9b4e019))
    x ^= x >> U64(30)
    x *= U64(0xbf58476d1ce4e5b9)
    x ^= x >> U64(27)
    x *= U64(0x94d049bb133111eb)
    x ^= x >> U64(31)
    kind = (x >> U64(60)).astype(U32)
    frac = ((x & U64(0xffffff)).astype(np.float64) / float(1 << 24))
    f = ((0.05 + 1.9 * frac) * np.where((x >> U64(40)) & U64(1), 1, -1)).astype(F32).view(U32)
    small = ((x >> U64(24)) & U64(15)).astype(U32)
    return np.where(kind < 10, f, np.where(kind < 15, small, U32(0))).astype(U32)


def pool_table(at, seed):
    """Words of a made-up pool table (runtime/vk_exec_draw.c gmem_snapshot_build): eight entries of eight words, the first
    empty, the second level at word 0x90000 behind every third word of the first."""
    at = at.astype(np.int64)
    k, j = at // 8, at % 8
    end_hi = np.where(k % 3 == 2, 3, 256)                       # some entries end below the addresses that look them up
    delta = hashed(np.full(N, 900 + seed), at)
    entry = np.where(j == 3, end_hi, np.where(j >= 4, delta, 0))
    entry = np.where(k == 0, np.where(j == 4, ZEROS & 0xffffffff, np.where(j == 5, ZEROS >> 32, 0)), entry)
    h = hashed(np.full(N, 901 + seed), at)
    first = np.where(h % U32(3) == 0, U32(0x80000000) | h >> U32(8) & U32(63), h >> U32(5) & U32(7))
    return np.where(at < 64, entry, np.where(at < 0x10000, 0, np.where(at < 0x90000, first, h >> U32(7) & U32(7)))).astype(U32)


def fl(x):
    return x.view(F32)


def bits(x):
    return np.asarray(x, F32).view(U32)


class Kernel:
    def __init__(self, path):
        self.w = w = struct.unpack('<%dI' % (path.stat().st_size // 4), path.read_bytes())
        self.t, self.c, self.dec, self.mem, self.var, self.fn = {}, {}, {}, {}, {}, {}
        self.entry = None
        i, fn, blk = 5, None, None
        while i < len(w):
            op, n = w[i] & 0xffff, w[i] >> 16
            a = w[i + 1:i + n]
            i += n
            if op == 15:
                self.entry = a[1]
            elif op == 71:
                self.dec.setdefault(a[0], {})[a[1]] = a[2] if len(a) > 2 else 1
            elif op == 72 and a[2] == 35:
                self.mem[a[0], a[1]] = a[3]
            elif op == 21:
                self.t[a[0]] = ('int', a[1])
            elif op == 22:
                self.t[a[0]] = ('float', a[1])
            elif op == 20:
                self.t[a[0]] = ('bool',)
            elif op == 23:
                self.t[a[0]] = ('vec', a[1], a[2])
            elif op == 28:
                self.t[a[0]] = ('arr', a[1], a[2])
            elif op == 29:
                self.t[a[0]] = ('arr', a[1], None)
            elif op == 30:
                self.t[a[0]] = ('struct', a[1:])
            elif op == 32:
                self.t[a[0]] = ('ptr', a[1], a[2])
            elif op in (19, 25, 26, 27, 33):
                self.t[a[0]] = ('other',)
            elif op in (41, 42):
                self.c[a[1]] = np.full(N, op == 41)
            elif op == 43:
                k = self.t[a[0]]
                self.c[a[1]] = np.full(N, a[2] | a[3] << 32, U64) if k[1] == 64 else np.full(N, a[2], U32)
            elif op == 44:
                self.c[a[1]] = [self.c[x] for x in a[2:]]
            elif op == 46:
                k = self.t[a[0]]
                self.c[a[1]] = (np.zeros(N, bool) if k[0] == 'bool' else np.zeros(N, U64) if k[0] == 'int' and k[1] == 64 else
                                np.zeros(N, U32) if k[0] in ('int', 'float') else None)
            elif op == 59 and fn is None:
                self.var[a[1]] = (a[0], a[2], a[3] if len(a) > 3 else None)
            elif op == 54:
                fn = self.fn[a[1]] = {'params': [], 'blocks': [], 'at': {}}
            elif op == 55:
                fn['params'].append(a[1])
            elif op == 56:
                fn = None
            elif op == 248:
                fn['at'][a[0]] = len(fn['blocks'])
                blk = []
                fn['blocks'].append(blk)
            elif fn is not None:
                blk.append((op, a))


class Run:
    """One workgroup of a kernel."""

    def __init__(self, k, seed, group, groups, task, launches, payload_words, table):
        self.k, self.seed, self.table, self.found = k, seed, table, 0
        self.v = dict(k.c)
        self.emu = np.full(EMU_BYTES // 4, FILL, U32)
        self.emu[:16] = 0
        self.emu[LAUNCH // 4:LAUNCH // 4 + 16] = launches
        at = PAYLOAD // 4
        self.emu[at:at + 16 * payload_words] = hashed(np.full(16 * payload_words, 77 + seed), np.arange(16 * payload_words))
        self.atoms = {}                     # the game's buffers the shader counts in
        self.cells, self.arrays = {}, {}
        inputs = {27: [np.arange(N, dtype=U32), np.zeros(N, U32), np.zeros(N, U32)],
                  26: [np.full(N, group, U32), np.full(N, task, U32), np.zeros(N, U32)],
                  24: [np.full(N, groups, U32), np.full(N, 16, U32), np.full(N, 1, U32)],
                  41: np.arange(N, dtype=U32), 36: np.full(N, N, U32)}
        lane, nil = np.arange(N, dtype=U64), [np.zeros(N, U32)] * 3
        less = (U64(1) << lane) - U64(1)
        for b, x in ((4416, less + U64(1)), (4417, ~less), (4418, ~(less << U64(1) | U64(1))),
                     (4419, less << U64(1) | U64(1)), (4420, less)):   # SubgroupEq, Ge, Gt, Le, LtMask
            inputs[b] = [(x & U64(0xffffffff)).astype(U32)] + nil
        for i, (ty, sc, init) in k.var.items():
            pt = k.t[ty][2]
            if sc == 1:
                b = k.dec.get(i, {}).get(11)
                if b not in inputs:
                    raise NotImplementedError(f'input builtin {b}')
                self.v[i] = ('cell', i)
                self.cells[i] = inputs[b]
            elif sc in (2, 12):
                self.v[i] = ('buf', k.dec[i].get(34, 0) << 8 | k.dec[i][33], np.zeros(N, np.int64), pt)
            elif sc == 9:
                self.v[i] = ('push', None, np.zeros(N, np.int64), pt)
            elif sc in (4, 6):
                self.make(i, pt, sc == 4, init)
            else:
                self.v[i] = ('image', k.dec.get(i, {}).get(33, 0))

    def make(self, i, pt, shared, init, mask=None):
        k = self.k.t[pt]
        if k[0] == 'arr':
            n = int(self.k.c[k[2]][0])
            if i not in self.arrays:
                self.arrays[i] = np.full(n, FILL, U32) if shared else np.zeros((N, n), U32)
            self.v[i] = ('elem', i, None, shared)
        else:
            if i not in self.cells or mask is None or mask.all():
                x = self.k.c[init] if init is not None and self.k.c[init] is not None else self.zero(pt)
                self.cells[i] = [c.copy() for c in x] if isinstance(x, list) else x.copy()
            elif init is not None:
                self.set(self.cells, i, self.k.c[init] if self.k.c[init] is not None else self.zero(pt), mask)
            self.v[i] = ('cell', i)

    def zero(self, t):
        k = self.k.t[t]
        if k[0] == 'vec':
            return [self.zero(k[1]) for _ in range(k[2])]
        return np.zeros(N, bool) if k[0] == 'bool' else np.zeros(N, U64) if k[0] == 'int' and k[1] == 64 else np.zeros(N, U32)

    @staticmethod
    def set(d, i, x, m):
        old = d.get(i)
        if old is None or m.all() or isinstance(x, tuple):
            d[i] = x if not (isinstance(x, tuple) and old is not None and not m.all()) else Run.merge(old, x, m)
        elif isinstance(x, list):
            d[i] = [np.where(m, p, q) for p, q in zip(x, old)]
        else:
            d[i] = np.where(m, x, old)

    @staticmethod
    def merge(old, x, m):               # a pointer whose place differs by thread
        return tuple(np.where(m, p, q) if isinstance(p, np.ndarray) else p for p, q in zip(x, old))

    # ---- memory
    def words(self, p, count, m):       # `count` words from a pointer into a buffer, for the threads m
        if p[0] == 'push':
            return [np.full(N, w, U32) for w in (EMU & 0xffffffff, EMU >> 32)][:count]
        if p[0] == 'buf':
            r = []
            for j in range(count):
                at = p[2] + 4 * j
                if p[1] == self.table:
                    r.append(pool_table(at >> 2, self.seed))
                    continue
                x = hashed(np.full(N, p[1] * 1000003 + self.seed, U64), at.astype(U64))
                for (b, o), val in self.atoms.items():
                    if b == p[1]:
                        x = np.where(at == o, U32(val), x)
                r.append(x)
            return r
        r = []
        for j in range(count):          # a physical address
            at = p[1] + U64(4 * j)
            ours = (at >= U64(EMU)) & (at < U64(EMU + EMU_BYTES))
            place = np.where(ours, at - U64(EMU), U64(0)) >> U64(2)
            x = np.where(ours, self.emu[place.astype(np.int64)], hashed(np.full(N, 5 + self.seed, U64), at))
            zero = (at >= U64(ZEROS)) & (at < U64(ZEROS + 16))
            self.found += int((m & ~ours & ~zero).sum())
            r.append(np.where(zero, U32(0), x))
        return r

    def load(self, p, t, m):
        k = self.k.t[t]
        if p[0] == 'cell':
            return self.cells[p[1]]
        if p[0] == 'comp':
            return self.cells[p[1]][p[2]]
        if p[0] == 'elem':
            a = self.arrays[p[1]]
            at = p[2]
            bad = (at < 0) | (at >= a.shape[-1])
            at = np.where(bad, 0, at)
            x = a[at] if p[3] else a[np.arange(N), at]
            return np.where(bad, U32(0), x)
        if p[0] == 'image':
            return p
        n = k[2] if k[0] == 'vec' else 2 if k[0] == 'int' and k[1] == 64 else 1
        x = self.words(p, n, m)
        if k[0] == 'vec':
            return x
        return x[0].astype(U64) | x[1].astype(U64) << U64(32) if n == 2 else x[0]

    def store(self, p, x, m):
        if p[0] == 'cell':
            self.set(self.cells, p[1], x, m)
        elif p[0] == 'comp':
            c = self.cells[p[1]]
            c[p[2]] = np.where(m, x, c[p[2]])
        elif p[0] == 'elem':
            a, at = self.arrays[p[1]], p[2]
            ok = m & (at >= 0) & (at < a.shape[-1])
            if p[3]:
                a[at[ok]] = x[ok]
            else:
                a[np.nonzero(ok)[0], at[ok]] = x[ok]
        elif p[0] == 'phys':
            for j, c in enumerate(x if isinstance(x, list) else [x]):
                at = p[1] + U64(4 * j)
                if not ((at[m] >= U64(EMU)) & (at[m] < U64(EMU + EMU_BYTES))).all():
                    raise ValueError('a store outside the emulation buffer')
                self.emu[((at[m] - U64(EMU)) >> U64(2)).astype(np.int64)] = c[m]
        elif p[0] == 'buf':
            for i in np.nonzero(m)[0]:
                self.atoms[p[1], int(p[2][i])] = int(x[i])
        else:
            raise NotImplementedError(p[0])

    def atomic(self, op, p, m, *a):
        r = np.zeros(N, U32)
        for i in np.nonzero(m)[0]:      # one thread after another
            if p[0] == 'elem':
                arr, at = self.arrays[p[1]], int(p[2][i])
                if not 0 <= at < len(arr):
                    continue
            elif p[0] == 'phys':
                at = (int(p[1][i]) - EMU) >> 2
                if not 0 <= at < len(self.emu):
                    continue
                arr = self.emu
            else:
                key = (p[1], int(p[2][i]))
                if key not in self.atoms:
                    self.atoms[key] = int(hashed(np.array([p[1] * 1000003 + self.seed], U64), np.array([key[1]], U64))[0])
                arr, at = self.atoms, key
            old = int(arr[at])
            r[i] = old
            x = int(a[0][i])
            arr[at] = {234: (old + x) & 0xffffffff, 239: max(old, x), 240: old & x, 241: old | x,
                       230: x if op == 230 and old == int(a[1][i]) else old}[op]
        return r

    def chain(self, p, idx):
        k = self.k
        if p[0] == 'cell':
            return ('comp', p[1], int(idx[0][0]))
        if p[0] == 'elem':
            return ('elem', p[1], idx[0].view(np.int32).astype(np.int64), p[3])
        if p[0] == 'image':
            return p
        kind, base, off, t = p[0], p[1], p[2], p[3]
        for x in idx:
            ty = k.t[t]
            s = x.view(np.int32).astype(np.int64)
            if ty[0] == 'struct':
                off = off + k.mem[t, int(s[0])]
                t = ty[1][int(s[0])]
            elif ty[0] == 'arr':
                off = off + s * k.dec[t][6]
                t = ty[1]
            else:
                off = off + 4 * s
                t = ty[1]
        return (kind, base, off, t)

    # ---- code
    def call(self, fid, args, mask):
        f = self.k.fn[fid]
        for p, a in zip(f['params'], args):
            self.set(self.v, p, a, mask)
        blocks, at = f['blocks'], f['at']
        pc = np.where(mask, 0, -1)
        rounds, ret, v = {}, None, self.v
        while (pc >= 0).any():
            b = pc[pc >= 0].min()
            m = pc == b
            leave = None
            for op, a in blocks[b]:
                if op == 247:
                    continue
                if op == 246:
                    n = rounds.setdefault(b, np.zeros(N, int))
                    n[m] += 1
                    if fid != self.k.entry:
                        leave = (n > LOOP_MOST) & m, at[a[0]]
                    continue
                if op == 249:
                    pc[m] = at[a[0]]
                elif op == 250:
                    c = v[a[0]]
                    pc[m & c] = at[a[1]]
                    pc[m & ~c] = at[a[2]]
                elif op == 253:
                    pc[m] = -1
                elif op == 254:
                    x = v[a[0]]
                    ret = x if ret is None else np.where(m, x, ret)
                    pc[m] = -1
                elif op == 224:
                    if not m.all():
                        raise ValueError('a barrier some threads do not reach')
                elif op == 62:
                    self.store(v[a[0]], v[a[1]], m)
                elif op == 57:
                    r = self.call(a[2], [v[x] for x in a[3:]], m)
                    if r is not None:
                        self.set(v, a[1], r, m)
                elif op == 59:
                    self.make(a[1], self.k.t[a[0]][2], False, a[3] if len(a) > 3 else None, m)
                elif op in (230, 234, 239, 240, 241):
                    x = [v[y] for y in a[5:]] if op == 230 else [v[a[5]]]
                    if op == 230:       # pointer, scope, two semantics, value, comparator
                        x = [v[a[6]], v[a[7]]]
                    self.set(v, a[1], self.atomic(op, v[a[2]], m, *x), m)
                else:
                    self.set(v, a[1], self.value(op, a, m), m)
                if leave is not None and leave[0].any() and op in (249, 250):
                    pc[leave[0]] = leave[1]
        return ret

    def value(self, op, a, m):
        v, t = self.v, self.k.t
        if op == 61:
            return self.load(v[a[2]], a[0], m)
        if op == 65:
            return self.chain(v[a[2]], [v[x] for x in a[3:]])
        if op == 120:
            return ('phys', v[a[2]])
        if op == 12:
            return self.glsl(a[3], [v[x] for x in a[4:]])
        if op == 80:
            r = []
            for x in a[2:]:
                r += v[x] if isinstance(v[x], list) else [v[x]]
            return r
        if op == 81:
            return v[a[2]][a[3]]
        if op == 79:
            x = v[a[2]] + v[a[3]]
            return [x[j] for j in a[4:]]
        if op == 124:
            x, k = v[a[2]], t[a[0]]
            if k[0] == 'vec' and not isinstance(x, list):
                return [(x & U64(0xffffffff)).astype(U32), (x >> U64(32)).astype(U32)]
            if k[0] == 'int' and k[1] == 64 and isinstance(x, list):
                return x[0].astype(U64) | x[1].astype(U64) << U64(32)
            return x
        if op in (86, 100):
            return v[a[2]]
        if op in (88, 95, 103):         # a picture: a hash of the place asked for
            c = v[a[3]]
            c = c if isinstance(c, list) else [c]
            h = np.full(N, 11 + self.seed, U64)
            for x in c:
                h = h * U64(31) + x.astype(U64)
            k = t[a[0]]
            r = [hashed(h, np.full(N, j)) for j in range(k[2] if k[0] == 'vec' else 1)]
            return r if k[0] == 'vec' else r[0]
        if op == 335:
            return np.full(N, bool((v[a[3]] & m).any()))
        if op == 339:
            x = sum(1 << int(i) for i in np.nonzero(v[a[3]] & m)[0])
            return [np.full(N, x, U32)] + [np.zeros(N, U32)] * 3
        if op == 345:
            return v[a[3]][np.minimum(v[a[4]], N - 1).astype(int)]
        if op == 169:
            c, x, y = v[a[2]], v[a[3]], v[a[4]]
            if isinstance(c, list):
                return [np.where(o, p, q) for o, p, q in zip(c, x, y)]
            return [np.where(c, p, q) for p, q in zip(x, y)] if isinstance(x, list) else np.where(c, x, y)
        if op in (154, 155):            # any, all
            x = np.stack(v[a[2]])
            return x.any(0) if op == 154 else x.all(0)
        x, more = v[a[2]], [v[y] for y in a[3:]]
        if isinstance(x, list):         # by component
            return [self.simple(op, a[0], c, *(y[i] if isinstance(y, list) else y for y in more)) for i, c in enumerate(x)]
        return self.simple(op, a[0], x, *more)

    def simple(self, op, ty, x, y=None, *more):
        t = self.k.t
        while t[ty][0] == 'vec':
            ty = t[ty][1]
        w = 64 if x.dtype == U64 else 32
        sx = x.view(np.int64 if w == 64 else np.int32) if x.dtype != bool else None
        sy = y.view(np.int64 if y.dtype == U64 else np.int32) if y is not None and y.dtype in (U32, U64) else None
        if op == 109:
            with np.errstate(all='ignore'):
                return np.nan_to_num(np.clip(np.trunc(fl(x).astype(np.float64)), 0, 4294967295.0)).astype(U64).astype(U32)
        if op == 110:
            with np.errstate(all='ignore'):
                return np.nan_to_num(np.clip(np.trunc(fl(x).astype(np.float64)), -2147483648.0, 2147483647.0)).astype(np.int64).astype(np.int32).view(U32)
        if op == 111:
            return bits(sx.astype(F32))
        if op == 112:
            return bits(x.astype(F32))
        if op == 113:
            return x.astype(U64 if t[ty][1] == 64 else U32)
        if op == 114:
            return sx.astype(np.int64).view(U64) if t[ty][1] == 64 else x.astype(U32)
        if op == 127:
            return x ^ U32(0x80000000)
        if op == 200:
            return ~x
        if op == 168:
            return ~x
        if op == 156:
            return np.isnan(fl(x))
        if op in (128, 130, 132, 134, 137, 199, 197, 198):
            y = y.astype(x.dtype)
            if op in (134, 137):
                d = np.where(y == 0, 1, y).astype(x.dtype)
                return x // d if op == 134 else x % d
            return {128: x + y, 130: x - y, 132: x * y, 199: x & y, 197: x | y, 198: x ^ y}[op]
        if op == 151:
            return (x.astype(U64) * y.astype(U64) >> U64(32)).astype(U32)
        if op in (194, 195, 196):
            s = (y & y.dtype.type(w - 1)).astype(x.dtype)
            return x >> s if op == 194 else (sx >> s.view(sx.dtype)).view(x.dtype) if op == 195 else x << s
        if op in (164, 165, 166, 167):
            return {164: x == y, 165: x != y, 166: x | y, 167: x & y}[op]
        if op in (170, 171, 172, 173, 174, 175, 176, 177, 178, 179):
            return {170: lambda: x == y, 171: lambda: x != y, 172: lambda: x > y, 173: lambda: sx > sy, 174: lambda: x >= y,
                    175: lambda: sx >= sy, 176: lambda: x < y, 177: lambda: sx < sy, 178: lambda: x <= y, 179: lambda: sx <= sy}[op]()
        if op in (129, 131, 133, 136) or 180 <= op <= 191:
            p, q = fl(x), fl(y)
            with np.errstate(all='ignore'):
                if op == 129:
                    return bits(p + q)
                if op == 131:
                    return bits(p - q)
                if op == 133:
                    return bits(p * q)
                if op == 136:
                    return bits(p / q)
                un = np.isnan(p) | np.isnan(q)
                r = {0: p == q, 1: p == q, 2: p != q, 3: p != q, 4: p < q, 5: p < q, 6: p > q, 7: p > q, 8: p <= q, 9: p <= q,
                     10: p >= q, 11: p >= q}[op - 180]
                return r | un if (op - 180) & 1 else r & ~un
        if op == 201:                   # OpBitFieldInsert: base, insert, offset, count
            o, n = more[0].astype(U64), more[1].astype(U64)
            k = ((U64(1) << n) - U64(1)) << o
            return ((x.astype(U64) & ~k) | (y.astype(U64) << o & k)).astype(U32)
        if op in (202, 203):            # signed, unsigned extract
            o, n = y.astype(U64), more[0].astype(U64)
            r = (x.astype(U64) >> o) & ((U64(1) << n) - U64(1))
            if op == 202:
                r = np.where((n > 0) & (r >> np.where(n > 0, n - U64(1), U64(0)) & U64(1) == 1), r | ~((U64(1) << n) - U64(1)), r)
            return r.astype(U32)
        if op == 204:
            r = np.zeros(N, U32)
            for i in range(32):
                r |= (x >> U32(i) & U32(1)) << U32(31 - i)
            return r
        if op == 205:
            return np.array([bin(int(i)).count('1') for i in x], U32)
        raise NotImplementedError(f'op {op}')

    def glsl(self, f, a):
        x = a[0]
        if isinstance(x, list):
            raise NotImplementedError(f'GLSL {f} on a vector')
        with np.errstate(all='ignore'):
            p = fl(x)
            q = fl(a[1]) if len(a) > 1 else None
            if f == 50:
                return bits((p.astype(np.float64) * q.astype(np.float64) + fl(a[2]).astype(np.float64)).astype(F32))
            if f in (37, 79):
                return bits(np.fmin(p, q))
            if f in (40, 80):
                return bits(np.fmax(p, q))
            if f in (43, 81):
                return bits(np.fmin(np.fmax(p, q), fl(a[2])))
            sx = x.view(np.int32)
            one = {3: np.trunc, 4: np.abs, 8: np.floor, 13: np.sin, 14: np.cos, 29: np.exp2, 30: np.log2, 31: np.sqrt,
                   32: lambda z: 1 / np.sqrt(z), 2: np.rint, 9: np.ceil, 10: lambda z: z - np.floor(z)}
            if f in one:
                return bits(one[f](p))
            if f in (38, 41):
                return np.minimum(x, a[1]) if f == 38 else np.maximum(x, a[1])
            if f in (39, 42):
                y = a[1].view(np.int32)
                return (np.minimum(sx, y) if f == 39 else np.maximum(sx, y)).view(U32)
            if f == 75:
                return np.array([int(i).bit_length() - 1 if i else 0xffffffff for i in x], U32)
        raise NotImplementedError(f'GLSL {f}')


def compare(folder, line, seed):
    f = line.split()
    name = f[0]
    threads, maxv, maxp, payload, vec4s, task, block, area, meshlets = map(int, f[1:10])
    slots = [list(map(int, s.split(','))) for s in f[10:10 + vec4s]]
    table = int(f[-1][1:]) if f[-1][0] == 't' else -1
    old_most = min((INDICES - VERTICES) // (maxv * vec4s * 16), (EMU_BYTES - INDICES) // (maxp * 12))
    group, groups, t = 2 + seed % 3, 9, 3 + seed % 2
    runs = []
    for side in ('in', 'out'):
        k = Kernel(folder / side / (name + '.spv'))
        r = Run(k, seed, group, groups, t if task else 0, 7, max(payload, 1), table)
        if task:
            r.emu[12] = 5               # five meshlets taken before
        r.call(k.entry, [], np.ones(N, bool))
        runs.append(r)
    a, b = runs
    m = 5 if task else group
    bad = []
    if a.atoms != b.atoms:
        bad.append('the game\'s buffers')
    # the draw's arguments
    if task:
        if (a.emu[0], a.emu[1], a.emu[12]) != (b.emu[0], b.emu[1], b.emu[12]):
            bad.append('the arguments')
    if (int(b.emu[ADDRESS // 4]) | int(b.emu[ADDRESS // 4 + 1]) << 32) != (EMU + VERTICES if task or group == 0 else 0):
        bad.append('the address')
    # every vertex: the old copy against the words the new kernel stored
    written = 0
    for v in range(maxv):
        for c in range(vec4s):
            for x in range(4):
                want = int(a.emu[VERTICES // 4 + ((m * maxv + v) * vec4s + c) * 4 + x])
                s = slots[c][x]
                got = int(b.emu[VERTICES // 4 + m * area + v // 32 * block + v % 32 + 32 * s]) if s >= 0 else (0x3f800000 if x == 3 else 0)
                if got == FILL:
                    got = 0             # never stored: the workgroup memory's zero
                elif s >= 0:
                    written += 1
                if want != got and len(bad) < 5:
                    bad.append(f'vertex {v} vec4 {c}.{x}: {want:#x} {got:#x}')
    # every triangle, by the vertices it names
    live = 0
    for i in range(3 * maxp):
        o = int(a.emu[INDICES // 4 + m * maxp * 3 + i]) - m * maxv
        n = int(b.emu[INDICES // 4 + m * maxp * 3 + i]) - m * area
        live += o != 0
        if n != o // 32 * block + o % 32 and len(bad) < 5:
            bad.append(f'index {i}: vertex {o}, place {n}')
    if a.found != b.found:
        bad.append(f'words read through the pool table: {a.found} and {b.found}')
    return bad, written, live, a.found


def main():
    folder = Path(sys.argv[1])
    seeds = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    part = sys.argv[3] if len(sys.argv) > 3 else ''
    wrong = tried = words = corners = found = 0
    for line in (folder / 'all.txt').read_text().splitlines():
        if not line.strip() or part not in line.split()[0]:
            continue
        for seed in range(seeds):
            try:
                bad, w, n, t = compare(folder, line, seed)
            except (NotImplementedError, ValueError, KeyError) as e:
                bad, w, n, t = [f'{type(e).__name__}: {e}'], 0, 0, 0
            tried, words, corners, found = tried + 1, words + w, corners + n, found + t
            if bad:
                wrong += 1
                print(line.split()[0], 'seed', seed, bad)
    print(f'{tried} runs, {wrong} wrong; {words} words of vertices and {corners} corners of triangles compared, {found} words '
          'read through the pool table')
    return 1 if wrong or not tried else 0


if __name__ == '__main__':
    sys.exit(main())
