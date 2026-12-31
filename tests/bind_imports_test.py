"""recomp/gen.py bind_imports and bound_words: an import whose function is lifted code is called straight, found as the
runtime's loader finds it; a function the runtime takes over by name is left to the loader, and setjmp and what never
returns keep their stubs. Game-free: two small modules made here.

    python tests/bind_imports_test.py
"""
import sys
import types
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'recomp'))
sys.path.insert(0, str(ROOT / 'tools'))
import gen  # noqa: E402
import module  # noqa: E402

FUNC, JUMP_SLOT = 2, 1026
NOP = 0xD503201F
GOT = 0x3000                     # every module's slots, 8 bytes each


def stub(pc, slot):
    """adrp x16, slot; ldr x17, [x16, #lo]; add x16, x16, #lo; br x17"""
    d, lo = (slot >> 12) - (pc >> 12), slot & 0xFFF
    return [0x90000010 | (d & 3) << 29 | (d >> 2 & 0x7FFFF) << 5, 0xF9400211 | (lo >> 3) << 10, 0x91000210 | lo << 10, 0xD61F0220]


def bl(pc, to, link=True):
    return (0x94000000 if link else 0x14000000) | ((to - pc) >> 2) & 0x3FFFFFF


def make(name, base, words, syms, imports):
    """A module as recomp/module.py shows one: syms {name: offset}, imports [name] in the order of their slots."""
    m = module.Module.__new__(module.Module)
    table = [('', 0, 0, 0, 0)] + [(n, 0x10 | FUNC, 1, off, 4) for n, off in syms.items()] + [(n, 0x10 | FUNC, 0, 0, 0) for n in imports]
    relocs = [(GOT + 8 * k, JUMP_SLOT, 1 + len(syms) + k, 0) for k in range(len(imports))]
    m.name, m.base, m.words = name, base, np.array(words, dtype='<u4')
    m.nso = types.SimpleNamespace(text=(0, 4 * len(words)), syms=table, relocs=relocs)
    m.lo, m.hi, m.image = base, base + 4 * len(words), bytes(0x4000)
    return m


class BindImports(unittest.TestCase):
    def setUp(self):
        # game: 0 bl lock, 4 bl own, 8 b lock, 12 bl taken, 16 bl abort, 20 a function; its stubs from 0x40 on
        names = ['lock', 'own', 'taken', 'abort']
        at = {n: 0x40 + 16 * k for k, n in enumerate(names)}
        head = [bl(0, at['lock']), bl(4, at['own']), bl(8, at['lock'], False), bl(12, at['taken']), bl(16, at['abort']), NOP]
        w = head + [NOP] * (16 - len(head)) + [x for k, n in enumerate(names) for x in stub(at[n], GOT + 8 * k)]
        self.at = at
        self.game = make('main', 0x7000000000, w, {'own': 20}, names)
        self.system = make('sdk', 0x7000200000, [NOP] * 16, {'lock': 8, 'own': 12, 'taken': 16, 'abort': 20}, [])
        mods = {m.name: m for m in (self.game, self.system)}
        old, gen.Module = gen.Module, lambda name, path, base, simd: mods[name]
        self.addCleanup(setattr, gen, 'Module', old)
        self.bound = gen.bind_imports([(m.name, m.base, 0) for m in mods.values()], Path('.'), {'taken'})

    def test_the_function_is_the_one_the_loader_finds(self):
        g, at = self.game.base, self.at
        self.assertEqual(self.bound['main'][0], [(g + at['lock'], g + GOT, self.system.base + 8), (g + at['own'], g + GOT + 8, g + 20)])
        self.assertEqual(self.bound['sdk'], ([], []))

    def test_what_the_runtime_takes_over_is_left_to_the_loader(self):
        self.assertEqual(self.bound['main'][1], [(self.game.base + self.at['taken'], self.game.base + GOT + 16)])

    def test_calls_and_the_stub_go_straight(self):
        g, w = self.game, gen.bound_words(self.game, self.bound['main'][0]).tolist()
        self.assertEqual(w[0], bl(g.base, self.system.base + 8))
        self.assertEqual(w[1], bl(g.base + 4, g.base + 20))
        self.assertEqual(w[2], bl(g.base + 8, self.system.base + 8, False))
        self.assertEqual(w[self.at['lock'] // 4 + 3], bl(g.base + self.at['lock'] + 12, self.system.base + 8, False))
        same = [k for k in range(len(w)) if w[k] == int(g.words[k])]
        self.assertEqual(len(w) - len(same), 5)              # the three calls and the two bound stubs' last words
        self.assertIn(3, same)                               # a function the runtime takes over
        self.assertIn(4, same)                               # one that never returns
        self.assertEqual(int(g.words[0]), bl(0, self.at['lock']))   # the module's own words stay

    def test_without_bound_imports_nothing_changes(self):
        self.assertEqual(gen.bound_words(self.game, []).tolist(), self.game.words.tolist())

    def test_the_loader_gets_every_slot(self):
        text = gen.imports_text(self.bound)
        bound, loose = text.split('rt_import_slots')
        self.assertIn(f'{{{self.game.base + GOT:#x}ull, {self.system.base + 8:#x}ull}},', bound)
        self.assertIn('{0, 0}\n};', bound)
        self.assertEqual([x.strip() for x in loose.splitlines()[1:]], [f'{self.game.base + GOT + 16:#x}ull,', '0', '};'])


if __name__ == '__main__':
    unittest.main()
