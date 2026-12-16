"""recomp/gen.py share_marks: plain stores one after the other through one base register share one write mark over all
of their bytes, after the last one; anything else keeps its own marks. Game-free: the lifter's own text for a few
stores. recomp-rs/src/emit.rs share_marks must write the same (its tests: `cargo test share_marks`).

    python tests/share_marks_test.py
"""
import sys
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'recomp'))
sys.path.insert(0, str(ROOT / 'tools'))
import gen  # noqa: E402
from lifter import Insn  # noqa: E402


def run(codes, patched=None):
    st = Counter()
    out = gen.share_marks([Insn('op', c) for c in codes], 0x1000, patched or {}, st)
    return [i.code for i in out], st


class ShareMarks(unittest.TestCase):
    def test_a_run_shares_one_mark_after_its_last_store(self):
        out, st = run(['{ uint64_t ea = c->x[0] + 0x0ull; ST64(ea, c->x[8]); }',
                       '{ uint64_t ea = c->x[0] + 0x8ull; ST64(ea, c->x[9]); }',
                       '{ uint64_t ea = c->x[0] - 4; ST32(ea, (uint32_t)c->x[4]); }',
                       '{ uint64_t ea = c->x[0] + 0x28ull; ST8(ea, (uint32_t)c->x[3]); }'])
        self.assertEqual(out, ['{ uint64_t ea = c->x[0] + 0x0ull; STS64(ea, c->x[8]); }',
                               '{ uint64_t ea = c->x[0] + 0x8ull; STS64(ea, c->x[9]); }',
                               '{ uint64_t ea = c->x[0] - 4; STS32(ea, (uint32_t)c->x[4]); }',
                               '{ uint64_t ea = c->x[0] + 0x28ull; STS8(ea, (uint32_t)c->x[3]); RK_MARK(c->x[0] - 4, 45); }'])
        self.assertEqual(st, Counter(shared_mark_runs=1, shared_mark_stores=4))

    def test_pairs_split_into_unmarked_halves(self):
        out, _ = run(['{ uint64_t ea = c->x[0] + 16; STP64(ea, c->x[8], c->x[9]); }',
                      '{ uint64_t ea = c->x[0] + 0; STP32(ea, (uint32_t)c->x[1], (uint32_t)c->x[2]); }',
                      '{ uint64_t ea = c->x[0] + 32; STP128(ea, c->v[0], c->v[1]); }'])
        self.assertEqual(out, ['{ uint64_t ea = c->x[0] + 16; STS64(ea, c->x[8]); STS64(ea + 8, c->x[9]); }',
                               '{ uint64_t ea = c->x[0] + 0; STS32(ea, (uint32_t)c->x[1]); STS32(ea + 4, (uint32_t)c->x[2]); }',
                               '{ uint64_t ea = c->x[0] + 32; STS128(ea, c->v[0]); STS128(ea + 16, c->v[1]); '
                               'RK_MARK(c->x[0] + 0, 64); }'])

    def test_a_span_over_a_page_starts_a_new_run(self):
        out, st = run(['{ uint64_t ea = c->x[2] + 0x0ull; ST64(ea, c->x[3]); }',
                       '{ uint64_t ea = c->x[2] + 0xff8ull; ST64(ea, c->x[4]); }',   # 4096 bytes: still one run
                       '{ uint64_t ea = c->x[2] + 0x1000ull; ST64(ea, c->x[5]); }',  # 4104: a run of its own
                       '{ uint64_t ea = c->x[2] + 0x1008ull; ST64(ea, c->x[6]); }'])
        self.assertTrue(out[1].endswith('RK_MARK(c->x[2] + 0, 4096); }'), out[1])
        self.assertTrue(out[3].endswith('RK_MARK(c->x[2] + 4096, 16); }'), out[3])
        self.assertEqual(st['shared_mark_runs'], 2)

    def test_what_keeps_its_own_marks(self):
        codes = ['{ uint64_t ea = c->x[0] + 8; ST64(ea, c->x[5]); c->x[0] = ea; }',      # writeback
                 '{ uint64_t ea = c->x[0] + 0x10ull; ST64(ea, c->x[5]); }',
                 '{ uint64_t ea = c->x[1] + 0x0ull; ST64(ea, c->x[5]); }',               # another base
                 '{ uint64_t ea = c->x[1] + 0x0ull; uint64_t v = LD64(ea); c->x[1] = (uint64_t)(v); }',
                 '{ uint64_t ea = c->x[1] + 0x8ull; ST64(ea, c->x[7]); }',               # the base loaded between
                 '{ uint64_t ea = c->x[1] + (c->x[2] << 3); ST64(ea, c->x[7]); }',       # register offset
                 '{ uint64_t ea = c->sp + 0x10ull; STS64(ea, c->x[7]); }']               # the stack: no mark
        out, st = run(codes)
        self.assertEqual(out, codes)
        self.assertEqual(st, Counter())

    def test_register_work_and_loads_may_stand_between(self):
        out, st = run(codes := ['{ uint64_t ea = c->x[19] + 0x8ull; ST64(ea, c->x[8]); }',
                       'c->x[9] = (uint64_t)(c->x[8] + 0x1ull);',
                       '{ uint64_t ea = c->x[20] + 0x10ull; uint64_t v = LD32(ea); c->x[10] = (uint32_t)(v); }',
                       'c->x[11] = (uint64_t)(ROR64(c->x[19], 60) & 0xfull);',            # reads the base: fine
                       '(void)(subs32(c, (uint32_t)c->x[2], (uint32_t)((uint32_t)c->x[3])));',   # flags only
                       'c->x[8] = (uint64_t)((COND_EQ(c)) ? c->x[9] : (uint64_t)(c->x[10]));',
                       '{ uint64_t ea = c->x[19] + 0x10ull; ST32(ea, (uint32_t)c->x[9]); }',
                       'c->x[12] = (uint64_t)(0ull | 0x1ull);'])                           # after the run: stays
        self.assertEqual(out[0], '{ uint64_t ea = c->x[19] + 0x8ull; STS64(ea, c->x[8]); }')
        self.assertEqual(out[6], '{ uint64_t ea = c->x[19] + 0x10ull; STS32(ea, (uint32_t)c->x[9]); RK_MARK(c->x[19] + 8, 12); }')
        self.assertEqual(out[1:6] + out[7:], codes[1:6] + codes[7:])
        self.assertEqual(st, Counter(shared_mark_runs=1, shared_mark_stores=2))

    def test_what_stops_a_run_between(self):
        first = '{ uint64_t ea = c->x[19] + 0x8ull; ST64(ea, c->x[8]); }'
        last = '{ uint64_t ea = c->x[19] + 0x10ull; ST64(ea, c->x[9]); }'
        for between in ['c->x[19] = (uint64_t)(c->x[19] + 0x10ull);',                      # the base written
                        'c->x[19] = (uint32_t)(c->x[3]);',
                        '__atomic_thread_fence(__ATOMIC_SEQ_CST);',                          # memory order
                        '{ uint64_t ma = c->x[2]; c->x[3] = (uint64_t)(__atomic_load_n((uint64_t *)(uintptr_t)ma, __ATOMIC_ACQUIRE)); }',
                        'rt_sysreg_read(c, 3);',                                            # a call with the Cpu
                        'c->x[3] = (uint64_t)(ldx64(c, c->x[2]));',                          # an exclusive load
                        'if (COND_EQ(c)) (void)subs64(c, c->x[1], c->x[2]); else c->nzcv = 0x0ull;',
                        '{ uint64_t ea = c->sp + 0x10ull; STS64(ea, c->x[7]); }']:          # any other store
            out, st = run([first, between, last])
            self.assertEqual(out, [first, between, last], between)
            self.assertEqual(st, Counter(), between)

    def test_a_patched_site_ends_the_run(self):
        codes = ['{ uint64_t ea = c->x[0] + 0x0ull; ST64(ea, c->x[8]); }',
                 '{ uint64_t ea = c->x[0] + 0x8ull; ST64(ea, c->x[9]); }']
        out, st = run(codes, patched={0x1004: [(0, [0xd503201f])]})
        self.assertEqual(out, codes)
        self.assertEqual(st, Counter())


if __name__ == '__main__':
    unittest.main()
