"""tools/coff_split.py: the ELF text of a split function in the Windows form, and what it refuses.

    python tests/coff_split_test.py [clang]     (with a clang the results are assembled for Windows too)
"""
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'tools'))
import coff_split   # noqa: E402

CLANG = sys.argv.pop(1) if len(sys.argv) > 1 and not sys.argv[1].startswith('-') else None

SPLIT = '''\t.att_syntax
\t.file\t"t.c"
\t.section\t.rodata.cst8,"aM",@progbits,8
\t.p2align\t3, 0x0
.LCPI0_0:
\t.quad\t0x3ff0000000000000
\t.section\t.text.hot.f_1,"ax",@progbits
\t.hidden\tf_1
\t.globl\tf_1
\t.prefalign\t4, .Lfunc_end0, nop
\t.type\tf_1,@function
f_1:                                    # @f_1
# %bb.0:
\tpushq\t%rsi
\tpushq\t%rbx
\tsubq\t$72, %rsp
\tvmovaps\t%xmm7, 48(%rsp)                # 16-byte Spill
\tvmovaps\t%xmm6, 32(%rsp)                # 16-byte Spill
\tmovq\t%rcx, %rsi
\tcmpl\t$7, (%rcx)
\tje\tf_1.cold
.LBB0_1:
\tcallq\tf_2@PLT
\tvmovaps\t32(%rsp), %xmm6
\tvmovaps\t48(%rsp), %xmm7
\taddq\t$72, %rsp
\tpopq\t%rbx
\tpopq\t%rsi
\tretq
.LBB_END0_1:
\t.section\t.text.split.f_1,"ax",@progbits
f_1.cold:                               # %bb.2
\tvmovsd\t.LCPI0_0(%rip), %xmm6
\tcallq\t"slow@@64"
\tjmp\t.LBB0_1
.LBB_END0_2:
\t.size\tf_1.cold, .LBB_END0_2-f_1.cold
\t.section\t.text.hot.f_1,"ax",@progbits
.Lfunc_end0:
\t.size\tf_1, .Lfunc_end0-f_1
\t.section\t".text.unlikely.slow@@64","ax",@progbits
\t.prefalign\t4, .Lfunc_end1, nop
\t.type\t"slow@@64",@function
"slow@@64":
\tpushq\t%rax
\tcallq\tf_2@PLT
\tpopq\t%rax
\tretq
.Lfunc_end1:
\t.size\t"slow@@64", .Lfunc_end1-"slow@@64"
\t.section\t.text.leaf,"ax",@progbits
\t.type\tleaf,@function
leaf:
\tmovl\t%ecx, %eax
\tretq
.Lfunc_end2:
\t.size\tleaf, .Lfunc_end2-leaf
\t.ident\t"clang"
\t.section\t".note.GNU-stack","",@progbits
\t.addrsig
'''


class Convert(unittest.TestCase):
    def setUp(self):
        self.out = coff_split.convert(SPLIT)
        self.lines = [l.split('#')[0].rstrip() for l in self.out.split('\n')]

    def between(self, first, last):
        i = self.lines.index(first)
        return self.lines[i:self.lines.index(last, i) + 1]

    def test_sections(self):
        self.assertIn('\t.section\t.text$hot$f_1,"xr",one_only,f_1,unique,0', self.lines)
        self.assertIn('\t.section\t.text$unlikely$split$f_1,"xr",one_only,f_1.cold,unique,1', self.lines)
        self.assertIn('\t.section\t".text$unlikely$slow@@64","xr",one_only,"slow@@64",unique,2', self.lines)
        self.assertNotIn('@PLT', self.out)
        self.assertNotIn('@progbits', self.out)

    def test_unwind(self):
        codes = ['.seh_pushreg %rsi', '.seh_pushreg %rbx', '.seh_stackalloc 72', '.seh_savexmm %xmm7, 48', '.seh_savexmm %xmm6, 32']
        whole = [l.strip() for l in self.between('.seh_proc f_1', '\t.seh_endproc')]
        self.assertEqual([l for l in whole if l.startswith('.seh')], ['.seh_proc f_1', *codes, '.seh_endprologue', '.seh_endproc'])
        # each code behind its instruction, the prologue's end before the first instruction of the body
        self.assertEqual(whole[whole.index('.seh_stackalloc 72') - 1], 'subq\t$72, %rsp')
        self.assertEqual(whole[whole.index('.seh_endprologue') + 1], 'movq\t%rcx, %rsi')
        part = [l.strip() for l in self.between('.seh_proc f_1.cold', '\t.seh_endproc')]
        self.assertEqual(part[:len(codes) + 2], ['.seh_proc f_1.cold', *codes, '.seh_endprologue'])
        # 8 bytes of stack taken by a push of a register that is not kept
        slow = [l.strip() for l in self.between('.seh_proc "slow@@64"', '\t.seh_endproc')]
        self.assertIn('.seh_stackalloc 8', slow)
        self.assertNotIn('.seh_proc leaf', self.lines)   # no frame, no entry

    def test_parts_table(self):
        i = next(k for k, l in enumerate(self.lines) if '.rksplt$m' in l)
        self.assertEqual(self.lines[i + 2:i + 4], ['\t.long\tf_1@IMGREL', '\t.long\tf_1.cold@IMGREL'])

    def test_unknown(self):
        for bad in ('\tmovq\trt_x@GOTPCREL(%rip), %rax', '\tmovq\t%fs:rt_t@TPOFF, %rax', '\t.weird\t1'):
            with self.assertRaises(coff_split.Unknown):
                coff_split.convert(SPLIT.replace('\tmovq\t%rcx, %rsi', bad))

    @unittest.skipUnless(CLANG, 'no clang given')
    def test_assembles(self):
        with tempfile.TemporaryDirectory() as d:
            s = Path(d) / 't.s'
            s.write_text(self.out, encoding='utf-8', newline='\n')
            r = subprocess.run([CLANG, '-target', 'x86_64-w64-windows-gnu', '-c', str(s), '-o', str(s) + '.o'], capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)


if __name__ == '__main__':
    unittest.main()
