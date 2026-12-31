#!/usr/bin/env python3
"""Compile one chunk of lifted code for Windows with its rarely run blocks in a section of their own.

    coff_split.py <clang> <flags...> -c <in.c> -o <out.o>      (as clang itself is called; -MD and -MF are passed on)

clang splits a function by the profile (-fsplit-machine-functions) for ELF objects only and refuses it for Windows. What
it writes as text for ELF with Windows' calling convention (target x86_64-w64-windows-gnu-elf) is the code the Windows
target gives, but for the directives around it. So the chunk is compiled to that text, the directives are rewritten as
the Windows target writes them, and the same clang assembles the result.

- Sections: .text.hot.F and the like become COMDATs named as the Windows target names them, so the linker orders them by
  the profile's call graph as before; .text.split.F becomes one of its own, led by F.cold and named to sort behind all other
  code. (Associative with F it would lose its unwind data: lld ties .pdata$<name> to the COMDAT .text$<name> only when
  that has a leading symbol, and drops it otherwise.)
- Unwind data: ELF text has none here. Every function's prologue is read (pushes, the stack's adjustment with or without
  the probe, the saves of xmm6 to xmm15) and described with .seh directives. The split part has an entry of its own with
  the same codes and no prologue, as GCC writes it for a function it partitions: at any address in it the frame is set up.
- Anything not known here: the chunk is compiled the ordinary way, with a line that says so.
"""
import re
import subprocess
import sys
from pathlib import Path

TARGET = ['-target', 'x86_64-w64-windows-gnu-elf', '-fsplit-machine-functions',
          # the prologue at the function's start, where the unwind data describes it (the Windows target does the same)
          '-mllvm', '-enable-shrink-wrap=false']

# A name with other signs than these (the vector calling convention's f@@64) stands in quotes, in a section's name too.
ID = r'"[^"]+"|[A-Za-z_$.][\w$.]*'
DROP = re.compile(r'\s*\.(size|hidden|protected|internal|ident|addrsig|addrsig_sym|file)\b')
SECTION = re.compile(r'\s*\.section\s+("[^"]+"|[^,\s]+)')
TYPE = re.compile(rf'\s*\.type\s+({ID}),@(\w+)')
LABEL = re.compile(rf'({ID}):')
PUSH = re.compile(r'\s+pushq\s+%(\w+)\s*(?:#.*)?$')
SUB = re.compile(r'\s+subq\s+\$(\d+), %rsp\b')
PROBE = re.compile(r'\s+movl\s+\$(\d+), %eax\b')
SAVE = re.compile(r'\s+v?mov(?:aps|apd|dqa|dqu|ups|upd)\s+%xmm(\d+), (\d+)?\(%rsp\)')
KEPT = {'rbx', 'rbp', 'rdi', 'rsi', 'r12', 'r13', 'r14', 'r15'}
KNOWN = re.compile(r'\s*\.(p2align|globl|long|quad|zero|short|byte|asciz|ascii|att_syntax|cg_profile|set|text|data|bss)\b')


class Unknown(Exception):
    pass


def plain(name):
    return name.strip('"')


def quoted(name):
    """name as the assembler takes it."""
    return name if re.fullmatch(r'[A-Za-z_$.][\w$.]*', name) else f'"{name}"'


def prologue(lines, i):
    """The unwind directives of the function whose code starts at lines[i]: [(index of the instruction, directive)] and
    the index behind the prologue. LLVM's order is fixed: pushes, the stack's adjustment, the saves of vector registers."""
    out, n = [], len(lines)

    def code(k):   # the next instruction at or after k; its index
        while k < n and (not lines[k].strip() or lines[k].lstrip().startswith('#')):
            k += 1
        return k
    k = code(i)
    while k < n and (m := PUSH.match(lines[k])):
        # (a push of a register that is not kept is 8 bytes of stack)
        out.append((k, f'.seh_pushreg %{m[1]}' if m[1] in KEPT else '.seh_stackalloc 8'))
        k = code(k + 1)
    end = k
    if k < n and (m := SUB.match(lines[k])):
        out.append((k, f'.seh_stackalloc {m[1]}'))
        end = k = code(k + 1)
    elif k < n and (m := PROBE.match(lines[k])):
        c = code(k + 1)
        s = code(c + 1)
        if c < n and re.match(r'\s+callq\s+___chkstk_ms', lines[c]):
            if not re.match(r'\s+subq\s+%rax, %rsp', lines[s]):
                raise Unknown('a stack probe without its subtraction')
            out.append((s, f'.seh_stackalloc {m[1]}'))
            end = k = code(s + 1)
    if out and out[-1][1].startswith('.seh_stackalloc'):
        while k < n and (m := SAVE.match(lines[k])) and int(m[1]) >= 6:
            out.append((k, f'.seh_savexmm %xmm{m[1]}, {m[2] or 0}'))
            end = k = code(k + 1)
    return out, end


def convert(text):
    """The Windows form of the ELF text; Unknown for what it does not know."""
    lines = text.split('\n')
    out = []
    functions, unique = {}, 0      # function: whether other objects see it
    globl = {plain(m[1]) for m in re.finditer(rf'(?m)^\s*\.globl\s+({ID})', text)}
    for m in re.finditer(rf'(?m)^\s*\.type\s+({ID}),@function', text):
        functions[plain(m[1])] = plain(m[1]) in globl
    codes = {}         # function: its unwind directives
    seh = None         # the function (or split part) whose .seh_proc is open
    entry = {}         # section name: the unique number it was given
    at = {}            # line index: directives behind it
    ends = {}          # line index: '.seh_endprologue' before it
    part, parts = None, []
    i, n = 0, len(lines)

    def close():
        nonlocal seh
        if seh:
            out.append('\t.seh_endproc')
            seh = None
    while i < n:
        l = lines[i]
        if i in ends:
            out.append('\t.seh_endprologue')
            del ends[i]
        if not l.strip() or l.lstrip().startswith('#'):
            out.append(l)
            i += 1
            continue
        if m := SECTION.match(l):
            name = plain(m[1])
            if name == '.note.GNU-stack':
                i += 1
                continue
            if name.startswith('.text'):
                again = False
                if name.startswith('.text.split.'):
                    f = name[len('.text.split.'):]
                    if f not in functions:
                        raise Unknown(f'a split part of an unknown function: {name}')
                    kind, sec, part = f'one_only,{quoted(f + ".cold")}', f'.text$unlikely$split${f}', f
                else:
                    p = re.match(r'\.text(?:\.(hot|unlikely|startup|exit))?\.(.+)$', name)
                    if not p or p[2] not in functions:
                        raise Unknown(f'a code section of an unknown form: {name}')
                    f = p[2]
                    kind, sec, part = f'one_only,{quoted(f)}', f'.text${p[1] + "$" if p[1] else ""}{f}', None
                again = name in entry
                if not again:
                    entry[name] = unique
                    unique += 1
                if part or not again:
                    close()
                out.append(f'\t.section\t{quoted(sec)},"xr",{kind},unique,{entry[name]}')
            elif name.startswith('.rodata') or name.startswith('.data.rel.ro'):
                p = re.match(r'\.rodata\.(?:hot\.|unlikely\.|startup\.|exit\.)?(.+)$', name)
                if p and p[1] in functions:
                    if name not in entry:
                        entry[name] = unique
                        unique += 1
                    out.append(f'\t.section\t.rdata,"dr",associative,{quoted(p[1])},unique,{entry[name]}')
                else:
                    out.append('\t.section\t.rdata,"dr"')
            elif name in ('.data', '.bss') or re.match(r'\.(data|bss)\.', name):
                out.append('\t.data' if name.startswith('.data') else '\t.bss')
            else:
                raise Unknown(f'section {name}')
            i += 1
            continue
        if m := TYPE.match(l):
            if m[2] == 'function':
                f = plain(m[1])
                out.append(f'\t.def\t{quoted(f)};\n\t.scl\t{2 if functions[f] else 3};\n\t.type\t32;\n\t.endef')
            elif m[2] != 'object':
                raise Unknown(l.strip())
            i += 1
            continue
        if DROP.match(l):
            i += 1
            continue
        if l.lstrip().startswith('.prefalign'):
            m = re.match(r'\s*\.prefalign\s+(\d+)', l)
            out.append(f'\t.p2align\t{m[1]}')
            i += 1
            continue
        if (m := LABEL.match(l)) and not m[1].startswith('.L'):
            f = plain(m[1])
            out.append(l)
            i += 1
            if f in functions:
                close()
                sehs, end = prologue(lines, i)
                codes[f] = [d for _, d in sehs]
                if sehs:
                    seh = f
                    out.append(f'.seh_proc {quoted(f)}')
                    at = {k: d for k, d in sehs}
                    ends = {end: 1}
            elif part and f == part + '.cold':
                if codes.get(part) is None:
                    raise Unknown(f'{f} before its function')
                if codes[part]:
                    seh = f
                    out.append(f'.seh_proc {quoted(f)}')
                    out.extend('\t' + d for d in codes[part])
                    out.append('\t.seh_endprologue')
                parts.append(part)
            continue
        if re.match(r'\.Lfunc_end\d+:', l) or re.match(r'\.LBB_END\d+_\d+:', l):
            close()
            out.append(l)
            i += 1
            continue
        if l.lstrip().startswith('.'):
            if not l.startswith('.L') and not KNOWN.match(l):
                raise Unknown(l.strip()[:80])
            out.append(l)
            i += 1
            continue
        if '@' in l.split('#')[0]:
            l = l.replace('@PLT', '', 1)
            if '@' in re.sub(r'"[^"]*"', '', l.split('#')[0]):   # the global offset table, thread storage
                raise Unknown(l.strip()[:80])
        out.append(l)
        if i in at:
            out.append('\t' + at.pop(i))
        i += 1
    close()
    if at or ends:
        raise Unknown('a prologue that did not end')
    for f in parts:   # which function a part belongs to (platform/win32.c plat_code_split_of)
        out.append(f'\t.section\t.rksplt$m,"dr",associative,{quoted(f)},unique,{unique}\n\t.p2align\t2\n'
                   f'\t.long\t{quoted(f)}@IMGREL\n\t.long\t{quoted(f + ".cold")}@IMGREL')
        unique += 1
    return '\n'.join(out)


def main():
    clang, args = sys.argv[1], sys.argv[2:]
    src, obj = args[args.index('-c') + 1], args[args.index('-o') + 1]
    rest = [a for i, a in enumerate(args) if a not in ('-c', '-o') and (not i or args[i - 1] not in ('-c', '-o'))]
    text = Path(obj + '.s')
    why = ''
    if subprocess.run([clang, *TARGET, *rest, *(['-MT', obj] if '-MD' in rest else []), '-S', src, '-o', str(text)]).returncode:
        why = 'the compiler refused it'
    else:
        try:
            text.write_text(convert(text.read_text(encoding='utf-8')), encoding='utf-8', newline='\n')
            if subprocess.run([clang, '-c', str(text), '-o', obj]).returncode:
                why = 'the assembler refused it'
        except Unknown as e:
            why = str(e)
    if why:
        print(f'coff_split: {src} keeps its rare blocks: {why}', flush=True)
        return subprocess.run([clang, *args]).returncode
    text.unlink()
    return 0


if __name__ == '__main__':
    sys.exit(main())
