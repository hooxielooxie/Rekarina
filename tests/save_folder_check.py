"""The shared save folder (runtime/save_folder.c) against made-up saves: which side wins at a start, what is kept, that
a Commit reaches the folder, and that a writing cut off halfway is finished at the next start.

Usage: python tests/save_folder_check.py --cc <clang.exe>
"""
import argparse
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
HARNESS = r'''
#include "save_folder.c"
#include <stdarg.h>
void rt_log(const char *fmt, ...) {
    va_list a;
    va_start(a, fmt);
    vprintf(fmt, a);
    va_end(a);
    putchar('\n');
}
// start <profile> <folder>: the start's step, the folder's save swapped in as fs_host.c does. commit <profile> <folder>:
// a Commit has landed in <profile>/save/u.
int main(int argc, char **argv) {
    char root[600], stage[600], old[600];
    if (argc < 4) return 2;
    snprintf(root, sizeof root, "%s/save/u", argv[2]);
    snprintf(stage, sizeof stage, "%s/new", argv[2]);
    snprintf(old, sizeof old, "%s/old", argv[2]);
    save_folder_open(argv[3], argv[2]);
    if (!strcmp(argv[1], "start")) {
        if (save_folder_start(root, stage)) {
            if (plat_fs_kind(root) != PLAT_FS_MISSING && plat_fs_rename(root, old, 0)) return 3;
            if (plat_fs_rename(stage, root, 0)) return 4;
            save_folder_taken();
            puts("TOOK");
        }
    } else {
        save_folder_put(root);
        save_folder_run();
        save_folder_flush();
    }
    return 0;
}
'''
STUBS = r'''
const char *cfg_env(const char *name) { (void)name; return NULL; }   // what platform/win32.c asks of the runtime
int ftrace_on;
void ftrace_ev() {}
'''
FILES = ['account.sav', 'option.sav'] + [f'slot_{n:02d}/{f}' for n in (0, 1) for f in ('caption.sav', 'progress.sav')]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cc', default='clang')
    ap.add_argument('--keep', type=Path, help='build the harness here and leave it')
    cc = ap.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        top = Path(tmp)
        src = top / 'harness.c'
        src.write_text(HARNESS + STUBS, encoding='utf-8')
        exe = top / 'harness.exe'
        run = ROOT / 'runtime'
        plat = run / 'platform' / ('win32.c' if sys.platform == 'win32' else 'linux.c')
        libs = ['-luser32', '-lwinmm', '-lws2_32', '-ladvapi32', '-lbcrypt', '-lole32', '-lshell32', '-ldbghelp'] \
            if sys.platform == 'win32' else ['-lpthread', '-lm', '-ldl']
        subprocess.run([cc.cc, '-std=gnu11', '-O1', '-w', '-ffunction-sections', '-fdata-sections', '-D_CRT_SECURE_NO_WARNINGS', '-D_WIN32_WINNT=0x0A00',
                        f'-I{run}', f'-I{run / "platform"}', src, plat, run / 'platform' / 'common.c', '-o', exe, *libs],
                       check=True)
        return check(top, exe)


def check(top, exe):
    import os
    prof, shared = top / 'profile', top / 'cloud'
    ours = prof / 'save' / 'u'

    def clear():
        import shutil
        for d in (prof, shared):
            shutil.rmtree(d, ignore_errors=True)
            d.mkdir()
        (prof / 'save').mkdir()

    def put(root, mark, at=1_700_000_000):
        for f in FILES:
            p = root / f
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(mark.encode() * 300)
            os.utime(p, (at, at))

    def mark(root):
        got = {(root / f).read_bytes()[:1].decode() if (root / f).exists() else '-' for f in FILES}
        assert len(got) == 1, got
        return got.pop()

    def call(what):
        import shutil
        shutil.rmtree(prof / 'old', ignore_errors=True)
        r = subprocess.run([exe, what, prof, shared], capture_output=True, text=True, encoding='utf-8')
        assert r.returncode == 0, (what, r.returncode, r.stdout, r.stderr)
        assert not (prof / 'new').exists(), 'the stage is left'
        assert not list(shared.rglob('*.tmp')), 'a temporary file is left in the folder'
        return r.stdout

    def kept():
        d = prof / 'save-before-import'
        return sorted(mark(p / 'save') for p in d.iterdir()) if d.exists() else []

    clear()                                      # an empty folder: the game's save goes there
    put(ours, 'a')
    call('start')
    assert (mark(ours), mark(shared), kept()) == ('a', 'a', [])
    assert sorted(p.name for p in shared.iterdir()) == ['account.sav', 'option.sav', 'slot_00', 'slot_01']
    put(ours, 'b')                               # a Commit reaches it
    call('commit')
    assert (mark(shared), kept()) == ('b', [])
    put(shared, 'c')                             # the other device played: its save is taken, nothing to keep
    assert 'TOOK' in call('start')
    assert (mark(ours), mark(shared), kept()) == ('c', 'c', [])
    assert mark(prof / 'old') == 'b'
    assert 'TOOK' not in call('start')           # equal now
    put(ours, 'd')                               # a Commit that never reached the folder: the next start writes it
    call('start')
    assert (mark(ours), mark(shared), kept()) == ('d', 'd', [])
    put(ours, 'e', 1_700_000_500)                # both played, ours later
    put(shared, 'f', 1_700_000_400)
    call('start')
    assert (mark(ours), mark(shared), kept()) == ('e', 'e', ['f'])
    put(ours, 'g', 1_700_000_600)                # both played, the folder's later
    put(shared, 'h', 1_700_000_700)
    assert 'TOOK' in call('start')
    assert (mark(ours), mark(shared), kept()) == ('h', 'h', ['f', 'g'])
    put(shared, 'i')                             # the folder changed while the game ran: kept, the Commit goes there
    put(ours, 'j')
    call('commit')
    assert (mark(ours), mark(shared), kept()) == ('j', 'j', ['f', 'g', 'i'])

    import shutil
    shutil.rmtree(ours)                          # a new playthrough: the folder keeps the earlier save, and gives it not back
    assert 'TOOK' not in call('start')
    assert (ours.exists(), mark(shared)) == (False, 'j')
    put(ours, 'k')
    call('commit')
    assert (mark(shared), kept()) == ('k', ['f', 'g', 'i'])

    clear()                                      # first link of a folder with a save: it is played, ours kept
    put(ours, 'a', 1_700_009_000)
    put(shared, 'b', 1_700_000_000)
    assert 'TOOK' in call('start')
    assert (mark(ours), mark(shared), kept()) == ('b', 'b', ['a'])

    clear()                                      # a PC without a save takes the folder's
    put(shared, 'b')
    assert 'TOOK' in call('start')
    assert (mark(ours), kept()) == ('b', [])

    put(ours, 'c', 1_700_000_100)                # the writing was cut off halfway: the mix does not win by its time
    text = (prof / 'save-folder.txt').read_text(encoding='utf-8')
    call('commit')
    digest = (prof / 'save-folder.txt').read_text(encoding='utf-8').split()[1]
    put(shared, 'b')
    (shared / 'slot_00' / 'progress.sav').write_bytes(b'c' * 300)
    (prof / 'save-folder.txt').write_text(text.replace('going ' + '0' * 16, 'going ' + digest), encoding='utf-8')
    before = len(list((prof / 'save-before-import').iterdir())) if (prof / 'save-before-import').exists() else 0
    call('start')
    assert (mark(ours), mark(shared)) == ('c', 'c')
    assert len(list((prof / 'save-before-import').iterdir())) == before + 1

    (shared / 'slot_01' / 'progress.sav').write_bytes(b'')   # a half-made file: nothing moves
    call('start')
    assert mark(ours) == 'c' and (shared / 'slot_01' / 'progress.sav').stat().st_size == 0
    call('commit')
    assert (shared / 'slot_01' / 'progress.sav').stat().st_size == 0

    shutil.rmtree(shared)                        # the drive is not there: the save stays as it is and comes later
    call('start')
    put(ours, 'z')
    call('commit')
    assert not shared.exists() and mark(ours) == 'z'
    shared.mkdir()
    call('start')
    assert mark(shared) == 'z'

    clear()                                      # another program's files in the folder are left alone
    put(ours, 'a')
    (shared / '.stfolder').mkdir()
    (shared / 'notes.txt').write_text('mine')
    call('start')
    assert (shared / 'notes.txt').read_text() == 'mine' and (shared / '.stfolder').is_dir() and mark(shared) == 'a'
    (ours / 'slot_01' / 'caption.sav').unlink()  # a slot the game deleted goes there too
    (ours / 'slot_01' / 'progress.sav').unlink()
    call('commit')
    assert not (shared / 'slot_01' / 'progress.sav').exists() and (shared / 'slot_00' / 'progress.sav').exists()
    print('save folder: every case passed')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
