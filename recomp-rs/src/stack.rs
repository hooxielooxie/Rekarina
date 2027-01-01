//! Stores to the guest stack through another register than sp. A store marks its page for the graphics side (runtime/cpu.h
//! RK_MARK, four instructions), which reads nothing on a guest stack, so the lifter leaves the mark out where the base is sp.
//! A compiler reaches much of a frame through x29 or through a register it made from sp: this finds the registers that hold
//! such an address at each instruction, over the function's own control flow, and takes the marks off the stores through them.
//!
//! A register holds a stack address after `add x, sp, #n`, after a move or an immediate added to one that does, and after a
//! load or store that moves its base on by an immediate. Everything else that writes a register ends it, a call ends the ones
//! AAPCS64 lets the callee change, and where paths meet only what holds on all of them stays. A register added to one
//! says nothing (a loop may walk two buffers with one pointer and their distance), an index that is 32 bits wide or scaled
//! by the element does no harm. Code no path leads to (a landing pad) starts with nothing known.

use crate::lifter::Kind;
use crate::regs;

const CALLER_SAVED: u32 = 0x4007_FFFF; // x0 to x18 and x30
const ALL: u32 = 0x7FFF_FFFF;

/// What an instruction does to the set: the registers it writes, and the one that takes over from another (31: sp).
#[derive(Clone, Copy)]
struct Step {
    kills: u32,
    copy: Option<(u32, u32)>, // (to, from)
}

fn bit(r: u32) -> u32 {
    if r < 31 { 1 << r } else { 0 }
}

/// Registers the lifted text assigns or hands out the address of. The text is what runs, so it decides.
fn written(code: &str) -> u32 {
    let mut m = 0;
    let mut from = 0;
    while let Some(k) = code[from..].find("c->x[") {
        let at = from + k;
        let rest = &code[at + 5..];
        let e = rest.find(']').unwrap_or(0);
        from = at + 5 + e;
        let r: u32 = match rest[..e].parse() {
            Ok(r) => r,
            Err(_) => return ALL,
        };
        let after = rest[e + 1..].trim_start_matches(' ');
        let assigned = after.starts_with('=') && !after.starts_with("==")
            || ["+=", "-=", "|=", "&=", "^=", "*=", "/=", "%=", "<<=", ">>="].iter().any(|o| after.starts_with(o));
        if assigned || code[..at].ends_with('&') {
            m |= bit(r);
        }
    }
    m
}

/// A load or store that writes base plus an immediate back to its base.
fn moves_base(w: u32) -> bool {
    let imm9 = w & 0x3B20_0400 == 0x3800_0400; // one register, pre- or post-index
    let pair = matches!(w & 0x3B80_0000, 0x2880_0000 | 0x2980_0000);
    let many = w & 0xBE80_0000 == 0x0C80_0000 && (w >> 16) & 31 == 31; // LD1 to LD4, ST1 to ST4 by their own size
    imm9 || pair || many
}

fn step(w: u32, kind: Kind, code: &str) -> Step {
    let (d, n, m) = (w & 31, (w >> 5) & 31, (w >> 16) & 31);
    match kind {
        Kind::Bl | Kind::Blr => return Step { kills: CALLER_SAVED, copy: None },
        Kind::Op => {}
        _ => return Step { kills: 0, copy: None },
    }
    if matches!(w & 0xFF80_0000, 0x9100_0000 | 0xD100_0000) && d != 31 {
        return Step { kills: bit(d), copy: Some((d, n)) }; // add or sub, 64 bits, an immediate; n 31 is sp
    }
    if w & 0xFFE0_FFE0 == 0xAA00_03E0 && m != 31 {
        return Step { kills: bit(d), copy: Some((d, m)) }; // mov
    }
    let load_store = w & 0x0A00_0000 == 0x0800_0000;
    if regs::escapes(code) {
        return Step { kills: ALL, copy: None }; // a system call or a helper that may write any of them
    }
    let kills = written(code);
    if load_store && n != 31 && moves_base(w) {
        return Step { kills, copy: Some((n, n)) };
    }
    Step { kills, copy: None }
}

/// Whether a store addresses its base plus an immediate, or an index that cannot be the distance of two buffers.
fn plain_address(w: u32) -> bool {
    if w & 0x3B20_0C00 != 0x3820_0800 {
        return true;
    }
    let (option, scaled) = ((w >> 13) & 7, w & 0x1000 != 0);
    option & 3 == 2 || scaled && (w >> 30 != 0 || w & 0x0480_0000 == 0x0480_0000)
}

/// The store's C without its mark; None for what is no plain store (atomics keep theirs).
fn unmarked(code: &str) -> Option<String> {
    let mut s = code.to_string();
    let mut any = false;
    for bits in ["8", "16", "32", "64", "128"] {
        let (a, b) = (format!(" ST{}(ea", bits), format!(" STS{}(ea", bits));
        if s.contains(&a) {
            s = s.replace(&a, &b);
            any = true;
        }
        let p = format!(" STP{}(ea, ", bits);
        if let Some(k) = s.find(&p) {
            let from = k + p.len();
            let end = from + s[from..].find(");")?;
            let (x, y) = s[from..end].split_once(", ")?;
            let pair = format!(" STS{}(ea, {}); STS{}(ea + {}, {}", bits, x, bits, bits.parse::<u32>().unwrap_or(0) / 8, y);
            s = format!("{}{}{}", &s[..k], pair, &s[end..]);
            any = true;
        }
    }
    if let Some(k) = s.find(" RK_MARK(ea, ") {
        if !s.contains(" STS") {
            return None;
        }
        let end = k + s[k..].find(");")? + 2;
        s = format!("{}{}", &s[..k], &s[end..]);
        any = true;
    }
    any.then_some(s)
}

/// (instruction, its C without the mark) for every store of the function to the guest stack that still marks.
/// words, kinds and codes of each instruction; succ of flow(); known: false where the instruction is not what runs (a patched site).
pub fn unmarked_stores(words: &[u32], ins: &[(Kind, &str)], succ: &[Vec<usize>], known: &dyn Fn(usize) -> bool) -> Vec<(usize, String)> {
    let n = words.len();
    let from_sp = |i: usize| ins[i].0 == Kind::Op && words[i] & 0xFFC0_03E0 == 0x9100_03E0 && words[i] & 31 != 31;
    if !(0..n).any(from_sp) {
        return vec![];
    }
    let steps: Vec<Step> = (0..n)
        .map(|i| if known(i) { step(words[i], ins[i].0, ins[i].1) } else { Step { kills: ALL, copy: None } })
        .collect();
    let mut before: Vec<Option<u32>> = vec![None; n];
    let mut entered = vec![false; n];
    for s in succ.iter().take(n) {
        for &t in s {
            if t < n {
                entered[t] = true;
            }
        }
    }
    let mut work: Vec<usize> = (0..n).rev().filter(|&i| i == 0 || !entered[i]).collect();
    for &i in &work {
        before[i] = Some(0);
    }
    let mut next = 0;
    loop {
        while let Some(i) = work.pop() {
            let s = before[i].unwrap_or(0);
            let e = &steps[i];
            let mut out = s & !e.kills;
            if let Some((to, from)) = e.copy {
                if from == 31 || s & bit(from) != 0 {
                    out |= bit(to);
                }
            }
            for &t in succ[i].iter().filter(|&&t| t < n) {
                let now = match before[t] {
                    Some(b) => b & out,
                    None => out,
                };
                if before[t] != Some(now) {
                    before[t] = Some(now);
                    work.push(t);
                }
            }
        }
        // a loop nothing leads into: nothing known there either
        while next < n && before[next].is_some() {
            next += 1;
        }
        if next == n {
            break;
        }
        before[next] = Some(0);
        work.push(next);
    }
    (0..n)
        .filter(|&i| ins[i].0 == Kind::Op && known(i) && words[i] & 0x0A00_0000 == 0x0800_0000)
        .filter(|&i| {
            let rn = (words[i] >> 5) & 31;
            rn != 31 && before[i].unwrap_or(0) & bit(rn) != 0 && plain_address(words[i])
        })
        .filter_map(|i| unmarked(ins[i].1).map(|c| (i, c)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lifter::Lifter;
    use crate::simd_c::SimdC;

    /// The stores whose mark goes, by instruction, of a straight run of words with these branches (from, to).
    fn run(words: &[u32], branches: &[(usize, usize)]) -> Vec<usize> {
        let l = Lifter { sc: SimdC };
        let ins: Vec<_> = words.iter().enumerate().map(|(i, &w)| l.lift(w, 0x1000 + 4 * i as u64).unwrap()).collect();
        let kc: Vec<(Kind, &str)> = ins.iter().map(|i| (i.kind, i.code.as_str())).collect();
        let mut succ: Vec<Vec<usize>> = (0..words.len()).map(|i| if ins[i].kind == Kind::B || ins[i].kind == Kind::Ret { vec![] } else { vec![i + 1] }).collect();
        for &(a, b) in branches {
            succ[a].push(b);
        }
        succ.push(vec![]);
        let got = unmarked_stores(words, &kc, &succ, &|_| true);
        for (_, c) in &got {
            assert!(!c.contains("RK_MARK") && !c.contains(" ST6") && !c.contains(" ST3") && !c.contains("STP"), "{}", c);
        }
        got.into_iter().map(|(i, _)| i).collect()
    }

    const ADD_X29_SP: u32 = 0x9100_43FD; // add x29, sp, #16
    const STR_X0_X29: u32 = 0xF900_0FA0; // str x0, [x29, #24]
    const BL: u32 = 0x9400_0010;
    const RET: u32 = 0xD65F_03C0;

    #[test]
    fn frame_pointer_across_a_call() {
        assert_eq!(run(&[ADD_X29_SP, STR_X0_X29, BL, STR_X0_X29, RET], &[]), vec![1, 3]);
        assert_eq!(run(&[STR_X0_X29, ADD_X29_SP, RET], &[]), Vec::<usize>::new());
    }

    #[test]
    fn a_register_made_from_sp() {
        // add x8, sp, #64; stp x0, x1, [x8], #16; stp q0, q1, [x8]; bl; str x0, [x8]; ret
        assert_eq!(run(&[0x9101_03E8, 0xA881_0500, 0xAD00_0500, BL, 0xF900_0100, RET], &[]), vec![1, 2]);
        // mov x19, x8 keeps it over the call; an add of a register ends it
        assert_eq!(run(&[0x9101_03E8, 0xAA08_03F3, BL, 0xF900_0260, 0x8B00_0273, 0xF900_0260, RET], &[]), vec![3]);
    }

    #[test]
    fn where_paths_meet() {
        // add x8, sp, #64; cbz x0, 3; mov x8, x1; str x0, [x8]; ret
        let w = [0x9101_03E8, 0xB400_0040, 0xAA01_03E8, 0xF900_0100, RET];
        assert_eq!(run(&w, &[(1, 3)]), Vec::<usize>::new());
        // the same with add x8, sp, #80 on the other path
        let w = [0x9101_03E8, 0xB400_0040, 0x9101_43E8, 0xF900_0100, RET];
        assert_eq!(run(&w, &[(1, 3)]), vec![3]);
    }

    #[test]
    fn indexes() {
        // add x8, sp, #64; str x0, [x8, x9]; str x0, [x8, x9, lsl #3]; str w0, [x8, w9, uxtw #2]; strb w0, [x8, x9]
        assert_eq!(run(&[0x9101_03E8, 0xF829_6900, 0xF829_7900, 0xB829_5900, 0x3829_6900, RET], &[]), vec![2, 3]);
    }

    #[test]
    fn what_a_landing_pad_brings() {
        // add x19, sp, #64; b 4; (nothing leads here) mov x19, x1; nop; str x0, [x19]; ret
        let w = [0x9101_03F3, 0x1400_0003, 0xAA01_03F3, 0xD503_201F, 0xF900_0260, RET];
        assert_eq!(run(&w, &[(1, 4)]), Vec::<usize>::new());
    }

    #[test]
    fn many_registers_and_atomics() {
        // add x8, sp, #64; st1 {v0.4s, v1.4s}, [x8], #32; st1 {v0.4s}, [x8]; stlr x0, [x8]
        let got = run(&[0x9101_03E8, 0x4C9F_A900, 0x4C00_7900, 0xC89F_FD00, RET], &[]);
        assert!(got.starts_with(&[1, 2]) && got.len() <= 3, "{:?}", got);
    }
}
