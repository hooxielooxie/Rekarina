//! Guest registers across function boundaries: recomp/slim.py (the module text explains the scheme).
//!
//! Every register a function names is a C local. At a call only what the callee may read goes to the Cpu, at a return
//! only what a caller may read, and after a call only what the callee may have changed comes back. The registers the
//! callee has to preserve (X19-X28, D8-D15) are not saved to the guest stack where the function's own save slots are
//! touched by nothing but its saves and restores: the Cpu keeps the caller's value all along.

use std::collections::HashMap;

pub type Set = u64; // X0-X30: bits 0-30, SP: 31, V0-V31: 32-63

pub const SP: Set = 1 << 31;
const fn x(a: u32, b: u32) -> Set {
    ((1u64 << (b + 1)) - 1) & !((1u64 << a) - 1)
}
const fn v(a: u32, b: u32) -> Set {
    x(a, b) << 32
}
/// What AAPCS64 has a callee preserve (V8-V15: their low halves).
pub const CALLEE: Set = x(19, 29) | SP | v(8, 15);
pub const CALLER: Set = !CALLEE;
// Read by whatever an indirect call or a syscall reaches: a host function may ask who called it (x30). A lifted callee says
// itself what it reads. Nothing reads x29 there: it is a callee-saved register as x19 to x28 are, and no function keeps a
// frame record (x29 and x30 on the guest stack) for others to walk; the reports look at the host's stack (runtime/main.c rt_guest_stack).
const FORCED: Set = 1 << 30 | SP;
const X30: Set = 1 << 30;
const IND_IN: Set = x(0, 8) | FORCED | v(0, 7);
pub const IND_RET: Set = x(0, 1) | v(0, 3);
const KEPT: Set = IND_RET | CALLEE; // defined after a call, by AAPCS64
const SVC_IN: Set = x(0, 8) | FORCED;
const SVC_DEF: Set = x(0, 18);
const XREGS: Set = 0xffff_ffff;
const VREGS: Set = !XREGS;
const DROP: Set = x(19, 29) | v(8, 15); // saves that may be left out

#[derive(Default, Clone, Copy, Debug, PartialEq)]
pub struct Eff {
    pub r: Set,
    pub w: Set, // on every path through the instruction
    pub m: Set, // on some path
}

#[inline]
fn word(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn num(t: &[u8], mut i: usize) -> Option<(u32, usize)> {
    let s = i;
    let mut n = 0u32;
    while i < t.len() && t[i].is_ascii_digit() {
        n = n.wrapping_mul(10).wrapping_add((t[i] - b'0') as u32);
        i += 1;
    }
    if i > s {
        Some((n, i))
    } else {
        None
    }
}

/// The top-level arguments of the call whose '(' is at i: (start, end) of each, and the index after ')'.
fn args(t: &[u8], i: usize) -> Option<(Vec<(usize, usize)>, usize)> {
    let mut out = Vec::new();
    let mut depth = 0i32;
    let mut s = i + 1;
    let mut j = i;
    while j < t.len() {
        match t[j] {
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => {
                depth -= 1;
                if depth == 0 {
                    out.push((s, j));
                    return Some((out, j + 1));
                }
            }
            b',' if depth == 1 => {
                out.push((s, j));
                s = j + 1;
            }
            _ => {}
        }
        j += 1;
    }
    None
}

fn int_arg(t: &[u8], a: &[(usize, usize)], k: usize) -> Option<i64> {
    let (s, e) = *a.get(k)?;
    std::str::from_utf8(&t[s..e]).ok()?.trim().parse().ok()
}

/// An assignment follows at i (`=`, or an operator and `=`): 1 plain, 2 compound, 0 none.
fn assigns(t: &[u8], mut i: usize) -> u32 {
    while i < t.len() && t[i] == b' ' {
        i += 1;
    }
    let at = |k: usize| t.get(k).copied().unwrap_or(0);
    if at(i) == b'=' && at(i + 1) != b'=' {
        return 1;
    }
    if b"+-*/%&|^".contains(&at(i)) && at(i + 1) == b'=' {
        return 2;
    }
    if (at(i) == b'<' || at(i) == b'>') && at(i + 1) == at(i) && at(i + 2) == b'=' {
        return 2;
    }
    0
}

/// The registers one instruction's C reads and writes.
pub fn scan(text: &str) -> Result<Eff, String> {
    let t = text.as_bytes();
    let mut e = Eff::default();
    let cond = text.contains("if (");
    let bad = |what: &str| Err(format!("slim: {} in: {}", what, text));
    let mut i = 0;
    while i < t.len() {
        if !word(t[i]) {
            i += 1;
            continue;
        }
        let s = i;
        while i < t.len() && word(t[i]) {
            i += 1;
        }
        let id = &text[s..i];
        if id == "c" && t[i..].starts_with(b"->") {
            let j = i + 2;
            let (reg, after, vec) = if t[j..].starts_with(b"x[") || t[j..].starts_with(b"v[") {
                match num(t, j + 2) {
                    Some((n, k)) if k < t.len() && t[k] == b']' => (n + if t[j] == b'v' { 32 } else { 0 }, k + 1, t[j] == b'v'),
                    _ => return bad("a register index"),
                }
            } else if t[j..].starts_with(b"sp") && !word(t.get(j + 2).copied().unwrap_or(0)) {
                (31, j + 2, false)
            } else {
                i = j;
                continue;
            };
            let bit = 1u64 << reg;
            let addr = s > 0 && t[s - 1] == b'&';
            i = after;
            if addr {
                // ((sa64 *)&c->v[6])[1]: a lane, read or written (which keeps the others)
                if !vec {
                    return bad("the address of a general register");
                }
                e.r |= bit;
                if t[i..].starts_with(b")[") {
                    let mut k = i + 2;
                    while k < t.len() && t[k] != b']' {
                        k += 1;
                    }
                    if assigns(t, k + 1) != 0 {
                        e.w |= bit; // surely written, with the old value (in e.r) as part of the new one
                        e.m |= bit;
                    }
                }
                continue;
            }
            match assigns(t, i) {
                0 => e.r |= bit,
                1 => {
                    e.w |= bit;
                    e.m |= bit;
                }
                _ => {
                    e.r |= bit;
                    e.w |= bit;
                    e.m |= bit;
                }
            }
            continue;
        }
        if i >= t.len() || t[i] != b'(' {
            continue;
        }
        let vecname = id.starts_with("sl_")
            || id.starts_with("sv_")
            || id.starts_with("fp_")
            || id.starts_with("FP_")
            || id.starts_with("SV_")
            || matches!(id, "VS8" | "VS16" | "VS32" | "VS64" | "VSF32" | "VSF64" | "VHI64" | "VREG" | "VQ" | "VW");
        if !vecname {
            continue;
        }
        let (a, end) = match args(t, i) {
            Some(x) => x,
            None => return bad("an open call"),
        };
        let n = |k: usize| int_arg(t, &a, k);
        let reg = |k: usize| -> Result<Set, String> {
            match n(k) {
                Some(r) if (0..32).contains(&r) => Ok(1u64 << (32 + r)),
                _ => Err(format!("slim: argument {} of {} in: {}", k, id, text)),
            }
        };
        let run = |k: usize, cnt: i64| -> Result<Set, String> {
            let r = n(k).ok_or_else(|| format!("slim: argument {} of {} in: {}", k, id, text))?;
            Ok((0..cnt).fold(0, |s, j| s | 1u64 << (32 + ((r + j) & 31))))
        };
        let iv = |k: usize| n(k).ok_or_else(|| format!("slim: argument {} of {} in: {}", k, id, text));
        let (mut r, mut w) = (0, 0);
        match id {
            "VS8" | "VS16" | "VS32" | "VS64" | "VSF32" | "VSF64" | "VHI64" => r = reg(0)?,
            "VREG" => r = reg(1)?,
            "VQ" => r = reg(2)?,
            "VW" => w = reg(2)?,
            "SV_FOP_S" | "SV_FOP_D" => w = reg(2)?,
            "FP_SETS" | "FP_SETD" => w = reg(0)?,
            "fp_op_s" | "fp_op_d" => {
                w = reg(2)?;
                r = reg(3)? | reg(4)?;
            }
            "fp_fma_s" | "fp_fma_d" => {
                w = reg(3)?;
                r = reg(4)? | reg(5)? | reg(6)?;
            }
            "sl_gen" => {
                w = reg(4)?;
                r = w | reg(8)? | if iv(11)? >= 0 { reg(11)? } else { 0 };
            }
            "sl_addlp" => {
                w = reg(5)?;
                r = reg(6)? | if iv(2)? != 0 { w } else { 0 };
            }
            "sl_dot" => {
                w = reg(3)?;
                r = w | reg(4)? | reg(5)?;
            }
            "sl_across" => {
                w = reg(5)?;
                r = reg(6)?;
            }
            "sl_pmull64" => {
                w = reg(2)?;
                r = reg(3)? | reg(4)?;
            }
            "sv_fred_s" => {
                w = reg(2)?;
                r = reg(3)?;
            }
            "sv_fcvtl" => {
                w = reg(3)?;
                r = reg(4)?;
            }
            "sv_fcvtn" => {
                w = reg(4)?;
                r = reg(5)? | if iv(2)? != 0 { w } else { 0 };
            }
            "sv_tbl" => {
                w = reg(4)?;
                r = run(5, iv(2)? + 1)? | reg(6)? | if iv(3)? != 0 { w } else { 0 };
            }
            "sv_aes" => {
                w = reg(2)?;
                r = w | reg(3)?;
            }
            "sv_sha1hash" | "sv_sha256hash" | "sv_sha_misc" => {
                w = reg(2)?;
                r = w | reg(3)? | reg(4)?;
            }
            "sl_ldm" => w = run(5, iv(3)? + iv(4)? - 1)?,
            "sl_stm" => r = run(5, iv(3)? + iv(4)? - 1)?,
            "sl_lds" => {
                w = run(4, iv(2)?)?;
                r = w;
            }
            "sl_sts" => r = run(4, iv(2)?)?,
            "sl_ldr" => w = run(4, iv(3)?)?,
            _ => return bad("an unknown vector helper"),
        }
        e.r |= r;
        e.w |= w;
        e.m |= w;
        if id.starts_with("VS") || id == "VREG" || id == "VQ" || id == "VHI64" {
            // VHI64(10) = ...: one lane is written, the others stay part of the value
            if assigns(t, end) != 0 {
                e.w |= r;
                e.m |= r;
            }
            // VREG(vf32, 16)[2] = ...
            if t.get(end) == Some(&b'[') {
                let mut k = end;
                while k < t.len() && t[k] != b']' {
                    k += 1;
                }
                if assigns(t, k + 1) != 0 {
                    e.w |= r;
                    e.m |= r;
                }
            }
        }
        i += 1; // the arguments are scanned in turn (nested forms)
    }
    if cond {
        e.w = 0;
    }
    Ok(e)
}

// ------------------------------------------------------------------------------------------ the guest stack frame

/// What an instruction does to the stack frame: offsets from the current SP or X29.
#[derive(Default, Debug, PartialEq)]
struct Mem {
    fp_base: bool,                     // through X29, else SP
    acc: Vec<(i64, i64, u32, bool)>,   // (offset from the base, bytes, register whose whole value moves (99 none), store)
    taken: Vec<(bool, i64)>,           // (X29, offset): an address in the frame goes into a register or an operation
    wild: bool,                        // an access of unknown extent through the base
    new_sp: Option<Option<(bool, i64)>>, // SP written: base and offset, or unknown
    new_fp: Option<Option<(bool, i64)>>,
}

fn imm(s: &str) -> Option<i64> {
    let s = s.trim().trim_end_matches("ull");
    if let Some(h) = s.strip_prefix("0x") {
        i64::from_str_radix(h, 16).ok()
    } else {
        s.parse().ok()
    }
}

/// `c->sp`, `c->sp + 0x10ull`, `c->x[29] - 8`: (X29, offset).
fn frame_expr(s: &str) -> Option<(bool, i64)> {
    let s = s.trim();
    let (fp, rest) = if let Some(r) = s.strip_prefix("c->sp") {
        (false, r)
    } else if let Some(r) = s.strip_prefix("c->x[29]") {
        (true, r)
    } else {
        return None;
    };
    if rest.is_empty() {
        return Some((fp, 0));
    }
    if let Some(r) = rest.strip_prefix(" + ") {
        return imm(r).map(|v| (fp, v));
    }
    if let Some(r) = rest.strip_prefix(" - ") {
        return imm(r).map(|v| (fp, -v));
    }
    None
}

fn reg_of(s: &str) -> u32 {
    let s = s.trim();
    if let Some(r) = s.strip_prefix("c->x[").and_then(|r| r.strip_suffix(']')) {
        return r.parse().unwrap_or(99);
    }
    if let Some(r) = s.strip_prefix("VS64(").and_then(|r| r.strip_suffix(')')) {
        return r.parse::<u32>().map(|r| r + 32).unwrap_or(99);
    }
    99
}

fn frame_reads(s: &str) -> bool {
    s.contains("c->sp") || s.contains("c->x[29]")
}

/// The frame use of one instruction, None when it names neither SP nor X29.
fn mem(text: &str) -> Option<Mem> {
    if !frame_reads(text) {
        return None;
    }
    let mut m = Mem::default();
    let t = text.trim();
    // any mention not understood below counts as the address of the register's own offset going elsewhere
    let whole = |m: &mut Mem| {
        if t.contains("c->sp") {
            m.taken.push((false, 0));
        }
        if t.contains("c->x[29]") {
            m.taken.push((true, 0));
        }
    };
    let assign = |st: &str| -> Option<(u32, String)> {
        let (l, r) = st.split_once(" = ")?;
        let d = match l.trim() {
            "c->sp" => 31,
            "c->x[29]" => 29,
            l => reg_of(l),
        };
        if d == 99 {
            return None;
        }
        let mut r = r.trim().trim_end_matches(';').to_string();
        for c in ["(uint64_t)(", "(uint32_t)("] {
            if r.starts_with(c) && r.ends_with(')') && balanced(&r[c.len()..r.len() - 1]) {
                r = r[c.len()..r.len() - 1].to_string();
                if c == "(uint32_t)(" && frame_reads(&r) {
                    return None;
                }
            }
        }
        Some((d, r))
    };
    if !t.starts_with("{ uint64_t ea = ") {
        if let Some((d, r)) = assign(t) {
            if !t[..t.len() - 1].contains(';') {
                let e = frame_expr(&r);
                if d == 31 || d == 29 {
                    if e.is_none() && frame_reads(&r) {
                        whole(&mut m);
                    }
                    if d == 31 {
                        m.new_sp = Some(e);
                    } else {
                        m.new_fp = Some(e);
                    }
                    return Some(m);
                }
                if let Some(e) = e {
                    m.taken.push(e);
                    return Some(m);
                }
            }
        }
        whole(&mut m);
        if writes(t, "c->sp") {
            m.new_sp = Some(None);
        }
        if writes(t, "c->x[29]") {
            m.new_fp = Some(None);
        }
        return Some(m);
    }
    let inner = t["{ ".len()..].trim_end_matches('}').trim();
    let mut base: Option<(bool, i64)> = None;
    let mut vals: HashMap<String, (i64, bool)> = HashMap::new(); // a, b, v: the loaded 8 bytes' offset
    for (k, st) in inner.split(';').enumerate() {
        let st = st.trim();
        if st.is_empty() {
            continue;
        }
        if k == 0 {
            let ex = &st["uint64_t ea = ".len()..];
            base = frame_expr(ex);
            if base.is_none() && frame_reads(ex) {
                // an index added to the frame address
                for (n, fp) in [("c->sp", false), ("c->x[29]", true)] {
                    if ex.contains(n) {
                        m.taken.push((fp, 0));
                    }
                }
            }
            if let Some(b) = base {
                m.fp_base = b.0;
            }
            continue;
        }
        if st.starts_with("RK_MARK(") {
            continue;
        }
        let b = base.map(|b| b.1);
        // stores: STS64(ea, v), STS64(ea + 8, v), STP64(ea, v, w), ST32(ea, v)
        if st.starts_with("ST") && st.contains("(ea") {
            let p = st.find('(').unwrap();
            let name = &st[..p];
            let digits = name.trim_start_matches(|c: char| !c.is_ascii_digit());
            if let (Ok(bits), Some((a, _))) = (digits.parse::<i64>(), args(st.as_bytes(), p)) {
                let part = |k: usize| st[a[k].0..a[k].1].trim();
                let off = if part(0) == "ea" { Some(0) } else { part(0).strip_prefix("ea + ").and_then(imm) };
                if let Some(off) = off {
                    for (j, _) in a.iter().enumerate().skip(1) {
                        let o = off + (j as i64 - 1) * bits / 8;
                        let r = if bits == 64 { reg_of(part(j)) } else { 99 };
                        if frame_reads(part(j)) && base.is_some() && r != 29 {
                            m.taken.push((part(j).contains("c->x[29]"), 0));
                        }
                        if base.is_none() && frame_reads(part(j)) {
                            m.taken.push((part(j).contains("c->x[29]"), 0));
                        }
                        if let Some(b) = b {
                            m.acc.push((b + o, bits / 8, r, true));
                        }
                    }
                    continue;
                }
            }
            m.wild |= base.is_some();
            continue;
        }
        if let Some((d, r)) = assign(st) {
            if d == 31 || d == 29 {
                let e = if r == "ea" {
                    Some(base)
                } else if let Some(o) = r.strip_prefix("ea + ").and_then(imm) {
                    Some(base.map(|b| (b.0, b.1 + o)))
                } else if let Some(o) = r.strip_prefix("ea - ").and_then(imm) {
                    Some(base.map(|b| (b.0, b.1 - o)))
                } else {
                    frame_expr(&r).map(Some)
                };
                if let Some(e) = e {
                    if d == 31 {
                        m.new_sp = Some(e);
                    } else {
                        m.new_fp = Some(e);
                    }
                    continue;
                }
                if d == 31 {
                    m.new_sp = Some(None);
                } else {
                    m.new_fp = Some(None);
                }
                if let Some(&(o, _)) = vals.get(&r) {
                    set_load(&mut m, o, d);
                }
                continue;
            }
            if let Some(&(o, _)) = vals.get(&r) {
                set_load(&mut m, o, d);
                continue;
            }
        }
        // loads: `uint64_t a = LD64(ea), b = LD64(ea + 8)`, `uint64_t v = LD32(ea)`, `u128 a = LD128(ea), b = ..`,
        // `c->v[0] = LD32(ea)`
        if let Some(b) = b {
            let mut left = st.to_string();
            let mut at = 0;
            while let Some(p) = st[at..].find("LD") {
                let p = at + p;
                let q = match st[p..].find('(') {
                    Some(q) => p + q,
                    None => break,
                };
                if let (Ok(bits), Some((a, end))) = (st[p + 2..q].parse::<i64>(), args(st.as_bytes(), q)) {
                    let part = st[a[0].0..a[0].1].trim();
                    let off = if part == "ea" { Some(0) } else { part.strip_prefix("ea + ").and_then(imm) };
                    if let Some(off) = off {
                        m.acc.push((b + off, bits / 8, 99, false));
                        left = left.replacen(&st[p..end], "", 1);
                        if bits == 64 {
                            // the name it goes to
                            let pre = st[..p].trim_end();
                            if let Some(pre) = pre.strip_suffix('=') {
                                let pre = pre.trim_end();
                                let nm = pre.rsplit(|c: char| c == ' ' || c == ',').next().unwrap_or("");
                                if let Some(r) = nm.strip_prefix("c->v[").and_then(|r| r.strip_suffix(']')) {
                                    if st[end..].trim().is_empty() {
                                        m.acc.last_mut().unwrap().2 = r.parse::<u32>().map(|r| r + 32).unwrap_or(99);
                                    }
                                } else {
                                    vals.insert(nm.to_string(), (b + off, true));
                                }
                            }
                        }
                        at = end;
                        continue;
                    }
                }
                at = p + 2;
            }
            if has_word(&left, "ea") {
                m.wild = true;
            }
            if let Some((l, r)) = st.split_once(" = ") {
                if let Some(d) = l.trim().strip_prefix("c->v[").and_then(|r| r.strip_suffix(']')) {
                    if let Some(&(o, _)) = vals.get(r.trim()) {
                        set_load(&mut m, o, d.parse::<u32>().map(|r| r + 32).unwrap_or(99));
                    }
                }
            }
        }
        if frame_reads(st) {
            for (n, fp) in [("c->sp", false), ("c->x[29]", true)] {
                if st.contains(n) {
                    m.taken.push((fp, 0));
                }
                if writes(st, n) {
                    if fp {
                        m.new_fp = Some(None);
                    } else {
                        m.new_sp = Some(None);
                    }
                }
            }
        }
    }
    Some(m)
}

fn set_load(m: &mut Mem, off: i64, reg: u32) {
    for a in m.acc.iter_mut() {
        if a.0 == off && !a.3 && a.1 == 8 {
            a.2 = reg;
        }
    }
}

fn balanced(s: &str) -> bool {
    let mut d = 0;
    for c in s.bytes() {
        if c == b'(' {
            d += 1;
        } else if c == b')' {
            d -= 1;
            if d < 0 {
                return false;
            }
        }
    }
    d == 0
}

fn writes(t: &str, reg: &str) -> bool {
    let mut at = 0;
    while let Some(p) = t[at..].find(reg) {
        let e = at + p + reg.len();
        if assigns(t.as_bytes(), e) != 0 {
            return true;
        }
        at = e;
    }
    false
}

fn has_word(s: &str, w: &str) -> bool {
    let b = s.as_bytes();
    let mut at = 0;
    while let Some(p) = s[at..].find(w) {
        let i = at + p;
        if (i == 0 || !word(b[i - 1])) && (i + w.len() == b.len() || !word(b[i + w.len()])) {
            return true;
        }
        at = i + w.len();
    }
    false
}

// ---------------------------------------------------------------------------------------------- facts of a function

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum End {
    Flow,
    Call(u64),
    Indirect,
    Full, // a host function, a patched site: everything is stored and read back
    Svc,
    Ret,
    Trap,
    Tail(u64),
    TailNoReturn(u64), // to a function that never returns
    TailIndirect,
    Table, // a resolved jump table: its default never runs
}

#[derive(Clone, Debug)]
pub struct Block {
    pub last: u32, // index of its last instruction, the one of `end`
    pub r: Set,    // read before written in it (a clean save's register is in `save` instead)
    pub w: Set,
    pub m: Set,
    pub save: Set,
    pub restore: Set,
    pub end: End,
    pub exit: bool, // a patched site that may leave the function
    pub site: bool, // a patched site with a call: `if (rt_patch_on[..]) { .. call .. } else { .. }`, a block of its own
    pub lm: Set,    // what its last instruction may write
    pub succ: Vec<u32>,
}

#[derive(Clone, Debug, Default)]
pub struct Facts {
    pub old: bool,          // keeps its registers as recomp/regs.py has them; everything crosses its calls
    pub blocks: Vec<Block>,
    pub reads: Set,         // by an old function's text, or by the patched sites that hold the targets
    pub targets: Vec<u64>,  // of an old function's or a patched site's direct calls and jumps
    pub named: Set,
    pub pure_: Set,         // callee-saved registers whose save slots only its saves and restores touch
    pub sp_ok: bool,        // SP is back where it was at every exit
}

/// What gen.py's function() knows of one instruction (index n: the end of the function).
pub struct Ins<'a> {
    pub text: &'a str, // its C, with sync markers
    pub end: End,
    pub exit: bool,
}

fn patched_call(i: &Ins) -> bool {
    i.end == End::Full && i.text.contains("rt_patch_on[")
}

pub fn facts(ins: &[Ins], succ: &[Vec<usize>], targets: Vec<u64>, old: bool) -> Result<Facts, String> {
    let n = ins.len();
    if old {
        let (mut named, mut reads) = (0, CALLEE);
        for i in ins {
            let e = scan(i.text)?;
            named |= e.r | e.m;
            reads |= e.r;
        }
        return Ok(Facts { old, targets, named, reads, ..Default::default() });
    }
    let eff: Vec<Eff> = ins.iter().map(|i| scan(i.text)).collect::<Result<_, _>>()?;
    let mems: Vec<Option<Mem>> = ins.iter().map(|i| mem(i.text)).collect();
    // SP and X29 as offsets from SP at the entry: forward, None unknown.
    type St = (Option<i64>, Option<i64>);
    let mut st: Vec<Option<St>> = vec![None; n];
    st[0] = Some((Some(0), None));
    let mut work = vec![0usize];
    let at = |s: St, b: (bool, i64)| -> Option<i64> { (if b.0 { s.1 } else { s.0 }).map(|v| v + b.1) };
    while let Some(i) = work.pop() {
        let s = st[i].unwrap();
        let mut o = s;
        if let Some(m) = &mems[i] {
            if let Some(e) = m.new_sp {
                o.0 = e.and_then(|e| at(s, e));
            }
            if let Some(e) = m.new_fp {
                o.1 = e.and_then(|e| at(s, e));
            }
        }
        for &k in &succ[i] {
            let new = match st[k] {
                None => o,
                Some(p) => (if p.0 == o.0 { p.0 } else { None }, if p.1 == o.1 { p.1 } else { None }),
            };
            if st[k] != Some(new) {
                st[k] = Some(new);
                work.push(k);
            }
        }
    }
    let mut sp_ok = true;
    let mut named = 0;
    let mut whole = false; // some access may reach any slot
    let mut acc: Vec<(usize, i64, i64, u32, bool)> = Vec::new();
    let mut taken: Vec<i64> = Vec::new();
    for i in 0..n {
        named |= eff[i].r | eff[i].m;
        let s = match st[i] {
            Some(s) => s,
            None => continue,
        };
        if let Some(m) = &mems[i] {
            for &(fp, o) in &m.taken {
                if let Some(o) = at(s, (fp, o)) {
                    taken.push(o);
                } else if !fp {
                    whole = true;
                }
            }
            for &(o, b, r, w) in &m.acc {
                match at(s, (m.fp_base, o)) {
                    Some(o) => acc.push((i, o, b, r, w)),
                    None if !m.fp_base => whole = true,
                    None => {}
                }
            }
            if m.wild {
                match at(s, (m.fp_base, 0)) {
                    Some(_) => whole = true,
                    None if !m.fp_base => whole = true,
                    None => {}
                }
            }
        }
        if (matches!(ins[i].end, End::Ret | End::Tail(_) | End::TailIndirect) || ins[i].exit) && s.0 != Some(0) {
            sp_ok = false;
        }
    }
    // The save slot of each callee-saved register: the first store of the register to the frame.
    let mut slot: HashMap<u32, i64> = HashMap::new();
    if !whole {
        for &(_, o, b, r, w) in &acc {
            if w && b == 8 && r < 64 && (1u64 << r) & (DROP | X30) != 0 && o < 0 {
                slot.entry(r).or_insert(o);
            }
        }
    }
    let mut pure_ = 0;
    let mut save = vec![0 as Set; n];
    let mut restore = vec![0 as Set; n];
    for (&r, &s) in &slot {
        if taken.iter().any(|&o| s <= o && o < s + 8) {
            continue;
        }
        if acc.iter().any(|&(_, o, b, ar, _)| o < s + 8 && s < o + b && !(o == s && b == 8 && ar == r)) {
            continue;
        }
        pure_ |= 1u64 << r;
    }
    for &(i, o, b, r, w) in &acc {
        if b == 8 && r < 64 && pure_ >> r & 1 != 0 && slot[&r] == o {
            if w {
                save[i] |= 1 << r;
            } else {
                restore[i] |= 1 << r;
            }
        }
    }
    // On every path a save comes before a restore, and before the register's first write.
    let mut state: Vec<Option<(Set, Set)>> = vec![None; n]; // (maybe written, surely saved)
    state[0] = Some((0, 0));
    let mut work = vec![0usize];
    let mut badr = 0;
    while let Some(i) = work.pop() {
        let (mut m, mut sv) = state[i].unwrap();
        badr |= save[i] & m | restore[i] & !sv;
        m = (m | eff[i].m) & !restore[i];
        sv |= save[i];
        for &k in &succ[i] {
            let new = match state[k] {
                None => (m, sv),
                Some(p) => (p.0 | m, p.1 & sv),
            };
            if state[k] != Some(new) {
                state[k] = Some(new);
                work.push(k);
            }
        }
    }
    pure_ &= !badr;
    for i in 0..n {
        save[i] &= pure_;
        restore[i] &= pure_;
    }
    // Blocks: cut at jump targets and after sites, saves and restores.
    let mut lead = vec![false; n + 1];
    lead[0] = true;
    for i in 0..n {
        let flow = ins[i].end == End::Flow && succ[i].len() == 1 && succ[i][0] == i + 1;
        if !flow {
            for &s in &succ[i] {
                lead[s] = true;
            }
        }
        if !flow || save[i] | restore[i] != 0 {
            lead[i + 1] = true;
        }
        if patched_call(&ins[i]) {
            lead[i] = true;
            lead[i + 1] = true;
        }
    }
    let mut of = vec![0u32; n];
    let mut blocks: Vec<Block> = Vec::new();
    for i in 0..n {
        if lead[i] {
            blocks.push(Block { last: 0, r: 0, w: 0, m: 0, save: 0, restore: 0, end: End::Flow, exit: false, site: false, lm: 0, succ: Vec::new() });
        }
        of[i] = blocks.len() as u32 - 1;
        let b = blocks.last_mut().unwrap();
        b.r |= (eff[i].r & !save[i]) & !b.w;
        b.save |= save[i];
        b.restore |= restore[i];
        b.w |= eff[i].w;
        b.m |= eff[i].m;
        b.last = i as u32;
        b.end = ins[i].end;
        b.exit = ins[i].exit;
        b.site = patched_call(&ins[i]);
        b.lm = eff[i].m;
    }
    for b in blocks.iter_mut() {
        b.succ = succ[b.last as usize].iter().map(|&s| of[s]).collect();
    }
    let reads = ins.iter().zip(&eff).filter(|(i, _)| i.end == End::Full).fold(0, |s, (_, e)| s | e.r);
    Ok(Facts { old, blocks, targets, named, reads, pure_, sp_ok })
}

// ----------------------------------------------------------------------------------------------- the whole module

/// The functions no path leaves by a return or a jump out: what follows a call to one never runs (the compiler puts
/// other code there, with another stack frame). Read from the words alone: words(a), a branch register's table and
/// the patched sites; whatever is unclear counts as a return.
pub fn no_return(
    fns: &[(u64, u64)],
    word: &dyn Fn(u64) -> u32,
    table: &dyn Fn(u64) -> Option<Vec<u64>>,
    patched: &dyn Fn(u64) -> bool,
    known: &std::collections::HashSet<u64>,
) -> std::collections::HashSet<u64> {
    let index: HashMap<u64, usize> = fns.iter().enumerate().map(|(i, f)| (f.0, i)).collect();
    let mut returns = vec![false; fns.len()];
    let mut callers: Vec<Vec<u32>> = vec![Vec::new(); fns.len()];
    let sx = |v: u32, b: u32| -> i64 { ((v as i64) << (64 - b)) >> (64 - b) };
    let eval = |k: usize, returns: &[bool]| -> bool {
        let (lo, hi) = fns[k];
        let mut seen = vec![false; ((hi - lo) / 4) as usize];
        let mut work = vec![lo];
        let mut out = false;
        while let Some(a) = work.pop() {
            let mut a = a;
            loop {
                if a >= hi {
                    match index.get(&a) {
                        Some(&t) => out |= returns[t],
                        None => out = true,
                    }
                    break;
                }
                let i = ((a - lo) / 4) as usize;
                if seen[i] {
                    break;
                }
                seen[i] = true;
                if patched(a) {
                    out = true;
                }
                let w = word(a);
                let mut go = |t: u64, work: &mut Vec<u64>| {
                    if lo <= t && t < hi {
                        work.push(t);
                    } else {
                        out |= index.get(&t).map_or(true, |&t| returns[t]);
                    }
                };
                if w >> 26 == 0b000101 {
                    go(a.wrapping_add((sx(w & 0x3ff_ffff, 26) * 4) as u64), &mut work);
                    break;
                }
                if w >> 26 == 0b100101 {
                    let t = a.wrapping_add((sx(w & 0x3ff_ffff, 26) * 4) as u64);
                    if index.get(&t).map_or(false, |&t| !returns[t]) {
                        break;
                    }
                } else if w & 0xff00_0010 == 0x5400_0000 || w & 0x7e00_0000 == 0x3400_0000 {
                    go(a.wrapping_add((sx(w >> 5 & 0x7_ffff, 19) * 4) as u64), &mut work);
                } else if w & 0x7e00_0000 == 0x3600_0000 {
                    go(a.wrapping_add((sx(w >> 5 & 0x3fff, 14) * 4) as u64), &mut work);
                } else if w >> 25 == 0b1101011 {
                    let opc = w >> 21 & 0xf;
                    if opc == 1 || opc == 9 {
                        // BLR and its authenticated forms: a call
                    } else if opc == 0 || opc == 8 {
                        match table(a) {
                            Some(ts) => {
                                for t in ts {
                                    go(t, &mut work);
                                }
                            }
                            None => out = true,
                        }
                        break;
                    } else {
                        out = true;
                        break;
                    }
                } else if w & 0xffe0_001f == 0xd420_0000 || w >> 16 == 0 {
                    break; // BRK, UDF
                }
                a += 4;
            }
        }
        out
    };
    for k in 0..fns.len() {
        let mut c = Vec::new();
        let (lo, hi) = fns[k];
        let mut a = lo;
        while a < hi {
            let w = word(a);
            let t = if w >> 26 & 0x1f == 0b00101 {
                Some(a.wrapping_add((sx(w & 0x3ff_ffff, 26) * 4) as u64))
            } else if w & 0xff00_0010 == 0x5400_0000 || w & 0x7e00_0000 == 0x3400_0000 {
                Some(a.wrapping_add((sx(w >> 5 & 0x7_ffff, 19) * 4) as u64))
            } else if w & 0x7e00_0000 == 0x3600_0000 {
                Some(a.wrapping_add((sx(w >> 5 & 0x3fff, 14) * 4) as u64))
            } else {
                None
            };
            if let Some(&t) = t.as_ref().and_then(|t| index.get(t)) {
                c.push(t);
            }
            a += 4;
        }
        if let Some(&t) = index.get(&hi) {
            c.push(t);
        }
        c.sort_unstable();
        c.dedup();
        for t in c {
            callers[t].push(k as u32);
        }
    }
    let mut queued = vec![true; fns.len()];
    let mut work: Vec<u32> = (0..fns.len() as u32).collect();
    while let Some(k) = work.pop() {
        let k = k as usize;
        queued[k] = false;
        if !returns[k] && !known.contains(&fns[k].0) && eval(k, &returns) {
            returns[k] = true;
            for &c in &callers[k] {
                if !queued[c as usize] && !returns[c as usize] {
                    queued[c as usize] = true;
                    work.push(c);
                }
            }
        }
    }
    fns.iter().zip(&returns).filter(|(_, r)| !**r).map(|(f, _)| f.0).collect()
}

pub struct Module {
    pub index: HashMap<u64, usize>,
    pub facts: Vec<Facts>,
    pub live: Vec<Set>,  // may be read before it is written, from the entry
    pub soft: Vec<Set>,  // the same, but only as an argument an indirect call might take
    pub must: Vec<Set>,  // written on every way to a return
    pub may: Vec<Set>,   // the Cpu's copy may change
    pub clob: Vec<Set>,  // callee-saved registers not given back
    pub touch: Vec<Set>, // callee-saved registers whose Cpu copy changes inside
    pub ret: Vec<Set>,   // may be read after a return
    pub check: bool,
}

/// The registers block b's saves read for real: those whose save slot does not give them back at every exit.
fn reads(b: &Block, proven: Set) -> Set {
    b.r | b.save & !proven
}

impl Module {
    fn callee(&self, t: u64) -> usize {
        self.index[&t]
    }

    /// Live registers at the start of each block, and after each block's end: those an instruction reads, then those
    /// that only an indirect call might take as arguments. After a call AAPCS64 defines the results and what the
    /// callee preserves: a read of another register the callee may have written is a read of what the callee left there
    /// (it is stored at the callee's return), never of a value from before the call.
    ///
    /// The return address is no callee-saved register: every call of the function writes it. Its save and restore go where
    /// nothing reads x30 between the restore and the exit (a host function jumped to does, a return does not).
    fn liveness(&self, k: usize, ret: Set) -> (Vec<Set>, Vec<Set>, Vec<Set>, Vec<Set>, Set) {
        let f = &self.facts[k];
        let link = if f.sp_ok && self.clob[k] & SP == 0 { f.pure_ & X30 } else { 0 };
        let got = self.liveness_with(k, ret, link);
        if link == 0 || !f.blocks.iter().enumerate().any(|(i, b)| b.restore & (got.1[i] | got.3[i]) & X30 != 0) {
            return got;
        }
        self.liveness_with(k, ret, 0)
    }

    fn liveness_with(&self, k: usize, ret: Set, link: Set) -> (Vec<Set>, Vec<Set>, Vec<Set>, Vec<Set>, Set) {
        let f = &self.facts[k];
        let proven = !self.clob[k] & DROP | link;
        let n = f.blocks.len();
        let mut inn = vec![0 as Set; n];
        let mut after = vec![0 as Set; n];
        let mut sinn = vec![0 as Set; n];
        let mut safter = vec![0 as Set; n];
        loop {
            let mut changed = false;
            for i in (0..n).rev() {
                let b = &f.blocks[i];
                let a = b.succ.iter().fold(0, |s, &j| s | inn[j as usize]);
                after[i] = a;
                let sa = b.succ.iter().fold(0, |s, &j| s | sinn[j as usize]);
                safter[i] = sa;
                let se = match b.end {
                    End::Flow | End::Table => sa,
                    End::Full | End::Svc => IND_IN | sa,
                    End::Call(t) => {
                        let c = self.callee(t);
                        self.soft[c] | sa & !self.must[c] & (KEPT | !self.may[c])
                    }
                    End::Indirect => IND_IN | sa & KEPT,
                    End::Ret | End::Trap => 0,
                    End::Tail(t) | End::TailNoReturn(t) => self.soft[self.callee(t)] | sa,
                    End::TailIndirect => IND_IN | sa,
                };
                let sv = se & !b.w;
                if sv != sinn[i] {
                    sinn[i] = sv;
                    changed = true;
                }
                let e = match b.end {
                    End::Flow | End::Table => a,
                    End::Call(t) => {
                        let c = self.callee(t);
                        self.live[c] | a & !self.must[c] & (KEPT | !self.may[c])
                    }
                    End::Indirect => FORCED | a & KEPT,
                    End::Full => FORCED | a | if b.exit { ret } else { 0 },
                    End::Svc => FORCED | a,
                    End::Ret => ret,
                    End::Trap => 0,
                    End::Tail(t) => {
                        let c = self.callee(t);
                        self.live[c] | ret & !self.must[c] & (KEPT | !self.may[c]) | a
                    }
                    End::TailNoReturn(t) => self.live[self.callee(t)] | a,
                    End::TailIndirect => FORCED | ret & KEPT | a,
                };
                let v = reads(b, proven) | e & !b.w;
                if v != inn[i] {
                    inn[i] = v;
                    changed = true;
                }
            }
            if !changed {
                return (inn, after, sinn, safter, link);
            }
        }
    }

    fn eval_must(&self, k: usize) -> Set {
        let f = &self.facts[k];
        if f.old {
            return 0;
        }
        let n = f.blocks.len();
        let mut inn: Vec<Option<Set>> = vec![None; n];
        inn[0] = Some(0);
        let mut work = vec![0usize];
        let mut out = !0;
        let mut done: Vec<bool> = vec![false; n];
        while let Some(i) = work.pop() {
            let b = &f.blocks[i];
            let mut s = inn[i].unwrap() | b.w;
            if let End::Call(t) = b.end {
                s |= self.must[self.callee(t)];
            }
            done[i] = true;
            for &j in &b.succ {
                let j = j as usize;
                let new = match inn[j] {
                    None => s,
                    Some(p) => p & s,
                };
                if inn[j] != Some(new) {
                    inn[j] = Some(new);
                    work.push(j);
                }
            }
        }
        for i in 0..n {
            if !done[i] {
                continue;
            }
            let b = &f.blocks[i];
            let s = inn[i].unwrap() | b.w;
            match b.end {
                End::Ret | End::TailIndirect => out &= s,
                End::Tail(t) => out &= s | self.must[self.callee(t)],
                End::Full if b.exit => out &= s,
                _ => {}
            }
        }
        out & CALLER
    }

    /// Callee-saved registers some exit does not give back.
    fn eval_clob(&self, k: usize) -> Set {
        let f = &self.facts[k];
        if f.old {
            return 0; // it restores them as the guest does, on the Cpu
        }
        let n = f.blocks.len();
        let mut inn: Vec<Option<Set>> = vec![None; n];
        inn[0] = Some(0);
        let mut work = vec![0usize];
        let mut out = 0;
        while let Some(i) = work.pop() {
            let b = &f.blocks[i];
            let mut s = inn[i].unwrap();
            let lost = b.save & s; // saved after a callee changed it: the slot does not hold the caller's
            s = (s | b.m & CALLEE & !SP) & !(b.restore & !lost);
            if b.exit {
                out |= s;
            }
            match b.end {
                End::Call(t) => s |= self.clob[self.callee(t)],
                End::Full => s |= f.named & CALLEE & !SP,
                End::Ret | End::TailIndirect => out |= s,
                End::Tail(t) => out |= s | self.clob[self.callee(t)],
                _ => {}
            }
            out |= lost;
            for &j in &b.succ {
                let j = j as usize;
                let new = inn[j].unwrap_or(0) | s;
                if inn[j] != Some(new) {
                    inn[j] = Some(new);
                    work.push(j);
                }
            }
        }
        if !f.sp_ok {
            out |= SP;
        }
        if out & SP != 0 {
            // the frame moved under the function: its slots are not where they were
            out |= f.pure_;
        }
        out & CALLEE | self.touch[k] & self.written(k) & v(8, 15)
    }

    fn written(&self, k: usize) -> Set {
        self.facts[k].blocks.iter().fold(0, |s, b| s | b.m)
    }

    fn eval_live(&self, k: usize) -> Set {
        let f = &self.facts[k];
        if f.old {
            return FORCED;
        }
        let (inn, after, ..) = self.liveness(k, 0);
        // A register given back and then read by a function jumped to: the caller's value.
        let through = f.blocks.iter().zip(&after).fold(0, |s, (b, a)| s | b.restore & a);
        inn[0] | through
    }

    fn eval_soft(&self, k: usize) -> Set {
        if self.facts[k].old {
            return IND_IN;
        }
        self.liveness(k, 0).2[0]
    }

    fn eval_touch(&self, k: usize) -> Set {
        let f = &self.facts[k];
        if f.old {
            return 0;
        }
        let w = self.written(k);
        let mut t = 0;
        for b in &f.blocks {
            t |= match b.end {
                End::Call(c) => {
                    let c = self.callee(c);
                    self.live[c] & w | self.clob[c]
                }
                End::Indirect => FORCED & w,
                End::Full => f.named,
                End::Svc => FORCED & w,
                _ => 0,
            };
        }
        t & CALLEE
    }

    fn eval_may(&self, k: usize) -> Set {
        let f = &self.facts[k];
        if f.old {
            return CALLER;
        }
        let mut m = 0;
        for b in &f.blocks {
            m |= b.m;
            m |= match b.end {
                End::Call(t) | End::Tail(t) => self.may[self.callee(t)],
                End::Indirect | End::TailIndirect | End::Full => CALLER,
                End::Svc => SVC_DEF,
                _ => 0,
            };
        }
        m & CALLER | self.clob[k]
    }

    pub fn solve(entries: &[u64], facts: Vec<Facts>, check: bool) -> Module {
        let n = facts.len();
        let index: HashMap<u64, usize> = entries.iter().enumerate().map(|(i, &e)| (e, i)).collect();
        let mut callers: Vec<Vec<u32>> = vec![Vec::new(); n];
        for (k, f) in facts.iter().enumerate() {
            let mut ts: Vec<usize> = f
                .blocks
                .iter()
                .filter_map(|b| match b.end {
                    End::Call(t) | End::Tail(t) | End::TailNoReturn(t) => Some(index[&t]),
                    _ => None,
                })
                .collect();
            ts.sort_unstable();
            ts.dedup();
            for t in ts {
                callers[t].push(k as u32);
            }
        }
        let mut m = Module {
            index,
            facts,
            live: vec![0; n],
            soft: vec![0; n],
            must: vec![CALLER; n],
            may: vec![0; n],
            clob: vec![0; n],
            touch: vec![0; n],
            ret: vec![IND_RET; n],
            check,
        };
        fn fix(m: &mut Module, callers: &[Vec<u32>], eval: fn(&Module, usize) -> Set, get: fn(&mut Module) -> &mut Vec<Set>) -> usize {
            let n = callers.len();
            let mut queued = vec![true; n];
            let mut work: Vec<u32> = (0..n as u32).collect();
            let mut changes = 0;
            while let Some(k) = work.pop() {
                let k = k as usize;
                queued[k] = false;
                let v = eval(m, k);
                if get(m)[k] != v {
                    get(m)[k] = v;
                    changes += 1;
                    for &c in &callers[k] {
                        if !queued[c as usize] {
                            queued[c as usize] = true;
                            work.push(c);
                        }
                    }
                }
            }
            changes
        }
        fix(&mut m, &callers, Module::eval_must, |m| &mut m.must);
        let mut round = 0;
        loop {
            let c = fix(&mut m, &callers, Module::eval_clob, |m| &mut m.clob);
            if round > 0 && c == 0 {
                break;
            }
            fix(&mut m, &callers, Module::eval_may, |m| &mut m.may);
            fix(&mut m, &callers, Module::eval_live, |m| &mut m.live);
            fix(&mut m, &callers, Module::eval_soft, |m| &mut m.soft);
            for k in 0..n {
                m.touch[k] = m.eval_touch(k);
            }
            round += 1;
        }
        // What a return leaves for its callers: from the callers down.
        let mut queued = vec![true; n];
        let mut work: Vec<u32> = (0..n as u32).collect();
        while let Some(k) = work.pop() {
            let k = k as usize;
            queued[k] = false;
            let f = &m.facts[k];
            let mut calls: Vec<(u64, Set)> = Vec::new();
            if f.old {
                calls.extend(f.targets.iter().map(|&t| (t, f.reads | IND_RET)));
            } else {
                let (_, after, _, soft, _) = m.liveness(k, m.ret_live(k));
                for (i, b) in f.blocks.iter().enumerate() {
                    match b.end {
                        End::Call(t) => calls.push((t, after[i] | soft[i] & IND_RET)),
                        End::Tail(t) => calls.push((t, m.ret[k])),
                        End::Full => {
                            let leaves = if b.exit { m.ret[k] } else { 0 };
                            calls.extend(f.targets.iter().map(|&t| (t, f.reads | IND_RET | after[i] | leaves)));
                        }
                        _ => {}
                    }
                }
            }
            for (t, need) in calls {
                let c = match m.index.get(&t) {
                    Some(&c) => c,
                    None => continue,
                };
                // Beside the results only what the callee always writes (a function the compiler's outliner made may
                // leave a value in any register); what it sometimes writes is scratch.
                let new = m.ret[c] | need & (IND_RET | m.must[c] | m.clob[c]);
                if new != m.ret[c] {
                    m.ret[c] = new;
                    if !queued[c] {
                        queued[c] = true;
                        work.push(c as u32);
                    }
                }
            }
        }
        m
    }

    /// Counts for the log, and the functions that do not follow AAPCS64.
    pub fn report(&self, entries: &[u64]) {
        let n = self.facts.len();
        let cnt = |v: &dyn Fn(usize) -> bool| (0..n).filter(|&k| v(k)).count();
        let show = |v: &dyn Fn(usize) -> bool| (0..n).filter(|&k| v(k)).take(6).map(|k| format!("{:x}", entries[k])).collect::<Vec<_>>().join(" ");
        eprintln!("slim: {} functions, {} as before", n, cnt(&|k| self.facts[k].old));
        eprintln!("slim: callee-saved not given back: {} ({})", cnt(&|k| self.clob[k] != 0), show(&|k| self.clob[k] != 0));
        eprintln!("slim: SP not given back: {} ({})", cnt(&|k| self.clob[k] & SP != 0), show(&|k| self.clob[k] & SP != 0));
        let own = |k: usize| -> Set {
            let from = self.facts[k].blocks.iter().fold(0, |s, b| match b.end {
                End::Call(t) | End::Tail(t) => s | self.clob[self.callee(t)],
                _ => s,
            });
            self.clob[k] & !from
        };
        eprintln!("slim:   of these on their own: SP {}, others {}", cnt(&|k| own(k) & SP != 0), cnt(&|k| own(k) & !SP != 0));
        let rd = CALLEE & !FORCED;
        eprintln!("slim: callee-saved read from the caller: {} ({})", cnt(&|k| self.live[k] & rd != 0), show(&|k| self.live[k] & rd != 0));
        eprintln!("slim: other registers than arguments read: {}", cnt(&|k| self.live[k] & CALLER & !IND_IN != 0));
        eprintln!("slim: a callee-saved copy changes inside: {}", cnt(&|k| self.touch[k] & rd != 0));
        let mut dropped = 0;
        let mut kept = 0;
        for k in 0..n {
            let s = self.facts[k].blocks.iter().fold(0, |s, b| s | b.save) & DROP;
            let d = self.facts[k].pure_ & DROP & !self.touch[k] & !self.clob[k];
            dropped += (s & d).count_ones() as u64;
            kept += (self.written(k) & DROP & !d).count_ones() as u64;
        }
        eprintln!("slim: callee-saved registers: {} saves left out, {} written and kept", dropped, kept);
        let has = |k: usize| self.facts[k].blocks.iter().fold(0, |s, b| s | b.save) & X30 != 0;
        let links = cnt(&|k| has(k) && self.liveness(k, self.ret_live(k)).4 != 0);
        eprintln!("slim: return addresses: {} of {} saves left out; read by a caller after the return: {}", links, cnt(&|k| has(k)),
                  cnt(&|k| self.ret[k] & X30 != 0));
        eprintln!("slim: returns read beyond x0 x1 v0-v3: {} functions", cnt(&|k| self.ret[k] & CALLER & !IND_RET != 0));
        let mut by = [0u64; 64];
        for k in 0..n {
            for b in bits(self.ret[k] & CALLER & !IND_RET) {
                by[b as usize] += 1;
            }
        }
        eprintln!("slim:   by register {}", (0..64).filter(|&r| by[r] > 0).map(|r| format!("{}{}:{}", if r < 32 { "x" } else { "v" }, r % 32, by[r])).collect::<Vec<_>>().join(" "));
    }

    /// What function k leaves in the Cpu at its return: the results its callers read, and every callee-saved register it
    /// does not give back by itself, whoever reads it. A guest function cut into pieces that jump into each other gives
    /// x19 to x28 back in its last piece, from slots another piece filled. To that piece they are registers it changes.
    /// Their reader may be a caller further up, one that is called indirectly, or none this module sees, so waiting for
    /// a direct caller to name them lost them (tests/diff/calls.s, "split").
    fn ret_live(&self, k: usize) -> Set {
        self.ret[k] & CALLER | self.clob[k]
    }

    /// Where function k's registers cross between its locals and the Cpu. Per path a register's value is in the local,
    /// in the Cpu or in both: it is loaded only where an instruction will read it, stored only where the Cpu is read
    /// (a callee, this function's caller), and where paths meet of which one has it only here and the other only there,
    /// the first stores it before they meet.
    pub fn plan(&self, k: usize) -> Plan {
        let f = &self.facts[k];
        let ret = self.ret_live(k);
        let (inn, after, sinn, safter, link) = self.liveness(k, ret);
        let inn: Vec<Set> = inn.iter().zip(&sinn).map(|(a, b)| a | b).collect();
        // A call leaves no arguments for a later one but its results.
        let after: Vec<Set> = after.iter().zip(&safter).map(|(a, b)| a | b & KEPT).collect();
        let (touch, clob) = (self.touch[k], self.clob[k]);
        let drop = f.pure_ & DROP & !touch & !clob | link;
        let n = f.blocks.len();
        // SP and X29 given back at an exit and never stored since the entry: the Cpu still has them.
        let same = (SP | 1 << 29) & !touch & !clob;
        // What the Cpu must hold at the end of block i.
        let need = |i: usize| -> Set {
            let b = &f.blocks[i];
            let a = after[i];
            match b.end {
                End::Call(t) => {
                    let c = self.callee(t);
                    self.live[c] | self.soft[c] | a & self.may[c] & !self.must[c]
                }
                End::Indirect => IND_IN | a & CALLER,
                End::Full => !0,
                End::Svc => SVC_IN | a & SVC_DEF,
                End::Ret => ret | touch,
                End::Trap => XREGS,
                End::Tail(t) => {
                    let c = self.callee(t);
                    (self.live[c] | self.soft[c]) & !same | ret & !self.must[c] & (KEPT | !self.may[c]) | touch
                }
                End::TailNoReturn(t) => self.live[self.callee(t)] | self.soft[self.callee(t)],
                End::TailIndirect => IND_IN & !same | ret & KEPT | touch,
                End::Flow | End::Table => 0,
            }
        };
        // A conditional jump out of the function: what it stores, and what the other side writes, is not there on the way on.
        let leaves_if = |b: &Block| -> bool {
            let out = matches!(b.end, End::Tail(_) | End::TailNoReturn(_) | End::TailIndirect) || b.end == End::Full && b.exit;
            out && !b.site && !b.succ.is_empty()
        };
        // What the other side may have written at the end of block i.
        let written = |i: usize| -> Set {
            if leaves_if(&f.blocks[i]) {
                return 0;
            }
            match f.blocks[i].end {
                End::Call(t) => self.may[self.callee(t)],
                End::Indirect => CALLER,
                End::Full => !0,
                End::Svc => SVC_DEF,
                _ => 0,
            }
        };
        // Registers an instruction reads later, before anything writes them: they belong in the locals.
        let mut uin = vec![0 as Set; n];
        let mut load = vec![0 as Set; n];
        loop {
            let mut changed = false;
            for i in (0..n).rev() {
                let b = &f.blocks[i];
                let a = b.succ.iter().fold(0, |s, &j| s | uin[j as usize]);
                load[i] = a & written(i) & f.named;
                let v = reads(b, drop) | b.m & !b.w | a & !load[i] & !b.w & !(b.restore & drop);
                if v != uin[i] {
                    uin[i] = v;
                    changed = true;
                }
            }
            if !changed {
                break;
            }
        }
        let entry = f.named & uin[0];
        // Forward: registers whose value is in the local (l) and in the Cpu (g) on every path.
        let mut flush = vec![0 as Set; n];
        let mut at: Vec<Option<(Set, Set)>>;
        let site_load = |b: &Block, later: Set| later | b.m | b.r;
        let step = |i: usize, s: (Set, Set), flush: Set| -> ((Set, Set), Set) {
            let b = &f.blocks[i];
            if b.site {
                // The call is in one branch only. Before the `if` everything goes to the Cpu and what is read later or
                // written here comes to the locals (site_sync), so both branches leave the same: these in the locals,
                // and all but what the site's own instructions write in the Cpu.
                return ((site_load(b, load[i]) & f.named, !b.m), 0);
            }
            let given = b.restore & drop;
            let l = s.0 | b.m | given;
            let mut g = s.1 & !b.m | given;
            let st = f.named & l & !g & (need(i) | flush);
            g |= if leaves_if(b) { st & flush } else { st };
            let w = written(i);
            ((l & !w | load[i], g | w), st)
        };
        loop {
            at = vec![None; n];
            at[0] = Some((entry, !0));
            let mut work = vec![0usize];
            while let Some(i) = work.pop() {
                let (o, _) = step(i, at[i].unwrap(), flush[i]);
                for &j in &f.blocks[i].succ {
                    let j = j as usize;
                    let new = match at[j] {
                        None => o,
                        Some(p) => (p.0 & o.0, p.1 & o.1),
                    };
                    if at[j] != Some(new) {
                        at[j] = Some(new);
                        work.push(j);
                    }
                }
            }
            let mut changed = false;
            for i in 0..n {
                let s = match at[i] {
                    Some(s) => s,
                    None => continue,
                };
                let (o, _) = step(i, s, flush[i]);
                for &j in &f.blocks[i].succ {
                    let j = j as usize;
                    let t = at[j].unwrap();
                    let split = f.named & !t.0 & !t.1 & inn[j] & !o.1 & o.0 & !drop & !flush[i];
                    if split != 0 {
                        flush[i] |= split;
                        changed = true;
                    }
                }
            }
            if !changed {
                break;
            }
        }
        let every = self.written(k);
        let mut sync = HashMap::new();
        let mut spill = HashMap::new();
        let mut before = HashMap::new();
        for i in 0..n {
            let b = &f.blocks[i];
            if b.site {
                let s = at[i].unwrap_or((!0, 0));
                let ld = site_load(b, load[i]) & f.named;
                before.insert(b.last as usize, (f.named & s.0 & !s.1, ld & !s.0));
                sync.insert(b.last as usize, Sync { store: f.named & b.m, load: ld, poison: 0, hide: 0 });
                if flush[i] != 0 {
                    spill.insert(b.last as usize, (flush[i], b.lm));
                }
                continue;
            }
            let (_, st) = step(i, at[i].unwrap_or((!0, 0)), flush[i]);
            let site = matches!(b.end, End::Call(_) | End::Indirect | End::Full | End::Svc);
            if !site && flush[i] & st != 0 {
                spill.insert(b.last as usize, (flush[i] & st, b.lm));
            }
            if matches!(b.end, End::Flow | End::Table) {
                continue;
            }
            let st = if site { st } else { st & !flush[i] };
            let poison = if self.check {
                match b.end {
                    End::Call(t) => CALLER & every & !(self.live[self.callee(t)] | self.soft[self.callee(t)]) & !after[i],
                    End::Ret => CALLER & every & !ret,
                    _ => 0,
                }
            } else {
                0
            };
            // The callee-saved registers this function has in its locals only, so what the Cpu holds is old: nothing the
            // call reaches may read them, a function called indirectly included.
            let hide = if self.check {
                let s = at[i].unwrap_or((!0, 0));
                let g = s.1 & !b.m | b.restore & drop | st;
                let old = f.named & DROP & (s.0 | b.m) & !g;
                match b.end {
                    End::Call(t) => {
                        let c = self.callee(t);
                        old & !(self.live[c] | self.soft[c] | self.clob[c])
                    }
                    End::Indirect => old & !(IND_IN | load[i]),
                    _ => 0,
                }
            } else {
                0
            };
            sync.insert(b.last as usize, Sync { store: st, load: load[i], poison, hide });
        }
        let frame = f.blocks.iter().filter(|b| (b.save | b.restore) & drop != 0).map(|b| (b.last as usize, (b.save & drop, b.restore & drop))).collect();
        Plan {
            sync,
            spill,
            before,
            frame,
            named: f.named,
            entry,
            drop,
            vec: f.named & VREGS != 0,
            check: self.check,
        }
    }
}

// ------------------------------------------------------------------------------------------------------- the C text

#[derive(Clone, Copy, Default)]
pub struct Sync {
    pub store: Set,
    pub load: Set,
    pub poison: Set,
    pub hide: Set, // marked before the call and put back after it
}

pub struct Plan {
    sync: HashMap<usize, Sync>, // per instruction with sync markers
    spill: HashMap<usize, (Set, Set)>, // stored at the end of an instruction, where paths meet; what it writes itself
    before: HashMap<usize, (Set, Set)>, // stored and loaded before a patched site
    frame: HashMap<usize, (Set, Set)>, // dropped saves and restores of an instruction
    named: Set,
    entry: Set, // loaded at the entry; the other locals start at 0
    pub drop: Set, // callee-saved registers whose saves are left out
    pub vec: bool, // V registers in a Cpu of the function's own (c), the real one is g
    check: bool,
}

fn bits(mut s: Set) -> impl Iterator<Item = u32> {
    std::iter::from_fn(move || {
        if s == 0 {
            return None;
        }
        let b = s.trailing_zeros();
        s &= s - 1;
        Some(b)
    })
}

/// The helpers of runtime/simd.h and simd_fp.h that take the Cpu for its V registers or for FPCR. Every other one
/// (calls, flags, exclusives) works on the thread's.
fn on_vectors(id: &str) -> bool {
    const HELPERS: [&str; 15] = [
        "sl_", "sv_", "fp_op_", "fp_fma_", "simd_", "pair_", "fromint_", "toint_", "cmp_", "op_", "frint_", "fz_", "recpe_", "rsqrte_",
        "recpx_",
    ];
    let id = id.strip_prefix('v').unwrap_or(id);
    HELPERS.iter().any(|h| id.starts_with(h))
}

impl Plan {
    fn cpu(&self) -> &'static str {
        if self.vec {
            "g"
        } else {
            "c"
        }
    }

    fn get(&self, r: u32) -> String {
        match r {
            31 => format!("sp_ = {}->sp;", self.cpu()),
            r if r < 31 => format!("x{} = {}->x[{}];", r, self.cpu(), r),
            r => format!("VCOPY(c, g, {});", r - 32),
        }
    }

    fn put(&self, r: u32) -> String {
        match r {
            31 => format!("{}->sp = sp_;", self.cpu()),
            r if r < 31 => format!("{}->x[{}] = x{};", self.cpu(), r, r),
            r => format!("VCOPY(g, c, {});", r - 32),
        }
    }

    pub fn decl(&self) -> Vec<String> {
        let mut out = Vec::new();
        if self.vec {
            out.push("    Cpu L; Cpu *const c = &L; c->fpcr = g->fpcr;".to_string());
        }
        let parts: Vec<String> = bits(self.named & XREGS)
            .map(|r| {
                let on = self.entry >> r & 1 != 0;
                match r {
                    31 if on => format!("sp_ = {}->sp", self.cpu()),
                    31 => "sp_ = 0".to_string(),
                    r if on => format!("x{} = {}->x[{}]", r, self.cpu(), r),
                    r => format!("x{} = 0", r),
                }
            })
            .collect();
        if !parts.is_empty() {
            out.push(format!("    uint64_t {};", parts.join(", ")));
        }
        let vs: Vec<String> = bits(self.entry & VREGS).map(|r| self.get(r)).collect();
        if !vs.is_empty() {
            out.push(format!("    {}", vs.join(" ")));
        }
        out
    }

    /// The C of instruction i: registers on the locals, sync markers expanded, dropped saves left out.
    pub fn resolve(&self, i: usize, line: &str) -> String {
        let mut s = self.text(i, line);
        if let Some(&(st, ld)) = self.before.get(&i) {
            let t: String = bits(st).map(|r| self.put(r) + " ").chain(bits(ld).map(|r| self.get(r) + " ")).collect();
            let p = s.len() - s.trim_start().len();
            s.insert_str(p, &t);
        }
        if let Some(&(sp, own)) = self.spill.get(&i) {
            let st: Vec<String> = bits(sp).map(|r| self.put(r)).collect();
            if ["goto ", "return ", "switch ("].iter().any(|w| s.contains(w)) {
                if sp & own != 0 {
                    // a patched site of which one branch jumps and another writes the register: each way out stores
                    assert!(!s.contains(") goto ") && !s.contains("switch ("), "slim: a jump without braces: {}", s);
                    let st = st.join(" ") + " ";
                    return s.replace("goto ", &(st.clone() + "goto ")) + " " + st.trim_end();
                }
                let p = s.len() - s.trim_start().len();
                s.insert_str(p, &(st.join(" ") + " ")); // before the jump
            } else {
                s.push(' ');
                s.push_str(&st.join(" "));
            }
        }
        s
    }

    fn text(&self, i: usize, line: &str) -> String {
        let mut line = line.to_string();
        if let Some(&(sv, rs)) = self.frame.get(&i) {
            line = self.dropped(&line, sv, rs);
        }
        let t = line.as_bytes();
        let mut s = String::with_capacity(line.len() + 32);
        let mut last = 0;
        let mut j = 0;
        while j < t.len() {
            if !word(t[j]) {
                j += if t[j] == 0 { 2 } else { 1 }; // a sync marker is \0 and a letter
                continue;
            }
            let b = j;
            while j < t.len() && word(t[j]) {
                j += 1;
            }
            let id = &line[b..j];
            if id == "c" && t[j..].starts_with(b"->") {
                let k = j + 2;
                if t[k..].starts_with(b"x[") {
                    let (n, e) = num(t, k + 2).unwrap();
                    s.push_str(&line[last..b]);
                    s.push_str(&format!("x{}", n));
                    last = e + 1;
                    j = e + 1;
                } else if t[k..].starts_with(b"sp") && !word(t.get(k + 2).copied().unwrap_or(0)) {
                    s.push_str(&line[last..b]);
                    s.push_str("sp_");
                    last = k + 2;
                    j = k + 2;
                } else if self.vec && !t[k..].starts_with(b"v[") && !t[k..].starts_with(b"fpcr") {
                    s.push_str(&line[last..b]);
                    s.push('g');
                    last = j;
                }
                continue;
            }
            if self.vec
                && t[j..].starts_with(b"(c")
                && (t.get(j + 2) == Some(&b')') || t.get(j + 2) == Some(&b','))
                && !on_vectors(id)
            {
                s.push_str(&line[last..j]);
                s.push_str("(g");
                last = j + 2;
                j += 2;
            }
        }
        s.push_str(&line[last..]);
        if !s.contains('\x00') && !s.contains('\x01') {
            return s;
        }
        let sy = self.sync.get(&i).copied().unwrap_or_default();
        let mut st: String = bits(sy.store).map(|r| self.put(r) + " ").collect();
        if sy.poison != 0 {
            st.push_str(&format!("RT_POISON({}, {:#x}ull); ", self.cpu(), sy.poison));
        }
        let mut ld = String::new();
        for r in bits(sy.hide) {
            let place = if r < 32 { format!("{}->x[{}]", self.cpu(), r) } else { format!("{}->v[{}]", self.cpu(), r - 32) };
            st.push_str(&format!("__typeof__({0}) h{1}_{2} = {0}; ", place, r, i));
            ld.push_str(&format!(" {} = h{}_{};", place, r, i));
        }
        if sy.hide != 0 {
            st.push_str(&format!("RT_POISON({}, {:#x}ull); ", self.cpu(), sy.hide));
        }
        ld.extend(bits(sy.load).map(|r| " ".to_string() + &self.get(r)));
        if self.vec {
            ld.push_str(" c->fpcr = g->fpcr;");
        }
        let mut s = s
            .replace(crate::regs::SPILL_CALL, &st)
            .replace(crate::regs::SPILL, &st)
            .replace(crate::regs::RELOAD_CALL, &ld)
            .replace(crate::regs::RELOAD, &ld);
        while let Some(p) = s.find('\x01') {
            let e = p + s[p..].find(';').unwrap();
            let r: u32 = s[p + 1..e].parse().unwrap();
            s = format!("{}{}{}", &s[..p], self.get(r), &s[e + 1..]);
        }
        s
    }

    /// The saves and restores of the dropped registers: a save's store goes, a restore takes the Cpu's copy, which
    /// still is the caller's value.
    fn dropped(&self, line: &str, sv: Set, rs: Set) -> String {
        let mut s = line.to_string();
        for r in bits(sv) {
            let val = if r < 32 { format!("c->x[{}]", r) } else { format!("VS64({})", r - 32) };
            for off in ["ea", "ea + 8"] {
                let st = format!("STS64({}, {}); ", off, val);
                if s.contains(&st) {
                    let mark = if self.check { format!("STS64({}, {:#x}ull); ", off, 0xdead_0000_0000_0000u64 + r as u64) } else { String::new() };
                    s = s.replace(&st, &mark);
                }
            }
        }
        for r in bits(rs) {
            if r == 30 {
                // read by nothing any more (liveness)
                for v in ["a", "b", "v"] {
                    s = s.replace(&format!("c->x[30] = (uint64_t)({});", v), "");
                }
            } else if r < 32 {
                for v in ["a", "b", "v"] {
                    s = s.replace(&format!("c->x[{}] = (uint64_t)({});", r, v), &format!("\x01{};", r));
                }
            } else {
                for v in ["a", "b", "LD64(ea)"] {
                    s = s.replace(&format!("c->v[{}] = {};", r - 32, v), &format!("\x01{};", r));
                }
            }
        }
        s
    }
}
