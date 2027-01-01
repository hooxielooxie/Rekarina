//! Function-local general registers: recomp/regs.py. Its regular expressions are scanners here that match the same
//! text: REG `c->x\[(\d+)\]|c->sp\b`, WRITE `c->(?:x\[(\d+)\]|(sp))\s*=(?!=)`, ESCAPE `\brt_(?:svc|brk|udf)\(c\b`.

use std::collections::{BTreeSet, HashMap};

pub const SP: u32 = 31;
pub const SPILL: &str = "\x00S";
pub const RELOAD: &str = "\x00R";
pub const RELOAD_CALL: &str = "\x00C";
pub const SPILL_CALL: &str = "\x00K";
pub const LOCALS: usize = 6;

pub fn is_temp(r: u32) -> bool {
    (9..16).contains(&r)
}

pub fn callee_saved(r: u32) -> bool {
    (19..30).contains(&r) || r == SP
}

#[inline]
fn word(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// A REG match at i: (register, length).
#[inline]
fn reg_at(t: &[u8], i: usize) -> Option<(u32, usize)> {
    if !t[i..].starts_with(b"c->") {
        return None;
    }
    let j = i + 3;
    if t[j..].starts_with(b"x[") {
        let mut k = j + 2;
        let mut v: u32 = 0;
        while k < t.len() && t[k].is_ascii_digit() {
            v = v.wrapping_mul(10).wrapping_add((t[k] - b'0') as u32);
            k += 1;
        }
        if k > j + 2 && k < t.len() && t[k] == b']' {
            return Some((v, k + 1 - i));
        }
        return None;
    }
    if t[j..].starts_with(b"sp") && (j + 2 == t.len() || !word(t[j + 2])) {
        return Some((SP, 5));
    }
    None
}

/// Registers text reads or writes, once per occurrence (regs.py refs).
pub fn refs(text: &str) -> Vec<u32> {
    let t = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < t.len() {
        if t[i] == b'c' {
            if let Some((r, n)) = reg_at(t, i) {
                out.push(r);
                i += n;
                continue;
            }
        }
        i += 1;
    }
    out
}

/// regs.py written.
pub fn written(text: &str) -> BTreeSet<u32> {
    let t = text.as_bytes();
    let mut out = BTreeSet::new();
    let mut i = 0;
    while i < t.len() {
        if t[i] == b'c' && t[i..].starts_with(b"c->") {
            let j = i + 3;
            let mut hit: Option<(u32, usize)> = None;
            if t[j..].starts_with(b"x[") {
                let mut k = j + 2;
                let mut v: u32 = 0;
                while k < t.len() && t[k].is_ascii_digit() {
                    v = v.wrapping_mul(10).wrapping_add((t[k] - b'0') as u32);
                    k += 1;
                }
                if k > j + 2 && k < t.len() && t[k] == b']' {
                    hit = Some((v, k + 1));
                }
            } else if t[j..].starts_with(b"sp") {
                hit = Some((SP, j + 2));
            }
            if let Some((r, mut k)) = hit {
                // \s*=(?!=); Python's \s on str: the ASCII whitespace here
                while k < t.len() && matches!(t[k], b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c) {
                    k += 1;
                }
                if k < t.len() && t[k] == b'=' && !(k + 1 < t.len() && t[k + 1] == b'=') {
                    out.insert(r);
                    i = k + 1;
                    continue;
                }
            }
        }
        i += 1;
    }
    out
}

/// regs.py ESCAPE.search.
pub fn escapes(text: &str) -> bool {
    let t = text.as_bytes();
    let mut i = 0;
    while let Some(p) = text[i..].find("rt_") {
        let s = i + p;
        let before_ok = s == 0 || !word(t[s - 1]);
        if before_ok {
            for name in [&b"svc("[..], &b"brk("[..], &b"udf("[..]] {
                let k = s + 3;
                if t[k..].starts_with(name) {
                    let c = k + 4;
                    if c < t.len() && t[c] == b'c' && (c + 1 == t.len() || !word(t[c + 1])) {
                        return true;
                    }
                }
            }
        }
        i = s + 1;
    }
    false
}

pub fn name(r: u32) -> String {
    if r == SP {
        "sp_".into()
    } else {
        format!("x{}", r)
    }
}

pub fn cpu(r: u32) -> String {
    if r == SP {
        "c->sp".into()
    } else {
        format!("c->x[{}]", r)
    }
}

pub struct Plan {
    pub regs: Vec<u32>,
    pub spill: Vec<BTreeSet<u32>>,
    pub kept_on: bool,
    pub temps_unsaved: bool,
}

impl Plan {
    fn local(&self, r: u32) -> bool {
        self.regs.contains(&r)
    }

    fn kept(&self, r: u32) -> bool {
        self.kept_on && callee_saved(r)
    }

    pub fn decl(&self) -> String {
        if self.regs.is_empty() {
            return String::new();
        }
        let parts: Vec<String> = self.regs.iter().map(|&r| format!("{} = {}", name(r), cpu(r))).collect();
        format!("uint64_t {};", parts.join(", "))
    }

    /// text of instruction i with its registers on the locals and its sync markers expanded.
    pub fn resolve(&self, i: usize, text: &str) -> String {
        let t = text.as_bytes();
        let mut s = String::with_capacity(text.len() + 16);
        let mut last = 0;
        let mut j = 0;
        while j < t.len() {
            if t[j] == b'c' {
                if let Some((r, n)) = reg_at(t, j) {
                    if self.local(r) {
                        s.push_str(&text[last..j]);
                        s.push_str(&name(r));
                        last = j + n;
                    }
                    j += n;
                    continue;
                }
            }
            j += 1;
        }
        s.push_str(&text[last..]);
        if !s.contains('\x00') {
            return s;
        }
        let mut spill = String::new();
        let mut spill_call = String::new();
        for &r in &self.spill[i] {
            let st = format!("{} = {}; ", cpu(r), name(r));
            spill.push_str(&st);
            if !(self.temps_unsaved && is_temp(r)) {
                spill_call.push_str(&st);
            }
        }
        let mut reload = String::new();
        let mut reload_call = String::new();
        for &r in &self.regs {
            let ld = format!(" {} = {};", name(r), cpu(r));
            reload.push_str(&ld);
            if !self.kept(r) {
                reload_call.push_str(&ld);
            }
        }
        s.replace(SPILL_CALL, &spill_call).replace(SPILL, &spill).replace(RELOAD, &reload).replace(RELOAD_CALL, &reload_call)
    }
}

/// regs.py plan.
pub fn plan(texts: &[String], succ: &[Vec<usize>], clean: &BTreeSet<usize>, n_locals: usize, kept_on: bool, kept_uses: usize) -> Plan {
    let n = texts.len();
    let mut uses: HashMap<u32, usize> = HashMap::new();
    for t in texts {
        for r in refs(t) {
            *uses.entry(r).or_insert(0) += 1;
        }
    }
    let mut by: Vec<(u32, usize)> = uses.iter().map(|(&r, &u)| (r, u)).collect();
    by.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    let mut regs: BTreeSet<u32> = by.iter().take(n_locals).map(|&(r, _)| r).collect();
    if kept_uses > 0 {
        for (&r, &u) in &uses {
            if kept_on && callee_saved(r) && u >= kept_uses {
                regs.insert(r);
            }
        }
    }
    let writes: Vec<BTreeSet<u32>> = texts.iter().map(|t| written(t).intersection(&regs).copied().collect()).collect();
    let mut dirty: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); n];
    let mut seen = vec![false; n];
    let mut work: Vec<usize> = Vec::new();
    if n > 0 {
        seen[0] = true;
        work.push(0);
    }
    while let Some(i) = work.pop() {
        let out: BTreeSet<u32> = if clean.contains(&i) { BTreeSet::new() } else { dirty[i].union(&writes[i]).copied().collect() };
        for &s in &succ[i] {
            if !seen[s] || !out.is_subset(&dirty[s]) {
                seen[s] = true;
                dirty[s].extend(out.iter().copied());
                work.push(s);
            }
        }
    }
    let every: BTreeSet<u32> = writes.iter().flatten().copied().collect();
    for i in 0..n {
        if !seen[i] {
            dirty[i] = every.clone();
        }
    }
    let spill = (0..n)
        .map(|i| {
            if texts[i].contains(SPILL) || texts[i].contains(SPILL_CALL) {
                dirty[i].union(&writes[i]).copied().collect()
            } else {
                BTreeSet::new()
            }
        })
        .collect();
    Plan { regs: regs.into_iter().collect(), spill, kept_on, temps_unsaved: false }
}
