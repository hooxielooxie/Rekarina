//! Function-local NZCV: recomp/flags.py. Its regular expressions are scanners here:
//! KIND_DEF `\b(subs|adds|logic)(32|64)\(c, `, CARRY_DEF `\b(adcs|sbcs)(32|64)\(c, `,
//! CARRY_USE `\b(adc|sbc)(32|64)\(c, `, COND `COND_([A-Z]{2})\(c\)`, VOID_DEF `\(void\)(subs|adds)(32|64)\(c, `.

use std::collections::BTreeSet;

#[inline]
fn word(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// A `<name>(32|64)(c, ` match at i for one of names, with \b before when bounded: (name, size, length).
fn call_at<'a>(t: &[u8], i: usize, names: &[&'a str], bounded: bool) -> Option<(&'a str, &'static str, usize)> {
    if bounded && i > 0 && word(t[i - 1]) {
        return None;
    }
    for &nm in names {
        let nb = nm.as_bytes();
        if t[i..].starts_with(nb) {
            let k = i + nb.len();
            for sz in ["32", "64"] {
                if t[k..].starts_with(sz.as_bytes()) && t[k + 2..].starts_with(b"(c, ") {
                    return Some((nm, sz, nb.len() + 6));
                }
            }
        }
    }
    None
}

/// Every non-overlapping match, left to right: (start, name, size, length).
fn finds<'a>(text: &str, names: &[&'a str], bounded: bool) -> Vec<(usize, &'a str, &'static str, usize)> {
    let t = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while i < t.len() {
        if let Some((nm, sz, n)) = call_at(t, i, names, bounded) {
            out.push((i, nm, sz, n));
            i += n;
        } else {
            i += 1;
        }
    }
    out
}

const KIND: [&str; 3] = ["subs", "adds", "logic"];
const CARRY_DEF: [&str; 2] = ["adcs", "sbcs"];
const CARRY_USE: [&str; 2] = ["adc", "sbc"];

/// COND matches: (start, the two letters, length).
fn conds(text: &str) -> Vec<(usize, String, usize)> {
    let t = text.as_bytes();
    let mut out = Vec::new();
    let mut i = 0;
    while let Some(p) = text[i..].find("COND_") {
        let s = i + p;
        let k = s + 5;
        if k + 2 <= t.len() && t[k].is_ascii_uppercase() && t[k + 1].is_ascii_uppercase() && t[k + 2..].starts_with(b"(c)") {
            out.push((s, text[k..k + 2].to_string(), 10));
            i = s + 10;
        } else {
            i = s + 1;
        }
    }
    out
}

fn kind_name(op: &str) -> &'static str {
    match op {
        "subs" => "sub",
        "adds" => "add",
        _ => "logic",
    }
}

/// (reads flags, kind of the flags written or None) of one instruction's C.
pub fn effect(code: &str) -> Result<(bool, Option<String>), String> {
    let carry_def = !finds(code, &CARRY_DEF, true).is_empty();
    let reads = !conds(code).is_empty() || !finds(code, &CARRY_USE, true).is_empty() || carry_def || code.contains("(c->nzcv)");
    if code.contains("c->nzcv = ") || carry_def {
        return Ok((reads, Some("nz".into())));
    }
    let defs = finds(code, &KIND, true);
    if defs.len() > 1 {
        return Err(format!("several flag definitions in one instruction: {}", code));
    }
    if let Some((_, op, sz, _)) = defs.first() {
        return Ok((reads, Some(format!("{}{}", kind_name(op), sz))));
    }
    Ok((reads, None))
}

pub struct Plan {
    pub reader: Vec<Option<String>>,
    pub pack: Vec<bool>,
    pub exit: Vec<Option<String>>,
    pub entry: bool,
    pub entry_read: bool,
    pub after_call: usize,
    pub used: bool,
}

/// Replace each match (start, length) by f(match index).
fn splice(text: &str, ms: &[(usize, usize)], f: impl Fn(usize) -> String) -> String {
    let mut s = String::with_capacity(text.len() + 32);
    let mut last = 0;
    for (k, &(start, len)) in ms.iter().enumerate() {
        s.push_str(&text[last..start]);
        s.push_str(&f(k));
        last = start + len;
    }
    s.push_str(&text[last..]);
    s
}

impl Plan {
    pub fn decl(&self) -> &'static str {
        if self.entry {
            "Flags F = {.nz = c->nzcv};"
        } else {
            "Flags F = {0};"
        }
    }

    pub fn publish(&self, i: usize) -> String {
        match &self.exit[i] {
            Some(k) => format!("c->nzcv = fnz_{}(&F); ", k),
            None => String::new(),
        }
    }

    pub fn rewrite(&self, i: usize, code: &str) -> Result<String, String> {
        let (_, dk) = effect(code)?;
        let mut code = code.to_string();
        if let Some(rk) = &self.reader[i] {
            let cs = conds(&code);
            let ms: Vec<(usize, usize)> = cs.iter().map(|c| (c.0, c.2)).collect();
            code = splice(&code, &ms, |k| format!("fc_{}(&F, CC_{})", rk, cs[k].1));
            let cd = finds(&code, &CARRY_DEF, true);
            let ms: Vec<(usize, usize)> = cd.iter().map(|c| (c.0, c.3)).collect();
            code = splice(&code, &ms, |k| format!("{}{}f(&F, fc_{}(&F, CC_CS), ", cd[k].1, cd[k].2, rk));
            let cu = finds(&code, &CARRY_USE, true);
            let ms: Vec<(usize, usize)> = cu.iter().map(|c| (c.0, c.3)).collect();
            code = splice(&code, &ms, |k| format!("{}{}f(fc_{}(&F, CC_CS), ", cu[k].1, cu[k].2, rk));
            code = code.replace("(c->nzcv)", &format!("(fnz_{}(&F))", rk));
        }
        match dk.as_deref() {
            Some("nz") => {
                code = code.replace("c->nzcv = ", "F.nz = ");
                // \(void\)(subs|adds)(32|64)\(c, : not bounded before "(void)"
                let t = code.clone();
                let tb = t.as_bytes();
                let mut ms = Vec::new();
                let mut names = Vec::new();
                let mut i = 0;
                while let Some(p) = t[i..].find("(void)") {
                    let s = i + p;
                    if let Some((nm, sz, n)) = call_at(tb, s + 6, &["subs", "adds"], false) {
                        ms.push((s, 6 + n));
                        names.push((nm, sz));
                        i = s + 6 + n;
                    } else {
                        i = s + 1;
                    }
                }
                code = splice(&t, &ms, |k| format!("F.nz = nz_{}{}(", kind_name(names[k].0), names[k].1));
            }
            Some(k) => {
                let kd = finds(&code, &KIND, true);
                let ms: Vec<(usize, usize)> = kd.iter().map(|c| (c.0, c.3)).collect();
                code = splice(&code, &ms, |j| format!("f{}{}(&F, ", kind_name(kd[j].1), kd[j].2));
                if self.pack[i] {
                    code.push_str(&format!(" F.nz = fnz_{}(&F);", k));
                }
            }
            None => {}
        }
        if code.contains("c->nzcv") || !conds(&code).is_empty() || !finds(&code, &KIND, true).is_empty() || !finds(&code, &CARRY_USE, true).is_empty() {
            return Err(format!("flag access left after the rewrite: {}", code));
        }
        Ok(code)
    }
}

const ENTRY: usize = usize::MAX;
const CALL: usize = usize::MAX - 1;

/// flags.py plan. effects[i]: (reads, kind); succ[i]: successors inside the function.
pub fn plan(effects: &[(bool, Option<String>)], succ: &[Vec<usize>], calls: &BTreeSet<usize>, exits: &BTreeSet<usize>) -> Plan {
    let n = effects.len();
    let mut p = Plan {
        reader: vec![None; n],
        pack: vec![false; n],
        exit: vec![None; n],
        entry: false,
        entry_read: false,
        after_call: 0,
        used: false,
    };
    if !effects.iter().any(|(r, k)| *r || k.is_some()) {
        return p;
    }
    p.used = true;
    let mut reach: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n];
    reach[0].insert(ENTRY);
    let mut work = vec![0usize];
    while let Some(i) = work.pop() {
        let out: BTreeSet<usize> = if effects[i].1.is_some() {
            [i].into_iter().collect()
        } else if calls.contains(&i) {
            [CALL].into_iter().collect()
        } else {
            reach[i].clone()
        };
        for &s in &succ[i] {
            if !out.is_subset(&reach[s]) {
                reach[s].extend(out.iter().copied());
                work.push(s);
            }
        }
    }
    let kind = |d: usize| -> String {
        if d == ENTRY {
            "nz".to_string()
        } else {
            effects[d].1.clone().unwrap_or_default()
        }
    };
    let use_ = |p: &mut Plan, r: &BTreeSet<usize>| -> String {
        let kinds: BTreeSet<String> = r.iter().map(|&d| kind(d)).collect();
        if r.contains(&ENTRY) {
            p.entry = true;
        }
        if kinds.len() == 1 {
            return kinds.into_iter().next().unwrap();
        }
        for &d in r {
            if d != ENTRY {
                p.pack[d] = true;
            }
        }
        "nz".into()
    };
    for i in 0..n {
        if effects[i].0 {
            p.after_call += reach[i].contains(&CALL) as usize;
            let mut r = reach[i].clone();
            r.remove(&CALL);
            p.reader[i] = Some(use_(&mut p, &r));
            p.entry_read |= reach[i].contains(&ENTRY);
        }
    }
    for &i in exits {
        let mut r = reach[i].clone();
        r.remove(&CALL);
        if !r.is_empty() && !(r.len() == 1 && r.contains(&ENTRY)) {
            p.exit[i] = Some(use_(&mut p, &r));
        }
    }
    p
}
