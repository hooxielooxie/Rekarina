//! AArch64 -> C, one instruction at a time: recomp/lifter.py's Lifter with simd='c' (the FP/SIMD words and CRC32 go to
//! simd_c.rs). Every string is the Python one's, character for character: the generated C must not change.

pub const COND_NAMES: [&str; 16] = ["eq", "ne", "cs", "cc", "mi", "pl", "vs", "vc", "hi", "ls", "ge", "lt", "gt", "le", "al", "nv"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Op,
    B,
    Bcond,
    Bl,
    Blr,
    Br,
    Ret,
    Trap,
}

impl Kind {
    pub fn name(self) -> &'static str {
        match self {
            Kind::Op => "op",
            Kind::B => "b",
            Kind::Bcond => "bcond",
            Kind::Bl => "bl",
            Kind::Blr => "blr",
            Kind::Br => "br",
            Kind::Ret => "ret",
            Kind::Trap => "trap",
        }
    }
}

/// A branch target: an address (b, bl, bcond) or a register expression (br, blr).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Target {
    None,
    Addr(u64),
    Reg(String),
}

/// lifter.py Insn.
#[derive(Clone, Debug)]
pub struct Insn {
    pub kind: Kind,
    pub code: String,
    pub target: Target,
    pub cond: Option<String>,
}

impl Insn {
    pub fn op(code: String) -> Insn {
        Insn { kind: Kind::Op, code, target: Target::None, cond: None }
    }
    fn trap(code: String) -> Insn {
        Insn { kind: Kind::Trap, code, target: Target::None, cond: None }
    }
    fn to(kind: Kind, t: u64) -> Insn {
        Insn { kind, code: String::new(), target: Target::Addr(t), cond: None }
    }
    fn reg(kind: Kind, r: String) -> Insn {
        Insn { kind, code: String::new(), target: Target::Reg(r), cond: None }
    }
    fn bcond(t: u64, cond: String) -> Insn {
        Insn { kind: Kind::Bcond, code: String::new(), target: Target::Addr(t), cond: Some(cond) }
    }
}

/// lifter.py Unsupported: its message.
pub type Lift = Result<Insn, String>;

#[inline]
pub fn bits(w: u32, lo: u32, n: u32) -> u32 {
    (w >> lo) & ((1u32 << n) - 1)
}

#[inline]
pub fn sext(v: u32, n: u32) -> i64 {
    let v = v as i64;
    if v & (1 << (n - 1)) != 0 {
        v - (1i64 << n)
    } else {
        v
    }
}

#[inline]
pub fn ones(n: u32) -> u64 {
    if n >= 64 {
        u64::MAX
    } else {
        (1u64 << n) - 1
    }
}

pub fn ror(v: u64, r: u32, size: u32) -> u64 {
    let r = r % size;
    if r == 0 {
        return v;
    }
    ((v >> r) | (v << (size - r))) & ones(size)
}

pub fn replicate(v: u64, esize: u32, size: u32) -> u64 {
    let mut out = 0u64;
    let mut i = 0;
    while i < size {
        out |= v << i;
        i += esize;
    }
    out
}

pub fn decode_bit_masks(n: u32, imms: u32, immr: u32, size: u32, immediate: bool) -> Result<(u64, u64), String> {
    let x = (n << 6) | (!imms & 0x3F);
    if x == 0 {
        return Err("reserved bitmask".into());
    }
    let length = 31 - x.leading_zeros();
    if length < 1 {
        return Err("reserved bitmask".into());
    }
    let levels = ones(length) as u32;
    if immediate && (imms & levels) == levels {
        return Err("reserved bitmask".into());
    }
    let s = imms & levels;
    let r = immr & levels;
    let diff = ((s as i64 - r as i64) & 0x3F) as u32;
    let esize = 1u32 << length;
    let d = diff & levels;
    let welem = ones(s + 1);
    let telem = ones(d + 1);
    let wmask = replicate(ror(welem, r, esize), esize, size);
    let tmask = replicate(telem, esize, size);
    Ok((wmask, tmask))
}

pub fn hx(v: u64) -> String {
    format!("0x{:x}ull", v)
}

// ---------------------------------------------------------------- register helpers

pub fn x(r: u32) -> String {
    if r == 31 {
        "0ull".into()
    } else {
        format!("c->x[{}]", r)
    }
}

pub fn xs(r: u32) -> String {
    if r == 31 {
        "c->sp".into()
    } else {
        format!("c->x[{}]", r)
    }
}

pub fn w32(r: u32) -> String {
    if r == 31 {
        "0u".into()
    } else {
        format!("(uint32_t)c->x[{}]", r)
    }
}

pub fn ws(r: u32) -> String {
    if r == 31 {
        "(uint32_t)c->sp".into()
    } else {
        format!("(uint32_t)c->x[{}]", r)
    }
}

pub fn reg(sf: u32, r: u32, sp: bool) -> String {
    if sf != 0 {
        if sp {
            xs(r)
        } else {
            x(r)
        }
    } else if sp {
        ws(r)
    } else {
        w32(r)
    }
}

/// Statement writing expr to Rd (zero-extending 32-bit results).
pub fn set_reg(sf: u32, r: u32, expr: &str, sp: bool) -> String {
    if r == 31 && !sp {
        return format!("(void)({});", expr);
    }
    let dst = if r == 31 { "c->sp".to_string() } else { format!("c->x[{}]", r) };
    if sf != 0 {
        format!("{} = (uint64_t)({});", dst, expr)
    } else {
        format!("{} = (uint32_t)({});", dst, expr)
    }
}

pub fn shift_expr(sf: u32, val: &str, typ: u32, amt: u32) -> String {
    if amt == 0 && typ != 3 {
        return val.to_string();
    }
    match typ {
        0 => format!("({} << {})", val, amt),
        1 => format!("({} >> {})", val, amt),
        2 => {
            if sf != 0 {
                format!("(uint64_t)((int64_t){} >> {})", val, amt)
            } else {
                format!("(uint32_t)((int32_t){} >> {})", val, amt)
            }
        }
        _ => format!("ROR{}({}, {})", if sf != 0 { 64 } else { 32 }, val, amt),
    }
}

pub fn extend_expr(r: u32, option: u32, shift: u32) -> String {
    let base = x(r);
    let e = match option {
        0 => format!("(uint64_t)(uint8_t){}", base),
        1 => format!("(uint64_t)(uint16_t){}", base),
        2 => format!("(uint64_t)(uint32_t){}", base),
        4 => format!("(uint64_t)(int64_t)(int8_t){}", base),
        5 => format!("(uint64_t)(int64_t)(int16_t){}", base),
        6 => format!("(uint64_t)(int64_t)(int32_t){}", base),
        _ => base,
    };
    if shift != 0 {
        format!("({} << {})", e, shift)
    } else {
        e
    }
}

pub fn cond_expr(cond: u32) -> String {
    if cond < 14 {
        format!("COND_{}(c)", COND_NAMES[cond as usize].to_uppercase())
    } else {
        "1".into()
    }
}

/// "+ n" or "- n" of a signed immediate, as the Python writes it.
fn signed_imm(v: i64) -> String {
    if v >= 0 {
        format!("+ {}", v)
    } else {
        format!("- {}", -v)
    }
}

pub trait Simd {
    fn dp(&self, w: u32, pc: u64) -> Result<String, String>;
    fn ldst(&self, w: u32, pc: u64) -> Result<String, String>;
    fn crc(&self, w: u32) -> Result<String, String>;
}

/// recomp/lifter.py Lifter (simd='c').
pub struct Lifter<S: Simd> {
    pub sc: S,
}

impl<S: Simd> Lifter<S> {
    /// pc is absolute.
    pub fn lift(&self, w: u32, pc: u64) -> Lift {
        let op0 = bits(w, 25, 4);
        if (op0 & 0b1110) == 0b1000 {
            return self.dp_imm(w, pc);
        }
        if (op0 & 0b1110) == 0b1010 {
            return self.branch_sys(w, pc);
        }
        if (op0 & 0b0101) == 0b0100 {
            return self.ldst(w, pc);
        }
        if (op0 & 0b0111) == 0b0101 {
            return self.dp_reg(w, pc);
        }
        if (op0 & 0b0111) == 0b0111 {
            return Ok(Insn::op(self.sc.dp(w, pc)?));
        }
        // padding, trap words (e7ffdefe), header data: trap if ever executed
        Ok(Insn::trap(format!("rt_udf(c, {});", hx(pc))))
    }

    // ------------------------------------------------------------ data processing (imm)

    fn dp_imm(&self, w: u32, pc: u64) -> Lift {
        let op = bits(w, 23, 3);
        let sf = bits(w, 31, 1);
        let (rd, rn) = (bits(w, 0, 5), bits(w, 5, 5));
        if op == 0 || op == 1 {
            // PC-relative
            let imm = sext((bits(w, 5, 19) << 2) | bits(w, 29, 2), 21);
            let val = if bits(w, 31, 1) != 0 {
                ((pc & !0xFFF) as i128 + ((imm as i128) << 12)) as u64
            } else {
                (pc as i128 + imm as i128) as u64
            };
            return Ok(Insn::op(set_reg(1, rd, &hx(val), false)));
        }
        if op == 2 {
            // add/sub imm
            let (opc, s, sh) = (bits(w, 30, 1), bits(w, 29, 1), bits(w, 22, 1));
            let imm = (bits(w, 10, 12) as u64) << (if sh != 0 { 12 } else { 0 });
            let a = reg(sf, rn, true);
            if s != 0 {
                let f = format!("{}{}", if opc != 0 { "subs" } else { "adds" }, if sf != 0 { "64" } else { "32" });
                return Ok(Insn::op(set_reg(sf, rd, &format!("{}(c, {}, {})", f, a, hx(imm)), false)));
            }
            return Ok(Insn::op(set_reg(sf, rd, &format!("{} {} {}", a, if opc != 0 { "-" } else { "+" }, hx(imm)), true)));
        }
        if op == 4 {
            // logical imm
            let (opc, n) = (bits(w, 29, 2), bits(w, 22, 1));
            if sf == 0 && n != 0 {
                return Err("logical imm N=1 32-bit".into());
            }
            let size = if sf != 0 { 64 } else { 32 };
            let (imm, _) = decode_bit_masks(n, bits(w, 10, 6), bits(w, 16, 6), size, true)?;
            let a = reg(sf, rn, false);
            return Ok(Insn::op(match opc {
                0 => set_reg(sf, rd, &format!("{} & {}", a, hx(imm)), true),
                1 => set_reg(sf, rd, &format!("{} | {}", a, hx(imm)), true),
                2 => set_reg(sf, rd, &format!("{} ^ {}", a, hx(imm)), true),
                _ => set_reg(sf, rd, &format!("logic{}(c, {} & {})", size, a, hx(imm)), false),
            }));
        }
        if op == 5 {
            // move wide
            let (opc, hw) = (bits(w, 29, 2), bits(w, 21, 2));
            if sf == 0 && hw > 1 {
                return Err("movw hw".into());
            }
            let imm = (bits(w, 5, 16) as u64) << (hw * 16);
            return match opc {
                0 => Ok(Insn::op(set_reg(sf, rd, &hx(!imm & ones(if sf != 0 { 64 } else { 32 })), false))),
                2 => Ok(Insn::op(set_reg(sf, rd, &hx(imm), false))),
                3 => {
                    let mask = !(0xFFFFu64 << (hw * 16));
                    Ok(Insn::op(set_reg(sf, rd, &format!("({} & {}) | {}", x(rd), hx(mask), hx(imm)), false)))
                }
                _ => Err("movw opc".into()),
            };
        }
        if op == 6 {
            // bitfield
            let (opc, n) = (bits(w, 29, 2), bits(w, 22, 1));
            let (immr, imms) = (bits(w, 16, 6), bits(w, 10, 6));
            let size = if sf != 0 { 64 } else { 32 };
            if n != sf {
                return Err("bitfield N".into());
            }
            let (wmask, tmask) = decode_bit_masks(n, imms, immr, size, false)?;
            let src = reg(sf, rn, false);
            let rot = if immr != 0 { format!("ROR{}({}, {})", size, src, immr) } else { src.clone() };
            return match opc {
                2 => Ok(Insn::op(set_reg(sf, rd, &format!("{} & {}", rot, hx(wmask & tmask)), false))),
                0 => {
                    let top = format!("(uint{}_t)(-(int{}_t)(({} >> {}) & 1))", size, size, src, imms);
                    Ok(Insn::op(set_reg(
                        sf,
                        rd,
                        &format!("({} & {}) | ({} & {})", top, hx(!tmask & ones(size)), rot, hx(wmask & tmask)),
                        false,
                    )))
                }
                1 => {
                    let dst = reg(sf, rd, false);
                    let bot = format!("(({} & {}) | ({} & {}))", dst, hx(!wmask & ones(size)), rot, hx(wmask));
                    Ok(Insn::op(set_reg(
                        sf,
                        rd,
                        &format!("({} & {}) | ({} & {})", dst, hx(!tmask & ones(size)), bot, hx(tmask)),
                        false,
                    )))
                }
                _ => Err("bitfield opc".into()),
            };
        }
        if op == 7 {
            // EXTR
            let (rm, lsb) = (bits(w, 16, 5), bits(w, 10, 6));
            let size = if sf != 0 { 64 } else { 32 };
            if lsb == 0 {
                return Ok(Insn::op(set_reg(sf, rd, &reg(sf, rm, false), false)));
            }
            return Ok(Insn::op(set_reg(
                sf,
                rd,
                &format!("({} >> {}) | ((uint{}_t){} << {})", reg(sf, rm, false), lsb, size, reg(sf, rn, false), size - lsb),
                false,
            )));
        }
        Err(format!("dp_imm {:08x}", w))
    }

    // ------------------------------------------------------------ branches / system

    fn branch_sys(&self, w: u32, pc: u64) -> Lift {
        if bits(w, 26, 5) == 0b00101 {
            // B / BL
            let t = (pc as i128 + sext(bits(w, 0, 26), 26) as i128 * 4) as u64;
            return Ok(Insn::to(if bits(w, 31, 1) != 0 { Kind::Bl } else { Kind::B }, t));
        }
        if bits(w, 25, 7) == 0b0101010 && bits(w, 4, 1) == 0 {
            // B.cond
            let t = (pc as i128 + sext(bits(w, 5, 19), 19) as i128 * 4) as u64;
            let cond = bits(w, 0, 4);
            if cond >= 14 {
                return Ok(Insn::to(Kind::B, t));
            }
            return Ok(Insn::bcond(t, format!("COND_{}(c)", COND_NAMES[cond as usize].to_uppercase())));
        }
        if bits(w, 25, 6) == 0b011010 {
            // CBZ/CBNZ
            let (sf, nz, rt) = (bits(w, 31, 1), bits(w, 24, 1), bits(w, 0, 5));
            let t = (pc as i128 + sext(bits(w, 5, 19), 19) as i128 * 4) as u64;
            return Ok(Insn::bcond(t, format!("{} {} 0", reg(sf, rt, false), if nz != 0 { "!=" } else { "==" })));
        }
        if bits(w, 25, 6) == 0b011011 {
            // TBZ/TBNZ
            let b = (bits(w, 31, 1) << 5) | bits(w, 19, 5);
            let (nz, rt) = (bits(w, 24, 1), bits(w, 0, 5));
            let t = (pc as i128 + sext(bits(w, 5, 14), 14) as i128 * 4) as u64;
            return Ok(Insn::bcond(t, format!("(({} >> {}) & 1) {} 0", x(rt), b, if nz != 0 { "!=" } else { "==" })));
        }
        if bits(w, 25, 7) == 0b1101011 {
            // branch register
            let (opc, rn) = (bits(w, 21, 4), bits(w, 5, 5));
            // Pointer authentication: the authenticated forms branch like the plain ones (lifter.py branch_sys).
            if bits(w, 16, 5) == 31 && bits(w, 11, 5) == 0b00001 {
                if opc <= 2 && bits(w, 0, 5) == 31 {
                    return Ok(match opc {
                        0 => Insn::reg(Kind::Br, x(rn)),
                        1 => Insn::reg(Kind::Blr, x(rn)),
                        _ => Insn { kind: Kind::Ret, code: String::new(), target: Target::None, cond: None },
                    });
                }
                if opc == 8 || opc == 9 {
                    return Ok(Insn::reg(if opc == 8 { Kind::Br } else { Kind::Blr }, x(rn)));
                }
            }
            if bits(w, 16, 5) != 31 || bits(w, 10, 6) != 0 || bits(w, 0, 5) != 0 {
                return Err("branch reg variant".into());
            }
            return match opc {
                0 => Ok(Insn::reg(Kind::Br, x(rn))),
                1 => Ok(Insn::reg(Kind::Blr, x(rn))),
                2 => Ok(Insn { kind: Kind::Ret, code: String::new(), target: Target::None, cond: None }),
                _ => Err("branch reg opc".into()),
            };
        }
        if bits(w, 24, 8) == 0b11010100 {
            // exception generation
            let (opc, ll, imm) = (bits(w, 21, 3), bits(w, 0, 5), bits(w, 5, 16));
            if opc == 0 && ll == 1 {
                return Ok(Insn::op(format!("rt_svc(c, {}, {});", imm, hx(pc))));
            }
            if opc == 1 && ll == 0 {
                return Ok(Insn::trap(format!("rt_brk(c, {}, {});", imm, hx(pc))));
            }
            return Err("exception".into());
        }
        if bits(w, 22, 10) == 0b1101010100 {
            return self.system(w);
        }
        Err(format!("branch_sys {:08x}", w))
    }

    fn system(&self, w: u32) -> Lift {
        let l = bits(w, 21, 1);
        let (op0, op1, crn, crm, op2, rt) =
            (bits(w, 19, 2), bits(w, 16, 3), bits(w, 12, 4), bits(w, 8, 4), bits(w, 5, 3), bits(w, 0, 5));
        if op0 == 0 && l == 0 {
            if crn == 2 && op1 == 3 && rt == 31 {
                return Ok(Insn::op("/* hint */".into()));
            }
            if crn == 3 && op1 == 3 && rt == 31 {
                if op2 == 2 {
                    return Ok(Insn::op("c->excl_addr = ~0ull;".into()));
                }
                // x86-64 is TSO: load-only or store-only barriers and ISB need no fence (lifter.py system)
                if ((op2 == 4 || op2 == 5) && (crm & 3 == 1 || crm & 3 == 2)) || op2 == 6 {
                    return Ok(Insn::op("__atomic_signal_fence(__ATOMIC_SEQ_CST);".into()));
                }
                return Ok(Insn::op("__atomic_thread_fence(__ATOMIC_SEQ_CST);".into()));
            }
            return Err(format!("pstate/system {:08x}", w));
        }
        if op0 == 1 {
            // SYS
            if l == 0 && op1 == 3 && crn == 7 && crm == 4 && op2 == 1 {
                // DC ZVA
                return Ok(Insn::op(format!(
                    "{{ uint64_t ma = {} & ~63ull; memset((void*)(uintptr_t)ma, 0, 64); RK_MARK(ma, 64); }}",
                    x(rt)
                )));
            }
            return Ok(Insn::op("/* cache maintenance */".into()));
        }
        let key = (op0, op1, crn, crm, op2);
        if l != 0 {
            // MRS
            let src = match key {
                (3, 3, 13, 0, 3) => "c->tpidrro",
                (3, 3, 13, 0, 2) => "c->tpidr",
                (3, 3, 14, 0, 0) => "19200000ull",
                (3, 3, 14, 0, 1) | (3, 3, 14, 0, 2) => "rt_ticks()",
                (3, 3, 4, 2, 0) => "c->nzcv",
                (3, 3, 4, 4, 0) => "c->fpcr",
                (3, 3, 4, 4, 1) => "c->fpsr",
                (3, 3, 0, 0, 7) => "4ull",
                (3, 3, 0, 0, 1) => "0x8444c004ull",
                _ => return Err(format!("mrs ({}, {}, {}, {}, {})", op0, op1, crn, crm, op2)),
            };
            return Ok(Insn::op(set_reg(1, rt, src, false)));
        }
        let v = x(rt);
        let dst = match key {
            (3, 3, 13, 0, 2) => format!("c->tpidr = {};", v),
            (3, 3, 4, 2, 0) => format!("c->nzcv = {} & 0xf0000000ull;", v),
            (3, 3, 4, 4, 0) => format!("c->fpcr = {} & 0x7c00000ull; rt_fpcr_sync(c);", v),
            (3, 3, 4, 4, 1) => format!("c->fpsr = {} & 0xf800009full;", v),
            _ => return Err(format!("msr ({}, {}, {}, {}, {})", op0, op1, crn, crm, op2)),
        };
        Ok(Insn::op(dst))
    }

    // ------------------------------------------------------------ loads / stores

    fn ldst(&self, w: u32, pc: u64) -> Lift {
        if bits(w, 26, 1) != 0 {
            return Ok(Insn::op(self.sc.ldst(w, pc)?));
        }
        if bits(w, 24, 6) == 0b001000 {
            return self.ldst_excl(w);
        }
        if bits(w, 27, 3) == 0b011 && bits(w, 24, 2) == 0 {
            // literal
            let (opc, rt) = (bits(w, 30, 2), bits(w, 0, 5));
            let addr = (pc as i128 + sext(bits(w, 5, 19), 19) as i128 * 4) as u64;
            return Ok(Insn::op(match opc {
                0 => set_reg(0, rt, &format!("LD32({})", hx(addr)), false),
                1 => set_reg(1, rt, &format!("LD64({})", hx(addr)), false),
                2 => set_reg(1, rt, &format!("(int64_t)(int32_t)LD32({})", hx(addr)), false),
                _ => "/* prfm */".into(),
            }));
        }
        if bits(w, 27, 3) == 0b101 {
            return self.ldst_pair(w);
        }
        if bits(w, 27, 3) == 0b111 {
            return self.ldst_reg(w);
        }
        if (w & 0xFFE00000) == 0xD9200000 && bits(w, 10, 2) != 0 {
            return Ok(self.stg(w));
        }
        Err(format!("ldst {:08x}", w))
    }

    /// STG: no MTE on Horizon, only the base writeback remains.
    fn stg(&self, w: u32) -> Insn {
        let (mode, rn) = (bits(w, 10, 2), bits(w, 5, 5));
        if mode == 2 {
            return Insn::op("/* stg */".into());
        }
        let off = sext(bits(w, 12, 9), 9) << 4;
        let dst = if rn == 31 { "c->sp".to_string() } else { format!("c->x[{}]", rn) };
        Insn::op(format!("{} = {} + {}; /* stg */", dst, xs(rn), hx(off as u64)))
    }

    fn ldst_excl(&self, w: u32) -> Lift {
        let (size, o2, l, o1, rs, rn, rt) =
            (bits(w, 30, 2), bits(w, 23, 1), bits(w, 22, 1), bits(w, 21, 1), bits(w, 16, 5), bits(w, 5, 5), bits(w, 0, 5));
        let nbits = 8u32 << size;
        let addr = xs(rn);
        if o1 != 0 {
            if o2 != 0 {
                return Ok(self.cas(size, rs, rt, &addr));
            }
            if bits(w, 31, 1) != 0 {
                return Ok(self.excl_pair(bits(w, 30, 1), l, rs, bits(w, 10, 5), rt, &addr));
            }
            return self.casp(bits(w, 30, 1), rs, rt, &addr);
        }
        if o2 == 0 {
            if l != 0 {
                return Ok(Insn::op(set_reg(1, rt, &format!("ldx{}(c, {})", nbits, addr), false)));
            }
            return Ok(Insn::op(format!(
                "{{ uint32_t st = stx{}(c, {}, {}); {} }}",
                nbits,
                addr,
                x(rt),
                set_reg(0, rs, "st", false)
            )));
        }
        if l != 0 {
            return Ok(Insn::op(set_reg(1, rt, &format!("lda{}({})", nbits, addr), false)));
        }
        Ok(Insn::op(format!("stl{}({}, {});", nbits, addr, x(rt))))
    }

    fn excl_pair(&self, sz: u32, l: u32, rs: u32, rt2: u32, rt: u32, addr: &str) -> Insn {
        if l != 0 {
            if sz != 0 {
                return Insn::op(format!(
                    "{{ __uint128_t p = ldxp128(c, {}); {} {} }}",
                    addr,
                    set_reg(1, rt, "(uint64_t)p", false),
                    set_reg(1, rt2, "(uint64_t)(p >> 64)", false)
                ));
            }
            return Insn::op(format!(
                "{{ uint64_t p = ldx64(c, {}); {} {} }}",
                addr,
                set_reg(0, rt, "p", false),
                set_reg(0, rt2, "p >> 32", false)
            ));
        }
        let st = if sz != 0 {
            format!("stxp128(c, {}, {}, {})", addr, x(rt), x(rt2))
        } else {
            format!("stx64(c, {}, (uint64_t){} | ((uint64_t){} << 32))", addr, w32(rt), w32(rt2))
        };
        Insn::op(format!("{{ uint32_t st = {}; {} }}", st, set_reg(0, rs, "st", false)))
    }

    fn cas(&self, size: u32, rs: u32, rt: u32, addr: &str) -> Insn {
        let t = format!("uint{}_t", 8u32 << size);
        // the address is taken before Rs, which may be the base, receives the old value; the store marks its page
        Insn::op(format!(
            "{{ uint64_t ma = {}; {t} e = ({t}){}; __atomic_compare_exchange_n(({t} *)(uintptr_t)ma, &e, ({t}){}, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST); RK_MARK(ma, {}); {} }}",
            addr,
            x(rs),
            x(rt),
            1u32 << size,
            set_reg((size == 3) as u32, rs, "e", false),
            t = t
        ))
    }

    fn casp(&self, sz: u32, rs: u32, rt: u32, addr: &str) -> Lift {
        if rs & 1 != 0 || rt & 1 != 0 {
            return Err("casp odd register".into());
        }
        let (t, e, v, lo, hi);
        if sz != 0 {
            t = "__uint128_t".to_string();
            e = format!("(({}){} << 64) | {}", t, x(rs + 1), x(rs));
            v = format!("(({}){} << 64) | {}", t, x(rt + 1), x(rt));
            lo = set_reg(1, rs, "(uint64_t)e", false);
            hi = set_reg(1, rs + 1, "(uint64_t)(e >> 64)", false);
        } else {
            t = "uint64_t".to_string();
            e = format!("(uint64_t){} | ((uint64_t){} << 32)", w32(rs), w32(rs + 1));
            v = format!("(uint64_t){} | ((uint64_t){} << 32)", w32(rt), w32(rt + 1));
            lo = set_reg(0, rs, "e", false);
            hi = set_reg(0, rs + 1, "e >> 32", false);
        }
        Ok(Insn::op(format!(
            "{{ uint64_t ma = {addr}; {t} e = {e}; __atomic_compare_exchange_n(({t} *)(uintptr_t)ma, &e, {v}, 0, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST); RK_MARK(ma, {n}); {lo} {hi} }}",
            t = t,
            e = e,
            addr = addr,
            v = v,
            n = if sz != 0 { 16 } else { 8 },
            lo = lo,
            hi = hi
        )))
    }

    fn atomic(&self, w: u32) -> Lift {
        let (size, a, r, rs, o3, opc, rn, rt) = (
            bits(w, 30, 2),
            bits(w, 23, 1),
            bits(w, 22, 1),
            bits(w, 16, 5),
            bits(w, 15, 1),
            bits(w, 12, 3),
            bits(w, 5, 5),
            bits(w, 0, 5),
        );
        let nbits = 8u32 << size;
        let t = format!("uint{}_t", nbits);
        let p = format!("({} *)(uintptr_t)ma", t); // ma: the address, taken before Rt (maybe the base) is set
        let v = format!("({}){}", t, x(rs));
        let order = ["__ATOMIC_RELAXED", "__ATOMIC_RELEASE", "__ATOMIC_ACQUIRE", "__ATOMIC_ACQ_REL"][(a << 1 | r) as usize];
        let expr;
        if o3 != 0 {
            if opc == 4 && rs == 31 {
                // LDAPR{B,H}: an acquire load is at least as strong
                return Ok(Insn::op(format!(
                    "{{ uint64_t ma = {}; {} }}",
                    xs(rn),
                    set_reg((size == 3) as u32, rt, &format!("__atomic_load_n({}, __ATOMIC_ACQUIRE)", p), false)
                )));
            }
            if opc != 0 {
                return Err("ldapr".into());
            }
            expr = format!("__atomic_exchange_n({}, {}, {})", p, v, order);
        } else if opc < 4 {
            let (f, operand) = match opc {
                0 => ("add", v.clone()),
                1 => ("and", format!("({})~{}", t, x(rs))),
                2 => ("xor", v.clone()),
                _ => ("or", v.clone()),
            };
            expr = format!("__atomic_fetch_{}({}, {}, {})", f, p, operand, order);
        } else {
            let f = ["smax", "smin", "umax", "umin"][(opc - 4) as usize];
            // (marks its page itself: runtime/cpu.h ATOMIC_MINMAX)
            expr = format!("atomic_{}{}(ma, {})", f, nbits, v);
            return Ok(Insn::op(format!("{{ uint64_t ma = {}; {} }}", xs(rn), set_reg((size == 3) as u32, rt, &expr, false))));
        }
        // the store marks its page (runtime/cpu.h, the soft write watch)
        Ok(Insn::op(format!(
            "{{ uint64_t ma = {}; {} old = {}; RK_MARK(ma, {}); {} }}",
            xs(rn),
            t,
            expr,
            nbits / 8,
            set_reg((size == 3) as u32, rt, "old", false)
        )))
    }

    fn ldst_pair(&self, w: u32) -> Lift {
        let (opc, mode, l) = (bits(w, 30, 2), bits(w, 23, 2), bits(w, 22, 1));
        let (imm7, rt2, rn, rt) = (sext(bits(w, 15, 7), 7), bits(w, 10, 5), bits(w, 5, 5), bits(w, 0, 5));
        if opc == 3 {
            return Err("pair opc 3".into());
        }
        let scale = if opc == 2 { 3 } else { 2 };
        let off = imm7 << scale;
        let base = xs(rn);
        let post = mode == 1;
        let wb = mode == 1 || mode == 3;
        let ea = if post {
            base.clone()
        } else if off >= 0 {
            format!("{} + {}", base, off)
        } else {
            format!("{} - {}", base, -off)
        };
        let mut lines = vec![format!("uint64_t ea = {};", ea)];
        if l != 0 {
            lines.push(
                match opc {
                    2 => "uint64_t a = LD64(ea), b = LD64(ea + 8);",
                    1 => "uint64_t a = (int64_t)(int32_t)LD32(ea), b = (int64_t)(int32_t)LD32(ea + 4);",
                    _ => "uint64_t a = LD32(ea), b = LD32(ea + 4);",
                }
                .to_string(),
            );
        } else if rn == 31 {
            // relative to the stack pointer: no write-watch mark; elsewhere one mark over the pair (runtime/cpu.h STP64)
            if opc == 2 {
                lines.push(format!("STS64(ea, {}); STS64(ea + 8, {});", x(rt), x(rt2)));
            } else {
                lines.push(format!("STS32(ea, {}); STS32(ea + 4, {});", w32(rt), w32(rt2)));
            }
        } else if opc == 2 {
            lines.push(format!("STP64(ea, {}, {});", x(rt), x(rt2)));
        } else {
            lines.push(format!("STP32(ea, {}, {});", w32(rt), w32(rt2)));
        }
        if wb {
            let dst = if rn == 31 { "c->sp".to_string() } else { format!("c->x[{}]", rn) };
            if !post {
                lines.push(format!("{} = ea;", dst));
            } else if off >= 0 {
                lines.push(format!("{} = ea + {};", dst, off));
            } else {
                lines.push(format!("{} = ea - {};", dst, -off));
            }
        }
        if l != 0 {
            lines.push(set_reg(1, rt, "a", false));
            lines.push(set_reg(1, rt2, "b", false));
        }
        Ok(Insn::op(format!("{{ {} }}", lines.join(" "))))
    }

    fn ldst_reg(&self, w: u32) -> Lift {
        let (size, opc, rn, rt) = (bits(w, 30, 2), bits(w, 22, 2), bits(w, 5, 5), bits(w, 0, 5));
        let base = xs(rn);
        let mut wb: Option<String> = None;
        let ea;
        if bits(w, 24, 2) == 1 {
            ea = format!("{} + {}", base, hx((bits(w, 10, 12) as u64) << size));
        } else {
            let kind = bits(w, 10, 2);
            if bits(w, 21, 1) != 0 {
                if kind == 0 {
                    return self.atomic(w);
                }
                if kind != 2 {
                    return Err("ldst reg pac".into());
                }
                let (rm, option, s) = (bits(w, 16, 5), bits(w, 13, 3), bits(w, 12, 1));
                if !matches!(option, 2 | 3 | 6 | 7) {
                    return Err("ldst reg option".into());
                }
                ea = format!("{} + {}", base, extend_expr(rm, option, if s != 0 { size } else { 0 }));
            } else {
                let sign_imm = signed_imm(sext(bits(w, 12, 9), 9));
                if kind == 0 || kind == 2 {
                    ea = format!("{} {}", base, sign_imm);
                } else if kind == 1 {
                    ea = base.clone();
                    wb = Some(format!("{} {}", base, sign_imm));
                } else {
                    ea = format!("{} {}", base, sign_imm);
                    wb = Some("ea".into());
                }
            }
        }
        let nbits = 8u32 << size;
        let mut parts: Vec<String>;
        let load: Option<String>;
        if opc == 0 {
            let s = if rn == 31 { "STS" } else { "ST" };
            parts = vec![format!("{}{}(ea, {});", s, nbits, if size == 3 { x(rt) } else { w32(rt) })];
            load = None;
        } else if opc == 1 {
            parts = vec![format!("uint64_t v = LD{}(ea);", nbits)];
            load = Some(set_reg(1, rt, "v", false));
        } else if size == 3 {
            return Ok(Insn::op("/* prfm */".into()));
        } else if size == 2 && opc == 3 {
            return Err("ldst size2 opc3".into());
        } else {
            parts = vec![format!("uint64_t v = (uint64_t)(int64_t)(int{}_t)LD{}(ea);", nbits, nbits)];
            load = Some(set_reg(if opc == 2 { 1 } else { 0 }, rt, "v", false));
        }
        parts.insert(0, format!("uint64_t ea = {};", ea));
        if let Some(wb) = wb {
            // writeback before the register load, so a load into rn wins
            parts.push(format!("{} = {};", if rn == 31 { "c->sp".to_string() } else { format!("c->x[{}]", rn) }, wb));
        }
        if let Some(load) = load {
            parts.push(load);
        }
        Ok(Insn::op(format!("{{ {} }}", parts.join(" "))))
    }

    // ------------------------------------------------------------ data processing (reg)

    fn dp_reg(&self, w: u32, _pc: u64) -> Lift {
        let sf = bits(w, 31, 1);
        let (rd, rn, rm) = (bits(w, 0, 5), bits(w, 5, 5), bits(w, 16, 5));
        let size = if sf != 0 { 64 } else { 32 };
        let op1 = bits(w, 28, 1);
        if op1 == 0 {
            if bits(w, 24, 4) == 0b1010 {
                // logical shifted
                let (opc, sh, n, amt) = (bits(w, 29, 2), bits(w, 22, 2), bits(w, 21, 1), bits(w, 10, 6));
                if sf == 0 && amt >= 32 {
                    return Err("logical shift amount".into());
                }
                let mut b = shift_expr(sf, &reg(sf, rm, false), sh, amt);
                if n != 0 {
                    b = format!("(uint{}_t)~{}", size, b);
                }
                let a = reg(sf, rn, false);
                let expr = match opc {
                    1 => format!("{} | {}", a, b),
                    2 => format!("{} ^ {}", a, b),
                    _ => format!("{} & {}", a, b),
                };
                if opc == 3 {
                    return Ok(Insn::op(set_reg(sf, rd, &format!("logic{}(c, (uint{}_t)({}))", size, size, expr), false)));
                }
                return Ok(Insn::op(set_reg(sf, rd, &expr, false)));
            }
            if bits(w, 24, 4) == 0b1011 {
                // add/sub shifted or extended
                let (op, s) = (bits(w, 30, 1), bits(w, 29, 1));
                let (a, b, sp_ok);
                if bits(w, 21, 1) == 0 {
                    let (sh, amt) = (bits(w, 22, 2), bits(w, 10, 6));
                    if sh == 3 {
                        return Err("add shift ror".into());
                    }
                    a = reg(sf, rn, false);
                    b = shift_expr(sf, &reg(sf, rm, false), sh, amt);
                    sp_ok = false;
                } else {
                    if bits(w, 22, 2) != 0 {
                        return Err("add ext opt".into());
                    }
                    let (option, amt) = (bits(w, 13, 3), bits(w, 10, 3));
                    a = reg(sf, rn, true);
                    let e = extend_expr(rm, option, amt);
                    b = if sf == 0 { format!("(uint32_t)({})", e) } else { e };
                    sp_ok = s == 0;
                }
                if s != 0 {
                    let f = format!("{}{}", if op != 0 { "subs" } else { "adds" }, size);
                    return Ok(Insn::op(set_reg(sf, rd, &format!("{}(c, {}, (uint{}_t)({}))", f, a, size, b), false)));
                }
                return Ok(Insn::op(set_reg(sf, rd, &format!("{} {} {}", a, if op != 0 { "-" } else { "+" }, b), sp_ok)));
            }
            return Err(format!("dp_reg {:08x}", w));
        }
        let op2 = bits(w, 21, 4);
        if bits(w, 24, 4) == 0b1011 {
            // 3-source
            let (op54, op31, o0, ra) = (bits(w, 29, 2), bits(w, 21, 3), bits(w, 15, 1), bits(w, 10, 5));
            if op54 != 0 {
                return Err("dp3 op54".into());
            }
            let sgn = if o0 != 0 { "-" } else { "+" };
            return match op31 {
                0 => Ok(Insn::op(set_reg(
                    sf,
                    rd,
                    &format!("{} {} {} * {}", reg(sf, ra, false), sgn, reg(sf, rn, false), reg(sf, rm, false)),
                    false,
                ))),
                1 => Ok(Insn::op(set_reg(
                    1,
                    rd,
                    &format!("{} {} (uint64_t)((int64_t)(int32_t){} * (int64_t)(int32_t){})", x(ra), sgn, w32(rn), w32(rm)),
                    false,
                ))),
                5 => Ok(Insn::op(set_reg(
                    1,
                    rd,
                    &format!("{} {} (uint64_t){} * (uint64_t){}", x(ra), sgn, w32(rn), w32(rm)),
                    false,
                ))),
                2 => Ok(Insn::op(set_reg(
                    1,
                    rd,
                    &format!("(uint64_t)(((__int128)(int64_t){} * (__int128)(int64_t){}) >> 64)", x(rn), x(rm)),
                    false,
                ))),
                6 => Ok(Insn::op(set_reg(
                    1,
                    rd,
                    &format!("(uint64_t)(((unsigned __int128){} * {}) >> 64)", x(rn), x(rm)),
                    false,
                ))),
                _ => Err("dp3".into()),
            };
        }
        if op2 == 0 {
            // add/sub with carry
            let (op, s) = (bits(w, 30, 1), bits(w, 29, 1));
            let f = format!("{}{}{}", if op != 0 { "sbc" } else { "adc" }, if s != 0 { "s" } else { "" }, size);
            return Ok(Insn::op(set_reg(sf, rd, &format!("{}(c, {}, {})", f, reg(sf, rn, false), reg(sf, rm, false)), false)));
        }
        if op2 == 2 {
            // conditional compare
            let (op, imm_form, cond, nzcv) = (bits(w, 30, 1), bits(w, 11, 1), bits(w, 12, 4), bits(w, 0, 4));
            let b = if imm_form != 0 { hx(rm as u64) } else { reg(sf, rm, false) };
            let f = format!("{}{}", if op != 0 { "subs" } else { "adds" }, size);
            return Ok(Insn::op(format!(
                "if ({}) (void){}(c, {}, {}); else c->nzcv = {};",
                cond_expr(cond),
                f,
                reg(sf, rn, false),
                b,
                hx((nzcv as u64) << 28)
            )));
        }
        if op2 == 4 {
            // conditional select
            let (op, o2, cond) = (bits(w, 30, 1), bits(w, 10, 2), bits(w, 12, 4));
            let b = reg(sf, rm, false);
            let alt = match (op, o2) {
                (0, 0) => b.clone(),
                (0, 1) => format!("{} + 1", b),
                (1, 0) => format!("~{}", b),
                (1, 1) => format!("-{}", b),
                _ => return Err("csel variant".into()),
            };
            return Ok(Insn::op(set_reg(
                sf,
                rd,
                &format!("({}) ? {} : (uint{}_t)({})", cond_expr(cond), reg(sf, rn, false), size, alt),
                false,
            )));
        }
        if op2 == 6 {
            let opcode = bits(w, 10, 6);
            if bits(w, 30, 1) != 0 {
                // 1-source
                if bits(w, 16, 5) == 1 && sf != 0 && opcode <= 17 {
                    return Ok(Insn::op("/* pac */".into()));
                }
                if bits(w, 16, 5) != 0 {
                    return Err("dp1 opcode2".into());
                }
                let a = reg(sf, rn, false);
                let expr = match opcode {
                    0 => format!("rbit{}({})", size, a),
                    1 => format!("rev16_{}({})", size, a),
                    2 => {
                        if sf == 0 {
                            format!("__builtin_bswap32({})", a)
                        } else {
                            format!("rev32_64({})", a)
                        }
                    }
                    3 if sf != 0 => format!("__builtin_bswap64({})", a),
                    4 => format!("clz{}({})", size, a),
                    5 => format!("cls{}({})", size, a),
                    _ => return Err("dp1".into()),
                };
                return Ok(Insn::op(set_reg(sf, rd, &expr, false)));
            }
            if (16..=23).contains(&opcode) {
                // CRC32
                return Ok(Insn::op(self.sc.crc(w)?));
            }
            if opcode == 12 && sf != 0 {
                // PACGA: any deterministic mix of the two operands serves (lifter.py dp_reg)
                let mix = format!("(({} ^ ({} * 0x9E3779B97F4A7C15ull)) * 0xBF58476D1CE4E5B9ull)", x(rn), xs(rm));
                return Ok(Insn::op(set_reg(1, rd, &format!("(({} ^ ({} >> 31)) & 0xFFFFFFFF00000000ull)", mix, mix), false)));
            }
            let (a, b) = (reg(sf, rn, false), reg(sf, rm, false));
            let expr = match opcode {
                2 => format!("udiv{}({}, {})", size, a, b),
                3 => format!("sdiv{}({}, {})", size, a, b),
                8 => format!("{} << ({} & {})", a, b, size - 1),
                9 => format!("{} >> ({} & {})", a, b, size - 1),
                10 => format!("(uint{}_t)((int{}_t){} >> ({} & {}))", size, size, a, b, size - 1),
                11 => format!("ROR{}({}, {} & {})", size, a, b, size - 1),
                _ => return Err("dp2".into()),
            };
            return Ok(Insn::op(set_reg(sf, rd, &expr, false)));
        }
        Err(format!("dp_reg {:08x}", w))
    }
}
