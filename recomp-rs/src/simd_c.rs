//! Portable C lowering of AArch64 FP / AdvSIMD / crypto / CRC32: recomp/simd_c.py's SimdC, string for string.

use crate::lifter::{bits, extend_expr, hx, set_reg, sext, x, xs, Simd, COND_NAMES};

pub type R = Result<String, String>;

macro_rules! bail {
    ($($t:tt)*) => { return Err(format!($($t)*)) };
}

pub fn lop(name: &str, u: u32) -> String {
    format!("LOP_{}{}", name, if u != 0 { " | LOP_U" } else { "" })
}

pub fn vu(sz: u32) -> &'static str {
    ["vu8", "vu16", "vu32", "vu64"][sz as usize]
}

pub fn vs(sz: u32) -> &'static str {
    ["vs8", "vs16", "vs32", "vs64"][sz as usize]
}

pub fn ut(sz: u32) -> &'static str {
    ["uint8_t", "uint16_t", "uint32_t", "uint64_t"][sz as usize]
}

pub fn vr(t: &str, n: u32) -> String {
    format!("VREG({}, {})", t, n)
}

pub fn vq(t: &str, q: u32, n: u32) -> String {
    if q != 0 {
        format!("VREG({}, {})", t, n)
    } else {
        format!("VQ({}, 0, {})", t, n)
    }
}

pub fn vwr(t: &str, q: u32, d: u32, e: &str) -> String {
    format!("VW({}, {}, {}, {});", t, q, d, e)
}

pub fn cond(c: u32) -> String {
    if c < 14 {
        format!("COND_{}(c)", COND_NAMES[c as usize].to_uppercase())
    } else {
        "1".into()
    }
}

#[allow(clippy::too_many_arguments)]
pub fn gen(op: &str, sz: u32, ne: u32, d: u32, szd: u32, offd: u32, keep: u32, n: i64, szn: u32, offn: u32, m: i64, szm: u32,
           offm: u32, bidx: i64, bimm: u64) -> String {
    format!(
        "sl_gen(c, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {});",
        op, sz, ne, d, szd, offd, keep, n, szn, offn, m, szm, offm, bidx, hx(bimm)
    )
}

/// gen with the defaults of m, szm, offm, bidx, bimm (-1, 0, 0, -1, 0).
#[allow(clippy::too_many_arguments)]
fn gen9(op: &str, sz: u32, ne: u32, d: u32, szd: u32, offd: u32, keep: u32, n: i64, szn: u32, offn: u32) -> String {
    gen(op, sz, ne, d, szd, offd, keep, n, szn, offn, -1, 0, 0, -1, 0)
}

/// Lane-wise op, all operands the same size.
pub fn same(op: &str, sz: u32, ne: u32, d: u32, n: u32, m: i64, bimm: u64, bidx: i64) -> String {
    gen(op, sz, ne, d, sz, 0, 0, n as i64, sz, 0, m, sz, 0, bidx, bimm)
}

fn same3(op: &str, sz: u32, ne: u32, d: u32, n: u32, m: u32) -> String {
    same(op, sz, ne, d, n, m as i64, 0, -1)
}

pub fn lanes(q: u32, sz: u32) -> u32 {
    (8 << q) >> sz
}

pub fn shuf(a: &str, b: &str, idx: &[u32]) -> String {
    let list: Vec<String> = idx.iter().map(|i| i.to_string()).collect();
    format!("SHUF({}, {}, {})", a, b, list.join(", "))
}

pub fn u128s(v: u128) -> String {
    let lo = v as u64;
    let hi = (v >> 64) as u64;
    if hi != 0 {
        format!("((u128){} << 64 | {})", hx(hi), hx(lo))
    } else {
        hx(lo)
    }
}

/// FT: (F, VT, VU, T, SF, SU, SET) by sz.
pub struct Ft {
    pub f: &'static str,
    pub vt: &'static str,
    pub vu: &'static str,
    pub sf: &'static str,
    pub su: &'static str,
    pub set: &'static str,
}

pub fn ft(sz: u32) -> Ft {
    if sz == 0 {
        Ft { f: "s", vt: "vf32", vu: "vu32", sf: "VSF32", su: "VS32", set: "FP_SETS" }
    } else {
        Ft { f: "d", vt: "vf64", vu: "vu64", sf: "VSF64", su: "VS64", set: "FP_SETD" }
    }
}

fn fop3(u: u32, a: u32, opc: u32) -> Option<&'static str> {
    Some(match (u, a, opc) {
        (0, 0, 0b11000) => "FOP_MAXNM",
        (0, 0, 0b11010) => "FOP_ADD",
        (0, 0, 0b11011) => "FOP_MULX",
        (0, 0, 0b11110) => "FOP_MAX",
        (0, 0, 0b11111) => "FOP_RECPS",
        (0, 1, 0b11000) => "FOP_MINNM",
        (0, 1, 0b11010) => "FOP_SUB",
        (0, 1, 0b11110) => "FOP_MIN",
        (0, 1, 0b11111) => "FOP_RSQRTS",
        (1, 0, 0b11011) => "FOP_MUL",
        (1, 0, 0b11111) => "FOP_DIV",
        (1, 1, 0b11010) => "FOP_ABD",
        _ => return None,
    })
}

fn fpairv(u: u32, a: u32, opc: u32) -> Option<&'static str> {
    Some(match (u, a, opc) {
        (1, 0, 0b11000) => "FOP_MAXNM",
        (1, 1, 0b11000) => "FOP_MINNM",
        (1, 0, 0b11010) => "FOP_ADD",
        (1, 0, 0b11110) => "FOP_MAX",
        (1, 1, 0b11110) => "FOP_MIN",
        _ => return None,
    })
}

fn fcmp3(u: u32, a: u32, opc: u32) -> Option<u32> {
    Some(match (u, a, opc) {
        (0, 0, 0b11100) => 0,
        (1, 0, 0b11100) => 1,
        (1, 1, 0b11100) => 2,
        (1, 0, 0b11101) => 3,
        (1, 1, 0b11101) => 4,
        _ => return None,
    })
}

pub fn vfp_expand_imm(imm8: u64, n: u32) -> u64 {
    let e: u32 = if n == 32 { 8 } else { 11 };
    let f = n - e - 1;
    let sign = imm8 >> 7;
    let b6 = (imm8 >> 6) & 1;
    let exp = ((b6 ^ 1) << (e - 1)) | ((if b6 != 0 { (1u64 << (e - 3)) - 1 } else { 0 }) << 2) | ((imm8 >> 4) & 3);
    let frac = (imm8 & 15) << (f - 4);
    (sign << (n - 1)) | (exp << f) | frac
}

pub fn simd_expand_imm(op: u32, cmode: u32, imm8: u64) -> u64 {
    let c = cmode >> 1;
    match c {
        0 => (imm8 << 32) | imm8,
        1 => ((imm8 << 8) << 32) | (imm8 << 8),
        2 => ((imm8 << 16) << 32) | (imm8 << 16),
        3 => ((imm8 << 24) << 32) | (imm8 << 24),
        4 => (0..64).step_by(16).map(|s| imm8 << s).sum(),
        5 => (0..64).step_by(16).map(|s| (imm8 << 8) << s).sum(),
        6 => {
            let v = if cmode & 1 == 0 { (imm8 << 8) | 0xFF } else { (imm8 << 16) | 0xFFFF };
            (v << 32) | v
        }
        _ => {
            if cmode & 1 == 0 && op == 0 {
                (0..64).step_by(8).map(|s| imm8 << s).sum()
            } else if cmode & 1 == 0 {
                let mut imm = 0u64;
                for i in 0..8 {
                    if (imm8 >> i) & 1 != 0 {
                        imm |= 0xFFu64 << (8 * i);
                    }
                }
                imm
            } else if op == 0 {
                let v = vfp_expand_imm(imm8, 32);
                (v << 32) | v
            } else {
                vfp_expand_imm(imm8, 64)
            }
        }
    }
}

/// Lane indices (into SHUF(a, b)) of the left / right operands of a pairwise op (simd_c.py _pair_idx).
fn pair_idx(q: u32, sz: u32) -> (Vec<u32>, Vec<u32>) {
    let (ne, nl) = (lanes(q, sz), 16 >> sz);
    let mut src: Vec<u32> = (0..ne).collect();
    src.extend((0..ne).map(|i| nl + i));
    let mut ev: Vec<u32> = (0..ne).map(|k| src[(2 * k) as usize]).collect();
    let mut od: Vec<u32> = (0..ne).map(|k| src[(2 * k + 1) as usize]).collect();
    for _ in 0..(nl - ne) {
        ev.push(ne % nl);
        od.push(ne % nl);
    }
    (ev, od)
}

fn imm5_split(imm5: u32) -> Result<(u32, u32), String> {
    if imm5 & 15 == 0 {
        bail!("copy imm5");
    }
    let sz = imm5.trailing_zeros();
    Ok((sz, imm5 >> (sz + 1)))
}

pub struct SimdC;

impl Simd for SimdC {
    fn dp(&self, w: u32, pc: u64) -> R {
        self.dp_(w, pc)
    }
    fn ldst(&self, w: u32, pc: u64) -> R {
        self.ldst_(w, pc)
    }
    fn crc(&self, w: u32) -> R {
        self.crc_(w)
    }
}

impl SimdC {
    // ------------------------------------------------------------ top level

    fn dp_(&self, w: u32, _pc: u64) -> R {
        let (op0, op1, op2, op3) = (bits(w, 28, 4), bits(w, 23, 2), bits(w, 19, 4), bits(w, 10, 9));
        if op0 == 0b0100 && op1 & 2 == 0 && (op2 & 7) == 5 && (op3 & 0b110000011) == 0b10 {
            return self.crypto_aes(w);
        }
        if op0 == 0b0101 && op1 & 2 == 0 && op2 & 4 == 0 && (op3 & 0b000100011) == 0 {
            return self.crypto_sha3(w);
        }
        if op0 == 0b0101 && op1 & 2 == 0 && (op2 & 7) == 5 && (op3 & 0b110000011) == 0b10 {
            return self.crypto_sha2(w);
        }
        if (op0 & 0b1101) == 0b0101 {
            // AdvSIMD scalar
            if op1 == 0 && op2 & 0b1100 == 0 && (op3 & 0b000100001) == 1 {
                return self.scalar_copy(w);
            }
            if op1 & 2 == 0 && (op2 & 7) == 4 && (op3 & 0b110000011) == 0b10 {
                return self.misc2(w, true);
            }
            if op1 & 2 == 0 && (op2 & 7) == 6 && (op3 & 0b110000011) == 0b10 {
                return self.scalar_pairwise(w);
            }
            if op1 & 2 == 0 && op2 & 4 != 0 && (op3 & 3) == 0 {
                return self.three_diff(w, true);
            }
            if op1 & 2 == 0 && op2 & 4 != 0 && op3 & 1 != 0 {
                return self.three_same(w, true);
            }
            if op1 == 2 && op3 & 1 != 0 {
                return self.shift_imm(w, true);
            }
            if op1 & 2 != 0 && op3 & 1 == 0 {
                return self.indexed(w, true);
            }
            bail!("simd scalar {:08x}", w);
        }
        if (op0 & 0b1011) == 0 && op1 & 2 == 0 && op2 & 4 == 0 && (op3 & 0b000100011) == 0 {
            return self.tbl(w);
        }
        if (op0 & 0b1011) == 0 && op1 & 2 == 0 && op2 & 4 == 0 && (op3 & 0b000100011) == 2 {
            return self.permute(w);
        }
        if (op0 & 0b1011) == 0b0010 && op1 & 2 == 0 && op2 & 4 == 0 && (op3 & 0b000100001) == 0 {
            return self.ext(w);
        }
        if (op0 & 0b1001) == 0 {
            // AdvSIMD vector
            if op1 == 0 && op2 & 0b1100 == 0 && (op3 & 0b000100001) == 1 {
                return self.copy(w);
            }
            if op1 & 2 == 0 && op2 & 4 == 0 && (op3 & 0b000100001) == 0b000100001 {
                return self.three_ext(w);
            }
            if op1 & 1 != 0 && op2 == 0b1111 && (op3 & 0b110000011) == 0b10 {
                return self.misc2_fp16(w);
            }
            if op1 & 2 == 0 && op2 & 4 != 0 && op3 & 1 != 0 {
                return self.three_same(w, false);
            }
            if op1 & 2 == 0 && op2 & 4 != 0 && (op3 & 3) == 0 {
                return self.three_diff(w, false);
            }
            if op1 & 2 == 0 && (op2 & 7) == 4 && (op3 & 0b110000011) == 0b10 {
                return self.misc2(w, false);
            }
            if op1 & 2 == 0 && (op2 & 7) == 6 && (op3 & 0b110000011) == 0b10 {
                return self.across(w);
            }
            if op1 == 2 && op2 == 0 && op3 & 1 != 0 {
                return self.modimm(w);
            }
            if op1 == 2 && op2 != 0 && op3 & 1 != 0 {
                return self.shift_imm(w, false);
            }
            if op1 & 2 != 0 && op3 & 1 == 0 {
                return self.indexed(w, false);
            }
            bail!("simd vector {:08x}", w);
        }
        if (op0 & 0b0101) == 0b0001 {
            // scalar FP
            if bits(w, 29, 1) != 0 || (bits(w, 31, 1) != 0 && (op1 & 2 != 0 || (op2 & 4 != 0 && op3 & 0b111111 != 0))) {
                bail!("fp M/S");
            }
            if op1 & 2 != 0 {
                return self.fp_dp3(w);
            }
            if op2 & 4 == 0 {
                return self.fp_fixed(w);
            }
            if (op3 & 0b111111) == 0 {
                return self.fp_int(w);
            }
            if (op3 & 0b11111) == 0b10000 {
                return self.fp_dp1(w);
            }
            if (op3 & 0b1111) == 0b1000 {
                return self.fp_cmp(w);
            }
            if (op3 & 0b111) == 0b100 {
                return self.fp_imm(w);
            }
            if (op3 & 3) == 1 {
                return self.fp_ccmp(w);
            }
            if (op3 & 3) == 2 {
                return self.fp_dp2(w);
            }
            if (op3 & 3) == 3 {
                return self.fp_csel(w);
            }
            bail!("fp op3");
        }
        bail!("fp/simd {:08x}", w)
    }

    // ------------------------------------------------------------ crypto

    fn crypto_aes(&self, w: u32) -> R {
        if bits(w, 22, 2) != 0 {
            bail!("aes size");
        }
        let opc = bits(w, 12, 5);
        if !(4..=7).contains(&opc) {
            bail!("aes opcode");
        }
        Ok(format!("sv_aes(c, {}, {}, {});", opc - 4, bits(w, 0, 5), bits(w, 5, 5)))
    }

    fn crypto_sha3(&self, w: u32) -> R {
        if bits(w, 22, 2) != 0 {
            bail!("sha size");
        }
        let (opc, d, n, m) = (bits(w, 12, 3), bits(w, 0, 5), bits(w, 5, 5), bits(w, 16, 5));
        match opc {
            0..=2 => Ok(format!("sv_sha1hash(c, {}, {}, {}, {});", opc, d, n, m)),
            3 => Ok(format!("sv_sha_misc(c, 0, {}, {}, {});", d, n, m)),
            4 | 5 => Ok(format!("sv_sha256hash(c, {}, {}, {}, {});", (opc == 4) as u32, d, n, m)),
            6 => Ok(format!("sv_sha_misc(c, 3, {}, {}, {});", d, n, m)),
            _ => bail!("sha3 opcode"),
        }
    }

    fn crypto_sha2(&self, w: u32) -> R {
        if bits(w, 22, 2) != 0 {
            bail!("sha size");
        }
        let (opc, d, n) = (bits(w, 12, 5), bits(w, 0, 5), bits(w, 5, 5));
        let op = match opc {
            0 => 4,
            1 => 1,
            2 => 2,
            _ => bail!("sha2 opcode"),
        };
        Ok(format!("sv_sha_misc(c, {}, {}, {}, 0);", op, d, n))
    }

    // ------------------------------------------------------------ copy / permute / table

    fn scalar_copy(&self, w: u32) -> R {
        if bits(w, 29, 1) != 0 || bits(w, 11, 4) != 0 {
            bail!("scalar copy");
        }
        let (sz, idx) = imm5_split(bits(w, 16, 5))?;
        if sz > 3 {
            bail!("scalar dup size");
        }
        let (d, n) = (bits(w, 0, 5), bits(w, 5, 5));
        Ok(format!("c->v[{}] = (({} *)&c->v[{}])[{}];", d, ["uint8_t", "sa16", "sa32", "sa64"][sz as usize], n, idx))
    }

    fn copy(&self, w: u32) -> R {
        let (q, op, imm5, imm4) = (bits(w, 30, 1), bits(w, 29, 1), bits(w, 16, 5), bits(w, 11, 4));
        let (d, n) = (bits(w, 0, 5), bits(w, 5, 5));
        let (sz, idx) = imm5_split(imm5)?;
        if sz > 3 {
            bail!("copy size");
        }
        let p = ["uint8_t", "sa16", "sa32", "sa64"][sz as usize];
        if op != 0 {
            if q == 0 {
                bail!("ins elem Q");
            }
            let idx2 = imm4 >> sz;
            return Ok(format!("(({p} *)&c->v[{}])[{}] = (({p} *)&c->v[{}])[{}];", d, idx, n, idx2, p = p));
        }
        match imm4 {
            0 => {
                // DUP (element)
                if sz == 3 && q == 0 {
                    bail!("dup 1d");
                }
                let nl = 16 >> sz;
                let t = vu(sz);
                Ok(vwr(t, q, d, &shuf(&vr(t, n), &vr(t, n), &vec![idx; nl as usize])))
            }
            1 => {
                // DUP (general)
                if sz == 3 && q == 0 {
                    bail!("dup 1d");
                }
                Ok(vwr(vu(sz), q, d, &format!("({}){{}} + ({}){}", vu(sz), ut(sz), x(n))))
            }
            3 => {
                // INS (general)
                if q == 0 {
                    bail!("ins Q");
                }
                Ok(format!("(({} *)&c->v[{}])[{}] = ({}){};", p, d, idx, ut(sz), x(n)))
            }
            5 => {
                // SMOV
                if sz >= 2 + q {
                    bail!("smov size");
                }
                let st = ["int8_t", "int16_t", "int32_t"][sz as usize];
                Ok(set_reg(q, d, &format!("(uint64_t)(int64_t)({})(({} *)&c->v[{}])[{}]", st, p, n, idx), false))
            }
            7 => {
                // UMOV
                if (q != 0 && sz != 3) || (q == 0 && sz == 3) {
                    bail!("umov size");
                }
                Ok(set_reg(q, d, &format!("(({} *)&c->v[{}])[{}]", p, n, idx), false))
            }
            _ => bail!("copy imm4"),
        }
    }

    fn permute(&self, w: u32) -> R {
        let (q, sz, m, opc, n, d) = (bits(w, 30, 1), bits(w, 22, 2), bits(w, 16, 5), bits(w, 12, 3), bits(w, 5, 5), bits(w, 0, 5));
        if opc == 0 || opc == 4 || (sz == 3 && q == 0) {
            bail!("permute");
        }
        let (ne, nl) = (lanes(q, sz), 16 >> sz);
        let part = opc >> 2;
        let kind = opc & 3;
        let mut idx = Vec::new();
        for i in 0..ne {
            if kind == 1 {
                let j = 2 * i + part;
                idx.push(if j < ne { j } else { nl + j - ne });
            } else if kind == 2 {
                let p = i & !1;
                idx.push(if i & 1 == 0 { p + part } else { nl + p + part });
            } else {
                let base = part * ne / 2;
                idx.push(if i & 1 == 0 { base + i / 2 } else { nl + base + i / 2 });
            }
        }
        for _ in 0..(nl - ne) {
            idx.push(0);
        }
        let t = vu(sz);
        Ok(vwr(t, q, d, &shuf(&vr(t, n), &vr(t, m), &idx)))
    }

    fn ext(&self, w: u32) -> R {
        let (q, m, imm4, n, d) = (bits(w, 30, 1), bits(w, 16, 5), bits(w, 11, 4), bits(w, 5, 5), bits(w, 0, 5));
        if bits(w, 22, 2) != 0 || (q == 0 && imm4 >= 8) {
            bail!("ext");
        }
        let idx: Vec<u32> = if q != 0 {
            (0..16).map(|i| imm4 + i).collect()
        } else {
            let mut v: Vec<u32> = (0..8).map(|i| if imm4 + i < 8 { imm4 + i } else { 16 + imm4 + i - 8 }).collect();
            v.extend([0u32; 8]);
            v
        };
        Ok(vwr("vu8", q, d, &shuf(&vr("vu8", n), &vr("vu8", m), &idx)))
    }

    fn tbl(&self, w: u32) -> R {
        let (q, m, ln, op, n, d) = (bits(w, 30, 1), bits(w, 16, 5), bits(w, 13, 2), bits(w, 12, 1), bits(w, 5, 5), bits(w, 0, 5));
        if bits(w, 22, 2) != 0 {
            bail!("tbl op2");
        }
        Ok(format!("sv_tbl(c, {}, {}, {}, {}, {}, {});", q, ln, op, d, n, m))
    }

    // ------------------------------------------------------------ three same

    fn three_same(&self, w: u32, scalar: bool) -> R {
        let (q, u, sz, m, opc, n, d) =
            (bits(w, 30, 1), bits(w, 29, 1), bits(w, 22, 2), bits(w, 16, 5), bits(w, 11, 5), bits(w, 5, 5), bits(w, 0, 5));
        if opc >= 0b11000 {
            return self.three_same_fp(w, scalar);
        }
        if scalar {
            return self.three_same_scalar(u, sz, opc, d, n, m);
        }
        if sz == 3 && q == 0 && opc != 3 {
            bail!("3same 1d");
        }
        let ne = lanes(q, sz);
        let (t, s) = (vu(sz), vs(sz));
        let (a, b, o) = (vr(t, n), vr(t, m), vr(t, d));
        let (sa, sb) = (vr(s, n), vr(s, m));
        let (xx, yy) = if u != 0 { (a.clone(), b.clone()) } else { (sa.clone(), sb.clone()) };
        if matches!(opc, 0 | 2 | 4 | 14 | 15 | 12 | 13) && sz == 3 {
            bail!("3same size");
        }
        match opc {
            0 => return Ok(same3(&lop("HADD", u), sz, ne, d, n, m)),
            1 => return Ok(vwr(t, q, d, &format!("({})__builtin_elementwise_add_sat({}, {})", t, xx, yy))),
            2 => return Ok(same3(&lop("RHADD", u), sz, ne, d, n, m)),
            3 => {
                let (a64, b64, o64) = (vr("vu64", n), vr("vu64", m), vr("vu64", d));
                let e = if u == 0 {
                    match sz {
                        0 => format!("{} & {}", a64, b64),
                        1 => format!("{} & ~{}", a64, b64),
                        2 => format!("{} | {}", a64, b64),
                        _ => format!("{} | ~{}", a64, b64),
                    }
                } else {
                    match sz {
                        0 => format!("{} ^ {}", a64, b64),
                        1 => format!("({} & {}) | (~{} & {})", o64, a64, o64, b64),
                        2 => format!("({} & ~{}) | ({} & {})", o64, b64, a64, b64),
                        _ => format!("({} & {}) | ({} & ~{})", o64, b64, a64, b64),
                    }
                };
                return Ok(vwr("vu64", q, d, &e));
            }
            4 => return Ok(same3(&lop("HSUB", u), sz, ne, d, n, m)),
            5 => return Ok(vwr(t, q, d, &format!("({})__builtin_elementwise_sub_sat({}, {})", t, xx, yy))),
            6 => return Ok(vwr(t, q, d, &format!("({})({} > {})", t, xx, yy))),
            7 => return Ok(vwr(t, q, d, &format!("({})({} >= {})", t, xx, yy))),
            8..=11 => return Ok(same3(&lop(["SHL", "QSHL", "RSHL", "QRSHL"][(opc - 8) as usize], u), sz, ne, d, n, m)),
            12 => return Ok(vwr(t, q, d, &format!("({})__builtin_elementwise_max({}, {})", t, xx, yy))),
            13 => return Ok(vwr(t, q, d, &format!("({})__builtin_elementwise_min({}, {})", t, xx, yy))),
            14 | 15 => {
                let e = format!(
                    "({})__builtin_elementwise_max({}, {}) - ({})__builtin_elementwise_min({}, {})",
                    t, xx, yy, t, xx, yy
                );
                return Ok(vwr(t, q, d, &if opc == 15 { format!("{} + ({})", o, e) } else { e }));
            }
            16 => return Ok(vwr(t, q, d, &format!("{} {} {}", a, if u != 0 { "-" } else { "+" }, b))),
            17 => {
                return Ok(vwr(
                    t,
                    q,
                    d,
                    &if u != 0 { format!("({})({} == {})", t, a, b) } else { format!("({})(({} & {}) != 0)", t, a, b) },
                ))
            }
            _ => {}
        }
        if sz == 3 && opc != 23 {
            bail!("3same size");
        }
        match opc {
            18 => Ok(vwr(t, q, d, &format!("{} {} {} * {}", o, if u != 0 { "-" } else { "+" }, a, b))),
            19 => {
                if u != 0 {
                    if sz != 0 {
                        bail!("pmul size");
                    }
                    return Ok(same3(&lop("PMUL", 0), 0, ne, d, n, m));
                }
                Ok(vwr(t, q, d, &format!("{} * {}", a, b)))
            }
            20 | 21 | 23 => {
                if opc == 23 && u != 0 {
                    bail!("addp U");
                }
                let (ev, od) = pair_idx(q, sz);
                let (aa, bb) = if u != 0 || opc == 23 { (a.clone(), b.clone()) } else { (sa.clone(), sb.clone()) };
                let (l, r) = (shuf(&aa, &bb, &ev), shuf(&aa, &bb, &od));
                if opc == 23 {
                    return Ok(vwr(t, q, d, &format!("({})({} + {})", t, l, r)));
                }
                Ok(vwr(t, q, d, &format!("({})__builtin_elementwise_{}({}, {})", t, if opc == 20 { "max" } else { "min" }, l, r)))
            }
            22 => {
                if sz != 1 && sz != 2 {
                    bail!("sqdmulh size");
                }
                Ok(same3(&lop(if u != 0 { "SQRDMULH" } else { "SQDMULH" }, 0), sz, ne, d, n, m))
            }
            _ => bail!("3same opcode"),
        }
    }

    fn three_same_scalar(&self, u: u32, sz: u32, opc: u32, d: u32, n: u32, m: u32) -> R {
        if opc == 1 || opc == 5 {
            let op = if opc == 1 {
                lop(if u != 0 { "UQADD" } else { "SQADD" }, 0)
            } else {
                lop(if u != 0 { "UQSUB" } else { "SQSUB" }, 0)
            };
            return Ok(same3(&op, sz, 1, d, n, m));
        }
        if opc == 9 || opc == 11 {
            return Ok(same3(&lop(if opc == 9 { "QSHL" } else { "QRSHL" }, u), sz, 1, d, n, m));
        }
        if opc == 22 {
            if sz != 1 && sz != 2 {
                bail!("sqdmulh size");
            }
            return Ok(same3(&lop(if u != 0 { "SQRDMULH" } else { "SQDMULH" }, 0), sz, 1, d, n, m));
        }
        if sz != 3 {
            bail!("scalar 3same size");
        }
        let (a, b) = (format!("VS64({})", n), format!("VS64({})", m));
        let (sa, sb) = (format!("(int64_t)VS64({})", n), format!("(int64_t)VS64({})", m));
        let (xx, yy) = if u != 0 { (a.clone(), b.clone()) } else { (sa, sb) };
        match opc {
            6 => Ok(format!("c->v[{}] = ({} > {}) ? ~0ull : 0;", d, xx, yy)),
            7 => Ok(format!("c->v[{}] = ({} >= {}) ? ~0ull : 0;", d, xx, yy)),
            8 | 10 => Ok(same3(&lop(if opc == 8 { "SHL" } else { "RSHL" }, u), 3, 1, d, n, m)),
            16 => Ok(format!("c->v[{}] = (uint64_t)({} {} {});", d, a, if u != 0 { "-" } else { "+" }, b)),
            17 => Ok(if u != 0 {
                format!("c->v[{}] = ({} == {}) ? ~0ull : 0;", d, a, b)
            } else {
                format!("c->v[{}] = ({} & {}) ? ~0ull : 0;", d, a, b)
            }),
            _ => bail!("scalar 3same opcode"),
        }
    }

    fn three_same_fp(&self, w: u32, scalar: bool) -> R {
        let (q, u, a_, sz, m, opc, n, d) = (
            bits(w, 30, 1),
            bits(w, 29, 1),
            bits(w, 23, 1),
            bits(w, 22, 1),
            bits(w, 16, 5),
            bits(w, 11, 5),
            bits(w, 5, 5),
            bits(w, 0, 5),
        );
        if !scalar && sz != 0 && q == 0 {
            bail!("fp 2d Q");
        }
        #[allow(non_snake_case)]
        let F = ft(sz);
        if let Some(cop) = fcmp3(u, a_, opc) {
            if scalar {
                return Ok(format!(
                    "c->v[{}] = ({})vcmp_{}(c, {}, ({}){{{}({})}}, ({}){{{}({})}})[0];",
                    d,
                    ut(2 + sz),
                    F.f,
                    cop,
                    F.vt,
                    F.sf,
                    n,
                    F.vt,
                    F.sf,
                    m
                ));
            }
            return Ok(vwr(F.vu, q, d, &format!("vcmp_{}(c, {}, {}, {})", F.f, cop, vq(F.vt, q, n), vq(F.vt, q, m))));
        }
        if scalar {
            if !matches!((u, a_, opc), (0, 0, 0b11011) | (0, 0, 0b11111) | (0, 1, 0b11111) | (1, 1, 0b11010)) {
                bail!("scalar fp 3same");
            }
            let fop = fop3(u, a_, opc).unwrap();
            let xx = if fop == "FOP_RECPS" || fop == "FOP_RSQRTS" {
                format!("neg_{}({}({}))", F.f, F.sf, n)
            } else {
                format!("{}({})", F.sf, n)
            };
            return Ok(format!("{}({}, op_{}(c, {}, {}, {}({}), 0));", F.set, d, F.f, fop, xx, F.sf, m));
        }
        let (mut aa, bb) = (vq(F.vt, q, n), vq(F.vt, q, m));
        if let Some(pv) = fpairv(u, a_, opc) {
            let (ev, od) = pair_idx(q, 2 + sz);
            return Ok(format!(
                "SV_FOP_{}({}, {}, {}, {}, {}, ({}){{}});",
                F.f.to_uppercase(),
                pv,
                q,
                d,
                shuf(&aa, &bb, &ev),
                shuf(&aa, &bb, &od),
                F.vt
            ));
        }
        if u == 0 && opc == 0b11001 {
            // FMLA / FMLS: the multiplicand is negated for FMLS
            return Ok(format!(
                "SV_FOP_{}(FOP_MADD, {}, {}, {}, {}, {});",
                F.f.to_uppercase(),
                q,
                d,
                vq(F.vt, q, d),
                if a_ != 0 { format!("vneg_{}({})", F.f, aa) } else { aa.clone() },
                bb
            ));
        }
        let fop = match fop3(u, a_, opc) {
            Some(f) => f,
            None => bail!("fp 3same opcode"),
        };
        if fop == "FOP_RECPS" || fop == "FOP_RSQRTS" {
            aa = format!("vneg_{}({})", F.f, aa);
        }
        Ok(format!("SV_FOP_{}({}, {}, {}, {}, {}, ({}){{}});", F.f.to_uppercase(), fop, q, d, aa, bb, F.vt))
    }

    // ------------------------------------------------------------ three different

    fn three_diff(&self, w: u32, scalar: bool) -> R {
        let (q, u, sz, m, opc, n, d) =
            (bits(w, 30, 1), bits(w, 29, 1), bits(w, 22, 2), bits(w, 16, 5), bits(w, 12, 4), bits(w, 5, 5), bits(w, 0, 5));
        let (n_, m_) = (n as i64, m as i64);
        if scalar {
            if u != 0 || !matches!(opc, 9 | 11 | 13) || !matches!(sz, 1 | 2) {
                bail!("scalar 3diff");
            }
            let op = match opc {
                9 => "SQDMLAL",
                11 => "SQDMLSL",
                _ => "SQDMULL",
            };
            return Ok(gen(&lop(op, 0), sz, 1, d, sz + 1, 0, 0, n_, sz, 0, m_, sz, 0, -1, 0));
        }
        if opc == 14 {
            // PMULL
            if u != 0 {
                bail!("pmull U");
            }
            if sz == 3 {
                return Ok(format!("sl_pmull64(c, {}, {}, {}, {});", q, d, n, m));
            }
            if sz != 0 {
                bail!("pmull size");
            }
        }
        if sz == 3 || opc == 15 {
            bail!("3diff size");
        }
        let ne = 8 >> sz;
        let off = q * ne;
        if opc == 4 || opc == 6 {
            let op = ["ADDHN", "RADDHN", "SUBHN", "RSUBHN"][((opc == 6) as u32 * 2 + u) as usize];
            return Ok(gen(&lop(op, 0), sz, ne, d, sz, off, q, n_, sz + 1, 0, m_, sz + 1, 0, -1, 0));
        }
        if opc == 1 || opc == 3 {
            let op = if opc == 1 { "ADDW" } else { "SUBW" };
            return Ok(gen(&lop(op, u), sz, ne, d, sz + 1, 0, 0, n_, sz + 1, 0, m_, sz, off, -1, 0));
        }
        let op = match opc {
            0 => "ADDL",
            2 => "SUBL",
            5 => "ABAL",
            7 => "ABDL",
            8 => "MLAL",
            10 => "MLSL",
            12 => "MULL",
            9 => "SQDMLAL",
            11 => "SQDMLSL",
            13 => "SQDMULL",
            14 => "PMULL",
            _ => return Err(format!("KeyError: {}", opc)),
        };
        if op.starts_with("SQD") && (u != 0 || !matches!(sz, 1 | 2)) {
            bail!("sqdmull");
        }
        let uu = if op.starts_with("SQD") || op.starts_with("PM") { 0 } else { u };
        Ok(gen(&lop(op, uu), sz, ne, d, sz + 1, 0, 0, n_, sz, off, m_, sz, off, -1, 0))
    }

    // ------------------------------------------------------------ two-register misc

    fn three_ext(&self, w: u32) -> R {
        let (q, u, sz, opc, n, d, m) = (bits(w, 30, 1), bits(w, 29, 1), bits(w, 22, 2), bits(w, 11, 4), bits(w, 5, 5), bits(w, 0, 5), bits(w, 16, 5));
        if opc == 0b0010 && sz == 2 {
            return Ok(format!("sl_dot(c, {}, {}, {}, {}, {});", u, q, d, n, m));
        }
        bail!("3ext {:08x}", w)
    }

    fn misc2_fp16(&self, w: u32) -> R {
        let (q, u, opc, n, d) = (bits(w, 30, 1), bits(w, 29, 1), bits(w, 12, 5), bits(w, 5, 5), bits(w, 0, 5));
        if opc == 0b01111 && bits(w, 23, 1) != 0 {
            let xx = vr("vu16", n);
            return Ok(vwr(
                "vu16",
                q,
                d,
                &if u != 0 { format!("{} ^ (uint16_t)0x8000", xx) } else { format!("{} & (uint16_t)0x7fff", xx) },
            ));
        }
        bail!("fp16 misc {:08x}", w)
    }
}

fn same1(op: &str, sz: u32, ne: u32, d: u32, n: u32) -> String {
    same(op, sz, ne, d, n, -1, 0, -1)
}

impl SimdC {
    fn misc2(&self, w: u32, scalar: bool) -> R {
        let (q, u, sz, opc, n, d) = (bits(w, 30, 1), bits(w, 29, 1), bits(w, 22, 2), bits(w, 12, 5), bits(w, 5, 5), bits(w, 0, 5));
        if opc >= 0b11000 || opc == 0b10110 || opc == 0b10111 || (0b01100..=0b01111).contains(&opc) {
            return self.misc2_fp(w, scalar);
        }
        if scalar {
            return self.misc2_scalar(u, sz, opc, d, n);
        }
        let ne = lanes(q, sz);
        let (t, s) = (vu(sz), vs(sz));
        if opc == 0 || (opc == 1 && u == 0) {
            // REV64 / REV32 / REV16
            let gsz = match (u, opc) {
                (0, 0) => 3,
                (1, 0) => 2,
                (0, 1) => 1,
                _ => bail!("rev"),
            };
            if sz >= gsz {
                bail!("rev");
            }
            let es = 1u32 << sz;
            let gb = 1u32 << gsz;
            let idx: Vec<u32> = (0..16u32)
                .map(|i| {
                    let (g, o) = (i / gb * gb, i % gb);
                    let (e, b) = (o / es, o % es);
                    g + (gb / es - 1 - e) * es + b
                })
                .collect();
            return Ok(vwr("vu8", q, d, &shuf(&vr("vu8", n), &vr("vu8", n), &idx)));
        }
        if sz == 3 && q == 0 && !matches!(opc, 0b10010 | 0b10100 | 0b10011) {
            bail!("misc 1d");
        }
        if opc == 2 || opc == 6 {
            if sz == 3 {
                bail!("addlp size");
            }
            return Ok(format!("sl_addlp(c, {}, {}, {}, {}, {}, {});", u, (opc == 6) as u32, q, sz, d, n));
        }
        if opc == 3 {
            return Ok(same1(&lop(if u != 0 { "USQADD" } else { "SUQADD" }, 0), sz, ne, d, n));
        }
        if opc == 4 {
            if sz == 3 {
                bail!("clz size");
            }
            return Ok(same1(&lop(if u != 0 { "CLZ" } else { "CLS" }, 0), sz, ne, d, n));
        }
        if opc == 5 {
            if u == 0 {
                if sz != 0 {
                    bail!("cnt size");
                }
                return Ok(same1(&lop("CNT", 0), 0, ne, d, n));
            }
            if sz == 0 {
                return Ok(vwr("vu64", q, d, &format!("~{}", vr("vu64", n))));
            }
            if sz == 1 {
                return Ok(same1(&lop("RBIT", 0), 0, lanes(q, 0), d, n));
            }
            bail!("not/rbit size");
        }
        if opc == 7 {
            return Ok(same1(&lop(if u != 0 { "SQNEG" } else { "SQABS" }, 0), sz, ne, d, n));
        }
        let (a, sa) = (vr(t, n), vr(s, n));
        if opc == 8 {
            return Ok(vwr(t, q, d, &format!("({})({} {} 0)", t, sa, if u != 0 { ">=" } else { ">" })));
        }
        if opc == 9 {
            return Ok(vwr(t, q, d, &format!("({})({} {} 0)", t, sa, if u != 0 { "<=" } else { "==" })));
        }
        if opc == 10 && u == 0 {
            return Ok(vwr(t, q, d, &format!("({})({} < 0)", t, sa)));
        }
        if opc == 11 {
            if u != 0 {
                return Ok(vwr(t, q, d, &format!("-{}", a)));
            }
            let sh = (8u32 << sz) - 1;
            return Ok(vwr(t, q, d, &format!("(({t}){sa} ^ ({t})({sa} >> {sh})) - ({t})({sa} >> {sh})", t = t, sa = sa, sh = sh)));
        }
        if opc == 0b10010 || opc == 0b10100 {
            // XTN / SQXTUN / SQXTN / UQXTN
            if sz == 3 {
                bail!("xtn size");
            }
            let op = match (opc, u) {
                (0b10010, 0) => "XTN",
                (0b10010, _) => "SQXTUN",
                (_, 0) => "SQXTN",
                _ => "UQXTN",
            };
            let ne = 8 >> sz;
            return Ok(gen9(&lop(op, 0), sz, ne, d, sz, q * ne, q, n as i64, sz + 1, 0));
        }
        if opc == 0b10011 && u != 0 {
            // SHLL
            if sz == 3 {
                bail!("shll size");
            }
            let ne = 8 >> sz;
            return Ok(gen9(&lop("SHLL", 0), sz, ne, d, sz + 1, 0, 0, n as i64, sz, q * ne));
        }
        bail!("misc2 opcode")
    }

    fn misc2_scalar(&self, u: u32, sz: u32, opc: u32, d: u32, n: u32) -> R {
        if opc == 3 {
            return Ok(same1(&lop(if u != 0 { "USQADD" } else { "SUQADD" }, 0), sz, 1, d, n));
        }
        if opc == 7 {
            return Ok(same1(&lop(if u != 0 { "SQNEG" } else { "SQABS" }, 0), sz, 1, d, n));
        }
        if opc == 0b10010 || opc == 0b10100 {
            if sz == 3 || (opc == 0b10010 && u == 0) {
                bail!("scalar xtn");
            }
            let op = match (opc, u) {
                (0b10010, _) => "SQXTUN",
                (_, 0) => "SQXTN",
                _ => "UQXTN",
            };
            return Ok(gen9(&lop(op, 0), sz, 1, d, sz, 0, 0, n as i64, sz + 1, 0));
        }
        if sz != 3 {
            bail!("scalar misc size");
        }
        let (a, sa) = (format!("VS64({})", n), format!("(int64_t)VS64({})", n));
        match opc {
            8 => Ok(format!("c->v[{}] = ({} {} 0) ? ~0ull : 0;", d, sa, if u != 0 { ">=" } else { ">" })),
            9 => Ok(format!("c->v[{}] = ({} {} 0) ? ~0ull : 0;", d, sa, if u != 0 { "<=" } else { "==" })),
            10 if u == 0 => Ok(format!("c->v[{}] = ({} < 0) ? ~0ull : 0;", d, sa)),
            11 => Ok(if u != 0 {
                format!("c->v[{}] = (uint64_t)-{};", d, a)
            } else {
                format!("c->v[{}] = ({} < 0) ? (uint64_t)-{} : {};", d, sa, a, a)
            }),
            _ => bail!("scalar misc opcode"),
        }
    }

    fn misc2_fp(&self, w: u32, scalar: bool) -> R {
        let (q, u, a_, sz, opc, n, d) =
            (bits(w, 30, 1), bits(w, 29, 1), bits(w, 23, 1), bits(w, 22, 1), bits(w, 12, 5), bits(w, 5, 5), bits(w, 0, 5));
        let f = ft(sz);
        if opc == 0b10110 || opc == 0b10111 {
            // FCVTN / FCVTL / FCVTXN
            if a_ != 0 {
                bail!("fcvtn a");
            }
            if opc == 0b10110 && u != 0 {
                if sz == 0 {
                    bail!("fcvtxn size");
                }
                if scalar {
                    return Ok(format!("FP_SETS({}, simd_d2s_odd(c, VSF64({})));", d, n));
                }
                return Ok(format!("sv_fcvtn(c, 1, {}, 1, {}, {});", q, d, n));
            }
            if scalar || u != 0 {
                bail!("fcvtn/l");
            }
            if opc == 0b10110 {
                return Ok(format!("sv_fcvtn(c, {}, {}, 0, {}, {});", sz, q, d, n));
            }
            return Ok(format!("sv_fcvtl(c, {}, {}, {}, {});", sz, q, d, n));
        }
        if !scalar && sz != 0 && q == 0 {
            bail!("fp misc 2d Q");
        }
        let xx = vq(f.vt, q, n);
        if (0b01100..=0b01111).contains(&opc) {
            if a_ == 0 {
                bail!("fp16 misc");
            }
            if opc == 0b01111 {
                // FABS / FNEG
                if scalar {
                    bail!("scalar fabs");
                }
                let mask = if sz == 0 { "0x80000000u" } else { "0x8000000000000000ull" };
                return Ok(vwr(
                    f.vu,
                    q,
                    d,
                    &if u != 0 { format!("{} ^ {}", vr(f.vu, n), mask) } else { format!("{} & ~{}", vr(f.vu, n), mask) },
                ));
            }
            let (op, swap) = match (opc, u) {
                (0b01100, 0) => (2, false),
                (0b01100, 1) => (1, false),
                (0b01101, 0) => (0, false),
                (0b01101, 1) => (1, true),
                (0b01110, 0) => (2, true),
                _ => bail!("fcm zero"),
            };
            if scalar {
                let (mut a, mut b) = (format!("({}){{{}({})}}", f.vt, f.sf, n), format!("({}){{}}", f.vt));
                if swap {
                    std::mem::swap(&mut a, &mut b);
                }
                return Ok(format!("c->v[{}] = ({})vcmp_{}(c, {}, {}, {})[0];", d, ut(2 + sz), f.f, op, a, b));
            }
            let (mut a, mut b) = (xx.clone(), format!("({}){{}}", f.vt));
            if swap {
                std::mem::swap(&mut a, &mut b);
            }
            return Ok(vwr(f.vu, q, d, &format!("vcmp_{}(c, {}, {}, {})", f.f, op, a, b)));
        }
        if opc == 0b11111 {
            if a_ == 0 {
                bail!("fp misc 11111");
            }
            if u != 0 {
                if scalar {
                    bail!("scalar fsqrt");
                }
                return Ok(format!("SV_FOP_{}(FOP_SQRT, {}, {}, {}, {}, ({}){{}});", f.f.to_uppercase(), q, d, xx, xx, f.vt));
            }
            if !scalar {
                bail!("vector frecpx");
            }
            return Ok(format!("{}({}, recpx_{}(c, {}({})));", f.set, d, f.f, f.sf, n));
        }
        if opc == 0b11000 || opc == 0b11001 {
            // FRINT*
            if scalar {
                bail!("scalar frint");
            }
            let rm = match (u, a_, opc & 1) {
                (0, 0, 0) => 0,
                (0, 0, 1) => 2,
                (0, 1, 0) => 1,
                (0, 1, 1) => 3,
                (1, 0, 0) => 4,
                (1, 0, 1) => 5,
                (1, 1, 1) => 6,
                _ => bail!("frint"),
            };
            return Ok(vwr(f.vt, q, d, &format!("vfrint_{}(c, {}, {})", f.f, xx, rm)));
        }
        if opc == 0b11010 || opc == 0b11011 || (opc == 0b11100 && a_ == 0) {
            // FCVT[NPMZA][SU]
            let rm = match (opc, a_) {
                (0b11010, 0) => 0,
                (0b11010, _) => 1,
                (0b11011, 0) => 2,
                (0b11011, _) => 3,
                _ => 4,
            };
            if scalar {
                return Ok(format!("c->v[{}] = ({})toint_{}(c, {}({}), {}, 0, {}, {});", d, ut(2 + sz), f.f, f.sf, n, rm, 32u32 << sz, u));
            }
            return Ok(vwr(f.vu, q, d, &format!("vtoint_{}(c, {}, {}, 0, {})", f.f, xx, rm, u)));
        }
        if opc == 0b11100 {
            // URECPE / URSQRTE
            if scalar || sz != 0 {
                bail!("urecpe");
            }
            return Ok(same1(&lop(if u != 0 { "URSQRTE" } else { "URECPE" }, 0), 2, lanes(q, 2), d, n));
        }
        if opc == 0b11101 {
            if a_ == 0 {
                // SCVTF / UCVTF
                if scalar {
                    return Ok(format!("{}({}, fromint_{}(c, {}({}), {}, {}, 0));", f.set, d, f.f, f.su, n, 32u32 << sz, u));
                }
                return Ok(vwr(f.vt, q, d, &format!("vfromint_{}(c, {}, 0, {})", f.f, vr(f.vu, n), u)));
            }
            let what = if u != 0 { "rsqrte" } else { "recpe" };
            if scalar {
                // FRECPE / FRSQRTE
                return Ok(format!("{}({}, {}_{}(c, {}({})));", f.set, d, what, f.f, f.sf, n));
            }
            return Ok(vwr(f.vt, q, d, &format!("v{}_{}(c, {})", what, f.f, xx)));
        }
        bail!("fp misc opcode")
    }

    // ------------------------------------------------------------ across lanes / pairwise

    fn across(&self, w: u32) -> R {
        let (q, u, sz, opc, n, d) = (bits(w, 30, 1), bits(w, 29, 1), bits(w, 22, 2), bits(w, 12, 5), bits(w, 5, 5), bits(w, 0, 5));
        if opc == 0b01100 || opc == 0b01111 {
            if u == 0 {
                bail!("fp16 across");
            }
            if q == 0 || sz & 1 != 0 {
                bail!("fp across size");
            }
            let fop = match (opc, sz >> 1) {
                (0b01100, 0) => "FOP_MAXNM",
                (0b01100, _) => "FOP_MINNM",
                (_, 0) => "FOP_MAX",
                _ => "FOP_MIN",
            };
            return Ok(format!("sv_fred_s(c, {}, {}, {});", fop, d, n));
        }
        let op = match opc {
            0b00011 => Some(1),
            0b01010 => Some(2),
            0b11010 => Some(3),
            0b11011 => Some(0),
            _ => None,
        };
        let op = match op {
            Some(op) if !((op == 0 && u != 0) || sz == 3 || (sz == 2 && q == 0)) => op,
            _ => bail!("across"),
        };
        Ok(format!("sl_across(c, {}, {}, {}, {}, {}, {});", op, u, q, sz, d, n))
    }

    fn scalar_pairwise(&self, w: u32) -> R {
        let (u, sz, opc, n, d) = (bits(w, 29, 1), bits(w, 22, 2), bits(w, 12, 5), bits(w, 5, 5), bits(w, 0, 5));
        if u == 0 {
            if opc == 0b11011 && sz == 3 {
                return Ok(format!("c->v[{}] = (uint64_t)(VS64({}) + VHI64({}));", d, n, n));
            }
            bail!("scalar pairwise");
        }
        let fop = match (opc, sz >> 1) {
            (0b01100, 0) => "FOP_MAXNM",
            (0b01100, 1) => "FOP_MINNM",
            (0b01101, 0) => "FOP_ADD",
            (0b01111, 0) => "FOP_MAX",
            (0b01111, 1) => "FOP_MIN",
            _ => bail!("scalar fp pairwise"),
        };
        let f = ft(sz & 1);
        Ok(format!("{}({}, pair_{}(c, {}, {}[0], {}[1]));", f.set, d, f.f, fop, vr(f.vt, n), vr(f.vt, n)))
    }

    // ------------------------------------------------------------ modified immediate

    fn modimm(&self, w: u32) -> R {
        let (q, op, cmode, o2, d) = (bits(w, 30, 1), bits(w, 29, 1), bits(w, 12, 4), bits(w, 11, 1), bits(w, 0, 5));
        let imm8 = ((bits(w, 16, 3) << 5) | bits(w, 5, 5)) as u64;
        if o2 != 0 {
            bail!("fmov half imm");
        }
        if cmode == 15 && op != 0 && q == 0 {
            bail!("fmov 1d");
        }
        let mut imm = simd_expand_imm(op, cmode, imm8);
        let c4 = cmode;
        if (c4 < 8 && c4 & 1 != 0) || ((8..12).contains(&c4) && c4 & 1 != 0) {
            // ORR / BIC
            if op != 0 {
                imm = !imm;
                return Ok(vwr("vu64", q, d, &format!("{} & {}", vr("vu64", d), hx(imm))));
            }
            return Ok(vwr("vu64", q, d, &format!("{} | {}", vr("vu64", d), hx(imm))));
        }
        if op != 0 && !(c4 == 14 || c4 == 15) {
            // MVNI
            imm = !imm;
        }
        let v: u128 = if q != 0 { imm as u128 | ((imm as u128) << 64) } else { imm as u128 };
        Ok(format!("c->v[{}] = {};", d, u128s(v)))
    }

    // ------------------------------------------------------------ shift by immediate

    fn shift_imm(&self, w: u32, scalar: bool) -> R {
        let (mut q, u, immh, immb, opc, n, d) =
            (bits(w, 30, 1), bits(w, 29, 1), bits(w, 19, 4), bits(w, 16, 3), bits(w, 11, 5), bits(w, 5, 5), bits(w, 0, 5));
        if immh == 0 {
            bail!("shift immh");
        }
        let sz = 31 - immh.leading_zeros();
        let es = 8u32 << sz;
        let ih = (immh << 3) | immb;
        let (rsh, lsh) = (2 * es as i64 - ih as i64, ih as i64 - es as i64);
        if scalar {
            q = 1;
        }
        let ne = if scalar { 1 } else { lanes(q, sz) };
        let narrow = (0b10000..=0b10011).contains(&opc);
        if opc == 0b11100 || opc == 0b11111 {
            // fixed-point conversions
            if sz < 2 {
                bail!("fp16 fixed");
            }
            if sz == 3 && q == 0 {
                bail!("fixed 1d");
            }
            let f = ft(sz - 2);
            let fb = rsh;
            if opc == 0b11100 {
                if scalar {
                    return Ok(format!("{}({}, fromint_{}(c, {}({}), {}, {}, {}));", f.set, d, f.f, f.su, n, es, u, fb));
                }
                return Ok(vwr(f.vt, q, d, &format!("vfromint_{}(c, {}, {}, {})", f.f, vr(f.vu, n), fb, u)));
            }
            if scalar {
                return Ok(format!("c->v[{}] = ({})toint_{}(c, {}({}), 3, {}, {}, {});", d, ut(sz), f.f, f.sf, n, fb, es, u));
            }
            return Ok(vwr(f.vu, q, d, &format!("vtoint_{}(c, {}, 3, {}, {})", f.f, vq(f.vt, q, n), fb, u)));
        }
        if narrow {
            if sz == 3 {
                bail!("narrow shift size");
            }
            let ne = if scalar { 1 } else { 8 >> sz };
            let (name, uu) = match (opc, u) {
                (0b10000, 0) => ("SHRN", 0),
                (0b10001, 0) => ("RSHRN", 0),
                (0b10000, _) => ("QSHRUN", 0),
                (0b10001, _) => ("QRSHRUN", 0),
                (0b10010, 0) => ("QSHRN", 0),
                (0b10010, _) => ("QSHRN", 1),
                (_, 0) => ("QRSHRN", 0),
                _ => ("QRSHRN", 1),
            };
            if scalar && (name == "SHRN" || name == "RSHRN") {
                bail!("scalar shrn");
            }
            let part = if scalar { 0 } else { q };
            return Ok(gen(&lop(name, uu), sz, ne, d, sz, part * ne, part, n as i64, sz + 1, 0, -1, 0, 0, -1, rsh as u64));
        }
        if opc == 0b10100 {
            // SSHLL / USHLL
            if scalar || sz == 3 {
                bail!("sshll");
            }
            let ne = 8 >> sz;
            return Ok(gen(&lop("SHLLI", u), sz, ne, d, sz + 1, 0, 0, n as i64, sz, q * ne, -1, 0, 0, -1, lsh as u64));
        }
        if sz == 3 && q == 0 {
            bail!("shift 1d");
        }
        if scalar && sz != 3 && opc != 0b01100 && opc != 0b01110 {
            bail!("scalar shift size");
        }
        let (t, s) = (vu(sz), vs(sz));
        if opc == 0 || opc == 2 {
            // SSHR/USHR, SSRA/USRA
            let mut e = if u != 0 {
                if rsh >= es as i64 {
                    format!("({}){{}}", t)
                } else {
                    format!("({} >> {})", vr(t, n), rsh)
                }
            } else {
                format!("({})({} >> {})", t, vr(s, n), rsh.min(es as i64 - 1))
            };
            if opc == 2 {
                e = format!("{} + {}", vr(t, d), e);
            }
            return Ok(if !scalar { vwr(t, q, d, &e) } else { format!("c->v[{}] = (uint64_t)(({})[0]);", d, e) });
        }
        if opc == 4 || opc == 6 {
            return Ok(same(&lop(if opc == 4 { "RSHRI" } else { "RSRAI" }, u), sz, ne, d, n, -1, rsh as u64, -1));
        }
        if opc == 8 {
            if u == 0 {
                bail!("sri U");
            }
            return Ok(same(&lop("SRI", 0), sz, ne, d, n, -1, rsh as u64, -1));
        }
        if opc == 10 {
            if u != 0 {
                return Ok(same(&lop("SLI", 0), sz, ne, d, n, -1, lsh as u64, -1));
            }
            let e = format!("{} << {}", vr(t, n), lsh);
            return Ok(if !scalar { vwr(t, q, d, &e) } else { format!("c->v[{}] = (uint64_t)(({})[0]);", d, e) });
        }
        if opc == 12 {
            if u == 0 {
                bail!("sqshlu U");
            }
            return Ok(same(&lop("QSHLUI", 0), sz, ne, d, n, -1, lsh as u64, -1));
        }
        if opc == 14 {
            return Ok(same(&lop("QSHLI", u), sz, ne, d, n, -1, lsh as u64, -1));
        }
        bail!("shift imm opcode")
    }

    // ------------------------------------------------------------ indexed element

    fn indexed(&self, w: u32, scalar: bool) -> R {
        let (q, u, sz, l, mm, rm, opc, h, n, d) = (
            bits(w, 30, 1),
            bits(w, 29, 1),
            bits(w, 22, 2),
            bits(w, 21, 1),
            bits(w, 20, 1),
            bits(w, 16, 4),
            bits(w, 12, 4),
            bits(w, 11, 1),
            bits(w, 5, 5),
            bits(w, 0, 5),
        );
        let fp = matches!(opc, 1 | 5 | 9) && !(u != 0 && opc != 9);
        if fp {
            if sz < 2 {
                bail!("fp16 indexed");
            }
            let fsz = sz & 1;
            let idx = if fsz != 0 {
                if l != 0 {
                    bail!("indexed L");
                }
                h
            } else {
                (h << 1) | l
            };
            let m = (mm << 4) | rm;
            if !scalar && fsz != 0 && q == 0 {
                bail!("indexed 2d Q");
            }
            let f = ft(fsz);
            if scalar {
                let el = format!("{}[{}]", vr(f.vt, m), idx);
                if opc == 9 {
                    return Ok(format!(
                        "{}({}, op_{}(c, {}, {}({}), {}, 0));",
                        f.set,
                        d,
                        f.f,
                        if u != 0 { "FOP_MULX" } else { "FOP_MUL" },
                        f.sf,
                        n,
                        el
                    ));
                }
                let xx = if opc == 1 { format!("{}({})", f.sf, n) } else { format!("neg_{}({}({}))", f.f, f.sf, n) };
                return Ok(format!("{}({}, op_{}(c, FOP_MADD, {}({}), {}, {}));", f.set, d, f.f, f.sf, d, xx, el));
            }
            let el = format!("vsplat_{}({}, {}, {})", f.f, vr(f.vt, m), idx, q);
            if opc == 9 {
                return Ok(format!(
                    "SV_FOP_{}({}, {}, {}, {}, {}, ({}){{}});",
                    f.f.to_uppercase(),
                    if u != 0 { "FOP_MULX" } else { "FOP_MUL" },
                    q,
                    d,
                    vq(f.vt, q, n),
                    el,
                    f.vt
                ));
            }
            let xx = if opc == 1 { vq(f.vt, q, n) } else { format!("vneg_{}({})", f.f, vq(f.vt, q, n)) };
            return Ok(format!("SV_FOP_{}(FOP_MADD, {}, {}, {}, {}, {});", f.f.to_uppercase(), q, d, vq(f.vt, q, d), xx, el));
        }
        let (idx, m) = match sz {
            1 => ((h << 2) | (l << 1) | mm, rm),
            2 => ((h << 1) | l, (mm << 4) | rm),
            _ => bail!("indexed size"),
        };
        let t = vu(sz);
        if scalar {
            let op = match (u, opc) {
                (0, 3) => "SQDMLAL",
                (0, 7) => "SQDMLSL",
                (0, 11) => "SQDMULL",
                (0, 12) => "SQDMULH",
                (0, 13) => "SQRDMULH",
                _ => bail!("scalar indexed"),
            };
            if op == "SQDMULH" || op == "SQRDMULH" {
                return Ok(gen(&lop(op, 0), sz, 1, d, sz, 0, 0, n as i64, sz, 0, m as i64, sz, 0, idx as i64, 0));
            }
            return Ok(gen(&lop(op, 0), sz, 1, d, sz + 1, 0, 0, n as i64, sz, 0, m as i64, sz, 0, idx as i64, 0));
        }
        let ne = lanes(q, sz);
        let el = shuf(&vr(t, m), &vr(t, m), &vec![idx; (16 >> sz) as usize]);
        if (u, opc) == (0, 8) {
            return Ok(vwr(t, q, d, &format!("{} * {}", vr(t, n), el)));
        }
        if (u, opc) == (1, 0) || (u, opc) == (1, 4) {
            return Ok(vwr(t, q, d, &format!("{} {} {} * {}", vr(t, d), if opc == 0 { "+" } else { "-" }, vr(t, n), el)));
        }
        if (u, opc) == (0, 12) || (u, opc) == (0, 13) {
            return Ok(same(&lop(if opc == 12 { "SQDMULH" } else { "SQRDMULH" }, 0), sz, ne, d, n, m as i64, 0, idx as i64));
        }
        let lng = match opc {
            2 => "MLAL",
            6 => "MLSL",
            10 => "MULL",
            3 => "SQDMLAL",
            7 => "SQDMLSL",
            11 => "SQDMULL",
            _ => bail!("indexed opcode"),
        };
        if u != 0 && lng.starts_with("SQ") {
            bail!("indexed opcode");
        }
        let ne = 8 >> sz;
        let uu = if lng.starts_with("SQ") { 0 } else { u };
        Ok(gen(&lop(lng, uu), sz, ne, d, sz + 1, 0, 0, n as i64, sz, q * ne, m as i64, sz, 0, idx as i64, 0))
    }

    // ------------------------------------------------------------ scalar FP

    fn ftype(w: u32) -> Result<u32, String> {
        let t = bits(w, 22, 2);
        if t > 1 {
            bail!("fp type");
        }
        Ok(t)
    }

    fn fp_dp3(&self, w: u32) -> R {
        let t = Self::ftype(w)?;
        let (o1, o0) = (bits(w, 21, 1), bits(w, 15, 1));
        let (d, n, m, a) = (bits(w, 0, 5), bits(w, 5, 5), bits(w, 16, 5), bits(w, 10, 5));
        let (na, nn) = (o1, o1 ^ o0);
        Ok(format!("fp_fma_{}(c, {}, {}, {}, {}, {}, {});", ft(t).f, na, nn, d, n, m, a))
    }

    fn fp_dp2(&self, w: u32) -> R {
        let t = Self::ftype(w)?;
        let (opc, d, n, m) = (bits(w, 12, 4), bits(w, 0, 5), bits(w, 5, 5), bits(w, 16, 5));
        if opc > 8 {
            bail!("fp dp2");
        }
        let fop = ["FOP_MUL", "FOP_DIV", "FOP_ADD", "FOP_SUB", "FOP_MAX", "FOP_MIN", "FOP_MAXNM", "FOP_MINNM", "FOP_NMUL"][opc as usize];
        Ok(format!("fp_op_{}(c, {}, {}, {}, {});", ft(t).f, fop, d, n, m))
    }

    fn fp_dp1(&self, w: u32) -> R {
        let t = bits(w, 22, 2);
        let (opc, d, n) = (bits(w, 15, 6), bits(w, 0, 5), bits(w, 5, 5));
        if t == 3 {
            // half source: only FCVT
            if opc == 4 {
                return Ok(format!("FP_SETS({}, simd_h2s(c, VS16({})));", d, n));
            }
            if opc == 5 {
                return Ok(format!("FP_SETD({}, simd_h2d(c, VS16({})));", d, n));
            }
            bail!("fp16 dp1");
        }
        if t == 2 {
            bail!("fp type");
        }
        let f = ft(t);
        let sign = if t == 0 { "0x80000000u" } else { "0x8000000000000000ull" };
        match opc {
            0 => return Ok(format!("c->v[{}] = {}({});", d, f.su, n)),
            1 => return Ok(format!("c->v[{}] = {}({}) & ~{};", d, f.su, n, sign)),
            2 => return Ok(format!("c->v[{}] = {}({}) ^ {};", d, f.su, n, sign)),
            3 => return Ok(format!("fp_op_{}(c, FOP_SQRT, {}, {}, {});", f.f, d, n, n)),
            4 | 5 | 7 => {
                let to = match opc {
                    4 => 0,
                    5 => 1,
                    _ => 3,
                };
                if to == t {
                    bail!("fcvt same");
                }
                if to == 3 {
                    return Ok(format!("c->v[{}] = {}(c, {}({}));", d, if t == 0 { "simd_s2h" } else { "simd_dd2h" }, f.sf, n));
                }
                return Ok(if to != 0 {
                    format!("FP_SETD({}, simd_s2d(c, VSF32({})));", d, n)
                } else {
                    format!("FP_SETS({}, simd_d2s(c, VSF64({})));", d, n)
                });
            }
            _ => {}
        }
        let rm = match opc {
            8 => 0,
            9 => 1,
            10 => 2,
            11 => 3,
            12 => 4,
            14 => 5,
            15 => 6,
            _ => bail!("fp dp1 opcode"),
        };
        Ok(format!("{}({}, frint_{}(c, {}({}), {}));", f.set, d, f.f, f.sf, n, rm))
    }

    fn fp_cmp(&self, w: u32) -> R {
        let t = Self::ftype(w)?;
        if bits(w, 14, 2) != 0 || bits(w, 0, 3) != 0 {
            bail!("fcmp op");
        }
        let f = ft(t);
        let (n, m, zero) = (bits(w, 5, 5), bits(w, 16, 5), bits(w, 3, 1));
        let b = if zero != 0 { "0".to_string() } else { format!("{}({})", f.sf, m) };
        Ok(format!("c->nzcv = cmp_{}(c, {}({}), {});", f.f, f.sf, n, b))
    }

    fn fp_ccmp(&self, w: u32) -> R {
        let t = Self::ftype(w)?;
        let f = ft(t);
        let (n, m, cnd, nzcv) = (bits(w, 5, 5), bits(w, 16, 5), bits(w, 12, 4), bits(w, 0, 4));
        Ok(format!(
            "c->nzcv = {} ? cmp_{}(c, {}({}), {}({})) : {};",
            cond(cnd),
            f.f,
            f.sf,
            n,
            f.sf,
            m,
            hx((nzcv as u64) << 28)
        ))
    }

    fn fp_csel(&self, w: u32) -> R {
        let t = Self::ftype(w)?;
        let su = ft(t).su;
        let (d, n, m, cnd) = (bits(w, 0, 5), bits(w, 5, 5), bits(w, 16, 5), bits(w, 12, 4));
        Ok(format!("c->v[{}] = {} ? {}({}) : {}({});", d, cond(cnd), su, n, su, m))
    }

    fn fp_imm(&self, w: u32) -> R {
        let t = Self::ftype(w)?;
        if bits(w, 5, 5) != 0 {
            bail!("fmov imm5");
        }
        let (imm8, d) = (bits(w, 13, 8), bits(w, 0, 5));
        Ok(format!("c->v[{}] = {};", d, hx(vfp_expand_imm(imm8 as u64, 32 << t))))
    }

    fn fp_fixed(&self, w: u32) -> R {
        let (sf, t, rmode, opc, scale, n, d) =
            (bits(w, 31, 1), bits(w, 22, 2), bits(w, 19, 2), bits(w, 16, 3), bits(w, 10, 6), bits(w, 5, 5), bits(w, 0, 5));
        if t > 1 {
            bail!("fixed type");
        }
        if sf == 0 && scale < 32 {
            bail!("fixed scale");
        }
        let f = ft(t);
        let (fb, ib) = (64 - scale, if sf != 0 { 64 } else { 32 });
        if rmode == 0 && (opc == 2 || opc == 3) {
            let src = if sf != 0 { x(n) } else { crate::lifter::w32(n) };
            return Ok(format!("{}({}, fromint_{}(c, {}, {}, {}, {}));", f.set, d, f.f, src, ib, opc & 1, fb));
        }
        if rmode == 3 && (opc == 0 || opc == 1) {
            return Ok(set_reg(sf, d, &format!("toint_{}(c, {}({}), 3, {}, {}, {})", f.f, f.sf, n, fb, ib, opc), false));
        }
        bail!("fixed opcode")
    }

    fn fp_int(&self, w: u32) -> R {
        let (sf, t, rmode, opc, n, d) = (bits(w, 31, 1), bits(w, 22, 2), bits(w, 19, 2), bits(w, 16, 3), bits(w, 5, 5), bits(w, 0, 5));
        if opc == 6 || opc == 7 {
            // FMOV
            if t == 2 && sf != 0 && rmode == 1 {
                return Ok(if opc == 6 { set_reg(1, d, &format!("VHI64({})", n), false) } else { format!("VHI64({}) = {};", d, x(n)) });
            }
            if rmode != 0 || t != sf || t > 1 {
                bail!("fmov general");
            }
            if opc == 6 {
                return Ok(set_reg(sf, d, &if sf != 0 { format!("VS64({})", n) } else { format!("VS32({})", n) }, false));
            }
            return Ok(format!("c->v[{}] = {};", d, if sf != 0 { x(n) } else { crate::lifter::w32(n) }));
        }
        if t > 1 {
            bail!("fp int type");
        }
        let f = ft(t);
        let ib = if sf != 0 { 64 } else { 32 };
        if opc == 2 || opc == 3 {
            if rmode != 0 {
                bail!("cvtf rmode");
            }
            return Ok(format!(
                "{}({}, fromint_{}(c, {}, {}, {}, 0));",
                f.set,
                d,
                f.f,
                if sf != 0 { x(n) } else { crate::lifter::w32(n) },
                ib,
                opc & 1
            ));
        }
        let rm = if opc == 4 || opc == 5 {
            if rmode != 0 {
                bail!("fcvta rmode");
            }
            4
        } else {
            rmode
        };
        Ok(set_reg(sf, d, &format!("toint_{}(c, {}({}), {}, 0, {}, {})", f.f, f.sf, n, rm, ib, opc & 1), false))
    }

    // ------------------------------------------------------------ loads / stores

    fn ldst_(&self, w: u32, pc: u64) -> R {
        let rt = bits(w, 0, 5);
        if bits(w, 27, 3) == 0b011 && bits(w, 24, 2) == 0 {
            // literal
            let opc = bits(w, 30, 2);
            if opc == 3 {
                bail!("ldr literal opc");
            }
            let addr = (pc as i128 + sext(bits(w, 5, 19), 19) as i128 * 4) as u64;
            return Ok(format!("c->v[{}] = {}({});", rt, ["LD32", "LD64", "LD128"][opc as usize], hx(addr)));
        }
        if bits(w, 31, 1) == 0 && (bits(w, 24, 6) == 0b001100 || bits(w, 24, 6) == 0b001101) {
            return self.ldst_struct(w);
        }
        if bits(w, 27, 3) == 0b101 {
            return self.ldst_pair(w);
        }
        if bits(w, 27, 3) == 0b111 {
            return self.ldst_reg(w);
        }
        bail!("ldst simd {:08x}", w)
    }

    fn ldst_pair(&self, w: u32) -> R {
        let (opc, mode, l) = (bits(w, 30, 2), bits(w, 23, 2), bits(w, 22, 1));
        let (imm7, rt2, rn, rt) = (sext(bits(w, 15, 7), 7), bits(w, 10, 5), bits(w, 5, 5), bits(w, 0, 5));
        if opc == 3 {
            bail!("pair opc 3");
        }
        let scale = 2 + opc;
        let off = imm7 << scale;
        let base = xs(rn);
        let (post, wb) = (mode == 1, mode == 1 || mode == 3);
        let ea = if post {
            base.clone()
        } else if off >= 0 {
            format!("{} + {}", base, off)
        } else {
            format!("{} - {}", base, -off)
        };
        // relative to the stack pointer: no write-watch mark (runtime/cpu.h)
        let (ld, st) = match (scale, rn == 31) {
            (2, false) => ("LD32", "ST32"),
            (2, true) => ("LD32", "STS32"),
            (3, false) => ("LD64", "ST64"),
            (3, true) => ("LD64", "STS64"),
            (_, false) => ("LD128", "ST128"),
            (_, true) => ("LD128", "STS128"),
        };
        let sz = 1u32 << scale;
        let mut lines = vec![format!("uint64_t ea = {};", ea)];
        if l != 0 {
            lines.push(format!("u128 a = {}(ea), b = {}(ea + {});", ld, ld, sz));
            lines.push(format!("c->v[{}] = a; c->v[{}] = b;", rt, rt2));
        } else {
            let (v1, v2) = if scale == 4 {
                (format!("c->v[{}]", rt), format!("c->v[{}]", rt2))
            } else {
                let cast = if scale == 2 { "VS32" } else { "VS64" };
                (format!("{}({})", cast, rt), format!("{}({})", cast, rt2))
            };
            if rn == 31 {
                lines.push(format!("{}(ea, {}); {}(ea + {}, {});", st, v1, st, sz, v2));
            } else {
                // one mark over the pair (runtime/cpu.h STP64)
                lines.push(format!("STP{}(ea, {}, {});", 8 * sz, v1, v2));
            }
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
        Ok(format!("{{ {} }}", lines.join(" ")))
    }

    fn ldst_reg(&self, w: u32) -> R {
        let (size, opc, rn, rt) = (bits(w, 30, 2), bits(w, 22, 2), bits(w, 5, 5), bits(w, 0, 5));
        let scale = if opc & 2 != 0 {
            if size != 0 {
                bail!("ldst simd size");
            }
            4
        } else {
            size
        };
        let l = opc & 1;
        let base = xs(rn);
        let mut wb: Option<String> = None;
        let ea;
        if bits(w, 24, 2) == 1 {
            ea = format!("{} + {}", base, hx((bits(w, 10, 12) as u64) << scale));
        } else if bits(w, 24, 2) == 0 {
            let kind = bits(w, 10, 2);
            if bits(w, 21, 1) != 0 {
                if kind != 2 {
                    bail!("ldst simd reg kind");
                }
                let (rm, option, s) = (bits(w, 16, 5), bits(w, 13, 3), bits(w, 12, 1));
                if !matches!(option, 2 | 3 | 6 | 7) {
                    bail!("ldst simd reg option");
                }
                ea = format!("{} + {}", base, extend_expr(rm, option, if s != 0 { scale } else { 0 }));
            } else {
                let imm9 = sext(bits(w, 12, 9), 9);
                let si = if imm9 >= 0 { format!("+ {}", imm9) } else { format!("- {}", -imm9) };
                match kind {
                    0 => ea = format!("{} {}", base, si),
                    1 => {
                        ea = base.clone();
                        wb = Some(format!("{} {}", base, si));
                    }
                    3 => {
                        ea = format!("{} {}", base, si);
                        wb = Some("ea".into());
                    }
                    _ => bail!("ldst simd unprivileged"),
                }
            }
        } else {
            bail!("ldst simd");
        }
        let mut parts = vec![format!("uint64_t ea = {};", ea)];
        if l != 0 {
            parts.push(format!("c->v[{}] = {}(ea);", rt, ["LD8", "LD16", "LD32", "LD64", "LD128"][scale as usize]));
        } else {
            let src = match scale {
                0 => format!("VS8({})", rt),
                1 => format!("VS16({})", rt),
                2 => format!("VS32({})", rt),
                3 => format!("VS64({})", rt),
                _ => format!("c->v[{}]", rt),
            };
            let s = if rn == 31 { "STS" } else { "ST" };
            parts.push(format!("{}{}(ea, {});", s, [8, 16, 32, 64, 128][scale as usize], src));
        }
        if let Some(wb) = wb {
            parts.push(format!("{} = {};", if rn == 31 { "c->sp".to_string() } else { format!("c->x[{}]", rn) }, wb));
        }
        Ok(format!("{{ {} }}", parts.join(" ")))
    }

    fn ldst_struct(&self, w: u32) -> R {
        let (q, l, post, rm, rn, rt, sz) =
            (bits(w, 30, 1), bits(w, 22, 1), bits(w, 23, 1), bits(w, 16, 5), bits(w, 5, 5), bits(w, 0, 5), bits(w, 10, 2));
        if post == 0 && rm != 0 {
            bail!("ldst struct rm");
        }
        let base = xs(rn);
        let (acc, total);
        if bits(w, 24, 1) == 0 {
            // multiple structures
            if bits(w, 21, 1) != 0 {
                bail!("ldst multiple bit21");
            }
            let opc = bits(w, 12, 4);
            let (selem, rpt) = match opc {
                0 => (4, 1),
                2 => (1, 4),
                4 => (3, 1),
                6 => (1, 3),
                7 => (1, 1),
                8 => (2, 1),
                10 => (1, 2),
                _ => bail!("ldst multiple opcode"),
            };
            if sz == 3 && q == 0 && selem > 1 {
                bail!("ldst multiple 1d");
            }
            total = (8u32 << q) * selem * rpt;
            if selem == 1 {
                // LD1/ST1: whole registers
                let regs: Vec<u32> = (0..rpt).map(|i| (rt + i) % 32).collect();
                let step = if q != 0 { 16 } else { 8 };
                let items: Vec<String> = regs
                    .iter()
                    .enumerate()
                    .map(|(i, r)| {
                        if l != 0 {
                            format!("c->v[{}] = {}(ea + {});", r, if q != 0 { "LD128" } else { "LD64" }, i as u32 * step)
                        } else {
                            // several registers: stored unmarked, then one mark over all of them (runtime/cpu.h STP64)
                            let st = match (q != 0, rpt > 1) {
                                (true, false) => "ST128",
                                (false, false) => "ST64",
                                (true, true) => "STS128",
                                (false, true) => "STS64",
                            };
                            format!(
                                "{}(ea + {}, {});",
                                st,
                                i as u32 * step,
                                if q != 0 { format!("c->v[{}]", r) } else { format!("VS64({})", r) }
                            )
                        }
                    })
                    .collect();
                acc = if l == 0 && rpt > 1 {
                    format!("{} RK_MARK(ea, {});", items.join(" "), step * rpt)
                } else {
                    items.join(" ")
                };
            } else {
                acc = format!("sl_{}(c, {}, {}, {}, {}, {}, ea);", if l != 0 { "ldm" } else { "stm" }, q, sz, selem, rpt, rt);
            }
        } else {
            // single structure
            let (opc, s, r) = (bits(w, 13, 3), bits(w, 12, 1), bits(w, 21, 1));
            let mut scale = opc >> 1;
            let selem = ((opc & 1) << 1 | r) + 1;
            if scale == 3 {
                if l == 0 || s != 0 {
                    bail!("ldnr");
                }
                total = selem << sz;
                acc = format!("sl_ldr(c, {}, {}, {}, {}, ea);", q, sz, selem, rt);
            } else {
                let idx;
                if scale == 0 {
                    idx = (q << 3) | (s << 2) | sz;
                } else if scale == 1 {
                    if sz & 1 != 0 {
                        bail!("ld1 h size");
                    }
                    idx = (q << 2) | (s << 1) | (sz >> 1);
                } else {
                    if sz & 2 != 0 {
                        bail!("ld1 s size");
                    }
                    if sz & 1 != 0 {
                        if s != 0 {
                            bail!("ld1 d S");
                        }
                        idx = q;
                        scale = 3;
                    } else {
                        idx = (q << 1) | s;
                    }
                }
                total = selem << scale;
                acc = format!("sl_{}(c, {}, {}, {}, {}, ea);", if l != 0 { "lds" } else { "sts" }, scale, selem, idx, rt);
            }
        }
        let mut parts = vec![format!("uint64_t ea = {};", base), acc];
        if post != 0 {
            let dst = if rn == 31 { "c->sp".to_string() } else { format!("c->x[{}]", rn) };
            parts.push(if rm == 31 { format!("{} = ea + {};", dst, total) } else { format!("{} = ea + {};", dst, x(rm)) });
        }
        Ok(format!("{{ {} }}", parts.join(" ")))
    }

    // ------------------------------------------------------------ CRC32

    fn crc_(&self, w: u32) -> R {
        let (sf, rm, c, sz, rn, rd) = (bits(w, 31, 1), bits(w, 16, 5), bits(w, 12, 1), bits(w, 10, 2), bits(w, 5, 5), bits(w, 0, 5));
        if (sz == 3) != (sf != 0) {
            bail!("crc size");
        }
        let val = if sz == 3 { x(rm) } else { crate::lifter::w32(rm) };
        Ok(set_reg(
            0,
            rd,
            &format!("{}({}, {}, {})", if c != 0 { "CRC32C" } else { "CRC32" }, crate::lifter::w32(rn), val, 1u32 << sz),
            false,
        ))
    }
}
