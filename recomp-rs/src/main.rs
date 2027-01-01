//! rekarina-lift: recomp/'s lifter in Rust. Its output is checked against the Python one's, byte for byte
//! (recomp-rs/check_words.py for single instructions; the whole generated C later).
//!
//!   rekarina-lift lift-words <words.bin> <base hex> <out.txt>
//!       every 32-bit little-endian word of <words.bin> lifted at base + 4 * i, one line each, in the form
//!       recomp-rs/check_words.py writes for the Python lifter.
//!   rekarina-lift scan-words <words.bin> <base hex> <out.txt>
//!       the registers slim.rs says each of these words reads, surely writes and may write (X0-X30, SP, V0-V31 from bit 0).
//!   rekarina-lift emit <threads> <job.txt> <results.jsonl> [<job.txt> <results.jsonl> ...]
//!       the chunks of each module, from the job files recomp/gen.py --rust writes (job.rs).

mod emit;
mod flags;
mod job;
mod lifter;
mod regs;
mod simd_c;
mod slim;
mod stack;

use lifter::{Lifter, Target};
use simd_c::SimdC;
use std::io::Write;

fn esc(s: &str) -> String {
    s.replace('\\', "\\\\").replace('\n', "\\n").replace('\t', "\\t")
}

fn lift_words(args: &[String]) -> Result<(), String> {
    if args.len() != 3 {
        return Err("lift-words <words.bin> <base hex> <out.txt>".into());
    }
    let data = std::fs::read(&args[0]).map_err(|e| format!("{}: {}", args[0], e))?;
    let base = u64::from_str_radix(args[1].trim_start_matches("0x"), 16).map_err(|e| e.to_string())?;
    let lifter = Lifter { sc: SimdC };
    let f = std::fs::File::create(&args[2]).map_err(|e| format!("{}: {}", args[2], e))?;
    let mut out = std::io::BufWriter::with_capacity(1 << 20, f);
    for (i, ch) in data.chunks_exact(4).enumerate() {
        let w = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
        let pc = base + 4 * i as u64;
        let line = match lifter.lift(w, pc) {
            Ok(ins) => {
                let target = match &ins.target {
                    Target::None => String::new(),
                    Target::Addr(a) => format!("{:x}", a),
                    Target::Reg(r) => r.clone(),
                };
                format!("{}\t{}\t{}\t{}", ins.kind.name(), esc(&ins.code), target, esc(ins.cond.as_deref().unwrap_or("")))
            }
            Err(msg) => format!("UNSUPPORTED\t{}", esc(&msg)),
        };
        writeln!(out, "{:x}\t{:08x}\t{}", pc, w, line).map_err(|e| e.to_string())?;
    }
    out.flush().map_err(|e| e.to_string())
}

fn scan_words(args: &[String]) -> Result<(), String> {
    if args.len() != 3 {
        return Err("scan-words <words.bin> <base hex> <out.txt>".into());
    }
    let data = std::fs::read(&args[0]).map_err(|e| format!("{}: {}", args[0], e))?;
    let base = u64::from_str_radix(args[1].trim_start_matches("0x"), 16).map_err(|e| e.to_string())?;
    let lifter = Lifter { sc: SimdC };
    let mut out = String::new();
    for (i, ch) in data.chunks_exact(4).enumerate() {
        let w = u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
        let line = match lifter.lift(w, base + 4 * i as u64) {
            Ok(ins) if ins.kind.name() == "op" => match slim::scan(&ins.code) {
                Ok(e) => format!("{:x} {:x} {:x}", e.r, e.w, e.m),
                Err(m) => format!("ERROR {}", esc(&m)),
            },
            Ok(ins) => format!("- {}", ins.kind.name()),
            Err(m) => format!("- {}", esc(&m)),
        };
        out.push_str(&format!("{:08x} {}\n", w, line));
    }
    std::fs::write(&args[2], out).map_err(|e| format!("{}: {}", args[2], e))
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let r = match args.get(1).map(String::as_str) {
        Some("lift-words") => lift_words(&args[2..]),
        Some("scan-words") => scan_words(&args[2..]),
        Some("emit") if args.len() >= 5 && args.len() % 2 == 1 => {
            let files: Vec<(String, String)> = args[3..].chunks(2).map(|p| (p[0].clone(), p[1].clone())).collect();
            job::run(&files, args[2].parse().unwrap_or(1))
        }
        _ => Err("usage: rekarina-lift lift-words <words.bin> <base hex> <out.txt> | emit <threads> <job.txt> <results.jsonl> [<job.txt> <results.jsonl> ...]".into()),
    };
    if let Err(e) = r {
        eprintln!("rekarina-lift: {}", e);
        std::process::exit(1);
    }
}
