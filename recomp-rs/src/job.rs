//! The job file recomp/gen.py --rust writes for one module, and the emission it asks for.
//!
//! A text file, one record a line, numbers in hex but the counts and options:
//!   module <name> <lo> <hi>                 the text section's bounds
//!   image <path>                            the text section's words, little-endian (lo onwards)
//!   opts <reg_locals> <callee_saved 0|1> <kept_uses> <temps_unsaved 0|1> <inline_leaves>
//!   hooks all | hooks <addr> ...            functions whose entry calls FN_ENTER
//!   starts <addr> ...                       every function start (several lines)
//!   setjmp <addr> ...
//!   spin <back-edge> <head>
//!   resolved <br> <target> ...              jumptables.resolve
//!   computed <br>                           unresolved, jumptables.is_computed
//!   patch <addr> <set> w <word> ...         a replacement (words already resolved, page included)
//!   patch <addr> <set> cave <base> <word> ...
//!   outdir <folder>                         where the chunks go, as <module>_<number 4 digits>.c
//!   chunk <number> <entry>:<end> ...

use crate::emit::{chunk_text, Alt, Emitter, Module};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Mutex;

pub struct Chunk {
    pub number: usize,
    pub path: String,
    pub fns: Vec<(u64, u64)>,
}

fn hexs(s: &str) -> Result<u64, String> {
    u64::from_str_radix(s, 16).map_err(|e| format!("{}: {}", s, e))
}

pub fn read(path: &str) -> Result<(Module, Vec<Chunk>), String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {}", path, e))?;
    let mut m = Module {
        name: String::new(),
        words: Vec::new(),
        lo: 0,
        hi: 0,
        starts: HashSet::new(),
        sorted_starts: Vec::new(),
        patched: HashMap::new(),
        spins: HashMap::new(),
        setjmp_plts: HashSet::new(),
        resolved: HashMap::new(),
        computed: HashSet::new(),
        reg_locals: crate::regs::LOCALS,
        callee_saved: true,
        kept_uses: 0,
        temps_unsaved: false,
        fn_hooks: None,
    };
    let mut chunks = Vec::new();
    let mut outdir = String::new();
    for line in text.lines() {
        let f: Vec<&str> = line.split_whitespace().collect();
        if f.is_empty() {
            continue;
        }
        match f[0] {
            "module" => {
                m.name = f[1].to_string();
                m.lo = hexs(f[2])?;
                m.hi = hexs(f[3])?;
            }
            "image" => {
                let p = line[6..].trim();
                let b = std::fs::read(p).map_err(|e| format!("{}: {}", p, e))?;
                m.words = b.chunks_exact(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
            }
            "opts" => {
                m.reg_locals = f[1].parse().map_err(|_| "opts")?;
                m.callee_saved = f[2] == "1";
                m.kept_uses = f[3].parse().map_err(|_| "opts")?;
                m.temps_unsaved = f[4] == "1";
                if f[5] != "0" {
                    return Err("inline leaves are not supported here (gen.py --inline-leaves)".into());
                }
            }
            "hooks" => {
                if f.len() == 2 && f[1] == "all" {
                    m.fn_hooks = None;
                } else {
                    let mut h = HashSet::new();
                    for a in &f[1..] {
                        h.insert(hexs(a)?);
                    }
                    m.fn_hooks = Some(h);
                }
            }
            "starts" => {
                for a in &f[1..] {
                    m.starts.insert(hexs(a)?);
                }
            }
            "setjmp" => {
                for a in &f[1..] {
                    m.setjmp_plts.insert(hexs(a)?);
                }
            }
            "spin" => {
                m.spins.insert(hexs(f[1])?, hexs(f[2])?);
            }
            "resolved" => {
                let mut v = Vec::new();
                for a in &f[2..] {
                    v.push(hexs(a)?);
                }
                m.resolved.insert(hexs(f[1])?, v);
            }
            "computed" => {
                m.computed.insert(hexs(f[1])?);
            }
            "patch" => {
                let a = hexs(f[1])?;
                let set: usize = f[2].parse().map_err(|_| "patch set")?;
                let alt = if f[3] == "cave" {
                    let base = hexs(f[4])?;
                    let mut words = Vec::new();
                    for w in &f[5..] {
                        words.push(hexs(w)? as u32);
                    }
                    Alt::Cave { base, words }
                } else {
                    let mut words = Vec::new();
                    for w in &f[4..] {
                        words.push(hexs(w)? as u32);
                    }
                    Alt::Words(words)
                };
                m.patched.entry(a).or_insert_with(Vec::new).push((set, alt));
            }
            "outdir" => outdir = line[7..].trim().to_string(),
            "chunk" => {
                let number: usize = f[1].parse().map_err(|_| "chunk number")?;
                let mut fns = Vec::new();
                for r in &f[2..] {
                    let (e, n) = r.split_once(':').ok_or("chunk range")?;
                    fns.push((hexs(e)?, hexs(n)?));
                }
                let path = std::path::Path::new(&outdir).join(format!("{}_{:04}.c", m.name, number));
                chunks.push(Chunk { number, path: path.to_string_lossy().to_string(), fns });
            }
            other => return Err(format!("{}: unknown record {}", path, other)),
        }
    }
    let mut ss: Vec<u64> = m.starts.iter().copied().collect();
    ss.sort_unstable();
    m.sorted_starts = ss;
    Ok((m, chunks))
}

/// Writes path only when its bytes change (gen.py write_if_changed); true when written.
pub fn write_if_changed(path: &str, data: &[u8]) -> Result<bool, String> {
    if let Ok(old) = std::fs::read(path) {
        if old == data {
            return Ok(false);
        }
    }
    let p = std::path::Path::new(path);
    let tmp = p.with_file_name(format!(".{}.{}.tmp", p.file_name().unwrap().to_string_lossy(), std::process::id()));
    std::fs::write(&tmp, data).map_err(|e| format!("{}: {}", tmp.display(), e))?;
    let mut last = None;
    for _ in 0..120 {
        match std::fs::rename(&tmp, p) {
            Ok(()) => return Ok(true),
            Err(e) => {
                last = Some(e);
                std::thread::sleep(std::time::Duration::from_millis(250));
            }
        }
    }
    let _ = std::fs::remove_file(&tmp);
    Err(format!("{}: {}", path, last.unwrap()))
}

fn json_str(s: &str) -> String {
    let mut o = String::from("\"");
    for ch in s.chars() {
        match ch {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

/// Emits every chunk on `jobs` threads, each with an Emitter of its own (as gen.py's workers have), largest first;
/// writes one JSON line a chunk to `results`: module, number, file, functions, bytes, written, error, seconds,
/// stats, unsupported.
pub fn run(path: &str, results: &str, jobs: usize) -> Result<(), String> {
    let (m, mut chunks) = read(path)?;
    let size = |c: &Chunk| c.fns.iter().map(|(e, n)| n - e).sum::<u64>();
    chunks.sort_by(|a, b| size(b).cmp(&size(a)).then(a.number.cmp(&b.number)));
    let next = AtomicUsize::new(0);
    let out: Mutex<Vec<String>> = Mutex::new(Vec::new());
    let failed: Mutex<Option<String>> = Mutex::new(None);
    std::thread::scope(|s| {
        for _ in 0..jobs.max(1) {
            s.spawn(|| {
                let mut e = Emitter::new(&m);
                loop {
                    let k = next.fetch_add(1, Ordering::Relaxed);
                    if k >= chunks.len() || failed.lock().unwrap().is_some() {
                        break;
                    }
                    let c = &chunks[k];
                    let t0 = std::time::Instant::now();
                    e.stats = Default::default();
                    e.unsupported.clear();
                    let text = match chunk_text(&m.name, c.number, &mut e, &c.fns) {
                        Ok(t) => t,
                        Err(err) => {
                            *failed.lock().unwrap() = Some(format!("chunk {}: {}", c.number, err));
                            break;
                        }
                    };
                    let (written, error) = match write_if_changed(&c.path, text.as_bytes()) {
                        Ok(w) => (w, None),
                        Err(err) => (false, Some(err)),
                    };
                    let file = std::path::Path::new(&c.path).file_name().unwrap().to_string_lossy().to_string();
                    let stats: Vec<String> = e.stats.v.iter().map(|(k, v)| format!("{}: {}", json_str(k), v)).collect();
                    let uns: Vec<String> = e.unsupported.iter().map(|(k, v)| format!("{}: {}", json_str(k), v)).collect();
                    let line = format!(
                        "{{\"module\": {}, \"number\": {}, \"file\": {}, \"functions\": {}, \"bytes\": {}, \"written\": {}, \"error\": {}, \"seconds\": {:.4}, \"stats\": {{{}}}, \"unsupported\": {{{}}}}}",
                        json_str(&m.name),
                        c.number,
                        json_str(&file),
                        c.fns.len(),
                        text.len(),
                        written,
                        error.map(|x| json_str(&x)).unwrap_or_else(|| "null".into()),
                        t0.elapsed().as_secs_f64(),
                        stats.join(", "),
                        uns.join(", ")
                    );
                    out.lock().unwrap().push(line);
                }
            });
        }
    });
    if let Some(e) = failed.into_inner().unwrap() {
        return Err(e);
    }
    let mut lines = out.into_inner().unwrap();
    lines.sort();
    std::fs::write(results, lines.join("\n") + "\n").map_err(|e| format!("{}: {}", results, e))
}
