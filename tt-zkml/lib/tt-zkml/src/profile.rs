//! Where the time of a proof goes: with the environment variable `TT_ZKML_PROFILE` set, the prover prints the time and the
//! memory of its stages, and the time of building the columns of every kind of component. Nothing is measured without it.
//! A program can also ask for the stages itself ([`capture`], [`captured`]): they are kept then, and printed only with the variable.

use std::collections::BTreeMap;
use std::sync::Mutex;
use std::time::Instant;

static STATE: Mutex<Option<(Instant, Instant)>> = Mutex::new(None);
static PARTS: Mutex<BTreeMap<(&'static str, &'static str), (f64, u64)>> = Mutex::new(BTreeMap::new());

static CAPTURE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static STAGES: Mutex<Vec<(String, f64)>> = Mutex::new(Vec::new());

fn printing() -> bool {
    std::env::var_os("TT_ZKML_PROFILE").is_some()
}

pub fn enabled() -> bool {
    printing() || CAPTURE.load(std::sync::atomic::Ordering::Relaxed)
}

/// Keeps the stages of the proofs made from here on (their names and seconds) for [`captured`]; `false` stops that.
pub fn capture(on: bool) {
    CAPTURE.store(on, std::sync::atomic::Ordering::Relaxed);
    STAGES.lock().unwrap().clear();
}

/// The stages kept since [`capture`] or the last call of this: the name of each and its seconds, in their order.
pub fn captured() -> Vec<(String, f64)> {
    std::mem::take(&mut *STAGES.lock().unwrap())
}

fn rss_gib() -> f64 {
    let status = std::fs::read_to_string("/proc/self/status").unwrap_or_default();
    status.lines().find(|l| l.starts_with("VmRSS:")).and_then(|l| l.split_whitespace().nth(1).and_then(|v| v.parse::<f64>().ok())).unwrap_or(0.0) / 1048576.0
}

/// Starts the clock of a proof.
pub fn start() {
    if enabled() {
        let now = Instant::now();
        *STATE.lock().unwrap() = Some((now, now));
        PARTS.lock().unwrap().clear();
    }
}

/// The stage `name` ends here.
pub fn stage(name: &str) {
    if !enabled() {
        return;
    }
    let mut state = STATE.lock().unwrap();
    let now = Instant::now();
    let (start, last) = state.unwrap_or((now, now));
    if CAPTURE.load(std::sync::atomic::Ordering::Relaxed) {
        STAGES.lock().unwrap().push((name.to_string(), (now - last).as_secs_f64()));
    }
    if printing() {
        eprintln!("[profile] {:8.1} s  (+{:7.1} s)  {:6.1} GiB  {name}", (now - start).as_secs_f64(), (now - last).as_secs_f64(), rss_gib());
    }
    *state = Some((start, now));
}

/// Adds `since.elapsed()` to the part `(phase, kind)`, for `cells` cells.
pub fn add(phase: &'static str, kind: &'static str, since: Option<Instant>, cells: u64) {
    if let Some(t) = since {
        let mut parts = PARTS.lock().unwrap();
        let e = parts.entry((phase, kind)).or_insert((0.0, 0));
        e.0 += t.elapsed().as_secs_f64();
        e.1 += cells;
    }
}

/// A clock for [`add`], if profiling is on.
pub fn clock() -> Option<Instant> {
    enabled().then(Instant::now)
}

/// Prints the parts of a phase, the longest first.
pub fn report(phase: &'static str) {
    if !printing() {
        return;
    }
    let parts = PARTS.lock().unwrap();
    let mut rows: Vec<_> = parts.iter().filter(|((p, _), _)| *p == phase).map(|((_, k), (s, c))| (*k, *s, *c)).collect();
    rows.sort_by(|a, b| b.1.total_cmp(&a.1));
    for (kind, s, cells) in rows {
        eprintln!("[profile]     {phase:<22} {kind:<10} {s:8.1} s  {:9.1} M cells", cells as f64 / 1e6);
    }
}
