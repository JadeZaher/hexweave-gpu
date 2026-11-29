//! Wall-clock laps around work that can block (tile file reads and writes, hashing, decode,
//! encode, fsync, view attach, checkpoints, log writes) and process CPU time; process-lifetime
//! telemetry only, never state. See CONNECTED.md §Tile clock.

use serde_json::{json, Value};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;
use std::time::Instant;

pub(super) const READ_FILE: usize = 0;
pub(super) const DECODE: usize = 1;
pub(super) const HASH: usize = 2;
pub(super) const ATTACH: usize = 3;
pub(super) const ENCODE: usize = 4;
pub(super) const FSYNC: usize = 5;
pub(super) const PLACE: usize = 6;
pub(super) const CHECKPOINT: usize = 7;
pub(super) const LOG: usize = 8;
const NAMES: [&str; 9] = [
    "read_file",
    "decode",
    "hash",
    "attach",
    "encode",
    "fsync",
    "place",
    "checkpoint",
    "log",
];

static NANOS: [AtomicU64; 9] = [const { AtomicU64::new(0) }; 9];

static STARTED: OnceLock<Instant> = OnceLock::new();

/// Adds the time since `started` to `part` and returns a fresh start.
pub(super) fn lap(part: usize, started: Instant) -> Instant {
    NANOS[part].fetch_add(started.elapsed().as_nanos() as u64, Ordering::Relaxed);
    Instant::now()
}

/// Marks the process clock's origin (first call wins).
pub(super) fn start() {
    STARTED.get_or_init(Instant::now);
}

/// Cumulative seconds per blocking part, process CPU (user + kernel) and process wall seconds.
pub(super) fn report() -> Value {
    let mut value = json!({});
    for (name, nanos) in NAMES.iter().zip(&NANOS) {
        value[*name] = json!(nanos.load(Ordering::Relaxed) as f64 * 1e-9);
    }
    value["cpu_seconds"] = json!(cpu_seconds());
    value["wall_seconds"] = json!(STARTED.get().map(|t| t.elapsed().as_secs_f64()));
    value
}

/// User plus kernel CPU seconds of this process (`GetProcessTimes`; None elsewhere).
#[cfg(windows)]
fn cpu_seconds() -> Option<f64> {
    #[repr(C)]
    #[derive(Default)]
    struct FileTime {
        low: u32,
        high: u32,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GetCurrentProcess() -> isize;
        fn GetProcessTimes(
            process: isize,
            creation: *mut FileTime,
            exit: *mut FileTime,
            kernel: *mut FileTime,
            user: *mut FileTime,
        ) -> i32;
    }
    let mut times: [FileTime; 4] = Default::default();
    let [creation, exit, kernel, user] = &mut times;
    // SAFETY: four valid out-pointers and the current-process pseudo handle.
    let ok = unsafe { GetProcessTimes(GetCurrentProcess(), creation, exit, kernel, user) };
    let ticks = |t: &FileTime| (u64::from(t.high) << 32 | u64::from(t.low)) as f64;
    (ok != 0).then(|| (ticks(kernel) + ticks(user)) * 1e-7)
}

#[cfg(not(windows))]
fn cpu_seconds() -> Option<f64> {
    None
}
