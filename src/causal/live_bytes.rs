//! Live-byte counter for the large allocations of a tile-order wave's backward and tile step
//! (tile gradients, update deltas, rebuilt weight views); see CONNECTED.md §Geometry settings.

use super::connected_tile_wave::observe_activation;

#[cfg(not(test))]
mod state {
    use std::sync::atomic::{AtomicU64, Ordering};
    static LIVE: AtomicU64 = AtomicU64::new(0);
    static BASE: AtomicU64 = AtomicU64::new(0);

    pub fn add(bytes: u64) -> u64 {
        LIVE.fetch_add(bytes, Ordering::Relaxed) + bytes
    }
    pub fn sub(bytes: u64) {
        LIVE.fetch_sub(bytes, Ordering::Relaxed);
    }
    pub fn base() -> u64 {
        BASE.load(Ordering::Relaxed)
    }
    pub fn set_base(bytes: u64) {
        BASE.store(bytes, Ordering::Relaxed);
    }
}

/// Tests run concurrently on one process, so each test thread counts its own.
#[cfg(test)]
mod state {
    use std::cell::Cell;
    thread_local! {
        static LIVE: Cell<u64> = const { Cell::new(0) };
        static BASE: Cell<u64> = const { Cell::new(0) };
    }

    pub fn add(bytes: u64) -> u64 {
        LIVE.with(|live| {
            live.set(live.get() + bytes);
            live.get()
        })
    }
    pub fn sub(bytes: u64) {
        LIVE.with(|live| live.set(live.get().saturating_sub(bytes)));
    }
    pub fn base() -> u64 {
        BASE.with(Cell::get)
    }
    pub fn set_base(bytes: u64) {
        BASE.with(|base| base.set(bytes));
    }
}

/// Sets what the wave holds apart from this counter; the peak is `base + live`.
pub(super) fn set_base(bytes: usize) {
    state::set_base(bytes as u64);
    observe_activation(bytes + live_now());
}

fn live_now() -> usize {
    state::add(0) as usize
}

/// Counts `bytes` live and records the new peak.
pub(super) fn grow(bytes: usize) {
    let live = state::add(bytes as u64);
    observe_activation((state::base() + live) as usize);
}

/// Stops counting `bytes`.
pub(super) fn shrink(bytes: usize) {
    state::sub(bytes as u64);
}

/// RAII claim on `bytes` for a transient allocation.
pub(super) struct Hold(usize);

pub(super) fn hold(bytes: usize) -> Hold {
    grow(bytes);
    Hold(bytes)
}

impl Drop for Hold {
    fn drop(&mut self) {
        shrink(self.0);
    }
}
