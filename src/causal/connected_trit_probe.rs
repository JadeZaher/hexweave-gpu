//! Session-only E trit reversal instrument (both update modes); see CONNECTED.md §D5.

use crate::ternary::TernaryMatrix;
use serde_json::{json, Value};

/// Last transition direction per E coordinate, with cumulative transition and reversal counts.
#[derive(Clone, Debug, Default)]
pub(super) struct TritProbe {
    directions: Vec<i8>,
    pub transitions: u64,
    pub reversals: u64,
}

impl TritProbe {
    /// Counts every trit of `after` that differs from `before`; a reversal opposes k's last move.
    pub fn observe(&mut self, before: &TernaryMatrix, after: &TernaryMatrix) {
        if self.directions.len() != after.len() {
            self.directions = vec![0; after.len()];
        }
        let pairs = before.packed_bytes().iter().zip(after.packed_bytes());
        for (byte, _) in pairs.enumerate().filter(|(_, (old, new))| old != new) {
            for k in 4 * byte..(4 * byte + 4).min(after.len()) {
                let (Ok(old), Ok(new)) = (before.value(k), after.value(k)) else {
                    continue;
                };
                if old == new {
                    continue;
                }
                let direction = (new - old).signum();
                self.transitions += 1;
                self.reversals += u64::from(self.directions[k] == -direction);
                self.directions[k] = direction;
            }
        }
    }

    /// Reversals / transitions since `previous` (null without transitions).
    pub fn report(&self, previous: (u64, u64)) -> Value {
        let transitions = self.transitions - previous.0;
        let reversals = self.reversals - previous.1;
        json!({"transitions": transitions, "reversals": reversals,
            "reversal_ratio": (transitions > 0).then(|| reversals as f64 / transitions as f64)})
    }

    pub fn mark(&self) -> (u64, u64) {
        (self.transitions, self.reversals)
    }
}
