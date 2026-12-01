//! Mined anchors: a per-position loss weight on far-context-decidable train offsets.
//! The stream stays dense; see AGENTS.md §Mined anchors. The index comes from `scripts/honey_mined_anchors.py`.

use super::connected_state::Counters;
use super::storage_paths::digest;
use anyhow::{ensure, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// Config block `data.mined_anchors`: the index file, the weight of its positions and the normalisation.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Spec {
    pub path: PathBuf,
    /// Multiplier on a mined position's task gradient; every other position keeps 1.0 before normalisation.
    pub weight: f64,
    /// Divide every weight by the stream's mean weight; the average anchor weighs 1.0 over a full epoch only.
    #[serde(default = "default_true")]
    pub normalise: bool,
}

fn default_true() -> bool {
    true
}

impl Spec {
    /// Admission: a finite weight in [1, 64].
    pub fn validate(&self) -> Result<()> {
        ensure!(
            self.weight.is_finite() && (1.0..=64.0).contains(&self.weight),
            "mined_anchors weight must be in 1..=64"
        );
        Ok(())
    }

    /// SHA-256 of the index bytes; part of the run identity next to the path, weight and normalisation.
    pub fn content_sha256(&self) -> Result<String> {
        Ok(digest(&std::fs::read(&self.path).with_context(|| {
            format!("reading mined anchor index {}", self.path.display())
        })?))
    }
}

/// The verified index and the two weights it induces.
pub(super) struct Weights {
    offsets: Vec<u64>,
    mined: f32,
    ordinary: f32,
}

impl Weights {
    /// Load `spec`, refusing an index mined from other train bytes, unsorted, empty or out of range.
    pub fn load(spec: &Spec, train_sha256: &str, train_length: u64) -> Result<Self> {
        spec.validate()?;
        let sidecar: Value = serde_json::from_slice(&std::fs::read(sidecar_path(&spec.path))?)?;
        ensure!(
            sidecar["kind"] == "mined-anchors" && sidecar["schema"] == 1,
            "not a mined-anchors sidecar"
        );
        ensure!(
            sidecar["train_sha256"] == json!(train_sha256),
            "mined anchor index was mined from a different train.txt"
        );
        let raw = std::fs::read(&spec.path)?;
        ensure!(
            !raw.is_empty() && raw.len() % 8 == 0 && sidecar["count"] == json!(raw.len() / 8),
            "mined anchor index length does not match its sidecar"
        );
        let offsets: Vec<u64> = raw
            .chunks_exact(8)
            .map(|chunk| u64::from_le_bytes(chunk.try_into().expect("8-byte chunk")))
            .collect();
        ensure!(
            offsets.windows(2).all(|pair| pair[0] < pair[1]),
            "mined anchor offsets must be strictly increasing"
        );
        ensure!(
            offsets.last().is_some_and(|&last| last < train_length),
            "mined anchor offset beyond train.txt"
        );
        // Mean weight over one full epoch of the dense stream: (N - M + w M) / N (partial epochs differ).
        let share = offsets.len() as f64 / train_length as f64;
        let mean = if spec.normalise {
            1.0 + (spec.weight - 1.0) * share
        } else {
            1.0
        };
        Ok(Self {
            offsets,
            mined: (spec.weight / mean) as f32,
            ordinary: (1.0 / mean) as f32,
        })
    }

    /// How many mined offsets the index holds.
    pub fn count(&self) -> usize {
        self.offsets.len()
    }

    /// The `index`-th mined offset (ascending).
    pub fn at(&self, index: usize) -> u64 {
        self.offsets[index]
    }

    /// Whether the target at train `offset` is a mined position.
    pub fn is_mined(&self, offset: u64) -> bool {
        self.offsets.binary_search(&offset).is_ok()
    }

    /// The task-gradient multiplier of the target at train `offset`.
    pub fn weight_at(&self, offset: u64) -> f32 {
        if self.is_mined(offset) {
            self.mined
        } else {
            self.ordinary
        }
    }
}

/// A weighted upstream adjoint's unit-clipped correction and norm as they would be unweighted: the weight
/// scales only the task gradient that updates weights, never the predictor or memory inputs. Weight 1.0 is exact.
pub(super) fn unweighted_adjoint(upstream: &[f32], weight: f32) -> anyhow::Result<(Vec<f32>, f64)> {
    use super::{connected_signal::length, norm::unit_clip};
    if weight == 1.0 {
        return Ok((unit_clip(upstream)?, length(upstream)));
    }
    let plain: Vec<f32> = upstream.iter().map(|value| value / weight).collect();
    Ok((unit_clip(&plain)?, length(&plain)))
}

fn sidecar_path(index: &Path) -> PathBuf {
    index.with_extension("json")
}

/// Train-loss means split into mined and ordinary anchors (interval and cumulative); no-op without mined anchors.
pub(super) fn add_log(
    line: &mut Value,
    (current, previous): (&Counters, &Counters),
    (interval, total): (u64, u64),
) {
    if current.mined_anchors == 0 {
        return;
    }
    let mean = |sum: f64, count: u64| (count > 0).then(|| sum / count as f64);
    let new_mined = current.mined_anchors - previous.mined_anchors;
    let new_mined_loss = current.mined_loss_sum - previous.mined_loss_sum;
    let new_ordinary = interval - new_mined;
    let new_ordinary_loss = (current.loss_sum - previous.loss_sum) - new_mined_loss;
    line["train_loss_mined"] = json!(mean(current.mined_loss_sum, current.mined_anchors));
    line["train_loss_ordinary"] = json!(mean(
        current.loss_sum - current.mined_loss_sum,
        total - current.mined_anchors
    ));
    line["interval"]["anchors_mined"] = json!(new_mined);
    line["interval"]["train_loss_mined"] = json!(mean(new_mined_loss, new_mined));
    line["interval"]["anchors_ordinary"] = json!(new_ordinary);
    line["interval"]["train_loss_ordinary"] = json!(mean(new_ordinary_loss, new_ordinary));
}

#[cfg(test)]
#[path = "core_mined_contracts.rs"]
mod contracts;
