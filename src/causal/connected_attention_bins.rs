//! Distance bins and per-head accumulators of the attention reach probe; see CONNECTED.md
//! §Attention reach probe.

use super::focus::Focus;
use serde_json::{json, Value};

/// Bin labels by byte distance, then the deep-row bin (always last).
pub(super) const LABELS: [&str; 9] = [
    "0-3", "4-7", "8-15", "16-31", "32-63", "64-127", "128-511", "512+", "deep",
];
/// The deep-row bin: rows of earlier positions' outputs (CONNECTED.md §Deep rows).
pub(super) const DEEP: usize = LABELS.len() - 1;
/// Bins by distance (excluding `deep`).
pub(super) const DISTANCE_BINS: usize = 8;
/// First bin whose rows lie 16 or more bytes back, and the first 32 or more back.
const FROM_16: usize = 3;
const FROM_32: usize = 4;
const EDGES: [usize; DISTANCE_BINS - 1] = [4, 8, 16, 32, 64, 128, 512];

/// The distance bin of a row whose span ends `distance` bytes behind the newest window byte.
pub(super) fn bin_of(distance: usize) -> usize {
    EDGES.iter().take_while(|&&edge| distance >= edge).count()
}

/// Bin of each window row: its span end's distance from the newest byte (0 for the newest).
pub(super) fn row_bins(len: usize, spans: Option<&[(usize, usize)]>, rows: usize) -> Vec<usize> {
    (0..rows)
        .map(|row| {
            let end = spans.map_or(row + 1, |spans| spans[row].1);
            bin_of(len - end)
        })
        .collect()
}

/// Sums over positions for one head: rows, uniform share, mass, logit-gradient norm and share,
/// and the focus statistics.
#[derive(Clone, Default)]
pub(super) struct Head {
    rows: [f64; LABELS.len()],
    uniform: [f64; LABELS.len()],
    mass: [f64; LABELS.len()],
    grad_norm: [f64; LABELS.len()],
    grad_share: [f64; LABELS.len()],
    focus: Focus,
    positions: usize,
}

impl Head {
    /// Adds one position: softmax `probabilities` and logit adjoints `grads` per row in `bins`.
    pub(super) fn add(&mut self, bins: &[usize], probabilities: &[f32], grads: &[f32]) {
        let (mut mass, mut sq) = ([0.0f64; LABELS.len()], [0.0f64; LABELS.len()]);
        let mut rows = [0.0f64; LABELS.len()];
        for ((&bin, &p), &g) in bins.iter().zip(probabilities).zip(grads) {
            rows[bin] += 1.0;
            mass[bin] += f64::from(p);
            sq[bin] += f64::from(g) * f64::from(g);
        }
        let (total_rows, total_sq) = ((bins.len() as f64).max(1.0), sq.iter().sum::<f64>());
        for bin in 0..LABELS.len() {
            self.rows[bin] += rows[bin];
            self.uniform[bin] += rows[bin] / total_rows;
            self.mass[bin] += mass[bin];
            self.grad_norm[bin] += sq[bin].sqrt();
            if total_sq > 0.0 {
                self.grad_share[bin] += sq[bin] / total_sq;
            }
        }
        self.focus.add(bins, probabilities, grads);
        self.positions += 1;
    }

    /// The diffuse-versus-selective sums.
    pub(super) fn focus(&self) -> &Focus {
        &self.focus
    }

    /// Mean softmax mass summed over the bins (1 up to rounding once any position is added).
    pub(super) fn total_mass(&self) -> f64 {
        self.mass.iter().sum::<f64>() / self.positions.max(1) as f64
    }

    /// Mean mass beyond the first `from` bins.
    pub(super) fn mass_from(&self, from: usize) -> f64 {
        self.mass[from..].iter().sum::<f64>() / self.positions.max(1) as f64
    }

    /// The per-bin report, every field a mean over positions.
    pub(super) fn bins(&self) -> Value {
        let n = self.positions.max(1) as f64;
        let bins: Vec<Value> = LABELS
            .iter()
            .enumerate()
            .map(|(bin, label)| {
                json!({"bin": label, "rows": self.rows[bin] / n, "mass": self.mass[bin] / n,
                    "uniform_share": self.uniform[bin] / n, "grad_norm": self.grad_norm[bin] / n,
                    "grad_share": self.grad_share[bin] / n})
            })
            .collect();
        Value::Array(bins)
    }

    /// Adds another head's sums (position counts add too), for the tile and mesh means.
    pub(super) fn merge(&mut self, other: &Head) {
        let fields = [
            (&mut self.rows, &other.rows),
            (&mut self.uniform, &other.uniform),
            (&mut self.mass, &other.mass),
            (&mut self.grad_norm, &other.grad_norm),
            (&mut self.grad_share, &other.grad_share),
        ];
        for (mine, theirs) in fields {
            mine.iter_mut().zip(theirs).for_each(|(a, b)| *a += b);
        }
        self.focus.merge(&other.focus);
        self.positions += other.positions;
    }

    /// Mean gradient share beyond the first `from` bins.
    fn share_from(&self, from: usize) -> f64 {
        self.grad_share[from..].iter().sum::<f64>() / self.positions.max(1) as f64
    }

    /// Far-reach summary: mass and logit-gradient share beyond 16 and beyond 32 bytes.
    pub(super) fn far(&self) -> Value {
        json!({"mass_beyond_16": self.mass_from(FROM_16), "mass_beyond_32": self.mass_from(FROM_32),
            "grad_share_beyond_16": self.share_from(FROM_16),
            "grad_share_beyond_32": self.share_from(FROM_32)})
    }
}

/// A compact text table of the report: the mesh bins, then each tile's far reach.
pub(in crate::causal) fn table(report: &Value) -> String {
    let number = |value: &Value, key: &str| value[key].as_f64().unwrap_or(f64::NAN);
    let mut out = format!(
        "attention reach, {} positions, checkpoint {} (distance: span end to newest byte)\ngradient: {}\n",
        report["positions"], report["checkpoint"], report["gradient"]
    );
    out += "mesh (mean over tiles and heads)\nbin        rows    mass  uniform  grad_norm  grad_share\n";
    for bin in report["mesh"]["bins"].as_array().into_iter().flatten() {
        out += &format!(
            "{:<8} {:>7.1} {:>7.4} {:>8.4} {:>10.3e} {:>11.4}\n",
            bin["bin"].as_str().unwrap_or("?"),
            number(bin, "rows"),
            number(bin, "mass"),
            number(bin, "uniform_share"),
            number(bin, "grad_norm"),
            number(bin, "grad_share")
        );
    }
    out += "tile  mass>16  mass>32  grad>16  grad>32  eff/rows  max_w\n";
    for tile in report["tiles"].as_array().into_iter().flatten() {
        let far = &tile["summary"];
        out += &format!(
            "{:>4} {:>8.4} {:>8.4} {:>8.4} {:>8.4} {:>9.3} {:>6.3}\n",
            tile["tile"],
            number(far, "mass_beyond_16"),
            number(far, "mass_beyond_32"),
            number(far, "grad_share_beyond_16"),
            number(far, "grad_share_beyond_32"),
            number(&tile["focus"], "eff_over_rows"),
            number(&tile["focus"]["max_weight"], "mean")
        );
    }
    out + &super::focus::table(report)
}
