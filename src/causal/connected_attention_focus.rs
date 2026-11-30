//! Diffuse-versus-selective statistics of the attention reach probe: effective rows, the largest
//! weight and where the largest-weight and largest-gradient rows fall; see CONNECTED.md
//! §Attention reach probe.

use super::bins::LABELS;
use serde_json::{json, Value};

/// Sum and sum of squares of a per-sample value (mean and standard deviation on demand).
#[derive(Clone, Copy, Default)]
struct Moments {
    sum: f64,
    squares: f64,
}

impl Moments {
    fn add(&mut self, value: f64) {
        self.sum += value;
        self.squares += value * value;
    }

    fn merge(&mut self, other: &Moments) {
        self.sum += other.sum;
        self.squares += other.squares;
    }

    fn mean(&self, samples: f64) -> f64 {
        self.sum / samples.max(1.0)
    }

    fn json(&self, samples: f64) -> Value {
        let mean = self.mean(samples);
        let variance = (self.squares / samples.max(1.0) - mean * mean).max(0.0);
        json!({"mean": mean, "sd": variance.sqrt()})
    }
}

/// Per-sample (one position of one head) focus sums, merged across heads, tiles and the mesh.
#[derive(Clone, Default)]
pub(super) struct Focus {
    samples: f64,
    grad_samples: f64,
    rows: f64,
    effective: Moments,
    ratio: f64,
    largest: Moments,
    largest_weight_bins: [f64; LABELS.len()],
    largest_grad_bins: [f64; LABELS.len()],
}

impl Focus {
    /// Adds one position: `exp(-sum p ln p)`, `max p` and the bins of the max-p and max-|g| rows.
    pub(super) fn add(&mut self, bins: &[usize], probabilities: &[f32], grads: &[f32]) {
        if probabilities.is_empty() {
            return;
        }
        let (mut entropy, mut best_weight, mut weight_row) = (0.0f64, 0.0f64, 0);
        let (mut best_grad, mut grad_row) = (0.0f64, None);
        for (row, (&p, &g)) in probabilities.iter().zip(grads).enumerate() {
            let p = f64::from(p);
            if p > 0.0 {
                entropy -= p * p.ln();
            }
            if p > best_weight {
                (best_weight, weight_row) = (p, row);
            }
            if f64::from(g).abs() > best_grad {
                (best_grad, grad_row) = (f64::from(g).abs(), Some(row));
            }
        }
        let effective = entropy.exp();
        let rows = probabilities.len() as f64;
        self.samples += 1.0;
        self.rows += rows;
        self.effective.add(effective);
        self.ratio += effective / rows;
        self.largest.add(best_weight);
        self.largest_weight_bins[bins[weight_row]] += 1.0;
        if let Some(row) = grad_row {
            self.grad_samples += 1.0;
            self.largest_grad_bins[bins[row]] += 1.0;
        }
    }

    /// Adds another focus's sums (pooled samples), for the tile and mesh means.
    pub(super) fn merge(&mut self, other: &Focus) {
        self.samples += other.samples;
        self.grad_samples += other.grad_samples;
        self.rows += other.rows;
        self.ratio += other.ratio;
        self.effective.merge(&other.effective);
        self.largest.merge(&other.largest);
        for bin in 0..LABELS.len() {
            self.largest_weight_bins[bin] += other.largest_weight_bins[bin];
            self.largest_grad_bins[bin] += other.largest_grad_bins[bin];
        }
    }

    /// Mean effective rows.
    pub(super) fn mean_effective(&self) -> f64 {
        self.effective.mean(self.samples)
    }

    /// Mean largest single-row weight.
    pub(super) fn mean_largest(&self) -> f64 {
        self.largest.mean(self.samples)
    }

    /// The bin holding the largest-weight row most often.
    pub(super) fn modal_bin(&self) -> usize {
        let bins = &self.largest_weight_bins;
        (0..bins.len()).fold(0, |best, bin| if bins[bin] > bins[best] { bin } else { best })
    }

    /// Means and standard deviations over samples, and the two bin histograms as shares.
    pub(super) fn json(&self) -> Value {
        let share = |counts: &[f64], total: f64| -> Vec<f64> {
            counts.iter().map(|count| count / total.max(1.0)).collect()
        };
        json!({"samples": self.samples, "rows": self.rows / self.samples.max(1.0),
            "eff_rows": self.effective.json(self.samples),
            "eff_over_rows": self.ratio / self.samples.max(1.0),
            "max_weight": self.largest.json(self.samples),
            "max_weight_bin_share": share(&self.largest_weight_bins, self.samples),
            "max_grad_bin_share": share(&self.largest_grad_bins, self.grad_samples)})
    }
}

/// The mesh focus lines and the most selective heads of a report, for the printed table.
pub(super) fn table(report: &Value) -> String {
    let mesh = &report["mesh"]["focus"];
    let number = |value: &Value| value.as_f64().unwrap_or(f64::NAN);
    let mut out = format!(
        "mesh focus: eff_rows {:.1} (sd {:.1}) of {:.1} rows = {:.3}; max_weight {:.3} (sd {:.3})\n",
        number(&mesh["eff_rows"]["mean"]),
        number(&mesh["eff_rows"]["sd"]),
        number(&mesh["rows"]),
        number(&mesh["eff_over_rows"]),
        number(&mesh["max_weight"]["mean"]),
        number(&mesh["max_weight"]["sd"])
    );
    out += "bin                  ";
    for label in LABELS.iter().take(LABELS.len() - 1) {
        out += &format!("{label:>7}");
    }
    out += "\n";
    for (name, key) in [("max-weight row share", "max_weight_bin_share"), ("max-grad row share  ", "max_grad_bin_share")] {
        out += name;
        out += " ";
        for share in mesh[key].as_array().into_iter().flatten().take(LABELS.len() - 1) {
            out += &format!("{:>7.3}", number(share));
        }
        out += "\n";
    }
    out += "most selective heads: tile head eff_rows max_weight modal_bin\n";
    for head in report["selective_heads"].as_array().into_iter().flatten() {
        out += &format!(
            "  {:>4} {:>4} {:>8.1} {:>10.3} {:>9}\n",
            head["tile"],
            head["head"],
            number(&head["eff_rows"]),
            number(&head["max_weight"]),
            head["modal_bin"].as_str().unwrap_or("?")
        );
    }
    out
}
