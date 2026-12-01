//! Interference probe statistics: gradient-pair agreement, per-tile samples and their summaries;
//! see CONNECTED.md §Interference probe.

use crate::causal::tile_gradients::{TileGradients, A, DOWN, G, K, O, Q, V};
use serde_json::{json, Value};

/// Pair kinds, in report order: same-story halves, different-story halves, the shuffled null,
/// different-story full waves, mined vs ordinary sum, mined vs mined across stories.
pub(super) const SAME: usize = 0;
pub(super) const CROSS: usize = 1;
pub(super) const NULL: usize = 2;
pub(super) const FULL: usize = 3;
pub(super) const MINED_ORDINARY: usize = 4;
pub(super) const MINED_MINED: usize = 5;
pub(super) const KINDS: usize = 6;
const NAMES: [&str; KINDS] = [
    "A same-story halves",
    "B cross-story halves",
    "C shuffled null",
    "E cross-story full waves",
    "D mined vs ordinary sum",
    "D mined vs mined, 2 stories",
];

/// Cosine and per-coordinate sign agreement of two gradient sums.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Pair {
    pub cosine: f64,
    pub sign: f64,
}

/// Agreement of the elementwise sum of `left` with the sum of `right`: the cosine over every
/// matrix coordinate, and the share of coordinates nonzero in both whose signs match (0.5, the
/// chance level, when no coordinate is). None when either sum is the zero vector.
pub(super) fn compare(left: &[&TileGradients], right: &[&TileGradients]) -> Option<Pair> {
    let (mut dot, mut norm_left, mut norm_right) = (0.0f64, 0.0f64, 0.0f64);
    let (mut both, mut agree) = (0u64, 0u64);
    for matrix in 0..left[0].values.len() {
        for at in 0..left[0].values[matrix].len() {
            let x: f64 = left.iter().map(|g| f64::from(g.values[matrix][at])).sum();
            let y: f64 = right.iter().map(|g| f64::from(g.values[matrix][at])).sum();
            (dot, norm_left, norm_right) = (dot + x * y, norm_left + x * x, norm_right + y * y);
            if x != 0.0 && y != 0.0 {
                both += 1;
                agree += u64::from((x > 0.0) == (y > 0.0));
            }
        }
    }
    if norm_left == 0.0 || norm_right == 0.0 {
        return None;
    }
    Some(Pair {
        cosine: dot / (norm_left.sqrt() * norm_right.sqrt()),
        sign: if both == 0 { 0.5 } else { agree as f64 / both as f64 },
    })
}

/// L2 norms of a gradient's attention (Q K V O), FFN (G A DOWN) and remaining matrices.
pub(super) fn split(gradient: &TileGradients) -> [f64; 3] {
    let squares = |indices: &[usize]| -> f64 {
        indices
            .iter()
            .flat_map(|&matrix| &gradient.values[matrix])
            .map(|&value| f64::from(value).powi(2))
            .sum()
    };
    let (attention, ffn) = (squares(&[Q, K, V, O]), squares(&[G, A, DOWN]));
    let all: f64 = gradient.values.iter().flatten().map(|&v| f64::from(v).powi(2)).sum();
    [attention.sqrt(), ffn.sqrt(), (all - attention - ffn).max(0.0).sqrt()]
}

/// Per-position gradient norms of one class at one tile.
#[derive(Clone, Copy, Default)]
pub(super) struct NormSum {
    pub count: u64,
    pub total: f64,
    pub parts: [f64; 3],
}

impl NormSum {
    /// Folds one position's gradient in.
    pub fn add(&mut self, gradient: &TileGradients) {
        let parts = split(gradient);
        self.count += 1;
        self.total += parts.iter().map(|p| p * p).sum::<f64>().sqrt();
        self.parts.iter_mut().zip(parts).for_each(|(sum, part)| *sum += part);
    }

    fn mean(&self) -> Option<f64> {
        (self.count > 0).then(|| self.total / self.count as f64)
    }
}

/// Samples of every kind at every tile, aligned by sample index (None: absent or degenerate).
pub(super) struct Tally {
    pub samples: Vec<Vec<Vec<Option<Pair>>>>,
    /// Per tile: mined gradients opposing the ordinary sum, and mined gradients checked.
    pub opposed: Vec<[u64; 2]>,
    /// Per tile: mined and ordinary per-position norms.
    pub norms: Vec<[NormSum; 2]>,
}

impl Tally {
    pub fn new(tiles: usize) -> Self {
        Self {
            samples: vec![vec![Vec::new(); tiles]; KINDS],
            opposed: vec![[0; 2]; tiles],
            norms: vec![[NormSum::default(); 2]; tiles],
        }
    }
}

/// Mean and standard error of the mean (0 below two values).
pub(super) fn mean_se(values: &[f64]) -> (f64, f64) {
    let n = values.len() as f64;
    if values.is_empty() {
        return (f64::NAN, f64::NAN);
    }
    let mean = values.iter().sum::<f64>() / n;
    if values.len() < 2 {
        return (mean, 0.0);
    }
    let variance = values.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, (variance / n).sqrt())
}

fn stat(values: &[f64]) -> Value {
    let (mean, se) = mean_se(values);
    json!({"mean": mean, "se": se})
}

/// Summary of aligned per-sample pairs: cosine and sign mean and se over the present samples.
fn summary(samples: &[Option<Pair>]) -> Value {
    let present: Vec<Pair> = samples.iter().flatten().copied().collect();
    let cosine: Vec<f64> = present.iter().map(|p| p.cosine).collect();
    let sign: Vec<f64> = present.iter().map(|p| p.sign).collect();
    json!({"n": present.len(), "cosine": stat(&cosine), "sign": stat(&sign)})
}

/// Per sample index the mean over tiles that have it, then `summary` over samples.
fn averaged(tiles: &[Vec<Option<Pair>>]) -> Value {
    let count = tiles.first().map_or(0, Vec::len);
    let per_sample: Vec<Option<Pair>> = (0..count)
        .map(|at| {
            let present: Vec<Pair> = tiles.iter().filter_map(|tile| tile[at]).collect();
            let n = present.len() as f64;
            (n > 0.0).then(|| Pair {
                cosine: present.iter().map(|p| p.cosine).sum::<f64>() / n,
                sign: present.iter().map(|p| p.sign).sum::<f64>() / n,
            })
        })
        .collect();
    summary(&per_sample)
}

fn norm_json(sum: &NormSum) -> Value {
    let parts = |part: usize| (sum.count > 0).then(|| sum.parts[part] / sum.count as f64);
    json!({"positions": sum.count, "mean_norm": sum.mean(), "attention": parts(0),
        "ffn": parts(1), "other": parts(2)})
}

impl Tally {
    /// The JSON body: averages over tiles, per-tile summaries, norm split and ranked tiles.
    pub fn report(&self, tile_ids: &[usize]) -> Value {
        let tiles = tile_ids.len();
        let average: Vec<Value> = (0..KINDS)
            .map(|k| json!({"pair": NAMES[k], "summary": averaged(&self.samples[k])}))
            .collect();
        let per_tile: Vec<Value> = (0..tiles)
            .map(|t| {
                let pairs: Vec<Value> =
                    (0..KINDS).map(|k| summary(&self.samples[k][t])).collect();
                let [mined, ordinary] = self.norms[t];
                let ratio = mined.mean().zip(ordinary.mean()).map(|(m, o)| m / o);
                let [opposed, checked] = self.opposed[t];
                json!({"step": t, "tile": tile_ids[t], "pairs": pairs,
                    "mined_norm": norm_json(&mined), "ordinary_norm": norm_json(&ordinary),
                    "norm_ratio_mined_over_ordinary": ratio,
                    "mined_opposes_ordinary": {"opposed": opposed, "checked": checked,
                        "rate": (checked > 0).then(|| opposed as f64 / checked as f64)}})
            })
            .collect();
        let ratios: Vec<f64> = (0..tiles)
            .filter_map(|t| self.norms[t][0].mean().zip(self.norms[t][1].mean()))
            .map(|(m, o)| m / o)
            .collect();
        let (opposed, checked) = self.opposed.iter().fold((0, 0), |a, b| (a.0 + b[0], a.1 + b[1]));
        let mut ranked: Vec<(f64, usize)> = (0..tiles)
            .filter_map(|t| {
                let cosines: Vec<f64> =
                    self.samples[SAME][t].iter().flatten().map(|p| p.cosine).collect();
                (!cosines.is_empty()).then(|| (mean_se(&cosines).0, tile_ids[t]))
            })
            .collect();
        ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
        let pick = |slice: &[(f64, usize)]| -> Vec<Value> {
            slice.iter().map(|&(c, t)| json!({"tile": t, "cosine_a": c})).collect()
        };
        let edge = ranked.len().min(3);
        json!({"average": average, "tiles": per_tile,
            "mesh": {"norm_ratio_mean": stat(&ratios).get("mean"),
                "mined_opposes_ordinary_rate": (checked > 0).then(|| opposed as f64 / checked as f64),
                "mined_checked": checked},
            "most_agreeing_tiles": pick(&ranked[..edge]),
            "least_agreeing_tiles": pick(&ranked[ranked.len() - edge..])})
    }
}

/// The compact stdout table of a probe report.
pub fn table(report: &Value) -> String {
    let f = |v: &Value, digits: usize| match v.as_f64() {
        Some(x) => format!("{x:+.digits$}"),
        None => "   n/a".into(),
    };
    let cell = |s: &Value| {
        format!("{} ±{:.3} | {} ±{:.3}", f(&s["cosine"]["mean"], 3),
            s["cosine"]["se"].as_f64().unwrap_or(f64::NAN), f(&s["sign"]["mean"], 3),
            s["sign"]["se"].as_f64().unwrap_or(f64::NAN))
    };
    let mut out = format!("interference probe {} waves {} seed {} (averaged over tiles)\n{:<30} {:>4}  {:<24} sign\n",
        report["checkpoint"], report["waves"], report["seed"], "pair", "n", "cosine");
    for row in report["average"].as_array().into_iter().flatten() {
        let s = &row["summary"];
        out += &format!("{:<30} {:>4}  {}\n", row["pair"].as_str().unwrap_or(""), s["n"], cell(s));
    }
    out += "\nper tile       A cos | sign           B cos | sign           D cos | sign         norm x  opposed\n";
    for t in report["tiles"].as_array().into_iter().flatten() {
        let p = &t["pairs"];
        out += &format!("{:>3} (t{:>2})  {}   {}   {}   {}  {}\n", t["step"], t["tile"],
            cell(&p[SAME]), cell(&p[CROSS]), cell(&p[MINED_ORDINARY]),
            f(&t["norm_ratio_mined_over_ordinary"], 2), f(&t["mined_opposes_ordinary"]["rate"], 2));
    }
    let tiles = |k: &str| -> String {
        report[k].as_array().into_iter().flatten()
            .map(|t| format!("t{} ({})", t["tile"], f(&t["cosine_a"], 3))).collect::<Vec<_>>().join(", ")
    };
    out += &format!("\nmost agreeing (A cosine): {}\nleast agreeing: {}\nmesh mined/ordinary norm {}  mined opposing the ordinary sum {}\n",
        tiles("most_agreeing_tiles"), tiles("least_agreeing_tiles"),
        f(&report["mesh"]["norm_ratio_mean"], 2), f(&report["mesh"]["mined_opposes_ordinary_rate"], 3));
    out
}
