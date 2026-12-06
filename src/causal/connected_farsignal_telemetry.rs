//! Interval telemetry of exp/farsignal (pointer coverage by reason, pointed-row mass, aux loss,
//! aux/main K and Q gradient ratio, dL/dg split, S2 fit, far gain); per training thread, never
//! state (thread-local so concurrent runs, such as parallel tests, never mix).

use super::matcher::Reason;
use serde_json::{json, Value};
use std::cell::RefCell;
use std::collections::BTreeMap;

/// Sums since the last report.
#[derive(Default)]
struct Interval {
    /// Positions by reason: covered, none, near, beyond_reach, decoy_failed.
    reasons: [u64; 5],
    /// Deep-only softmax mass on the pointed row, summed over visits with a pointed row.
    pointed_mass: f64,
    pointed_visits: u64,
    /// Full-softmax probability of the pointed row and of the window rows, summed over visits.
    effective: [f64; 2],
    effective_visits: u64,
    /// Per (tile, head): pointed-row probability sum, window-rows probability sum, visits.
    effective_tile_head: BTreeMap<(usize, usize), [f64; 3]>,
    /// Per (tile, head): probability sum on all deep rows and visits (no pointer needed).
    deep_tile_head: BTreeMap<(usize, usize), [f64; 2]>,
    aux_loss: f64,
    aux_visits: u64,
    /// Aux weight applied per tile step, summed, and the steps.
    aux_weight: f64,
    aux_weight_steps: u64,
    /// Per tile step: |aux| / |main| of the K and Q gradients, summed, and the steps.
    ratio: [f64; 2],
    ratio_steps: u64,
    /// dL/dg summed over heads and visits: the pointed row's term, every other row's.
    gate_split: [f64; 2],
    /// Per (tile, head) credit rank of the pointed row: sums of n, top1, 1/rank, z_m, top_z,
    /// top_z >= 2.5, rows.
    credit: BTreeMap<(usize, usize), [f64; 7]>,
    /// Pointers whose next byte equals the target, and pointers checked: [real, decoy].
    next_hits: [u64; 2],
    next_total: [u64; 2],
    /// S2: out-of-sample explained variance and cosine numerators/denominators, samples.
    s2_error: f64,
    s2_energy: f64,
    s2_cosine: f64,
    /// Sums of y.a and |y|^2 (normalised units) for the best-scalar-rescale explained variance.
    s2_dot: f64,
    s2_ynorm: f64,
    s2_samples: u64,
    /// Far gain: loss with every gate at 0 minus the real loss, by covered/uncovered.
    gain: [f64; 2],
    gain_count: [u64; 2],
}

thread_local! {
    static INTERVAL: RefCell<Interval> = RefCell::new(Interval::default());
}

/// Applies `update` to this thread's interval.
fn with(update: impl FnOnce(&mut Interval)) {
    INTERVAL.with(|interval| update(&mut interval.borrow_mut()));
}

/// Counts one training batch's pointer reasons.
pub(in crate::causal) fn observe_reasons(reasons: impl Iterator<Item = Reason>) {
    with(|interval| {
        for reason in reasons {
            let slot = match reason {
                Reason::Covered => 0,
                Reason::None => 1,
                Reason::Near => 2,
                Reason::BeyondReach => 3,
                Reason::DecoyFailed => 4,
            };
            interval.reasons[slot] += 1;
        }
    });
}

/// Adds one batch's pointers whose next byte equals the target (`hits` of `total`), real or decoy.
pub(in crate::causal) fn observe_next_bytes(decoy: bool, hits: u64, total: u64) {
    with(|interval| {
        interval.next_hits[usize::from(decoy)] += hits;
        interval.next_total[usize::from(decoy)] += total;
    });
}

/// Adds one visit's mean-over-heads deep-only mass on the pointed row and its aux loss.
pub(in crate::causal) fn observe_aux(mass: f64, loss: f64) {
    with(|interval| {
        interval.pointed_mass += mass;
        interval.pointed_visits += 1;
        interval.aux_loss += loss;
        interval.aux_visits += 1;
    });
}

/// Adds one tile step's effective aux weight.
pub(in crate::causal) fn observe_weight(lambda: f32) {
    with(|interval| {
        interval.aux_weight += f64::from(lambda);
        interval.aux_weight_steps += 1;
    });
}

/// Adds one visit's mean-over-heads full-softmax probability on the pointed row and on the window rows.
pub(in crate::causal) fn observe_effective(pointer: f64, window: f64) {
    with(|interval| {
        interval.effective[0] += pointer;
        interval.effective[1] += window;
        interval.effective_visits += 1;
    });
}

/// Adds one visit's per-head `(pointed, window)` probabilities of tile `tile`.
pub(in crate::causal) fn observe_effective_heads(tile: usize, heads: &[(f64, f64)]) {
    with(|interval| {
        for (head, (pointer, window)) in heads.iter().enumerate() {
            let sums = interval.effective_tile_head.entry((tile, head)).or_default();
            *sums = [sums[0] + pointer, sums[1] + window, sums[2] + 1.0];
        }
    });
}

/// Adds one visit's per-head probability on all deep rows of tile `tile`.
pub(in crate::causal) fn observe_deep_heads(tile: usize, masses: &[f64]) {
    with(|interval| {
        for (head, mass) in masses.iter().enumerate() {
            let sums = interval.deep_tile_head.entry((tile, head)).or_default();
            *sums = [sums[0] + mass, sums[1] + 1.0];
        }
    });
}

/// Adds one tile step's |aux| / |main| norm ratio for K and Q.
pub(in crate::causal) fn observe_ratio(key: f64, query: f64) {
    with(|interval| {
        interval.ratio[0] += key;
        interval.ratio[1] += query;
        interval.ratio_steps += 1;
    });
}

/// Adds one head's dL/dg terms: the pointed row's and the rest's.
pub(in crate::causal) fn observe_gate_split(pointed: f64, rest: f64) {
    with(|interval| {
        interval.gate_split[0] += pointed;
        interval.gate_split[1] += rest;
    });
}

/// Adds one (position, head) observation of the pointed row's credit rank among `rows` deep rows
/// (1 = best), its z-score and the best z-score; measure-only.
pub(in crate::causal) fn observe_credit_rank(tile: usize, head: usize, rank: usize, z_pointed: f64, top_z: f64, rows: usize) {
    with(|interval| {
        let sums = interval.credit.entry((tile, head)).or_default();
        let add = [1.0, f64::from(u8::from(rank == 1)), 1.0 / rank as f64, z_pointed, top_z, f64::from(u8::from(top_z >= 2.5)), rows as f64];
        sums.iter_mut().zip(add).for_each(|(sum, value)| *sum += value);
    });
}

/// The credit-rank report: per (tile, head) entries and the all-observation top1, MRR and z means.
fn credit_report(credit: &BTreeMap<(usize, usize), [f64; 7]>) -> (Vec<Value>, [Option<f64>; 3]) {
    let entries = (credit.iter())
        .map(|((tile, head), [n, top1, mrr, z, top_z, top_z_high, rows])| json!({"tile": tile, "head": head, "n": *n as u64,
            "top1": top1 / n, "mrr": mrr / n, "z_mean": z / n, "top_z_mean": top_z / n,
            "top_z_ge_2_5": top_z_high / n, "rows_mean": rows / n}))
        .collect();
    let total = credit.values().fold([0.0; 7], |mut all, sums| {
        all.iter_mut().zip(sums).for_each(|(sum, value)| *sum += value);
        all
    });
    let share = |sum: f64| (total[0] > 0.0).then(|| sum / total[0]);
    (entries, [share(total[1]), share(total[2]), share(total[3])])
}

/// Adds S2 sums in normalised units: [|a - M o|^2, |a|^2, cosine(a, M o), a.(M o), |M o|^2] and the sample count.
pub(in crate::causal) fn observe_synthetic([error, energy, cosine, dot, ynorm]: [f64; 5], samples: u64) {
    with(|interval| {
        interval.s2_error += error;
        interval.s2_energy += energy;
        interval.s2_cosine += cosine;
        interval.s2_dot += dot;
        interval.s2_ynorm += ynorm;
        interval.s2_samples += samples;
    });
}

/// Adds one sampled position's far gain (bits: closed-gate loss minus real loss).
pub(in crate::causal) fn observe_gain(covered: bool, gain: f64) {
    with(|interval| {
        let slot = usize::from(!covered);
        interval.gain[slot] += gain;
        interval.gain_count[slot] += 1;
    });
}

/// The interval's report, resetting it.
pub(in crate::causal) fn report() -> Value {
    let i = INTERVAL.with(|interval| std::mem::take(&mut *interval.borrow_mut()));
    let mean = |sum: f64, count: u64| (count > 0).then(|| sum / count as f64);
    let positions: u64 = i.reasons.iter().sum();
    let (credit_entries, [credit_top1, credit_mrr, credit_z_mean]) = credit_report(&i.credit);
    json!({
        "credit_rank_by_tile_head": credit_entries,
        "credit_top1": credit_top1,
        "credit_mrr": credit_mrr,
        "credit_z_mean": credit_z_mean,
        "positions": positions,
        "coverage": mean(i.reasons[0] as f64, positions),
        "reasons": {"covered": i.reasons[0], "none": i.reasons[1], "near": i.reasons[2],
            "beyond_reach": i.reasons[3], "decoy_failed": i.reasons[4]},
        "pointer_next_equals_target": i.next_hits[0],
        "pointer_next_checked": i.next_total[0],
        "decoy_next_equals_target": i.next_hits[1],
        "decoy_next_checked": i.next_total[1],
        "pointed_deep_mass": mean(i.pointed_mass, i.pointed_visits),
        "pointed_effective_mass": mean(i.effective[0], i.effective_visits),
        "window_mass": mean(i.effective[1], i.effective_visits),
        "pointed_effective_mass_by_tile_head": (i.effective_tile_head.iter())
            .map(|((tile, head), [pointed, window, visits])| json!({"tile": tile, "head": head,
                "pointed": pointed / visits, "window": window / visits, "visits": *visits as u64}))
            .collect::<Vec<_>>(),
        "deep_effective_mass_by_tile_head": (i.deep_tile_head.iter())
            .map(|((tile, head), [deep, visits])| json!({"tile": tile, "head": head,
                "deep": deep / visits, "visits": *visits as u64}))
            .collect::<Vec<_>>(),
        "aux_loss": mean(i.aux_loss, i.aux_visits),
        "aux_weight_effective": mean(i.aux_weight, i.aux_weight_steps),
        "aux_over_main_key": mean(i.ratio[0], i.ratio_steps),
        "aux_over_main_query": mean(i.ratio[1], i.ratio_steps),
        "gate_gradient_pointed": i.gate_split[0],
        "gate_gradient_rest": i.gate_split[1],
        "synthetic_explained_variance": (i.s2_energy > 0.0).then(|| 1.0 - i.s2_error / i.s2_energy),
        "synthetic_explained_variance_rescaled":
            (i.s2_energy > 0.0 && i.s2_ynorm > 0.0).then(|| i.s2_dot * i.s2_dot / (i.s2_ynorm * i.s2_energy)),
        "synthetic_cosine": mean(i.s2_cosine, i.s2_samples),
        "synthetic_samples": i.s2_samples,
        "far_gain_covered": mean(i.gain[0], i.gain_count[0]),
        "far_gain_uncovered": mean(i.gain[1], i.gain_count[1]),
        "far_gain_samples": i.gain_count,
    })
}
