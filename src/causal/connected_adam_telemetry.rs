//! Interval telemetry of how well Adam's first moment forecasts the wave gradient; process-
//! lifetime, never state. See `src/causal/AGENTS.md` §Adam forecast telemetry.

use serde_json::{json, Value};
use std::sync::Mutex;

/// Count-sketch width: a fixed random projection of a tile's gradient to this many dimensions.
const BUCKETS: usize = 256;

/// Dot products of one tile's first moment `m` (before the update) and wave gradient `g`.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Forecast {
    /// Adam step count after this update (the bias-correction clock); 0 when unset.
    pub step: u64,
    pub dot: f64,
    pub moment_sq: f64,
    pub gradient_sq: f64,
}

impl Forecast {
    /// Adds one region's `m.g`, `m.m` and `g.g`; `moments` holds interleaved `[m, v]` pairs.
    /// Four independent f64 lanes per sum, so the pass is not one long add chain.
    pub fn add(&mut self, moments: &[f32], gradient: &[f32]) {
        let mut lanes = [[0.0f64; 4]; 3];
        let mut blocks = moments.chunks_exact(8).zip(gradient.chunks_exact(4));
        for (pairs, g) in &mut blocks {
            for k in 0..4 {
                let (m, g) = (f64::from(pairs[2 * k]), f64::from(g[k]));
                lanes[0][k] += m * g;
                lanes[1][k] += m * m;
                lanes[2][k] += g * g;
            }
        }
        let tail = gradient.len() - gradient.len() % 4;
        for (pair, g) in moments[2 * tail..].chunks_exact(2).zip(&gradient[tail..]) {
            let (m, g) = (f64::from(pair[0]), f64::from(*g));
            lanes[0][0] += m * g;
            lanes[1][0] += m * m;
            lanes[2][0] += g * g;
        }
        let total = |lane: &[f64; 4]| lane.iter().sum::<f64>();
        self.dot += total(&lanes[0]);
        self.moment_sq += total(&lanes[1]);
        self.gradient_sq += total(&lanes[2]);
    }

    /// Cosine of the forecast and the gradient; `None` before the moment has any mass.
    pub fn cosine(&self) -> Option<f64> {
        let scale = (self.moment_sq * self.gradient_sq).sqrt();
        (scale > 0.0).then(|| self.dot / scale)
    }

    /// `|m'|^2 / |g|^2` for the moment after the update, `m' = b1 m + (1 - b1) g`, expanded as
    /// `(b1^2 |m|^2 + 2 b1 (1 - b1) m.g + (1 - b1)^2 |g|^2) / |g|^2`. Per coefficient this is
    /// mean(m'^2) / mean(g^2): 1 once `m'` has converged to identical gradients, and
    /// (1 - b1) / (1 + b1) for independent zero-mean noise of equal variance.
    ///
    /// Raw `m` starts at 0 and is biased low for about 1/(1-b1) steps, and its noise floor moves
    /// with `b1`, so compare arms with `signal_over_floor` instead.
    pub fn signal_fraction(&self, beta1: f64) -> Option<f64> {
        let keep = beta1;
        let gain = super::connected_adam::Betas::complement(beta1);
        let moved = keep * keep * self.moment_sq
            + 2.0 * keep * gain * self.dot
            + gain * gain * self.gradient_sq;
        (self.moment_sq > 0.0 && self.gradient_sq > 0.0).then(|| moved / self.gradient_sq)
    }
}

impl Forecast {
    /// `step_signal_over_floor`: `signal_fraction` of the bias-corrected moment
    /// `m' / (1 - b1^t)` divided by the noise floor `(1 - b1) / (1 + b1)`. About 1 when the
    /// gradients are independent zero-mean noise (once past the transient), up to
    /// `(1 + b1) / (1 - b1)` when they are identical; comparable across `adam_beta1` arms.
    pub fn signal_over_floor(&self, beta1: f64) -> Option<f64> {
        let correction = 1.0 - beta1.powi(self.step.min(1_048_576) as i32);
        let floor = super::connected_adam::Betas::complement(beta1) / (1.0 + beta1);
        let raw = self.signal_fraction(beta1)?;
        (self.step > 0 && correction > 0.0).then(|| raw / (correction * correction) / floor)
    }
}

/// Count sketch (Charikar et al. 2002; https://doi.org/10.1007/3-540-45465-9_59) of a tile's
/// gradient: each coordinate adds `+-g` to one hashed bucket, so sketch inner products are
/// unbiased estimates of the gradient's (noise about `1/sqrt(256)` of the norms' product).
#[derive(Clone, Debug)]
pub(super) struct Sketch(Box<[f32; BUCKETS]>);

impl Sketch {
    pub fn new() -> Self {
        Self(Box::new([0.0; BUCKETS]))
    }

    /// Adds `gradient`, whose coordinates are keyed by `(region, index)` so regions do not collide.
    pub fn add(&mut self, region: usize, gradient: &[f32]) {
        let base = (region as u64) << 40;
        for (index, g) in gradient.iter().enumerate() {
            let mut h = (base + index as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
            h ^= h >> 29;
            h = h.wrapping_mul(0xbf58_476d_1ce4_e5b9);
            let sign = if (h >> 55) & 1 == 0 { 1.0 } else { -1.0 };
            self.0[(h >> 56) as usize] += sign * g;
        }
    }

    fn cosine(&self, other: &Self) -> Option<f64> {
        let dot = |a: &Self, b: &Self| {
            a.0.iter()
                .zip(b.0.iter())
                .map(|(x, y)| f64::from(*x) * f64::from(*y))
                .sum::<f64>()
        };
        let scale = (dot(self, self) * dot(other, other)).sqrt();
        (scale > 0.0).then(|| dot(self, other) / scale)
    }
}

/// Sums since the last report, plus each tile's previous-wave sketch.
#[derive(Default)]
pub(super) struct Interval {
    forecast: (f64, u64),
    lag: (f64, u64),
    signal: (f64, u64),
    over_floor: (f64, u64),
    sketches: Vec<Option<Sketch>>,
    /// Each tile's latest Adam step count; persists across reports.
    steps: Vec<Option<u64>>,
}

impl Interval {
    /// Records one tile step: its forecast statistics and gradient sketch.
    pub fn record(&mut self, tile: usize, forecast: &Forecast, sketch: Sketch, beta1: f64) {
        let mut add = |sum: &mut (f64, u64), value: Option<f64>| {
            if let Some(value) = value.filter(|v| v.is_finite()) {
                *sum = (sum.0 + value, sum.1 + 1);
            }
        };
        add(&mut self.forecast, forecast.cosine());
        add(&mut self.signal, forecast.signal_fraction(beta1));
        add(&mut self.over_floor, forecast.signal_over_floor(beta1));
        if self.sketches.len() <= tile {
            self.sketches.resize(tile + 1, None);
            self.steps.resize(tile + 1, None);
        }
        self.steps[tile] = Some(forecast.step);
        let before = self.sketches[tile].replace(sketch);
        let now = self.sketches[tile].as_ref();
        add(&mut self.lag, before.zip(now).and_then(|(a, b)| a.cosine(b)));
    }

    /// Min, mean and max Adam step count over the tiles stepped so far in this process.
    pub fn step_clock(&self) -> Option<(u64, f64, u64)> {
        let steps: Vec<u64> = self.steps.iter().flatten().copied().collect();
        let (min, max) = (steps.iter().min()?, steps.iter().max()?);
        Some((*min, steps.iter().sum::<u64>() as f64 / steps.len() as f64, *max))
    }

    /// Interval means `(forecast_cosine, gradient_lag1_cosine, step_signal_fraction,
    /// step_signal_over_floor)`; resets the sums but keeps the sketches and step counts.
    pub fn take(&mut self) -> [Option<f64>; 4] {
        let mean = |sum: &mut (f64, u64)| {
            let mean = (sum.1 > 0).then(|| sum.0 / sum.1 as f64);
            *sum = (0.0, 0);
            mean
        };
        [
            mean(&mut self.forecast),
            mean(&mut self.lag),
            mean(&mut self.signal),
            mean(&mut self.over_floor),
        ]
    }
}

static INTERVAL: Mutex<Option<Interval>> = Mutex::new(None);

/// Records one tile step into the process interval.
pub(super) fn record_tile(tile: usize, forecast: &Forecast, sketch: Sketch, beta1: f64) {
    if let Ok(mut interval) = INTERVAL.lock() {
        interval
            .get_or_insert_with(Interval::default)
            .record(tile, forecast, sketch, beta1);
    }
}

/// Adds the interval's four means (null when unobserved) and the tile step clock to a log line,
/// then resets the means.
pub(super) fn add_log(value: &mut Value) {
    let (means, clock) = INTERVAL
        .lock()
        .ok()
        .and_then(|mut interval| {
            let interval = interval.as_mut()?;
            Some((interval.take(), interval.step_clock()))
        })
        .unwrap_or(([None; 4], None));
    let [forecast, lag, signal, over_floor] = means;
    value["step_signal_over_floor"] = json!(over_floor);
    value["tile_steps_min"] = json!(clock.map(|c| c.0));
    value["tile_steps_mean"] = json!(clock.map(|c| c.1));
    value["tile_steps_max"] = json!(clock.map(|c| c.2));
    value["forecast_cosine"] = json!(forecast);
    value["gradient_lag1_cosine"] = json!(lag);
    value["step_signal_fraction"] = json!(signal);
}

#[cfg(test)]
mod contracts {
    use super::super::connected_adam::{propose, Betas};
    use super::*;
    use crate::causal::tuning::Latent;

    /// Deterministic zero-mean noise in [-1, 1) (xorshift64).
    fn noise(seed: u64, length: usize) -> Vec<f32> {
        let mut state = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
        (0..length)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 40) as f32 / (1u64 << 23) as f32 - 1.0
            })
            .collect()
    }

    /// Runs Adam on one tile over `gradient(step)`, returning the interval means the telemetry
    /// reports: forecast cosine, lag-1 cosine, signal fraction, signal over floor.
    fn run(gradient: impl Fn(usize) -> Vec<f32>, steps: usize) -> [Option<f64>; 4] {
        let betas = Betas::new(0.5, 0.999, false);
        let mut latent = Latent {
            weights: vec![0.0; 64],
            moments: vec![0.0; 128],
            step: 0,
        };
        let mut interval = Interval::default();
        for step in 0..steps {
            let gradient = gradient(step);
            let (mut forecast, mut sketch) = (Forecast::default(), Sketch::new());
            forecast.step = latent.step + 1;
            forecast.add(&latent.moments, &gradient);
            sketch.add(0, &gradient);
            propose(&mut latent, &gradient, 0.01, betas).unwrap();
            interval.record(0, &forecast, sketch, betas.first);
        }
        interval.take()
    }

    #[test]
    fn identical_gradients_forecast_perfectly_and_alternating_ones_anti_forecast() {
        let base: Vec<f32> = (0..64).map(|i| (i as f32 * 0.37).sin() + 0.1).collect();
        let scaled = |sign: f32| base.iter().map(|g| g * sign).collect::<Vec<_>>();
        let [forecast, lag, signal, _] = run(|_| scaled(1.0), 30);
        assert!((forecast.unwrap() - 1.0).abs() < 1e-9);
        assert!((lag.unwrap() - 1.0).abs() < 1e-9);
        assert!(signal.unwrap() > 0.9, "{signal:?}");
        let [forecast, lag, ..] = run(|step| scaled(if step % 2 == 0 { 1.0 } else { -1.0 }), 30);
        assert!(forecast.unwrap() < -0.99 && lag.unwrap() < -0.99, "{forecast:?} {lag:?}");
    }

    #[test]
    fn signal_over_floor_is_about_one_on_zero_mean_noise() {
        let [forecast, _, _, over_floor] = run(|step| noise(step as u64 + 1, 64), 400);
        assert!(forecast.unwrap().abs() < 0.1, "{forecast:?}");
        assert!((0.8..1.25).contains(&over_floor.unwrap()), "{over_floor:?}");
    }
}
