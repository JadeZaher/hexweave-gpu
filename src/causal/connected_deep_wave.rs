//! Deep rows of a batch of consecutive positions (training wave, tile-major evaluation, one
//! completion position) and their pass-4 credit; see CONNECTED.md §Deep rows.

use super::{Cache, Gate, Source};
use anyhow::{ensure, Context, Result};

/// Same-wave adjoints owed to earlier positions' upstream: `(position, adjoint)` in the order
/// they were produced (reading position ascending, then row newest first).
pub(in crate::causal) type Pending = Vec<(usize, Vec<f32>)>;

/// One batch's keys, stream-start flags and every position's row sources.
pub(in crate::causal) struct Batch {
    pub keys: Vec<u64>,
    pub starts: Vec<bool>,
    pub sources: Vec<Vec<Source>>,
    /// Rows sit at the far offsets (their ages read the offset table).
    far: bool,
    /// Oracle code of each position (replaces its tile outputs when the cache holds oracle rows).
    codes: Option<Vec<Vec<f32>>>,
}

impl Batch {
    /// For an oracle cache, the code of each position from `(window bytes, target)`; otherwise
    /// the batch unchanged. `seed` and `width` are the run's.
    pub fn coded(
        mut self,
        cache: &Cache,
        (seed, width): (u64, usize),
        (windows, targets): (&[&[u8]], Option<&[u8]>),
    ) -> Result<Self> {
        if cache.oracle > 0 {
            let targets = targets.context("oracle deep rows need each position's target (generation is refused)")?;
            ensure!(windows.len() == targets.len(), "oracle rows need one target per position");
            let n = usize::from(cache.oracle);
            let code = |(window, target): (&&[u8], &u8)| super::oracle::code(seed, width, n, window, *target);
            self.codes = Some(windows.iter().zip(targets).map(code).collect());
        }
        Ok(self)
    }

    /// `windowed` for near rows, which ignore window lengths.
    pub fn new(cache: &Cache, keys: Vec<u64>, starts: Vec<bool>) -> Result<Self> {
        let lengths = vec![usize::MAX; keys.len()];
        Self::windowed(cache, keys, starts, &lengths)
    }

    /// The sources of every position of a batch of consecutive `keys`, each with a window of
    /// `lengths` bytes.
    pub fn windowed(
        cache: &Cache,
        keys: Vec<u64>,
        starts: Vec<bool>,
        lengths: &[usize],
    ) -> Result<Self> {
        // A position's final state does not exist while its wave runs, so a final-source batch
        // must end before the first far offset (admission bounds `anchor_batch` the same way).
        ensure!(
            !cache.last || keys.len() <= super::FINAL_MAX_BATCH,
            "final-state deep rows need batches of at most {} positions",
            super::FINAL_MAX_BATCH
        );
        ensure!(
            !keys.is_empty()
                && keys.len() == starts.len()
                && keys.len() == lengths.len()
                && keys
                    .windows(2)
                    .all(|pair| pair[0].checked_add(1) == Some(pair[1])),
            "deep rows need a batch of consecutive positions"
        );
        let sources = (0..keys.len())
            .map(|index| cache.sources((&keys, &starts, lengths), index))
            .collect();
        Ok(Self {
            keys,
            starts,
            sources,
            far: cache.far,
            codes: None,
        })
    }

    /// The raw (ungated) output a source holds at path depth `previous`.
    pub fn output<'a>(
        cache: &'a Cache,
        batch: &[&'a [f32]],
        previous: usize,
        source: Source,
    ) -> &'a [f32] {
        match source {
            Source::Batch(position) => batch[position],
            Source::Cached(back) => cache.output(previous, back),
        }
    }

    /// Position `index`'s deep rows for the tile at path depth `depth` >= 1, newest first;
    /// `batch` holds every batch position's output at depth `depth - 1`.
    pub fn rows(
        &self,
        cache: &Cache,
        batch: &[&[f32]],
        (index, depth): (usize, usize),
        gate: &Gate,
    ) -> (Vec<f32>, f32) {
        let sources = &self.sources[index];
        let mut rows = Vec::with_capacity(sources.len() * gate.kind.len());
        for source in sources {
            rows.extend(gate.row(Self::output(cache, batch, depth.saturating_sub(1), *source)));
        }
        (rows, gate.gate)
    }

    /// Sum over position `index`'s rows of how many waves of `wave` positions ago each source
    /// was written (waves are aligned to multiples of `wave`).
    pub fn age_sum(&self, index: usize, wave: u32) -> u64 {
        let (key, wave) = (self.keys[index], u64::from(wave.max(1)));
        (0..self.sources[index].len())
            .map(|row| key / wave - (key - super::offset(self.far, row) as u64) / wave)
            .sum()
    }

    /// Pushes every position's outputs (path depths below the last) in batch order.
    pub fn push(&self, cache: &mut Cache, outputs: &[Vec<&[f32]>]) {
        let positions = self.keys.iter().zip(&self.starts).zip(outputs);
        for (index, ((key, start), outputs)) in positions.enumerate() {
            match &self.codes {
                Some(codes) => cache.push(*key, *start, std::iter::once(&codes[index][..])),
                None => cache.push(*key, *start, outputs.iter().copied()),
            }
        }
    }
}

/// One tile's deep-row credit over a wave: the gate and type gradient sums and the adjoints
/// owed to earlier same-wave positions.
pub(in crate::causal) struct Credit {
    /// `dL/dgate` then `dL/dtype`, summed over the wave positions.
    pub gradient: Vec<f64>,
    pub pending: Pending,
}

impl Credit {
    pub fn new(width: usize) -> Self {
        Self {
            gradient: vec![0.0; width + 1],
            pending: Vec::new(),
        }
    }

    /// Adds position `index`'s deep-row adjoints `adjoint` (newest first) at path `depth` and its
    /// mass-gate gradient. A row is `r = o + t`, so `dL/dt = a` and `dL/do = a`, owed to a
    /// same-wave source when `upstream` credit is on (cached rows are detached). At g = 0 every
    /// row adjoint is exactly 0 and nothing is queued.
    #[allow(clippy::too_many_arguments)]
    pub fn add(
        &mut self,
        batch: &Batch,
        (index, gate): (usize, &Gate),
        adjoint: &[f32],
        gate_gradient: f64,
        upstream: bool,
    ) {
        self.gradient[0] += gate_gradient;
        if gate.gate == 0.0 {
            return;
        }
        let width = gate.kind.len();
        for (source, row) in batch.sources[index].iter().zip(adjoint.chunks_exact(width)) {
            for (sum, a) in self.gradient[1..].iter_mut().zip(row) {
                *sum += f64::from(*a);
            }
            if let (Source::Batch(position), true) = (source, upstream) {
                self.pending.push((*position, row.to_vec()));
            }
        }
    }

    /// Adds the owed adjoints into each earlier position's upstream in production order (so the
    /// sum is deterministic) and returns the gate and type gradient's mean over the positions.
    pub fn settle<T>(
        self,
        adjoints: &mut [T],
        upstream: impl Fn(&mut T) -> &mut Vec<f32>,
    ) -> Result<Vec<f64>> {
        for (position, owed) in &self.pending {
            super::super::norm::add(upstream(&mut adjoints[*position]), owed)?;
        }
        let scale = 1.0 / adjoints.len().max(1) as f64;
        Ok(self.gradient.iter().map(|g| g * scale).collect())
    }
}

/// The tile's gate and type step at the tile step's `rate`, inside its lease after the step; a
/// tile's gate is created at 0 on its first deep step.
pub(in crate::causal) fn train(tile: &mut super::super::tile::Tile, gradient: &[f64], rate: f64) {
    let width = tile.geometry.width;
    let gate = tile.deep.get_or_insert_with(|| Box::new(Gate::new(width)));
    gate.step(gradient, rate);
    super::observe_tile(tile.id, gate.gate);
}
