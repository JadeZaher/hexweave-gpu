//! Deep rows of a batch of consecutive positions (training wave, tile-major evaluation, one
//! completion position) and their pass-4 credit; see CONNECTED.md §Deep rows.

use super::{Cache, Gate, Source};
use anyhow::{ensure, Result};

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
    /// Each batch position's own target byte, recorded with its outputs in a `next` cache.
    targets: Option<Vec<u8>>,
    /// Per position and row, the target byte of the row's source (`next` caches only).
    row_bytes: Vec<Vec<u8>>,
    /// `deep_gate: open`: every deep row sits at gate 1 and the shared gate never trains.
    pub deep_open: bool,
    /// exp/farsignal: per position its pointer and reason, and its own byte (pointer caches).
    pub pointers: Option<super::super::connected_farsignal::matcher::Pointers>,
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
        if cache.oracle > 0 || cache.next {
            match targets {
                Some(targets) => {
                    ensure!(windows.len() == targets.len(), "oracle and next-byte rows need one target per position");
                    self.targets = Some(targets.to_vec());
                }
                // Generation: the byte arrives with the next position (`Cache::fill`).
                None => ensure!(self.keys.len() == 1, "oracle and next-byte rows generate one position per batch"),
            }
        }
        if cache.oracle > 0 {
            let n = usize::from(cache.oracle);
            self.codes = Some(match &self.targets {
                Some(targets) => (windows.iter().zip(targets))
                    .map(|(window, target)| super::oracle::code(seed, width, n, window, *target))
                    .collect(),
                None => windows.iter().map(|window| super::oracle::context_code(seed, width, n, window)).collect(),
            });
        }
        if let Some(pointing) = cache.pointer {
            let own: Vec<u8> = windows.iter().map(|w| w.last().copied().unwrap_or(0)).collect();
            let history = cache.follows(self.keys[0]).then_some(&cache.history);
            // `Source::Cached(back)` indexes the cache's depth deques by the history's position.
            ensure!(
                history.map_or(true, |h| h.len() == cache.len()),
                "pointer history ({}) and the deep cache ({}) disagree",
                history.map_or(0, |h| h.len()),
                cache.len()
            );
            let found = super::super::connected_farsignal::matcher::find(
                pointing,
                history,
                (&own, &self.starts, &self.keys),
                (seed, !cache.is_last()),
            );
            if let Some(targets) = targets {
                super::super::connected_farsignal::matcher::observe_next_bytes(pointing, history, (&own, targets), &found);
            }
            self.attach(cache, pointing, found, own)?;
        }
        // Guard: no row reads an unfilled newest position (generation reads offset 33 and beyond).
        let unread = |sources: &Vec<Source>| !sources.contains(&Source::Cached(0));
        ensure!(!cache.is_unfilled() || self.sources.iter().all(unread), "a deep row reads the unfilled newest position");
        Ok(self)
    }

    /// Appends each found pointer's row in `add` mode (after the fixed rows) and records them.
    fn attach(
        &mut self,
        cache: &Cache,
        pointing: super::super::connected_farsignal::matcher::Pointing,
        found: Vec<(Option<super::super::connected_farsignal::matcher::Pointer>, super::super::connected_farsignal::matcher::Reason)>,
        own: Vec<u8>,
    ) -> Result<()> {
        let fixed: Vec<usize> = self.sources.iter().map(Vec::len).collect();
        if pointing.add {
            for (index, (pointer, _)) in found.iter().enumerate() {
                if let Some(pointer) = pointer {
                    self.sources[index].push(pointer.source);
                    if cache.next {
                        self.row_bytes[index].push(cache_byte(cache, pointer.source)?);
                    }
                }
            }
        }
        self.pointers = Some(super::super::connected_farsignal::matcher::Pointers { found, own, fixed, add: pointing.add, open: pointing.open });
        Ok(())
    }

    /// Counts this training batch's pointer reasons (telemetry).
    pub fn observe_pointers(&self) {
        if let Some(pointers) = &self.pointers {
            let reasons = pointers.found.iter().map(|(_, reason)| *reason);
            super::super::connected_farsignal::telemetry::observe_reasons(reasons);
        }
    }

    /// Every deep row's rope distance at position `index` (empty without pointers: the table).
    pub fn distances(&self, index: usize) -> Vec<usize> {
        let Some(pointers) = &self.pointers else { return Vec::new() };
        let mut distances: Vec<usize> = (0..pointers.fixed[index]).map(|row| super::offset(self.far, row)).collect();
        if let (true, Some(pointer)) = (pointers.add, pointers.found[index].0) {
            distances.push(pointer.distance);
        }
        distances
    }

    /// The deep row the auxiliary loss targets at `index`: the pointer row (`add`), or the fixed
    /// row at the pointer's distance (`off`); None when the pointer has no row.
    pub fn aux_row(&self, index: usize) -> Option<usize> {
        let pointers = self.pointers.as_ref()?;
        let pointer = pointers.found[index].0?;
        if pointers.add {
            return Some(self.sources[index].len() - 1);
        }
        (0..pointers.fixed[index]).find(|row| super::offset(self.far, *row) == pointer.distance)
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
        let sources: Vec<Vec<Source>> = (0..keys.len())
            .map(|index| cache.sources((&keys, &starts, lengths), index))
            .collect();
        let row_bytes = (sources.iter())
            .map(|row| match cache.next {
                true => row.iter().map(|s| cache_byte(cache, *s)).collect(),
                false => Ok(Vec::new()),
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            keys,
            starts,
            sources,
            far: cache.far,
            codes: None,
            targets: None,
            row_bytes,
            deep_open: cache.deep_open,
            pointers: None,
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
    ) -> super::super::attention::DeepRows {
        let sources = &self.sources[index];
        let mut rows = Vec::with_capacity(sources.len() * gate.kind.len());
        for (row, source) in sources.iter().enumerate() {
            let output = Self::output(cache, batch, depth.saturating_sub(1), *source);
            match self.row_bytes[index].get(row) {
                Some(byte) => rows.extend(gate.row_with(output, *byte)),
                None => rows.extend(gate.row(output)),
            }
        }
        let (distances, pointed) = (self.distances(index), self.aux_row(index));
        let open_pointer = self.pointer_open(index);
        super::super::attention::DeepRows { rows, gate: self.effective_gate(gate), distances, pointed, open_pointer }
    }

    /// The mass gate the softmax uses: the constant 1 when `deep_gate` is open, else the learned one.
    pub fn effective_gate(&self, gate: &Gate) -> f32 {
        if self.deep_open { 1.0 } else { gate.gate }
    }

    /// Whether position `index` holds its pointer row at gate 1 (`pointer_gate: open`).
    pub fn pointer_open(&self, index: usize) -> bool {
        self.pointers.as_ref().is_some_and(|pointers| pointers.open) && self.aux_row(index).is_some()
    }

    /// Sum over position `index`'s rows of how many waves of `wave` positions ago each source
    /// was written (waves are aligned to multiples of `wave`).
    pub fn age_sum(&self, index: usize, wave: u32) -> u64 {
        let (key, wave) = (self.keys[index], u64::from(wave.max(1)));
        let distances = self.distances(index);
        (0..self.sources[index].len())
            .map(|row| distances.get(row).copied().unwrap_or_else(|| super::offset(self.far, row)))
            .map(|distance| key / wave - (key - distance as u64) / wave)
            .sum()
    }

    /// Pushes every position's outputs (path depths below the last) in batch order.
    pub fn push(&self, cache: &mut Cache, outputs: &[Vec<&[f32]>]) -> Result<()> {
        let positions = self.keys.iter().zip(&self.starts).zip(outputs);
        for (index, ((key, start), outputs)) in positions.enumerate() {
            let byte = self.targets.as_ref().map(|targets| targets[index]);
            match &self.codes {
                Some(codes) => {
                    cache.push_next(*key, *start, std::iter::once(&codes[index][..]), byte)?
                }
                None => cache.push_next(*key, *start, outputs.iter().copied(), byte)?,
            }
            if let Some(pointers) = &self.pointers {
                cache.push_own(pointers.own[index]);
            }
        }
        Ok(())
    }
}

/// One tile's deep-row credit over a wave: the gate and type gradient sums and the adjoints
/// owed to earlier same-wave positions.
pub(in crate::causal) struct Credit {
    /// `dL/dgate` then `dL/dtype`, summed over the wave positions.
    pub gradient: Vec<f64>,
    pub pending: Pending,
    /// exp/farsignal S2: `(position, cached source, row adjoint)` of every cached row (None: off).
    pub samples: Option<Vec<(usize, Source, Vec<f32>)>>,
}

impl Credit {
    pub fn new(width: usize) -> Self {
        Self::for_source(width, false)
    }

    /// Credit for a tile whose gate holds the byte table when `next` (`final_next`).
    pub fn for_source(width: usize, next: bool) -> Self {
        Self {
            gradient: vec![0.0; width + 1 + if next { 256 * width } else { 0 }],
            pending: Vec::new(),
            samples: None,
        }
    }

    /// This credit also keeps the cached rows' adjoints for the far-adjoint predictor.
    pub fn collecting(mut self, on: bool) -> Self {
        self.samples = on.then(Vec::new);
        self
    }

    /// Adds position `index`'s deep-row adjoints `adjoint` (newest first) at path `depth` and its
    /// mass-gate gradient. A row is `r = o + t`, so `dL/dt = a` and `dL/do = a`, owed to a
    /// same-wave source when `upstream` credit is on (cached rows are detached). At g = 0 every
    /// row adjoint is exactly 0 and nothing is queued, unless a pointer row is held open.
    #[allow(clippy::too_many_arguments)]
    pub fn add(
        &mut self,
        batch: &Batch,
        (index, gate): (usize, &Gate),
        adjoint: &[f32],
        gate_gradient: f64,
        upstream: bool,
    ) {
        // A pinned gate gets no gradient, so its Adam step moves nothing.
        if !batch.deep_open {
            self.gradient[0] += gate_gradient;
        }
        if batch.effective_gate(gate) == 0.0 && !batch.pointer_open(index) {
            return;
        }
        let width = gate.kind.len();
        let rows = batch.sources[index].iter().zip(adjoint.chunks_exact(width));
        for (at, (source, row)) in rows.enumerate() {
            for (sum, a) in self.gradient[1..=width].iter_mut().zip(row) {
                *sum += f64::from(*a);
            }
            // The byte table's gradient: `dL/dE[byte] = a` for the row that added it.
            if self.gradient.len() > width + 1 {
                let start = 1 + width + usize::from(batch.row_bytes[index][at]) * width;
                for (sum, a) in self.gradient[start..start + width].iter_mut().zip(row) {
                    *sum += f64::from(*a);
                }
            }
            if let (Source::Batch(position), true) = (source, upstream) {
                self.pending.push((*position, row.to_vec()));
            }
            if let (Source::Cached(_), Some(samples)) = (source, self.samples.as_mut()) {
                samples.push((index, *source, row.to_vec()));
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
pub(in crate::causal) fn train(
    tile: &mut super::super::tile::Tile,
    gradient: &[f64],
    rate: f64,
    betas: super::super::connected_adam::Betas,
) {
    let width = tile.geometry.width;
    let table = gradient.len() > width + 1;
    let gate = tile.deep.get_or_insert_with(|| {
        Box::new(if table { Gate::with_table(width) } else { Gate::new(width) })
    });
    gate.step(gradient, rate, betas);
    super::observe_tile(tile.id, gate.gate);
}

/// The target byte of a cached source (0 for a same-wave source, which `final_next` never has).
fn cache_byte(cache: &Cache, source: Source) -> Result<u8> {
    match source {
        Source::Cached(back) => cache.byte(back),
        Source::Batch(_) => Ok(0),
    }
}
