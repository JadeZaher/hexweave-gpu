//! Byte corpus for next-byte pretraining: the pinned train file is read by window from disk; see AGENTS.md §core.

use super::cursor::{AnchorTarget, Cursor};
use super::data::DataIdentity;
use super::core_mined::Weights;
use super::data_contracts::{Split, TargetKind};
use super::execution::TrainingSource;
use super::replay::SPAN_WARMUP;
use super::storage_paths::digest;
use anyhow::{ensure, Context, Result};
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

/// Virtual first byte of every stream, so each prefix is non-empty.
pub(super) const START: u8 = 0x02;
/// Story terminator written by `scripts/prepare_corpus.py`.
pub(super) const END: u8 = 0x03;
const HELDOUT_CAP: u64 = 64 << 20;
/// Bytes scored per frozen-weight span; see AGENTS.md §core.
pub(super) const SPAN_BYTES: usize = 128;
/// Scored anchors in the train-ahead probes; see AGENTS.md §core.
pub(super) const AHEAD_ANCHORS: u64 = 512;

#[derive(Deserialize)]
struct Entry {
    bytes: u64,
    sha256: String,
}

#[derive(Deserialize)]
struct Manifest {
    schema: u32,
    kind: String,
    files: BTreeMap<String, Entry>,
}

/// Pinned train stream (read by window), and in-memory held-out bytes.
pub(super) struct Corpus {
    train: File,
    length: u64,
    /// Occurrences of each byte value in the train file, counted in its digest pass.
    counts: [u64; 256],
    pub heldout: Vec<u8>,
    /// The manifest's held-out entry until `open` verifies the file; never read by `open_train`.
    heldout_entry: Option<Entry>,
    pub window: usize,
    identity: DataIdentity,
    /// Loss weights of mined positions (`core_mined`); None weighs every anchor 1.0.
    mined: Option<Weights>,
}

/// Feed `reader` to `visit` in 1 MiB chunks until it ends; returns the byte total.
fn stream(mut reader: impl Read, mut visit: impl FnMut(&[u8])) -> Result<u64> {
    let mut buffer = vec![0; 1 << 20];
    let mut total = 0;
    loop {
        let read = reader.read(&mut buffer)?;
        if read == 0 {
            return Ok(total);
        }
        visit(&buffer[..read]);
        total += read as u64;
    }
}

/// SHA-256 and per-value byte counts of a whole file, from one pass in 1 MiB chunks.
fn file_digest(file: &mut File) -> Result<(String, [u64; 256])> {
    let mut hasher = Sha256::new();
    let mut counts = [0; 256];
    stream(file, |chunk| {
        hasher.update(chunk);
        for &byte in chunk {
            counts[usize::from(byte)] += 1;
        }
    })?;
    Ok((format!("{:x}", hasher.finalize()), counts))
}

/// The model's view for predicting `text[t]`: the last `window` bytes of `[START] + text[..t]`.
pub(super) fn window_before(text: &[u8], t: usize, window: usize) -> Vec<u8> {
    match (t + 1).saturating_sub(window) {
        0 => [&[START][..], &text[..t]].concat(),
        first => text[first - 1..t].to_vec(),
    }
}

/// Train bytes `[start, end)`, read directly from an open file handle.
fn read_at(file: &File, start: u64, end: u64) -> Result<Vec<u8>> {
    let mut bytes = vec![0; usize::try_from(end - start)?];
    let mut handle = file;
    handle.seek(SeekFrom::Start(start))?;
    handle.read_exact(&mut bytes)?;
    Ok(bytes)
}

impl Corpus {
    /// The corpus with its held-out bytes loaded and verified.
    pub fn open(root: &Path, manifest_sha256: &str, window: usize) -> Result<Self> {
        let mut corpus = Self::open_train(root, manifest_sha256, window)?;
        let entry = corpus.heldout_entry.take().context("held-out entry")?;
        ensure!(
            entry.bytes <= HELDOUT_CAP,
            "held-out file too large to hold in memory"
        );
        let heldout = std::fs::read(root.join("heldout.txt"))?;
        ensure!(
            heldout.len() as u64 == entry.bytes && digest(&heldout) == entry.sha256,
            "corpus held-out file does not match its manifest"
        );
        ensure!(!heldout.is_empty(), "empty corpus file");
        corpus.heldout = heldout;
        Ok(corpus)
    }

    /// The corpus with the train file verified and `heldout` left empty: the held-out file is never opened.
    pub fn open_train(root: &Path, manifest_sha256: &str, window: usize) -> Result<Self> {
        let raw = std::fs::read(root.join("manifest.json"))?;
        ensure!(
            digest(&raw) == manifest_sha256,
            "corpus manifest hash mismatch"
        );
        let manifest: Manifest = serde_json::from_slice(&raw)?;
        ensure!(
            manifest.schema == 1 && manifest.kind == "byte-corpus",
            "not a byte-corpus manifest"
        );
        let entry = |name: &str| {
            manifest
                .files
                .get(name)
                .with_context(|| format!("manifest lacks {name}"))
        };
        let (train_entry, heldout_entry) = (entry("train.txt")?, entry("heldout.txt")?);
        let mut train = File::open(root.join("train.txt"))?;
        ensure!(
            train.metadata()?.len() == train_entry.bytes,
            "corpus train file does not match its manifest"
        );
        // The pass that verifies the pinned bytes also counts them: no second read, no gap.
        let (sha256, counts) = file_digest(&mut train)?;
        ensure!(
            sha256 == train_entry.sha256,
            "corpus train file does not match its manifest"
        );
        ensure!(train_entry.bytes > 0, "empty corpus file");
        ensure!(
            (32..=16383).contains(&window),
            "corpus window must be in 32..=16383"
        );
        let identity = DataIdentity {
            schema: "byte-corpus-v1".into(),
            manifest_sha256: manifest_sha256.into(),
            artifact_sha256: train_entry.sha256.clone(),
            source_pin_manifest_sha256: heldout_entry.sha256.clone(),
            dataset_version: format!("window-{window}"),
            source_as_of: "unknown".into(),
            split: Split::Train,
            rows: 1,
            completion_targets_per_epoch: train_entry.bytes,
        };
        Ok(Self {
            train,
            length: train_entry.bytes,
            counts,
            heldout: Vec::new(),
            heldout_entry: Some(Entry {
                bytes: heldout_entry.bytes,
                sha256: heldout_entry.sha256.clone(),
            }),
            window,
            identity,
            mined: None,
        })
    }

    /// This corpus with the mined positions' loss weights (`core_mined`).
    pub fn with_mined(mut self, mined: Weights) -> Self {
        self.mined = Some(mined);
        self
    }

    /// SHA-256 of the verified train file.
    pub fn train_sha256(&self) -> &str {
        &self.identity.artifact_sha256
    }

    /// Cursor at target n: train byte n mod length, epochs counted by wraps.
    pub fn cursor(&self, n: u64) -> Result<Cursor> {
        Ok(Cursor {
            schema: 2,
            data: self.identity.clone(),
            row_index: 0,
            example_id: "corpus".into(),
            completion_offset: usize::try_from(n % self.length)?,
            epoch: n / self.length,
            supervised_targets: n,
            answer_targets: n,
            citation_targets: 0,
            format_targets: 0,
        })
    }

    /// Train stream length in bytes.
    pub fn length(&self) -> u64 {
        self.length
    }

    /// Train bytes `[start, end)`.
    pub(super) fn read(&self, start: u64, end: u64) -> Result<Vec<u8>> {
        read_at(&self.train, start, end)
    }

    /// `len` (<= length) train bytes from `start`, wrapping once at the file end like consecutive train targets do; see AGENTS.md §core.
    fn wrapped(&self, start: u64, len: u64) -> Result<Vec<u8>> {
        ensure!(
            start < self.length && len <= self.length,
            "ahead span exceeds corpus length"
        );
        let end = start + len;
        if end <= self.length {
            self.read(start, end)
        } else {
            Ok([
                self.read(start, self.length)?,
                self.read(0, end - self.length)?,
            ]
            .concat())
        }
    }

    /// The train-ahead probe span and its scored count, starting at the cursor's current position; see AGENTS.md §core.
    pub fn ahead_span(&self, start: u64, window: usize) -> Result<(Vec<u8>, usize)> {
        let scored = usize::try_from(AHEAD_ANCHORS.min(self.length))?;
        let left = start.saturating_sub(SPAN_WARMUP as u64 + window as u64);
        let before = self.read(left, start)?;
        let scored_bytes = self.wrapped(start, scored as u64)?;
        Ok(([before, scored_bytes].concat(), scored))
    }

    /// Whether the train file is shorter than `AHEAD_ANCHORS`, so the train-ahead probes null.
    pub fn is_short(&self) -> bool {
        self.length < AHEAD_ANCHORS
    }

    /// Occurrences of each byte value in the verified train file (the bytes cursors read).
    pub fn byte_counts(&self) -> &[u64; 256] {
        &self.counts
    }

    /// Read a fixed retention span only after all its targets have been observed.
    pub fn retention_span(
        &self,
        start: u64,
        scored: usize,
        observed_targets: u64,
    ) -> Result<Option<(Vec<u8>, usize)>> {
        ensure!(
            (1..=SPAN_BYTES).contains(&scored),
            "invalid retention span length"
        );
        let end = start
            .checked_add(scored as u64)
            .context("retention offset overflow")?;
        if end > observed_targets.min(self.length) {
            return Ok(None);
        }
        let left = start.saturating_sub(self.window as u64 + SPAN_WARMUP as u64);
        Ok(Some((
            self.read(left, end)?,
            usize::try_from(start - left)?,
        )))
    }
}

impl TrainingSource for Corpus {
    fn validate(&self, cursor: &Cursor) -> Result<()> {
        ensure!(
            *cursor == self.cursor(cursor.supervised_targets)?,
            "corpus cursor/order mismatch"
        );
        Ok(())
    }

    fn pending_prefix(&self, cursor: &Cursor) -> Result<Vec<u8>> {
        self.validate(cursor)?;
        let t = cursor.completion_offset as u64;
        match (t + 1).saturating_sub(self.window as u64) {
            0 => Ok([vec![START], self.read(0, t)?].concat()),
            first => self.read(first - 1, t),
        }
    }

    fn anchor_target(&self, cursor: &Cursor) -> Result<AnchorTarget> {
        self.validate(cursor)?;
        let t = cursor.completion_offset as u64;
        Ok(AnchorTarget {
            byte: self.read(t, t + 1)?[0],
            kind: TargetKind::Answer,
        })
    }

    fn is_mined(&self, cursor: &Cursor) -> bool {
        self.mined
            .as_ref()
            .is_some_and(|mined| mined.is_mined(cursor.completion_offset as u64))
    }

    fn anchor_weight(&self, cursor: &Cursor) -> f32 {
        self.mined
            .as_ref()
            .map_or(1.0, |mined| mined.weight_at(cursor.completion_offset as u64))
    }

    fn advance_anchor(&self, cursor: &mut Cursor) -> Result<()> {
        self.validate(cursor)?;
        *cursor = self.cursor(cursor.supervised_targets + 1)?;
        Ok(())
    }

    /// A train-file cursor only: replay never addresses held-out bytes.
    fn replay_cursor(&self, supervised_targets: u64) -> Result<Cursor> {
        self.cursor(supervised_targets)
    }
}
