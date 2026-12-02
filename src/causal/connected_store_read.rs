//! Bounded verification of one connected tile bundle; see AGENTS.md.

use super::connected_store::TileMeta;
use super::connected_store_codec::{
    cap, latent_length, packed_length, DEEP_MAGIC, MAGIC, TRACE_MAGIC,
};
use super::connected_wait_clock as wait;
use super::geometry::{Geometry, Topology, MATRIX_COUNT};
use super::state_codec::decode_tile;
use super::tile::Tile;
use super::tuning::{Latent, Latents};
use anyhow::{ensure, Result};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::Read;
use std::path::Path;
use std::time::Instant;

struct Reader<R> {
    file: R,
    /// None when the caller vouches for the bytes (a working blob this process wrote).
    hash: Option<Sha256>,
    remaining: u64,
}

pub(super) struct Bundle {
    pub tile: Tile,
    pub latents: Latents,
    pub last_direction: Vec<i8>,
    pub bytes: u64,
}

impl<R: Read> Reader<R> {
    fn bytes(&mut self, bytes: &mut [u8]) -> Result<()> {
        ensure!(
            bytes.len() as u64 <= self.remaining,
            "truncated connected tile"
        );
        self.file.read_exact(bytes)?;
        if let Some(hash) = self.hash.as_mut() {
            let started = Instant::now();
            hash.update(&*bytes);
            wait::lap(wait::HASH, started);
        }
        self.remaining -= bytes.len() as u64;
        Ok(())
    }

    fn number(&mut self) -> Result<u64> {
        let mut bytes = [0; 8];
        self.bytes(&mut bytes)?;
        Ok(u64::from_le_bytes(bytes))
    }

    fn floats(&mut self, length: usize) -> Result<Vec<f32>> {
        ensure!(
            length as u64 * 4 <= self.remaining,
            "truncated connected latent"
        );
        let mut values = Vec::with_capacity(length);
        let mut buffer = [0; 16 * 1024];
        while values.len() < length {
            let count = (length - values.len()).min(buffer.len() / 4) * 4;
            self.bytes(&mut buffer[..count])?;
            // Convert the chunk, then check it: one tight loop each instead of a per-value branch.
            let first = values.len();
            let chunk = buffer[..count].chunks_exact(4);
            values.extend(chunk.map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])));
            ensure!(
                super::norm::all_finite(&values[first..]),
                "nonfinite connected latent"
            );
        }
        Ok(values)
    }
}

/// Reads and decodes a tile file; `verify` false skips the sha256 check (working blobs only).
pub(super) fn load(
    path: &Path,
    geometry: Geometry,
    topology: &'static Topology,
    id: usize,
    meta: &TileMeta,
    verify: bool,
) -> Result<Bundle> {
    geometry.validate()?;
    let file = File::open(path)?;
    let length = file.metadata()?.len();
    let limit = cap(geometry, topology, id)?;
    ensure!(length <= limit, "connected tile exceeds payload bound");
    // Whole-file read, then decode from memory, so the wait clock separates I/O from decode.
    let started = Instant::now();
    let mut bytes = Vec::with_capacity(usize::try_from(length)?);
    file.take(limit + 1).read_to_end(&mut bytes)?;
    let started = wait::lap(wait::READ_FILE, started);
    let bundle = decode(
        bytes.as_slice(),
        length,
        (geometry, topology, id),
        meta,
        verify,
    );
    wait::lap(wait::DECODE, started);
    bundle
}

/// Verifies and decodes write-behind bytes held in RAM exactly as a disk bundle.
pub(super) fn load_bytes(
    bytes: &[u8],
    geometry: Geometry,
    topology: &'static Topology,
    id: usize,
    meta: &TileMeta,
) -> Result<Bundle> {
    geometry.validate()?;
    ensure!(
        bytes.len() as u64 <= cap(geometry, topology, id)?,
        "connected tile exceeds payload bound"
    );
    decode(
        bytes,
        bytes.len() as u64,
        (geometry, topology, id),
        meta,
        true,
    )
}

fn decode(
    file: impl Read,
    length: u64,
    (geometry, topology, id): (Geometry, &'static Topology, usize),
    meta: &TileMeta,
    verify: bool,
) -> Result<Bundle> {
    let mut reader = Reader {
        file,
        hash: verify.then(Sha256::new),
        remaining: length,
    };
    let mut magic = [0; 8];
    reader.bytes(&mut magic)?;
    ensure!(
        &magic == MAGIC || &magic == TRACE_MAGIC || &magic == DEEP_MAGIC,
        "connected tile magic mismatch"
    );
    let packed_length = packed_length(geometry, topology, id)?;
    ensure!(
        reader.number()? == packed_length as u64,
        "connected packed length mismatch"
    );
    let mut packed = vec![0; packed_length];
    reader.bytes(&mut packed)?;
    let mut tile = decode_tile(&packed, geometry, topology, id, meta.version)?;
    drop(packed);
    let values = read_latents(&mut reader, geometry, topology, id)?;
    let last_direction = read_directions(&mut reader, geometry.tile_coefficients(topology, id)?)?;
    let flags = if &magic == DEEP_MAGIC {
        let flags = reader.number()?;
        ensure!(matches!(flags, 2 | 3 | 6 | 7), "connected tile flags mismatch");
        flags
    } else {
        u64::from(&magic == TRACE_MAGIC)
    };
    if flags & 1 == 1 {
        tile.traces = Some(Box::new(read_traces(&mut reader, geometry.width)?));
    }
    if flags & 2 == 2 {
        let table = flags & 4 == 4;
        tile.deep = Some(Box::new(read_deep(&mut reader, geometry.width, table)?));
    }
    ensure!(reader.remaining == 0, "trailing connected tile bytes");
    let mut trailing = [0];
    ensure!(
        reader.file.read(&mut trailing)? == 0,
        "connected tile grew during read"
    );
    if let Some(hash) = reader.hash {
        ensure!(
            format!("{:x}", hash.finalize()) == meta.hash,
            "connected tile hash mismatch"
        );
    }
    ensure!(
        values
            .iter()
            .map(|(_, value)| value.step)
            .max()
            .unwrap_or(0)
            == meta.steps,
        "connected optimizer-step mismatch"
    );
    Ok(Bundle {
        tile,
        latents: values,
        last_direction,
        bytes: length,
    })
}

/// A deep-row gate: width, gate, type vector, moments and step, refused on any mismatch.
fn read_deep(
    reader: &mut Reader<impl Read>,
    width: usize,
    table: bool,
) -> Result<super::connected_deep::Gate> {
    ensure!(
        reader.number()? == width as u64,
        "deep-row gate width mismatch"
    );
    let mut gate = if table {
        super::connected_deep::Gate::with_table(width)
    } else {
        super::connected_deep::Gate::new(width)
    };
    let length = gate.table.len();
    let values = reader.floats(1 + width + length + 2 * (width + 1 + length))?;
    gate.gate = values[0];
    gate.kind.copy_from_slice(&values[1..=width]);
    gate.table.copy_from_slice(&values[width + 1..width + 1 + length]);
    gate.moments.copy_from_slice(&values[width + 1 + length..]);
    gate.step = reader.number()?;
    gate.validate(width)?;
    Ok(gate)
}

fn read_directions(reader: &mut Reader<impl Read>, length: usize) -> Result<Vec<i8>> {
    ensure!(
        reader.number()? == length as u64,
        "trit direction history shape mismatch"
    );
    let mut values = Vec::with_capacity(length);
    let mut buffer = [0; 16 * 1024];
    while values.len() < length {
        let count = (length - values.len()).min(buffer.len());
        reader.bytes(&mut buffer[..count])?;
        for value in &buffer[..count] {
            let value = *value as i8;
            ensure!((-1..=1).contains(&value), "invalid trit direction history");
            values.push(value);
        }
    }
    Ok(values)
}

fn read_latents(
    reader: &mut Reader<impl Read>,
    geometry: Geometry,
    topology: &'static Topology,
    id: usize,
) -> Result<Latents> {
    let count = reader.number()?;
    ensure!(
        count <= (MATRIX_COUNT + 1) as u64,
        "too many connected tile latents"
    );
    let mut values = Vec::with_capacity(count as usize);
    let mut previous = None;
    for _ in 0..count {
        let owner = reader.number()?;
        let matrix = usize::try_from(reader.number()?)?;
        let step = reader.number()?;
        let length = reader.number()?;
        ensure!(
            owner == id as u64 && matrix <= MATRIX_COUNT,
            "foreign connected latent"
        );
        ensure!(
            previous.is_none_or(|old| old < matrix),
            "duplicate or unordered connected latent"
        );
        previous = Some(matrix);
        let expected = latent_length(geometry, topology, id, matrix)?;
        ensure!(
            length == expected as u64 && length * 12 <= reader.remaining,
            "connected latent shape mismatch"
        );
        let weights = reader.floats(expected)?;
        let moments = reader.floats(2 * expected)?;
        let latent = Latent {
            weights,
            moments,
            step,
        };
        super::connected_adam::validate(&latent, expected)?;
        values.push(((id, matrix), latent));
    }
    Ok(values)
}

/// Trace memory written by `connected_store_codec::encode_traces`, refused on any mismatch.
fn read_traces(
    reader: &mut Reader<impl Read>,
    width: usize,
) -> Result<super::connected_trace::Traces> {
    use super::connected_trace::{Traces, COUNT};
    ensure!(
        reader.number()? == width as u64 && reader.number()? == COUNT as u64,
        "connected trace shape mismatch"
    );
    let mut traces = Traces::new(width);
    for matrix in &mut traces.matrices {
        *matrix = reader.floats(width * width)?;
    }
    traces.key_mean = reader.floats(width)?;
    traces.content_mean = reader.floats(width)?;
    traces.credit_mean = reader.floats(width)?;
    let seeded = reader.number()?;
    ensure!(seeded < 4, "connected trace seed flags");
    traces.seeded = [seeded & 1 == 1, seeded & 2 == 2];
    let gates = reader.floats(3 * COUNT)?;
    traces.gates.copy_from_slice(&gates[..COUNT]);
    traces.moments.copy_from_slice(&gates[COUNT..]);
    traces.gate_step = reader.number()?;
    traces.validate(width)?;
    Ok(traces)
}
