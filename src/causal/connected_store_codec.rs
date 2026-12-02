//! Streaming tile-plus-Adam payloads for connected training; see AGENTS.md.

use super::geometry::{Geometry, Topology, MATRIX_COUNT};
use super::state_codec::encode_tile;
use super::tile::Tile;
use super::tuning::Latents;
use anyhow::{ensure, Result};
use sha2::{Digest, Sha256};
use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;
use std::time::Instant;

use super::connected_wait_clock as wait;

pub(super) const MAGIC: &[u8; 8] = b"HWCONN02";

/// A bundle that also carries trace memory after its direction history (CONNECTED.md §Trace memory).
pub(super) const TRACE_MAGIC: &[u8; 8] = b"HWCONN03";

/// A bundle with a deep-row mass gate: a flags word (1 traces, 2 deep rows) after the direction
/// history, then the traces if flagged, then the gate (CONNECTED.md §Deep rows). `HWCONN04`
/// (the earlier row-scaling gate) is refused as an unknown magic.
pub(super) const DEEP_MAGIC: &[u8; 8] = b"HWCONN05";

struct Hashed<W> {
    inner: W,
    hash: Sha256,
    bytes: u64,
}

impl<W: Write> Write for Hashed<W> {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        let n = self.inner.write(bytes)?;
        let started = Instant::now();
        self.hash.update(&bytes[..n]);
        wait::lap(wait::HASH, started);
        self.bytes += n as u64;
        Ok(n)
    }

    fn flush(&mut self) -> io::Result<()> {
        self.inner.flush()
    }
}

pub(super) fn packed_length(
    geometry: Geometry,
    topology: &'static Topology,
    id: usize,
) -> Result<usize> {
    Ok(48
        + geometry
            .shapes(topology, id)?
            .iter()
            .map(|(r, c)| 12 + (r * c).div_ceil(4))
            .sum::<usize>())
}

pub(super) fn cap(geometry: Geometry, topology: &'static Topology, id: usize) -> Result<u64> {
    let shapes = geometry.shapes(topology, id)?;
    Ok((32
        + packed_length(geometry, topology, id)?
        + (shapes.len() + 1) * 32
        + shapes.iter().map(|(r, c)| r * c * 12).sum::<usize>()
        + topology.routes(id)? * geometry.width * 12
        + shapes.iter().map(|(r, c)| r * c).sum::<usize>()
        + super::connected_trace::bytes(geometry.width)
        + 8
        + super::connected_deep::bytes(geometry.width)
        + 12 * 256 * geometry.width) as u64)
}

pub(super) fn latent_length(
    geometry: Geometry,
    topology: &'static Topology,
    id: usize,
    matrix: usize,
) -> Result<usize> {
    if matrix == MATRIX_COUNT {
        return Ok(topology.routes(id)? * geometry.width);
    }
    ensure!(matrix < MATRIX_COUNT, "invalid connected latent matrix");
    let (rows, cols) = geometry.shapes(topology, id)?[matrix];
    Ok(rows * cols)
}

pub(super) fn validate(tile: &Tile, values: &Latents) -> Result<()> {
    tile.geometry.validate()?;
    let mut previous = None;
    for ((owner, matrix), latent) in values {
        ensure!(*owner == tile.id, "foreign tile latent");
        ensure!(
            previous.is_none_or(|old| old < *matrix),
            "noncanonical tile latent order"
        );
        previous = Some(*matrix);
        let length = latent_length(tile.geometry, tile.topology, tile.id, *matrix)?;
        super::connected_adam::validate(latent, length)?;
    }
    Ok(())
}

fn encode(
    out: &mut impl Write,
    tile: &Tile,
    values: &Latents,
    last_direction: &[i8],
) -> Result<()> {
    validate(tile, values)?;
    ensure!(
        last_direction.len() == tile.geometry.tile_coefficients(tile.topology, tile.id)?
            && last_direction.iter().all(|value| (-1..=1).contains(value)),
        "invalid trit direction history"
    );
    let packed = encode_tile(tile)?;
    out.write_all(match (&tile.deep, &tile.traces) {
        (Some(_), _) => DEEP_MAGIC,
        (None, Some(_)) => TRACE_MAGIC,
        (None, None) => MAGIC,
    })?;
    out.write_all(&(packed.len() as u64).to_le_bytes())?;
    out.write_all(&packed)?;
    out.write_all(&(values.len() as u64).to_le_bytes())?;
    for ((owner, matrix), latent) in values {
        for number in [
            *owner as u64,
            *matrix as u64,
            latent.step,
            latent.weights.len() as u64,
        ] {
            out.write_all(&number.to_le_bytes())?;
        }
        floats(out, latent.weights.iter().chain(&latent.moments))?;
    }
    out.write_all(&(last_direction.len() as u64).to_le_bytes())?;
    let mut buffer = [0; 16 * 1024];
    for chunk in last_direction.chunks(buffer.len()) {
        for (target, value) in buffer.iter_mut().zip(chunk) {
            *target = *value as u8;
        }
        out.write_all(&buffer[..chunk.len()])?;
    }
    if tile.deep.is_some() {
        let table = if tile.deep.as_ref().is_some_and(|deep| !deep.table.is_empty()) { 4 } else { 0 };
        let flags = u64::from(tile.traces.is_some()) | 2 | table;
        out.write_all(&flags.to_le_bytes())?;
    }
    if let Some(traces) = &tile.traces {
        encode_traces(out, traces, tile.geometry.width)?;
    }
    if let Some(deep) = &tile.deep {
        deep.validate(tile.geometry.width)?;
        out.write_all(&(tile.geometry.width as u64).to_le_bytes())?;
        let floats_in = std::iter::once(&deep.gate).chain(&deep.kind).chain(&deep.table);
        floats(out, floats_in.chain(&deep.moments))?;
        out.write_all(&deep.step.to_le_bytes())?;
    }
    Ok(())
}

/// Width, count, each trace's matrix and means, then gates, gate moments and gate step.
fn encode_traces(
    out: &mut impl Write,
    traces: &super::connected_trace::Traces,
    width: usize,
) -> Result<()> {
    traces.validate(width)?;
    out.write_all(&(width as u64).to_le_bytes())?;
    out.write_all(&(traces.matrices.len() as u64).to_le_bytes())?;
    for matrix in &traces.matrices {
        floats(out, matrix.iter())?;
    }
    let means = traces.key_mean.iter().chain(&traces.content_mean);
    floats(out, means.chain(&traces.credit_mean))?;
    let seeded = u64::from(traces.seeded[0]) | (u64::from(traces.seeded[1]) << 1);
    out.write_all(&seeded.to_le_bytes())?;
    floats(out, traces.gates.iter().chain(&traces.moments))?;
    out.write_all(&traces.gate_step.to_le_bytes())?;
    Ok(())
}

fn floats<'a>(out: &mut impl Write, values: impl Iterator<Item = &'a f32>) -> Result<()> {
    let mut buffer = [0; 16 * 1024];
    let mut used = 0;
    for value in values {
        buffer[used..used + 4].copy_from_slice(&value.to_le_bytes());
        used += 4;
        if used == buffer.len() {
            out.write_all(&buffer)?;
            used = 0;
        }
    }
    out.write_all(&buffer[..used])?;
    Ok(())
}

pub(super) fn write(
    path: &Path,
    tile: &Tile,
    values: &Latents,
    last_direction: &[i8],
    sync: bool,
) -> Result<(String, u64)> {
    let started = Instant::now();
    let mut writer = BufWriter::new(Hashed {
        inner: File::create(path)?,
        hash: Sha256::new(),
        bytes: 0,
    });
    encode(&mut writer, tile, values, last_direction)?;
    writer.flush()?;
    let started = wait::lap(wait::ENCODE, started);
    if sync {
        writer.get_ref().inner.sync_all()?;
    }
    wait::lap(wait::FSYNC, started);
    Ok((
        format!("{:x}", writer.get_ref().hash.clone().finalize()),
        writer.get_ref().bytes,
    ))
}

/// The exact bytes and hash `write` would publish, kept in RAM for write-behind.
pub(super) fn encode_bytes(
    tile: &Tile,
    values: &Latents,
    last_direction: &[i8],
) -> Result<(String, Vec<u8>)> {
    let mut writer = Hashed {
        inner: Vec::with_capacity(usize::try_from(cap(
            tile.geometry,
            tile.topology,
            tile.id,
        )?)?),
        hash: Sha256::new(),
        bytes: 0,
    };
    encode(&mut writer, tile, values, last_direction)?;
    // The cap over-reserves; release the slack so pending byte accounting is real RAM.
    writer.inner.shrink_to_fit();
    Ok((format!("{:x}", writer.hash.finalize()), writer.inner))
}

/// Writes already-encoded bundle bytes to `path`, durably when `sync`.
pub(super) fn write_bytes(path: &Path, bytes: &[u8], sync: bool) -> Result<()> {
    let mut file = File::create(path)?;
    file.write_all(bytes)?;
    if sync {
        file.sync_all()?;
    }
    Ok(())
}

pub(super) fn digest(tile: &Tile, values: &Latents, last_direction: &[i8]) -> Result<String> {
    let mut writer = Hashed {
        inner: io::sink(),
        hash: Sha256::new(),
        bytes: 0,
    };
    encode(&mut writer, tile, values, last_direction)?;
    Ok(format!("{:x}", writer.hash.finalize()))
}
