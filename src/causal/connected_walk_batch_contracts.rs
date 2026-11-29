//! Walk routes on batched visits: training waves and tile-major evaluation are bitwise equal to
//! the per-visit path, and the measured held bytes stay within the activation estimate.

use super::super::connected_eval::replay::Replay;
use super::super::connected_storage_contracts::fresh;
use super::super::connected_tile_wave::{estimate_bytes, peak_activation, reset_peak_activation};
use super::super::core_corpus::window_before;
use super::super::geometry::Geometry;
use super::contracts::{arm, knobs, options, text_corpus, wave};
use super::ROUTES;
use crate::causal::geometry::Topology;
use anyhow::Result;

/// Clears this thread's peak, runs `run`, and asserts `0 < measured peak <= estimate`.
fn within_estimate<T>(name: &str, estimate: u64, run: impl FnOnce() -> Result<T>) -> Result<T> {
    reset_peak_activation();
    let value = run()?;
    let held = peak_activation();
    assert!(
        held > 0 && held <= estimate,
        "{name}: held {held} estimate {estimate}"
    );
    Ok(value)
}

#[test]
fn batched_walk_waves_and_evaluation_equal_per_visit_bitwise() -> Result<()> {
    let _guard = knobs();
    let out = fresh("walk-batch")?;
    let corpus = text_corpus(&out)?;
    let text = b"a dog ran by the mat; the cat sat. a dog ran by the mat".to_vec();
    let items: Vec<(Vec<u8>, u8, u64)> = (1..21)
        .map(|t| (window_before(&text, t, corpus.window), text[t], t as u64))
        .collect();
    // (inversion, turn): plain walks, and both switches (Lambert factors and a turned frame).
    for (inversion, turned) in [(false, false), (true, true)] {
        let mut arms = Vec::new();
        for batch_visits in [false, true] {
            let name = format!("{inversion}-{turned}-{batch_visits}");
            let options = super::Options {
                batch_visits,
                ..options(inversion, turned)?
            };
            let estimate = estimate_bytes(
                &options,
                Geometry::fixture(),
                Topology::built(),
                corpus.window,
            );
            let (mut state, mut store) = arm(&out.join(&name), &corpus, options)?;
            ROUTES.with(|log| log.take());
            let mut losses = Vec::new();
            for index in 0..3 {
                let train = format!("{name} wave {index}");
                let (loss, _) =
                    within_estimate(&train, estimate, || wave(&mut state, &mut store, &corpus))?;
                losses.push(loss.to_bits());
            }
            let training = ROUTES.with(|log| log.take());
            // Evaluation in chunks of 6 spans three blocks of 8, so routes are decided and reused.
            let mut replay = Replay::new(&state, &mut store)?;
            let scored = within_estimate(&format!("{name} evaluation"), estimate, || {
                (items.chunks(6))
                    .map(|chunk| replay.score_batch(chunk))
                    .collect::<Result<Vec<_>>>()
            })?;
            let scored: Vec<u32> = scored.iter().flatten().map(|loss| loss.to_bits()).collect();
            let published = replay.published()?;
            drop(replay);
            let evaluated = ROUTES.with(|log| log.take());
            store.flush()?;
            let tiles: Vec<_> = store.slots.iter().map(|slot| slot.meta.clone()).collect();
            // Losses, routes, every tile's hash and version, and the whole training state:
            // charges, turn, route baseline and deciding window ride in `walk`.
            let charges = format!("{:?}", state.walk);
            let training_side = (losses, training, tiles, state.payloads()?, charges);
            arms.push((training_side, (scored, evaluated, published)));
        }
        assert_eq!(arms[0], arms[1], "inversion {inversion} turn {turned}");
    }
    Ok(())
}
