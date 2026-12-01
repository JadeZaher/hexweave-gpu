//! Attention reach probe: bins by span-end distance, the probe's backward walk pinned to the
//! trainer's `backward_with_cache` sweep, and the checkpoint left untouched.

use super::bins::{bin_of, row_bins};
use super::*;
use super::super::io;
use crate::causal::connected_bias_contracts::corpus;
use crate::causal::connected_checkpoint;
use crate::causal::connected_config::Options;
use crate::causal::connected_storage_contracts::fresh;
use crate::causal::geometry::{Topology, TILES};
use crate::causal::storage_paths::digest;
use crate::causal::tile_gradients::TileGradients;

#[test]
fn distances_fall_in_the_stated_bins_measured_from_the_span_end() {
    let edges = [
        (0, 0), (3, 0), (4, 1), (7, 1), (8, 2), (15, 2), (16, 3), (31, 3), (32, 4), (63, 4),
        (64, 5), (127, 5), (128, 6), (511, 6), (512, 7), (100_000, 7),
    ];
    for (distance, bin) in edges {
        assert_eq!(bin_of(distance), bin, "distance {distance}");
    }
    // One row per byte of 20: row r ends at r + 1, so the newest byte is distance 0.
    let expected = [vec![3; 4], vec![2; 8], vec![1; 4], vec![0; 4]].concat();
    assert_eq!(row_bins(20, None, 20), expected);
    // A pooled row is binned by where its span ends, not where it starts.
    assert_eq!(row_bins(40, Some(&[(0, 30), (30, 40)]), 2), vec![2, 0]);
}

#[test]
fn probe_walk_equals_the_trainers_sweep_backward_and_leaves_the_checkpoint_unchanged() -> Result<()> {
    let _guard = tuning::scoped(tuning::Knobs {
        connected: true,
        connected_fp32: true,
        ..tuning::Knobs::core(0.003, 7)
    });
    // A context of 64 rows holds the 64-byte window's pooled rows.
    let geometry = Geometry {
        context: 64,
        ..Geometry::fixture()
    };
    let out = fresh("attention-probe")?;
    let text: Vec<u8> = b"the cat sat on the mat. a dog ran by; "
        .iter()
        .cycle()
        .take(512)
        .copied()
        .collect();
    let mut trained = corpus(&out.join("corpus"), &text)?;
    trained.window = 64;
    let manifest = digest(&std::fs::read(out.join("corpus").join("manifest.json"))?);
    let options: Options = serde_json::from_value(json!({"precision":"fp32","lanes":2,
        "workers":2,"credit_mode":"anchor_exact","route_training":"sweep","wave_order":"tile",
        "anchor_batch":8,"tail_queries":8,"memory_lag":8,"history":false,"prefix_conv":true,
        "rope":true,"log_spans":true}))?;
    let run = out.join("run");
    std::fs::create_dir_all(&run)?;
    let mut config: Config = serde_json::from_value(json!({"schema":1,"out":run,
        "data":{"kind":"corpus","root":out.join("corpus"),"manifest_sha256":manifest,"window":64},
        "seed":7,"rate":0.003,"anchors":8,"wall_seconds":60,"checkpoint_every":8,"eval_every":8,
        "eval_cases":1,"resume":false,"connected":options,"tiles":TILES}))?;
    config.connected = Some(options);
    config.geometry = Some(geometry.into());
    let mut state = State::new(
        geometry,
        Topology::built(),
        7,
        trained.cursor(0)?,
        &options,
    )?;
    let mut store = Store::new_precision(
        &out.join("tiles"),
        geometry,
        Topology::built(),
        7,
        2,
        options.precision,
    )?;
    store.set_paging(2, 0)?;
    super::super::super::connected_wave::unit_in(
        &mut state,
        &mut store,
        &trained,
        (options, options.wave_order),
        0.003,
        false,
    )?;
    let saved = connected_checkpoint::save(
        &run,
        &mut store,
        &config.identity()?,
        state.anchors,
        &state.payloads()?,
    )?;
    let name = saved.file_name().unwrap().to_str().unwrap().to_string();
    let before = io::checkpoint_hash(&saved, geometry, Topology::built())?;

    // The probe's backward walk against the trainer's own visit backward (the `gather` loop):
    // every visit's input adjoint, and the adjoint each tile receives, match bit for bit.
    tuning::set_connected(&state.options);
    let mut probe = scratch(&state, &store)?;
    probe.cursor = trained.cursor(offset(&probe, &trained, 0, 8)?)?;
    let (mut trainer, mut visits): (Vec<Option<Vec<f32>>>, usize) = (vec![None; 8], 0);
    collect(&mut probe, &mut store, &trained, (0, 8), &mut |visit| {
        // The first visit of a position seeds the chain with the readout's correction.
        let upstream = trainer[visit.index].get_or_insert_with(|| visit.upstream.to_vec()).clone();
        assert_eq!(visit.upstream, upstream.as_slice(), "adjoint into tile {}", visit.depth);
        let mut gradient =
            TileGradients::zeros(geometry, Topology::built(), visit.frame.tile).unwrap();
        let mut prefix = vec![0.0; visit.memory.len()];
        let (next, _) = visit
            .tile
            .backward_with_cache(
                &visit.frame.cache,
                &visit.frame.input,
                visit.memory,
                &visit.frame.history,
                &upstream,
                Some(&mut prefix),
                Some(&mut gradient),
                None,
            )
            .unwrap();
        assert_eq!(visit.reach.input_adjoint, next, "input adjoint of tile {}", visit.depth);
        trainer[visit.index] = Some(next);
        visits += 1;
    })?;
    assert_eq!(visits, 8 * TILES);

    let report = attention(&config, &name, 40, geometry)?;
    assert_eq!(
        io::checkpoint_hash(&saved, geometry, Topology::built())?,
        before
    );
    assert_eq!(report["gradient"], "trainer anchor_exact adjoint");
    let tiles = report["tiles"].as_array().expect("tiles");
    assert_eq!(tiles.len(), TILES);
    for tile in tiles {
        assert_eq!(tile["heads"].as_array().expect("heads").len(), geometry.heads);
    }
    // A 64-byte log_spans window holds rows 16..63 bytes back; the probe must see them.
    let mesh = report["mesh"]["bins"].as_array().expect("mesh");
    assert!(mesh[3]["rows"].as_f64().unwrap() > 0.0 && mesh[4]["rows"].as_f64().unwrap() > 0.0);
    // Every sample's largest-weight row lands in exactly one bin; the most selective heads are
    // listed in ascending effective rows.
    let shares = report["mesh"]["focus"]["max_weight_bin_share"].as_array().expect("shares");
    assert!((shares.iter().map(|s| s.as_f64().unwrap()).sum::<f64>() - 1.0).abs() < 1e-9);
    let selective: Vec<f64> = report["selective_heads"]
        .as_array()
        .expect("selective")
        .iter()
        .map(|head| head["eff_rows"].as_f64().unwrap())
        .collect();
    assert_eq!(selective.len(), 5);
    assert!(selective.windows(2).all(|pair| pair[0] <= pair[1]));
    Ok(())
}

#[test]
fn open_gate_far_rows_fill_the_deep_bin_and_the_far_bins_sum_to_it() -> Result<()> {
    open_gate_far_probe("previous")
}

#[test]
fn open_gate_final_state_rows_are_probed_after_a_batched_warm_up() -> Result<()> {
    open_gate_far_probe("final")
}

/// The probe on a fresh far run (`source` rows) with every gate forced open.
fn open_gate_far_probe(source: &str) -> Result<()> {
    let _guard = tuning::scoped(tuning::Knobs {
        connected: true,
        connected_fp32: true,
        rope: true,
        deep_far: true,
        ..tuning::Knobs::core(0.003, 7)
    });
    // A 64-byte window holds far offsets 34..=63, so R = 4 far rows exist after 34 bytes.
    let geometry = Geometry { context: 64, ..Geometry::fixture() };
    let out = fresh(&format!("attention-probe-far-{source}"))?;
    let text: Vec<u8> = b"the cat sat on the mat. a dog ran by; ".iter().cycle().take(512).copied().collect();
    let mut trained = corpus(&out.join("corpus"), &text)?;
    trained.window = 64;
    let options: Options = serde_json::from_value(json!({"precision":"fp32","lanes":2,
        "workers":2,"credit_mode":"anchor_exact","route_training":"sweep","wave_order":"tile",
        "anchor_batch":8,"memory_lag":8,"history":false,"prefix_conv":true,"rope":true,
        "log_spans":true,"deep_rows":4,"deep_far":true,"deep_source":source,
        "deep_rows_credit":source == "previous"}))?;
    let state = State::new(geometry, Topology::built(), 7, trained.cursor(0)?, &options)?;
    let mut store = Store::new_precision(&out.join("tiles"), geometry, Topology::built(), 7, 2, options.precision)?;
    store.set_paging(2, 0)?;
    // Open every tile's mass gate (training starts them at 0, which keeps the deep bin empty).
    for id in 0..TILES {
        let mut lease = store.checkout(id)?;
        let mut gate = crate::causal::connected_deep::Gate::new(geometry.width);
        gate.gate = 0.5;
        lease.parts_mut()?.0.deep = Some(Box::new(gate));
        store.commit(lease)?;
    }
    let report = measure(&state, &mut store, &trained, 16)?;
    let mass = |bins: &Value, bin: usize| bins[bin]["mass"].as_f64().unwrap();
    let (mesh, far) = (&report["mesh"]["bins"], &report["far_deep_mesh"]);
    let deep = mass(mesh, 8);
    assert!(deep > 1e-4, "open gates put mass on far rows: {deep}");
    let by_distance: f64 = (0..8).map(|bin| mass(far, bin)).sum();
    assert!((by_distance - deep).abs() < 1e-9 * deep.max(1.0), "{by_distance} vs {deep}");
    assert_eq!(mass(far, 8), 0.0);
    // Far rows at offsets 34..=40 fall in the 32-63 bin only.
    assert_eq!(mass(far, 4), by_distance);
    Ok(())
}
