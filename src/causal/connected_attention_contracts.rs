//! Attention reach probe: bins by span-end distance; masses sum to 1 per head and tile, the
//! gradient is live and the checkpoint is untouched.

use super::bins::{bin_of, row_bins};
use super::*;
use super::super::io;
use crate::causal::connected_bias_contracts::corpus;
use crate::causal::connected_checkpoint;
use crate::causal::connected_config::Options;
use crate::causal::connected_storage_contracts::fresh;
use crate::causal::geometry::{Topology, TILES};
use crate::causal::storage_paths::digest;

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
fn probe_masses_sum_to_one_reach_far_rows_and_leave_the_checkpoint_unchanged() -> Result<()> {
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

    let report = attention(&config, &name, 40, geometry)?;
    assert_eq!(
        io::checkpoint_hash(&saved, geometry, Topology::built())?,
        before
    );
    let tiles = report["tiles"].as_array().expect("tiles");
    assert_eq!(tiles.len(), TILES);
    let mut live_gradient = false;
    for tile in tiles {
        let heads = tile["heads"].as_array().expect("heads");
        assert_eq!(heads.len(), geometry.heads);
        for head in heads {
            let bins = head["bins"].as_array().expect("bins");
            let total = |key: &str| bins.iter().map(|b| b[key].as_f64().unwrap()).sum::<f64>();
            assert!((total("mass") - 1.0).abs() < 1e-3, "mass sums to 1");
            assert!((total("uniform_share") - 1.0).abs() < 1e-9, "shares sum to 1");
            live_gradient |= total("grad_norm") > 0.0;
        }
    }
    // A 64-byte log_spans window holds rows 16..63 bytes back; the probe must see them.
    let mesh = report["mesh"]["bins"].as_array().expect("mesh");
    assert!(mesh[3]["rows"].as_f64().unwrap() > 0.0 && mesh[4]["rows"].as_f64().unwrap() > 0.0);
    assert!(live_gradient, "the anchor loss reaches the attention logits");
    Ok(())
}
