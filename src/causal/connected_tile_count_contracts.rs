//! One binary, several tile counts: tile-order waves, checkpoint, resume, evaluation and
//! generation at radius 1, 2 and 3 in one process, inside the dials; and the tile-count
//! refusals. See CONNECTED.md §Tile count.

use super::*;

/// Sweep options, or a walk of five tiles (radius 2 only; walks refuse deep rows and shared).
fn count_options(walk: bool) -> Result<Options> {
    let mut value = serde_json::to_value(options()?)?;
    if walk {
        value["route_training"] = json!("walk");
        value["walk_visits"] = json!(5);
    }
    Ok(serde_json::from_value(value)?)
}

/// Train, checkpoint, resume bitwise, score, evaluate and generate at `radius`.
fn flow(radius: usize, walk: bool) -> Result<()> {
    use super::super::super::connected_eval::{evaluate, replay::Replay};
    use super::super::super::connected_eval_config::Options as EvalOptions;
    use super::super::super::core_corpus::window_before;
    let (topology, geometry) = (Topology::of(radius)?, Geometry::fixture());
    let label = format!("radius {radius} walk {walk}");
    let out = fresh(&format!("tile-count-{radius}-{walk}"))?;
    let mut corpus = story_corpus(&out)?;
    corpus.window = geometry.context;
    let wave = count_options(walk)?;
    wave.validate_tiles(topology)?;
    let shape = (&wave, geometry, corpus.window);
    let arm = |root: &Path| arm_at(root, &corpus, (geometry, topology), wave);
    let (mut straight, mut straight_store) = arm(&out.join("straight"))?;
    phase("train", shape, &mut straight_store, |store| {
        train(&mut straight, store, &corpus, WaveOrder::Tile, 2).map(drop)
    })?;
    let run = out.join("run");
    let (mut first, mut first_store) = arm(&run)?;
    phase("checkpoint", shape, &mut first_store, |store| {
        train(&mut first, store, &corpus, WaveOrder::Tile, 1)?;
        checkpoint::save(&run, store, "identity", 8, &first.payloads()?)?;
        Ok(())
    })?;
    // The state round-trips through its saved payloads byte for byte.
    let saved = first.payloads()?;
    let restored = State::restore(&saved, geometry, topology, 7)?;
    assert_eq!(restored.payloads()?, saved, "{label}");
    drop((first, first_store, restored));
    let loaded = checkpoint::resume(&run, geometry, topology, "identity", wave.workers)?.unwrap();
    let mut resumed = State::restore(&loaded.payloads, geometry, topology, 7)?;
    resumed.options = resumed.options.with_paging(&wave);
    let mut store = loaded.store;
    store.set_paging(wave.workers, 0)?;
    phase("resume", shape, &mut store, |store| {
        train(&mut resumed, store, &corpus, WaveOrder::Tile, 1).map(drop)
    })?;
    assert_eq!(resumed.payloads()?, straight.payloads()?, "{label}");
    assert_eq!(tiles(&mut store)?, tiles(&mut straight_store)?, "{label}");
    assert_eq!(store.slots.len(), topology.tiles(), "{label}");
    let text = b"a dog ran by the mat; the cat sat. a dog".to_vec();
    let items: Vec<(Vec<u8>, u8, u64)> = (1..9)
        .map(|t| (window_before(&text, t, corpus.window), text[t], t as u64))
        .collect();
    phase("score", shape, &mut store, |store| {
        let mut replay = Replay::new(&resumed, store)?;
        for loss in replay.score_batch(&items)? {
            assert!(loss.is_finite() && loss > 0.0, "{label} {loss}");
        }
        Ok(())
    })?;
    phase("evaluate and generate", shape, &mut store, |store| {
        let report = evaluate(
            &resumed,
            store,
            &corpus,
            1,
            &out,
            1,
            EvalOptions::default(),
            false,
        )?;
        let bits = report["dev_bits_per_byte"].as_f64();
        assert!(bits.is_some_and(f64::is_finite), "{label}");
        assert_eq!(
            report["samples"].as_array().map(Vec::len),
            Some(1),
            "{label}"
        );
        Ok(())
    })?;
    // A checkpoint of this count is refused, by name, under another radius's config.
    let other = Topology::of(if radius == 1 { 2 } else { 1 })?;
    let error = checkpoint::resume(&run, geometry, other, "identity", wave.workers);
    let message = format!("{:#}", error.err().unwrap());
    let expected = format!(
        "has {} tiles but the run config's geometry.radius",
        topology.tiles()
    );
    assert!(message.contains(&expected), "{message}");
    Ok(())
}

#[test]
fn one_binary_trains_resumes_and_evaluates_at_every_tile_count() -> Result<()> {
    let _guard = knobs();
    for (radius, walk) in [(1, false), (2, false), (3, false), (2, true)] {
        flow(radius, walk)?;
    }
    Ok(())
}

/// Each refusal names its setting: a radius out of range, a tile count that is no admitted hex,
/// a radius disagreeing with `tiles`, and a plasticity dial of the wrong length.
#[test]
fn tile_count_settings_are_refused_by_name() -> Result<()> {
    let base = json!({"schema":1,"out":"work/core-runs/tile-count-test",
        "data":{"kind":"corpus","root":"work/corpora/test","manifest_sha256":"test","window":32},
        "seed":7,"rate":0.003,"anchors":8,"wall_seconds":60,"checkpoint_every":8,
        "eval_every":8,"eval_cases":1,"resume":false,"connected":{}});
    let shape = |radius: Value| json!({"width":16,"ffn":48,"heads":2,"context":64,"radius":radius});
    let plasticity = |count: usize| json!({"floor":0.1,"plasticity":vec![1.0; count]});
    for (key, value, tiles, expected) in [
        (
            "geometry",
            shape(json!(4)),
            None,
            Some("geometry.radius must be in 1..=3"),
        ),
        (
            "geometry",
            shape(json!(0)),
            None,
            Some("geometry.radius must be in 1..=3"),
        ),
        ("tiles", json!(8), None, Some("tiles must be 7, 19 or 37")),
        (
            "geometry",
            shape(json!(2)),
            Some(7),
            Some("geometry.radius 2 means 19 tiles"),
        ),
        ("geometry", shape(json!(3)), Some(37), None),
        (
            "restart",
            plasticity(7),
            Some(19),
            Some("plasticity has 7 entries but the run has 19"),
        ),
        ("restart", plasticity(19), Some(19), None),
    ] {
        let mut config = base.clone();
        match key {
            "restart" => config["connected"]["restart"] = value.clone(),
            _ => config[key] = value.clone(),
        }
        if let Some(tiles) = tiles {
            config["tiles"] = json!(tiles);
        }
        let result = serde_json::from_value::<Config>(config)?.validate();
        match expected {
            None => result?,
            Some(text) => {
                let message = format!("{:#}", result.err().unwrap());
                assert!(message.contains(text), "{key} {value}: {message}");
            }
        }
    }
    Ok(())
}
