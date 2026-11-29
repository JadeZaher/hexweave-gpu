//! Run-config geometry: unchanged default identity and the admissible-shape table; see
//! CONNECTED.md §Geometry settings.

use super::core_config::Config;
use super::geometry::{Geometry, TILES};
use super::storage_paths::digest;
use anyhow::Result;
use serde_json::{json, Value};

fn base() -> Value {
    json!({"schema":1,"out":"work/core-runs/connected-geometry-test",
        "data":{"kind":"corpus","root":"work/corpora/test","manifest_sha256":"test","window":32},
        "seed":7,"rate":0.003,"anchors":512,"wall_seconds":60,"checkpoint_every":512,
        "eval_every":512,"eval_cases":1,"resume":false,"tiles":TILES,
        "connected":{"credit_mode":"anchor_exact","route_training":"sweep","wave_order":"tile",
            "workers":2,"anchor_batch":8,"memory_lag":8}})
}

/// Without a `geometry` block the identity is the pre-dial formula over the candidate shape, and
/// the block is never written back for the candidate; any other shape changes the identity.
#[test]
fn absent_geometry_keeps_identity_and_serialization() -> Result<()> {
    let config: Config = serde_json::from_value(base())?;
    let legacy = json!({ "protocol": config.connected.unwrap().precision.protocol(),
        "geometry": Geometry::candidate(), "data": &config.data, "seed": config.seed,
        "rate": config.rate, "numerics": config.knobs(),
        "connected": serde_json::to_value(config.connected.unwrap())? });
    let mut legacy = legacy;
    if TILES != 7 {
        legacy["tiles"] = json!(TILES);
    }
    assert_eq!(config.identity()?, digest(&serde_json::to_vec(&legacy)?));
    assert!(serde_json::to_value(&config)?.get("geometry").is_none());

    let mut explicit = base();
    explicit["geometry"] = json!(Geometry::candidate());
    let explicit: Config = serde_json::from_value(explicit)?;
    assert_eq!(explicit.identity()?, config.identity()?);
    assert!(serde_json::to_value(&explicit)?.get("geometry").is_none());

    let mut narrow = base();
    narrow["geometry"] = json!({"width":32,"ffn":96,"heads":4,"context":64});
    let narrow: Config = serde_json::from_value(narrow)?;
    assert_ne!(narrow.identity()?, config.identity()?);
    assert_eq!(serde_json::to_value(&narrow)?["geometry"]["width"], 32);
    Ok(())
}

/// Admissible shapes and the refusals, each naming its constraint or dial.
#[test]
fn run_admission_names_the_geometry_constraint_or_dial() -> Result<()> {
    let wide = json!({"width":512,"ffn":1536,"heads":4,"context":1024});
    let middle = json!({"width":256,"ffn":768,"heads":4,"context":1024});
    // (geometry, connected overrides, window, refusal text or None when admitted)
    for (geometry, connected, window, refusal) in [
        (json!(null), json!({}), 32, None),
        (
            json!({"width":32,"ffn":96,"heads":4,"context":64}),
            json!({}),
            32,
            None,
        ),
        (
            json!({"width":64,"ffn":192,"heads":4,"context":64}),
            json!({}),
            32,
            None,
        ),
        (
            json!({"width":32,"ffn":96,"heads":5,"context":64}),
            json!({}),
            32,
            Some("must divide width"),
        ),
        (
            json!({"width":48,"ffn":144,"heads":16,"context":64}),
            json!({}),
            32,
            Some("head width 3"),
        ),
        (
            json!({"width":32,"ffn":16,"heads":4,"context":64}),
            json!({}),
            32,
            Some("ffn (16)"),
        ),
        (
            json!({"width":8,"ffn":24,"heads":2,"context":64}),
            json!({}),
            32,
            Some("width must be in"),
        ),
        (
            json!({"width":32,"ffn":96,"heads":4,"context":64}),
            json!({"precision":"fp4"}),
            32,
            Some("multiples of 128"),
        ),
        (
            json!({"width":128,"ffn":192,"heads":4,"context":64}),
            json!({"precision":"fp4"}),
            32,
            Some("multiples of 128"),
        ),
        (
            json!({"width":32,"ffn":96,"heads":4,"context":64}),
            json!({}),
            64,
            Some("corpus window must be in 32..=63"),
        ),
        (middle, json!({"anchor_batch":2,"memory_lag":2}), 1023, None),
        (
            wide,
            json!({"anchor_batch":256,"memory_lag":256}),
            1023,
            Some("lower anchor_batch"),
        ),
    ] {
        let mut document = base();
        if !geometry.is_null() {
            document["geometry"] = geometry.clone();
        }
        for (key, value) in connected.as_object().into_iter().flatten() {
            document["connected"][key] = value.clone();
        }
        document["data"]["window"] = json!(window);
        let shown = format!("{geometry} {connected} {window}");
        let result = serde_json::from_value::<Config>(document)?.validate();
        match refusal {
            None => assert!(result.is_ok(), "{shown}: {result:?}"),
            Some(text) => {
                let message = format!("{:#}", result.expect_err(&shown));
                assert!(message.contains(text), "{shown}: {message}");
            }
        }
    }
    Ok(())
}

/// A non-candidate shape is refused without connected training: the core v2 path trains it and
/// then fails at its first science QA evaluation.
#[test]
fn non_candidate_geometry_needs_connected_training() -> Result<()> {
    let mut document = base();
    document.as_object_mut().unwrap().remove("connected");
    assert!(serde_json::from_value::<Config>(document.clone())?
        .validate()
        .is_ok());
    document["geometry"] = json!({"width":32,"ffn":96,"heads":4,"context":64});
    let message = format!(
        "{:#}",
        serde_json::from_value::<Config>(document)?
            .validate()
            .unwrap_err()
    );
    assert!(message.contains("needs connected training"), "{message}");
    Ok(())
}

/// The recorded identity of the 2 h N = 32 tile-order run (19 tiles) is what this code
/// computes from that run's config, so existing runs keep their identity (in every build).
#[test]
fn recorded_run_identity_is_unchanged() -> Result<()> {
    let config: Config = serde_json::from_value(json!({"schema":1,
        "out":"work/core-runs/honey-t1-tile-n32-fp32-s7-2h-20261129",
        "data":{"kind":"corpus","root":"work/corpora/mixed-tiny-wiki","window":4095,
            "manifest_sha256":"714c3a1e5df598f258f75c10b0f88ec79cd0056e060efec84834e982ac959e96"},
        "seed":7,"rate":0.0015,"anchors":1048576,"wall_seconds":9000,"checkpoint_every":16384,
        "eval_every":16384,"eval_cases":4,"eval_spans":32,"resume":false,
        "connected":{"lanes":8,"workers":4,"visits":4,"memory_capacity":32,"predictor_rate":0.0015,
            "gain_min":0.25,"gain_max":4.0,"max_update_norm":1.0,"weight_decay":0.001,
            "master_rms_cap":3.0,"precision":"fp32","local_rate":0.0008,
            "local_decay":{"kind":"constant"},"credit_mode":"anchor_exact","slice_mode":"windowed",
            "anchor_batch":32,"resident_tiles":4,"write_behind_tiles":0,
            "restart":{"floor":0.25,"threshold":0.02,"signal":"tile","law":"lambert"},
            "prefix_conv":true,"rope":true,"log_spans":true,"window_curriculum":true,
            "route_training":"sweep","wave_order":"tile","memory_lag":32},
        "connected_eval":{"budget_seconds":600,"retention_spans":6,"sample_bytes":128},
        "tiles":19}))?;
    config.validate()?;
    // `run_identity` in that run's report.json.
    assert_eq!(
        config.identity()?,
        "226ed6856546f1830fcd587855c5d60c19dfb41e0701493e98e65c9f3df2f7a3"
    );
    Ok(())
}

/// The 7-tile counterpart: the v5.4 wave-8 run's config (no `tiles` key) and the
/// `run_identity` in its report.json.
#[test]
fn recorded_seven_tile_run_identity_is_unchanged() -> Result<()> {
    let config: Config = serde_json::from_value(json!({"schema":1,
        "out":"work/core-runs/connected-fp32-v54-gpu-wave8-window-s7-20261111",
        "data":{"kind":"corpus","root":"work/corpora/tinystories","window":512,
            "manifest_sha256":"2710d21277ed6e1817477ae6a61444ace674b7dc371a1ec3ea304a9e93575af8"},
        "seed":7,"rate":0.003,"anchors":21006506,"wall_seconds":300,"checkpoint_every":4096,
        "eval_every":8192,"eval_cases":4,"eval_spans":8,"resume":false,
        "connected":{"lanes":8,"workers":4,"visits":4,"memory_capacity":32,"predictor_rate":0.003,
            "gain_min":0.25,"gain_max":4.0,"max_update_norm":1.0,"weight_decay":0.001,
            "master_rms_cap":1.5,"precision":"fp32","local_rate":0.002,
            "local_decay":{"kind":"inverse_sqrt","anchors":500},"credit_mode":"anchor_exact",
            "slice_mode":"windowed","anchor_batch":8},
        "connected_eval":{"budget_seconds":240,"retention_spans":6,"sample_bytes":128}}))?;
    // Admission has since tightened (anchors must divide by anchor_batch); identity has not.
    assert_eq!(config.topology()?.tiles(), 7);
    // `geometry.radius: 1` names the same run as no setting at all.
    let mut radius: Value = serde_json::to_value(&config)?;
    radius["geometry"] = json!({"width":128,"ffn":384,"heads":4,"context":1024,"radius":1});
    let radius: Config = serde_json::from_value(radius)?;
    assert_eq!(radius.identity()?, config.identity()?);
    assert_eq!(
        config.identity()?,
        "d785c43ae48aa2be3a3fdebde6ef0a85151728aab9ccf64b925aa6c6118a7272"
    );
    Ok(())
}

/// Diagnostic, not a regression test: the estimate of every tile-order config in the directory
/// named by `HEXWEAVE_LIVE_CONFIGS` against the 256 MiB bound. Run with `-- --ignored --nocapture`.
#[test]
#[ignore = "reads run configs named by HEXWEAVE_LIVE_CONFIGS"]
fn live_config_estimates() -> Result<()> {
    let directory = std::env::var_os("HEXWEAVE_LIVE_CONFIGS")
        .ok_or_else(|| anyhow::anyhow!("set HEXWEAVE_LIVE_CONFIGS to a run-config directory"))?;
    let (mut largest, mut checked) = (0, 0);
    for entry in std::fs::read_dir(directory)? {
        let path = entry?.path();
        let Some(config) = std::fs::read(&path)
            .ok()
            .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
            .map(|mut value| {
                // Keys other branches added (`sync_tiles`) are not this build's.
                if let Some(connected) = value.get_mut("connected").and_then(Value::as_object_mut) {
                    connected.remove("sync_tiles");
                }
                value
            })
            .and_then(|value| serde_json::from_value::<Config>(value).ok())
        else {
            continue;
        };
        let (Some(options), super::core_config::Data::Corpus { window, .. }) =
            (config.connected, &config.data)
        else {
            continue;
        };
        if options.wave_order != super::connected_tile_wave::WaveOrder::Tile {
            continue;
        }
        let (geometry, topology) = (config.geometry(), config.topology()?);
        let bytes =
            super::connected_tile_wave::estimate_bytes(&options, geometry, topology, *window);
        largest = largest.max(bytes);
        checked += 1;
        println!("{bytes:>12} {}", path.display());
        assert!(bytes <= 256 << 20, "{}", path.display());
    }
    anyhow::ensure!(checked > 0, "no tile-order config was checked");
    println!("largest {largest} over {checked} configs");
    Ok(())
}
