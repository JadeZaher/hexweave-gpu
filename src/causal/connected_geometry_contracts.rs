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
        (
            wide.clone(),
            json!({"anchor_batch":2,"memory_lag":2}),
            1023,
            None,
        ),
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
