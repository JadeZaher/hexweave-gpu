//! `hexweave admit`: the validation `train` runs before its first wave, with no side effects.

use super::connected_deep;
use super::connected_tile_wave::{estimate_bytes, MAX_WAVE_ACTIVATION_BYTES};
use super::connected_train::preflight;
use super::core_config::{Config, Data};
use anyhow::{bail, Result};
use serde_json::{json, Value};
use std::path::Path;

/// Checks `train` makes that need a write, a process or the scheduler, so admit cannot run them.
const NOT_CHECKED: [&str; 4] = [
    "pinned_binary",
    "store_creation",
    "checkpoint_tile_files",
    "initial_evaluation_run",
];

/// The trainer's own read-only pre-flight (`connected_train::preflight`), then a one-line
/// summary; creates no directory and no file. Errors are the trainer's.
pub(super) fn run(path: &Path) -> Result<Value> {
    let config: Config = serde_json::from_slice(&std::fs::read(path)?)?;
    if config.connected.is_none() {
        config.validate()?;
        return Ok(json!({"admitted": true, "connected": false, "anchors": config.anchors,
            "not_checked": NOT_CHECKED}));
    }
    let preflight = preflight(&config)?;
    let options = preflight.options;
    let Data::Corpus { window, .. } = &config.data else {
        bail!("connected training requires a corpus");
    };
    let estimate = estimate_bytes(&options, config.geometry(), config.topology()?, *window);
    let batch = u64::from(options.anchor_batch);
    Ok(json!({
        "admitted": true, "estimate_bytes": estimate, "bound_bytes": MAX_WAVE_ACTIVATION_BYTES,
        "anchors": config.anchors, "anchors_per_wave": batch, "waves": config.anchors / batch,
        "deep_reach": connected_deep::reach_of(&options), "resume": config.resume,
        "run_identity": preflight.identity, "not_checked": NOT_CHECKED,
        "evaluation_samples": match options.deep_source.is_oracle() || options.deep_source.is_next() {
            true => "none: oracle and next-byte deep rows refuse generation",
            false => "generated",
        },
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::causal::connected_bias_contracts::corpus;
    use crate::causal::connected_storage_contracts::fresh;
    use crate::causal::geometry::{Geometry, TILES};
    use crate::causal::storage_paths::digest;
    use serde_json::Value;

    /// A run config over a tiny corpus, with `changes` applied to the connected options.
    fn write(root: &Path, anchors: u64, changes: Value) -> Result<(std::path::PathBuf, std::path::PathBuf)> {
        let text = b"the cat sat on the mat. a dog ran by; ".repeat(14);
        let data = root.join("corpus");
        corpus(&data, &text[..512])?;
        let manifest = digest(&std::fs::read(data.join("manifest.json"))?);
        let mut options = json!({"precision":"fp32","lanes":2,"workers":2,
            "credit_mode":"anchor_exact","route_training":"sweep","wave_order":"tile",
            "anchor_batch":8,"memory_lag":8,"history":false,"prefix_conv":true,"rope":true,
            "log_spans":true});
        for (key, value) in changes.as_object().into_iter().flatten() {
            options[key] = value.clone();
        }
        // `out` must be work/core-runs/<name>; the name is unique and nothing creates it.
        let tag = root.file_name().and_then(|n| n.to_str()).unwrap_or("x");
        let out = std::path::PathBuf::from(format!("work/core-runs/admit-test-{tag}-{anchors}"));
        let mut config: Config = serde_json::from_value(json!({"schema":1,"out":out,
            "data":{"kind":"corpus","root":data,"manifest_sha256":manifest,"window":64},
            "seed":7,"rate":0.003,"anchors":anchors,"wall_seconds":60,"checkpoint_every":anchors,
            "eval_every":anchors,"eval_cases":1,"resume":false,"connected":options,"tiles":TILES}))?;
        config.geometry = Some(Geometry { context: 64, ..Geometry::fixture() }.into());
        let path = root.join("run.json");
        std::fs::write(&path, serde_json::to_vec(&config)?)?;
        Ok((path, out))
    }

    #[test]
    fn admit_gives_the_trainers_errors_and_writes_nothing() -> Result<()> {
        let root = fresh("admit")?;
        // A good config: a summary, and no run directory.
        let (good, out) = write(&root.join("good"), 16, json!({"deep_rows": 4, "deep_far": true}))?;
        let summary = run(&good)?;
        assert_eq!((summary["anchors_per_wave"].as_u64(), summary["deep_reach"].as_u64()), (Some(8), Some(40)));
        assert!(summary["estimate_bytes"].as_u64() < summary["bound_bytes"].as_u64());
        assert!(!out.exists());
        // A wave that is not a divisor of the anchor count, and a wave over the activation bound
        // (candidate shape, 4095-byte windows): the trainer's own refusal, before any write.
        let big = json!({"anchor_batch": 512, "memory_lag": 512, "deep_rows": 48, "deep_far": true});
        let (over, over_out) = write(&root.join("over"), 512, big)?;
        let mut candidate: Config = serde_json::from_slice(&std::fs::read(&over)?)?;
        candidate.geometry = None;
        if let Data::Corpus { window, .. } = &mut candidate.data {
            *window = 4095;
        }
        std::fs::write(&over, serde_json::to_vec(&candidate)?)?;
        let (odd, odd_out) = write(&root.join("odd"), 12, json!({}))?;
        // A resume with no checkpoint to resume from.
        let (resume, resume_out) = write(&root.join("resume"), 16, json!({}))?;
        let mut config: Config = serde_json::from_slice(&std::fs::read(&resume)?)?;
        config.resume = true;
        std::fs::write(&resume, serde_json::to_vec(&config)?)?;
        let cases = [
            (odd, odd_out, "multiples of anchor_batch"),
            (over, over_out, "activation estimate"),
            (resume, resume_out, "requires a complete verifying checkpoint"),
        ];
        for (path, out, needle) in cases {
            // The shared pre-flight is the only thing compared against; no run is started.
            let config: Config = serde_json::from_slice(&std::fs::read(&path)?)?;
            let shared = preflight(&config).err().expect("refused").to_string();
            let admit = run(&path).unwrap_err().to_string();
            assert_eq!(admit, shared);
            assert!(admit.contains(needle), "{admit}");
            assert!(!out.exists());
        }
        assert!(summary["not_checked"].as_array().unwrap().iter().any(|v| v == "pinned_binary"));
        Ok(())
    }
}
