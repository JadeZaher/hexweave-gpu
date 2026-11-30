//! Mined anchor weights: index admission, the dense stream's weights and the exact gradient scaling.

use super::super::core_corpus::Corpus;
use super::super::execution::TrainingSource;
use super::super::geometry::Geometry;
use super::super::scratch_dir::ScratchDir;
use super::super::shared::Shared;
use super::super::storage_paths::digest;
use super::*;

const OFFSETS: [u64; 4] = [70, 300, 301, 1200];

/// A 1,400-byte corpus plus a mined index over `offsets` whose sidecar names `sidecar_sha`.
fn fixture(root: &Path, offsets: &[u64], sidecar_sha: Option<&str>) -> Result<(Corpus, PathBuf)> {
    let train: Vec<u8> = (0..1400).map(|index| b'a' + (index % 26) as u8).collect();
    let heldout = b"A small story.\x03";
    let entry = |bytes: &[u8]| json!({"bytes":bytes.len(),"sha256":digest(bytes)});
    let manifest = serde_json::to_vec(&json!({"schema":1,"kind":"byte-corpus",
        "files":{"train.txt":entry(&train),"heldout.txt":entry(heldout)}}))?;
    std::fs::write(root.join("train.txt"), &train)?;
    std::fs::write(root.join("heldout.txt"), heldout)?;
    std::fs::write(root.join("manifest.json"), &manifest)?;
    let raw: Vec<u8> = offsets.iter().flat_map(|offset| offset.to_le_bytes()).collect();
    std::fs::write(root.join("mined-anchors-n16.bin"), raw)?;
    let sidecar = json!({"schema":1,"kind":"mined-anchors","count":offsets.len(),
        "train_sha256": sidecar_sha.map_or_else(|| digest(&train), str::to_string)});
    std::fs::write(root.join("mined-anchors-n16.json"), sidecar.to_string())?;
    let corpus = Corpus::open(root, &digest(&manifest), 32)?;
    Ok((corpus, root.join("mined-anchors-n16.bin")))
}

fn spec(path: PathBuf, weight: f64, normalise: bool) -> Spec {
    Spec { path, weight, normalise }
}

#[test]
fn the_dense_stream_keeps_its_order_and_mined_positions_carry_the_weight() -> Result<()> {
    let scratch = ScratchDir::new("mined-anchors")?;
    let (corpus, path) = fixture(scratch.path(), &OFFSETS, None)?;
    // N = 1400, M = 4, w = 4: mean weight 1 + 3 * 4 / 1400.
    let mean = 1.0 + 3.0 * 4.0 / 1400.0;
    let plain = Weights::load(&spec(path.clone(), 4.0, false), corpus.train_sha256(), corpus.length())?;
    assert_eq!((plain.weight_at(300), plain.weight_at(301), plain.weight_at(5)), (4.0, 4.0, 1.0));
    let normal = Weights::load(&spec(path.clone(), 4.0, true), corpus.train_sha256(), corpus.length())?;
    assert!((f64::from(normal.weight_at(70)) - 4.0 / mean).abs() < 1e-6);
    assert!((f64::from(normal.weight_at(71)) - 1.0 / mean).abs() < 1e-6);
    let unit = Weights::load(&spec(path, 1.0, true), corpus.train_sha256(), corpus.length())?;
    assert!([70, 71, 1399].iter().all(|&offset| unit.weight_at(offset) == 1.0));
    // Cross-language regression: the index's offsets name the predicted byte, weight w there and 1 beside it.
    let train = std::fs::read(scratch.path().join("train.txt"))?;
    for &offset in &OFFSETS {
        let at = corpus.cursor(offset)?;
        assert_eq!(corpus.anchor_target(&at)?.byte, train[offset as usize]);
        assert_eq!(plain.weight_at(offset), 4.0);
        for beside in [offset - 1, offset + 1].into_iter().filter(|n| !OFFSETS.contains(n)) {
            assert_eq!(plain.weight_at(beside), 1.0);
        }
    }
    let weighted = corpus.with_mined(normal);
    let mut cursor = weighted.cursor(0)?;
    let mut mined = 0;
    for n in 0..1400u64 {
        assert_eq!(cursor.completion_offset as u64, n);
        let hit = OFFSETS.contains(&n);
        assert_eq!(weighted.is_mined(&cursor), hit);
        assert_eq!(weighted.anchor_weight(&cursor) > 1.0, hit);
        mined += u64::from(hit);
        weighted.advance_anchor(&mut cursor)?;
    }
    assert_eq!(mined, 4);
    Ok(())
}

#[test]
fn an_index_from_other_train_bytes_or_out_of_range_is_refused() -> Result<()> {
    let cases: [(&str, &[u64], Option<&str>); 4] = [
        ("sha mismatch", &OFFSETS, Some(&"0".repeat(64))),
        ("unsorted", &[300, 70], None),
        ("past the train file", &[70, 1400], None),
        ("empty", &[], None),
    ];
    for (name, offsets, sidecar_sha) in cases {
        let scratch = ScratchDir::new("mined-anchors-refused")?;
        let (corpus, path) = fixture(scratch.path(), offsets, sidecar_sha)?;
        let loaded = Weights::load(&spec(path, 4.0, true), corpus.train_sha256(), corpus.length());
        assert!(loaded.is_err(), "{name} must be refused");
    }
    Ok(())
}

#[test]
fn a_weighted_task_is_exactly_the_plain_task_scaled_and_weight_one_is_identical() -> Result<()> {
    let shared = Shared::new(Geometry::fixture(), 7)?;
    let output: Vec<f32> = (0..shared.geometry.width).map(|i| (i as f32 * 0.37).sin()).collect();
    let plain = shared.task(&output, b'e')?;
    let same = shared.task_weighted(&output, b'e', 1.0)?;
    assert_eq!(plain.input_correction, same.input_correction);
    assert_eq!(plain.embedding_gradient, same.embedding_gradient);
    let weight = 3.0f32;
    let scaled = shared.task_weighted(&output, b'e', weight)?;
    assert_eq!(scaled.loss, plain.loss);
    let close = |left: &[f32], right: &[f32]| {
        left.iter().zip(right).all(|(a, b)| (a - weight * b).abs() <= 1e-6 * (1.0 + a.abs()))
    };
    assert!(close(&scaled.input_correction, &plain.input_correction));
    assert!(close(&scaled.embedding_gradient, &plain.embedding_gradient));
    assert!(plain.embedding_gradient.iter().any(|value| value.abs() > 1e-6));
    Ok(())
}
