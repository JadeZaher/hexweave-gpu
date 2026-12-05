//! The matcher against the table the Python scorer also asserts (`tests/pointer_matcher_cases.json`,
//! `scripts/honey_proxy_score.py` `match_pointer`): the scorer's pointer label must be the trainer's.

use super::super::connected_farsignal::matcher::{find, Pointing, Reason};
use serde_json::Value;

/// A table stream: a string as is, an integer as that many filler bytes, a repeat object expanded.
fn stream(parts: &Value) -> Vec<u8> {
    let piece = |part: &Value| match part {
        Value::Number(count) => vec![b'-'; count.as_u64().expect("count") as usize],
        Value::Object(repeat) => repeat["repeat"].as_str().expect("text").repeat(repeat["times"].as_u64().expect("times") as usize).into_bytes(),
        other => other.as_str().expect("text").as_bytes().to_vec(),
    };
    parts.as_array().expect("parts").iter().flat_map(piece).collect()
}

#[test]
fn the_matcher_gives_the_scorers_reason_and_distance_on_the_shared_table() {
    let cases: Vec<Value> = serde_json::from_str(include_str!("../../tests/pointer_matcher_cases.json")).expect("table");
    assert!(cases.len() >= 10);
    for case in cases {
        let (bytes, name) = (stream(&case["stream"]), case["name"].as_str().expect("name"));
        let number = |key: &str| case[key].as_u64().expect(key);
        let pointing = Pointing {
            n: number("n") as u8,
            shift: number("shift") as u8,
            reach: number("reach") as u32,
            decoy: false,
            add: true,
            open: false,
        };
        let (starts, keys) = (vec![false; bytes.len()], vec![0; bytes.len()]);
        let (pointer, reason) = *find(pointing, None, (&bytes, &starts, &keys), (7, true)).last().expect("one position");
        let want = match case["reason"].as_str().expect("reason") {
            "covered" => Reason::Covered,
            "none" => Reason::None,
            "near" => Reason::Near,
            _ => Reason::BeyondReach,
        };
        assert_eq!(reason, want, "{name}");
        // A beyond-reach walk stops without a pointer, so only covered rows carry a distance.
        assert_eq!(pointer.map(|p| p.distance), (reason == Reason::Covered).then(|| number("distance") as usize), "{name}");
    }
}
