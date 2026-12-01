use anyhow::{bail, Context, Result};
use hexweave::causal::Decoder;
use hexweave::config::Config;
use std::path::Path;

mod causal_cli;

const USAGE: &str = "hexweave plan --config <path>\nhexweave smoke [--steps 4] [--seed 7]\nhexweave causal plan\nhexweave train --config <core-run.json>\nhexweave complete --config <core-run.json> --checkpoint <aNNNNNNNNNNNN> --prompt <text>|--prompt-file <path> [--max-new-bytes 160] [--top-p P [--temperature 1.0] [--seed 0]] [--trace-bytes 0..16] [--feedback generated|prompt-only] [--quantize-audit]\nhexweave reach --config <core-run.json> --checkpoint <aNNNNNNNNNNNN> [--spans 32]
hexweave probe-rotation --config <core-run.json> --checkpoint <aNNNNNNNNNNNN> [--positions 4096]
hexweave probe-attention --config <core-run.json> --checkpoint <aNNNNNNNNNNNN> [--positions 256] [--out <file.json>]
hexweave probe-interference --config <core-run.json> --checkpoint <aNNNNNNNNNNNN> --mined <mined-anchors.bin> [--waves 64] [--seed 1] [--out <file.json>]
hexweave score --config <core-run.json> --checkpoint <aNNNNNNNNNNNN> --input <pairs.jsonl> [--preamble-file <path>]";

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let value = match args.first().map(String::as_str) {
        Some("plan") => plan(&args[1..])?,
        Some("smoke") => smoke(&args[1..])?,
        Some("causal") => causal_cli::execute(&args[1..])?,
        Some("help" | "--help" | "-h") | None => {
            println!("{USAGE}");
            return Ok(());
        }
        Some("train") => train(&args[1..])?,
        Some("complete") => complete(&args[1..])?,
        Some("reach") => reach(&args[1..])?,
        Some("probe-rotation") => probe_rotation(&args[1..])?,
        Some("probe-attention") => return probe_attention(&args[1..]),
        Some("probe-interference") => return probe_interference(&args[1..]),
        Some("score") => score(&args[1..])?,
        Some(command) => bail!("unknown command {command:?}\n{USAGE}"),
    };
    println!("{}", serde_json::to_string_pretty(&value)?);
    Ok(())
}

fn complete(args: &[String]) -> Result<serde_json::Value> {
    let (mut config, mut checkpoint, mut prompt, mut limit) = (None, None, None, None);
    let (mut trace, mut feedback) = (None, None);
    let (mut top_p, mut temperature, mut seed) = (None, None, None);
    let (mut quantize, mut prompt_file) = (false, None);
    let mut at = 0;
    while at < args.len() {
        if args[at] == "--quantize-audit" {
            if quantize {
                bail!("duplicate quantize-audit option");
            }
            quantize = true;
            at += 1;
            continue;
        }
        let pair = args
            .get(at..at + 2)
            .context("each complete option needs a value")?;
        at += 2;
        match pair[0].as_str() {
            "--config" if config.is_none() => config = Some(pair[1].as_str()),
            "--checkpoint" if checkpoint.is_none() => checkpoint = Some(pair[1].as_str()),
            "--prompt" if prompt.is_none() && prompt_file.is_none() => prompt = Some(pair[1].as_str()),
            "--prompt-file" if prompt.is_none() && prompt_file.is_none() => {
                prompt_file = Some(pair[1].as_str())
            }
            "--max-new-bytes" if limit.is_none() => {
                limit = Some(
                    pair[1]
                        .parse::<usize>()
                        .context("max-new-bytes must be a positive integer")?,
                )
            }
            "--trace-bytes" if trace.is_none() => {
                trace = Some(
                    pair[1]
                        .parse::<usize>()
                        .context("trace-bytes must be an integer in 0..=16")?,
                );
            }
            "--feedback" if feedback.is_none() => {
                feedback = Some(match pair[1].as_str() {
                    "generated" => true,
                    "prompt-only" => false,
                    _ => bail!("feedback must be generated or prompt-only"),
                });
            }
            "--top-p" if top_p.is_none() => {
                top_p = Some(pair[1].parse::<f64>().context("top-p must be a number")?)
            }
            "--temperature" if temperature.is_none() => {
                temperature = Some(
                    pair[1]
                        .parse::<f64>()
                        .context("temperature must be a number")?,
                )
            }
            "--seed" if seed.is_none() => {
                seed = Some(
                    pair[1]
                        .parse::<u64>()
                        .context("seed must be an unsigned integer")?,
                )
            }
            flag => bail!("unknown or duplicate complete option {flag:?}"),
        }
    }
    // A prompt file supplies the whole prompt as raw bytes (valid UTF-8; may hold 0x03 and newlines).
    let file_text = prompt_file
        .map(|path| {
            let bytes = std::fs::read(path).context("cannot read the prompt file")?;
            String::from_utf8(bytes).context("the prompt file must be valid UTF-8")
        })
        .transpose()?;
    let prompt = prompt.or(file_text.as_deref());
    let (Some(config), Some(checkpoint), Some(prompt)) = (config, checkpoint, prompt) else {
        bail!("expected complete --config <path> --checkpoint <name> --prompt <text>|--prompt-file <path>");
    };
    let decoder = match top_p {
        Some(top_p) => Decoder::Nucleus {
            temperature: temperature.unwrap_or(1.0),
            top_p,
            seed: seed.unwrap_or(0),
        },
        None if temperature.is_some() || seed.is_some() => {
            bail!("temperature and seed apply only with --top-p")
        }
        None => Decoder::Greedy,
    };
    hexweave::causal::complete_audit(
        Path::new(config),
        checkpoint,
        prompt,
        limit.unwrap_or(160),
        trace.unwrap_or(0),
        feedback.unwrap_or(true),
        quantize,
        decoder,
    )
}

fn reach(args: &[String]) -> Result<serde_json::Value> {
    let (mut config, mut checkpoint, mut spans) = (None, None, None);
    for pair in args.chunks(2) {
        match (pair[0].as_str(), pair.get(1)) {
            ("--config", Some(value)) if config.is_none() => config = Some(value),
            ("--checkpoint", Some(value)) if checkpoint.is_none() => checkpoint = Some(value),
            ("--spans", Some(value)) if spans.is_none() => {
                spans = Some(value.parse().context("invalid spans")?)
            }
            _ => bail!("expected reach --config <path> --checkpoint <name> [--spans N]"),
        }
    }
    let config = config.context("reach needs --config")?;
    let checkpoint = checkpoint.context("reach needs --checkpoint")?;
    hexweave::causal::context_reach(Path::new(config), checkpoint, spans.unwrap_or(32))
}

fn probe_rotation(args: &[String]) -> Result<serde_json::Value> {
    let (mut config, mut checkpoint, mut positions) = (None, None, None);
    for pair in args.chunks(2) {
        match (pair[0].as_str(), pair.get(1)) {
            ("--config", Some(value)) if config.is_none() => config = Some(value),
            ("--checkpoint", Some(value)) if checkpoint.is_none() => checkpoint = Some(value),
            ("--positions", Some(value)) if positions.is_none() => {
                positions = Some(value.parse().context("invalid positions")?)
            }
            _ => {
                bail!("expected probe-rotation --config <path> --checkpoint <name> [--positions N]")
            }
        }
    }
    let config = config.context("probe-rotation needs --config")?;
    let checkpoint = checkpoint.context("probe-rotation needs --checkpoint")?;
    hexweave::causal::probe_rotation(Path::new(config), checkpoint, positions.unwrap_or(4096))
}

/// Runs the attention probe, writes its JSON to `--out` when given (else prints it) and prints
/// the compact table.
fn probe_attention(args: &[String]) -> Result<()> {
    let (mut config, mut checkpoint, mut positions, mut out) = (None, None, None, None);
    for pair in args.chunks(2) {
        match (pair[0].as_str(), pair.get(1)) {
            ("--config", Some(value)) if config.is_none() => config = Some(value),
            ("--checkpoint", Some(value)) if checkpoint.is_none() => checkpoint = Some(value),
            ("--out", Some(value)) if out.is_none() => out = Some(value),
            ("--positions", Some(value)) if positions.is_none() => {
                positions = Some(value.parse().context("invalid positions")?)
            }
            _ => bail!(
                "expected probe-attention --config <path> --checkpoint <name> [--positions N] [--out <file.json>]"
            ),
        }
    }
    let config = config.context("probe-attention needs --config")?;
    let checkpoint = checkpoint.context("probe-attention needs --checkpoint")?;
    let report = hexweave::causal::probe_attention(
        Path::new(config),
        checkpoint,
        positions.unwrap_or(256),
    )?;
    let json = serde_json::to_string_pretty(&report)?;
    match out {
        Some(path) => std::fs::write(path, json).with_context(|| format!("write {path}"))?,
        None => println!("{json}"),
    }
    println!("{}", hexweave::causal::attention_table(&report));
    Ok(())
}

/// Runs the interference probe, writes its JSON to `--out` when given (else prints it) and
/// prints the compact table.
fn probe_interference(args: &[String]) -> Result<()> {
    let (mut config, mut checkpoint, mut mined, mut out) = (None, None, None, None);
    let (mut waves, mut seed) = (None, None);
    for pair in args.chunks(2) {
        match (pair[0].as_str(), pair.get(1)) {
            ("--config", Some(value)) if config.is_none() => config = Some(value),
            ("--checkpoint", Some(value)) if checkpoint.is_none() => checkpoint = Some(value),
            ("--mined", Some(value)) if mined.is_none() => mined = Some(value),
            ("--out", Some(value)) if out.is_none() => out = Some(value),
            ("--waves", Some(value)) if waves.is_none() => {
                waves = Some(value.parse().context("invalid waves")?)
            }
            ("--seed", Some(value)) if seed.is_none() => {
                seed = Some(value.parse().context("invalid seed")?)
            }
            _ => bail!("expected probe-interference --config <path> --checkpoint <name> --mined <path> [--waves N] [--seed N] [--out <file.json>]"),
        }
    }
    let config = config.context("probe-interference needs --config")?;
    let checkpoint = checkpoint.context("probe-interference needs --checkpoint")?;
    let mined = mined.context("probe-interference needs --mined")?;
    let report = hexweave::causal::probe_interference(
        Path::new(config),
        checkpoint,
        waves.unwrap_or(64),
        seed.unwrap_or(1),
        Path::new(mined),
    )?;
    let json = serde_json::to_string_pretty(&report)?;
    match out {
        Some(path) => std::fs::write(path, json).with_context(|| format!("write {path}"))?,
        None => println!("{json}"),
    }
    println!("{}", hexweave::causal::interference_table(&report));
    Ok(())
}

fn score(args: &[String]) -> Result<serde_json::Value> {
    let (mut config, mut checkpoint, mut input, mut preamble) = (None, None, None, None);
    for pair in args.chunks(2) {
        match (pair[0].as_str(), pair.get(1)) {
            ("--config", Some(value)) if config.is_none() => config = Some(value),
            ("--checkpoint", Some(value)) if checkpoint.is_none() => checkpoint = Some(value),
            ("--input", Some(value)) if input.is_none() => input = Some(value),
            ("--preamble-file", Some(value)) if preamble.is_none() => preamble = Some(value),
            _ => bail!(
                "expected score --config <path> --checkpoint <name> --input <pairs.jsonl> [--preamble-file <path>]"
            ),
        }
    }
    let config = config.context("score needs --config")?;
    let checkpoint = checkpoint.context("score needs --checkpoint")?;
    let input = input.context("score needs --input")?;
    hexweave::causal::score_pairs(
        Path::new(config),
        checkpoint,
        Path::new(input),
        preamble.map(|path| Path::new(path.as_str())),
    )
}

fn train(args: &[String]) -> Result<serde_json::Value> {
    if args.len() != 2 || args[0] != "--config" {
        bail!("expected train --config <path>");
    }
    hexweave::causal::train(Path::new(&args[1]))
}

fn plan(args: &[String]) -> Result<serde_json::Value> {
    if args.len() != 2 || args[0] != "--config" {
        bail!("expected plan --config <path>");
    }
    let config = Config::load(Path::new(&args[1]))?;
    Ok(serde_json::to_value(config.estimate()?)?)
}

fn smoke(args: &[String]) -> Result<serde_json::Value> {
    let (mut steps, mut seed) = (4_usize, 7_u64);
    let (mut seen_steps, mut seen_seed) = (false, false);
    for pair in args.chunks(2) {
        if pair.len() != 2 {
            bail!("each smoke option needs a value");
        }
        match pair[0].as_str() {
            "--steps" if !seen_steps => {
                steps = pair[1]
                    .parse()
                    .context("steps must be a positive integer")?;
                seen_steps = true;
            }
            "--seed" if !seen_seed => {
                seed = pair[1]
                    .parse()
                    .context("seed must be an unsigned integer")?;
                seen_seed = true;
            }
            flag => bail!("unknown or duplicate smoke option {flag:?}"),
        }
    }
    if !(1..=16).contains(&steps) {
        bail!("smoke steps must be in 1..=16");
    }
    hexweave::smoke::run_smoke(steps, seed)
}
