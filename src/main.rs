//! Command line entry point. See docs/SPEC.md, section "main".
use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use ctxsift::Config;
use ctxsift::hook;
use ctxsift::reduce::{self, Source};
use ctxsift::score::{LexicalScorer, RerankClient, Scorer};

/// Seconds the rerank endpoint may take before the reduction falls back to lexical scores.
const RERANK_TIMEOUT_SECS: u64 = 20;

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let code = match args.first().map(String::as_str) {
        Some("hook") => run_hook(),
        Some("reduce") => run_reduce(&args[1..]),
        Some("version") => {
            println!("{}", env!("CARGO_PKG_VERSION"));
            0
        }
        _ => {
            print_usage();
            2
        }
    };
    ExitCode::from(code)
}

/// Runs the PostToolUse hook. Always exits 0 and never writes to stdout on failure.
fn run_hook() -> u8 {
    let input = match read_stdin() {
        Ok(input) => input,
        Err(err) => {
            eprintln!("ctxsift: cannot read stdin: {err}");
            return 0;
        }
    };

    // A broken hook must not break the agent, so a panic is contained here as well.
    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let cfg = Config::from_env();
        let scorer = make_scorer(&cfg);
        hook::handle(&input, &cfg, &*scorer)
    }));

    match outcome {
        Ok(Ok(Some(json))) => {
            if let Err(err) = emit(&json) {
                eprintln!("ctxsift: cannot write the hook output: {err}");
            }
        }
        Ok(Ok(None)) => {}
        Ok(Err(err)) => eprintln!("ctxsift: {err:#}"),
        Err(_) => eprintln!("ctxsift: the hook failed unexpectedly"),
    }
    0
}

fn run_reduce(args: &[String]) -> u8 {
    let parsed = match parse_reduce_args(args) {
        Ok(parsed) => parsed,
        Err(message) => {
            eprintln!("ctxsift: {message}");
            print_usage();
            return 2;
        }
    };

    let mut cfg = Config::from_env();
    if let Some(budget) = parsed.budget {
        cfg.budget_tokens = budget;
    }
    if let Some(threshold) = parsed.threshold {
        cfg.threshold_tokens = threshold;
    }
    let scorer = make_scorer(&cfg);

    let (raw, source) = match &parsed.file {
        Some(path) => match std::fs::read_to_string(path) {
            Ok(raw) => (
                raw,
                Source::File {
                    path: path.clone(),
                    start_line: 1,
                },
            ),
            Err(err) => {
                eprintln!("ctxsift: cannot read {}: {err}", path.display());
                return 1;
            }
        },
        None => match read_stdin() {
            Ok(raw) => (raw, Source::Output),
            Err(err) => {
                eprintln!("ctxsift: cannot read stdin: {err}");
                return 1;
            }
        },
    };

    match reduce::reduce(&raw, &parsed.query, &source, &cfg, &*scorer) {
        Ok(reduced) => match emit(&reduced.text) {
            Ok(()) => 0,
            Err(err) => {
                eprintln!("ctxsift: cannot write the output: {err}");
                1
            }
        },
        Err(err) => {
            eprintln!("ctxsift: {err:#}");
            1
        }
    }
}

/// The model scorer when a rerank server is configured, the lexical scorer otherwise.
fn make_scorer(cfg: &Config) -> Box<dyn Scorer> {
    match &cfg.rerank_url {
        Some(url) => Box::new(RerankClient {
            url: url.clone(),
            model: cfg.rerank_model.clone(),
            timeout_secs: RERANK_TIMEOUT_SECS,
        }),
        None => Box::new(LexicalScorer),
    }
}

fn read_stdin() -> std::io::Result<String> {
    let mut bytes = Vec::new();
    std::io::stdin().read_to_end(&mut bytes)?;
    // Invalid UTF-8 is not a reason to fail: replace the offending bytes instead.
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}

/// Writes `text` and makes sure the output ends with a newline.
fn emit(text: &str) -> std::io::Result<()> {
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    out.write_all(text.as_bytes())?;
    if !text.ends_with('\n') {
        out.write_all(b"\n")?;
    }
    out.flush()
}

fn print_usage() {
    eprintln!("usage: ctxsift hook");
    eprintln!("       ctxsift reduce --query Q [--file PATH] [--budget N] [--threshold N]");
    eprintln!("       ctxsift version");
}

#[derive(Debug, Default, PartialEq, Eq)]
struct ReduceArgs {
    query: String,
    file: Option<PathBuf>,
    budget: Option<usize>,
    threshold: Option<usize>,
}

/// Hand-rolled parsing of `reduce --query Q [--file PATH] [--budget N] [--threshold N]`.
/// Accepts both `--flag value` and `--flag=value`.
fn parse_reduce_args(args: &[String]) -> Result<ReduceArgs, String> {
    let mut parsed = ReduceArgs::default();
    let mut query: Option<String> = None;
    let mut index = 0usize;

    while index < args.len() {
        let arg = args[index].as_str();
        let (flag, inline) = match arg.split_once('=') {
            Some((name, value)) if name.starts_with("--") => (name, Some(value.to_string())),
            _ => (arg, None),
        };
        if !matches!(flag, "--query" | "--file" | "--budget" | "--threshold") {
            return Err(format!("unknown argument: {arg}"));
        }

        let value = match inline {
            Some(value) => value,
            None => {
                index += 1;
                args.get(index).cloned().ok_or_else(|| format!("missing value for {flag}"))?
            }
        };

        match flag {
            "--file" => parsed.file = Some(PathBuf::from(value)),
            "--budget" => parsed.budget = Some(parse_number(&value, flag)?),
            "--threshold" => parsed.threshold = Some(parse_number(&value, flag)?),
            // Only "--query" is left, unknown flags were rejected above.
            _ => query = Some(value),
        }
        index += 1;
    }

    parsed.query = query.ok_or("missing --query")?;
    Ok(parsed)
}

fn parse_number(value: &str, flag: &str) -> Result<usize, String> {
    value
        .trim()
        .parse::<usize>()
        .map_err(|_| format!("{flag} expects a number, got {value:?}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn args(items: &[&str]) -> Vec<String> {
        items.iter().map(|item| item.to_string()).collect()
    }

    #[test]
    fn parses_the_documented_flags() {
        let parsed = parse_reduce_args(&args(&[
            "--query",
            "why did it fail",
            "--file",
            "a.log",
            "--budget",
            "900",
            "--threshold",
            "4000",
        ]))
        .unwrap();

        assert_eq!(
            parsed,
            ReduceArgs {
                query: "why did it fail".to_string(),
                file: Some(PathBuf::from("a.log")),
                budget: Some(900),
                threshold: Some(4000),
            }
        );
    }

    #[test]
    fn flags_are_optional_except_the_query() {
        let parsed = parse_reduce_args(&args(&["--query", "q"])).unwrap();
        assert_eq!(parsed.query, "q");
        assert_eq!(parsed.file, None);
        assert_eq!(parsed.budget, None);
        assert_eq!(parsed.threshold, None);
    }

    #[test]
    fn accepts_the_equals_form() {
        let parsed = parse_reduce_args(&args(&["--query=a=b", "--budget=12"])).unwrap();
        assert_eq!(parsed.query, "a=b");
        assert_eq!(parsed.budget, Some(12));
    }

    #[test]
    fn rejects_bad_arguments() {
        assert!(parse_reduce_args(&args(&[])).is_err(), "the query is required");
        assert!(parse_reduce_args(&args(&["--query"])).is_err(), "the query value is required");
        assert!(parse_reduce_args(&args(&["--file", "a.log"])).is_err(), "the query is required");
        assert!(parse_reduce_args(&args(&["--query", "q", "--budget", "lots"])).is_err());
        assert!(parse_reduce_args(&args(&["--query", "q", "--nope", "1"])).is_err());
        assert!(parse_reduce_args(&args(&["positional"])).is_err());
    }

    #[test]
    fn version_comes_from_the_crate() {
        assert!(!env!("CARGO_PKG_VERSION").is_empty());
        assert!(env!("CARGO_PKG_VERSION").starts_with("0.1"));
    }
}
