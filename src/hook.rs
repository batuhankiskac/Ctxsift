//! Claude Code PostToolUse hook. See docs/SPEC.md, section "hook".
use crate::Config;
use crate::score::Scorer;

/// Returns the JSON to print on stdout, or None to leave the tool output unchanged.
pub fn handle(input: &str, cfg: &Config, scorer: &dyn Scorer) -> anyhow::Result<Option<String>> {
    let _ = (input, cfg, scorer);
    todo!()
}
