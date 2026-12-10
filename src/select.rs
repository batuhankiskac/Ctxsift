//! Chunk selection and rendering. See docs/SPEC.md, section "select".
use crate::Chunk;

pub fn select(chunks: &[Chunk], scores: &[f32], budget_tokens: usize, always: &[usize]) -> Vec<usize> {
    let _ = (chunks, scores, budget_tokens, always);
    todo!()
}

pub fn error_chunks(chunks: &[Chunk]) -> Vec<usize> {
    let _ = chunks;
    todo!()
}

pub fn render(chunks: &[Chunk], selected: &[usize], total_lines: usize, header: &str) -> String {
    let _ = (chunks, selected, total_lines, header);
    todo!()
}
