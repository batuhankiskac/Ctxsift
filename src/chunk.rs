//! Line-based chunking. See docs/SPEC.md, section "chunk".
use crate::Chunk;

pub fn chunk(text: &str, max_tokens: usize, first_line: usize) -> Vec<Chunk> {
    let _ = (text, max_tokens, first_line);
    todo!()
}
