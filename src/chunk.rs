//! Line-based chunking. See docs/SPEC.md, section "chunk".
use crate::types::{Chunk, est_tokens};

pub fn chunk(text: &str, max_tokens: usize, first_line: usize) -> Vec<Chunk> {
    if text.is_empty() {
        return Vec::new();
    }
    let max_tokens = max_tokens.max(1);

    // A trailing newline terminates the last line, it does not start a new one.
    let mut lines: Vec<&str> = text.split('\n').collect();
    if text.ends_with('\n') {
        lines.pop();
    }

    let mut chunks: Vec<Chunk> = Vec::new();
    let mut cur_text = String::new();
    let mut cur_chars = 0usize;
    let mut cur_lines = 0usize;
    let mut cur_start = first_line;

    for (index, &line) in lines.iter().enumerate() {
        let line_no = first_line + index;
        let line_chars = line.chars().count();

        if cur_lines == 0 {
            // The first line is always taken, even when it alone exceeds the
            // budget: such a line is its own chunk and is never split.
            cur_start = line_no;
            cur_chars = line_chars;
            cur_text.clear();
            cur_text.push_str(line);
            cur_lines = 1;
            continue;
        }

        let candidate_chars = cur_chars + 1 + line_chars;
        if candidate_chars.div_ceil(4) > max_tokens {
            // Adding the line would exceed the budget: start a new chunk.
            push_chunk(&mut chunks, cur_start, cur_lines, std::mem::take(&mut cur_text));
            cur_start = line_no;
            cur_chars = line_chars;
            cur_text.push_str(line);
            cur_lines = 1;
            continue;
        }

        // Fits. A blank line also closes the chunk when it has already reached
        // half of the budget; the blank line itself stays in that chunk.
        if line.trim().is_empty() && est_tokens(&cur_text).saturating_mul(2) >= max_tokens {
            cur_text.push('\n');
            cur_text.push_str(line);
            cur_lines += 1;
            push_chunk(&mut chunks, cur_start, cur_lines, std::mem::take(&mut cur_text));
            cur_lines = 0;
            continue;
        }

        cur_chars = candidate_chars;
        cur_text.push('\n');
        cur_text.push_str(line);
        cur_lines += 1;
    }

    push_chunk(&mut chunks, cur_start, cur_lines, cur_text);
    chunks
}

fn push_chunk(out: &mut Vec<Chunk>, start_line: usize, lines: usize, text: String) {
    if lines == 0 {
        return;
    }
    out.push(Chunk { start_line, end_line: start_line + lines - 1, text });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn texts(chunks: &[Chunk]) -> Vec<&str> {
        chunks.iter().map(|chunk| chunk.text.as_str()).collect()
    }

    #[test]
    fn empty_text_gives_no_chunks() {
        assert!(chunk("", 100, 1).is_empty());
    }

    #[test]
    fn one_chunk_when_everything_fits() {
        let chunks = chunk("a\nb\nc", 100, 1);
        assert_eq!(chunks, vec![Chunk { start_line: 1, end_line: 3, text: "a\nb\nc".to_string() }]);
    }

    #[test]
    fn a_trailing_newline_adds_no_line() {
        let chunks = chunk("a\nb\nc\n", 100, 1);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].end_line, 3);
        assert_eq!(chunks[0].text, "a\nb\nc");
    }

    #[test]
    fn numbering_starts_at_first_line() {
        let chunks = chunk("a\nb", 100, 42);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].start_line, 42);
        assert_eq!(chunks[0].end_line, 43);
    }

    #[test]
    fn splits_when_the_next_line_does_not_fit() {
        let packed = chunk("aaaaaaaaaa\nbbbbbbbbbb", 6, 1);
        assert_eq!(texts(&packed), vec!["aaaaaaaaaa\nbbbbbbbbbb"]);

        let split = chunk("aaaaaaaaaa\nbbbbbbbbbb", 3, 1);
        assert_eq!(texts(&split), vec!["aaaaaaaaaa", "bbbbbbbbbb"]);
        assert_eq!(split[0].end_line, 1);
        assert_eq!(split[1].start_line, 2);
        assert_eq!(split[1].end_line, 2);
    }

    #[test]
    fn a_line_longer_than_the_budget_is_its_own_chunk() {
        let chunks = chunk("ab\nabcdefghij\ncd", 2, 1);
        assert_eq!(texts(&chunks), vec!["ab", "abcdefghij", "cd"]);
        assert_eq!(chunks[1].start_line, 2);
        assert_eq!(chunks[1].end_line, 2);
    }

    #[test]
    fn blank_line_closes_a_chunk_past_half_the_budget() {
        let chunks = chunk("aaaaaaa\n\nbbbb", 2, 1);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0], Chunk { start_line: 1, end_line: 2, text: "aaaaaaa\n".to_string() });
        assert_eq!(chunks[1], Chunk { start_line: 3, end_line: 3, text: "bbbb".to_string() });
    }

    #[test]
    fn blank_line_keeps_a_chunk_below_half_the_budget() {
        let chunks = chunk("aaaa\n\nbbbb", 10, 1);
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].text, "aaaa\n\nbbbb");
    }

    #[test]
    fn zero_budget_behaves_like_one() {
        let text = "aaaa\nbbbb\ncc";
        assert_eq!(chunk(text, 0, 1), chunk(text, 1, 1));
    }

    #[test]
    fn every_line_belongs_to_exactly_one_chunk() {
        let lines: Vec<String> = (0..40).map(|n| format!("line {n} {}", "x".repeat(n * 3))).collect();
        let text = lines.join("\n");
        let chunks = chunk(&text, 12, 1);
        assert!(!chunks.is_empty());

        let mut next = 1;
        for chunk in &chunks {
            assert_eq!(chunk.start_line, next);
            assert!(chunk.end_line >= chunk.start_line);
            let expected: Vec<&str> = lines[(chunk.start_line - 1)..chunk.end_line].iter().map(|s| s.as_str()).collect();
            assert_eq!(chunk.text, expected.join("\n"));
            if est_tokens(&chunk.text) > 12 {
                assert!(!chunk.text.contains('\n'), "only a single long line may exceed the budget");
            }
            next = chunk.end_line + 1;
        }
        assert_eq!(next, lines.len() + 1);
    }
}
