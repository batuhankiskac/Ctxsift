//! Chunk selection and rendering. See docs/SPEC.md, section "select".
use std::cmp::Ordering;

use crate::est_tokens;
use crate::types::Chunk;

/// Words that mark a chunk as worth keeping even when it scores low.
const ERROR_WORDS: [&str; 8] = [
    "error",
    "failed",
    "failure",
    "panic",
    "panicked",
    "exception",
    "traceback",
    "fatal",
];

pub fn select(chunks: &[Chunk], scores: &[f32], budget_tokens: usize, always: &[usize]) -> Vec<usize> {
    let n = chunks.len();
    let mut taken = vec![false; n];
    let mut used = 0usize;

    for &index in always {
        if index >= n || taken[index] {
            continue;
        }
        if try_take(&mut used, est_tokens(&chunks[index].text), budget_tokens) {
            taken[index] = true;
        }
    }

    let score_of = |index: usize| scores.get(index).copied().unwrap_or(f32::NEG_INFINITY);
    let mut order: Vec<usize> = (0..n).filter(|&index| !taken[index]).collect();
    order.sort_by(|&a, &b| rank(a, score_of(a), b, score_of(b)));
    for index in order {
        if try_take(&mut used, est_tokens(&chunks[index].text), budget_tokens) {
            taken[index] = true;
        }
    }

    (0..n).filter(|&index| taken[index]).collect()
}

/// Adds `cost` to `used` when the result stays within `budget`.
fn try_take(used: &mut usize, cost: usize, budget: usize) -> bool {
    let next = used.saturating_add(cost);
    if next <= budget {
        *used = next;
        true
    } else {
        false
    }
}

/// Pick order: highest score first, NaN last, ties by lower index.
fn rank(a: usize, a_score: f32, b: usize, b_score: f32) -> Ordering {
    match (a_score.is_nan(), b_score.is_nan()) {
        (true, true) => a.cmp(&b),
        (true, false) => Ordering::Greater,
        (false, true) => Ordering::Less,
        (false, false) => b_score
            .partial_cmp(&a_score)
            .unwrap_or(Ordering::Equal)
            .then_with(|| a.cmp(&b)),
    }
}

pub fn error_chunks(chunks: &[Chunk]) -> Vec<usize> {
    chunks
        .iter()
        .enumerate()
        .filter(|(_, chunk)| {
            let lower = chunk.text.to_lowercase();
            lower
                .split(|c: char| !(c.is_alphanumeric() || c == '_'))
                .any(|word| ERROR_WORDS.contains(&word))
        })
        .map(|(index, _)| index)
        .collect()
}

pub fn render(chunks: &[Chunk], selected: &[usize], total_lines: usize, header: &str) -> String {
    let mut lines: Vec<String> = Vec::new();
    lines.push(header.to_string());

    let mut indices: Vec<usize> = selected.iter().copied().filter(|&index| index < chunks.len()).collect();
    indices.sort_unstable();
    indices.dedup();

    let Some(first) = chunks.first() else {
        return lines.join("\n");
    };

    let mut next_line = first.start_line;
    for &index in &indices {
        let chunk = &chunks[index];
        if chunk.start_line > next_line {
            lines.push(omitted(next_line, chunk.start_line - 1));
        }
        for (offset, line) in chunk.text.split('\n').enumerate() {
            lines.push(format!("{}\t{}", chunk.start_line + offset, line));
        }
        next_line = chunk.end_line + 1;
    }
    if next_line <= total_lines {
        lines.push(omitted(next_line, total_lines));
    }

    lines.join("\n")
}

fn omitted(start: usize, end: usize) -> String {
    if end <= start {
        format!("… [line {start} omitted]")
    } else {
        format!("… [lines {start}-{end} omitted]")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chunk(start_line: usize, end_line: usize, text: &str) -> Chunk {
        Chunk {
            start_line,
            end_line,
            text: text.to_string(),
        }
    }

    #[test]
    fn select_takes_always_first() {
        let chunks = [chunk(1, 1, "aaaa"), chunk(2, 2, "bbbb"), chunk(3, 3, "cccc")];
        let scores = [3.0, 2.0, 1.0];
        // `always` wins over the score order, the rest fills the remaining budget.
        assert_eq!(select(&chunks, &scores, 2, &[2]), vec![0, 2]);
        assert_eq!(select(&chunks, &scores, 1, &[2]), vec![2]);
        assert_eq!(select(&chunks, &scores, 0, &[2]), Vec::<usize>::new());
    }

    #[test]
    fn select_skips_out_of_range_and_duplicate_always() {
        let chunks = [chunk(1, 1, "aaaa"), chunk(2, 2, "bbbb")];
        let scores = [1.0, 2.0];
        assert_eq!(select(&chunks, &scores, 1, &[0, 0, 99]), vec![0]);
        assert_eq!(select(&chunks, &scores, 4, &[1, 0]), vec![0, 1]);
    }

    #[test]
    fn select_orders_by_score_then_index() {
        let chunks = [chunk(1, 1, "aa"), chunk(2, 2, "bb"), chunk(3, 3, "cc")];
        let scores = [0.5, 0.5, 0.5];
        assert_eq!(select(&chunks, &scores, 1, &[]), vec![0]);
        assert_eq!(select(&chunks, &scores, 2, &[]), vec![0, 1]);

        let scores = [f32::NAN, 0.0, f32::NAN];
        assert_eq!(select(&chunks, &scores, 1, &[]), vec![1]);
    }

    #[test]
    fn select_skips_oversized_and_keeps_smaller_later() {
        let chunks = [chunk(1, 1, "aaaaaaaa"), chunk(2, 2, "b"), chunk(3, 3, "cc")];
        let scores = [10.0, 1.0, 0.5];
        // The 2-token chunk does not fit, so the smaller ones are tried and taken.
        assert_eq!(select(&chunks, &scores, 1, &[]), vec![1]);
        assert_eq!(select(&chunks, &scores, 3, &[]), vec![0, 1]);
    }

    #[test]
    fn select_treats_missing_scores_as_lowest() {
        let chunks = [chunk(1, 1, "aa"), chunk(2, 2, "bb")];
        assert_eq!(select(&chunks, &[], 1, &[]), vec![0]);
        assert_eq!(select(&chunks, &[f32::NAN], 1, &[]), vec![1]);
    }

    #[test]
    fn error_chunks_matches_whole_words() {
        let chunks = [
            chunk(1, 1, "all good here"),
            chunk(2, 2, "Error: File not found"),
            chunk(3, 3, "the parser_errors are noisy"),
            chunk(4, 4, "thread 'main' panicked at src/main.rs"),
            chunk(5, 5, "Traceback (most recent call last):"),
            chunk(6, 6, "not really failing either"),
        ];
        assert_eq!(error_chunks(&chunks), vec![1, 3, 4]);
    }

    #[test]
    fn render_marks_omitted_ranges() {
        let chunks = [chunk(1, 2, "a\nb"), chunk(3, 3, "c"), chunk(4, 5, "d\ne")];
        assert_eq!(render(&chunks, &[2], 5, "H"), "H\n… [lines 1-3 omitted]\n4\td\n5\te");
        assert_eq!(render(&chunks, &[1, 2], 5, "H"), "H\n… [lines 1-2 omitted]\n3\tc\n4\td\n5\te");
        assert_eq!(render(&chunks, &[0, 2], 5, "H"), "H\n1\ta\n2\tb\n… [line 3 omitted]\n4\td\n5\te");
    }

    #[test]
    fn render_with_nothing_selected() {
        let chunks = [chunk(1, 3, "a\nb\nc")];
        assert_eq!(render(&chunks, &[], 3, "H"), "H\n… [lines 1-3 omitted]");
        assert_eq!(render(&chunks, &[], 1, "H"), "H\n… [line 1 omitted]");
        assert_eq!(render(&chunks, &[0], 9, "H"), "H\n1\ta\n2\tb\n3\tc\n… [lines 4-9 omitted]");
    }

    #[test]
    fn render_handles_out_of_range_indices() {
        let chunks = [chunk(1, 1, "a"), chunk(2, 2, "b")];
        assert_eq!(render(&chunks, &[1, 1, 7], 2, "H"), "H\n… [line 1 omitted]\n2\tb");
    }
}
