//! Integration tests for the `clean` and `chunk` sections of docs/SPEC.md.
//!
//! Written from the spec text and the public signatures only, so the assertions
//! describe required behaviour rather than any current implementation.

use ctxsift::clean::{clean, detect, Kind};
use ctxsift::chunk::chunk;
use ctxsift::{est_tokens, Chunk};

const ESC: char = '\u{1b}';
const BEL: char = '\u{7}';
const ELLIPSIS: char = '\u{2026}';

fn ch(start_line: usize, end_line: usize, text: &str) -> Chunk {
    Chunk { start_line, end_line, text: text.to_string() }
}

// ---------------------------------------------------------------- clean: ANSI

#[test]
fn clean_removes_csi_sequences() {
    // ESC [ params final-byte, final byte in 0x40..=0x7E.
    let sgr = format!("{ESC}[1;32mOK{ESC}[0m done");
    assert_eq!(clean(&sgr, Kind::Text, false), "OK done");

    // No parameters at all.
    let erase = format!("abc{ESC}[Kdef");
    assert_eq!(clean(&erase, Kind::Text, false), "abcdef");

    // Several sequences in a row, including a cursor move.
    let cursor = format!("{ESC}[2J{ESC}[Hcleared{ESC}[1m");
    assert_eq!(clean(&cursor, Kind::Text, false), "cleared");
}

#[test]
fn clean_removes_osc_sequences() {
    // OSC terminated by BEL.
    let bel = format!("before{ESC}]0;window title{BEL}after");
    assert_eq!(clean(&bel, Kind::Text, false), "beforeafter");

    // OSC terminated by ESC \ (string terminator).
    let st = format!("x{ESC}]8;;https://example.com{ESC}\\y");
    assert_eq!(clean(&st, Kind::Text, false), "xy");

    // Typical hyperlink wrapping: both the opener and the closer go away.
    let link = format!("{ESC}]8;;https://example.com{BEL}click here{ESC}]8;;{BEL}");
    assert_eq!(clean(&link, Kind::Text, false), "click here");
}

// ------------------------------------------------------ clean: line endings/CR

#[test]
fn clean_crlf_becomes_lf() {
    assert_eq!(clean("a\r\nb\r\nc", Kind::Text, false), "a\nb\nc");
    // Same in preserve_lines mode: CRLF must not survive as CR.
    assert_eq!(clean("a\r\nb", Kind::Text, true), "a\nb");
    assert!(!clean("a\r\nb\r\nc", Kind::Text, false).contains('\r'));
}

#[test]
fn clean_carriage_return_overwrite_keeps_last_segment_of_each_line() {
    let progress = "Downloading  10%\rDownloading 55%\rDownloading 100%\nDone";
    assert_eq!(clean(progress, Kind::Text, false), "Downloading 100%\nDone");

    // The overwrite is per line, not over the whole text.
    assert_eq!(clean("x\rX\ny\rY", Kind::Text, false), "X\nY");

    // CR handling happens after CRLF normalisation, so "\r\n" is a break, not an overwrite.
    assert_eq!(clean("first\rsecond\r\nthird", Kind::Text, false), "second\nthird");
}

// ------------------------------------------------------ clean: trailing spaces

#[test]
fn clean_trims_trailing_whitespace_on_every_line() {
    assert_eq!(clean("a   \nb\t\nc  \t ", Kind::Text, false), "a\nb\nc");
    assert_eq!(clean("a   \nb\t\nc  \t ", Kind::Text, true), "a\nb\nc");
    // Leading whitespace is not touched.
    assert_eq!(clean("  indented  ", Kind::Text, false), "  indented");
}

// --------------------------------------------------- clean: preserve_lines mode

#[test]
fn clean_preserve_lines_keeps_exact_line_count() {
    let input = "start\n\n\n\nstart\nstart\nstart\nmiddle   \n\nend";
    let out = clean(input, Kind::Text, true);
    let expected = "start\n\n\n\nstart\nstart\nstart\nmiddle\n\nend";

    // Nothing may be collapsed: no blank-run collapse and no repeated-run marker.
    assert_eq!(out, expected);
    assert_eq!(out.split('\n').count(), input.split('\n').count());

    // Whitespace-only lines become empty but survive as lines.
    let pad = "a   \n\n\t\nb";
    let padded = clean(pad, Kind::Text, true);
    assert_eq!(padded, "a\n\n\nb");
    assert_eq!(padded.split('\n').count(), pad.split('\n').count());
}

#[test]
fn clean_preserve_lines_treats_html_as_text() {
    // "an Html kind is treated as Text in this mode": no conversion, line count intact.
    let html = "<!DOCTYPE html>\n<html>\n<body><p>Hello</p>\n<p>World</p></body>\n</html>";
    assert_eq!(detect(html), Kind::Html);
    assert_eq!(clean(html, Kind::Html, true), html);
    assert_eq!(clean(html, Kind::Html, true).split('\n').count(), html.split('\n').count());
}

// ------------------------------------------------------------- clean: collapsing

#[test]
fn clean_collapses_runs_of_blank_lines() {
    // Runs of two or more blank lines become one; leading and trailing blanks go away.
    assert_eq!(clean("\n\n\nfirst\n\n\n\nsecond\n\n\n", Kind::Text, false), "first\n\nsecond");

    // A single blank line is kept as is.
    assert_eq!(clean("a\n\nb", Kind::Text, false), "a\n\nb");

    // No blank lines at all: nothing changes.
    assert_eq!(clean("a\nb\nc", Kind::Text, false), "a\nb\nc");
}

#[test]
fn clean_collapses_repeated_lines_with_exact_marker() {
    // Run of 5 -> first line, marker with N = 5 - 1 = 4.
    let five = "spam\nspam\nspam\nspam\nspam";
    let expected = format!("spam\n[{ELLIPSIS} previous line repeated 4 more times]");
    assert_eq!(clean(five, Kind::Text, false), expected);

    // Run of 3 -> N = 2.
    let three = "x\nx\nx";
    assert_eq!(
        clean(three, Kind::Text, false),
        format!("x\n[{ELLIPSIS} previous line repeated 2 more times]")
    );

    // A run of only 2 is untouched.
    assert_eq!(clean("y\ny", Kind::Text, false), "y\ny");

    // Runs collapse in place, surrounded by other lines.
    let mixed = "a\nlong\nlong\nlong\nb";
    assert_eq!(
        clean(mixed, Kind::Text, false),
        format!("a\nlong\n[{ELLIPSIS} previous line repeated 2 more times]\nb")
    );
}

#[test]
fn clean_collapses_blank_and_repeated_lines_together() {
    let input = "header\n====\n\n\n\nbody\nbody\nbody\nbody\n\nfooter";
    let expected = format!(
        "header\n====\n\nbody\n[{ELLIPSIS} previous line repeated 3 more times]\n\nfooter"
    );
    assert_eq!(clean(input, Kind::Text, false), expected);
}

// ------------------------------------------------------------------- clean: html

#[test]
fn detect_classifies_html_and_text() {
    assert_eq!(detect("<!DOCTYPE html><html><body>x</body></html>"), Kind::Html);
    // Leading whitespace is skipped before the doctype check, and the match is case-insensitive.
    assert_eq!(detect("   \n\t <!doctype HTML><p>x</p>"), Kind::Html);
    assert_eq!(detect("<html><head></head></html>"), Kind::Html);
    // "<body" / "<head" anywhere in the first 2000 bytes, any case.
    assert_eq!(detect("<BODY>hi</BODY>"), Kind::Html);
    assert_eq!(detect("some page text\n<head>t</head>"), Kind::Html);

    assert_eq!(detect("plain text\nwith two lines"), Kind::Text);
    assert_eq!(detect(""), Kind::Text);
    // "<html" only counts at the start.
    assert_eq!(detect("some text <html> later"), Kind::Text);
}

#[test]
fn detect_only_scans_the_first_2000_bytes() {
    let mut inside = "x".repeat(1990);
    inside.push_str("<body>");
    assert_eq!(detect(&inside), Kind::Html);

    let mut outside = "x".repeat(2000);
    outside.push_str("<body>");
    assert_eq!(detect(&outside), Kind::Text);
}

#[test]
fn clean_converts_html_to_visible_text() {
    let html = "<!DOCTYPE html>\n<html>\n<body>\n<h1>Quarterly Report</h1>\n\
                <p>The revenue grew by ten percent.</p>\n\
                <ul><li>North</li><li>South</li></ul>\n</body>\n</html>";
    assert_eq!(detect(html), Kind::Html);

    let out = clean(html, Kind::Html, false);
    let lower = out.to_lowercase();

    // Visible text survives.
    assert!(lower.contains("quarterly report"), "heading lost: {out:?}");
    assert!(lower.contains("revenue grew by ten percent"), "paragraph lost: {out:?}");
    assert!(lower.contains("north") && lower.contains("south"), "list items lost: {out:?}");

    // Markup is gone.
    assert!(!out.contains('<'), "angle brackets left: {out:?}");
    assert!(!lower.contains("<!doctype"), "doctype left: {out:?}");
    assert!(!lower.contains("<h1"), "tag left: {out:?}");
    assert!(!lower.contains("</p>"), "tag left: {out:?}");

    // No trailing newline, per the clean contract.
    assert!(!out.ends_with('\n'), "output has a trailing newline: {out:?}");
}

#[test]
fn clean_keeps_markup_when_kind_is_text() {
    // Step 5 only runs for Kind::Html; Text must not touch tags.
    let s = "<p>hi</p>";
    assert_eq!(clean(s, Kind::Text, false), "<p>hi</p>");
}

#[test]
fn clean_empty_input_is_empty() {
    assert_eq!(clean("", Kind::Text, false), "");
    assert_eq!(clean("", Kind::Html, false), "");
    assert_eq!(clean("", Kind::Text, true), "");
}

#[test]
fn clean_applies_the_steps_in_order() {
    // CRLF first, then ANSI, then CR overwrite, then the trailing trim.
    let input = format!("10%   \r50%{ESC}[K   \r100%  \r\nnext line\t  ");
    assert_eq!(clean(&input, Kind::Text, false), "100%\nnext line");

    // Trailing spaces introduced *after* the last CR still get trimmed.
    assert_eq!(clean("working  \rdone      ", Kind::Text, false), "done");
}

// ------------------------------------------------------------------ chunk: basics

#[test]
fn est_tokens_matches_spec() {
    assert_eq!(est_tokens(""), 0);
    assert_eq!(est_tokens("abcd"), 1);
    assert_eq!(est_tokens("abcde"), 2);
    assert_eq!(est_tokens("a\nb"), 1);
    // Chars, not bytes: 5 multi-byte chars are 5 chars.
    assert_eq!(est_tokens("\u{fc}\u{fc}\u{fc}\u{fc}\u{fc}"), 2);
}

#[test]
fn chunk_small_text_is_a_single_chunk() {
    let out = chunk("a\nb\nc", 100, 1);
    assert_eq!(out, vec![ch(1, 3, "a\nb\nc")]);
}

#[test]
fn chunk_numbers_lines_from_first_line() {
    let out = chunk("one\ntwo", 100, 42);
    assert_eq!(out, vec![ch(42, 43, "one\ntwo")]);

    let split = chunk("a\nb\nc\nd", 1, 7);
    assert_eq!(split[0].start_line, 7);
    assert_eq!(split.last().unwrap().end_line, 10);
    assert_partition("a\nb\nc\nd", 1, 7);
}

#[test]
fn chunk_keeps_a_line_that_exactly_reaches_max_tokens() {
    // "abcd\nefg" is 8 chars = 2 tokens == max_tokens, so it stays in one chunk.
    assert_eq!(chunk("abcd\nefg", 2, 1), vec![ch(1, 2, "abcd\nefg")]);

    // One char more (3 tokens) breaks the budget.
    assert_eq!(chunk("abcd\nefgh", 2, 1), vec![ch(1, 1, "abcd"), ch(2, 2, "efgh")]);
}

#[test]
fn chunk_long_line_is_its_own_unsplit_chunk() {
    let long = "x".repeat(400);
    let text = format!("short\n{long}\ntail");

    let out = chunk(&text, 4, 1);
    assert_eq!(out.len(), 3);
    assert_eq!(out[1], ch(2, 2, &long));
    assert_eq!(out[2], ch(3, 3, "tail"));
    assert_partition(&text, 4, 1);

    // A single over-long line is never split, even on its own.
    let only = chunk(&long, 1, 1);
    assert_eq!(only, vec![ch(1, 1, &long)]);
}

#[test]
fn chunk_empty_text_has_no_chunks() {
    assert!(chunk("", 10, 1).is_empty());
    assert!(chunk("", 0, 5).is_empty());
    assert!(chunk("", 1, 1).is_empty());
}

#[test]
fn chunk_max_tokens_zero_behaves_like_one() {
    let text = "alpha\nbeta\ngamma\ndelta\nepsilon";
    let zero = chunk(text, 0, 1);
    assert_eq!(zero, chunk(text, 1, 1));
    assert!(!zero.is_empty());
    assert_partition(text, 0, 1);
}

#[test]
fn chunk_trailing_newline_does_not_add_a_line() {
    assert_eq!(chunk("a\nb\n", 100, 1), chunk("a\nb", 100, 1));
    assert_eq!(chunk("a\nb\n", 100, 1), vec![ch(1, 2, "a\nb")]);
}

// -------------------------------------------------────────── chunk: blank-line break

#[test]
fn chunk_blank_line_ends_a_chunk_that_passed_half_of_max_tokens() {
    // Each line is 8 chars = 2 tokens; two lines are 17 chars = 5 tokens, past half of 8.
    // The blank line stays as the last line of the closed chunk.
    let text = "aaaaaaaa\nbbbbbbbb\n\ncccccccc\ndddddddd";
    let out = chunk(text, 8, 1);

    assert_eq!(out, vec![ch(1, 3, "aaaaaaaa\nbbbbbbbb\n"), ch(4, 5, "cccccccc\ndddddddd")]);
    assert_partition(text, 8, 1);
}

#[test]
fn chunk_blank_line_ends_a_chunk_at_exactly_half() {
    // "aaaaaaaa\nbbbb" is 13 chars = 4 tokens == half of 8: "at least half" includes it.
    let text = "aaaaaaaa\nbbbb\n\nnext";
    let out = chunk(text, 8, 1);

    assert_eq!(out, vec![ch(1, 3, "aaaaaaaa\nbbbb\n"), ch(4, 4, "next")]);
    assert_partition(text, 8, 1);
}

#[test]
fn chunk_blank_line_does_not_break_a_short_chunk() {
    // 3 tokens against a max of 100 is far below half, so the blank line is just a line.
    let text = "aaaa\n\nbbbb";
    let out = chunk(text, 100, 1);
    assert_eq!(out, vec![ch(1, 3, "aaaa\n\nbbbb")]);
    assert_partition(text, 100, 1);
}

// ------------------------------------------------------------- chunk: invariants

#[test]
fn chunk_partitions_cover_every_line_contiguously() {
    let text = "para one\nline\nline\n\nhead\n\n\nbody body body\n\n\n\nlast";
    for max_tokens in [1usize, 2, 3, 5, 8, 13, 40, 1000] {
        assert_partition(text, max_tokens, 1);
        assert_partition(text, max_tokens, 100);
    }

    let long = format!("short\n{}\ntail\n\n{}", "y".repeat(120), "z".repeat(9));
    for max_tokens in [1usize, 3, 7, 64] {
        assert_partition(&long, max_tokens, 1);
    }
}

/// Checks every spec invariant: numbering from `first_line`, order, contiguity,
/// full coverage, exact chunk text, and the token budget for multi-line chunks.
fn assert_partition(text: &str, max_tokens: usize, first_line: usize) {
    let lines = input_lines(text);
    let chunks = chunk(text, max_tokens, first_line);
    let label = format!("chunk({text:?}, {max_tokens}, {first_line})");

    if lines.is_empty() {
        assert!(chunks.is_empty(), "{label}: empty text must give no chunks, got {chunks:?}");
        return;
    }
    assert!(!chunks.is_empty(), "{label}: non-empty text must give at least one chunk");

    let effective_max = max_tokens.max(1);
    let mut next_start = first_line;
    for (i, c) in chunks.iter().enumerate() {
        assert_eq!(c.start_line, next_start, "{label}: chunk {i} must start where the previous ended");
        assert!(c.end_line >= c.start_line, "{label}: chunk {i} ends before it starts");

        let from = c.start_line - first_line;
        let to = c.end_line - first_line + 1;
        assert!(to <= lines.len(), "{label}: chunk {i} runs past the last input line");
        assert_eq!(c.text, lines[from..to].join("\n"), "{label}: chunk {i} text must be its lines joined by \\n");

        // A chunk closed by a blank line keeps that blank as its trailing newline,
        // so the half-budget check only applies to chunks ending on a real line.
        if c.end_line > c.start_line && !c.text.ends_with('\n') {
            let used = est_tokens(&c.text);
            assert!(used <= effective_max, "{label}: multi-line chunk {i} uses {used} tokens > {effective_max}");
        }

        next_start = c.end_line + 1;
    }

    assert_eq!(
        next_start,
        first_line + lines.len(),
        "{label}: chunks must cover every line exactly once"
    );

    let rejoined = chunks.iter().map(|c| c.text.as_str()).collect::<Vec<_>>().join("\n");
    assert_eq!(rejoined, lines.join("\n"), "{label}: chunks must reconstruct the input");
}

/// Input lines as `chunk` sees them: split on '\n', with no extra line for a trailing newline.
fn input_lines(text: &str) -> Vec<&str> {
    let mut lines: Vec<&str> = text.split('\n').collect();
    if text.is_empty() {
        lines.clear();
    } else if text.ends_with('\n') {
        lines.pop();
    }
    lines
}
