//! Rule-based cleanup. See docs/SPEC.md, section "clean".

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Html,
    Text,
}

/// A document marker within this many leading bytes makes the input HTML.
const PROBE_BYTES: usize = 2000;
/// Terminal width used when rendering HTML as plain text.
const HTML_WIDTH: usize = 120;

pub fn detect(input: &str) -> Kind {
    let head = input.trim_start();
    if starts_with_ci(head, "<!doctype html") || starts_with_ci(head, "<html") {
        return Kind::Html;
    }
    for marker in ["<body", "<head"] {
        if find_ci(input, marker).is_some_and(|at| at < PROBE_BYTES) {
            return Kind::Html;
        }
    }
    Kind::Text
}

/// `preserve_lines = true`: never add, remove or merge lines (used for file reads whose line numbers must stay valid).
pub fn clean(input: &str, kind: Kind, preserve_lines: bool) -> String {
    // 1. Normalise line endings.
    let normalised = if input.contains('\r') { input.replace("\r\n", "\n") } else { input.to_string() };

    // 2. Drop ANSI escape sequences.
    let stripped = strip_ansi(&normalised);

    // 3. Carriage-return overwrite: keep what follows the last '\r' of the line.
    // 4. Trim trailing whitespace on every line.
    let mut lines: Vec<String> = stripped.split('\n').map(clean_line).collect();

    if preserve_lines {
        let mut out = lines.join("\n");
        if out.ends_with('\n') {
            out.pop();
        }
        return out;
    }

    // 5. HTML to plain text, then step 4 again.
    if kind == Kind::Html {
        lines = html_to_text(&lines.join("\n"))
            .split('\n')
            .map(|line| line.trim_end().to_string())
            .collect();
    }

    // 6. Collapse runs of blank lines, then drop leading and trailing ones.
    let mut collapsed: Vec<&str> = Vec::with_capacity(lines.len());
    let mut blank_run = 0usize;
    for line in &lines {
        if line.trim().is_empty() {
            blank_run += 1;
            if blank_run == 1 {
                collapsed.push("");
            }
        } else {
            blank_run = 0;
            collapsed.push(line.as_str());
        }
    }
    let first = collapsed.iter().position(|line| !line.trim().is_empty()).unwrap_or(collapsed.len());
    let last = collapsed.iter().rposition(|line| !line.trim().is_empty()).map_or(first, |at| at + 1);
    let body = &collapsed[first..last];

    // 7. Collapse long runs of identical lines.
    let mut out: Vec<String> = Vec::with_capacity(body.len());
    let mut i = 0usize;
    while i < body.len() {
        let line = body[i];
        let mut end = i + 1;
        while end < body.len() && body[end] == line {
            end += 1;
        }
        let run = end - i;
        if run >= 3 && !line.trim().is_empty() {
            out.push(line.to_string());
            out.push(format!("[… previous line repeated {} more times]", run - 1));
        } else {
            out.extend(body[i..end].iter().map(|line| line.to_string()));
        }
        i = end;
    }
    out.join("\n")
}

/// Steps 3 and 4 for one line: everything after the last '\r', right-trimmed.
fn clean_line(line: &str) -> String {
    let visible = match line.rfind('\r') {
        Some(at) => &line[at + 1..],
        None => line,
    };
    visible.trim_end().to_string()
}

/// Removes CSI (`ESC [ …`, final byte 0x40..=0x7e) and OSC (`ESC ] …`, terminated
/// by BEL or ST) sequences. Sequences are assumed not to span lines; an escape
/// that starts no known sequence is dropped on its own.
fn strip_ansi(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = String::with_capacity(s.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == 0x1b {
            i += escape_len(&bytes[i..]).unwrap_or(1);
            continue;
        }
        match s[i..].chars().next() {
            Some(ch) => {
                out.push(ch);
                i += ch.len_utf8();
            }
            None => break,
        }
    }
    out
}

/// Byte length of the escape sequence starting at `rest[0]` (which is ESC).
fn escape_len(rest: &[u8]) -> Option<usize> {
    let next = *rest.get(1)?;
    match next {
        b'[' => {
            for (offset, &byte) in rest.iter().enumerate().skip(2) {
                if (0x40..=0x7e).contains(&byte) {
                    return Some(offset + 1);
                }
                if byte == b'\n' {
                    return None;
                }
            }
            None
        }
        b']' => {
            let mut offset = 2usize;
            while offset < rest.len() {
                match rest[offset] {
                    0x07 => return Some(offset + 1),
                    0x1b if rest.get(offset + 1) == Some(&b'\\') => return Some(offset + 2),
                    b'\n' => return None,
                    _ => offset += 1,
                }
            }
            None
        }
        _ => None,
    }
}

fn html_to_text(html: &str) -> String {
    match html2text::from_read(html.as_bytes(), HTML_WIDTH) {
        Ok(text) => text,
        Err(_) => html.to_string(),
    }
}

fn starts_with_ci(s: &str, prefix: &str) -> bool {
    let s = s.as_bytes();
    let prefix = prefix.as_bytes();
    s.len() >= prefix.len() && s[..prefix.len()].eq_ignore_ascii_case(prefix)
}

fn find_ci(haystack: &str, needle: &str) -> Option<usize> {
    let haystack = haystack.as_bytes();
    let needle = needle.as_bytes();
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|window| window.eq_ignore_ascii_case(needle))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_html_documents() {
        assert_eq!(detect("<!DOCTYPE html>\n<html><body>x</body></html>"), Kind::Html);
        assert_eq!(detect("  \n\t<HTML><head></head></HTML>"), Kind::Html);
        assert_eq!(detect("preamble <body class=\"x\">"), Kind::Html);
        assert_eq!(detect("just a log line with <b>markup</b>"), Kind::Text);
    }

    #[test]
    fn body_tag_after_the_probe_window_is_not_html() {
        assert_eq!(detect(&format!("{}<body>", "a".repeat(1999))), Kind::Html);
        assert_eq!(detect(&format!("{}<body>", "a".repeat(2000))), Kind::Text);
    }

    #[test]
    fn empty_input_is_empty() {
        assert_eq!(clean("", Kind::Text, false), "");
        assert_eq!(clean("", Kind::Html, false), "");
        assert_eq!(clean("", Kind::Text, true), "");
    }

    #[test]
    fn strips_ansi_and_trailing_whitespace() {
        assert_eq!(clean("a  \r\n\x1b[31mred\x1b[0m  \n", Kind::Text, false), "a\nred");
        assert_eq!(clean("\x1b[1;31mbold\x1b[m", Kind::Text, false), "bold");
    }

    #[test]
    fn strips_osc_sequences() {
        assert_eq!(clean("\x1b]0;window title\x07hello", Kind::Text, false), "hello");
        assert_eq!(clean("\x1b]8;;https://example.com\x1b\\link\x1b]8;;\x1b\\", Kind::Text, false), "link");
    }

    #[test]
    fn keeps_only_the_last_carriage_return_segment() {
        assert_eq!(clean("progress 10%\rprogress 20%\rdone\n", Kind::Text, false), "done");
        assert_eq!(clean("gone\r", Kind::Text, false), "");
    }

    #[test]
    fn a_lone_escape_is_dropped() {
        assert_eq!(clean("abc\x1b", Kind::Text, false), "abc");
        assert_eq!(clean("abc\x1b[12", Kind::Text, false), "abc[12");
    }

    #[test]
    fn preserve_lines_keeps_the_line_count() {
        assert_eq!(clean("\x1b[1mbold\x1b[0m\n\n\nx\n", Kind::Text, true), "bold\n\n\nx");
        assert_eq!(clean("<html><body><p>hi</p></body></html>", Kind::Html, true), "<html><body><p>hi</p></body></html>");
    }

    #[test]
    fn collapses_blank_runs_and_trims_them() {
        assert_eq!(clean("\n\na\n\n\n\nb\n\n\n", Kind::Text, false), "a\n\nb");
        assert_eq!(clean("   \n\t\n", Kind::Text, false), "");
        assert_eq!(clean("a\n\nb", Kind::Text, false), "a\n\nb");
    }

    #[test]
    fn collapses_repeated_lines() {
        assert_eq!(clean("x\nx\nx\nx", Kind::Text, false), "x\n[… previous line repeated 3 more times]");
        assert_eq!(clean("x\nx", Kind::Text, false), "x\nx");
        assert_eq!(
            clean("x\ny\nx\nx\nx", Kind::Text, false),
            "x\ny\nx\n[… previous line repeated 2 more times]"
        );
    }

    #[test]
    fn converts_html_to_text() {
        let out = clean("<html><body><p>Hello</p><p>World</p></body></html>", Kind::Html, false);
        assert!(out.contains("Hello"), "{out}");
        assert!(out.contains("World"), "{out}");
        assert!(!out.contains('<'), "{out}");
    }
}
