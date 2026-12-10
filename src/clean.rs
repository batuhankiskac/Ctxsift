//! Rule-based cleanup. See docs/SPEC.md, section "clean".

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Html,
    Text,
}

pub fn detect(input: &str) -> Kind {
    let _ = input;
    todo!()
}

/// `preserve_lines = true`: never add, remove or merge lines (used for file reads whose line numbers must stay valid).
pub fn clean(input: &str, kind: Kind, preserve_lines: bool) -> String {
    let _ = (input, kind, preserve_lines);
    todo!()
}
