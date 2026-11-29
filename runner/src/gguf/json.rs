//! Just enough JSON writing for the `--json` dump: strings with escaping, finite numbers, arrays.
//!
//! No serde: the shape is fixed and small, and a serialiser that cannot do anything else cannot
//! quietly change its output. Non-finite floats have no JSON spelling, so they are written as
//! `null` and the human dump prints them as `NaN`/`inf`.

use super::Value;
use std::fmt::Write as _;

pub(crate) fn write_string(out: &mut String, s: &str) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

pub(crate) fn write_f32(out: &mut String, v: f32) {
    if !v.is_finite() {
        out.push_str("null");
        return;
    }
    // f32's Display is the shortest string that round-trips at f32 precision.
    let text = format!("{v}");
    out.push_str(&text);
    if !text.contains(['.', 'e', 'E']) {
        out.push_str(".0");
    }
}

pub(crate) fn write_f64(out: &mut String, v: f64) {
    if !v.is_finite() {
        out.push_str("null");
        return;
    }
    let text = format!("{v}");
    out.push_str(&text);
    if !text.contains(['.', 'e', 'E']) {
        out.push_str(".0");
    }
}

/// Write a metadata value. `indent` is the column the value starts at, used to break long arrays
/// over lines; small arrays stay on one line.
pub(crate) fn write_value(out: &mut String, value: &Value, indent: usize) {
    match value {
        Value::U8(v) => {
            let _ = write!(out, "{v}");
        }
        Value::I8(v) => {
            let _ = write!(out, "{v}");
        }
        Value::U16(v) => {
            let _ = write!(out, "{v}");
        }
        Value::I16(v) => {
            let _ = write!(out, "{v}");
        }
        Value::U32(v) => {
            let _ = write!(out, "{v}");
        }
        Value::I32(v) => {
            let _ = write!(out, "{v}");
        }
        Value::U64(v) => {
            let _ = write!(out, "{v}");
        }
        Value::I64(v) => {
            let _ = write!(out, "{v}");
        }
        Value::F32(v) => write_f32(out, *v),
        Value::F64(v) => write_f64(out, *v),
        Value::Bool(v) => out.push_str(if *v { "true" } else { "false" }),
        Value::String(s) => write_string(out, s),
        Value::Array(array) => {
            out.push('[');
            let multiline = array.items.len() > 8;
            for (i, item) in array.items.iter().enumerate() {
                if i > 0 {
                    out.push_str(if multiline { ",\n" } else { ", " });
                    if multiline {
                        for _ in 0..=indent {
                            out.push(' ');
                        }
                    }
                }
                match item {
                    Value::String(s) => write_string(out, s),
                    other => write_value(out, other, indent),
                }
            }
            out.push(']');
        }
    }
}
