//! Both renderings of a parsed file: the human table and the JSON object.
//!
//! They show the same facts. The human dump shortens long metadata values (a 32000-token array
//! would bury the tensor table), the JSON dump does not: it is the machine-readable record, and
//! a consumer that wants `tokenizer.ggml.tokens` gets all of it.

use super::{json, GgufFile, TensorStats, Value};
use anyhow::Result;
use std::fmt::Write as _;

/// Longest string printed in full in the human dump; tokenizer tokens never reach it.
const HUMAN_STRING_LIMIT: usize = 96;

pub(crate) fn human(file: &GgufFile, model: &str, stats: Option<&TensorStats>) -> Result<String> {
    let mut out = String::new();

    let _ = writeln!(out, "file:       {model}");
    let _ = writeln!(out, "bytes:      {}", file.len());
    let _ = writeln!(out, "gguf:       version {}", file.version);
    let _ = writeln!(out, "tensors:    {}", file.tensor_count);
    let _ = writeln!(out, "metadata:   {} entries", file.metadata.len());
    let _ = writeln!(out, "alignment:  {}", file.alignment);
    let _ = writeln!(
        out,
        "data start: {} (header {} bytes, {} bytes padding)",
        file.data_offset,
        file.header_len,
        file.data_offset - file.header_len
    );

    out.push_str("\nmetadata (file order):\n");
    for (key, value) in file.metadata.entries() {
        let _ = writeln!(out, "  {key} = {}", human_value(value));
    }

    out.push_str("\ntensors (dims as stored in the file, fastest-varying first):\n");

    let dims: Vec<String> = file
        .tensors
        .iter()
        .map(|t| {
            let parts: Vec<String> = t.dims.iter().map(|d| d.to_string()).collect();
            format!("[{}]", parts.join(", "))
        })
        .collect();
    let name_w = file.tensors.iter().map(|t| t.name.chars().count()).max().unwrap_or(4).max(4);
    let dims_w = dims.iter().map(|d| d.chars().count()).max().unwrap_or(4).max(4);

    let _ = writeln!(
        out,
        "  {}  {}  {}  {:>12}",
        pad("name", name_w),
        pad("dims", dims_w),
        pad("type", 6),
        "bytes"
    );

    let mut total_bytes = 0u64;
    let mut per_type: Vec<(&'static str, usize, u64)> = Vec::new();
    for (tensor, dims) in file.tensors.iter().zip(&dims) {
        let nbytes = tensor.byte_size()?;
        total_bytes += nbytes;
        match per_type.iter_mut().find(|(name, _, _)| *name == tensor.ty.name()) {
            Some(slot) => {
                slot.1 += 1;
                slot.2 += nbytes;
            }
            None => per_type.push((tensor.ty.name(), 1, nbytes)),
        }
        let _ = writeln!(
            out,
            "  {}  {}  {}  {:>12}",
            pad(&tensor.name, name_w),
            pad(dims, dims_w),
            pad(tensor.ty.name(), 6),
            nbytes
        );
    }

    let types: Vec<String> = per_type
        .iter()
        .map(|(name, count, bytes)| format!("{name} x {count} ({bytes} bytes)"))
        .collect();
    let _ = writeln!(
        out,
        "\ntotal: {} tensors, {} bytes of tensor data; {}",
        file.tensors.len(),
        total_bytes,
        types.join(", ")
    );

    if let Some(stats) = stats {
        out.push('\n');
        out.push_str(&human_stats(stats));
    }

    Ok(out)
}

pub(crate) fn human_stats(stats: &TensorStats) -> String {
    let mut out = String::new();
    let dims: Vec<String> = stats.dims.iter().map(|d| d.to_string()).collect();
    let _ = writeln!(
        out,
        "tensor {}: {} [{}], {} elements, {} bytes on disk",
        stats.name,
        stats.ty.name(),
        dims.join(", "),
        stats.elements,
        stats.bytes
    );
    let _ = writeln!(out, "  count: {}", stats.count);
    if stats.nan > 0 {
        let _ = writeln!(out, "  nan:   {}", stats.nan);
    }
    let _ = writeln!(out, "  min:   {:.7}", stats.min);
    let _ = writeln!(out, "  max:   {:.7}", stats.max);
    let _ = writeln!(out, "  mean:  {:.7}", stats.mean);
    let first: Vec<String> = stats.first.iter().map(|v| format!("{v}")).collect();
    let _ = writeln!(out, "  first 8: [{}]", first.join(", "));
    out
}

fn pad(text: &str, width: usize) -> String {
    format!("{:<width$}", text, width = width)
}

fn human_value(value: &Value) -> String {
    match value {
        Value::U8(v) => v.to_string(),
        Value::I8(v) => v.to_string(),
        Value::U16(v) => v.to_string(),
        Value::I16(v) => v.to_string(),
        Value::U32(v) => v.to_string(),
        Value::I32(v) => v.to_string(),
        Value::U64(v) => v.to_string(),
        Value::I64(v) => v.to_string(),
        Value::F32(v) => format!("{v}"),
        Value::F64(v) => format!("{v}"),
        Value::Bool(v) => v.to_string(),
        Value::String(s) => quote_human(s),
        Value::Array(array) => {
            let mut text = format!("array of {} {}", array.items.len(), array.item_type.plural_name());
            // Small scalar arrays are cheap to show and often the thing being checked; big ones
            // (token lists) are summarised so the tensor table stays visible.
            let show_inline = !array.items.is_empty()
                && array.items.len() <= 4
                && array.items.iter().all(|item| !matches!(item, Value::Array(_)));
            if show_inline {
                text.push_str(" [");
                for (i, item) in array.items.iter().enumerate() {
                    if i > 0 {
                        text.push_str(", ");
                    }
                    text.push_str(&human_value(item));
                }
                text.push(']');
            }
            text
        }
    }
}

fn quote_human(s: &str) -> String {
    let mut text = String::with_capacity(s.len() + 2);
    text.push('"');
    for (i, c) in s.chars().enumerate() {
        if i >= HUMAN_STRING_LIMIT {
            text.push('…');
            break;
        }
        match c {
            '"' => text.push_str("\\\""),
            '\\' => text.push_str("\\\\"),
            '\n' => text.push_str("\\n"),
            '\r' => text.push_str("\\r"),
            '\t' => text.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(text, "\\u{:04x}", c as u32);
            }
            c => text.push(c),
        }
    }
    text.push('"');
    text
}

pub(crate) fn json(file: &GgufFile, model: &str, stats: Option<&TensorStats>) -> Result<String> {
    let mut out = String::new();
    out.push_str("{\n");

    out.push_str("  \"model\": ");
    json::write_string(&mut out, model);
    out.push_str(",\n");
    let _ = writeln!(out, "  \"file_bytes\": {},", file.len());
    let _ = writeln!(out, "  \"version\": {},", file.version);
    let _ = writeln!(out, "  \"tensor_count\": {},", file.tensor_count);
    let _ = writeln!(out, "  \"metadata_count\": {},", file.metadata_count);
    let _ = writeln!(out, "  \"alignment\": {},", file.alignment);
    let _ = writeln!(out, "  \"header_bytes\": {},", file.header_len);
    let _ = writeln!(out, "  \"data_offset\": {},", file.data_offset);

    out.push_str("  \"metadata\": {");
    for (i, (key, value)) in file.metadata.entries().iter().enumerate() {
        if i == 0 {
            out.push('\n');
        } else {
            out.push_str(",\n");
        }
        out.push_str("    ");
        json::write_string(&mut out, key);
        out.push_str(": ");
        json::write_value(&mut out, value, 4);
    }
    out.push_str("\n  },\n");

    out.push_str("  \"tensors\": [");
    for (i, tensor) in file.tensors.iter().enumerate() {
        if i == 0 {
            out.push('\n');
        } else {
            out.push_str(",\n");
        }
        out.push_str("    {\"name\": ");
        json::write_string(&mut out, &tensor.name);
        out.push_str(", \"dims\": [");
        for (j, d) in tensor.dims.iter().enumerate() {
            if j > 0 {
                out.push_str(", ");
            }
            let _ = write!(out, "{d}");
        }
        out.push_str("], \"dims_row_major\": [");
        for (j, d) in tensor.dims_row_major().iter().enumerate() {
            if j > 0 {
                out.push_str(", ");
            }
            let _ = write!(out, "{d}");
        }
        out.push_str("], \"type\": ");
        json::write_string(&mut out, tensor.ty.name());
        let _ = write!(
            out,
            ", \"type_id\": {}, \"offset\": {}, \"elements\": {}, \"bytes\": {} }}",
            tensor.ty.code(),
            tensor.offset,
            tensor.n_elements(),
            tensor.byte_size()?
        );
    }
    out.push_str("\n  ]");

    if let Some(stats) = stats {
        out.push_str(",\n  \"tensor_stats\": {\"name\": ");
        json::write_string(&mut out, &stats.name);
        out.push_str(", \"type\": ");
        json::write_string(&mut out, stats.ty.name());
        out.push_str(", \"count\": ");
        let _ = write!(out, "{}", stats.count);
        out.push_str(", \"min\": ");
        json::write_f32(&mut out, stats.min);
        out.push_str(", \"max\": ");
        json::write_f32(&mut out, stats.max);
        out.push_str(", \"mean\": ");
        json::write_f64(&mut out, stats.mean);
        out.push_str(", \"first8\": [");
        for (i, v) in stats.first.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            json::write_f32(&mut out, *v);
        }
        out.push_str("]}");
    }

    out.push_str("\n}\n");
    Ok(out)
}
