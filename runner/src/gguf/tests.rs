//! Tests against a synthetic GGUF written here, byte by byte.
//!
//! Nothing is read from disk: the builder below lays out a v3 file with a short header, the five
//! metadata kinds that matter for this reader (string, u32, f32, array of strings, plus a second
//! integer) and one tensor of every implemented type, with payloads whose decoded values are
//! worked out by hand in the assertions. If the reader and the builder ever share a mistake the
//! hand-computed expectations are what catches it.
//!
//! The JSON dump is checked by parsing it back with a separate little parser, also here.

use super::*;

const ALIGN: u32 = 32;

fn align_to(value: usize, to: usize) -> usize {
    value.div_ceil(to) * to
}

fn push_string(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

fn push_key(out: &mut Vec<u8>, key: &str, ty: ValueType) {
    push_string(out, key);
    out.extend_from_slice(&ty.code().to_le_bytes());
}

// ---------------------------------------------------------------- tensor payloads

/// 32 f32 values, `x[i] = 0.25 * i`.
fn f32_payload() -> Vec<u8> {
    (0..32u32).flat_map(|i| ((i as f32) * 0.25).to_le_bytes()).collect()
}

/// 32 fp16 values: 1.0, -2.0, 0.5, -0.5, +0.0, -0.0, then 1.0.
fn f16_payload() -> Vec<u8> {
    let mut bits = [0x3C00u16; 32];
    bits[0] = 0x3C00; // 1.0
    bits[1] = 0xC000; // -2.0
    bits[2] = 0x3800; // 0.5
    bits[3] = 0xB800; // -0.5
    bits[4] = 0x0000; // +0.0
    bits[5] = 0x8000; // -0.0
    bits.iter().flat_map(|b| b.to_le_bytes()).collect()
}

/// Q4_0: d = 0.5, qs[0] = 0x21, qs[1] = 0x0F, rest zero.
fn q4_0_payload() -> Vec<u8> {
    let mut out = Vec::with_capacity(18);
    out.extend_from_slice(&0x3800u16.to_le_bytes()); // d = 0.5
    let mut qs = [0u8; 16];
    qs[0] = 0x21; // low 1 -> (1-8)*0.5 = -3.5; high 2 -> (2-8)*0.5 = -3.0
    qs[1] = 0x0F; // low 15 -> +3.5;          high 0 -> -4.0
    out.extend_from_slice(&qs);
    out
}

/// Q4_1: d = 0.25, m = -1.0, qs[0] = 0x1F, qs[1] = 0x70, rest zero.
fn q4_1_payload() -> Vec<u8> {
    let mut out = Vec::with_capacity(20);
    out.extend_from_slice(&0x3400u16.to_le_bytes()); // d = 0.25
    out.extend_from_slice(&0xBC00u16.to_le_bytes()); // m = -1.0
    let mut qs = [0u8; 16];
    qs[0] = 0x1F; // low 15 -> 0.25*15 - 1 =  2.75; high 1 -> 0.25*1 - 1 = -0.75
    qs[1] = 0x70; // low  0 -> -1.0;               high 7 -> 0.25*7 - 1 =  0.75
    out.extend_from_slice(&qs);
    out
}

/// Q5_0: d = 1.0, qh = bit0 | bit16 (weights 0 and 16 carry the extra bit), qs[0] = 0x05, qs[1] = 0x0A.
fn q5_0_payload() -> Vec<u8> {
    let mut out = Vec::with_capacity(22);
    out.extend_from_slice(&0x3C00u16.to_le_bytes()); // d = 1.0
    out.extend_from_slice(&0x0001_0001u32.to_le_bytes()); // qh
    let mut qs = [0u8; 16];
    qs[0] = 0x05; // x[0] = (5 | 16) - 16 = 5;  x[16] = (0 | 16) - 16 = 0
    qs[1] = 0x0A; // x[1] = 10 - 16 = -6;       x[17] = 0 - 16 = -16
    out.extend_from_slice(&qs);
    out
}

/// Q5_1: d = 0.5, m = 1.0, qh = bit16 only, qs[0] = 0x03, qs[1] = 0x0C.
fn q5_1_payload() -> Vec<u8> {
    let mut out = Vec::with_capacity(24);
    out.extend_from_slice(&0x3800u16.to_le_bytes()); // d = 0.5
    out.extend_from_slice(&0x3C00u16.to_le_bytes()); // m = 1.0
    out.extend_from_slice(&0x0001_0000u32.to_le_bytes()); // qh
    let mut qs = [0u8; 16];
    qs[0] = 0x03; // x[0]  = 0.5*(3|0)  + 1 = 2.5;  x[16] = 0.5*(0|16) + 1 = 9.0
    qs[1] = 0x0C; // x[1]  = 0.5*(12|0) + 1 = 7.0;  x[17] = 0.5*(0|0) + 1 = 1.0
    out.extend_from_slice(&qs);
    out
}

/// Q8_0: d = 0.5, q[i] = i - 3.
fn q8_0_payload() -> Vec<u8> {
    let mut out = Vec::with_capacity(34);
    out.extend_from_slice(&0x3800u16.to_le_bytes()); // d = 0.5
    for i in 0..32i32 {
        out.push((i - 3) as i8 as u8);
    }
    out
}

// ---------------------------------------------------------------- the synthetic file

fn build_gguf() -> Vec<u8> {
    let defs: [(&str, Vec<u64>, GgmlType); 7] = [
        ("f32.weight", vec![4, 8], GgmlType::F32),
        ("f16.weight", vec![32], GgmlType::F16),
        ("q4_0.weight", vec![32], GgmlType::Q4_0),
        ("q4_1.weight", vec![32], GgmlType::Q4_1),
        ("q5_0.weight", vec![32], GgmlType::Q5_0),
        ("q5_1.weight", vec![32], GgmlType::Q5_1),
        ("q8_0.weight", vec![32], GgmlType::Q8_0),
    ];
    let payloads = [
        f32_payload(),
        f16_payload(),
        q4_0_payload(),
        q4_1_payload(),
        q5_0_payload(),
        q5_1_payload(),
        q8_0_payload(),
    ];

    // Tensor offsets are relative to the data section and each tensor is aligned, as llama.cpp does.
    let mut offsets = [0u64; 7];
    let mut cursor = 0usize;
    for (i, payload) in payloads.iter().enumerate() {
        cursor = align_to(cursor, ALIGN as usize);
        offsets[i] = cursor as u64;
        cursor += payload.len();
    }

    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(defs.len() as u64).to_le_bytes());
    out.extend_from_slice(&5u64.to_le_bytes());

    push_key(&mut out, "general.architecture", ValueType::String);
    push_string(&mut out, "llama");

    push_key(&mut out, "general.alignment", ValueType::U32);
    out.extend_from_slice(&ALIGN.to_le_bytes());

    push_key(&mut out, "tokenizer.ggml.tokens", ValueType::Array);
    out.extend_from_slice(&ValueType::String.code().to_le_bytes());
    out.extend_from_slice(&3u64.to_le_bytes());
    push_string(&mut out, "a");
    push_string(&mut out, "b\"c");
    push_string(&mut out, "▁d\\e");

    push_key(&mut out, "llama.block_count", ValueType::U32);
    out.extend_from_slice(&1u32.to_le_bytes());

    push_key(&mut out, "llama.attention.layer_norm_rms_epsilon", ValueType::F32);
    out.extend_from_slice(&1e-5f32.to_le_bytes());

    for (i, (name, dims, ty)) in defs.iter().enumerate() {
        push_string(&mut out, name);
        out.extend_from_slice(&(dims.len() as u32).to_le_bytes());
        for dim in dims {
            out.extend_from_slice(&dim.to_le_bytes());
        }
        out.extend_from_slice(&ty.code().to_le_bytes());
        out.extend_from_slice(&offsets[i].to_le_bytes());
    }

    let header_len = out.len();
    let data_start = align_to(header_len, ALIGN as usize);
    out.resize(data_start, 0xAA); // padding, deliberately not zeros
    for (i, payload) in payloads.iter().enumerate() {
        let start = data_start + offsets[i] as usize;
        if out.len() < start {
            out.resize(start, 0x55);
        }
        out.extend_from_slice(payload);
    }
    out
}

fn parsed() -> GgufFile {
    GgufFile::from_bytes(build_gguf()).expect("the synthetic file must parse")
}

fn dequant(file: &GgufFile, name: &str) -> Vec<f32> {
    file.tensor_data_by_name(name)
        .and_then(|data| data.dequantise_f32())
        .unwrap_or_else(|e| panic!("dequantising {name}: {e:#}"))
}

fn expect_at(values: &[f32], expected: &[(usize, f32)]) {
    assert_eq!(values.len(), 32, "a synthetic block format tensor has 32 weights");
    for &(i, want) in expected {
        assert!(
            (values[i] - want).abs() < 1e-6,
            "index {i}: got {}, want {want}",
            values[i]
        );
    }
}

fn patch_tensor_type(bytes: &mut [u8], name: &str, code: u32) {
    let needle = name.as_bytes();
    let pos = bytes
        .windows(needle.len())
        .position(|window| window == needle)
        .unwrap_or_else(|| panic!("tensor name {name:?} not found in the built file"));
    let name_end = pos + needle.len();
    let n_dims = u32::from_le_bytes([
        bytes[name_end],
        bytes[name_end + 1],
        bytes[name_end + 2],
        bytes[name_end + 3],
    ]) as usize;
    let type_pos = name_end + 4 + n_dims * 8;
    bytes[type_pos..type_pos + 4].copy_from_slice(&code.to_le_bytes());
}

// ---------------------------------------------------------------- header and metadata

#[test]
fn header_and_metadata_round_trip() {
    let file = parsed();

    assert_eq!(file.version, 3);
    assert_eq!(file.tensor_count, 7);
    assert_eq!(file.metadata_count, 5);
    assert_eq!(file.alignment, ALIGN as u64);
    assert_eq!(file.tensors.len(), 7);

    let entries = file.metadata.entries();
    assert_eq!(entries.len(), 5);
    // File order is preserved, not sorted.
    assert_eq!(entries[0].0, "general.architecture");
    assert_eq!(entries[0].1.as_str(), Some("llama"));
    assert_eq!(entries[1].0, "general.alignment");
    assert_eq!(entries[2].0, "tokenizer.ggml.tokens");
    assert_eq!(file.metadata.get("llama.block_count"), Some(&Value::U32(1)));

    let tokens = file
        .metadata
        .get("tokenizer.ggml.tokens")
        .and_then(Value::as_array)
        .expect("tokenizer.ggml.tokens is an array");
    assert_eq!(tokens.item_type, ValueType::String);
    assert_eq!(
        tokens.items,
        vec![
            Value::String("a".to_string()),
            Value::String("b\"c".to_string()),
            Value::String("▁d\\e".to_string()),
        ]
    );

    let eps = file
        .metadata
        .get("llama.attention.layer_norm_rms_epsilon")
        .and_then(Value::as_f64)
        .expect("epsilon is a float");
    assert!((eps - 1e-5).abs() < 1e-12, "epsilon parsed as {eps}");

    // The data section starts at the header end rounded up to the alignment, not at the header end.
    assert!(file.data_offset > file.header_len, "the builder leaves padding");
    assert_eq!(file.data_offset % ALIGN as u64, 0);
    assert!(file.data_offset - file.header_len < ALIGN as u64);
}

#[test]
fn version_2_is_accepted() {
    let mut bytes = build_gguf();
    bytes[4..8].copy_from_slice(&2u32.to_le_bytes());
    let file = GgufFile::from_bytes(bytes).expect("v2 has the same layout as v3");
    assert_eq!(file.version, 2);
    assert_eq!(file.tensors.len(), 7);
}

// ---------------------------------------------------------------- tensor table

#[test]
fn tensor_table_keeps_file_dimension_order() {
    let file = parsed();

    let names: Vec<&str> = file.tensors.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(
        names,
        [
            "f32.weight",
            "f16.weight",
            "q4_0.weight",
            "q4_1.weight",
            "q5_0.weight",
            "q5_1.weight",
            "q8_0.weight"
        ]
    );

    // Stored as the file writes it: fastest-varying first, so [cols, rows].
    let f32 = file.tensor("f32.weight").expect("f32.weight is in the table");
    assert_eq!(f32.dims, vec![4, 8]);
    assert_eq!(f32.dims_row_major(), vec![8, 4]);
    assert_eq!(f32.n_elements(), 32);
    assert_eq!(f32.byte_size().unwrap(), 128);

    assert_eq!(file.tensor("q4_0.weight").unwrap().byte_size().unwrap(), 18);
    assert_eq!(file.tensor("q4_1.weight").unwrap().byte_size().unwrap(), 20);
    assert_eq!(file.tensor("q5_0.weight").unwrap().byte_size().unwrap(), 22);
    assert_eq!(file.tensor("q5_1.weight").unwrap().byte_size().unwrap(), 24);
    assert_eq!(file.tensor("q8_0.weight").unwrap().byte_size().unwrap(), 34);

    // Offsets are resolved against the data section start: the first tensor starts at 0 and the
    // rest at aligned offsets, and the bytes read there are the payloads the builder wrote.
    assert_eq!(file.tensors[0].offset, 0);
    assert!(file.tensors[1].offset >= 128, "offsets accumulate");
    assert_eq!(file.tensors[1].offset % ALIGN as u64, 0);

    let raw = file.tensor_data_by_name("q4_0.weight").unwrap();
    assert_eq!(raw.len(), 18);
    assert_eq!(raw.as_bytes()[0..2], 0x3800u16.to_le_bytes());
}

#[test]
fn byte_size_rejects_incomplete_blocks() {
    let info = TensorInfo {
        name: "odd.weight".to_string(),
        dims: vec![33],
        ty: GgmlType::Q4_0,
        offset: 0,
    };
    let message = format!("{:#}", info.byte_size().unwrap_err());
    assert!(message.contains("multiple of the block size"), "{message}");
}

// ---------------------------------------------------------------- dequantisation

#[test]
fn dequantises_f32_and_f16() {
    let file = parsed();

    let f32s = dequant(&file, "f32.weight");
    assert_eq!(f32s.len(), 32);
    assert_eq!(f32s[0], 0.0);
    assert_eq!(f32s[3], 0.75);
    assert_eq!(f32s[31], 7.75);

    // Zero-copy access for F32 only.
    let f32_data = file.tensor_data_by_name("f32.weight").unwrap();
    let slice = f32_data.f32().unwrap();
    assert_eq!(slice.len(), 32);
    assert_eq!(slice[17], 4.25);
    assert!(file.tensor_data_by_name("q4_0.weight").unwrap().f32().is_err());

    let f16s = dequant(&file, "f16.weight");
    expect_at(
        &f16s,
        &[
            (0, 1.0),
            (1, -2.0),
            (2, 0.5),
            (3, -0.5),
            (4, 0.0),
            (5, -0.0),
            (6, 1.0),
            (31, 1.0),
        ],
    );
    assert!(f16s[5].is_sign_negative(), "-0.0 keeps its sign");
}

#[test]
fn dequantises_q4_0_with_low_nibble_first() {
    let file = parsed();
    let values = dequant(&file, "q4_0.weight");
    // d = 0.5: x = d * (nibble - 8); qs[j] low nibble is weight j, high nibble weight j + 16.
    expect_at(
        &values,
        &[
            (0, -3.5),  // qs[0] low = 1
            (16, -3.0), // qs[0] high = 2
            (1, 3.5),   // qs[1] low = 15
            (17, -4.0), // qs[1] high = 0
            (2, -4.0),
            (31, -4.0),
        ],
    );
}

#[test]
fn dequantises_q4_1_with_min() {
    let file = parsed();
    let values = dequant(&file, "q4_1.weight");
    // d = 0.25, m = -1.0: x = d * nibble + m.
    expect_at(
        &values,
        &[
            (0, 2.75),
            (16, -0.75),
            (1, -1.0),
            (17, 0.75),
            (2, -1.0),
            (31, -1.0),
        ],
    );
}

#[test]
fn dequantises_q5_0_with_high_bit_mask() {
    let file = parsed();
    let values = dequant(&file, "q5_0.weight");
    // d = 1.0, qh bit j is the 5th bit of weight j, bit j+16 of weight j+16: x = (nibble | bit<<4) - 16.
    expect_at(
        &values,
        &[
            (0, 5.0),
            (16, 0.0),
            (1, -6.0),
            (17, -16.0),
            (2, -16.0),
            (31, -16.0),
        ],
    );
}

#[test]
fn dequantises_q5_1_with_high_bit_mask_and_min() {
    let file = parsed();
    let values = dequant(&file, "q5_1.weight");
    // d = 0.5, m = 1.0, qh = bit16: x = d * (nibble | bit<<4) + m.
    expect_at(
        &values,
        &[
            (0, 2.5),
            (16, 9.0),
            (1, 7.0),
            (17, 1.0),
            (2, 1.0),
            (31, 1.0),
        ],
    );
}

#[test]
fn dequantises_q8_0() {
    let file = parsed();
    let values = dequant(&file, "q8_0.weight");
    // d = 0.5, q[i] = i - 3.
    expect_at(
        &values,
        &[(0, -1.5), (3, 0.0), (4, 0.5), (31, 14.0)],
    );
}

#[test]
fn f16_conversion_covers_subnormals_and_specials() {
    assert_eq!(f16_to_f32(0x0000), 0.0);
    assert!(f16_to_f32(0x8000).is_sign_negative() && f16_to_f32(0x8000) == 0.0);
    assert_eq!(f16_to_f32(0x3C00), 1.0);
    assert_eq!(f16_to_f32(0xC000), -2.0);
    assert_eq!(f16_to_f32(0x7BFF), 65504.0);
    // Smallest positive subnormal half: 2^-24.
    assert!((f16_to_f32(0x0001) - 5.960_464_5e-8).abs() < 1e-14);
    assert!(f16_to_f32(0x7C00).is_infinite() && f16_to_f32(0x7C00) > 0.0);
    assert!(f16_to_f32(0xFC00).is_infinite() && f16_to_f32(0xFC00) < 0.0);
    assert!(f16_to_f32(0x7E00).is_nan());
}

#[test]
fn dequantise_rejects_a_short_buffer() {
    let err = dequantise(GgmlType::Q4_0, &[0u8; 17], 32).unwrap_err();
    let message = format!("{err:#}");
    assert!(message.contains("needs 18 bytes"), "{message}");
}

#[test]
fn tensor_stats_reports_plausible_numbers() {
    let file = parsed();
    let stats = file.tensor_stats("q4_0.weight").unwrap();
    assert_eq!(stats.count, 32);
    assert_eq!(stats.elements, 32);
    assert_eq!(stats.bytes, 18);
    assert_eq!(stats.nan, 0);
    assert_eq!(stats.min, -4.0);
    assert_eq!(stats.max, 3.5);
    assert_eq!(stats.first[0], -3.5);
    assert_eq!(stats.first.len(), 8);
}

// ---------------------------------------------------------------- dumps

#[test]
fn human_dump_truncates_big_arrays() {
    let file = parsed();
    let text = file.dump_human("synthetic.gguf", None).unwrap();
    assert!(text.contains("version 3"), "{text}");
    assert!(text.contains("array of 3 strings"), "{text}");
    assert!(text.contains("q4_0.weight"), "{text}");
    assert!(text.contains("Q4_0"), "{text}");
    assert!(text.contains("5 entries"), "{text}");
}

#[test]
fn json_dump_parses_back() {
    let file = parsed();
    let stats = file.tensor_stats("q5_1.weight").unwrap();
    let text = file.dump_json("synthetic.gguf", Some(&stats)).unwrap();
    let doc = J::parse(&text);

    assert_eq!(doc.get("version").unwrap().num(), 3.0);
    assert_eq!(doc.get("tensor_count").unwrap().num(), 7.0);
    assert_eq!(doc.get("metadata_count").unwrap().num(), 5.0);
    assert_eq!(doc.get("alignment").unwrap().num(), 32.0);

    let metadata = doc.get("metadata").unwrap();
    assert_eq!(metadata.get("general.architecture").unwrap().text(), "llama");
    assert_eq!(metadata.get("llama.block_count").unwrap().num(), 1.0);
    let eps = metadata
        .get("llama.attention.layer_norm_rms_epsilon")
        .unwrap()
        .num();
    assert!((eps - 1e-5).abs() < 1e-12, "epsilon came back as {eps}");

    let tokens = metadata.get("tokenizer.ggml.tokens").unwrap().array();
    assert_eq!(tokens.len(), 3);
    assert_eq!(tokens[0].text(), "a");
    assert_eq!(tokens[1].text(), "b\"c"); // quote survived escaping
    assert_eq!(tokens[2].text(), "▁d\\e"); // backslash and non-ASCII survived

    let tensors = doc.get("tensors").unwrap().array();
    assert_eq!(tensors.len(), 7);
    let first = &tensors[0];
    assert_eq!(first.get("name").unwrap().text(), "f32.weight");
    assert_eq!(first.get("type").unwrap().text(), "F32");
    assert_eq!(
        first.get("dims").unwrap().array().iter().map(J::num).collect::<Vec<_>>(),
        vec![4.0, 8.0]
    );
    assert_eq!(
        first
            .get("dims_row_major")
            .unwrap()
            .array()
            .iter()
            .map(J::num)
            .collect::<Vec<_>>(),
        vec![8.0, 4.0]
    );
    assert_eq!(first.get("bytes").unwrap().num(), 128.0);
    assert_eq!(tensors[2].get("bytes").unwrap().num(), 18.0);
    assert_eq!(tensors[2].get("type_id").unwrap().num(), 2.0);

    let back = doc.get("tensor_stats").unwrap();
    assert_eq!(back.get("name").unwrap().text(), "q5_1.weight");
    assert_eq!(back.get("count").unwrap().num(), 32.0);
    let first8 = back.get("first8").unwrap().array();
    assert_eq!(first8.len(), 8);
    assert_eq!(first8[0].num(), 2.5);
    assert_eq!(first8[7].num(), 1.0);
}

// ---------------------------------------------------------------- error paths

#[test]
fn rejects_version_1_by_name() {
    let mut bytes = build_gguf();
    bytes[4..8].copy_from_slice(&1u32.to_le_bytes());
    let message = format!("{:#}", GgufFile::from_bytes(bytes).unwrap_err());
    assert!(message.contains("v1"), "{message}");
}

#[test]
fn rejects_a_foreign_magic() {
    let mut bytes = build_gguf();
    bytes[0..4].copy_from_slice(b"GGUX");
    let message = format!("{:#}", GgufFile::from_bytes(bytes).unwrap_err());
    assert!(message.contains("not a GGUF file"), "{message}");
}

#[test]
fn rejects_an_unknown_tensor_type_with_its_number() {
    let mut bytes = build_gguf();
    patch_tensor_type(&mut bytes, "q8_0.weight", 999);
    let message = format!("{:#}", GgufFile::from_bytes(bytes).unwrap_err());
    assert!(message.contains("999"), "{message}");
    assert!(message.contains("unknown ggml tensor type"), "{message}");
}

#[test]
fn rejects_nested_arrays_deeper_than_one_level() {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes()); // no tensors
    out.extend_from_slice(&1u64.to_le_bytes()); // one metadata entry
    push_key(&mut out, "bad.nested", ValueType::Array);
    out.extend_from_slice(&ValueType::Array.code().to_le_bytes()); // array of arrays
    out.extend_from_slice(&1u64.to_le_bytes());
    out.extend_from_slice(&ValueType::Array.code().to_le_bytes()); // array of arrays of u32: too deep
    out.extend_from_slice(&1u64.to_le_bytes());
    out.extend_from_slice(&ValueType::U32.code().to_le_bytes());
    out.extend_from_slice(&1u64.to_le_bytes());
    out.extend_from_slice(&7u32.to_le_bytes());

    let message = format!("{:#}", GgufFile::from_bytes(out).unwrap_err());
    assert!(message.contains("nest"), "{message}");
}

#[test]
fn accepts_one_level_of_array_nesting() {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    out.extend_from_slice(&1u64.to_le_bytes());
    push_key(&mut out, "test.pairs", ValueType::Array);
    out.extend_from_slice(&ValueType::Array.code().to_le_bytes());
    out.extend_from_slice(&2u64.to_le_bytes());
    for (a, b) in [(1u32, 2u32), (3, 4)] {
        out.extend_from_slice(&ValueType::U32.code().to_le_bytes());
        out.extend_from_slice(&2u64.to_le_bytes());
        out.extend_from_slice(&a.to_le_bytes());
        out.extend_from_slice(&b.to_le_bytes());
    }

    let file = GgufFile::from_bytes(out).expect("array of arrays is legal");
    let outer = file
        .metadata
        .get("test.pairs")
        .and_then(Value::as_array)
        .expect("test.pairs is an array");
    assert_eq!(outer.item_type, ValueType::Array);
    assert_eq!(outer.items.len(), 2);
    let inner = outer.items[0].as_array().expect("inner value is an array");
    assert_eq!(inner.item_type, ValueType::U32);
    assert_eq!(inner.items, vec![Value::U32(1), Value::U32(2)]);
}

#[test]
fn rejects_a_truncated_data_section() {
    let mut bytes = build_gguf();
    let len = bytes.len();
    bytes.truncate(len - 4); // cut into the last tensor (Q8_0)
    let message = format!("{:#}", GgufFile::from_bytes(bytes).unwrap_err());
    assert!(message.contains("truncated"), "{message}");
}

// ---------------------------------------------------------------- a tiny JSON reader

/// Just enough JSON to prove the dump round-trips: no serde anywhere in this crate.
#[derive(Debug, Clone, PartialEq)]
enum J {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<J>),
    Obj(Vec<(String, J)>),
}

impl J {
    fn parse(text: &str) -> J {
        let bytes = text.as_bytes();
        let mut pos = 0usize;
        let value = json_value(bytes, &mut pos);
        json_ws(bytes, &mut pos);
        assert_eq!(pos, bytes.len(), "trailing bytes after the JSON document");
        value
    }

    fn get(&self, key: &str) -> Option<&J> {
        match self {
            J::Obj(map) => map.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    fn num(&self) -> f64 {
        match self {
            J::Num(n) => *n,
            other => panic!("{other:?} is not a number"),
        }
    }

    fn text(&self) -> &str {
        match self {
            J::Str(s) => s,
            other => panic!("{other:?} is not a string"),
        }
    }

    fn array(&self) -> &[J] {
        match self {
            J::Arr(items) => items,
            other => panic!("{other:?} is not an array"),
        }
    }
}

fn json_ws(bytes: &[u8], pos: &mut usize) {
    while *pos < bytes.len() && matches!(bytes[*pos], b' ' | b'\t' | b'\n' | b'\r') {
        *pos += 1;
    }
}

fn json_expect(bytes: &[u8], pos: &mut usize, literal: &[u8]) {
    assert!(
        bytes.len() >= *pos + literal.len() && &bytes[*pos..*pos + literal.len()] == literal,
        "expected {:?} at byte {}",
        std::str::from_utf8(literal).unwrap(),
        pos
    );
    *pos += literal.len();
}

fn json_value(bytes: &[u8], pos: &mut usize) -> J {
    json_ws(bytes, pos);
    assert!(*pos < bytes.len(), "unexpected end of JSON");
    match bytes[*pos] {
        b'{' => {
            *pos += 1;
            let mut map = Vec::new();
            json_ws(bytes, pos);
            if bytes[*pos] == b'}' {
                *pos += 1;
                return J::Obj(map);
            }
            loop {
                json_ws(bytes, pos);
                let key = json_string(bytes, pos);
                json_ws(bytes, pos);
                assert_eq!(bytes[*pos], b':', "expected ':' at byte {}", *pos);
                *pos += 1;
                let value = json_value(bytes, pos);
                map.push((key, value));
                json_ws(bytes, pos);
                match bytes[*pos] {
                    b',' => *pos += 1,
                    b'}' => {
                        *pos += 1;
                        break;
                    }
                    other => panic!("expected ',' or '}}' at byte {}, found {:?}", *pos, other as char),
                }
            }
            J::Obj(map)
        }
        b'[' => {
            *pos += 1;
            let mut items = Vec::new();
            json_ws(bytes, pos);
            if bytes[*pos] == b']' {
                *pos += 1;
                return J::Arr(items);
            }
            loop {
                items.push(json_value(bytes, pos));
                json_ws(bytes, pos);
                match bytes[*pos] {
                    b',' => *pos += 1,
                    b']' => {
                        *pos += 1;
                        break;
                    }
                    other => panic!("expected ',' or ']' at byte {}, found {:?}", *pos, other as char),
                }
            }
            J::Arr(items)
        }
        b'"' => J::Str(json_string(bytes, pos)),
        b't' => {
            json_expect(bytes, pos, b"true");
            J::Bool(true)
        }
        b'f' => {
            json_expect(bytes, pos, b"false");
            J::Bool(false)
        }
        b'n' => {
            json_expect(bytes, pos, b"null");
            J::Null
        }
        _ => json_number(bytes, pos),
    }
}

fn json_string(bytes: &[u8], pos: &mut usize) -> String {
    assert_eq!(bytes[*pos], b'"', "expected a string at byte {}", *pos);
    *pos += 1;
    let mut out = String::new();
    loop {
        assert!(*pos < bytes.len(), "unterminated JSON string");
        match bytes[*pos] {
            b'"' => {
                *pos += 1;
                return out;
            }
            b'\\' => {
                *pos += 1;
                let escape = bytes[*pos];
                *pos += 1;
                match escape {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'b' => out.push('\u{08}'),
                    b'f' => out.push('\u{0C}'),
                    b'u' => {
                        let mut code = json_hex4(bytes, pos);
                        if (0xD800..0xDC00).contains(&code) {
                            json_expect(bytes, pos, b"\\u");
                            let low = json_hex4(bytes, pos);
                            code = 0x10000 + ((code - 0xD800) << 10) + (low - 0xDC00);
                        }
                        out.push(char::from_u32(code).expect("valid Unicode scalar"));
                    }
                    other => panic!("bad JSON escape {:?}", other as char),
                }
            }
            _ => {
                let start = *pos;
                let ch = std::str::from_utf8(&bytes[start..])
                    .ok()
                    .and_then(|rest| rest.chars().next())
                    .expect("valid UTF-8 in the JSON");
                out.push(ch);
                *pos += ch.len_utf8();
            }
        }
    }
}

fn json_hex4(bytes: &[u8], pos: &mut usize) -> u32 {
    let mut value = 0u32;
    for _ in 0..4 {
        let digit = (bytes[*pos] as char).to_digit(16).expect("hex digit");
        value = value * 16 + digit;
        *pos += 1;
    }
    value
}

fn json_number(bytes: &[u8], pos: &mut usize) -> J {
    let start = *pos;
    while *pos < bytes.len()
        && matches!(bytes[*pos], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9')
    {
        *pos += 1;
    }
    let text = std::str::from_utf8(&bytes[start..*pos]).expect("ASCII number");
    J::Num(text.parse().unwrap_or_else(|_| panic!("bad JSON number {text:?}")))
}
