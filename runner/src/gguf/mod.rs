//! GGUF container: metadata, tensor table, tensor types and dequantisation.
//!
//! Written against the format as llama.cpp writes it, and checked in `reference/` against an
//! independent Python reader: if the two disagree about an offset, the offsets are wrong.
//!
//! On-disk layout, every integer little-endian:
//!
//! ```text
//! magic "GGUF" | version u32 | tensor_count u64 | metadata_count u64
//! metadata[metadata_count]: key string8, value_type u32, value
//! tensors[tensor_count]:    name string8, n_dims u32, dims u64[n_dims], type u32, offset u64
//! zero padding up to general.alignment (default 32)
//! tensor data; tensor i lives at data_start + offset[i]
//! ```
//!
//! `string8` is a `u64` byte length followed by that many UTF-8 bytes. Versions 2 and 3 share this
//! layout; version 1 used `u32` counts, `u32` dims and `u32` offsets and is rejected by name
//! instead of being half-read.
//!
//! **Dimension order.** GGUF writes the *fastest-varying* dimension first (`ne[0]` in ggml), the
//! reverse of the usual row-major description. A weight that row-major code would call
//! `[rows, cols]` is stored as `(cols, rows)`. [`TensorInfo::dims`] keeps the file's order
//! untouched, [`TensorInfo::dims_row_major`] reverses it. Dequantisation is linear over the byte
//! range and does not care; the graph does, so the choice is explicit everywhere.
//!
//! **Storage.** [`GgufFile::open`] maps the file with `memmap2`, so a multi-gigabyte model costs
//! address space rather than RAM, and [`TensorData`] hands out slices of that map. Tests build a
//! synthetic file in memory and go through [`GgufFile::from_bytes`] instead.

#![allow(dead_code)] // the reader API is consumed by `arch`, `session` and `tokenizer` as they land

pub mod cli;
mod dequant;
mod dump;
mod json;
mod reader;

#[cfg(test)]
mod tests;

#[allow(unused_imports)] // f16_to_f32 is re-exported for the tests and the eventual kernels
pub use dequant::{dequantise, f16_to_f32, GgmlType};

use anyhow::{anyhow, bail, Context, Result};
use memmap2::Mmap;
use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

/// The value kinds the GGUF spec defines, with their on-disk codes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ValueType {
    U8,
    I8,
    U16,
    I16,
    U32,
    I32,
    F32,
    Bool,
    String,
    Array,
    U64,
    I64,
    F64,
}

impl ValueType {
    pub fn from_code(code: u32) -> Result<Self> {
        Ok(match code {
            0 => ValueType::U8,
            1 => ValueType::I8,
            2 => ValueType::U16,
            3 => ValueType::I16,
            4 => ValueType::U32,
            5 => ValueType::I32,
            6 => ValueType::F32,
            7 => ValueType::Bool,
            8 => ValueType::String,
            9 => ValueType::Array,
            10 => ValueType::U64,
            11 => ValueType::I64,
            12 => ValueType::F64,
            other => bail!("unknown GGUF metadata value type {other} (the spec defines 0..=12)"),
        })
    }

    pub fn code(self) -> u32 {
        match self {
            ValueType::U8 => 0,
            ValueType::I8 => 1,
            ValueType::U16 => 2,
            ValueType::I16 => 3,
            ValueType::U32 => 4,
            ValueType::I32 => 5,
            ValueType::F32 => 6,
            ValueType::Bool => 7,
            ValueType::String => 8,
            ValueType::Array => 9,
            ValueType::U64 => 10,
            ValueType::I64 => 11,
            ValueType::F64 => 12,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            ValueType::U8 => "u8",
            ValueType::I8 => "i8",
            ValueType::U16 => "u16",
            ValueType::I16 => "i16",
            ValueType::U32 => "u32",
            ValueType::I32 => "i32",
            ValueType::F32 => "f32",
            ValueType::Bool => "bool",
            ValueType::String => "string",
            ValueType::Array => "array",
            ValueType::U64 => "u64",
            ValueType::I64 => "i64",
            ValueType::F64 => "f64",
        }
    }

    /// Plural form, for the one-line summary a dump prints instead of the contents.
    pub fn plural_name(self) -> &'static str {
        match self {
            ValueType::String => "strings",
            ValueType::Array => "arrays",
            other => other.name(),
        }
    }
}

/// One GGUF array: its element type and its elements in file order.
///
/// Arrays of arrays are legal and stored as `Array` elements whose `item_type` is `Array` again;
/// the spec effectively allows only that one level of nesting and this reader enforces it.
#[derive(Clone, Debug, PartialEq)]
pub struct Array {
    pub item_type: ValueType,
    pub items: Vec<Value>,
}

/// One metadata value, in the exact kind the file recorded.
#[derive(Clone, Debug, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    Array(Array),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl Value {
    pub fn value_type(&self) -> ValueType {
        match self {
            Value::U8(_) => ValueType::U8,
            Value::I8(_) => ValueType::I8,
            Value::U16(_) => ValueType::U16,
            Value::I16(_) => ValueType::I16,
            Value::U32(_) => ValueType::U32,
            Value::I32(_) => ValueType::I32,
            Value::F32(_) => ValueType::F32,
            Value::Bool(_) => ValueType::Bool,
            Value::String(_) => ValueType::String,
            Value::Array(_) => ValueType::Array,
            Value::U64(_) => ValueType::U64,
            Value::I64(_) => ValueType::I64,
            Value::F64(_) => ValueType::F64,
        }
    }

    /// The value as an unsigned integer, if it is a non-negative integer of any width.
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::U8(v) => Some(v as u64),
            Value::U16(v) => Some(v as u64),
            Value::U32(v) => Some(v as u64),
            Value::U64(v) => Some(v),
            Value::I8(v) => u64::try_from(v).ok(),
            Value::I16(v) => u64::try_from(v).ok(),
            Value::I32(v) => u64::try_from(v).ok(),
            Value::I64(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }

    /// The value as an integer, signed.
    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Value::I8(v) => Some(v as i64),
            Value::I16(v) => Some(v as i64),
            Value::I32(v) => Some(v as i64),
            Value::I64(v) => Some(v),
            Value::U8(v) => Some(v as i64),
            Value::U16(v) => Some(v as i64),
            Value::U32(v) => Some(v as i64),
            Value::U64(v) => i64::try_from(v).ok(),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Value::F32(v) => Some(*v as f64),
            Value::F64(v) => Some(*v),
            other => other.as_i64().map(|v| v as f64),
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::String(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Value::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&Array> {
        match self {
            Value::Array(a) => Some(a),
            _ => None,
        }
    }
}

/// Every metadata entry in the order the file wrote it, plus a name index.
///
/// Order is part of the API: a dump that reorders `tokenizer.ggml.*` keys makes it harder to
/// diff two files. Duplicate keys are kept in place; [`Metadata::get`] resolves to the last one.
#[derive(Clone, Debug, Default)]
pub struct Metadata {
    entries: Vec<(String, Value)>,
    index: HashMap<String, usize>,
}

impl Metadata {
    pub fn entries(&self) -> &[(String, Value)] {
        &self.entries
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.index
            .get(key)
            .and_then(|&i| self.entries.get(i))
            .map(|(_, v)| v)
    }

    pub fn contains(&self, key: &str) -> bool {
        self.index.contains_key(key)
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn insert(&mut self, key: String, value: Value) {
        let idx = self.entries.len();
        self.index.insert(key.clone(), idx);
        self.entries.push((key, value));
    }
}

/// One entry of the tensor table.
#[derive(Clone, Debug)]
pub struct TensorInfo {
    pub name: String,
    /// Dimensions *as stored in the file*: `dims[0]` is the fastest-varying dimension (`ne[0]`),
    /// which is the reverse of the row-major shape. See [`TensorInfo::dims_row_major`].
    pub dims: Vec<u64>,
    pub ty: GgmlType,
    /// Byte offset of the tensor inside the data section, i.e. relative to [`GgufFile::data_offset`].
    pub offset: u64,
}

impl TensorInfo {
    /// Dimensions reversed into the usual row-major shape, e.g. `[cols, rows]` becomes `[rows, cols]`.
    pub fn dims_row_major(&self) -> Vec<u64> {
        self.dims.iter().rev().copied().collect()
    }

    /// Number of scalar weights, the product of the dimensions (1 for a dimensionless tensor).
    pub fn n_elements(&self) -> u64 {
        self.dims.iter().copied().product::<u64>().max(1)
    }

    /// Bytes this tensor occupies on disk, from its type and element count.
    pub fn byte_size(&self) -> Result<u64> {
        self.ty.byte_size(self.n_elements())
    }
}

/// Read-only bytes of one tensor: a slice of the mmap, or an owned copy.
pub struct TensorData<'a> {
    pub ty: GgmlType,
    pub n_elements: u64,
    bytes: Bytes<'a>,
}

enum Bytes<'a> {
    Borrowed(&'a [u8]),
    Owned(Vec<u8>),
}

impl<'a> TensorData<'a> {
    pub fn borrowed(ty: GgmlType, n_elements: u64, bytes: &'a [u8]) -> Self {
        TensorData { ty, n_elements, bytes: Bytes::Borrowed(bytes) }
    }

    pub fn owned(ty: GgmlType, n_elements: u64, bytes: Vec<u8>) -> Self {
        TensorData { ty, n_elements, bytes: Bytes::Owned(bytes) }
    }

    pub fn as_bytes(&self) -> &[u8] {
        match &self.bytes {
            Bytes::Borrowed(b) => b,
            Bytes::Owned(v) => v,
        }
    }

    pub fn len(&self) -> usize {
        self.as_bytes().len()
    }

    pub fn is_empty(&self) -> bool {
        self.as_bytes().is_empty()
    }

    /// Zero-copy view of an F32 tensor. Fails when the type is not F32 or the bytes are not
    /// 4-byte aligned (a misaligned mapping, or a caller passing a hand-built slice); in that case
    /// [`TensorData::dequantise_f32`] still returns the values, it just copies them.
    pub fn f32(&self) -> Result<&[f32]> {
        if self.ty != GgmlType::F32 {
            bail!(
                "f32() reads F32 storage only, this tensor is {}; use dequantise_f32()",
                self.ty.name()
            );
        }
        bytemuck::try_cast_slice(self.as_bytes())
            .map_err(|e| anyhow!("F32 tensor bytes are not a 4-byte-aligned f32 slice ({e})"))
    }

    /// Weights as f32. F32 is a straight copy, F16 a half->f32 conversion, the block formats are
    /// dequantised per the layout documented in [`crate::gguf::dequant`].
    pub fn dequantise_f32(&self) -> Result<Vec<f32>> {
        dequantise(self.ty, self.as_bytes(), self.n_elements)
    }
}

/// Statistics of one dequantised tensor, what `--tensor NAME` prints.
#[derive(Clone, Debug)]
pub struct TensorStats {
    pub name: String,
    pub ty: GgmlType,
    pub dims: Vec<u64>,
    pub elements: u64,
    pub bytes: u64,
    pub count: u64,
    pub nan: u64,
    pub min: f32,
    pub max: f32,
    pub mean: f64,
    pub first: Vec<f32>,
}

enum Storage {
    Mapped(Mmap),
    Owned(Vec<u8>),
}

impl Storage {
    fn bytes(&self) -> &[u8] {
        match self {
            Storage::Mapped(m) => &m[..],
            Storage::Owned(v) => v,
        }
    }
}

/// A parsed GGUF file. Holds the mapping, so tensor slices stay valid for its lifetime.
pub struct GgufFile {
    storage: Storage,
    pub version: u32,
    pub tensor_count: u64,
    pub metadata_count: u64,
    pub metadata: Metadata,
    pub tensors: Vec<TensorInfo>,
    tensor_index: HashMap<String, usize>,
    /// `general.alignment` from the metadata, 32 when absent.
    pub alignment: u64,
    /// Bytes the header (through the tensor table) actually used, before alignment padding.
    pub header_len: u64,
    /// Absolute file offset where tensor data starts, i.e. `header_len` rounded up to `alignment`.
    pub data_offset: u64,
}

impl std::fmt::Debug for GgufFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GgufFile")
            .field("version", &self.version)
            .field("tensor_count", &self.tensor_count)
            .field("metadata_count", &self.metadata_count)
            .field("metadata", &self.metadata)
            .field("tensors", &self.tensors)
            .field("alignment", &self.alignment)
            .field("header_len", &self.header_len)
            .field("data_offset", &self.data_offset)
            .field("bytes", &self.len())
            .finish()
    }
}

impl GgufFile {
    /// Memory-map a file and parse its header, metadata and tensor table.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let file = File::open(path).with_context(|| format!("cannot open {}", path.display()))?;
        let len = file
            .metadata()
            .with_context(|| format!("cannot stat {}", path.display()))?
            .len();
        if len < 8 {
            bail!("{} is {len} bytes, too small for a GGUF header", path.display());
        }
        // SAFETY: the map is read-only. memmap2 requires that nothing truncates or writes the file
        // while it is mapped; a model file is opened read-only and the caller owns it.
        let map = unsafe { Mmap::map(&file) }
            .with_context(|| format!("cannot mmap {}", path.display()))?;
        Self::from_storage(Storage::Mapped(map))
    }

    /// Parse from bytes already in memory. This is what the tests use; it exercises the same path
    /// as [`GgufFile::open`] apart from the mapping itself.
    pub fn from_bytes(bytes: Vec<u8>) -> Result<Self> {
        Self::from_storage(Storage::Owned(bytes))
    }

    fn from_storage(storage: Storage) -> Result<Self> {
        let parsed = reader::parse(storage.bytes())?;
        let file_len = storage.bytes().len() as u64;

        for tensor in &parsed.tensors {
            let nbytes = tensor.byte_size().with_context(|| {
                format!("tensor {:?} has dims {:?}", tensor.name, tensor.dims)
            })?;
            let start = parsed.data_offset.checked_add(tensor.offset).ok_or_else(|| {
                anyhow!("tensor {:?} offset {} overflows the data section", tensor.name, tensor.offset)
            })?;
            let end = start.checked_add(nbytes).ok_or_else(|| {
                anyhow!("tensor {:?} byte range overflows", tensor.name)
            })?;
            if end > file_len {
                bail!(
                    "tensor {:?} needs bytes {start}..{end} but the file is only {file_len} bytes \
                     (truncated file, or the tensor table does not match the data section)",
                    tensor.name
                );
            }
        }

        let mut tensor_index = HashMap::with_capacity(parsed.tensors.len());
        for (i, tensor) in parsed.tensors.iter().enumerate() {
            tensor_index.entry(tensor.name.clone()).or_insert(i);
        }

        Ok(GgufFile {
            storage,
            version: parsed.version,
            tensor_count: parsed.tensor_count,
            metadata_count: parsed.metadata_count,
            metadata: parsed.metadata,
            tensors: parsed.tensors,
            tensor_index,
            alignment: parsed.alignment,
            header_len: parsed.header_len,
            data_offset: parsed.data_offset,
        })
    }

    /// Total file size in bytes.
    pub fn len(&self) -> u64 {
        self.storage.bytes().len() as u64
    }

    pub fn is_empty(&self) -> bool {
        self.storage.bytes().is_empty()
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensor_index.get(name).and_then(|&i| self.tensors.get(i))
    }

    /// The raw bytes of one tensor, as a borrowed slice of the map.
    pub fn tensor_data(&self, info: &TensorInfo) -> Result<TensorData<'_>> {
        let nbytes = info.byte_size()?;
        let start = self
            .data_offset
            .checked_add(info.offset)
            .ok_or_else(|| anyhow!("tensor {:?} offset overflows", info.name))?;
        let end = start.checked_add(nbytes).ok_or_else(|| anyhow!("tensor {:?} range overflows", info.name))?;
        let start = usize::try_from(start).context("tensor start does not fit in usize")?;
        let end = usize::try_from(end).context("tensor end does not fit in usize")?;
        let slice = self.storage.bytes().get(start..end).ok_or_else(|| {
            anyhow!(
                "tensor {:?} range {start}..{end} is outside the {} byte file",
                info.name,
                self.len()
            )
        })?;
        Ok(TensorData::borrowed(info.ty, info.n_elements(), slice))
    }

    pub fn tensor_data_by_name(&self, name: &str) -> Result<TensorData<'_>> {
        let info = self
            .tensor(name)
            .ok_or_else(|| anyhow!("no tensor named {name:?} in this file ({} tensors)", self.tensors.len()))?;
        self.tensor_data(info)
    }

    /// Dequantise one tensor and summarise it: the check a human runs to see plausible weights.
    pub fn tensor_stats(&self, name: &str) -> Result<TensorStats> {
        let info = self
            .tensor(name)
            .ok_or_else(|| anyhow!("no tensor named {name:?} in this file ({} tensors)", self.tensors.len()))?
            .clone();
        let values = self.tensor_data(&info)?.dequantise_f32()?;

        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        let mut sum = 0.0f64;
        let mut nan = 0u64;
        for &v in &values {
            if v.is_nan() {
                nan += 1;
                continue;
            }
            if v < min {
                min = v;
            }
            if v > max {
                max = v;
            }
            sum += v as f64;
        }
        let finite = values.len() as u64 - nan;
        let (min, max, mean) = if finite == 0 {
            (f32::NAN, f32::NAN, f64::NAN)
        } else {
            (min, max, sum / finite as f64)
        };

        Ok(TensorStats {
            name: info.name.clone(),
            ty: info.ty,
            dims: info.dims.clone(),
            elements: info.n_elements(),
            bytes: info.byte_size()?,
            count: values.len() as u64,
            nan,
            min,
            max,
            mean,
            first: values.iter().take(8).copied().collect(),
        })
    }

    /// Human dump: header, every metadata key, the tensor table.
    pub fn dump_human(&self, model: &str, stats: Option<&TensorStats>) -> Result<String> {
        dump::human(self, model, stats)
    }

    /// The same dump as one JSON object, plus `tensor_stats` when the caller asked for a tensor.
    pub fn dump_json(&self, model: &str, stats: Option<&TensorStats>) -> Result<String> {
        dump::json(self, model, stats)
    }
}
