//! Byte-level GGUF parsing: header, metadata values, tensor table, data section offset.
//!
//! Every read goes through [`Cursor`], which bounds-checks and reports the offset it failed at:
//! a truncated or corrupt file produces a message with the byte position, never a panic.

use super::{Array, GgmlType, Metadata, TensorInfo, Value, ValueType};
use anyhow::{anyhow, bail, Context, Result};

/// A GGUF array may be at most this many items. Guards against a corrupt length claiming billions
/// of elements and turning a parse error into an out-of-memory abort.
const MAX_ARRAY_ITEMS: u64 = 1 << 26;

/// Sanity ceiling on tensor rank; ggml uses at most 4, the spec has no fixed limit.
const MAX_DIMS: u32 = 8;

pub(crate) struct Parsed {
    pub version: u32,
    pub tensor_count: u64,
    pub metadata_count: u64,
    pub metadata: Metadata,
    pub tensors: Vec<TensorInfo>,
    pub alignment: u64,
    pub header_len: u64,
    pub data_offset: u64,
}

pub(crate) struct Cursor<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    pub(crate) fn new(buf: &'a [u8]) -> Self {
        Cursor { buf, pos: 0 }
    }

    pub(crate) fn pos(&self) -> usize {
        self.pos
    }

    pub(crate) fn remaining(&self) -> usize {
        self.buf.len() - self.pos
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| anyhow!("offset overflow at byte {}", self.pos))?;
        let slice = self.buf.get(self.pos..end).ok_or_else(|| {
            anyhow!(
                "unexpected end of data: need {n} bytes at offset {}, the file has {}",
                self.pos,
                self.buf.len()
            )
        })?;
        self.pos = end;
        Ok(slice)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N]> {
        let slice = self.take(N)?;
        let mut out = [0u8; N];
        out.copy_from_slice(slice);
        Ok(out)
    }

    pub(crate) fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    pub(crate) fn i8(&mut self) -> Result<i8> {
        Ok(self.u8()? as i8)
    }

    pub(crate) fn u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.array::<2>()?))
    }

    pub(crate) fn i16(&mut self) -> Result<i16> {
        Ok(i16::from_le_bytes(self.array::<2>()?))
    }

    pub(crate) fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.array::<4>()?))
    }

    pub(crate) fn i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.array::<4>()?))
    }

    pub(crate) fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.array::<8>()?))
    }

    pub(crate) fn i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.array::<8>()?))
    }

    pub(crate) fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.array::<4>()?))
    }

    pub(crate) fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.array::<8>()?))
    }

    pub(crate) fn bool(&mut self) -> Result<bool> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            other => bail!(
                "invalid GGUF bool {other} at offset {}: the format stores 0 or 1",
                self.pos - 1
            ),
        }
    }

    /// `string8`: u64 byte length, then that many UTF-8 bytes.
    pub(crate) fn string(&mut self) -> Result<String> {
        let start = self.pos;
        let len = self.u64()?;
        let len = usize::try_from(len)
            .with_context(|| format!("string length {len} at offset {start} does not fit in usize"))?;
        if len > self.remaining() {
            bail!(
                "string at offset {start} claims {len} bytes but only {} remain",
                self.remaining()
            );
        }
        let raw = self.take(len)?;
        let text = std::str::from_utf8(raw)
            .with_context(|| format!("string at offset {start} is not valid UTF-8"))?;
        Ok(text.to_owned())
    }
}

pub(crate) fn parse(bytes: &[u8]) -> Result<Parsed> {
    let mut cursor = Cursor::new(bytes);

    let magic = cursor.array::<4>().context("reading the GGUF magic")?;
    if &magic != b"GGUF" {
        bail!(
            "not a GGUF file: magic is {:02x?} ({:?}), expected b\"GGUF\"",
            magic,
            String::from_utf8_lossy(&magic)
        );
    }

    let version = cursor.u32().context("reading the GGUF version")?;
    if version == 1 {
        bail!(
            "GGUF v1 is not supported: v1 stores u32 counts, u32 dims and u32 offsets, and llama.cpp \
             changed that in v2. Re-export the model with a current llama.cpp/gguf writer."
        );
    }
    if version != 2 && version != 3 {
        bail!("unsupported GGUF version {version}: this reader accepts v2 and v3");
    }

    let tensor_count = cursor.u64().context("reading the tensor count")?;
    let metadata_count = cursor.u64().context("reading the metadata count")?;

    // Minimum on-disk cost: 8-byte key/length + 4-byte type + at least 1 byte of payload.
    if metadata_count > cursor.remaining() as u64 {
        bail!(
            "metadata count {metadata_count} cannot fit in the {} bytes after the header",
            cursor.remaining()
        );
    }
    if tensor_count > cursor.remaining() as u64 {
        bail!(
            "tensor count {tensor_count} cannot fit in the {} bytes after the header",
            cursor.remaining()
        );
    }

    let mut metadata = Metadata::default();
    for i in 0..metadata_count {
        let key_start = cursor.pos();
        let key = cursor
            .string()
            .with_context(|| format!("reading the name of metadata entry {i}"))?;
        let code = cursor
            .u32()
            .with_context(|| format!("reading the type of metadata entry {key:?}"))?;
        let ty = ValueType::from_code(code)
            .with_context(|| format!("metadata entry {key:?} at offset {key_start}"))?;
        let value = read_value(&mut cursor, ty, 0)
            .with_context(|| format!("reading the value of metadata entry {key:?}"))?;
        metadata.insert(key, value);
    }

    let mut tensors = Vec::with_capacity(usize::try_from(tensor_count).unwrap_or(0).min(4096));
    for i in 0..tensor_count {
        let name = cursor
            .string()
            .with_context(|| format!("reading the name of tensor {i}"))?;
        let n_dims = cursor
            .u32()
            .with_context(|| format!("reading the rank of tensor {name:?}"))?;
        if n_dims > MAX_DIMS {
            bail!("tensor {name:?} declares {n_dims} dimensions, more than the {MAX_DIMS} supported");
        }
        let mut dims = Vec::with_capacity(n_dims as usize);
        for d in 0..n_dims {
            dims.push(
                cursor
                    .u64()
                    .with_context(|| format!("reading dimension {d} of tensor {name:?}"))?,
            );
        }
        let code = cursor
            .u32()
            .with_context(|| format!("reading the type of tensor {name:?}"))?;
        let ty = GgmlType::from_code(code)
            .with_context(|| format!("tensor {name:?} in the tensor table"))?;
        let offset = cursor
            .u64()
            .with_context(|| format!("reading the data offset of tensor {name:?}"))?;
        tensors.push(TensorInfo { name, dims, ty, offset });
    }

    let header_len = cursor.pos() as u64;

    let alignment = match metadata.get("general.alignment") {
        None => 32,
        Some(value) => value.as_u64().ok_or_else(|| {
            anyhow!("general.alignment must be an unsigned integer, found {:?}", value.value_type())
        })?,
    };
    if alignment == 0 || !alignment.is_power_of_two() {
        bail!("general.alignment is {alignment}, which is not a power of two");
    }

    let data_offset = align_up(header_len, alignment).ok_or_else(|| {
        anyhow!("aligning the header length {header_len} to {alignment} overflows")
    })?;
    // A file with no tensors legitimately ends at the header (llama.cpp only pads in front of
    // tensor data); anything that does carry tensors must have its data section inside the file.
    if !tensors.is_empty() && data_offset > bytes.len() as u64 {
        bail!(
            "tensor data starts at byte {data_offset} (header {header_len} bytes, aligned to {alignment}) \
             but the file is only {} bytes",
            bytes.len()
        );
    }

    Ok(Parsed {
        version,
        tensor_count,
        metadata_count,
        metadata,
        tensors,
        alignment,
        header_len,
        data_offset,
    })
}

fn read_value(cursor: &mut Cursor<'_>, ty: ValueType, depth: u8) -> Result<Value> {
    Ok(match ty {
        ValueType::U8 => Value::U8(cursor.u8()?),
        ValueType::I8 => Value::I8(cursor.i8()?),
        ValueType::U16 => Value::U16(cursor.u16()?),
        ValueType::I16 => Value::I16(cursor.i16()?),
        ValueType::U32 => Value::U32(cursor.u32()?),
        ValueType::I32 => Value::I32(cursor.i32()?),
        ValueType::F32 => Value::F32(cursor.f32()?),
        ValueType::Bool => Value::Bool(cursor.bool()?),
        ValueType::String => Value::String(cursor.string()?),
        ValueType::U64 => Value::U64(cursor.u64()?),
        ValueType::I64 => Value::I64(cursor.i64()?),
        ValueType::F64 => Value::F64(cursor.f64()?),
        ValueType::Array => {
            let start = cursor.pos();
            let item_code = cursor.u32()?;
            let item_type = ValueType::from_code(item_code)
                .with_context(|| format!("array element type at offset {start}"))?;
            let len = cursor.u64()?;
            if len > MAX_ARRAY_ITEMS {
                bail!("array at offset {start} declares {len} items, above the {MAX_ARRAY_ITEMS} limit");
            }
            if len > cursor.remaining() as u64 {
                bail!(
                    "array at offset {start} declares {len} items but only {} bytes remain",
                    cursor.remaining()
                );
            }
            if item_type == ValueType::Array && depth >= 1 {
                bail!(
                    "array at offset {start} nests arrays deeper than one level, which this reader \
                     does not support: the spec only guarantees array-of-array"
                );
            }
            let child_depth = if item_type == ValueType::Array { depth + 1 } else { depth };
            let len = usize::try_from(len).context("array length does not fit in usize")?;
            let mut items = Vec::with_capacity(len.min(1024));
            for _ in 0..len {
                items.push(read_value(cursor, item_type, child_depth)?);
            }
            Value::Array(Array { item_type, items })
        }
    })
}

pub(crate) fn align_up(value: u64, align: u64) -> Option<u64> {
    value.checked_add(align - 1).map(|v| v / align * align)
}
