//! GGUF (v2/v3) reading and writing. Every read is bounds-checked: a truncated or hostile
//! file produces an error, never a panic or an out-of-bounds read.
use crate::bail;
use crate::error::{Error, Result};
use std::collections::{BTreeMap, HashMap};
use std::io::Write;

const MAGIC: &[u8; 4] = b"GGUF";
const MAX_STRING: u64 = 1 << 28;
const MAX_DIMS: u32 = 4;

/// ggml type id -> (name, block size in values, bytes per block). Lets `inspect` describe
/// and bounds-check tensors even of types the kernels cannot compute with yet.
pub fn type_traits(t: u32) -> Option<(&'static str, u64, u64)> {
    Some(match t {
        0 => ("F32", 1, 4),
        1 => ("F16", 1, 2),
        2 => ("Q4_0", 32, 18),
        3 => ("Q4_1", 32, 20),
        6 => ("Q5_0", 32, 22),
        7 => ("Q5_1", 32, 24),
        8 => ("Q8_0", 32, 34),
        9 => ("Q8_1", 32, 36),
        10 => ("Q2_K", 256, 84),
        11 => ("Q3_K", 256, 110),
        12 => ("Q4_K", 256, 144),
        13 => ("Q5_K", 256, 176),
        14 => ("Q6_K", 256, 210),
        15 => ("Q8_K", 256, 292),
        24 => ("I8", 1, 1),
        25 => ("I16", 1, 2),
        26 => ("I32", 1, 4),
        27 => ("I64", 1, 8),
        28 => ("F64", 1, 8),
        30 => ("BF16", 1, 2),
        _ => return None,
    })
}

pub fn type_name(t: u32) -> String {
    type_traits(t).map(|x| x.0.to_string()).unwrap_or_else(|| format!("type#{t}"))
}

#[derive(Debug, Clone, PartialEq)]
pub enum Value {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    /// (element type id, elements)
    Array(u32, Vec<Value>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl Value {
    pub fn type_id(&self) -> u32 {
        match self {
            Value::U8(_) => 0,
            Value::I8(_) => 1,
            Value::U16(_) => 2,
            Value::I16(_) => 3,
            Value::U32(_) => 4,
            Value::I32(_) => 5,
            Value::F32(_) => 6,
            Value::Bool(_) => 7,
            Value::Str(_) => 8,
            Value::Array(..) => 9,
            Value::U64(_) => 10,
            Value::I64(_) => 11,
            Value::F64(_) => 12,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Value::U8(v) => Some(v as u64),
            Value::U16(v) => Some(v as u64),
            Value::U32(v) => Some(v as u64),
            Value::U64(v) => Some(v),
            Value::I8(v) if v >= 0 => Some(v as u64),
            Value::I16(v) if v >= 0 => Some(v as u64),
            Value::I32(v) if v >= 0 => Some(v as u64),
            Value::I64(v) if v >= 0 => Some(v as u64),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Value::F32(v) => Some(v as f64),
            Value::F64(v) => Some(v),
            _ => self.as_u64().map(|v| v as f64),
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            Value::Str(s) => Some(s),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Value::Bool(b) => Some(b),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[Value]> {
        match self {
            Value::Array(_, v) => Some(v),
            _ => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct TensorInfo {
    pub name: String,
    /// ggml order: dims[0] is the innermost (contiguous) dimension.
    pub dims: Vec<u64>,
    pub ty: u32,
    /// Absolute offset in the file.
    pub offset: u64,
    pub nbytes: u64,
}

impl TensorInfo {
    pub fn cols(&self) -> usize {
        self.dims[0] as usize
    }
    /// Product of all dims after the first.
    pub fn rows(&self) -> usize {
        self.dims[1..].iter().product::<u64>() as usize
    }
    pub fn n_elems(&self) -> u64 {
        self.dims.iter().product()
    }
}

#[derive(Debug, Clone)]
pub struct Gguf {
    pub version: u32,
    pub meta: BTreeMap<String, Value>,
    pub tensors: Vec<TensorInfo>,
    index: HashMap<String, usize>,
    pub alignment: u64,
    pub data_offset: u64,
}

struct Cur<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Cur<'a> {
    fn take(&mut self, n: u64) -> Result<&'a [u8]> {
        let n = usize::try_from(n).map_err(|_| Error("GGUF: length overflow".into()))?;
        if self.b.len() - self.p < n {
            bail!("GGUF: file truncated (needed {n} bytes at offset {})", self.p);
        }
        let s = &self.b[self.p..self.p + n];
        self.p += n;
        Ok(s)
    }
    fn arr<const N: usize>(&mut self) -> Result<[u8; N]> {
        let mut a = [0u8; N];
        a.copy_from_slice(self.take(N as u64)?);
        Ok(a)
    }
    fn u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.arr()?))
    }
    fn u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.arr()?))
    }
    fn string(&mut self) -> Result<String> {
        let n = self.u64()?;
        if n > MAX_STRING {
            bail!("GGUF: string of {n} bytes is implausible");
        }
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    fn value(&mut self, t: u32, depth: u32) -> Result<Value> {
        Ok(match t {
            0 => Value::U8(self.arr::<1>()?[0]),
            1 => Value::I8(self.arr::<1>()?[0] as i8),
            2 => Value::U16(u16::from_le_bytes(self.arr()?)),
            3 => Value::I16(i16::from_le_bytes(self.arr()?)),
            4 => Value::U32(self.u32()?),
            5 => Value::I32(i32::from_le_bytes(self.arr()?)),
            6 => Value::F32(f32::from_le_bytes(self.arr()?)),
            7 => Value::Bool(self.arr::<1>()?[0] != 0),
            8 => Value::Str(self.string()?),
            9 => {
                if depth > 2 {
                    bail!("GGUF: nested arrays too deep");
                }
                let et = self.u32()?;
                let n = self.u64()?;
                // every element takes at least one byte: reject counts the file cannot hold
                if n > (self.b.len() - self.p) as u64 {
                    bail!("GGUF: array of {n} elements exceeds file size");
                }
                let mut v = Vec::with_capacity(n as usize);
                for _ in 0..n {
                    v.push(self.value(et, depth + 1)?);
                }
                Value::Array(et, v)
            }
            10 => Value::U64(self.u64()?),
            11 => Value::I64(i64::from_le_bytes(self.arr()?)),
            12 => Value::F64(f64::from_le_bytes(self.arr()?)),
            _ => bail!("GGUF: unknown metadata value type {t}"),
        })
    }
}

impl Gguf {
    /// Parses the header of a GGUF file held entirely in `bytes` (typically an mmap) and
    /// checks that every tensor lies inside it.
    pub fn parse(bytes: &[u8]) -> Result<Gguf> {
        let mut c = Cur { b: bytes, p: 0 };
        if c.take(4)? != MAGIC {
            bail!("not a GGUF file (bad magic)");
        }
        let version = c.u32()?;
        if !(2..=3).contains(&version) {
            bail!("GGUF version {version} not supported (expected 2 or 3)");
        }
        let n_tensors = c.u64()?;
        let n_kv = c.u64()?;
        if n_tensors > 1 << 24 || n_kv > 1 << 24 {
            bail!("GGUF: implausible counts ({n_tensors} tensors, {n_kv} keys)");
        }
        let mut meta = BTreeMap::new();
        for _ in 0..n_kv {
            let k = c.string()?;
            let t = c.u32()?;
            let v = c.value(t, 0)?;
            meta.insert(k, v);
        }
        let alignment = meta.get("general.alignment").and_then(|v| v.as_u64()).unwrap_or(32);
        if alignment == 0 || !alignment.is_power_of_two() {
            bail!("GGUF: alignment {alignment} is not a power of two");
        }
        let mut raw = Vec::with_capacity(n_tensors as usize);
        for _ in 0..n_tensors {
            let name = c.string()?;
            let nd = c.u32()?;
            if nd == 0 || nd > MAX_DIMS {
                bail!("GGUF: tensor {name} has {nd} dimensions");
            }
            let mut dims = Vec::with_capacity(nd as usize);
            for _ in 0..nd {
                dims.push(c.u64()?);
            }
            let ty = c.u32()?;
            let off = c.u64()?;
            raw.push((name, dims, ty, off));
        }
        let data_offset = (c.p as u64).div_ceil(alignment) * alignment;
        let file_len = bytes.len() as u64;
        let mut tensors = Vec::with_capacity(raw.len());
        let mut index = HashMap::new();
        for (name, dims, ty, off) in raw {
            let (_, blk, bsz) =
                type_traits(ty).ok_or_else(|| Error(format!("GGUF: tensor {name} has unknown ggml type {ty}")))?;
            let n: u64 = dims.iter().try_fold(1u64, |a, &d| a.checked_mul(d)).ok_or_else(|| Error(format!("GGUF: tensor {name} too large")))?;
            if dims[0] % blk != 0 {
                bail!("GGUF: tensor {name}: row of {} values is not a multiple of block size {blk}", dims[0]);
            }
            let nbytes = n / blk * bsz;
            let offset = data_offset
                .checked_add(off)
                .ok_or_else(|| Error(format!("GGUF: tensor {name} offset overflow")))?;
            if offset.checked_add(nbytes).map_or(true, |end| end > file_len) {
                bail!("GGUF: tensor {name} extends past the end of the file (file truncated?)");
            }
            index.insert(name.clone(), tensors.len());
            tensors.push(TensorInfo { name, dims, ty, offset, nbytes });
        }
        Ok(Gguf { version, meta, tensors, index, alignment, data_offset })
    }

    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.index.get(name).map(|&i| &self.tensors[i])
    }

    pub fn get(&self, key: &str) -> Option<&Value> {
        self.meta.get(key)
    }
    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.get(key).and_then(|v| v.as_u64())
    }
    pub fn get_f64(&self, key: &str) -> Option<f64> {
        self.get(key).and_then(|v| v.as_f64())
    }
    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.get(key).and_then(|v| v.as_str())
    }
    pub fn architecture(&self) -> &str {
        self.get_str("general.architecture").unwrap_or("unknown")
    }
}

// ------------------------------------------------------------------ writer

fn w_str(w: &mut impl Write, s: &str) -> std::io::Result<()> {
    w.write_all(&(s.len() as u64).to_le_bytes())?;
    w.write_all(s.as_bytes())
}

fn w_value_body(w: &mut impl Write, v: &Value) -> std::io::Result<()> {
    match v {
        Value::U8(x) => w.write_all(&[*x]),
        Value::I8(x) => w.write_all(&[*x as u8]),
        Value::U16(x) => w.write_all(&x.to_le_bytes()),
        Value::I16(x) => w.write_all(&x.to_le_bytes()),
        Value::U32(x) => w.write_all(&x.to_le_bytes()),
        Value::I32(x) => w.write_all(&x.to_le_bytes()),
        Value::F32(x) => w.write_all(&x.to_le_bytes()),
        Value::Bool(x) => w.write_all(&[*x as u8]),
        Value::Str(s) => w_str(w, s),
        Value::Array(et, items) => {
            w.write_all(&et.to_le_bytes())?;
            w.write_all(&(items.len() as u64).to_le_bytes())?;
            for it in items {
                w_value_body(w, it)?;
            }
            Ok(())
        }
        Value::U64(x) => w.write_all(&x.to_le_bytes()),
        Value::I64(x) => w.write_all(&x.to_le_bytes()),
        Value::F64(x) => w.write_all(&x.to_le_bytes()),
    }
}

/// Description of one tensor to be written: its data is produced later, in order, by the caller.
pub struct TensorSpec {
    pub name: String,
    pub dims: Vec<u64>,
    pub ty: u32,
    pub nbytes: u64,
}

/// Writes a GGUF v3 header for `tensors` (in that order) and returns each tensor's data offset
/// relative to the start of the data section. The caller then calls [`write_tensor_data`]
/// for each tensor in the same order.
pub fn write_header(
    w: &mut impl Write,
    meta: &BTreeMap<String, Value>,
    tensors: &[TensorSpec],
    alignment: u64,
) -> Result<()> {
    let mut head: Vec<u8> = Vec::new();
    head.extend_from_slice(MAGIC);
    head.extend_from_slice(&3u32.to_le_bytes());
    head.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    head.extend_from_slice(&(meta.len() as u64).to_le_bytes());
    for (k, v) in meta {
        w_str(&mut head, k)?;
        head.extend_from_slice(&v.type_id().to_le_bytes());
        w_value_body(&mut head, v)?;
    }
    let mut off = 0u64;
    for t in tensors {
        w_str(&mut head, &t.name)?;
        head.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for d in &t.dims {
            head.extend_from_slice(&d.to_le_bytes());
        }
        head.extend_from_slice(&t.ty.to_le_bytes());
        head.extend_from_slice(&off.to_le_bytes());
        off += t.nbytes.div_ceil(alignment) * alignment;
    }
    let pad = (alignment - head.len() as u64 % alignment) % alignment;
    head.resize(head.len() + pad as usize, 0);
    w.write_all(&head)?;
    Ok(())
}

/// Writes one tensor's bytes followed by padding to `alignment`.
pub fn write_tensor_data(w: &mut impl Write, data: &[u8], alignment: u64) -> Result<()> {
    w.write_all(data)?;
    let pad = (alignment - data.len() as u64 % alignment) % alignment;
    w.write_all(&vec![0u8; pad as usize])?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample() -> Vec<u8> {
        let mut meta = BTreeMap::new();
        meta.insert("general.architecture".to_string(), Value::Str("llama".into()));
        meta.insert("general.alignment".to_string(), Value::U32(32));
        meta.insert(
            "tokenizer.ggml.tokens".to_string(),
            Value::Array(8, vec![Value::Str("a".into()), Value::Str("b".into())]),
        );
        let specs = vec![
            TensorSpec { name: "x".into(), dims: vec![4, 2], ty: 0, nbytes: 32 },
            TensorSpec { name: "y".into(), dims: vec![3], ty: 0, nbytes: 12 },
        ];
        let mut out = Vec::new();
        write_header(&mut out, &meta, &specs, 32).unwrap();
        write_tensor_data(&mut out, &[1u8; 32], 32).unwrap();
        write_tensor_data(&mut out, &[2u8; 12], 32).unwrap();
        out
    }

    #[test]
    fn roundtrip() {
        let b = sample();
        let g = Gguf::parse(&b).unwrap();
        assert_eq!(g.architecture(), "llama");
        let x = g.tensor("x").unwrap();
        assert_eq!((x.cols(), x.rows(), x.nbytes), (4, 2, 32));
        assert_eq!(&b[x.offset as usize..x.offset as usize + 32], &[1u8; 32]);
        let y = g.tensor("y").unwrap();
        assert_eq!(&b[y.offset as usize..y.offset as usize + 12], &[2u8; 12]);
        assert_eq!(g.get("tokenizer.ggml.tokens").unwrap().as_array().unwrap().len(), 2);
    }

    #[test]
    fn truncation_is_an_error_at_every_length() {
        let b = sample();
        for len in 0..b.len() - 20 {
            assert!(Gguf::parse(&b[..len]).is_err(), "len {len} parsed");
        }
    }

    #[test]
    fn bad_magic() {
        let mut b = sample();
        b[0] = b'X';
        assert!(Gguf::parse(&b).unwrap_err().0.contains("magic"));
    }
}
