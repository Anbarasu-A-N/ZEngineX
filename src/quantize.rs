//! Offline quantization of GGUF files (F32/F16 -> F16, Q8_0 or Q4_0), streaming in bounded
//! chunks so a laptop can convert a model larger than its RAM.
//!
//! Quality policy: norms and MoE routers are never quantized (they are tiny and sensitive),
//! and unless `pure` is set the output projection is kept at Q8_0 when targeting Q4_0.
//! Always measure the result with `zx compare`.
use crate::bail;
use crate::error::{Error, Result};
use crate::ffi;
use crate::gguf::{self, type_name, TensorSpec, Value};
use crate::model::open_gguf;
use crate::pool::{split, SendPtr, ThreadPool};
use std::io::{BufWriter, Write};
use std::path::Path;

#[derive(Debug, Default)]
pub struct QuantReport {
    pub quantized: usize,
    pub copied: usize,
    pub requantized: usize,
    pub bytes_in: u64,
    pub bytes_out: u64,
}

pub fn parse_type(s: &str) -> Result<u32> {
    Ok(match s.to_ascii_lowercase().as_str() {
        "f16" => ffi::F16,
        "q8_0" | "q8" => ffi::Q8_0,
        "q4_0" | "q4" => ffi::Q4_0,
        other => bail!("unknown quantization type '{other}' (use f16, q8_0 or q4_0)"),
    })
}

fn file_type(t: u32) -> u32 {
    match t {
        ffi::F16 => 1,
        ffi::Q4_0 => 2,
        ffi::Q8_0 => 7,
        _ => 0,
    }
}

/// Decides the output type of one tensor.
pub fn target_type(name: &str, dims: &[u64], src: u32, target: u32, pure: bool) -> u32 {
    let quantizable = dims.len() >= 2
        && !name.contains("_norm")
        && !name.contains("ffn_gate_inp")
        && ffi::type_supported(src)
        && ffi::row_bytes(target, dims[0] as usize) > 0;
    if !quantizable {
        return src;
    }
    if !pure && target == ffi::Q4_0 && name == "output.weight" {
        return ffi::Q8_0;
    }
    target
}

pub fn quantize_file(input: &Path, output: &Path, target: u32, pure: bool, pool: &ThreadPool) -> Result<QuantReport> {
    if !matches!(target, ffi::F16 | ffi::Q8_0 | ffi::Q4_0) {
        bail!("unsupported target type {}", type_name(target));
    }
    if input.canonicalize().ok() == output.canonicalize().ok() && output.exists() {
        bail!("output must differ from input");
    }
    let (map, g) = open_gguf(input)?;
    let mut meta = g.meta.clone();
    meta.insert("general.file_type".into(), Value::U32(file_type(target)));
    meta.insert("general.quantized_by".into(), Value::Str("ZEngineX".into()));
    meta.insert("general.alignment".into(), Value::U32(g.alignment as u32));

    let plan: Vec<(u32, TensorSpec)> = g
        .tensors
        .iter()
        .map(|t| {
            let ot = target_type(&t.name, &t.dims, t.ty, target, pure);
            let nbytes = if ot == t.ty { t.nbytes } else { (t.rows() * ffi::row_bytes(ot, t.cols())) as u64 };
            (ot, TensorSpec { name: t.name.clone(), dims: t.dims.clone(), ty: ot, nbytes })
        })
        .collect();
    let specs: Vec<TensorSpec> =
        plan.iter().map(|(_, s)| TensorSpec { name: s.name.clone(), dims: s.dims.clone(), ty: s.ty, nbytes: s.nbytes }).collect();

    let file = std::fs::File::create(output).map_err(|e| Error(format!("cannot create {}: {e}", output.display())))?;
    let mut w = BufWriter::with_capacity(8 << 20, file);
    gguf::write_header(&mut w, &meta, &specs, g.alignment)?;

    let mut rep = QuantReport::default();
    for (t, (ot, spec)) in g.tensors.iter().zip(&plan) {
        let src = &map[t.offset as usize..(t.offset + t.nbytes) as usize];
        rep.bytes_in += t.nbytes;
        rep.bytes_out += spec.nbytes;
        if *ot == t.ty {
            gguf::write_tensor_data(&mut w, src, g.alignment)?;
            rep.copied += 1;
            continue;
        }
        if t.ty != ffi::F32 && t.ty != ffi::F16 {
            rep.requantized += 1;
        }
        rep.quantized += 1;
        let (rows, cols) = (t.rows(), t.cols());
        let (irb, orb) = (ffi::row_bytes(t.ty, cols), ffi::row_bytes(*ot, cols));
        let chunk_rows = ((64usize << 20) / orb.max(1)).clamp(1, rows.max(1));
        let mut buf = vec![0u8; chunk_rows * orb];
        let mut r = 0;
        while r < rows {
            let m = chunk_rows.min(rows - r);
            let bp = SendPtr(buf.as_mut_ptr());
            let srow = &src[r * irb..(r + m) * irb];
            let ot = *ot;
            pool.run(|i, nt| {
                let (a, b) = split(m, i, nt);
                let mut tmp = vec![0f32; cols];
                for j in a..b {
                    ffi::dequant_row(&srow[j * irb..(j + 1) * irb], t.ty, &mut tmp);
                    // SAFETY: each thread writes its own rows of `buf`.
                    let dst = unsafe { std::slice::from_raw_parts_mut(bp.get().add(j * orb), orb) };
                    ffi::quantize_row(&tmp, ot, dst);
                }
            });
            w.write_all(&buf[..m * orb])?;
            r += m;
        }
        let pad = (g.alignment - spec.nbytes % g.alignment) % g.alignment;
        w.write_all(&vec![0u8; pad as usize])?;
    }
    w.flush()?;
    Ok(rep)
}
