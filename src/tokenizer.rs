//! SentencePiece-style ("llama") tokenizer read from GGUF metadata: highest-score merges of
//! adjacent symbols, with byte fallback. GPT-2-style BPE is on the roadmap.
use crate::bail;
use crate::error::{Error, Result};
use crate::gguf::Gguf;
use std::collections::HashMap;

const SPACE: char = '\u{2581}';
const TYPE_CONTROL: i32 = 3;
const TYPE_BYTE: i32 = 6;

pub struct Tokenizer {
    pieces: Vec<String>,
    scores: Vec<f32>,
    types: Vec<i32>,
    map: HashMap<String, u32>,
    byte_tok: [Option<u32>; 256],
    unk: Option<u32>,
    pub bos: Option<u32>,
    pub eos: Option<u32>,
    pub add_bos: bool,
    add_space_prefix: bool,
}

fn byte_of(piece: &str) -> Option<u8> {
    let hex = piece.strip_prefix("<0x")?.strip_suffix('>')?;
    if hex.len() == 2 {
        u8::from_str_radix(hex, 16).ok()
    } else {
        None
    }
}

impl Tokenizer {
    pub fn from_gguf(g: &Gguf) -> Result<Tokenizer> {
        let model = g.get_str("tokenizer.ggml.model").unwrap_or("none");
        if model != "llama" {
            bail!("tokenizer '{model}' is not supported yet (only SentencePiece 'llama'); pass token ids with --tokens");
        }
        let pieces: Vec<String> = g
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_array())
            .ok_or_else(|| Error("GGUF has no tokenizer.ggml.tokens".into()))?
            .iter()
            .map(|v| v.as_str().unwrap_or("").to_string())
            .collect();
        let n = pieces.len();
        let arr_f = |k: &str| g.get(k).and_then(|v| v.as_array()).map(|a| a.iter().map(|x| x.as_f64().unwrap_or(0.0) as f32).collect::<Vec<_>>());
        let scores = arr_f("tokenizer.ggml.scores").unwrap_or_else(|| vec![0.0; n]);
        let types: Vec<i32> = g
            .get("tokenizer.ggml.token_type")
            .and_then(|v| v.as_array())
            .map(|a| a.iter().map(|x| x.as_f64().unwrap_or(1.0) as i32).collect())
            .unwrap_or_else(|| vec![1; n]);
        if scores.len() != n || types.len() != n {
            bail!("tokenizer arrays have inconsistent lengths");
        }
        let mut map = HashMap::new();
        let mut byte_tok = [None; 256];
        for (i, p) in pieces.iter().enumerate() {
            if let Some(b) = byte_of(p) {
                if types[i] == TYPE_BYTE || types[i] == 1 {
                    byte_tok[b as usize] = Some(i as u32);
                    continue;
                }
            }
            if types[i] != TYPE_CONTROL && types[i] != TYPE_BYTE {
                map.entry(p.clone()).or_insert(i as u32);
            }
        }
        let id = |k: &str| g.get_u64(k).map(|v| v as u32).filter(|&v| (v as usize) < n);
        Ok(Tokenizer {
            unk: id("tokenizer.ggml.unknown_token_id").or_else(|| types.iter().position(|&t| t == 2).map(|p| p as u32)),
            bos: id("tokenizer.ggml.bos_token_id"),
            eos: id("tokenizer.ggml.eos_token_id"),
            add_bos: g.get("tokenizer.ggml.add_bos_token").and_then(|v| v.as_bool()).unwrap_or(true),
            add_space_prefix: g.get("tokenizer.ggml.add_space_prefix").and_then(|v| v.as_bool()).unwrap_or(true),
            pieces,
            scores,
            types,
            map,
            byte_tok,
        })
    }

    pub fn n_vocab(&self) -> usize {
        self.pieces.len()
    }

    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_bos {
            out.extend(self.bos);
        }
        if text.is_empty() {
            return out;
        }
        let mut s = String::with_capacity(text.len() + 3);
        if self.add_space_prefix {
            s.push(SPACE);
        }
        s.extend(text.chars().map(|c| if c == ' ' { SPACE } else { c }));
        let mut syms: Vec<String> = s.chars().map(String::from).collect();
        let mut cand = String::new();
        loop {
            let mut best: Option<(f32, usize)> = None;
            for i in 0..syms.len().saturating_sub(1) {
                cand.clear();
                cand.push_str(&syms[i]);
                cand.push_str(&syms[i + 1]);
                if let Some(&id) = self.map.get(cand.as_str()) {
                    let sc = self.scores[id as usize];
                    if best.map_or(true, |(b, _)| sc > b) {
                        best = Some((sc, i));
                    }
                }
            }
            let Some((_, i)) = best else { break };
            let right = syms.remove(i + 1);
            syms[i].push_str(&right);
        }
        for sym in &syms {
            if let Some(&id) = self.map.get(sym.as_str()) {
                out.push(id);
            } else {
                for b in sym.bytes() {
                    out.extend(self.byte_tok[b as usize].or(self.unk));
                }
            }
        }
        out
    }

    /// Bytes of one token as text (control tokens produce nothing).
    pub fn decode_piece(&self, id: u32) -> Vec<u8> {
        let i = id as usize;
        if i >= self.pieces.len() || self.types[i] == TYPE_CONTROL {
            return Vec::new();
        }
        if let Some(b) = byte_of(&self.pieces[i]) {
            if self.byte_tok[b as usize] == Some(id) {
                return vec![b];
            }
        }
        self.pieces[i].replace(SPACE, " ").into_bytes()
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let bytes: Vec<u8> = ids.iter().flat_map(|&i| self.decode_piece(i)).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// Turns a stream of token bytes into text without splitting multi-byte characters.
#[derive(Default)]
pub struct Utf8Stream {
    pending: Vec<u8>,
}

impl Utf8Stream {
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        match std::str::from_utf8(&self.pending) {
            Ok(s) => {
                let out = s.to_string();
                self.pending.clear();
                out
            }
            Err(e) if e.error_len().is_none() => {
                // incomplete character at the end: emit the complete prefix, keep the rest
                let valid = e.valid_up_to();
                let out = String::from_utf8_lossy(&self.pending[..valid]).into_owned();
                self.pending.drain(..valid);
                out
            }
            Err(_) => {
                let out = String::from_utf8_lossy(&self.pending).into_owned();
                self.pending.clear();
                out
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf8_stream_holds_partial_characters() {
        let mut s = Utf8Stream::default();
        let e = "é".as_bytes();
        assert_eq!(s.push(&e[..1]), "");
        assert_eq!(s.push(&e[1..]), "é");
        assert_eq!(s.push(b"ok"), "ok");
    }

    #[test]
    fn byte_pieces() {
        assert_eq!(byte_of("<0x0A>"), Some(10));
        assert_eq!(byte_of("<0xZZ>"), None);
        assert_eq!(byte_of("hello"), None);
    }
}
