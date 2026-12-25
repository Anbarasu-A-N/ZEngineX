//! Output-quality measurement: perplexity of a model on a text, and the divergence of a test
//! model (e.g. a quantized one) from a reference model on the same tokens, teacher-forced.
use crate::bail;
use crate::error::Result;
use crate::model::Model;
use crate::pool::ThreadPool;
use crate::sampler::argmax;

#[derive(Debug, Clone, Default)]
pub struct QualityReport {
    pub tokens: usize,
    pub ppl_ref: f64,
    pub ppl_test: Option<f64>,
    pub mean_kl: Option<f64>,
    pub max_kl: Option<f64>,
    pub top1_agreement: Option<f64>,
}

fn log_softmax(x: &[f32]) -> Vec<f64> {
    let m = x.iter().fold(f32::NEG_INFINITY, |a, &b| a.max(b)) as f64;
    let lse = x.iter().map(|&v| (v as f64 - m).exp()).sum::<f64>().ln() + m;
    x.iter().map(|&v| v as f64 - lse).collect()
}

/// Feeds `tokens` through `reference` (and `test`, if given) in chunks of `chunk` and scores
/// every next-token prediction.
pub fn evaluate(pool: &ThreadPool, reference: &Model, test: Option<&Model>, tokens: &[u32], chunk: usize) -> Result<QualityReport> {
    if tokens.len() < 2 {
        bail!("need at least 2 tokens to evaluate");
    }
    if let Some(t) = test {
        if t.cfg.n_vocab != reference.cfg.n_vocab {
            bail!("models have different vocabularies ({} vs {})", reference.cfg.n_vocab, t.cfg.n_vocab);
        }
    }
    let inputs = &tokens[..tokens.len() - 1];
    let nv = reference.cfg.n_vocab;
    let mut sa = reference.new_session(inputs.len());
    let mut sb = test.map(|t| t.new_session(inputs.len()));
    let (mut nll_a, mut nll_b, mut kl_sum, mut kl_max, mut agree) = (0f64, 0f64, 0f64, 0f64, 0usize);
    let mut pos = 0;
    for part in inputs.chunks(chunk.max(1)) {
        let la = reference.forward(pool, &mut sa, part, true)?;
        let lb = match (test, sb.as_mut()) {
            (Some(t), Some(s)) => Some(t.forward(pool, s, part, true)?),
            _ => None,
        };
        for i in 0..part.len() {
            let target = tokens[pos + i + 1] as usize;
            let a = log_softmax(&la[i * nv..(i + 1) * nv]);
            nll_a -= a[target];
            if let Some(lb) = &lb {
                let row = &lb[i * nv..(i + 1) * nv];
                let b = log_softmax(row);
                nll_b -= b[target];
                let kl: f64 = a.iter().zip(&b).map(|(x, y)| x.exp() * (x - y)).sum();
                kl_sum += kl;
                kl_max = kl_max.max(kl);
                agree += usize::from(argmax(&la[i * nv..(i + 1) * nv]) == argmax(row));
            }
        }
        pos += part.len();
    }
    let n = inputs.len() as f64;
    Ok(QualityReport {
        tokens: inputs.len(),
        ppl_ref: (nll_a / n).exp(),
        ppl_test: test.map(|_| (nll_b / n).exp()),
        mean_kl: test.map(|_| kl_sum / n),
        max_kl: test.map(|_| kl_max),
        top1_agreement: test.map(|_| agree as f64 / n),
    })
}
