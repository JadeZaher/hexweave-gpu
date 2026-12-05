//! A visit's rebuilt activation cache and its post-visit RMS normalization; see STUDY.md.

use super::super::{attention, ffn, norm, pulse};
use anyhow::Result;
use std::borrow::Cow;

pub(in crate::causal) struct Cache {
    pub(super) attention: attention::Cache,
    pub(super) normalized: norm::Rms,
    pub(super) ffn: ffn::Cache,
    pub(super) pulse: pulse::Cache,
    /// Raw residual-stream output of the visit.
    pub(super) output: Vec<f32>,
    /// Post-visit RMS normalization of the residual stream; Some only under connected `visit_norm`.
    pub(super) output_norm: Option<norm::Rms>,
}

impl Cache {
    /// The output a visit exposes: RMS-normalized under connected `visit_norm`, raw otherwise.
    pub(super) fn visible(&self) -> &[f32] {
        self.output_norm
            .as_ref()
            .map_or(&self.output, |rms| &rms.values)
    }

    /// RMS of the raw output: the normalization's `1/inverse` when normalized, else measured.
    pub(super) fn raw_rms(&self) -> f32 {
        match &self.output_norm {
            Some(rms) => rms.inverse.recip(),
            None => {
                let square: f32 = self.output.iter().map(|v| v * v).sum();
                (square / self.output.len() as f32).sqrt()
            }
        }
    }

    /// Map a visible-output adjoint onto the raw output; the identity without normalization.
    pub(super) fn raw_adjoint<'a>(&self, upstream: &'a [f32]) -> Result<Cow<'a, [f32]>> {
        Ok(match &self.output_norm {
            Some(rms) => Cow::Owned(norm::backward(&rms.values, rms.inverse, upstream)?),
            None => Cow::Borrowed(upstream),
        })
    }

    /// Heap bytes the cache holds (f32 vectors only), for wave activation telemetry.
    pub(in crate::causal) fn bytes(&self) -> usize {
        let (a, f, p) = (&self.attention, &self.ffn, &self.pulse);
        let floats = [
            &a.normalized.values,
            &a.query,
            &a.score_vectors,
            &a.summaries,
            &a.probabilities,
            &a.attended,
            &a.output,
            &a.deep,
            &a.deep_weights,
            &self.normalized.values,
            &f.gate,
            &f.preactivation,
            &f.curved,
            &f.product,
            &f.output,
            &f.mask,
            &p.features,
            &p.latent,
            &p.heads,
            &self.output,
        ]
        .iter()
        .map(|values| values.len())
        .sum::<usize>()
            + self.output_norm.as_ref().map_or(0, |rms| rms.values.len());
        floats * std::mem::size_of::<f32>()
    }

    /// Every cached float's bits in a fixed order, for bitwise equality tests.
    #[cfg(test)]
    pub(in crate::causal) fn bits(&self) -> Vec<u32> {
        let (a, f, p) = (&self.attention, &self.ffn, &self.pulse);
        let scalars = [a.normalized.inverse, self.normalized.inverse, f.down_scale];
        let vectors = [
            &a.normalized.values,
            &a.query,
            &a.score_vectors,
            &a.summaries,
            &a.probabilities,
            &a.attended,
            &a.output,
            &a.deep,
            &self.normalized.values,
            &f.gate,
            &f.preactivation,
            &f.curved,
            &f.product,
            &f.output,
            &f.mask,
            &p.features,
            &p.latent,
            &p.heads,
            &self.output,
        ];
        let norm = self.output_norm.as_ref();
        (vectors.into_iter().flatten())
            .chain(&scalars)
            .chain(&f.controls)
            .chain(norm.map_or(&[][..], |rms| &rms.values))
            .chain(norm.map(|rms| &rms.inverse))
            .map(|value| value.to_bits())
            .collect()
    }

    /// An empty cache standing in for one whose backward already ran (tile-order waves).
    pub(in crate::causal) fn released() -> Self {
        let rms = || norm::Rms {
            values: Vec::new(),
            inverse: 0.0,
        };
        Self {
            attention: attention::Cache {
                normalized: rms(),
                query: Vec::new(),
                score_vectors: Vec::new(),
                summaries: Vec::new(),
                probabilities: Vec::new(),
                attended: Vec::new(),
                output: Vec::new(),
                deep: Vec::new(),
                gate: 0.0,
                deep_weights: Vec::new(),
                distances: Vec::new(),
                pointed: None,
                open_pointer: false,
            },
            normalized: rms(),
            ffn: ffn::Cache {
                gate: Vec::new(),
                preactivation: Vec::new(),
                curved: Vec::new(),
                product: Vec::new(),
                output: Vec::new(),
                controls: [0.0; 3],
                mask: Vec::new(),
                down_scale: 0.0,
            },
            pulse: pulse::Cache {
                features: Vec::new(),
                latent: Vec::new(),
                heads: Vec::new(),
            },
            output: Vec::new(),
            output_norm: None,
        }
    }
}
