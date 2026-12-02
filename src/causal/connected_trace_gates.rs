//! Trace gates: the pulse-path gradient through the unit clip and their Adam step; see
//! CONNECTED.md §Trace memory.

use super::{Read, Traces, COUNT, GATE_LIMIT};
use crate::causal::connected_adam::Betas;

impl Traces {
    /// `dL/dg_k` of one read given `dL/dhistory`, through the unit-clip Jacobian.
    pub fn gate_gradient(read: &Read, adjoint: &[f32]) -> [f64; COUNT] {
        let along: f64 = read
            .history
            .iter()
            .zip(adjoint)
            .map(|(h, a)| f64::from(h * a))
            .sum();
        // unit_clip(s) = s / max(1, |s|): identity inside the ball, (I - h h^T) / |s| outside.
        let sum_adjoint: Vec<f64> = if read.norm <= 1.0 {
            adjoint.iter().map(|a| f64::from(*a)).collect()
        } else {
            let h = read.history.iter().zip(adjoint);
            h.map(|(h, a)| (f64::from(*a) - f64::from(*h) * along) / f64::from(read.norm))
                .collect()
        };
        std::array::from_fn(|k| {
            let part = read.parts[k].iter().zip(&sum_adjoint);
            part.map(|(p, a)| f64::from(*p) * a).sum()
        })
    }

    /// One Adam step of the gates (Kingma & Ba 2014, arXiv:1412.6980), clamped to the limit.
    pub fn step_gates(&mut self, gradient: &[f64; COUNT], rate: f64, betas: Betas) {
        let (decay1, decay2) = (betas.first, betas.second);
        let (gain1, gain2) = (Betas::complement(decay1), Betas::complement(decay2));
        let rate = rate * betas.rate_scale;
        self.gate_step += 1;
        let step = self.gate_step as i32;
        for (k, gradient) in gradient.iter().enumerate() {
            let m = decay1 * f64::from(self.moments[k]) + gain1 * gradient;
            let v = decay2 * f64::from(self.moments[COUNT + k]) + gain2 * gradient * gradient;
            self.moments[k] = m as f32;
            self.moments[COUNT + k] = v as f32;
            let corrected =
                (m / (1.0 - decay1.powi(step))) / ((v / (1.0 - decay2.powi(step))).sqrt() + 1e-8);
            let gate = f64::from(self.gates[k]) - rate * corrected;
            self.gates[k] = gate.clamp(-f64::from(GATE_LIMIT), f64::from(GATE_LIMIT)) as f32;
        }
    }
}

#[cfg(test)]
mod contracts {
    use super::*;

    /// Two gate steps at rate 0.01 on gradients 2 then 1 in every slot.
    fn gates_after(betas: Betas) -> [f32; COUNT] {
        let mut traces = Traces::new(4);
        let start = traces.gates;
        for gradient in [2.0, 1.0] {
            traces.step_gates(&[gradient; COUNT], 0.01, betas);
        }
        std::array::from_fn(|k| traces.gates[k] - start[k])
    }

    #[test]
    fn gate_step_honours_betas_and_is_bit_identical_at_default() {
        // Default: the former literal loop, bit for bit.
        let mut reference = Traces::new(4);
        let (mut m, mut v) = (0.0f64, 0.0f64);
        let start = reference.gates;
        for (index, gradient) in [2.0f64, 1.0].into_iter().enumerate() {
            let step = index as i32 + 1;
            m = 0.9 * f64::from(m as f32) + 0.1 * gradient;
            v = 0.999 * f64::from(v as f32) + 0.001 * gradient * gradient;
            let corrected = (m / (1.0 - 0.9f64.powi(step))) / ((v / (1.0 - 0.999f64.powi(step))).sqrt() + 1e-8);
            reference.gates[0] = (f64::from(reference.gates[0]) - 0.01 * corrected).clamp(-1.0, 1.0) as f32;
        }
        let got = gates_after(Betas::DEFAULT);
        assert_eq!(got[0].to_bits(), (reference.gates[0] - start[0]).to_bits());
        // Hand-computed for (0.5, 0.9): corrected steps 0.999999995 then 0.856912777.
        let slow = gates_after(Betas::new(0.5, 0.9, false));
        assert!((f64::from(slow[0]) + 0.01 * (0.999999995 + 0.856912777)).abs() < 1e-7);
        assert_ne!(slow[0].to_bits(), got[0].to_bits());
    }
}
