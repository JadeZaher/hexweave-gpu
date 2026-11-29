//! Trace gates: the pulse-path gradient through the unit clip and their Adam step; see
//! CONNECTED.md §Trace memory.

use super::{Read, Traces, COUNT, GATE_LIMIT};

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
    pub fn step_gates(&mut self, gradient: &[f64; COUNT], rate: f64) {
        const BETAS: (f64, f64) = (0.9, 0.999);
        self.gate_step += 1;
        let step = self.gate_step as i32;
        for (k, gradient) in gradient.iter().enumerate() {
            let m = BETAS.0 * f64::from(self.moments[k]) + (1.0 - BETAS.0) * gradient;
            let v = BETAS.1 * f64::from(self.moments[COUNT + k])
                + (1.0 - BETAS.1) * gradient * gradient;
            self.moments[k] = m as f32;
            self.moments[COUNT + k] = v as f32;
            let corrected =
                (m / (1.0 - BETAS.0.powi(step))) / ((v / (1.0 - BETAS.1.powi(step))).sqrt() + 1e-8);
            let gate = f64::from(self.gates[k]) - rate * corrected;
            self.gates[k] = gate.clamp(-f64::from(GATE_LIMIT), f64::from(GATE_LIMIT)) as f32;
        }
    }
}
