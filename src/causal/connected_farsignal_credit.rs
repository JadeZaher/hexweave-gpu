//! Far-credit rank of the pointed row (measure-only; see AGENTS.md §Far signal, "Credit rank").

/// One observation: the pointed row's rank among the deep rows by `u = -c` (1 = best), its
/// z-score `z_m`, and the best z-score over all rows.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(in crate::causal) struct CreditRank {
    pub rank: usize,
    pub z_pointed: f64,
    pub top_z: f64,
    pub rows: usize,
}

/// Ranks row `pointed` by `u_j = -c_j` (`c_j = dL/d attention on row j`); None for fewer than two
/// rows, a flat `u` (zero std) or a row out of range. Ties count against the pointed row.
pub(in crate::causal) fn credit_rank(c: &[f64], pointed: usize) -> Option<CreditRank> {
    let rows = c.len();
    let u_pointed = -*c.get(pointed)?;
    if rows < 2 {
        return None;
    }
    let mean = c.iter().map(|c| -c).sum::<f64>() / rows as f64;
    let variance = c.iter().map(|c| (-c - mean).powi(2)).sum::<f64>() / rows as f64;
    let std = variance.sqrt();
    if !(std > 0.0 && std.is_finite()) {
        return None;
    }
    let rank = 1 + c.iter().enumerate().filter(|(j, c)| *j != pointed && -**c >= u_pointed).count();
    let top = c.iter().map(|c| -c).fold(f64::NEG_INFINITY, f64::max);
    Some(CreditRank { rank, z_pointed: (u_pointed - mean) / std, top_z: (top - mean) / std, rows })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rank_and_z_follow_the_negated_adjoint() {
        // u = [-1, 3, 0, 0]: row 1 is best (rank 1), row 2 ties row 3 and loses the tie.
        let c = [1.0, -3.0, 0.0, 0.0];
        let best = credit_rank(&c, 1).expect("rank");
        assert_eq!((best.rank, best.rows), (1, 4));
        assert!((best.z_pointed - best.top_z).abs() < 1e-12 && best.z_pointed > 1.0);
        assert_eq!(credit_rank(&c, 2).expect("rank").rank, 3);
        assert_eq!(credit_rank(&c, 0).expect("rank").rank, 4);
        assert!(credit_rank(&[0.5, 0.5, 0.5], 1).is_none() && credit_rank(&[1.0], 0).is_none());
    }
}
