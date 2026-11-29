//! Linear maps between tile states for the rotation probe: orthogonal Procrustes with one
//! scale and ridge least squares; see CONNECTED.md §Rotation probe.

/// A fitted map `y ~ mean_y + (x - mean_x) A`, `A` row-major `width x width`.
pub(super) struct Map {
    mean_x: Vec<f64>,
    mean_y: Vec<f64>,
    matrix: Vec<f64>,
}

/// Column means of `rows`.
fn mean(rows: &[Vec<f32>], width: usize) -> Vec<f64> {
    let mut total = vec![0.0; width];
    for row in rows {
        total
            .iter_mut()
            .zip(row)
            .for_each(|(t, v)| *t += f64::from(*v));
    }
    total.iter().map(|t| t / rows.len().max(1) as f64).collect()
}

/// `(x - mean_x)^T (y - mean_y)`, `width x width`.
fn cross(x: &[Vec<f32>], y: &[Vec<f32>], mean_x: &[f64], mean_y: &[f64]) -> Vec<f64> {
    let width = mean_x.len();
    let mut out = vec![0.0; width * width];
    for (row_x, row_y) in x.iter().zip(y) {
        let cy: Vec<f64> = row_y
            .iter()
            .zip(mean_y)
            .map(|(v, m)| f64::from(*v) - m)
            .collect();
        for (i, (v, m)) in row_x.iter().zip(mean_x).enumerate() {
            let cx = f64::from(*v) - m;
            let line = &mut out[i * width..(i + 1) * width];
            line.iter_mut().zip(&cy).for_each(|(o, c)| *o += cx * c);
        }
    }
    out
}

/// Cyclic Jacobi eigenvalue algorithm for a symmetric matrix (Golub & Van Loan, Matrix
/// Computations §8.5); returns eigenvalues and eigenvectors as columns.
fn symmetric_eigen(mut a: Vec<f64>, width: usize) -> (Vec<f64>, Vec<f64>) {
    let mut v = vec![0.0; width * width];
    (0..width).for_each(|i| v[i * width + i] = 1.0);
    let total: f64 = a.iter().map(|x| x * x).sum::<f64>().max(f64::MIN_POSITIVE);
    for _ in 0..64 {
        let off: f64 = (0..width * width)
            .filter(|index| index / width != index % width)
            .map(|index| a[index] * a[index])
            .sum();
        if off <= 1e-24 * total {
            break;
        }
        for p in 0..width {
            for q in p + 1..width {
                let apq = a[p * width + q];
                if apq.abs() < 1e-300 {
                    continue;
                }
                let theta = (a[q * width + q] - a[p * width + p]) / (2.0 * apq);
                let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = (t * t + 1.0).sqrt().recip();
                let s = t * c;
                for k in 0..width {
                    let (kp, kq) = (a[k * width + p], a[k * width + q]);
                    a[k * width + p] = c * kp - s * kq;
                    a[k * width + q] = s * kp + c * kq;
                    let (vp, vq) = (v[k * width + p], v[k * width + q]);
                    v[k * width + p] = c * vp - s * vq;
                    v[k * width + q] = s * vp + c * vq;
                }
                for k in 0..width {
                    let (pk, qk) = (a[p * width + k], a[q * width + k]);
                    a[p * width + k] = c * pk - s * qk;
                    a[q * width + k] = s * pk + c * qk;
                }
            }
        }
    }
    ((0..width).map(|i| a[i * width + i]).collect(), v)
}

/// `a b`, both `width x width`.
fn product(a: &[f64], b: &[f64], width: usize) -> Vec<f64> {
    let mut out = vec![0.0; width * width];
    for i in 0..width {
        for k in 0..width {
            let left = a[i * width + k];
            let line = &b[k * width..(k + 1) * width];
            let row = &mut out[i * width..(i + 1) * width];
            row.iter_mut().zip(line).for_each(|(o, r)| *o += left * r);
        }
    }
    out
}

/// Polar factor `M (M^T M)^(-1/2)` of `m`: the orthogonal `U V^T` of its SVD.
fn polar(m: &[f64], width: usize) -> Vec<f64> {
    let mut gram = vec![0.0; width * width];
    for i in 0..width {
        for j in 0..width {
            gram[i * width + j] = (0..width)
                .map(|k| m[k * width + i] * m[k * width + j])
                .sum();
        }
    }
    let (values, vectors) = symmetric_eigen(gram, width);
    let floor = 1e-12
        * values
            .iter()
            .copied()
            .fold(0.0, f64::max)
            .max(f64::MIN_POSITIVE);
    let mut inverse_root = vec![0.0; width * width];
    for i in 0..width {
        for j in 0..width {
            inverse_root[i * width + j] = (0..width)
                .map(|k| {
                    vectors[i * width + k] * vectors[j * width + k] / values[k].max(floor).sqrt()
                })
                .sum();
        }
    }
    product(m, &inverse_root, width)
}

/// Cholesky solve of `a w = b` for symmetric positive definite `a`, every column of `b`.
fn cholesky_solve(a: &[f64], b: &[f64], width: usize) -> Vec<f64> {
    let mut l = vec![0.0; width * width];
    for i in 0..width {
        for j in 0..=i {
            let dot: f64 = (0..j).map(|k| l[i * width + k] * l[j * width + k]).sum();
            l[i * width + j] = if i == j {
                (a[i * width + i] - dot).max(f64::MIN_POSITIVE).sqrt()
            } else {
                (a[i * width + j] - dot) / l[j * width + j]
            };
        }
    }
    let mut w = vec![0.0; width * width];
    for column in 0..width {
        let mut z = vec![0.0; width];
        for i in 0..width {
            let dot: f64 = (0..i).map(|k| l[i * width + k] * z[k]).sum();
            z[i] = (b[i * width + column] - dot) / l[i * width + i];
        }
        for i in (0..width).rev() {
            let dot: f64 = (i + 1..width)
                .map(|k| l[k * width + i] * w[k * width + column])
                .sum();
            w[i * width + column] = (z[i] - dot) / l[i * width + i];
        }
    }
    w
}

impl Map {
    /// The identity map between the centred sets.
    pub fn identity(x: &[Vec<f32>], y: &[Vec<f32>], width: usize) -> Self {
        let mut matrix = vec![0.0; width * width];
        (0..width).for_each(|i| matrix[i * width + i] = 1.0);
        Self {
            mean_x: mean(x, width),
            mean_y: mean(y, width),
            matrix,
        }
    }

    /// Orthogonal Procrustes with one scale (Schönemann 1966, "A generalized solution of the
    /// orthogonal Procrustes problem", Psychometrika 31): `R = polar(X^T Y)`,
    /// `s = tr(R^T X^T Y) / tr(X^T X)`.
    pub fn rotation(x: &[Vec<f32>], y: &[Vec<f32>], width: usize) -> Self {
        let (mean_x, mean_y) = (mean(x, width), mean(y, width));
        let m = cross(x, y, &mean_x, &mean_y);
        let rotation = polar(&m, width);
        let gram = cross(x, x, &mean_x, &mean_x);
        let trace: f64 = (0..width).map(|i| gram[i * width + i]).sum();
        let aligned: f64 = rotation.iter().zip(&m).map(|(r, m)| r * m).sum();
        let scale = aligned / trace.max(f64::MIN_POSITIVE);
        let matrix = rotation.iter().map(|r| r * scale).collect();
        Self {
            mean_x,
            mean_y,
            matrix,
        }
    }

    /// Ridge least squares `(X^T X + lambda I) A = X^T Y`, `lambda = 1e-4 x mean diagonal`.
    pub fn linear(x: &[Vec<f32>], y: &[Vec<f32>], width: usize) -> Self {
        let (mean_x, mean_y) = (mean(x, width), mean(y, width));
        let mut gram = cross(x, x, &mean_x, &mean_x);
        let diagonal: f64 = (0..width).map(|i| gram[i * width + i]).sum::<f64>() / width as f64;
        let ridge = 1e-4 * diagonal.max(f64::MIN_POSITIVE);
        (0..width).for_each(|i| gram[i * width + i] += ridge);
        let matrix = cholesky_solve(&gram, &cross(x, y, &mean_x, &mean_y), width);
        Self {
            mean_x,
            mean_y,
            matrix,
        }
    }

    /// The map applied to one row.
    pub fn apply(&self, x: &[f32]) -> Vec<f32> {
        let width = self.mean_x.len();
        let mut out = self.mean_y.clone();
        for (i, (v, m)) in x.iter().zip(&self.mean_x).enumerate() {
            let centred = f64::from(*v) - m;
            let line = &self.matrix[i * width..(i + 1) * width];
            out.iter_mut()
                .zip(line)
                .for_each(|(o, a)| *o += centred * a);
        }
        out.iter().map(|v| *v as f32).collect()
    }

    /// Fraction of `y`'s variance about the fitted mean that the map explains on `(x, y)`.
    pub fn explained(&self, x: &[Vec<f32>], y: &[Vec<f32>]) -> f64 {
        let (mut residual, mut total) = (0.0, 0.0);
        for (row_x, row_y) in x.iter().zip(y) {
            for ((p, v), m) in self.apply(row_x).iter().zip(row_y).zip(&self.mean_y) {
                residual += (f64::from(*v) - f64::from(*p)).powi(2);
                total += (f64::from(*v) - m).powi(2);
            }
        }
        1.0 - residual / total.max(f64::MIN_POSITIVE)
    }
}
