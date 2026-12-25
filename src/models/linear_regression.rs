//! Ordinary / ridge linear regression solved with normal equations (Gaussian elimination).

use anyhow::{bail, Result};
use ndarray::{Array1, Array2, ArrayView2};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LinearRegression {
    /// Coefficients for each feature (intercept stored separately).
    pub coefficients: Vec<f64>,
    pub intercept: f64,
    pub l2: f64,
}

impl LinearRegression {
    /// Fit `y ≈ intercept + X * coefficients` by solving the (regularized) normal equations.
    pub fn fit(x: ArrayView2<'_, f64>, y: &[f64], l2: f64) -> Result<Self> {
        if x.nrows() == 0 || x.ncols() == 0 {
            bail!("Cannot fit linear regression on empty data");
        }
        if x.nrows() != y.len() {
            bail!("X must have one target per row");
        }
        if !l2.is_finite() || l2 < 0.0 {
            bail!("l2 must be finite and >= 0");
        }
        if y.iter().any(|value| !value.is_finite()) {
            bail!("Targets must be finite");
        }
        if x.iter().any(|value| !value.is_finite()) {
            bail!("Features must be finite");
        }

        // Augment with a constant column for the intercept; the intercept is not regularized.
        let n = x.nrows();
        let p = x.ncols() + 1;
        let mut design = Array2::zeros((n, p));
        for row in 0..n {
            for col in 0..x.ncols() {
                design[[row, col]] = x[[row, col]];
            }
            design[[row, x.ncols()]] = 1.0;
        }
        let target = Array1::from_vec(y.to_vec());
        let mut a = design.t().dot(&design);
        for i in 0..p {
            if i < x.ncols() {
                a[[i, i]] += l2;
            } else {
                a[[i, i]] += 1e-12; // tiny ridge on intercept for numerical stability
            }
        }
        let b = design.t().dot(&target);
        let solution = solve_linear_system(a, b)?;
        let coefficients = solution.iter().take(x.ncols()).copied().collect();
        let intercept = solution[x.ncols()];
        Ok(Self {
            coefficients,
            intercept,
            l2,
        })
    }

    pub fn predict(&self, x: ArrayView2<'_, f64>) -> Result<Vec<f64>> {
        if x.ncols() != self.coefficients.len() {
            bail!(
                "Expected {} features, got {}",
                self.coefficients.len(),
                x.ncols()
            );
        }
        let weights = Array1::from(self.coefficients.clone());
        Ok((x.dot(&weights) + self.intercept).to_vec())
    }

    pub fn mse(&self, x: ArrayView2<'_, f64>, y: &[f64]) -> Result<f64> {
        let predictions = self.predict(x)?;
        if predictions.len() != y.len() || y.is_empty() {
            bail!("X and y must be non-empty with the same length");
        }
        Ok(predictions
            .iter()
            .zip(y)
            .map(|(pred, target)| (pred - target).powi(2))
            .sum::<f64>()
            / y.len() as f64)
    }

    pub fn r2(&self, x: ArrayView2<'_, f64>, y: &[f64]) -> Result<f64> {
        let predictions = self.predict(x)?;
        if predictions.len() != y.len() || y.is_empty() {
            bail!("X and y must be non-empty with the same length");
        }
        let mean = y.iter().sum::<f64>() / y.len() as f64;
        let ss_res = predictions
            .iter()
            .zip(y)
            .map(|(pred, target)| (pred - target).powi(2))
            .sum::<f64>();
        let ss_tot = y.iter().map(|target| (target - mean).powi(2)).sum::<f64>();
        if ss_tot <= 1e-15 {
            return Ok(if ss_res <= 1e-15 { 1.0 } else { 0.0 });
        }
        Ok(1.0 - ss_res / ss_tot)
    }
}

fn solve_linear_system(mut a: Array2<f64>, mut b: Array1<f64>) -> Result<Array1<f64>> {
    let n = a.nrows();
    if n == 0 || a.ncols() != n || b.len() != n {
        bail!("Invalid linear system shape");
    }
    for col in 0..n {
        let pivot_row = (col..n)
            .max_by(|&i, &j| {
                a[[i, col]]
                    .abs()
                    .partial_cmp(&a[[j, col]].abs())
                    .unwrap_or(std::cmp::Ordering::Equal)
            })
            .unwrap_or(col);
        if a[[pivot_row, col]].abs() < 1e-12 {
            bail!("Singular matrix while solving normal equations");
        }
        if pivot_row != col {
            for k in 0..n {
                let tmp = a[[col, k]];
                a[[col, k]] = a[[pivot_row, k]];
                a[[pivot_row, k]] = tmp;
            }
            b.swap(col, pivot_row);
        }
        let pivot = a[[col, col]];
        for k in col..n {
            a[[col, k]] /= pivot;
        }
        b[col] /= pivot;
        for row in 0..n {
            if row == col {
                continue;
            }
            let factor = a[[row, col]];
            if factor == 0.0 {
                continue;
            }
            for k in col..n {
                a[[row, k]] -= factor * a[[col, k]];
            }
            b[row] -= factor * b[col];
        }
    }
    Ok(b)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn recovers_linear_function_and_scores() {
        let x = array![[0.0, 1.0], [1.0, 2.0], [2.0, 4.0], [3.0, 5.0], [4.0, 8.0]];
        let y: Vec<f64> = x
            .rows()
            .into_iter()
            .map(|row| 1.5 + 2.0 * row[0] - 0.5 * row[1])
            .collect();
        let model = LinearRegression::fit(x.view(), &y, 0.0).unwrap();
        assert!((model.intercept - 1.5).abs() < 1e-8);
        assert!((model.coefficients[0] - 2.0).abs() < 1e-8);
        assert!((model.coefficients[1] + 0.5).abs() < 1e-8);
        assert!(model.mse(x.view(), &y).unwrap() < 1e-12);
        assert!((model.r2(x.view(), &y).unwrap() - 1.0).abs() < 1e-12);

        let noisy_y: Vec<f64> = y.iter().map(|value| value + 0.3).collect();
        let ridge = LinearRegression::fit(x.view(), &noisy_y, 1.0).unwrap();
        assert!(ridge.l2 == 1.0);
        assert!(ridge.r2(x.view(), &noisy_y).unwrap() > 0.9);
    }

    #[test]
    fn rejects_bad_input() {
        let x = array![[1.0, f64::NAN]];
        assert!(LinearRegression::fit(x.view(), &[1.0], 0.0).is_err());
        assert!(LinearRegression::fit(array![[1.0]].view(), &[1.0], 0.0).is_ok());
        let model = LinearRegression::fit(array![[1.0]].view(), &[2.0], 0.0).unwrap();
        assert!(model.predict(array![[1.0]].view()).is_ok());
        assert!(model.predict(array![[1.0, 2.0]].view()).is_err());
    }
}
