//! Shared helpers.

pub mod io;

use rand::rngs::StdRng;
use rand::Rng;

/// Round to 6 decimals for readable metrics and predictions.
pub fn round6(value: f64) -> f64 {
    (value * 1_000_000.0).round() / 1_000_000.0
}

/// Draw one sample from N(0, 1) using the Box-Muller transform.
pub fn sample_standard_normal(rng: &mut StdRng) -> f64 {
    let u1: f64 = rng.gen_range(f64::MIN_POSITIVE..1.0);
    let u2: f64 = rng.gen_range(0.0..1.0);
    (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
}
