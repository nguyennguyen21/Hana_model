//! Small internal Adam optimizer used by the from-scratch image models.

#[derive(Debug, Clone)]
pub(crate) struct AdamConfig {
    pub beta1: f64,
    pub beta2: f64,
    pub eps: f64,
}

impl Default for AdamConfig {
    fn default() -> Self {
        Self {
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
        }
    }
}

#[derive(Debug, Clone)]
pub(crate) struct AdamSlot {
    pub m: Vec<f64>,
    pub v: Vec<f64>,
}

impl AdamSlot {
    pub fn new(len: usize) -> Self {
        Self {
            m: vec![0.0; len],
            v: vec![0.0; len],
        }
    }

    pub fn step(
        &mut self,
        params: &mut [f64],
        grads: &[f64],
        config: &AdamConfig,
        step: usize,
        learning_rate: f64,
    ) {
        debug_assert_eq!(params.len(), grads.len());
        debug_assert_eq!(params.len(), self.m.len());
        let step = step.max(1) as i32;
        let bias1 = 1.0 - config.beta1.powi(step);
        let bias2 = 1.0 - config.beta2.powi(step);
        for i in 0..params.len() {
            let grad = grads[i];
            if !grad.is_finite() {
                continue;
            }
            let m = config.beta1 * self.m[i] + (1.0 - config.beta1) * grad;
            let v = config.beta2 * self.v[i] + (1.0 - config.beta2) * grad * grad;
            self.m[i] = m;
            self.v[i] = v;
            let m_hat = m / bias1;
            let v_hat = v / bias2;
            params[i] -= learning_rate * m_hat / (v_hat.sqrt() + config.eps);
        }
    }
}
