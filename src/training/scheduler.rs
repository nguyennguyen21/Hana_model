//! Learning-rate schedulers shared by iterative training loops.

use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum LrScheduleKind {
    /// Keep the configured learning rate for every epoch.
    #[default]
    Constant,
    /// Multiply by `gamma` every `step_size` epochs.
    Step,
    /// Multiply by `gamma` every epoch.
    Exponential,
    /// Cosine annealing from the base learning rate down to `eta_min` over `t_max` epochs.
    Cosine,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LrSchedule {
    pub kind: LrScheduleKind,
    pub step_size: usize,
    pub gamma: f64,
    pub t_max: usize,
    pub eta_min: f64,
}

impl Default for LrSchedule {
    fn default() -> Self {
        Self {
            kind: LrScheduleKind::Constant,
            step_size: 10,
            gamma: 0.5,
            t_max: 50,
            eta_min: 0.0,
        }
    }
}

impl LrSchedule {
    pub fn validate(&self) -> Result<()> {
        if !self.gamma.is_finite() || self.gamma <= 0.0 {
            bail!("lr_schedule.gamma must be finite and > 0");
        }
        if !self.eta_min.is_finite() || self.eta_min < 0.0 {
            bail!("lr_schedule.eta_min must be finite and >= 0");
        }
        match self.kind {
            LrScheduleKind::Constant => {}
            LrScheduleKind::Step => {
                if self.step_size == 0 {
                    bail!("lr_schedule.step_size must be >= 1 for step schedule");
                }
            }
            LrScheduleKind::Exponential => {}
            LrScheduleKind::Cosine => {
                if self.t_max == 0 {
                    bail!("lr_schedule.t_max must be >= 1 for cosine schedule");
                }
            }
        }
        Ok(())
    }

    /// Learning rate for a zero-based epoch index.
    pub fn learning_rate(&self, epoch_index: usize, base_lr: f64) -> f64 {
        let lr = match self.kind {
            LrScheduleKind::Constant => base_lr,
            LrScheduleKind::Step => {
                let steps = (epoch_index / self.step_size.max(1)) as i32;
                base_lr * self.gamma.powi(steps)
            }
            LrScheduleKind::Exponential => base_lr * self.gamma.powi(epoch_index as i32),
            LrScheduleKind::Cosine => {
                let progress = (epoch_index as f64 / self.t_max.max(1) as f64).min(1.0);
                self.eta_min
                    + 0.5
                        * (base_lr - self.eta_min)
                        * (1.0 + (std::f64::consts::PI * progress).cos())
            }
        };
        lr.max(0.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn schedules_produce_expected_rates() {
        let constant = LrSchedule::default();
        assert_eq!(constant.learning_rate(99, 0.2), 0.2);

        let step = LrSchedule {
            kind: LrScheduleKind::Step,
            step_size: 2,
            gamma: 0.5,
            ..LrSchedule::default()
        };
        assert_eq!(step.learning_rate(0, 1.0), 1.0);
        assert_eq!(step.learning_rate(1, 1.0), 1.0);
        assert_eq!(step.learning_rate(2, 1.0), 0.5);
        assert_eq!(step.learning_rate(4, 1.0), 0.25);

        let exp = LrSchedule {
            kind: LrScheduleKind::Exponential,
            gamma: 0.1,
            ..LrSchedule::default()
        };
        assert!((exp.learning_rate(2, 1.0) - 0.01).abs() < 1e-12);

        let cosine = LrSchedule {
            kind: LrScheduleKind::Cosine,
            t_max: 10,
            eta_min: 0.01,
            ..LrSchedule::default()
        };
        assert!((cosine.learning_rate(0, 1.0) - 1.0).abs() < 1e-12);
        assert!((cosine.learning_rate(5, 1.0) - 0.505).abs() < 1e-9);
        assert!((cosine.learning_rate(10, 1.0) - 0.01).abs() < 1e-12);
        assert!((cosine.learning_rate(50, 1.0) - 0.01).abs() < 1e-12);

        let mut bad = step.clone();
        bad.step_size = 0;
        assert!(bad.validate().is_err());
    }
}
