//! Early stopping on validation loss.

#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct EarlyStoppingConfig {
    /// Number of consecutive epochs without improvement before stopping.
    pub patience: usize,
    /// Minimum decrease in validation loss required to count as an improvement.
    #[serde(default)]
    pub min_delta: f64,
}

impl EarlyStoppingConfig {
    pub fn validate(&self) -> anyhow::Result<()> {
        if self.patience == 0 {
            anyhow::bail!("early_stopping.patience must be >= 1");
        }
        if !self.min_delta.is_finite() || self.min_delta < 0.0 {
            anyhow::bail!("early_stopping.min_delta must be finite and >= 0");
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct EarlyStopping {
    patience: usize,
    min_delta: f64,
    best: f64,
    wait: usize,
    stopped_epoch: Option<usize>,
}

impl EarlyStopping {
    pub fn new(config: &EarlyStoppingConfig) -> Self {
        Self {
            patience: config.patience,
            min_delta: config.min_delta,
            best: f64::INFINITY,
            wait: 0,
            stopped_epoch: None,
        }
    }

    /// Record a validation loss for `epoch` (1-based). Returns `true` when training should stop.
    pub fn update(&mut self, epoch: usize, val_loss: f64) -> bool {
        if self.stopped_epoch.is_some() {
            return true;
        }
        if !val_loss.is_finite() {
            return false;
        }
        if val_loss < self.best - self.min_delta {
            self.best = val_loss;
            self.wait = 0;
            false
        } else {
            self.wait += 1;
            if self.wait >= self.patience {
                self.stopped_epoch = Some(epoch);
                true
            } else {
                false
            }
        }
    }

    pub fn epochs_without_improvement(&self) -> usize {
        self.wait
    }

    pub fn stopped_epoch(&self) -> Option<usize> {
        self.stopped_epoch
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn patience_triggers_after_consecutive_non_improvements() {
        let config = EarlyStoppingConfig {
            patience: 2,
            min_delta: 0.01,
        };
        let mut es = EarlyStopping::new(&config);
        assert!(!es.update(1, 1.0));
        assert!(!es.update(2, 0.995)); // improvement of 0.005 < min_delta -> wait 1
        assert_eq!(es.epochs_without_improvement(), 1);
        assert!(es.update(3, 0.99)); // still < 0.01 drop from best -> wait 2 -> stop
        assert_eq!(es.epochs_without_improvement(), 2);
        assert!(es.update(4, 0.5)); // already stopped
        assert_eq!(es.stopped_epoch(), Some(3));

        assert!(EarlyStoppingConfig {
            patience: 0,
            min_delta: 0.0
        }
        .validate()
        .is_err());
    }
}
