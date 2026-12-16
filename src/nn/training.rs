//! Architecture-independent batch/epoch driver. Models own their forward,
//! loss, backward and optimizer semantics; this module owns batching,
//! profiling, runtime budgets and checkpoint boundaries.
use crate::checkpoint::{Reader, Writer};
use crate::dyadic::Tensor;
use std::path::Path;
use std::time::{Duration, Instant};

#[derive(Clone, Debug, Default)]
pub struct BatchReport {
    pub correct: usize,
    pub loss_sum: f64,
    /// Optional per-layer work durations, in nanoseconds.
    pub layer_ns: Vec<(String, u128)>,
}

/// Contract implemented by any trainable architecture/backend.
pub trait TrainableModel {
    fn train_batch(
        &mut self,
        inputs: &Tensor,
        labels: &[usize],
        learning_rate_shift: u32,
        profile_layers: bool,
    ) -> Result<BatchReport, String>;
    fn save_training_state(&self) -> Result<Vec<u8>, String>;
    fn load_training_state(&mut self, state: &[u8]) -> Result<(), String>;
}

/// Architecture-agnostic, atomically written epoch-boundary checkpoint.
/// `sampler_state` is owned by the data pipeline and should contain shuffle,
/// augmentation and any sampler cursor/RNG state needed for exact replay.
pub struct TrainingCheckpoint {
    pub next_epoch: usize,
    pub sampler_state: Vec<u8>,
    model_state: Vec<u8>,
}

impl TrainingCheckpoint {
    pub fn capture<M: TrainableModel>(
        model: &M,
        next_epoch: usize,
        sampler_state: Vec<u8>,
    ) -> Result<Self, String> {
        Ok(Self {
            next_epoch,
            sampler_state,
            model_state: model.save_training_state()?,
        })
    }

    pub fn restore<M: TrainableModel>(&self, model: &mut M) -> Result<(), String> {
        model.load_training_state(&self.model_state)
    }

    pub fn save(&self, path: &Path, config: &str) -> Result<(), Box<dyn std::error::Error>> {
        let mut writer = Writer::default();
        writer.bytes(b"integers-training-checkpoint-v1");
        writer.bytes(config.as_bytes());
        writer.u64(self.next_epoch as u64);
        writer.bytes(&self.sampler_state);
        writer.bytes(&self.model_state);
        if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
            std::fs::create_dir_all(parent)?;
        }
        let mut temporary = path.as_os_str().to_os_string();
        temporary.push(".tmp");
        let mut file = std::fs::File::create(Path::new(&temporary))?;
        use std::io::Write;
        file.write_all(&writer.0)?;
        file.sync_all()?;
        std::fs::rename(Path::new(&temporary), path)?;
        Ok(())
    }

    pub fn load(path: &Path, expected_config: &str) -> Result<Self, Box<dyn std::error::Error>> {
        let bytes = std::fs::read(path)?;
        let mut reader = Reader::new(&bytes);
        if reader.blob()? != b"integers-training-checkpoint-v1" {
            return Err("unsupported training checkpoint magic/version".into());
        }
        if reader.blob()? != expected_config.as_bytes() {
            return Err("checkpoint training configuration mismatch".into());
        }
        let next_epoch = usize::try_from(reader.u64()?)?;
        let sampler_state = reader.blob()?.to_vec();
        let model_state = reader.blob()?.to_vec();
        reader.finish()?;
        Ok(Self {
            next_epoch,
            sampler_state,
            model_state,
        })
    }
}

#[derive(Clone, Debug, Default)]
pub struct EpochReport {
    pub correct: usize,
    pub samples: usize,
    pub loss_sum: f64,
    pub input_ns: u128,
    pub train_ns: u128,
    pub batches: usize,
    pub layer_ns: Vec<(String, u128)>,
}

/// Reusable runner. Time limits are checked only after callers complete
/// validation/checkpointing at an epoch boundary.
pub struct Trainer {
    batch_size: usize,
    budget: Option<Duration>,
    started: Instant,
    profile: bool,
}

impl Trainer {
    pub fn new(batch_size: usize, budget: Option<Duration>, profile: bool) -> Self {
        assert!(batch_size > 0);
        Self {
            batch_size,
            budget,
            started: Instant::now(),
            profile,
        }
    }

    pub fn train_epoch<M, F>(
        &self,
        model: &mut M,
        order: &[usize],
        labels: &[usize],
        learning_rate_shift: u32,
        mut prepare: F,
    ) -> Result<EpochReport, String>
    where
        M: TrainableModel,
        F: FnMut(&[usize]) -> Tensor,
    {
        let mut report = EpochReport {
            samples: order.len(),
            ..EpochReport::default()
        };
        let mut layers = std::collections::BTreeMap::<String, u128>::new();
        for rows in order.chunks(self.batch_size) {
            let input_started = Instant::now();
            let inputs = prepare(rows);
            report.input_ns += input_started.elapsed().as_nanos();
            let targets: Vec<_> = rows.iter().map(|&row| labels[row]).collect();
            let train_started = Instant::now();
            let batch = model.train_batch(&inputs, &targets, learning_rate_shift, self.profile)?;
            report.train_ns += train_started.elapsed().as_nanos();
            report.correct += batch.correct;
            report.loss_sum += batch.loss_sum;
            report.batches += 1;
            for (name, nanos) in batch.layer_ns {
                *layers.entry(name).or_default() += nanos;
            }
        }
        report.layer_ns = layers.into_iter().collect();
        Ok(report)
    }

    pub fn elapsed(&self) -> Duration {
        self.started.elapsed()
    }

    pub fn budget_expired(&self) -> bool {
        self.budget
            .is_some_and(|budget| self.started.elapsed() >= budget)
    }

    pub fn profile_enabled(&self) -> bool {
        self.profile
    }
}

impl TrainableModel for super::Sequential {
    fn train_batch(
        &mut self,
        inputs: &Tensor,
        labels: &[usize],
        learning_rate_shift: u32,
        profile_layers: bool,
    ) -> Result<BatchReport, String> {
        if inputs.shape.first().copied() != Some(labels.len()) || labels.is_empty() {
            return Err("training batch and label count mismatch/empty".into());
        }
        self.set_training(true);
        self.zero_grad();
        let mut fwd = vec![0; self.layers.len()];
        let mut bwd = vec![0; self.layers.len()];
        let mut upd = vec![0; self.layers.len()];
        let logits = if profile_layers {
            self.forward_batch_timed(inputs, &mut fwd)
        } else {
            self.forward_batch(inputs)
        };
        let (loss, gradient) = crate::nn::research::cross_entropy(&logits, labels);
        if profile_layers {
            self.backward_batch_timed(&gradient, &mut bwd);
            self.update_timed(learning_rate_shift, &mut upd);
        } else {
            self.backward_batch(&gradient);
            self.update(learning_rate_shift);
        }
        let correct = logits
            .iter()
            .zip(labels)
            .filter(|(row, label)| crate::argmax(row.data) == **label)
            .count();
        let layer_ns = if profile_layers {
            self.layers
                .iter()
                .enumerate()
                .map(|(i, layer)| (format!("{}[{i}]", layer.name()), fwd[i] + bwd[i] + upd[i]))
                .collect()
        } else {
            Vec::new()
        };
        Ok(BatchReport {
            correct,
            loss_sum: loss.data.iter().map(|v| v.to_f64()).sum(),
            layer_ns,
        })
    }

    fn save_training_state(&self) -> Result<Vec<u8>, String> {
        super::Sequential::save_training_state(self)
    }

    fn load_training_state(&mut self, state: &[u8]) -> Result<(), String> {
        super::Sequential::load_training_state(self, state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        Dyadic, Tensor,
        nn::{
            ReLU, Sequential,
            research::{Affine, Norm, Precision},
        },
        rng::seed_rng,
    };

    fn model() -> Sequential {
        let mut model = Sequential::new();
        model.add(
            Affine::linear(
                Tensor::from_vec(
                    [1, -2, 3, 1, -1, 2, 2, -3]
                        .into_iter()
                        .map(|v| Dyadic::new(v, 3))
                        .collect(),
                    vec![4, 2],
                ),
                Tensor::from_vec(vec![Dyadic::new(0, 3); 4], vec![4]),
                Precision::Adaptive(32),
            )
            .with_momentum(1, 1),
        );
        model.add(Norm::layer(4));
        model.add(ReLU::new());
        model.add(
            Affine::linear(
                Tensor::from_vec(
                    [1, -1, 2, 1, -2, 1, 1, 2]
                        .into_iter()
                        .map(|v| Dyadic::new(v, 3))
                        .collect(),
                    vec![2, 4],
                ),
                Tensor::from_vec(vec![Dyadic::new(0, 3); 2], vec![2]),
                Precision::Adaptive(32),
            )
            .with_momentum(1, 1),
        );
        model
    }

    #[test]
    fn epoch_trainer_checkpoint_restores_model_for_exact_next_step() {
        let inputs = Tensor::from_vec(
            [3, 1, -2, 4, 2, -1, -3, 1]
                .into_iter()
                .map(|v| Dyadic::new(v, 2))
                .collect(),
            vec![4, 2],
        );
        let labels = [0, 1, 0, 1];
        seed_rng(7477);
        let mut uninterrupted = model();
        let trainer = Trainer::new(2, None, true);
        let report = trainer
            .train_epoch(&mut uninterrupted, &[0, 1, 2, 3], &labels, 4, |rows| {
                Tensor::from_vec(
                    rows.iter()
                        .flat_map(|&row| inputs.data[row * 2..row * 2 + 2].iter().copied())
                        .collect(),
                    vec![rows.len(), 2],
                )
            })
            .unwrap();
        assert_eq!(report.samples, 4);
        assert_eq!(report.batches, 2);
        assert!(!report.layer_ns.is_empty());
        let saved = uninterrupted.save_training_state().unwrap();

        let mut resumed = model();
        resumed.load_training_state(&saved).unwrap();
        // The post-restore model state, including adaptive parameter scales,
        // BatchNorm-independent LayerNorm values, and momentum, is identical.
        let mut a = uninterrupted;
        let mut b = resumed;
        a.set_training(false);
        b.set_training(false);
        assert_eq!(a.forward_batch(&inputs).data, b.forward_batch(&inputs).data);
    }

    #[test]
    fn checkpoint_rejects_truncation_and_layer_mismatch() {
        let mut model = model();
        let state = model.save_training_state().unwrap();
        assert!(
            model
                .load_training_state(&state[..state.len() - 1])
                .is_err()
        );
        let mut wrong = Sequential::new();
        wrong.add(ReLU::new());
        assert!(wrong.load_training_state(&state).is_err());
    }

    #[test]
    fn checkpoint_file_roundtrips_and_rejects_config_drift() {
        let model = model();
        let path = std::env::temp_dir().join(format!(
            "integers-training-checkpoint-{}.bin",
            std::process::id()
        ));
        let checkpoint = TrainingCheckpoint::capture(&model, 7, vec![1, 2, 3]).unwrap();
        checkpoint.save(&path, "fixed-test-config").unwrap();
        let loaded = TrainingCheckpoint::load(&path, "fixed-test-config").unwrap();
        assert_eq!(loaded.next_epoch, 7);
        assert_eq!(loaded.sampler_state, [1, 2, 3]);
        assert!(TrainingCheckpoint::load(&path, "different-config").is_err());
        std::fs::remove_file(path).unwrap();
    }
}
