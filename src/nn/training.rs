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
///
/// Implementations must provide at least one timing entry in
/// [`BatchReport::layer_ns`] whenever `profile_layers` is true. The entry may
/// represent a whole-model batch when a backend cannot expose per-layer data.
/// `save_training_state` and `load_training_state` must round-trip every
/// train-affecting model/optimizer state at an epoch boundary. External
/// sampler, augmentation, and RNG state belongs in `TrainingCheckpoint`'s
/// caller-owned `sampler_state`.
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

#[derive(Clone, Debug, Default)]
pub struct FitReport {
    /// First epoch not completed; suitable as a checkpoint's next-epoch value.
    pub next_epoch: usize,
    pub epochs_completed: usize,
    pub budget_exhausted: bool,
    pub epoch_reports: Vec<EpochReport>,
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
            if self.profile && batch.layer_ns.is_empty() {
                return Err(
                    "TrainableModel profiling contract violated: profile_layers=true returned no timing entries"
                        .into(),
                );
            }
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

    /// Train up to `epoch_limit` epochs, invoking `on_epoch` after each
    /// completed epoch (for evaluation/checkpointing), then checking the
    /// runtime budget. Thus even a zero budget permits one safe epoch boundary.
    #[allow(clippy::too_many_arguments)]
    pub fn fit_epochs<M, F, C>(
        &self,
        model: &mut M,
        first_epoch: usize,
        epoch_limit: usize,
        order: &[usize],
        labels: &[usize],
        learning_rate_shift: u32,
        mut prepare: F,
        mut on_epoch: C,
    ) -> Result<FitReport, String>
    where
        M: TrainableModel,
        F: FnMut(&[usize]) -> Tensor,
        C: FnMut(&mut M, usize, &EpochReport) -> Result<(), String>,
    {
        let mut result = FitReport {
            next_epoch: first_epoch,
            ..FitReport::default()
        };
        for epoch in first_epoch..epoch_limit {
            let report =
                self.train_epoch(model, order, labels, learning_rate_shift, &mut prepare)?;
            on_epoch(model, epoch + 1, &report)?;
            result.epochs_completed += 1;
            result.next_epoch = epoch + 1;
            result.epoch_reports.push(report);
            if self.budget_expired() {
                result.budget_exhausted = true;
                break;
            }
        }
        Ok(result)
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
        self.set_profile_enabled(profile_layers);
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
            let mut timings: Vec<_> = self
                .layers
                .iter()
                .enumerate()
                .map(|(i, layer)| (format!("{}[{i}]", layer.name()), fwd[i] + bwd[i] + upd[i]))
                .collect();
            for (index, layer) in self.layers.iter_mut().enumerate() {
                let prefix = format!("{}[{index}]", layer.name());
                timings.extend(
                    layer
                        .take_profile_ns()
                        .into_iter()
                        .map(|(name, ns)| (format!("{prefix}/{name}"), ns)),
                );
            }
            self.set_profile_enabled(false);
            timings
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
            BatchNorm1D, BatchNorm2D, Conv2D, Dropout, Linear, MaxPool2D, Module, ReLU, Sequential,
            Softmax,
            research::{Affine, Attention, Gelu, Norm, Precision, Residual},
        },
        rng::seed_rng,
    };

    #[allow(clippy::too_many_arguments)]
    fn assert_trainer_conformance<M, Build, PrepareFactory, Prepare, Reset, Capture, Restore>(
        case: &str,
        build: Build,
        order: &[usize],
        labels: &[usize],
        batch_size: usize,
        learning_rate_shift: u32,
        make_prepare: PrepareFactory,
        reset_external_state: Reset,
        capture_external_state: Capture,
        restore_external_state: Restore,
    ) where
        M: TrainableModel,
        Build: Fn() -> M,
        PrepareFactory: Fn() -> Prepare,
        Prepare: FnMut(&[usize]) -> Tensor,
        Reset: Fn(),
        Capture: Fn() -> Vec<u8>,
        Restore: Fn(&[u8]) -> Result<(), String>,
    {
        let package_sampler_state = |external_state: Vec<u8>| {
            let mut writer = crate::checkpoint::Writer::default();
            writer.bytes(&external_state);
            writer.u64(order.len() as u64);
            for &row in order {
                writer.u64(row as u64);
            }
            writer.0
        };
        let restore_sampler_state = |state: &[u8]| -> Result<(), String> {
            let mut reader = crate::checkpoint::Reader::new(state);
            let external_state = reader.blob().map_err(|error| error.to_string())?;
            let count = usize::try_from(reader.u64()?).map_err(|error| error.to_string())?;
            if count != order.len() {
                return Err("conformance sampler order length mismatch".into());
            }
            for &row in order {
                if usize::try_from(reader.u64()?).map_err(|error| error.to_string())? != row {
                    return Err("conformance sampler order mismatch".into());
                }
            }
            reader.finish().map_err(|error| error.to_string())?;
            restore_external_state(external_state)
        };

        reset_external_state();
        let mut uninterrupted = build();
        let mut prepare = make_prepare();
        let baseline = Trainer::new(batch_size, None, true)
            .fit_epochs(
                &mut uninterrupted,
                0,
                2,
                order,
                labels,
                learning_rate_shift,
                &mut prepare,
                |_, _, report| {
                    assert!(
                        !report.layer_ns.is_empty(),
                        "{case}: profiling returned no timing entries"
                    );
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(baseline.epochs_completed, 2, "{case}");
        let expected_model_state = uninterrupted.save_training_state().unwrap();
        let expected_external_state = capture_external_state();

        reset_external_state();
        let mut stopped_model = build();
        let mut prepare = make_prepare();
        let budget = Trainer::new(batch_size, Some(Duration::ZERO), true);
        let mut boundary_checkpoint = None;
        let stopped = budget
            .fit_epochs(
                &mut stopped_model,
                0,
                2,
                order,
                labels,
                learning_rate_shift,
                &mut prepare,
                |model, next_epoch, report| {
                    assert!(
                        !report.layer_ns.is_empty(),
                        "{case}: stopped epoch had no timing entries"
                    );
                    boundary_checkpoint = Some(TrainingCheckpoint::capture(
                        model,
                        next_epoch,
                        package_sampler_state(capture_external_state()),
                    )?);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(stopped.epochs_completed, 1, "{case}");
        assert_eq!(stopped.next_epoch, 1, "{case}");
        assert!(stopped.budget_exhausted, "{case}");

        let path = std::env::temp_dir().join(format!(
            "integers-trainer-conformance-{}-{case}.bin",
            std::process::id()
        ));
        let checkpoint = boundary_checkpoint.expect("epoch callback must capture checkpoint");
        checkpoint
            .save(&path, &format!("trainer-conformance-v1|{case}"))
            .unwrap();
        let checkpoint =
            TrainingCheckpoint::load(&path, &format!("trainer-conformance-v1|{case}")).unwrap();

        reset_external_state();
        let mut resumed = build();
        checkpoint.restore(&mut resumed).unwrap();
        restore_sampler_state(&checkpoint.sampler_state).unwrap();
        let mut prepare = make_prepare();
        let resumed_fit = Trainer::new(batch_size, None, true)
            .fit_epochs(
                &mut resumed,
                checkpoint.next_epoch,
                2,
                order,
                labels,
                learning_rate_shift,
                &mut prepare,
                |_, _, report| {
                    assert!(
                        !report.layer_ns.is_empty(),
                        "{case}: resumed epoch had no timing entries"
                    );
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(resumed_fit.epochs_completed, 1, "{case}");
        assert_eq!(
            resumed.save_training_state().unwrap(),
            expected_model_state,
            "{case}: resumed model state differs"
        );
        assert_eq!(
            capture_external_state(),
            expected_external_state,
            "{case}: resumed external state differs"
        );
        std::fs::remove_file(path).unwrap();
    }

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

    struct CustomTrainableModel {
        state: i64,
        momentum: i64,
        reports_profile: bool,
    }

    impl TrainableModel for CustomTrainableModel {
        fn train_batch(
            &mut self,
            inputs: &Tensor,
            labels: &[usize],
            _learning_rate_shift: u32,
            profile_layers: bool,
        ) -> Result<BatchReport, String> {
            let gradient = inputs
                .data
                .iter()
                .map(|value| i64::from(value.v))
                .sum::<i64>()
                + labels.iter().map(|&label| label as i64).sum::<i64>();
            self.momentum = self.momentum * 3 / 4 + gradient;
            self.state -= self.momentum;
            Ok(BatchReport {
                correct: labels.len(),
                loss_sum: 0.0,
                layer_ns: if profile_layers && self.reports_profile {
                    vec![("CustomModel/batch".into(), 1)]
                } else {
                    Vec::new()
                },
            })
        }

        fn save_training_state(&self) -> Result<Vec<u8>, String> {
            let mut state = Vec::with_capacity(16);
            state.extend_from_slice(&self.state.to_le_bytes());
            state.extend_from_slice(&self.momentum.to_le_bytes());
            Ok(state)
        }

        fn load_training_state(&mut self, state: &[u8]) -> Result<(), String> {
            if state.len() != 16 {
                return Err("custom model state must contain 16 bytes".into());
            }
            self.state = i64::from_le_bytes(state[..8].try_into().unwrap());
            self.momentum = i64::from_le_bytes(state[8..].try_into().unwrap());
            Ok(())
        }
    }

    #[test]
    fn custom_trainable_model_conformance_profile_budget_and_disk_resume() {
        let inputs = Tensor::from_vec(
            [2, -1, 3, 4]
                .into_iter()
                .map(|value| Dyadic::new(value, 0))
                .collect(),
            vec![4, 1],
        );
        let labels = [0, 1, 1, 0];
        let order = [0, 1, 2, 3];
        let prepare = |rows: &[usize]| {
            Tensor::from_vec(
                rows.iter().map(|&row| inputs.data[row]).collect(),
                vec![rows.len(), 1],
            )
        };
        let make = || CustomTrainableModel {
            state: 0,
            momentum: 0,
            reports_profile: true,
        };

        let mut uninterrupted = make();
        let ordinary = Trainer::new(2, None, true)
            .fit_epochs(
                &mut uninterrupted,
                0,
                2,
                &order,
                &labels,
                1,
                &prepare,
                |_, _, report| {
                    assert!(
                        report
                            .layer_ns
                            .iter()
                            .any(|(name, _)| name == "CustomModel/batch")
                    );
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(ordinary.epochs_completed, 2);
        let expected = uninterrupted.save_training_state().unwrap();
        assert_eq!(
            expected.len(),
            16,
            "custom state codec must include both model and optimizer state"
        );

        let mut stopped_model = make();
        let budget = Trainer::new(2, Some(Duration::ZERO), true);
        let mut checkpoint_at_boundary = None;
        let stopped = budget
            .fit_epochs(
                &mut stopped_model,
                0,
                2,
                &order,
                &labels,
                1,
                &prepare,
                |model, next_epoch, report| {
                    assert!(
                        report
                            .layer_ns
                            .iter()
                            .any(|(name, _)| name == "CustomModel/batch")
                    );
                    checkpoint_at_boundary = Some(TrainingCheckpoint::capture(
                        model,
                        next_epoch,
                        order.iter().map(|&row| row as u8).collect(),
                    )?);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(stopped.epochs_completed, 1);
        assert_eq!(stopped.next_epoch, 1);
        assert!(stopped.budget_exhausted);

        let path = std::env::temp_dir().join(format!(
            "integers-custom-trainable-contract-{}.bin",
            std::process::id()
        ));
        let checkpoint = checkpoint_at_boundary.unwrap();
        checkpoint
            .save(&path, "custom-trainable-contract-v1")
            .unwrap();
        let checkpoint = TrainingCheckpoint::load(&path, "custom-trainable-contract-v1").unwrap();
        assert_eq!(checkpoint.sampler_state, [0, 1, 2, 3]);

        let mut resumed = make();
        checkpoint.restore(&mut resumed).unwrap();
        let report = Trainer::new(2, None, true)
            .fit_epochs(
                &mut resumed,
                checkpoint.next_epoch,
                2,
                &order,
                &labels,
                1,
                &prepare,
                |_, _, report| {
                    assert!(
                        report
                            .layer_ns
                            .iter()
                            .any(|(name, _)| name == "CustomModel/batch")
                    );
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(report.epochs_completed, 1);
        assert_eq!(resumed.save_training_state().unwrap(), expected);
        std::fs::remove_file(path).unwrap();

        let mut missing_profile = CustomTrainableModel {
            state: 0,
            momentum: 0,
            reports_profile: false,
        };
        let error = Trainer::new(2, None, true)
            .train_epoch(&mut missing_profile, &order, &labels, 1, &prepare)
            .unwrap_err();
        assert!(error.contains("profiling contract violated"));
    }

    #[test]
    fn reusable_conformance_harness_covers_builtin_sequential_compositions() {
        let conv_inputs = Tensor::from_vec(
            [3, -1, 2, 4, -2, 1, -3, 5, 1, 2, -1, -4, 5, -2, 3, 1]
                .into_iter()
                .map(|value| Dyadic::new(value, 3))
                .collect(),
            vec![4, 1, 2, 2],
        );
        let conv_labels = [0, 1, 0, 1];
        let make_conv = || {
            let mut network = Sequential::new();
            network.add(MaxPool2D::new(1, 2, 2, 2, 2));
            network.add(Conv2D::new(1, 2, 1, 1, 1, 1, 4, 4, 16));
            network.add(ReLU::new());
            network
        };
        assert_trainer_conformance(
            "builtin-conv",
            make_conv,
            &[0, 1, 2, 3],
            &conv_labels,
            2,
            4,
            || {
                let inputs = &conv_inputs;
                move |rows: &[usize]| {
                    Tensor::from_vec(
                        rows.iter()
                            .flat_map(|&row| inputs.data[row * 4..(row + 1) * 4].iter().copied())
                            .collect(),
                        vec![rows.len(), 1, 2, 2],
                    )
                }
            },
            || seed_rng(0xC0_4B_11),
            || crate::rng::rng_state().to_le_bytes().to_vec(),
            |state| {
                crate::rng::restore_rng_state(u64::from_le_bytes(
                    state.try_into().map_err(|_| "bad RNG state".to_string())?,
                ))
                .map_err(str::to_owned)
            },
        );

        let attention_inputs = Tensor::from_vec(
            (0..4 * 3 * 2)
                .map(|index| Dyadic::new((index % 7) - 3, 3))
                .collect(),
            vec![4, 3, 1, 2],
        );
        let attention_labels = [0, 1, 0, 1];
        let make_attention = || {
            let mut network = Sequential::new();
            network.add(Attention::default());
            network.add(super::super::Flatten);
            network.add(Affine::linear(
                Tensor::from_vec(
                    [2, -1, -1, 2]
                        .into_iter()
                        .map(|value| Dyadic::new(value, 3))
                        .collect(),
                    vec![2, 2],
                ),
                Tensor::from_vec(vec![Dyadic::new(0, 3); 2], vec![2]),
                Precision::Adaptive(32),
            ));
            network.add(crate::nn::research::Softmax::default());
            network
        };
        assert_trainer_conformance(
            "builtin-attention",
            make_attention,
            &[0, 1, 2, 3],
            &attention_labels,
            2,
            4,
            || {
                let inputs = &attention_inputs;
                move |rows: &[usize]| {
                    Tensor::from_vec(
                        rows.iter()
                            .flat_map(|&row| inputs.data[row * 6..(row + 1) * 6].iter().copied())
                            .collect(),
                        vec![rows.len(), 3, 1, 2],
                    )
                }
            },
            || seed_rng(0x00A7_7E17),
            || crate::rng::rng_state().to_le_bytes().to_vec(),
            |state| {
                crate::rng::restore_rng_state(u64::from_le_bytes(
                    state.try_into().map_err(|_| "bad RNG state".to_string())?,
                ))
                .map_err(str::to_owned)
            },
        );

        let composed_inputs = Tensor::from_vec(
            (0..4 * 9)
                .map(|index| Dyadic::new((index % 13) - 6, 3))
                .collect(),
            vec![4, 1, 3, 3],
        );
        let composed_labels = [0, 1, 2, 3];
        let make_composed = || {
            let mut network = Sequential::new_experimental_float();
            network.add(MaxPool2D::new(1, 3, 3, 3, 3));
            network.add(Conv2D::new(1, 2, 1, 1, 1, 1, 4, 4, 16));
            network.add(BatchNorm2D::new(2, 1, 1, 3));
            network.add(super::super::Flatten);
            network.add(Linear::new(2, 4, 3, 3, 16));
            network.add(BatchNorm1D::new(4, 3));
            network.add(Norm::layer(4));
            network.add(Affine::linear(
                Tensor::from_vec(vec![Dyadic::new(1, 3); 16], vec![4, 4]),
                Tensor::from_vec(vec![Dyadic::new(0, 3); 4], vec![4]),
                Precision::Adaptive(32),
            ));
            let mut residual_body = Sequential::new();
            residual_body.add(Affine::linear(
                Tensor::from_vec(vec![Dyadic::new(0, 3); 16], vec![4, 4]),
                Tensor::from_vec(vec![Dyadic::new(0, 3); 4], vec![4]),
                Precision::Adaptive(32),
            ));
            network.add(Residual::new(residual_body));
            network.add(ReLU::new());
            network.add(Gelu::default());
            network.add(Dropout::new(0.15));
            network.add(Softmax::new(3));
            network
        };
        assert_trainer_conformance(
            "builtin-composed-float",
            make_composed,
            &[0, 1, 2, 3],
            &composed_labels,
            2,
            4,
            || {
                let inputs = &composed_inputs;
                move |rows: &[usize]| {
                    Tensor::from_vec(
                        rows.iter()
                            .flat_map(|&row| inputs.data[row * 9..(row + 1) * 9].iter().copied())
                            .collect(),
                        vec![rows.len(), 1, 3, 3],
                    )
                }
            },
            || seed_rng(1917),
            || crate::rng::rng_state().to_le_bytes().to_vec(),
            |state| {
                crate::rng::restore_rng_state(u64::from_le_bytes(
                    state.try_into().map_err(|_| "bad RNG state".to_string())?,
                ))
                .map_err(str::to_owned)
            },
        );
    }

    #[test]
    fn generic_trainer_exposes_zero_runtime_budget_at_epoch_boundary() {
        fn conv_model() -> Sequential {
            let mut model = Sequential::new();
            model.add(MaxPool2D::new(1, 2, 2, 2, 2));
            model.add(Conv2D::new(1, 2, 1, 1, 1, 1, 4, 4, 16));
            model.add(ReLU::new());
            model
        }
        let inputs = Tensor::from_vec(
            [3, -1, 2, 4, -2, 1, -3, 5, 1, 2, -1, -4, 5, -2, 3, 1]
                .into_iter()
                .map(|v| Dyadic::new(v, 3))
                .collect(),
            vec![4, 1, 2, 2],
        );
        let labels = [0, 1, 0, 1];
        let trainer = Trainer::new(2, Some(Duration::ZERO), true);
        assert!(trainer.profile_enabled());
        let mut model = conv_model();
        let mut callback_count = 0;
        let mut saved_checkpoint = None;
        let fit = trainer
            .fit_epochs(
                &mut model,
                0,
                5,
                &[0, 1, 2, 3],
                &labels,
                4,
                |rows| {
                    Tensor::from_vec(
                        rows.iter()
                            .flat_map(|&row| inputs.data[row * 4..(row + 1) * 4].iter().copied())
                            .collect(),
                        vec![rows.len(), 1, 2, 2],
                    )
                },
                |model, next_epoch, epoch| {
                    callback_count += 1;
                    assert_eq!(next_epoch, 1);
                    assert!(epoch.layer_ns.iter().any(|(name, _)| name == "Conv2D[1]"));
                    saved_checkpoint =
                        Some(TrainingCheckpoint::capture(model, next_epoch, vec![])?);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(callback_count, 1);
        assert_eq!(fit.epochs_completed, 1);
        assert_eq!(fit.next_epoch, 1);
        assert!(fit.budget_exhausted);
        assert_eq!(saved_checkpoint.unwrap().next_epoch, fit.next_epoch);
    }

    #[test]
    fn every_builtin_module_family_roundtrips_sequential_checkpoint_state() {
        type Factory = Box<dyn Fn() -> Sequential>;
        fn singleton<L: Module + 'static>(layer: L) -> Sequential {
            let mut model = Sequential::new_experimental_float();
            model.add(layer);
            model
        }
        let matrix: Vec<(&str, Factory)> = vec![
            (
                "Linear",
                Box::new(|| singleton(Linear::new(2, 2, 4, 8, 16))),
            ),
            ("ReLU", Box::new(|| singleton(ReLU::new()))),
            ("Softmax", Box::new(|| singleton(Softmax::new(8)))),
            (
                "Conv2D",
                Box::new(|| singleton(Conv2D::new(1, 2, 1, 1, 2, 2, 4, 8, 16))),
            ),
            ("Dropout", Box::new(|| singleton(Dropout::new(0.2)))),
            (
                "BatchNorm1D",
                Box::new(|| singleton(BatchNorm1D::new(2, 8))),
            ),
            (
                "BatchNorm2D",
                Box::new(|| singleton(BatchNorm2D::new(1, 2, 2, 8))),
            ),
            (
                "MaxPool2D",
                Box::new(|| singleton(MaxPool2D::new(1, 2, 2, 2, 2))),
            ),
            ("Flatten", Box::new(|| singleton(super::super::Flatten))),
            (
                "Affine",
                Box::new(|| {
                    singleton(Affine::linear(
                        Tensor::from_vec(vec![Dyadic::new(1, 4); 4], vec![2, 2]),
                        Tensor::from_vec(vec![Dyadic::new(0, 4); 2], vec![2]),
                        Precision::Adaptive(32),
                    ))
                }),
            ),
            ("Norm", Box::new(|| singleton(Norm::layer(2)))),
            (
                "Residual",
                Box::new(|| singleton(Residual::new(Sequential::new()))),
            ),
            (
                "ResearchSoftmax",
                Box::new(|| singleton(crate::nn::research::Softmax::default())),
            ),
            ("Gelu", Box::new(|| singleton(Gelu::default()))),
            ("Attention", Box::new(|| singleton(Attention::default()))),
        ];
        for (name, build) in matrix {
            let original = build();
            let state = original
                .save_training_state()
                .unwrap_or_else(|e| panic!("{name} did not implement checkpoint state: {e}"));
            let mut restored = build();
            restored
                .load_training_state(&state)
                .unwrap_or_else(|e| panic!("{name} could not restore checkpoint state: {e}"));
            assert_eq!(restored.save_training_state().unwrap(), state, "{name}");
        }
    }

    #[test]
    fn convolutional_sequential_checkpoint_resumes_exactly_with_sampler_rng() {
        fn conv_model() -> Sequential {
            let mut model = Sequential::new();
            model.add(MaxPool2D::new(1, 2, 2, 2, 2));
            model.add(Conv2D::new(1, 2, 1, 1, 1, 1, 4, 4, 16));
            model.add(ReLU::new());
            model
        }
        let inputs = Tensor::from_vec(
            [3, -1, 2, 4, -2, 1, -3, 5, 1, 2, -1, -4, 5, -2, 3, 1]
                .into_iter()
                .map(|v| Dyadic::new(v, 3))
                .collect(),
            vec![4, 1, 2, 2],
        );
        let labels = [0, 1, 0, 1];
        let prepare = |rows: &[usize]| {
            let row_len = 4;
            Tensor::from_vec(
                rows.iter()
                    .flat_map(|&row| {
                        inputs.data[row * row_len..(row + 1) * row_len]
                            .iter()
                            .copied()
                    })
                    .collect(),
                vec![rows.len(), 1, 2, 2],
            )
        };
        let trainer = Trainer::new(2, None, true);

        seed_rng(8842);
        let mut uninterrupted = conv_model();
        let first_epoch = trainer
            .train_epoch(&mut uninterrupted, &[0, 1, 2, 3], &labels, 4, &prepare)
            .unwrap();
        assert!(
            first_epoch
                .layer_ns
                .iter()
                .any(|(name, _)| name == "Conv2D[1]")
        );
        assert!(
            first_epoch
                .layer_ns
                .iter()
                .any(|(name, _)| name == "MaxPool2D[0]")
        );
        trainer
            .train_epoch(&mut uninterrupted, &[0, 1, 2, 3], &labels, 4, &prepare)
            .unwrap();
        let expected = uninterrupted.save_training_state().unwrap();

        seed_rng(8842);
        let mut budget_stopped = conv_model();
        let budget_trainer = Trainer::new(2, Some(Duration::ZERO), true);
        let mut stopped_checkpoint = None;
        let stopped = budget_trainer
            .fit_epochs(
                &mut budget_stopped,
                0,
                2,
                &[0, 1, 2, 3],
                &labels,
                4,
                &prepare,
                |model, next_epoch, report| {
                    assert!(report.layer_ns.iter().any(|(name, _)| name == "Conv2D[1]"));
                    stopped_checkpoint = Some(TrainingCheckpoint::capture(
                        model,
                        next_epoch,
                        crate::rng::rng_state().to_le_bytes().to_vec(),
                    )?);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(stopped.epochs_completed, 1);
        assert_eq!(stopped.next_epoch, 1);
        assert!(stopped.budget_exhausted);
        let checkpoint = stopped_checkpoint.unwrap();
        assert_eq!(checkpoint.next_epoch, stopped.next_epoch);
        let checkpoint_path = std::env::temp_dir().join(format!(
            "integers-conv-sequential-resume-{}.bin",
            std::process::id()
        ));
        checkpoint
            .save(&checkpoint_path, "conv-sequential-test")
            .unwrap();
        let checkpoint =
            TrainingCheckpoint::load(&checkpoint_path, "conv-sequential-test").unwrap();

        seed_rng(8842);
        let mut resumed = conv_model();
        checkpoint.restore(&mut resumed).unwrap();
        let state = u64::from_le_bytes(checkpoint.sampler_state.as_slice().try_into().unwrap());
        crate::rng::restore_rng_state(state).unwrap();
        trainer
            .train_epoch(&mut resumed, &[0, 1, 2, 3], &labels, 4, &prepare)
            .unwrap();
        assert_eq!(resumed.save_training_state().unwrap(), expected);
        std::fs::remove_file(checkpoint_path).unwrap();
    }

    #[test]
    fn attention_sequential_profiles_budget_stops_and_resumes_exactly() {
        fn attention_model() -> Sequential {
            let mut model = Sequential::new();
            model.add(Attention::default());
            model.add(super::super::Flatten);
            model.add(Affine::linear(
                Tensor::from_vec(
                    [2, -1, -1, 2]
                        .into_iter()
                        .map(|value| Dyadic::new(value, 3))
                        .collect(),
                    vec![2, 2],
                ),
                Tensor::from_vec(vec![Dyadic::new(0, 3); 2], vec![2]),
                Precision::Adaptive(32),
            ));
            model.add(crate::nn::research::Softmax::default());
            model
        }

        let inputs = Tensor::from_vec(
            (0..4 * 3 * 2)
                .map(|index| Dyadic::new((index % 7) - 3, 3))
                .collect(),
            vec![4, 3, 1, 2],
        );
        let labels = [0, 1, 0, 1];
        let order = [0, 1, 2, 3];
        let prepare = |rows: &[usize]| {
            Tensor::from_vec(
                rows.iter()
                    .flat_map(|&row| inputs.data[row * 6..(row + 1) * 6].iter().copied())
                    .collect(),
                vec![rows.len(), 3, 1, 2],
            )
        };
        let trainer = Trainer::new(2, None, true);

        seed_rng(0x00A7_7E17);
        let mut uninterrupted = attention_model();
        let first = trainer
            .train_epoch(&mut uninterrupted, &order, &labels, 4, &prepare)
            .unwrap();
        assert!(
            first
                .layer_ns
                .iter()
                .any(|(name, _)| name.ends_with("Attention[0]"))
        );
        assert!(
            first
                .layer_ns
                .iter()
                .any(|(name, _)| name.ends_with("Softmax[3]"))
        );
        let state_rng = crate::rng::rng_state();
        let checkpoint =
            TrainingCheckpoint::capture(&uninterrupted, 1, state_rng.to_le_bytes().to_vec())
                .unwrap();
        trainer
            .train_epoch(&mut uninterrupted, &order, &labels, 4, &prepare)
            .unwrap();
        let expected = uninterrupted.save_training_state().unwrap();

        seed_rng(0x00A7_7E17);
        let mut stopped_model = attention_model();
        let budget_trainer = Trainer::new(2, Some(Duration::ZERO), true);
        let mut stopped_checkpoint = None;
        let stopped = budget_trainer
            .fit_epochs(
                &mut stopped_model,
                0,
                2,
                &order,
                &labels,
                4,
                &prepare,
                |model, next_epoch, report| {
                    assert!(
                        report
                            .layer_ns
                            .iter()
                            .any(|(name, _)| name.ends_with("Softmax[3]"))
                    );
                    stopped_checkpoint = Some(TrainingCheckpoint::capture(
                        model,
                        next_epoch,
                        crate::rng::rng_state().to_le_bytes().to_vec(),
                    )?);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(stopped.epochs_completed, 1);
        assert!(stopped.budget_exhausted);
        let stopped_checkpoint = stopped_checkpoint.unwrap();
        assert_eq!(stopped_checkpoint.next_epoch, 1);
        let checkpoint_path = std::env::temp_dir().join(format!(
            "integers-attention-sequential-resume-{}.bin",
            std::process::id()
        ));
        stopped_checkpoint
            .save(&checkpoint_path, "attention-sequential-test")
            .unwrap();
        let stopped_checkpoint =
            TrainingCheckpoint::load(&checkpoint_path, "attention-sequential-test").unwrap();

        seed_rng(0x00A7_7E17);
        let mut resumed = attention_model();
        stopped_checkpoint.restore(&mut resumed).unwrap();
        crate::rng::restore_rng_state(u64::from_le_bytes(
            stopped_checkpoint
                .sampler_state
                .as_slice()
                .try_into()
                .unwrap(),
        ))
        .unwrap();
        trainer
            .train_epoch(&mut resumed, &order, &labels, 4, &prepare)
            .unwrap();
        assert_eq!(resumed.save_training_state().unwrap(), expected);
        assert_eq!(checkpoint.next_epoch, 1);
        std::fs::remove_file(checkpoint_path).unwrap();
    }

    #[test]
    fn composed_spatial_dense_norm_residual_checkpoint_resumes_exactly() {
        fn composed_model() -> Sequential {
            let mut model = Sequential::new_experimental_float();
            model.add(MaxPool2D::new(1, 3, 3, 3, 3));
            model.add(Conv2D::new(1, 2, 1, 1, 1, 1, 4, 4, 16));
            model.add(BatchNorm2D::new(2, 1, 1, 3));
            model.add(super::super::Flatten);
            model.add(Linear::new(2, 4, 3, 3, 16));
            model.add(BatchNorm1D::new(4, 3));
            model.add(Norm::layer(4));
            model.add(Affine::linear(
                Tensor::from_vec(vec![Dyadic::new(1, 3); 16], vec![4, 4]),
                Tensor::from_vec(vec![Dyadic::new(0, 3); 4], vec![4]),
                Precision::Adaptive(32),
            ));
            let mut residual_body = Sequential::new();
            residual_body.add(Affine::linear(
                Tensor::from_vec(vec![Dyadic::new(0, 3); 16], vec![4, 4]),
                Tensor::from_vec(vec![Dyadic::new(0, 3); 4], vec![4]),
                Precision::Adaptive(32),
            ));
            model.add(Residual::new(residual_body));
            model.add(ReLU::new());
            model.add(Gelu::default());
            model.add(Dropout::new(0.15));
            model.add(Softmax::new(3));
            model
        }
        let inputs = Tensor::from_vec(
            (0i32..4 * 9)
                .map(|i| Dyadic::new((i % 13) - 6, 3))
                .collect(),
            vec![4, 1, 3, 3],
        );
        let labels = [0, 1, 2, 3];
        let prepare = |rows: &[usize]| {
            Tensor::from_vec(
                rows.iter()
                    .flat_map(|&row| inputs.data[row * 9..(row + 1) * 9].iter().copied())
                    .collect(),
                vec![rows.len(), 1, 3, 3],
            )
        };
        let order = [0, 1, 2, 3];
        let trainer = Trainer::new(2, None, true);

        seed_rng(1917);
        let mut uninterrupted = composed_model();
        let first = trainer
            .train_epoch(&mut uninterrupted, &order, &labels, 4, &prepare)
            .unwrap();
        for layer in [
            "MaxPool2D[0]",
            "Conv2D[1]",
            "BatchNorm2D[2]",
            "Linear[4]",
            "BatchNorm1D[5]",
            "Norm[6]",
            "Residual[8]",
            "Gelu[10]",
            "Dropout[11]",
            "Softmax[12]",
        ] {
            assert!(
                first.layer_ns.iter().any(|(name, _)| name.ends_with(layer)),
                "missing profiler entry for {layer}"
            );
        }
        let expected_report = trainer
            .train_epoch(&mut uninterrupted, &order, &labels, 4, &prepare)
            .unwrap();
        let expected_state = uninterrupted.save_training_state().unwrap();

        seed_rng(1917);
        let mut budget_stopped = composed_model();
        let budget_trainer = Trainer::new(2, Some(Duration::ZERO), true);
        let mut stopped_checkpoint = None;
        let stopped = budget_trainer
            .fit_epochs(
                &mut budget_stopped,
                0,
                2,
                &order,
                &labels,
                4,
                &prepare,
                |model, next_epoch, report| {
                    assert!(!report.layer_ns.is_empty());
                    stopped_checkpoint = Some(TrainingCheckpoint::capture(
                        model,
                        next_epoch,
                        crate::rng::rng_state().to_le_bytes().to_vec(),
                    )?);
                    Ok(())
                },
            )
            .unwrap();
        assert_eq!(stopped.epochs_completed, 1);
        assert_eq!(stopped.next_epoch, 1);
        assert!(stopped.budget_exhausted);
        let checkpoint = stopped_checkpoint.unwrap();
        assert_eq!(checkpoint.next_epoch, stopped.next_epoch);
        let checkpoint_path = std::env::temp_dir().join(format!(
            "integers-composed-training-checkpoint-{}.bin",
            std::process::id()
        ));
        checkpoint
            .save(&checkpoint_path, "composed-experimental-float-test")
            .unwrap();
        let checkpoint =
            TrainingCheckpoint::load(&checkpoint_path, "composed-experimental-float-test").unwrap();

        seed_rng(1917);
        let mut resumed = composed_model();
        checkpoint.restore(&mut resumed).unwrap();
        let resumed_rng =
            u64::from_le_bytes(checkpoint.sampler_state.as_slice().try_into().unwrap());
        crate::rng::restore_rng_state(resumed_rng).unwrap();
        let actual_report = trainer
            .train_epoch(&mut resumed, &order, &labels, 4, &prepare)
            .unwrap();
        assert_eq!(actual_report.correct, expected_report.correct);
        assert_eq!(actual_report.loss_sum, expected_report.loss_sum);
        assert_eq!(resumed.save_training_state().unwrap(), expected_state);
        std::fs::remove_file(checkpoint_path).unwrap();
    }
}
