//! Iris classification with a dyadic integer network.
//!
//! Architecture: 4 → 8 → ReLU → 8 → ReLU → 3 (raw class scores)
//! Loss:         half squared error (surrogate gradient = output − one_hot_target)
//! Optimizer:    SGD with momentum (momentum_shift = 1, lr_shift = 7)
//!
//! This is a runnable historical experiment, not a fixed-seed held-out benchmark.
//! Softmax is deliberately absent: its FP64 forward pass is not permitted in
//! the integer-only Sequential backend (ADR-002). Do not describe the resulting
//! squared-error training as cross-entropy or compare its reported accuracy
//! to a controlled FP32 baseline.
//!
//! # Usage
//! ```sh
//! cargo run --release --example iris
//! cargo run --release --example iris -- path/to/train.tsv path/to/test.tsv
//! ```
//!
//! Expects separate TSV train/test files (no header, numeric label in column 4):
//! ```text
//! 5.1\t3.5\t1.4\t0.2\t0
//! 4.9\t3.0\t1.4\t0.2\t0
//! …
//! ```

#[cfg(test)]
#[path = "../tests/support/trainer_conformance.rs"]
mod trainer_conformance;

use std::{
    path::Path,
    time::{Duration, Instant},
};

use integers::data::Dataset;
use integers::data::dataset_loaders::{DatasetBuilder, FileFormat, QuantizationMethod};
use integers::data::shuffled_indices;
use integers::dyadic::Tensor;
use integers::nn::{
    Linear, ReLU, Sequential,
    training::{BatchReport, TrainableModel, Trainer, TrainingCheckpoint},
};
use integers::rng::{restore_rng_state, rng_state, seed_rng};
use integers::{Dyadic, argmax, mse_grad};

const SHIFT: u32 = 7;
const MOM_SHIFT: u32 = 1;

struct IrisModel {
    network: Sequential,
    classes: usize,
}

impl TrainableModel for IrisModel {
    fn train_batch(
        &mut self,
        inputs: &Tensor,
        labels: &[usize],
        learning_rate_shift: u32,
        profile_layers: bool,
    ) -> Result<BatchReport, String> {
        if inputs.shape.len() < 2
            || inputs.shape[0] != labels.len()
            || labels.is_empty()
            || labels.iter().any(|&y| y >= self.classes)
        {
            return Err("invalid Iris batch/labels".into());
        }
        let mut forward_ns = vec![0; self.network.layers.len()];
        let mut backward_ns = vec![0; self.network.layers.len()];
        let mut update_ns = vec![0; self.network.layers.len()];
        self.network.zero_grad();
        let predictions = if profile_layers {
            self.network.forward_batch_timed(inputs, &mut forward_ns)
        } else {
            self.network.forward_batch(inputs)
        };
        let mut gradient = Vec::with_capacity(labels.len() * self.classes);
        let mut loss_sum = 0.0;
        let mut correct = 0;
        for (row, &label) in predictions.iter().zip(labels) {
            let target: Vec<_> = (0..self.classes)
                .map(|class| Dyadic::new(if class == label { 127 } else { 0 }, SHIFT))
                .collect();
            let error: f64 = row
                .data
                .iter()
                .zip(&target)
                .map(|(actual, expected)| {
                    let delta = actual.to_f64() - expected.to_f64();
                    delta * delta
                })
                .sum();
            loss_sum += error;
            correct += usize::from(argmax(row.data) == label);
            gradient.extend(mse_grad(row.data, &target));
        }
        let gradient = Tensor::from_vec(gradient, predictions.shape.clone());
        if profile_layers {
            self.network
                .backward_batch_timed(&gradient, &mut backward_ns);
            self.network
                .update_timed(learning_rate_shift, &mut update_ns);
        } else {
            self.network.backward_batch(&gradient);
            self.network.update(learning_rate_shift);
        }
        let layer_ns = if profile_layers {
            self.network
                .layers
                .iter()
                .enumerate()
                .map(|(i, layer)| {
                    (
                        format!("{}[{i}]", layer.name()),
                        forward_ns[i] + backward_ns[i] + update_ns[i],
                    )
                })
                .collect()
        } else {
            Vec::new()
        };
        Ok(BatchReport {
            correct,
            loss_sum,
            layer_ns,
        })
    }

    fn save_training_state(&self) -> Result<Vec<u8>, String> {
        self.network.save_training_state()
    }

    fn load_training_state(&mut self, state: &[u8]) -> Result<(), String> {
        self.network.load_training_state(state)
    }
}

fn data_fingerprint(dataset: &Dataset) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for value in &dataset.inputs.data {
        for byte in value
            .v
            .to_le_bytes()
            .into_iter()
            .chain(value.s.to_le_bytes())
        {
            hash ^= u64::from(byte);
            hash = hash.wrapping_mul(0x100_0000_01b3);
        }
    }
    for &label in &dataset.labels {
        hash ^= u64::from(label);
        hash = hash.wrapping_mul(0x100_0000_01b3);
    }
    hash
}

fn build_model(n_features: usize, n_classes: usize) -> Sequential {
    let mut network = Sequential::new();
    network.add(
        Linear::new(n_features, 8, SHIFT, SHIFT, 31)
            .with_grad_clip(8192)
            .with_momentum(MOM_SHIFT),
    );
    network.add(ReLU::new());
    network.add(
        Linear::new(8, 8, SHIFT, SHIFT, 31)
            .with_grad_clip(8192)
            .with_momentum(MOM_SHIFT),
    );
    network.add(ReLU::new());
    network.add(
        Linear::new(8, n_classes, SHIFT, SHIFT, 31)
            .with_grad_clip(8192)
            .with_momentum(MOM_SHIFT),
    );
    network
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 1 && args.len() != 3 {
        eprintln!("Usage: {} [TRAIN.tsv TEST.tsv]", args[0]);
        eprintln!("Supply both paths to avoid evaluating on the training data.");
        std::process::exit(2);
    }
    let train_path = args
        .get(1)
        .map(|s| s.as_str())
        .unwrap_or("data/iris_train.tsv");
    let test_path = args
        .get(2)
        .map(|s| s.as_str())
        .unwrap_or("data/iris_test.tsv");

    // ── Hyperparameters ───────────────────────────────────────────────────────
    const LR_SHIFT: u32 = 7; // lr = 2^(-7) ≈ 0.0078
    const DEFAULT_EPOCHS: usize = 500;
    let epochs = std::env::var("INTEGER_EPOCHS")
        .map_or(Ok(DEFAULT_EPOCHS), |value| value.parse::<usize>())?;
    let profile = std::env::var("INTEGER_PROFILE").is_ok_and(|value| value != "0");
    let budget = std::env::var("INTEGER_TIME_BUDGET_SECS")
        .ok()
        .map(|value| value.parse::<u64>())
        .transpose()?
        .map(Duration::from_secs);
    let checkpoint_path = std::env::var_os("INTEGER_CHECKPOINT_PATH").map(std::path::PathBuf::from);
    let resume = std::env::var("INTEGER_RESUME").is_ok_and(|value| value == "1");

    // ── Load dataset ──────────────────────────────────────────────────────────
    println!("Loading Iris train dataset from '{train_path}' …");
    let ds = DatasetBuilder::new_csv(train_path)
        .format(FileFormat::TSV)
        .with_features(vec![0, 1, 2, 3])
        .with_label_column(4)
        .with_quantization(QuantizationMethod::MinMax)
        .load()
        .unwrap_or_else(|e| {
            eprintln!("Error: {e}");
            eprintln!("Download: https://archive.ics.uci.edu/ml/datasets/iris");
            std::process::exit(1);
        });
    println!("Loading Iris test dataset from '{test_path}' …");
    let test = DatasetBuilder::new_csv(test_path)
        .format(FileFormat::TSV)
        .with_features(vec![0, 1, 2, 3])
        .with_label_column(4)
        .with_quantization(QuantizationMethod::MinMax)
        .load()
        .unwrap_or_else(|e| {
            eprintln!("Error: {e}");
            eprintln!("Download: https://archive.ics.uci.edu/ml/datasets/iris");
            std::process::exit(1);
        });

    let shift = ds.input_shift.max(0) as u32;
    println!(
        "  {} samples,  {} features,  {} classes  (input_shift={shift})\n",
        ds.len(),
        ds.n_features(),
        ds.n_classes
    );

    // ── Model ─────────────────────────────────────────────────────────────────
    //  4 → Linear(8) → ReLU → Linear(8) → ReLU → Linear(3) (raw scores)
    seed_rng(0x1a15_2026);
    let network = build_model(ds.n_features(), ds.n_classes);
    // No Softmax: the integer backend forbids its FP64 runtime path.
    network.summary();
    println!();

    let total_start = Instant::now();
    let mut model = IrisModel {
        network,
        classes: ds.n_classes,
    };
    let checkpoint_config = format!(
        "iris-v1|train={train_path}|test={test_path}|fingerprint={:016x}|shift={shift}|lr={LR_SHIFT}|momentum={MOM_SHIFT}",
        data_fingerprint(&ds)
    );
    let first_epoch = if resume {
        let path = checkpoint_path
            .as_deref()
            .ok_or("INTEGER_RESUME=1 requires INTEGER_CHECKPOINT_PATH")?;
        let checkpoint = TrainingCheckpoint::load(path, &checkpoint_config)?;
        checkpoint
            .restore(&mut model)
            .map_err(std::io::Error::other)?;
        let sampler_rng = u64::from_le_bytes(checkpoint.sampler_state.as_slice().try_into()?);
        restore_rng_state(sampler_rng).map_err(std::io::Error::other)?;
        checkpoint.next_epoch
    } else {
        0
    };
    let trainer = Trainer::new(1, budget, profile);
    let mut next_epoch = first_epoch;
    let mut final_report = None;
    for epoch in first_epoch..epochs {
        let order = shuffled_indices(ds.len());
        let report = trainer
            .train_epoch(
                &mut model,
                &order,
                &ds.labels
                    .iter()
                    .map(|&y| usize::from(y))
                    .collect::<Vec<_>>(),
                LR_SHIFT,
                |rows| {
                    rows.iter()
                        .map(|&row| ds.get_input(row))
                        .collect::<Tensor>()
                },
            )
            .map_err(std::io::Error::other)?;

        model.network.set_training(false);
        let test_correct: usize = (0..test.len())
            .filter(|&i| {
                let x = test.get_input(i);
                argmax(&model.network.forward(&x.view()).data) == test.labels[i] as usize
            })
            .count();
        model.network.set_training(true);
        next_epoch = epoch + 1;
        println!(
            "epoch={} train={}/{} test={}/{} mse={:.6} profile_train_ms={} profile_input_ms={}",
            next_epoch,
            report.correct,
            report.samples,
            test_correct,
            test.len(),
            report.loss_sum / report.samples as f64,
            report.train_ns / 1_000_000,
            report.input_ns / 1_000_000,
        );
        if profile {
            let mut hottest = report.layer_ns.clone();
            hottest.sort_by_key(|(_, ns)| std::cmp::Reverse(*ns));
            println!(
                "profile_epoch={next_epoch} hottest={:?}",
                &hottest[..hottest.len().min(3)]
            );
        }
        if let Some(path) = checkpoint_path.as_deref() {
            TrainingCheckpoint::capture(&model, next_epoch, rng_state().to_le_bytes().to_vec())
                .map_err(std::io::Error::other)?
                .save(Path::new(path), &checkpoint_config)?;
        }
        final_report = Some(report);
        if trainer.budget_expired() {
            println!("budget_stop next_epoch={next_epoch}");
            break;
        }
    }

    let total_elapsed = total_start.elapsed();

    // ── Final evaluation ──────────────────────────────────────────────────────
    let correct: usize = (0..ds.len())
        .filter(|&i| {
            let x = ds.get_input(i);
            argmax(&model.network.forward(&x.view()).data) == ds.labels[i] as usize
        })
        .count();

    println!();
    println!(
        "Total training time: {:.4}s; next_epoch={next_epoch}; budget_expired={}",
        total_elapsed.as_secs_f64(),
        trainer.budget_expired()
    );
    if final_report.is_none() {
        println!("No epochs trained in this invocation (checkpoint already at target).");
    }
    println!(
        "Final pass accuracy: {}/{} = {:.1}%",
        correct,
        ds.len(),
        correct as f64 / ds.len() as f64 * 100.0
    );

    // ── Per-class breakdown ───────────────────────────────────────────────────
    let nc = ds.n_classes;
    let mut per_class = vec![(0usize, 0usize); nc]; // (correct, total)
    for i in 0..ds.len() {
        let x = ds.get_input(i);
        let y = model.network.forward(&x.view()).data;
        let cls = ds.labels[i] as usize;
        per_class[cls].1 += 1;
        if argmax(&y) == cls {
            per_class[cls].0 += 1;
        }
    }
    println!();
    println!("Per-class accuracy:");
    for (c, (ok, total)) in per_class.iter().enumerate() {
        println!(
            "  class {c}: {ok}/{total} = {:.1}%",
            *ok as f64 / *total as f64 * 100.0
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> (Tensor, [usize; 4]) {
        (
            Tensor::from_vec(
                [
                    10, 20, 30, 40, 100, 120, 90, 110, 220, 210, 230, 200, 80, 60, 75, 50,
                ]
                .into_iter()
                .map(|v| Dyadic::new(v, SHIFT))
                .collect(),
                vec![4, 4],
            ),
            [0, 1, 2, 1],
        )
    }

    fn prepare(inputs: &Tensor, rows: &[usize]) -> Tensor {
        rows.iter()
            .map(|&row| Tensor::from_vec(inputs.data[row * 4..(row + 1) * 4].to_vec(), vec![1, 4]))
            .collect()
    }

    #[test]
    fn iris_online_training_profiles_and_resumes_exactly_at_budget_boundary() {
        let (inputs, labels) = fixture();
        let order = |inputs: &Tensor, rows: &[usize]| prepare(inputs, rows);
        let conformance_order = [0, 1, 2, 3];
        super::trainer_conformance::assert_trainer_conformance(
            "iris-adapter",
            || IrisModel {
                network: build_model(4, 3),
                classes: 3,
            },
            &conformance_order,
            &labels,
            1,
            7,
            || {
                let inputs = &inputs;
                move |rows: &[usize]| prepare(inputs, rows)
            },
            || seed_rng(0x1a15_2026),
            || rng_state().to_le_bytes().to_vec(),
            |state| {
                restore_rng_state(u64::from_le_bytes(
                    state.try_into().map_err(|_| "bad RNG state".to_string())?,
                ))
                .map_err(str::to_owned)
            },
        );
        seed_rng(0x1a15_2026);
        let mut uninterrupted = IrisModel {
            network: build_model(4, 3),
            classes: 3,
        };
        let trainer = Trainer::new(1, None, true);
        let first_order = shuffled_indices(4);
        let first = trainer
            .train_epoch(&mut uninterrupted, &first_order, &labels, 7, |rows| {
                order(&inputs, rows)
            })
            .unwrap();
        assert_eq!(first.samples, 4);
        assert!(!first.layer_ns.is_empty());
        let second_order = shuffled_indices(4);
        trainer
            .train_epoch(&mut uninterrupted, &second_order, &labels, 7, |rows| {
                order(&inputs, rows)
            })
            .unwrap();
        let expected = uninterrupted.save_training_state().unwrap();

        seed_rng(0x1a15_2026);
        let mut stopped = IrisModel {
            network: build_model(4, 3),
            classes: 3,
        };
        let budget_trainer = Trainer::new(1, Some(Duration::ZERO), true);
        let stopped_order = shuffled_indices(4);
        budget_trainer
            .train_epoch(&mut stopped, &stopped_order, &labels, 7, |rows| {
                order(&inputs, rows)
            })
            .unwrap();
        assert!(budget_trainer.budget_expired());
        let stopped_checkpoint =
            TrainingCheckpoint::capture(&stopped, 1, rng_state().to_le_bytes().to_vec()).unwrap();
        let checkpoint_path =
            std::env::temp_dir().join(format!("integers-iris-resume-{}.bin", std::process::id()));
        stopped_checkpoint
            .save(&checkpoint_path, "synthetic-iris-test")
            .unwrap();
        let stopped_checkpoint =
            TrainingCheckpoint::load(&checkpoint_path, "synthetic-iris-test").unwrap();

        seed_rng(0x1a15_2026);
        let mut resumed = IrisModel {
            network: build_model(4, 3),
            classes: 3,
        };
        stopped_checkpoint.restore(&mut resumed).unwrap();
        restore_rng_state(u64::from_le_bytes(
            stopped_checkpoint
                .sampler_state
                .as_slice()
                .try_into()
                .unwrap(),
        ))
        .unwrap();
        let resume_order = shuffled_indices(4);
        assert_eq!(resume_order, second_order);
        trainer
            .train_epoch(&mut resumed, &resume_order, &labels, 7, |rows| {
                order(&inputs, rows)
            })
            .unwrap();
        assert_eq!(resumed.save_training_state().unwrap(), expected);
        assert_eq!(stopped_checkpoint.next_epoch, 1);
        std::fs::remove_file(checkpoint_path).unwrap();
    }
}
