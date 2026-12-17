//! MNIST digit classification with a dyadic convolutional network.
//!
//! # Architecture
//!
//! ```text
//! Input: 1×28×28 (784 flat)
//!   Conv2D(1→4, 3×3)  →  4×26×26 = 2704   ReLU   MaxPool(2) → 4×13×13 = 676
//!   Conv2D(4→8, 3×3)  →  8×11×11 = 968    ReLU   MaxPool(2) → 8×5×5   = 200
//!   Flatten
//!   Linear(200→64)  ReLU
//!   Linear(64→10)   Softmax
//! ```
//!
//! # Training regime
//!
//! - 256 randomly sampled training images per epoch, in 8 batches of 32
//! - 20 randomly sampled test images evaluated each epoch
//! - Early stopping: halt once 100% eval accuracy is sustained for
//!   `STOP_PATIENCE` consecutive epochs
//! - Hard cap at 500 epochs
//!
//! # Usage
//! ```sh
//! cargo run --release --example mnist
//! cargo run --release --example mnist -- data/mnist
//! cargo run --release --example mnist --features parquet-support
//! ```
mod mnist_loader;
use crate::mnist_loader::load_mnist_auto;

#[cfg(test)]
#[path = "../../tests/support/trainer_conformance.rs"]
mod trainer_conformance;

use std::{
    path::PathBuf,
    time::{Duration, Instant},
};

use integers::data::shuffled_indices;
use integers::dyadic::Tensor;
use integers::nn::training::{BatchReport, TrainableModel, Trainer, TrainingCheckpoint};
use integers::nn::{Conv2D, Flatten, Linear, MaxPool2D, ReLU, Sequential};
use integers::rng::{restore_rng_state, rng_state, seed_rng};
use integers::{Dyadic, argmax, cross_entropy_grad};

struct CnnModel {
    network: Sequential,
    classes: usize,
    shift: u32,
}

impl TrainableModel for CnnModel {
    fn train_batch(
        &mut self,
        inputs: &Tensor,
        labels: &[usize],
        learning_rate_shift: u32,
        profile_layers: bool,
    ) -> Result<BatchReport, String> {
        if inputs.shape.first().copied() != Some(labels.len())
            || labels.is_empty()
            || labels.iter().any(|&label| label >= self.classes)
        {
            return Err("invalid MNIST CNN batch/labels".into());
        }
        let mut forward_ns = vec![0; self.network.layers.len()];
        let mut backward_ns = vec![0; self.network.layers.len()];
        let mut update_ns = vec![0; self.network.layers.len()];
        self.network.zero_grad();
        let output = if profile_layers {
            self.network.forward_batch_timed(inputs, &mut forward_ns)
        } else {
            self.network.forward_batch(inputs)
        };
        let mut gradients = Vec::with_capacity(labels.len() * self.classes);
        let mut correct = 0;
        let mut loss_sum = 0.0;
        for (row, &label) in output.iter().zip(labels) {
            let target: Vec<_> = (0..self.classes)
                .map(|class| Dyadic::new(if class == label { 127 } else { 0 }, self.shift))
                .collect();
            correct += usize::from(argmax(row.data) == label);
            loss_sum += row
                .data
                .iter()
                .zip(&target)
                .map(|(actual, expected)| {
                    let delta = actual.to_f64() - expected.to_f64();
                    delta * delta
                })
                .sum::<f64>();
            gradients.extend(cross_entropy_grad(row.data, &target, self.shift));
        }
        let gradients = Tensor::from_vec(gradients, output.shape.clone());
        if profile_layers {
            self.network
                .backward_batch_timed(&gradients, &mut backward_ns);
            self.network
                .update_timed(learning_rate_shift, &mut update_ns);
        } else {
            self.network.backward_batch(&gradients);
            self.network.update(learning_rate_shift);
        }
        let layer_ns = if profile_layers {
            self.network
                .layers
                .iter()
                .enumerate()
                .map(|(index, layer)| {
                    (
                        format!("{}[{index}]", layer.name()),
                        forward_ns[index] + backward_ns[index] + update_ns[index],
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

fn build_model(shift: u32, classes: usize) -> Sequential {
    let mut model = Sequential::new();
    model.add(
        Conv2D::new(1, 4, 3, 3, 28, 28, shift, shift, 32)
            .with_grad_clip(8192)
            .with_momentum(1),
    );
    model.add(ReLU::new());
    model.add(MaxPool2D::new(4, 26, 26, 2, 2));
    model.add(
        Conv2D::new(4, 8, 3, 3, 13, 13, shift, shift, 32)
            .with_grad_clip(8192)
            .with_momentum(1),
    );
    model.add(ReLU::new());
    model.add(MaxPool2D::new(8, 11, 11, 2, 2));
    model.add(Flatten);
    model.add(
        Linear::new(200, 64, shift, shift, 32)
            .with_grad_clip(8192)
            .with_momentum(1),
    );
    model.add(ReLU::new());
    model.add(
        Linear::new(64, classes, shift, shift, 32)
            .with_grad_clip(8192)
            .with_momentum(1),
    );
    model
}

fn fingerprint(train: &integers::data::Dataset, test: &integers::data::Dataset) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for data in [train, test] {
        for value in &data.inputs.data {
            for byte in value
                .v
                .to_le_bytes()
                .into_iter()
                .chain(value.s.to_le_bytes())
            {
                hash = (hash ^ u64::from(byte)).wrapping_mul(0x100_0000_01b3);
            }
        }
        for &label in &data.labels {
            hash = (hash ^ u64::from(label)).wrapping_mul(0x100_0000_01b3);
        }
    }
    hash
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> (Tensor, [usize; 4]) {
        (
            Tensor::from_vec(
                [4, 2, 1, 0, 0, 1, 4, 2, -2, 3, 0, 5, 1, -3, 2, 4]
                    .into_iter()
                    .map(|value| Dyadic::new(value, 7))
                    .collect(),
                vec![4, 4],
            ),
            [0, 1, 2, 1],
        )
    }

    fn tiny_cnn() -> Sequential {
        let mut network = Sequential::new();
        network.add(Conv2D::new(1, 1, 1, 1, 2, 2, 7, 7, 31));
        network.add(ReLU::new());
        network.add(Flatten);
        network.add(Linear::new(4, 3, 7, 7, 31));
        network
    }

    fn batch(inputs: &Tensor, rows: &[usize]) -> Tensor {
        Tensor::from_vec(
            rows.iter()
                .flat_map(|&row| inputs.data[row * 4..(row + 1) * 4].iter().copied())
                .collect(),
            vec![rows.len(), 4],
        )
    }

    #[test]
    fn cnn_trainer_profiles_budget_stops_and_resumes_exactly() {
        let (inputs, labels) = fixture();
        let order = [0, 1, 2, 3];
        super::trainer_conformance::assert_trainer_conformance(
            "mnist-cnn",
            || CnnModel {
                network: tiny_cnn(),
                classes: 3,
                shift: 7,
            },
            &order,
            &labels,
            2,
            7,
            || {
                let inputs = &inputs;
                move |rows: &[usize]| batch(inputs, rows)
            },
            || seed_rng(0x4d4e_4953_545f_434e),
            || rng_state().to_le_bytes().to_vec(),
            |state| {
                restore_rng_state(u64::from_le_bytes(
                    state.try_into().map_err(|_| "bad RNG state".to_string())?,
                ))
                .map_err(str::to_owned)
            },
        );
        seed_rng(0x4d4e_4953_545f_434e);
        let mut uninterrupted = CnnModel {
            network: tiny_cnn(),
            classes: 3,
            shift: 7,
        };
        let trainer = Trainer::new(2, None, true);
        let first_order = shuffled_indices(4);
        let first = trainer
            .train_epoch(&mut uninterrupted, &first_order, &labels, 7, |rows| {
                batch(&inputs, rows)
            })
            .unwrap();
        assert_eq!(first.batches, 2);
        assert!(!first.layer_ns.is_empty());
        let checkpoint =
            TrainingCheckpoint::capture(&uninterrupted, 1, rng_state().to_le_bytes().to_vec())
                .unwrap();
        let second_order = shuffled_indices(4);
        trainer
            .train_epoch(&mut uninterrupted, &second_order, &labels, 7, |rows| {
                batch(&inputs, rows)
            })
            .unwrap();
        let expected = uninterrupted.save_training_state().unwrap();

        seed_rng(0x4d4e_4953_545f_434e);
        let mut stopped = CnnModel {
            network: tiny_cnn(),
            classes: 3,
            shift: 7,
        };
        let budget = Trainer::new(2, Some(Duration::ZERO), true);
        let stopped_order = shuffled_indices(4);
        budget
            .train_epoch(&mut stopped, &stopped_order, &labels, 7, |rows| {
                batch(&inputs, rows)
            })
            .unwrap();
        assert!(budget.budget_expired());
        let stopped_checkpoint =
            TrainingCheckpoint::capture(&stopped, 1, rng_state().to_le_bytes().to_vec()).unwrap();
        let checkpoint_path = std::env::temp_dir().join(format!(
            "integers-mnist-cnn-resume-{}.bin",
            std::process::id()
        ));
        stopped_checkpoint
            .save(&checkpoint_path, "tiny-mnist-cnn-test")
            .unwrap();
        let stopped_checkpoint =
            TrainingCheckpoint::load(&checkpoint_path, "tiny-mnist-cnn-test").unwrap();

        seed_rng(0x4d4e_4953_545f_434e);
        let mut resumed = CnnModel {
            network: tiny_cnn(),
            classes: 3,
            shift: 7,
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
        let resumed_order = shuffled_indices(4);
        assert_eq!(resumed_order, second_order);
        trainer
            .train_epoch(&mut resumed, &resumed_order, &labels, 7, |rows| {
                batch(&inputs, rows)
            })
            .unwrap();
        assert_eq!(resumed.save_training_state().unwrap(), expected);
        assert_eq!(checkpoint.next_epoch, 1);
        std::fs::remove_file(checkpoint_path).unwrap();
    }
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // ── CLI ───────────────────────────────────────────────────────────────────
    let args: Vec<String> = std::env::args().collect();
    let data_dir: PathBuf = args
        .get(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("data/mnist"));

    // ── Hyperparameters ───────────────────────────────────────────────────────
    const LR_SHIFT: u32 = 7;
    const BATCH_SIZE: usize = 32;
    const N_TRAIN: usize = 256;
    const N_EVAL: usize = 20;
    const STOP_PATIENCE: usize = 5;
    let epochs =
        std::env::var("INTEGER_EPOCHS").map_or(Ok(500usize), |value| value.parse::<usize>())?;
    let profile = std::env::var("INTEGER_PROFILE").is_ok_and(|value| value != "0");
    let budget = std::env::var("INTEGER_TIME_BUDGET_SECS")
        .ok()
        .map(|value| value.parse::<u64>())
        .transpose()?
        .map(Duration::from_secs);
    let checkpoint_path = std::env::var_os("INTEGER_CHECKPOINT_PATH").map(PathBuf::from);
    let resume = std::env::var("INTEGER_RESUME").is_ok_and(|value| value == "1");

    // ── Load data ─────────────────────────────────────────────────────────────
    println!("Loading MNIST from '{}' …", data_dir.display());
    let (train, test) = load_mnist_auto(&data_dir, true)?;

    let shift = train.input_shift.max(0) as u32;
    println!("  train pool: {} samples", train.len());
    println!("  test  pool: {} samples\n", test.len());

    seed_rng(0x4d4e_4953_545f_434e);
    let mut model = CnnModel {
        network: build_model(shift, train.n_classes),
        classes: train.n_classes,
        shift,
    };

    model.network.summary();
    println!();

    // ── Fix the eval subset once so progress is comparable across epochs ───────
    // Using a separate RNG seeded independently so the eval set doesn't depend
    // on how many training shuffles have been performed.
    let eval_indices: Vec<usize> = shuffled_indices(test.len())
        .into_iter()
        .take(N_EVAL.min(test.len()))
        .collect();

    let config = format!(
        "mnist-cnn-v1|dir={}|fingerprint={:016x}|batch={BATCH_SIZE}|ntrain={N_TRAIN}|neval={N_EVAL}|lr={LR_SHIFT}|patience={STOP_PATIENCE}|shift={shift}",
        data_dir.display(),
        fingerprint(&train, &test)
    );
    let mut perfect_streak = 0usize;
    let first_epoch = if resume {
        let checkpoint = TrainingCheckpoint::load(
            checkpoint_path
                .as_deref()
                .ok_or("INTEGER_RESUME=1 requires INTEGER_CHECKPOINT_PATH")?,
            &config,
        )?;
        checkpoint
            .restore(&mut model)
            .map_err(std::io::Error::other)?;
        let mut reader = integers::checkpoint::Reader::new(&checkpoint.sampler_state);
        restore_rng_state(reader.u64()?).map_err(std::io::Error::other)?;
        perfect_streak = usize::try_from(reader.u64()?)?;
        let count = usize::try_from(reader.u64()?)?;
        reader.expect_len(count)?;
        for &expected in &eval_indices {
            if usize::try_from(reader.u64()?)? != expected {
                return Err("checkpoint evaluation subset mismatch".into());
            }
        }
        reader.finish()?;
        checkpoint.next_epoch
    } else {
        0
    };
    let labels: Vec<_> = train
        .labels
        .iter()
        .map(|&label| usize::from(label))
        .collect();
    let trainer = Trainer::new(BATCH_SIZE, budget, profile);

    let mut stopped_at = None;

    for epoch in first_epoch..epochs {
        let epoch_start = Instant::now();

        // ── Sample N_TRAIN indices from the training pool ──────────────────────
        let train_indices: Vec<usize> = shuffled_indices(train.len())
            .into_iter()
            .take(N_TRAIN.min(train.len()))
            .collect();

        let report = trainer
            .train_epoch(&mut model, &train_indices, &labels, LR_SHIFT, |rows| {
                rows.iter().map(|&i| train.get_input(i)).collect::<Tensor>()
            })
            .map_err(std::io::Error::other)?;

        // ── Evaluate on the fixed eval subset ──────────────────────────────────
        model.network.set_training(false);
        let eval_correct: usize = eval_indices
            .iter()
            .filter(|&&i| {
                let x = test.get_input(i);
                argmax(&model.network.forward(&x.view()).data) == usize::from(test.labels[i])
            })
            .count();
        model.network.set_training(true);

        // ── Early stopping logic ───────────────────────────────────────────────
        if eval_correct == N_EVAL {
            perfect_streak += 1;
        } else {
            perfect_streak = 0;
        }

        let next_epoch = epoch + 1;
        println!(
            "epoch={} train={}/{} eval={}/{} streak={} elapsed={:.2}s",
            next_epoch,
            report.correct,
            report.samples,
            eval_correct,
            eval_indices.len(),
            perfect_streak,
            epoch_start.elapsed().as_secs_f64()
        );
        if profile {
            let mut hottest = report.layer_ns.clone();
            hottest.sort_by_key(|(_, ns)| std::cmp::Reverse(*ns));
            println!(
                "profile_epoch={next_epoch} hottest={:?}",
                &hottest[..hottest.len().min(5)]
            );
        }
        if let Some(path) = checkpoint_path.as_deref() {
            let mut sampler = integers::checkpoint::Writer::default();
            sampler.u64(rng_state());
            sampler.u64(perfect_streak as u64);
            sampler.u64(eval_indices.len() as u64);
            for &index in &eval_indices {
                sampler.u64(index as u64);
            }
            TrainingCheckpoint::capture(&model, next_epoch, sampler.0)
                .map_err(std::io::Error::other)?
                .save(path, &config)?;
        }
        if perfect_streak >= STOP_PATIENCE {
            stopped_at = Some(next_epoch);
            break;
        }
        if trainer.budget_expired() {
            println!("budget_stop next_epoch={next_epoch}");
            break;
        }
    }

    // ── Final report ──────────────────────────────────────────────────────────
    println!("{}", "─".repeat(48));
    if let Some(epoch) = stopped_at {
        println!("early_stop epoch={epoch} patience={STOP_PATIENCE}");
    }

    // ── Final full-test evaluation ─────────────────────────────────────────────
    println!(
        "\nRunning final evaluation on the full test set ({} samples) …",
        test.len()
    );
    model.network.set_training(false);
    let mut conf = [[0usize; 10]; 10];
    for i in 0..test.len() {
        let x = test.get_input(i);
        let pred = argmax(&model.network.forward(&x.view()).data);
        conf[test.labels[i] as usize][pred] += 1;
    }
    let total_correct: usize = (0..10).map(|c| conf[c][c]).sum();
    println!(
        "Full test accuracy: {}/{} = {:.2}%\n",
        total_correct,
        test.len(),
        total_correct as f64 / test.len() as f64 * 100.0
    );

    println!("Confusion matrix (rows = true label, cols = predicted):");
    print!("     ");
    for c in 0..10 {
        print!("{c:>5}");
    }
    println!("   ← predicted");
    println!("     {}", "─".repeat(50));
    for (r, row) in conf.iter().enumerate() {
        print!("{r:>3}  |");
        for (c, &count) in row.iter().enumerate() {
            if r == c {
                print!("\x1b[1m{count:>5}\x1b[0m");
            } else {
                print!("{count:>5}");
            }
        }
        let row_total: usize = row.iter().sum();
        println!("  {:.1}%", row[r] as f64 / row_total as f64 * 100.0);
    }
    Ok(())
}
