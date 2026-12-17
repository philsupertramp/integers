//! CIFAR-10 classification with a dyadic convolutional network.
//!
//! # Architecture
//!
//! ```text
//! Input: 3×32×32 (3072 flat, channel-first)
//!   Conv2D(3→16,  3×3)  →  16×30×30   ReLU   MaxPool(2) → 16×15×15
//!   Conv2D(16→32, 3×3)  →  32×13×13   ReLU   MaxPool(2) → 32×6×6
//!   Flatten → 1152
//!   Linear(1152→128)  ReLU
//!   Linear(128→10)    Softmax
//! ```
//!
//! # Usage
//! ```sh
//! cargo run --release --example cifar --features "parquet-support image-decode" \
//!     -- data/cifar10/train.parquet data/cifar10/test.parquet
//! ```
//!
//! # Expectation setting
//!
//! This is a substantially harder task than MNIST:
//! - 10 visually similar categories vs 10 well-separated digit shapes
//! - 3 colour channels, more texture variation, viewpoint/lighting changes
//! - Float networks with BatchNorm reach ~75–80%; we don't have BatchNorm
//!
//! With this engine (in the current state), expect **50–65%** on the full
//! test set with this shallow architecture and integer-only arithmetic.
//! The early-stop criterion of "5× 100% on 20 eval samples" fires at
//! ~80%+ model accuracy — 20 samples is a weak signal so the bar is
//! lower than it sounds. Watch the train accuracy trend to understand
//! convergence.
//!
//! **Compile with `--release`** — CIFAR-10 images are 4× larger than MNIST.

mod cifar_loader;

#[cfg(test)]
#[path = "../../tests/support/trainer_conformance.rs"]
mod trainer_conformance;

use std::{
    path::PathBuf,
    time::{Duration, Instant},
};

use crate::cifar_loader::load_cifar10_parquet;
use integers::data::shuffled_indices;
use integers::dyadic::{Dyadic, Tensor};
use integers::nn::training::{BatchReport, TrainableModel, Trainer, TrainingCheckpoint};
use integers::nn::{
    BatchNorm1D, BatchNorm2D, Conv2D, Dropout, Flatten, Linear, MaxPool2D, ReLU, Sequential,
    Softmax,
};
use integers::rng::{restore_rng_state, rng_state, seed_rng};
use integers::{argmax, cross_entropy_grad};

const CIFAR_CLASSES: [&str; 10] = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
];

struct CifarModel {
    network: Sequential,
    classes: usize,
    shift: u32,
}

impl TrainableModel for CifarModel {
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
            return Err("invalid CIFAR batch/labels".into());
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
            correct += usize::from(argmax(row.data) == label);
            let probability = row.data[label].to_f64().clamp(f64::MIN_POSITIVE, 1.0);
            loss_sum -= probability.ln();
            let target: Vec<_> = (0..self.classes)
                .map(|class| Dyadic::new(if class == label { 127 } else { 0 }, self.shift))
                .collect();
            gradients.extend(cross_entropy_grad(row.data, &target, self.shift));
        }
        let gradient = Tensor::from_vec(gradients, output.shape.clone());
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
                [7, 2, -1, 0, -2, 5, 1, 3, 0, -3, 6, 2, 4, 1, 2, -4]
                    .into_iter()
                    .map(|value| Dyadic::new(value, 7))
                    .collect(),
                vec![4, 4],
            ),
            [0, 1, 2, 1],
        )
    }

    fn network() -> Sequential {
        let mut network = Sequential::new_experimental_float();
        network.add(Linear::new(4, 3, 7, 7, 31));
        network.add(Softmax::new(7));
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
    fn cifar_adapter_profiles_budget_stops_and_resumes_exactly() {
        let (inputs, labels) = fixture();
        let order = [0, 1, 2, 3];
        super::trainer_conformance::assert_trainer_conformance(
            "legacy-cifar-cnn",
            || CifarModel {
                network: network(),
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
            || seed_rng(0x4349_4641_525f_3130),
            || rng_state().to_le_bytes().to_vec(),
            |state| {
                restore_rng_state(u64::from_le_bytes(
                    state.try_into().map_err(|_| "bad RNG state".to_string())?,
                ))
                .map_err(str::to_owned)
            },
        );
        seed_rng(0x4349_4641_525f_3130);
        let mut uninterrupted = CifarModel {
            network: network(),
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

        seed_rng(0x4349_4641_525f_3130);
        let mut stopped = CifarModel {
            network: network(),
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
            "integers-cifar-legacy-resume-{}.bin",
            std::process::id()
        ));
        stopped_checkpoint
            .save(&checkpoint_path, "synthetic-legacy-cifar-test")
            .unwrap();
        let stopped_checkpoint =
            TrainingCheckpoint::load(&checkpoint_path, "synthetic-legacy-cifar-test").unwrap();

        seed_rng(0x4349_4641_525f_3130);
        let mut resumed = CifarModel {
            network: network(),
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
    let train_path = PathBuf::from(
        args.get(1)
            .map(|s| s.as_str())
            .unwrap_or("data/cifar10/train.parquet"),
    );
    let test_path = PathBuf::from(
        args.get(2)
            .map(|s| s.as_str())
            .unwrap_or("data/cifar10/test.parquet"),
    );

    // ── Hyperparameters ───────────────────────────────────────────────────────
    const SHIFT: u32 = 7;
    const LR_SHIFT: u32 = 7;
    const MOM_SHIFT: u32 = 1;
    const BATCH_SIZE: usize = 1;
    const GRAD_CLIP: i32 = 8192;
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
    println!("Loading CIFAR-10 …");
    println!("  train: {}", train_path.display());
    let train = load_cifar10_parquet(&train_path)?;

    println!("  test:  {}", test_path.display());
    let test = load_cifar10_parquet(&test_path)?;

    let shift = train.input_shift.max(0) as u32;
    println!(
        "  train pool: {} samples,  {} features",
        train.len(),
        train.n_features()
    );
    println!(
        "  test  pool: {} samples,  {} features\n",
        test.len(),
        test.n_features()
    );

    // ── Model ─────────────────────────────────────────────────────────────────
    //
    // 3×32×32 → Conv(3,16,3×3) → 16×30×30 → MaxPool(2) → 16×15×15
    //         → Conv(16,32,3×3) → 32×13×13 → MaxPool(2) → 32×6×6
    //         → Flatten(1152) → Linear(128) → ReLU → Linear(10) → Softmax
    //
    // MaxPool(2,2) on 30×30: out = (30-2)/2+1 = 15  ✓
    // MaxPool(2,2) on 13×13: out = (13-2)/2+1 = 6   ✓
    // Flatten: 32 × 6 × 6 = 1152

    // Explicit legacy experiment: BatchNorm and Softmax perform FP64 at runtime.
    // This model is NOT an integer-only training path (ADR-002, issue #26).
    seed_rng(0x4349_4641_525f_3130);
    let mut network = Sequential::new_experimental_float();
    network.add(
        Conv2D::new(3, 16, 3, 3, 32, 32, SHIFT, SHIFT, 32)
            .with_grad_clip(GRAD_CLIP)
            .with_momentum(MOM_SHIFT),
    );
    network.add(BatchNorm2D::new(16, 30, 30, SHIFT));
    network.add(ReLU::new());
    network.add(MaxPool2D::new(16, 30, 30, 2, 2)); // → 16×15×15

    network.add(
        Conv2D::new(16, 32, 3, 3, 15, 15, SHIFT, SHIFT, 32)
            .with_grad_clip(GRAD_CLIP)
            .with_momentum(MOM_SHIFT),
    );
    network.add(BatchNorm2D::new(32, 13, 13, SHIFT));
    network.add(ReLU::new());
    network.add(MaxPool2D::new(32, 13, 13, 2, 2)); // → 32×6×6

    network.add(Flatten);
    network.add(
        Linear::new(1152, 128, SHIFT, SHIFT, 32)
            .with_grad_clip(GRAD_CLIP)
            .with_momentum(MOM_SHIFT),
    );
    network.add(BatchNorm1D::new(128, SHIFT));
    network.add(ReLU::new());
    network.add(Dropout::new(0.5));
    network.add(
        Linear::new(128, 10, SHIFT, SHIFT, 32)
            .with_grad_clip(GRAD_CLIP)
            .with_momentum(MOM_SHIFT),
    );
    network.add(Softmax::new(SHIFT));

    let mut model = CifarModel {
        network,
        classes: train.n_classes,
        shift,
    };
    model.network.summary();
    println!();
    let eval_indices: Vec<usize> = shuffled_indices(test.len())
        .into_iter()
        .take(N_EVAL.min(test.len()))
        .collect();

    let config = format!(
        "cifar10-cnn-v1|train={}|test={}|fingerprint={:016x}|batch={BATCH_SIZE}|ntrain={N_TRAIN}|neval={N_EVAL}|lr={LR_SHIFT}|shift={shift}",
        train_path.display(),
        test_path.display(),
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
        let train_indices: Vec<usize> = shuffled_indices(train.len())
            .into_iter()
            .take(N_TRAIN.min(train.len()))
            .collect();

        let report = trainer
            .train_epoch(&mut model, &train_indices, &labels, LR_SHIFT, |rows| {
                rows.iter().map(|&i| train.get_input(i)).collect::<Tensor>()
            })
            .map_err(std::io::Error::other)?;
        model.network.set_training(false);
        let eval_correct: usize = eval_indices
            .iter()
            .filter(|&&i| {
                let x = test.get_input(i);
                argmax(&model.network.forward(&x.view()).data) == usize::from(test.labels[i])
            })
            .count();
        model.network.set_training(true);

        if eval_correct == eval_indices.len() {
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

    println!("{}", "─".repeat(48));
    match stopped_at {
        Some(e) => println!("\nEarly stop at epoch {e}."),
        None => println!("\nTraining ended at the configured/budget boundary."),
    }

    // ── Full test evaluation ───────────────────────────────────────────────────
    println!("\nFull test evaluation ({} samples) …", test.len());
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

    // Confusion matrix with class names.
    let max_name = CIFAR_CLASSES.iter().map(|n| n.len()).max().unwrap_or(8);
    print!("{:>width$}  ", "", width = max_name);
    for c in CIFAR_CLASSES {
        print!("{c:>6}");
    }
    println!("   Acc");
    println!("  {}", "─".repeat(max_name + 2 + 10 * 6 + 7));
    for r in 0..10 {
        print!("{:>width$}  |", CIFAR_CLASSES[r], width = max_name);
        for c in 0..10 {
            if r == c {
                print!("\x1b[1m{:>6}\x1b[0m", conf[r][c]);
            } else {
                print!("{:>6}", conf[r][c]);
            }
        }
        let row_total: usize = conf[r].iter().sum();
        println!("  {:.1}%", conf[r][r] as f64 / row_total as f64 * 100.0);
    }
    Ok(())
}
